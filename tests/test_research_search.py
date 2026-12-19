"""Long-title research search: term search + Topic/Keyword suggestions.

OpenAlex is mocked (api.openalex.org is not reachable from CI/cloud); these
tests check the request shape we send and how responses are turned into
suggestions, not OpenAlex's live ranking.
"""
from fastapi.testclient import TestClient

import src.api.research_semantic_suggestions as suggestions
import src.api.suggestion_predictions as saved
import src.ingestion.resolve_research_query as resolver
from src.api.main import app

client = TestClient(app)

LONG = "Deep learning based detection of diabetic retinopathy using retinal fundus images"
TERMS = ["deep", "learning", "detection", "diabetic", "retinopathy", "retinal", "fundus", "images"]


class FakeOpenAlex:
    """Records every call; answers like OpenAlex for the paths we use."""

    def __init__(self, works_total=120):
        self.calls = []
        self.works_total = works_total

    def __call__(self, session, endpoint, params):
        self.calls.append((endpoint, dict(params)))
        if endpoint in ("/topics", "/keywords"):
            return {"results": []}
        if endpoint != "/works":
            raise AssertionError(f"unexpected endpoint {endpoint}")
        flt = params.get("filter", "")
        total = self.works_total
        if "title_and_abstract.search:" in flt:
            used = flt.split("title_and_abstract.search:")[1].split()
            # Pretend only the relaxed (shorter) term set matches when asked.
            if self.works_total == "relaxed_only":
                total = 0 if len(used) == len(TERMS) else 40
        group = params.get("group_by")
        if group == "publication_year":
            per_year = total // 10
            return {"meta": {"count": per_year * 10},
                    "group_by": [{"key": str(y), "count": per_year} for y in range(2016, 2026)]}
        if group == "primary_topic.id":
            return {"meta": {"count": total}, "group_by": [] if not total else [
                {"key": "https://openalex.org/T10052", "key_display_name": "Retinal Imaging and Analysis", "count": int(total * 0.7)},
                {"key": "unknown", "key_display_name": "unknown", "count": 3},
                {"key": "https://openalex.org/T10627", "key_display_name": "Advanced Image and Video Retrieval Techniques", "count": int(total * 0.1)},
            ]}
        if group == "keywords.id":
            return {"meta": {"count": total}, "group_by": [] if not total else [
                {"key": "https://openalex.org/keywords/diabetic-retinopathy", "key_display_name": "Diabetic Retinopathy", "count": int(total * 0.8)},
                {"key": "https://openalex.org/keywords/fundus", "key_display_name": "Fundus (eye)", "count": int(total * 0.5)},
            ]}
        raise AssertionError(f"unexpected group_by {group}")


def fake_fetch_all(query, params=None):
    """Saved predictions: T10052 is a V6 rising candidate, T10627 is not;
    diabetic-retinopathy is above the V8 threshold, fundus is not in the catalog."""
    if "topic_predictions_v6" in query:
        rows = [
            {"topic_id": "T10052", "score": 0.81, "prediction": 1, "expert": "x", "rank": 12, "pool": 1500},
            {"topic_id": "T10627", "score": 0.21, "prediction": 0, "expert": "x", "rank": 900, "pool": 1500},
        ]
        return [r for r in rows if r["topic_id"] in params["ids"]]
    if "keyword_predictions_v8" in query:
        rows = [{"keyword_id": "diabetic-retinopathy", "model_score": 0.66, "rank": 30, "pool": 400}]
        return [r for r in rows if r["keyword_id"] in params["ids"]]
    raise AssertionError(query)


def _patch(monkeypatch, fake):
    monkeypatch.setattr(saved, "fetch_all", fake_fetch_all)
    monkeypatch.setattr(saved, "v8_threshold", lambda: 0.5)
    monkeypatch.setattr(resolver, "api_get", fake)
    monkeypatch.setattr(suggestions, "api_get", fake)
    monkeypatch.setattr(resolver, "load_local_topic", lambda query: None)


def test_key_terms_drop_function_words_keep_domain_words():
    assert resolver.key_terms(LONG) == TERMS
    assert resolver.title_search_scope(LONG) == resolver.TITLE_ABSTRACT_TERMS
    assert resolver.title_search_scope("prompt engineering") == resolver.TITLE_PHRASE


def test_long_title_counts_use_terms_not_exact_phrase(monkeypatch):
    fake = FakeOpenAlex(works_total=120)
    _patch(monkeypatch, fake)
    res = client.get("/research/resolve", params={"query": LONG})
    assert res.status_code == 200
    body = res.json()
    assert body["match_type"] == "title_search"
    assert body["title_search_scope"] == "title_abstract_all_terms"
    assert body["search_terms"] == TERMS
    assert body["total_publications"] == 120
    assert body["active_years"] == 10
    count_call = [p for e, p in fake.calls if e == "/works"][0]
    assert "search.title" not in count_call
    assert count_call["filter"].endswith("title_and_abstract.search:" + " ".join(TERMS))


def test_short_title_keeps_exact_phrase(monkeypatch):
    fake = FakeOpenAlex()
    _patch(monkeypatch, fake)
    res = client.get("/research/resolve", params={"query": "quantum sensing"})
    assert res.status_code == 200
    assert res.json()["title_search_scope"] == "title_exact_phrase"
    count_call = [p for e, p in fake.calls if e == "/works"][0]
    assert count_call["search.title"] == '"quantum sensing"'
    assert "title_and_abstract.search" not in count_call["filter"]


def test_related_suggests_topics_and_keywords_from_matching_works(monkeypatch):
    fake = FakeOpenAlex(works_total=200)
    _patch(monkeypatch, fake)
    res = client.get("/research/related", params={"query": LONG})
    assert res.status_code == 200
    body = res.json()
    groups = body["components"]
    assert [g["source"] for g in groups] == ["works_aggregation", "works_aggregation"]
    topics, keywords = groups[0]["options"], groups[1]["options"]
    # Topic and Keyword suggestions stay in separate groups with their own kind.
    assert {o["kind"] for o in topics} == {"topic"}
    assert {o["kind"] for o in keywords} == {"keyword"}
    assert [o["id"] for o in topics] == ["T10052", "T10627"]  # "unknown" bucket dropped
    assert topics[0]["matched_works"] == 140 and topics[0]["matched_share"] == 0.7
    assert keywords[0]["id"] == "diabetic-retinopathy"
    assert body["works_search"] == {"search_terms": TERMS, "relaxed": False, "matched_works": 200}


def test_related_relaxes_terms_once_when_all_terms_match_nothing(monkeypatch):
    fake = FakeOpenAlex(works_total="relaxed_only")
    _patch(monkeypatch, fake)
    res = client.get("/research/related", params={"query": LONG})
    assert res.status_code == 200
    info = res.json()["works_search"]
    assert info["relaxed"] is True
    assert info["search_terms"] == TERMS[:4]
    assert info["matched_works"] == 40


def test_related_with_no_matching_works_returns_empty(monkeypatch):
    fake = FakeOpenAlex(works_total=0)
    _patch(monkeypatch, fake)
    res = client.get("/research/related", params={"query": LONG})
    assert res.status_code == 200
    body = res.json()
    assert body["components"] == []
    assert body["works_search"]["matched_works"] == 0
    works_calls = [p for e, p in fake.calls if e == "/works"]
    assert len(works_calls) == 2  # full term set + one relaxation, no keyword calls


def test_related_attaches_saved_v6_and_v8_predictions_separately(monkeypatch):
    fake = FakeOpenAlex(works_total=200)
    _patch(monkeypatch, fake)
    body = client.get("/research/related", params={"query": LONG}).json()
    topics, keywords = body["components"][0]["options"], body["components"][1]["options"]
    t1, t2 = topics
    assert t1["prediction"]["model"] == "V6" and t1["prediction"]["label"] == "strong_candidate"  # rank 12/1500
    assert t1["prediction"]["rank"] == 12 and t1["prediction"]["pool"] == 1500
    assert t2["prediction"]["label"] == "lower_signal"
    k1, k2 = keywords
    assert k1["prediction"]["model"] == "V8" and k1["prediction"]["label"] == "strong_candidate"  # rank 30/400
    assert k2["prediction"]["available"] is False  # not in the V8 catalog
    summary = body["predictions"]
    assert [x["id"] for x in summary["rising_topics"]] == ["T10052"]
    assert [x["id"] for x in summary["rising_keywords"]] == ["diabetic-retinopathy"]
    assert "olasılık değildir" in summary["note"]


def test_v8_label_uses_model_threshold(monkeypatch):
    fake = FakeOpenAlex(works_total=200)
    _patch(monkeypatch, fake)
    monkeypatch.setattr(saved, "v8_threshold", lambda: 0.9)
    body = client.get("/research/related", params={"query": LONG}).json()
    assert body["components"][1]["options"][0]["prediction"]["label"] == "lower_signal"
    assert body["predictions"]["rising_keywords"] == []


def test_database_error_keeps_suggestions(monkeypatch):
    fake = FakeOpenAlex(works_total=200)
    _patch(monkeypatch, fake)

    def broken(query, params=None):
        raise RuntimeError("db down")

    monkeypatch.setattr(saved, "fetch_all", broken)
    res = client.get("/research/related", params={"query": LONG})
    assert res.status_code == 200
    body = res.json()
    assert body["predictions"]["available"] is False
    assert body["components"][0]["options"][0]["prediction"]["available"] is False


def test_labels_positive_outside_top_decile_is_plain_candidate():
    assert saved._label(True, 151, 1500) == ("rising_candidate", "Yükselen aday")
    assert saved._label(True, 150, 1500)[0] == "strong_candidate"
    assert saved._label(False, 1, 1500)[0] == "lower_signal"


def _kw(label, rank=10, pool=335, available=True):
    p = {"available": available}
    if available:
        p.update(label=label, rank=rank, pool=pool)
    return {"kind": "keyword", "id": f"k{rank}{label}", "name": "k", "prediction": p}


def test_keyword_verdict_majority_rules():
    g = lambda *opts: [{"source": "works_aggregation", "options": list(opts)}]
    assert saved.keyword_verdict(g(_kw("strong_candidate", 1), _kw("rising_candidate", 50), _kw("lower_signal", 300)))["verdict"] == "rising"
    assert saved.keyword_verdict(g(_kw("lower_signal", 200), _kw("lower_signal", 300), _kw("rising_candidate", 40)))["verdict"] == "weak"
    assert saved.keyword_verdict(g(_kw("lower_signal", 200), _kw("rising_candidate", 40)))["verdict"] == "mixed"
    v = saved.keyword_verdict(g(_kw("x", available=False)))
    assert v["verdict"] == "unavailable" and v["available"] is False


def test_related_returns_keyword_verdict(monkeypatch):
    fake = FakeOpenAlex(works_total=200)
    _patch(monkeypatch, fake)
    v = client.get("/research/related", params={"query": LONG}).json()["keyword_verdict"]
    # diabetic-retinopathy is positive; fundus has no saved V8 prediction.
    assert v["verdict"] == "rising" and v["evaluated"] == 1 and v["positive"] == 1
    assert v["keywords"][0]["id"] == "diabetic-retinopathy"


def _tp(label, rank=10, pool=1497):
    return {"kind": "topic", "id": f"T{rank}", "name": "t",
            "prediction": {"available": True, "label": label, "rank": rank, "pool": pool}}


def test_verdict_falls_back_to_saved_v6_topics_and_requests_live_v8():
    groups = [
        {"source": "works_aggregation", "options": [_tp("rising_candidate", 400), _tp("strong_candidate", 20)]},
        {"source": "works_aggregation", "options": [
            {"kind": "keyword", "id": "microplastics", "name": "Microplastics", "prediction": {"available": False}},
            {"kind": "keyword", "id": "marine-pollution", "name": "Marine pollution", "prediction": {"available": False}},
        ]},
    ]
    v = saved.keyword_verdict(groups)
    assert v["basis"] == "topic_v6_saved" and v["verdict"] == "rising"
    assert v["live_keyword_ids"] == ["microplastics", "marine-pollution"]
    assert "V6" in v["note"]


def test_saved_v8_evidence_skips_live_request():
    groups = [{"source": "works_aggregation", "options": [
        _kw("rising_candidate", 5), {"kind": "keyword", "id": "x", "name": "x", "prediction": {"available": False}}]}]
    v = saved.keyword_verdict(groups)
    assert v["basis"] == "keyword_v8_saved" and v["live_keyword_ids"] == []


def test_live_keyword_verdict_endpoint_uses_existing_v8(monkeypatch):
    import src.api.v8_keyword_predictions as v8

    calls = []

    def fake_keyword(slug):
        calls.append(slug)
        if slug == "microplastics":
            return {"prediction_available": True, "model_score": 0.6, "threshold": 0.25, "keyword_name": "microplastics"}
        if slug == "marine-pollution":
            return {"prediction_available": True, "model_score": 0.4, "threshold": 0.25, "keyword_name": "marine pollution"}
        return {"prediction_available": False, "reason": "2025 veya geçmiş yayın verileri yetersiz."}

    monkeypatch.setattr(v8, "keyword", fake_keyword)
    monkeypatch.setattr(saved, "catalog_rank", lambda score: (10 if score > 0.5 else 120, 335))
    res = client.get("/research/keyword-verdict/live", params={"ids": "microplastics,marine-pollution,plastic-debris,extra"})
    assert res.status_code == 200
    v = res.json()
    assert calls == ["microplastics", "marine-pollution", "plastic-debris"]  # max 3
    assert v["basis"] == "keyword_v8_live" and v["verdict"] == "rising"
    assert v["positive"] == 2 and v["evaluated"] == 2 and len(v["skipped"]) == 1
    assert {k["label"] for k in v["keywords"]} == {"strong_candidate", "rising_candidate"}


def test_live_keyword_verdict_rejects_bad_ids():
    assert client.get("/research/keyword-verdict/live", params={"ids": "Bad ID!"}).status_code == 400
