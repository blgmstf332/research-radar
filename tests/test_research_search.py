"""Long-title research search: term search + Topic/Keyword suggestions.

OpenAlex is mocked (api.openalex.org is not reachable from CI/cloud); these
tests check the request shape we send and how responses are turned into
suggestions, not OpenAlex's live ranking.
"""
from fastapi.testclient import TestClient

import src.api.research_semantic_suggestions as suggestions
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


def _patch(monkeypatch, fake):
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
