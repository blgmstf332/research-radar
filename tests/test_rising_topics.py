"""Tests for /rankings/v6/rising-topics (V6 Topic top-N lists)."""

import csv
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import rising_topics
from src.api.main import app


client = TestClient(app)

ROOT = Path(__file__).resolve().parents[1]
V6_CSV = ROOT / "data" / "processed" / "v6_experts_2026_with2024_candidate.csv"


# ---------- Unit tests (no database) ----------

def _row(topic_id, score, field="Computer Science", prev=100, cur=150):
    return {
        "topic_id": topic_id, "topic_name": f"Topic {topic_id}",
        "domain": "Physical Sciences", "field": field, "subfield": None,
        "score": score, "expert": "other", "prediction": 1,
        "growth_3y_pct": 12.5, "publication_count_prev": prev,
        "publication_count_feature_year": cur, "candidate_pool": 3,
    }


def test_rank_rows_assigns_ranks_and_growth():
    rows = [_row("T1", 0.9), _row("T2", 0.8, prev=0), _row("T3", 0.7)]

    items = rising_topics.rank_rows(rows, 2)

    assert [i["rank"] for i in items] == [1, 2]
    assert [i["topic_id"] for i in items] == ["T1", "T2"]
    assert items[0]["growth_2025_pct"] == 50.0
    # 2024 yayini 0 ise yuzde buyume tanimsizdir.
    assert items[1]["growth_2025_pct"] is None


def test_invalid_scope_returns_400():
    response = client.get("/rankings/v6/rising-topics", params={"scope": "x"})
    assert response.status_code == 400


@pytest.mark.parametrize("limit", [0, 51])
def test_invalid_limit_returns_422(limit):
    response = client.get(
        "/rankings/v6/rising-topics", params={"limit": limit}
    )
    assert response.status_code == 422


def test_scope_passes_field_filter(monkeypatch):
    captured = {}

    def fake_fetch_all(query, params):
        captured.update(params)
        return [_row("T1", 0.9)]

    monkeypatch.setattr(rising_topics, "fetch_all", fake_fetch_all)

    cs = client.get(
        "/rankings/v6/rising-topics", params={"scope": "computer-science"}
    )
    assert cs.status_code == 200
    assert captured["field"] == "Computer Science"
    assert captured["feature_year"] == 2025
    assert captured["target_year"] == 2026

    glob = client.get("/rankings/v6/rising-topics", params={"scope": "global"})
    assert glob.status_code == 200
    assert captured["field"] is None
    assert glob.json()["score_calibrated"] is False
    assert glob.json()["score_type"] == "ranking_score"


def test_database_error_returns_503(monkeypatch):
    import psycopg

    def broken(*_args, **_kwargs):
        raise psycopg.OperationalError("down")

    monkeypatch.setattr(rising_topics, "fetch_all", broken)
    response = client.get("/rankings/v6/rising-topics")
    assert response.status_code == 503


# ---------- Integration tests (PostgreSQL, like tests/test_api.py) ----------

def _check_ranking(data, expected_field):
    items = data["items"]
    assert data["returned"] == len(items) == 10
    assert [i["rank"] for i in items] == list(range(1, 11))

    ids = [i["topic_id"] for i in items]
    assert len(ids) == len(set(ids))

    scores = [i["score"] for i in items]
    assert all(math.isfinite(s) and 0 <= s <= 1 for s in scores)
    assert scores == sorted(scores, reverse=True)

    if expected_field:
        assert all(i["field"] == expected_field for i in items)


def test_computer_science_top10_from_database():
    response = client.get(
        "/rankings/v6/rising-topics", params={"scope": "computer-science"}
    )
    assert response.status_code == 200
    data = response.json()

    _check_ranking(data, "Computer Science")
    assert data["candidate_pool"] >= 10
    assert all(i["domain"] == "Physical Sciences" for i in data["items"])


def test_global_top10_from_database():
    response = client.get("/rankings/v6/rising-topics")
    assert response.status_code == 200
    data = response.json()

    _check_ranking(data, None)
    cs = client.get(
        "/rankings/v6/rising-topics", params={"scope": "computer-science"}
    ).json()
    assert data["candidate_pool"] > cs["candidate_pool"]
    # Dunya listesinin ilk skoru CS listesinin ilkinden dusuk olamaz.
    assert data["items"][0]["score"] >= cs["items"][0]["score"]


@pytest.mark.skipif(not V6_CSV.exists(), reason="V6 tahmin CSV'si yok")
@pytest.mark.parametrize("scope,field", [
    ("computer-science", "Computer Science"),
    ("global", None),
])
def test_ranking_matches_v6_csv(scope, field):
    with V6_CSV.open(encoding="utf-8-sig", newline="") as handle:
        rows = [
            r for r in csv.DictReader(handle)
            if r["status"] == "experimental_prediction"
            and r["score"] and (field is None or r["field"] == field)
        ]
    rows.sort(key=lambda r: (-float(r["score"]), r["topic_id"]))
    expected = [r["topic_id"] for r in rows[:10]]

    data = client.get(
        "/rankings/v6/rising-topics", params={"scope": scope}
    ).json()

    assert [i["topic_id"] for i in data["items"]] == expected
    assert data["candidate_pool"] == len(rows)
