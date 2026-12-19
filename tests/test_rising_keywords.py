"""Tests for /rankings/v8/rising-keywords (V8 Keyword top-N lists)."""

import math

import pytest
from fastapi.testclient import TestClient

from src.api import rising_keywords
from src.api.main import app


client = TestClient(app)
URL = "/rankings/v8/rising-keywords"


def test_invalid_scope_returns_400():
    assert client.get(URL, params={"scope": "x"}).status_code == 400


@pytest.mark.parametrize("limit", [0, 51])
def test_invalid_limit_returns_422(limit):
    assert client.get(URL, params={"limit": limit}).status_code == 422


def test_model_or_db_error_returns_503(monkeypatch):
    def broken():
        raise ValueError("V8 activation invalid")

    monkeypatch.setattr(rising_keywords.v8, "active", broken)
    assert client.get(URL).status_code == 503


def _check(data):
    items = data["items"]
    assert data["returned"] == len(items) == 10
    assert [i["rank"] for i in items] == list(range(1, 11))
    scores = [i["model_score"] for i in items]
    assert all(math.isfinite(s) and 0 <= s <= 1 for s in scores)
    assert scores == sorted(scores, reverse=True)
    assert data["score_calibrated"] is False
    assert all(i["model"] == "v8_keyword_final" for i in items)


def test_global_matches_existing_v8_endpoint():
    data = client.get(URL).json()
    _check(data)
    existing = client.get(
        "/predictions/v8/keywords", params={"limit": 10}
    ).json()
    assert [i["keyword_id"] for i in data["items"]] == [
        p["keyword_id"] for p in existing["predictions"]
    ]
    assert data["candidate_pool"] == existing["total_available"]


def test_computer_science_only_uses_cs_list():
    data = client.get(URL, params={"scope": "computer-science"}).json()
    _check(data)
    assert data["candidate_pool"] == len(rising_keywords.CS_KEYWORD_IDS)
    assert all(
        i["keyword_id"] in rising_keywords.CS_KEYWORD_IDS
        for i in data["items"]
    )
