"""Dynamic V6 parity check: reference features come from PostgreSQL."""
import psycopg
import pytest

import src.ingestion.researchradar_new_topic_v6 as v6


def test_reference_features_read_from_database(monkeypatch):
    rows = [
        {"topic_id": "T1", "year": 2025, "citation_sample_size": 100, "citation_velocity_1y": 1.5,
         "citation_velocity_median": 1.0, "early_citation_mean": 2.0},
    ]
    monkeypatch.setattr(v6, "fetch_all", lambda q, p=None: rows)
    base = v6.reference_citation_features()
    assert list(base.index) == ["T1"]
    assert base.loc["T1", "citation_velocity_1y"] == 1.5


def test_database_down_and_no_csv_names_the_missing_file(monkeypatch, tmp_path):
    def down(q, p=None):
        raise psycopg.OperationalError("down")

    monkeypatch.setattr(v6, "fetch_all", down)
    monkeypatch.setattr(v6, "V6_FEATURES", tmp_path / "missing.csv")
    with pytest.raises(RuntimeError, match="topic_year_features_v4_1500_citations.csv"):
        v6.reference_citation_features()


def test_missing_raw_cache_names_the_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(v6, "RAW_CACHE", v6.ROOT / "data/raw/__missing_for_test__")
    with pytest.raises(RuntimeError, match="data/raw/__missing_for_test__"):
        v6.parity_check()
