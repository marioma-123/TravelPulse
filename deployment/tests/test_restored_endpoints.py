"""تيستات الـ endpoints اللي رجعت مع الواجهة: /seasonality و /parse-listing.

الاتنين مالهمش تغطية في test_new_endpoints.py، وواجهة التابات بتعتمد عليهم
(تاب Seasonality وزر Fill form).
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app import parse_listing as parse_module
from app.main import app

SEASONALITY_CSV = """city,month,mean_share_available,mean_n_available,n_days
Amsterdam,1,0.31,3400.0,31
Amsterdam,2,0.33,3500.0,28
Barcelona,1,0.65,9000.0,31
Barcelona,2,0.61,8800.0,28
Berlin,1,0.48,4200.0,31
Columbus,1,0.75,1500.0,31
Paris,1,0.40,100.0,31
"""

NOTE = (
    "Availability share is the share of listings marked available by hosts "
    "(Inside Airbnb calendar). It is not measured demand or bookings."
)


@pytest.fixture(scope="module")
def api():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    (tmp_path / "seasonality.csv").write_text(SEASONALITY_CSV, encoding="utf-8")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture()
def empty_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    return tmp_path


# ---------------------------------------------------------------- /seasonality


def test_seasonality_returns_supported_cities_only(api, data_dir):
    r = api.get("/seasonality")
    assert r.status_code == 200
    body = r.json()
    assert body["note"] == NOTE
    cities = {row["city"] for row in body["rows"]}
    # Paris is in the CSV but not a supported city.
    assert cities == {"Amsterdam", "Barcelona", "Berlin", "Columbus"}
    assert len(body["rows"]) == 6


def test_seasonality_rows_sorted_by_city_then_month(api, data_dir):
    rows = api.get("/seasonality").json()["rows"]
    keys = [(row["city"], row["month"]) for row in rows]
    assert keys == sorted(keys)
    assert rows[0] == {
        "city": "Amsterdam",
        "month": 1,
        "mean_share_available": 0.31,
        "mean_n_available": 3400.0,
        "n_days": 31,
    }


def test_seasonality_filter_by_city(api, data_dir):
    body = api.get("/seasonality", params={"city": "Barcelona"}).json()
    assert [row["month"] for row in body["rows"]] == [1, 2]
    assert {row["city"] for row in body["rows"]} == {"Barcelona"}
    assert body["note"] == NOTE


def test_seasonality_unknown_city_is_rejected(api, data_dir):
    assert api.get("/seasonality", params={"city": "Paris"}).status_code == 422


def test_seasonality_503_when_file_missing(api, empty_data_dir):
    r = api.get("/seasonality")
    assert r.status_code == 503
    assert "seasonality.csv" in r.json()["detail"]


def test_seasonality_503_when_columns_missing(api, empty_data_dir):
    (empty_data_dir / "seasonality.csv").write_text("city,month\nBerlin,1\n", encoding="utf-8")
    r = api.get("/seasonality")
    assert r.status_code == 503
    assert "missing expected columns" in r.json()["detail"]


# --------------------------------------------------------------- /parse-listing

FAKE_KEY = "test-key-should-never-leak-456"

PARSED = {
    "city": "Barcelona",
    "room_type": "Entire home/apt",
    "property_type": "Entire rental unit",
    "accommodates": 4,
    "bedrooms": 2,
    "amenities": ["Wifi", "Kitchen"],
}


def _install_fake_gemini(monkeypatch, reply: str):
    calls: list[str] = []

    def fake_call(api_key, model, prompt, thinking_level="low"):
        calls.append(prompt)
        return reply

    monkeypatch.setattr(parse_module, "call_gemini", fake_call)
    return calls


def test_parse_listing_503_when_key_missing(api, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def boom(*args, **kwargs):
        raise AssertionError("must not call Gemini before the API key check")

    monkeypatch.setattr(parse_module, "call_gemini", boom)

    r = api.post("/parse-listing", json={"text": "شقة غرفتين في برشلونة فيها مطبخ و Wifi"})
    assert r.status_code == 503
    assert r.json() == {"detail": "Advisor is disabled: GEMINI_API_KEY is not set"}


def test_parse_listing_fills_city_centre_coordinates(api, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    calls = _install_fake_gemini(monkeypatch, json.dumps(PARSED))

    r = api.post("/parse-listing", json={"text": "شقة غرفتين في برشلونة فيها مطبخ و Wifi"})
    assert r.status_code == 200
    listing = r.json()["listing"]
    assert listing["city"] == "Barcelona"
    assert listing["accommodates"] == 4
    # No coordinates in the model answer -> Barcelona city centre is used.
    assert listing["latitude"] == pytest.approx(41.3874)
    assert listing["longitude"] == pytest.approx(2.1686)
    assert FAKE_KEY not in r.text
    assert len(calls) == 1
    assert "Listing description" in calls[0]


def test_parse_listing_strips_markdown_fence(api, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    _install_fake_gemini(monkeypatch, "```json\n" + json.dumps(PARSED) + "\n```")
    r = api.post("/parse-listing", json={"text": "flat in Barcelona with wifi"})
    assert r.status_code == 200
    assert r.json()["listing"]["room_type"] == "Entire home/apt"


def test_parse_listing_502_when_model_answers_prose(api, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    _install_fake_gemini(monkeypatch, "Sure! Here is a nice apartment.")
    r = api.post("/parse-listing", json={"text": "flat in Barcelona with wifi"})
    assert r.status_code == 502
    assert "JSON" in r.json()["detail"]


def test_parse_listing_502_when_listing_fails_validation(api, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    bad = {**PARSED, "accommodates": 0}
    _install_fake_gemini(monkeypatch, json.dumps(bad))
    r = api.post("/parse-listing", json={"text": "flat in Barcelona with wifi"})
    assert r.status_code == 502
    assert "not a valid listing" in r.json()["detail"]


def test_parse_listing_502_when_no_city_in_answer(api, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    _install_fake_gemini(monkeypatch, json.dumps({"accommodates": 2}))
    r = api.post("/parse-listing", json={"text": "a flat somewhere"})
    assert r.status_code == 502
    assert "Could not find a city" in r.json()["detail"]


@pytest.mark.parametrize("text", ["", "ab"])
def test_parse_listing_rejects_short_text(api, monkeypatch, text):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    assert api.post("/parse-listing", json={"text": text}).status_code == 422
