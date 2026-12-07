"""
Contract tests: check the UI's assumptions against the real API (api/), not a stub.

The UI and API are separate services with separate dependencies, so nothing else stops the API's schema from
changing under the UI. These run only when CONTRACT_API_URL points at a running API, e.g.
    CONTRACT_API_URL=http://127.0.0.1:8000 pytest -m contract
CI starts the API container and runs them.
"""
import os
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from api_client import ApiError, HousingApiClient
from features import FEATURES, FEATURE_NAMES, TARGET_COLUMN, parse_upload, row_problems, validate_frame
from presets import PRESETS
from scoring import accuracy, run_batch

API_URL = os.getenv("CONTRACT_API_URL")
SAMPLES = Path(__file__).resolve().parent.parent / "sample_data"
pytestmark = [pytest.mark.contract,
              pytest.mark.skipif(not API_URL, reason="set CONTRACT_API_URL to a running API to run contract tests")]


@pytest.fixture(scope="module")
def client():
    return HousingApiClient(API_URL)


@pytest.fixture(scope="module")
def schema():
    spec = requests.get(f"{API_URL}/openapi.json", timeout=10).json()
    return spec["components"]["schemas"]["HousingData"]


def test_api_is_up_with_a_model(client):
    assert client.status().state == "ok"


def test_ui_fields_match_the_api_schema(schema):
    assert set(schema["properties"]) == set(FEATURE_NAMES)
    assert set(schema["required"]) == set(FEATURE_NAMES)


@pytest.mark.parametrize("feature", FEATURES, ids=lambda f: f.name)
def test_ui_limits_match_the_api_schema(schema, feature):
    prop = schema["properties"][feature.name]
    lower = "exclusiveMinimum" if feature.lo_exclusive else "minimum"
    assert prop[lower] == feature.lo
    assert prop["maximum"] == feature.hi


@pytest.mark.parametrize("feature", FEATURES, ids=lambda f: f.name)
def test_ui_and_api_agree_at_the_limits(client, feature):
    """For values at and just past each limit, the UI's check and the API must give the same answer."""
    base = PRESETS["Berkeley (API example)"]["values"]
    eps = 1e-6
    for value in (feature.lo, feature.lo + eps, feature.lo - eps, feature.hi, feature.hi + eps):
        sample = {**base, feature.name: value}
        if feature.name == "ave_rooms":
            sample["ave_bedrms"] = min(sample["ave_bedrms"], max(value, eps))   # isolate the rooms limit
        if feature.name == "ave_bedrms":
            sample["ave_rooms"] = max(sample["ave_rooms"], value)
        ui_ok = not row_problems(sample)
        try:
            client.predict(sample)
            api_ok = True
        except ApiError as e:
            assert e.status_code == 422, e.message
            api_ok = False
        assert ui_ok == api_ok, f"{feature.name}={value}: UI says {ui_ok}, API says {api_ok}"


def test_cross_field_rule_and_error_message(client):
    sample = {**PRESETS["Berkeley (API example)"]["values"], "ave_bedrms": 9, "ave_rooms": 6.98}
    assert row_problems(sample) == ["ave_bedrms cannot be greater than ave_rooms"]
    with pytest.raises(ApiError, match="The API rejected the input: ave_bedrms cannot be greater than ave_rooms"):
        client.predict(sample)


@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_predict_close_to_their_true_value(client, name):
    preset = PRESETS[name]
    result = client.predict(preset["values"])
    assert result["warnings"] == []
    assert abs(result["median_house_value"] - preset["actual"]) < 50_000


def test_sample_file_end_to_end(client):
    valid, invalid = validate_frame(parse_upload("block_groups.csv", (SAMPLES / "block_groups.csv").read_bytes()))
    assert invalid.empty
    results, version = run_batch(client, valid)
    assert version == "1.0.0" and len(results) == 40
    scores = accuracy(results)
    assert scores["mae_usd"] < 40_000             # test-set MAE is $31,086
    flagged = results[results["warning_count"] > 0]
    assert 37.67 in flagged["latitude"].tolist()  # the row with ave_occup 18.4 is flagged


def test_rows_the_ui_skips_are_rows_the_api_rejects(client):
    """Each row of the error file, sent on its own: the UI's verdict must match the API's."""
    frame = parse_upload("errors.csv", (SAMPLES / "block_groups_with_errors.csv").read_bytes())
    for row in frame.to_dict("records"):
        ui_ok = not row_problems(row)
        payload = {k: (v if v != "" else None) for k, v in row.items() if k != TARGET_COLUMN}
        status = requests.post(f"{API_URL}/predict", json=payload, timeout=10).status_code
        assert (status == 200) == ui_ok, f"{row}: UI {'accepts' if ui_ok else 'rejects'}, API returned {status}"


def test_predict_page_against_the_real_api(monkeypatch):
    monkeypatch.setenv("API_URL", API_URL)
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=30).run()
    next(b for b in at.button if b.label == "Predict price").click().run()
    assert not at.exception
    assert at.metric[0].value == "$420,817"       # the value Lab 03 documents for this block group
    assert at.metric[0].delta == "-$31,783 vs actual"
