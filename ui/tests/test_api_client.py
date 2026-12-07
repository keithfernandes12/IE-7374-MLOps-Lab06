import json

import pytest
import requests

from api_client import BATCH_LIMIT, ApiError, HousingApiClient


def response(status, body=None, text=None):
    r = requests.Response()
    r.status_code = status
    r._content = (json.dumps(body) if text is None else text).encode()
    return r


class FakeSession:
    """Stands in for requests.Session: returns queued responses (or raises queued exceptions) and records calls."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def request(self, method, url, json=None, timeout=None):
        self.calls.append((method, url, json))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def client(*results):
    session = FakeSession(*results)
    return HousingApiClient("http://api:8000/", session=session), session


@pytest.mark.parametrize("body, state", [
    ({"status": "healthy", "model_loaded": True}, "ok"),
    ({"status": "healthy", "model_loaded": False}, "no_model"),
    ({"something": "else"}, "offline"),
])
def test_status_states(body, state):
    c, session = client(response(200, body))
    assert c.status().state == state
    assert session.calls == [("GET", "http://api:8000/", None)]       # trailing slash in base URL handled


@pytest.mark.parametrize("error, message", [
    (requests.ConnectionError("refused"), "Can't reach the API at http://api:8000. Is it running?"),
    (requests.ConnectTimeout("slow"), "did not answer in time"),
    (requests.ReadTimeout("slow"), "did not answer in time"),    # the case the original dashboard didn't catch
    (requests.TooManyRedirects("loop"), "Request to http://api:8000/model/info failed: loop"),
])
def test_network_errors_become_api_errors(error, message):
    c, _ = client(error)
    with pytest.raises(ApiError, match=message.replace("?", r"\?").replace(".", r"\.")):
        c.model_info()
    c, _ = client(error)
    assert c.status().state == "offline"


def test_422_detail_is_turned_into_one_line():
    body = {"detail": [
        {"loc": ["body", "latitude"], "msg": "Input should be less than or equal to 42", "type": "less_than_equal"},
        {"loc": ["body"], "msg": "Value error, ave_bedrms cannot be greater than ave_rooms", "type": "value_error"},
    ]}
    c, _ = client(response(422, body))
    with pytest.raises(ApiError) as e:
        c.predict({})
    assert e.value.status_code == 422
    assert e.value.message == ("The API rejected the input: latitude: Input should be less than or equal to 42; "
                               "ave_bedrms cannot be greater than ave_rooms")


def test_422_in_a_batch_names_the_sample():
    body = {"detail": [{"loc": ["body", "samples", 2, "med_inc"], "msg": "Field required"}]}
    c, _ = client(response(422, body))
    with pytest.raises(ApiError, match="sample 3, med_inc: Field required"):
        c.predict_many([{}])


def test_503_uses_the_api_detail():
    c, _ = client(response(503, {"detail": "Model is not loaded. Run src/train.py and restart the API."}))
    with pytest.raises(ApiError, match="Model is not loaded") as e:
        c.predict({})
    assert e.value.status_code == 503


@pytest.mark.parametrize("resp, message", [
    (response(500, {"detail": "boom"}), "HTTP 500: boom"),
    (response(404, text="<html>not found</html>"), r"HTTP 404\.$"),
    (response(200, text="<html>proxy page</html>"), "not JSON"),
])
def test_other_failures(resp, message):
    c, _ = client(resp)
    with pytest.raises(ApiError, match=message):
        c.predict({})


def batch_response(n, version="1.0.0"):
    return response(200, {"model_version": version,
                          "predictions": [{"median_house_value": float(i), "warnings": []} for i in range(n)]})


def test_predict_many_sends_chunks_of_100_in_order_and_reports_progress():
    samples = [{"i": i} for i in range(250)]
    c, session = client(batch_response(100), batch_response(100), batch_response(50))
    progress = []
    predictions, version = c.predict_many(samples, on_progress=lambda done, total: progress.append((done, total)))
    assert [len(call[2]["samples"]) for call in session.calls] == [BATCH_LIMIT, BATCH_LIMIT, 50]
    assert session.calls[1][2]["samples"][0] == {"i": 100}
    assert len(predictions) == 250 and version == "1.0.0"
    assert progress == [(100, 250), (200, 250), (250, 250)]


def test_predict_many_names_the_failing_rows():
    c, _ = client(batch_response(100), requests.ConnectionError())
    with pytest.raises(ApiError, match=r"^Rows 101-150: Can't reach"):
        c.predict_many([{}] * 150)


def test_predict_many_refuses_mixed_model_versions():
    c, _ = client(batch_response(100, "1.0.0"), batch_response(1, "1.1.0"))
    with pytest.raises(ApiError, match="model changed during the run"):
        c.predict_many([{}] * 101)
