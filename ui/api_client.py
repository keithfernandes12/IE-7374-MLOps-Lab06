"""
HTTP client for the California Housing API (api/). No Streamlit code here, so it can be tested on its own.

Every failure is raised as ApiError with a message that can be shown to the user as-is: the pages never see a
raw requests exception or traceback.
"""
from dataclasses import dataclass

import requests

BATCH_LIMIT = 100                 # the API's /predict/batch accepts 1-100 samples
DEFAULT_TIMEOUT = (3.05, 30)      # (connect, read) seconds


class ApiError(Exception):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class BackendStatus:
    state: str                    # "ok", "no_model" or "offline"
    message: str


class HousingApiClient:
    def __init__(self, base_url, timeout=DEFAULT_TIMEOUT, session=None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        # One session reuses the TCP connection across requests instead of opening a new one each time
        self.session = session or requests.Session()

    def status(self):
        """
        Check the API's health route.
        Returns:
            BackendStatus: "ok" when the API is up with a model, "no_model" when it is up but has no model
                (its prediction routes return 503), "offline" when it can't be reached or answers oddly.
        """
        try:
            body = self._request("GET", "/")
        except ApiError as e:
            return BackendStatus("offline", e.message)
        if body.get("model_loaded") is True:
            return BackendStatus("ok", "API online, model loaded")
        if body.get("model_loaded") is False:
            return BackendStatus("no_model", "API online, but no model is loaded. Run api/src/train.py and restart the API.")
        return BackendStatus("offline", f"Unexpected answer from {self.base_url}/: {body}")

    def model_info(self):
        """Return GET /model/info: version, training date, metrics and feature ranges of the served model."""
        return self._request("GET", "/model/info")

    def predict(self, sample):
        """
        Predict one block group.
        Args:
            sample (dict): The 8 API fields.
        Returns:
            dict: {"median_house_value": float (USD), "warnings": [str], "model_version": str}
        """
        return self._request("POST", "/predict", json=sample)

    def predict_many(self, samples, on_progress=None):
        """
        Predict any number of block groups, sending them in chunks of BATCH_LIMIT to /predict/batch.
        Args:
            samples (list[dict]): Samples that already passed features.row_problems; one invalid sample makes the
                API reject its whole chunk.
            on_progress (callable): Called as on_progress(done, total) after each chunk.
        Returns:
            predictions (list[dict]), model_version (str): One {"median_house_value", "warnings"} per sample,
                in order.
        Raises:
            ApiError: If any chunk fails, or chunks were answered by different model versions (the model was
                swapped mid-run, so the results would mix two models).
        """
        predictions, versions = [], set()
        for start in range(0, len(samples), BATCH_LIMIT):
            chunk = samples[start:start + BATCH_LIMIT]
            try:
                body = self._request("POST", "/predict/batch", json={"samples": chunk})
            except ApiError as e:
                if not start:
                    raise
                raise ApiError(f"Rows {start + 1}-{start + len(chunk)}: {e.message}", e.status_code) from None
            predictions.extend(body["predictions"])
            versions.add(body["model_version"])
            if on_progress:
                on_progress(len(predictions), len(samples))
        if len(versions) > 1:
            raise ApiError(f"The model changed during the run ({', '.join(sorted(versions))}); run it again.")
        return predictions, versions.pop() if versions else None

    def _request(self, method, path, json=None):
        url = self.base_url + path
        try:
            response = self.session.request(method, url, json=json, timeout=self.timeout)
        except requests.Timeout:
            raise ApiError(f"The API at {self.base_url} did not answer in time. It may be overloaded; try again.") from None
        except requests.ConnectionError:
            raise ApiError(f"Can't reach the API at {self.base_url}. Is it running?") from None
        except requests.RequestException as e:
            raise ApiError(f"Request to {url} failed: {e}") from None

        if response.status_code == 422:
            raise ApiError("The API rejected the input: " + _validation_message(response), 422)
        if response.status_code == 503:
            raise ApiError(_detail(response) or "The API has no model loaded.", 503)
        if not response.ok:
            detail = _detail(response)
            raise ApiError(f"The API returned HTTP {response.status_code}" + (f": {detail}" if detail else "."),
                           response.status_code)
        try:
            return response.json()
        except ValueError:
            raise ApiError(f"The API at {url} returned something that is not JSON.", response.status_code) from None


def _detail(response):
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        return None
    return detail if isinstance(detail, str) else None


def _validation_message(response):
    """Turn FastAPI's 422 body into one line, e.g. "latitude: Input should be less than or equal to 42"."""
    try:
        errors = response.json()["detail"]
        parts = []
        for err in errors:
            loc = [str(p) for p in err.get("loc", []) if p != "body"]
            if len(loc) >= 2 and loc[0] == "samples" and loc[1].isdigit():
                loc = [f"sample {int(loc[1]) + 1}"] + loc[2:]
            msg = err.get("msg", "invalid value").removeprefix("Value error, ")
            parts.append(f"{', '.join(loc)}: {msg}" if loc else msg)
        return "; ".join(parts)
    except (ValueError, KeyError, TypeError, AttributeError):
        return response.text[:300]
