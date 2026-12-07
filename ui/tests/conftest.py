import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import streamlit as st

MODEL_INFO = json.loads((Path(__file__).parent / "fixtures" / "model_info.json").read_text())


class StubApi:
    """
    A stand-in for the housing API on a random local port, so page tests exercise the real HTTP path.
    Predictions are med_inc * $50,000, with a warning above med_inc 10.
    """

    def __init__(self):
        self.model_loaded = True
        self.requests = []          # (method, path, body)
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                stub.requests.append(("GET", self.path, None))
                if self.path == "/":
                    self._send(200, {"status": "healthy", "model_loaded": stub.model_loaded})
                elif self.path == "/model/info" and stub.model_loaded:
                    self._send(200, MODEL_INFO)
                else:
                    self._send(503, {"detail": "Model is not loaded. Run src/train.py and restart the API."})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append(("POST", self.path, body))
                if not stub.model_loaded:
                    return self._send(503, {"detail": "Model is not loaded. Run src/train.py and restart the API."})
                if self.path == "/predict":
                    self._send(200, {**stub.predict(body), "model_version": "1.0.0"})
                elif self.path == "/predict/batch":
                    self._send(200, {"model_version": "1.0.0",
                                     "predictions": [stub.predict(s) for s in body["samples"]]})
                else:
                    self._send(404, {"detail": "Not Found"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def predict(sample):
        warnings = [f"MedInc={sample['med_inc']} is outside the 1st-99th percentile"] if sample["med_inc"] > 10 else []
        return {"median_house_value": sample["med_inc"] * 50_000, "warnings": warnings}

    def posts(self, path):
        return [body for method, p, body in self.requests if method == "POST" and p == path]


@pytest.fixture(autouse=True)
def clear_streamlit_caches():
    # Caches live in the process, so one test's cached API answers would leak into the next
    st.cache_data.clear()
    st.cache_resource.clear()
    yield


@pytest.fixture
def stub_api(monkeypatch):
    api = StubApi()
    monkeypatch.setenv("API_URL", api.url)
    yield api
    api.server.shutdown()


@pytest.fixture
def offline_api(monkeypatch):
    """API_URL pointing at a local port nothing listens on."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("API_URL", f"http://127.0.0.1:{port}")
