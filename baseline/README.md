# Baseline: the original Streamlit lab

The course [Streamlit Lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/Streamlit_Labs) as published
(course repo at commit `e2d9cae`), unchanged. The dashboard talks to the Iris API from the
[FastAPI Lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs), so both are here, in the
same folder layout as the course repo. `Dashboard.py` looks for the model at `../../FastAPI_Labs/model/iris_model.pkl`.

```
baseline/
├── FastAPI_Labs/src/       data.py, train.py, predict.py, main.py (Iris Decision Tree API)
└── Streamlit_Labs/
    ├── src/Dashboard.py    the Streamlit dashboard
    ├── data/test.json      sample upload file
    └── requirements.txt    scikit-learn 1.5.1, fastapi[all] 0.111.1, streamlit 1.37.0
```

## How to run it

Needs Python 3.9–3.12 (scikit-learn 1.5.1 has no installers for 3.13+). Tested with Python 3.12 on Windows.

```bash
python -m venv .venv-baseline
.venv-baseline\Scripts\activate                # macOS/Linux: source .venv-baseline/bin/activate
pip install -r baseline/Streamlit_Labs/requirements.txt

cd baseline/FastAPI_Labs/src
python train.py                                # writes ../model/iris_model.pkl
uvicorn main:app --port 8000                   # terminal 1

cd baseline/Streamlit_Labs/src
streamlit run Dashboard.py                     # terminal 2, http://localhost:8501
```

## What I saw

| Test | Result |
|---|---|
| Default sliders (4.3, 2.0, 1.0, 0.1) → Predict | "The flower predicted is: setosa" |
| Upload the lab's `test.json` → Predict | "virginica", with no warning, although `sepal_length = 2.5` is far below anything in the training data (4.3–7.9) |
| Upload a malformed JSON file | The page is replaced by a `JSONDecodeError` traceback |
| Backend returns a non-200 status (tested with Streamlit's `AppTest` and a mocked response) | A yellow warning **and** a green "success" box whose text is `DeltaGenerator(_root_container=1, ...)` |
| Health check gets a read timeout (`AppTest`, mocked) | Uncaught `ReadTimeout`; the page shows a traceback |

| Slider prediction | `test.json` upload | Malformed upload |
|---|---|---|
| ![](../assets/baseline_dashboard.jpg) | ![](../assets/baseline_json_upload.jpg) | ![](../assets/baseline_bad_json.jpg) |

## Problems found

1. **Health-check bug.** `st.success("Backend online ✅" if ok else st.warning("Problem connecting 😭"))` calls
   `st.warning` *inside* `st.success`, so a non-200 response draws both boxes, and the green one shows the
   `DeltaGenerator` object as text.
2. **Every click takes about 4 seconds on Windows.** `localhost` resolves to IPv6 `::1` first, but uvicorn only listens
   on IPv4 `127.0.0.1`, so each request waits ~2 s before falling back (measured: 2.04 s to `localhost`, 0.02 s to
   `127.0.0.1`). The dashboard makes two requests per click: the health check, which runs again on every widget
   change, and the prediction.
3. **Uploads are not validated.** A malformed file crashes the page, a file without the `input_test` key raises a
   `KeyError` on Predict, and out-of-range values are sent to the model without any warning.
4. **The frontend checks the backend's disk.** Before predicting, the dashboard checks that `iris_model.pkl` exists at a
   path inside the FastAPI lab folder. That only works when both run from the same checkout; with the API in a
   container or on another machine, Predict always says "Model not found". The API should report whether its model is
   loaded.
5. **Only `requests.ConnectionError` is caught** in the health check. A connect timeout is a subclass of it and is
   handled, but a read timeout (the backend accepts the connection and then doesn't answer within 5 s) is not: with a
   mocked `requests.ReadTimeout`, the page crashes with a traceback instead of showing "Backend offline".
6. **The API URL is hard-coded** (`http://localhost:8000`), so the dashboard can't point at a different host without
   editing the code.
