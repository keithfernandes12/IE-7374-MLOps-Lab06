# Lab 06 – Streamlit: Dashboard for the California Housing API

[![CI](https://github.com/keithfernandes12/IE-7374-MLOps-Lab06/actions/workflows/ci.yml/badge.svg)](https://github.com/keithfernandes12/IE-7374-MLOps-Lab06/actions/workflows/ci.yml)

Based on the course [Streamlit Lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/Streamlit_Labs).
The course lab puts a Streamlit front end on the Iris API from the FastAPI lab. I first ran it as published
([`baseline/`](baseline/), with what I found in [baseline/README.md](baseline/README.md)), then did the same for my own
FastAPI lab: a multi-page dashboard for the **California Housing price API** from
[Lab 03](https://github.com/keithfernandes12/IE-7374-MLOps-Lab03). It predicts one block group from a form or a whole
file at once, shows the API's input warnings, and explains the model it is talking to. The API and the dashboard run as
two services with their own dependencies, tests and Docker images.

## What I changed from the original lab

| Area | Original lab | This version |
|---|---|---|
| Backend | Iris Decision Tree (FastAPI lab) | California Housing gradient boosting model (my Lab 03 API, copied unchanged into `api/`) |
| Pages | One page | Three pages with `st.navigation`: **Predict**, **Batch predictions**, **Model** |
| Single prediction | 4 sliders, result text | A form with 8 inputs grouped by topic, 6 real block-group presets with their true 1990 value, predicted price vs actual, API warnings, a map, a session history with CSV download |
| File upload | One JSON sample, no validation; a malformed file crashes the page | CSV or JSON with any number of rows (up to 5,000); every row checked against the API's rules first; bad rows listed with the reason; good rows sent in batches of 100 with a progress bar; accuracy metrics if the file has true values; map and CSV download of the results |
| Model information | None | Test R², MAE, RMSE, the cross-validation comparison and the input ranges behind the warnings, from `GET /model/info` |
| Backend status | Bug: a non-200 answer showed a warning *and* a green box containing `DeltaGenerator(...)`; a read timeout crashed the page | Three states (online, online without a model, offline) with a clear message; every network error and HTTP status handled |
| "Model found?" check | Looks for `iris_model.pkl` on the dashboard's own disk, which fails when the API runs elsewhere | Asks the API (`model_loaded` in `GET /`); the API's 503 message is shown if it has no model |
| Speed | Health check on every widget change, each ~2 s on Windows (`localhost` → IPv6 fallback) | Health check cached for 15 s, model info for 5 min, one reused HTTP session, `127.0.0.1` by default |
| Configuration | URL hard-coded to `http://localhost:8000` | `API_URL` environment variable |
| Code structure | Everything in one script | HTTP client, validation and batch logic in plain Python modules; pages only draw |
| Dependencies | One `requirements.txt` for API and UI | Separate `api/` and `ui/` requirements: current Streamlit (1.68) can't be installed next to the course's FastAPI 0.111.1 (see [Problems found](#problems-found-along-the-way)) |
| Tests | None | 13 API tests, 75 UI tests (unit + Streamlit `AppTest` page tests against a stub API), 28 contract tests against the real API |
| Packaging | Two local processes | Two Docker images and `docker-compose.yaml`; the dashboard waits for the API's healthcheck |
| CI | None | GitHub Actions: API tests, UI tests, then both containers with Compose plus the contract tests |

## Files

```
api/                        Lab 03's California Housing API (code and model unchanged, Lab 03 commit 3c531d8)
├── src/                    config, data, train, predict, main (FastAPI app)
├── model/                  housing_model.pkl (0.4 MB) + metadata.json served at /model/info
├── tests/test_api.py       Lab 03's API tests
├── requirements.txt        scikit-learn 1.5.1, fastapi[all] 0.111.1
└── Dockerfile

ui/                         the Streamlit dashboard
├── app.py                  entry point: page config, sidebar status, navigation
├── views/
│   ├── predict.py          Predict page
│   ├── batch.py            Batch predictions page
│   └── model.py            Model page
├── api_client.py           HTTP client: every failure becomes an ApiError with a readable message
├── features.py             the 8 features and their API limits, upload parsing and row validation
├── scoring.py              batch run, accuracy metrics, map colors
├── presets.py              6 real block groups with their true value
├── common.py               cached API calls shared by the pages
├── sample_data/            40 held-out block groups (with true values) and a file with deliberate errors
├── tests/                  unit, page (AppTest) and contract tests
├── .streamlit/config.toml  headless, no usage stats, no Deploy button
├── requirements.txt        streamlit 1.68.0, requests 2.34.2
└── Dockerfile

baseline/                   the course lab as published, and what I found running it
docker-compose.yaml         runs api + ui
.github/workflows/ci.yml    API tests, UI tests, Compose + contract tests
assets/                     screenshots
```

## The pages

**Predict.** Pick a real block group or type your own values. The presets are held-out rows the model never trained on
(plus the API's documented example), so the page can show how far off the prediction is. Values the API would reject
are caught before sending, values the API accepts but finds unusual come back with a warning, and the location is
shown on a map. Each prediction is added to a session history that can be downloaded.

**Batch predictions.** Upload a CSV or JSON file. Column names can be the API's (`med_inc`) or the dataset's (`MedInc`).
Every row is checked first, because the API's batch endpoint rejects the whole request if one row is invalid. Rows with
problems are listed with the reason, and the rest are predicted in batches of 100. If the file has a
`median_house_value` column, the page reports MAE, RMSE and the share of predictions within 20%. Results stay in the
session, so changing a widget doesn't call the API again.

**Model.** What the API is serving: model type and version, training date, test metrics, the cross-validation
comparison that picked it, and the training ranges behind the warnings.

## Design choices

- **The dashboard only talks HTTP.** It never reads the model file or imports the API's code. That is what lets the two
  run in separate containers (or on separate machines) and is why the original "is `iris_model.pkl` on disk?" check had
  to go.
- **Validation in the UI as well as in the API.** The API stays the authority (it rejects bad input with a 422), but
  the batch endpoint is all-or-nothing, so one bad row in a 5,000-row file would otherwise fail everything. Checking
  rows first lets the page skip just the bad ones and say why. To keep the two copies of the rules from drifting
  apart, the contract tests compare the UI's limits with the API's OpenAPI schema and send values at and just past
  every limit to the real API.
- **Plain Python for logic, Streamlit for drawing.** `api_client.py`, `features.py` and `scoring.py` have no Streamlit
  code, so most behaviour is tested with ordinary unit tests; the page tests only check that the pages wire it up.
- **Cache what doesn't change between reruns.** Streamlit reruns the whole script on every interaction. Without
  caching, the original made an HTTP call on every slider move. Now the status is cached for 15 s, model info for
  5 minutes, and the "Check again" button clears both.
- **Errors are messages, not tracebacks.** Every network error, timeout and HTTP status becomes an `ApiError` with
  text meant for the user; a 422 is turned into one line such as `latitude: Input should be less than or equal to 42`.
- **Whole dollars.** The model's typical error is about $31,000, so predictions are shown without cents.

## How to run

The API needs **Python 3.9–3.12** (the course pins scikit-learn 1.5.1, which has no installers for 3.13+). Tested with
Python 3.12 on Windows and Ubuntu (CI). Without Python 3.12, use [Docker](#option-b-docker-compose).

### Option A: Python (two terminals)

The API and the dashboard need separate virtual environments (their dependencies conflict).

**Terminal 1, the API:**

```bash
cd api
python -m venv .venv
.venv\Scripts\activate                      # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn main:app --app-dir src --port 8000  # http://127.0.0.1:8000/docs
```

**Terminal 2, the dashboard:**

```bash
cd ui
python -m venv .venv
.venv\Scripts\activate                      # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py                        # http://localhost:8501
```

The dashboard calls `http://127.0.0.1:8000` unless `API_URL` is set. If PowerShell says running scripts is disabled,
run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

### Option B: Docker Compose

```bash
docker compose up --build                   # dashboard: http://localhost:8501, API: http://localhost:8000/docs
```

## Tests

| Suite | Command | What it covers |
|---|---|---|
| API (13) | `cd api && pytest` | Lab 03's tests: predictions, validation, batch, model info, 503 without a model |
| UI (75) | `cd ui && pytest` | Feature limits and upload parsing (CSV/JSON formats, bad files, bad rows), the HTTP client (every error type, 422 parsing, batching and progress, mixed model versions), batch scoring, and the pages run with Streamlit's `AppTest` against a stub API: predictions, presets, warnings, client-side rejection, API offline, API without a model, history, Model page |
| Contract (28) | `cd ui && CONTRACT_API_URL=http://127.0.0.1:8000 pytest -m contract` | With the real API running: UI fields and limits match the API's OpenAPI schema; UI and API agree at and just past every limit; presets and the sample file predict within the expected error; rows the UI skips are exactly the rows the API rejects; the Predict page shows $420,817 for the API's example |

On Windows PowerShell, set the variable first: `$env:CONTRACT_API_URL = "http://127.0.0.1:8000"`.

CI runs the API and UI suites, then starts both containers with `docker compose up --wait`, checks that the dashboard
container can reach the API over the Compose network, and runs the contract tests against the API container.

## Verifying it works

| Step | Expected result |
|---|---|
| Open the dashboard with the API running | Sidebar: "API online, model loaded", "Model 1.0.0 · hist gradient boosting" |
| Predict with the default preset (Berkeley, the API's example) | **$420,817**, −$31,783 vs the actual $452,600, no warnings (the same value Lab 03 documents) |
| Change median income to 14.5 and predict | **$437,823**, labelled "Custom values", with the warning `MedInc=14.5 is outside the 1st-99th percentile...` (Lab 03's documented value) |
| Choose the Fresno preset and predict | **$87,509** vs the actual $73,000 |
| Set average bedrooms above average rooms | "Fix these inputs first: ave_bedrms cannot be greater than ave_rooms", no API call |
| Batch: upload `ui/sample_data/block_groups.csv` | 40 rows ready → 40 predicted, 3 with warnings, **MAE $33,214**, RMSE $47,797, 72% within 20% (the model's test MAE is $31,086) |
| Batch: upload `ui/sample_data/block_groups_with_errors.csv` | 6 rows: 2 ready, 4 skipped (bedrooms > rooms, latitude 50, missing income, "four"); the 2 good rows are predicted, one with a warning |
| Stop the API and click "Check again" | Sidebar: "Can't reach the API at http://127.0.0.1:8000. Is it running?"; Predict shows the same message instead of a traceback |

**Predict page**

| Form | Preset result with the true value | Warning for an unusual input |
|---|---|---|
| ![](assets/ui_predict_form.jpg) | ![](assets/ui_predict_preset.jpg) | ![](assets/ui_predict_warning.jpg) |

**Batch predictions**

| Results for the sample file | Results table | Rows with problems are skipped, not fatal |
|---|---|---|
| ![](assets/ui_batch_results.jpg) | ![](assets/ui_batch_table.jpg) | ![](assets/ui_batch_errors.jpg) |

| Model page | API stopped: a message, not a traceback |
|---|---|
| ![](assets/ui_model.jpg) | ![](assets/ui_offline.jpg) |

## Problems found along the way

1. **The original lab's bugs** (details in [baseline/README.md](baseline/README.md)): the health check draws a
   `DeltaGenerator(...)` box on a non-200 answer, a read timeout crashes the page, uploads aren't validated, the
   dashboard checks the API's disk for the model, and each request to `localhost` waits ~2 s on Windows because
   uvicorn listens only on IPv4 (measured 2.04 s vs 0.02 s to `127.0.0.1`).
2. **Current Streamlit can't share an environment with the course's FastAPI.** Streamlit 1.68 requires
   `starlette>=0.46`, FastAPI 0.111.1 requires `starlette<0.38`, so pip can't install both. The course pins
   Streamlit 1.37 to make one environment work. I kept the API exactly as Lab 03 built it and gave the dashboard its
   own environment and image, which is also how they'd be deployed.
3. **A preset could submit a value the form no longer showed.** Found while testing in the browser: type 14.5 into
   median income, predict, then pick the Fresno preset. The form showed Fresno's income (2.94), but Predict sent 14.5.
   Inside an `st.form`, a typed value stays pending in the browser even after the code sets `st.session_state`. Fix:
   picking a preset gives the inputs new widget keys, so Streamlit draws fresh widgets with nothing stale. `AppTest`
   runs only the Python side, so the test (`test_choosing_a_preset_replaces_typed_values`) checks the values sent,
   and I re-checked the browser behaviour by hand.
4. **`st.cache_data` broke after editing code.** It pickles cached values; after Streamlit reloaded `api_client.py`,
   the cached `BackendStatus` no longer matched the module's class and the page crashed. The status now uses
   `st.cache_resource`, which stores the object as is.

## Original lab (Iris)

See [baseline/README.md](baseline/README.md): the course files unchanged, how to run them, screenshots, and the
problems listed above.
