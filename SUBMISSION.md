# IE 7374 MLOps: Streamlit Lab submission

**Repo:** https://github.com/keithfernandes12/IE-7374-MLOps-Lab06

**Commits:**
- [`d1654c5`](https://github.com/keithfernandes12/IE-7374-MLOps-Lab06/commit/d1654c5): the original lab as published, in `baseline/`, with the Iris FastAPI backend it calls and what I found running it
- [`1ba1b1d`](https://github.com/keithfernandes12/IE-7374-MLOps-Lab06/commit/1ba1b1d): a multi-page Streamlit dashboard for my Lab 03 California Housing API, with tests, Docker Compose and CI

## What I did

1. **Ran the original lab** (`baseline/`): trained the Iris model, started the FastAPI backend and `streamlit run Dashboard.py`. Default sliders predict setosa and the lab's `test.json` predicts virginica. Testing it turned up six problems: a non-200 health check draws a green box containing `DeltaGenerator(...)`, a read timeout crashes the page, a malformed upload replaces the page with a traceback, out-of-range uploads (the lab's own `test.json` has sepal length 2.5, below anything in training) get no warning, the dashboard checks the backend's disk for the model file, and every request to `localhost` takes ~2 s on Windows (IPv6 fallback, measured 2.04 s vs 0.02 s for `127.0.0.1`).
2. **Built a dashboard for my own API** (Lab 03's California Housing model, copied unchanged into `api/`):
   - Three pages with `st.navigation`: **Predict** (form, 6 real block-group presets with their true value, API warnings, map, session history with CSV download), **Batch predictions** (CSV/JSON upload up to 5,000 rows, per-row validation, batches of 100 with a progress bar, MAE/RMSE when true values are present, map and CSV download) and **Model** (test metrics, CV comparison, the ranges behind the warnings)
   - The dashboard only talks HTTP: an `ApiError` with a readable message for every failure, the backend's own `model_loaded` flag instead of a disk check, `API_URL` configurable
   - Health check and model info cached, so Streamlit's rerun-on-every-click doesn't hit the API each time
   - Separate requirements, Dockerfiles and tests for the API and the UI, joined by `docker-compose.yaml` (the UI waits for the API's healthcheck)
   - 13 API tests, 75 UI tests (unit tests plus Streamlit `AppTest` page tests against a stub API) and 28 contract tests against the real API; GitHub Actions runs all three, the last against the Compose containers
3. **Fixed what testing found**, including a preset that submitted a value the form no longer showed (a browser-side form-state issue, fixed by giving the inputs new keys when a preset is picked) and a pickling error after code reloads.

## Results

| Check | Result |
|---|---|
| Predict, default preset (the API's example) | $420,817 vs actual $452,600; matches Lab 03 |
| Median income 14.5 | $437,823 with the MedInc warning; matches Lab 03 |
| Batch, 40 held-out block groups | MAE $33,214, RMSE $47,797, 72% within 20% (model's test MAE: $31,086), 3 rows flagged |
| Batch, file with 4 bad rows | 4 rows listed with the reason, the other 2 predicted |
| API stopped | "Can't reach the API at http://127.0.0.1:8000. Is it running?" in the sidebar and on Predict |
| Tests | API 13 passed; UI 75 passed; contract 28 passed against the running API |

Tested locally on Windows with Python 3.12, and with Docker Compose: `docker compose up --build --wait` starts both
containers healthy, the dashboard container reaches the API over the Compose network, the 28 contract tests pass
against the API container, and the dashboard at http://localhost:8501 predicts $420,817 for the API's example. CI
repeats the Compose and contract checks on every push.

## Lesson learned

A front end and its model API are separate services and should be treated that way. The original dashboard reached
into the API's folder to check for the model file and shared one `requirements.txt` with it. Both break as soon as the
two are deployed apart. Here the dependency conflict made the point concrete: current Streamlit and the course's FastAPI
can't even be installed together. Keeping them separate meant duplicating the input rules in the UI, so the contract
tests check those rules against the live API. Otherwise the UI's copy could drift out of date and nobody would notice
until users got confusing errors.

The [README](README.md) has setup steps, a side-by-side comparison with the original, screenshots and the full
verification table.
