"""Batch predictions page: upload a CSV or JSON file of block groups."""
from pathlib import Path

import streamlit as st

from api_client import ApiError
from scoring import accuracy, dot_size_m, price_colors, run_batch
from common import api_url, get_client, usd
from features import FEATURE_NAMES, MAX_UPLOAD_ROWS, TARGET_COLUMN, UploadError, parse_upload, template_csv, \
    validate_frame

SAMPLE_FILE = Path(__file__).resolve().parent.parent / "sample_data" / "block_groups.csv"

st.title("Batch predictions")
st.write(f"Upload a CSV or JSON file with one block group per row (up to {MAX_UPLOAD_ROWS:,} rows). "
         "Every row is checked first: rows the API would reject are listed with the reason, and the rest are sent "
         "in batches of 100. If the file has a `median_house_value` column (true values in USD), the page also "
         "reports how far off the predictions are.")

c1, c2, _ = st.columns([1, 1, 2])
c1.download_button("Download a template", template_csv(), "template.csv", "text/csv",
                   help="The column names and one example row.")
c2.download_button("Download sample data", SAMPLE_FILE.read_bytes(), "block_groups.csv", "text/csv",
                   help="40 real block groups the model was not trained on, with their true values.")

with st.expander("File format"):
    st.markdown(
        "**Columns** (any order, either name, any letter case):\n\n"
        "| API name | Dataset name |\n|---|---|\n"
        "| med_inc | MedInc |\n| house_age | HouseAge |\n| ave_rooms | AveRooms |\n| ave_bedrms | AveBedrms |\n"
        "| population | Population |\n| ave_occup | AveOccup |\n| latitude | Latitude |\n| longitude | Longitude |\n\n"
        "Optional: `median_house_value`, the true value **in USD**, to measure the error. Other columns are "
        "ignored.\n\n"
        "**JSON** may be a list of rows, the API's batch body `{\"samples\": [...]}`, or one row.")

upload = st.file_uploader("Block groups file", type=["csv", "json"])
if not upload:
    st.stop()

try:
    frame = parse_upload(upload.name, upload.getvalue())
except UploadError as e:
    st.error(str(e), icon="📄")
    st.stop()

valid, invalid = validate_frame(frame)
st.write(f"**{len(frame):,} rows**: {len(valid):,} ready, {len(invalid):,} with problems.")
if len(invalid):
    with st.expander(f"Rows that will be skipped ({len(invalid)})", expanded=len(invalid) <= 10):
        st.dataframe(invalid, hide_index=True, column_config={"row": "Row in file", "problems": "Problems"})
if valid.empty:
    st.stop()

# Results are kept per file, so changing a widget (which reruns the script) doesn't call the API again
run_key = f"batch_results_{upload.file_id}"
if run_key not in st.session_state:
    slot = st.empty()
    if not slot.button(f"Predict {len(valid):,} rows", type="primary"):
        st.stop()
    slot.empty()
    progress = st.progress(0.0, text="Predicting...")
    try:
        st.session_state[run_key] = run_batch(
            get_client(api_url()), valid,
            on_progress=lambda done, total: progress.progress(done / total, text=f"Predicted {done:,} of {total:,}"))
    except ApiError as e:
        progress.empty()
        st.error(e.message, icon="🚫")
        st.stop()
    progress.empty()

results, version = st.session_state[run_key]
flagged = int((results["warning_count"] > 0).sum())
st.subheader("Results")
m = st.columns(4)
m[0].metric("Rows predicted", f"{len(results):,}")
m[1].metric("Median prediction", usd(results["predicted_usd"].median()))
m[2].metric("Rows with warnings", f"{flagged:,}", help="Inputs outside the 1st-99th percentile of training data, "
            "or a prediction at the dataset's $500k cap. These predictions are less reliable.")
m[3].metric("Model version", version)

scores = accuracy(results)
if scores:
    a = st.columns(4)
    a[0].metric("Rows with a true value", f"{scores['n']:,}")
    a[1].metric("Mean absolute error", usd(scores["mae_usd"]))
    a[2].metric("RMSE", usd(scores["rmse_usd"]))
    a[3].metric("Within 20% of true value", f"{scores['within_20pct']:.0%}")

st.map(results.assign(color=price_colors(results["predicted_usd"])),
       latitude="latitude", longitude="longitude", color="color", size=dot_size_m(results))
st.caption("Each dot is a block group, colored from blue (lowest predicted value in the file) to red (highest).")

# Results first, then the inputs they came from
columns = ["row", "predicted_usd", *([TARGET_COLUMN, "error_usd"] if TARGET_COLUMN in results else []),
           "warning_count", "warnings", *FEATURE_NAMES]
st.dataframe(results[columns], hide_index=True, column_config={
    "row": "Row",
    TARGET_COLUMN: st.column_config.NumberColumn("Actual", format="dollar"),
    "predicted_usd": st.column_config.NumberColumn("Predicted", format="dollar"),
    "error_usd": st.column_config.NumberColumn("Error", format="dollar"),
    "warning_count": "Warnings",
    "warnings": st.column_config.TextColumn("Warning text", width="large"),
})
st.download_button("Download results CSV", results[columns].assign(model_version=version).to_csv(index=False),
                   f"predictions_{Path(upload.name).stem}.csv", "text/csv", type="primary")
