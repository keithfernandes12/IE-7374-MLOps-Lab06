"""Model page: what the API is serving, from GET /model/info."""
import pandas as pd
import streamlit as st

from common import api_url, model_info, usd
from features import FEATURES

st.title("The model")

info = model_info(api_url())
if not info:
    st.error("Model details are not available: the API is offline or has no model loaded. "
             "See the status in the sidebar.", icon="🔌")
    st.stop()

name = info["model_name"].replace("_", " ")
st.write(f"The API serves a **{name}** model, version **{info['model_version']}**, trained "
         f"{info['trained_at'][:10]} with scikit-learn {info['sklearn_version']} on {info['n_train']:,} block groups. "
         f"It was scored once on {info['n_test']:,} block groups it never saw during training or model selection.")

t = info["test_metrics"]
m = st.columns(3)
m[0].metric("R² on the test set", f"{t['r2']:.3f}", help="Share of the variation in house values the model explains.")
m[1].metric("Mean absolute error", usd(t["mae_usd"]), help="Average size of the error on the test set.")
m[2].metric("RMSE", usd(t["rmse_usd"]), help="Like the MAE, but large errors count more.")

st.subheader("How it was chosen")
st.write("Three candidates were scored with 5-fold cross-validation on the training data. "
         "The one with the lowest error was refit on all training data and is what the API serves.")
unit = info.get("target_unit_usd", 100_000)
cv = pd.DataFrame([{"model": k.replace("_", " ") + (" (served)" if k == info["model_name"] else ""),
                    "CV RMSE (USD)": round(v["rmse_mean"] * unit), "± (USD)": round(v["rmse_std"] * unit)}
                   for k, v in info["cv_rmse"].items()]).sort_values("CV RMSE (USD)")
st.dataframe(cv, hide_index=True, width="content", column_config={
    "CV RMSE (USD)": st.column_config.NumberColumn(format="dollar"),
    "± (USD)": st.column_config.NumberColumn(format="dollar"),
})

st.subheader("When predictions come with a warning")
st.write("The API still answers for unusual inputs but adds a warning when a value is outside the range covering "
         "98% of the training data (1st to 99th percentile), where the model has seen little data. It also warns "
         "when a prediction reaches the dataset's cap: values above $500,001 were recorded as $500,001, so the "
         "model can't predict higher.")
ranges = info["feature_ranges"]
st.dataframe(pd.DataFrame([{
    "feature": f.label, "API field": f.name, "typical low (1st pct)": ranges[f.dataset_name]["p1"],
    "typical high (99th pct)": ranges[f.dataset_name]["p99"],
    "allowed by the API": f"{'>' if f.lo_exclusive else '≥'} {f.lo:g} and ≤ {f.hi:g}",
} for f in FEATURES if f.dataset_name in ranges]), hide_index=True)
