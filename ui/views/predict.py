"""Predict page: one block group from a form."""
import pandas as pd
import streamlit as st

from api_client import ApiError
from common import api_url, get_client, model_info, usd
from features import BY_NAME, row_problems
from presets import DEFAULT_PRESET, PRESETS

CUSTOM = "Custom values"
GROUPS = {
    "Location": ["latitude", "longitude"],
    "Neighborhood": ["med_inc", "house_age", "population"],
    "Households": ["ave_rooms", "ave_bedrms", "ave_occup"],
}


def key(name):
    # The revision number is part of the key; see load_preset
    return f"input_{name}_{st.session_state['form_rev']}"


def load_preset():
    """
    Callback for the preset box: fill the form with the preset's values.

    Setting st.session_state for the existing widgets is not enough inside a form: a value the user typed stays
    pending in the browser and is what the next submit sends, although the box shows the preset's value. New
    keys make Streamlit draw new widgets, so nothing stale can be submitted.
    """
    preset = PRESETS.get(st.session_state["preset"])
    if preset:
        st.session_state["form_rev"] += 1
        for name, value in preset["values"].items():
            st.session_state[key(name)] = float(value)


def help_text(feature, ranges):
    text = feature.help
    if ranges and feature.dataset_name in ranges:
        r = ranges[feature.dataset_name]
        text += f". Typical range (1st-99th percentile of training data): {r['p1']:g} to {r['p99']:g}."
    return text


# Streamlit forgets a page's widget values when you leave it, so put the defaults back on each visit
st.session_state.setdefault("preset", DEFAULT_PRESET)
st.session_state.setdefault("history", [])
st.session_state.setdefault("form_rev", 0)
for name, value in PRESETS[DEFAULT_PRESET]["values"].items():
    st.session_state.setdefault(key(name), float(value))

st.title("California house price estimate")
st.write("Estimate the **median house value** of a census block group (a neighborhood of roughly 600 to 3,000 "
         "people) from 1990 census data. Start from a real block group or enter your own values.")

url = api_url()
info = model_info(url)
ranges = info["feature_ranges"] if info else None

st.selectbox("Start from", [*PRESETS, CUSTOM], key="preset", on_change=load_preset,
             help="Real block groups, with their true 1990 value. Editing a value below makes it a custom input.")

with st.form("predict_form"):
    for column, (group, names) in zip(st.columns(len(GROUPS)), GROUPS.items()):
        with column:
            st.markdown(f"##### {group}")
            for name in names:
                f = BY_NAME[name]
                st.number_input(f.label, min_value=float(f.widget_min), max_value=float(f.hi), step=f.step,
                                format=f.fmt, key=key(name), help=help_text(f, ranges))
    submitted = st.form_submit_button("Predict price", type="primary")

if submitted:
    sample = {name: st.session_state[key(name)] for name in BY_NAME}
    preset = PRESETS.get(st.session_state["preset"])
    # A preset's true value only applies if the inputs weren't edited after picking it
    actual = preset["actual"] if preset and all(
        abs(sample[n] - v) < 1e-9 for n, v in preset["values"].items()) else None
    label = st.session_state["preset"] if actual is not None else CUSTOM
    problems = row_problems(sample)
    if problems:
        st.session_state.pop("last", None)
        st.error("Fix these inputs first: " + "; ".join(problems), icon="✋")
    else:
        try:
            with st.spinner("Asking the model..."):
                result = get_client(url).predict(sample)
        except ApiError as e:
            st.session_state.pop("last", None)
            st.error(e.message, icon="🚫")
        else:
            st.session_state["last"] = {"sample": sample, "result": result, "actual": actual, "label": label}
            st.session_state["history"].append({
                "input": label, **sample, "predicted_usd": round(result["median_house_value"]),
                "actual_usd": actual, "warnings": len(result["warnings"]), "model_version": result["model_version"],
            })
            st.toast(f"Predicted {usd(result['median_house_value'])}", icon="🏠")

last = st.session_state.get("last")
if last:
    result, actual, sample = last["result"], last["actual"], last["sample"]
    st.divider()
    left, right = st.columns([2, 3])
    with left:
        price = result["median_house_value"]
        delta = f"{usd(price - actual, signed=True)} vs actual" if actual is not None else None
        st.metric(f"Predicted median value · {last['label']}", usd(price), delta=delta, delta_color="off")
        if actual is not None:
            st.caption(f"Actual 1990 value: {usd(actual)} ({abs(price - actual) / actual:.0%} off).")
        if info:
            st.caption(f"Typical error on unseen block groups: ±{usd(info['test_metrics']['mae_usd'])} (test MAE).")
        st.caption(f"Model version {result['model_version']}")
        for warning in result["warnings"]:
            st.warning(warning, icon="⚠️")
        if not result["warnings"]:
            st.success("All inputs are within the range the model was trained on.", icon="👍")
    with right:
        st.map(pd.DataFrame({"lat": [sample["latitude"]], "lon": [sample["longitude"]]}),
               zoom=10, size=500, color="#e0352b")

if st.session_state["history"]:
    with st.expander(f"This session's predictions ({len(st.session_state['history'])})"):
        history = pd.DataFrame(st.session_state["history"])
        st.dataframe(history, hide_index=True, column_config={
            "predicted_usd": st.column_config.NumberColumn("Predicted", format="dollar"),
            "actual_usd": st.column_config.NumberColumn("Actual", format="dollar"),
        })
        c1, c2 = st.columns(2)
        c1.download_button("Download CSV", history.to_csv(index=False), "predictions.csv", "text/csv")
        if c2.button("Clear history"):
            st.session_state["history"] = []
            st.session_state.pop("last", None)
            st.rerun()
