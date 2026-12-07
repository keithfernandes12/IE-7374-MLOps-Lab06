"""
Entry point: `streamlit run app.py`. Draws the sidebar (backend status) and runs the selected page.

st.navigation runs this file on every page, so the sidebar is written once here instead of in each page file,
and page titles and icons are set explicitly instead of being taken from file names (pages/1_Predict.py).
"""
import streamlit as st

from common import api_url, backend_status, model_info, refresh

st.set_page_config(page_title="California Housing Prices", page_icon="🏠", layout="wide")

pages = st.navigation([
    st.Page("views/predict.py", title="Predict", icon="🏠", default=True),
    st.Page("views/batch.py", title="Batch predictions", icon="📄"),
    st.Page("views/model.py", title="Model", icon="📊"),
])

with st.sidebar:
    url = api_url()
    status = backend_status(url)
    if status.state == "ok":
        st.success(status.message, icon="✅")
        info = model_info(url)
        if info:
            st.caption(f"Model {info['model_version']} · {info['model_name'].replace('_', ' ')}")
    elif status.state == "no_model":
        st.warning(status.message, icon="⚠️")
    else:
        st.error(status.message, icon="🔌")
    st.caption(f"API: `{url}`")
    if st.button("Check again", icon="🔄"):
        refresh()
        st.rerun()

pages.run()
