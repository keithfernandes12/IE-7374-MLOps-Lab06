"""Streamlit helpers shared by the pages: the API client, cached API calls and formatting."""
import os

import streamlit as st

from api_client import ApiError, HousingApiClient

# 127.0.0.1 rather than localhost: on Windows "localhost" tries IPv6 first and every request waits ~2 s for the
# fallback, because uvicorn only listens on IPv4 (see baseline/README.md). In Docker this is http://api:8000.
DEFAULT_API_URL = "http://127.0.0.1:8000"


def api_url():
    return os.getenv("API_URL", DEFAULT_API_URL).rstrip("/")


@st.cache_resource
def get_client(base_url):
    """One client (and HTTP session) per API URL, shared by all users and reruns."""
    return HousingApiClient(base_url)


# Streamlit reruns the whole script on every widget change. Caching keeps those reruns from calling the API:
# the health check is refreshed at most every 15 s, model info every 5 minutes (it only changes on redeploy).
# The status uses cache_resource, which keeps the (immutable) object as is: cache_data pickles it, and that
# breaks when Streamlit reloads api_client.py after an edit (the cached class is no longer the module's class).
@st.cache_resource(ttl=15, show_spinner=False)
def backend_status(base_url):
    return get_client(base_url).status()


@st.cache_data(ttl=300, show_spinner=False)
def _model_info(base_url):
    return get_client(base_url).model_info()


def model_info(base_url):
    """GET /model/info, or None if the API can't provide it. Errors are not cached, so a retry can succeed."""
    try:
        return _model_info(base_url)
    except ApiError:
        return None


def refresh():
    """Forget cached API answers, e.g. after the API was started or retrained."""
    backend_status.clear()
    _model_info.clear()


def usd(value, signed=False):
    """Format dollars: usd(1234.5) -> "$1,235"; usd(-50, signed=True) -> "-$50" (sign first, as st.metric expects)."""
    sign = "-" if value < 0 else ("+" if signed else "")
    return f"{sign}${abs(value):,.0f}"
