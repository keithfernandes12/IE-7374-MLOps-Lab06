"""Run the real Streamlit app headlessly with AppTest, against the stub API from conftest.py."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from presets import PRESETS

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def open_app(page=None):
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    if page:
        at.switch_page(page).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def submit(at):
    next(b for b in at.button if b.label == "Predict price").click().run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def set_input(at, name, value):
    at.number_input(key=f"input_{name}_{at.session_state['form_rev']}").set_value(value)


def test_sidebar_shows_api_online(stub_api):
    at = open_app()
    assert at.sidebar.success[0].value == "API online, model loaded"
    assert at.sidebar.caption[0].value == "Model 1.0.0 · hist gradient boosting"


def test_reruns_use_the_cached_health_check(stub_api):
    at = open_app()
    set_input(at, "house_age", 30)
    at.run()
    set_input(at, "house_age", 31)
    at.run()
    assert sum(1 for m, p, _ in stub_api.requests if p == "/") == 1


def test_predict_default_preset(stub_api):
    at = submit(open_app())
    [sent] = stub_api.posts("/predict")
    assert sent == {k: float(v) for k, v in PRESETS["Berkeley (API example)"]["values"].items()}
    metric = at.metric[0]
    assert metric.label == "Predicted median value · Berkeley (API example)"
    assert metric.value == "$416,260"                 # 8.3252 * 50,000
    assert metric.delta == "-$36,340 vs actual"       # actual $452,600
    assert at.success[0].value.startswith("All inputs are within")
    assert len(at.session_state["history"]) == 1


def test_editing_a_value_makes_it_custom_and_shows_api_warnings(stub_api):
    at = open_app()
    set_input(at, "med_inc", 14.5)
    submit(at)
    assert stub_api.posts("/predict")[0]["med_inc"] == 14.5
    assert at.metric[0].label == "Predicted median value · Custom values"
    assert at.metric[0].delta == ""                   # no true value for custom input
    assert at.warning[0].value.startswith("MedInc=14.5 is outside")


def test_choosing_a_preset_replaces_typed_values(stub_api):
    at = open_app()
    set_input(at, "med_inc", 14.5)
    submit(at)
    at.selectbox(key="preset").set_value("Fresno").run()
    submit(at)
    assert stub_api.posts("/predict")[1] == {k: float(v) for k, v in PRESETS["Fresno"]["values"].items()}
    assert at.metric[0].label.endswith("Fresno")


def test_bedrooms_above_rooms_is_caught_before_calling_the_api(stub_api):
    at = open_app()
    set_input(at, "ave_bedrms", 9.0)
    submit(at)
    assert stub_api.posts("/predict") == []
    assert "ave_bedrms cannot be greater than ave_rooms" in at.error[0].value
    assert not at.metric


def test_api_offline(offline_api):
    at = open_app()
    assert "Can't reach the API" in at.sidebar.error[0].value
    submit(at)
    assert "Can't reach the API" in at.error[0].value
    assert not at.metric


def test_api_without_model(stub_api):
    stub_api.model_loaded = False
    at = open_app()
    assert "no model is loaded" in at.sidebar.warning[0].value
    submit(at)
    assert at.error[0].value.startswith("Model is not loaded")


def test_check_again_refreshes_the_status(stub_api):
    stub_api.model_loaded = False
    at = open_app()
    assert at.sidebar.warning
    stub_api.model_loaded = True
    at.sidebar.button[0].click().run()
    assert at.sidebar.success[0].value == "API online, model loaded"


def test_history_clear(stub_api):
    at = submit(submit(open_app()))
    assert len(at.session_state["history"]) == 2
    next(b for b in at.button if b.label == "Clear history").click().run()
    assert at.session_state["history"] == [] and not at.metric


def test_model_page(stub_api):
    at = open_app("views/model.py")
    assert [m.value for m in at.metric] == ["0.844", "$31,086", "$46,219"]
    cv = at.dataframe[0].value
    assert cv["model"].tolist()[0] == "hist gradient boosting (served)"


def test_model_page_offline(offline_api):
    at = open_app("views/model.py")
    assert at.error[0].value.startswith("Model details are not available")


def test_batch_page_waits_for_a_file(stub_api):
    # AppTest can't upload files; the upload logic is tested in test_features.py and test_scoring.py
    at = open_app("views/batch.py")
    assert at.title[0].value == "Batch predictions"
    assert not stub_api.posts("/predict/batch")
