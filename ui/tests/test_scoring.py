import math

import pandas as pd
import pytest

from features import FEATURE_NAMES, TARGET_COLUMN
from scoring import accuracy, dot_size_m, price_colors, run_batch


class FakeClient:
    def predict_many(self, samples, on_progress=None):
        preds = [{"median_house_value": s["med_inc"] * 50_000 + 0.4, "warnings": ["w"] if s["med_inc"] > 10 else []}
                 for s in samples]
        return preds, "1.0.0"


def frame(med_incs, actual=None):
    df = pd.DataFrame([{n: 1.0 for n in FEATURE_NAMES} | {"med_inc": m, "latitude": 34.0, "longitude": -118.0}
                       for m in med_incs])
    if actual is not None:
        df[TARGET_COLUMN] = actual
    df.insert(0, "row", range(1, len(df) + 1))
    return df


def test_run_batch_attaches_results():
    results, version = run_batch(FakeClient(), frame([2.0, 12.0], actual=[100_000, 500_000]))
    assert version == "1.0.0"
    assert results["predicted_usd"].tolist() == [100_000, 600_000]      # rounded to whole dollars
    assert results["warning_count"].tolist() == [0, 1]
    assert results["warnings"].tolist() == ["", "w"]
    assert results["error_usd"].tolist() == [0, 100_000]


def test_run_batch_without_true_values():
    results, _ = run_batch(FakeClient(), frame([2.0]))
    assert "error_usd" not in results and accuracy(results) is None


def test_accuracy():
    results = pd.DataFrame({"predicted_usd": [110, 200, 300], TARGET_COLUMN: [100, 100, None]})
    scores = accuracy(results)
    assert scores["n"] == 2                                  # rows without a true value are skipped
    assert scores["mae_usd"] == pytest.approx(55)
    assert scores["rmse_usd"] == pytest.approx(math.sqrt((10 ** 2 + 100 ** 2) / 2))
    assert scores["within_20pct"] == 0.5


def test_dot_size_scales_with_spread_within_limits():
    one_city = pd.DataFrame({"latitude": [34.0, 34.1], "longitude": [-118.0, -118.1]})
    statewide = pd.DataFrame({"latitude": [32.7, 41.0], "longitude": [-124.0, -114.5]})
    single = pd.DataFrame({"latitude": [34.0], "longitude": [-118.0]})
    assert dot_size_m(single) == 200
    assert 100 < dot_size_m(one_city) < dot_size_m(statewide) == 5_000


def test_price_colors_go_from_blue_to_red():
    colors = price_colors([100, 300, 200])
    assert colors[0] == "#3182bdcc" and colors[1] == "#de2d26cc"
    assert len(set(colors)) == 3
    assert price_colors([5, 5]) == [price_colors([0, 5, 10])[1]] * 2    # no spread: middle color, no division by 0
