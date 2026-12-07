"""Batch prediction logic, kept out of the page so it can be tested without a browser."""
import numpy as np
import pandas as pd

from features import FEATURE_NAMES, TARGET_COLUMN


def run_batch(client, valid, on_progress=None):
    """
    Predict every validated row and attach the results.
    Args:
        client (HousingApiClient): API client.
        valid (pandas.DataFrame): First output of features.validate_frame.
        on_progress (callable): Passed to client.predict_many.
    Returns:
        results (pandas.DataFrame): `valid` plus predicted_usd, warning_count and warnings columns (and error_usd if
            the file has true values), and the model version that answered.
    """
    samples = valid[FEATURE_NAMES].to_dict("records")
    predictions, version = client.predict_many(samples, on_progress=on_progress)
    results = valid.copy()
    # Whole dollars: the model's typical error is ~$31,000, so cents would be false precision
    results["predicted_usd"] = [round(p["median_house_value"]) for p in predictions]
    results["warning_count"] = [len(p["warnings"]) for p in predictions]
    results["warnings"] = [" | ".join(p["warnings"]) for p in predictions]
    if TARGET_COLUMN in results.columns:
        results["error_usd"] = results["predicted_usd"] - results[TARGET_COLUMN]
    return results, version


def accuracy(results):
    """
    Compare predictions with the file's true values, for rows that have one.
    Returns:
        dict or None: n, mae_usd, rmse_usd, within_20pct (share of rows within 20% of the true value);
            None if the file has no true values.
    """
    if TARGET_COLUMN not in results.columns:
        return None
    rows = results.dropna(subset=[TARGET_COLUMN])
    rows = rows[rows[TARGET_COLUMN] > 0]
    if rows.empty:
        return None
    err = rows["predicted_usd"] - rows[TARGET_COLUMN]
    return {
        "n": len(rows),
        "mae_usd": float(err.abs().mean()),
        "rmse_usd": float(np.sqrt((err ** 2).mean())),
        "within_20pct": float((err.abs() / rows[TARGET_COLUMN] <= 0.20).mean()),
    }


def dot_size_m(results):
    """
    Dot radius in meters for st.map. The map zooms to fit the points, so a fixed size is invisible for points
    spread across the state and a blob for points in one city; scale it to the spread (~1/80 of it).
    """
    span_deg = max(results["latitude"].max() - results["latitude"].min(),
                   results["longitude"].max() - results["longitude"].min())
    return int(min(max(span_deg * 111_000 / 80, 200), 5_000))


def price_colors(prices):
    """Map prices to colors from blue (cheapest) to red (most expensive) for st.map."""
    prices = pd.Series(prices, dtype=float)
    span = prices.max() - prices.min()
    t = (prices - prices.min()) / span if span > 0 else pd.Series(0.5, index=prices.index)
    low, high = np.array([49, 130, 189]), np.array([222, 45, 38])
    return [("#%02x%02x%02x" % tuple((low + (high - low) * v).round().astype(int))) + "cc" for v in t]
