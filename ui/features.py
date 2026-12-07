"""
The eight model features, their API limits, and validation for uploaded files.

The limits copy the API's `HousingData` schema (api/src/main.py). They are kept here so the form can be drawn
and uploads checked even when the API is down; tests/test_contract.py compares them with the live API's
OpenAPI schema so the two can't drift apart unnoticed.
"""
import io
import json
import math
from dataclasses import dataclass

import pandas as pd

MAX_UPLOAD_ROWS = 5_000
TARGET_COLUMN = "median_house_value"     # optional column in uploads: the true value, in USD


@dataclass(frozen=True)
class Feature:
    name: str            # API field name
    dataset_name: str    # column name in sklearn's California Housing dataset
    label: str
    help: str
    lo: float
    hi: float
    lo_exclusive: bool   # True for the API's gt=, False for ge=; the upper limit is always le=
    step: float
    fmt: str

    @property
    def widget_min(self):
        """Smallest value the form allows: the API's lower limit, or one step above it if exclusive."""
        return self.lo + self.step if self.lo_exclusive else self.lo

    def problem(self, value):
        """Return why `value` is outside the API's limits, or None if it is allowed."""
        too_low = value <= self.lo if self.lo_exclusive else value < self.lo
        if too_low:
            return f"{self.name} must be {'greater than' if self.lo_exclusive else 'at least'} {self.lo:g}"
        if value > self.hi:
            return f"{self.name} must be at most {self.hi:g}"
        return None


FEATURES = [
    Feature("med_inc", "MedInc", "Median income", "Median household income, in tens of thousands of USD (5.0 = $50,000)",
            0, 20, True, 0.1, "%.4f"),
    Feature("house_age", "HouseAge", "Median house age", "Median age of the houses, in years",
            0, 100, False, 1.0, "%.0f"),
    Feature("ave_rooms", "AveRooms", "Average rooms", "Average number of rooms per household",
            0, 200, True, 0.1, "%.4f"),
    Feature("ave_bedrms", "AveBedrms", "Average bedrooms", "Average number of bedrooms per household",
            0, 50, True, 0.01, "%.4f"),
    Feature("population", "Population", "Population", "Number of people living in the block group",
            1, 100_000, False, 1.0, "%.0f"),
    Feature("ave_occup", "AveOccup", "Average occupancy", "Average number of people per household",
            0, 2_000, True, 0.1, "%.4f"),
    Feature("latitude", "Latitude", "Latitude", "Latitude of the block group, within California",
            32.5, 42.0, False, 0.01, "%.2f"),
    Feature("longitude", "Longitude", "Longitude", "Longitude of the block group, within California",
            -124.5, -114.0, False, 0.01, "%.2f"),
]
FEATURE_NAMES = [f.name for f in FEATURES]
BY_NAME = {f.name: f for f in FEATURES}

# Uploads may use the API names or the dataset names, in any letter case
_ALIASES = {**{f.name.lower(): f.name for f in FEATURES},
            **{f.dataset_name.lower(): f.name for f in FEATURES},
            TARGET_COLUMN: TARGET_COLUMN}


class UploadError(ValueError):
    """The uploaded file can't be used at all (as opposed to individual bad rows)."""


def row_problems(row):
    """
    Check one sample against the API's rules.
    Args:
        row (dict): Feature name -> value. Values may be missing or non-numeric (from an upload).
    Returns:
        problems (list[str]): Empty if the API would accept the row.
    """
    problems, values = [], {}
    for feature in FEATURES:
        raw = row.get(feature.name)
        if raw is None or (isinstance(raw, str) and not raw.strip()) or (isinstance(raw, float) and math.isnan(raw)):
            problems.append(f"{feature.name} is missing")
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            problems.append(f"{feature.name} is not a number ({raw!r})")
            continue
        if not math.isfinite(value):
            problems.append(f"{feature.name} is not a finite number")
            continue
        values[feature.name] = value
        if problem := feature.problem(value):
            problems.append(problem)
    if "ave_bedrms" in values and "ave_rooms" in values and values["ave_bedrms"] > values["ave_rooms"]:
        problems.append("ave_bedrms cannot be greater than ave_rooms")
    return problems


def parse_upload(filename, data):
    """
    Read an uploaded CSV or JSON file into a DataFrame with API column names.

    JSON may be a list of samples, the API's batch body {"samples": [...]}, one sample, or the course lab's
    {"input_test": {...}} format.
    Args:
        filename (str): Used for the file type.
        data (bytes): File contents.
    Returns:
        df (pandas.DataFrame): The feature columns, plus TARGET_COLUMN if the file has it. Values are left as read,
            so validate_frame can report bad ones row by row.
    Raises:
        UploadError: If the file can't be read, has no rows, too many rows, or lacks feature columns.
    """
    name = filename.lower()
    try:
        if name.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, skipinitialspace=True)
        elif name.endswith(".json"):
            df = pd.DataFrame(_json_records(json.loads(data.decode("utf-8-sig"))))
        else:
            raise UploadError("Upload a .csv or .json file.")
    except UploadError:
        raise
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as e:
        raise UploadError(f"Could not read {filename}: {e}") from None

    df = df.rename(columns=lambda c: _ALIASES.get(str(c).strip().lower(), str(c).strip()))
    if df.columns.duplicated().any():
        raise UploadError("The file has the same column twice (for example both med_inc and MedInc).")
    missing = [f for f in FEATURE_NAMES if f not in df.columns]
    if missing:
        raise UploadError(f"Missing column(s): {', '.join(missing)}. Expected: {', '.join(FEATURE_NAMES)}.")
    if df.empty:
        raise UploadError("The file has no rows.")
    if len(df) > MAX_UPLOAD_ROWS:
        raise UploadError(f"The file has {len(df):,} rows; the limit is {MAX_UPLOAD_ROWS:,}.")
    keep = FEATURE_NAMES + ([TARGET_COLUMN] if TARGET_COLUMN in df.columns else [])
    return df[keep].reset_index(drop=True)


def _json_records(obj):
    if isinstance(obj, dict) and isinstance(obj.get("samples"), list):
        obj = obj["samples"]
    elif isinstance(obj, dict) and isinstance(obj.get("input_test"), dict):
        obj = [obj["input_test"]]
    elif isinstance(obj, dict):
        obj = [obj]
    if not isinstance(obj, list) or not all(isinstance(r, dict) for r in obj):
        raise UploadError("JSON must be a list of samples, {\"samples\": [...]}, or a single sample object.")
    return obj


def validate_frame(df):
    """
    Split parsed upload rows into ones the API will accept and ones it would reject.
    Args:
        df (pandas.DataFrame): Output of parse_upload.
    Returns:
        valid (pandas.DataFrame): Rows that pass, with numeric columns and a "row" column (1-based row number in
            the file), so results can be matched back to the file.
        invalid (pandas.DataFrame): Columns "row" and "problems" for every rejected row.
    """
    problems = [row_problems(r) for r in df.to_dict("records")]
    ok = [not p for p in problems]
    valid = df[ok].copy()
    for name in FEATURE_NAMES:
        valid[name] = valid[name].astype(float)
    if TARGET_COLUMN in valid.columns:
        valid[TARGET_COLUMN] = pd.to_numeric(valid[TARGET_COLUMN], errors="coerce")
    valid.insert(0, "row", valid.index + 1)
    invalid = pd.DataFrame({"row": [i + 1 for i, p in enumerate(problems) if p],
                            "problems": ["; ".join(p) for p in problems if p]})
    return valid.reset_index(drop=True), invalid


def template_csv():
    """A CSV header plus one example row, for users building their own upload file."""
    example = {"med_inc": 8.3252, "house_age": 41, "ave_rooms": 6.9841, "ave_bedrms": 1.0238,
               "population": 322, "ave_occup": 2.5556, "latitude": 37.88, "longitude": -122.23}
    return pd.DataFrame([example])[FEATURE_NAMES].to_csv(index=False)
