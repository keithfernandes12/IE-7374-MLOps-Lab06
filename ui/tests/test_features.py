import json

import pytest

from features import FEATURE_NAMES, MAX_UPLOAD_ROWS, TARGET_COLUMN, UploadError, parse_upload, row_problems, \
    template_csv, validate_frame
from presets import PRESETS

GOOD = {"med_inc": 8.3252, "house_age": 41, "ave_rooms": 6.9841, "ave_bedrms": 1.0238,
        "population": 322, "ave_occup": 2.5556, "latitude": 37.88, "longitude": -122.23}
HEADER = ",".join(FEATURE_NAMES)


def csv(*rows, header=HEADER):
    return ("\n".join([header, *rows]) + "\n").encode()


def test_good_row_has_no_problems():
    assert row_problems(GOOD) == []


@pytest.mark.parametrize("change, expected", [
    ({"med_inc": 0}, "med_inc must be greater than 0"),           # gt=0: zero itself is rejected
    ({"house_age": 0}, None),                                      # ge=0: zero is allowed
    ({"house_age": -1}, "house_age must be at least 0"),
    ({"population": 0.5}, "population must be at least 1"),
    ({"latitude": 42.0}, None),                                    # le=42: the limit itself is allowed
    ({"latitude": 42.01}, "latitude must be at most 42"),
    ({"longitude": -125}, "longitude must be at least -124.5"),
    ({"ave_bedrms": 7, "ave_rooms": 6.98}, "ave_bedrms cannot be greater than ave_rooms"),
    ({"med_inc": None}, "med_inc is missing"),
    ({"med_inc": ""}, "med_inc is missing"),
    ({"med_inc": float("nan")}, "med_inc is missing"),
    ({"med_inc": "four"}, "med_inc is not a number ('four')"),
    ({"med_inc": "inf"}, "med_inc is not a finite number"),
])
def test_row_problems_match_api_rules(change, expected):
    problems = row_problems({**GOOD, **change})
    assert problems == ([expected] if expected else [])


def test_numeric_strings_are_accepted():
    assert row_problems({k: str(v) for k, v in GOOD.items()}) == []


@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_are_valid(name):
    assert row_problems(PRESETS[name]["values"]) == []


def test_parse_csv_with_dataset_column_names_and_extra_columns():
    header = "MedInc,HouseAge,AveRooms,AveBedrms,Population,AveOccup,Latitude,Longitude,notes"
    row = ",".join(str(GOOD[n]) for n in FEATURE_NAMES) + ",hello"
    df = parse_upload("data.CSV", csv(row, header=header))
    assert list(df.columns) == FEATURE_NAMES                     # renamed, extra column dropped


def test_parse_keeps_target_column():
    df = parse_upload("d.csv", csv(",".join(str(GOOD[n]) for n in FEATURE_NAMES) + ",452600",
                                   header=HEADER + "," + TARGET_COLUMN))
    assert list(df.columns) == FEATURE_NAMES + [TARGET_COLUMN]


@pytest.mark.parametrize("body", [
    [GOOD, GOOD],                          # list of samples
    {"samples": [GOOD, GOOD]},             # the API's batch body
])
def test_parse_json_formats(body):
    assert len(parse_upload("d.json", json.dumps(body).encode())) == 2


@pytest.mark.parametrize("body", [GOOD, {"input_test": GOOD}])   # one sample; the course lab's format
def test_parse_json_single_sample(body):
    assert len(parse_upload("d.json", json.dumps(body).encode())) == 1


@pytest.mark.parametrize("filename, data, message", [
    ("d.json", b'{"med_inc": 5,}', "Could not read"),
    ("d.json", b'[1, 2]', "JSON must be"),
    ("d.json", b'"text"', "JSON must be"),
    ("d.txt", b"anything", "Upload a .csv or .json file"),
    ("d.csv", b"", "Could not read"),
    ("d.csv", b"\xff\xfe\x00bad", "Could not read"),
    ("d.csv", csv(header="med_inc,house_age"), "Missing column(s): ave_rooms"),
    ("d.csv", csv(header=HEADER), "no rows"),
    ("d.csv", csv("1,2,3,1,5,1,35,-120", header=HEADER.replace("med_inc", "MedInc") + ",med_inc"), "same column twice"),
])
def test_unusable_files_raise_upload_error(filename, data, message):
    with pytest.raises(UploadError, match=message.replace("(", r"\(").replace(")", r"\)")):
        parse_upload(filename, data)


def test_too_many_rows():
    row = ",".join(str(GOOD[n]) for n in FEATURE_NAMES)
    with pytest.raises(UploadError, match="limit is 5,000"):
        parse_upload("d.csv", csv(*[row] * (MAX_UPLOAD_ROWS + 1)))


def test_validate_frame_splits_rows_and_keeps_file_row_numbers():
    good = ",".join(str(GOOD[n]) for n in FEATURE_NAMES)
    df = parse_upload("d.csv", csv(good, "3.5,20,5,6,1000,3,34,-118", ",30,5.2,1.1,900,2.8,36.5,-119.5", good))
    valid, invalid = validate_frame(df)
    assert valid["row"].tolist() == [1, 4]
    assert valid["med_inc"].dtype == float
    assert invalid.to_dict("records") == [
        {"row": 2, "problems": "ave_bedrms cannot be greater than ave_rooms"},
        {"row": 3, "problems": "med_inc is missing"},
    ]


def test_validate_frame_with_no_bad_rows():
    df = parse_upload("d.json", json.dumps([GOOD]).encode())
    valid, invalid = validate_frame(df)
    assert len(valid) == 1 and invalid.empty


def test_template_parses_and_is_valid():
    valid, invalid = validate_frame(parse_upload("template.csv", template_csv().encode()))
    assert len(valid) == 1 and invalid.empty


def test_sample_files(tmp_path):
    from pathlib import Path
    folder = Path(__file__).resolve().parent.parent / "sample_data"
    valid, invalid = validate_frame(parse_upload("x.csv", (folder / "block_groups.csv").read_bytes()))
    assert (len(valid), len(invalid)) == (40, 0)
    assert valid[TARGET_COLUMN].notna().all()
    valid, invalid = validate_frame(parse_upload("x.csv", (folder / "block_groups_with_errors.csv").read_bytes()))
    assert valid["row"].tolist() == [1, 6] and invalid["row"].tolist() == [2, 3, 4, 5]
