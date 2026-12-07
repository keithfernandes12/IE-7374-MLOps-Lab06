"""
Real block groups to start the form from, with their true 1990 median house value.

Except for the first (the API's documented example, row 0 of the dataset), these are rows of the 20% test split
the model was not trained on, picked near each city with a value close to the local median.
"""
PRESETS = {
    "Berkeley (API example)": {
        "values": {"med_inc": 8.3252, "house_age": 41, "ave_rooms": 6.9841, "ave_bedrms": 1.0238,
                   "population": 322, "ave_occup": 2.5556, "latitude": 37.88, "longitude": -122.23},
        "actual": 452_600,
    },
    "San Francisco": {
        "values": {"med_inc": 4.8516, "house_age": 52, "ave_rooms": 5.351, "ave_bedrms": 0.9255,
                   "population": 1177, "ave_occup": 2.8293, "latitude": 37.75, "longitude": -122.49},
        "actual": 323_800,
    },
    "Los Angeles": {
        "values": {"med_inc": 2.8229, "house_age": 16, "ave_rooms": 4.7004, "ave_bedrms": 1.0992,
                   "population": 1750, "ave_occup": 3.4047, "latitude": 34.06, "longitude": -118.11},
        "actual": 163_700,
    },
    "San Diego": {
        "values": {"med_inc": 2.1273, "house_age": 24, "ave_rooms": 4.0355, "ave_bedrms": 1.1352,
                   "population": 1775, "ave_occup": 2.0332, "latitude": 32.76, "longitude": -117.14},
        "actual": 142_300,
    },
    "Sacramento": {
        "values": {"med_inc": 3.0833, "house_age": 39, "ave_rooms": 5.7153, "ave_bedrms": 1.0139,
                   "population": 329, "ave_occup": 2.2847, "latitude": 38.61, "longitude": -121.37},
        "actual": 114_100,
    },
    "Fresno": {
        "values": {"med_inc": 2.9406, "house_age": 24, "ave_rooms": 5.116, "ave_bedrms": 1.0893,
                   "population": 2362, "ave_occup": 2.7401, "latitude": 36.77, "longitude": -119.73},
        "actual": 73_000,
    },
}
DEFAULT_PRESET = "Berkeley (API example)"
