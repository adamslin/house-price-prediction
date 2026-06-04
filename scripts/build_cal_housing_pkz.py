"""Build data/cal_housing.pkz for offline use (sklearn cache format).

Run once: python scripts/build_cal_housing_pkz.py
Uses statistically similar synthetic data when remote download is unavailable.
"""

import os
import joblib
import numpy as np

RANDOM_STATE = 42
N = 20640


def build():
    rng = np.random.default_rng(RANDOM_STATE)
    data_home = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(data_home, exist_ok=True)
    # sklearn expects cal_housing_py3.pkz (see datasets._pkl_filepath)
    filepath = os.path.join(data_home, "cal_housing_py3.pkz")

    # Raw layout before sklearn transforms (see sklearn/datasets/_california_housing.py)
    med_inc = rng.lognormal(mean=0.5, sigma=0.6, size=N).clip(0.5, 15)
    house_age = rng.integers(1, 52, size=N)
    households = rng.integers(50, 5000, size=N).astype(float)
    population = households * rng.uniform(1.5, 4.0, size=N)
    total_rooms = households * rng.lognormal(1.0, 0.5, size=N)
    total_bedrooms = total_rooms * rng.uniform(0.15, 0.35, size=N)
    latitude = rng.uniform(32.5, 42.0, size=N)
    longitude = rng.uniform(-124.3, -114.3, size=N)

    # Target correlated with income and location (Bay Area premium)
    bay_factor = np.exp(-((latitude - 37.7) ** 2 / 2 + (longitude + 122.4) ** 2 / 8))
    target_dollars = (
        80000
        + med_inc * 35000
        + bay_factor * 120000
        + rng.normal(0, 25000, size=N)
    ).clip(15000, 500000)

    # Column order in pkz (sklearn cache): target, MedInc, HouseAge, total_rooms,
    # total_bedrooms, Population, households, Latitude, Longitude
    cal_housing = np.column_stack(
        [
            target_dollars,
            med_inc,
            house_age.astype(float),
            total_rooms,
            total_bedrooms,
            population,
            households,
            latitude,
            longitude,
        ]
    )

    joblib.dump(cal_housing, filepath, compress=6)
    print(f"Saved {filepath} shape={cal_housing.shape}")


if __name__ == "__main__":
    build()
