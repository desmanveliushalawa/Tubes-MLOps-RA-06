import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.preprocess import SELECTED_FEATURES, build_preprocessor


def test_pipeline_output_shape_and_proba():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "hotel": ["City Hotel", "Resort Hotel"] * 10,
            "lead_time": rng.integers(0, 100, 20),
            "stays_in_weekend_nights": rng.integers(0, 3, 20),
            "stays_in_week_nights": rng.integers(1, 5, 20),
            "adults": rng.integers(1, 3, 20),
            "children": np.zeros(20),
            "babies": np.zeros(20, dtype=int),
            "is_repeated_guest": np.zeros(20, dtype=int),
            "previous_cancellations": np.zeros(20, dtype=int),
            "previous_bookings_not_canceled": np.zeros(20, dtype=int),
            "booking_changes": np.zeros(20, dtype=int),
            "days_in_waiting_list": np.zeros(20, dtype=int),
            "adr": rng.uniform(50, 200, 20),
            "required_car_parking_spaces": np.zeros(20, dtype=int),
            "total_of_special_requests": rng.integers(0, 3, 20),
            "meal": ["BB"] * 20,
            "market_segment": ["Online TA"] * 20,
            "distribution_channel": ["TA/TO"] * 20,
            "deposit_type": ["No Deposit"] * 20,
            "customer_type": ["Transient"] * 20,
        }
    )
    y = np.array([0, 1] * 10)
    pipe = Pipeline([("prep", build_preprocessor()), ("clf", LogisticRegression())])
    pipe.fit(df[SELECTED_FEATURES], y)
    probs = pipe.predict_proba(df[SELECTED_FEATURES])
    assert probs.shape == (20, 2)
    assert ((probs >= 0) & (probs <= 1)).all()
