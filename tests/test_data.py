import pandas as pd
import pytest
from pandera.errors import SchemaError

from src.data.validation import validate_raw_data


def test_valid_schema_passes():
    df = pd.DataFrame(
        [
            {
                "hotel": "City Hotel",
                "is_canceled": 1,
                "lead_time": 10,
                "arrival_date_year": 2016,
                "stays_in_weekend_nights": 1,
                "stays_in_week_nights": 2,
                "adults": 2,
                "adr": 95.0,
            }
        ]
    )
    assert len(validate_raw_data(df)) == 1


def test_invalid_target_fails():
    df = pd.DataFrame(
        [
            {
                "hotel": "City Hotel",
                "is_canceled": 9,
                "lead_time": 10,
                "arrival_date_year": 2016,
                "stays_in_weekend_nights": 1,
                "stays_in_week_nights": 2,
                "adults": 2,
                "adr": 95.0,
            }
        ]
    )
    with pytest.raises(SchemaError):
        validate_raw_data(df)
