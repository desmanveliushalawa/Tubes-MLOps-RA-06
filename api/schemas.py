from pydantic import BaseModel, Field


class BookingInput(BaseModel):
    hotel: str = Field(..., examples=["City Hotel"])
    lead_time: int = Field(..., ge=0, examples=[45])
    stays_in_weekend_nights: int = Field(..., ge=0, examples=[1])
    stays_in_week_nights: int = Field(..., ge=0, examples=[2])
    adults: int = Field(..., ge=0, examples=[2])
    children: float = Field(0.0, ge=0)
    babies: int = Field(0, ge=0)
    meal: str = Field("BB", examples=["BB"])
    market_segment: str = Field("Online TA", examples=["Online TA"])
    distribution_channel: str = Field("TA/TO", examples=["TA/TO"])
    is_repeated_guest: int = Field(0, ge=0, le=1)
    previous_cancellations: int = Field(0, ge=0)
    previous_bookings_not_canceled: int = Field(0, ge=0)
    booking_changes: int = Field(0, ge=0)
    deposit_type: str = Field("No Deposit", examples=["No Deposit"])
    days_in_waiting_list: int = Field(0, ge=0)
    customer_type: str = Field("Transient", examples=["Transient"])
    adr: float = Field(..., examples=[105.5])
    required_car_parking_spaces: int = Field(0, ge=0)
    total_of_special_requests: int = Field(1, ge=0)


class PredictionOutput(BaseModel):
    is_canceled: int
    cancel_probability: float
    model_version: str
