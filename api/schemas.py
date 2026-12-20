from pydantic import BaseModel, Field


class FlightInput(BaseModel):
    month: int = Field(ge=1, le=12, description="Month of the year (1-12)", examples=[7])
    day_of_week: int = Field(ge=1, le=7, description="Day of the week (1=Monday ... 7=Sunday)", examples=[5])
    airline: str = Field(min_length=1, description="IATA airline code", examples=["AA"])
    origin_airport: str = Field(min_length=1, description="Origin airport IATA code", examples=["ATL"])
    destination_airport: str = Field(min_length=1, description="Destination airport IATA code", examples=["JFK"])
    scheduled_departure: int = Field(
        ge=0, le=2359, description="Scheduled departure time as HHMM (e.g. 1430)", examples=[1430]
    )
    distance: int = Field(gt=0, description="Flight distance in miles", examples=[760])
    # TIME_PERIOD and SEASON are derived by the API


class ClassificationResponse(BaseModel):
    delayed: bool
    probability: float
    label: str              # "Provável Atraso" | "No Horário"


class RegressionResponse(BaseModel):
    predicted_delay_minutes: float
