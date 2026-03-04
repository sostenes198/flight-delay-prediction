from pydantic import BaseModel


class FlightInput(BaseModel):
    month: int              # 1-12
    day_of_week: int        # 1-7
    airline: str            # "AA", "DL"...
    origin_airport: str     # "ATL", "JFK"...
    destination_airport: str
    scheduled_departure: int  # HHMM ex.: 1430
    distance: int           # milhas
    # TIME_PERIOD e SEASON derivados na API


class ClassificationResponse(BaseModel):
    delayed: bool
    probability: float
    label: str              # "Provável Atraso" | "No Horário"


class RegressionResponse(BaseModel):
    predicted_delay_minutes: float
