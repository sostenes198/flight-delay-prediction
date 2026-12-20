"""API tests using lightweight stub models (no heavy artifacts required)."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import main
from api.main import build_dataframe, extract_time_period, get_season
from api.schemas import FlightInput

VALID_PAYLOAD = {
    "month": 7,
    "day_of_week": 5,
    "airline": "AA",
    "origin_airport": "ATL",
    "destination_airport": "JFK",
    "scheduled_departure": 1430,
    "distance": 760,
}


class StubClassifier:
    def __init__(self, probability: float):
        self.probability = probability
        self.last_input = None

    def predict_proba(self, X):
        self.last_input = X
        return np.array([[1 - self.probability, self.probability]])


class StubRegressor:
    def __init__(self, minutes: float):
        self.minutes = minutes
        self.last_input = None

    def predict(self, X):
        self.last_input = X
        return np.array([self.minutes])


@pytest.fixture
def client():
    # The context manager is NOT used on purpose: it would trigger the lifespan
    # that loads the real (large) joblib models.
    main.models.clear()
    main.models["classifier"] = StubClassifier(0.72)
    main.models["regressor"] = StubRegressor(37.5)
    yield TestClient(main.app)
    main.models.clear()


@pytest.mark.parametrize(
    "hhmm, expected",
    [(0, "Night"), (459, "Night"), (500, "Morning"), (1159, "Morning"),
     (1200, "Afternoon"), (1659, "Afternoon"), (1700, "Evening"), (2059, "Evening"), (2100, "Night")],
)
def test_extract_time_period(hhmm, expected):
    assert extract_time_period(hhmm) == expected


@pytest.mark.parametrize(
    "month, expected",
    [(12, "Winter"), (1, "Winter"), (2, "Winter"), (3, "Spring"), (5, "Spring"),
     (6, "Summer"), (8, "Summer"), (9, "Autumn"), (11, "Autumn")],
)
def test_get_season(month, expected):
    assert get_season(month) == expected


def test_build_dataframe_derives_features():
    df = build_dataframe(FlightInput(**VALID_PAYLOAD))
    assert len(df) == 1
    row = df.iloc[0]
    assert row["TIME_PERIOD"] == "Afternoon"
    assert row["SEASON"] == "Summer"
    assert row["MONTH"] == "7"
    assert row["DAY_OF_WEEK"] == "5"
    assert row["AIRLINE"] == "AA"


def test_health_lists_loaded_models(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "models": ["classifier", "regressor"]}


def test_classification_returns_delay_label(client):
    response = client.post("/predict/classification", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["delayed"] is True
    assert body["probability"] == pytest.approx(0.72)
    assert body["label"] == "Provável Atraso"


def test_classification_on_time_below_threshold(client):
    main.models["classifier"] = StubClassifier(0.2)
    body = client.post("/predict/classification", json=VALID_PAYLOAD).json()
    assert body["delayed"] is False
    assert body["label"] == "No Horário"


def test_regression_inverts_log1p_prediction(client):
    import math
    main.models["regressor"] = StubRegressor(math.log1p(37.5))
    response = client.post("/predict/regression", json=VALID_PAYLOAD)
    assert response.status_code == 200
    assert response.json()["predicted_delay_minutes"] == pytest.approx(37.5)


def test_models_receive_derived_features(client):
    client.post("/predict/classification", json=VALID_PAYLOAD)
    received = main.models["classifier"].last_input
    assert received.iloc[0]["TIME_PERIOD"] == "Afternoon"
    assert received.iloc[0]["SEASON"] == "Summer"


@pytest.mark.parametrize(
    "field, value",
    [("month", 13), ("month", 0), ("day_of_week", 8), ("scheduled_departure", 2400),
     ("scheduled_departure", -1), ("distance", 0), ("airline", "")],
)
def test_invalid_input_is_rejected(client, field, value):
    payload = {**VALID_PAYLOAD, field: value}
    for path in ("/predict/classification", "/predict/regression"):
        assert client.post(path, json=payload).status_code == 422


def test_missing_field_is_rejected(client):
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "airline"}
    assert client.post("/predict/classification", json=payload).status_code == 422


def test_returns_503_when_models_not_loaded():
    main.models.clear()
    client = TestClient(main.app)
    assert client.post("/predict/classification", json=VALID_PAYLOAD).status_code == 503
    assert client.post("/predict/regression", json=VALID_PAYLOAD).status_code == 503
