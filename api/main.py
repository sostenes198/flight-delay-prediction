"""
FastAPI — Flight Delay Prediction API
Executar: uvicorn api.main:app --port 8000
"""
import math
import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

# FlightFeatureEngineer deve ser importado aqui para que o Python registre o
# módulo 'api.feature_engineer' antes de o joblib tentar desserializar o Pipeline.
# Sem este import, o unpickle falha com AttributeError mesmo que o arquivo exista.
from api.feature_engineer import FlightFeatureEngineer  # noqa: F401
from api.schemas import ClassificationResponse, FlightInput, RegressionResponse

# ── Helpers (replicam data_preparation.py) ────────────────────────────────

def extract_time_period(hhmm: int) -> str:
    hour = hhmm // 100
    if 5 <= hour < 12:
        return 'Morning'
    elif 12 <= hour < 17:
        return 'Afternoon'
    elif 17 <= hour < 21:
        return 'Evening'
    else:
        return 'Night'


def get_season(month: int) -> str:
    if month in (12, 1, 2):
        return 'Winter'
    elif month in (3, 4, 5):
        return 'Spring'
    elif month in (6, 7, 8):
        return 'Summer'
    else:
        return 'Autumn'


def build_dataframe(inp: FlightInput) -> pd.DataFrame:
    return pd.DataFrame([{
        'MONTH':               str(inp.month),
        'DAY_OF_WEEK':         str(inp.day_of_week),
        'AIRLINE':             inp.airline,
        'ORIGIN_AIRPORT':      inp.origin_airport,
        'DESTINATION_AIRPORT': inp.destination_airport,
        'SCHEDULED_DEPARTURE': inp.scheduled_departure,
        'DISTANCE':            inp.distance,
        'TIME_PERIOD':         extract_time_period(inp.scheduled_departure),
        'SEASON':              get_season(inp.month),
    }])


# ── Lifespan (carrega modelos na startup) ──────────────────────────────────

models: dict = {}

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


@asynccontextmanager
async def lifespan(app: FastAPI):
    clf_path = os.path.join(MODELS_DIR, 'classifier.joblib')
    reg_path = os.path.join(MODELS_DIR, 'regressor.joblib')

    if not os.path.exists(clf_path) or not os.path.exists(reg_path):
        raise RuntimeError(
            "Modelos não encontrados em 'models/'. "
            "Execute: python scripts/05_production/train_final_models.py"
        )

    models['classifier'] = joblib.load(clf_path)
    models['regressor']  = joblib.load(reg_path)
    print("Modelos carregados com sucesso.")
    yield
    models.clear()


# ── App ────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Flight Delay Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok", "models": list(models.keys())}


@app.post("/predict/classification", response_model=ClassificationResponse)
def predict_classification(inp: FlightInput):
    clf = models.get('classifier')
    if clf is None:
        raise HTTPException(status_code=503, detail="Classificador não disponível.")

    X = build_dataframe(inp)
    prob = float(clf.predict_proba(X)[0, 1])
    delayed = prob >= 0.5
    label = "Provável Atraso" if delayed else "No Horário"
    return ClassificationResponse(delayed=delayed, probability=prob, label=label)


@app.post("/predict/regression", response_model=RegressionResponse)
def predict_regression(inp: FlightInput):
    reg = models.get('regressor')
    if reg is None:
        raise HTTPException(status_code=503, detail="Regressor não disponível.")

    X = build_dataframe(inp)
    # The production regressor is trained on log1p(delay minutes).
    minutes = max(0.0, math.expm1(float(reg.predict(X)[0])))
    return RegressionResponse(predicted_delay_minutes=minutes)
