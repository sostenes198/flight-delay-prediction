**English** | [Português (Brasil)](README.pt-BR.md)

<img src="docs/assets/banner.png" alt="Flight delay prediction. FastAPI service. Classifier ROC-AUC 0.67. Regressor R² near zero." width="100%">

# US Flight Delay Prediction

[![CI](https://github.com/sostenes198/flight-delay-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/sostenes198/flight-delay-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![License](https://img.shields.io/badge/license-MIT-green)

Predict whether a US domestic flight will arrive more than 15 minutes late, and, for flights that do, how many minutes late. A scikit-learn pipeline does the feature work. FastAPI serves the models. A Streamlit dashboard explores the 2015 sample and calls the API.

The interesting part is the pipeline and an honest reading of the metrics. The classifier is only moderately better than chance. The regressor barely beats predicting the average delay.

Originally built as the Phase 3 challenge of the FIAP Pos-Tech in Machine Learning Engineering, then cleaned up: tests, CI, a reproducible training entry point and this write-up.

## Demo

![Swagger UI: health check, delay classification and delay minutes](docs/assets/swagger-demo.gif)

API on a local model. Full video: [docs/assets/swagger-demo.mp4](docs/assets/swagger-demo.mp4).

![Streamlit dashboard: overview, route map, classification and delay estimate](docs/assets/dashboard-demo.gif)

Dashboard against the same API. Full video: [docs/assets/dashboard-demo.mp4](docs/assets/dashboard-demo.mp4).

An American Airlines flight, July, Friday, ATL to JFK, departing 14:30, 760 miles:

| Call | Result |
|---|---|
| `POST /predict/classification` | late, probability **0.527** |
| `POST /predict/regression` | **41.5 minutes** |

The regression figure is an estimate of delay size. It is only meaningful when a delay is already expected. See [Results and limitations](#results-and-limitations).

## Results and limitations

![Held-out test metrics for the classifier and the two regressors](docs/assets/model-comparison.png)

Held-out test, stratified 80/20 split, `random_state=42`. About **17.9%** of flights in the sample arrive more than 15 minutes late. The median arrival delay is early (about −5 minutes). The mean is pulled up by the tail (about +4 minutes).

### Will the flight be late?

Target: `ARRIVAL_DELAY > 15`. The saved model is a **Random Forest** (150 trees, `max_depth=30`, `class_weight=balanced_subsample`). LightGBM was the other candidate.

| Model | ROC-AUC (CV) | ROC-AUC (test) | Average precision | F1 at 0.50 |
|---|---:|---:|---:|---:|
| LightGBM | 0.660 | 0.672 | 0.302 | 0.375 |
| **Random Forest** | **0.665** | **0.673** | **0.311** | **0.374** |

Train ROC-AUC of the saved forest is **0.790**. The gap to 0.673 on the test set is overfitting, and 0.673 itself is a modest ranking score. At the 0.50 cutoff the F1 is 0.37, which is weak for an operational "will it be late?" alert. The forest was selected because its cross-validated ROC-AUC was higher, then scored again from the saved file on the same test split.

### How many minutes, once it is late?

The regressors are trained only on flights that were already more than 15 minutes late (71,648 train rows, 17,912 test rows). The target during training is `log1p(minutes)`. The API applies `expm1` before returning a number. The saved model is **LightGBM**.

| Model | RMSE (test) | MAE (test) | R² (test) |
|---|---:|---:|---:|
| **LightGBM** | **63.9 min** | **34.1 min** | **0.013** |
| Random Forest | 65.0 min | 34.6 min | −0.021 |

An R² of 0.013 means the model is only a small step ahead of predicting the mean delay of late flights. A typical error of about an hour is too large to publish a clock time. The dashboard states this on the estimate page, and the API does not pretend otherwise.

### What the service will not do

- `/predict/regression` does not check the classifier first. It always returns a magnitude, including for a flight the classifier would call on time. The two models are a cascade only if the caller uses them that way.
- Airlines, airports and routes that were absent from training fall back to the global delay rate stored inside the pipeline.
- Some 2015 airport codes are numeric (`10135`) rather than the usual three letters. The dashboard lists whatever is in the sample.
- `models/classifier.joblib` is about **188 MB** and is stored with **Git LFS**. `git lfs pull` is required before the API can load it.

## Architecture

```mermaid
flowchart LR
    sample["abt_flights_sample.parquet<br/>499,999 flights"] --> train["train_final_models.py"]
    train --> clf["classifier.joblib<br/>Random Forest"]
    train --> reg["regressor.joblib<br/>LightGBM"]
    clf --> api["FastAPI :8000"]
    reg --> api
    api --> dash["Streamlit :8501"]
```

`FlightFeatureEngineer` lives in `api/feature_engineer.py` and is the first step of both pipelines. It adds hour, a weekend flag, and historical delay rates by airline, airport and route. The regressor also gets the historical average delay magnitude. Those rates are learned on the training split and pickled with the model, so the API does not need a separate lookup table. Joblib records the class path `api.feature_engineer`, which is why the API imports that module before loading the files.

## Data

The sample comes from the 2015 US domestic flight data published by the Bureau of Transportation Statistics and widely mirrored as the Kaggle dataset **2015 Flight Delays and Cancellations** (`flights.csv`, `airlines.csv`, `airports.csv`).

| Path | In git? | Role |
|---|---|---|
| `data/processed/abt_flights_sample.parquet` | yes | Training table and dashboard facts. 499,999 flights. |
| `sources/airlines.csv`, `sources/airports.csv` | no (`sources/` is ignored) | Airline names and airport coordinates for the dashboard. |
| `sources/flights.csv` | no | Full raw year, used by the exploratory notebooks. |

Put the two small CSVs in `sources/` before opening the dashboard. The API itself only needs the joblib files.

## API

| Method | Path | Body | Response |
|---|---|---|---|
| `GET` | `/health` | — | `{"status":"ok","models":["classifier","regressor"]}` |
| `POST` | `/predict/classification` | `FlightInput` | `delayed`, `probability`, `label` |
| `POST` | `/predict/regression` | `FlightInput` | `predicted_delay_minutes` |

`month` is 1–12, `day_of_week` is 1–7, `scheduled_departure` is HHMM from 0 to 2359, `distance` is miles and must be positive. Invalid bodies return 422. If a model file is missing, the process fails on startup. If a model was not loaded, the predict routes return 503.

```bash
curl -s -X POST http://localhost:8000/predict/classification \
  -H "Content-Type: application/json" \
  -d '{"month":7,"day_of_week":5,"airline":"AA","origin_airport":"ATL","destination_airport":"JFK","scheduled_departure":1430,"distance":760}'
```

Interactive docs: `http://localhost:8000/docs`.

## Layout

```
api/                     FastAPI app, schemas, shared feature transformer
scripts/01_eda           Exploratory notebooks
scripts/03_train         Experiment notebooks (classification, regression, clustering)
scripts/04_dashboard     Streamlit app
scripts/05_production    Final training entry point
data/processed           Sample used to train and to draw the dashboard
models                   classifier.joblib, regressor.joblib, metrics.json
tests                    API and feature-engineer tests (stub models, no LFS)
```

The notebooks under `scripts/` are the research trail. They are excluded from the linter. The production path is `train_final_models.py` plus `api/`.

## Getting started

Python 3.13 and [Poetry](https://python-poetry.org/). Git LFS for the model files.

```bash
git lfs pull
poetry install --with dev
poetry run pytest
poetry run ruff check api tests
poetry run uvicorn api.main:app --port 8000
```

In another shell, with `sources/airlines.csv` and `sources/airports.csv` in place:

```bash
poetry run streamlit run scripts/04_dashboard/app.py
```

The dashboard reads `API_URL` (default `http://localhost:8000`). See `.env.example`.

Docker Compose builds both images and publishes `8000` and `8501`. The API image copies `models/`, so the real LFS files have to be on disk first. The dashboard image copies `sources/` and `data/`.

```bash
docker compose up --build
```

## Training

```bash
poetry run python scripts/05_production/train_final_models.py
```

The script compares LightGBM and Random Forest for each problem (15 random-search iterations, 3-fold CV) and writes the winner plus `models/metrics.json`.

`TRAIN_N_JOBS` controls the search workers. The default `-1` uses every core and, on this dataset, several multi-gigabyte processes. On a laptop, `TRAIN_N_JOBS=2` is the setting used to fit the published regressor.

`RESUME_REGRESSOR=1` loads `models/classifier.joblib`, scores it on the held-out split, and trains only the regressors. That is how the published regressor was fit after the classifier had already been saved.

## Tests and CI

`poetry run pytest` covers request validation, the time-of-day and season helpers, both predict routes, and the feature transformer (rates, unseen categories, magnitude features). The tests install stub models and do not read the joblib files, so CI does not download Git LFS.

GitHub Actions (`.github/workflows/ci.yml`) runs Ruff, pytest, and `docker build` of `Dockerfile.api` on Python 3.13.

## License

[MIT](LICENSE) © 2026 Sóstenes Gonçalves de Souza
