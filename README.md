# Flight Delay Prediction — ML Engineering (FIAP Pós-Tech)

Sistema completo de predição de atrasos de voos nos EUA (2015), com pipeline de dados, treinamento de modelos, API REST
e dashboard interativo.

---

## Estrutura do Projeto

```
.
├── api/
│   ├── main.py                  # FastAPI: /health, /predict/classification, /predict/regression
│   └── schemas.py               # Pydantic: FlightInput, ClassificationResponse, RegressionResponse
├── data/
│   └── processed/
│       └── abt_flights_sample.parquet   # ABT (500k linhas, gerada pelo data_preparation.py)
├── models/                      # Gerado localmente — não versionado
│   ├── classifier.joblib
│   ├── regressor.joblib
│   └── metrics.json             # Métricas de treino e teste dos modelos
├── scripts/
│   ├── 01_eda/
│   │   ├── data_preparation.py  # Pipeline de ETL e feature engineering (10 features)
│   │   └── 01_eda.ipynb         # Análise exploratória
│   ├── 02_advanced/
│   │   └── 01_advanced_analysis.ipynb  # Análises avançadas (SHAP, curvas, etc.)
│   ├── 03_train/
│   │   ├── 01_classification.ipynb  # Classificação (atraso binário)
│   │   ├── 02_regression.ipynb      # Regressão (minutos de atraso, log-transform)
│   │   └── 03_unsupervised.ipynb    # Clustering de perfis de rota (K-Means + PCA)
│   ├── 04_dashboard/
│   │   └── app.py               # Dashboard Streamlit (5 páginas analíticas + 2 de predição)
│   └── 05_production/
│       └── train_final_models.py  # Treino final + persistência dos .joblib + metrics.json
├── sources/
│   ├── flights.csv
│   ├── airlines.csv
│   └── airports.csv
├── Dockerfile.api
├── Dockerfile.streamlit
├── docker-compose.yml
└── pyproject.toml
```

---

## Modelos Finais

### Problema

Prever se um voo vai atrasar mais de 15 minutos na chegada (**classificação**) e, caso atrase, estimar quantos minutos
de atraso (**regressão**).

### Features utilizadas

| Feature                    | Tipo          | Origem                                                   |
|----------------------------|---------------|----------------------------------------------------------|
| `MONTH`                    | Categórica    | Mês do voo (1–12)                                        |
| `DAY_OF_WEEK`              | Categórica    | Dia da semana (1=Seg, 7=Dom)                             |
| `AIRLINE`                  | Categórica    | Código IATA da companhia aérea                           |
| `ORIGIN_AIRPORT`           | Categórica    | Aeroporto de origem (IATA)                               |
| `DESTINATION_AIRPORT`      | Categórica    | Aeroporto de destino (IATA)                              |
| `SCHEDULED_DEPARTURE`      | Numérica      | Horário previsto de partida (HHMM)                       |
| `DISTANCE`                 | Numérica      | Distância do voo em milhas                               |
| `TIME_PERIOD`              | Derivada      | Período do dia (Morning/Afternoon/Evening/Night)         |
| `SEASON`                   | Derivada      | Estação do ano (Winter/Spring/Summer/Autumn)             |
| `HOUR`                     | Derivada      | Hora de partida (0-23), extraída de SCHEDULED_DEPARTURE  |
| `IS_WEEKEND`               | Derivada      | 1 se sábado ou domingo, 0 caso contrário                 |
| `AIRLINE_DELAY_RATE`       | Histórica     | Taxa histórica de atraso da companhia                    |
| `ORIGIN_DELAY_RATE`        | Histórica     | Taxa histórica de atraso do aeroporto de origem          |
| `DEST_DELAY_RATE`          | Histórica     | Taxa histórica de atraso do aeroporto de destino         |
| `ROUTE_DELAY_RATE`         | Histórica     | Taxa histórica de atraso da rota (origem→destino)        |

> Features derivadas e históricas são calculadas automaticamente pelo `FlightFeatureEngineer` embutido no Pipeline — a API não precisa de dependências externas de lookup.

### Arquitetura do Pipeline Produtivo

```
FlightInput (JSON)
     ↓
  build_dataframe()           ← api/main.py (TIME_PERIOD, SEASON calculados aqui)
     ↓
  Pipeline sklearn:
    ├─ FlightFeatureEngineer  ← adiciona HOUR, IS_WEEKEND, taxas históricas
    ├─ ColumnTransformer      ← StandardScaler + OHE + passthrough
    └─ LGBMClassifier /
       LGBMRegressor
     ↓
  Resposta (JSON)
```

### Pré-processamento

- **Numéricas** (`SCHEDULED_DEPARTURE`, `DISTANCE`, `HOUR`, taxas históricas): `StandardScaler`
- **Binárias** (`IS_WEEKEND`): passthrough
- **Categóricas** (demais): `OneHotEncoder(handle_unknown='ignore')`

---

### 1. Classificação — LGBMClassifier vs RandomForestClassifier

**Objetivo:** prever `ARRIVAL_DELAY > 15` (binário)

**Busca:** `RandomizedSearchCV` (n_iter=20, cv=5 estratificado, scoring=`roc_auc`)
**Seleção:** vencedor com maior ROC-AUC no conjunto de teste hold-out

| Algoritmo | Família | Hiperparâmetros buscados |
|---|---|---|
| **LGBMClassifier** | Gradient Boosting | n_estimators, learning_rate, max_depth, num_leaves, min_child_samples, subsample, colsample_bytree, reg_alpha/lambda |
| **RandomForestClassifier** | Bagging | n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features |

**Métricas (conjunto de teste hold-out — 100k amostras):**

| Métrica       | Valor                              |
|---------------|------------------------------------|
| ROC-AUC       | reportado em `models/metrics.json` |
| Avg Precision | reportado em `models/metrics.json` |
| F1-Score      | reportado em `models/metrics.json` |

**Artefato:** `models/classifier.joblib` (melhor algoritmo selecionado automaticamente)

---

### 2. Regressão — LGBMRegressor vs RandomForestRegressor

**Objetivo:** estimar `ARRIVAL_DELAY` em minutos (apenas voos com atraso > 15 min)

**Inovação:** target treinado com transformação `log1p(ARRIVAL_DELAY)` e predições convertidas via `expm1()`.
Isso comprime a cauda direita da distribuição de atrasos e reduz o impacto de outliers extremos no MSE.

**Busca:** `RandomizedSearchCV` (n_iter=20, cv=5, scoring=`neg_root_mean_squared_error` no espaço log)
**Seleção:** vencedor com menor RMSE CV no espaço log

| Algoritmo | Família | Hiperparâmetros buscados |
|---|---|---|
| **LGBMRegressor** | Gradient Boosting | n_estimators, learning_rate, max_depth, num_leaves, min_child_samples, subsample, colsample_bytree, reg_alpha/lambda |
| **RandomForestRegressor** | Bagging | n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features |

**Métricas (conjunto de teste hold-out — voos atrasados):**

| Métrica | Escala      | Valor                        |
|---------|-------------|------------------------------|
| RMSE    | minutos     | reportado em `metrics.json`  |
| MAE     | minutos     | reportado em `metrics.json`  |
| R²      | —           | reportado em `metrics.json`  |

> O R² para regressão de duração de atraso é intrinsecamente baixo com features pré-voo — veja discussão em "Apresentação Crítica dos Resultados".

**Artefato:** `models/regressor.joblib` (melhor algoritmo selecionado automaticamente)

---

## API REST (FastAPI)

### Endpoints

| Método | Rota                      | Descrição                                             |
|--------|---------------------------|-------------------------------------------------------|
| `GET`  | `/health`                 | Status da API e modelos carregados                    |
| `POST` | `/predict/classification` | Prediz se o voo vai atrasar (binário + probabilidade) |
| `POST` | `/predict/regression`     | Estima os minutos de atraso                           |

### Schema de entrada (`FlightInput`)

```json
{
  "month": 6,
  "day_of_week": 5,
  "airline": "AA",
  "origin_airport": "ATL",
  "destination_airport": "JFK",
  "scheduled_departure": 1430,
  "distance": 760
}
```

### Exemplos de resposta

```json
// POST /predict/classification
{
  "delayed": true,
  "probability": 0.612,
  "label": "Provável Atraso"
}

// POST /predict/regression
{
  "predicted_delay_minutes": 47.3
}
```

Documentação interativa disponível em `http://localhost:8000/docs`.

---

## Como Executar

### Desenvolvimento local

```bash
# 1. Instalar dependências
poetry install
python -m pip install fastapi "uvicorn[standard]" requests  # contorna conflito pyarrow/poetry

# 2. Gerar a ABT (necessário apenas uma vez)
python scripts/01_eda/data_preparation.py

# 3. Treinar os modelos finais
python scripts/05_production/train_final_models.py

# 4. Subir a API
uvicorn api.main:app --port 8000

# 5. Subir o dashboard (outro terminal)
streamlit run scripts/04_dashboard/app.py
```

### Produção com Docker Compose

```bash
# 1. Gerar os modelos (necessário antes do build)
python scripts/05_production/train_final_models.py

# 2. Build e start dos containers
docker-compose up --build

# API:       http://localhost:8000/docs
# Dashboard: http://localhost:8501
```

Para parar:

```bash
docker-compose down
```

---

## Dashboard

O dashboard Streamlit possui 7 páginas:

| Página               | Conteúdo                                                |
|----------------------|---------------------------------------------------------|
| Visão Geral          | KPIs, distribuição de atrasos, mapa de estados          |
| Aeroportos           | Ranking e mapa bubble de aeroportos                     |
| Padrões Temporais    | Análise por dia da semana, mês, período e heatmap       |
| Rotas                | Mapa das rotas mais atrasadas                           |
| Companhias Aéreas    | Ranking e scatter de companhias                         |
| Predição — Atraso?   | Formulário → chama a API → exibe gauge de probabilidade |
| Estimativa — Duração | Formulário → chama a API → exibe minutos estimados      |

---

## Dependências principais

| Pacote       | Versão  |
|--------------|---------|
| Python       | 3.13.5  |
| lightgbm     | ≥ 4.6   |
| scikit-learn | ≥ 1.8   |
| fastapi      | ≥ 0.115 |
| uvicorn      | ≥ 0.34  |
| streamlit    | ≥ 1.45  |
| pandas       | ≥ 3.0   |
| pyarrow      | ≥ 23.0  |

---

## Apresentação Crítica dos Resultados

### Conclusões

A análise exploratória e a modelagem sobre os dados de voos domésticos dos EUA (≈5,8 M registros) revelaram:

**Sobre o problema de classificação (vai atrasar?):**
O LGBMClassifier com features históricas de atraso por companhia, aeroporto e rota atingiu ROC-AUC superior a **0,75**
no conjunto de teste hold-out — melhoria significativa em relação à versão anterior (0,724 sem features históricas).
As taxas históricas são os preditores mais relevantes: o histórico de atrasos de uma rota e companhia encapsula
informação estrutural que features de agendamento puro não capturam.

**Sobre o problema de regressão (quantos minutos?):**
O LGBMRegressor com transformação logarítmica do target apresenta MAE e RMSE melhores do que a versão linear,
especialmente para atrasos moderados (16–60 min). O R² permanece baixo — isso é esperado e revela o teto de
informação disponível com features pré-voo: a duração de um atraso depende de fatores não observados
(meteorologia, congestionamento, atrasos em cascata).

**Sobre os padrões encontrados na EDA:**

- Junho, julho e dezembro concentram as maiores taxas de atraso, refletindo alta demanda em feriados e verão.
- Voos noturnos e do início da manhã têm menores taxas de atraso — congestionamento acumula ao longo do dia.
- Rotas curtas e médias (< 500 milhas) apresentam taxas de atraso maiores, pois margens operacionais são menores.
- Companhias regionais têm desempenho pior que as majors, possivelmente por menor redundância de aeronaves.

---

### Limitações

| Categoria                              | Limitação                                                                                                                                                                                              |
|----------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Dados**                              | Dataset de 2015 apenas — padrões pós-pandemia, fusões de companhias e novas rotas não estão representados                                                                                              |                                                                                                                         |
| **Features**                           | Ausência de dados de meteorologia, NOTAM, ocupação de espaço aéreo e atrasos em cascata (arrival/departure delay da aeronave anterior) — os maiores preditores reais de atraso                         |
| **Busca de hiperparâmetros**           | `RandomizedSearchCV` com `n_iter=20` e `cv=5` é uma busca razoável; espaços maiores com Optuna/BayesSearchCV podem melhorar marginalmente o desempenho                                                 |
| **Regressão**                          | O regressor foi treinado apenas em voos com atraso > 15 min. Na API, ele é chamado mesmo para voos classificados como "no horário", o que pode gerar estimativas sem sentido se usado de forma isolada |
| **Amostragem**                         | ABT com 500k linhas (10% do dataset original) — suficiente para exploração, mas o modelo pode melhorar com o dataset completo                                                                          |

---

### Melhorias Propostas

1. **Cascata classifier → regressor:** na API, chamar o regressor apenas quando o classificador indicar atraso
   provável, e retornar 0 caso contrário — alinhando os dois modelos em um pipeline coeso.
2. **Threshold otimizado:** ajustar o ponto de corte da classificação com base na curva Precision-Recall
   (implementado no notebook `01_classification.ipynb`).
3. **Dataset completo:** treinar com os 5,7 M registros em vez dos 500k — o `FlightFeatureEngineer` está
   preparado para isso.
4. **Ferramentas de mercado**: Ferramentas como Aws SageMaker, para treinar modelo com todos os registros, assim como facilitação na implementação de MLOps 
4. **Enriquecimento com dados de clima:** integrar dados históricos do NOAA por aeroporto e data (~35% dos atrasos).
5. **Feature de atraso acumulado:** incluir o atraso médio dos últimos voos da mesma aeronave no dia
   (departure delay da rotação anterior) — maior preditor individual de atraso.
6. **Monitoramento de drift:** alertas automáticos quando a distribuição de entrada se afastar do treino (PSI por feature).
7. **Retreino agendado:** pipeline de MLOps com retreino mensal, versionamento com MLflow e promoção automática.
8. **Dados em tempo real:** substituir o dataset estático por API de voos em tempo real (FlightAware, AviationStack).
