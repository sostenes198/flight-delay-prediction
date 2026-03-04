# Flight Delay Prediction — ML Engineering (FIAP Pós-Tech)

Sistema completo de predição de atrasos de voos nos EUA (2015), com pipeline de dados, treinamento de modelos, API REST e dashboard interativo.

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
│   └── regressor.joblib
├── scripts/
│   ├── 01_eda/
│   │   ├── data_preparation.py  # Pipeline de ETL e feature engineering
│   │   └── 01_eda.ipynb         # Análise exploratória
│   ├── 02_train/
│   │   ├── 01_classification.ipynb  # Classificação (atraso binário)
│   │   ├── 02_regression.ipynb      # Regressão (minutos de atraso)
│   │   └── 03_unsupervised.ipynb    # Clustering de perfis de voo
│   ├── 03_advanced/
│   │   └── 01_advanced_analysis.ipynb  # Análises avançadas (SHAP, curvas, etc.)
│   ├── 04_dashboard/
│   │   └── app.py               # Dashboard Streamlit (5 páginas analíticas + 2 de predição)
│   └── 05_production/
│       └── train_final_models.py  # Treino final + persistência dos .joblib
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
Prever se um voo vai atrasar mais de 15 minutos na chegada (**classificação**) e, caso atrase, estimar quantos minutos de atraso (**regressão**).

### Features utilizadas

| Feature | Tipo | Descrição |
|---|---|---|
| `MONTH` | Categórica | Mês do voo (1–12) |
| `DAY_OF_WEEK` | Categórica | Dia da semana (1=Seg, 7=Dom) |
| `AIRLINE` | Categórica | Código IATA da companhia aérea |
| `ORIGIN_AIRPORT` | Categórica | Aeroporto de origem (IATA) |
| `DESTINATION_AIRPORT` | Categórica | Aeroporto de destino (IATA) |
| `SCHEDULED_DEPARTURE` | Numérica | Horário previsto de partida (HHMM) |
| `DISTANCE` | Numérica | Distância do voo em milhas |
| `TIME_PERIOD` | Derivada | Período do dia (Morning/Afternoon/Evening/Night) |
| `SEASON` | Derivada | Estação do ano (Winter/Spring/Summer/Autumn) |

> `TIME_PERIOD` e `SEASON` são derivadas automaticamente na API a partir de `scheduled_departure` e `month`.

### Pré-processamento

Pipeline `sklearn`:
- **Numérico** (`SCHEDULED_DEPARTURE`, `DISTANCE`): `StandardScaler`
- **Categórico** (demais): `OneHotEncoder(handle_unknown='ignore')`

### 1. Classificador — LGBMClassifier

**Objetivo:** prever `ARRIVAL_DELAY > 15` (binário)

| Parâmetro | Valor (melhor) |
|---|---|
| `class_weight` | `balanced` |
| `n_estimators` | 300 |
| `max_depth` | 8 |
| `num_leaves` | 127 |
| `learning_rate` | 0.1 |

**Métricas (conjunto de treino — 500k amostras, CV=3):**

| Métrica | Valor |
|---|---|
| ROC-AUC | **0.724** |

**Busca:** `RandomizedSearchCV` (n_iter=5, cv=3, scoring=`roc_auc`)

**Artefato:** `models/classifier.joblib`

---

### 2. Regressor — LGBMRegressor

**Objetivo:** estimar `ARRIVAL_DELAY` em minutos (apenas voos com atraso > 15 min)

| Parâmetro | Valor (melhor) |
|---|---|
| `n_estimators` | 100 |
| `max_depth` | 6 |
| `num_leaves` | 127 |
| `learning_rate` | 0.2 |

**Métricas (conjunto de treino):**

| Métrica | Valor |
|---|---|
| RMSE | **63.3 min** |
| MAE | **38.9 min** |
| R² | **0.073** |

**Busca:** `RandomizedSearchCV` (n_iter=5, cv=3, scoring=`neg_root_mean_squared_error`)

**Artefato:** `models/regressor.joblib`

---

## API REST (FastAPI)

### Endpoints

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/health` | Status da API e modelos carregados |
| `POST` | `/predict/classification` | Prediz se o voo vai atrasar (binário + probabilidade) |
| `POST` | `/predict/regression` | Estima os minutos de atraso |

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
{"delayed": true, "probability": 0.598, "label": "Provável Atraso"}

// POST /predict/regression
{"predicted_delay_minutes": 64.67}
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

| Página | Conteúdo |
|---|---|
| Visão Geral | KPIs, distribuição de atrasos, mapa de estados |
| Aeroportos | Ranking e mapa bubble de aeroportos |
| Padrões Temporais | Análise por dia da semana, mês, período e heatmap |
| Rotas | Mapa das rotas mais atrasadas |
| Companhias Aéreas | Ranking e scatter de companhias |
| Predição — Atraso? | Formulário → chama a API → exibe gauge de probabilidade |
| Estimativa — Duração | Formulário → chama a API → exibe minutos estimados |

---

## Dependências principais

| Pacote | Versão |
|---|---|
| Python | 3.13.5 |
| lightgbm | ≥ 4.6 |
| scikit-learn | ≥ 1.8 |
| fastapi | ≥ 0.115 |
| uvicorn | ≥ 0.34 |
| streamlit | ≥ 1.45 |
| pandas | ≥ 3.0 |
| pyarrow | ≥ 23.0 |

---

## Apresentação Crítica dos Resultados

### Conclusões

A análise exploratória e a modelagem sobre os dados de voos domésticos dos EUA em 2015 (≈5,8 M registros) revelaram padrões consistentes e actionable:

**Sobre o problema de classificação (vai atrasar?):**
O LGBMClassifier atingiu ROC-AUC de **0,724**, resultado razoável dado que o modelo utiliza exclusivamente informações disponíveis *antes da decolagem* — sem dados de meteorologia, congestionamento de pista ou atrasos em cadeia. O balanceamento de classes (`class_weight='balanced'`) foi essencial: sem ele, o modelo tende a ignorar a classe positiva, que representa cerca de 20% dos voos.

**Sobre o problema de regressão (quantos minutos?):**
O LGBMRegressor apresentou RMSE de **63,3 min**, MAE de **38,9 min** e R² de apenas **0,073**. Este resultado é o mais revelador do projeto: a duração de um atraso é intrinsecamente imprevisível com features pré-voo. O fenômeno é fortemente dependente de fatores não observados (condições meteorológicas no momento do voo, atrasos em cascata de aeronaves anteriores, ocupação do espaço aéreo), o que explica o baixo poder explicativo. O modelo é útil como estimativa de ordem de grandeza, não como predição precisa.

**Sobre os padrões encontrados na EDA:**
- Junho, julho e dezembro concentram as maiores taxas de atraso, refletindo alta demanda em feriados e verão.
- Voos noturnos e do início da manhã têm menores taxas de atraso — congestionamento acumula ao longo do dia.
- Rotas curtas e médias (< 500 milhas) apresentam taxas de atraso maiores, pois margens operacionais são menores.
- Companhias regionais têm desempenho pior que as majors, possivelmente por menor redundância de aeronaves.

---

### Limitações

| Categoria | Limitação |
|---|---|
| **Dados** | Dataset de 2015 apenas — padrões pós-pandemia, fusões de companhias e novas rotas não estão representados |
| **Features** | Ausência de dados de meteorologia, NOTAM, ocupação de espaço aéreo e atrasos em cascata (arrival/departure delay da aeronave anterior) — os maiores preditores reais de atraso |
| **Avaliação** | Métricas reportadas são do conjunto de treino; não foi separado um conjunto de teste hold-out por falta de dados temporais de validação |
| **Busca de hiperparâmetros** | `RandomizedSearchCV` com `n_iter=5` e `cv=3` é uma busca mínima; espaços de busca maiores podem melhorar o desempenho |
| **Regressão** | O regressor foi treinado apenas em voos com atraso > 15 min. Na API, ele é chamado mesmo para voos classificados como "no horário", o que pode gerar estimativas sem sentido se usado de forma isolada |
| **Amostragem** | ABT com 500k linhas (10% do dataset original) — suficiente para exploração, mas o modelo pode melhorar com o dataset completo |
| **Drift** | Sem monitoramento de data drift ou concept drift em produção |
| **Validação temporal** | Cross-validation aleatório pode vazar informação temporal; validação walk-forward seria mais rigorosa para dados de séries temporais |

---

### Melhorias Propostas

**Curto prazo (impacto imediato):**
1. **Adicionar hold-out temporal:** separar os últimos 2 meses do dataset como conjunto de teste, garantindo avaliação sem vazamento.
2. **Features derivadas de histórico:** taxa de atraso histórica por rota, companhia e aeroporto de origem (calculada fora do janela de avaliação para evitar leakage).
3. **Cascata classifier → regressor:** na API, chamar o regressor apenas quando o classificador indicar atraso provável, e retornar 0 caso contrário — alinhando os dois modelos em um pipeline coeso.
4. **Threshold otimizado:** ajustar o ponto de corte da classificação com base na curva Precision-Recall, priorizando recall (avisar sobre atrasos reais) ou precision conforme o caso de uso.

**Médio prazo (melhoria de qualidade):**
1. **Enriquecimento com dados de clima:** integrar dados históricos do NOAA por aeroporto e data, que são a causa de ~35% dos atrasos.
2. **Feature de atraso acumulado:** incluir o atraso médio dos últimos voos da mesma aeronave no dia (departure delay da rotação anterior), o maior preditor individual de atraso.
3. **Validação temporal (walk-forward):** treinar em meses 1–10 e validar em meses 11–12, repetindo a janela — avaliação mais realista para dados de voos.
4. **Hyperparameter tuning mais amplo:** aumentar `n_iter` para 20–50 e usar Optuna ou BayesSearchCV.

**Longo prazo (escalabilidade e produção):**
1. **Monitoramento de drift:** implementar alertas automáticos quando a distribuição de entrada se afastar significativamente do treino (ex: PSI por feature).
2. **Retreino agendado:** pipeline de MLOps com retreino mensal usando dados recentes, versionamento de modelos com MLflow e promoção automática se a métrica melhorar.
3. **Dados em tempo real:** substituir o dataset estático por uma API de dados de voos em tempo real (ex: FlightAware, AviationStack) para predições operacionais.
4. **Explicabilidade:** adicionar endpoint `/explain` na API com valores SHAP por predição, permitindo ao usuário entender *por que* o voo foi classificado como atrasado.
