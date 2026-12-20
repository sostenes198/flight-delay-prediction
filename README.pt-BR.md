**Português (Brasil)** | [English](README.md)

<img src="docs/assets/banner.pt-BR.png" alt="Previsão de atraso de voos. Serviço FastAPI. Classificador ROC-AUC 0,67. Regressor com R² perto de zero." width="100%">

# Previsão de atraso de voos nos EUA

[![CI](https://github.com/sostenes198/flight-delay-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/sostenes198/flight-delay-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![License](https://img.shields.io/badge/license-MIT-green)

Prevê se um voo doméstico nos EUA vai chegar com mais de 15 minutos de atraso e, para os que atrasam, quantos minutos. Um pipeline do scikit-learn faz as features. O FastAPI serve os modelos. Um painel em Streamlit explora a amostra de 2015 e chama a API.

O que este repositório mostra é o pipeline e uma leitura honesta das métricas. O classificador fica só moderadamente acima do acaso. O regressor mal supera prever o atraso médio.

Nasceu como o desafio da Fase 3 da Pós-Tech em Machine Learning Engineering da FIAP e depois foi limpo: testes, CI, um treino reproduzível e este texto.

## Demonstração

![Swagger UI: health check, classificação de atraso e minutos de atraso](docs/assets/swagger-demo.gif)

API com o modelo local. Vídeo completo: [docs/assets/swagger-demo.mp4](docs/assets/swagger-demo.mp4).

![Painel Streamlit: visão geral, mapa de rotas, classificação e estimativa](docs/assets/dashboard-demo.gif)

Painel contra a mesma API. Vídeo completo: [docs/assets/dashboard-demo.mp4](docs/assets/dashboard-demo.mp4).

Voo da American Airlines, julho, sexta, ATL → JFK, partida 14:30, 760 milhas:

| Chamada | Resultado |
|---|---|
| `POST /predict/classification` | atraso, probabilidade **0,527** |
| `POST /predict/regression` | **41,5 minutos** |

O número da regressão é uma estimativa do tamanho do atraso. Ele só faz sentido quando um atraso já é esperado. Veja [Resultados e limites](#resultados-e-limites).

## Resultados e limites

![Métricas no conjunto de teste para o classificador e os dois regressores](docs/assets/model-comparison.png)

Teste hold-out, divisão estratificada 80/20, `random_state=42`. Cerca de **17,9%** dos voos da amostra chegam com mais de 15 minutos de atraso. A mediana do atraso na chegada é antecipada (cerca de −5 minutos). A média é puxada pela cauda (cerca de +4 minutos).

### O voo vai atrasar?

Alvo: `ARRIVAL_DELAY > 15`. O modelo salvo é um **Random Forest** (150 árvores, `max_depth=30`, `class_weight=balanced_subsample`). O outro candidato foi o LightGBM.

| Modelo | ROC-AUC (CV) | ROC-AUC (teste) | Average precision | F1 em 0,50 |
|---|---:|---:|---:|---:|
| LightGBM | 0,660 | 0,672 | 0,302 | 0,375 |
| **Random Forest** | **0,665** | **0,673** | **0,311** | **0,374** |

O ROC-AUC de treino da floresta salva é **0,790**. A distância até 0,673 no teste é overfitting, e 0,673 em si é um poder de ordenação modesto. No corte de 0,50 o F1 fica em 0,37, fraco para um alerta operacional de "vai atrasar?". A floresta entrou porque o ROC-AUC na validação cruzada foi maior, e as métricas de teste foram recalculadas a partir do arquivo salvo, no mesmo split.

### Quantos minutos, depois que atrasou?

Os regressores só veem voos que já atrasaram mais de 15 minutos (71.648 no treino, 17.912 no teste). Durante o treino o alvo é `log1p(minutos)`. A API aplica `expm1` antes de devolver o número. O modelo salvo é o **LightGBM**.

| Modelo | RMSE (teste) | MAE (teste) | R² (teste) |
|---|---:|---:|---:|
| **LightGBM** | **63,9 min** | **34,1 min** | **0,013** |
| Random Forest | 65,0 min | 34,6 min | −0,021 |

Um R² de 0,013 significa que o modelo dá um passo pequeno além de prever o atraso médio dos voos atrasados. Um erro típico de cerca de uma hora é grande demais para publicar um horário. O painel diz isso na página de estimativa, e a API não finge o contrário.

### O que o serviço não faz

- `/predict/regression` não consulta o classificador antes. Sempre devolve uma magnitude, inclusive para um voo que o classificador marcaria como no horário. Os dois modelos só formam uma cascata se quem chama usar assim.
- Companhia, aeroporto ou rota que não apareceu no treino cai na taxa global guardada dentro do pipeline.
- Parte dos códigos de aeroporto de 2015 é numérica (`10135`), em vez das três letras usuais. O painel lista o que está na amostra.
- `models/classifier.joblib` tem cerca de **188 MB** e está no **Git LFS**. É preciso `git lfs pull` antes de a API conseguir carregá-lo.

## Arquitetura

```mermaid
flowchart LR
    sample["abt_flights_sample.parquet<br/>499.999 voos"] --> train["train_final_models.py"]
    train --> clf["classifier.joblib<br/>Random Forest"]
    train --> reg["regressor.joblib<br/>LightGBM"]
    clf --> api["FastAPI :8000"]
    reg --> api
    api --> dash["Streamlit :8501"]
```

`FlightFeatureEngineer` fica em `api/feature_engineer.py` e é o primeiro passo dos dois pipelines. Ele acrescenta a hora, um indicador de fim de semana e taxas históricas de atraso por companhia, aeroporto e rota. O regressor também recebe a magnitude média histórica. Essas taxas são aprendidas no split de treino e vão dentro do pickle, então a API não precisa de uma tabela de lookup à parte. O joblib grava o caminho `api.feature_engineer`, por isso a API importa esse módulo antes de carregar os arquivos.

## Dados

A amostra vem dos voos domésticos dos EUA em 2015, publicados pelo Bureau of Transportation Statistics e espelhados no dataset da Kaggle **2015 Flight Delays and Cancellations** (`flights.csv`, `airlines.csv`, `airports.csv`).

| Caminho | No git? | Papel |
|---|---|---|
| `data/processed/abt_flights_sample.parquet` | sim | Tabela de treino e fatos do painel. 499.999 voos. |
| `sources/airlines.csv`, `sources/airports.csv` | não (`sources/` está no gitignore) | Nomes das companhias e coordenadas dos aeroportos, para o painel. |
| `sources/flights.csv` | não | Ano bruto completo, usado nos notebooks exploratórios. |

Coloque os dois CSVs pequenos em `sources/` antes de abrir o painel. A API em si só precisa dos arquivos joblib.

## API

| Método | Caminho | Corpo | Resposta |
|---|---|---|---|
| `GET` | `/health` | — | `{"status":"ok","models":["classifier","regressor"]}` |
| `POST` | `/predict/classification` | `FlightInput` | `delayed`, `probability`, `label` |
| `POST` | `/predict/regression` | `FlightInput` | `predicted_delay_minutes` |

`month` vai de 1 a 12, `day_of_week` de 1 a 7, `scheduled_departure` é HHMM de 0 a 2359, `distance` é em milhas e precisa ser positiva. Corpo inválido devolve 422. Se um arquivo de modelo falta, o processo falha na subida. Se um modelo não foi carregado, as rotas de previsão devolvem 503.

```bash
curl -s -X POST http://localhost:8000/predict/classification \
  -H "Content-Type: application/json" \
  -d '{"month":7,"day_of_week":5,"airline":"AA","origin_airport":"ATL","destination_airport":"JFK","scheduled_departure":1430,"distance":760}'
```

Documentação interativa: `http://localhost:8000/docs`.

## Organização

```
api/                     App FastAPI, schemas, transformer compartilhado
scripts/01_eda           Notebooks exploratórios
scripts/03_train         Notebooks de experimento (classificação, regressão, cluster)
scripts/04_dashboard     App Streamlit
scripts/05_production    Entrada do treino final
data/processed           Amostra usada no treino e no painel
models                   classifier.joblib, regressor.joblib, metrics.json
tests                    Testes da API e do feature engineer (modelos stub, sem LFS)
```

Os notebooks em `scripts/` são o rastro da pesquisa. Ficam fora do linter. O caminho de produção é `train_final_models.py` mais `api/`.

## Como rodar

Python 3.13 e [Poetry](https://python-poetry.org/). Git LFS para os modelos.

```bash
git lfs pull
poetry install --with dev
poetry run pytest
poetry run ruff check api tests
poetry run uvicorn api.main:app --port 8000
```

Em outro terminal, com `sources/airlines.csv` e `sources/airports.csv` no lugar:

```bash
poetry run streamlit run scripts/04_dashboard/app.py
```

O painel lê `API_URL` (padrão `http://localhost:8000`). Veja `.env.example`.

O Docker Compose sobe as duas imagens e publica `8000` e `8501`. A imagem da API copia `models/`, então os arquivos reais do LFS precisam estar no disco. A imagem do painel copia `sources/` e `data/`.

```bash
docker compose up --build
```

## Treino

```bash
poetry run python scripts/05_production/train_final_models.py
```

O script compara LightGBM e Random Forest em cada problema (15 iterações de busca aleatória, CV de 3 folds) e grava o vencedor mais `models/metrics.json`.

`TRAIN_N_JOBS` controla os workers da busca. O padrão `-1` usa todos os núcleos e, neste dataset, vários processos de vários gigabytes. Num computador pessoal, `TRAIN_N_JOBS=2` é o valor usado para ajustar o regressor publicado.

`RESUME_REGRESSOR=1` carrega `models/classifier.joblib`, mede o teste e treina só os regressores. Foi assim que o regressor publicado foi ajustado, depois que o classificador já estava salvo.

## Testes e CI

`poetry run pytest` cobre a validação do pedido, os helpers de período do dia e estação, as duas rotas de previsão e o transformer de features (taxas, categorias inéditas, magnitude). Os testes instalam modelos stub e não leem os joblibs, então o CI não baixa o Git LFS.

O GitHub Actions (`.github/workflows/ci.yml`) roda Ruff, pytest e `docker build` do `Dockerfile.api` em Python 3.13.

## Licença

[MIT](LICENSE) © 2026 Sóstenes Gonçalves de Souza
