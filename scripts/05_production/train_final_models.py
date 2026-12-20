"""
Treino Final dos Modelos de Produção — Etapa 5
===============================================
Compara dois algoritmos para cada problema e salva o vencedor:

  Classificação: LGBMClassifier vs RandomForestClassifier → selecionado por ROC-AUC CV
  Regressão:     LGBMRegressor  vs RandomForestRegressor  → selecionado por RMSE CV (log-space)

Gera:
  models/classifier.joblib   → melhor classificador
  models/regressor.joblib    → melhor regressor
  models/metrics.json        → métricas de treino e teste de todos os modelos

Executar: python scripts/05_production/train_final_models.py

Arquitetura do Pipeline produtivo:
  1. FlightFeatureEngineer  → adiciona HOUR, IS_WEEKEND e taxas históricas
                              de atraso por companhia, aeroporto e rota.
                              Embutido no Pipeline: a API não precisa de
                              lookup externo.
  2. ColumnTransformer       → StandardScaler (numéricas), OHE (categóricas),
                              passthrough (binárias).
  3. LGBMClassifier /        → modelo final com hiperparâmetros otimizados.
     LGBMRegressor
"""

import os
import sys
import json
import joblib

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, KFold, train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
)
from lightgbm import LGBMClassifier, LGBMRegressor

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA_PATH = os.path.join(ROOT, 'data', 'processed', 'abt_flights_sample.parquet')

# ── Importar FlightFeatureEngineer do módulo compartilhado ───────────────────
# A classe DEVE residir em api.feature_engineer para que o joblib registre o
# caminho correto no pickle. Sem isso, ao carregar na API ocorre:
#   AttributeError: Can't get attribute 'FlightFeatureEngineer' on __main__
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from api.feature_engineer import FlightFeatureEngineer  # noqa: E402
MODELS_DIR = os.path.join(ROOT, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Configurações ─────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.20
N_ITER       = 15
CV_FOLDS     = 3
# TRAIN_N_JOBS caps the search workers. -1 uses every core and, on this dataset,
# several multi-GB processes at once.
N_JOBS = int(os.environ.get("TRAIN_N_JOBS", "-1"))

# ── Definição de features ─────────────────────────────────────────────────────
FEATURES_INPUT = [
    'MONTH', 'DAY_OF_WEEK', 'AIRLINE', 'ORIGIN_AIRPORT',
    'DESTINATION_AIRPORT', 'SCHEDULED_DEPARTURE', 'DISTANCE',
    'TIME_PERIOD', 'SEASON',
]

# Probabilidade de atraso + magnitude histórica de atraso (regressor)
NUMERIC_FEATURES = [
    'SCHEDULED_DEPARTURE', 'DISTANCE', 'HOUR',
    'airline_delay_rate', 'origin_airport_delay_rate',
    'destination_airport_delay_rate', 'route_delay_rate',
    'airline_avg_delay', 'origin_airport_avg_delay',
    'destination_airport_avg_delay', 'route_avg_delay',
]
NUMERIC_FEATURES_CLF = [
    'SCHEDULED_DEPARTURE', 'DISTANCE', 'HOUR',
    'airline_delay_rate', 'origin_airport_delay_rate',
    'destination_airport_delay_rate', 'route_delay_rate',
]
BINARY_FEATURES  = ['IS_WEEKEND']
CATEG_FEATURES   = [
    'MONTH', 'DAY_OF_WEEK', 'AIRLINE', 'ORIGIN_AIRPORT',
    'DESTINATION_AIRPORT', 'TIME_PERIOD', 'SEASON',
]


# ═══════════════════════════════════════════════════════════════════════════════
# Preprocessador compartilhado
# ═══════════════════════════════════════════════════════════════════════════════

def build_preprocessor(numeric_features=None):
    """Preprocessador parametrizável: classificador usa NUMERIC_FEATURES_CLF,
    regressor usa NUMERIC_FEATURES (inclui magnitude features)."""
    if numeric_features is None:
        numeric_features = NUMERIC_FEATURES_CLF
    return ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('bin', 'passthrough',   BINARY_FEATURES),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEG_FEATURES),
        ],
        remainder='drop',
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Carregamento e preparação dos dados
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 65)
print("TREINO FINAL DOS MODELOS — FLIGHT DELAY PREDICTION")
print("Algoritmos: LightGBM vs RandomForest (classificação e regressão)")
print("=" * 65)

print(f"\nCarregando dados: {DATA_PATH}")
df = pd.read_parquet(DATA_PATH)

for col in CATEG_FEATURES:
    if col in df.columns:
        df[col] = df[col].astype(str)

X_all = df[FEATURES_INPUT].copy()
y_clf = (df['ARRIVAL_DELAY'] > 15).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_clf, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_clf
)

print(f"  Treino: {len(X_train):,} | Teste: {len(X_test):,}")
print(f"  Taxa de atraso (treino): {y_train.mean():.1%}")

metrics_report = {}


# ═══════════════════════════════════════════════════════════════════════════════
# 1. CLASSIFICADORES
# ═══════════════════════════════════════════════════════════════════════════════

if os.environ.get("RESUME_REGRESSOR") == "1":
    clf_path = os.path.join(MODELS_DIR, "classifier.joblib")
    print(f"\nRetomando do classificador salvo. Regressor com TRAIN_N_JOBS={N_JOBS}.")
    best_clf = joblib.load(clf_path)
    winner_clf_name = type(best_clf.named_steps["clf"]).__name__
    y_prob_train = best_clf.predict_proba(X_train)[:, 1]
    y_prob_test = best_clf.predict_proba(X_test)[:, 1]
    y_pred_test = best_clf.predict(X_test)
    auc_train = roc_auc_score(y_train, y_prob_train)
    auc_test = roc_auc_score(y_test, y_prob_test)
    ap_test = average_precision_score(y_test, y_prob_test)
    f1_test = f1_score(y_test, y_pred_test)
    clf_params = {
        f"clf__{key}": value
        for key, value in best_clf.named_steps["clf"].get_params().items()
    }
    winner_metrics = {
        "roc_auc_cv": None,
        "roc_auc_test": round(auc_test, 4),
        "avg_precision": round(ap_test, 4),
        "f1_score": round(f1_test, 4),
        "best_params": clf_params,
        "note": "Loaded from the saved classifier; the other candidate was not retrained.",
    }
    metrics_report["classifiers"] = {winner_clf_name: winner_metrics}
    metrics_report["classifier"] = {
        "algorithm": winner_clf_name,
        "roc_auc_cv": None,
        "roc_auc_train": round(auc_train, 4),
        "roc_auc_test": round(auc_test, 4),
        "avg_precision": round(ap_test, 4),
        "f1_score": round(f1_test, 4),
        "best_params": clf_params,
    }
    print(f"  Classificador carregado: {winner_clf_name} | ROC-AUC teste: {auc_test:.4f}")
    clf_rates = best_clf.named_steps["feat"].get_rates()
    print(f"  Taxas históricas exportadas: {len(clf_rates['rate_maps'])} categorias, "
          f"{len(clf_rates['route_rate_map'])} rotas.")
else:
    print("\n" + "─" * 65)
    print(f"[1/2] Classificadores (atraso > 15 min) — LightGBM vs RandomForest ({N_ITER} iter × {CV_FOLDS}-fold)")
    print("─" * 65)

    cv_clf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # ── LGBMClassifier ─────────────────────────────────────────────────────────
    pipeline_lgbm_clf = Pipeline([
        ('feat', FlightFeatureEngineer()),
        ('pre',  build_preprocessor()),
        ('clf',  LGBMClassifier(
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            verbose=-1,
        )),
    ])

    param_lgbm_clf = {
        'clf__n_estimators':      [100, 200, 300],
        'clf__learning_rate':     [0.05, 0.08, 0.10],
        'clf__max_depth':         [5, 7, 9, -1],
        'clf__num_leaves':        [63, 100, 127],
        'clf__min_child_samples': [20, 50, 100],
        'clf__subsample':         [0.8, 0.9, 1.0],
        'clf__colsample_bytree':  [0.8, 0.9, 1.0],
        'clf__reg_alpha':         [0.0, 0.1, 0.5],
        'clf__reg_lambda':        [0.0, 0.1, 0.5],
    }

    print("\n  → LGBMClassifier...")
    search_lgbm_clf = RandomizedSearchCV(
        pipeline_lgbm_clf, param_distributions=param_lgbm_clf,
        n_iter=N_ITER, cv=cv_clf, scoring='roc_auc',
        n_jobs=N_JOBS, random_state=RANDOM_STATE, verbose=1,
    )
    search_lgbm_clf.fit(X_train, y_train)

    # ── RandomForestClassifier ──────────────────────────────────────────────────
    pipeline_rf_clf = Pipeline([
        ('feat', FlightFeatureEngineer()),
        ('pre',  build_preprocessor()),
        ('clf',  RandomForestClassifier(
            class_weight='balanced_subsample',
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
        )),
    ])

    param_rf_clf = {
        'clf__n_estimators':      [100, 150, 200],
        'clf__max_depth':         [10, 20, 30],
        'clf__min_samples_split': [2, 5, 10],
        'clf__min_samples_leaf':  [1, 2, 4],
        'clf__max_features':      ['sqrt', 'log2', 0.3],
    }

    print("\n  → RandomForestClassifier...")
    search_rf_clf = RandomizedSearchCV(
        pipeline_rf_clf, param_distributions=param_rf_clf,
        n_iter=N_ITER, cv=cv_clf, scoring='roc_auc',
        n_jobs=N_JOBS, random_state=RANDOM_STATE, verbose=1,
    )
    search_rf_clf.fit(X_train, y_train)

    # ── Seleção do melhor classificador ────────────────────────────────────────
    clf_candidates = {
        'LGBMClassifier':         search_lgbm_clf,
        'RandomForestClassifier': search_rf_clf,
    }
    winner_clf_name = max(clf_candidates, key=lambda k: clf_candidates[k].best_score_)
    winner_clf_search = clf_candidates[winner_clf_name]
    best_clf = winner_clf_search.best_estimator_

    print(f"\n  Resultados:")
    for name, s in clf_candidates.items():
        est = s.best_estimator_
        auc_test = roc_auc_score(y_test, est.predict_proba(X_test)[:, 1])
        print(f"    {name:30s} → ROC-AUC CV: {s.best_score_:.4f} | Teste: {auc_test:.4f}")

    print(f"\n  ✓ Vencedor: {winner_clf_name} (ROC-AUC CV = {winner_clf_search.best_score_:.4f})")

    # ── Métricas do vencedor ────────────────────────────────────────────────────
    y_prob_train = best_clf.predict_proba(X_train)[:, 1]
    y_prob_test  = best_clf.predict_proba(X_test)[:, 1]
    y_pred_test  = best_clf.predict(X_test)

    auc_train = roc_auc_score(y_train, y_prob_train)
    auc_test  = roc_auc_score(y_test,  y_prob_test)
    ap_test   = average_precision_score(y_test, y_prob_test)
    f1_test   = f1_score(y_test, y_pred_test)

    # Comparação completa
    for name, s in clf_candidates.items():
        est    = s.best_estimator_
        y_prob = est.predict_proba(X_test)[:, 1]
        y_pred = est.predict(X_test)
        metrics_report.setdefault('classifiers', {})[name] = {
            'roc_auc_cv':    round(s.best_score_, 4),
            'roc_auc_test':  round(roc_auc_score(y_test, y_prob), 4),
            'avg_precision': round(average_precision_score(y_test, y_prob), 4),
            'f1_score':      round(f1_score(y_test, y_pred), 4),
            'best_params':   s.best_params_,
        }

    metrics_report['classifier'] = {
        'algorithm':      winner_clf_name,
        'roc_auc_cv':     round(winner_clf_search.best_score_, 4),
        'roc_auc_train':  round(auc_train, 4),
        'roc_auc_test':   round(auc_test, 4),
        'avg_precision':  round(ap_test, 4),
        'f1_score':       round(f1_test, 4),
        'best_params':    winner_clf_search.best_params_,
    }

    clf_path = os.path.join(MODELS_DIR, 'classifier.joblib')
    joblib.dump(best_clf, clf_path)
    print(f"  Salvo em: {clf_path}")

    # Exportar taxas do classificador para reutilização no regressor
    clf_rates = best_clf.named_steps['feat'].get_rates()
    print(f"  Taxas históricas exportadas: {len(clf_rates['rate_maps'])} categorias, "
          f"{len(clf_rates['route_rate_map'])} rotas.")

# Aprender magnitude histórica de atraso (E[delay | delay>15]) para o regressor
df_delayed_all = df[df['ARRIVAL_DELAY'] > 15]
feat_eng_mag   = FlightFeatureEngineer()
feat_eng_mag.fit_magnitude_rates(
    df_delayed_all[FEATURES_INPUT],
    df_delayed_all['ARRIVAL_DELAY'].to_numpy(),
)
magnitude_rates = feat_eng_mag.get_magnitude_rates()
print(f"  Magnitude rates exportadas: global_avg={magnitude_rates['global_avg_delay']:.1f} min, "
      f"{len(magnitude_rates['magnitude_maps'])} categorias, "
      f"{len(magnitude_rates['route_magnitude_map'])} rotas.")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. REGRESSORES
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 65)
print(f"[2/2] Regressores (minutos de atraso) — LightGBM vs RandomForest ({N_ITER} iter × {CV_FOLDS}-fold)")
print("─" * 65)

mask_train = y_train == 1
mask_test  = y_test  == 1
X_train_reg = X_train[mask_train].copy()
X_test_reg  = X_test[mask_test].copy()

y_raw_train = df.loc[X_train_reg.index, 'ARRIVAL_DELAY'].values
y_raw_test  = df.loc[X_test_reg.index,  'ARRIVAL_DELAY'].values

y_log_train = np.log1p(y_raw_train)
y_log_test  = np.log1p(y_raw_test)

print(f"  Treino (atrasados): {len(X_train_reg):,} | Teste (atrasados): {len(X_test_reg):,}")

cv_reg = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

# ── LGBMRegressor ──────────────────────────────────────────────────────────
pipeline_lgbm_reg = Pipeline([
    ('feat', FlightFeatureEngineer(
        precomputed_rates=clf_rates,
        precomputed_magnitude_rates=magnitude_rates,
    )),
    ('pre',  build_preprocessor(NUMERIC_FEATURES)),
    ('reg',  LGBMRegressor(
        objective='regression',
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbose=-1,
    )),
])

param_lgbm_reg = {
    'reg__n_estimators':      [200, 300, 500],
    'reg__learning_rate':     [0.03, 0.05, 0.08, 0.10],
    'reg__max_depth':         [5, 7, 9, -1],
    'reg__num_leaves':        [63, 127, 255],
    'reg__min_child_samples': [20, 50, 100],
    'reg__subsample':         [0.7, 0.8, 0.9],
    'reg__colsample_bytree':  [0.7, 0.8, 0.9],
    'reg__reg_alpha':         [0.0, 0.1, 1.0],
    'reg__reg_lambda':        [0.0, 1.0, 5.0],
}

print("\n  → LGBMRegressor (19 features, inclui magnitude histórica)...")
search_lgbm_reg = RandomizedSearchCV(
    pipeline_lgbm_reg, param_distributions=param_lgbm_reg,
    n_iter=N_ITER, cv=cv_reg, scoring='neg_root_mean_squared_error',
    n_jobs=N_JOBS, random_state=RANDOM_STATE, verbose=1,
)
search_lgbm_reg.fit(X_train_reg, y_log_train)

# ── RandomForestRegressor ─────────────────────────────────────────────────
pipeline_rf_reg = Pipeline([
    ('feat', FlightFeatureEngineer(
        precomputed_rates=clf_rates,
        precomputed_magnitude_rates=magnitude_rates,
    )),
    ('pre',  build_preprocessor(NUMERIC_FEATURES)),
    ('reg',  RandomForestRegressor(
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )),
])

param_rf_reg = {
    'reg__n_estimators':      [100, 200, 300],
    'reg__max_depth':         [10, 20, 30, None],
    'reg__min_samples_split': [2, 5, 10],
    'reg__min_samples_leaf':  [1, 2, 4],
    'reg__max_features':      ['sqrt', 'log2', 0.3],
}

print("\n  → RandomForestRegressor (19 features, inclui magnitude histórica)...")
search_rf_reg = RandomizedSearchCV(
    pipeline_rf_reg, param_distributions=param_rf_reg,
    n_iter=N_ITER, cv=cv_reg, scoring='neg_root_mean_squared_error',
    n_jobs=N_JOBS, random_state=RANDOM_STATE, verbose=1,
)
search_rf_reg.fit(X_train_reg, y_log_train)

# ── Seleção do melhor regressor ─────────────────────────────────────────────
reg_candidates = {
    'LGBMRegressor':         search_lgbm_reg,
    'RandomForestRegressor': search_rf_reg,
}
winner_reg_name   = min(reg_candidates, key=lambda k: -reg_candidates[k].best_score_)
winner_reg_search = reg_candidates[winner_reg_name]
best_reg          = winner_reg_search.best_estimator_

print(f"\n  Resultados:")
for name, s in reg_candidates.items():
    est = s.best_estimator_
    y_pred_log = est.predict(X_test_reg)
    y_pred_min = np.clip(np.expm1(y_pred_log), 0, None)
    rmse_t = np.sqrt(mean_squared_error(y_raw_test, y_pred_min))
    r2_t   = r2_score(y_raw_test, y_pred_min)
    print(f"    {name:25s} → RMSE CV (log): {-s.best_score_:.4f} | RMSE Teste: {rmse_t:.2f} min | R²: {r2_t:.4f}")

print(f"\n  ✓ Vencedor: {winner_reg_name} (RMSE CV log = {-winner_reg_search.best_score_:.4f})")

# ── Métricas do vencedor ────────────────────────────────────────────────────
y_pred_log_test = best_reg.predict(X_test_reg)
y_pred_min_test = np.clip(np.expm1(y_pred_log_test), 0, None)

rmse     = np.sqrt(mean_squared_error(y_raw_test, y_pred_min_test))
mae      = mean_absolute_error(y_raw_test, y_pred_min_test)
r2       = r2_score(y_raw_test, y_pred_min_test)
rmse_log = np.sqrt(mean_squared_error(y_log_test, y_pred_log_test))
r2_log   = r2_score(y_log_test, y_pred_log_test)

# Comparação completa
for name, s in reg_candidates.items():
    est        = s.best_estimator_
    y_pred_l   = est.predict(X_test_reg)
    y_pred_m   = np.clip(np.expm1(y_pred_l), 0, None)
    metrics_report.setdefault('regressors', {})[name] = {
        'rmse_cv_log':       round(-s.best_score_, 4),
        'rmse_test_minutes': round(np.sqrt(mean_squared_error(y_raw_test, y_pred_m)), 2),
        'mae_test_minutes':  round(mean_absolute_error(y_raw_test, y_pred_m), 2),
        'r2_test':           round(r2_score(y_raw_test, y_pred_m), 4),
        'r2_log_test':       round(r2_score(y_log_test, y_pred_l), 4),
        'best_params':       s.best_params_,
    }

metrics_report['regressor'] = {
    'algorithm':         winner_reg_name,
    'rmse_test_minutes': round(rmse, 2),
    'mae_test_minutes':  round(mae, 2),
    'r2_test':           round(r2, 4),
    'rmse_log_test':     round(rmse_log, 4),
    'r2_log_test':       round(r2_log, 4),
    'best_params':       winner_reg_search.best_params_,
}

reg_path = os.path.join(MODELS_DIR, 'regressor.joblib')
joblib.dump(best_reg, reg_path)
print(f"  Salvo em: {reg_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. PERSISTÊNCIA DE MÉTRICAS
# ═══════════════════════════════════════════════════════════════════════════════

metrics_path = os.path.join(MODELS_DIR, 'metrics.json')
with open(metrics_path, 'w', encoding='utf-8') as f:
    json.dump(metrics_report, f, indent=2, default=str)
print(f"\n  Métricas salvas em: {metrics_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Resumo final
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 65}")
print("TREINO CONCLUÍDO")
print(f"{'=' * 65}")
print(f"  Classificador: {winner_clf_name}")
print(f"    classifier.joblib → ROC-AUC teste: {auc_test:.4f}")
print(f"  Regressor: {winner_reg_name}")
print(f"    regressor.joblib  → RMSE teste: {rmse:.2f} min | R²: {r2:.4f}")
print(f"\n  Modelos em: {MODELS_DIR}")
print(f"{'=' * 65}")
