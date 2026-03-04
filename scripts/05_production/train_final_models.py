"""
Treino Final dos Modelos — Etapa 4
Gera: models/classifier.joblib e models/regressor.joblib
Executar: python scripts/05_production/train_final_models.py
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import roc_auc_score, mean_squared_error, mean_absolute_error, r2_score
from lightgbm import LGBMClassifier, LGBMRegressor

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA_PATH = os.path.join(ROOT, 'data', 'processed', 'abt_flights_sample.parquet')
MODELS_DIR = os.path.join(ROOT, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Features ───────────────────────────────────────────────────────────────
FEATURES = ['MONTH', 'DAY_OF_WEEK', 'AIRLINE', 'ORIGIN_AIRPORT',
            'DESTINATION_AIRPORT', 'SCHEDULED_DEPARTURE', 'DISTANCE',
            'TIME_PERIOD', 'SEASON']
NUMERIC  = ['SCHEDULED_DEPARTURE', 'DISTANCE']
CATEG    = ['MONTH', 'DAY_OF_WEEK', 'AIRLINE', 'ORIGIN_AIRPORT',
            'DESTINATION_AIRPORT', 'TIME_PERIOD', 'SEASON']

# ── Preprocessador compartilhado ───────────────────────────────────────────
preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), NUMERIC),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEG),
])

# ── Carregamento de dados ──────────────────────────────────────────────────
print("Carregando dados...")
df = pd.read_parquet(DATA_PATH)
for col in CATEG:
    df[col] = df[col].astype(str)

# ═══════════════════════════════════════════════════════════════════════════
# 1. CLASSIFICAÇÃO
# ═══════════════════════════════════════════════════════════════════════════
print("\n[1/2] Treinando classificador (atraso > 15 min)...")

y_clf = (df['ARRIVAL_DELAY'] > 15).astype(int)
X_clf = df[FEATURES].copy()

param_dist_clf = {
    'clf__n_estimators': [100, 200, 300],
    'clf__max_depth': [4, 6, 8, -1],
    'clf__learning_rate': [0.05, 0.1, 0.2],
    'clf__num_leaves': [31, 63, 127],
}

pipeline_clf = Pipeline([
    ('pre', preprocessor),
    ('clf', LGBMClassifier(class_weight='balanced', random_state=42, n_jobs=-1, verbose=-1)),
])

search_clf = RandomizedSearchCV(
    pipeline_clf, param_dist_clf,
    n_iter=5, cv=3, scoring='roc_auc',
    random_state=42, n_jobs=-1, verbose=1
)
search_clf.fit(X_clf, y_clf)

best_clf = search_clf.best_estimator_
y_prob = best_clf.predict_proba(X_clf)[:, 1]
auc = roc_auc_score(y_clf, y_prob)
print(f"  Melhores params: {search_clf.best_params_}")
print(f"  ROC-AUC (treino): {auc:.4f}")

clf_path = os.path.join(MODELS_DIR, 'classifier.joblib')
joblib.dump(best_clf, clf_path)
print(f"  Salvo em: {clf_path}")

# ═══════════════════════════════════════════════════════════════════════════
# 2. REGRESSÃO
# ═══════════════════════════════════════════════════════════════════════════
print("\n[2/2] Treinando regressor (minutos de atraso, só voos atrasados)...")

df_delayed = df[df['ARRIVAL_DELAY'] > 15].copy()
y_reg = df_delayed['ARRIVAL_DELAY'].values
X_reg = df_delayed[FEATURES].copy()

# Recria preprocessor para evitar fit contaminado do classificador
preprocessor_reg = ColumnTransformer(transformers=[
    ('num', StandardScaler(), NUMERIC),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEG),
])

param_dist_reg = {
    'reg__n_estimators': [100, 200, 300],
    'reg__max_depth': [4, 6, 8, -1],
    'reg__learning_rate': [0.05, 0.1, 0.2],
    'reg__num_leaves': [31, 63, 127],
}

pipeline_reg = Pipeline([
    ('pre', preprocessor_reg),
    ('reg', LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1)),
])

search_reg = RandomizedSearchCV(
    pipeline_reg, param_dist_reg,
    n_iter=5, cv=3, scoring='neg_root_mean_squared_error',
    random_state=42, n_jobs=-1, verbose=1
)
search_reg.fit(X_reg, y_reg)

best_reg = search_reg.best_estimator_
y_pred = best_reg.predict(X_reg)
rmse = np.sqrt(mean_squared_error(y_reg, y_pred))
mae  = mean_absolute_error(y_reg, y_pred)
r2   = r2_score(y_reg, y_pred)
print(f"  Melhores params: {search_reg.best_params_}")
print(f"  RMSE (treino): {rmse:.2f} min")
print(f"  MAE  (treino): {mae:.2f} min")
print(f"  R²   (treino): {r2:.4f}")

reg_path = os.path.join(MODELS_DIR, 'regressor.joblib')
joblib.dump(best_reg, reg_path)
print(f"  Salvo em: {reg_path}")

print("\nTreino concluído! Modelos disponíveis em models/")
