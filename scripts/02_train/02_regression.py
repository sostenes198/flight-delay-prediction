# %% [markdown]
# # Modelagem Supervisionada de Atrasos (Regressão)
#
# Diferente do notebook de Classificação onde queríamos descobrir "SE" o voo iria atrasar, aqui nosso objetivo muda para **"QUANTO TEMPO"** esse voo vai atrasar.
# É um problema de Regressão, e a variável target contínua passa a ser a `ARRIVAL_DELAY`.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import warnings
warnings.filterwarnings('ignore')
plt.style.use('ggplot')

# %%
print("Carregando base de voos...")
try:
    df = pd.read_parquet('../../data/processed/abt_flights_sample.parquet')
except Exception:
    df = pd.read_parquet('../data/processed/abt_flights_sample.parquet')

# Para uma regressão de tempos de atraso, só importa analisarmos os voos que **efetivamente atrasaram**.
# Tentar prever -5 minutos (voo adiantado) ou 0 distorce as métricas. Vamos filtrar para prever a severidade de quem atrasa.
df_delayed = df[df['ARRIVAL_DELAY'] > 15]

print(f"Dataset focado apenas em voos atrasados: {df_delayed.shape[0]} amostras.")

# %% [markdown]
# # 2. Feature Selection e Alvo Contínuo
# A lógica de Data Leakage (Vazamento de dados) atua aqui com força também.

# %%
y = df_delayed['ARRIVAL_DELAY']

features_seguras = [
    'MONTH', 'DAY_OF_WEEK', 'AIRLINE', 'ORIGIN_AIRPORT', 
    'DESTINATION_AIRPORT', 'SCHEDULED_DEPARTURE', 'DISTANCE',
    'TIME_PERIOD', 'SEASON'
]
X = df_delayed[features_seguras]

# %%
# Divisão Treino e Teste (Regressão normal)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

numeric_features = ['SCHEDULED_DEPARTURE', 'DISTANCE']
categorical_features = ['MONTH', 'DAY_OF_WEEK', 'AIRLINE', 'ORIGIN_AIRPORT', 'DESTINATION_AIRPORT', 'TIME_PERIOD', 'SEASON']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# %% [markdown]
# # 3. Treinando o LGBM Regressor (Random Search)

# %%
lgbm_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LGBMRegressor(random_state=42, n_jobs=-1))
])

param_dist_lgbm = {
    'regressor__n_estimators': [100, 300],
    'regressor__learning_rate': [0.01, 0.05, 0.1],
    'regressor__max_depth': [-1, 10, 20],
    'regressor__num_leaves': [31, 50]
}

random_search_lgbm = RandomizedSearchCV(
    lgbm_pipeline, param_distributions=param_dist_lgbm, 
    n_iter=5, cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1, random_state=42, verbose=2
)

print("\nIniciando treinamento otimizado LGBM Regressor...")
random_search_lgbm.fit(X_train, y_train)

best_lgbm = random_search_lgbm.best_estimator_

# %% [markdown]
# # 4. Treinando Random Forest Regressor

# %%
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42, n_jobs=-1))
])

param_dist_rf = {
    'regressor__n_estimators': [50, 100], 
    'regressor__max_depth': [10, 20, None]
}

random_search_rf = RandomizedSearchCV(
    rf_pipeline, param_distributions=param_dist_rf, 
    n_iter=3, cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1, random_state=42, verbose=2
)

print("\nIniciando treinamento otimizado RandomForest Regressor...")
random_search_rf.fit(X_train, y_train)

best_rf = random_search_rf.best_estimator_

# %% [markdown]
# # 5. Avaliação dos Regressores

# %%
def evaluate_regression(model_name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n--- {model_name} ---")
    print(f"RMSE (Raiz do Erro Quadrático Médio): {rmse:.2f} minutos")
    print(f"MAE (Erro Médio Absoluto): {mae:.2f} minutos")
    print(f"R²: {r2:.4f}")
    
    # Plot Valor Real vs Predito
    plt.figure(figsize=(8,5))
    plt.scatter(y_true, y_pred, alpha=0.3)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    plt.xlabel('Atraso Real (Minutos)')
    plt.ylabel('Atraso Previsto (Minutos)')
    plt.title(f'Real vs Previsto - {model_name}')
    plt.show()

preds_lgbm = best_lgbm.predict(X_test)
evaluate_regression("LightGBM Regressor", y_test, preds_lgbm)

preds_rf = best_rf.predict(X_test)
evaluate_regression("Random Forest Regressor", y_test, preds_rf)
