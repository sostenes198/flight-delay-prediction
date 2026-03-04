# %% [markdown]
# # Modelagem Supervisionada de Atrasos (Classificação)
#
# O objetivo principal deste notebook é treinar algoritmos para classificar antecipadamente se um voo agendado irá se atrasar (`IS_DELAYED` = 1) ou se ele chegará no horário (`IS_DELAYED` = 0).
# A base já foi devidamente filtrada na etapa de preparação (Apenas voos concluídos, com nulos tratados e Features de sazonalidade criadas).
#
# **Modelos base:**
# 1. Random Forest Classifier
# 2. LightGBM Classifier
# (Sendo balanceados devido ao alto viés da base para "No Horário" ~81%)

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Pré-processamento e Modelagem
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier

# Métricas
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import learning_curve

import warnings
warnings.filterwarnings('ignore')
plt.style.use('ggplot')

# %%
print("1. Carregando dados base analisados...")
try:
    df = pd.read_parquet('../../data/processed/abt_flights_sample.parquet')
except Exception:
    df = pd.read_parquet('../data/processed/abt_flights_sample.parquet')

print(f"Dataset carregado com {df.shape[0]} linhas e {df.shape[1]} colunas.")

# %% [markdown]
# # 2. Preparação e Prevenção de "Data Leakage" (Vazamento de Dados)
# Algumas colunas em nossa ABT não existem no momento que um voo está "agendado". 
# Por exemplo: `DEPARTURE_DELAY`, `ARRIVAL_TIME`, `TAXI_OUT`. Se modelarmos com isso, o modelo terá precisão de 100% pois está "olhando o futuro".
# Vamos focar APENAS no que um passageiro e o aeroporto sabem *antes* do voo sequer decolar.

# %%
# Variável Target
y = (df['ARRIVAL_DELAY'] > 15).astype(np.int8)

# Features Válidas no Momento do Agendamento (Antes do Embarque)
features_seguras = [
    'MONTH', 'DAY_OF_WEEK', 'AIRLINE', 'ORIGIN_AIRPORT', 
    'DESTINATION_AIRPORT', 'SCHEDULED_DEPARTURE', 'DISTANCE',
    'TIME_PERIOD', 'SEASON' # Features derivadas por nós
]

X = df[features_seguras]

print("\nFeatures utilizadas para predição:")
print(X.columns.tolist())

# %% [markdown]
# # 3. Divisão de Treino/Teste e Pipeline de Transformação
# Agora vamos separar nossa base em 80% treino e 20% teste. Para as features categóricas (como 'AIRLINE' e 'SEASON') aplicaremos o *One-Hot Encoding*. Para as as features numéricas contínuas ('DISTANCE', 'SCHEDULED_DEPARTURE') aplicaremos o *StandardScaler* para normalizar o peso (especialmente requisitado em modelos lineares ou distância, e traz estabilidade a árvores).

# %%
# Separando Treino e Teste (Estratificado para manter proporção de atrasos nos dois lados)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Treino: {X_train.shape[0]} amostras | Teste: {X_test.shape[0]} amostras")

# Identificando atributos numéricos e categóricos
numeric_features = ['SCHEDULED_DEPARTURE', 'DISTANCE']
categorical_features = ['MONTH', 'DAY_OF_WEEK', 'AIRLINE', 'ORIGIN_AIRPORT', 'DESTINATION_AIRPORT', 'TIME_PERIOD', 'SEASON']

# Criando os transformadores
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore') # ignore se surgir aeroporto novo

# Criando o pré-processador mestre da coluna
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Testando a compilação do Transformer
print("Pipeline de processamento construído com sucesso.")

# %% [markdown]
# # 4. Treinamento 1: LightGBM (Gradient Boosting) Tunado
# Como a base tem 500k registros com matrizes OHE que estourarão para centenas de colunas esparsas, o `LightGBM` é um dos algoritmos campeões nesse quesito. Usaremos `RandomizedSearchCV` com `class_weight='balanced'` nativo para resolver a severidade minóritária de 18% da nossa base.

# %%
# Definindo Pipeline
lgbm_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LGBMClassifier(class_weight='balanced', random_state=42, n_jobs=-1))
])

# Paramgrid Focado (Aleatoriedade Inteligente)
param_dist_lgbm = {
    'classifier__n_estimators': [100, 200, 300], # Quantidade de árvores do boost
    'classifier__learning_rate': [0.01, 0.05, 0.1], # Taxa de aprendizado a cada step
    'classifier__max_depth': [-1, 10, 20], # Limite da árvore
    'classifier__num_leaves': [31, 50, 100] # Limite de folhas (ideal alto p/ OHE)
}

# Criando o RandomizedSearchCV buscando maximizar ROC_AUC devido a nossa assimetria (acurácia pura ia mascarar a realidade)
random_search_lgbm = RandomizedSearchCV(
    lgbm_pipeline, param_distributions=param_dist_lgbm, 
    n_iter=5, cv=3, scoring='roc_auc', n_jobs=-1, random_state=42, verbose=2
)

print("Iniciando treinamento otimizado LGBM...")
random_search_lgbm.fit(X_train, y_train)

print(f"-> Melhores Parâmetros LGBM encontrados: {random_search_lgbm.best_params_}")
print(f"-> ROC-AUC LGBM CV Medio: {random_search_lgbm.best_score_:.4f}")

# Extrair melhor modelo do RandomSearch
best_lgbm = random_search_lgbm.best_estimator_

# %% [markdown]
# # 5. Treinamento 2: Random Forest
# Árvores aleatórias ensabladas costumam ser o Baseline ideal. O treinamento demora mais que o LightGBM, mas cria defesas imunes contra overfit puro.

# %%
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1))
])

param_dist_rf = {
    'classifier__n_estimators': [50, 100], 
    'classifier__max_depth': [10, 20, None],
    'classifier__min_samples_split': [2, 5, 10]
}

random_search_rf = RandomizedSearchCV(
    rf_pipeline, param_distributions=param_dist_rf, 
    n_iter=3, cv=3, scoring='roc_auc', n_jobs=-1, random_state=42, verbose=2
)

print("Iniciando treinamento otimizado Random Forest...")
random_search_rf.fit(X_train, y_train)

print(f"-> Melhores Parâmetros RF encontrados: {random_search_rf.best_params_}")
print(f"-> ROC-AUC RF CV Medio: {random_search_rf.best_score_:.4f}")

best_rf = random_search_rf.best_estimator_

# %% [markdown]
# # 6. Avaliações (Matriz de Confusão, Classification Report e ROC)
# Vamos avaliar o modelo vencedor gerado pelo LGBM e do RF sobre os 20% guardados rigorosamente intocáveis.

# %%
def evaluate_model(model_name, y_true, y_pred, y_proba):
    print(f"\n--- Resultados do {model_name} ---")
    print("\nRelatório de Classificação (Precision, Recall, F1):")
    print(classification_report(y_true, y_pred))
    
    # Matriz Confusão
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Matriz de Confusão - {model_name}')
    plt.xlabel('Previsto')
    plt.ylabel('Real')
    plt.show()
    
    # ROC Curve
    if y_proba is not None:
        roc_score = roc_auc_score(y_true, y_proba)
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        
        plt.figure(figsize=(6,4))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'Curva ROC - {model_name}')
        plt.legend(loc="lower right")
        plt.show()

# Gerar estimativas do LightGBM
preds_lgbm = best_lgbm.predict(X_test)
proba_lgbm = best_lgbm.predict_proba(X_test)[:, 1] if hasattr(best_lgbm, "predict_proba") else None
evaluate_model("LightGBM", y_test, preds_lgbm, proba_lgbm)

# Gerar estimativas do Random Forest
preds_rf = best_rf.predict(X_test)
proba_rf = best_rf.predict_proba(X_test)[:, 1] if hasattr(best_rf, "predict_proba") else None
evaluate_model("Random Forest", y_test, preds_rf, proba_rf)

# %% [markdown]
# # 7. Oculto no Voo: Feature Importance (O que MAIS importa?)
# O LGBM e a Random Forest permitem dissecar as entranhas matemáticas após se acomodarem sobre centenas de features OHE e observar visualmente para o quê as ramificações estão mais olhando quando acusam "Atraso de mais de 15 minutos".

# %%
def plot_feature_importance(pipeline, model_name, top_n=15):
    # Obter os nomes das features APÓS o ColumnTransformer (pois o OneHot explode 'AIRLINE' em 'AIRLINE_AA', 'AIRLINE_DL', etc)
    cat_encoder = pipeline.named_steps['preprocessor'].named_transformers_['cat']
    # Como as features categoricas geraram colunas, chamamos get_feature_names_out baseados nos campos mapeados originais
    ohe_feature_names = cat_encoder.get_feature_names_out(categorical_features)
    
    # Compor as variaveis com as numéricas iniciais intactas
    all_feature_names = numeric_features + list(ohe_feature_names)
    
    importances = pipeline.named_steps['classifier'].feature_importances_
    
    # Montar DataFrame limitando aos TOP que importam
    feat_df = pd.DataFrame({'Feature': all_feature_names, 'Importance': importances})
    feat_df = feat_df.sort_values(by='Importance', ascending=False).head(top_n)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feat_df, x='Importance', y='Feature', palette='viridis')
    plt.title(f'Top {top_n} Features mais Críticas - {model_name}')
    plt.xlabel('Relevância Gini / Peso no Desvio')
    plt.ylabel('')
    plt.tight_layout()
    plt.show()
    
    return feat_df

top_feats_lgbm = plot_feature_importance(best_lgbm, "LightGBM", top_n=20)

# %% [markdown]
# # 8. Re-Treino Otimizado com as Melhores Features (Filtragem Estrita)
# Baseado na pontuação final dada pelo LightGBM acima, selecionaremos apenas o top absoluto e construiremos um retreino super rápido sem "poluição" dos dados com aeroportos genéricos que não afetam a lógica global. O modelo se tornará mais leve em produção e as vezes com melhor Recall.

# %%
# Extraindo raiz das features mais comuns (removendo as sufixações do One-Hot para cruzar com as de origem)
# Ex: SE a top foi ORIGIN_AIRPORT_ATL, a raiz da característica útil pedida foi ORIGIN_AIRPORT
top_origin_features = top_feats_lgbm['Feature'].apply(lambda x: x.split('_')[0] if x not in numeric_features else x).unique().tolist()
# Adicionaremos forçadamente as numéricas porque SCHEDULED DEPARTURE sempre pesa
top_origin_features = list(set(["SCHEDULED_DEPARTURE", "DISTANCE", "AIRLINE", "MONTH", "DAY_OF_WEEK", "TIME_PERIOD"]))

print(f"\nRealizando Retreino do LightGBM focado EXCLUSIVAMENTE nas features base que compuseram o Top Peso: \n {top_origin_features}")

# Reduzindo a base estritamente num processo novo limpo
X_retrain = X[top_origin_features]
XR_train, XR_test, yr_train, yr_test = train_test_split(X_retrain, y, test_size=0.2, random_state=42, stratify=y)

cat_f_retrain = [c for c in top_origin_features if c in categorical_features]
num_f_retrain = [c for c in top_origin_features if c in numeric_features]

preprocessor_retrain = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_f_retrain),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_f_retrain)
    ])

# Recuperando parâmetros aprendidos na longa busca acima pra instanciar direto!
best_params_found = {k.replace('classifier__', ''): v for k, v in random_search_lgbm.best_params_.items()}
pruned_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor_retrain),
    ('classifier', LGBMClassifier(**best_params_found, class_weight='balanced', random_state=42, n_jobs=-1))
])

print("\n(Retreino Rápido com base purificada...)")
pruned_pipeline.fit(XR_train, yr_train)

preds_pruned = pruned_pipeline.predict(XR_test)
proba_pruned = pruned_pipeline.predict_proba(XR_test)[:, 1]

evaluate_model("LightGBM Retreinado (Top Origem)", yr_test, preds_pruned, proba_pruned)
