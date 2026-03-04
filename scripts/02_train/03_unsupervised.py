# %% [markdown]
# # Modelagem Não Supervisionada de Rotas (Clusterização & PCA)
#
# Na modelagem supervisionada previmos "Quanto" ou "Se" iria atrasar baseados em atributos.
# A **Modelagem Não Supervisionada** não tem a resposta no momento do treino. O objetivo aqui é jogar as estatísticas de voo numa mesa geométrica, sem dizer o que são, e pedir para o algoritmo nos apontar similaridades intrínsecas: 
# *Ex: "Estes aeroportos formaram um grupo com comportamento quase idêntico"*.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import warnings
warnings.filterwarnings('ignore')
plt.style.use('ggplot')

# %%
print("Carregando base...")
try:
    df = pd.read_parquet('../../data/processed/abt_flights_sample.parquet')
except Exception:
    df = pd.read_parquet('../data/processed/abt_flights_sample.parquet')

# %% [markdown]
# # 2. Feature Engineering para Clusterização
# O KMeans não sabe lidar com registros de "um voo isolado" se quisermos abstrair conhecimento da "Malha Aérea".
# Para resolvermos a pergunta **"Podemos agrupar as Rotas em Perfis de Risco/Eficiência?"** vamos agrupar (Groupby) nossos 500k voos no nível da `ROUTE` (ex: `ATL-JFK`).

# %%
# Vamos criar métricas agregadas por Rota Aérea
print("Agregando métricas no nível de 'ROTA' (Origem-Destino)...")

# Precisamos recriar IS_DELAYED numericamente caso tenha vindo boolean
df['IS_DELAYED_INT'] = (df['ARRIVAL_DELAY'] > 15).astype(int)

routes_df = df.groupby('ROUTE').agg(
    total_flights=('FLIGHT_NUMBER', 'count'),
    delay_rate=('IS_DELAYED_INT', 'mean'),        # % de Atrasos
    avg_arrival_delay=('ARRIVAL_DELAY', 'mean'),  # Tempo médio do atraso na chegada
    avg_distance=('DISTANCE', 'mean')
).reset_index()

# Filtrar rotas com muito poucos voos para não formar clusters baseados em outliers ou ruído puro (rotas que ocorreram 5x no ano e coincidentemente atrasaram 100%).
LIMITE_VOOS = 50
valid_routes = routes_df[routes_df['total_flights'] > LIMITE_VOOS].copy()

print(f"Total de Rotas Analisadas: {valid_routes.shape[0]}")

# Variaveis numericas que compoem as "coordenadas" de uma Rota
numeric_cols = ['total_flights', 'delay_rate', 'avg_arrival_delay', 'avg_distance']
X_clusters = valid_routes[numeric_cols]

# %% [markdown]
# # 3. Padronização e PCA (Redução de Dimensionalidade)
# O K-Means mede a "distância" geométrica entre os pontos. Se o volume de tráfego for `30,000` e o tempo de taxa for `0.20%`, o algoritmo será completamente enviesado pelo tráfego. O `StandardScaler` resolve isso.
# Após isso, usaremos o `PCA` pra que consigamos plotar todas essas dimensões de "volume, taxa, distância..." numa folha 2D visualizável.

# %%
# Equalizando os eixos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_clusters)

# Reduzindo para 2 dimensões visuais com PCA
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

print(f"Variância explicada pelos 2 Componentes do PCA: {pca.explained_variance_ratio_.sum() * 100:.2f}%")
print("Isto significa que mais da metade de todo o comportamento das rotas foi condensado em apenas 2 eixos sintéticos.")

# %% [markdown]
# # 4. Encontrando o Número Ótimo de Clusters (Elbow Method)
# O K-means exige que digamos quantos "K" grupos usar. Vamos testar de 2 a 10 grupos e olhar o cotovelo da Inércia (Elbow) e o Silhouette Score.

# %%
inertias = []
silhouetes = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
    kmeans.fit(X_scaled)  # Treinamos SEMPRE nos features completos escalados, nunca na visualização simplificada do PCA
    inertias.append(kmeans.inertia_)
    silhouetes.append(silhouette_score(X_scaled, kmeans.labels_))

# Plot Elbow x Silhouette
fig, ax1 = plt.subplots(figsize=(10, 5))

color = 'tab:red'
ax1.set_xlabel('Número de Clusters (K)')
ax1.set_ylabel('Inércia', color=color)
ax1.plot(K_range, inertias, marker='o', color=color)
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()  
color = 'tab:blue'
ax2.set_ylabel('Silhouette Score', color=color)  
ax2.plot(K_range, silhouetes, marker='s', color=color)
ax2.tick_params(axis='y', labelcolor=color)

plt.title('Método Elbow vs Silhouette Score para Escolha do K')
fig.tight_layout()  
plt.show()

# O cotovelo costuma se estabilizar próximo a 3, 4 ou 5. 

# %% [markdown]
# # 5. Clusterização Final e Interpretação

# %%
# Escolheremos 4 clusters, pois costuma fatiar bem o mercado aéreo 
# (Ex: Rotas Locais Eficientes, Longo Curso, Rotas Problematicas, e Hubs Gigantes).
OTIMO_K = 4

kmeans_final = KMeans(n_clusters=OTIMO_K, random_state=42, n_init='auto')
valid_routes['Cluster'] = kmeans_final.fit_predict(X_scaled)

# Plotando os Clusters Descobertos sobre o Eixo Geométrico 2D do PCA
plt.figure(figsize=(10, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=valid_routes['Cluster'], palette='Set1', s=60, alpha=0.7)
plt.title('Clusters de Rotas Formados (Visualização de Componentes Principais)')
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.legend(title='Cluster')
plt.show()

# O que cada agrupamento de voos geometricamente significa?
# Vamos agrupar os clusters de volta pros indicadores de negócio:
cluster_profile = valid_routes.groupby('Cluster')[numeric_cols].mean().round(2)
cluster_profile['Qtd_Rotas_Neste_Perfil'] = valid_routes.groupby('Cluster').size()
print("\n=== PERFIL DE NEGOCIO ENCONTRADO EM CADA CLUSTER ===")
print(cluster_profile)

# Observações Visuais que tendem a acontecer:
# Cluster de Alta Frequência (As pontes aéreas massivas, volumes estrondosos, taxa de atraso moderada).
# Cluster de Curto Alcance Consistente (Distâncias bem pequenas, baixo volume por rota isolada).
# Cluster "Atrasados Sistêmicos" (A média Delay Rate explode).
