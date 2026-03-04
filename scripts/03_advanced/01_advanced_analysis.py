# %% [markdown]
# # Análises Avançadas — Voos nos EUA (2015)
#
# Este notebook aprofunda a exploração dos dados com:
# - Ranking de aeroportos críticos
# - Padrões temporais de atraso
# - Correlação de features com atraso
# - Mapas geográficos interativos
# - Agrupamento (clustering) de aeroportos por perfil
# - Detecção de anomalias via Z-Score

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

import warnings
warnings.filterwarnings('ignore')
plt.style.use('ggplot')

# %%
print("Carregando dados...")
try:
    df = pd.read_parquet('../../data/processed/abt_flights_sample.parquet')
    airports = pd.read_csv('../../sources/airports.csv')
    airlines = pd.read_csv('../../sources/airlines.csv')
except Exception:
    df = pd.read_parquet('../data/processed/abt_flights_sample.parquet')
    airports = pd.read_csv('../sources/airports.csv')
    airlines = pd.read_csv('../sources/airlines.csv')

df['IS_DELAYED_INT'] = (df['ARRIVAL_DELAY'] > 15).astype(int)
print(f"Shape: {df.shape}")
print(f"Colunas: {list(df.columns)}")

# %% [markdown]
# ---
# # Seção 1 — Aeroportos Críticos
#
# Quais aeroportos de origem concentram a maior taxa de atraso e o maior atraso médio?

# %%
airport_stats = df.groupby('ORIGIN_AIRPORT').agg(
    total_flights=('FLIGHT_NUMBER', 'count'),
    delay_rate=('IS_DELAYED_INT', 'mean'),
    avg_delay=('ARRIVAL_DELAY', 'mean')
).reset_index()

# Mínimo de voos para evitar ruído estatístico
airport_stats = airport_stats[airport_stats['total_flights'] >= 100]

# Join com nome completo e estado
airport_stats = airport_stats.merge(
    airports[['IATA_CODE', 'AIRPORT', 'STATE', 'CITY']],
    left_on='ORIGIN_AIRPORT', right_on='IATA_CODE', how='left'
)
airport_stats['label'] = airport_stats['ORIGIN_AIRPORT'] + ' — ' + airport_stats['CITY'].fillna('')

# %%
# Top 15 por taxa de atraso
top15_rate = airport_stats.nlargest(15, 'delay_rate').sort_values('delay_rate')

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(top15_rate['label'], top15_rate['delay_rate'] * 100, color='steelblue')
ax.set_xlabel('Taxa de Atraso (%)')
ax.set_title('Top 15 Aeroportos — Maior Taxa de Atraso (>15 min)')
ax.bar_label(bars, fmt='%.1f%%', padding=3)
plt.tight_layout()
plt.show()

# %%
# Top 15 por atraso médio
top15_avg = airport_stats.nlargest(15, 'avg_delay').sort_values('avg_delay')

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(top15_avg['label'], top15_avg['avg_delay'], color='tomato')
ax.set_xlabel('Atraso Médio (minutos)')
ax.set_title('Top 15 Aeroportos — Maior Atraso Médio na Chegada')
ax.bar_label(bars, fmt='%.1f min', padding=3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# # Seção 2 — Padrões Temporais
#
# Como a taxa de atraso varia ao longo da semana, do mês e do período do dia?

# %%
# Taxa de atraso por dia da semana
day_map = {1: 'Seg', 2: 'Ter', 3: 'Qua', 4: 'Qui', 5: 'Sex', 6: 'Sáb', 7: 'Dom'}
delay_by_dow = df.groupby('DAY_OF_WEEK')['IS_DELAYED_INT'].mean().reset_index()
delay_by_dow['Dia'] = delay_by_dow['DAY_OF_WEEK'].map(day_map)

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(delay_by_dow['Dia'], delay_by_dow['IS_DELAYED_INT'] * 100, color='#4C72B0')
ax.set_ylabel('Taxa de Atraso (%)')
ax.set_title('Taxa de Atraso por Dia da Semana')
plt.tight_layout()
plt.show()

# %%
# Taxa de atraso por mês
month_map = {1:'Jan',2:'Fev',3:'Mar',4:'Abr',5:'Mai',6:'Jun',
             7:'Jul',8:'Ago',9:'Set',10:'Out',11:'Nov',12:'Dez'}
delay_by_month = df.groupby('MONTH')['IS_DELAYED_INT'].mean().reset_index()
delay_by_month['Mês'] = delay_by_month['MONTH'].map(month_map)

fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(delay_by_month['Mês'], delay_by_month['IS_DELAYED_INT'] * 100, color='#DD8452')
ax.set_ylabel('Taxa de Atraso (%)')
ax.set_title('Taxa de Atraso por Mês')
plt.tight_layout()
plt.show()

# %%
# Taxa de atraso por período do dia (TIME_PERIOD)
if 'TIME_PERIOD' in df.columns:
    delay_by_period = df.groupby('TIME_PERIOD')['IS_DELAYED_INT'].mean().sort_values(ascending=False).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(delay_by_period['TIME_PERIOD'], delay_by_period['IS_DELAYED_INT'] * 100, color='#55A868')
    ax.set_ylabel('Taxa de Atraso (%)')
    ax.set_title('Taxa de Atraso por Período do Dia')
    plt.tight_layout()
    plt.show()

# %%
# Heatmap: DAY_OF_WEEK × MONTH
pivot = df.groupby(['DAY_OF_WEEK', 'MONTH'])['IS_DELAYED_INT'].mean().unstack()
pivot.index = [day_map.get(d, d) for d in pivot.index]
pivot.columns = [month_map.get(m, m) for m in pivot.columns]

fig, ax = plt.subplots(figsize=(12, 5))
sns.heatmap(pivot * 100, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax,
            cbar_kws={'label': 'Taxa de Atraso (%)'})
ax.set_title('Heatmap — Taxa de Atraso (%) por Dia da Semana × Mês')
ax.set_xlabel('Mês')
ax.set_ylabel('Dia da Semana')
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# # Seção 3 — Características que Aumentam o Atraso
#
# Correlação de features numéricas com ARRIVAL_DELAY e análise por companhia aérea e distância.

# %%
# Correlação com ARRIVAL_DELAY
numeric_cols = df.select_dtypes(include='number').columns.tolist()
corr = df[numeric_cols].corr()['ARRIVAL_DELAY'].drop('ARRIVAL_DELAY').sort_values()

fig, ax = plt.subplots(figsize=(8, 8))
colors = ['tomato' if v > 0 else 'steelblue' for v in corr.values]
ax.barh(corr.index, corr.values, color=colors)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_title('Correlação das Features com ARRIVAL_DELAY')
ax.set_xlabel('Coeficiente de Correlação de Pearson')
plt.tight_layout()
plt.show()

# %%
# Delay rate por companhia aérea
airline_stats = df.groupby('AIRLINE').agg(
    total_flights=('FLIGHT_NUMBER', 'count'),
    delay_rate=('IS_DELAYED_INT', 'mean'),
    avg_delay=('ARRIVAL_DELAY', 'mean')
).reset_index()

airline_stats = airline_stats.merge(
    airlines.rename(columns={'AIRLINE': 'AIRLINE_NAME'}),
    left_on='AIRLINE', right_on='IATA_CODE', how='left'
)
airline_stats['nome'] = airline_stats['AIRLINE_NAME'].fillna(airline_stats['AIRLINE'])
airline_stats = airline_stats.sort_values('delay_rate', ascending=True)

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(airline_stats['nome'], airline_stats['delay_rate'] * 100, color='#4C72B0')
ax.set_xlabel('Taxa de Atraso (%)')
ax.set_title('Taxa de Atraso por Companhia Aérea')
ax.bar_label(bars, fmt='%.1f%%', padding=3)
plt.tight_layout()
plt.show()

# %%
# Análise por faixa de distância
bins = [0, 500, 1500, df['DISTANCE'].max() + 1]
labels = ['Curto (<500mi)', 'Médio (500-1500mi)', 'Longo (>1500mi)']
df['DIST_CLASS'] = pd.cut(df['DISTANCE'], bins=bins, labels=labels)

dist_stats = df.groupby('DIST_CLASS', observed=True).agg(
    total=('FLIGHT_NUMBER', 'count'),
    delay_rate=('IS_DELAYED_INT', 'mean'),
    avg_delay=('ARRIVAL_DELAY', 'mean')
).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(dist_stats['DIST_CLASS'], dist_stats['delay_rate'] * 100, color='#8172B2')
axes[0].set_title('Taxa de Atraso por Distância')
axes[0].set_ylabel('%')
axes[1].bar(dist_stats['DIST_CLASS'], dist_stats['avg_delay'], color='#C44E52')
axes[1].set_title('Atraso Médio por Distância (min)')
axes[1].set_ylabel('Minutos')
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# # Seção 4 — Mapas Geográficos (Plotly)
#
# ## Mapa 1: Bubble Map — Volume e Taxa de Atraso por Aeroporto

# %%
map_data = airport_stats.merge(
    airports[['IATA_CODE', 'LATITUDE', 'LONGITUDE']],
    on='IATA_CODE', how='left'
).dropna(subset=['LATITUDE', 'LONGITUDE'])

fig_map1 = px.scatter_geo(
    map_data,
    lat='LATITUDE', lon='LONGITUDE',
    size='total_flights',
    color='delay_rate',
    color_continuous_scale='RdYlGn_r',
    hover_name='ORIGIN_AIRPORT',
    hover_data={'CITY': True, 'STATE': True,
                'total_flights': ':,', 'delay_rate': ':.1%', 'avg_delay': ':.1f'},
    scope='usa',
    title='Aeroportos: Volume de Voos e Taxa de Atraso',
    labels={'delay_rate': 'Taxa de Atraso', 'total_flights': 'Total de Voos'}
)
fig_map1.update_layout(coloraxis_colorbar_tickformat='.0%')
fig_map1.show()

# %% [markdown]
# ## Mapa 2: Linhas de Rotas — Top 50 Mais Atrasadas

# %%
route_stats = df.groupby('ROUTE').agg(
    total=('FLIGHT_NUMBER', 'count'),
    avg_delay=('ARRIVAL_DELAY', 'mean')
).reset_index()
route_stats = route_stats[route_stats['total'] >= 50]

# Separar origem e destino
route_stats[['ORIGIN', 'DEST']] = route_stats['ROUTE'].str.split('-', expand=True)

# Join com coordenadas
route_stats = route_stats.merge(
    airports[['IATA_CODE', 'LATITUDE', 'LONGITUDE']].rename(columns={'IATA_CODE': 'ORIGIN', 'LATITUDE': 'LAT_O', 'LONGITUDE': 'LON_O'}),
    on='ORIGIN', how='left'
)
route_stats = route_stats.merge(
    airports[['IATA_CODE', 'LATITUDE', 'LONGITUDE']].rename(columns={'IATA_CODE': 'DEST', 'LATITUDE': 'LAT_D', 'LONGITUDE': 'LON_D'}),
    on='DEST', how='left'
)
route_stats = route_stats.dropna(subset=['LAT_O', 'LON_O', 'LAT_D', 'LON_D'])

top50_routes = route_stats.nlargest(50, 'avg_delay')

# %%
fig_map2 = go.Figure()

for _, row in top50_routes.iterrows():
    fig_map2.add_trace(go.Scattergeo(
        lon=[row['LON_O'], row['LON_D']],
        lat=[row['LAT_O'], row['LAT_D']],
        mode='lines',
        line=dict(width=1.5, color='red'),
        opacity=0.5,
        name=row['ROUTE'],
        hovertemplate=f"Rota: {row['ROUTE']}<br>Atraso Médio: {row['avg_delay']:.1f} min<extra></extra>",
        showlegend=False
    ))

fig_map2.update_layout(
    title='Top 50 Rotas com Maior Atraso Médio',
    geo=dict(scope='usa', showland=True, landcolor='lightgray',
             showocean=True, oceancolor='lightblue',
             showlakes=True, lakecolor='lightblue')
)
fig_map2.show()

# %% [markdown]
# ---
# # Seção 5 — Agrupamento de Aeroportos por Perfil (KMeans)
#
# Agregamos métricas por aeroporto e aplicamos KMeans (K=4) para identificar perfis operacionais.

# %%
airport_cluster_data = df.groupby('ORIGIN_AIRPORT').agg(
    total_flights=('FLIGHT_NUMBER', 'count'),
    delay_rate=('IS_DELAYED_INT', 'mean'),
    avg_delay=('ARRIVAL_DELAY', 'mean'),
    avg_distance=('DISTANCE', 'mean')
).reset_index()

airport_cluster_data = airport_cluster_data[airport_cluster_data['total_flights'] >= 100]

features = ['total_flights', 'delay_rate', 'avg_delay', 'avg_distance']
X = airport_cluster_data[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=4, random_state=42, n_init='auto')
airport_cluster_data['Cluster'] = kmeans.fit_predict(X_scaled)

# Join com coordenadas
airport_cluster_data = airport_cluster_data.merge(
    airports[['IATA_CODE', 'LATITUDE', 'LONGITUDE', 'CITY', 'STATE']],
    left_on='ORIGIN_AIRPORT', right_on='IATA_CODE', how='left'
).dropna(subset=['LATITUDE', 'LONGITUDE'])

# %%
fig_cluster_map = px.scatter_geo(
    airport_cluster_data,
    lat='LATITUDE', lon='LONGITUDE',
    color='Cluster',
    size='total_flights',
    hover_name='ORIGIN_AIRPORT',
    hover_data={'CITY': True, 'STATE': True, 'delay_rate': ':.1%',
                'avg_delay': ':.1f', 'Cluster': True},
    scope='usa',
    title='Clusters de Aeroportos por Perfil Operacional',
    color_continuous_scale=None,
    category_orders={'Cluster': [0, 1, 2, 3]}
)
fig_cluster_map.show()

# %%
# Perfil médio por cluster
cluster_profile = airport_cluster_data.groupby('Cluster')[features].mean().round(3)
cluster_profile['Qtd_Aeroportos'] = airport_cluster_data.groupby('Cluster').size()
print("\n=== PERFIL POR CLUSTER DE AEROPORTOS ===")
print(cluster_profile.to_string())

# %% [markdown]
# ---
# # Seção 6 — Detecção de Anomalias (Z-Score)
#
# Voos com |z| > 3 em ARRIVAL_DELAY são classificados como anomalias.

# %%
df['Z_DELAY'] = stats.zscore(df['ARRIVAL_DELAY'].fillna(df['ARRIVAL_DELAY'].median()))
df['IS_ANOMALY'] = df['Z_DELAY'].abs() > 3

n_anomalies = df['IS_ANOMALY'].sum()
pct_anomalies = n_anomalies / len(df) * 100
print(f"Anomalias detectadas: {n_anomalies:,} ({pct_anomalies:.2f}% dos voos)")

# %%
# Distribuição: normal vs anomalias
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Histograma — voos normais
normal = df[~df['IS_ANOMALY']]['ARRIVAL_DELAY']
axes[0].hist(normal.clip(-60, 120), bins=80, color='steelblue', alpha=0.8)
axes[0].set_title('Distribuição de Atraso — Voos Normais')
axes[0].set_xlabel('Atraso (min)')

# Histograma — anomalias
anomalias = df[df['IS_ANOMALY']]['ARRIVAL_DELAY']
axes[1].hist(anomalias, bins=60, color='tomato', alpha=0.8)
axes[1].set_title('Distribuição de Atraso — Voos Anômalos')
axes[1].set_xlabel('Atraso (min)')

plt.suptitle('Detecção de Anomalias via Z-Score (|z| > 3)', fontsize=13)
plt.tight_layout()
plt.show()

# %%
# Quais aeroportos concentram mais anomalias?
anomaly_airports = (
    df[df['IS_ANOMALY']]
    .groupby('ORIGIN_AIRPORT').size()
    .reset_index(name='anomaly_count')
    .merge(
        df.groupby('ORIGIN_AIRPORT').size().reset_index(name='total'),
        on='ORIGIN_AIRPORT'
    )
)
anomaly_airports['anomaly_rate'] = anomaly_airports['anomaly_count'] / anomaly_airports['total']
top_anomaly = anomaly_airports.nlargest(15, 'anomaly_count').sort_values('anomaly_count')

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(top_anomaly['ORIGIN_AIRPORT'], top_anomaly['anomaly_count'], color='tomato')
ax.set_title('Top 15 Aeroportos com Mais Voos Anômalos')
ax.set_xlabel('Quantidade de Anomalias')
ax.bar_label(bars, padding=3)
plt.tight_layout()
plt.show()

# %%
# Quais companhias concentram mais anomalias?
anomaly_airlines = (
    df[df['IS_ANOMALY']]
    .groupby('AIRLINE').size()
    .reset_index(name='anomaly_count')
    .merge(airlines.rename(columns={'AIRLINE': 'AIRLINE_NAME'}),
           left_on='AIRLINE', right_on='IATA_CODE', how='left')
)
anomaly_airlines['nome'] = anomaly_airlines['AIRLINE_NAME'].fillna(anomaly_airlines['AIRLINE'])
anomaly_airlines = anomaly_airlines.sort_values('anomaly_count', ascending=True)

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(anomaly_airlines['nome'], anomaly_airlines['anomaly_count'], color='#C44E52')
ax.set_title('Voos Anômalos por Companhia Aérea')
ax.set_xlabel('Quantidade de Anomalias')
ax.bar_label(bars, padding=3)
plt.tight_layout()
plt.show()

# %%
# Exemplos de voos anômalos
cols_show = ['AIRLINE', 'ORIGIN_AIRPORT', 'DESTINATION_AIRPORT', 'ARRIVAL_DELAY', 'Z_DELAY']
cols_show = [c for c in cols_show if c in df.columns]
print("\n=== EXEMPLOS DE VOOS ANÔMALOS (Top 10 maior atraso) ===")
print(df[df['IS_ANOMALY']].nlargest(10, 'ARRIVAL_DELAY')[cols_show].to_string(index=False))
