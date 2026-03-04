# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Configurando o estilo visual dos gráficos
plt.style.use('ggplot')
sns.set_palette('muted')

import warnings
warnings.filterwarnings('ignore')

# %% [markdown]
# # 1. Carregamento dos Dados
# Devido ao tamanho do arquivo `flights.csv` (mais de 5.8 milhões de linhas), vamos ler otimizando os tipos de dados para reduzir o consumo de memória RAM.

# %%
# Especificando os tipos de colunas para otimização de memória do dataset flights
flights_dtypes = {
    'YEAR': np.int16,
    'MONTH': np.int8,
    'DAY': np.int8,
    'DAY_OF_WEEK': np.int8,
    'AIRLINE': 'category',
    'FLIGHT_NUMBER': np.int16,
    'TAIL_NUMBER': 'category',
    'ORIGIN_AIRPORT': 'category',
    'DESTINATION_AIRPORT': 'category',
    'SCHEDULED_DEPARTURE': np.int16,
    'DEPARTURE_TIME': np.float32, 
    'DEPARTURE_DELAY': np.float32,
    'TAXI_OUT': np.float32,
    'WHEELS_OFF': np.float32,
    'SCHEDULED_TIME': np.float32,
    'ELAPSED_TIME': np.float32,
    'AIR_TIME': np.float32,
    'DISTANCE': np.int16,
    'WHEELS_ON': np.float32,
    'TAXI_IN': np.float32,
    'SCHEDULED_ARRIVAL': np.int16,
    'ARRIVAL_TIME': np.float32,
    'ARRIVAL_DELAY': np.float32,
    'DIVERTED': np.int8,
    'CANCELLED': np.int8,
    'CANCELLATION_REASON': 'category',
    'AIR_SYSTEM_DELAY': np.float32,
    'SECURITY_DELAY': np.float32,
    'AIRLINE_DELAY': np.float32,
    'LATE_AIRCRAFT_DELAY': np.float32,
    'WEATHER_DELAY': np.float32
}

# Lendo os datasets
print("Carregando Flights...")
# Para a exploração inicial, caso o conjunto todo ainda fique pesado no Jupyter, usaremos 1 milhão de linhas ou todo se a máquina aguentar.
# Vamos tentar ler tudo com os dtypes otimizados
flights = pd.read_csv('../../sources/flights.csv', dtype=flights_dtypes)
print(f"Flights carregado. Formato: {flights.shape}")

print("Carregando Airlines e Airports...")
airlines = pd.read_csv('../../sources/airlines.csv')
airports = pd.read_csv('../../sources/airports.csv')
print("Status: Sucesso!")

# %% [markdown]
# ## 1.1 Estatística Descritiva Inicial e Verificação de Nulos

# %%
# Verificando a taxa de valores nulos
null_counts = flights.isnull().sum()
null_percent = (null_counts / len(flights)) * 100
missing_data = pd.DataFrame({'Total_Nulos': null_counts, '%': null_percent}).sort_values('%', ascending=False)
missing_data[missing_data['Total_Nulos'] > 0]

# %%
# Visualizando as métricas gerais do dataset para entendermos as distribuições (foco em atrasos)
cols_atraso = ['DEPARTURE_DELAY', 'ARRIVAL_DELAY', 'AIR_SYSTEM_DELAY', 'SECURITY_DELAY', 'AIRLINE_DELAY', 'LATE_AIRCRAFT_DELAY', 'WEATHER_DELAY']
flights[cols_atraso].describe().T

# %% [markdown]
# # 2. Tratamento de Valores Ausentes (Nulos)
# As colunas de atrasos específicos (`AIR_SYSTEM_DELAY`, `SECURITY_DELAY`, etc.) e `CANCELLATION_REASON` possuem muitos nulos (mais de 80%).
# Esses nulos não significam falta de informação, mas sim que **não houve atraso ou cancelamento**.
# Portanto, para os motivos de atraso: vamos preencher com `0`.
# Para o motivo de cancelamento: vamos preencher com uma nova categoria `"Not Cancelled"`.
# Para nulos como `DEPARTURE_TIME` ou `ARRIVAL_TIME`: são casos onde o voo foi cancelado, vamos deixar momentaneamente ou preencher como 0 para modelagem posterior (ou excluir dependendo do que for treinado).

# %%
# Preenchendo atrasos específicos com 0
columns_to_fill_0 = ['AIR_SYSTEM_DELAY', 'SECURITY_DELAY', 'AIRLINE_DELAY', 'LATE_AIRCRAFT_DELAY', 'WEATHER_DELAY']
for col in columns_to_fill_0:
    flights[col] = flights[col].fillna(0)

# Tratar CANCELLATION_REASON
# Como é categórico, precisamos adicionar a categoria antes de preencher
if 'Not Cancelled' not in flights['CANCELLATION_REASON'].cat.categories:
    flights['CANCELLATION_REASON'] = flights['CANCELLATION_REASON'].cat.add_categories('Not Cancelled')

flights['CANCELLATION_REASON'] = flights['CANCELLATION_REASON'].fillna('Not Cancelled')

# %%
# Após o fillna, vejamos quanto sobra (foco nas partidas e chegadas perdidas, possivelmente cancelamentos)
missing_restante = flights.isnull().sum()
print("Total de Nulos em ARRIVAL_DELAY (Atraso na Chegada):", missing_restante['ARRIVAL_DELAY'])
print("Proporção desses nulos:", missing_restante['ARRIVAL_DELAY']/len(flights))

# Para fins de treinamento focado em *prever o atraso*, voos cancelados (onde Arrival Delay é vazio e Cancelled = 1) e voos desviados
# representam uma natureza diferente (o voo não aconteceu). Vamos remover esses registros para focar apenas em voos que de fato voaram.
voos_validos = flights[(flights['CANCELLED'] == 0) & (flights['DIVERTED'] == 0)]
# Removendo as sobras (pouquissimos registros nulos restantes após o filtro acima)
voos_validos = voos_validos.dropna(subset=['ARRIVAL_DELAY'])

print(f"Shape Antigo: {flights.shape} | Shape Novo (somente voos concretizados): {voos_validos.shape}")

# %% [markdown]
# # 3. Padronização e Limpeza
# O target é se o voo atrasou ou não. A FAA considera atraso se chegar com mais de 15 minutos de atraso, mas para este projeto, podemos criar a nossa própria feature derivando da variável ARRIVAL_DELAY.
# 
# Criando a feature `IS_DELAYED` (1 para atraso > 15 min, 0 caso contrário):

# %%
voos_validos['IS_DELAYED'] = (voos_validos['ARRIVAL_DELAY'] > 15).astype(np.int8)

# Juntando o nome completo da companhia aérea para melhorar a visão dos gráficos
voos_validos = voos_validos.merge(airlines, left_on='AIRLINE', right_on='IATA_CODE', how='left')
# Renomeando coluna gerada pela mescla
voos_validos.rename(columns={'AIRLINE_y': 'AIRLINE_NAME', 'AIRLINE_x': 'AIRLINE'}, inplace=True)

# Lógica de Período do Dia e Estações que utilizamos na preparação das base de modelagem:
def extract_time_period(time_val):
    hour = time_val // 100
    if 5 <= hour < 12:
        return 'Morning'
    elif 12 <= hour < 17:
        return 'Afternoon'
    elif 17 <= hour < 21:
        return 'Evening'
    else:
        return 'Night'

voos_validos['TIME_PERIOD'] = voos_validos['SCHEDULED_DEPARTURE'].apply(extract_time_period).astype('category')

def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Autumn'

voos_validos['SEASON'] = voos_validos['MONTH'].apply(get_season).astype('category')

# %% [markdown]
# # 4. Visualizações Iniciais (Insights e Balanceamento)
# Focaremos em entender o quanto nossa classe Alvo ('IS_DELAYED') sofre variação pelas features.

# %%
# 1. Proporção e Balanceamento de Variável Target
plt.figure(figsize=(10, 5))
ax = sns.countplot(data=voos_validos, x='IS_DELAYED', palette='Set2')
plt.title('Distribuição da Variável Target (IS_DELAYED)')
plt.ylabel('Quantidade de Voos')
plt.xlabel('0: Em Horário | 1: Atrasado')
total = len(voos_validos['IS_DELAYED'])
for p in ax.patches:
    percentage = '{:.1f}%'.format(100 * p.get_height()/total)
    x = p.get_x() + p.get_width()/2 - 0.05
    y = p.get_height()
    ax.annotate(percentage, (x, y), ha='center', va='bottom')
plt.show()

# CONCLUSÃO: Estamos lidando com uma BASE EXTREMAMENTE DESBALANCEADA (81.4% da classe 0 vs 18.6% da classe 1). 
# Modelos preditivos tendem a apresentar alto viés de predição na classe principal. Técnicas extras como `class_weights="balanced"` 
# dentro de Random Forest / Logistic Regression ou Undersampling/SMOTE na pipeline serão ESTRITAMENTE necessárias!

# %%
# 2. Distribuição das Variáveis Contínuas x Atraso (KDE plots)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.kdeplot(data=voos_validos, x='SCHEDULED_TIME', hue='IS_DELAYED', common_norm=False, fill=True, ax=axes[0])
axes[0].set_title('Distribuição de Tempo Agendado vs Atraso')
axes[0].set_xlabel('Minutos Agendados de Viagem')

sns.kdeplot(data=voos_validos, x='DISTANCE', hue='IS_DELAYED', common_norm=False, fill=True, ax=axes[1])
axes[1].set_title('Distribuição de Distância Total vs Atraso')
axes[1].set_xlabel('Milhas')

plt.tight_layout()
plt.show()

# EXPECTATIVA: Podemos notar que voos mais curtos (<150 Min) atraem picos ligeiramente maiores de atrasos. 

# %%
# 3. Influência Temporal (Categóricas) nos Atrasos
fig, axes = plt.subplots(1, 2, figsize=(18, 6))

# Atrasos por Período do Dia
sns.barplot(data=voos_validos, x='TIME_PERIOD', y='IS_DELAYED', ax=axes[0], order=['Morning', 'Afternoon', 'Evening', 'Night'])
axes[0].set_title('Taxa de Atraso por Período do Dia')
axes[0].set_ylabel('Proporção de Atrasos (>15m)')

# Atrasos por Estação do ano
sns.barplot(data=voos_validos, x='SEASON', y='IS_DELAYED', ax=axes[1], order=['Spring', 'Summer', 'Autumn', 'Winter'])
axes[1].set_title('Taxa de Atraso por Estação do Ano')
axes[1].set_ylabel('Proporção de Atrasos (>15m)')

plt.tight_layout()
plt.show()

# Observações IMPORTANTES:
# 1. Os voos que acontecem nas Noites e entardeceres correm MUITO mais riscos de Atraso (~25% taxa), com madrugadas sendo as mais estaveis.
# 2. As épocas de 'Summer' e 'Winter' (Inverno por neves, e Verão possivelmente aumento forte sazonal) sofrem com os maiores indíces de desvios e delays, beirando 20% do total.
