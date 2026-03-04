import pandas as pd
import numpy as np
import os
import gc

'''
### Pipeline de Preparação e Engenharia de Features ###
Neste script consolidamos o tratamento de dados observado no Jupyter.
Objetivo: Gerar a ABT (Analytical Base Table) final que alimentará os modelos.
'''

print("1. Carregando dados base...")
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

flights = pd.read_csv('sources/flights.csv', dtype=flights_dtypes)

print("2. Tratamento Inicial de Nulos e Filtro de Voos Válidos...")
# Preenchendo atrasos
columns_to_fill_0 = ['AIR_SYSTEM_DELAY', 'SECURITY_DELAY', 'AIRLINE_DELAY', 'LATE_AIRCRAFT_DELAY', 'WEATHER_DELAY']
for col in columns_to_fill_0:
    flights[col] = flights[col].fillna(0)

# Remover voos cancelados e desviados (não interessam para a previsão de atrasos em voos que de fato ocorreram)
flights = flights[(flights['CANCELLED'] == 0) & (flights['DIVERTED'] == 0)]

# Drop NAs em Arrival Delay que sobraram (registros corrompidos/incompletos irrecuperáveis)
flights = flights.dropna(subset=['ARRIVAL_DELAY'])

# Liberar memória
flights.drop(columns=['CANCELLED', 'DIVERTED', 'CANCELLATION_REASON'], inplace=True)
gc.collect()

print("3. Feature Engineering...")
# 3.1 Criação da Variável Target
# IS_DELAYED: 1 se atraso > 15 min, 0 caso contrário
flights['IS_DELAYED'] = (flights['ARRIVAL_DELAY'] > 15).astype(np.int8)

# 3.2 Feature de Rota Exclusiva (Origem-Destino)
# Identifica a popularidade ou complexidade histórica dessa pista
flights['ROUTE'] = flights['ORIGIN_AIRPORT'].astype(str) + '-' + flights['DESTINATION_AIRPORT'].astype(str)
flights['ROUTE'] = flights['ROUTE'].astype('category')

# 3.3 Extrator de Período do Dia (Manhã, Tarde, Noite, Madrugada)
# Baseado no SCHEDULED_DEPARTURE (formato HHMM: 0 até 2359)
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

flights['TIME_PERIOD'] = flights['SCHEDULED_DEPARTURE'].apply(extract_time_period).astype('category')

# 3.4 Feature Sazonalidade (Estações do Ano - Hemisfério Norte)
def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Autumn'

flights['SEASON'] = flights['MONTH'].apply(get_season).astype('category')

# 3.5 Padronização e tratamentos de tipos
# A base é ENORME (5M linhas). Para treinamentos que não morram por RAM, é muito bom ter features label encoded
pass

print("4. Amostragem Estratificada e Salvamento...")
# Devido ao tamanho massivo (5M linhas) vamos criar uma ABT de tamanho contido e representativo (500k linhas) para modelagem
# Garantindo proporção da nossa target:
sample_size = 500000
if len(flights) > sample_size:
    print(f"Gerando amostra estratificada com {sample_size} registros...")
    abt = flights.groupby('IS_DELAYED', group_keys=False).apply(lambda x: x.sample(int(sample_size * (len(x) / len(flights))), random_state=42))
else:
    abt = flights

# Export
os.makedirs('data/processed', exist_ok=True)
abt.to_parquet('data/processed/abt_flights_sample.parquet', index=False)
print("Sucesso! ABT salva em data/processed/abt_flights_sample.parquet")
