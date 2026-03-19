"""
Pipeline de Preparação de Dados e Feature Engineering
======================================================
Gera: data/processed/abt_flights_sample.parquet

Executar: python scripts/01_eda/data_preparation.py

Features criadas neste script:
  - IS_DELAYED           → target binário (ARRIVAL_DELAY > 15 min)
  - ROUTE                → string "ORIGEM-DESTINO"
  - HOUR                 → hora de partida (0-23)
  - TIME_PERIOD          → Morning / Afternoon / Evening / Night
  - SEASON               → Winter / Spring / Summer / Autumn
  - IS_WEEKEND           → 1 se sábado ou domingo
  - AIRLINE_DELAY_RATE   → taxa histórica de atraso por companhia
  - ORIGIN_DELAY_RATE    → taxa histórica de atraso por aeroporto origem
  - DEST_DELAY_RATE      → taxa histórica de atraso por aeroporto destino
  - ROUTE_DELAY_RATE     → taxa histórica de atraso por rota
"""

import os
import gc

import numpy as np
import pandas as pd

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT         = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SOURCES_DIR  = os.path.join(ROOT, 'sources')
PROCESSED_DIR = os.path.join(ROOT, 'data', 'processed')

# ── Configurações ─────────────────────────────────────────────────────────────
SAMPLE_SIZE  = 500_000  # Amostra representativa; usar o dataset inteiro melhora os modelos
RANDOM_STATE = 42

print("=" * 60)
print("PIPELINE DE PREPARAÇÃO DE DADOS — FLIGHT DELAY PREDICTION")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. CARREGAMENTO DOS DADOS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[1/5] Carregando dados brutos...")

# Especificando dtypes de forma otimizada para economizar memória RAM.
# O dataset original tem ~5.8 M linhas; sem otimização excede facilmente 4 GB.
flights_dtypes = {
    'YEAR':                 np.int16,
    'MONTH':                np.int8,
    'DAY':                  np.int8,
    'DAY_OF_WEEK':          np.int8,
    'AIRLINE':              'category',
    'FLIGHT_NUMBER':        np.int16,
    'TAIL_NUMBER':          'category',
    'ORIGIN_AIRPORT':       'category',
    'DESTINATION_AIRPORT':  'category',
    'SCHEDULED_DEPARTURE':  np.int16,
    'DEPARTURE_TIME':       np.float32,
    'DEPARTURE_DELAY':      np.float32,
    'TAXI_OUT':             np.float32,
    'WHEELS_OFF':           np.float32,
    'SCHEDULED_TIME':       np.float32,
    'ELAPSED_TIME':         np.float32,
    'AIR_TIME':             np.float32,
    'DISTANCE':             np.int16,
    'WHEELS_ON':            np.float32,
    'TAXI_IN':              np.float32,
    'SCHEDULED_ARRIVAL':    np.int16,
    'ARRIVAL_TIME':         np.float32,
    'ARRIVAL_DELAY':        np.float32,
    'DIVERTED':             np.int8,
    'CANCELLED':            np.int8,
    'CANCELLATION_REASON':  'category',
    'AIR_SYSTEM_DELAY':     np.float32,
    'SECURITY_DELAY':       np.float32,
    'AIRLINE_DELAY':        np.float32,
    'LATE_AIRCRAFT_DELAY':  np.float32,
    'WEATHER_DELAY':        np.float32,
}

flights = pd.read_csv(os.path.join(SOURCES_DIR, 'flights.csv'), dtype=flights_dtypes)
print(f"  Registros carregados: {len(flights):,}")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. FILTRO E LIMPEZA
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[2/5] Filtrando e limpando dados...")

# Atrasos de causa específica: NaN significa "não houve atraso nessa categoria",
# portanto substituímos por 0 (não descartamos a linha).
delay_cause_cols = [
    'AIR_SYSTEM_DELAY', 'SECURITY_DELAY', 'AIRLINE_DELAY',
    'LATE_AIRCRAFT_DELAY', 'WEATHER_DELAY',
]
for col in delay_cause_cols:
    flights[col] = flights[col].fillna(0)

# Manter apenas voos que realmente operaram:
#   • Cancelados  (CANCELLED=1) → ARRIVAL_DELAY ausente → sem target
#   • Desviados   (DIVERTED=1)  → atraso de chegada não representa voo normal
flights = flights[(flights['CANCELLED'] == 0) & (flights['DIVERTED'] == 0)]
flights = flights.dropna(subset=['ARRIVAL_DELAY'])
flights.drop(columns=['CANCELLED', 'DIVERTED', 'CANCELLATION_REASON'], inplace=True)

print(f"  Registros válidos (voaram e chegaram): {len(flights):,}")
gc.collect()

# ═══════════════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[3/5] Construindo features...")

# ── 3.1 Target binário ───────────────────────────────────────────────────────
# IS_DELAYED = 1 se ARRIVAL_DELAY > 15 min (limiar padrão FAA), 0 caso contrário.
flights['IS_DELAYED'] = (flights['ARRIVAL_DELAY'] > 15).astype(np.int8)

# ── 3.2 Rota (Origem–Destino) ─────────────────────────────────────────────────
# Identificador único de par aeroporto; base para as taxas históricas por rota.
flights['ROUTE'] = (
    flights['ORIGIN_AIRPORT'].astype(str) + '-' +
    flights['DESTINATION_AIRPORT'].astype(str)
).astype('category')

# ── 3.3 Hora de partida (HOUR) ────────────────────────────────────────────────
# SCHEDULED_DEPARTURE está em formato HHMM (ex.: 1430 → 14h30).
# Extraímos apenas a hora (0-23) para que o modelo capture padrões horários
# de forma mais limpa do que o inteiro bruto de 4 dígitos.
flights['HOUR'] = (flights['SCHEDULED_DEPARTURE'] // 100).astype(np.int8)

# ── 3.4 Período do Dia (TIME_PERIOD) ─────────────────────────────────────────
def extract_time_period(hour: int) -> str:
    if 5 <= hour < 12:
        return 'Morning'
    elif 12 <= hour < 17:
        return 'Afternoon'
    elif 17 <= hour < 21:
        return 'Evening'
    else:
        return 'Night'

flights['TIME_PERIOD'] = flights['HOUR'].apply(extract_time_period).astype('category')

# ── 3.5 Sazonalidade (SEASON) ─────────────────────────────────────────────────
def get_season(month: int) -> str:
    if month in (12, 1, 2):
        return 'Winter'
    elif month in (3, 4, 5):
        return 'Spring'
    elif month in (6, 7, 8):
        return 'Summer'
    else:
        return 'Autumn'

flights['SEASON'] = flights['MONTH'].apply(get_season).astype('category')

# ── 3.6 Fim de Semana (IS_WEEKEND) ───────────────────────────────────────────
# Sábado=6, Domingo=7. Perfil operacional diferente (menor frequência, tripulações
# menores em hubs regionais) tende a apresentar variação na taxa de atraso.
flights['IS_WEEKEND'] = (flights['DAY_OF_WEEK'] >= 6).astype(np.int8)

# ── 3.7 Taxas Históricas de Atraso por Categoria ─────────────────────────────
# Calculadas sobre o dataset COMPLETO (~5.7 M registros) para representar
# estatísticas populacionais históricas — em produção equivalem a tabelas de
# lookup que o modelo carrega internamente (ver train_final_models.py).
print("  Calculando taxas históricas de atraso por categoria...")

for group_col, feat_name in [
    ('AIRLINE',             'AIRLINE_DELAY_RATE'),
    ('ORIGIN_AIRPORT',      'ORIGIN_DELAY_RATE'),
    ('DESTINATION_AIRPORT', 'DEST_DELAY_RATE'),
    ('ROUTE',               'ROUTE_DELAY_RATE'),
]:
    rate_map = flights.groupby(group_col)['IS_DELAYED'].mean()
    flights[feat_name] = flights[group_col].map(rate_map).astype(np.float32)

print(f"  Features criadas. Shape atual: {flights.shape}")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. AMOSTRAGEM ESTRATIFICADA
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n[4/5] Gerando amostra estratificada ({SAMPLE_SIZE:,} registros)...")

# Preservamos a proporção IS_DELAYED da população original para evitar viés
# de seleção na modelagem.
if len(flights) > SAMPLE_SIZE:
    abt = (
        flights
        .groupby('IS_DELAYED', group_keys=False)
        .apply(lambda x: x.sample(
            int(SAMPLE_SIZE * len(x) / len(flights)),
            random_state=RANDOM_STATE,
        ))
    )
else:
    abt = flights.copy()

print(f"  Amostra gerada: {len(abt):,} registros")
print(f"  Taxa de atraso (IS_DELAYED=1): {abt['IS_DELAYED'].mean():.1%}")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. PERSISTÊNCIA
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n[5/5] Salvando ABT...")

os.makedirs(PROCESSED_DIR, exist_ok=True)
output_path = os.path.join(PROCESSED_DIR, 'abt_flights_sample.parquet')
abt.to_parquet(output_path, index=False)

print(f"  Salvo em: {output_path}")

print(f"\n{'=' * 60}")
print("ABT gerada com sucesso!")
print(f"  Shape: {abt.shape}")
print(f"  Novas features: HOUR, IS_WEEKEND, AIRLINE_DELAY_RATE,")
print(f"                  ORIGIN_DELAY_RATE, DEST_DELAY_RATE, ROUTE_DELAY_RATE")
print(f"{'=' * 60}")
