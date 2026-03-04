"""
Dashboard Interativo — Análise de Atrasos de Voos (EUA 2015)
Executar: streamlit run scripts/04_dashboard/app.py
"""
import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000")

# ── Configuração da página ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Flight Delay Dashboard",
    page_icon="✈️",
    layout="wide",
)

# ── Carregamento de dados (cache) ───────────────────────────────────────────
@st.cache_data
def load_data():
    base = os.path.dirname(__file__)
    root = os.path.abspath(os.path.join(base, '..', '..'))

    df = pd.read_parquet(os.path.join(root, 'data', 'processed', 'abt_flights_sample.parquet'))
    airports = pd.read_csv(os.path.join(root, 'sources', 'airports.csv'))
    airlines = pd.read_csv(os.path.join(root, 'sources', 'airlines.csv'))

    df['IS_DELAYED_INT'] = (df['ARRIVAL_DELAY'] > 15).astype(int)
    return df, airports, airlines

df, airports, airlines = load_data()

# ── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.title("✈️ Flight Delays")
st.sidebar.markdown("---")
pagina = st.sidebar.radio(
    "Navegar para",
    ["Visão Geral", "Aeroportos", "Padrões Temporais", "Rotas", "Companhias Aéreas",
     "Predição — Atraso?", "Estimativa — Duração"]
)

# ═══════════════════════════════════════════════════════════════════════════
# PÁGINA 1 — VISÃO GERAL
# ═══════════════════════════════════════════════════════════════════════════
if pagina == "Visão Geral":
    st.title("Visão Geral — Atrasos de Voos nos EUA (2015)")

    total_voos = len(df)
    taxa_atraso = df['IS_DELAYED_INT'].mean()
    atraso_medio = df['ARRIVAL_DELAY'].mean()
    atraso_mediano = df['ARRIVAL_DELAY'].median()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total de Voos", f"{total_voos:,}")
    col2.metric("Taxa de Atraso (>15 min)", f"{taxa_atraso:.1%}")
    col3.metric("Atraso Médio (min)", f"{atraso_medio:.1f}")
    col4.metric("Atraso Mediano (min)", f"{atraso_mediano:.1f}")

    st.markdown("---")
    st.subheader("Distribuição de Atrasos na Chegada")

    fig = px.histogram(
        df[df['ARRIVAL_DELAY'].between(-60, 200)],
        x='ARRIVAL_DELAY', nbins=100,
        color_discrete_sequence=['#4C72B0'],
        labels={'ARRIVAL_DELAY': 'Atraso na Chegada (min)'},
        title='Histograma de ARRIVAL_DELAY'
    )
    fig.add_vline(x=15, line_dash='dash', line_color='red',
                  annotation_text='Limiar de atraso (15 min)')
    st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Top 10 Estados (Origem) por Voos")
        if 'STATE' in airports.columns:
            state_counts = (
                df.merge(airports[['IATA_CODE', 'STATE']], left_on='ORIGIN_AIRPORT', right_on='IATA_CODE', how='left')
                .groupby('STATE').size().reset_index(name='Voos')
                .nlargest(10, 'Voos').sort_values('Voos')
            )
            fig_s = px.bar(state_counts, x='Voos', y='STATE', orientation='h',
                           color_discrete_sequence=['#4C72B0'])
            st.plotly_chart(fig_s, width="stretch")

    with col_b:
        st.subheader("Proporção Atrasado vs. No Prazo")
        labels = ['No Prazo (≤15 min)', 'Atrasado (>15 min)']
        values = [(1 - taxa_atraso) * 100, taxa_atraso * 100]
        fig_pie = go.Figure(go.Pie(labels=labels, values=values,
                                   hole=0.4,
                                   marker_colors=['#55A868', '#C44E52']))
        fig_pie.update_layout(margin=dict(t=10, b=10))
        st.plotly_chart(fig_pie, width="stretch")

# ═══════════════════════════════════════════════════════════════════════════
# PÁGINA 2 — AEROPORTOS
# ═══════════════════════════════════════════════════════════════════════════
elif pagina == "Aeroportos":
    st.title("Aeroportos — Ranking e Mapa")

    top_n = st.sidebar.slider("Top N aeroportos no ranking", 5, 30, 15)
    metrica = st.sidebar.selectbox("Métrica de ranking", ["Taxa de Atraso (%)", "Atraso Médio (min)"])

    airport_stats = df.groupby('ORIGIN_AIRPORT').agg(
        total_flights=('FLIGHT_NUMBER', 'count'),
        delay_rate=('IS_DELAYED_INT', 'mean'),
        avg_delay=('ARRIVAL_DELAY', 'mean')
    ).reset_index()
    airport_stats = airport_stats[airport_stats['total_flights'] >= 100]
    airport_stats = airport_stats.merge(
        airports[['IATA_CODE', 'AIRPORT', 'CITY', 'STATE', 'LATITUDE', 'LONGITUDE']],
        left_on='ORIGIN_AIRPORT', right_on='IATA_CODE', how='left'
    )
    airport_stats['label'] = airport_stats['ORIGIN_AIRPORT'] + ' — ' + airport_stats['CITY'].fillna('')

    col_rank = 'delay_rate' if 'Taxa' in metrica else 'avg_delay'
    top_airports = airport_stats.nlargest(top_n, col_rank).sort_values(col_rank)
    y_col = 'delay_rate' if 'Taxa' in metrica else 'avg_delay'

    fig_rank = px.bar(
        top_airports, x=y_col, y='label', orientation='h',
        color=y_col, color_continuous_scale='RdYlGn_r',
        title=f'Top {top_n} Aeroportos — {metrica}',
        labels={y_col: metrica, 'label': 'Aeroporto'}
    )
    if 'Taxa' in metrica:
        fig_rank.update_traces(texttemplate='%{x:.1%}', textposition='outside')
        fig_rank.update_layout(xaxis_tickformat='.0%')
    else:
        fig_rank.update_traces(texttemplate='%{x:.1f} min', textposition='outside')
    st.plotly_chart(fig_rank, width="stretch")

    st.markdown("---")
    st.subheader("Mapa Bubble — Volume e Taxa de Atraso")

    map_data = airport_stats.dropna(subset=['LATITUDE', 'LONGITUDE'])
    fig_map = px.scatter_geo(
        map_data,
        lat='LATITUDE', lon='LONGITUDE',
        size='total_flights',
        color='delay_rate',
        color_continuous_scale='RdYlGn_r',
        hover_name='ORIGIN_AIRPORT',
        hover_data={'CITY': True, 'STATE': True,
                    'total_flights': ':,', 'delay_rate': ':.1%', 'avg_delay': ':.1f'},
        scope='usa',
        title='Aeroportos: Volume vs. Taxa de Atraso',
        labels={'delay_rate': 'Taxa de Atraso', 'total_flights': 'Voos'}
    )
    fig_map.update_layout(coloraxis_colorbar_tickformat='.0%', height=550)
    st.plotly_chart(fig_map, width="stretch")

# ═══════════════════════════════════════════════════════════════════════════
# PÁGINA 3 — PADRÕES TEMPORAIS
# ═══════════════════════════════════════════════════════════════════════════
elif pagina == "Padrões Temporais":
    st.title("Padrões Temporais de Atraso")

    day_map = {1:'Seg',2:'Ter',3:'Qua',4:'Qui',5:'Sex',6:'Sáb',7:'Dom'}
    month_map = {1:'Jan',2:'Fev',3:'Mar',4:'Abr',5:'Mai',6:'Jun',
                 7:'Jul',8:'Ago',9:'Set',10:'Out',11:'Nov',12:'Dez'}

    col1, col2 = st.columns(2)

    with col1:
        dow = df.groupby('DAY_OF_WEEK')['IS_DELAYED_INT'].mean().reset_index()
        dow['Dia'] = dow['DAY_OF_WEEK'].map(day_map)
        fig_dow = px.bar(dow, x='Dia', y='IS_DELAYED_INT',
                         title='Taxa de Atraso por Dia da Semana',
                         color='IS_DELAYED_INT', color_continuous_scale='RdYlGn_r',
                         labels={'IS_DELAYED_INT': 'Taxa de Atraso'})
        fig_dow.update_layout(yaxis_tickformat='.0%', showlegend=False)
        st.plotly_chart(fig_dow, width="stretch")

    with col2:
        mth = df.groupby('MONTH')['IS_DELAYED_INT'].mean().reset_index()
        mth['Mês'] = mth['MONTH'].map(month_map)
        fig_mth = px.bar(mth, x='Mês', y='IS_DELAYED_INT',
                         title='Taxa de Atraso por Mês',
                         color='IS_DELAYED_INT', color_continuous_scale='RdYlGn_r',
                         labels={'IS_DELAYED_INT': 'Taxa de Atraso'})
        fig_mth.update_layout(yaxis_tickformat='.0%', showlegend=False)
        st.plotly_chart(fig_mth, width="stretch")

    if 'TIME_PERIOD' in df.columns:
        period = df.groupby('TIME_PERIOD')['IS_DELAYED_INT'].mean().reset_index()
        fig_p = px.bar(period.sort_values('IS_DELAYED_INT', ascending=False),
                       x='TIME_PERIOD', y='IS_DELAYED_INT',
                       title='Taxa de Atraso por Período do Dia',
                       color='IS_DELAYED_INT', color_continuous_scale='RdYlGn_r',
                       labels={'IS_DELAYED_INT': 'Taxa de Atraso', 'TIME_PERIOD': 'Período'})
        fig_p.update_layout(yaxis_tickformat='.0%', showlegend=False)
        st.plotly_chart(fig_p, width="stretch")

    st.markdown("---")
    st.subheader("Heatmap — Dia da Semana × Mês")

    pivot = df.groupby(['DAY_OF_WEEK', 'MONTH'])['IS_DELAYED_INT'].mean().unstack()
    pivot.index = [day_map.get(d, d) for d in pivot.index]
    pivot.columns = [month_map.get(m, m) for m in pivot.columns]

    fig_heat = px.imshow(
        pivot * 100,
        text_auto='.1f',
        color_continuous_scale='RdYlGn_r',
        title='Taxa de Atraso (%) — Dia da Semana × Mês',
        labels=dict(x='Mês', y='Dia', color='%'),
        aspect='auto'
    )
    fig_heat.update_layout(height=400)
    st.plotly_chart(fig_heat, width="stretch")

# ═══════════════════════════════════════════════════════════════════════════
# PÁGINA 4 — ROTAS
# ═══════════════════════════════════════════════════════════════════════════
elif pagina == "Rotas":
    st.title("Rotas — Mapa das Mais Atrasadas")

    top_k = st.sidebar.slider("Top K rotas no mapa", 10, 100, 50)

    route_stats = df.groupby('ROUTE').agg(
        total=('FLIGHT_NUMBER', 'count'),
        avg_delay=('ARRIVAL_DELAY', 'mean'),
        delay_rate=('IS_DELAYED_INT', 'mean')
    ).reset_index()
    route_stats = route_stats[route_stats['total'] >= 50]
    route_stats[['ORIGIN', 'DEST']] = route_stats['ROUTE'].str.split('-', expand=True)

    route_stats = route_stats.merge(
        airports[['IATA_CODE', 'LATITUDE', 'LONGITUDE']].rename(
            columns={'IATA_CODE': 'ORIGIN', 'LATITUDE': 'LAT_O', 'LONGITUDE': 'LON_O'}),
        on='ORIGIN', how='left'
    ).merge(
        airports[['IATA_CODE', 'LATITUDE', 'LONGITUDE']].rename(
            columns={'IATA_CODE': 'DEST', 'LATITUDE': 'LAT_D', 'LONGITUDE': 'LON_D'}),
        on='DEST', how='left'
    ).dropna(subset=['LAT_O', 'LON_O', 'LAT_D', 'LON_D'])

    top_routes = route_stats.nlargest(top_k, 'avg_delay')

    fig_routes = go.Figure()
    for _, row in top_routes.iterrows():
        fig_routes.add_trace(go.Scattergeo(
            lon=[row['LON_O'], row['LON_D']],
            lat=[row['LAT_O'], row['LAT_D']],
            mode='lines',
            line=dict(width=1.5, color='red'),
            opacity=0.5,
            hovertemplate=(
                f"Rota: {row['ROUTE']}<br>"
                f"Atraso Médio: {row['avg_delay']:.1f} min<br>"
                f"Taxa: {row['delay_rate']:.1%}<extra></extra>"
            ),
            showlegend=False
        ))

    fig_routes.update_layout(
        title=f'Top {top_k} Rotas com Maior Atraso Médio',
        geo=dict(scope='usa', showland=True, landcolor='lightgray',
                 showocean=True, oceancolor='lightblue'),
        height=600
    )
    st.plotly_chart(fig_routes, width="stretch")

    st.markdown("---")
    st.subheader(f"Tabela — Top {top_k} Rotas")
    show_cols = ['ROUTE', 'total', 'avg_delay', 'delay_rate']
    st.dataframe(
        top_routes[show_cols].rename(columns={
            'ROUTE': 'Rota', 'total': 'Voos',
            'avg_delay': 'Atraso Médio (min)', 'delay_rate': 'Taxa de Atraso'
        }).style.format({'Atraso Médio (min)': '{:.1f}', 'Taxa de Atraso': '{:.1%}', 'Voos': '{:,}'}),
        width="stretch"
    )

# ═══════════════════════════════════════════════════════════════════════════
# PÁGINA 5 — COMPANHIAS AÉREAS
# ═══════════════════════════════════════════════════════════════════════════
elif pagina == "Companhias Aéreas":
    st.title("Companhias Aéreas — Ranking de Atrasos")

    airline_stats = df.groupby('AIRLINE').agg(
        total_flights=('FLIGHT_NUMBER', 'count'),
        delay_rate=('IS_DELAYED_INT', 'mean'),
        avg_delay=('ARRIVAL_DELAY', 'mean'),
        pct_on_time=('IS_DELAYED_INT', lambda x: 1 - x.mean())
    ).reset_index()

    airline_stats = airline_stats.merge(
        airlines.rename(columns={'AIRLINE': 'AIRLINE_NAME'}),
        left_on='AIRLINE', right_on='IATA_CODE', how='left'
    )
    airline_stats['nome'] = airline_stats['AIRLINE_NAME'].fillna(airline_stats['AIRLINE'])

    col1, col2 = st.columns(2)
    with col1:
        fig_dr = px.bar(
            airline_stats.sort_values('delay_rate'),
            x='delay_rate', y='nome', orientation='h',
            color='delay_rate', color_continuous_scale='RdYlGn_r',
            title='Taxa de Atraso por Companhia',
            labels={'delay_rate': 'Taxa de Atraso', 'nome': 'Companhia'}
        )
        fig_dr.update_layout(xaxis_tickformat='.0%', showlegend=False)
        st.plotly_chart(fig_dr, width="stretch")

    with col2:
        fig_ad = px.bar(
            airline_stats.sort_values('avg_delay'),
            x='avg_delay', y='nome', orientation='h',
            color='avg_delay', color_continuous_scale='RdYlGn_r',
            title='Atraso Médio por Companhia (min)',
            labels={'avg_delay': 'Atraso Médio (min)', 'nome': 'Companhia'}
        )
        fig_ad.update_layout(showlegend=False)
        st.plotly_chart(fig_ad, width="stretch")

    st.markdown("---")
    st.subheader("Volume de Voos vs. Taxa de Atraso")
    fig_scatter = px.scatter(
        airline_stats,
        x='total_flights', y='delay_rate',
        size='total_flights', text='AIRLINE',
        color='delay_rate', color_continuous_scale='RdYlGn_r',
        title='Volume de Voos × Taxa de Atraso',
        labels={'total_flights': 'Total de Voos', 'delay_rate': 'Taxa de Atraso', 'AIRLINE': 'Código'}
    )
    fig_scatter.update_traces(textposition='top center')
    fig_scatter.update_layout(yaxis_tickformat='.0%', xaxis_tickformat=',', showlegend=False)
    st.plotly_chart(fig_scatter, width="stretch")

    st.markdown("---")
    st.subheader("Tabela Completa")
    display_df = airline_stats[['nome', 'AIRLINE', 'total_flights', 'delay_rate', 'avg_delay', 'pct_on_time']].rename(columns={
        'nome': 'Companhia', 'AIRLINE': 'Código', 'total_flights': 'Voos',
        'delay_rate': 'Taxa Atraso', 'avg_delay': 'Atraso Médio (min)', 'pct_on_time': 'No Prazo'
    }).sort_values('Taxa Atraso', ascending=False)
    st.dataframe(
        display_df.style.format({
            'Taxa Atraso': '{:.1%}', 'Atraso Médio (min)': '{:.1f}',
            'No Prazo': '{:.1%}', 'Voos': '{:,}'
        }),
        width="stretch"
    )

# ═══════════════════════════════════════════════════════════════════════════
# PÁGINA 6 — PREDIÇÃO: VAI ATRASAR?
# ═══════════════════════════════════════════════════════════════════════════
elif pagina == "Predição — Atraso?":
    st.title("Predição — O voo vai atrasar?")

    # Obtém listas de valores únicos do dataset para os selectboxes
    airlines_list = sorted(df['AIRLINE'].dropna().unique().tolist())
    airports_list = sorted(df['ORIGIN_AIRPORT'].dropna().unique().tolist())

    with st.form("form_classification"):
        col1, col2 = st.columns(2)
        with col1:
            month       = st.selectbox("Mês", list(range(1, 13)), index=5)
            day_of_week = st.selectbox("Dia da Semana (1=Seg … 7=Dom)", list(range(1, 8)), index=4)
            airline     = st.selectbox("Companhia Aérea", airlines_list)
            origin      = st.selectbox("Aeroporto de Origem", airports_list)
        with col2:
            destination = st.selectbox("Aeroporto de Destino", airports_list, index=1)
            sched_dep   = st.number_input("Horário Previsto de Partida (HHMM)", min_value=0, max_value=2359, value=1430)
            distance    = st.number_input("Distância (milhas)", min_value=1, max_value=5000, value=760)

        submitted = st.form_submit_button("Prever")

    if submitted:
        payload = {
            "month": month,
            "day_of_week": day_of_week,
            "airline": airline,
            "origin_airport": origin,
            "destination_airport": destination,
            "scheduled_departure": sched_dep,
            "distance": distance,
        }
        try:
            resp = requests.post(f"{API_URL}/predict/classification", json=payload, timeout=10)
            resp.raise_for_status()
            result = resp.json()

            prob = result["probability"]
            label = result["label"]
            delayed = result["delayed"]

            # Gauge Plotly
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                title={"text": "Probabilidade de Atraso (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#C44E52" if delayed else "#55A868"},
                    "steps": [
                        {"range": [0, 50], "color": "#d4edda"},
                        {"range": [50, 100], "color": "#f8d7da"},
                    ],
                    "threshold": {"line": {"color": "black", "width": 3}, "value": 50},
                },
                number={"suffix": "%", "valueformat": ".1f"},
            ))
            fig_gauge.update_layout(height=300)
            st.plotly_chart(fig_gauge, width="stretch")

            if delayed:
                st.error(f"Resultado: **{label}** — probabilidade {prob:.1%}")
            else:
                st.success(f"Resultado: **{label}** — probabilidade de atraso {prob:.1%}")

        except requests.exceptions.ConnectionError:
            st.warning("API não disponível. Certifique-se de que o servidor FastAPI está rodando em " + API_URL)
        except Exception as e:
            st.error(f"Erro ao consultar a API: {e}")

# ═══════════════════════════════════════════════════════════════════════════
# PÁGINA 7 — ESTIMATIVA: DURAÇÃO DO ATRASO
# ═══════════════════════════════════════════════════════════════════════════
elif pagina == "Estimativa — Duração":
    st.title("Estimativa — Quantos minutos de atraso?")
    st.info("Este modelo foi treinado apenas com voos que atrasaram mais de 15 min. "
            "Use-o para estimar a duração quando um atraso for esperado.")

    airlines_list = sorted(df['AIRLINE'].dropna().unique().tolist())
    airports_list = sorted(df['ORIGIN_AIRPORT'].dropna().unique().tolist())

    with st.form("form_regression"):
        col1, col2 = st.columns(2)
        with col1:
            month       = st.selectbox("Mês", list(range(1, 13)), index=5)
            day_of_week = st.selectbox("Dia da Semana (1=Seg … 7=Dom)", list(range(1, 8)), index=4)
            airline     = st.selectbox("Companhia Aérea", airlines_list)
            origin      = st.selectbox("Aeroporto de Origem", airports_list)
        with col2:
            destination = st.selectbox("Aeroporto de Destino", airports_list, index=1)
            sched_dep   = st.number_input("Horário Previsto de Partida (HHMM)", min_value=0, max_value=2359, value=1430)
            distance    = st.number_input("Distância (milhas)", min_value=1, max_value=5000, value=760)

        submitted = st.form_submit_button("Estimar")

    if submitted:
        payload = {
            "month": month,
            "day_of_week": day_of_week,
            "airline": airline,
            "origin_airport": origin,
            "destination_airport": destination,
            "scheduled_departure": sched_dep,
            "distance": distance,
        }
        try:
            resp = requests.post(f"{API_URL}/predict/regression", json=payload, timeout=10)
            resp.raise_for_status()
            result = resp.json()

            minutes = result["predicted_delay_minutes"]
            st.metric("Atraso Estimado", f"{minutes:.0f} min", delta=f"{minutes:.0f} minutos além do previsto")

        except requests.exceptions.ConnectionError:
            st.warning("API não disponível. Certifique-se de que o servidor FastAPI está rodando em " + API_URL)
        except Exception as e:
            st.error(f"Erro ao consultar a API: {e}")
