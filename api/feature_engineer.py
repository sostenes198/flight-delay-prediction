"""
FlightFeatureEngineer — Transformer sklearn compartilhado.

Importado por:
  - scripts/05_production/train_final_models.py  (treino)
  - api/main.py                                  (inferência)

Manter a classe num módulo único garante que o joblib consiga
desserializar o Pipeline tanto no treino quanto na API, pois o
pickle registra o caminho completo do módulo ('api.feature_engineer')
em vez de '__main__'.
"""

from typing import ClassVar

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FlightFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Transformer sklearn que adiciona features derivadas e históricas.

    Parâmetros de inicialização
    ---------------------------
    precomputed_rates : dict | None
        Taxas de probabilidade de atraso (IS_DELAYED) por entidade.
        Estrutura: {'global_rate': float, 'rate_maps': {...}, 'route_rate_map': {...}}
        Usado pelo regressor para reutilizar as taxas aprendidas pelo classificador,
        evitando calcular taxas inválidas a partir de log(delay_minutes).

    precomputed_magnitude_rates : dict | None
        Magnitude média histórica do atraso (em minutos) por entidade,
        calculada sobre voos atrasados (ARRIVAL_DELAY > 15).
        Estrutura: {'global_avg_delay': float, 'magnitude_maps': {...}, 'route_magnitude_map': {...}}
        Adicionado ao regressor via fit_magnitude_rates() + get_magnitude_rates().

    Durante fit() — modo normal (precomputed_rates=None):
      Calcula taxa histórica de atraso (IS_DELAYED) por companhia aérea,
      aeroporto de origem, aeroporto de destino e rota (origem-destino).
      IMPORTANTE: y deve ser binário (IS_DELAYED 0/1).

    Durante fit() — modo precomputed:
      Apenas registra os rates já fornecidos sem recalcular nada.
      Seguro para uso dentro de RandomizedSearchCV do regressor.

    Durante transform():
      - Adiciona HOUR  (hora de partida, 0-23)
      - Adiciona IS_WEEKEND (1 se sábado/domingo)
      - Mapeia taxas de probabilidade via lookup (fallback = taxa global)
      - Mapeia taxas de magnitude via lookup, quando disponíveis
    """

    GROUP_COLS: ClassVar[list[str]] = ['AIRLINE', 'ORIGIN_AIRPORT', 'DESTINATION_AIRPORT']

    def __init__(
        self,
        precomputed_rates: dict | None = None,
        precomputed_magnitude_rates: dict | None = None,
    ):
        self.precomputed_rates = precomputed_rates
        self.precomputed_magnitude_rates = precomputed_magnitude_rates

    def fit(self, X: pd.DataFrame, y) -> 'FlightFeatureEngineer':
        if self.precomputed_rates is not None:
            # Modo precomputed: reutiliza taxas do classificador (IS_DELAYED)
            self.global_rate_    = self.precomputed_rates['global_rate']
            self.rate_maps_      = self.precomputed_rates['rate_maps']
            self.route_rate_map_ = self.precomputed_rates['route_rate_map']
        else:
            # Modo normal: aprende taxas de atraso binário (IS_DELAYED)
            df = X.copy()
            df['__y__'] = np.asarray(y)

            self.global_rate_ = float(df['__y__'].mean())

            self.rate_maps_: dict = {}
            for col in self.GROUP_COLS:
                if col in df.columns:
                    rates = df.groupby(df[col].astype(str))['__y__'].mean()
                    self.rate_maps_[col] = rates.to_dict()

            if 'ORIGIN_AIRPORT' in df.columns and 'DESTINATION_AIRPORT' in df.columns:
                routes = (
                    df['ORIGIN_AIRPORT'].astype(str) + '-' +
                    df['DESTINATION_AIRPORT'].astype(str)
                )
                route_rates = (
                    df.assign(__route__=routes)
                    .groupby('__route__')['__y__']
                    .mean()
                )
                self.route_rate_map_: dict = route_rates.to_dict()
            else:
                self.route_rate_map_ = {}

        # Magnitude rates: precomputed ou vazios (preenchidos via fit_magnitude_rates)
        if self.precomputed_magnitude_rates is not None:
            self.global_avg_delay_    = self.precomputed_magnitude_rates['global_avg_delay']
            self.magnitude_maps_      = self.precomputed_magnitude_rates['magnitude_maps']
            self.route_magnitude_map_ = self.precomputed_magnitude_rates['route_magnitude_map']
        else:
            self.global_avg_delay_    = None
            self.magnitude_maps_      = {}
            self.route_magnitude_map_ = {}

        return self

    def fit_magnitude_rates(self, X: pd.DataFrame, y_raw) -> 'FlightFeatureEngineer':
        """
        Aprende a magnitude média de atraso por entidade.

        Deve ser chamado com X e y dos voos ATRASADOS (ARRIVAL_DELAY > 15),
        antes de exportar via get_magnitude_rates() para o pipeline do regressor.
        """
        df = X.copy()
        df['__y__'] = np.asarray(y_raw)

        self.global_avg_delay_ = float(df['__y__'].mean())

        self.magnitude_maps_: dict = {}
        for col in self.GROUP_COLS:
            if col in df.columns:
                avgs = df.groupby(df[col].astype(str))['__y__'].mean()
                self.magnitude_maps_[col] = avgs.to_dict()

        if 'ORIGIN_AIRPORT' in df.columns and 'DESTINATION_AIRPORT' in df.columns:
            routes = (
                df['ORIGIN_AIRPORT'].astype(str) + '-' +
                df['DESTINATION_AIRPORT'].astype(str)
            )
            route_avgs = (
                df.assign(__route__=routes)
                .groupby('__route__')['__y__']
                .mean()
            )
            self.route_magnitude_map_: dict = route_avgs.to_dict()
        else:
            self.route_magnitude_map_ = {}

        return self

    def get_rates(self) -> dict:
        """Exporta as taxas de probabilidade para reuso (ex: no regressor)."""
        return {
            'global_rate':    self.global_rate_,
            'rate_maps':      self.rate_maps_,
            'route_rate_map': self.route_rate_map_,
        }

    def get_magnitude_rates(self) -> dict:
        """Exporta as taxas de magnitude para reuso no pipeline do regressor."""
        return {
            'global_avg_delay':    self.global_avg_delay_,
            'magnitude_maps':      self.magnitude_maps_,
            'route_magnitude_map': self.route_magnitude_map_,
        }

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Adiciona features derivadas e históricas ao DataFrame."""
        df = X.copy()

        # ── Features derivadas (sem necessidade de fit) ────────────────────
        if 'SCHEDULED_DEPARTURE' in df.columns:
            df['HOUR'] = (df['SCHEDULED_DEPARTURE'].astype(float) // 100).astype(int)

        if 'DAY_OF_WEEK' in df.columns:
            df['IS_WEEKEND'] = (
                df['DAY_OF_WEEK'].astype(str).str.strip().astype(float) >= 6
            ).astype(int)

        # ── Taxas de probabilidade de atraso (lookup com fallback) ─────────
        feat_name_map = {
            'AIRLINE':             'airline_delay_rate',
            'ORIGIN_AIRPORT':      'origin_airport_delay_rate',
            'DESTINATION_AIRPORT': 'destination_airport_delay_rate',
        }
        for col, feat_name in feat_name_map.items():
            if col in df.columns and col in self.rate_maps_:
                df[feat_name] = (
                    df[col].astype(str)
                    .map(self.rate_maps_[col])
                    .fillna(self.global_rate_)
                    .astype(float)
                )

        if (self.route_rate_map_
                and 'ORIGIN_AIRPORT' in df.columns
                and 'DESTINATION_AIRPORT' in df.columns):
            routes = (
                df['ORIGIN_AIRPORT'].astype(str) + '-' +
                df['DESTINATION_AIRPORT'].astype(str)
            )
            df['route_delay_rate'] = (
                routes.map(self.route_rate_map_)
                .fillna(self.global_rate_)
                .astype(float)
            )

        # ── Taxas de magnitude histórica (apenas para o regressor) ─────────
        if self.global_avg_delay_ is not None and self.magnitude_maps_:
            feat_mag_map = {
                'AIRLINE':             'airline_avg_delay',
                'ORIGIN_AIRPORT':      'origin_airport_avg_delay',
                'DESTINATION_AIRPORT': 'destination_airport_avg_delay',
            }
            for col, feat_name in feat_mag_map.items():
                if col in df.columns and col in self.magnitude_maps_:
                    df[feat_name] = (
                        df[col].astype(str)
                        .map(self.magnitude_maps_[col])
                        .fillna(self.global_avg_delay_)
                        .astype(float)
                    )

            if (self.route_magnitude_map_
                    and 'ORIGIN_AIRPORT' in df.columns
                    and 'DESTINATION_AIRPORT' in df.columns):
                routes = (
                    df['ORIGIN_AIRPORT'].astype(str) + '-' +
                    df['DESTINATION_AIRPORT'].astype(str)
                )
                df['route_avg_delay'] = (
                    routes.map(self.route_magnitude_map_)
                    .fillna(self.global_avg_delay_)
                    .astype(float)
                )

        return df
