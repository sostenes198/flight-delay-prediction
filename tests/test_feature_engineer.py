import pandas as pd
import pytest

from api.feature_engineer import FlightFeatureEngineer


@pytest.fixture
def train_df():
    return pd.DataFrame({
        "AIRLINE": ["AA", "AA", "DL", "DL"],
        "ORIGIN_AIRPORT": ["ATL", "ATL", "JFK", "JFK"],
        "DESTINATION_AIRPORT": ["JFK", "JFK", "ATL", "ATL"],
        "SCHEDULED_DEPARTURE": [630, 1445, 2210, 900],
        "DAY_OF_WEEK": ["1", "6", "7", "3"],
    })


Y = [1, 1, 0, 0]


def test_fit_learns_delay_rates(train_df):
    fe = FlightFeatureEngineer().fit(train_df, Y)
    assert fe.global_rate_ == pytest.approx(0.5)
    assert fe.rate_maps_["AIRLINE"] == {"AA": 1.0, "DL": 0.0}
    assert fe.route_rate_map_ == {"ATL-JFK": 1.0, "JFK-ATL": 0.0}


def test_transform_adds_derived_and_rate_features(train_df):
    fe = FlightFeatureEngineer().fit(train_df, Y)
    out = fe.transform(train_df)
    assert out["HOUR"].tolist() == [6, 14, 22, 9]
    assert out["IS_WEEKEND"].tolist() == [0, 1, 1, 0]
    assert out["airline_delay_rate"].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert out["route_delay_rate"].tolist() == [1.0, 1.0, 0.0, 0.0]


def test_unseen_categories_fall_back_to_global_rate(train_df):
    fe = FlightFeatureEngineer().fit(train_df, Y)
    new = pd.DataFrame({
        "AIRLINE": ["ZZ"], "ORIGIN_AIRPORT": ["XXX"], "DESTINATION_AIRPORT": ["YYY"],
        "SCHEDULED_DEPARTURE": [1200], "DAY_OF_WEEK": ["2"],
    })
    out = fe.transform(new)
    assert out["airline_delay_rate"].iloc[0] == pytest.approx(fe.global_rate_)
    assert out["route_delay_rate"].iloc[0] == pytest.approx(fe.global_rate_)


def test_transform_does_not_mutate_input(train_df):
    fe = FlightFeatureEngineer().fit(train_df, Y)
    before = train_df.copy()
    fe.transform(train_df)
    pd.testing.assert_frame_equal(train_df, before)


def test_magnitude_rates_are_used_when_fitted(train_df):
    fe = FlightFeatureEngineer().fit(train_df, Y)
    fe.fit_magnitude_rates(train_df, [30, 50, 20, 40])
    out = fe.transform(train_df)
    assert fe.global_avg_delay_ == pytest.approx(35.0)
    assert out["airline_avg_delay"].tolist() == [40.0, 40.0, 30.0, 30.0]
    assert "route_avg_delay" in out.columns


def test_precomputed_rates_are_reused(train_df):
    source = FlightFeatureEngineer().fit(train_df, Y)
    source.fit_magnitude_rates(train_df, [30, 50, 20, 40])
    reused = FlightFeatureEngineer(
        precomputed_rates=source.get_rates(),
        precomputed_magnitude_rates=source.get_magnitude_rates(),
    ).fit(train_df, None)
    pd.testing.assert_frame_equal(reused.transform(train_df), source.transform(train_df))
