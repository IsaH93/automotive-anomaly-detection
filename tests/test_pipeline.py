"""
test_pipeline.py
----------------
Unit tests for the automotive anomaly detection pipeline.

Run with:  pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
import pytest

from data_generator   import generate_dataset, N_NORMAL, N_ANOMALY, CHANNELS
from preprocessing    import (
    AutomotiveFeatureEngineer, build_preprocessing_pipeline,
    prepare_features, RAW_FEATURE_COLS,
)
from isolation_forest import (
    train_isolation_forest, get_anomaly_scores, predict, find_optimal_threshold
)
from lstm_autoencoder import LSTMAutoencoder


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def sample_normal_df():
    """Small normal DataFrame for fast unit tests."""
    rng = np.random.default_rng(0)
    data = {col: rng.uniform(meta["lo"] * 0.8 + meta["hi"] * 0.2,
                             meta["lo"] * 0.2 + meta["hi"] * 0.8, 200)
            for col, meta in CHANNELS.items()}
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    df_n, df_f = generate_dataset(save_dir=str(tmp))
    return df_n, df_f, tmp


# ── Data generator tests ──────────────────────────────────────────────────────

class TestDataGenerator:

    def test_normal_shape(self, small_dataset):
        df_n, _, _ = small_dataset
        assert len(df_n) == N_NORMAL
        assert set(CHANNELS.keys()).issubset(df_n.columns)

    def test_fault_shape(self, small_dataset):
        _, df_f, _ = small_dataset
        assert len(df_f) == N_ANOMALY

    def test_fault_types(self, small_dataset):
        _, df_f, _ = small_dataset
        expected = {"overheating", "lean_misfire", "low_voltage", "o2_sensor_fault", "egr_stuck_open"}
        assert set(df_f["fault_type"].unique()) == expected

    def test_physical_bounds(self, small_dataset):
        df_n, df_f, _ = small_dataset
        for col, meta in CHANNELS.items():
            assert df_n[col].min() >= meta["lo"] - 1e-6, f"{col} below physical minimum"
            assert df_n[col].max() <= meta["hi"] + 1e-6, f"{col} above physical maximum"

    def test_csv_files_exist(self, small_dataset):
        _, _, tmp = small_dataset
        assert (tmp / "obd2_normal.csv").exists()
        assert (tmp / "obd2_faults.csv").exists()


# ── Preprocessing tests ───────────────────────────────────────────────────────

class TestPreprocessing:

    def test_feature_engineer_output_columns(self, sample_normal_df):
        eng = AutomotiveFeatureEngineer(window=5)
        out = eng.fit_transform(sample_normal_df)
        expected_derived = [
            "thermal_gradient", "thermal_oil_delta", "fuel_trim_total",
            "specific_load", "electrical_stress", "lambda_deviation",
            "map_load_ratio",
        ]
        for col in expected_derived:
            assert col in out.columns, f"Missing derived feature: {col}"

    def test_no_nans_after_engineering(self, sample_normal_df):
        eng = AutomotiveFeatureEngineer(window=5)
        out = eng.fit_transform(sample_normal_df)
        assert not out.isnull().any().any(), "NaN values in engineered features"

    def test_pipeline_output_shape(self, sample_normal_df):
        pipeline = build_preprocessing_pipeline(window=5)
        X = prepare_features(sample_normal_df, pipeline, fit=True)
        assert X.shape[0] == len(sample_normal_df)
        assert X.shape[1] > len(RAW_FEATURE_COLS)   # derived features added

    def test_pipeline_no_nans(self, sample_normal_df):
        pipeline = build_preprocessing_pipeline(window=5)
        X = prepare_features(sample_normal_df, pipeline, fit=True)
        assert not np.isnan(X).any()

    def test_scaler_zero_mean(self, sample_normal_df):
        """RobustScaler output centred near zero on large clean data."""
        pipeline = build_preprocessing_pipeline(window=5)
        X = prepare_features(sample_normal_df, pipeline, fit=True)
        assert abs(np.median(X)) < 2.0   # loose bound (robust scaler uses median)


# ── Isolation Forest tests ────────────────────────────────────────────────────

class TestIsolationForest:

    @pytest.fixture(scope="class")
    def trained_if(self, sample_normal_df):
        pipeline = build_preprocessing_pipeline(window=5)
        X = prepare_features(sample_normal_df, pipeline, fit=True)
        model = train_isolation_forest(X, contamination=0.05, n_estimators=50)
        return model, X

    def test_training_completes(self, trained_if):
        model, _ = trained_if
        assert hasattr(model, "estimators_")

    def test_score_shape(self, trained_if):
        model, X = trained_if
        scores = get_anomaly_scores(model, X)
        assert scores.shape == (len(X),)

    def test_scores_finite(self, trained_if):
        model, X = trained_if
        scores = get_anomaly_scores(model, X)
        assert np.isfinite(scores).all()

    def test_predict_binary(self, trained_if):
        model, X = trained_if
        preds = predict(model, X)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_anomaly_scores_higher_for_outliers(self):
        """Manually crafted extreme outlier should score higher than inlier."""
        rng = np.random.default_rng(1)
        X_normal  = rng.normal(0, 1, (500, 10))
        X_outlier = rng.normal(10, 0.1, (10, 10))   # far from normal cluster
        model = train_isolation_forest(X_normal, contamination=0.05, n_estimators=100)
        s_normal  = get_anomaly_scores(model, X_normal).mean()
        s_outlier = get_anomaly_scores(model, X_outlier).mean()
        assert s_outlier > s_normal


# ── LSTM Autoencoder tests ────────────────────────────────────────────────────

class TestLSTMAutoencoder:

    @pytest.fixture(scope="class")
    def fitted_ae(self):
        rng = np.random.default_rng(42)
        X_normal = rng.normal(0, 1, (300, 10))
        ae = LSTMAutoencoder(seq_len=10, n_features=10, latent_dim=3)
        ae.fit(X_normal, percentile=90.0)
        return ae, X_normal

    def test_fit_sets_threshold(self, fitted_ae):
        ae, _ = fitted_ae
        assert ae.threshold_ is not None
        assert ae.threshold_ > 0

    def test_anomaly_scores_shape(self, fitted_ae):
        ae, X = fitted_ae
        scores = ae.anomaly_scores(X)
        assert len(scores) == len(X)

    def test_anomaly_scores_finite(self, fitted_ae):
        ae, X = fitted_ae
        scores = ae.anomaly_scores(X)
        assert np.isfinite(scores).all()

    def test_predict_binary(self, fitted_ae):
        ae, X = fitted_ae
        preds = ae.predict(X)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_high_error_on_outliers(self, fitted_ae):
        ae, X_normal = fitted_ae
        rng = np.random.default_rng(99)
        X_outlier = rng.normal(50, 1, (100, 10))   # far from training distribution
        s_normal  = ae.anomaly_scores(X_normal).mean()
        s_outlier = ae.anomaly_scores(X_outlier).mean()
        assert s_outlier > s_normal

    def test_predict_without_fit_raises(self):
        ae = LSTMAutoencoder(seq_len=10, n_features=5, latent_dim=3)
        with pytest.raises(RuntimeError, match="fit"):
            ae.predict(np.zeros((50, 5)))

    def test_short_sequence_raises(self, fitted_ae):
        ae, _ = fitted_ae
        # Only 5 rows but seq_len=10 → should raise
        with pytest.raises(ValueError):
            ae.anomaly_scores(np.zeros((5, 10)))
