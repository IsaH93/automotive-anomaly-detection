"""
preprocessing.py
----------------
Feature engineering and preprocessing for OBD-II telemetry streams.

Builds derived features grounded in automotive thermodynamics and powertrain
physics — the same signal combinations a calibration engineer would inspect
on a thermal test bench.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
import joblib
from pathlib import Path


# ── Domain-specific feature engineering ────────────────────────────────────

class AutomotiveFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Derive physics-grounded interaction features from raw OBD-II channels.

    Derived signals:
      thermal_gradient      : coolant – intake air temp  (heat rejection capacity)
      thermal_oil_delta     : oil – coolant delta         (lubrication stress indicator)
      fuel_trim_total       : STFT + LTFT                 (net fuelling correction)
      volumetric_eff_proxy  : MAF / (RPM * displacement proxy)
      specific_load         : engine_load / RPM           (torque-band position)
      electrical_stress     : load * (14.4 – battery_V)   (alternator demand index)
      lambda_deviation      : |o2 – 0.45| / 0.45          (stoichiometry error)
    Plus rolling statistics (window=30 s) on coolant_temp, battery_voltage,
    and fuel_trim_total to capture slow drift faults.
    """

    def __init__(self, window: int = 30):
        self.window = window

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # ── Interaction features ──────────────────────────────────────────
        df["thermal_gradient"]     = df["coolant_temp_c"] - df["intake_air_temp_c"]
        df["thermal_oil_delta"]    = df["oil_temp_c"] - df["coolant_temp_c"]
        df["fuel_trim_total"]      = df["fuel_trim_short_pct"] + df["fuel_trim_long_pct"]
        df["specific_load"]        = df["engine_load_pct"] / (df["engine_rpm"].clip(lower=1))
        df["electrical_stress"]    = (
            df["engine_load_pct"] * (14.4 - df["battery_voltage_v"]).clip(lower=0)
        )
        df["lambda_deviation"]     = (df["o2_voltage_v"] - 0.45).abs() / 0.45
        df["map_load_ratio"]       = df["manifold_pressure_kpa"] / df["engine_load_pct"].clip(lower=1)

        # ── Rolling statistics (drift detection) ─────────────────────────
        for col, stat in [
            ("coolant_temp_c",    "mean"),
            ("coolant_temp_c",    "std"),
            ("battery_voltage_v", "mean"),
            ("fuel_trim_total",   "std"),
        ]:
            new_name = f"{col}_roll{self.window}_{stat}"
            # std requires min_periods=2 to be defined; fill NaNs with 0
            min_p = 2 if stat == "std" else 1
            rolled = df[col].rolling(window=self.window, min_periods=min_p)
            df[new_name] = getattr(rolled, stat)().fillna(0.0)

        return df.fillna(0.0)   # catch any remaining NaN from edge rows


def load_and_merge(data_dir: str = "data") -> pd.DataFrame:
    """Load normal + fault CSVs, merge, and return a single labelled DataFrame."""
    normal = pd.read_csv(Path(data_dir) / "obd2_normal.csv")
    faults = pd.read_csv(Path(data_dir) / "obd2_faults.csv")

    # Align columns (fault CSV has extra 'fault_type')
    normal["fault_type"] = "none"
    combined = pd.concat([normal, faults], ignore_index=True)
    return combined


def build_preprocessing_pipeline(window: int = 30) -> Pipeline:
    """Return an sklearn Pipeline: feature engineering → robust scaling."""
    return Pipeline([
        ("engineer",  AutomotiveFeatureEngineer(window=window)),
        ("scaler",    RobustScaler()),            # robust to outliers by design
    ])


RAW_FEATURE_COLS = [
    "engine_rpm", "engine_load_pct", "throttle_pos_pct",
    "coolant_temp_c", "intake_air_temp_c", "oil_temp_c", "ambient_temp_c",
    "maf_g_per_s", "fuel_trim_short_pct", "fuel_trim_long_pct",
    "o2_voltage_v", "battery_voltage_v", "vehicle_speed_kmh",
    "manifold_pressure_kpa",
]


def prepare_features(
    df: pd.DataFrame,
    pipeline: Pipeline,
    fit: bool = False,
) -> np.ndarray:
    """
    Apply feature engineering + scaling to the raw dataframe.
    
    Parameters
    ----------
    df       : DataFrame with raw OBD-II channels
    pipeline : sklearn Pipeline (AutomotiveFeatureEngineer + RobustScaler)
    fit      : if True, fit_transform; else transform only
    
    Returns
    -------
    X : scaled numpy array ready for anomaly detectors
    """
    X_raw = df[RAW_FEATURE_COLS].copy()
    if fit:
        return pipeline.fit_transform(X_raw)
    return pipeline.transform(X_raw)


def save_pipeline(pipeline: Pipeline, path: str = "models/preprocessing_pipeline.pkl"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    print(f"[preprocessing] Pipeline saved → {path}")


def load_pipeline(path: str = "models/preprocessing_pipeline.pkl") -> Pipeline:
    return joblib.load(path)


if __name__ == "__main__":
    from data_generator import generate_dataset
    generate_dataset()
    df = load_and_merge()
    print(f"[preprocessing] Total rows: {len(df)} | Anomaly fraction: {(df['label']=='anomaly').mean():.2%}")
    pipeline = build_preprocessing_pipeline()
    X = prepare_features(df, pipeline, fit=True)
    print(f"[preprocessing] Feature matrix shape: {X.shape}")
    save_pipeline(pipeline)
