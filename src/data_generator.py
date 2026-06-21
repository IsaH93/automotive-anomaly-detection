"""
data_generator.py
-----------------
Synthetic OBD-II telemetry data generator for the automotive anomaly detection pipeline.

Generates realistic vehicle sensor readings based on documented OBD-II PID ranges,
then injects controlled fault signatures drawn from real automotive failure modes
encountered in thermal management and HVAC system R&D.

Signal references:
  - SAE J1979 standard PID definitions
  - ISO 15765-4 (CAN bus) timing characteristics
  - Valeo-style thermal loop behavior (coolant/refrigerant interactions)
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng = np.random.default_rng(SEED)

# ── OBD-II channel definitions ──────────────────────────────────────────────
CHANNELS = {
    # Engine
    "engine_rpm":          {"base": 1800, "std": 300,  "unit": "RPM",  "lo": 600,  "hi": 6500},
    "engine_load_pct":     {"base": 35,   "std": 10,   "unit": "%",    "lo": 0,    "hi": 100},
    "throttle_pos_pct":    {"base": 20,   "std": 8,    "unit": "%",    "lo": 0,    "hi": 100},
    # Thermal
    "coolant_temp_c":      {"base": 88,   "std": 3,    "unit": "°C",   "lo": -40,  "hi": 215},
    "intake_air_temp_c":   {"base": 35,   "std": 5,    "unit": "°C",   "lo": -40,  "hi": 66},
    "oil_temp_c":          {"base": 100,  "std": 4,    "unit": "°C",   "lo": -40,  "hi": 150},
    "ambient_temp_c":      {"base": 22,   "std": 2,    "unit": "°C",   "lo": -40,  "hi": 55},
    # Fuel & emissions
    "maf_g_per_s":         {"base": 8.5,  "std": 2.5,  "unit": "g/s",  "lo": 0,    "hi": 655},
    "fuel_trim_short_pct": {"base": 0,    "std": 3,    "unit": "%",    "lo": -25,  "hi": 25},
    "fuel_trim_long_pct":  {"base": 0,    "std": 1.5,  "unit": "%",    "lo": -25,  "hi": 25},
    "o2_voltage_v":        {"base": 0.45, "std": 0.28, "unit": "V",    "lo": 0,    "hi": 1.275},
    # Electrical
    "battery_voltage_v":   {"base": 13.8, "std": 0.3,  "unit": "V",    "lo": 0,    "hi": 16},
    # Speed / load
    "vehicle_speed_kmh":   {"base": 70,   "std": 20,   "unit": "km/h", "lo": 0,    "hi": 255},
    "manifold_pressure_kpa":{"base": 55,  "std": 12,   "unit": "kPa",  "lo": 0,    "hi": 255},
}

N_NORMAL   = 8_000   # normal operating samples
N_ANOMALY  = 400     # injected fault samples
FREQ_HZ    = 1       # 1 Hz logging (typical OBD-II dongle rate)


def _correlated_normal_block(n: int) -> pd.DataFrame:
    """
    Generate n normal samples with physically plausible inter-channel correlations.
    Engine load, RPM, MAF, throttle, and manifold pressure are tightly coupled in reality.
    """
    t = np.arange(n) / FREQ_HZ                     # seconds

    # Drive-cycle envelope: city stop-go + brief highway stretch
    drive_envelope = (
        0.5
        + 0.3 * np.sin(2 * np.pi * t / 600)        # ~10-min city cycle
        + 0.15 * np.sin(2 * np.pi * t / 90)         # short acceleration bursts
        + 0.05 * rng.standard_normal(n)
    ).clip(0, 1)

    rpm      = 600 + drive_envelope * 2800 + rng.normal(0, 120, n)
    load     = drive_envelope * 60 + rng.normal(0, 8, n)
    throttle = drive_envelope * 45 + rng.normal(0, 5, n)
    speed    = drive_envelope * 130 + rng.normal(0, 10, n)
    maf      = 1.5 + load * 0.18 + rng.normal(0, 1.0, n)
    map_kpa  = 100 - load * 0.55 + rng.normal(0, 5, n)

    # Thermal warm-up curve (first ~5 min cold start)
    warmup = 1 - np.exp(-t / 180)
    coolant = 60 + warmup * 28 + rng.normal(0, 2, n)
    oil_t   = 55 + warmup * 48 + rng.normal(0, 2.5, n)
    iat     = 35 + rng.normal(0, 4, n)
    ambient = 22 + rng.normal(0, 1.5, n)

    # O2 sensor oscillation (closed-loop lambda control)
    o2 = 0.45 + 0.3 * np.sign(np.sin(2 * np.pi * t / 3)) + rng.normal(0, 0.05, n)

    fuel_short = rng.normal(0, 2.5, n)
    fuel_long  = rng.normal(0, 1.2, n)
    batt       = 13.8 + rng.normal(0, 0.25, n)

    df = pd.DataFrame({
        "engine_rpm":           rpm.clip(600, 6500),
        "engine_load_pct":      load.clip(0, 100),
        "throttle_pos_pct":     throttle.clip(0, 100),
        "coolant_temp_c":       coolant.clip(60, 120),
        "intake_air_temp_c":    iat.clip(10, 60),
        "oil_temp_c":           oil_t.clip(55, 140),
        "ambient_temp_c":       ambient.clip(15, 35),
        "maf_g_per_s":          maf.clip(0.5, 30),
        "fuel_trim_short_pct":  fuel_short.clip(-20, 20),
        "fuel_trim_long_pct":   fuel_long.clip(-15, 15),
        "o2_voltage_v":         o2.clip(0, 1.275),
        "battery_voltage_v":    batt.clip(12, 15),
        "vehicle_speed_kmh":    speed.clip(0, 180),
        "manifold_pressure_kpa": map_kpa.clip(20, 100),
    })
    return df


def _inject_faults(df_normal: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Inject 5 distinct fault signatures (80 samples each) inspired by real automotive
    failure modes documented in thermal / HVAC system development.

    Fault types:
      A – Coolant overheating (thermostat stuck closed)
      B – Lean misfire (MAF sensor drift / vacuum leak)
      C – Alternator under-voltage (aging diode bridge)
      D – O2 sensor heater failure (sensor stuck lean)
      E – EGR valve stuck open (MAP / load anomaly)
    """
    faults = []
    labels = []
    n_each = N_ANOMALY // 5
    feat   = df_normal.columns.tolist()

    # Sample realistic "background" rows to perturb
    base_idx = rng.choice(len(df_normal), size=N_ANOMALY, replace=False)
    base     = df_normal.iloc[base_idx].copy().reset_index(drop=True)

    # ── Fault A: Coolant overheating ──────────────────────────────────────
    fa = base.iloc[:n_each].copy()
    fa["coolant_temp_c"]  += rng.uniform(30, 70, n_each)   # 118–185 °C range
    fa["oil_temp_c"]      += rng.uniform(10, 25, n_each)
    fa["engine_load_pct"] += rng.uniform(5, 15, n_each)
    faults.append(fa); labels.extend(["overheating"] * n_each)

    # ── Fault B: Lean misfire / MAF drift ────────────────────────────────
    fb = base.iloc[n_each:2*n_each].copy()
    fb["maf_g_per_s"]         -= rng.uniform(3, 6, n_each)    # under-reading
    fb["fuel_trim_short_pct"] += rng.uniform(15, 25, n_each)  # PCM compensating
    fb["fuel_trim_long_pct"]  += rng.uniform(10, 20, n_each)
    fb["o2_voltage_v"]        -= rng.uniform(0.2, 0.4, n_each)
    faults.append(fb); labels.extend(["lean_misfire"] * n_each)

    # ── Fault C: Alternator under-voltage ─────────────────────────────────
    fc = base.iloc[2*n_each:3*n_each].copy()
    fc["battery_voltage_v"] -= rng.uniform(1.5, 3.5, n_each)  # 10.3–12.3 V
    faults.append(fc); labels.extend(["low_voltage"] * n_each)

    # ── Fault D: O2 sensor heater failure (stuck lean) ────────────────────
    fd = base.iloc[3*n_each:4*n_each].copy()
    fd["o2_voltage_v"]        = rng.uniform(0.05, 0.15, n_each)  # stuck low
    fd["fuel_trim_short_pct"] += rng.uniform(8, 18, n_each)
    faults.append(fd); labels.extend(["o2_sensor_fault"] * n_each)

    # ── Fault E: EGR valve stuck open ─────────────────────────────────────
    fe = base.iloc[4*n_each:].copy()
    fe["manifold_pressure_kpa"] += rng.uniform(15, 30, n_each)
    fe["engine_load_pct"]       -= rng.uniform(5, 12, n_each)
    fe["engine_rpm"]            -= rng.uniform(100, 300, n_each)
    faults.append(fe); labels.extend(["egr_stuck_open"] * n_each)

    fault_df = pd.concat(faults, ignore_index=True)
    # Clip to physical limits
    for col, meta in CHANNELS.items():
        if col in fault_df.columns:
            fault_df[col] = fault_df[col].clip(meta["lo"], meta["hi"])

    return fault_df, pd.Series(labels, name="fault_type")


def generate_dataset(save_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build and persist two CSVs:
      • obd2_normal.csv  – 8 000 clean samples with timestamps
      • obd2_faults.csv  – 400 injected fault samples with fault labels
    Returns (df_normal, df_faults).
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    print(f"[data_generator] Generating {N_NORMAL} normal samples …")
    df_normal = _correlated_normal_block(N_NORMAL)
    df_normal.insert(0, "timestamp_s", np.arange(N_NORMAL))
    df_normal["label"] = "normal"

    print(f"[data_generator] Injecting {N_ANOMALY} fault samples …")
    df_fault_raw, fault_types = _inject_faults(df_normal.drop(columns=["timestamp_s", "label"]))
    df_faults = df_fault_raw.copy()
    df_faults.insert(0, "timestamp_s", np.arange(N_ANOMALY))
    df_faults["label"]      = "anomaly"
    df_faults["fault_type"] = fault_types.values

    normal_path = Path(save_dir) / "obd2_normal.csv"
    faults_path = Path(save_dir) / "obd2_faults.csv"
    df_normal.to_csv(normal_path, index=False)
    df_faults.to_csv(faults_path, index=False)
    print(f"[data_generator] Saved → {normal_path}  ({len(df_normal)} rows)")
    print(f"[data_generator] Saved → {faults_path} ({len(df_faults)} rows)")

    return df_normal, df_faults


if __name__ == "__main__":
    generate_dataset()
