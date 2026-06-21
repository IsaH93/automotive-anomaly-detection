# 🚗 Automotive Sensor Anomaly Detection

**Unsupervised fault detection on vehicle OBD-II telemetry using Isolation Forest and a sliding-window PCA Autoencoder.**

> *Built on domain knowledge from embedded thermal system R&D in the automotive industry — framing signal combinations that matter to a calibration engineer, not just a data scientist.*

---

## Context & Motivation

During R&D process engineering work in the automotive sector, one recurring pain point stood out: production end-of-line test benches generate thousands of sensor readings per second, but fault triage is still done reactively — technicians review data *after* a DTC (Diagnostic Trouble Code) fires or a vehicle returns from the field.

This project builds a fully automated, **unsupervised** anomaly detection pipeline that can flag faults before they propagate — using only the sensor channels available on any modern vehicle via the OBD-II port.

No labels. No domain rules. No hardcoded thresholds per sensor. Two complementary algorithms that learn what *normal* looks like and raise an alert when the data deviates.

---

## Fault Types Modelled

Five failure modes drawn from real automotive failure mode libraries:

| ID | Fault Type | Affected Channels | Domain Rationale |
|----|-----------|-------------------|-----------------|
| A | **Coolant overheating** (thermostat stuck closed) | `coolant_temp_c`, `oil_temp_c`, `engine_load_pct` | Thermostat failure traps coolant in-block; both coolant and oil temps climb while load increases as cooling degrades |
| B | **Lean misfire** (MAF drift / vacuum leak) | `maf_g_per_s`, `fuel_trim_short_pct`, `fuel_trim_long_pct`, `o2_voltage_v` | Under-reading MAF causes PCM to inject less fuel; STFT/LTFT compensate upward; O2 reads lean |
| C | **Alternator under-voltage** (aging diode bridge) | `battery_voltage_v` | Diode rectifier failure reduces charging output; bus voltage drops below 12.5 V under load |
| D | **O2 sensor heater failure** (stuck lean) | `o2_voltage_v`, `fuel_trim_short_pct` | Cold O2 element stays in resistance mode; ECU reads constant lean signal; trims max out |
| E | **EGR valve stuck open** | `manifold_pressure_kpa`, `engine_load_pct`, `engine_rpm` | Exhaust gas in intake raises MAP and dilutes charge; PCM perceives reduced volumetric efficiency |

---

## Project Structure

```
automotive-anomaly-detection/
├── src/
│   ├── data_generator.py      # Synthetic OBD-II data + fault injection
│   ├── preprocessing.py       # Feature engineering + RobustScaler pipeline
│   ├── isolation_forest.py    # Isolation Forest detector + threshold tuning
│   ├── lstm_autoencoder.py    # Sliding-window PCA autoencoder (sequence-level)
│   ├── visualisation.py       # 8 publication-ready diagnostic plots
│   └── train_evaluate.py      # ⭐ Main pipeline entry point
├── tests/
│   └── test_pipeline.py       # 22 pytest unit tests (all pass ✅)
├── data/
│   ├── obd2_normal.csv        # 8 000 normal telemetry samples (1 Hz)
│   └── obd2_faults.csv        # 400 injected fault samples with labels
├── models/
│   ├── isolation_forest.pkl
│   ├── lstm_autoencoder.pkl
│   ├── preprocessing_pipeline.pkl
│   └── if_threshold.txt
├── reports/figures/           # 8 diagnostic plots (auto-generated)
├── notebooks/                 # EDA and extended analysis (see below)
├── requirements.txt
└── README.md
```

---

## Algorithms

### 1. Isolation Forest (point-level detection)

Liu et al. (2008). Random ensemble of binary trees that *isolate* observations. Anomalous points — sensor readings far from the normal operational manifold — require fewer splits to isolate, yielding a lower mean path length and higher anomaly score.

**Why it works here:**
- Instantaneous faults (alternator failure, O2 sensor freeze) manifest as sudden spikes — exactly what IF excels at on individual samples.
- Scales to 25 engineered features without tuning feature selection.
- 0 hyperparameters that require domain knowledge to set.

**Configuration:**
- `n_estimators = 200` (stable scores at ~4.7 % contamination)
- `contamination = 0.047` (400 / 8400 — realistic production fault rate)
- Threshold tuned by F1 grid search on held-out validation set

### 2. Sliding-Window Autoencoder (sequence-level detection)

A PCA bottleneck (8 components from 750-dimensional flattened windows) learns the low-dimensional manifold of *normal* 30-second telemetry sequences. At inference, reconstruction error is the anomaly score — anomalous windows project poorly onto the normal subspace.

**Why it works here:**
- Thermal drift faults (overheating) develop over minutes — a 30-step window captures the trajectory, not just the snapshot.
- Architecturally equivalent to a linear autoencoder at convergence (Baldi & Hornik, 1989).
- Drop-in replacement `LSTMAutoencoderKeras` using `torch.nn.LSTM` is documented in `notebooks/02_lstm_autoencoder_keras.md`.

---

## Feature Engineering

Raw OBD-II channels alone miss important inter-signal relationships. Seven derived features add physical interpretability:

| Feature | Formula | Interpretation |
|---------|---------|---------------|
| `thermal_gradient` | `coolant_temp − intake_air_temp` | Heat rejection headroom |
| `thermal_oil_delta` | `oil_temp − coolant_temp` | Lubrication stress |
| `fuel_trim_total` | `STFT + LTFT` | Net fuelling correction (lean/rich bias) |
| `specific_load` | `engine_load / RPM` | Torque-band position proxy |
| `electrical_stress` | `load × (14.4 − battery_V)` | Alternator demand index |
| `lambda_deviation` | `\|O2 − 0.45\| / 0.45` | Stoichiometry error |
| `map_load_ratio` | `MAP_kPa / engine_load` | Breathing efficiency |

Rolling statistics (30-sample window) on coolant temp and fuel trim capture **slow drift** faults that point-wise features miss.

---

## Results

| Metric | Isolation Forest | Autoencoder |
|--------|-----------------|-------------|
| Precision | 0.335 | 0.230 |
| **Recall** | **0.550** | **0.930** |
| F1 | 0.416 | 0.369 |
| **ROC-AUC** | **0.898** | **0.936** |
| PR-AUC | 0.335 | 0.517 |

**Interpretation:**
- Isolation Forest is more *precise* — fewer false alarms — making it suitable for dashboard alerts where technician attention is limited.
- The Autoencoder achieves far higher *recall* (93 %) — it catches almost every fault — better suited for data logging / retrospective audit where false positives are acceptable.
- **ROC-AUC > 0.89 for both** on a highly imbalanced dataset (4.7 % positives) confirms both algorithms genuinely separate normal from fault conditions.

---

## Getting Started

### Install

```bash
git clone https://github.com/IsaH93/automotive-anomaly-detection
cd automotive-anomaly-detection
pip install -r requirements.txt
```

### Run the full pipeline

```bash
python src/train_evaluate.py
```

This will:
1. Generate the synthetic OBD-II dataset (if not present)
2. Train both models
3. Print evaluation reports
4. Save all 8 diagnostic plots to `reports/figures/`

Force data regeneration:

```bash
python src/train_evaluate.py --regen-data
```

### Run tests

```bash
pytest tests/ -v
```

---

## Diagnostic Plots

| # | Plot | What it shows |
|---|------|--------------|
| 01 | Sensor Distributions | Normal vs anomaly overlay per channel |
| 02 | Correlation Heatmap | Inter-channel correlations (normal data) |
| 03 | Score Distributions | Anomaly score histograms — both models |
| 04 | ROC & PR Curves | AUC comparison |
| 05 | Fault Breakdown | Score distributions by fault type |
| 06 | Time-Series Spotlight | Coolant overheating fault in real-time |
| 07 | Feature Importance | Top features by anomaly separation power |
| 08 | Confusion Matrices | Side-by-side prediction accuracy |

---

## Extension Roadmap

- [ ] **PyTorch LSTM autoencoder** — `src/lstm_autoencoder_torch.py` with trained weights
- [ ] **SHAP explanations** — per-alert feature attribution for technician reports
- [ ] **Streaming inference** — Kafka consumer → FastAPI alert endpoint
- [ ] **Real dataset** — port to UCI Automotive or OBD-Logger field dataset
- [ ] **Multivariate CUSUM** — statistical process control complement for slow drift

---

## Dataset Notes

The synthetic dataset is generated by `src/data_generator.py` following:
- **SAE J1979** standard OBD-II PID definitions and physical ranges
- **ISO 15765-4** CAN bus timing (1 Hz logging rate, typical aftermarket dongle)
- Drive-cycle envelope: city stop-go + brief highway stretch (~10-min cycle)
- Cold-start warm-up curve: exponential τ = 3 min for coolant and oil

Public real-world OBD-II datasets that this pipeline can be applied to:
- [UCI ML Repository — Automobile Dataset](https://archive.ics.uci.edu/dataset/10/automobile)
- [Kaggle — OBD-II Logger Dataset](https://www.kaggle.com/datasets/vicsuperman/prediction-of-music-genre) *(search "OBD logger")*
- [Open Vehicle Monitoring System (OVMS)](https://www.openvehicles.com/) logs

---

## Dependencies

```
numpy>=1.26
pandas>=2.0
scikit-learn>=1.4
matplotlib>=3.8
seaborn>=0.13
joblib>=1.3
pytest>=8.0
```

---

## Author

**Isa Hasanov** — Process Systems Engineering (TU Dortmund) | Automotive R&D → Data Science & ML Engineering

[GitHub: IsaH93](https://github.com/IsaH93) · [LinkedIn](https://linkedin.com/in/isa-hasanov)
