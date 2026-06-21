"""
train_evaluate.py
-----------------
Main pipeline entry point.

Workflow:
  1. Generate (or load) synthetic OBD-II telemetry dataset
  2. Feature engineering + robust scaling
  3. Train Isolation Forest (unsupervised on normal data only)
  4. Fit LSTM Autoencoder threshold (reconstruction error on normal data)
  5. Evaluate both models on the combined labelled holdout
  6. Generate all diagnostic plots
  7. Save models + pipeline artefacts

Usage:
  python src/train_evaluate.py [--regen-data]
"""

import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Resolve local imports regardless of working directory
sys.path.insert(0, str(Path(__file__).parent))

from data_generator   import generate_dataset
from preprocessing    import (
    load_and_merge, build_preprocessing_pipeline,
    prepare_features, save_pipeline, RAW_FEATURE_COLS,
    AutomotiveFeatureEngineer,
)
from isolation_forest import (
    train_isolation_forest, get_anomaly_scores, predict,
    evaluate, find_optimal_threshold, save_model,
    save_threshold, load_model,
)
from lstm_autoencoder import LSTMAutoencoder
from visualisation    import (
    plot_sensor_distributions, plot_correlation_heatmap,
    plot_score_distributions, plot_roc_pr, plot_fault_breakdown,
    plot_time_series_spotlight, plot_feature_importance,
    plot_confusion_matrices,
)


def main(regen_data: bool = False):
    print("\n" + "=" * 60)
    print("  Automotive Sensor Anomaly Detection Pipeline")
    print("=" * 60 + "\n")

    # ── 1. Data ──────────────────────────────────────────────────────────
    normal_csv = Path("data/obd2_normal.csv")
    if regen_data or not normal_csv.exists():
        print("[pipeline] Generating synthetic OBD-II dataset …")
        generate_dataset(save_dir="data")
    else:
        print("[pipeline] Loading existing dataset …")

    df = load_and_merge(data_dir="data")
    print(f"[pipeline] Dataset: {len(df)} rows | "
          f"Normal: {(df['label']=='normal').sum()} | "
          f"Anomaly: {(df['label']=='anomaly').sum()}\n")

    # ── 2. Feature engineering ───────────────────────────────────────────
    print("[pipeline] Building preprocessing pipeline …")
    pipeline = build_preprocessing_pipeline(window=30)

    # Unsupervised split: train on NORMAL only, evaluate on everything
    df_normal = df[df["label"] == "normal"].reset_index(drop=True)
    df_anom   = df[df["label"] == "anomaly"].reset_index(drop=True)

    # Hold out 20% of normal as validation
    df_train, df_val_norm = train_test_split(df_normal, test_size=0.20, random_state=42)

    X_train   = prepare_features(df_train,    pipeline, fit=True)
    X_val_n   = prepare_features(df_val_norm, pipeline, fit=False)
    X_anom    = prepare_features(df_anom,     pipeline, fit=False)

    # Full combined set for evaluation
    X_all     = prepare_features(df,          pipeline, fit=False)
    y_all     = (df["label"] == "anomaly").astype(int).values

    # Feature names after engineering
    feat_engineer = AutomotiveFeatureEngineer(window=30)
    df_sample_transformed = feat_engineer.fit_transform(df[RAW_FEATURE_COLS].head(1))
    feature_names = df_sample_transformed.columns.tolist()

    save_pipeline(pipeline)

    # ── 3. Isolation Forest ──────────────────────────────────────────────
    print("\n[pipeline] ── Isolation Forest ──────────────────────────────")
    if_model = train_isolation_forest(X_train)

    if_scores_all  = get_anomaly_scores(if_model, X_all)
    if_scores_val  = get_anomaly_scores(if_model, X_val_n)
    if_scores_anom = get_anomaly_scores(if_model, X_anom)

    # Tune threshold on validation (combines val normal + all anomaly)
    X_val_for_thresh = np.vstack([X_val_n, X_anom])
    y_val_for_thresh = np.array([0]*len(X_val_n) + [1]*len(X_anom))
    scores_val_thresh = get_anomaly_scores(if_model, X_val_for_thresh)
    if_thresh = find_optimal_threshold(scores_val_thresh, y_val_for_thresh, metric="f1")

    if_preds_all = predict(if_model, X_all, threshold=if_thresh)
    if_metrics   = evaluate(y_all, if_preds_all, if_scores_all, label="Isolation Forest")

    save_model(if_model)
    save_threshold(if_thresh)

    # ── 4. LSTM Autoencoder ──────────────────────────────────────────────
    print("\n[pipeline] ── LSTM Autoencoder ───────────────────────────────")
    n_features = X_train.shape[1]
    lstm_ae = LSTMAutoencoder(
        seq_len    = 30,
        n_features = n_features,
        latent_dim = 8,
    )
    lstm_ae.fit(X_train, percentile=95.0)

    lstm_scores_all  = lstm_ae.anomaly_scores(X_all)
    lstm_scores_anom = lstm_ae.anomaly_scores(X_anom)
    lstm_preds_all   = lstm_ae.predict(X_all)

    lstm_metrics = evaluate(y_all, lstm_preds_all, lstm_scores_all, label="LSTM Autoencoder")
    lstm_ae.save()

    # ── 5. Summary table ─────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  Model Comparison Summary")
    print("=" * 55)
    header = f"{'Metric':<18} {'Isolation Forest':>18} {'LSTM Autoencoder':>18}"
    print(header)
    print("-" * 55)
    for key in ["precision", "recall", "f1", "roc_auc", "pr_auc"]:
        print(f"  {key:<16} {if_metrics[key]:>18.4f} {lstm_metrics[key]:>18.4f}")
    print("=" * 55)

    # ── 6. Visualisations ────────────────────────────────────────────────
    print("\n[pipeline] Generating visualisations …")

    plot_sensor_distributions(df, RAW_FEATURE_COLS)
    plot_correlation_heatmap(df_normal, RAW_FEATURE_COLS)
    plot_score_distributions(
        y_all, if_scores_all, lstm_scores_all,
        if_thresh, lstm_ae.threshold_,
    )
    plot_roc_pr(y_all, if_scores_all, lstm_scores_all)
    plot_fault_breakdown(df_anom, if_scores_anom, lstm_scores_anom)
    plot_time_series_spotlight(df, if_scores_all)
    plot_feature_importance(feature_names, if_scores_all, X_all, y_all, top_n=12)
    plot_confusion_matrices(y_all, if_preds_all, lstm_preds_all)

    print("\n[pipeline] ✓ Pipeline complete. All artefacts saved.\n")

    return {
        "if_metrics":   if_metrics,
        "lstm_metrics": lstm_metrics,
        "if_model":     if_model,
        "lstm_ae":      lstm_ae,
        "pipeline":     pipeline,
        "df":           df,
        "X_all":        X_all,
        "y_all":        y_all,
        "feature_names": feature_names,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automotive Anomaly Detection Pipeline")
    parser.add_argument("--regen-data", action="store_true",
                        help="Force regeneration of synthetic dataset")
    args = parser.parse_args()
    main(regen_data=args.regen_data)
