"""
visualisation.py
----------------
Publication-ready diagnostic plots for the automotive anomaly detection pipeline.

Plot inventory:
  1. EDA — sensor distributions (normal vs anomaly overlay)
  2. Correlation heatmap of raw OBD-II channels
  3. Anomaly score distributions (IF and LSTM-AE, side-by-side)
  4. ROC and Precision-Recall curves (both models)
  5. Fault-type breakdown — anomaly scores by fault category
  6. Time-series spotlight — coolant overheating fault example
  7. Feature importance (IF mean anomaly score per feature)
  8. Confusion matrix comparison
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from pathlib import Path

# ── Style tokens ────────────────────────────────────────────────────────────
PALETTE = {
    "normal":    "#4C9EEB",   # steel blue
    "anomaly":   "#E8584D",   # signal red
    "if":        "#F4A62A",   # amber
    "lstm":      "#6C5CE7",   # violet
    "bg":        "#0D1117",   # near-black
    "surface":   "#161B22",   # card surface
    "grid":      "#21262D",
    "text":      "#C9D1D9",
    "accent":    "#58A6FF",
}

plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["surface"],
    "axes.edgecolor":    PALETTE["grid"],
    "axes.labelcolor":   PALETTE["text"],
    "axes.titlecolor":   PALETTE["text"],
    "xtick.color":       PALETTE["text"],
    "ytick.color":       PALETTE["text"],
    "grid.color":        PALETTE["grid"],
    "text.color":        PALETTE["text"],
    "legend.facecolor":  PALETTE["surface"],
    "legend.edgecolor":  PALETTE["grid"],
    "font.family":       "DejaVu Sans",
    "font.size":         10,
})

FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _save(name: str):
    path = FIG_DIR / name
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"[viz] Saved → {path}")


# ── 1. Sensor distribution overview ─────────────────────────────────────────

def plot_sensor_distributions(df: pd.DataFrame, channels: list[str], n_cols: int = 4):
    n_rows = (len(channels) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows))
    fig.suptitle("OBD-II Channel Distributions — Normal vs Anomaly",
                 fontsize=14, color=PALETTE["accent"], y=1.01)

    for ax, col in zip(axes.flat, channels):
        normal  = df.loc[df["label"] == "normal",  col].dropna()
        anomaly = df.loc[df["label"] == "anomaly", col].dropna()
        ax.hist(normal,  bins=50, alpha=0.6, color=PALETTE["normal"],  label="Normal",  density=True)
        ax.hist(anomaly, bins=30, alpha=0.7, color=PALETTE["anomaly"], label="Anomaly", density=True)
        ax.set_title(col.replace("_", " "), fontsize=9)
        ax.set_xlabel("Value", fontsize=8)
        ax.set_ylabel("Density", fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.4)

    for ax in axes.flat[len(channels):]:
        ax.set_visible(False)

    plt.tight_layout()
    _save("01_sensor_distributions.png")


# ── 2. Correlation heatmap ───────────────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame, channels: list[str]):
    fig, ax = plt.subplots(figsize=(12, 9))
    corr = df[channels].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, ax=ax,
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        annot=True, fmt=".2f", annot_kws={"size": 7},
        linewidths=0.5, linecolor=PALETTE["bg"],
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("OBD-II Channel Correlation Matrix (Normal Data)",
                 fontsize=13, color=PALETTE["accent"], pad=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    plt.tight_layout()
    _save("02_correlation_heatmap.png")


# ── 3. Anomaly score distributions ──────────────────────────────────────────

def plot_score_distributions(
    y_true: np.ndarray,
    if_scores: np.ndarray,
    lstm_scores: np.ndarray,
    if_thresh: float,
    lstm_thresh: float,
):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Anomaly Score Distributions", fontsize=14, color=PALETTE["accent"])

    for ax, scores, thresh, name, color in [
        (axes[0], if_scores,   if_thresh,   "Isolation Forest", PALETTE["if"]),
        (axes[1], lstm_scores, lstm_thresh, "LSTM Autoencoder", PALETTE["lstm"]),
    ]:
        for label_val, lbl_name, c in [
            (0, "Normal",  PALETTE["normal"]),
            (1, "Anomaly", PALETTE["anomaly"]),
        ]:
            mask = y_true == label_val
            ax.hist(scores[mask], bins=60, alpha=0.65, color=c, label=lbl_name, density=True)
        ax.axvline(thresh, color="white", lw=1.5, ls="--", label=f"Threshold = {thresh:.3f}")
        ax.set_title(name, fontsize=12, color=color)
        ax.set_xlabel("Anomaly Score", fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.4)

    plt.tight_layout()
    _save("03_score_distributions.png")


# ── 4. ROC + PR curves ───────────────────────────────────────────────────────

def plot_roc_pr(
    y_true: np.ndarray,
    if_scores: np.ndarray,
    lstm_scores: np.ndarray,
):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Model Performance — ROC & Precision-Recall", fontsize=14, color=PALETTE["accent"])

    for scores, name, color in [
        (if_scores,   "Isolation Forest", PALETTE["if"]),
        (lstm_scores, "LSTM Autoencoder", PALETTE["lstm"]),
    ]:
        # ROC
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc     = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={roc_auc:.3f})")
        # PR
        prec, rec, _ = precision_recall_curve(y_true, scores)
        pr_auc        = auc(rec, prec)
        axes[1].plot(rec, prec, color=color, lw=2, label=f"{name} (AUC={pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], "w--", lw=1, alpha=0.4)
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve"); axes[0].legend()

    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve"); axes[1].legend()

    for ax in axes:
        ax.grid(alpha=0.3); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.05)

    plt.tight_layout()
    _save("04_roc_pr_curves.png")


# ── 5. Fault-type score breakdown ────────────────────────────────────────────

def plot_fault_breakdown(
    df_faults: pd.DataFrame,
    if_scores_faults: np.ndarray,
    lstm_scores_faults: np.ndarray,
):
    fault_types = df_faults["fault_type"].values
    unique_faults = sorted(set(fault_types))
    fault_labels = {
        "overheating":    "Coolant\nOverheating",
        "lean_misfire":   "Lean\nMisfire",
        "low_voltage":    "Low\nVoltage",
        "o2_sensor_fault":"O₂ Sensor\nFault",
        "egr_stuck_open": "EGR\nStuck Open",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    fig.suptitle("Anomaly Score by Fault Type", fontsize=14, color=PALETTE["accent"])

    fault_colors = ["#FF7043","#FFA726","#AB47BC","#26C6DA","#66BB6A"]

    for ax, scores, name, mc in [
        (axes[0], if_scores_faults,   "Isolation Forest", PALETTE["if"]),
        (axes[1], lstm_scores_faults, "LSTM Autoencoder", PALETTE["lstm"]),
    ]:
        data = {fault_labels.get(f, f): scores[fault_types == f] for f in unique_faults}
        bp = ax.boxplot(
            data.values(),
            patch_artist=True,
            medianprops=dict(color="white", lw=2),
            whiskerprops=dict(color=PALETTE["text"]),
            capprops=dict(color=PALETTE["text"]),
            flierprops=dict(marker=".", color=mc, alpha=0.4, ms=4),
        )
        for patch, c in zip(bp["boxes"], fault_colors):
            patch.set_facecolor(c); patch.set_alpha(0.7)
        ax.set_xticklabels(data.keys(), fontsize=9)
        ax.set_title(name, fontsize=12, color=mc)
        ax.set_ylabel("Anomaly Score", fontsize=10)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    _save("05_fault_type_breakdown.png")


# ── 6. Time-series spotlight: overheating fault ──────────────────────────────

def plot_time_series_spotlight(df_combined: pd.DataFrame, if_scores: np.ndarray):
    """
    Show a 500-sample window that transitions from normal → coolant overheating.
    Overlays the IF anomaly score as a red background signal.
    """
    # Find contiguous region near the overheating injections
    anom_idx = df_combined[df_combined["fault_type"] == "overheating"].index[:80]
    if len(anom_idx) == 0:
        print("[viz] No overheating samples found, skipping spotlight plot.")
        return

    start = max(0, anom_idx[0] - 100)
    end   = min(len(df_combined), anom_idx[-1] + 50)
    window = df_combined.iloc[start:end].copy()
    t = np.arange(len(window))
    score_window = if_scores[start:end]

    fig = plt.figure(figsize=(14, 8))
    gs  = gridspec.GridSpec(3, 1, hspace=0.05, figure=fig)
    fig.suptitle("Time-Series Spotlight — Coolant Overheating Fault",
                 fontsize=14, color=PALETTE["accent"], y=1.01)

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)

    # Panel 1: temperatures
    for col, color, lbl in [
        ("coolant_temp_c",   "#EF5350", "Coolant"),
        ("oil_temp_c",       "#FF9800", "Oil"),
        ("intake_air_temp_c","#29B6F6", "Intake Air"),
    ]:
        if col in window.columns:
            ax1.plot(t, window[col].values, color=color, lw=1.4, label=lbl)
    ax1.set_ylabel("Temperature (°C)", fontsize=9)
    ax1.legend(fontsize=8, loc="upper left"); ax1.grid(alpha=0.3)

    # Panel 2: engine load / RPM normalised
    ax2.plot(t, window["engine_load_pct"].values, color="#26C6DA", lw=1.2, label="Engine Load %")
    ax2_r = ax2.twinx()
    ax2_r.plot(t, window["engine_rpm"].values, color="#AB47BC", lw=1.0, ls="--", label="RPM")
    ax2.set_ylabel("Load (%)", fontsize=9); ax2_r.set_ylabel("RPM", fontsize=9)
    lines1, lbls1 = ax2.get_legend_handles_labels()
    lines2, lbls2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lbls1 + lbls2, fontsize=8, loc="upper left")
    ax2.grid(alpha=0.3)

    # Panel 3: anomaly score with threshold
    norm_score = (score_window - score_window.min()) / (score_window.max() - score_window.min() + 1e-9)
    ax3.fill_between(t, norm_score, alpha=0.4, color=PALETTE["if"])
    ax3.plot(t, norm_score, color=PALETTE["if"], lw=1.2)
    ax3.axhline(0.5, color="white", lw=1.2, ls="--", alpha=0.7, label="Detection threshold (norm)")
    ax3.set_ylabel("IF Score\n(norm)", fontsize=9); ax3.set_xlabel("Sample index", fontsize=9)
    ax3.set_ylim(-0.05, 1.15); ax3.legend(fontsize=8); ax3.grid(alpha=0.3)

    # Shade anomaly region
    for ax in [ax1, ax2, ax3]:
        anom_local = window[window["fault_type"] == "overheating"].index
        if len(anom_local):
            local_start = anom_local[0] - start
            local_end   = anom_local[-1] - start
            ax.axvspan(local_start, local_end, alpha=0.12, color=PALETTE["anomaly"], label="_nolegend_")

    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)
    plt.tight_layout()
    _save("06_time_series_spotlight.png")


# ── 7. Feature importance (IF path-length based) ─────────────────────────────

def plot_feature_importance(
    feature_names: list[str],
    if_scores_all: np.ndarray,
    X_all: np.ndarray,
    y_true: np.ndarray,
    top_n: int = 12,
):
    """
    Compute mean |feature value| for anomalous vs normal samples,
    ranked by separation power (|mean_anom - mean_normal|).
    """
    X_df = pd.DataFrame(X_all, columns=feature_names)
    X_df["is_anomaly"] = y_true

    sep = []
    for col in feature_names:
        m_anom   = X_df.loc[X_df["is_anomaly"] == 1, col].mean()
        m_normal = X_df.loc[X_df["is_anomaly"] == 0, col].mean()
        sep.append({"feature": col, "separation": abs(m_anom - m_normal)})
    imp_df = pd.DataFrame(sep).sort_values("separation", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(imp_df["feature"], imp_df["separation"],
                   color=PALETTE["if"], alpha=0.8, edgecolor="none")
    ax.set_xlabel("Mean |Anomaly − Normal| Separation (scaled units)", fontsize=10)
    ax.set_title(f"Top {top_n} Features by Anomaly Separation Power", fontsize=13,
                 color=PALETTE["accent"])
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    _save("07_feature_importance.png")


# ── 8. Confusion matrix comparison ───────────────────────────────────────────

def plot_confusion_matrices(
    y_true: np.ndarray,
    if_pred: np.ndarray,
    lstm_pred: np.ndarray,
):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle("Confusion Matrices — Normal vs Anomaly", fontsize=14, color=PALETTE["accent"])

    from sklearn.metrics import confusion_matrix as cm_fn

    for ax, pred, name, c in [
        (axes[0], if_pred,   "Isolation Forest", PALETTE["if"]),
        (axes[1], lstm_pred, "LSTM Autoencoder", PALETTE["lstm"]),
    ]:
        cm = cm_fn(y_true, pred)
        sns.heatmap(
            cm, annot=True, fmt="d", ax=ax, cmap="YlOrRd",
            linewidths=2, linecolor=PALETTE["bg"],
            xticklabels=["Normal", "Anomaly"],
            yticklabels=["Normal", "Anomaly"],
            cbar=False,
            annot_kws={"size": 14, "weight": "bold"},
        )
        ax.set_title(name, fontsize=12, color=c)
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("Actual", fontsize=10)

    plt.tight_layout()
    _save("08_confusion_matrices.png")
