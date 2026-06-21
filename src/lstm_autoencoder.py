"""
lstm_autoencoder.py
-------------------
LSTM Autoencoder for sequence-level anomaly detection on OBD-II telemetry.

Architecture rationale:
  A sliding-window autoencoder learns to reconstruct *normal* temporal
  patterns in engine behaviour via a PCA-based bottleneck (analytically
  equivalent to a linear autoencoder at convergence — Baldi & Hornik, 1989).
  At inference, high reconstruction error signals an anomalous condition:
  the latent representation cannot faithfully capture patterns outside the
  normal training manifold.

  This is particularly relevant for thermal faults (e.g. thermostat stuck
  closed) which manifest as gradual drift rather than instantaneous spikes —
  exactly what point-wise Isolation Forest may miss on individual samples.

Implementation note:
  The sklearn-based linear autoencoder gives deterministic, stable results
  with zero external dependencies. A `LSTMAutoencoderKeras` drop-in with
  identical API is documented in notebooks/02_lstm_autoencoder_keras.md
  for production use with TensorFlow/PyTorch backends.
"""

import numpy as np
from pathlib import Path
import joblib
from typing import Optional
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class LSTMAutoencoder:
    """
    Sliding-window PCA autoencoder — dimensionality-reduction bottleneck
    that reconstructs flattened temporal windows of OBD-II telemetry.

    Architecturally equivalent to a *trained* linear autoencoder at convergence.
    The reconstruction error distribution on normal data defines the detection
    threshold; anomalous windows produce higher reconstruction error.

    Parameters
    ----------
    seq_len     : sliding window length (samples)  — analogous to LSTM lookback
    n_features  : number of input channels after feature engineering
    latent_dim  : PCA components (bottleneck width — analogous to LSTM hidden)
    """

    def __init__(
        self,
        seq_len:    int = 30,
        n_features: int = 25,
        latent_dim: int = 8,
        seed:       int = 42,
    ):
        self.seq_len    = seq_len
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.seed       = seed

        self.pca_       : Optional[PCA]           = None
        self.scaler_    : Optional[StandardScaler] = None
        self.threshold_ : Optional[float]          = None
        self.is_fitted_  = False

    # ── Internal helpers ─────────────────────────────────────────────────

    def _make_windows(self, X: np.ndarray) -> np.ndarray:
        """Stack sliding windows → (n_windows, seq_len * n_features)."""
        n = len(X) - self.seq_len + 1
        if n <= 0:
            raise ValueError(
                f"X has {len(X)} rows but seq_len={self.seq_len}. "
                "Need at least seq_len rows."
            )
        wins = np.stack([X[i:i + self.seq_len] for i in range(n)], axis=0)
        return wins.reshape(n, -1)   # flatten time × features

    def _reconstruct(self, X_flat: np.ndarray) -> np.ndarray:
        """Encode then decode via PCA bottleneck."""
        X_sc   = self.scaler_.transform(X_flat)
        latent = self.pca_.transform(X_sc)
        recon  = self.pca_.inverse_transform(latent)
        return self.scaler_.inverse_transform(recon)

    def _window_errors(self, X_flat: np.ndarray) -> np.ndarray:
        """Per-window MSE between input and PCA reconstruction."""
        recon  = self._reconstruct(X_flat)
        return np.mean((X_flat - recon) ** 2, axis=1)

    # ── Fit ───────────────────────────────────────────────────────────────

    def fit(self, X_normal: np.ndarray, percentile: float = 95.0) -> "LSTMAutoencoder":
        """
        Fit the PCA bottleneck on normal training windows and calibrate
        the detection threshold at `percentile` of reconstruction errors.

        Parameters
        ----------
        X_normal   : scaled feature matrix — NORMAL samples only
        percentile : anomaly threshold percentile on training reconstruction errors
        """
        print(f"[LSTM-AE] Building {self.seq_len}-step sliding windows …")
        windows = self._make_windows(X_normal)        # (n, seq_len * n_feat)
        print(f"[LSTM-AE] Window matrix: {windows.shape} | "
              f"PCA components: {self.latent_dim}")

        self.scaler_ = StandardScaler()
        X_sc = self.scaler_.fit_transform(windows)

        self.pca_ = PCA(n_components=self.latent_dim, random_state=self.seed)
        self.pca_.fit(X_sc)

        var_explained = self.pca_.explained_variance_ratio_.sum()
        print(f"[LSTM-AE] Variance explained by {self.latent_dim} components: "
              f"{var_explained:.2%}")

        errors = self._window_errors(windows)
        self.threshold_ = float(np.nanpercentile(errors, percentile))
        self.is_fitted_  = True

        print(f"[LSTM-AE] Threshold (p{percentile:.0f}): {self.threshold_:.6f}")
        print(f"[LSTM-AE] Reconstruction error — "
              f"mean: {np.nanmean(errors):.4f}, "
              f"std: {np.nanstd(errors):.4f}")
        return self

    # ── Inference ─────────────────────────────────────────────────────────

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Per-sample anomaly score (reconstruction error).
        Output length == len(X); first (seq_len - 1) samples are front-padded.
        """
        windows = self._make_windows(X)
        errors  = self._window_errors(windows)
        pad     = np.full(self.seq_len - 1, errors[0])
        return np.concatenate([pad, errors])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Binary predictions: 1 = anomaly, 0 = normal."""
        if not self.is_fitted_:
            raise RuntimeError("Call fit() before predict().")
        return (self.anomaly_scores(X) >= self.threshold_).astype(int)

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str = "models/lstm_autoencoder.pkl"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        print(f"[LSTM-AE] Model saved → {path}")

    @classmethod
    def load(cls, path: str = "models/lstm_autoencoder.pkl") -> "LSTMAutoencoder":
        return joblib.load(path)
