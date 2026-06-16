"""
create_samples.py
-----------------
Generates normal_sample.csv and anomaly_sample.csv for the Streamlit app.

The app (app.py) expects:
  - A CSV with exactly 76 columns (raw, UNSCALED telemetry channels)
  - At least 64 rows (one full sliding window)

Strategy:
  - Use the RobustScaler (center_ / scale_) to produce realistic raw values.
  - For the NORMAL sample: draw scaled values from N(0, 0.3) per channel
    and inverse-transform → values cluster near the median of each channel.
  - For the ANOMALY sample: inject spikes / drifts on several channels so
    the autoencoder reconstruction error will exceed the threshold.
"""

import pickle
import numpy as np
import pandas as pd

# ── Load scaler ────────────────────────────────────────────────────────────────
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

n_channels = scaler.n_features_in_   # 76
col_names  = [f"Channel_{i}" for i in range(n_channels)]

N_ROWS = 128   # rows per CSV (≥64 needed by app)
rng    = np.random.default_rng(42)

# ── Helper: inverse-transform a (N, 76) scaled array ──────────────────────────
def to_raw(X_scaled_2d: np.ndarray) -> np.ndarray:
    """Inverse-transform a 2-D scaled array (N, n_features) → raw values."""
    assert X_scaled_2d.ndim == 2 and X_scaled_2d.shape[1] == n_channels, \
        f"Expected shape (N, {n_channels}), got {X_scaled_2d.shape}"
    return scaler.inverse_transform(X_scaled_2d)

# ── 1. Normal sample ───────────────────────────────────────────────────────────
# Draw small Gaussian noise around 0 in scaled space → typical behaviour
X_normal_scaled = rng.normal(loc=0.0, scale=0.3, size=(N_ROWS, n_channels)).astype(np.float64)
X_normal_raw    = to_raw(X_normal_scaled)

df_normal = pd.DataFrame(X_normal_raw, columns=col_names)
df_normal.to_csv('normal_sample.csv', index=False)
print(f"Saved normal_sample.csv  shape={df_normal.shape}")

# ── 2. Anomaly sample ──────────────────────────────────────────────────────────
# Start from normal-ish data, then inject anomalies:
#   • Channels 0–9  : large spike (scaled +5 to +10)
#   • Channels 10–19: sustained drift (scaled +3)
#   • Channels 20–29: sudden drop  (scaled -4)
X_anomaly_scaled = rng.normal(loc=0.0, scale=0.3, size=(N_ROWS, n_channels)).astype(np.float64)

# Spike on first 10 channels (rows 32–96)
X_anomaly_scaled[32:96, 0:10]  += rng.uniform(5, 10, size=(64, 10))
# Drift on channels 10-19
X_anomaly_scaled[32:96, 10:20] += 3.0
# Drop on channels 20-29
X_anomaly_scaled[32:96, 20:30] -= 4.0

X_anomaly_raw = to_raw(X_anomaly_scaled)

df_anomaly = pd.DataFrame(X_anomaly_raw, columns=col_names)
df_anomaly.to_csv('anomaly_sample.csv', index=False)
print(f"Saved anomaly_sample.csv shape={df_anomaly.shape}")

print("\nDone! Both CSVs have", n_channels, "columns and", N_ROWS, "rows.")
print("Upload either file to the Streamlit app.")
