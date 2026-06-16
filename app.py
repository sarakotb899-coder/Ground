import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pickle
import math
import plotly.graph_objects as go
from datetime import datetime, timezone
from collections import Counter

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Satellite Health Monitoring",
    layout="wide",
    page_icon="🛰️",
    initial_sidebar_state="collapsed",
)

# ── Global CSS — aerospace dark theme ────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    background-color: #080d1a !important;
    color: #c8d8f0 !important;
    font-family: 'Inter', sans-serif !important;
}

/* ── Header bar ── */
.hdr {
    background: #0b1225;
    border-bottom: 1px solid #1a2d50;
    padding: 10px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: -1rem -1rem 1.5rem -1rem;
}
.hdr-left { display: flex; align-items: center; gap: 14px; }
.esa-badge {
    background: #1a6fff; color: #fff;
    font-size: 10px; font-weight: 600; letter-spacing: 1.5px;
    padding: 3px 9px; border-radius: 3px;
}
.hdr-title { font-size: 13px; font-weight: 600; color: #e8f0fe; letter-spacing: .3px; }
.hdr-sub   { font-size: 10px; color: #5a7099; margin-top: 2px; }
.status-normal  { background: rgba(0,230,118,.12); color: #00e676; border: 1px solid rgba(0,230,118,.35); padding: 4px 12px; border-radius: 20px; font-size: 11px; font-weight: 600; }
.status-anomaly { background: rgba(255,23,68,.13);  color: #ff1744; border: 1px solid rgba(255,23,68,.45);  padding: 4px 12px; border-radius: 20px; font-size: 11px; font-weight: 600; }

/* ── Alert banner ── */
.alert-banner {
    background: rgba(255,23,68,.1);
    border: 1px solid rgba(255,23,68,.5);
    border-radius: 6px;
    padding: 12px 18px;
    margin-bottom: 1.2rem;
    display: flex; align-items: center; gap: 12px;
}
.alert-text { font-size: 14px; font-weight: 600; color: #ff1744; }
.alert-sub  { font-size: 11px; color: rgba(255,120,120,.85); margin-top: 3px; }
.alert-badge {
    margin-left: auto;
    background: #ff1744; color: #fff;
    font-size: 10px; font-weight: 600; letter-spacing: .8px;
    padding: 3px 10px; border-radius: 3px;
}

/* ── Section labels ── */
.section-label {
    font-size: 9px; font-weight: 600; letter-spacing: 1.4px;
    color: #3d5070; text-transform: uppercase;
    border-bottom: 1px solid #1a2d50;
    padding-bottom: 6px; margin: 1.5rem 0 .9rem;
}

/* ── Metric cards ── */
.mcard {
    background: #0f1a2e;
    border: 1px solid #1a2d50;
    border-radius: 6px;
    padding: 12px 14px;
}
.mcard-label { font-size: 9px; color: #5a7099; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 4px; }
.mcard-value { font-size: 20px; font-weight: 600; font-family: 'Share Tech Mono', monospace; }
.mcard-sub   { font-size: 10px; color: #5a7099; margin-top: 3px; }
.v-green  { color: #00e676; }
.v-red    { color: #ff1744; }
.v-blue   { color: #00c8ff; }
.v-amber  { color: #ffab00; }
.v-white  { color: #e8f0fe; }

/* ── Diagnosis card ── */
.diag-card {
    background: #0f1a2e;
    border: 1px solid rgba(0,200,255,.25);
    border-radius: 6px;
    padding: 16px;
    text-align: center;
}
.diag-sub   { font-size: 26px; font-weight: 600; color: #00c8ff; font-family: 'Share Tech Mono', monospace; }
.diag-sublbl{ font-size: 10px; color: #5a7099; margin-top: 2px; }
.diag-ch    { font-size: 13px; color: #c8d8f0; margin-top: 10px; padding-top: 10px; border-top: 1px solid #1a2d50; }

/* ── Subsystem cards ── */
.subsys-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.subsys-card {
    background: #0f1a2e;
    border-radius: 5px;
    padding: 10px 12px;
    display: flex; align-items: center; gap: 10px;
}
.subsys-healthy { border-left: 3px solid #00e676; }
.subsys-fault   { border-left: 3px solid #ff1744; background: rgba(255,23,68,.06); }
.subsys-name    { font-size: 12px; font-weight: 500; color: #c8d8f0; }
.subsys-status-ok   { font-size: 10px; color: #00e676; margin-top: 1px; }
.subsys-status-fail { font-size: 10px; color: #ff5050; margin-top: 1px; }

/* ── AI summary grid ── */
.ai-grid { display: grid; grid-template-columns: repeat(3,1fr); gap: 8px; }
.ai-metric {
    background: #0b1225;
    border: 1px solid #1a2d50;
    border-radius: 4px;
    padding: 10px 12px;
}
.ai-label { font-size: 9px; color: #5a7099; letter-spacing: .8px; text-transform: uppercase; margin-bottom: 4px; }
.ai-value { font-size: 14px; font-weight: 600; font-family: 'Share Tech Mono', monospace; color: #e8f0fe; }
.ai-value-accent { color: #00c8ff; }
.ai-sub   { font-size: 9px; color: #3d5070; margin-top: 2px; }

/* ── History table ── */
.hist-table { width: 100%; border-collapse: collapse; font-size: 12px; }
.hist-table th {
    color: #5a7099; font-weight: 500; text-align: left;
    padding: 6px 8px; border-bottom: 1px solid #1a2d50;
    font-size: 9px; letter-spacing: .8px; text-transform: uppercase; white-space: nowrap;
}
.hist-table td { padding: 6px 8px; border-bottom: 1px solid rgba(30,45,80,.6); color: #c8d8f0; font-family: 'Share Tech Mono', monospace; font-size: 11px; }
.td-anom  { color: #ff1744; font-weight: 600; }
.td-norm  { color: #00e676; }
.td-sub   { color: #00c8ff; }
.td-score { font-weight: 600; }

/* ── Threshold bar ── */
.tbar-track { background: #0b1225; border-radius: 3px; height: 5px; position: relative; overflow: hidden; }
.tbar-fill  { height: 100%; border-radius: 3px; background: linear-gradient(90deg,#00e676,#ffab00,#ff1744); }
.tbar-labels{ display: flex; justify-content: space-between; font-size: 9px; color: #3d5070; margin-top: 3px; }

/* ── Confidence bar ── */
.conf-track { background: #0b1225; border-radius: 3px; height: 6px; margin-top: 4px; }
.conf-fill  { height: 100%; border-radius: 3px; background: #00c8ff; }

/* ── Misc ── */
.mono { font-family: 'Share Tech Mono', monospace; }
.stFileUploader { border: 1px solid #1a2d50 !important; border-radius: 6px !important; background: #0b1225 !important; }
div[data-testid="stExpander"] { background: #0f1a2e !important; border: 1px solid #1a2d50 !important; border-radius: 6px !important; }
</style>
""", unsafe_allow_html=True)

# ── Model Definitions ─────────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=512):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class TransformerAE(nn.Module):
    def __init__(self, n_features=76, d_model=128, nhead=8,
                 num_encoder_layers=4, num_decoder_layers=4, dropout=0.1):
        super().__init__()
        self.input_proj  = nn.Linear(n_features, d_model)
        self.output_proj = nn.Linear(d_model, n_features)
        self.pos_enc     = PositionalEncoding(d_model, dropout)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                        dim_feedforward=d_model*4, dropout=dropout,
                        batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers,
                                             norm=nn.LayerNorm(d_model))
        self.bottleneck = nn.Sequential(
            nn.Linear(d_model, d_model//2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model//2, d_model))
        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead,
                        dim_feedforward=d_model*4, dropout=dropout,
                        batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers,
                                             norm=nn.LayerNorm(d_model))

    def forward(self, x):
        x_proj  = self.pos_enc(self.input_proj(x))
        enc_out = self.encoder(x_proj)
        bottled = self.bottleneck(enc_out)
        dec_out = self.decoder(x_proj, bottled)
        return self.output_proj(dec_out)


# ── Load Models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TransformerAE()
    model.load_state_dict(torch.load('transformer_best.pt', map_location=device))
    model.to(device).eval()
    with open('scaler.pkl',                   'rb') as f: scaler = pickle.load(f)
    with open('diagnosis_subsystem_clf.pkl',  'rb') as f: clf    = pickle.load(f)
    with open('diagnosis_subsystem_le.pkl',   'rb') as f: le     = pickle.load(f)
    return model, scaler, clf, le, device


def build_clf_features(X_windows):
    d = np.diff(X_windows, axis=1)
    return np.column_stack([
        X_windows.mean(axis=(1,2)),
        X_windows.std(axis=(1,2)),
        X_windows.max(axis=(1,2)),
        X_windows.min(axis=(1,2)),
        X_windows.max(axis=(1,2)) - X_windows.min(axis=(1,2)),
        d.mean(axis=(1,2)),
        d.std(axis=(1,2)),
        np.abs(d).max(axis=(1,2)),
    ])


# ── Plotly theme helper ───────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='#090e1d',
    font=dict(color='#7a90b8', size=11, family='Share Tech Mono, monospace'),
    xaxis=dict(gridcolor='#1a2d50', linecolor='#1a2d50', tickcolor='#3d5070'),
    yaxis=dict(gridcolor='#1a2d50', linecolor='#1a2d50', tickcolor='#3d5070'),
    margin=dict(l=10, r=10, t=10, b=10),
)


# ── Dashboard Header ──────────────────────────────────────────────────────────
def render_header(is_anomaly: bool):
    status_class = "status-anomaly" if is_anomaly else "status-normal"
    status_text  = "⚡ ANOMALY DETECTED" if is_anomaly else "● NOMINAL OPERATION"
    utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%d  %H:%M:%S UTC")
    st.markdown(f"""
    <div class="hdr">
      <div class="hdr-left">
        <div class="esa-badge">ESA</div>
        <div>
          <div class="hdr-title">AI-Driven Ground Station — Satellite Health Monitoring &amp; Fault Diagnosis</div>
          <div class="hdr-sub">Mission Dataset: ESA Mission-1 &nbsp;·&nbsp; 76 Telemetry Channels &nbsp;·&nbsp; Transformer Autoencoder + Random Forest</div>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:18px">
        <div class="{status_class}">{status_text}</div>
        <div class="mono" style="font-size:11px;color:#5a7099">{utc_now}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
THRESHOLD = 1.925300
WINDOW    = 64
STRIDE    = 16
SUBSYSTEMS = ["Subsystem 1", "Subsystem 3", "Subsystem 5", "Subsystem 6"]

# Try loading models (fail gracefully)
try:
    model, scaler, clf, le, device = load_models()
    models_ok = True
except Exception as e:
    models_ok = False
    model_err = str(e)

# ── Placeholder header (will be re-rendered after we know anomaly status) ────
render_header(False)

if not models_ok:
    st.markdown(f"""
    <div class="alert-banner">
      <div>
        <div class="alert-text">⚠ Model files not found</div>
        <div class="alert-sub">Place <code>transformer_best.pt</code>, <code>scaler.pkl</code>,
        <code>diagnosis_subsystem_clf.pkl</code>, <code>diagnosis_subsystem_le.pkl</code>
        in the same folder as <code>app.py</code> and restart.<br>Error: {model_err}</div>
      </div>
    </div>""", unsafe_allow_html=True)
    st.stop()

# ── File upload ───────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Upload Telemetry Data</div>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Upload CSV file — 76 telemetry channels, minimum 64 timestamps",
    type=["csv"], label_visibility="collapsed")

if uploaded is None:
    st.markdown("""
    <div style="background:#0f1a2e;border:1px dashed #1a2d50;border-radius:6px;
                padding:40px;text-align:center;color:#3d5070;margin-top:1rem">
      <div style="font-size:32px;margin-bottom:8px">🛰️</div>
      <div style="font-size:13px;font-weight:500;color:#5a7099">Awaiting telemetry data upload</div>
      <div style="font-size:11px;margin-top:6px">Upload a CSV with 76 channels to begin anomaly detection</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Load & validate CSV ───────────────────────────────────────────────────────
df = pd.read_csv(uploaded)
if df.shape[1] > 76:
    df = df.iloc[:, -76:]

if df.shape[1] < 76:
    st.error(f"Expected 76 channels — got {df.shape[1]}. Please check your CSV.")
    st.stop()
if df.shape[0] < WINDOW:
    st.error(f"Expected at least {WINDOW} timestamps — got {df.shape[0]}.")
    st.stop()

# ── Run inference ─────────────────────────────────────────────────────────────
with st.spinner("Running Transformer Autoencoder inference…"):
    values = scaler.transform(df.values).astype(np.float32)

    X_list = [values[i:i+WINDOW] for i in range(0, len(values)-WINDOW+1, STRIDE)]
    X_all  = np.array(X_list)

    ds = torch.utils.data.TensorDataset(torch.tensor(X_all))
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False)

    err_list = []
    with torch.no_grad():
        for (xb,) in dl:
            out = model(xb.to(device))
            e   = ((out - xb.to(device))**2).mean(dim=1).mean(dim=1)
            err_list.extend(e.cpu().numpy())
    err = np.array(err_list)

    y_pred = (err >= THRESHOLD).astype(int)
    n_anom = int(y_pred.sum())
    is_anomaly = n_anom > 0

    # Diagnosis (only for anomalous windows)
    diag_sub_label = None
    diag_ch_label  = None
    diag_conf      = None
    diag_counts    = {}
    fault_subsystem = None

    if is_anomaly:
        anom_idx   = np.where(y_pred == 1)[0]
        X_anomaly  = X_all[anom_idx]
        feats      = build_clf_features(X_anomaly)

        preds      = clf.predict(feats)
        pred_proba = clf.predict_proba(feats) if hasattr(clf, 'predict_proba') else None
        pred_labels = le.inverse_transform(preds)

        diag_counts = Counter(pred_labels)
        diag_sub_label = diag_counts.most_common(1)[0][0]
        fault_subsystem = diag_sub_label

        # Channel: pick channel with highest mean reconstruction error in anomaly windows
        recon_err_per_step = []
        with torch.no_grad():
            for i in range(0, len(X_anomaly), 64):
                xb = torch.tensor(X_anomaly[i:i+64]).to(device)
                out = model(xb)
                ch_err = ((out - xb)**2).mean(dim=1)   # (B, n_features)
                recon_err_per_step.append(ch_err.cpu().numpy())
        ch_err_all = np.concatenate(recon_err_per_step, axis=0)   # (N_anom, 76)
        top_ch = int(ch_err_all.mean(axis=0).argmax()) + 1         # 1-indexed

        diag_ch_label = f"Channel {top_ch}"

        if pred_proba is not None:
            diag_conf = float(pred_proba.max(axis=1).mean() * 100)
        else:
            diag_conf = float(diag_counts[diag_sub_label] / len(pred_labels) * 100)

# ── Re-render header with correct status ─────────────────────────────────────
render_header(is_anomaly)

# ── Alert banner ──────────────────────────────────────────────────────────────
if is_anomaly:
    st.markdown(f"""
    <div class="alert-banner">
      <div style="font-size:22px">⚠</div>
      <div>
        <div class="alert-text">🚨 ANOMALY DETECTED — {fault_subsystem or 'UNKNOWN SUBSYSTEM'}</div>
        <div class="alert-sub">Reconstruction error exceeds threshold · {diag_ch_label} flagged ·
        {n_anom} anomalous window(s) out of {len(y_pred)} total</div>
      </div>
      <div class="alert-badge">CRITICAL</div>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — ANOMALY DETECTION
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-label">① Anomaly Detection</div>', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)

max_err  = float(err.max())
mean_err = float(err.mean())
det_conf = float(min(abs(max_err - THRESHOLD) / THRESHOLD * 100 + 50, 99))
bar_pct  = min(max_err / (THRESHOLD * 2) * 100, 100)
marker_pct = THRESHOLD / (THRESHOLD * 2) * 100

with c1:
    val_class = "v-red" if is_anomaly else "v-green"
    val_text  = "Anomaly" if is_anomaly else "Normal"
    st.markdown(f"""
    <div class="mcard">
      <div class="mcard-label">Detection Result</div>
      <div class="mcard-value {val_class}">{val_text}</div>
      <div class="mcard-sub">Transformer Autoencoder</div>
    </div>""", unsafe_allow_html=True)

with c2:
    err_class = "v-red" if max_err >= THRESHOLD else "v-green"
    st.markdown(f"""
    <div class="mcard">
      <div class="mcard-label">Max Reconstruction Error</div>
      <div class="mcard-value {err_class}">{max_err:.4f}</div>
      <div class="mcard-sub">MSE across all windows</div>
    </div>""", unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="mcard">
      <div class="mcard-label">Threshold</div>
      <div class="mcard-value v-amber">{THRESHOLD:.4f}</div>
      <div class="mcard-sub">Fixed detection boundary</div>
    </div>""", unsafe_allow_html=True)

with c4:
    conf_class = "v-red" if is_anomaly else "v-green"
    st.markdown(f"""
    <div class="mcard">
      <div class="mcard-label">Detection Confidence</div>
      <div class="mcard-value {conf_class}">{det_conf:.1f}%</div>
      <div class="mcard-sub">Based on error margin</div>
    </div>""", unsafe_allow_html=True)

# Threshold bar
st.markdown(f"""
<div style="margin-top:12px">
  <div style="display:flex;justify-content:space-between;font-size:10px;color:#5a7099;margin-bottom:4px">
    <span>Reconstruction Error vs Detection Threshold</span>
    <span style="color:#ffab00">Threshold: {THRESHOLD}</span>
  </div>
  <div class="tbar-track">
    <div class="tbar-fill" style="width:{bar_pct:.1f}%"></div>
    <div style="position:absolute;top:-3px;left:{marker_pct:.1f}%;width:2px;height:11px;background:#fff;border-radius:1px"></div>
  </div>
  <div class="tbar-labels"><span>0.0</span><span>{THRESHOLD} ▲</span><span>{THRESHOLD*2:.3f}</span></div>
</div>
""", unsafe_allow_html=True)

# Reconstruction error chart
st.markdown('<div style="margin-top:16px"></div>', unsafe_allow_html=True)
fig_err = go.Figure()
colors  = ['#ff1744' if e >= THRESHOLD else '#00c8ff' for e in err]
fig_err.add_trace(go.Bar(
    x=list(range(len(err))), y=err,
    marker_color=colors, name='Reconstruction Error',
))
fig_err.add_hline(y=THRESHOLD, line_dash='dash', line_color='#ffab00',
                  annotation_text=f'Threshold {THRESHOLD}', annotation_position='top right',
                  annotation_font_color='#ffab00')
fig_err.update_layout(**PLOT_LAYOUT, height=200,
                       xaxis_title='Window index', yaxis_title='MSE',
                       showlegend=False)
st.plotly_chart(fig_err, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — FAULT DIAGNOSIS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-label">② Fault Diagnosis</div>', unsafe_allow_html=True)

if not is_anomaly:
    st.markdown("""
    <div style="background:#0f1a2e;border:1px solid #1a2d50;border-radius:6px;
                padding:20px;text-align:center;color:#5a7099;font-size:12px">
      No anomaly detected — fault diagnosis not triggered.
    </div>""", unsafe_allow_html=True)
else:
    d1, d2, d3 = st.columns(3)

    with d1:
        st.markdown(f"""
        <div class="diag-card">
          <div class="diag-sub">{diag_sub_label}</div>
          <div class="diag-sublbl">Predicted Subsystem</div>
          <div class="diag-ch">🔧 {diag_ch_label} — Primary fault source</div>
        </div>""", unsafe_allow_html=True)

    with d2:
        conf_w = int(diag_conf) if diag_conf else 0
        st.markdown(f"""
        <div class="mcard" style="height:100%">
          <div class="mcard-label">Diagnosis Confidence</div>
          <div class="mcard-value v-blue">{conf_w:.1f}%</div>
          <div class="conf-track"><div class="conf-fill" style="width:{conf_w}%"></div></div>
          <div style="display:flex;justify-content:space-between;font-size:9px;color:#3d5070;margin-top:3px"><span>0%</span><span>100%</span></div>
          <div class="mcard-sub" style="margin-top:8px">Random Forest · majority vote</div>
        </div>""", unsafe_allow_html=True)

    with d3:
        diag_labels = list(diag_counts.keys())
        diag_vals   = list(diag_counts.values())
        fig_diag = go.Figure(go.Bar(
            x=diag_vals, y=diag_labels, orientation='h',
            marker_color='#1a6fff',
        ))
        fig_diag.update_layout(**PLOT_LAYOUT, height=160,
                                xaxis_title='Windows', showlegend=False)
        st.plotly_chart(fig_diag, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — TELEMETRY MONITORING
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-label">③ Telemetry Monitoring</div>', unsafe_allow_html=True)

ch_options = [f"Channel {i+1}" for i in range(76)]
sel_ch = st.selectbox("Select channel", ch_options,
                       index=top_ch - 1 if is_anomaly else 0,
                       label_visibility="collapsed")
ch_idx = int(sel_ch.split()[-1]) - 1

raw_vals = df.values[:, ch_idx]
t_axis   = list(range(len(raw_vals)))

# Find anomaly windows for this channel
anom_starts = [i * STRIDE for i, p in enumerate(y_pred) if p == 1]

fig_tel = go.Figure()
fig_tel.add_trace(go.Scatter(
    x=t_axis, y=raw_vals,
    mode='lines', name=sel_ch,
    line=dict(color='#00c8ff', width=1.5),
))

# Shade anomalous regions
for s in anom_starts:
    e_ = min(s + WINDOW, len(raw_vals))
    fig_tel.add_vrect(x0=s, x1=e_,
                      fillcolor='rgba(255,23,68,0.15)',
                      line_width=0, layer='below')

if anom_starts:
    fig_tel.add_trace(go.Scatter(
        x=[None], y=[None], mode='lines',
        line=dict(color='rgba(255,23,68,0.5)', width=10),
        name='Anomaly region'
    ))

fig_tel.update_layout(**PLOT_LAYOUT, height=260,
                       xaxis_title='Timestamp index', yaxis_title='Value',
                       legend=dict(orientation='h', y=1.08, x=0))
st.plotly_chart(fig_tel, use_container_width=True)

# Channel stats row
cs1, cs2, cs3, cs4 = st.columns(4)
cs_data = [
    ("Current value", f"{raw_vals[-1]:.4f}", "v-white"),
    ("Mean",          f"{raw_vals.mean():.4f}", "v-white"),
    ("Max",           f"{raw_vals.max():.4f}", "v-red" if is_anomaly else "v-white"),
    ("Min",           f"{raw_vals.min():.4f}", "v-white"),
]
for col, (lbl, val, cls) in zip([cs1, cs2, cs3, cs4], cs_data):
    with col:
        st.markdown(f"""
        <div class="mcard">
          <div class="mcard-label">{lbl}</div>
          <div class="mcard-value {cls}" style="font-size:16px">{val}</div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — SUBSYSTEM STATUS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-label">④ Satellite Subsystem Status</div>', unsafe_allow_html=True)

ss_cols = st.columns(4)
for i, (col, sname) in enumerate(zip(ss_cols, SUBSYSTEMS)):
    is_fault = is_anomaly and fault_subsystem and sname.lower() in (fault_subsystem or '').lower()
    card_cls = "subsys-fault" if is_fault else "subsys-healthy"
    dot_col  = "#ff1744" if is_fault else "#00e676"
    status_t = "Fault Detected" if is_fault else "Nominal"
    st_cls   = "subsys-status-fail" if is_fault else "subsys-status-ok"
    with col:
        st.markdown(f"""
        <div class="subsys-card {card_cls}">
          <div style="width:9px;height:9px;border-radius:50%;background:{dot_col};flex-shrink:0"></div>
          <div>
            <div class="subsys-name">{sname}</div>
            <div class="{st_cls}">{status_t}</div>
          </div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — AI RESULTS SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-label">⑤ AI Model Results Summary</div>', unsafe_allow_html=True)
st.markdown("""
<div class="ai-grid">
  <div class="ai-metric">
    <div class="ai-label">Detection Model</div>
    <div class="ai-value ai-value-accent">Transformer AE</div>
    <div class="ai-sub">Autoencoder architecture</div>
  </div>
  <div class="ai-metric">
    <div class="ai-label">Detection F1 Score</div>
    <div class="ai-value">0.4435</div>
    <div class="ai-sub">Anomaly class · binary</div>
  </div>
  <div class="ai-metric">
    <div class="ai-label">Detection AUC</div>
    <div class="ai-value">0.6420</div>
    <div class="ai-sub">ROC-AUC</div>
  </div>
  <div class="ai-metric">
    <div class="ai-label">Diagnosis Model</div>
    <div class="ai-value ai-value-accent">Random Forest</div>
    <div class="ai-sub">Subsystem + channel clf</div>
  </div>
  <div class="ai-metric">
    <div class="ai-label">Telemetry Channels</div>
    <div class="ai-value">76</div>
    <div class="ai-sub">ESA Mission-1 dataset</div>
  </div>
  <div class="ai-metric">
    <div class="ai-label">Window / Stride</div>
    <div class="ai-value">64 / 16</div>
    <div class="ai-sub">Timesteps per inference window</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — ANOMALY HISTORY
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-label">⑥ Anomaly Event Log</div>', unsafe_allow_html=True)

if not is_anomaly:
    st.markdown("""
    <div style="background:#0f1a2e;border:1px solid #1a2d50;border-radius:6px;
                padding:20px;text-align:center;color:#5a7099;font-size:12px">
      No anomalous windows detected in this session.
    </div>""", unsafe_allow_html=True)
else:
    # Build per-window history table
    anom_idx    = np.where(y_pred == 1)[0]
    anom_labels = le.inverse_transform(clf.predict(build_clf_features(X_all[anom_idx])))

    hist_rows = []
    for idx, w_i in enumerate(anom_idx):
        t_start = w_i * STRIDE
        sub     = anom_labels[idx]
        hist_rows.append({
            "Window": int(w_i),
            "Timestamp (index)": f"T+{t_start:05d}",
            "Subsystem": sub,
            "Channel": diag_ch_label,
            "Recon. Error": f"{err[w_i]:.4f}",
            "Threshold": f"{THRESHOLD:.4f}",
            "Status": "ANOMALY",
        })

    hist_df = pd.DataFrame(hist_rows)

    # Filter
    filt = st.text_input("Filter by subsystem or channel…",
                         placeholder="e.g. Subsystem 6 or Channel 14",
                         label_visibility="collapsed")
    if filt:
        mask    = hist_df.apply(lambda r: filt.lower() in r.to_string().lower(), axis=1)
        hist_df = hist_df[mask]

    # Render as HTML table for styling
    rows_html = ""
    for _, r in hist_df.iterrows():
        rows_html += f"""<tr>
          <td>{r['Window']}</td>
          <td>{r['Timestamp (index)']}</td>
          <td class="td-sub">{r['Subsystem']}</td>
          <td>{r['Channel']}</td>
          <td class="td-score td-anom">{r['Recon. Error']}</td>
          <td style="color:#ffab00">{r['Threshold']}</td>
          <td class="td-anom">ANOMALY</td>
        </tr>"""

    st.markdown(f"""
    <div style="overflow-x:auto">
    <table class="hist-table">
      <thead><tr>
        <th>Window</th><th>Timestamp</th><th>Subsystem</th>
        <th>Channel</th><th>Recon. Error</th><th>Threshold</th><th>Status</th>
      </tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
    </div>
    <div style="font-size:10px;color:#3d5070;margin-top:6px">
      Showing {len(hist_df)} of {len(anom_idx)} anomalous windows
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style="border-top:1px solid #1a2d50;margin-top:2rem;padding:10px 0;
            display:flex;justify-content:space-between;font-size:10px;color:#3d5070">
  <span>Ground Station System &nbsp;·&nbsp; ESA Mission-1 &nbsp;·&nbsp; Transformer AE + Random Forest</span>
  <span class="mono">{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC</span>
</div>
""", unsafe_allow_html=True)
