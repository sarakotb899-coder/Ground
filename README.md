# Satellite Health Monitoring Dashboard

AI-Driven Ground Station System — ESA Mission-1

## Project Structure

```
satellite_dashboard/
├── app.py                          ← Main Streamlit app
├── requirements.txt                ← Python dependencies
├── .streamlit/
│   └── config.toml                 ← Dark theme config
├── transformer_best.pt             ← (your model file — NOT uploaded to GitHub)
├── scaler.pkl                      ← (your scaler — NOT uploaded to GitHub)
├── diagnosis_subsystem_clf.pkl     ← (your classifier — NOT uploaded to GitHub)
└── diagnosis_subsystem_le.pkl      ← (your label encoder — NOT uploaded to GitHub)
```

## Running Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Make sure all 4 model files are in the same folder as app.py

# 3. Run
streamlit run app.py
```

## Deploying to Streamlit Community Cloud

### Option A — Models are small (< 100 MB total)
Upload everything including model files to GitHub, then deploy.

```bash
git init
git add app.py requirements.txt .streamlit/
# Add model files only if they are small enough
git add transformer_best.pt scaler.pkl diagnosis_subsystem_clf.pkl diagnosis_subsystem_le.pkl
git commit -m "Initial deployment"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

Then go to https://share.streamlit.io → New App → select your repo → Deploy.

### Option B — Models are large (> 100 MB)
Keep model files off GitHub. Download them at runtime from Google Drive.

1. Upload all 4 model files to Google Drive and set sharing to "Anyone with the link".

2. Add this to your requirements.txt:
   ```
   gdown
   ```

3. Add this download function at the top of app.py (after imports):
   ```python
   import gdown, os

   MODEL_FILES = {
       "transformer_best.pt":          "YOUR_GDRIVE_FILE_ID_1",
       "scaler.pkl":                   "YOUR_GDRIVE_FILE_ID_2",
       "diagnosis_subsystem_clf.pkl":  "YOUR_GDRIVE_FILE_ID_3",
       "diagnosis_subsystem_le.pkl":   "YOUR_GDRIVE_FILE_ID_4",
   }

   def download_models():
       for fname, fid in MODEL_FILES.items():
           if not os.path.exists(fname):
               gdown.download(f"https://drive.google.com/uc?id={fid}", fname, quiet=False)

   download_models()
   ```

4. Push only app.py, requirements.txt, and .streamlit/ to GitHub — no model files.

## Dashboard Sections

| Section | Description |
|---------|-------------|
| Header  | Project name, satellite status (green/red), UTC clock |
| ① Anomaly Detection | Reconstruction error, threshold bar, per-window chart |
| ② Fault Diagnosis | Predicted subsystem, faulted channel, confidence |
| ③ Telemetry Monitor | Per-channel plot with anomaly regions shaded red |
| ④ Subsystem Status | Subsystems 1, 3, 5, 6 — healthy/fault color coding |
| ⑤ AI Summary | Model names, F1, AUC, window/stride parameters |
| ⑥ Anomaly History | Filterable table of all anomalous windows |
