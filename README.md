<<<<<<< HEAD
# Continuous Behavioral Authentication for Smartphones

## Features
- Simulated accelerometer, gyroscope, magnetometer and touchscreen events
- Synchronization, noise filtering and sliding-window segmentation
- Swipe velocity, tap pressure, stroke curvature, hold time and orientation micro-dynamics
- User enrollment and behavioral profile database (SQLite)
- Neural-network autoencoder trained on legitimate behavior, with reconstruction error used for anomaly detection
- Real-time anomaly score with a threshold calibrated from each participant's behavior
- Session lock when impostor behavior is detected, with legitimate-behavior verification required to unlock the web prototype
- Periodic model update endpoint

## Run

Raw behavioral data, the SQLite profile database, trained profiles/models, and
local environment files are intentionally excluded from Git. Obtain and place
the dataset under `public_dataset/` only if its license and consent terms permit
your use; copy `.env.example` to `.env` for local configuration. Do not commit
real credentials or participant data.

```bash
pip install -r requirements.txt
python train_public_dataset.py
python app.py
```

Open `http://127.0.0.1:5000`

## Android/mobile browser

The Flask server listens on `0.0.0.0`, so an Android phone can open the prototype
over the same Wi-Fi network:

```powershell
python app.py
```

1. Find the PC's IPv4 address with `ipconfig`.
2. On the Android phone, open `http://<PC-IP>:5000`.
3. In Chrome, open the browser menu and choose **Install app** or **Add to Home screen**.

For Android sensor access, device-motion and device-orientation APIs require
HTTPS in modern browsers, or a trusted localhost/secure context. Expose the
prototype through HTTPS or an Android WebView/native wrapper before using real
sensor data. The current mobile interface remains a simulation-backed web
prototype and does not require a native APK.

## Cleanup

Preview stale temporary files and feature-cache entries before deleting them:

```powershell
python cleanup_project.py --dry-run
python cleanup_project.py --dry-run --age-days 30
```

Delete files older than the configured age (7 days by default):

```powershell
python cleanup_project.py
```

Additional options:

```powershell
python cleanup_project.py --age-days 14
python cleanup_project.py --python-caches
python cleanup_project.py --clear-feature-caches --dry-run
python cleanup_project.py --clear-feature-caches
```

The cleaner does not scan raw datasets, `.git`, `.github`, virtual environments, source/configuration files, or trained model directories. Model files in `trained_models/` and `trained_profiles/` are protected. The temporary-file pass only removes stale `.tmp`, `.tmp.npz`, and `.temp` files.

The trainer streams sensor CSVs (including sessions stored under `preprocessed/`)
under `public_dataset/`, extracts five
accelerometer/gyroscope features from 256-row windows, and creates a separate
neural autoencoder profile for each participant in `trained_models/`. Each
autoencoder learns to reconstruct that participant's normal behavior; unusually
high reconstruction error is treated as anomalous. It reserves
the last 20% of each participant's sessions for validation; the app's simulation
buttons use held-out samples from the selected participant (or another
participant for the impostor simulation). Training processes the full dataset
and may take some time.

## Production Refactor

This branch contains a security and model-integrity hardening pass:

- Mutating and analysis APIs require either an RS256 JWT or a constant-time-matched API key.
- The `/api/sample` held-out-sample endpoint has been removed.
- Analysis/enrollment payloads are validated for shape, finite values, and ranges.
- Models use native signed JSON (`behavioral-mahalanobis-v1`) and no longer use Python pickle loading.
- Model and manifest artifacts are protected with an HMAC-SHA256 envelope; model artifacts can also be verified with SHA-256.
- Dataset streams are matched by timestamp and jitter tolerance instead of index-only file concatenation.
- Page-Hinkley drift detection and an enrollment-update guard are provided for controlled model adaptation.

### Setup

1. Generate a JWT key pair and an independent 32-byte-or-longer signing key.
2. Copy `.env.example` to `.env` and configure `JWT_PUBLIC_KEY`, `MODEL_MANIFEST_HMAC_KEY`, Redis limits, and API roles.
3. Install pinned dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Train signed models:

   ```powershell
   $env:MODEL_MANIFEST_HMAC_KEY = "<secret>"
   python train_public_dataset.py
   ```

5. Start locally for development or behind TLS in production:

   ```powershell
   $env:FLASK_ENV = "development"
   python app.py
   ```

   Production on Linux:

   ```bash
   gunicorn --config gunicorn.conf.py app:app
   ```

Terminate TLS at Nginx/Ingress and forward only `X-Forwarded-Proto` from a trusted proxy. Rate-limit state should use `RATELIMIT_STORAGE_URL=redis://...` with authentication/TLS. Store private keys, API keys, and HMAC secrets in a secret manager; never commit them.

Enrollment and adaptation require a separately verified identity provider. The API accepts JWT subjects matching `user_id`, or an `admin` role; sensor samples must originate from the verified mobile device and be captured through a trusted mobile SDK rather than browser simulation data.

## API
- `POST /api/enroll` – train/retrain the legitimate-user profile
- `POST /api/analyze` – analyze one feature vector; include `user_id` for a trained dataset profile
- `POST /api/update-model` – periodic model update
- `GET /api/profile` – profile/model status and trained participant profiles; add `?user_id=<participant>` to get that participant's calibrated threshold

This is a web prototype and must not be exposed directly to the internet. Production should add real mobile sensor SDKs, verified enrollment, independent-device evaluation, TLS termination, and secrets-backed authorization.

## Preprocessed multimodal training pipeline

The pipeline intentionally reads only CSV files under a session `preprocessed` directory. Raw files and files outside that directory are never used.

### Files

- `dataset_inspector.py` recursively discovers participants/sessions and reports schemas, missing, empty and corrupted files.
- `preprocessing.py` reads approved preprocessed CSV files and cleans invalid rows/timestamps.
- `feature_extraction.py` extracts features supported by each actual schema.
- `train.py` performs earlier-session training and later-session validation with individual genuine-user models.
- `behavioral_model.py` contains Mahalanobis, Isolation Forest and One-Class SVM implementations.
- `evaluation.py` calculates FAR, FRR, GAR, EER, ROC-AUC and confusion matrices.
- `model_store.py` signs JSON manifests and verifies joblib model SHA-256 hashes.
- `inference.py` provides a reusable inference service, FastAPI HTTP routes and WebSocket streaming.
- `trained_profiles/` contains one model directory per trained participant plus `profiles.json`.

### PowerShell setup and inspection

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

$env:MODEL_MANIFEST_HMAC_KEY = "<independent-secret-at-least-32-characters>"
python dataset_inspector.py --dataset public_dataset --report dataset_inspection_report.json
```

### Training

```powershell
python train.py --dataset public_dataset --output trained_profiles --workers 8
```

Participant sessions are discovered recursively. The pipeline uses an 80/20 session split ordered by session number: earlier sessions train each profile and later sessions validate it. Impostor validation uses held-out sessions from other participants. Random seeds are fixed where supported, but negative sample availability and session counts determine whether EER or ROC-AUC can be calculated.

### FastAPI integration

```powershell
$env:BEHAVIORAL_PROFILES_DIR = "trained_profiles"
uvicorn inference:app --host 127.0.0.1 --port 8000
```

Example:

```text
POST http://127.0.0.1:8000/api/analyze/207969
WebSocket ws://127.0.0.1:8000/ws/analyze/207969
```

The HTTP and WebSocket bodies use a feature-name dictionary produced by `feature_extraction.py`. Missing supported features are filled with zero; calling clients should send all names from `trained_profiles/profiles.json`.

### Model output structure

```text
trained_profiles/
  profiles.json
  .feature_cache/
    <participant_id>/
      <session_name>.json
  <participant_id>/
    profile.json
    isolation_forest.joblib
    one_class_svm.joblib
    mahalanobis.joblib
dataset_inspection_report.json
```

The actual selected model depends on validation EER and inference latency. The remaining candidate models are retained for comparison reports.

### Folder structure

```text
dataset_inspector.py
preprocessing.py
feature_extraction.py
train.py
behavioral_model.py
model_store.py
evaluation.py
inference.py
requirements.txt
public_dataset/
  <participant_id>/
    <participant_session>/
      preprocessed/
        Accelerometer.csv
        Activity.csv
        Gyroscope.csv
        KeyPressEvent.csv
        Magnetometer.csv
        OneFingerTouchEvent.csv
        PinchEvent.csv
        ScrollEvent.csv
        StrokeEvent.csv
```

### Observed inspection result

An inspection of the included dataset found 100 participant directories and 2247 directories containing a `preprocessed` session folder. It found 2246 complete Accelerometer, Gyroscope, Magnetometer, Activity and OneFingerTouchEvent files; KeyPressEvent, PinchEvent, ScrollEvent and StrokeEvent contain placeholder or empty files in some sessions. Modality-specific feature extraction is therefore conditional on the real schema and usable rows.
=======
# behavioral_authentication_project
Continuous behavioral authentication prototype for smartphones using simulated sensor/touch input, user-specific neural autoencoders, and anomaly detection.
>>>>>>> 95ef166329c902a54653bccb820ac4479a856e41
