# Behavioral Authentication Prototype

This repository contains a simulated browser dashboard and two Python inference
paths for research and development. It is **not production-ready**: a trusted
mobile capture/attestation client, identity-provider integration, legal/privacy
approval, and independent real-device evaluation are still required.

## Architecture

- **Flask** serves the development-only dashboard and the legacy JSON API.
  New enrollments are scoped to the verified JWT subject and stored as derived
  feature vectors in SQLite. Raw sensor payloads are processed in memory.
- **FastAPI** serves authenticated HTTP and WebSocket inference for models
  produced by `train.py`.
- **`feature_pipeline.py`** defines the shared `motion-window-v1` contract for
  training and both inference paths: seven named features from accelerometer
  and gyroscope samples, with explicit missing-modality indicators.
- **`train_public_dataset.py`** is a compatibility trainer that emits signed
  JSON Mahalanobis profiles. **`train.py`** compares the supported individual
  anomaly models and emits integrity-checked joblib profiles for FastAPI.
- **`model_store.py`** signs profile/manifests with HMAC-SHA256 and verifies
  model hashes. Keep the signing key outside source control.

The browser dashboard generates synthetic example features only for local
demonstration. It does not collect device sensors and must not be presented as
real biometric authentication.

## Local development

Use Python 3.12 or newer and install the pinned dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:FLASK_ENV = "development"
python app.py
```

The Flask development server binds to `127.0.0.1`. Open
`http://127.0.0.1:5000`; a random server-side session permits the demo API calls.
No shared API key is inserted into browser HTML. To access the prototype from
another device, explicitly set `ALLOW_EXTERNAL_BIND=1` and `FLASK_HOST` after
considering the network exposure; that demo mode is not suitable for production.

## Feature windows and model training

The default window is 256 aligned sensor samples with a 128-sample stride.
Override `--window-size` and `--window-stride` to change it. The timestamped CSV
trainer aligns streams within its configured jitter tolerance; sessions with
fewer than five usable chronological sessions are not treated as independently
evaluated profiles. Missing accelerometer or gyroscope input is represented by
an explicit indicator; it is not silently treated as an ordinary zero reading.

Place the dataset under `public_dataset/` only after confirming its source,
license, consent, and redistribution terms. Then run:

```powershell
$env:MODEL_MANIFEST_HMAC_KEY = "<random-secret-at-least-32-bytes>"
python train_public_dataset.py --dataset public_dataset --output trained_models
python train.py --dataset public_dataset --output trained_profiles --workers 4
```

The trainers split chronologically by session into training, model-selection,
calibration, and untouched test partitions. Calibration and test impostors are
drawn from other participants' corresponding partitions where available. FAR,
FRR, EER, ROC-AUC, and session-cluster bootstrap 95% intervals are reported
only when their required input classes and test sessions exist. The bootstrap
accounts for dependence between overlapping windows. A single-participant
dataset cannot support impostor evaluation; the output marks this limitation
instead of fabricating a score.

Session ordering uses the numeric `_session_N` suffix as a chronological proxy.
Verify that this ordering is valid for the source dataset before relying on
results. The repository does not contain independent device splits or establish
real-world FAR/FRR performance.

Legacy SQLite rows without a verified owner remain unassigned and are excluded
from user profiles. Existing model artifacts without the current named-feature
schema and window-size metadata are rejected; retrain from properly authorized
source data rather than guessing ownership or migrating an incompatible model.

## API authentication

For production, Flask and FastAPI require a JWT signed with a configured
algorithm (default `RS256`) and carrying `sub`, `exp`, and, when configured,
matching `iss` and `aud` claims. The Flask enrollment route also requires the
`enroll` role, a matching `user_id`, and a `device_id` claim matching the
request. The identity provider must verify the device claim; this repository
does not implement device attestation. FastAPI inference requires `analyze` or
`admin` in `roles` and restricts non-admin users to the model whose participant
ID matches the JWT subject. WebSocket clients must send a Bearer token in the
`Authorization` header; tokens are not accepted in URLs.

### Flask endpoints

- `POST /api/enroll` — authenticated enrollment; body includes `user_id`,
  `device_id`, `feature_schema_version`, `window_size`, and at least 20 named
  feature windows.
  A profile becomes available after at least 25 stored windows.
- `POST /api/analyze` — authenticated analysis using a named feature vector or
  validated accelerometer/gyroscope samples.
- `GET /api/profile` — only the authenticated user's profile in production.
- `DELETE /api/profile` — delete the authenticated user's stored samples and
  model.
- `POST /api/update-model` — admin-only retraining for the selected subject.
- `GET /health/live` and `GET /health/ready` — liveness and SQLite readiness.

Feature-vector requests use the following shape:

```json
{
  "feature_schema_version": "motion-window-v1",
  "window_size": 256,
  "features": {
    "accel_magnitude_mean": 1.0,
    "accel_magnitude_std": 0.1,
    "gyro_magnitude_mean": 0.5,
    "gyro_magnitude_std": 0.05,
    "accel_jerk_rms": 0.02,
    "accelerometer_missing": 0,
    "gyroscope_missing": 0
  }
}
```

`window_size` must match the profile's training configuration. Raw sensor
requests must contain exactly that many timestamp-aligned samples. Clients
should extract one feature vector for each window using the shared feature
contract; the WebSocket endpoint accepts repeated per-window vectors.

### FastAPI endpoints

`inference.py` loads the signed `trained_profiles/profiles.json` manifest when
the application starts. It exposes:

- `GET /health` — readiness of the inference model service.
- `POST /api/analyze/{participant_id}` — JWT-authenticated feature analysis.
- `WS /ws/analyze/{participant_id}` — JWT-authenticated streaming analysis.

Both inference routes accept `feature_schema_version`, `window_size`, and the
complete named `features` object shown above. Configure the profile location with
`BEHAVIORAL_PROFILES_DIR`. Production request limits use Redis; configure
`RATELIMIT_STORAGE_URL` with authenticated TLS Redis and tune
`FASTAPI_RATE_LIMIT_PER_MINUTE` as needed.

## Configuration and secrets

Copy `.env.example` only as a configuration template; its values are
placeholders, not usable secrets. Production startup requires:

- `JWT_PUBLIC_KEY` (PEM contents or path), `JWT_ISSUER`, `JWT_AUDIENCE`, and
  `JWT_ALGORITHMS`.
- `MODEL_MANIFEST_HMAC_KEY` with at least 32 bytes of unpredictable entropy.
- `RATELIMIT_STORAGE_URL` using `redis://` or preferably `rediss://`.
- Optional `AUTH_API_KEYS_JSON` only for server-side clients; never embed an API
  key in browser code.

Provide secrets with an approved secret manager or read-only secret mount.
Rotate any credentials that may have been committed or shared. Do not send raw
sensor records or credentials to logs.

## Privacy, licensing, and retention

Behavioral sensor patterns and derived profiles can be biometric or
participant-linked data. This repository does **not** establish the included
dataset's license, participant consent, legal basis, or redistribution rights;
obtain and record those facts before training, publishing, or deployment.
Do not infer consent from public availability. Keep raw datasets, feature
caches, SQLite records, and trained profiles out of Git and Docker build
contexts; the repository ignore files exclude them by default.

The application stores derived feature vectors, user identifiers, hashed
device identifiers, and timestamps for enrollment. `DELETE /api/profile`
removes one authenticated user's stored feature rows and model. To apply a
scheduled retention period,
set `BEHAVIORAL_DATA_RETENTION_DAYS` and run:

```powershell
python data_retention.py
```

Or specify the period directly:

```powershell
python data_retention.py --retention-days 365
```

The script deletes expired rows and invalidates affected models. Configure
backups, filesystem permissions, encryption at rest, and deletion propagation
to backups in the deployment environment. Those controls and legal/ethical
approvals are not implemented or verified here.

## Docker

The container binds Gunicorn to `0.0.0.0:8000` inside the container while
non-container local development remains loopback-only. A health check probes
`/health/ready`.

```powershell
docker build -t behavioral-auth .
docker run --rm -p 8000:8000 --env-file .env `
  --mount type=bind,source="$((Resolve-Path .\secrets\jwt_public.pem).Path)",target=/run/secrets/jwt_public.pem,readonly `
  behavioral-auth
```

Before running, replace every placeholder in `.env`, provide an accessible
Redis service, and verify that the mounted key and secret configuration are
correct. The Docker build intentionally excludes local datasets, credentials,
SQLite files, and trained artifacts. Mount only explicitly approved model
artifacts where the deployment requires them.

## Tests and release checks

Run the unit and integration tests with:

```powershell
python -m unittest discover -s tests -v
```

The suite covers profile isolation and migration, JWT/API authorization,
WebSocket denial, feature-contract equivalence, malformed sensor handling,
independent split behavior, retention deletion, configuration defaults, and
documentation/container checks. A successful unit suite does not establish
security certification, dataset permission, real-device performance, or
production readiness.
