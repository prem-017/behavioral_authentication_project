# Implementation Plan: Behavioral Authentication Modernization

**Date**: 2026-10-31 | **Spec**: User-approved high, medium, and low priority modernization recommendations

## Summary

Modernize the behavioral authentication project from a browser-simulated prototype into a trusted, measurable, and scalable system. The implementation will unify preprocessing and participant training, add identity and device-bound enrollment, integrate independent evaluation and safe adaptation, introduce observability and managed storage, and improve continuous-monitoring UX.

## Technical Context

- **Language/Version**: Python 3.12
- **Primary Dependencies**: Flask 3.1, Flask-Limiter 3.12, FastAPI, Uvicorn, NumPy, pandas, scikit-learn, PyJWT, Marshmallow, joblib, Gunicorn
- **Storage**: SQLite during the prototype transition; PostgreSQL is the target for managed production storage
- **Artifact Storage**: Signed JSON manifests, HMAC-SHA256 envelopes, SHA-256 joblib verification, filesystem feature caches
- **Testing**: unittest, Flask test client, synthetic test datasets, isolated participant and session splits
- **Target Platform**: Docker container behind TLS; trusted mobile SDK and browser dashboard clients
- **Performance Goals**: Preserve low-latency inference, add bounded request processing, and avoid locking on a single borderline score
- **Constraints**: Do not expose the system directly to the internet; keep raw sensor data out of logs; preserve backward compatibility for legacy five-feature enrollment while migration proceeds

## Constitution Check

- Security before availability: pass. Authentication, identity binding, artifact verification, and secret rotation remain mandatory.
- Behavioral evidence over single-point decisions: pass. Continuous inference will aggregate multiple windows.
- Individualized models: pass. Per-participant profiles and calibrated thresholds remain the design basis.
- Evidence-based promotion: pass. Models can advance only after disjoint evaluation and rollback gates.
- Privacy minimization: pass. Store feature vectors and audit metadata rather than raw sensors when possible.
- Backward compatibility: pass during migration. Legacy Flask endpoints remain adapters with explicit deprecation status.

## Applied Guidelines

- Validate external payloads at the API boundary before feature conversion or model scoring.
- Keep secrets out of source files and runtime artifacts.
- Use constant-time comparisons and cryptographically signed model artifacts.
- Prefer schema versioning and explicit feature-name vectors over positional compatibility assumptions.
- Preserve enrollment and model replacement rollback behavior.
- Add observability without recording raw biometric samples.

## Implementation Steps

### Step 1: Establish the Modernization Foundation
- **Requirements**: REQ-001, REQ-002, REQ-003
- **Design inputs**: Architecture diagram, README production-refactor notes, current Flask and training entry points
- **Description**:
  1. Add a canonical feature-schema version and profile-manifest contract.
  2. Define configuration validation for JWT, API-key, HMAC, Redis, and database settings.
  3. Add production-safe health and startup checks.
  4. Establish compatibility rules that mark legacy endpoints as deprecated adapters.

### Step 2: Replace the Browser Prototype Sensor Path
- **Requirements**: REQ-001, REQ-004, REQ-005
- **Design inputs**: `static/app.js`, `validation.py`, `app.py`, architecture diagram
- **Description**:
  1. Remove random production feature generation.
  2. Define a mobile feature payload with device ID, session ID, capture time, schema version, and feature vector.
  3. Define encrypted transport and device attestation verification.
  4. Keep browser simulations only under a development-only flag.

### Step 3: Bind Enrollment and Identity
- **Requirements**: REQ-004, REQ-006
- **Design inputs**: `security.py`, `validation.py`, `profile_transaction.py`, `app.py`
- **Description**:
  1. Connect enrollment authorization to an external identity provider.
  2. Require JWT subject, enrollment user ID, device ID, and issuer consistency.
  3. Persist enrollment device metadata and timestamps in the target data store.
  4. Require review for new-device or cross-context enrollment.

### Step 4: Canonicalize Training and Preprocessing
- **Requirements**: REQ-007, REQ-008, REQ-009
- **Design inputs**: `train.py`, `train_public_dataset.py`, `preprocessing.py`, `feature_extraction.py`, `dataset_timestamps.py`, architecture diagram
- **Description**:
  1. Adopt `train.py` as the multimodal participant-profile implementation.
  2. Preserve `train_public_dataset.py` and the five-feature JSON adapter for legacy compatibility.
  3. Convert supported timestamps to epoch milliseconds.
  4. Reject inconsistent timestamp scales, non-monotonic streams, and incomplete schema axes.
  5. Add feature-schema and model-format version fields to profile manifests.

### Step 5: Add Independent Evaluation Gates
- **Requirements**: REQ-010, REQ-011
- **Design inputs**: `evaluation.py`, `train.py`, current dataset layout, architecture diagram
- **Description**:
  1. Support participant-disjoint, device-disjoint, session-disjoint, and time-disjoint evaluation.
  2. Report FAR, FRR, GAR, EER, ROC-AUC, confidence intervals, confusion matrices, and participant distributions.
  3. Add impossible-value, malformed-stream, cross-user, and adversarial test vectors.
  4. Block model promotion unless configured acceptance gates pass.

### Step 6: Integrate Safe Adaptive Model Updates
- **Requirements**: REQ-006, REQ-012, REQ-013
- **Design inputs**: `drift.py`, `model_store.py`, `profile_transaction.py`, `app.py`
- **Description**:
  1. Connect Page-Hinkley drift observations to profile update decisions.
  2. Require sufficient recent genuine evidence and no contradicting impostor evidence.
  3. Require manual approval on drift alarms.
  4. Version candidate models and rollback automatically after failed evaluation.
  5. Add model version and evaluation summary to operational telemetry.

### Step 7: Add Managed Storage and Auditability
- **Requirements**: REQ-014, REQ-015
- **Design inputs**: Current SQLite usage, enrollment transaction, architecture diagram
- **Description**:
  1. Create PostgreSQL schemas for users, devices, enrollment sessions, model versions, audit events, and profile references.
  2. Keep artifact objects separate from mutable audit metadata.
  3. Add migration scripts and compatibility adapters for SQLite prototype data.
  4. Use database encryption, TLS connections, and encrypted backups.

### Step 8: Add Continuous Inference Controls
- **Requirements**: REQ-016, REQ-017
- **Design inputs**: Flask analysis route, FastAPI WebSocket route, `app.js`
- **Description**:
  1. Aggregate evidence over multiple feature windows before lock decisions.
  2. Define warning, step-up authentication, and lock risk policies.
  3. Support queue-backed or streaming processing when deployment volume warrants it.
  4. Return model version, window count, confidence, and decision reason.

### Step 9: Improve Reliability, Operations, and UI
- **Requirements**: REQ-018, REQ-019, REQ-020, REQ-021
- **Design inputs**: `static/app.js`, deployment files, `gunicorn.conf.py`, Dockerfile
- **Description**:
  1. Add request retries, pending states, explicit API error categories, and WebSocket reconnection.
  2. Add structured request and model decision logs without raw sensor values.
  3. Export Prometheus-compatible metrics and operational alerts.
  4. Move keys to a cloud secrets manager with staged key rotation.
  5. Add liveness, readiness, and model-load health checks.

### Step 10: Deliver Explainability and Usability
- **Requirements**: REQ-021, REQ-022
- **Design inputs**: Browser dashboard and model score APIs
- **Description**:
  1. Return feature-level contribution metadata when it can be produced safely.
  2. Show score history, calibration status, and selected model version in the dashboard.
  3. Add accessibility, keyboard, and unusual-device-placement usability checks.
  4. Publish deployment, rollback, incident, and model-rotation runbooks.

## Project Structure

```text
.github/modernize/behavioral-authentication-plan/
  plan.md
  checkpoints/
    spec-to-plan.yaml
    plan-to-tasks.yaml
app.py                         # legacy Flask adapter and modernized API routes
security.py                    # identity, JWT, API-key, and role enforcement
validation.py                  # schema-versioned request validation
model_store.py                 # signed model and artifact integrity
preprocessing.py               # canonical input validation
dataset_timestamps.py          # canonical timestamp synchronization
feature_extraction.py          # multimodal feature extraction
train.py                       # canonical participant trainer
train_public_dataset.py        # compatibility trainer for five-feature profiles
inference.py                   # FastAPI and WebSocket inference
drift.py                       # drift detection and adaptation guard
profile_transaction.py         # coordinated profile and database updates
static/app.js                  # browser client and monitoring state
templates/index.html           # dashboard and lock UI
migrations/                    # managed database migration scripts
tests/                         # API, model, data, security, drift, and evaluation tests
```

## Testing Strategy

- **appType**: Mixed server-rendered HTML, Flask API, FastAPI HTTP, and WebSocket service
- **Critical user journeys**:
  1. Identity-authorized enrollment on a trusted device
  2. Legitimate window analysis and repeated-window access decision
  3. Cross-user or adversarial window rejection and session lock
  4. Safe model update, promotion, rollback, and model manifest verification
  5. Network failure, authentication failure, profile drift alarm, and UI recovery
- **primaryValidationStack**: unittest plus Flask and FastAPI test clients; Docker for PostgreSQL and Redis; browser automation for the dashboard
- **fallbackMatrix**:
  - database-tier: PostgreSQL container -> SQLite only for development compatibility
  - browser-tier: Playwright -> Flask test-client UI-state tests and accessibility static validation
  - streaming-tier: WebSocket integration -> HTTP polling and bounded batching
- **Environment requirements**: Docker, Python 3.12, PostgreSQL, Redis, TLS certificate for staged deployment, browser automation
- **knownGaps**: Browser simulation is not a substitute for real mobile-device sensor and attestation validation
- **Test data strategy**: Generate unique synthetic identities and devices per test; isolate temporary databases and artifact directories; clean up after each run
- **Acceptance criteria**: Security and schema tests pass; independent evaluation gates meet approved FAR/FRR targets; model updates roll back on any failed gate; no raw sensor data appears in application logs
- **Validation review expectations**: Confirm model versions are visible, artifact integrity is enforced, enrollment is identity and device bound, and continuous decisions aggregate evidence rather than reacting to one sample

## Implementation Tasks

### Phase 1: Setup and Compatibility Baseline

- [ ] T001 [Plan:1.1] Add a canonical profile and feature-schema contract in `validation.py` and `model_store.py`.
- [ ] T002 [P] [Plan:1.2] Add startup validation for JWT, API-key, HMAC, Redis, database, and model environment settings in `app.py`.
- [ ] T003 [P] [Plan:1.3] Add liveness and readiness checks to `app.py` and `inference.py`.
- [ ] T004 [P] [Plan:1.2] Add `.env.example` entries and production startup documentation to `README.md`.
- [ ] T005 [Plan:1.4] Mark legacy five-feature Flask paths as compatibility adapters in `app.py` and `README.md`.

### Phase 2: Foundational Data and Training Contracts

- [ ] T006 [Plan:4.1,4.2] Define epoch-millisecond timestamp conversion and monotonic-stream validation in `dataset_timestamps.py`.
- [ ] T007 [Plan:4.3,4.5] Add feature-schema-version fields and named-vector validation to `feature_extraction.py`, `preprocessing.py`, and `model_store.py`.
- [ ] T008 [Plan:4.1] Adopt `train.py` as the primary multimodal training entry point and document compatibility behavior in `train.py` and `README.md`.
- [ ] T009 [Plan:4.2] Preserve legacy JSON training in `train_public_dataset.py` with an explicit compatibility manifest format.
- [ ] T010 [Plan:7.2] Create SQLite-to-managed-storage migration interfaces in the enrollment transaction and storage modules.

### Phase 3: Identity and Trusted Sensor Path

- [ ] T011 [Plan:2.1,2.4] Remove synthetic feature generation from the production browser path in `static/app.js`.
- [ ] T012 [Plan:2.2] Add schema-versioned mobile feature request validation to `validation.py` and `app.py`.
- [ ] T013 [Plan:2.3] Add external identity-provider claims validation and device attestation verification to `security.py`.
- [ ] T014 [Plan:3.1,3.2] Bind JWT subject, user ID, device ID, issuer, and enrollment windows in `app.py`.
- [ ] T015 [Plan:3.3] Persist enrollment device metadata and timestamps in the profile transaction path.
- [ ] T016 [Plan:3.4] Add administrator approval and new-device enrollment review to `app.py` and the operator runbook.

### Phase 4: Independent Evaluation and Safe Adaptation

- [ ] T017 [Plan:5.1] Add participant-, device-, session-, and time-disjoint split support to `train.py`.
- [ ] T018 [Plan:5.2] Extend `evaluation.py` to publish confidence intervals and participant-level score distributions.
- [ ] T019 [Plan:5.3] Add malformed, impossible, cross-user, and adversarial feature tests under `tests/`.
- [ ] T020 [Plan:5.4] Add model-promotion gates and minimum FAR/FRR thresholds to `train.py` and `train_public_dataset.py`.
- [ ] T021 [Plan:6.1,6.2] Integrate `drift.py` with a profile update workflow in `app.py` and `profile_transaction.py`.
- [ ] T022 [Plan:6.3,6.4] Add manual drift approval, candidate model versioning, evaluation rollback, and audit output.

### Phase 5: Managed Storage and Inference Controls

- [ ] T023 [Plan:7.1,7.3] Add PostgreSQL migration scripts for users, devices, enrollment sessions, model versions, and audit events under `migrations/`.
- [ ] T024 [Plan:7.4] Add encrypted database connection configuration and backup procedures to deployment documentation.
- [ ] T025 [Plan:8.1] Aggregate multiple feature windows before lock decisions in `app.py` and `inference.py`.
- [ ] T026 [Plan:8.2] Add warning, step-up, and lock risk policies to `app.py` and `static/app.js`.
- [ ] T027 [Plan:8.3] Add a bounded queue-backed or streaming inference path to `inference.py` only when deployment scale requires it.

### Phase 6: Operations, UI, and Explainability

- [ ] T028 [P] [Plan:9.1] Add retry, backoff, pending-state, and error-category handling to `static/app.js`.
- [ ] T029 [P] [Plan:9.2] Add structured redacted authentication logs to `app.py` and `inference.py`.
- [ ] T030 [P] [Plan:9.2] Add Prometheus-compatible metrics and alerts for decisions, latency, drift, and artifact failures.
- [ ] T031 [P] [Plan:9.3] Configure secrets-manager integration and staged key rotation in `security.py`, `model_store.py`, and deployment configuration.
- [ ] T032 [Plan:9.4] Add Redis TLS and trusted-proxy guidance to deployment configuration and `gunicorn.conf.py`.
- [ ] T033 [Plan:10.1] Add safe feature-contribution metadata to analysis responses in `app.py` and `inference.py`.
- [ ] T034 [Plan:10.2] Display score history, calibration status, and model version in `static/app.js` and `templates/index.html`.
- [ ] T035 [Plan:10.3] Add accessibility and keyboard usability checks under `tests/`.
- [ ] T036 [Plan:10.4] Add deployment, incident-response, rollback, and model-rotation runbooks under project documentation.

## Requirement Mapping

| REQ ID | Description | Plan Items | Implementation Evidence |
|---|---|---|---|
| REQ-001 | Replace production browser simulation with trusted sensor data | 2.1, 2.2, 2.4 | Development-only simulation guard in `static/app.js`; mobile payload validation in `validation.py` |
| REQ-002 | Encrypt mobile-to-server feature transport | 1.1, 2.3, 9.4 | TLS deployment configuration; attestation and JWT checks in `security.py` |
| REQ-003 | Collect all supported behavioral modalities | 2.2 | Schema-versioned sensor and touch payloads in `validation.py` |
| REQ-004 | Verify identity, device, subject, and enrollment consistency | 2.3, 3.1, 3.2, 3.3 | Identity-provider claims and device binding in `security.py` and `app.py` |
| REQ-005 | Protect capture timestamps and sensor schema integrity | 2.2, 4.3, 4.4 | Timestamp and schema validation in `dataset_timestamps.py` and `validation.py` |
| REQ-006 | Enforce administrator review for unexpected enrollment or updates | 3.4, 6.3 | Approval workflow and drift-alarm guard |
| REQ-007 | Use one primary multimodal training implementation | 4.1, 4.2 | `train.py` primary trainer; legacy adapter in `train_public_dataset.py` |
| REQ-008 | Standardize feature vectors and profile manifests | 4.3, 4.5 | Schema and version fields in profile manifests |
| REQ-009 | Reject mixed timestamp scales and invalid sensor streams | 4.3, 4.4 | Stream validation in `dataset_timestamps.py` and `preprocessing.py` |
| REQ-010 | Evaluate models with participant, device, session, and time splits | 5.1 | Disjoint split implementation in `train.py` |
| REQ-011 | Report comprehensive security and calibration metrics | 5.2, 5.4 | FAR, FRR, GAR, EER, ROC-AUC, confidence intervals in `evaluation.py` |
| REQ-012 | Require evidence gates before adaptive updates | 6.1, 6.2, 6.4 | Drift guard and model promotion checks |
| REQ-013 | Version and rollback candidate models safely | 6.3, 6.4 | Signed candidate manifests and rollback in `profile_transaction.py` |
| REQ-014 | Move mutable profile data and devices to managed storage | 7.1, 7.3 | PostgreSQL migration scripts under `migrations/` |
| REQ-015 | Maintain immutable audit and artifact metadata | 7.2, 7.4 | Audit schemas and integrity verification |
| REQ-016 | Aggregate evidence before lock decisions | 8.1, 8.2 | Multi-window policy in `app.py`, `inference.py`, and `static/app.js` |
| REQ-017 | Support warning, step-up, lock, and streaming controls | 8.2, 8.3 | Risk policies and optional streaming inference |
| REQ-018 | Improve API and UI failure handling | 9.1 | Retry, state, and WebSocket recovery behavior |
| REQ-019 | Add redacted operational observability | 9.2 | Structured logs and decision metrics |
| REQ-020 | Protect and rotate deployment secrets | 9.3, 9.4 | Secrets-manager and key-rotation configuration |
| REQ-021 | Provide model explainability, health, and usability information | 10.1, 10.2, 10.3, 1.3 | Health endpoints, feature contributions, dashboard status, accessibility tests |
| REQ-022 | Document operations and recovery procedures | 10.4 | Deployment and incident runbooks |

## Complexity Tracking

| Violation | Why Needed | Simpler Alternative Rejected Because |
|---|---|---|
| Dual legacy and multimodal trainers during migration | Existing deployments use different profile schemas | Immediate removal would break compatibility and require a single deployment cutover |
| PostgreSQL migration plus SQLite compatibility | The prototype is SQLite-based and the production target is managed storage | Direct PostgreSQL cutover would remove prototype fallback and increase release risk |
