# Architecture Diagram

The project is a Python behavioral authentication prototype with a Flask web interface, optional FastAPI inference service, participant-level anomaly models, signed model artifacts, and SQLite or filesystem-based profile storage. The architecture separates presentation, request validation and authentication, model inference, training, integrity verification, and dataset processing.

## Application Architecture

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
~~~mermaid
flowchart TD
    subgraph Client["Client Layer"]
        Browser["Browser Dashboard"]
        Mobile["Trusted Mobile Client"]
    end
    subgraph Web["Web and API Layer"]
        Flask["Flask Application"]
        FastAPI["FastAPI Inference Service"]
        Auth["JWT and API Key Security"]
        Validation["Marshmallow Validation"]
        Limiter["Flask Limiter"]
    end
    subgraph Core["Behavioral Core"]
        Features["Feature Extraction"]
        Scoring["Anomaly Scoring"]
        Drift["Page Hinkley Drift Guard"]
        Enrollment["Enrollment Transaction"]
    end
    subgraph Training["Training Pipeline"]
        Dataset["Preprocessed Public Dataset"]
        Inspector["Dataset Inspector"]
        Preprocess["CSV Preprocessing"]
        SessionTrain["Participant Training"]
        Integrity["Model Signing and Verification"]
    end
    subgraph Data["Data and Artifact Storage"]
        ProfileDb[("SQLite Profile Database")]
        LegacyModel[("Signed Legacy JSON Model")]
        ParticipantModels[("Signed Participant Models")]
        Manifests[("Signed Profile Manifests")]
        Cache[("Feature Caches")]
    end
    subgraph Runtime["Deployment Infrastructure"]
        Gunicorn["Gunicorn WSGI Server"]
        Docker["Docker Container"]
        Redis[("Optional Redis Rate Limiting")]
    end

    Browser -->|"uses dashboard APIs"| Flask
    Mobile -->|"sensor feature requests"| Flask
    Mobile -->|"HTTP or WebSocket inference"| FastAPI
    Flask -->|"authenticates"| Auth
    FastAPI -->|"loads verified artifacts"| Integrity
    Flask -->|"validates JSON payloads"| Validation
    Flask -->|"applies request limits"| Limiter
    Limiter -.->|"distributed state"| Redis
    Flask -->|"extracts or receives features"| Features
    Features -->|"feature vectors"| Scoring
    Scoring -->|"legitimate or impostor decision"| Flask
    Flask -->|"verified enrollment"| Enrollment
    Enrollment -->|"samples and atomic update"| ProfileDb
    Enrollment -->|"replacement model"| LegacyModel
    Enrollment -->|"model creation"| Scoring
    ProfileDb -->|"training samples"| Scoring
    Drift -.->|"update guard decision"| Enrollment
    Dataset -->|"preprocessed session CSVs"| Inspector
    Inspector --> Preprocess
    Preprocess -->|"multimodal feature vectors"| SessionTrain
    SessionTrain -->|"trained profiles"| Integrity
    Integrity -->|"HMAC and SHA256 envelopes"| LegacyModel
    Integrity -->|"signed participant artifacts"| ParticipantModels
    Integrity -->|"signed manifest"| Manifests
    Manifests -->|"profile lookup"| Flask
    Manifests -->|"profile lookup"| FastAPI
    ParticipantModels -->|"verified per-user model"| Flask
    ParticipantModels -->|"verified per-user model"| FastAPI
    Cache -->|"session features"| SessionTrain
    SessionTrain -->|"cache writes"| Cache
    Gunicorn -->|"hosts"| Flask
    Docker -->|"runs"| Gunicorn
~~~

### Technology Stack Summary

| Layer | Technology | Version | Purpose |
|---|---|---|---|
| Presentation | HTML, CSS, JavaScript | Browser-native | Dashboard, participant selection, simulations, lock and unlock flow |
| Web API | Flask | 3.1.2 | Browser and legacy behavioral authentication endpoints |
| API security | PyJWT, Flask-Limiter, HMAC-SHA256 | 2.10.1 PyJWT, 3.12 Flask-Limiter | JWT or API-key authorization, rate limiting, artifact integrity |
| Validation | Marshmallow | 4.0.1 | Request shapes, numeric bounds, and finite-value checks |
| Alternative inference API | FastAPI, Uvicorn | FastAPI 0.115 or newer, Uvicorn 0.30 or newer | HTTP and WebSocket feature-vector inference |
| Modeling | NumPy, scikit-learn | NumPy 2.3.3, scikit-learn 1.7.2 | Mahalanobis, Isolation Forest, One-Class SVM, scaling |
| Training data | pandas, joblib | pandas 2.2 or newer, joblib 1.4 or newer | CSV preprocessing, caches, and serialized candidate models |
| Configuration | python-dotenv | 1.0.1 or newer | Environment and secret loading |
| Profile storage | SQLite | Python sqlite3 module | Legacy enrollment samples |
| Model storage | Signed JSON and joblib files | Project-defined formats | Versioned per-user models and manifests |
| Deployment | Gunicorn, Docker, Python | Python 3.12.9, Gunicorn 23.0.0 | Production WSGI and container runtime |
| Optional infrastructure | Redis | redis-py 5 or newer | Distributed Flask-Limiter state |

### Data Storage and External Services

The principal relational store is the SQLite `behavioral_profile.db`, which holds enrolled legacy feature samples. Runtime models are stored as HMAC-signed JSON for the legacy five-feature profile and as signed JSON manifests plus joblib or signed JSON participant artifacts in `trained_models/` and `trained_profiles/`. Training feature caches reduce repeated CSV extraction work. Redis is an optional external service used for shared Flask-Limiter state; the default development configuration uses in-memory rate-limit state. No third-party behavioral inference API is used.

### Key Architectural Decisions

- Per-participant anomaly detection is used so thresholds and models reflect an individual user's behavior rather than a global classifier.
- The Flask application validates and verifies authorization before enrollment, analysis, profile access, or adaptation.
- Model artifacts and manifests are integrity-protected with HMAC-SHA256 and, for joblib profiles, an additional SHA-256 model hash.
- Enrollment updates coordinate SQLite writes with model replacement in a transaction-style backup and rollback helper.

## Component Relationships

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
~~~mermaid
flowchart LR
    subgraph cPresentation["Presentation Layer"]
        cPage["index.html"]
        cDashboard["static app.js and CSS"]
        cBrowserAPI["Fetch API client"]
    end
    subgraph cWeb["Web and API Components"]
        cFlask["Flask routes"]
        cAuth["security.require_auth"]
        cValidation["validation schemas"]
        cLimiter["Flask-Limiter"]
        cFastAPI["FastAPI routes and WebSocket"]
    end
    subgraph cLogic["Business and Model Logic"]
        cFeature["feature extraction modules"]
        cModel["BehavioralAutoencoder"]
        cProfiles["IndividualBehaviorModel"]
        cDrift["PageHinkley and update guard"]
        cEnrollment["enrollment_transaction"]
    end
    subgraph cData["Data and Training Components"]
        cSqlite[("SQLite database")]
        cDataset["dataset inspector and preprocessing"]
        cTraining["train and train_public_dataset"]
        cArtifacts[("signed model artifacts")]
        cEvaluation["evaluation metrics"]
    end

    cPage -->|"loads dashboard"| cDashboard
    cDashboard -->|"HTTP requests"| cBrowserAPI
    cBrowserAPI -->|"enroll analyze profile update"| cFlask
    cFlask -->|"decorator checks"| cAuth
    cFlask -->|"rate limits"| cLimiter
    cFlask -->|"deserializes JSON"| cValidation
    cValidation -->|"validated payload"| cFlask
    cFlask -->|"features or raw sensors"| cFeature
    cFlask -->|"model training and score"| cModel
    cFlask -->|"participant profile lookup"| cProfiles
    cFlask -->|"persists samples"| cEnrollment
    cEnrollment -->|"transactional data write"| cSqlite
    cEnrollment -->|"backs up and replaces"| cArtifacts
    cModel -->|"anomaly decision"| cFlask
    cProfiles -->|"candidate algorithms"| cTraining
    cDataset -->|"session feature vectors"| cTraining
    cTraining -->|"evaluation reports"| cEvaluation
    cTraining -->|"signed outputs"| cArtifacts
    cArtifacts -->|"verified runtime model"| cModel
    cArtifacts -->|"verified participant model"| cFastAPI
    cDrift -.->|"guarded adaptation"| cEnrollment
    cBrowserAPI -.->|"Bearer or API key"| cAuth
    cFastAPI -->|"feature dict inference"| cProfiles
    cFastAPI -->|"WebSocket or HTTP result"| cBrowserAPI
~~~

### Component Inventory

| Component | Layer | Type | Responsibility |
|---|---|---|---|
| index.html | Presentation | Flask template | Renders the authentication dashboard and lock overlay |
| static app.js and CSS | Presentation | Browser assets | Calls APIs, renders scores, runs simulations, and locks or unlocks the session |
| Fetch API client | Presentation | JavaScript integration | Sends JSON requests and attaches bearer tokens or API keys |
| Flask routes | Web and API | Application controllers | Exposes enrollment, analysis, model update, and profile endpoints |
| security.require_auth | Web and API | Cross-cutting security | Verifies JWT claims or constant-time-matched API keys and required roles |
| validation schemas | Web and API | Input boundary | Validates feature dimensions, finite values, and enrollment shape |
| Flask-Limiter | Web and API | Cross-cutting middleware | Enforces endpoint-specific and global request limits |
| FastAPI routes and WebSocket | Web and API | Alternative API service | Provides HTTP and streaming participant feature-vector inference |
| feature extraction modules | Business and model logic | Feature pipeline | Converts sensors, touch, motion, event, and preprocessed session data into vectors |
| BehavioralAutoencoder | Business and model logic | Robust Mahalanobis model | Fits one model per subject, computes reconstruction distance, and returns anomaly scores |
| IndividualBehaviorModel | Business and model logic | Candidate model container | Supports Isolation Forest, One-Class SVM, and Mahalanobis participants |
| PageHinkley and update guard | Business and model logic | Drift and adaptation logic | Detects drift and blocks unsafe model updates |
| enrollment_transaction | Business and model logic | Transaction helper | Coordinates database writes and model replacement with rollback |
| SQLite database | Data and training | Relational data store | Stores legacy legitimate feature samples |
| dataset inspector and preprocessing | Data and training | Offline pipeline | Discovers approved preprocessed CSV sessions and cleans and synchronizes streams |
| train and train_public_dataset | Data and training | Offline trainer | Splits sessions, extracts features, trains profiles, and emits signed artifacts |
| signed model artifacts | Data and training | Integrity-protected storage | Stores HMAC envelopes, participant manifests, JSON models, and joblib models |
| evaluation metrics | Data and training | Assessment component | Calculates FAR, FRR, GAR, EER, ROC-AUC, and confusion matrix data |
