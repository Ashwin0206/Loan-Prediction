# LoanLens AI — Decision Studio

An academic full-stack demonstration of a loan approval classifier using a scikit-learn Decision Tree. The React client and FastAPI service run separately. The interface uses translucent glass surfaces over a cool, low-contrast workspace.

> **Educational use only.** The active loan-form model starts on synthetic examples generated locally. The separately sourced UCI public benchmark is about credit-card application approval, with anonymized fields; it is not a loan dataset. Neither model or its metrics is suitable for lending, underwriting, or individual financial decisions. Estimated class probability may not be calibrated. Do not upload sensitive personal data.

## Start locally (Windows)

1. In a terminal, install backend packages: `cd backend`, `python -m venv .venv`, `.venv\Scripts\python -m pip install -r requirements.txt`.
2. Install frontend packages: `cd ..\frontend`, `npm.cmd install`.
3. Run `start.bat` from the project root, or start each service separately:
   - Backend: `cd backend` then `.venv\Scripts\python run.py`
   - Frontend: `cd frontend` then `npm.cmd run dev`
4. Open http://localhost:5173. Swagger is at http://localhost:8000/docs.

The API creates the synthetic teaching CSV, imports the bundled UCI archive into its own CSV, a SQLite database and a persisted Joblib model on first launch. Uploads are staged separately. The app never replaces the active model unless you explicitly request training/activation; the UCI model is always stored as a separate benchmark. To point the UI to another API URL, set `VITE_API_URL` before starting Vite (for example `http://localhost:8000/api`).

## Features

- Overview with actual local prediction counts and holdout metrics.
- Application form backed by a trained estimator, class probability, and exact decision path.
- Model insights with macro-F1 GridSearchCV, stratified five-fold scores, train/test gap, ROC and precision-recall curves, confusion matrix, class report, feature importance, and an expandable actual decision tree.
- Searchable, paginated SQLite history and prediction details.
- Dataset CSV validation, preview and missing-value counts.
- Responsive navigation and glassmorphism design.

## Architecture

```mermaid
flowchart LR
  UI[React + Vite client] -->|JSON / multipart| API[FastAPI REST API]
  API --> PIPE[sklearn preprocessing + Decision Tree pipeline]
  PIPE --> JOBLIB[Joblib model and metadata]
  API --> DB[(SQLite prediction history)]
  CSV[CSV dataset] --> API
  API --> UI
```

## Data, training, and limitations

The seeded local dataset has 900 generated loan-shaped examples. The UCI Credit Approval dataset is independently sourced and licensed CC BY 4.0, but its anonymized fields concern credit-card application acceptance. These sources are identified separately in Dataset management and in [dataset provenance](docs/data-provenance.md). The UCI benchmark is never made the active loan model because its schema is unrelated to the existing form. Kaggle's popular Loan Prediction Problem Dataset reports an unknown license and is not redistributed here. Uploaded compatible CSVs need the exact loan feature schema and both `Y` and `N` target classes (or `Approved` and `Not Approved`); extra columns are rejected to avoid unnoticed leakage or protected-feature inclusion. Upload validation stages files without changing the active model. Activation requires a separate explicit training action, and the old model remains available if training fails.

Numerical values use median imputation and categorical values use most-frequent imputation plus one-hot encoding. These steps live inside the sklearn pipeline and are fit separately in each CV training fold; the final holdout is a stratified 75/25 split with seed 42. GridSearchCV uses shuffled stratified five-fold CV and macro F1 refitting over Gini/entropy, depth, minimum split/leaf, and class-weight choices. Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, classification report, ROC/PR coordinates, per-fold CV scores, class distributions, and train/test gaps come from model predictions. Numeric tree splits remain in original units. These metrics remain dataset-specific and cannot indicate real-world performance or fairness.

Decision trees recursively split features to improve class purity. Entropy is `-Σ pᵢ log₂(pᵢ)`; information gain is parent entropy minus weighted child entropy. Gini impurity is `1 - Σ pᵢ²`. A split creates child nodes and terminal leaf nodes hold class predictions. Deep trees can overfit. Limiting depth and leaf size controls complexity; pruning can simplify a tree further. Criterion, maximum depth, minimum split size, and minimum leaf size influence tree growth. Feature importance describes how the fitted tree uses its inputs; it does not prove causation, validity, or fairness. Decision-path text shows the actual conditions traversed for a particular prediction.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service status |
| GET | `/api/model/info` | Training metadata and metrics |
| GET | `/api/analytics/overview` | Prediction totals and recent activity |
| GET | `/api/analytics/metrics` | Holdout evaluation results |
| GET | `/api/analytics/feature-importance` | Grouped feature importance |
| GET | `/api/datasets` | Dataset provenance and active/staged status |
| GET | `/api/model/tree` | Actual active tree nodes, thresholds, counts, and leaves |
| POST | `/api/predict` | Classify an application and store its history |
| POST | `/api/model/train` | Grid-search a dataset; explicit `activate` controls the active compatible loan model |
| POST | `/api/model/upload-dataset` | Validate and stage a loan-schema CSV without activating it |
| GET | `/api/history` | Search and paginate prediction history |
| GET | `/api/history/{id}` | Retrieve a prediction and submitted fields |

## Project structure

```text
backend/app/main.py       API, data/model pipeline and SQLite history
backend/data/             generated or uploaded training CSV (runtime)
backend/trained_models/   persisted model (runtime)
backend/tests/            API tests
frontend/src/App.jsx      responsive application views
frontend/src/style.css    translucent visual system and responsive layout
docs/                     project notes
start.bat                 launch both local services
```

## Verification

Install dependencies before running. Backend checks: `cd backend` then `.venv\Scripts\python -m pytest`. Frontend production build: `cd frontend` then `npm.cmd run build`. Actual metrics are available from the running API at `/api/model/info`; they are generated at runtime and intentionally not hardcoded here.

## Future work

Use a vetted and licensed public dataset with documented provenance; add data drift analysis, probability calibration, accessibility review, richer upload validation and explanation tests. Any real credit use would require extensive legal, privacy, model-risk, discrimination, and operational review outside this academic demonstration.
