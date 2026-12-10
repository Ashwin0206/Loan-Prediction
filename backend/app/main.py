from __future__ import annotations

import io
import json
import os
import hashlib
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve, precision_recall_curve)
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "trained_models"
DATA.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
MODEL_PATH = MODELS / "loanlens.joblib"
SOURCE_PATH = DATA / "dataset_source.txt"
SYNTHETIC_PATH = DATA / "synthetic_loan.csv"
PUBLIC_PATH = DATA / "uci_credit_approval.csv"
STAGING = DATA / "staged"
STAGING.mkdir(exist_ok=True)
UCI_COLUMNS = [f"A{i}" for i in range(1, 17)]
UCI_NUMERIC = {"A2", "A3", "A8", "A11", "A14", "A15"}
UCI_FEATURES = UCI_COLUMNS[:-1]
UCI_SOURCE = "UCI Credit Approval (credit-card application decisions), J. R. Quinlan (1987), DOI 10.24432/C5FS30; CC BY 4.0; https://archive.ics.uci.edu/dataset/27/credit+approval"
DB_PATH = ROOT / "loanlens.db"
engine = create_engine(f"sqlite:///{DB_PATH.as_posix()}", connect_args={"check_same_thread": False})
Session = sessionmaker(bind=engine)
with engine.begin() as con:
    con.execute(text("CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, created_at TEXT, features TEXT, prediction TEXT, probability REAL, model_version TEXT)"))

NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "LoanAmountTerm", "CreditHistory"]
CATEGORICAL = ["EmploymentStatus", "MaritalStatus", "EducationLevel", "PropertyArea", "Dependents"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Loan_Status"
PARAM_GRID = {"classifier__criterion": ["gini", "entropy"], "classifier__max_depth": [3, 5, None], "classifier__min_samples_split": [2, 10], "classifier__min_samples_leaf": [1, 4], "classifier__class_weight": [None, "balanced"]}
ALLOWED = {"ApplicantIncome", "CoapplicantIncome", "LoanAmount", "LoanAmountTerm", "CreditHistory", "PropertyArea", "EmploymentStatus", "MaritalStatus", "EducationLevel", "Dependents", TARGET}

def demo_data(n: int = 900) -> pd.DataFrame:
    """Deterministic synthetic educational examples; never represented as real records."""
    rng = np.random.default_rng(23)
    income = rng.integers(1200, 15000, n)
    co = rng.choice([0, 0, 0, *range(500, 9000)], n)
    amount = rng.integers(30, 520, n)
    term = rng.choice([120, 180, 240, 300, 360], n)
    credit = rng.choice([0, 1], n, p=[.23, .77])
    deps = rng.choice(["0", "1", "2", "3+"], n)
    emp = rng.choice(["Employed", "Self-employed"], n)
    marital = rng.choice(["Married", "Single"], n)
    education = rng.choice(["Graduate", "Not graduate"], n)
    area = rng.choice(["Urban", "Semiurban", "Rural"], n)
    # Educational synthetic label signal; the model, rather than application rules, predicts.
    score = (credit * 2.25 + np.log1p(income + co) / 3.1 - amount / 250 + (area == "Semiurban") * .35 + (education == "Graduate") * .18 + rng.normal(0, .7, n))
    y = np.where(score > 2.35, "Y", "N")
    return pd.DataFrame({"ApplicantIncome": income, "CoapplicantIncome": co, "LoanAmount": amount,
        "LoanAmountTerm": term, "CreditHistory": credit, "PropertyArea": area,
        "EmploymentStatus": emp, "MaritalStatus": marital, "EducationLevel": education,
        "Dependents": deps, "Loan_Status": y})

def train_evaluate(df: pd.DataFrame, feature_names: list[str], target_name: str,
                   source: str, dataset_id: str, options: dict[str, Any] | None = None,
                   model_path: Path = MODEL_PATH) -> tuple[Pipeline, dict[str, Any]]:
    """Fit all preprocessing inside stratified CV folds and evaluate on a holdout."""
    options = options or {}
    required = set(feature_names + [target_name])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))
    extra = sorted(set(df.columns) - required)
    if extra:
        raise ValueError("Unexpected columns are not used; remove them before training: " + ", ".join(extra))
    if df.empty or df[target_name].isna().any():
        raise ValueError("Dataset must contain records and a non-missing target for every row.")
    y = df[target_name].astype(str).str.strip().str.upper().replace({"APPROVED": "Y", "NOT APPROVED": "N"})
    if y.nunique() != 2:
        raise ValueError("Target must contain exactly two classes.")
    X = df[feature_names].copy()
    numeric = [c for c in feature_names if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in feature_names if c not in numeric]
    for col in categorical:
        # Keep missing values as np.nan for sklearn SimpleImputer; pandas.NA
        # can raise ambiguous truth-value errors in sklearn's categorical path.
        X[col] = X[col].astype(object)
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)
    if y_train.value_counts().min() < 5:
        raise ValueError("Each class needs at least five training records for stratified 5-fold CV; add records or choose another dataset.")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", DecisionTreeClassifier(random_state=42))])
    grid = {**PARAM_GRID}
    for key, value in options.items():
        if value is not None and f"classifier__{key}" in grid:
            grid[f"classifier__{key}"] = [value]
    search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=cv, refit=True,
                         return_train_score=True, n_jobs=1, error_score="raise")
    search.fit(X_train, y_train)
    model = search.best_estimator_
    classes = list(model.classes_)
    positive = "Y" if "Y" in classes else ("+" if "+" in classes else classes[-1])
    positive_index = classes.index(positive)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, positive_index]
    train_probabilities = model.predict_proba(X_train)[:, positive_index]
    class_labels = ["N", "Y"] if set(classes) == {"N", "Y"} else sorted(classes)
    report_names = ["Not Approved", "Approved"] if class_labels == ["N", "Y"] else class_labels
    cm = confusion_matrix(y_test, test_pred, labels=class_labels).tolist()
    metrics = {
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "precision": float(precision_score(y_test, test_pred, pos_label=positive, zero_division=0)),
        "recall": float(recall_score(y_test, test_pred, pos_label=positive, zero_division=0)),
        "f1": float(f1_score(y_test, test_pred, pos_label=positive, zero_division=0)),
        "f1_macro": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
        "confusion_matrix": cm,
        "confusion_labels": report_names,
        "classification_report": classification_report(y_test, test_pred, labels=class_labels, target_names=report_names, output_dict=True, zero_division=0),
        "roc_auc": float(roc_auc_score((y_test == positive).astype(int), probabilities)) if len(classes) == 2 else None,
        "roc_curve": None,
        "precision_recall_curve": None,
        "cross_validation": {"scoring": "f1_macro", "folds": [], "best_mean": float(search.best_score_), "best_std": float(search.cv_results_["std_test_score"][search.best_index_])},
        "training_vs_testing": {
            "train_accuracy": float(accuracy_score(y_train, train_pred)),
            "test_accuracy": float(accuracy_score(y_test, test_pred)),
            "accuracy_gap": float(accuracy_score(y_train, train_pred) - accuracy_score(y_test, test_pred)),
            "train_f1_macro": float(f1_score(y_train, train_pred, average="macro", zero_division=0)),
            "test_f1_macro": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
            "f1_macro_gap": float(f1_score(y_train, train_pred, average="macro", zero_division=0) - f1_score(y_test, test_pred, average="macro", zero_division=0)),
        },
        "class_distribution": {"all": {str(k): int(v) for k, v in y.value_counts().items()}, "train": {str(k): int(v) for k, v in y_train.value_counts().items()}, "test": {str(k): int(v) for k, v in y_test.value_counts().items()}},
    }
    if len(classes) == 2:
        fpr, tpr, _ = roc_curve(y_test, probabilities, pos_label=positive)
        pr, recall_curve, _ = precision_recall_curve(y_test, probabilities, pos_label=positive)
        metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        metrics["precision_recall_curve"] = {"precision": pr.tolist(), "recall": recall_curve.tolist()}
    fold_scores = [float(search.cv_results_[f"split{i}_test_score"][search.best_index_]) for i in range(cv.n_splits)]
    metrics["cross_validation"]["folds"] = fold_scores
    params = {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}
    tree = model.named_steps["classifier"]
    model_version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()[:8]
    metadata = {"trained_at": datetime.now(timezone.utc).isoformat(), "model_version": model_version, "positive_class": str(positive),
        "dataset_id": dataset_id, "dataset_rows": len(df), "dataset_source": source,
        "features": feature_names, "target": target_name, "feature_types": {"numeric": numeric, "categorical": categorical},
        "class_distribution": metrics["class_distribution"], "parameters": params,
        "search": {"scoring": "f1_macro", "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)", "candidates": len(search.cv_results_["params"]), "best_cv_mean_f1_macro": metrics["cross_validation"]["best_mean"], "best_cv_std_f1_macro": metrics["cross_validation"]["best_std"]},
        "metrics": metrics}
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = model_path.with_suffix(".tmp")
    joblib.dump({"pipeline": model, "metadata": metadata}, tmp)
    tmp.replace(model_path)
    return model, metadata

def build_model(df: pd.DataFrame, options: dict[str, Any] | None = None,
                dataset_id: str = "synthetic", activate: bool = True,
                model_path: Path = MODEL_PATH) -> tuple[Pipeline, dict[str, Any]]:
    source = SOURCE_PATH.read_text(encoding="utf-8") if SOURCE_PATH.exists() else "Synthetic educational dataset (generated locally; not real lending records)."
    return train_evaluate(df, FEATURES, TARGET, source, dataset_id, options, model_path)

def load_bundle():
    if not SYNTHETIC_PATH.exists():
        if (DATA / "training.csv").exists(): shutil.copy2(DATA / "training.csv", SYNTHETIC_PATH)
        else: demo_data().to_csv(SYNTHETIC_PATH, index=False)
    if not MODEL_PATH.exists():
        source_df = pd.read_csv(SYNTHETIC_PATH if SYNTHETIC_PATH.exists() else DATA / "training.csv")
        build_model(source_df, dataset_id="synthetic")
    bundle = joblib.load(MODEL_PATH)
    if "search" not in bundle.get("metadata", {}):
        source_df = pd.read_csv(SYNTHETIC_PATH if SYNTHETIC_PATH.exists() else DATA / "training.csv")
        build_model(source_df, dataset_id="synthetic")
        bundle = joblib.load(MODEL_PATH)
    return bundle

def explain(model: Pipeline, row: pd.DataFrame) -> list[dict[str, Any]]:
    pre = model.named_steps["preprocessor"]
    clf = model.named_steps["classifier"]
    transformed = pre.transform(row)
    node = 0
    path: list[dict[str, Any]] = []
    names = pre.get_feature_names_out()
    tree = clf.tree_
    while tree.children_left[node] != tree.children_right[node]:
        idx = tree.feature[node]
        value = float(transformed[0, idx])
        threshold = float(tree.threshold[node])
        label = str(names[idx]).replace("numeric__", "").replace("categorical__", "")
        branch = "≤" if value <= threshold else ">"
        path.append({"type": "split", "node_id": int(node), "feature": label,
                     "threshold": threshold, "observed_value": value,
                     "condition": f"{label} {branch} {threshold:.4g}",
                     "branch": "left" if value <= threshold else "right"})
        node = tree.children_left[node] if value <= threshold else tree.children_right[node]
    counts = tree.value[node][0] * tree.weighted_n_node_samples[node]
    predicted = str(model.classes_[int(np.argmax(counts))])
    path.append({"type": "leaf", "node_id": int(node), "prediction": predicted,
                 "samples": int(tree.n_node_samples[node]),
            "class_counts": {str(c): int(round(v)) for c, v in zip(model.classes_, counts)}})
    return path

class Application(BaseModel):
    ApplicantIncome: float = Field(ge=0, le=1_000_000)
    CoapplicantIncome: float = Field(ge=0, le=1_000_000)
    LoanAmount: float = Field(gt=0, le=100_000)
    LoanAmountTerm: float = Field(gt=0, le=600)
    CreditHistory: int = Field(ge=0, le=1)
    PropertyArea: str
    EmploymentStatus: str
    MaritalStatus: str
    EducationLevel: str
    Dependents: str

class TrainOptions(BaseModel):
    max_depth: int | None = Field(default=None, ge=1, le=20)
    min_samples_split: int | None = Field(default=None, ge=2, le=100)
    min_samples_leaf: int | None = Field(default=None, ge=1, le=100)
    criterion: str | None = Field(default=None, pattern="^(gini|entropy|log_loss)$")
    class_weight: str | None = Field(default=None, pattern="^(balanced)$")
    dataset_id: str = Field(default="synthetic", min_length=1, max_length=100)
    activate: bool = False

app = FastAPI(title="LoanLens AI", description="Academic decision tree loan approval demonstration. Not for real credit decisions.", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","), allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.get("/api/health")
def health(): return {"status": "healthy", "model_loaded": MODEL_PATH.exists()}

@app.get("/api/model/info")
def model_info():
    b = load_bundle(); return b["metadata"]

@app.get("/api/datasets")
def datasets():
    ensure_public_data()
    active = load_bundle()["metadata"].get("dataset_id", "synthetic")
    staged = []
    for p in sorted(STAGING.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True):
        info_path = p.with_suffix(".json")
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        staged.append({"id": p.stem, "label": info.get("filename", p.stem), "rows": int(sum(1 for _ in p.open(encoding="utf-8")) - 1), "kind": "uploaded", "staged": True})
    public_rows = int(len(pd.read_csv(PUBLIC_PATH))) if PUBLIC_PATH.exists() else 0
    public_model_path = MODELS / "uci-credit-approval.joblib"
    public_model = joblib.load(public_model_path)["metadata"] if public_model_path.exists() else None
    return {"active_dataset_id": active, "datasets": [
        {"id": "synthetic", "name": "Synthetic loan education data", "kind": "synthetic", "rows": 900, "license": "Generated locally; no external license.", "active": active == "synthetic"},
        {"id": "uci-credit-approval", "name": "UCI Credit Approval (credit-card applications)", "kind": "public_benchmark", "rows": public_rows, "license": "CC BY 4.0", "source": UCI_SOURCE, "model": public_model, "active": False, "activation_supported": False, "limitations": "Adjacent approval task, not a loan dataset; anonymized A1–A15 fields have no documented meanings. Not compatible with the existing loan application form."},
        *[{**x, "active": active == x["id"]} for x in staged],
    ]}

@app.get("/api/model/tree")
def model_tree():
    model = load_bundle()["pipeline"]
    clf = model.named_steps["classifier"].tree_
    names = model.named_steps["preprocessor"].get_feature_names_out()
    classes = list(model.classes_)
    result = []
    for node in range(min(clf.node_count, 2000)):
        feature_idx = int(clf.feature[node])
        leaf = feature_idx < 0
        result.append({"id": node, "leaf": leaf,
            "feature": None if leaf else str(names[feature_idx]).replace("numeric__", "").replace("categorical__", ""),
            "threshold": None if leaf else float(clf.threshold[node]),
            "samples": int(clf.n_node_samples[node]),
            "class_counts": {str(c): int(round(v)) for c, v in zip(classes, clf.value[node][0] * clf.weighted_n_node_samples[node])},
            "prediction": str(classes[int(np.argmax(clf.value[node][0]))]),
            "left": int(clf.children_left[node]) if not leaf else None,
            "right": int(clf.children_right[node]) if not leaf else None})
    return {"nodes": result, "truncated": clf.node_count > 2000, "max_depth": int(clf.max_depth)}

@app.get("/api/analytics/metrics")
def metrics(): return load_bundle()["metadata"]["metrics"]

@app.get("/api/analytics/feature-importance")
def feature_importance():
    b = load_bundle(); names = b["pipeline"].named_steps["preprocessor"].get_feature_names_out()
    values = b["pipeline"].named_steps["classifier"].feature_importances_
    rows = [{"feature": str(n).replace("numeric__", "").replace("categorical__", ""), "importance": round(float(v), 5)} for n, v in zip(names, values)]
    sums: dict[str,float] = {}
    for row in rows: sums[row["feature"]] = sums.get(row["feature"], 0) + row["importance"]
    return sorted([{"feature": k, "importance": round(v, 5)} for k,v in sums.items()], key=lambda x:x["importance"], reverse=True)

@app.get("/api/analytics/overview")
def overview():
    with engine.connect() as con:
        rows = con.execute(text("SELECT prediction, created_at FROM predictions ORDER BY created_at DESC")).fetchall()
    approved = sum(r[0] == "Approved" for r in rows)
    return {"total_predictions": len(rows), "approved": approved, "not_approved": len(rows)-approved, "recent": [{"prediction":r[0],"created_at":r[1]} for r in rows[:8]], "model":load_bundle()["metadata"]}

@app.post("/api/predict")
def predict(application: Application):
    b = load_bundle(); row = pd.DataFrame([application.model_dump()])[FEATURES]
    model = b["pipeline"]; result = str(model.predict(row)[0]); probs = model.predict_proba(row)[0]
    probability = float(probs[list(model.classes_).index(result)])
    label = "Approved" if result == "Y" else "Not Approved"
    version = b["metadata"].get("model_version", "legacy")
    pid = str(uuid4())
    with engine.begin() as con:
        con.execute(text("INSERT INTO predictions VALUES (:id,:created,:features,:prediction,:prob,:version)"), {"id":pid,"created":datetime.now(timezone.utc).isoformat(),"features":json.dumps(application.model_dump()),"prediction":label,"prob":probability,"version":version})
    return {"id":pid,"prediction":label,"class_probability":round(probability,4),"probability_note":"Estimated model class probability; it may not be calibrated and is not a guaranteed approval chance.","explanation":explain(model,row),"model_version":version}

@app.post("/api/model/train")
def train(opts: TrainOptions):
    try:
        if opts.dataset_id == "uci-credit-approval":
            if opts.activate:
                raise ValueError("The UCI benchmark has anonymized credit-card fields and cannot replace the loan-form model.")
            path = MODELS / "uci-credit-approval.joblib"
            ensure_public_data()
            if not PUBLIC_PATH.exists(): raise ValueError("UCI source archive is not installed. See docs/data-provenance.md.")
            df = pd.read_csv(PUBLIC_PATH, na_values=["?"])
            options = {k: v for k, v in opts.model_dump().items() if k in {"max_depth", "min_samples_split", "min_samples_leaf", "criterion", "class_weight"}}
            _, meta = train_evaluate(df, UCI_FEATURES, "A16", UCI_SOURCE, opts.dataset_id, options, path)
            return meta
        if opts.dataset_id == "synthetic":
            df = pd.read_csv(SYNTHETIC_PATH)
            source = "Synthetic educational dataset (generated locally; not real lending records)."
        else:
            try: UUID(opts.dataset_id)
            except ValueError: raise ValueError("dataset_id must be synthetic, uci-credit-approval, or a staged dataset ID returned by upload validation.")
            staged_path = STAGING / f"{opts.dataset_id}.csv"
            if not staged_path.exists(): raise ValueError("Selected staged dataset does not exist.")
            df = pd.read_csv(staged_path)
            info_path = staged_path.with_suffix(".json")
            info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
            source = f"User-uploaded staged CSV: {info.get('filename', opts.dataset_id)}; provenance not independently verified."
        options = {k: v for k, v in opts.model_dump().items() if k in {"max_depth", "min_samples_split", "min_samples_leaf", "criterion", "class_weight"}}
        path = MODEL_PATH if opts.activate else MODELS / f"{opts.dataset_id}.joblib"
        _, meta = train_evaluate(df, FEATURES, TARGET, source, opts.dataset_id, options, path)
        return meta
    except Exception as exc: raise HTTPException(400, str(exc))

@app.post("/api/model/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"): raise HTTPException(400, "Upload a CSV file.")
    try:
        raw_bytes = await file.read()
        if len(raw_bytes) > 5_000_000: raise ValueError("Dataset files must be 5 MB or smaller.")
        df = pd.read_csv(io.BytesIO(raw_bytes))
        expected = set(FEATURES + [TARGET])
        missing = sorted(expected - set(df.columns))
        if missing: raise ValueError("Missing required columns: " + ", ".join(missing))
        extra = sorted(set(df.columns) - expected)
        if extra: raise ValueError("Unexpected columns are rejected to prevent accidental target/protected-feature leakage: " + ", ".join(extra))
        if len(df) < 20: raise ValueError("At least 20 rows are required for a training dataset.")
        for col in NUMERIC:
            converted = pd.to_numeric(df[col], errors="coerce")
            if (df[col].notna() & converted.isna()).any(): raise ValueError(f"Numeric feature {col} contains non-numeric values.")
            df[col] = converted
        if df[TARGET].isna().any(): raise ValueError("Loan_Status cannot be missing.")
        labels = set(df[TARGET].dropna().astype(str).str.upper().replace({"APPROVED": "Y", "NOT APPROVED": "N"}))
        if not {"Y", "N"}.issubset(labels): raise ValueError("Loan_Status must contain both Y and N (or Approved and Not Approved).")
        # Stage separately. Only an explicit training request can update the active model.
        stage_id = str(uuid4())
        df.to_csv(STAGING / f"{stage_id}.csv", index=False)
        (STAGING / f"{stage_id}.json").write_text(json.dumps({"filename":file.filename,"staged_at":datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
        return {"valid": True,"stage_id":stage_id,"rows":len(df),"columns":list(df.columns),"missing_values":{k:int(v) for k,v in df.isna().sum().items()},"preview":df.head(5).fillna("").to_dict(orient="records"),"message":"Dataset validated and staged separately. The active model has not changed."}
    except Exception as exc: raise HTTPException(400, str(exc))

@app.get("/api/history")
def history(page: int = Query(1, ge=1), page_size: int = Query(10, ge=1, le=100), search: str = ""):
    with engine.connect() as con:
        total = con.execute(text("SELECT COUNT(*) FROM predictions WHERE prediction LIKE :q OR id LIKE :q"), {"q":f"%{search}%"}).scalar()
        records = con.execute(text("SELECT id,created_at,prediction,probability,model_version FROM predictions WHERE prediction LIKE :q OR id LIKE :q ORDER BY created_at DESC LIMIT :limit OFFSET :offset"), {"q":f"%{search}%","limit":page_size,"offset":(page-1)*page_size}).mappings().all()
    return {"items":[dict(r) for r in records],"total":total,"page":page,"page_size":page_size}

@app.get("/api/history/{prediction_id}")
def history_detail(prediction_id: str):
    with engine.connect() as con: row = con.execute(text("SELECT * FROM predictions WHERE id=:id"), {"id":prediction_id}).mappings().first()
    if not row: raise HTTPException(404,"Prediction not found.")
    result = dict(row); result["features"] = json.loads(result["features"]); return result

def ensure_public_data() -> None:
    archive = DATA / "credit-approval.zip"
    if PUBLIC_PATH.exists() or not archive.exists():
        return
    with zipfile.ZipFile(archive) as zf:
        raw = pd.read_csv(io.BytesIO(zf.read("crx.data")), header=None, names=UCI_COLUMNS, na_values=["?"])
    for col in UCI_NUMERIC:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw.to_csv(PUBLIC_PATH, index=False)

@app.on_event("startup")
def initialize():
    if not SYNTHETIC_PATH.exists():
        if (DATA / "training.csv").exists():
            shutil.copy2(DATA / "training.csv", SYNTHETIC_PATH)
        else:
            demo_data().to_csv(SYNTHETIC_PATH, index=False)
    if not (DATA / "training.csv").exists():
        shutil.copy2(SYNTHETIC_PATH, DATA / "training.csv")
    if not SOURCE_PATH.exists():
        SOURCE_PATH.write_text("Synthetic educational dataset (generated locally; not real lending records).", encoding="utf-8")
    ensure_public_data()
    needs_upgrade = not MODEL_PATH.exists()
    if not needs_upgrade:
        try: needs_upgrade = "search" not in joblib.load(MODEL_PATH).get("metadata", {})
        except Exception: needs_upgrade = True
    if needs_upgrade:
        build_model(pd.read_csv(SYNTHETIC_PATH), dataset_id="synthetic")
