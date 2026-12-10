import io
import json
import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from fastapi.testclient import TestClient
from app import main
from app.main import app

# Keep request-level tests fast; the full production grid is exercised during final retraining.
main.PARAM_GRID = {"classifier__criterion":["gini"], "classifier__max_depth":[3], "classifier__min_samples_split":[2], "classifier__min_samples_leaf":[1], "classifier__class_weight":[None]}
client = TestClient(app)
PAYLOAD = {"ApplicantIncome":6500,"CoapplicantIncome":1200,"LoanAmount":140,"LoanAmountTerm":360,"CreditHistory":1,"PropertyArea":"Semiurban","EmploymentStatus":"Employed","MaritalStatus":"Married","EducationLevel":"Graduate","Dependents":"1"}

def csv_file(df, name="dataset.csv"):
    return {"file": (name, df.to_csv(index=False), "text/csv")}

def test_health_and_model_info():
    assert client.get("/api/health").json()["status"] == "healthy"
    info = client.get("/api/model/info").json()
    assert info["dataset_rows"] == 900
    assert info["search"]["scoring"] == "f1_macro"
    assert len(info["metrics"]["cross_validation"]["folds"]) == 5
    assert "training_vs_testing" in info["metrics"]

def test_prediction_and_history_and_serialized_model_consistency():
    result = client.post("/api/predict", json=PAYLOAD)
    assert result.status_code == 200
    body = result.json()
    assert body["prediction"] in {"Approved", "Not Approved"}
    assert body["explanation"][-1]["type"] == "leaf"
    assert "threshold" in body["explanation"][0]
    info = joblib.load(main.MODEL_PATH)
    row = pd.DataFrame([PAYLOAD])[main.FEATURES]
    expected = "Approved" if info["pipeline"].predict(row)[0] == "Y" else "Not Approved"
    assert expected == body["prediction"]
    detail = client.get(f"/api/history/{body['id']}")
    assert detail.status_code == 200
    assert detail.json()["model_version"] == body["model_version"]

def test_invalid_prediction_is_rejected():
    assert client.post("/api/predict", json={}).status_code == 422

def test_upload_is_staged_and_rejects_leakage():
    active_before = client.get("/api/model/info").json()["model_version"]
    sample = main.demo_data(40)
    ok = client.post("/api/model/upload-dataset", files=csv_file(sample))
    assert ok.status_code == 200
    staged = ok.json()
    assert staged["stage_id"]
    assert "active model has not changed" in staged["message"]
    assert client.get("/api/model/info").json()["model_version"] == active_before
    leaked = sample.assign(Loan_ID=[f"id-{i}" for i in range(len(sample))])
    bad = client.post("/api/model/upload-dataset", files=csv_file(leaked, "leak.csv"))
    assert bad.status_code == 400
    assert "Unexpected columns" in bad.json()["detail"]

def test_public_dataset_provenance_and_non_activation(monkeypatch):
    listing = client.get("/api/datasets").json()
    public = next(x for x in listing["datasets"] if x["id"] == "uci-credit-approval")
    assert public["rows"] == 690
    assert public["license"] == "CC BY 4.0"
    active_before = client.get("/api/model/info").json()["model_version"]
    monkeypatch.setattr(main, "PARAM_GRID", {"classifier__criterion":["gini"], "classifier__max_depth":[3], "classifier__min_samples_split":[2], "classifier__min_samples_leaf":[1], "classifier__class_weight":[None]})
    result = client.post("/api/model/train", json={"dataset_id":"uci-credit-approval", "activate":False})
    assert result.status_code == 200, result.text
    assert result.json()["dataset_rows"] == 690
    assert result.json()["metrics"]["roc_auc"] > .5
    assert client.get("/api/model/info").json()["model_version"] == active_before

def test_training_requires_explicit_activation(monkeypatch):
    active_before = client.get("/api/model/info").json()["model_version"]
    monkeypatch.setattr(main, "PARAM_GRID", {"classifier__criterion":["gini"], "classifier__max_depth":[3], "classifier__min_samples_split":[2], "classifier__min_samples_leaf":[1], "classifier__class_weight":[None]})
    response = client.post("/api/model/train", json={"dataset_id":"synthetic"})
    assert response.status_code == 200, response.text
    assert client.get("/api/model/info").json()["model_version"] == active_before

def test_stratified_training_saves_and_reloads_identically(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "PARAM_GRID", {"classifier__criterion":["gini"], "classifier__max_depth":[3], "classifier__min_samples_split":[2], "classifier__min_samples_leaf":[1], "classifier__class_weight":[None]})
    path = tmp_path / "reproducible.joblib"
    frame = main.demo_data(180)
    model, meta = main.train_evaluate(frame, main.FEATURES, main.TARGET, "synthetic test fixture", "test", model_path=path)
    row = frame.loc[[0], main.FEATURES]
    before = model.predict(row).tolist()
    reloaded = joblib.load(path)["pipeline"]
    assert reloaded.predict(row).tolist() == before
    assert meta["metrics"]["confusion_matrix"]
    _, test_idx = train_test_split(frame.index, test_size=.25, random_state=42, stratify=frame[main.TARGET])
    holdout = frame.loc[test_idx, main.FEATURES]
    truth = (frame.loc[test_idx, main.TARGET] == "Y").astype(int)
    positive_index = list(reloaded.classes_).index("Y")
    assert abs(meta["metrics"]["roc_auc"] - roc_auc_score(truth, reloaded.predict_proba(holdout)[:, positive_index])) < 1e-12
    assert len(meta["metrics"]["roc_curve"]["fpr"]) > 1
    assert len(meta["metrics"]["precision_recall_curve"]["recall"]) > 1
