import joblib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

ARTIFACTS_PATH = BASE_DIR / "artifacts"

PIPELINE_PATH = ARTIFACTS_PATH / "churn_prediction_pipeline.pkl"
THRESHOLD_PATH = ARTIFACTS_PATH / "best_threshold.json"

pipeline = joblib.load(PIPELINE_PATH)

with open(THRESHOLD_PATH, "r") as f:
    threshold = json.load(f)["threshold"]