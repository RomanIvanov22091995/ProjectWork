import hashlib
import pickle
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_FILES = {"v1": MODEL_DIR / "model_v1.pkl", "v2": MODEL_DIR / "model_v2.pkl"}


def _load_artifact(path: Path) -> Dict:
    with path.open("rb") as file:
        return pickle.load(file)


def load_models() -> Dict[str, Dict]:
    models = {}
    for version, path in MODEL_FILES.items():
        if path.exists():
            models[version] = _load_artifact(path)
    if not models:
        raise FileNotFoundError(
            "No model artifacts found. Run models/train_model.py first."
        )
    return models


def select_model(client_id: str | None) -> str:
    if not client_id:
        return "v1"
    bucket = int(hashlib.md5(client_id.encode("utf-8")).hexdigest(), 16) % 100
    return "v1" if bucket < 50 else "v2"


def preprocess_input(data: Dict, expected_features: list[str]) -> np.ndarray:
    missing = [feature for feature in expected_features if feature not in data]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    values = [float(data[feature]) for feature in expected_features]
    return np.array(values, dtype=float).reshape(1, -1)


def predict(payload: Dict, models: Dict[str, Dict]) -> Tuple[str, Dict]:
    features_payload = payload.get("features", {})
    client_id = payload.get("client_id")
    requested = payload.get("model_version", "auto")

    if requested == "auto":
        model_version = select_model(client_id)
    elif requested in models:
        model_version = requested
    else:
        raise ValueError("model_version must be one of: auto, v1, v2")

    artifact = models[model_version]
    features = preprocess_input(features_payload, artifact["feature_names"])
    model = artifact["model"]

    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0][1])

    return model_version, {
        "prediction": prediction,
        "probability": probability,
        "model_version": model_version,
    }

