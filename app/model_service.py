from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import joblib
except Exception:  # pragma: no cover - optional until dependencies are installed
    joblib = None


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
PRIMARY_MODEL_PATH = MODELS_DIR / "primary_model.joblib"
STAT_MODEL_PATH = MODELS_DIR / "statistical_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
HISTORY_PATH = MODELS_DIR / "prediction_history.json"

PRIMARY_FEATURES = [
    "voltage",
    "current",
    "power",
    "daily_consumption_kwh",
    "meter_reading",
    "tamper_flag",
    "anomaly_score",
]

STAT_FEATURES = [
    "mean",
    "median",
    "max",
    "min",
    "std_dev",
    "total_energy",
    "count",
]


@dataclass
class LoadedModel:
    name: str
    kind: str
    estimator: Any
    scaler: Any | None
    features: list[str]
    threshold: float = 0.5


class ModelService:
    def __init__(self) -> None:
        self.metrics = self._load_json(METRICS_PATH, default=self._fallback_metrics())
        self.history = self._load_json(HISTORY_PATH, default=[])
        self.primary_model = self._load_model(PRIMARY_MODEL_PATH, "primary")
        self.stat_model = self._load_model(STAT_MODEL_PATH, "statistical")

    def predict(self, payload: dict[str, Any], mode: str = "primary") -> dict[str, Any]:
        mode = mode if mode in {"primary", "statistical"} else self.detect_mode(payload)
        features = PRIMARY_FEATURES if mode == "primary" else STAT_FEATURES
        values = self._coerce_features(payload, features)
        model = self.primary_model if mode == "primary" else self.stat_model

        if model:
            probability = self._model_probability(model, values)
            model_name = model.name
            model_source = "trained"
        else:
            probability = self._heuristic_probability(dict(zip(features, values)), mode)
            model_name = "Heuristic fallback"
            model_source = "fallback"

        label = int(probability >= 0.5)
        result = {
            "mode": mode,
            "model_name": model_name,
            "model_source": model_source,
            "risk_probability": round(float(probability), 4),
            "risk_percent": round(float(probability) * 100, 2),
            "prediction": "Theft suspected" if label else "Normal usage",
            "label": label,
            "severity": self._severity(probability),
            "features": dict(zip(features, values)),
            "explanations": self.explain(dict(zip(features, values)), mode, probability),
            "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        }
        self._record_history(result)
        return result

    def batch_predict(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        predictions = []
        for row in rows:
            mode = self.detect_mode(row)
            predictions.append(self.predict(row, mode))

        suspected = sum(item["label"] for item in predictions)
        return {
            "total": len(predictions),
            "suspected": suspected,
            "normal": len(predictions) - suspected,
            "predictions": predictions,
        }

    def parse_csv(self, stream) -> list[dict[str, Any]]:
        text = stream.read().decode("utf-8-sig")
        reader = csv.DictReader(text.splitlines())
        return [dict(row) for row in reader]

    def detect_mode(self, payload: dict[str, Any]) -> str:
        keys = {key.lower() for key in payload.keys()}
        if set(STAT_FEATURES).issubset(keys):
            return "statistical"
        return "primary"

    def dashboard_metrics(self) -> dict[str, Any]:
        metrics = dict(self.metrics)
        metrics["history_count"] = len(self.history)
        metrics["latest_predictions"] = self.history[:8]
        return metrics

    def explain(self, values: dict[str, float], mode: str, probability: float) -> list[str]:
        reasons: list[str] = []
        if mode == "primary":
            if values.get("tamper_flag", 0) >= 0.5:
                reasons.append("Meter tamper flag is active.")
            if values.get("anomaly_score", 0) >= 0.7:
                reasons.append("Anomaly score is high compared with normal consumers.")
            if values.get("daily_consumption_kwh", 0) < 3:
                reasons.append("Daily consumption is unusually low, which can indicate bypassing.")
            if values.get("current", 0) < 0 or values.get("power", 0) < 0:
                reasons.append("Negative electrical readings suggest invalid or manipulated meter data.")
            if values.get("meter_reading", 0) < 1000:
                reasons.append("Meter reading is unusually low for the modeled population.")
        else:
            if values.get("std_dev", 0) > 1:
                reasons.append("Consumption variation is high across the daily profile.")
            if values.get("min", 0) < 0:
                reasons.append("Minimum consumption drops below zero, which is suspicious.")
            if values.get("total_energy", 0) < 35:
                reasons.append("Total energy is lower than expected for the daily record count.")
            if values.get("max", 0) > 6:
                reasons.append("Peak consumption is unusually high compared with the median.")

        if not reasons:
            if probability >= 0.5:
                reasons.append("Combined feature pattern is close to known theft cases.")
            else:
                reasons.append("Feature pattern is close to known normal-consumption cases.")
        return reasons

    def _load_model(self, path: Path, kind: str) -> LoadedModel | None:
        if not path.exists() or joblib is None:
            return None
        artifact = joblib.load(path)
        return LoadedModel(
            name=artifact.get("name", "Trained model"),
            kind=kind,
            estimator=artifact["estimator"],
            scaler=artifact.get("scaler"),
            features=artifact.get("features", PRIMARY_FEATURES if kind == "primary" else STAT_FEATURES),
            threshold=artifact.get("threshold", 0.5),
        )

    def _model_probability(self, model: LoadedModel, values: list[float]) -> float:
        x = pd.DataFrame([values], columns=model.features, dtype=float)
        if model.scaler is not None:
            x = model.scaler.transform(x)
        estimator = model.estimator
        if hasattr(estimator, "predict_proba"):
            return float(estimator.predict_proba(x)[0][1])
        if hasattr(estimator, "decision_function"):
            score = float(estimator.decision_function(x)[0])
            return 1 / (1 + math.exp(-score))
        return float(estimator.predict(x)[0])

    def _coerce_features(self, payload: dict[str, Any], features: list[str]) -> list[float]:
        normalized = {key.lower(): value for key, value in payload.items()}
        values = []
        missing = []
        for feature in features:
            raw = normalized.get(feature)
            if raw in {None, ""}:
                missing.append(feature)
                continue
            try:
                values.append(float(raw))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{feature} must be numeric") from exc
        if missing:
            raise ValueError(f"Missing required fields: {', '.join(missing)}")
        return values

    def _heuristic_probability(self, values: dict[str, float], mode: str) -> float:
        if mode == "primary":
            score = 0.12
            score += 0.38 if values.get("tamper_flag", 0) >= 0.5 else 0
            score += 0.32 * min(max(values.get("anomaly_score", 0), 0), 1)
            score += 0.08 if values.get("daily_consumption_kwh", 0) < 5 else 0
            score += 0.06 if values.get("current", 0) < 0 or values.get("power", 0) < 0 else 0
            score += 0.04 if values.get("meter_reading", 0) < 1500 else 0
            return min(score, 0.98)

        score = 0.16
        score += 0.22 if values.get("std_dev", 0) > 0.9 else 0
        score += 0.18 if values.get("min", 0) < 0 else 0
        score += 0.16 if values.get("total_energy", 0) < 40 else 0
        score += 0.14 if values.get("max", 0) > 6 else 0
        return min(score, 0.96)

    def _severity(self, probability: float) -> str:
        if probability >= 0.75:
            return "high"
        if probability >= 0.5:
            return "medium"
        return "low"

    def _record_history(self, result: dict[str, Any]) -> None:
        entry = {
            "created_at": result["created_at"],
            "mode": result["mode"],
            "prediction": result["prediction"],
            "risk_percent": result["risk_percent"],
            "severity": result["severity"],
            "model_name": result["model_name"],
        }
        self.history.insert(0, entry)
        self.history = self.history[:100]
        MODELS_DIR.mkdir(exist_ok=True)
        HISTORY_PATH.write_text(json.dumps(self.history, indent=2), encoding="utf-8")

    def _load_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return default

    def _fallback_metrics(self) -> dict[str, Any]:
        return {
            "status": "fallback",
            "selected_model": "Heuristic fallback",
            "primary": {
                "rows": 70000,
                "features": PRIMARY_FEATURES,
                "class_balance": {"normal": 50524, "theft": 19476},
            },
            "statistical": {
                "rows": 500,
                "features": STAT_FEATURES,
                "class_balance": {"normal": 360, "theft": 140},
            },
            "message": "Run scripts/train_model.py after installing dependencies to generate trained model artifacts.",
        }
