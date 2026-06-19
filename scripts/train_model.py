from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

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


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    primary_metrics = train_dataset(
        csv_path=DATA_DIR / "electricity_theft_dataset_70k.csv",
        target="theft_label",
        features=PRIMARY_FEATURES,
        output_path=MODELS_DIR / "primary_model.joblib",
        dataset_name="primary smart-meter dataset",
    )
    stat_metrics = train_dataset(
        csv_path=DATA_DIR / "electricity_theft_dataset.csv",
        target="label",
        features=STAT_FEATURES,
        output_path=MODELS_DIR / "statistical_model.joblib",
        dataset_name="statistical feature dataset",
    )
    metrics = {
        "status": "trained",
        "selected_model": primary_metrics["selected_model"],
        "primary": primary_metrics,
        "statistical": stat_metrics,
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def train_dataset(
    csv_path: Path,
    target: str,
    features: list[str],
    output_path: Path,
    dataset_name: str,
) -> dict:
    df = pd.read_csv(csv_path)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=features + [target]).copy()
    X = df[features].astype(float)
    y = df[target].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    candidates = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=160,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
            max_depth=None,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            random_state=42,
            learning_rate=0.08,
            max_iter=220,
        ),
        "MLP Neural Network": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(48, 24),
                        activation="relu",
                        max_iter=300,
                        random_state=42,
                        early_stopping=True,
                    ),
                ),
            ]
        ),
    }

    scores = []
    best_name = ""
    best_model = None
    best_f1 = -1.0

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        model_scores = score_model(y_test, predicted)
        model_scores["name"] = name
        scores.append(model_scores)
        if model_scores["f1"] > best_f1:
            best_name = name
            best_model = model
            best_f1 = model_scores["f1"]

    assert best_model is not None
    best_pred = best_model.predict(X_test)
    best_scores = score_model(y_test, best_pred)
    cm = confusion_matrix(y_test, best_pred).tolist()

    joblib.dump(
        {
            "name": best_name,
            "estimator": best_model,
            "features": features,
            "threshold": 0.5,
        },
        output_path,
    )

    class_counts = y.value_counts().sort_index().to_dict()
    return {
        "dataset_name": dataset_name,
        "rows": int(len(df)),
        "features": features,
        "target": target,
        "selected_model": best_name,
        "accuracy": best_scores["accuracy"],
        "precision": best_scores["precision"],
        "recall": best_scores["recall"],
        "f1": best_scores["f1"],
        "confusion_matrix": cm,
        "class_balance": {
            "normal": int(class_counts.get(0, 0)),
            "theft": int(class_counts.get(1, 0)),
        },
        "candidates": sorted(scores, key=lambda item: item["f1"], reverse=True),
    }


def score_model(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


if __name__ == "__main__":
    main()

