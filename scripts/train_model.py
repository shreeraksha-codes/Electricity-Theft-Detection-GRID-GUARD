from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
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

ENGINEERED_FEATURES = [
    "power_per_voltage",
    "power_per_current",
    "daily_to_meter_ratio",
    "consumption_gap",
    "tamper_anomaly_interaction",
    "voltage_current_ratio",
    "power_over_daily",
]

MODEL_FEATURES = PRIMARY_FEATURES + ENGINEERED_FEATURES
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
    tf.keras.utils.set_random_seed(42)

    primary_metrics = train_primary_cnn(
        csv_path=DATA_DIR / "electricity_theft_dataset_70k.csv",
        output_path=MODELS_DIR / "primary_model.joblib",
        dataset_name="primary smart-meter dataset",
    )
    stat_metrics = train_statistical_model(
        csv_path=DATA_DIR / "electricity_theft_dataset.csv",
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


def build_primary_frame(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    frame["power_per_voltage"] = frame["power"] / np.where(frame["voltage"] != 0, frame["voltage"], np.nan)
    frame["power_per_current"] = frame["power"] / np.where(frame["current"] != 0, frame["current"], np.nan)
    frame["daily_to_meter_ratio"] = frame["daily_consumption_kwh"] / np.where(frame["meter_reading"] != 0, frame["meter_reading"], np.nan)
    frame["consumption_gap"] = frame["meter_reading"] - (frame["daily_consumption_kwh"] * 100)
    frame["tamper_anomaly_interaction"] = frame["tamper_flag"] * frame["anomaly_score"]
    frame["voltage_current_ratio"] = frame["voltage"] / np.where(frame["current"] != 0, frame["current"], np.nan)
    frame["power_over_daily"] = frame["power"] / np.where(frame["daily_consumption_kwh"] != 0, frame["daily_consumption_kwh"], np.nan)
    for column in ENGINEERED_FEATURES:
        frame[column] = frame[column].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return frame


def train_primary_cnn(csv_path: Path, output_path: Path, dataset_name: str) -> dict:
    df = pd.read_csv(csv_path)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=PRIMARY_FEATURES + ["theft_label"]).copy()
    df = build_primary_frame(df)

    X = df[MODEL_FEATURES].astype(float)
    y = df["theft_label"].astype(int)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    X_train_seq = X_train_scaled.reshape(-1, X_train_scaled.shape[1], 1)
    X_val_seq = X_val_scaled.reshape(-1, X_val_scaled.shape[1], 1)
    X_test_seq = X_test_scaled.reshape(-1, X_test_scaled.shape[1], 1)

    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())
    class_weight = {0: 1.0, 1: max(1.0, negative / max(positive, 1))}

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(X_train_seq.shape[1], 1)),
            tf.keras.layers.Conv1D(filters=32, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling1D(pool_size=2),
            tf.keras.layers.Conv1D(filters=64, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling1D(pool_size=2),
            tf.keras.layers.Conv1D(filters=64, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy", tf.keras.metrics.AUC(name="roc_auc")])
    model.fit(
        X_train_seq,
        y_train,
        validation_data=(X_val_seq, y_val),
        epochs=10,
        batch_size=128,
        class_weight=class_weight,
        verbose=0,
    )

    val_prob = model.predict(X_val_seq, verbose=0).ravel()
    best_threshold = 0.5
    best_score = float("inf")
    for threshold in np.arange(0.5, 0.96, 0.01):
        preds = (val_prob >= threshold).astype(int)
        recall = recall_score(y_val, preds, zero_division=0)
        specificity = float(((y_val == 0) & (preds == 0)).sum() / max(int((y_val == 0).sum()), 1))
        false_positive_rate = 1 - specificity
        if recall < 0.88:
            continue
        score = false_positive_rate + max(0.0, 0.88 - recall) * 0.5
        if score < best_score:
            best_score = score
            best_threshold = threshold

    test_prob = model.predict(X_test_seq, verbose=0).ravel()
    test_pred = (test_prob >= best_threshold).astype(int)

    accuracy = accuracy_score(y_test, test_pred)
    precision = precision_score(y_test, test_pred, zero_division=0)
    recall_value = recall_score(y_test, test_pred, zero_division=0)
    f1 = f1_score(y_test, test_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, test_prob)
    average_precision = average_precision_score(y_test, test_prob)

    cm = confusion_matrix(y_test, test_pred)
    plot_confusion_matrix(cm, MODELS_DIR / "cnn_confusion_matrix.png")
    plot_precision_recall_curve(y_test, test_prob, MODELS_DIR / "precision_recall_curve.png")
    (MODELS_DIR / "classification_report.txt").write_text(
        classification_report(y_test, test_pred, target_names=["normal", "theft"]),
        encoding="utf-8",
    )

    joblib.dump(
        {
            "name": "1D CNN",
            "estimator": model,
            "scaler": scaler,
            "features": MODEL_FEATURES,
            "threshold": float(best_threshold),
            "raw_features": PRIMARY_FEATURES,
            "engineered_features": ENGINEERED_FEATURES,
        },
        output_path,
    )

    class_counts = df["theft_label"].value_counts().sort_index().to_dict()
    return {
        "dataset_name": dataset_name,
        "rows": int(len(df)),
        "features": MODEL_FEATURES,
        "target": "theft_label",
        "selected_model": "1D CNN",
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall_value), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "average_precision": round(float(average_precision), 4),
        "threshold": round(float(best_threshold), 2),
        "confusion_matrix": cm.tolist(),
        "class_balance": {
            "normal": int(class_counts.get(0, 0)),
            "theft": int(class_counts.get(1, 0)),
        },
        "class_weight": {"normal": round(float(class_weight[0]), 3), "theft": round(float(class_weight[1]), 3)},
        "false_positives": int(cm[0][1]),
        "false_negatives": int(cm[1][0]),
        "specificity": round(float(((y_test == 0) & (test_pred == 0)).sum() / max(int((y_test == 0).sum()), 1)), 4),
    }


def train_statistical_model(csv_path: Path, output_path: Path, dataset_name: str) -> dict:
    df = pd.read_csv(csv_path)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=STAT_FEATURES + ["label"]).copy()
    X = df[STAT_FEATURES].astype(float)
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    from sklearn.ensemble import RandomForestClassifier

    model = RandomForestClassifier(
        n_estimators=180,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
    }
    joblib.dump(
        {
            "name": "Random Forest",
            "estimator": model,
            "features": STAT_FEATURES,
            "threshold": 0.5,
        },
        output_path,
    )

    class_counts = y.value_counts().sort_index().to_dict()
    return {
        "dataset_name": dataset_name,
        "rows": int(len(df)),
        "features": STAT_FEATURES,
        "target": "label",
        "selected_model": "Random Forest",
        **metrics,
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "class_balance": {
            "normal": int(class_counts.get(0, 0)),
            "theft": int(class_counts.get(1, 0)),
        },
    }


def plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(cm, interpolation="nearest", cmap="Blues")
    axis.set_title("Confusion Matrix")
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_xticks([0, 1])
    axis.set_yticks([0, 1])
    axis.set_xticklabels(["Normal", "Theft"])
    axis.set_yticklabels(["Normal", "Theft"])
    for row_index in range(cm.shape[0]):
        for col_index in range(cm.shape[1]):
            axis.text(col_index, row_index, int(cm[row_index, col_index]), ha="center", va="center", color="black")
    figure.colorbar(image, ax=axis, shrink=0.9)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_precision_recall_curve(y_true: np.ndarray, probabilities: np.ndarray, output_path: Path) -> None:
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(recall, precision, label="Precision-Recall")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-Recall Curve")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()

