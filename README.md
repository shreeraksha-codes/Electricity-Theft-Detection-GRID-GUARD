# Grid Guard - Electricity Theft Detection

Grid Guard is a Flask web application for detecting suspected electricity theft from smart-meter and consumption-summary datasets. It includes a real backend API, a browser frontend, model training, batch upload, dashboard metrics, and research context for academic demonstration.

## Features

- Dashboard with dataset balance, model metrics, confusion matrix, and prediction history.
- Single-consumer prediction for smart-meter readings.
- Batch CSV prediction for both supported dataset formats.
- Research page based on the supplied electricity theft detection paper.
- Training script that compares Logistic Regression, Random Forest, HistGradientBoosting, and MLP Neural Network models, then saves the best model by F1 score.

## Supported Dataset Formats

Primary smart-meter format:

```text
voltage,current,power,daily_consumption_kwh,meter_reading,tamper_flag,anomaly_score,theft_label
```

Statistical feature format:

```text
mean,median,max,min,std_dev,total_energy,count,label
```

## Local Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/train_model.py
python run.py
```

Open `http://localhost:5000`.

## Render Deployment

1. Push this folder to a GitHub repository.
2. Create a new Render Web Service.
3. Connect the GitHub repository.
4. Use these commands:

```bash
Build Command: pip install -r requirements.txt && python scripts/train_model.py
Start Command: gunicorn run:app
```

Render will provide a public URL that can be shared with examiners from any phone or college computer.

## Project Notes

- The app is designed for demonstration and academic evaluation.
- No login is required.
- Reported metrics are benchmark results on the provided clean test split. Real-world smart-meter data should be revalidated because noise, missing values, seasonal usage, and changing theft patterns can reduce performance.
- If trained model files are missing, the backend uses a transparent heuristic fallback so the demo pages still work. Running `scripts/train_model.py` replaces the fallback with trained ML artifacts.
