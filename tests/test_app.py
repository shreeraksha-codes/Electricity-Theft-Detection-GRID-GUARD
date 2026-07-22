from io import BytesIO

from app.main import app


def test_health_endpoint_returns_ok():
    client = app.test_client()

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_predict_endpoint_returns_prediction_payload():
    client = app.test_client()

    response = client.post(
        "/api/predict",
        json={
            "mode": "primary",
            "voltage": 220.5,
            "current": 5.2,
            "power": 1080,
            "daily_consumption_kwh": 12.4,
            "meter_reading": 5100,
            "tamper_flag": 0,
            "anomaly_score": 0.28,
        },
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["mode"] == "primary"
    assert data["prediction"] in {"Theft suspected", "Normal usage"}


def test_batch_predict_accepts_csv_upload():
    client = app.test_client()
    csv_content = b"voltage,current,power,daily_consumption_kwh,meter_reading,tamper_flag,anomaly_score,theft_label\n220.5,5.2,1080,12.4,5100,0,0.28,0\n"

    response = client.post(
        "/api/batch-predict",
        data={"file": (BytesIO(csv_content), "sample.csv")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["total"] == 1
    assert len(data["predictions"]) == 1
