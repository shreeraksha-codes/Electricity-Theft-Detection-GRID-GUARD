from __future__ import annotations

from flask import Flask, jsonify, render_template, request, send_from_directory

from .model_service import ModelService, PRIMARY_FEATURES, STAT_FEATURES, MODELS_DIR


def create_app() -> Flask:
    app = Flask(__name__)
    service = ModelService()

    @app.get("/")
    def dashboard():
        return render_template("dashboard.html", metrics=service.dashboard_metrics())

    @app.get("/predict")
    def predict_page():
        return render_template("predict.html", primary_features=PRIMARY_FEATURES, stat_features=STAT_FEATURES)

    @app.get("/batch")
    def batch_page():
        return render_template("batch.html")

    @app.get("/history")
    def history_page():
        return render_template("history.html", history=service.history)

    @app.get("/research")
    def research_page():
        return render_template("research.html")

    @app.get("/model-analysis")
    def model_analysis_page():
        return render_template("model_analysis.html", metrics=service.dashboard_metrics())

    @app.get("/models/<path:filename>")
    def model_asset(filename: str):
        return send_from_directory(MODELS_DIR, filename)

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/api/metrics")
    def metrics():
        return jsonify(service.dashboard_metrics())

    @app.get("/api/history")
    def history():
        return jsonify(service.history)

    @app.post("/api/predict")
    def api_predict():
        try:
            payload = request.get_json(silent=True) or request.form.to_dict()
            mode = payload.pop("mode", None) or service.detect_mode(payload)
            return jsonify(service.predict(payload, mode))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/batch-predict")
    def api_batch_predict():
        uploaded = request.files.get("file")
        if not uploaded:
            return jsonify({"error": "Upload a CSV file."}), 400
        try:
            rows = service.parse_csv(uploaded.stream)
            if not rows:
                return jsonify({"error": "CSV file has no data rows."}), 400
            return jsonify(service.batch_predict(rows[:1000]))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

