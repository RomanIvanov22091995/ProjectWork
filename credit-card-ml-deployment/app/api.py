import json
import logging
from datetime import datetime, timezone

from flask import Flask, jsonify, request

from app.model_handler import load_models, predict
from app.rabbitmq_client import PREDICT_QUEUE, publish_message


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        if hasattr(record, "context"):
            payload["context"] = record.context
        return json.dumps(payload, ensure_ascii=False)


def create_app() -> Flask:
    app = Flask(__name__)
    models = load_models()

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    app.logger.handlers = [handler]
    app.logger.setLevel(logging.INFO)

    @app.route("/predict", methods=["POST"])
    def predict_route():
        try:
            payload = request.get_json(force=True)
            model_version, response = predict(payload, models)
            app.logger.info(
                "prediction_request",
                extra={"context": {"model_version": model_version}},
            )
            return jsonify(response), 200
        except Exception as exc:
            app.logger.error("prediction_failed", extra={"context": {"error": str(exc)}})
            return jsonify({"error": str(exc)}), 400

    @app.route("/health", methods=["GET"])
    def health():
        return (
            jsonify(
                {
                    "status": "healthy",
                    "models_loaded": sorted(models.keys()),
                }
            ),
            200,
        )

    @app.route("/predict_async", methods=["POST"])
    def predict_async_route():
        try:
            payload = request.get_json(force=True)
            publish_message(payload)
            app.logger.info(
                "prediction_queued",
                extra={"context": {"queue": PREDICT_QUEUE}},
            )
            return jsonify({"status": "queued", "queue": PREDICT_QUEUE}), 202
        except Exception as exc:
            app.logger.error(
                "prediction_queue_failed",
                extra={"context": {"error": str(exc)}},
            )
            return jsonify({"error": str(exc)}), 503

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)

