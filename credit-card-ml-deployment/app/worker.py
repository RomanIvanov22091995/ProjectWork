import json
import logging

from app.model_handler import load_models, predict
from app.rabbitmq_client import PREDICT_QUEUE, create_connection


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("prediction-worker")


def process_message(body: bytes, models) -> None:
    payload = json.loads(body.decode("utf-8"))
    model_version, response = predict(payload, models)
    LOGGER.info(
        "async_prediction_done model=%s prediction=%s probability=%.6f",
        model_version,
        response["prediction"],
        response["probability"],
    )


def main() -> None:
    models = load_models()
    connection = create_connection()
    channel = connection.channel()
    channel.queue_declare(queue=PREDICT_QUEUE, durable=True)
    channel.basic_qos(prefetch_count=1)

    def callback(ch, method, properties, body):  # noqa: ANN001
        try:
            process_message(body, models)
            ch.basic_ack(delivery_tag=method.delivery_tag)
        except Exception as exc:  # pragma: no cover
            LOGGER.error("async_prediction_failed error=%s", exc)
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

    channel.basic_consume(queue=PREDICT_QUEUE, on_message_callback=callback)
    LOGGER.info("Worker started. Waiting for messages in queue '%s'.", PREDICT_QUEUE)
    channel.start_consuming()


if __name__ == "__main__":
    main()

