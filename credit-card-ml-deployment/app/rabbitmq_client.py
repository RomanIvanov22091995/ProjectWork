import json
import os
import time
from typing import Any

import pika


RABBITMQ_URL = os.getenv("RABBITMQ_URL", "amqp://guest:guest@rabbitmq:5672/")
PREDICT_QUEUE = os.getenv("PREDICT_QUEUE", "predict_requests")


def create_connection(retries: int = 10, delay_seconds: int = 2) -> pika.BlockingConnection:
    last_error = None
    params = pika.URLParameters(RABBITMQ_URL)
    for _ in range(retries):
        try:
            return pika.BlockingConnection(params)
        except Exception as exc:  # pragma: no cover
            last_error = exc
            time.sleep(delay_seconds)
    raise ConnectionError(f"RabbitMQ connection failed: {last_error}") from last_error


def publish_message(message: dict[str, Any]) -> None:
    connection = create_connection()
    try:
        channel = connection.channel()
        channel.queue_declare(queue=PREDICT_QUEUE, durable=True)
        channel.basic_publish(
            exchange="",
            routing_key=PREDICT_QUEUE,
            body=json.dumps(message).encode("utf-8"),
            properties=pika.BasicProperties(delivery_mode=2),
        )
    finally:
        connection.close()

