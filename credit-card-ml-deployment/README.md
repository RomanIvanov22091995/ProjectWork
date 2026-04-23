# Credit Card Default ML Deployment

Это учебный, но максимально практичный проект про внедрение ML-модели в сервис.
Идея простая: есть модель прогнозирования дефолта по кредитной карте, и мы доводим ее до production-like формата:
- обучаем и сохраняем модель;
- поднимаем API для онлайн-инференса;
- добавляем контейнеризацию;
- включаем A/B-механику и асинхронную очередь через RabbitMQ.

## Цели проекта
- Показать полный путь от `train_model.py` до работающего API в контейнере.
- Сравнивать две версии модели (`v1` и `v2`) в рамках A/B-подхода.
- Дать воспроизводимый запуск: локально и через Docker Compose.
- Зафиксировать архитектурные и MLOps-решения в понятной документации.

## Структура репозитория
```text
credit-card-ml-deployment/
├── app/
│   ├── __init__.py
│   ├── api.py
│   └── model_handler.py
├── models/
│   ├── train_model.py
│   ├── model_v1.pkl
│   └── model_v2.pkl
├── tests/
│   └── test_api.py
├── docker/
│   └── Dockerfile
├── requirements.txt
├── docker-compose.yml
├── ARCHITECTURE.md
├── ab_test_plan.md
└── README.md
```

## Локальный запуск
1. Создать и активировать окружение:
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
```

2. Установить зависимости:
```bash
pip install -r requirements.txt
```

3. Обучить и сохранить модели:
```bash
python models/train_model.py
```

4. Запустить API:
```bash
python -m app.api
```

Сервис доступен на `http://localhost:5000`.

## API
### GET `/health`
Проверка, что API жив и модели загружены.

Ответ:
```json
{
  "status": "healthy",
  "models_loaded": ["v1", "v2"]
}
```

### POST `/predict`
Синхронный инференс: запрос -> сразу ответ.

Входной JSON:
```json
{
  "client_id": "client-001",
  "model_version": "auto",
  "features": {
    "LIMIT_BAL": 20000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 24,
    "PAY_0": 2,
    "PAY_2": 2,
    "PAY_3": -1,
    "PAY_4": -1,
    "PAY_5": -2,
    "PAY_6": -2,
    "BILL_AMT1": 3913,
    "BILL_AMT2": 3102,
    "BILL_AMT3": 689,
    "BILL_AMT4": 0,
    "BILL_AMT5": 0,
    "BILL_AMT6": 0,
    "PAY_AMT1": 0,
    "PAY_AMT2": 689,
    "PAY_AMT3": 0,
    "PAY_AMT4": 0,
    "PAY_AMT5": 0,
    "PAY_AMT6": 0
  }
}
```

Поля:
- `client_id` — идентификатор клиента для детерминированного сплита.
- `model_version` — `auto`, `v1` или `v2`.
- `features` — 23 признака клиента.

Ответ:
```json
{
  "prediction": 1,
  "probability": 0.73,
  "model_version": "v2"
}
```

### POST `/predict_async`
Асинхронный режим: API кладет задачу в RabbitMQ, а worker обрабатывает ее в фоне.

Ответ:
```json
{
  "status": "queued",
  "queue": "predict_requests"
}
```

## Примеры curl
```bash
curl http://localhost:5000/health
```

```bash
curl -X POST http://localhost:5000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"client_id\":\"client-001\",\"model_version\":\"auto\",\"features\":{\"LIMIT_BAL\":20000,\"SEX\":2,\"EDUCATION\":2,\"MARRIAGE\":1,\"AGE\":24,\"PAY_0\":2,\"PAY_2\":2,\"PAY_3\":-1,\"PAY_4\":-1,\"PAY_5\":-2,\"PAY_6\":-2,\"BILL_AMT1\":3913,\"BILL_AMT2\":3102,\"BILL_AMT3\":689,\"BILL_AMT4\":0,\"BILL_AMT5\":0,\"BILL_AMT6\":0,\"PAY_AMT1\":0,\"PAY_AMT2\":689,\"PAY_AMT3\":0,\"PAY_AMT4\":0,\"PAY_AMT5\":0,\"PAY_AMT6\":0}}"
```

## Демонстрация запуска (скриншот)
Пример реального запуска и ответов `/health` и `/predict`:

![API run example](docs/api-run-example.png)

Пример асинхронного вызова `/predict_async` через RabbitMQ:

![RabbitMQ async example](docs/rabbitmq-async-example.png)

## Тесты
```bash
pytest tests/test_api.py -q
```

## Docker
Сборка:
```bash
docker build -t <dockerhub_username>/credit-default-api:latest -f docker/Dockerfile .
```

Запуск:
```bash
docker run --rm -p 5000:5000 <dockerhub_username>/credit-default-api:latest
```

Публикация в Docker Hub:
```bash
docker login
docker push <dockerhub_username>/credit-default-api:latest
```

Docker image link:  
`https://hub.docker.com/r/roman22091995/credit-default-api`

## Docker Compose (бонус)
```bash
docker compose up --build
```

Поднимется:
- `rabbitmq` на `5672` и management UI на `15672`;
- `credit-default-api` на `5000`;
- `prediction-worker` для асинхронной обработки очереди;
- `log-emulator` (nginx) на `8080`.

Проверка, что все сервисы действительно поднялись:
```bash
docker compose ps
```

Проверка асинхронного потока:
```bash
curl -X POST http://localhost:5000/predict_async ^
  -H "Content-Type: application/json" ^
  -d "{\"client_id\":\"client-001\",\"model_version\":\"auto\",\"features\":{\"LIMIT_BAL\":20000,\"SEX\":2,\"EDUCATION\":2,\"MARRIAGE\":1,\"AGE\":24,\"PAY_0\":2,\"PAY_2\":2,\"PAY_3\":-1,\"PAY_4\":-1,\"PAY_5\":-2,\"PAY_6\":-2,\"BILL_AMT1\":3913,\"BILL_AMT2\":3102,\"BILL_AMT3\":689,\"BILL_AMT4\":0,\"BILL_AMT5\":0,\"BILL_AMT6\":0,\"PAY_AMT1\":0,\"PAY_AMT2\":689,\"PAY_AMT3\":0,\"PAY_AMT4\":0,\"PAY_AMT5\":0,\"PAY_AMT6\":0}}"
```

Далее проверить логи worker:
```bash
docker compose logs prediction-worker
```

## Обзор production-практик
- ONNX-ML: возможна конвертация для ускоренного inference и переносимости.
- uWSGI + NGINX: в production обеспечивают стабильный запуск WSGI-приложения, балансировку и reverse proxy.
- Логирование: сервис пишет JSON-логи в stdout (`model_version`, ошибки), что удобно для ELK.
- DVC и MLflow: используются для контроля данных и трекинга экспериментов в полном MLOps-цикле.

