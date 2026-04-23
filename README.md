# Итоговый проект: внедрение модели кредитного дефолта

Актуальная версия итогового проекта находится в папке `credit-card-ml-deployment`.

## Быстрый старт
```bash
cd credit-card-ml-deployment
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python models/train_model.py
python -m app.api
```

Полная документация, архитектурные решения и план A/B-теста:
- `credit-card-ml-deployment/README.md`
- `credit-card-ml-deployment/ARCHITECTURE.md`
- `credit-card-ml-deployment/ab_test_plan.md`

