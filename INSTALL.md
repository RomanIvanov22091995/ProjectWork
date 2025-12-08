# Инструкции по установке

## Быстрая установка

1. Установите зависимости:
```bash
pip install -r requirements.txt
```

2. Установите модель spaCy:
```bash
python -m spacy download en_core_web_sm
```

## Подробная установка

### Шаг 1: Создание виртуального окружения (рекомендуется)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### Шаг 2: Установка зависимостей

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Шаг 3: Установка модели spaCy

```bash
python -m spacy download en_core_web_sm
```

### Шаг 4: Проверка установки

Запустите Python и выполните:

```python
from transformers import pipeline
import spacy

# Проверка transformers
print("Transformers установлен")

# Проверка spaCy
nlp = spacy.load("en_core_web_sm")
print("spaCy модель установлена")
```

## Возможные проблемы

### Проблема: Модель spaCy не найдена

**Решение:**
```bash
python -m spacy download en_core_web_sm
```

### Проблема: Ошибка при загрузке моделей из Hugging Face

**Решение:** 
Модели загружаются автоматически при первом использовании. Убедитесь, что у вас есть доступ к интернету.

### Проблема: Недостаточно памяти

**Решение:**
Используйте более легковесные модели или обрабатывайте данные батчами.

