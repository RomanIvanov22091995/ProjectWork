# Примеры использования

## Быстрый старт

### 1. Анализ тональности одного текста

```python
from src.sentiment_analysis import SentimentAnalyzer

analyzer = SentimentAnalyzer()
result = analyzer.analyze("New Zealand's kiwi population is declining")
print(result)
# {'label': 'NEGATIVE', 'score': 0.95}
```

### 2. Извлечение сущностей

```python
from src.ner import EntityExtractor

extractor = EntityExtractor()
entities = extractor.extract(
    "The Department of Conservation protects kiwi in Auckland"
)
print(entities)
# {
#   'organizations': ['Department of Conservation'],
#   'locations': ['Auckland'],
#   'animals': ['kiwi']
# }
```

### 3. Классификация текста по теме

```python
from src.text_classification import TextClassifier

classifier = TextClassifier()
result = classifier.classify("Climate change affects New Zealand's ecosystems")
print(result['topic'])
# 'climate change'
```

## Работа с DataFrame

### Полный анализ датасета

```python
from src.sentiment_analysis import SentimentAnalyzer
from src.ner import EntityExtractor
from src.text_classification import TextClassifier
from src.utils.data_loader import DataLoader

# Загружаем данные
loader = DataLoader()
df = loader.create_sample_data()

# Анализ тональности
sentiment_analyzer = SentimentAnalyzer()
df = sentiment_analyzer.analyze_dataframe(df, text_column='text')

# Извлечение сущностей
entity_extractor = EntityExtractor()
df = entity_extractor.extract_dataframe(df, text_column='text')

# Классификация
text_classifier = TextClassifier()
df = text_classifier.classify_dataframe(df, text_column='text')

# Результаты
print(df[['text', 'sentiment', 'topic', 'animals']].head())
```

## Визуализация

```python
from src.visualization import Visualization

viz = Visualization()

# Распределение тональности
viz.plot_sentiment_distribution(df)

# Распределение тем
viz.plot_topic_distribution(df)

# Статистика по сущностям
viz.plot_entities_statistics(df)
```

## Использование Jupyter ноутбуков

1. Запустите Jupyter:
```bash
jupyter notebook
```

2. Откройте нужный ноутбук:
   - `notebooks/01_sentiment_analysis.ipynb` - анализ тональности
   - `notebooks/02_ner_extraction.ipynb` - извлечение сущностей
   - `notebooks/03_text_classification.ipynb` - классификация
   - `notebooks/04_demo.ipynb` - полная демонстрация

3. Выполните ячейки последовательно

## Загрузка собственных данных

```python
from src.utils.data_loader import DataLoader
import pandas as pd

# Из CSV файла
loader = DataLoader()
df = loader.load_csv('data/raw/your_data.csv')

# Или создайте свой DataFrame
df = pd.DataFrame({
    'text': [
        'Your text here',
        'Another text'
    ],
    'date': ['2024-01-01', '2024-01-02']
})
```

## Сохранение результатов

```python
from src.utils.data_loader import DataLoader

loader = DataLoader()
loader.save_results(df, 'data/processed/analyzed_results.csv')
```

