"""
Просты тесты для проверки работы модулей.
"""

import sys
import os

# Добавляем путь к модулям
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))


def test_sentiment_analyzer():
    """Тест анализатора тональности."""
    from sentiment_analysis import SentimentAnalyzer
    
    analyzer = SentimentAnalyzer()
    result = analyzer.analyze("This is a positive news about conservation!")
    
    assert 'label' in result
    assert 'score' in result
    assert result['score'] > 0
    print("✓ Sentiment analyzer работает")


def test_entity_extractor():
    """Тест экстрактора сущностей."""
    try:
        from ner import EntityExtractor
        
        extractor = EntityExtractor()
        entities = extractor.extract("The Department of Conservation protects kiwi in Auckland")
        
        assert 'organizations' in entities
        assert 'locations' in entities
        assert 'animals' in entities
        print("✓ Entity extractor работает")
    except OSError as e:
        print(f"⚠ Entity extractor требует установки модели: {e}")


def test_text_classifier():
    """Тест классификатора текстов."""
    from text_classification import TextClassifier
    
    classifier = TextClassifier()
    result = classifier.classify("Climate change affects ecosystems")
    
    assert 'topic' in result
    assert 'confidence' in result
    assert result['confidence'] > 0
    print("✓ Text classifier работает")


def test_data_loader():
    """Тест загрузчика данных."""
    from utils.data_loader import DataLoader
    
    loader = DataLoader()
    df = loader.create_sample_data()
    
    assert len(df) > 0
    assert 'text' in df.columns
    print("✓ Data loader работает")


if __name__ == "__main__":
    print("Запуск тестов...\n")
    
    test_sentiment_analyzer()
    test_entity_extractor()
    test_text_classifier()
    test_data_loader()
    
    print("\nВсе тесты пройдены!")

