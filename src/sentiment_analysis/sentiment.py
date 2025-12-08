"""
Модуль для анализа тональности текстов об экологии Новой Зеландии.

Использует предобученную модель из Hugging Face для определения
эмоциональной окраски текстов (позитивная/негативная/нейтральная).
"""

from transformers import pipeline
from typing import List, Dict, Union
import pandas as pd


class SentimentAnalyzer:
    """
    Класс для анализа тональности текстов.
    
    Использует предобученную модель 'cardiffnlp/twitter-roberta-base-sentiment-latest'
    для определения эмоциональной окраски текстов.
    """
    
    def __init__(self, model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"):
        """
        Инициализация анализатора тональности.
        
        Args:
            model_name: название модели из Hugging Face
        """
        self.model_name = model_name
        # создаем pipeline для анализа тональности
        self.sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model=model_name,
            tokenizer=model_name
        )
    
    def analyze(self, text: str) -> Dict[str, Union[str, float]]:
        """
        Анализирует тональность одного текста.
        
        Args:
            text: текст для анализа
            
        Returns:
            словарь с результатами: label (POSITIVE/NEGATIVE/NEUTRAL) и score (0-1)
        """
        result = self.sentiment_pipeline(text)[0]
        
        # нормализуем метки
        label = result['label'].upper()
        if 'POS' in label or 'POSITIVE' in label:
            label = 'POSITIVE'
        elif 'NEG' in label or 'NEGATIVE' in label:
            label = 'NEGATIVE'
        else:
            label = 'NEUTRAL'
        
        return {
            'label': label,
            'score': result['score']
        }
    
    def analyze_batch(self, texts: List[str]) -> pd.DataFrame:
        """
        Анализирует тональность списка текстов.
        
        Args:
            texts: список текстов для анализа
            
        Returns:
            DataFrame с результатами
        """
        results = []
        
        for text in texts:
            sentiment_result = self.analyze(text)
            results.append({
                'text': text,
                'sentiment': sentiment_result['label'],
                'confidence': sentiment_result['score']
            })
        
        return pd.DataFrame(results)
    
    def analyze_dataframe(self, df: pd.DataFrame, text_column: str = 'text') -> pd.DataFrame:
        """
        Анализирует тональность текстов в DataFrame.
        
        Args:
            df: DataFrame с текстами
            text_column: название колонки с текстами
            
        Returns:
            DataFrame с добавленными колонками sentiment и confidence
        """
        result_df = df.copy()
        sentiments = []
        confidences = []
        
        for text in df[text_column]:
            sentiment_result = self.analyze(text)
            sentiments.append(sentiment_result['label'])
            confidences.append(sentiment_result['score'])
        
        result_df['sentiment'] = sentiments
        result_df['confidence'] = confidences
        
        return result_df

