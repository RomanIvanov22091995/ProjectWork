"""
Модуль для классификации текстов по темам экологии.

Использует zero-shot классификацию для категоризации текстов
по темам без необходимости обучения модели.
"""

from transformers import pipeline
from typing import List, Dict
import pandas as pd


class TextClassifier:
    """
    Класс для классификации текстов по темам экологии.
    
    Использует zero-shot классификацию на основе модели
    'facebook/bart-large-mnli' для определения темы текста.
    """
    
    # категории тем для классификации
    ECOLOGY_TOPICS = [
        "climate change",
        "biodiversity",
        "pollution",
        "conservation",
        "invasive species",
        "wildlife protection",
        "environmental policy",
        "sustainable development"
    ]
    
    def __init__(self, model_name: str = "facebook/bart-large-mnli"):
        """
        Инициализация классификатора текстов.
        
        Args:
            model_name: название модели для zero-shot классификации
        """
        self.model_name = model_name
        self.classifier = pipeline(
            "zero-shot-classification",
            model=model_name
        )
        self.topics = self.ECOLOGY_TOPICS
    
    def classify(self, text: str, topics: List[str] = None) -> Dict[str, any]:
        """
        Классифицирует текст по темам.
        
        Args:
            text: Текст для классификации.
            topics: Список тем для классификации. Если None, используются стандартные.
            
        Returns:
            Словарь с результатами:
            - 'text': исходный текст
            - 'topic': наиболее вероятная тема
            - 'confidence': уверенность модели
            - 'all_scores': все темы с их оценками
        """
        if topics is None:
            topics = self.topics
        
        result = self.classifier(text, topics)
        
        return {
            'text': text,
            'topic': result['labels'][0],
            'confidence': result['scores'][0],
            'all_scores': dict(zip(result['labels'], result['scores']))
        }
    
    def classify_batch(self, texts: List[str], topics: List[str] = None) -> pd.DataFrame:
        """
        Классифицирует список текстов.
        
        Args:
            texts: Список текстов для классификации.
            topics: Список тем для классификации. Если None, используются стандартные.
            
        Returns:
            DataFrame с результатами классификации для каждого текста.
        """
        if topics is None:
            topics = self.topics
        
        results = []
        
        for text in texts:
            classification = self.classify(text, topics)
            results.append({
                'text': text,
                'topic': classification['topic'],
                'confidence': classification['confidence']
            })
        
        return pd.DataFrame(results)
    
    def classify_dataframe(self, df: pd.DataFrame, text_column: str = 'text',
                          topics: List[str] = None) -> pd.DataFrame:
        """
        Классифицирует тексты в DataFrame.
        
        Args:
            df: DataFrame с текстами для классификации.
            text_column: Название колонки с текстами.
            topics: Список тем для классификации. Если None, используются стандартные.
            
        Returns:
            DataFrame с добавленными колонками topic и confidence.
        """
        if topics is None:
            topics = self.topics
        
        result_df = df.copy()
        topics_list = []
        confidences = []
        
        for text in df[text_column]:
            classification = self.classify(text, topics)
            topics_list.append(classification['topic'])
            confidences.append(classification['confidence'])
        
        result_df['topic'] = topics_list
        result_df['topic_confidence'] = confidences
        
        return result_df

