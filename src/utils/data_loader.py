"""
Утилиты для загрузки и обработки данных.
"""

import pandas as pd
from typing import Optional
import os


class DataLoader:
    """
    Класс для загрузки данных из различных источников.
    """
    
    @staticmethod
    def load_csv(file_path: str, encoding: str = 'utf-8') -> pd.DataFrame:
        """
        Загружает данные из CSV файла.
        
        Args:
            file_path: путь к файлу
            encoding: кодировка файла
            
        Returns:
            DataFrame с данными
        """
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            return df
        except UnicodeDecodeError:
            # пробуем другие кодировки
            for enc in ['latin-1', 'cp1252', 'iso-8859-1']:
                try:
                    df = pd.read_csv(file_path, encoding=enc)
                    return df
                except UnicodeDecodeError:
                    continue
            raise ValueError(f"Не удалось определить кодировку файла {file_path}")
    
    @staticmethod
    def create_sample_data() -> pd.DataFrame:
        """
        Создает примерный датасет с текстами об экологии Новой Зеландии.
        
        Returns:
            DataFrame с примерами текстов
        """
        sample_texts = [
            {
                'text': 'New Zealand\'s kiwi population has been declining due to habitat loss and invasive predators.',
                'date': '2024-01-15',
                'source': 'Conservation News'
            },
            {
                'text': 'The Department of Conservation announced a successful breeding program for kakapo birds.',
                'date': '2024-02-20',
                'source': 'DOC Report'
            },
            {
                'text': 'Climate change is affecting New Zealand\'s marine ecosystems, with rising sea temperatures.',
                'date': '2024-03-10',
                'source': 'Marine Research'
            },
            {
                'text': 'Auckland Zoo launched a new conservation initiative to protect native species.',
                'date': '2024-04-05',
                'source': 'Zoo News'
            },
            {
                'text': 'Pollution levels in Wellington harbor have decreased significantly this year.',
                'date': '2024-05-12',
                'source': 'Environmental Report'
            },
            {
                'text': 'The tuatara, a unique reptile species, is thriving in protected sanctuaries.',
                'date': '2024-06-18',
                'source': 'Wildlife Update'
            },
            {
                'text': 'Invasive species like possums continue to threaten New Zealand\'s native forests.',
                'date': '2024-07-22',
                'source': 'Forest Conservation'
            },
            {
                'text': 'New Zealand commits to carbon neutrality by 2050 through sustainable policies.',
                'date': '2024-08-30',
                'source': 'Policy News'
            }
        ]
        
        return pd.DataFrame(sample_texts)
    
    @staticmethod
    def save_results(df: pd.DataFrame, file_path: str):
        """
        Сохраняет результаты анализа в CSV файл.
        
        Args:
            df: DataFrame с результатами
            file_path: путь для сохранения
        """
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        df.to_csv(file_path, index=False, encoding='utf-8')

