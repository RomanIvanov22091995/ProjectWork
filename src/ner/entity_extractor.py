"""
Модуль для извлечения именованных сущностей из текстов.

Использует предобученную модель spaCy для извлечения сущностей:
- Организации (ORGANIZATION)
- Локации (LOCATION, GPE)
- Виды животных (может быть помечено как PERSON или ORG, требует доработки)
"""

import spacy
from typing import List, Dict, Set
import pandas as pd


class EntityExtractor:
    """
    Класс для извлечения именованных сущностей из текстов.
    
    Использует предобученную модель spaCy 'en_core_web_sm' для NER.
    """
    
    # ключевые слова для поиска животных Новой Зеландии
    NZ_ANIMALS = {
        'kiwi', 'kakapo', 'kea', 'tui', 'tuatara', 'weta', 'moa',
        'kaka', 'kereru', 'takahe', 'kokako', 'hihi', 'saddleback',
        'penguin', 'albatross', 'petrel', 'shearwater', 'dolphin',
        'whale', 'seal', 'sea lion', 'fur seal'
    }
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Инициализация экстрактора сущностей.
        
        Args:
            model_name: название модели spaCy
        """
        self.model_name = model_name
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            raise OSError(
                f"Модель {model_name} не найдена. "
                f"Установите её командой: python -m spacy download {model_name}"
            )
    
    def extract(self, text: str) -> Dict[str, List[str]]:
        """
        Извлекает именованные сущности из текста.
        
        Args:
            text: Текст для анализа.
            
        Returns:
            Словарь с категориями сущностей:
            - 'organizations': список организаций
            - 'locations': список локаций
            - 'animals': список упомянутых видов животных
        """
        doc = self.nlp(text)
        
        organizations = []
        locations = []
        animals = []
        
        # извлекаем сущности из текста
        for ent in doc.ents:
            entity_text = ent.text.strip()
            
            if ent.label_ in ['ORG', 'ORGANIZATION']:
                organizations.append(entity_text)
            elif ent.label_ in ['LOC', 'GPE', 'LOCATION']:
                locations.append(entity_text)
        
        # ищем упоминания животных по ключевым словам
        text_lower = text.lower()
        for animal in self.NZ_ANIMALS:
            if animal in text_lower:
                # находим упоминание в тексте
                words = text.split()
                for word in words:
                    if animal.lower() in word.lower():
                        animals.append(word)
                        break
        
        # убираем дубликаты
        organizations = list(dict.fromkeys(organizations))
        locations = list(dict.fromkeys(locations))
        animals = list(dict.fromkeys(animals))
        
        return {
            'organizations': organizations,
            'locations': locations,
            'animals': animals
        }
    
    def extract_batch(self, texts: List[str]) -> pd.DataFrame:
        """
        Извлекает сущности из списка текстов.
        
        Args:
            texts: Список текстов для анализа.
            
        Returns:
            DataFrame с результатами извлечения для каждого текста.
        """
        results = []
        
        for text in texts:
            entities = self.extract(text)
            results.append({
                'text': text,
                'organizations': ', '.join(entities['organizations']),
                'locations': ', '.join(entities['locations']),
                'animals': ', '.join(entities['animals']),
                'num_organizations': len(entities['organizations']),
                'num_locations': len(entities['locations']),
                'num_animals': len(entities['animals'])
            })
        
        return pd.DataFrame(results)
    
    def extract_dataframe(self, df: pd.DataFrame, text_column: str = 'text') -> pd.DataFrame:
        """
        Извлекает сущности из текстов в DataFrame.
        
        Args:
            df: DataFrame с текстами для анализа.
            text_column: Название колонки с текстами.
            
        Returns:
            DataFrame с добавленными колонками с сущностями.
        """
        result_df = df.copy()
        
        organizations_list = []
        locations_list = []
        animals_list = []
        num_orgs = []
        num_locs = []
        num_animals = []
        
        for text in df[text_column]:
            entities = self.extract(text)
            organizations_list.append(', '.join(entities['organizations']))
            locations_list.append(', '.join(entities['locations']))
            animals_list.append(', '.join(entities['animals']))
            num_orgs.append(len(entities['organizations']))
            num_locs.append(len(entities['locations']))
            num_animals.append(len(entities['animals']))
        
        result_df['organizations'] = organizations_list
        result_df['locations'] = locations_list
        result_df['animals'] = animals_list
        result_df['num_organizations'] = num_orgs
        result_df['num_locations'] = num_locs
        result_df['num_animals'] = num_animals
        
        return result_df

