"""
Модуль для визуализации результатов анализа.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import Optional


class Visualization:
    """
    Класс для создания визуализаций результатов анализа.
    """
    
    def __init__(self, style: str = 'seaborn-v0_8'):
        """
        Инициализация модуля визуализации.
        
        Args:
            style: стиль для matplotlib
        """
        plt.style.use(style)
        sns.set_palette("husl")
    
    def plot_sentiment_distribution(self, df: pd.DataFrame, 
                                   sentiment_column: str = 'sentiment',
                                   save_path: Optional[str] = None):
        """
        Строит график распределения тональности.
        
        Args:
            df: DataFrame с результатами
            sentiment_column: название колонки с тональностью
            save_path: путь для сохранения (если None, график отображается)
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        sentiment_counts = df[sentiment_column].value_counts()
        colors = {'POSITIVE': 'green', 'NEGATIVE': 'red', 'NEUTRAL': 'gray'}
        
        bars = ax.bar(sentiment_counts.index, sentiment_counts.values,
                     color=[colors.get(s, 'blue') for s in sentiment_counts.index])
        
        ax.set_xlabel('Тональность', fontsize=12)
        ax.set_ylabel('Количество текстов', fontsize=12)
        ax.set_title('Распределение тональности текстов об экологии Новой Зеландии', 
                    fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # добавляем значения на столбцы
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
    
    def plot_topic_distribution(self, df: pd.DataFrame,
                               topic_column: str = 'topic',
                               save_path: Optional[str] = None):
        """
        Строит график распределения тем.
        
        Args:
            df: DataFrame с результатами классификации.
            topic_column: Название колонки с темами.
            save_path: Путь для сохранения графика. Если None, график отображается.
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        topic_counts = df[topic_column].value_counts()
        
        bars = ax.barh(range(len(topic_counts)), topic_counts.values)
        ax.set_yticks(range(len(topic_counts)))
        ax.set_yticklabels(topic_counts.index)
        ax.set_xlabel('Количество текстов', fontsize=12)
        ax.set_title('Распределение тем в текстах об экологии', 
                    fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        # добавляем значения на столбцы
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2.,
                   f'{int(width)}',
                   ha='left', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
    
    def plot_entities_statistics(self, df: pd.DataFrame,
                                save_path: Optional[str] = None):
        """
        Строит график статистики по извлечённым сущностям.
        
        Args:
            df: DataFrame с результатами извлечения сущностей.
            save_path: Путь для сохранения графика. Если None, график отображается.
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Статистика по организациям
        org_counts = df['num_organizations'].value_counts().sort_index()
        axes[0].bar(org_counts.index, org_counts.values, color='skyblue')
        axes[0].set_xlabel('Количество организаций')
        axes[0].set_ylabel('Количество текстов')
        axes[0].set_title('Упоминания организаций')
        axes[0].grid(axis='y', alpha=0.3)
        
        # Статистика по локациям
        loc_counts = df['num_locations'].value_counts().sort_index()
        axes[1].bar(loc_counts.index, loc_counts.values, color='lightgreen')
        axes[1].set_xlabel('Количество локаций')
        axes[1].set_ylabel('Количество текстов')
        axes[1].set_title('Упоминания локаций')
        axes[1].grid(axis='y', alpha=0.3)
        
        # Статистика по животным
        animal_counts = df['num_animals'].value_counts().sort_index()
        axes[2].bar(animal_counts.index, animal_counts.values, color='salmon')
        axes[2].set_xlabel('Количество видов животных')
        axes[2].set_ylabel('Количество текстов')
        axes[2].set_title('Упоминания видов животных')
        axes[2].grid(axis='y', alpha=0.3)
        
        plt.suptitle('Статистика по извлечённым сущностям', 
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
    
    def plot_confidence_distribution(self, df: pd.DataFrame,
                                    confidence_column: str = 'confidence',
                                    save_path: Optional[str] = None):
        """
        Строит гистограмму распределения уверенности модели.
        
        Args:
            df: DataFrame с результатами анализа.
            confidence_column: Название колонки с уверенностью.
            save_path: Путь для сохранения графика. Если None, график отображается.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.hist(df[confidence_column], bins=20, color='steelblue', edgecolor='black', alpha=0.7)
        ax.set_xlabel('Уверенность модели', fontsize=12)
        ax.set_ylabel('Количество текстов', fontsize=12)
        ax.set_title('Распределение уверенности модели в предсказаниях', 
                    fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # добавляем среднее значение
        mean_confidence = df[confidence_column].mean()
        ax.axvline(mean_confidence, color='red', linestyle='--', linewidth=2,
                  label=f'Среднее: {mean_confidence:.3f}')
        ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

