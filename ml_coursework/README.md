# Классическое машинное обучение: курсовая работа

Репозиторий содержит решение по набору данных химических соединений с задачами:
- регрессия `IC50`;
- регрессия `CC50`;
- регрессия `SI`;
- классификация `IC50 > median`;
- классификация `CC50 > median`;
- классификация `SI > median`;
- классификация `SI > 8`.

## Соответствие требованиям задания

- **EDA в отдельном файле:** `ml_coursework/eda.py`
- **Каждая ML-задача в отдельном файле:**
  - `ml_coursework/regression_ic50.py`
  - `ml_coursework/regression_cc50.py`
  - `ml_coursework/regression_si.py`
  - `ml_coursework/classification_ic50_median.py`
  - `ml_coursework/classification_cc50_median.py`
  - `ml_coursework/classification_si_median.py`
  - `ml_coursework/classification_si_gt8.py`
- **Аналитический отчет:**
  - черновик в markdown: `ml_coursework/outputs/final_report.md`
  - итоговый файл для сдачи: `ml_coursework/report/report.pdf` или `ml_coursework/report/report.docx`

## Структура проекта

- `ml_coursework/common.py` — загрузка данных, общий препроцессинг, метрики и сохранение таблиц.
- `ml_coursework/eda.py` — статистический анализ, графики, текстовые EDA-выводы.
- `ml_coursework/run_all.py` — полный прогон всех задач.
- `ml_coursework/build_final_report.py` — сбор итогового текстового отчета из результатов.
- `ml_coursework/coursework_run.ipynb` — наглядный запуск через notebook.

## Установка

```bash
python -m pip install -r ml_coursework/requirements.txt
```

Файл данных должен лежать в корне репозитория:
`Данные_для_курсовои_Классическое_МО.xlsx`.

## Запуск

Полный запуск:

```bash
python ml_coursework/run_all.py
```

Запуск по шагам:

```bash
python ml_coursework/eda.py
python ml_coursework/regression_ic50.py
python ml_coursework/regression_cc50.py
python ml_coursework/regression_si.py
python ml_coursework/classification_ic50_median.py
python ml_coursework/classification_cc50_median.py
python ml_coursework/classification_si_median.py
python ml_coursework/classification_si_gt8.py
python ml_coursework/build_final_report.py
```

## Артефакты

Все результаты сохраняются в `ml_coursework/outputs/`:
- `*_results.csv` — сравнение моделей по метрикам;
- `feature_importance_*.csv` — важность признаков для tree-based моделей;
- `eda/` — EDA-таблицы и графики;
- `final_report.md` — текст отчета для последующего экспорта в `.pdf/.docx`.

## Метрики и выбор лучших моделей

- Регрессия: `RMSE`, `MAE`, `R2` (лучшая модель по минимальному `RMSE`).
- Классификация: `F1`, `Accuracy`, `Precision`, `Recall`, `ROC-AUC` (лучшая модель по максимальному `F1`).

## Как получить файл отчета для сдачи

1. Открыть `ml_coursework/outputs/final_report.md`.
2. Перенести текст в Word или Google Docs.
3. Сохранить как `ml_coursework/report/report.pdf` или `ml_coursework/report/report.docx`.
