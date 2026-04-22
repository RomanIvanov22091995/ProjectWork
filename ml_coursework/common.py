from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "Данные_для_курсовои_Классическое_МО.xlsx"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class PreparedData:
    df: pd.DataFrame
    feature_columns: list[str]
    targets: Dict[str, str]


def _normalize(name: str) -> str:
    return "".join(ch.lower() for ch in name if ch.isalnum())


def _find_target_column(columns: Iterable[str], target_key: str) -> str:
    normalized = {column: _normalize(column) for column in columns}
    for column, norm in normalized.items():
        if norm == target_key:
            return column
    for column, norm in normalized.items():
        if target_key in norm:
            return column
    raise ValueError(f"Не удалось найти столбец для {target_key}.")


def load_dataset(path: Path = DATA_FILE) -> PreparedData:
    if not path.exists():
        raise FileNotFoundError(f"Файл с данными не найден: {path}")

    df = pd.read_excel(path)
    df = df.dropna(axis=1, how="all").copy()
    # Убираем технические столбцы, которые часто попадают из Excel как индекс.
    drop_cols = []
    for col in df.columns:
        normalized = _normalize(str(col))
        if normalized.startswith("unnamed") or normalized in {"index", "id"}:
            drop_cols.append(col)
    if drop_cols:
        df = df.drop(columns=drop_cols)

    targets = {
        "ic50": _find_target_column(df.columns, "ic50"),
        "cc50": _find_target_column(df.columns, "cc50"),
        "si": _find_target_column(df.columns, "si"),
    }
    numeric_df = df.select_dtypes(include=[np.number]).copy()

    required_cols = [targets["ic50"], targets["cc50"], targets["si"]]
    for col in required_cols:
        if col not in numeric_df.columns:
            numeric_df[col] = pd.to_numeric(df[col], errors="coerce")

    feature_columns = [col for col in numeric_df.columns if col not in required_cols]
    return PreparedData(df=numeric_df, feature_columns=feature_columns, targets=targets)


def train_test(
    data: PreparedData,
    target_col: str,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: pd.Series | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    model_df = data.df[data.feature_columns + [target_col]].dropna(subset=[target_col]).copy()
    x = model_df[data.feature_columns]
    y = model_df[target_col]
    return train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=stratify
    )


def build_numeric_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("numeric", numeric_pipeline, feature_columns)],
        remainder="drop",
    )


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def classification_metrics(
    y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray | None = None
) -> Dict[str, float]:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return out


def save_table(df: pd.DataFrame, filename: str) -> Path:
    output_path = OUTPUT_DIR / filename
    df.to_csv(output_path, index=False)
    return output_path


def save_feature_importance(
    feature_columns: list[str],
    importances: np.ndarray,
    filename: str,
    top_k: int = 15,
) -> Path:
    fi = (
        pd.DataFrame({"feature": feature_columns, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_k)
    )
    return save_table(fi, filename)
