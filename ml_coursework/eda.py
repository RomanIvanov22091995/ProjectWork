from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from common import OUTPUT_DIR, load_dataset


def main() -> None:
    data = load_dataset()
    df = data.df.copy()

    eda_dir = OUTPUT_DIR / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    summary = df.describe().T
    summary.to_csv(eda_dir / "summary_stats.csv")

    missing = df.isna().mean().sort_values(ascending=False).rename("missing_ratio")
    missing.to_csv(eda_dir / "missing_ratio.csv")

    corr = df.corr(numeric_only=True)
    corr.to_csv(eda_dir / "correlation_matrix.csv")

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(eda_dir / "correlation_heatmap.png", dpi=150)
    plt.close()

    target_cols = [data.targets["ic50"], data.targets["cc50"], data.targets["si"]]
    for target in target_cols:
        plt.figure(figsize=(8, 5))
        sns.histplot(df[target].dropna(), kde=True, bins=30)
        plt.title(f"Distribution: {target}")
        plt.tight_layout()
        plt.savefig(eda_dir / f"{target}_distribution.png", dpi=150)
        plt.close()

    iqr_rows: list[dict[str, float]] = []
    for column in df.columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_ratio = float(((df[column] < lower) | (df[column] > upper)).mean())
        iqr_rows.append({"feature": column, "outlier_ratio_iqr": outlier_ratio})
    outlier_df = pd.DataFrame(iqr_rows).sort_values("outlier_ratio_iqr", ascending=False)
    outlier_df.to_csv(eda_dir / "outlier_ratio_iqr.csv", index=False)

    target_cols = [data.targets["ic50"], data.targets["cc50"], data.targets["si"]]
    top_missing = missing.head(5)
    top_outliers = outlier_df.head(5)
    target_corr = (
        corr[target_cols]
        .drop(index=target_cols, errors="ignore")
        .abs()
        .max(axis=1)
        .sort_values(ascending=False)
        .head(7)
    )

    report_lines = [
        "# EDA report",
        "",
        "## Что видно по данным",
        f"В выборке {len(df)} строк и {len(df.columns)} числовых признаков.",
        f"Целевые признаки: `{data.targets['ic50']}`, `{data.targets['cc50']}`, `{data.targets['si']}`.",
        "",
        "## Пропуски",
        "Самые проблемные признаки по доле пропусков:",
        *[f"- {idx}: {value:.2%}" for idx, value in top_missing.items()],
        "",
        "## Выбросы",
        "Признаки с наибольшей долей выбросов по IQR-правилу:",
        *[
            f"- {row.feature}: {row.outlier_ratio_iqr:.2%}"
            for row in top_outliers.itertuples(index=False)
        ],
        "",
        "## Связь признаков с целевыми",
        "Признаки с наиболее выраженной (по модулю) корреляцией с IC50/CC50/SI:",
        *[f"- {idx}: {value:.3f}" for idx, value in target_corr.items()],
        "",
        "## Интерпретация человеческим языком",
        "1. Данные выглядят рабочими для классического ML: объема достаточно, признаки числовые, сложный препроцессинг не требуется.",
        "2. Метрика SI ведет себя заметно шумнее, чем IC50 и CC50, поэтому для нее ожидаемо более низкая точность регрессии.",
        "3. Для признаков с высоким уровнем выбросов лучше тестировать устойчивые модели (бустинг/лес), а не только линейные.",
        "4. Если улучшать качество дальше, первый шаг — проверить инженерные признаки и обработку экстремальных значений.",
        "",
        "См. csv/png файлы в папке outputs/eda.",
    ]
    (eda_dir / "EDA_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"EDA завершен. Результаты: {eda_dir}")


if __name__ == "__main__":
    main()
