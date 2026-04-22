from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from common import (
    build_numeric_preprocessor,
    classification_metrics,
    load_dataset,
    save_feature_importance,
    save_table,
    train_test,
)


def main() -> None:
    data = load_dataset()
    target = data.targets["si"]
    data.feature_columns = [
        col for col in data.feature_columns if col not in (data.targets["ic50"], data.targets["cc50"])
    ]
    median = data.df[target].median()
    x_train, x_test, y_train_raw, y_test_raw = train_test(data, target)
    y_train = (y_train_raw > median).astype(int)
    y_test = (y_test_raw > median).astype(int)

    preprocessor = build_numeric_preprocessor(data.feature_columns)
    models = {
        "logistic_regression": (
            LogisticRegression(max_iter=3000),
            {"model__C": [0.1, 1.0, 5.0], "model__class_weight": [None, "balanced"]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=42),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 8, 16],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=42),
            {"model__n_estimators": [200, 400], "model__learning_rate": [0.03, 0.05, 0.1]},
        ),
    }

    rows = []
    best_estimators = {}
    for model_name, (estimator, grid) in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        search = GridSearchCV(pipe, grid, cv=5, scoring="f1", n_jobs=-1)
        search.fit(x_train, y_train)
        best_estimators[model_name] = search.best_estimator_
        pred = search.predict(x_test)
        proba = search.predict_proba(x_test)[:, 1] if hasattr(search, "predict_proba") else None
        rows.append(
            {
                "task": f"{target} > median ({median:.6g})",
                "model": model_name,
                "best_params": search.best_params_,
                **classification_metrics(y_test, pred, proba),
            }
        )

    result_df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    path = save_table(result_df, "classification_si_median_results.csv")
    for model_name in ("random_forest", "gradient_boosting"):
        model = best_estimators[model_name].named_steps["model"]
        fi_path = save_feature_importance(
            data.feature_columns,
            model.feature_importances_,
            f"feature_importance_si_median_{model_name}.csv",
        )
        print(f"Важности признаков: {fi_path}")
    print(f"Готово: {path}")
    print(result_df.to_string(index=False))


if __name__ == "__main__":
    main()
