from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from common import (
    build_numeric_preprocessor,
    load_dataset,
    regression_metrics,
    save_feature_importance,
    save_table,
    train_test,
)


def main() -> None:
    data = load_dataset()
    target = data.targets["si"]
    # SI вычисляется через IC50 и CC50, поэтому исключаем эти столбцы из признаков,
    # чтобы получить честную оценку предсказания по остальным характеристикам.
    data.feature_columns = [
        col for col in data.feature_columns if col not in (data.targets["ic50"], data.targets["cc50"])
    ]
    x_train, x_test, y_train, y_test = train_test(data, target)
    preprocessor = build_numeric_preprocessor(data.feature_columns)

    models = {
        "ridge": (Ridge(), {"model__alpha": [0.1, 1.0, 10.0, 50.0]}),
        "random_forest": (
            RandomForestRegressor(random_state=42),
            {"model__n_estimators": [200, 400], "model__max_depth": [None, 8, 16]},
        ),
        "gradient_boosting": (
            GradientBoostingRegressor(random_state=42),
            {
                "model__n_estimators": [200, 400],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3],
            },
        ),
    }

    rows = []
    best_estimators = {}
    for model_name, (estimator, grid) in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        search = GridSearchCV(pipe, grid, cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
        search.fit(x_train, y_train)
        best_estimators[model_name] = search.best_estimator_
        pred = search.predict(x_test)
        metrics = regression_metrics(y_test, pred)
        rows.append(
            {
                "target": target,
                "model": model_name,
                "best_params": search.best_params_,
                **metrics,
            }
        )

    result_df = pd.DataFrame(rows).sort_values("rmse")
    path = save_table(result_df, "regression_si_results.csv")
    for model_name in ("random_forest", "gradient_boosting"):
        model = best_estimators[model_name].named_steps["model"]
        fi_path = save_feature_importance(
            data.feature_columns,
            model.feature_importances_,
            f"feature_importance_si_{model_name}.csv",
        )
        print(f"Важности признаков: {fi_path}")
    print(f"Готово: {path}")
    print(result_df.to_string(index=False))


if __name__ == "__main__":
    main()
