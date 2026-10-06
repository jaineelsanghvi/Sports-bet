from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_FILE = Path(
    "data/processed/features_final.csv"
)
REPORT_FILE = Path("reports/model_comparison.csv")


FEATURE_COLUMNS = [
    "home_elo",
    "away_elo",
    "elo_difference",
    "home_points_last_5",
    "away_points_last_5",
    "home_goals_for_last_5",
    "away_goals_for_last_5",
    "home_goals_against_last_5",
    "away_goals_against_last_5",
    "home_shots_last_5",
    "away_shots_last_5",
    "home_win_rate_at_home",
    "away_win_rate_away",
    "home_days_rest",
    "away_days_rest",
    "market_home_probability",
    "market_draw_probability",
    "market_away_probability",
    "bookmaker_margin",
    "home_shots_on_target_last_5",
    "away_shots_on_target_last_5",
    "home_corners_last_5",
    "away_corners_last_5",
    "home_clean_sheet_rate_last_5",
    "away_clean_sheet_rate_last_5",
]


def multiclass_brier_score(y_true, probabilities):
    class_order = ["A", "D", "H"]
    score = 0.0

    for actual, predicted_probabilities in zip(
        y_true,
        probabilities,
    ):
        actual_vector = np.array(
            [
                1.0 if actual == class_name else 0.0
                for class_name in class_order
            ]
        )

        score += np.sum(
            (predicted_probabilities - actual_vector) ** 2
        )

    return score / len(y_true)


def align_probabilities(model, probabilities):
    """
    Make every model's probabilities use this order:
    Away win, Draw, Home win.
    """
    output = np.zeros(
        (len(probabilities), 3)
    )

    class_order = ["A", "D", "H"]

    for index, class_name in enumerate(model.classes_):
        target_index = class_order.index(class_name)
        output[:, target_index] = probabilities[:, index]

    return output


def evaluate_model(name, model, x_train, x_test, y_train, y_test):
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    raw_probabilities = model.predict_proba(x_test)
    probabilities = align_probabilities(
        model,
        raw_probabilities,
    )

    return {
        "model": name,
        "accuracy": accuracy_score(
            y_test,
            predictions,
        ),
        "macro_f1": f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "log_loss": log_loss(
            y_test,
            probabilities,
            labels=["A", "D", "H"],
        ),
        "brier_score": multiclass_brier_score(
            y_test.to_numpy(),
            probabilities,
        ),
    }


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Run builder.py before comparing models."
        )

    df = pd.read_csv(DATA_FILE)

    df = df.sort_values("date").reset_index(drop=True)

    x = df[FEATURE_COLUMNS]
    y = df["target"]

    split_index = int(len(df) * 0.80)

    x_train = x.iloc[:split_index]
    x_test = x.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    print(f"Training matches: {len(x_train)}")
    print(f"Testing matches: {len(x_test)}")
    print()

    models = {
        "majority_baseline": Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="median"),
                ),
                (
                    "model",
                    DummyClassifier(
                        strategy="most_frequent"
                    ),
                ),
            ]
        ),

        "logistic_regression": Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="median"),
                ),
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "model",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),

        "random_forest": Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="median"),
                ),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),

        "gradient_boosting": Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="median"),
                ),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=300,
                        learning_rate=0.05,
                        max_leaf_nodes=15,
                        l2_regularization=1.0,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    results = []

    for name, model in models.items():
        print(f"Training {name}...")

        result = evaluate_model(
            name,
            model,
            x_train,
            x_test,
            y_train,
            y_test,
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="log_loss",
        ascending=True,
    )

    Path("reports").mkdir(exist_ok=True)

    results_df.to_csv(
        REPORT_FILE,
        index=False,
    )

    print()
    print("Model comparison:")
    print(results_df.to_string(index=False))
    print()
    print(f"Saved report to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
