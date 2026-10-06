from pathlib import Path

import pandas as pd

from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[3]

FEATURES_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mlb"
    / "features_with_pitchers.csv"
)

REPORT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "mlb_walk_forward.csv"
)


TARGET = "home_win"

FEATURE_COLUMNS = [
    "home_win_rate",
    "away_win_rate",
    "home_runs_for_avg",
    "away_runs_for_avg",
    "home_runs_against_avg",
    "away_runs_against_avg",
    "home_rest_days",
    "away_rest_days",
    "home_games_seen",
    "away_games_seen",
    "home_elo",
    "away_elo",
    "elo_difference",
    "expected_home_elo_win",
    "home_advantage",
    "home_starter_era",
    "away_starter_era",
    "home_starter_whip",
    "away_starter_whip",
    "home_starter_k9",
    "away_starter_k9",
    "home_starter_bb9",
    "away_starter_bb9",
    "home_starter_games_seen",
    "away_starter_games_seen",
]

def make_models():
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=15,
            random_state=42,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=2,
            random_state=42,
        ),
    }


def main():
    data = pd.read_csv(FEATURES_FILE)

    data = data.sort_values(
        "game_datetime"
    ).reset_index(drop=True)

    seasons = sorted(
        data["season"].unique()
    )

    all_results = []

    for test_season in seasons[1:]:
        train = data[
            data["season"] < test_season
        ]

        test = data[
            data["season"] == test_season
        ]

        if len(train) == 0 or len(test) == 0:
            continue

        X_train = train[FEATURE_COLUMNS]
        y_train = train[TARGET]

        X_test = test[FEATURE_COLUMNS]
        y_test = test[TARGET]

        print(
            f"Testing {test_season}: "
            f"train={len(train)}, "
            f"test={len(test)}"
        )

        models = make_models()

        for name, model in models.items():
            model.fit(
                X_train,
                y_train,
            )

            probabilities = model.predict_proba(
                X_test
            )[:, 1]

            predictions = (
                probabilities >= 0.5
            ).astype(int)

            all_results.append(
                {
                    "test_season": test_season,
                    "model": name,
                    "accuracy": accuracy_score(
                        y_test,
                        predictions,
                    ),
                    "log_loss": log_loss(
                        y_test,
                        probabilities,
                    ),
                    "brier_score": brier_score_loss(
                        y_test,
                        probabilities,
                    ),
                    "games": len(y_test),
                }
            )

        baseline_probability = y_train.mean()

        baseline_predictions = (
            [baseline_probability] * len(y_test)
        )

        baseline_classes = (
            baseline_probability >= 0.5
        )

        all_results.append(
            {
                "test_season": test_season,
                "model": "baseline",
                "accuracy": accuracy_score(
                    y_test,
                    [baseline_classes] * len(y_test),
                ),
                "log_loss": log_loss(
                    y_test,
                    baseline_predictions,
                ),
                "brier_score": brier_score_loss(
                    y_test,
                    baseline_predictions,
                ),
                "games": len(y_test),
            }
        )

    report = pd.DataFrame(all_results)

    report.to_csv(
        REPORT_FILE,
        index=False,
    )

    print()
    print("MLB walk-forward results:")
    print(report.to_string(index=False))
    print()
    print("Average results:")
    print(
        report.groupby("model")[
            [
                "accuracy",
                "log_loss",
                "brier_score",
            ]
        ].mean().sort_values("log_loss")
    )
    print()
    print(f"Saved report to {REPORT_FILE}")


if __name__ == "__main__":
    main()
