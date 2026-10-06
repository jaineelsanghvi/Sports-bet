from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_FILE = Path(
    "data/processed/features_final.csv"
)
REPORT_FILE = Path("reports/walk_forward_results.csv")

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

OUTCOMES = ["A", "D", "H"]


def align_probabilities(model, probabilities):
    aligned = np.zeros((len(probabilities), 3))

    for index, class_name in enumerate(model.classes_):
        outcome_index = OUTCOMES.index(class_name)
        aligned[:, outcome_index] = probabilities[:, index]

    return aligned


def create_models():
    return {
        "logistic_regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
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
                ("imputer", SimpleImputer(strategy="median")),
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
                ("imputer", SimpleImputer(strategy="median")),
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


def get_market_probabilities(row):
    odds = np.array(
        [
            row["odds_away"],
            row["odds_draw"],
            row["odds_home"],
        ],
        dtype=float,
    )

    implied = 1 / odds
    return implied / implied.sum()


def main():
    df = pd.read_csv(DATA_FILE)
    df = df.sort_values("date").reset_index(drop=True)

    n_folds = 5
    test_size = len(df) // (n_folds + 1)

    model_results = {
        name: {
            "folds": 0,
            "accuracy_total": 0,
            "bets": 0,
            "wins": 0,
            "profit": 0.0,
        }
        for name in create_models()
    }

    market_results = {
        "bets": 0,
        "wins": 0,
        "profit": 0.0,
    }

    for fold in range(1, n_folds + 1):
        train_end = test_size * fold
        test_start = train_end
        test_end = min(test_start + test_size, len(df))

        train_data = df.iloc[:train_end]
        test_data = df.iloc[test_start:test_end].reset_index(drop=True)

        x_train = train_data[FEATURE_COLUMNS]
        y_train = train_data["target"]
        x_test = test_data[FEATURE_COLUMNS]
        y_test = test_data["target"]

        print(
            f"Fold {fold}: "
            f"train={len(train_data)}, "
            f"test={len(test_data)}"
        )

        for name, model in create_models().items():
            model.fit(x_train, y_train)

            predictions = model.predict(x_test)
            raw_probabilities = model.predict_proba(x_test)
            probabilities = align_probabilities(
                model,
                raw_probabilities,
            )

            accuracy = accuracy_score(
                y_test,
                predictions,
            )

            result = model_results[name]
            result["folds"] += 1
            result["accuracy_total"] += accuracy

            for index, row in test_data.iterrows():
                if pd.isna(row["odds_home"]):
                    continue

                if pd.isna(row["odds_draw"]):
                    continue

                if pd.isna(row["odds_away"]):
                    continue

                model_probability_vector = probabilities[index]
                best_index = int(
                    np.argmax(model_probability_vector)
                )

                predicted_outcome = OUTCOMES[best_index]
                model_probability = (
                    model_probability_vector[best_index]
                )

                market_probabilities = get_market_probabilities(row)
                market_probability = (
                    market_probabilities[best_index]
                )

                edge = model_probability - market_probability

                if model_probability < 0.50:
                    continue

                if edge < 0.03:
                    continue

                if predicted_outcome == "H":
                    odds = row["odds_home"]
                elif predicted_outcome == "D":
                    odds = row["odds_draw"]
                else:
                    odds = row["odds_away"]

                result["bets"] += 1

                if row["target"] == predicted_outcome:
                    result["wins"] += 1
                    result["profit"] += odds - 1
                else:
                    result["profit"] -= 1

        # Bookmaker favorite baseline for this fold.
        for _, row in test_data.iterrows():
            if pd.isna(row["odds_home"]):
                continue

            if pd.isna(row["odds_draw"]):
                continue

            if pd.isna(row["odds_away"]):
                continue

            odds = {
                "H": row["odds_home"],
                "D": row["odds_draw"],
                "A": row["odds_away"],
            }

            favorite = min(odds, key=odds.get)

            market_results["bets"] += 1

            if row["target"] == favorite:
                market_results["wins"] += 1
                market_results["profit"] += odds[favorite] - 1
            else:
                market_results["profit"] -= 1

    report_rows = []

    for name, result in model_results.items():
        roi = (
            result["profit"] / result["bets"]
            if result["bets"] > 0
            else 0.0
        )

        report_rows.append(
            {
                "strategy": name,
                "average_accuracy": (
                    result["accuracy_total"]
                    / result["folds"]
                ),
                "bets": result["bets"],
                "wins": result["wins"],
                "win_rate": (
                    result["wins"] / result["bets"]
                    if result["bets"] > 0
                    else 0.0
                ),
                "profit_units": result["profit"],
                "roi": roi,
            }
        )

    market_roi = (
        market_results["profit"]
        / market_results["bets"]
        if market_results["bets"] > 0
        else 0.0
    )

    report_rows.append(
        {
            "strategy": "bookmaker_favorite",
            "average_accuracy": (
                market_results["wins"]
                / market_results["bets"]
            ),
            "bets": market_results["bets"],
            "wins": market_results["wins"],
            "win_rate": (
                market_results["wins"]
                / market_results["bets"]
            ),
            "profit_units": market_results["profit"],
            "roi": market_roi,
        }
    )

    report = pd.DataFrame(report_rows)
    report = report.sort_values("roi", ascending=False)

    Path("reports").mkdir(exist_ok=True)
    report.to_csv(REPORT_FILE, index=False)

    print()
    print("Walk-forward results:")
    print(report.to_string(index=False))
    print()
    print(f"Saved report to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
