from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_FILE = Path(
    "data/processed/features_final.csv"
)
REPORT_FILE = Path("reports/backtest_results.csv")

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


def bookmaker_probabilities(row):
    odds = np.array(
        [
            row["odds_away"],
            row["odds_draw"],
            row["odds_home"],
        ],
        dtype=float,
    )

    implied = 1 / odds

    # Remove the bookmaker's margin.
    return implied / implied.sum()


def calculate_betting_results(
    model_name,
    predictions,
    probabilities,
    test_data,
):
    total_profit = 0.0
    total_staked = 0.0
    bet_count = 0
    wins = 0

    for index, row in test_data.iterrows():
        model_probabilities = probabilities[index]

        best_index = int(
            np.argmax(model_probabilities)
        )

        predicted_outcome = OUTCOMES[best_index]
        model_probability = model_probabilities[best_index]

        market_probabilities = bookmaker_probabilities(row)
        market_probability = market_probabilities[best_index]

        edge = model_probability - market_probability

        # Only bet when the model has a meaningful edge.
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

        total_staked += 1
        bet_count += 1

        if row["target"] == predicted_outcome:
            total_profit += odds - 1
            wins += 1
        else:
            total_profit -= 1

    roi = (
        total_profit / total_staked
        if total_staked > 0
        else 0.0
    )

    win_rate = (
        wins / bet_count
        if bet_count > 0
        else 0.0
    )

    return {
        "model": model_name,
        "bets": bet_count,
        "wins": wins,
        "win_rate": win_rate,
        "profit_units": total_profit,
        "roi": roi,
    }


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Run builder.py before running the backtest."
        )

    df = pd.read_csv(DATA_FILE)
    df = df.sort_values("date").reset_index(drop=True)

    split_index = int(len(df) * 0.80)

    train_data = df.iloc[:split_index].copy()
    test_data = df.iloc[split_index:].copy()

    # Betting requires all three odds.
    test_with_odds = test_data.dropna(
        subset=[
            "odds_home",
            "odds_draw",
            "odds_away",
        ]
    ).copy()

    x_train = train_data[FEATURE_COLUMNS]
    y_train = train_data["target"]

    x_test = test_with_odds[FEATURE_COLUMNS]

    print(f"Training matches: {len(train_data)}")
    print(f"Test matches: {len(test_data)}")
    print(f"Test matches with odds: {len(test_with_odds)}")
    print()

    models = {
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
        print(f"Backtesting {name}...")

        model.fit(x_train, y_train)

        predictions = model.predict(x_test)
        raw_probabilities = model.predict_proba(x_test)
        probabilities = align_probabilities(
            model,
            raw_probabilities,
        )

        result = calculate_betting_results(
            name,
            predictions,
            probabilities,
            test_with_odds.reset_index(drop=True),
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="roi",
        ascending=False,
    )

    Path("reports").mkdir(exist_ok=True)

    results_df.to_csv(
        REPORT_FILE,
        index=False,
    )

    print()
    print("Backtest results:")
    print(results_df.to_string(index=False))
    print()
    print(f"Saved report to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
