from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline


DATA_FILE = Path(
    "data/processed/features_final.csv"
)
REPORT_FILE = Path(
    "reports/final_test_2025.csv"
)

FINAL_TEST_START = "2025-01-01"
MINIMUM_EDGE = 0.04
MINIMUM_PROBABILITY = 0.50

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
    aligned = np.zeros(
        (len(probabilities), 3)
    )

    for index, class_name in enumerate(model.classes_):
        outcome_index = OUTCOMES.index(class_name)

        aligned[:, outcome_index] = probabilities[
            :, index
        ]

    return aligned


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

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(
        drop=True
    )

    final_test_start = pd.Timestamp(
        FINAL_TEST_START
    )

    train_data = df[
        df["date"] < final_test_start
    ].copy()

    test_data = df[
        df["date"] >= final_test_start
    ].copy()

    test_data = test_data.dropna(
        subset=[
            "odds_home",
            "odds_draw",
            "odds_away",
        ]
    ).reset_index(drop=True)

    print(f"Training matches: {len(train_data)}")
    print(f"Final test matches: {len(test_data)}")
    print()

    x_train = train_data[FEATURE_COLUMNS]
    y_train = train_data["target"]
    x_test = test_data[FEATURE_COLUMNS]
    y_test = test_data["target"]

    model = Pipeline(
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
    )

    model.fit(x_train, y_train)

    predictions = model.predict(x_test)

    raw_probabilities = model.predict_proba(
        x_test
    )

    probabilities = align_probabilities(
        model,
        raw_probabilities,
    )

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    model_profit = 0.0
    model_bets = 0
    model_wins = 0

    market_profit = 0.0
    market_bets = 0
    market_wins = 0

    for index, row in test_data.iterrows():
        model_probs = probabilities[index]

        best_index = int(
            np.argmax(model_probs)
        )

        predicted_outcome = OUTCOMES[best_index]
        model_probability = model_probs[best_index]

        market_probs = get_market_probabilities(
            row
        )

        market_probability = market_probs[
            best_index
        ]

        edge = (
            model_probability
            - market_probability
        )

        if predicted_outcome == "H":
            model_odds = row["odds_home"]
        elif predicted_outcome == "D":
            model_odds = row["odds_draw"]
        else:
            model_odds = row["odds_away"]

        if (
            model_probability >= MINIMUM_PROBABILITY
            and edge >= MINIMUM_EDGE
        ):
            model_bets += 1

            if row["target"] == predicted_outcome:
                model_wins += 1
                model_profit += model_odds - 1
            else:
                model_profit -= 1

        market_odds = {
            "H": row["odds_home"],
            "D": row["odds_draw"],
            "A": row["odds_away"],
        }

        market_favorite = min(
            market_odds,
            key=market_odds.get,
        )

        market_bets += 1

        if row["target"] == market_favorite:
            market_wins += 1
            market_profit += (
                market_odds[market_favorite] - 1
            )
        else:
            market_profit -= 1

    model_roi = (
        model_profit / model_bets
        if model_bets > 0
        else 0.0
    )

    market_roi = (
        market_profit / market_bets
        if market_bets > 0
        else 0.0
    )

    results = pd.DataFrame(
        [
            {
                "strategy": "gradient_boosting",
                "accuracy": accuracy,
                "bets": model_bets,
                "wins": model_wins,
                "win_rate": (
                    model_wins / model_bets
                    if model_bets > 0
                    else 0.0
                ),
                "profit_units": model_profit,
                "roi": model_roi,
            },
            {
                "strategy": "bookmaker_favorite",
                "accuracy": (
                    market_wins / market_bets
                ),
                "bets": market_bets,
                "wins": market_wins,
                "win_rate": (
                    market_wins / market_bets
                ),
                "profit_units": market_profit,
                "roi": market_roi,
            },
        ]
    )

    Path("reports").mkdir(exist_ok=True)

    results.to_csv(
        REPORT_FILE,
        index=False,
    )

    print("Final 2025 test results:")
    print(results.to_string(index=False))
    print()
    print(f"Saved report to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
