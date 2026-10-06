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
    "reports/fold_results.csv"
)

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


def market_probabilities(row):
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


def create_model():
    return Pipeline(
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


def main():
    df = pd.read_csv(DATA_FILE)

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(
        drop=True
    )

    test_size = len(df) // 6
    rows = []

    for fold in range(1, 6):
        train_end = test_size * fold
        test_start = train_end
        test_end = min(
            test_start + test_size,
            len(df),
        )

        train_data = df.iloc[:train_end]
        test_data = df.iloc[
            test_start:test_end
        ].reset_index(drop=True)

        x_train = train_data[FEATURE_COLUMNS]
        y_train = train_data["target"]
        x_test = test_data[FEATURE_COLUMNS]
        y_test = test_data["target"]

        model = create_model()
        model.fit(x_train, y_train)

        predictions = model.predict(x_test)

        raw_probabilities = model.predict_proba(
            x_test
        )

        probabilities = align_probabilities(
            model,
            raw_probabilities,
        )

        model_profit = 0.0
        model_bets = 0
        model_wins = 0

        market_profit = 0.0
        market_bets = 0
        market_wins = 0

        for index, match in test_data.iterrows():
            if pd.isna(match["odds_home"]):
                continue

            if pd.isna(match["odds_draw"]):
                continue

            if pd.isna(match["odds_away"]):
                continue

            model_probs = probabilities[index]

            best_index = int(
                np.argmax(model_probs)
            )

            predicted_outcome = OUTCOMES[best_index]
            model_probability = model_probs[best_index]

            market_probs = market_probabilities(
                match
            )

            market_probability = market_probs[
                best_index
            ]

            edge = (
                model_probability
                - market_probability
            )

            if predicted_outcome == "H":
                model_odds = match["odds_home"]
            elif predicted_outcome == "D":
                model_odds = match["odds_draw"]
            else:
                model_odds = match["odds_away"]

            if (
                model_probability >= MINIMUM_PROBABILITY
                and edge >= MINIMUM_EDGE
            ):
                model_bets += 1

                if match["target"] == predicted_outcome:
                    model_wins += 1
                    model_profit += model_odds - 1
                else:
                    model_profit -= 1

            bookmaker_odds = {
                "H": match["odds_home"],
                "D": match["odds_draw"],
                "A": match["odds_away"],
            }

            favorite = min(
                bookmaker_odds,
                key=bookmaker_odds.get,
            )

            market_bets += 1

            if match["target"] == favorite:
                market_wins += 1
                market_profit += (
                    bookmaker_odds[favorite] - 1
                )
            else:
                market_profit -= 1

        rows.append(
            {
                "fold": fold,
                "test_start": test_data["date"].min(),
                "test_end": test_data["date"].max(),
                "model_accuracy": accuracy_score(
                    y_test,
                    predictions,
                ),
                "model_bets": model_bets,
                "model_wins": model_wins,
                "model_profit": model_profit,
                "model_roi": (
                    model_profit / model_bets
                    if model_bets > 0
                    else 0.0
                ),
                "market_bets": market_bets,
                "market_wins": market_wins,
                "market_profit": market_profit,
                "market_roi": (
                    market_profit / market_bets
                    if market_bets > 0
                    else 0.0
                ),
            }
        )

    report = pd.DataFrame(rows)

    Path("reports").mkdir(exist_ok=True)

    report.to_csv(
        REPORT_FILE,
        index=False,
    )

    print()
    print("Fold-by-fold results:")
    print(report.to_string(index=False))
    print()
    print(f"Saved report to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
