from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


DATA_FILE = Path(
    "data/processed/features_with_market.csv"
)

REPORT_FILE = Path(
    "reports/threshold_results.csv"
)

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
]

OUTCOMES = ["A", "D", "H"]

EDGE_THRESHOLDS = [
    0.01,
    0.02,
    0.03,
    0.04,
    0.05,
]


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

    df = df.sort_values("date").reset_index(
        drop=True
    )

    test_size = len(df) // 6

    results = {
        threshold: {
            "bets": 0,
            "wins": 0,
            "profit": 0.0,
        }
        for threshold in EDGE_THRESHOLDS
    }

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

        model = create_model()
        model.fit(x_train, y_train)

        raw_probabilities = model.predict_proba(
            x_test
        )

        probabilities = align_probabilities(
            model,
            raw_probabilities,
        )

        for index, row in test_data.iterrows():
            if pd.isna(row["odds_home"]):
                continue

            if pd.isna(row["odds_draw"]):
                continue

            if pd.isna(row["odds_away"]):
                continue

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

            if model_probability < 0.50:
                continue

            if predicted_outcome == "H":
                odds = row["odds_home"]
            elif predicted_outcome == "D":
                odds = row["odds_draw"]
            else:
                odds = row["odds_away"]

            for threshold in EDGE_THRESHOLDS:
                if edge < threshold:
                    continue

                results[threshold]["bets"] += 1

                if row["target"] == predicted_outcome:
                    results[threshold]["wins"] += 1
                    results[threshold]["profit"] += odds - 1
                else:
                    results[threshold]["profit"] -= 1

    report_rows = []

    for threshold, result in results.items():
        bets = result["bets"]
        wins = result["wins"]
        profit = result["profit"]

        report_rows.append(
            {
                "minimum_edge": threshold,
                "bets": bets,
                "wins": wins,
                "win_rate": (
                    wins / bets
                    if bets > 0
                    else 0.0
                ),
                "profit_units": profit,
                "roi": (
                    profit / bets
                    if bets > 0
                    else 0.0
                ),
            }
        )

    report = pd.DataFrame(report_rows)

    report = report.sort_values(
        "roi",
        ascending=False,
    )

    Path("reports").mkdir(exist_ok=True)

    report.to_csv(
        REPORT_FILE,
        index=False,
    )

    print()
    print("Threshold results:")
    print(report.to_string(index=False))
    print()
    print(f"Saved report to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
