import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


MATCHES_FILE = Path(
    "data/processed/matches_with_elo.csv"
)

FEATURES_FILE = Path(
    "data/processed/features_final.csv"
)

PAPER_FILE = Path(
    "reports/paper_trades.csv"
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


def average(values, default):
    values = [
        value
        for value in values
        if value is not None
        and not pd.isna(value)
    ]

    if not values:
        return default

    return float(np.mean(values))


def reverse_result(result):
    if result == "H":
        return "A"

    if result == "A":
        return "H"

    return "D"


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


def get_market_probabilities(
    odds_home,
    odds_draw,
    odds_away,
):
    implied = np.array(
        [
            1 / odds_away,
            1 / odds_draw,
            1 / odds_home,
        ]
    )

    margin = implied.sum() - 1
    probabilities = implied / implied.sum()

    return probabilities, margin


def build_team_history(matches):
    history = defaultdict(list)
    home_history = defaultdict(list)
    away_history = defaultdict(list)
    latest_elo = {}
    latest_date = {}

    for _, match in matches.iterrows():
        league = match["league"]
        home_team = match["home_team"]
        away_team = match["away_team"]

        home_key = (league, home_team)
        away_key = (league, away_team)

        home_result = match["result"]
        away_result = reverse_result(home_result)

        home_sot = match.get(
            "home_shots_on_target"
        )
        away_sot = match.get(
            "away_shots_on_target"
        )

        home_corners = match.get(
            "home_corners"
        )
        away_corners = match.get(
            "away_corners"
        )

        if pd.isna(home_sot):
            home_sot = None

        if pd.isna(away_sot):
            away_sot = None

        if pd.isna(home_corners):
            home_corners = None

        if pd.isna(away_corners):
            away_corners = None

        home_record = {
            "result": home_result,
            "goals_for": match["home_goals"],
            "goals_against": match["away_goals"],
            "shots": match.get("home_shots"),
            "shots_on_target": home_sot,
            "corners": home_corners,
            "clean_sheet": (
                1
                if match["away_goals"] == 0
                else 0
            ),
        }

        away_record = {
            "result": away_result,
            "goals_for": match["away_goals"],
            "goals_against": match["home_goals"],
            "shots": match.get("away_shots"),
            "shots_on_target": away_sot,
            "corners": away_corners,
            "clean_sheet": (
                1
                if match["home_goals"] == 0
                else 0
            ),
        }

        history[home_key].append(home_record)
        history[away_key].append(away_record)

        home_history[home_key].append(home_record)
        away_history[away_key].append(away_record)

        latest_elo[home_key] = match["home_elo"]
        latest_elo[away_key] = match["away_elo"]

        latest_date[home_key] = match["date"]
        latest_date[away_key] = match["date"]

    return (
        history,
        home_history,
        away_history,
        latest_elo,
        latest_date,
    )


def build_prediction_features(
    league,
    home_team,
    away_team,
    odds_home,
    odds_draw,
    odds_away,
    matches,
):
    (
        history,
        home_history,
        away_history,
        latest_elo,
        latest_date,
    ) = build_team_history(matches)

    home_key = (league, home_team)
    away_key = (league, away_team)

    home_records = history[home_key][-5:]
    away_records = history[away_key][-5:]

    home_home_records = home_history[
        home_key
    ][-5:]

    away_away_records = away_history[
        away_key
    ][-5:]

    home_elo = latest_elo.get(
    home_key,
    1500.0,
    )

    away_elo = latest_elo.get(
    away_key,
    1500.0,
    )

    home_points = [
        3 if row["result"] == "H"
        else 1 if row["result"] == "D"
        else 0
        for row in home_records
    ]

    away_points = [
        3 if row["result"] == "H"
        else 1 if row["result"] == "D"
        else 0
        for row in away_records
    ]

    home_goals_for = [
        row["goals_for"]
        for row in home_records
    ]

    away_goals_for = [
        row["goals_for"]
        for row in away_records
    ]

    home_goals_against = [
        row["goals_against"]
        for row in home_records
    ]

    away_goals_against = [
        row["goals_against"]
        for row in away_records
    ]

    home_shots = [
        row["shots"]
        for row in home_records
    ]

    away_shots = [
        row["shots"]
        for row in away_records
    ]

    home_sot = [
        row["shots_on_target"]
        for row in home_records
    ]

    away_sot = [
        row["shots_on_target"]
        for row in away_records
    ]

    home_corners = [
        row["corners"]
        for row in home_records
    ]

    away_corners = [
        row["corners"]
        for row in away_records
    ]

    home_clean_sheets = [
        row["clean_sheet"]
        for row in home_records
    ]

    away_clean_sheets = [
        row["clean_sheet"]
        for row in away_records
    ]

    home_home_results = [
        row["result"]
        for row in home_home_records
    ]

    away_away_results = [
        row["result"]
        for row in away_away_records
    ]

    home_win_rate = (
        home_home_results.count("H")
        / len(home_home_results)
        if home_home_results
        else 0.33
    )

    away_win_rate = (
        away_away_results.count("H")
        / len(away_away_results)
        if away_away_results
        else 0.33
    )

    current_date = pd.Timestamp.now()

    home_rest = (
        (current_date - latest_date[home_key]).days
        if home_key in latest_date
        else 7
    )

    away_rest = (
        (current_date - latest_date[away_key]).days
        if away_key in latest_date
        else 7
    )

    market_probs, bookmaker_margin = (
        get_market_probabilities(
            odds_home,
            odds_draw,
            odds_away,
        )
    )

    features = {
        "home_elo": home_elo,
        "away_elo": away_elo,
	"elo_difference": (
           home_elo + 60 - away_elo
	),
        "home_points_last_5": average(
            home_points,
            1.0,
        ),
        "away_points_last_5": average(
            away_points,
            1.0,
        ),
        "home_goals_for_last_5": average(
            home_goals_for,
            1.2,
        ),
        "away_goals_for_last_5": average(
            away_goals_for,
            1.0,
        ),
        "home_goals_against_last_5": average(
            home_goals_against,
            1.2,
        ),
        "away_goals_against_last_5": average(
            away_goals_against,
            1.2,
        ),
        "home_shots_last_5": average(
            home_shots,
            10.0,
        ),
        "away_shots_last_5": average(
            away_shots,
            10.0,
        ),
        "home_win_rate_at_home": home_win_rate,
        "away_win_rate_away": away_win_rate,
        "home_days_rest": min(home_rest, 30),
        "away_days_rest": min(away_rest, 30),
        "market_home_probability": market_probs[2],
        "market_draw_probability": market_probs[1],
        "market_away_probability": market_probs[0],
        "bookmaker_margin": bookmaker_margin,
        "home_shots_on_target_last_5": average(
            home_sot,
            3.0,
        ),
        "away_shots_on_target_last_5": average(
            away_sot,
            3.0,
        ),
        "home_corners_last_5": average(
            home_corners,
            5.0,
        ),
        "away_corners_last_5": average(
            away_corners,
            5.0,
        ),
        "home_clean_sheet_rate_last_5": average(
            home_clean_sheets,
            0.25,
        ),
        "away_clean_sheet_rate_last_5": average(
            away_clean_sheets,
            0.25,
        ),
    }

    return pd.DataFrame(
        [features],
        columns=FEATURE_COLUMNS,
    )


def save_paper_trade(record):
    PAPER_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    new_data = pd.DataFrame([record])

    if PAPER_FILE.exists():
        old_data = pd.read_csv(PAPER_FILE)
        new_data = pd.concat(
            [old_data, new_data],
            ignore_index=True,
        )

    new_data.to_csv(
        PAPER_FILE,
        index=False,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--league", required=True)
    parser.add_argument("--home", required=True)
    parser.add_argument("--away", required=True)
    parser.add_argument("--odds-home", type=float, required=True)
    parser.add_argument("--odds-draw", type=float, required=True)
    parser.add_argument("--odds-away", type=float, required=True)

    args = parser.parse_args()

    matches = pd.read_csv(MATCHES_FILE)
    features = pd.read_csv(FEATURES_FILE)

    matches["date"] = pd.to_datetime(
        matches["date"]
    )

    matches = matches.sort_values("date")

    x_train = features[FEATURE_COLUMNS]
    y_train = features["target"]

    model = create_model()
    model.fit(x_train, y_train)

    prediction_features = build_prediction_features(
        league=args.league,
        home_team=args.home,
        away_team=args.away,
        odds_home=args.odds_home,
        odds_draw=args.odds_draw,
        odds_away=args.odds_away,
        matches=matches,
    )

    raw_probabilities = model.predict_proba(
        prediction_features
    )

    probabilities = np.zeros(3)

    for index, class_name in enumerate(
        model.named_steps["model"].classes_
    ):
        outcome_index = OUTCOMES.index(class_name)
        probabilities[outcome_index] = (
            raw_probabilities[0, index]
        )

    best_index = int(
        np.argmax(probabilities)
    )

    prediction = OUTCOMES[best_index]
    model_probability = probabilities[best_index]

    market_probs, bookmaker_margin = (
        get_market_probabilities(
            args.odds_home,
            args.odds_draw,
            args.odds_away,
        )
    )

    market_probability = market_probs[best_index]

    edge = (
        model_probability
        - market_probability
    )

    if prediction == "H":
        selected_odds = args.odds_home
    elif prediction == "D":
        selected_odds = args.odds_draw
    else:
        selected_odds = args.odds_away

    if (
        model_probability >= MINIMUM_PROBABILITY
        and edge >= MINIMUM_EDGE
    ):
        recommendation = "PAPER BET"
    else:
        recommendation = "NO BET"

    outcome_names = {
        "H": "Home win",
        "D": "Draw",
        "A": "Away win",
    }

    print()
    print(
        f"{args.home} vs {args.away}"
    )
    print(
        f"Prediction: "
        f"{outcome_names[prediction]}"
    )
    print(
        f"Model probabilities: "
        f"Home={probabilities[2]:.3f}, "
        f"Draw={probabilities[1]:.3f}, "
        f"Away={probabilities[0]:.3f}"
    )
    print(
        f"Selected odds: {selected_odds:.2f}"
    )
    print(
        f"Model probability: "
        f"{model_probability:.3f}"
    )
    print(
        f"Market probability: "
        f"{market_probability:.3f}"
    )
    print(
        f"Edge: {edge:.3f}"
    )
    print(f"Recommendation: {recommendation}")

    record = {
        "created_at": datetime.now().isoformat(),
        "league": args.league,
        "home_team": args.home,
        "away_team": args.away,
        "odds_home": args.odds_home,
        "odds_draw": args.odds_draw,
        "odds_away": args.odds_away,
        "prediction": prediction,
        "model_probability": model_probability,
        "market_probability": market_probability,
        "edge": edge,
        "recommendation": recommendation,
        "actual_result": "",
    }

    save_paper_trade(record)

    print()
    print(f"Saved paper trade to: {PAPER_FILE}")


if __name__ == "__main__":
    main()
