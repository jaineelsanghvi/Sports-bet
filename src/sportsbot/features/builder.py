from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_FILE = Path("data/processed/matches_with_elo.csv")
OUTPUT_FILE = Path("data/processed/features.csv")


def average(values, default=0.0):
    if not values:
        return default

    return float(np.mean(values))


def points_from_result(result):
    if result == "H":
        return 3
    if result == "D":
        return 1
    return 0


def reverse_result(result):
    if result == "H":
        return "A"
    if result == "A":
        return "H"
    return "D"


def get_recent(history, number=5):
    return history[-number:]


def build_features():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            "Run elo.py before running builder.py."
        )

    df = pd.read_csv(INPUT_FILE)
    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    # All previous matches for each team.
    team_history = defaultdict(list)

    # Previous home matches and away matches.
    home_history = defaultdict(list)
    away_history = defaultdict(list)

    last_match_date = {}

    feature_rows = []

    for _, match in df.iterrows():
        league = match["league"]
        home_team = match["home_team"]
        away_team = match["away_team"]

        home_key = (league, home_team)
        away_key = (league, away_team)

        home_previous = team_history[home_key]
        away_previous = team_history[away_key]

        home_recent = get_recent(home_previous)
        away_recent = get_recent(away_previous)

        home_recent_home = get_recent(home_history[home_key])
        away_recent_away = get_recent(away_history[away_key])

        home_days_rest = 7
        away_days_rest = 7

        if home_key in last_match_date:
            home_days_rest = (
                match["date"] - last_match_date[home_key]
            ).days

        if away_key in last_match_date:
            away_days_rest = (
                match["date"] - last_match_date[away_key]
            ).days

        home_points = [
            points_from_result(item["result"])
            for item in home_recent
        ]

        away_points = [
            points_from_result(item["result"])
            for item in away_recent
        ]

        home_goals_for = [
            item["goals_for"]
            for item in home_recent
        ]

        away_goals_for = [
            item["goals_for"]
            for item in away_recent
        ]

        home_goals_against = [
            item["goals_against"]
            for item in home_recent
        ]

        away_goals_against = [
            item["goals_against"]
            for item in away_recent
        ]

        home_shots = [
            item["shots_for"]
            for item in home_recent
            if item["shots_for"] is not None
        ]

        away_shots = [
            item["shots_for"]
            for item in away_recent
            if item["shots_for"] is not None
        ]

        home_home_results = [
            item["result"]
            for item in home_recent_home
        ]

        away_away_results = [
            item["result"]
            for item in away_recent_away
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

        feature_rows.append(
            {
                "date": match["date"],
                "league": league,
                "home_team": home_team,
                "away_team": away_team,

                # ELO values were calculated before this match.
                "home_elo": match["home_elo"],
                "away_elo": match["away_elo"],
                "elo_difference": match["elo_difference"],

                # Recent points.
                "home_points_last_5": average(
                    home_points,
                    default=1.0,
                ),
                "away_points_last_5": average(
                    away_points,
                    default=1.0,
                ),

                # Recent goals.
                "home_goals_for_last_5": average(
                    home_goals_for,
                    default=1.2,
                ),
                "away_goals_for_last_5": average(
                    away_goals_for,
                    default=1.0,
                ),
                "home_goals_against_last_5": average(
                    home_goals_against,
                    default=1.2,
                ),
                "away_goals_against_last_5": average(
                    away_goals_against,
                    default=1.2,
                ),

                # Recent shots.
                "home_shots_last_5": average(
                    home_shots,
                    default=10.0,
                ),
                "away_shots_last_5": average(
                    away_shots,
                    default=10.0,
                ),

                # Home and away records.
                "home_win_rate_at_home": home_win_rate,
                "away_win_rate_away": away_win_rate,

                # Rest.
                "home_days_rest": min(home_days_rest, 30),
                "away_days_rest": min(away_days_rest, 30),

                # Real bookmaker odds, if available.
                "odds_home": match.get(
                    "odds_home_average",
                    np.nan,
                ),
                "odds_draw": match.get(
                    "odds_draw_average",
                    np.nan,
                ),
                "odds_away": match.get(
                    "odds_away_average",
                    np.nan,
                ),

                # Prediction target.
                "target": match["result"],
            }
        )

        # Update histories only after features are created.
        home_result = match["result"]
        away_result = reverse_result(home_result)

        home_shots_value = match.get("home_shots")
        away_shots_value = match.get("away_shots")

        if pd.isna(home_shots_value):
            home_shots_value = None

        if pd.isna(away_shots_value):
            away_shots_value = None

        team_history[home_key].append(
            {
                "result": home_result,
                "goals_for": match["home_goals"],
                "goals_against": match["away_goals"],
                "shots_for": home_shots_value,
            }
        )

        team_history[away_key].append(
            {
                "result": away_result,
                "goals_for": match["away_goals"],
                "goals_against": match["home_goals"],
                "shots_for": away_shots_value,
            }
        )

        home_history[home_key].append(
            {"result": home_result}
        )

        away_history[away_key].append(
            {"result": away_result}
        )

        last_match_date[home_key] = match["date"]
        last_match_date[away_key] = match["date"]

    features = pd.DataFrame(feature_rows)

    features = features.dropna(
        subset=[
            "home_elo",
            "away_elo",
            "target",
        ]
    )

    features.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(f"Saved features to: {OUTPUT_FILE}")
    print(f"Rows: {len(features)}")
    print(f"Columns: {len(features.columns)}")
    print()
    print(features.head())


if __name__ == "__main__":
    build_features()
