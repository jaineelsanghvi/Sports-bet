from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_FILE = Path("data/processed/matches.csv")
OUTPUT_FILE = Path("data/processed/matches_with_elo.csv")

STARTING_ELO = 1500.0
K_FACTOR = 20.0
HOME_ADVANTAGE = 60.0


def expected_result(home_elo, away_elo):
    rating_difference = home_elo + HOME_ADVANTAGE - away_elo

    return 1 / (1 + 10 ** (-rating_difference / 400))


def result_score(result):
    if result == "H":
        return 1.0
    if result == "D":
        return 0.5
    return 0.0


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            "Run prepare_data.py before running the ELO script."
        )

    df = pd.read_csv(INPUT_FILE)
    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    ratings = defaultdict(lambda: STARTING_ELO)

    home_elos = []
    away_elos = []
    elo_differences = []

    for _, match in df.iterrows():
        league = match["league"]
        home_team = match["home_team"]
        away_team = match["away_team"]

        home_key = (league, home_team)
        away_key = (league, away_team)

        home_elo = ratings[home_key]
        away_elo = ratings[away_key]

        # Save ratings before the match result is known.
        home_elos.append(home_elo)
        away_elos.append(away_elo)
        elo_differences.append(
            home_elo + HOME_ADVANTAGE - away_elo
        )

        expected_home = expected_result(
            home_elo,
            away_elo,
        )

        actual_home = result_score(match["result"])

        change = K_FACTOR * (actual_home - expected_home)

        ratings[home_key] += change
        ratings[away_key] -= change

    df["home_elo"] = home_elos
    df["away_elo"] = away_elos
    df["elo_difference"] = elo_differences

    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved: {OUTPUT_FILE}")
    print(f"Matches processed: {len(df)}")
    print(f"Final teams rated: {len(ratings)}")
    print()
    print(df[
        [
            "date",
            "home_team",
            "away_team",
            "result",
            "home_elo",
            "away_elo",
            "elo_difference",
        ]
    ].head(10))


if __name__ == "__main__":
    main()
