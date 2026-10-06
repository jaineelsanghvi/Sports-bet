from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_FILE = Path(
    "data/processed/features_with_market.csv"
)

MATCH_FILE = Path(
    "data/processed/matches_with_elo.csv"
)

OUTPUT_FILE = Path(
    "data/processed/features_final.csv"
)


def average(values, default=0.0):
    values = [
        value for value in values
        if value is not None and not pd.isna(value)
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


def main():
    features = pd.read_csv(INPUT_FILE)
    matches = pd.read_csv(MATCH_FILE)

    features["date"] = pd.to_datetime(
        features["date"]
    )

    matches["date"] = pd.to_datetime(
        matches["date"]
    )

    matches = matches.sort_values(
        "date"
    ).reset_index(drop=True)

    team_history = defaultdict(list)

    extra_rows = []

    for _, match in matches.iterrows():
        league = match["league"]
        home_team = match["home_team"]
        away_team = match["away_team"]

        home_key = (league, home_team)
        away_key = (league, away_team)

        home_previous = team_history[home_key][-5:]
        away_previous = team_history[away_key][-5:]

        home_sot = [
            item["shots_on_target"]
            for item in home_previous
        ]

        away_sot = [
            item["shots_on_target"]
            for item in away_previous
        ]

        home_corners = [
            item["corners"]
            for item in home_previous
        ]

        away_corners = [
            item["corners"]
            for item in away_previous
        ]

        home_clean_sheets = [
            item["clean_sheet"]
            for item in home_previous
        ]

        away_clean_sheets = [
            item["clean_sheet"]
            for item in away_previous
        ]

        extra_rows.append(
            {
                "date": match["date"],
                "league": league,
                "home_team": home_team,
                "away_team": away_team,

                "home_shots_on_target_last_5": average(
                    home_sot,
                    default=3.0,
                ),
                "away_shots_on_target_last_5": average(
                    away_sot,
                    default=3.0,
                ),
                "home_corners_last_5": average(
                    home_corners,
                    default=5.0,
                ),
                "away_corners_last_5": average(
                    away_corners,
                    default=5.0,
                ),
                "home_clean_sheet_rate_last_5": average(
                    home_clean_sheets,
                    default=0.25,
                ),
                "away_clean_sheet_rate_last_5": average(
                    away_clean_sheets,
                    default=0.25,
                ),
            }
        )

        home_goals = match["home_goals"]
        away_goals = match["away_goals"]

        home_clean_sheet = (
            1 if away_goals == 0 else 0
        )

        away_clean_sheet = (
            1 if home_goals == 0 else 0
        )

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

        home_result = match["result"]
        away_result = reverse_result(home_result)

        team_history[home_key].append(
            {
                "result": home_result,
                "shots_on_target": home_sot,
                "corners": home_corners,
                "clean_sheet": home_clean_sheet,
            }
        )

        team_history[away_key].append(
            {
                "result": away_result,
                "shots_on_target": away_sot,
                "corners": away_corners,
                "clean_sheet": away_clean_sheet,
            }
        )

    extra_features = pd.DataFrame(extra_rows)

    merged = features.merge(
        extra_features,
        on=[
            "date",
            "league",
            "home_team",
            "away_team",
        ],
        how="left",
    )

    merged.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(f"Saved: {OUTPUT_FILE}")
    print(f"Rows: {len(merged)}")
    print()
    print(
        merged[
            [
                "home_team",
                "away_team",
                "home_shots_on_target_last_5",
                "away_shots_on_target_last_5",
                "home_corners_last_5",
                "away_corners_last_5",
            ]
        ].head()
    )


if __name__ == "__main__":
    main()
