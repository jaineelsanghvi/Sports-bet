from datetime import datetime, timezone
from io import BytesIO
import os
import re
import unicodedata

import numpy as np
import pandas as pd
import requests

from sportsbot.paper_trading.predict_match import (
    FEATURES_FILE,
    MATCHES_FILE,
    FEATURE_COLUMNS,
    create_model,
)

from sportsbot.paper_trading.predict_next_csv import (
    find_local_team,
    predict_match,
)


FOOTBALL_DATA_URL = (
    "https://api.football-data.org/v4"
)

FIXTURES_ODDS_URL = (
    "https://football-data.co.uk/fixtures.csv"
)

LEAGUES = {
    "EPL": "PL",
    "LaLiga": "PD",
    "Bundesliga": "BL1",
    "SerieA": "SA",
    "Ligue1": "FL1",
}

NUMBER_OF_MATCHES = 5


def normalize_team_name(name):
    text = unicodedata.normalize(
        "NFKD",
        str(name),
    )

    text = text.encode(
        "ascii",
        "ignore",
    ).decode()

    text = text.lower()
    text = text.replace("football club", "")
    text = text.replace(" fc", "")
    text = text.replace(" afc", "")

    return re.sub(
        r"[^a-z0-9]",
        "",
        text,
    )


def choose_odds_columns(df):
    possible_columns = [
        ("AvgH", "AvgD", "AvgA"),
        ("B365H", "B365D", "B365A"),
        ("MaxH", "MaxD", "MaxA"),
    ]

    for columns in possible_columns:
        if all(
            column in df.columns
            for column in columns
        ):
            return columns

    return None


def fetch_scheduled_matches(
    competition_code,
    token,
):
    response = requests.get(
        f"{FOOTBALL_DATA_URL}/competitions/"
        f"{competition_code}/matches",
        headers={
            "X-Auth-Token": token,
        },
        params={
            "status": "SCHEDULED",
            "limit": 100,
        },
        timeout=30,
    )

    response.raise_for_status()

    data = response.json()
    matches = data.get("matches", [])

    now = datetime.now(timezone.utc)
    upcoming = []

    for match in matches:
        match_date = pd.to_datetime(
            match["utcDate"],
            utc=True,
        ).to_pydatetime()

        if match_date <= now:
            continue

        upcoming.append(
            {
                "date": match_date,
                "home_team": match[
                    "homeTeam"
                ]["name"],
                "away_team": match[
                    "awayTeam"
                ]["name"],
            }
        )

    upcoming.sort(
        key=lambda item: item["date"]
    )

    return upcoming[:NUMBER_OF_MATCHES]


def download_odds_file():
    response = requests.get(
        FIXTURES_ODDS_URL,
        timeout=30,
    )

    response.raise_for_status()

    return pd.read_csv(
        BytesIO(response.content),
        low_memory=False,
    )


def find_odds(
    fixture,
    odds_df,
    odds_columns,
):
    odds_df = odds_df.copy()

    odds_df["Date"] = pd.to_datetime(
        odds_df["Date"],
        dayfirst=True,
        errors="coerce",
    )

    fixture_date = pd.Timestamp(
        fixture["date"]
    ).tz_localize(None)

    fixture_home = normalize_team_name(
        fixture["home_team"]
    )

    fixture_away = normalize_team_name(
        fixture["away_team"]
    )

    for _, row in odds_df.iterrows():
        if pd.isna(row["Date"]):
            continue

        row_home = normalize_team_name(
            row["HomeTeam"]
        )

        row_away = normalize_team_name(
            row["AwayTeam"]
        )

        date_difference = abs(
            (row["Date"] - fixture_date).days
        )

        if (
            row_home == fixture_home
            and row_away == fixture_away
            and date_difference <= 3
        ):
            home_column = odds_columns[0]
            draw_column = odds_columns[1]
            away_column = odds_columns[2]

            if pd.isna(row[home_column]):
                return None

            if pd.isna(row[draw_column]):
                return None

            if pd.isna(row[away_column]):
                return None

            return {
                "home": float(row[home_column]),
                "draw": float(row[draw_column]),
                "away": float(row[away_column]),
            }

    return None


def main():
    token = os.getenv(
        "FOOTBALL_DATA_API_KEY"
    )

    if not token:
        raise RuntimeError(
            "FOOTBALL_DATA_API_KEY is missing."
        )

    print(
        "Downloading current fixture odds..."
    )

    odds_df = download_odds_file()

    odds_columns = choose_odds_columns(
        odds_df
    )

    if odds_columns is None:
        raise RuntimeError(
            "No odds columns found."
        )

    matches = pd.read_csv(MATCHES_FILE)
    features = pd.read_csv(FEATURES_FILE)

    matches["date"] = pd.to_datetime(
        matches["date"]
    )

    matches = matches.sort_values(
        "date"
    )

    model = create_model()

    model.fit(
        features[FEATURE_COLUMNS],
        features["target"],
    )

    for league, competition_code in LEAGUES.items():
        print()
        print(f"========== {league} ==========")

        try:
            fixtures = fetch_scheduled_matches(
                competition_code,
                token,
            )
        except requests.HTTPError as error:
            print(f"Fixture API error: {error}")
            continue

        if not fixtures:
            print("No scheduled matches found.")
            continue

        for fixture in fixtures:
            display_home = fixture["home_team"]
            display_away = fixture["away_team"]

            local_home = find_local_team(
                display_home,
                league,
                matches,
            )

            local_away = find_local_team(
                display_away,
                league,
                matches,
            )

            print(
                f"{display_home} vs "
                f"{display_away}"
            )
            print(
                f"Kickoff: {fixture['date']}"
            )

            if local_home is None:
                print(
                    "Home team was not found "
                    "in historical data."
                )
                print("-" * 60)
                continue

            if local_away is None:
                print(
                    "Away team was not found "
                    "in historical data."
                )
                print("-" * 60)
                continue

            odds = find_odds(
                fixture,
                odds_df,
                odds_columns,
            )

            if odds is None:
                print(
                    "Fixture found, but current odds "
                    "are not available yet."
                )
                print("-" * 60)
                continue

            prediction_fixture = {
                "date": fixture["date"],
                "home_team": local_home,
                "away_team": local_away,
                "display_home": display_home,
                "display_away": display_away,
            }

            try:
                predict_match(
                    model=model,
                    matches=matches,
                    fixture=prediction_fixture,
                    league=league,
                    odds_home=odds["home"],
                    odds_draw=odds["draw"],
                    odds_away=odds["away"],
                )
            except ValueError as error:
                print(f"Prediction error: {error}")

    print()
    print(
        "Finished. Results were saved to "
        "reports/paper_trades.csv"
    )


if __name__ == "__main__":
    main()
