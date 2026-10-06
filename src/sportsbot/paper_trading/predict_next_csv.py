from difflib import SequenceMatcher
from datetime import datetime
from io import BytesIO
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
import requests

from sportsbot.paper_trading.predict_match import (
    FEATURES_FILE,
    MATCHES_FILE,
    FEATURE_COLUMNS,
    OUTCOMES,
    build_prediction_features,
    create_model,
    save_paper_trade,
)


FIXTURES_URL = (
    "https://football-data.co.uk/fixtures.csv"
)

NUMBER_OF_MATCHES = 5
MINIMUM_PROBABILITY = 0.50
MINIMUM_EDGE = 0.04

LEAGUES = {
    "EPL": "E0",
    "LaLiga": "SP1",
    "Bundesliga": "D1",
    "SerieA": "I1",
    "Ligue1": "F1",
}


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

    text = re.sub(
        r"\b(fc|afc|cf)\b",
        " ",
        text,
    )

    text = re.sub(
        r"\bfootball club\b",
        " ",
        text,
    )

    text = re.sub(
        r"\bclub\b",
        " ",
        text,
    )

    text = re.sub(
        r"[^a-z0-9]",
        "",
        text,
    )

    aliases = {
        "ipswichtown": "ipswich",
        "ipswichtownfc": "ipswich",
        "sunderland": "sunderland",
        "sunderlandafc": "sunderland",
        "brightonhovealbion": "brighton",
        "brighton": "brighton",
        "afcbournemouth": "bournemouth",
        "bournemouth": "bournemouth",
        "astonvilla": "astonvilla",
        "brentford": "brentford",
        "leedsunited": "leedsunited",
        "malaga": "malaga",
        "rcdespanyoldebarcelona": "espanyol",
        "espanyol": "espanyol",
        "rayovallecanodemadrid": "rayovallecano",
        "rayovallecano": "rayovallecano",
        "atleticodemadrid": "atleticomadrid",
        "atleticomadrid": "atleticomadrid",
        "deportivoalaves": "alaves",
        "alaves": "alaves",
        "barcelona": "barcelona",
        "realmadrid": "realmadrid",
        "villarreal": "villarreal",
    }

    return aliases.get(text, text)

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


def find_local_team(team_name, league, matches):
    league_matches = matches[
        matches["league"] == league
    ]

    available_teams = sorted(
        set(
            league_matches["home_team"].tolist()
            + league_matches["away_team"].tolist()
        )
    )

    target = normalize_team_name(team_name)

    # First try an exact normalized match.
    for available_team in available_teams:
        candidate = normalize_team_name(available_team)

        if candidate == target:
            return available_team

    # Then allow common naming differences.
    possible_matches = []

    for available_team in available_teams:
        candidate = normalize_team_name(available_team)

        if (
            candidate in target
            or target in candidate
        ):
            possible_matches.append(
                (len(candidate), available_team)
            )

    if possible_matches:
        possible_matches.sort(
            reverse=True
        )
        return possible_matches[0][1]

    # Finally use a cautious fuzzy match.
    scored_matches = []

    for available_team in available_teams:
        candidate = normalize_team_name(available_team)

        score = SequenceMatcher(
            None,
            target,
            candidate,
        ).ratio()

        scored_matches.append(
            (score, available_team)
        )

    scored_matches.sort(
        reverse=True
    )

    if scored_matches:
        best_score, best_team = scored_matches[0]

        if best_score >= 0.70:
            return best_team

    return None


def align_probabilities(model, raw_probabilities):
    probabilities = np.zeros(3)

    classes = model.named_steps[
        "model"
    ].classes_

    for index, class_name in enumerate(classes):
        outcome_index = OUTCOMES.index(
            class_name
        )

        probabilities[outcome_index] = (
            raw_probabilities[0][index]
        )

    return probabilities


def predict_match(
    model,
    matches,
    fixture,
    league,
    odds_home,
    odds_draw,
    odds_away,
):
    prediction_features = build_prediction_features(
        league=league,
        home_team=fixture["home_team"],
        away_team=fixture["away_team"],
        odds_home=odds_home,
        odds_draw=odds_draw,
        odds_away=odds_away,
        matches=matches,
    )

    raw_probabilities = model.predict_proba(
        prediction_features
    )

    probabilities = align_probabilities(
        model,
        raw_probabilities,
    )

    implied_probabilities = np.array(
        [
            1 / odds_away,
            1 / odds_draw,
            1 / odds_home,
        ]
    )

    market_probabilities = (
        implied_probabilities
        / implied_probabilities.sum()
    )

    best_index = int(
        np.argmax(probabilities)
    )

    prediction = OUTCOMES[best_index]

    model_probability = probabilities[
        best_index
    ]

    market_probability = market_probabilities[
        best_index
    ]

    edge = (
        model_probability
        - market_probability
    )

    if prediction == "H":
        selected_odds = odds_home
    elif prediction == "D":
        selected_odds = odds_draw
    else:
        selected_odds = odds_away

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

    print(
        f"{fixture['display_home']} vs "
        f"{fixture['display_away']}"
    )

    print(
        f"Kickoff: {fixture['date']}"
    )

    print(
        f"Prediction: "
        f"{outcome_names[prediction]}"
    )

    print(
        f"Probabilities: "
        f"Home={probabilities[2]:.3f}, "
        f"Draw={probabilities[1]:.3f}, "
        f"Away={probabilities[0]:.3f}"
    )

    print(
        f"Odds: "
        f"Home={odds_home:.2f}, "
        f"Draw={odds_draw:.2f}, "
        f"Away={odds_away:.2f}"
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

    print(
        f"Recommendation: {recommendation}"
    )

    print("-" * 60)

    save_paper_trade(
        {
            "created_at": datetime.now().isoformat(),
            "match_date": fixture["date"],
            "league": league,
            "home_team": fixture["display_home"],
            "away_team": fixture["display_away"],
            "odds_home": odds_home,
            "odds_draw": odds_draw,
            "odds_away": odds_away,
            "prediction": prediction,
            "model_probability": model_probability,
            "market_probability": market_probability,
            "edge": edge,
            "recommendation": recommendation,
            "actual_result": "",
        }
    )


def main():
    print("Downloading upcoming fixtures...")

    response = requests.get(
        FIXTURES_URL,
        timeout=30,
    )

    response.raise_for_status()

    fixtures = pd.read_csv(
        BytesIO(response.content),
        low_memory=False,
    )

    print(
        f"Downloaded {len(fixtures)} "
        "fixture rows."
    )

    if "Div" not in fixtures.columns:
        raise RuntimeError(
            "The fixture file does not contain "
            "a Div column."
        )

    odds_columns = choose_odds_columns(
        fixtures
    )

    if odds_columns is None:
        raise RuntimeError(
            "No usable odds columns were found."
        )

    odds_home_column = odds_columns[0]
    odds_draw_column = odds_columns[1]
    odds_away_column = odds_columns[2]

    print(
        "Using odds columns: "
        f"{odds_home_column}, "
        f"{odds_draw_column}, "
        f"{odds_away_column}"
    )

    fixtures["Date"] = pd.to_datetime(
        fixtures["Date"],
        dayfirst=True,
        errors="coerce",
    )

    fixtures = fixtures.dropna(
        subset=["Date"]
    )

    today = pd.Timestamp.now().normalize()

    fixtures = fixtures[
        fixtures["Date"] >= today
    ].copy()

    fixtures = fixtures.sort_values(
        "Date"
    )

    matches = pd.read_csv(
        MATCHES_FILE
    )

    features = pd.read_csv(
        FEATURES_FILE
    )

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

    total_predictions = 0

    for league, league_code in LEAGUES.items():
        print()
        print(f"========== {league} ==========")

        league_fixtures = fixtures[
            fixtures["Div"] == league_code
        ].head(NUMBER_OF_MATCHES)

        if league_fixtures.empty:
            print("No upcoming fixtures found.")
            continue

        for _, row in league_fixtures.iterrows():
            display_home = row["HomeTeam"]
            display_away = row["AwayTeam"]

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

            if local_home is None:
                print(
                    f"{display_home} vs "
                    f"{display_away}"
                )
                print(
                    f"Could not find {display_home} "
                    "in historical data."
                )
                print("-" * 60)
                continue

            if local_away is None:
                print(
                    f"{display_home} vs "
                    f"{display_away}"
                )
                print(
                    f"Could not find {display_away} "
                    "in historical data."
                )
                print("-" * 60)
                continue

            odds_home = row[odds_home_column]
            odds_draw = row[odds_draw_column]
            odds_away = row[odds_away_column]

            if pd.isna(odds_home):
                print(
                    f"{display_home} vs "
                    f"{display_away}"
                )
                print("No odds available.")
                print("-" * 60)
                continue

            if pd.isna(odds_draw):
                print(
                    f"{display_home} vs "
                    f"{display_away}"
                )
                print("No odds available.")
                print("-" * 60)
                continue

            if pd.isna(odds_away):
                print(
                    f"{display_home} vs "
                    f"{display_away}"
                )
                print("No odds available.")
                print("-" * 60)
                continue

            fixture = {
                "date": row["Date"],
                "home_team": local_home,
                "away_team": local_away,
                "display_home": display_home,
                "display_away": display_away,
            }

            try:
                predict_match(
                    model=model,
                    matches=matches,
                    fixture=fixture,
                    league=league,
                    odds_home=float(odds_home),
                    odds_draw=float(odds_draw),
                    odds_away=float(odds_away),
                )

                total_predictions += 1

            except ValueError as error:
                print(
                    f"Could not predict "
                    f"{display_home} vs "
                    f"{display_away}: {error}"
                )

    print()
    print(
        f"Completed {total_predictions} "
        "predictions."
    )


if __name__ == "__main__":
    main()
