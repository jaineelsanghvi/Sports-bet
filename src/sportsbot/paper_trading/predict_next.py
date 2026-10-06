import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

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


FOOTBALL_DATA_URL = (
    "https://api.football-data.org/v4"
)

ODDS_API_URL = (
    "https://api.the-odds-api.com/v4/sports"
)

COMPETITIONS = {
    "EPL": {
        "football_data_code": "PL",
        "odds_api_key": "soccer_epl",
    },
    "LaLiga": {
        "football_data_code": "PD",
        "odds_api_key": "soccer_spain_la_liga",
    },
    "Bundesliga": {
        "football_data_code": "BL1",
        "odds_api_key": "soccer_germany_bundesliga",
    },
    "SerieA": {
        "football_data_code": "SA",
        "odds_api_key": "soccer_italy_serie_a",
    },
    "Ligue1": {
        "football_data_code": "FL1",
        "odds_api_key": "soccer_france_ligue_one",
    },
}

NUMBER_OF_MATCHES = 5
MINIMUM_PROBABILITY = 0.50
MINIMUM_EDGE = 0.04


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


def get_required_keys():
    football_key = os.getenv(
        "FOOTBALL_DATA_API_KEY"
    )

    odds_key = os.getenv("ODDS_API_KEY")

    if not football_key:
        raise RuntimeError(
            "FOOTBALL_DATA_API_KEY is missing."
        )

    if not odds_key:
        raise RuntimeError(
            "ODDS_API_KEY is missing."
        )

    return football_key, odds_key


def fetch_fixtures(
    competition_code,
    football_key,
):
    response = requests.get(
        f"{FOOTBALL_DATA_URL}/competitions/"
        f"{competition_code}/matches",
        headers={
            "X-Auth-Token": football_key,
        },
        params={
            "status": "SCHEDULED",
            "limit": 30,
        },
        timeout=30,
    )

    response.raise_for_status()

    matches = response.json().get(
        "matches",
        [],
    )

    now = datetime.now(timezone.utc)

    upcoming = []

    for match in matches:
        utc_date = pd.to_datetime(
            match["utcDate"],
            utc=True,
        ).to_pydatetime()

        if utc_date <= now:
            continue

        upcoming.append(
            {
                "id": match["id"],
                "date": utc_date,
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


def fetch_odds(
    odds_sport_key,
    odds_key,
):
    response = requests.get(
        f"{ODDS_API_URL}/{odds_sport_key}/odds",
        params={
            "apiKey": odds_key,
            "regions": "us",
            "markets": "h2h",
            "oddsFormat": "decimal",
        },
        timeout=30,
    )

    response.raise_for_status()

    return response.json()


def get_event_odds(event):
    prices = {
        "home": [],
        "draw": [],
        "away": [],
    }

    event_home = normalize_team_name(
        event["home_team"]
    )

    event_away = normalize_team_name(
        event["away_team"]
    )

    for bookmaker in event.get(
        "bookmakers",
        [],
    ):
        for market in bookmaker.get(
            "markets",
            [],
        ):
            if market.get("key") != "h2h":
                continue

            for outcome in market.get(
                "outcomes",
                [],
            ):
                name = outcome["name"]
                normalized_name = normalize_team_name(
                    name
                )

                if name.lower() == "draw":
                    prices["draw"].append(
                        float(outcome["price"])
                    )
                elif normalized_name == event_home:
                    prices["home"].append(
                        float(outcome["price"])
                    )
                elif normalized_name == event_away:
                    prices["away"].append(
                        float(outcome["price"])
                    )

    if not all(prices.values()):
        return None

    return {
        "home": float(np.mean(prices["home"])),
        "draw": float(np.mean(prices["draw"])),
        "away": float(np.mean(prices["away"])),
    }


def find_matching_event(
    fixture,
    odds_events,
):
    fixture_home = normalize_team_name(
        fixture["home_team"]
    )

    fixture_away = normalize_team_name(
        fixture["away_team"]
    )

    for event in odds_events:
        event_home = normalize_team_name(
            event.get("home_team", "")
        )

        event_away = normalize_team_name(
            event.get("away_team", "")
        )

        if (
            fixture_home == event_home
            and fixture_away == event_away
        ):
            return event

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


def predict_fixture(
    model,
    matches,
    fixture,
    odds,
    league,
):
    prediction_features = build_prediction_features(
        league=league,
        home_team=fixture["home_team"],
        away_team=fixture["away_team"],
        odds_home=odds["home"],
        odds_draw=odds["draw"],
        odds_away=odds["away"],
        matches=matches,
    )

    raw_probabilities = model.predict_proba(
        prediction_features
    )

    probabilities = align_probabilities(
        model,
        raw_probabilities,
    )

    implied = np.array(
        [
            1 / odds["away"],
            1 / odds["draw"],
            1 / odds["home"],
        ]
    )

    market_probabilities = (
        implied / implied.sum()
    )

    best_index = int(
        np.argmax(probabilities)
    )

    prediction = OUTCOMES[best_index]
    model_probability = probabilities[best_index]
    market_probability = (
        market_probabilities[best_index]
    )

    edge = (
        model_probability
        - market_probability
    )

    if prediction == "H":
        selected_odds = odds["home"]
    elif prediction == "D":
        selected_odds = odds["draw"]
    else:
        selected_odds = odds["away"]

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
        f"{fixture['home_team']} vs "
        f"{fixture['away_team']}"
    )
    print(
        f"Kickoff: {fixture['date']}"
    )
    print(
        f"Prediction: {outcome_names[prediction]}"
    )
    print(
        f"Probabilities: "
        f"Home={probabilities[2]:.3f}, "
        f"Draw={probabilities[1]:.3f}, "
        f"Away={probabilities[0]:.3f}"
    )
    print(
        f"Odds: Home={odds['home']:.2f}, "
        f"Draw={odds['draw']:.2f}, "
        f"Away={odds['away']:.2f}"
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
            "home_team": fixture["home_team"],
            "away_team": fixture["away_team"],
            "odds_home": odds["home"],
            "odds_draw": odds["draw"],
            "odds_away": odds["away"],
            "prediction": prediction,
            "model_probability": model_probability,
            "market_probability": market_probability,
            "edge": edge,
            "recommendation": recommendation,
            "actual_result": "",
        }
    )


def main():
    football_key, odds_key = get_required_keys()

    matches = pd.read_csv(MATCHES_FILE)
    features = pd.read_csv(FEATURES_FILE)

    matches["date"] = pd.to_datetime(
        matches["date"]
    )

    matches = matches.sort_values("date")

    model = create_model()

    model.fit(
        features[FEATURE_COLUMNS],
        features["target"],
    )

    for league, settings in COMPETITIONS.items():
        print()
        print(f"===== {league} =====")

        try:
            fixtures = fetch_fixtures(
                settings["football_data_code"],
                football_key,
            )

            odds_events = fetch_odds(
                settings["odds_api_key"],
                odds_key,
            )

        except requests.HTTPError as error:
            print(f"API error for {league}: {error}")
            continue

        for fixture in fixtures:
            event = find_matching_event(
                fixture,
                odds_events,
            )

            if event is None:
                print(
                    f"{fixture['home_team']} vs "
                    f"{fixture['away_team']}"
                )
                print("No matching odds found.")
                print("-" * 60)
                continue

            odds = get_event_odds(event)

            if odds is None:
                print(
                    f"{fixture['home_team']} vs "
                    f"{fixture['away_team']}"
                )
                print("No usable 1X2 odds found.")
                print("-" * 60)
                continue

            try:
                predict_fixture(
                    model=model,
                    matches=matches,
                    fixture=fixture,
                    odds=odds,
                    league=league,
                )
            except ValueError as error:
                print(
                    f"Could not predict "
                    f"{fixture['home_team']} vs "
                    f"{fixture['away_team']}: {error}"
                )


if __name__ == "__main__":
    main()
