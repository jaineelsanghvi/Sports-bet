import os
import re

import requests


ODDS_URL = (
    "https://api.theoddsapi.com/odds/"
)

EXCLUDED_BOOKS = {
    "kalshi",
    "polymarket",
}

def normalize_team(name):
    text = str(name).lower()
    text = re.sub(
        r"[^a-z0-9]",
        "",
        text,
    )
    return text


def fetch_mlb_odds():
    api_key = os.getenv(
        "MLB_ODDS_API_KEY"
    )

    if not api_key:
        raise RuntimeError(
            "MLB_ODDS_API_KEY is not loaded."
        )

    params = {
        "sport_key": "baseball_mlb",
        "markets": "h2h",
        "regions": "us",
        "oddsFormat": "decimal",
    }

    response = requests.get(
        ODDS_URL,
        params=params,
        headers={
            "x-api-key": api_key,
        },
        timeout=60,
    )

    response.raise_for_status()

    payload = response.json()

    if isinstance(payload, dict):
        events = payload.get(
            "data",
            [],
        )
    else:
        events = payload

    parsed_events = []

    for event in events:
        home_team = event.get(
            "home_team"
        )

        away_team = event.get(
            "away_team"
        )

        if not home_team or not away_team:
            continue

        best_home_odds = None
        best_away_odds = None
        best_home_book = None
        best_away_book = None

        for book in event.get(
            "books",
            [],
        ):
            if book.get("market") != "h2h":
                continue

            book_name = book.get(
                "book",
                "unknown",
            )

            if book_name in EXCLUDED_BOOKS:
                continue

            for outcome in book.get(
                "outcomes",
                [],
            ):
                outcome_name = outcome.get(
                    "name"
                )

                price = outcome.get(
                    "price"
                )

                if price is None:
                    continue

                price = float(price)

                if normalize_team(
                    outcome_name
                ) == normalize_team(
                    home_team
                ):
                    if (
                        best_home_odds is None
                        or price > best_home_odds
                    ):
                        best_home_odds = price
                        best_home_book = book_name

                if normalize_team(
                    outcome_name
                ) == normalize_team(
                    away_team
                ):
                    if (
                        best_away_odds is None
                        or price > best_away_odds
                    ):
                        best_away_odds = price
                        best_away_book = book_name

        if (
            best_home_odds is None
            or best_away_odds is None
        ):
            continue

        parsed_events.append(
            {
                "event_id": event.get(
                    "event_id"
                ),
                "home_team": home_team,
                "away_team": away_team,
                "start_time": event.get(
                    "start_time"
                ),
                "home_odds": best_home_odds,
                "away_odds": best_away_odds,
                "home_book": best_home_book,
                "away_book": best_away_book,
            }
        )

    return parsed_events
