from collections import defaultdict, deque
from datetime import date, timedelta
from pathlib import Path
import datetime as dt

import joblib
import pandas as pd
import requests

from sportsbot.mlb.odds import (
    fetch_mlb_odds,
    normalize_team,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "mlb"
    / "logistic_regression.joblib"
)

FEATURES_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mlb"
    / "features_with_pitchers.csv"
)

GAMES_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "mlb"
    / "games_with_pitchers.csv"
)

PAPER_FILE = (
    PROJECT_ROOT
    / "reports"
    / "mlb_paper_trades.csv"
)

API_URL = (
    "https://statsapi.mlb.com/api/v1/schedule"
)

PITCHER_WINDOW = 5
EDGE_THRESHOLD = 0.03

DEFAULT_ERA = 4.50
DEFAULT_WHIP = 1.30
DEFAULT_K9 = 8.0
DEFAULT_BB9 = 3.0


FEATURE_COLUMNS = [
    "home_win_rate",
    "away_win_rate",
    "home_runs_for_avg",
    "away_runs_for_avg",
    "home_runs_against_avg",
    "away_runs_against_avg",
    "home_rest_days",
    "away_rest_days",
    "home_games_seen",
    "away_games_seen",
    "home_elo",
    "away_elo",
    "elo_difference",
    "expected_home_elo_win",
    "home_advantage",
    "home_starter_era",
    "away_starter_era",
    "home_starter_whip",
    "away_starter_whip",
    "home_starter_k9",
    "away_starter_k9",
    "home_starter_bb9",
    "away_starter_bb9",
    "home_starter_games_seen",
    "away_starter_games_seen",
]


def clean_id(value):
    if pd.isna(value):
        return None

    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value)


def number(value, default=0.0):
    if pd.isna(value):
        return default

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def default_pitcher_summary():
    return {
        "era": DEFAULT_ERA,
        "whip": DEFAULT_WHIP,
        "k9": DEFAULT_K9,
        "bb9": DEFAULT_BB9,
        "starts_seen": 0,
    }


def summarize_pitcher(history, pitcher_id):
    if pitcher_id is None:
        return default_pitcher_summary()

    records = list(
        history.get(pitcher_id, [])
    )

    if not records:
        return default_pitcher_summary()

    innings = sum(
        row["innings"]
        for row in records
    )

    earned_runs = sum(
        row["earned_runs"]
        for row in records
    )

    hits = sum(
        row["hits"]
        for row in records
    )

    walks = sum(
        row["walks"]
        for row in records
    )

    strikeouts = sum(
        row["strikeouts"]
        for row in records
    )

    if innings <= 0:
        return default_pitcher_summary()

    return {
        "era": earned_runs * 9 / innings,
        "whip": (hits + walks) / innings,
        "k9": strikeouts * 9 / innings,
        "bb9": walks * 9 / innings,
        "starts_seen": len(records),
    }


def add_pitcher_record(
    history,
    pitcher_id,
    record,
):
    if pitcher_id is None:
        return

    if record["innings"] <= 0:
        return

    history[pitcher_id].append(record)

    while len(history[pitcher_id]) > PITCHER_WINDOW:
        history[pitcher_id].popleft()


def build_pitcher_history(games):
    history = defaultdict(deque)

    games = games.sort_values(
        "game_datetime"
    )

    for _, game in games.iterrows():
        home_id = clean_id(
            game.get("home_starter_id")
        )

        away_id = clean_id(
            game.get("away_starter_id")
        )

        home_record = {
            "innings": number(
                game.get("home_starter_ip")
            ),
            "earned_runs": number(
                game.get("home_starter_er")
            ),
            "hits": number(
                game.get("home_starter_hits")
            ),
            "walks": number(
                game.get("home_starter_walks")
            ),
            "strikeouts": number(
                game.get(
                    "home_starter_strikeouts"
                )
            ),
        }

        away_record = {
            "innings": number(
                game.get("away_starter_ip")
            ),
            "earned_runs": number(
                game.get("away_starter_er")
            ),
            "hits": number(
                game.get("away_starter_hits")
            ),
            "walks": number(
                game.get("away_starter_walks")
            ),
            "strikeouts": number(
                game.get(
                    "away_starter_strikeouts"
                )
            ),
        }

        add_pitcher_record(
            history,
            home_id,
            home_record,
        )

        add_pitcher_record(
            history,
            away_id,
            away_record,
        )

    return history


def build_team_state(features):
    features = features.sort_values(
        "game_datetime"
    )

    state = {}
    last_game = {}

    for _, row in features.iterrows():
        game_time = pd.to_datetime(
            row["game_datetime"],
            utc=True,
        )

        home_team = row["home_team"]
        away_team = row["away_team"]

        state[home_team] = {
            "win_rate": number(
                row["home_win_rate"],
                0.5,
            ),
            "runs_for_avg": number(
                row["home_runs_for_avg"],
                4.5,
            ),
            "runs_against_avg": number(
                row["home_runs_against_avg"],
                4.5,
            ),
            "elo": number(
                row["home_elo"],
                1500.0,
            ),
            "games_seen": number(
                row["home_games_seen"],
                0,
            ) + 1,
        }

        state[away_team] = {
            "win_rate": number(
                row["away_win_rate"],
                0.5,
            ),
            "runs_for_avg": number(
                row["away_runs_for_avg"],
                4.5,
            ),
            "runs_against_avg": number(
                row["away_runs_against_avg"],
                4.5,
            ),
            "elo": number(
                row["away_elo"],
                1500.0,
            ),
            "games_seen": number(
                row["away_games_seen"],
                0,
            ) + 1,
        }

        last_game[home_team] = game_time
        last_game[away_team] = game_time

    return state, last_game


def fetch_upcoming_games():
    start_date = date.today()
    end_date = start_date + timedelta(days=7)

    params = {
        "sportId": 1,
        "startDate": start_date.isoformat(),
        "endDate": end_date.isoformat(),
        "gameTypes": "R",
        "hydrate": "probablePitcher",
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=60,
    )

    response.raise_for_status()

    payload = response.json()
    games = []

    for day in payload.get("dates", []):
        for game in day.get("games", []):
            game_state = game.get(
                "status",
                {},
            ).get(
                "abstractGameState"
            )

            if game_state == "Final":
                continue

            teams = game.get(
                "teams",
                {},
            )

            home = teams.get(
                "home",
                {},
            )

            away = teams.get(
                "away",
                {},
            )

            home_team = home.get(
                "team",
                {},
            )

            away_team = away.get(
                "team",
                {},
            )

            home_pitcher = home.get(
                "probablePitcher",
                {},
            )

            away_pitcher = away.get(
                "probablePitcher",
                {},
            )

            games.append(
                {
                    "game_pk": game.get(
                        "gamePk"
                    ),
                    "game_datetime": game.get(
                        "gameDate"
                    ),
                    "home_team": home_team.get(
                        "name"
                    ),
                    "away_team": away_team.get(
                        "name"
                    ),
                    "home_pitcher_id": home_pitcher.get(
                        "id"
                    ),
                    "home_pitcher_name": home_pitcher.get(
                        "fullName"
                    ),
                    "away_pitcher_id": away_pitcher.get(
                        "id"
                    ),
                    "away_pitcher_name": away_pitcher.get(
                        "fullName"
                    ),
                }
            )

    return games


def find_event_odds(
    home_team,
    away_team,
    odds_events,
):
    target_home = normalize_team(
        home_team
    )

    target_away = normalize_team(
        away_team
    )

    for event in odds_events:
        event_home = normalize_team(
            event["home_team"]
        )

        event_away = normalize_team(
            event["away_team"]
        )

        if (
            event_home == target_home
            and event_away == target_away
        ):
            return event

    return None


def main():
    print("Loading MLB model and data...")

    model = joblib.load(MODEL_FILE)

    features = pd.read_csv(
        FEATURES_FILE
    )

    games = pd.read_csv(
        GAMES_FILE
    )

    team_state, last_game = build_team_state(
        features
    )

    pitcher_history = build_pitcher_history(
        games
    )

    print("Downloading upcoming MLB games...")
    upcoming = fetch_upcoming_games()

    print("Downloading MLB odds...")
    odds_events = fetch_mlb_odds()

    if not upcoming:
        print("No upcoming MLB games found.")
        return

    paper_rows = []

    for game in upcoming:
        home_team = game["home_team"]
        away_team = game["away_team"]

        home_state = team_state.get(
            home_team,
            {
                "win_rate": 0.5,
                "runs_for_avg": 4.5,
                "runs_against_avg": 4.5,
                "elo": 1500.0,
                "games_seen": 0,
            },
        )

        away_state = team_state.get(
            away_team,
            {
                "win_rate": 0.5,
                "runs_for_avg": 4.5,
                "runs_against_avg": 4.5,
                "elo": 1500.0,
                "games_seen": 0,
            },
        )

        game_time = pd.to_datetime(
            game["game_datetime"],
            utc=True,
        )

        home_rest = 7.0
        away_rest = 7.0

        if home_team in last_game:
            home_rest = (
                game_time
                - last_game[home_team]
            ).total_seconds() / 86400

        if away_team in last_game:
            away_rest = (
                game_time
                - last_game[away_team]
            ).total_seconds() / 86400

        home_rest = max(
            0.0,
            min(home_rest, 30.0),
        )

        away_rest = max(
            0.0,
            min(away_rest, 30.0),
        )

        home_pitcher_id = clean_id(
            game["home_pitcher_id"]
        )

        away_pitcher_id = clean_id(
            game["away_pitcher_id"]
        )

        home_pitcher = summarize_pitcher(
            pitcher_history,
            home_pitcher_id,
        )

        away_pitcher = summarize_pitcher(
            pitcher_history,
            away_pitcher_id,
        )

        home_elo = home_state["elo"]
        away_elo = away_state["elo"]

        elo_difference = (
            home_elo
            + 35.0
            - away_elo
        )

        expected_home_elo_win = 1 / (
            1
            + 10 ** (
                -elo_difference / 400
            )
        )

        feature_row = {
            "home_win_rate": home_state[
                "win_rate"
            ],
            "away_win_rate": away_state[
                "win_rate"
            ],
            "home_runs_for_avg": home_state[
                "runs_for_avg"
            ],
            "away_runs_for_avg": away_state[
                "runs_for_avg"
            ],
            "home_runs_against_avg": home_state[
                "runs_against_avg"
            ],
            "away_runs_against_avg": away_state[
                "runs_against_avg"
            ],
            "home_rest_days": home_rest,
            "away_rest_days": away_rest,
            "home_games_seen": home_state[
                "games_seen"
            ],
            "away_games_seen": away_state[
                "games_seen"
            ],
            "home_elo": home_elo,
            "away_elo": away_elo,
            "elo_difference": elo_difference,
            "expected_home_elo_win": (
                expected_home_elo_win
            ),
            "home_advantage": 1,
            "home_starter_era": home_pitcher[
                "era"
            ],
            "away_starter_era": away_pitcher[
                "era"
            ],
            "home_starter_whip": home_pitcher[
                "whip"
            ],
            "away_starter_whip": away_pitcher[
                "whip"
            ],
            "home_starter_k9": home_pitcher[
                "k9"
            ],
            "away_starter_k9": away_pitcher[
                "k9"
            ],
            "home_starter_bb9": home_pitcher[
                "bb9"
            ],
            "away_starter_bb9": away_pitcher[
                "bb9"
            ],
            "home_starter_games_seen": (
                home_pitcher["starts_seen"]
            ),
            "away_starter_games_seen": (
                away_pitcher["starts_seen"]
            ),
        }

        X = pd.DataFrame(
            [
                [
                    feature_row[column]
                    for column in FEATURE_COLUMNS
                ]
            ],
            columns=FEATURE_COLUMNS,
        )

        probability = model.predict_proba(
            X
        )[0][1]

        prediction = (
            f"{home_team} home win"
            if probability >= 0.5
            else f"{away_team} away win"
        )

        pitchers_known = (
            home_pitcher_id is not None
            and away_pitcher_id is not None
        )

        odds = find_event_odds(
            home_team,
            away_team,
            odds_events,
        )

        market_home_probability = None
        market_away_probability = None
        home_edge = None
        away_edge = None
        bet_side = None
        bet_odds = None
        expected_value = None

        if odds is None:
            status = "NO ODDS AVAILABLE"

        else:
            home_odds = float(
                odds["home_odds"]
            )

            away_odds = float(
                odds["away_odds"]
            )

            raw_home_probability = (
                1 / home_odds
            )

            raw_away_probability = (
                1 / away_odds
            )

            total_probability = (
                raw_home_probability
                + raw_away_probability
            )

            market_home_probability = (
                raw_home_probability
                / total_probability
            )

            market_away_probability = (
                raw_away_probability
                / total_probability
            )

            home_edge = (
                probability
                - market_home_probability
            )

            away_edge = (
                (1 - probability)
                - market_away_probability
            )

            if home_edge >= away_edge:
                best_edge = home_edge
                bet_side = "HOME"
                bet_odds = home_odds
                bet_probability = probability
            else:
                best_edge = away_edge
                bet_side = "AWAY"
                bet_odds = away_odds
                bet_probability = 1 - probability

            expected_value = (
                bet_probability * bet_odds
                - 1
            )

            if not pitchers_known:
                status = (
                    "NO BET - PITCHER UNKNOWN"
                )
                bet_side = None

            elif best_edge >= EDGE_THRESHOLD:
                status = "PAPER BET"

            else:
                status = "NO BET"

        paper_rows.append(
            {
                "recorded_at": dt.datetime.now(
                    dt.timezone.utc
                ).isoformat(),
                "game_pk": game["game_pk"],
                "start_time": game[
                    "game_datetime"
                ],
                "home_team": home_team,
                "away_team": away_team,
                "model_home_probability": probability,
                "model_away_probability": (
                    1 - probability
                ),
                "market_home_probability": (
                    market_home_probability
                ),
                "market_away_probability": (
                    market_away_probability
                ),
                "home_edge": home_edge,
                "away_edge": away_edge,
                "bet_side": bet_side,
                "bet_odds": bet_odds,
                "expected_value": expected_value,
                "status": status,
            }
        )

        print()
        print("=" * 65)
        print(
            f"{away_team} at {home_team}"
        )
        print(
            f"Start: {game['game_datetime']}"
        )
        print(
            "Probable home pitcher: "
            f"{game['home_pitcher_name'] or 'Unknown'}"
        )
        print(
            "Probable away pitcher: "
            f"{game['away_pitcher_name'] or 'Unknown'}"
        )
        print(
            f"Model home probability: "
            f"{probability:.3f}"
        )
        print(
            f"Model away probability: "
            f"{1 - probability:.3f}"
        )
        print(
            f"Prediction: {prediction}"
        )
        print(
            f"Status: {status}"
        )

        if odds is not None:
            print(
                f"Market home probability: "
                f"{market_home_probability:.3f}"
            )
            print(
                f"Market away probability: "
                f"{market_away_probability:.3f}"
            )
            print(
                f"Home edge: {home_edge:.3f}"
            )
            print(
                f"Away edge: {away_edge:.3f}"
            )
            print(
                f"Expected value: "
                f"{expected_value:.3f}"
            )

            if (
                status == "PAPER BET"
                and bet_side is not None
            ):
                print(
                    f"Paper bet: {bet_side}"
                )

    PAPER_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    new_paper_rows = pd.DataFrame(
        paper_rows
    )

    if PAPER_FILE.exists():
        old_paper_rows = pd.read_csv(
            PAPER_FILE
        )

        all_paper_rows = pd.concat(
            [
                old_paper_rows,
                new_paper_rows,
            ],
            ignore_index=True,
        )

        all_paper_rows = (
            all_paper_rows
            .drop_duplicates(
                subset=["game_pk"],
                keep="last",
            )
        )
    else:
        all_paper_rows = new_paper_rows

    all_paper_rows.to_csv(
        PAPER_FILE,
        index=False,
    )

    print()
    print("=" * 65)
    print(
        f"Saved paper trades to: {PAPER_FILE}"
    )


if __name__ == "__main__":
    main()
