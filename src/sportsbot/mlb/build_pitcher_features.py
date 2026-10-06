from collections import defaultdict, deque
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

GAMES_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "mlb"
    / "games_with_pitchers.csv"
)

FEATURES_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mlb"
    / "features.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mlb"
    / "features_with_pitchers.csv"
)

PITCHER_WINDOW = 5

DEFAULT_ERA = 4.50
DEFAULT_WHIP = 1.30
DEFAULT_K9 = 8.0
DEFAULT_BB9 = 3.0


def number(value, default=0.0):
    if pd.isna(value):
        return default

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def pitcher_key(value):
    if pd.isna(value):
        return None

    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value)


def summarize_pitcher(history, pitcher_id):
    if pitcher_id is None:
        return {
            "era": DEFAULT_ERA,
            "whip": DEFAULT_WHIP,
            "k9": DEFAULT_K9,
            "bb9": DEFAULT_BB9,
            "starts_seen": 0,
        }

    games = list(history[pitcher_id])

    if not games:
        return {
            "era": DEFAULT_ERA,
            "whip": DEFAULT_WHIP,
            "k9": DEFAULT_K9,
            "bb9": DEFAULT_BB9,
            "starts_seen": 0,
        }

    innings = sum(
        game["innings"]
        for game in games
    )

    if innings <= 0:
        return {
            "era": DEFAULT_ERA,
            "whip": DEFAULT_WHIP,
            "k9": DEFAULT_K9,
            "bb9": DEFAULT_BB9,
            "starts_seen": 0,
        }

    earned_runs = sum(
        game["earned_runs"]
        for game in games
    )

    hits = sum(
        game["hits"]
        for game in games
    )

    walks = sum(
        game["walks"]
        for game in games
    )

    strikeouts = sum(
        game["strikeouts"]
        for game in games
    )

    if innings <= 0:
        innings = 1.0

    return {
        "era": earned_runs * 9 / innings,
        "whip": (hits + walks) / innings,
        "k9": strikeouts * 9 / innings,
        "bb9": walks * 9 / innings,
        "starts_seen": len(games),
    }


def add_pitcher_game(
    history,
    pitcher_id,
    row,
):
    if pitcher_id is None:
        return

    if row["innings"] <= 0:
        return

    history[pitcher_id].append(row)

    while len(history[pitcher_id]) > PITCHER_WINDOW:
        history[pitcher_id].popleft()


def main():
    games = pd.read_csv(GAMES_FILE)
    features = pd.read_csv(FEATURES_FILE)

    games = games.sort_values(
        "game_datetime"
    ).reset_index(drop=True)

    pitcher_history = defaultdict(deque)
    pitcher_rows = []

    for _, game in games.iterrows():
        game_pk = int(game["game_pk"])

        home_pitcher = pitcher_key(
            game.get("home_starter_id")
        )

        away_pitcher = pitcher_key(
            game.get("away_starter_id")
        )

        home_summary = summarize_pitcher(
            pitcher_history,
            home_pitcher,
        )

        away_summary = summarize_pitcher(
            pitcher_history,
            away_pitcher,
        )

        pitcher_rows.append(
            {
                "game_pk": game_pk,

                "home_starter_era": (
                    home_summary["era"]
                ),
                "away_starter_era": (
                    away_summary["era"]
                ),

                "home_starter_whip": (
                    home_summary["whip"]
                ),
                "away_starter_whip": (
                    away_summary["whip"]
                ),

                "home_starter_k9": (
                    home_summary["k9"]
                ),
                "away_starter_k9": (
                    away_summary["k9"]
                ),

                "home_starter_bb9": (
                    home_summary["bb9"]
                ),
                "away_starter_bb9": (
                    away_summary["bb9"]
                ),

                "home_starter_games_seen": (
                    home_summary["starts_seen"]
                ),
                "away_starter_games_seen": (
                    away_summary["starts_seen"]
                ),
            }
        )

        home_innings = number(
            game.get("home_starter_ip")
        )

        away_innings = number(
            game.get("away_starter_ip")
        )

        add_pitcher_game(
            pitcher_history,
            home_pitcher,
            {
                "innings": home_innings,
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
            },
        )

        add_pitcher_game(
            pitcher_history,
            away_pitcher,
            {
                "innings": away_innings,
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
            },
        )

    pitcher_features = pd.DataFrame(
        pitcher_rows
    )

    combined = features.merge(
        pitcher_features,
        on="game_pk",
        how="left",
    )

    combined.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"Saved pitcher features to:"
    )
    print(OUTPUT_FILE)
    print()
    print(
        f"Rows: {len(combined)}"
    )
    print(
        f"Columns: {len(combined.columns)}"
    )
    print()
    print(
        combined[
            [
                "home_starter_era",
                "away_starter_era",
                "home_starter_whip",
                "away_starter_whip",
            ]
        ].head(10)
    )


if __name__ == "__main__":
    main()
