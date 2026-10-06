from collections import defaultdict, deque
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "mlb"
    / "historical_games.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mlb"
    / "features.csv"
)


WINDOW = 10
DEFAULT_RUNS = 4.5
DEFAULT_REST = 7

INITIAL_ELO = 1500.0
ELO_K = 20.0
HOME_ELO_ADVANTAGE = 35.0


def safe_average(values, default):
    if not values:
        return default

    return sum(values) / len(values)


def calculate_expected_home_win(
    home_elo,
    away_elo,
):
    adjusted_home_elo = (
        home_elo + HOME_ELO_ADVANTAGE
    )

    return 1 / (
        1
        + 10 ** (
            (away_elo - adjusted_home_elo)
            / 400
        )
    )


def team_features(history, team, current_time):
    records = history[team]
    recent = list(records)[-WINDOW:]

    wins = [
        record["win"]
        for record in recent
    ]

    runs_for = [
        record["runs_for"]
        for record in recent
    ]

    runs_against = [
        record["runs_against"]
        for record in recent
    ]

    if records:
        last_game_time = records[-1]["game_time"]

        rest_days = (
            current_time - last_game_time
        ).total_seconds() / 86400

        rest_days = max(
            0,
            min(rest_days, 30),
        )
    else:
        rest_days = DEFAULT_REST

    return {
        "win_rate": safe_average(
            wins,
            0.5,
        ),
        "runs_for_avg": safe_average(
            runs_for,
            DEFAULT_RUNS,
        ),
        "runs_against_avg": safe_average(
            runs_against,
            DEFAULT_RUNS,
        ),
        "rest_days": rest_days,
        "games_seen": len(records),
    }


def main():
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    games = pd.read_csv(INPUT_FILE)

    games["game_datetime"] = pd.to_datetime(
        games["game_datetime"],
        utc=True,
    )

    games = games.sort_values(
        "game_datetime"
    ).reset_index(drop=True)

    history = defaultdict(deque)
    elo_ratings = defaultdict(
        lambda: INITIAL_ELO
    )

    feature_rows = []

    for _, game in games.iterrows():
        home_team = game["home_team"]
        away_team = game["away_team"]
        game_time = game["game_datetime"]

        home = team_features(
            history,
            home_team,
            game_time,
        )

        away = team_features(
            history,
            away_team,
            game_time,
        )

        home_elo = elo_ratings[home_team]
        away_elo = elo_ratings[away_team]

        expected_home_win = (
            calculate_expected_home_win(
                home_elo,
                away_elo,
            )
        )

        feature_rows.append(
            {
                "season": game["season"],
                "game_pk": game["game_pk"],
                "game_datetime": game[
                    "game_datetime"
                ],
                "home_team": home_team,
                "away_team": away_team,

                "home_win_rate": home[
                    "win_rate"
                ],
                "away_win_rate": away[
                    "win_rate"
                ],

                "home_runs_for_avg": home[
                    "runs_for_avg"
                ],
                "away_runs_for_avg": away[
                    "runs_for_avg"
                ],

                "home_runs_against_avg": home[
                    "runs_against_avg"
                ],
                "away_runs_against_avg": away[
                    "runs_against_avg"
                ],

                "home_rest_days": home[
                    "rest_days"
                ],
                "away_rest_days": away[
                    "rest_days"
                ],

                "home_games_seen": home[
                    "games_seen"
                ],
                "away_games_seen": away[
                    "games_seen"
                ],

                "home_elo": home_elo,
                "away_elo": away_elo,
                "elo_difference": (
                    home_elo
                    + HOME_ELO_ADVANTAGE
                    - away_elo
                ),
                "expected_home_elo_win": (
                    expected_home_win
                ),

                "home_advantage": 1,
                "home_win": int(
                    game["home_win"]
                ),
            }
        )

        home_won = int(
            game["home_score"]
            > game["away_score"]
        )

        away_won = 1 - home_won

        elo_change = ELO_K * (
            home_won - expected_home_win
        )

        elo_ratings[home_team] += elo_change
        elo_ratings[away_team] -= elo_change

        history[home_team].append(
            {
                "game_time": game_time,
                "win": home_won,
                "runs_for": game[
                    "home_score"
                ],
                "runs_against": game[
                    "away_score"
                ],
            }
        )

        history[away_team].append(
            {
                "game_time": game_time,
                "win": away_won,
                "runs_for": game[
                    "away_score"
                ],
                "runs_against": game[
                    "home_score"
                ],
            }
        )

        while len(history[home_team]) > WINDOW:
            history[home_team].popleft()

        while len(history[away_team]) > WINDOW:
            history[away_team].popleft()

    features = pd.DataFrame(feature_rows)

    features.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"Saved {len(features)} MLB feature rows to:"
    )
    print(OUTPUT_FILE)
    print()
    print(features.head())
    print()
    print("Feature columns:")
    print(features.columns.tolist())


if __name__ == "__main__":
    main()
