from pathlib import Path
import time

import pandas as pd
import requests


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
    / "raw"
    / "mlb"
    / "games_with_pitchers.csv"
)

BOX_SCORE_URL = (
    "https://statsapi.mlb.com/api/v1/game/{}/boxscore"
)


def get_pitcher_data(
    session,
    game_pk,
):
    url = BOX_SCORE_URL.format(game_pk)

    for attempt in range(3):
        try:
            response = session.get(
                url,
                timeout=60,
            )

            if response.status_code == 404:
                return {}

            response.raise_for_status()
            payload = response.json()

            result = {}

            boxscore_teams = payload.get(
                "teams",
                {},
            )

            for side in ["home", "away"]:
                team_data = boxscore_teams.get(
                    side,
                    {},
                )

                pitcher_ids = team_data.get(
                    "pitchers",
                    [],
                )

                if not pitcher_ids:
                    continue

                starter_id = pitcher_ids[0]

                all_players = team_data.get(
                    "players",
                    {},
                )

                player_key = f"ID{starter_id}"

                starter = all_players.get(
                    player_key,
                    {},
                )

                person = starter.get(
                    "person",
                    {},
                )

                stats = starter.get(
                    "stats",
                    {},
                )

                pitching = stats.get(
                    "pitching",
                    {},
                )

                result[
                    f"{side}_starter_id"
                ] = starter_id

                result[
                    f"{side}_starter_name"
                ] = person.get(
                    "fullName",
                    "",
                )

                result[
                    f"{side}_starter_era"
                ] = pitching.get(
                    "era",
                    None,
                )

                result[
                    f"{side}_starter_ip"
                ] = pitching.get(
                    "inningsPitched",
                    None,
                )

                result[
                    f"{side}_starter_er"
                ] = pitching.get(
                    "earnedRuns",
                    None,
                )

                result[
                    f"{side}_starter_hits"
                ] = pitching.get(
                    "hits",
                    None,
                )

                result[
                    f"{side}_starter_walks"
                ] = pitching.get(
                    "baseOnBalls",
                    None,
                )

                result[
                    f"{side}_starter_strikeouts"
                ] = pitching.get(
                    "strikeOuts",
                    None,
                )

                result[
                    f"{side}_starter_home_runs"
                ] = pitching.get(
                    "homeRuns",
                    None,
                )

            return result

        except requests.RequestException as error:
            print(
                f"Error for game {game_pk}, "
                f"attempt {attempt + 1}: {error}"
            )

            time.sleep(2)

    return {}
     


def main():
    games = pd.read_csv(INPUT_FILE)

    if OUTPUT_FILE.exists():
        saved = pd.read_csv(OUTPUT_FILE)

        completed_games = set(
            saved["game_pk"].astype(str)
        )

        output_rows = saved.to_dict(
            orient="records"
        )

        print(
            f"Resuming with "
            f"{len(completed_games)} completed games"
        )
    else:
        completed_games = set()
        output_rows = []

    session = requests.Session()

    total_games = len(games)

    for index, game in games.iterrows():
        game_pk = str(int(game["game_pk"]))

        if game_pk in completed_games:
            continue

        print(
            f"Downloading pitcher data "
            f"{index + 1}/{total_games}: "
            f"{game_pk}"
        )

        pitcher_data = get_pitcher_data(
            session,
            game_pk,
        )

        row = game.to_dict()
        row.update(pitcher_data)
        output_rows.append(row)

        completed_games.add(game_pk)

        if len(output_rows) % 100 == 0:
            pd.DataFrame(output_rows).to_csv(
                OUTPUT_FILE,
                index=False,
            )

            print(
                f"Saved progress: "
                f"{len(output_rows)} games"
            )

        time.sleep(0.05)

    pd.DataFrame(output_rows).to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print()
    print(
        f"Saved pitcher data to:"
    )
    print(OUTPUT_FILE)
    print(
        f"Total games saved: {len(output_rows)}"
    )


if __name__ == "__main__":
    main()
