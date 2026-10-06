from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests


API_URL = "https://statsapi.mlb.com/api/v1/schedule"

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "mlb"
OUTPUT_FILE = RAW_DIR / "historical_games.csv"

SEASONS = {
    2021: ("2021-04-01", "2021-11-02"),
    2022: ("2022-03-01", "2022-11-05"),
    2023: ("2023-03-01", "2023-11-05"),
    2024: ("2024-03-01", "2024-11-05"),
    2025: ("2025-03-01", "2025-11-05"),
    2026: ("2026-03-01", date.today().isoformat()),
}


def date_ranges(start_date, end_date, days=31):
    current = date.fromisoformat(start_date)
    final = date.fromisoformat(end_date)

    while current <= final:
        range_end = min(
            current + timedelta(days=days - 1),
            final,
        )

        yield current.isoformat(), range_end.isoformat()

        current = range_end + timedelta(days=1)


def download_season(season, start_date, end_date):
    season_games = []

    for range_start, range_end in date_ranges(
        start_date,
        end_date,
    ):
        print(
            f"Downloading {season}: "
            f"{range_start} to {range_end}"
        )

        params = {
            "sportId": 1,
            "startDate": range_start,
            "endDate": range_end,
            "gameTypes": "R",
            "fields": (
                "dates,date,games,gamePk,gameType,"
                "gameDate,status,abstractGameState,"
                "teams,away,home,team,id,name,"
                "score,isWinner"
            ),
        }

        response = requests.get(
            API_URL,
            params=params,
            timeout=60,
        )

        response.raise_for_status()
        payload = response.json()

        for day in payload.get("dates", []):
            for game in day.get("games", []):
                status = game.get("status", {})

                if status.get("abstractGameState") != "Final":
                    continue

                teams = game.get("teams", {})
                home = teams.get("home", {})
                away = teams.get("away", {})

                home_team = home.get("team", {})
                away_team = away.get("team", {})

                if not home_team or not away_team:
                    continue

                home_score = home.get("score")
                away_score = away.get("score")

                if home_score is None or away_score is None:
                    continue

                season_games.append(
                    {
                        "season": season,
                        "game_pk": game.get("gamePk"),
                        "game_date": game.get("officialDate"),
                        "game_datetime": game.get("gameDate"),
                        "home_team_id": home_team.get("id"),
                        "home_team": home_team.get("name"),
                        "away_team_id": away_team.get("id"),
                        "away_team": away_team.get("name"),
                        "home_score": home_score,
                        "away_score": away_score,
                        "home_win": int(
                            home_score > away_score
                        ),
                    }
                )

    return season_games


def main():
    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_games = []

    for season, (start_date, end_date) in SEASONS.items():
        season_games = download_season(
            season,
            start_date,
            end_date,
        )

        print(
            f"Finished {season}: "
            f"{len(season_games)} games"
        )

        all_games.extend(season_games)

    games = pd.DataFrame(all_games)

    if games.empty:
        raise RuntimeError(
            "No MLB games were downloaded."
        )

    games = games.drop_duplicates(
        subset=["game_pk"]
    )

    games = games.sort_values(
        "game_datetime"
    ).reset_index(drop=True)

    games.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print()
    print(f"Saved {len(games)} games to:")
    print(OUTPUT_FILE)
    print()
    print(games.head())
    print()
    print(games.groupby("season").size())


if __name__ == "__main__":
    main()
