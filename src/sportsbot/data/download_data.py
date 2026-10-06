from pathlib import Path

import pandas as pd
import requests


BASE_URL = "https://www.football-data.co.uk/mmz4281"

LEAGUES = {
    "EPL": "E0",
    "LaLiga": "SP1",
    "Bundesliga": "D1",
    "SerieA": "I1",
    "Ligue1": "F1",
}

SEASONS = {
    "1819": "2018_19",
    "1920": "2019_20",
    "2021": "2020_21",
    "2122": "2021_22",
    "2223": "2022_23",
    "2324": "2023_24",
    "2425": "2024_25",
    "2526": "2025_26",
}


def download_file(league_name: str, league_code: str, season_code: str, season_name: str):
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    url = f"{BASE_URL}/{season_code}/{league_code}.csv"
    output_file = output_dir / f"{league_name}_{season_name}.csv"

    print(f"Downloading {league_name} {season_name}...")

    response = requests.get(url, timeout=30)

    if response.status_code != 200:
        print(f"Could not download {url}")
        return

    output_file.write_bytes(response.content)

    try:
        data = pd.read_csv(output_file)
        print(f"Saved {len(data)} matches to {output_file}")
    except Exception as error:
        print(f"Downloaded file could not be read: {error}")


def main():
    for league_name, league_code in LEAGUES.items():
        for season_code, season_name in SEASONS.items():
            download_file(
                league_name,
                league_code,
                season_code,
                season_name,
            )


if __name__ == "__main__":
    main()

