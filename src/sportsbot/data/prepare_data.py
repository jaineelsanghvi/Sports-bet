from pathlib import Path
import re

import pandas as pd


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
OUTPUT_FILE = PROCESSED_DIR / "matches.csv"


def get_file_info(file_path: Path):
    """
    Extract league and season from filenames such as:
    EPL_2024_25.csv
    """
    match = re.match(r"(.+?)_(\d{4}_\d{2})\.csv", file_path.name)

    if not match:
        return "Unknown", "Unknown"

    league = match.group(1)
    season = match.group(2)

    return league, season


def clean_file(file_path: Path):
    league, season = get_file_info(file_path)

    print(f"Processing {file_path}")

    try:
        df = pd.read_csv(file_path)
    except Exception as error:
        print(f"Could not read {file_path}: {error}")
        return None

    required_columns = [
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        print(f"Skipping file. Missing columns: {missing_columns}")
        return None

    column_mapping = {
        "Date": "date",
        "HomeTeam": "home_team",
        "AwayTeam": "away_team",
        "FTHG": "home_goals",
        "FTAG": "away_goals",
        "FTR": "result",
        "HS": "home_shots",
        "AS": "away_shots",
        "HST": "home_shots_on_target",
        "AST": "away_shots_on_target",
        "HC": "home_corners",
        "AC": "away_corners",
        "HY": "home_yellow_cards",
        "AY": "away_yellow_cards",
        "HR": "home_red_cards",
        "AR": "away_red_cards",
        "B365H": "odds_home_b365",
        "B365D": "odds_draw_b365",
        "B365A": "odds_away_b365",
        "AvgH": "odds_home_average",
        "AvgD": "odds_draw_average",
        "AvgA": "odds_away_average",
    }

    available_columns = {
        old_name: new_name
        for old_name, new_name in column_mapping.items()
        if old_name in df.columns
    }

    df = df[list(available_columns.keys())].rename(
        columns=available_columns
    )

    df["league"] = league
    df["season"] = season

    df["date"] = pd.to_datetime(
        df["date"],
        dayfirst=True,
        errors="coerce",
    )

    numeric_columns = [
        "home_goals",
        "away_goals",
        "home_shots",
        "away_shots",
        "home_shots_on_target",
        "away_shots_on_target",
        "home_corners",
        "away_corners",
        "home_yellow_cards",
        "away_yellow_cards",
        "home_red_cards",
        "away_red_cards",
        "odds_home_b365",
        "odds_draw_b365",
        "odds_away_b365",
        "odds_home_average",
        "odds_draw_average",
        "odds_away_average",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    df = df.dropna(
        subset=[
            "date",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
            "result",
        ]
    )

    df["result"] = df["result"].str.upper()

    df = df[df["result"].isin(["H", "D", "A"])]

    return df


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(RAW_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            "No CSV files found in data/raw"
        )

    cleaned_data = []

    for file_path in files:
        cleaned_file = clean_file(file_path)

        if cleaned_file is not None:
            cleaned_data.append(cleaned_file)

    if not cleaned_data:
        raise RuntimeError("No valid match data was found")

    matches = pd.concat(
        cleaned_data,
        ignore_index=True,
    )

    matches = matches.drop_duplicates(
        subset=[
            "date",
            "home_team",
            "away_team",
        ]
    )

    matches = matches.sort_values(
        by="date"
    ).reset_index(drop=True)

    matches.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print()
    print(f"Saved cleaned data to: {OUTPUT_FILE}")
    print(f"Total matches: {len(matches)}")
    print(f"Leagues: {matches['league'].nunique()}")
    print(
        f"Date range: "
        f"{matches['date'].min().date()} "
        f"to "
        f"{matches['date'].max().date()}"
    )
    print()
    print("Matches by league:")
    print(matches["league"].value_counts())


if __name__ == "__main__":
    main()
