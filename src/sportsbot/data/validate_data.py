from pathlib import Path

import pandas as pd


DATA_FILE = Path("data/processed/matches.csv")


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "data/processed/matches.csv was not found. "
            "Run prepare_data.py first."
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = [
        "date",
        "league",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
        "result",
    ]

    print("Checking required columns...")

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        print(f"Missing columns: {missing_columns}")
    else:
        print("All required columns are present.")

    print("\nDataset size:")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    print("\nDate range:")
    print(df["date"].min(), "to", df["date"].max())

    print("\nLeagues:")
    print(df["league"].value_counts())

    print("\nResults:")
    print(df["result"].value_counts())

    print("\nMissing values:")
    missing = df.isna().sum()
    print(missing[missing > 0])

    print("\nDuplicate matches:")
    duplicates = df.duplicated(
        subset=["date", "home_team", "away_team"]
    ).sum()
    print(duplicates)

    print("\nInvalid results:")
    invalid_results = df[
        ~df["result"].isin(["H", "D", "A"])
    ]
    print(len(invalid_results))

    print("\nSample rows:")
    print(df.head())

    print("\nValidation complete.")


if __name__ == "__main__":
    main()
