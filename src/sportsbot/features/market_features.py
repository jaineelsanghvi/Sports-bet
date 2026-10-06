from pathlib import Path

import numpy as np
import pandas as pd


INPUT_FILE = Path("data/processed/features.csv")
OUTPUT_FILE = Path(
    "data/processed/features_with_market.csv"
)


def main():
    df = pd.read_csv(INPUT_FILE)

    odds = df[
        [
            "odds_home",
            "odds_draw",
            "odds_away",
        ]
    ]

    valid_odds = odds.notna().all(axis=1)

    implied_home = 1 / df["odds_home"]
    implied_draw = 1 / df["odds_draw"]
    implied_away = 1 / df["odds_away"]

    total_implied = (
        implied_home
        + implied_draw
        + implied_away
    )

    df["market_home_probability"] = (
        implied_home / total_implied
    )

    df["market_draw_probability"] = (
        implied_draw / total_implied
    )

    df["market_away_probability"] = (
        implied_away / total_implied
    )

    df["bookmaker_margin"] = (
        total_implied - 1
    )

    new_columns = [
        "market_home_probability",
        "market_draw_probability",
        "market_away_probability",
        "bookmaker_margin",
    ]

    df.loc[~valid_odds, new_columns] = np.nan

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(f"Saved: {OUTPUT_FILE}")
    print()
    print(
        df[
            [
                "odds_home",
                "odds_draw",
                "odds_away",
                "market_home_probability",
                "market_draw_probability",
                "market_away_probability",
                "bookmaker_margin",
            ]
        ].head(10)
    )


if __name__ == "__main__":
    main()
