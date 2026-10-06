from pathlib import Path

import pandas as pd


DATA_FILE = Path("data/processed/features.csv")


def main():
    df = pd.read_csv(DATA_FILE)
    df = df.sort_values("date").reset_index(drop=True)

    split_index = int(len(df) * 0.80)
    test_data = df.iloc[split_index:].copy()

    test_data = test_data.dropna(
        subset=[
            "odds_home",
            "odds_draw",
            "odds_away",
        ]
    ).reset_index(drop=True)

    total_profit = 0.0
    wins = 0

    for _, row in test_data.iterrows():
        odds = {
            "H": row["odds_home"],
            "D": row["odds_draw"],
            "A": row["odds_away"],
        }

        # The bookmaker favorite has the lowest odds.
        predicted_outcome = min(
            odds,
            key=odds.get,
        )

        if row["target"] == predicted_outcome:
            total_profit += odds[predicted_outcome] - 1
            wins += 1
        else:
            total_profit -= 1

    bets = len(test_data)
    roi = total_profit / bets
    win_rate = wins / bets

    print("Bookmaker favorite baseline")
    print(f"Bets: {bets}")
    print(f"Wins: {wins}")
    print(f"Win rate: {win_rate:.6f}")
    print(f"Profit units: {total_profit:.2f}")
    print(f"ROI: {roi:.6f}")


if __name__ == "__main__":
    main()
