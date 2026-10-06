from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

PAPER_FILE = (
    PROJECT_ROOT
    / "reports"
    / "mlb_paper_trades.csv"
)

RESULTS_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "mlb"
    / "historical_games.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "mlb_paper_settled.csv"
)


def main():
    if not PAPER_FILE.exists():
        print(
            "No paper-trade file found yet."
        )
        print(
            "Run predict_next first."
        )
        return

    paper = pd.read_csv(PAPER_FILE)
    results = pd.read_csv(RESULTS_FILE)

    paper["game_pk"] = paper[
        "game_pk"
    ].astype(str)

    results["game_pk"] = results[
        "game_pk"
    ].astype(str)

    results = results[
        [
            "game_pk",
            "home_score",
            "away_score",
            "home_win",
        ]
    ]

    settled = paper.merge(
        results,
        on="game_pk",
        how="left",
    )

    settled["result"] = "PENDING"
    settled["profit_units"] = 0.0

    paper_bet = (
        settled["status"] == "PAPER BET"
    )

    completed = (
        settled["home_win"].notna()
    )

    home_bet_won = (
        (settled["bet_side"] == "HOME")
        & (settled["home_win"] == 1)
    )

    away_bet_won = (
        (settled["bet_side"] == "AWAY")
        & (settled["home_win"] == 0)
    )

    bet_won = (
        home_bet_won
        | away_bet_won
    )

    settled.loc[
        paper_bet & completed & bet_won,
        "result",
    ] = "WIN"

    settled.loc[
        paper_bet & completed & ~bet_won,
        "result",
    ] = "LOSS"

    settled.loc[
        paper_bet & completed & bet_won,
        "profit_units",
    ] = (
        settled.loc[
            paper_bet & completed & bet_won,
            "bet_odds",
        ].astype(float)
        - 1.0
    )

    settled.loc[
        paper_bet & completed & ~bet_won,
        "profit_units",
    ] = -1.0

    settled.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    completed_bets = settled[
        settled["result"].isin(
            ["WIN", "LOSS"]
        )
    ]

    bets = len(completed_bets)
    wins = (
        completed_bets["result"] == "WIN"
    ).sum()
    profit = completed_bets[
        "profit_units"
    ].sum()

    roi = (
        profit / bets
        if bets > 0
        else 0.0
    )

    print()
    print("MLB paper-bet results:")
    print(f"Settled bets: {bets}")
    print(f"Wins: {wins}")
    print(
        f"Win rate: "
        f"{wins / bets:.3f}"
        if bets > 0
        else "Win rate: N/A"
    )
    print(
        f"Profit units: {profit:.3f}"
    )
    print(
        f"ROI: {roi:.3%}"
    )
    print()
    print(
        f"Saved report to: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
