# SportsBot

Python sports prediction and paper-trading system for European football and Major League Baseball (MLB).

SportsBot downloads historical match data, builds time-aware features, compares machine-learning models, evaluates predictions with chronological testing, and records paper bets when the model identifies a potential edge over market-implied probabilities.

> **Disclaimer:** This project is for research and educational purposes only. It records paper bets and does not place real-money bets. Past model results do not guarantee future performance and should not be treated as financial advice.

## Features

- Historical football data for the EPL, LaLiga, Bundesliga, Serie A, and Ligue 1
- Football feature engineering using:
  - Elo ratings and Elo differences
  - Recent form over the last five matches
  - Goals, shots, shots on target, corners, and clean-sheet rates
  - Home and away win rates
  - Rest days
  - Bookmaker-implied probabilities and market margin
- Model comparison using:
  - Logistic regression
  - Random forest
  - Histogram-based gradient boosting
- Chronological holdout testing, walk-forward evaluation, and threshold testing
- MLB features based on recent team performance, Elo ratings, rest days, and starting-pitcher statistics such as ERA, WHIP, K/9, and BB/9
- Live prediction workflows using fixture, schedule, and odds APIs
- Paper-trade recording and settlement reports for football and MLB

## Tech stack

- Python
- pandas
- NumPy
- scikit-learn
- joblib
- requests
- PyYAML
- MLB Stats API
- football-data.co.uk historical data and fixtures
- football-data.org API for the football API workflow
- The Odds API for odds data

## Repository structure

```text
src/sportsbot/
├── data/              Downloading, cleaning, and validating data
├── features/          Elo ratings and historical feature engineering
├── models/            Model definitions and prediction utilities
├── evaluation/        Model comparison, backtesting, and walk-forward tests
├── mlb/               MLB features, predictions, odds, and settlement
└── paper_trading/     Football paper-trade prediction workflows

data/                  Raw and processed datasets
models/                Saved MLB model files
reports/               Model, backtest, and paper-trading results
tests/                 Automated tests (Elo ratings)
```

## Installation

```bash
git clone https://github.com/jaineelsanghvi/Sports-bet.git
cd Sports-bet

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export PYTHONPATH=src
```

On Windows PowerShell, use:

```powershell
\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"
```

## Football workflow

Download and prepare the historical football data:

```bash
python -m sportsbot.data.download_data
python -m sportsbot.data.prepare_data
python -m sportsbot.features.elo
python -m sportsbot.features.builder
python -m sportsbot.features.market_features
python -m sportsbot.features.extra_features
```

Compare models and evaluate them chronologically:

```bash
python -m sportsbot.evaluation.compare_models
python -m sportsbot.evaluation.walk_forward
python -m sportsbot.evaluation.final_test
```

Generate paper predictions from the available fixture CSV:

```bash
python -m sportsbot.paper_trading.predict_next_csv
```

The API-based football workflow requires `FOOTBALL_DATA_API_KEY` and `ODDS_API_KEY`:

```bash
export FOOTBALL_DATA_API_KEY="your-football-data-key"
export ODDS_API_KEY="your-odds-api-key"
python -m sportsbot.paper_trading.predict_next
```

## MLB workflow

Build the historical MLB features and compare models:

```bash
python -m sportsbot.mlb.download_results
python -m sportsbot.mlb.build_features
python -m sportsbot.mlb.download_pitchers
python -m sportsbot.mlb.build_pitcher_features
python -m sportsbot.mlb.compare_models
python -m sportsbot.mlb.walk_forward
```

Generate MLB predictions and paper trades. This workflow requires an Odds API key:

```bash
export MLB_ODDS_API_KEY="your-mlb-odds-api-key"
python -m sportsbot.mlb.predict_next
python -m sportsbot.mlb.settle_paper_bets
```

## Example evaluation results

The included reports show that the models can outperform simple accuracy baselines on some historical holdout sets, but the results are not consistently profitable and should not be interpreted as a guarantee of future performance.

### Football model comparison

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Gradient boosting | 54.13% | 42.59% |
| Random forest | 52.65% | 48.45% |
| Logistic regression | 51.62% | 48.89% |
| Majority baseline | 41.56% | 19.57% |

### MLB model comparison

| Model | Accuracy | Test games |
|---|---:|---:|
| Logistic regression | 54.95% | 2,901 |
| Random forest | 54.57% | 2,901 |
| Gradient boosting | 54.05% | 2,901 |
| Home-win-rate baseline | 53.05% | 2,901 |

The reports also include walk-forward tests, market comparisons, threshold tests, paper trades, and MLB settlement results.

## Notes

- The prediction pipelines are time-ordered to reduce the risk of using future match information when creating historical features.
- API keys should be stored in environment variables and never committed to GitHub.
- If you upload this project to GitHub, do not commit `.venv/`, `__pycache__/`, `.DS_Store`, or local IDE files.
- Large datasets and saved model files may be better managed with Git LFS or excluded from the repository depending on your GitHub storage limits.


## Tests

```bash
pip install pytest
PYTHONPATH=src python -m pytest tests/ -q
```

## Configuration

`config.yaml` documents the environment variables the live workflows read
(API keys). Copy the names, set real values in your shell or a local `.env`
file, and never commit real keys.
