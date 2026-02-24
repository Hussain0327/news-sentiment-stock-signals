# News Sentiment Stock Signals

Using news sentiment to predict short-term stock movements. That's the core idea.

I'm building the full pipeline — pulling data from three different APIs, engineering features, training ML models (both traditional and deep learning), backtesting everything with realistic costs, and ultimately running it on Alpaca's paper trading platform.

## What this actually does

1. **Pulls price data from Alpaca** — daily OHLCV for the entire S&P 500. Alpaca's generous rate limits make this easy. Three API calls covers all 500 tickers.

2. **Pulls news sentiment from two sources:**
   - Alpha Vantage's NEWS_SENTIMENT endpoint (25 requests/day on the free tier, so I have to be smart about budgeting calls)
   - Finnhub's company news feed, which I score myself using VADER

3. **Engineers 23 features** from the raw data — technical indicators (RSI, MACD, Bollinger Bands, etc.), rolling sentiment stats, and cross-sectional ranks.

4. **Trains four different models** to predict next-day direction:
   - Logistic Regression and Gradient-Boosted Trees (sklearn)
   - LSTM and a lightweight Transformer (PyTorch)
   - All validated with walk-forward expanding windows — no peeking at future data

5. **Backtests** with transaction costs, slippage, and position limits. No point in a model that only works without friction.

6. **Paper trades** on Alpaca with real risk controls — position limits, sector concentration caps, and a kill switch that liquidates everything if the day's P&L drops below -3%.

## The stack

- **Orchestration**: Airflow (CeleryExecutor) running in Docker
- **Database**: PostgreSQL 16 with a staging schema for raw data and clean tables for everything else
- **ML**: scikit-learn for baselines, PyTorch for sequence models
- **Trading**: Alpaca paper trading API

## Getting started

```bash
# Clone and set up
cp .env.example .env
# Fill in your API keys (Alpaca, Alpha Vantage, Finnhub)

# Start everything
docker compose up -d

# Create database tables
make migrate

# Load historical data
make backfill

# Airflow UI at http://localhost:8080 (admin/admin)
```

## Project structure

```
src/nss/
├── config.py              # Settings from env vars + YAML
├── db.py                  # Database connections
├── models/                # SQLAlchemy ORM (staging, core, features, ML, trading)
├── ingestion/             # Data pulling (Alpaca, Alpha Vantage, Finnhub)
├── features/              # Feature engineering (technical, sentiment, alignment)
├── ml/                    # Model training (sklearn baselines, PyTorch LSTM/Transformer)
├── evaluation/            # Backtesting and model comparison
├── trading/               # Signal generation, order execution, risk monitoring
└── utils/                 # Date handling, retry logic, logging

dags/                      # Airflow DAGs for scheduling everything
config/                    # YAML configs and fallback data
```

## API rate limits I'm working with

| Source | Limit | Strategy |
|--------|-------|----------|
| Alpaca | 200 req/min | Batch 200 tickers per call, 3 calls for full S&P 500 |
| Alpha Vantage | 25 req/day | 12 topic-based + 8 ticker-specific, rotate through universe weekly |
| Finnhub | 60 req/min | 500 tickers in ~10 minutes, token-bucket rate limiter |

## Status

Work in progress. See [PROGRESS.md](PROGRESS.md) for what's done and what's left.
