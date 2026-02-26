# News Sentiment Stock Signals

**An end-to-end ML pipeline that fuses news sentiment with technical indicators to predict short-term stock movements across the S&P 500.**

Ingests from multiple data sources, engineers 21 features, trains and compares four model architectures (Logistic Regression, Gradient Boosting, LSTM, Transformer), backtests with realistic friction, and paper trades on Alpaca with automated risk controls.

---

## Pipeline Architecture

```
                          ┌──────────────┐
                          │  S&P 500     │
                          │  Universe    │
                          └──────┬───────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                   ▼
     ┌────────────────┐ ┌───────────────┐ ┌─────────────────┐
     │ Yahoo Finance  │ │   Finnhub     │ │ Alpha Vantage   │
     │ OHLCV prices   │ │ News + VADER  │ │ News sentiment  │
     └───────┬────────┘ └──────┬────────┘ └────────┬────────┘
             │                 │                    │
             ▼                 ▼                    ▼
     ┌───────────────────────────────────────────────────────┐
     │                  PostgreSQL 16                        │
     │         staging schema  →  clean tables               │
     └───────────────────────┬───────────────────────────────┘
                             │
                             ▼
     ┌───────────────────────────────────────────────────────┐
     │              Feature Engineering (21 features)        │
     │  Technical: RSI, MACD, Bollinger, ATR, SMA ratios     │
     │  Sentiment: rolling mean/std/min/max, momentum        │
     │  Cross-sectional: return rank, volume rank, sent rank  │
     └───────────────────────┬───────────────────────────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
     ┌──────────────┐ ┌────────────┐ ┌─────────────┐
     │   sklearn    │ │  PyTorch   │ │  Evaluation  │
     │ LogReg, GBT  │ │ LSTM, Tx   │ │  Backtest +  │
     │              │ │            │ │  Comparison  │
     └──────┬───────┘ └─────┬──────┘ └──────┬──────┘
            └───────────┬───┘               │
                        ▼                   │
               ┌────────────────┐           │
               │ Model Registry │◄──────────┘
               │ Auto-promote   │
               └───────┬────────┘
                        │
                        ▼
               ┌────────────────┐
               │  Alpaca Paper  │
               │    Trading     │
               │  Risk controls │
               │  Kill switch   │
               └────────────────┘
```

## Key Results

### Model Performance

Baseline models evaluated with walk-forward expanding window validation — no future data leakage.

<p align="center">
  <img src="plots/12_baseline_models.png" alt="Baseline Model Comparison" width="100%"/>
</p>

Gradient Boosting edges out Logistic Regression (AUC 0.538 vs 0.526). Both models agree that **RSI and short-term sentiment** are the most predictive features.

### Risk Analysis

<p align="center">
  <img src="plots/15_risk_metrics.png" alt="Risk Metrics" width="100%"/>
</p>

Full institutional-grade risk report: VaR/CVaR analysis, equity curves vs benchmark, drawdown tracking, Monte Carlo simulation, and bootstrap Sharpe ratio confidence intervals.

### Model Explainability

<p align="center">
  <img src="plots/17_explainability.png" alt="Model Explainability" width="100%"/>
</p>

Permutation importance with confidence intervals across both model types, plus a cross-model agreement scatter showing which features both models find predictive.

## Exploratory Analysis

<details>
<summary><strong>Feature Distributions</strong> — 21 engineered features across technical (blue), sentiment (coral), and cross-sectional rank (green) categories</summary>
<br/>
<p align="center">
  <img src="plots/05_feature_distributions.png" alt="Feature Distributions" width="100%"/>
</p>
</details>

<details>
<summary><strong>Feature Correlation Matrix</strong> — checking for multicollinearity across the feature set</summary>
<br/>
<p align="center">
  <img src="plots/06_correlation_matrix.png" alt="Correlation Matrix" width="80%"/>
</p>
</details>

<details>
<summary><strong>Top Discriminative Features</strong> — distribution overlap between up/down days for the 8 most separable features</summary>
<br/>
<p align="center">
  <img src="plots/08_top_features.png" alt="Top Features" width="100%"/>
</p>
</details>

<details>
<summary><strong>Market Regime Detection</strong> — volatility regimes, cumulative returns, and rolling sentiment</summary>
<br/>
<p align="center">
  <img src="plots/16_regime_detection.png" alt="Regime Detection" width="100%"/>
</p>
</details>

<details>
<summary><strong>Walk-Forward Validation</strong> — expanding window splits to prevent look-ahead bias</summary>
<br/>
<p align="center">
  <img src="plots/10_walk_forward_splits.png" alt="Walk-Forward Splits" width="100%"/>
</p>
</details>

<details>
<summary><strong>Confusion Matrices</strong></summary>
<br/>
<p align="center">
  <img src="plots/13_confusion_matrices.png" alt="Confusion Matrices" width="80%"/>
</p>
</details>

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **Orchestration** | Airflow (CeleryExecutor) on Docker |
| **Database** | PostgreSQL 16 — staging schema for raw data, clean tables for production |
| **ML (classical)** | scikit-learn — Logistic Regression, Gradient Boosted Trees |
| **ML (deep)** | PyTorch — LSTM (~50K params), Transformer (~30K params) |
| **Feature engineering** | pandas, ta-lib, VADER sentiment |
| **Trading** | Alpaca paper trading API |
| **Config** | Pydantic Settings + YAML |

## Getting Started

### Prerequisites

- Docker & Docker Compose
- Python 3.11+
- A [Finnhub](https://finnhub.io/) API key (free tier works)

### Setup

```bash
git clone https://github.com/your-username/news-sentiment-stock-signals.git
cd news-sentiment-stock-signals

# Configure environment
cp .env.example .env
# Fill in your API keys:
#   FINNHUB_API_KEY        (required)
#   ALPACA_API_KEY         (for paper trading)
#   ALPACA_SECRET_KEY      (for paper trading)
#   ALPHA_VANTAGE_API_KEY  (optional — pipeline runs without it)

# Launch the stack
docker compose up -d

# Run database migrations
make migrate

# Backfill historical data
make backfill

# Airflow UI → http://localhost:8080 (admin/admin)
```

## CLI

The `nss` CLI provides direct access to every pipeline stage:

```bash
# Train models
nss train --model logistic_regression
nss train --model gradient_boosting
nss train --model lstm
nss train --model transformer

# Compare all trained models (auto-promotes the best)
nss compare

# Backtest with transaction costs
nss backtest --model gradient_boosting
nss backtest --run-id 42

# Generate predictions
nss predict --model lstm --date 2025-01-15 --top 10

# Build feature matrix
nss features --start 2024-01-01 --tickers AAPL,MSFT,GOOGL
```

## Project Structure

```
src/nss/
├── config.py                  # Pydantic settings from env + YAML
├── cli.py                     # Unified CLI entry point
├── db.py                      # SQLAlchemy engine & session management
├── models/                    # ORM models (staging, core, features, ML, trading)
├── ingestion/                 # Data sources (yfinance, Finnhub, Alpha Vantage)
├── features/                  # Feature engineering & alignment
│   ├── technical.py           #   RSI, MACD, Bollinger, ATR, SMA ratios, volatility
│   ├── sentiment.py           #   Rolling sentiment windows (5d/10d/20d)
│   └── alignment.py           #   Cross-sectional ranks, target variable
├── ml/                        # Model training & management
│   ├── baseline.py            #   LogReg + GBT with RandomizedSearchCV
│   ├── training.py            #   PyTorch training loop (early stopping, LR scheduling)
│   ├── dataset.py             #   Sliding window sequence dataset
│   ├── registry.py            #   Model versioning & promotion
│   ├── ensemble.py            #   Ensemble methods
│   ├── optuna_search.py       #   Hyperparameter optimization
│   └── regime.py              #   Market regime detection
├── evaluation/                # Model evaluation & analysis
│   ├── backtester.py          #   Event-driven backtest with costs & slippage
│   ├── comparison.py          #   Cross-model comparison & auto-promotion
│   ├── risk_metrics.py        #   VaR, CVaR, Sharpe, drawdown, Monte Carlo
│   └── explainability.py      #   Permutation importance & feature analysis
├── trading/                   # Live (paper) trading
│   ├── executor.py            #   Alpaca order execution
│   └── monitor.py             #   Kill switch (-3% daily P&L), position limits
└── utils/                     # Date handling, retry logic, structured logging

dags/                          # Airflow DAGs
├── dag_daily_ingestion.py     #   Daily price & news pull
├── dag_feature_build.py       #   Feature matrix construction
├── dag_model_train.py         #   On-demand model training
├── dag_weekly_retrain.py      #   Weekly retrain + compare all models
├── dag_paper_trade.py         #   Signal → execute → reconcile → snapshot
└── dag_sp500_refresh.py       #   Weekly S&P 500 constituent refresh

config/                        # YAML configs & fallback data
notebooks/                     # EDA & analysis notebooks
```

## API Rate Limits

| Source | Limit | Strategy |
|--------|-------|----------|
| Yahoo Finance | Unlimited | Batch download via `yfinance` |
| Alpha Vantage | 25 req/day | 12 topic-based + 8 ticker-specific, weekly rotation |
| Finnhub | 60 req/min | Token-bucket rate limiter, ~500 tickers in ~10 min |

## Risk Controls

The paper trading system includes several safeguards:

- **Position limits** — max allocation per ticker
- **Sector concentration caps** — prevents overexposure to a single sector
- **Daily P&L kill switch** — liquidates all positions if day's return drops below -3%
- **Confidence filtering** — only trades on high-conviction signals

## License

MIT
