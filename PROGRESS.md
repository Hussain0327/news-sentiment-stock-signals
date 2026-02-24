# Project Progress

Tracking what's actually done vs what still needs work. Writing the code is maybe 40% of each phase — the rest is making sure it actually works, runs clean, and handles edge cases.

---

## Phase 1: Foundation

| Task | Status | Notes |
|------|--------|-------|
| pyproject.toml, Dockerfile, docker-compose.yaml, .env.example | Done | |
| src/nss/config.py, src/nss/db.py | Done | |
| All ORM models (staging, core, features, ml, trading) | Done | 11 tables across 2 schemas |
| Alembic setup | Partial | env.py and script template written, but haven't generated the initial migration yet |
| docker compose up works | Not verified | Need to actually build and run it |
| alembic upgrade head creates tables | Not verified | Need a running Postgres to test |
| .env with real API keys | Not done | Need actual keys filled in |

**What's left:**
- [ ] Build the Docker image (`docker compose build`)
- [ ] Verify all services come up healthy
- [ ] Generate initial Alembic migration (`make revision msg="initial tables"`)
- [ ] Run migration against live Postgres
- [ ] Confirm all 11 tables + staging schema exist
- [ ] Test that Airflow UI loads at localhost:8080

---

## Phase 2: Ingestion

| Task | Status | Notes |
|------|--------|-------|
| rate_limiter.py | Done | Token-bucket, per-source configs |
| sp500.py | Done | Wikipedia scraper + fallback CSV |
| alpaca_prices.py | Done | Batch ingestion + daily return computation |
| finnhub_news.py | Done | VADER scoring on headlines |
| alpha_vantage.py | Done | Topic + ticker-based, budget management |
| backfill.py | Done | CLI entry point |
| dag_daily_ingestion.py | Done | |
| dag_sp500_refresh.py | Done | |
| Run initial SP500 refresh | Not done | |
| Run Alpaca backfill (2 years) | Not done | |
| Run Finnhub backfill (1 year) | Not done | |
| Run Alpha Vantage ingestion | Not done | |
| Verify row counts | Not done | Expect ~252K price rows |
| Verify incremental runs are idempotent | Not done | Re-run and check no duplicates |
| Test with bad API keys / rate limit errors | Not done | |

**What's left:**
- [ ] Fill in real API keys
- [ ] Run `make backfill` (or `python -m nss.ingestion.backfill --source sp500` first)
- [ ] Backfill prices: verify ~500 tickers x ~504 days
- [ ] Backfill Finnhub news: verify articles stored with VADER scores
- [ ] Run Alpha Vantage within daily budget
- [ ] Re-run everything to confirm idempotency (upserts, dedup by URL hash)
- [ ] Check staging tables have raw data preserved
- [ ] Test rate limiter under load
- [ ] Test error handling: invalid tickers, API downtime, partial failures

---

## Phase 3: Features

| Task | Status | Notes |
|------|--------|-------|
| technical.py (10 indicators) | Done | RSI, MACD, BB, ATR, SMA ratios, volatility |
| sentiment.py (rolling windows) | Done | 5d/10d/20d windows, momentum |
| alignment.py (ranks + target) | Done | Cross-sectional percentiles, next-day direction |
| pipeline.py | Done | Full orchestration |
| dag_feature_build.py | Done | Waits for ingestion via ExternalTaskSensor |
| Run full feature build | Not done | |
| Spot-check RSI/MACD values | Not done | Compare against known values (e.g. from TradingView) |
| Verify no look-ahead bias | Not done | Critical — check that news published after 4PM ET maps to next day |
| Verify target_direction uses shift(-1) correctly | Not done | Per-ticker, no cross-contamination |
| Notebook exploration | Not done | Should create an EDA notebook |

**What's left:**
- [ ] Need ingestion data first (Phase 2)
- [ ] Run feature build on full dataset
- [ ] Spot-check: pick 5 tickers, compare RSI/MACD to a known source
- [ ] Date alignment audit: manually check 10 news articles' trade_date assignment
- [ ] Verify feature_rows has no NaN in target for non-last rows
- [ ] Check cross-sectional ranks sum to reasonable distributions
- [ ] Create a basic EDA notebook (feature distributions, correlations, target balance)
- [ ] Profile performance — is the per-row upsert too slow for 500 tickers x 500 days?

---

## Phase 4: Baseline Models

| Task | Status | Notes |
|------|--------|-------|
| target.py | Done | Feature matrix loader |
| walk_forward.py | Done | Expanding window splits |
| baseline.py (LogReg + GBT) | Done | With RandomizedSearchCV |
| registry.py | Done | Save/promote/get active model |
| dag_model_train.py | Done | Manual trigger |
| Train models | Not done | |
| Verify >52% accuracy | Not done | Above random chance |
| Check walk-forward splits don't overlap | Not done | |
| Verify artifacts saved to disk | Not done | |
| Verify model_runs table populated | Not done | |

**What's left:**
- [ ] Need feature data first (Phase 3)
- [ ] Train logistic regression, check if it beats 52% accuracy
- [ ] Train GBT, compare performance
- [ ] Verify walk-forward splits: no date overlap between train/val/test
- [ ] Check that hyperparameter search actually explores the grid
- [ ] Verify .joblib artifacts are saved and loadable
- [ ] Check model_runs table has correct metrics JSON
- [ ] Test model promotion logic

---

## Phase 5: PyTorch Models

| Task | Status | Notes |
|------|--------|-------|
| dataset.py | Done | Sliding window sequences |
| sequence_model.py (LSTM + Transformer) | Done | ~50K and ~30K params |
| training.py | Done | Early stopping, gradient clipping, LR scheduling |
| Train LSTM | Not done | |
| Train Transformer | Not done | |
| Verify convergence | Not done | Loss should decrease over epochs |
| Compare vs sklearn baselines | Not done | |
| Check parameter counts | Not done | LSTM ~50K, Transformer ~30K |

**What's left:**
- [ ] Need feature data first (Phase 3)
- [ ] Train LSTM, verify loss curve converges
- [ ] Train Transformer, verify convergence
- [ ] Check early stopping triggers appropriately
- [ ] Compare all 4 models side by side
- [ ] Test on CPU and GPU if available
- [ ] Verify .pt artifacts are saved and loadable
- [ ] Check that sliding window dataset doesn't leak across tickers

---

## Phase 6: Evaluation

| Task | Status | Notes |
|------|--------|-------|
| metrics.py | Done | Sharpe, max drawdown, Calmar, etc. |
| backtester.py | Done | Event-driven with costs |
| comparison.py | Done | Auto-promotion of best model |
| dag_weekly_retrain.py | Done | All 4 models in parallel, then compare |
| Run backtest with "always up" model | Not done | Should give ~0 Sharpe |
| Run backtest with trained model | Not done | Should show cost impact |
| Full comparison across all models | Not done | |
| Verify best model auto-promoted | Not done | |

**What's left:**
- [ ] Need trained models first (Phases 4-5)
- [ ] Sanity check: backtest a naive "always predict up" strategy — Sharpe should be near 0 or match market
- [ ] Run actual model backtests with transaction costs
- [ ] Verify that transaction costs materially impact returns (they should)
- [ ] Compare Sharpe/drawdown/Calmar across all 4 model types
- [ ] Test auto-promotion: best model by val AUC gets is_active=True
- [ ] Create a comparison visualization notebook

---

## Phase 7: Paper Trading

| Task | Status | Notes |
|------|--------|-------|
| signal_generator.py | Done | Confidence filtering, sector limits |
| executor.py | Done | Alpaca market orders |
| portfolio.py | Done | Daily snapshots |
| monitor.py | Done | Kill switch at -3% |
| dag_paper_trade.py | Done | Full flow with ShortCircuitOperator |
| Submit test orders | Not done | |
| Verify fills recorded | Not done | |
| Run for 5 trading days | Not done | |
| Test kill switch | Not done | Mock a -3% day |

**What's left:**
- [ ] Need an active model promoted first (Phase 6)
- [ ] Submit a few test orders manually to Alpaca paper
- [ ] Verify order reconciliation updates fill prices
- [ ] Run the full DAG flow: signal -> execute -> reconcile -> snapshot
- [ ] Check daily_portfolio_snapshots table
- [ ] Test kill switch: mock a -3% return, verify positions get liquidated
- [ ] Run paper trading for at least 5 market days
- [ ] Monitor for any failures in the DAG runs

---

## Cross-cutting stuff that needs doing

- [ ] **Tests** — zero test files written. Need unit tests for at least: rate limiter, date_utils, feature calculations, walk-forward splits, model registry
- [ ] **Error handling audit** — what happens when APIs return garbage? When Postgres is down?
- [ ] **Logging** — structured logging is set up but haven't verified it works in Docker
- [ ] **Monitoring** — no alerting set up for DAG failures
- [ ] **Documentation** — inline docstrings are there but no API docs
- [ ] **CI/CD** — no GitHub Actions, no pre-commit hooks configured
- [ ] **Performance** — the feature pipeline does per-row upserts which might be slow at scale. Might need bulk operations.
- [ ] **Data quality checks** — no validation that price data is reasonable (e.g. no $0 prices, no 1000% daily returns)
- [ ] **Secrets management** — currently just .env files, fine for now

---

## Rough estimate of remaining work

| Category | Effort |
|----------|--------|
| Get Docker stack running + migrations | A few hours |
| Data backfill + verification | A day (mostly waiting on API calls) |
| Feature build + validation | Half a day |
| Model training + comparison | A day (training takes time) |
| Backtesting + evaluation | Half a day |
| Paper trading setup + 5-day run | A week (calendar time) |
| Unit tests | 1-2 days |
| Bug fixes along the way | Guaranteed to need some |

The code is all written but it hasn't been battle-tested yet. That's where most of the remaining work is.
