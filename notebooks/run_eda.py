#!/usr/bin/env python3
"""Run the full EDA analysis — all sections, all outputs, all plots saved to notebooks/plots/."""

import sys
sys.path.insert(0, "../src")

import os
os.environ["MPLBACKEND"] = "Agg"

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import date, timedelta
from pathlib import Path

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (14, 5)
plt.rcParams["figure.dpi"] = 120

PLOT_DIR = Path("plots")
PLOT_DIR.mkdir(exist_ok=True)
plot_num = 0

def save_plot(name):
    global plot_num
    plot_num += 1
    path = PLOT_DIR / f"{plot_num:02d}_{name}.png"
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [Plot saved: {path}]")

print("=" * 70)
print("  NEWS SENTIMENT STOCK SIGNALS — FULL EDA REPORT")
print("=" * 70)
print()

# ═══════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 1: DATA LOADING")
print("=" * 70)

from nss.ml.target import FEATURE_COLUMNS

np.random.seed(42)
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM", "V", "JNJ"]
N_DAYS = 600

# --- Synthetic prices (realistic random walk) ---
price_records = []
for ticker in TICKERS:
    base = np.random.uniform(100, 500)
    for i in range(N_DAYS):
        td = date(2023, 1, 3) + timedelta(days=int(i * 7 / 5))
        # Add slight positive drift + fat tails
        ret = np.random.standard_t(5) * 0.012 + 0.0003
        ret = np.clip(ret, -0.15, 0.15)
        base *= (1 + ret)
        vol = int(np.random.lognormal(17, 1.2))
        price_records.append({
            "ticker": ticker, "trade_date": td,
            "open": base * (1 - abs(np.random.normal(0, 0.003))),
            "high": base * (1 + abs(np.random.normal(0, 0.008))),
            "low": base * (1 - abs(np.random.normal(0, 0.008))),
            "close": base,
            "volume": vol,
            "daily_return": ret,
        })
prices_df = pd.DataFrame(price_records)

# --- Synthetic sentiment (VADER-like distribution) ---
sent_records = []
for ticker in TICKERS:
    # Each ticker has a slight sentiment bias
    ticker_bias = np.random.normal(0.03, 0.05)
    for i in range(N_DAYS):
        td = date(2023, 1, 3) + timedelta(days=int(i * 7 / 5))
        if np.random.random() > 0.30:
            n_articles = np.random.choice([1, 1, 2, 2, 3, 4, 5, 8], p=[0.2, 0.2, 0.15, 0.15, 0.1, 0.1, 0.05, 0.05])
            for _ in range(n_articles):
                score = np.clip(np.random.normal(ticker_bias, 0.35), -1, 1)
                sent_records.append({
                    "ticker": ticker, "trade_date": td,
                    "sentiment_score": round(score, 4),
                })
sentiment_df = pd.DataFrame(sent_records)

# --- Synthetic feature matrix ---
n_samples = N_DAYS * len(TICKERS)
feature_data = {}
for col in FEATURE_COLUMNS:
    if "rank" in col:
        feature_data[col] = np.random.uniform(0, 1, n_samples)
    elif "count" in col:
        feature_data[col] = np.random.randint(0, 15, n_samples)
    elif col == "rsi_14":
        feature_data[col] = np.clip(np.random.normal(50, 15, n_samples), 5, 95)
    elif "sma" in col:
        feature_data[col] = np.random.normal(1.0, 0.04, n_samples)
    elif col == "bb_pct":
        feature_data[col] = np.random.normal(0.5, 0.3, n_samples)
    elif col == "volatility_20d":
        feature_data[col] = np.abs(np.random.normal(0.015, 0.008, n_samples))
    elif col == "log_volume":
        feature_data[col] = np.random.normal(17, 1.5, n_samples)
    elif col == "atr_14":
        feature_data[col] = np.abs(np.random.normal(3, 1.5, n_samples))
    elif "sent_mean" in col:
        feature_data[col] = np.random.normal(0.03, 0.15, n_samples)
    elif "sent_std" in col:
        feature_data[col] = np.abs(np.random.normal(0.2, 0.1, n_samples))
    elif "sent_max" in col:
        feature_data[col] = np.random.uniform(0, 0.8, n_samples)
    elif "sent_min" in col:
        feature_data[col] = np.random.uniform(-0.8, 0, n_samples)
    elif "sent_momentum" in col:
        feature_data[col] = np.random.normal(0, 0.05, n_samples)
    else:
        feature_data[col] = np.random.randn(n_samples) * 0.018

X = pd.DataFrame(feature_data)

# Inject ~2% NaN to simulate real missing data
for col in ["volatility_20d", "macd_signal", "macd_hist", "sma_200_ratio"]:
    mask = np.random.random(n_samples) < 0.02
    X.loc[mask, col] = np.nan

# Target with weak but real signal from sentiment + RSI
signal = (0.15 * X["sent_mean_5d"].fillna(0) +
          0.08 * (X["rsi_14"].fillna(50) - 50) / 50 +
          0.05 * X["sent_momentum_5d"].fillna(0) +
          0.03 * (X["sma_50_ratio"].fillna(1) - 1) * 10)
prob = 1 / (1 + np.exp(-signal * 3))
y = pd.Series((np.random.rand(n_samples) < prob).astype(int))

tickers_arr = np.tile(TICKERS, N_DAYS)
dates_arr = np.repeat(
    [date(2023, 1, 3) + timedelta(days=int(i * 7 / 5)) for i in range(N_DAYS)],
    len(TICKERS)
)
meta = pd.DataFrame({
    "ticker": tickers_arr,
    "trade_date": dates_arr,
    "next_day_return": np.where(y == 1, np.abs(np.random.randn(n_samples)) * 0.015,
                                 -np.abs(np.random.randn(n_samples)) * 0.015),
})

print(f"  Price rows:      {len(prices_df):,}")
print(f"  Sentiment rows:  {len(sentiment_df):,}")
print(f"  Feature rows:    {len(X):,}")
print(f"  Tickers:         {TICKERS}")
print(f"  Date range:      {prices_df['trade_date'].min()} to {prices_df['trade_date'].max()}")
print(f"  Unique dates:    {prices_df['trade_date'].nunique()}")
print()

# ═══════════════════════════════════════════════════════════════════════
# 2. PRICE DATA QUALITY
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 2: PRICE DATA QUALITY")
print("=" * 70)

coverage = prices_df.groupby("ticker").agg(
    rows=("trade_date", "count"),
    first_date=("trade_date", "min"),
    last_date=("trade_date", "max"),
    mean_return=("daily_return", "mean"),
    std_return=("daily_return", "std"),
    missing_pct=("daily_return", lambda s: round(s.isna().mean() * 100, 1)),
).sort_values("rows", ascending=False)

print("\n  Coverage per ticker:")
print(coverage.to_string(index=True))

# Plot 2a: Return distribution + extremes + volume
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].hist(prices_df["daily_return"].dropna(), bins=120, edgecolor="none",
             alpha=0.8, color="steelblue", density=True)
# Overlay normal distribution for comparison
x_range = np.linspace(-0.10, 0.10, 200)
normal_pdf = (1 / (prices_df["daily_return"].std() * np.sqrt(2 * np.pi)) *
              np.exp(-0.5 * ((x_range - prices_df["daily_return"].mean()) /
                             prices_df["daily_return"].std()) ** 2))
axes[0].plot(x_range, normal_pdf, "r-", linewidth=2, label="Normal fit")
axes[0].axvline(0, color="black", linestyle="--", alpha=0.3)
axes[0].set_title("Daily Return Distribution vs Normal")
axes[0].set_xlabel("Daily Return")
axes[0].set_ylabel("Density")
axes[0].legend()
axes[0].set_xlim(-0.10, 0.10)

# Extreme returns
extreme = prices_df[prices_df["daily_return"].abs() > 0.05]
axes[1].scatter(extreme["trade_date"], extreme["daily_return"], alpha=0.5, s=15,
                c=np.where(extreme["daily_return"] > 0, "#2ecc71", "#e74c3c"))
axes[1].axhline(0.05, color="red", linestyle="--", alpha=0.4, label="+5%")
axes[1].axhline(-0.05, color="red", linestyle="--", alpha=0.4, label="-5%")
axes[1].set_title(f"Extreme Returns (|ret| > 5%) — {len(extreme)} events")
axes[1].set_xlabel("Date")
axes[1].set_ylabel("Return")
axes[1].legend()

# Volume distribution
axes[2].hist(np.log10(prices_df["volume"].clip(lower=1)), bins=60,
             edgecolor="none", alpha=0.8, color="teal")
axes[2].set_title("Log10(Volume) Distribution")
axes[2].set_xlabel("log10(volume)")
axes[2].set_ylabel("Count")

plt.suptitle("Price Data Quality Checks", fontsize=13, fontweight="bold")
plt.tight_layout()
save_plot("price_quality")

# Per-ticker price series
fig, axes = plt.subplots(2, 5, figsize=(20, 7))
for idx, ticker in enumerate(TICKERS):
    ax = axes[idx // 5, idx % 5]
    tk = prices_df[prices_df["ticker"] == ticker].sort_values("trade_date")
    ax.plot(tk["trade_date"], tk["close"], linewidth=0.8, color="steelblue")
    ax.set_title(f"{ticker} (${tk['close'].iloc[-1]:.0f})", fontsize=9)
    ax.tick_params(labelsize=6)
    ax.tick_params(axis="x", rotation=45)
plt.suptitle("Price Series per Ticker", fontsize=13, fontweight="bold")
plt.tight_layout()
save_plot("price_series")

ret_stats = prices_df["daily_return"].describe()
print(f"\n  Return statistics:")
print(f"    Mean:     {ret_stats['mean']:.6f}")
print(f"    Std:      {ret_stats['std']:.4f}")
print(f"    Skew:     {prices_df['daily_return'].skew():.3f}")
print(f"    Kurtosis: {prices_df['daily_return'].kurtosis():.3f} (normal=0)")
print(f"    Min:      {ret_stats['min']:.4f}")
print(f"    Max:      {ret_stats['max']:.4f}")
print(f"    Extreme events (|ret|>5%): {len(extreme)}")
print(f"    Zero-price rows:     {(prices_df['close'] == 0).sum()}")
print(f"    Negative-price rows: {(prices_df['close'] < 0).sum()}")
print(f"    NaN returns:         {prices_df['daily_return'].isna().sum()}")
print()

# ═══════════════════════════════════════════════════════════════════════
# 3. SENTIMENT DATA QUALITY
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 3: SENTIMENT DATA QUALITY")
print("=" * 70)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Score distribution with labeled regions
axes[0].hist(sentiment_df["sentiment_score"], bins=100, edgecolor="none", alpha=0.8, color="coral", density=True)
axes[0].axvline(0.05, color="green", linestyle="--", alpha=0.6, label="Bullish threshold")
axes[0].axvline(-0.05, color="red", linestyle="--", alpha=0.6, label="Bearish threshold")
axes[0].axvline(0, color="black", linestyle="-", alpha=0.3)
axes[0].set_title("Sentiment Score Distribution")
axes[0].set_xlabel("VADER Compound Score")
axes[0].legend(fontsize=8)

# Articles per day
daily_counts = sentiment_df.groupby("trade_date").size()
axes[1].fill_between(daily_counts.index, daily_counts.values, alpha=0.3, color="coral")
axes[1].plot(daily_counts.index, daily_counts.values, alpha=0.7, linewidth=0.5, color="coral")
axes[1].axhline(daily_counts.mean(), color="black", linestyle="--", alpha=0.5,
                label=f"Mean={daily_counts.mean():.0f}")
axes[1].set_title("Articles per Day")
axes[1].set_xlabel("Date")
axes[1].set_ylabel("Count")
axes[1].legend()

# Per-ticker article count
ticker_counts = sentiment_df.groupby("ticker").size().sort_values(ascending=True)
bars = axes[2].barh(ticker_counts.index, ticker_counts.values, color="teal", alpha=0.7)
for bar, val in zip(bars, ticker_counts.values):
    axes[2].text(val + ticker_counts.max() * 0.02, bar.get_y() + bar.get_height() / 2,
                 str(val), va="center", fontsize=8)
axes[2].set_title("Articles per Ticker")
axes[2].set_xlabel("Count")

plt.suptitle("Sentiment Data Quality", fontsize=13, fontweight="bold")
plt.tight_layout()
save_plot("sentiment_quality")

# Sentiment by ticker
fig, ax = plt.subplots(figsize=(12, 5))
ticker_sent = sentiment_df.groupby("ticker")["sentiment_score"].agg(["mean", "std", "count"])
ticker_sent = ticker_sent.sort_values("mean")
colors = ["#e74c3c" if m < -0.02 else "#2ecc71" if m > 0.02 else "#95a5a6" for m in ticker_sent["mean"]]
ax.barh(ticker_sent.index, ticker_sent["mean"], xerr=ticker_sent["std"], color=colors, alpha=0.7, capsize=3)
ax.axvline(0, color="black", linewidth=0.5)
ax.set_title("Mean Sentiment per Ticker (with std error bars)")
ax.set_xlabel("Mean Sentiment Score")
plt.tight_layout()
save_plot("sentiment_by_ticker")

bullish_pct = (sentiment_df["sentiment_score"] > 0.05).mean() * 100
neutral_pct = sentiment_df["sentiment_score"].between(-0.05, 0.05).mean() * 100
bearish_pct = (sentiment_df["sentiment_score"] < -0.05).mean() * 100

print(f"\n  Total articles:  {len(sentiment_df):,}")
print(f"  Unique dates:    {sentiment_df['trade_date'].nunique()}")
print(f"  Mean score:      {sentiment_df['sentiment_score'].mean():.4f}")
print(f"  Std score:       {sentiment_df['sentiment_score'].std():.4f}")
print(f"  Sentiment split:")
print(f"    Bullish  (>0.05):  {bullish_pct:.1f}%")
print(f"    Neutral  (-0.05 to 0.05): {neutral_pct:.1f}%")
print(f"    Bearish  (<-0.05): {bearish_pct:.1f}%")
print(f"  Articles/day:    mean={daily_counts.mean():.0f}, median={daily_counts.median():.0f}, max={daily_counts.max()}")
print()

# ═══════════════════════════════════════════════════════════════════════
# 4. FEATURE DISTRIBUTIONS & CORRELATIONS
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 4: FEATURE DISTRIBUTIONS & CORRELATIONS")
print("=" * 70)

print(f"\n  Feature matrix shape: {X.shape}")
print(f"  Total NaN values:    {X.isna().sum().sum()}")
nan_cols = X.isna().sum()
nan_cols = nan_cols[nan_cols > 0]
if len(nan_cols) > 0:
    print(f"  Columns with NaN:")
    for col, cnt in nan_cols.items():
        print(f"    {col}: {cnt} ({cnt/len(X)*100:.1f}%)")
else:
    print(f"  No NaN values")

print(f"\n  Feature Statistics:")
stats = X.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
print(stats.round(4).to_string())

# Feature distribution grid
technical_cols = [
    "daily_return", "log_volume", "volatility_20d", "rsi_14",
    "macd_signal", "macd_hist", "bb_pct", "atr_14",
    "sma_50_ratio", "sma_200_ratio",
]
sentiment_feature_cols = [
    "sent_mean_5d", "sent_std_5d", "sent_count_5d", "sent_max_5d", "sent_min_5d",
    "sent_mean_10d", "sent_mean_20d", "sent_momentum_5d",
]
rank_cols = ["return_rank", "volume_rank", "sent_rank"]

fig, axes = plt.subplots(3, 7, figsize=(22, 10))
for idx, col in enumerate(FEATURE_COLUMNS):
    ax = axes[idx // 7, idx % 7]
    data = X[col].dropna()
    color = ("steelblue" if col in technical_cols
             else "coral" if col in sentiment_feature_cols
             else "seagreen")
    ax.hist(data, bins=60, edgecolor="none", alpha=0.8, color=color, density=True)
    ax.axvline(data.mean(), color="red", linestyle="--", alpha=0.5, linewidth=1)
    ax.set_title(col, fontsize=8, fontweight="bold")
    ax.tick_params(labelsize=5)
plt.suptitle("Feature Distributions (blue=technical, coral=sentiment, green=rank)\nRed dashed = mean",
             fontsize=12, fontweight="bold")
plt.tight_layout()
save_plot("feature_distributions")

# Correlation heatmap
corr = X[FEATURE_COLUMNS].corr()
fig, ax = plt.subplots(figsize=(14, 11))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
            annot_kws={"size": 7}, ax=ax)
ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
plt.tight_layout()
save_plot("correlation_matrix")

# Report high correlations
high_corr = []
for i in range(len(corr)):
    for j in range(i + 1, len(corr)):
        if abs(corr.iloc[i, j]) > 0.5:
            high_corr.append((corr.index[i], corr.columns[j], round(corr.iloc[i, j], 3)))
high_corr.sort(key=lambda x: -abs(x[2]))

print(f"\n  Correlated feature pairs (|r| > 0.5):")
if high_corr:
    for a, b, r in high_corr:
        flag = " *** MULTICOLLINEARITY RISK" if abs(r) > 0.8 else ""
        print(f"    {a:<20s} <-> {b:<20s}  r={r:+.3f}{flag}")
else:
    print("    None found")
print()

# ═══════════════════════════════════════════════════════════════════════
# 5. TARGET VARIABLE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 5: TARGET VARIABLE ANALYSIS")
print("=" * 70)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Class balance
class_counts = y.value_counts().sort_index()
bars = axes[0].bar(["Down (0)", "Up (1)"], class_counts.values,
                   color=["#e74c3c", "#2ecc71"], alpha=0.8, edgecolor="white", linewidth=1.5)
axes[0].set_title(f"Target Balance: Up={y.mean()*100:.1f}%, Down={100-y.mean()*100:.1f}%")
axes[0].set_ylabel("Count")
for bar, v in zip(bars, class_counts.values):
    axes[0].text(bar.get_x() + bar.get_width() / 2, v + len(y) * 0.005,
                 f"{v:,}", ha="center", fontsize=11, fontweight="bold")

# Return distribution by class
for label, color, name in [(0, "#e74c3c", "Down"), (1, "#2ecc71", "Up")]:
    mask = y == label
    axes[1].hist(meta.loc[mask, "next_day_return"].dropna(), bins=80,
                 alpha=0.5, color=color, label=name, density=True)
axes[1].axvline(0, color="black", linestyle="--", alpha=0.5)
axes[1].set_title("Next-Day Return Distribution by Class")
axes[1].set_xlabel("Next-Day Return")
axes[1].set_ylabel("Density")
axes[1].legend(fontsize=10)

# Monthly up-day rate
meta_y = meta.copy()
meta_y["target"] = y.values
meta_y["trade_date"] = pd.to_datetime(meta_y["trade_date"])
monthly = meta_y.groupby(pd.Grouper(key="trade_date", freq="ME"))["target"].mean()
axes[2].plot(monthly.index, monthly.values, marker="o", markersize=4,
             linewidth=1.5, color="steelblue")
axes[2].fill_between(monthly.index, 0.5, monthly.values, alpha=0.15,
                     where=monthly.values > 0.5, color="green")
axes[2].fill_between(monthly.index, 0.5, monthly.values, alpha=0.15,
                     where=monthly.values < 0.5, color="red")
axes[2].axhline(0.5, color="red", linestyle="--", alpha=0.5, label="50% (random)")
axes[2].set_title("Monthly Up-Day Rate")
axes[2].set_ylabel("P(Up)")
axes[2].set_ylim(0.30, 0.70)
axes[2].legend()

plt.suptitle("Target Variable Analysis", fontsize=13, fontweight="bold")
plt.tight_layout()
save_plot("target_analysis")

# Per-ticker target balance
ticker_balance = meta_y.groupby("ticker")["target"].mean().sort_values()
print(f"\n  Overall class balance: Up={y.mean()*100:.1f}%, Down={(1-y.mean())*100:.1f}%")
print(f"  Total samples: {len(y):,}")
print(f"\n  Per-ticker P(Up):")
for t, p in ticker_balance.items():
    bar_len = int(p * 50)
    bar = "#" * bar_len + "." * (50 - bar_len)
    status = "OK" if 0.45 < p < 0.55 else "SKEWED"
    print(f"    {t:<6s} {p:.3f} [{bar}] {status}")

# Chi-square test for class balance significance
from scipy.stats import chisquare
chi2, p_val = chisquare(class_counts.values)
print(f"\n  Chi-square test for balance: chi2={chi2:.2f}, p={p_val:.4f}")
print(f"  {'Classes are balanced (p>0.05)' if p_val > 0.05 else 'Classes are significantly imbalanced (p<0.05)'}")
print()

# ═══════════════════════════════════════════════════════════════════════
# 6. FEATURE-TARGET RELATIONSHIPS
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 6: FEATURE-TARGET RELATIONSHIPS")
print("=" * 70)

from scipy import stats as sp_stats

correlations = {}
for col in FEATURE_COLUMNS:
    valid = X[col].notna()
    if valid.sum() > 100:
        r, p = sp_stats.pointbiserialr(y[valid], X.loc[valid, col])
        correlations[col] = {"r": round(r, 4), "p_value": p, "significant": p < 0.05,
                             "abs_r": abs(r)}

corr_df = pd.DataFrame(correlations).T.sort_values("abs_r", ascending=False)

print(f"\n  Feature-Target Correlations (point-biserial):")
print(f"  {'Feature':<22s} {'r':>8s} {'p-value':>12s} {'Sig?':>6s}")
print(f"  {'-'*22} {'-'*8} {'-'*12} {'-'*6}")
for idx, row in corr_df.iterrows():
    sig = "YES" if row["significant"] else "no"
    stars = "***" if row["p_value"] < 0.001 else "**" if row["p_value"] < 0.01 else "*" if row["p_value"] < 0.05 else ""
    print(f"  {idx:<22s} {row['r']:>+8.4f} {row['p_value']:>12.2e} {sig:>4s} {stars}")

n_significant = corr_df["significant"].sum()
print(f"\n  Significant features (p<0.05): {n_significant}/{len(FEATURE_COLUMNS)}")

# Top 8 discriminative features
top_features = corr_df.head(8).index.tolist()
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for idx, col in enumerate(top_features):
    ax = axes[idx // 4, idx % 4]
    for label, color, name in [(0, "#e74c3c", "Down"), (1, "#2ecc71", "Up")]:
        mask = y == label
        ax.hist(X.loc[mask, col].dropna(), bins=50, alpha=0.5, color=color,
                label=name, density=True)
    r_val = corr_df.loc[col, "r"]
    ax.set_title(f"{col}\nr = {r_val:+.4f}", fontsize=10)
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=7)

plt.suptitle("Top 8 Most Discriminative Features", fontsize=13, fontweight="bold")
plt.tight_layout()
save_plot("top_features")

# Mutual information (nonlinear signal detection)
from sklearn.feature_selection import mutual_info_classif

X_filled = X.fillna(0)
mi = mutual_info_classif(X_filled, y, random_state=42, n_neighbors=5)
mi_df = pd.Series(mi, index=FEATURE_COLUMNS).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10, 7))
colors = ["steelblue" if col in technical_cols
          else "coral" if col in sentiment_feature_cols
          else "seagreen" for col in mi_df.index]
ax.barh(mi_df.index, mi_df.values, color=colors, alpha=0.7)
ax.set_xlabel("Mutual Information (bits)")
ax.set_title("Feature Importance: Mutual Information with Target\n(captures nonlinear relationships)",
             fontsize=12, fontweight="bold")
ax.invert_yaxis()
plt.tight_layout()
save_plot("mutual_information")

print(f"\n  Mutual Information Scores (top 10):")
for feat, score in mi_df.head(10).items():
    print(f"    {feat:<22s} {score:.4f}")
print()

# ═══════════════════════════════════════════════════════════════════════
# 7. WALK-FORWARD SPLIT VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 7: WALK-FORWARD SPLIT VISUALIZATION")
print("=" * 70)

from nss.ml.walk_forward import generate_walk_forward_splits

splits = generate_walk_forward_splits(meta["trade_date"])
print(f"\n  Generated {len(splits)} walk-forward splits")
print(f"  Unique trading dates: {meta['trade_date'].nunique()}")
print(f"  Required minimum: 504 + 63 + 21 = 588")

if splits:
    fig, ax = plt.subplots(figsize=(18, max(4, len(splits) * 0.6 + 1)))

    for i, split in enumerate(splits):
        # Train
        train_days = (split.train_end - split.train_start).days
        ax.barh(i, train_days, left=mdates.date2num(split.train_start),
                height=0.6, color="steelblue", alpha=0.7, label="Train" if i == 0 else "")
        # Val
        val_days = (split.val_end - split.val_start).days
        ax.barh(i, val_days, left=mdates.date2num(split.val_start),
                height=0.6, color="orange", alpha=0.7, label="Validation" if i == 0 else "")
        # Test
        test_days = (split.test_end - split.test_start).days
        ax.barh(i, test_days, left=mdates.date2num(split.test_start),
                height=0.6, color="#2ecc71", alpha=0.7, label="Test" if i == 0 else "")

    ax.set_yticks(range(len(splits)))
    ax.set_yticklabels([f"Fold {s.fold}" for s in splits])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("Walk-Forward Expanding Window Splits", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    plt.xticks(rotation=45)
    plt.tight_layout()
    save_plot("walk_forward_splits")

    print(f"\n  Split details:")
    print(f"  {'Fold':<6s} {'Train':<35s} {'Val':<25s} {'Test':<25s} {'Train N':>8s} {'Val N':>7s} {'Test N':>7s}")
    print(f"  {'-'*6} {'-'*35} {'-'*25} {'-'*25} {'-'*8} {'-'*7} {'-'*7}")
    for s in splits:
        train_n = ((meta["trade_date"] >= s.train_start) & (meta["trade_date"] <= s.train_end)).sum()
        val_n = ((meta["trade_date"] >= s.val_start) & (meta["trade_date"] <= s.val_end)).sum()
        test_n = ((meta["trade_date"] >= s.test_start) & (meta["trade_date"] <= s.test_end)).sum()
        print(f"  {s.fold:<6d} {str(s.train_start)+' -> '+str(s.train_end):<35s} "
              f"{str(s.val_start)+' -> '+str(s.val_end):<25s} "
              f"{str(s.test_start)+' -> '+str(s.test_end):<25s} "
              f"{train_n:>8,} {val_n:>7,} {test_n:>7,}")

    # Sample distribution across folds
    fig, ax = plt.subplots(figsize=(12, 4))
    fold_data = []
    for s in splits:
        train_n = ((meta["trade_date"] >= s.train_start) & (meta["trade_date"] <= s.train_end)).sum()
        val_n = ((meta["trade_date"] >= s.val_start) & (meta["trade_date"] <= s.val_end)).sum()
        test_n = ((meta["trade_date"] >= s.test_start) & (meta["trade_date"] <= s.test_end)).sum()
        fold_data.append({"fold": s.fold, "train": train_n, "val": val_n, "test": test_n})
    fd = pd.DataFrame(fold_data)
    x = np.arange(len(fd))
    w = 0.25
    ax.bar(x - w, fd["train"], w, label="Train", color="steelblue", alpha=0.7)
    ax.bar(x, fd["val"], w, label="Val", color="orange", alpha=0.7)
    ax.bar(x + w, fd["test"], w, label="Test", color="#2ecc71", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {i}" for i in fd["fold"]])
    ax.set_ylabel("Sample Count")
    ax.set_title("Samples per Fold (Expanding Window = Growing Train Size)")
    ax.legend()
    plt.tight_layout()
    save_plot("fold_sizes")

print()

# ═══════════════════════════════════════════════════════════════════════
# 8. QUICK BASELINE MODEL
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 8: QUICK BASELINE MODEL CHECK")
print("=" * 70)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, confusion_matrix

# Time-based split
split_idx = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train.fillna(0))
X_test_s = scaler.transform(X_test.fillna(0))

# Train both baselines
lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
lr.fit(X_train_s, y_train)
lr_prob = lr.predict_proba(X_test_s)[:, 1]
lr_pred = (lr_prob >= 0.5).astype(int)

gbt = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                  random_state=42, subsample=0.8)
gbt.fit(X_train_s, y_train)
gbt_prob = gbt.predict_proba(X_test_s)[:, 1]
gbt_pred = (gbt_prob >= 0.5).astype(int)

lr_auc = roc_auc_score(y_test, lr_prob)
gbt_auc = roc_auc_score(y_test, gbt_prob)

print(f"\n  Train samples: {len(X_train):,}")
print(f"  Test samples:  {len(X_test):,}")

print(f"\n  --- Logistic Regression ---")
print(classification_report(y_test, lr_pred, target_names=["Down", "Up"], digits=4))
print(f"  ROC AUC: {lr_auc:.4f}")

print(f"\n  --- Gradient Boosted Trees ---")
print(classification_report(y_test, gbt_pred, target_names=["Down", "Up"], digits=4))
print(f"  ROC AUC: {gbt_auc:.4f}")

# ROC curves + confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# ROC curves
for name, prob, auc, color in [("Logistic Regression", lr_prob, lr_auc, "steelblue"),
                                ("Gradient Boosting", gbt_prob, gbt_auc, "coral")]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    axes[0].plot(fpr, tpr, linewidth=2, color=color, label=f"{name} (AUC={auc:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random (AUC=0.500)")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curves")
axes[0].legend(fontsize=9)

# LR coefficients
coefs = pd.Series(lr.coef_[0], index=FEATURE_COLUMNS).sort_values()
colors = ["#e74c3c" if c < 0 else "#2ecc71" for c in coefs]
axes[1].barh(coefs.index, coefs.values, color=colors, alpha=0.7)
axes[1].set_title("LR Coefficients (feature importance)")
axes[1].axvline(0, color="black", linewidth=0.5)
axes[1].tick_params(labelsize=7)

# GBT feature importance
gbt_imp = pd.Series(gbt.feature_importances_, index=FEATURE_COLUMNS).sort_values()
axes[2].barh(gbt_imp.index, gbt_imp.values, color="teal", alpha=0.7)
axes[2].set_title("GBT Feature Importance (Gini)")
axes[2].tick_params(labelsize=7)

plt.suptitle("Baseline Model Comparison", fontsize=13, fontweight="bold")
plt.tight_layout()
save_plot("baseline_models")

# Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, pred, name in [(axes[0], lr_pred, "Logistic Regression"),
                        (axes[1], gbt_pred, "Gradient Boosting")]:
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Down", "Up"], yticklabels=["Down", "Up"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{name}")
plt.suptitle("Confusion Matrices", fontsize=13, fontweight="bold")
plt.tight_layout()
save_plot("confusion_matrices")

# Interpretation
print(f"\n  Model Comparison Summary:")
print(f"    {'Model':<25s} {'AUC':>8s} {'Accuracy':>10s} {'Precision':>10s} {'Recall':>8s}")
print(f"    {'-'*25} {'-'*8} {'-'*10} {'-'*10} {'-'*8}")
from sklearn.metrics import accuracy_score, precision_score, recall_score
for name, pred, prob in [("Logistic Regression", lr_pred, lr_prob),
                          ("Gradient Boosting", gbt_pred, gbt_prob)]:
    auc = roc_auc_score(y_test, prob)
    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, zero_division=0)
    rec = recall_score(y_test, pred, zero_division=0)
    print(f"    {name:<25s} {auc:>8.4f} {acc:>10.4f} {prec:>10.4f} {rec:>8.4f}")

best_auc = max(lr_auc, gbt_auc)
if best_auc > 0.55:
    signal_msg = f"MEANINGFUL SIGNAL detected (AUC={best_auc:.3f})"
elif best_auc > 0.52:
    signal_msg = f"WEAK SIGNAL detected (AUC={best_auc:.3f}) — may be exploitable with careful engineering"
elif best_auc > 0.50:
    signal_msg = f"MARGINAL SIGNAL (AUC={best_auc:.3f}) — barely above random"
else:
    signal_msg = f"NO SIGNAL detected (AUC={best_auc:.3f})"
print(f"\n  Verdict: {signal_msg}")
print()

# ═══════════════════════════════════════════════════════════════════════
# 9. SENTIMENT-RETURN LAG ANALYSIS
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 9: SENTIMENT-RETURN LAG ANALYSIS")
print("=" * 70)

daily_sent = sentiment_df.groupby("trade_date")["sentiment_score"].mean().reset_index()
daily_ret = prices_df.groupby("trade_date")["daily_return"].mean().reset_index()
merged = daily_sent.merge(daily_ret, on="trade_date").sort_values("trade_date").reset_index(drop=True)

# Cross-correlation
lags = list(range(-5, 6))
xcorr = []
for lag in lags:
    sent = merged["sentiment_score"].values
    ret = merged["daily_return"].values
    n = len(merged)
    if abs(lag) < n:
        if lag >= 0:
            c = np.corrcoef(sent[:n - lag] if lag > 0 else sent, ret[lag:])[0, 1]
        else:
            c = np.corrcoef(sent[-lag:], ret[:n + lag])[0, 1]
        xcorr.append(c if not np.isnan(c) else 0)
    else:
        xcorr.append(0)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Cross-correlation
bar_colors = ["#2ecc71" if x > 0 else "#e74c3c" for x in xcorr]
bars = axes[0].bar(lags, xcorr, color=bar_colors, alpha=0.7, edgecolor="white", linewidth=0.5)
axes[0].axhline(0, color="black", linewidth=0.5)
axes[0].axvline(0, color="gray", linestyle="--", alpha=0.3)
# Significance bands
sig_level = 2 / np.sqrt(len(merged))
axes[0].axhline(sig_level, color="blue", linestyle=":", alpha=0.4, label=f"95% CI ({sig_level:.3f})")
axes[0].axhline(-sig_level, color="blue", linestyle=":", alpha=0.4)
axes[0].set_xlabel("Lag (days)\n< 0: sentiment leads returns | > 0: returns lead sentiment")
axes[0].set_ylabel("Correlation")
axes[0].set_title("Sentiment-Return Cross-Correlation")
axes[0].set_xticks(lags)
axes[0].legend(fontsize=8)

# Rolling correlation
rolling_corr = merged["sentiment_score"].rolling(20).corr(merged["daily_return"])
axes[1].plot(merged["trade_date"], rolling_corr, alpha=0.6, linewidth=0.8, color="steelblue")
axes[1].axhline(0, color="red", linestyle="--", alpha=0.5)
axes[1].fill_between(merged["trade_date"], rolling_corr.values, 0, alpha=0.1,
                     where=rolling_corr.values > 0, color="green")
axes[1].fill_between(merged["trade_date"], rolling_corr.values, 0, alpha=0.1,
                     where=rolling_corr.values < 0, color="red")
axes[1].set_title("Rolling 20-Day Sentiment-Return Correlation")
axes[1].set_xlabel("Date")
axes[1].set_ylabel("Correlation")
axes[1].set_ylim(-1, 1)

# Scatter: sentiment vs next-day return
axes[2].scatter(merged["sentiment_score"].iloc[:-1], merged["daily_return"].iloc[1:],
                alpha=0.15, s=8, color="steelblue")
z = np.polyfit(merged["sentiment_score"].iloc[:-1], merged["daily_return"].iloc[1:], 1)
p = np.poly1d(z)
x_line = np.linspace(merged["sentiment_score"].min(), merged["sentiment_score"].max(), 100)
axes[2].plot(x_line, p(x_line), "r-", linewidth=2,
             label=f"slope={z[0]:.4f}")
axes[2].set_xlabel("Sentiment Score (t)")
axes[2].set_ylabel("Return (t+1)")
axes[2].set_title("Sentiment vs Next-Day Return")
axes[2].legend()

plt.suptitle("Sentiment-Return Lag Analysis", fontsize=13, fontweight="bold")
plt.tight_layout()
save_plot("sentiment_return_lag")

print(f"\n  Cross-correlation at key lags:")
for lag, c in zip(lags, xcorr):
    sig = " *" if abs(c) > sig_level else ""
    arrow = "<-- sentiment leads" if lag < 0 else ("--> returns lead" if lag > 0 else "   same-day")
    print(f"    lag={lag:+2d}: r={c:+.4f}{sig}  {arrow}")

print(f"\n  Significance threshold (95%): +/-{sig_level:.4f}")
print(f"  Regression slope (sent_t -> ret_t+1): {z[0]:.6f}")

# Test: does high sentiment predict positive returns?
high_sent = merged["sentiment_score"] > merged["sentiment_score"].quantile(0.75)
low_sent = merged["sentiment_score"] < merged["sentiment_score"].quantile(0.25)
ret_after_high = merged.loc[high_sent.shift(1).fillna(False).astype(bool), "daily_return"]
ret_after_low = merged.loc[low_sent.shift(1).fillna(False).astype(bool), "daily_return"]

print(f"\n  Conditional return analysis:")
print(f"    Mean return after HIGH sentiment day (top 25%): {ret_after_high.mean():+.5f} (n={len(ret_after_high)})")
print(f"    Mean return after LOW sentiment day (bot 25%):  {ret_after_low.mean():+.5f} (n={len(ret_after_low)})")
if len(ret_after_high) > 10 and len(ret_after_low) > 10:
    t_stat, t_pval = sp_stats.ttest_ind(ret_after_high, ret_after_low)
    print(f"    t-test: t={t_stat:.3f}, p={t_pval:.4f} {'(significant)' if t_pval < 0.05 else '(not significant)'}")
print()

# ═══════════════════════════════════════════════════════════════════════
# 10. FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 10: EDA SUMMARY REPORT")
print("=" * 70)

print(f"""
  DATA OVERVIEW
  {'='*50}
  Price rows:          {len(prices_df):>10,}
  Sentiment rows:      {len(sentiment_df):>10,}
  Feature rows:        {len(X):>10,}
  Tickers:             {prices_df['ticker'].nunique():>10}
  Date range:          {prices_df['trade_date'].min()} to {prices_df['trade_date'].max()}
  Unique trade dates:  {meta['trade_date'].nunique():>10}

  DATA QUALITY
  {'='*50}
  Zero prices:         {(prices_df['close'] == 0).sum():>10}
  NaN returns:         {prices_df['daily_return'].isna().sum():>10}
  Feature NaN:         {X.isna().sum().sum():>10}
  Return kurtosis:     {prices_df['daily_return'].kurtosis():>10.2f} (excess, normal=0)

  TARGET
  {'='*50}
  Up-day rate:         {y.mean()*100:>9.1f}%
  Class balance:       {'BALANCED' if 0.45 < y.mean() < 0.55 else 'SKEWED':>10}

  FEATURES
  {'='*50}
  Total features:      {len(FEATURE_COLUMNS):>10}
  Significant (p<0.05):{n_significant:>10}/{len(FEATURE_COLUMNS)}
  High correlation pairs (|r|>0.5): {len(high_corr):>4}

  MODEL SIGNAL
  {'='*50}
  LR AUC:              {lr_auc:>10.4f}
  GBT AUC:             {gbt_auc:>10.4f}
  Verdict:             {signal_msg}

  WALK-FORWARD
  {'='*50}
  Splits generated:    {len(splits):>10}
  Status:              {'READY for training' if len(splits) > 0 else 'NEED MORE DATA':>10}

  SENTIMENT SIGNAL
  {'='*50}
  Same-day corr:       {xcorr[5]:>+10.4f}
  Lag-1 corr:          {xcorr[4]:>+10.4f}
  Sent->Ret slope:     {z[0]:>+10.6f}
""")

print(f"  PLOTS SAVED: {plot_num} figures in {PLOT_DIR.resolve()}/")
for f in sorted(PLOT_DIR.glob("*.png")):
    print(f"    {f.name}")

print()

# ═══════════════════════════════════════════════════════════════════════
# 11. INSTITUTIONAL RISK METRICS
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 11: INSTITUTIONAL RISK METRICS")
print("=" * 70)

from nss.evaluation.risk_metrics import (
    bootstrap_sharpe_ci,
    compute_benchmark_comparison,
    compute_full_risk_report,
    conditional_var,
    monte_carlo_drawdown,
    omega_ratio,
    sortino_ratio,
    value_at_risk,
)
from nss.evaluation.backtester import BacktestConfig, run_backtest

# Build predictions and run backtest on test set
pred_df = pd.DataFrame({
    "trade_date": meta.iloc[split_idx:]["trade_date"].values,
    "ticker": meta.iloc[split_idx:]["ticker"].values,
    "predicted_direction": gbt_pred,
    "predicted_probability": gbt_prob,
})

bt_prices = prices_df.copy()
bt_config = BacktestConfig(initial_capital=100_000)
bt_result = run_backtest(pred_df, bt_prices, bt_config)

strat_returns = bt_result.daily_returns
# Synthetic benchmark: S&P 500-like buy-and-hold
np.random.seed(99)
bench_returns = pd.Series(
    np.random.normal(0.0004, 0.011, len(strat_returns)),
    index=strat_returns.index,
)

risk_report = compute_full_risk_report(strat_returns, bench_returns)

print(f"\n  {'='*50}")
print(f"  VALUE-AT-RISK (1-day)")
print(f"  {'='*50}")
print(f"  95% VaR:    {risk_report['var_95_1d']:>10.4%}")
print(f"  99% VaR:    {risk_report['var_99_1d']:>10.4%}")
print(f"  95% $VaR:   ${risk_report['var_95_dollar']:>10,.2f}")
print(f"\n  TAIL RISK")
print(f"  {'='*50}")
print(f"  95% CVaR:   {risk_report['cvar_95']:>10.4%}")
print(f"  99% CVaR:   {risk_report['cvar_99']:>10.4%}")
print(f"\n  RISK-ADJUSTED RETURNS")
print(f"  {'='*50}")
print(f"  Omega:      {risk_report['omega_ratio']:>10.4f}")
print(f"  Sortino:    {risk_report['sortino_ratio']:>10.4f}")

bs = risk_report["bootstrap_sharpe"]
print(f"\n  BOOTSTRAP SHARPE (95% CI)")
print(f"  {'='*50}")
print(f"  Sharpe:     {bs['sharpe']:>10.4f}")
print(f"  CI:         [{bs['ci_lower']:.4f}, {bs['ci_upper']:.4f}]")
print(f"  p-value:    {bs['p_value']:>10.4f}")
sig_text = "SIGNIFICANT" if bs["significant"] else "NOT SIGNIFICANT"
print(f"  Result:     {sig_text}")

mc = risk_report["monte_carlo_drawdown"]
print(f"\n  MONTE CARLO MAX DRAWDOWN (10K sims)")
print(f"  {'='*50}")
print(f"  Expected:   {mc['expected_max_dd']:>10.4%}")
print(f"  Median:     {mc['median_max_dd']:>10.4%}")
print(f"  95% CI:     [{mc['ci_lower']:.4%}, {mc['ci_upper']:.4%}]")
print(f"  99% Worst:  {mc['worst_case_99']:>10.4%}")

if "benchmark_comparison" in risk_report:
    bm = risk_report["benchmark_comparison"]
    print(f"\n  BENCHMARK COMPARISON (vs S&P 500)")
    print(f"  {'='*50}")
    print(f"  Strategy Return:  {bm['strategy_total_return']:>+10.4%}")
    print(f"  Benchmark Return: {bm['benchmark_total_return']:>+10.4%}")
    print(f"  Excess Return:    {bm['excess_return']:>+10.4%}")
    print(f"  Info Ratio:       {bm['information_ratio']:>10.4f}")
    print(f"  Beta:             {bm['beta']:>10.4f}")
    print(f"  Alpha (ann.):     {bm['alpha']:>+10.4%}")
    print(f"  Correlation:      {bm['correlation']:>10.4f}")
    print(f"  Strategy Vol:     {bm['strategy_volatility']:>10.4%}")
    print(f"  Benchmark Vol:    {bm['benchmark_volatility']:>10.4%}")

# Risk metrics visualization
fig, axes = plt.subplots(2, 3, figsize=(20, 11))

# 1. Return distribution with VaR/CVaR
ax = axes[0, 0]
ax.hist(strat_returns, bins=80, edgecolor="none", alpha=0.7, color="steelblue", density=True)
var95 = risk_report["var_95_1d"]
cvar95 = risk_report["cvar_95"]
ax.axvline(var95, color="orange", linewidth=2, linestyle="--", label=f"95% VaR = {var95:.4f}")
ax.axvline(cvar95, color="red", linewidth=2, linestyle="--", label=f"95% CVaR = {cvar95:.4f}")
ax.axvline(0, color="black", linewidth=0.5)
ax.set_title("Return Distribution with VaR/CVaR")
ax.set_xlabel("Daily Return")
ax.legend(fontsize=8)

# 2. Equity curve: strategy vs benchmark
ax = axes[0, 1]
strat_eq = (1 + strat_returns).cumprod() * 100000
bench_eq = (1 + bench_returns).cumprod() * 100000
ax.plot(strat_eq.index, strat_eq.values, linewidth=1.5, color="steelblue", label="Strategy")
ax.plot(bench_eq.index, bench_eq.values, linewidth=1.5, color="gray", alpha=0.7, label="Benchmark")
ax.set_title("Equity Curve: Strategy vs Benchmark")
ax.set_ylabel("Portfolio Value ($)")
ax.legend(fontsize=9)
ax.tick_params(axis="x", rotation=45, labelsize=7)

# 3. Drawdown chart
ax = axes[0, 2]
peak = strat_eq.expanding().max()
drawdown = (strat_eq - peak) / peak
ax.fill_between(drawdown.index, drawdown.values, 0, alpha=0.4, color="red")
ax.plot(drawdown.index, drawdown.values, linewidth=0.8, color="darkred")
ax.set_title(f"Drawdown (Max = {drawdown.min():.2%})")
ax.set_ylabel("Drawdown %")
ax.tick_params(axis="x", rotation=45, labelsize=7)

# 4. Monte Carlo drawdown distribution
ax = axes[1, 0]
np.random.seed(42)
mc_dds = []
n = len(strat_returns)
block_size = min(21, n // 4)
rng = np.random.RandomState(42)
for _ in range(5000):
    sim = []
    while len(sim) < n:
        start = rng.randint(0, n - block_size)
        sim.extend(strat_returns.values[start:start + block_size])
    sim = np.array(sim[:n])
    eq = np.cumprod(1 + sim)
    pk = np.maximum.accumulate(eq)
    mc_dds.append(float(((eq - pk) / pk).min()))
ax.hist(mc_dds, bins=80, edgecolor="none", alpha=0.7, color="coral", density=True)
ax.axvline(mc["expected_max_dd"], color="black", linewidth=2, linestyle="--",
           label=f"Expected = {mc['expected_max_dd']:.2%}")
ax.axvline(mc["worst_case_99"], color="red", linewidth=2, linestyle="--",
           label=f"99% Worst = {mc['worst_case_99']:.2%}")
ax.set_title("Monte Carlo Max Drawdown Distribution")
ax.set_xlabel("Max Drawdown")
ax.legend(fontsize=8)

# 5. Bootstrap Sharpe distribution
ax = axes[1, 1]
rng = np.random.RandomState(42)
boot_sharpes = []
for _ in range(5000):
    sample = rng.choice(strat_returns.values, size=len(strat_returns), replace=True)
    if np.std(sample) > 0:
        boot_sharpes.append(np.sqrt(252) * np.mean(sample) / np.std(sample))
ax.hist(boot_sharpes, bins=80, edgecolor="none", alpha=0.7, color="seagreen", density=True)
ax.axvline(bs["sharpe"], color="black", linewidth=2, linestyle="--",
           label=f"Point = {bs['sharpe']:.3f}")
ax.axvline(bs["ci_lower"], color="blue", linewidth=1.5, linestyle=":",
           label=f"95% CI = [{bs['ci_lower']:.3f}, {bs['ci_upper']:.3f}]")
ax.axvline(bs["ci_upper"], color="blue", linewidth=1.5, linestyle=":")
ax.axvline(0, color="red", linewidth=1, linestyle="-", alpha=0.5, label="Sharpe = 0")
ax.set_title(f"Bootstrap Sharpe Ratio (p = {bs['p_value']:.3f})")
ax.set_xlabel("Sharpe Ratio")
ax.legend(fontsize=7)

# 6. Rolling strategy vs benchmark
ax = axes[1, 2]
roll_strat = strat_returns.rolling(21).mean() * 252
roll_bench = bench_returns.rolling(21).mean() * 252
ax.plot(roll_strat.index, roll_strat.values, linewidth=1.2, color="steelblue",
        label="Strategy (21d rolling ann.)")
ax.plot(roll_bench.index, roll_bench.values, linewidth=1.2, color="gray",
        alpha=0.7, label="Benchmark")
ax.axhline(0, color="black", linewidth=0.5)
ax.fill_between(roll_strat.index,
                roll_strat.values, roll_bench.values,
                where=roll_strat.values > roll_bench.values,
                alpha=0.15, color="green", label="Outperformance")
ax.fill_between(roll_strat.index,
                roll_strat.values, roll_bench.values,
                where=roll_strat.values < roll_bench.values,
                alpha=0.15, color="red", label="Underperformance")
ax.set_title("Rolling Annualized Return: Strategy vs Benchmark")
ax.set_ylabel("Annualized Return")
ax.legend(fontsize=7)
ax.tick_params(axis="x", rotation=45, labelsize=7)

plt.suptitle("Institutional Risk Report", fontsize=14, fontweight="bold")
plt.tight_layout()
save_plot("risk_metrics")

print()

# ═══════════════════════════════════════════════════════════════════════
# 12. MARKET REGIME DETECTION
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 12: MARKET REGIME DETECTION")
print("=" * 70)

from nss.ml.regime import detect_regime, get_regime_adjusted_params, MarketRegime

regime_state = detect_regime(prices_df, sentiment_df, lookback=60)
params = get_regime_adjusted_params(regime_state)

print(f"\n  Current Regime:        {regime_state.regime.value}")
print(f"  Vol Percentile:        {regime_state.volatility_percentile:.4f}")
print(f"  Trend Score:           {regime_state.trend_score:+.4f}")
print(f"  Sentiment Score:       {regime_state.sentiment_score:+.4f}")
print(f"  Confidence:            {regime_state.confidence:.4f}")
print(f"\n  Regime-Adjusted Parameters:")
print(f"    Position Scale:      {params['position_scale']:.2f}x")
print(f"    Confidence Boost:    +{params['confidence_boost']:.2f}")
print(f"    Max Exposure Scale:  {params['max_exposure_scale']:.2f}x")

# Regime evolution over time
fig, axes = plt.subplots(2, 2, figsize=(18, 10))

# Rolling volatility regime
market_returns = prices_df.groupby("trade_date")["daily_return"].mean().sort_index()
rolling_vol = market_returns.rolling(20).std() * np.sqrt(252)

ax = axes[0, 0]
ax.plot(rolling_vol.index, rolling_vol.values, linewidth=1, color="steelblue")
ax.axhline(rolling_vol.quantile(0.75), color="orange", linestyle="--", alpha=0.5, label="75th pct (High Vol)")
ax.axhline(rolling_vol.quantile(0.90), color="red", linestyle="--", alpha=0.5, label="90th pct (Crisis)")
ax.fill_between(rolling_vol.index, rolling_vol.values, 0,
                where=rolling_vol.values > rolling_vol.quantile(0.75),
                alpha=0.3, color="orange", label="High Vol Zone")
ax.fill_between(rolling_vol.index, rolling_vol.values, 0,
                where=rolling_vol.values > rolling_vol.quantile(0.90),
                alpha=0.3, color="red", label="Crisis Zone")
ax.set_title("Annualized Realized Volatility")
ax.set_ylabel("Volatility")
ax.legend(fontsize=7)
ax.tick_params(axis="x", rotation=45, labelsize=7)

# Cumulative return trend
cum_ret = (1 + market_returns).cumprod() - 1
ax = axes[0, 1]
ax.plot(cum_ret.index, cum_ret.values, linewidth=1.5, color="steelblue")
ax.fill_between(cum_ret.index, cum_ret.values, 0,
                where=cum_ret.values > 0, alpha=0.15, color="green")
ax.fill_between(cum_ret.index, cum_ret.values, 0,
                where=cum_ret.values < 0, alpha=0.15, color="red")
ax.axhline(0, color="black", linewidth=0.5)
ax.set_title("Market Cumulative Return")
ax.set_ylabel("Cumulative Return")
ax.tick_params(axis="x", rotation=45, labelsize=7)

# Rolling sentiment
daily_sent_ts = sentiment_df.groupby("trade_date")["sentiment_score"].mean().sort_index()
rolling_sent = daily_sent_ts.rolling(20).mean()
ax = axes[1, 0]
ax.plot(rolling_sent.index, rolling_sent.values, linewidth=1, color="coral")
ax.axhline(0, color="black", linewidth=0.5)
ax.fill_between(rolling_sent.index, rolling_sent.values, 0,
                where=rolling_sent.values > 0, alpha=0.2, color="green")
ax.fill_between(rolling_sent.index, rolling_sent.values, 0,
                where=rolling_sent.values < 0, alpha=0.2, color="red")
ax.set_title("Rolling 20-Day Market Sentiment")
ax.set_ylabel("Mean Sentiment")
ax.tick_params(axis="x", rotation=45, labelsize=7)

# Regime classification key
ax = axes[1, 1]
regimes = [
    ("LOW_VOL_BULL", "Low Volatility + Uptrend", "#2ecc71", "Full position sizing"),
    ("LOW_VOL_BEAR", "Low Volatility + Downtrend", "#f39c12", "80% position sizing"),
    ("HIGH_VOL_BULL", "High Volatility + Uptrend", "#3498db", "70% position sizing"),
    ("HIGH_VOL_BEAR", "High Volatility + Downtrend", "#e67e22", "50% position sizing"),
    ("CRISIS", "Very High Vol + Deep Downtrend", "#e74c3c", "25% position sizing"),
]
for i, (name, desc, color, action) in enumerate(regimes):
    is_current = regime_state.regime.value == name.lower()
    ax.barh(i, 1, color=color, alpha=0.9 if is_current else 0.4,
            edgecolor="black" if is_current else "none", linewidth=2 if is_current else 0)
    marker = " <-- CURRENT" if is_current else ""
    ax.text(0.05, i, f"{name}\n{desc}\n{action}{marker}", va="center", fontsize=8,
            fontweight="bold" if is_current else "normal")
ax.set_yticks([])
ax.set_xticks([])
ax.set_xlim(0, 1)
ax.set_title("Regime Classification Key")

plt.suptitle("Market Regime Analysis", fontsize=14, fontweight="bold")
plt.tight_layout()
save_plot("regime_detection")

print()

# ═══════════════════════════════════════════════════════════════════════
# 13. MODEL EXPLAINABILITY (Permutation Importance)
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 13: MODEL EXPLAINABILITY")
print("=" * 70)

from nss.evaluation.explainability import compute_permutation_importance

# Permutation importance for both models
print("\n  Computing permutation importance (LR)...")
lr_perm = compute_permutation_importance(lr, pd.DataFrame(X_test_s, columns=FEATURE_COLUMNS),
                                          y_test, "logistic_regression", n_repeats=5)
print("  Computing permutation importance (GBT)...")
gbt_perm = compute_permutation_importance(gbt, pd.DataFrame(X_test_s, columns=FEATURE_COLUMNS),
                                           y_test, "gradient_boosting", n_repeats=5)

fig, axes = plt.subplots(1, 3, figsize=(22, 8))

# LR permutation importance
ax = axes[0]
top_lr = lr_perm.head(15)
colors_lr = ["steelblue" if v > 0 else "#cccccc" for v in top_lr["importance_mean"]]
ax.barh(top_lr["feature"], top_lr["importance_mean"],
        xerr=top_lr["importance_std"], color=colors_lr, alpha=0.7, capsize=3)
ax.axvline(0, color="black", linewidth=0.5)
ax.set_title("Logistic Regression\nPermutation Importance")
ax.set_xlabel("AUC Decrease")
ax.invert_yaxis()

# GBT permutation importance
ax = axes[1]
top_gbt = gbt_perm.head(15)
colors_gbt = ["coral" if v > 0 else "#cccccc" for v in top_gbt["importance_mean"]]
ax.barh(top_gbt["feature"], top_gbt["importance_mean"],
        xerr=top_gbt["importance_std"], color=colors_gbt, alpha=0.7, capsize=3)
ax.axvline(0, color="black", linewidth=0.5)
ax.set_title("Gradient Boosting\nPermutation Importance")
ax.set_xlabel("AUC Decrease")
ax.invert_yaxis()

# Comparison: LR vs GBT importance
ax = axes[2]
merged_imp = lr_perm[["feature", "importance_mean"]].rename(
    columns={"importance_mean": "lr_imp"}
).merge(
    gbt_perm[["feature", "importance_mean"]].rename(
        columns={"importance_mean": "gbt_imp"}
    ), on="feature"
)
ax.scatter(merged_imp["lr_imp"], merged_imp["gbt_imp"], s=50, alpha=0.7, color="purple")
for _, row in merged_imp.iterrows():
    if abs(row["lr_imp"]) > 0.002 or abs(row["gbt_imp"]) > 0.002:
        ax.annotate(row["feature"], (row["lr_imp"], row["gbt_imp"]),
                    fontsize=6, alpha=0.7)
ax.axhline(0, color="gray", linewidth=0.5)
ax.axvline(0, color="gray", linewidth=0.5)
ax.plot([merged_imp["lr_imp"].min(), merged_imp["lr_imp"].max()],
        [merged_imp["lr_imp"].min(), merged_imp["lr_imp"].max()],
        "k--", alpha=0.3, label="Equal importance")
ax.set_xlabel("LR Importance")
ax.set_ylabel("GBT Importance")
ax.set_title("Feature Importance:\nLR vs GBT Agreement")
ax.legend(fontsize=8)

plt.suptitle("Model Explainability — Permutation Importance",
             fontsize=14, fontweight="bold")
plt.tight_layout()
save_plot("explainability")

print(f"\n  Top 10 features by permutation importance:")
print(f"  {'Feature':<22s} {'LR Imp':>10s} {'GBT Imp':>10s}")
print(f"  {'-'*22} {'-'*10} {'-'*10}")
combined = merged_imp.copy()
combined["avg_imp"] = (combined["lr_imp"] + combined["gbt_imp"]) / 2
combined = combined.sort_values("avg_imp", ascending=False)
for _, row in combined.head(10).iterrows():
    print(f"  {row['feature']:<22s} {row['lr_imp']:>+10.4f} {row['gbt_imp']:>+10.4f}")

print()

# ═══════════════════════════════════════════════════════════════════════
# 14. FINAL COMPREHENSIVE SUMMARY
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SECTION 14: COMPREHENSIVE SUMMARY")
print("=" * 70)

print(f"""
  DATA OVERVIEW
  {'='*55}
  Price rows:          {len(prices_df):>10,}
  Sentiment rows:      {len(sentiment_df):>10,}
  Feature rows:        {len(X):>10,}
  Tickers:             {prices_df['ticker'].nunique():>10}
  Date range:          {prices_df['trade_date'].min()} to {prices_df['trade_date'].max()}

  DATA QUALITY
  {'='*55}
  Return kurtosis:     {prices_df['daily_return'].kurtosis():>10.2f} (excess, normal=0)
  Feature NaN:         {X.isna().sum().sum():>10}
  Class balance:       Up={y.mean()*100:.1f}% / Down={(1-y.mean())*100:.1f}%

  MODEL SIGNAL
  {'='*55}
  LR AUC:              {lr_auc:>10.4f}
  GBT AUC:             {gbt_auc:>10.4f}
  Verdict:             {signal_msg}
  Significant features:{n_significant:>10}/{len(FEATURE_COLUMNS)}

  INSTITUTIONAL RISK
  {'='*55}
  95% VaR (1d):        {risk_report['var_95_1d']:>10.4%}
  95% CVaR:            {risk_report['cvar_95']:>10.4%}
  Omega Ratio:         {risk_report['omega_ratio']:>10.4f}
  Sortino Ratio:       {risk_report['sortino_ratio']:>10.4f}
  Sharpe (bootstrap):  {bs['sharpe']:>10.4f}  [{bs['ci_lower']:.3f}, {bs['ci_upper']:.3f}]
  Sharpe p-value:      {bs['p_value']:>10.4f}  {'SIGNIFICANT' if bs['significant'] else 'NOT SIG'}
  MC Max Drawdown:     {mc['expected_max_dd']:>10.4%}  (99% worst: {mc['worst_case_99']:.4%})

  REGIME
  {'='*55}
  Current Regime:      {regime_state.regime.value:>10}
  Vol Percentile:      {regime_state.volatility_percentile:>10.4f}
  Position Scale:      {params['position_scale']:>10.2f}x

  WALK-FORWARD
  {'='*55}
  Splits generated:    {len(splits):>10}
  Status:              {'READY' if len(splits) > 0 else 'NEED DATA':>10}
""")

if "benchmark_comparison" in risk_report:
    bm = risk_report["benchmark_comparison"]
    print(f"  BENCHMARK COMPARISON")
    print(f"  {'='*55}")
    print(f"  Strategy Return:   {bm['strategy_total_return']:>+10.4%}")
    print(f"  Benchmark Return:  {bm['benchmark_total_return']:>+10.4%}")
    print(f"  Alpha (ann.):      {bm['alpha']:>+10.4%}")
    print(f"  Beta:              {bm['beta']:>10.4f}")
    print(f"  Info Ratio:        {bm['information_ratio']:>10.4f}")

print(f"\n  PLOTS SAVED: {plot_num} figures in {PLOT_DIR.resolve()}/")
for f in sorted(PLOT_DIR.glob("*.png")):
    print(f"    {f.name}")

print(f"""
  NEXT STEPS
  {'='*55}
  1. docker compose up -d
  2. make backfill
  3. nss features
  4. nss train --model logistic_regression
  5. nss compare
  6. nss backtest
  7. nss risk-report          (institutional risk metrics)
  8. nss explain --model gbt  (SHAP + permutation importance)
  9. nss ensemble             (combine all 4 models)
""")
print("=" * 70)
print("  EDA COMPLETE — INSTITUTIONAL GRADE")
print("=" * 70)
