# -*- coding: utf-8 -*-
# 02_analysis.py
# Exported from the Colab notebook of the same name (notebooks/02_analysis.ipynb).
# Text cells are kept as comments. "# %%" marks the start of each notebook cell.

# %% [markdown]
# # Notebook 02: Portfolio analysis (buy-and-hold)
#
# **Capstone:** Analysing the Effects of Global Economic Events on Portfolio Performance
#
# **The question.** Two portfolios each start with USD 10 million on the first trading day of 2021. Portfolio A holds one company from each of ten sectors. Portfolio B holds ten technology companies. Each puts USD 1 million into every stock, and then **nothing is traded** (buy-and-hold). How did the two behave through war, tariff and energy shocks, and through the long AI boom?
#
# **What this notebook does**
#
# 1. Loads the frozen data from notebook 01 and checks it has not changed.
# 2. Builds the two buy-and-hold portfolios.
# 3. Describes return and risk.
# 4. Measures each shock with an event study.
# 5. Tests the main hypothesis about the long AI boom.
# 6. Checks whether stocks move together more during shocks.
# 7. Tries to flag bad weeks in advance with a small machine-learning model.
# 8. Tests whether better starting weights would have helped.
# 9. Saves every table to one Excel file, plus the charts, in `capstone_results.zip`.
#
# **How to run it:** Runtime > Run all. When asked, upload `capstone_data_snapshot.zip` from notebook 01. It produces `capstone_results.zip`.
#
# **How to read the results.** The two portfolios are case studies chosen with hindsight. Portfolio B differs from A in two ways at once: it is concentrated and it is technology. The study cannot separate the two. Every finding is an association for these two baskets. It is not proof that an event caused a move, and it is not a statement about diversification in general.

# %% [markdown]
# ## 0. Settings
#
# Every rule used later is fixed here, before any result is seen: the event dates, the windows, the thresholds and the verdict rules.

# %%
import hashlib
import json
import os
import warnings
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
SEED = 42
START_VALUE = 10_000_000.0
TRADING_DAYS = 252

ZIP_NAME = "capstone_data_snapshot.zip"
DATA_DIR = "capstone_data"
OUT_DIR = "capstone_results"
os.makedirs(OUT_DIR, exist_ok=True)

STUDY_START = "2021-01-01"
STUDY_END = "2026-11-30"

PORTFOLIO_A = ["MSFT", "JPM", "JNJ", "PG", "XOM", "CAT", "AMZN", "NEE", "VZ", "LIN"]
PORTFOLIO_B = ["NVDA", "AAPL", "AVGO", "AMD", "INTC", "ORCL", "CRM", "ADBE", "TSM", "ASML"]
STOCKS = PORTFOLIO_A + PORTFOLIO_B

# Shocks: the first US trading session that could react.
SHOCKS = {
    "Russia-Ukraine invasion": "2022-02-24",
    "Israel-Hamas war": "2023-10-09",
    "US Liberation Day tariffs": "2025-04-03",
    "Strait of Hormuz crisis": "2026-03-02",
}
SHOCK_SHORT = {
    "Russia-Ukraine invasion": "ukraine",
    "Israel-Hamas war": "israel_hamas",
    "US Liberation Day tariffs": "tariffs",
    "Strait of Hormuz crisis": "hormuz",
}

# Regimes (long periods, not single days).
BOOM_START = pd.Timestamp("2022-11-30")          # the long AI boom: from the ChatGPT launch
BOOM_START_SENSITIVITY = pd.Timestamp("2023-05-24")
RATE_HIKES = (pd.Timestamp("2022-03-16"), pd.Timestamp("2023-07-31"))

# Event study windows, in trading days relative to the shock day (day 0).
EST_START, EST_END = 120, 11      # the market model is fitted on days -120 to -11
PRIMARY_WINDOW = (0, 5)           # the one window that is tested
LONG_WINDOW = (0, 20)             # described only
PLACEBO_GAP = 25                  # placebo windows stay this many days away from any shock

# Machine learning and weights.
TRAIN_END = pd.Timestamp("2023-12-31")
STRESS_QUANTILE = 0.15            # a "stress week" is in the worst 15% of training weeks
WEIGHT_MIN, WEIGHT_MAX = 0.02, 0.20
ALPHA = 0.05                      # significance level

RESULTS = {}                      # every table that goes into the Excel file
KEY = {}                          # key numbers for the report
VERDICTS = {}                     # one verdict per hypothesis, filled in as the notebook runs

# %% [markdown]
# ## 1. Load the frozen data
#
# The zip from notebook 01 carries a checksum for each file. If a file changed after the download, this cell stops.

# %%
if not os.path.exists(ZIP_NAME):
    try:
        from google.colab import files as colab_files
        print("Choose capstone_data_snapshot.zip from your computer.")
        uploaded = colab_files.upload()
        for name in uploaded:
            if name.lower().endswith(".zip") and name != ZIP_NAME:
                os.rename(name, ZIP_NAME)
    except ImportError:
        pass
assert os.path.exists(ZIP_NAME), "Put capstone_data_snapshot.zip next to this notebook and run again."

with zipfile.ZipFile(ZIP_NAME) as archive:
    archive.extractall(DATA_DIR)
with open(os.path.join(DATA_DIR, "manifest.json")) as handle:
    MANIFEST = json.load(handle)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


for name, info in MANIFEST["files"].items():
    actual = sha256_of(os.path.join(DATA_DIR, name))
    assert actual == info["sha256"], "File %s does not match its checksum. Download the data again." % name
print("Checksums match for", len(MANIFEST["files"]), "files. Snapshot created", MANIFEST["created_utc"])
for w in MANIFEST.get("warnings", []):
    print("  data warning:", w)


def read_table(name):
    table = pd.read_csv(os.path.join(DATA_DIR, name), index_col=0, parse_dates=True)
    return table.sort_index()


stocks_raw = read_table("stocks_adj_close.csv")
market_raw = read_table("market_adj_close.csv")
market_close_raw = read_table("market_close.csv")

missing = [t for t in STOCKS if t not in stocks_raw.columns]
assert not missing, "Stocks missing from the data: %s" % missing

# Prices for the study period. Short gaps (up to 5 days) are filled with the last known price.
prices = stocks_raw.loc[STUDY_START:STUDY_END, STOCKS].dropna(how="all").ffill(limit=5)
assert not prices.isna().any().any(), "Some stock has no price at the start of the study or a long gap."
IDX = prices.index
print("Study period:", IDX[0].date(), "to", IDX[-1].date(), "|", len(IDX), "trading days")


def on_calendar(series):
    """Put a market series on the stock trading calendar, carrying the last known value forward."""
    return series.dropna().reindex(IDX, method="ffill")


def coverage(table, column):
    """Share of trading days that have a value, before any gap is filled."""
    if column not in table.columns:
        return 0.0
    return float(table[column].reindex(IDX).notna().mean())


# Benchmark: S&P 500 Total Return. SPY is used only if the index is missing or mostly missing.
bench_name = "^SP500TR"
if coverage(market_raw, bench_name) < 0.95 or pd.isna(market_raw[bench_name].reindex(IDX).iloc[0]):
    bench_name = "SPY"
benchmark_label = "S&P 500 total return" if bench_name == "^SP500TR" else "SPY (adjusted S&P 500 ETF)"

# Every market series must cover at least 95% of trading days before gaps are filled.
for label, table, column in [("benchmark", market_raw, bench_name), ("SPY", market_raw, "SPY"),
                             ("VIX", market_close_raw, "^VIX"), ("10-year yield", market_close_raw, "^TNX"),
                             ("oil", market_close_raw, "CL=F")]:
    assert coverage(table, column) >= 0.95, "Too many missing values in the %s series." % label

bench = on_calendar(market_raw[bench_name])
assert pd.notna(bench.iloc[0]) and bench.iloc[0] > 0, "The benchmark has no price on the first day."
spy = on_calendar(market_raw["SPY"])
vix = on_calendar(market_close_raw["^VIX"])
yield10 = on_calendar(market_close_raw["^TNX"])
oil = on_calendar(market_close_raw["CL=F"])

# Risk-free rate: the 3-month Treasury bill, as a simple daily rate.
if "risk_free_dtb3.csv" in MANIFEST["files"]:
    rf_annual = read_table("risk_free_dtb3.csv")["DTB3"]
    rf_name = "FRED DTB3"
else:
    rf_annual = market_close_raw["^IRX"]
    rf_name = "Yahoo ^IRX"
rf_daily = (on_calendar(rf_annual) / 100.0 / TRADING_DAYS).fillna(0.0)

# The benchmark and SPY should tell the same story.
bench_spy_corr = float(bench.pct_change(fill_method=None).corr(spy.pct_change(fill_method=None)))
print("Benchmark:", bench_name, "| daily correlation with SPY: %.4f" % bench_spy_corr, "| risk-free:", rf_name)
KEY["benchmark"] = bench_name
KEY["risk_free_source"] = rf_name
KEY["first_day"] = str(IDX[0].date())
KEY["last_day"] = str(IDX[-1].date())
KEY["trading_days"] = int(len(IDX))

# %% [markdown]
# ## 2. Build the two buy-and-hold portfolios
#
# On the first trading day, each portfolio buys USD 1 million of each of its ten stocks at that day's closing price. The number of shares never changes after that. The portfolio's value on any day is shares times price, added up.
#
# Prices are adjusted for dividends and splits, so dividends count as if they were reinvested in the same stock.
#
# Because nothing is traded, each stock's share of the portfolio drifts. A stock that rises a lot becomes a bigger part of the portfolio. Section 3 shows how far that drift went.

# %%
def build_buy_and_hold(tickers):
    shares = (START_VALUE / len(tickers)) / prices.loc[IDX[0], tickers]
    holdings = prices[tickers] * shares          # USD value of each holding, every day
    value = holdings.sum(axis=1)
    weights = holdings.div(value, axis=0)
    return value, weights


value_A, weights_A = build_buy_and_hold(PORTFOLIO_A)
value_B, weights_B = build_buy_and_hold(PORTFOLIO_B)
bench_value = START_VALUE * bench / bench.iloc[0]

# Checks.
assert len(set(STOCKS)) == 20
assert abs(value_A.iloc[0] - START_VALUE) < 0.01 and abs(value_B.iloc[0] - START_VALUE) < 0.01
assert np.allclose(weights_A.sum(axis=1), 1.0) and np.allclose(weights_B.sum(axis=1), 1.0)
assert np.allclose(weights_A.iloc[0], 0.10) and np.allclose(weights_B.iloc[0], 0.10)

# Daily simple returns.
R = pd.DataFrame({
    "A": value_A.pct_change(fill_method=None),
    "B": value_B.pct_change(fill_method=None),
    "MKT": bench.pct_change(fill_method=None),
}).dropna()
R["GAP"] = R["B"] - R["A"]
RF = rf_daily.reindex(R.index)
stock_ret = prices.pct_change(fill_method=None).reindex(R.index)

print("Day-one value: A = %.2f, B = %.2f" % (value_A.iloc[0], value_B.iloc[0]))
print("Final value:   A = %.0f, B = %.0f, benchmark = %.0f" % (value_A.iloc[-1], value_B.iloc[-1], bench_value.iloc[-1]))

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(value_A / 1e6, label="Portfolio A (ten sectors)")
ax.plot(value_B / 1e6, label="Portfolio B (technology)")
ax.plot(bench_value / 1e6, label=benchmark_label, linestyle="--", color="grey")
for name, date in SHOCKS.items():
    ax.axvline(pd.Timestamp(date), color="red", alpha=0.3)
ax.axvspan(BOOM_START, IDX[-1], color="orange", alpha=0.07)
ax.set_ylabel("USD million")
ax.set_title("Portfolio value, buy-and-hold from USD 10 million (red lines: shocks; shaded: long AI boom)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "chart_1_portfolio_value.png"), dpi=150)
plt.show()

# %% [markdown]
# ## 3. Return and risk
#
# - **Total return:** how much the portfolio grew over the whole period.
# - **Yearly growth rate (CAGR):** the steady yearly rate that gives the same total growth.
# - **Volatility:** how much daily returns swing, scaled to a year.
# - **Sharpe ratio:** return above the risk-free rate, per unit of volatility.
# - **Maximum drawdown:** the largest fall from a peak to a later low.
# - **Value at risk (95%):** on the worst 5% of days, the loss was at least this much.
# - **Beta:** how much the portfolio moves when the market moves 1%.

# %%
def max_drawdown(returns):
    wealth = (1.0 + returns).cumprod()
    peak = np.maximum(wealth.cummax(), 1.0)
    return float((wealth / peak - 1.0).min())


def risk_row(returns, market, rf):
    n = len(returns)
    total = float((1.0 + returns).prod() - 1.0)
    vol = float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))
    excess = returns - rf
    beta = float(np.cov(returns, market, ddof=1)[0, 1] / np.var(market, ddof=1))
    return {
        "total_return": total,
        "cagr": float((1.0 + total) ** (TRADING_DAYS / n) - 1.0),
        "volatility": vol,
        "sharpe": float(excess.mean() / returns.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "max_drawdown": max_drawdown(returns),
        "var_95_daily": float(-np.percentile(returns, 5)),
        "worst_day": float(returns.min()),
        "best_day": float(returns.max()),
        "beta": beta,
        "days": int(n),
    }


risk = pd.DataFrame({
    "Portfolio A": risk_row(R["A"], R["MKT"], RF),
    "Portfolio B": risk_row(R["B"], R["MKT"], RF),
    benchmark_label: risk_row(R["MKT"], R["MKT"], RF),
}).T
RESULTS["risk_summary"] = risk
print(risk.round(4).to_string())

yearly = (1.0 + R[["A", "B", "MKT"]]).groupby(R.index.year).prod() - 1.0
yearly.index.name = "year"
yearly.columns = ["Portfolio A", "Portfolio B", benchmark_label]
RESULTS["yearly_returns"] = yearly
print()
print(yearly.round(4).to_string())

for name in ["A", "B"]:
    row = risk.loc["Portfolio " + name]
    KEY["total_return_" + name] = row["total_return"]
    KEY["volatility_" + name] = row["volatility"]
    KEY["sharpe_" + name] = row["sharpe"]
    KEY["max_drawdown_" + name] = row["max_drawdown"]
    KEY["final_value_" + name] = float((value_A if name == "A" else value_B).iloc[-1])

drawdown_A = value_A / value_A.cummax() - 1.0
drawdown_B = value_B / value_B.cummax() - 1.0
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(drawdown_A * 100, label="Portfolio A")
ax.plot(drawdown_B * 100, label="Portfolio B")
ax.set_ylabel("Fall from peak (%)")
ax.set_title("Drawdown")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "chart_2_drawdown.png"), dpi=150)
plt.show()

# %% [markdown]
# ### How far did the weights drift?
#
# Every stock starts at 10%. With buy-and-hold the shares drift with prices. If one or two stocks grow to a large share, the portfolio's results mostly describe those stocks. This is a limit of the study and the report states it.
#
# The "effective number of stocks" is a single measure of concentration. It is 10 when all ten stocks have equal weight, and it falls towards 1 as one stock dominates.

# %%
def weights_snapshot(weights, label):
    dates = {
        "start": weights.index[0],
        "before the AI boom": weights.loc[:BOOM_START - pd.Timedelta(days=1)].index[-1],
        "end of 2023": weights.loc[:TRAIN_END].index[-1],
        "end": weights.index[-1],
    }
    table = pd.DataFrame({key: weights.loc[day] for key, day in dates.items()})
    table.index.name = "ticker"
    effective = {key: float(1.0 / (weights.loc[day] ** 2).sum()) for key, day in dates.items()}
    top2 = {key: float(weights.loc[day].sort_values().iloc[-2:].sum()) for key, day in dates.items()}
    extra = pd.DataFrame([effective, top2], index=["effective number of stocks", "share of top two stocks"])
    out = pd.concat([table, extra])
    out.insert(0, "portfolio", label)
    return out


drift_A = weights_snapshot(weights_A, "A")
drift_B = weights_snapshot(weights_B, "B")
RESULTS["weights_drift"] = pd.concat([drift_A, drift_B])
print(drift_A.round(3).to_string())
print()
print(drift_B.round(3).to_string())

KEY["top_stock_B_end"] = str(weights_B.iloc[-1].idxmax())
KEY["top_stock_B_end_weight"] = float(weights_B.iloc[-1].max())
KEY["top_two_share_B_end"] = float(weights_B.iloc[-1].sort_values().iloc[-2:].sum())
KEY["effective_stocks_B_end"] = float(1.0 / (weights_B.iloc[-1] ** 2).sum())
KEY["top_stock_A_end"] = str(weights_A.iloc[-1].idxmax())
KEY["top_stock_A_end_weight"] = float(weights_A.iloc[-1].max())
KEY["effective_stocks_A_end"] = float(1.0 / (weights_A.iloc[-1] ** 2).sum())

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
for ax, weights, title in [(axes[0], weights_A, "Portfolio A"), (axes[1], weights_B, "Portfolio B")]:
    ax.stackplot(weights.index, (weights * 100).T.values, labels=list(weights.columns))
    ax.set_title(title + ": share of each stock (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", ncol=5, fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "chart_3_weights_drift.png"), dpi=150)
plt.show()

# %% [markdown]
# ## 4. Event study: what happened at each shock?
#
# For each shock we ask: did the portfolio move differently from what the market alone would explain?
#
# 1. **Normal behaviour.** Using trading days 120 to 11 before the shock, we fit a line that links the portfolio's daily return to the market's daily return (the "market model").
# 2. **Abnormal return.** In the six trading days from the shock (days 0 to +5), we take the actual return minus what the line predicts. The sum is the **cumulative abnormal return (CAR)**.
# 3. **Is it unusual?** One shock is one observation, so a textbook t-test would overstate certainty. Instead we compute the same six-day CAR for every other six-day window in the data that is not near a shock. These are **placebo windows**. The p-value is the share of placebo windows with a move at least as large. Placebo windows overlap each other, so treat the p-value as approximate.
# 4. **Many tests.** We run 12 tests (4 shocks, for A, for B, and for the gap B minus A). The Holm correction raises the p-values so that a few "significant" results by pure chance are less likely.
#
# The raw move is shown beside the abnormal move. Day 0 alone and days 0 to +20 are shown for description only.
#
# **Verdict rules, fixed in advance**
#
# - **S1, "A falls less than B during shocks":** supported if A's raw six-day move is better than B's in at least 3 of the 4 shocks. Mixed if 2. Otherwise not supported.
# - **S2, "abnormal returns around the shocks differ from zero":** supported if at least one of the 8 portfolio CARs has a Holm-adjusted p-value below 0.05. Otherwise not supported.

# %%
def position_of(index, date):
    """Row number of a date; if the date is not a trading day, the next trading day."""
    return int(index.searchsorted(pd.Timestamp(date)))


def car(y, m, pos, window):
    """Cumulative abnormal return over a window, from a market model fitted before it."""
    lo, hi = pos - EST_START, pos - EST_END + 1
    beta, alpha = np.polyfit(m[lo:hi], y[lo:hi], 1)
    a, b = pos + window[0], pos + window[1] + 1
    return float(np.sum(y[a:b] - (alpha + beta * m[a:b])))


def raw_move(y, pos, window):
    a, b = pos + window[0], pos + window[1] + 1
    return float(np.prod(1.0 + y[a:b]) - 1.0)


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


n_days = len(R)
arrays = {name: R[name].values for name in ["A", "B", "GAP", "MKT"]}
shock_pos = {}
for name, date in SHOCKS.items():
    pos = position_of(R.index, date)
    assert pos - EST_START >= 0, "Not enough history before %s." % name
    assert pos + LONG_WINDOW[1] < n_days, "Not enough data after %s." % name
    if R.index[pos] != pd.Timestamp(date):
        print("Note: %s is not a trading day in the data. Using %s." % (date, R.index[pos].date()))
    shock_pos[name] = pos

# Placebo windows: every six-day window that stays fully clear of the days around a shock.
placebo_positions = [
    p for p in range(EST_START, n_days - PRIMARY_WINDOW[1])
    if all(p + PRIMARY_WINDOW[1] < e - PLACEBO_GAP or p + PRIMARY_WINDOW[0] > e + PLACEBO_GAP
           for e in shock_pos.values())
]
placebo = {
    series: np.array([car(arrays[series], arrays["MKT"], p, PRIMARY_WINDOW) for p in placebo_positions])
    for series in ["A", "B", "GAP"]
}

rows = []
for name, pos in shock_pos.items():
    raw = {s: raw_move(arrays[s], pos, PRIMARY_WINDOW) for s in ["A", "B", "MKT"]}
    raw["GAP"] = raw["B"] - raw["A"]
    raw_long = {s: raw_move(arrays[s], pos, LONG_WINDOW) for s in ["A", "B"]}
    raw_long["GAP"] = raw_long["B"] - raw_long["A"]
    for series, label in [("A", "Portfolio A"), ("B", "Portfolio B"), ("GAP", "B minus A")]:
        value = car(arrays[series], arrays["MKT"], pos, PRIMARY_WINDOW)
        p_value = (1 + int(np.sum(np.abs(placebo[series]) >= abs(value)))) / (1 + len(placebo[series]))
        rows.append({
            "event": name,
            "date_used": str(R.index[pos].date()),
            "series": label,
            "raw_move_0_5": raw[series],
            "market_move_0_5": raw["MKT"],
            "car_0_5": value,
            "placebo_p": p_value,
            "car_day_0": car(arrays[series], arrays["MKT"], pos, (0, 0)),
            "car_0_20": car(arrays[series], arrays["MKT"], pos, LONG_WINDOW),
            "raw_move_0_20": raw_long[series],
        })
events = pd.DataFrame(rows)
events["holm_p"] = holm(events["placebo_p"].values)
events["significant_after_holm"] = events["holm_p"] < ALPHA
events = events[["event", "date_used", "series", "raw_move_0_5", "market_move_0_5", "car_0_5", "placebo_p",
                 "holm_p", "significant_after_holm", "car_day_0", "car_0_20", "raw_move_0_20"]]
RESULTS["event_study"] = events
KEY["placebo_windows"] = int(len(placebo_positions))
print("Placebo windows used:", len(placebo_positions))
print(events.round(4).to_string(index=False))

# Verdicts for S1 and S2.
a_rows = events[events["series"] == "Portfolio A"].set_index("event")
b_rows = events[events["series"] == "Portfolio B"].set_index("event")
a_better = int((a_rows["raw_move_0_5"] > b_rows["raw_move_0_5"]).sum())
s1 = "Supported" if a_better >= 3 else ("Mixed" if a_better == 2 else "Not supported")
port_tests = events[events["series"] != "B minus A"]
s2_count = int(port_tests["significant_after_holm"].sum())
s2 = "Supported" if s2_count >= 1 else "Not supported"
VERDICTS["S1"] = {"hypothesis": "S1: A falls less than B during shocks", "verdict": s1,
                  "evidence": "A's six-day move was better than B's in %d of %d shocks." % (a_better, len(SHOCKS))}
VERDICTS["S2"] = {"hypothesis": "S2: abnormal returns around the shocks differ from zero", "verdict": s2,
                  "evidence": "%d of %d portfolio CARs are significant after the Holm correction." % (s2_count, len(port_tests))}

labels = [SHOCK_SHORT[name] for name in SHOCKS]
x = np.arange(len(labels))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].bar(x - 0.2, a_rows.loc[list(SHOCKS), "raw_move_0_5"] * 100, width=0.4, label="Portfolio A")
axes[0].bar(x + 0.2, b_rows.loc[list(SHOCKS), "raw_move_0_5"] * 100, width=0.4, label="Portfolio B")
axes[0].set_title("Raw move, days 0 to +5 (%)")
axes[1].bar(x - 0.2, a_rows.loc[list(SHOCKS), "car_0_5"] * 100, width=0.4, label="Portfolio A")
axes[1].bar(x + 0.2, b_rows.loc[list(SHOCKS), "car_0_5"] * 100, width=0.4, label="Portfolio B")
axes[1].set_title("Abnormal move (CAR), days 0 to +5 (%)")
for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "chart_4_event_study.png"), dpi=150)
plt.show()

# %% [markdown]
# ## 5. Main hypothesis: the long AI boom
#
# **Hypothesis:** during the long AI boom (from 30 Nov 2022), Portfolio B gained much more than Portfolio A, **and** Portfolio B became riskier.
#
# It has two parts, and "supported" needs both.
#
# **Part 1, "B gained more".** We compare each portfolio's compounded return before and during the boom. Then we test the daily gap (B's return minus A's return) with a regression. The regression has a flag for the boom, a flag for the rate-hike cycle, and a flag for each shock window, so those do not get counted as boom. It is run in three steps:
#
# 1. Flags only.
# 2. Plus the market's return.
# 3. Plus the daily change in the VIX, the 10-year yield and the oil price.
#
# Step 3 needs care. Events work through the VIX, yields and oil. Controlling for them removes part of the event's own effect. Read step 3 as "what is left beyond those channels".
#
# The standard errors allow for returns being related from one day to the next (HAC errors).
#
# **Part 2, "B became riskier".** We look at B's own numbers before and during the boom: volatility (with a Brown-Forsythe test for a change in spread), sensitivity to the market (beta, with a test for a change), and maximum drawdown.
#
# **Verdict rule, fixed in advance**
#
# - Part 1 holds if B's compounded return during the boom is above A's, **and** the boom flag in step 1 is positive with p below 0.05. The flag measures whether the daily gap between B and A was wider during the boom than before it. On its own it does not say that B finished ahead, which is why both conditions are needed.
# - Part 2 holds if B's volatility rose with p below 0.05, or B's beta rose with p below 0.05.
# - Both hold: **Supported**. Only one holds: **Mixed**. Neither: **Not supported**.
#
# A test that is not significant does not prove there was no change. It means the data cannot tell.
#
# Note for buy-and-hold: B's weights drift during the boom, so a change in B's risk also reflects the change in what B holds.

# %%
def fit_hac(y, X):
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})


D = pd.DataFrame(index=R.index)
D["gap"] = R["GAP"]
D["b_excess"] = R["B"] - RF
D["boom"] = (D.index >= BOOM_START).astype(float)
D["rate_hikes"] = ((D.index >= RATE_HIKES[0]) & (D.index <= RATE_HIKES[1])).astype(float)
shock_cols = []
for name, pos in shock_pos.items():
    col = "shock_" + SHOCK_SHORT[name]
    flag = np.zeros(n_days)
    flag[pos + PRIMARY_WINDOW[0]: pos + PRIMARY_WINDOW[1] + 1] = 1.0
    D[col] = flag
    shock_cols.append(col)
D["mkt_excess"] = R["MKT"] - RF
D["d_vix"] = vix.diff().reindex(R.index)
D["d_yield10"] = yield10.diff().reindex(R.index)
D["oil_ret"] = oil.pct_change(fill_method=None).reindex(R.index)
D = D.replace([np.inf, -np.inf], np.nan).dropna()

flags = ["boom", "rate_hikes"] + shock_cols
steps = {
    "1 flags only": flags,
    "2 plus market": flags + ["mkt_excess"],
    "3 plus VIX, yield, oil": flags + ["mkt_excess", "d_vix", "d_yield10", "oil_ret"],
}
reg_rows, coef_rows = [], []
for step, cols in steps.items():
    model = fit_hac(D["gap"], D[cols])
    reg_rows.append({
        "step": step,
        "boom_coef_daily": float(model.params["boom"]),
        "boom_coef_yearly": float(model.params["boom"] * TRADING_DAYS),
        "boom_p": float(model.pvalues["boom"]),
        "r_squared": float(model.rsquared),
        "observations": int(model.nobs),
    })
    for term in model.params.index:
        coef_rows.append({"step": step, "term": term, "coef": float(model.params[term]),
                          "std_error": float(model.bse[term]), "p_value": float(model.pvalues[term])})
gap_reg = pd.DataFrame(reg_rows)
RESULTS["boom_gap_regression"] = gap_reg
RESULTS["boom_regression_terms"] = pd.DataFrame(coef_rows)
print(gap_reg.round(5).to_string(index=False))

# Sensitivity: a later start date for the boom.
D_alt = D.copy()
D_alt["boom"] = (D_alt.index >= BOOM_START_SENSITIVITY).astype(float)
alt = fit_hac(D_alt["gap"], D_alt[flags])
KEY["boom_coef_yearly_sensitivity"] = float(alt.params["boom"] * TRADING_DAYS)
KEY["boom_p_sensitivity"] = float(alt.pvalues["boom"])

# Before and during the boom.
before = R.index < BOOM_START
during = ~before
period_rows = []
for label, mask in [("before the boom", before), ("during the boom", during)]:
    for name in ["A", "B", "MKT"]:
        r = R.loc[mask, name]
        period_rows.append({
            "period": label,
            "series": {"A": "Portfolio A", "B": "Portfolio B", "MKT": benchmark_label}[name],
            "from": str(r.index[0].date()),
            "to": str(r.index[-1].date()),
            "days": int(len(r)),
            "compounded_return": float((1.0 + r).prod() - 1.0),
            "yearly_return": float((1.0 + r).prod() ** (TRADING_DAYS / len(r)) - 1.0),
            "volatility": float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)),
            "max_drawdown": max_drawdown(r),
            "beta_raw_returns": float(np.cov(r, R.loc[mask, "MKT"], ddof=1)[0, 1] / np.var(R.loc[mask, "MKT"], ddof=1)),
        })
periods = pd.DataFrame(period_rows)
RESULTS["boom_before_during"] = periods
print()
print(periods.round(4).to_string(index=False))

# Part 2 tests on B's own risk.
levene_stat, levene_p = stats.levene(R.loc[before, "B"].values, R.loc[during, "B"].values, center="median")
vol_before = float(R.loc[before, "B"].std(ddof=1) * np.sqrt(TRADING_DAYS))
vol_during = float(R.loc[during, "B"].std(ddof=1) * np.sqrt(TRADING_DAYS))
B2 = D[["b_excess", "mkt_excess", "boom"]].copy()
B2["boom_x_mkt"] = B2["boom"] * B2["mkt_excess"]
beta_model = fit_hac(B2["b_excess"], B2[["mkt_excess", "boom", "boom_x_mkt"]])
beta_change = float(beta_model.params["boom_x_mkt"])
beta_change_p = float(beta_model.pvalues["boom_x_mkt"])

step1 = gap_reg.iloc[0]
boom_return_A = float((1.0 + R.loc[during, "A"]).prod() - 1.0)
boom_return_B = float((1.0 + R.loc[during, "B"]).prod() - 1.0)
gap_widened = bool(step1["boom_coef_daily"] > 0 and step1["boom_p"] < ALPHA)
part1 = bool(gap_widened and boom_return_B > boom_return_A)
vol_rose = bool(vol_during > vol_before and levene_p < ALPHA)
beta_rose = bool(beta_change > 0 and beta_change_p < ALPHA)
part2 = vol_rose or beta_rose
if part1 and part2:
    main_verdict = "Supported"
elif part1:
    main_verdict = "Mixed: B gained more than A, but there is no statistically clear rise in B's risk"
elif part2:
    main_verdict = "Mixed: B became riskier, but its extra gain over A is not statistically clear"
else:
    main_verdict = "Not supported"

risk_tests = pd.DataFrame([
    {"test": "B volatility before the boom (yearly)", "value": vol_before, "p_value": np.nan},
    {"test": "B volatility during the boom (yearly)", "value": vol_during, "p_value": float(levene_p)},
    {"test": "Change in B's beta during the boom (excess returns, regression sample)", "value": beta_change, "p_value": beta_change_p},
    {"test": "B's beta before the boom (excess returns, regression sample)", "value": float(beta_model.params["mkt_excess"]), "p_value": np.nan},
    {"test": "B compounded return during the boom", "value": boom_return_B, "p_value": np.nan},
    {"test": "A compounded return during the boom", "value": boom_return_A, "p_value": np.nan},
])
RESULTS["boom_risk_tests"] = risk_tests
print()
print(risk_tests.round(4).to_string(index=False))
print()
print("Gap wider in the boom than before:", gap_widened, "| B ahead of A in the boom:", boom_return_B > boom_return_A)
print("Part 1 (B gained more):", part1, "| Part 2 (B became riskier):", part2, "| Verdict:", main_verdict)

VERDICTS["Main"] = {
    "hypothesis": "Main: in the long AI boom, B gained much more than A, and B became riskier",
    "verdict": main_verdict,
    "evidence": "Boom return: B %.0f%%, A %.0f%%. Change in the daily B-minus-A gap against before the boom: %.1f percentage points a year (p = %.3f). B volatility %.1f%% before, %.1f%% during (p = %.3f). Beta change %.2f (p = %.3f)." % (
        boom_return_B * 100, boom_return_A * 100, step1["boom_coef_yearly"] * 100, step1["boom_p"],
        vol_before * 100, vol_during * 100, levene_p, beta_change, beta_change_p),
}
KEY["boom_return_A"] = boom_return_A
KEY["boom_return_B"] = boom_return_B
KEY["boom_gap_yearly"] = float(step1["boom_coef_yearly"])
KEY["boom_gap_p"] = float(step1["boom_p"])
KEY["vol_B_before_boom"] = vol_before
KEY["vol_B_during_boom"] = vol_during
KEY["vol_change_p"] = float(levene_p)
KEY["beta_change_B"] = beta_change
KEY["beta_change_p"] = beta_change_p

# %% [markdown]
# ## 6. Do stocks move together more during shocks?
#
# Diversification works when stocks do not all move together. If the 20 stocks become more alike during a shock, spreading money across them helps less at exactly the wrong time.
#
# For every 21-trading-day window in the data we compute the average correlation between all pairs of stocks. For each shock we take the window that starts on the shock day (days 0 to +20) and ask where it ranks among all windows that are not near a shock.
#
# **Verdict rule for S3, fixed in advance:** supported if the shock window's average correlation among all 20 stocks is above the 75th percentile of normal windows in at least 3 of the 4 shocks. Mixed if 2. Otherwise not supported.

# %%
CORR_WINDOW = LONG_WINDOW[1] + 1


def rolling_average_correlation(returns):
    values = returns.values
    count = values.shape[1]
    out = []
    for i in range(len(values) - CORR_WINDOW + 1):
        c = np.corrcoef(values[i:i + CORR_WINDOW], rowvar=False)
        out.append(float(np.nanmean(c[np.triu_indices(count, k=1)])))   # pairs only; undefined pairs are left out
    return np.array(out)       # entry i is the window that starts on day i


corr_sets = {"all 20 stocks": STOCKS, "within A": PORTFOLIO_A, "within B": PORTFOLIO_B}
corr_series = {label: rolling_average_correlation(stock_ret[cols]) for label, cols in corr_sets.items()}
n_windows = len(corr_series["all 20 stocks"])
normal = np.array([all(abs(i - e) > CORR_WINDOW for e in shock_pos.values()) for i in range(n_windows)])

corr_rows = []
for name, pos in shock_pos.items():
    row = {"event": name}
    for label in corr_sets:
        series = corr_series[label]
        row[label + ": shock window"] = float(series[pos])
        row[label + ": normal median"] = float(np.median(series[normal]))
        row[label + ": percentile"] = float(np.mean(series[normal] < series[pos]))
    corr_rows.append(row)
corr_table = pd.DataFrame(corr_rows)
RESULTS["correlation_in_shocks"] = corr_table
print(corr_table.round(3).to_string(index=False))

cutoff_75 = float(np.quantile(corr_series["all 20 stocks"][normal], 0.75))
high = int((corr_table["all 20 stocks: shock window"] > cutoff_75).sum())
s3 = "Supported" if high >= 3 else ("Mixed" if high == 2 else "Not supported")
VERDICTS["S3"] = {"hypothesis": "S3: stocks move together more during shocks", "verdict": s3,
                  "evidence": "Average correlation was above the 75th percentile of normal windows in %d of %d shocks." % (high, len(SHOCKS))}

fig, ax = plt.subplots(figsize=(10, 4))
for label in corr_sets:
    ax.plot(R.index[:n_windows], corr_series[label], label=label)
for name, date in SHOCKS.items():
    ax.axvline(pd.Timestamp(date), color="red", alpha=0.3)
ax.set_title("Average pairwise correlation over the next 21 trading days")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "chart_5_correlation.png"), dpi=150)
plt.show()

# %% [markdown]
# ## 7. Model: can we flag a bad week in advance?
#
# **Target.** A "stress week" is a week in which the portfolio's return is in the worst 15% of weeks. The model looks at what is known at the end of one week and gives the chance that **next** week is a stress week. There is one model for Portfolio A and one for Portfolio B.
#
# **Inputs, all known at the end of the week:** the portfolio's return over the last week and the last four weeks, its volatility over the last 20 days, how far it is below its peak, the VIX level and its weekly change, the four-week change in the 10-year yield, the four-week oil return, and the four-week market return. Market inputs are taken one day late, so the model never sees a number before it was published.
#
# **Avoiding leaks from the future**
#
# - Train on weeks up to the end of 2023, test on 2024 to 2026. This single split is the main design and decides the S4 verdict.
# - As a second check, a walk-forward design re-fits the model at the start of each test year, using everything before it. Its scores are saved beside the main ones.
# - The 15% cut-off is computed from training weeks only.
# - The week that straddles the split is dropped.
# - Model settings are fixed in advance. Nothing is tuned on the test period.
#
# **Models.** Logistic regression is the main model. A shallow random forest is the second. They are compared with two simple baselines: always predicting the same 15% chance ("base rate"), and a logistic regression on the VIX alone.
#
# **Scores.** ROC-AUC measures ranking: 0.5 is a coin toss, 1.0 is perfect. PR-AUC measures how well the flagged weeks are true stress weeks; its floor is the share of stress weeks. The Brier score measures the error of the probabilities; lower is better. The range next to ROC-AUC comes from resampling the test weeks in blocks of four.
#
# There are only a few dozen stress weeks to learn from, so expect modest scores. A small model that barely beats the VIX is a real and honest finding.
#
# **Verdict rule for S4, fixed in advance:** for a portfolio, the model "beats the baselines" if the logistic regression's test ROC-AUC is above the VIX-only baseline's and the low end of its range is above 0.5. Supported if this holds for both portfolios. Mixed if for one. Otherwise not supported.

# %%
FEATURES = ["ret_1w", "ret_4w", "vol_4w", "drawdown", "vix", "vix_chg_1w", "yield10_chg_4w", "oil_ret_4w", "mkt_ret_4w"]
vix_lag, yield_lag, oil_lag, bench_lag = vix.shift(1), yield10.shift(1), oil.shift(1), bench.shift(1)


def week_end(series):
    return series.resample("W-FRI").last()


def weekly_table(value):
    daily = value.pct_change(fill_method=None)
    wk_value = week_end(value).dropna()
    if wk_value.index[-1] > value.index[-1]:
        wk_value = wk_value.iloc[:-1]            # drop an unfinished last week
    f = pd.DataFrame(index=wk_value.index)
    f["ret_1w"] = wk_value.pct_change(fill_method=None)
    f["ret_4w"] = wk_value.pct_change(4, fill_method=None)
    f["vol_4w"] = week_end(daily.rolling(20).std())
    f["drawdown"] = week_end(value / value.cummax() - 1.0)
    f["vix"] = week_end(vix_lag)
    f["vix_chg_1w"] = week_end(vix_lag).diff()
    f["yield10_chg_4w"] = week_end(yield_lag).diff(4)
    f["oil_ret_4w"] = week_end(oil_lag).pct_change(4, fill_method=None)
    f["mkt_ret_4w"] = week_end(bench_lag).pct_change(4, fill_method=None)
    f["next_ret"] = f["ret_1w"].shift(-1)
    f["target_date"] = pd.Series(f.index, index=f.index).shift(-1)
    return f.replace([np.inf, -np.inf], np.nan).dropna()


def fit_predict(train, test, threshold):
    y_train = (train["next_ret"] < threshold).astype(int).values
    out = {"Base rate": np.full(len(test), STRESS_QUANTILE)}
    vix_only = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    vix_only.fit(train[["vix"]].values, y_train)
    out["VIX only"] = vix_only.predict_proba(test[["vix"]].values)[:, 1]
    logit = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
    logit.fit(train[FEATURES].values, y_train)
    out["Logistic regression"] = logit.predict_proba(test[FEATURES].values)[:, 1]
    forest = RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=5, random_state=SEED)
    forest.fit(train[FEATURES].values, y_train)
    out["Random forest"] = forest.predict_proba(test[FEATURES].values)[:, 1]
    return out, logit


def auc_or_nan(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan


def block_bootstrap_auc(y, p, block=4, reps=500):
    rng = np.random.default_rng(SEED)
    n = len(y)
    values = []
    for _ in range(reps):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        pick = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        value = auc_or_nan(y[pick], p[pick])
        if not np.isnan(value):
            values.append(value)
    if len(values) < reps / 2:
        return np.nan, np.nan
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def score_rows(portfolio, design, y, predictions):
    rows = []
    for model, p in predictions.items():
        low, high = block_bootstrap_auc(y, p) if model != "Base rate" else (np.nan, np.nan)
        rows.append({
            "portfolio": portfolio, "design": design, "model": model,
            "roc_auc": auc_or_nan(y, p), "roc_auc_low": low, "roc_auc_high": high,
            "pr_auc": float(average_precision_score(y, p)) if y.sum() > 0 else np.nan,
            "brier": float(brier_score_loss(y, p)),
            "test_weeks": int(len(y)), "stress_weeks_in_test": int(y.sum()),
        })
    return rows


ml_rows, coef_rows, split_rows = [], [], []
s4_pass = {}
for portfolio, value in [("A", value_A), ("B", value_B)]:
    table = weekly_table(value)

    # Design 1: one split. Train to the end of 2023, test after.
    train = table[table["target_date"] <= TRAIN_END]
    test = table[table.index > TRAIN_END]
    assert train["target_date"].max() < test.index.min(), "Training data overlaps the test period."
    threshold = float(train["next_ret"].quantile(STRESS_QUANTILE))
    y_test = (test["next_ret"] < threshold).astype(int).values
    predictions, logit = fit_predict(train, test, threshold)
    rows = score_rows(portfolio, "single split", y_test, predictions)
    ml_rows += rows
    split_rows.append({
        "portfolio": portfolio, "training_weeks": int(len(train)),
        "stress_weeks_in_training": int((train["next_ret"] < threshold).sum()),
        "stress_cut_off_weekly_return": threshold,
        "test_weeks": int(len(test)), "stress_weeks_in_test": int(y_test.sum()),
    })
    for feature, coef in zip(FEATURES, logit.named_steps["logisticregression"].coef_[0]):
        coef_rows.append({"portfolio": portfolio, "input": feature, "standardised_coefficient": float(coef)})
    by_model = {row["model"]: row for row in rows}
    lr, vx = by_model["Logistic regression"], by_model["VIX only"]
    s4_pass[portfolio] = bool(
        not np.isnan(lr["roc_auc"]) and not np.isnan(vx["roc_auc"]) and lr["roc_auc"] > vx["roc_auc"]
        and not np.isnan(lr["roc_auc_low"]) and lr["roc_auc_low"] > 0.5
    )
    KEY["ml_auc_logistic_" + portfolio] = lr["roc_auc"]
    KEY["ml_auc_vix_only_" + portfolio] = vx["roc_auc"]
    KEY["ml_auc_forest_" + portfolio] = by_model["Random forest"]["roc_auc"]

    # Design 2: walk-forward. Re-fit at the start of each test year using everything before it.
    pooled_y, pooled_p = [], {}
    for year in sorted(set(test.index.year)):
        year_start = pd.Timestamp(year=year, month=1, day=1)
        fold_train = table[table["target_date"] < year_start]
        fold_test = table[(table.index >= year_start) & (table.index.year == year)]
        if len(fold_test) == 0:
            continue
        fold_threshold = float(fold_train["next_ret"].quantile(STRESS_QUANTILE))
        fold_predictions, _ = fit_predict(fold_train, fold_test, fold_threshold)
        pooled_y.append((fold_test["next_ret"] < fold_threshold).astype(int).values)
        for model, p in fold_predictions.items():
            pooled_p.setdefault(model, []).append(p)
    pooled_y = np.concatenate(pooled_y)
    pooled_p = {model: np.concatenate(parts) for model, parts in pooled_p.items()}
    ml_rows += score_rows(portfolio, "walk-forward", pooled_y, pooled_p)

ml_scores = pd.DataFrame(ml_rows)
RESULTS["ml_scores"] = ml_scores
RESULTS["ml_split"] = pd.DataFrame(split_rows)
RESULTS["ml_logistic_inputs"] = pd.DataFrame(coef_rows)
print(pd.DataFrame(split_rows).round(4).to_string(index=False))
print()
print(ml_scores.round(3).to_string(index=False))

passed = sum(s4_pass.values())
s4 = "Supported" if passed == 2 else ("Mixed" if passed == 1 else "Not supported")
VERDICTS["S4"] = {"hypothesis": "S4: a model beats simple baselines at flagging stress weeks", "verdict": s4,
                  "evidence": "Logistic regression beat the VIX-only baseline with a range above 0.5 for %d of 2 portfolios." % passed}

# %% [markdown]
# ## 8. Would better starting weights have helped?
#
# Equal weights (10% each) are the simplest choice. Here we ask whether weights chosen from the 2021 to 2023 data would have done better in 2024 to 2026.
#
# **How the weights are chosen.** Inside each portfolio, using only 2021 to 2023 returns:
#
# - **Minimum-risk weights (main):** the mix with the lowest expected volatility.
# - **Best-Sharpe weights (secondary):** the mix with the best past return per unit of risk. This leans on past returns, which are a poor guide, so it is shown for comparison only.
#
# Every stock must hold between 2% and 20%. The risk estimates are steadied with the Ledoit-Wolf method, because estimates from a few years of data are noisy.
#
# **The fair test.** On the first trading day of 2024, three portfolios start with the same USD 10 million: equal weights, minimum-risk weights and best-Sharpe weights. All three are then held without trading, the same as the main portfolios. A fourth line shows the original 2021 portfolio as it had drifted by then.
#
# One test period is one outcome. It shows what happened, not what will always happen.
#
# **Verdict rule for S5, fixed in advance:** for a portfolio, minimum-risk weights "beat" equal weights if test-period volatility is lower and the Sharpe ratio is not lower. Supported if this holds for both portfolios. Mixed if for one. Otherwise not supported.

# %%
def optimise(cov, mean_excess, objective):
    n = cov.shape[0]
    start = np.full(n, 1.0 / n)
    scaled = cov * 1e4                                   # helps the solver with very small numbers
    if objective == "min_risk":
        fun = lambda w: float(w @ scaled @ w)
    else:
        fun = lambda w: -float(w @ mean_excess) * TRADING_DAYS / float(np.sqrt(w @ cov @ w * TRADING_DAYS))
    result = optimize.minimize(
        fun, start, method="SLSQP",
        bounds=[(WEIGHT_MIN, WEIGHT_MAX)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"maxiter": 1000, "ftol": 1e-9},
    )
    if not result.success:
        # Keep going with the best weights found, and record that the solver stopped early.
        OPTIMISER_NOTES.append("%s: solver stopped early (%s)" % (objective, result.message))
        print("Note: the", objective, "solver stopped early:", result.message)
    weights = np.clip(np.nan_to_num(result.x, nan=1.0 / n), WEIGHT_MIN, WEIGHT_MAX)
    return weights / weights.sum()


OPTIMISER_NOTES = []

train_mask = R.index <= TRAIN_END
test_index = R.index[~train_mask]
test_start = test_index[0]
price_test = prices.loc[test_start:]
relative = price_test / price_test.iloc[0]               # growth of each stock since the first session of 2024
rf_test = RF.reindex(relative.index[1:])
mkt_test = R["MKT"].reindex(relative.index[1:])

weight_rows, test_rows = [], []
s5_pass = {}
for portfolio, tickers, held in [("A", PORTFOLIO_A, weights_A), ("B", PORTFOLIO_B, weights_B)]:
    train_returns = stock_ret.loc[train_mask, tickers]
    cov = LedoitWolf().fit(train_returns.values).covariance_
    mean_excess = (train_returns.sub(RF[train_mask], axis=0)).mean().values
    schemes = {
        "Equal weights": np.full(len(tickers), 1.0 / len(tickers)),
        "Minimum-risk weights": optimise(cov, mean_excess, "min_risk"),
        "Best-Sharpe weights": optimise(cov, mean_excess, "max_sharpe"),
        "Held since 2021 (drifted)": held.loc[test_start, tickers].values,
    }
    stats_by_scheme = {}
    for scheme, w in schemes.items():
        assert abs(w.sum() - 1.0) < 1e-8
        for ticker, weight in zip(tickers, w):
            weight_rows.append({"portfolio": portfolio, "scheme": scheme, "ticker": ticker, "weight": float(weight)})
        value = START_VALUE * (relative[tickers] * w).sum(axis=1)
        r = value.pct_change(fill_method=None).dropna()
        row = risk_row(r, mkt_test.reindex(r.index), rf_test.reindex(r.index))
        stats_by_scheme[scheme] = row
        test_rows.append({"portfolio": portfolio, "scheme": scheme, "from": str(test_start.date()),
                          "to": str(relative.index[-1].date()), "final_value": float(value.iloc[-1]),
                          "total_return": row["total_return"], "volatility": row["volatility"],
                          "sharpe": row["sharpe"], "max_drawdown": row["max_drawdown"]})
    eq, mr = stats_by_scheme["Equal weights"], stats_by_scheme["Minimum-risk weights"]
    s5_pass[portfolio] = bool(mr["volatility"] < eq["volatility"] and mr["sharpe"] >= eq["sharpe"])
    KEY["weights_vol_equal_" + portfolio] = eq["volatility"]
    KEY["weights_vol_min_risk_" + portfolio] = mr["volatility"]
    KEY["weights_sharpe_equal_" + portfolio] = eq["sharpe"]
    KEY["weights_sharpe_min_risk_" + portfolio] = mr["sharpe"]

weights_table = pd.DataFrame(weight_rows).pivot_table(index=["portfolio", "ticker"], columns="scheme", values="weight", sort=False)
weights_table.columns.name = None
RESULTS["weights_chosen"] = weights_table.reset_index()
weights_test = pd.DataFrame(test_rows)
KEY["weights_optimiser_notes"] = "; ".join(OPTIMISER_NOTES) if OPTIMISER_NOTES else "none"
RESULTS["weights_test"] = weights_test
print(weights_table.round(3).to_string())
print()
print(weights_test.round(4).to_string(index=False))

passed = sum(s5_pass.values())
s5 = "Supported" if passed == 2 else ("Mixed" if passed == 1 else "Not supported")
VERDICTS["S5"] = {"hypothesis": "S5: optimised weights beat equal weights on unseen data", "verdict": s5,
                  "evidence": "Minimum-risk weights had lower volatility and no lower Sharpe ratio for %d of 2 portfolios." % passed}

# %% [markdown]
# ## 9. Verdicts and saved results
#
# The table below applies the rules that were fixed before the results were seen. "Not supported" and "Mixed" are valid findings and are reported as they are.
#
# Everything is saved into `capstone_results.zip`: one Excel file with every table, the charts, and a small file of key numbers. The report and slides take their numbers from these files only.

# %%
verdicts = pd.DataFrame([VERDICTS[code] for code in ["Main", "S1", "S2", "S3", "S4", "S5"]])
RESULTS["verdicts"] = verdicts
pd.set_option("display.max_colwidth", 200)
print(verdicts.to_string(index=False))

settings = pd.DataFrame([
    {"setting": "Study period", "value": "%s to %s" % (IDX[0].date(), IDX[-1].date())},
    {"setting": "Portfolio rule", "value": "Buy-and-hold: USD 1 million in each of ten stocks on day one, no trading after"},
    {"setting": "Benchmark", "value": bench_name},
    {"setting": "Risk-free rate", "value": rf_name},
    {"setting": "Data snapshot created (UTC)", "value": MANIFEST["created_utc"]},
    {"setting": "Long AI boom starts", "value": str(BOOM_START.date())},
    {"setting": "Market model window", "value": "trading days -%d to -%d" % (EST_START, EST_END)},
    {"setting": "Primary event window", "value": "trading days %d to +%d" % PRIMARY_WINDOW},
    {"setting": "Stress week", "value": "worst %d%% of training weeks" % int(STRESS_QUANTILE * 100)},
    {"setting": "Training period ends", "value": str(TRAIN_END.date())},
    {"setting": "Weight limits", "value": "%d%% to %d%% per stock" % (int(WEIGHT_MIN * 100), int(WEIGHT_MAX * 100))},
    {"setting": "Significance level", "value": str(ALPHA)},
    {"setting": "Random seed", "value": str(SEED)},
] + [{"setting": "Shock: " + name, "value": date} for name, date in SHOCKS.items()])
RESULTS["settings"] = settings

daily = pd.DataFrame({
    "value_A": value_A, "value_B": value_B, "benchmark_value": bench_value,
    "return_A": R["A"], "return_B": R["B"], "return_market": R["MKT"],
})
daily.index.name = "date"
RESULTS["daily_values"] = daily

SHEET_ORDER = ["verdicts", "settings", "risk_summary", "yearly_returns", "weights_drift", "event_study",
               "boom_before_during", "boom_gap_regression", "boom_risk_tests", "boom_regression_terms",
               "correlation_in_shocks", "ml_split", "ml_scores", "ml_logistic_inputs",
               "weights_chosen", "weights_test", "daily_values"]
excel_path = os.path.join(OUT_DIR, "capstone_results.xlsx")
TABLES_DIR = os.path.join(OUT_DIR, "tables")       # the same tables as plain CSV files
os.makedirs(TABLES_DIR, exist_ok=True)
with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    for sheet in SHEET_ORDER:
        table = RESULTS[sheet]
        keep_index = sheet in ("risk_summary", "yearly_returns", "weights_drift", "daily_values")
        table.to_excel(writer, sheet_name=sheet[:31], index=keep_index)
        table.to_csv(os.path.join(TABLES_DIR, sheet + ".csv"), index=keep_index)

KEY["verdicts"] = {row["hypothesis"]: row["verdict"] for row in VERDICTS.values()}


def json_safe(value):
    """Replace 'not a number' with null, which every JSON reader accepts."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


with open(os.path.join(OUT_DIR, "key_numbers.json"), "w") as handle:
    json.dump(json_safe(KEY), handle, indent=2, default=str, allow_nan=False)

RESULTS_ZIP = "capstone_results.zip"
saved = 0
with zipfile.ZipFile(RESULTS_ZIP, "w", zipfile.ZIP_DEFLATED) as archive:
    for folder, _, names in os.walk(OUT_DIR):
        for name in sorted(names):
            path = os.path.join(folder, name)
            archive.write(path, arcname=os.path.relpath(path, OUT_DIR))
            saved += 1
print()
print("Saved", RESULTS_ZIP, "with", saved, "files.")

try:
    from google.colab import files as colab_files
    colab_files.download(RESULTS_ZIP)
except Exception as error:
    print("Not running in Colab, or the browser blocked the download:", error)
    print("The zip is here:", os.path.abspath(RESULTS_ZIP))
