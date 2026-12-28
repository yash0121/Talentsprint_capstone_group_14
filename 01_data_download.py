# -*- coding: utf-8 -*-
# 01_data_download.py
# Exported from the Colab notebook of the same name (notebooks/01_data_download.ipynb).
# Text cells are kept as comments. "# %%" marks the start of each notebook cell.

# %% [markdown]
# # Notebook 01: Data download and freeze
#
# **Capstone:** Analysing the Effects of Global Economic Events on Portfolio Performance
#
# **What this notebook does**
#
# 1. Downloads daily prices for the 20 portfolio stocks from Yahoo Finance.
# 2. Downloads the market series: S&P 500 total return, VIX, the 10-year yield, oil and the 3-month Treasury bill.
# 3. Checks the data: all 20 stocks present, the date range, the event dates, missing values.
# 4. Saves everything into one zip file with checksums. This is the frozen snapshot.
#
# **How to run it**
#
# 1. Open this file in Google Colab (colab.research.google.com, File > Upload notebook).
# 2. Click **Runtime > Run all**. It takes about one minute.
# 3. A file named `capstone_data_snapshot.zip` downloads at the end.
# 4. Keep that zip. Notebook 02 asks for it.
#
# Run it **once**. Every later notebook reads the zip, never the live source, so all results come from the same data.

# %%
# Notebook shell command. In a terminal, run it without the "!":
# !pip -q install --upgrade yfinance

# %% [markdown]
# ## 1. Settings
#
# The study covers 4 Jan 2021 to 30 Nov 2026. The download starts earlier, in June 2020, because some measures need a run-in period.

# %%
import datetime as dt
import hashlib
import json
import os
import platform
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import yfinance as yf

DOWNLOAD_START = "2020-06-01"
DOWNLOAD_END_EXCLUSIVE = "2026-12-01"   # the last day we want is 30 Nov 2026
STUDY_START = "2021-01-01"
STUDY_END = "2026-11-30"

# Portfolio A: one company from each of ten sectors.
PORTFOLIO_A = {
    "MSFT": "Microsoft (Information technology)",
    "JPM": "JPMorgan Chase (Financials)",
    "JNJ": "Johnson & Johnson (Health care)",
    "PG": "Procter & Gamble (Consumer staples)",
    "XOM": "Exxon Mobil (Energy)",
    "CAT": "Caterpillar (Industrials)",
    "AMZN": "Amazon (Consumer discretionary)",
    "NEE": "NextEra Energy (Utilities)",
    "VZ": "Verizon Communications (Communication services)",
    "LIN": "Linde (Materials)",
}

# Portfolio B: ten technology companies.
PORTFOLIO_B = {
    "NVDA": "NVIDIA",
    "AAPL": "Apple",
    "AVGO": "Broadcom",
    "AMD": "Advanced Micro Devices",
    "INTC": "Intel",
    "ORCL": "Oracle",
    "CRM": "Salesforce",
    "ADBE": "Adobe",
    "TSM": "Taiwan Semiconductor Manufacturing Company (US-listed)",
    "ASML": "ASML Holding (US-listed)",
}

# Market and macro series from Yahoo Finance.
MARKET = {
    "^SP500TR": "S&P 500 Total Return index (main benchmark)",
    "SPY": "S&P 500 ETF (cross-check for the benchmark)",
    "RSP": "S&P 500 equal-weight ETF (robustness check)",
    "^GSPC": "S&P 500 price index (reference only)",
    "^VIX": "VIX volatility index",
    "^TNX": "US 10-year Treasury yield (percent)",
    "^IRX": "US 13-week Treasury bill yield (percent, backup risk-free rate)",
    "CL=F": "WTI crude oil front-month future",
    "BZ=F": "Brent crude oil front-month future",
}

# Shock dates: the first US trading session that could react to each event.
EVENT_DATES = {
    "Russia-Ukraine invasion": "2022-02-24",
    "Israel-Hamas war": "2023-10-09",
    "US Liberation Day tariffs": "2025-04-03",
    "Strait of Hormuz crisis": "2026-03-02",
}

STOCKS = list(PORTFOLIO_A) + list(PORTFOLIO_B)
assert len(STOCKS) == 20 and len(set(STOCKS)) == 20, "There must be 20 different stocks."
print("yfinance", yf.__version__, "| pandas", pd.__version__, "| numpy", np.__version__)

# %% [markdown]
# ## 2. Download
#
# Each request is tried up to three times, because Yahoo Finance sometimes fails on the first try.

# %%
def fetch(tickers):
    """Download daily data for a list of tickers. Returns the raw yfinance table."""
    last_error, best, best_count = None, None, -1
    for attempt in range(1, 4):
        try:
            table = yf.download(
                tickers,
                start=DOWNLOAD_START,
                end=DOWNLOAD_END_EXCLUSIVE,
                auto_adjust=False,
                actions=False,
                progress=False,
                group_by="column",
                threads=False,
            )
            if table is not None and len(table) > 0 and isinstance(table.columns, pd.MultiIndex) \
                    and "Close" in table.columns.get_level_values(0):
                close = table["Close"]
                have = [t for t in tickers if t in close.columns and close[t].notna().any()]
                if len(have) > best_count:
                    best, best_count = table, len(have)
                if len(have) == len(tickers):
                    return table
                last_error = "no data for: %s" % sorted(set(tickers) - set(have))
            else:
                last_error = "empty table"
        except Exception as error:  # network errors, rate limits
            last_error = error
        print("  attempt", attempt, "failed:", last_error)
        time.sleep(5 * attempt)
    if best is not None:
        return best          # some tickers are missing; the checks below decide if that matters
    raise RuntimeError("Download failed after 3 attempts: %s" % (last_error,))


def field(table, name, tickers):
    """Pick one price field (for example 'Adj Close') as a table with one column per ticker."""
    if not isinstance(table.columns, pd.MultiIndex):
        raise ValueError("Unexpected table layout from yfinance: %r" % (table.columns,))
    level0 = list(table.columns.get_level_values(0).unique())
    if name not in level0:
        raise KeyError("Field %r not in download. Fields found: %s" % (name, level0))
    out = table[name].copy()
    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out.index = out.index.normalize()
    out = out.groupby(level=0).last()        # one row per calendar day
    out.index.name = "date"
    out.columns = [str(c) for c in out.columns]
    out.columns.name = None
    missing = [t for t in tickers if t not in out.columns]
    if missing:
        print("  warning: no", name, "column for:", missing)
    return out.reindex(columns=tickers).sort_index()


print("Downloading the 20 stocks ...")
raw_stocks = fetch(STOCKS)
stocks_adj = field(raw_stocks, "Adj Close", STOCKS)   # adjusted for dividends and splits
stocks_close = field(raw_stocks, "Close", STOCKS)     # adjusted for splits only
stocks_volume = field(raw_stocks, "Volume", STOCKS)

print("Downloading the market series ...")
market_tickers = list(MARKET)
raw_market = fetch(market_tickers)
market_adj = field(raw_market, "Adj Close", market_tickers)
market_close = field(raw_market, "Close", market_tickers)

print("Stocks:", stocks_adj.shape, "| Market:", market_adj.shape)
stocks_adj.tail(3)

# %% [markdown]
# ## 3. Risk-free rate from FRED
#
# The 3-month Treasury bill rate (series `DTB3`) comes from the US Federal Reserve's public database, FRED.
# If FRED cannot be reached, the notebook carries on. The Yahoo series `^IRX` measures the same rate and is the backup.

# %%
FRED_URL = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
    "&cosd=" + DOWNLOAD_START + "&coed=" + STUDY_END
)
risk_free = None
risk_free_source = "Yahoo ^IRX (backup). FRED could not be reached."
try:
    import io
    import requests
    response = requests.get(FRED_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    response.raise_for_status()
    fred = pd.read_csv(io.StringIO(response.text), na_values=["."])
    fred.columns = ["date", "DTB3"]
    fred["date"] = pd.to_datetime(fred["date"])
    fred["DTB3"] = pd.to_numeric(fred["DTB3"], errors="coerce")
    risk_free = fred.dropna(subset=["date"]).set_index("date").groupby(level=0).last().sort_index()
    values = risk_free["DTB3"].dropna()
    if len(values) < 1000 or values.index.max() < pd.Timestamp("2026-11-01"):
        raise ValueError("FRED returned too few values, or the series stops too early")
    risk_free_source = "FRED DTB3"
except Exception as error:
    risk_free = None
    print("FRED download failed:", error)
print("Risk-free rate source:", risk_free_source)

# %% [markdown]
# ## 4. Checks
#
# Hard checks stop the notebook, because the analysis cannot run without them. Soft checks only print a warning, and the warning is saved with the data.

# %%
warnings_found = []

study = stocks_adj.loc[STUDY_START:STUDY_END].dropna(how="all")
assert len(study) > 0, "No stock trading days in the study period."

# Hard check 1: all 20 stocks have data.
empty = [t for t in STOCKS if study[t].notna().sum() == 0]
assert not empty, "No data at all for: %s" % empty
assert not study.iloc[0].isna().any(), "No price on the first study day for: %s" % list(study.columns[study.iloc[0].isna()])
assert not study.ffill(limit=5).isna().any().any(), "Some stock has a gap longer than 5 trading days."
assert not (study <= 0).any().any(), "A stock price is zero or negative."

# Hard check 2: the study period is covered.
first_day, last_day = study.index.min(), study.index.max()
assert first_day <= pd.Timestamp("2021-01-05"), "Data starts too late: %s" % first_day.date()
assert last_day >= pd.Timestamp("2026-11-23"), "Data ends too early: %s" % last_day.date()
if last_day != pd.Timestamp(STUDY_END):
    warnings_found.append("Last trading day in the data is %s, expected %s." % (last_day.date(), STUDY_END))

# Hard check 3: the benchmark and the other market series cover at least 95% of the study's trading days.
# Notebook 02 makes the same checks, so a problem shows up here first.
bench = market_adj["^SP500TR"].reindex(study.index)
spy_series = market_adj["SPY"].reindex(study.index)
if bench.notna().mean() < 0.95 or pd.isna(bench.iloc[0]) or bench.iloc[0] <= 0:
    warnings_found.append("^SP500TR is missing on day one or has too few values (%d of %d). SPY will be the benchmark instead." % (int(bench.notna().sum()), len(study)))
    assert pd.notna(spy_series.iloc[0]) and spy_series.iloc[0] > 0, "Neither ^SP500TR nor SPY has a price on day one."
for label, table, column in [("SPY", market_adj, "SPY"), ("VIX", market_close, "^VIX"),
                             ("10-year yield", market_close, "^TNX"), ("oil", market_close, "CL=F")]:
    share = float(table[column].reindex(study.index).notna().mean())
    assert share >= 0.95, "%s covers only %.0f%% of trading days. Run the notebook again." % (label, share * 100)
if risk_free is None:
    assert market_close["^IRX"].reindex(study.index).notna().mean() >= 0.95, "FRED failed and the backup ^IRX has too few values."

# Soft check: missing values per stock inside the study period.
missing_per_stock = study.isna().sum()
for ticker, count in missing_per_stock.items():
    if count > 0:
        warnings_found.append("%s has %d missing trading days." % (ticker, int(count)))

# Soft check: every event date is a trading day in the data.
for event, date in EVENT_DATES.items():
    if pd.Timestamp(date) not in study.index:
        warnings_found.append("Event date %s (%s) is not a trading day in the data." % (date, event))

# Soft check: no price jumps of more than 50% in one day (a sign of a bad data point or a missed split).
daily_change = study.pct_change(fill_method=None).abs()
for ticker in STOCKS:
    big = daily_change.index[daily_change[ticker] > 0.5]
    for day in big:
        warnings_found.append("%s moved more than 50%% on %s. Check this price." % (ticker, day.date()))

print("Study period in the data:", first_day.date(), "to", last_day.date(), "|", len(study), "trading days")
print("Warnings:", len(warnings_found))
for w in warnings_found:
    print("  -", w)

summary = pd.DataFrame(index=STOCKS)
summary.index.name = "ticker"
summary["name"] = [{**PORTFOLIO_A, **PORTFOLIO_B}[t] for t in STOCKS]
summary["portfolio"] = ["A" if t in PORTFOLIO_A else "B" for t in STOCKS]
summary["first_price_date"] = [str(study[t].first_valid_index().date()) for t in STOCKS]
summary["missing_days"] = [int(missing_per_stock[t]) for t in STOCKS]
summary["first_adj_close"] = [float(study[t].dropna().iloc[0]) for t in STOCKS]
summary["last_adj_close"] = [float(study[t].dropna().iloc[-1]) for t in STOCKS]
summary

# %% [markdown]
# ## 5. Save the frozen snapshot
#
# Each file gets a SHA-256 checksum. The next notebook checks these before it uses the data, so nobody can change a number by accident.

# %%
OUT_DIR = "capstone_data"
ZIP_NAME = "capstone_data_snapshot.zip"
os.makedirs(OUT_DIR, exist_ok=True)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


tables = {
    "stocks_adj_close.csv": stocks_adj,
    "stocks_close.csv": stocks_close,
    "stocks_volume.csv": stocks_volume,
    "market_adj_close.csv": market_adj,
    "market_close.csv": market_close,
    "ticker_summary.csv": summary,
}
if risk_free is not None:
    tables["risk_free_dtb3.csv"] = risk_free

file_info = {}
for name, table in tables.items():
    path = os.path.join(OUT_DIR, name)
    table.to_csv(path)
    file_info[name] = {"rows": int(len(table)), "columns": int(table.shape[1]), "sha256": sha256_of(path)}

manifest = {
    "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "source": "Yahoo Finance via yfinance; FRED for DTB3",
    "download_start": DOWNLOAD_START,
    "download_end_exclusive": DOWNLOAD_END_EXCLUSIVE,
    "study_start": STUDY_START,
    "study_end": STUDY_END,
    "first_trading_day": str(first_day.date()),
    "last_trading_day": str(last_day.date()),
    "trading_days_in_study": int(len(study)),
    "portfolio_a": PORTFOLIO_A,
    "portfolio_b": PORTFOLIO_B,
    "market_series": MARKET,
    "event_dates": EVENT_DATES,
    "risk_free_source": risk_free_source,
    "warnings": warnings_found,
    "packages": {
        "python": platform.python_version(),
        "yfinance": yf.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    },
    "files": file_info,
}
with open(os.path.join(OUT_DIR, "manifest.json"), "w") as handle:
    json.dump(manifest, handle, indent=2)

with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as archive:
    for name in sorted(list(tables) + ["manifest.json"]):       # only the files written in this run
        archive.write(os.path.join(OUT_DIR, name), arcname=name)

print("Saved", ZIP_NAME, "with", len(file_info) + 1, "files,", round(os.path.getsize(ZIP_NAME) / 1024), "KB")
print(json.dumps({k: manifest[k] for k in ["created_utc", "first_trading_day", "last_trading_day", "trading_days_in_study", "risk_free_source"]}, indent=2))

# %% [markdown]
# ## 6. Download the zip
#
# In Colab the zip downloads to your computer now. Keep it for notebook 02.
# If the download does not start, open the folder icon on the left, right-click `capstone_data_snapshot.zip` and choose Download.

# %%
try:
    from google.colab import files as colab_files
    colab_files.download(ZIP_NAME)
except Exception as error:
    print("Not running in Colab, or the browser blocked the download:", error)
    print("The zip is here:", os.path.abspath(ZIP_NAME))
