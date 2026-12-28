# Technical Documentation: Global Economic Events and Portfolio Performance

**Authors:** Aryaman Gunjha, Jayshree Jaiswal, Kimsi Sapra, Riya Jain, Yash Handuja

**Project:** TalentSprint capstone — *Analysing the Effects of Global Economic Events on Portfolio Performance*  
**Status:** Both notebooks have run in Google Colab. The data snapshot was created 2026-12-22T12:10:36Z and the results were exported 23 December 2026\. Section 9 records that run. Public data only; no personal data.

# 1\. What Each Notebook Does

- **`01_data_download.ipynb` (14 cells: 7 text, 7 code):** Installs `yfinance` (2); sets dates/tickers (3–4); fetches daily Yahoo Finance prices for 20 stocks and 9 market series with 3 retries and `5*attempt`s backoff (5–6); fetches FRED `DTB3` with `^IRX` fallback (7–8); runs hard/soft checks and builds `ticker_summary.csv` (9–10); writes CSVs, SHA-256 hashes, `manifest.json`, and `capstone_data_snapshot.zip` (11–12); downloads zip (13–14).  
- **`02_analysis.ipynb` (23 cells: 12 text, 11 code):** Runs offline on the frozen zip: loads settings, extracts zip, checks hashes and pre-fill coverage (2–5); builds buy-and-hold Portfolios A/B, saving `chart_1_portfolio_value.png` (6–7); computes risk, yearly returns, and weight drift, saving `chart_2_drawdown.png` and `chart_3_weights_drift.png` (8–11); runs four-shock event study (S1–S2), saving `chart_4_event_study.png` (12–13); tests Main long-AI-boom hypothesis via compounded return, HAC regressions, and risk tests (14–15); computes 21-day rolling correlations (S3), saving `chart_5_correlation.png` (16–17); trains stress-week models (S4; 18–19); optimises starting weights (S5; 20–21); exports `capstone_results.zip` (22–23).

# 2\. How to Run in Google Colab

1. Download `01_data_download.ipynb` and `02_analysis.ipynb`.  
2. In `colab.research.google.com`, use **File \> Upload notebook** for `01_data_download.ipynb`, then **Runtime \> Run all** (\~1 min, once).  
3. Download `capstone_data_snapshot.zip` (if blocked, open the left folder icon, right-click, choose **Download**) and keep it unchanged.  
4. In a clean runtime, upload `02_analysis.ipynb` and click **Runtime \> Run all**.  
5. When Cell 5 prompts, upload `capstone_data_snapshot.zip` (any uploaded `.zip` is renamed). Locally, place it beside the notebook.  
6. After Cell 23, download `capstone_results.zip` (or use the printed local path).

# 3\. Input and Output Files

**Notebook 01 outputs / Notebook 02 inputs (`capstone_data_snapshot.zip`, from `capstone_data/`; 7 files, or 8 if FRED succeeds):**

- `stocks_adj_close.csv` (dividends+splits adjusted), `stocks_close.csv` (splits only), `stocks_volume.csv`: 20 stocks, index `date` (timezone-naive).  
- `market_adj_close.csv`, `market_close.csv`: 9 series (`^SP500TR`, `SPY`, `RSP`, `^GSPC`, `^VIX`, `^TNX`, `^IRX`, `CL=F`, `BZ=F`).  
- `ticker_summary.csv`: index `ticker`; columns `name`, `portfolio`, `first_price_date`, `missing_days`, `first_adj_close`, `last_adj_close`.  
- `risk_free_dtb3.csv` *(optional)*: FRED `DTB3` (written only when `>=1000` non-null rows).  
- `manifest.json`: `created_utc` (`2026-12-22T12:10:36Z` in this run), `source`, download/study/trading dates, `trading_days_in_study`, `portfolio_a`, `portfolio_b`, `market_series`, `event_dates`, `risk_free_source`, `warnings`, `packages` (`python`, `yfinance`, `pandas`, `numpy`), and `files` (`rows`, `columns`, `sha256`).  
- Notebook 02 reads only `manifest.json`, `stocks_adj_close.csv`, `market_adj_close.csv`, `market_close.csv`, and (if listed in `manifest.json`) `risk_free_dtb3.csv`.

**NB02 outputs (`capstone_results.zip`, from `capstone_results/`; 24 files):**

- `capstone_results.xlsx`: 17 sheets (`openpyxl`, `sheet[:31]`; max 21).  
- `tables/<sheet>.csv`: one CSV per Excel sheet (17 files), holding the same values.  
- `key_numbers.json`: 49 scalar keys \+ `verdicts` (50 total), incl. `boom_return_A`, `boom_return_B`, `weights_optimiser_notes`; `json_safe` (`NaN`→`null`), `allow_nan=False`.  
- PNGs (150 DPI): `chart_1_portfolio_value.png`, `chart_2_drawdown.png`, `chart_3_weights_drift.png`, `chart_4_event_study.png`, `chart_5_correlation.png`.

# 4\. Fixed Settings

- **NB01:** `DOWNLOAD_START="2020-06-01"`, `DOWNLOAD_END_EXCLUSIVE="2026-12-01"`, `STUDY_START="2021-01-01"`, `STUDY_END="2026-11-30"`, `OUT_DIR="capstone_data"`, `ZIP_NAME="capstone_data_snapshot.zip"`; `MARKET` (9 series), `EVENT_DATES` (4 shocks); `yf.download` (`auto_adjust=False`, `actions=False`, `progress=False`, `group_by="column"`, `threads=False`); 3 retries (`5*attempt`s); FRED `na_values=["."]`, min 1,000 non-null rows.  
- **NB02 (Cell 3):** `SEED=42`, `START_VALUE=10_000_000.0`, `TRADING_DAYS=252`; `ZIP_NAME="capstone_data_snapshot.zip"`, `DATA_DIR="capstone_data"`, `OUT_DIR="capstone_results"`; `STUDY_START`/`STUDY_END` (first trading day `2021-01-04`, last `2026-11-30`, 1,484 trading days in this run). Suppresses `FutureWarning`; initialises `RESULTS={}`, `KEY={}`, `VERDICTS={}` (dict avoids duplicate rows on re-run).  
- **Portfolios:** `PORTFOLIO_A`\=`[MSFT, JPM, JNJ, PG, XOM, CAT, AMZN, NEE, VZ, LIN]` (10 sectors, no real estate); `PORTFOLIO_B`\=`[NVDA, AAPL, AVGO, AMD, INTC, ORCL, CRM, ADBE, TSM, ASML]` (10 tech; `TSM`/`ASML` US-listed); `STOCKS=PORTFOLIO_A+PORTFOLIO_B`.  
- **`SHOCKS` (`SHOCK_SHORT`):** `Russia-Ukraine invasion` `2022-02-24` (`ukraine`); `Israel-Hamas war` `2023-10-09` (`israel_hamas`); `US Liberation Day tariffs` `2025-04-03` (`tariffs`); `Strait of Hormuz crisis` `2026-03-02` (`hormuz`).  
- **Regimes:** `BOOM_START=2022-11-30` (long AI boom), `BOOM_START_SENSITIVITY=2023-05-24`, `RATE_HIKES=(2022-03-16, 2023-07-31)`.  
- **Event windows (trading days):** `EST_START=120`, `EST_END=11` (−120 to −11), `PRIMARY_WINDOW=(0, 5)`, `LONG_WINDOW=(0, 20)`, `PLACEBO_GAP=25`.  
- **ML, weights, alpha:** `TRAIN_END=2023-12-31`, `STRESS_QUANTILE=0.15`, `WEIGHT_MIN=0.02`, `WEIGHT_MAX=0.20`, `ALPHA=0.05`.  
- **Later-cell constants (NB02):** `ffill(limit=5)` (Cell 5); HAC `maxlags=5` (Cell 15); `CORR_WINDOW=21`, `np.quantile(..., 0.75)` cutoff (Cell 17); `W-FRI`, 20-day rolling vol, 1-day market lag, fixed 15% base-rate baseline, `LogisticRegression(C=0.5, max_iter=1000)` (VIX-only default `C`), `RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=5, random_state=42)`, bootstrap `block=4`, `reps=500` (Cell 19); `SLSQP` (`maxiter=1000`, `ftol=1e-9`), annualised `max_sharpe`, `LedoitWolf` (Cell 21).

# 5\. Excel Data Dictionary (`capstone_results.xlsx`)

Listed in `SHEET_ORDER`. Only `risk_summary`, `yearly_returns`, `weights_drift`, and `daily_values` export their index (`index=True`). Where shown, `benchmark_label` is `"S&P 500 total return"` (`^SP500TR`) or `"SPY (adjusted S&P 500 ETF)"` (`SPY`).

1. **`verdicts`:** `hypothesis`; `verdict` (`Supported`, `Mixed` \[reason appended for Main\], `Not supported`); `evidence` (ordered `Main`, `S1`–`S5`).  
2. **`settings`:** `setting`; `value` (resolved settings, snapshot UTC timestamp, shock dates).  
3. **`risk_summary`** *(unnamed index: `Portfolio A`, `Portfolio B`, `benchmark_label`)*: `total_return`; `cagr`; `volatility` (annualised, `ddof=1`); `sharpe` (mean excess ÷ total-return std × √252); `max_drawdown`; `var_95_daily` (negated 5th percentile); `worst_day`; `best_day`; `beta`; `days`.  
4. **`yearly_returns`** *(index: `year`)*: `Portfolio A`; `Portfolio B`; `benchmark_label`.  
5. **`weights_drift`** *(index: ticker plus `effective number of stocks`, `share of top two stocks`; blank header after concat)*: `portfolio`; `start`; `before the AI boom` (`<BOOM_START`); `end of 2023` (`<=TRAIN_END`); `end`.  
6. **`event_study`:** `event`; `date_used`; `series` (`Portfolio A`, `Portfolio B`, `B minus A`); `raw_move_0_5`; `market_move_0_5`; `car_0_5`; `placebo_p` (1,134 placebo windows in this run); `holm_p` (12 rows); `significant_after_holm`; `car_day_0`; `car_0_20`; `raw_move_0_20`.  
7. **`boom_before_during`:** `period`; `series` (`Portfolio A`, `Portfolio B`, `benchmark_label`); `from`; `to`; `days`; `compounded_return`; `yearly_return`; `volatility`; `max_drawdown`; `beta_raw_returns`.  
8. **`boom_gap_regression`:** `step` (`1 flags only`, `2 plus market`, `3 plus VIX, yield, oil`); `boom_coef_daily`; `boom_coef_yearly` (×252); `boom_p` (HAC); `r_squared`; `observations`.  
9. **`boom_risk_tests`:** `test`; `value`; `p_value` (6 rows: B vol before/during \[Brown–Forsythe\]; B excess-return beta before and change on regression sample \[HAC\]; B and A compounded boom returns).  
10. **`boom_regression_terms`:** `step`; `term`; `coef`; `std_error` (HAC); `p_value`.  
11. **`correlation_in_shocks`:** `event`; `all 20 stocks: shock window`; `all 20 stocks: normal median`; `all 20 stocks: percentile`; `within A: shock window`; `within A: normal median`; `within A: percentile`; `within B: shock window`; `within B: normal median`; `within B: percentile`.  
12. **`ml_split`:** `portfolio`; `training_weeks`; `stress_weeks_in_training`; `stress_cut_off_weekly_return`; `test_weeks`; `stress_weeks_in_test`.  
13. **`ml_scores`:** `portfolio`; `design` (`single split`/`walk-forward`); `model` (`Base rate`, `VIX only`, `Logistic regression`, `Random forest`); `roc_auc`; `roc_auc_low`; `roc_auc_high`; `pr_auc`; `brier`; `test_weeks`; `stress_weeks_in_test`.  
14. **`ml_logistic_inputs`:** `portfolio`; `input` (`ret_1w`, `ret_4w`, `vol_4w`, `drawdown`, `vix`, `vix_chg_1w`, `yield10_chg_4w`, `oil_ret_4w`, `mkt_ret_4w`); `standardised_coefficient`.  
15. **`weights_chosen`:** `portfolio`; `ticker`; `Equal weights`; `Minimum-risk weights`; `Best-Sharpe weights`; `Held since 2021 (drifted)`.  
16. **`weights_test`:** `portfolio`; `scheme`; `from`; `to`; `final_value`; `total_return`; `volatility`; `sharpe`; `max_drawdown`.  
17. **`daily_values`** *(index: `date`)*: `value_A`; `value_B`; `benchmark_value`; `return_A`; `return_B`; `return_market`.

# 6\. Built-In Checks and Key Verdict Rules

- **NB01:** Hard checks: 20 unique tickers; `MultiIndex`, field, and ticker presence; every stock has data, a day-one price, no gap over 5 trading days and no price at or below zero; `first_day<=2021-01-05` and `last_day>=2026-11-23`; at least 95% coverage for `SPY`, `^VIX`, `^TNX` and `CL=F`, and for `^IRX` if FRED fails; a day-one `SPY` price if `^SP500TR` is unusable. Soft warnings (saved in `manifest.json`): `last_day!=STUDY_END`, missing days per stock, non-trading `EVENT_DATES`, daily `|return|>50%`, `^SP500TR<95%`. FRED with fewer than 1,000 values is not a warning: the notebook falls back to ^IRX and records it in risk\_free\_source.  
- **NB02 Cell 5:** Asserts zip exists, SHA-256 matches `manifest.json`, 20 tickers exist, zero `NaN` after `ffill(limit=5)`, `>=95%` **pre-fill** coverage for benchmark, `SPY`, `^VIX`, `^TNX`, `CL=F`, and positive day-one benchmark price. Switches `^SP500TR`→`SPY` if missing, `<95%`, or day-one `NaN`. Reads `risk_free_dtb3.csv` only if in `MANIFEST["files"]`. In this run: benchmark `^SP500TR` (no switch); risk-free source Yahoo `^IRX`, because FRED could not be reached.  
- **NB02 Cells 7, 13, 19, 21:** 20 unique tickers, day-one value within USD 0.01, weights sum to 1.0 (day-one 0.10). Event history bounds; placebo `[p, p+5]` must stay strictly outside `[e−25, e+25]` of every shock. Drops unfinished trailing week; asserts `train["target_date"].max()<test.index.min()`; walk-forward isolates `target_date<year_start`. Weights assert `abs(w.sum()−1.0)<1e-8`; SLSQP early stop logs to `weights_optimiser_notes` (`none` in this run) instead of halting, replacing any `NaN` with `1/n`.  
- **Verdict rules:** Main needs Part 1 (`boom_return_B>boom_return_A` and step-1 boom slope `>0`, `p<0.05`) and Part 2 (B vol or beta rose, `p<0.05`). S1: A beats B (0–5 raw) in `≥3/4` shocks. S2 ("abnormal returns around the shocks differ from zero"): `≥1/8` portfolio CARs `holm_p<0.05`. S3: `all 20 stocks: shock window >` 75th normal quantile in `≥3/4` shocks (`nanmean` over upper triangle). S4: single-split logistic ROC-AUC `>` VIX-only and bootstrap low `>0.5` for both portfolios. S5: min-risk lower vol and `≥` Sharpe vs equal for both.

# 7\. Packages Used

- **NB01:** stdlib (`datetime`, `hashlib, io, json, os, platform`, `sys`, `time`, `zipfile`), `numpy`, `pandas`, `requests, yfinance (upgraded via pip, unpinned)`, optional `google.colab.files`.  
- **NB02:** stdlib (`hashlib`, `json`, `os`, `warnings`, `zipfile`), `matplotlib`, `numpy`, `pandas`, `statsmodels`, `scipy`, `scikit-learn`, `openpyxl`, optional `google.colab.files`.  
- **Versions recorded by the data run (`manifest.json`):** Python 3.13.18, `yfinance` 1.9.0, `pandas` 2.2.3, `numpy` 2.4.6. The analysis notebook does not record its package versions.

# 8\. Known Limits

- Hindsight-selected baskets; B confounds concentration with technology (associations only). No real estate in A; `TSM`/`ASML` add currency/time-zone exposure; mega-caps overlap S\&P 500 (`RSP` unused in NB02).  
- Buy-and-hold: no rebalancing, costs, or taxes; drift shifts risk over time.  
- Small sample (4 shocks, few stress weeks); overlapping placebos make p-values approximate; Russia–Ukraine 0–20 overlaps 16 Mar 2022 hike start; Holm adjusts 12 rows, S2 checks 8; Step 3 controls are event channels; Sharpe uses total-return std; unfilled RF becomes `0.0`; non-significant ≠ no change.  
- Fixed ML hyperparameters; no PR-AUC/Brier ranges; single 2024–2026 weight test without turnover cost; early-stopped SLSQP uses best iterate; post-clip renormalisation may nudge bounds.  
- Results come from one run. A second run from the frozen snapshot has not been done; section 9 lists the figures that were recomputed separately. `yfinance` is unpinned (the run used 1.9.0); NB02 zips capstone\_results/ without clearing stale files. GARCH, Fama–French, and geopolitical risk index stay deferred.

# 9\. Run Record

- **Data snapshot:** created `2026-12-22T12:10:36Z`; source "Yahoo Finance via yfinance; FRED for DTB3"; 6 data files plus `manifest.json`; warnings logged: 0\.  
- **Study window:** `2021-01-04` to `2026-11-30`, 1,484 trading days.  
- **Benchmark:** `^SP500TR` (S\&P 500 total return). **Risk-free rate:** Yahoo ^IRX (backup). FRED could not be reached.  
- **Event study:** 1,134 placebo windows. **Optimiser notes:** `none`.  
- **Outputs:** `capstone_results.zip` with 24 files: `capstone_results.xlsx` (17 sheets), `key_numbers.json` (50 keys), five charts and 17 CSV tables.  
- **Run:** every code cell ran in order with no errors: 7 in notebook 01 and 11 in notebook 02\. The FRED request timed out after 30 seconds. The benchmark's daily returns have a correlation of 0.9985 with SPY.  
- **Independent check:** 307 figures recomputed from the snapshot prices with separate code all match the results files. They cover the daily portfolio and benchmark values for all 1,484 days, the risk summary except the 95% VaR, yearly returns, weight drift, the before-and-during boom table, the raw and market moves in the event study, the correlation table, and the weight test for the listed weights.  
- **Not recomputed:** regression estimates and p-values, event-study abnormal returns and placebo p-values, model scores, and the optimiser's choice of weights. These rest on the notebook run alone.

| Snapshot file | Rows | Columns | SHA-256 |
| :---- | ----: | ----: | :---- |
| `stocks_adj_close.csv` | 1,634 | 20 | `e2a5b9696b07102a8b22cd3415b58c7e24550843d308bad5b1ab0e501f325686` |
| `stocks_close.csv` | 1,634 | 20 | `f5ecce6505ee769635119f74e32a389bbda0a7fab7d36acf5e57bfd3e9dd48c1` |
| `stocks_volume.csv` | 1,634 | 20 | `2f96ff50798b8479f4cd8d2de83ef14b967fcf01b6aad75365088234c7b66677` |
| `market_adj_close.csv` | 1,640 | 9 | `ed8a3adcc1a9589721fda625380e3284b110e45feb995eda5b78e205bfc73bff` |
| `market_close.csv` | 1,640 | 9 | `4d617944635bbccd0279c31c7788dd6d9e70dd0c52828c3579ce0327140bdbd3` |
| `ticker_summary.csv` | 20 | 6 | `32121e3c690f59bed1c7a47f62080edcebe13b3e70b16cfd8180b164c04fcbd6` |

**Verdicts from the `verdicts` sheet:**

| Hypothesis | Verdict | Evidence |
| :---- | :---- | :---- |
| Main: in the long AI boom, B gained much more than A, and B became riskier | Mixed: B became riskier, but its extra gain over A is not statistically clear | Boom return: B 302%, A 86%. Change in the daily B-minus-A gap against before the boom: 37.6 percentage points a year (p \= 0.074). B volatility 32.6% before, 35.4% during (p \= 0.806). Beta change 0.37 (p \= 0.000). |
| S1: A falls less than B during shocks | Not supported | A's six-day move was better than B's in 1 of 4 shocks. |
| S2: abnormal returns around the shocks differ from zero | Supported | 2 of 8 portfolio CARs are significant after the Holm correction. |
| S3: stocks move together more during shocks | Not supported | Average correlation was above the 75th percentile of normal windows in 1 of 4 shocks. |
| S4: a model beats simple baselines at flagging stress weeks | Mixed | Logistic regression beat the VIX-only baseline with a range above 0.5 for 1 of 2 portfolios. |
| S5: optimised weights beat equal weights on unseen data | Not supported | Minimum-risk weights had lower volatility and no lower Sharpe ratio for 0 of 2 portfolios. |

