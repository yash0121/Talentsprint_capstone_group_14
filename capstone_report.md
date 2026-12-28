# Analysing the Effects of Global Economic Events on Portfolio Performance

**Authors:** Aryaman Gunjha, Jayshree Jaiswal, Kimsi Sapra, Riya Jain, Yash Handuja

**Project:** TalentSprint Data Analytics Capstone  
**Study Period:** 4 January 2021 to 30 November 2026 (1,484 US trading days)  
**Results source:** `capstone_results.zip`, exported 23 December 2026 from the data snapshot created 22 December 2026 (12:10 UTC). Every figure below is copied from `key_numbers.json` or the tables in Appendix A.

# Executive Summary

This capstone compares two USD 10 million US equity portfolios across four global shocks and the long artificial intelligence (AI) boom from January 2021 to November 2026\. Portfolio A holds one company from each of ten sectors; Portfolio B holds ten technology companies. Both invest USD 1 million per stock on day one and hold with no rebalancing.

From 4 January 2021 to 30 November 2026, Portfolio A ended at USD 23,533,175 (total return 135.33%, volatility 14.10%, Sharpe 0.87, maximum drawdown \-15.63%); Portfolio B ended at USD 38,590,223 (total return 285.90%, volatility 34.52%, Sharpe 0.74, maximum drawdown \-47.95%). Full comparisons against `^SP500TR` appear in Table A3.

During the long AI boom (from 30 November 2022), the Main Hypothesis is **Mixed**: Portfolio B became riskier (volatility 32.55% to 35.42%, $p\ =\ 0.806$; beta shift 0.37, $p\ <\ 0.001$), yet its extra gain over Portfolio A (302.41% vs. 86.40%; gap shift \+37.55 percentage points a year, $p\ =\ 0.074$) did not clear both return conditions. Two points keep this precise. The risk finding rests on market beta: the rise in B's volatility is not statistically clear, while the rise in its beta is. And Portfolio B did finish far ahead of Portfolio A, but the change in the daily gap missed the 5% significance threshold. Verdicts for S1–S5 appear in Table A1.

All findings describe associations for two retrospective case studies, not causal proof or general laws of diversification.

# 1\. Introduction and Research Question

Global markets experience sudden disruptions—wars, tariffs, and energy shocks—alongside multi-year regimes such as rate hikes and technology booms. Comparing a ten-sector basket with a concentrated technology basket across both offers a transparent case study in portfolio analytics.

> **Research Question:** How did a ten-sector buy-and-hold portfolio (Portfolio A) and a ten-stock technology buy-and-hold portfolio (Portfolio B) behave in return, risk, correlation, stress predictability, and weight efficiency across major global shocks (2022–2026) and the long AI boom?

Six hypotheses and exact verdict rules were locked before running any code:

- **Main:** During the long AI boom (from 30 November 2022), Portfolio B gained much more than Portfolio A, and Portfolio B became riskier.

- **S1:** Portfolio A falls less than Portfolio B during short-window shocks.

- **S2:** Abnormal returns around the shocks differ from zero (non-causal).

- **S3:** Stocks move together more strongly during shock windows than in normal periods.

- **S4:** A machine-learning model beats simple baselines at flagging next-week stress weeks.

- **S5:** Optimised starting weights from 2021–2023 beat equal weights on unseen 2024–2026 data.

Both baskets are retrospective case studies chosen with hindsight. Because Portfolio B is both concentrated and technology-only, concentration cannot be separated from sector exposure.

# 2\. Data and Sources

All data are public market and macroeconomic series; no personal data are used.

## 2.1 Public Series and Frozen Snapshot (Notebook 01\)

Data download (Notebook 01\) is separated from analysis (Notebook 02). Notebook 01 downloads daily data from `2020-06-01` through exclusive end `2026-12-01` (a run-in window before `2021-01-01` to `2026-11-30`) via `yfinance` (`auto_adjust=False`, up to three retries when tickers return empty), strips timezones, and deduplicates to one row per calendar day:

- **Equities (Yahoo Finance):** Dividend- and split-adjusted closes (`stocks_adj_close.csv`), split-only closes (`stocks_close.csv`), volume (`stocks_volume.csv`), and `ticker_summary.csv` for 20 stocks. Adjusted closes treat dividends as reinvested in the same stock.

- **Market and Macro (Yahoo Finance):** Nine series in `market_adj_close.csv` and `market_close.csv`: `^SP500TR` (primary S\&P 500 Total Return benchmark), `SPY` (cross-check and fallback), `RSP`, `^GSPC`, `^VIX` (volatility index), `^TNX` (10-year Treasury yield), `^IRX` (13-week T-bill backup), `CL=F` (WTI crude), and `BZ=F`.

- **Risk-Free Rate (FRED, Yahoo Fallback):** Daily 3-month Treasury bill rate (`DTB3`, fetched via HTTP with a 30-second timeout, requiring `>= 1,000` values reaching at least November 2026\) in `risk_free_dtb3.csv`, converted to a simple daily rate (`annual / 100 / 252`). If absent from `manifest.json`, Notebook 02 falls back to `^IRX`. In this run FRED could not be reached, so the risk-free rate is the Yahoo `^IRX` series.

Notebook 01 enforces hard checks—day-one stock prices, `<= 5`\-day stock gaps, positive stock prices, and `>= 95%` pre-fill study-day coverage on `SPY`, `^VIX`, `^TNX`, `CL=F` (plus `^IRX` if FRED fails)—and logs soft warnings for `> 50%` single-day moves or non-trading event dates, zipping only current-run tables and `manifest.json` (with SHA-256 checksums) into `capstone_data_snapshot.zip`.

Notebook 02 verifies every checksum on load, forward-fills stock gaps up to 5 days, enforces `>= 95%` pre-fill coverage on benchmark, `SPY`, `^VIX`, `^TNX`, and `CL=F` plus a positive day-one benchmark price, and aligns market series onto the stock trading calendar (1,484 days, 4 January 2021 to 30 November 2026). If `^SP500TR` is missing, covers `< 95%` before fill, or lacks a day-one price, the benchmark and label switch automatically from `"S&P 500 total return"` (`^SP500TR`) to `"SPY (adjusted S&P 500 ETF)"` (`SPY`). In this run no switch was needed and the benchmark is `^SP500TR`. Frozen settings appear in Table A2.

## 2.2 Locked Events and Regimes

Each shock is dated to the first US trading session that could react:

| Event | Type | Date / Window | Analytical Role and Note |
| :---- | :---- | :---- | :---- |
| Russia–Ukraine invasion | Shock | 24 Feb 2022 | First US session after invasion; first US rate hike falls 14 trading days later (overlapping descriptive 20-day window). |
| US rate-hike cycle | Regime | 16 Mar 2022 – 31 Jul 2023 | Regression control flag separating tightening from the AI boom. |
| Long AI boom | Regime | From 30 Nov 2022 | ChatGPT launch (sensitivity: 24 May 2023); tested in Main Hypothesis. |
| Israel–Hamas war | Shock | 9 Oct 2023 | First US session after Saturday 7 Oct 2023 outbreak. |
| US "Liberation Day" tariffs | Shock | 3 Apr 2025 | First US session after 2 Apr 2025 post-close announcement. |
| Strait of Hormuz crisis | Shock | 2 Mar 2026 | First US session after 28 Feb 2026 US–Israeli strikes on Iran. |

# 3\. The Two Portfolios

On 4 January 2021, each portfolio puts USD 1,000,000 (10%) into each of ten stocks and holds fixed shares without rebalancing. Portfolio A covers ten of eleven standard GICS sectors (omitting Real Estate). Portfolio B holds ten technology firms; Intel (`INTC`) was included intentionally as a legacy semiconductor name, while US-listed foreign companies TSMC (`TSM`) and ASML (`ASML`) add modest currency and time-zone exposure. All 20 tickers are distinct.

| \# | Portfolio A (Ten Sectors) | Ticker | Sector | Portfolio B (Technology) | Ticker | Sector (Sub-Industry) |
| :---: | :---- | :---: | :---- | :---- | :---: | :---- |
| 1 | Microsoft | MSFT | Information Technology | NVIDIA | NVDA | Information Technology (Semiconductors) |
| 2 | JPMorgan Chase | JPM | Financials | Apple | AAPL | Information Technology (Hardware) |
| 3 | Johnson & Johnson | JNJ | Health Care | Broadcom | AVGO | Information Technology (Semiconductors) |
| 4 | Procter & Gamble | PG | Consumer Staples | Advanced Micro Devices | AMD | Information Technology (Semiconductors) |
| 5 | Exxon Mobil | XOM | Energy | Intel | INTC | Information Technology (Semiconductors) |
| 6 | Caterpillar | CAT | Industrials | Oracle | ORCL | Information Technology (Enterprise Software) |
| 7 | Amazon | AMZN | Consumer Discretionary | Salesforce | CRM | Information Technology (Enterprise Software) |
| 8 | NextEra Energy | NEE | Utilities | Adobe | ADBE | Information Technology (Application Software) |
| 9 | Verizon Communications | VZ | Communication Services | TSMC (US-listed) | TSM | Information Technology (Foundry) |
| 10 | Linde | LIN | Materials | ASML Holding (US-listed) | ASML | Information Technology (Equipment) |

# 4\. Method

Subsections 4.1 to 4.7 mirror Notebook 02 sections 2 to 8\. All settings, significance levels ($\alpha \ =\ 0.05$), seed (`SEED = 42`), and verdict rules are locked beforehand. Notebook 02 exports every table to `capstone_results.xlsx` and `tables/<sheet>.csv`, plus `key_numbers.json` (`allow_nan=False`, 50 keys) and five charts in `capstone_results.zip`.

## 4.1 Building the Buy-and-Hold Portfolios (Notebook Section 2\)

Day-one share counts equal $\text{USD\ }1,000,000/{P}_{i,0}$. Daily value sums fixed shares times adjusted prices; `^SP500TR` scales from USD 10,000,000. Simple daily returns (${R}_{t}\ =\ {V}_{t}/{V}_{t\ -\ 1}\ -\ 1$) aggregate linearly across weights, with gap ${\text{GAP}}_{t}\ =\ {R}_{B,t}\ -\ {R}_{A,t}$. Assertions verify 20 unique tickers, USD 10,000,000 start, 10% initial weights, and daily weights summing to 100% (Table A17, `chart_1_portfolio_value.png`).

## 4.2 Return, Risk, and Weight Drift (Notebook Section 3\)

Full-sample metrics (Table A3) and calendar-year returns (Table A4) report total return, 252-day CAGR, annualised volatility, Sharpe ratio (mean daily excess return over daily std, times $\sqrt{252}$), maximum drawdown (`chart_2_drawdown.png`), 95% daily VaR (negative 5th percentile), worst/best day, and beta.

Section 3 snapshots buy-and-hold weights at four dates (start, pre-boom, end of 2023, end) in Table A5 (`chart_3_weights_drift.png`), reporting top-two share and effective number of stocks (${N}_{\text{eff}}\ =\ 1/\sum\limits_{}^{}{w}_{i}^{2}$, falling from 10 toward 1 as one stock dominates).

## 4.3 Event Study for Global Shocks (Notebook Section 4\)

For each shock, OLS fits ${R}_{p,t}\ =\ {\alpha }_{p}\ +\ {\beta }_{p}{R}_{M,t}\ +\ {\varepsilon }_{p,t}$ over trading days $\ -\ 120$ to $\ -\ 11$ for A, B, and `GAP`. Over the primary window (days 0 to $\ +\ 5$), daily abnormal returns sum to ${\text{CAR}}_{\left[{0,\ +\ 5}\right]}$; raw 6-day moves appear beside CAR, while day 0 and days 0 to $\ +\ 20$ are descriptive only.

Because one shock is one observation, inference uses non-event placebo windows: every 6-day window `[p, p+5]` fully outside `[e - 25, e + 25]` around all shocks (1,134 windows). Two-sided empirical $p$\-values $\left({1\ +\ #\{|{\text{CAR}}_{\text{placebo}}|\ ≥\ |{\text{CAR}}_{\text{shock}}|\}}\right)/\left({1\ +\ {N}_{\text{placebo}}}\right)$ are approximate because windows overlap, and Holm step-down correction (`holm_p`) adjusts across all 12 tests (4 shocks $\ ×{\ }$ 3 series).

**Verdict Rules:** S1 is *Supported* if A's raw 6-day move beats B's in at least 3 of 4 shocks (*Mixed* if 2; else *Not supported*). S2 (non-causal: abnormal returns around shocks differ from zero) is *Supported* if at least 1 of 8 portfolio CARs has `holm_p < 0.05` (else *Not supported*).

## 4.4 Testing the Main Hypothesis on the Long AI Boom (Notebook Section 5\)

From 30 November 2022, *Supported* requires both parts:

- **Part 1 (Relative Gain):** Period metrics—including `beta_raw_returns`—appear in Table A7. Daily ${\text{GAP}}_{t}$ is regressed on `boom`, `rate_hikes`, and four 6-day shock flags with Newey–West HAC errors (5 lags) in three steps (Table A8, full terms Table A10): (1) flags only, (2) plus `mkt_excess`, and (3) plus daily changes in VIX (`d_vix`), 10-year yield (`d_yield10`), and oil (`oil_ret`)—read cautiously as what remains beyond those macro channels. Step 1 is re-run from 24 May 2023 as a sensitivity check. Part 1 holds only if **both** `boom_return_B > boom_return_A` **and** Step 1's `boom` flag is positive ($p\ <\ 0.05$), since a wider daily gap alone does not prove B finished ahead.

- **Part 2 (Portfolio B Risk):** Comparing B against itself (Table A9, six rows), Section 5 runs a Brown–Forsythe (median-centred Levene) volatility test and a HAC interaction regression (`boom * mkt_excess`) for excess-return beta change. A non-significant test means the data cannot tell, not that risk was unchanged. Under buy-and-hold, risk shifts also reflect weight drift.

**Verdict Rule:** Part 2 holds if B's volatility or excess-return beta rose ($p\ <\ 0.05$). Both parts: `"Supported"`; Part 1 only: `"Mixed: B gained more than A, but there is no statistically clear rise in B's risk"`; Part 2 only: `"Mixed: B became riskier, but its extra gain over A is not statistically clear"`; neither: `"Not supported"`.

## 4.5 Pairwise Correlation During Shocks (Notebook Section 6\)

Over every rolling 21-trading-day window, Section 6 takes `np.nanmean` of upper-triangle pairwise correlations across all 20 stocks, within A, and within B, ranking each shock window (days 0 to $\ +\ 20$) against normal windows starting more than 21 trading days from any shock (Table A11, `chart_5_correlation.png`).

**Verdict Rule (S3):** *Supported* if all-20-stocks shock correlation exceeds the 75th percentile (`np.quantile(..., 0.75)`) of normal windows in at least 3 of 4 shocks (*Mixed* if 2; else *Not supported*).

## 4.6 Machine-Learning Stress-Week Classifier (Notebook Section 7\)

Section 7 predicts whether next Friday-ending week falls below the 15th percentile of training weekly returns ("stress week"), separately for A and B, using nine week-end predictors (1-week/4-week portfolio returns, 20-day volatility, drawdown, VIX level and 1-week change, 4-week yield change, 4-week oil return, and 4-week market return, with external series lagged one trading day).

The primary **single split** trains through 31 December 2023 and tests on 2024–2026 (deciding S4), dropping the straddling week and fitting the 15% cut-off and scaling on training data only. A secondary **walk-forward** check re-fits annually on prior weeks. Four fixed models are compared: fixed 15% **Base rate** (`STRESS_QUANTILE`), **VIX-only** logistic regression, nine-feature standardised **Logistic regression** ($C\ =\ 0.5$, primary), and shallow **Random forest** (300 trees, `max_depth = 3`, `min_samples_leaf = 5`, seed 42), scored on ROC-AUC (4-week block-bootstrap 95% intervals, 500 draws), PR-AUC, and Brier score (Table A13).

**Verdict Rule (S4):** On the single split, a portfolio passes if logistic regression ROC-AUC beats VIX-only and its lower 95% bound exceeds 0.50. Both: *Supported*; one: *Mixed*; neither: *Not supported*.

## 4.7 Out-of-Sample Weight Optimisation (Notebook Section 8\)

Using 2021–2023 daily stock returns inside each portfolio separately, Section 8 fits a **Ledoit–Wolf shrinkage covariance matrix** and solves 2%–20% constrained weights via `SLSQP` (`ftol = 1e-9`; early stops logged in `weights_optimiser_notes`): **minimum-risk** (primary) and **best-Sharpe** (annualised, secondary). On day one of 2024, equal, minimum-risk, and best-Sharpe weights each start at USD 10,000,000 and hold buy-and-hold beside the drifted 2021 portfolio (Table A15, Table A16).

**Verdict Rule (S5):** Minimum-risk beats equal weights if 2024–2026 volatility is lower and Sharpe is not lower. Both portfolios: *Supported*; one: *Mixed*; neither: *Not supported*.

# 5\. Results

Each verdict below is quoted exactly from the notebook's `verdicts` table (Table A1). The rules behind them were fixed in Section 4 before the code ran.

## 5.1 Overall Performance, Risk, and Weight Drift

From 4 January 2021 to 30 November 2026 (1,484 days), Portfolio A moved from USD 10,000,000 to USD 23,533,175 and Portfolio B to USD 38,590,223. Full metrics against `^SP500TR` appear in Table A3, yearly returns in Table A4, wealth paths in `chart_1_portfolio_value.png`, and drawdowns in `chart_2_drawdown.png`:

- **Portfolio A:** return 135.33%, volatility 14.10%, Sharpe 0.87, drawdown \-15.63%.

- **Portfolio B:** return 285.90%, volatility 34.52%, Sharpe 0.74, drawdown \-47.95%.

| Series | Total return | Yearly growth (CAGR) | Volatility | Sharpe | Maximum drawdown | Beta |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: |
| Portfolio A | 135.33% | 15.65% | 14.10% | 0.87 | \-15.63% | 0.69 |
| Portfolio B | 285.90% | 25.79% | 34.52% | 0.74 | \-47.95% | 1.71 |
| S\&P 500 total return | 115.83% | 13.97% | 16.73% | 0.67 | \-24.49% | 1.00 |

Portfolio B ended higher, with about 2.4 times the volatility of Portfolio A and a maximum drawdown about 3.1 times as deep. Portfolio A had the higher Sharpe ratio. The benchmark grew from USD 10,000,000 to USD 21,582,664.

![Figure 1](../results/charts/chart_1_portfolio_value.png)

*Figure 1: Value of each USD 10 million portfolio and the S\&P 500 total return index. Red lines mark the four shocks and shading marks the long AI boom.*

| Year | Portfolio A | Portfolio B | S\&P 500 total return |
| :---- | ----: | ----: | ----: |
| 2021 | 25.19% | 42.66% | 30.63% |
| 2022 | 0.93% | \-35.34% | \-18.11% |
| 2023 | 12.41% | 90.31% | 26.29% |
| 2024 | 17.79% | 62.69% | 25.02% |
| 2025 | 21.44% | 36.65% | 17.88% |
| 2026 | 15.83% | \-1.11% | 8.41% |

Portfolio A was positive in every calendar year. Portfolio B's weakest year was 2022 (-35.34%) and its strongest was 2023 (90.31%). The 2026 row covers January to November only.

![Figure 2](../results/charts/chart_2_drawdown.png)

*Figure 2: Drawdown, the percentage fall of each portfolio from its previous peak.*

Weight drift snapshots appear in Table A5 (`chart_3_weights_drift.png`):

- **Portfolio A end:** top holding Exxon Mobil (`XOM`) (20.77%), effective stocks 8.22.

- **Portfolio B end:** top holding NVIDIA (`NVDA`) (30.30%), top-two share 52.39%, effective stocks 5.61.

![Figure 3](../results/charts/chart_3_weights_drift.png)

*Figure 3: Share of each stock in Portfolio A (left) and Portfolio B (right) under buy-and-hold.*

## 5.2 Main Hypothesis: The Long AI Boom

Sub-period metrics (with `beta_raw_returns`) appear in Table A7, nested HAC regressions in Table A8 (Table A10), and six risk-return tests in Table A9.

The Main Hypothesis is **Mixed** (Table A1). Part 2 held on one of its two tests: Portfolio B's market beta rose significantly, while the rise in its volatility was not statistically clear (volatility 32.55% to 35.42%, $p\ =\ 0.806$; beta shift 0.37, $p\ <\ 0.001$, alongside weight drift in Table A5). Part 1 did not clear both return conditions (302.41% vs. 86.40%; gap shift \+37.55 percentage points a year, $p\ =\ 0.074$; sensitivity \+24.40 percentage points a year, $p\ =\ 0.307$). The first condition held, because B finished well ahead of A. The second failed, because the change in the daily gap was not significant at the 5% level. This is a statement about statistical clarity, not about the size of B's gain.

| Period | Series | Dates | Compounded return | Yearly return | Volatility | Maximum drawdown | Beta (raw returns) |
| :---- | :---- | :---- | ----: | ----: | ----: | ----: | ----: |
| before the boom | Portfolio A | 2021-01-05 to 2022-11-29 | 26.25% | 13.02% | 16.47% | \-15.63% | 0.76 |
| before the boom | Portfolio B | 2021-01-05 to 2022-11-29 | \-4.10% | \-2.18% | 32.55% | \-47.95% | 1.50 |
| before the boom | S\&P 500 total return | 2021-01-05 to 2022-11-29 | 10.07% | 5.17% | 19.40% | \-24.49% | 1.00 |
| during the boom | Portfolio A | 2022-11-30 to 2026-11-30 | 86.40% | 16.94% | 12.81% | \-15.02% | 0.64 |
| during the boom | Portfolio B | 2022-11-30 to 2026-11-30 | 302.41% | 41.88% | 35.42% | \-35.10% | 1.87 |
| during the boom | S\&P 500 total return | 2022-11-30 to 2026-11-30 | 96.08% | 18.43% | 15.30% | \-18.75% | 1.00 |

On excess returns, B's beta was 1.50 before the boom and rose by 0.37 during it. With market, VIX, yield and oil controls added, the gap shift shrinks from \+37.55 to \+25.56 percentage points a year ($p\ =\ 0.137$), as shown in Table A8 (`boom_gap_regression`).

## 5.3 Sub-Hypothesis S1: Relative Shock Moves

Raw 6-day moves (`raw_move_0_5`) and descriptive 21-day moves (`raw_move_0_20`) appear in Table A6 and `chart_4_event_study.png` (left).

S1 is **Not supported** (Table A1): Portfolio A posted a better raw 6-day move than Portfolio B in fewer than two of the four shocks (Table A6), giving no consistent evidence that A fell less than B.

| Shock | Date used | Portfolio A, days 0 to \+5 | Portfolio B, days 0 to \+5 | Better move |
| :---- | :---- | ----: | ----: | :---: |
| Russia–Ukraine invasion | 2022-02-24 | 2.56% | 3.65% | B |
| Israel–Hamas war | 2023-10-09 | 2.18% | 1.70% | A |
| US "Liberation Day" tariffs | 2025-04-03 | \-8.15% | \-5.26% | B |
| Strait of Hormuz crisis | 2026-03-02 | \-2.39% | 2.15% | B |

Portfolio A had the better six-day move in 1 of 4 shocks: the Israel–Hamas war.

![Figure 4](../results/charts/chart_4_event_study.png)

*Figure 4: Raw move (left) and abnormal move, CAR (right), over trading days 0 to \+5 for each shock.*

## 5.4 Sub-Hypothesis S2: Abnormal Returns Around Shocks

Six-day CARs (`car_0_5`), approximate $p$\-values from 1,134 placebo windows (`placebo_p`), Holm-adjusted $p$\-values (`holm_p`), day-0 CARs, and 21-day CARs appear in Table A6 and `chart_4_event_study.png` (right).

S2 is **Supported** (Table A1): at least one of the eight portfolio-level 6-day CARs stayed below $\alpha \ =\ 0.05$ after Holm correction across 12 tests (Table A6), indicating abnormal movement beyond pre-shock market beta around at least one shock (an association, not causal proof).

| Shock | Series | CAR, days 0 to \+5 | Placebo p | Holm p | Significant |
| :---- | :---- | ----: | ----: | ----: | :---: |
| Russia–Ukraine invasion | Portfolio A | 0.02% | 0.988 | 1.000 | No |
| Russia–Ukraine invasion | Portfolio B | \-1.53% | 0.576 | 1.000 | No |
| Israel–Hamas war | Portfolio A | 0.97% | 0.407 | 1.000 | No |
| Israel–Hamas war | Portfolio B | \-1.50% | 0.581 | 1.000 | No |
| US "Liberation Day" tariffs | Portfolio A | \-4.08% | 0.003 | 0.026 | Yes |
| US "Liberation Day" tariffs | Portfolio B | 10.04% | 0.002 | 0.019 | Yes |
| Strait of Hormuz crisis | Portfolio A | \-2.46% | 0.044 | 0.357 | No |
| Strait of Hormuz crisis | Portfolio B | 4.61% | 0.099 | 0.691 | No |

2 of the 8 portfolio-level CARs are significant after the Holm correction, and both belong to the US "Liberation Day" tariffs shock. Portfolio A's abnormal return was \-4.08% and Portfolio B's was 10.04%. B's raw six-day move was still a fall of 5.26%; its abnormal return is positive because it fell less than its pre-shock market beta implied.

## 5.5 Sub-Hypothesis S3: Pairwise Correlation During Shocks

Twenty-one-day shock correlations, normal medians, and percentiles for all 20 stocks, within A, and within B appear in Table A11 and `chart_5_correlation.png`.

S3 is **Not supported** (Table A1): all-20-stocks pairwise correlation exceeded the 75th percentile of normal windows in fewer than two of the four shocks (Table A11), offering no consistent evidence of shock correlation spikes.

| Shock | Average correlation in shock window | Normal median | Percentile of normal windows | Above 75th |
| :---- | ----: | ----: | ----: | :---: |
| Russia–Ukraine invasion | 0.320 | 0.220 | 73.7 | No |
| Israel–Hamas war | 0.282 | 0.220 | 65.1 | No |
| US "Liberation Day" tariffs | 0.667 | 0.220 | 99.5 | Yes |
| Strait of Hormuz crisis | 0.167 | 0.220 | 33.6 | No |

Only the US "Liberation Day" tariffs shock cleared the 75th percentile. In the Strait of Hormuz crisis, correlation was below the normal median.

![Figure 5](../results/charts/chart_5_correlation.png)

*Figure 5: Average pairwise correlation over the next 21 trading days. Red lines mark the four shocks.*

## 5.6 Sub-Hypothesis S4: Stress-Week Prediction

Split counts and 15% cut-offs appear in Table A12, single-split and walk-forward metrics in Table A13, and standardised logistic weights in Table A14.

S4 is **Mixed** (Table A1): logistic regression beat VIX-only with a 95% bootstrap lower bound above 0.50 for one portfolio only—A: logistic 0.516, VIX-only 0.530, forest 0.570; B: logistic 0.637, VIX-only 0.525, forest 0.574 (Table A13).

| Single split, ROC-AUC | Logistic regression | 95% range | VIX only | Random forest | Stress weeks in test | Passes rule |
| :---- | ----: | :---: | ----: | ----: | :---: | :---: |
| Portfolio A | 0.516 | 0.377 to 0.630 | 0.530 | 0.570 | 18 of 151 | No |
| Portfolio B | 0.637 | 0.518 to 0.745 | 0.525 | 0.574 | 22 of 151 | Yes |

Portfolio B passed the rule and Portfolio A did not. For Portfolio A, logistic regression scored below the VIX-only baseline and its range includes 0.50, which is the score of a coin toss. In the walk-forward check, Portfolio B's logistic regression scored 0.609 with a lower bound of 0.468, so the single-split pass is not confirmed there.

## 5.7 Sub-Hypothesis S5: Out-of-Sample Weight Optimisation

Constrained weights appear in Table A15, 2024–2026 outcomes in Table A16, and solver notes in `weights_optimiser_notes` (the optimiser logged no early stops in this run).

S5 is **Not supported** (Table A1): minimum-risk weights did not beat equal weights in either portfolio over 2024–2026—A: volatility 11.22% vs. 12.39% (Sharpe 1.06 vs. 1.07); B: volatility 32.88% vs. 35.63% (Sharpe 0.71 vs. 0.75).

| Portfolio | Starting weights | Volatility | Sharpe | Total return | Maximum drawdown |
| :---- | :---- | ----: | ----: | ----: | ----: |
| Portfolio A | Equal weights | 12.39% | 1.07 | 62.61% | \-14.21% |
| Portfolio A | Minimum-risk weights | 11.22% | 1.06 | 56.86% | \-10.22% |
| Portfolio A | Best-Sharpe weights | 14.53% | 0.89 | 59.56% | \-17.09% |
| Portfolio A | Held since 2021 (drifted) | 12.82% | 1.07 | 64.55% | \-15.02% |
| Portfolio B | Equal weights | 35.63% | 0.75 | 103.90% | \-32.60% |
| Portfolio B | Minimum-risk weights | 32.88% | 0.71 | 90.40% | \-32.88% |
| Portfolio B | Best-Sharpe weights | 36.62% | 0.82 | 122.85% | \-35.52% |
| Portfolio B | Held since 2021 (drifted) | 38.26% | 0.82 | 127.36% | \-35.10% |

In both portfolios the minimum-risk weights did lower volatility over 2024–2026. Their Sharpe ratio was also lower than with equal weights, so the rule was not met in either portfolio.

# 6\. Limitations

Six core limits bound every conclusion:

1. **Hindsight in Portfolio Selection:** Both baskets were chosen with hindsight rather than a rule available in January 2021; results are case studies, not a general proof about diversification.

2. **Concentration and Technology Cannot Be Separated:** Portfolio B is both concentrated and technology-only, so concentration effects cannot be isolated from sector exposure.

3. **Buy-and-Hold Lets a Few Stocks Dominate:** Without rebalancing, strong performers grow to dominate weight (Table A5), so late-period results largely reflect those few stocks.

4. **Associations, Not Causes:** Observational market prices cannot prove causation; overlapping news (such as the first US rate hike 14 trading days after Russia–Ukraine) confounds causal claims.

5. **One Test Period Is One Outcome:** Both ML and weight tests evaluate one out-of-sample window (2024–2026), which is a single historical outcome, not a guarantee for future regimes.

6. **Approximate Placebo $p$\-Values:** Non-event 6-day placebo windows (1,134) overlap across consecutive trading days, making empirical and Holm-adjusted $p$\-values approximate.

Additionally, Portfolio A omits Real Estate, `TSM` and `ASML` add currency and time-zone exposure, trading costs and taxes are excluded, and ML trains on limited stress weeks (Table A12). GARCH models, Fama–French factors, and geopolitical risk indices remain future scope.

# 7\. Conclusion

This capstone built a reproducible, leak-free framework comparing a ten-sector buy-and-hold portfolio and a ten-stock technology portfolio from 4 January 2021 to 30 November 2026, using checksummed public data and pre-fixed verdict rules.

Overall, the Main Hypothesis is **Mixed** (B's market beta rose significantly while its return edge over A was not statistically clear: 302.41% vs. 86.40%; gap shift \+37.55 percentage points a year, $p\ =\ 0.074$), alongside S1–S5 in Table A1.

Every conclusion remains bounded by the six limits in Section 6 and applies strictly as observed associations for these two buy-and-hold portfolios.

# 8\. References

- **Breiman, L. (2001).** Random Forests. *Machine Learning*, 45(1), 5–32.

- **Brown, M. B., & Forsythe, A. B. (1974).** Robust tests for the equality of variances. *JASA*, 69(346), 364–367.

- **FRED (St. Louis Fed).** *3-Month Treasury Bill Secondary Market Rate (DTB3).*

- **Holm, S. (1979).** A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.

- **Künsch, H. R. (1989).** The jackknife and the bootstrap for general stationary observations. *Annals of Statistics*, 17(3), 1217–1241.

- **Ledoit, O., & Wolf, M. (2004).** A well-conditioned estimator for large-dimensional covariance matrices. *J. Multivariate Analysis*, 88(2), 365–411.

- **MacKinlay, A. C. (1997).** Event studies in economics and finance. *Journal of Economic Literature*, 35(1), 13–39.

- **Markowitz, H. (1952).** Portfolio selection. *Journal of Finance*, 7(1), 77–91.

- **Newey, W. K., & West, K. D. (1987).** A simple, positive semi-definite, HAC covariance matrix. *Econometrica*, 55(3), 703–708.

- **Yahoo Finance.** Daily adjusted prices (`^SP500TR`, `SPY`, `RSP`, `^GSPC`, 20 equities) and closes (`^VIX`, `^TNX`, `^IRX`, `CL=F`, `BZ=F`).

# Appendix A: Result Tables

These tables reproduce the sheets of `capstone_results.xlsx` in the same order. Returns, volatilities, drawdowns and weights are shown as percentages. A dash marks a cell the notebook leaves empty.

## Table A1: Verdicts for the six hypotheses (`verdicts`)

| hypothesis | verdict | evidence |
| :---- | :---- | :---- |
| Main: in the long AI boom, B gained much more than A, and B became riskier | Mixed: B became riskier, but its extra gain over A is not statistically clear | Boom return: B 302%, A 86%. Change in the daily B-minus-A gap against before the boom: 37.6 percentage points a year (p \= 0.074). B volatility 32.6% before, 35.4% during (p \= 0.806). Beta change 0.37 (p \= 0.000). |
| S1: A falls less than B during shocks | Not supported | A's six-day move was better than B's in 1 of 4 shocks. |
| S2: abnormal returns around the shocks differ from zero | Supported | 2 of 8 portfolio CARs are significant after the Holm correction. |
| S3: stocks move together more during shocks | Not supported | Average correlation was above the 75th percentile of normal windows in 1 of 4 shocks. |
| S4: a model beats simple baselines at flagging stress weeks | Mixed | Logistic regression beat the VIX-only baseline with a range above 0.5 for 1 of 2 portfolios. |
| S5: optimised weights beat equal weights on unseen data | Not supported | Minimum-risk weights had lower volatility and no lower Sharpe ratio for 0 of 2 portfolios. |

## Table A2: Settings used in the run (`settings`)

| setting | value |
| :---- | :---- |
| Study period | 2021-01-04 to 2026-11-30 |
| Portfolio rule | Buy-and-hold: USD 1 million in each of ten stocks on day one, no trading after |
| Benchmark | ^SP500TR |
| Risk-free rate | Yahoo ^IRX |
| Data snapshot created (UTC) | 2026-12-22T12:10:36Z |
| Long AI boom starts | 2022-11-30 |
| Market model window | trading days \-120 to \-11 |
| Primary event window | trading days 0 to \+5 |
| Stress week | worst 15% of training weeks |
| Training period ends | 2023-12-31 |
| Weight limits | 2% to 20% per stock |
| Significance level | 0.05 |
| Random seed | 42 |
| Shock: Russia-Ukraine invasion | 2022-02-24 |
| Shock: Israel-Hamas war | 2023-10-09 |
| Shock: US Liberation Day tariffs | 2025-04-03 |
| Shock: Strait of Hormuz crisis | 2026-03-02 |

## Table A3: Full-period return and risk (`risk_summary`)

| series | total\_return | cagr | volatility | sharpe | max\_drawdown | var\_95\_daily | worst\_day | best\_day | beta | days |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| Portfolio A | 135.33% | 15.65% | 14.10% | 0.87 | \-15.63% | 1.39% | \-5.88% | 6.61% | 0.69 | 1,483 |
| Portfolio B | 285.90% | 25.79% | 34.52% | 0.74 | \-47.95% | 3.42% | \-12.43% | 16.47% | 1.71 | 1,483 |
| S\&P 500 total return | 115.83% | 13.97% | 16.73% | 0.67 | \-24.49% | 1.63% | \-5.96% | 9.52% | 1.00 | 1,483 |

## Table A4: Calendar-year returns (2026 is January to November) (`yearly_returns`)

| year | Portfolio A | Portfolio B | S\&P 500 total return |
| :---- | ----: | ----: | ----: |
| 2021 | 25.19% | 42.66% | 30.63% |
| 2022 | 0.93% | \-35.34% | \-18.11% |
| 2023 | 12.41% | 90.31% | 26.29% |
| 2024 | 17.79% | 62.69% | 25.02% |
| 2025 | 21.44% | 36.65% | 17.88% |
| 2026 | 15.83% | \-1.11% | 8.41% |

## Table A5: Buy-and-hold weights at four dates (`weights_drift`)

| row | portfolio | start | before the AI boom | end of 2023 | end |
| :---- | :---- | ----: | ----: | ----: | ----: |
| MSFT | A | 10.00% | 8.90% | 12.49% | 9.99% |
| JPM | A | 10.00% | 9.09% | 10.36% | 12.63% |
| JNJ | A | 10.00% | 9.38% | 7.64% | 8.66% |
| PG | A | 10.00% | 8.78% | 8.06% | 6.22% |
| XOM | A | 10.00% | 23.28% | 19.36% | 20.77% |
| CAT | A | 10.00% | 10.68% | 12.19% | 14.81% |
| AMZN | A | 10.00% | 4.59% | 6.71% | 6.90% |
| NEE | A | 10.00% | 9.17% | 6.17% | 5.69% |
| VZ | A | 10.00% | 5.69% | 5.34% | 4.91% |
| LIN | A | 10.00% | 10.43% | 11.67% | 9.42% |
| effective number of stocks | A | 10.00 | 8.13 | 8.64 | 8.22 |
| share of top two stocks | A | 20.00% | 33.97% | 31.85% | 35.58% |
| NVDA | B | 10.00% | 12.46% | 21.56% | 30.30% |
| AAPL | B | 10.00% | 11.51% | 8.63% | 7.31% |
| AVGO | B | 10.00% | 13.48% | 16.26% | 22.09% |
| AMD | B | 10.00% | 8.29% | 9.10% | 12.01% |
| INTC | B | 10.00% | 6.47% | 6.29% | 3.42% |
| ORCL | B | 10.00% | 13.66% | 9.88% | 4.88% |
| CRM | B | 10.00% | 7.18% | 6.80% | 2.32% |
| ADBE | B | 10.00% | 7.02% | 7.00% | 1.21% |
| TSM | B | 10.00% | 7.64% | 5.61% | 9.29% |
| ASML | B | 10.00% | 12.29% | 8.87% | 7.18% |
| effective number of stocks | B | 10.00 | 9.29 | 8.14 | 5.61 |
| share of top two stocks | B | 20.00% | 27.14% | 37.82% | 52.39% |

## Table A6: Event study for the four shocks (`event_study`)

| event | date\_used | series | raw\_move\_0\_5 | market\_move\_0\_5 | car\_0\_5 | placebo\_p | holm\_p | significant\_after\_holm | car\_day\_0 | car\_0\_20 | raw\_move\_0\_20 |
| :---- | :---- | :---- | ----: | ----: | ----: | ----: | ----: | :---- | ----: | ----: | ----: |
| Russia-Ukraine invasion | 2022-02-24 | Portfolio A | 2.56% | 3.32% | 0.02% | 0.988 | 1.000 | No | \-1.18% | 1.03% | 6.96% |
| Russia-Ukraine invasion | 2022-02-24 | Portfolio B | 3.65% | 3.32% | \-1.53% | 0.576 | 1.000 | No | 1.54% | 0.06% | 11.03% |
| Russia-Ukraine invasion | 2022-02-24 | B minus A | 1.08% | 3.32% | \-1.55% | 0.656 | 1.000 | No | 2.72% | \-0.97% | 4.07% |
| Israel-Hamas war | 2023-10-09 | Portfolio A | 2.18% | 1.53% | 0.97% | 0.407 | 1.000 | No | 0.61% | 1.38% | 2.54% |
| Israel-Hamas war | 2023-10-09 | Portfolio B | 1.70% | 1.53% | \-1.50% | 0.581 | 1.000 | No | \-1.25% | \-1.74% | 2.57% |
| Israel-Hamas war | 2023-10-09 | B minus A | \-0.48% | 1.53% | \-2.48% | 0.463 | 1.000 | No | \-1.86% | \-3.13% | 0.03% |
| US Liberation Day tariffs | 2025-04-03 | Portfolio A | \-8.15% | \-7.07% | \-4.08% | 0.003 | 0.026 | Yes | \-0.46% | \-1.76% | \-1.77% |
| US Liberation Day tariffs | 2025-04-03 | Portfolio B | \-5.26% | \-7.07% | 10.04% | 0.002 | 0.019 | Yes | 2.00% | 5.54% | 4.80% |
| US Liberation Day tariffs | 2025-04-03 | B minus A | 2.89% | \-7.07% | 14.12% | \< 0.001 | 0.011 | Yes | 2.46% | 7.30% | 6.57% |
| Strait of Hormuz crisis | 2026-03-02 | Portfolio A | \-2.39% | \-1.16% | \-2.46% | 0.044 | 0.357 | No | 0.08% | \-0.11% | \-2.38% |
| Strait of Hormuz crisis | 2026-03-02 | Portfolio B | 2.15% | \-1.16% | 4.61% | 0.099 | 0.691 | No | 0.74% | 8.15% | \-8.04% |
| Strait of Hormuz crisis | 2026-03-02 | B minus A | 4.54% | \-1.16% | 7.07% | 0.040 | 0.357 | No | 0.65% | 8.26% | \-5.66% |

## Table A7: Before and during the long AI boom (`boom_before_during`)

| period | series | from | to | days | compounded\_return | yearly\_return | volatility | max\_drawdown | beta\_raw\_returns |
| :---- | :---- | :---- | :---- | ----: | ----: | ----: | ----: | ----: | ----: |
| before the boom | Portfolio A | 2021-01-05 | 2022-11-29 | 480 | 26.25% | 13.02% | 16.47% | \-15.63% | 0.76 |
| before the boom | Portfolio B | 2021-01-05 | 2022-11-29 | 480 | \-4.10% | \-2.18% | 32.55% | \-47.95% | 1.50 |
| before the boom | S\&P 500 total return | 2021-01-05 | 2022-11-29 | 480 | 10.07% | 5.17% | 19.40% | \-24.49% | 1.00 |
| during the boom | Portfolio A | 2022-11-30 | 2026-11-30 | 1,003 | 86.40% | 16.94% | 12.81% | \-15.02% | 0.64 |
| during the boom | Portfolio B | 2022-11-30 | 2026-11-30 | 1,003 | 302.41% | 41.88% | 35.42% | \-35.10% | 1.87 |
| during the boom | S\&P 500 total return | 2022-11-30 | 2026-11-30 | 1,003 | 96.08% | 18.43% | 15.30% | \-18.75% | 1.00 |

## Table A8: Regression of the daily B-minus-A gap, three steps (`boom_gap_regression`)

| step | boom\_coef\_daily | boom\_coef\_yearly | boom\_p | r\_squared | observations |
| :---- | ----: | ----: | ----: | ----: | ----: |
| 1 flags only | 0.001490 | \+37.55 pp | 0.074 | 0.0026 | 1,483 |
| 2 plus market | 0.001082 | \+27.27 pp | 0.124 | 0.3386 | 1,483 |
| 3 plus VIX, yield, oil | 0.001014 | \+25.56 pp | 0.137 | 0.3554 | 1,483 |

## Table A9: Risk and return tests for the long AI boom (`boom_risk_tests`)

| test | value | p\_value |
| :---- | ----: | ----: |
| B volatility before the boom (yearly) | 32.55% | – |
| B volatility during the boom (yearly) | 35.42% | 0.806 |
| Change in B's beta during the boom (excess returns, regression sample) | 0.37 | \< 0.001 |
| B's beta before the boom (excess returns, regression sample) | 1.50 | – |
| B compounded return during the boom | 302.41% | – |
| A compounded return during the boom | 86.40% | – |

## Table A10: All regression terms (`boom_regression_terms`)

| step | term | coef | std\_error | p\_value |
| :---- | :---- | ----: | ----: | ----: |
| 1 flags only | const | \-0.000682 | 0.000671 | 0.309 |
| 1 flags only | boom | 0.001490 | 0.000834 | 0.074 |
| 1 flags only | rate\_hikes | 0.000623 | 0.000971 | 0.521 |
| 1 flags only | shock\_ukraine | 0.002631 | 0.005921 | 0.657 |
| 1 flags only | shock\_israel\_hamas | \-0.001548 | 0.002946 | 0.599 |
| 1 flags only | shock\_tariffs | 0.006786 | 0.011198 | 0.545 |
| 1 flags only | shock\_hormuz | 0.006925 | 0.002522 | 0.006 |
| 2 plus market | const | \-0.000944 | 0.000573 | 0.100 |
| 2 plus market | boom | 0.001082 | 0.000703 | 0.124 |
| 2 plus market | rate\_hikes | 0.000846 | 0.000860 | 0.325 |
| 2 plus market | shock\_ukraine | \-0.002786 | 0.003640 | 0.444 |
| 2 plus market | shock\_israel\_hamas | \-0.003285 | 0.003171 | 0.300 |
| 2 plus market | shock\_tariffs | 0.018781 | 0.005197 | \< 0.001 |
| 2 plus market | shock\_hormuz | 0.009707 | 0.001940 | \< 0.001 |
| 2 plus market | mkt\_excess | 1.025793 | 0.058080 | \< 0.001 |
| 3 plus VIX, yield, oil | const | \-0.000903 | 0.000551 | 0.101 |
| 3 plus VIX, yield, oil | boom | 0.001014 | 0.000681 | 0.137 |
| 3 plus VIX, yield, oil | rate\_hikes | 0.000767 | 0.000836 | 0.359 |
| 3 plus VIX, yield, oil | shock\_ukraine | \-0.000440 | 0.003761 | 0.907 |
| 3 plus VIX, yield, oil | shock\_israel\_hamas | \-0.002531 | 0.002835 | 0.372 |
| 3 plus VIX, yield, oil | shock\_tariffs | 0.014857 | 0.004132 | \< 0.001 |
| 3 plus VIX, yield, oil | shock\_hormuz | 0.014651 | 0.002637 | \< 0.001 |
| 3 plus VIX, yield, oil | mkt\_excess | 1.116373 | 0.073142 | \< 0.001 |
| 3 plus VIX, yield, oil | d\_vix | 0.000585 | 0.000403 | 0.147 |
| 3 plus VIX, yield, oil | d\_yield10 | 0.012737 | 0.007874 | 0.106 |
| 3 plus VIX, yield, oil | oil\_ret | \-0.093987 | 0.018160 | \< 0.001 |

## Table A11: Average pairwise correlation in shock windows (percentile out of 100\) (`correlation_in_shocks`)

| event | all 20 stocks: shock window | all 20 stocks: normal median | all 20 stocks: percentile | within A: shock window | within A: normal median | within A: percentile | within B: shock window | within B: normal median | within B: percentile |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| Russia-Ukraine invasion | 0.320 | 0.220 | 73.7 | 0.152 | 0.178 | 41.2 | 0.669 | 0.413 | 89.1 |
| Israel-Hamas war | 0.282 | 0.220 | 65.1 | 0.200 | 0.178 | 57.8 | 0.548 | 0.413 | 73.9 |
| US Liberation Day tariffs | 0.667 | 0.220 | 99.5 | 0.563 | 0.178 | 96.7 | 0.862 | 0.413 | 100.0 |
| Strait of Hormuz crisis | 0.167 | 0.220 | 33.6 | 0.102 | 0.178 | 27.2 | 0.327 | 0.413 | 33.1 |

## Table A12: Training and test weeks for the stress-week models (`ml_split`)

| portfolio | training\_weeks | stress\_weeks\_in\_training | stress\_cut\_off\_weekly\_return | test\_weeks | stress\_weeks\_in\_test |
| :---- | ----: | ----: | ----: | ----: | ----: |
| A | 151 | 23 | \-1.62% | 151 | 18 |
| B | 151 | 23 | \-3.85% | 151 | 22 |

## Table A13: Stress-week model scores (`ml_scores`)

| portfolio | design | model | roc\_auc | roc\_auc\_low | roc\_auc\_high | pr\_auc | brier | test\_weeks | stress\_weeks\_in\_test |
| :---- | :---- | :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| A | single split | Base rate | 0.500 | – | – | 0.119 | 0.106 | 151 | 18 |
| A | single split | VIX only | 0.530 | 0.400 | 0.654 | 0.128 | 0.106 | 151 | 18 |
| A | single split | Logistic regression | 0.516 | 0.377 | 0.630 | 0.124 | 0.114 | 151 | 18 |
| A | single split | Random forest | 0.570 | 0.399 | 0.721 | 0.171 | 0.105 | 151 | 18 |
| A | walk-forward | Base rate | 0.500 | – | – | 0.119 | 0.106 | 151 | 18 |
| A | walk-forward | VIX only | 0.486 | 0.327 | 0.627 | 0.123 | 0.106 | 151 | 18 |
| A | walk-forward | Logistic regression | 0.455 | 0.313 | 0.584 | 0.109 | 0.113 | 151 | 18 |
| A | walk-forward | Random forest | 0.547 | 0.376 | 0.720 | 0.158 | 0.106 | 151 | 18 |
| B | single split | Base rate | 0.500 | – | – | 0.146 | 0.124 | 151 | 22 |
| B | single split | VIX only | 0.525 | 0.394 | 0.635 | 0.189 | 0.126 | 151 | 22 |
| B | single split | Logistic regression | 0.637 | 0.518 | 0.745 | 0.222 | 0.128 | 151 | 22 |
| B | single split | Random forest | 0.574 | 0.423 | 0.719 | 0.180 | 0.126 | 151 | 22 |
| B | walk-forward | Base rate | 0.500 | – | – | 0.146 | 0.124 | 151 | 22 |
| B | walk-forward | VIX only | 0.528 | 0.396 | 0.643 | 0.191 | 0.125 | 151 | 22 |
| B | walk-forward | Logistic regression | 0.609 | 0.468 | 0.739 | 0.214 | 0.129 | 151 | 22 |
| B | walk-forward | Random forest | 0.579 | 0.415 | 0.719 | 0.189 | 0.125 | 151 | 22 |

## Table A14: Standardised logistic regression coefficients (`ml_logistic_inputs`)

| portfolio | input | standardised\_coefficient |
| :---- | :---- | ----: |
| A | ret\_1w | \-0.203 |
| A | ret\_4w | 0.160 |
| A | vol\_4w | 0.503 |
| A | drawdown | 0.040 |
| A | vix | \-0.451 |
| A | vix\_chg\_1w | \-0.207 |
| A | yield10\_chg\_4w | 0.699 |
| A | oil\_ret\_4w | 0.033 |
| A | mkt\_ret\_4w | 0.063 |
| B | ret\_1w | \-0.369 |
| B | ret\_4w | \-0.100 |
| B | vol\_4w | 0.275 |
| B | drawdown | \-0.066 |
| B | vix | 0.089 |
| B | vix\_chg\_1w | \-0.457 |
| B | yield10\_chg\_4w | 0.712 |
| B | oil\_ret\_4w | \-0.200 |
| B | mkt\_ret\_4w | 0.163 |

## Table A15: Starting weights chosen from 2021–2023 data (`weights_chosen`)

| portfolio | ticker | Equal weights | Minimum-risk weights | Best-Sharpe weights | Held since 2021 (drifted) |
| :---- | :---- | ----: | ----: | ----: | ----: |
| A | MSFT | 10.00% | 7.76% | 20.00% | 12.23% |
| A | JPM | 10.00% | 5.43% | 3.61% | 10.41% |
| A | JNJ | 10.00% | 20.00% | 2.25% | 7.75% |
| A | PG | 10.00% | 20.00% | 8.87% | 8.13% |
| A | XOM | 10.00% | 10.32% | 20.00% | 19.68% |
| A | CAT | 10.00% | 3.74% | 19.26% | 11.98% |
| A | AMZN | 10.00% | 2.00% | 2.00% | 6.58% |
| A | NEE | 10.00% | 4.13% | 2.00% | 6.21% |
| A | VZ | 10.00% | 20.00% | 2.00% | 5.47% |
| A | LIN | 10.00% | 6.63% | 20.00% | 11.56% |
| B | NVDA | 10.00% | 2.00% | 20.00% | 21.69% |
| B | AAPL | 10.00% | 20.00% | 20.00% | 8.60% |
| B | AVGO | 10.00% | 9.70% | 20.00% | 16.35% |
| B | AMD | 10.00% | 2.00% | 2.00% | 8.85% |
| B | INTC | 10.00% | 14.45% | 2.00% | 6.19% |
| B | ORCL | 10.00% | 20.00% | 20.00% | 10.09% |
| B | CRM | 10.00% | 13.21% | 2.00% | 6.85% |
| B | ADBE | 10.00% | 2.00% | 2.00% | 7.04% |
| B | TSM | 10.00% | 14.65% | 2.00% | 5.67% |
| B | ASML | 10.00% | 2.00% | 10.00% | 8.68% |

## Table A16: Out-of-sample weight test, 2024–2026 (`weights_test`)

| portfolio | scheme | from | to | final\_value | total\_return | volatility | sharpe | max\_drawdown |
| :---- | :---- | :---- | :---- | ----: | ----: | ----: | ----: | ----: |
| A | Equal weights | 2024-01-02 | 2026-11-30 | USD 16,260,902 | 62.61% | 12.39% | 1.07 | \-14.21% |
| A | Minimum-risk weights | 2024-01-02 | 2026-11-30 | USD 15,686,078 | 56.86% | 11.22% | 1.06 | \-10.22% |
| A | Best-Sharpe weights | 2024-01-02 | 2026-11-30 | USD 15,955,664 | 59.56% | 14.53% | 0.89 | \-17.09% |
| A | Held since 2021 (drifted) | 2024-01-02 | 2026-11-30 | USD 16,454,898 | 64.55% | 12.82% | 1.07 | \-15.02% |
| B | Equal weights | 2024-01-02 | 2026-11-30 | USD 20,389,659 | 103.90% | 35.63% | 0.75 | \-32.60% |
| B | Minimum-risk weights | 2024-01-02 | 2026-11-30 | USD 19,039,536 | 90.40% | 32.88% | 0.71 | \-32.88% |
| B | Best-Sharpe weights | 2024-01-02 | 2026-11-30 | USD 22,285,111 | 122.85% | 36.62% | 0.82 | \-35.52% |
| B | Held since 2021 (drifted) | 2024-01-02 | 2026-11-30 | USD 22,736,224 | 127.36% | 38.26% | 0.82 | \-35.10% |

## Table A17: Daily portfolio values (`daily_values`)

This sheet has 1,484 rows, one per trading day, so it is not reproduced here. It is in `capstone_results.xlsx` and `tables/daily_values.csv`, with columns `date`, `value_A`, `value_B`, `benchmark_value`, `return_A`, `return_B`, `return_market`.
