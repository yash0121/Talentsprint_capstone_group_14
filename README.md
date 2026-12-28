# Analysing the Effects of Global Economic Events on Portfolio Performance

TalentSprint Data Analytics Capstone.

Authors: Aryaman Gunjha, Jayshree Jaiswal, Kimsi Sapra, Riya Jain, Yash Handuja

Two US equity portfolios each start with USD 10 million on 4 January 2021 and hold ten stocks with no trading until 30 November 2026. Portfolio A holds one company from each of ten sectors. Portfolio B holds ten technology companies. The study asks how the two behaved through four global shocks and the long AI boom, and tests six hypotheses whose rules were fixed before any code ran.

All data are public market series from Yahoo Finance.

## What is in this folder

| Folder | Contents |
| :--- | :--- |
| `code/` | `01_data_download.py` and `02_analysis.py`, exported from the two Colab notebooks. The notebooks themselves are in `code/notebooks/`. |
| `results/` | `capstone_results.xlsx` (17 sheets), the same tables as CSV in `tables/`, five charts in `charts/`, `key_numbers.json`, and `data_manifest.json` (the record of the data download). |
| `docs/` | The capstone report and the technical documentation, as PDF and Markdown. |
| `slides/` | The technical methodology deck, as PowerPoint and PDF. |

## Results

| Hypothesis | Verdict |
| :--- | :--- |
| Main: in the long AI boom, B gained much more than A, and B became riskier | Mixed |
| S1: A falls less than B during shocks | Not supported |
| S2: abnormal returns around the shocks differ from zero | Supported |
| S3: stocks move together more during shocks | Not supported |
| S4: a model beats simple baselines at flagging stress weeks | Mixed |
| S5: optimised weights beat equal weights on unseen data | Not supported |

| Full period | Portfolio A (ten sectors) | Portfolio B (technology) |
| :--- | ---: | ---: |
| Final value | USD 23,533,175 | USD 38,590,223 |
| Total return | 135.33% | 285.90% |
| Volatility, yearly | 14.10% | 34.52% |
| Sharpe ratio | 0.87 | 0.74 |
| Maximum drawdown | -15.63% | -47.95% |

The full results and their limits are in `docs/capstone_report.pdf`.

## How to run

In Google Colab:

1. Upload `code/notebooks/01_data_download.ipynb` and choose **Runtime > Run all**. It downloads the prices once and saves `capstone_data_snapshot.zip`.
2. Upload `code/notebooks/02_analysis.ipynb` and choose **Runtime > Run all**. When asked, upload `capstone_data_snapshot.zip`. It saves `capstone_results.zip`.

As Python scripts:

1. Install the packages in `code/requirements.txt`.
2. Run `python 01_data_download.py`, then `python 02_analysis.py` in the same folder, so the second script finds `capstone_data_snapshot.zip`.

The folder layout here differs slightly from what the scripts write. The scripts save the charts next to the Excel file, and they name the record of the data download `manifest.json`; here it is `results/data_manifest.json`.

The price files are not included here. The first script downloads them. Yahoo Finance can revise its history, so a new download may differ slightly from the run recorded in `results/data_manifest.json`.

## Limits

The two portfolios were chosen with hindsight. Portfolio B is both concentrated and technology-only, so the study cannot separate the two effects. The results describe these two portfolios. They are not proof of cause and not a general rule about diversification.
