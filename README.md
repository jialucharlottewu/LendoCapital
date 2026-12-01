# Lendo Capital: Value, Momentum and Implementation

Quant research internship project (Weeks 1–6). It builds value and momentum signals for 50 large US stocks, measures their risk, compares portfolio construction methods, runs an earnings event study, and backtests the strategies with realistic trading costs, liquidity limits and capacity.

The final write-up is the Week 6 report (Claude doc, shared separately). Every number and figure in it comes from the notebooks below.

## Setup

Requires Python 3.11 or later.

```bash
git clone https://github.com/jialucharlottewu/LendoCapital.git
cd LendoCapital
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**SEC access (only needed to re-download data).** The SEC asks every API user for a contact. Create a file called `.env` in the repo root with one line:

```
SEC_USER_AGENT=Your Name your@email.com
```

`.env` is in `.gitignore`, so it is never pushed. All raw downloads are already saved in `data/raw/`, so the notebooks run without `.env` or internet access and give the same numbers.

## Run order

Each week reads the saved outputs of the weeks before it, so run the notebooks in this order. Open each with Jupyter (`jupyter notebook`) and choose *Run All*, or run them from the terminal:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace Week_1.ipynb
cd week2 && jupyter nbconvert --to notebook --execute --inplace factor_value_momentum.ipynb && cd ..
cd week3 && jupyter nbconvert --to notebook --execute --inplace risk_portfolio_construction.ipynb && cd ..
cd week4 && jupyter nbconvert --to notebook --execute --inplace event_study.ipynb && cd ..
cd week5 && jupyter nbconvert --to notebook --execute --inplace backtest.ipynb && cd ..
cd week6 && jupyter nbconvert --to notebook --execute --inplace report_figures.ipynb && cd ..
```

| Week | Notebook | What it does | Code | Outputs |
| --- | --- | --- | --- | --- |
| 1 | `notebooks/Week_1.ipynb` | Downloads prices, data-quality checks, returns | `src/data_utils.py` | `data/sample_ohlcv.csv` |
| 2 | `notebooks/week2/factor_value_momentum.ipynb` | Value (book-to-market) and momentum (12-1) signals, quintile portfolios | `src/factor_utils.py` | `data/signals/`, `data/portfolios/`, `reports/performance_summary.csv` |
| 3 | `notebooks/week3/risk_portfolio_construction.ipynb` | Risk metrics, equal weight / inverse volatility / risk parity / mean-variance | `src/risk.py` | `reports/week3/` |
| 4 | `notebooks/week4/event_study.ipynb` | Earnings event study (market model, CARs, tests) | `src/event_study.py` | `data/events/`, `reports/week4/` |
| 5 | `notebooks/week5/backtest.ipynb` | Daily backtest engine, turnover, trading costs, liquidity, capacity | `src/backtest.py` | `data/backtests/`, `reports/week5/` |
| 6 | `notebooks/week6/report_figures.ipynb` | Final report figures, one consistent style | — | `reports/week6/` |

Week 1 re-downloads recent prices from Yahoo Finance, so it needs internet access and `data/sample_ohlcv.csv` will change slightly when it is rerun. Weeks 2–6 use only the saved files in `data/raw/`.

## Repository layout

```
data/
  raw/          downloaded prices, SPY, book equity, shares, splits, earnings dates, SEC 8-Ks
  signals/      value and momentum scores by date
  portfolios/   quintile holdings and returns
  events/       event table, abnormal returns, CARs
  backtests/    daily backtest results
notebooks/      one notebook per week (run in order)
reports/        tables (CSV) and charts (PNG) by week
src/            reusable code: data_utils, factor_utils, risk, event_study, backtest
```

## Data sources

- Yahoo Finance (via `yfinance`): daily prices and volume for 50 stocks and SPY, earnings dates and EPS estimates.
- SEC EDGAR: book equity and shares outstanding (company facts API), 8-K earnings filings.

Sample: January 2020 – September 2026. The stock list was fixed with hindsight from today's large caps, so results have survivorship bias (see the report's limitations).
