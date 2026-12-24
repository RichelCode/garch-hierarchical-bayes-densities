# Where does the value in a daily return density come from?

A GARCH-scaled hierarchical Bayesian model for the one-day-ahead return densities of eight large-cap US technology stocks (AAPL, AMZN, GOOGL, META, MSFT, NVDA, ORCL, TSLA), 2016–2025.

This repository holds everything needed to reproduce the paper: raw data, the pipeline, every table and figure, and the LaTeX source.

## The model in one paragraph

Three layers. (1) A GARCH-family volatility forecast whose order, innovation distribution and re-estimation frequency are chosen from the data. (2) A Student-*t* scaling layer that treats that forecast as a known observation scale. (3) A regression with intercepts pooled across stocks and a horseshoe prior on fourteen stationary predictors. Every full conditional is closed form, so estimation is a blocked Gibbs sampler.

## Headline results (test block, 30 Dec 2022 – 29 Dec 2025)

| | |
|---|---|
| Variance model chosen by validation QLIKE | EGARCH(1,1)-*t*, re-estimated monthly |
| GARCH order | (1,1) beats every higher order by BIC for all 8 stocks |
| Best log score and CRPS of 14 densities | proposed model (2.4893 nats) |
| Stocks whose PIT passes uniformity | 7 of 8 (at most 1 of 8 for any single-stock model) |
| Gain over the EGARCH-*t* density alone | 0.0035 nats, not significant (p = 0.23) |
| Shapley share of the gain over a naive density | tails 59%, variance 30%, calibration 9%, mean 1% |
| Point forecasts beating a historical mean | none (0 of 32 after multiplicity correction) |

## Layout

```
data/raw/                 adjusted closes (Yahoo Finance) and FRED macro series
src/hbgarch/              package: data, stationarity, garch, hb (Gibbs sampler), scoring, design
scripts/01..09_*.py       the pipeline, in the order of the paper
results/tables/           every result as CSV
results/figures/          every figure (PDF and PNG)
paper/                    LaTeX source, tables and figures for the manuscript
run_all.sh                runs the whole pipeline and builds the PDF
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

| Stage | Script | What it does |
|---|---|---|
| 1 | `01_build_panel.py` | cleaning, feature engineering, splits |
| 2 | `02_descriptives_stationarity.py` | descriptive statistics; ADF, Phillips–Perron and KPSS tests |
| 3 | `03_garch.py` | ARCH-effect tests, specification search by AIC/BIC, frozen and monthly re-estimated forecasts |
| 4 | `04_hierarchical_bayes.py` | Gibbs sampler (4 chains × 40,000 iterations), R-hat and ESS, predictive densities |
| 5 | `05_density_evaluation.py` | log score, CRPS, coverage, PIT, date-level Diebold–Mariano, model confidence set, VaR backtests, Shapley decomposition |
| 6 | `06_transfer.py` | leave-one-stock-out transfer |
| 7 | `07_point_and_drift.py` | point forecasts and the non-stationary-predictor audit |
| 8–9 | `08_figures.py`, `09_tables.py` | figures and LaTeX tables |

## Data

Prices are adjusted closing prices from Yahoo Finance; DFF, DGS10 and SP500 are from FRED. Check the providers' terms before redistributing the raw files.

For research and education only. Nothing here is investment advice.
