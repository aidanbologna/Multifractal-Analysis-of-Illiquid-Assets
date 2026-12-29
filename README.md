# Multifractal Analysis of Illiquid Assets — data and code

Grant Cook and Aidan Bologna. MFDFA with the Chhabra–Jensen spectrum and shuffled/IAAFT surrogates on the daily
returns of 81 U.S. nano-, micro- and small-cap stocks and 10 large caps, March 31, 2022 to March 30, 2026.

```
data/
  PriceHistory/<Group>/<TICKER>.csv   raw downloads (Date, Open, High, Low, Close, % Change, % Change vs Average)
  sample_stocks.csv                   the 100 companies collected: size label, median cap, March 2022 status, exchange, country
  clean_prices.py                     cut at 2026-03-30, fill missing days, correct special dividends and one spin-off
  CleanPrices/<Group>/<TICKER>.csv    cleaned series (Date, Close, Filled) and cleaning_log.csv
  sp500_2020_daily.csv                S&P 500 daily data for Figure 1 (Yahoo Finance, ^GSPC, 2020)
code/
  mfdfa2_folder_average_quiet.py      MFDFA estimator, surrogates, rank p-values, BH correction
  mfdfa_batch_worker.py               per-stock jobs for the batch
  run_batch.py                        main run, Gaussian baseline, GARCH(1,1)-t comparison, filled-days-deleted run
  descriptive_stats.py                Table 2 and the microstructure checks (Ljung-Box, spreads, 5-sigma days, variance ratio)
  analyze_results.py                  group tables, decomposition, significance counts (BH over the 81), R2, rank
                                      correlations, regressions, robustness rows (incl. the March-2022 reclassification)
  screener_band_counts.py             symbols per market-cap band in one archived copy of Nasdaq's screener (Section 4.1)
  screener_checks.py                  month-end screener snapshots, extreme-day check, SPAC moves (REPORT_addendum.md)
  dividend_robustness.py              cash dividends removed with Yahoo Finance ex-dates, estimator rerun (REPORT_addendum.md)
  figures/                            Figures 1-3
results/                              output of the run reported in the paper (December 28, 2026)
  batch_settings.json                 max_n 930, s_max 116, q in [-4, 4] (33 values), s_min 15, 200 + 200 surrogates, seed 42
  mfdfa_summary.csv                   one row per stock
  mfdfa_summary_enriched.csv          plus R2 by q range, h(2), shares, significance flags, descriptive columns
  mfdfa_summary_dropfilled.csv        filled days deleted (N = 911, s_max = 113)
  gaussian_baseline*.csv              1,000 Gaussian series at N = 930, 1,001 and 208
  garch_test.csv, garch_table.csv     GARCH(1,1)-t fits and simulated widths
  group_table.csv, decomposition_table.csv, table3_illiquid_vs_liquid.csv, regression_table.csv, robustness_table.csv
  descriptive_per_stock.csv, descriptive_table.csv, autocorrelation_tests.csv, rank_correlations.csv
  screener_month_ends.csv, extreme_day_check.csv, spac_pre_post.csv, screener_checks.txt, robustness_dividends.csv
  per_stock/{main,garch,dropfilled,divadj}/  each stock's spectra, h(q), R2 by q and every surrogate width (.npz)
  REPORT.md, REPORT_addendum.md       where each number in the paper comes from
```

## Run

```
pip install -r requirements.txt
cd data && python clean_prices.py
cd ../code
python run_batch.py            # ~50 min on 6 cores; --skip-garch --skip-dropfilled for the main run only
python descriptive_stats.py
python analyze_results.py
python screener_checks.py           # needs a clone of github.com/rreichel3/US-Stock-Symbols (see REPORT_addendum.md)
python dividend_robustness.py       # needs yfinance; about 7 minutes on 6 cores
python screener_band_counts.py SNAPSHOT_FOLDER   # see the script's docstring
python figures/figure1_covid_returns.py --csv ../data/sp500_2020_daily.csv
python figures/figure2_leptokurtic.py
python figures/figure3_koch.py
```

Python 3.12, numpy 2.6, pandas 3.1, scipy 1.18, statsmodels 0.15, arch 9.0, matplotlib 3.11. Seeds: 42 for the
batch, 43 for the GARCH simulation.

Prices were downloaded from a Fidelity brokerage account on March 31, 2026 and are not otherwise publicly available.
