# Recomputed numbers for *Multifractal Analysis of Illiquid Assets*

Written for the second draft on 2026-12-28; the fourth draft's screener and dividend numbers are in `REPORT_addendum.md`, and the fifth draft's additions are in the last section of this file. Section numbers below refer to the current draft (Table 2 is the descriptive table, Table 3 and Figures 1--2 are in Section 6).

Run on Aidan's computer on 2026-12-28 with the authors' pipeline `code/mfdfa2_folder_average_quiet.py` through `code/mfdfa_batch_worker.py`, which calls the authors' functions unchanged and only replaces their per-ensemble process pool with one pool over stocks (`code/run_batch.py`). Input: `data/CleanPrices` (91 cleaned series, from `data/clean_prices.py`) and the raw Fidelity files in `data/PriceHistory` (highs and lows only). Settings (`batch_settings.json`): every stock cut to its most recent 930 returns, s from 15 to 116 (33 values of q from -4 to 4, detrending order 2), 200 shuffled and 200 IAAFT copies per stock, seed 42; Benjamini--Hochberg over the 81 sample companies (see the fifth-draft section: the batch's own `*_bh` columns adjust over all 91 stocks at once). Per-stock arrays (alpha(q), f(alpha), h(q), every surrogate width) are in `results/per_stock/main/<TICKER>.npz`.

## What changed in the paper, and where each number comes from

| Place | Was | Now | Source |
|---|---|---|---|
| group medians (nano/micro/small/large) | 0.36/0.41/0.47/0.38 | 0.34/0.42/0.44/0.36 | group_table.csv, `width` |
| four-group test | p = 0.54 | Kruskal--Wallis p = 0.45 | group_table.csv, `kw_p_width` |
| width kept under IAAFT, median nano-cap (§8) | 84% | 87% | group_table.csv, `share_phase` (median of per-stock ratios; the ratio of medians is 93%) |
| linear share, median nano / large (§7.2) | -4% / 9% | -3% / 5% | group_table.csv, `share_linear` |
| large caps whose IAAFT width exceeds the shuffled width beyond surrogate noise (§7.2) | -- | five of 10 (reverse in 2) | mfdfa_summary_enriched.csv, `p_linear_mw`, Mann--Whitney on the two 200-member ensembles |
| stocks wider than their shuffles (§7.3, §8) | 5 of 81 | 21 of 81 at p < 0.05 (4.05 expected by chance), 4 at the lowest attainable p = 1/201; Benjamini--Hochberg over the 81: 0 at 5% and 0 at 10% (the four at the floor adjust to 0.1007). The fourth draft's "four do at 10%" came from the batch's `p_shuf_bh`, which adjusts over all 91 stocks with AAPL as a fifth stock at the floor; corrected in the fifth draft | mfdfa_summary_enriched.csv, `p_shuf`, `p_shuf_bh_family` (over 81), `p_shuf_bh` (over 91) |
| Gaussian noise width at sample length (§4.4, §7.3) | 0.11 | 0.10 at N = 930 (95th pct 0.21); 0.11 at N = 1,001 | gaussian_baseline.csv, gaussian_baseline_n1001.csv |
| weekly-length noise width (§4.4) | 0.32 | 0.31 at N = 208 | gaussian_baseline_n208.csv |
| weak fits, R² < 0.9 at extreme q (§4.5) | 15 of 81 | 19 of 81 for the h(q) fit (17 for the alpha(q) fit) | mfdfa_summary_enriched.csv, `r2h_min_all` |
| pass on q in [-2, 2] (§4.5) | 80 of 81 | 79 of 81 | `r2h_min_core` |
| excess kurtosis, weak fits vs rest (§4.5) | 39 vs 8 | 43 vs 8 | descriptive_per_stock.csv, `exkurt` |
| nano-caps with significant negative lag-1 autocorrelation (§4.6) | 8 of 25 | 9 of 25 (HC-robust t-test, full series); Bartlett band flags 13; the robust test on the 930-day window gives 8, which is probably the old number | autocorrelation_tests.csv |
| Table 3 mean / median / SD / IQR width, 81 vs 10 | 0.474/0.416/0.236/0.285 vs 0.441/0.408/0.160/0.119 | 0.435/0.403/0.214/0.297 vs 0.410/0.364/0.136/0.093 | table3_illiquid_vs_liquid.csv |
| Table 3 mean h(2), mean volatility | 0.482/0.471, 0.051/0.020 | 0.486/0.475, 0.050/0.018 | table3_illiquid_vs_liquid.csv |

## Numbers that reproduced and were left as they were

Table 2 (all rows, every group), 24 (29.6%) filled stocks and 0.56% of days filled, longest zero run 7 days, 79 of 81 with all 1,002 days, GRRR from 2022-07-14, 245 days with |log return| > 0.3, 80 of 81 with a 5-sigma day and a median of 3 (CPIX, CNVS and DDD are among the 19 stocks at the median), 74 of 81 (91.4%) fell on 2025-04-03, Jarque--Bera rejects for all 91, 20 of 25 nano-caps with negative lag-1 autocorrelation, none of the 10 large caps significantly negative, linear pullback after a one-sigma day 0.43% (median of -rho1*sigma over the 20 reversing nano-caps; the paper's 0.4%), Roll spread 2.64% for the 20 reversing nano-caps, MBI's raw -53.0% on 2023-12-26 and +7.8% after removing the $8 payout. Files: descriptive_per_stock.csv, descriptive_table.csv, autocorrelation_tests.csv.

## New results not placed in the paper (Section 6 is Grant's; these are for him to use or not)

* Table 4 (spectrum width by group): widths 0.340/0.420/0.439/0.364, shuffled 0.301/0.342/0.379/0.262, IAAFT 0.315/0.344/0.359/0.261, |q| <= 2 widths 0.158/0.243/0.255/0.183, shares kept 88/84/91/64% and 87/80/89/72%, linear shares -3/-2/-5/5%, significant counts 4/13/4/6 (BH: all 0). Source: group_table.csv, decomposition_table.csv.
* GARCH(1,1)-t test: median simulated widths 0.53/0.46/0.35/0.31 vs observed 0.34/0.42/0.44/0.36; 81 small stocks: 6 with p < 0.05, 0 after BH; standardized-residual width 0.34 (per-stock median over the 81; group medians 0.25/0.36/0.41/0.30 in garch_table.csv); 5-sigma days in the 930-day window 249 unconditional vs 254 conditional. Six stocks have persistence alpha + beta >= 1 (variance-nonstationary fits; their simulated p-values are conservative). Source: garch_table.csv, garch_test.csv.
* Robustness rows: main run (filled days kept, N=930): medians 0.34/0.42/0.44/0.36, KW p = 0.45, 21 significant vs shuffles (BH 0); filled rows deleted (N=911, s_max=113): medians 0.35/0.41/0.45/0.39, KW p = 0.26, 16 significant vs shuffles (BH 0); without 7 stocks not listed all period: medians 0.34/0.42/0.44/0.36, KW p = 0.50, 18 significant vs shuffles (BH 0); without 19 foreign or no-country stocks: medians 0.34/0.41/0.49/0.36, KW p = 0.67, 15 significant vs shuffles (BH 0); without stale-segment stocks (deg_frac>0.1): medians 0.34/0.42/0.44/0.36, KW p = 0.45, 21 significant vs shuffles (BH 0). Source: robustness_table.csv; the deletion run's per-stock rows are in mfdfa_summary_dropfilled.csv.
* Regression (91 stocks, HC1): width on zero-return share -0.0005 per point (p = 0.94), volatility +0.053 per point (p = 0.000), log price -0.005 (p = 0.84), log median cap +0.021 (p = 0.03; p = 0.23 without the ten large caps), R² = 0.24. Nothing of this is in the paper. All ten specifications (width and |q| <= 2 width; zero-return share or Corwin--Schultz spread; with and without the large caps) are in regression_table.csv. Amihud could not be run: the Fidelity files have no volume column.

## Things to decide or check

* The paper's "5 of 81" has no single replacement: 21 stocks beat 95% of their shuffles, 4 are at the floor p = 1/201, none survives BH at 5% (or 10%, over the 81). With 200 surrogates BH at 5% over 81 tests can reject only if nine or more stocks sit at the floor, so the fifth draft reports the correction as uninformative rather than as a finding; `python run_batch.py --n-surr 2000 --skip-garch --skip-dropfilled --out ../results_surr2000` (about ten times the main run) would settle it. The Table 3 rows in Section 6 were left as Grant had them (old run).
* Section 7.2's claim of evidence against weak-form efficiency in the large group now rests on a 5% linear share; I kept the claim and added that the effect is small. The IAAFT width exceeds the shuffled width beyond surrogate noise in 5 of the 10 large caps (AAPL, AMZN, GOOGL, META, PFE) and falls short in 2 (AMGN, DIS).
* The Corwin--Schultz spread is cited as Corwin and Schultz (2012), The Journal of Finance 67(2), 719--760 (`corwin2012` in references.bib since the third draft).
* Figures 1 and 2 (Section 6) were not touched; Figure 2 still shows the old run's widths and Figure 1 the raw 993-day two-stock run (IMMP and AAPL; IMMP is one of the two stocks whose h(q) fit fails inside |q| <= 2).
* The abstract was left alone as you asked. Grant's placeholders in Sections 7.1, 7.4 and 8 are still there.
* The Mandelbrot quotation is on p. 418 of the 1963 Journal of Business article (checked against two scans), now cited as \parencite[418]{mandelbrot1963}.

## Files

mfdfa_summary.csv (per-stock batch output in the authors' format), mfdfa_summary_enriched.csv (plus R² by q range, h(2), shares, significance flags, descriptive columns), mfdfa_summary_dropfilled.csv, gaussian_baseline*.csv, garch_test.csv, garch_table.csv, group_table.csv, decomposition_table.csv, robustness_table.csv, regression_table.csv, rank_correlations.csv, table3_illiquid_vs_liquid.csv, descriptive_per_stock.csv, descriptive_table.csv, autocorrelation_tests.csv, batch_settings.json, subsets.json; scripts in `code/` (run_batch.py, mfdfa_batch_worker.py, mfdfa2_folder_average_quiet.py, descriptive_stats.py, analyze_results.py, screener_band_counts.py).

## Fifth draft, December 28, 2026: sources for the numbers added or corrected

`code/descriptive_stats.py` and `code/analyze_results.py` were extended so that every one of these is written
by a script; the CSVs in this folder were regenerated with them, and every number the fourth draft already
reported came out unchanged (the only columns whose values changed are `sig_shuf_bh`/`sig_phase_bh`, now
adjusted within the 81 sample companies and within the 10 reference companies separately, and
`pullback_after_1sigma`, now -rho1*sigma).

| Place | Number | Source |
|---|---|---|
| §4.1: screener band sizes | the copy holding the closes of March 30, 2026 (archive commit 48025fa, dated March 31) lists 1,186 symbols with 0 < cap < $50M and 1,042 with $50M <= cap < $300M (7,061 symbols, 5,853 with a positive cap); the copy of April 1 gives 1,174 and 1,041. Written as "about 1,200" and "about 1,000". The fourth draft's "roughly 990 in each band" had no source | `code/screener_band_counts.py` on the three `*_full_tickers.json` files of that commit |
| §4.1: rank correlations of width (81 companies) | zero-return share 0.001, Table 2 share price (median close over the 930 window) -0.110, median month-end cap 0.051; over all 91: 0.002 / -0.085 / 0.044; width vs volatility 0.414 (p < 0.001) | rank_correlations.csv |
| §4.1: classified by March 2022 status | 18 nano / 31 micro / 25 small (7 not yet listed dropped) / 10 large: medians 0.305 / 0.433 / 0.439 / 0.364, KW p = 0.14, same ordering. The fourth draft's 0.31 was not reproducible; 0.30 is | robustness_table.csv, last row |
| §4.1: month-ends with a cap | 49 for 83 of the 91 companies; 40 to 48 for CTM, POCI, SCWO, CZFS, GRRR, JMSB, SMRT; 26 for AXIL | data/sample_stocks.csv, `month_ends_with_a_cap` |
| §4.2: download days | raw files of the under-$50M band and the ten large companies end on 2026-03-31 (54 files), those of the under-$300M band on 2026-04-01 (45 files); `rows_cut_at_end` is 1 for the former and 2 for the latter (40 of the 81 kept) | data/PriceHistory, data/CleanPrices/cleaning_log.csv |
| §4.2: dividend conventions | `clean_prices.py` takes a special payout out of the day-before close (return P_t/(P_{t-1}-D)-1: MBI +7.8%); `dividend_robustness.py` (addendum) adds the yield to the ex-day return ((P_t+D)/P_{t-1}-1: MBI would be +3.4%); stated in §4.2 | data/clean_prices.py, REPORT_addendum.md |
| §4.2: extreme-day check | none of the 33 unconfirmed days was altered; the ten large caps have no day with abs(log return) > 0.30 | descriptive_per_stock.csv, `n_extreme` |
| §4.2 / Table 2: share price row | median close over the 930-return window: 2.92 / 4.82 / 7.92 / 167.66 | descriptive_table.csv, `share_price_window` |
| §4.6 / §7.2: Ljung--Box | full series, 5% level: large caps reject at none of 1, 5, 10, 20 lags (0 of 10 at each); nano-caps 13 / 13 / 16 / 14 of 25; on the 930 window the large caps reject once (MSFT at 5 lags) | autocorrelation_tests.csv, `lb*_p` |
| §7.2: ensemble test | Mann--Whitney between the 200 IAAFT and 200 shuffled widths at 5%: large caps up 5 (AAPL, AMZN, GOOGL, META, PFE), down 2 (AMGN, DIS); nano-caps up 7, down 12 | mfdfa_summary_enriched.csv, `sig_linear_pos`/`sig_linear_neg`; group_table.csv |
| §7.2: GARCH-t fits | median simulated width 0.530 / 0.457 / 0.350 / 0.313 against observed 0.340 / 0.420 / 0.439 / 0.364; median nu 3.39 / 3.73 / 3.60 / 4.19; nu < 4 in 69 of 91 fits (23/25/16/5); persistence >= 1 in 6 (3 nano, 3 micro); simulated mean >= observed for 45 of 81 small (19/20/6) and 3 of 10 large | garch_table.csv |
| §7.2 / §7.3: BH over 81 | 0 at 5%, 0 at 10%; the four at the floor adjust to 0.1007; nine at the floor needed for a rejection at 5% with 200 surrogates. Within the 10 reference companies on their own, AAPL (p = 1/201) adjusts to 0.0498 | mfdfa_summary_enriched.csv, `p_shuf_bh_family`; group_table.csv |
| §7.3: variance ratio | 46 to 50 non-overlapping 20-day blocks per stock; ratios 0.874 / 0.951 / 0.971 / 0.932 | descriptive_per_stock.csv, `n_blocks20`, `ratio20` |
| §2.1 / §7.3: five-sigma days | 80 of 81 small companies and 8 of 10 large companies have at least one | descriptive_per_stock.csv, `n5sigma` |
| §7.2 / §8: pullback | median of -rho1*sigma over the 20 reversing nano-caps 0.43%; over the nine significant 0.87%; over all 25 0.21% | autocorrelation_tests.csv, `pullback_linear` |

Still computed outside the pipeline, for Section 6 to reproduce: the bootstrap CI for the difference of the
nano and large medians (percentile, 5,000 resamples) and the 0.20 detectable difference (two-sample
comparison, 25 against 10, pooled SD 0.19, 5% level, 80% power).

Open: `screener_checks.py` (addendum) picks its month-ends slightly differently from `sample_stocks.csv`
(84 of 91 stocks have the same count), so Table 2's market-value row (sample_stocks.csv) and its
dollar-volume row (screener_month_ends.csv) do not rest on exactly the same set of month-ends; the caption no
longer says they do. Aligning them means pointing `screener_checks.py` at the month-ends recorded in
`sample_stocks.csv`.
