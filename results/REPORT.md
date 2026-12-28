# Recomputed numbers for *Multifractal Analysis of Illiquid Assets* (second draft)

Run on Aidan's computer on 2026-12-28 with the authors' pipeline `mfdfa2_folder_average_quiet.py` (copied here as `mfdfa_authors.py`) through `mfdfa_batch_worker.py`, which calls the authors' functions unchanged and only replaces their per-ensemble process pool with one pool over stocks. Input: `MFDFA_clean_prices.zip` (91 cleaned series) and the raw Fidelity files (highs and lows only). Settings (`batch_settings.json`): every stock cut to its most recent 930 returns, s from 15 to 116 (33 values of q from -4 to 4, detrending order 2), 200 shuffled and 200 IAAFT copies per stock, seed 42; Benjamini--Hochberg over the stocks. Per-stock arrays (alpha(q), f(alpha), h(q), every surrogate width) are in `.cache/mfdfa_runs/<TICKER>.npz`.

## What changed in the paper, and where each number comes from

| Place | Was | Now | Source |
|---|---|---|---|
| group medians (nano/micro/small/large) | 0.36/0.41/0.47/0.38 | 0.34/0.42/0.44/0.36 | group_table.csv, `width` |
| four-group test | p = 0.54 | Kruskal--Wallis p = 0.45 | group_table.csv, `kw_p_width` |
| width kept under IAAFT, median nano-cap (§8) | 84% | 87% | group_table.csv, `share_phase` (median of per-stock ratios; the ratio of medians is 93%) |
| linear share, median nano / large (§7.2) | -4% / 9% | -3% / 5% | group_table.csv, `share_linear` |
| large caps whose IAAFT width exceeds the shuffled width beyond surrogate noise (§7.2) | -- | five of 10 (reverse in 2) | mfdfa_summary_enriched.csv, `p_linear_mw`, Mann--Whitney on the two 200-member ensembles |
| stocks wider than their shuffles (§7.3, §8) | 5 of 81 | 21 of 81 at p < 0.05 (4.05 expected by chance), 4 at the lowest attainable p = 0.005, 4 at BH 10%, 0 at BH 5% | mfdfa_summary_enriched.csv, `p_shuf`, `p_shuf_bh` |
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

* The paper's "5 of 81" has no single replacement: 21 stocks beat 95% of their shuffles, 4 are at the floor p = 0.005, none survives BH at 5%. Sections 7.3 and 8 now say "only four" and "none once corrected"; choose the wording you prefer. The Table 3 rows in Section 6 were left as Grant had them (old run).
* Section 7.2's claim of evidence against weak-form efficiency in the large group now rests on a 5% linear share; I kept the claim and added that the effect is small. The IAAFT width exceeds the shuffled width beyond surrogate noise in 5 of the 10 large caps (AAPL, AMZN, GOOGL, META, PFE) and falls short in 2 (AMGN, DIS).
* If Grant uses the Corwin--Schultz spread, the reference is Corwin and Schultz (2012), Journal of Finance 67(2), 719--760: check this. It is not in references.bib.
* Figures 4 and 5 (Section 6) were not touched; Figure 5 still shows the old run's widths and Figure 4 the raw 993-day two-stock run.
* The abstract was left alone as you asked. Grant's placeholders in Sections 7.1, 7.4 and 8 are still there.
* The Mandelbrot quotation is on p. 418 of the 1963 Journal of Business article (checked against two scans), now cited as \parencite[418]{mandelbrot1963}.

## Files

mfdfa_summary.csv (per-stock batch output in the authors' format), mfdfa_summary_enriched.csv (plus R² by q range, h(2), shares, significance flags, descriptive columns), mfdfa_summary_dropfilled.csv, gaussian_baseline*.csv, garch_test.csv, garch_table.csv, group_table.csv, decomposition_table.csv, robustness_table.csv, regression_table.csv, table3_illiquid_vs_liquid.csv, descriptive_per_stock.csv, descriptive_table.csv, autocorrelation_tests.csv, batch_settings.json, subsets.json, mfdfa_batch_worker.py, mfdfa_authors.py.