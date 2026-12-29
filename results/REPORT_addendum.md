# Addendum, December 29, 2026: sources for the remaining numbers, and the dividend robustness row

Two scripts were added. `code/screener_checks.py` reads the nightly copies of Nasdaq's stock
screener (Reichel 2026, the archive the paper already cites for market capitalizations) and writes
`results/screener_month_ends.csv`, `results/extreme_day_check.csv`, `results/spac_pre_post.csv` and
`results/screener_checks.txt`. `code/dividend_robustness.py` removes cash dividends and reruns the
authors' estimator; it writes `data/dividends_yahoo.csv`, `data/yahoo_closes_payers.csv`,
`data/dividends_applied.csv`, `data/dividends_skipped.csv`, `data/dividend_payers.json`,
`data/CleanPrices_divadj/`, `results/mfdfa_summary_divadj.csv`,
`results/mfdfa_summary_divadj_payers.csv`, `results/per_stock/divadj/` and
`results/robustness_dividends.csv`. `data/PriceHistory/NanoCapStocks/BENF.csv`, the one raw file the
package lacked, was added from the April download.

## Screener archive: how a copy is dated

The archive commits one copy per trading day a few minutes after midnight UTC, so a commit dated D
holds the closes of the trading day before D; the few commits made after 19:00 UTC hold that day's
own closes. Month-end = the last trading date of each month, March 2022 to March 2026 (49 copies);
the March 2026 copy is the one of March 31. For a few days the archive's copy is one commit late;
the extreme-day check allows for that.

| Place | Was | Now | Source |
|---|---|---|---|
| Table 2, §4.3, §7.3, §8: dollars traded per day (nano/micro/small/large) | $50K / $330K / $2.2M / $2.6B, no source | $56K / $350K / $2.7M / $3.0B: group medians of each stock's median, over the 49 month-end copies, of that day's volume times price | screener_month_ends.csv |
| §4.4: shares traded per day, median nano-cap | 21,000, no source | 26,000 (same definition) | screener_month_ends.csv |
| §4.1: nano- and micro-caps of March 2022 no longer listed under the same ticker or name | "approximately 40%" | 2,355 companies with 0 < cap < $300M on March 31, 2022; 1,197 (50.8%) not in the March 30, 2026 lists under the same symbol, 1,333 (56.6%) under the same symbol and name | screener_checks.txt |
| §4.2: extreme days (log return beyond 0.30 in absolute value) checked against Nasdaq's closes | 223 of 245 matched, 22 unconfirmed | 212 matched (196 same day, 16 with the archive's copy a day late); 33 unconfirmed: 20 on days the stock was not in an exchange list under its current ticker (AXIL 8, NTRP 7, CTM 2, ELUT 2, IMMP 1, SCWO 1), 6 on days the archive has no copy of, 3 filled days with no Fidelity close, 4 where the previous day's screener price differs from Fidelity's by 2–4% | extreme_day_check.csv |
| §4.4: sample companies not listed in March 2021 | 19 (23.5%) | 23 of 81 tickers (28.4%) absent from the March 31, 2021 lists; some traded under an earlier ticker (CNVS, ELUT, LSTA, MGLD, NTRP), so this counts renamings as well as later listings | screener_checks.txt |
| §4.5: SPAC daily moves before and after the merger | "around 0.1%" and "around 3%" | median absolute daily log return, medians over the six: 0.10% before, 3.14% after (standard deviations 0.74% and 7.68%); the merger month is placed between the last month-end on which the screener still showed the company as a SPAC and the next | spac_pre_post.csv |
| Market value, Table 2 | $36M / $151M / $465M / $681B (sample_stocks.csv) | unchanged; the archive gives $37M / $152M / $453M / $704B with this script's month-end choice (84 of 91 stocks have the same number of month-ends as sample_stocks.csv) | screener_month_ends.csv |

## Dividends (Section 4.2's robustness row)

Run on Aidan's computer on December 29, 2026 (6 cores, about 7 minutes). Ex-dividend dates and
per-share amounts from Yahoo Finance through yfinance 1.9.0 for all 91 tickers: 372 dividend rows,
30 payers (Yahoo returned nothing for USEG, KFS and TOI, none of them a dividend payer in the
window). Ten of the rows are the special payouts that `clean_prices.py` already took out of the
history (CIX 3, MBI 1, SITC 4, WEYS 2) and were skipped; the Curbline spin-off is not a Yahoo
dividend. The remaining 355 ex-dividend days in 29 stocks (9 of the 10 large caps, 3 nano-caps,
12 micro-caps, 5 small-caps) were adjusted by replacing the return into the ex-date with
ln(P_t / P_{t-1} + y), y = dividend / Yahoo's close the day before, so the dividend is counted as
reinvested. The yield is used rather than the dollar amount because Fidelity and the cleaning
rescaled parts of the price history. Median ex-day yield: 0.7% of price for the large caps (0.4 of
a daily standard deviation), 1.0% micro, 0.9% small, 2.9% nano (1.2 standard deviations); the
largest is 4.6% (SACH).

The 29 adjusted series were rerun with the authors' estimator and the main run's settings (930
returns, s = 15–116, 200 shuffled and 200 IAAFT copies, seed 42); the other 62 stocks keep their
main-run rows.

| | nano | micro | small | large |
|---|---|---|---|---|
| median width, main run | 0.340 | 0.420 | 0.439 | 0.364 |
| median width, dividends removed | 0.340 | 0.420 | 0.439 | 0.382 |
| median share kept under IAAFT | 0.87 | 0.81 | 0.88 | 0.72 |

Kruskal–Wallis p = 0.46 (main run 0.45); nano vs large Mann–Whitney p = 0.43 (0.45); 21 of 81 small
companies beat 95% of their shuffled copies (21), 0 after Benjamini–Hochberg at 5%; large caps
beating their shuffles 5 of 10 (6). Per-stock width changes among the 29 payers run from −0.055 to
+0.077, median 0.000. The paper's sentence in Section 4.2 now reads that removing cash dividends
changes no group median width by more than 0.02. Files: `results/robustness_dividends.csv`,
`results/mfdfa_summary_divadj.csv`, `results/mfdfa_summary_divadj_payers.csv`,
`data/dividends_applied.csv`.

## Text changes made with these results

Table 2 (dollars traded per day and its caption), §4.1 (attrition share), §4.2 (extreme-day
check; dividend sentence), §4.3 and §8 (dollar volume), §4.4 (shares per day; March 2021 count),
§4.5 (SPAC moves as the median absolute return), §7.3 ($56,000 and about 18 days). A bib entry
`yahoofinance2026` was added.
