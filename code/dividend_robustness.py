"""Dividend robustness row (Section 4.2): remove cash dividends and rerun the MFDFA.

    python dividend_robustness.py [--rep ..] [--workers N] [--skip-fetch]

Steps
  1. Ex-dividend dates and per-share amounts for the 91 tickers from Yahoo Finance
     (yfinance), March 2022 to March 2026           -> data/dividends_yahoo.csv
  2. For each ex-date, the return into that day becomes ln(P_t / P_{t-1} + y), where
     y = dividend / Yahoo's close on the day before. Using the yield, not the dollar
     amount, keeps the adjustment right whatever rescaling Fidelity or clean_prices.py
     applied to the price history. Payouts that clean_prices.py already corrected
     (CIX, MBI, SITC, WEYS) are skipped.                -> data/CleanPrices_divadj/,
                                                         data/dividends_applied.csv,
                                                         data/dividends_skipped.csv
  3. The authors' estimator and surrogates (mfdfa_batch_worker.analyze_one, the settings
     of results/batch_settings.json) on every adjusted series; the other stocks keep
     their main-run rows.                               -> results/mfdfa_summary_divadj.csv,
                                                         results/per_stock/divadj/
  4. The robustness row in the layout of robustness_table.csv
                                                      -> results/robustness_dividends.csv
About 7 minutes on 6 cores for step 3.
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP_DIR = {"nano-cap": "NanoCap", "micro-cap": "MicroCap", "small-cap (above $300M)": "SmallCap", "large-cap control": "LargeCap"}
GROUP = {"NanoCap": "nano", "MicroCap": "micro", "SmallCap": "small", "LargeCap": "large"}
# ex-dates whose payout clean_prices.py already took out of the price history
CORRECTED = {"CIX": ["2022-08-19", "2024-08-19", "2025-08-18"], "MBI": ["2023-12-26"],
             "SITC": ["2024-10-01", "2025-06-30", "2025-09-02", "2025-10-31", "2025-12-15"],
             "WEYS": ["2024-11-18", "2025-11-17"]}


def fetch(tickers, out):
    import yfinance as yf
    rows, closes = [], {}
    for t in tickers:
        for attempt in range(3):
            try:
                tk = yf.Ticker(t)
                d = tk.dividends
                h = tk.history(start="2022-01-01", end="2026-04-02", auto_adjust=False)
                break
            except Exception:
                d, h = None, None
                time.sleep(2 + 3 * attempt)
        if d is None:
            print(f"  {t}: Yahoo Finance returned nothing")
            continue
        closes[t] = pd.Series(h["Close"].values, index=h.index.strftime("%Y-%m-%d"))
        d = d[(d.index >= "2022-03-01") & (d.index <= "2026-04-01")]
        for ex, amt in d.items():
            rows.append(dict(ticker=t, ex_date=ex.strftime("%Y-%m-%d"), dividend=float(amt)))
    div = pd.DataFrame(rows, columns=["ticker", "ex_date", "dividend"]).sort_values(["ticker", "ex_date"])
    div.to_csv(os.path.join(out, "dividends_yahoo.csv"), index=False)
    pd.concat({t: s for t, s in closes.items()}, names=["ticker", "date"]).rename("close").reset_index() \
        .to_csv(os.path.join(out, "yahoo_closes_payers.csv"), index=False)
    return div, closes


def adjust(rep, stocks, div, closes):
    applied, skipped = [], []
    out_root = os.path.join(rep, "data", "CleanPrices_divadj")
    for t, label in zip(stocks.ticker, stocks.suggested_label):
        g = GROUP_DIR[label]
        c = pd.read_csv(os.path.join(rep, "data", "CleanPrices", g, f"{t}.csv"))
        dates = c.Date.tolist()
        pos = {d: i for i, d in enumerate(dates)}
        close = c.Close.values.astype(float)
        adj_ret = np.diff(np.log(close))
        for ex, amt in zip(div[div.ticker == t].ex_date, div[div.ticker == t].dividend):
            if ex not in pos or pos[ex] == 0:
                continue
            i = pos[ex]
            if any(abs(i - pos[p]) <= 3 for p in CORRECTED.get(t, []) if p in pos):
                skipped.append(dict(ticker=t, ex_date=ex, dividend=amt, reason="already corrected in cleaning"))
                continue
            yc = closes.get(t)
            prev = yc[yc.index < ex] if yc is not None else None
            if prev is None or len(prev) == 0 or not prev.iloc[-1] > 0:
                skipped.append(dict(ticker=t, ex_date=ex, dividend=amt, reason="no Yahoo close before the ex-date"))
                continue
            y = amt / float(prev.iloc[-1])
            adj_ret[i - 1] = np.log(close[i] / close[i - 1] + y)
            applied.append(dict(ticker=t, group=g, ex_date=ex, dividend=amt, yahoo_close_before=float(prev.iloc[-1]),
                                yield_pct=100 * y, raw_return=np.log(close[i] / close[i - 1]), adjusted_return=adj_ret[i - 1]))
        adj_close = close[0] * np.exp(np.concatenate([[0.0], np.cumsum(adj_ret)]))
        os.makedirs(os.path.join(out_root, g), exist_ok=True)
        pd.DataFrame({"Date": c.Date, "Close": np.round(adj_close, 6), "Filled": c.Filled}).to_csv(os.path.join(out_root, g, f"{t}.csv"), index=False)
    ap, sk = pd.DataFrame(applied), pd.DataFrame(skipped)
    ap.to_csv(os.path.join(rep, "data", "dividends_applied.csv"), index=False)
    sk.to_csv(os.path.join(rep, "data", "dividends_skipped.csv"), index=False)
    payers = sorted(ap.ticker.unique()) if len(ap) else []
    json.dump(payers, open(os.path.join(rep, "data", "dividend_payers.json"), "w"))
    print(f"ex-dividend days adjusted: {len(ap)} in {len(payers)} stocks; skipped: {len(sk)}")
    return payers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", default=os.path.join(HERE, ".."))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--skip-fetch", action="store_true", help="reuse data/dividends_yahoo.csv and data/yahoo_closes_payers.csv")
    a = ap.parse_args()
    rep = os.path.abspath(a.rep)
    os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["MPLBACKEND"] = "Agg"
    sys.path.insert(0, HERE)
    import mfdfa2_folder_average_quiet as M
    import mfdfa_batch_worker as W
    from scipy import stats

    stocks = pd.read_csv(os.path.join(rep, "data", "sample_stocks.csv"))
    stocks = stocks[~stocks.suggested_label.str.startswith("drop")]
    data = os.path.join(rep, "data")
    if a.skip_fetch:
        div = pd.read_csv(os.path.join(data, "dividends_yahoo.csv"))
        yc = pd.read_csv(os.path.join(data, "yahoo_closes_payers.csv"))
        closes = {t: pd.Series(g.close.values, index=g.date.values) for t, g in yc.groupby("ticker")}
    else:
        div, closes = fetch(stocks.ticker.tolist(), data)
    payers = adjust(rep, stocks, div, closes)

    settings = json.load(open(os.path.join(rep, "results", "batch_settings.json")))
    max_n, s_max, n_surr, seed = settings["max_n"], settings["s_max"], settings["n_surr"], settings["seed"]
    files = [f for f in sorted(glob.glob(os.path.join(data, "CleanPrices_divadj", "*", "*.csv")))
             if os.path.splitext(os.path.basename(f))[0] in payers]
    groups = [GROUP[os.path.basename(os.path.dirname(f))] for f in files]
    out_dir = os.path.join(rep, "results", "per_stock", "divadj")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = [(f, g, max_n, s_max, n_surr, seed, False, out_dir) for f, g in zip(files, groups)]
        for i, row in enumerate(pool.map(W.analyze_one, jobs), 1):
            rows.append(row)
            print(f"[{time.time() - t0:5.0f}s] {i}/{len(jobs)} {row['ticker']}" + (f" ERROR {row['error']}" if "error" in row else ""), flush=True)
    da = pd.DataFrame(rows)
    da.to_csv(os.path.join(rep, "results", "mfdfa_summary_divadj_payers.csv"), index=False)

    main_run = pd.read_csv(os.path.join(rep, "results", "mfdfa_summary.csv"))
    keep = main_run[~main_run.ticker.isin(payers)].copy()
    keep["dividend_adjusted"] = False
    da2 = da[[c for c in da.columns if c in main_run.columns]].copy()
    da2["dividend_adjusted"] = True
    comb = pd.concat([keep, da2], ignore_index=True)
    small = comb[comb.group != "large"].copy()
    for col in ("p_shuf", "p_phase"):
        ok = small[col].notna().values
        small.loc[ok, col + "_bh"] = M.bh_adjust(small.loc[ok, col].values)
    comb.to_csv(os.path.join(rep, "results", "mfdfa_summary_divadj.csv"), index=False)

    G = ["nano", "micro", "small", "large"]
    med = comb.groupby("group").width.median()
    share_phase = (comb.width_phase / comb.width).groupby(comb.group).median()
    kw = stats.kruskal(*[comb[comb.group == g].width.values for g in G]).pvalue
    mw = stats.mannwhitneyu(comb[comb.group == "nano"].width, comb[comb.group == "large"].width).pvalue
    row = dict(treatment=f"cash dividends removed ({len(payers)} payers, Yahoo Finance ex-dates)",
               n_small=int((comb.group != "large").sum()), n_large=int((comb.group == "large").sum()),
               median_width_nano=med["nano"], median_share_phase_nano=share_phase["nano"],
               median_width_micro=med["micro"], median_share_phase_micro=share_phase["micro"],
               median_width_small=med["small"], median_share_phase_small=share_phase["small"],
               median_width_large=med["large"], median_share_phase_large=share_phase["large"],
               kw_p_width=kw, n_sig_shuf=int((small.p_shuf < 0.05).sum()), n_sig_shuf_bh=int((small.p_shuf_bh < 0.05).sum()),
               n_sig_phase=int((small.p_phase < 0.05).sum()), nano_vs_large_MW_p=mw)
    pd.DataFrame([row]).to_csv(os.path.join(rep, "results", "robustness_dividends.csv"), index=False)
    med_main = main_run.groupby("group").width.median()
    for g in G:
        print(f"{g:6s} median width {med_main[g]:.3f} -> {med[g]:.3f}")
    print(f"KW p {kw:.2f}; nano vs large MW p {mw:.2f}; significant vs shuffles {row['n_sig_shuf']} (BH {row['n_sig_shuf_bh']})")


if __name__ == "__main__":
    main()
