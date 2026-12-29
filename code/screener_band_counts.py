"""How many symbols Nasdaq's screener listed in each market-cap band on a given day (Section 4.1).

Reads one copy of the screener as archived by Reichel (2026), github.com/rreichel3/US-Stock-Symbols:
the three files nasdaq_full_tickers.json, nyse_full_tickers.json and amex_full_tickers.json of one
commit. A commit dated D holds the closes of the trading day before D (see REPORT_addendum.md), so
the closes of March 30, 2026 are in the commit of March 31, 2026 (48025fa).

    git -C US-Stock-Symbols show 48025faed3e7059e5145ac1096214d92b1ac3bb6:nasdaq/nasdaq_full_tickers.json > snap/nasdaq_full_tickers.json
    (and the same for nyse and amex)
    python screener_band_counts.py snap

Counts are by symbol among symbols with a positive market capitalization; the screener lists
warrants, rights and preferred shares as symbols of their own, and a company with several share
classes appears once per class.
"""
import json
import os
import sys

import pandas as pd

BANDS = [("below $50M", 0, 50e6), ("$50M to $300M", 50e6, 300e6), ("$300M to $2B", 300e6, 2e9)]


def load(folder):
    rows = []
    for ex in ("nasdaq", "nyse", "amex"):
        with open(os.path.join(folder, f"{ex}_full_tickers.json")) as f:
            for d in json.load(f):
                raw = str(d.get("marketCap", "")).replace(",", "").strip()
                try:
                    cap = float(raw)
                except ValueError:
                    cap = float("nan")
                rows.append(dict(symbol=d["symbol"].strip(), name=d.get("name", ""), cap=cap, exchange=ex))
    return pd.DataFrame(rows).drop_duplicates("symbol")


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    u = load(folder)
    print(f"{len(u)} symbols, {int((u.cap > 0).sum())} with a positive market capitalization")
    for label, lo, hi in BANDS:
        n = int(((u.cap > lo) & (u.cap < hi)).sum()) if lo == 0 else int(((u.cap >= lo) & (u.cap < hi)).sum())
        print(f"  {label:14s} {n:5d} symbols")


if __name__ == "__main__":
    main()
