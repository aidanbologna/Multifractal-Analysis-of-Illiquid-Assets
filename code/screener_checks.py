"""Checks against the nightly copies of Nasdaq's stock screener (Reichel 2026).

    python screener_checks.py [--archive PATH] [--clean ../data/CleanPrices]
                              [--raw ../data/PriceHistory] [--stocks ../data/sample_stocks.csv]
                              [--out ../results]

The archive (https://github.com/rreichel3/US-Stock-Symbols) commits one copy of the
screener per trading day, a few minutes after midnight UTC, so a commit dated D holds the
closes of the trading day before D (a commit made after 19:00 UTC holds that day's own).
Without --archive the script makes a blob-less clone next to the results folder.

Writes
  screener_month_ends.csv   each sample stock at each of the 49 month-ends: price, volume,
                            market cap, dollar volume (Table 2's liquidity rows)
  extreme_day_check.csv     each |log return| > 0.3 day checked against the screener's closes
  spac_pre_post.csv         daily moves of the six removed SPACs before and after their mergers
  screener_checks.txt       the numbers quoted in Sections 4.1, 4.2, 4.4, 4.5 and 4.6
"""
import argparse
import datetime as dt
import glob
import json
import os
import subprocess

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXCH = {"Nasdaq": "nasdaq", "NYSE": "nyse", "NYSE American": "amex"}
GROUP = {"nano-cap": "nano", "micro-cap": "micro", "small-cap (above $300M)": "small", "large-cap control": "large"}
FIRST, LAST = "2022-03-31", "2026-03-30"


def sh(args, cwd, binary=False):
    r = subprocess.run(args, cwd=cwd, capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode()


def trading_dates(archive):
    """{trading date: commit} from the archive's history."""
    out = {}
    for line in sh(["git", "log", "--format=%H %aI"], archive).splitlines():
        h, ts = line.split()
        u = dt.datetime.fromisoformat(ts).astimezone(dt.timezone.utc)
        td = u.date() if u.hour >= 19 else (u - dt.timedelta(days=1)).date()
        if td.isoformat() not in out or u > out[td.isoformat()][0]:
            out[td.isoformat()] = (u, h)
    return {d: h for d, (u, h) in out.items()}


class Snapshots:
    def __init__(self, archive, cache):
        self.archive, self.cache, self.commits, self.mem = archive, cache, trading_dates(archive), {}

    def table(self, day, exchange):
        key = (day, exchange)
        if key in self.mem:
            return self.mem[key]
        if day not in self.commits:
            self.mem[key] = None
            return None
        path = os.path.join(self.cache, day, exchange + ".json")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            data = sh(["git", "show", f"{self.commits[day]}:{exchange}/{exchange}_full_tickers.json"], self.archive, binary=True)
            open(path, "wb").write(data)
        s = pd.DataFrame(json.load(open(path)))
        s["symbol"] = s["symbol"].astype(str).str.strip()
        for col, pat in (("lastsale", "[$,]"), ("volume", ","), ("marketCap", ",")):
            s[col] = pd.to_numeric(s[col].astype(str).str.replace(pat, "", regex=True), errors="coerce")
        self.mem[key] = s.drop_duplicates("symbol").set_index("symbol")
        return self.mem[key]

    def all_exchanges(self, day):
        parts = [self.table(day, ex) for ex in ("nasdaq", "nyse", "amex")]
        parts = [p.assign(exchange=ex) for p, ex in zip(parts, ("nasdaq", "nyse", "amex")) if p is not None]
        return pd.concat(parts) if parts else None

    def month_ends(self, first="2022-03", last="2026-03"):
        days = sorted(self.commits)
        out = {}
        for d in days:
            if first <= d[:7] <= last:
                out[d[:7]] = d           # the last trading date of each month wins
        return [out[m] for m in sorted(out)]


def read_close(path):
    d = pd.read_csv(path)
    day = pd.to_datetime(d["Date"], utc=True).dt.strftime("%Y-%m-%d")
    close = pd.to_numeric(d["Close"].astype(str).str.replace(",", ""), errors="coerce")
    return pd.Series(close.values, index=day.values).sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default=None)
    ap.add_argument("--clean", default=os.path.join(HERE, "..", "data", "CleanPrices"))
    ap.add_argument("--raw", default=os.path.join(HERE, "..", "data", "PriceHistory"))
    ap.add_argument("--stocks", default=os.path.join(HERE, "..", "data", "sample_stocks.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    archive = a.archive or os.path.join(out, "..", "US-Stock-Symbols")
    if not os.path.isdir(os.path.join(archive, ".git")):
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout",
                        "https://github.com/rreichel3/US-Stock-Symbols.git", archive], check=True)
    snaps = Snapshots(archive, os.path.join(out, "..", "screener_cache"))
    lines = []
    say = lambda s: (print(s), lines.append(s))

    stocks = pd.read_csv(a.stocks)
    kept = stocks[~stocks.suggested_label.str.startswith("drop")].copy()
    kept["group"] = kept.suggested_label.map(GROUP)
    small81 = kept[kept.group != "large"]

    # --- Table 2 liquidity rows: month-end snapshots -------------------------------------------
    me = snaps.month_ends()
    say(f"month-end snapshots: {len(me)} ({me[0]} .. {me[-1]})")
    rows = []
    for day in me:
        s = snaps.all_exchanges(day)
        for t, g in zip(kept.ticker, kept.group):
            if t in s.index:
                r = s.loc[t]
                rows.append(dict(ticker=t, group=g, date=day, lastsale=r.lastsale, volume=r.volume,
                                 market_cap=r.marketCap, dollar_volume=r.volume * r.lastsale))
    me_rows = pd.DataFrame(rows)
    me_rows.to_csv(os.path.join(out, "screener_month_ends.csv"), index=False)
    per = me_rows.groupby(["ticker", "group"]).agg(month_ends=("date", "count"), median_cap=("market_cap", "median"),
                                                   median_dollar_volume=("dollar_volume", "median"),
                                                   median_volume=("volume", "median")).reset_index()
    for col, label in (("median_dollar_volume", "dollar volume"), ("median_volume", "share volume"), ("median_cap", "market cap")):
        g = per.groupby("group")[col].median()
        say(f"group medians of the per-stock median month-end {label}: " +
            ", ".join(f"{k} {g[k]:,.0f}" for k in ("nano", "micro", "small", "large")))

    # --- Section 4.1: nano and micro caps of March 2022 still listed under the same symbol and name
    s22 = snaps.all_exchanges("2022-03-31")
    s26 = snaps.all_exchanges(LAST)
    band = s22[(s22.marketCap > 0) & (s22.marketCap < 300e6)]
    keys26 = set(zip(s26.index, s26["name"]))
    gone = np.array([(sym, nm) not in keys26 for sym, nm in zip(band.index, band["name"])])
    gone_sym = ~band.index.isin(s26.index)
    say(f"March 31, 2022 companies with 0 < cap < $300M: {len(band)}; not in the {LAST} list under the same symbol: "
        f"{gone_sym.sum()} ({gone_sym.mean():.1%}); same symbol and name: {gone.sum()} ({gone.mean():.1%})")

    # --- Section 4.4: sample tickers absent from the March 2021 list ----------------------------
    s21 = snaps.all_exchanges("2021-03-31")
    absent = [t for t in small81.ticker if t not in s21.index]
    say(f"of the 81 sample tickers, absent from the 2021-03-31 list: {len(absent)} ({len(absent) / 81:.1%}): {' '.join(absent)}")

    # --- Section 4.2: extreme returns against the screener's closes -----------------------------
    exch = stocks.set_index("ticker")["exchange"].map(EXCH)
    raw = {os.path.splitext(os.path.basename(f))[0]: read_close(f) for f in glob.glob(os.path.join(a.raw, "*", "*.csv"))}
    cal = pd.read_csv(os.path.join(a.clean, "LargeCap", "AAPL.csv")).Date.tolist()
    nxt = {d: cal[i + 1] for i, d in enumerate(cal[:-1])}
    checks = []
    for f in sorted(glob.glob(os.path.join(a.clean, "*", "*.csv"))):
        t = os.path.splitext(os.path.basename(f))[0]
        if t == "cleaning_log":
            continue
        c = pd.read_csv(f)
        lr = np.log(c.Close).diff()
        for i in np.where(lr.abs() > 0.3)[0]:
            d0, d1 = c.Date.iloc[i - 1], c.Date.iloc[i]
            r0, r1 = raw[t].get(d0, np.nan), raw[t].get(d1, np.nan)
            fid = np.log(r1 / r0) if not (pd.isna(r0) or pd.isna(r1)) else np.nan
            status, s0, s1 = None, np.nan, np.nan
            seen = []
            for lag in (0, 1):      # the archive's copy of a day can be one commit late
                a0, a1 = (d0, d1) if lag == 0 else (nxt.get(d0), nxt.get(d1))
                if a0 is None or a1 is None:
                    continue
                t0, t1 = snaps.table(a0, exch[t]), snaps.table(a1, exch[t])
                if t0 is None or t1 is None:
                    seen.append("no snapshot"); continue
                p0 = t0.lastsale.get(t, np.nan); p1 = t1.lastsale.get(t, np.nan)
                if pd.isna(p0) or pd.isna(p1):
                    seen.append("not listed"); continue
                if lag == 0:
                    s0, s1 = p0, p1
                if not pd.isna(fid) and abs(np.log(p1 / p0) - fid) <= 0.02:
                    status = "matched" if lag == 0 else "matched (archive one day late)"
                    break
            if status is None:
                status = ("filled day (no Fidelity close)" if pd.isna(fid) else
                          "not listed on an exchange that day" if "not listed" in seen else
                          "no snapshot for the day" if seen and all(x == "no snapshot" for x in seen) else "move differs")
            checks.append(dict(ticker=t, day_before=d0, day=d1, log_return=round(float(lr.iloc[i]), 4),
                               fidelity_close_before=r0, fidelity_close=r1, screener_close_before=s0, screener_close=s1, status=status))
    chk = pd.DataFrame(checks)
    chk.to_csv(os.path.join(out, "extreme_day_check.csv"), index=False)
    matched = chk.status.str.startswith("matched").sum()
    say(f"extreme days (|log return| > 0.3): {len(chk)}; matched the screener's closes: {matched}; "
        f"unconfirmed: {len(chk) - matched} -> {chk[~chk.status.str.startswith('matched')].status.value_counts().to_dict()}")

    # --- Section 4.5: the six SPACs before and after their mergers ------------------------------
    sp = []
    for t in stocks[stocks.suggested_label == "drop: was a SPAC"].ticker:
        files = glob.glob(os.path.join(a.raw, "*", f"{t}.csv"))
        if not files:
            say(f"{t}: raw file not found under {a.raw}"); continue
        c = read_close(files[0])
        c = c[(c.index >= FIRST) & (c.index <= LAST)].dropna()
        r = np.log(c).diff().dropna()
        k = int(stocks.set_index("ticker").loc[t, "month_ends_as_SPAC"])
        pre, post = r[r.index <= me[k - 1]], r[r.index > me[k]]
        sp.append(dict(ticker=t, spac_month_ends=k, pre_days=len(pre), post_days=len(post),
                       pre_median_abs_move_pct=100 * pre.abs().median(), post_median_abs_move_pct=100 * post.abs().median(),
                       pre_sd_pct=100 * pre.std(), post_sd_pct=100 * post.std()))
    sp = pd.DataFrame(sp)
    sp.to_csv(os.path.join(out, "spac_pre_post.csv"), index=False)
    say(f"SPACs: median absolute daily move before the merger {sp.pre_median_abs_move_pct.median():.2f}%, after {sp.post_median_abs_move_pct.median():.2f}% (medians over the six)")

    open(os.path.join(out, "screener_checks.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
