"""Table 2 and the microstructure checks: zero-return share, moments, share price over the
930-return window, lag-1 autocorrelations (Bartlett band, HC-robust t-test, Ljung-Box at
1, 5, 10 and 20 lags), Roll and Corwin-Schultz spreads, 5-sigma days, the 20-day variance ratio.

    python descriptive_stats.py [--clean ../data/CleanPrices] [--raw ../data/PriceHistory]
                                [--stocks ../data/sample_stocks.csv] [--out ../results]
                                [--window 930]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

GROUP = {"NanoCap": "nano", "MicroCap": "micro", "SmallCap": "small", "LargeCap": "large"}
ORDER = ["nano", "micro", "small", "large"]


def lag1(x):
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def ac_tests(r):
    x, y = r[:-1] - r[:-1].mean(), r[1:] - r[1:].mean()
    n = len(x)
    rho = float(np.corrcoef(x, y)[0, 1])
    b = float(np.sum(x * y) / np.sum(x * x))
    e = y - b * x
    se_hc = float(np.sqrt(np.sum(x ** 2 * e ** 2)) / np.sum(x ** 2))
    q1 = n * (n + 2) * rho ** 2 / (n - 1)
    return rho, b, b / se_hc, float(1 - stats.chi2.cdf(q1, 1))


def corwin_schultz(h, l):
    h, l = np.asarray(h, float), np.asarray(l, float)
    ok = np.isfinite(h) & np.isfinite(l) & (h > 0) & (l > 0) & (h >= l)
    h, l = h[ok], l[ok]
    beta = np.log(h[:-1] / l[:-1]) ** 2 + np.log(h[1:] / l[1:]) ** 2
    gamma = np.log(np.maximum(h[:-1], h[1:]) / np.minimum(l[:-1], l[1:])) ** 2
    k = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = np.maximum((np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k), 0.0)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return float(np.mean(s)), int(len(s))


def longest_zero_run(r):
    best = cur = 0
    for v in r:
        cur = cur + 1 if v == 0 else 0
        best = max(best, cur)
    return best


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default=os.path.join(here, "..", "data", "CleanPrices"))
    ap.add_argument("--raw", default=os.path.join(here, "..", "data", "PriceHistory"))
    ap.add_argument("--stocks", default=os.path.join(here, "..", "data", "sample_stocks.csv"))
    ap.add_argument("--out", default=os.path.join(here, "..", "results"))
    ap.add_argument("--window", type=int, default=930, help="returns in the spectra window (Section 4.2)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    LB_LAGS = [1, 5, 10, 20]

    files = sorted(f for f in glob.glob(os.path.join(a.clean, "*", "*.csv"))
                   if os.path.basename(f) != "cleaning_log.csv")
    meta = pd.read_csv(a.stocks).set_index("ticker")
    raw_files = {os.path.splitext(os.path.basename(p))[0]: p
                 for p in glob.glob(os.path.join(a.raw, "*", "*.csv"))}

    rows, ac = [], []
    for f in files:
        t = os.path.splitext(os.path.basename(f))[0]
        g = GROUP[os.path.basename(os.path.dirname(f))]
        d = pd.read_csv(f)
        p = d["Close"].values.astype(float)
        dates = pd.to_datetime(d["Date"])
        filled = d["Filled"].astype(int).values
        r = np.diff(np.log(p))
        rd = dates.iloc[1:].reset_index(drop=True)
        N = len(r)
        sig = float(np.std(r))
        simple = np.exp(r) - 1

        rho = lag1(r)
        band = 1.96 / np.sqrt(N)
        nz = (r[:-1] != 0) & (r[1:] != 0)
        cov1 = float(np.cov(r[:-1], r[1:])[0, 1])
        m = N // 20
        r20 = r[N - m * 20:].reshape(m, 20).sum(axis=1)
        ld = r[(rd == pd.Timestamp("2025-04-03")).values]
        if t in raw_files:
            raw = pd.read_csv(raw_files[t])
            cs = corwin_schultz(raw["High"].values, raw["Low"].values)
        else:
            cs = (np.nan, 0)
        jb = stats.jarque_bera(r)
        info = meta.loc[t] if t in meta.index else None

        rows.append(dict(
            ticker=t, group=g, n_returns=N, n_prices=len(p),
            first_day=str(dates.iloc[0].date()), last_day=str(dates.iloc[-1].date()),
            days_filled=int(filled.sum()), any_filled=bool(filled.sum() > 0),
            max_zero_run=longest_zero_run(r), zero_share=float(np.mean(r == 0)), sigma=sig,
            share_price_window=float(np.median(p[-(a.window + 1):])),  # median close over the spectra window (Table 2)
            max_gain=float(simple.max()), max_fall=float(simple.min()),
            skew=float(stats.skew(r)), exkurt=float(stats.kurtosis(r)),
            jb_stat=float(jb.statistic), jb_p=float(jb.pvalue),
            rho1=rho, rho1_band=band, rho1_negative=bool(rho < 0), rho1_sig_negative=bool(rho < -band),
            absrho1=lag1(np.abs(r)),
            absrho1_nonzero=float(np.corrcoef(np.abs(r[:-1][nz]), np.abs(r[1:][nz]))[0, 1]) if nz.sum() > 10 else np.nan,
            pullback_after_1sigma=-rho * sig,  # -rho1 * sigma: the linear pullback after a one-sigma day (Section 7.2)
            roll_spread=2 * np.sqrt(-cov1) if cov1 < 0 else np.nan,
            corwin_schultz=cs[0], cs_pairs=cs[1],
            ratio20=float(np.std(r20) / (np.sqrt(20) * sig)), n_blocks20=int(m),
            voltrend=float(np.std(r[-252:]) / np.std(r[:252])),
            n_extreme=int(np.sum(np.abs(r) > 0.3)), n5sigma=int(np.sum(np.abs(r) > 5 * sig)),
            liberation_day_ret=float(ld[0]) if len(ld) else np.nan,
            median_cap_musd=float(info["median_market_cap_musd"]) if info is not None else np.nan,
            country=info["country"] if info is not None else None,
            status_2022=info["status_31Mar2022"] if info is not None else None,
            months_off_exchange=int(info["month_ends_off_exchange"]) if info is not None else 0,
            exchange=info["exchange"] if info is not None else None))

        for win, rr in (("full", r), (f"last{a.window}", r[-a.window:])):
            rho_, b, t_hc, p_lb = ac_tests(rr)
            s_ = float(np.std(rr))
            lb = acorr_ljungbox(rr, lags=LB_LAGS, return_df=True)["lb_pvalue"].values
            ac.append(dict(ticker=t, group=g, window=win, n=len(rr), rho1=rho_, slope=b, t_hc=t_hc,
                           p_lb=p_lb, sigma=s_, sig_neg_bartlett=rho_ < -1.96 / np.sqrt(len(rr)),
                           sig_neg_hc=t_hc < -1.96, sig_neg_lb=(rho_ < 0) and (p_lb < 0.05),
                           pullback_linear=-rho_ * s_,
                           **{f"lb{k}_p": float(v) for k, v in zip(LB_LAGS, lb)}))

    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "descriptive_per_stock.csv"), index=False)
    A = pd.DataFrame(ac)
    A.to_csv(os.path.join(a.out, "autocorrelation_tests.csv"), index=False)
    cols = ["median_cap_musd", "share_price_window", "zero_share", "sigma", "max_gain", "max_fall", "skew", "exkurt", "rho1",
            "absrho1", "absrho1_nonzero", "roll_spread", "corwin_schultz", "ratio20", "voltrend", "n5sigma",
            "pullback_after_1sigma"]
    T = D.groupby("group")[cols].median().reindex(ORDER)
    T.to_csv(os.path.join(a.out, "descriptive_table.csv"))

    small = D[D.group != "large"]
    large = D[D.group == "large"]
    nano = D[D.group == "nano"]
    an = A[(A.window == "full") & (A.group == "nano")]
    al = A[(A.window == "full") & (A.group == "large")]
    pd.set_option("display.width", 200)
    print(T.T.round(4))
    print(f"filled: {int(small.any_filled.sum())} stocks, {100 * small.days_filled.sum() / small.n_prices.sum():.2f}% of days; "
          f"longest zero run {int(small.max_zero_run.max())}")
    print(f"|log return| > 0.3: {int(small.n_extreme.sum())} days (large caps {int(large.n_extreme.sum())}); "
          f"5-sigma: {int((small.n5sigma > 0).sum())} of {len(small)} stocks, median {small.n5sigma.median():.0f}, "
          f"large caps with one {int((large.n5sigma > 0).sum())} of {len(large)}; fell on 2025-04-03: {int((small.liberation_day_ret < 0).sum())}")
    print(f"nano rho1 < 0: {int(nano.rho1_negative.sum())}; significant negative: Bartlett {int(an.sig_neg_bartlett.sum())}, "
          f"HC-robust {int(an.sig_neg_hc.sum())}; Roll spread {100 * nano[nano.rho1_negative].roll_spread.median():.2f}%, "
          f"Corwin-Schultz {100 * nano[nano.rho1_negative].corwin_schultz.median():.2f}% (reversing nano-caps); "
          f"linear pullback {100 * an[an.rho1 < 0].pullback_linear.median():.2f}%")
    for k in LB_LAGS:
        print(f"Ljung-Box {k:2d} lags, reject at 5% (full series): nano {int((an[f'lb{k}_p'] < 0.05).sum())} of {len(an)}, "
              f"large {int((al[f'lb{k}_p'] < 0.05).sum())} of {len(al)}")
    print(f"20-day blocks per stock: {int(D.n_blocks20.min())}-{int(D.n_blocks20.max())}")


if __name__ == "__main__":
    main()
