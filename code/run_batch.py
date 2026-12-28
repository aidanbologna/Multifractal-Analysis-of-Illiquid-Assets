"""MFDFA batch over the cleaned series: original + shuffled + IAAFT per stock,
a Gaussian baseline, a GARCH(1,1)-t comparison and a run with filled days deleted.

    python run_batch.py [--clean ../data/CleanPrices] [--out ../results]
                        [--workers N] [--skip-garch] [--skip-dropfilled]

About 50 minutes on 6 cores with the default 200 surrogates.
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mfdfa2_folder_average_quiet as M
import mfdfa_batch_worker as W

GROUP = {"NanoCap": "nano", "MicroCap": "micro", "SmallCap": "small", "LargeCap": "large"}


def bh_columns(df, cols):
    for col in cols:
        ok = df[col].notna().values
        df.loc[ok, col + "_bh"] = M.bh_adjust(df.loc[ok, col].values)
    return df


def run(pool, func, jobs, label, say):
    rows = []
    for i, row in enumerate(pool.map(func, jobs), 1):
        rows.append(row)
        if "error" in row:
            say(f"{label} {i}/{len(jobs)} {row['ticker']} failed: {row['error']}")
        elif i % 10 == 0 or i == len(jobs):
            say(f"{label} {i}/{len(jobs)}")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default=os.path.join(HERE, "..", "data", "CleanPrices"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--n-surr", type=int, default=M.N_SURR)
    ap.add_argument("--n-gauss", type=int, default=1000)
    ap.add_argument("--n-garch-sim", type=int, default=200)
    ap.add_argument("--seed", type=int, default=M.SEED)
    ap.add_argument("--skip-garch", action="store_true")
    ap.add_argument("--skip-dropfilled", action="store_true")
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    dirs = {k: os.path.join(out, "per_stock", k) for k in ("main", "garch", "dropfilled")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    files = sorted(f for f in glob.glob(os.path.join(a.clean, "*", "*.csv"))
                   if os.path.basename(f) != "cleaning_log.csv")
    if not files:
        sys.exit(f"no price files under {a.clean}")
    groups = [GROUP[os.path.basename(os.path.dirname(f))] for f in files]

    n_full, n_del = [], []
    for f in files:
        d = pd.read_csv(f)
        n_full.append(len(d) - 1)
        n_del.append(int((d["Filled"].astype(int) == 0).sum()) - 1)
    max_n, s_max = min(n_full), min(n_full) // 8
    max_n_del, s_max_del = min(n_del), min(n_del) // 8
    print(f"{len(files)} stocks, max_n={max_n}, s_max={s_max}; deletion run max_n={max_n_del}, s_max={s_max_del}")
    json.dump({"max_n": max_n, "s_max": s_max, "max_n_del": max_n_del, "s_max_del": s_max_del,
               "n_surr": a.n_surr, "seed": a.seed, "n_gauss": a.n_gauss, "n_garch_sim": a.n_garch_sim,
               "q_min": M.Q_MIN, "q_max": M.Q_MAX, "n_q": M.N_Q, "s_min": M.S_MIN,
               "poly_order": M.POLY_ORDER, "q_core": M.Q_CORE},
              open(os.path.join(out, "batch_settings.json"), "w"), indent=1)

    t0 = time.time()
    say = lambda msg: print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = [(f, g, max_n, s_max, a.n_surr, a.seed, False, dirs["main"]) for f, g in zip(files, groups)]
        df = bh_columns(run(pool, W.analyze_one, jobs, "main", say),
                        ("p_shuf", "p_phase", "p_core_shuf", "p_core_phase"))
        df.to_csv(os.path.join(out, "mfdfa_summary.csv"), index=False)

        g = pd.DataFrame(list(pool.map(W.gaussian_one,
                                       [(10_000 + k, max_n, s_max) for k in range(a.n_gauss)], chunksize=20)))
        g.to_csv(os.path.join(out, "gaussian_baseline.csv"), index=False)
        say(f"gaussian baseline: mean width {g.width.mean():.4f}, 95th pct {g.width.quantile(0.95):.4f}")

        if not a.skip_garch:
            jobs = [(f, g_, max_n, s_max, a.n_garch_sim, a.seed + 1, dirs["garch"]) for f, g_ in zip(files, groups)]
            ga = run(pool, W.garch_one, jobs, "garch", say)
            if "p_garch" in ga:
                ga = bh_columns(ga, ("p_garch",))
            ga.to_csv(os.path.join(out, "garch_test.csv"), index=False)

        if not a.skip_dropfilled:
            jobs = [(f, g_, max_n_del, s_max_del, a.n_surr, a.seed, True, dirs["dropfilled"]) for f, g_ in zip(files, groups)]
            dd = bh_columns(run(pool, W.analyze_one, jobs, "dropfilled", say), ("p_shuf", "p_phase"))
            dd.to_csv(os.path.join(out, "mfdfa_summary_dropfilled.csv"), index=False)
    say("done")


if __name__ == "__main__":
    main()
