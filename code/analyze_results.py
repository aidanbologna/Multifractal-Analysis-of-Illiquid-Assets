"""Group medians, source decomposition, significance counts, R2 diagnostics, GARCH summary,
cross-sectional regressions and robustness rows from the batch output.

    python analyze_results.py [--results ../results] [--skip-extra-gaussian]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ORDER = ["nano", "micro", "small", "large"]
OTC7 = ["AXIL", "CTM", "POCI", "SCWO", "CZFS", "JMSB", "GRRR"]  # not listed under the current ticker all period


def med(X, c):
    return X.groupby("group")[c].median().reindex(ORDER)


def kw(X, c):
    return stats.kruskal(*[X.loc[X.group == g, c].values for g in ORDER]).pvalue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--skip-extra-gaussian", action="store_true")
    a = ap.parse_args()
    R = os.path.abspath(a.results)
    P = lambda name: os.path.join(R, name)
    runs = os.path.join(R, "per_stock", "main")

    S = pd.read_csv(P("mfdfa_summary.csv")).set_index("ticker")
    G = pd.read_csv(P("gaussian_baseline.csv"))
    GA = pd.read_csv(P("garch_test.csv")).set_index("ticker")
    DD = pd.read_csv(P("mfdfa_summary_dropfilled.csv")).set_index("ticker")
    D = pd.read_csv(P("descriptive_per_stock.csv")).set_index("ticker")
    st = json.load(open(P("batch_settings.json")))
    foreign = sorted(D.index[(D.group != "large") & (D.country != "United States")].tolist())

    for X in (S, DD):
        X["share_shuf"] = X.width_shuf / X.width
        X["share_phase"] = X.width_phase / X.width
        X["share_linear"] = X.comp_linear / X.width
        X["share_nonlinear"] = X.comp_nonlinear / X.width
        X["sig_shuf"] = X.p_shuf < 0.05
        X["sig_shuf_bh"] = X.p_shuf_bh < 0.05
        X["sig_phase"] = X.p_phase < 0.05
        X["sig_phase_bh"] = X.p_phase_bh < 0.05

    q = np.linspace(st["q_min"], st["q_max"], st["n_q"])
    core = np.abs(q) <= st["q_core"]
    for t in S.index:
        z = np.load(os.path.join(runs, t + ".npz"))
        S.loc[t, "r2h_min_all"] = np.nanmin(z["r2_hq"])
        S.loc[t, "r2h_min_core"] = np.nanmin(z["r2_hq"][core])
        S.loc[t, "r2a_min_all"] = np.nanmin(z["r2_alpha"])
        S.loc[t, "r2a_min_core"] = np.nanmin(z["r2_alpha"][core])
        S.loc[t, "h2"] = z["Hq"][np.argmin(np.abs(q - 2.0))]
        S.loc[t, "p_linear_mw"] = stats.mannwhitneyu(z["phase_widths"], z["shuf_widths"]).pvalue
        S.loc[t, "linear_sign"] = np.sign(z["phase_widths"].mean() - z["shuf_widths"].mean())
    for c in ("exkurt", "voltrend", "corwin_schultz", "roll_spread", "median_cap_musd"):
        S[c] = D.loc[S.index, c]
    S["sig_linear_pos"] = (S.p_linear_mw < 0.05) & (S.linear_sign > 0)
    S["sig_linear_neg"] = (S.p_linear_mw < 0.05) & (S.linear_sign < 0)
    S.to_csv(P("mfdfa_summary_enriched.csv"))
    small, large = S[S.group != "large"], S[S.group == "large"]

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")

    cols = ["width", "width_shuf", "width_phase", "width_core", "share_shuf", "share_phase", "share_linear",
            "share_nonlinear", "deg_frac", "h2", "volatility", "zero_frac"]
    T = pd.DataFrame({c: med(S, c) for c in cols})
    T["n"] = S.groupby("group").size().reindex(ORDER)
    for c in ("sig_shuf", "sig_shuf_bh", "sig_phase", "sig_phase_bh", "sig_linear_pos", "sig_linear_neg"):
        T["n_" + c] = S.groupby("group")[c].sum().reindex(ORDER)
    T["mean_width"] = S.groupby("group").width.mean().reindex(ORDER)
    T["sd_width"] = S.groupby("group").width.std().reindex(ORDER)
    T["kw_p_width"] = kw(S, "width")
    T["kw_p_width_core"] = kw(S, "width_core")
    T.to_csv(P("group_table.csv"))
    print(T.T)

    dec = pd.DataFrame({"width": med(S, "width"), "distribution": med(S, "comp_distribution"),
                        "linear": med(S, "comp_linear"), "nonlinear": med(S, "comp_nonlinear"),
                        "share_shuf": med(S, "share_shuf"), "share_linear": med(S, "share_linear"),
                        "share_nonlinear": med(S, "share_nonlinear"), "share_phase": med(S, "share_phase")})
    dec["gaussian_iid_width"] = G.width.mean()
    dec.to_csv(P("decomposition_table.csv"))

    floor = 1 / (st["n_surr"] + 1) + 1e-9
    print(f"small stocks wider than shuffles: p<0.05 {int(small.sig_shuf.sum())}, at floor {int((small.p_shuf <= floor).sum())}, "
          f"BH<0.10 {int((small.p_shuf_bh < 0.10).sum())}, BH<0.05 {int(small.sig_shuf_bh.sum())}")
    print(f"gaussian N={st['max_n']}: mean {G.width.mean():.4f}, 95th pct {G.width.quantile(0.95):.4f}")

    if not a.skip_extra_gaussian:
        import mfdfa_batch_worker as W
        with ProcessPoolExecutor() as pool:
            g1001 = pd.DataFrame(list(pool.map(W.gaussian_one, [(20_000 + k, 1001, 1001 // 8) for k in range(1000)], chunksize=20)))
            g208 = pd.DataFrame(list(pool.map(W.gaussian_one, [(30_000 + k, 208, 208 // 8) for k in range(1000)], chunksize=20)))
        g1001.to_csv(P("gaussian_baseline_n1001.csv"), index=False)
        g208.to_csv(P("gaussian_baseline_n208.csv"), index=False)
        print(f"gaussian N=1001: mean {g1001.width.mean():.4f}; N=208: mean {g208.width.mean():.4f}")

    weak = small.r2h_min_all < 0.9
    print(f"weak h(q) fits: {int(weak.sum())} (kurtosis {small.loc[weak, 'exkurt'].median():.0f} vs {small.loc[~weak, 'exkurt'].median():.0f}, "
          f"width {small.loc[weak, 'width'].median():.2f} vs {small.loc[~weak, 'width'].median():.2f}); "
          f"pass on |q|<=2: {int((small.r2h_min_core >= 0.9).sum())}")

    def t3(X):
        return dict(mean_width=X.width.mean(), median_width=X.width.median(), sd_width=X.width.std(),
                    iqr_width=X.width.quantile(.75) - X.width.quantile(.25), mean_h2=X.h2.mean(),
                    mean_volatility=X.volatility.mean())
    T3 = pd.DataFrame({"illiquid_81": t3(small), "liquid_10": t3(large)})
    T3.to_csv(P("table3_illiquid_vs_liquid.csv"))
    print(T3)

    GA["share_garch"] = GA.garch_width_mean / GA.width
    GA["sig_garch"] = GA.p_garch < 0.05
    GA["sig_garch_bh"] = GA.p_garch_bh < 0.05
    gt = pd.DataFrame({c: med(GA, c) for c in ("width", "garch_width_mean", "share_garch", "width_stdresid",
                                                "width_core_stdresid", "nu", "persistence", "n5_uncond", "n5_cond")})
    gt["n_sig_garch"] = GA.groupby("group").sig_garch.sum().reindex(ORDER)
    gt["n_sig_garch_bh"] = GA.groupby("group").sig_garch_bh.sum().reindex(ORDER)
    gt.to_csv(P("garch_table.csv"))
    print(gt.T)

    Rg = S.copy()
    Rg["log_price"] = np.log(Rg.avg_price)
    Rg["log_cap"] = np.log(Rg.median_cap_musd)
    Rg["zero_pct"] = 100 * Rg.zero_frac
    Rg["vol_pct"] = 100 * Rg.volatility
    Rg["cs_pct"] = 100 * Rg.corwin_schultz
    rows = []

    def ols(y, xs, sub, label):
        d = sub[[y] + xs].dropna()
        m = sm.OLS(d[y], sm.add_constant(d[xs])).fit(cov_type="HC1")
        for k in m.params.index:
            rows.append(dict(spec=label, y=y, term=k, coef=m.params[k], se=m.bse[k], t=m.tvalues[k],
                             p=m.pvalues[k], n=int(m.nobs), r2=m.rsquared))
        print(f"  [{label}] {y}: " + "; ".join(f"{k} {m.params[k]:+.4f} (p={m.pvalues[k]:.3f})" for k in xs)
              + f" | R2 {m.rsquared:.3f}")

    for y in ("width", "width_core"):
        ols(y, ["zero_pct", "vol_pct", "log_price", "log_cap"], Rg, "all91 zero-return")
        ols(y, ["zero_pct", "vol_pct", "log_price", "log_cap"], Rg[Rg.group != "large"], "81 zero-return")
        ols(y, ["cs_pct", "vol_pct", "log_price", "log_cap"], Rg, "all91 Corwin-Schultz")
        ols(y, ["zero_pct", "vol_pct", "log_price"], Rg, "all91 zero-return, no cap")
        ols(y, ["log_cap"], Rg, "all91 cap only")
    pd.DataFrame(rows).to_csv(P("regression_table.csv"), index=False)

    rob = []

    def rob_row(label, X):
        sm_ = X[X.group != "large"]
        r = {"treatment": label, "n_small": len(sm_), "n_large": int((X.group == "large").sum())}
        for g in ORDER:
            r[f"median_width_{g}"] = X.loc[X.group == g, "width"].median()
            r[f"median_share_phase_{g}"] = X.loc[X.group == g, "share_phase"].median()
        r["kw_p_width"] = kw(X, "width")
        r["n_sig_shuf"] = int(sm_.sig_shuf.sum())
        r["n_sig_shuf_bh"] = int(sm_.sig_shuf_bh.sum())
        r["n_sig_phase"] = int(sm_.sig_phase.sum())
        r["nano_vs_large_MW_p"] = stats.mannwhitneyu(X.loc[X.group == "nano", "width"],
                                                     X.loc[X.group == "large", "width"]).pvalue
        rob.append(r)
        print(f"  {label:38s} " + " ".join(f"{g} {r[f'median_width_{g}']:.3f}" for g in ORDER)
              + f" | KW p {r['kw_p_width']:.3f} | wider than shuffles {r['n_sig_shuf']} (BH {r['n_sig_shuf_bh']})")

    rob_row(f"main run (filled days kept, N={st['max_n']})", S)
    rob_row(f"filled rows deleted (N={st['max_n_del']}, s_max={st['s_max_del']})", DD)
    rob_row("without 7 stocks not listed all period", S.drop(OTC7))
    rob_row("without foreign or no-country stocks", S.drop(foreign))
    rob_row("without stale-segment stocks (deg_frac>0.1)", S[S.deg_frac <= 0.1])
    pd.DataFrame(rob).to_csv(P("robustness_table.csv"), index=False)
    print("Spearman width vs volatility trend: rho %.3f, p %.3f" % tuple(stats.spearmanr(S.width, S.voltrend)[:2]))


if __name__ == "__main__":
    main()
