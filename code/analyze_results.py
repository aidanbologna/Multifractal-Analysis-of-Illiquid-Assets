"""Group medians, source decomposition, significance counts (Benjamini-Hochberg over the 81
sample companies), R2 diagnostics, GARCH summary, rank correlations, cross-sectional
regressions and robustness rows (including the March-2022 reclassification) from the batch output.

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
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ORDER = ["nano", "micro", "small", "large"]
OTC7 = ["AXIL", "CTM", "POCI", "SCWO", "CZFS", "JMSB", "GRRR"]  # not listed under the current ticker all period
STATUS_2022 = {"nano": "nano", "micro": "micro", "over300": "small"}  # sample_stocks.csv status_31Mar2022 -> group


def med(X, c):
    return X.groupby("group")[c].median().reindex(ORDER)


def kw(X, c):
    return stats.kruskal(*[X.loc[X.group == g, c].values for g in ORDER]).pvalue


def bh_by_family(X, col):
    """BH-adjusted p-values within each test family: the 81 sample companies together, the
    10 reference companies together. run_batch.py's *_bh columns adjust over all 91 at once."""
    out = pd.Series(np.nan, index=X.index)
    for fam in (X.group != "large", X.group == "large"):
        ok = fam & X[col].notna()
        if ok.any():
            out[ok] = multipletests(X.loc[ok, col].values, method="fdr_bh")[1]
    return out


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
        X["share_temporal"] = X.comp_temporal / X.width
        X["sig_shuf"] = X.p_shuf < 0.05
        X["sig_phase"] = X.p_phase < 0.05
        if "p_core_shuf" in X:
            X["sig_core_shuf"] = X.p_core_shuf < 0.05
        # the paper's correction runs over the 81 sample companies (and the 10 reference
        # companies on their own); the batch's p_*_bh columns ran over all 91 together
        for c in ("p_shuf", "p_phase", "p_core_shuf", "p_core_phase"):
            if c in X:
                X[c + "_bh_family"] = bh_by_family(X, c)
        X["sig_shuf_bh"] = X.p_shuf_bh_family < 0.05
        X["sig_shuf_bh10"] = X.p_shuf_bh_family < 0.10
        X["sig_phase_bh"] = X.p_phase_bh_family < 0.05
        X["sig_shuf_bh_all91"] = X.p_shuf_bh < 0.05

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
        S.loc[t, "phase_width_p95"] = np.nanpercentile(z["phase_widths"], 95)
        S.loc[t, "shuf_width_p95"] = np.nanpercentile(z["shuf_widths"], 95)
    for c in ("exkurt", "voltrend", "corwin_schultz", "roll_spread", "median_cap_musd", "zero_share",
              "share_price_window", "status_2022"):
        if c in D:
            S[c] = D.loc[S.index, c]
    S["zero_share_full"] = S["zero_share"]  # zero-return share on the full series (zero_frac is the 930 window)
    S["sig_linear_pos"] = (S.p_linear_mw < 0.05) & (S.linear_sign > 0)
    S["sig_linear_neg"] = (S.p_linear_mw < 0.05) & (S.linear_sign < 0)
    S.to_csv(P("mfdfa_summary_enriched.csv"))
    small, large = S[S.group != "large"], S[S.group == "large"]

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")

    cols = ["width", "width_shuf", "width_phase", "width_core", "width_core_shuf", "width_core_phase", "dh",
            "share_shuf", "share_phase", "share_linear", "share_nonlinear", "share_temporal", "deg_frac", "h2",
            "volatility", "zero_frac"]
    T = pd.DataFrame({c: med(S, c) for c in cols})
    T["n"] = S.groupby("group").size().reindex(ORDER)
    for c in ("sig_shuf", "sig_shuf_bh", "sig_shuf_bh10", "sig_phase", "sig_phase_bh", "sig_core_shuf",
              "sig_linear_pos", "sig_linear_neg"):
        T["n_" + c] = S.groupby("group")[c].sum().reindex(ORDER)
    if "share_price_window" in S:
        T["share_price_window"] = med(S, "share_price_window")  # Table 2's share-price row
    T["mean_width"] = S.groupby("group").width.mean().reindex(ORDER)
    T["sd_width"] = S.groupby("group").width.std().reindex(ORDER)
    T["kw_p_width"] = kw(S, "width")
    T["kw_p_width_core"] = kw(S, "width_core")
    T["kw_p_share_phase"] = kw(S, "share_phase")
    T.to_csv(P("group_table.csv"))
    print(T.T)

    dec = pd.DataFrame({"width": med(S, "width"), "distribution (shuffled)": med(S, "comp_distribution"),
                        "linear (IAAFT - shuffled)": med(S, "comp_linear"), "nonlinear (original - IAAFT)": med(S, "comp_nonlinear"),
                        "share_shuf": med(S, "share_shuf"), "share_linear": med(S, "share_linear"),
                        "share_nonlinear": med(S, "share_nonlinear"), "share_phase": med(S, "share_phase")})
    dec["gaussian_iid_width"] = G.width.mean()
    dec.to_csv(P("decomposition_table.csv"))

    floor = 1 / (st["n_surr"] + 1) + 1e-9
    n_small = len(small)
    # smallest number of stocks at the p-value floor 1/(n_surr+1) that BH at 5% over n_small tests can reject
    k_floor = next(k for k in range(1, n_small + 1) if 1 / (st["n_surr"] + 1) <= k * 0.05 / n_small)
    print(f"small stocks wider than shuffles: p<0.05 {int(small.sig_shuf.sum())}, at floor {int((small.p_shuf <= floor).sum())}, "
          f"BH over {n_small}: <0.05 {int(small.sig_shuf_bh.sum())}, <0.10 {int(small.sig_shuf_bh10.sum())} "
          f"(smallest adjusted p {small.p_shuf_bh_family.min():.4f}); BH over all 91 (batch columns): <0.05 "
          f"{int(small.sig_shuf_bh_all91.sum())}, <0.10 {int((small.p_shuf_bh < 0.10).sum())}; "
          f"with {st['n_surr']} surrogates BH at 5% over {n_small} tests can reject only if {k_floor}+ stocks sit at the floor")
    print(f"IAAFT vs shuffled ensembles (Mann-Whitney, 5%): nano up {int(small[small.group == 'nano'].sig_linear_pos.sum())}, "
          f"down {int(small[small.group == 'nano'].sig_linear_neg.sum())}; large up {int(large.sig_linear_pos.sum())} "
          f"{sorted(large[large.sig_linear_pos].index)}, down {int(large.sig_linear_neg.sum())} {sorted(large[large.sig_linear_neg].index)}")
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
                    mean_volatility=X.volatility.mean(), mean_width_shuf=X.width_shuf.mean(),
                    median_width_shuf=X.width_shuf.median(), mean_width_core=X.width_core.mean())
    T3 = pd.DataFrame({"illiquid_81": t3(small), "liquid_10": t3(large)})
    T3.to_csv(P("table3_illiquid_vs_liquid.csv"))
    print(T3)

    GA["share_garch"] = GA.garch_width_mean / GA.width
    GA["sig_garch"] = GA.p_garch < 0.05
    GA["sig_garch_bh"] = GA.p_garch_bh < 0.05
    GA["sim_at_least_observed"] = GA.garch_width_mean >= GA.width
    GA["nu_below_4"] = GA.nu < 4  # infinite kurtosis of the fitted innovations
    gt = pd.DataFrame({c: med(GA, c) for c in ("width", "garch_width_mean", "share_garch", "width_stdresid",
                                                "width_core_stdresid", "nu", "persistence", "n5_uncond", "n5_cond")})
    gt["n_sig_garch"] = GA.groupby("group").sig_garch.sum().reindex(ORDER)
    gt["n_sig_garch_bh"] = GA.groupby("group").sig_garch_bh.sum().reindex(ORDER)
    gt["n"] = GA.groupby("group").size().reindex(ORDER)
    gt["n_sim_at_least_observed"] = GA.groupby("group").sim_at_least_observed.sum().reindex(ORDER)
    gt["n_nu_below_4"] = GA.groupby("group").nu_below_4.sum().reindex(ORDER)
    gt["n_persistence_ge_1"] = GA.groupby("group").persistence.apply(lambda v: int((v >= 1).sum())).reindex(ORDER)
    gt.to_csv(P("garch_table.csv"))
    print(gt.T)

    # Rank correlations of width with liquidity (Section 4.1), over the 81 sample companies and all 91
    rc = []
    for label, X in (("81 sample companies", small), ("all 91", S)):
        for y in ("width", "width_core"):
            for x, name in (("zero_share", "zero-return share (full series)"), ("zero_frac", "zero-return share (930 window)"),
                            ("share_price_window", "median share price, 930 window (Table 2)"), ("avg_price", "mean share price, 930 window"),
                            ("median_cap_musd", "median month-end market cap"), ("volatility", "daily volatility"),
                            ("corwin_schultz", "Corwin-Schultz spread")):
                if x not in X:
                    continue
                d = X[[y, x]].dropna()
                r, p = stats.spearmanr(d[y], d[x])
                rc.append(dict(sample=label, y=y, x=name, spearman=r, p=p, n=len(d)))
    RC = pd.DataFrame(rc)
    RC.to_csv(P("rank_correlations.csv"), index=False)
    print(RC[(RC.y == "width")].to_string(index=False))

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
    if "status_2022" in S:
        # Section 4.1: groups by March-2022 status (sample_stocks.csv); the companies not yet listed are left out
        R22 = S.copy()
        sm_ = R22.group != "large"
        R22.loc[sm_, "group"] = R22.loc[sm_, "status_2022"].map(STATUS_2022)
        R22 = R22[R22.group.notna()]
        sizes = R22.group.value_counts().reindex(ORDER).fillna(0).astype(int)
        rob_row("classified by March 2022 status (" + "/".join(str(sizes[g]) for g in ORDER) + ")", R22)
    pd.DataFrame(rob).to_csv(P("robustness_table.csv"), index=False)
    print("Spearman width vs volatility trend: rho %.3f, p %.3f" % tuple(stats.spearmanr(S.width, S.voltrend)[:2]))


if __name__ == "__main__":
    main()
