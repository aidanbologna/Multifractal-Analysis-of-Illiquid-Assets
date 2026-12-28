"""Per-stock jobs for run_batch.py, built on mfdfa2_folder_average_quiet.py."""
import os
import tempfile
import warnings

import numpy as np
import pandas as pd

import mfdfa2_folder_average_quiet as M

Q_VALS = np.linspace(M.Q_MIN, M.Q_MAX, M.N_Q)


def ensemble(results):
    common_alpha, mean_f = M.average_spectra(results)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        agg = {k: np.nanmean([getattr(r, k) for r in results], axis=0)
               for k in ("Hq", "tau", "alpha_q", "f_alpha_q",
                         "r2_hq", "r2_alpha", "r2_f", "r2_tau")}
    agg.update(results=results, alpha=common_alpha, f_alpha=mean_f,
               widths=np.array([r.width for r in results]),
               dhs=np.array([r.dh for r in results]),
               widths_core=np.array([r.width_core for r in results]),
               deg_frac=float(np.mean([r.deg_frac for r in results])))
    return agg


def load_series(path, max_n, drop_filled=False):
    if not drop_filled:
        return M.load_returns(path, max_n=max_n)
    df = pd.read_csv(path)
    df = df[df["Filled"].astype(int) == 0]
    fd, tmp = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        df.to_csv(tmp, index=False)
        return M.load_returns(tmp, max_n=max_n)
    finally:
        os.remove(tmp)


def analyze_one(job):
    path, group, max_n, s_max, n_surr, seed, drop_filled, out_dir = job
    ticker = os.path.splitext(os.path.basename(path))[0]
    try:
        returns, diag = load_series(path, max_n, drop_filled)
        rng = np.random.default_rng(seed)
        N = len(returns)
        scales = M.generate_scales(N, M.S_MIN, s_max)
        sw = (int(scales.min()), int(scales.max()))
        original = M.run_mfdfa(returns, Q_VALS, scales, sw)
        shuf = ensemble([M.run_mfdfa(x, Q_VALS, scales, sw)
                         for x in M.shuffled_ensemble(returns, rng, n=n_surr)])
        phase = ensemble([M.run_mfdfa(x, Q_VALS, scales, sw)
                          for x in M.phase_ensemble(returns, rng, n=n_surr)])
        summ = M.summarize(original, shuf, phase, q_vals=Q_VALS)
        np.savez_compressed(
            os.path.join(out_dir, ticker + ".npz"),
            q=Q_VALS, scales=scales,
            alpha=original.alpha, f_alpha=original.f_alpha, Hq=original.Hq,
            tau=original.tau, alpha_q=original.alpha_q, f_alpha_q=original.f_alpha_q,
            r2_hq=original.r2_hq, r2_alpha=original.r2_alpha,
            r2_f=original.r2_f, r2_tau=original.r2_tau,
            shuf_widths=shuf["widths"], shuf_widths_core=shuf["widths_core"],
            shuf_dhs=shuf["dhs"],
            shuf_alpha_q=np.array([r.alpha_q for r in shuf["results"]]),
            shuf_f_alpha_q=np.array([r.f_alpha_q for r in shuf["results"]]),
            shuf_Hq=np.array([r.Hq for r in shuf["results"]]),
            shuf_mean_alpha=shuf["alpha"], shuf_mean_f=shuf["f_alpha"],
            phase_widths=phase["widths"], phase_widths_core=phase["widths_core"],
            phase_dhs=phase["dhs"],
            phase_alpha_q=np.array([r.alpha_q for r in phase["results"]]),
            phase_f_alpha_q=np.array([r.f_alpha_q for r in phase["results"]]),
            phase_Hq=np.array([r.Hq for r in phase["results"]]),
            phase_mean_alpha=phase["alpha"], phase_mean_f=phase["f_alpha"])
        return {"ticker": ticker, "group": group, **diag, "n": N,
                "s_min": sw[0], "s_max": sw[1], "n_scales": int(len(scales)),
                "n_surr": n_surr, "drop_filled": bool(drop_filled), **summ}
    except Exception as exc:
        return {"ticker": ticker, "group": group, "drop_filled": bool(drop_filled),
                "error": f"{type(exc).__name__}: {exc}"}


def gaussian_one(job):
    seed, N, s_max = job
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(N)
    x -= x.mean()
    scales = M.generate_scales(N, M.S_MIN, s_max)
    sw = (int(scales.min()), int(scales.max()))
    r = M.run_mfdfa(x, Q_VALS, scales, sw)
    return {"seed": seed, "n": N, "width": r.width, "width_core": r.width_core,
            "dh": r.dh, "r2_h_min": r.r2_h, "r2_cj_min": r.r2_cj}


def garch_one(job):
    path, group, max_n, s_max, n_sim, seed, out_dir = job
    ticker = os.path.splitext(os.path.basename(path))[0]
    try:
        from arch import arch_model
        returns, diag = M.load_returns(path, max_n=max_n)
        N = len(returns)
        scales = M.generate_scales(N, M.S_MIN, s_max)
        sw = (int(scales.min()), int(scales.max()))
        orig = M.run_mfdfa(returns, Q_VALS, scales, sw)

        res = arch_model(100.0 * returns, mean="Constant", vol="GARCH",
                         p=1, q=1, dist="t").fit(disp="off", show_warning=False)
        p = res.params
        omega, a1, b1, nu = (float(p["omega"]), float(p["alpha[1]"]),
                             float(p["beta[1]"]), float(p["nu"]))
        cond_sigma = np.asarray(res.conditional_volatility, dtype=float)
        resid = np.asarray(res.resid, dtype=float)
        std_resid = resid / cond_sigma
        w_std = M.run_mfdfa(std_resid - std_resid.mean(), Q_VALS, scales, sw)

        rng = np.random.default_rng(seed)
        burn = 500
        scale_t = np.sqrt((nu - 2.0) / nu)
        h0 = omega / max(1.0 - a1 - b1, 1e-3)
        widths = np.empty(n_sim)
        widths_core = np.empty(n_sim)
        for i in range(n_sim):
            e = rng.standard_t(nu, size=N + burn) * scale_t
            h = np.empty(N + burn)
            eps = np.empty(N + burn)
            h[0] = h0
            eps[0] = np.sqrt(h0) * e[0]
            for t in range(1, N + burn):
                h[t] = omega + a1 * eps[t - 1] ** 2 + b1 * h[t - 1]
                eps[t] = np.sqrt(h[t]) * e[t]
            x = eps[burn:]
            x -= x.mean()
            r = M.run_mfdfa(x, Q_VALS, scales, sw)
            widths[i] = r.width
            widths_core[i] = r.width_core

        np.savez_compressed(os.path.join(out_dir, ticker + "_garch.npz"),
                            widths=widths, widths_core=widths_core,
                            cond_sigma=cond_sigma, std_resid=std_resid)
        return {"ticker": ticker, "group": group, "n": N,
                "width": orig.width, "width_core": orig.width_core,
                "garch_width_mean": float(widths.mean()),
                "garch_width_lo": float(np.percentile(widths, 2.5)),
                "garch_width_hi": float(np.percentile(widths, 97.5)),
                "garch_width_core_mean": float(widths_core.mean()),
                "p_garch": M.rank_pvalue(orig.width, widths),
                "p_core_garch": M.rank_pvalue(orig.width_core, widths_core),
                "width_stdresid": w_std.width, "width_core_stdresid": w_std.width_core,
                "omega": omega, "alpha1": a1, "beta1": b1, "nu": nu,
                "persistence": a1 + b1, "loglik": float(res.loglikelihood),
                "converged": int(res.convergence_flag) == 0,
                "n5_uncond": int(np.sum(np.abs(returns) > 5.0 * np.std(returns))),
                "n5_cond": int(np.sum(np.abs(resid) > 5.0 * cond_sigma)),
                "sigma_daily": float(np.std(returns))}
    except Exception as exc:
        return {"ticker": ticker, "group": group,
                "error": f"{type(exc).__name__}: {exc}"}
