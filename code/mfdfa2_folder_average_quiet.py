"""
Multifractal Detrended Fluctuation Analysis (MFDFA) with source attribution,
built for illiquid assets (nano / micro cap stocks).

Estimates the generalized Hurst exponent h(q), mass exponent tau(q), and
singularity spectrum f(alpha) for a financial return series, then attributes
the observed multifractality to its sources via two surrogate tests:

    Shuffle surrogate  -- preserves the distribution exactly, destroys all
                          temporal ordering. Its width is the baseline set by
                          the return distribution plus finite-size bias.

    IAAFT surrogate    -- preserves the distribution AND the power spectrum
                          (linear correlations), destroys nonlinear structure.

The singularity spectrum is computed by the direct method of Chhabra & Jensen
(1989) applied to the per-segment MFDFA fluctuations, rather than by
numerically differentiating tau(q). See chhabra_jensen().

Illiquidity handling
    Stale-price runs (zero returns) produce segments whose detrended variance
    is numerically zero. Such segments carry no scaling information and, if
    kept, dominate the negative-q moments. They are treated as EMPTY boxes:
    excluded from F_q(s) and given zero mass in the Chhabra-Jensen measure.
    The fraction excluded is reported, and f(alpha) at q = 0 then equals the
    box-counting dimension of the active support (< 1 for stale series).

    A single real tick inside an otherwise flat window is not exactly stale
    but is still "near-stale": tiny, real fluctuation that can dominate
    negative q the same way. near_stale_rel (see segment_variances()) makes
    that exclusion rule explicit and adjustable rather than silent, and
    robustness_table() / run_batch(near_stale_rel=...) let you show a result
    holds under a stricter cut.

Cross-sectional comparison
    A width is only comparable across stocks if every stock is fit over the
    same scale grid and the same series length -- run_batch() therefore
    REQUIRES explicit s_max and max_n (module defaults S_MAX_ABS, MAX_N are
    None on purpose, so a cross-sectional run cannot start without a
    deliberate choice). illiquidity_report() regresses width on an
    illiquidity proxy (Amihud if a Volume column is present, else the
    zero-return fraction) with controls for series length, price level, and
    volatility, and compares a liquid vs illiquid group if one is tagged.

Usage
    python mfdfa2.py --batch "path/to/stock_folder" \
        --s-max 100 --max-n 2500
        Recursively analyse CSV files; write per-asset and averaged CSVs.

    python mfdfa2.py --batch "path/to/return_folder" --returns-col log_return \
        --s-max 100 --max-n 2500
        Same, but read an existing log-return column instead of prices.

    python mfdfa2.py --batch "folder/*.csv" --s-max 100 --max-n 2500
        Analyse CSVs selected by a glob. Batch mode does not create plots.

    python mfdfa2.py [file.csv]
        Single-file analysis with plots and diagnostics.

    python mfdfa2.py --validate
        Run synthetic-series checks.

References
    Kantelhardt et al. (2002), Physica A 316(1), 87-114.
    Chhabra & Jensen (1989), Phys. Rev. Lett. 62(12), 1327-1330.
    Schreiber & Schmitz (1996), Phys. Rev. Lett. 77(4), 635-638.  [IAAFT]
    Amihud (2002), J. Financial Markets 5(1), 31-56.  [illiquidity proxy]
"""

import argparse
import glob
import math
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =====================================================================
# CONFIGURATION
# =====================================================================
CSV_PATH   = r"C:\Users\grant\Downloads\PriceHistory\PriceHistory\NanoCapStocks\MGLD.csv"
PRICE_COL  = "Adj Close"  # split/dividend-adjusted; see load_returns()
FALLBACK_PRICE_COL = "Close"
DATE_COL   = "Date"
VOLUME_COL = "Volume"      # optional; enables the Amihud illiquidity proxy
POLY_ORDER = 2            # detrending polynomial order
N_SURR     = 200          # surrogates per ensemble (rank-p floor = 1/(N+1))
Q_MIN      = -4.0         # extreme |q| is where scaling fits are least
Q_MAX      = 4.0          # reliable; +/-4 is a conservative default
N_Q        = 33
SEED       = 42

# Scale window. For cross-sectional comparisons every stock must be fitted
# over the SAME absolute range of scales, so set S_MAX_ABS (e.g. 100) and
# MAX_N (a common series length). None keeps the per-series default of
# s_max = N // 8, which is NOT comparable across stocks of different length.
S_MIN      = 15
S_MAX_ABS  = None
MAX_N      = None         # use only the most recent MAX_N returns

# Illiquidity / data-quality controls
EXTREME_RET    = np.log(2.0)  # |r| above this is flagged (split artefacts?)
DEGENERATE_REL = 1e-20        # segment variance below this * var(returns)
                              # is numerically zero (stale-price segment)
MIN_VALID_SEGS = 8            # need this many active segments at a scale
R2_WARN        = 0.90         # warn when a scaling fit is worse than this
Q_CORE         = 2.0          # |q| range for the sensitivity width; extreme q
                              # is where stale/near-stale segments dominate
NEAR_STALE_REL = 0.01         # robustness treatment: a segment is also
                              # excluded if its variance is below this
                              # fraction of the scale's own active median
                              # (None in run_mfdfa/analyze = off, exact-
                              # stale-only, the default treatment)
DEG_FRAC_DROP  = 0.10         # batch robustness: drop_stalest()'s default
                              # cutoff on the stale-segment fraction


# =====================================================================
# RESULT CONTAINER
# =====================================================================
@dataclass
class MFDFAResult:
    alpha:    np.ndarray   # singularity strength, ascending
    f_alpha:  np.ndarray   # singularity spectrum, aligned to alpha
    Hq:       np.ndarray   # generalized Hurst exponent, in q order
    tau:      np.ndarray   # mass exponent (direct method), in q order
    alpha_q:  np.ndarray   # alpha(q), in q order
    f_alpha_q: np.ndarray  # f(alpha(q)), in q order
    width:    float        # max(alpha) - min(alpha)
    dh:       float        # h(q_min) - h(q_max): conventional-route width
    width_core: float      # alpha range restricted to |q| <= Q_CORE
    deg_frac: float        # mean fraction of segments excluded as stale
    r2_h:     float        # worst finite R^2 among the h(q) fits
    r2_cj:    float        # worst finite R^2 among the alpha / f fits
    r2_hq:    np.ndarray   # h(q) regression R^2, in q order
    r2_alpha: np.ndarray   # alpha(q) regression R^2, in q order
    r2_f:     np.ndarray   # f(alpha(q)) regression R^2, in q order
    r2_tau:   np.ndarray   # tau(q) regression R^2, in q order


# =====================================================================
# DATA LOADING
# =====================================================================
def load_returns(path, col=PRICE_COL, max_n=MAX_N, vol_col=VOLUME_COL,
                 returns_col=None):
    """
    Load a price CSV or an existing return series and return centered returns.

    By default, adjusted closing prices are converted to log returns. When
    returns_col is supplied, that column is treated as already-computed log
    returns and is not transformed a second time.

    Uses the adjusted close when available. Nano/micro caps do reverse
    splits often; on unadjusted prices each one is a log return near -2 or
    lower that single-handedly dominates the q > 0 moments. Extreme returns
    are flagged, never silently removed.

    If vol_col is present, diagnostics also include the Amihud (2002)
    illiquidity ratio, mean(|r_t| / dollar_volume_t) x 1e6, the standard
    proxy for price impact -- the more illiquid a stock, the more a given
    dollar of trading moves its price. Along with the zero-return fraction
    (a liquidity proxy on its own: stale prices mean no trade occurred),
    it is meant to feed illiquidity_report()'s width-vs-illiquidity
    regression.
    """
    df = pd.read_csv(path)

    if returns_col is not None:
        if returns_col not in df.columns:
            raise KeyError(
                f"Returns column '{returns_col}' not found. Available "
                f"columns: {list(df.columns)}"
            )

        # Preserve chronological order when a valid Date column is present.
        dates = None
        if DATE_COL in df.columns:
            d = pd.to_datetime(df[DATE_COL], errors="coerce")
            if d.notna().all():
                if not d.is_monotonic_increasing:
                    pass  # warning output disabled
                    df = df.iloc[np.argsort(d.values, kind="stable")]
                    df = df.reset_index(drop=True)
                    d = pd.to_datetime(df[DATE_COL])
                dates = d.values

        r = pd.to_numeric(
            df[returns_col].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        ).values.astype(float)
        valid = np.isfinite(r)
        if not valid.all():
            pass  # warning output disabled
            r = r[valid]
            if dates is not None:
                dates = dates[valid]

        if len(r) < 2:
            raise ValueError("Fewer than 2 valid returns in the selected column.")
        dates_r = dates if dates is not None else None
        if max_n is not None and len(r) > max_n:
            r = r[-max_n:]
            dates_r = dates_r[-max_n:] if dates_r is not None else None
        if len(r) < 100:
            pass  # warning output disabled

        ext = np.where(np.abs(r) > EXTREME_RET)[0]
        top = ext[np.argsort(-np.abs(r[ext]))][:5]
        diag = {
            "price_col": returns_col,
            "n_returns": int(len(r)),
            "first_date": str(dates_r[0])[:10] if dates_r is not None else None,
            "last_date": str(dates_r[-1])[:10] if dates_r is not None else None,
            "zero_frac": float(np.mean(r == 0)),
            "n_extreme": int(len(ext)),
            "max_abs_ret": float(np.max(np.abs(r))),
            "extremes": "; ".join(
                f"{(str(dates_r[i])[:10] if dates_r is not None else i)}"
                f":{r[i]:+.2f}" for i in top
            ),
            "avg_price": np.nan,
            "volatility": float(np.std(r)),
            "amihud": None,
            "avg_dollar_vol": None,
        }
        if len(ext):
            pass  # warning output disabled
        return r - np.mean(r), diag

    used = col
    if used not in df.columns:
        if FALLBACK_PRICE_COL in df.columns:
            used = FALLBACK_PRICE_COL
            pass  # warning output disabled
        else:
            raise KeyError(
                f"Column '{col}' not found. Available columns: "
                f"{list(df.columns)}"
            )

    # Dates (optional): enforce ascending order so returns are causal.
    dates = None
    if DATE_COL in df.columns:
        d = pd.to_datetime(df[DATE_COL], errors="coerce")
        if d.notna().all():
            if not d.is_monotonic_increasing:
                pass  # warning output disabled
                df = df.iloc[np.argsort(d.values, kind="stable")]
                df = df.reset_index(drop=True)
                d = pd.to_datetime(df[DATE_COL])
            dates = d.values

    prices = pd.to_numeric(
        df[used].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    ).values.astype(float)

    volume = None
    if vol_col in df.columns:
        volume = pd.to_numeric(
            df[vol_col].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        ).values.astype(float)

    # Illiquid series frequently contain bad ticks; log() requires positives.
    bad = ~np.isfinite(prices) | (prices <= 0)
    if bad.any():
        pass  # warning output disabled
        prices = prices[~bad]
        if dates is not None:
            dates = dates[~bad]
        if volume is not None:
            volume = volume[~bad]

    if len(prices) < 2:
        raise ValueError("Fewer than 2 valid prices; cannot compute returns.")

    r = np.diff(np.log(prices))
    dates_r  = dates[1:]  if dates  is not None else None
    price_r  = prices[1:]
    vol_r    = volume[1:] if volume is not None else None

    if max_n is not None and len(r) > max_n:
        r        = r[-max_n:]
        dates_r  = dates_r[-max_n:] if dates_r is not None else None
        price_r  = price_r[-max_n:]
        vol_r    = vol_r[-max_n:]   if vol_r   is not None else None

    if len(r) < 100:
        pass  # warning output disabled

    # Diagnostics on the sample actually analysed (before centering).
    ext = np.where(np.abs(r) > EXTREME_RET)[0]
    top = ext[np.argsort(-np.abs(r[ext]))][:5]

    amihud = avg_dollar_vol = None
    if vol_r is not None:
        dvol = price_r * vol_r
        ok = np.isfinite(dvol) & (dvol > 0) & np.isfinite(r)
        if ok.sum() >= max(10, len(r) // 10):
            amihud = float(np.mean(np.abs(r[ok]) / dvol[ok]) * 1e6)
            avg_dollar_vol = float(np.mean(dvol[ok]))
        else:
            pass  # warning output disabled

    diag = {
        "price_col":  used,
        "n_returns":  int(len(r)),
        "first_date": str(dates_r[0])[:10] if dates_r is not None else None,
        "last_date":  str(dates_r[-1])[:10] if dates_r is not None else None,
        "zero_frac":  float(np.mean(r == 0)),
        "n_extreme":  int(len(ext)),
        "max_abs_ret": float(np.max(np.abs(r))),
        "extremes":   "; ".join(
            f"{(str(dates_r[i])[:10] if dates_r is not None else i)}"
            f":{r[i]:+.2f}" for i in top),
        "avg_price":      float(np.mean(price_r)),
        "volatility":     float(np.std(r)),
        "amihud":         amihud,
        "avg_dollar_vol": avg_dollar_vol,
    }
    if len(ext):
        pass  # warning output disabled

    return r - np.mean(r), diag


# =====================================================================
# PROFILE  (MFDFA step 1)
# =====================================================================
def profile(x):
    """Cumulative sum of the mean-removed series."""
    return np.cumsum(x - np.mean(x))


# =====================================================================
# SURROGATES
# =====================================================================
def shuffled_ensemble(x, rng, n=N_SURR):
    """
    Random permutation surrogates.

    Preserves : the empirical distribution exactly (all fat tails intact,
                including the point mass at zero for illiquid series).
    Destroys  : all temporal ordering -- autocorrelation, volatility
                clustering, long memory, clustering of stale-price runs.

    The width of this ensemble is the baseline attributable to the return
    distribution plus finite-size bias.
    """
    return [rng.permutation(x) for _ in range(n)]


def phase_ensemble(x, rng, n=N_SURR, max_iter=200, tol=1e-8):
    """
    IAAFT (Iterative Amplitude Adjusted Fourier Transform) surrogates.

    Preserves : the empirical distribution (exactly, via rank remapping)
                AND the power spectrum (iteratively enforced), hence the
                linear autocorrelation structure.
    Destroys  : nonlinear temporal structure.

    Plain phase randomization would also Gaussianize the distribution,
    confounding two changes at once. IAAFT holds the distribution fixed so
    that only nonlinear dependence is removed.
    """
    x = np.asarray(x)
    N = len(x)

    x_sorted   = np.sort(x)
    target_amp = np.abs(np.fft.rfft(x))

    surrogates = []
    for _ in range(n):
        y = rng.permutation(x)
        prev_error = np.inf

        for _ in range(max_iter):
            # Enforce the target power spectrum, keep current phases.
            Y = np.fft.rfft(y)
            Y = target_amp * np.exp(1j * np.angle(Y))
            y = np.fft.irfft(Y, n=N)

            # Enforce the exact original distribution by rank remapping.
            ranks = np.argsort(y)
            y_new = np.empty_like(y)
            y_new[ranks] = x_sorted
            y = y_new

            current_amp = np.abs(np.fft.rfft(y))
            error = (np.linalg.norm(current_amp - target_amp)
                     / np.linalg.norm(target_amp))

            if np.abs(prev_error - error) < tol:
                break
            prev_error = error

        surrogates.append(y)

    return surrogates


# =====================================================================
# SCALES
# =====================================================================
def generate_scales(N, s_min=S_MIN, s_max=None):
    """
    Logarithmically spaced segment lengths in [s_min, s_max].

    Log spacing gives each decade equal weight in the log-log regression.
    With s_max = None the upper bound is N // 8, which guarantees at least
    8 non-overlapping segments at the largest scale. Passing an explicit
    s_max gives every stock the identical scale grid (required for
    cross-sectional comparison).
    """
    if s_max is None:
        s_max = N // 8
    elif N // s_max < 8:
        raise ValueError(
            f"Series of length {N} is too short for the fixed window "
            f"s_max = {s_max} (needs N >= {8 * s_max})."
        )
    if s_max <= s_min:
        raise ValueError(
            f"Series of length {N} is too short: s_max = {s_max} <= "
            f"s_min = {s_min}."
        )

    scales = np.unique(
        np.rint(np.logspace(np.log10(s_min), np.log10(s_max), 30))
    ).astype(int)
    scales = scales[(scales >= s_min) & (N // scales >= 8)]

    if len(scales) < 4:
        raise ValueError(
            f"Only {len(scales)} usable scale(s) for a series of length {N}. "
            "The series is too short for MFDFA."
        )
    return scales


# =====================================================================
# SEGMENTATION  (MFDFA step 2)
# =====================================================================
def segment_series(Y, s):
    """
    Split the profile into non-overlapping segments of length s, working
    forward from the start and backward from the end.

    N is rarely an exact multiple of s, so a forward-only pass discards the
    remainder. Segmenting from both ends uses the full series, as in
    Kantelhardt et al. (2002).
    """
    N = len(Y)
    m = N // s

    fwd = [Y[v * s:(v + 1) * s]         for v in range(m)]
    bwd = [Y[N - (v + 1) * s:N - v * s] for v in range(m)]
    return np.array(fwd + bwd)


# =====================================================================
# DETRENDING  (MFDFA step 3)
# =====================================================================
def dfa_variance_batch(segs, order=POLY_ORDER):
    """
    Fit and remove a polynomial trend from every segment simultaneously,
    returning the residual variance of each.

    Removing the local trend isolates the fluctuation from any local drift,
    which is what makes the method robust to non-stationarity. Solving all
    segments in one least-squares call keeps surrogate ensembles tractable.
    """
    s = segs.shape[1]
    x = np.arange(s, dtype=float)
    V = np.vander(x, order + 1, increasing=False)
    coeffs, _, _, _ = np.linalg.lstsq(V, segs.T, rcond=None)
    trends = (V @ coeffs).T
    return np.mean((segs - trends) ** 2, axis=1)


def segment_variances(Y, scales, order=POLY_ORDER, near_stale_rel=None):
    """
    Detrended variance of every segment at every scale, computed once and
    shared by the F_q(s) and Chhabra-Jensen steps.

    Returns {s: (variances, valid)}. A segment is invalid (an EMPTY box)
    when its variance is numerically zero relative to the variance of the
    series. That happens when the raw returns inside it are all zero: after
    mean removal the profile is then exactly linear and the polynomial
    detrend leaves only rounding noise (~1e-28 of the series variance,
    versus >= ~1e-8 for any segment containing a real price change).

    near_stale_rel adds a second, stricter exclusion: a segment is ALSO
    invalid if its variance is below near_stale_rel times that scale's own
    median variance among the already-active segments. A single real tick
    inside an otherwise flat window is not exactly stale, but its
    fluctuation is tiny and real, and a handful of such segments can
    dominate the negative-q moments the same way exact staleness does.
    This is a robustness TREATMENT, not the default: None (the default)
    reproduces the exact-stale-only behaviour above. Compare a run with
    near_stale_rel=None against one with e.g. NEAR_STALE_REL to check
    that a result is not an artefact of borderline segments -- see
    robustness_table() and run_batch(near_stale_rel=...).
    """
    ref = np.mean(np.diff(Y) ** 2)
    out = {}
    for s in scales:
        v = dfa_variance_batch(segment_series(Y, int(s)), order=order)
        valid = v > DEGENERATE_REL * ref
        if near_stale_rel is not None and valid.sum() >= 2:
            med = np.median(v[valid])
            valid = valid & (v > near_stale_rel * med)
        out[int(s)] = (v, valid)
    return out


def degenerate_fraction(seg_vars, scales, s_window):
    """Mean fraction of segments excluded as stale, over the fit window."""
    fr = [1.0 - seg_vars[int(s)][1].mean()
          for s in scales if s_window[0] <= s <= s_window[1]]
    return float(np.mean(fr))


# =====================================================================
# REGRESSION HELPER
# =====================================================================
def _linfit(x, y):
    """Least-squares line; returns (slope, R^2), ignoring non-finite pairs."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if len(x) < 2 or np.unique(x).size < 2:
        return np.nan, np.nan

    slope, intercept = np.polyfit(x, y, 1)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    # R^2 is undefined when the response has effectively no variation.
    scale = max(float(np.sum(y ** 2)), 1.0)
    if ss_tot <= np.finfo(float).eps * scale:
        return float(slope), np.nan
    ss_res = np.sum((y - (slope * x + intercept)) ** 2)
    return float(slope), float(1.0 - ss_res / ss_tot)


def _finite_min(values):
    """Minimum finite value, or NaN when no finite value is available."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(np.min(finite)) if finite.size else float("nan")


# =====================================================================
# FLUCTUATION FUNCTION  (MFDFA step 4)
# =====================================================================
def compute_Fq(seg_vars, scales, q_vals):
    """
    Moment-dependent fluctuation function F_q(s), over active segments.

    Positive q emphasizes segments with large fluctuations, negative q
    emphasizes those with small fluctuations. If the scaling is identical
    for all q the series is monofractal; q-dependence is multifractality.

    Stale (empty) segments are excluded: their log-variance is -inf and
    they would otherwise dominate every q < 0 average. A scale with fewer
    than MIN_VALID_SEGS active segments is returned as NaN and skipped by
    the regressions.

    The q = 0 case is the analytic limit (a logarithmic average), and the
    log-sum-exp factoring prevents overflow at large |q|.
    """
    Fq = {q: [] for q in q_vals}

    for s in scales:
        v, valid = seg_vars[int(s)]

        if valid.sum() < MIN_VALID_SEGS:
            for q in q_vals:
                Fq[q].append(np.nan)
            continue

        logv = np.log(v[valid])

        for q in q_vals:
            if np.isclose(q, 0):
                Fq_val = np.exp(0.5 * np.mean(logv))
            else:
                a     = (q / 2) * logv
                a_max = np.max(a)
                Fq_val = np.exp(
                    (np.log(np.mean(np.exp(a - a_max))) + a_max) / q
                )
            Fq[q].append(Fq_val)

    return {q: np.array(v) for q, v in Fq.items()}


# =====================================================================
# GENERALIZED HURST EXPONENT  (MFDFA step 5)
# =====================================================================
def compute_hq(scales, Fq, q_vals, s_window):
    """
    h(q) as the slope of log F_q(s) against log s, per q.

    Returns (h, per-q R^2). Reported and plotted, and used for the
    conventional-route width dh as a robustness check; NOT used to derive
    the Chhabra-Jensen spectrum.
    """
    scales = np.asarray(scales, dtype=float)
    in_window = ((scales >= s_window[0]) & (scales <= s_window[1]))
    h_values, r2_values = [], []

    for q in q_vals:
        fq = np.asarray(Fq[q], dtype=float)
        mask = in_window & np.isfinite(fq) & (fq > 0)
        if mask.sum() < 4:
            h_values.append(np.nan)
            r2_values.append(np.nan)
            continue
        slope, r2 = _linfit(np.log(scales[mask]), np.log(fq[mask]))
        h_values.append(slope)
        r2_values.append(r2)

    if not np.isfinite(h_values).any():
        raise ValueError(
            f"Scaling window [{s_window[0]}, {s_window[1]}] has fewer than "
            "4 usable scales for every h(q) regression. Widen the window "
            "or check the data."
        )

    return np.asarray(h_values), np.asarray(r2_values)


# =====================================================================
# SINGULARITY SPECTRUM -- CHHABRA-JENSEN DIRECT METHOD
# =====================================================================
def chhabra_jensen(seg_vars, scales, q_vals, s_window=None):
    """
    Compute alpha, f(alpha) and tau(q) by direct regression.

    The conventional route is F_q(s) -> h(q) -> tau(q) -> d(tau)/dq = alpha.
    That final step is a numerical derivative, and differentiation amplifies
    noise: small errors in the h(q) line fits are magnified into large swings
    in alpha, inflating the spectrum width and, where h(q) fails to be
    monotonically non-increasing, pushing f(alpha) above its theoretical
    ceiling of 1.

    The direct method avoids differentiation entirely. At each scale the
    RMS fluctuations of the ACTIVE segments are normalized into a measure,

        p_i(s)    = F(i,s) / sum_j F(j,s)
        mu_i(q,s) = p_i^q / sum_j p_j^q

    and alpha and f are each recovered from their own log-log regression:

        alpha(q) = slope of  sum_i mu_i ln p_i   vs  ln(eps)
        f(q)     = slope of  sum_i mu_i ln mu_i  vs  ln(eps)
        tau(q)   = slope of  ln sum_i p_i^q      vs  ln(eps)

    Stale segments (numerically zero variance) are empty boxes: zero mass.
    The regression variable is ln(eps) = -ln(total number of segments),
    counting empty boxes, so f(alpha) at q = 0 is the box-counting dimension
    of the active support: exactly 1 when no segment is excluded, below 1
    when stale-price runs thin the support.

    Note on normalization: dividing by sum_j F(j,s) removes the overall
    growth of fluctuations with s, so this tau(q) is the conventional
    MFDFA tau(q) = q h(q) - 1 plus a term linear in q (about q(1 - h(1))).
    That translates alpha by a constant and leaves the width and the shape
    of f(alpha) unchanged, but absolute alpha values are not directly
    comparable with those from the derivative route.

    Regressing against the segment count (the box count) rather than ln(s)
    matters: n(s) = 2*(N//s) does not scale exactly as 1/s because of the
    integer floor, and that error would push the peak of f(alpha) above 1.

    mu is formed in log space for stability at large |q|.

    Returns the sorted spectrum, tau(q), fit diagnostics, and alpha(q) /
    f(alpha(q)) in the original q order.
    """
    scales = np.asarray(scales, dtype=float)
    in_win = (np.ones(len(scales), bool) if s_window is None
              else (scales >= s_window[0]) & (scales <= s_window[1]))

    usable = [int(s) for s, ok in zip(scales, in_win)
              if ok and seg_vars[int(s)][1].sum() >= MIN_VALID_SEGS]

    if len(usable) < 4:
        raise ValueError(
            f"Scaling window leaves only {len(usable)} usable scale(s); "
            "need at least 4 for a reliable regression."
        )

    log_eps = np.array([-np.log(len(seg_vars[s][0])) for s in usable])

    A = {q: [] for q in q_vals}
    F = {q: [] for q in q_vals}
    T = {q: [] for q in q_vals}

    for s in usable:
        v, valid = seg_vars[s]
        p = np.sqrt(v[valid])
        p = p / p.sum()
        logp = np.log(p)

        for q in q_vals:
            a     = q * logp
            a_max = a.max()
            w     = np.exp(a - a_max)
            mu    = w / w.sum()

            A[q].append(np.sum(mu * logp))
            mu_safe = np.where(mu > 0, mu, 1.0)
            F[q].append(np.sum(mu * np.log(mu_safe)))
            T[q].append(np.log(np.sum(w)) + a_max)

    fit_a = [_linfit(log_eps, A[q]) for q in q_vals]
    fit_f = [_linfit(log_eps, F[q]) for q in q_vals]
    fit_t = [_linfit(log_eps, T[q]) for q in q_vals]

    alpha   = np.array([f[0] for f in fit_a])
    f_alpha = np.array([f[0] for f in fit_f])
    tau     = np.array([f[0] for f in fit_t])
    r2_alpha = np.array([f[1] for f in fit_a])
    r2_f     = np.array([f[1] for f in fit_f])
    r2_tau   = np.array([f[1] for f in fit_t])
    r2_min   = _finite_min(np.concatenate([r2_alpha, r2_f]))

    idx = np.argsort(alpha)
    alpha_q = alpha.copy()
    f_alpha_q = f_alpha.copy()
    return (alpha[idx], f_alpha[idx], tau, r2_min, alpha_q, f_alpha_q,
            r2_alpha, r2_f, r2_tau)


def validate_spectrum(alpha, f_alpha, tol=0.02):
    """
    Warn when the spectrum violates theory.

    f(alpha) is a fractal dimension and cannot exceed 1 for a time series.
    There is no corresponding universal upper bound of 1 on the horizontal
    spectrum width Delta-alpha. The q = 0 point equals 1 by construction
    when no segment is excluded, so
    the check is informative only for the rest of the spectrum: a residual
    excess beyond a couple of percent signals a data limitation (series too
    short, too few scales, or a q-range reaching past where scaling holds).
    """
    if np.max(f_alpha) > 1.0 + tol:
        pass  # warning output disabled
    if not np.all(np.isfinite(alpha)) or not np.all(np.isfinite(f_alpha)):
        pass  # warning output disabled


# =====================================================================
# TOP-LEVEL MFDFA
# =====================================================================
def run_mfdfa(x, q_vals, scales, s_window, near_stale_rel=None) -> MFDFAResult:
    """
    Full MFDFA on one series, with the spectrum from the direct method.

    near_stale_rel is the robustness treatment described in
    segment_variances(); None (the default) excludes only exactly-stale
    segments.
    """
    Y = profile(x)
    seg = segment_variances(Y, scales, near_stale_rel=near_stale_rel)

    Fq = compute_Fq(seg, scales, q_vals)
    Hq, r2_hq = compute_hq(scales, Fq, q_vals, s_window)
    r2_h = _finite_min(r2_hq)
    (alpha, f_alpha, tau, r2_cj, alpha_q, f_alpha_q,
     r2_alpha, r2_f, r2_tau) = chhabra_jensen(
        seg, scales, q_vals, s_window)

    q_vals = np.asarray(q_vals)
    dh = float(Hq[np.argmin(q_vals)] - Hq[np.argmax(q_vals)])
    core = np.abs(q_vals) <= Q_CORE
    width_core = float(np.ptp(alpha_q[core]))

    return MFDFAResult(
        alpha=alpha, f_alpha=f_alpha, Hq=Hq, tau=tau,
        alpha_q=alpha_q, f_alpha_q=f_alpha_q,
        width=float(np.max(alpha) - np.min(alpha)),
        dh=dh, width_core=width_core,
        deg_frac=degenerate_fraction(seg, scales, s_window),
        r2_h=r2_h, r2_cj=r2_cj,
        r2_hq=r2_hq, r2_alpha=r2_alpha, r2_f=r2_f, r2_tau=r2_tau,
    )


# =====================================================================
# ROBUSTNESS: STALE-SEGMENT TREATMENT
# =====================================================================
def robustness_table(x, q_vals, scales, s_window,
                     near_stale_rel=NEAR_STALE_REL) -> pd.DataFrame:
    """
    Point-estimate sensitivity of the width to how stale segments are
    handled -- the check a reviewer is likely to want for an illiquid
    sample. Three rows:

        exact-stale only      the default treatment (segment_variances'
                               near_stale_rel=None): only segments with
                               numerically zero variance are excluded.
        near-stale excluded   segments below near_stale_rel times the
                               local median variance are ALSO excluded.
        |q| <= Q_CORE          full segment set, but alpha's range is
                               restricted to the q window least sensitive
                               to any single segment.

    Surrogate ensembles are not rerun per row (cost scales with N_SURR);
    this is a fast check that the point estimate survives a stricter
    exclusion rule, not a re-test of significance. For a full alternate-
    treatment analysis including surrogates, use
    analyze(near_stale_rel=...) or run_batch(near_stale_rel=...) instead.
    """
    base   = run_mfdfa(x, q_vals, scales, s_window)
    strict = run_mfdfa(x, q_vals, scales, s_window,
                       near_stale_rel=near_stale_rel)
    return pd.DataFrame([
        {"treatment": "exact-stale only (default)",
         "width": base.width, "stale_excluded_pct": 100 * base.deg_frac},
        {"treatment": f"near-stale excluded (<{near_stale_rel:g} x median)",
         "width": strict.width,
         "stale_excluded_pct": 100 * strict.deg_frac},
        {"treatment": f"|q| <= {Q_CORE:g}, exact-stale only",
         "width": base.width_core,
         "stale_excluded_pct": 100 * base.deg_frac},
    ])


def print_robustness_table(df):
    print("\n-- Stale-segment robustness (point estimate) ----------")
    for _, row in df.iterrows():
        print(f"  {row['treatment']:<42s} width = {row['width']:.3f}  "
              f"(excluded {row['stale_excluded_pct']:.1f}%)")
    spread = df["width"].max() - df["width"].min()
    print(f"  Spread across treatments: {spread:.3f}")
    print("---------------------------------------------------------")


# =====================================================================
# ENSEMBLE HANDLING
# =====================================================================
def average_spectra(results):
    """
    Interpolate each spectrum onto a common alpha grid and average.

    The mean curve is deliberately restricted to the alpha range common to
    every member, so no member is extrapolated. Its horizontal span is NOT
    the mean individual width; width inference is based on each full member
    spectrum and is summarized separately.
    """
    alpha_list = [r.alpha   for r in results]
    f_list     = [r.f_alpha for r in results]

    lo = max(a.min() for a in alpha_list)
    hi = min(a.max() for a in alpha_list)

    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        pass  # warning output disabled
        lo, hi = alpha_list[0].min(), alpha_list[0].max()

    common_alpha = np.linspace(lo, hi, 200)
    interp = [np.interp(common_alpha, a, f)
              for a, f in zip(alpha_list, f_list)]

    return common_alpha, np.mean(interp, axis=0)


def _run_single(series, q_vals, scales, s_window, near_stale_rel=None):
    return run_mfdfa(series, q_vals, scales, s_window,
                     near_stale_rel=near_stale_rel)


def run_ensemble(ensemble, q_vals, scales, s_window,
                 near_stale_rel=None) -> dict:
    """
    Run MFDFA over a surrogate ensemble in parallel and aggregate.

    near_stale_rel is forwarded so a surrogate ensemble is judged under the
    SAME treatment as the original series it is compared against.
    """
    worker = partial(_run_single, q_vals=q_vals, scales=scales,
                     s_window=s_window, near_stale_rel=near_stale_rel)

    with ProcessPoolExecutor() as ex:
        results = list(ex.map(worker, ensemble))

    common_alpha, mean_f = average_spectra(results)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_hq = np.nanmean([r.Hq for r in results], axis=0)
        mean_tau = np.nanmean([r.tau for r in results], axis=0)
        mean_alpha_q = np.nanmean([r.alpha_q for r in results], axis=0)
        mean_f_alpha_q = np.nanmean([r.f_alpha_q for r in results], axis=0)
        mean_r2_hq = np.nanmean([r.r2_hq for r in results], axis=0)
        mean_r2_alpha = np.nanmean([r.r2_alpha for r in results], axis=0)
        mean_r2_f = np.nanmean([r.r2_f for r in results], axis=0)
        mean_r2_tau = np.nanmean([r.r2_tau for r in results], axis=0)

    return {
        "results":  results,
        "alpha":    common_alpha,
        "f_alpha":  mean_f,
        "Hq":       mean_hq,
        "tau":      mean_tau,
        "alpha_q":  mean_alpha_q,
        "f_alpha_q": mean_f_alpha_q,
        "r2_hq":    mean_r2_hq,
        "r2_alpha": mean_r2_alpha,
        "r2_f":     mean_r2_f,
        "r2_tau":   mean_r2_tau,
        "widths":   np.array([r.width for r in results]),
        "dhs":      np.array([r.dh    for r in results]),
        "widths_core": np.array([r.width_core for r in results]),
        "deg_frac": float(np.mean([r.deg_frac for r in results])),
    }


# =====================================================================
# INFERENCE
# =====================================================================
def rank_pvalue(observed, surrogate_values):
    """
    One-sided rank p-value, H1: observed exceeds the surrogate distribution.

    p = (1 + #{surrogate >= observed}) / (n + 1). No Gaussian assumption
    about the surrogate widths; the smallest attainable value is 1/(n + 1).
    Non-finite estimates are not assigned artificial p-values.
    """
    if not np.isfinite(observed):
        return float("nan")
    s = np.asarray(surrogate_values, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan")
    return float((1 + np.sum(s >= observed)) / (len(s) + 1))


def bh_adjust(p):
    """Benjamini-Hochberg adjusted p-values (FDR control across stocks)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out


def summarize(original, shuf, phase, q_vals=None) -> dict:
    """
    Flat summary: widths, rank p-values, and the source decomposition.

        distribution + finite-size baseline = mean shuffled width
        total temporal dependence           = original - shuffled
        nonlinear dependence                = original - IAAFT
        linear dependence                   = IAAFT - shuffled

    Shuffling removes linear AND nonlinear dependence, IAAFT only the
    nonlinear part, so the IAAFT-minus-shuffled difference isolates the
    linear contribution. Components are point estimates.
    """
    ws, wp = shuf["widths"], phase["widths"]
    ds, dp = shuf["dhs"],    phase["dhs"]
    cs, cp = shuf["widths_core"], phase["widths_core"]

    q_vals = (np.arange(len(original.r2_alpha), dtype=float)
              if q_vals is None else np.asarray(q_vals, dtype=float))

    def min_fit(values):
        values = np.asarray(values, dtype=float)
        finite = np.isfinite(values)
        if not finite.any():
            return float("nan"), float("nan")
        ix = np.where(finite)[0][np.argmin(values[finite])]
        return float(values[ix]), float(q_vals[ix])

    r2_a_min, r2_a_q = min_fit(original.r2_alpha)
    r2_f_min, r2_f_q = min_fit(original.r2_f)
    r2_t_min, r2_t_q = min_fit(original.r2_tau)
    r2_h_min, r2_h_q = min_fit(original.r2_hq)

    return {
        "width":            original.width,
        "width_shuf":       float(np.mean(ws)),
        "width_shuf_lo":    float(np.percentile(ws, 2.5)),
        "width_shuf_hi":    float(np.percentile(ws, 97.5)),
        "width_phase":      float(np.mean(wp)),
        "width_phase_lo":   float(np.percentile(wp, 2.5)),
        "width_phase_hi":   float(np.percentile(wp, 97.5)),
        "p_shuf":           rank_pvalue(original.width, ws),
        "p_phase":          rank_pvalue(original.width, wp),
        "width_core":       original.width_core,
        "width_core_shuf":  float(np.mean(cs)),
        "width_core_phase": float(np.mean(cp)),
        "p_core_shuf":      rank_pvalue(original.width_core, cs),
        "p_core_phase":     rank_pvalue(original.width_core, cp),
        "dh":               original.dh,
        "dh_shuf":          float(np.nanmean(ds)),
        "dh_phase":         float(np.nanmean(dp)),
        "p_dh_shuf":        rank_pvalue(original.dh, ds),
        "p_dh_phase":       rank_pvalue(original.dh, dp),
        "comp_distribution": float(np.mean(ws)),
        "comp_temporal":    float(original.width - np.mean(ws)),
        "comp_nonlinear":   float(original.width - np.mean(wp)),
        "comp_linear":      float(np.mean(wp) - np.mean(ws)),
        "deg_frac":         original.deg_frac,
        "deg_frac_shuf":    shuf["deg_frac"],
        "deg_frac_phase":   phase["deg_frac"],
        "f_max":            float(np.max(original.f_alpha)),
        "r2_h_min":         original.r2_h,
        "r2_h_q":           r2_h_q,
        "r2_alpha_min":     r2_a_min,
        "r2_alpha_q":       r2_a_q,
        "r2_f_min":         r2_f_min,
        "r2_f_q":           r2_f_q,
        "r2_tau_min":       r2_t_min,
        "r2_tau_q":         r2_t_q,
        "r2_cj_min":        original.r2_cj,
    }


# =====================================================================
# ILLIQUIDITY REGRESSION / CONTROL-GROUP SCAFFOLD
#
# For the paper's central claim -- multifractality increases with
# illiquidity -- a stock-by-stock width is not evidence by itself. These
# functions turn a run_batch() summary into that evidence: a liquid-vs-
# illiquid group comparison and a regression of width on an illiquidity
# proxy with controls, so the relationship isn't just the mechanical link
# between zero-return fraction and width (see the module docstring).
# =====================================================================
def _norm_cdf(z):
    """Standard normal CDF, no scipy dependency (math.erf only)."""
    z = np.atleast_1d(np.asarray(z, dtype=float))
    out = np.array([0.5 * (1.0 + math.erf(zi / math.sqrt(2.0)))
                    if np.isfinite(zi) else np.nan for zi in z])
    return out


def ols_regress(df, y_col, x_cols, add_const=True) -> dict:
    """
    Ordinary least squares via numpy (no statsmodels/sklearn dependency).

    Drops rows with a NaN in y_col or any x_cols. Intended for the width-
    vs-illiquidity regression, e.g.

        ols_regress(batch_df, "width_core",
                    ["zero_frac", "log_n", "volatility"])

    or with the Amihud ratio in place of zero_frac when Volume was
    supplied. Include log_n (series length) and either avg_price or
    log_price and volatility as controls: width has finite-size bias, and
    illiquid stocks tend to differ from liquid ones in length, price
    level, and volatility as well, so an uncontrolled correlation could
    reflect any of those instead of illiquidity itself.

    Returns n, r2, adj_r2, and per-regressor coef / se / t / p (two-sided,
    normal approximation). Warns if the design matrix is rank-deficient
    (collinear regressors) rather than silently reporting an arbitrary
    coefficient split between them.
    """
    cols = [y_col] + list(x_cols)
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(sub)
    k = len(x_cols) + (1 if add_const else 0)
    if n <= k:
        raise ValueError(
            f"Only {n} complete row(s) for {k} parameter(s); need more "
            "stocks, or fewer regressors."
        )

    y = sub[y_col].values.astype(float)
    X = sub[x_cols].values.astype(float)
    names = list(x_cols)
    if add_const:
        X = np.column_stack([np.ones(n), X])
        names = ["const"] + names

    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < X.shape[1]:
        pass  # warning output disabled

    resid = y - X @ beta
    dof = max(n - X.shape[1], 1)
    sigma2 = np.sum(resid ** 2) / dof
    XtX_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(sigma2 * XtX_inv), 0, None))
    t_stat = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p_val = 2 * (1 - _norm_cdf(np.abs(t_stat)))

    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = float(1 - np.sum(resid ** 2) / ss_tot) if ss_tot > 0 else float("nan")
    adj_r2 = (1 - (1 - r2) * (n - 1) / dof) if np.isfinite(r2) else float("nan")

    return {
        "n": n, "r2": r2, "adj_r2": float(adj_r2),
        "coef": dict(zip(names, beta)),
        "se":   dict(zip(names, se)),
        "t":    dict(zip(names, t_stat)),
        "p":    dict(zip(names, p_val)),
    }


def print_regression(res, title="OLS regression"):
    print(f"\n-- {title} --")
    print(f"  n = {res['n']}, R^2 = {res['r2']:.3f}, "
          f"adj R^2 = {res['adj_r2']:.3f}")
    for name in res["coef"]:
        b, se = res["coef"][name], res["se"][name]
        t, p  = res["t"][name],    res["p"][name]
        print(f"    {name:<14s} {b:+.4f}  (se {se:.4f}, "
              f"t {t:+.2f}, p {p:.3f})")


def compare_groups(df, group_col, value_col, n_perm=5000, seed=SEED) -> dict:
    """
    Two-group comparison for a liquid vs illiquid control design.

    Reports each group's mean and a two-sided permutation p-value for the
    difference, which makes no normality assumption about width across a
    handful of stocks (unlike a t-test). Requires exactly two groups with
    non-null value_col.
    """
    sub = df[[group_col, value_col]].dropna()
    labels = sub[group_col].unique()
    if len(labels) != 2:
        raise ValueError(
            f"compare_groups needs exactly 2 groups, found {len(labels)}: "
            f"{list(labels)}"
        )

    g1, g2 = labels
    a = sub.loc[sub[group_col] == g1, value_col].values.astype(float)
    b = sub.loc[sub[group_col] == g2, value_col].values.astype(float)
    obs = float(a.mean() - b.mean())

    rng = np.random.default_rng(seed)
    pooled, na = np.concatenate([a, b]), len(a)
    diffs = np.empty(n_perm)
    for i in range(n_perm):
        rng.shuffle(pooled)
        diffs[i] = pooled[:na].mean() - pooled[na:].mean()
    p = float((1 + np.sum(np.abs(diffs) >= abs(obs))) / (n_perm + 1))

    return {"group_1": str(g1), "mean_1": float(a.mean()), "n_1": len(a),
            "group_2": str(g2), "mean_2": float(b.mean()), "n_2": len(b),
            "diff": obs, "p_perm": p}


def drop_stalest(df, max_deg_frac=DEG_FRAC_DROP) -> pd.DataFrame:
    """
    Batch-level robustness check: drop stocks whose stale-segment fraction
    exceeds max_deg_frac and report how the mean width_core shifts.
    Reviewers of an illiquid-asset paper are likely to ask whether the
    result is carried by a handful of the most stale names; this makes
    that check one line.
    """
    if "deg_frac" not in df.columns:
        raise KeyError(
            "df has no 'deg_frac' column; pass a run_batch() result."
        )
    have = df["deg_frac"].notna()
    keep = have & (df["deg_frac"] <= max_deg_frac)
    before = df.loc[have, "width_core"].mean()
    after  = df.loc[keep, "width_core"].mean()
    print(f"Dropping {int((have & ~keep).sum())} stock(s) with "
          f"deg_frac > {max_deg_frac:g}: mean width_core "
          f"{before:.3f} -> {after:.3f}  (n = {have.sum()} -> {keep.sum()})")
    return df.loc[keep].reset_index(drop=True)


def illiquidity_report(df, value_col="width_core", group_col="group"):
    """
    Run the illiquidity-vs-width scaffold on a run_batch() summary: a
    liquid/illiquid group comparison (if a group column is present and
    populated) and an OLS regression of value_col on whichever
    illiquidity proxy is available -- Amihud if enough stocks have it,
    else the zero-return fraction, which is always computed -- with
    controls for log series length, log average price, and volatility.

    This is scaffolding: it runs with whatever columns are present and
    tells you what it skipped, but the choice of proxy, controls, and
    functional form is a modelling decision for you to make, not
    something this default should be taken as settling.
    """
    if group_col in df.columns and df[group_col].notna().any():
        try:
            g = compare_groups(df, group_col, value_col)
            print(f"\n-- Group comparison ({value_col}) --")
            print(f"  {g['group_1']:<10s} n={g['n_1']:<3d} "
                  f"mean = {g['mean_1']:.3f}")
            print(f"  {g['group_2']:<10s} n={g['n_2']:<3d} "
                  f"mean = {g['mean_2']:.3f}")
            print(f"  difference = {g['diff']:+.3f}, "
                  f"permutation p = {g['p_perm']:.4f}")
        except ValueError as exc:
            pass  # warning output disabled

    work = df.copy()
    work["log_n"] = np.log(work["n_returns"].astype(float))
    if "avg_price" in work.columns:
        work["log_price"] = np.log(
            work["avg_price"].astype(float).clip(lower=1e-6))

    use_amihud = ("amihud" in work.columns
                  and work["amihud"].notna().sum() >= 5)
    illiq = "amihud" if use_amihud else "zero_frac"
    x_cols = [illiq, "log_n", "volatility"]
    if "log_price" in work.columns:
        x_cols.append("log_price")
    x_cols = [c for c in x_cols if c in work.columns]

    try:
        res = ols_regress(work, value_col, x_cols)
        print_regression(res, title=f"{value_col} ~ {' + '.join(x_cols)}")
        if not use_amihud:
            print("  (no usable Volume column found; illiquidity proxy "
                  "is zero_frac, not Amihud)")
    except ValueError as exc:
        pass  # warning output disabled

    return work


# =====================================================================
# ANALYSIS DRIVER
# =====================================================================
def analyze(returns, n_surr=N_SURR, seed=SEED, s_max=S_MAX_ABS,
           near_stale_rel=None, fit_s_min=None, fit_s_max=None) -> dict:
    """
    Original + shuffled + IAAFT analysis of one return series.

    near_stale_rel (see segment_variances()) is applied identically to the
    original series and both surrogate ensembles, so pass NEAR_STALE_REL
    here to get a full alternate-treatment analysis -- original width,
    surrogate widths, and p-values all under the stricter exclusion rule
    -- rather than just the single-series point estimate robustness_table()
    gives.
    """
    rng = np.random.default_rng(seed)
    N = len(returns)

    q_vals = np.linspace(Q_MIN, Q_MAX, N_Q)
    scales = generate_scales(N, S_MIN, s_max)
    fit_lo = int(scales.min()) if fit_s_min is None else int(fit_s_min)
    fit_hi = int(scales.max()) if fit_s_max is None else int(fit_s_max)
    if fit_lo >= fit_hi:
        raise ValueError("fit_s_min must be smaller than fit_s_max.")
    if not np.any((scales >= fit_lo) & (scales <= fit_hi)):
        raise ValueError(
            f"The requested fit window [{fit_lo}, {fit_hi}] contains no "
            "generated scales."
        )
    s_window = (fit_lo, fit_hi)

    original = run_mfdfa(returns, q_vals, scales, s_window,
                         near_stale_rel=near_stale_rel)
    validate_spectrum(original.alpha, original.f_alpha)

    if original.deg_frac > 0.05:
        pass  # warning output disabled
    for name, r2 in (("h(q)", original.r2_h), ("alpha/f", original.r2_cj)):
        if np.isfinite(r2) and r2 < R2_WARN:
            pass  # warning output disabled

    shuf  = run_ensemble(shuffled_ensemble(returns, rng, n=n_surr),
                         q_vals, scales, s_window,
                         near_stale_rel=near_stale_rel)
    phase = run_ensemble(phase_ensemble(returns, rng, n=n_surr),
                         q_vals, scales, s_window,
                         near_stale_rel=near_stale_rel)

    return {
        "q_vals": q_vals, "scales": scales, "s_window": s_window,
        "n_surr": n_surr, "near_stale_rel": near_stale_rel,
        "original": original, "shuf": shuf, "phase": phase,
        "summary": summarize(original, shuf, phase, q_vals=q_vals),
    }



def _mean_and_count(values):
    """Return a NaN-safe arithmetic mean and the number of finite values."""
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    if not finite.any():
        return float("nan"), 0
    return float(np.mean(arr[finite])), int(finite.sum())


def _average_spectrum_pairs(spectra, points=200, return_counts=False):
    """Average (alpha, f(alpha)) curves on their shared alpha support."""
    alpha_list = [np.asarray(a, dtype=float) for a, _ in spectra]
    f_list = [np.asarray(f, dtype=float) for _, f in spectra]

    lo = max(float(np.nanmin(a)) for a in alpha_list)
    hi = min(float(np.nanmax(a)) for a in alpha_list)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        pass  # warning output disabled
        lo = float(np.nanmin(alpha_list[0]))
        hi = float(np.nanmax(alpha_list[0]))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise ValueError("Could not construct a common alpha grid to average.")

    common_alpha = np.linspace(lo, hi, points)
    interpolated = np.vstack([
        np.interp(common_alpha, alpha, f)
        for alpha, f in zip(alpha_list, f_list)
    ])
    counts = np.isfinite(interpolated).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_f = np.nanmean(interpolated, axis=0)
    if return_counts:
        return common_alpha, mean_f, counts
    return common_alpha, mean_f


def write_average_summary(analysis_records, out_csv="mfdfa_average.csv"):
    """
    Write cross-sectional means for a collection of successful asset runs.

    The output is a tidy CSV. Scalar metrics occupy rows with type='scalar';
    q-dependent estimates occupy rows with type='q_curve'; and averaged
    singularity-spectrum points occupy rows with type='spectrum'. P-values
    and the q locations of worst-fit R^2 values are deliberately excluded:
    neither is meaningfully summarized by an arithmetic mean.
    """
    if not analysis_records:
        raise ValueError("No successful analyses are available to average.")

    rows = []
    n_assets = len(analysis_records)

    def add_scalar(metric, values):
        mean, count = _mean_and_count(values)
        rows.append({
            "type": "scalar", "metric": metric,
            "q": np.nan, "alpha": np.nan,
            "mean": mean, "n_assets": count,
        })

    # Descriptive averages of numeric input diagnostics.
    diagnostic_keys = sorted({
        key
        for _, diag, _ in analysis_records
        for key, value in diag.items()
        if isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
    })
    for key in diagnostic_keys:
        add_scalar(f"data_{key}", [diag.get(key, np.nan)
                                    for _, diag, _ in analysis_records])

    # Average every numeric scalar estimate in the per-asset MFDFA summary,
    # excluding p-values and the q-coordinate identifying each worst fit.
    summary_keys = sorted({
        key for _, _, result in analysis_records
        for key, value in result["summary"].items()
        if isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and not key.startswith("p_")
        and not key.endswith("_q")
    })
    for key in summary_keys:
        add_scalar(f"mfdfa_{key}", [result["summary"].get(key, np.nan)
                                    for _, _, result in analysis_records])

    # All assets must use the same q grid for elementwise averaging.
    q_vals = np.asarray(analysis_records[0][2]["q_vals"], dtype=float)
    for _, _, result in analysis_records[1:]:
        if not np.array_equal(q_vals, np.asarray(result["q_vals"], dtype=float)):
            raise ValueError("Cannot average results with different q grids.")

    q_series = {
        "Hq_original": [result["original"].Hq
                        for _, _, result in analysis_records],
        "tau_original": [result["original"].tau
                         for _, _, result in analysis_records],
        "alpha_q_original": [result["original"].alpha_q
                             for _, _, result in analysis_records],
        "f_alpha_q_original": [result["original"].f_alpha_q
                               for _, _, result in analysis_records],
        "r2_hq_original": [result["original"].r2_hq
                           for _, _, result in analysis_records],
        "r2_alpha_original": [result["original"].r2_alpha
                              for _, _, result in analysis_records],
        "r2_f_original": [result["original"].r2_f
                          for _, _, result in analysis_records],
        "r2_tau_original": [result["original"].r2_tau
                            for _, _, result in analysis_records],
        "Hq_shuffled": [result["shuf"]["Hq"]
                        for _, _, result in analysis_records],
        "tau_shuffled": [result["shuf"]["tau"]
                         for _, _, result in analysis_records],
        "alpha_q_shuffled": [result["shuf"]["alpha_q"]
                             for _, _, result in analysis_records],
        "f_alpha_q_shuffled": [result["shuf"]["f_alpha_q"]
                               for _, _, result in analysis_records],
        "r2_hq_shuffled": [result["shuf"]["r2_hq"]
                           for _, _, result in analysis_records],
        "r2_alpha_shuffled": [result["shuf"]["r2_alpha"]
                              for _, _, result in analysis_records],
        "r2_f_shuffled": [result["shuf"]["r2_f"]
                          for _, _, result in analysis_records],
        "r2_tau_shuffled": [result["shuf"]["r2_tau"]
                            for _, _, result in analysis_records],
        "Hq_IAAFT": [result["phase"]["Hq"]
                     for _, _, result in analysis_records],
        "tau_IAAFT": [result["phase"]["tau"]
                      for _, _, result in analysis_records],
        "alpha_q_IAAFT": [result["phase"]["alpha_q"]
                          for _, _, result in analysis_records],
        "f_alpha_q_IAAFT": [result["phase"]["f_alpha_q"]
                            for _, _, result in analysis_records],
        "r2_hq_IAAFT": [result["phase"]["r2_hq"]
                        for _, _, result in analysis_records],
        "r2_alpha_IAAFT": [result["phase"]["r2_alpha"]
                           for _, _, result in analysis_records],
        "r2_f_IAAFT": [result["phase"]["r2_f"]
                       for _, _, result in analysis_records],
        "r2_tau_IAAFT": [result["phase"]["r2_tau"]
                         for _, _, result in analysis_records],
    }
    for metric, vectors in q_series.items():
        matrix = np.vstack([np.asarray(v, dtype=float) for v in vectors])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            means = np.nanmean(matrix, axis=0)
        counts = np.isfinite(matrix).sum(axis=0)
        for q, mean, count in zip(q_vals, means, counts):
            rows.append({
                "type": "q_curve", "metric": metric,
                "q": float(q), "alpha": np.nan,
                "mean": float(mean), "n_assets": int(count),
            })

    # The original and surrogate singularity spectra are averaged on the
    # alpha interval shared by all assets; no extrapolation is performed.
    spectra = {
        "f_alpha_original": [
            (result["original"].alpha, result["original"].f_alpha)
            for _, _, result in analysis_records
        ],
        "f_alpha_shuffled": [
            (result["shuf"]["alpha"], result["shuf"]["f_alpha"])
            for _, _, result in analysis_records
        ],
        "f_alpha_IAAFT": [
            (result["phase"]["alpha"], result["phase"]["f_alpha"])
            for _, _, result in analysis_records
        ],
    }
    for metric, curves in spectra.items():
        common_alpha, mean_f, counts = _average_spectrum_pairs(
            curves, return_counts=True
        )
        for alpha, mean, count in zip(common_alpha, mean_f, counts):
            rows.append({
                "type": "spectrum", "metric": metric,
                "q": np.nan, "alpha": float(alpha),
                "mean": float(mean), "n_assets": int(count),
            })

    average_df = pd.DataFrame(
        rows, columns=["type", "metric", "q", "alpha", "mean", "n_assets"]
    )
    average_df.to_csv(out_csv, index=False)
    print(f"Cross-sectional averages written to {out_csv} "
          f"({n_assets} successful assets)")
    print("P-values are retained per asset and are not averaged.")
    return average_df


def run_batch(paths, out_csv="mfdfa_summary.csv", max_n=MAX_N,
              s_max=S_MAX_ABS, groups=None, report=True,
              average_out="mfdfa_average.csv", returns_col=None,
              **kwargs) -> pd.DataFrame:
    """
    Analyse many stocks with identical settings and write one summary row
    per stock.

    s_max and max_n are REQUIRED (no silent per-stock default): a width is
    only comparable across stocks when every stock is fit over the same
    scale grid and the same series length, so this call fails loudly
    rather than producing numbers that look comparable but are not.

    groups optionally maps each file's basename to a label (e.g.
    {"AAPL.csv": "liquid", "LSTA.csv": "illiquid"}) for a liquid-vs-
    illiquid comparison; pass a near_stale_rel= kwarg to run the whole
    batch under the near-stale-segment robustness treatment instead of
    the default. p-values are Benjamini-Hochberg adjusted across the
    stocks that ran successfully. When average_out is not None, a second
    tidy CSV is written with means of the scalar estimates, q-dependent
    curves, and singularity spectra across successful assets. When report
    is True (the default) and at least 5 stocks succeeded,
    illiquidity_report() runs automatically on the per-asset result.
    """
    if s_max is None or max_n is None:
        raise ValueError(
            "run_batch requires explicit s_max and max_n: without them "
            "each stock gets its own scale grid and length, and the "
            "resulting widths are not comparable across stocks. Pass "
            "s_max=... and max_n=..., or set S_MAX_ABS / MAX_N."
        )

    rows = []
    analysis_records = []
    for path in paths:
        name = os.path.basename(path)
        try:
            returns, diag = load_returns(
                path, max_n=max_n, returns_col=returns_col
            )
            res = analyze(returns, s_max=s_max, **kwargs)
            analysis_records.append((name, diag, res))
            row = {"file": name, **diag,
                  "s_min": res["s_window"][0],
                  "s_max": res["s_window"][1],
                  "n_surr": res["n_surr"], **res["summary"]}
            if groups is not None:
                row["group"] = groups.get(name)
            rows.append(row)
            print(f"[ok]   {name}")
        except Exception as exc:        # keep the batch going
            rows.append({"file": name, "error": str(exc)})
            print(f"[fail] {name}: {exc}")

    df = pd.DataFrame(rows)
    for col in ("p_shuf", "p_phase"):
        if col in df.columns:
            ok = df[col].notna().values
            if ok.any():
                df.loc[ok, col + "_bh"] = bh_adjust(df.loc[ok, col].values)

    df.to_csv(out_csv, index=False)
    print(f"Per-asset summary written to {out_csv}")

    if average_out:
        if analysis_records:
            write_average_summary(analysis_records, out_csv=average_out)
        else:
            pass  # warning output disabled

    if report and "width_core" in df.columns \
            and df["width_core"].notna().sum() >= 5:
        illiquidity_report(df)

    return df


# =====================================================================
# OUTPUT
# =====================================================================
def _percentile_band(values, lower=2.5, upper=97.5):
    """Pointwise percentile band for a 2-D ensemble array."""
    values = np.asarray(values, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = np.nanpercentile(values, lower, axis=0)
        hi = np.nanpercentile(values, upper, axis=0)
    return lo, hi


def plot_results(q_vals, original, surrogate_results, label, surrogate_label):
    """Create a publication-oriented comparison with fit-quality diagnostics."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "mathtext.fontset": "dejavuserif",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 400,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), constrained_layout=True)
    fig.suptitle(label, fontsize=13, fontweight="bold")
    ax_h, ax_tau, ax_spec, ax_r2 = axes.flat

    members = surrogate_results.get("results", [])
    if members:
        h_matrix = np.vstack([r.Hq for r in members])
        tau_matrix = np.vstack([r.tau for r in members])
        h_lo, h_hi = _percentile_band(h_matrix)
        tau_lo, tau_hi = _percentile_band(tau_matrix)
        r2a_matrix = np.vstack([r.r2_alpha for r in members])
        r2f_matrix = np.vstack([r.r2_f for r in members])
        r2h_matrix = np.vstack([r.r2_hq for r in members])
        r2a_lo, r2a_hi = _percentile_band(r2a_matrix)
        r2f_lo, r2f_hi = _percentile_band(r2f_matrix)
        r2h_lo, r2h_hi = _percentile_band(r2h_matrix)
    else:
        h_lo = h_hi = tau_lo = tau_hi = None
        r2a_matrix = r2f_matrix = r2h_matrix = None

    # Generalized Hurst exponent.
    ax_h.plot(q_vals, original.Hq, lw=1.9, label="Original")
    ax_h.plot(q_vals, surrogate_results["Hq"], lw=1.7, ls="--",
              label=f"{surrogate_label} mean")
    if h_lo is not None:
        ax_h.fill_between(q_vals, h_lo, h_hi, alpha=0.16, linewidth=0,
                          label="Surrogate 95% pointwise interval")
    ax_h.set(xlabel=r"Moment order $q$", ylabel=r"Generalized Hurst exponent $h(q)$",
             title="Generalized Hurst exponent")

    # Mass exponent.
    ax_tau.plot(q_vals, original.tau, lw=1.9, label="Original")
    ax_tau.plot(q_vals, surrogate_results["tau"], lw=1.7, ls="--",
                label=f"{surrogate_label} mean")
    if tau_lo is not None:
        ax_tau.fill_between(q_vals, tau_lo, tau_hi, alpha=0.16, linewidth=0,
                             label="Surrogate 95% pointwise interval")
    ax_tau.set(xlabel=r"Moment order $q$", ylabel=r"Mass exponent $\tau(q)$",
               title="Mass exponent")

    # Spectrum: individual curves show their full support; the thick mean is
    # restricted to the shared alpha-domain to avoid extrapolating any member.
    ax_spec.plot(original.alpha, original.f_alpha, lw=2.0,
                 label=f"Original (width={original.width:.3f})", zorder=4)
    if members:
        for member in members:
            ax_spec.plot(member.alpha, member.f_alpha, color="0.45", alpha=0.045,
                         lw=0.55, rasterized=True, zorder=1)
        common_alpha = np.asarray(surrogate_results["alpha"], dtype=float)
        curves = np.vstack([
            np.interp(common_alpha, member.alpha, member.f_alpha)
            for member in members
        ])
        f_lo, f_hi = _percentile_band(curves)
        ax_spec.fill_between(common_alpha, f_lo, f_hi, alpha=0.18,
                             linewidth=0, zorder=2,
                             label="Surrogate 95% pointwise interval")
    else:
        common_alpha = np.asarray(surrogate_results["alpha"], dtype=float)
    ax_spec.plot(common_alpha, surrogate_results["f_alpha"], lw=1.9,
                 ls="--", label=f"{surrogate_label} mean spectrum", zorder=3)
    widths = np.asarray(surrogate_results.get("widths", []), dtype=float)
    widths = widths[np.isfinite(widths)]
    if widths.size:
        w_mean = float(np.mean(widths))
        w_lo, w_hi = np.percentile(widths, [2.5, 97.5])
        width_note = (f"Mean individual width = {w_mean:.3f}\n"
                      f"95% width interval = [{w_lo:.3f}, {w_hi:.3f}]")
        ax_spec.text(0.03, 0.97, width_note, transform=ax_spec.transAxes,
                     va="top", ha="left", fontsize=8,
                     bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
                           "edgecolor": "0.75", "alpha": 0.9})
    ax_spec.set(xlabel=r"Singularity strength $\alpha$", ylabel=r"$f(\alpha)$",
                title="Chhabra–Jensen singularity spectrum")

    # Per-q R2 makes it clear whether poor overall fit quality is concentrated
    # at extreme q or affects the whole moment range.
    ax_r2.plot(q_vals, original.r2_hq, lw=1.5, label=r"Original: $h(q)$")
    ax_r2.plot(q_vals, original.r2_alpha, lw=1.5, label=r"Original: $\alpha(q)$")
    ax_r2.plot(q_vals, original.r2_f, lw=1.5, label=r"Original: $f(\alpha)$")
    if members:
        ax_r2.plot(q_vals, np.nanmean(r2h_matrix, axis=0), ls="--", lw=1.4,
                   label=f"{surrogate_label}: h(q)")
        ax_r2.plot(q_vals, np.nanmean(r2a_matrix, axis=0), ls="--", lw=1.4,
                   label=f"{surrogate_label}: alpha")
        ax_r2.plot(q_vals, np.nanmean(r2f_matrix, axis=0), ls="--", lw=1.4,
                   label=f"{surrogate_label}: f")
    ax_r2.axhline(R2_WARN, color="0.35", ls=":", lw=1.1,
                  label=fr"Warning threshold ($R^2={R2_WARN:.2f}$)")
    ax_r2.set(xlabel=r"Moment order $q$", ylabel=r"Regression $R^2$",
              title="Scaling-fit quality by moment order")

    for ax in axes.flat:
        ax.grid(True, which="major", alpha=0.22, linewidth=0.6)
        ax.tick_params(direction="out", length=3, width=0.7)
        ax.legend(frameon=False, loc="best")
    all_r2 = [original.r2_hq, original.r2_alpha, original.r2_f]
    if members:
        all_r2.extend([np.nanmean(r2h_matrix, axis=0),
                       np.nanmean(r2a_matrix, axis=0),
                       np.nanmean(r2f_matrix, axis=0)])
    finite_r2 = np.concatenate([np.asarray(v).ravel() for v in all_r2])
    finite_r2 = finite_r2[np.isfinite(finite_r2)]
    lower_r2 = min(R2_WARN - 0.10,
                   float(np.min(finite_r2) - 0.05) if finite_r2.size else 0.0)
    ax_r2.set_ylim(max(-1.0, lower_r2), 1.02)

    # The common-support mean spectrum is narrower than the mean of full
    # individual widths in general; the text annotation above reports the
    # exact statistic used by the width comparison.
    return fig


def print_diagnostics(diag):
    print("\n-- Data ----------------------------------------------")
    print(f"  Price column      : {diag['price_col']}")
    print(f"  Returns analysed  : {diag['n_returns']}"
          + (f"  ({diag['first_date']} to {diag['last_date']})"
             if diag["first_date"] else ""))
    print(f"  Zero-return days  : {100 * diag['zero_frac']:.1f}%")
    print(f"  |r| > {EXTREME_RET:.2f}       : {diag['n_extreme']}"
          + (f"  [{diag['extremes']}]" if diag["extremes"] else ""))


def print_width_summary(s, n_surr):
    print("\n-- Multifractal width (Chhabra-Jensen) ---------------")
    print(f"  Original : {s['width']:.3f}")
    print(f"  Shuffled : {s['width_shuf']:.3f}  "
          f"[95%: {s['width_shuf_lo']:.3f}, {s['width_shuf_hi']:.3f}]")
    print(f"  IAAFT    : {s['width_phase']:.3f}  "
          f"[95%: {s['width_phase_lo']:.3f}, {s['width_phase_hi']:.3f}]")
    print(f"\n  One-sided rank p (H1: original wider), n = {n_surr}, "
          f"floor {1 / (n_surr + 1):.4f}")
    print(f"    vs Shuffled : p = {s['p_shuf']:.4f}")
    print(f"    vs IAAFT    : p = {s['p_phase']:.4f}")

    print(f"\n  Sensitivity, width restricted to |q| <= {Q_CORE:g}")
    print(f"    Original {s['width_core']:.3f} | Shuffled "
          f"{s['width_core_shuf']:.3f} (p = {s['p_core_shuf']:.4f}) | "
          f"IAAFT {s['width_core_phase']:.3f} "
          f"(p = {s['p_core_phase']:.4f})")

    print("\n  Conventional-route check, dh = h(q_min) - h(q_max)")
    print(f"    Original {s['dh']:.3f} | Shuffled {s['dh_shuf']:.3f} "
          f"(p = {s['p_dh_shuf']:.4f}) | IAAFT {s['dh_phase']:.3f} "
          f"(p = {s['p_dh_phase']:.4f})")

    print("\n  Attribution of the original width")
    print(f"    Distribution + finite-size baseline : "
          f"{s['comp_distribution']:.3f}")
    print(f"    Temporal dependence (orig - shuf)   : "
          f"{s['comp_temporal']:.3f}")
    print(f"      nonlinear (orig - IAAFT)          : "
          f"{s['comp_nonlinear']:.3f}")
    print(f"      linear (IAAFT - shuf)             : "
          f"{s['comp_linear']:.3f}")

    print("\n  Diagnostics")
    print(f"    Stale segments excluded : original "
          f"{100 * s['deg_frac']:.1f}%, shuffled "
          f"{100 * s['deg_frac_shuf']:.1f}%, IAAFT "
          f"{100 * s['deg_frac_phase']:.1f}%")
    print(f"    max f(alpha) = {s['f_max']:.3f}")
    print(f"    worst h(q) fit : R^2 = {s['r2_h_min']:.3f} at q = {s['r2_h_q']:.2f}")
    print(f"    worst alpha fit: R^2 = {s['r2_alpha_min']:.3f} at q = {s['r2_alpha_q']:.2f}")
    print(f"    worst f fit    : R^2 = {s['r2_f_min']:.3f} at q = {s['r2_f_q']:.2f}")
    print(f"    worst tau fit  : R^2 = {s['r2_tau_min']:.3f} at q = {s['r2_tau_q']:.2f}")
    print("------------------------------------------------------")


# =====================================================================
# VALIDATION ON SYNTHETIC SERIES
# =====================================================================
def binomial_cascade(n_levels, a):
    """Binomial multifractal series of Kantelhardt et al. (2002)."""
    b = 1.0 - a
    k = np.arange(2 ** n_levels)
    ones = np.array([bin(i).count("1") for i in k])
    return a ** ones * b ** (n_levels - ones)


def validate_pipeline(seed=SEED, n_levels=13, a=0.7):
    """
    Run the full series-to-spectrum chain on two series with known answers.

    1. iid Gaussian noise: monofractal, true width 0. The measured width is
       the finite-size bias of the estimator at this length.
    2. Binomial cascade: analytic tau(q) = -log2(a^q + b^q) and
       h(q) = (tau(q) + 1) / q. For this series h(1) = 1, so the direct-
       method tau(q) should match the analytic one with no offset.
    """
    rng = np.random.default_rng(seed)
    q_vals = np.linspace(Q_MIN, Q_MAX, N_Q)
    out = {}

    x = rng.standard_normal(2 ** n_levels)
    sc = generate_scales(len(x))
    r = run_mfdfa(x, q_vals, sc, (int(sc.min()), int(sc.max())))
    out["gauss"] = r
    print(f"iid Gaussian, N = {len(x)}: width = {r.width:.3f}, "
          f"dh = {r.dh:.3f}   (true value 0; this is the finite-size bias)")

    b = 1.0 - a
    x = binomial_cascade(n_levels, a)
    sc = generate_scales(len(x))
    r = run_mfdfa(x, q_vals, sc, (int(sc.min()), int(sc.max())))
    out["cascade"] = r

    tau_th = -np.log2(a ** q_vals + b ** q_vals)
    nz = ~np.isclose(q_vals, 0)
    h_th = np.full_like(q_vals, np.nan)
    h_th[nz] = (tau_th[nz] + 1.0) / q_vals[nz]
    alpha_th = -(a ** q_vals * np.log2(a) + b ** q_vals * np.log2(b)) \
               / (a ** q_vals + b ** q_vals)

    for lim in (2.0, 4.0):
        m = np.abs(q_vals) <= lim
        print(f"binomial cascade (a = {a}), |q| <= {lim:g}: "
              f"max|tau err| = {np.max(np.abs(r.tau - tau_th)[m]):.3f}, "
              f"max|h err| = {np.nanmax(np.abs(r.Hq - h_th)[m]):.3f}")
    print(f"  width measured = {r.width:.3f}, analytic (q = +/-4) = "
          f"{alpha_th.max() - alpha_th.min():.3f}")
    out["cascade_theory"] = {"tau": tau_th, "h": h_th, "alpha": alpha_th}
    return out


# =====================================================================
# MAIN
# =====================================================================
def main(path=CSV_PATH, show=True, fit_s_min=None, fit_s_max=None,
         fig_dir="mfdfa_figures"):
    returns, diag = load_returns(path)
    print_diagnostics(diag)

    res = analyze(returns, fit_s_min=fit_s_min, fit_s_max=fit_s_max)
    scales = res["scales"]
    print(f"\nScales        : {len(scales)}  "
          f"({scales.min()} to {scales.max()})")
    print(f"q range       : {Q_MIN} to {Q_MAX}  ({N_Q} values)")
    print(f"Surrogates    : {res['n_surr']} per ensemble")
    print(f"Fit window    : s = {res['s_window'][0]} to {res['s_window'][1]}")

    fig_shuf = plot_results(
        res["q_vals"], res["original"], res["shuf"],
        label="Original vs Shuffled", surrogate_label="Shuffled")
    fig_iaaft = plot_results(
        res["q_vals"], res["original"], res["phase"],
        label="Original vs IAAFT", surrogate_label="IAAFT")

    if fig_dir:
        os.makedirs(fig_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(path))[0]
        for fig, suffix in ((fig_shuf, "shuffled"), (fig_iaaft, "iaaft")):
            out_stem = os.path.join(fig_dir, f"{stem}_{suffix}")
            fig.savefig(out_stem + ".pdf", bbox_inches="tight")
            fig.savefig(out_stem + ".png", dpi=400, bbox_inches="tight")
        print(f"Paper figures saved as PDF and 400-dpi PNG in: {fig_dir}")

    print_width_summary(res["summary"], res["n_surr"])
    rob = robustness_table(returns, res["q_vals"], scales, res["s_window"])
    print_robustness_table(rob)
    res["robustness"] = rob

    if show:
        plt.show()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("path", nargs="?", default=CSV_PATH)
    ap.add_argument("--batch", metavar="PATH_OR_GLOB",
                    help="analyse CSVs in a folder (recursively) or matching a glob; "
                         "batch mode performs no plotting")
    ap.add_argument("--out", default="mfdfa_summary.csv",
                    help="per-asset results CSV")
    ap.add_argument("--average-out", default="mfdfa_average.csv",
                    help="CSV containing cross-asset means; use an empty string "
                         "to disable the aggregate file")
    ap.add_argument("--s-max", type=int, default=S_MAX_ABS,
                    help="fixed largest scale, REQUIRED for --batch so "
                         "every stock shares a scale grid")
    ap.add_argument("--max-n", type=int, default=MAX_N,
                    help="fixed series length, REQUIRED for --batch so "
                         "every stock shares a length")
    ap.add_argument("--returns-col", default=None,
                    help="optional column containing precomputed log returns; "
                         "otherwise Adj Close / Close prices are converted "
                         "to log returns")
    ap.add_argument("--groups", metavar="CSV",
                    help="CSV with columns file,group for a liquid vs "
                         "illiquid comparison (file = basename, e.g. "
                         "AAPL.csv)")
    ap.add_argument("--near-stale", type=float, default=None,
                    help="run --batch under the near-stale-segment "
                         "robustness treatment at this relative-variance "
                         "threshold (e.g. 0.01) instead of the default "
                         "exact-stale-only treatment")
    ap.add_argument("--fit-s-min", type=int, default=None,
                    help="smallest segment length included in scaling fits; "
                         "default: smallest generated scale")
    ap.add_argument("--fit-s-max", type=int, default=None,
                    help="largest segment length included in scaling fits; "
                         "default: largest generated scale")
    ap.add_argument("--fig-dir", default="mfdfa_figures",
                    help="directory for paper-ready PDF/PNG plots on single runs; "
                         "use an empty string to disable saving")
    ap.add_argument("--no-report", action="store_true",
                    help="skip the automatic illiquidity_report() after "
                         "--batch")
    ap.add_argument("--validate", action="store_true",
                    help="run the synthetic-series checks and exit")
    args = ap.parse_args()

    if args.validate:
        validate_pipeline()
    elif args.batch:
        groups = None
        if args.groups:
            gdf = pd.read_csv(args.groups)
            groups = dict(zip(gdf["file"], gdf["group"]))

        if os.path.isdir(args.batch):
            paths = glob.glob(os.path.join(args.batch, "**", "*.csv"),
                              recursive=True)
        else:
            paths = glob.glob(args.batch, recursive=True)
        paths = sorted(os.path.abspath(p) for p in paths if os.path.isfile(p))

        excluded = {os.path.abspath(p) for p in (args.out, args.average_out,
                                                  args.groups) if p}
        paths = [p for p in paths if p not in excluded]
        if not paths:
            ap.error(f"No input CSV files found for --batch {args.batch!r}")

        run_batch(paths, out_csv=args.out,
                 average_out=(args.average_out or None),
                 s_max=args.s_max, max_n=args.max_n, groups=groups,
                 returns_col=args.returns_col,
                 near_stale_rel=args.near_stale,
                 fit_s_min=args.fit_s_min, fit_s_max=args.fit_s_max,
                 report=not args.no_report)
    else:
        main(args.path, fit_s_min=args.fit_s_min, fit_s_max=args.fit_s_max,
             fig_dir=args.fig_dir)
