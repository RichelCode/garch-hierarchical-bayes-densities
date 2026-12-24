"""Scoring rules, calibration checks and tests of equal predictive accuracy.

Predictive densities are location-scale Student-t (df = inf means Gaussian).
For the Student-t the scale is the scale parameter, not the SD:
sd = scale * sqrt(df / (df - 2)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import betaln

LEVELS = (0.50, 0.80, 0.90, 0.95)


def _bc(y, mu, scale, df):
    y, mu, scale = (np.asarray(a, float) for a in (y, mu, scale))
    df = np.broadcast_to(np.asarray(df, float), np.broadcast(y, mu, scale).shape)
    return y, mu, scale, df


def quantile(p, df):
    """Standard quantile of the normal (df = inf) or Student-t, elementwise in df."""
    df = np.asarray(df, float)
    q = stats.t.ppf(p, np.where(np.isfinite(df), df, 1e6))
    return np.where(np.isfinite(df), q, stats.norm.ppf(p))


def log_score(y, mu, scale, df=np.inf):
    y, mu, scale, df = _bc(y, mu, scale, df)
    z = (y - mu) / scale
    fin = np.isfinite(df)
    lt = stats.t.logpdf(z, np.where(fin, df, 1e6))
    return np.where(fin, lt, stats.norm.logpdf(z)) - np.log(scale)


def crps(y, mu, scale, df=np.inf):
    """Closed-form CRPS of a location-scale normal or Student-t (lower is better)."""
    y, mu, scale, df = _bc(y, mu, scale, df)
    z = (y - mu) / scale
    fin = np.isfinite(df)
    nu = np.where(fin, df, 1e6)
    c_n = z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi)
    F, f = stats.t.cdf(z, nu), stats.t.pdf(z, nu)
    term = 2 * np.sqrt(nu) * np.exp(betaln(0.5, nu - 0.5) - 2 * betaln(0.5, nu / 2)) / (nu - 1)
    c_t = z * (2 * F - 1) + 2 * f * (nu + z**2) / (nu - 1) - term
    return scale * np.where(fin, c_t, c_n)


def pit(y, mu, scale, df=np.inf):
    y, mu, scale, df = _bc(y, mu, scale, df)
    z = (y - mu) / scale
    fin = np.isfinite(df)
    return np.where(fin, stats.t.cdf(z, np.where(fin, df, 1e6)), stats.norm.cdf(z))


def coverage(y, mu, scale, df=np.inf, level=0.90):
    y, mu, scale, df = _bc(y, mu, scale, df)
    return float(np.mean(np.abs(y - mu) <= quantile(0.5 + level / 2, df) * scale))


def summary(y, mu, scale, df=np.inf) -> dict:
    out = {"log_score": float(np.mean(log_score(y, mu, scale, df))),
           "crps": float(np.mean(crps(y, mu, scale, df)))}
    for lv in LEVELS:
        out[f"cov{int(lv*100)}"] = coverage(y, mu, scale, df, lv)
    out["mace"] = float(np.mean([abs(out[f"cov{int(l*100)}"] - l) for l in LEVELS]))
    out["pit_ks"] = float(stats.kstest(pit(y, mu, scale, df), "uniform").statistic)
    return out


# ---------------------------------------------------------------------------
# Diebold-Mariano on date-averaged loss differentials
# ---------------------------------------------------------------------------
def newey_west_lrv(d: np.ndarray, lag: int | None = None) -> float:
    d = np.asarray(d, float) - np.mean(d)
    T = len(d)
    if lag is None:
        lag = int(np.floor(4 * (T / 100) ** (2 / 9)))
    v = d @ d / T
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        v += 2 * w * (d[k:] @ d[:-k]) / T
    return float(v)


def dm_test(loss_a, loss_b, dates=None) -> dict:
    """DM test of E[loss_a - loss_b] = 0 with Newey-West variance and the HLN correction.

    When `dates` is given, losses are first averaged across assets within each
    date, so cross-sectional dependence on a trading day is absorbed and the test
    runs on one observation per date."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    if dates is not None:
        d = pd.Series(d).groupby(np.asarray(dates)).mean().to_numpy()
    T = len(d)
    lrv = newey_west_lrv(d)
    stat = d.mean() / np.sqrt(lrv / T)
    h = 1
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat *= hln
    p = 2 * stats.t.sf(abs(stat), df=T - 1)
    return {"mean_diff": float(d.mean()), "dm_stat": float(stat), "p": float(p), "T": T}


# ---------------------------------------------------------------------------
# Model confidence set (Hansen, Lunde and Nason, 2011), T_max statistic
# ---------------------------------------------------------------------------
def _stationary_bootstrap_idx(T, B, block, rng):
    p = 1.0 / block
    idx = np.empty((B, T), dtype=int)
    for b in range(B):
        i = rng.integers(T)
        for t in range(T):
            if t > 0 and rng.random() > p:
                i = (i + 1) % T
            elif t > 0:
                i = rng.integers(T)
            idx[b, t] = i
    return idx


def model_confidence_set(losses: pd.DataFrame, alpha=0.10, B=2000, block=10, seed=0) -> pd.DataFrame:
    """losses: T x M frame of per-date losses (lower is better). Returns MCS p-values."""
    rng = np.random.default_rng(seed)
    L = losses.to_numpy(float)
    T, M = L.shape
    idx = _stationary_bootstrap_idx(T, B, block, rng)
    alive = list(range(M))
    pvals = {}
    running_p = 0.0
    while len(alive) > 1:
        Ls = L[:, alive]
        dbar = Ls.mean(0) - Ls.mean()               # d_i. = L_i - mean over alive
        boot = np.stack([L[idx[b]][:, alive].mean(0) - L[idx[b]][:, alive].mean() for b in range(B)])
        boot_c = boot - dbar
        var = (boot_c**2).mean(0)
        t_i = dbar / np.sqrt(var)
        T_max = t_i.max()
        T_max_b = (boot_c / np.sqrt(var)).max(1)
        p = float((T_max_b >= T_max).mean())
        running_p = max(running_p, p)
        worst = alive[int(np.argmax(t_i))]
        pvals[losses.columns[worst]] = running_p
        alive.remove(worst)
    pvals[losses.columns[alive[0]]] = 1.0
    out = pd.Series(pvals, name="mcs_p").reindex(losses.columns).to_frame()
    out["in_mcs_90"] = out["mcs_p"] >= alpha
    return out


# ---------------------------------------------------------------------------
# Value-at-Risk backtests
# ---------------------------------------------------------------------------
def kupiec_christoffersen(hits: np.ndarray, p: float) -> dict:
    """Unconditional coverage (Kupiec) and conditional coverage (Christoffersen) LR tests."""
    h = np.asarray(hits, int)
    n, x = len(h), int(h.sum())
    pi = x / n
    def ll(q, k, m):
        q = min(max(q, 1e-12), 1 - 1e-12)
        return (m - k) * np.log(1 - q) + k * np.log(q)
    lr_uc = -2 * (ll(p, x, n) - ll(pi, x, n))
    n00 = int(((h[:-1] == 0) & (h[1:] == 0)).sum()); n01 = int(((h[:-1] == 0) & (h[1:] == 1)).sum())
    n10 = int(((h[:-1] == 1) & (h[1:] == 0)).sum()); n11 = int(((h[:-1] == 1) & (h[1:] == 1)).sum())
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p1 = (n01 + n11) / max(n - 1, 1)
    lr_ind = -2 * (ll(p1, n01 + n11, n - 1) - (ll(p01, n01, n00 + n01) + ll(p11, n11, n10 + n11)))
    lr_cc = lr_uc + lr_ind
    return {"hit_rate": pi, "lr_uc": lr_uc, "p_uc": float(stats.chi2.sf(lr_uc, 1)),
            "lr_ind": lr_ind, "p_ind": float(stats.chi2.sf(lr_ind, 1)),
            "lr_cc": lr_cc, "p_cc": float(stats.chi2.sf(lr_cc, 2))}
