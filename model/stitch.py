from __future__ import annotations

import numpy as np

from .constants import K_GRID_92, K_GRID_PATH_0_20
from .processing import E_GRID, make_flat

HBAR2_2M = 3.81
K_STITCH = 6.0
K_HALF = 1.0
K_HI = 20.0
ER_LO = -30.0
ER_HI = HBAR2_2M * K_HI ** 2


def smooth_weight(k: np.ndarray, k0: float = K_STITCH, half: float = K_HALF) -> np.ndarray:
    k = np.asarray(k, float)
    lo, hi = k0 - half, k0 + half
    w = np.zeros_like(k)
    w[k >= hi] = 1.0
    mid = (k > lo) & (k < hi)
    w[mid] = 0.5 * (1.0 - np.cos(np.pi * (k[mid] - lo) / (hi - lo)))
    return w


def _interp(x_new, x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    order = np.argsort(x)
    return np.interp(np.asarray(x_new, float), x[order], y[order], left=np.nan, right=np.nan)


def _k_from_erel(er: np.ndarray) -> np.ndarray:
    er = np.asarray(er, float)
    out = np.zeros_like(er)
    m = er > 0
    out[m] = np.sqrt(er[m] / HBAR2_2M)
    return out


def _hold_edges(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, float).copy()
    fin = np.isfinite(y)
    if not fin.any():
        return np.ones_like(y)
    first = int(np.where(fin)[0][0])
    last = int(np.where(fin)[0][-1])
    idx = np.arange(len(y))
    y[idx < first] = y[first]
    y[idx > last] = y[last]
    return np.where(np.isfinite(y), y, 1.0)


def chi_from_mu(e_rel: np.ndarray, mu: np.ndarray, mu0: np.ndarray, k: np.ndarray, chi_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e_rel = np.asarray(e_rel, float)
    mu = np.asarray(mu, float)
    mu0 = np.asarray(mu0, float)
    k_pos = _k_from_erel(e_rel)
    chi_on_e = _interp(k_pos, k, chi_k)
    with np.errstate(divide="ignore", invalid="ignore"):
        chi_mu = np.where(
            np.isfinite(mu0) & (np.abs(mu0) > 1e-8) & (e_rel > 0),
            (mu - mu0) / mu0,
            chi_on_e,
        )
    chi = np.where(np.isfinite(chi_mu), chi_mu, chi_on_e)
    return k_pos, chi


def stitch_chi(
    k_xanes: np.ndarray,
    chi_xanes: np.ndarray,
    k_path: np.ndarray,
    chi_path: np.ndarray,
    k_out: np.ndarray | None = None,
) -> dict:
    if k_out is None:
        k_out = np.linspace(0.0, K_HI, 501)
    k_out = np.asarray(k_out, float)
    k_x = np.asarray(k_xanes, float)
    chi_x = np.asarray(chi_xanes, float)
    m = k_x >= 0
    chi_f = _interp(k_out, k_x[m], chi_x[m])
    chi_p = _interp(k_out, k_path, chi_path)
    w = smooth_weight(k_out)
    both = np.isfinite(chi_f) & np.isfinite(chi_p)
    only_f = np.isfinite(chi_f) & ~np.isfinite(chi_p)
    only_p = np.isfinite(chi_p) & ~np.isfinite(chi_f)
    chi = np.full_like(k_out, np.nan)
    chi[both] = (1.0 - w[both]) * chi_f[both] + w[both] * chi_p[both]
    chi[only_f] = chi_f[only_f]
    chi[only_p] = chi_p[only_p]
    return {"k": k_out, "chi": chi, "chi_xanes": chi_f, "chi_path": chi_p, "weight": w}


def stitch_spectrum(pred_xanes: dict, chi_path: np.ndarray, k_path: np.ndarray = K_GRID_PATH_0_20) -> dict:
    e_x = np.asarray(pred_xanes["e"], float)
    mu_x = np.asarray(pred_xanes["mu"], float)
    mu0_x = np.asarray(pred_xanes["mu0"], float)
    k_fms, chi_fms = chi_from_mu(e_x, mu_x, mu0_x, pred_xanes["k"], pred_xanes["chi_k"])
    st = stitch_chi(k_fms, chi_fms, k_path, chi_path)

    er = np.linspace(ER_LO, ER_HI, 2501)
    mu_f = _interp(er, e_x, mu_x)
    mu0 = _hold_edges(_interp(er, e_x, mu0_x))
    k_e = _k_from_erel(er)
    w_e = smooth_weight(k_e)
    chi_p_e = _interp(k_e, st["k"], st["chi_path"])

    dmu_f = mu_f - mu0
    dmu_p = mu0 * chi_p_e
    dmu_s = np.full_like(er, np.nan)
    pre = er <= 0
    dmu_s[pre] = np.where(np.isfinite(mu_f[pre]), mu_f[pre] - mu0[pre], np.nan)
    post = er > 0
    have_f = post & np.isfinite(dmu_f)
    have_p = post & np.isfinite(dmu_p)
    both = have_f & have_p
    dmu_s[both] = (1.0 - w_e[both]) * dmu_f[both] + w_e[both] * dmu_p[both]
    dmu_s[have_f & ~have_p] = dmu_f[have_f & ~have_p]
    dmu_s[have_p & ~have_f] = dmu_p[have_p & ~have_f]
    mu_s = mu0 + dmu_s
    mu_s[pre] = mu_f[pre]

    # Vlasenko order: stitch the raw mu first, then flatten once at the
    # calculation E0. The XANES mu is defined through E_GRID[-1]; the held
    # mu0 tail beyond that range must not set the flatten windows.
    finite = np.isfinite(mu_s)
    mu_flat = np.full_like(mu_s, np.nan)
    mu_flat[finite] = make_flat(
        er[finite],
        mu_s[finite],
        e0=0.0,
        fit_emax=float(E_GRID[-1]),
    )
    return {
        "e": er,
        "mu": mu_s,
        "mu_flat": mu_flat,
        "mu_xanes": mu_f,
        "mu0": mu0,
        "k": st["k"],
        "chi": st["chi"],
        "chi_xanes": st["chi_xanes"],
        "chi_path": st["chi_path"],
        "weight": st["weight"],
        "k_xanes_grid": K_GRID_92,
    }
