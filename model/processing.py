from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import splev, splrep

from .constants import K_GRID_92

K_TO_E = 0.512317
E_GRID = np.linspace(-30.0, 320.0, 351)

K_EDGE_EV = {
    "Ti": 4966, "V": 5465, "Cr": 5989, "Mn": 6539, "Fe": 7112, "Co": 7709,
    "Ni": 8333, "Cu": 8979, "Zn": 9659, "Zr": 17998, "Nb": 18986, "Mo": 20000,
    "Ru": 22117, "Rh": 23220, "Pd": 24350, "Ag": 25514,
}


def k_from_erel(e_rel: np.ndarray) -> np.ndarray:
    e_rel = np.asarray(e_rel, float)
    return np.sign(e_rel) * K_TO_E * np.sqrt(np.maximum(np.abs(e_rel), 0.0))


def erel_from_k(k: np.ndarray) -> np.ndarray:
    k = np.asarray(k, float)
    return np.sign(k) * (np.abs(k) / K_TO_E) ** 2


def fill_nans(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = np.asarray(y, float).copy()
    ok = np.isfinite(y)
    if ok.any() and (~ok).any():
        y[~ok] = np.interp(x[~ok], x[ok], y[ok])
    return y


def load_xy(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) < 2:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    if len(rows) < 5:
        raise ValueError(f"Could not read a spectrum from {path}")
    arr = np.asarray(rows, float)
    order = np.argsort(arr[:, 0])
    return arr[order, 0], arr[order, 1]


def estimate_e0(energy: np.ndarray, mu: np.ndarray, element: str | None = None) -> float:
    """Mid-edge E0 on the rising edge."""
    energy = np.asarray(energy, float)
    mu = np.asarray(mu, float)
    order = np.argsort(energy)
    energy, mu = energy[order], mu[order]
    smooth = np.convolve(mu, np.ones(5) / 5.0, mode="same") if len(mu) >= 5 else mu
    if element and element in K_EDGE_EV:
        e_ref = float(K_EDGE_EV[element])
        window = (energy >= e_ref - 40.0) & (energy <= e_ref + 60.0)
    else:
        window = np.ones_like(energy, dtype=bool)
    if int(window.sum()) < 8:
        window = np.ones_like(energy, dtype=bool)
    e = energy[window]
    y = smooth[window]
    dy = np.gradient(y, e)
    y0 = float(np.percentile(y[: max(3, len(y) // 5)], 50))
    if element and element in K_EDGE_EV:
        post = e >= float(K_EDGE_EV[element]) + 40.0
    else:
        post = np.zeros_like(e, dtype=bool)
    if int(post.sum()) >= 5:
        y1 = float(np.median(y[post]))
    else:
        y1 = float(np.percentile(y[-max(3, len(y) // 5) :], 50))
    lo = y0 + 0.20 * (y1 - y0)
    hi = y0 + 0.55 * (y1 - y0)
    band = (y >= lo) & (y <= hi)
    if int(band.sum()) < 3:
        band = np.ones_like(y, dtype=bool)
    return float(e[band][int(np.argmax(dy[band]))])


def _polyfit(x, y, deg):
    coeff = np.polyfit(x, y, deg)
    return coeff


_FLAT_PRE2_CAP = -22.0


def _larch_windows(e_rel: np.ndarray) -> dict:
    energy = np.asarray(e_rel, float)
    ie0 = int(np.argmin(np.abs(energy)))
    if ie0 > 20:
        pre1 = 5.0 * round(float(energy[1]) / 5.0)
    else:
        pre1 = 2.0 * round(float(energy[1]) / 2.0)
    pre1 = max(pre1, float(energy.min()))
    pre2 = 5.0 * round(pre1 / 15.0)
    if pre1 > pre2:
        pre1, pre2 = pre2, pre1
    norm2 = 5.0 * round(float(energy.max()) / 5.0)
    norm2 = min(norm2, float(energy.max()))
    norm1 = min(25.0, 5.0 * round(norm2 / 15.0))
    if norm1 > norm2 + 5:
        norm1, norm2 = norm2, norm1
    norm1 = min(norm1, norm2 - 10.0)
    nnorm = 2
    if norm2 - norm1 < 350:
        nnorm = 1
    if norm2 - norm1 < 50:
        nnorm = 0
    if pre2 > _FLAT_PRE2_CAP:
        pre2 = float(_FLAT_PRE2_CAP)
        e_min = float(energy.min())
        if pre1 >= pre2 - 2.0:
            pre1 = min(pre1, pre2 - 5.0)
        pre1 = max(pre1, e_min)
        if pre1 >= pre2:
            pre1 = e_min
            pre2 = min(float(_FLAT_PRE2_CAP), e_min + max(5.0, 0.3 * (0.0 - e_min)))
    return {
        "pre1": float(pre1),
        "pre2": float(pre2),
        "norm1": float(norm1),
        "norm2": float(norm2),
        "nnorm": int(nnorm),
        "ie0": ie0,
    }


def _index_of_at_or_below(energy: np.ndarray, value: float) -> int:
    if value < float(energy.min()):
        return 0
    return int(np.where(energy <= value)[0].max())


def make_flat(
    energy: np.ndarray,
    mu: np.ndarray,
    e0: float = 0.0,
    fit_emax: float | None = None,
) -> np.ndarray:
    energy = np.asarray(energy, float)
    mu = np.asarray(mu, float)
    e_rel = energy - float(e0)
    order = np.argsort(e_rel)
    e_rel = e_rel[order]
    mu = mu[order]
    if fit_emax is None:
        e_fit, mu_fit = e_rel, mu
    else:
        fit = e_rel <= float(fit_emax)
        if int(fit.sum()) < 8:
            e_fit, mu_fit = e_rel, mu
        else:
            e_fit, mu_fit = e_rel[fit], mu[fit]
    win = _larch_windows(e_fit)
    p1 = _index_of_at_or_below(e_fit, win["pre1"])
    p2 = int(np.argmin(np.abs(e_fit - win["pre2"])))
    if p2 - p1 < 2:
        p2 = min(len(e_fit), p1 + 2)
    n1 = _index_of_at_or_below(e_fit, win["norm1"])
    n2 = int(np.argmin(np.abs(e_fit - win["norm2"])))
    if n2 - n1 < 2:
        n2 = min(len(e_fit), n1 + 2)
    ie0_fit = int(win["ie0"])
    nnorm = max(0, min(int(win["nnorm"]), 5))

    pre_c = _polyfit(e_fit[p1:p2], mu_fit[p1:p2], 1)
    pre_edge_fit = np.polyval(pre_c, e_fit)
    post_c = _polyfit(e_fit[n1:n2], (mu_fit - pre_edge_fit)[n1:n2], nnorm)
    post_edge_fit = pre_edge_fit + np.polyval(post_c, e_fit)
    edge_step = max(abs(float(post_edge_fit[ie0_fit] - pre_edge_fit[ie0_fit])), 1e-6)

    pre_edge = np.polyval(pre_c, e_rel)
    norm = (mu - pre_edge) / edge_step
    norm_fit = (mu_fit - pre_edge_fit) / edge_step
    flat_deg = min(2, nnorm)
    flat_c = _polyfit(e_fit[n1:n2], norm_fit[n1:n2], flat_deg)
    ie0 = int(np.argmin(np.abs(e_rel)))
    flat_diff = np.polyval(flat_c, e_rel)
    flat = norm - (flat_diff - float(np.polyval(flat_c, e_rel[ie0])))
    flat[:ie0] = norm[:ie0]
    out = np.empty_like(flat)
    out[order] = flat
    return out


def flatten_mu(energy: np.ndarray, mu: np.ndarray, e0: float | None = None) -> tuple[np.ndarray, float]:
    energy = np.asarray(energy, float)
    mu = np.asarray(mu, float)
    if e0 is None:
        e0 = estimate_e0(energy, mu)
    e0 = float(e0)
    return make_flat(energy, mu, e0=e0), e0


def interp_to_egrid(energy_rel: np.ndarray, mu: np.ndarray, e_grid: np.ndarray = E_GRID) -> np.ndarray:
    y = np.interp(e_grid, energy_rel, mu, left=np.nan, right=np.nan)
    return fill_nans(y, e_grid)


def mu_k_to_e(mu_k: np.ndarray, k: np.ndarray = K_GRID_92, e_grid: np.ndarray = E_GRID) -> np.ndarray:
    er = erel_from_k(k)
    order = np.argsort(er)
    y = np.interp(e_grid, er[order], np.asarray(mu_k, float)[order], left=np.nan, right=np.nan)
    return fill_nans(y, e_grid)


def _e0_logistic(e_grid: np.ndarray, mu: np.ndarray) -> float | None:
    from scipy.optimize import curve_fit

    e = np.asarray(e_grid, float)
    y = np.asarray(mu, float)
    m = (e >= -30.0) & (e <= 80.0) & np.isfinite(y)
    if int(m.sum()) < 20:
        return None
    ee, yy = e[m], y[m]

    def _logistic(x, a, x0, b, c):
        return b / (1.0 + np.exp(-a * (x - x0))) + c

    c0 = float(np.median(yy[: max(5, len(yy) // 12)]))
    b0 = float(np.median(yy[-max(8, len(yy) // 10) :])) - c0
    if abs(b0) < 1e-4:
        return None
    x00 = float(ee[int(np.argmax(np.gradient(yy, ee)))])
    try:
        pars, _ = curve_fit(
            _logistic,
            ee,
            yy,
            p0=[0.4, x00, abs(b0), c0],
            maxfev=8000,
            bounds=(
                [0.02, -30.0, 0.05 * abs(b0), -np.inf],
                [12.0, 80.0, 8.0 * abs(b0) + 1.0, np.inf],
            ),
        )
    except Exception:
        return None
    x0 = float(pars[1])
    if not (-28.0 <= x0 <= 75.0):
        return None
    return x0


def estimate_e0_rel(e_grid: np.ndarray, mu: np.ndarray) -> float:
    e = np.asarray(e_grid, float)
    y = np.asarray(mu, float)
    e0 = _e0_logistic(e, y)
    if e0 is not None:
        return e0
    m = (e >= -20.0) & (e <= 50.0) & np.isfinite(y)
    if int(m.sum()) < 8:
        m = np.isfinite(y)
    ee, yy = e[m], y[m]
    if len(yy) >= 5:
        yy = np.convolve(yy, np.ones(5) / 5.0, mode="same")
    dy = np.gradient(yy, ee)
    y0 = float(np.percentile(yy[: max(3, len(yy) // 10)], 50))
    post = ee >= 40.0
    y1 = float(np.median(yy[post])) if int(post.sum()) >= 3 else float(np.percentile(yy[-max(3, len(yy) // 10) :], 50))
    band = (yy >= y0 + 0.25 * (y1 - y0)) & (yy <= y0 + 0.55 * (y1 - y0))
    if int(band.sum()) < 3:
        band = np.ones_like(yy, dtype=bool)
    return float(ee[band][int(np.argmax(dy[band]))])


def shift_mu(e_grid: np.ndarray, mu: np.ndarray, delta: float) -> np.ndarray:
    e_grid = np.asarray(e_grid, float)
    mu = np.asarray(mu, float)
    # Positive delta moves spectral features to higher energy.
    out = np.interp(e_grid - float(delta), e_grid, mu, left=np.nan, right=np.nan)
    return fill_nans(out, e_grid)


def center_mu(e_grid: np.ndarray, mu: np.ndarray) -> tuple[np.ndarray, float]:
    e0 = estimate_e0_rel(e_grid, mu)
    return shift_mu(e_grid, mu, -e0), float(e0)


def align_delta_e(
    e_grid: np.ndarray,
    mu_ref: np.ndarray,
    mu_mov: np.ndarray,
    d_max: float = 40.0,
    n_grid: int = 801,
    win: tuple[float, float] = (-15.0, 80.0),
) -> float:
    e = np.asarray(e_grid, float)
    ref = np.asarray(mu_ref, float)
    mov = np.asarray(mu_mov, float)
    d0 = float(np.clip(estimate_e0_rel(e, ref) - estimate_e0_rel(e, mov), -d_max, d_max))
    mask = (e >= win[0]) & (e <= win[1]) & np.isfinite(ref)
    if int(mask.sum()) < 10:
        return d0
    dref = np.gradient(ref, e)
    best_d, best = d0, -np.inf
    for delta in np.linspace(-d_max, d_max, n_grid):
        shifted = shift_mu(e, mov, float(delta))
        dmov = np.gradient(shifted, e)
        a = dref[mask]
        b = dmov[mask]
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            score = -np.inf
        else:
            score = float(np.corrcoef(a, b)[0, 1])
        if score > best:
            best, best_d = score, float(delta)
    return best_d


def flatten_on_egrid(mu_e: np.ndarray, e_grid: np.ndarray = E_GRID) -> np.ndarray:
    return make_flat(np.asarray(e_grid, float), np.asarray(mu_e, float), e0=0.0)


def bkg_blend_hi_k(
    energy: np.ndarray,
    mu: np.ndarray,
    bkg: np.ndarray,
    dk: float = 1.0,
) -> np.ndarray:
    """Blend the AUTOBK background into mu over the last dk of the k range."""
    energy = np.asarray(energy, float)
    mu = np.asarray(mu, float)
    bkg = np.asarray(bkg, float).copy()
    k = np.zeros_like(energy)
    pos = energy > 0.0
    k[pos] = np.sqrt(energy[pos] / 3.81)
    k_hi = float(np.nanmax(k)) if np.isfinite(k).any() else 0.0
    if k_hi <= float(dk) or float(dk) <= 0.0:
        return bkg
    weight = np.clip((k - (k_hi - float(dk))) / float(dk), 0.0, 1.0)
    weight = weight * weight * (3.0 - 2.0 * weight)
    return (1.0 - weight) * bkg + weight * mu


def autobk_chi(
    energy: np.ndarray,
    mu: np.ndarray,
    rbkg: float = 1.0,
    kweight: float = 1.0,
    dk: float = 0.1,
    nfft: int = 2048,
    kstep: float = 0.05,
    nclamp: int = 3,
    clamp_hi: float = 10.0,
    apply_floor: bool = True,
    blend_hi_k: float = 0.0,
) -> np.ndarray:
    energy = np.asarray(energy, float)
    mu = np.asarray(mu, float)
    ie0 = int(np.argmin(np.abs(energy)))
    k_raw = k_from_erel(energy[ie0:])
    kmax = float(np.max(k_raw))
    kmin = 0.0
    k_out = kstep * np.arange(int(1.01 + kmax / kstep), dtype=np.float64)
    e_kmax = float(erel_from_k(np.array([kmax]))[0])
    iemax = min(len(energy), 2 + int(np.searchsorted(energy, e_kmax))) - 1
    k_fit = k_raw[: iemax - ie0 + 1]
    mu_fit = mu[ie0 : iemax + 1]
    rgrid = np.pi / (kstep * nfft)
    rbkg_use = max(float(rbkg), 2.0 * rgrid)
    nspl = max(5, min(128, 1 + int(2.0 * rbkg_use * (kmax - kmin) / np.pi)))
    irbkg = int(1 + (nspl - 1) * np.pi / (2.0 * rgrid * (kmax - kmin)))
    spl_k = np.array(
        [k_fit[int(np.argmin(np.abs(k_fit - (kmin + i * (kmax - kmin) / (nspl - 1)))))] for i in range(nspl)],
        dtype=np.float64,
    )
    knots, coefs0, order = splrep(spl_k, np.ones(nspl), k=3)
    ncoefs = len(coefs0)
    phi = np.zeros((len(k_fit), nspl), dtype=np.float64)
    for i in range(nspl):
        coef = np.zeros(ncoefs, dtype=np.float64)
        coef[i] = 1.0
        if i == nspl - 1:
            coef[nspl:] = 1.0
        phi[:, i] = splev(k_fit, [knots, coef, order])

    win = np.ones_like(k_out)
    if dk > 0:
        lo = k_out < kmin + dk
        hi = k_out > kmax - dk
        win[lo] = 0.5 * (1.0 - np.cos(np.pi * (k_out[lo] - kmin) / dk))
        win[hi] = 0.5 * (1.0 - np.cos(np.pi * (kmax - k_out[hi]) / dk))
    ftwin = (k_out ** float(kweight)) * win
    ft_scale = float(kstep) / np.sqrt(np.pi)

    def low_r(y_k):
        buf = np.zeros(nfft, dtype=np.float64)
        n = min(len(y_k), nfft)
        buf[:n] = np.asarray(y_k[:n], float) * ftwin[:n]
        ft = np.fft.fft(buf)[:irbkg] * ft_scale
        return np.concatenate([ft.real, ft.imag])

    mu_k = np.interp(k_out, k_fit, mu_fit)
    phi_k = np.column_stack([np.interp(k_out, k_fit, phi[:, i]) for i in range(nspl)])
    design = np.column_stack([low_r(phi_k[:, i]) for i in range(nspl)])
    rhs = low_r(mu_k)
    if nclamp > 0 and float(clamp_hi) != 0.0:
        weight = abs(float(clamp_hi))
        design = np.vstack([design, weight * phi_k[-nclamp:]])
        rhs = np.concatenate([rhs, weight * mu_k[-nclamp:]])
    coef, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    bkg = mu.copy()
    bkg[ie0 : iemax + 1] = phi @ coef
    if apply_floor:
        bkg = bkg_floor(energy, mu, bkg)
    if float(blend_hi_k) > 0.0:
        bkg = bkg_blend_hi_k(energy, mu, bkg, dk=float(blend_hi_k))
    return mu - bkg


def bkg_floor(
    energy: np.ndarray,
    mu: np.ndarray,
    bkg: np.ndarray,
    flat_hi: float = -20.0,
    blend: tuple[float, float] = (-3.0, 3.0),
) -> np.ndarray:
    """Hold the AUTOBK background at the pre-edge level and blend across the edge."""
    energy = np.asarray(energy, float)
    mu = np.asarray(mu, float)
    b_post = np.asarray(bkg, float).copy()
    pre = energy <= flat_hi
    if int(pre.sum()) < 3:
        pre = energy <= -15.0
    floor = float(np.median(mu[pre])) if pre.any() else float(mu[0])
    floor = max(floor, 0.0)
    pos = energy >= 0.0
    if pos.any():
        b0 = max(float(b_post[pos][0]), floor)
        b_post[energy < 0.0] = b0
    b_post = np.maximum(b_post, 0.0)
    lo, hi = blend
    weight = np.zeros_like(energy)
    mid = (energy >= lo) & (energy <= hi)
    weight[energy > hi] = 1.0
    if mid.any():
        weight[mid] = 0.5 * (1.0 - np.cos(np.pi * (energy[mid] - lo) / (hi - lo)))
    out = (1.0 - weight) * floor + weight * b_post
    out = np.maximum(out, 0.0)
    out[pre] = floor
    return out


def prepare_experiment(energy: np.ndarray, mu: np.ndarray, element: str) -> dict:
    """Flatten once on the measured grid, then center the relative-energy spectrum.

    The plotted experiment stays on the native points. Alignment and AUTOBK use
    that native curve sampled onto E_GRID.
    """
    energy = np.asarray(energy, float)
    mu = np.asarray(mu, float)
    e0 = estimate_e0(energy, mu, element=element)
    flat, _ = flatten_mu(energy, mu, e0=e0)
    e_rel = energy - float(e0)
    mu_grid = interp_to_egrid(e_rel, flat)
    _, e0_center = center_mu(E_GRID, mu_grid)
    e_native = e_rel - float(e0_center)
    mu_e = fill_nans(np.interp(E_GRID, e_native, flat), E_GRID)
    return {
        "e0": float(e0),
        "e0_center": float(e0_center),
        "e_native": np.asarray(e_native, float),
        "mu_native": np.asarray(flat, float),
        "mu_e": np.asarray(mu_e, float),
    }


def chi_k2_native(
    e_native: np.ndarray,
    mu_native: np.ndarray,
    kmax: float = 9.0,
    e_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """AUTOBK chi on a uniform relative grid, sampled at the native k points."""
    e_native = np.asarray(e_native, float)
    mu_native = np.asarray(mu_native, float)
    # The Fe(terpy) comparison extracts chi on E_GRID, which ends at k = 9.
    # A longer AUTOBK grid changes the background spline and the chi below k = 9.
    if e_grid is None:
        e_grid = E_GRID
    e_grid = np.asarray(e_grid, float)
    mu_e = fill_nans(np.interp(e_grid, e_native, mu_native), e_grid)
    chi_e = autobk_chi(e_grid, mu_e)
    keep = np.isfinite(e_native) & np.isfinite(mu_native) & (e_native > 0.5)
    e_pos = e_native[keep]
    k = k_from_erel(e_pos)
    use = (k > 0.0) & (k <= float(kmax)) & (e_pos <= float(e_grid[-1]))
    e_pos, k = e_pos[use], k[use]
    chi = np.interp(e_pos, e_grid, chi_e)
    order = np.argsort(k)
    return k[order], chi[order] * (k[order] ** 2)


def chi_k2_from_flat(mu_flat: np.ndarray, e_grid: np.ndarray = E_GRID, k_grid: np.ndarray = K_GRID_92):
    e_grid = np.asarray(e_grid, float)
    mu_flat = np.asarray(mu_flat, float)
    chi_e = autobk_chi(e_grid, mu_flat)
    er = erel_from_k(k_grid)
    chi = np.interp(er, e_grid, chi_e, left=np.nan, right=np.nan)
    chi = fill_nans(chi, er)
    k = np.asarray(k_grid, float)
    return chi * (k ** 2), chi


def mae(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.abs(a[ok] - b[ok]))) if int(ok.sum()) else float("nan")


def r_factor(pred, ref) -> float:
    a = np.asarray(pred, float)
    b = np.asarray(ref, float)
    ok = np.isfinite(a) & np.isfinite(b)
    den = float(np.sum(np.abs(b[ok])))
    if int(ok.sum()) < 3 or den < 1e-12:
        return float("nan")
    return float(np.sum(np.abs(a[ok] - b[ok])) / den)


def as_tensor(x, device):
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def _index_of(array, value):
    array = np.asarray(array, float)
    if value < float(np.min(array)):
        return 0
    return int(np.where(array <= value)[0].max())


def _index_nearest(array, value):
    return int(np.abs(np.asarray(array, float) - float(value)).argmin())


def _larch_flat(energy, mu, e0):
    energy = np.asarray(energy, float)
    mu = np.asarray(mu, float)
    ie0 = _index_nearest(energy, e0)
    e0 = float(energy[ie0])
    if ie0 > 20:
        pre1 = 5.0 * round((float(energy[1]) - e0) / 5.0)
    else:
        pre1 = 2.0 * round((float(energy[1]) - e0) / 2.0)
    pre1 = max(pre1, float(energy.min()) - e0)
    pre2 = 5.0 * round(pre1 / 15.0)
    if pre1 > pre2:
        pre1, pre2 = pre2, pre1
    norm2 = 5.0 * round((float(energy.max()) - e0) / 5.0)
    norm2 = min(norm2, float(energy.max()) - e0)
    norm1 = min(25.0, 5.0 * round(norm2 / 15.0))
    if norm1 > norm2 + 5:
        norm1, norm2 = norm2, norm1
    norm1 = min(norm1, norm2 - 10.0)
    nnorm = 2
    if norm2 - norm1 < 350:
        nnorm = 1
    if norm2 - norm1 < 50:
        nnorm = 0

    p1 = _index_of(energy, pre1 + e0)
    p2 = _index_nearest(energy, pre2 + e0)
    if p2 - p1 < 2:
        p2 = min(len(energy), p1 + 2)
    pre_edge = np.polyval(np.polyfit(energy[p1:p2], mu[p1:p2], 1), energy)

    n1 = _index_of(energy, norm1 + e0)
    n2 = _index_nearest(energy, norm2 + e0)
    if n2 - n1 < 2:
        n2 = min(len(energy), n1 + 2)
    if n2 - n1 < 2:
        n1 = n1 - 2
    post_edge = pre_edge + np.polyval(np.polyfit(energy[n1:n2], (mu - pre_edge)[n1:n2], nnorm), energy)
    edge_step = max(abs(float(post_edge[ie0] - pre_edge[ie0])), 1e-12)
    norm = (mu - pre_edge) / edge_step
    flat = norm.copy()
    if n2 - n1 > 4:
        flat_diff = np.polyval(np.polyfit(energy[n1:n2], norm[n1:n2], min(2, nnorm)), energy)
        flat = norm - (flat_diff - float(flat_diff[ie0]))
        flat[:ie0] = norm[:ie0]
    return flat


def _smooth_baseline(er, mu, win_eV=80.0):
    er = np.asarray(er, float)
    mu = np.asarray(mu, float)
    mask = np.isfinite(er) & np.isfinite(mu)
    out = np.full_like(mu, np.nan, dtype=float)
    x, y = er[mask], mu[mask]
    order = np.argsort(x)
    x, y = x[order], y[order]
    de = 0.5
    grid = np.arange(float(x[0]), float(x[-1]) + 0.5 * de, de)
    yg = np.interp(grid, x, y)
    n = max(5, int(round(win_eV / de)))
    if n % 2 == 0:
        n += 1
    kernel = np.ones(n, dtype=float) / n
    pad = n // 2
    base = np.convolve(np.pad(yg, pad, mode="edge"), kernel, mode="valid")
    out[mask] = np.interp(er[mask], grid, base)
    return out


def flat_mu(er, mu, e0):
    """Normalize mu(E) and set the post-edge baseline to 1."""
    er = np.asarray(er, float)
    mu = np.asarray(mu, float)
    flat = _larch_flat(er + float(e0), mu, e0)
    mask = np.isfinite(er) & np.isfinite(flat) & (er >= 50.0)
    coef = np.polyfit(er[mask], flat[mask], 3)
    trend = np.polyval(coef, er)
    weight = np.clip((er - 50.0) / 30.0, 0.0, 1.0)
    out = flat - weight * (trend - 1.0)
    base = _smooth_baseline(er, out, win_eV=80.0)
    post = (er >= 50.0) & np.isfinite(out) & np.isfinite(base) & (np.abs(base) > 0.2)
    out = out.copy()
    out[post] = out[post] / base[post]
    hi = np.isfinite(er) & np.isfinite(out) & (er >= max(150.0, np.nanpercentile(er[mask], 70)))
    med = float(np.nanmedian(out[hi]))
    out[er >= 50.0] = out[er >= 50.0] / med
    return out

