from __future__ import annotations

import contextlib
import io
import logging
import warnings
from pathlib import Path

import numpy as np
from ase.io import read

from .graph import enumerate_paths, load_structure


@contextlib.contextmanager
def _quiet_mace():
    logger = logging.getLogger()
    level = logger.level
    logger.setLevel(logging.ERROR)
    sink = io.StringIO()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                yield
    finally:
        logger.setLevel(level)


def _reshape_hessian(hessian: np.ndarray, n_atoms: int) -> np.ndarray:
    hessian = np.asarray(hessian, dtype=np.float64)
    n3 = 3 * int(n_atoms)
    if hessian.shape == (n3, n_atoms, 3):
        hessian = hessian.reshape(n3, n3)
    elif hessian.shape == (n_atoms, 3, n_atoms, 3):
        hessian = hessian.reshape(n3, n3)
    if hessian.shape != (n3, n3):
        raise ValueError(f"Hessian shape {hessian.shape} for {n_atoms} atoms")
    return 0.5 * (hessian + hessian.T)


def phonon_covariance(hessian: np.ndarray, masses: np.ndarray, temperature: float = 300.0) -> tuple[np.ndarray, dict]:
    import scipy.constants as const

    hessian = np.asarray(hessian, dtype=np.float64)
    n_atoms = hessian.shape[0] // 3
    masses = np.asarray(masses, dtype=np.float64)
    mass_sqrt = np.sqrt(np.repeat(masses, 3))
    dynamical = (hessian / mass_sqrt[:, None]) / mass_sqrt[None, :]
    eigval, eigvec = np.linalg.eigh(0.5 * (dynamical + dynamical.T))
    threshold = 1e-8 * max(1.0, float(np.max(np.abs(eigval))))
    covariance = np.zeros_like(hessian)
    n_kept = 0
    temperature = float(temperature)
    for mode, lam in enumerate(eigval):
        if abs(float(lam)) < threshold:
            continue
        omega2 = abs(float(lam)) * const.e / (1e-20 * const.atomic_mass)
        if omega2 <= 0.0:
            continue
        omega = np.sqrt(omega2)
        x = const.hbar * omega / (2.0 * const.k * temperature) if temperature > 1e-6 else 0.0
        coth = (1.0 / np.tanh(x)) if 0.0 < x < 100.0 else 1.0
        q2 = (const.hbar / (2.0 * omega) * coth) / (const.atomic_mass * 1e-20)
        vec = eigvec[:, mode] / mass_sqrt
        covariance += np.outer(vec, vec) * q2
        n_kept += 1
    return covariance, {"n_modes": n_kept, "n_atoms": n_atoms, "temperature": temperature}


def path_sigma2(sequence: list[int], coords: np.ndarray, covariance: np.ndarray) -> float:
    coords = np.asarray(coords, dtype=np.float64)
    projector = np.zeros(covariance.shape[0], dtype=np.float64)
    for a, b in zip(sequence[:-1], sequence[1:]):
        vec = coords[b] - coords[a]
        length = float(np.linalg.norm(vec))
        if length < 1e-8:
            continue
        unit = vec / length
        projector[3 * a : 3 * a + 3] -= 0.5 * unit
        projector[3 * b : 3 * b + 3] += 0.5 * unit
    sigma2 = float(projector @ covariance @ projector)
    if not np.isfinite(sigma2) or sigma2 <= 0.0:
        raise RuntimeError(f"Non-positive path sigma2 for sequence {sequence}")
    return sigma2


def _load_atoms(xyz: str | Path):
    atoms = read(str(xyz))
    if "charge" not in atoms.info:
        atoms.info["charge"] = 0
    if "spin" not in atoms.info:
        atoms.info["spin"] = 1
    if "external_field" not in atoms.info:
        atoms.info["external_field"] = [0.0, 0.0, 0.0]
    return atoms


def compute_hessian(xyz: str | Path, device: str = "cpu") -> tuple[np.ndarray, str, np.ndarray]:
    atoms = _load_atoms(xyz)
    periodic = bool(np.any(atoms.pbc))
    with _quiet_mace():
        if periodic:
            from mace.calculators import mace_mp

            model_name = "mace-matpes-pbe-0"
            calc = mace_mp(model=model_name, device=device, default_dtype="float64")
        else:
            from mace.calculators import mace_polar

            model_name = "polar-1-m"
            calc = mace_polar(model=model_name, device=device, default_dtype="float64")
        atoms.calc = calc
        hessian = _reshape_hessian(calc.get_hessian(atoms=atoms), len(atoms))
    return hessian, model_name, atoms.get_masses()


def path_debye_waller(
    xyz: str | Path,
    exafs: dict,
    temperature: float = 300.0,
    device: str = "cpu",
    element: str | None = None,
    absorber_index: int | None = None,
    r_max: float | None = None,
    hessian: np.ndarray | None = None,
) -> dict:
    symbols, coords, abs_idx = load_structure(
        xyz,
        element=element,
        index=absorber_index if absorber_index is not None else exafs.get("absorber_index"),
    )
    r_max = float(exafs.get("r_max", 6.0) if r_max is None else r_max)
    ss_idx, ms_idx = enumerate_paths(coords, abs_idx, r_max=r_max)
    if "ss_idx" in exafs:
        ss_idx = np.asarray(exafs["ss_idx"], dtype=np.int64)
    if "ms_idx" in exafs:
        ms_idx = np.asarray(exafs["ms_idx"], dtype=np.int64).reshape(-1, 2)

    chi_ss = np.asarray(exafs["chi_ss"], dtype=np.float64).copy()
    chi_ms = np.asarray(exafs["chi_ms"], dtype=np.float64).copy()
    if chi_ss.shape[0] != len(ss_idx) or chi_ms.shape[0] != len(ms_idx):
        raise ValueError("Path chi rows do not match the path lists")

    if hessian is None:
        hessian, model_name, masses = compute_hessian(xyz, device=device)
    else:
        from ase.data import atomic_masses, atomic_numbers

        hessian = _reshape_hessian(np.asarray(hessian, dtype=np.float64), len(symbols))
        masses = np.asarray([atomic_masses[atomic_numbers[s]] for s in symbols], dtype=np.float64)
        model_name = "cached"
    covariance, cov_meta = phonon_covariance(hessian, masses, temperature=temperature)
    k = np.asarray(exafs["k"], dtype=np.float64)

    sigma2_ss = np.empty(len(ss_idx), dtype=np.float64)
    for i, scatterer in enumerate(ss_idx):
        sigma2_ss[i] = path_sigma2([abs_idx, int(scatterer), abs_idx], coords, covariance)
        chi_ss[i] *= np.exp(-2.0 * sigma2_ss[i] * k ** 2)

    sigma2_ms = np.empty(len(ms_idx), dtype=np.float64)
    for i, (a, b) in enumerate(ms_idx):
        sigma2_ms[i] = path_sigma2([abs_idx, int(a), int(b), abs_idx], coords, covariance)
        chi_ms[i] *= np.exp(-2.0 * sigma2_ms[i] * k ** 2)

    chi = np.zeros_like(k)
    if len(chi_ss):
        chi += chi_ss.sum(axis=0)
    if len(chi_ms):
        chi += chi_ms.sum(axis=0)

    sigma2 = np.concatenate([sigma2_ss, sigma2_ms]) if len(sigma2_ss) or len(sigma2_ms) else np.zeros(0)
    return {
        "k": k,
        "chi": chi,
        "chi_ss": chi_ss,
        "chi_ms": chi_ms,
        "chi_undamped": np.asarray(exafs["chi"], dtype=np.float64),
        "sigma2_ss": sigma2_ss,
        "sigma2_ms": sigma2_ms,
        "sigma2_median": float(np.median(sigma2)) if len(sigma2) else float("nan"),
        "sigma2_p90": float(np.percentile(sigma2, 90)) if len(sigma2) else float("nan"),
        "temperature": float(temperature),
        "hessian_model": model_name,
        "n_modes": int(cov_meta["n_modes"]),
        "n_ss": int(len(ss_idx)),
        "n_ms": int(len(ms_idx)),
        "absorber_index": int(abs_idx),
        "symbols": symbols,
    }
