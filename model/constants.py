from __future__ import annotations

import numpy as np

PERIODIC = {
    "h": 1, "he": 2, "li": 3, "be": 4, "b": 5, "c": 6, "n": 7, "o": 8, "f": 9, "ne": 10,
    "na": 11, "mg": 12, "al": 13, "si": 14, "p": 15, "s": 16, "cl": 17, "ar": 18,
    "k": 19, "ca": 20, "sc": 21, "ti": 22, "v": 23, "cr": 24, "mn": 25, "fe": 26,
    "co": 27, "ni": 28, "cu": 29, "zn": 30, "ga": 31, "ge": 32, "as": 33, "se": 34,
    "br": 35, "kr": 36, "rb": 37, "sr": 38, "y": 39, "zr": 40, "nb": 41, "mo": 42,
    "tc": 43, "ru": 44, "rh": 45, "pd": 46, "ag": 47, "cd": 48, "in": 49, "sn": 50,
    "sb": 51, "te": 52, "i": 53, "xe": 54, "cs": 55, "ba": 56, "la": 57, "ce": 58,
    "pr": 59, "nd": 60, "pm": 61, "sm": 62, "eu": 63, "gd": 64, "tb": 65, "dy": 66,
    "ho": 67, "er": 68, "tm": 69, "yb": 70, "lu": 71, "hf": 72, "ta": 73, "w": 74,
    "re": 75, "os": 76, "ir": 77, "pt": 78, "au": 79, "hg": 80, "tl": 81, "pb": 82,
    "bi": 83, "po": 84, "at": 85, "rn": 86, "fr": 87, "ra": 88, "ac": 89, "th": 90,
    "pa": 91, "u": 92, "np": 93, "pu": 94, "am": 95, "cm": 96, "bk": 97, "cf": 98,
}

Z_MAX = max(PERIODIC.values())
ATOM_ONEHOT_DIM = Z_MAX

K_GRID_92 = np.array(
    [
        -2.4, -2.2, -2.0, -1.8, -1.6, -1.4, -1.2, -1.0, -0.887, -0.627, -0.0, 0.627,
        0.887, 1.087, 1.255, 1.403, 1.537, 1.66, 1.775, 1.882, 1.9, 2.0, 2.1, 2.2,
        2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7,
        3.8, 3.9, 4.0, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5.0, 5.1, 5.2,
        5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 6.0, 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7,
        6.8, 6.9, 7.0, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9, 8.0, 8.1, 8.2,
        8.3, 8.4, 8.5, 8.6, 8.7, 8.8, 8.9, 9.0,
    ],
    dtype=np.float64,
)

K_GRID_PATH_0_20 = np.arange(0.0, 20.0 + 1e-9, 0.1, dtype=np.float64)

K_ADJ_SHIFT = 3.5
K_ADJ_DIV_FLOOR = 4.0


def _as_3bool(pbc) -> np.ndarray:
    pbc = np.asarray(pbc, dtype=bool)
    if pbc.shape == ():
        return np.array([bool(pbc)] * 3, dtype=bool)
    if pbc.shape == (3,):
        return pbc
    raise ValueError(f"pbc must be bool or length-3, got shape {pbc.shape}")


def _ensure_cell(cell) -> np.ndarray:
    if cell is None:
        return np.eye(3, dtype=float)
    cell = np.asarray(cell, dtype=float)
    if cell.shape != (3, 3):
        raise ValueError(f"cell must be (3,3), got {cell.shape}")
    if (not np.isfinite(cell).all()) or (np.linalg.norm(cell) == 0.0):
        return np.eye(3, dtype=float)
    return cell
