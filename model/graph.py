from __future__ import annotations

from pathlib import Path

import ase
import ase.neighborlist
import numpy as np
import torch

from .constants import ATOM_ONEHOT_DIM, PERIODIC


class Graph:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def to(self, device):
        for key, value in list(self.__dict__.items()):
            if torch.is_tensor(value):
                setattr(self, key, value.to(device))
        return self


def read_xyz(path: str | Path) -> tuple[list[str], np.ndarray]:
    lines = Path(path).read_text().splitlines()
    n = int(lines[0].strip())
    atoms, coords = [], []
    for line in lines[2 : 2 + n]:
        parts = line.split()
        atoms.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return atoms, np.asarray(coords, dtype=np.float64)


def atom_features(symbols: list[str]) -> torch.Tensor:
    x = np.zeros((len(symbols), ATOM_ONEHOT_DIM), dtype=np.float32)
    for i, symbol in enumerate(symbols):
        z = PERIODIC[symbol.lower()]
        x[i, z - 1] = 1.0
    return torch.from_numpy(x)


def absorber_index(symbols: list[str], element: str | None = None, index: int | None = None) -> int:
    if index is not None:
        return int(index)
    if element is None:
        raise ValueError("Provide absorber element or index")
    want = element.lower()
    hits = [i for i, s in enumerate(symbols) if s.lower() == want]
    if not hits:
        raise ValueError(f"No atom {element!r} in structure")
    return hits[0]


def _neighbor_lists(coords, cutoff: float, cell, pbc, self_interaction: bool):
    src, dst, shift = ase.neighborlist.primitive_neighbor_list(
        "ijS",
        pbc=pbc,
        cell=cell,
        positions=coords,
        cutoff=float(cutoff),
        self_interaction=self_interaction,
        use_scaled_positions=False,
    )
    if self_interaction:
        bad = (src == dst) & np.all(shift == 0, axis=1)
        keep = ~bad
        src, dst, shift = src[keep], dst[keep], shift[keep]
    return src, dst, shift


def xanes_graph(
    atoms: list[str],
    coords: np.ndarray,
    abs_idx: int,
    cutoff: float = 6.5,
    pbc: bool = False,
    cell: np.ndarray | None = None,
) -> Graph:
    coords = np.asarray(coords, dtype=np.float64)
    if cell is None:
        cell = np.eye(3, dtype=np.float64) * (40.0 if not pbc else 1.0)
    cell = np.asarray(cell, dtype=np.float64)
    pbc_arr = np.array([bool(pbc)] * 3)
    src, dst, shift = _neighbor_lists(coords, cutoff, cell, pbc_arr, self_interaction=True)
    element = atoms[abs_idx]
    return Graph(
        pos=torch.tensor(coords, dtype=torch.float32),
        x=atom_features(atoms),
        lattice=torch.tensor(cell, dtype=torch.float32).unsqueeze(0),
        edge_index=torch.stack(
            [torch.from_numpy(np.asarray(src)).long(), torch.from_numpy(np.asarray(dst)).long()],
            0,
        ),
        edge_shift=torch.tensor(np.asarray(shift), dtype=torch.float32),
        pbc=torch.tensor(pbc_arr.astype(np.int64)),
        absorber_index=torch.tensor(int(abs_idx), dtype=torch.long),
        absorber_z=torch.tensor(PERIODIC[element.lower()], dtype=torch.long),
    )


def enumerate_paths(
    coords: np.ndarray,
    abs_idx: int,
    r_max: float = 6.0,
    r_path: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    coords = np.asarray(coords, dtype=np.float64)
    rel = coords - coords[abs_idx]
    dist = np.linalg.norm(rel, axis=1)
    ss = [j for j in range(len(coords)) if j != abs_idx and dist[j] <= r_max]
    ms = []
    for a in ss:
        for b in ss:
            if a == b:
                continue
            dab = float(np.linalg.norm(coords[a] - coords[b]))
            if dab > r_max or dab < 0.4:
                continue
            half = 0.5 * (dist[a] + dab + dist[b])
            if half <= r_path:
                ms.append((a, b))
    ss_idx = np.asarray(ss, dtype=np.int64)
    ms_idx = np.asarray(ms, dtype=np.int64).reshape(-1, 2) if ms else np.zeros((0, 2), dtype=np.int64)
    return ss_idx, ms_idx


def exafs_graph(
    atoms: list[str],
    coords: np.ndarray,
    abs_idx: int,
    ss_idx: np.ndarray,
    ms_idx: np.ndarray,
    r_max: float = 6.0,
) -> Graph:
    coords = np.asarray(coords, dtype=np.float64)
    cell = np.eye(3, dtype=np.float64) * 40.0
    pbc_arr = np.array([False, False, False])
    src, dst, shift = _neighbor_lists(coords, r_max, cell, pbc_arr, self_interaction=False)
    element = atoms[abs_idx]
    return Graph(
        pos=torch.tensor(coords, dtype=torch.float32),
        x=atom_features(atoms),
        lattice=torch.eye(3, dtype=torch.float32).unsqueeze(0),
        edge_index=torch.tensor(np.stack([src, dst]), dtype=torch.long),
        edge_shift=torch.tensor(np.asarray(shift), dtype=torch.float32),
        absorber_index=torch.tensor(int(abs_idx), dtype=torch.long),
        absorber_z=torch.tensor(PERIODIC[element.lower()], dtype=torch.long),
        ss_idx=torch.tensor(np.asarray(ss_idx).reshape(-1), dtype=torch.long),
        ms_idx=torch.tensor(np.asarray(ms_idx).reshape(-1, 2), dtype=torch.long),
    )


def load_structure(path: str | Path, element: str | None = None, index: int | None = None):
    atoms, coords = read_xyz(path)
    abs_idx = absorber_index(atoms, element=element, index=index)
    return atoms, coords, abs_idx
