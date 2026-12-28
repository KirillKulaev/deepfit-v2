from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .constants import K_GRID_PATH_0_20
from .graph import enumerate_paths, exafs_graph, load_structure
from .model_mace_paths import MacePathNet
from .xanes import WEIGHTS, default_device


def load_exafs(edge: str = "K", device: str | None = None):
    device = device or default_device()
    edge = edge.upper()
    ck = torch.load(WEIGHTS / f"exafs_{edge.lower()}.pt", map_location=device, weights_only=False)
    args = ck.get("args") or {}
    model = MacePathNet(
        out_dim=len(K_GRID_PATH_0_20),
        r_max=float(args.get("r_max", 6.0)),
        hidden_mul=int(args.get("hidden_mul", 16)),
        num_interactions=int(args.get("num_layers", 3)),
        correlation=int(args.get("correlation", 3)),
        radial_MLP=tuple(args.get("radial_mlp", [32, 32, 32])),
        phi_mul=int(args.get("phi_mul", 12)),
        phi_lmax=int(args.get("phi_lmax", 2)),
        path_form=str(args.get("path_form", "sincos")),
        ss_form=str(args.get("ss_form", ck.get("ss_form", "legs2"))),
        ss_inv_mul=int(args.get("ss_inv_mul", ck.get("ss_inv_mul", 32))),
        ms_form=str(args.get("ms_form", ck.get("ms_form", "legs3_gate"))),
        ms_inv_mul=int(args.get("ms_inv_mul", ck.get("ms_inv_mul", 32))),
        k_grid=K_GRID_PATH_0_20,
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, device


def _k2_to_chi(k: np.ndarray, k2chi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(k2chi, dtype=np.float64)
    mask = np.asarray(k, float) > 1e-8
    out[..., mask] = np.asarray(k2chi, float)[..., mask] / (np.asarray(k, float)[mask] ** 2)
    return out


@torch.no_grad()
def predict_exafs(
    xyz: str | Path,
    element: str,
    edge: str = "K",
    model=None,
    device: str | None = None,
    absorber_index: int | None = None,
    r_max: float = 6.0,
) -> dict:
    if model is None:
        model, device = load_exafs(edge=edge, device=device)
    else:
        device = device or next(model.parameters()).device
    atoms, coords, abs_idx = load_structure(xyz, element=element, index=absorber_index)
    ss_idx, ms_idx = enumerate_paths(coords, abs_idx, r_max=r_max)
    graph = exafs_graph(atoms, coords, abs_idx, ss_idx, ms_idx, r_max=r_max).to(device)
    if not torch.is_tensor(graph.x):
        graph.x = torch.as_tensor(graph.x, dtype=torch.float32, device=device)
    out = model.forward_paths(graph, graph.ss_idx, graph.ms_idx, n_graphs=1)
    k = np.asarray(K_GRID_PATH_0_20, float)
    chi_ss = _k2_to_chi(k, out["chi_ss"].detach().cpu().numpy()) if out["chi_ss"].numel() else np.zeros((0, len(k)))
    chi_ms = _k2_to_chi(k, out["chi_ms"].detach().cpu().numpy()) if out["chi_ms"].numel() else np.zeros((0, len(k)))
    chi = _k2_to_chi(k, out["chi_tot"].detach().cpu().numpy().reshape(-1))
    return {
        "k": k,
        "chi": chi,
        "chi_ss": chi_ss,
        "chi_ms": chi_ms,
        "ss_idx": np.asarray(ss_idx, dtype=np.int64),
        "ms_idx": np.asarray(ms_idx, dtype=np.int64).reshape(-1, 2),
        "n_ss": int(len(ss_idx)),
        "n_ms": int(len(ms_idx)),
        "r_max": float(r_max),
        "edge": edge.upper(),
        "absorber_index": abs_idx,
    }
