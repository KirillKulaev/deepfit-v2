from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .constants import ATOM_ONEHOT_DIM, K_ADJ_DIV_FLOOR, K_ADJ_SHIFT, K_GRID_92
from .graph import load_structure, xanes_graph
from .model import Net
from .processing import (
    E_GRID,
    align_delta_e,
    center_mu,
    flatten_on_egrid,
    mu_k_to_e,
    shift_mu,
)

WEIGHTS = Path(__file__).resolve().parent / "weights"
EDGES = ("K", "L1", "L2", "L3")


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _ckpt_path(edge: str, stage: str) -> Path:
    edge = edge.upper()
    if edge not in EDGES:
        raise ValueError(f"edge must be one of {EDGES}, got {edge}")
    stage = stage.lower()
    if stage not in ("pretrain", "finetune"):
        raise ValueError("stage must be 'pretrain' or 'finetune'")
    return WEIGHTS / f"xanes_{edge.lower()}_{stage}.pt"


def _mu0_path(edge: str) -> Path:
    return WEIGHTS / f"mu0_{edge.lower()}.pt"


def load_xanes(edge: str = "K", stage: str = "finetune", device: str | None = None):
    device = device or default_device()
    ck = torch.load(_ckpt_path(edge, stage), map_location=device, weights_only=False)
    args = dict(ck.get("args") or {})
    mu0 = torch.load(_mu0_path(edge), map_location="cpu", weights_only=False)["mu0_by_z"].float()
    dual = bool(args.get("dual_chi_bkg", True))
    dec_h = int(args.get("decoder_hidden") or 0) or (128 if dual else 192)
    model = Net(
        in_dim=ATOM_ONEHOT_DIM,
        out_dim=len(K_GRID_92),
        hidden_mul=int(args.get("hidden_mul", 80)),
        lmax=int(args.get("lmax", 2)),
        num_layers=int(args.get("num_layers", 3)),
        max_radius=3.5,
        element_mu0=mu0,
        dual_chi_bkg=dual,
        decoder_hidden=dec_h,
        chi_decoder_act=str(args.get("chi_decoder_act", "silu")),
        chi_sine_w0=float(args.get("chi_sine_w0", 30.0)),
        adj_k2chi=bool(args.get("adj_k2chi", True)),
        k_adj_shift=float(args.get("k_adj_shift", K_ADJ_SHIFT)),
        sadj_div_floor=float(args.get("sadj_div_floor", K_ADJ_DIV_FLOOR)),
    )
    model.load_state_dict(ck["model"], strict=True)
    model.to(device)
    model.eval()
    model.k = torch.tensor(K_GRID_92, dtype=torch.float32, device=device)
    return model, device


@torch.no_grad()
def predict_xanes(
    xyz: str | Path,
    element: str,
    edge: str = "K",
    stage: str = "finetune",
    model=None,
    device: str | None = None,
    absorber_index: int | None = None,
) -> dict:
    if model is None:
        model, device = load_xanes(edge=edge, stage=stage, device=device)
    else:
        device = device or next(model.parameters()).device
    atoms, coords, abs_idx = load_structure(xyz, element=element, index=absorber_index)
    graph = xanes_graph(atoms, coords, abs_idx, cutoff=6.5).to(device)
    mu_k, chi_k, bkg_k = model(graph)
    mu_k = mu_k[0].detach().cpu().numpy()
    chi_k = chi_k[0].detach().cpu().numpy()
    bkg_k = bkg_k[0].detach().cpu().numpy()
    mu_e = mu_k_to_e(mu_k)
    mu0_e = mu_k_to_e(bkg_k)
    mu_c, e0_shift = center_mu(E_GRID, mu_e)
    mu0_c = shift_mu(E_GRID, mu0_e, -e0_shift)
    mu_flat = flatten_on_egrid(mu_c)
    return {
        "k": np.asarray(K_GRID_92, float),
        "e": np.asarray(E_GRID, float),
        "mu_k": mu_k,
        "chi_k": chi_k,
        "mu0_k": bkg_k,
        "mu": mu_c,
        "mu_flat": mu_flat,
        "mu0": mu0_c,
        "edge": edge.upper(),
        "stage": stage,
        "absorber_index": abs_idx,
        "n_atoms": len(atoms),
    }


def compare_to_experiment(pred: dict, energy: np.ndarray, mu: np.ndarray, element: str) -> dict:
    from .processing import chi_k2_from_flat, chi_k2_native, mae, prepare_experiment, r_factor

    exp = prepare_experiment(energy, mu, element)
    mu_exp = exp["mu_e"]
    dE = align_delta_e(E_GRID, mu_exp, pred["mu_flat"])
    mu_pred = shift_mu(E_GRID, pred["mu_flat"], dE)
    s_exp, _ = chi_k2_from_flat(mu_exp)
    s_pred, _ = chi_k2_from_flat(mu_pred)
    k_native, s_native = chi_k2_native(exp["e_native"], exp["mu_native"], kmax=9.0, e_grid=E_GRID)
    win = (E_GRID >= -20.0) & (E_GRID <= 120.0)
    return {
        "e": np.asarray(E_GRID, float),
        "mu_exp": mu_exp,
        "mu_pred": mu_pred,
        "e_exp": exp["e_native"],
        "mu_exp_native": exp["mu_native"],
        "k": pred["k"],
        "k2chi_exp": s_exp,
        "k2chi_pred": s_pred,
        "k_exp": k_native,
        "k2chi_exp_native": s_native,
        "dE": float(dE),
        "e0_exp": float(exp["e0"]),
        "mae": mae(mu_pred[win], mu_exp[win]),
        "r_k2": r_factor(s_pred[pred["k"] >= 0.5], s_exp[pred["k"] >= 0.5]),
    }
