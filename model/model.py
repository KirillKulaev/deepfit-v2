from __future__ import annotations

import numpy as np
import torch

_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)


torch.load = _torch_load_compat

from e3nn import o3
from e3nn.math import soft_one_hot_linspace
from e3nn.nn import FullyConnectedNet
from e3nn.o3 import FullyConnectedTensorProduct, TensorProduct
from torch import nn

from .constants import (
    K_ADJ_DIV_FLOOR,
    K_ADJ_SHIFT,
    K_GRID_92,
    Z_MAX,
)


def edge_vec_pbc(data) -> torch.Tensor:
    edge_src, edge_dst = data.edge_index[0], data.edge_index[1]
    if hasattr(data, "batch") and data.batch is not None:
        edge_batch = data.batch[edge_src]
    else:
        edge_batch = torch.zeros(edge_src.shape[0], dtype=torch.long, device=edge_src.device)
    shift_cart = torch.einsum("ei,eij->ej", data.edge_shift, data.lattice[edge_batch])
    return data.pos[edge_dst] - data.pos[edge_src] + shift_cart


class InteractionBlock(nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        irreps_out: o3.Irreps,
        irreps_edge_sh: o3.Irreps,
        num_radial: int = 10,
        hidden_radial: int = 64,
        avg_num_neighbors: float = 12.0,
    ):
        super().__init__()
        self.avg_num_neighbors = avg_num_neighbors
        self.self_tp = FullyConnectedTensorProduct(irreps_in, "0e", irreps_out)
        self.pre_tp = FullyConnectedTensorProduct(irreps_in, "0e", irreps_in)
        irreps_mid = []
        instructions = []
        for i_in, (mul_in, ir_in) in enumerate(irreps_in):
            for i_sh, (_, ir_sh) in enumerate(irreps_edge_sh):
                for ir_out in ir_in * ir_sh:
                    if ir_out in irreps_out:
                        k = len(irreps_mid)
                        irreps_mid.append((mul_in, ir_out))
                        instructions.append((i_in, i_sh, k, "uvu", True))
        irreps_mid = o3.Irreps(irreps_mid)
        irreps_mid, perm, _ = irreps_mid.sort()
        instructions = [
            (i_in, i_sh, perm[i_mid], mode, train)
            for (i_in, i_sh, i_mid, mode, train) in instructions
        ]
        self.tp = TensorProduct(
            irreps_in,
            irreps_edge_sh,
            irreps_mid,
            instructions,
            internal_weights=False,
            shared_weights=False,
        )
        self.radial = FullyConnectedNet(
            [num_radial, hidden_radial, self.tp.weight_numel],
            act=torch.nn.functional.silu,
        )
        self.post_tp = FullyConnectedTensorProduct(irreps_mid, "0e", irreps_out)

    def forward(self, h, edge_src, edge_dst, edge_sh, edge_length_emb, num_nodes):
        sc = self.self_tp(h, h.new_ones(h.shape[0], 1))
        h = self.pre_tp(h, h.new_ones(h.shape[0], 1))
        w = self.radial(edge_length_emb)
        m = self.tp(h[edge_src], edge_sh, w)
        out = torch.zeros((num_nodes, m.shape[1]), device=m.device, dtype=m.dtype)
        out.scatter_add_(0, edge_dst.unsqueeze(-1).expand_as(m), m)
        out = out / (self.avg_num_neighbors ** 0.5)
        out = self.post_tp(out, out.new_ones(out.shape[0], 1))
        return sc + out


class _SineLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        is_first: bool = False,
        omega_0: float = 30.0,
        bias: bool = True,
    ):
        super().__init__()
        self.omega_0 = float(omega_0)
        self.is_first = bool(is_first)
        self.in_features = int(in_features)
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            n = float(self.in_features)
            if self.is_first:
                self.linear.weight.uniform_(-1.0 / n, 1.0 / n)
            else:
                bound = float(np.sqrt(6.0 / n) / self.omega_0)
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


def _init_siren_linear(layer: nn.Linear, omega_0: float) -> None:
    with torch.no_grad():
        n = float(layer.in_features)
        bound = float(np.sqrt(6.0 / n) / float(omega_0))
        layer.weight.uniform_(-bound, bound)
        if layer.bias is not None:
            layer.bias.zero_()


def _mlp_decoder(
    scalar_dim: int,
    decoder_hidden: int,
    out_dim: int,
    activation: str = "silu",
    sine_w0: float = 30.0,
) -> nn.Sequential:
    act = str(activation).lower()
    if act == "silu":
        return nn.Sequential(
            nn.Linear(scalar_dim, decoder_hidden),
            nn.SiLU(),
            nn.Linear(decoder_hidden, decoder_hidden),
            nn.SiLU(),
            nn.Linear(decoder_hidden, out_dim),
        )
    if act in ("sine", "sin", "siren"):
        last = nn.Linear(decoder_hidden, out_dim)
        _init_siren_linear(last, sine_w0)
        return nn.Sequential(
            _SineLayer(scalar_dim, decoder_hidden, is_first=True, omega_0=sine_w0),
            _SineLayer(decoder_hidden, decoder_hidden, is_first=False, omega_0=sine_w0),
            last,
        )
    raise ValueError(f"unknown decoder activation {activation!r} (use silu|sine)")


class Net(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int = 92,
        hidden_mul: int = 8,
        lmax: int = 2,
        num_layers: int = 3,
        max_radius: float = 3.5,
        num_radial: int = 10,
        hidden_radial: int = 64,
        avg_num_neighbors: float = 12.0,
        decoder_hidden: int = 128,
        element_mu0: torch.Tensor | None = None,
        per_element_decoder: bool = False,
        dual_chi_bkg: bool = False,
        chi_decoder_act: str = "silu",
        chi_sine_w0: float = 30.0,
        adj_k2chi: bool = False,
        k_adj_shift: float = K_ADJ_SHIFT,
        sadj_div_floor: float = K_ADJ_DIV_FLOOR,
    ):
        super().__init__()
        if per_element_decoder and element_mu0 is not None:
            raise ValueError("per_element_decoder and element_mu0 residual are mutually exclusive")
        if dual_chi_bkg and per_element_decoder:
            raise ValueError("dual_chi_bkg and per_element_decoder are mutually exclusive")
        if adj_k2chi and not dual_chi_bkg:
            raise ValueError("adj_k2chi requires dual_chi_bkg")
        self.max_radius = max_radius
        self.num_radial = num_radial
        self.out_dim = out_dim
        self.per_element_decoder = bool(per_element_decoder)
        self.dual_chi_bkg = bool(dual_chi_bkg)
        self.chi_decoder_act = str(chi_decoder_act).lower()
        self.chi_sine_w0 = float(chi_sine_w0)
        self.adj_k2chi = bool(adj_k2chi)
        self.k_adj_shift = float(k_adj_shift)
        self.sadj_div_floor = float(sadj_div_floor)
        self._last_s_adj = None
        if self.adj_k2chi:
            k_adj = torch.as_tensor(K_GRID_92, dtype=torch.float32) + self.k_adj_shift
            if float(k_adj.min()) <= 0.0:
                raise ValueError(
                    f"k_adj must be >0 everywhere; min={float(k_adj.min())} "
                    f"(shift={self.k_adj_shift})"
                )
            if self.sadj_div_floor <= 0.0:
                raise ValueError(f"sadj_div_floor must be >0, got {self.sadj_div_floor}")
            self.register_buffer("k_adj", k_adj, persistent=False)
            self.register_buffer("k_adj2", (k_adj * k_adj).clamp_min(1e-12), persistent=False)
            self.register_buffer(
                "k_adj2_div",
                (k_adj * k_adj).clamp_min(self.sadj_div_floor),
                persistent=False,
            )
        irreps_in = o3.Irreps(f"{in_dim}x0e")
        irreps_edge_sh = o3.Irreps.spherical_harmonics(lmax)
        irreps_hidden = o3.Irreps(
            [(hidden_mul, (0, 1)), (hidden_mul, (1, -1)), (hidden_mul, (2, 1))]
        )
        n_scalar = 128
        irreps_hidden_scalar = o3.Irreps(f"{n_scalar}x0e")
        self.irreps_edge_sh = irreps_edge_sh
        self.embed = FullyConnectedTensorProduct(irreps_in, "0e", irreps_hidden)
        blocks = []
        for _ in range(num_layers - 1):
            blocks.append(
                InteractionBlock(
                    irreps_in=irreps_hidden,
                    irreps_out=irreps_hidden,
                    irreps_edge_sh=irreps_edge_sh,
                    num_radial=num_radial,
                    hidden_radial=hidden_radial,
                    avg_num_neighbors=avg_num_neighbors,
                )
            )
        blocks.append(
            InteractionBlock(
                irreps_in=irreps_hidden,
                irreps_out=irreps_hidden_scalar,
                irreps_edge_sh=irreps_edge_sh,
                num_radial=num_radial,
                hidden_radial=hidden_radial,
                avg_num_neighbors=avg_num_neighbors,
            )
        )
        self.blocks = nn.ModuleList(blocks)
        self.scalar_dim = irreps_hidden_scalar.dim
        if self.per_element_decoder:
            self.n_element_heads = int(Z_MAX) + 1
            self.decoders = nn.ModuleList(
                [
                    _mlp_decoder(self.scalar_dim, decoder_hidden, out_dim)
                    for _ in range(self.n_element_heads)
                ]
            )
            self.decoder = None
            self.head_chi = None
            self.head_bkg = None
        elif self.dual_chi_bkg:
            self.head_chi = _mlp_decoder(
                self.scalar_dim,
                decoder_hidden,
                out_dim,
                activation=self.chi_decoder_act,
                sine_w0=self.chi_sine_w0,
            )
            self.head_bkg = _mlp_decoder(
                self.scalar_dim, decoder_hidden, out_dim, activation="silu"
            )
            self.decoder = None
            self.decoders = None
            self.n_element_heads = 0
        else:
            self.decoder = _mlp_decoder(
                self.scalar_dim, decoder_hidden, out_dim, activation="silu"
            )
            self.decoders = None
            self.head_chi = None
            self.head_bkg = None
            self.n_element_heads = 0
        if element_mu0 is not None:
            if element_mu0.dim() != 2 or element_mu0.shape[-1] != out_dim:
                raise ValueError(
                    f"element_mu0 must be [Z+1, {out_dim}], got {tuple(element_mu0.shape)}"
                )
            self.register_buffer("element_mu0", element_mu0.float().contiguous())
            self.use_element_mu0_residual = not self.dual_chi_bkg
        else:
            self.element_mu0 = None
            self.use_element_mu0_residual = False

    def encode_absorbers(self, data) -> torch.Tensor:
        x = data.x
        edge_src, edge_dst = data.edge_index[0], data.edge_index[1]
        edge_vec = edge_vec_pbc(data)
        edge_len = edge_vec.norm(dim=-1)
        edge_sh = o3.spherical_harmonics(
            self.irreps_edge_sh, edge_vec, normalize=True, normalization="component"
        )
        edge_len_emb = soft_one_hot_linspace(
            edge_len,
            start=0.0,
            end=self.max_radius,
            number=self.num_radial,
            basis="smooth_finite",
            cutoff=True,
        )
        h = self.embed(x, x.new_ones(x.shape[0], 1))
        num_nodes = x.shape[0]
        for block in self.blocks:
            h = block(h, edge_src, edge_dst, edge_sh, edge_len_emb, num_nodes)
        abs_idx = data.absorber_index.view(-1).long()
        return h[abs_idx]

    def forward(self, data):
        h_abs = self.encode_absorbers(data)
        if self.per_element_decoder:
            z = data.absorber_z.view(-1).long().clamp(0, self.n_element_heads - 1)
            nn_out = h_abs.new_empty(h_abs.shape[0], self.out_dim)
            for zi in z.unique():
                m = z == zi
                nn_out[m] = self.decoders[int(zi.item())](h_abs[m])
            return nn_out
        if self.dual_chi_bkg:
            if self.adj_k2chi:
                s_adj = self.head_chi(h_abs)
                self._last_s_adj = s_adj
                chi = s_adj / self.k_adj2_div
            else:
                self._last_s_adj = None
                chi = self.head_chi(h_abs)
            delta_bkg = self.head_bkg(h_abs)
            if self.element_mu0 is not None:
                z = data.absorber_z.view(-1).long().clamp(0, self.element_mu0.shape[0] - 1)
                bkg = self.element_mu0[z] + delta_bkg
            else:
                bkg = delta_bkg
            mu = bkg + chi
            return mu, chi, bkg
        nn_out = self.decoder(h_abs)
        if self.use_element_mu0_residual:
            z = data.absorber_z.view(-1).long().clamp(0, self.element_mu0.shape[0] - 1)
            mu0_el = self.element_mu0[z]
            return mu0_el * (1.0 + nn_out)
        return nn_out
