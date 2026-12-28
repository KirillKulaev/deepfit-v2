from __future__ import annotations

import contextlib
import io

import numpy as np
import torch
import torch.nn.functional as F

_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)


torch.load = _torch_load_compat
from e3nn import o3

with contextlib.redirect_stdout(io.StringIO()):
    from mace.modules import MACE, RealAgnosticResidualInteractionBlock
from torch import nn

from .constants import ATOM_ONEHOT_DIM, K_GRID_92

ATOMIC_NUMBERS = list(range(1, ATOM_ONEHOT_DIM + 1))

DEFAULT_HIDDEN_MUL = 16
DEFAULT_NUM_INTERACTIONS = 3
DEFAULT_MAX_ELL = 2
DEFAULT_CORRELATION = 3
DEFAULT_RADIAL_MLP = (32, 32, 32)
NUM_INTERACTIONS = DEFAULT_NUM_INTERACTIONS
MAX_ELL = DEFAULT_MAX_ELL
CORRELATION = DEFAULT_CORRELATION
HIDDEN_IRREPS = o3.Irreps(
    f"{DEFAULT_HIDDEN_MUL}x0e+{DEFAULT_HIDDEN_MUL}x1o+{DEFAULT_HIDDEN_MUL}x2e"
)


def _scalar_index(irreps: o3.Irreps) -> torch.Tensor:
    idx: list[int] = []
    start = 0
    for mul, ir in irreps:
        n = mul * ir.dim
        if ir == o3.Irrep("0e"):
            idx.extend(range(start, start + n))
        start += n
    return torch.tensor(idx, dtype=torch.long)


def build_mace_backbone(
    r_max: float = 6.0,
    hidden_mul: int = DEFAULT_HIDDEN_MUL,
    num_interactions: int = DEFAULT_NUM_INTERACTIONS,
    max_ell: int = DEFAULT_MAX_ELL,
    correlation: int = DEFAULT_CORRELATION,
    radial_MLP: tuple[int, ...] | list[int] = DEFAULT_RADIAL_MLP,
) -> tuple[MACE, o3.Irreps]:
    n_elem = len(ATOMIC_NUMBERS)
    hidden_irreps = o3.Irreps(
        f"{hidden_mul}x0e+{hidden_mul}x1o+{hidden_mul}x2e"
    )
    model = MACE(
        r_max=float(r_max),
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=int(max_ell),
        interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticResidualInteractionBlock,
        num_interactions=int(num_interactions),
        num_elements=n_elem,
        hidden_irreps=hidden_irreps,
        MLP_irreps=o3.Irreps(f"{hidden_mul}x0e"),
        atomic_energies=np.zeros(n_elem, dtype=np.float64),
        avg_num_neighbors=16.0,
        atomic_numbers=ATOMIC_NUMBERS,
        correlation=int(correlation),
        gate=F.silu,
        radial_MLP=list(radial_MLP),
    )
    return model.float(), hidden_irreps


def build_mace_400k(r_max: float = 6.0) -> MACE:
    m, _ = build_mace_backbone(r_max=r_max)
    return m


def pyg_batch_to_mace_dict(
    batch,
    atomic_numbers: torch.Tensor,
) -> dict:
    device = batch.pos.device
    dtype = batch.pos.dtype

    if not hasattr(batch, "batch") or batch.batch is None:
        n = batch.pos.shape[0]
        batch_idx = torch.zeros(n, dtype=torch.long, device=device)
        ptr = torch.tensor([0, n], dtype=torch.long, device=device)
        n_graphs = 1
        cell = batch.lattice
        if cell.dim() == 2:
            cell = cell.unsqueeze(0)
    else:
        batch_idx = batch.batch
        ptr = batch.ptr
        n_graphs = int(batch.num_graphs)
        cell = batch.lattice

    cell = cell.to(dtype=dtype)
    edge_src = batch.edge_index[0]
    edge_batch = batch_idx[edge_src]
    shifts = torch.einsum("ei,eij->ej", batch.edge_shift.to(dtype), cell[edge_batch])

    z = batch.x.argmax(dim=-1) + 1
    z_table = atomic_numbers.to(device=device, dtype=torch.long)
    max_z = int(max(int(z_table.max()), int(z.max()), 1))
    lut = torch.full((max_z + 1,), -1, dtype=torch.long, device=device)
    lut[z_table.clamp(0, max_z)] = torch.arange(
        z_table.numel(), device=device, dtype=torch.long
    )
    missing = lut < 0
    if bool(missing.any()):
        lut[missing] = z_table.numel() - 1
    idx = lut[z.clamp(0, max_z)]
    n_elem = int(z_table.numel())
    node_attrs = torch.zeros(z.shape[0], n_elem, dtype=dtype, device=device)
    node_attrs.scatter_(1, idx.unsqueeze(1), 1.0)

    head = torch.zeros(n_graphs, dtype=torch.long, device=device)
    return {
        "positions": batch.pos,
        "node_attrs": node_attrs,
        "edge_index": batch.edge_index,
        "shifts": shifts,
        "unit_shifts": batch.edge_shift.to(dtype),
        "cell": cell,
        "batch": batch_idx,
        "ptr": ptr,
        "head": head,
    }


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


class MaceSpectrumNet(nn.Module):
    def __init__(
        self,
        in_dim: int = ATOM_ONEHOT_DIM,
        out_dim: int = len(K_GRID_92),
        r_max: float = 6.0,
        decoder_hidden: int = 192,
        hidden_mul: int = DEFAULT_HIDDEN_MUL,
        num_interactions: int = DEFAULT_NUM_INTERACTIONS,
        max_ell: int = DEFAULT_MAX_ELL,
        correlation: int = DEFAULT_CORRELATION,
        radial_MLP: tuple[int, ...] | list[int] = DEFAULT_RADIAL_MLP,
        element_mu0: torch.Tensor | None = None,
        dual_chi_bkg: bool = False,
        chi_decoder_act: str = "silu",
        chi_sine_w0: float = 30.0,
        reinit_backbone: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()
        del in_dim, pretrained, reinit_backbone
        self.out_dim = int(out_dim)
        self.dual_chi_bkg = bool(dual_chi_bkg)
        self.chi_decoder_act = str(chi_decoder_act).lower()
        self.chi_sine_w0 = float(chi_sine_w0)
        self.mace, hidden_irreps = build_mace_backbone(
            r_max=r_max,
            hidden_mul=hidden_mul,
            num_interactions=num_interactions,
            max_ell=max_ell,
            correlation=correlation,
            radial_MLP=radial_MLP,
        )
        r = self.mace.r_max
        self.r_max = float(r.item()) if torch.is_tensor(r) else float(r)
        self.hidden_irreps = hidden_irreps
        self.num_interactions = int(num_interactions)

        n0 = hidden_irreps.count(o3.Irrep("0e"))
        last_irreps = o3.Irreps(f"{n0}x0e")
        concat_irreps = last_irreps
        for _ in range(self.num_interactions - 1):
            concat_irreps = hidden_irreps + concat_irreps
        self.register_buffer("_scalar_idx", _scalar_index(concat_irreps), persistent=False)
        self.scalar_dim = int(self._scalar_idx.numel())

        if self.dual_chi_bkg:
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
        else:
            self.decoder = _mlp_decoder(
                self.scalar_dim, decoder_hidden, out_dim, activation="silu"
            )
            self.head_chi = None
            self.head_bkg = None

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
        mace_in = pyg_batch_to_mace_dict(data, self.mace.atomic_numbers)
        out = self.mace(
            mace_in,
            training=self.training,
            compute_force=False,
            compute_virials=False,
            compute_stress=False,
        )
        node_feats = out["node_feats"]
        h_scalar = node_feats.index_select(-1, self._scalar_idx.to(node_feats.device))
        abs_idx = data.absorber_index.view(-1).long()
        return h_scalar[abs_idx]

    def forward(self, data):
        h_abs = self.encode_absorbers(data)
        if self.dual_chi_bkg:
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
