from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from . import model_mace as _model_mace
from e3nn import o3
from e3nn.math import soft_one_hot_linspace
from e3nn.nn import Gate
from torch import nn
from .constants import K_GRID_92
from .model_mace import (
    DEFAULT_CORRELATION,
    DEFAULT_HIDDEN_MUL,
    DEFAULT_MAX_ELL,
    DEFAULT_NUM_INTERACTIONS,
    DEFAULT_RADIAL_MLP,
    _scalar_index,
    build_mace_backbone,
    pyg_batch_to_mace_dict,
)

def _body_irreps(mul: int, lmax: int) -> o3.Irreps:
    parts = []
    for ell in range(int(lmax) + 1):
        p = "e" if (ell % 2 == 0) else "o"
        parts.append(f"{int(mul)}x{ell}{p}")
    return o3.Irreps(" + ".join(parts))

def mic_displace(
    pos_src: torch.Tensor, pos_dst: torch.Tensor, cell: torch.Tensor
) -> torch.Tensor:
    d = pos_dst - pos_src
    if cell.dim() == 2:
        cell = cell.unsqueeze(0).expand(d.shape[0], -1, -1)
    inv = torch.linalg.inv(cell)
    f = torch.einsum("ni,nij->nj", d, inv)
    f = f - torch.round(f)
    return torch.einsum("ni,nij->nj", f, cell)

def _path_mic_flags(data, n_graphs: int, device, dtype_bool=torch.bool):
    raw = getattr(data, "path_mic", None)
    if raw is None:
        return None
    if torch.is_tensor(raw):
        flags = raw.view(-1).to(device=device, dtype=dtype_bool)
    else:
        flags = torch.full(
            (n_graphs,), bool(raw), dtype=dtype_bool, device=device
        )
    if flags.numel() == 1 and n_graphs > 1:
        flags = flags.expand(n_graphs)
    if flags.numel() != n_graphs:
        raise ValueError(
            f"path_mic length {flags.numel()} != n_graphs {n_graphs}"
        )
    return flags if bool(flags.any()) else None

def _batch_lattice(data, n_graphs: int, dtype, device) -> torch.Tensor:
    lattice = data.lattice.to(device=device, dtype=dtype)
    if lattice.dim() == 2:
        lattice = lattice.unsqueeze(0)
    if int(lattice.shape[0]) == 1 and n_graphs > 1:
        lattice = lattice.expand(n_graphs, -1, -1)
    if int(lattice.shape[0]) != n_graphs:
        raise ValueError(
            f"lattice batch {lattice.shape[0]} != n_graphs {n_graphs}"
        )
    return lattice

def _shift_cart(shift: torch.Tensor, cell_rows: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ni,nij->nj", shift.to(dtype=cell_rows.dtype), cell_rows)

class BondOneParticle(nn.Module):

    def __init__(
        self,
        h_dim: int,
        *,
        r_max: float = 6.0,
        lmax: int = 2,
        mul: int = 28,
        n_bessel: int = 8,
        radial_hidden: int = 64,
    ):
        super().__init__()
        self.r_max = float(r_max)
        self.n_bessel = int(n_bessel)
        self.mul = int(mul)
        self.sh_irreps = o3.Irreps.spherical_harmonics(int(lmax))
        self.phi_irreps = _body_irreps(self.mul, int(lmax))
        self.lin_j = nn.Linear(h_dim, self.mul, bias=False)
        self.lin_abs = nn.Linear(h_dim, self.mul, bias=False)
        self.tp = o3.FullyConnectedTensorProduct(
            o3.Irreps(f"{self.mul}x0e"),
            self.sh_irreps,
            self.phi_irreps,
            shared_weights=False,
            internal_weights=False,
        )
        self.radial_geom = nn.Sequential(
            nn.Linear(self.n_bessel, radial_hidden),
            nn.SiLU(),
            nn.Linear(radial_hidden, radial_hidden),
            nn.SiLU(),
            nn.Linear(radial_hidden, self.tp.weight_numel),
        )

    def forward(
        self,
        vec: torch.Tensor,
        h_j: torch.Tensor,
        h_abs: torch.Tensor,
    ) -> torch.Tensor:
        if h_abs.dim() == 1:
            h_abs = h_abs.unsqueeze(0).expand(h_j.shape[0], -1)
        elif h_abs.shape[0] == 1 and h_j.shape[0] != 1:
            h_abs = h_abs.expand(h_j.shape[0], -1)
        r = vec.norm(dim=-1).clamp(min=1e-6)
        hat = vec / r.unsqueeze(-1)
        sh = o3.spherical_harmonics(
            self.sh_irreps, hat, normalize=True, normalization="component"
        )
        bessel = soft_one_hot_linspace(
            r,
            start=0.0,
            end=self.r_max,
            number=self.n_bessel,
            basis="smooth_finite",
            cutoff=True,
        ).to(dtype=h_j.dtype)
        h0 = self.lin_j(h_j) + self.lin_abs(h_abs)
        return self.tp(h0, sh, self.radial_geom(bessel))

class MacePathNet(nn.Module):

    def __init__(
        self,
        out_dim: int | None = None,
        r_max: float = 6.0,
        hidden_mul: int = DEFAULT_HIDDEN_MUL,
        num_interactions: int = DEFAULT_NUM_INTERACTIONS,
        max_ell: int = DEFAULT_MAX_ELL,
        correlation: int = DEFAULT_CORRELATION,
        radial_MLP: tuple[int, ...] | list[int] = DEFAULT_RADIAL_MLP,
        phi_mul: int = 28,
        phi_lmax: int = 2,
        path_form: str = "direct",
        ss_form: str = "linear",
        ss_inv_mul: int = 32,
        ms_form: str = "legs3",
        ms_inv_mul: int = 32,
        k_grid: np.ndarray | torch.Tensor | None = None,
    ):
        super().__init__()
        if k_grid is None:
            k_np = np.asarray(K_GRID_92, dtype=np.float64)
        else:
            k_np = np.asarray(k_grid, dtype=np.float64).reshape(-1)
        if out_dim is None:
            out_dim = int(k_np.shape[0])
        self.out_dim = int(out_dim)
        if self.out_dim != int(k_np.shape[0]):
            raise ValueError(
                f"out_dim={self.out_dim} must match len(k_grid)={k_np.shape[0]}"
            )
        pf = str(path_form).lower().strip()
        if pf not in ("direct", "sincos"):
            raise ValueError(f"path_form must be 'direct'|'sincos', got {path_form!r}")
        self.path_form = pf
        self.n_spec = self.out_dim * (2 if self.path_form == "sincos" else 1)
        sf = str(ss_form).lower().strip()
        if sf not in ("linear", "legs2"):
            raise ValueError(f"ss_form must be 'linear'|'legs2', got {ss_form!r}")
        self.ss_form = sf
        self.ss_inv_mul = int(ss_inv_mul)
        mf = str(ms_form).lower().strip()
        if mf not in ("legs3", "legs3_gate", "abs_pair"):
            raise ValueError(
                f"ms_form must be 'legs3'|'legs3_gate'|'abs_pair', got {ms_form!r}"
            )
        self.ms_form = mf
        self.ms_inv_mul = int(ms_inv_mul)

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
        self.register_buffer(
            "k_grid",
            torch.as_tensor(k_np, dtype=torch.float32),
            persistent=False,
        )

        self.phi = BondOneParticle(
            self.scalar_dim,
            r_max=self.r_max,
            lmax=phi_lmax,
            mul=phi_mul,
        )
        self.phi_irreps = self.phi.phi_irreps
        spec_irreps = o3.Irreps(f"{self.n_spec}x0e")
        self.ss_read = None
        self.ss_leg_inv = None
        self.ss_focus = None
        if self.ss_form == "linear":
            self.ss_read = o3.Linear(self.phi_irreps, spec_irreps)
        else:
            m_ss = int(self.ss_inv_mul)
            ss_inv = o3.Irreps(f"{m_ss}x0e")
            self.ss_leg_inv = o3.Linear(self.phi_irreps, ss_inv)
            self.ss_focus = o3.FullyConnectedTensorProduct(
                self.phi_irreps, self.phi_irreps, ss_inv
            )
            self.ss_read = o3.Linear(o3.Irreps(f"{3 * m_ss}x0e"), spec_irreps)
        self.ms_tp = None
        self.ms_leg_inv = None
        self.ms_focus = None
        self.ms_focus_tp = None
        self.ms_focus_gate = None
        self.ms_cat_inv = None
        self.ms_path_tp = None
        self.ms_read = None
        self.ms_psi_irreps = None
        if self.ms_form == "abs_pair":
            self.ms_tp = o3.FullyConnectedTensorProduct(
                self.phi_irreps, self.phi_irreps, spec_irreps
            )
        elif self.ms_form == "legs3_gate":
            m = int(self.ms_inv_mul)
            m_f = int(phi_mul)
            inv_irreps = o3.Irreps(f"{m}x0e")
            irreps_scalars = o3.Irreps(f"{m_f}x0e")
            irreps_gated = o3.Irreps(f"{m_f}x1o+{m_f}x2e")
            irreps_gates = o3.Irreps(f"{irreps_gated.num_irreps}x0e")
            tp_out = irreps_scalars + irreps_gates + irreps_gated
            self.ms_focus_tp = o3.FullyConnectedTensorProduct(
                self.phi_irreps, self.phi_irreps, tp_out
            )
            self.ms_focus_gate = Gate(
                irreps_scalars,
                [F.silu],
                irreps_gates,
                [torch.sigmoid],
                irreps_gated,
            )
            self.ms_psi_irreps = self.ms_focus_gate.irreps_out
            cat_irreps = (
                self.phi_irreps
                + self.phi_irreps
                + self.phi_irreps
                + self.ms_psi_irreps
                + self.ms_psi_irreps
            )
            self.ms_cat_inv = o3.Linear(cat_irreps, inv_irreps)
            self.ms_path_tp = o3.FullyConnectedTensorProduct(
                self.ms_psi_irreps, self.ms_psi_irreps, inv_irreps
            )
            self.ms_read = o3.Linear(o3.Irreps(f"{2 * m}x0e"), spec_irreps)
        else:
            m = int(self.ms_inv_mul)
            inv_irreps = o3.Irreps(f"{m}x0e")
            self.ms_leg_inv = o3.Linear(self.phi_irreps, inv_irreps)
            self.ms_focus = o3.FullyConnectedTensorProduct(
                self.phi_irreps, self.phi_irreps, inv_irreps
            )
            self.ms_read = o3.Linear(o3.Irreps(f"{5 * m}x0e"), spec_irreps)

    @staticmethod
    def _parse_ms_init_scheme(scheme: str) -> tuple[str, float]:
        raw = str(scheme).lower().strip()
        gain = 1.0
        sch = raw
        for sep in ("@", "*", ":gain="):
            if sep in raw:
                left, right = raw.split(sep, 1)
                sch = left.strip()
                gain = float(right.strip())
                break
        return sch, float(gain)

    @staticmethod
    def _init_e3nn_module_weights(
        module: nn.Module, scheme: str, *, gain: float = 1.0
    ) -> None:
        sch = str(scheme).lower().strip()
        g = float(gain)
        if not hasattr(module, "weight_views"):
            raise TypeError(f"expected e3nn module with weight_views, got {type(module)}")
        for view in module.weight_views():
            if sch == "xavier_uniform":
                nn.init.xavier_uniform_(view, gain=g)
            elif sch == "xavier_normal":
                nn.init.xavier_normal_(view, gain=g)
            elif sch == "kaiming_uniform":
                nn.init.kaiming_uniform_(view, a=0.0, mode="fan_in", nonlinearity="linear")
                if abs(g - 1.0) > 1e-12:
                    view.mul_(g)
            elif sch == "kaiming_normal":
                nn.init.kaiming_normal_(view, a=0.0, mode="fan_in", nonlinearity="linear")
                if abs(g - 1.0) > 1e-12:
                    view.mul_(g)
            elif sch == "orthogonal":
                if view.ndim == 2:
                    nn.init.orthogonal_(view, gain=g)
                elif view.ndim >= 3:
                    flat = view.reshape(view.shape[0], -1)
                    nn.init.orthogonal_(flat, gain=g)
                else:
                    nn.init.normal_(view, mean=0.0, std=float(g))
            elif sch == "zeros":
                nn.init.zeros_(view)
            else:
                raise ValueError(f"unknown e3nn weight init {scheme!r}")
        bias = getattr(module, "bias", None)
        if isinstance(bias, torch.Tensor) and bias.numel() > 0:
            nn.init.zeros_(bias)

    def reinit_ms_decoder(
        self, scheme: str = "xavier_hidden_zeros_read", *, gain: float | None = None
    ) -> str:
        sch, gain_tok = self._parse_ms_init_scheme(scheme)
        g = float(gain_tok if gain is None else gain)
        if sch in ("", "e3nn_default", "default", "none"):
            return "e3nn_default"
        tag = sch if abs(g - 1.0) <= 1e-12 else f"{sch}@{g:g}"
        if self.ms_form == "abs_pair":
            if self.ms_tp is None:
                raise RuntimeError("ms_tp missing")
            if sch == "zeros_read":
                self._init_e3nn_module_weights(self.ms_tp, "zeros")
            elif sch == "xavier_hidden_zeros_read":
                self._init_e3nn_module_weights(self.ms_tp, "zeros")
            else:
                self._init_e3nn_module_weights(self.ms_tp, sch, gain=g)
            return tag
        if self.ms_form == "legs3_gate":
            mods_hid = [self.ms_focus_tp, self.ms_cat_inv, self.ms_path_tp]
            if self.ms_focus_gate is not None and hasattr(self.ms_focus_gate, "mul"):
                mods_hid.append(self.ms_focus_gate.mul)
            if any(x is None for x in mods_hid) or self.ms_read is None:
                raise RuntimeError("legs3_gate MS modules missing")
            if sch == "zeros_read":
                self._init_e3nn_module_weights(self.ms_read, "zeros")
            elif sch == "xavier_hidden_zeros_read":
                for mod in mods_hid:
                    self._init_e3nn_module_weights(mod, "xavier_uniform", gain=g)
                self._init_e3nn_module_weights(self.ms_read, "zeros")
            else:
                for mod in mods_hid:
                    self._init_e3nn_module_weights(mod, sch, gain=g)
                self._init_e3nn_module_weights(self.ms_read, sch, gain=g)
            return tag
        if self.ms_leg_inv is None or self.ms_focus is None or self.ms_read is None:
            raise RuntimeError("legs3 MS modules missing")
        if sch == "zeros_read":
            self._init_e3nn_module_weights(self.ms_read, "zeros")
        elif sch == "xavier_hidden_zeros_read":
            self._init_e3nn_module_weights(self.ms_leg_inv, "xavier_uniform", gain=g)
            self._init_e3nn_module_weights(self.ms_focus, "xavier_uniform", gain=g)
            self._init_e3nn_module_weights(self.ms_read, "zeros")
        else:
            self._init_e3nn_module_weights(self.ms_leg_inv, sch, gain=g)
            self._init_e3nn_module_weights(self.ms_focus, sch, gain=g)
            self._init_e3nn_module_weights(self.ms_read, sch, gain=g)
        return tag

    def reinit_ss_decoder(
        self, scheme: str = "xavier_uniform", *, gain: float | None = None
    ) -> str:
        sch, gain_tok = self._parse_ms_init_scheme(scheme)
        g = float(gain_tok if gain is None else gain)
        if sch in ("", "e3nn_default", "default", "none"):
            return "e3nn_default"
        tag = sch if abs(g - 1.0) <= 1e-12 else f"{sch}@{g:g}"

        if self.ss_form == "linear":
            if self.ss_read is None:
                raise RuntimeError("ss_read missing")
            if sch == "copy_ms_xavier_read":
                self._init_e3nn_module_weights(self.ss_read, "xavier_uniform", gain=g)
                return "xavier_uniform(linear_fallback)"
            if sch in ("zeros_read", "xavier_hidden_zeros_read"):
                self._init_e3nn_module_weights(self.ss_read, "zeros")
            else:
                self._init_e3nn_module_weights(self.ss_read, sch, gain=g)
            return tag

        if self.ss_leg_inv is None or self.ss_focus is None or self.ss_read is None:
            raise RuntimeError("legs2 SS modules missing")
        if sch == "copy_ms_xavier_read":
            copied = 0
            for src_name, dst in (
                ("ms_leg_inv", self.ss_leg_inv),
                ("ms_focus", self.ss_focus),
            ):
                src = getattr(self, src_name, None)
                if src is None:
                    continue
                sd, dd = src.state_dict(), dst.state_dict()
                if set(sd) != set(dd):
                    continue
                if all(sd[k].shape == dd[k].shape for k in sd):
                    dst.load_state_dict(sd)
                    copied += 1
            self._init_e3nn_module_weights(self.ss_read, "xavier_uniform", gain=g)
            if copied == 2:
                return "copy_ms_hidden+xavier_uniform(ss_read)"
            self._init_e3nn_module_weights(self.ss_leg_inv, "xavier_uniform", gain=g)
            self._init_e3nn_module_weights(self.ss_focus, "xavier_uniform", gain=g)
            self._init_e3nn_module_weights(self.ss_read, "xavier_uniform", gain=g)
            return f"xavier_uniform(fallback_copied={copied})"
        if sch == "zeros_read":
            self._init_e3nn_module_weights(self.ss_read, "zeros")
        elif sch == "xavier_hidden_zeros_read":
            self._init_e3nn_module_weights(self.ss_leg_inv, "xavier_uniform", gain=g)
            self._init_e3nn_module_weights(self.ss_focus, "xavier_uniform", gain=g)
            self._init_e3nn_module_weights(self.ss_read, "zeros")
        else:
            self._init_e3nn_module_weights(self.ss_leg_inv, sch, gain=g)
            self._init_e3nn_module_weights(self.ss_focus, sch, gain=g)
            self._init_e3nn_module_weights(self.ss_read, sch, gain=g)
        return tag

    def ss_param_numel(self) -> int:
        n = 0
        for mod in (self.ss_leg_inv, self.ss_focus, self.ss_read):
            if mod is None:
                continue
            n += sum(p.numel() for p in mod.parameters() if p.requires_grad)
        return int(n)

    def ms_param_numel(self) -> int:
        n = 0
        for mod in (
            self.ms_tp,
            self.ms_leg_inv,
            self.ms_focus,
            self.ms_focus_tp,
            self.ms_focus_gate,
            self.ms_cat_inv,
            self.ms_path_tp,
            self.ms_read,
        ):
            if mod is None:
                continue
            n += sum(p.numel() for p in mod.parameters() if p.requires_grad)
        return int(n)

    def _compose_sincos(self, ab: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        nk = self.out_dim
        A, B = ab[:, :nk], ab[:, nk:]
        phase = 2.0 * self.k_grid.to(device=ab.device, dtype=ab.dtype).unsqueeze(
            0
        ) * R.unsqueeze(-1).clamp(min=1e-6)
        return A * torch.sin(phase) + B * torch.cos(phase)

    def _to_chi(self, spec: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        if self.path_form == "sincos":
            return self._compose_sincos(spec, R)
        return spec

    def encode_atoms(self, data) -> torch.Tensor:
        mace_in = pyg_batch_to_mace_dict(data, self.mace.atomic_numbers)
        out = self.mace(
            mace_in,
            training=self.training,
            compute_force=False,
            compute_virials=False,
            compute_stress=False,
        )
        return out["node_feats"].index_select(
            -1, self._scalar_idx.to(out["node_feats"].device)
        )

    def forward_paths(
        self,
        data: Data,
        ss_idx: torch.Tensor,
        ms_idx: torch.Tensor,
        *,
        h_scalar: torch.Tensor | None = None,
        ss_batch: torch.Tensor | None = None,
        ms_batch: torch.Tensor | None = None,
        n_graphs: int | None = None,
    ) -> dict[str, torch.Tensor]:
        h = self.encode_atoms(data) if h_scalar is None else h_scalar
        pos = data.pos
        abs_all = data.absorber_index.view(-1).long()
        if n_graphs is None:
            if getattr(data, "num_graphs", None) is not None:
                n_graphs = int(data.num_graphs)
            elif getattr(data, "ptr", None) is not None:
                n_graphs = int(data.ptr.numel() - 1)
            else:
                n_graphs = int(abs_all.numel())
        n_graphs = int(n_graphs)
        mic_flags = _path_mic_flags(data, n_graphs, device=pos.device)
        ss_shift = getattr(data, "ss_shift", None)
        ms_shift = getattr(data, "ms_shift", None)
        need_lat = (
            mic_flags is not None
            or (ss_shift is not None and torch.is_tensor(ss_shift) and ss_shift.numel())
            or (ms_shift is not None and torch.is_tensor(ms_shift) and ms_shift.numel())
        )
        lattice = (
            _batch_lattice(data, n_graphs, dtype=pos.dtype, device=pos.device)
            if need_lat
            else None
        )

        if ss_idx.numel() == 0:
            chi_ss = h.new_zeros((0, self.out_dim))
            R_ss = h.new_zeros((0,))
            ss_b = h.new_zeros((0,), dtype=torch.long)
        else:
            ss = ss_idx.long().view(-1)
            if ss_batch is None:
                if n_graphs != 1:
                    raise ValueError("ss_batch required for multi-graph batch")
                ss_b = torch.zeros(ss.shape[0], dtype=torch.long, device=ss.device)
            else:
                ss_b = ss_batch.long().view(-1)
                if ss_b.shape[0] != ss.shape[0]:
                    raise ValueError("ss_batch length must match ss_idx")
            abs_ss = abs_all[ss_b]
            if (
                ss_shift is not None
                and torch.is_tensor(ss_shift)
                and ss_shift.numel()
                and int(ss_shift.shape[0]) == int(ss.shape[0])
            ):
                vec = (pos[ss] + _shift_cart(ss_shift, lattice[ss_b])) - pos[abs_ss]
            else:
                vec = pos[ss] - pos[abs_ss]
                if mic_flags is not None:
                    m = mic_flags[ss_b]
                    if bool(m.any()):
                        vec_m = mic_displace(pos[abs_ss], pos[ss], lattice[ss_b])
                        vec = torch.where(m.unsqueeze(-1), vec_m, vec)
            R_ss = vec.norm(dim=-1).clamp(min=1e-6)
            if self.ss_form == "linear":
                phi_ss = self.phi(vec, h[ss], h[abs_ss])
                chi_ss = self._to_chi(self.ss_read(phi_ss), R_ss)
            else:
                phi1 = self.phi(vec, h[ss], h[abs_ss])
                phi2 = self.phi(-vec, h[abs_ss], h[ss])
                inv = torch.cat(
                    [
                        self.ss_leg_inv(phi1),
                        self.ss_leg_inv(phi2),
                        self.ss_focus(phi1, phi2),
                    ],
                    dim=-1,
                )
                chi_ss = self._to_chi(self.ss_read(inv), R_ss)

        if ms_idx.numel() == 0:
            chi_ms = h.new_zeros((0, self.out_dim))
            R_ms = h.new_zeros((0,))
            ms_b = h.new_zeros((0,), dtype=torch.long)
        else:
            ms = ms_idx.long().view(-1, 2)
            a, b = ms[:, 0], ms[:, 1]
            if ms_batch is None:
                if n_graphs != 1:
                    raise ValueError("ms_batch required for multi-graph batch")
                ms_b = torch.zeros(a.shape[0], dtype=torch.long, device=a.device)
            else:
                ms_b = ms_batch.long().view(-1)
                if ms_b.shape[0] != a.shape[0]:
                    raise ValueError("ms_batch length must match ms_idx")
            abs_ms = abs_all[ms_b]
            if (
                ms_shift is not None
                and torch.is_tensor(ms_shift)
                and ms_shift.numel()
                and int(ms_shift.shape[0]) == int(a.shape[0])
            ):
                sh = ms_shift.to(device=pos.device, dtype=pos.dtype)
                cells = lattice[ms_b]
                pos_a = pos[a] + _shift_cart(sh[:, 0, :], cells)
                pos_b = pos[b] + _shift_cart(sh[:, 1, :], cells)
                v1 = pos_a - pos[abs_ms]
                v2 = pos_b - pos_a
                v3 = pos[abs_ms] - pos_b
            else:
                v1 = pos[a] - pos[abs_ms]
                v2 = pos[b] - pos[a]
                v3 = pos[abs_ms] - pos[b]
                if mic_flags is not None:
                    m = mic_flags[ms_b]
                    if bool(m.any()):
                        cells = lattice[ms_b]
                        v1m = mic_displace(pos[abs_ms], pos[a], cells)
                        v2m = mic_displace(pos[a], pos[b], cells)
                        v3m = -(v1m + v2m)
                        mm = m.unsqueeze(-1)
                        v1 = torch.where(mm, v1m, v1)
                        v2 = torch.where(mm, v2m, v2)
                        v3 = torch.where(mm, v3m, v3)
            R_ms = (0.5 * (v1.norm(dim=-1) + v2.norm(dim=-1) + v3.norm(dim=-1))).clamp(
                min=1e-6
            )
            if self.ms_form == "abs_pair":
                need = torch.unique(torch.cat([a, b], dim=0))
                if getattr(data, "batch", None) is not None and data.batch is not None:
                    g_need = data.batch[need].long()
                else:
                    g_need = torch.zeros(
                        need.shape[0], dtype=torch.long, device=need.device
                    )
                abs_need = abs_all[g_need]
                d_need = pos[need] - pos[abs_need]
                if mic_flags is not None:
                    m_n = mic_flags[g_need]
                    if bool(m_n.any()):
                        d_m = mic_displace(pos[abs_need], pos[need], lattice[g_need])
                        d_need = torch.where(m_n.unsqueeze(-1), d_m, d_need)
                phi_n = self.phi(d_need, h[need], h[abs_need])
                lut = torch.full(
                    (pos.shape[0],), -1, dtype=torch.long, device=pos.device
                )
                lut[need] = torch.arange(need.shape[0], device=pos.device)
                chi_ms = self._to_chi(
                    self.ms_tp(phi_n[lut[a]], phi_n[lut[b]]), R_ms
                )
            else:
                phi1 = self.phi(v1, h[a], h[abs_ms])
                phi2 = self.phi(v2, h[b], h[a])
                phi3 = self.phi(v3, h[abs_ms], h[b])
                if self.ms_form == "legs3_gate":
                    psi_a = self.ms_focus_gate(self.ms_focus_tp(phi1, phi2))
                    psi_b = self.ms_focus_gate(self.ms_focus_tp(phi2, phi3))
                    inv = self.ms_cat_inv(
                        torch.cat([phi1, phi2, phi3, psi_a, psi_b], dim=-1)
                    )
                    path_inv = self.ms_path_tp(psi_a, psi_b)
                    spec = self.ms_read(torch.cat([inv, path_inv], dim=-1))
                    chi_ms = self._to_chi(spec, R_ms)
                else:
                    inv = torch.cat(
                        [
                            self.ms_leg_inv(phi1),
                            self.ms_leg_inv(phi2),
                            self.ms_leg_inv(phi3),
                            self.ms_focus(phi1, phi2),
                            self.ms_focus(phi2, phi3),
                        ],
                        dim=-1,
                    )
                    chi_ms = self._to_chi(self.ms_read(inv), R_ms)

        chi_tot = h.new_zeros((n_graphs, self.out_dim))
        if chi_ss.numel():
            chi_tot.index_add_(0, ss_b, chi_ss)
        if chi_ms.numel():
            chi_tot.index_add_(0, ms_b, chi_ms)

        return {
            "chi_ss": chi_ss,
            "chi_ms": chi_ms,
            "chi_tot": chi_tot if n_graphs > 1 else chi_tot[0],
            "chi_tot_batch": chi_tot,
            "R_ss": R_ss,
            "R_ms": R_ms,
            "ss_batch": ss_b if ss_idx.numel() else h.new_zeros((0,), dtype=torch.long),
            "ms_batch": ms_b if ms_idx.numel() else h.new_zeros((0,), dtype=torch.long),
            "h_scalar": h,
            "n_ss": int(ss_idx.numel()),
            "n_ms": int(ms_idx.numel() // 2),
            "n_graphs": n_graphs,
        }

    @staticmethod
    def feff_atoms_xyz_to_ss_ms(
        atoms_xyz: torch.Tensor | "np.ndarray",
        nleg: torch.Tensor | "np.ndarray",
        *,
        device=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import numpy as np

        ax = np.asarray(
            atoms_xyz if not torch.is_tensor(atoms_xyz) else atoms_xyz.detach().cpu(),
            int,
        )
        nl = np.asarray(
            nleg if not torch.is_tensor(nleg) else nleg.detach().cpu(), int
        )
        ss, ms = [], []
        for row, n in zip(ax, nl):
            if int(n) == 2:
                ss.append(int(row[1]))
            elif int(n) == 3:
                ms.append((int(row[1]), int(row[2])))
        ss_t = torch.tensor(ss, dtype=torch.long, device=device)
        ms_t = (
            torch.tensor(ms, dtype=torch.long, device=device)
            if ms
            else torch.zeros((0, 2), dtype=torch.long, device=device)
        )
        return ss_t, ms_t

    def forward_feff_paths(
        self,
        data: Data,
        atoms_xyz: torch.Tensor,
        nleg: torch.Tensor,
        *,
        h_scalar: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        ss, ms = self.feff_atoms_xyz_to_ss_ms(atoms_xyz, nleg, device=data.pos.device)
        return self.forward_paths(data, ss, ms, h_scalar=h_scalar)

    def forward(self, data) -> torch.Tensor:
        ss = getattr(data, "ss_idx", None)
        ms = getattr(data, "ms_idx", None)
        if ss is None or ms is None:
            raise AttributeError(
                "Data needs ss_idx [n] and ms_idx [m,2] for path readout"
            )
        ss_b = getattr(data, "ss_batch", None)
        ms_b = getattr(data, "ms_batch", None)
        return self.forward_paths(data, ss, ms, ss_batch=ss_b, ms_batch=ms_b)["chi_tot"]
