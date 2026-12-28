"""DeepFit-V2: K- and L-edge XAFS spectra from atomic structure."""

import torch

_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)


torch.load = _torch_load_compat

from .xanes import compare_to_experiment, load_xanes, predict_xanes

__version__ = "2.0.0"
__all__ = [
    "load_xanes",
    "predict_xanes",
    "compare_to_experiment",
    "load_exafs",
    "predict_exafs",
    "path_debye_waller",
    "stitch_spectrum",
]


def __getattr__(name):
    if name in ("load_exafs", "predict_exafs"):
        from .exafs import load_exafs, predict_exafs

        return {"load_exafs": load_exafs, "predict_exafs": predict_exafs}[name]
    if name == "stitch_spectrum":
        from .stitch import stitch_spectrum

        return stitch_spectrum
    if name == "path_debye_waller":
        from .debye_waller import path_debye_waller

        return path_debye_waller
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
