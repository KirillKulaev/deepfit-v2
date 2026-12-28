# DeepFit-V2

**DeepFit-V2: A Foundation Model for K- and L-Edge X-ray Absorption Spectroscopy Fine-Tuned on Experimental Database**

DeepFit-V2 predicts XAFS spectra from atomic structure.

- **DeepFit-XANES**: equivariant network for K, L1, L2 and L3 edges. Dual heads predict the background correction and the fine structure chi. Pretrained on simulated spectra and fine-tuned on experimental spectra.
- **DeepFit-EXAFS**: MACE path readout for undamped single- and multiple-scattering chi up to k = 20 1/Angstrom.
- **Debye-Waller**: a MACE Hessian gives path mean-square relative displacements. Molecules use MACE-Polar-medium; periodic solids use MACE-MatPES. Each path is damped by exp(-2 k^2 sigma_p^2) before summation.
- **Stitch**: the XANES spectrum and the damped path chi are joined near k = 6 1/Angstrom.

## Install

```bash
git clone <this-repository>
cd deepfit-v2
python -m pip install -r requirements.txt
python -m pip install -e .
```

Python 3.10 or newer. A GPU is optional. `torch` is pinned below 2.16 because `mace-torch` depends on `e3nn` 0.4.4, which calls `torch.jit.script`. The stitch example computes a MACE-Polar Hessian, which needs `graph_longrange`. The first Hessian run downloads the Polar checkpoint.

On Linux, PyPI installs the CUDA build of `torch`. That build also runs on CPU, and `pip` pulls its CUDA libraries. For a CPU-only install:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Examples

```bash
python -m pip install jupyter nbclient ipykernel
jupyter notebook examples/
```

The notebooks already contain saved outputs and figures.

| Notebook | What it does |
| --- | --- |
| `examples/spectra_prediction.ipynb` | Fe(terpy) ground and high-spin geometries vs experimental Fe K-edge spectra |
| `examples/exafs_stitch.ipynb` | Path EXAFS of Fe(terpy), with Hessian Debye-Waller damping, stitched onto the XANES prediction and compared with experiment |
| `examples/structure_ranking.ipynb` | Rank the Co-B632 scXRD geometry and Architector alternatives against the experimental Co K-edge spectrum in mu(E) and chi k^2 after the EXAFS stitch |

## Quick start

```python
from model import predict_xanes

pred = predict_xanes("data/examples/fe_terpy/Fe_terpy_GS.xyz", element="Fe", edge="K")
print(pred["e"].shape, pred["mu_flat"].shape)
```

Weights ship with the package under `model/weights/`.

## Data

Training HDF5 files are listed in `data/README.md`. They are too large for GitHub and will be provided on Zenodo.

## Citation

If you use DeepFit-V2, please cite the paper:

> DeepFit-V2: A Foundation Model for K- and L-Edge X-ray Absorption Spectroscopy Fine-Tuned on Experimental Database

## License

Apache 2.0
