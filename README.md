# neural-net-mapper

[![CI](https://github.com/imjbassi/neural-net-mapper/actions/workflows/ci.yml/badge.svg)](https://github.com/imjbassi/neural-net-mapper/actions/workflows/ci.yml)

Trains an MLP on a synthetic shapes dataset (circles, squares, triangles) and renders an animated map of its inner workings: neuron activations, weight signs and magnitudes, dropout, predictions, and live loss/accuracy curves.

![Training animation demo](assets/demo_animation.gif)

*The network learning to classify randomly placed outline shapes over 80 epochs. Blue edges = positive weights, red = negative; node color/size = activation; orange ring = neuron dropped by dropout.*

## Quick Start

Requires Python 3.11+; dependencies are pinned in [requirements.txt](requirements.txt) (torch 2.14.0, NumPy 2.4.2, Matplotlib 3.10.8, Pillow 12.1.1, scikit-learn 1.9.0).

```bash
pip install -r requirements.txt
python -m src.main                  # train + render outputs/animation.mp4 (or .gif)
python -m src.main --render-only    # re-render from saved snapshots
```

On a CPU-only machine, install the CPU torch wheel first so the CUDA build is not pulled in:

```bash
pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

MP4 export uses system ffmpeg, the `imageio-ffmpeg` bundled binary (`pip install imageio-ffmpeg==0.6.0`), or falls back to GIF.

## Configuration

All options are CLI flags — see `python -m src.main --help`. The most useful:

| Flag | Default | Description |
|------|---------|-------------|
| `--epochs`, `--sample-every` | 60, 5 | Training length and snapshot frequency |
| `--hidden-sizes` | 128 64 | Hidden layer sizes |
| `--dropout`, `--lr`, `--batch-size`, `--seed` | 0.3, 3e-4, 32, 42 | Training hyperparameters |
| `--uncentered`, `--outline`, `--jitter` | off, off, 2 | Dataset difficulty |
| `--theme` | light | `light`, `dark` (neon glow), or `paper` (academic style) |
| `--smooth`, `--fps`, `--dpi` | 1, 2, 120 | Frame interpolation and output quality |
| `--format`, `--output-dir`, `--save-frame` | mp4, outputs, off | Output options |

Reproduce the demo above:

```bash
python -m src.main --epochs 80 --sample-every 1 --n-per-class 400 \
    --uncentered --outline --theme paper --smooth 4 --fps 24 --dpi 150
```

## Snapshot format and safety

Training writes `outputs/snapshots.npz` in a safe, versioned format (format version 2), implemented in [src/snapshots.py](src/snapshots.py):

- activations, weights, loss/accuracy histories, the input image and dropout masks are stored as plain numeric NumPy arrays;
- epochs, labels, predictions, class names, layer sizes and array counts are stored as a JSON document under the `metadata_json` key;
- a `format_version` key identifies the format.

The archive is always loaded with `np.load(..., allow_pickle=False)`. No Python object arrays are written or read, so a downloaded or swapped snapshot file cannot execute code when rendered.

Snapshots are loaded by `--render-only` and by `python -m src.visualize --input <path>`. Files written by older versions of this project used a pickled object array; those files are **rejected with a clear error and are never unpickled**. If you see that error, re-run training with the current version to regenerate `outputs/snapshots.npz`.

## Development

```bash
pip install -r requirements.txt
pip install pytest==9.1.1
pytest
```

The suite (72 tests) covers dataset generation, the model, an end-to-end training run, rendering, the CLI, and the snapshot format (round-trip, no-pickle archive checks, rejection of legacy pickled files without executing their payload, malformed/unsupported archives, and the CLI error path). It runs in CI on every push for Python 3.11 and 3.14 with pinned dependencies. Notable implementation details: inputs are standardized with global train-set statistics only (no leakage, no per-pixel blow-ups), and the dropout-mask capture pass is RNG-isolated so snapshots never perturb training.

## License

- **Code** (`src/`, `data/`, `tests/`, `.github/`): MIT, see [LICENSE](LICENSE).
- **Documentation, figures and generated data** (this README, `assets/`, and any generated dataset or snapshot outputs): CC BY 4.0, see [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0).

Copyright (c) 2026 Jaiveer Bassi.
