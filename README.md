# CJEPA — Causal Joint-Embedding Predictive Architecture

A minimal test of the thesis: **does constraining a JEPA's latent space to carry an explicit causal-DAG structure, learned jointly with the encoder and predictor, produce representations that generalize better under intervention than a vanilla JEPA of matched capacity?**

Combines ideas from:
- **JEPA** (LeCun) — self-supervised prediction in abstract representation space
- **Causal AI** (Pearl) — interventional/counterfactual reasoning via structural causal models
- **CAG** — locally-finite poset machinery for causal order structure

## Experiment design

Three-factor "Causal MNIST-Variants":
- Digit → Style (thickness, slant)
- Digit → Position (offset_x, offset_y)
- Style ⊥ Position | Digit (no direct edge)

**Paired interventional data**: each sample gives `(x_t, x_{t+1}^{natural}, x_{t+1}^{do})` — same starting state, two next steps, one with an intervention in data space on Style or Position.

**Spurious-correlation stress test**: during training, Style and Position are artificially correlated via a hidden confounder `h` with strength ρ ∈ {0, 0.5, 0.8, 0.95, 1.0}. Test set has ρ = 0.

**Methods compared** (all ~220k params):
- `vanilla` — JEPA with a single flat latent, no DAG
- `cjepa` — learned K=4 grouped latent + soft DAG mask (NoTEARS acyclicity) + per-group predictors
- `oracle` — CJEPA with the ground-truth DAG mask frozen, plus auxiliary probing losses that align latent groups with ground-truth factors

**Metrics**:
- ID prediction MSE (in-distribution)
- Interventional extrapolation MSE (OOD intervention values)
- Counterfactual accuracy (predicted latent vs encoded intervened image)
- DAG structural Hamming distance vs ground truth
- Group-factor alignment diagnostic

## Outcomes

| Outcome | Interpretation | Next step |
|---|---|---|
| CJEPA ≈ Oracle ≫ Vanilla | DAG structure helps and can be learned | Scale to video |
| Oracle ≫ CJEPA ≈ Vanilla | DAG helps but learning it is the bottleneck | Invariant-prediction / do-data |
| CJEPA ≈ Vanilla ≈ Oracle | DAG doesn't help at this scale | Thesis wrong; pivot |

Critically, the **spurious-correlation sweep** disambiguates: if Vanilla collapses at high ρ while CJEPA survives, we have evidence the DAG structure actually ignores the shortcut.

## Install

```bash
git clone https://github.com/tomdif/cjepa.git
cd cjepa
pip install -r requirements.txt
```

Tested with Python 3.9+, PyTorch 2.0+, torchvision, numpy, scipy.

## Quick smoke test (CPU, ~1 min)

```bash
python dry_run.py                       # 32 steps, verifies shapes + loss decrease
python experiment.py --quick --synthetic_base   # ~5 min, tiny sweep without MNIST
```

## Full sweep (RTX 4060 or similar, ~5 h)

```bash
python experiment.py --n_steps 3000
# Output: ./runs/sweep_results.json + summary table
```

60 runs total: 3 methods × 5 confound levels × 3 seeds, ~5 min per run on RTX 4060.

## Single-run examples

```bash
# Train CJEPA at ρ=0.8, seed=0, with MNIST (default)
python experiment.py --method cjepa --rho 0.8 --seed 0 --n_steps 3000

# Train on synthetic images (no internet needed)
python experiment.py --method cjepa --rho 0.8 --seed 0 --synthetic_base
```

## File layout

| File | Purpose |
|---|---|
| `causal_mnist.py` | 3-factor generator, paired interventional data, confound modes, synthetic-base fallback |
| `cjepa.py` | Encoder + grouped latent + learned DAG + per-group predictor + SIGReg |
| `baselines.py` | VanillaJEPA + OracleCJEPA (with probing heads) |
| `metrics.py` | ID MSE, counterfactual MSE, DAG-SHD, group-factor alignment |
| `experiment.py` | Sweep runner (methods × ρ × seeds) |
| `dry_run.py` | 32-step sanity check |

## Status

v0 is minimal and prototype-quality. If outcome 1 or 2 lands:
- Upgrade encoder to small ViT for video-scaling path
- Add CAG-specific inductive biases (antitone boundary functions, spectral gap)
- Add Lean 4 verification of structural constraints
- Scale to physics-simulation benchmarks

## License

MIT
