"""Causal MNIST-Variants: 3-factor generator with data-space interventions.

Factors:
  c ∈ {0,...,9}   Digit class (exogenous)
  s ∈ ℝ²          Style = (thickness_scale, slant)           — caused by c
  p ∈ ℝ²          Position = (offset_x, offset_y)            — caused by c

Ground-truth DAG:
  Digit → Style
  Digit → Position
  Style ⊥ Position  |  Digit                 (no direct edge)

Rendered image x := render(c, s, p).

Interventions are in DATA space: we re-render with one factor replaced.
For each training example we produce PAIRED triples:
  (x_t = render(c, s, p),
   x_{t+1}     = render(c, s', p')  where (s', p') are the natural "next step",
   x_{t+1}^do = render(c, s', p')  with ONE factor replaced by an external value)
The "natural next step" is: small random perturbation of factors consistent
with the DAG. The intervention breaks the DAG edge for one factor and sets
it to an exogenous value.

Confound modes (for the stress test):
  - 'none'   : factors are independent given c (the true DAG)
  - 'spurious': Style and Position are correlated via a HIDDEN confounder h
                during training, breaking "Style ⊥ Position | Digit".
                Test data has this correlation broken (ρ=0).

Usage:
  ds = CausalMNIST(root='./data', mode='train', confound='spurious', rho=0.8)
  (x_t, x_tp1_nat, x_tp1_do, factors_t, factors_tp1, do_info) = ds[i]
"""
import os
import math
import torch
import torch.nn.functional as F
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import Dataset


def _affine_matrix(thickness_scale, slant, offset_x, offset_y, size=28):
    """Build a 2x3 affine matrix for the given factors.
    thickness_scale controls scale (as proxy for "stroke thickness"); slant is a shear.
    offset_x, offset_y are translation (in pixels, will be normalized to [-1,1] for grid_sample).
    """
    # Normalize offsets to [-1, 1]
    tx = 2.0 * offset_x / size
    ty = 2.0 * offset_y / size
    sc = 1.0 / thickness_scale  # inverse because the matrix maps output → input
    sh = -slant                 # negated for standard shear direction
    return torch.tensor([[sc, sh, tx], [0.0, sc, ty]], dtype=torch.float32)


def _render(base_img, thickness_scale, slant, offset_x, offset_y):
    """Apply the affine transform determined by the factors to base_img.
    base_img: (1, 28, 28). Returns (1, 28, 28)."""
    theta = _affine_matrix(thickness_scale, slant, offset_x, offset_y).unsqueeze(0)
    grid = F.affine_grid(theta, size=(1, 1, 28, 28), align_corners=False)
    out = F.grid_sample(base_img.unsqueeze(0), grid, align_corners=False,
                        mode='bilinear', padding_mode='zeros')
    return out[0]


# Per-digit mean style and position (Digit → Style, Digit → Position mechanism)
# Chosen deterministically for reproducibility.
def _digit_means():
    rng = np.random.default_rng(42)
    style_means = rng.uniform(low=[0.7, -0.3], high=[1.3, 0.3], size=(10, 2))  # (thickness, slant)
    pos_means   = rng.uniform(low=[-4.0, -4.0], high=[4.0, 4.0], size=(10, 2))  # (ox, oy)
    return torch.tensor(style_means, dtype=torch.float32), torch.tensor(pos_means, dtype=torch.float32)


STYLE_MEANS, POS_MEANS = _digit_means()
STYLE_NOISE = 0.1
POS_NOISE   = 0.8
STEP_NOISE  = 0.3  # per-step perturbation for (x_t → x_{t+1})

INTERVENTION_KINDS = ['style', 'position']   # we intervene on one of these


class CausalMNIST(Dataset):
    """Yields paired triples for training CJEPA.

    Each sample is:
      x_t            : base image with factors (c, s_t, p_t)
      x_tp1_natural  : next image with (c, s_{t+1}, p_{t+1}), perturbed naturally
      x_tp1_do       : same but with one factor intervened to a new exogenous value
      factors_t      : (c, s_t, p_t)  as tensor
      factors_tp1    : (c, s_{t+1}, p_{t+1})  without intervention
      do_info        : dict {kind: 'style'|'position', value: tensor(2)}
    """

    def __init__(self, root='./data', mode='train', confound='none', rho=0.0,
                 length=10000, seed=0, synthetic_base=False):
        """synthetic_base=True uses random-blob base images instead of MNIST,
        for when MNIST download is blocked (sandbox/dry-run)."""
        assert confound in ('none', 'spurious')
        assert mode in ('train', 'test')
        self.mode = mode
        self.confound = confound
        self.rho = float(rho)
        self.length = length
        self.seed = seed
        self.synthetic_base = synthetic_base
        if not synthetic_base:
            tfm = transforms.Compose([transforms.ToTensor()])
            try:
                self.mnist = datasets.MNIST(root=root, train=(mode == 'train'),
                                             download=True, transform=tfm)
            except Exception as e:
                print(f'MNIST download failed ({e}); falling back to synthetic base.')
                self.synthetic_base = True
        if self.synthetic_base:
            # Generate a small pool of synthetic "digit-like" base images (10 classes)
            rng = np.random.default_rng(1234)
            pool = []
            for c in range(10):
                img = np.zeros((28, 28), dtype=np.float32)
                # Draw a random blob per class (deterministic per class)
                n_blobs = 3 + c % 4
                r_c = np.random.default_rng(1000 + c)
                for _ in range(n_blobs):
                    cx, cy = r_c.integers(6, 22), r_c.integers(6, 22)
                    radius = r_c.integers(2, 5)
                    for i in range(28):
                        for j in range(28):
                            if (i-cx)**2 + (j-cy)**2 < radius**2:
                                img[i, j] = 1.0
                pool.append(img)
            self._synthetic_pool = pool

    def __len__(self):
        return self.length

    def _sample_factors(self, c, rng):
        """Sample (s, p) given digit c, possibly with spurious correlation."""
        sm = STYLE_MEANS[c].numpy()
        pm = POS_MEANS[c].numpy()
        s = sm + rng.normal(size=2) * STYLE_NOISE
        p = pm + rng.normal(size=2) * POS_NOISE
        if self.confound == 'spurious' and self.mode == 'train':
            # Inject correlation via hidden confounder h: adds same noise to a component of s and p
            h = rng.normal(size=1)
            s[1] += self.rho * h[0] * 0.1   # slant shifted by h
            p[0] += self.rho * h[0] * 1.0   # ox shifted by h (scale-matched visually)
        return torch.tensor(s, dtype=torch.float32), torch.tensor(p, dtype=torch.float32)

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed * 10_000_000 + idx)
        if self.synthetic_base:
            c = int(rng.integers(0, 10))
            base_img = torch.from_numpy(self._synthetic_pool[c]).unsqueeze(0)
        else:
            mnist_idx = rng.integers(low=0, high=len(self.mnist))
            base_img, c = self.mnist[int(mnist_idx)]
            c = int(c)

        # Factors at time t
        s_t, p_t = self._sample_factors(c, rng)
        # Perturb to get t+1 "natural"
        s_tp1 = s_t + torch.tensor(rng.normal(size=2) * STEP_NOISE * STYLE_NOISE, dtype=torch.float32)
        p_tp1 = p_t + torch.tensor(rng.normal(size=2) * STEP_NOISE * POS_NOISE, dtype=torch.float32)

        # Intervention: replace one of (s, p) with a freshly-drawn exogenous value
        kind = INTERVENTION_KINDS[int(rng.integers(2))]
        if kind == 'style':
            new_val = torch.tensor(rng.uniform(low=[0.6, -0.35], high=[1.4, 0.35]), dtype=torch.float32)
            s_do = new_val
            p_do = p_tp1
        else:
            new_val = torch.tensor(rng.uniform(low=[-5.0, -5.0], high=[5.0, 5.0]), dtype=torch.float32)
            s_do = s_tp1
            p_do = new_val

        x_t = _render(base_img, s_t[0].item(), s_t[1].item(), p_t[0].item(), p_t[1].item())
        x_tp1_nat = _render(base_img, s_tp1[0].item(), s_tp1[1].item(),
                             p_tp1[0].item(), p_tp1[1].item())
        x_tp1_do = _render(base_img, s_do[0].item(), s_do[1].item(),
                            p_do[0].item(), p_do[1].item())

        factors_t   = {'c': c, 's': s_t, 'p': p_t}
        factors_tp1 = {'c': c, 's': s_tp1, 'p': p_tp1}
        do_info     = {'kind': kind, 'value': new_val}

        return x_t, x_tp1_nat, x_tp1_do, factors_t, factors_tp1, do_info


# Ground-truth DAG: edge from i to j means i → j.
#   row = source, col = target
#   indices: 0=Digit, 1=Style, 2=Position, 3=distractor-or-noise
GROUND_TRUTH_DAG = torch.tensor([
    [0.0, 1.0, 1.0, 0.0],  # Digit → {Style, Position}
    [0.0, 0.0, 0.0, 0.0],  # Style
    [0.0, 0.0, 0.0, 0.0],  # Position
    [0.0, 0.0, 0.0, 0.0],  # Distractor
], dtype=torch.float32)
FACTOR_NAMES = ['Digit', 'Style', 'Position', 'Distractor']
K_GROUPS = 4


if __name__ == '__main__':
    ds = CausalMNIST(root='./data', mode='train', confound='none', length=4)
    for i in range(4):
        x_t, x_nat, x_do, f_t, f_tp1, do_info = ds[i]
        print(f'sample {i}: c={f_t["c"]}, kind={do_info["kind"]}, '
              f'x_t shape {tuple(x_t.shape)}, values in [{x_t.min():.3f}, {x_t.max():.3f}]')
    print('Ground-truth DAG:')
    print(GROUND_TRUTH_DAG)
