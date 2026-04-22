"""CJEPA v0: Causal Joint-Embedding Predictive Architecture.

Architecture:
  encoder: (B, 1, 28, 28) → z ∈ (B, D), where D = K * d_group
  latent groups: z = concat(z_1, ..., z_K)
  learned DAG: A ∈ (K, K), soft mask with sigmoid; acyclicity enforced via NoTEARS.
  predictor: per-group MLP f_i(masked_parents(z), a) → \hat{z}_i^{t+1}

Loss:
  L = L_pred + λ_1 * |A|_1 + λ_2 * h(A) + λ_3 * SIGReg(z)

SIGReg: isotropic-Gaussian regularizer via random 1D projections (cf. LeWorldModel).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class CJEPAConfig:
    img_size: int = 28
    img_channels: int = 1
    K: int = 4                    # number of latent groups
    d_group: int = 8              # dim per group
    action_dim: int = 4           # intervention/action embedding dim (kind + value)
    pred_hidden: int = 64
    dag_tau: float = 0.3          # threshold for reporting edges (soft mask kept for training)
    lambda_l1: float = 1e-3
    lambda_acyc: float = 1e-1
    lambda_sigreg: float = 1e-2
    M_projections: int = 64       # number of random projections for SIGReg
    @property
    def d_latent(self) -> int:
        return self.K * self.d_group


class SmallCNN(nn.Module):
    """Encoder: 28x28 → D. Kept deliberately tiny for iteration speed."""

    def __init__(self, out_dim: int, img_channels: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(img_channels, 32, kernel_size=3, stride=2, padding=1),  # 14
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),              # 7
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),              # 4
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def notears_h(A: torch.Tensor) -> torch.Tensor:
    """NoTEARS differentiable acyclicity: h(A) = tr(exp(A * A)) - K.
    A is (K, K). For our soft mask we use (sigmoid(A))**2 as the positive matrix."""
    K = A.shape[0]
    M = A * A
    # tr(exp(M)) — built via eigh is numerically cleaner for small K
    # For K ≤ 8, use torch.matrix_exp.
    E = torch.matrix_exp(M)
    return torch.trace(E) - K


class GroupPredictor(nn.Module):
    """One MLP per latent group, taking masked-parent latent + action → next group latent."""

    def __init__(self, K: int, d_group: int, action_dim: int, hidden: int = 64):
        super().__init__()
        self.K = K
        self.d_group = d_group
        # Each group takes (K * d_group + action_dim) features (masked by DAG parents)
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(K * d_group + action_dim, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, d_group),
            ) for _ in range(K)
        ])

    def forward(self, z_groups: torch.Tensor, action: torch.Tensor, A_soft: torch.Tensor):
        """z_groups: (B, K, d_group). action: (B, action_dim).
        A_soft: (K, K) soft DAG mask (row=source, col=target).
        Returns (B, K, d_group).
        """
        B = z_groups.shape[0]
        out = []
        for i in range(self.K):
            # mask: group j contributes to group i if A_soft[j, i] > 0
            mask = A_soft[:, i].view(1, self.K, 1)                 # (1, K, 1)
            masked_groups = z_groups * mask                        # (B, K, d_group)
            flat = masked_groups.reshape(B, -1)                    # (B, K*d_group)
            inp = torch.cat([flat, action], dim=1)
            out.append(self.mlps[i](inp))
        return torch.stack(out, dim=1)                             # (B, K, d_group)


def sigreg(z: torch.Tensor, M: int = 64) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularizer (Maes et al. 2026).
    z: (B, D). Returns scalar ≥ 0 measuring non-Gaussianity via moment proxy.
    Requires B >= 2 to compute std."""
    B, D = z.shape
    if B < 2:
        return torch.tensor(0.0, device=z.device)
    U = torch.randn(M, D, device=z.device)
    U = U / (U.norm(dim=1, keepdim=True) + 1e-8)
    h = z @ U.t()                                  # (B, M)
    h_mean = h.mean(dim=0, keepdim=True)
    h_std = h.std(dim=0, keepdim=True, unbiased=False) + 1e-6
    hs = (h - h_mean) / h_std
    m3 = (hs ** 3).mean(dim=0)
    m4 = (hs ** 4).mean(dim=0)
    return (m3 ** 2).mean() + ((m4 - 3.0) ** 2).mean()


class CJEPA(nn.Module):
    def __init__(self, cfg: CJEPAConfig, fixed_dag: Optional[torch.Tensor] = None):
        super().__init__()
        self.cfg = cfg
        self.encoder = SmallCNN(out_dim=cfg.d_latent, img_channels=cfg.img_channels)
        # DAG params: logits that become soft mask via sigmoid
        if fixed_dag is None:
            self.dag_logits = nn.Parameter(torch.randn(cfg.K, cfg.K) * 0.1)
            self.use_learned_dag = True
        else:
            # Oracle mode: DAG is fixed, not a parameter
            self.register_buffer('fixed_dag', fixed_dag.float())
            self.use_learned_dag = False
        self.predictor = GroupPredictor(cfg.K, cfg.d_group, cfg.action_dim, cfg.pred_hidden)

    def soft_dag(self) -> torch.Tensor:
        if self.use_learned_dag:
            # Zero out diagonal (no self-loops)
            A = torch.sigmoid(self.dag_logits)
            A = A * (1.0 - torch.eye(self.cfg.K, device=A.device))
            return A
        return self.fixed_dag

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, 28, 28) → z_groups (B, K, d_group)."""
        z = self.encoder(x)
        return z.view(-1, self.cfg.K, self.cfg.d_group)

    def forward(self, x_t: torch.Tensor, action: torch.Tensor):
        """x_t: (B,1,28,28); action: (B, action_dim).
        Returns:
          z_t: (B, K, d_group)
          z_hat_tp1: (B, K, d_group)    predicted next latent
        """
        z_t = self.encode(x_t)
        A = self.soft_dag()
        z_hat_tp1 = self.predictor(z_t, action, A)
        return z_t, z_hat_tp1


def cjepa_loss(model: CJEPA, x_t: torch.Tensor, x_tp1: torch.Tensor, action: torch.Tensor,
               cfg: CJEPAConfig):
    z_t, z_hat_tp1 = model(x_t, action)
    with torch.no_grad():
        z_tp1_target = model.encode(x_tp1)   # stop-grad target
    pred_loss = F.mse_loss(z_hat_tp1, z_tp1_target)
    # Regularizers
    A = model.soft_dag()
    l1_loss = A.abs().mean()
    acyc_loss = notears_h(A) if model.use_learned_dag else torch.tensor(0.0, device=A.device)
    sig_loss = sigreg(z_t.reshape(z_t.shape[0], -1), M=cfg.M_projections)
    total = (pred_loss
             + cfg.lambda_l1 * l1_loss
             + cfg.lambda_acyc * acyc_loss
             + cfg.lambda_sigreg * sig_loss)
    return total, {
        'pred': pred_loss.item(),
        'l1': l1_loss.item(),
        'acyc': acyc_loss.item() if isinstance(acyc_loss, torch.Tensor) else acyc_loss,
        'sig': sig_loss.item(),
    }


def encode_intervention(do_info: dict, action_dim: int = 4, device='cpu'):
    """Encode an intervention as an action vector.
    Simple encoding: [1, 0] for style / [0, 1] for position, then 2 dims of value (clamped).
    """
    kind_onehot = torch.tensor([1.0, 0.0] if do_info['kind'] == 'style' else [0.0, 1.0])
    value = do_info['value']
    v = value / (value.abs().max() + 1e-6)  # normalize to [-1,1]
    return torch.cat([kind_onehot, v]).to(device)


if __name__ == '__main__':
    cfg = CJEPAConfig()
    m = CJEPA(cfg)
    x = torch.randn(8, 1, 28, 28)
    a = torch.randn(8, cfg.action_dim)
    z_t, z_hat = m(x, a)
    print(f'z_t shape = {tuple(z_t.shape)}, z_hat shape = {tuple(z_hat.shape)}')
    print(f'soft DAG:\n{m.soft_dag()}')
    n_params = sum(p.numel() for p in m.parameters())
    print(f'Total parameters: {n_params:,}')
