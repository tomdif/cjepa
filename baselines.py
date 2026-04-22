"""Baselines for CJEPA evaluation.

Three variants, all at matched parameter count (~220k):
  1. VanillaJEPA — no latent group structure, no DAG. Same encoder + a single
     MLP predictor on the whole latent.
  2. CJEPA (learned DAG) — our main method. Defined in cjepa.py.
  3. OracleCJEPA — CJEPA with ground-truth DAG mask frozen, plus an auxiliary
     probing loss that aligns learned groups with ground-truth factors (strong
     supervision, used only for Oracle to make the fixed DAG meaningful).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from cjepa import SmallCNN, CJEPAConfig, sigreg, notears_h, CJEPA, GroupPredictor


class VanillaJEPA(nn.Module):
    """No causal structure: single latent, single predictor."""

    def __init__(self, cfg: CJEPAConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = SmallCNN(out_dim=cfg.d_latent, img_channels=cfg.img_channels)
        # Single predictor on the whole latent
        self.predictor = nn.Sequential(
            nn.Linear(cfg.d_latent + cfg.action_dim, cfg.pred_hidden * 2),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.pred_hidden * 2, cfg.pred_hidden * 2),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.pred_hidden * 2, cfg.d_latent),
        )

    def encode(self, x):
        return self.encoder(x)                       # (B, D)

    def forward(self, x_t, action):
        z_t = self.encode(x_t)
        inp = torch.cat([z_t, action], dim=1)
        z_hat = self.predictor(inp)
        # Return same shape convention as CJEPA for metric compatibility
        z_t_groups = z_t.view(-1, self.cfg.K, self.cfg.d_group)
        z_hat_groups = z_hat.view(-1, self.cfg.K, self.cfg.d_group)
        return z_t_groups, z_hat_groups


def vanilla_loss(model: VanillaJEPA, x_t, x_tp1, action, cfg: CJEPAConfig):
    z_t, z_hat = model(x_t, action)
    with torch.no_grad():
        z_tp1 = model.encode(x_tp1).view(-1, cfg.K, cfg.d_group)
    pred = F.mse_loss(z_hat, z_tp1)
    sig = sigreg(z_t.reshape(z_t.shape[0], -1), M=cfg.M_projections)
    total = pred + cfg.lambda_sigreg * sig
    return total, {'pred': pred.item(), 'l1': 0.0, 'acyc': 0.0, 'sig': sig.item()}


class OracleCJEPA(CJEPA):
    """CJEPA with fixed ground-truth DAG and auxiliary probing losses to align
    learned latent groups with ground-truth factors.

    Auxiliary probes (oracle-only supervision):
      - z_0 → digit class (10-way classification)
      - z_1 → style (2-dim regression)
      - z_2 → position (2-dim regression)
      - z_3 → free (distractor)
    """

    def __init__(self, cfg: CJEPAConfig, ground_truth_dag: torch.Tensor):
        super().__init__(cfg, fixed_dag=ground_truth_dag)
        # Probing heads (oracle supervision)
        self.probe_digit    = nn.Linear(cfg.d_group, 10)
        self.probe_style    = nn.Linear(cfg.d_group, 2)
        self.probe_position = nn.Linear(cfg.d_group, 2)

    def probe_losses(self, z_groups: torch.Tensor, factors: dict):
        """z_groups: (B, K, d_group). factors: dict of ground-truth (c, s, p) tensors."""
        z_digit, z_style, z_pos = z_groups[:, 0], z_groups[:, 1], z_groups[:, 2]
        digit_logits = self.probe_digit(z_digit)
        style_pred   = self.probe_style(z_style)
        pos_pred     = self.probe_position(z_pos)
        l_digit = F.cross_entropy(digit_logits, factors['c'])
        l_style = F.mse_loss(style_pred, factors['s'])
        l_pos   = F.mse_loss(pos_pred, factors['p'])
        return l_digit + l_style + l_pos


def oracle_loss(model: OracleCJEPA, x_t, x_tp1, action, factors_t, cfg: CJEPAConfig,
                lambda_probe: float = 1.0):
    z_t, z_hat = model(x_t, action)
    with torch.no_grad():
        z_tp1 = model.encode(x_tp1)
    pred = F.mse_loss(z_hat, z_tp1)
    sig = sigreg(z_t.reshape(z_t.shape[0], -1), M=cfg.M_projections)
    probe = model.probe_losses(z_t, factors_t)
    total = pred + cfg.lambda_sigreg * sig + lambda_probe * probe
    return total, {'pred': pred.item(), 'l1': 0.0, 'acyc': 0.0,
                   'sig': sig.item(), 'probe': probe.item()}


if __name__ == '__main__':
    cfg = CJEPAConfig()
    v = VanillaJEPA(cfg)
    n_v = sum(p.numel() for p in v.parameters())
    print(f'VanillaJEPA params: {n_v:,}')
    from causal_mnist import GROUND_TRUTH_DAG
    o = OracleCJEPA(cfg, GROUND_TRUTH_DAG)
    n_o = sum(p.numel() for p in o.parameters())
    print(f'OracleCJEPA params: {n_o:,}')
    c = CJEPA(cfg)
    n_c = sum(p.numel() for p in c.parameters())
    print(f'CJEPA params: {n_c:,}')
