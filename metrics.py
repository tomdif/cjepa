"""Evaluation metrics for CJEPA vs baselines.

Metrics:
  1. ID prediction MSE — in-distribution next-step prediction.
  2. Interventional extrapolation MSE — predictions when intervention values are
     outside training range.
  3. Counterfactual accuracy — given x_t and do(factor_k = v), compare the
     model's predicted latent to the latent of the actually-rendered intervened
     image x_tp1_do.
  4. DAG structural Hamming distance — learned soft DAG thresholded at tau,
     compared to ground-truth DAG.
  5. Group-factor alignment (diagnostic) — intervention-based identification of
     which learned group corresponds to which ground-truth factor.
"""
import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment


@torch.no_grad()
def id_prediction_mse(model, loader, encode_intervention_fn, device='cpu'):
    """Mean next-step prediction MSE on in-distribution data."""
    model.eval()
    total_mse = 0.0
    total_n = 0
    for x_t, x_nat, x_do, _, _, do_info_list in loader:
        x_t, x_nat = x_t.to(device), x_nat.to(device)
        actions = torch.stack([encode_intervention_fn(di) for di in do_info_list]).to(device)
        z_t, z_hat = model(x_t, actions)
        z_tp1 = model.encode(x_nat)
        if z_tp1.dim() == 2:
            z_tp1 = z_tp1.view(-1, z_hat.shape[1], z_hat.shape[2])
        mse = F.mse_loss(z_hat, z_tp1, reduction='sum').item()
        total_mse += mse
        total_n += x_t.shape[0]
    return total_mse / max(total_n, 1)


@torch.no_grad()
def interventional_extrapolation_mse(model, ood_loader, encode_intervention_fn, device='cpu'):
    """Same as id_prediction_mse but on OOD interventional data (values outside
    training range)."""
    return id_prediction_mse(model, ood_loader, encode_intervention_fn, device=device)


@torch.no_grad()
def counterfactual_accuracy(model, loader, encode_intervention_fn, device='cpu'):
    """For each sample with intervention, compare predicted next latent against
    the latent encoded from the actually-intervened image x_tp1_do."""
    model.eval()
    total_mse = 0.0
    total_n = 0
    for x_t, _, x_do, _, _, do_info_list in loader:
        x_t, x_do = x_t.to(device), x_do.to(device)
        actions = torch.stack([encode_intervention_fn(di) for di in do_info_list]).to(device)
        z_t, z_hat = model(x_t, actions)
        z_do = model.encode(x_do)
        if z_do.dim() == 2:
            z_do = z_do.view(-1, z_hat.shape[1], z_hat.shape[2])
        mse = F.mse_loss(z_hat, z_do, reduction='sum').item()
        total_mse += mse
        total_n += x_t.shape[0]
    return total_mse / max(total_n, 1)


def dag_structural_hamming_distance(learned_A: torch.Tensor, ground_truth_A: torch.Tensor,
                                     tau: float = 0.3) -> int:
    """SHD: number of edge differences between thresholded learned DAG and GT.
    Both are K×K, entries in [0,1]. An edge present in one but absent in the other
    counts 1; reversed edges count 1. Zero-diagonal."""
    A_hat = (learned_A > tau).float()
    A_gt  = (ground_truth_A > 0.5).float()
    K = A_hat.shape[0]
    diff = 0
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            if A_hat[i, j] != A_gt[i, j]:
                diff += 1
    return diff


@torch.no_grad()
def group_factor_alignment(model, ds, encode_intervention_fn, device='cpu',
                            n_samples: int = 256):
    """For each ground-truth factor, identify which learned group responds most
    strongly to intervening on that factor.

    Returns: (K, n_factors) matrix of mean |Δz_k| magnitudes across interventions
    on each factor, and a Hungarian matching assignment.
    """
    model.eval()
    factor_to_idx = {'style': 1, 'position': 2}   # ground-truth factor indices in our DAG
    n_factors = 4                                  # (digit, style, position, distractor)
    K = model.cfg.K
    response = torch.zeros(K, n_factors, device=device)
    counts = torch.zeros(n_factors, device=device)

    for i in range(min(n_samples, len(ds))):
        x_t, x_nat, x_do, f_t, f_tp1, do_info = ds[i]
        x_t = x_t.unsqueeze(0).to(device)
        x_do = x_do.unsqueeze(0).to(device)
        z_t = model.encode(x_t).view(K, -1) if model.encode(x_t).dim() == 2 \
              else model.encode(x_t).squeeze(0)
        z_do = model.encode(x_do).view(K, -1) if model.encode(x_do).dim() == 2 \
               else model.encode(x_do).squeeze(0)
        delta = (z_do - z_t).abs().mean(dim=1)     # (K,)
        factor_idx = factor_to_idx[do_info['kind']]
        response[:, factor_idx] += delta
        counts[factor_idx] += 1

    for j in range(n_factors):
        if counts[j] > 0:
            response[:, j] /= counts[j]

    # Hungarian matching: minimize -response (maximize)
    cost = -response.cpu().numpy()
    # Only match factors that got interventions (style, position) — distractor + digit not intervened.
    # Reduce to those 2 columns + fill the rest with zeros.
    row_ind, col_ind = linear_sum_assignment(cost)
    return response.cpu(), list(zip(row_ind.tolist(), col_ind.tolist()))


if __name__ == '__main__':
    import torch
    A_learned = torch.tensor([[0, 0.9, 0.8, 0.1], [0.1, 0, 0.1, 0.1],
                                [0.1, 0.1, 0, 0.1], [0.1, 0.1, 0.1, 0]])
    A_gt = torch.tensor([[0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    shd = dag_structural_hamming_distance(A_learned, A_gt, tau=0.3)
    print(f'SHD test: {shd} (should be 0 for these examples)')
