"""Quick sanity dry-run: does CJEPA train for a few steps without NaN?
Verifies shapes, gradient flow, and that loss actually decreases."""
import torch
from torch.utils.data import DataLoader
from causal_mnist import CausalMNIST, GROUND_TRUTH_DAG
from cjepa import CJEPA, CJEPAConfig, cjepa_loss, encode_intervention


def collate(batch):
    x_t = torch.stack([b[0] for b in batch])
    x_nat = torch.stack([b[1] for b in batch])
    x_do = torch.stack([b[2] for b in batch])
    actions = torch.stack([encode_intervention(b[5]) for b in batch])
    return x_t, x_nat, x_do, actions


def main():
    torch.manual_seed(0)
    ds = CausalMNIST(mode='train', confound='none', length=512,
                     synthetic_base=True, seed=0)
    loader = DataLoader(ds, batch_size=16, shuffle=True, collate_fn=collate)

    cfg = CJEPAConfig()
    m = CJEPA(cfg)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)

    print('Initial DAG (no training):')
    with torch.no_grad():
        print(m.soft_dag())

    losses = []
    for step, (x_t, x_nat, x_do, a) in enumerate(loader):
        tgt = x_nat if step % 2 == 0 else x_do
        loss, parts = cjepa_loss(m, x_t, tgt, a, cfg)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % 4 == 0 or step == len(loader) - 1:
            print(f'step {step:3d}  total={loss.item():.4f}  '
                  f'pred={parts["pred"]:.4f}  l1={parts["l1"]:.4f}  '
                  f'acyc={parts["acyc"]:.4f}  sig={parts["sig"]:.4f}')

    print('\nFinal DAG:')
    with torch.no_grad():
        A = m.soft_dag()
        print(A)
        print(f'\nDiagnostic: max off-diagonal={A.max().item():.3f}, '
              f'min off-diagonal above threshold={A[A > 0.01].min().item():.3f}')
    print(f'\nLoss trajectory: first={losses[0]:.4f}, last={losses[-1]:.4f}, '
          f'delta={losses[-1] - losses[0]:+.4f}')
    print(f'\nGround truth DAG (for reference):')
    print(GROUND_TRUTH_DAG)


if __name__ == '__main__':
    main()
