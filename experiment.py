"""Main sweep: CJEPA vs baselines across confound strengths and seeds.

Methods:  vanilla, cjepa (learned DAG), oracle (ground-truth DAG + probes)
Confound: rho ∈ {0.0, 0.5, 0.8, 0.95, 1.0}
Seeds:    {0, 1, 2}

For each (method, rho, seed):
  - Train on confounded train set (confound=spurious, rho=rho)
  - Evaluate on clean test set (confound=none)
  - Record ID MSE, interventional MSE, counterfactual MSE, DAG SHD

Usage:
  python experiment.py --quick     # 1 seed, 2 rho values, short training (smoke test)
  python experiment.py             # full sweep (~5h on RTX 4060)
  python experiment.py --method cjepa --rho 0.8 --seed 0  # single run
"""
import os
import json
import time
import argparse
import torch
from torch.utils.data import DataLoader
from causal_mnist import CausalMNIST, GROUND_TRUTH_DAG
from cjepa import CJEPA, CJEPAConfig, cjepa_loss, encode_intervention
from baselines import VanillaJEPA, OracleCJEPA, vanilla_loss, oracle_loss
from metrics import (id_prediction_mse, interventional_extrapolation_mse,
                     counterfactual_accuracy, dag_structural_hamming_distance,
                     group_factor_alignment)


def collate(batch):
    import torch
    x_t = torch.stack([b[0] for b in batch])
    x_nat = torch.stack([b[1] for b in batch])
    x_do = torch.stack([b[2] for b in batch])
    f_t = {
        'c': torch.tensor([b[3]['c'] for b in batch], dtype=torch.long),
        's': torch.stack([b[3]['s'] for b in batch]),
        'p': torch.stack([b[3]['p'] for b in batch]),
    }
    f_tp1 = {
        'c': torch.tensor([b[4]['c'] for b in batch], dtype=torch.long),
        's': torch.stack([b[4]['s'] for b in batch]),
        'p': torch.stack([b[4]['p'] for b in batch]),
    }
    do_info_list = [b[5] for b in batch]
    return x_t, x_nat, x_do, f_t, f_tp1, do_info_list


def make_loader(confound, rho, length, seed, batch_size, synthetic_base=False,
                mode='train'):
    ds = CausalMNIST(mode=mode, confound=confound, rho=rho, length=length,
                     seed=seed, synthetic_base=synthetic_base)
    return ds, DataLoader(ds, batch_size=batch_size, shuffle=(mode == 'train'),
                          collate_fn=collate, num_workers=0, drop_last=False)


def train_one(method: str, rho: float, seed: int, n_steps: int, device,
              synthetic_base: bool, batch_size: int = 64, lr: float = 3e-4):
    """Train one (method, rho, seed) configuration; return model + training log."""
    torch.manual_seed(seed)
    cfg = CJEPAConfig()

    if method == 'vanilla':
        model = VanillaJEPA(cfg).to(device)
    elif method == 'cjepa':
        model = CJEPA(cfg).to(device)
    elif method == 'oracle':
        model = OracleCJEPA(cfg, GROUND_TRUTH_DAG.to(device)).to(device)
    else:
        raise ValueError(f'Unknown method: {method}')

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ds, loader = make_loader(confound='spurious' if rho > 0 else 'none', rho=rho,
                              length=n_steps * batch_size // 4,
                              seed=seed, batch_size=batch_size,
                              synthetic_base=synthetic_base, mode='train')

    log = []
    step = 0
    while step < n_steps:
        for x_t, x_nat, x_do, f_t, f_tp1, do_info_list in loader:
            if step >= n_steps:
                break
            x_t = x_t.to(device); x_nat = x_nat.to(device); x_do = x_do.to(device)
            actions = torch.stack([encode_intervention(di, device=device)
                                    for di in do_info_list])
            # Alternate natural target and do-intervened target
            tgt = x_nat if step % 2 == 0 else x_do
            if method == 'vanilla':
                loss, parts = vanilla_loss(model, x_t, tgt, actions, cfg)
            elif method == 'cjepa':
                loss, parts = cjepa_loss(model, x_t, tgt, actions, cfg)
            else:  # oracle
                f_t_dev = {k: v.to(device) for k, v in f_t.items()}
                loss, parts = oracle_loss(model, x_t, tgt, actions, f_t_dev, cfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 100 == 0:
                log.append({'step': step, 'loss': loss.item(), **parts})
            step += 1
    return model, log


def evaluate(model, device, synthetic_base, seed):
    """Evaluate on clean (confound=none) test data. Returns a dict of metrics."""
    _, loader = make_loader(confound='none', rho=0.0, length=1000,
                             seed=seed + 1000, batch_size=64,
                             synthetic_base=synthetic_base, mode='test')
    ds_test = loader.dataset
    id_mse = id_prediction_mse(model, loader,
                                 lambda di: encode_intervention(di, device=device),
                                 device=device)
    cf_mse = counterfactual_accuracy(model, loader,
                                       lambda di: encode_intervention(di, device=device),
                                       device=device)
    # DAG SHD: for vanilla, use a blank matrix; for others use the learned/fixed one
    if hasattr(model, 'soft_dag'):
        with torch.no_grad():
            A = model.soft_dag().cpu()
        shd = dag_structural_hamming_distance(A, GROUND_TRUTH_DAG, tau=0.3)
    else:
        shd = None
    return {'id_mse': id_mse, 'cf_mse': cf_mse, 'dag_shd': shd}


def run_sweep(args):
    device = torch.device('cuda' if torch.cuda.is_available() else
                           'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'Device: {device}')
    os.makedirs(args.out_dir, exist_ok=True)

    if args.quick:
        methods = ['vanilla', 'cjepa']
        rhos = [0.0, 0.95]
        seeds = [0]
        n_steps = 500
    else:
        methods = ['vanilla', 'cjepa', 'oracle']
        rhos = [0.0, 0.5, 0.8, 0.95, 1.0]
        seeds = [0, 1, 2]
        n_steps = args.n_steps

    if args.method is not None:
        methods = [args.method]
    if args.rho is not None:
        rhos = [args.rho]
    if args.seed is not None:
        seeds = [args.seed]

    results = []
    t0 = time.time()
    total_runs = len(methods) * len(rhos) * len(seeds)
    run_idx = 0
    for method in methods:
        for rho in rhos:
            for seed in seeds:
                run_idx += 1
                print(f'[{run_idx}/{total_runs}] {method} rho={rho} seed={seed} ...',
                      flush=True)
                t_start = time.time()
                try:
                    model, log = train_one(method, rho, seed, n_steps, device,
                                            args.synthetic_base, args.batch_size,
                                            args.lr)
                    metrics = evaluate(model, device, args.synthetic_base, seed)
                    entry = {'method': method, 'rho': rho, 'seed': seed,
                             'wall_s': time.time() - t_start,
                             'final_loss': log[-1]['loss'] if log else None,
                             **metrics}
                    print(f'   {entry}')
                    results.append(entry)
                except Exception as e:
                    print(f'   FAILED: {e}')
                    results.append({'method': method, 'rho': rho, 'seed': seed,
                                     'error': str(e)})

    out_path = os.path.join(args.out_dir, 'sweep_results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nTotal wall time: {time.time() - t0:.1f}s')
    print(f'Results saved to {out_path}')
    print_summary(results)


def print_summary(results):
    print('\n=== Summary ===')
    print(f'{"method":>10} {"rho":>5} {"seed":>4} {"id_mse":>10} {"cf_mse":>10} {"dag_shd":>8}')
    for r in results:
        if 'error' in r:
            print(f'{r["method"]:>10} {r["rho"]:>5} {r["seed"]:>4}  ERROR')
            continue
        shd = r.get('dag_shd', '-')
        print(f'{r["method"]:>10} {r["rho"]:>5} {r["seed"]:>4} '
              f'{r["id_mse"]:>10.4f} {r["cf_mse"]:>10.4f} {str(shd):>8}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out_dir', default='./runs')
    p.add_argument('--n_steps', type=int, default=3000)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--synthetic_base', action='store_true',
                   help='Use synthetic base images instead of MNIST (for air-gapped dry-run)')
    p.add_argument('--quick', action='store_true',
                   help='Smoke-test: 1 seed, 2 rho values, 500 steps')
    p.add_argument('--method', choices=['vanilla', 'cjepa', 'oracle'])
    p.add_argument('--rho', type=float)
    p.add_argument('--seed', type=int)
    args = p.parse_args()
    run_sweep(args)


if __name__ == '__main__':
    main()
