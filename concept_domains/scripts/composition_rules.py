"""Composition rules on the held-out compositions of object rearrangement.

Two trained relations are combined at inference time, with the trained models fixed:

  (i)   average   K=1 model: encode one demonstration set of each relation, average the
                  two latents, and denoise once.
  (ii)  sum       K=1 model: denoise with each latent and add the two noise predictions.
                  The sum is scaled by 1/2, so its magnitude matches the single latent the
                  K=1 model was trained with.
  (iii) one latent per concept
                  K=2 model: encode each demonstration set, take from each encoding the
                  latent that carries its relation (--relation_slot), and add the two noise
                  predictions, as the K=2 model does in training.

Which latent carries the relation is a property of the trained K=2 model, so it can
differ between trained models. --relation_slot sets it (default 1). With
--relation_slot auto it is chosen from all pairings of one latent of each demonstration
set, on a second demonstration set per relation (set 1) with --select_n generated states
per composition, so the choice does not use the demonstrations or samples it is scored on.

Conditioning on either relation alone ("parents") is also evaluated, together with the
success on the 12 training relations. For the K=2 model the script also reports every
cross-demonstration pairing of latents, from which the relation-carrying latent is read.

A generated state counts as a success for a composition only if both relations hold in
it (relaxed evaluation predicates of diffuser/datasets/object_rearrangement.py).

    python scripts/composition_rules.py --data_dir data/relations \\
        --k1_checkpoint <K=1 L=64 run>/state_100000.pt \\
        --k2_checkpoint <K=2 L=32 run>/state_100000.pt \\
        --n 1000 --out results/composition_rules.json

Demonstration states are drawn 4 per set, --demo_sets sets per relation, and set 0 of
each relation is used.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from diffuser.datasets.object_rearrangement import ObjectRearrangement  # noqa: E402
from diffuser.utils.serialization import load_set_encoder_checkpoint  # noqa: E402
from relation_tasks import (  # noqa: E402
    HELD_OUT_COMPOSITIONS, RELATIONS, normalize_states, relation_holds, sample_relation_state,
)

DEMOS_PER_SET = 4


def wilson_interval(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


class _ScaledDenoiser(torch.nn.Module):
    def __init__(self, model, scale):
        super().__init__()
        self.model, self.scale = model, scale

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs) * self.scale


@torch.no_grad()
def generate(diffusion, latents, n, eps_scale=1.0):
    """Sample n states conditioned on latents [1, S, L]; the S noise predictions are summed."""
    model = diffusion.model
    if eps_scale != 1.0:
        diffusion.model = _ScaledDenoiser(model, eps_scale)
    try:
        out = diffusion.p_sample_loop((n, diffusion.observation_dim), latents.repeat(n, 1, 1), verbose=False)
    finally:
        diffusion.model = model
    return out.trajectories.cpu().numpy()


class Evaluator:
    def __init__(self, diffusion, dataset, n_latents, n, seed):
        self.diffusion, self.dataset = diffusion, dataset
        self.n_latents, self.n, self.seed = n_latents, n, seed
        self.cell = 0

    def run(self, latents, relations, eps_scale=1.0):
        torch_seed = 10 ** 6 * self.seed + 10 ** 5 * self.n_latents + self.cell
        self.cell += 1
        torch.manual_seed(torch_seed)
        states = self.dataset.unnormalize(generate(self.diffusion, latents, self.n, eps_scale))
        holds = np.array([[relation_holds(s, RELATIONS[r]) for r in relations] for s in states])
        k = int(holds.all(axis=1).sum())
        row = {'success': k / self.n, 'k': k, 'n': self.n, 'ci95': wilson_interval(k, self.n),
               'torch_seed': torch_seed}
        if len(relations) == 2:
            row['success_a'], row['success_b'] = [float(v) for v in holds.mean(axis=0)]
        return row


def select_relation_latents(diffusion, encoder, dataset, demo_sets, n_latents, n, seed, device):
    """Choose (latent of demonstration A, latent of demonstration B) for rule (iii) on demo set 1."""
    scores = {}
    c = 0
    for i in range(n_latents):
        for j in range(n_latents):
            succ = []
            for a, b in HELD_OUT_COMPOSITIONS:
                with torch.no_grad():
                    za = encoder(torch.tensor(demo_sets[a][1][None], device=device))
                    zb = encoder(torch.tensor(demo_sets[b][1][None], device=device))
                torch.manual_seed(10 ** 6 * seed + 10 ** 5 * n_latents + 50000 + c)
                c += 1
                latents = torch.cat([za[:, i:i + 1], zb[:, j:j + 1]], 1)
                states = dataset.unnormalize(generate(diffusion, latents, n))
                succ.append(np.mean([relation_holds(st, RELATIONS[a]) and relation_holds(st, RELATIONS[b])
                                     for st in states]))
            scores[(i, j)] = float(np.mean(succ))
            print(f'[select] latent {i} of A + latent {j} of B: {scores[(i, j)]:.3f} (demo set 1, n={n})')
    best = max(scores, key=scores.get)
    return best, {f'a{i}_b{j}': v for (i, j), v in scores.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_dir', required=True,
                    help='Directory with the training_dataset.pkl both models were trained on '
                         '(defines the state normalization).')
    ap.add_argument('--k1_checkpoint', required=True, help='K=1 model checkpoint.')
    ap.add_argument('--k2_checkpoint', required=True, help='K=2 model checkpoint.')
    ap.add_argument('--n', type=int, default=1000, help='Generated states per cell.')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True, help='Output JSON path.')
    ap.add_argument('--relation_slot', default='1',
                    help="Index of the K=2 latent that carries the demonstrated relation (rule iii), "
                         "or 'auto' to select it on a second demonstration set.")
    ap.add_argument('--select_n', type=int, default=200,
                    help='Generated states per composition and candidate for --relation_slot auto.')
    ap.add_argument('--demo_sets', type=int, default=25,
                    help='Demonstration sets drawn per relation; set 0 is scored (set 1 is used by '
                         '--relation_slot auto). Changing it changes the draws.')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    dataset = ObjectRearrangement(dataset_path=os.path.join(args.data_dir, 'training_dataset.pkl'))
    obs_dim = dataset.observation_dim
    models = {}
    for name, path in [('k1', args.k1_checkpoint), ('k2', args.k2_checkpoint)]:
        models[name] = load_set_encoder_checkpoint(path, obs_dim, args.device)
    assert models['k1'][2] == 1 and models['k2'][2] == 2, 'expected a K=1 and a K=2 checkpoint'

    # one demonstration set per relation, shared by both models
    np.random.seed(args.seed)
    demo_sets = [[normalize_states(dataset, np.stack([sample_relation_state(r) for _ in range(DEMOS_PER_SET)]))
                  for _ in range(args.demo_sets)] for r in range(len(RELATIONS))]

    results = {'n': args.n, 'seed': args.seed, 'relation_slot': args.relation_slot,
               'k1_checkpoint': args.k1_checkpoint, 'k2_checkpoint': args.k2_checkpoint, 'models': {}}
    if args.relation_slot == 'auto':
        assert args.demo_sets >= 2, '--relation_slot auto needs --demo_sets >= 2'
        encoder, diffusion, n_latents, _ = models['k2']
        rule_iii, results['relation_slot_selection'] = select_relation_latents(
            diffusion, encoder, dataset, demo_sets, n_latents, args.select_n, args.seed, args.device)
    else:
        rule_iii = (int(args.relation_slot), int(args.relation_slot))
    results['rule_iii_latents'] = {'a': rule_iii[0], 'b': rule_iii[1]}
    print(f'rule (iii): latent {rule_iii[0]} of demonstration A + latent {rule_iii[1]} of demonstration B')
    for name, (encoder, diffusion, n_latents, latent_dim) in models.items():
        with torch.no_grad():
            z = [encoder(torch.tensor(demo_sets[r][0][None], device=args.device)) for r in range(len(RELATIONS))]
        ev = Evaluator(diffusion, dataset, n_latents, args.n, args.seed)
        out = {'K': n_latents, 'L': latent_dim, 'training_relations': {}, 'compositions': {}}
        print(f'\n== {name}: K={n_latents}, L={latent_dim} ==')
        for r, text in enumerate(RELATIONS):
            row = ev.run(z[r], [r])
            out['training_relations'][text] = row
            print(f'[cell {ev.cell - 1:2d}] {text:26s} {row["success"]:.3f}')
        for a, b in HELD_OUT_COMPOSITIONS:
            za, zb = z[a], z[b]
            cells = {'parent_a': (za, 1.0), 'parent_b': (zb, 1.0),
                     'average': ((za + zb) / 2, 1.0),
                     'sum': (torch.cat([za, zb], 1), n_latents / (2.0 * n_latents))}
            if n_latents > 1:
                for i in range(n_latents):
                    for j in range(n_latents):
                        cells[f'latents_a{i}_b{j}'] = (torch.cat([za[:, i:i + 1], zb[:, j:j + 1]], 1), 1.0)
            key = f'{RELATIONS[a]} AND {RELATIONS[b]}'
            out['compositions'][key] = {}
            for cname, (latents, scale) in cells.items():
                row = ev.run(latents, [a, b], eps_scale=scale)
                out['compositions'][key][cname] = row
                print(f'[cell {ev.cell - 1:2d}] {key:54s} {cname:14s} {row["success"]:.3f} '
                      f'(a {row["success_a"]:.3f}, b {row["success_b"]:.3f})')
        results['models'][name] = out

    table = {}
    for key in results['models']['k1']['compositions']:
        k1 = results['models']['k1']['compositions'][key]
        k2 = results['models']['k2']['compositions'][key]
        table[key] = {
            'parent_a': k1['parent_a']['success'],
            'parent_b': k1['parent_b']['success'],
            'rule_i_average': k1['average']['success'],
            'rule_ii_sum': k1['sum']['success'],
            'rule_iii_one_latent_per_concept': k2[f'latents_a{rule_iii[0]}_b{rule_iii[1]}']['success'],
        }
    cols = list(next(iter(table.values())).keys())
    table['mean'] = {c: float(np.mean([table[k][c] for k in list(table)])) for c in cols}
    results['table'] = table

    print('\n== Composition rules (success, n=%d per cell) ==' % args.n)
    print(f'{"held-out composition":54s} ' + ' '.join(f'{c[:14]:>14s}' for c in cols))
    for key, row in table.items():
        print(f'{key:54s} ' + ' '.join(f'{row[c]:14.3f}' for c in cols))
    for name in ('k1', 'k2'):
        accs = [v['success'] for v in results['models'][name]['training_relations'].values()]
        print(f'training relations, {name}: mean {np.mean(accs):.4f}, min {np.min(accs):.3f}')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=1)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
