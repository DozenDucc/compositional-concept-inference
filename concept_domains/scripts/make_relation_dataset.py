"""Generate the single-relation training set used by the composition-rule experiment.

12 training relations (6 ordered shape pairs x {right of, above}), n states per
relation, sampled with the object-rearrangement generator. The file has the
format of the released training_dataset.pkl ([states, conditions, dummy_cond]);
the conditioning vectors only identify the relation (their first entry is the
relation key read by object_rearrangement.get_task), since COIN conditions on
demonstrations, not on language.

    python scripts/make_relation_dataset.py --out_dir data/relations
"""
import argparse
import os
import pickle
import sys

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from diffuser.datasets import object_rearrangement as OR  # noqa: E402
from relation_tasks import RELATIONS, RELATION_KEYS, sample_relation_state  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out_dir', default='data/relations')
    ap.add_argument('--n_per_relation', type=int, default=1500)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    np.random.seed(args.seed)
    n = args.n_per_relation
    states, conds = [], []
    for idx, text in enumerate(RELATIONS):
        for _ in range(n):
            states.append(sample_relation_state(idx))
            c = np.zeros(768, dtype=np.float32)
            c[0] = RELATION_KEYS[idx]
            conds.append(c)
        print(f'relation {idx:2d} ({text}): {n} states')
    states = np.asarray(states, dtype=np.float32)
    conds = np.asarray(conds, dtype=np.float32)
    dummy = np.zeros(768, dtype=np.float32)

    assert [OR.get_task(c) for c in conds[::n]] == RELATIONS
    acc = [np.mean(OR.get_train_acc(states[i * n:(i + 1) * n], [RELATIONS[i]] * n)) for i in range(len(RELATIONS))]
    print('fraction of states satisfying their relation (training predicate):', np.round(acc, 3))

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, 'training_dataset.pkl')
    with open(path, 'wb') as f:
        pickle.dump([states, conds, dummy], f)
    print(f'wrote {states.shape} states to {path}')


if __name__ == '__main__':
    main()
