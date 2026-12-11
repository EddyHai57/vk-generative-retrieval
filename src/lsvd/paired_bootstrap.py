"""Compare two per-query @200 archives with a paired user bootstrap."""

import argparse
import json
from pathlib import Path

import numpy as np

from .evaluation import _interval, _scores


def _compare(base, new, base_rows, new_rows, target_key, hit_key, replicates, seed):
    base_counts = base[target_key][base_rows]
    new_counts = new[target_key][new_rows]
    active = (base_counts > 0) & (new_counts > 0)
    if not active.any():
        return dict(n_users=0, base_macro_capped=None, new_macro_capped=None,
                    difference=None, ci95=None)

    k = 200
    base_hits = np.minimum(base[hit_key][base_rows][active], k)
    new_hits = np.minimum(new[hit_key][new_rows][active], k)
    base_scores = _scores(base_counts[None, active], base_hits[None, None, :], (k,))[0, 0]
    new_scores = _scores(new_counts[None, active], new_hits[None, None, :], (k,))[0, 0]
    differences = new_scores - base_scores
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates)
    for index in range(replicates):
        draws[index] = rng.choice(differences, size=len(differences), replace=True).mean()
    return dict(n_users=len(differences), base_macro_capped=float(base_scores.mean()),
                new_macro_capped=float(new_scores.mean()), difference=float(differences.mean()),
                ci95=_interval(draws))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--new', type=Path, required=True)
    parser.add_argument('--replicates', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=2026111301)
    args = parser.parse_args(argv)

    with np.load(args.base, allow_pickle=False) as base, np.load(args.new, allow_pickle=False) as new:
        users, base_rows, new_rows = np.intersect1d(
            base['user_ids'], new['user_ids'], assume_unique=True, return_indices=True,
        )
        # Both archives must come from the same frozen query set and targets.
        if len(users) != len(base['user_ids']) or len(users) != len(new['user_ids']):
            raise ValueError('base and new archives cover different query users')
        for key in ('main_targets', 'global_new_targets'):
            if not np.array_equal(base[key][base_rows], new[key][new_rows]):
                raise ValueError(f'{key} differ between base and new archives')
        report = dict(aligned_users=len(users), replicates=args.replicates, seed=args.seed)
        for path, prefix in (('main', ''), ('cold', 'cold_')):
            report[path] = {
                name: _compare(base, new, base_rows, new_rows, f'{name}_targets',
                               f'{prefix}{name}_hits@200', args.replicates, args.seed)
                for name in ('main', 'global_new')
            }
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
