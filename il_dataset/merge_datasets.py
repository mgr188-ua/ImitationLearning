#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np

PER_SAMPLE = ('X', 'Y', 'episode_id', 'stamps', 'pose', 'goal', 'I')

p = argparse.ArgumentParser()
p.add_argument('files', nargs='+')
p.add_argument('--output', required=True)
p.add_argument('--val-fraction', type=float, default=0.15)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--val-maps', nargs='+', default=None)
a = p.parse_args()

parts, meta = [], {}
for f in sorted(set(a.files)):
    with np.load(f) as d:
        rec = {k: d[k] for k in d.files if k in PER_SAMPLE}
        up = Path(f).resolve().parent.parent
        name = up.name if up.parent.name == 'maps' else 'warehouse'
        for k in ('lidar_beams', 'lidar_max_range'):
            if k in d.files:
                meta.setdefault(k, d[k])
    n = len(rec['X'])
    if rec.get('goal') is not None and rec['goal'].ndim == 1:
        rec['goal'] = np.tile(rec['goal'], (n, 1))
    assert rec['X'].ndim == 2 and rec['Y'].shape == (n, 2), f
    assert all(len(v) == n for v in rec.values()), f
    rec['episode_id'] = np.char.add(f'{name}/', rec['episode_id'].astype(str))
    rec['map'] = np.full(n, name)
    assert np.isfinite(rec['X']).all() and np.isfinite(rec['Y']).all(), f
    parts.append(rec)

dim = {r['X'].shape[1] for r in parts}
assert len(dim) == 1, f'inconsistent X widths: {dim}'
keys = set.intersection(*(set(r) for r in parts))
dropped = set().union(*(set(r) for r in parts)) - keys
out = {k: np.concatenate([r[k] for r in parts]) for k in keys}
out.update(meta)

eps = np.unique(out['episode_id'])
if a.val_maps:
    out['is_val'] = np.isin(out['map'], a.val_maps)
    val = set(np.unique(out['episode_id'][out['is_val']]).tolist())
else:
    rng = np.random.default_rng(a.seed)
    val = set(rng.permutation(eps)[:int(round(len(eps) * a.val_fraction))].tolist())
    out['is_val'] = np.isin(out['episode_id'], list(val))

path = Path(a.output)
path.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(path, **out)

Y = out['Y']
print(path, 'X', out['X'].shape, 'Y', Y.shape, 'episodes', len(eps), 'val_episodes', len(val))
print('keys', sorted(out), 'dropped', sorted(dropped))
for m, c in zip(*np.unique(out['map'], return_counts=True)):
    sel = out['map'] == m
    print(f'  {m}: {c} samples, {len(np.unique(out["episode_id"][sel]))} episodes, val={int(out["is_val"][sel].sum())}')
print('v mean/min/max %.3f %.3f %.3f | w mean/min/max %.3f %.3f %.3f' %
      (Y[:, 0].mean(), Y[:, 0].min(), Y[:, 0].max(), Y[:, 1].mean(), Y[:, 1].min(), Y[:, 1].max()))
print('idle %.1f%% | turning (|w|>0.3) %.1f%% | reverse %.1f%%' %
      (100 * np.mean((np.abs(Y[:, 0]) < 1e-3) & (np.abs(Y[:, 1]) < 1e-3)),
       100 * np.mean(np.abs(Y[:, 1]) > 0.3), 100 * np.mean(Y[:, 0] < -1e-3)))
