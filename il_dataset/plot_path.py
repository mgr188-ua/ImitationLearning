import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

from pgm_to_world import read_pgm

p = argparse.ArgumentParser()
p.add_argument('file')
p.add_argument('--map', default=None)
p.add_argument('--episode', default=None)
p.add_argument('--output', default=None)
a = p.parse_args()

f = Path(a.file).resolve()
d = np.load(f)
name = a.map or (f.parent.parent.name if f.parent.parent.parent.name == 'maps' else None)
assert name, 'indica --map'
ids = d['episode_id'].astype(str)
sel = ids == a.episode if a.episode else np.ones(len(ids), bool)
assert sel.any(), 'episodio no encontrado'
pose, goal, Y = d['pose'][sel], d['goal'][sel], d['Y'][sel]

here = Path(__file__).parent
ymlp = next(q for q in (here / 'mapas' / f'{name}.yaml', here / 'worlds' / f'{name}.yaml') if q.exists())
meta = yaml.safe_load(ymlp.read_text())
img = read_pgm(ymlp.parent / meta['image'])
h, w = img.shape
res, (ox, oy) = meta['resolution'], meta['origin'][:2]

fig, ax = plt.subplots(figsize=(10, 8))
ax.imshow(img, cmap='gray', extent=(ox, ox + w * res, oy, oy + h * res), vmin=0, vmax=1)
sc = ax.scatter(pose[:, 0], pose[:, 1], c=Y[:, 0], cmap='coolwarm', s=6, vmin=-0.26, vmax=0.26, zorder=3)
step = max(1, len(pose) // 40)
ax.quiver(pose[::step, 0], pose[::step, 1], np.cos(pose[::step, 2]), np.sin(pose[::step, 2]),
          angles='xy', scale=40, width=0.003, color='k', zorder=4)
ax.plot(*pose[0, :2], 'go', ms=10, label='inicio', zorder=5)
ax.plot(*np.unique(goal, axis=0).T, 'r*', ms=16, label='destino', zorder=5)
plt.colorbar(sc, label='v (m/s)', shrink=0.7)
ax.set_title(f'{name} {a.episode or ",".join(np.unique(ids[sel]))}  n={sel.sum()}')
ax.legend()
out = Path(a.output) if a.output else f.with_name(f'{f.stem}_{a.episode or "all"}'.replace('/', '_') + '.png')
fig.savefig(out, dpi=110, bbox_inches='tight')
print(out)
