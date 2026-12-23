import argparse
from pathlib import Path

import cv2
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
p.add_argument('--fps', type=float, default=10.0)
p.add_argument('--step', type=int, default=1)
a = p.parse_args()

f = Path(a.file).resolve()
d = np.load(f)
name = a.map or (f.parent.parent.name if f.parent.parent.parent.name == 'maps' else None)
assert name, 'indica --map'
ids = d['episode_id'].astype(str)
sel = ids == a.episode if a.episode else np.ones(len(ids), bool)
assert sel.any(), 'episodio no encontrado'
pose, goal, Y, st = d['pose'][sel], d['goal'][sel], d['Y'][sel], d['stamps'][sel]
I = d['I'][sel] if 'I' in d.files else None

here = Path(__file__).parent
ymlp = next(q for q in (here / 'mapas' / f'{name}.yaml', here / 'worlds' / f'{name}.yaml') if q.exists())
meta = yaml.safe_load(ymlp.read_text())
img = read_pgm(ymlp.parent / meta['image'])
h, w = img.shape
res, (ox, oy) = meta['resolution'], meta['origin'][:2]
t = st - st[0]

fig = plt.figure(figsize=(14, 7))
gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1], height_ratios=[1.5, 1])
am = fig.add_subplot(gs[:, 0])
ai = fig.add_subplot(gs[0, 1])
av = fig.add_subplot(gs[1, 1])

am.imshow(img, cmap='gray', extent=(ox, ox + w * res, oy, oy + h * res), vmin=0, vmax=1)
am.plot(*np.unique(goal, axis=0).T, 'r*', ms=16, zorder=5)
am.plot(*pose[0, :2], 'go', ms=9, zorder=5)
trail, = am.plot([], [], '-', color='tab:blue', lw=2, zorder=3)
robot, = am.plot([], [], 'o', color='orange', ms=9, mec='k', zorder=6)
head = am.quiver([0], [0], [1], [0], angles='xy', scale=8, width=0.006, color='k', zorder=7)
am.set_title(f'{name} {a.episode or ",".join(np.unique(ids[sel]))}')

ai.axis('off')
im = ai.imshow(I[0] if I is not None else np.zeros((64, 64, 3), np.uint8), interpolation='nearest')
ai.set_title('camara' if I is not None else 'sin imagen (dataset sin --images)')

av.plot(t, Y[:, 0], label='v (m/s)')
av.plot(t, Y[:, 1], label='w (rad/s)')
av.set_xlabel('t (s)')
av.legend(loc='upper right')
av.grid(alpha=0.3)
cur = av.axvline(0, color='k')

out = Path(a.output) if a.output else f.with_name(f'{f.stem}_{a.episode or "all"}'.replace('/', '_') + '.mp4')
vw = None
for i in range(0, len(pose), a.step):
    trail.set_data(pose[:i + 1, 0], pose[:i + 1, 1])
    robot.set_data([pose[i, 0]], [pose[i, 1]])
    head.set_offsets([[pose[i, 0], pose[i, 1]]])
    head.set_UVC(np.cos(pose[i, 2]), np.sin(pose[i, 2]))
    if I is not None:
        im.set_data(I[i])
    cur.set_xdata([t[i], t[i]])
    fig.canvas.draw()
    fr = np.asarray(fig.canvas.buffer_rgba())[..., :3][..., ::-1]
    if vw is None:
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (fr.shape[1], fr.shape[0]))
    vw.write(np.ascontiguousarray(fr))
vw.release()
print(out)
