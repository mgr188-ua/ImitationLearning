import argparse
import math
from pathlib import Path

import numpy as np
import yaml

from dataset_core import FreeSpace

RES = 0.05


class Grid:
    def __init__(self, w, h, fill):
        self.w, self.h = w, h
        self.occ = np.full((int(round(h / RES)), int(round(w / RES))), fill, bool)

    def rect(self, x0, y0, x1, y1, val=True):
        c0, c1 = sorted((int(round(x0 / RES)), int(round(x1 / RES))))
        r0, r1 = sorted((int(round(y0 / RES)), int(round(y1 / RES))))
        self.occ[max(r0, 0):max(r1, r0 + 1), max(c0, 0):max(c1, c0 + 1)] = val

    def disk(self, x, y, r, val=True):
        yy, xx = np.mgrid[:self.occ.shape[0], :self.occ.shape[1]]
        self.occ[(xx * RES - x) ** 2 + (yy * RES - y) ** 2 <= r * r] = val

    def border(self, t):
        self.rect(0, 0, self.w, t)
        self.rect(0, self.h - t, self.w, self.h)
        self.rect(0, 0, t, self.h)
        self.rect(self.w - t, 0, self.w, self.h)


def furniture(rng, g, x0, y0, x1, y1, n, margin=0.8):
    for _ in range(n):
        if x1 - x0 < 2 * margin + 0.5 or y1 - y0 < 2 * margin + 0.5:
            return
        x = rng.uniform(x0 + margin, x1 - margin)
        y = rng.uniform(y0 + margin, y1 - margin)
        if rng.random() < 0.35:
            g.disk(x, y, rng.uniform(0.15, min(0.5, (x1 - x0) / 2 - margin, (y1 - y0) / 2 - margin)))
        else:
            sx = min(rng.uniform(0.3, 1.4), 2 * (min(x - x0, x1 - x) - margin) + 0.3)
            sy = min(rng.uniform(0.3, 1.4), 2 * (min(y - y0, y1 - y) - margin) + 0.3)
            g.rect(x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2)


def rooms(rng):
    w, h = rng.uniform(8, 16), rng.uniform(6, 12)
    t = rng.uniform(0.1, 0.2)
    g = Grid(w, h, False)
    g.border(t)
    leaves = []

    def split(x0, y0, x1, y1, depth):
        vertical = (x1 - x0) > (y1 - y0) if rng.random() < 0.7 else rng.random() < 0.5
        size = (x1 - x0) if vertical else (y1 - y0)
        if depth > 3 or size < 5.0 or (depth > 0 and rng.random() < 0.25):
            leaves.append((x0, y0, x1, y1))
            return
        c = rng.uniform((x0 if vertical else y0) + 2.5, (x1 if vertical else y1) - 2.5)
        lo, hi = (y0, y1) if vertical else (x0, x1)
        door = rng.uniform(0.8, 1.5)
        d0 = rng.uniform(lo + 0.3, hi - 0.3 - door)
        for a, b in ((lo, d0), (d0 + door, hi)):
            if vertical:
                g.rect(c - t / 2, a, c + t / 2, b)
            else:
                g.rect(a, c - t / 2, b, c + t / 2)
        if vertical:
            split(x0, y0, c, y1, depth + 1)
            split(c, y0, x1, y1, depth + 1)
        else:
            split(x0, y0, x1, c, depth + 1)
            split(x0, c, x1, y1, depth + 1)

    split(t, t, w - t, h - t, 0)
    for x0, y0, x1, y1 in leaves:
        furniture(rng, g, x0, y0, x1, y1, rng.integers(0, 3))
    return g


def corridors(rng):
    width = rng.uniform(1.2, 2.3)
    step = width + rng.uniform(1.0, 2.5)
    nx, ny = rng.integers(3, 7), rng.integers(3, 6)
    margin = 0.5
    g = Grid((nx - 1) * step + width + 2 * margin, (ny - 1) * step + width + 2 * margin, True)
    pos = lambda i, j: (margin + width / 2 + i * step, margin + width / 2 + j * step)
    seen = set()
    for k in range(rng.integers(1, 4)):
        cur = (int(rng.integers(nx)), int(rng.integers(ny))) if k == 0 else list(seen)[rng.integers(len(seen))]
        seen.add(cur)
        for _ in range(rng.integers(3, 9)):
            moves = [(cur[0] + dx, cur[1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                     if 0 <= cur[0] + dx < nx and 0 <= cur[1] + dy < ny]
            nxt = moves[rng.integers(len(moves))]
            (x0, y0), (x1, y1) = pos(*cur), pos(*nxt)
            g.rect(min(x0, x1) - width / 2, min(y0, y1) - width / 2,
                   max(x0, x1) + width / 2, max(y0, y1) + width / 2, False)
            seen.add(nxt)
            cur = nxt
    return g


def clutter(rng):
    w, h = rng.uniform(7, 14), rng.uniform(6, 11)
    g = Grid(w, h, False)
    t = rng.uniform(0.1, 0.2)
    g.border(t)
    furniture(rng, g, t, t, w - t, h - t, rng.integers(5, 22), margin=0.6)
    return g


def maze(rng):
    cell = rng.uniform(1.6, 2.5)
    nx, ny = rng.integers(3, 7), rng.integers(3, 5)
    t = rng.uniform(0.1, 0.15)
    g = Grid(nx * cell + t, ny * cell + t, False)
    walls_v = np.ones((ny, nx + 1), bool)
    walls_h = np.ones((ny + 1, nx), bool)
    stack, seen = [(0, 0)], {(0, 0)}
    while stack:
        i, j = stack[-1]
        nb = [(i + dx, j + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
              if 0 <= i + dx < nx and 0 <= j + dy < ny and (i + dx, j + dy) not in seen]
        if not nb:
            stack.pop()
            continue
        a, b = nb[rng.integers(len(nb))]
        if a != i:
            walls_v[j, max(a, i)] = False
        else:
            walls_h[max(b, j), i] = False
        seen.add((a, b))
        stack.append((a, b))
    extra = rng.uniform(0.0, 0.15)
    walls_v[:, 1:-1] &= rng.random((ny, nx - 1)) > extra
    walls_h[1:-1, :] &= rng.random((ny - 1, nx)) > extra
    for j in range(ny):
        for i in range(nx + 1):
            if walls_v[j, i]:
                g.rect(i * cell, j * cell, i * cell + t, (j + 1) * cell + t)
    for j in range(ny + 1):
        for i in range(nx):
            if walls_h[j, i]:
                g.rect(i * cell, j * cell, (i + 1) * cell + t, j * cell + t)
    return g


FAMILIES = {'rooms': rooms, 'corridors': corridors, 'clutter': clutter, 'maze': maze}


def crop(occ, pad=6):
    rows, cols = np.nonzero(~occ)
    occ = occ[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    return np.pad(occ, pad, constant_values=True)


def valid(occ):
    g = np.where(occ, 100, 0).astype(np.int16)
    fs = FreeSpace(g.ravel(), g.shape[1], g.shape[0], RES, 0.0, 0.0)
    if fs.safe.sum() < 50:
        return False
    ys, xs = np.nonzero(fs.safe)
    k = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)
    _, comp, safe = fs.set_start((xs[k] + 0.5) * fs.cs, (ys[k] + 0.5) * fs.cs)
    span = math.hypot(np.ptp(fs.wx), np.ptp(fs.wy))
    return comp >= 0.85 * safe and span >= 4.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out-dir', default=str(Path(__file__).parent / 'mapas_gen'))
    p.add_argument('--families', nargs='+', default=list(FAMILIES))
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    thumbs = []
    for i in range(a.n):
        fam = a.families[i % len(a.families)]
        for tries in range(50):
            occ = crop(FAMILIES[fam](rng).occ)
            if valid(occ):
                break
        else:
            print(f'rand_{i:03d}: no valid {fam} map, skipped')
            continue
        img = np.where(occ, 0, 254).astype(np.uint8)[::-1]
        name = f'rand_{i:03d}'
        h, w = img.shape
        (out / f'{name}.pgm').write_bytes(f'P5\n{w} {h}\n255\n'.encode() + img.tobytes())
        meta = dict(image=f'{name}.pgm', mode='trinary', resolution=RES, origin=[0.0, 0.0, 0.0],
                    negate=0, occupied_thresh=0.65, free_thresh=0.25)
        (out / f'{name}.yaml').write_text(f'# {fam} {w * RES:.1f} x {h * RES:.1f} m\n' + yaml.safe_dump(meta, sort_keys=False))
        thumbs.append(img)
        print(f'{name}: {fam} {w * RES:.1f}x{h * RES:.1f} m (tries {tries + 1})')
    try:
        import cv2
        side = 200
        tiles = []
        for t in thumbs:
            s = side / max(t.shape)
            r = cv2.resize(t, (max(1, int(t.shape[1] * s)), max(1, int(t.shape[0] * s))), interpolation=cv2.INTER_AREA)
            tile = np.full((side + 4, side + 4), 128, np.uint8)
            tile[2:2 + r.shape[0], 2:2 + r.shape[1]] = r
            tiles.append(tile)
        cols = 8
        while len(tiles) % cols:
            tiles.append(np.full_like(tiles[0], 128))
        rows = [np.concatenate(tiles[k:k + cols], 1) for k in range(0, len(tiles), cols)]
        cv2.imwrite(str(out / 'preview.png'), np.concatenate(rows, 0))
    except ImportError:
        pass


if __name__ == '__main__':
    main()
