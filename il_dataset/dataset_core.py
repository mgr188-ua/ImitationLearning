import math
import os
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def lidar_resample(ranges, angle_min, angle_inc, beams, max_range):
    arr = np.array(ranges, dtype=np.float32)
    if arr.size < 2 or not np.isfinite(angle_inc) or angle_inc == 0:
        return None, None
    ang = angle_min + np.arange(arr.size) * angle_inc
    order = np.argsort(ang)
    ang, arr = ang[order], arr[order]
    arr[np.isposinf(arr)] = max_range
    ok = np.isfinite(arr) & (arr > 0)
    if ok.sum() < max(2, int(0.7 * arr.size)):
        return None, None
    arr[~ok] = max_range
    arr = np.clip(arr, 0.0, max_range)
    out_ang = np.linspace(ang[0], ang[-1], beams)
    return np.interp(out_ang, ang, arr).astype(np.float32), out_ang


def features(ranges, pose, goal):
    dx, dy = goal[0] - pose[0], goal[1] - pose[1]
    rel = wrap(math.atan2(dy, dx) - pose[2])
    return np.concatenate((ranges, np.array([math.hypot(dx, dy), rel], dtype=np.float32)))


def image_to_array(msg, size):
    ch = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}.get(msg.encoding)
    if ch is None:
        return None
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)
    img = raw[:, :msg.width * ch].reshape(msg.height, msg.width, ch)
    if ch == 1:
        img = np.repeat(img, 3, axis=2)
    elif msg.encoding.startswith('bgr'):
        img = img[..., [2, 1, 0]]
    else:
        img = img[..., :3]
    if cv2 is not None:
        return cv2.resize(np.ascontiguousarray(img), (size, size), interpolation=cv2.INTER_AREA)
    rows = (np.arange(size) * img.shape[0] / size).astype(int)
    cols = (np.arange(size) * img.shape[1] / size).astype(int)
    return np.ascontiguousarray(img[rows][:, cols])


def dilate(mask, r):
    out = mask.copy()
    h, w = mask.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if (dx == 0 and dy == 0) or dx * dx + dy * dy > r * r:
                continue
            out[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)] |= \
                mask[max(dy, 0):h - max(-dy, 0), max(dx, 0):w - max(-dx, 0)]
    return out


def flood(mask, seed):
    h, w = mask.shape
    m = mask.astype(np.uint8).ravel().tobytes()
    seen = bytearray(h * w)
    start = seed[0] * w + seed[1]
    seen[start] = 1
    stack = [start]
    while stack:
        i = stack.pop()
        x = i % w
        for j, valid in ((i - 1, x > 0), (i + 1, x < w - 1), (i - w, i >= w), (i + w, i < (h - 1) * w)):
            if valid and m[j] and not seen[j]:
                seen[j] = 1
                stack.append(j)
    return np.frombuffer(bytes(seen), dtype=np.uint8).reshape(h, w).astype(bool)


class FreeSpace:
    def __init__(self, data, width, height, res, ox, oy, cell=0.1, clearance=0.45, score_radius=3, radius=0.2):
        g = np.asarray(data, dtype=np.int16).reshape(height, width)
        self.res, self.ox, self.oy = res, ox, oy
        self.width, self.height = width, height
        free = (g >= 0) & (g < 25)
        f = max(1, int(round(cell / res)))
        H, W = -(-height // f), -(-width // f)
        pad = np.zeros((H * f, W * f), dtype=bool)
        pad[:height, :width] = free
        coarse_free = pad.reshape(H, f, W, f).all(axis=(1, 3))
        self.cs = f * res
        self.safe = ~dilate(~coarse_free, int(math.ceil(clearance / self.cs)))
        self.reach = ~dilate(~coarse_free, int(math.ceil(radius / self.cs)))
        self.occ_d = dilate(g >= 65, score_radius)
        self.cov = np.zeros((int(H * self.cs) + 2, int(W * self.cs) + 2), dtype=np.float32)
        self.wx = self.wy = self.iy = self.ix = None

    def to_cell(self, x, y):
        return int((x - self.ox) / self.cs), int((y - self.oy) / self.cs)

    def set_start(self, x, y):
        ys, xs = np.nonzero(self.reach)
        if ys.size == 0 or not self.safe.any():
            raise ValueError('no safe cells in map')
        cx, cy = self.to_cell(x, y)
        k = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
        comp = flood(self.reach, (int(ys[k]), int(xs[k]))) & self.safe
        yy, xx = np.nonzero(comp)
        self.wx = self.ox + (xx + 0.5) * self.cs
        self.wy = self.oy + (yy + 0.5) * self.cs
        self.iy = ((self.wy - self.oy) // 1.0).astype(int)
        self.ix = ((self.wx - self.ox) // 1.0).astype(int)
        return math.hypot(xs[k] - cx, ys[k] - cy) * self.cs, int(comp.sum()), int(self.safe.sum())

    def mark(self, x, y):
        iy, ix = int((y - self.oy) // 1.0), int((x - self.ox) // 1.0)
        if 0 <= iy < self.cov.shape[0] and 0 <= ix < self.cov.shape[1]:
            self.cov[iy, ix] += 1

    def sample(self, rng, x, y, dmin, dmax, balance=True):
        d = np.hypot(self.wx - x, self.wy - y)
        idx = np.nonzero((d >= dmin) & (d <= dmax))[0]
        if idx.size == 0:
            return None
        p = None
        if balance:
            w = 1.0 / (1.0 + self.cov[self.iy[idx], self.ix[idx]] / 30.0)
            p = w / w.sum()
        k = idx[rng.choice(idx.size, p=p)]
        return float(self.wx[k]), float(self.wy[k])

    def score(self, ranges, angles, pose, max_range, lidar_tf=(0.0, 0.0, 0.0)):
        m = ranges < max_range - 0.05
        n = int(m.sum())
        if n == 0:
            return 0.0
        a = angles[m] + lidar_tf[2]
        lx = lidar_tf[0] + ranges[m] * np.cos(a)
        ly = lidar_tf[1] + ranges[m] * np.sin(a)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        px = pose[0] + c * lx - s * ly
        py = pose[1] + s * lx + c * ly
        ix = np.floor((px - self.ox) / self.res).astype(int)
        iy = np.floor((py - self.oy) / self.res).astype(int)
        ok = (ix >= 0) & (ix < self.width) & (iy >= 0) & (iy < self.height)
        return float(self.occ_d[iy[ok], ix[ok]].sum()) / n


def save_npz(path, **arrays):
    path = Path(path)
    tmp = path.with_name('.' + path.stem + '.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def scan_dir(out_dir):
    out_dir = Path(out_dir)
    ids = []
    for d in (out_dir, out_dir / 'failed'):
        for f in d.glob('ep_*.npz'):
            try:
                ids.append(int(f.stem.split('_')[1]))
            except ValueError:
                pass
    samples = 0
    for f in out_dir.glob('ep_*.npz'):
        try:
            with np.load(f) as z:
                samples += int(z['Y'].shape[0])
        except Exception:
            pass
    return (max(ids) + 1 if ids else 0), samples
