import argparse
from collections import deque
from pathlib import Path

import numpy as np
import yaml

HEAD = """<?xml version='1.0'?>
<sdf version='1.7'>
  <world name='{name}'>
    <physics type="ode">
      <max_step_size>0.003</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin name="gz::sim::systems::Physics" filename="gz-sim-physics-system" />
    <plugin name="gz::sim::systems::UserCommands" filename="gz-sim-user-commands-system" />
    <plugin name="gz::sim::systems::SceneBroadcaster" filename="gz-sim-scene-broadcaster-system" />
    <plugin name="gz::sim::systems::Contact" filename="gz-sim-contact-system" />
    <scene>
      <ambient>0.8 0.8 0.8 1</ambient>
      <background>0.3 0.7 0.9 1</background>
      <shadows>0</shadows>
      <grid>false</grid>
    </scene>
    <light type="directional" name="sun">
      <cast_shadows>0</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.3 0.2 -1</direction>
    </light>
    <model name='ground_plane'>
      <static>true</static>
      <link name='link'>
        <collision name='collision'>
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
        </collision>
        <visual name='visual'>
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <material><ambient>0.55 0.55 0.5 1</ambient><diffuse>0.55 0.55 0.5 1</diffuse></material>
        </visual>
      </link>
    </model>
"""

BOX = """    <model name='wall_{i}'>
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose>
      <link name='link'>
        <collision name='c'><geometry><box><size>{sx:.3f} {sy:.3f} {h:.3f}</size></box></geometry></collision>
        <visual name='v'><geometry><box><size>{sx:.3f} {sy:.3f} {h:.3f}</size></box></geometry>
          <material><ambient>{c}</ambient><diffuse>{c}</diffuse></material></visual>
      </link>
    </model>
"""

COLORS = ['0.75 0.3 0.25 1', '0.25 0.45 0.75 1', '0.3 0.65 0.35 1', '0.8 0.7 0.3 1', '0.6 0.4 0.7 1']


def read_pgm(path):
    data = Path(path).read_bytes()
    tokens, i = [], 0
    while len(tokens) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b'#':
            while data[i:i + 1] not in (b'\n', b''):
                i += 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    assert tokens[0] == b'P5'
    w, h, maxv = map(int, tokens[1:])
    img = np.frombuffer(data, np.uint8, w * h, i + 1).reshape(h, w)
    return img.astype(float) / maxv


def rectangles(occ):
    rects, open_ = [], {}
    for r in range(occ.shape[0] + 1):
        runs = set()
        if r < occ.shape[0]:
            row = np.concatenate([[0], occ[r].astype(np.int8), [0]])
            d = np.diff(row)
            runs = set(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
        for k in list(open_):
            if k not in runs:
                rects.append((open_.pop(k), r, *k))
        for k in runs:
            open_.setdefault(k, r)
    return rects


def clearance(free, border=True):
    dist = np.full(free.shape, -1, int)
    q = deque()
    for r, c in zip(*np.where(~free)):
        dist[r, c] = 0
        q.append((r, c))
    h, w = free.shape
    for r in ((0, h - 1) if border else ()):
        for c in range(w):
            if dist[r, c] < 0:
                dist[r, c] = 1
                q.append((r, c))
    for c in ((0, w - 1) if border else ()):
        for r in range(h):
            if dist[r, c] < 0:
                dist[r, c] = 1
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and dist[rr, cc] < 0:
                dist[rr, cc] = dist[r, c] + 1
                q.append((rr, cc))
    return dist


def free_ray(free, r, c, t):
    k = 0
    while True:
        rr, cc = int(round(r - (k + 1) * np.sin(t))), int(round(c + (k + 1) * np.cos(t)))
        if not (0 <= rr < free.shape[0] and 0 <= cc < free.shape[1] and free[rr, cc]):
            return k
        k += 1


def write_hollow(meta, img, occ, free, out_dir, name, keep):
    unknown = (clearance(occ, border=False) > keep) & occ
    out = np.where(occ, 0, np.where(free, 254, 128)).astype(np.uint8)
    out[unknown] = 128
    h, w = out.shape
    (out_dir / f'{name}.pgm').write_bytes(f'P5\n{w} {h}\n255\n'.encode() + out.tobytes())
    meta = dict(meta, image=f'{name}.pgm', negate=0)
    (out_dir / f'{name}.yaml').write_text(yaml.safe_dump(meta, sort_keys=False))
    return int(unknown.sum())


def convert(yaml_path, out_dir, height):
    meta = yaml.safe_load(Path(yaml_path).read_text())
    name = Path(yaml_path).stem
    img = read_pgm(Path(yaml_path).parent / meta['image'])
    p = img if meta.get('negate', 0) else 1.0 - img
    occ = p > meta['occupied_thresh']
    free = p < meta['free_thresh']
    res = meta['resolution']
    ox, oy = meta['origin'][:2]
    h = occ.shape[0]
    rects = rectangles(occ)
    parts = [HEAD.format(name=name)]
    for i, (r0, r1, c0, c1) in enumerate(rects):
        parts.append(BOX.format(
            i=i, x=ox + (c0 + c1) / 2 * res, y=oy + (h - (r0 + r1) / 2) * res, z=height / 2,
            sx=(c1 - c0) * res, sy=(r1 - r0) * res, h=height, c=COLORS[i % len(COLORS)]))
    parts.append('  </world>\n</sdf>\n')
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'{name}.sdf').write_text(''.join(parts))
    hollow = write_hollow(meta, img, occ, free, out_dir, name, max(1, int(round(0.15 / res))))
    dist = clearance(free)
    r, c = np.unravel_index(np.argmax(dist), dist.shape)
    sx, sy = ox + (c + 0.5) * res, oy + (h - r - 0.5) * res
    yaw = max(np.arange(8) * np.pi / 4, key=lambda t: free_ray(free, r, c, t + np.pi))
    (out_dir / f'{name}.spawn').write_text(f'{sx:.3f} {sy:.3f} {yaw:.4f}\n')
    check = np.stack([img * 255] * 3, -1).astype(np.uint8)
    rebuilt = np.zeros_like(occ)
    for r0, r1, c0, c1 in rects:
        rebuilt[r0:r1, c0:c1] = True
    check[rebuilt] = (200, 60, 60)
    check[max(r - 3, 0):r + 4, max(c - 3, 0):c + 4] = (40, 160, 40)
    try:
        import cv2
        cv2.imwrite(str(out_dir / f'{name}_check.png'), check[..., ::-1])
    except ImportError:
        pass
    print(f'{name}: {len(rects)} boxes, {occ.sum()} occupied cells, rebuilt_ok={np.array_equal(rebuilt, occ)}, hollowed={hollow}, '
          f'spawn=({sx:.2f},{sy:.2f},{yaw:.2f}) clearance={dist[r, c] * res:.2f}m')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('maps', nargs='+')
    p.add_argument('--out-dir', default=str(Path(__file__).parent / 'worlds'))
    p.add_argument('--height', type=float, default=1.0)
    a = p.parse_args()
    for m in a.maps:
        if not m.endswith('.scenarios.yaml'):
            convert(m, Path(a.out_dir), a.height)


if __name__ == '__main__':
    main()
