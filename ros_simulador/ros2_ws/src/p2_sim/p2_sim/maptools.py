"""Mapas de ocupacion, raycasting del LiDAR y escenarios (sin dependencias de ROS)."""
import math
import os
from collections import deque

import cv2
import numpy as np
import yaml


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class GridMap:
    """Mapa en el formato de map_server.

    `state` tiene la fila 0 en y = origin_y (igual que nav_msgs/OccupancyGrid):
    0 libre, 100 ocupado, -1 desconocido. Lo desconocido se trata como obstaculo
    para la fisica y el LiDAR.
    """

    def __init__(self, state, resolution, origin_x, origin_y):
        self.state = np.asarray(state, dtype=np.int8)
        self.res = float(resolution)
        self.ox = float(origin_x)
        self.oy = float(origin_y)
        self.h, self.w = self.state.shape
        free = (self.state == 0).astype(np.uint8)
        # Distancia (m) desde cada celda libre a la celda no libre mas cercana.
        self.edt = cv2.distanceTransform(
            free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE).astype(np.float32) * self.res

    # ------------------------------------------------------------------ carga
    @classmethod
    def from_yaml(cls, path):
        with open(path) as f:
            cfg = yaml.safe_load(f)
        image = cfg['image']
        if not os.path.isabs(image):
            image = os.path.join(os.path.dirname(os.path.abspath(path)), image)
        img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f'no se puede leer la imagen del mapa: {image}')
        negate = int(cfg.get('negate', 0))
        occ_th = float(cfg.get('occupied_thresh', 0.65))
        free_th = float(cfg.get('free_thresh', 0.25))
        p = img.astype(np.float32) / 255.0
        if not negate:
            p = 1.0 - p
        state = np.full(img.shape, -1, dtype=np.int8)
        state[p > occ_th] = 100
        state[p < free_th] = 0
        origin = cfg.get('origin', [0.0, 0.0, 0.0])
        return cls(np.flipud(state), cfg['resolution'], origin[0], origin[1])

    @property
    def width_m(self):
        return self.w * self.res

    @property
    def height_m(self):
        return self.h * self.res

    # ------------------------------------------------------------ consultas
    def cell(self, x, y):
        col = np.floor((np.asarray(x) - self.ox) / self.res).astype(int)
        row = np.floor((np.asarray(y) - self.oy) / self.res).astype(int)
        return row, col

    def center(self, row, col):
        return self.ox + (col + 0.5) * self.res, self.oy + (row + 0.5) * self.res

    def clearance(self, x, y):
        """Distancia aproximada (m) al obstaculo mas cercano; 0 fuera del mapa."""
        row, col = self.cell(x, y)
        if 0 <= row < self.h and 0 <= col < self.w:
            return float(self.edt[row, col])
        return 0.0

    def raycast(self, x0, y0, angles, max_range):
        """Distancia de cada rayo al primer obstaculo (inf si no hay en max_range).

        Sphere tracing sobre la transformada de distancia: avanza en cada rayo la
        distancia libre garantizada, con un paso minimo de media celda.
        """
        angles = np.asarray(angles, dtype=np.float64)
        cos, sin = np.cos(angles), np.sin(angles)
        t = np.zeros(angles.size)
        out = np.full(angles.size, np.inf)
        idx = np.arange(angles.size)
        half = 0.5 * self.res
        for _ in range(4000):
            px = x0 + t[idx] * cos[idx]
            py = y0 + t[idx] * sin[idx]
            col = np.floor((px - self.ox) / self.res).astype(int)
            row = np.floor((py - self.oy) / self.res).astype(int)
            inside = (row >= 0) & (row < self.h) & (col >= 0) & (col < self.w)
            d = np.zeros(idx.size, dtype=np.float32)
            d[inside] = self.edt[row[inside], col[inside]]
            hit = d <= 0.0
            out[idx[hit]] = t[idx[hit]]
            idx = idx[~hit]
            d = d[~hit]
            if idx.size == 0:
                break
            t[idx] += np.maximum(d - self.res, half)
            idx = idx[t[idx] < max_range]
            if idx.size == 0:
                break
        return out

    def path_lengths(self, start, clearance, max_len=float('inf')):
        """Longitud del camino mas corto (m) desde `start` a cada celda de una rejilla
        gruesa (~10 cm), 8-conexa y con holgura `clearance`.

        Relajacion vectorizada con numpy: rapida tambien en mapas grandes. Devuelve
        (distancias, factor) donde la celda gruesa (r, c) cubre las celdas finas
        [r*f:(r+1)*f, c*f:(c+1)*f]. Inalcanzable = inf.
        """
        f = max(1, int(round(0.1 / self.res)))
        hh, ww = self.h // f, self.w // f
        fine = (self.edt >= clearance)[:hh * f, :ww * f]
        ok = fine.reshape(hh, f, ww, f).all(axis=(1, 3))
        cell = f * self.res
        r, c = self.cell(*start)
        r, c = int(r) // f, int(c) // f
        dist = np.full((hh, ww), np.inf)
        if not (0 <= r < hh and 0 <= c < ww) or not ok[r, c]:
            return dist, f
        dist[r, c] = 0.0
        moves = [(0, 1, 1.0), (1, 0, 1.0), (0, -1, 1.0), (-1, 0, 1.0),
                 (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
                 (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]
        limit = max_len / cell
        for _ in range(int(min(4 * limit, hh * ww)) + 10 if np.isfinite(limit) else hh * ww):
            new = dist.copy()
            for dr, dc, cost in moves:
                tr0, tr1 = max(0, dr), hh + min(0, dr)
                tc0, tc1 = max(0, dc), ww + min(0, dc)
                np.minimum(new[tr0:tr1, tc0:tc1],
                           dist[tr0 - dr:tr1 - dr, tc0 - dc:tc1 - dc] + cost,
                           out=new[tr0:tr1, tc0:tc1])
            new[~ok] = np.inf
            new[new > limit * 1.05 + 2] = np.inf  # no hace falta seguir mas lejos
            if np.array_equal(new, dist):
                break
            dist = new
        return dist * cell, f


# ------------------------------------------------------------- escenarios
def random_scenarios(grid, count, rng, min_len=2.5, max_len=12.0, clearance=0.45,
                     path_clearance=0.25, min_straight=1.5, max_timeout=180.0):
    """Pares origen/meta aleatorios y alcanzables.

    Origen y meta en celdas con holgura `clearance`, orientacion inicial aleatoria,
    camino real (holgura `path_clearance`) de longitud [min_len, max_len] y la meta a
    mas de `min_straight` en linea recta. El tiempo limite sale de la longitud del
    camino, con un maximo de `max_timeout` s de simulacion.
    """
    rows, cols = np.nonzero(grid.edt >= clearance)
    if rows.size == 0:
        raise ValueError('el mapa no tiene zonas libres con holgura suficiente')
    gx_all, gy_all = grid.center(rows, cols)
    out = []
    for _ in range(300):
        if len(out) >= count:
            break
        k = int(rng.integers(rows.size))
        sx, sy = float(gx_all[k]), float(gy_all[k])
        dist, f = grid.path_lengths((sx, sy), path_clearance, max_len)
        cr, cc = rows // f, cols // f
        inside = (cr < dist.shape[0]) & (cc < dist.shape[1])
        d = np.full(rows.size, np.inf)
        d[inside] = dist[cr[inside], cc[inside]]
        straight = np.hypot(gx_all - sx, gy_all - sy)
        cand = np.nonzero((d >= min_len) & (d <= max_len) & (straight >= min_straight))[0]
        if cand.size == 0:
            continue
        j = int(rng.choice(cand))
        ref = float(d[j])
        out.append({
            'name': f'aleatorio_{len(out) + 1}',
            'description': f'par aleatorio (camino de {ref:.1f} m)',
            'start': [round(sx, 2), round(sy, 2), round(float(rng.uniform(-math.pi, math.pi)), 3)],
            'goal': [round(float(gx_all[j]), 2), round(float(gy_all[j]), 2)],
            'ref_length': round(ref, 2),
            'timeout': min(default_timeout(ref), float(max_timeout)),
        })
    if not out:
        raise ValueError('no se han encontrado pares origen/meta validos en este mapa')
    return out


def default_timeout(length_m, speed=0.26):
    return float(math.ceil(40.0 + 3.0 * length_m / speed))


def load_scenarios(path):
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    out = []
    for i, item in enumerate(data.get('scenarios', []), start=1):
        start = [float(v) for v in item['start']]
        if len(start) == 2:
            start.append(0.0)
        goal = [float(v) for v in item['goal']][:2]
        straight = math.hypot(goal[0] - start[0], goal[1] - start[1])
        ref = float(item.get('ref_length', straight))
        out.append({
            'name': str(item.get('name', f'escenario_{i}')),
            'description': str(item.get('description', '')),
            'start': start,
            'goal': goal,
            'ref_length': ref,
            'timeout': float(item.get('timeout', default_timeout(ref))),
        })
    return out


def select_scenarios(scenarios, selector):
    """selector: 'all', un nombre, un indice 1..N o una lista separada por comas."""
    selector = (selector or 'all').strip()
    if selector.lower() in ('all', 'todos', ''):
        return list(scenarios)
    chosen = []
    for token in (s.strip() for s in selector.split(',') if s.strip()):
        if token.isdigit():
            k = int(token)
            if not 1 <= k <= len(scenarios):
                raise ValueError(f'escenario {k} fuera de rango (1..{len(scenarios)})')
            chosen.append(scenarios[k - 1])
            continue
        match = [s for s in scenarios if s['name'] == token]
        if not match:
            names = ', '.join(s['name'] for s in scenarios)
            raise ValueError(f'escenario "{token}" no existe. Disponibles: {names}')
        chosen.extend(match)
    return chosen


def parse_floats(text, count, name):
    values = [float(v) for v in str(text).replace(' ', '').split(',') if v != '']
    if len(values) == count - 1 and name == 'start':
        values.append(0.0)
    if len(values) != count:
        raise ValueError(f'{name} necesita {count} valores separados por comas: "{text}"')
    return values


def custom_scenario(start_text, goal_text):
    start = parse_floats(start_text, 3, 'start')
    goal = parse_floats(goal_text, 2, 'goal')
    straight = math.hypot(goal[0] - start[0], goal[1] - start[1])
    return {
        'name': 'personalizado',
        'description': 'origen y destino pasados por argumentos',
        'start': start,
        'goal': goal,
        'ref_length': straight,
        'timeout': default_timeout(1.5 * straight),
    }
