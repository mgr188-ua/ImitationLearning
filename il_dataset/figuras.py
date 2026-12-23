import glob
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Circle, FancyBboxPatch

from pgm_to_world import read_pgm

HERE = Path(__file__).parent
OUT = HERE / 'figuras'
OUT.mkdir(exist_ok=True)
NAVY, TEAL, ORANGE, GREEN, GRAY, LIGHT = '#1B2440', '#0F7C86', '#E0922F', '#3A9A4B', '#6B7280', '#E6EEF2'
plt.rcParams.update({'font.size': 13, 'axes.edgecolor': '#B8C2CC', 'axes.labelcolor': NAVY,
                     'xtick.color': GRAY, 'ytick.color': GRAY, 'axes.titlecolor': NAVY,
                     'axes.spines.top': False, 'axes.spines.right': False})
FAM = {'rooms': 'Habitaciones', 'corridors': 'Pasillos', 'clutter': 'Obstáculos', 'maze': 'Laberintos'}


def load_map(path):
    meta = yaml.safe_load(Path(path).read_text())
    img = read_pgm(Path(path).parent / meta['image'])
    return img, meta


def extent(img, meta):
    h, w = img.shape
    ox, oy = meta['origin'][:2]
    r = meta['resolution']
    return (ox, ox + w * r, oy, oy + h * r)


def show_map(ax, img, meta):
    occ = (1 - img) > 0.65
    rgb = np.where(occ[..., None], np.array([27, 36, 64]) / 255, 1.0) * np.ones(3)
    ax.imshow(rgb, extent=extent(img, meta), interpolation='nearest')


def family(name):
    return Path(HERE / 'mapas_gen' / f'{name}.yaml').read_text().split()[1]


def fig_mapas():
    fig, axs = plt.subplots(3, 4, figsize=(14, 9))
    for c, fam in enumerate(FAM):
        for r in range(3):
            name = f'rand_{c + 4 * r:03d}'
            img, meta = load_map(HERE / 'mapas_gen' / f'{name}.yaml')
            ax = axs[r, c]
            show_map(ax, img, meta)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_xlabel(f'{name} · {meta["resolution"] * img.shape[1]:.0f}×{meta["resolution"] * img.shape[0]:.0f} m',
                          fontsize=10, color=GRAY)
        axs[0, c].set_title(FAM[fam], fontsize=17, fontweight='bold', pad=12)
    fig.tight_layout()
    fig.savefig(OUT / 'mapas_familias.png', dpi=200, facecolor='white')


def fig_observacion():
    d = np.load(HERE / 'data/maps/oficina/episodes/ep_00002.npz')
    X = d['X']
    k = min(range(len(X)), key=lambda i: abs(X[i, 180] - 3.5) + 3 * (np.sort(X[i, :180])[10] > 1.2))
    r, dist, th = X[k, :180], X[k, 180], X[k, 181]
    a = np.linspace(-np.pi, np.pi - 2 * np.pi / 640, 180)
    phi = a + np.pi / 2
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={'width_ratios': [1, 1.5]})
    px, py = -r * np.sin(phi), r * np.cos(phi)
    hit = r < 7.9
    for x, y, h in zip(px, py, hit):
        ax.plot([0, x], [0, y], color=TEAL, alpha=0.25 if h else 0.08, lw=1)
    ax.scatter(px[hit], py[hit], s=10, color=NAVY, zorder=3)
    ax.add_patch(Circle((0, 0), 0.19, color=GREEN, zorder=4))
    ax.annotate('', xy=(0, 0.55), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color='white', lw=2), zorder=5)
    gx, gy = -dist * np.sin(th), dist * np.cos(th)
    ax.annotate('', xy=(gx, gy), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=3), zorder=6)
    ax.plot(gx, gy, 'o', ms=14, mfc='none', mec=ORANGE, mew=3, zorder=6)
    ax.text(gx + 0.25, gy, f'meta\nd = {dist:.2f} m\nθ = {np.degrees(th):+.0f}°', color=NAVY, fontsize=12, va='center')
    lim = max(4.5, dist + 1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * 0.6, lim)
    ax.set_aspect('equal')
    ax.set_title('Lo que "ve" el robot (frente hacia arriba)', fontsize=15, fontweight='bold')
    ax.set_xlabel('m')
    ax.grid(alpha=0.25)
    bx.bar(np.arange(180), r, width=0.85, color=TEAL)
    bx.bar([186, 192], [dist, th], width=4, color=ORANGE)
    bx.set_xticks([0, 45, 90, 135, 179, 186, 192], ['0\nder.', '45\nfrente', '90\nizq.', '135\ndetrás', '179\nder.',
                                                     'd', 'θ'])
    bx.axhline(8, color=GRAY, lw=1, ls='--')
    bx.text(2, 8.15, 'tope 8 m', color=GRAY, fontsize=11)
    bx.set_ylabel('valor (m · rad)')
    bx.set_ylim(min(0, th) - 0.3, 8.8)
    bx.set_title('Vector de observación X (182 valores)', fontsize=15, fontweight='bold')
    bx.text(0.99, 0.97, '180 rangos LiDAR (cada 2°) + distancia y ángulo a la meta', transform=bx.transAxes,
            ha='right', va='top', color=GRAY, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / 'observacion_lidar.png', dpi=200, facecolor='white')


def fig_hist():
    d = np.load(HERE / 'data/dataset_gen_all.npz')
    Y = d['Y']
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col, name, unit, rng in ((axs[0], 0, 'Velocidad lineal v', 'm/s', (-0.27, 0.27)),
                                     (axs[1], 1, 'Velocidad angular w', 'rad/s', (-1.02, 1.02))):
        y = Y[:, col]
        ax.hist(y, bins=60, range=rng, color=TEAL, edgecolor='white', linewidth=0.6,
                weights=np.full(len(y), 100 / len(y)))
        ax.set_title(name, fontsize=16, fontweight='bold')
        ax.set_xlabel(unit)
        ax.set_ylabel('% de muestras')
        ax.grid(axis='y', alpha=0.25)
    v, w = Y[:, 0], Y[:, 1]
    axs[0].text(0.03, 0.95, f'media {v.mean():.3f} m/s\na velocidad máxima {100 * np.mean(v > 0.255):.0f} %\n'
                f'marcha atrás {100 * np.mean(v < -1e-3):.0f} %',
                transform=axs[0].transAxes, va='top', color=NAVY, fontsize=12)
    axs[1].text(0.03, 0.95, f'media {w.mean():+.3f} rad/s\ngirando (|w| > 0.3) {100 * np.mean(np.abs(w) > 0.3):.0f} %',
                transform=axs[1].transAxes, va='top', color=NAVY, fontsize=12)
    fig.suptitle(f'Distribución de la acción Y del experto · {len(Y):,} muestras'.replace(',', ' '),
                 fontsize=15, color=GRAY, y=0.99)
    fig.tight_layout()
    fig.savefig(OUT / 'histograma_vw.png', dpi=200, facecolor='white')


def fig_familias():
    d = np.load(HERE / 'data/dataset_gen_all.npz')
    maps, eps = d['map'].astype(str), d['episode_id'].astype(str)
    fams = {name: FAM[family(name)] if name.startswith('rand_') else 'Mapas propios (9)' for name in np.unique(maps)}
    lab = np.array([fams[m] for m in maps])
    order = ['Habitaciones', 'Pasillos', 'Obstáculos', 'Laberintos', 'Mapas propios (9)']
    n = [int((lab == o).sum()) for o in order]
    ne = [len(np.unique(eps[lab == o])) for o in order]
    nm = [len({m for m, f in fams.items() if f == o}) for o in order]
    fig, ax = plt.subplots(figsize=(12, 5))
    y = np.arange(len(order))[::-1]
    ax.barh(y, n, height=0.62, color=[TEAL] * 4 + [NAVY])
    for yi, v, e, m in zip(y, n, ne, nm):
        ax.text(v + 3000, yi, f'{v:,} muestras · {e} episodios · {m} mapas'.replace(',', ' '), va='center',
                color=NAVY, fontsize=12)
    ax.set_yticks(y, order, fontsize=14, color=NAVY)
    ax.set_xlim(0, max(n) * 1.55)
    ax.set_xlabel('muestras (X, Y)')
    ax.grid(axis='x', alpha=0.25)
    ax.set_title(f'Muestras por tipo de mapa · total {len(maps):,}'.replace(',', ' '), fontsize=16,
                 fontweight='bold', loc='left')
    fig.tight_layout()
    fig.savefig(OUT / 'muestras_por_familia.png', dpi=200, facecolor='white')


def box(ax, x, y, w, h, title, sub, fc, tc='white'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=fc, ec='none'))
    ax.text(x + w / 2, y + h * 0.64, title, ha='center', va='center', color=tc, fontsize=15, fontweight='bold',
            family='monospace' if title.startswith('/') else None)
    ax.text(x + w / 2, y + h * 0.28, sub, ha='center', va='center', color=tc, fontsize=11)


def arrow(ax, x0, y0, x1, y1, c=NAVY):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=c, lw=2))


def fig_cadena():
    fig, ax = plt.subplots(figsize=(16.6, 5.2))
    ax.set_xlim(0, 16.6)
    ax.set_ylim(0, 5.2)
    ax.axis('off')
    box(ax, 0.2, 2.0, 2.9, 1.5, 'controller_server', 'MPPI · 20 Hz', NAVY)
    box(ax, 4.3, 2.0, 2.9, 1.5, 'velocity_smoother', '±0.26 m/s · ±1.0 rad/s', NAVY)
    box(ax, 8.4, 2.0, 2.9, 1.5, 'collision_monitor', 'frena si va a chocar', NAVY)
    box(ax, 12.2, 2.0, 2.0, 1.5, '/cmd_vel', 'TwistStamped', TEAL)
    box(ax, 14.9, 3.4, 1.6, 1.3, 'Robot', 'Gazebo', LIGHT, NAVY)
    box(ax, 14.9, 0.8, 1.6, 1.3, 'Y = [v, w]', 'dataset', ORANGE)
    arrow(ax, 3.1, 2.75, 4.3, 2.75)
    arrow(ax, 7.2, 2.75, 8.4, 2.75)
    arrow(ax, 11.3, 2.75, 12.2, 2.75)
    arrow(ax, 14.2, 3.0, 14.9, 4.0)
    arrow(ax, 14.2, 2.5, 14.9, 1.5, ORANGE)
    for x, t in ((3.7, 'cmd_vel_nav'), (7.8, 'cmd_vel_\nsmoothed')):
        ax.text(x, 2.45, t, ha='center', va='top', color=GRAY, fontsize=10, family='monospace')
    ax.text(0.2, 4.6, 'La etiqueta se graba al final de la cadena: la velocidad que realmente recibe el robot',
            color=NAVY, fontsize=15)
    fig.savefig(OUT / 'cadena_cmd_vel.png', dpi=200, facecolor='white', bbox_inches='tight')


def fig_perturbacion():
    best = None
    for f in sorted(glob.glob(str(HERE / 'data/maps/rand_*/episodes/ep_*.npz'))):
        d = np.load(f)
        s, p = d['stamps'], d['pose']
        gaps = np.where(np.diff(s) > 1.0)[0]
        if len(gaps) < 3 or not 120 < len(s) < 450:
            continue
        dyaw = np.abs(np.angle(np.exp(1j * (p[gaps + 1, 2] - p[gaps, 2]))))
        dxy = np.hypot(*(p[gaps + 1, :2] - p[gaps, :2]).T)
        score = (dyaw + 3 * dxy).sum()
        if best is None or score > best[0]:
            best = (score, f)
    f = Path(best[1])
    d = np.load(f)
    name = f.parent.parent.name
    p, s, g = d['pose'], d['stamps'], d['goal'][0]
    gaps = np.where(np.diff(s) > 1.0)[0]
    img, meta = load_map(HERE / 'mapas_gen' / f'{name}.yaml')
    fig, ax = plt.subplots(figsize=(11, 8))
    show_map(ax, img, meta)
    cuts = np.split(np.arange(len(p)), gaps + 1)
    for i, c in enumerate(cuts):
        ax.plot(p[c, 0], p[c, 1], color=TEAL, lw=3, solid_capstyle='round', label='grabado (Nav2 corrige)' if i == 0 else None)
    for i, k in enumerate(gaps):
        ax.plot(p[[k, k + 1], 0], p[[k, k + 1], 1], color=ORANGE, lw=3, ls=(0, (1.5, 1.2)),
                label='salto por la perturbación (no se graba)' if i == 0 else None)
        ax.plot(*p[k + 1, :2], 'o', ms=9, color=ORANGE, mec='white', mew=1.5, zorder=5)
    for k in gaps:
        for j, c in ((k, NAVY), (k + 1, ORANGE)):
            ax.annotate('', xy=(p[j, 0] + 0.45 * np.cos(p[j, 2]), p[j, 1] + 0.45 * np.sin(p[j, 2])), xytext=p[j, :2],
                        arrowprops=dict(arrowstyle='-|>', color=c, lw=2), zorder=5)
    ax.plot(*p[0, :2], 'o', ms=14, color=GREEN, mec='white', mew=2, zorder=6, label='inicio')
    ax.plot(*g, '*', ms=24, color=ORANGE, mec=NAVY, mew=1, zorder=6, label='meta')
    lo, hi = np.minimum(p[:, :2].min(0), g) - 1.2, np.maximum(p[:, :2].max(0), g) + 1.2
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.plot([], [], color=NAVY, lw=2, marker='>', label='orientación antes')
    ax.plot([], [], color=ORANGE, lw=2, marker='>', label='orientación después')
    ax.legend(loc='best', fontsize=12, framealpha=0.95)
    ax.set_title(f'Perturbaciones DART · {name} ({FAM[family(name)].lower()}) · {f.stem}', fontsize=15,
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT / 'perturbaciones.png', dpi=200, facecolor='white', bbox_inches='tight')
    print('perturbaciones:', f, len(gaps), 'gaps')


if __name__ == '__main__':
    fig_mapas()
    fig_observacion()
    fig_hist()
    fig_familias()
    fig_cadena()
    fig_perturbacion()
    print(sorted(p.name for p in OUT.glob('*.png')))
