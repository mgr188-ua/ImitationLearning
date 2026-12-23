"""Lista los mapas disponibles y sus escenarios: ros2 run p2_sim list_maps [maps_dir]."""
import glob
import os
import sys

from ament_index_python.packages import get_package_share_directory

from .maptools import load_scenarios

BASE_3D = ('warehouse', 'depot', 'maze')


def main():
    maps_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        get_package_share_directory('p2_sim'), 'maps')
    base_dir = os.path.join(get_package_share_directory('turtlebot4_navigation'), 'maps')
    names = sorted({os.path.basename(p)[:-len('.scenarios.yaml')]
                    for p in glob.glob(os.path.join(maps_dir, '*.scenarios.yaml'))}
                   | {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(maps_dir, '*.yaml'))
                      if not p.endswith('.scenarios.yaml')})
    print(f'Carpeta de mapas: {maps_dir}\n')
    for name in names:
        own = os.path.exists(os.path.join(maps_dir, name + '.yaml'))
        base = os.path.exists(os.path.join(base_dir, name + '.yaml'))
        modes = '2d' + (' y 3d' if name in BASE_3D else '')
        origin = 'propio' if own else ('base TurtleBot 4' if base else 'sin mapa')
        print(f'{name}  [{origin}, sim:={modes}]')
        scen = os.path.join(maps_dir, name + '.scenarios.yaml')
        if os.path.exists(scen):
            with open(scen) as f:
                first = f.readline().strip()
            if first.startswith('#'):
                print('   ' + first[1:].strip())
            for i, s in enumerate(load_scenarios(scen), start=1):
                st, g = s['start'], s['goal']
                print(f'   {i}. {s["name"]:22s} ({st[0]:.2f}, {st[1]:.2f}, {st[2]:.2f}) -> '
                      f'({g[0]:.2f}, {g[1]:.2f})  {s["description"]}')
        print()
