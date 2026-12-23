"""Lanzador comun de la practica 2.

    ros2 launch p2_sim p2.launch.py sim:=2d|3d map:=<mapa> [scenario:=...] [...]

sim:=2d  simulador 2D rapido (p2_sim/sim2d_node) + policy_node + evaluador + RViz.
sim:=3d  Gazebo + AMCL + undock + policy_node (p2_imitation/policy.launch.py) + evaluador + RViz.

Siempre muestra en pantalla (RViz, y Gazebo en 3D) y se cierra al terminar los
escenarios. Ver README.md para los argumentos.
"""
import json
import math
import os
import re
import secrets
import subprocess
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, LogInfo,
                            OpaqueFunction, RegisterEventHandler, Shutdown)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from p2_sim.maptools import (GridMap, custom_scenario, load_scenarios, random_scenarios,
                             select_scenarios)

ARGS = {
    'sim': ('2d', 'Simulador: 2d (rapido, mapas propios) o 3d (Gazebo).'),
    'map': ('warehouse', 'Mapa: nombre de la carpeta maps_dir, mapa base (warehouse, depot, '
                         'maze) o ruta a un .yaml de map_server (solo 2d).'),
    'maps_dir': ('', 'Carpeta de mapas 2D y escenarios (por defecto, los del paquete p2_sim).'),
    'scenario': ('all', 'all | nombre | indice 1..N | lista | random. En 3d se usa un unico '
                        'escenario (el primero si es all).'),
    'random_runs': ('5', 'Con scenario:=random, cuantos recorridos aleatorios (en 3d siempre 1).'),
    'seed': ('', 'Semilla del modo aleatorio (vacia = nueva; se muestra en el log).'),
    'timeout': ('', 'Tiempo limite por recorrido en s simulados (por defecto, segun el camino).'),
    'start': ('', 'Origen personalizado "x,y,yaw" (sustituye a los escenarios).'),
    'goal': ('', 'Meta personalizada "x,y" (obligatoria si se da start).'),
    'speed': ('3.0', 'Solo 2d: factor de velocidad de la simulacion.'),
    'policy_type': ('auto', 'auto | torchscript | reactive.'),
    'model_path': ('', 'Ruta al modelo (por defecto models/policy.pt de p2_imitation).'),
    'rviz': ('true', 'Abrir RViz.'),
}

BASE_MAPS = ('warehouse', 'depot', 'maze')


def _bool(text, default=False):
    if text == '':
        return default
    return str(text).lower() in ('1', 'true', 'yes', 'on', 'si')


def _resolve_map(name, maps_dir):
    """Devuelve (yaml del mapa, yaml de escenarios o None, nombre corto)."""
    base_dir = os.path.join(share('turtlebot4_navigation'), 'maps')
    if name.endswith('.yaml'):
        path = os.path.abspath(os.path.expanduser(name))
        if not os.path.exists(path):
            raise RuntimeError(f'no existe el mapa {path}')
        scen = path[:-5] + '.scenarios.yaml'
        return path, (scen if os.path.exists(scen) else None), os.path.basename(path)[:-5]
    for directory in (maps_dir, base_dir):
        path = os.path.join(directory, name + '.yaml')
        if os.path.exists(path):
            scen = os.path.join(maps_dir, name + '.scenarios.yaml')
            return path, (scen if os.path.exists(scen) else None), name
    own = sorted(f[:-5] for f in os.listdir(maps_dir)
                 if f.endswith('.yaml') and not f.endswith('.scenarios.yaml'))
    raise RuntimeError(f'mapa "{name}" no encontrado. Disponibles: '
                       f'{", ".join(own + list(BASE_MAPS))}')


def _screen_size():
    try:
        out = subprocess.run(['xdpyinfo'], capture_output=True, text=True, timeout=5).stdout
        w, h = re.search(r'dimensions:\s+(\d+)x(\d+)', out).groups()
        return int(w), int(h)
    except Exception:
        return 1920, 1080


def _gazebo_camera_yaw(model='standard'):
    """Yaw de la camara inicial de Gazebo (para orientar igual la vista de RViz en 3d)."""
    try:
        path = os.path.join(share('turtlebot4_gz_bringup'), 'gui', model, 'gui.config')
        with open(path) as f:
            pose = re.search(r'<camera_pose>([^<]+)</camera_pose>', f.read()).group(1).split()
        return float(pose[5])
    except Exception:
        return 0.0


def _view_angle(sim):
    return (_gazebo_camera_yaw() - math.pi / 2) if sim == '3d' else 0.0


def _marker_scale(map_yaml):
    """Factor de tamano de los marcadores: 1 hasta 15 m de mapa, proporcional despues."""
    import cv2
    with open(map_yaml) as f:
        cfg = yaml.safe_load(f)
    image = cfg['image']
    if not os.path.isabs(image):
        image = os.path.join(os.path.dirname(map_yaml), image)
    h, w = cv2.imread(image, cv2.IMREAD_GRAYSCALE).shape
    return max(1.0, max(h, w) * float(cfg['resolution']) / 15.0)


def _rviz_config(map_yaml, sim):
    """Genera un fichero de RViz con la vista cenital centrada en el mapa completo."""
    import cv2
    with open(map_yaml) as f:
        cfg = yaml.safe_load(f)
    image = cfg['image']
    if not os.path.isabs(image):
        image = os.path.join(os.path.dirname(map_yaml), image)
    h, w = cv2.imread(image, cv2.IMREAD_GRAYSCALE).shape
    res = float(cfg['resolution'])
    ox, oy = cfg['origin'][:2]
    width_m, height_m = w * res, h * res
    cx, cy = ox + width_m / 2, oy + height_m / 2
    angle = _view_angle(sim)
    c, s = abs(math.cos(angle)), abs(math.sin(angle))
    span_x = width_m * c + height_m * s + 1.0
    span_y = width_m * s + height_m * c + 1.0
    sw, sh = _screen_size()
    win_w, win_h = min(1300, sw - 80), min(950, sh - 120)
    scale = min((win_w - 380) / span_x, (win_h - 140) / span_y)
    with open(os.path.join(share('p2_sim'), 'rviz', 'p2.rviz.template')) as f:
        text = f.read()
    for key, value in (('@SCALE@', f'{scale:.3f}'), ('@X@', f'{cx:.3f}'), ('@Y@', f'{cy:.3f}'),
                       ('@ANGLE@', f'{angle:.4f}'), ('@WIN_W@', str(win_w)),
                       ('@WIN_H@', str(win_h)), ('@WIN_X@', '60'), ('@WIN_Y@', '40')):
        text = text.replace(key, value)
    fd, path = tempfile.mkstemp(prefix='p2_', suffix='.rviz')
    with os.fdopen(fd, 'w') as f:
        f.write(text)
    return path


def _setup(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    sim = a['sim'].lower()
    if sim not in ('2d', '3d'):
        raise RuntimeError('sim debe ser 2d o 3d')
    maps_dir = os.path.abspath(os.path.expanduser(a['maps_dir'])) if a['maps_dir'] else \
        os.path.join(share('p2_sim'), 'maps')
    map_yaml, scen_file, map_name = _resolve_map(a['map'], maps_dir)

    # ------------------------------------------------------------- escenarios
    seed_info = ''
    if a['start'] or a['goal']:
        if not (a['start'] and a['goal']):
            raise RuntimeError('start y goal se tienen que dar juntos: start:=x,y,yaw goal:=x,y')
        scenarios = [custom_scenario(a['start'], a['goal'])]
    elif a['scenario'].strip().lower() in ('random', 'aleatorio', 'aleatorios'):
        import numpy as np
        seed = int(a['seed']) if a['seed'] else secrets.randbelow(1000000)
        runs = 1 if sim == '3d' else max(1, int(a['random_runs']))
        scenarios = random_scenarios(
            GridMap.from_yaml(map_yaml), runs, np.random.default_rng(seed),
            clearance=0.6 if sim == '3d' else 0.45)
        seed_info = f' semilla={seed} (repetir con seed:={seed})'
    else:
        if scen_file is None:
            raise RuntimeError(f'el mapa {map_name} no tiene {map_name}.scenarios.yaml: usa '
                               'start:=x,y,yaw goal:=x,y')
        scenarios = select_scenarios(load_scenarios(scen_file), a['scenario'])
    if sim == '3d':
        if map_name not in BASE_MAPS:
            raise RuntimeError(f'en 3d solo hay mundos de Gazebo para {", ".join(BASE_MAPS)}')
        scenarios = scenarios[:1]
    if not scenarios:
        raise RuntimeError('no hay escenarios seleccionados')
    if a['timeout']:
        for sc in scenarios:
            sc['timeout'] = float(a['timeout'])

    speed = float(a['speed']) if a['speed'] else 3.0
    first = scenarios[0]
    actions = [LogInfo(msg=(
        f'P2: sim={sim} mapa={map_name} escenarios='
        f'{", ".join(s["name"] for s in scenarios)}'
        + (f' velocidad=x{speed:g}' if sim == '2d' else '') + seed_info
        + f' limite_por_recorrido={max(s["timeout"] for s in scenarios):.0f}s'))]

    policy_overrides = {'policy_type': a['policy_type']}
    if a['model_path']:
        policy_overrides['model_path'] = a['model_path']

    if sim == '2d':
        actions.append(Node(
            package='p2_sim', executable='sim2d_node', name='sim2d', output='screen',
            parameters=[{
                'map_yaml': map_yaml, 'speed': speed,
                'start_x': float(first['start'][0]), 'start_y': float(first['start'][1]),
                'start_yaw': float(first['start'][2]),
            }]))
        actions.append(Node(
            package='p2_imitation', executable='policy_node', name='policy_node', output='screen',
            parameters=[
                os.path.join(share('p2_imitation'), 'config', 'policy.yaml'),
                {'use_sim_time': True, 'publish_initial_pose': False,
                 'undock_on_start': False, 'goal_source': 'topic', **policy_overrides}]))
    else:
        args3d = {
            'world': map_name, 'map': map_yaml, 'headless': 'false',
            'x': str(first['start'][0]), 'y': str(first['start'][1]), 'yaw': str(first['start'][2]),
            'rviz': 'false', 'rqt_graph': 'false', 'undock_on_start': 'true',
            'goal_source': 'topic', 'policy_type': a['policy_type'],
        }
        if a['model_path']:
            args3d['model_path'] = a['model_path']
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(share('p2_imitation'), 'launch', 'policy.launch.py')),
            launch_arguments=args3d.items()))

    evaluator = Node(
        package='p2_sim', executable='evaluator_node', name='evaluator', output='screen',
        parameters=[{
            'use_sim_time': True,
            'scenarios_json': json.dumps(scenarios),
            'map_name': map_name, 'sim_label': sim,
            'teleport': sim == '2d', 'exit_when_done': True, 'close_delay': 3.0,
            'startup_timeout': 900.0 if sim == '3d' else 120.0,
            'marker_scale': _marker_scale(map_yaml),
            'view_angle': _view_angle(sim),
        }])
    actions.append(evaluator)
    actions.append(RegisterEventHandler(OnProcessExit(
        target_action=evaluator,
        on_exit=[LogInfo(msg='evaluacion terminada'), Shutdown(reason='fin de la evaluacion')])))

    if _bool(a['rviz'], True):
        actions.append(Node(
            package='rviz2', executable='rviz2', name='rviz2', output='log',
            arguments=['-d', _rviz_config(map_yaml, sim)],
            parameters=[{'use_sim_time': True}]))
    return actions


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v, description=d) for k, (v, d) in ARGS.items()]
        + [OpaqueFunction(function=_setup)]
    )
