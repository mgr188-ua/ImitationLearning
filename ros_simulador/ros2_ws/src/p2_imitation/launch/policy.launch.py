import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            LogInfo, OpaqueFunction, SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def include(pkg, *path, **args):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share(pkg), *path)),
        launch_arguments={k: str(v) for k, v in args.items()}.items(),
    )


def _bool(value):
    return value.lower() in ('1', 'true', 'yes', 'on')


def _setup(context):
    keys = (
        'launch_sim', 'headless', 'software_rendering', 'world', 'map',
        'model', 'x', 'y', 'yaw', 'initial_x', 'initial_y', 'initial_yaw',
        'rviz', 'rqt_graph', 'undock_on_start', 'start_delay',
        'policy_config', 'policy_type', 'model_path', 'goal_source', 'goal_x',
        'goal_y', 'cmd_vel_stamped', 'control_rate', 'use_sim_time',
    )
    cfg = {k: LaunchConfiguration(k).perform(context) for k in keys}
    # The AMCL initial pose defaults to the spawn pose.
    for axis in ('x', 'y', 'yaw'):
        if not cfg['initial_' + axis]:
            cfg['initial_' + axis] = cfg[axis]
    # goal_source=auto: use goal_x/goal_y if given, otherwise wait for /goal_pose.
    goal_given = bool(cfg['goal_x'] or cfg['goal_y'])
    if cfg['goal_source'] == 'auto':
        cfg['goal_source'] = 'params' if goal_given else 'topic'
    if cfg['goal_source'] == 'params' and not goal_given:
        raise RuntimeError('goal_source:=params needs goal_x:=... goal_y:=...')
    world = cfg['world']
    world_name = os.path.basename(world)
    if world_name.endswith('.sdf'):
        world_name = world_name[:-4]
    world_sdf = world if world.endswith('.sdf') else world + '.sdf'
    map_file = cfg['map'] or os.path.join(
        share('turtlebot4_navigation'), 'maps', world_name + '.yaml'
    )
    resource = ':'.join([
        os.path.join(share('turtlebot4_gz_bringup'), 'worlds'),
        os.path.join(share('irobot_create_gz_bringup'), 'worlds'),
        str(Path(share('turtlebot4_description')).parent),
        str(Path(share('irobot_create_description')).parent),
    ])
    gui_plugins = ':'.join([
        os.path.join(share('turtlebot4_gz_gui_plugins'), 'lib'),
        os.path.join(share('irobot_create_gz_plugins'), 'lib'),
    ])
    gui_config = os.path.join(
        share('turtlebot4_gz_bringup'), 'gui', cfg['model'], 'gui.config'
    )
    if _bool(cfg['headless']):
        gz_args = f'{world_sdf} -s -r -v 2 --headless-rendering'
    else:
        gz_args = f'{world_sdf} -r -v 2 --gui-config {gui_config}'

    sim_actions = [
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', resource),
        SetEnvironmentVariable('GZ_GUI_PLUGIN_PATH', gui_plugins),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(share('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
            ),
            launch_arguments={
                'gz_args': gz_args,
                'on_exit_shutdown': 'true',
            }.items(),
        ),
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='clock_bridge',
            output='log',
            arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
        ),
        include(
            'turtlebot4_gz_bringup', 'launch', 'turtlebot4_spawn.launch.py',
            rviz='false',
            use_sim_time='true',
            model=cfg['model'],
            x=cfg['x'],
            y=cfg['y'],
            z='0.0',
            yaw=cfg['yaw'],
            localization='false',
            slam='false',
            nav2='false',
        ),
        include(
            'turtlebot4_navigation', 'launch', 'localization.launch.py',
            use_sim_time='true',
            map=map_file,
        ),
    ]

    if _bool(cfg['software_rendering']):
        sim_actions = [
            SetEnvironmentVariable('LIBGL_ALWAYS_SOFTWARE', '1'),
            SetEnvironmentVariable('GALLIUM_DRIVER', 'llvmpipe'),
        ] + sim_actions

    policy_params = {
        'use_sim_time': _bool(cfg['use_sim_time']),
        'goal_source': cfg['goal_source'],
        'goal_x': float(cfg['goal_x'] or 0.0),
        'goal_y': float(cfg['goal_y'] or 0.0),
        'cmd_vel_stamped': _bool(cfg['cmd_vel_stamped']),
        'control_rate': float(cfg['control_rate']),
        'undock_on_start': _bool(cfg['undock_on_start']),
        'start_delay': float(cfg['start_delay']),
        'initial_x': float(cfg['initial_x']),
        'initial_y': float(cfg['initial_y']),
        'initial_yaw': float(cfg['initial_yaw']),
        'policy_type': cfg['policy_type'],
    }
    if cfg['model_path']:
        policy_params['model_path'] = cfg['model_path']

    actions = []
    if _bool(cfg['launch_sim']):
        actions.extend(sim_actions)

    actions.append(
        Node(
            package='p2_imitation',
            executable='policy_node',
            name='policy_node',
            output='screen',
            parameters=[cfg['policy_config'], policy_params],
        )
    )

    actions.append(LogInfo(msg=(
        f"spawn=({cfg['x']}, {cfg['y']}, {cfg['yaw']}) "
        f"initial_pose=({cfg['initial_x']}, {cfg['initial_y']}, {cfg['initial_yaw']}) "
        f"goal_source={cfg['goal_source']} "
        + (f"goal=({cfg['goal_x'] or 0.0}, {cfg['goal_y'] or 0.0})"
           if cfg['goal_source'] == 'params' else 'goal=<waiting for /goal_pose>')
    )))

    # rqt_graph needs a display; it is skipped in headless mode.
    if _bool(cfg['rqt_graph']) and not _bool(cfg['headless']):
        actions.append(
            Node(
                package='rqt_graph',
                executable='rqt_graph',
                name='rqt_graph',
                output='screen',
            )
        )

    if _bool(cfg['rviz']):
        actions.append(
            include(
                'turtlebot4_viz', 'launch', 'view_navigation.launch.py',
                use_sim_time='true',
            )
        )

    return actions


def generate_launch_description():
    defaults = {
        'launch_sim': 'true',
        'headless': 'false',
        'software_rendering': 'true',
        'world': 'warehouse',
        'map': '',
        'model': 'standard',
        'x': '0.0',
        'y': '0.0',
        'yaw': '0.0',
        'initial_x': '',
        'initial_y': '',
        'initial_yaw': '',
        'rviz': 'false',
        'rqt_graph': 'true',
        'undock_on_start': 'true',
        'start_delay': '0.0',
        'policy_config': os.path.join(
            share('p2_imitation'), 'config', 'policy.yaml'
        ),
        'policy_type': 'auto',
        'model_path': '',
        'goal_source': 'auto',
        'goal_x': '',
        'goal_y': '',
        'cmd_vel_stamped': 'true',
        'control_rate': '10.0',
        'use_sim_time': 'true',
    }
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()]
        + [OpaqueFunction(function=_setup)]
    )
