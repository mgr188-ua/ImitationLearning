import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction,
                            SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def include(pkg, *path, **args):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share(pkg), *path)),
        launch_arguments={k: str(v) for k, v in args.items()}.items())


def setup(context):
    cfg = {k: LaunchConfiguration(k).perform(context)
           for k in ('world', 'map', 'render', 'model', 'x', 'y', 'yaw')}
    map_file = cfg['map'] or os.path.join(share('turtlebot4_navigation'), 'maps', cfg['world'] + '.yaml')
    resource = ':'.join([
        str(Path(__file__).resolve().parent / 'worlds'),
        os.path.join(share('turtlebot4_gz_bringup'), 'worlds'),
        os.path.join(share('irobot_create_gz_bringup'), 'worlds'),
        str(Path(share('turtlebot4_description')).parent),
        str(Path(share('irobot_create_description')).parent),
    ])
    flags = '-r -s -v 2' + (' --headless-rendering' if cfg['render'] == 'egl' else '')
    return [
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', resource),
        include('ros_gz_sim', 'launch', 'gz_sim.launch.py',
                gz_args=f"{cfg['world']}.sdf {flags}", on_exit_shutdown='true'),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='clock_bridge', output='log',
             arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock']),
        include('turtlebot4_gz_bringup', 'launch', 'turtlebot4_spawn.launch.py',
                rviz='false', use_sim_time='true', model=cfg['model'], x=cfg['x'], y=cfg['y'], yaw=cfg['yaw'],
                localization='false', slam='false', nav2='false'),
        include('turtlebot4_navigation', 'launch', 'localization.launch.py',
                use_sim_time='true', map=map_file),
        include('turtlebot4_navigation', 'launch', 'nav2.launch.py', use_sim_time='true'),
    ]


def generate_launch_description():
    defaults = dict(world='warehouse', map='', render='egl', model='standard', x='0.0', y='0.0', yaw='0.0')
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()] + [OpaqueFunction(function=setup)])
