import os
from glob import glob

from setuptools import find_packages, setup


def data(pattern):
    """Solo ficheros normales: ni carpetas ni las marcas de Windows (*:Zone.Identifier)."""
    return sorted(f for f in glob(pattern)
                  if os.path.isfile(f) and ':' not in os.path.basename(f)
                  and not os.path.basename(f).startswith('.'))


package_name = 'p2_sim'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        (os.path.join('share', package_name), ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*')),
        (os.path.join('share', package_name, 'maps'), data('maps/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Robotica Inteligente',
    maintainer_email='robotica@example.com',
    description='Simulador 2D, evaluador y lanzador comun de la P2.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'sim2d_node = p2_sim.sim2d_node:main',
            'evaluator_node = p2_sim.evaluator_node:main',
            'list_maps = p2_sim.list_maps:main',
        ],
    },
)
