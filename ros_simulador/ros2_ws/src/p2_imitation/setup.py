import os
from glob import glob

from setuptools import find_packages, setup


def data(pattern):
    """Solo ficheros normales: ni carpetas ni las marcas de Windows (*:Zone.Identifier)."""
    return sorted(f for f in glob(pattern)
                  if os.path.isfile(f) and ':' not in os.path.basename(f)
                  and not os.path.basename(f).startswith('.'))


package_name = 'p2_imitation'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        (os.path.join('share', package_name), ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'models'), data('models/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Robotica Inteligente',
    maintainer_email='robotica@example.com',
    description='ROS 2 inference and control node for imitation-learning navigation.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'policy_node = p2_imitation.policy_node:main',
        ],
    },
)
