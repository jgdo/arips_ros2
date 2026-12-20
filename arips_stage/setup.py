import os
from glob import glob

from setuptools import setup


package_name = 'arips_stage'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'worlds'),
            glob('worlds/*')),
        (os.path.join('share', package_name, 'config'),
            glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Mark Prediger',
    maintainer_email='markprediger@gmail.com',
    description='Stage simulation of the ARIPS robot with drifting odometry '
                'and ground-truth-based map -> odom correction.',
    license='BSD',
    entry_points={
        'console_scripts': [
            'cmd_vel_delay = arips_stage.cmd_vel_delay:main',
            'ground_truth_localizer = arips_stage.ground_truth_localizer:main',
        ],
    },
)
