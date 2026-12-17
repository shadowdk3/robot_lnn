from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'robot_lnn'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "models"), glob("models/*.pt")),
        (os.path.join("share", package_name, "config"), glob("config/*.json")),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='shadowdk3@gmail.com',
    description=(
        'Collect TurtleBot3 navigation data and train a CfC liquid neural '
        'network to predict linear and angular velocity commands.'
    ),
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'data_collector = robot_lnn.data_collector:main',
            'data_collector_new = robot_lnn.data_collector_new:main',
            'lnn_controller = robot_lnn.lnn_controller:main',
            
            'get_current_robot_pose = robot_lnn.get_current_robot_pose:main',
            # 'waypoint_runner = robot_lnn.waypoint_runner:main',
            'smooth_waypoint_runner = robot_lnn.smooth_waypoint_runner:main',
            
        ],
    },
)
