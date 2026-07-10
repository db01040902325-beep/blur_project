import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'blur_geofence'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'),
            glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='qor',
    maintainer_email='qor@todo.todo',
    description='위치 기반 블랙박스 블러 자동 활성화 (지오펜스)',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'geofence_node = blur_geofence.geofence_node:main',
            'blur_node = blur_geofence.blur_node:main',
        ],
    },
)