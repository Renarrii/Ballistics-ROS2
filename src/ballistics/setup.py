from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'ballistics'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    package_data={'': ['py.typed']},
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='root@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'video_source = ballistics.videosource:main',
            'pose_estimator = ballistics.pose_estimator_node:main',
            'shot_classifier = ballistics.shot_classifier_node:main',
            'web_viewer = ballistics.web_viewer_node:main',
            'train_model = ballistics.train_model:main',
        ],
    },
)
