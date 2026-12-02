import csv
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock
import pytest

def _install_ros_stubs_if_missing() -> None:
    """Installs minimal module stubs when ROS 2 or vision libraries are unavailable."""
    if importlib.util.find_spec('rclpy') is None:
        class _DummyNode:
            pass

        rclpy_mod = types.ModuleType('rclpy')
        rclpy_node_mod = types.ModuleType('rclpy.node')
        rclpy_node_mod.Node = _DummyNode  # type: ignore[attr-defined]
        sys.modules.setdefault('rclpy', rclpy_mod)
        sys.modules.setdefault('rclpy.node', rclpy_node_mod)

    for pkg, sub, attrs in (
        ('sensor_msgs', 'sensor_msgs.msg', ('Image',)),
        ('std_msgs', 'std_msgs.msg', ('Float32MultiArray', 'String')),
    ):
        if importlib.util.find_spec(pkg) is None:
            pkg_mod = types.ModuleType(pkg)
            sub_mod = types.ModuleType(sub)
            for attr in attrs:
                setattr(sub_mod, attr, MagicMock)
            sys.modules.setdefault(pkg, pkg_mod)
            sys.modules.setdefault(sub, sub_mod)

    for optional_mod in (
        'cv2',
        'mediapipe',
        'mediapipe.tasks',
        'mediapipe.tasks.python',
        'mediapipe.tasks.python.vision',
    ):
        top_level = optional_mod.split('.')[0]
        if importlib.util.find_spec(top_level) is None:
            sys.modules.setdefault(optional_mod, MagicMock())


_install_ros_stubs_if_missing()

from ballistics.pose_estimator_node import PoseEstimatorNode  # noqa: E402
from ballistics.shot_classifier_node import ShotClassifierNode  # noqa: E402

@pytest.mark.parametrize(
    ('dip_time', 'release_time', 'expected'),
    [
        (1.0, 1.4, 'Good'),
        (1.0, 1.99, 'Good'),
        (0.0, 1.5, 'Poor'),
        (1.0, 0.0, 'Poor'),
        (2.0, 1.5, 'Poor'),
        (1.5, 1.5, 'Poor'),
        (1.0, 2.0, 'Poor'),
        (1.0, 2.5, 'Poor'),
    ],
)
def test_evaluate_kinetic_chain(dip_time: float, release_time: float, expected: str) -> None:
    """Verifies kinetic chain evaluation across valid and invalid dip/release timings."""
    node = PoseEstimatorNode.__new__(PoseEstimatorNode)
    node.dip_time = dip_time
    node.release_time = release_time
    assert node.evaluate_kinetic_chain() == expected

def test_save_sample_creates_csv_with_header(tmp_path: Path) -> None:
    """Creates a new CSV dataset with a header and writes the first labeled sample."""
    csv_path = tmp_path / 'dataset.csv'
    node = ShotClassifierNode.__new__(ShotClassifierNode)
    node.dataset_path = str(csv_path)
    node.is_good_shot = True
    node._save_sample(112.5, 168.0)

    with open(csv_path, mode='r', encoding='utf-8', newline='') as csvfile:
        rows = list(csv.reader(csvfile))

    assert rows == [
        ['dip', 'release', 'is_good'],
        ['112.5', '168.0', '1'],
    ]

def test_save_sample_appends_without_duplicate_header(tmp_path: Path) -> None:
    """Appends subsequent samples without duplicating the CSV header row."""
    csv_path = tmp_path / 'dataset.csv'
    node = ShotClassifierNode.__new__(ShotClassifierNode)
    node.dataset_path = str(csv_path)

    node.is_good_shot = True
    node._save_sample(110.0, 170.0)

    node.is_good_shot = False
    node._save_sample(145.0, 130.0)

    with open(csv_path, mode='r', encoding='utf-8', newline='') as csvfile:
        rows = list(csv.reader(csvfile))

    assert rows == [
        ['dip', 'release', 'is_good'],
        ['110.0', '170.0', '1'],
        ['145.0', '130.0', '0'],
    ]

def test_save_sample_creates_parent_directories(tmp_path: Path) -> None:
    """Creates missing parent directories before writing the CSV dataset."""
    csv_path = tmp_path / 'nested' / 'data' / 'dataset.csv'
    node = ShotClassifierNode.__new__(ShotClassifierNode)
    node.dataset_path = str(csv_path)
    node.is_good_shot = False

    node._save_sample(135.0, 140.0)

    assert csv_path.is_file()
    with open(csv_path, mode='r', encoding='utf-8', newline='') as csvfile:
        rows = list(csv.reader(csvfile))

    assert rows == [
        ['dip', 'release', 'is_good'],
        ['135.0', '140.0', '0'],
    ]
