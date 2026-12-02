from dataclasses import dataclass
import pytest
from ballistics.biomechanics import calculate_angle

@dataclass
class Landmark:
    """Minimal joint landmark matching the MediaPipe landmark interface."""
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0

def test_calculate_angle_zero_degrees() -> None:
    """Verifies that overlapping ray directions yield a 0-degree angle."""
    a = Landmark(1.0, 0.0, 0.0)
    b = Landmark(0.0, 0.0, 0.0)
    c = Landmark(2.0, 0.0, 0.0)
    deg, deg_text = calculate_angle(a, b, c)
    assert deg == pytest.approx(0.0)
    assert deg_text == '0'

def test_calculate_angle_right_angle() -> None:
    """Verifies that perpendicular vectors yield a 90-degree angle."""
    a = Landmark(1.0, 0.0, 0.0)
    b = Landmark(0.0, 0.0, 0.0)
    c = Landmark(0.0, 1.0, 0.0)
    deg, deg_text = calculate_angle(a, b, c)
    assert deg == pytest.approx(90.0)
    assert deg_text == '90'

def test_calculate_angle_straight_line() -> None:
    """Verifies that opposite vectors yield a 180-degree angle."""
    a = Landmark(-1.0, 0.0, 0.0)
    b = Landmark(0.0, 0.0, 0.0)
    c = Landmark(1.0, 0.0, 0.0)
    deg, deg_text = calculate_angle(a, b, c)
    assert deg == pytest.approx(180.0)
    assert deg_text == '180'

def test_calculate_angle_diagonal_collinear_clipping() -> None:
    """Ensures floating-point overshoot on collinear 3D vectors does not produce NaN."""
    a_same = Landmark(1.0, 1.0, 1.0)
    b = Landmark(0.0, 0.0, 0.0)
    c_same = Landmark(2.0, 2.0, 2.0)
    deg_zero, text_zero = calculate_angle(a_same, b, c_same)
    assert deg_zero == pytest.approx(0.0, abs=1e-6)
    assert text_zero == '0'
    a_opp = Landmark(-1.0, -1.0, -1.0)
    c_opp = Landmark(1.0, 1.0, 1.0)
    deg_straight, text_straight = calculate_angle(a_opp, b, c_opp)
    assert deg_straight == pytest.approx(180.0, abs=1e-6)
    assert text_straight == '180'

@pytest.mark.parametrize(
    ('a', 'b', 'c'),
    [
        (Landmark(0.0, 0.0, 0.0), Landmark(0.0, 0.0, 0.0), Landmark(1.0, 0.0, 0.0)),
        (Landmark(1.0, 0.0, 0.0), Landmark(0.0, 0.0, 0.0), Landmark(0.0, 0.0, 0.0)),
    ],
)
def test_calculate_angle_zero_vector_returns_none(
    a: Landmark, b: Landmark, c: Landmark
) -> None:
    """Returns (None, None) when either joint vector has zero length."""
    assert calculate_angle(a, b, c) == (None, None)

@pytest.mark.parametrize(
    ('vis_a', 'vis_b', 'vis_c'),
    [
        (0.55, 0.9, 0.9),
        (0.9, 0.55, 0.9),
        (0.9, 0.9, 0.55),
        (0.2, 0.2, 0.2),
    ],
)

def test_calculate_angle_low_visibility_returns_none(
    vis_a: float, vis_b: float, vis_c: float
) -> None:
    """Returns (None, None) when any landmark visibility is at or below 0.55."""
    a = Landmark(1.0, 0.0, 0.0, visibility=vis_a)
    b = Landmark(0.0, 0.0, 0.0, visibility=vis_b)
    c = Landmark(0.0, 1.0, 0.0, visibility=vis_c)
    assert calculate_angle(a, b, c) == (None, None)

def test_calculate_angle_3d_right_angle() -> None:
    """Verifies angle calculation across all three spatial axes."""
    a = Landmark(1.0, 0.0, 0.0)
    b = Landmark(0.0, 0.0, 0.0)
    c = Landmark(0.0, 0.0, 1.0)
    deg, deg_text = calculate_angle(a, b, c)
    assert deg == pytest.approx(90.0)
    assert deg_text == '90'
