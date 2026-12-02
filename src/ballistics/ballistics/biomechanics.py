import numpy as np
from typing import Any, Optional, Tuple

def calculate_angle(a: Any, b: Any, c: Any) -> Tuple[Optional[float], Optional[str]]:
    """Calculates angles between joints. Returns angle in degrees and its string representation."""
    if a.visibility > 0.55 and b.visibility > 0.55 and c.visibility > 0.55:
        a_pos = np.array([a.x, a.y, a.z])
        b_pos = np.array([b.x, b.y, b.z])
        c_pos = np.array([c.x, c.y, c.z])

        vector1 = a_pos - b_pos
        vector2 = c_pos - b_pos

        norm_product = float(np.linalg.norm(vector1) * np.linalg.norm(vector2))
        if norm_product == 0.0:
            return None, None

        cos_angle = np.clip(np.dot(vector1, vector2) / norm_product, -1.0, 1.0)
        rad = np.arccos(cos_angle)
        deg = float(np.rad2deg(rad))
        deg_text = str(int(deg))

        return deg, deg_text
    return None, None
