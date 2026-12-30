"""
Discrete norms.
"""
from __future__ import annotations

import numpy as np


def norm_2 (v : np.ndarray, dx : float) -> float :
    """
    Discrete norm (dx * sum |v_j|^2)^(1/2).
    """
    squared_norm = dx * np.sum(v**2)

    return float(np.sqrt(squared_norm))


def norm_inf (v : np.ndarray) -> float :
    """
    Discrete norm max |v_j|.
    """
    largest = np.max(np.abs(v))

    return float(largest)
