"""
Continuous problem : initial condition and exact solution.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from src.params import FINAL_TIME, VELOCITY


InitialCondition = Callable[[np.ndarray], np.ndarray]


def u_ini (x : np.ndarray) -> np.ndarray :
    """
    1-periodic initial condition sin(2 pi x).
    """
    values = np.sin(2 * np.pi * x)

    return values


def u_exact (

        x : np.ndarray,
        t : Optional[float] = None,
        a : Optional[float] = None,

        initial_condition : Optional[InitialCondition] = None,

    ) -> np.ndarray :
    """
    Exact solution u(x, t) = initial_condition(x - a t).
    """
    t = FINAL_TIME if t is None else t
    a = VELOCITY if a is None else a
    initial_condition = u_ini if initial_condition is None else initial_condition

    foot = x - a * t
    values = initial_condition(foot)

    return values
