"""
Space-time discretization and time stepping.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from src.norms import norm_2, norm_inf
from src.params import FINAL_TIME, GRID_SIZE, LAMBDA_RATIO, VELOCITY
from src.problem import InitialCondition, u_exact, u_ini


def space_discretize (

        J : Optional[int] = None,
        lam : Optional[float] = None,
        T : Optional[float] = None,

        tolerance : float = 1e-10,

    ) -> Tuple[float, float, np.ndarray, int] :
    """
    Return dx, dt, the J grid points of [0, 1[ and the number of steps M.

    The tolerance avoids losing a step to rounding when T / dt is an integer.
    """
    J = GRID_SIZE if J is None else J
    lam = LAMBDA_RATIO if lam is None else lam
    T = FINAL_TIME if T is None else T

    dx = 1 / J
    dt = lam * dx
    x = np.arange(J) * dx
    M = int(np.floor(T / dt + tolerance))

    return dx, dt, x, M


def scheme (

        dx : float,
        dt : float,
        x : np.ndarray,
        M : int,

        cm1 : float,
        c0 : float,
        c1 : float,

        a : Optional[float] = None,
        initial_condition : Optional[InitialCondition] = None,

    ) -> Tuple[np.ndarray, np.ndarray, float, float] :
    """
    Apply M steps of the scheme with coefficients (cm1, c0, c1).

    Return the numerical and exact solutions at t_M, and the errors
    max_n ||U^n - exact||_q for q = 2 and q = inf.
    """
    a = VELOCITY if a is None else a
    initial_condition = u_ini if initial_condition is None else initial_condition

    u = initial_condition(x)
    u_bar = u_exact(x, t=0.0, a=a, initial_condition=initial_condition)

    error_2 = 0.0
    error_inf = 0.0

    for n in range(1, M + 1) :

        left = np.roll(u, 1)        # left[j] = u[j-1], with u[-1] = u[J-1]
        right = np.roll(u, -1)      # right[j] = u[j+1], with u[J] = u[0]
        u = cm1 * left + c0 * u + c1 * right

        u_bar = u_exact(x, t=n * dt, a=a, initial_condition=initial_condition)
        difference = u - u_bar

        error_2 = max(error_2, norm_2(difference, dx))
        error_inf = max(error_inf, norm_inf(difference))

    return u, u_bar, error_2, error_inf
