"""
Stability and convergence analysis.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from src.params import CONVERGENCE_GRID_SIZES, FINAL_TIME, GRID_SIZE, LAMBDA_RATIO, VELOCITY
from src.problem import InitialCondition
from src.schemes import SchemeFunction, coefficients
from src.solver import scheme, space_discretize


def build_matrix (

        cm1 : float,
        c0 : float,
        c1 : float,

        J : Optional[int] = None,

    ) -> np.ndarray :
    """
    Return the J x J periodic matrix Q such that U^{n+1} = Q U^n.
    """
    J = GRID_SIZE if J is None else J

    identity = np.eye(J)
    lower = np.roll(identity, -1, axis=1)       # Ones at (j, j-1) and (0, J-1)
    upper = np.roll(identity, 1, axis=1)        # Ones at (j, j+1) and (J-1, 0)

    Q = cm1 * lower + c0 * identity + c1 * upper

    return Q


def max_power_norms (Q : np.ndarray, M : int) -> Tuple[float, float] :
    """
    Return max ||Q^n||_2 and max ||Q^n||_inf for 0 <= n <= M.
    """
    power = np.eye(len(Q))

    max_2 = 1.0
    max_inf = 1.0

    for _ in range(M) :

        power = Q @ power

        max_2 = max(max_2, float(np.linalg.norm(power, 2)))
        max_inf = max(max_inf, float(np.linalg.norm(power, np.inf)))

    return max_2, max_inf


def convergence_errors (

        J_list : Optional[Sequence[int]] = None,
        lam : Optional[float] = None,
        T : Optional[float] = None,
        a : Optional[float] = None,

        schemes : Optional[Dict[str, SchemeFunction]] = None,
        initial_condition : Optional[InitialCondition] = None,

    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray]] :
    """
    Return the space steps and, for each scheme, the errors for q = 2 and q = inf.
    """
    J_list = CONVERGENCE_GRID_SIZES if J_list is None else J_list
    lam = LAMBDA_RATIO if lam is None else lam
    T = FINAL_TIME if T is None else T
    a = VELOCITY if a is None else a

    steps = np.array([1 / J for J in J_list])

    errors_2 = {}
    errors_inf = {}

    for name, (cm1, c0, c1) in coefficients(lam=lam, a=a, schemes=schemes).items() :

        values_2 = []
        values_inf = []

        for J in J_list :

            dx, dt, x, M = space_discretize(J=J, lam=lam, T=T)
            _, _, error_2, error_inf = scheme(

                dx, dt, x, M, cm1, c0, c1,
                a=a,
                initial_condition=initial_condition,

            )

            values_2.append(error_2)
            values_inf.append(error_inf)

        errors_2[name] = np.array(values_2)
        errors_inf[name] = np.array(values_inf)

    return steps, errors_2, errors_inf


def observed_orders (steps : np.ndarray, errors : np.ndarray) -> np.ndarray :
    """
    Return the observed order between each pair of successive grids.
    """
    error_ratios = np.log(errors[:-1] / errors[1:])
    step_ratios = np.log(steps[:-1] / steps[1:])

    orders = error_ratios / step_ratios

    return orders
