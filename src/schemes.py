"""
Finite difference schemes, given by their coefficients (c_{-1}, c_0, c_1).

To add a 3-point scheme : write its function of s = lambda * a, then add it to SCHEMES.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

from src.params import LAMBDA_RATIO, VELOCITY


Coefficients = Tuple[float, float, float]
SchemeFunction = Callable[[float], Coefficients]


def centered (s : float) -> Coefficients :
    """
    Centered scheme.
    """
    cm1 = s / 2
    c0 = 1.0
    c1 = -s / 2

    return cm1, c0, c1


def upwind (s : float) -> Coefficients :
    """
    Upwind scheme (left).
    """
    cm1 = s
    c0 = 1 - s
    c1 = 0.0

    return cm1, c0, c1


def downwind (s : float) -> Coefficients :
    """
    Downwind scheme (right).
    """
    cm1 = 0.0
    c0 = 1 + s
    c1 = -s

    return cm1, c0, c1


def lax_friedrichs (s : float) -> Coefficients :
    """
    Lax-Friedrichs scheme.
    """
    cm1 = (1 + s) / 2
    c0 = 0.0
    c1 = (1 - s) / 2

    return cm1, c0, c1


def lax_wendroff (s : float) -> Coefficients :
    """
    Lax-Wendroff scheme.
    """
    cm1 = s * (1 + s) / 2
    c0 = 1 - s**2
    c1 = -s * (1 - s) / 2

    return cm1, c0, c1


SCHEMES : Dict[str, SchemeFunction] = {

    "Centré" : centered,
    "Décentré à gauche" : upwind,
    "Décentré à droite" : downwind,
    "Lax-Friedrichs" : lax_friedrichs,
    "Lax-Wendroff" : lax_wendroff,

}


def coefficients (

        lam : Optional[float] = None,
        a : Optional[float] = None,

        schemes : Optional[Dict[str, SchemeFunction]] = None,

    ) -> Dict[str, Coefficients] :
    """
    Return {scheme name : (c_{-1}, c_0, c_1)}.
    """
    lam = LAMBDA_RATIO if lam is None else lam
    a = VELOCITY if a is None else a
    schemes = SCHEMES if schemes is None else schemes

    s = lam * a
    values = {name : function(s) for name, function in schemes.items()}

    return values
