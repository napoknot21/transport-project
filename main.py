from __future__ import annotations

"""
Transport equation project : run the exercises and print the answers.

python main.py          runs every exercise
python main.py 3 5      runs exercises 3 and 5 only
"""

import sys
import argparse

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.figure import Figure

from src.analysis import build_matrix, convergence_errors, max_power_norms, observed_orders
from src.console import error, info, result
from src.params import CONVERGENCE_GRID_SIZES, VELOCITY
from src.schemes import coefficients
from src.solver import scheme, space_discretize
from src.utils import plot_errors, plot_solutions, save_figure


TOLERANCE = 1e-6                        # Rounding margin for the [+] / [-] marks


def title (text : str) -> None :
    """
    Print a section title.
    """
    line = "=" * 70

    print(f"\n{line}\n{text}\n{line}")


def save (fig : Figure, name : str) -> None :
    """
    Save a figure. A failure is reported but does not stop the exercise.
    """
    try :
        for file_path in save_figure(fig, name) :
            result(f"Figure saved: {file_path}", True)

    except OSError as exc :
        error(f"Figure {name} not saved: {exc}")


def exercise_1 () -> None :
    """
    Exact solution is 1-periodic in space.
    """
    title("Exercise 1: periodicity of the exact solution")

    print("""
  For all (x, t) in R x (0, T):
    ū(x + 1, t) = u_ini(x + 1 - at)
                = u_ini((x - at) + 1)
                = u_ini(x - at)          since u_ini is 1-periodic
                = ū(x, t).
[+] Hence ū is 1-periodic in space.""")


def exercise_2 () -> None :
    """
    Initial condition is 1-periodic.
    """
    title("Exercise 2: periodicity of the initial condition")
    
    print("""
  For all x in R, since sin is 2π-periodic:
    u_ini(x + 1) = sin(2πx + 2π) = sin(2πx) = u_ini(x).
[+] Hence u_ini is 1-periodic.""")


def exercise_3 () -> None :
    """
    Discretization, schemes and plots at t_M.
    """
    title("Exercise 3: implementation of the schemes")

    print("""
[*] 3.1 Discretization
  We use the J points x_j = j Δx with 0 <= j <= J-1. We leave out x = 1:
  by periodicity it carries the same value as x_0 = 0, so keeping it would
  count that point twice. M is the integer part of T/Δt.
""")
    dx, dt, x, M = space_discretize()
    info(f"a = {VELOCITY}, Δx = {dx:.3f}, Δt = {dt:.3f}, {len(x)} points, "
         f"M = {M}, t_M = {M * dt:.2f}")

    print("""
[*] 3.2 Periodicity
  Only the two ends of the grid need care. The left neighbour of the first
  point is the last one (u_{-1}^n = u_{J-1}^n), and the right neighbour of
  the last point is the first one (u_J^n = u_0^n). In scheme, np.roll shifts
  the vector circularly, which handles both cases without any special test.

[*] 3.3 Coefficients, with s = λa
  Scheme               c_{-1}       c_0        c_1
  Centered             s/2          1          -s/2
  Upwind (left)        s            1 - s      0
  Downwind (right)     0            1 + s      -s
  Lax-Friedrichs       (1+s)/2      0          (1-s)/2
  Lax-Wendroff         s(1+s)/2     1 - s²     -s(1-s)/2

[*] Results at time t_M:""")
    
    results = {}
    
    for name, coeffs in coefficients().items() :
    
        cm1, c0, c1 = coeffs
        u, u_bar, _, _ = scheme(dx, dt, x, M, cm1, c0, c1)
        
        amplitude = np.abs(u).max()
        max_error = np.abs(u - u_bar).max()
        
        results[name] = u
        
        bounded = amplitude <= 1 + TOLERANCE        # The exact solution has amplitude 1
        result(f"{name:18s} max|u| = {amplitude:.2f}   max error = {max_error:.3f}", bounded)

    save(plot_solutions(x, M * dt, results), "ex3_solutions")

    print("""
[*] Observations:
  The exact solution keeps an amplitude of 1, so the plots are easy to read.
  The centered and downwind schemes go above it (1.70 and 3.25), which
  already suggests that they are unstable.

  Upwind and Lax-Friedrichs do the opposite: they flatten the sine wave.
  This is numerical diffusion, and Lax-Friedrichs suffers from it the most.

  Lax-Wendroff is clearly the best here. We can hardly tell it apart from
  the exact solution.""")


def exercise_4 () -> None :
    """
    Consistency of the upwind scheme.
    """
    title("Exercise 4: consistency of the upwind scheme")

    print("""
  When no point is given, ū, ∂tū and ∂xū are taken at (x_j, t_n). Since
  λ = Δt/Δx, the definition of the consistency error gives
    κ_j^n = (ū(x_j, t_{n+1}) - ū)/Δt + a (ū - ū(x_{j-1}, t_n))/Δx.

  As ū is C², we can expand it to order 2 (Taylor-Lagrange): there are
  τ in (t_n, t_{n+1}) and ξ in (x_{j-1}, x_j) such that
    ū(x_j, t_{n+1}) = ū + Δt ∂tū + (Δt²/2) ∂ttū(x_j, τ)
    ū(x_{j-1}, t_n) = ū - Δx ∂xū + (Δx²/2) ∂xxū(ξ, t_n).

  We plug this into κ_j^n:
    κ_j^n = (∂tū + a ∂xū) + (Δt/2) ∂ttū(x_j, τ) - (aΔx/2) ∂xxū(ξ, t_n).

  The first bracket is zero, since ū solves (P). What is left gives
    |κ_j^n| <= C (Δt + Δx),  C = (1/2) max(sup|∂ttū|, a sup|∂xxū|).

  C is finite: ∂xxū(x, t) = u_ini''(x - at) and ∂ttū = a² ∂xxū, and u_ini''
  is bounded because it is continuous and periodic.
[+] The scheme is consistent of order 1 in time and space.""")


def exercise_5 () -> None :
    """
    Stability : norms of Q^n, maximum norm criterion and Fourier analysis.
    """
    title("Exercise 5: stability")

    print("""
[*] 5.1 Matrices Q and norms
  Row j of Q has c_{-1} in column j-1, c_0 in column j and c_1 in column
  j+1. Because of periodicity the columns wrap around, which puts one extra
  coefficient in the top right corner and one in the bottom left corner.

  Here are the five matrices for J = 5, with s = λa and dots for zeros. The
  pattern is the same for any J.

  Centered:
    |    1  -s/2     .     .   s/2 |
    |  s/2     1  -s/2     .     . |
    |    .   s/2     1  -s/2     . |
    |    .     .   s/2     1  -s/2 |
    | -s/2     .     .   s/2     1 |

  Upwind (left):
    | 1-s    .    .    .    s |
    |   s  1-s    .    .    . |
    |   .    s  1-s    .    . |
    |   .    .    s  1-s    . |
    |   .    .    .    s  1-s |

  Downwind (right):
    | 1+s   -s    .    .    . |
    |   .  1+s   -s    .    . |
    |   .    .  1+s   -s    . |
    |   .    .    .  1+s   -s |
    |  -s    .    .    .  1+s |

  Lax-Friedrichs:
    |       .  (1-s)/2        .        .  (1+s)/2 |
    | (1+s)/2        .  (1-s)/2        .        . |
    |       .  (1+s)/2        .  (1-s)/2        . |
    |       .        .  (1+s)/2        .  (1-s)/2 |
    | (1-s)/2        .        .  (1+s)/2        . |

  Lax-Wendroff:
    |      1-s²  -s(1-s)/2          .          .   s(1+s)/2 |
    |  s(1+s)/2       1-s²  -s(1-s)/2          .          . |
    |         .   s(1+s)/2       1-s²  -s(1-s)/2          . |
    |         .          .   s(1+s)/2       1-s²  -s(1-s)/2 |
    | -s(1-s)/2          .          .   s(1+s)/2       1-s² |

[*] Maximum of the norms for 0 <= n <= M:""")
    _, _, _, M = space_discretize()

    for name, (cm1, c0, c1) in coefficients().items() :

        Q = build_matrix(cm1, c0, c1)
        max_2, max_inf = max_power_norms(Q, M)
        
        stable = max_2 <= 1 + TOLERANCE
        result(f"{name:18s} 2-norm: {max_2:9.3g}   inf-norm: {max_inf:9.3g}", stable)

    print("""
[*] Observations:
  Two groups appear. For the centered and downwind schemes the norms become
  very large, so some vectors are amplified again and again. For the other
  three, the 2-norm never exceeds 1.

  In the inf-norm, upwind and Lax-Friedrichs also stay at 1. Lax-Wendroff
  goes up to 1.31: it can overshoot a little, but nothing blows up.

[*] 5.2 Stability in the inf-norm
  Suppose that all c_l are >= 0 and that they sum to 1. For any j,
    |u_j^{n+1}| <= sum_l c_l |u_{j+l}^n| <= (sum_l c_l) ||U^n||_inf
                 = ||U^n||_inf.
  So ||Q||_inf <= 1, and then ||Q^n||_inf <= ||Q||_inf^n <= 1 for all n.
  The scheme is stable, with C_0 = 1.

  The coefficients of our five schemes always sum to 1, so we only have to
  look at their signs (s = λa > 0):
  - Upwind: we need 1 - s >= 0, that is λa <= 1.
  - Lax-Friedrichs: we need (1-s)/2 >= 0, so λa <= 1 again.
  - Lax-Wendroff: c_0 >= 0 asks for s <= 1 and c_1 >= 0 asks for s >= 1.
    Only λa = 1 is left.
  - Centered and downwind: c_1 is negative (-s/2 and -s) whatever the value
    of λa, so the criterion never applies.
  Careful: this condition is sufficient, not necessary. When it fails, it
  does not prove that the scheme is unstable.

[*] 5.3 Fourier analysis (2-norm)
  With u_j^n = g^n e^{ijθ}, we have g(θ) = c_{-1} e^{-iθ} + c_0 + c_1 e^{iθ}.

  Centered: g = 1 - i s sin θ
    |g|² = 1 + s² sin²θ
    > 1 whenever sin θ != 0: unstable for all λa > 0.

  Upwind: g = 1 - s + s e^{-iθ}
    |g|² = (1-s)² + s² + 2s(1-s) cos θ = 1 - 2s(1-s)(1 - cos θ)
    <= 1 for all θ if and only if λa <= 1.

  Downwind: g = 1 + s - s e^{iθ}
    |g|² = (1+s)² + s² - 2s(1+s) cos θ = 1 + 2s(1+s)(1 - cos θ)
    > 1 whenever cos θ != 1: unstable for all λa > 0.

  Lax-Friedrichs: g = cos θ - i s sin θ
    |g|² = cos²θ + s² sin²θ = 1 - (1-s²) sin²θ
    <= 1 for all θ if and only if λa <= 1.

  Lax-Wendroff: g = 1 - s²(1 - cos θ) - i s sin θ
    Setting y = 1 - cos θ, so that sin²θ = 2y - y²:
    |g|² = (1 - s²y)² + s²(2y - y²) = 1 - s²(1-s²)(1 - cos θ)²
    <= 1 for all θ if and only if λa <= 1.

  We took λa = 0.8, so upwind, Lax-Friedrichs and Lax-Wendroff are stable in
  the 2-norm and the other two are not. This is what we saw in 5.1.""")


def exercise_6 () -> None :
    """
    Convergence : errors, observed orders and log-log plot.
    """
    title("Exercise 6: convergence")

    print("""
[*] 6.1 Error computation
  We added the two errors to the output of scheme. At each time step it
  compares U^n with the exact solution and keeps the largest error so far,
  in the discrete 2-norm and in the inf-norm.

[*] 6.2 Orders of convergence
  Between two grids, we estimate the order by log(e_1/e_2) / log(Δx_1/Δx_2).""")
    steps, errors_2, errors_inf = convergence_errors()
    tables = [("2-norm", errors_2), ("Inf-norm", errors_inf)]
    header = "".join(f"{f'J={n}':>10s}" for n in CONVERGENCE_GRID_SIZES)

    for table_title, errors in tables :

        print(f"\n    {table_title:18s}{header}   orders")

        for name, values in errors.items() :

            orders = observed_orders(steps, values)
            values_text = "".join(f"{value:10.2e}" for value in values)
            orders_text = "  ".join(f"{order:.2f}" for order in orders)
            converges = bool(np.all(orders > 0))
            result(f"{name:18s}{values_text}   {orders_text}", converges)

    save(plot_errors(steps, errors_2, errors_inf), "ex6_errors")

    print("""
[*] Observations:
  Both norms tell the same story. Upwind and Lax-Friedrichs are of order 1.
  Lax-Wendroff is of order 2, and its errors are much smaller.

  The other two do not converge. Downwind blows up from J = 50 onwards. The
  centered scheme looks fine at first, with an order close to 1 up to
  J = 100, and then blows up at J = 200. The negative values in the table
  are not real orders, they only show that the error grows.

[*] Link with exercise 5:
  The three schemes that converge are the three that are stable in the
  2-norm for λa = 0.8, as expected.

  The centered scheme is the surprising one: why does it seem to work on
  coarse grids? Our initial condition contains a single mode, θ = 2πΔx, and
  |g| is close to 1 for it. Rounding errors (about 1e-16), however, contain
  all the modes. The worst one, θ = π/2, is multiplied by
  (1 + 0.64)^(1/2) = 1.28 at each step. With J = 200 there are 187 steps,
  and 1.28^187 is around 1e20, so the rounding errors end up larger than
  the solution itself.

  Downwind blows up earlier for the same reason: its worst factor, at θ = π,
  is 1 + 2λa = 2.6.""")


EXERCISES : Dict[int, Callable[[], None]] = {

    1 : exercise_1,
    2 : exercise_2,
    3 : exercise_3,
    4 : exercise_4,
    5 : exercise_5,
    6 : exercise_6,

}


def parse_arguments () -> List[int] :
    """
    Read the exercise numbers given on the command line (possibly none).
    """
    parser = argparse.ArgumentParser(description="Transport equation project")
    parser.add_argument("numbers", nargs="*", type=int, help="exercises to run (default : all)")

    numbers = parser.parse_args().numbers
    unknown = [number for number in numbers if number not in EXERCISES]

    if unknown :
        parser.error(f"unknown exercises {unknown}, choose from {list(EXERCISES)}")

    return numbers


def main (numbers : Optional[Sequence[int]] = None) -> int :
    """
    Run the chosen exercises (all by default), then display the figures.

    An exercise that fails does not stop the others.
    Return the exit code : 0 if every exercise succeeded, 1 otherwise.
    """
    numbers = list(EXERCISES) if not numbers else numbers
    failed = []

    # Avoids encoding errors on λ, Δ... in some Windows terminals
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    for number in numbers :

        try :
            EXERCISES[number]()

        except Exception as exc :
            error(f"Exercise {number} failed: {type(exc).__name__}: {exc}")
            failed.append(number)

    print()
    result(f"{len(numbers) - len(failed)}/{len(numbers)} exercises completed", not failed)

    if plt.get_fignums() :
        info("Close the figure windows to exit")
        plt.show()

    return 1 if failed else 0


if __name__ == "__main__" :

    try :
        sys.exit(main(parse_arguments()))

    except KeyboardInterrupt :
        error("Interrupted by user")
        sys.exit(130)
