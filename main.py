"""
Transport equation project : run the exercises and print the answers.

python main.py          runs every exercise
python main.py 3 5      runs exercises 3 and 5 only
"""
from __future__ import annotations

import sys
import argparse

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt

from src.analysis import build_matrix, convergence_errors, max_power_norms, observed_orders
from src.params import CONVERGENCE_GRID_SIZES, VELOCITY
from src.schemes import coefficients
from src.solver import scheme, space_discretize
from src.utils import plot_errors, plot_solutions


def title (text : str) -> None :
    """
    Print a section title.
    """
    line = "=" * 70

    print(f"\n{line}\n{text}\n{line}")


def exercise_1 () -> None :
    """
    Exact solution is 1-periodic in space.
    """
    title("Exercice 1 : périodicité de la solution exacte")
    print("""
  Pour tout (x, t) dans R x (0, T) :
    ū(x + 1, t) = u_ini(x + 1 - at)
                = u_ini((x - at) + 1)
                = u_ini(x - at)          car u_ini est 1-périodique
                = ū(x, t).
  Donc ū est 1-périodique en espace.""")


def exercise_2 () -> None :
    """
    Initial condition is 1-periodic.
    """
    title("Exercice 2 : périodicité de la condition initiale")
    print("""
  Pour tout x dans R, comme sin est 2π-périodique :
    u_ini(x + 1) = sin(2πx + 2π) = sin(2πx) = u_ini(x).
  Donc u_ini est 1-périodique.""")


def exercise_3 () -> None :
    """
    Discretization, schemes and plots at t_M.
    """
    title("Exercice 3 : implémentation des schémas")

    print("""
3.1 Discrétisation
  On prend les J points x_j = j Δx, 0 <= j <= J-1. Le point x = 1 n'en fait
  pas partie : par périodicité u_J^n = u_0^n, il ferait double emploi avec
  x_0 = 0. Le nombre de pas de temps est M = partie entière de T/Δt.
""")
    dx, dt, x, M = space_discretize()
    print(f"  a = {VELOCITY}, Δx = {dx:.3f}, Δt = {dt:.3f}, {len(x)} points, "
          f"M = {M}, t_M = {M * dt:.2f}")

    print("""
3.2 Périodicité
  Au premier point, le voisin de gauche est u_{-1}^n = u_{J-1}^n.
  Au dernier point, le voisin de droite est u_J^n = u_0^n.
  La fonction scheme obtient ces voisins par décalage circulaire (np.roll).

3.3 Coefficients, avec s = λa
  Schéma               c_{-1}       c_0        c_1
  Centré               s/2          1          -s/2
  Décentré à gauche    s            1 - s      0
  Décentré à droite    0            1 + s      -s
  Lax-Friedrichs       (1+s)/2      0          (1-s)/2
  Lax-Wendroff         s(1+s)/2     1 - s²     -s(1-s)/2

  Résultats au temps t_M :""")
    results = {}
    for name, coeffs in coefficients().items():
        cm1, c0, c1 = coeffs
        u, u_bar, _, _ = scheme(dx, dt, x, M, cm1, c0, c1)
        amplitude = np.abs(u).max()
        error = np.abs(u - u_bar).max()
        results[name] = u
        print(f"  {name:18s} max|u| = {amplitude:.2f}   "
              f"erreur max = {error:.3f}")

    plot_solutions(x, M * dt, results, name="ex3_solutions")

    print("""
  Observations :
  - Centré et décentré à droite : l'amplitude augmente alors que celle de la
    solution exacte reste égale à 1. C'est le signe d'une instabilité.
  - Décentré à gauche et Lax-Friedrichs : la solution reste bornée mais elle
    est amortie (diffusion numérique), davantage pour Lax-Friedrichs.
  - Lax-Wendroff : schéma le plus précis, amplitude presque conservée.

  Figure : figures/ex3_solutions.pdf""")


def exercise_4 () -> None :
    """
    Consistency of the upwind scheme.
    """
    title("Exercice 4 : consistance du schéma décentré à gauche")
    print("""
  On note ū, ∂tū, ∂xū les valeurs au point (x_j, t_n). Comme λ = Δt/Δx,
  l'erreur de consistance s'écrit
    κ_j^n = (ū(x_j, t_{n+1}) - ū)/Δt + a (ū - ū(x_{j-1}, t_n))/Δx.

  Taylor-Lagrange à l'ordre 2 (ū est de classe C²) : il existe τ dans
  ]t_n, t_{n+1}[ et ξ dans ]x_{j-1}, x_j[ tels que
    ū(x_j, t_{n+1}) = ū + Δt ∂tū + (Δt²/2) ∂ttū(x_j, τ)
    ū(x_{j-1}, t_n) = ū - Δx ∂xū + (Δx²/2) ∂xxū(ξ, t_n).

  En remplaçant :
    κ_j^n = (∂tū + a ∂xū) + (Δt/2) ∂ttū(x_j, τ) - (aΔx/2) ∂xxū(ξ, t_n).

  La parenthèse est nulle car ū est solution de (P). Donc
    |κ_j^n| <= C (Δt + Δx),  C = (1/2) max(sup|∂ttū|, a sup|∂xxū|).

  Ces sup sont finis : ∂xxū(x, t) = u_ini''(x - at) et ∂ttū = a² ∂xxū, avec
  u_ini'' continue et périodique, donc bornée.
  Le schéma est consistant d'ordre 1 en temps et en espace.""")


def exercise_5 () -> None :
    """
    Stability : norms of Q^n, maximum norm criterion and Fourier analysis.
    """
    title("Exercice 5 : stabilité")

    print("""
5.1 Matrices Q et normes
  Pour chaque schéma, Q est la matrice J x J dont la ligne j contient
    c_{-1} en colonne j-1,  c_0 en colonne j,  c_1 en colonne j+1,
  les indices étant pris modulo J. Q est donc tridiagonale, avec en plus
  c_{-1} en haut à droite et c_1 en bas à gauche (périodicité) :

        | c_0     c_1                c_{-1} |
        | c_{-1}  c_0     c_1               |
    Q = |         ...     ...     ...       |
        |                 c_{-1}  c_0   c_1 |
        | c_1                  c_{-1}   c_0 |

  Les valeurs de c_{-1}, c_0, c_1 sont celles du tableau 3.3.

  Maximum des normes pour 0 <= n <= M :""")
    _, _, _, M = space_discretize()

    for name, (cm1, c0, c1) in coefficients().items() :

        Q = build_matrix(cm1, c0, c1)
        max_2, max_inf = max_power_norms(Q, M)
        print(f"  {name:18s} norme 2 : {max_2:9.3g}   norme inf : {max_inf:9.3g}")

    print("""
  Observations :
  - Décentré à gauche et Lax-Friedrichs : les deux normes valent 1.
  - Lax-Wendroff : la norme 2 vaut 1 ; la norme inf dépasse un peu 1.
  - Centré et décentré à droite : les normes sont très grandes. Ces schémas
    amplifient certaines composantes à chaque pas de temps.

5.2 Stabilité pour la norme inf
  Supposons c_l >= 0 pour tout l et somme des c_l = 1. Alors, pour tout j,
    |u_j^{n+1}| <= somme_l c_l |u_{j+l}^n| <= (somme_l c_l) ||U^n||_inf
                 = ||U^n||_inf.
  Donc ||Q||_inf <= 1, puis ||Q^n||_inf <= ||Q||_inf^n <= 1 pour tout n :
  le schéma est stable avec C_0 = 1.

  Pour les 5 schémas la somme des coefficients vaut 1. Il reste à regarder
  leurs signes, avec s = λa > 0 :
  - Centré : c_1 = -s/2 < 0, le critère ne s'applique jamais.
  - Décentré à gauche : 1 - s >= 0, donc stable si λa <= 1.
  - Décentré à droite : c_1 = -s < 0, le critère ne s'applique jamais.
  - Lax-Friedrichs : (1-s)/2 >= 0, donc stable si λa <= 1.
  - Lax-Wendroff : c_0 >= 0 impose s <= 1 et c_1 >= 0 impose s >= 1.
    Le critère ne s'applique que pour λa = 1.
  Ce critère est seulement suffisant : quand il ne s'applique pas, il ne
  permet pas de conclure que le schéma est instable.

5.3 Analyse de Fourier (norme 2)
  Avec u_j^n = g^n e^{ijθ}, on a g(θ) = c_{-1} e^{-iθ} + c_0 + c_1 e^{iθ}.

  Centré : g = 1 - i s sin θ
    |g|² = 1 + s² sin²θ
    > 1 dès que sin θ != 0 : instable pour tout λa > 0.

  Décentré à gauche : g = 1 - s + s e^{-iθ}
    |g|² = (1-s)² + s² + 2s(1-s) cos θ = 1 - 2s(1-s)(1 - cos θ)
    <= 1 pour tout θ si et seulement si λa <= 1.

  Décentré à droite : g = 1 + s - s e^{iθ}
    |g|² = (1+s)² + s² - 2s(1+s) cos θ = 1 + 2s(1+s)(1 - cos θ)
    > 1 dès que cos θ != 1 : instable pour tout λa > 0.

  Lax-Friedrichs : g = cos θ - i s sin θ
    |g|² = cos²θ + s² sin²θ = 1 - (1-s²) sin²θ
    <= 1 pour tout θ si et seulement si λa <= 1.

  Lax-Wendroff : g = 1 - s²(1 - cos θ) - i s sin θ
    On pose y = 1 - cos θ, d'où sin²θ = 2y - y² :
    |g|² = (1 - s²y)² + s²(2y - y²) = 1 - s²(1-s²)(1 - cos θ)²
    <= 1 pour tout θ si et seulement si λa <= 1.

  Avec λa = 0.8, les schémas décentré à gauche, Lax-Friedrichs et
  Lax-Wendroff sont stables en norme 2, ce qui confirme les calculs du 5.1.""")


def exercise_6 () -> None :
    """
    Convergence : errors, observed orders and log-log plot.
    """
    title("Exercice 6 : convergence")

    print("""
6.1 Calcul des erreurs
  La fonction scheme renvoie aussi les erreurs maximales sur 0 <= n <= M,
  en norme 2 discrète et en norme inf.

6.2 Ordres de convergence
  Ordre observé entre deux grilles : log(e_1/e_2) / log(Δx_1/Δx_2).""")
    steps, errors_2, errors_inf = convergence_errors()
    tables = [("Norme 2", errors_2), ("Norme inf", errors_inf)]
    header = "".join(f"{f'J={n}':>10s}" for n in CONVERGENCE_GRID_SIZES)

    for table_title, errors in tables :

        print(f"\n  {table_title:18s}{header}   ordres")

        for name, values in errors.items() :

            orders = observed_orders(steps, values)
            values_text = "".join(f"{value:10.2e}" for value in values)
            orders_text = "  ".join(f"{order:.2f}" for order in orders)
            print(f"  {name:18s}{values_text}   {orders_text}")

    plot_errors(steps, errors_2, errors_inf, name="ex6_erreurs")

    print("""
  Observations (identiques dans les deux normes) :
  - Décentré à gauche et Lax-Friedrichs : ordre 1.
  - Lax-Wendroff : ordre 2, avec des erreurs bien plus petites.
  - Décentré à droite : l'erreur explose dès J = 50.
  - Centré : l'erreur semble décroître à l'ordre 1 jusqu'à J = 100, puis
    explose à J = 200.

  Lien avec l'exercice 5 :
  - Les trois schémas stables en norme 2 pour λa = 0.8 convergent. Les deux
    schémas instables ne convergent pas.
  - Le cas du schéma centré est trompeur. La donnée initiale ne contient que
    le mode θ = 2πΔx, pour lequel |g| est proche de 1. Mais les erreurs
    d'arrondi (environ 1e-16) contiennent tous les modes. Le plus instable,
    θ = π/2, est multiplié par (1 + 0.64)^(1/2) = 1.28 à chaque pas.
    Pour J = 200, M = 187 et 1.28^187 est de l'ordre de 1e20 : les arrondis
    finissent par dominer la solution.
  - Le décentré à droite explose plus tôt car son facteur maximal, atteint en
    θ = π, vaut 1 + 2λa = 2.6.

  Figure : figures/ex6_erreurs.pdf (axe vertical coupé à 10)""")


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


def main (numbers : Optional[Sequence[int]] = None) -> None :
    """
    Run the chosen exercises (all by default), then display the figures.
    """
    numbers = list(EXERCISES) if not numbers else numbers

    # Avoids encoding errors on λ, Δ... in some Windows terminals
    sys.stdout.reconfigure(encoding="utf-8")

    for number in numbers :
        EXERCISES[number]()

    plt.show()


if __name__ == "__main__" :
    main(parse_arguments())
