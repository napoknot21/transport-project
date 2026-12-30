"""
Plotting utilities.
"""
from __future__ import annotations

import os

from typing import Dict, List, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.figure import Figure

from src.params import FIGURE_DPI, FIGURE_FORMATS, FIGURES_ABS_DIR_PATH
from src.problem import InitialCondition, u_exact


def save_figure (

        fig : Figure,
        name : str,

        directory_path : Optional[str] = None,
        formats : Optional[Sequence[str]] = None,

    ) -> List[str] :
    """
    Save a figure in each format (PDF and PNG by default) and return the file paths.
    """
    directory_path = FIGURES_ABS_DIR_PATH if directory_path is None else directory_path
    formats = FIGURE_FORMATS if formats is None else formats

    os.makedirs(directory_path, exist_ok=True)
    file_paths = []

    for extension in formats :

        file_path = os.path.join(directory_path, f"{name}.{extension}")
        fig.savefig(file_path, bbox_inches="tight", dpi=FIGURE_DPI)
        file_paths.append(file_path)

    return file_paths


def plot_solutions (

        x : np.ndarray,
        t : float,
        results : Dict[str, np.ndarray],

        a : Optional[float] = None,
        initial_condition : Optional[InitialCondition] = None,

        name : Optional[str] = None,
        directory_path : Optional[str] = None,

        columns : int = 3,

    ) -> Figure :
    """
    Plot numerical and exact solutions, one panel per scheme.

    The figure is saved only when name is given.
    """
    fine_x = np.linspace(0, 1, 400)
    exact = u_exact(fine_x, t=t, a=a, initial_condition=initial_condition)

    labels = list(results)
    count = len(labels)
    rows = int(np.ceil(count / columns))
    size = (4 * columns, 3.25 * rows)

    fig, axes = plt.subplots(rows, columns, figsize=size, sharex=True, sharey=True, squeeze=False)

    for i, ax in enumerate(axes.flat) :

        if i < count :

            label = labels[i]

            ax.plot(fine_x, exact, color="0.55", label="exact")
            ax.plot(x, results[label], "o-", color="C0", ms=4, lw=1, label="numerical")

            ax.set_title(label)
            ax.set_xlabel("x")
            ax.tick_params(labelbottom=True)
            ax.grid(alpha=0.3)

        else :
            ax.axis("off")

    axes[0, 0].legend()
    fig.suptitle(f"Solutions at time $t_M$ = {t:.2f}")
    fig.tight_layout()

    if name is not None :
        save_figure(fig, name, directory_path=directory_path)

    return fig


def plot_errors (

        steps : np.ndarray,
        errors_2 : Dict[str, np.ndarray],
        errors_inf : Dict[str, np.ndarray],

        name : Optional[str] = None,
        directory_path : Optional[str] = None,

        y_min : float = 1e-4,
        y_max : float = 10.0,

    ) -> Figure :
    """
    Log-log plot of the errors against dx, with reference slopes 1 and 2.

    The vertical axis is cut at y_max : errors of unstable schemes leave the frame.
    The figure is saved only when name is given.
    """
    markers = ["o", "s", "^", "D", "v"]
    panels = [("2-norm", errors_2), ("Infinity norm", errors_inf)]

    slope_1 = 2 * steps
    slope_2 = 4 * steps**2
    tick_labels = [f"1/{round(1 / dx)}" for dx in steps]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, (panel_title, errors) in zip(axes, panels) :

        for i, (label, values) in enumerate(errors.items()) :

            marker = markers[i % len(markers)]
            ax.loglog(steps, values, marker=marker, color=f"C{i}", label=label)

        ax.loglog(steps, slope_1, "--", color="0.5", lw=1, label="slope 1")
        ax.loglog(steps, slope_2, ":", color="0.5", lw=1.5, label="slope 2")

        ax.set_xticks(steps, tick_labels)
        ax.minorticks_off()
        ax.set_title(panel_title)
        ax.set_xlabel("Δx")
        ax.grid(alpha=0.3)

    axes[0].set_ylim(y_min, y_max)
    axes[0].set_ylabel("error")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()

    if name is not None :
        save_figure(fig, name, directory_path=directory_path)

    return fig
