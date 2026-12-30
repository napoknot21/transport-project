"""
Project parameters and paths (constants only).
"""
from __future__ import annotations

import os


FINAL_TIME = 0.75                       # T
VELOCITY = 1.0                          # a > 0
GRID_SIZE = 20                          # J, number of points on [0, 1)
LAMBDA_RATIO = 0.8                      # lambda = dt / dx
CONVERGENCE_GRID_SIZES = (25, 50, 100, 200)

ROOT_ABS_DIR_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_ABS_DIR_PATH = os.path.join(ROOT_ABS_DIR_PATH, "figures")

FIGURE_FORMATS = ("pdf", "png")
FIGURE_DPI = 200                        # Resolution of the PNG files
