from __future__ import annotations

from typing import List
from pathlib import Path
from dataclasses import dataclass


# Project paths
ROOT_DIR : Path = Path(__file__).resolve().parent.parent

RESULTS_DIR_NAME : str = "results"
RESULTS_DIR : Path = ROOT_DIR / RESULTS_DIR_NAME


@dataclass
class ModelParams :
    """
    All the parameters of the Avellaneda-Stoikov model.

    Default values are the ones used in the original paper (2008).
    """

    S0 : float = 100.0      # initial mid price
    T : float = 1.0         # trading horizon
    sigma : float = 2.0     # volatility of the mid price
    dt : float = 0.005      # time step (T / dt = 200 steps)

    gamma : float = 0.1     # risk aversion
    
    k : float = 1.5         # how fast the fill probability drops with distance
    A : float = 140.0       # base arrival rate of orders

    fill_method : str = "exact"     # "exact": 1 - exp(-lambda * dt), "paper": lambda * dt


# Simulation settings
N_SIMULATIONS : int = 1000
SEED : int = 42


# Risk aversions compared in the sensitivity analysis
GAMMAS : List[float] = [0.01, 0.1, 0.5]


# Plot settings
INVENTORY_COLOR = "tab:blue"
SYMMETRIC_COLOR = "tab:orange"


# Output files, all saved in RESULTS_DIR
TRAJECTORY_PLOT : Path = RESULTS_DIR / "trajectory.png"
PNL_PLOT : Path = RESULTS_DIR / "pnl_distribution.png"
INVENTORY_PLOT : Path = RESULTS_DIR / "inventory_distribution.png"
GAMMA_PLOT : Path = RESULTS_DIR / "gamma_sensitivity.png"

SUMMARY_CSV : Path = RESULTS_DIR / "summary.csv"
