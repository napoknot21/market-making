from __future__ import annotations

from typing import List
from dataclasses import dataclass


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
