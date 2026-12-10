from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from typing import Dict, Optional, Sequence, Tuple
from pathlib import Path
from matplotlib.figure import Figure

from src.config import INVENTORY_COLOR, SYMMETRIC_COLOR


def _finish (

        fig : Optional[Figure] = None,
        save_path : Optional[Path] = None

    ) -> Figure :
    """
    Tighten the layout of a figure and optionally save it to disk.

    Falls back to the current figure when `fig` is None.
    """
    if fig is None :
        fig = plt.gcf()

    fig.tight_layout()

    if save_path is not None :
        fig.savefig(save_path, dpi=150)

    return fig


def plot_trajectory (

        t : np.ndarray,
        S : np.ndarray,
        r : np.ndarray,

        bid : np.ndarray,
        ask : np.ndarray,

        q : np.ndarray,

        save_path : Optional[Path] = None,

    ) -> Figure :
    """
    Plot a single trajectory.

    Top panel: mid price, reservation price, bid and ask.
    Bottom panel: inventory over time.
    """
    fig, (ax_price, ax_q) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax_price.plot(t, S, color="black", lw=1.2, label="Mid $S_t$")
    ax_price.plot(t, r, color="tab:purple", lw=1, ls="--", label="Reservation $r_t$")
    
    ax_price.plot(t, bid, color="tab:green", lw=0.8, alpha=0.8, label="Bid $p^b$")
    ax_price.plot(t, ask, color="tab:red", lw=0.8, alpha=0.8, label="Ask $p^a$")

    ax_price.set_ylabel("Price")
    ax_price.set_title("Inventory strategy trajectory")
    
    ax_price.legend(loc="best")
    ax_price.grid(alpha=0.3)

    ax_q.step(t, q, where="post", color=INVENTORY_COLOR)
    ax_q.axhline(0, color="grey", lw=0.8)

    ax_q.set_xlabel("Time $t$")
    ax_q.set_ylabel("Inventory $q_t$")
    
    ax_q.grid(alpha=0.3)

    return _finish(fig, save_path)


def plot_pnl_distribution (

        pnl_inventory : np.ndarray,
        pnl_symmetric : np.ndarray,

        bins : int = 50,

        save_path : Optional[Path] = None,

    ) -> Figure :
    """
    Overlay the final PnL histograms of both strategies.

    Dashed vertical lines mark each strategy's mean PnL.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    all_pnl = np.concatenate([pnl_inventory, pnl_symmetric])
    edges = np.linspace(all_pnl.min(), all_pnl.max(), bins + 1)

    for pnl, color, name in [

        (pnl_inventory, INVENTORY_COLOR, "Inventory"),
        (pnl_symmetric, SYMMETRIC_COLOR, "Symmetric"),
    
    ] :

        label = f"{name} (mean {np.mean(pnl):.2f}, σ {np.std(pnl):.2f})"

        ax.hist(pnl, bins=edges, alpha=0.5, color=color, label=label)
        ax.axvline(np.mean(pnl), color=color, ls="--", lw=1.2)

    ax.set_xlabel("Final PnL")
    ax.set_ylabel("Number of simulations")
    ax.set_title("PnL distribution")

    ax.legend()

    ax.grid(alpha=0.3)

    return _finish(fig, save_path)


def plot_inventory_distribution (

        q_inventory : np.ndarray,
        q_symmetric : np.ndarray,

        save_path : Optional[Path] = None,

    ) -> Figure :
    """
    Overlay the final inventory histograms of both strategies.

    Bins are centered on integer values since inventory is a whole number of shares.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    all_q = np.concatenate([q_inventory, q_symmetric])
    edges = np.arange(all_q.min(), all_q.max() + 2) - 0.5

    ax.hist(q_inventory, bins=edges, alpha=0.5, color=INVENTORY_COLOR,
            label=f"Inventory (σ {np.std(q_inventory):.2f})")
    ax.hist(q_symmetric, bins=edges, alpha=0.5, color=SYMMETRIC_COLOR,
            label=f"Symmetric (σ {np.std(q_symmetric):.2f})")

    ax.set_xlabel("Final inventory $q_T$")
    ax.set_ylabel("Number of simulations")
    ax.set_title("Final inventory distribution")

    ax.legend()
    ax.grid(alpha=0.3)

    return _finish(fig, save_path)


def plot_gamma_sensitivity (

        gammas : Sequence[float],
        results : Dict[str, Tuple[Sequence[float], Sequence[float]]],

        save_path : Optional[Path] = None,

    ) -> Figure :
    """
    Plot the mean and standard deviation of the PnL as a function of gamma.

    `results` maps a strategy name to (means, stds), one value per gamma.
    """
    fig, (ax_mean, ax_std) = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = [INVENTORY_COLOR, SYMMETRIC_COLOR, "tab:green", "tab:red"]

    for (name, (means, stds)), color in zip(results.items(), colors) :

        ax_mean.plot(gammas, means, marker="o", color=color, label=name)
        ax_std.plot(gammas, stds, marker="o", color=color, label=name)

    ax_mean.set_title("Mean PnL")
    ax_std.set_title("PnL standard deviation")

    for ax in (ax_mean, ax_std) :

        ax.set_xscale("log")
        ax.set_xlabel(r"Risk aversion $\gamma$")
        
        ax.legend()
        
        ax.grid(alpha=0.3)

    return _finish(fig, save_path)
