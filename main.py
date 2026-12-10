from __future__ import annotations

import numpy as np
import polars as pl
import matplotlib.pyplot as plt

from typing import Dict, List, Tuple
from dataclasses import replace

from src.config import (
    ModelParams, N_SIMULATIONS, SEED, GAMMAS,
    RESULTS_DIR, TRAJECTORY_PLOT, PNL_PLOT, INVENTORY_PLOT, GAMMA_PLOT, SUMMARY_CSV,
)
from src.simulation import simulate_trajectory, run_monte_carlo
from src.plots import (
    plot_trajectory,
    plot_pnl_distribution,
    plot_inventory_distribution,
    plot_gamma_sensitivity,
)


def example_trajectory (

        params : ModelParams,
        rng : np.random.Generator,

    ) -> None :
    """
    Simulate and plot a single trajectory of the inventory strategy.
    """
    trajectory = simulate_trajectory(params, "inventory", rng)

    plot_trajectory(

        trajectory["t"],
        trajectory["S"],
        trajectory["r"],
        trajectory["bid"],
        trajectory["ask"],
        trajectory["q"],

        save_path=TRAJECTORY_PLOT,

    )

    print(f"[+] Example trajectory: PnL = {trajectory['pnl']:.2f}, final inventory = {trajectory['final_q']}")


def compare_strategies (

        params : ModelParams,
        rng : np.random.Generator,

    ) -> None :
    """
    Run the Monte Carlo for both strategies and plot the PnL and inventory distributions.
    """
    pnl_inventory, q_inventory = run_monte_carlo(params, "inventory", N_SIMULATIONS, rng)
    pnl_symmetric, q_symmetric = run_monte_carlo(params, "symmetric", N_SIMULATIONS, rng)

    plot_pnl_distribution(

        pnl_inventory,
        pnl_symmetric,

        save_path=PNL_PLOT,

    )

    plot_inventory_distribution(

        q_inventory,
        q_symmetric,

        save_path=INVENTORY_PLOT,

    )


def gamma_sensitivity (

        params : ModelParams,
        rng : np.random.Generator,

    ) -> pl.DataFrame :
    """
    Run the Monte Carlo for every gamma in GAMMAS and both strategies.

    Returns a summary table with one row per (gamma, strategy).
    """
    rows : List[Dict] = []
    results : Dict[str, Tuple[List[float], List[float]]] = {

        "Inventory" : ([], []),
        "Symmetric" : ([], []),

    }

    for gamma in GAMMAS :

        # Same parameters, only gamma changes
        params_gamma = replace(params, gamma=gamma)

        for strategy, name in [("inventory", "Inventory"), ("symmetric", "Symmetric")] :

            pnls, final_qs = run_monte_carlo(params_gamma, strategy, N_SIMULATIONS, rng)

            means, stds = results[name]
            means.append(np.mean(pnls))
            
            stds.append(np.std(pnls))

            rows.append({

                "gamma" : gamma,
                "strategy" : strategy,
                "mean_pnl" : np.mean(pnls),
                "std_pnl" : np.std(pnls),
                "mean_final_q" : np.mean(final_qs),
                "std_final_q" : np.std(final_qs),

            })

    plot_gamma_sensitivity(

        GAMMAS,
        results,

        save_path=GAMMA_PLOT,

    )

    summary = pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(2))

    return summary


def main () -> None :

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    params = ModelParams()
    rng = np.random.default_rng(SEED)

    print(f"[*] {N_SIMULATIONS} simulations per strategy, fill method = {params.fill_method}")

    example_trajectory(params, rng)
    compare_strategies(params, rng)

    summary = gamma_sensitivity(params, rng)

    print(summary)
    summary.write_csv(SUMMARY_CSV)

    print(f"[+] Plots and summary saved in {RESULTS_DIR}/")

    plt.show()


if __name__ == "__main__" :
    main()
