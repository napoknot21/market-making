from __future__ import annotations

import numpy as np

from typing import Dict, Tuple, Optional

from src.config import ModelParams
from src.model import quotes, reservation_price, fill_probability


def simulate_trajectory (

        params : ModelParams,
        strategy : str = "inventory",

        rng : Optional[np.random.Generator] = None,

    ) -> Dict[str, np.ndarray] :
    """
    Simulate one full trading session of the market maker.

    At each time step:
        1. compute the bid and ask quotes
        2. draw random fills on each side
        3. update inventory q and cash X
        4. move the mid price (Brownian motion)

    Returns the history of every step (t, S, r, bid, ask, q) and the final PnL.
    """
    if rng is None :
        rng = np.random.default_rng()

    n_steps = int(params.T / params.dt)

    # History, one value per step
    t_hist = np.zeros(n_steps)
    S_hist = np.zeros(n_steps)
    r_hist = np.zeros(n_steps)

    bid_hist = np.zeros(n_steps)
    ask_hist = np.zeros(n_steps)

    q_hist = np.zeros(n_steps)

    # Initial state
    S = params.S0
    q = 0       # inventory (number of shares)
    X = 0.0     # cash

    for i in range(n_steps) :

        t = i * params.dt

        # 1. Quotes
        bid, ask = quotes(S, q, t, params, strategy)

        # 2. Distance of each quote to the mid, then random fills
        delta_bid = S - bid
        delta_ask = ask - S

        bid_hit = rng.random() < fill_probability(delta_bid, params)
        ask_hit = rng.random() < fill_probability(delta_ask, params)

        # Save the state before it changes
        t_hist[i] = t
        S_hist[i] = S

        r_hist[i] = reservation_price(S, q, t, params)

        bid_hist[i] = bid
        ask_hist[i] = ask

        q_hist[i] = q

        # 3. Someone sells to us at our bid / buys from us at our ask
        if bid_hit :

            q += 1
            X -= bid

        if ask_hit :

            q -= 1
            X += ask

        # 4. The mid price moves
        S += params.sigma * np.sqrt(params.dt) * rng.standard_normal()

    # Final PnL: cash + value of the remaining inventory at the last price
    pnl = X + q * S

    result = {

        "t" : t_hist,
        "S" : S_hist,
        "r" : r_hist,
        "bid" : bid_hist,
        "ask" : ask_hist,
        "q" : q_hist,
        "final_q" : q,
        "pnl" : pnl,
        
    }

    return result


def run_monte_carlo (

        params : ModelParams,
        strategy : str = "inventory",

        n_simulations : int = 1000,

        rng : Optional[np.random.Generator] = None,

    ) -> Tuple[np.ndarray, np.ndarray] :
    """
    Run many independent trajectories and keep only their final results.

    Returns two arrays of length n_simulations: the final PnL and the final inventory.
    """
    if rng is None :
        rng = np.random.default_rng()

    pnls = np.zeros(n_simulations)
    final_qs = np.zeros(n_simulations, dtype=int)

    for i in range(n_simulations) :

        trajectory = simulate_trajectory(params, strategy, rng)

        pnls[i] = trajectory["pnl"]
        final_qs[i] = trajectory["final_q"]

    return pnls, final_qs
