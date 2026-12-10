from __future__ import annotations

import numpy as np

from typing import Tuple

from src.config import ModelParams


def reservation_price (

        S : float,
        q : int,
        t : float,

        params : ModelParams,

    ) -> float :
    """
    Price at which the market maker is indifferent to buying or selling one more share.

    r = S - q * gamma * sigma^2 * (T - t)
    """
    time_left = params.T - t
    
    r = S - q * params.gamma * params.sigma ** 2 * time_left

    return r 


def optimal_spread (

        t : float,

        params : ModelParams,

    ) -> float :
    """
    Total distance between the ask and the bid.

    spread = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)
    """
    time_left = params.T - t

    risk_term = params.gamma * params.sigma ** 2 * time_left
    liquidity_term = (2 / params.gamma) * np.log(1 + params.gamma / params.k)

    return risk_term + liquidity_term


def quotes (

        S : float,
        q : int,
        t : float,

        params : ModelParams,

        strategy : str = "inventory",

    ) -> Tuple[float, float] :
    """
    Bid and ask prices quoted by the market maker.

    - "inventory": quotes centered on the reservation price r
    - "symmetric": same spread, but centered on the mid price S (ignores inventory)
    """
    spread = optimal_spread(t, params)

    if strategy == "inventory" :
        center = reservation_price(S, q, t, params)

    elif strategy == "symmetric" :
        center = S

    else :
        raise ValueError(f"[-] Unknown strategy: {strategy}")

    bid = center - spread / 2
    ask = center + spread / 2

    return bid, ask


def fill_probability (

        delta : float,

        params : ModelParams,

    ) -> float :
    """
    Probability that a quote at distance `delta` from the mid is hit during one time step.

    Orders arrive as a Poisson process with intensity lambda = A * exp(-k * delta).

    - "exact": P(at least one order during dt) = 1 - exp(-lambda * dt)
    - "paper": first-order approximation lambda * dt, as in the original paper
    """
    intensity = params.A * np.exp(-params.k * delta)

    if params.fill_method == "exact" :
        return 1 - np.exp(-intensity * params.dt)

    elif params.fill_method == "paper" :
        # The approximation can go above 1 when the quote is very close to the mid
        return min(intensity * params.dt, 1.0)

    else :
        raise ValueError(f"Unknown fill method: {params.fill_method}")
