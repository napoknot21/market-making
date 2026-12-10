# Market Making with Avellaneda & Stoikov

Simulation of the market making model from *High-frequency trading in a limit order book* (Avellaneda & Stoikov, 2008).

A market maker quotes a bid and an ask around the mid price. The model shifts both quotes according to the current inventory, so the market maker earns the spread without holding too much risk.

## The model

- Reservation price: $r = S - q \gamma \sigma^2 (T - t)$
- Optimal spread: $\delta^a + \delta^b = \gamma \sigma^2 (T - t) + \frac{2}{\gamma} \ln\left(1 + \frac{\gamma}{k}\right)$
- Order arrival intensity: $\lambda(\delta) = A e^{-k \delta}$

Two strategies are compared:

- **Inventory**: quotes centered on the reservation price $r$
- **Symmetric**: same spread, centered on the mid price $S$

## Project structure

```
src/
  config.py      # model parameters and simulation settings
  model.py       # formulas: reservation price, spread, quotes, fill probability
  simulation.py  # single trajectory and Monte Carlo
  plots.py       # charts
main.py          # runs everything
```

## Setup

```bash
pip install -r requirements.txt
python main.py
```
