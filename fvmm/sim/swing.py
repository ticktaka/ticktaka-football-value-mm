"""A market-wide swing shared by all desks of one symbol (simulation only)."""
from __future__ import annotations

import math
import random


class MarketSwing:
    """Sum of two zero-mean Ornstein-Uhlenbeck processes in log price, a slow one and a fast one. It stands in for
    the order flow that moves a real market: in a book with few outside takers, nothing else would move the price.
    Every desk's belief includes the whole swing; the fast part also moves every center directly, while each desk
    follows the slow part at its own reaction speed, so desks disagree for a while and their quotes cross.
    Starts at 0, so switching it on does not make the price jump."""

    def __init__(self, rng: random.Random, slow_pct: float = 2.0, slow_half_min: float = 240.0,
                 fast_pct: float = 0.8, fast_half_min: float = 10.0):
        self.rng = rng
        self.parts = [[0.0, slow_pct / 100, math.log(2) / max(60.0, slow_half_min * 60)],
                      [0.0, fast_pct / 100, math.log(2) / max(60.0, fast_half_min * 60)]]

    @property
    def value(self) -> float:
        return sum(x for x, _, _ in self.parts)

    @property
    def fast(self) -> float:
        return self.parts[1][0]

    def step(self, dt: float) -> float:
        dt = max(0.0, min(dt, 60.0))
        for part in self.parts:
            x, sd, k = part
            a = math.exp(-k * dt)
            part[0] = a * x + sd * math.sqrt(1 - a * a) * self.rng.gauss(0, 1)
        return self.value
