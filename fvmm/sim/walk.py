"""A random-walk price center with no information content (simulation only).

It is a stress test for the quoting machinery: a center that wanders inside a wide band around the reference,
with drift, volatility clustering and fat tails, but no view on value. The live maker never uses it.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

from ..quoting import BPS, CONVERGE, CenterBase, Params

WALK, CALM = "walk", "calm"


@dataclass
class WalkParams(Params):
    noise_bps: float = 8.0         # jitter used while converging and holding after a major update
    sigma_bps: float = 30.0        # base per-minute stdev (bps), scaled by sqrt(time) and the volatility multiplier
    trend_sd_pct_h: float = 2.0    # drift is a zero-mean OU process with this stdev (% per hour)
    trend_half_min: float = 20.0   # half-life of the drift (minutes)
    vol_sd: float = 0.25           # volatility multiplier e^v, v an OU process with this stdev
    vol_half_min: float = 45.0
    tail_df: int = 4               # Student-t shocks with this many degrees of freedom (>= 3); 0 = normal
    wall_start: float = 0.6        # beyond this fraction of the band the center is pushed back
    wall_half_min: float = 30.0
    ref_half_h: float = 48.0       # a weak permanent pull toward the reference (half-life, hours)
    hold_s: float = 3600.0         # after converging to a new reference, hold around it this long


class WalkCenter(CenterBase):
    """Per step, the log price moves by
        (drift mu + wall push + weak pull to the reference) * dt + sigma * e^v * t-shock * sqrt(dt)
    - drift mu: zero-mean OU, so trends form, last a while, fade or reverse;
    - volatility multiplier e^v: v is OU too, so the market is busy for a while, then quiet;
    - fat tails: Student-t shocks, an occasional large candle;
    - walls: beyond wall_start * band the center is pushed back, the band itself is a hard edge.
    converge() (a major update) moves to the new reference at the speed cap, then holds there hold_s seconds."""

    def __init__(self, ref: float, start: float, p: WalkParams, rng: random.Random, cap_per_s: float,
                 window_s: float = 600.0):
        super().__init__(ref, start, p, rng, cap_per_s, window_s)
        self.wp = p
        self.mode = WALK
        self.speed, self.until, self.home = 0.0, 0.0, self.lp
        self.mu = 0.0
        self.v = 0.0
        self.sigma = p.sigma_bps * BPS / math.sqrt(60)
        self.mu_sd = math.log1p(p.trend_sd_pct_h / 100) / 3600
        self.mu_k = math.log(2) / max(1.0, p.trend_half_min * 60)
        self.v_k = math.log(2) / max(1.0, p.vol_half_min * 60)
        self.wall_k = math.log(2) / max(1.0, p.wall_half_min * 60)
        self.ref_k = math.log(2) / max(1.0, p.ref_half_h * 3600) if p.ref_half_h > 0 else 0.0
        self.df = int(p.tail_df) if p.tail_df and p.tail_df >= 3 else 0
        self.t_scale = math.sqrt((self.df - 2) / self.df) if self.df else 1.0

    @property
    def goal_price(self) -> float:
        if self.mode == CONVERGE:
            return math.exp(self.goal)
        return math.exp(self.lp + self.mu * 3600)

    def shock(self) -> float:
        """Unit-variance fat-tailed shock (Student-t), or normal when tail_df is 0."""
        z = self.rng.gauss(0, 1)
        if not self.df:
            return z
        chi = sum(self.rng.gauss(0, 1) ** 2 for _ in range(self.df))
        return z / math.sqrt(chi / self.df) * self.t_scale

    def evolve(self, dt: float) -> None:
        """Exact discretization of the two OU processes, valid for any dt."""
        a = math.exp(-self.mu_k * dt)
        self.mu = a * self.mu + self.mu_sd * math.sqrt(1 - a * a) * self.rng.gauss(0, 1)
        b = math.exp(-self.v_k * dt)
        self.v = b * self.v + self.wp.vol_sd * math.sqrt(1 - b * b) * self.rng.gauss(0, 1)

    def pull(self) -> float:
        x = self.lp - math.log(self.ref)
        b = self.p.band_pct / 100
        lo, hi = self.wp.wall_start * math.log(1 - b), self.wp.wall_start * math.log(1 + b)
        wall = -self.wall_k * (x - hi) if x > hi else -self.wall_k * (x - lo) if x < lo else 0.0
        return wall - self.ref_k * x

    def set_ref(self, ref: float) -> None:
        """A minor update moves the band but not the price."""
        self.ref = ref
        if self.mode == CONVERGE:
            self.goal = math.log(ref)
        elif self.mode == CALM:
            self.home = self.goal = math.log(ref)

    def set_cap(self, cap_per_s: float, window_s: Optional[float] = None) -> None:
        super().set_cap(cap_per_s, window_s)
        if self.mode == CONVERGE:
            self.speed = cap_per_s

    def converge(self) -> None:
        self.mode, self.goal, self.speed, self.until = CONVERGE, math.log(self.ref), self.cap, float("inf")

    def step(self, dt: float, mark: Optional[float] = None) -> float:
        dt = max(0.0, min(dt, 60.0))
        if dt <= 0:
            return self.price
        self.t += dt
        self.evolve(dt)
        if self.mode == CONVERGE and abs(self.goal - self.lp) < 0.003:
            self.mode, self.home, self.until = CALM, self.goal, self.t + self.wp.hold_s
        elif self.mode == CALM and self.t >= self.until:
            self.mode, self.mu = WALK, 0.0
        if self.mode == WALK:
            move = self.pull() * dt + (self.mu * dt + self.sigma * math.exp(self.v) * self.shock() * math.sqrt(dt))
        elif self.mode == CONVERGE:
            gap = self.goal - self.lp
            move = math.copysign(min(abs(gap), self.speed * dt), gap) + self._small_noise(dt)
        else:
            move = (self.home - self.lp) * (1 - math.exp(-math.log(2) / 900 * dt)) + self._small_noise(dt)
        self._advance(move, dt, mark)
        return self.price

    def describe(self) -> str:
        if self.mode == WALK:
            text = f"walk (drift {math.expm1(self.mu * 3600):+.1%}/h, volatility x{math.exp(self.v):.1f})"
        elif self.mode == CONVERGE:
            text = f"converging to {self.goal_price:,.2f}"
        else:
            text = f"holding ({max(0.0, self.until - self.t) / 60:.0f} min left)"
        return text + (", waiting for the mark" if self.waiting else "")
