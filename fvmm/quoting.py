"""The quoting model: where to center quotes, how to lean on inventory, and which single order action to take next.

Everything here is pure computation (standard library only) and is shared by the simulators and the live maker.

Vocabulary
- reference price: the latest published valuation of the player (the contract's anchor); it moves in jumps;
- fair-value prediction m: the model's forecast of ln(next valuation / current valuation) (see fvmm.features);
- belief: where a style thinks the price should be, ln(reference) + trust * m + opinion + momentum term + glide;
- price center: follows the belief at the style's own speed, under a speed cap tied to the venue's circuit breaker;
- quote center: the price center shifted against the maker's inventory (long -> lower, short -> higher);
- ladder: a few resting limit orders per side around the quote center; its shape is re-drawn at random intervals;
- D: the depth unit, a notional (quote currency) that each side of the ladder is sized against.
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field, replace
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Deque, Dict, List, Optional, Sequence, Tuple

BUY, SELL = "BUY", "SELL"
BPS = 1e-4
Level = Tuple[Decimal, Decimal]  # (price, quantity)

TRACK, CONVERGE = "track", "converge"


@dataclass
class Params:
    """Ladder, center and inventory parameters. Styles override some of them (style_params)."""
    # ladder: the number of levels and the total depth of each side are drawn at random, per side, every
    # shape_min_s..shape_max_s seconds (make_shape)
    levels_min: int = 5
    levels_max: int = 10
    half_spread_bps: float = 10   # distance of the first level from the quote center
    level_gap_bps: float = 10     # distance between levels
    cover_min: float = 1.2        # own resting notional per side = cover * D, cover drawn in [cover_min, cover_max]
    cover_max: float = 3.0
    first_mult: float = 1.2       # the first level alone is at least first_mult * D; 0 = no special first level
    tail_floor: float = 0.04      # every later level is at least tail_floor * D
    shape_min_s: float = 180
    shape_max_s: float = 900
    # price center
    band_pct: float = 50.0        # hard band around the reference price
    noise_bps: float = 0.0        # extra per-minute jitter of the center (bps, scales with sqrt(time)); 0 for live use
    lead_pct: float = 3.0         # the center never runs more than this far ahead of the mark price
    # taking resting orders that block the center (simulation; the live maker is post-only)
    take_edge_pct: float = 0.5    # 0 = never take
    take_wait_s: float = 20.0
    take_max_mult: float = 2.0
    # inventory
    skew_bps: float = 30          # quote-center shift at the soft limit
    inv_soft_mult: float = 1.0    # soft limit = inv_soft_mult * D
    inv_hard_mult: float = 2.5    # hard limit = inv_hard_mult * D
    wide_bps: float = 150         # extra distance for the side that would add inventory near the hard limit
    # order replacement
    tol_bps: float = 4            # replace an order that drifted this far from its level's target price
    max_age_s: float = 30         # or that has rested this long
    cycle_min_s: float = 2.0      # time between two decisions, drawn in [cycle_min_s, cycle_max_s]
    cycle_max_s: float = 3.0
    fast_s: float = 0.5           # time between decisions while a side is thinner than D
    leverage: int = 10

    def max_slot_mult(self) -> float:
        """Largest single level as a multiple of D (upper bound of make_shape)."""
        if self.first_mult <= 0:
            return self.cover_max
        return max(self.first_mult, 0.6 * self.cover_max, self.tail_floor + 0.5 * max(0.0, self.cover_max - self.first_mult))

    @property
    def jitter_bps(self) -> float:
        """A new order is pushed outward by a random amount up to this (bids only lower, asks only higher)."""
        return self.level_gap_bps * 0.3


@dataclass
class Shape:
    """The shape of one side of the ladder: mults[i] is the target notional of level i as a multiple of D."""
    mults: List[float]

    @property
    def levels(self) -> int:
        return len(self.mults)

    @property
    def cover(self) -> float:
        return sum(self.mults)

    def notional(self, slot: int, depth: float) -> float:
        return self.mults[slot] * depth if 0 <= slot < len(self.mults) else 0.0

    def text(self) -> str:
        return f"{self.levels} levels {self.cover:.1f}xD"


EMPTY = Shape([])


def make_shape(p: Params, rng: random.Random) -> Shape:
    """Draw one side's shape: levels in [levels_min, levels_max], total depth in [cover_min, cover_max] * D.
    The first level takes 35-60% of the total (at least first_mult * D); the rest is split at random over the
    remaining levels (each at least tail_floor * D)."""
    n = rng.randint(p.levels_min, p.levels_max)
    total = rng.uniform(p.cover_min, p.cover_max)
    w = [rng.uniform(0.5, 1.5) for _ in range(n)]
    if p.first_mult <= 0:
        s = sum(w)
        return Shape([total * x / s for x in w])
    floor = p.tail_floor * (n - 1)
    first = min(max(total * rng.uniform(0.35, 0.6), p.first_mult), max(p.first_mult, total - floor))
    spare = max(0.0, total - first - floor)
    s = sum(w[1:]) or 1.0
    return Shape([first] + [p.tail_floor + spare * x / s for x in w[1:]])


def scaled(shape: Shape, k: float) -> Shape:
    return shape if abs(k - 1.0) < 1e-9 else Shape([m * k for m in shape.mults])


# ---------------------------------------------------------------------------------------------------- styles

@dataclass
class Style:
    """A quoting style. belief = ln(reference) + trust * m + opinion + momentum * (30-minute log change of the mark,
    capped at +-3%). The center moves toward the belief with half-life react_min; the quote center is then shifted
    by this style's own inventory. In the multi-style simulator each desk runs one style; because beliefs differ,
    quotes cross from time to time and desks trade with each other."""
    key: str
    name: str
    trust: float = 0.75           # how much of the model prediction to use: 0 = reference only, 1 = all of it
    opinion_bps: float = 30.0     # private opinion: stdev of a zero-mean Ornstein-Uhlenbeck process (bps)
    opinion_half_min: float = 120.0
    react_min: float = 30.0       # half-life of the center's move toward the belief (minutes)
    momentum: float = 0.0         # > 0 follows the last 30 minutes of the mark, < 0 leans against it
    half_spread_bps: float = 15.0
    level_gap_bps: float = 10.0
    levels_min: int = 2
    levels_max: int = 4
    share: float = 1.0            # share of the symbol's depth (normalized over the styles present)
    inv_soft_mult: float = 1.0
    inv_hard_mult: float = 2.5
    skew_bps: float = 40.0        # quote-center shift per soft limit of inventory, applied up to the hard limit
    take_edge_pct: float = 1.0    # simulation: take another resting order only if it is this much through the center
    take_max_mult: float = 1.0    # simulation: take at most this many D at once

    def text(self) -> str:
        return (f"{self.name}: trust {self.trust:.0%}, opinion {self.opinion_bps:.0f} bps, reaction half-life "
                f"{self.react_min:g} min"
                + (f", {'trend' if self.momentum > 0 else 'contrarian'} {abs(self.momentum):.1f}" if self.momentum else "")
                + f", half spread {self.half_spread_bps:g} bps, hard limit {self.inv_hard_mult:g}xD")


STYLES: Dict[str, Style] = {s.key: s for s in (
    Style("anchor", "Anchor", trust=0.3, opinion_bps=20, opinion_half_min=360, react_min=240, half_spread_bps=35,
          level_gap_bps=15, levels_min=3, levels_max=5, share=1.2, inv_soft_mult=1.5, inv_hard_mult=3.0, skew_bps=80,
          take_edge_pct=0.4, take_max_mult=0.3),
    Style("model", "Model", trust=0.75, opinion_bps=30, opinion_half_min=180, react_min=60, half_spread_bps=20,
          level_gap_bps=12, levels_min=3, levels_max=5, share=1.0, inv_soft_mult=1.0, inv_hard_mult=2.5, skew_bps=60,
          take_edge_pct=0.25, take_max_mult=0.4),
    Style("fast", "Fast", trust=0.9, opinion_bps=40, opinion_half_min=60, react_min=10, half_spread_bps=10,
          level_gap_bps=8, levels_min=2, levels_max=4, share=0.8, inv_soft_mult=0.6, inv_hard_mult=1.5, skew_bps=50,
          take_edge_pct=0.2, take_max_mult=0.25),
    Style("trend", "Trend", trust=0.5, opinion_bps=30, opinion_half_min=60, react_min=15, momentum=0.8,
          half_spread_bps=15, level_gap_bps=10, levels_min=2, levels_max=4, share=0.6, inv_soft_mult=0.5,
          inv_hard_mult=1.2, skew_bps=60, take_edge_pct=0.2, take_max_mult=0.25),
    Style("contra", "Contrarian", trust=0.6, opinion_bps=20, opinion_half_min=240, react_min=120, momentum=-0.5,
          half_spread_bps=30, level_gap_bps=15, levels_min=3, levels_max=5, share=1.0, inv_soft_mult=1.5,
          inv_hard_mult=3.0, skew_bps=80, take_edge_pct=0.35, take_max_mult=0.5),
    Style("mood", "Mood", trust=0.75, opinion_bps=150, opinion_half_min=90, react_min=20, momentum=0.3,
          half_spread_bps=15, level_gap_bps=10, levels_min=2, levels_max=4, share=0.6, inv_soft_mult=0.5,
          inv_hard_mult=1.2, skew_bps=60, take_edge_pct=0.2, take_max_mult=0.25),
)}
STYLE_ORDER = ("anchor", "model", "fast", "trend", "contra", "mood")
STYLE_COVER_MIN = 1.6  # with several styles, each rests at least 1.6x its share of D, so the book still holds D
#                        on both sides when the largest style pulls one side at its hard limit
MOM_WINDOW_S = 1800.0
MOM_CAP = 0.03


def style_params(p: Params, s: Style, several: bool = True) -> Params:
    """Ladder parameters for one style. The depth passed to decide() is already this style's share of D."""
    return replace(p, half_spread_bps=s.half_spread_bps, level_gap_bps=s.level_gap_bps, levels_min=s.levels_min,
                   levels_max=s.levels_max, cover_min=max(p.cover_min, STYLE_COVER_MIN) if several else p.cover_min,
                   skew_bps=s.skew_bps, inv_soft_mult=s.inv_soft_mult, inv_hard_mult=s.inv_hard_mult,
                   take_edge_pct=s.take_edge_pct, take_max_mult=s.take_max_mult)


def style_shares(keys: Sequence[str], styles: Dict[str, Style]) -> Dict[str, float]:
    """Fraction of D for each style present on a symbol (sums to 1)."""
    tot = sum(styles[k].share for k in keys) or 1.0
    return {k: styles[k].share / tot for k in keys}


# ---------------------------------------------------------------------------------------------------- inventory

def side_limits(inv_notional: float, hard_cap: float, wide_at: float = 0.7) -> Tuple[Optional[str], Optional[str]]:
    """Inventory hard limit: returns (side to pull entirely, side to quote wider). Long at the hard limit stops
    bidding; long beyond wide_at * hard limit bids wider. Short is the mirror image."""
    if hard_cap <= 0:
        return None, None
    if inv_notional >= hard_cap:
        return BUY, None
    if inv_notional <= -hard_cap:
        return SELL, None
    if inv_notional >= wide_at * hard_cap:
        return None, BUY
    if inv_notional <= -wide_at * hard_cap:
        return None, SELL
    return None, None


SIDE_MIN_SHARE = 0.5
BOOST_MAX = 2.0


def side_plan(rows: Sequence[Tuple[float, float, float]], min_share: float = SIDE_MIN_SHARE,
              wide_at: float = 0.7) -> Tuple[List[Tuple[Optional[str], Optional[str]]], Dict[str, float]]:
    """Several styles on one symbol. rows are (share, inventory notional, hard limit) per style.
    Returns, per style, (side pulled, side widened), and per side how much deeper the remaining styles rest:
    - a style at its hard limit pulls that side, near it quotes it wider (side_limits);
    - if the styles pulling one side hold more than 1 - min_share of the depth, the least-overloaded of them is
      switched to "wider" instead, until at least min_share keeps quoting;
    - the styles still quoting a side rest 1 / (share quoting) times deeper (at most BOOST_MAX), so the book keeps
      about the same depth on both sides."""
    out = [list(side_limits(inv, hard, wide_at)) for _, inv, hard in rows]
    tot = sum(sh for sh, _, _ in rows) or 1.0
    boost: Dict[str, float] = {}
    for side in (BUY, SELL):
        sign = 1 if side == BUY else -1

        def live() -> float:
            return sum(sh for (sh, _, _), o in zip(rows, out) if o[0] != side) / tot

        while live() < min_share:
            cand = [j for j, o in enumerate(out) if o[0] == side]
            if not cand:
                break
            j = min(cand, key=lambda k: sign * rows[k][1] / max(rows[k][2], 1e-9))
            out[j] = [None, side]
        boost[side] = min(BOOST_MAX, 1.0 / max(live(), 1e-9))
    return [(o[0], o[1]) for o in out], boost


def quote_center(center: float, inv_notional: float, soft_cap: float, hard_cap: float, skew_bps: float) -> float:
    """Quote center = price center shifted against inventory: skew_bps per soft limit, proportional up to the hard
    limit (long -> lower, short -> higher)."""
    if soft_cap <= 0:
        return center
    most = hard_cap / soft_cap if hard_cap > 0 else 1.0
    ratio = max(-most, min(most, inv_notional / soft_cap))
    return center * math.exp(-skew_bps * BPS * ratio)


# ---------------------------------------------------------------------------------------------------- price center

class CenterBase:
    """Common part of a price center: log price lp, the band around the reference, and the hard limits of a step.
    cap_per_s is the largest log move allowed within one circuit-breaker look-back window, divided by window_s."""

    def __init__(self, ref: float, start: float, p: Params, rng: random.Random, cap_per_s: float,
                 window_s: float = 600.0):
        self.ref, self.p, self.rng, self.cap = ref, p, rng, cap_per_s
        self.window_s = max(1.0, window_s)
        self.lp = math.log(start)
        self.t = 0.0
        self.waiting = False  # the last step was held back by lead_pct
        self.mode = TRACK
        self.goal = self.lp
        self.hist: Deque[Tuple[float, float]] = deque([(0.0, self.lp)])  # (t, lp) over the last look-back window

    @property
    def price(self) -> float:
        return math.exp(self.lp)

    @property
    def goal_price(self) -> float:
        return math.exp(self.goal)

    def bounds(self) -> Tuple[float, float]:
        b = self.p.band_pct / 100
        return math.log(self.ref * (1 - b)), math.log(self.ref * (1 + b))

    def inside(self) -> bool:
        lo, hi = self.bounds()
        return lo <= self.lp <= hi

    def set_ref(self, ref: float) -> None:
        self.ref = ref

    def set_cap(self, cap_per_s: float, window_s: Optional[float] = None) -> None:
        self.cap = cap_per_s
        if window_s is not None:
            self.window_s = max(1.0, window_s)

    def _advance(self, move: float, dt: float, mark: Optional[float]) -> None:
        """Take one step (log move), subject to three hard limits:
        - speed: within any look-back window the center moves at most cap_per_s * window_s (_settle), so the mark
          cannot trip the circuit breaker and new orders stay well inside the venue's price limits;
        - band: inside the band it stays inside; outside (the reference just jumped) it may only move inward;
        - lead: at most lead_pct away from the mark. If the mark cannot follow (someone's large resting order is in
          the way) the center waits instead of running away."""
        nxt = self.lp + move
        lo, hi = self.bounds()
        if lo <= self.lp <= hi:
            nxt = min(max(nxt, lo), hi)
        elif self.lp > hi:
            nxt = min(nxt, self.lp)
        else:
            nxt = max(nxt, self.lp)
        self.waiting = False
        if mark is not None and mark > 0:
            lead = math.log1p(self.p.lead_pct / 100)
            m = math.log(mark)
            if nxt > m + lead and nxt > self.lp:
                nxt, self.waiting = max(self.lp, m + lead), True
            elif nxt < m - lead and nxt < self.lp:
                nxt, self.waiting = min(self.lp, m - lead), True
        self.lp = self._settle(nxt)

    def _settle(self, nxt: float) -> float:
        """Keep max - min of the center within any look-back window <= cap_per_s * window_s by clamping the step to
        [window max - limit, window min + limit]. The current price is in the window, so the result lies between the
        current price and nxt and cannot break the band or lead limits. The step size itself is not clipped: noise
        mostly cancels out, and clipping each step would cut noise but not drift."""
        h, span = self.hist, self.cap * self.window_s
        while len(h) >= 2 and h[1][0] <= self.t - self.window_s:
            h.popleft()
        hi = max(x for _, x in h)
        lo = min(x for _, x in h)
        nxt = min(max(nxt, hi - span), lo + span)
        h.append((self.t, nxt))
        return nxt

    def _small_noise(self, dt: float) -> float:
        if self.p.noise_bps <= 0:
            return 0.0
        return self.rng.gauss(0, self.p.noise_bps * BPS * math.sqrt(dt / 60))


class FairCenter(CenterBase):
    """Price center of one style, moving toward that style's belief:
        belief = ln(reference) + trust * m + opinion o + momentum * (30-minute log change of the mark) + glide + common
    - m (log) comes from the fair-value model (set_view); without it m = 0 and the belief is the reference;
    - opinion o: a zero-mean Ornstein-Uhlenbeck process with the style's size and speed (0 for the live maker);
    - glide: when the maker starts far from its belief, the gap is added to the belief and decays with a half-life
      (start_glide), so the price eases toward the belief instead of jumping;
    - common / fast: a market-wide swing shared by all styles (simulation only; 0 for the live maker); the fast part
      moves every center directly, the rest is followed at each style's reaction speed;
    - each step moves (1 - exp(-ln2 * dt / react)) of the way to the belief, plus optional noise_bps jitter.
    Hard limits are those of CenterBase. converge() (a major revaluation) shortens the reaction half-life to at most
    10 minutes until the center is within 0.3% of the new belief."""

    def __init__(self, ref: float, start: float, p: Params, rng: random.Random, cap_per_s: float,
                 window_s: float = 600.0, style: Optional[Style] = None):
        super().__init__(ref, start, p, rng, cap_per_s, window_s)
        self.style = style or STYLES["model"]
        self.marks: Deque[Tuple[float, float]] = deque()
        self.view = 0.0
        self.o = rng.gauss(0, self.style.opinion_bps * BPS) if self.style.opinion_bps > 0 else 0.0
        self.mom = 0.0
        self.o_k = math.log(2) / max(1.0, self.style.opinion_half_min * 60)
        self.glide = 0.0
        self.glide_k = 0.0
        self.common = 0.0
        self.fast = 0.0
        self.fast_seen = 0.0

    def start_glide(self, half_h: float) -> None:
        """Ease from the current price to the belief: record the gap in the belief and let it decay with half-life
        half_h hours. Useful when switching from another quoting method far from the reference."""
        if half_h <= 0:
            return
        self.glide = 0.0
        self.glide = self.lp - self.belief
        self.glide_k = math.log(2) / (half_h * 3600)

    def set_view(self, m: Optional[float]) -> None:
        self.view = 0.0 if m is None else max(-0.5, min(0.5, float(m)))

    @property
    def belief(self) -> float:
        s = self.style
        return math.log(self.ref) + s.trust * self.view + self.o + s.momentum * self.mom + self.glide + self.common

    @property
    def goal_price(self) -> float:
        return math.exp(self.belief)

    def converge(self) -> None:
        self.mode = CONVERGE
        self.glide = 0.0  # after a major revaluation follow the new reference quickly

    def note_mark(self, mark: Optional[float]) -> None:
        if mark is None or mark <= 0:
            return
        lm = math.log(mark)
        self.marks.append((self.t, lm))
        while len(self.marks) >= 2 and self.marks[1][0] <= self.t - MOM_WINDOW_S:
            self.marks.popleft()
        span = self.t - self.marks[0][0]
        r = lm - self.marks[0][1] if span >= 0.5 * MOM_WINDOW_S else 0.0
        self.mom = max(-MOM_CAP, min(MOM_CAP, r))

    def step(self, dt: float, mark: Optional[float] = None) -> float:
        dt = max(0.0, min(dt, 60.0))
        if dt <= 0:
            return self.price
        s = self.style
        self.t += dt
        if s.opinion_bps > 0:
            a = math.exp(-self.o_k * dt)
            self.o = a * self.o + s.opinion_bps * BPS * math.sqrt(1 - a * a) * self.rng.gauss(0, 1)
        if self.glide:
            self.glide *= math.exp(-self.glide_k * dt)
            if abs(self.glide) < 1e-4:
                self.glide = 0.0
        self.note_mark(mark)
        b = self.belief
        react = s.react_min
        if self.mode == CONVERGE:
            if abs(b - self.lp) < 0.003:
                self.mode = TRACK
            else:
                react = min(react, 10.0)
        jolt, self.fast_seen = self.fast - self.fast_seen, self.fast
        move = (b - self.lp - jolt) * (1 - math.exp(-math.log(2) * dt / max(1.0, react * 60))) + jolt + self._small_noise(dt)
        self._advance(move, dt, mark)
        return self.price

    def describe(self) -> str:
        s = self.style
        text = (f"{s.name}: belief {self.goal_price:,.2f} (reference {math.expm1(self.belief - math.log(self.ref)):+.1%}: "
                f"model {math.expm1(self.view):+.1%} x {s.trust:.0%}"
                + (f", opinion {self.o / BPS:+.0f} bps" if s.opinion_bps > 0 else "")
                + (f", momentum {s.momentum * self.mom / BPS:+.0f} bps" if s.momentum else "")
                + (f", common swing {self.common / BPS:+.0f} bps" if self.common else "")
                + (f", glide still {math.expm1(self.glide):+.1%}" if abs(self.glide) > 0.005 else "") + ")"
                + (", converging after a major update" if self.mode == CONVERGE else ""))
        return text + (", waiting for the mark" if self.waiting else "")


# ---------------------------------------------------------------------------------------------------- orders

def snap(value: float, tick: Decimal, up: bool) -> Decimal:
    n = (Decimal(repr(value)) / tick).to_integral_value(rounding=ROUND_CEILING if up else ROUND_FLOOR)
    return n * tick


def slot_price(qc: float, side: str, slot: int, tick: Decimal, p: Params, wide: bool = False,
               extra_bps: float = 0.0) -> Decimal:
    off = (p.half_spread_bps + slot * p.level_gap_bps + (p.wide_bps if wide else 0.0) + extra_bps) * BPS
    if side == BUY:
        return snap(qc * (1 - off), tick, up=False)
    return snap(qc * (1 + off), tick, up=True)


@dataclass
class Own:
    """One of our resting orders. qty is the remaining quantity, placed is when it was placed (monotonic seconds)."""
    oid: str
    acct: int
    side: str
    price: Decimal
    qty: Decimal
    slot: int
    placed: float

    @property
    def notional(self) -> Decimal:
        return self.price * self.qty


@dataclass
class Place:
    side: str
    slot: int
    price: Decimal
    qty: Decimal


@dataclass
class Step:
    """What to do in one decision: cancel cancel_first, then place; cancel cancel_after only once the new order is
    in (place before cancel, so depth does not dip)."""
    cancel_first: List[Own] = field(default_factory=list)
    place: Optional[Place] = None
    cancel_after: List[Own] = field(default_factory=list)
    reason: str = ""
    urgent: bool = False
    refill: bool = False  # filling a missing level, not a routine replacement

    @property
    def idle(self) -> bool:
        return not self.cancel_first and self.place is None


def own_depth(own: Sequence[Own], side: str) -> float:
    return float(sum((o.notional for o in own if o.side == side), Decimal(0)))


def impact_price(levels: Sequence[Level], depth: float) -> Optional[float]:
    """Average price of taking `depth` notional from the best level inward; None if the side is too thin.
    Venues that compute the mark from an impact band use this kind of number."""
    filled = 0.0
    qty = 0.0
    for price, q in levels:
        p, n = float(price), float(price) * float(q)
        if filled + n >= depth:
            qty += (depth - filled) / p
            return depth / qty
        filled += n
        qty += float(q)
    return None


def passive_price(side: str, price: Decimal, own: Sequence[Own], bids: Sequence[Level], asks: Sequence[Level],
                  tick: Decimal) -> Tuple[Optional[Decimal], List[Own]]:
    """Post-only pricing: the price at which this order can rest, and our own opposite orders to cancel first.

    If it would touch one of our own opposite orders, cancel those and do not place in this decision (no
    self-trades). If it would touch anyone else's order, step back to one tick outside that level (no taking)."""
    if side == BUY:
        mine = [o for o in own if o.side == SELL and o.price <= price]
        if mine:
            return None, mine
        if asks and price >= asks[0][0]:
            price = asks[0][0] - tick
    else:
        mine = [o for o in own if o.side == BUY and o.price >= price]
        if mine:
            return None, mine
        if bids and price <= bids[0][0]:
            price = bids[0][0] + tick
    return (price if price > 0 else None), []


def blocking(qc: float, own: Sequence[Own], bids: Sequence[Level], asks: Sequence[Level],
             edge_pct: float) -> Optional[Tuple[str, Decimal, Decimal, Decimal]]:
    """Simulation only. Someone else's resting orders that are edge_pct or more through our quote center (asks below
    qc * (1 - edge), bids above qc * (1 + edge)).

    Returns (side we would take, best of those prices, worst of those prices, their total quantity), or None.
    Returns None if one of our own orders sits at those prices: decide() cancels such stale orders first."""
    if edge_pct <= 0:
        return None
    edge = edge_pct / 100
    for side, side_levels, limit in ((BUY, asks, qc * (1 - edge)), (SELL, bids, qc * (1 + edge))):
        hit = [(price, qty) for price, qty in side_levels
               if (float(price) <= limit if side == BUY else float(price) >= limit)]
        if not hit:
            continue
        prices = {price for price, _ in hit}
        if any(o.side != side and o.price in prices for o in own):
            return None
        return side, hit[0][0], hit[-1][0], sum((qty for _, qty in hit), Decimal(0))
    return None


def order_qty(notional: float, price: Decimal, step: Decimal, min_qty: Decimal, max_qty: Decimal) -> Decimal:
    n = (Decimal(repr(notional)) / price / step).to_integral_value(rounding=ROUND_FLOOR)
    return min(max(n * step, min_qty), max_qty)


def decide(now: float, qc: float, depth: float, own: Sequence[Own], bids: Sequence[Level], asks: Sequence[Level],
           tick: Decimal, step: Decimal, min_qty: Decimal, max_qty: Decimal, p: Params, rng: random.Random,
           shapes: Dict[str, Shape], wide_side: Optional[str] = None) -> Step:
    """The single next action. depth is D (notional), shapes the current shape of each side, wide_side the side
    to quote wider because inventory is near the hard limit.

    Priority: orders on the wrong side of the quote center -> surplus orders (including levels that no longer
    exist) -> missing levels (thinner side first) -> replace the order furthest from its target or the oldest."""
    qcd = Decimal(repr(qc))

    def with_refill(cancel: List[Own], reason: str) -> Step:
        """Cancel `cancel` and, in the same decision, refill the innermost missing level of the side that lost
        most. When the price moves fast a whole side can fall behind the center at once; cancelling four orders
        and refilling only in the next decision would leave that side empty for a moment. If our own opposite
        orders are still in the way, only cancel."""
        gone = {o.oid for o in cancel}
        rest = [o for o in own if o.oid not in gone]
        buys = sum(1 for o in cancel if o.side == BUY)
        side = BUY if 2 * buys >= len(cancel) else SELL
        for slot in range(shapes[side].levels):
            have = sum((o.notional for o in rest if o.side == side and o.slot == slot), Decimal(0))
            if float(have) >= 0.5 * shapes[side].notional(slot, depth):
                continue
            target = slot_price(qc, side, slot, tick, p, wide=(side == wide_side), extra_bps=rng.uniform(0, p.jitter_bps))
            price, blockers = passive_price(side, target, rest, bids, asks, tick)
            if blockers or price is None:
                break
            qty = order_qty(shapes[side].notional(slot, depth) * rng.uniform(0.85, 1.15), price, step, min_qty, max_qty)
            return Step(cancel_first=cancel, place=Place(side, slot, price, qty), reason=reason + ", refill in the same step",
                        urgent=True, refill=True)
        return Step(cancel_first=cancel, reason=reason, urgent=True)

    wrong = [o for o in own if (o.side == BUY and o.price >= qcd) or (o.side == SELL and o.price <= qcd)]
    if wrong:
        wrong.sort(key=lambda o: -abs(float(o.price) / qc - 1))
        return with_refill(wrong[:4], "order on the wrong side of the quote center")

    by_slot: Dict[Tuple[str, int], List[Own]] = {}
    for o in own:
        by_slot.setdefault((o.side, o.slot), []).append(o)

    extra: List[Own] = []
    for (side, slot), group in by_slot.items():
        if slot >= shapes[side].levels:
            extra.extend(group)
        elif len(group) > 1:
            group.sort(key=lambda o: o.placed)
            if float(sum(o.notional for o in group[1:])) >= 0.5 * shapes[side].notional(slot, depth):
                extra.append(group[0])
    if extra:
        return Step(cancel_first=sorted(extra, key=lambda o: o.placed)[:3], reason="surplus order on a level")

    # an order whose reachable target is further away than the whole ladder is wide (the side left behind after
    # the reference jumped): cancel it now and let the refill logic replace it
    far: List[Own] = []
    for o in own:
        if o.slot >= shapes[o.side].levels:
            continue
        span = (p.half_spread_bps + shapes[o.side].levels * p.level_gap_bps) * BPS
        reach, _ = passive_price(o.side, slot_price(qc, o.side, o.slot, tick, p, wide=(o.side == wide_side)), (),
                                 bids, asks, tick)
        if reach is not None and abs(float(o.price - reach)) / qc > span:
            far.append(o)
    if far:
        far.sort(key=lambda o: -abs(float(o.price) / qc - 1))
        return with_refill(far[:4], "stale order far from the ladder")

    depths = {side: own_depth(own, side) for side in (BUY, SELL)}
    # only sides that have levels count: a side pulled at the hard limit has an empty shape and is not "thin"
    urgent = min([depths[s] for s in (BUY, SELL) if shapes[s].levels > 0] or [depth]) < 1.1 * depth

    def make(side: str, slot: int, replaced: List[Own], reason: str) -> Optional[Step]:
        target = slot_price(qc, side, slot, tick, p, wide=(side == wide_side),
                            extra_bps=rng.uniform(0, p.jitter_bps))
        price, blockers = passive_price(side, target, own, bids, asks, tick)
        if blockers:
            return Step(cancel_first=blockers[:4], reason="cancel own opposite orders the new order would touch",
                        urgent=True)
        if price is None:
            return None
        qty = order_qty(shapes[side].notional(slot, depth) * rng.uniform(0.85, 1.15), price, step, min_qty, max_qty)
        return Step(place=Place(side, slot, price, qty), cancel_after=replaced, reason=reason, urgent=urgent,
                    refill=(reason == "refill level"))

    # the shape became shallower: if a side rests more than 15% deeper than its shape, resize the most oversized
    # order without waiting for it to age out
    for side in (BUY, SELL):
        if depths[side] <= 1.15 * shapes[side].cover * depth:
            continue
        big = [(float(o.notional) - shapes[side].notional(o.slot, depth), o) for o in own
               if o.side == side and o.slot < shapes[side].levels
               and float(o.notional) > 1.3 * shapes[side].notional(o.slot, depth)]
        if big:
            worst_big = max(big, key=lambda x: x[0])[1]
            made = make(side, worst_big.slot, [worst_big], "replace: larger than the shape")
            if made is not None:
                made.refill = True
                return made

    for side in sorted((BUY, SELL), key=lambda s: depths[s]):
        # normally refill a level once more than half of it is gone; when the side is below 1.1 x D, refill as
        # soon as a tenth is missing so the side does not stay below D
        short = 0.9 if depths[side] < 1.1 * depth else 0.5
        for slot in range(shapes[side].levels):
            group = by_slot.get((side, slot), [])
            if float(sum((o.notional for o in group), Decimal(0))) < short * shapes[side].notional(slot, depth):
                made = make(side, slot, list(group), "refill level")
                if made is not None:
                    return made

    worst: Optional[Tuple[Tuple[int, float], Own]] = None
    for o in own:
        target = slot_price(qc, o.side, o.slot, tick, p, wide=(o.side == wide_side))
        # compare with the reachable price when someone else's order is in the way, so we do not replace the same
        # order in every decision
        target, _ = passive_price(o.side, target, (), bids, asks, tick)
        if target is None:
            continue
        off = float(o.price - target) / qc / BPS  # > 0 for a bid / < 0 for an ask = closer to the center than target
        tight = off if o.side == BUY else -off
        age = now - o.placed
        if tight > p.tol_bps:
            key = (3, tight)
        elif -tight > p.tol_bps + p.jitter_bps:
            key = (2, -tight)
        elif age > p.max_age_s:
            key = (1, age)
        else:
            continue
        if worst is None or key > worst[0]:
            worst = (key, o)
    if worst is not None:
        o = worst[1]
        reason = {3: "too close to the center", 2: "too far from the center", 1: "aged out"}[worst[0][0]]
        made = make(o.side, o.slot, [o], "replace: " + reason)
        if made is not None:
            return made
    return Step(urgent=urgent)


def assign_slot(qc: float, side: str, price: Decimal, tick: Decimal, p: Params, levels: int) -> int:
    """Adopt an existing order: put it on the level whose target price is nearest. With 0 levels (side pulled)
    it goes to level 0 and decide() cancels it as surplus."""
    if levels <= 0:
        return 0
    return min(range(levels), key=lambda i: abs(slot_price(qc, side, i, tick, p) - price))
