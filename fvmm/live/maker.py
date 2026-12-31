"""A post-only, single-account market maker driven by the fair-value prediction.

  python -m fvmm.live.maker --config config.json            # dry run: reads public data, sends nothing
  FVMM_API_KEY=... FVMM_API_SECRET=... python -m fvmm.live.maker --config config.json --live

What it does, per symbol, every few seconds:
- price center: moves toward belief = reference x e^(trust x m) (m from the predictions file, see fvmm.feed),
  with the style's reaction speed, a speed cap derived from the venue's circuit breaker, and a cap on how far it may
  run ahead of the mark; it eases in from the current mark when it starts (glide);
- inventory: the quote center leans against the position; near the hard limit the side that would add inventory is
  quoted wider, at the hard limit it is pulled;
- ladder: a few limit orders per side, re-drawn shapes, one action per decision (fvmm.quoting.decide);
- post-only: an order that would touch our own opposite order is not sent (those are canceled first) and an order
  that would touch anyone else's order steps back behind the best level. It never sends IOC or market orders.
What it does not do: it never trades with itself or with other accounts it controls, never takes liquidity, and
adds no artificial price movement (no random walk, no opinion noise, no market-wide swing).

Use a dedicated account: every open order of the account on a configured symbol is treated as the maker's own.
On exit (Ctrl+C, SIGTERM) it cancels all its orders.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Callable, Dict, List, Optional

from ..feed import FairFeed
from ..quoting import (BUY, EMPTY, SELL, STYLES, FairCenter, Own, Params, Shape, Step, assign_slot, decide,
                       make_shape, own_depth, quote_center, side_limits, style_params)
from .client import DEFAULT_BASE, RestClient
from .venue import DryRunVenue, SymbolInfo, TickTakaVenue, VenueError

LIVE_DEFAULTS = dict(max_age_s=300.0, cycle_min_s=3.0, cycle_max_s=5.0, fast_s=1.0, noise_bps=0.0)


@dataclass
class MakerConfig:
    symbol: str
    depth: float                  # D: notional each side of the ladder is sized against
    style: str = "model"
    leverage: int = 5
    soft_floor: float = 0.0       # soft / hard inventory limits are max(style multiple x D, floor)
    hard_floor: float = 0.0
    glide_h: float = 12.0         # ease from the starting mark to the belief (half-life, hours); 0 = no easing
    guard_pct: float = 15.0       # stop the symbol if the mark stays this far from the quote center...
    guard_s: float = 120.0        # ...for this long
    speed_cap_pct: float = 0.0    # max center move per circuit window (%); 0 = half of min(price limit, circuit)
    reference_check_s: float = 60.0
    mark_check_s: float = 5.0
    position_check_s: float = 10.0
    grace_s: float = 30.0         # a placed order never seen in the open-orders query is kept this long
    max_places_per_min: int = 20  # budget for routine replacements (refills of missing levels are not limited)
    params: Dict[str, float] = field(default_factory=dict)


class Budget:
    def __init__(self, per_min: int, clock: Callable[[], float]):
        self.per_min, self.clock = per_min, clock
        self.times: List[float] = []

    def take(self) -> bool:
        now = self.clock()
        self.times = [t for t in self.times if now - t < 60]
        if len(self.times) >= self.per_min:
            return False
        self.times.append(now)
        return True


def log_line(text: str) -> None:
    print(f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}Z {text}", flush=True)


class SymbolMaker:
    PREFIX = "fvmm"

    def __init__(self, venue, cfg: MakerConfig, feed: Optional[FairFeed] = None, rng: Optional[random.Random] = None,
                 log: Callable[[str], None] = log_line, clock: Callable[[], float] = time.monotonic):
        self.v, self.cfg, self.feed, self.log, self.clock = venue, cfg, feed, log, clock
        self.rng = rng or random.Random()
        if cfg.style not in STYLES:
            raise ValueError(f"unknown style {cfg.style!r}; one of {', '.join(STYLES)}")
        self.style = replace(STYLES[cfg.style], opinion_bps=0.0)  # no artificial opinion noise in live use
        base = replace(Params(), **LIVE_DEFAULTS)
        known = {f.name for f in fields(Params)}
        bad = set(cfg.params) - known
        if bad:
            raise ValueError(f"unknown params: {', '.join(sorted(bad))}")
        self.p = replace(style_params(base, self.style, several=False), **cfg.params)
        self.p = replace(self.p, leverage=cfg.leverage)
        self.budget = Budget(cfg.max_places_per_min, clock)
        self.own: Dict[str, Own] = {}
        self.seen: set = set()  # order ids the open-orders query has shown at least once
        self.inv = Decimal(0)
        self.dead: Optional[str] = None
        self.seq = 0
        self.info: Optional[SymbolInfo] = None
        self.center: Optional[FairCenter] = None
        self.ref: Optional[float] = None
        self.major: Optional[str] = None
        self.mark: Optional[float] = None
        self.qc = 0.0
        self.guard_since: Optional[float] = None
        self.base_shapes: Dict[str, Shape] = {}
        self.next_shape: Dict[str, float] = {}
        self.next_ref = self.next_mark = self.next_pos = 0.0
        self.last_step = 0.0
        self.view_note = ""

    # ------------------------------------------------------------------ set-up and shutdown

    def start(self) -> None:
        c = self.cfg
        self.info = info = self.v.symbol(c.symbol)
        if not info.active:
            raise VenueError(f"{c.symbol} is {info.status}, not ACTIVE")
        if c.leverage > info.max_leverage:
            raise ValueError(f"{c.symbol}: leverage {c.leverage} > max {info.max_leverage}")
        for o in self.v.open_orders(c.symbol):
            self.v.cancel(c.symbol, o.order_id)  # start from a clean book
        ref, self.major = self.v.reference(c.symbol)
        mark = self.v.mark(c.symbol)
        if ref is None and mark is None:
            raise VenueError(f"{c.symbol}: neither a reference price nor a mark price")
        self.ref = float(ref if ref is not None else mark)
        self.mark = float(mark) if mark is not None else None
        start = self.mark or self.ref
        pct = c.speed_cap_pct or 0.5 * min(info.price_limit_pct, info.circuit_pct)
        window = max(1.0, info.circuit_window_s)
        self.center = FairCenter(self.ref, start, self.p, self.rng, math.log1p(pct / 100) / window, window, self.style)
        self.update_view()
        if c.glide_h > 0 and abs(self.center.lp - self.center.belief) > 0.005:
            self.center.start_glide(c.glide_h)
        self.inv = self.v.position(c.symbol)
        now = self.clock()
        self.last_step = now
        for side in (BUY, SELL):
            self.base_shapes[side] = make_shape(self.p, self.rng)
            self.next_shape[side] = now + self.rng.uniform(self.p.shape_min_s, self.p.shape_max_s)
        self.next_ref, self.next_mark, self.next_pos = now + c.reference_check_s, now + c.mark_check_s, now + c.position_check_s
        self.log(f"{c.symbol}: start at {start:,.{info.price_scale}f}, reference {self.ref:,.{info.price_scale}f}, "
                 f"style {self.style.name}, D {c.depth:g}, limits {self.caps()[0]:,.0f}/{self.caps()[1]:,.0f}, "
                 f"speed cap {pct:g}% per {window:g} s; {self.center.describe()}"
                 + (f"; no prediction: {self.view_note}" if self.view_note else ""))

    def stop(self, why: str = "stop") -> int:
        """Cancel every open order of the account on this symbol; returns how many are left (0 when clean)."""
        c = self.cfg
        left = 0
        for attempt in range(3):
            try:
                orders = self.v.open_orders(c.symbol)
            except VenueError as e:
                self.log(f"{c.symbol}: cannot list open orders on stop: {e}")
                time.sleep(1)
                continue
            if not orders:
                left = 0
                break
            left = len(orders)
            for o in orders:
                try:
                    self.v.cancel(c.symbol, o.order_id)
                except VenueError as e:
                    self.log(f"{c.symbol}: cancel {o.order_id} failed on stop: {e}")
        self.own.clear()
        self.log(f"{c.symbol}: stopped ({why})" + (f", {left} orders may still rest" if left else ", no orders left"))
        return left

    # ------------------------------------------------------------------ state

    def caps(self):
        c, s = self.cfg, self.style
        return max(s.inv_soft_mult * c.depth, c.soft_floor), max(s.inv_hard_mult * c.depth, c.hard_floor)

    def update_view(self) -> None:
        if self.feed is None:
            self.center.set_view(None)
            self.view_note = "no predictions file configured"
            return
        m, self.view_note = self.feed.view(self.cfg.symbol, self.ref)
        self.center.set_view(m)

    def refresh_reference(self) -> None:
        ref, major = self.v.reference(self.cfg.symbol)
        if ref is None:
            return
        new_major = bool(major and self.major and major != self.major)
        if float(ref) != self.ref or new_major:
            self.log(f"{self.cfg.symbol}: reference {self.ref:,.2f} -> {float(ref):,.2f}"
                     + (" (major update, converging)" if new_major else ""))
            self.ref = float(ref)
            self.center.set_ref(self.ref)
            if new_major:
                self.center.converge()
        self.major = major or self.major

    def refresh_mark(self, now: float) -> None:
        m = self.v.mark(self.cfg.symbol)
        if m is None:
            return
        self.mark = float(m)
        if not self.qc:
            return
        off = self.mark / self.qc - 1
        if abs(off) <= self.cfg.guard_pct / 100:
            self.guard_since = None
        elif self.guard_since is None:
            self.guard_since = now
            self.log(f"{self.cfg.symbol}: mark {self.mark:,.2f} is {off:+.2%} from the quote center")
        elif now - self.guard_since >= self.cfg.guard_s:
            self.dead = f"mark {off:+.2%} from the quote center for {now - self.guard_since:.0f} s"

    def reconcile(self, now: float) -> None:
        """Our view of resting orders = the venue's open orders, plus placed orders the query has not shown yet
        (queries may lag the order response) for up to grace_s. An order the query showed and no longer shows was
        filled or canceled. Orders of the account we did not place are adopted (they count for the self-trade
        checks, and decide() manages them)."""
        live = {o.order_id: o for o in self.v.open_orders(self.cfg.symbol)}
        for oid in list(self.own):
            o = self.own[oid]
            if oid in live:
                self.seen.add(oid)
                o.qty = live[oid].remaining
                if o.qty <= 0:
                    del self.own[oid]
            elif oid in self.seen or now - o.placed > self.cfg.grace_s:
                del self.own[oid]
                self.seen.discard(oid)
        for oid, o in live.items():
            if oid not in self.own and o.remaining > 0:
                self.seen.add(oid)
                levels = self.base_shapes[o.side].levels if o.side in self.base_shapes else 1
                slot = assign_slot(self.qc or self.center.price, o.side, o.price, self.info.tick, self.p, levels)
                self.own[oid] = Own(oid, 0, o.side, o.price, o.remaining, slot, now)

    # ------------------------------------------------------------------ one decision

    def tick(self) -> float:
        """One decision; returns seconds until the next one."""
        if self.dead:
            return 60.0
        c, info, now = self.cfg, self.info, self.clock()
        if now >= self.next_ref:
            self.next_ref = now + c.reference_check_s
            self.refresh_reference()
        if now >= self.next_mark:
            self.next_mark = now + c.mark_check_s
            self.refresh_mark(now)
            if self.dead:
                self.stop(self.dead)
                return 60.0
        if now >= self.next_pos:
            self.next_pos = now + c.position_check_s
            self.inv = self.v.position(c.symbol)
        self.reconcile(now)
        self.update_view()
        self.center.step(now - self.last_step, self.mark)
        self.last_step = now
        soft, hard = self.caps()
        inv_n = float(self.inv) * self.center.price
        self.qc = quote_center(self.center.price, inv_n, soft, hard, self.style.skew_bps)
        pulled, wide = side_limits(inv_n, hard)
        shapes = {}
        for side in (BUY, SELL):
            if now >= self.next_shape[side]:
                self.base_shapes[side] = make_shape(self.p, self.rng)
                self.next_shape[side] = now + self.rng.uniform(self.p.shape_min_s, self.p.shape_max_s)
            shapes[side] = EMPTY if side == pulled else self.base_shapes[side]
        bids, asks = self.v.book(c.symbol)
        st = decide(now, self.qc, c.depth, list(self.own.values()), bids, asks, info.tick, info.step, info.min_qty,
                    info.max_qty, self.p, self.rng, shapes, wide)
        self.execute(st, now)
        return self.p.fast_s if (st.urgent and pulled is None) else self.rng.uniform(self.p.cycle_min_s, self.p.cycle_max_s)

    def execute(self, st: Step, now: float) -> None:
        c, info = self.cfg, self.info
        routine = not (st.urgent or st.refill or st.cancel_first)
        if st.idle or (routine and not self.budget.take()):
            return
        for o in st.cancel_first:
            if not self.v.cancel(c.symbol, o.oid):
                return
            self.own.pop(o.oid, None)
            self.seen.discard(o.oid)
        if st.place is None:
            return
        pl = st.place
        qty = pl.qty
        if info.min_notional > 0 and pl.price * qty < info.min_notional:
            qty = ((info.min_notional / pl.price) / info.step).to_integral_value(rounding=ROUND_CEILING) * info.step
        if qty <= 0 or qty > info.max_qty:
            return
        # last post-only check against what we believe rests on our side of the book
        for o in self.own.values():
            if (pl.side == BUY and o.side == SELL and o.price <= pl.price) or \
                    (pl.side == SELL and o.side == BUY and o.price >= pl.price):
                return
        self.seq += 1
        cid = f"{self.PREFIX}-{c.symbol[:24]}-{int(time.time() * 1000)}-{self.seq}"[:64]
        oid = self.v.place_limit(c.symbol, pl.side, pl.price, qty, cid, c.leverage, info.price_scale, info.qty_scale)
        self.own[oid] = Own(oid, 0, pl.side, pl.price, qty, pl.slot, now)
        for o in st.cancel_after:
            try:
                if self.v.cancel(c.symbol, o.oid):
                    self.own.pop(o.oid, None)
                    self.seen.discard(o.oid)
            except VenueError as e:
                self.log(f"{c.symbol}: cancel {o.oid} failed: {e}")

    def status(self) -> str:
        mine = list(self.own.values())
        return (f"{self.cfg.symbol}: center {self.center.price:,.2f}, quote center {self.qc:,.2f}, mark "
                f"{self.mark or 0:,.2f}, position {self.inv}, own bid/ask {own_depth(mine, BUY):,.0f}/"
                f"{own_depth(mine, SELL):,.0f}; {self.center.describe()}"
                + (f"; no prediction: {self.view_note}" if self.view_note else ""))


# ---------------------------------------------------------------------------------------------------- runner

class Stop(Exception):
    pass


def run(makers: List[SymbolMaker], status_s: float = 300.0, clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep) -> int:
    started = []
    try:
        for m in makers:
            try:
                m.start()
                started.append(m)
            except (VenueError, ValueError) as e:
                m.log(f"{m.cfg.symbol}: not started: {e}")
        if not started:
            return 2
        due = {id(m): clock() for m in started}
        next_status = clock() + status_s
        errors = {id(m): 0 for m in started}
        while True:
            m = min(started, key=lambda x: due[id(x)])
            wait = due[id(m)] - clock()
            if wait > 0:
                sleep(wait)
            try:
                delay = m.tick()
                errors[id(m)] = 0
            except VenueError as e:
                errors[id(m)] += 1
                frozen = e.code == "TRADE_WRITE_FROZEN"
                delay = 30.0 if frozen else min(60.0, 2.0 * 2 ** min(errors[id(m)], 5))
                m.log(f"{m.cfg.symbol}: {e}; retry in {delay:.0f} s")
            due[id(m)] = clock() + delay
            if clock() >= next_status:
                next_status = clock() + status_s
                for x in started:
                    x.log(x.status())
    except (KeyboardInterrupt, Stop):
        pass
    finally:
        for m in started:
            m.stop("exit")
    return 0


def load_config(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="post-only market maker driven by the fair-value prediction")
    ap.add_argument("--config", required=True)
    ap.add_argument("--live", action="store_true", help="send orders (needs FVMM_API_KEY and FVMM_API_SECRET)")
    a = ap.parse_args()
    conf = load_config(a.config)
    client = RestClient(conf.get("base", DEFAULT_BASE), os.environ.get("FVMM_API_KEY"), os.environ.get("FVMM_API_SECRET"))
    client.sync_time()
    venue = TickTakaVenue(client)
    if not a.live:
        venue = DryRunVenue(venue)
        log_line("dry run: no order is sent (add --live to trade)")
    elif not (client.api_key and client.secret):
        sys.exit("--live needs FVMM_API_KEY and FVMM_API_SECRET in the environment")
    feed = None
    if conf.get("predictions"):
        feed = FairFeed(Path(conf["predictions"]), cap_pct=conf.get("cap_pct", 8.0),
                        stale_h=conf.get("stale_h", 36.0), fade_h=conf.get("fade_h", 12.0),
                        price_unit_eur=conf.get("price_unit_eur", 1000.0))
    known = {f.name for f in fields(MakerConfig)}
    makers = []
    for row in conf.get("symbols", []):
        row = {**conf.get("defaults", {}), **row}
        bad = set(row) - known
        if bad:
            sys.exit(f"unknown keys for {row.get('symbol')}: {', '.join(sorted(bad))}")
        makers.append(SymbolMaker(venue, MakerConfig(**row), feed))
    if not makers:
        sys.exit("no symbols in the config")

    def on_term(*_):
        raise Stop()

    signal.signal(signal.SIGTERM, on_term)
    return run(makers, status_s=float(conf.get("status_s", 300)))


if __name__ == "__main__":
    sys.exit(main())
