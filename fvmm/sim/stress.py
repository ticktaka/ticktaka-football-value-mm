"""Stress test of the quoting machinery against a fake book, with a single price center.

  python -m fvmm.sim.stress                          # 24 h, random-walk center, D = 100000, price 180000
  python -m fvmm.sim.stress --center fair --view -0.07 # center that follows a fair-value prediction instead
  python -m fvmm.sim.stress --major-at 6 --major-to 240000
  python -m fvmm.sim.stress --hours 96 --seeds 8 --set sigma_bps=15 --set trend_sd_pct_h=4

The fake book has two kinds of other participants: takers who hit our orders at random (both sides, sometimes
several levels at once), and others who rest small limit orders in and around our spread. The mark price is the
impact-band rule many venues use (clamp the previous mark into [impact bid, impact ask], at most R per sample).
Checks (the run fails if any is broken):
- none of our orders would trade on arrival (post-only);
- the center stays inside the band, and within any 600 s window moves at most the speed cap;
- the mark moves at most the circuit threshold (30%) within any 600 s window;
- both sides hold at least D of our own depth at least 90% of the time (the default takers are much more
  aggressive than a quiet real market).
It also reports candle statistics of a synthetic tape sampled around the quote center every 10-15 s.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from collections import deque
from dataclasses import fields
from decimal import Decimal
from typing import Callable, Deque, Dict, List, Optional, Tuple

from ..quoting import (BPS, BUY, CONVERGE, SELL, STYLES, FairCenter, Own, decide, impact_price, make_shape,
                       own_depth, quote_center)
from .kline import kline_stats, print_kline_stats
from .walk import WalkCenter, WalkParams

CIRCUIT = 0.30
TAPE_PHI, TAPE_SD_BPS = 0.7, 4.0
WINDOW = 600.0
CAP = 0.10
R = 0.02


def run(hours: float, depth: float, price: float, ref: float, seed: int, p: WalkParams, takers_per_min: float,
        makers_per_min: float, beat_s: float = 58.0, major_at: float = 0.0, major_to: float = 0.0,
        center_kind: str = "walk", view: float = 0.0, quiet: bool = False,
        observe: Optional[Callable[[float, float, float, float, List[Own]], None]] = None) -> Dict[str, float]:
    """One stress run. observe(t, center, quote_center, mark, our_orders), if given, is called at every decision
    step (used to draw the figures in docs/figures)."""
    rng = random.Random(seed)
    tick, step, min_qty, max_qty = Decimal(1), Decimal("0.0001"), Decimal("0.0001"), Decimal(10 ** 6)
    cap_per_s = math.log1p(CAP) / WINDOW
    if center_kind == "fair":
        center = FairCenter(ref, price, p, rng, cap_per_s, WINDOW, STYLES["model"])
        center.set_view(view)
    else:
        center = WalkCenter(ref, price, p, rng, cap_per_s, WINDOW)
    shapes = {side: make_shape(p, rng) for side in (BUY, SELL)}
    next_shape = {side: rng.uniform(p.shape_min_s, p.shape_max_s) for side in (BUY, SELL)}
    own: Dict[str, Own] = {}
    others: List[dict] = []
    inv = Decimal(0)
    soft, hard = p.inv_soft_mult * depth, p.inv_hard_mult * depth
    now, end, seq = 0.0, hours * 3600, 0
    placed = canceled = fills = crossed = 0
    ok_time = total_time = band_ok_time = 0.0
    max_speed_ratio = 0.0
    cwin: Deque[Tuple[float, float]] = deque([(0.0, center.lp)])
    out_of_band = 0
    lo_px = hi_px = price
    mark = price
    marks: Deque[Tuple[float, float]] = deque()
    worst_window = 0.0
    levels_seen, covers_seen = set(), []
    modes: Dict[str, float] = {}
    next_beat = 0.0
    next_tape = rng.uniform(10, 15)
    tape: List[Tuple[float, float]] = []
    tape_y = 0.0
    major_done = major_at <= 0
    converge_s: Optional[float] = None
    converge_from = 0.0

    def book():
        bids: Dict[Decimal, Decimal] = {}
        asks: Dict[Decimal, Decimal] = {}
        for o in own.values():
            side = bids if o.side == BUY else asks
            side[o.price] = side.get(o.price, Decimal(0)) + o.qty
        for o in others:
            side = bids if o["side"] == BUY else asks
            side[o["price"]] = side.get(o["price"], Decimal(0)) + o["qty"]
        return sorted(bids.items(), reverse=True), sorted(asks.items())

    def take(side: str, notional: float) -> None:
        """Someone takes `notional` in direction `side`, price priority over our and others' orders."""
        nonlocal inv, fills
        left = notional
        while left > 1:
            resting = [o for o in own.values() if o.side != side] + [o for o in others if o["side"] != side]
            if not resting:
                return
            key = (lambda o: (o.price if isinstance(o, Own) else o["price"]))
            best = min(resting, key=key) if side == BUY else max(resting, key=key)
            px = key(best)
            qty_have = best.qty if isinstance(best, Own) else best["qty"]
            want = (Decimal(repr(left)) / px).quantize(step)
            q = min(qty_have, max(want, step))
            left -= float(px * q)
            if isinstance(best, Own):
                best.qty -= q
                inv += q if best.side == BUY else -q
                fills += 1
                if best.qty <= 0:
                    del own[best.oid]
            else:
                best["qty"] -= q
                if best["qty"] <= 0:
                    others.remove(best)

    last_step = 0.0
    while now < end:
        wake = min(next_beat, next_tape)
        dt_wall = max(0.05, wake - now)
        t = now
        while t < now + dt_wall:
            t += 1.0
            if rng.random() < takers_per_min / 60:
                size = depth * rng.choice([0.02, 0.05, 0.1, 0.3, 0.6, 1.2])
                take(rng.choice([BUY, SELL]), size)
            if rng.random() < makers_per_min / 60:
                side = rng.choice([BUY, SELL])
                off = rng.uniform(-0.004, 0.004)
                px = Decimal(round(center.price * (1 + off)))
                bids, asks = book()
                if side == BUY and asks and px >= asks[0][0]:
                    take(BUY, float(px) * 0.01)
                elif side == SELL and bids and px <= bids[0][0]:
                    take(SELL, float(px) * 0.01)
                else:
                    others.append({"side": side, "price": px, "qty": Decimal("0.0100")})
            if others and rng.random() < 0.02:
                others.pop(rng.randrange(len(others)))
            bids, asks = book()
            ib, ia = impact_price(bids, depth), impact_price(asks, depth)
            if ib is not None and ia is not None:
                target = min(max(mark, ib), ia)
                mark = min(max(target, mark * (1 - R)), mark * (1 + R))
            marks.append((t, mark))
            while marks and t - marks[0][0] > WINDOW:
                marks.popleft()
            hi_m, lo_m = max(m for _, m in marks), min(m for _, m in marks)
            worst_window = max(worst_window, hi_m / lo_m - 1)
        now += dt_wall

        if not major_done and now >= major_at * 3600:
            major_done = True
            center.set_ref(major_to)
            center.converge()
            converge_from = now
        if converge_s is None and major_done and major_at > 0 and center.mode != CONVERGE:
            converge_s = now - converge_from

        was_inside = center.inside()
        center.step(now - last_step, mark)
        last_step = now
        cwin.append((now, center.lp))
        while len(cwin) >= 2 and cwin[1][0] <= now - WINDOW:
            cwin.popleft()
        span = max(x for _, x in cwin) - min(x for _, x in cwin)
        max_speed_ratio = max(max_speed_ratio, span / (cap_per_s * WINDOW))
        if was_inside and not center.inside():
            out_of_band += 1
        lo_px, hi_px = min(lo_px, center.price), max(hi_px, center.price)
        modes[center.mode] = modes.get(center.mode, 0.0) + dt_wall
        for side in (BUY, SELL):
            if now >= next_shape[side]:
                shapes[side] = make_shape(p, rng)
                next_shape[side] = now + rng.uniform(p.shape_min_s, p.shape_max_s)
            levels_seen.add(shapes[side].levels)
            covers_seen.append(shapes[side].cover)

        inv_notional = float(inv) * center.price
        qc = quote_center(center.price, inv_notional, soft, soft, p.skew_bps)
        mine = list(own.values())
        if observe is not None:
            observe(now, center.price, qc, mark, mine)
        total_time += dt_wall
        if own_depth(mine, BUY) >= depth and own_depth(mine, SELL) >= depth:
            ok_time += dt_wall
        bids, asks = book()
        if impact_price(bids, depth) is not None and impact_price(asks, depth) is not None:
            band_ok_time += dt_wall
        taped = now >= next_tape
        if taped:
            next_tape = now + rng.uniform(10, 15)
            lim = 0.85 * p.half_spread_bps * BPS
            tape_y = max(-lim, min(lim, TAPE_PHI * tape_y + rng.gauss(0, TAPE_SD_BPS * BPS)))
            tape.append((now, qc * math.exp(tape_y)))
        qcd = Decimal(repr(qc))
        behind = any((o.side == BUY and o.price >= qcd) or (o.side == SELL and o.price <= qcd) for o in mine)
        if now < next_beat and not (taped and (behind or min(own_depth(mine, BUY), own_depth(mine, SELL)) < 1.1 * depth)):
            continue
        wide = BUY if inv_notional >= hard else SELL if inv_notional <= -hard else None
        bids, asks = book()
        st = decide(now, qc, depth, list(own.values()), bids, asks, tick, step, min_qty, max_qty, p, rng, shapes, wide)
        for o in st.cancel_first:
            own.pop(o.oid, None)
            canceled += 1
        if st.place:
            pl = st.place
            bids, asks = book()
            if (pl.side == BUY and asks and pl.price >= asks[0][0]) or (pl.side == SELL and bids and pl.price <= bids[0][0]):
                crossed += 1
            seq += 1
            own[str(seq)] = Own(str(seq), 0, pl.side, pl.price, pl.qty, pl.slot, now)
            placed += 1
            for o in st.cancel_after:
                if own.pop(o.oid, None) is not None:
                    canceled += 1
        next_beat = now + (p.fast_s if st.urgent else 1.5 if (st.place and st.refill) else
                           rng.uniform(0.8 * beat_s, 1.2 * beat_s))

    out = {
        "hours": hours, "placed": placed, "canceled": canceled, "fills": fills, "crossed": crossed,
        "orders_per_day": placed / hours * 24, "depth_ok_pct": 100 * ok_time / max(total_time, 1e-9),
        "book_valid_pct": 100 * band_ok_time / max(total_time, 1e-9),
        "lo_pct": (lo_px / ref - 1) * 100, "hi_pct": (hi_px / ref - 1) * 100, "out_of_band": out_of_band,
        "max_speed_ratio": max_speed_ratio, "worst_window_pct": worst_window * 100,
        "levels_seen": sorted(levels_seen), "cover_min": min(covers_seen), "cover_max": max(covers_seen),
        "converge_min": (converge_s / 60) if converge_s is not None else -1.0,
        "inv_end_notional": float(inv) * center.price,
    }
    out.update(kline_stats(tape))
    if not quiet:
        print(f"stress test {hours:g} h ({center_kind} center, D = {depth:g}, start {price:g}, reference {ref:g}, "
              f"one decision every ~{beat_s:g} s, seed {seed})")
        print(f"  placed {placed}, canceled {canceled} ({out['orders_per_day']:.0f} placements per day), "
              f"our orders hit {fills} times")
        print(f"  orders that would have traded on arrival: {crossed} (must be 0)")
        print(f"  center range: {out['lo_pct']:+.1f}% .. {out['hi_pct']:+.1f}% of the reference (band "
              f"+-{p.band_pct:g}%), left the band {out_of_band} times (must be 0); within any {WINDOW:g} s it moved "
              f"at most {max_speed_ratio:.2f}x the speed cap (must be <= 1)")
        print(f"  largest mark move within {WINDOW:g} s: {out['worst_window_pct']:.1f}% (circuit {CIRCUIT:.0%})")
        print("  time per mode: " + ", ".join(f"{k} {v / 3600:.1f} h" for k, v in modes.items()))
        print(f"  levels seen {out['levels_seen']}, depth per side {out['cover_min']:.2f}-{out['cover_max']:.2f} x D")
        print(f"  both sides >= D of own depth: {out['depth_ok_pct']:.2f}% of the time; book deep enough for the "
              f"mark on both sides: {out['book_valid_pct']:.2f}%")
        if major_at > 0:
            print(f"  major update at hour {major_at:g} to {major_to:g}: " +
                  (f"converged in {out['converge_min']:.0f} min" if converge_s is not None else "not converged by the end"))
        print(f"  final inventory notional {out['inv_end_notional']:+.0f}")
        print_kline_stats(out)
    return out


def broken(out: Dict[str, float]) -> bool:
    return (out["crossed"] > 0 or out["max_speed_ratio"] > 1 + 1e-6 or out["out_of_band"] > 0
            or out["worst_window_pct"] > CIRCUIT * 100 or out["depth_ok_pct"] < 90)


def main() -> int:
    ap = argparse.ArgumentParser(description="stress test of the quoting machinery against a fake book")
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--depth", type=float, default=100000)
    ap.add_argument("--price", type=float, default=180000)
    ap.add_argument("--ref", type=float, default=0, help="reference price (default: --price)")
    ap.add_argument("--center", choices=("walk", "fair"), default="walk")
    ap.add_argument("--view", type=float, default=0.0, help="fair center: model prediction (fraction)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--beat-s", type=float, default=58, help="average seconds between routine decisions")
    ap.add_argument("--takers-per-min", type=float, default=2.0)
    ap.add_argument("--makers-per-min", type=float, default=2.0)
    ap.add_argument("--major-at", type=float, default=0, help="hour of a major update (0 = none)")
    ap.add_argument("--major-to", type=float, default=0, help="reference after the major update")
    ap.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE", help="override a WalkParams field")
    a = ap.parse_args()
    p = WalkParams()
    names = {f.name for f in fields(WalkParams)}
    for item in a.set:
        key, _, val = item.partition("=")
        if key not in names or not val:
            ap.error(f"--set expects a WalkParams FIELD=VALUE: {item!r}")
        setattr(p, key, type(getattr(p, key))(val))
    ref = a.ref or a.price
    bad = False
    outs = []
    for seed in range(a.seed, a.seed + max(1, a.seeds)):
        out = run(a.hours, a.depth, a.price, ref, seed, p, a.takers_per_min, a.makers_per_min, a.beat_s,
                  a.major_at, a.major_to or ref, a.center, a.view, quiet=a.seeds > 1)
        outs.append(out)
        if a.seeds > 1:
            print(f"seed {seed}: {'BROKEN' if broken(out) else 'ok'} (center {out['lo_pct']:+.0f}% .. {out['hi_pct']:+.0f}%, "
                  f"speed {out['max_speed_ratio']:.2f}x cap, mark 600 s max {out['worst_window_pct']:.1f}%, "
                  f"both sides >= D {out['depth_ok_pct']:.1f}%)")
        bad = bad or broken(out)
    if a.seeds > 1:
        done = [o for o in outs if o.get("k_hours")]
        if done:
            avg = {k: sum(o[k] for o in done) / len(done)
                   for k in ("k_hours", "k_straight", "k_same", "k_run", "k_max10m", "k_1m_sd_bps")}
            days = sorted(o["k_day_range_p50"] for o in done if o["k_day_range_p50"] >= 0)
            avg["k_day_range_p50"] = days[len(days) // 2] if days else -1.0
            avg["k_4h"] = [x for o in done for x in o.get("k_4h") or []]
            print(f"average of {len(done)} seeds ({a.center}):")
            print_kline_stats(avg)
    print("result: " + ("a constraint was broken" if bad else "all constraints hold"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
