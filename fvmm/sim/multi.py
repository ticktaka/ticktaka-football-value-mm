"""Multi-style market simulator: several desks, each with its own style, quote into one matching book and trade with
outside takers and with each other. Offline only.

  python -m fvmm.sim.multi                                 # 6 styles, 30 h, model prediction -7%
  python -m fvmm.sim.multi --styles anchor,model,mood --view -0.07 --view-at 12:+0.03
  python -m fvmm.sim.multi --major-at 6 --major-to 1.10 --seeds 4
  python -m fvmm.sim.multi --cross-min-s 0                 # no inventory-netting crosses between desks

Every second: outside takers arrive at random (--takers-per-min) and the mark is updated (impact-band clamp, at
most 2% per sample). Each desk:
- every 10 s checks whether someone's resting order is through its quote center by its take edge for TAKE_WAIT_S
  seconds and takes it (IOC), never beyond its hard inventory limit;
- every 2 s fixes its ladder (refills, cancels orders on the wrong side), and does a routine replacement every
  n x 58 s (n = number of desks).
Optional: every --cross-min-s..--cross-max-s seconds the desk with the highest inventory (relative to its hard
limit) sells the minimum lot to the desk with the lowest, inside the spread. This is a modelling device for
studying inventory netting between desks of one simulated market; it is not part of the live maker.
Report: trades per hour (desk vs desk, outside takers), the mark against the reference and against the
share-weighted belief, candle statistics, each desk's largest inventory and P&L (x D, marked at the last mark),
time with D on both sides, largest 10-minute move.
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from ..quoting import (BPS, BUY, EMPTY, SELL, STYLE_ORDER, STYLES, FairCenter, Own, Params, Style, blocking, decide,
                       impact_price, make_shape, quote_center, scaled, side_plan, style_params, style_shares)
from .book import Book
from .kline import kline_stats, print_kline_stats
from .swing import MarketSwing

WINDOW, CAP, R = 600.0, 0.10, 0.02
TICK, STEP, MINQ, MAXQ = Decimal(1), Decimal("0.0001"), Decimal("0.0001"), Decimal(10 ** 6)
TAKE_WAIT_S = 8.0
CHECK_S = 10.0
FAST_S = 2.0


class Desk:
    def __init__(self, s: Style, share: float, base: Params, ref: float, start: float, depth: float, rng: random.Random):
        self.s, self.share, self.depth = s, share, depth * share
        self.p = style_params(base, s)
        self.c = FairCenter(ref, start, self.p, rng, math.log1p(CAP) / WINDOW, WINDOW, s)
        self.base = {side: make_shape(self.p, rng) for side in (BUY, SELL)}
        self.shapes = dict(self.base)
        self.own: Dict[str, Own] = {}
        self.inv = 0.0
        self.cash = 0.0
        self.max_inv = 0.0
        self.next_beat = rng.uniform(0, 60)
        self.block_since: Optional[float] = None
        self.qc = start
        self.last = 0.0
        self.takes = 0
        self.placed = 0
        self.pulled: Optional[str] = None
        self.wide_plan: Optional[str] = None


def run(a: argparse.Namespace, seed: int, quiet: bool = False) -> Dict[str, float]:
    rng = random.Random(seed)
    base = Params(noise_bps=8.0)
    keys = [k.strip() for k in a.styles.split(",") if k.strip()]
    styles = {k: STYLES[k] for k in keys}
    shares = style_shares(keys, styles)
    ref = a.price
    start = a.price * (1 + a.start_off)
    desks = {k: Desk(styles[k], shares[k], base, ref, start, a.depth, rng) for k in keys}
    swing = MarketSwing(rng, a.swing_slow_pct, a.swing_slow_half_min, a.swing_fast_pct, a.swing_fast_half_min)
    at_touch = 0
    for d in desks.values():
        d.c.set_view(a.view)
        d.c.start_glide(a.glide_h)
    book = Book()
    view = a.view
    changes = sorted((float(x.split(":")[0]), float(x.split(":")[1])) for x in a.view_at)
    mark = start
    t, end = 0.0, a.hours * 3600
    trades: List[Tuple[float, float]] = []
    mm_trades = outside_trades = 0
    marks: List[float] = []
    centers: List[float] = []
    depth_ok = total = short_pulled = 0
    worst10 = 0.0
    hist10: List[Tuple[float, float]] = []
    major_done = a.major_at <= 0
    routine = 58.0 * len(desks)
    next_cross = rng.uniform(a.cross_min_s, a.cross_max_s) if a.cross_max_s > 0 else float("inf")
    cross_y = 0.0
    crosses = 0

    def settle(fills, taker: Optional[Desk], side: str) -> None:
        nonlocal mm_trades, outside_trades
        sign = 1 if side == BUY else -1
        for maker, px, q, k in fills:
            fq, fp = float(q), float(px)
            if taker is not None:
                taker.inv += sign * fq
                taker.cash -= sign * fq * fp
            m = desks.get(maker)
            if m is not None:
                m.inv -= sign * fq
                m.cash += sign * fq * fp
                o = m.own.get(k)
                if o is not None:
                    o.qty -= q
                    if o.qty <= 0:
                        m.own.pop(k, None)
            trades.append((t, fp))
            if taker is not None and m is not None:
                mm_trades += 1
            else:
                outside_trades += 1

    def load(d: Desk) -> float:
        return d.inv * d.c.price / (d.p.inv_hard_mult * a.depth)

    while t < end:
        t += 1.0
        common = swing.step(1.0)
        while changes and t >= changes[0][0] * 3600:
            view = changes.pop(0)[1]
        if not major_done and t >= a.major_at * 3600:
            major_done = True
            ref = a.price * a.major_to
            for d in desks.values():
                d.c.set_ref(ref)
                d.c.converge()
        if rng.random() < a.takers_per_min / 60:
            side = rng.choice([BUY, SELL])
            notional = a.depth * rng.choice([0.02, 0.05, 0.1, 0.3, 0.6])
            q = (Decimal(repr(notional / mark)) / STEP).to_integral_value() * STEP
            if q > 0:
                _, fills = book.match("outside", side, None, q, True)
                settle(fills, None, side)
        bids, asks = book.levels()
        ib, ia = impact_price(bids, a.depth), impact_price(asks, a.depth)
        if ib is not None and ia is not None:
            target = min(max(mark, ib), ia)
            mark = min(max(target, mark * (1 - R)), mark * (1 + R))
            depth_ok += 1
        elif any(d.pulled for d in desks.values()):
            short_pulled += 1
        total += 1
        if int(t) % 60 == 0:
            marks.append(mark)
            centers.append(math.exp(sum(d.share * math.log(d.c.price) for d in desks.values())))
        hist10.append((t, mark))
        while hist10 and t - hist10[0][0] > 600:
            hist10.pop(0)
        if int(t) % 10 == 0:
            hi, lo = max(m for _, m in hist10), min(m for _, m in hist10)
            worst10 = max(worst10, hi / lo - 1)
        if t >= next_cross:
            next_cross = t + rng.uniform(a.cross_min_s, a.cross_max_s)
            ds = sorted(desks.values(), key=load)
            buyer, seller = ds[0], ds[-1]
            if buyer is not seller and bids and asks:
                cross_y = 0.7 * cross_y + rng.gauss(0, 4 * BPS)
                agg = math.exp(sum(d.share * math.log(d.qc) for d in desks.values()))
                px = Decimal(round(agg * math.exp(cross_y)))
                px = min(max(px, bids[0][0] + TICK), asks[0][0] - TICK)
                if bids[0][0] < px < asks[0][0]:
                    q = MINQ * 10
                    buyer.inv += float(q)
                    buyer.cash -= float(q * px)
                    seller.inv -= float(q)
                    seller.cash += float(q * px)
                    trades.append((t, float(px)))
                    crosses += 1
                else:
                    # no gap between best bid and ask: another desk takes the minimum lot from the first desk order
                    # at the touch, unless an outside order rests at that level
                    side = rng.choice([BUY, SELL])
                    lv = asks[0] if side == BUY else bids[0]
                    rest = SELL if side == BUY else BUY
                    at = [(k, o) for k, o in book.orders.items() if o["side"] == rest and o["price"] == lv[0]]
                    first = min(at, key=lambda x: x[1]["t"]) if at else None
                    if first is not None and all(o["owner"] in desks for _, o in at):
                        cands = [d for d in desks.values() if d.s.key != first[1]["owner"]]
                        if cands:
                            tk = min(cands, key=load) if side == BUY else max(cands, key=load)
                            _, fills = book.match(tk.s.key, side, lv[0], MINQ * 10, True)
                            settle(fills, tk, side)
                            mm_trades -= len(fills)
                            crosses += 1
                            at_touch += 1
        if int(t) % int(FAST_S):
            continue
        check = int(t) % int(CHECK_S) == 0
        order = list(desks.values())
        rng.shuffle(order)
        plans, boost = side_plan([(d.share, d.inv * d.c.price, d.p.inv_hard_mult * a.depth) for d in desks.values()])
        for d, (pl_side, wide_side) in zip(desks.values(), plans):
            d.pulled, d.wide_plan = pl_side, wide_side
        for d in order:
            d.c.set_view(view)
            d.c.common, d.c.fast = common, swing.fast
            d.c.step(t - d.last, mark)
            d.last = t
            soft, hard = d.p.inv_soft_mult * a.depth, d.p.inv_hard_mult * a.depth
            inv_n = d.inv * d.c.price
            d.max_inv = max(d.max_inv, abs(inv_n) / a.depth)
            d.qc = quote_center(d.c.price, inv_n, soft, hard, d.s.skew_bps)
            bids, asks = book.levels()
            found = None if not check else blocking(d.qc, list(d.own.values()), bids, asks, d.p.take_edge_pct)
            if not check:
                pass
            elif found is None:
                d.block_since = None
            elif d.block_since is None:
                d.block_since = t
            elif t - d.block_since >= TAKE_WAIT_S:
                side, _, price, qty = found
                sign = 1 if side == BUY else -1
                room = hard - sign * inv_n
                most = max(0.0, min(room, d.p.take_max_mult * a.depth)) / float(price)
                q = min(qty, (Decimal(repr(most)) / STEP).to_integral_value() * STEP)
                if q >= MINQ:
                    _, fills = book.match(d.s.key, side, price, q, True)
                    settle(fills, d, side)
                    d.takes += 1
                d.block_since = None
                bids, asks = book.levels()
            pulled, wide = d.pulled, d.wide_plan
            for side in (BUY, SELL):
                if rng.random() < FAST_S / rng.uniform(base.shape_min_s, base.shape_max_s):
                    d.base[side] = make_shape(d.p, rng)
                d.shapes[side] = EMPTY if side == pulled else scaled(d.base[side], boost[side])
            due = t >= d.next_beat
            for _ in range(3):
                st = decide(t, d.qc, d.depth, list(d.own.values()), bids, asks, TICK, STEP, MINQ, MAXQ, d.p, rng,
                            d.shapes, wide)
                urgent = st.urgent and pulled is None
                if not (urgent or st.refill or due or st.cancel_first) or st.idle:
                    break
                for o in st.cancel_first:
                    book.orders.pop(o.oid, None)
                    d.own.pop(o.oid, None)
                if st.place:
                    pl = st.place
                    oid, fills = book.match(d.s.key, pl.side, pl.price, pl.qty, False)
                    settle(fills, d, pl.side)
                    d.placed += 1
                    if oid in book.orders:
                        d.own[oid] = Own(oid, 0, pl.side, pl.price, book.orders[oid]["qty"], pl.slot, t)
                    for o in st.cancel_after:
                        book.orders.pop(o.oid, None)
                        d.own.pop(o.oid, None)
                bids, asks = book.levels()
                if due and not (urgent or st.refill):
                    break
            if due:
                d.next_beat = t + rng.uniform(0.8, 1.2) * routine

    belief = sum(d.share * (d.s.trust * view) for d in desks.values())
    lm = [math.log(m / ref) for m in marks[len(marks) // 4:]]
    out = {"mm_per_h": mm_trades / a.hours, "crosses_per_h": crosses / a.hours, "outside_per_h": outside_trades / a.hours,
           "mark_vs_ref": math.expm1(statistics.mean(lm)) if lm else 0.0, "belief": math.expm1(belief),
           "mark_sd": statistics.pstdev(lm) if lm else 0.0, "depth_ok": depth_ok / max(1, total), "worst10": worst10,
           "orders_per_day": sum(d.placed for d in desks.values()) / a.hours * 24,
           "short_pulled": short_pulled / max(1, total - depth_ok)}
    out.update(kline_stats(trades))
    out["path"] = {h: math.expm1(math.log(marks[min(len(marks) - 1, int(h * 60))] / ref)) for h in (1, 3, 6, 12, 24, 36)
                   if h * 60 < len(marks)}
    out["max1h"] = max((abs(math.log(marks[i + 60] / marks[i])) for i in range(len(marks) - 60)), default=0.0)
    times = [0.0] + sorted(x for x, _ in trades) + [end]
    out["max_gap_s"] = max(b - a_ for a_, b in zip(times, times[1:]))
    busy = {int(x // 60) for x, _ in trades}
    out["idle_min"] = max(0.0, 1 - len(busy) / max(1, int(end // 60)))
    dm = [math.log(b / a_) for a_, b in zip(marks, marks[1:])]
    dcen = [math.log(b / a_) for a_, b in zip(centers, centers[1:])]
    out["center_1m_bps"] = statistics.pstdev(dcen) / BPS if len(dcen) > 1 else 0.0
    out["mark_1m_bps"] = statistics.pstdev(dm) / BPS if len(dm) > 1 else 0.0
    out["mark_still"] = sum(1 for x in dm if x == 0) / max(1, len(dm))
    out["touch_per_h"] = at_touch / a.hours
    final = mark
    per = {}
    for k, d in desks.items():
        pnl = d.cash + d.inv * final
        per[k] = (d.max_inv, d.inv * final / a.depth, pnl / a.depth, d.takes)
    out["desks"] = per
    if not quiet:
        print(f"multi-style simulation {a.hours:g} h, seed {seed}, styles {','.join(keys)}, D = {a.depth:g}, "
              f"model prediction {a.view:+.1%}" + (f", changes {a.view_at}" if a.view_at else "")
              + (f", major update at hour {a.major_at:g} x {a.major_to}" if a.major_at else ""))
        print(f"  desk-vs-desk takes {out['mm_per_h']:.0f}/h, netting crosses {out['crosses_per_h']:.0f}/h, outside "
              f"trades {out['outside_per_h']:.0f}/h, placements {out['orders_per_day']:.0f}/day")
        print(f"  mark (last 3/4) vs reference {out['mark_vs_ref']:+.2%}, share-weighted belief {out['belief']:+.2%}, "
              f"mark stdev {out['mark_sd']:.2%}; D on both sides {out['depth_ok']:.1%} of the time "
              f"(when not, {out['short_pulled']:.0%} with a desk pulled); largest 10-minute move {worst10:.2%}")
        print_kline_stats(out)
        print(f"  longest gap between trades {out['max_gap_s']:.0f} s, minutes without trades {out['idle_min']:.1%}; "
              f"mark 1-minute stdev {out['mark_1m_bps']:.1f} bps, unchanged minutes {out['mark_still']:.0%}")
        print("  mark vs reference: " + ", ".join(f"hour {h} {v:+.1%}" for h, v in out["path"].items())
              + f"; largest 1-hour move {math.expm1(out['max1h']):.1%}")
        for k, (mx, end_inv, pnl, takes) in per.items():
            print(f"    {STYLES[k].name:10s} share {desks[k].share:.0%}: max inventory {mx:.2f}xD, final {end_inv:+.2f}xD, "
                  f"P&L {pnl:+.3f}xD, takes {takes}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="multi-style market simulator")
    ap.add_argument("--hours", type=float, default=30)
    ap.add_argument("--depth", type=float, default=100000)
    ap.add_argument("--price", type=float, default=100000)
    ap.add_argument("--start-off", type=float, default=0.0, help="start this far from the reference (0.2 = +20%%)")
    ap.add_argument("--styles", default=",".join(STYLE_ORDER))
    ap.add_argument("--view", type=float, default=-0.07, help="model prediction (fraction)")
    ap.add_argument("--view-at", action="append", default=[], metavar="HOUR:VIEW", help="change the prediction")
    ap.add_argument("--takers-per-min", type=float, default=0.5)
    ap.add_argument("--cross-min-s", type=float, default=20)
    ap.add_argument("--cross-max-s", type=float, default=30, help="netting-cross interval; 0 = off")
    ap.add_argument("--major-at", type=float, default=0)
    ap.add_argument("--major-to", type=float, default=1.0, help="new reference as a multiple of the old one")
    ap.add_argument("--glide-h", type=float, default=0, help="ease from the start price to the belief (half-life, h)")
    ap.add_argument("--swing-slow-pct", type=float, default=2.0)
    ap.add_argument("--swing-fast-pct", type=float, default=0.8)
    ap.add_argument("--swing-slow-half-min", type=float, default=240)
    ap.add_argument("--swing-fast-half-min", type=float, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args()
    if a.cross_min_s <= 0:
        a.cross_max_s = 0
    outs = [run(a, s, quiet=a.seeds > 1) for s in range(a.seed, a.seed + a.seeds)]
    if a.seeds > 1:
        def avg(k):
            return statistics.mean([o[k] for o in outs if k in o and not (k == "k_day_range_p50" and o[k] < 0)] or [-1.0])
        print(f"average of {a.seeds} seeds: desk-vs-desk {avg('mm_per_h'):.0f}/h, mark vs reference "
              f"{avg('mark_vs_ref'):+.2%} (belief {avg('belief'):+.2%}), D on both sides {avg('depth_ok'):.1%}, "
              f"largest 10-minute move {avg('worst10'):.2%}, daily range {avg('k_day_range_p50'):.1%}, "
              f"1-minute stdev {avg('k_1m_sd_bps'):.0f} bps, hourly straightness {avg('k_straight'):.2f}")
        for k in outs[0]["desks"]:
            mx = max(o["desks"][k][0] for o in outs)
            pnl = statistics.mean(o["desks"][k][2] for o in outs)
            print(f"    {STYLES[k].name}: max inventory {mx:.2f}xD, mean P&L {pnl:+.3f}xD")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
