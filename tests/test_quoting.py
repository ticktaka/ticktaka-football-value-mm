import math
import random
from decimal import Decimal

from fvmm.quoting import (BUY, SELL, STYLES, FairCenter, Own, Params, decide, make_shape, passive_price, quote_center,
                          side_limits, side_plan, slot_price)

TICK, STEP, MINQ, MAXQ = Decimal(1), Decimal("0.0001"), Decimal("0.0001"), Decimal(10 ** 6)


def test_make_shape_respects_ranges():
    p, rng = Params(), random.Random(1)
    for _ in range(200):
        s = make_shape(p, rng)
        assert p.levels_min <= s.levels <= p.levels_max
        assert s.mults[0] >= p.first_mult - 1e-9
        assert all(m >= p.tail_floor - 1e-9 for m in s.mults[1:])


def test_quote_center_leans_against_inventory():
    assert quote_center(100.0, +500, 1000, 2500, 60) < 100.0
    assert quote_center(100.0, -500, 1000, 2500, 60) > 100.0
    # proportional up to the hard limit, then flat
    assert math.isclose(quote_center(100.0, 2500, 1000, 2500, 60), quote_center(100.0, 9999, 1000, 2500, 60))


def test_side_limits_and_plan():
    assert side_limits(3000, 2500) == (BUY, None)
    assert side_limits(-3000, 2500) == (SELL, None)
    assert side_limits(1900, 2500) == (None, BUY)
    assert side_limits(100, 2500) == (None, None)
    # two of three styles long at their hard limit: one of them must keep bidding (wider)
    plans, boost = side_plan([(1.0, 3000, 2500), (1.0, 2600, 2500), (1.0, 0, 2500)])
    pulled = [p for p, _ in plans if p == BUY]
    assert len(pulled) == 1 and boost[BUY] <= 2.0


def test_passive_price_never_crosses():
    own = [Own("1", 0, SELL, Decimal(101), Decimal(1), 0, 0.0)]
    price, blockers = passive_price(BUY, Decimal(101), own, [], [], TICK)
    assert price is None and blockers == own  # would touch our own ask: cancel it first
    price, blockers = passive_price(BUY, Decimal(105), [], [], [(Decimal(103), Decimal(1))], TICK)
    assert price == Decimal(102) and not blockers  # someone else's ask at 103: rest just behind it


def test_decide_builds_a_two_sided_ladder_without_crossing():
    p, rng = Params(), random.Random(2)
    shapes = {BUY: make_shape(p, rng), SELL: make_shape(p, rng)}
    own, depth, qc = [], 10000.0, 50000.0
    for i in range(60):
        st = decide(float(i), qc, depth, own, [], [], TICK, STEP, MINQ, MAXQ, p, rng, shapes)
        for o in st.cancel_first + st.cancel_after:
            own.remove(o)
        if st.place:
            pl = st.place
            assert (pl.price < Decimal(qc)) if pl.side == BUY else (pl.price > Decimal(qc))
            own.append(Own(str(i), 0, pl.side, pl.price, pl.qty, pl.slot, float(i)))
    bids = [o for o in own if o.side == BUY]
    asks = [o for o in own if o.side == SELL]
    assert max(o.price for o in bids) < min(o.price for o in asks)
    assert sum(float(o.notional) for o in bids) >= depth and sum(float(o.notional) for o in asks) >= depth


def test_slot_price_rounds_outward():
    p = Params(half_spread_bps=10, level_gap_bps=10)
    assert slot_price(10000.5, BUY, 0, TICK, p) == Decimal(9990)
    assert slot_price(10000.5, SELL, 0, TICK, p) == Decimal(10011)


def test_fair_center_reaches_belief_under_speed_cap():
    p, rng = Params(), random.Random(3)
    style = STYLES["fast"]
    cap = math.log1p(0.10) / 600
    c = FairCenter(100.0, 100.0, p, rng, cap, 600, style)
    c.set_view(math.log(1.2))
    lo = hi = c.lp
    hist = [(0.0, c.lp)]
    for _ in range(4 * 3600):
        c.step(1.0, c.price)  # mark follows the center
        hist.append((c.t, c.lp))
    for i, (t, x) in enumerate(hist):
        window = [y for s, y in hist[i:i + 601]]
        assert max(window) - min(window) <= cap * 600 + 1e-9
    assert abs(c.belief - c.lp) < 0.01


def test_lead_limit_waits_for_the_mark():
    p, rng = Params(lead_pct=3.0), random.Random(4)
    c = FairCenter(100.0, 100.0, p, rng, 1.0, 600, STYLES["fast"])
    c.set_view(math.log(1.3))
    for _ in range(3600):
        c.step(1.0, 100.0)  # the mark does not move
    assert c.price <= 103.0 + 1e-6 and c.waiting
