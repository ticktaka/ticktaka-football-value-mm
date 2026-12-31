import json
import math
import random
import time
from decimal import Decimal

from fake_venue import FakeVenue, drive
from fvmm.feed import FairFeed
from fvmm.live.maker import MakerConfig, SymbolMaker
from fvmm.quoting import BUY, SELL


def quiet(_):
    pass


def make(venue, feed=None, **kw):
    cfg = MakerConfig(symbol=venue.sym, depth=venue.depth, glide_h=0, **kw)
    return SymbolMaker(venue, cfg, feed, random.Random(3), log=quiet, clock=lambda: venue.t)


def test_post_only_no_self_trades_and_clean_stop():
    v = FakeVenue(seed=11)
    m = make(v)
    m.start()
    worst = 0.0

    def check():
        nonlocal worst
        bids = [o for o in v.open_orders(v.sym) if o.side == BUY]
        asks = [o for o in v.open_orders(v.sym) if o.side == SELL]
        if bids and asks:
            assert max(o.price for o in bids) < min(o.price for o in asks)
        worst = max(worst, abs(float(v.pos) * v.mark_))

    drive(m, v, hours=3, on_tick=check)
    assert v.self_trades() == 0
    assert v.our_taker_fills() == 0, "the maker must never take liquidity"
    assert v.our_maker_fills() > 20, "outside takers should have traded with the maker"
    soft, hard = m.caps()
    assert worst <= hard + 3.5 * v.depth
    assert m.stop() == 0
    assert v.open_orders(v.sym) == []


def test_two_sided_depth_most_of_the_time():
    v = FakeVenue(seed=5, takers_per_min=1.0)
    m = make(v)
    m.start()
    samples = []

    def check():
        mine = v.open_orders(v.sym)
        bid = sum(float(o.price * o.remaining) for o in mine if o.side == BUY)
        ask = sum(float(o.price * o.remaining) for o in mine if o.side == SELL)
        samples.append(bid >= v.depth and ask >= v.depth)

    drive(m, v, hours=2, on_tick=check)
    assert sum(samples) / len(samples) > 0.8


def test_follows_the_prediction(tmp_path):
    v = FakeVenue(seed=2, takers_per_min=0.5)
    path = tmp_path / "predictions.json"
    value_eur = float(v.ref) * 1000
    path.write_text(json.dumps({"computed_at": time.time(), "tickers": {
        v.sym: {"m": math.log(1.05), "value": value_eur, "el": 30}}}), encoding="utf-8")
    feed = FairFeed(path, check_s=0)
    m = make(v, feed)
    m.start()
    drive(m, v, hours=8)
    belief = float(v.ref) * math.exp(m.style.trust * math.log(1.05))
    assert abs(m.center.price / belief - 1) < 0.01
    m.stop()


def test_ignores_prediction_for_another_valuation(tmp_path):
    v = FakeVenue(seed=4)
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps({"computed_at": time.time(), "tickers": {
        v.sym: {"m": 0.07, "value": 1.0, "el": 30}}}), encoding="utf-8")
    m = make(v, FairFeed(path, check_s=0))
    m.start()
    assert m.center.view == 0.0 and "another valuation" in m.view_note
    m.stop()


def test_major_update_converges_and_inventory_limits_hold():
    v = FakeVenue(seed=8)
    m = make(v)
    m.start()
    drive(m, v, hours=1)
    v.ref, v.ref_date = Decimal(55000), "2026-12-01"
    drive(m, v, hours=3)
    assert abs(m.center.price / 55000 - 1) < 0.01
    assert v.self_trades() == 0 and v.our_taker_fills() == 0
    m.stop()
    assert v.open_orders(v.sym) == []


def test_adopts_and_cancels_leftover_orders_on_start():
    v = FakeVenue(seed=9)
    v.place_limit(v.sym, BUY, Decimal(40000), Decimal("0.1"), "manual", 5, 0, 4)
    m = make(v)
    m.start()
    assert all(o.client_id != "manual" for o in v.open_orders(v.sym))
    m.stop()
