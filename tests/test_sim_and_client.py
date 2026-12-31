import argparse

from fvmm.live.client import canonical, java_str, sign
from fvmm.sim import multi, stress
from fvmm.sim.walk import WalkParams


def test_stress_constraints_hold():
    out = stress.run(3, 100000, 180000, 180000, 1, WalkParams(), 2.0, 2.0, quiet=True)
    assert not stress.broken(out)
    out = stress.run(3, 100000, 180000, 180000, 2, WalkParams(), 2.0, 2.0, major_at=1, major_to=200000,
                     center_kind="fair", quiet=True)
    assert not stress.broken(out) and out["converge_min"] > 0


def test_multi_runs_and_keeps_depth():
    a = argparse.Namespace(hours=1.5, depth=100000, price=100000, start_off=0.0, styles="anchor,model,fast",
                           view=-0.05, view_at=[], takers_per_min=0.5, cross_min_s=20, cross_max_s=30, major_at=0,
                           major_to=1.0, glide_h=0, swing_slow_pct=2.0, swing_fast_pct=0.8, swing_slow_half_min=240,
                           swing_fast_half_min=10)
    out = multi.run(a, 1, quiet=True)
    assert out["depth_ok"] > 0.9 and set(out["desks"]) == {"anchor", "model", "fast"}


def test_signature_canonical_string_matches_the_documented_example():
    body = {"clientOrderId": "mm-001", "symbol": "YOUR_SYMBOL", "side": "BUY", "type": "LIMIT",
            "timeInForce": "GTC", "price": "100.00", "quantity": "10.000", "leverage": 10}
    query = {"timestamp": "1791676800000", "recvWindow": "5000"}
    assert canonical(query, body) == ("clientOrderId=mm-001&leverage=10&price=100.00&quantity=10.000&recvWindow=5000"
                                      "&side=BUY&symbol=YOUR_SYMBOL&timeInForce=GTC&timestamp=1791676800000&type=LIMIT")
    assert len(sign("secret", query, body)) == 64


def test_java_str():
    assert java_str(True) == "true"
    assert java_str([{"a": 1, "b": "x"}]) == "[{a=1, b=x}]"
