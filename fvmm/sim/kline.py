"""Shape statistics of 1-minute candles built from simulated trades."""
from __future__ import annotations

import math
import statistics
from typing import Dict, List, Tuple


def kline_stats(trades: List[Tuple[float, float]]) -> Dict[str, float]:
    """1-minute closes (a minute without trades repeats the previous close), summarized per hour:
    - k_straight: |net hourly move| / sum of |1-minute moves| (1 = a straight line, a random walk is low);
    - k_same: share of 1-minute candles moving in the same direction as their hour (about 50% for a random walk);
    - k_run: longest run of same-direction candles within an hour;
    - k_day_range_p50: median daily high / low - 1; k_max10m: largest 10-minute move;
    - k_4h: straightness of 4-hour blocks (a random walk is about 0.06); k_1m_sd_bps: stdev of 1-minute moves."""
    closes: Dict[int, float] = {}
    for ts, px in trades:
        closes[int(ts // 60)] = px
    if len(closes) < 62:
        return {"k_hours": 0}
    ps: List[float] = []
    last = 0.0
    for k in range(min(closes), max(closes) + 1):
        last = closes.get(k, last)
        ps.append(last)
    r = [math.log(b / a) for a, b in zip(ps, ps[1:])]
    eff, same, runs = [], [], []
    for i in range(0, len(r) - 59, 60):
        h = r[i:i + 60]
        net = sum(h)
        eff.append(abs(net) / (sum(abs(x) for x in h) or 1e-12))
        nz = [x for x in h if x != 0]
        if nz:
            same.append(sum(1 for x in nz if (x > 0) == (net > 0)) / len(nz))
            best = cur = 1
            for a, b in zip(nz, nz[1:]):
                cur = cur + 1 if (a > 0) == (b > 0) else 1
                best = max(best, cur)
            runs.append(best)
    eff4 = []
    for i in range(0, len(r) - 239, 240):
        h = r[i:i + 240]
        eff4.append(abs(sum(h)) / (sum(abs(x) for x in h) or 1e-12))
    days = sorted(max(ps[d:d + 1440]) / min(ps[d:d + 1440]) - 1 for d in range(0, len(ps) - 1439, 1440))
    m10 = max(abs(math.log(ps[i + 10] / ps[i])) for i in range(len(ps) - 10))
    return {"k_hours": len(eff), "k_straight": sum(eff) / len(eff), "k_same": sum(same) / max(1, len(same)),
            "k_run": sum(runs) / max(1, len(runs)), "k_day_range_p50": days[len(days) // 2] if days else -1.0,
            "k_max10m": math.expm1(m10), "k_4h": eff4, "k_1m_sd_bps": statistics.pstdev(r) * 1e4}


def print_kline_stats(out: Dict[str, float]) -> None:
    if not out.get("k_hours"):
        print("  candles: less than an hour of trades, skipped")
        return
    print(f"  1-minute candles ({out['k_hours']:.0f} h): hourly straightness {out['k_straight']:.2f}, "
          f"same direction as the hour {out['k_same']:.0%}, longest run {out['k_run']:.1f}, "
          + (f"median daily range {out['k_day_range_p50']:.1%}, " if out["k_day_range_p50"] >= 0 else "")
          + f"largest 10-minute move {out['k_max10m']:.1%}, 1-minute stdev {out['k_1m_sd_bps']:.0f} bps")
    e4 = sorted(out.get("k_4h") or [])
    if e4:
        print(f"  4-hour straightness ({len(e4)} blocks): median {e4[len(e4) // 2]:.2f}, max {e4[-1]:.2f}, "
              f"above 0.5: {sum(x > 0.5 for x in e4)} (a random walk is about 0.06)")
