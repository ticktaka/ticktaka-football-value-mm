"""Write a synthetic training set in the format fvmm.train expects, so the whole pipeline runs without real data.

  python examples/make_synthetic_data.py data/synthetic --players 300
  python -m fvmm.train data/synthetic out/synthetic

The numbers are invented. Valuations follow an age curve plus persistent momentum and noise, and article
pageviews drift up (down) ahead of a revaluation up (down), so both the value-only and the pageview features carry
some signal. Results on this data say nothing about real players.
"""
from __future__ import annotations

import argparse
import math
import random
from datetime import date, timedelta
from pathlib import Path

POSITIONS = ["Goalkeeper", "Centre-Back", "Left-Back", "Defensive Midfield", "Central Midfield",
             "Attacking Midfield", "Left Winger", "Centre-Forward"]
PV_START = date(2015, 7, 1)


def age_drift(age: float) -> float:
    """Expected yearly log change of value at a given age: rising until the mid-twenties, falling after 29."""
    return 0.35 * math.tanh((26.5 - age) / 3.0) - 0.05


def player(rng: random.Random, pid: str, end: date):
    bd = date(rng.randint(1988, 2006), rng.randint(1, 12), rng.randint(1, 28))
    d = date(rng.randint(2013, 2016), rng.randint(1, 12), rng.randint(1, 28))
    lv = math.log(rng.lognormvariate(math.log(2.5e7), 0.8))
    mom = 0.0
    hist = [(d, lv)]
    while True:
        gap = int(min(430, max(25, rng.gauss(150, 55))))
        nd = d + timedelta(days=gap)
        if nd > end:
            break
        age = (nd - bd).days / 365.25
        if age > 37:
            break
        mom = 0.55 * mom + rng.gauss(0, 0.10)
        lv += age_drift(age) * gap / 365 + mom + rng.gauss(0, 0.06)
        lv = max(lv, math.log(2e5))
        d = nd
        hist.append((d, lv))
    return bd, rng.choice(POSITIONS), hist


def rounded(v: float) -> int:
    step = 5e6 if v >= 5e7 else 1e6 if v >= 1e7 else 1e5
    return int(max(step, round(v / step) * step))


def main() -> int:
    ap = argparse.ArgumentParser(description="write a synthetic training set")
    ap.add_argument("out")
    ap.add_argument("--players", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--end", default="2026-12-01")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    end = date.fromisoformat(a.end)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    days = (end - PV_START).days + 1
    with open(out / "values.csv", "w", encoding="utf-8", newline="\n") as fv, \
            open(out / "players.csv", "w", encoding="utf-8", newline="\n") as fp, \
            open(out / "pageviews.csv", "w", encoding="utf-8", newline="\n") as fw:
        fv.write("player_id,date,value_eur\n")
        fp.write("player_id,birthday,position\n")
        fw.write("player_id,date,views\n")
        for i in range(a.players):
            pid = f"P{i + 1:04d}"
            bd, pos, hist = player(rng, pid, end)
            fp.write(f"{pid},{bd.isoformat()},{pos}\n")
            for d, lv in hist:
                fv.write(f"{pid},{d.isoformat()},{rounded(math.exp(lv))}\n")
            if rng.random() < 0.15:
                continue  # some players have no article
            base = 0.6 * hist[0][1] - 6.0 + rng.gauss(0, 0.5)
            k = 0
            x = 0.0
            for t in range(days):
                day = PV_START + timedelta(days=t)
                while k + 1 < len(hist) and hist[k + 1][0] <= day:
                    k += 1
                level = base + 0.6 * (hist[k][1] - hist[0][1])
                if k + 1 < len(hist):
                    d0, d1 = hist[k][0], hist[k + 1][0]
                    frac = (day - d0).days / max(1, (d1 - d0).days)
                    level += 1.2 * (hist[k + 1][1] - hist[k][1]) * frac  # attention moves ahead of the valuation
                x = 0.9 * x + rng.gauss(0, 0.15)
                spike = rng.expovariate(1.0) * 1.5 if rng.random() < 0.01 else 0.0
                views = int(math.exp(level + x + spike))
                if rng.random() < 0.995:
                    fw.write(f"{pid},{day.isoformat()},{views}\n")
    print(f"wrote {a.players} players to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
