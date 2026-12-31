"""Train the fair-value model on your own data and evaluate it walk-forward. Needs numpy, pandas and xgboost
(pip install "fvmm[train]"); running the trained model does not.

  python -m fvmm.train DATA_DIR OUT_DIR [--first-year 2019] [--min-value 1e7]

DATA_DIR contains (see docs/methods.md, "Training data"):
  values.csv     player_id,date,value_eur        every published valuation (date YYYY-MM-DD)
  players.csv    player_id,birthday,position     position: G/D/M/F or words such as Goalkeeper, Centre-Back
  pageviews.csv  player_id,date,views            optional: daily English Wikipedia views of the player's article
OUT_DIR receives model_base.json (value-only), model_news.json (with pageviews, if given) and eval.txt.

Samples: every interval between two consecutive valuations of a player worth at least --min-value, 20-430 days
long, age 15-42. Inside each interval, "today" is day 7, 21, 35, ... after the first valuation; the inputs are
computed from what was known that day (fvmm.features) and the target is the log change at the end of the interval.
Each day of an interval gets weight 1 / (number of days sampled), so every interval weighs 1 in total.
Walk-forward: for each test year, train only on intervals that ended before 1 January of that year.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import date, timedelta
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import xgboost as xgb
except ImportError as exc:  # pragma: no cover
    sys.exit(f"fvmm.train needs numpy, pandas and xgboost (pip install 'fvmm[train]'): {exc}")

from .features import BASE, NEWS, features, position_letter
from .trees import Trees

PARAMS = dict(n_estimators=350, learning_rate=.04, max_depth=4, subsample=.8, colsample_bytree=.5, min_child_weight=30,
              reg_lambda=5, tree_method="hist", n_jobs=8)
STEP, FIRST = 14, 7


class Report:
    def __init__(self, path: Path):
        self.fh = open(path, "w", encoding="utf-8", newline="\n")

    def __call__(self, *a) -> None:
        text = " ".join(str(x) for x in a)
        print(text, flush=True)
        self.fh.write(text + "\n")
        self.fh.flush()


def load(data: Path, say):
    v = pd.read_csv(data / "values.csv", dtype={"player_id": str})
    v = v[v.value_eur > 0].copy()
    v["d"] = pd.to_datetime(v.date).dt.date
    v = v.sort_values(["player_id", "d"]).drop_duplicates(["player_id", "d"], keep="last")
    pl = pd.read_csv(data / "players.csv", dtype={"player_id": str, "birthday": str, "position": str},
                     keep_default_na=False)
    bd_of, pos_of = {}, {}
    for pid, b, pos in zip(pl.player_id, pl.birthday, pl.position):
        try:
            bd_of[pid] = pd.Timestamp(b).date()
        except (ValueError, TypeError):
            pass
        pos_of[pid] = pos
    pv_of, origin = {}, None
    pv_path = data / "pageviews.csv"
    if pv_path.exists():
        pv = pd.read_csv(pv_path, dtype={"player_id": str})
        pv["d"] = pd.to_datetime(pv.date)
        origin = pv.d.min().date()
        n = (pv.d.max().date() - origin).days + 1
        for pid, g in pv.groupby("player_id"):
            arr = np.full(n, np.nan)
            arr[(g.d.dt.date - origin).map(lambda x: x.days).to_numpy()] = g.views.to_numpy(dtype=float)
            pv_of[pid] = arr
        say(f"pageviews: {len(pv_of)} players, {origin} .. {origin + timedelta(days=n - 1)}")
    groups = {k: list(zip(g.d, g.value_eur.astype(float))) for k, g in v.groupby("player_id")}
    say(f"valuations: {len(v)} rows, {len(groups)} players, latest {max(v.d)}")
    return groups, bd_of, pos_of, pv_of, origin


def samples(groups, bd_of, pos_of, pv_of, origin, min_value: float, since: date) -> "pd.DataFrame":
    rows = []
    for pid, hist in groups.items():
        bd = bd_of.get(pid)
        if bd is None or len(hist) < 2:
            continue
        arr = pv_of.get(pid)
        pv = None if arr is None else [None if x != x else float(x) for x in arr]
        pos = position_letter(pos_of.get(pid, ""))
        for k in range(len(hist) - 1):
            d0, v0 = hist[k]
            d1, v1 = hist[k + 1]
            hd = (d1 - d0).days
            age = (d0 - bd).days / 365.25
            if v0 < min_value or not 20 <= hd <= 430 or not 15 <= age <= 42 or d0 < since:
                continue
            cuts = list(range(FIRST, hd, STEP))
            if not cuts:
                continue
            y = math.log(v1 / v0)
            for c in cuts:
                asof = d0 + timedelta(days=c)
                f = features(asof, hist, bd, pos, pv, origin if pv is not None else None)
                f.update(id=pid, d0=d0, d1=d1, day=asof, y=y, v=v0, w=1 / len(cuts))
                rows.append(f)
    o = pd.DataFrame(rows)
    for c in ("d0", "d1", "day"):
        o[c] = pd.to_datetime(o[c])
    for c in BASE + NEWS:
        if c not in o:
            o[c] = np.nan
        o[c] = o[c].astype(float)
    return o


def fit(tr, cols, seed=1):
    return xgb.XGBRegressor(random_state=seed, **PARAMS).fit(tr[cols], tr.y, sample_weight=tr.w)


def score(x, k):
    """[% less absolute error than "no change", R^2, % direction right among intervals that changed, Pearson r]."""
    e = (x.y - x[k]).abs() * x.w
    less = 100 * (1 - e.sum() / (x.y.abs() * x.w).sum())
    r2 = 1 - ((x.y - x[k]) ** 2 * x.w).sum() / (x.y ** 2 * x.w).sum()
    ch = x.y != 0
    hit = 100 * (x.w * (np.sign(x[k]) == np.sign(x.y)))[ch].sum() / max(x.w[ch].sum(), 1e-12)
    r = float(np.corrcoef(x[k], x.y)[0, 1]) if x[k].std() > 0 else 0.0
    return [round(less, 1), round(r2, 3), round(hit, 1), round(r, 3)]


def main() -> int:
    ap = argparse.ArgumentParser(description="train and evaluate the fair-value model")
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--first-year", type=int, default=2019, help="first walk-forward test year")
    ap.add_argument("--min-value", type=float, default=1e7, help="only intervals starting at this value or more (EUR)")
    ap.add_argument("--since", default="1900-01-01", help="only intervals starting on or after this date (default: all)")
    ap.add_argument("--big", type=float, default=5e7, help="also report players worth at least this much")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    say = Report(out / "eval.txt")
    groups, bd_of, pos_of, pv_of, origin = load(Path(a.data), say)
    o = samples(groups, bd_of, pos_of, pv_of, origin, a.min_value, pd.Timestamp(a.since).date())
    if o.empty:
        say("no samples: check the data and --min-value")
        return 2
    say(f"samples: {o.groupby(['id', 'd0']).ngroups} intervals, {len(o)} days, {o.id.nunique()} players; "
        f"with pageview features {o.n_pre.notna().mean():.0%}; {time.time() - t0:.0f} s")
    sets = {"base": BASE}
    if pv_of:
        sets["base+news"] = BASE + NEWS

    parts = []
    last_year = int(o["day"].dt.year.max())
    for yr in range(a.first_year, last_year + 1):
        start = pd.Timestamp(f"{yr}-01-01")
        te = o[(o["day"] >= start) & (o["day"] < start + pd.DateOffset(years=1))].copy()
        tr = o[o.d1 < start]
        if te.empty or len(tr) < 1000:
            continue
        for k, cols in sets.items():
            te[k] = fit(tr, cols).predict(te[cols])
        te["yr"] = yr
        parts.append(te)
        say(f"  {yr}: train {len(tr)}, test {len(te)}, {time.time() - t0:.0f} s")
    if parts:
        r = pd.concat(parts)
        r["no change"] = 0.0
        keys = ["no change"] + list(sets)

        def table(x, title):
            say(f"\n[{title}] intervals {x.groupby(['id', 'd0']).ngroups}, days {len(x)}")
            say(pd.DataFrame([[k] + score(x, k) for k in keys],
                             columns=["model", "less error %", "R2", "direction %", "pearson"]).to_string(index=False))

        recent = max(a.first_year, last_year - 2)
        table(r, f">= {a.min_value:,.0f} since {a.first_year}")
        table(r[r.yr >= recent], f">= {a.min_value:,.0f} since {recent}")
        table(r[r.v >= a.big], f">= {a.big:,.0f} since {a.first_year}")
        table(r[(r.v >= a.big) & (r.yr >= recent)], f">= {a.big:,.0f} since {recent}")
        best = keys[-1]
        say(f"\nby days since the last valuation ({best}): less error % / direction %")
        r["elb"] = pd.cut(r.el, [0, 30, 60, 120, 240, 999], labels=["<30", "30-60", "60-120", "120-240", "240+"])
        for b, x in r.groupby("elb", observed=True):
            s = score(x, best)
            say(f"  {b:8s} days {len(x):7d}  {s[0]:5.1f} / {s[2]:4.1f}")
        say(f"\nshrinkage (center = reference x e^(k x prediction)), less error % by k ({best}):")
        for kk in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0):
            err = (r.w * (r.y - kk * r[best]).abs()).sum() / (r.w * r.y.abs()).sum()
            z = r[r.v >= a.big]
            err2 = (z.w * (z.y - kk * z[best]).abs()).sum() / max((z.w * z.y.abs()).sum(), 1e-12)
            say(f"  k={kk:.2f}  all {100 * (1 - err):5.1f}%   >= big {100 * (1 - err2):5.1f}%")
        z = r[r.yr >= recent]
        say("\nsize of the predictions (quantiles since %d): " % recent
            + "  ".join(f"{q:.0%}:{np.expm1(np.quantile(z[best], q)):+.1%}" for q in (.01, .05, .25, .5, .75, .95, .99)))

    rng = np.random.default_rng(7)
    data_end = str(max(max(d for d, _ in h) for h in groups.values()))
    for name, cols in (("news", BASE + NEWS), ("base", BASE)):
        if name == "news" and not pv_of:
            continue
        m = fit(o, cols)
        path = out / f"model_{name}.json"
        m.get_booster().save_model(str(path))
        js = json.loads(path.read_text(encoding="utf-8"))
        js["fvmm"] = {"features": cols, "trained": str(date.today()), "data_end": data_end, "rows": len(o),
                      "target": "ln(next valuation / current valuation)"}
        path.write_text(json.dumps(js), encoding="utf-8")
        t = Trees(str(path))
        smp = o.iloc[rng.choice(len(o), min(3000, len(o)), replace=False)]
        ref = m.predict(smp[cols])
        mine = np.array([t.predict({c: (None if pd.isna(v) else v) for c, v in zip(cols, row)})
                         for row in smp[cols].itertuples(index=False)])
        say(f"\nmodel {name}: {path.name} {path.stat().st_size // 1024} KB, largest difference pure Python vs xgboost "
            f"{np.abs(ref - mine).max():.2e}")
        s = pd.Series(m.get_booster().get_score(importance_type="total_gain"))
        say("  top 10 by gain (%):", (100 * s / s.sum()).sort_values(ascending=False).head(10).round(1).to_dict())
    say(f"\n{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
