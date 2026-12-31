"""Model inputs of the fair-value model: what will the next published valuation of a player be?

Target: y = ln(next published value / current published value).
Inputs use only what is observable on the day of the prediction (`asof`):
- the player's published value history (only the last three years are used for history-based features);
- birthday and position;
- optionally, daily English Wikipedia pageviews of the player's article (Wikimedia's public API, CC0).
Training (fvmm.train) and live prediction (fvmm.predict) call the same `features` function, so both sides compute
exactly the same numbers. Standard library only.

Base features (BASE)
  age     age in years on asof
  lv      ln(current value)
  dl1-3   log change of the last three updates (dl1 = the latest update itself)
  gap     days between the last two updates
  n3      number of updates in the three years before the last update
  pk3     lv - ln(highest value in those three years) (<= 0: how far below the recent peak)
  mon     calendar month of the last update
  el      days since the last update
  amon    calendar month of asof
  pG pD pM pF  position one-hot (goalkeeper, defender, midfielder, forward)
News features (NEWS), from pageviews; "usual" = the year up to the last update, "since" = after it up to yesterday
  n_pre        ln(1 + usual daily views)
  n_attn       n_pre - lv (attention relative to value)
  n_prev30     last 30 days before the update vs usual
  n_ratio      since vs usual
  n_last30     the last 30 days vs usual
  n_lastwk     the last 7 days vs the usual median
  n_trend      second half of "since" vs the first half
  n_spike      highest 7-day average since the update vs the usual median
  n_spkdays    share of days since the update above 3x the usual median
  n_attn_post  ln(1 + views since) - lv
  n_spkage     how long ago (as a fraction of "since") the highest 7-day average was
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

BASE = ["age", "lv", "dl1", "dl2", "dl3", "gap", "n3", "pk3", "mon", "el", "amon", "pG", "pD", "pM", "pF"]
NEWS = ["n_pre", "n_attn", "n_prev30", "n_ratio", "n_last30", "n_lastwk", "n_trend", "n_spike", "n_spkdays",
        "n_attn_post", "n_spkage"]
LOOKBACK_D = 1095  # history-based features look back three years
PRE_D = 365        # "usual" pageviews: the year up to the last update
MIN_PRE = 90       # at least 90 days with data in that year
MIN_POST = 10      # at least 10 days with data since the last update

History = Sequence[Tuple[date, float]]  # (update date, value), ascending by date


def last_update(hist: History, asof: date) -> int:
    """Index of the last update strictly before asof; -1 if none."""
    k = -1
    for i, (d, _) in enumerate(hist):
        if d < asof:
            k = i
        else:
            break
    return k


def position_letter(pos: str) -> str:
    """G / D / M / F from a position string ('Goalkeeper', 'Centre-Back', 'Defender', 'midfield', 'Attack', ...)."""
    p = (pos or "").strip().upper()
    if not p:
        return ""
    for word, letter in (("MID", "M"), ("GOAL", "G"), ("KEEP", "G"), ("BACK", "D"), ("DEF", "D"), ("WING", "F"),
                         ("FORW", "F"), ("STRIK", "F"), ("ATT", "F")):
        if word in p:
            return letter
    return p[:1] if p[:1] in "GDMF" else ""


def base_features(asof: date, hist: History, birthday: Optional[date], pos: str) -> Optional[Dict[str, Optional[float]]]:
    """Value history, age, position, days since the last update. None if there is no update before asof."""
    k = last_update(hist, asof)
    if k < 0:
        return None
    d0, v0 = hist[k]
    if v0 <= 0:
        return None
    lv = math.log(v0)
    lvs = [math.log(v) if v > 0 else None for _, v in hist[: k + 1]]

    def dl(i: int) -> Optional[float]:
        a, b = k - i + 1, k - i
        if b < 0 or lvs[a] is None or lvs[b] is None:
            return None
        return lvs[a] - lvs[b]

    recent = [lvs[i] for i in range(k + 1) if lvs[i] is not None and (d0 - hist[i][0]).days < LOOKBACK_D]
    f: Dict[str, Optional[float]] = {
        "age": (asof - birthday).days / 365.25 if birthday else None,
        "lv": lv, "dl1": dl(1), "dl2": dl(2), "dl3": dl(3),
        "gap": float((d0 - hist[k - 1][0]).days) if k >= 1 else None,
        "n3": float(len(recent)), "pk3": lv - max(recent),
        "mon": float(d0.month), "el": float((asof - d0).days), "amon": float(asof.month),
    }
    letter = position_letter(pos)
    for key, want in (("pG", "G"), ("pD", "D"), ("pM", "M"), ("pF", "F")):
        f[key] = 1.0 if letter == want else 0.0
    return f


def _mean(x: Sequence[float]) -> float:
    return sum(x) / len(x)


def _median(x: Sequence[float]) -> float:
    s = sorted(x)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _days(pv: Sequence[Optional[float]], lo: int, hi: int) -> List[float]:
    lo, hi = max(lo, 0), min(max(hi, 0), len(pv))
    return [x for x in pv[lo:hi] if x is not None and x == x]


def news_features(asof: date, d0: date, lv: float, pv: Optional[Sequence[Optional[float]]],
                  origin: Optional[date]) -> Dict[str, Optional[float]]:
    """Pageview features. pv[i] is the view count of day origin + i (None = no data). "Usual" is the year up to and
    including the last update d0; "since" is from the day after d0 to the day before asof (asof's own count is not
    published yet)."""
    f: Dict[str, Optional[float]] = {k: None for k in NEWS}
    if pv is None or origin is None:
        return f
    a, b = (d0 - origin).days, (asof - origin).days
    pre = _days(pv, a - PRE_D + 1, a + 1)
    if len(pre) < MIN_PRE:
        return f
    mp = _mean(pre)
    md = _median(pre) + 1
    f["n_pre"] = math.log1p(mp)
    f["n_attn"] = math.log1p(mp) - lv
    p30 = _days(pv, a - 29, a + 1)
    f["n_prev30"] = math.log1p(_mean(p30)) - math.log1p(mp) if len(p30) >= 10 else None
    q = _days(pv, a + 1, b)
    if len(q) < MIN_POST:
        return f
    mq = _mean(q)
    f["n_ratio"] = math.log1p(mq) - math.log1p(mp)
    f["n_last30"] = math.log1p(_mean(q[-30:])) - math.log1p(mp)
    f["n_lastwk"] = math.log(_mean(q[-7:]) + 1) - math.log(md)
    h = len(q) // 2
    f["n_trend"] = math.log1p(_mean(q[h:])) - math.log1p(_mean(q[:h])) if h >= 3 else None
    if len(q) >= 7:
        s = sum(q[:7])
        c = [s / 7]
        for i in range(7, len(q)):
            s += q[i] - q[i - 7]
            c.append(s / 7)
    else:
        c = list(q)
    top = max(c)
    f["n_spike"] = math.log(top + 1) - math.log(md)
    f["n_spkdays"] = sum(1 for x in q if x > 3 * md) / len(q)
    f["n_attn_post"] = math.log1p(mq) - lv
    f["n_spkage"] = (len(q) - 1 - c.index(top)) / len(q) if len(q) >= 7 else None
    return f


def features(asof: date, hist: History, birthday: Optional[date], pos: str,
             pv: Optional[Sequence[Optional[float]]] = None, origin: Optional[date] = None
             ) -> Optional[Dict[str, Optional[float]]]:
    f = base_features(asof, hist, birthday, pos)
    if f is None:
        return None
    d0 = hist[last_update(hist, asof)][0]
    f.update(news_features(asof, d0, f["lv"], pv, origin))
    return f


def parse_day(text: str) -> date:
    """YYYYMMDD or YYYY-MM-DD."""
    t = text.strip().replace("-", "")
    return date(int(t[:4]), int(t[4:6]), int(t[6:8]))


def day_range(start: date, end: date) -> List[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]
