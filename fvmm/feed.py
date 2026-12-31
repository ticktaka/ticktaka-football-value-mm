"""How a maker consumes the hourly predictions file written by fvmm.predict.

The file looks like {"computed_at": <unix seconds>, "tickers": {"SYMBOL": {"m": ..., "value": ..., "el": ...}}},
where m is the predicted log change to the next valuation, value the valuation (EUR) the prediction was based on,
and el the days since that valuation was published.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable, Optional, Tuple


class FairFeed:
    """Reads the predictions file (checks for a new version at most every check_s seconds) and returns, per symbol,
    the prediction m to use, or None with the reason. A prediction is not used (the belief falls back to the
    reference price) when:
    - the file or the symbol is missing;
    - the valuation it was based on does not match the current reference price (a new valuation was just
      published; wait for the next prediction);
    - it is stale: after stale_h hours without a new file it fades linearly to 0 over fade_h hours.
    During the first ramp_d days after a valuation the prediction ramps from 0 to full: the model was trained on
    days >= 7 after an update only, and right after a revaluation the price should stay close to it. m is capped at
    +-cap_pct. price_unit_eur converts the venue's price unit to EUR (1000 when prices are quoted in kEUR)."""

    def __init__(self, path: Path, cap_pct: float = 8.0, stale_h: float = 36.0, fade_h: float = 12.0,
                 ramp_d: float = 7.0, price_unit_eur: float = 1000.0, check_s: float = 60.0,
                 clock: Callable[[], float] = time.time):
        self.path, self.cap_pct, self.stale_h, self.fade_h = Path(path), cap_pct, stale_h, fade_h
        self.ramp_d, self.price_unit_eur, self.check_s, self.clock = ramp_d, price_unit_eur, check_s, clock
        self.doc: dict = {}
        self.mtime: Optional[float] = None
        self.next_check = float("-inf")
        self.err = "not read yet"

    def load(self) -> None:
        now = self.clock()
        if now < self.next_check:
            return
        self.next_check = now + self.check_s
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            self.doc, self.mtime, self.err = {}, None, f"no file {self.path.name}"
            return
        if mtime == self.mtime:
            return
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            self.err = f"cannot read {self.path.name}: {e}"  # keep the last good version
            return
        if isinstance(doc, dict) and isinstance(doc.get("tickers"), dict):
            self.doc, self.mtime, self.err = doc, mtime, ""

    def age_h(self) -> Optional[float]:
        at = self.doc.get("computed_at")
        return (self.clock() - float(at)) / 3600 if at else None

    def view(self, symbol: str, reference: Optional[float]) -> Tuple[Optional[float], str]:
        """(m, reason). reason is non-empty when m is None."""
        self.load()
        row = (self.doc.get("tickers") or {}).get(symbol)
        if not isinstance(row, dict) or row.get("m") is None:
            return None, self.err or "symbol not in the predictions"
        age = self.age_h()
        if age is None or age > self.stale_h + self.fade_h:
            return None, f"predictions are {age or 0:.0f} h old"
        value = row.get("value")
        if not reference or not value or abs(float(value) / self.price_unit_eur / reference - 1) > 0.005:
            return None, "the prediction was made for another valuation; waiting for the next one"
        cap = self.cap_pct / 100
        m = math.log1p(max(-cap, min(cap, math.expm1(float(row["m"])))))
        if age > self.stale_h:
            m *= max(0.0, 1 - (age - self.stale_h) / max(self.fade_h, 1e-9))
        el = row.get("el")
        if el is not None and self.ramp_d > 0:
            m *= min(1.0, max(0.0, (float(el) + age / 24) / self.ramp_d))
        return m, ""
