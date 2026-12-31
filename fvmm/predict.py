"""Compute the fair-value prediction of every listed symbol and write the predictions file a maker reads.

  python -m fvmm.predict --models models/ --titles titles.json --out predictions.json \\
      --user-agent "my-research-bot/0.1 (contact: you@example.org)"

Run it once an hour (cron, a systemd timer, ...). Standard library only. It reads:
- the symbol list GET /api/v1/symbols (ACTIVE symbols only);
- each player's published value history GET /api/v1/public/player-value-updates?ticker= and birthday and position
  GET /api/v1/public/player-profile?ticker=, from the venue given by --base (the default is the public API of
  tick-taka.com, the venue the adapter in fvmm.live was written for; any API returning the same shapes works);
- daily English Wikipedia pageviews (Wikimedia REST API, CC0) for the article named in --titles, cached in --cache so
  each run only fetches the missing days. Wikimedia asks automated clients to send a User-Agent with contact details.
Symbols without an article or without enough pageview data use the value-only model. One failing symbol does not
stop the others; if no symbol can be computed, the file is not written (makers then fade back to the reference).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .features import PRE_D, features, last_update, parse_day
from .trees import Trees

DEFAULT_BASE = "https://www.tick-taka.com"
DEFAULT_UA = "fvmm/0.1 (research client; pass --user-agent with your contact details)"
PV_URL = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
          "{title}/daily/{start}/{end}")


class Http:
    def __init__(self, user_agent: str, timeout: float = 20.0, tries: int = 3):
        self.ua, self.timeout, self.tries = user_agent, timeout, tries

    def get_json(self, url: str):
        for k in range(self.tries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": self.ua, "Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                if e.code == 429:
                    time.sleep(float(e.headers.get("Retry-After") or 5) + k * 5)
                    continue
                if k == self.tries - 1:
                    raise
            except (urllib.error.URLError, TimeoutError, OSError):
                if k == self.tries - 1:
                    raise
            time.sleep(2 + 3 * k)
        return None


def unwrap(d) -> object:
    """Accept {data: ...} envelopes and {items: [...]} lists."""
    x = d.get("data", d) if isinstance(d, dict) else d
    return x


def items(d) -> list:
    x = unwrap(d)
    if isinstance(x, dict):
        x = x.get("items", x)
    return x if isinstance(x, list) else []


class PublicApi:
    def __init__(self, base: str, http: Http):
        self.base, self.http = base.rstrip("/"), http

    def get(self, path: str, **query):
        url = self.base + path + ("?" + urllib.parse.urlencode(query) if query else "")
        d = self.http.get_json(url)
        if d is None:
            raise RuntimeError(f"{path}: no data")
        return d

    def symbols(self) -> List[str]:
        return [x["symbol"] for x in items(self.get("/api/v1/symbols"))
                if str(x.get("status", "")).upper() == "ACTIVE" and x.get("symbol")]

    def value_history(self, symbol: str) -> List[Tuple[date, float]]:
        """[(date, value in EUR)], one entry per day (the last one wins), ascending."""
        hist = []
        for u in items(self.get("/api/v1/public/player-value-updates", ticker=symbol)):
            try:
                hist.append((parse_day(str(u["date"])), float(u["marketValueK"]) * 1000))
            except (KeyError, TypeError, ValueError):
                continue
        hist.sort()
        out: List[Tuple[date, float]] = []
        for d, v in hist:
            if out and out[-1][0] == d:
                out[-1] = (d, v)
            else:
                out.append((d, v))
        return out

    def profile(self, symbol: str) -> dict:
        x = unwrap(self.get("/api/v1/public/player-profile", ticker=symbol))
        return x if isinstance(x, dict) else {}


class Pageviews:
    """Daily views of one article, cached as {YYYYMMDD: views}; each call fetches only the missing recent days
    (Wikimedia usually publishes a day's count the next day)."""

    def __init__(self, cache: Path, http: Http):
        self.cache, self.http = cache, http
        cache.mkdir(parents=True, exist_ok=True)

    def path(self, title: str) -> Path:
        return self.cache / f"{urllib.parse.quote(title, safe='')}.json"

    def load(self, title: str, start: date, end: date) -> Dict[str, float]:
        p = self.path(title)
        have: Dict[str, float] = {}
        if p.exists():
            try:
                have = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                have = {}
        days = sorted(have)
        need_from = start
        if days:
            last, first = parse_day(days[-1]), parse_day(days[0])
            need_from = last + timedelta(days=1) if first <= start else start
        if need_from <= end:
            url = PV_URL.format(title=urllib.parse.quote(title, safe=""), start=need_from.strftime("%Y%m%d"),
                                end=end.strftime("%Y%m%d"))
            d = self.http.get_json(url)
            for it in (d or {}).get("items", []):
                ts = str(it.get("timestamp", ""))[:8]
                if len(ts) == 8:
                    have[ts] = float(it.get("views", 0))
            cut = (start - timedelta(days=30)).strftime("%Y%m%d")
            have = {k: v for k, v in have.items() if k >= cut}
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(have, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, p)
        return have


def predict_one(api: PublicApi, pvs: Optional[Pageviews], models: Dict[str, Trees], symbol: str,
                title: Optional[str], today: date) -> Tuple[Optional[dict], str]:
    hist = api.value_history(symbol)
    pr = api.profile(symbol)
    bd = parse_day(str(pr["birthday"])) if pr.get("birthday") else None
    k = last_update(hist, today)
    if k < 0:
        return None, "no value history"
    d0, v0 = hist[k]
    pv, origin, model, note = None, None, "base", ""
    if title and pvs is not None and "news" in models:
        try:
            start = d0 - timedelta(days=PRE_D + 5)
            raw = pvs.load(title, start, today - timedelta(days=1))
            origin = start
            pv = [raw.get((start + timedelta(days=i)).strftime("%Y%m%d")) for i in range((today - start).days)]
            model = "news"
        except Exception as e:  # noqa: BLE001  fall back to the value-only model
            note = f"pageviews unavailable: {type(e).__name__}: {e}"
    f = features(today, hist, bd, str(pr.get("position") or ""), pv, origin)
    if f is None:
        return None, "cannot compute inputs"
    if model == "news" and f.get("n_pre") is None:
        model = "base"
    m = models[model].predict(f)
    row = {"m": round(m, 5), "pct": round(math.expm1(m) * 100, 2), "model": model, "value": v0,
           "value_date": d0.strftime("%Y%m%d"), "el": int(f["el"]),
           "age": round(f["age"], 1) if f.get("age") else None}
    return row, note


def run(a: argparse.Namespace) -> int:
    t0 = time.time()
    now = datetime.now(timezone.utc)
    today = now.date()
    mdir = Path(a.models)
    models = {}
    for key in ("news", "base"):
        path = mdir / f"model_{key}.json"
        if path.exists():
            models[key] = Trees(str(path))
    if "base" not in models:
        print(f"{mdir / 'model_base.json'} is missing (train one with python -m fvmm.train)", file=sys.stderr)
        return 2
    titles = json.loads(Path(a.titles).read_text(encoding="utf-8")).get("titles", {}) if a.titles else {}
    http = Http(a.user_agent)
    api = PublicApi(a.base, http)
    pvs = Pageviews(Path(a.cache), http) if titles else None
    want = set(x for x in a.tickers.split(",") if x) if a.tickers else None
    out: Dict[str, dict] = {}
    errors: Dict[str, str] = {}
    for symbol in api.symbols():
        if want and symbol not in want:
            continue
        try:
            row, note = predict_one(api, pvs, models, symbol, titles.get(symbol), today)
            if row is not None:
                out[symbol] = row
            if note:
                errors[symbol] = note
        except Exception as e:  # noqa: BLE001  one symbol must not stop the others
            errors[symbol] = f"{type(e).__name__}: {e}"
    if not out:
        print("no symbol could be computed; not writing the file:", errors, file=sys.stderr)
        return 2
    doc = {"asof": today.strftime("%Y%m%d"), "computed_at": int(time.time()),
           "computed_utc": now.isoformat(timespec="seconds"), "models": {k: v.meta for k, v in models.items()},
           "tickers": out, "errors": errors, "seconds": round(time.time() - t0, 1)}
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, dst)
    n_news = sum(1 for v in out.values() if v["model"] == "news")
    print(f"{doc['computed_utc']}: {len(out)} symbols ({n_news} with pageviews), {len(errors)} notes, {doc['seconds']} s")
    for symbol, e in errors.items():
        print(f"  {symbol}: {e}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="write hourly fair-value predictions for every listed symbol")
    ap.add_argument("--base", default=DEFAULT_BASE, help="venue API base URL")
    ap.add_argument("--models", default="models", help="directory with model_base.json (and model_news.json)")
    ap.add_argument("--titles", default="", help="JSON {\"titles\": {SYMBOL: English Wikipedia article}}")
    ap.add_argument("--out", default="predictions.json")
    ap.add_argument("--cache", default="pageviews", help="pageview cache directory")
    ap.add_argument("--tickers", default="", help="comma-separated subset of symbols")
    ap.add_argument("--user-agent", default=DEFAULT_UA)
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
