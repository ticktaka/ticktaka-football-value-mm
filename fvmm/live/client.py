"""A small REST client for HMAC-signed market-maker APIs (standard library only).

Signing, as documented for the tick-taka.com market-maker API:
1. merge the query parameters and the top-level fields of the JSON body whose value is not null (query wins);
2. drop `signature`, sort by key;
3. join `key=value` with `&`, values not URL-encoded; non-string values are rendered the way the server's
   String.valueOf does it (true/false, lists as [a, b], objects as {k=v, k2=v2});
4. HMAC-SHA256 with the API secret, lowercase hex; the key goes in the X-TT-APIKEY header and `timestamp`,
   `recvWindow` and `signature` in the query string.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

DEFAULT_BASE = "https://www.tick-taka.com"
USER_AGENT = "fvmm/0.1"


def java_str(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}={java_str(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(java_str(v) for v in value) + "]"
    return str(value)


def canonical(query: Dict[str, str], body: Optional[dict]) -> str:
    params = {k: v for k, v in query.items() if k != "signature"}
    for k, v in (body or {}).items():
        if v is not None and k not in params:
            params[k] = java_str(v)
    return "&".join(f"{k}={params[k]}" for k in sorted(params))


def sign(secret: str, query: Dict[str, str], body: Optional[dict]) -> str:
    return hmac.new(secret.encode(), canonical(query, body).encode(), hashlib.sha256).hexdigest()


@dataclass
class Resp:
    http: int
    ok: bool
    code: Optional[str]
    message: Optional[str]
    data: Any

    def items(self) -> List[dict]:
        """List endpoints answer with a bare array or with {items: [...]}."""
        if isinstance(self.data, list):
            return self.data
        if isinstance(self.data, dict) and isinstance(self.data.get("items"), list):
            return self.data["items"]
        return []

    def brief(self) -> str:
        return "OK" if self.ok else f"HTTP {self.http} {self.code} {str(self.message)[:160]}"


class RestClient:
    def __init__(self, base: str = DEFAULT_BASE, api_key: Optional[str] = None, secret: Optional[str] = None,
                 timeout: float = 10.0, recv_window: int = 5000, retry_429: int = 3, user_agent: str = USER_AGENT):
        self.base = base.rstrip("/")
        self.api_key, self.secret = api_key, secret
        self.timeout, self.recv_window, self.retry_429, self.ua = timeout, recv_window, retry_429, user_agent
        self.offset_ms = 0

    def sync_time(self) -> int:
        """Align signing timestamps with the server clock; returns how many ms the local clock is behind."""
        started = time.time()
        r = self.request("GET", "/api/v1/time")
        if not r.ok or not isinstance(r.data, dict):
            raise RuntimeError(f"/api/v1/time failed: {r.brief()}")
        self.offset_ms = int(r.data["serverTime"]) - int((started + time.time()) / 2 * 1000)
        return self.offset_ms

    def request(self, method: str, path: str, query: Optional[dict] = None, body: Optional[dict] = None,
                signed: bool = False) -> Resp:
        tries = self.retry_429
        while True:
            r, retry_after = self._once(method, path, query, body, signed)
            if r.http != 429 or tries <= 0:
                return r
            tries -= 1
            time.sleep(retry_after or 1.0)

    def _once(self, method, path, query, body, signed):
        q = {k: java_str(v) for k, v in (query or {}).items() if v is not None}
        body = {k: v for k, v in body.items() if v is not None} if body is not None else None
        headers = {"Accept": "application/json", "User-Agent": self.ua}
        if signed:
            if not self.api_key or not self.secret:
                return Resp(0, False, "NO_KEY", "API key and secret are required", None), None
            headers["X-TT-APIKEY"] = self.api_key
            q["timestamp"] = str(int(time.time() * 1000) + self.offset_ms)
            q["recvWindow"] = str(self.recv_window)
            q["signature"] = sign(self.secret, q, body)
        url = self.base + path + ("?" + urllib.parse.urlencode(q) if q else "")
        data = None
        if body is not None:
            data = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        retry_after = None
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status, text = resp.status, resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            status, text = e.code, e.read().decode("utf-8", "replace")
            try:
                retry_after = float(e.headers.get("Retry-After") or 0) or None
            except ValueError:
                retry_after = None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return Resp(0, False, "NET_" + type(e).__name__, str(e)[:200], None), None
        try:
            payload = json.loads(text) if text else None
        except ValueError:
            payload = text
        ok = status < 400
        code = message = None
        out = payload
        if isinstance(payload, dict) and "success" in payload:
            ok = ok and payload.get("success") is True
            code, message, out = payload.get("code"), payload.get("message"), payload.get("data")
        elif isinstance(payload, dict) and not ok:
            code, message = payload.get("code"), payload.get("message") or payload.get("error")
        if not ok and not code:
            code = f"HTTP_{status}"
        return Resp(status, ok, None if ok else code, message, out), retry_after
