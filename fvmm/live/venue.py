"""What the live maker needs from a venue, and an adapter for the tick-taka.com market-maker API.

To run against another venue, implement the same methods (symbol, book, mark, reference, open_orders, position,
place_limit, cancel) on top of its API.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import List, Optional, Tuple

from ..quoting import BUY, Level
from .client import RestClient


class VenueError(RuntimeError):
    def __init__(self, what: str, code: Optional[str] = None):
        super().__init__(what)
        self.code = code


@dataclass
class SymbolInfo:
    symbol: str
    status: str
    tick: Decimal
    step: Decimal
    min_qty: Decimal
    max_qty: Decimal
    min_notional: Decimal
    max_leverage: int
    price_scale: int
    qty_scale: int
    price_limit_pct: float = 20.0
    circuit_pct: float = 30.0
    circuit_window_s: float = 600.0

    @property
    def active(self) -> bool:
        return self.status.upper() == "ACTIVE"


@dataclass
class OpenOrder:
    order_id: str
    client_id: str
    side: str
    price: Decimal
    remaining: Decimal


def dec(x, default: Optional[Decimal] = None) -> Optional[Decimal]:
    if x is None or x == "":
        return default
    try:
        return Decimal(str(x))
    except (InvalidOperation, ValueError):
        return default


def levels(rows) -> List[Level]:
    out = []
    for r in rows or []:
        p, q = dec(r.get("price")), dec(r.get("quantity"))
        if p is not None and q is not None and q > 0:
            out.append((p, q))
    return out


class TickTakaVenue:
    """Adapter for the public market-maker API of tick-taka.com (perpetuals on footballers' market values; prices
    in kEUR, quantities in contracts, so price x quantity is the notional in the margin currency)."""

    def __init__(self, client: RestClient):
        self.c = client

    def _ok(self, r, what: str):
        if not r.ok:
            raise VenueError(f"{what}: {r.brief()}", r.code)
        return r

    def symbol(self, symbol: str) -> SymbolInfo:
        r = self._ok(self.c.request("GET", "/api/v1/symbols", {"symbol": symbol}), "symbols")
        for it in r.items():
            if it.get("symbol") == symbol:
                return SymbolInfo(
                    symbol=symbol, status=str(it.get("status") or ""), tick=dec(it.get("tickSize"), Decimal(1)),
                    step=dec(it.get("qtyStep"), Decimal("0.0001")), min_qty=dec(it.get("minQty"), Decimal("0.0001")),
                    max_qty=dec(it.get("maxQty"), Decimal(10 ** 9)), min_notional=dec(it.get("minNotional"), Decimal(0)),
                    max_leverage=int(it.get("maxLeverage") or 1), price_scale=int(it.get("priceScale") or 0),
                    qty_scale=int(it.get("qtyScale") or 4),
                    price_limit_pct=float(dec(it.get("priceLimitPct"), Decimal(20))),
                    circuit_pct=float(dec(it.get("circuitPct"), Decimal(30))),
                    circuit_window_s=float(dec(it.get("circuitDetectionWindowSec"), Decimal(600))))
        raise VenueError(f"unknown symbol {symbol}", "UNKNOWN_SYMBOL")

    def book(self, symbol: str, depth: int = 20) -> Tuple[List[Level], List[Level]]:
        r = self._ok(self.c.request("GET", "/api/v1/mm/orderbook", {"ticker": symbol, "depth": depth}), "orderbook")
        d = r.data if isinstance(r.data, dict) else {}
        return levels(d.get("bids")), levels(d.get("asks"))

    def mark(self, symbol: str) -> Optional[Decimal]:
        r = self._ok(self.c.request("GET", "/api/v1/funding-info", {"symbol": symbol}), "funding-info")
        d = r.data if isinstance(r.data, dict) else {}
        m = dec(d.get("markPrice"))
        return m if m is not None and m > 0 else None

    def reference(self, symbol: str) -> Tuple[Optional[Decimal], Optional[str]]:
        """(latest valuation in price units, its date). A changed date means a new major valuation."""
        r = self._ok(self.c.request("GET", "/api/v1/public/player-profile", {"ticker": symbol}), "player-profile")
        d = r.data if isinstance(r.data, dict) else {}
        p = dec(d.get("anchorPrice"))
        return (p if p is not None and p > 0 else None), (str(d.get("anchorDate") or "") or None)

    def open_orders(self, symbol: str) -> List[OpenOrder]:
        out: List[OpenOrder] = []
        for page in range(1, 21):
            r = self._ok(self.c.request("GET", "/api/v1/open-orders",
                                        {"symbol": symbol, "pageNo": page, "pageSize": 100}, signed=True), "open-orders")
            rows = r.items()
            for it in rows:
                if it.get("symbol") not in (None, symbol):
                    continue
                rem = dec(it.get("remainQuantity"))
                if rem is None:
                    rem = (dec(it.get("quantity"), Decimal(0)) or Decimal(0)) - (dec(it.get("filledQuantity"), Decimal(0)) or Decimal(0))
                out.append(OpenOrder(str(it.get("orderId")), str(it.get("clientOrderId") or ""),
                                     BUY if str(it.get("side")).upper() == BUY else "SELL",
                                     dec(it.get("price"), Decimal(0)), rem))
            if len(rows) < 100:
                break
        return out

    def position(self, symbol: str) -> Decimal:
        """Signed net position in contracts (long > 0)."""
        r = self._ok(self.c.request("GET", "/api/v1/positions", {"symbol": symbol}, signed=True), "positions")
        for it in r.items():
            if it.get("symbol") == symbol:
                q = dec(it.get("quantity"), Decimal(0)) or Decimal(0)
                return q if str(it.get("side")).upper() == "LONG" else -q
        return Decimal(0)

    def place_limit(self, symbol: str, side: str, price: Decimal, qty: Decimal, client_id: str, leverage: int,
                    price_scale: int, qty_scale: int) -> str:
        body = {"clientOrderId": client_id, "symbol": symbol, "side": side, "type": "LIMIT", "timeInForce": "GTC",
                "price": f"{price:.{price_scale}f}", "quantity": f"{qty:.{qty_scale}f}", "leverage": leverage}
        r = self._ok(self.c.request("POST", "/api/v1/mm/orders", body=body, signed=True), "place")
        d = r.data if isinstance(r.data, dict) else {}
        if not d.get("orderId"):
            raise VenueError(f"place: no orderId in {str(d)[:120]}", "NO_ORDER_ID")
        return str(d["orderId"])

    def cancel(self, symbol: str, order_id: str) -> bool:
        """True if canceled or already gone (filled, canceled); raises on errors where the order may still rest."""
        r = self.c.request("POST", "/api/v1/order/cancel", body={"symbol": symbol, "orderId": order_id}, signed=True)
        if r.ok:
            return True
        if r.http == 400 and r.code and ("NOT_FOUND" in r.code or "INVALID" in r.code or "STATUS" in r.code):
            return True
        raise VenueError(f"cancel {order_id}: {r.brief()}", r.code)


class DryRunVenue:
    """Reads public data from a real venue; keeps our own orders in memory and never sends an order."""

    def __init__(self, inner):
        self.inner = inner
        self.orders = {}
        self.seq = 0

    def symbol(self, symbol):
        return self.inner.symbol(symbol)

    def book(self, symbol, depth=20):
        return self.inner.book(symbol, depth)

    def mark(self, symbol):
        return self.inner.mark(symbol)

    def reference(self, symbol):
        return self.inner.reference(symbol)

    def open_orders(self, symbol):
        return [o for (s, _), o in self.orders.items() if s == symbol]

    def position(self, symbol):
        return Decimal(0)

    def place_limit(self, symbol, side, price, qty, client_id, leverage, price_scale, qty_scale):
        self.seq += 1
        oid = f"dry-{self.seq}"
        self.orders[(symbol, oid)] = OpenOrder(oid, client_id, side, price, qty)
        return oid

    def cancel(self, symbol, order_id):
        self.orders.pop((symbol, order_id), None)
        return True
