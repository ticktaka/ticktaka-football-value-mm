"""A minimal price-time-priority order book for the simulators and the fake venue in the tests."""
from __future__ import annotations

from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from ..quoting import BUY

Fill = Tuple[str, Decimal, Decimal, str]  # (maker owner, price, quantity, maker order id)


class Book:
    def __init__(self) -> None:
        self.orders: Dict[str, dict] = {}
        self.seq = 0

    def levels(self) -> Tuple[List[Tuple[Decimal, Decimal]], List[Tuple[Decimal, Decimal]]]:
        bids: Dict[Decimal, Decimal] = {}
        asks: Dict[Decimal, Decimal] = {}
        for o in self.orders.values():
            side = bids if o["side"] == BUY else asks
            side[o["price"]] = side.get(o["price"], Decimal(0)) + o["qty"]
        return sorted(bids.items(), reverse=True), sorted(asks.items())

    def match(self, owner: str, side: str, price: Optional[Decimal], qty: Decimal, ioc: bool) -> Tuple[str, List[Fill]]:
        """Submit an order: take the opposite side by price then time priority; an IOC (or market, price None)
        remainder is dropped, a GTC remainder rests. Returns (order id, fills)."""
        fills: List[Fill] = []
        left = qty
        while left > 0:
            opp = [(k, o) for k, o in self.orders.items() if o["side"] != side
                   and (price is None or (o["price"] <= price if side == BUY else o["price"] >= price))]
            if not opp:
                break
            k, o = min(opp, key=lambda x: ((x[1]["price"] if side == BUY else -x[1]["price"]), x[1]["t"]))
            q = min(left, o["qty"])
            fills.append((o["owner"], o["price"], q, k))
            o["qty"] -= q
            left -= q
            if o["qty"] <= 0:
                del self.orders[k]
        self.seq += 1
        oid = str(self.seq)
        if left > 0 and not ioc and price is not None:
            self.orders[oid] = {"owner": owner, "side": side, "price": price, "qty": left, "t": self.seq}
        return oid, fills

    def cancel(self, oid: str) -> bool:
        return self.orders.pop(oid, None) is not None
