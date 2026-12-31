"""An in-memory venue for testing the live maker: one matching book, our account "me", random outside takers and
makers, an impact-band mark price, and a log of every fill with both sides' owners."""
from __future__ import annotations

import random
from decimal import Decimal
from typing import List, Optional, Tuple

from fvmm.quoting import BUY, SELL, impact_price
from fvmm.live.venue import OpenOrder, SymbolInfo
from fvmm.sim.book import Book

ME = "me"


class FakeVenue:
    def __init__(self, symbol: str = "TEST", ref: float = 50000.0, depth: float = 2000.0, seed: int = 1,
                 takers_per_min: float = 3.0, makers_per_min: float = 2.0):
        self.sym = symbol
        self.rng = random.Random(seed)
        self.book_ = Book()
        self.t = 0.0
        self.ref = Decimal(str(ref))
        self.ref_date = "2026-06-01"
        self.mark_ = ref
        self.depth = depth
        self.takers_per_min, self.makers_per_min = takers_per_min, makers_per_min
        self.pos = Decimal(0)
        self.client_ids = {}
        self.fills: List[Tuple[str, str, Decimal, Decimal]] = []  # (taker, maker, price, qty)
        self.calls = {"place": 0, "cancel": 0}
        self.info = SymbolInfo(symbol, "ACTIVE", Decimal(1), Decimal("0.0001"), Decimal("0.0001"), Decimal(1000),
                               Decimal(1), 10, 0, 4)

    # ---------------------------------------------------------------- the venue interface

    def symbol(self, symbol):
        assert symbol == self.sym
        return self.info

    def book(self, symbol, depth=20):
        bids, asks = self.book_.levels()
        return bids[:depth], asks[:depth]

    def mark(self, symbol):
        return Decimal(str(round(self.mark_, 2)))

    def reference(self, symbol):
        return self.ref, self.ref_date

    def open_orders(self, symbol) -> List[OpenOrder]:
        return [OpenOrder(k, self.client_ids.get(k, ""), o["side"], o["price"], o["qty"])
                for k, o in self.book_.orders.items() if o["owner"] == ME]

    def position(self, symbol):
        return self.pos

    def place_limit(self, symbol, side, price, qty, client_id, leverage, price_scale, qty_scale):
        assert qty > 0 and price > 0 and price * qty >= self.info.min_notional
        self.calls["place"] += 1
        oid, fills = self.book_.match(ME, side, price, qty, ioc=False)
        self._settle(ME, side, fills)
        self.client_ids[oid] = client_id
        return oid

    def cancel(self, symbol, order_id):
        self.calls["cancel"] += 1
        o = self.book_.orders.get(order_id)
        if o is not None:
            assert o["owner"] == ME, "the maker tried to cancel someone else's order"
            self.book_.cancel(order_id)
        return True

    # ---------------------------------------------------------------- the rest of the market

    def _settle(self, taker: str, side: str, fills) -> None:
        sign = 1 if side == BUY else -1
        for maker, px, q, _ in fills:
            self.fills.append((taker, maker, px, q))
            if taker == ME:
                self.pos += sign * q
            if maker == ME:
                self.pos -= sign * q

    def advance(self, seconds: float) -> None:
        end = self.t + seconds
        while self.t < end:
            dt = min(1.0, end - self.t)
            self.t += dt
            if self.rng.random() < self.takers_per_min / 60 * dt:
                side = self.rng.choice([BUY, SELL])
                notional = self.depth * self.rng.choice([0.05, 0.1, 0.3, 0.6, 1.0])
                q = (Decimal(repr(notional / self.mark_)) / self.info.step).to_integral_value() * self.info.step
                if q > 0:
                    _, fills = self.book_.match("taker", side, None, q, ioc=True)
                    self._settle("taker", side, fills)
            if self.rng.random() < self.makers_per_min / 60 * dt:
                side = self.rng.choice([BUY, SELL])
                px = Decimal(round(self.mark_ * (1 + self.rng.uniform(-0.01, 0.01))))
                _, fills = self.book_.match("other", side, px, Decimal("0.01"), ioc=False)
                self._settle("other", side, fills)
            others = [k for k, o in self.book_.orders.items() if o["owner"] == "other"]
            if others and self.rng.random() < 0.02 * dt:
                self.book_.cancel(self.rng.choice(others))
            bids, asks = self.book_.levels()
            ib, ia = impact_price(bids, self.depth), impact_price(asks, self.depth)
            if ib is not None and ia is not None:
                target = min(max(self.mark_, ib), ia)
                self.mark_ = min(max(target, self.mark_ * 0.98), self.mark_ * 1.02)

    # ---------------------------------------------------------------- checks

    def self_trades(self) -> int:
        return sum(1 for taker, maker, _, _ in self.fills if taker == ME and maker == ME)

    def our_taker_fills(self) -> int:
        return sum(1 for taker, _, _, _ in self.fills if taker == ME)

    def our_maker_fills(self) -> int:
        return sum(1 for _, maker, _, _ in self.fills if maker == ME)


def drive(maker, venue: FakeVenue, hours: float, on_tick: Optional[callable] = None) -> None:
    """Run the maker on the venue's simulated clock."""
    end = venue.t + hours * 3600
    while venue.t < end:
        delay = maker.tick()
        if on_tick is not None:
            on_tick()
        venue.advance(max(0.2, delay))
