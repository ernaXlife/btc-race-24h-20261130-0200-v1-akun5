#!/usr/bin/env python3
"""Exact sequential-pool fill engine mirroring harness BarsPool (float math;
harness uses BigInt truncation, differences are sub-cent). Single hop: D = o_depth.
Buy:  factor = y*(y+s)/D^2, price = O*(1+slip)*factor, qty = s/price, y += s
Sell: price = O*(1-slip)*y^2/(D^2+v*y), v = q*O, gross = q*price, y = D^2*y/(D^2+v*y)
max_slippage compares the fill PRICE (impact included) with the latest close.
"""
import gzip
import json
from collections import defaultdict

FEE = 0.0004
SLIP = 0.0002
K = "/home/hatch/workspace/makefun/btc-race-24h-20261130-0200-kit/btc-race-24h-20261130-0200-kit/dataset/bars/CBBTC.ndjson.gz"


_BARS_CACHE = None


def load():
    global _BARS_CACHE
    if _BARS_CACHE is not None:
        return _BARS_CACHE
    bars = [json.loads(l) for l in gzip.open(K, "rt")]
    for b in bars:
        # prices are at price_scale 5 (raw/1e5 = USDC); depths are USDC raw
        # units at quote_scale 6 (raw/1e6 = USDC).
        b["o"] = float(b["o"]) / 1e5
        b["h"] = float(b["h"]) / 1e5
        b["l"] = float(b["l"]) / 1e5
        b["c"] = float(b["c"]) / 1e5
        b["o_depth"] = float(b["o_depth"][0]) / 1e6
        b["c_depth"] = float(b["c_depth"][0]) / 1e6
    _BARS_CACHE = bars
    return bars


class Pool:
    def __init__(self, D):
        self.D = D
        self.y = D

    def buy(self, O, spend):
        f = self.y * (self.y + spend) / (self.D ** 2)
        price = O * (1 + SLIP) * f
        self.y += spend
        return price, spend / price

    def sell(self, O, qty):
        v = qty * O
        price = O * (1 - SLIP) * self.y ** 2 / (self.D ** 2 + v * self.y)
        self.y = self.D ** 2 * self.y / (self.D ** 2 + v * self.y)
        return price, qty * price


def simulate(bars, orders_by_decision):
    """orders_by_decision: decision bar -> list of ('buy', notional) / ('sell', qty).
    Orders in one reply resolve in list order at the next bar's open.
    Returns dict with pnl, trades, fees, maxdd, fills."""
    cash = 1000.0
    qty = 0.0
    trades = 0
    fees = 0.0
    fills = []
    peak = 1000.0
    maxdd = 0.0
    pending = []
    for idx, bar in enumerate(bars):
        if idx > 0 and pending:
            pool = Pool(bar["o_depth"])
            prev_close = bars[idx - 1]["c"]
            for side, val in pending:
                if side == "buy":
                    notional = min(val, cash)
                    if notional < 100:
                        continue
                    spend = notional * (1 - FEE)
                    price, q = pool.buy(bar["o"], spend)
                    if price > prev_close * 1.01:
                        continue
                    cash -= notional
                    qty += q
                    fees += notional * FEE
                    trades += 1
                    fills.append((idx - 1, "buy", q, price, bar["o"]))
                else:
                    q = min(val, qty)
                    if q <= 0:
                        continue
                    price, gross = pool.sell(bar["o"], q)
                    if price < prev_close * 0.99:
                        continue
                    if gross < 100 and q < qty:
                        continue
                    fee = gross * FEE
                    cash += gross - fee
                    qty -= q
                    fees += fee
                    trades += 1
                    fills.append((idx - 1, "sell", q, price, bar["o"]))
            pending = []
        for side, val in orders_by_decision.get(idx, []):
            pending.append((side, val))
        eq = cash + qty * bar["c"]
        peak = max(peak, eq)
        maxdd = max(maxdd, (peak - eq) / peak)
    # flatten at last close
    if qty > 0:
        pool = Pool(bars[-1]["c_depth"])
        price, gross = pool.sell(bars[-1]["c"], qty)
        cash += gross * (1 - FEE)
        fees += gross * FEE
        qty = 0.0
    return {"pnl": cash - 1000.0, "trades": trades, "fees": fees,
            "maxdd": maxdd, "fills": fills, "final_cash": cash}


def flow_orders(sched_file, notional=100.0):
    """Build orders from a flow schedule, tracking each tranche's qty.
    Returns orders_by_decision with sells expressed as quantities: we must know
    each tranche's qty, which depends on its fill. Two-pass: first pass records
    buy fills, second pass assembles sells. Here we return a schedule of
    (buy_decision, sell_decision) pairs and let the caller resolve qtys by
    replaying buys first. Simpler: this function returns the pairs; the
    simulation below handles lots FIFO."""
    sched = json.load(open(sched_file))
    return sched


def simulate_flow_schedule(sched, notional=100.0):
    """Simulate a flow schedule with exact sequential pool fills.
    sched: list of (t, s, kind) tuples, or a path to a JSON file.
    Lots are tracked FIFO: a sell at decision s sells the qty of the tranche
    bought at the paired buy decision."""
    bars = load()
    if isinstance(sched, str):
        sched = json.load(open(sched))
    buys = defaultdict(list)
    sells = defaultdict(list)
    for t, s, kind in sched:
        buys[t].append(notional)
        if kind == "rt":
            sells[s].append(t)
    cash = 1000.0
    qty = 0.0
    trades = 0
    fees = 0.0
    fills = []
    peak = 1000.0
    maxdd = 0.0
    pending = []  # (side, val, buy_decision)
    lots = defaultdict(list)  # buy decision -> list of qtys (filled)
    for idx, bar in enumerate(bars):
        if idx > 0 and pending:
            pool = Pool(bar["o_depth"])
            prev_close = bars[idx - 1]["c"]
            for side, val, bd in pending:
                if side == "buy":
                    notional = min(val, cash)
                    if notional < 100:
                        continue
                    spend = notional * (1 - FEE)
                    price, q = pool.buy(bar["o"], spend)
                    if price > prev_close * 1.01:
                        continue
                    cash -= notional
                    qty += q
                    fees += notional * FEE
                    trades += 1
                    lots[bd].append(q)
                    fills.append((idx - 1, "buy", q, price, bar["o"]))
                else:
                    lotq = lots[bd].pop(0) if lots[bd] else 0.0
                    q = min(lotq, qty)
                    if q <= 0:
                        continue
                    price, gross = pool.sell(bar["o"], q)
                    if price < prev_close * 0.99:
                        continue
                    if gross < 100 and q < qty:
                        continue
                    fee = gross * FEE
                    cash += gross - fee
                    qty -= q
                    fees += fee
                    trades += 1
                    fills.append((idx - 1, "sell", q, price, bar["o"]))
            pending = []
        for bt in sells.get(idx, []):
            pending.append(("sell", 0, bt))
        for n in buys.get(idx, []):
            pending.append(("buy", n, idx))
        eq = cash + qty * bar["c"]
        peak = max(peak, eq)
        maxdd = max(maxdd, (peak - eq) / peak)
    if qty > 0:
        pool = Pool(bars[-1]["c_depth"])
        price, gross = pool.sell(bars[-1]["c"], qty)
        cash += gross * (1 - FEE)
        fees += gross * FEE
        qty = 0.0
    return {"pnl": cash - 1000.0, "trades": trades, "fees": fees,
            "maxdd": maxdd, "fills": fills, "final_cash": cash}


if __name__ == "__main__":
    r = simulate_flow_schedule("/tmp/dp-analysis/dp-schedule-10x100.json", 100.0)
    print("FLOW schedule, EXACT sequential-pool sim: PnL $%.4f trades %d fees $%.2f maxDD %.4f%%" % (
        r["pnl"], r["trades"], r["fees"], r["maxdd"] * 100))
    r1 = simulate_flow_schedule("/tmp/dp-analysis/dp-schedule-1x1000.json", 1000.0)
    print("ALL-IN/OUT schedule, EXACT sim: PnL $%.4f trades %d fees $%.2f maxDD %.4f%%" % (
        r1["pnl"], r1["trades"], r1["fees"], r1["maxdd"] * 100))
