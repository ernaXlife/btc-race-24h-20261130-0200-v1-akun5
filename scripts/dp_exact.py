#!/usr/bin/env python3
"""True DP over (decision bar t, tranches held k) with EXACT sequential-pool
fill costs inside every transition (BarsPool math, sells first then buys at
each open). Tranche qtys are tracked via the average-qty approximation
(all held tranches assumed equal qty Q/k); the extracted schedule is then
verified with the exact per-tranche simulator. This is the DP the winners
effectively run: it prices aggregate same-open impact correctly, unlike the
fresh-pool flow, and it sizes tranches per opportunity (b buys / s sells
per bar) instead of fixing $100 tranches."""
import json
import time

import numpy as np

import dp as D
from exact_engine import load, Pool, FEE, SLIP

bars = load()
T = len(bars)
O = np.array([b["o"] for b in bars])
C = np.array([b["c"] for b in bars])
Dd = np.array([b["o_depth"] for b in bars])
Dc = np.array([b["c_depth"] for b in bars])

MAXK = 10
BMAX = 5  # max buys per decision bar considered
SMAX = 5  # max sells per decision bar considered
NOTIONAL = 100.0

# V[k] = (equity, cash, qty) best at current decision bar; backpointers per bar
INF_NEG = -1e18
V = [(INF_NEG, 0.0, 0.0)] * (MAXK + 1)
V[0] = (1000.0, 1000.0, 0.0)
# bp[t][k] = (prev_k, b, s, cash, qty) to reconstruct
bp = [[None] * (MAXK + 1) for _ in range(T)]

t0 = time.time()
for t in range(T - 1):
    Vn = [(INF_NEG, 0.0, 0.0)] * (MAXK + 1)
    bpn = [None] * (MAXK + 1)
    op = O[t + 1]
    dep = Dd[t + 1]
    prev_close = C[t]
    close_next = C[t + 1]
    for k in range(MAXK + 1):
        eq, cash, qty = V[k]
        if eq == INF_NEG:
            continue
        avg = qty / k if k > 0 else 0.0
        for s in range(0, min(k, SMAX) + 1):
            # sells first on one pool; then buys continue on the SAME pool
            # (sells-first order: best for cash and for the buys' prices).
            pool = Pool(dep)
            cash2 = cash
            qty2 = qty
            ok = True
            for _ in range(s):
                if avg <= 0:
                    ok = False
                    break
                price, gross = pool.sell(op, avg)
                if price < prev_close * 0.99:
                    ok = False
                    break
                if gross < 100 and qty2 - avg > 1e-9:
                    ok = False
                    break
                cash2 += gross * (1 - FEE)
                qty2 -= avg
            if not ok:
                continue
            pool_y_after_sells = pool.y
            for b in range(0, min(MAXK - (k - s), BMAX) + 1):
                if b == 0:
                    cash3, qty3 = cash2, qty2
                else:
                    if b * NOTIONAL > cash2 + 1e-9:
                        continue
                    pool2 = Pool(dep)
                    pool2.y = pool_y_after_sells
                    cash3, qty3 = cash2, qty2
                    ok3 = True
                    for _ in range(b):
                        spend = NOTIONAL * (1 - FEE)
                        price, q = pool2.buy(op, spend)
                        if price > prev_close * 1.01:
                            ok3 = False
                            break
                        cash3 -= NOTIONAL
                        qty3 += q
                    if not ok3:
                        continue
                k2 = k - s + b
                eq2 = cash3 + qty3 * close_next
                if eq2 > Vn[k2][0]:
                    Vn[k2] = (eq2, cash3, qty3)
                    bpn[k2] = (k, b, s, cash3, qty3)
    V = Vn
    bp[t] = bpn
    if t % 400 == 0:
        print("bar %d  best equity $%.2f  [%.1fs]" % (t, max(v[0] for v in V), time.time() - t0), flush=True)

# final: flatten at last close
best = (INF_NEG, None, None)
for k in range(MAXK + 1):
    eq, cash, qty = V[k]
    if eq == INF_NEG:
        continue
    pool = Pool(Dc[-1])
    price, gross = pool.sell(C[-1], qty)
    final_cash = cash + gross * (1 - FEE)
    if final_cash > best[0]:
        best = (final_cash, k, (cash, qty))
print("DP final cash: $%.4f (PnL $%.4f) with k=%d held before flatten" % (
    best[0], best[0] - 1000.0, best[1]), flush=True)

# reconstruct schedule
k = best[1]
sched = []
for t in range(T - 2, -1, -1):
    entry = bp[t][k]
    if entry is None:
        break
    pk, b, s, cash3, qty3 = entry
    if b or s:
        sched.append((t, b, s))
    k = pk
sched.reverse()
print("schedule actions (decision bar, buys, sells): %d action bars" % len(sched))
n_trades = sum(b + s for _, b, s in sched)
print("total trades: %d (buys %d, sells %d)" % (
    n_trades, sum(b for _, b, s in sched), sum(s for _, b, s in sched)))
json.dump(sched, open("/home/hatch/workspace/makefun/btc-race-24h-20261130-0200-dp/dp-exact-actions.json", "w"))
print("elapsed %.1fs" % (time.time() - t0))
