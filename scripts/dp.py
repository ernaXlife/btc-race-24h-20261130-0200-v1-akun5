#!/usr/bin/env python3
"""Hindsight-optimal (DP ceiling) for btc-race-4h-20261129-1500 dev window.

Model: min-cost flow over decision nodes (bar closes). A tranche bought at
decision t fills at open t+1; sold at decision s fills at open s+1.
10 tranches of $100 (or 1 tranche of $1000 for the all-in/all-out bound).
Fill math identical to the kit backtester (fee 4bps, slippage 2bps,
constant-product impact vs open depth, max_slippage 100bps vs latest close).
"""
import gzip
import heapq
import json

import numpy as np

K = "/home/hatch/workspace/makefun/btc-race-4h-20261129-1500-kit/btc-race-4h-20261129-1500-kit/dataset/bars/CBBTC.ndjson.gz"
FEE = 0.0004
SLIP = 0.0002

bars = [json.loads(l) for l in gzip.open(K, "rt")]
T = len(bars)
O = np.array([float(b["o"]) / 1e6 for b in bars])       # opens
C = np.array([float(b["c"]) / 1e6 for b in bars])       # closes
D = np.array([float(b["o_depth"][0]) / 1e6 for b in bars])   # open depths
Dc = np.array([float(b["c_depth"][0]) / 1e6 for b in bars])  # close depths
print("bars:", T, "price first/last: %.2f %.2f" % (C[0], C[-1]))


def buy_qty(notional, fb):
    """Qty bought with `notional` at fill open fb; None if slippage-rejected."""
    if O[fb] > C[fb - 1] * 1.01:
        return None
    a = notional * (1 - FEE)
    pfill = O[fb] * (1 + SLIP) * (1 + a / D[fb])
    return a / pfill


def sell_proceeds(qty, fs):
    """USDC received selling qty at fill open fs; None if slippage-rejected."""
    if O[fs] < C[fs - 1] * 0.99:
        return None
    a = qty * O[fs]
    pfill = O[fs] * (1 - SLIP) / (1 + a / D[fs])
    return qty * pfill * (1 - FEE)


def build_profit(notional):
    """profit[fb, fs] for buy fill fb, sell fill fs (1..T-1). Flatten profit[fb]."""
    fb = np.arange(1, T)
    q = np.array([buy_qty(notional, int(x)) if buy_qty(notional, int(x)) is not None else np.nan
                  for x in fb])
    # proceeds matrix: rows fb, cols fs
    a = q[:, None] * O[None, 1:]
    pfill = O[None, 1:] * (1 - SLIP) / (1 + a / D[None, 1:])
    proceeds = q[:, None] * pfill * (1 - FEE)
    # slippage reject on sell: O[fs] < C[fs-1]*0.99
    ok_sell = O[1:] >= C[:-1] * 0.99
    proceeds[:, ~ok_sell] = np.nan
    ok_buy = ~np.isnan(q)
    profit = proceeds - notional
    profit[~ok_buy, :] = np.nan
    # only fs > fb
    iu = np.triu_indices(len(fb), k=1)
    mask = np.zeros_like(profit, dtype=bool)
    mask[iu] = True
    profit[~mask] = np.nan
    # flatten at last close
    a_f = q * C[-1]
    pfill_f = C[-1] * (1 - SLIP) / (1 + a_f / Dc[-1])
    flat = q * pfill_f * (1 - FEE) - notional
    flat[~ok_buy] = np.nan
    return fb, profit, flat


class MCF:
    def __init__(self, n):
        self.g = [[] for _ in range(n)]
        self.n = n

    def add(self, fr, to, cap, cost):
        fwd = [to, cap, cost, None]  # to, capacity, cost, rev edge ref
        rev = [fr, 0, -cost, fwd]
        fwd[3] = rev
        self.g[fr].append(fwd)
        self.g[to].append(rev)
        return fwd

    def flow(self, s, t, want):
        n = self.n
        # initial potentials via topological order (all edges go forward)
        INF = float("inf")
        h = [0.0] * n
        for u in range(n):
            for e in self.g[u]:
                if e[1] > 0 and h[e[0]] > h[u] + e[2]:
                    h[e[0]] = h[u] + e[2]
        res_cost = 0
        sent = 0
        while sent < want:
            dist = [INF] * n
            prev = [None] * n
            dist[s] = 0
            pq = [(0, s)]
            while pq:
                d, u = heapq.heappop(pq)
                if dist[u] < d:
                    continue
                for e in self.g[u]:
                    if e[1] <= 0:
                        continue
                    nd = d + e[2] + h[u] - h[e[0]]
                    if nd < dist[e[0]] - 1e-12:
                        dist[e[0]] = nd
                        prev[e[0]] = (u, e)
                        heapq.heappush(pq, (nd, e[0]))
            if dist[t] == INF:
                break
            for i in range(n):
                if dist[i] < INF:
                    h[i] += dist[i]
            # augment 1 unit (interval caps are 1; carry caps are 10)
            v = t
            path_cost = 0
            while v != s:
                u, e = prev[v]
                path_cost += e[2]
                v = u
            v = t
            while v != s:
                u, e = prev[v]
                e[1] -= 1
                e[3][1] += 1
                v = u
            res_cost += path_cost
            sent += 1
        return sent, res_cost


def solve(notional, units, label):
    fb, profit, flat = build_profit(notional)
    n_nodes = T + 1  # decision nodes 0..T-1, terminal T
    m = MCF(n_nodes)
    interval_edges = {}  # (t, s) -> edge ref, buy decided t, sell decided s
    # carry edges
    for t in range(T):
        m.add(t, t + 1, units, 0)
    # interval edges: buy decided t (fill fb=t+1), sell decided s (fill fs=s+1)
    prof_micro = np.round(profit * 1e6).astype(np.int64)
    cnt = 0
    for ti, t in enumerate(range(0, T - 1)):
        # buy fill fb = t+1 -> row ti (fb array index ti, fb = ti+1)
        row = prof_micro[ti]
        for si in range(ti + 1, T - 1):
            p = row[si]  # sell fill fs = si+1, sell decided s = si
            if p > 0:
                e = m.add(t, si + 1, 1, -int(p))
                interval_edges[(t, si)] = e
                cnt += 1
    # flatten edges: buy decided t -> terminal
    flat_micro = np.round(flat * 1e6).astype(np.int64)
    flat_edges = {}
    for ti, t in enumerate(range(0, T - 1)):
        if flat_micro[ti] > 0:
            e = m.add(t, T, 1, -int(flat_micro[ti]))
            flat_edges[t] = e
    print(f"[{label}] interval edges: {cnt}, flatten edges: {len(flat_edges)}")
    sent, cost = m.flow(0, T, units)
    total_profit = -cost / 1e6
    print(f"[{label}] flow sent: {sent}/{units}, DP bound PnL: ${total_profit:.6f}")
    # extract schedule: interval edges whose forward cap is now 0 (used)
    sched = []
    for (t, s), e in interval_edges.items():
        if e[1] == 0:
            sched.append((t, s, "rt"))
    for t, e in flat_edges.items():
        if e[1] == 0:
            sched.append((t, None, "flat"))
    sched.sort()
    n_trades = sum(2 for x in sched if x[2] == "rt") + sum(1 for x in sched if x[2] == "flat")
    print(f"[{label}] round trips: {sum(1 for x in sched if x[2]=='rt')}, "
          f"flat sells: {sum(1 for x in sched if x[2]=='flat')}, total trades: {n_trades}")
    return sched, total_profit


if __name__ == "__main__":
    import sys
    sched10, bound10 = solve(100.0, 10, "10x$100 tranches")
    json.dump([[int(a), (int(b) if b is not None else None), c] for a, b, c in sched10],
              open("/tmp/dp-analysis/dp-schedule-10x100.json", "w"))
    sched1, bound1 = solve(1000.0, 1, "1x$1000 all-in/out")
    json.dump([[int(a), (int(b) if b is not None else None), c] for a, b, c in sched1],
              open("/tmp/dp-analysis/dp-schedule-1x1000.json", "w"))
    print("BOUNDS: 10x100=$%.4f  1x1000=$%.4f  top-actual=$59.774479" % (bound10, bound1))
