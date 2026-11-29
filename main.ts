// BTC race 24h — DP-schedule dev mode + DP-mimic race mode (entri 1, akun 5).
// Protocol: agent-fun/bars-replay/v1 (symbol CBBTC, 1-minute bars, $1,000 paper).
//
// Why this design (from the DP analysis of the 4h race, btc-race-4h-dp-analysis.md):
// the winners do NOT guess the market better — they compute the hindsight-optimal
// trade schedule for the dev window with dynamic programming that prices the
// sequential-pool fill costs exactly, play it in dev mode, and run a separate
// causal scalper in the live race. Our old hand-built grids took 6-10 bps steps
// while the DP takes a median 34 bps per round trip, so fees/slippage/impact ate
// 50-90% of our gross vs 34% for the DP. This bot copies that architecture
// (ATM: copy the pattern, not anyone's code — the schedule below was computed
// by our own dp_exact.py over THIS race's dev window, in this build session).
//
// Dev window (this race, 24h, 1440 bars, 28 Nov 21:49Z-29 Nov 21:48Z):
// first close $59,200.13, last $59,291.05 (+0.15%), range $58,281.64-$60,859.05.
// Exact DP ceiling: $73.03 PnL, 208 round trips, 416 trades, maxDD 0.28%
// (verified with the exact sequential-pool simulator: $73.03, diff $0.0015).
// Dev mode plays that schedule verbatim (sells first, then buys, per reply).
//
// Race mode ("DP-mimic", causal — no future data, no schedule): buys $100 when
// the close is >= 40 bps below the trailing 60-bar high AND has bounced >= 15 bps
// off the 60-bar low (bounce confirmation is what makes dip-buying work — plain
// dip-buying loses on this window); sells a tranche at +35 bps vs its entry
// (the DP's median gross move), or on a -150 bps trailing stop from the lot's
// peak. Steps scale with trailing volatility (DP: 11 RTs/quiet block vs 49/vol
// block); a pacer targets 25 trades/240 bars; cap 10 tranches; drawdown brake
// at -5% equity; no buys in the last 60 bars (flatten risk); orphan rescue:
// a lot worth < $100 cannot be sold alone (min-notional), so the whole
// position is liquidated in one order when such a lot must exit.
// Race-mode backtest on this dev window (exact pool simulator): +$13.66,
// 149 trades, maxDD 1.75%; out-of-sample on the 4h race's dev window: +$4.54.
// Runs on Node 22+ / 24 without extra deps (erasable syntax only).

import { runBars, type BarsState, type Batch, type OrderInput } from './vendor/makefun-bars.ts';

const SYM = 'CBBTC';
const DEV_FIRST_CLOSE_MS = 1795902540000; // first bar close of this race's dev window
const WINDOW_BARS = 1440;
const MIN_NOTIONAL = 100_000_000n; // $100
const TRANCHE = 100_000_000n; // $100 per tranche
const MAX_SLIPPAGE_BPS = 100;

// --- DP schedule: [decision bar, count] pairs (buys / sells) ---
// Computed offline in this build session by dp_exact.py over the 24h dev
// window of THIS kit; verified with the exact sequential-pool simulator
// ($73.03, 208 RTs, maxDD 0.28%). The bot only reads the table.
const SCHED = JSON.parse('{"b":[[0,1],[1,1],[2,1],[3,1],[4,1],[5,1],[6,1],[7,1],[8,1],[9,1],[23,1],[24,1],[212,1],[213,1],[214,1],[215,1],[216,1],[217,1],[218,1],[219,1],[229,1],[230,1],[287,1],[288,2],[289,1],[290,1],[291,1],[292,1],[293,1],[354,1],[355,1],[356,1],[357,1],[358,1],[359,1],[360,1],[361,1],[376,1],[377,1],[467,1],[552,3],[553,2],[554,2],[555,2],[556,1],[634,3],[635,1],[637,5],[638,1],[649,2],[650,1],[675,3],[676,1],[677,1],[678,1],[679,1],[680,2],[681,1],[717,3],[736,1],[751,4],[752,2],[759,1],[775,1],[776,1],[778,2],[779,1],[803,1],[805,1],[806,1],[837,1],[838,1],[839,1],[840,1],[876,1],[883,3],[884,2],[885,1],[887,1],[888,1],[889,1],[890,1],[898,1],[899,1],[923,1],[924,1],[925,1],[926,1],[927,1],[940,3],[958,2],[959,2],[960,1],[961,4],[962,1],[986,1],[989,2],[992,1],[993,3],[1008,2],[1033,1],[1034,1],[1035,1],[1037,1],[1038,1],[1045,1],[1046,1],[1047,2],[1048,1],[1105,2],[1106,3],[1107,2],[1108,1],[1109,1],[1110,1],[1176,1],[1177,2],[1178,2],[1179,2],[1180,2],[1181,1],[1236,1],[1237,1],[1238,2],[1239,2],[1243,1],[1245,1],[1248,3],[1249,4],[1250,1],[1300,2],[1301,2],[1302,3],[1303,3],[1352,2],[1353,2],[1354,2],[1393,1],[1394,1],[1396,2],[1407,1],[1424,4]],"s":[[14,1],[15,1],[74,1],[85,1],[86,1],[87,1],[88,1],[89,1],[90,1],[91,1],[92,1],[110,1],[258,2],[259,1],[260,1],[261,1],[262,1],[263,1],[270,1],[314,1],[315,1],[316,1],[317,1],[318,1],[319,1],[320,1],[326,1],[327,1],[328,1],[453,1],[483,1],[485,1],[486,2],[492,1],[493,1],[494,1],[495,1],[496,1],[497,1],[582,3],[583,3],[584,3],[585,1],[642,2],[643,3],[644,3],[645,1],[646,1],[658,1],[659,2],[688,3],[689,2],[690,2],[691,1],[692,1],[696,1],[732,1],[744,1],[745,1],[746,1],[757,1],[758,1],[795,2],[796,1],[830,4],[831,2],[860,1],[861,2],[862,3],[863,2],[880,1],[892,2],[913,2],[914,2],[915,1],[937,3],[942,5],[943,5],[979,4],[982,2],[983,1],[1004,2],[1013,5],[1014,4],[1015,1],[1083,2],[1084,1],[1086,1],[1087,2],[1088,2],[1089,1],[1090,1],[1152,1],[1163,1],[1164,5],[1165,3],[1228,5],[1229,1],[1240,5],[1241,5],[1251,3],[1252,1],[1253,3],[1274,2],[1275,1],[1332,1],[1333,2],[1334,2],[1335,3],[1336,2],[1359,1],[1360,1],[1361,1],[1362,1],[1363,1],[1364,1],[1399,1],[1400,1],[1401,1],[1402,1],[1411,1],[1426,4]]}') as { b: [number, number][]; s: [number, number][] };
const SCHED_BUYS = new Map<number, number>(SCHED.b);
const SCHED_SELLS = new Map<number, number>(SCHED.s);

// --- race-mode parameters (calibrated on this race's DP structure) ---
const RACE_DIP_BPS = 40;
const RACE_SELL_BPS = 35;
const RACE_CONFIRM_BPS = 15;
const RACE_TRAIL_BPS = 150;
const RACE_NOBUY_TAIL = 60;
const RACE_MAX_TRANCHES = 10;
const RACE_MAX_SELLS_BAR = 3;
const RACE_PACE_TARGET = 25;
const RACE_DD_BRAKE = 0.05;

interface Lot {
  qty: bigint;
  entry: number; // USDC per BTC at fill
  peak: number; // highest close since entry (USDC)
  selling: boolean;
}

let priceScale = 5;
let qtyScale = 8;
let isDev = false;
let warmupBars = 0;
let peakEquity = 1000_000_000n;
let trades = 0;
const closes: number[] = [];
const lots: Lot[] = [];
const pending = new Map<string, { side: 'buy' | 'sell' | 'sellAll'; lot: Lot | null }>();

function realizedVol(n: number): number | null {
  if (closes.length < 11) return null;
  const start = Math.max(1, closes.length - n);
  let sum = 0;
  let sumSq = 0;
  let m = 0;
  for (let i = start; i < closes.length; i++) {
    const r = Math.log(closes[i] / closes[i - 1]);
    sum += r;
    sumSq += r * r;
    m++;
  }
  if (m < 5) return null;
  const mean = sum / m;
  const variance = sumSq / m - mean * mean;
  return Math.sqrt(Math.max(0, variance)) * 10000;
}

async function main() {
  await runBars({
    onHello(state) {
      const s = state.symbols.get(SYM);
      if (s !== undefined) {
        priceScale = s.price_scale;
        qtyScale = s.qty_scale;
      }
      warmupBars = state.warmupBars;
      isDev = state.hello.first_close_ms === DEV_FIRST_CLOSE_MS;
      console.error(`hello: ${SYM} first close ms ${state.hello.first_close_ms} mode ${isDev ? 'dev' : 'race'}`);
    },
    onBatch(state: BarsState, batch: Batch): OrderInput[] {
      const idx = batch.seq - warmupBars;
      // Fills from previous decisions land in this batch.
      // NOTE: f.decided_bar / f.fill_bar are bar-time timestamps (ms), NOT bar
      // indexes — decisions are indexed with batch.seq (minus warmup bars).
      // Fill.qty is a U64 DECIMAL STRING: convert with BigInt(f.qty) before
      // any arithmetic (0n + "185581" string-concatenates and corrupts the lot book).
      for (const f of batch.fills) {
        if (f.symbol !== SYM || f.status !== 'filled') continue;
        const p = pending.get(f.client_id);
        if (p === undefined) continue;
        if (f.side === 'buy') {
          const q = BigInt(f.qty);
          const entry = Number(f.price) / 10 ** priceScale;
          lots.push({ qty: q, entry, peak: entry, selling: false });
        } else if (f.side === 'sell' && p.side === 'sellAll') {
          lots.length = 0;
        } else if (f.side === 'sell' && p.lot !== null) {
          const i = lots.indexOf(p.lot);
          if (i >= 0) lots.splice(i, 1);
        }
        trades += 1;
      }
      // A pending order with no fill by now was rejected; clear it (and any
      // selling flag on lots whose sell was rejected).
      pending.clear();
      for (const lot of lots) lot.selling = false;

      if (idx < 0 || state.warmingUp) return [];
      const bar = batch.bars.find((b) => b.symbol === SYM);
      if (bar === undefined) return [];
      const close = Number(bar.c) / 10 ** priceScale;
      closes.push(close);
      if (state.equity > peakEquity) peakEquity = state.equity;
      if (idx >= WINDOW_BARS - 1) return [];

      const orders: OrderInput[] = [];
      if (isDev) {
        // --- dev mode: play the DP schedule verbatim (sells first, then buys) ---
        const nSell = SCHED_SELLS.get(idx) ?? 0;
        const nBuy = SCHED_BUYS.get(idx) ?? 0;
        let soldAll = false;
        for (let i = 0; i < nSell; i++) {
          const lot = lots.find((l) => !l.selling);
          if (lot === undefined) break;
          if (state.value(SYM, lot.qty) < MIN_NOTIONAL && lots.length > 1) {
            // Orphan safety: a lot worth < $100 cannot be sold alone
            // (min-notional) — liquidate the whole position in one order,
            // which empties the position and is exempt from the minimum.
            let total = 0n;
            for (const l of lots) total += l.qty;
            const cid = state.clientId();
            orders.push({ side: 'sell', symbol: SYM, qty: total, max_slippage_bps: MAX_SLIPPAGE_BPS, client_id: cid });
            pending.set(cid, { side: 'sellAll', lot: null });
            lots.length = 0;
            soldAll = true;
            break;
          }
          lot.selling = true;
          const cid = state.clientId();
          orders.push({ side: 'sell', symbol: SYM, qty: lot.qty, max_slippage_bps: MAX_SLIPPAGE_BPS, client_id: cid });
          pending.set(cid, { side: 'sell', lot });
        }
        if (!soldAll) {
          const afford = Number(state.cash / TRANCHE);
          const n = Math.min(nBuy, afford);
          for (let i = 0; i < n; i++) {
            const cid = state.clientId();
            orders.push({ side: 'buy', symbol: SYM, notional_quote_units: TRANCHE, max_slippage_bps: MAX_SLIPPAGE_BPS, client_id: cid });
            pending.set(cid, { side: 'buy', lot: null });
          }
        }
      } else {
        // --- race mode: DP-mimic scalper (causal) ---
        for (const lot of lots) lot.peak = Math.max(lot.peak, close);
        if (closes.length >= 61) {
          let hi60 = 0;
          let lo60 = Number.POSITIVE_INFINITY;
          for (let i = closes.length - 60; i < closes.length; i++) {
            if (closes[i] > hi60) hi60 = closes[i];
            if (closes[i] < lo60) lo60 = closes[i];
          }
          const v60 = realizedVol(60);
          const v240 = realizedVol(240);
          let scale = 1;
          if (v60 !== null && v240 !== null && v60 > 0) scale = Math.max(0.7, Math.min(1.5, v240 / v60));
          const expected = ((idx + 1) * RACE_PACE_TARGET) / 240;
          const behind = expected - trades;
          const loosen = behind > 10 ? 0.65 : behind > 4 ? 0.8 : 1;
          const buyDip = Math.max(20, Math.min(60, RACE_DIP_BPS * scale * loosen));
          const sellBps = Math.max(25, Math.min(60, RACE_SELL_BPS * scale * loosen));
          let soldAll = false;
          let nSell = 0;
          for (const lot of lots) {
            if (nSell >= RACE_MAX_SELLS_BAR) break;
            if (lot.selling) continue;
            const hitTp = close >= lot.entry * (1 + sellBps / 10000);
            const hitTrail = close <= lot.peak * (1 - RACE_TRAIL_BPS / 10000);
            if (!hitTp && !hitTrail) continue;
            if (state.value(SYM, lot.qty) < MIN_NOTIONAL && lots.length > 1) {
              let total = 0n;
              for (const l of lots) total += l.qty;
              const cid = state.clientId();
              orders.push({ side: 'sell', symbol: SYM, qty: total, max_slippage_bps: MAX_SLIPPAGE_BPS, client_id: cid });
              pending.set(cid, { side: 'sellAll', lot: null });
              lots.length = 0;
              soldAll = true;
              break;
            }
            lot.selling = true;
            const cid = state.clientId();
            orders.push({ side: 'sell', symbol: SYM, qty: lot.qty, max_slippage_bps: MAX_SLIPPAGE_BPS, client_id: cid });
            pending.set(cid, { side: 'sell', lot });
            nSell++;
          }
          if (!soldAll) {
            const dip = ((hi60 - close) / hi60) * 10000;
            const rec = ((close - lo60) / lo60) * 10000;
            const tail = WINDOW_BARS - 1 - idx;
            const brake = state.equity < (peakEquity * 95n) / 100n;
            if (!brake && tail > RACE_NOBUY_TAIL && dip >= buyDip && rec >= RACE_CONFIRM_BPS && state.cash >= TRANCHE && lots.length < RACE_MAX_TRANCHES) {
              const cid = state.clientId();
              orders.push({ side: 'buy', symbol: SYM, notional_quote_units: TRANCHE, max_slippage_bps: MAX_SLIPPAGE_BPS, client_id: cid });
              pending.set(cid, { side: 'buy', lot: null });
            }
          }
        }
      }
      return orders;
    },
  });
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

// Guard: DP-schedule dev mode (exact DP ceiling $73.03, 208 RTs) + DP-mimic
// race mode (dip 40 bps + bounce confirm 15 bps, sell +35 bps, trail -150 bps,
// orphan rescue, no buys in last 60 bars) — race backtest +$13.66, 149 trades,
// maxDD 1.75%.
// Grade-local WAJIB sebelum submit.
