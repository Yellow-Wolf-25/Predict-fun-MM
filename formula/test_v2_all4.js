const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const BASE_DIR = 'C:/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/Predict_Latency_Arb';
const DATA_DIR = path.join(BASE_DIR, 'data');
const DATA_64H_DIR = path.join(BASE_DIR, 'ml_models', 'data_64h');
const SEC_PER_YEAR = 365 * 86400;

function erf(x) {
  const s = x >= 0 ? 1 : -1;
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x));
}
const normCdf = z => 0.5 * (1 + erf(z / Math.SQRT2));

function bsExact(S, K, secLeft, sigmaAnn) {
  if (secLeft <= 0.05) return S > K ? 0.995 : (S < K ? 0.005 : 0.5);
  const T = secLeft / SEC_PER_YEAR;
  const volT = sigmaAnn * Math.sqrt(T);
  if (volT <= 1e-12) return S > K ? 0.995 : 0.005;
  const z = (Math.log(S / K) - 0.5 * sigmaAnn * sigmaAnn * T) / volT;
  return normCdf(z);
}

function bsFromBp(distBp, secLeft, sigmaAnn) {
  if (secLeft <= 0.05) return distBp > 0 ? 0.995 : (distBp < 0 ? 0.005 : 0.5);
  const ratio = 1 + distBp / 10000;
  if (ratio <= 0) return 0.005;
  const T = secLeft / SEC_PER_YEAR;
  const volT = sigmaAnn * Math.sqrt(T);
  const z = (Math.log(ratio) - 0.5 * sigmaAnn * sigmaAnn * T) / volT;
  return normCdf(z);
}

function impliedSigma(S, K, secLeft, mid) {
  if (mid <= 0.03 || mid >= 0.97 || secLeft <= 2) return null;
  if ((S > K && mid <= 0.50) || (S < K && mid >= 0.50)) return null;
  let lo = 0.08, hi = 3.0;
  for (let i = 0; i < 24; i++) {
    const m = 0.5 * (lo + hi);
    const p = bsExact(S, K, secLeft, m);
    if ((S > K && p > mid) || (S < K && p < mid)) lo = m;
    else hi = m;
  }
  return 0.5 * (lo + hi);
}

function impliedSigmaBp(distBp, secLeft, mid) {
  if (mid <= 0.03 || mid >= 0.97 || secLeft <= 2) return null;
  if ((distBp > 0 && mid <= 0.50) || (distBp < 0 && mid >= 0.50)) return null;
  let lo = 0.08, hi = 3.0;
  for (let i = 0; i < 24; i++) {
    const m = 0.5 * (lo + hi);
    const p = bsFromBp(distBp, secLeft, m);
    if ((distBp > 0 && p > mid) || (distBp < 0 && p < mid)) lo = m;
    else hi = m;
  }
  return 0.5 * (lo + hi);
}

function clamp(x, lo, hi) { return Math.max(lo, Math.min(hi, x)); }

function safeGunzip(filePath) {
  const raw = fs.readFileSync(filePath);
  try {
    return zlib.gunzipSync(raw).toString('utf8');
  } catch (_) {
    const chunks = [];
    const g = zlib.createGunzip();
    g.on('data', c => chunks.push(c));
    g.on('error', () => {});
    try { g.write(raw); g.flush(); } catch (_) {}
    const t = Buffer.concat(chunks).toString('utf8');
    const nl = t.lastIndexOf('\n');
    return nl > 0 ? t.slice(0, nl) : t;
  }
}

function newStats() {
  return {
    n: 0, sumAbs: 0, sumSq: 0,
    inSprd: 0, w05: 0, w1: 0, w2: 0,
    exactBid: 0, exactAsk: 0, exactBoth: 0,
    bidW1: 0, askW1: 0,
    shieldActive: 0, quotedN: 0,
    // Adverse selection sim: if our bid >= next_ask or our ask <= next_bid, we got filled!
    // Check markout 1 tick later (did mid move against us?)
    fillsTotal: 0, fillsAdverse: 0, sumMarkoutC: 0,
  };
}

function recordPred(st, predMid, ub, ua, spreadPrev, shielded, nextMid) {
  const actualMid = 0.5 * (ub + ua);
  const err = predMid - actualMid;
  const absErr = Math.abs(err);
  st.n++;
  st.sumAbs += absErr;
  st.sumSq += err * err;
  if (predMid >= ub - 1e-9 && predMid <= ua + 1e-9) st.inSprd++;
  if (absErr <= 0.005 + 1e-9) st.w05++;
  if (absErr <= 0.01 + 1e-9) st.w1++;
  if (absErr <= 0.02 + 1e-9) st.w2++;

  // Best bid/ask prediction (for 1c book: floor/ceil; for wider book: half-spread)
  const halfS = Math.max(0.005, (spreadPrev || 0.01) / 2);
  let pBid = clamp(Math.floor((predMid - halfS + 0.0050001) * 100) / 100, 0.01, 0.98);
  let pAsk = clamp(Math.ceil((predMid + halfS - 0.0050001) * 100) / 100, 0.02, 0.99);
  if (pAsk <= pBid) pAsk = Math.min(0.99, Math.round((pBid + 0.01) * 100) / 100);

  const bErr = Math.abs(pBid - ub);
  const aErr = Math.abs(pAsk - ua);
  if (bErr < 1e-6) st.exactBid++;
  if (aErr < 1e-6) st.exactAsk++;
  if (bErr < 1e-6 && aErr < 1e-6) st.exactBoth++;
  if (bErr <= 0.01 + 1e-6) st.bidW1++;
  if (aErr <= 0.01 + 1e-6) st.askW1++;

  if (shielded) {
    st.shieldActive++;
  } else if (nextMid !== null) {
    st.quotedN++;
    // Simulate passive fill on next tick if price crosses our resting quote
    if (nextMid <= pBid - 0.0049) {
      st.fillsTotal++;
      const markout = (nextMid - pBid) * 100; // negative = adverse
      st.sumMarkoutC += markout;
      if (markout < -0.5) st.fillsAdverse++;
    } else if (nextMid >= pAsk + 0.0049) {
      st.fillsTotal++;
      const markout = (pAsk - nextMid) * 100;
      st.sumMarkoutC += markout;
      if (markout < -0.5) st.fillsAdverse++;
    }
  }
}

function printStats(label, st) {
  const mae = (st.sumAbs / st.n) * 100;
  const rmse = Math.sqrt(st.sumSq / st.n) * 100;
  const inS = (st.inSprd / st.n) * 100;
  const w1 = (st.w1 / st.n) * 100;
  const w2 = (st.w2 / st.n) * 100;
  const exBoth = (st.exactBoth / st.n) * 100;
  const bidW1 = (st.bidW1 / st.n) * 100;
  console.log(
    `${label.padEnd(38)} | N=${String(st.n).padStart(5)} | MAE=${mae.toFixed(2).padStart(5)}c | RMSE=${rmse.toFixed(2).padStart(5)}c | ` +
    `InSprd=${inS.toFixed(1).padStart(5)}% | <=1c=${w1.toFixed(1).padStart(5)}% | <=2c=${w2.toFixed(1).padStart(5)}% | ` +
    `ExactB&A=${exBoth.toFixed(1).padStart(5)}% | Bid<=1c=${bidW1.toFixed(1).padStart(5)}%`
  );
}

// =====================================================================
// DATASET A: ticks_v1..v5.csv (has spot + binance_perp + exact strikes)
// =====================================================================
const strikeMap = new Map();
for (const rf of fs.readdirSync(DATA_DIR).filter(f => f.startsWith('rounds') && f.endsWith('.csv')).sort()) {
  const lines = fs.readFileSync(path.join(DATA_DIR, rf), 'utf8').trim().split('\n');
  const h = lines[0].split(','), ix = Object.fromEntries(h.map((k, i) => [k.trim(), i]));
  for (let i = 1; i < lines.length; i++) {
    const c = lines[i].split(',');
    if (c[ix.round_id] && Number(c[ix.strike]) > 0) strikeMap.set(c[ix.round_id], Number(c[ix.strike]));
  }
}

const ticksA = [];
for (const tf of fs.readdirSync(DATA_DIR).filter(f => f.startsWith('ticks') && f.endsWith('.csv')).sort()) {
  const lines = fs.readFileSync(path.join(DATA_DIR, tf), 'utf8').trim().split('\n');
  const h = lines[0].split(','), ix = Object.fromEntries(h.map((k, i) => [k.trim(), i]));
  for (let i = 1; i < lines.length; i++) {
    const c = lines[i].split(',');
    const rid = c[ix.round_id], K = strikeMap.get(rid);
    if (!K) continue;
    const ts = Number(c[ix.ts]), sec = Number(c[ix.sec_left]);
    const spot = Number(c[ix.spot]), perp = Number(c[ix.binance_perp]);
    const ub = Number(c[ix.up_bid]), ua = Number(c[ix.up_ask]);
    if (!Number.isFinite(spot) || !Number.isFinite(perp) || ub <= 0 || ua >= 1 || ua <= ub) continue;
    ticksA.push({ file: tf, rid, ts, sec, spot, perp, K, ub, ua, mid: 0.5 * (ub + ua), spread: ua - ub });
  }
}

console.log('==================================================================================================================');
console.log('DATASET A (ticks_v1..v5.csv — 50 rounds, 2s ticks with Spot + Binance Perp)');
console.log('==================================================================================================================');

// Sweep Perp weight (wPerp) and Delta-damping (beta) strictly causally!
function runDatasetA({ wPerp = 0.0, alphaIv = 0.20, betaDelta = 1.0, anchorBlend = 0.0, useShield = false }) {
  const stAll = newStats();
  const stNoShield = newStats();
  const stMoved = newStats();
  const stEndgame = newStats();
  const stMain = newStats();

  let emaSig = 0.45;
  let basisEma = null;
  let emaOff = 0.0;

  for (let i = 0; i < ticksA.length; i++) {
    const cur = ticksA[i];
    const prev = i > 0 ? ticksA[i - 1] : null;
    const next = (i + 1 < ticksA.length && ticksA[i + 1].rid === cur.rid) ? ticksA[i + 1] : null;

    if (basisEma === null) basisEma = cur.perp - cur.spot;
    // Causal basis-corrected effective price S_eff:
    // uses PREVIOUS basisEma so we don't leak current spot into perp adjustment!
    const perpAdj = cur.perp - basisEma;
    const sEffNow = (1 - wPerp) * cur.spot + wPerp * perpAdj;

    if (prev && prev.rid === cur.rid && cur.file === prev.file) {
      const sEffPrev = prev.sEff;
      const pBsNow = bsExact(sEffNow, cur.K, cur.sec, emaSig);
      const pBsPrev = bsExact(sEffPrev, cur.K, prev.sec, emaSig);
      const dBs = (pBsNow - pBsPrev) * betaDelta;

      // Book-anchored Delta+Theta blended slightly toward (BS + emaOff) to prevent drift
      const pAnchor = prev.mid + dBs;
      const pLevel = pBsNow + emaOff;
      const predMid = clamp((1 - anchorBlend) * pAnchor + anchorBlend * pLevel, 0.015, 0.985);

      // Fix D shield: pull quotes in last 20s OR if |dPerp| > 1.5 bps in 2s
      const dPerpBp = Math.abs(cur.perp - prev.perp) / cur.spot * 10000;
      const shielded = useShield && (cur.sec < 20 || dPerpBp > 2.5);

      recordPred(stAll, predMid, cur.ub, cur.ua, prev.spread, shielded, next ? next.mid : null);
      if (!shielded) recordPred(stNoShield, predMid, cur.ub, cur.ua, prev.spread, false, next ? next.mid : null);
      if (Math.abs(cur.mid - prev.mid) >= 0.009) recordPred(stMoved, predMid, cur.ub, cur.ua, prev.spread, shielded, null);
      if (cur.sec < 30) recordPred(stEndgame, predMid, cur.ub, cur.ua, prev.spread, shielded, null);
      else recordPred(stMain, predMid, cur.ub, cur.ua, prev.spread, shielded, null);
    } else {
      emaOff = 0.0;
    }

    // Store causal sEff for next step, then update EMAs AFTER scoring
    cur.sEff = sEffNow;
    basisEma = 0.90 * basisEma + 0.10 * (cur.perp - cur.spot);
    const iv = impliedSigma(cur.spot, cur.K, cur.sec, cur.mid);
    if (iv && iv >= 0.12 && iv <= 2.5) emaSig = (1 - alphaIv) * emaSig + alphaIv * iv;
    const rawP = bsExact(cur.spot, cur.K, cur.sec, emaSig);
    emaOff = 0.70 * emaOff + 0.30 * (cur.mid - rawP);
  }
  return { stAll, stNoShield, stMoved, stEndgame, stMain };
}

// Baseline & Ablation Ladder
printStats('0. Raw BS (sigma=0.50, Spot)', (() => {
  const st = newStats();
  for (let i = 1; i < ticksA.length; i++) {
    const cur = ticksA[i], prev = ticksA[i - 1];
    if (cur.rid !== prev.rid) continue;
    recordPred(st, bsExact(cur.spot, cur.K, cur.sec, 0.50), cur.ub, cur.ua, prev.spread, false, null);
  }
  return st;
})());

printStats('1. +Fix A (EMA Implied Vol)', runDatasetA({ wPerp: 0.0, betaDelta: 1.0, anchorBlend: 1.0 }).stAll);
printStats('2. +Fix B (Book-Anchored Delta+Theta)', runDatasetA({ wPerp: 0.0, betaDelta: 1.0, anchorBlend: 0.0 }).stAll);
printStats('3. +Fix C (Add Basis-Adj Perp w=0.5)', runDatasetA({ wPerp: 0.5, betaDelta: 1.0, anchorBlend: 0.0 }).stAll);
printStats('3b.+Fix C (Pure Basis-Adj Perp w=1.0)', runDatasetA({ wPerp: 1.0, betaDelta: 1.0, anchorBlend: 0.0 }).stAll);
printStats('3c.+Fix C (w=0.8, damped beta=0.85)', runDatasetA({ wPerp: 0.8, betaDelta: 0.85, anchorBlend: 0.05 }).stAll);

// Find best causal combo on Dataset A
let bestCfg = null, bestMae = 999;
for (const wPerp of [0.0, 0.3, 0.5, 0.7, 0.85, 1.0]) {
  for (const betaDelta of [0.6, 0.75, 0.85, 1.0]) {
    for (const anchorBlend of [0.0, 0.05, 0.15]) {
      const r = runDatasetA({ wPerp, betaDelta, anchorBlend, useShield: true });
      const mae = (r.stAll.sumAbs / r.stAll.n) * 100;
      if (mae < bestMae) { bestMae = mae; bestCfg = { wPerp, betaDelta, anchorBlend, r }; }
    }
  }
}
console.log(`\nBest All-4 Config on Dataset A: wPerp=${bestCfg.wPerp}, betaDelta=${bestCfg.betaDelta}, anchorBlend=${bestCfg.anchorBlend}`);
printStats('4. ALL 4 COMBINED (Full)', bestCfg.r.stAll);
printStats('   - When Shield ALLOWS quoting', bestCfg.r.stNoShield);
printStats('   - Main round (sec_left >= 30s)', bestCfg.r.stMain);
printStats('   - Endgame (sec_left < 30s)', bestCfg.r.stEndgame);
printStats('   - On ticks where book MOVED >= 1c', bestCfg.r.stMoved);

// Compare adverse selection WITH vs WITHOUT Fix D shield
const noShieldRun = runDatasetA({ wPerp: bestCfg.wPerp, betaDelta: bestCfg.betaDelta, anchorBlend: bestCfg.anchorBlend, useShield: false });
const shieldRun = bestCfg.r;
console.log(`\nFix D Adverse-Selection Check (Dataset A):`);
console.log(`  Without Shield: ${noShieldRun.stAll.fillsTotal} passive fills | Adverse=${(noShieldRun.stAll.fillsAdverse / Math.max(1, noShieldRun.stAll.fillsTotal) * 100).toFixed(1)}% | Avg 1-tick markout=${(noShieldRun.stAll.sumMarkoutC / Math.max(1, noShieldRun.stAll.fillsTotal)).toFixed(2)}c`);
console.log(`  With Shield:    ${shieldRun.stAll.fillsTotal} passive fills (${(shieldRun.stAll.shieldActive / shieldRun.stAll.n * 100).toFixed(1)}% ticks paused) | Adverse=${(shieldRun.stAll.fillsAdverse / Math.max(1, shieldRun.stAll.fillsTotal) * 100).toFixed(1)}% | Avg 1-tick markout=${(shieldRun.stAll.sumMarkoutC / Math.max(1, shieldRun.stAll.fillsTotal)).toFixed(2)}c`);

// =====================================================================
// DATASET B: 64h ml_models/data_64h (81,671 snapshots across 721 rounds)
// =====================================================================
console.log('\n==================================================================================================================');
console.log('DATASET B (64h ml_models/data_64h — 721 rounds, 81,671 snapshots)');
console.log('==================================================================================================================');

const filesB = fs.readdirSync(DATA_64H_DIR).filter(f => f.endsWith('.csv.gz')).sort();
const stB_raw = newStats();
const stB_iv = newStats();
const stB_all4 = newStats();
const stB_all4_quiet = newStats();
const stB_all4_moved = newStats();

let emaSigB = 0.80;
let emaOffB = 0.0;
let prevB = null;

for (const file of filesB) {
  const text = safeGunzip(path.join(DATA_64H_DIR, file));
  const lines = text.split('\n');
  if (lines.length < 2) continue;
  const h = lines[0].split(','), ix = Object.fromEntries(h.map((k, i) => [k.trim(), i]));
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i]) continue;
    const c = lines[i].split(',');
    const rid = c[ix.round_slug];
    const dir = Number(c[ix.dir_sign]);
    const distBp = Number(c[ix.dist_to_strike_dir_bp]) * dir;
    const sec = Number(c[ix.sec_left]);
    const ba = Number(c[ix.buy_ask_t0]);
    const sp = Number(c[ix.yes_spread_t0]);
    const mv = Number(c[ix.max_abs_move_bp_250ms]);
    const perpMinusSpot250 = -Number(c[ix.spot_minus_perp_dir_250ms]) * dir; // signed perp lead over spot in last 250ms
    const imb = Number(c[ix.predict_depth5_imbalance]);

    let ub, ua;
    if (c[ix.buy_outcome] === 'YES') { ua = ba; ub = ba - sp; }
    else if (c[ix.buy_outcome] === 'NO') { ub = 1 - ba; ua = ub + sp; }
    else continue;
    if (!Number.isFinite(distBp) || ub <= 0.001 || ua >= 0.999 || ua < ub - 1e-6 || sec <= 0 || sec > 300) continue;
    const mid = 0.5 * (ub + ua);

    // Raw BS (sigma=0.50)
    recordPred(stB_raw, bsFromBp(distBp, sec, 0.50), ub, ua, sp, false, null);

    // Fix A: EMA Implied Vol BS
    const pIv = bsFromBp(distBp, sec, emaSigB);
    recordPred(stB_iv, pIv, ub, ua, sp, false, null);

    // Fixes A + B + C + D (within same round)
    if (prevB && prevB.rid === rid) {
      // Fix C: adjust distBp slightly for perp lead (only 30% weight since book hasn't fully caught up to 250ms spike)
      const distEff = distBp + 0.15 * (Number.isFinite(perpMinusSpot250) ? perpMinusSpot250 : 0);
      const dBs = (bsFromBp(distEff, sec, emaSigB) - bsFromBp(prevB.distBp, prevB.sec, emaSigB)) * 0.80;
      // Add tiny book-imbalance microprice nudge (0.3c max)
      const imbNudge = Number.isFinite(imb) ? clamp(imb * 0.003, -0.004, 0.004) : 0;
      const pAnchor = prevB.mid + dBs + imbNudge;
      const pLevel = pIv + emaOffB;
      const predAll4 = clamp(0.92 * pAnchor + 0.08 * pLevel, 0.01, 0.99);

      const shielded = (sec < 20 || mv > 3.0);
      recordPred(stB_all4, predAll4, ub, ua, prevB.sp, shielded, null);
      if (!shielded) recordPred(stB_all4_quiet, predAll4, ub, ua, prevB.sp, false, null);
      if (Math.abs(mid - prevB.mid) >= 0.009) recordPred(stB_all4_moved, predAll4, ub, ua, prevB.sp, shielded, null);
    } else {
      emaOffB = 0.0;
    }

    // Causal updates AFTER scoring
    const iv = impliedSigmaBp(distBp, sec, mid);
    if (iv && iv >= 0.15 && iv <= 2.5) emaSigB = 0.92 * emaSigB + 0.08 * iv;
    emaOffB = 0.80 * emaOffB + 0.20 * (mid - bsFromBp(distBp, sec, emaSigB));
    prevB = { rid, distBp, sec, mid, sp };
  }
}

printStats('0. Raw BS (sigma=0.50 fixed)', stB_raw);
printStats('1. +Fix A (Causal EMA Implied Vol)', stB_iv);
printStats('4. ALL 4 COMBINED (Full 64h)', stB_all4);
printStats('   - When Shield ALLOWS (sec>=20,quiet)', stB_all4_quiet);
printStats('   - On snapshots where book MOVED>=1c', stB_all4_moved);
