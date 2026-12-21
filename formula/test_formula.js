const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const BASE_DIR = 'C:/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/Predict_Latency_Arb';
const DATA_DIR = path.join(BASE_DIR, 'data');
const DATA_64H_DIR = path.join(BASE_DIR, 'ml_models', 'data_64h');

const SEC_PER_YEAR = 365 * 24 * 3600; // 525,600 minutes = 31,536,000 sec

// Abramowitz & Stegun 7.1.26 erf approximation (max error 1.5e-7)
function erf(x) {
  const sign = x >= 0 ? 1 : -1;
  x = Math.abs(x);
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const p = 0.3275911;
  const t = 1.0 / (1.0 + p * x);
  const y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-x * x);
  return sign * y;
}

function normCdf(z) {
  return 0.5 * (1.0 + erf(z / Math.SQRT2));
}

function bsExact(S, K, secLeft, sigmaAnn) {
  if (secLeft <= 0) return S > K ? 1 : (S < K ? 0 : 0.5);
  if (sigmaAnn <= 0) return S > K ? 1 : (S < K ? 0 : 0.5);
  const T = secLeft / SEC_PER_YEAR;
  const volT = sigmaAnn * Math.sqrt(T);
  const z = (Math.log(S / K) - 0.5 * sigmaAnn * sigmaAnn * T) / volT;
  return normCdf(z);
}

function bsSimple(S, K, secLeft, sigmaAnn) {
  if (secLeft <= 0) return S > K ? 1 : (S < K ? 0 : 0.5);
  if (sigmaAnn <= 0) return S > K ? 1 : (S < K ? 0 : 0.5);
  const T = secLeft / SEC_PER_YEAR;
  const volT = sigmaAnn * Math.sqrt(T);
  const z = ((S - K) / S) / volT;
  return normCdf(z);
}

// Using relative bp distance: distBp = (S - K) / K * 10000
function bsExactFromBp(distBp, secLeft, sigmaAnn) {
  if (secLeft <= 0) return distBp > 0 ? 1 : (distBp < 0 ? 0 : 0.5);
  if (sigmaAnn <= 0) return distBp > 0 ? 1 : (distBp < 0 ? 0 : 0.5);
  const ratio = 1 + distBp / 10000;
  if (ratio <= 0) return 0;
  const T = secLeft / SEC_PER_YEAR;
  const volT = sigmaAnn * Math.sqrt(T);
  const z = (Math.log(ratio) - 0.5 * sigmaAnn * sigmaAnn * T) / volT;
  return normCdf(z);
}

function bsSimpleFromBp(distBp, secLeft, sigmaAnn) {
  if (secLeft <= 0) return distBp > 0 ? 1 : (distBp < 0 ? 0 : 0.5);
  if (sigmaAnn <= 0) return distBp > 0 ? 1 : (distBp < 0 ? 0 : 0.5);
  const ratio = 1 + distBp / 10000;
  const T = secLeft / SEC_PER_YEAR;
  const volT = sigmaAnn * Math.sqrt(T);
  const z = ((distBp / 10000) / ratio) / volT;
  return normCdf(z);
}

function computeMetrics(rows, predFn) {
  let n = 0;
  let sumAbs = 0;
  let sumSq = 0;
  let sumErr = 0;
  let sumY = 0;
  let sumP = 0;
  let insideSpread = 0;
  let within1c = 0;
  let within2c = 0;
  let within5c = 0;
  let crossBook = 0; // post-only bid >= ask or ask <= bid with 1c half-spread
  let exactQuoteMatch = 0; // bid==up_bid && ask==up_ask with 1c half-spread
  const ys = [];
  const ps = [];

  for (const r of rows) {
    const p = predFn(r);
    if (p === null || Number.isNaN(p)) continue;
    const y = r.up_mid;
    const err = p - y;
    const absErr = Math.abs(err);
    n++;
    sumAbs += absErr;
    sumSq += err * err;
    sumErr += err;
    sumY += y;
    sumP += p;
    ys.push(y);
    ps.push(p);

    if (p >= r.up_bid - 1e-9 && p <= r.up_ask + 1e-9) insideSpread++;
    if (absErr <= 0.01) within1c++;
    if (absErr <= 0.02) within2c++;
    if (absErr <= 0.05) within5c++;

    // Simulate quoting at round(F - 0.01) / round(F + 0.01)
    const qBid = Math.max(0.01, Math.min(0.99, Math.round((p - 0.01) * 100) / 100));
    const qAsk = Math.max(0.01, Math.min(0.99, Math.round((p + 0.01) * 100) / 100));
    if (qBid >= r.up_ask - 1e-9 || qAsk <= r.up_bid + 1e-9) crossBook++;
    if (Math.abs(qBid - r.up_bid) < 1e-9 && Math.abs(qAsk - r.up_ask) < 1e-9) exactQuoteMatch++;
  }

  if (n === 0) return null;
  const meanY = sumY / n;
  const meanP = sumP / n;
  let ssTot = 0, cov = 0, varP = 0;
  for (let i = 0; i < n; i++) {
    const dy = ys[i] - meanY;
    const dp = ps[i] - meanP;
    ssTot += dy * dy;
    cov += dy * dp;
    varP += dp * dp;
  }
  const r2 = ssTot > 0 ? 1 - sumSq / ssTot : 0;
  const corr = (ssTot > 0 && varP > 0) ? cov / Math.sqrt(ssTot * varP) : 0;

  return {
    n,
    mae_c: (sumAbs / n) * 100,
    rmse_c: Math.sqrt(sumSq / n) * 100,
    bias_c: (sumErr / n) * 100,
    r2,
    corr,
    inside_spread_pct: (insideSpread / n) * 100,
    within1c_pct: (within1c / n) * 100,
    within2c_pct: (within2c / n) * 100,
    within5c_pct: (within5c / n) * 100,
    cross_book_pct: (crossBook / n) * 100,
    exact_quote_pct: (exactQuoteMatch / n) * 100,
  };
}

function fmtRow(label, m) {
  if (!m) return `${label}: N=0`;
  return (
    `${label.padEnd(30)} | N=${String(m.n).padStart(6)} | ` +
    `MAE=${m.mae_c.toFixed(2).padStart(5)}c | RMSE=${m.rmse_c.toFixed(2).padStart(5)}c | ` +
    `Bias=${(m.bias_c >= 0 ? '+' : '') + m.bias_c.toFixed(2)}c | ` +
    `R2=${m.r2.toFixed(4)} | Corr=${m.corr.toFixed(4)} | ` +
    `InSprd=${m.inside_spread_pct.toFixed(1).padStart(5)}% | <=2c=${m.within2c_pct.toFixed(1).padStart(5)}% | ` +
    `<=5c=${m.within5c_pct.toFixed(1).padStart(5)}% | Cross@1c=${m.cross_book_pct.toFixed(1).padStart(5)}%`
  );
}

// ============================================================
// 1. DATASET A: ticks_v1..v5.csv joined with rounds*.csv for exact signed strike
// ============================================================
function loadDatasetA() {
  // First load exact strikes and winning_side from all rounds*.csv
  const strikeMap = new Map();
  const winMap = new Map();
  const roundFiles = fs.readdirSync(DATA_DIR).filter(f => f.startsWith('rounds') && f.endsWith('.csv')).sort();
  for (const rf of roundFiles) {
    const lines = fs.readFileSync(path.join(DATA_DIR, rf), 'utf8').trim().split('\n');
    const header = lines[0].split(',');
    const idx = Object.fromEntries(header.map((h, i) => [h.trim(), i]));
    for (let i = 1; i < lines.length; i++) {
      const cols = lines[i].split(',');
      const rid = cols[idx.round_id];
      const strike = Number(cols[idx.strike]);
      const win = cols[idx.winning_side];
      if (rid && Number.isFinite(strike) && strike > 0) {
        strikeMap.set(rid, strike);
        if (win === 'UP' || win === 'DOWN') winMap.set(rid, win);
      }
    }
  }

  const files = fs.readdirSync(DATA_DIR).filter(f => f.startsWith('ticks') && f.endsWith('.csv')).sort();
  const rows = [];
  let missingStrike = 0;
  for (const file of files) {
    const lines = fs.readFileSync(path.join(DATA_DIR, file), 'utf8').trim().split('\n');
    const header = lines[0].split(',');
    const idx = Object.fromEntries(header.map((h, i) => [h.trim(), i]));
    const fileRows = [];
    for (let i = 1; i < lines.length; i++) {
      const cols = lines[i].split(',');
      const round_id = cols[idx.round_id];
      const strike = strikeMap.get(round_id);
      if (!strike) { missingStrike++; continue; }
      const ts = Number(cols[idx.ts]);
      const sec_left = Number(cols[idx.sec_left]);
      const spot = Number(cols[idx.spot]);
      const perp = Number(cols[idx.binance_perp]);
      const up_bid = Number(cols[idx.up_bid]);
      const up_ask = Number(cols[idx.up_ask]);
      const down_bid = Number(cols[idx.down_bid]);
      const down_ask = Number(cols[idx.down_ask]);
      const sigma_1s = Number(cols[idx.sigma]);    // 1-sec dollar std dev
      if (!Number.isFinite(spot) || !Number.isFinite(up_bid) || !Number.isFinite(up_ask)) continue;
      if (up_bid <= 0 || up_ask >= 1 || up_ask <= up_bid) continue;
      const distance = spot - strike; // exact SIGNED distance!
      const up_mid = (up_bid + up_ask) / 2;
      const spread = up_ask - up_bid;
      fileRows.push({
        file, round_id, ts, sec_left, spot, perp, strike, distance,
        sigma_1s, up_bid, up_ask, down_bid, down_ask, up_mid, spread,
        winning_side: winMap.get(round_id) || null,
        s_1m_15: null, s_1m_30: null,
      });
    }
    // Compute rolling 1-minute return std dev (15-min and 30-min lookback) per file
    // Sample 1-minute bars from the file's ticks
    const oneMinPrices = [];
    let lastMinBucket = -1;
    for (const r of fileRows) {
      const bucket = Math.floor(r.ts / 60000);
      if (bucket !== lastMinBucket) {
        oneMinPrices.push({ bucket, spot: r.spot });
        lastMinBucket = bucket;
      }
      // compute 1-min log returns from last N consecutive/available 1m buckets
      const computeRollingS = (lookbackMin) => {
        const minBucket = bucket - lookbackMin;
        const recent = oneMinPrices.filter(p => p.bucket >= minBucket && p.bucket <= bucket);
        if (recent.length < 5) return null;
        const rets = [];
        for (let k = 1; k < recent.length; k++) {
          const dtMin = recent[k].bucket - recent[k - 1].bucket;
          if (dtMin >= 1 && dtMin <= 3) {
            const ret = Math.log(recent[k].spot / recent[k - 1].spot) / Math.sqrt(dtMin);
            rets.push(ret);
          }
        }
        if (rets.length < 4) return null;
        const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
        const variance = rets.reduce((a, b) => a + (b - mean) ** 2, 0) / (rets.length - 1);
        return Math.sqrt(variance); // per-minute return std dev
      };
      r.s_1m_15 = computeRollingS(15);
      r.s_1m_30 = computeRollingS(30);
    }
    rows.push(...fileRows);
  }
  return rows;
}

// ============================================================
// 2. DATASET B: ml_models/data_64h/*.csv.gz (64h snapshots)
// ============================================================
function safeGunzip(filePath) {
  const raw = fs.readFileSync(filePath);
  try {
    return zlib.gunzipSync(raw).toString('utf8');
  } catch (e) {
    // Handle truncated gzip stream gracefully
    const chunks = [];
    const gunzip = zlib.createGunzip();
    gunzip.on('data', c => chunks.push(c));
    gunzip.on('error', () => {});
    try {
      gunzip.write(raw);
      gunzip.flush();
    } catch (_) {}
    const text = Buffer.concat(chunks).toString('utf8');
    const lastNl = text.lastIndexOf('\n');
    return lastNl > 0 ? text.slice(0, lastNl) : text;
  }
}

function loadDatasetB() {
  const files = fs.readdirSync(DATA_64H_DIR).filter(f => f.endsWith('.csv.gz')).sort();
  const rows = [];
  let rawCount = 0;
  let badDirCheck = 0;
  for (const file of files) {
    const text = safeGunzip(path.join(DATA_64H_DIR, file));
    const lines = text.split('\n');
    if (lines.length < 2) continue;
    const header = lines[0].split(',');
    const idx = Object.fromEntries(header.map((h, i) => [h.trim(), i]));
    for (let i = 1; i < lines.length; i++) {
      if (!lines[i]) continue;
      rawCount++;
      const cols = lines[i].split(',');
      const t0_ms = Number(cols[idx.t0_ms]);
      const round_slug = cols[idx.round_slug];
      const buy_outcome = cols[idx.buy_outcome]; // YES or NO
      const dir_sign = Number(cols[idx.dir_sign]); // +1 for UP/YES, -1 for DOWN/NO
      const dist_dir_bp = Number(cols[idx.dist_to_strike_dir_bp]);
      const sec_left = Number(cols[idx.sec_left]);
      const buy_ask = Number(cols[idx.buy_ask_t0]);
      const yes_spread = Number(cols[idx.yes_spread_t0]);
      const rv_5s_bp = Number(cols[idx.realized_vol_5s_bp]);
      const rv_30s_bp = Number(cols[idx.realized_vol_30s_bp]);

      if (!Number.isFinite(dist_dir_bp) || !Number.isFinite(sec_left) || !Number.isFinite(buy_ask) || !Number.isFinite(yes_spread)) continue;
      if (sec_left <= 0 || sec_left > 300) continue;

      // Reconstruct YES (Up) bid & ask:
      // If buy_outcome == YES: up_ask = buy_ask, up_bid = buy_ask - yes_spread
      // If buy_outcome == NO:  no_ask = buy_ask => up_bid = 1 - no_ask, up_ask = up_bid + yes_spread
      let up_bid, up_ask;
      if (buy_outcome === 'YES') {
        up_ask = buy_ask;
        up_bid = buy_ask - yes_spread;
      } else if (buy_outcome === 'NO') {
        up_bid = 1 - buy_ask;
        up_ask = up_bid + yes_spread;
      } else {
        continue;
      }
      if (up_bid <= 0.001 || up_ask >= 0.999 || up_ask < up_bid - 1e-6) continue;
      const up_mid = (up_bid + up_ask) / 2;
      // Signed distance of spot from strike: positive when S > K
      const dist_bp = dist_dir_bp * dir_sign;
      if ((dist_bp > 15 && up_mid < 0.35) || (dist_bp < -15 && up_mid > 0.65)) badDirCheck++;

      rows.push({
        t0_ms, round_slug, dist_bp, sec_left, up_bid, up_ask, up_mid,
        spread: yes_spread, rv_5s_bp, rv_30s_bp, buy_outcome
      });
    }
  }
  return { rows, rawCount, badDirCheck };
}

console.log('=== LOADING DATASET A (ticks_v1..v5.csv) ===');
const dataA = loadDatasetA();
const roundsA = new Set(dataA.map(r => r.round_id)).size;
const avgSpreadA = dataA.reduce((a, r) => a + r.spread, 0) / dataA.length;
console.log(`Loaded ${dataA.length} ticks across ${roundsA} rounds | Avg Up spread: ${(avgSpreadA * 100).toFixed(2)}c`);

// Check exact vs simplified difference
let maxDiffExactSimple = 0;
for (const r of dataA) {
  const p1 = bsExact(r.spot, r.strike, r.sec_left, 0.50);
  const p2 = bsSimple(r.spot, r.strike, r.sec_left, 0.50);
  maxDiffExactSimple = Math.max(maxDiffExactSimple, Math.abs(p1 - p2));
}
console.log(`Max |BS_exact - BS_simple| across all ticks (sigma=0.50): ${(maxDiffExactSimple * 100).toFixed(4)}c\n`);

console.log('--- Dataset A: Fixed Annualized Sigma Sweep (BS Exact vs Up Mid) ---');
for (const sig of [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.20]) {
  const m = computeMetrics(dataA, r => bsExact(r.spot, r.strike, r.sec_left, sig));
  console.log(fmtRow(`BS Exact (sigma=${sig.toFixed(2)})`, m));
}

console.log('\n--- Dataset A: Volatility Estimators & Feed Comparison ---');
console.log(fmtRow('BS Simple (sigma=0.60)', computeMetrics(dataA, r => bsSimple(r.spot, r.strike, r.sec_left, 0.60))));
console.log(fmtRow('User Rolling 1m Vol (15m win)', computeMetrics(dataA, r => {
  if (!r.s_1m_15 || r.s_1m_15 <= 0) return null;
  const sigAnn = r.s_1m_15 * Math.sqrt(525600);
  return bsExact(r.spot, r.strike, r.sec_left, sigAnn);
})));
console.log(fmtRow('User Rolling 1m Vol (30m win)', computeMetrics(dataA, r => {
  if (!r.s_1m_30 || r.s_1m_30 <= 0) return null;
  const sigAnn = r.s_1m_30 * Math.sqrt(525600);
  return bsExact(r.spot, r.strike, r.sec_left, sigAnn);
})));
console.log(fmtRow('Recorded 1s Vol (sigma_1s)', computeMetrics(dataA, r => {
  if (!r.sigma_1s || r.sigma_1s <= 0) return null;
  const sigAnn = (r.sigma_1s / r.spot) * Math.sqrt(SEC_PER_YEAR);
  return bsExact(r.spot, r.strike, r.sec_left, sigAnn);
})));
console.log(fmtRow('Using Perp instead of Spot', computeMetrics(dataA, r => {
  return bsExact(r.perp, r.strike, r.sec_left, 0.60);
})));

// Find optimal fixed sigma on Dataset A
let bestSigA = 0.5, bestMaeA = 999;
for (let s = 0.20; s <= 1.50; s += 0.02) {
  const m = computeMetrics(dataA, r => bsExact(r.spot, r.strike, r.sec_left, s));
  if (m.mae_c < bestMaeA) { bestMaeA = m.mae_c; bestSigA = s; }
}
console.log(`\nBest fixed sigma on Dataset A: ${bestSigA.toFixed(2)} (MAE = ${bestMaeA.toFixed(2)}c)`);

console.log('\n--- Dataset A: Breakdown by Time Remaining (at best sigma=' + bestSigA.toFixed(2) + ') ---');
const timeBuckets = [
  ['240-300s (4-5m)', 240, 300],
  ['180-240s (3-4m)', 180, 240],
  ['120-180s (2-3m)', 120, 180],
  ['60-120s  (1-2m)', 60, 120],
  ['30-60s', 30, 60],
  ['10-30s', 10, 30],
  ['0-10s', 0, 10],
];
for (const [label, lo, hi] of timeBuckets) {
  const sub = dataA.filter(r => r.sec_left >= lo && r.sec_left < hi);
  console.log(fmtRow(label, computeMetrics(sub, r => bsExact(r.spot, r.strike, r.sec_left, bestSigA))));
}

// ============================================================
// DATASET B
// ============================================================
console.log('\n\n=== LOADING DATASET B (64h ml_models/data_64h) ===');
const { rows: dataB, rawCount, badDirCheck } = loadDatasetB();
const roundsB = new Set(dataB.map(r => r.round_slug)).size;
const avgSpreadB = dataB.reduce((a, r) => a + r.spread, 0) / dataB.length;
console.log(`Loaded ${dataB.length} valid snapshots (of ${rawCount} raw) across ${roundsB} rounds | Avg spread: ${(avgSpreadB * 100).toFixed(2)}c | Sanity anomalies: ${badDirCheck}`);

console.log('\n--- Dataset B (64h): Fixed Annualized Sigma Sweep (BS Exact vs Up Mid) ---');
let bestSigB = 0.5, bestMaeB = 999;
for (const sig of [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.20]) {
  const m = computeMetrics(dataB, r => bsExactFromBp(r.dist_bp, r.sec_left, sig));
  console.log(fmtRow(`BS Exact (sigma=${sig.toFixed(2)})`, m));
  if (m.mae_c < bestMaeB) { bestMaeB = m.mae_c; bestSigB = sig; }
}
// Fine search around bestSigB
for (let s = Math.max(0.2, bestSigB - 0.15); s <= bestSigB + 0.15; s += 0.02) {
  const m = computeMetrics(dataB, r => bsExactFromBp(r.dist_bp, r.sec_left, s));
  if (m.mae_c < bestMaeB) { bestMaeB = m.mae_c; bestSigB = s; }
}
console.log(`\nBest fixed sigma on Dataset B (64h): ${bestSigB.toFixed(2)} (MAE = ${bestMaeB.toFixed(2)}c)`);

// Also test realized_vol_30s_bp (annualized: rv_30s_bp/10000 * sqrt(SEC_PER_YEAR / 30))
// Wait: check typical values of rv_30s_bp first!
const rv30sVals = dataB.filter(r => r.rv_30s_bp > 0).map(r => r.rv_30s_bp).sort((a, b) => a - b);
const medRv30 = rv30sVals[Math.floor(rv30sVals.length / 2)];
console.log(`Median realized_vol_30s_bp = ${medRv30.toFixed(3)} bp (implied ann vol if 30s std: ${((medRv30/10000)*Math.sqrt(SEC_PER_YEAR/30)).toFixed(2)})`);
console.log(fmtRow('Using rv_30s_bp (scaled)', computeMetrics(dataB, r => {
  if (r.rv_30s_bp <= 0) return null;
  const sigAnn = (r.rv_30s_bp / 10000) * Math.sqrt(SEC_PER_YEAR / 30);
  return bsExactFromBp(r.dist_bp, r.sec_left, sigAnn);
})));

// Compute rolling implied sigma per hour (to see if sigma varies over the 64h!)
const byHour = new Map();
for (const r of dataB) {
  const hr = Math.floor(r.t0_ms / 3600000);
  if (!byHour.has(hr)) byHour.set(hr, []);
  byHour.get(hr).push(r);
}
const hourlySigmas = [];
for (const [hr, hrRows] of byHour.entries()) {
  if (hrRows.length < 50) continue;
  let bSig = 0.5, bMae = 999;
  for (let s = 0.20; s <= 1.50; s += 0.05) {
    const m = computeMetrics(hrRows, r => bsExactFromBp(r.dist_bp, r.sec_left, s));
    if (m.mae_c < bMae) { bMae = m.mae_c; bSig = s; }
  }
  hourlySigmas.push({ hr, n: hrRows.length, bestSig: bSig, bestMae: bMae });
}
const sigsOnly = hourlySigmas.map(x => x.bestSig).sort((a, b) => a - b);
console.log(`\nHourly best-fit sigma across ${hourlySigmas.length} hours: min=${sigsOnly[0].toFixed(2)}, p25=${sigsOnly[Math.floor(sigsOnly.length*0.25)].toFixed(2)}, median=${sigsOnly[Math.floor(sigsOnly.length*0.5)].toFixed(2)}, p75=${sigsOnly[Math.floor(sigsOnly.length*0.75)].toFixed(2)}, max=${sigsOnly[sigsOnly.length-1].toFixed(2)}`);

// Out-of-sample test: use previous hour's best-fit implied sigma to predict current hour!
const prevHrMap = new Map();
hourlySigmas.sort((a, b) => a.hr - b.hr);
for (let i = 1; i < hourlySigmas.length; i++) {
  prevHrMap.set(hourlySigmas[i].hr, hourlySigmas[i - 1].bestSig);
}
console.log(fmtRow('Prev-Hour Implied Sigma (OOS)', computeMetrics(dataB, r => {
  const hr = Math.floor(r.t0_ms / 3600000);
  const sig = prevHrMap.get(hr);
  if (!sig) return null;
  return bsExactFromBp(r.dist_bp, r.sec_left, sig);
})));

console.log('\n--- Dataset B (64h): Breakdown by Time Remaining (at best sigma=' + bestSigB.toFixed(2) + ') ---');
for (const [label, lo, hi] of timeBuckets) {
  const sub = dataB.filter(r => r.sec_left >= lo && r.sec_left < hi);
  console.log(fmtRow(label, computeMetrics(sub, r => bsExactFromBp(r.dist_bp, r.sec_left, bestSigB))));
}

console.log('\n--- Dataset B (64h): Breakdown by Market Price Bucket (at best sigma=' + bestSigB.toFixed(2) + ') ---');
const priceBuckets = [
  ['Extreme (<0.15 or >0.85)', r => r.up_mid < 0.15 || r.up_mid > 0.85],
  ['Mid-wing (0.15-0.35 / 65-85)', r => (r.up_mid >= 0.15 && r.up_mid < 0.35) || (r.up_mid > 0.65 && r.up_mid <= 0.85)],
  ['Near 50/50 (0.35-0.65)', r => r.up_mid >= 0.35 && r.up_mid <= 0.65],
];
for (const [label, fn] of priceBuckets) {
  const sub = dataB.filter(fn);
  console.log(fmtRow(label, computeMetrics(sub, r => bsExactFromBp(r.dist_bp, r.sec_left, bestSigB))));
}
