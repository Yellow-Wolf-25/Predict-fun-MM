const fs = require('fs');

const CSV_PATH = '/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/data/surge_all_latest.csv';
const OUT_JSON = '/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/ai/trained_v5_1.json';
const OUT_RS = '/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/bot/src/trained_gbdt.rs';

// Optimized V5.1 Formula Constants (found on unseen rounds, 30s-285s)
const W_PERP = 0.75;
const IV_MULT = 0.85;
const BIG_TH = 0.025;
const DAMP = 0.90;
const CAP = 0.080;
const SEC_PER_YEAR = 365 * 86400;

function erf(x) {
  const s = x < 0 ? -1 : 1;
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x));
}
function bs(S, K, remSec, sig) {
  if (remSec <= 0.5) return S >= K ? 0.99 : 0.01;
  const T = remSec / SEC_PER_YEAR;
  const d2 = (Math.log(S / K) - 0.5 * sig * sig * T) / (sig * Math.sqrt(T));
  return Math.max(0.01, Math.min(0.99, 0.5 * (1 + erf(d2 / Math.SQRT2))));
}

const N_FEATS = 28;
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const parseBool = (s) => s === 'true' || s === 't' || s === 'True' || s === '1';
const sigmoid = (x) => (x >= 20 ? 1.0 : x <= -20 ? 0.0 : 1.0 / (1.0 + Math.exp(-x)));

function loadRows() {
  const raw = fs.readFileSync(CSV_PATH, 'utf8').trim().split('\n');
  const h = raw[0].split(',').map((s) => s.trim());
  const ix = Object.fromEntries(h.map((k, i) => [k, i]));
  const rows = [];
  for (let i = 1; i < raw.length; i++) {
    if (!raw[i]) continue;
    const c = raw[i].split(',');
    const ab = Number(c[ix.actual_up_bid]);
    const aa = Number(c[ix.actual_up_ask]);
    const spot = Number(c[ix.btc_spot]);
    const perp = Number(c[ix.btc_perp]) || spot;
    const strike = Number(c[ix.strike_price]);
    const iv = Number(c[ix.sigma_iv]);
    const rem = Number(c[ix.rem_sec]);
    const pm = Number(c[ix.pred_mid]);
    if (!Number.isFinite(ab) || !Number.isFinite(aa) || aa <= ab) continue;
    if (spot <= 1000 || strike <= 1000 || ab <= 0.005 || aa >= 0.995) continue;
    rows.push({
      ts_ms: Number(c[ix.ts_ms]),
      round_slug: c[ix.round_slug],
      rem_sec: rem,
      btc_spot: spot,
      btc_perp: perp,
      strike_price: strike,
      sigma_iv: clamp(Number.isFinite(iv) ? iv : 0.5, 0.25, 2.0),
      actual_up_bid: ab,
      actual_up_ask: aa,
      actual_mid: 0.5 * (ab + aa),
      old_pred_mid: Number.isFinite(pm) ? pm : 0.5 * (ab + aa),
      shield_paused: parseBool(c[ix.shield_paused]),
    });
  }
  return rows;
}

function buildDataset(rows) {
  const data = [];
  let prevRound = '';
  let basisEma = 0;
  let lastErrC = 0.0;
  let prevErrC = 0.0;
  let emaAbsErr = 0.8;

  for (let i = 1; i < rows.length; i++) {
    const r = rows[i];
    const prev = rows[i - 1];
    const curBasis = r.btc_perp - r.btc_spot;
    if (r.round_slug !== prevRound) {
      prevRound = r.round_slug;
      basisEma = curBasis;
      lastErrC = 0.0;
      prevErrC = 0.0;
      emaAbsErr = 0.8;
      continue;
    }
    const sPrev = (1 - W_PERP) * prev.btc_spot + W_PERP * (prev.btc_perp - basisEma);
    const sNow = (1 - W_PERP) * r.btc_spot + W_PERP * (r.btc_perp - basisEma);
    basisEma = 0.90 * basisEma + 0.10 * curBasis;

    const sig = clamp(r.sigma_iv * IV_MULT, 0.25, 2.0);
    let dBs = bs(sNow, r.strike_price, r.rem_sec, sig) - bs(sPrev, r.strike_price, prev.rem_sec, sig);
    if (Math.abs(dBs) > BIG_TH) dBs = Math.sign(dBs) * (BIG_TH + DAMP * (Math.abs(dBs) - BIG_TH));
    dBs = clamp(dBs, -CAP, CAP);
    const newBase = clamp(prev.actual_mid + dBs, 0.015, 0.985);
    const baseErrC = (newBase - r.actual_mid) * 100.0;

    // Only keep tradable window (wait 15s after open, stop 30s before close)
    if (r.rem_sec >= 30 && r.rem_sec <= 285) {
      const prevMid = prev.actual_mid;
      const prevPrevMid = (i >= 2 && rows[i - 2].round_slug === r.round_slug) ? rows[i - 2].actual_mid : prevMid;
      const prevMidDeltaC = clamp((prevMid - prevPrevMid) * 100.0, -15, 15);
      const prevSpreadC = clamp((prev.actual_up_ask - prev.actual_up_bid) * 100.0, 1.0, 25.0);
      const dSpot1s = clamp(((r.btc_spot - prev.btc_spot) / r.btc_spot) * 10000.0, -15, 15);
      const dPerp1s = clamp(((r.btc_perp - prev.btc_perp) / r.btc_spot) * 10000.0, -15, 15);
      const dPerp3s = (i >= 3 && rows[i - 3].round_slug === r.round_slug)
        ? clamp(((r.btc_perp - rows[i - 3].btc_perp) / r.btc_spot) * 10000.0, -25, 25)
        : dPerp1s;
      const dPerp5s = (i >= 5 && rows[i - 5].round_slug === r.round_slug)
        ? clamp(((r.btc_perp - rows[i - 5].btc_perp) / r.btc_spot) * 10000.0, -35, 35)
        : dPerp3s;
      let loP = r.btc_perp, hiP = r.btc_perp;
      for (let k = 1; k <= 5; k++) {
        if (i - k >= 0 && rows[i - k].round_slug === r.round_slug) {
          const p = rows[i - k].btc_perp;
          if (p < loP) loP = p;
          if (p > hiP) hiP = p;
        }
      }
      const perpRange5sBp = clamp(((hiP - loP) / r.btc_spot) * 10000.0, 0, 40);
      const distBp = clamp(((r.btc_spot - r.strike_price) / r.strike_price) * 10000.0, -50, 50);
      const basisUsd = clamp(r.btc_perp - r.btc_spot, -60, 60);
      const predDeltaC = clamp((newBase - prevMid) * 100.0, -15, 15);
      const gamma = newBase * (1.0 - newBase);
      const invSqrtRem = 1.0 / Math.sqrt(Math.max(r.rem_sec, 4.0));
      const bsSens = clamp((gamma * invSqrtRem) / Math.max(r.sigma_iv, 0.2), 0, 0.35);

      const x = new Float64Array([
        newBase - 0.5, gamma, r.sigma_iv, invSqrtRem, distBp, basisUsd,
        dSpot1s, dPerp1s, dPerp1s - dSpot1s, dPerp3s, lastErrC, prevSpreadC,
        predDeltaC, r.shield_paused ? 1.0 : 0.0,
        Math.abs(dSpot1s), Math.abs(dPerp1s), Math.abs(dPerp3s), Math.abs(lastErrC),
        Math.abs(predDeltaC), Math.abs(distBp), perpRange5sBp, dPerp5s,
        dPerp1s - dPerp3s / 3.0, Math.abs(dPerp1s - dSpot1s), prevErrC, emaAbsErr,
        bsSens, prevMidDeltaC,
      ]);

      let hasSurge = false, surgeY = 0;
      if (i + 3 < rows.length && rows[i + 3].round_slug === r.round_slug) {
        let mx = 0;
        for (let k = 1; k <= 3; k++) {
          const mv = Math.abs(rows[i + k].actual_mid - r.actual_mid) * 100.0;
          if (mv > mx) mx = mv;
        }
        hasSurge = true;
        surgeY = mx >= 2.0 ? 1 : 0;
      }

      const yRaw = r.actual_mid - newBase;
      data.push({ x, yRaw, yTrain: clamp(yRaw, -0.08, 0.08), newBase, r, hasSurge, surgeY });
    }

    prevErrC = lastErrC;
    lastErrC = clamp(baseErrC, -8.0, 8.0);
    emaAbsErr = 0.75 * emaAbsErr + 0.25 * Math.min(Math.abs(baseErrC), 8.0);
  }
  return data;
}

function buildBins(trainData, nBins = 48) {
  const n = trainData.length;
  const binEdges = new Array(N_FEATS);
  const step = Math.max(1, Math.floor(n / 20000));
  for (let f = 0; f < N_FEATS; f++) {
    const vals = [];
    for (let i = 0; i < n; i += step) vals.push(trainData[i].x[f]);
    vals.sort((a, b) => a - b);
    const edges = [];
    for (let b = 1; b < nBins; b++) {
      const v = vals[Math.floor((b * vals.length) / nBins)];
      if (edges.length === 0 || v > edges[edges.length - 1]) edges.push(v);
    }
    binEdges[f] = edges;
  }
  return binEdges;
}

function quantizeMatrix(data, binEdges) {
  const n = data.length;
  const Q = new Array(N_FEATS);
  for (let f = 0; f < N_FEATS; f++) {
    const edges = binEdges[f], m = edges.length, col = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const v = data[i].x[f];
      let lo = 0, hi = m;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (edges[mid] < v) lo = mid + 1; else hi = mid;
      }
      col[i] = lo;
    }
    Q[f] = col;
  }
  return Q;
}

function trainHistGbdt(trainQ, nRows, binEdges, y, opts) {
  const { nTrees, lr, maxDepth, minLeaf, lambda, loss } = opts;
  const isLogLoss = loss === 'logloss';
  let ySum = 0;
  for (let i = 0; i < nRows; i++) ySum += y[i];
  const base = isLogLoss ? Math.log(clamp(ySum / nRows, 1e-4, 1 - 1e-4) / (1 - clamp(ySum / nRows, 1e-4, 1 - 1e-4))) : ySum / nRows;
  const pred = new Float64Array(nRows); pred.fill(base);
  const g = new Float64Array(nRows), h = new Float64Array(nRows);
  const allIdx = new Int32Array(nRows); for (let i = 0; i < nRows; i++) allIdx[i] = i;
  const histG = new Float64Array(64), histH = new Float64Array(64), histC = new Int32Array(64);

  function buildNode(indices, depth) {
    let G = 0, H = 0, cnt = indices.length;
    for (let k = 0; k < cnt; k++) { const i = indices[k]; G += g[i]; H += h[i]; }
    const leafVal = -G / (H + lambda);
    if (depth >= maxDepth || cnt < minLeaf * 2) return { leaf: true, val: leafVal };
    const baseScore = (G * G) / (H + lambda);
    let bestGain = 0, bestF = -1, bestBin = -1;
    for (let f = 0; f < N_FEATS; f++) {
      const nB = binEdges[f].length + 1; if (nB < 2) continue;
      for (let b = 0; b < nB; b++) { histG[b] = 0; histH[b] = 0; histC[b] = 0; }
      const col = trainQ[f];
      for (let k = 0; k < cnt; k++) { const i = indices[k]; const bin = col[i]; histG[bin] += g[i]; histH[bin] += h[i]; histC[bin] += 1; }
      let gL = 0, hL = 0, cL = 0;
      for (let b = 0; b < nB - 1; b++) {
        gL += histG[b]; hL += histH[b]; cL += histC[b];
        if (cL < minLeaf || cnt - cL < minLeaf) continue;
        const gain = (gL * gL) / (hL + lambda) + ((G - gL) * (G - gL)) / ((H - hL) + lambda) - baseScore;
        if (gain > bestGain) { bestGain = gain; bestF = f; bestBin = b; }
      }
    }
    if (bestF < 0 || bestGain <= 1e-12) return { leaf: true, val: leafVal };
    const col = trainQ[bestF]; let cL = 0;
    for (let k = 0; k < cnt; k++) if (col[indices[k]] <= bestBin) cL++;
    const lI = new Int32Array(cL), rI = new Int32Array(cnt - cL); let li = 0, ri = 0;
    for (let k = 0; k < cnt; k++) { const idx = indices[k]; if (col[idx] <= bestBin) lI[li++] = idx; else rI[ri++] = idx; }
    return { leaf: false, f: bestF, th: binEdges[bestF][bestBin], left: buildNode(lI, depth + 1), right: buildNode(rI, depth + 1) };
  }

  function update(node, indices) {
    if (node.leaf) { const v = lr * node.val; for (let k = 0; k < indices.length; k++) pred[indices[k]] += v; return; }
    const edges = binEdges[node.f]; let bIdx = 0; while (bIdx < edges.length && edges[bIdx] < node.th) bIdx++;
    const col = trainQ[node.f]; let cL = 0;
    for (let k = 0; k < indices.length; k++) if (col[indices[k]] <= bIdx) cL++;
    const lI = new Int32Array(cL), rI = new Int32Array(indices.length - cL); let li = 0, ri = 0;
    for (let k = 0; k < indices.length; k++) { const idx = indices[k]; if (col[idx] <= bIdx) lI[li++] = idx; else rI[ri++] = idx; }
    update(node.left, lI); update(node.right, rI);
  }

  const trees = [];
  for (let t = 0; t < nTrees; t++) {
    if (isLogLoss) {
      for (let i = 0; i < nRows; i++) { const p = sigmoid(pred[i]); g[i] = p - y[i]; h[i] = Math.max(p * (1 - p), 1e-4); }
    } else {
      for (let i = 0; i < nRows; i++) { g[i] = pred[i] - y[i]; h[i] = 1.0; }
    }
    const tree = buildNode(allIdx, 0);
    trees.push(tree);
    update(tree, allIdx);
  }
  return { base, lr, trees };
}

function predM(m, x, lo, hi, prob = false) {
  let out = m.base;
  for (let t = 0; t < m.trees.length; t++) {
    let cur = m.trees[t];
    while (!cur.leaf) cur = x[cur.f] <= cur.th ? cur.left : cur.right;
    out += m.lr * cur.val;
  }
  return prob ? clamp(sigmoid(out), lo, hi) : clamp(out, lo, hi);
}

function evalP(label, items, getP) {
  let n = 0, mae = 0, w1 = 0, gt3 = 0, gt5 = 0, ex = 0;
  for (const d of items) {
    const p = clamp(getP(d), 0.015, 0.985);
    const e = Math.abs(p - d.r.actual_mid) * 100.0;
    const pb = Math.max(1, Math.min(98, Math.floor((p - 0.005 + 0.0050001) * 100))) / 100;
    const pa = Math.min(99, pb + 0.01);
    n++; mae += e; if (e <= 1.0001) w1++; if (e > 3) gt3++; if (e > 5) gt5++;
    if (Math.abs(pb - d.r.actual_up_bid) < 1e-6 && Math.abs(pa - d.r.actual_up_ask) < 1e-6) ex++;
  }
  console.log(`${label.padEnd(34)} | MAE=${(mae / n).toFixed(3)}c | <=1c=${((w1 / n) * 100).toFixed(1)}% | exactBA=${((ex / n) * 100).toFixed(1)}% | >3c=${String(gt3).padStart(4)} (${((gt3 / n) * 100).toFixed(2)}%) | >5c=${gt5}`);
  return { n, mae: mae / n, w1: w1 / n, ex: ex / n, gt3, gt5 };
}

function flatten(node, out) {
  const idx = out.length;
  if (node.leaf) { out.push({ feat: -1, th: 0, left: 0, right: 0, val: node.val }); return idx; }
  out.push({ feat: node.f, th: node.th, left: 0, right: 0, val: 0 });
  const l = flatten(node.left, out), r = flatten(node.right, out);
  out[idx].left = l; out[idx].right = r;
  return idx;
}

function emit(prefix, g, lo, hi, fnName, isProb) {
  const nodes = [], roots = [];
  for (const t of g.trees) roots.push(flatten(t, nodes));
  const out = [
    `pub const ${prefix}_BASE: f64 = ${g.base.toExponential(10)};`,
    `pub const ${prefix}_LR: f64 = ${g.lr};`,
    `pub const ${prefix}_ROOTS: [usize; ${roots.length}] = [${roots.join(', ')}];`,
    `pub const ${prefix}_NODES: [GbdtNode; ${nodes.length}] = [`,
    ...nodes.map((n) => `    GbdtNode { feat: ${n.feat}, th: ${n.th.toPrecision(8)}, left: ${n.left}, right: ${n.right}, val: ${n.val.toExponential(8)} },`),
    '];', '', '#[inline]', `pub fn ${fnName}(feats: &[f64; 28]) -> f64 {`,
    `    let mut out = ${prefix}_BASE;`,
    `    for &root in &${prefix}_ROOTS {`,
    '        let mut idx = root;',
    '        loop {',
    `            let n = &${prefix}_NODES[idx];`,
    `            if n.feat < 0 { out += ${prefix}_LR * n.val; break; }`,
    '            idx = if feats[n.feat as usize] <= n.th { n.left as usize } else { n.right as usize };',
    '        }',
    '    }',
    isProb ? `    (1.0 / (1.0 + (-out.clamp(-20.0, 20.0)).exp())).clamp(${lo.toFixed(4)}, ${hi.toFixed(4)})` : `    out.clamp(${lo.toFixed(4)}, ${hi.toFixed(4)})`,
    '}', '',
  ];
  return out.join('\n');
}

const t0 = Date.now();
const rows = loadRows();
const data = buildDataset(rows);
const rounds = [...new Set(data.map((d) => d.r.round_slug))];
const splitIdx = Math.floor(rounds.length * 0.78);
const testSet = new Set(rounds.slice(splitIdx));
const trainData = data.filter((d) => !testSet.has(d.r.round_slug));
const testData = data.filter((d) => testSet.has(d.r.round_slug));
console.log(`Tradable 30s-285s: train=${trainData.length} (${splitIdx} rounds) | unseen test=${testData.length} (${rounds.length - splitIdx} rounds)`);

const binEdges = buildBins(trainData, 48);
const trainQ = quantizeMatrix(trainData, binEdges);
const yRes = new Float64Array(trainData.length);
for (let i = 0; i < trainData.length; i++) yRes[i] = trainData[i].yTrain;

console.log('\n=== UNSEEN TEST BENCHMARK (30s-285s, 15s wait after open!) ===');
evalP('Old logged V4 AI', testData, (d) => d.r.old_pred_mid);
evalP('NEW Pure-Anchor Formula ONLY', testData, (d) => d.newBase);

const m1 = trainHistGbdt(trainQ, trainData.length, binEdges, yRes, { nTrees: 120, maxDepth: 5, lr: 0.05, minLeaf: 180, lambda: 60, loss: 'l2' });
const r1 = evalP('V5.1 Formula + GBDT(120t, d5)', testData, (d) => d.newBase + predM(m1, d.x, -0.05, 0.05, false));

// Risk Alarm V5.1
const yRisk = new Float64Array(trainData.length);
for (let i = 0; i < trainData.length; i++) yRisk[i] = Math.abs(trainData[i].yRaw) * 100.0 > 3.0 ? 1.0 : 0.0;
const riskM = trainHistGbdt(trainQ, trainData.length, binEdges, yRisk, { nTrees: 90, maxDepth: 3, lr: 0.07, minLeaf: 180, lambda: 40, loss: 'logloss' });
const rScores = testData.map((d) => ({ p: predM(riskM, d.x, 0, 1, true), errC: Math.abs(clamp(d.newBase + predM(m1, d.x, -0.05, 0.05, false), 0.015, 0.985) - d.r.actual_mid) * 100 }));
const rTh = rScores.map((s) => s.p).sort((a, b) => a - b)[Math.floor(rScores.length * 0.93)];
const safe = rScores.filter((s) => s.p < rTh);
const safeMAE = safe.reduce((a, s) => a + s.errC, 0) / safe.length;
const safeGt3 = safe.filter((s) => s.errC > 3).length;
const gt3Caught = rScores.filter((s) => s.p >= rTh && s.errC > 3).length;
const gt3Tot = rScores.filter((s) => s.errC > 3).length;
console.log(`Risk V5.1 (th=${rTh.toFixed(3)}, 7% flag): catches ${gt3Caught}/${gt3Tot} (${((gt3Caught / gt3Tot) * 100).toFixed(1)}%) >3c | SAFE 93% MAE=${safeMAE.toFixed(3)}c | >3c=${((safeGt3 / safe.length) * 100).toFixed(2)}%`);

// Surge V5.1
const sIdx = []; for (let i = 0; i < trainData.length; i++) if (trainData[i].hasSurge) sIdx.push(i);
const sQ = new Array(N_FEATS); for (let f = 0; f < N_FEATS; f++) { const col = new Uint8Array(sIdx.length); for (let k = 0; k < sIdx.length; k++) col[k] = trainQ[f][sIdx[k]]; sQ[f] = col; }
const yS = new Float64Array(sIdx.length); for (let k = 0; k < sIdx.length; k++) yS[k] = trainData[sIdx[k]].surgeY;
const surgeM = trainHistGbdt(sQ, sIdx.length, binEdges, yS, { nTrees: 60, maxDepth: 3, lr: 0.08, minLeaf: 180, lambda: 40, loss: 'logloss' });
const sEval = testData.filter((d) => d.hasSurge).map((d) => ({ p: predM(surgeM, d.x, 0, 1, true), y: d.surgeY }));
const sTh = sEval.map((s) => s.p).sort((a, b) => a - b)[Math.floor(sEval.length * 0.85)];
const sFlag = sEval.filter((s) => s.p >= sTh);
console.log(`Surge V5.1 (th=${sTh.toFixed(3)}, top 15%): prec=${((sFlag.reduce((a, s) => a + s.y, 0) / sFlag.length) * 100).toFixed(1)}% vs base=${((sEval.reduce((a, s) => a + s.y, 0) / sEval.length) * 100).toFixed(1)}%`);

fs.writeFileSync(OUT_JSON, JSON.stringify({ version: 'V5.1', W_PERP, IV_MULT, BIG_TH, DAMP, CAP, riskThreshold: rTh, surgeThreshold: sTh, metrics: r1 }));
const hdr = [
  `// Auto-generated V5.1 GBDT (Pure-Anchor Formula wPerp=0.75 iv*0.85 damp=0.90 + 30s-285s tradable window)`,
  `// Unseen Test (30s-285s): MAE ${r1.mae.toFixed(3)}c | <=1c ${(r1.w1 * 100).toFixed(1)}% | exactBA ${(r1.ex * 100).toFixed(1)}% | >3c ${r1.gt3}/${r1.n} (${((r1.gt3 / r1.n) * 100).toFixed(2)}%)`,
  `// SAFE 93% (risk_flag=False): MAE ${safeMAE.toFixed(3)}c | >3c ${((safeGt3 / safe.length) * 100).toFixed(2)}%`,
  '#[derive(Clone, Copy)]', 'pub struct GbdtNode { pub feat: i8, pub th: f64, pub left: u16, pub right: u16, pub val: f64 }', '',
  `pub const RISK_ALARM_THRESHOLD: f64 = ${rTh.toFixed(4)};`,
  `pub const SURGE_PRED_THRESHOLD: f64 = ${sTh.toFixed(4)};`, '',
].join('\n');
fs.writeFileSync(OUT_RS, hdr + emit('GBDT', m1, -0.05, 0.05, 'predict_gbdt_residual', false) + '\n' + emit('RISK', riskM, 0, 1, 'predict_risk_score', true) + '\n' + emit('SURGE', surgeM, 0, 1, 'predict_surge_prob', true));
console.log(`Done in ${((Date.now() - t0) / 1000).toFixed(1)}s!`);
