const fs = require('fs');
const path = require('path');

const CSV_PATH = 'C:/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/data/surge_20h.csv';
const OUT_MODEL_PATH = 'C:/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/ai/trained_surge_ai.json';

const FEATURE_NAMES = [
  'base_pred_minus_0.5',
  'gamma_p_1mp',
  'sigma_iv',
  'inv_sqrt_rem',
  'dist_bp',
  'basis_usd',
  'd_spot_1s_bps',
  'd_perp_1s_bps',
  'perp_minus_spot_1s',
  'd_perp_3s_bps',
  'prev_err_c',
  'prev_spread_c',
  'pred_delta_c',
  'shield_paused',
];

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function parseBool(s) {
  return s === 'true' || s === 't' || s === 'True' || s === '1';
}

function loadRows() {
  const raw = fs.readFileSync(CSV_PATH, 'utf8').trim().split('\n');
  const header = raw[0].split(',').map(s => s.trim());
  const ix = Object.fromEntries(header.map((h, i) => [h, i]));
  const rows = [];
  for (let i = 1; i < raw.length; i++) {
    if (!raw[i]) continue;
    const c = raw[i].split(',');
    const actual_up_bid = Number(c[ix.actual_up_bid]);
    const actual_up_ask = Number(c[ix.actual_up_ask]);
    const pred_mid = Number(c[ix.pred_mid]);
    const ai_nudge_c = Number(c[ix.ai_nudge_c]);
    const btc_spot = Number(c[ix.btc_spot]);
    const btc_perp = Number(c[ix.btc_perp]);
    const strike_price = Number(c[ix.strike_price]);
    const sigma_iv = Number(c[ix.sigma_iv]);
    const rem_sec = Number(c[ix.rem_sec]);
    if (!Number.isFinite(actual_up_bid) || !Number.isFinite(actual_up_ask) || !Number.isFinite(pred_mid)) continue;
    if (btc_spot <= 1000 || strike_price <= 1000) continue;
    const actual_mid = 0.5 * (actual_up_bid + actual_up_ask);
    const base_pred = pred_mid - ai_nudge_c / 100.0;
    rows.push({
      id: Number(c[ix.id]),
      ts_ms: Number(c[ix.ts_ms]),
      round_slug: c[ix.round_slug],
      rem_sec,
      btc_spot,
      btc_perp,
      strike_price,
      sigma_iv,
      pred_mid,
      base_pred,
      pred_up_bid: Number(c[ix.pred_up_bid]),
      pred_up_ask: Number(c[ix.pred_up_ask]),
      actual_up_bid,
      actual_up_ask,
      actual_mid,
      err_mid_c: Number(c[ix.err_mid_c]),
      price_changed: parseBool(c[ix.price_changed]),
      shield_paused: parseBool(c[ix.shield_paused]),
      ai_nudge_c,
    });
  }
  return rows;
}

function buildDataset(rows) {
  const data = [];
  for (let i = 1; i < rows.length; i++) {
    const r = rows[i];
    const prev = rows[i - 1];
    if (r.round_slug !== prev.round_slug) continue;
    const prevMid = prev.actual_mid;
    const prevSpreadC = (prev.actual_up_ask - prev.actual_up_bid) * 100.0;
    const dSpot1s = clamp(((r.btc_spot - prev.btc_spot) / r.btc_spot) * 10000.0, -15, 15);
    const dPerp1s = clamp(((r.btc_perp - prev.btc_perp) / r.btc_spot) * 10000.0, -15, 15);
    let dPerp3s = dPerp1s;
    if (i >= 3 && rows[i - 3].round_slug === r.round_slug) {
      dPerp3s = clamp(((r.btc_perp - rows[i - 3].btc_perp) / r.btc_spot) * 10000.0, -25, 25);
    }
    const distBp = clamp(((r.btc_spot - r.strike_price) / r.strike_price) * 10000.0, -50, 50);
    const basisUsd = clamp(r.btc_perp - r.btc_spot, -60, 60);
    const prevErrC = clamp(prev.err_mid_c, -8, 8);
    const predDeltaC = clamp((r.base_pred - prevMid) * 100.0, -15, 15);

    const x = [
      r.base_pred - 0.5,
      r.base_pred * (1.0 - r.base_pred),
      r.sigma_iv,
      1.0 / Math.sqrt(Math.max(r.rem_sec, 4.0)),
      distBp,
      basisUsd,
      dSpot1s,
      dPerp1s,
      dPerp1s - dSpot1s,
      dPerp3s,
      prevErrC,
      prevSpreadC,
      predDeltaC,
      r.shield_paused ? 1.0 : 0.0,
    ];
    const yRaw = r.actual_mid - r.base_pred;
    const yTrain = clamp(yRaw, -0.08, 0.08);
    data.push({
      x,
      yRaw,
      yTrain,
      r,
      prevSpreadC: prevSpreadC / 100.0,
    });
  }
  return data;
}

function splitByRound(dataset, trainFrac = 0.75) {
  const rounds = [];
  let last = null;
  for (const d of dataset) {
    if (d.r.round_slug !== last) {
      rounds.push(d.r.round_slug);
      last = d.r.round_slug;
    }
  }
  const splitIdx = Math.floor(rounds.length * trainFrac);
  const testSet = new Set(rounds.slice(splitIdx));
  const train = [];
  const test = [];
  for (const d of dataset) {
    if (testSet.has(d.r.round_slug)) test.push(d);
    else train.push(d);
  }
  return { train, test, trainRounds: splitIdx, testRounds: rounds.length - splitIdx };
}

function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[col][col];
    if (Math.abs(diag) < 1e-12) continue;
    for (let j = col; j <= n; j++) M[col][j] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
    }
  }
  return M.map(row => row[n]);
}

function fitRidge(train, targetFn, lambda = 500.0) {
  const d = train[0].x.length;
  const n = train.length;
  const mean = new Array(d).fill(0);
  const std = new Array(d).fill(0);
  let yMean = 0;
  for (const row of train) {
    yMean += targetFn(row);
    for (let j = 0; j < d; j++) mean[j] += row.x[j];
  }
  yMean /= n;
  for (let j = 0; j < d; j++) mean[j] /= n;
  for (const row of train) {
    for (let j = 0; j < d; j++) {
      const diff = row.x[j] - mean[j];
      std[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    std[j] = Math.sqrt(std[j] / n);
    if (std[j] < 1e-9) std[j] = 1.0;
  }
  const XtX = Array.from({ length: d }, () => new Array(d).fill(0));
  const Xty = new Array(d).fill(0);
  for (const row of train) {
    const yc = targetFn(row) - yMean;
    const z = row.x.map((v, j) => (v - mean[j]) / std[j]);
    for (let i = 0; i < d; i++) {
      Xty[i] += z[i] * yc;
      for (let j = i; j < d; j++) XtX[i][j] += z[i] * z[j];
    }
  }
  for (let i = 0; i < d; i++) {
    XtX[i][i] += lambda;
    for (let j = 0; j < i; j++) XtX[i][j] = XtX[j][i];
  }
  const w = solveLinearSystem(XtX, Xty);
  return {
    mean,
    std,
    w,
    bias: yMean,
    predict(x) {
      let out = yMean;
      for (let j = 0; j < d; j++) out += w[j] * ((x[j] - mean[j]) / std[j]);
      return out;
    },
  };
}

// Fast histogram-based GBDT (depth 3, L2 leaf reg)
function computeQuantileThresholds(train, numBins = 20) {
  const d = train[0].x.length;
  const thresholds = [];
  const step = Math.max(1, Math.floor(train.length / 4000));
  for (let f = 0; f < d; f++) {
    const vals = [];
    for (let i = 0; i < train.length; i += step) vals.push(train[i].x[f]);
    vals.sort((a, b) => a - b);
    const ths = [];
    for (let b = 1; b < numBins; b++) {
      const v = vals[Math.floor((b / numBins) * vals.length)];
      if (ths.length === 0 || v > ths[ths.length - 1] + 1e-12) ths.push(v);
    }
    thresholds.push(ths);
  }
  return thresholds;
}

function fitTree(X, grad, idxs, thresholds, depth, maxDepth, lambda, minLeaf, importances) {
  let G = 0;
  for (let k = 0; k < idxs.length; k++) G += grad[idxs[k]];
  const H = idxs.length;
  const leafVal = G / (H + lambda);
  if (depth >= maxDepth || idxs.length < minLeaf * 2) {
    return { leaf: true, val: leafVal };
  }
  const parentScore = (G * G) / (H + lambda);
  let bestGain = 0;
  let bestFeat = -1;
  let bestTh = 0;

  const numFeat = X[0].length;
  for (let f = 0; f < numFeat; f++) {
    const ths = thresholds[f];
    const nb = ths.length + 1;
    if (nb <= 1) continue;
    const binG = new Float64Array(nb);
    const binH = new Int32Array(nb);
    for (let k = 0; k < idxs.length; k++) {
      const i = idxs[k];
      const v = X[i][f];
      // binary search threshold bin
      let lo = 0, hi = ths.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (v <= ths[mid]) hi = mid;
        else lo = mid + 1;
      }
      binG[lo] += grad[i];
      binH[lo] += 1;
    }
    let leftG = 0, leftH = 0;
    for (let b = 0; b < ths.length; b++) {
      leftG += binG[b];
      leftH += binH[b];
      const rightH = H - leftH;
      if (leftH < minLeaf || rightH < minLeaf) continue;
      const rightG = G - leftG;
      const gain = (leftG * leftG) / (leftH + lambda) + (rightG * rightG) / (rightH + lambda) - parentScore;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeat = f;
        bestTh = ths[b];
      }
    }
  }
  if (bestFeat === -1 || bestGain <= 1e-9) {
    return { leaf: true, val: leafVal };
  }
  importances[bestFeat] += bestGain;
  const left = [];
  const right = [];
  for (let k = 0; k < idxs.length; k++) {
    const i = idxs[k];
    if (X[i][bestFeat] <= bestTh) left.push(i);
    else right.push(i);
  }
  return {
    leaf: false,
    f: bestFeat,
    th: bestTh,
    left: fitTree(X, grad, left, thresholds, depth + 1, maxDepth, lambda, minLeaf, importances),
    right: fitTree(X, grad, right, thresholds, depth + 1, maxDepth, lambda, minLeaf, importances),
  };
}

function evalTree(node, x) {
  while (!node.leaf) {
    node = x[node.f] <= node.th ? node.left : node.right;
  }
  return node.val;
}

function fitGBDT(train, targetFn, opts = {}) {
  const nTrees = opts.nTrees ?? 50;
  const maxDepth = opts.maxDepth ?? 3;
  const lr = opts.lr ?? 0.08;
  const lambda = opts.lambda ?? 50.0;
  const minLeaf = opts.minLeaf ?? 40;
  const X = train.map(r => r.x);
  const y = train.map(targetFn);
  const n = X.length;
  let base = 0;
  for (let i = 0; i < n; i++) base += y[i];
  base /= n;

  const preds = new Float64Array(n);
  preds.fill(base);
  const grad = new Float64Array(n);
  const allIdxs = Array.from({ length: n }, (_, i) => i);
  const thresholds = computeQuantileThresholds(train, 20);
  const importances = new Array(X[0].length).fill(0);
  const trees = [];

  for (let t = 0; t < nTrees; t++) {
    for (let i = 0; i < n; i++) grad[i] = y[i] - preds[i];
    const tree = fitTree(X, grad, allIdxs, thresholds, 0, maxDepth, lambda, minLeaf, importances);
    trees.push(tree);
    for (let i = 0; i < n; i++) preds[i] += lr * evalTree(tree, X[i]);
  }
  return {
    base,
    lr,
    trees,
    importances,
    predict(x) {
      let out = base;
      for (let t = 0; t < trees.length; t++) out += lr * evalTree(trees[t], x);
      return out;
    },
  };
}

function evalModel(rows, predMidFn) {
  let n = 0, sumAbs = 0, w1 = 0, w2 = 0, w3 = 0, gt5 = 0, exact = 0, maxErr = 0;
  for (const d of rows) {
    const pm = clamp(predMidFn(d), 0.015, 0.985);
    const errC = Math.abs(pm - d.r.actual_mid) * 100.0;
    n++;
    sumAbs += errC;
    if (errC <= 1.0 + 1e-6) w1++;
    if (errC <= 2.0 + 1e-6) w2++;
    if (errC <= 3.0 + 1e-6) w3++;
    if (errC > 5.0) gt5++;
    if (errC > maxErr) maxErr = errC;

    const halfS = Math.max(0.005, d.prevSpreadC * 0.5);
    const pBid = clamp(Math.floor((pm - halfS + 0.0050001) * 100.0), 1, 98) / 100.0;
    let pAsk = clamp(Math.ceil((pm + halfS - 0.0050001) * 100.0), 2, 99) / 100.0;
    if (pAsk <= pBid) pAsk = Math.min(0.99, Math.round((pBid + 0.01) * 100) / 100);
    if (Math.abs(pBid - d.r.actual_up_bid) < 1e-6 && Math.abs(pAsk - d.r.actual_up_ask) < 1e-6) exact++;
  }
  return {
    n,
    mae: sumAbs / n,
    w1: (w1 / n) * 100,
    w2: (w2 / n) * 100,
    w3: (w3 / n) * 100,
    gt5,
    exact: (exact / n) * 100,
    maxErr,
  };
}

function fmt(label, m) {
  return (
    `${label.padEnd(32)} | N=${String(m.n).padStart(5)} | MAE=${m.mae.toFixed(3)}c | ` +
    `<=1c=${m.w1.toFixed(1).padStart(5)}% | <=2c=${m.w2.toFixed(1).padStart(5)}% | ` +
    `<=3c=${m.w3.toFixed(1).padStart(5)}% | >5c=${String(m.gt5).padStart(3)} | ` +
    `Exact=${m.exact.toFixed(1).padStart(5)}% | Max=${m.maxErr.toFixed(2)}c`
  );
}

console.log('Loading surge_20h.csv...');
const rows = loadRows();
const dataset = buildDataset(rows);
const { train: trainAll, test: testAll, trainRounds, testRounds } = splitByRound(dataset, 0.75);
const trainTrad = trainAll.filter(d => d.r.rem_sec >= 30);
const testTrad = testAll.filter(d => d.r.rem_sec >= 30);
const testMoved = testTrad.filter(d => d.r.price_changed);
const testFlat = testTrad.filter(d => !d.r.price_changed);

console.log(`Loaded ${rows.length} raw rows -> ${dataset.length} causal pairs`);
console.log(`Split by round: Train=${trainTrad.length} tradable rows (${trainRounds} rounds) | Test=${testTrad.length} tradable rows (${testRounds} unseen rounds)`);
console.log(`Test All (incl last 30s): ${testAll.length} rows\n`);

const ridge = fitRidge(trainTrad, d => d.yTrain, 500.0);
const gbdt = fitGBDT(trainTrad, d => d.yTrain, { nTrees: 50, maxDepth: 3, lr: 0.08, lambda: 50.0, minLeaf: 40 });

console.log('=== OUT-OF-SAMPLE TEST SET: TRADABLE WINDOW (rem_sec >= 30s) ===');
const baseA = evalModel(testTrad, d => d.r.pred_mid);
const baseB = evalModel(testTrad, d => d.r.base_pred);
const resRidge = evalModel(testTrad, d => d.r.base_pred + clamp(ridge.predict(d.x), -0.04, 0.04));
const resGbdt = evalModel(testTrad, d => d.r.base_pred + clamp(gbdt.predict(d.x), -0.04, 0.04));
console.log(fmt('A. Current Live Bot (logged)', baseA));
console.log(fmt('B. Pure 4-Fix (no old SGD)', baseB));
console.log(fmt('1. Ridge AI (14 causal feats)', resRidge));
console.log(fmt('2. GBDT AI (50 trees, depth 3)', resGbdt));

console.log('\n=== TEST BREAKDOWN: BOOK MOVED (price_changed=true, rem_sec >= 30s) ===');
console.log(fmt('A. Current Live Bot', evalModel(testMoved, d => d.r.pred_mid)));
console.log(fmt('1. Ridge AI', evalModel(testMoved, d => d.r.base_pred + clamp(ridge.predict(d.x), -0.04, 0.04))));
console.log(fmt('2. GBDT AI', evalModel(testMoved, d => d.r.base_pred + clamp(gbdt.predict(d.x), -0.04, 0.04))));

console.log('\n=== TEST BREAKDOWN: BOOK FLAT (price_changed=false, rem_sec >= 30s) ===');
console.log(fmt('A. Current Live Bot', evalModel(testFlat, d => d.r.pred_mid)));
console.log(fmt('1. Ridge AI', evalModel(testFlat, d => d.r.base_pred + clamp(ridge.predict(d.x), -0.04, 0.04))));
console.log(fmt('2. GBDT AI', evalModel(testFlat, d => d.r.base_pred + clamp(gbdt.predict(d.x), -0.04, 0.04))));

console.log('\n=== TEST ALL (incl. last 30s) ===');
console.log(fmt('A. Current Live Bot', evalModel(testAll, d => d.r.pred_mid)));
console.log(fmt('1. Ridge AI', evalModel(testAll, d => d.r.base_pred + clamp(ridge.predict(d.x), -0.04, 0.04))));
console.log(fmt('2. GBDT AI', evalModel(testAll, d => d.r.base_pred + clamp(gbdt.predict(d.x), -0.04, 0.04))));

// Feature importances for GBDT residual model
const totalGain = gbdt.importances.reduce((a, b) => a + b, 0) || 1;
console.log('\n=== GBDT TOP FEATURE IMPORTANCES (Price Residual) ===');
const ranked = FEATURE_NAMES.map((name, i) => ({ name, pct: (gbdt.importances[i] / totalGain) * 100 }))
  .sort((a, b) => b.pct - a.pct);
for (const f of ranked.slice(0, 10)) {
  console.log(`  ${f.name.padEnd(22)} ${f.pct.toFixed(1).padStart(5)}%`);
}

// Model 3: Big-error (|err| > 2c) Risk Predictor!
console.log('\n=== MODEL 3: BIG-ERROR (>2c) RISK ALARM (Out-of-Sample Test) ===');
const riskGbdt = fitGBDT(trainTrad, d => Math.min(Math.abs(d.yRaw) * 100.0, 10.0), { nTrees: 35, maxDepth: 3, lr: 0.08, lambda: 80.0, minLeaf: 60 });
const scored = testTrad.map(d => ({
  score: riskGbdt.predict(d.x),
  absErr: Math.abs(d.yRaw) * 100.0,
  isBig: Math.abs(d.yRaw) * 100.0 > 2.0,
  isHuge: Math.abs(d.yRaw) * 100.0 > 5.0,
}));
scored.sort((a, b) => b.score - a.score);
const baseBigRate = (scored.filter(s => s.isBig).length / scored.length) * 100;
const top15 = scored.slice(0, Math.floor(scored.length * 0.15));
const bot85 = scored.slice(Math.floor(scored.length * 0.15));
const top15BigRate = (top15.filter(s => s.isBig).length / top15.length) * 100;
const bot85BigRate = (bot85.filter(s => s.isBig).length / bot85.length) * 100;
const top15Mae = top15.reduce((a, b) => a + b.absErr, 0) / top15.length;
const bot85Mae = bot85.reduce((a, b) => a + b.absErr, 0) / bot85.length;
const totalHuge = scored.filter(s => s.isHuge).length;
const top15HugeCaught = top15.filter(s => s.isHuge).length;
console.log(`  Overall >2c rate: ${baseBigRate.toFixed(1)}%`);
console.log(`  Top 15% riskiest ticks flagged by AI: MAE=${top15Mae.toFixed(2)}c | >2c rate=${top15BigRate.toFixed(1)}% | caught ${top15HugeCaught}/${totalHuge} (>5c errors!)`);
console.log(`  Remaining 85% calm ticks:             MAE=${bot85Mae.toFixed(2)}c | >2c rate=${bot85BigRate.toFixed(1)}%`);

const rTotalGain = riskGbdt.importances.reduce((a, b) => a + b, 0) || 1;
console.log('  Top Risk Alarm features:');
for (const f of FEATURE_NAMES.map((name, i) => ({ name, pct: (riskGbdt.importances[i] / rTotalGain) * 100 })).sort((a, b) => b.pct - a.pct).slice(0, 6)) {
  console.log(`    ${f.name.padEnd(22)} ${f.pct.toFixed(1).padStart(5)}%`);
}

// Decision summary
const bestModelName = resGbdt.mae < resRidge.mae ? 'GBDT' : 'Ridge';
const bestMae = Math.min(resGbdt.mae, resRidge.mae);
const improvement = baseA.mae - bestMae;
console.log(`\n=== DECISION CHECK ===`);
console.log(`  Current Live Bot MAE: ${baseA.mae.toFixed(3)}c`);
console.log(`  Best AI (${bestModelName}) MAE:  ${bestMae.toFixed(3)}c (improvement: ${improvement >= 0 ? '+' : ''}${improvement.toFixed(3)}c)`);
console.log(`  Deploy threshold (>= 0.050c): ${improvement >= 0.05 ? 'PASS — DEPLOY!' : 'SKIP — under 0.05c gain'}`);

fs.writeFileSync(OUT_MODEL_PATH, JSON.stringify({
  bestModelName,
  improvementC: improvement,
  featureNames: FEATURE_NAMES,
  ridge: { mean: ridge.mean, std: ridge.std, w: ridge.w, bias: ridge.bias },
  gbdt: { base: gbdt.base, lr: gbdt.lr, trees: gbdt.trees },
  riskGbdt: { base: riskGbdt.base, lr: riskGbdt.lr, trees: riskGbdt.trees },
}, null, 2));
console.log(`Saved trained models to ${OUT_MODEL_PATH}`);
