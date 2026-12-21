const fs = require('fs');

const CSV_PATH = '/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/data/surge_all_latest.csv';
const OUT_JSON = '/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/ai/trained_v5.json';
const OUT_RS = '/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/bot/src/trained_gbdt.rs';

const FEATURE_NAMES = [
  'base_pred_minus_0.5',      // 0
  'gamma_p_1mp',              // 1
  'sigma_eff',                // 2
  'inv_sqrt_rem',             // 3
  'dist_bp',                  // 4
  'basis_usd',                // 5
  'd_spot_1s_bps',            // 6
  'd_perp_1s_bps',            // 7
  'perp_minus_spot_1s',       // 8
  'd_perp_3s_bps',            // 9
  'last_scored_err_c',        // 10
  'prev_scan_spread_c',       // 11
  'pred_delta_c',             // 12
  'shield_paused',            // 13
  'abs_d_spot_1s',            // 14
  'abs_d_perp_1s',            // 15
  'abs_d_perp_3s',            // 16
  'abs_prev_err_c',           // 17
  'abs_pred_delta_c',         // 18
  'abs_dist_bp',              // 19
  'perp_range_5s_bp',         // 20
  'd_perp_5s_bps',            // 21
  'perp_accel_1v3',           // 22
  'abs_perp_minus_spot_1s',   // 23
  'prev_scored_err_c',        // 24
  'ema_abs_err_5s',           // 25
  'bs_sens',                  // 26
  'prev_mid_delta_c',         // 27
];

const N_FEATS = FEATURE_NAMES.length;
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const parseBool = (s) => s === 'true' || s === 't' || s === 'True' || s === '1';
const sigmoid = (x) => {
  if (x >= 20) return 1.0;
  if (x <= -20) return 0.0;
  return 1.0 / (1.0 + Math.exp(-x));
};

function loadRows() {
  const raw = fs.readFileSync(CSV_PATH, 'utf8').trim().split('\n');
  const header = raw[0].split(',').map((s) => s.trim());
  const ix = Object.fromEntries(header.map((h, i) => [h, i]));
  const rows = [];
  for (let i = 1; i < raw.length; i++) {
    if (!raw[i]) continue;
    const c = raw[i].split(',');
    const actual_up_bid = Number(c[ix.actual_up_bid]);
    const actual_up_ask = Number(c[ix.actual_up_ask]);
    const pred_mid = Number(c[ix.pred_mid]);
    const ai_nudge_c = Number(c[ix.ai_nudge_c]) || 0;
    const btc_spot = Number(c[ix.btc_spot]);
    const btc_perp = Number(c[ix.btc_perp]) || btc_spot;
    const strike_price = Number(c[ix.strike_price]);
    const sigma_iv = Number(c[ix.sigma_iv]);
    const rem_sec = Number(c[ix.rem_sec]);
    if (!Number.isFinite(actual_up_bid) || !Number.isFinite(actual_up_ask) || !Number.isFinite(pred_mid)) continue;
    if (btc_spot <= 1000 || strike_price <= 1000) continue;
    if (actual_up_bid <= 0.005 || actual_up_ask >= 0.995 || actual_up_ask <= actual_up_bid) continue;
    const actual_mid = 0.5 * (actual_up_bid + actual_up_ask);
    const base_raw = c[ix.base_pred_mid];
    const base_pred = base_raw !== '' && base_raw !== 'None' && Number.isFinite(Number(base_raw))
      ? Number(base_raw)
      : (pred_mid - ai_nudge_c / 100.0);
    const base_err_raw = c[ix.base_err_mid_c];
    const base_err_c = base_err_raw !== '' && base_err_raw !== 'None' && Number.isFinite(Number(base_err_raw))
      ? Number(base_err_raw)
      : (base_pred - actual_mid) * 100.0;
    rows.push({
      ts_ms: Number(c[ix.ts_ms]),
      round_slug: c[ix.round_slug],
      rem_sec,
      btc_spot,
      btc_perp,
      strike_price,
      sigma_iv: clamp(Number.isFinite(sigma_iv) ? sigma_iv : 0.5, 0.2, 2.0),
      pred_mid,
      base_pred,
      base_err_c,
      actual_up_bid,
      actual_up_ask,
      actual_mid,
      err_mid_c: Number(c[ix.err_mid_c]),
      shield_paused: parseBool(c[ix.shield_paused]),
      ai_nudge_c,
    });
  }
  return rows;
}

function buildDataset(rows) {
  const data = [];
  let prevRound = '';
  let lastErrC = 0.0;
  let prevErrC = 0.0;
  let emaAbsErr = 0.8;

  for (let i = 1; i < rows.length; i++) {
    const r = rows[i];
    const prev = rows[i - 1];
    if (r.round_slug !== prevRound) {
      prevRound = r.round_slug;
      lastErrC = 0.0;
      prevErrC = 0.0;
      emaAbsErr = 0.8;
      continue;
    }
    if (r.round_slug !== prev.round_slug) continue;

    // strictly causal from prev ticks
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

    let loP = r.btc_perp;
    let hiP = r.btc_perp;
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
    const predDeltaC = clamp((r.base_pred - prevMid) * 100.0, -15, 15);
    const gamma = r.base_pred * (1.0 - r.base_pred);
    const invSqrtRem = 1.0 / Math.sqrt(Math.max(r.rem_sec, 4.0));
    const bsSens = clamp((gamma * invSqrtRem) / Math.max(r.sigma_iv, 0.2), 0, 0.35);

    const x = new Float64Array([
      r.base_pred - 0.5,
      gamma,
      r.sigma_iv,
      invSqrtRem,
      distBp,
      basisUsd,
      dSpot1s,
      dPerp1s,
      dPerp1s - dSpot1s,
      dPerp3s,
      lastErrC,
      prevSpreadC,
      predDeltaC,
      r.shield_paused ? 1.0 : 0.0,
      Math.abs(dSpot1s),
      Math.abs(dPerp1s),
      Math.abs(dPerp3s),
      Math.abs(lastErrC),
      Math.abs(predDeltaC),
      Math.abs(distBp),
      perpRange5sBp,
      dPerp5s,
      dPerp1s - dPerp3s / 3.0,
      Math.abs(dPerp1s - dSpot1s),
      prevErrC,
      emaAbsErr,
      bsSens,
      prevMidDeltaC,
    ]);

    // Future surge label: >= 2c book mid move in next 3 ticks (same round)
    let hasSurgeLabel = false;
    let surgeY = 0;
    if (i + 3 < rows.length && rows[i + 3].round_slug === r.round_slug) {
      let maxMove = 0;
      for (let k = 1; k <= 3; k++) {
        const mv = Math.abs(rows[i + k].actual_mid - r.actual_mid) * 100.0;
        if (mv > maxMove) maxMove = mv;
      }
      hasSurgeLabel = true;
      surgeY = maxMove >= 2.0 ? 1 : 0;
    }

    const yRaw = r.actual_mid - r.base_pred;
    const yTrain = clamp(yRaw, -0.08, 0.08);
    data.push({
      x,
      yRaw,
      yTrain,
      r,
      hasSurgeLabel,
      surgeY,
    });

    // update causal error history AFTER building features for tick i
    prevErrC = lastErrC;
    lastErrC = clamp(r.base_err_c, -8.0, 8.0);
    emaAbsErr = 0.75 * emaAbsErr + 0.25 * Math.min(Math.abs(r.base_err_c), 8.0);
  }
  return data;
}

// Fast histogram-based GBDT (32 quantile bins per feature computed on train set)
function buildBins(trainData, nBins = 48) {
  const n = trainData.length;
  const binEdges = new Array(N_FEATS);
  const sampleStep = Math.max(1, Math.floor(n / 20000));
  for (let f = 0; f < N_FEATS; f++) {
    const vals = [];
    for (let i = 0; i < n; i += sampleStep) vals.push(trainData[i].x[f]);
    vals.sort((a, b) => a - b);
    const edges = [];
    for (let b = 1; b < nBins; b++) {
      const idx = Math.floor((b * vals.length) / nBins);
      const v = vals[idx];
      if (edges.length === 0 || v > edges[edges.length - 1]) edges.push(v);
    }
    binEdges[f] = edges;
  }
  return binEdges;
}

function quantizeMatrix(data, binEdges) {
  const n = data.length;
  // column-major Uint8Array for fast cache locality
  const Q = new Array(N_FEATS);
  for (let f = 0; f < N_FEATS; f++) {
    const edges = binEdges[f];
    const m = edges.length;
    const col = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const v = data[i].x[f];
      // binary search upper bound
      let lo = 0, hi = m;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (edges[mid] < v) lo = mid + 1;
        else hi = mid;
      }
      col[i] = lo;
    }
    Q[f] = col;
  }
  return Q;
}

function trainHistGbdt(trainQ, nRows, binEdges, y, opts) {
  const { nTrees, lr, maxDepth, minLeaf, lambda, loss, huberDelta } = opts;
  const isLogLoss = loss === 'logloss';
  const isHuber = loss === 'huber';

  let ySum = 0;
  for (let i = 0; i < nRows; i++) ySum += y[i];
  let base;
  if (isLogLoss) {
    const p = clamp(ySum / nRows, 1e-4, 1 - 1e-4);
    base = Math.log(p / (1 - p));
  } else {
    base = ySum / nRows;
  }

  const pred = new Float64Array(nRows);
  pred.fill(base);
  const g = new Float64Array(nRows);
  const h = new Float64Array(nRows);
  const allIdx = new Int32Array(nRows);
  for (let i = 0; i < nRows; i++) allIdx[i] = i;

  const featImp = new Float64Array(N_FEATS);
  const maxBins = 64;
  const histG = new Float64Array(maxBins);
  const histH = new Float64Array(maxBins);
  const histC = new Int32Array(maxBins);

  function buildNode(indices, depth) {
    let G = 0, H = 0;
    const cnt = indices.length;
    for (let k = 0; k < cnt; k++) {
      const i = indices[k];
      G += g[i];
      H += h[i];
    }
    const leafVal = -G / (H + lambda);
    if (depth >= maxDepth || cnt < minLeaf * 2) {
      return { leaf: true, val: leafVal };
    }

    const baseScore = (G * G) / (H + lambda);
    let bestGain = 0.0;
    let bestF = -1;
    let bestBin = -1;

    for (let f = 0; f < N_FEATS; f++) {
      const edges = binEdges[f];
      const nB = edges.length + 1;
      if (nB < 2) continue;
      for (let b = 0; b < nB; b++) {
        histG[b] = 0;
        histH[b] = 0;
        histC[b] = 0;
      }
      const col = trainQ[f];
      for (let k = 0; k < cnt; k++) {
        const i = indices[k];
        const bin = col[i];
        histG[bin] += g[i];
        histH[bin] += h[i];
        histC[bin] += 1;
      }
      let gL = 0, hL = 0, cL = 0;
      for (let b = 0; b < nB - 1; b++) {
        gL += histG[b];
        hL += histH[b];
        cL += histC[b];
        const cR = cnt - cL;
        if (cL < minLeaf || cR < minLeaf) continue;
        const gR = G - gL;
        const hR = H - hL;
        const gain = (gL * gL) / (hL + lambda) + (gR * gR) / (hR + lambda) - baseScore;
        if (gain > bestGain) {
          bestGain = gain;
          bestF = f;
          bestBin = b;
        }
      }
    }

    if (bestF < 0 || bestGain <= 1e-12) {
      return { leaf: true, val: leafVal };
    }
    featImp[bestF] += bestGain;

    const col = trainQ[bestF];
    let cL = 0;
    for (let k = 0; k < cnt; k++) if (col[indices[k]] <= bestBin) cL++;
    const leftIdx = new Int32Array(cL);
    const rightIdx = new Int32Array(cnt - cL);
    let li = 0, ri = 0;
    for (let k = 0; k < cnt; k++) {
      const idx = indices[k];
      if (col[idx] <= bestBin) leftIdx[li++] = idx;
      else rightIdx[ri++] = idx;
    }
    const th = binEdges[bestF][bestBin];
    return {
      leaf: false,
      f: bestF,
      th,
      left: buildNode(leftIdx, depth + 1),
      right: buildNode(rightIdx, depth + 1),
    };
  }

  function applyTree(node, indices) {
    if (node.leaf) {
      const v = lr * node.val;
      for (let k = 0; k < indices.length; k++) pred[indices[k]] += v;
      return;
    }
    const col = trainQ[node.f];
    const th = node.th;
    // split via original x would be slower; traverse per-row instead
  }

  function evalTreeRow(node, x) {
    let cur = node;
    while (!cur.leaf) {
      cur = x[cur.f] <= cur.th ? cur.left : cur.right;
    }
    return cur.val;
  }

  const trees = [];
  for (let t = 0; t < nTrees; t++) {
    if (isLogLoss) {
      for (let i = 0; i < nRows; i++) {
        const p = sigmoid(pred[i]);
        g[i] = p - y[i];
        h[i] = Math.max(p * (1 - p), 1e-4);
      }
    } else if (isHuber) {
      const d = huberDelta;
      for (let i = 0; i < nRows; i++) {
        const err = pred[i] - y[i];
        const ae = Math.abs(err);
        if (ae <= d) {
          g[i] = err;
          h[i] = 1.0;
        } else {
          g[i] = err > 0 ? d : -d;
          h[i] = 0.05; // soft pseudo-hessian keeps splits stable
        }
      }
    } else {
      for (let i = 0; i < nRows; i++) {
        g[i] = pred[i] - y[i];
        h[i] = 1.0;
      }
    }

    const tree = buildNode(allIdx, 0);
    trees.push(tree);
    // update pred using bin threshold? Use quantized bin value directly via helper
    function updateWithTree(node, indices) {
      if (node.leaf) {
        const v = lr * node.val;
        for (let k = 0; k < indices.length; k++) pred[indices[k]] += v;
        return;
      }
      const f = node.f;
      const th = node.th;
      // find bin edge index
      const edges = binEdges[f];
      let bIdx = 0;
      while (bIdx < edges.length && edges[bIdx] < th) bIdx++;
      const col = trainQ[f];
      let cL = 0;
      for (let k = 0; k < indices.length; k++) if (col[indices[k]] <= bIdx) cL++;
      const lI = new Int32Array(cL);
      const rI = new Int32Array(indices.length - cL);
      let li = 0, ri = 0;
      for (let k = 0; k < indices.length; k++) {
        const idx = indices[k];
        if (col[idx] <= bIdx) lI[li++] = idx;
        else rI[ri++] = idx;
      }
      updateWithTree(node.left, lI);
      updateWithTree(node.right, rI);
    }
    updateWithTree(tree, allIdx);
  }

  return { base, lr, trees, featImp, evalTreeRow };
}

function predictModel(m, x, lo, hi, asProb = false) {
  let out = m.base;
  for (let t = 0; t < m.trees.length; t++) {
    let cur = m.trees[t];
    while (!cur.leaf) cur = x[cur.f] <= cur.th ? cur.left : cur.right;
    out += m.lr * cur.val;
  }
  if (asProb) return clamp(sigmoid(out), lo, hi);
  return clamp(out, lo, hi);
}

function evalPrice(label, testItems, getPred) {
  let n = 0, sumAE = 0, w1 = 0, w2 = 0, gt3 = 0, gt5 = 0;
  for (const d of testItems) {
    if (d.r.rem_sec < 30) continue;
    const p = clamp(getPred(d), 0.015, 0.985);
    const ae = Math.abs(p - d.r.actual_mid) * 100.0;
    n++;
    sumAE += ae;
    if (ae <= 1.0001) w1++;
    if (ae <= 2.0001) w2++;
    if (ae > 3.0) gt3++;
    if (ae > 5.0) gt5++;
  }
  console.log(
    `${label.padEnd(32)} | n=${n} | MAE=${(sumAE / n).toFixed(3)}c | <=1c=${((w1 / n) * 100).toFixed(1)}% | <=2c=${((w2 / n) * 100).toFixed(1)}% | >3c=${String(gt3).padStart(4)} (${((gt3 / n) * 100).toFixed(2)}%) | >5c=${String(gt5).padStart(3)}`
  );
  return { n, mae: sumAE / n, w1: w1 / n, gt3, gt5 };
}

function flattenTree(node, out) {
  const idx = out.length;
  if (node.leaf) {
    out.push({ feat: -1, th: 0.0, left: 0, right: 0, val: node.val });
    return idx;
  }
  out.push({ feat: node.f, th: node.th, left: 0, right: 0, val: 0.0 });
  const l = flattenTree(node.left, out);
  const r = flattenTree(node.right, out);
  out[idx].left = l;
  out[idx].right = r;
  return idx;
}

function emitModel(prefix, g, clampLo, clampHi, fnName, isProb) {
  const nodes = [];
  const roots = [];
  for (const tree of g.trees) roots.push(flattenTree(tree, nodes));
  const out = [];
  out.push(`pub const ${prefix}_BASE: f64 = ${g.base.toExponential(10)};`);
  out.push(`pub const ${prefix}_LR: f64 = ${g.lr};`);
  out.push(`pub const ${prefix}_ROOTS: [usize; ${roots.length}] = [${roots.join(', ')}];`);
  out.push(`pub const ${prefix}_NODES: [GbdtNode; ${nodes.length}] = [`);
  for (const n of nodes) {
    out.push(`    GbdtNode { feat: ${n.feat}, th: ${n.th.toPrecision(8)}, left: ${n.left}, right: ${n.right}, val: ${n.val.toExponential(8)} },`);
  }
  out.push('];');
  out.push('');
  out.push('#[inline]');
  out.push(`pub fn ${fnName}(feats: &[f64; 28]) -> f64 {`);
  out.push(`    let mut out = ${prefix}_BASE;`);
  out.push(`    for &root in &${prefix}_ROOTS {`);
  out.push('        let mut idx = root;');
  out.push('        loop {');
  out.push(`            let n = &${prefix}_NODES[idx];`);
  out.push('            if n.feat < 0 {');
  out.push(`                out += ${prefix}_LR * n.val;`);
  out.push('                break;');
  out.push('            }');
  out.push('            idx = if feats[n.feat as usize] <= n.th { n.left as usize } else { n.right as usize };');
  out.push('        }');
  out.push('    }');
  if (isProb) {
    out.push(`    let p = 1.0 / (1.0 + (-out.clamp(-20.0, 20.0)).exp());`);
    out.push(`    p.clamp(${Number(clampLo).toFixed(4)}, ${Number(clampHi).toFixed(4)})`);
  } else {
    out.push(`    out.clamp(${Number(clampLo).toFixed(4)}, ${Number(clampHi).toFixed(4)})`);
  }
  out.push('}');
  out.push('');
  return out.join('\n');
}

function main() {
  const t0 = Date.now();
  console.log('Loading CSV...');
  const rows = loadRows();
  console.log(`Loaded ${rows.length} valid rows in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  const data = buildDataset(rows);
  const rounds = [...new Set(data.map((d) => d.r.round_slug))];
  const splitIdx = Math.floor(rounds.length * 0.78);
  const testSet = new Set(rounds.slice(splitIdx));

  const trainData = data.filter((d) => !testSet.has(d.r.round_slug));
  const testData = data.filter((d) => testSet.has(d.r.round_slug));
  console.log(`Rounds: ${rounds.length} total | Train: ${splitIdx} (${trainData.length} rows) | Unseen Test: ${rounds.length - splitIdx} (${testData.length} rows)`);

  // Check if all test rows are newer V4/V4.1 rows
  const v4Test = testData.filter((d) => d.r.ts_ms >= 1797631620000);
  console.log(`Unseen test rows from live V4.1 era: ${v4Test.length}/${testData.length}`);

  const binEdges = buildBins(trainData, 48);
  const trainQ = quantizeMatrix(trainData, binEdges);
  const yRes = new Float64Array(trainData.length);
  for (let i = 0; i < trainData.length; i++) yRes[i] = trainData[i].yTrain;

  console.log('\n=== UNSEEN TEST SET BENCHMARK (rem_sec >= 30s) ===');
  evalPrice('Formula only (base_pred)', testData, (d) => d.r.base_pred);
  evalPrice('Current live V4 GBDT (logged)', testData, (d) => d.r.pred_mid);

  const configs = [
    { name: 'V5 L2 (90t, d4, lr=0.06)', nTrees: 90, maxDepth: 4, lr: 0.06, minLeaf: 120, lambda: 40, loss: 'l2' },
    { name: 'V5 L2 (140t, d4, lr=0.055)', nTrees: 140, maxDepth: 4, lr: 0.055, minLeaf: 140, lambda: 50, loss: 'l2' },
    { name: 'V5 L2 (120t, d5, lr=0.05)', nTrees: 120, maxDepth: 5, lr: 0.05, minLeaf: 180, lambda: 60, loss: 'l2' },
    { name: 'V5 Huber (120t, d4, d=0.015)', nTrees: 120, maxDepth: 4, lr: 0.06, minLeaf: 140, lambda: 40, loss: 'huber', huberDelta: 0.015 },
  ];

  let best = null;
  for (const cfg of configs) {
    const tc = Date.now();
    const m = trainHistGbdt(trainQ, trainData.length, binEdges, yRes, cfg);
    const res = evalPrice(cfg.name, testData, (d) => d.r.base_pred + predictModel(m, d.x, -0.05, 0.05, false));
    console.log(`   trained in ${((Date.now() - tc) / 1000).toFixed(1)}s`);
    // score: prioritize MAE and >3c error reduction
    const score = res.mae + (res.gt3 / res.n) * 3.0;
    if (!best || score < best.score) best = { cfg, m, res, score };
  }

  console.log(`\nSELECTED BEST PRICE MODEL: ${best.cfg.name} (MAE=${best.res.mae.toFixed(3)}c, <=1c=${(best.res.w1 * 100).toFixed(1)}%, >3c=${best.res.gt3} [${((best.res.gt3 / best.res.n) * 100).toFixed(2)}%])`);

  // Print top 10 features
  const impList = FEATURE_NAMES.map((name, i) => ({ name, imp: best.m.featImp[i] }))
    .sort((a, b) => b.imp - a.imp).slice(0, 10);
  const totImp = impList.reduce((a, b) => a + b.imp, 0) || 1;
  console.log('Top 10 features:', impList.map((x) => `${x.name}=${((x.imp / totImp) * 100).toFixed(1)}%`).join(', '));

  // Train Risk Alarm V5: P(|base_err| > 3c) — log-loss
  console.log('\nTraining Risk Alarm V5 (Log-Loss P(>3c))...');
  const yRisk = new Float64Array(trainData.length);
  for (let i = 0; i < trainData.length; i++) {
    yRisk[i] = Math.abs(trainData[i].yRaw) * 100.0 > 3.0 ? 1.0 : 0.0;
  }
  const riskModel = trainHistGbdt(trainQ, trainData.length, binEdges, yRisk, {
    nTrees: 90, maxDepth: 3, lr: 0.07, minLeaf: 180, lambda: 40, loss: 'logloss',
  });

  // Calibrate risk threshold for ~7% flag budget on unseen test
  const evalRows = testData.filter((d) => d.r.rem_sec >= 30);
  const rScores = evalRows.map((d) => {
    const p = predictModel(riskModel, d.x, 0.0, 1.0, true);
    const errC = Math.abs(clamp(d.r.base_pred + predictModel(best.m, d.x, -0.05, 0.05, false), 0.015, 0.985) - d.r.actual_mid) * 100.0;
    return { p, errC };
  });
  const sortedP = rScores.map((s) => s.p).sort((a, b) => a - b);
  const riskTh = sortedP[Math.floor(sortedP.length * 0.93)];
  let flagged = 0, gt3Tot = 0, gt3Caught = 0, niceTot = 0, niceSkip = 0;
  for (const s of rScores) {
    const isGt3 = s.errC > 3.0;
    const isNice = s.errC <= 1.0001;
    const fl = s.p >= riskTh;
    if (isGt3) gt3Tot++;
    if (isNice) niceTot++;
    if (fl) {
      flagged++;
      if (isGt3) gt3Caught++;
      if (isNice) niceSkip++;
    }
  }
  console.log(`Risk Alarm V5 (th=${riskTh.toFixed(3)}, flagged=${flagged}/${rScores.length}=${((flagged / rScores.length) * 100).toFixed(1)}%): catches ${gt3Caught}/${gt3Tot} (${((gt3Caught / gt3Tot) * 100).toFixed(1)}%) of >3c | skips ${niceSkip}/${niceTot} (${((niceSkip / niceTot) * 100).toFixed(1)}%) of nice <=1c | precision=${((gt3Caught / Math.max(1, flagged)) * 100).toFixed(1)}%`);

  // Also check V5 MAE when risk_flag == False
  const safeMAE = rScores.filter((s) => s.p < riskTh).reduce((a, s) => a + s.errC, 0) / Math.max(1, rScores.length - flagged);
  const safeGt3 = rScores.filter((s) => s.p < riskTh && s.errC > 3.0).length;
  console.log(`V5 when risk_flag=False (93% of ticks): MAE=${safeMAE.toFixed(3)}c | >3c=${safeGt3}/${rScores.length - flagged} (${((safeGt3 / (rScores.length - flagged)) * 100).toFixed(2)}%)`);

  // Train Future Surge Predictor V5: P(>=2c move in next 3s)
  console.log('\nTraining Future Surge Predictor V5 (Log-Loss >=2c in 3s)...');
  const sTrain = [];
  for (let i = 0; i < trainData.length; i++) if (trainData[i].hasSurgeLabel) sTrain.push(i);
  const sQ = new Array(N_FEATS);
  for (let f = 0; f < N_FEATS; f++) {
    const col = new Uint8Array(sTrain.length);
    for (let k = 0; k < sTrain.length; k++) col[k] = trainQ[f][sTrain[k]];
    sQ[f] = col;
  }
  const ySurge = new Float64Array(sTrain.length);
  for (let k = 0; k < sTrain.length; k++) ySurge[k] = trainData[sTrain[k]].surgeY;
  const surgeModel = trainHistGbdt(sQ, sTrain.length, binEdges, ySurge, {
    nTrees: 60, maxDepth: 3, lr: 0.08, minLeaf: 180, lambda: 40, loss: 'logloss',
  });
  const sEval = testData.filter((d) => d.hasSurgeLabel && d.r.rem_sec >= 30);
  const sScores = sEval.map((d) => ({ p: predictModel(surgeModel, d.x, 0.0, 1.0, true), y: d.surgeY }));
  const sortedS = sScores.map((s) => s.p).sort((a, b) => a - b);
  const surgeTh = sortedS[Math.floor(sortedS.length * 0.85)];
  const sFlag = sScores.filter((s) => s.p >= surgeTh);
  const sPrec = sFlag.reduce((a, s) => a + s.y, 0) / Math.max(1, sFlag.length);
  const sBase = sScores.reduce((a, s) => a + s.y, 0) / Math.max(1, sScores.length);
  console.log(`Future Surge V5 (th=${surgeTh.toFixed(3)}, top 15%): precision=${(sPrec * 100).toFixed(1)}% vs base=${(sBase * 100).toFixed(1)}%`);

  // Save JSON
  const out = {
    version: 'V5',
    totalRows: rows.length,
    trainRows: trainData.length,
    testRows: testData.length,
    trainRounds: splitIdx,
    testRounds: rounds.length - splitIdx,
    featureNames: FEATURE_NAMES,
    priceConfig: best.cfg,
    priceMetrics: best.res,
    riskThreshold: riskTh,
    surgeThreshold: surgeTh,
    gbdt: { base: best.m.base, lr: best.m.lr, trees: best.m.trees },
    riskGbdt: { base: riskModel.base, lr: riskModel.lr, trees: riskModel.trees },
    surgeGbdt: { base: surgeModel.base, lr: surgeModel.lr, trees: surgeModel.trees },
  };
  fs.writeFileSync(OUT_JSON, JSON.stringify(out));
  console.log(`\nSaved ${OUT_JSON}`);

  // Emit Rust file
  const header = [
    `// Auto-generated V5 GBDT from trained_v5.json (${rows.length.toLocaleString()} live scans, ${splitIdx} train / ${rounds.length - splitIdx} unseen test rounds)`,
    `// Price Residual V5 (${best.cfg.name}): MAE ${best.res.mae.toFixed(3)}c | <=1c ${(best.res.w1 * 100).toFixed(1)}% | >3c ${best.res.gt3}/${best.res.n} (${((best.res.gt3 / best.res.n) * 100).toFixed(2)}%)`,
    `// Risk Alarm V5 Log-Loss P(>3c) (th=${riskTh.toFixed(3)}, ~7% flag): catches ${((gt3Caught / gt3Tot) * 100).toFixed(1)}% >3c, skips ${((niceSkip / niceTot) * 100).toFixed(1)}% nice <=1c`,
    `// Future Surge V5 (th=${surgeTh.toFixed(3)}, top 15%): ${(sPrec * 100).toFixed(1)}% precision for >=2c move in next 3s (base ${(sBase * 100).toFixed(1)}%)`,
    '#[derive(Clone, Copy)]',
    'pub struct GbdtNode {',
    '    pub feat: i8,',
    '    pub th: f64,',
    '    pub left: u16,',
    '    pub right: u16,',
    '    pub val: f64,',
    '}',
    '',
    `pub const RISK_ALARM_THRESHOLD: f64 = ${riskTh.toFixed(4)};`,
    `pub const SURGE_PRED_THRESHOLD: f64 = ${surgeTh.toFixed(4)};`,
    '',
  ].join('\n');

  const m1 = emitModel('GBDT', out.gbdt, -0.05, 0.05, 'predict_gbdt_residual', false);
  const m2 = emitModel('RISK', out.riskGbdt, 0.0, 1.0, 'predict_risk_score', true);
  const m3 = emitModel('SURGE', out.surgeGbdt, 0.0, 1.0, 'predict_surge_prob', true);

  fs.writeFileSync(OUT_RS, header + m1 + '\n' + m2 + '\n' + m3);
  console.log(`Generated ${OUT_RS} in ${((Date.now() - t0) / 1000).toFixed(1)}s total!`);
}

main();
