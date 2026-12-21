const fs = require('fs');

const CSV_PATH = '/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/data/surge_v7.csv';
const OUT_OPT1_RS = '/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/bot/src/trained_gbdt_opt1.rs';
const OUT_OPT2_RS = '/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/bot/src/trained_gbdt_opt2.rs';

const V5_1_START_TS = 1797724230000; // 2026-12-19 23:50:30Z
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const parseBool = (s) => s === 'true' || s === 't' || s === 'True' || s === '1';
const sigmoid = (x) => (x >= 20 ? 1.0 : x <= -20 ? 0.0 : 1.0 / (1.0 + Math.exp(-x)));

function loadRows() {
  const raw = fs.readFileSync(CSV_PATH, 'utf8').trim().split('\n');
  const h = raw[0].split(',').map((s) => s.trim());
  const ix = Object.fromEntries(h.map((k, i) => [k, i]));
  const num = (c, k, def = 0) => {
    const v = c[ix[k]];
    if (v === undefined || v === '' || v === 'None' || v === 'null') return def;
    const n = Number(v);
    return Number.isFinite(n) ? n : def;
  };
  const rows = [];
  for (let i = 1; i < raw.length; i++) {
    if (!raw[i]) continue;
    const c = raw[i].split(',');
    const ab = num(c, 'actual_up_bid', NaN);
    const aa = num(c, 'actual_up_ask', NaN);
    const pm = num(c, 'pred_mid', NaN);
    const spot = num(c, 'btc_spot', 0);
    const strike = num(c, 'strike_price', 0);
    if (!Number.isFinite(ab) || !Number.isFinite(aa) || !Number.isFinite(pm)) continue;
    if (spot <= 1000 || strike <= 1000 || ab <= 0.005 || aa >= 0.995 || aa <= ab) continue;
    const amid = 0.5 * (ab + aa);
    const aiNudge = num(c, 'ai_nudge_c', 0);
    const baseRaw = num(c, 'base_pred_mid', NaN);
    const basePred = Number.isFinite(baseRaw) ? baseRaw : (pm - aiNudge / 100.0);
    const baseErrRaw = num(c, 'base_err_mid_c', NaN);
    const baseErrC = Number.isFinite(baseErrRaw) ? baseErrRaw : (basePred - amid) * 100.0;
    const has7 = c[ix.bn_perp_obi5] !== '' && c[ix.bn_perp_obi5] !== 'None' && c[ix.bn_perp_obi5] !== undefined;
    rows.push({
      ts: num(c, 'ts_ms', 0),
      slug: c[ix.round_slug],
      rem: num(c, 'rem_sec', 0),
      spot,
      perp: num(c, 'btc_perp', spot) || spot,
      strike,
      iv: clamp(num(c, 'sigma_iv', 0.5), 0.2, 2.0),
      ab, aa, amid,
      pm,
      basePred,
      baseErrC,
      shield: parseBool(c[ix.shield_paused]),
      riskFlag: parseBool(c[ix.risk_flag]),
      has7,
      bn_spot_obi5: clamp(num(c, 'bn_spot_obi5', 0), -1, 1),
      bn_perp_obi5: clamp(num(c, 'bn_perp_obi5', 0), -1, 1),
      bn_spot_cvd_1s: clamp(num(c, 'bn_spot_cvd_1s', 0) / 100000.0, -20, 20),
      bn_perp_cvd_1s: clamp(num(c, 'bn_perp_cvd_1s', 0) / 100000.0, -20, 20),
      bn_perp_vol_1s: clamp(num(c, 'bn_perp_vol_1s', 0) / 100000.0, 0, 50),
      d_perp_500_bp: clamp(num(c, 'd_perp_500_bp', 0), -15, 15),
      d_spot_500_bp: clamp(num(c, 'd_spot_500_bp', 0), -15, 15),
    });
  }
  return rows;
}

function buildDataset(rows, use35 = false) {
  const data = [];
  let prevRound = '';
  let lastErrC = 0, prevErrC = 0, emaAbsErr = 0.8;
  for (let i = 1; i < rows.length; i++) {
    const r = rows[i], prev = rows[i - 1];
    if (r.slug !== prevRound) {
      prevRound = r.slug;
      lastErrC = 0; prevErrC = 0; emaAbsErr = 0.8;
      continue;
    }
    if (r.slug !== prev.slug) continue;

    const prevMid = prev.amid;
    const prevPrevMid = (i >= 2 && rows[i - 2].slug === r.slug) ? rows[i - 2].amid : prevMid;
    const prevMidDeltaC = clamp((prevMid - prevPrevMid) * 100.0, -15, 15);
    const prevSpreadC = clamp((prev.aa - prev.ab) * 100.0, 1.0, 25.0);
    const dSpot1s = clamp(((r.spot - prev.spot) / r.spot) * 10000.0, -15, 15);
    const dPerp1s = clamp(((r.perp - prev.perp) / r.spot) * 10000.0, -15, 15);
    const dPerp3s = (i >= 3 && rows[i - 3].slug === r.slug)
      ? clamp(((r.perp - rows[i - 3].perp) / r.spot) * 10000.0, -25, 25) : dPerp1s;
    const dPerp5s = (i >= 5 && rows[i - 5].slug === r.slug)
      ? clamp(((r.perp - rows[i - 5].perp) / r.spot) * 10000.0, -35, 35) : dPerp3s;
    let loP = r.perp, hiP = r.perp;
    for (let k = 1; k <= 5; k++) {
      if (i - k >= 0 && rows[i - k].slug === r.slug) {
        const p = rows[i - k].perp;
        if (p < loP) loP = p;
        if (p > hiP) hiP = p;
      }
    }
    const perpRange5sBp = clamp(((hiP - loP) / r.spot) * 10000.0, 0, 40);
    const distBp = clamp(((r.spot - r.strike) / r.strike) * 10000.0, -50, 50);
    const basisUsd = clamp(r.perp - r.spot, -60, 60);
    const predDeltaC = clamp((r.basePred - prevMid) * 100.0, -15, 15);
    const gamma = r.basePred * (1.0 - r.basePred);
    const invSqrtRem = 1.0 / Math.sqrt(Math.max(r.rem, 4.0));
    const bsSens = clamp((gamma * invSqrtRem) / Math.max(r.iv, 0.2), 0, 0.35);

    const base28 = [
      r.basePred - 0.5, gamma, r.iv, invSqrtRem, distBp, basisUsd,
      dSpot1s, dPerp1s, dPerp1s - dSpot1s, dPerp3s, lastErrC, prevSpreadC,
      predDeltaC, r.shield ? 1.0 : 0.0,
      Math.abs(dSpot1s), Math.abs(dPerp1s), Math.abs(dPerp3s), Math.abs(lastErrC),
      Math.abs(predDeltaC), Math.abs(distBp), perpRange5sBp, dPerp5s,
      dPerp1s - dPerp3s / 3.0, Math.abs(dPerp1s - dSpot1s), prevErrC, emaAbsErr,
      bsSens, prevMidDeltaC,
    ];
    const x = new Float64Array(
      use35
        ? [...base28, r.bn_spot_obi5, r.bn_perp_obi5, r.bn_spot_cvd_1s, r.bn_perp_cvd_1s, r.bn_perp_vol_1s, r.d_perp_500_bp, r.d_spot_500_bp,
           Math.abs(r.bn_perp_cvd_1s) / Math.max(r.bn_perp_vol_1s, 1e-6),
           r.d_perp_500_bp * (distBp >= 0 ? 1 : -1),
           emaAbsErr * perpRange5sBp]
        : base28
    );

    let hasSurge = false, surgeY = 0;
    if (i + 3 < rows.length && rows[i + 3].slug === r.slug) {
      let mx = 0;
      for (let k = 1; k <= 3; k++) {
        const mv = Math.abs(rows[i + k].amid - r.amid) * 100.0;
        if (mv > mx) mx = mv;
      }
      hasSurge = true;
      surgeY = mx >= 2.0 ? 1 : 0;
    }

    const yRaw = r.amid - r.basePred;
    data.push({ spike: Math.abs(r.d_perp_500_bp) >= 0.65 || r.riskFlag, x, yRaw, yTrain: clamp(yRaw, -0.08, 0.08), r, hasSurge, surgeY });

    prevErrC = lastErrC;
    lastErrC = clamp(r.baseErrC, -8.0, 8.0);
    emaAbsErr = 0.75 * emaAbsErr + 0.25 * Math.min(Math.abs(r.baseErrC), 8.0);
  }
  return data;
}

function buildBins(trainData, nF, nBins = 48) {
  const n = trainData.length, binEdges = new Array(nF), step = Math.max(1, Math.floor(n / 20000));
  for (let f = 0; f < nF; f++) {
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

function quantize(data, binEdges, nF) {
  const n = data.length, Q = new Array(nF);
  for (let f = 0; f < nF; f++) {
    const edges = binEdges[f], m = edges.length, col = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const v = data[i].x[f];
      let lo = 0, hi = m;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (edges[mid] < v) lo = mid + 1; else hi = mid; }
      col[i] = lo;
    }
    Q[f] = col;
  }
  return Q;
}

function trainGbdt(trainQ, nRows, nF, binEdges, y, w, opts) {
  const { nTrees, lr, maxDepth, minLeaf, lambda, loss } = opts;
  const isLogLoss = loss === 'logloss';
  let ySum = 0, wSum = 0;
  for (let i = 0; i < nRows; i++) { const wi = w ? w[i] : 1.0; ySum += wi * y[i]; wSum += wi; }
  const mean = ySum / wSum;
  const base = isLogLoss ? Math.log(clamp(mean, 1e-4, 1 - 1e-4) / (1 - clamp(mean, 1e-4, 1 - 1e-4))) : mean;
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
    for (let f = 0; f < nF; f++) {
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
      for (let i = 0; i < nRows; i++) { const wi = w ? w[i] : 1.0; const p = sigmoid(pred[i]); g[i] = wi * (p - y[i]); h[i] = wi * Math.max(p * (1 - p), 1e-4); }
    } else {
      for (let i = 0; i < nRows; i++) { const wi = w ? w[i] : 1.0; g[i] = wi * (pred[i] - y[i]); h[i] = wi; }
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
    if (d.r.rem < 30 || d.r.rem > 285) continue;
    const p = clamp(getP(d), 0.015, 0.985);
    const e = Math.abs(p - d.r.amid) * 100.0;
    const pb = Math.max(1, Math.min(98, Math.floor((p - 0.005 + 0.0050001) * 100))) / 100;
    const pa = Math.min(99, pb + 0.01);
    n++; mae += e; if (e <= 1.0001) w1++; if (e > 3) gt3++; if (e > 5) gt5++;
    if (Math.abs(pb - d.r.ab) < 1e-6 && Math.abs(pa - d.r.aa) < 1e-6) ex++;
  }
  console.log(`${label.padEnd(40)} | n=${String(n).padStart(5)} | MAE=${(mae / n).toFixed(3)}c | <=1c=${((w1 / n) * 100).toFixed(1)}% | exactBA=${((ex / n) * 100).toFixed(1)}% | >3c=${String(gt3).padStart(4)} (${((gt3 / n) * 100).toFixed(2)}%) | >5c=${gt5}`);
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

function emitRs(outPath, comment, nF, mPrice, mRisk, rTh, mSurge, sTh) {
  const emitOne = (prefix, g, lo, hi, fnName, isProb) => {
    const nodes = [], roots = [];
    for (const t of g.trees) roots.push(flatten(t, nodes));
    return [
      `pub const ${prefix}_BASE: f64 = ${g.base.toExponential(10)};`,
      `pub const ${prefix}_LR: f64 = ${g.lr};`,
      `pub const ${prefix}_ROOTS: [usize; ${roots.length}] = [${roots.join(', ')}];`,
      `pub const ${prefix}_NODES: [GbdtNode; ${nodes.length}] = [`,
      ...nodes.map((n) => `    GbdtNode { feat: ${n.feat}, th: ${n.th.toPrecision(8)}, left: ${n.left}, right: ${n.right}, val: ${n.val.toExponential(8)} },`),
      '];', '', '#[inline]', `pub fn ${fnName}(feats: &[f64; ${nF}]) -> f64 {`,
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
    ].join('\n');
  };
  const hdr = [
    `// ${comment}`,
    '#[derive(Clone, Copy)]',
    'pub struct GbdtNode { pub feat: i8, pub th: f64, pub left: u16, pub right: u16, pub val: f64 }',
    '',
    `pub const RISK_ALARM_THRESHOLD: f64 = ${rTh.toFixed(4)};`,
    `pub const SURGE_PRED_THRESHOLD: f64 = ${sTh.toFixed(4)};`,
    '',
  ].join('\n');
  fs.writeFileSync(outPath, hdr + emitOne('GBDT', mPrice, -0.05, 0.05, 'predict_gbdt_residual', false) + '\n' + emitOne('RISK', mRisk, 0, 1, 'predict_risk_score', true) + '\n' + emitOne('SURGE', mSurge, 0, 1, 'predict_surge_prob', true));
}

function trainFullSuite(trainData, testData, nF, opts, tailWeight = 1.0) {
  const binEdges = buildBins(trainData, nF, 48);
  const trainQ = quantize(trainData, binEdges, nF);
  const yRes = new Float64Array(trainData.length);
  const wRes = new Float64Array(trainData.length);
  for (let i = 0; i < trainData.length; i++) {
    yRes[i] = trainData[i].yTrain;
    wRes[i] = Math.abs(trainData[i].yRaw) * 100.0 > 2.5 ? tailWeight : 1.0;
  }
  const mPrice = trainGbdt(trainQ, trainData.length, nF, binEdges, yRes, wRes, opts);

  const yRisk = new Float64Array(trainData.length);
  for (let i = 0; i < trainData.length; i++) yRisk[i] = Math.abs(trainData[i].yRaw) * 100.0 > 3.0 ? 1.0 : 0.0;
  const mRisk = trainGbdt(trainQ, trainData.length, nF, binEdges, yRisk, null, { nTrees: 80, maxDepth: 3, lr: 0.07, minLeaf: 120, lambda: 40, loss: 'logloss' });
  const rEval = testData.filter((d) => d.r.rem >= 30 && d.r.rem <= 285).map((d) => ({
    p: predM(mRisk, d.x, 0, 1, true),
    e: Math.abs(clamp(d.r.basePred + predM(mPrice, d.x, -0.05, 0.05, false), 0.015, 0.985) - d.r.amid) * 100.0,
  }));
  const rTh = rEval.map((s) => s.p).sort((a, b) => a - b)[Math.floor(rEval.length * 0.93)];
  const safe = rEval.filter((s) => s.p < rTh);
  const safeMAE = safe.reduce((a, s) => a + s.e, 0) / Math.max(1, safe.length);
  const safeGt3 = safe.filter((s) => s.e > 3).length / Math.max(1, safe.length) * 100;

  const sIdx = []; for (let i = 0; i < trainData.length; i++) if (trainData[i].hasSurge) sIdx.push(i);
  const sQ = new Array(nF); for (let f = 0; f < nF; f++) { const col = new Uint8Array(sIdx.length); for (let k = 0; k < sIdx.length; k++) col[k] = trainQ[f][sIdx[k]]; sQ[f] = col; }
  const yS = new Float64Array(sIdx.length); for (let k = 0; k < sIdx.length; k++) yS[k] = trainData[sIdx[k]].surgeY;
  const mSurge = trainGbdt(sQ, sIdx.length, nF, binEdges, yS, null, { nTrees: 60, maxDepth: 3, lr: 0.08, minLeaf: 120, lambda: 40, loss: 'logloss' });
  const sEval = testData.filter((d) => d.hasSurge && d.r.rem >= 30 && d.r.rem <= 285).map((d) => predM(mSurge, d.x, 0, 1, true)).sort((a, b) => a - b);
  const sTh = sEval[Math.floor(sEval.length * 0.85)] || 0.75;

  return { mPrice, mRisk, rTh, safeMAE, safeGt3, mSurge, sTh };
}


const OUT = '/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/bot/src/trained_gbdt.rs';
const NF = 38;
const rows = loadRows();
const data = buildDataset(rows, true);
const rounds = [...new Set(data.map((d) => d.r.slug))];
const sp = Math.floor(rounds.length * 0.72);
const tSet = new Set(rounds.slice(sp));
const tr = data.filter((d) => !tSet.has(d.r.slug));
const te = data.filter((d) => tSet.has(d.r.slug));
console.log(`rows=${rows.length} rounds=${rounds.length} train=${tr.length} test=${te.length} (spike train=${tr.filter((d) => d.spike).length})`);
const suite = trainFullSuite(tr, te, NF, { nTrees: 80, maxDepth: 4, lr: 0.05, minLeaf: 90, lambda: 50, loss: 'l2' }, 2.2);
// spike specialist
const trS = tr.filter((d) => d.spike);
const be = buildBins(tr, NF, 48);
const qS = quantize(trS, be, NF);
const yS = new Float64Array(trS.length), wS = new Float64Array(trS.length);
for (let i = 0; i < trS.length; i++) { yS[i] = trS[i].yTrain; wS[i] = Math.abs(trS[i].yRaw) * 100 > 2.5 ? 2.2 : 1.0; }
const mSp = trainGbdt(qS, trS.length, NF, be, yS, wS, { nTrees: 80, maxDepth: 4, lr: 0.05, minLeaf: 60, lambda: 50, loss: 'l2' });
const mainP = (d) => predM(suite.mPrice, d.x, -0.05, 0.05, false);
const spP = (d) => predM(mSp, d.x, -0.05, 0.05, false);
const teSp = te.filter((d) => d.spike);
const modes = { main: (d) => mainP(d), spike: (d) => (d.spike ? spP(d) : mainP(d)), blend: (d) => (d.spike ? 0.5 * mainP(d) + 0.5 * spP(d) : mainP(d)) };
console.log('--- ALL (rem 30-285) ---');
evalP('V6 logged', te, (d) => d.r.pm);
const res = {};
for (const k of Object.keys(modes)) res[k] = evalP('V7 ' + k, te, (d) => d.r.basePred + modes[k](d));
console.log('--- SPIKE ONLY ---');
const v6s = evalP('V6 logged', teSp, (d) => d.r.pm);
const rs = {};
for (const k of Object.keys(modes)) rs[k] = evalP('V7 ' + k, teSp, (d) => d.r.basePred + modes[k](d));
const v6all = evalP('V6 all (again)', te, (d) => d.r.pm);
const best = Object.keys(modes).reduce((a, b) => (rs[a].mae <= rs[b].mae ? a : b));
const pass = rs[best].mae < v6s.mae && rs[best].gt3 / rs[best].n < v6s.gt3 / v6s.n && res[best].mae <= v6all.mae + 0.01;
console.log(`BEST=${best} GATE=${pass ? 'PASS' : 'FAIL'} | risk safe MAE=${suite.safeMAE.toFixed(3)} >3c=${suite.safeGt3.toFixed(2)}%`);
if (pass) {
  require('fs').copyFileSync(OUT, OUT.replace('trained_gbdt.rs', 'trained_gbdt_v6.rs.bak'));
  const emitOne = (prefix, g, lo, hi, fn, isProb) => {
    const nodes = [], roots = [];
    for (const t of g.trees) roots.push(flatten(t, nodes));
    return [`pub const ${prefix}_BASE: f64 = ${g.base.toExponential(10)};`, `pub const ${prefix}_LR: f64 = ${g.lr};`,
      `pub const ${prefix}_ROOTS: [usize; ${roots.length}] = [${roots.join(', ')}];`, `pub const ${prefix}_NODES: [GbdtNode; ${nodes.length}] = [`,
      ...nodes.map((n) => `    GbdtNode { feat: ${n.feat}, th: ${n.th.toPrecision(8)}, left: ${n.left}, right: ${n.right}, val: ${n.val.toExponential(8)} },`),
      '];', '', '#[inline]', `pub fn ${fn}(feats: &[f64; ${NF}]) -> f64 {`, `    let mut out = ${prefix}_BASE;`, `    for &root in &${prefix}_ROOTS {`,
      '        let mut idx = root;', '        loop {', `            let n = &${prefix}_NODES[idx];`, `            if n.feat < 0 { out += ${prefix}_LR * n.val; break; }`,
      '            idx = if feats[n.feat as usize] <= n.th { n.left as usize } else { n.right as usize };', '        }', '    }',
      isProb ? `    (1.0 / (1.0 + (-out.clamp(-20.0, 20.0)).exp())).clamp(${lo.toFixed(4)}, ${hi.toFixed(4)})` : `    out.clamp(${lo.toFixed(4)}, ${hi.toFixed(4)})`, '}', ''].join('\n');
  };
  const hdr = ['// V7: 38f, spike specialist (' + best + '), trained on real live V5.1+V6 logs', '#[derive(Clone, Copy)]',
    'pub struct GbdtNode { pub feat: i8, pub th: f64, pub left: u16, pub right: u16, pub val: f64 }', '',
    `pub const RISK_ALARM_THRESHOLD: f64 = ${suite.rTh.toFixed(4)};`, `pub const SURGE_PRED_THRESHOLD: f64 = ${suite.sTh.toFixed(4)};`,
    `pub const SPIKE_MAIN_WEIGHT: f64 = ${best === 'blend' ? 0.5 : 0.0};`, ''].join('\n');
  require('fs').writeFileSync(OUT, hdr + emitOne('GBDT', suite.mPrice, -0.05, 0.05, 'predict_gbdt_residual', false) + '\n' + emitOne('SPK', mSp, -0.05, 0.05, 'predict_spike_residual', false) + '\n' + emitOne('RISK', suite.mRisk, 0, 1, 'predict_risk_score', true) + '\n' + emitOne('SURGE', suite.mSurge, 0, 1, 'predict_surge_prob', true));
  console.log('WROTE trained_gbdt.rs (V7)');
}
