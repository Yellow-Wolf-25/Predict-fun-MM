const fs = require('fs');

const CSV_PATH = '/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/data/surge_v8.csv';
const OUT_RS = '/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/bot/src/trained_gbdt.rs';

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
    rows.push({
      ts: num(c, 'ts_ms', 0),
      slug: c[ix.round_slug],
      rem: num(c, 'rem_sec', 0),
      spot,
      perp: num(c, 'btc_perp', spot) || spot,
      strike,
      iv: clamp(num(c, 'sigma_iv', 0.5), 0.2, 2.0),
      ab, aa, amid, pm, basePred, baseErrC,
      shield: parseBool(c[ix.shield_paused]),
      riskFlag: parseBool(c[ix.risk_flag]),
      bn_spot_obi5: clamp(num(c, 'bn_spot_obi5', 0), -1, 1),
      bn_perp_obi5: clamp(num(c, 'bn_perp_obi5', 0), -1, 1),
      bn_spot_cvd_1s: clamp(num(c, 'bn_spot_cvd_1s', 0) / 100000.0, -20, 20),
      bn_perp_cvd_1s: clamp(num(c, 'bn_perp_cvd_1s', 0) / 100000.0, -20, 20),
      bn_perp_vol_1s: clamp(num(c, 'bn_perp_vol_1s', 0) / 100000.0, 0, 50),
      d_perp_500_bp: clamp(num(c, 'd_perp_500_bp', 0), -15, 15),
      d_spot_500_bp: clamp(num(c, 'd_spot_500_bp', 0), -15, 15),
      bybit_d500_bp: clamp(num(c, 'bybit_d500_bp', 0), -15, 15),
      okx_d500_bp: clamp(num(c, 'okx_d500_bp', 0), -15, 15),
      xvenue_lead_bp: clamp(num(c, 'xvenue_lead_bp', 0), -15, 15),
      venue_agree: clamp(num(c, 'venue_agree', 0), 0, 3),
      modelVer: c[ix.model_ver] || '',
    });
  }
  return rows;
}

function buildDataset(rows, use42 = false) {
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

    const f38 = [
      r.basePred - 0.5, gamma, r.iv, invSqrtRem, distBp, basisUsd,
      dSpot1s, dPerp1s, dPerp1s - dSpot1s, dPerp3s, lastErrC, prevSpreadC,
      predDeltaC, r.shield ? 1.0 : 0.0,
      Math.abs(dSpot1s), Math.abs(dPerp1s), Math.abs(dPerp3s), Math.abs(lastErrC),
      Math.abs(predDeltaC), Math.abs(distBp), perpRange5sBp, dPerp5s,
      dPerp1s - dPerp3s / 3.0, Math.abs(dPerp1s - dSpot1s), prevErrC, emaAbsErr,
      bsSens, prevMidDeltaC,
      r.bn_spot_obi5, r.bn_perp_obi5, r.bn_spot_cvd_1s, r.bn_perp_cvd_1s, r.bn_perp_vol_1s,
      r.d_perp_500_bp, r.d_spot_500_bp,
      Math.abs(r.bn_perp_cvd_1s) / Math.max(r.bn_perp_vol_1s, 1e-6),
      r.d_perp_500_bp * (distBp >= 0 ? 1 : -1),
      emaAbsErr * perpRange5sBp,
    ];
    const x = new Float64Array(
      use42 ? [...f38, r.bybit_d500_bp, r.okx_d500_bp, r.xvenue_lead_bp, r.venue_agree] : f38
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
    const spike = Math.abs(r.d_perp_500_bp) >= 0.65 || Math.abs(predDeltaC) >= 2.0 || r.riskFlag;
    data.push({ spike, x, yRaw, yTrain: clamp(yRaw, -0.08, 0.08), r, hasSurge, surgeY });

    prevErrC = lastErrC;
    lastErrC = clamp(r.baseErrC, -8.0, 8.0);
    emaAbsErr = 0.75 * emaAbsErr + 0.25 * Math.min(Math.abs(r.baseErrC), 8.0);
  }
  return data;
}

function buildBins(trainData, nF, nBins = 48) {
  const n = trainData.length, binEdges = new Array(nF), step = Math.max(1, Math.floor(n / 25000));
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
  const { nTrees, lr, maxDepth, minLeaf, lambda, loss, huberDelta = 0.015 } = opts;
  const isLogLoss = loss === 'logloss';
  const isHuber = loss === 'huber';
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
      for (let i = 0; i < nRows; i++) {
        const wi = w ? w[i] : 1.0; const p = sigmoid(pred[i]);
        g[i] = wi * (p - y[i]); h[i] = wi * Math.max(p * (1 - p), 1e-4);
      }
    } else if (isHuber) {
      for (let i = 0; i < nRows; i++) {
        const wi = w ? w[i] : 1.0;
        const diff = pred[i] - y[i];
        const ad = Math.abs(diff);
        if (ad <= huberDelta) {
          g[i] = wi * diff;
          h[i] = wi;
        } else {
          g[i] = wi * huberDelta * (diff > 0 ? 1.0 : -1.0);
          h[i] = wi * 0.25;
        }
      }
    } else {
      for (let i = 0; i < nRows; i++) {
        const wi = w ? w[i] : 1.0;
        g[i] = wi * (pred[i] - y[i]); h[i] = wi;
      }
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
  console.log(`${label.padEnd(36)} | n=${String(n).padStart(5)} | MAE=${(mae / n).toFixed(3)}c | <=1c=${((w1 / n) * 100).toFixed(1)}% | exactBA=${((ex / n) * 100).toFixed(1)}% | >3c=${((gt3 / n) * 100).toFixed(2)}% (${gt3}) | >5c=${gt5}`);
  return { n, mae: mae / n, w1: w1 / n, ex: ex / n, gt3Pct: (gt3 / n) * 100, gt3, gt5 };
}

function flatten(node, out) {
  const idx = out.length;
  if (node.leaf) { out.push({ feat: -1, th: 0, left: 0, right: 0, val: node.val }); return idx; }
  out.push({ feat: node.f, th: node.th, left: 0, right: 0, val: 0 });
  const l = flatten(node.left, out), r = flatten(node.right, out);
  out[idx].left = l; out[idx].right = r;
  return idx;
}

function runExperiment(rows, use42) {
  const nF = use42 ? 42 : 38;
  const data = buildDataset(rows, use42);
  const rounds = [...new Set(data.map((d) => d.r.slug))];
  const sp = Math.floor(rounds.length * 0.78);
  const tSet = new Set(rounds.slice(sp));
  const tr = data.filter((d) => !tSet.has(d.r.slug));
  const te = data.filter((d) => tSet.has(d.r.slug));
  const teSp = te.filter((d) => d.spike);
  console.log(`\n================ ${nF}F EXPERIMENT (train=${tr.length}, test=${te.length}, test_rounds=${rounds.length - sp}, test_spikes=${teSp.length}) ================`);

  const binEdges = buildBins(tr, nF, 48);
  const trainQ = quantize(tr, binEdges, nF);
  const yRes = new Float64Array(tr.length);
  for (let i = 0; i < tr.length; i++) yRes[i] = tr[i].yTrain;

  const mL2 = trainGbdt(trainQ, tr.length, nF, binEdges, yRes, null, { nTrees: 110, maxDepth: 4, lr: 0.05, minLeaf: 100, lambda: 50, loss: 'l2' });
  const mHub15 = trainGbdt(trainQ, tr.length, nF, binEdges, yRes, null, { nTrees: 110, maxDepth: 4, lr: 0.05, minLeaf: 100, lambda: 50, loss: 'huber', huberDelta: 0.015 });
  const mHub20 = trainGbdt(trainQ, tr.length, nF, binEdges, yRes, null, { nTrees: 110, maxDepth: 4, lr: 0.05, minLeaf: 100, lambda: 50, loss: 'huber', huberDelta: 0.020 });

  // Train Risk & Surge classifiers
  const yRisk = new Float64Array(tr.length);
  for (let i = 0; i < tr.length; i++) yRisk[i] = Math.abs(tr[i].yRaw) * 100.0 > 3.0 ? 1.0 : 0.0;
  const mRisk = trainGbdt(trainQ, tr.length, nF, binEdges, yRisk, null, { nTrees: 80, maxDepth: 3, lr: 0.07, minLeaf: 120, lambda: 40, loss: 'logloss' });

  const sIdx = []; for (let i = 0; i < tr.length; i++) if (tr[i].hasSurge) sIdx.push(i);
  const sQ = new Array(nF); for (let f = 0; f < nF; f++) { const col = new Uint8Array(sIdx.length); for (let k = 0; k < sIdx.length; k++) col[k] = trainQ[f][sIdx[k]]; sQ[f] = col; }
  const yS = new Float64Array(sIdx.length); for (let k = 0; k < sIdx.length; k++) yS[k] = tr[sIdx[k]].surgeY;
  const mSurge = trainGbdt(sQ, sIdx.length, nF, binEdges, yS, null, { nTrees: 60, maxDepth: 3, lr: 0.08, minLeaf: 120, lambda: 40, loss: 'logloss' });

  console.log('--- ALL UNSEEN (rem 30-285) ---');
  const bBase = evalP('Base Formula', te, (d) => d.r.basePred);
  const bV7 = evalP('Logged V7 (live)', te, (d) => d.r.pm);
  const rL2 = evalP(`V8_${nF}f_L2_unweighted`, te, (d) => d.r.basePred + predM(mL2, d.x, -0.05, 0.05));
  const rH15 = evalP(`V8_${nF}f_Huber_1.5c`, te, (d) => d.r.basePred + predM(mHub15, d.x, -0.05, 0.05));
  const rH20 = evalP(`V8_${nF}f_Huber_2.0c`, te, (d) => d.r.basePred + predM(mHub20, d.x, -0.05, 0.05));

  // Blend Huber 1.5c (calm precision) + L2 (tail pull on spikes)
  const rBlend = evalP(`V8_${nF}f_Blend(0.6*H15+0.4*L2)`, te, (d) =>
    d.r.basePred + 0.6 * predM(mHub15, d.x, -0.05, 0.05) + 0.4 * predM(mL2, d.x, -0.05, 0.05)
  );

  console.log('--- SPIKES ONLY (rem 30-285) ---');
  evalP('Logged V7 (spikes)', teSp, (d) => d.r.pm);
  evalP(`V8_${nF}f_L2 (spikes)`, teSp, (d) => d.r.basePred + predM(mL2, d.x, -0.05, 0.05));
  evalP(`V8_${nF}f_Huber15 (spikes)`, teSp, (d) => d.r.basePred + predM(mHub15, d.x, -0.05, 0.05));
  evalP(`V8_${nF}f_Huber20 (spikes)`, teSp, (d) => d.r.basePred + predM(mHub20, d.x, -0.05, 0.05));
  evalP(`V8_${nF}f_Blend (spikes)`, teSp, (d) =>
    d.r.basePred + 0.6 * predM(mHub15, d.x, -0.05, 0.05) + 0.4 * predM(mL2, d.x, -0.05, 0.05)
  );

  const candidates = [
    { name: `L2_${nF}f`, m: mL2, spk: null, wSpk: 0.0, res: rL2 },
    { name: `Huber15_${nF}f`, m: mHub15, spk: null, wSpk: 0.0, res: rH15 },
    { name: `Huber20_${nF}f`, m: mHub20, spk: null, wSpk: 0.0, res: rH20 },
    { name: `Blend_${nF}f`, m: mHub15, spk: mL2, wSpk: 0.4, res: rBlend },
  ];
  // Score: minimize MAE + 0.04 * gt3Pct - 0.5 * ex (rewards MAE, <=1c, exactBA, and low >3c together!)
  candidates.sort((a, b) =>
    (a.res.mae + 0.03 * a.res.gt3Pct - 0.35 * a.res.ex - 0.25 * a.res.w1) -
    (b.res.mae + 0.03 * b.res.gt3Pct - 0.35 * b.res.ex - 0.25 * b.res.w1)
  );
  const best = candidates[0];

  const rEval = te.filter((d) => d.r.rem >= 30 && d.r.rem <= 285).map((d) => ({
    p: predM(mRisk, d.x, 0, 1, true),
    e: Math.abs(clamp(d.r.basePred + predM(best.m, d.x, -0.05, 0.05), 0.015, 0.985) - d.r.amid) * 100.0,
  }));
  const rTh = rEval.map((s) => s.p).sort((a, b) => a - b)[Math.floor(rEval.length * 0.93)] || 0.25;
  const sEval = te.filter((d) => d.hasSurge && d.r.rem >= 30 && d.r.rem <= 285).map((d) => predM(mSurge, d.x, 0, 1, true)).sort((a, b) => a - b);
  const sTh = sEval[Math.floor(sEval.length * 0.85)] || 0.65;

  return { nF, best, bV7, bBase, mRisk, rTh, mSurge, sTh };
}

const rows = loadRows();
console.log(`Loaded ${rows.length} live rows from surge_v8.csv`);
const exp38 = runExperiment(rows, false);
const exp42 = runExperiment(rows, true);

// Pick overall winner between 38f and 42f (only prefer 42f if it clearly beats 38f on MAE or >3c)
const win = (exp42.best.res.mae < exp38.best.res.mae - 0.002 && exp42.best.res.gt3Pct <= exp38.best.res.gt3Pct + 0.05) ? exp42 : exp38;
const r = win.best.res, v7 = win.bV7;
const pass = r.mae < v7.mae && r.w1 > v7.w1 && r.ex > v7.ex && r.gt3Pct <= v7.gt3Pct;
console.log(`\nWINNER: ${win.best.name} (${win.nF}f) | MAE ${v7.mae.toFixed(3)} -> ${r.mae.toFixed(3)} | <=1c ${(v7.w1*100).toFixed(1)}% -> ${(r.w1*100).toFixed(1)}% | exactBA ${(v7.ex*100).toFixed(1)}% -> ${(r.ex*100).toFixed(1)}% | >3c ${v7.gt3Pct.toFixed(2)}% -> ${r.gt3Pct.toFixed(2)}% | GATE=${pass ? 'PASS' : 'FAIL'}`);

if (pass && process.argv.includes('--emit')) {
  fs.copyFileSync(OUT_RS, OUT_RS.replace('trained_gbdt.rs', 'trained_gbdt_v7.rs.bak'));
  const emitOne = (prefix, g, lo, hi, fn, isProb, nF) => {
    const nodes = [], roots = [];
    for (const t of g.trees) roots.push(flatten(t, nodes));
    return [
      `pub const ${prefix}_BASE: f64 = ${g.base.toExponential(10)};`,
      `pub const ${prefix}_LR: f64 = ${g.lr};`,
      `pub const ${prefix}_ROOTS: [usize; ${roots.length}] = [${roots.join(', ')}];`,
      `pub const ${prefix}_NODES: [GbdtNode; ${nodes.length}] = [`,
      ...nodes.map((n) => `    GbdtNode { feat: ${n.feat}, th: ${n.th.toPrecision(8)}, left: ${n.left}, right: ${n.right}, val: ${n.val.toExponential(8)} },`),
      '];', '', '#[inline]', `pub fn ${fn}(feats: &[f64; ${nF}]) -> f64 {`,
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
  const nF = win.nF;
  const hdr = [
    `// V8: ${win.best.name} (${nF}f), trained on ${rows.length} real live V5.1+V6+V7 rows`,
    '#[derive(Clone, Copy)]',
    'pub struct GbdtNode { pub feat: i8, pub th: f64, pub left: u16, pub right: u16, pub val: f64 }',
    '',
    `pub const RISK_ALARM_THRESHOLD: f64 = ${win.rTh.toFixed(4)};`,
    `pub const SURGE_PRED_THRESHOLD: f64 = ${win.sTh.toFixed(4)};`,
    `pub const SPIKE_MAIN_WEIGHT: f64 = ${win.best.wSpk.toFixed(1)};`,
    '',
  ].join('\n');

  let body = hdr + emitOne('GBDT', win.best.m, -0.05, 0.05, 'predict_gbdt_residual_main', false, nF);
  if (win.best.spk) {
    body += '\n' + emitOne('SPK', win.best.spk, -0.05, 0.05, 'predict_spike_residual', false, nF);
    body += `#[inline]\npub fn predict_gbdt_residual(feats: &[f64; ${nF}]) -> f64 {\n    ((1.0 - SPIKE_MAIN_WEIGHT) * predict_gbdt_residual_main(feats) + SPIKE_MAIN_WEIGHT * predict_spike_residual(feats)).clamp(-0.05, 0.05)\n}\n\n`;
  } else {
    body += `#[inline]\npub fn predict_gbdt_residual(feats: &[f64; ${nF}]) -> f64 {\n    predict_gbdt_residual_main(feats)\n}\n\n`;
  }
  body += emitOne('RISK', win.mRisk, 0, 1, 'predict_risk_score', true, nF) + '\n' + emitOne('SURGE', win.mSurge, 0, 1, 'predict_surge_prob', true, nF);
  fs.writeFileSync(OUT_RS, body);
  console.log(`WROTE ${OUT_RS} (V8 ${win.best.name})`);
}
