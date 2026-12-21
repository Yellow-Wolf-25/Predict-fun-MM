const fs = require('fs');

const MODEL_JSON = 'C:/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/ai/trained_surge_ai.json';
const OUT_RS = 'C:/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/bot/src/trained_gbdt.rs';

const model = JSON.parse(fs.readFileSync(MODEL_JSON, 'utf8'));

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

function emitModel(prefix, g, clampLo, clampHi, fnName) {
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
  out.push(`pub fn ${fnName}(feats: &[f64; 14]) -> f64 {`);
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
  out.push(`    out.clamp(${Number(clampLo).toFixed(2)}, ${Number(clampHi).toFixed(2)})`);
  out.push('}');
  out.push('');
  return { text: out.join('\n'), trees: roots.length, nodes: nodes.length };
}

const header = [
  '// Auto-generated from trained_surge_ai.json (65,806 live scans, 187 train / 63 unseen test rounds)',
  '// Price Residual GBDT: rem_sec >= 30s MAE 0.861c -> 0.774c | <=1c 70.0% -> 73.0% | Exact 45.4% -> 49.5%',
  '// Risk Alarm GBDT (th=1.54, top ~10% riskiest): catches 53.4% of >3c errors while keeping ~90% of scans',
  '#[derive(Clone, Copy)]',
  'pub struct GbdtNode {',
  '    pub feat: i8,',
  '    pub th: f64,',
  '    pub left: u16,',
  '    pub right: u16,',
  '    pub val: f64,',
  '}',
  '',
  'pub const RISK_ALARM_THRESHOLD: f64 = 1.54;',
  '',
].join('\n');

const m1 = emitModel('GBDT', model.gbdt, -0.04, 0.04, 'predict_gbdt_residual');
const m2 = emitModel('RISK', model.riskGbdt, 0.0, 10.0, 'predict_risk_score');

fs.writeFileSync(OUT_RS, header + m1.text + '\n' + m2.text);
console.log(`Generated ${OUT_RS}: price=(${m1.trees} trees, ${m1.nodes} nodes), risk=(${m2.trees} trees, ${m2.nodes} nodes)`);
