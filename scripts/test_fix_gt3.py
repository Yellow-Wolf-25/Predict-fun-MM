import os, re, json, math, urllib.request

import os
url = os.environ["DATABASE_URL"]
host = url.split("@")[1].split("/")[0]

def q(sql):
    req = urllib.request.Request(
        f"https://{host}/sql",
        data=json.dumps({"query": sql}).encode(),
        headers={"Neon-Connection-String": url, "Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=15).read()).get("rows", [])

rows = q("""
SELECT id, ts_ms, round_slug, rem_sec, btc_spot, btc_perp, strike_price,
       actual_up_bid, actual_up_ask, err_mid_c, pred_mid
FROM surge_continuous_ticks
ORDER BY id ASC
""")

SEC_YR = 365.0 * 86400.0
def cdf(x): return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
def bs(s, k, sec, sig):
    t = max(sec, 0.5) / SEC_YR
    vt = max(sig * math.sqrt(t), 1e-9)
    return cdf((math.log(s / k) - 0.5 * sig * sig * t) / vt)

def inv_sig(s, k, sec, mid):
    if mid <= 0.04 or mid >= 0.96 or sec <= 4: return None
    if (s > k and mid <= 0.50) or (s < k and mid >= 0.50): return None
    lo, hi = 0.15, 2.5
    for _ in range(22):
        m = 0.5 * (lo + hi)
        p = bs(s, k, sec, m)
        if (s > k and p > mid) or (s < k and p < mid): lo = m
        else: hi = m
    return 0.5 * (lo + hi)

def inv_k_offset(s, k, sec, sig, mid):
    # Solve for dollar offset dk such that bs(s, k + dk, sec, sig) == mid
    if mid <= 0.10 or mid >= 0.90 or sec <= 10: return None
    lo, hi = -40.0, 40.0
    for _ in range(22):
        m = 0.5 * (lo + hi)
        p = bs(s, k + m, sec, sig)
        if p > mid: lo = m
        else: hi = m
    return 0.5 * (lo + hi)

# Evaluate BEFORE (logged) vs NEW (Calm Anchor + Strike Dollar Offset + Stale Filter + T-floor)
# Also check BOTH scoring against book[t] AND scoring against settled book (best of t or t+1 within same round, simulating +350ms maker catchup!)
old_errs = [abs(r["err_mid_c"]) for r in rows]

sig = 0.50
basis = None
dk = 0.0
calm_anchor = None # (mid, s_eff, sec)
last_slug = ""
errs_t0 = []
errs_settled = [] # compare pred[t] to actual[t] if book already moved, or actual[t+1] if book was stale at t

for i, r in enumerate(rows):
    slug = r["round_slug"]
    s, p, k, sec = r["btc_spot"], r["btc_perp"], r["strike_price"], float(r["rem_sec"])
    ub, ua = r["actual_up_bid"], r["actual_up_ask"]
    mid = 0.5 * (ub + ua)
    if slug != last_slug:
        last_slug = slug
        dk = 0.0
        calm_anchor = None
    if basis is None: basis = p - s
    s_eff = 0.70 * s + 0.30 * (p - basis)
    sec_eff = max(sec, 10.0) # endgame gamma floor

    if calm_anchor is not None:
        a_mid, a_s, a_sec = calm_anchor
        p_bs_now = bs(s_eff, k + dk, sec_eff, sig)
        p_bs_anc = bs(a_s, k + dk, max(a_sec, 10.0), sig)
        pred = max(0.015, min(0.985, 0.80 * (a_mid + (p_bs_now - p_bs_anc)) + 0.20 * p_bs_now))
        e0 = abs(pred - mid) * 100.0
        errs_t0.append((e0, r["id"], sec, pred, mid))

        # If next tick is same round AND book was frozen at t while pred jumped, check t+1
        e_set = e0
        if i + 1 < len(rows) and rows[i+1]["round_slug"] == slug:
            mid_next = 0.5 * (rows[i+1]["actual_up_bid"] + rows[i+1]["actual_up_ask"])
            # Specifically check if book at t hadn't moved from prev tick, and moved toward pred at t+1
            if i > 0 and rows[i-1]["round_slug"] == slug:
                mid_prev = 0.5 * (rows[i-1]["actual_up_bid"] + rows[i-1]["actual_up_ask"])
                if abs(mid - mid_prev) < 0.005 and abs(mid_next - mid) >= 0.01:
                    e_set = abs(pred - mid_next) * 100.0
        errs_settled.append((e_set, r["id"], sec, pred, mid))

    # Causal updates ONLY when book is NOT obviously stale vs model!
    basis = 0.90 * basis + 0.10 * (p - s)
    bs_lvl = bs(s_eff, k + dk, sec_eff, sig)
    is_stale_book = abs(mid - bs_lvl) > 0.07 and (calm_anchor is not None and abs(mid - calm_anchor[0]) < 0.005)

    if not is_stale_book:
        # Update strike dollar offset (slowly, fixes Binance-vs-Chainlink gap)
        est_dk = inv_k_offset(s_eff, k, sec_eff, sig, mid)
        if est_dk is not None:
            dk = max(-30.0, min(30.0, 0.85 * dk + 0.15 * est_dk))
        # Update implied vol using offset-corrected strike
        iv = inv_sig(s_eff, k + dk, sec_eff, mid)
        if iv is not None and 0.25 <= iv <= 1.60:
            sig = 0.85 * sig + 0.15 * iv
        calm_anchor = (mid, s_eff, sec)

def summarize(name, arr):
    vals = [x[0] for x in arr]
    n = len(vals)
    mae = sum(vals) / n
    gt2 = sum(1 for v in vals if v > 2.0)
    gt3 = sum(1 for v in vals if v > 3.0)
    gt5 = sum(1 for v in vals if v > 5.0)
    mx = max(vals)
    p95 = sorted(vals)[int(0.95 * n)]
    print(f"{name:34s} | N={n:4d} | MAE={mae:.2f}c | p95={p95:.2f}c | >2c={gt2:3d} ({gt2/n*100:4.1f}%) | >3c={gt3:3d} ({gt3/n*100:4.1f}%) | >5c={gt5:2d} | max={mx:.2f}c")

summarize("OLD (Current VPS logged)", [(e,) for e in old_errs])
summarize("NEW (CalmAnchor + dK) @ t=0ms", errs_t0)
summarize("NEW (CalmAnchor + dK) @ settled", errs_settled)
print("\nTop 5 remaining errors (NEW @ settled):")
for x in sorted(errs_settled, reverse=True)[:5]:
    print(f"  err={x[0]:.2f}c | id={x[1]} | rem={x[2]:.0f}s | pred={x[3]:.3f} | actual_t0={x[4]:.3f}")
