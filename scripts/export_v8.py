import re, json, csv, urllib.request
import os
url = os.environ["DATABASE_URL"]
host = url.split("@")[1].split("/")[0]
def q(s):
    r = urllib.request.Request(f"https://{host}/sql", data=json.dumps({"query": s}).encode(), headers={"Neon-Connection-String": url, "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=120).read()).get("rows", [])
cols = "id,ts_ms,round_slug,rem_sec,btc_spot,btc_perp,strike_price,sigma_iv,pred_mid,actual_up_bid,actual_up_ask,err_mid_c,shield_paused,ai_nudge_c,base_pred_mid,base_err_mid_c,risk_flag,bn_spot_obi5,bn_perp_obi5,bn_spot_cvd_1s,bn_perp_cvd_1s,bn_perp_vol_1s,d_perp_500_bp,d_spot_500_bp,bybit_d500_bp,okx_d500_bp,xvenue_lead_bp,venue_agree,model_ver".split(",")
last, tot = 0, 0
with open("/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/data/surge_v8.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(cols)
    while True:
        rows = q(f"SELECT {','.join(cols)} FROM surge_continuous_ticks WHERE id>{last} AND ts_ms>=1797724230000 AND bn_perp_obi5 IS NOT NULL ORDER BY id LIMIT 10000")
        if not rows: break
        for r in rows: w.writerow([r.get(c) for c in cols])
        last = int(rows[-1]["id"]); tot += len(rows)
print("exported rows:", tot)
