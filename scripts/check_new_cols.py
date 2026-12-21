import re, json, urllib.request

import os
url = os.environ["DATABASE_URL"]
host = url.split("@")[1].split("/")[0]

def q(sql):
    req = urllib.request.Request(
        f"https://{host}/sql",
        data=json.dumps({"query": sql}).encode(),
        headers={"Neon-Connection-String": url, "Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=30).read()).get("rows", [])

print("NEW-COLUMN ROWS:")
for r in q("""
SELECT COUNT(*) AS n,
       ROUND(AVG(ABS(base_err_mid_c))::numeric,3) AS formula_mae,
       ROUND(AVG(ABS(err_mid_c))::numeric,3) AS ai_mae,
       COUNT(*) FILTER (WHERE risk_flag) AS flagged,
       ROUND(AVG(risk_score)::numeric,2) AS avg_risk,
       ROUND(AVG(up_bid_usd + up_ask_usd)::numeric,0) AS depth_usd
FROM surge_continuous_ticks WHERE base_err_mid_c IS NOT NULL
"""):
    print(r)
print("LATEST 3 ROWS:")
for r in q("SELECT id, rem_sec, pred_mid, base_pred_mid, err_mid_c, base_err_mid_c, risk_score, risk_flag, book_imbalance FROM surge_continuous_ticks ORDER BY id DESC LIMIT 3"):
    print(r)
