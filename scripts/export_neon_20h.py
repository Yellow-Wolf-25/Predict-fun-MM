import re, json, csv, urllib.request

import os
url = os.environ["DATABASE_URL"]
url = m.group(1)
host = url.split("@")[1].split("/")[0]

def q(sql):
    req = urllib.request.Request(
        f"https://{host}/sql",
        data=json.dumps({"query": sql}).encode(),
        headers={"Neon-Connection-String": url, "Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=60).read()).get("rows", [])

cnt = q("SELECT COUNT(*) as n, MIN(id) as min_id, MAX(id) as max_id, MIN(ts_ms) as min_ts, MAX(ts_ms) as max_ts FROM surge_continuous_ticks")[0]
print("DB SUMMARY:", cnt)

out_path = "/mnt/c/Users/Administrator/Desktop/Dev/Flash Bots/Prediction Markets/MM Bot Predict/data/surge_20h.csv"
cols = [
    "id","ts_ms","round_slug","rem_sec","btc_spot","btc_perp","strike_price","sigma_iv",
    "pred_mid","pred_up_bid","pred_up_ask","actual_up_bid","actual_up_ask",
    "err_mid_c","within_1c","within_2c","exact_hit","price_changed","shield_paused","ai_nudge_c"
]
col_sql = ", ".join(cols)
last_id = 0
total = 0
with open(out_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(cols)
    while True:
        rows = q(f"SELECT {col_sql} FROM surge_continuous_ticks WHERE id > {last_id} ORDER BY id ASC LIMIT 10000")
        if not rows:
            break
        for r in rows:
            w.writerow([r[c] for c in cols])
        last_id = int(rows[-1]["id"])
        total += len(rows)
        print(f"  fetched {total} rows (last_id={last_id})")

print(f"DONE: saved {total} rows to {out_path}")
