import os, sys, json, urllib.request

url = os.environ.get("DATABASE_URL") or os.environ.get("NEON_DATABASE_URL") or os.environ.get("NEON_URL")
if not url:
    # fallback: read from live_bot/src/secrets.rs without printing it
    import re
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
    return json.loads(urllib.request.urlopen(req, timeout=15).read()).get("rows", [])

if "--truncate" in sys.argv:
    q("TRUNCATE TABLE surge_continuous_ticks RESTART IDENTITY;")
    print("TRUNCATED_OK")
    sys.exit(0)

if "--zoom" in sys.argv:
    for r in q("SELECT id, ts_ms, rem_sec, btc_spot, btc_perp, strike_price, pred_up_bid, actual_up_bid, err_mid_c FROM surge_continuous_ticks WHERE id BETWEEN 85 AND 92 OR id BETWEEN 177 AND 184 OR id BETWEEN 485 AND 492 ORDER BY id"):
        print(r)
    sys.exit(0)

print("=== OVERALL SUMMARY ===")
for r in q("""
SELECT COUNT(*) as n,
       ROUND(AVG(ABS(err_mid_c))::numeric, 2) as mae,
       SUM(CASE WHEN ABS(err_mid_c) > 2 THEN 1 ELSE 0 END) as gt2,
       SUM(CASE WHEN ABS(err_mid_c) > 5 THEN 1 ELSE 0 END) as gt5,
       ROUND(MAX(ABS(err_mid_c))::numeric, 2) as max_err
FROM surge_continuous_ticks
"""):
    print(r)

print("\n=== >2c ERRORS BY TIME LEFT (rem_sec) ===")
for r in q("""
SELECT CASE
         WHEN rem_sec < 20 THEN '0-20s'
         WHEN rem_sec < 60 THEN '20-60s'
         WHEN rem_sec < 120 THEN '60-120s'
         WHEN rem_sec < 240 THEN '120-240s'
         ELSE '240-300s'
       END as bucket,
       COUNT(*) as n,
       SUM(CASE WHEN ABS(err_mid_c) > 2 THEN 1 ELSE 0 END) as gt2,
       ROUND((100.0 * SUM(CASE WHEN ABS(err_mid_c) > 2 THEN 1 ELSE 0 END) / COUNT(*))::numeric, 1) as gt2_pct,
       ROUND(AVG(ABS(err_mid_c))::numeric, 2) as mae
FROM surge_continuous_ticks
GROUP BY 1 ORDER BY 1
"""):
    print(r)

print("\n=== >2c ERRORS BY SPREAD & PRICE_CHANGED & SHIELD ===")
for r in q("""
SELECT price_changed, shield_paused,
       COUNT(*) as n,
       SUM(CASE WHEN ABS(err_mid_c) > 2 THEN 1 ELSE 0 END) as gt2,
       ROUND(AVG(ABS(err_mid_c))::numeric, 2) as mae,
       ROUND(AVG((actual_up_ask - actual_up_bid)*100)::numeric, 2) as avg_sprd_c
FROM surge_continuous_ticks
GROUP BY 1, 2 ORDER BY 1, 2
"""):
    print(r)

print("\n=== TOP 15 BIGGEST ERRORS ===")
for r in q("""
SELECT id, rem_sec, round_slug, btc_spot, strike_price, sigma_iv,
       pred_up_bid, pred_up_ask, actual_up_bid, actual_up_ask,
       err_mid_c, price_changed, shield_paused, ai_nudge_c
FROM surge_continuous_ticks
ORDER BY ABS(err_mid_c) DESC LIMIT 15
"""):
    print(r)
