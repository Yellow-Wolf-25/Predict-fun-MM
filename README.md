# MM Bot Predict — formula, AI, data & live bot (Predict.fun 5m BTC best bid/ask predictor)

Everything built for the "predict the best bid/ask" project lives here.

## Folder map

| Folder | What is inside |
|---|---|
| `formula/` | `test_formula.js` (first Black-Scholes backtest), `test_v2_all4.js` (the 4-fix formula backtest) |
| `ai/` | `train_surge_ai.js` (trains Ridge + 50-tree GBDT + Risk Alarm), `gen_rust_gbdt.js` (turns the trained model into Rust), `trained_surge_ai.json` (the trained models) |
| `data/` | `surge_20h.csv` (65,806 live scans exported from Neon, git-ignored) |
| `scripts/` | `export_neon_20h.py` (pull data from Neon), `inspect_errors.py` (error breakdown), `check_new_cols.py` (check new columns fill), `test_fix_gt3.py` (offline experiment), `deploy_vercel.sh` (push dashboard files to GitHub/Vercel) |
| `bot/` | The live Rust bot: `src/main.rs` (formula + scanning + Neon logging), `src/trained_gbdt.rs` (generated AI + Risk Alarm), `Cargo.toml` |

## Common commands

- Retrain AI: `node ai/train_surge_ai.js` (reads `data/surge_20h.csv`, writes `ai/trained_surge_ai.json`)
- Regenerate Rust model: `node ai/gen_rust_gbdt.js` (writes `bot/src/trained_gbdt.rs`)
- Refresh data: `python3 scripts/export_neon_20h.py` (run in WSL)
- Build the bot (WSL): `cd bot && cargo build --release --target x86_64-unknown-linux-musl`
- Deploy: upload `bot/target/x86_64-unknown-linux-musl/release/surge_continuous_bot` to `/opt/live_bot/` on the Tokyo VPS (`surge_continuous_bot.service`)

## What intentionally stays elsewhere (and why)

- **`Predict_Latency_Arb/live_bot/` (shared library)**: `bot/Cargo.toml` points to it with a path dependency (`feeds`, `types`, `secrets`, Binance/Predict WebSockets). It is used by the other bots too, so it was not copied or moved.
- **Dashboard files** stay in `Predict_Latency_Arb/vercel_dashboard/app/`: `components/PredictSurgeAiTab.tsx`, `api/cross-scanner/route.ts`, `api/admin/surge-reset/route.ts`. They are part of the shared Next.js app (other tabs import them), so removing them would break the website build. `scripts/deploy_vercel.sh` copies them from there to GitHub.
- **Older research** in `Trained__Ai/` and `Predict_Latency_Arb/ml_models/` (crossing models, old surge formula) is untouched.
- **Live server**: the running binary at `/opt/live_bot/surge_continuous_bot` on the VPS is unchanged by this move.

## Unfinished at the time of the move

- Surge AI tab "reset view" (hide old scans, keep data): API side written (`surge-reset` route, `viewSinceMs` filter in `cross-scanner/route.ts`); the reset button in the tab and a deploy are still to do.
- "5¢ errors detected vs false alarms" numbers: added to the API query (`big5_*`, `false_alarm_n`), not yet shown in the tab.
- Stop-loss / loss simulation for 3¢ maker quotes: not started.
