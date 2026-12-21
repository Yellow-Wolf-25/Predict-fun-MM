# MM Bot Plan — Complete A to Z Guide (Simple & Detailed)

This is the full blueprint for our **Predict.fun 5-Minute BTC Market Making (MM) Bot**. Everything here is based on our **real live tests** on the Tokyo VPS and our **V5 AI model**.

---

## 1. The Core Idea (In One Sentence)

At the start of each 5-minute BTC round, we **split `$6` into `6 UP + 6 DOWN` shares**, place **3 `SELL` levels on both sides**, and at the same time use **`~$3.15` per side** to place **3 `BUY` levels on both sides** — earning the spread over and over while **cancelling fast** whenever BTC is about to jump.

### Important Size Rule (`$1.00` Minimum Order)
Predict.fun requires every order to be at least **`$1.00`–`$1.05` total value** (`price × shares`):
- **BUY side:** `$3.00 ÷ 3 levels = $1.00` is right on the limit, so we use **`$3.15` per side (`$1.05` per level)** (or 2 levels of `$1.50` if low on balance).
- **SELL side:** `6` shares split into 3 levels = `2` shares each. If a share is cheap (say `25¢`), `2 × $0.25 = $0.50` is **too small** and gets rejected. So the bot **automatically merges levels** (e.g., 2 levels of `3` shares or 1 level of `6` shares) whenever a level would be under `$1.05`.

---

## 2. How Fast We Are (Tested Live, 0 Fills)

Predict.fun has a **`150 ms` speed bump** on takers (people trying to hit our orders). Here is our **real tested speed** from the Tokyo VPS:

| Action | Old Way | **Our New Fast Way** | What It Means |
|---|---:|---:|---|
| **Cancel 1 or 3 orders** | `19.7 – 60.3 ms` | **`16.8 ms`** *(~`12.5 ms` dead on server)* | **~12× faster** than the `150 ms` speed bump |
| **Send 3 ladder orders** | `128.3 ms` | **`37.4 ms`** | All 3 land **at the exact same time** |
| **Full update (Cancel + Send)** | **`188.6 ms`** *(too slow)* | **`~54.2 ms`** | **Almost 3× faster** than takers can hit us |

**How we get this speed:**
1. **Batch Cancel on 2 lines at once (`IPv4 + IPv6`):** One single request cancels all at-risk orders, sent over both IPv4 and IPv6 simultaneously — whichever arrives first kills the orders in **`~12.5 ms`**.
2. **Concurrent HTTP/2 Send (pinned `IPv6`):** All 3 new ladder orders fly down the same pre-warmed pipe at the same instant (**`37.4 ms`** total instead of `128 ms`).
3. **Hot path stays clean:** Zero database writes or heavy logging inside the trading loop. All stats go to Neon DB on a separate background thread.

---

## 3. A-to-Z Flow of a 5-Minute Round

### Step A — Bot Startup (Once)
1. Connects to **Binance Spot WS**, **Binance Perp WS**, and **Predict.fun WS** (orderbook + wallet fills).
2. Authenticates JWT and pre-warms both the **IPv4** and **IPv6** connections so there is no cold-start delay.
3. Loads the **V5 GBDT AI model** (`trained_gbdt.rs`) straight into memory (runs in `< 0.1 ms`).

### Step B — New 5-Minute Round Starts (`~298s` left)
1. Discovers the new market ID and BTC strike price.
2. Checks wallet balance and executes **`split($6)` on-chain** → receives **`6 UP + 6 DOWN`** shares (~`2–4s`).
3. Waits for the first calm orderbook snapshot so our starting anchor is clean.

### Step C — Calculate Fair Price & Build the 12-Slot Ladder
The bot computes:
- **Fair Mid (`pred_mid`)** using our **4-Fix Formula + V5 AI** (`0.852¢` avg error overall, **`0.744¢`** when safe).
- **Risk Score (`risk_flag`)** — probability that error exceeds `3¢` (when flagged, there is a **`51.3%`** chance of a `>3¢` move in the next 3 seconds!).
- **Surge Probability (`surge_flag`)** — chance of a `≥2¢` jump in the next 3 seconds.

It then targets **12 `POST_ONLY` limit slots** (never pays taker fees):
- **3 `SELL UP`** levels above fair mid (e.g., `+1¢, +2¢, +3¢`)
- **3 `SELL DN`** levels above fair mid
- **3 `BUY UP`** levels below fair mid (e.g., `-1¢, -2¢, -3¢`)
- **3 `BUY DN`** levels below fair mid

*(If a side's price hasn't changed and there is no danger, we **leave the order resting** so we keep our spot at the front of the queue!)*

### Step D — Continuous Live Defense Loop (Runs Every Millisecond)
Whenever **any** warning signal fires (see Section 4 below):
1. **Cancel FIRST (never wait to calculate new prices!):** Fire **1 batch cancel** over `IPv4 + IPv6` for every exposed order → dead in **`~12.5 ms`**.
2. **Wait for dust to settle (or shift quotes wider):** Recompute `pred_mid` with V5.
3. **Re-post changed levels** concurrently over **IPv6 HTTP/2** (`~37 ms`).

### Step E — When an Order Fills (Inventory & Unwind)
Suppose one of our **`SELL UP`** orders fills. Now we are holding **extra `DOWN`** shares (we are no longer balanced!).
The bot immediately reacts:
1. **Protects the filled side:** Pulls or widens remaining `SELL UP` orders so we don't keep selling winners in a breakout.
2. **Unwinds the leftover side:** Lowers `SELL DOWN` by **`1¢–2¢`** (or uses `BUY UP` to re-pair) so we get back to flat quickly.
3. **Recycles pairs:** Whenever both `UP` and `DOWN` accumulate from buy fills, they cancel each other out back into guaranteed `$1.00` value (either sell both sides or merge back to USDC).

### Step F — Hard Stop-Loss & End of Round
- **`rem_sec < 30s`:** Stop placing **new** quotes (prices whip wildly near expiry).
- **Time Stop (`> 8–12s` stuck unhedged):** Sell the leftover unhedged side at best bid / IOC to flatten.
- **Price Stop (`-4¢` to `-5¢` against us):** Immediately exit the leftover side instead of hoping it comes back.
  - On 6 shares, exiting at `-4¢` to `-5¢` caps the loss at **`-$0.24` to `-$0.30`**.
  - Holding a wrong unhedged side to expiry would lose **`-$3.00`** (`10×` worse!).
- **Round ends:** Cancel any leftover open orders, log full round PnL/fills/saves to Neon DB, auto-redeem any winning shares, and start Step B on the next 5-minute market.

---

## 4. Extra Signals We Use to Catch Adverse Direction & Toxic Flow

Your **V5 AI** already tells us *where the price should be*, but **order-flow signals** tell us *when someone is about to smash our orders* **before** the price even moves!

| Signal | Where It Comes From | What It Means (Simple) | What the Bot Does |
|---|---|---|---|
| **1. Binance Perp Velocity** | Binance Perp WS | Perp traders react **first**, usually `50–300 ms` before Predict.fun makers move. | Move `≥ 0.65 bp` in `500 ms` → **Cancel exposed side immediately** (`~12.5 ms`). |
| **2. Binance Order Book Imbalance (OBI)** | Binance Top 5–10 Bids vs Asks | If bids are suddenly **`3×` heavier than asks**, BTC is very likely about to tick **UP**. | Pull/widen `SELL UP` & `BUY DN` (the orders about to get run over); keep the safe side resting! |
| **3. Binance Trade Flow (Taker CVD)** | Binance `aggTrade` stream | Tracks whether big players are **aggressively buying or selling** right now (market orders eating the book). | Burst of big buys in `300 ms` → **Cancel `SELL UP` instantly** before the jump hits Predict. |
| **4. Predict.fun Book Imbalance** | Predict WS (`up_bid_usd` vs `up_ask_usd`) | Shows where **Predict traders** are leaning. If the ask wall vanishes or shrinks fast, a sweep is happening. | Skew quotes away from the thin side (widen `+1¢` to `+2¢` on the side getting eaten). |
| **5. V5 `risk_flag` & `surge_flag`** | Our live **V5 AI** | Learned from `152,621` real scans! Spots dangerous setups (`51.3%` chance of a `>3¢` move in 3s). | `risk_flag=True` → **Widen `+2¢–4¢` or pause**; `risk_flag=False` → trade tighter (`0.744¢` avg error). |

**How they work together (1 simple score):**
- **Green (Calm):** V5 safe + balanced OBI + quiet perp → quote tight **`±1¢ / ±2¢ / ±3¢`**.
- **Yellow (One-Sided Pressure):** Binance OBI heavily skewed OR Predict wall shrinking → **only pull the side in danger**, keep earning on the safe side!
- **Red (Toxic Spike):** Perp jumps `≥ 0.65 bp`, big CVD burst, OR V5 `risk_flag=True` → **Batch-cancel all exposed quotes immediately (`~12.5 ms`)**, wait `300–500 ms` for the dust to settle, then re-quote.

---

## 5. Rollout Plan (Safe First)

1. **Phase 1 — Paper Mode (Zero Risk):** Build `mm_split_ladder_bot` in `MM Bot Predict/bot/` using real live Binance + Predict.fun data and V5. Simulates fills, adverse-flow cancels, stop-losses, and net PnL per round.
2. **Phase 2 — Tiny Live Test (`$1–$3`):** Confirm real split, batch cancel (`16.8 ms`), concurrent HTTP/2 send (`37.4 ms`), fill detection, and stop-loss all work smoothly.
3. **Phase 3 — Full `$6` Split + `$3.15`/side Buy Ladder Live:** Track real profit/round, fill rate, and tune the signal thresholds (OBI, CVD, skew) from live data.
