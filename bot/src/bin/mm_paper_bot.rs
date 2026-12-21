#![recursion_limit = "256"]
#![allow(deprecated)]
//! Paper-Trading Market Maker (`mm_paper_bot`) — Separate Process, Zero Interference with V7 Bot
//!
//! - Reuses V7 (38f GBDT + Pure-Anchor BS + 5-layer toxic-flow defense) pricing & risk paths.
//! - Real Latency Measurement via Isolated Hedged Dual-Socket Shadow Pools:
//!   * Dedicated HTTP/1.1 IPv4 + IPv6 cancel pool (header-arrival RTT, zero mutex/alloc on hot path, 8s warm-ping).
//!   * Dedicated HTTP/2 IPv4 + IPv6 place pool (same EIP-712 hash raced on v4+v6, 1c POST_ONLY on bid >= 15c).
//!   * Purely virtual paper balance ($6 split + $3.15/side buy) — independent of live wallet USDT.
//!   * Auto-cancels all open shadow orders on exit/SIGINT/SIGTERM.
//! - Realistic Queue-Aware Fill Engine:
//!   * Real exchange match poller (`/v1/orders/matches`, first-poll seeded) depleting unified binary maker queues.
//!   * Arrival latency = real shadow place ack; cancel latency = real shadow cancel ack.
//!   * POST_ONLY cross rejection at arrival; NEVER fills on touch alone.
//!   * Maker-First Unwind (0% fee) + volume-weighted cost-basis emergency taker stop-loss (150ms speed bump + slippage + live fee).
//! - Per-market JSON/CSV logs + async Neon DB sync (`mm_paper_state`, `mm_paper_fills`, `mm_paper_rounds`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use futures_util::future::{select, Either};
use primitive_types::U256;
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use reqwest::Client;
use serde::Serialize;
use serde_json::{json, Value};
use tokio::sync::{mpsc, watch, Mutex};
use tracing::{info, warn};
use url::Url;

use live_bot::crypto::{compute_limit_order_amounts, OrderSide, SignedPredictOrder, WalletSigner};
use live_bot::feeds::{run_binance_feed, run_market_discovery, run_predict_ws};
use live_bot::predict_api::PredictApiClient;
use live_bot::secrets;
use live_bot::types::{
    now_ms, now_us, taker_fee_per_share, BookLevel, FeedEvent, LiveMarketMeta, PredictBook,
};

#[allow(dead_code)]
#[path = "../trained_gbdt.rs"]
mod trained_gbdt;

const SEC_PER_YEAR: f64 = 365.0 * 86_400.0;
const WEI_ONE: u128 = 1_000_000_000_000_000_000;

// Strategy constants (matching MM_BOT_PLAN.md & V7)
const START_QUOTE_REM_SEC: f64 = 285.0; // start 15s after open
const STOP_QUOTE_REM_SEC: f64 = 30.0; // stop & exit 30s before end
const VIRTUAL_SPLIT_USD: f64 = 6.00; // 6 UP + 6 DOWN shares
const VIRTUAL_BUY_BUDGET_PER_SIDE: f64 = 3.15; // $3.15/side buy budget
const MIN_ORDER_NOTIONAL: f64 = 1.05; // Predict.fun min order notional
const MAX_NET_UNHEDGED: f64 = 6.0; // hard inventory cap
const HARD_STOP_LOSS_CENTS: f64 = 4.5; // -4.5c adverse move stop-loss (after 1.2s grace)
const FLASH_STOP_LOSS_CENTS: f64 = 6.5; // -6.5c immediate flash-crash stop-loss
const STALE_LOSE_MS: i64 = 45_000; // 45s stale losing inventory stop-loss
const STALE_LOSE_CENTS: f64 = 2.0; // only time-stop if underwater >= 2c
const POST_FILL_GRACE_MS: i64 = 1_200; // 1.2s grace so lower ladder fill updates cost basis
const TAKER_SPEED_BUMP_US: i64 = 150_000; // 150ms Predict.fun taker speed bump
const REQUOTE_COOLDOWN_MS: i64 = 450; // calm requote cadence
const SPIKE_COOLDOWN_MS: i64 = 400; // dust-settle after red toxic cancel

#[inline]
fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[inline]
fn r4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[inline]
fn price_to_cents(p: f64) -> i32 {
    (p * 100.0).round() as i32
}

#[inline]
fn cents_to_price(c: i32) -> f64 {
    (c.clamp(1, 99) as f64) / 100.0
}

#[inline]
fn normal_cdf(x: f64) -> f64 {
    let z = x.clamp(-8.0, 8.0);
    let t = 1.0 / (1.0 + 0.2316419 * z.abs());
    let d = 0.3989422804014327 * (-0.5 * z * z).exp();
    let poly = t
        * (0.319381530
            + t * (-0.356563782
                + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    let p = 1.0 - d * poly;
    if z >= 0.0 { p } else { 1.0 - p }
}

#[inline]
fn bs_exact(s: f64, k: f64, sec_left: f64, sigma_ann: f64) -> f64 {
    if s <= 0.0 || k <= 0.0 {
        return 0.5;
    }
    let t = sec_left.max(4.0) / SEC_PER_YEAR;
    let vol_t = (sigma_ann * t.sqrt()).max(1e-9);
    let z = ((s / k).ln() - 0.5 * sigma_ann * sigma_ann * t) / vol_t;
    normal_cdf(z)
}

fn implied_sigma(s: f64, k: f64, sec_left: f64, mid: f64) -> Option<f64> {
    if mid <= 0.05 || mid >= 0.95 || sec_left <= 6.0 || s <= 0.0 || k <= 0.0 {
        return None;
    }
    if (s > k && mid <= 0.505) || (s < k && mid >= 0.495) {
        return None;
    }
    let mut lo = 0.20;
    let mut hi = 2.0;
    for _ in 0..24 {
        let m = 0.5 * (lo + hi);
        let p = bs_exact(s, k, sec_left, m);
        if (s > k && p > mid) || (s < k && p < mid) {
            lo = m;
        } else {
            hi = m;
        }
    }
    Some(0.5 * (lo + hi))
}

fn median_deque(q: &VecDeque<f64>) -> Option<f64> {
    if q.is_empty() {
        return None;
    }
    let mut v: Vec<f64> = q.iter().copied().collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(v[v.len() / 2])
}

fn delta_bps(hist: &VecDeque<(i64, f64)>, now_ms: i64, lookback_ms: i64, cur: f64) -> f64 {
    let target = now_ms - lookback_ms;
    let base = hist
        .iter()
        .rev()
        .find(|(t, _)| *t <= target)
        .or_else(|| hist.front())
        .map(|(_, p)| *p)
        .unwrap_or(cur);
    if base <= 0.0 { 0.0 } else { ((cur - base) / base) * 10_000.0 }
}

// ============================================================================
// Continuous Tick-Level V7 Pure-Anchor BS + Cached V7 GBDT Nudge
// ============================================================================
struct CalmAnchor {
    mid: f64,
    s_eff: f64,
    rem_sec: f64,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_live_fair_up(
    spot: f64,
    perp: f64,
    strike: f64,
    rem_sec_f: f64,
    sigma_eff: f64,
    basis_ema: Option<f64>,
    calm_anchor: &Option<CalmAnchor>,
    v7_nudge: f64,
    fallback_mid: f64,
) -> f64 {
    if spot <= 1000.0 || strike <= 1000.0 {
        return fallback_mid;
    }
    let perp_eff = if perp > 1000.0 { perp } else { spot };
    let cur_basis = perp_eff - spot;
    let b_prev = basis_ema.unwrap_or(cur_basis);
    let s_eff_now = 0.25 * spot + 0.75 * (perp_eff - b_prev);
    let sigma_bs = (sigma_eff * 0.85).clamp(0.25, 2.00);
    if let Some(ref anc) = calm_anchor {
        let p_bs_now = bs_exact(s_eff_now, strike, rem_sec_f, sigma_bs);
        let p_bs_anc = bs_exact(anc.s_eff, strike, anc.rem_sec, sigma_bs);
        let mut d_bs = p_bs_now - p_bs_anc;
        let big_th = 0.025;
        if d_bs.abs() > big_th {
            d_bs = d_bs.signum() * (big_th + 0.90 * (d_bs.abs() - big_th));
        }
        d_bs = d_bs.clamp(-0.080, 0.080);
        let base_pred = (anc.mid + d_bs).clamp(0.015, 0.985);
        (base_pred + v7_nudge).clamp(0.015, 0.985)
    } else {
        fallback_mid
    }
}

// ============================================================================
// Latency Statistics Helper (avg / p50 / p95 / p99 / max)
// ============================================================================
#[derive(Debug, Clone, Default, Serialize)]
struct LatencyStats {
    n: usize,
    avg_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    v4_wins: usize,
    v6_wins: usize,
}

#[derive(Default)]
struct LatencyTracker {
    samples: Vec<f64>,
    v4_wins: usize,
    v6_wins: usize,
}

impl LatencyTracker {
    fn record(&mut self, ms: f64, path: &str) {
        if ms > 0.0 && ms < 30_000.0 {
            self.samples.push(ms);
            if self.samples.len() > 2000 {
                self.samples.remove(0);
            }
            if path == "v4" {
                self.v4_wins += 1;
            } else if path == "v6" {
                self.v6_wins += 1;
            }
        }
    }

    fn p50_or(&self, fallback: f64) -> f64 {
        if self.samples.is_empty() {
            return fallback;
        }
        let mut s = self.samples.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        s[(s.len() - 1) / 2]
    }

    fn summary(&self) -> LatencyStats {
        if self.samples.is_empty() {
            return LatencyStats::default();
        }
        let mut s = self.samples.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = s.len();
        let pct = |q: f64| -> f64 {
            let idx = ((n as f64 - 1.0) * q).round() as usize;
            r2(s[idx.min(n - 1)])
        };
        let avg = s.iter().sum::<f64>() / (n as f64);
        LatencyStats {
            n,
            avg_ms: r2(avg),
            p50_ms: pct(0.50),
            p95_ms: pct(0.95),
            p99_ms: pct(0.99),
            max_ms: pct(1.0),
            v4_wins: self.v4_wins,
            v6_wins: self.v6_wins,
        }
    }
}

// ============================================================================
// Isolated Hedged Dual-Socket Shadow Executor
//   - Dedicated HTTP/1.1 IPv4 + IPv6 pool for Cancels (zero H2 contention!)
//   - Dedicated HTTP/2   IPv4 + IPv6 pool for Places
// ============================================================================
#[derive(Clone)]
struct HedgedShadowExec {
    c_place_v4: Client,
    c_place_v6: Client,
    c_cancel_v4: Client,
    c_cancel_v6: Client,
    signer: WalletSigner,
    orders_url: String,
    cancel_url: String,
    warm_url: String,
    open_list_url: String,
    max_open_shadows: usize,
    open_shadow_ids: Arc<std::sync::Mutex<VecDeque<String>>>,
    paused_until_ms: Arc<Mutex<i64>>,
    last_shadow_place_ms: Arc<Mutex<i64>>,
    shadow_enabled: bool,
}

#[derive(Debug, Clone)]
struct ShadowPlaceResult {
    order_id: Option<String>,
    decision_us: i64,
    send_us: i64,
    ack_us: i64,
    rtt_ms: f64,
    winner_path: String,
    real_measured: bool,
    err_reason: Option<String>,
}

#[derive(Debug, Clone)]
struct ShadowCancelResult {
    decision_us: i64,
    send_us: i64,
    ack_us: i64,
    rtt_ms: f64,
    winner_path: String,
    real_measured: bool,
}

fn build_auth_headers(jwt: &str, api_key: &str) -> Result<HeaderMap> {
    let mut hdrs = HeaderMap::new();
    hdrs.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    hdrs.insert("x-api-key", HeaderValue::from_str(api_key)?);
    hdrs.insert(
        AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {}", jwt))?,
    );
    Ok(hdrs)
}

fn build_fast_h2_client(ip: IpAddr, jwt: &str, api_key: &str) -> Result<Client> {
    Ok(Client::builder()
        .default_headers(build_auth_headers(jwt, api_key)?)
        .resolve("api.predict.fun", SocketAddr::new(ip, 443))
        .http2_adaptive_window(true)
        .http2_keep_alive_interval(Some(Duration::from_secs(4)))
        .http2_keep_alive_timeout(Duration::from_secs(3))
        .http2_keep_alive_while_idle(true)
        .pool_max_idle_per_host(4)
        .pool_idle_timeout(None)
        .tcp_nodelay(true)
        .tcp_keepalive(Duration::from_secs(10))
        .tcp_keepalive_interval(Some(Duration::from_secs(5)))
        .timeout(Duration::from_secs(4))
        .build()?)
}

fn build_order_body(signed: &SignedPredictOrder, price_wei: U256) -> String {
    json!({
        "data": {
            "pricePerShare": price_wei.to_string(),
            "strategy": "LIMIT",
            "slippageBps": "0",
            "isFillOrKill": false,
            "isPostOnly": true,
            "order": {
                "hash": signed.hash,
                "salt": signed.salt.to_string(),
                "maker": signed.maker,
                "signer": signed.signer,
                "taker": "0x0000000000000000000000000000000000000000",
                "tokenId": signed.token_id,
                "makerAmount": signed.maker_amount.to_string(),
                "takerAmount": signed.taker_amount.to_string(),
                "expiration": signed.expiration.to_string(),
                "nonce": signed.nonce.to_string(),
                "feeRateBps": signed.fee_rate_bps.to_string(),
                "side": signed.side,
                "signatureType": signed.signature_type,
                "signature": signed.signature,
            }
        }
    })
    .to_string()
}

async fn post_place_one(
    client: Client,
    url: String,
    body: String,
    path: &'static str,
) -> (Option<String>, u16, f64, &'static str, String) {
    let t0 = Instant::now();
    match client.post(&url).body(body).send().await {
        Ok(resp) => {
            let status = resp.status().as_u16();
            let txt = resp.text().await.unwrap_or_default();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if (200..300).contains(&status) {
                let v: Value = serde_json::from_str(&txt).unwrap_or(Value::Null);
                let id = v
                    .pointer("/data/orderId")
                    .and_then(|x| x.as_str())
                    .map(|s| s.to_string());
                (id, status, ms, path, txt)
            } else {
                (None, status, ms, path, txt)
            }
        }
        Err(e) => (
            None,
            0,
            t0.elapsed().as_secs_f64() * 1000.0,
            path,
            e.to_string(),
        ),
    }
}

/// Measures header-arrival RTT immediately when 2xx arrives (exact server kill confirmation),
/// then drains body so the HTTP/1.1 keep-alive socket returns cleanly to the warm pool.
async fn post_cancel_one(
    client: Client,
    url: String,
    body: String,
    path: &'static str,
) -> (bool, u16, f64, &'static str) {
    let t0 = Instant::now();
    match client.post(&url).body(body).send().await {
        Ok(resp) => {
            let status = resp.status().as_u16();
            let hdr_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let _ = resp.bytes().await;
            ((200..300).contains(&status), status, hdr_ms, path)
        }
        Err(_) => (false, 0, t0.elapsed().as_secs_f64() * 1000.0, path),
    }
}

impl HedgedShadowExec {
    async fn new(
        signer: WalletSigner,
        jwt: &str,
        api_key: &str,
        max_open_shadows: usize,
        shadow_enabled: bool,
    ) -> Result<Self> {
        let base = secrets::PREDICT_REST_BASE.trim_end_matches('/');
        let ip_v4 = IpAddr::V4(Ipv4Addr::new(104, 26, 14, 7));
        let ip_v6 = IpAddr::V6("2606:4700:20::681a:f07".parse::<Ipv6Addr>()?);
        let c_place_v4 = build_fast_h2_client(ip_v4, jwt, api_key)?;
        let c_place_v6 = build_fast_h2_client(ip_v6, jwt, api_key)?;
        let c_cancel_v4 = build_fast_h2_client(ip_v4, jwt, api_key)?;
        let c_cancel_v6 = build_fast_h2_client(ip_v6, jwt, api_key)?;
        let warm_url = format!("{}/health", base);
        let open_list_url = format!("{}/v1/orders?first=50&status=OPEN", base);

        // Pre-warm all 4 isolated HTTP/2 pools
        for _ in 0..3 {
            let _ = tokio::join!(
                c_place_v4.get(&warm_url).send(),
                c_place_v6.get(&warm_url).send(),
                c_cancel_v4.get(&warm_url).send(),
                c_cancel_v6.get(&warm_url).send(),
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        Ok(Self {
            c_place_v4,
            c_place_v6,
            c_cancel_v4,
            c_cancel_v6,
            signer,
            orders_url: format!("{}/v1/orders", base),
            cancel_url: format!("{}/v1/orders/remove", base),
            warm_url,
            open_list_url,
            max_open_shadows,
            open_shadow_ids: Arc::new(std::sync::Mutex::new(VecDeque::new())),
            paused_until_ms: Arc::new(Mutex::new(0)),
            last_shadow_place_ms: Arc::new(Mutex::new(0)),
            shadow_enabled,
        })
    }

    async fn warm_ping(&self) {
        let drain = |c: Client, u: String| async move {
            if let Ok(r) = c.get(&u).send().await {
                let _ = r.bytes().await;
            }
        };
        let _ = tokio::join!(
            drain(self.c_place_v4.clone(), self.warm_url.clone()),
            drain(self.c_place_v6.clone(), self.warm_url.clone()),
            drain(self.c_cancel_v4.clone(), self.warm_url.clone()),
            drain(self.c_cancel_v6.clone(), self.warm_url.clone()),
        );
    }

    /// Fire a real non-fillable 1c POST_ONLY shadow order over dedicated IPv4 + IPv6 HTTP/2 pools.
    /// Same EIP-712 order hash guarantees idempotency (at most 1 order created on exchange).
    async fn place_shadow_hedged(
        &self,
        mkt: &LiveMarketMeta,
        book: &PredictBook,
        decision_us: i64,
        fallback_ms: f64,
    ) -> ShadowPlaceResult {
        if !self.shadow_enabled || self.max_open_shadows == 0 {
            let send_us = now_us();
            let ack_us = send_us + (fallback_ms * 1000.0) as i64;
            return ShadowPlaceResult {
                order_id: None,
                decision_us,
                send_us,
                ack_us,
                rtt_ms: fallback_ms,
                winner_path: "sim".into(),
                real_measured: false,
                err_reason: None,
            };
        }

        let now_m = now_ms();
        if *self.paused_until_ms.lock().await > now_m {
            let send_us = now_us();
            let ack_us = send_us + (fallback_ms * 1000.0) as i64;
            return ShadowPlaceResult {
                order_id: None,
                decision_us,
                send_us,
                ack_us,
                rtt_ms: fallback_ms,
                winner_path: "sim_paused".into(),
                real_measured: false,
                err_reason: Some("low_balance_cooldown".into()),
            };
        }

        // Pace real shadow places to <= 1 per 900ms so we never burst Predict.fun's 429 rate limit
        {
            let mut last_p = self.last_shadow_place_ms.lock().await;
            if now_m - *last_p < 900 {
                let send_us = now_us();
                return ShadowPlaceResult {
                    order_id: None,
                    decision_us,
                    send_us,
                    ack_us: send_us + (fallback_ms * 1000.0) as i64,
                    rtt_ms: fallback_ms,
                    winner_path: "sim_paced".into(),
                    real_measured: false,
                    err_reason: None,
                };
            }
            *last_p = now_m;
        }

        // Strict zero-fill safety: pick a side where best_bid >= 15c, place BUY @ 1c POST_ONLY
        let yes_bid = book.yes_bid();
        let no_bid = book.no_bids()[0].price;
        let buy_yes = if yes_bid >= 0.15 {
            true
        } else if no_bid >= 0.15 {
            false
        } else {
            let send_us = now_us();
            let ack_us = send_us + (fallback_ms * 1000.0) as i64;
            return ShadowPlaceResult {
                order_id: None,
                decision_us,
                send_us,
                ack_us,
                rtt_ms: fallback_ms,
                winner_path: "sim_nobid".into(),
                real_measured: false,
                err_reason: Some("no_safe_15c_bid".into()),
            };
        };

        // Keep open shadow count strictly <= max_open_shadows (evict on dedicated H2 cancel pool)
        let evict_id = {
            let mut q = self.open_shadow_ids.lock().unwrap();
            if q.len() >= self.max_open_shadows {
                q.pop_front()
            } else {
                None
            }
        };
        if let Some(old_id) = evict_id {
            let me = self.clone();
            tokio::spawn(async move {
                let _ = me.cancel_shadow_hedged(&[old_id], now_us(), 17.0).await;
            });
        }

        // Sign 1c x 105 shares = $1.05 notional
        let raw_qty_wei = U256::from(105u64) * U256::from(WEI_ONE);
        let Ok(amts) = compute_limit_order_amounts(OrderSide::Buy, 1, raw_qty_wei) else {
            let send_us = now_us();
            return ShadowPlaceResult {
                order_id: None,
                decision_us,
                send_us,
                ack_us: send_us + (fallback_ms * 1000.0) as i64,
                rtt_ms: fallback_ms,
                winner_path: "sim_amt_err".into(),
                real_measured: false,
                err_reason: Some("amt_err".into()),
            };
        };
        let token_id = mkt.token_id(buy_yes);
        let now_sec = (now_ms() / 1000) as u64;
        let Ok(signed) = self.signer.build_and_sign_market_order(
            OrderSide::Buy,
            token_id,
            amts.maker_amount_wei,
            amts.taker_amount_wei,
            mkt.fee_rate_bps,
            mkt.is_neg_risk,
            mkt.is_yield_bearing,
            now_sec,
            None,
        ) else {
            let send_us = now_us();
            return ShadowPlaceResult {
                order_id: None,
                decision_us,
                send_us,
                ack_us: send_us + (fallback_ms * 1000.0) as i64,
                rtt_ms: fallback_ms,
                winner_path: "sim_sign_err".into(),
                real_measured: false,
                err_reason: Some("sign_err".into()),
            };
        };

        let body = build_order_body(&signed, amts.price_per_share_wei);
        let send_us = now_us();

        let f4 = Box::pin(post_place_one(
            self.c_place_v4.clone(),
            self.orders_url.clone(),
            body.clone(),
            "v4",
        ));
        let f6 = Box::pin(post_place_one(
            self.c_place_v6.clone(),
            self.orders_url.clone(),
            body,
            "v6",
        ));

        let (winner, loser_fut) = match select(f4, f6).await {
            Either::Left((res, rem)) => (res, Either::Left(rem)),
            Either::Right((res, rem)) => (res, Either::Right(rem)),
        };

        let final_res = if winner.0.is_some() {
            tokio::spawn(async move {
                let _ = match loser_fut {
                    Either::Left(f) => f.await,
                    Either::Right(f) => f.await,
                };
            });
            winner
        } else {
            let other = match loser_fut {
                Either::Left(f) => f.await,
                Either::Right(f) => f.await,
            };
            if other.0.is_some() { other } else { winner }
        };

        let (order_id, status, rtt_ms, path, txt) = final_res;
        let ack_us = send_us + (rtt_ms * 1000.0) as i64;
        if let Some(ref oid) = order_id {
            {
                let mut q = self.open_shadow_ids.lock().unwrap();
                q.push_back(oid.clone());
            }
            ShadowPlaceResult {
                order_id,
                decision_us,
                send_us,
                ack_us,
                rtt_ms,
                winner_path: path.to_string(),
                real_measured: true,
                err_reason: None,
            }
        } else {
            let low_bal = txt.to_lowercase().contains("balance")
                || txt.to_lowercase().contains("collateral")
                || txt.to_lowercase().contains("insufficient")
                || status == 429;
            if low_bal {
                *self.paused_until_ms.lock().await = now_ms() + 30_000;
                warn!(
                    status,
                    path,
                    "Shadow place paused 30s (wallet balance/rate limit): {}",
                    &txt[..txt.len().min(160)]
                );
            }
            ShadowPlaceResult {
                order_id: None,
                decision_us,
                send_us,
                ack_us: send_us + (fallback_ms * 1000.0) as i64,
                rtt_ms: fallback_ms,
                winner_path: format!("err_{}", status),
                real_measured: false,
                err_reason: Some(format!("http_{}", status)),
            }
        }
    }

    /// Fire a real hedged IPv4 + IPv6 HTTP/1.1 batch cancel with zero Mutex wait and zero serde allocation.
    async fn cancel_shadow_hedged(
        &self,
        ids: &[String],
        decision_us: i64,
        fallback_ms: f64,
    ) -> ShadowCancelResult {
        if !self.shadow_enabled || ids.is_empty() {
            let send_us = now_us();
            return ShadowCancelResult {
                decision_us,
                send_us,
                ack_us: send_us + (fallback_ms * 1000.0) as i64,
                rtt_ms: fallback_ms,
                winner_path: "sim".into(),
                real_measured: false,
            };
        }

        // Synchronously prune tracked shadow IDs (< 30ns, zero .await) so concurrent places
        // in the same tick never see stale len() and fire duplicate eviction cancels.
        {
            let mut q = self.open_shadow_ids.lock().unwrap();
            q.retain(|x| !ids.contains(x));
        }

        // Raw JSON body without serde_json::Value allocation
        let mut body = String::with_capacity(24 + ids.len() * 28);
        body.push_str("{\"data\":{\"ids\":[");
        for (i, id) in ids.iter().enumerate() {
            if i > 0 {
                body.push(',');
            }
            body.push('"');
            body.push_str(id);
            body.push('"');
        }
        body.push_str("]}}");

        // Fire immediately over dedicated HTTP/2 IPv4 + IPv6 cancel sockets
        let send_us = now_us();
        let f4 = Box::pin(post_cancel_one(
            self.c_cancel_v4.clone(),
            self.cancel_url.clone(),
            body.clone(),
            "v4",
        ));
        let f6 = Box::pin(post_cancel_one(
            self.c_cancel_v6.clone(),
            self.cancel_url.clone(),
            body,
            "v6",
        ));

        let (winner, loser_fut) = match select(f4, f6).await {
            Either::Left((res, rem)) => (res, Either::Left(rem)),
            Either::Right((res, rem)) => (res, Either::Right(rem)),
        };

        let final_res = if winner.0 {
            tokio::spawn(async move {
                let _ = match loser_fut {
                    Either::Left(f) => f.await,
                    Either::Right(f) => f.await,
                };
            });
            winner
        } else {
            let other = match loser_fut {
                Either::Left(f) => f.await,
                Either::Right(f) => f.await,
            };
            if other.0 { other } else { winner }
        };

        let (ok, _status, rtt_ms, path) = final_res;
        let ack_us = send_us + (rtt_ms * 1000.0) as i64;

        if ok {
            ShadowCancelResult {
                decision_us,
                send_us,
                ack_us,
                rtt_ms,
                winner_path: path.to_string(),
                real_measured: true,
            }
        } else {
            ShadowCancelResult {
                decision_us,
                send_us,
                ack_us: send_us + (fallback_ms * 1000.0) as i64,
                rtt_ms: fallback_ms,
                winner_path: "err".into(),
                real_measured: false,
            }
        }
    }

    /// Cancel every tracked open shadow order AND query exchange for any stray open orders.
    async fn cancel_all_shadows(&self) {
        if !self.shadow_enabled {
            return;
        }
        let mut ids: Vec<String> = {
            let mut q = self.open_shadow_ids.lock().unwrap();
            q.drain(..).collect()
        };
        if let Ok(resp) = self.c_place_v6.get(&self.open_list_url).send().await {
            if let Ok(txt) = resp.text().await {
                if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                    if let Some(arr) = v.get("data").and_then(|x| x.as_array()) {
                        for item in arr {
                            if let Some(id) = item.get("id").and_then(|x| x.as_str()) {
                                let s = id.to_string();
                                if !ids.contains(&s) {
                                    ids.push(s);
                                }
                            }
                        }
                    }
                }
            }
        }
        if !ids.is_empty() {
            info!(count = ids.len(), "Cancelling all open shadow orders on cleanup");
            let _ = self.cancel_shadow_hedged(&ids, now_us(), 17.0).await;
        }
    }
}

// ============================================================================
// Real Exchange Trade Match Poller (`/v1/orders/matches`, Isolated HTTP Client)
// ============================================================================
#[derive(Debug, Clone)]
struct RealMakerMatch {
    market_id: u64,
    recv_us: i64,
    /// True  => resting UP SELL @ up_price_c / DOWN BUY @ (100 - up_price_c) was consumed
    /// False => resting UP BUY  @ up_price_c / DOWN SELL @ (100 - up_price_c) was consumed
    maker_is_up_sell: bool,
    up_price_c: i32,
    shares: f64,
}

fn spawn_matches_poller(
    api_key: String,
    market_rx: watch::Receiver<Option<u64>>,
    match_tx: mpsc::Sender<RealMakerMatch>,
) {
    tokio::spawn(async move {
        let mut hdrs = HeaderMap::new();
        if let Ok(v) = HeaderValue::from_str(&api_key) {
            hdrs.insert("x-api-key", v);
        }
        let Ok(client) = Client::builder()
            .default_headers(hdrs)
            .timeout(Duration::from_secs(3))
            .build()
        else {
            warn!("Failed to build matches poller HTTP client");
            return;
        };

        let base = secrets::PREDICT_REST_BASE.trim_end_matches('/');
        let mut seen: VecDeque<String> = VecDeque::with_capacity(512);
        let mut seen_set: HashSet<String> = HashSet::with_capacity(512);
        let mut seeded_mid: Option<u64> = None;
        let mut poll_ms: u64 = 450;

        loop {
            tokio::time::sleep(Duration::from_millis(poll_ms)).await;
            let Some(mid) = *market_rx.borrow() else {
                continue;
            };
            if seeded_mid != Some(mid) {
                seen.clear();
                seen_set.clear();
            }

            let url = format!("{}/v1/orders/matches?marketId={}&first=25", base, mid);
            let Ok(resp) = client.get(&url).send().await else {
                continue;
            };
            let status = resp.status().as_u16();
            if status == 429 {
                poll_ms = (poll_ms + 300).min(1500);
                warn!(poll_ms, "Matches poller hit 429 — backing off poll interval");
                continue;
            }
            if !(200..300).contains(&status) {
                continue;
            }
            let Ok(txt) = resp.text().await else { continue };
            let Ok(v) = serde_json::from_str::<Value>(&txt) else { continue };
            let Some(arr) = v.get("data").and_then(|x| x.as_array()) else {
                continue;
            };

            let is_seed = seeded_mid != Some(mid);
            let recv_us = now_us();

            for item in arr.iter().rev() {
                let sid = item
                    .get("settlementId")
                    .and_then(|x| x.as_str())
                    .or_else(|| item.get("transactionHash").and_then(|x| x.as_str()))
                    .unwrap_or("");
                if sid.is_empty() || seen_set.contains(sid) {
                    continue;
                }
                let sid_s = sid.to_string();
                seen_set.insert(sid_s.clone());
                seen.push_back(sid_s);
                while seen.len() > 500 {
                    if let Some(old) = seen.pop_front() {
                        seen_set.remove(&old);
                    }
                }

                if is_seed {
                    continue;
                }

                if let Some(makers) = item.get("makers").and_then(|x| x.as_array()) {
                    for mk in makers {
                        let amt_wei = mk
                            .get("amount")
                            .and_then(|x| x.as_str())
                            .and_then(|s| s.parse::<f64>().ok())
                            .unwrap_or(0.0);
                        let px_wei = mk
                            .get("price")
                            .and_then(|x| x.as_str())
                            .and_then(|s| s.parse::<f64>().ok())
                            .unwrap_or(0.0);
                        let shares = amt_wei / 1e18;
                        let px = px_wei / 1e18;
                        if shares <= 1e-6 || px <= 0.0 || px >= 1.0 {
                            continue;
                        }
                        let price_c = (px * 100.0).round() as i32;
                        let qt = mk
                            .get("quoteType")
                            .and_then(|x| x.as_str())
                            .unwrap_or("");
                        let is_bid = qt.eq_ignore_ascii_case("Bid");
                        let is_ask = qt.eq_ignore_ascii_case("Ask");
                        if !is_bid && !is_ask {
                            continue;
                        }
                        let out_name = mk
                            .pointer("/outcome/name")
                            .and_then(|x| x.as_str())
                            .unwrap_or("");
                        let idx_set = mk
                            .pointer("/outcome/indexSet")
                            .and_then(|x| x.as_u64())
                            .unwrap_or(0);
                        let is_up = if !out_name.is_empty() {
                            out_name.eq_ignore_ascii_case("Up")
                                || out_name.eq_ignore_ascii_case("Yes")
                        } else {
                            idx_set == 1
                        };

                        let (maker_is_up_sell, up_price_c) = match (is_up, is_ask) {
                            (true, true) => (true, price_c),
                            (false, false) => (true, 100 - price_c),
                            (true, false) => (false, price_c),
                            (false, true) => (false, 100 - price_c),
                        };

                        let _ = match_tx
                            .try_send(RealMakerMatch {
                                market_id: mid,
                                recv_us,
                                maker_is_up_sell,
                                up_price_c,
                                shares,
                            });
                    }
                }
            }
            if is_seed {
                seeded_mid = Some(mid);
            }
        }
    });
}

// ============================================================================
// Neon Postgres Async Client (Dedicated Paper-Mode Tables Only!)
// ============================================================================
#[derive(Clone)]
struct NeonPaperClient {
    http: Client,
    endpoint: String,
    conn_str: String,
}

impl NeonPaperClient {
    fn new(db_url: &str) -> Result<Self> {
        let trimmed = db_url.trim();
        let parsed = Url::parse(trimmed)?;
        let host = parsed.host_str().ok_or_else(|| anyhow!("Missing Neon host"))?;
        let endpoint = format!("https://{}/sql", host);
        let http = Client::builder().timeout(Duration::from_secs(12)).build()?;
        Ok(Self {
            http,
            endpoint,
            conn_str: trimmed.to_string(),
        })
    }

    async fn exec(&self, query: &str, params: Vec<Value>) -> Result<Value> {
        let resp = self
            .http
            .post(&self.endpoint)
            .header("Neon-Connection-String", &self.conn_str)
            .header("Content-Type", "application/json")
            .json(&json!({ "query": query, "params": params }))
            .send()
            .await?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(anyhow!("Neon HTTP {}: {}", status, text));
        }
        Ok(serde_json::from_str(&text).unwrap_or(Value::Null))
    }

    async fn ensure_schema(&self) -> Result<()> {
        self.exec(
            r#"
            CREATE TABLE IF NOT EXISTS mm_paper_state (
                id INTEGER PRIMARY KEY,
                updated_ts_ms BIGINT NOT NULL,
                payload JSONB NOT NULL
            );
            "#,
            vec![],
        )
        .await?;

        self.exec(
            r#"
            CREATE TABLE IF NOT EXISTS mm_paper_fills (
                id BIGSERIAL PRIMARY KEY,
                ts_ms BIGINT NOT NULL,
                round_slug TEXT NOT NULL,
                order_id BIGINT NOT NULL,
                outcome TEXT NOT NULL,
                side TEXT NOT NULL,
                is_maker BOOLEAN NOT NULL,
                price DOUBLE PRECISION NOT NULL,
                qty DOUBLE PRECISION NOT NULL,
                fee_usd DOUBLE PRECISION NOT NULL,
                queue_wait_ms DOUBLE PRECISION NOT NULL,
                inv_up DOUBLE PRECISION NOT NULL,
                inv_dn DOUBLE PRECISION NOT NULL,
                cash_usd DOUBLE PRECISION NOT NULL,
                round_pnl_usd DOUBLE PRECISION NOT NULL,
                reason TEXT NOT NULL
            );
            "#,
            vec![],
        )
        .await?;

        self.exec(
            r#"
            CREATE TABLE IF NOT EXISTS mm_paper_rounds (
                id BIGSERIAL PRIMARY KEY,
                ended_ts_ms BIGINT NOT NULL,
                round_slug TEXT NOT NULL UNIQUE,
                maker_fills INTEGER NOT NULL,
                taker_fills INTEGER NOT NULL,
                volume_usd DOUBLE PRECISION NOT NULL,
                fees_usd DOUBLE PRECISION NOT NULL,
                realized_pnl_usd DOUBLE PRECISION NOT NULL,
                cum_pnl_usd DOUBLE PRECISION NOT NULL,
                place_p50_ms DOUBLE PRECISION NOT NULL,
                place_p95_ms DOUBLE PRECISION NOT NULL,
                cancel_p50_ms DOUBLE PRECISION NOT NULL,
                cancel_p95_ms DOUBLE PRECISION NOT NULL,
                post_only_rejects INTEGER NOT NULL,
                summary_json JSONB NOT NULL
            );
            "#,
            vec![],
        )
        .await?;

        Ok(())
    }

    async fn load_cumulative_stats(&self) -> (f64, u32) {
        if let Ok(v) = self
            .exec(
                "SELECT COALESCE(SUM(realized_pnl_usd), 0)::float8 AS cum_pnl, COUNT(*)::int AS cnt FROM mm_paper_rounds",
                vec![],
            )
            .await
        {
            if let Some(row) = v.pointer("/rows/0") {
                let cum = row
                    .get("cum_pnl")
                    .and_then(|x| x.as_f64().or_else(|| x.as_str()?.parse::<f64>().ok()))
                    .unwrap_or(0.0);
                let cnt = row
                    .get("cnt")
                    .and_then(|x| x.as_u64().or_else(|| x.as_str()?.parse::<u64>().ok()))
                    .unwrap_or(0) as u32;
                return (r4(cum), cnt);
            }
        }
        (0.0, 0)
    }
}

// ============================================================================
// Realistic Queue-Aware Paper Order & Fill Engine
// ============================================================================
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
enum Outcome {
    Up,
    Down,
}

impl Outcome {
    fn as_str(&self) -> &'static str {
        match self {
            Outcome::Up => "UP",
            Outcome::Down => "DOWN",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
enum Side {
    Buy,
    Sell,
}

impl Side {
    fn as_str(&self) -> &'static str {
        match self {
            Side::Buy => "BUY",
            Side::Sell => "SELL",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OrderState {
    PendingAdd { arrive_us: i64 },
    Live,
    PendingCancel { cancel_arrive_us: i64 },
}

#[derive(Debug, Clone)]
struct PaperOrder {
    id: u64,
    outcome: Outcome,
    side: Side,
    price_c: i32,
    price: f64,
    orig_qty: f64,
    remaining_qty: f64,
    qty_ahead: f64,
    state: OrderState,
    decision_us: i64,
    send_us: i64,
    arrive_us: i64,
    shadow_order_id: Option<String>,
    slot_key: String,
}

#[derive(Debug, Clone)]
struct PendingTaker {
    id: u64,
    outcome: Outcome,
    side: Side,
    qty: f64,
    exec_at_us: i64,
    reason: String,
}

#[derive(Debug, Clone, Serialize)]
struct FillRecord {
    ts_ms: i64,
    round_slug: String,
    order_id: u64,
    outcome: String,
    side: String,
    is_maker: bool,
    price: f64,
    qty: f64,
    fee_usd: f64,
    queue_wait_ms: f64,
    inv_up: f64,
    inv_dn: f64,
    cash_usd: f64,
    round_pnl_usd: f64,
    reason: String,
}

#[derive(Debug, Clone, Serialize)]
struct OrderEventLog {
    ts_ms: i64,
    round_slug: String,
    order_id: u64,
    event: String,
    outcome: String,
    side: String,
    price: f64,
    qty: f64,
    decision_us: i64,
    send_us: i64,
    ack_us: i64,
    book_seen_us: i64,
    shadow_rtt_ms: f64,
    winner_path: String,
    note: String,
}

fn level_size_at(levels: &[BookLevel; 5], price_c: i32) -> Option<f64> {
    for lv in levels {
        if lv.price > 0.0 && lv.size > 0.0 && price_to_cents(lv.price) == price_c {
            return Some(lv.size);
        }
    }
    None
}

fn init_queue_ahead(book: &PredictBook, outcome: Outcome, side: Side, price_c: i32) -> Result<f64, &'static str> {
    let buy_yes = outcome == Outcome::Up;
    let bids = book.outcome_bids(buy_yes);
    let asks = book.outcome_asks(buy_yes);
    let best_bid_c = if bids[0].price > 0.0 { price_to_cents(bids[0].price) } else { 0 };
    let best_ask_c = if asks[0].price > 0.0 { price_to_cents(asks[0].price) } else { 100 };

    match side {
        Side::Buy => {
            if price_c >= best_ask_c {
                return Err("post_only_cross_ask");
            }
            if price_c > best_bid_c {
                return Ok(0.0);
            }
            if let Some(sz) = level_size_at(&bids, price_c) {
                Ok(sz)
            } else {
                let top_sum: f64 = bids.iter().map(|l| l.size).sum();
                Ok((top_sum * 0.5).max(25.0))
            }
        }
        Side::Sell => {
            if price_c <= best_bid_c {
                return Err("post_only_cross_bid");
            }
            if price_c < best_ask_c {
                return Ok(0.0);
            }
            if let Some(sz) = level_size_at(&asks, price_c) {
                Ok(sz)
            } else {
                let top_sum: f64 = asks.iter().map(|l| l.size).sum();
                Ok((top_sum * 0.5).max(25.0))
            }
        }
    }
}

struct RoundAccount {
    round_slug: String,
    started_capital_usd: f64,
    cash_usd: f64,
    up_shares: f64,
    dn_shares: f64,
    split_done: bool,
    exited_30s: bool,
    unhedged_since_ms: Option<i64>,
    unhedged_avg_up_mid: f64,
    last_fill_ms: i64,
    last_round_up_mid: f64,
    maker_fills: u32,
    taker_fills: u32,
    post_only_rejects: u32,
    volume_usd: f64,
    fees_usd: f64,
    orders_placed: u32,
    orders_cancelled: u32,
    toxic_cancels: u32,
    stop_loss_hedges: u32,
    place_lat: LatencyTracker,
    cancel_lat: LatencyTracker,
    order_logs: Vec<OrderEventLog>,
    fill_logs: Vec<FillRecord>,
}

impl RoundAccount {
    fn new(slug: String) -> Self {
        let start_cap = VIRTUAL_SPLIT_USD + 2.0 * VIRTUAL_BUY_BUDGET_PER_SIDE; // $12.30
        Self {
            round_slug: slug,
            started_capital_usd: start_cap,
            cash_usd: start_cap,
            up_shares: 0.0,
            dn_shares: 0.0,
            split_done: false,
            exited_30s: false,
            unhedged_since_ms: None,
            unhedged_avg_up_mid: 0.5,
            last_fill_ms: 0,
            last_round_up_mid: 0.5,
            maker_fills: 0,
            taker_fills: 0,
            post_only_rejects: 0,
            volume_usd: 0.0,
            fees_usd: 0.0,
            orders_placed: 0,
            orders_cancelled: 0,
            toxic_cancels: 0,
            stop_loss_hedges: 0,
            place_lat: LatencyTracker::default(),
            cancel_lat: LatencyTracker::default(),
            order_logs: Vec::new(),
            fill_logs: Vec::new(),
        }
    }

    fn do_virtual_split(&mut self) {
        if !self.split_done {
            self.cash_usd -= VIRTUAL_SPLIT_USD;
            self.up_shares += VIRTUAL_SPLIT_USD;
            self.dn_shares += VIRTUAL_SPLIT_USD;
            self.split_done = true;
        }
    }

    /// Replenish balanced inventory if both sides depleted and cash is sufficient (instant no-op).
    fn do_replenish_split(&mut self) {
        if self.cash_usd >= VIRTUAL_SPLIT_USD + 2.0 {
            self.cash_usd -= VIRTUAL_SPLIT_USD;
            self.up_shares += VIRTUAL_SPLIT_USD;
            self.dn_shares += VIRTUAL_SPLIT_USD;
        }
    }

    /// Merge any extra pairs above 6.0 shares back into $1.00 cash (instant no-op).
    fn recycle_excess_pairs(&mut self) {
        let excess = (self.up_shares - VIRTUAL_SPLIT_USD)
            .min(self.dn_shares - VIRTUAL_SPLIT_USD)
            .floor();
        if excess >= 1.0 {
            self.up_shares -= excess;
            self.dn_shares -= excess;
            self.cash_usd += excess;
        }
    }

    /// Merge all remaining pairs at 30s exit back into $1.00 cash (instant no-op).
    fn merge_all_pairs(&mut self) {
        let pairs = self.up_shares.min(self.dn_shares);
        if pairs > 1e-6 {
            self.up_shares -= pairs;
            self.dn_shares -= pairs;
            self.cash_usd += pairs;
        }
    }

    fn net_unhedged(&self) -> f64 {
        self.up_shares - self.dn_shares
    }

    fn mark_to_market_pnl(&self, up_mid: f64) -> f64 {
        let pairs = self.up_shares.min(self.dn_shares);
        let extra_up = (self.up_shares - pairs).max(0.0);
        let extra_dn = (self.dn_shares - pairs).max(0.0);
        let eq = self.cash_usd + pairs * 1.0 + extra_up * up_mid + extra_dn * (1.0 - up_mid);
        eq - self.started_capital_usd
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_fill(
        &mut self,
        order_id: u64,
        outcome: Outcome,
        side: Side,
        is_maker: bool,
        price: f64,
        qty: f64,
        fee_usd: f64,
        queue_wait_ms: f64,
        up_mid: f64,
        reason: String,
    ) -> Option<FillRecord> {
        if qty <= 1e-6 || price <= 0.0 {
            return None;
        }
        let fee_per_sh = (fee_usd / qty).max(0.0);

        // HARD EXCHANGE ACCOUNTING GUARD:
        // - SELL can NEVER sell more shares than currently owned (prevents phantom cash!)
        // - BUY  can NEVER spend more USDT than currently held (prevents negative cash!)
        let actual_qty = match (outcome, side) {
            (Outcome::Up, Side::Sell) => qty.min(self.up_shares.max(0.0)),
            (Outcome::Down, Side::Sell) => qty.min(self.dn_shares.max(0.0)),
            (_, Side::Buy) => {
                let unit_cost = (price + fee_per_sh).max(1e-6);
                let max_afford = (self.cash_usd.max(0.0)) / unit_cost;
                qty.min(max_afford)
            }
        };
        if actual_qty <= 1e-4 {
            return None;
        }
        let actual_fee = fee_per_sh * actual_qty;
        let notional = price * actual_qty;

        let old_net = self.net_unhedged();
        match (outcome, side) {
            (Outcome::Up, Side::Buy) => {
                self.cash_usd = (self.cash_usd - (notional + actual_fee)).max(0.0);
                self.up_shares += actual_qty;
            }
            (Outcome::Up, Side::Sell) => {
                self.cash_usd += notional - actual_fee;
                self.up_shares = (self.up_shares - actual_qty).max(0.0);
            }
            (Outcome::Down, Side::Buy) => {
                self.cash_usd = (self.cash_usd - (notional + actual_fee)).max(0.0);
                self.dn_shares += actual_qty;
            }
            (Outcome::Down, Side::Sell) => {
                self.cash_usd += notional - actual_fee;
                self.dn_shares = (self.dn_shares - actual_qty).max(0.0);
            }
        }
        if self.up_shares < -1e-6 || self.dn_shares < -1e-6 || self.cash_usd < -1e-6 {
            warn!(
                up = self.up_shares,
                dn = self.dn_shares,
                cash = self.cash_usd,
                "ACCOUNTING INVARIANT BREACH"
            );
        }
        self.volume_usd += notional;
        self.fees_usd += actual_fee;
        if is_maker {
            self.maker_fills += 1;
        } else {
            self.taker_fills += 1;
        }

        self.recycle_excess_pairs();

        let now_m = now_ms();
        self.last_fill_ms = now_m;
        let new_net = self.net_unhedged();
        let fill_up_equiv = match outcome {
            Outcome::Up => price,
            Outcome::Down => (1.0 - price).clamp(0.01, 0.99),
        };

        // True volume-weighted cost-basis tracking on net unhedged exposure
        if new_net.abs() < 0.5 {
            self.unhedged_since_ms = None;
            self.unhedged_avg_up_mid = up_mid;
        } else if old_net.abs() < 0.5 || (old_net.signum() != new_net.signum()) {
            self.unhedged_since_ms = Some(now_m);
            self.unhedged_avg_up_mid = fill_up_equiv;
        } else if new_net.abs() > old_net.abs() {
            let old_abs = old_net.abs();
            let added = new_net.abs() - old_abs;
            self.unhedged_avg_up_mid =
                (old_abs * self.unhedged_avg_up_mid + added * fill_up_equiv) / new_net.abs();
        }

        let pnl = r4(self.mark_to_market_pnl(up_mid));
        let rec = FillRecord {
            ts_ms: now_m,
            round_slug: self.round_slug.clone(),
            order_id,
            outcome: outcome.as_str().to_string(),
            side: side.as_str().to_string(),
            is_maker,
            price: r2(price),
            qty: r2(actual_qty),
            fee_usd: r4(actual_fee),
            queue_wait_ms: r2(queue_wait_ms),
            inv_up: r2(self.up_shares),
            inv_dn: r2(self.dn_shares),
            cash_usd: r4(self.cash_usd),
            round_pnl_usd: pnl,
            reason,
        };
        self.fill_logs.push(rec.clone());
        Some(rec)
    }
}

/// Write per-market JSON + CSV logs to disk (off the hot path via spawn_blocking).
fn write_market_logs(
    log_dir: PathBuf,
    slug: String,
    summary_val: Value,
    orders: Vec<OrderEventLog>,
    fills: Vec<FillRecord>,
) {
    let dir = log_dir.join(&slug);
    if let Err(e) = fs::create_dir_all(&dir) {
        warn!("Failed to create log dir {:?}: {}", dir, e);
        return;
    }
    let _ = fs::write(
        dir.join("summary.json"),
        serde_json::to_string_pretty(&summary_val).unwrap_or_default(),
    );

    if let Ok(mut f) = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(dir.join("orders.csv"))
    {
        let _ = writeln!(f, "ts_ms,round_slug,order_id,event,outcome,side,price,qty,decision_us,send_us,ack_us,book_seen_us,shadow_rtt_ms,winner_path,note");
        for o in orders {
            let _ = writeln!(
                f,
                "{},{},{},{},{},{},{:.2},{:.2},{},{},{},{},{:.2},{},{}",
                o.ts_ms, o.round_slug, o.order_id, o.event, o.outcome, o.side, o.price, o.qty,
                o.decision_us, o.send_us, o.ack_us, o.book_seen_us, o.shadow_rtt_ms, o.winner_path, o.note
            );
        }
    }

    if let Ok(mut f) = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(dir.join("fills.csv"))
    {
        let _ = writeln!(f, "ts_ms,round_slug,order_id,outcome,side,is_maker,price,qty,fee_usd,queue_wait_ms,inv_up,inv_dn,cash_usd,round_pnl_usd,reason");
        for fl in fills {
            let _ = writeln!(
                f,
                "{},{},{},{},{},{},{:.2},{:.2},{:.4},{:.2},{:.2},{:.2},{:.4},{:.4},{}",
                fl.ts_ms, fl.round_slug, fl.order_id, fl.outcome, fl.side, fl.is_maker, fl.price, fl.qty,
                fl.fee_usd, fl.queue_wait_ms, fl.inv_up, fl.inv_dn, fl.cash_usd, fl.round_pnl_usd, fl.reason
            );
        }
    }
}

/// Build book-aware ladder targets for one (Outcome, Side):
/// - Strictly clamped against live book bid/ask so POST_ONLY never crosses.
/// - Strictly bounded by `max_shares` AND `available_buy_usd` across all levels.
/// - Auto-merges levels whenever a level's notional would be < $1.05.
#[allow(clippy::too_many_arguments)]
fn build_ladder_targets(
    outcome: Outcome,
    side: Side,
    fair_px: f64,
    book_best_bid_c: i32,
    book_best_ask_c: i32,
    extra_widen_c: i32,
    skew_c: i32,
    max_shares: f64,
    available_buy_usd: f64,
    aggressive_unwind: bool,
) -> Vec<(String, i32, f64)> {
    let mut out = Vec::new();
    let fair_c = price_to_cents(fair_px).clamp(3, 97);

    match side {
        Side::Sell => {
            if max_shares < 1.0 {
                return out;
            }
            let min_sell_c = (book_best_bid_c + 1).clamp(2, 99);
            let base_offsets = if aggressive_unwind {
                [0, 1, 2]
            } else {
                [
                    (1 + extra_widen_c + skew_c).max(1),
                    (2 + extra_widen_c + skew_c).max(2),
                    (3 + extra_widen_c + skew_c).max(3),
                ]
            };
            let first_c = if aggressive_unwind {
                book_best_ask_c.max(min_sell_c).clamp(2, 99)
            } else {
                (fair_c + base_offsets[0]).max(min_sell_c).clamp(2, 99)
            };
            let p0 = cents_to_price(first_c);
            let num_levels = if (max_shares / 3.0).floor() * p0 >= MIN_ORDER_NOTIONAL {
                3
            } else if (max_shares / 2.0).floor() * p0 >= MIN_ORDER_NOTIONAL {
                2
            } else if max_shares.floor() * p0 >= MIN_ORDER_NOTIONAL {
                1
            } else {
                0
            };
            if num_levels == 0 {
                return out;
            }
            let total_sh = max_shares.floor();
            let per_lvl = (total_sh / (num_levels as f64)).floor().max(1.0);
            let mut prev_pc: Option<i32> = None;
            for i in 0..num_levels {
                let raw_pc = if aggressive_unwind {
                    first_c + (i as i32)
                } else {
                    (fair_c + base_offsets[i]).max(min_sell_c)
                };
                let mut pc = raw_pc.clamp(2, 99);
                if let Some(p_prev) = prev_pc {
                    if pc <= p_prev {
                        pc = (p_prev + 1).min(99);
                    }
                }
                if prev_pc == Some(pc) {
                    continue;
                }
                let qty = if i == num_levels - 1 {
                    (total_sh - per_lvl * (i as f64)).floor().max(1.0)
                } else {
                    per_lvl
                };
                if qty * cents_to_price(pc) >= MIN_ORDER_NOTIONAL {
                    prev_pc = Some(pc);
                    out.push((format!("{}_SELL_{}", outcome.as_str(), i), pc, qty));
                }
            }
        }
        Side::Buy => {
            let mut rem_sh = max_shares.floor();
            let mut rem_usd = available_buy_usd;
            if rem_sh < 1.0 || rem_usd < MIN_ORDER_NOTIONAL {
                return out;
            }
            let max_buy_c = (book_best_ask_c - 1).clamp(1, 98);
            let base_offsets = if aggressive_unwind {
                [0, 1, 2]
            } else {
                [
                    (1 + extra_widen_c - skew_c).max(1),
                    (2 + extra_widen_c - skew_c).max(2),
                    (3 + extra_widen_c - skew_c).max(3),
                ]
            };
            let first_c = if aggressive_unwind {
                book_best_bid_c.min(max_buy_c).clamp(1, 98)
            } else {
                (fair_c - base_offsets[0]).min(max_buy_c).clamp(1, 98)
            };
            let num_levels = if rem_usd >= 3.0 * MIN_ORDER_NOTIONAL && rem_sh >= 3.0 {
                3
            } else if rem_usd >= 2.0 * MIN_ORDER_NOTIONAL && rem_sh >= 2.0 {
                2
            } else {
                1
            };
            let usd_per = rem_usd / (num_levels as f64);
            let mut prev_pc: Option<i32> = None;
            for i in 0..num_levels {
                if rem_sh < 1.0 || rem_usd < MIN_ORDER_NOTIONAL {
                    break;
                }
                let raw_pc = if aggressive_unwind {
                    first_c - (i as i32)
                } else {
                    (fair_c - base_offsets[i]).min(max_buy_c)
                };
                let mut pc = raw_pc.clamp(1, 98);
                if let Some(p_prev) = prev_pc {
                    if pc >= p_prev {
                        pc = (p_prev - 1).max(1);
                    }
                }
                if prev_pc == Some(pc) {
                    continue;
                }
                let px = cents_to_price(pc);
                let lvl_usd = usd_per.min(rem_usd);
                let min_sh_for_notional = (MIN_ORDER_NOTIONAL / px).ceil();
                let target_sh = (lvl_usd / px).floor().max(min_sh_for_notional);
                let qty = target_sh.min(rem_sh);
                let cost = qty * px;
                if qty >= 1.0 && cost >= MIN_ORDER_NOTIONAL && cost <= rem_usd + 0.05 {
                    rem_sh -= qty;
                    rem_usd = (rem_usd - cost).max(0.0);
                    prev_pc = Some(pc);
                    out.push((format!("{}_BUY_{}", outcome.as_str(), i), pc, qty));
                }
            }
        }
    }
    out
}

/// Immediately remove/clamp any resting SELL orders whose backing shares no longer exist.
/// Mimics real exchange share locking so two SELL orders can never oversell the same shares.
fn prune_unbacked_sells(
    orders: &mut HashMap<u64, PaperOrder>,
    up_shares: f64,
    dn_shares: f64,
    shadow_exec: &Arc<HedgedShadowExec>,
) {
    let mut drop_ids = Vec::new();
    for (pid, ord) in orders.iter_mut() {
        if ord.side != Side::Sell {
            continue;
        }
        let avail = match ord.outcome {
            Outcome::Up => up_shares,
            Outcome::Down => dn_shares,
        };
        if avail < 0.01 {
            drop_ids.push(*pid);
        } else if ord.remaining_qty > avail {
            ord.remaining_qty = avail;
        }
    }
    let mut sids = Vec::new();
    for pid in drop_ids {
        if let Some(mut ord) = orders.remove(&pid) {
            if let Some(sid) = ord.shadow_order_id.take() {
                sids.push(sid);
            }
        }
    }
    if !sids.is_empty() {
        let se = shadow_exec.clone();
        tokio::spawn(async move {
            let _ = se.cancel_shadow_hedged(&sids, now_us(), 17.0).await;
        });
    }
}

/// Immediate event-driven cancel helper for exposed directional orders (0ms polling delay).
#[allow(clippy::too_many_arguments)]
fn cancel_exposed_orders(
    orders: &mut HashMap<u64, PaperOrder>,
    cancel_up_bullish: bool,
    cancel_up_bearish: bool,
    ts_u: i64,
    est_c_us: i64,
    shadow_exec: &Arc<HedgedShadowExec>,
    cb_tx: &mpsc::Sender<ExecCallback>,
    fb_ms: f64,
    round: &mut Option<RoundAccount>,
    is_toxic: bool,
) -> usize {
    let mut cancel_pids = Vec::new();
    let mut shadow_ids = Vec::new();
    for (pid, ord) in orders.iter_mut() {
        if matches!(ord.state, OrderState::PendingCancel { .. }) {
            continue;
        }
        let is_up_bullish = (ord.outcome == Outcome::Up && ord.side == Side::Buy)
            || (ord.outcome == Outcome::Down && ord.side == Side::Sell);
        let is_up_bearish = (ord.outcome == Outcome::Up && ord.side == Side::Sell)
            || (ord.outcome == Outcome::Down && ord.side == Side::Buy);
        if (cancel_up_bullish && is_up_bullish) || (cancel_up_bearish && is_up_bearish) {
            ord.state = OrderState::PendingCancel {
                cancel_arrive_us: ts_u + est_c_us,
            };
            cancel_pids.push(*pid);
            if let Some(sid) = ord.shadow_order_id.take() {
                shadow_ids.push(sid);
            }
        }
    }
    let cnt = cancel_pids.len();
    if cnt > 0 {
        if let Some(ref mut r) = round {
            if is_toxic {
                r.toxic_cancels += 1;
            }
            r.orders_cancelled += cnt as u32;
        }
        let se = shadow_exec.clone();
        let cb = cb_tx.clone();
        tokio::spawn(async move {
            let res = se.cancel_shadow_hedged(&shadow_ids, ts_u, fb_ms).await;
            let _ = cb
                .send(ExecCallback::ShadowCancelled {
                    paper_order_ids: cancel_pids,
                    res,
                })
                .await;
        });
    }
    cnt
}

/// Background Bybit/OKX perp 500ms velocity feed (same as V7).
fn spawn_venue_feed(venue: &'static str) -> watch::Receiver<f64> {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;
    let (tx, rx) = watch::channel(0.0f64);
    tokio::spawn(async move {
        loop {
            let (url, sub) = if venue == "bybit" {
                (
                    "wss://stream.bybit.com/v5/public/linear",
                    r#"{"op":"subscribe","args":["orderbook.1.BTCUSDT"]}"#,
                )
            } else {
                (
                    "wss://ws.okx.com:8443/ws/v5/public",
                    r#"{"op":"subscribe","args":[{"channel":"bbo-tbt","instId":"BTC-USDT-SWAP"}]}"#,
                )
            };
            if let Ok((mut ws, _)) = tokio_tungstenite::connect_async(url).await {
                let _ = ws.send(Message::Text(sub.to_string())).await;
                let mut hist: VecDeque<(i64, f64)> = VecDeque::with_capacity(256);
                let (mut bid, mut ask) = (0.0f64, 0.0f64);
                while let Some(Ok(msg)) = ws.next().await {
                    let Message::Text(t) = msg else { continue };
                    let Ok(v) = serde_json::from_str::<Value>(&t) else { continue };
                    let px = |x: Option<&Value>| -> Option<f64> {
                        x?.as_array()?.first()?.as_array()?.first()?.as_str()?.parse::<f64>().ok()
                    };
                    if venue == "bybit" {
                        if let Some(d) = v.get("data") {
                            if let Some(b) = px(d.get("b")) { bid = b; }
                            if let Some(a) = px(d.get("a")) { ask = a; }
                        }
                    } else if let Some(d) = v.get("data").and_then(|d| d.get(0)) {
                        if let Some(b) = px(d.get("bids")) { bid = b; }
                        if let Some(a) = px(d.get("asks")) { ask = a; }
                    }
                    if bid > 1000.0 && ask > 1000.0 {
                        let now = now_ms();
                        let mid = 0.5 * (bid + ask);
                        hist.push_back((now, mid));
                        while hist.front().map(|(t0, _)| now - *t0 > 2_000).unwrap_or(false) {
                            hist.pop_front();
                        }
                        if let Some(p) = hist.iter().rev().find(|(t0, _)| now - *t0 >= 500).map(|(_, m)| *m) {
                            let _ = tx.send(((mid - p) / p) * 10_000.0);
                        }
                    }
                }
            }
            let _ = tx.send(0.0);
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    });
    rx
}

// Async channel messages back from shadow exec tasks to main loop
enum ExecCallback {
    ShadowPlaced {
        paper_order_id: u64,
        res: ShadowPlaceResult,
    },
    ShadowCancelled {
        paper_order_ids: Vec<u64>,
        res: ShadowCancelResult,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    tracing_subscriber::fmt()
        .with_env_filter("mm_paper_bot=info,live_bot::feeds=warn,live_bot::predict_api=warn")
        .init();

    let log_dir = PathBuf::from(
        std::env::var("MM_PAPER_LOG_DIR").unwrap_or_else(|_| "/opt/mm_paper_bot/logs".to_string()),
    );
    let max_open_shadows: usize = std::env::var("SHADOW_MAX_OPEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let shadow_enabled: bool = std::env::var("SHADOW_ENABLED")
        .map(|s| s != "0" && s.to_lowercase() != "false")
        .unwrap_or(true);

    info!(
        log_dir = %log_dir.display(),
        max_open_shadows,
        shadow_enabled,
        "Starting MM Paper Bot v2 (V7 38f + Isolated H1 Cancel / H2 Place + Real Match Poller + Maker-First Unwind)"
    );

    let neon = NeonPaperClient::new(secrets::DATABASE_URL)?;
    neon.ensure_schema().await?;
    let (mut cum_pnl_usd, mut total_rounds_done) = neon.load_cumulative_stats().await;
    info!(cum_pnl_usd, total_rounds_done, "Restored cumulative paper MM stats from Neon");

    // Auth Predict API for real hedged shadow orders (independent of virtual paper capital)
    let signer = WalletSigner::from_hex(secrets::SIGNER_PRIVATE_KEY, secrets::PREDICT_ACCOUNT_ADDRESS)?;
    let (api, jwt_rx) = PredictApiClient::new(signer.clone())?;
    let jwt = api.login_jwt().await?;
    let shadow_exec = Arc::new(
        HedgedShadowExec::new(signer, &jwt, api.api_key(), max_open_shadows, shadow_enabled).await?,
    );

    // Feeds + Real Match Poller
    let (tx, mut rx) = mpsc::channel::<FeedEvent>(2048);
    let (mid_tx, mid_rx) = watch::channel::<Option<u64>>(None);
    let (spot_tx, spot_rx) = watch::channel::<f64>(0.0);
    let (match_tx, mut match_rx) = mpsc::channel::<RealMakerMatch>(1024);
    tokio::spawn(run_binance_feed(false, tx.clone()));
    tokio::spawn(run_binance_feed(true, tx.clone()));
    tokio::spawn(run_market_discovery(tx.clone(), mid_tx, spot_rx));
    tokio::spawn(run_predict_ws(tx.clone(), mid_rx.clone(), jwt_rx));
    spawn_matches_poller(api.api_key().to_string(), mid_rx, match_tx);
    let bybit_rx = spawn_venue_feed("bybit");
    let okx_rx = spawn_venue_feed("okx");

    let (cb_tx, mut cb_rx) = mpsc::channel::<ExecCallback>(512);

    // Market & V7 pricer state
    let mut latest_spot = 0.0f64;
    let mut latest_perp = 0.0f64;
    let mut latest_spot_obi5 = 0.0f64;
    let mut latest_perp_obi5 = 0.0f64;
    let mut spot_agg_1s: VecDeque<(i64, f64)> = VecDeque::with_capacity(256);
    let mut perp_agg_1s: VecDeque<(i64, f64, f64)> = VecDeque::with_capacity(256);
    let mut spot_hist: VecDeque<(i64, f64)> = VecDeque::with_capacity(200);
    let mut perp_hist: VecDeque<(i64, f64)> = VecDeque::with_capacity(200);
    let mut last_btc_move_ms: i64 = 0;

    let mut active_market: Option<LiveMarketMeta> = None;
    let mut latest_book: Option<PredictBook> = None;
    let mut prev_book: Option<PredictBook> = None;

    let mut sigma_iv = 0.50f64;
    let mut sigma_eff = 0.50f64;
    let mut iv_window: VecDeque<f64> = VecDeque::with_capacity(6);
    let mut rv_sq_window: VecDeque<f64> = VecDeque::with_capacity(32);
    let mut basis_ema: Option<f64> = None;
    let mut calm_anchor: Option<CalmAnchor> = None;
    let mut prev_scan_spot: Option<f64> = None;
    let mut prev_scan_perp: Option<f64> = None;
    let mut perp_scan_hist: VecDeque<f64> = VecDeque::with_capacity(8);
    let mut prev_scan_mid: Option<f64> = None;
    let mut prev_prev_scan_mid: Option<f64> = None;
    let mut prev_scan_spread_c = 1.0f64;
    let mut last_scored_err_c = 0.0f64;
    let mut ema_abs_err_5s = 0.8f64;
    let mut last_base_pred = 0.5f64;
    let mut last_v7_nudge = 0.0f64;

    // Live V7 outputs
    let mut fair_up = 0.5f64;
    let mut risk_score = 0.0f64;
    let mut risk_flag = false;
    let mut surge_prob = 0.0f64;
    let mut surge_flag = false;
    let mut regime = "WAITING".to_string();

    // Paper engine state
    let mut next_order_id: u64 = 1;
    let mut orders: HashMap<u64, PaperOrder> = HashMap::new();
    let mut pending_takers: VecDeque<PendingTaker> = VecDeque::new();
    let mut round: Option<RoundAccount> = None;
    let mut total_maker_fills: u32 = 0;
    let mut total_taker_fills: u32 = 0;
    let mut global_place_lat = LatencyTracker::default();
    let mut global_cancel_lat = LatencyTracker::default();
    let mut recent_fills_db: Vec<FillRecord> = Vec::new();
    let mut last_requote_ms: i64 = 0;
    let mut spike_pause_until_ms: i64 = 0;
    let started_ts_ms = now_ms();

    let mut v7_tick = tokio::time::interval(Duration::from_secs(1));
    let mut engine_tick = tokio::time::interval(Duration::from_millis(10));
    let mut sync_tick = tokio::time::interval(Duration::from_secs(2));
    let mut warm_tick = tokio::time::interval(Duration::from_millis(3500));

    #[cfg(unix)]
    let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                info!("SIGINT received — cleaning up all shadow orders...");
                shadow_exec.cancel_all_shadows().await;
                break;
            }
            _ = async {
                #[cfg(unix)]
                { sigterm.recv().await; }
                #[cfg(not(unix))]
                { futures_util::future::pending::<()>().await; }
            } => {
                info!("SIGTERM received — cleaning up all shadow orders...");
                shadow_exec.cancel_all_shadows().await;
                break;
            }

            // Shadow order async callbacks (updates real arrival/cancel timestamps!)
            Some(cb) = cb_rx.recv() => {
                match cb {
                    ExecCallback::ShadowPlaced { paper_order_id, res } => {
                        if res.real_measured {
                            global_place_lat.record(res.rtt_ms, &res.winner_path);
                            if let Some(ref mut r) = round {
                                r.place_lat.record(res.rtt_ms, &res.winner_path);
                            }
                        }
                        if let Some(ord) = orders.get_mut(&paper_order_id) {
                            ord.send_us = res.send_us;
                            ord.arrive_us = res.ack_us;
                            ord.shadow_order_id = res.order_id.clone();
                            if let OrderState::PendingAdd { ref mut arrive_us } = ord.state {
                                *arrive_us = res.ack_us;
                            }
                            if let Some(ref mut r) = round {
                                r.order_logs.push(OrderEventLog {
                                    ts_ms: now_ms(),
                                    round_slug: r.round_slug.clone(),
                                    order_id: paper_order_id,
                                    event: "PLACE_ACK".into(),
                                    outcome: ord.outcome.as_str().into(),
                                    side: ord.side.as_str().into(),
                                    price: ord.price,
                                    qty: ord.orig_qty,
                                    decision_us: res.decision_us,
                                    send_us: res.send_us,
                                    ack_us: res.ack_us,
                                    book_seen_us: latest_book.as_ref().map(|b| b.recv_us).unwrap_or(0),
                                    shadow_rtt_ms: r2(res.rtt_ms),
                                    winner_path: res.winner_path,
                                    note: res.err_reason.unwrap_or_default(),
                                });
                            }
                        } else if let Some(oid) = res.order_id {
                            let se = shadow_exec.clone();
                            tokio::spawn(async move {
                                let _ = se.cancel_shadow_hedged(&[oid], now_us(), 17.0).await;
                            });
                        }
                    }
                    ExecCallback::ShadowCancelled { paper_order_ids, res } => {
                        if res.real_measured {
                            global_cancel_lat.record(res.rtt_ms, &res.winner_path);
                            if let Some(ref mut r) = round {
                                r.cancel_lat.record(res.rtt_ms, &res.winner_path);
                            }
                        }
                        for pid in paper_order_ids {
                            if let Some(ord) = orders.get_mut(&pid) {
                                if let OrderState::PendingCancel { ref mut cancel_arrive_us } = ord.state {
                                    *cancel_arrive_us = res.ack_us;
                                }
                                if let Some(ref mut r) = round {
                                    r.order_logs.push(OrderEventLog {
                                        ts_ms: now_ms(),
                                        round_slug: r.round_slug.clone(),
                                        order_id: pid,
                                        event: "CANCEL_ACK".into(),
                                        outcome: ord.outcome.as_str().into(),
                                        side: ord.side.as_str().into(),
                                        price: ord.price,
                                        qty: ord.remaining_qty,
                                        decision_us: res.decision_us,
                                        send_us: res.send_us,
                                        ack_us: res.ack_us,
                                        book_seen_us: latest_book.as_ref().map(|b| b.recv_us).unwrap_or(0),
                                        shadow_rtt_ms: r2(res.rtt_ms),
                                        winner_path: res.winner_path.clone(),
                                        note: String::new(),
                                    });
                                }
                            }
                        }
                    }
                }
            }

            // Real Exchange Matched Trades (`/v1/orders/matches`) -> Queue-Aware Maker Fills!
            Some(mm) = match_rx.recv() => {
                let Some(ref m) = active_market else { continue; };
                if mm.market_id != m.market_id || mm.shares <= 1e-6 {
                    continue;
                }
                let up_mid = latest_book
                    .as_ref()
                    .filter(|b| b.yes_bid() > 0.0 && b.yes_ask() > 0.0)
                    .map(|b| 0.5 * (b.yes_bid() + b.yes_ask()))
                    .unwrap_or(fair_up);

                let mut fills_to_apply: Vec<(u64, f64, bool)> = Vec::new();
                for (pid, ord) in orders.iter_mut() {
                    if !matches!(ord.state, OrderState::Live | OrderState::PendingCancel { .. }) {
                        continue;
                    }
                    // Poller runs every 450ms; require order arrived at least 450ms before poll recv
                    // so matches executed prior to ord.arrive_us cannot falsely fill a newly arrived order.
                    if mm.recv_us < ord.arrive_us + 450_000 {
                        continue;
                    }
                    let ord_is_up_sell = (ord.outcome == Outcome::Up && ord.side == Side::Sell)
                        || (ord.outcome == Outcome::Down && ord.side == Side::Buy);
                    if ord_is_up_sell != mm.maker_is_up_sell {
                        continue;
                    }
                    let ord_up_c = if ord.outcome == Outcome::Up {
                        ord.price_c
                    } else {
                        100 - ord.price_c
                    };
                    let through = if ord_is_up_sell {
                        mm.up_price_c > ord_up_c
                    } else {
                        mm.up_price_c < ord_up_c
                    };
                    let at_price = mm.up_price_c == ord_up_c;

                    if through {
                        ord.qty_ahead = 0.0;
                        let fq = ord.remaining_qty.min(mm.shares);
                        if fq > 1e-6 {
                            ord.remaining_qty -= fq;
                            fills_to_apply.push((*pid, fq, ord.remaining_qty <= 1e-6));
                        }
                    } else if at_price {
                        if mm.shares <= ord.qty_ahead {
                            ord.qty_ahead -= mm.shares;
                        } else {
                            let overflow = mm.shares - ord.qty_ahead;
                            ord.qty_ahead = 0.0;
                            let fq = ord.remaining_qty.min(overflow);
                            if fq > 1e-6 {
                                ord.remaining_qty -= fq;
                                fills_to_apply.push((*pid, fq, ord.remaining_qty <= 1e-6));
                            }
                        }
                    }
                }

                if let Some(ref mut r) = round {
                    for (pid, fq, full_done) in fills_to_apply {
                        if let Some(ord) = orders.get(&pid).cloned() {
                            let wait_ms = ((mm.recv_us - ord.arrive_us).max(0) as f64) / 1000.0;
                            if let Some(rec) = r.apply_fill(
                                pid,
                                ord.outcome,
                                ord.side,
                                true,
                                ord.price,
                                fq,
                                0.0,
                                wait_ms,
                                up_mid,
                                if full_done {
                                    "real_match_full".into()
                                } else {
                                    "real_match_partial".into()
                                },
                            ) {
                                total_maker_fills += 1;
                                recent_fills_db.push(rec);
                            }
                            if full_done {
                                orders.remove(&pid);
                                if let Some(sid) = ord.shadow_order_id {
                                    let se = shadow_exec.clone();
                                    tokio::spawn(async move {
                                        let _ = se.cancel_shadow_hedged(&[sid], now_us(), 17.0).await;
                                    });
                                }
                            }
                        }
                    }
                    prune_unbacked_sells(&mut orders, r.up_shares, r.dn_shares, &shadow_exec);
                }
            }

            // Live market feeds (hot path — event-driven 0ms toxic cancels!)
            Some(ev) = rx.recv() => {
                let ts_m = now_ms();
                let ts_u = now_us();
                match ev {
                    FeedEvent::BinanceSpotTick(t) => {
                        let m_px = t.mid();
                        if m_px > 1000.0 {
                            latest_spot = m_px;
                            let _ = spot_tx.send(m_px);
                            spot_hist.push_back((ts_m, m_px));
                            while spot_hist.front().map(|(t0, _)| ts_m - *t0 > 2_000).unwrap_or(false) {
                                spot_hist.pop_front();
                            }
                            if let Some(ref m) = active_market {
                                let rem_f = ((m.expiry_ts_ms - ts_m) as f64 / 1000.0).clamp(0.0, 300.0);
                                fair_up = compute_live_fair_up(
                                    latest_spot, latest_perp, m.strike_price, rem_f, sigma_eff,
                                    basis_ema, &calm_anchor, last_v7_nudge, fair_up,
                                );
                            }
                            let d500 = delta_bps(&spot_hist, ts_m, 500, m_px);
                            if d500.abs() >= 0.40 {
                                last_btc_move_ms = ts_m;
                                if !orders.is_empty() && ts_m >= spike_pause_until_ms {
                                    spike_pause_until_ms = ts_m + SPIKE_COOLDOWN_MS;
                                    regime = "RED_SPOT_SPIKE".into();
                                    let est_c_us = (global_cancel_lat.p50_or(17.0) * 1000.0) as i64;
                                    cancel_exposed_orders(
                                        &mut orders,
                                        d500 < 0.0,
                                        d500 > 0.0,
                                        ts_u,
                                        est_c_us,
                                        &shadow_exec,
                                        &cb_tx,
                                        global_cancel_lat.p50_or(17.0),
                                        &mut round,
                                        true,
                                    );
                                }
                            }
                        }
                    }
                    FeedEvent::BinancePerpTick(t) => {
                        let m_px = t.mid();
                        if m_px > 1000.0 {
                            latest_perp = m_px;
                            perp_hist.push_back((ts_m, m_px));
                            while perp_hist.front().map(|(t0, _)| ts_m - *t0 > 2_000).unwrap_or(false) {
                                perp_hist.pop_front();
                            }
                            if let Some(ref m) = active_market {
                                let rem_f = ((m.expiry_ts_ms - ts_m) as f64 / 1000.0).clamp(0.0, 300.0);
                                fair_up = compute_live_fair_up(
                                    latest_spot, latest_perp, m.strike_price, rem_f, sigma_eff,
                                    basis_ema, &calm_anchor, last_v7_nudge, fair_up,
                                );
                            }
                            let d500 = delta_bps(&perp_hist, ts_m, 500, m_px);
                            if d500.abs() >= 0.55 {
                                last_btc_move_ms = ts_m;
                                if !orders.is_empty() && ts_m >= spike_pause_until_ms {
                                    spike_pause_until_ms = ts_m + SPIKE_COOLDOWN_MS;
                                    regime = "RED_PERP_SPIKE".into();
                                    let est_c_us = (global_cancel_lat.p50_or(17.0) * 1000.0) as i64;
                                    cancel_exposed_orders(
                                        &mut orders,
                                        d500 < 0.0,
                                        d500 > 0.0,
                                        ts_u,
                                        est_c_us,
                                        &shadow_exec,
                                        &cb_tx,
                                        global_cancel_lat.p50_or(17.0),
                                        &mut round,
                                        true,
                                    );
                                }
                            }
                        }
                    }
                    FeedEvent::BinanceSpotDepth5(d) => latest_spot_obi5 = d.imbalance().clamp(-1.0, 1.0),
                    FeedEvent::BinancePerpDepth5(d) => latest_perp_obi5 = d.imbalance().clamp(-1.0, 1.0),
                    FeedEvent::BinanceSpotAgg(a) => {
                        let s = if a.is_buyer_initiated { a.notional_usd } else { -a.notional_usd };
                        spot_agg_1s.push_back((ts_m, s));
                        while spot_agg_1s.front().map(|(t0, _)| ts_m - *t0 > 1_000).unwrap_or(false) {
                            spot_agg_1s.pop_front();
                        }
                    }
                    FeedEvent::BinancePerpAgg(a) => {
                        let s = if a.is_buyer_initiated { a.notional_usd } else { -a.notional_usd };
                        perp_agg_1s.push_back((ts_m, s, a.notional_usd));
                        while perp_agg_1s.front().map(|(t0, _, _)| ts_m - *t0 > 1_000).unwrap_or(false) {
                            perp_agg_1s.pop_front();
                        }
                        let cvd_1s: f64 = perp_agg_1s.iter().map(|(_, v, _)| *v).sum();
                        if cvd_1s.abs() >= 200_000.0 && !orders.is_empty() && ts_m >= spike_pause_until_ms {
                            spike_pause_until_ms = ts_m + SPIKE_COOLDOWN_MS;
                            regime = "RED_CVD_BURST".into();
                            let est_c_us = (global_cancel_lat.p50_or(17.0) * 1000.0) as i64;
                            cancel_exposed_orders(
                                &mut orders,
                                cvd_1s < 0.0,
                                cvd_1s > 0.0,
                                ts_u,
                                est_c_us,
                                &shadow_exec,
                                &cb_tx,
                                global_cancel_lat.p50_or(17.0),
                                &mut round,
                                true,
                            );
                        }
                    }
                    FeedEvent::PredictMarket(meta) => {
                        if let Some(prev_r) = round.take() {
                            if prev_r.round_slug != meta.round_slug && prev_r.split_done {
                                let mut r_done = prev_r;
                                r_done.merge_all_pairs();
                                let final_pnl = r4(r_done.mark_to_market_pnl(r_done.last_round_up_mid));
                                cum_pnl_usd = r4(cum_pnl_usd + final_pnl);
                                total_rounds_done += 1;

                                let p_stats = r_done.place_lat.summary();
                                let c_stats = r_done.cancel_lat.summary();
                                let sum_val = json!({
                                    "round_slug": r_done.round_slug,
                                    "ended_ts_ms": now_ms(),
                                    "maker_fills": r_done.maker_fills,
                                    "taker_fills": r_done.taker_fills,
                                    "post_only_rejects": r_done.post_only_rejects,
                                    "orders_placed": r_done.orders_placed,
                                    "orders_cancelled": r_done.orders_cancelled,
                                    "toxic_cancels": r_done.toxic_cancels,
                                    "stop_loss_hedges": r_done.stop_loss_hedges,
                                    "volume_usd": r2(r_done.volume_usd),
                                    "fees_usd": r4(r_done.fees_usd),
                                    "realized_pnl_usd": final_pnl,
                                    "cum_pnl_usd": cum_pnl_usd,
                                    "inv_up_end": r2(r_done.up_shares),
                                    "inv_dn_end": r2(r_done.dn_shares),
                                    "place_latency": p_stats,
                                    "cancel_latency": c_stats,
                                });

                                info!(
                                    slug = %r_done.round_slug,
                                    pnl = final_pnl,
                                    cum_pnl = cum_pnl_usd,
                                    maker_fills = r_done.maker_fills,
                                    taker_fills = r_done.taker_fills,
                                    "Completed paper MM round"
                                );

                                let ld = log_dir.clone();
                                let slug_c = r_done.round_slug.clone();
                                let sum_c = sum_val.clone();
                                let ol = r_done.order_logs;
                                let fl = r_done.fill_logs;
                                tokio::task::spawn_blocking(move || {
                                    write_market_logs(ld, slug_c, sum_c, ol, fl);
                                });

                                let neon_c = neon.clone();
                                let slug_db = r_done.round_slug.clone();
                                let mf = r_done.maker_fills as i32;
                                let tf = r_done.taker_fills as i32;
                                let vol = r2(r_done.volume_usd);
                                let fees = r4(r_done.fees_usd);
                                let rej = r_done.post_only_rejects as i32;
                                let cum_c = cum_pnl_usd;
                                tokio::spawn(async move {
                                    let _ = neon_c.exec(
                                        r#"
                                        INSERT INTO mm_paper_rounds (
                                            ended_ts_ms, round_slug, maker_fills, taker_fills, volume_usd, fees_usd,
                                            realized_pnl_usd, cum_pnl_usd, place_p50_ms, place_p95_ms, cancel_p50_ms, cancel_p95_ms,
                                            post_only_rejects, summary_json
                                        ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14::jsonb)
                                        ON CONFLICT (round_slug) DO UPDATE SET
                                            ended_ts_ms = EXCLUDED.ended_ts_ms,
                                            realized_pnl_usd = EXCLUDED.realized_pnl_usd,
                                            cum_pnl_usd = EXCLUDED.cum_pnl_usd,
                                            summary_json = EXCLUDED.summary_json;
                                        "#,
                                        vec![
                                            json!(now_ms()), json!(slug_db), json!(mf), json!(tf),
                                            json!(vol), json!(fees), json!(final_pnl), json!(cum_c),
                                            json!(p_stats.p50_ms), json!(p_stats.p95_ms),
                                            json!(c_stats.p50_ms), json!(c_stats.p95_ms),
                                            json!(rej), json!(sum_val.to_string()),
                                        ],
                                    ).await;
                                });
                            }
                        }

                        orders.clear();
                        pending_takers.clear();
                        let se = shadow_exec.clone();
                        tokio::spawn(async move { se.cancel_all_shadows().await; });

                        info!(slug = %meta.round_slug, strike = meta.strike_price, "Switched paper MM to new 5m market");
                        round = Some(RoundAccount::new(meta.round_slug.clone()));
                        active_market = Some(meta);
                        latest_book = None;
                        prev_book = None;
                        calm_anchor = None;
                        prev_scan_spot = None;
                        prev_scan_perp = None;
                        perp_scan_hist.clear();
                        rv_sq_window.clear();
                        prev_scan_mid = None;
                        prev_prev_scan_mid = None;
                        last_scored_err_c = 0.0;
                        ema_abs_err_5s = 0.8;
                        last_v7_nudge = 0.0;
                    }
                    FeedEvent::PredictBook(book) => {
                        let Some(ref m) = active_market else { continue; };
                        if book.market_id != m.market_id {
                            continue;
                        }
                        let up_mid = if book.yes_bid() > 0.0 && book.yes_ask() > 0.0 {
                            0.5 * (book.yes_bid() + book.yes_ask())
                        } else {
                            fair_up
                        };
                        if let Some(ref mut r) = round {
                            r.last_round_up_mid = up_mid;
                        }

                        // Event-driven book wall-collapse check (>70% top wall drop + matching perp lean)
                        if let Some(ref pb) = prev_book {
                            if !orders.is_empty() && ts_m >= spike_pause_until_ms {
                                let d_perp_500 = delta_bps(
                                    &perp_hist,
                                    ts_m,
                                    500,
                                    if latest_perp > 1000.0 { latest_perp } else { latest_spot },
                                );
                                let est_c_us = (global_cancel_lat.p50_or(17.0) * 1000.0) as i64;
                                // Ask wall vanished while perp leans up -> pull up_bearish
                                if pb.yes_asks[0].size > 50.0 && d_perp_500 >= 0.25 {
                                    let prev_c = price_to_cents(pb.yes_asks[0].price);
                                    let cur_sz = level_size_at(&book.yes_asks, prev_c).unwrap_or(0.0);
                                    if cur_sz < pb.yes_asks[0].size * 0.30 {
                                        spike_pause_until_ms = ts_m + SPIKE_COOLDOWN_MS;
                                        regime = "RED_WALL_SWEEP".into();
                                        cancel_exposed_orders(
                                            &mut orders, false, true, ts_u, est_c_us,
                                            &shadow_exec, &cb_tx, global_cancel_lat.p50_or(17.0),
                                            &mut round, true,
                                        );
                                    }
                                }
                                // Bid wall vanished while perp leans down -> pull up_bullish
                                if pb.yes_bids[0].size > 50.0 && d_perp_500 <= -0.25 {
                                    let prev_c = price_to_cents(pb.yes_bids[0].price);
                                    let cur_sz = level_size_at(&book.yes_bids, prev_c).unwrap_or(0.0);
                                    if cur_sz < pb.yes_bids[0].size * 0.30 {
                                        spike_pause_until_ms = ts_m + SPIKE_COOLDOWN_MS;
                                        regime = "RED_WALL_SWEEP".into();
                                        cancel_exposed_orders(
                                            &mut orders, true, false, ts_u, est_c_us,
                                            &shadow_exec, &cb_tx, global_cancel_lat.p50_or(17.0),
                                            &mut round, true,
                                        );
                                    }
                                }
                            }
                        }

                        // Queue-aware book update:
                        // 1) Never fill on touch alone!
                        // 2) Strict cross clears queue & fills.
                        // 3) Resting book size drops reduce qty_ahead conservatively (0.35 * drop).
                        // 4) If resting level vanished completely without strict cross, qty_ahead -> 0.0 (front of queue, still NO fill on touch alone).
                        let mut filled_ids = Vec::new();
                        for (pid, ord) in orders.iter_mut() {
                            if !matches!(ord.state, OrderState::Live | OrderState::PendingCancel { .. }) {
                                continue;
                            }
                            let buy_yes = ord.outcome == Outcome::Up;
                            let bids = book.outcome_bids(buy_yes);
                            let asks = book.outcome_asks(buy_yes);
                            let best_bid_c = if bids[0].price > 0.0 { price_to_cents(bids[0].price) } else { 0 };
                            let best_ask_c = if asks[0].price > 0.0 { price_to_cents(asks[0].price) } else { 100 };

                            let strict_cross = match ord.side {
                                Side::Buy => best_ask_c < ord.price_c,
                                Side::Sell => best_bid_c > ord.price_c,
                            };

                            if strict_cross {
                                ord.qty_ahead = 0.0;
                                filled_ids.push((*pid, ord.remaining_qty, "book_strict_cross".to_string()));
                            } else if let Some(ref pb) = prev_book {
                                let cur_lv = match ord.side {
                                    Side::Buy => level_size_at(&bids, ord.price_c),
                                    Side::Sell => level_size_at(&asks, ord.price_c),
                                };
                                let prev_lv = match ord.side {
                                    Side::Buy => level_size_at(&pb.outcome_bids(buy_yes), ord.price_c),
                                    Side::Sell => level_size_at(&pb.outcome_asks(buy_yes), ord.price_c),
                                };
                                if let (Some(cur_sz), Some(prev_sz)) = (cur_lv, prev_lv) {
                                    if cur_sz < prev_sz {
                                        let drop = prev_sz - cur_sz;
                                        ord.qty_ahead = (ord.qty_ahead - 0.35 * drop).max(0.0).min(cur_sz);
                                    }
                                }
                            }
                        }

                        if let Some(ref mut r) = round {
                            for (pid, qty, reason) in filled_ids {
                                if let Some(ord) = orders.remove(&pid) {
                                    let wait_ms = ((ts_u - ord.arrive_us).max(0) as f64) / 1000.0;
                                    if let Some(rec) = r.apply_fill(
                                        pid, ord.outcome, ord.side, true, ord.price, qty, 0.0, wait_ms, up_mid, reason,
                                    ) {
                                        total_maker_fills += 1;
                                        recent_fills_db.push(rec);
                                    }
                                    if let Some(sid) = ord.shadow_order_id {
                                        let se = shadow_exec.clone();
                                        tokio::spawn(async move {
                                            let _ = se.cancel_shadow_hedged(&[sid], now_us(), 17.0).await;
                                        });
                                    }
                                }
                            }
                            prune_unbacked_sells(&mut orders, r.up_shares, r.dn_shares, &shadow_exec);
                        }

                        prev_book = latest_book.replace(book);
                    }
                    _ => {}
                }
            }

            // 1-second V7 (38f GBDT + Pure-Anchor BS) valuation & feature tick
            _ = v7_tick.tick() => {
                let ts = now_ms();
                let Some(ref m) = active_market else { continue; };
                let Some(ref book) = latest_book else { continue; };
                if latest_spot <= 1000.0 || m.strike_price <= 1000.0 {
                    continue;
                }
                let perp = if latest_perp > 1000.0 { latest_perp } else { latest_spot };
                let ub = book.yes_bid();
                let ua = book.yes_ask();
                if ub <= 0.005 || ua >= 0.995 || ua <= ub {
                    continue;
                }
                let book_mid = 0.5 * (ub + ua);
                let spread = (ua - ub).max(0.01);
                let rem_sec_f = ((m.expiry_ts_ms - ts) as f64 / 1000.0).clamp(0.0, 300.0);
                if rem_sec_f <= 1.0 {
                    continue;
                }

                if let Some(ps) = prev_scan_spot {
                    if ps > 1000.0 {
                        let lr = (latest_spot / ps).ln();
                        rv_sq_window.push_back(lr * lr);
                        while rv_sq_window.len() > 30 {
                            rv_sq_window.pop_front();
                        }
                    }
                }
                let rv_ann = if rv_sq_window.len() >= 5 {
                    let mean_sq = rv_sq_window.iter().sum::<f64>() / rv_sq_window.len() as f64;
                    (mean_sq * SEC_PER_YEAR).sqrt().clamp(0.25, 2.00)
                } else {
                    sigma_iv
                };
                sigma_eff = sigma_iv.max(0.85 * rv_ann).clamp(0.25, 2.00);

                let cur_basis = perp - latest_spot;
                let b_prev = basis_ema.unwrap_or(cur_basis);
                let s_eff_now = 0.25 * latest_spot + 0.75 * (perp - b_prev);
                let d_spot_500 = delta_bps(&spot_hist, ts, 500, latest_spot);
                let d_perp_500 = delta_bps(&perp_hist, ts, 500, perp);
                let d_perp_1s = delta_bps(&perp_hist, ts, 1000, perp);

                let prev_scored_err_c = last_scored_err_c;
                let cur_err_c = ((last_base_pred - book_mid) * 100.0).clamp(-8.0, 8.0);
                last_scored_err_c = cur_err_c;
                ema_abs_err_5s = 0.75 * ema_abs_err_5s + 0.25 * cur_err_c.abs().min(8.0);

                let sigma_bs = (sigma_eff * 0.85).clamp(0.25, 2.00);
                let p_bs_now = bs_exact(s_eff_now, m.strike_price, rem_sec_f, sigma_bs);
                if let Some(ref anc) = calm_anchor {
                    let p_bs_anc = bs_exact(anc.s_eff, m.strike_price, anc.rem_sec, sigma_bs);
                    let mut d_bs = p_bs_now - p_bs_anc;
                    let big_th = 0.025;
                    if d_bs.abs() > big_th {
                        d_bs = d_bs.signum() * (big_th + 0.90 * (d_bs.abs() - big_th));
                    }
                    d_bs = d_bs.clamp(-0.080, 0.080);
                    let base_pred = (anc.mid + d_bs).clamp(0.015, 0.985);
                    last_base_pred = base_pred;

                    let d_spot_1s_bps = prev_scan_spot
                        .map(|ps| (((latest_spot - ps) / latest_spot) * 10_000.0).clamp(-15.0, 15.0))
                        .unwrap_or(0.0);
                    let d_perp_1s_bps = prev_scan_perp
                        .map(|pp| (((perp - pp) / latest_spot) * 10_000.0).clamp(-15.0, 15.0))
                        .unwrap_or(0.0);
                    let d_perp_3s_bps = if perp_scan_hist.len() >= 3 {
                        let p3 = perp_scan_hist[perp_scan_hist.len() - 3];
                        (((perp - p3) / latest_spot) * 10_000.0).clamp(-25.0, 25.0)
                    } else {
                        d_perp_1s_bps
                    };
                    let d_perp_5s_bps = if perp_scan_hist.len() >= 5 {
                        let p5 = perp_scan_hist[perp_scan_hist.len() - 5];
                        (((perp - p5) / latest_spot) * 10_000.0).clamp(-35.0, 35.0)
                    } else {
                        d_perp_3s_bps
                    };
                    let (mut lo_p, mut hi_p) = (perp, perp);
                    for &hp in perp_scan_hist.iter().rev().take(5) {
                        if hp < lo_p { lo_p = hp; }
                        if hp > hi_p { hi_p = hp; }
                    }
                    let perp_range_5s_bp = (((hi_p - lo_p) / latest_spot) * 10_000.0).clamp(0.0, 40.0);
                    let dist_bp = (((latest_spot - m.strike_price) / m.strike_price) * 10_000.0).clamp(-50.0, 50.0);
                    let basis_usd = (perp - latest_spot).clamp(-60.0, 60.0);
                    let prev_mid_val = prev_scan_mid.unwrap_or(book_mid);
                    let prev_mid_delta_c = match (prev_scan_mid, prev_prev_scan_mid) {
                        (Some(pm), Some(ppm)) => ((pm - ppm) * 100.0).clamp(-15.0, 15.0),
                        _ => 0.0,
                    };
                    let pred_delta_c = ((base_pred - prev_mid_val) * 100.0).clamp(-15.0, 15.0);
                    let shield_paused = rem_sec_f < 20.0 || d_perp_1s.abs() > 2.5;
                    let gamma = base_pred * (1.0 - base_pred);
                    let inv_sqrt_rem = 1.0 / rem_sec_f.max(4.0).sqrt();
                    let bs_sens = ((gamma * inv_sqrt_rem) / sigma_iv.max(0.2)).clamp(0.0, 0.35);

                    while spot_agg_1s.front().map(|(t0, _)| ts - *t0 > 1_000).unwrap_or(false) {
                        spot_agg_1s.pop_front();
                    }
                    while perp_agg_1s.front().map(|(t0, _, _)| ts - *t0 > 1_000).unwrap_or(false) {
                        perp_agg_1s.pop_front();
                    }
                    let bybit_d500 = *bybit_rx.borrow();
                    let okx_d500 = *okx_rx.borrow();
                    let xvenue_lead = 0.5 * (bybit_d500 + okx_d500) - d_perp_500;
                    let venue_agree = [d_perp_500, bybit_d500, okx_d500]
                        .iter()
                        .filter(|v| v.abs() >= 0.5)
                        .fold((0i32, 0i32), |(p, n), v| if *v > 0.0 { (p + 1, n) } else { (p, n + 1) });
                    let venue_agree = venue_agree.0.max(venue_agree.1);
                    let bn_spot_cvd_1s: f64 = spot_agg_1s.iter().map(|(_, s)| *s).sum();
                    let bn_perp_cvd_1s: f64 = perp_agg_1s.iter().map(|(_, s, _)| *s).sum();
                    let bn_perp_vol_1s: f64 = perp_agg_1s.iter().map(|(_, _, v)| *v).sum();

                    let gbdt_feats: [f64; 42] = [
                        base_pred - 0.5, gamma, sigma_eff, inv_sqrt_rem, dist_bp, basis_usd,
                        d_spot_1s_bps, d_perp_1s_bps, d_perp_1s_bps - d_spot_1s_bps, d_perp_3s_bps,
                        last_scored_err_c, prev_scan_spread_c, pred_delta_c,
                        if shield_paused { 1.0 } else { 0.0 },
                        d_spot_1s_bps.abs(), d_perp_1s_bps.abs(), d_perp_3s_bps.abs(),
                        last_scored_err_c.abs(), pred_delta_c.abs(), dist_bp.abs(),
                        perp_range_5s_bp, d_perp_5s_bps, d_perp_1s_bps - d_perp_3s_bps / 3.0,
                        (d_perp_1s_bps - d_spot_1s_bps).abs(), prev_scored_err_c, ema_abs_err_5s,
                        bs_sens, prev_mid_delta_c,
                        latest_spot_obi5.clamp(-1.0, 1.0), latest_perp_obi5.clamp(-1.0, 1.0),
                        (bn_spot_cvd_1s / 100_000.0).clamp(-20.0, 20.0),
                        (bn_perp_cvd_1s / 100_000.0).clamp(-20.0, 20.0),
                        (bn_perp_vol_1s / 100_000.0).clamp(0.0, 50.0),
                        d_perp_500.clamp(-15.0, 15.0), d_spot_500.clamp(-15.0, 15.0),
                        (bn_perp_cvd_1s / 100_000.0).clamp(-20.0, 20.0).abs()
                            / (bn_perp_vol_1s / 100_000.0).clamp(0.0, 50.0).max(1e-6),
                        d_perp_500.clamp(-15.0, 15.0) * if dist_bp >= 0.0 { 1.0 } else { -1.0 },
                        ema_abs_err_5s * perp_range_5s_bp,
                        bybit_d500.clamp(-15.0, 15.0),
                        okx_d500.clamp(-15.0, 15.0),
                        xvenue_lead.clamp(-15.0, 15.0),
                        (venue_agree as f64).clamp(0.0, 3.0),
                    ];

                    if prev_scan_spot.is_some() {
                        last_v7_nudge = trained_gbdt::predict_gbdt_residual(&gbdt_feats);
                        risk_score = trained_gbdt::predict_risk_score(&gbdt_feats);
                        surge_prob = trained_gbdt::predict_surge_prob(&gbdt_feats);
                        risk_flag = risk_score >= trained_gbdt::RISK_ALARM_THRESHOLD;
                        surge_flag = surge_prob >= trained_gbdt::SURGE_PRED_THRESHOLD;
                        fair_up = (base_pred + last_v7_nudge).clamp(0.015, 0.985);
                    } else {
                        last_v7_nudge = 0.0;
                        fair_up = base_pred;
                    }
                } else {
                    fair_up = book_mid;
                }

                let is_calm = ts - last_btc_move_ms >= 900 && d_spot_500.abs() < 0.35 && d_perp_500.abs() < 0.55;
                if is_calm || calm_anchor.is_none() {
                    if let Some(iv) = implied_sigma(s_eff_now, m.strike_price, rem_sec_f, book_mid) {
                        iv_window.push_back(iv);
                        while iv_window.len() > 5 { iv_window.pop_front(); }
                        if let Some(med) = median_deque(&iv_window) {
                            sigma_iv = med.clamp(0.25, 1.80);
                        }
                    }
                    basis_ema = Some(match basis_ema {
                        Some(b) => 0.85 * b + 0.15 * cur_basis,
                        None => cur_basis,
                    });
                    calm_anchor = Some(CalmAnchor {
                        mid: book_mid,
                        s_eff: s_eff_now,
                        rem_sec: rem_sec_f,
                    });
                }

                prev_prev_scan_mid = prev_scan_mid;
                prev_scan_mid = Some(book_mid);
                prev_scan_spread_c = (spread * 100.0).clamp(1.0, 20.0);
                prev_scan_spot = Some(latest_spot);
                prev_scan_perp = Some(perp);
                perp_scan_hist.push_back(perp);
                while perp_scan_hist.len() > 6 { perp_scan_hist.pop_front(); }
            }

            // 10ms Execution / State-Transition / Quoting / Risk Loop
            _ = engine_tick.tick() => {
                let ts_u = now_us();
                let ts_m = now_ms();
                let Some(ref m) = active_market else { continue; };
                let Some(ref book) = latest_book else { continue; };
                let Some(ref mut r) = round else { continue; };

                let up_mid = if book.yes_bid() > 0.0 && book.yes_ask() > 0.0 {
                    0.5 * (book.yes_bid() + book.yes_ask())
                } else {
                    fair_up
                };

                // 1) Process PendingAdd -> Live (with POST_ONLY check & live queue init)
                //    and PendingCancel -> Removed
                let mut to_remove = Vec::new();
                for (pid, ord) in orders.iter_mut() {
                    match ord.state {
                        OrderState::PendingAdd { arrive_us } if ts_u >= arrive_us => {
                            match init_queue_ahead(book, ord.outcome, ord.side, ord.price_c) {
                                Ok(qa) => {
                                    ord.qty_ahead = qa;
                                    ord.state = OrderState::Live;
                                }
                                Err(rej_reason) => {
                                    r.post_only_rejects += 1;
                                    r.order_logs.push(OrderEventLog {
                                        ts_ms: ts_m,
                                        round_slug: r.round_slug.clone(),
                                        order_id: *pid,
                                        event: "POST_ONLY_REJECT".into(),
                                        outcome: ord.outcome.as_str().into(),
                                        side: ord.side.as_str().into(),
                                        price: ord.price,
                                        qty: ord.orig_qty,
                                        decision_us: ord.decision_us,
                                        send_us: ord.send_us,
                                        ack_us: ord.arrive_us,
                                        book_seen_us: book.recv_us,
                                        shadow_rtt_ms: 0.0,
                                        winner_path: "sim".into(),
                                        note: rej_reason.into(),
                                    });
                                    to_remove.push((*pid, ord.shadow_order_id.take()));
                                }
                            }
                        }
                        OrderState::PendingCancel { cancel_arrive_us } if ts_u >= cancel_arrive_us => {
                            to_remove.push((*pid, ord.shadow_order_id.take()));
                        }
                        _ => {}
                    }
                }
                for (pid, stray_sid) in to_remove {
                    orders.remove(&pid);
                    if let Some(sid) = stray_sid {
                        let se = shadow_exec.clone();
                        tokio::spawn(async move {
                            let _ = se.cancel_shadow_hedged(&[sid], now_us(), 17.0).await;
                        });
                    }
                }

                // 2) Execute matured PendingTaker hedges/exits (after 150ms speed bump -> walk live book!)
                while let Some(front) = pending_takers.front() {
                    if ts_u < front.exec_at_us {
                        break;
                    }
                    let tk = pending_takers.pop_front().unwrap();
                    let buy_yes = tk.outcome == Outcome::Up;
                    let levels = match tk.side {
                        Side::Buy => book.outcome_asks(buy_yes),
                        Side::Sell => book.outcome_bids(buy_yes),
                    };
                    let fee_rate = (m.fee_rate_bps as f64) / 10_000.0;
                    let mut rem = tk.qty;
                    for lv in levels {
                        if rem <= 1e-6 || lv.price <= 0.0 || lv.size <= 0.0 {
                            continue;
                        }
                        let take_q = rem.min(lv.size);
                        let fee = taker_fee_per_share(lv.price, fee_rate) * take_q;
                        if let Some(rec) = r.apply_fill(
                            tk.id, tk.outcome, tk.side, false, lv.price, take_q, fee, 150.0, up_mid, tk.reason.clone(),
                        ) {
                            total_taker_fills += 1;
                            rem -= rec.qty;
                            recent_fills_db.push(rec);
                        } else {
                            break;
                        }
                    }
                    prune_unbacked_sells(&mut orders, r.up_shares, r.dn_shares, &shadow_exec);
                }

                let rem_sec_f = ((m.expiry_ts_ms - ts_m) as f64 / 1000.0).clamp(0.0, 300.0);

                // 3) Window check: wait 15s after open (rem_sec > 285s)
                if rem_sec_f > START_QUOTE_REM_SEC {
                    regime = format!("OPEN_WAIT_{}s", (rem_sec_f - START_QUOTE_REM_SEC).ceil() as i32);
                    continue;
                }

                // Virtual $6 split on first entry into quoting window (instant no-op)
                if !r.split_done && rem_sec_f > STOP_QUOTE_REM_SEC {
                    r.do_virtual_split();
                    info!(slug = %r.round_slug, "Virtual $6 split executed -> 6 UP + 6 DOWN, cash=${:.2}", r.cash_usd);
                }

                // Auto-replenish split if both sides depleted during active window
                if r.split_done
                    && rem_sec_f > 75.0
                    && r.up_shares < 1.0
                    && r.dn_shares < 1.0
                    && orders.is_empty()
                    && pending_takers.is_empty()
                    && r.cash_usd >= VIRTUAL_SPLIT_USD + 2.0
                {
                    r.do_replenish_split();
                    info!(slug = %r.round_slug, "Replenish virtual $6 split -> 6 UP + 6 DOWN, cash=${:.2}", r.cash_usd);
                }

                // 4) Last 30s exit: cancel all resting maker orders & flatten unhedged inventory!
                if rem_sec_f <= STOP_QUOTE_REM_SEC {
                    regime = "LAST_30S_EXIT".into();
                    if !orders.is_empty() {
                        let est_c_us = (global_cancel_lat.p50_or(17.0) * 1000.0) as i64;
                        let mut cancel_pids = Vec::new();
                        let mut shadow_ids = Vec::new();
                        for (pid, ord) in orders.iter_mut() {
                            if !matches!(ord.state, OrderState::PendingCancel { .. }) {
                                ord.state = OrderState::PendingCancel { cancel_arrive_us: ts_u + est_c_us };
                                cancel_pids.push(*pid);
                                if let Some(sid) = ord.shadow_order_id.take() {
                                    shadow_ids.push(sid);
                                }
                            }
                        }
                        if !cancel_pids.is_empty() {
                            r.orders_cancelled += cancel_pids.len() as u32;
                            let se = shadow_exec.clone();
                            let cb = cb_tx.clone();
                            let fb = global_cancel_lat.p50_or(17.0);
                            tokio::spawn(async move {
                                let res = se.cancel_shadow_hedged(&shadow_ids, ts_u, fb).await;
                                let _ = cb.send(ExecCallback::ShadowCancelled { paper_order_ids: cancel_pids, res }).await;
                            });
                        }
                    }
                    if !r.exited_30s && pending_takers.is_empty() {
                        r.exited_30s = true;
                        r.merge_all_pairs();
                        let net = r.net_unhedged();
                        if net.abs() >= 0.99 {
                            let (outcome, qty) = if net > 0.0 {
                                (Outcome::Up, net.floor())
                            } else {
                                (Outcome::Down, net.abs().floor())
                            };
                            let tid = next_order_id;
                            next_order_id += 1;
                            pending_takers.push_back(PendingTaker {
                                id: tid,
                                outcome,
                                side: Side::Sell,
                                qty,
                                exec_at_us: ts_u + TAKER_SPEED_BUMP_US + ((global_place_lat.p50_or(35.0) * 500.0) as i64),
                                reason: "exit_30s_flatten".into(),
                            });
                        }
                    }
                    continue;
                }

                // 5) Smart Emergency Taker Stop-Loss (replaces blind 10s taker dump!)
                //    - True volume-weighted cost basis (`unhedged_avg_up_mid`)
                //    - Hard stop >= 4.5c after 1.2s post-fill grace, OR >= 6.5c immediate flash stop
                //    - Stale losing stop >= 45s AND underwater >= 2.0c
                let net = r.net_unhedged();
                if net.abs() >= 0.99 && pending_takers.is_empty() {
                    let adverse_c = if net > 0.0 {
                        (r.unhedged_avg_up_mid - up_mid) * 100.0
                    } else {
                        (up_mid - r.unhedged_avg_up_mid) * 100.0
                    };
                    let stuck_ms = r.unhedged_since_ms.map(|t0| ts_m - t0).unwrap_or(0);
                    let since_fill_ms = ts_m - r.last_fill_ms;
                    let trigger_flash = adverse_c >= FLASH_STOP_LOSS_CENTS;
                    let trigger_hard = adverse_c >= HARD_STOP_LOSS_CENTS && since_fill_ms >= POST_FILL_GRACE_MS;
                    let trigger_stale = stuck_ms >= STALE_LOSE_MS && adverse_c >= STALE_LOSE_CENTS;

                    if trigger_flash || trigger_hard || trigger_stale {
                        let (outcome, qty) = if net > 0.0 {
                            (Outcome::Up, net.floor())
                        } else {
                            (Outcome::Down, net.abs().floor())
                        };
                        // Cancel resting maker SELL orders on this outcome FIRST so shares are unlocked (matches live exchange!)
                        let mut unlock_sids = Vec::new();
                        let unlock_pids: Vec<u64> = orders
                            .iter()
                            .filter(|(_, o)| o.outcome == outcome && o.side == Side::Sell)
                            .map(|(pid, _)| *pid)
                            .collect();
                        for pid in unlock_pids {
                            if let Some(mut o) = orders.remove(&pid) {
                                if let Some(sid) = o.shadow_order_id.take() {
                                    unlock_sids.push(sid);
                                }
                            }
                        }
                        if !unlock_sids.is_empty() {
                            let se = shadow_exec.clone();
                            tokio::spawn(async move {
                                let _ = se.cancel_shadow_hedged(&unlock_sids, now_us(), 17.0).await;
                            });
                        }
                        let tid = next_order_id;
                        next_order_id += 1;
                        r.stop_loss_hedges += 1;
                        let reason = if trigger_flash || trigger_hard {
                            format!("stop_loss_{:.1}c", adverse_c)
                        } else {
                            format!("stale_stop_{}s_{:.1}c", stuck_ms / 1000, adverse_c)
                        };
                        pending_takers.push_back(PendingTaker {
                            id: tid,
                            outcome,
                            side: Side::Sell,
                            qty,
                            exec_at_us: ts_u + TAKER_SPEED_BUMP_US + ((global_place_lat.p50_or(35.0) * 500.0) as i64),
                            reason,
                        });
                    }
                }

                // 6) Quoting / Re-quoting Logic (fresh tick-level fair_up + book-aware clamps + Maker-First Unwind)
                if ts_m < spike_pause_until_ms || ts_m - last_requote_ms < REQUOTE_COOLDOWN_MS {
                    continue;
                }
                last_requote_ms = ts_m;

                // Refresh tick-level fair_up right before quoting
                fair_up = compute_live_fair_up(
                    latest_spot, latest_perp, m.strike_price, rem_sec_f, sigma_eff,
                    basis_ema, &calm_anchor, last_v7_nudge, up_mid,
                );

                let d_perp_500 = delta_bps(
                    &perp_hist,
                    ts_m,
                    500,
                    if latest_perp > 1000.0 { latest_perp } else { latest_spot },
                );
                let bn_perp_cvd_1s: f64 = perp_agg_1s.iter().map(|(_, s, _)| *s).sum();
                let bybit_d = *bybit_rx.borrow();
                let okx_d = *okx_rx.borrow();
                let xvenue_hot = bybit_d.abs() >= 0.70 && okx_d.abs() >= 0.70 && (bybit_d.signum() == okx_d.signum());
                let book_imb = book.depth5_imbalance(true);

                // Red regime: pause & pull all exposed quotes
                let is_red = risk_flag || surge_flag || d_perp_500.abs() >= 0.55 || bn_perp_cvd_1s.abs() >= 200_000.0 || xvenue_hot;
                if is_red {
                    regime = if risk_flag {
                        "RED_V7_RISK".into()
                    } else if surge_flag {
                        "RED_V7_SURGE".into()
                    } else {
                        "RED_FLOW".into()
                    };
                    let est_c_us = (global_cancel_lat.p50_or(17.0) * 1000.0) as i64;
                    let mut cancel_pids = Vec::new();
                    let mut shadow_ids = Vec::new();
                    for (pid, ord) in orders.iter_mut() {
                        if !matches!(ord.state, OrderState::PendingCancel { .. }) {
                            ord.state = OrderState::PendingCancel { cancel_arrive_us: ts_u + est_c_us };
                            cancel_pids.push(*pid);
                            if let Some(sid) = ord.shadow_order_id.take() {
                                shadow_ids.push(sid);
                            }
                        }
                    }
                    if !cancel_pids.is_empty() {
                        r.toxic_cancels += 1;
                        r.orders_cancelled += cancel_pids.len() as u32;
                        let se = shadow_exec.clone();
                        let cb = cb_tx.clone();
                        let fb = global_cancel_lat.p50_or(17.0);
                        tokio::spawn(async move {
                            let res = se.cancel_shadow_hedged(&shadow_ids, ts_u, fb).await;
                            let _ = cb.send(ExecCallback::ShadowCancelled { paper_order_ids: cancel_pids, res }).await;
                        });
                    }
                    continue;
                }

                // Guard: do not quote near extreme 4c / 96c pin edges
                if book.yes_bid() <= 0.04 || book.yes_ask() >= 0.96 || book.yes_ask() <= book.yes_bid() {
                    regime = "EDGE_PAUSE".into();
                    let est_c_us = (global_cancel_lat.p50_or(17.0) * 1000.0) as i64;
                    let mut cancel_pids = Vec::new();
                    let mut shadow_ids = Vec::new();
                    for (pid, ord) in orders.iter_mut() {
                        if !matches!(ord.state, OrderState::PendingCancel { .. }) {
                            ord.state = OrderState::PendingCancel { cancel_arrive_us: ts_u + est_c_us };
                            cancel_pids.push(*pid);
                            if let Some(sid) = ord.shadow_order_id.take() {
                                shadow_ids.push(sid);
                            }
                        }
                    }
                    if !cancel_pids.is_empty() {
                        r.orders_cancelled += cancel_pids.len() as u32;
                        let se = shadow_exec.clone();
                        let cb = cb_tx.clone();
                        let fb = global_cancel_lat.p50_or(17.0);
                        tokio::spawn(async move {
                            let res = se.cancel_shadow_hedged(&shadow_ids, ts_u, fb).await;
                            let _ = cb.send(ExecCallback::ShadowCancelled { paper_order_ids: cancel_pids, res }).await;
                        });
                    }
                    continue;
                }

                // Yellow regime: one-sided OBI / Predict book imbalance -> widen exposed side +2c
                let yellow_up_pressure = latest_perp_obi5 >= 0.45 || book_imb >= 0.55 || d_perp_500 >= 0.30;
                let yellow_dn_pressure = latest_perp_obi5 <= -0.45 || book_imb <= -0.55 || d_perp_500 <= -0.30;
                let (widen_up_sell, widen_up_buy, widen_dn_sell, widen_dn_buy) = if yellow_up_pressure {
                    regime = "YELLOW_UP_FLOW".into();
                    (2, 0, 0, 2)
                } else if yellow_dn_pressure {
                    regime = "YELLOW_DN_FLOW".into();
                    (0, 2, 2, 0)
                } else {
                    regime = "GREEN_CALM".into();
                    (0, 0, 0, 0)
                };

                // Maker-First Unwind mode when |net| >= 1.5 shares!
                let unwind_long_up = net >= 1.5;
                let unwind_long_dn = net <= -1.5;
                if unwind_long_up {
                    regime = "MAKER_UNWIND_UP".into();
                } else if unwind_long_dn {
                    regime = "MAKER_UNWIND_DN".into();
                }

                let up_skew_c = (-(net / 2.0).round() as i32).clamp(-3, 3);
                let dn_skew_c = -up_skew_c;

                // Shared directional risk cap (strictly pauses risk-adding quotes during unwind!)
                let up_risk_room = if unwind_long_up { 0.0 } else { (MAX_NET_UNHEDGED - net).max(0.0) };
                let dn_risk_room = if unwind_long_dn { 0.0 } else { (MAX_NET_UNHEDGED + net).max(0.0) };

                let (sell_up_sh, buy_dn_sh_cap) = if unwind_long_up {
                    // Prioritize 0%-fee maker unwind of excess UP without overshooting
                    let unwind_sh = net.ceil().max(2.0);
                    let su = r.up_shares.min(unwind_sh);
                    let bd = (unwind_sh - su).max(0.0).min(dn_risk_room);
                    (su, bd)
                } else {
                    let su = r.up_shares.min((dn_risk_room * 0.5).floor().max(if dn_risk_room >= 2.0 { 1.0 } else { 0.0 }));
                    let bd = (dn_risk_room - su).max(0.0);
                    (su, bd)
                };

                let (sell_dn_sh, buy_up_sh_cap) = if unwind_long_dn {
                    let unwind_sh = net.abs().ceil().max(2.0);
                    let sd = r.dn_shares.min(unwind_sh);
                    let bu = (unwind_sh - sd).max(0.0).min(up_risk_room);
                    (sd, bu)
                } else {
                    let sd = r.dn_shares.min((up_risk_room * 0.5).floor().max(if up_risk_room >= 2.0 { 1.0 } else { 0.0 }));
                    let bu = (up_risk_room - sd).max(0.0);
                    (sd, bu)
                };

                let buy_budget_up = VIRTUAL_BUY_BUDGET_PER_SIDE
                    .min(r.cash_usd * 0.48)
                    .min(buy_up_sh_cap * fair_up.max(0.05));
                let buy_budget_dn = VIRTUAL_BUY_BUDGET_PER_SIDE
                    .min(r.cash_usd * 0.48)
                    .min(buy_dn_sh_cap * (1.0 - fair_up).max(0.05));

                let up_bid_c = price_to_cents(book.yes_bid()).clamp(1, 98);
                let up_ask_c = price_to_cents(book.yes_ask()).clamp(2, 99);
                let dn_bid_c = (100 - up_ask_c).clamp(1, 98);
                let dn_ask_c = (100 - up_bid_c).clamp(2, 99);

                let mut desired: HashMap<String, (Outcome, Side, i32, f64)> = HashMap::new();
                for (k, pc, q) in build_ladder_targets(
                    Outcome::Up, Side::Sell, fair_up, up_bid_c, up_ask_c,
                    widen_up_sell, up_skew_c, sell_up_sh, 0.0, unwind_long_up,
                ) {
                    desired.insert(k, (Outcome::Up, Side::Sell, pc, q));
                }
                for (k, pc, q) in build_ladder_targets(
                    Outcome::Down, Side::Sell, 1.0 - fair_up, dn_bid_c, dn_ask_c,
                    widen_dn_sell, dn_skew_c, sell_dn_sh, 0.0, unwind_long_dn,
                ) {
                    desired.insert(k, (Outcome::Down, Side::Sell, pc, q));
                }
                for (k, pc, q) in build_ladder_targets(
                    Outcome::Up, Side::Buy, fair_up, up_bid_c, up_ask_c,
                    widen_up_buy, up_skew_c, buy_up_sh_cap, buy_budget_up, unwind_long_dn,
                ) {
                    desired.insert(k, (Outcome::Up, Side::Buy, pc, q));
                }
                for (k, pc, q) in build_ladder_targets(
                    Outcome::Down, Side::Buy, 1.0 - fair_up, dn_bid_c, dn_ask_c,
                    widen_dn_buy, dn_skew_c, buy_dn_sh_cap, buy_budget_dn, unwind_long_up,
                ) {
                    desired.insert(k, (Outcome::Down, Side::Buy, pc, q));
                }

                // Queue preservation: keep existing orders whose slot & price still match!
                let mut cancel_pids = Vec::new();
                let mut cancel_sids = Vec::new();
                let mut satisfied_slots = HashSet::new();
                let est_c_us = (global_cancel_lat.p50_or(17.0) * 1000.0) as i64;

                for (pid, ord) in orders.iter_mut() {
                    if matches!(ord.state, OrderState::PendingCancel { .. }) {
                        continue;
                    }
                    if let Some(&(_, _, tgt_c, _)) = desired.get(&ord.slot_key) {
                        if ord.price_c == tgt_c {
                            satisfied_slots.insert(ord.slot_key.clone());
                            continue;
                        }
                    }
                    ord.state = OrderState::PendingCancel { cancel_arrive_us: ts_u + est_c_us };
                    cancel_pids.push(*pid);
                    if let Some(sid) = ord.shadow_order_id.take() {
                        cancel_sids.push(sid);
                    }
                }

                if !cancel_pids.is_empty() {
                    r.orders_cancelled += cancel_pids.len() as u32;
                    let se = shadow_exec.clone();
                    let cb = cb_tx.clone();
                    let fb = global_cancel_lat.p50_or(17.0);
                    tokio::spawn(async move {
                        let res = se.cancel_shadow_hedged(&cancel_sids, ts_u, fb).await;
                        let _ = cb.send(ExecCallback::ShadowCancelled { paper_order_ids: cancel_pids, res }).await;
                    });
                }

                // Place new/changed slots concurrently (firing hedged IPv4+IPv6 shadow order in parallel!)
                let est_p_us = (global_place_lat.p50_or(35.0) * 1000.0) as i64;
                for (slot_key, (outcome, side, pc, qty)) in desired {
                    if satisfied_slots.contains(&slot_key) {
                        continue;
                    }
                    let pid = next_order_id;
                    next_order_id += 1;
                    let px = cents_to_price(pc);
                    orders.insert(
                        pid,
                        PaperOrder {
                            id: pid,
                            outcome,
                            side,
                            price_c: pc,
                            price: px,
                            orig_qty: qty,
                            remaining_qty: qty,
                            qty_ahead: 0.0,
                            state: OrderState::PendingAdd { arrive_us: ts_u + est_p_us },
                            decision_us: ts_u,
                            send_us: ts_u,
                            arrive_us: ts_u + est_p_us,
                            shadow_order_id: None,
                            slot_key,
                        },
                    );
                    r.orders_placed += 1;

                    let se = shadow_exec.clone();
                    let cb = cb_tx.clone();
                    let m_c = m.clone();
                    let b_c = book.clone();
                    let fb = global_place_lat.p50_or(35.0);
                    tokio::spawn(async move {
                        let res = se.place_shadow_hedged(&m_c, &b_c, ts_u, fb).await;
                        let _ = cb.send(ExecCallback::ShadowPlaced { paper_order_id: pid, res }).await;
                    });
                }
            }

            // Periodic 2s async Neon DB sync for the website dashboard (off hot path)
            _ = sync_tick.tick() => {
                let ts_m = now_ms();
                let up_mid = latest_book
                    .as_ref()
                    .filter(|b| b.yes_bid() > 0.0 && b.yes_ask() > 0.0)
                    .map(|b| 0.5 * (b.yes_bid() + b.yes_ask()))
                    .unwrap_or(fair_up);
                let rem_sec = active_market
                    .as_ref()
                    .map(|m| ((m.expiry_ts_ms - ts_m) as f64 / 1000.0).clamp(0.0, 300.0))
                    .unwrap_or(0.0);

                let open_orders_json: Vec<Value> = orders
                    .values()
                    .map(|o| json!({
                        "id": o.id,
                        "slot": o.slot_key,
                        "outcome": o.outcome.as_str(),
                        "side": o.side.as_str(),
                        "price": o.price,
                        "qty": o.remaining_qty,
                        "qty_ahead": r2(o.qty_ahead),
                        "state": match o.state {
                            OrderState::PendingAdd { .. } => "PENDING_ADD",
                            OrderState::Live => "LIVE",
                            OrderState::PendingCancel { .. } => "PENDING_CANCEL",
                        },
                        "has_shadow": o.shadow_order_id.is_some(),
                    }))
                    .collect();

                let cur_round_pnl = round.as_ref().map(|r| r4(r.mark_to_market_pnl(up_mid))).unwrap_or(0.0);
                let payload = json!({
                    "status": "RUNNING",
                    "mode": "PAPER_V7_HEDGED_V2",
                    "uptime_sec": (ts_m - started_ts_ms) / 1000,
                    "updated_ts_ms": ts_m,
                    "regime": regime,
                    "market": {
                        "slug": active_market.as_ref().map(|m| m.round_slug.clone()).unwrap_or_default(),
                        "strike": active_market.as_ref().map(|m| r2(m.strike_price)).unwrap_or(0.0),
                        "rem_sec": rem_sec.round() as i32,
                        "btc_spot": r2(latest_spot),
                        "btc_perp": r2(latest_perp),
                        "fair_up": r4(fair_up),
                        "book_up_bid": latest_book.as_ref().map(|b| r2(b.yes_bid())).unwrap_or(0.0),
                        "book_up_ask": latest_book.as_ref().map(|b| r2(b.yes_ask())).unwrap_or(0.0),
                        "risk_score": r2(risk_score),
                        "risk_flag": risk_flag,
                        "surge_prob": r4(surge_prob),
                        "surge_flag": surge_flag,
                    },
                    "inventory": {
                        "cash_usd": round.as_ref().map(|r| r4(r.cash_usd)).unwrap_or(0.0),
                        "up_shares": round.as_ref().map(|r| r2(r.up_shares)).unwrap_or(0.0),
                        "dn_shares": round.as_ref().map(|r| r2(r.dn_shares)).unwrap_or(0.0),
                        "net_unhedged": round.as_ref().map(|r| r2(r.net_unhedged())).unwrap_or(0.0),
                        "split_done": round.as_ref().map(|r| r.split_done).unwrap_or(false),
                    },
                    "pnl": {
                        "round_pnl_usd": cur_round_pnl,
                        "cum_pnl_usd": r4(cum_pnl_usd + cur_round_pnl),
                        "realized_closed_pnl_usd": r4(cum_pnl_usd),
                        "rounds_done": total_rounds_done,
                        "maker_fills": total_maker_fills,
                        "taker_fills": total_taker_fills,
                        "round_volume_usd": round.as_ref().map(|r| r2(r.volume_usd)).unwrap_or(0.0),
                        "round_fees_usd": round.as_ref().map(|r| r4(r.fees_usd)).unwrap_or(0.0),
                        "post_only_rejects": round.as_ref().map(|r| r.post_only_rejects).unwrap_or(0),
                        "toxic_cancels": round.as_ref().map(|r| r.toxic_cancels).unwrap_or(0),
                        "stop_loss_hedges": round.as_ref().map(|r| r.stop_loss_hedges).unwrap_or(0),
                    },
                    "latency": {
                        "place": global_place_lat.summary(),
                        "cancel": global_cancel_lat.summary(),
                        "shadow_enabled": shadow_enabled,
                        "max_open_shadows": max_open_shadows,
                    },
                    "open_orders": open_orders_json,
                });

                let neon_c = neon.clone();
                let fills_batch: Vec<FillRecord> = recent_fills_db.drain(..).collect();
                tokio::spawn(async move {
                    let _ = neon_c.exec(
                        r#"
                        INSERT INTO mm_paper_state (id, updated_ts_ms, payload)
                        VALUES (1, $1, $2::jsonb)
                        ON CONFLICT (id) DO UPDATE SET
                            updated_ts_ms = EXCLUDED.updated_ts_ms,
                            payload = EXCLUDED.payload;
                        "#,
                        vec![json!(ts_m), json!(payload.to_string())],
                    ).await;

                    for fl in fills_batch {
                        let _ = neon_c.exec(
                            r#"
                            INSERT INTO mm_paper_fills (
                                ts_ms, round_slug, order_id, outcome, side, is_maker,
                                price, qty, fee_usd, queue_wait_ms, inv_up, inv_dn,
                                cash_usd, round_pnl_usd, reason
                            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15);
                            "#,
                            vec![
                                json!(fl.ts_ms), json!(fl.round_slug), json!(fl.order_id as i64),
                                json!(fl.outcome), json!(fl.side), json!(fl.is_maker),
                                json!(fl.price), json!(fl.qty), json!(fl.fee_usd), json!(fl.queue_wait_ms),
                                json!(fl.inv_up), json!(fl.inv_dn), json!(fl.cash_usd),
                                json!(fl.round_pnl_usd), json!(fl.reason),
                            ],
                        ).await;
                    }
                });
            }

            // Keep all 4 isolated pools (H1 cancel v4/v6 + H2 place v4/v6) hot every 8s
            _ = warm_tick.tick() => {
                let se = shadow_exec.clone();
                tokio::spawn(async move { se.warm_ping().await; });
            }
        }
    }

    shadow_exec.cancel_all_shadows().await;
    Ok(())
}
