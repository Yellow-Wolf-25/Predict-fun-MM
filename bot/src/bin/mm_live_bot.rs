#![recursion_limit = "256"]
#![allow(deprecated)]
//! Live Market Maker Bot (`mm_live_bot`) for Predict.fun 5m BTC Up/Down Markets
//!
//! All credentials and hard safety guardrails are compiled in from `live_bot::secrets`
//! (zero `.env` files required on the VPS).
//!
//! Audited Production Architecture:
//! - 3 warm HTTP/2 connections pinned to all 3 Cloudflare IPv4 edge IPs
//!   (172.67.68.75, 104.26.15.7, 104.26.14.7) — benchmarked by TTFB, not ping.
//! - 3x IPv4 hedged batch cancels for 0ms-delay toxic flow defense (~16-19ms TTFB).
//! - Smart 2x/1x IPv4 HTTP/2 places with live RPS + RPM header tracking (40 RPS / 500 RPM cap).
//! - Automatic 401 JWT recovery & H2 client rebuild.
//! - Pre-signed EIP-712 order cache around live fair price (0ms signing on hot path).
//! - Strictly POST_ONLY maker quotes (skips 150ms taker speed bump & removal lock).
//! - 100% WebSocket fill tracking via `predictWalletEvents/{jwt}` + order tombstone map
//!   so late-settling fills after cancels are NEVER dropped.
//! - Zero cancel/place races: never places replacement orders on an (outcome, side) while a
//!   cancel on that (outcome, side) is still in flight.
//! - V8 42-feature GBDT + 4-fix Pure-Anchor BS + Binance/Bybit/OKX 5-layer toxic-flow defense
//!   (with WS keepalive pings, read timeouts, and 2s staleness decay).
//! - Tight Stop-Loss (3.0c hard / 4.5c flash / 25s stale) submitted over warm H2 with live
//!   book + fail-safe ERC-1155 balance check + state-driven anti-double-SL guard.
//! - Unconditional Choppy-Round Circuit Breaker (max 4 SLs/round OR -$1.50 round MTM loss).
//! - Serialized on-chain EOA tx mutex for split, 30s sequenced exit (cancel -> merge -> SL),
//!   and periodic background auto-redeem of resolved winning positions.
//! - Graceful SIGINT/SIGTERM shutdown that cancels all open orders + sweeps exchange.

use std::collections::{HashMap, HashSet, VecDeque};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use futures_util::future::join_all;
use primitive_types::U256;
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use reqwest::Client;
use serde_json::{json, Value};
use tokio::sync::{mpsc, watch, Mutex, RwLock};
use tracing::{error, info, warn};
use url::Url;

use live_bot::crypto::{
    compute_limit_order_amounts, compute_market_sell_ioc, ctf_address, f64_to_wei, wei_to_f64,
    MarketOrderAmounts, OrderSide, SignedPredictOrder, WalletSigner,
};
use live_bot::feeds::{run_binance_feed, run_market_discovery, run_predict_ws};
use live_bot::onchain::BnbRpc;
use live_bot::predict_api::PredictApiClient;
use live_bot::secrets;
use live_bot::types::{
    now_ms, now_us, taker_fee_per_share, BookLevel, FeedEvent, LiveMarketMeta, PredictBook,
    WalletEvent,
};

#[allow(dead_code)]
#[path = "../trained_gbdt.rs"]
mod trained_gbdt;

const SEC_PER_YEAR: f64 = 365.0 * 86_400.0;
const WEI_ONE: u128 = 1_000_000_000_000_000_000;

// Cloudflare IPv4 edge IPs for api.predict.fun (benchmarked fastest from Tokyo VPS)
const CF_IPV4_FASTEST: Ipv4Addr = Ipv4Addr::new(172, 67, 68, 75);
const CF_IPV4_SECOND: Ipv4Addr = Ipv4Addr::new(104, 26, 15, 7);
const CF_IPV4_THIRD: Ipv4Addr = Ipv4Addr::new(104, 26, 14, 7);

// Strategy & Tight Risk Constants
const START_QUOTE_REM_SEC: f64 = 285.0; // wait 15s after round open for clean anchor
const STOP_QUOTE_REM_SEC: f64 = 30.0; // cancel all & flatten 30s before expiry
const DEFAULT_SPLIT_USD: f64 = 3.00; // safe default ($3 split -> 3 UP + 3 DN); override via --split-usd up to $10
const MAX_SPLIT_USD: f64 = 10.00; // hard compile-time ceiling
const DEFAULT_BUY_BUDGET_PER_SIDE: f64 = 3.15;
const MIN_ORDER_NOTIONAL: f64 = 1.05; // Predict.fun $1.00 minimum + safety buffer
const MAX_NET_UNHEDGED_CAP: f64 = 6.0; // absolute max unhedged shares

// Pro-MM Stop-Loss & Choppy-Round Circuit Breaker (Maker-First Unwind, NO panic dumps on noise!)
const TIGHT_HARD_SL_CENTS: f64 = 8.0; // -8.0c adverse move stop-loss (after 8s grace for maker unwind)
const TIGHT_FLASH_SL_CENTS: f64 = 12.0; // -12.0c immediate flash-crash stop-loss
const TIGHT_STALE_MS: i64 = 60_000; // 60s stuck unhedged before time-stop
const TIGHT_STALE_CENTS: f64 = 4.0; // underwater >= 4.0c triggers time-stop
const POST_FILL_GRACE_MS: i64 = 8_000; // 8s grace so 0%-fee maker unwind / pair-up can fill first!
const MAX_SL_PER_ROUND: u32 = 2; // pause rest of round after 2 real SLs
const MAX_ROUND_LOSS_USD: f64 = 1.00; // unconditional round MTM loss cap
const MAX_DAILY_LOSS_USD: f64 = 10.00; // hard daily loss cap for mm_live_bot
const MM_MIN_USDT_RESERVE: f64 = 1.50; // keep $1.50 USDT reserve so $3 split + $1.15/side fits in $7.28
const SL_SLIPPAGE_BPS: u64 = 1200; // 12% max IOC slippage so fast 150ms spikes don't miss with noMarketMatch
const SL_INFLIGHT_TIMEOUT_MS: i64 = 7_500; // covers 150ms speed bump + BNB Chain 1.5-4s settlement
const POST_SL_SIDE_COOLDOWN_MS: i64 = 20_000; // 20s cooldown on the losing side after any Stop-Loss

const REQUOTE_COOLDOWN_MS: i64 = 450;
const SPIKE_COOLDOWN_MS: i64 = 450;
const MIN_RPM_FOR_2X_PLACE: u32 = 120; // reserve RPM for 3x urgent cancels
const MIN_RPS_FOR_2X_PLACE: u32 = 15; // stay safely under 40 RPS cap
const PRESIGN_EXPIRY_SAFE_SEC: u64 = 120; // discard pre-signed orders older than 120s (5m expiry)

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Outcome {
    Up,
    Down,
}

impl Outcome {
    fn as_str(&self) -> &'static str {
        match self {
            Outcome::Up => "UP",
            Outcome::Down => "DN",
        }
    }
    fn is_yes(&self) -> bool {
        matches!(self, Outcome::Up)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
    fn to_order_side(&self) -> OrderSide {
        match self {
            Side::Buy => OrderSide::Buy,
            Side::Sell => OrderSide::Sell,
        }
    }
}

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
    if z >= 0.0 {
        p
    } else {
        1.0 - p
    }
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

fn delta_bps(hist: &VecDeque<(i64, f64)>, now_ms_val: i64, lookback_ms: i64, cur: f64) -> f64 {
    let target = now_ms_val - lookback_ms;
    let base = hist
        .iter()
        .rev()
        .find(|(t, _)| *t <= target)
        .or_else(|| hist.front())
        .map(|(_, p)| *p)
        .unwrap_or(cur);
    if base <= 0.0 {
        0.0
    } else {
        ((cur - base) / base) * 10_000.0
    }
}

fn level_size_at(levels: &[BookLevel; 5], price_c: i32) -> Option<f64> {
    for lv in levels {
        if lv.price > 0.0 && lv.size > 0.0 && price_to_cents(lv.price) == price_c {
            return Some(lv.size);
        }
    }
    None
}

// ============================================================================
// Pure-Anchor BS + V8 GBDT Fair Value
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
    v8_nudge: f64,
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
        (base_pred + v8_nudge).clamp(0.015, 0.985)
    } else {
        fallback_mid
    }
}

// ============================================================================
// Pre-Signed Order Cache (0ms EIP-712 signing on hot path!)
// ============================================================================
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PreSignKey {
    market_id: u64,
    outcome: Outcome,
    side: Side,
    price_c: i32,
    qty_int: u64,
}

#[derive(Debug, Clone)]
struct PreSignedPayload {
    order_hash: String,
    body_json: String,
    created_unix_sec: u64,
}

#[derive(Default)]
struct PreSignedPool {
    map: HashMap<PreSignKey, VecDeque<PreSignedPayload>>,
}

impl PreSignedPool {
    fn clear(&mut self) {
        self.map.clear();
    }

    fn pop(&mut self, key: &PreSignKey, now_sec: u64) -> Option<PreSignedPayload> {
        let q = self.map.get_mut(key)?;
        while let Some(item) = q.pop_front() {
            if now_sec.saturating_sub(item.created_unix_sec) <= PRESIGN_EXPIRY_SAFE_SEC {
                return Some(item);
            }
        }
        None
    }

    fn count_valid(&self, key: &PreSignKey, now_sec: u64) -> usize {
        self.map
            .get(key)
            .map(|q| {
                q.iter()
                    .filter(|x| now_sec.saturating_sub(x.created_unix_sec) <= PRESIGN_EXPIRY_SAFE_SEC)
                    .count()
            })
            .unwrap_or(0)
    }

    /// Top up pre-signed orders around `fair_up_c` for common ladder sizes (runs off hot path).
    fn top_up(
        &mut self,
        signer: &WalletSigner,
        mkt: &LiveMarketMeta,
        fair_up_c: i32,
        now_sec: u64,
        max_to_sign: usize,
    ) {
        let mut signed_cnt = 0usize;
        let fair_dn_c = (100 - fair_up_c).clamp(2, 98);
        let common_qtys = [1u64, 2, 3, 4, 5, 6];

        for &(outcome, center_c) in &[(Outcome::Up, fair_up_c), (Outcome::Down, fair_dn_c)] {
            for offset in -4..=4 {
                let pc = (center_c + offset).clamp(2, 98);
                // Pre-sign both sides at offset 0 (used during unwind/skew)
                let sides: &[Side] = if offset == 0 {
                    &[Side::Sell, Side::Buy]
                } else if offset > 0 {
                    &[Side::Sell]
                } else {
                    &[Side::Buy]
                };
                for &side in sides {
                    for &qty in &common_qtys {
                        if (qty as f64) * cents_to_price(pc) < MIN_ORDER_NOTIONAL {
                            continue;
                        }
                        let key = PreSignKey {
                            market_id: mkt.market_id,
                            outcome,
                            side,
                            price_c: pc,
                            qty_int: qty,
                        };
                        if self.count_valid(&key, now_sec) >= 1 {
                            continue;
                        }
                        let raw_qty_wei = U256::from(qty) * U256::from(WEI_ONE);
                        if let Ok(amts) =
                            compute_limit_order_amounts(side.to_order_side(), pc as u64, raw_qty_wei)
                        {
                            if let Ok(signed) = signer.build_and_sign_market_order(
                                side.to_order_side(),
                                mkt.token_id(outcome.is_yes()),
                                amts.maker_amount_wei,
                                amts.taker_amount_wei,
                                mkt.fee_rate_bps,
                                mkt.is_neg_risk,
                                mkt.is_yield_bearing,
                                now_sec,
                                None,
                            ) {
                                let body_json =
                                    build_limit_order_body(&signed, amts.price_per_share_wei);
                                self.map.entry(key).or_default().push_back(PreSignedPayload {
                                    order_hash: signed.hash.to_lowercase(),
                                    body_json,
                                    created_unix_sec: now_sec,
                                });
                                signed_cnt += 1;
                                if signed_cnt >= max_to_sign {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn build_limit_order_body(signed: &SignedPredictOrder, price_wei: U256) -> String {
    json!({
        "data": {
            "pricePerShare": price_wei.to_string(),
            "strategy": "LIMIT",
            "slippageBps": "0",
            "isFillOrKill": false,
            "isPostOnly": true,
            "order": {
                "hash": signed.hash,
                "salt": signed.salt,
                "maker": signed.maker,
                "signer": signed.signer,
                "taker": signed.taker,
                "tokenId": signed.token_id,
                "makerAmount": signed.maker_amount,
                "takerAmount": signed.taker_amount,
                "expiration": signed.expiration,
                "nonce": signed.nonce,
                "feeRateBps": signed.fee_rate_bps,
                "side": signed.side,
                "signatureType": signed.signature_type,
                "signature": signed.signature,
            }
        }
    })
    .to_string()
}

fn build_market_ioc_body(signed: &SignedPredictOrder, amts: &MarketOrderAmounts) -> String {
    json!({
        "data": {
            "pricePerShare": amts.price_per_share_wei.to_string(),
            "strategy": "MARKET",
            "slippageBps": amts.slippage_bps.to_string(),
            "isFillOrKill": false,
            "isMinAmountOut": amts.is_min_amount_out,
            "order": {
                "hash": signed.hash,
                "salt": signed.salt,
                "maker": signed.maker,
                "signer": signed.signer,
                "taker": signed.taker,
                "tokenId": signed.token_id,
                "makerAmount": signed.maker_amount,
                "takerAmount": signed.taker_amount,
                "expiration": signed.expiration,
                "nonce": signed.nonce,
                "feeRateBps": signed.fee_rate_bps,
                "side": signed.side,
                "signatureType": signed.signature_type,
                "signature": signed.signature,
            }
        }
    })
    .to_string()
}

// ============================================================================
// 3x IPv4 Warm HTTP/2 Execution Engine (TTFB + Auto Rate-Limit + 401 Recovery)
// ============================================================================
#[derive(Clone)]
struct LiveFastExec {
    clients: Arc<RwLock<[Client; 3]>>,
    tags: [&'static str; 3],
    orders_url: String,
    cancel_url: String,
    warm_url: String,
    api_key: String,
    rpm_remaining: Arc<AtomicU32>,
    rps_remaining: Arc<AtomicU32>,
    rate_limited_until_ms: Arc<AtomicI64>,
    jwt_needs_refresh: Arc<AtomicBool>,
}

#[derive(Debug, Clone)]
struct PlaceAck {
    accepted: bool,
    order_id: Option<String>,
    order_hash: String,
    ttfb_ms: f64,
    full_ms: f64,
    winner_tag: &'static str,
    status: u16,
    err_msg: Option<String>,
}

#[derive(Debug, Clone)]
struct CancelAck {
    ok: bool,
    ttfb_ms: f64,
    winner_tag: &'static str,
    status: u16,
}

fn build_h2_ipv4_client(ip: Ipv4Addr, jwt: &str, api_key: &str) -> Result<Client> {
    let mut hdrs = HeaderMap::new();
    hdrs.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    if !api_key.is_empty() {
        hdrs.insert("x-api-key", HeaderValue::from_str(api_key)?);
    }
    hdrs.insert(
        AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {}", jwt))?,
    );

    Ok(Client::builder()
        .default_headers(hdrs)
        .resolve("api.predict.fun", SocketAddr::new(IpAddr::V4(ip), 443))
        .http2_adaptive_window(true)
        .http2_keep_alive_interval(Some(Duration::from_secs(10)))
        .http2_keep_alive_timeout(Duration::from_secs(5))
        .http2_keep_alive_while_idle(true)
        .pool_max_idle_per_host(2)
        .pool_idle_timeout(None)
        .tcp_nodelay(true)
        .tcp_keepalive(Duration::from_secs(10))
        .tcp_keepalive_interval(Some(Duration::from_secs(5)))
        .timeout(Duration::from_secs(5))
        .build()?)
}

fn parse_rl_bucket(val: &str, bucket: &str) -> Option<u32> {
    let needle = format!("\"{}\"", bucket);
    let idx = val.find(&needle)?;
    let sub = &val[idx..];
    let r_idx = sub.find("r=")?;
    let digits: String = sub[r_idx + 2..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<u32>().ok()
}

fn update_rate_limits(
    headers: &HeaderMap,
    rpm_ref: &AtomicU32,
    rps_ref: &AtomicU32,
) {
    if let Some(val) = headers.get("ratelimit").and_then(|v| v.to_str().ok()) {
        if let Some(rpm) = parse_rl_bucket(val, "rpm") {
            rpm_ref.store(rpm, Ordering::Relaxed);
        }
        if let Some(rps) = parse_rl_bucket(val, "rps") {
            rps_ref.store(rps, Ordering::Relaxed);
        }
    }
}

impl LiveFastExec {
    fn new(jwt: &str, api_key: &str) -> Result<Self> {
        let base = secrets::PREDICT_REST_BASE.trim_end_matches('/');
        let c0 = build_h2_ipv4_client(CF_IPV4_FASTEST, jwt, api_key)?;
        let c1 = build_h2_ipv4_client(CF_IPV4_SECOND, jwt, api_key)?;
        let c2 = build_h2_ipv4_client(CF_IPV4_THIRD, jwt, api_key)?;
        Ok(Self {
            clients: Arc::new(RwLock::new([c0, c1, c2])),
            tags: ["v4_172", "v4_15", "v4_14"],
            orders_url: format!("{}/v1/orders", base),
            cancel_url: format!("{}/v1/orders/remove", base),
            warm_url: format!("{}/v1/auth/message", base),
            api_key: api_key.to_string(),
            rpm_remaining: Arc::new(AtomicU32::new(500)),
            rps_remaining: Arc::new(AtomicU32::new(40)),
            rate_limited_until_ms: Arc::new(AtomicI64::new(0)),
            jwt_needs_refresh: Arc::new(AtomicBool::new(false)),
        })
    }

    async fn refresh_jwt_clients(&self, new_jwt: &str) -> Result<()> {
        let c0 = build_h2_ipv4_client(CF_IPV4_FASTEST, new_jwt, &self.api_key)?;
        let c1 = build_h2_ipv4_client(CF_IPV4_SECOND, new_jwt, &self.api_key)?;
        let c2 = build_h2_ipv4_client(CF_IPV4_THIRD, new_jwt, &self.api_key)?;
        {
            let mut guard = self.clients.write().await;
            *guard = [c0, c1, c2];
        }
        self.jwt_needs_refresh.store(false, Ordering::Relaxed);
        self.warm_all_and_benchmark().await;
        Ok(())
    }

    async fn warm_all_and_benchmark(&self) -> [f64; 3] {
        let cs = self.clients.read().await.clone();
        let mut ttfbs = [0.0f64; 3];
        for round in 0..3 {
            let futs = cs.iter().map(|c| {
                let url = self.warm_url.clone();
                let cl = c.clone();
                async move {
                    let t0 = Instant::now();
                    if let Ok(resp) = cl.get(&url).send().await {
                        let ttfb = t0.elapsed().as_secs_f64() * 1000.0;
                        let _ = resp.bytes().await;
                        ttfb
                    } else {
                        999.0
                    }
                }
            });
            let res = join_all(futs).await;
            if round == 2 {
                ttfbs = [res[0], res[1], res[2]];
            }
            tokio::time::sleep(Duration::from_millis(60)).await;
        }
        ttfbs
    }

    async fn warm_ping_all(&self) {
        let cs = self.clients.read().await.clone();
        let futs = cs.iter().map(|c| {
            let url = self.warm_url.clone();
            let cl = c.clone();
            async move {
                if let Ok(resp) = cl.get(&url).send().await {
                    let _ = resp.bytes().await;
                }
            }
        });
        let _ = join_all(futs).await;
    }

    fn is_paused(&self) -> bool {
        now_ms() < self.rate_limited_until_ms.load(Ordering::Relaxed)
            || self.jwt_needs_refresh.load(Ordering::Relaxed)
    }

    /// 3x IPv4 Hedged Batch Cancel (fires all 3 IPv4 H2 sockets simultaneously; returns on first 2xx TTFB).
    async fn cancel_fast_3x(&self, order_ids: &[String]) -> CancelAck {
        if order_ids.is_empty() {
            return CancelAck {
                ok: true,
                ttfb_ms: 0.0,
                winner_tag: "none",
                status: 200,
            };
        }
        let body = json!({ "data": { "ids": order_ids } }).to_string();
        let cs = self.clients.read().await.clone();
        let url = self.cancel_url.clone();
        let rpm_ref = self.rpm_remaining.clone();
        let rps_ref = self.rps_remaining.clone();
        let rl_ref = self.rate_limited_until_ms.clone();
        let jwt_ref = self.jwt_needs_refresh.clone();

        let (tx, mut rx) = mpsc::channel::<CancelAck>(3);
        for i in 0..3 {
            let cl = cs[i].clone();
            let tag = self.tags[i];
            let u = url.clone();
            let b = body.clone();
            let tx_c = tx.clone();
            let rpm_c = rpm_ref.clone();
            let rps_c = rps_ref.clone();
            let rl_c = rl_ref.clone();
            let jwt_c = jwt_ref.clone();
            tokio::spawn(async move {
                let t0 = Instant::now();
                let ack = match cl.post(&u).body(b).send().await {
                    Ok(resp) => {
                        let st = resp.status().as_u16();
                        let ttfb = t0.elapsed().as_secs_f64() * 1000.0;
                        update_rate_limits(resp.headers(), &rpm_c, &rps_c);
                        if st == 429 {
                            rl_c.store(now_ms() + 1_500, Ordering::Relaxed);
                        } else if st == 401 {
                            jwt_c.store(true, Ordering::Relaxed);
                        }
                        let _ = resp.bytes().await;
                        CancelAck {
                            ok: (200..300).contains(&st),
                            ttfb_ms: ttfb,
                            winner_tag: tag,
                            status: st,
                        }
                    }
                    Err(_) => CancelAck {
                        ok: false,
                        ttfb_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        winner_tag: tag,
                        status: 0,
                    },
                };
                let _ = tx_c.send(ack).await;
            });
        }
        drop(tx);

        let mut last = CancelAck {
            ok: false,
            ttfb_ms: 0.0,
            winner_tag: "err",
            status: 0,
        };
        while let Some(ack) = rx.recv().await {
            if ack.ok {
                return ack;
            }
            last = ack;
        }
        last
    }

    /// Smart 2x/1x IPv4 H2 Limit Place (throttles to 1x under RPS/RPM pressure or large batches).
    async fn place_limit_fast(
        &self,
        body_json: String,
        order_hash: String,
        allow_2x: bool,
    ) -> PlaceAck {
        let cs = self.clients.read().await.clone();
        let rpm = self.rpm_remaining.load(Ordering::Relaxed);
        let rps = self.rps_remaining.load(Ordering::Relaxed);
        let copies = if allow_2x && rpm >= MIN_RPM_FOR_2X_PLACE && rps >= MIN_RPS_FOR_2X_PLACE {
            2
        } else {
            1
        };
        let url = self.orders_url.clone();
        let rpm_ref = self.rpm_remaining.clone();
        let rps_ref = self.rps_remaining.clone();
        let rl_ref = self.rate_limited_until_ms.clone();
        let jwt_ref = self.jwt_needs_refresh.clone();

        let (tx, mut rx) = mpsc::channel::<PlaceAck>(copies);
        for i in 0..copies {
            let cl = cs[i].clone();
            let tag = self.tags[i];
            let u = url.clone();
            let b = body_json.clone();
            let oh = order_hash.clone();
            let tx_c = tx.clone();
            let rpm_c = rpm_ref.clone();
            let rps_c = rps_ref.clone();
            let rl_c = rl_ref.clone();
            let jwt_c = jwt_ref.clone();
            tokio::spawn(async move {
                let t0 = Instant::now();
                let ack = match cl.post(&u).body(b).send().await {
                    Ok(resp) => {
                        let st = resp.status().as_u16();
                        let ttfb = t0.elapsed().as_secs_f64() * 1000.0;
                        update_rate_limits(resp.headers(), &rpm_c, &rps_c);
                        if st == 429 {
                            rl_c.store(now_ms() + 2_000, Ordering::Relaxed);
                        } else if st == 401 {
                            jwt_c.store(true, Ordering::Relaxed);
                        }
                        let txt = resp.text().await.unwrap_or_default();
                        let full = t0.elapsed().as_secs_f64() * 1000.0;
                        if (200..300).contains(&st) {
                            let v: Value = serde_json::from_str(&txt).unwrap_or(Value::Null);
                            let oid = v
                                .pointer("/data/orderId")
                                .or_else(|| v.pointer("/data/id"))
                                .and_then(|x| x.as_str())
                                .map(|s| s.to_string());
                            PlaceAck {
                                accepted: true,
                                order_id: oid,
                                order_hash: oh,
                                ttfb_ms: ttfb,
                                full_ms: full,
                                winner_tag: tag,
                                status: st,
                                err_msg: None,
                            }
                        } else {
                            PlaceAck {
                                accepted: false,
                                order_id: None,
                                order_hash: oh,
                                ttfb_ms: ttfb,
                                full_ms: full,
                                winner_tag: tag,
                                status: st,
                                err_msg: Some(txt.chars().take(160).collect()),
                            }
                        }
                    }
                    Err(e) => PlaceAck {
                        accepted: false,
                        order_id: None,
                        order_hash: oh,
                        ttfb_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        full_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        winner_tag: tag,
                        status: 0,
                        err_msg: Some(e.to_string()),
                    },
                };
                let _ = tx_c.send(ack).await;
            });
        }
        drop(tx);

        let mut last = PlaceAck {
            accepted: false,
            order_id: None,
            order_hash,
            ttfb_ms: 0.0,
            full_ms: 0.0,
            winner_tag: "err",
            status: 0,
            err_msg: None,
        };
        while let Some(ack) = rx.recv().await {
            if ack.accepted {
                return ack;
            }
            if !ack
                .err_msg
                .as_deref()
                .unwrap_or("")
                .contains("duplicate_order")
            {
                last = ack;
            }
        }
        last
    }

    /// Warm HTTP/2 Market IOC Stop-Loss submission (zero cold TCP+TLS handshake!).
    async fn place_market_ioc_fast(&self, body_json: String, order_hash: String) -> PlaceAck {
        self.place_limit_fast(body_json, order_hash, true).await
    }
}

// ============================================================================
// Live Order & Tombstone Metadata (Never Drops Late-Settling WS Fills!)
// ============================================================================
#[derive(Debug, Clone)]
struct OrderMeta {
    market_id: u64,
    outcome: Outcome,
    side: Side,
    fallback_px: f64,
    orig_qty: f64,
    accounted_qty: f64,
    is_sl: bool,
}

#[derive(Debug, Clone)]
struct LiveOrder {
    order_hash: String,
    order_id: Option<String>,
    slot_key: String,
    outcome: Outcome,
    side: Side,
    price_c: i32,
    orig_qty: f64,
    filled_qty: f64,
    placed_ms: i64,
    pending_cancel: bool,
}

impl LiveOrder {
    fn remaining_qty(&self) -> f64 {
        (self.orig_qty - self.filled_qty).max(0.0)
    }
}

#[derive(Default)]
struct LatencyTracker {
    samples: Vec<f64>,
    v4_172_wins: usize,
    v4_15_wins: usize,
    v4_14_wins: usize,
}

impl LatencyTracker {
    fn record(&mut self, ms: f64, tag: &str) {
        if ms > 0.0 && ms < 30_000.0 {
            self.samples.push(ms);
            if self.samples.len() > 2000 {
                self.samples.remove(0);
            }
            match tag {
                "v4_172" => self.v4_172_wins += 1,
                "v4_15" => self.v4_15_wins += 1,
                "v4_14" => self.v4_14_wins += 1,
                _ => {}
            }
        }
    }

    fn summary_json(&self) -> Value {
        if self.samples.is_empty() {
            return json!({
                "n": 0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0,
                "p99_ms": 0.0, "max_ms": 0.0,
                "v4_wins": 0, "v6_wins": 0,
                "v4_172_wins": 0, "v4_15_wins": 0, "v4_14_wins": 0
            });
        }
        let mut s = self.samples.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = s.len();
        let pct = |q: f64| -> f64 {
            let idx = ((n as f64 - 1.0) * q).round() as usize;
            r2(s[idx.min(n - 1)])
        };
        let avg = s.iter().sum::<f64>() / (n as f64);
        json!({
            "n": n,
            "avg_ms": r2(avg),
            "p50_ms": pct(0.50),
            "p95_ms": pct(0.95),
            "p99_ms": pct(0.99),
            "max_ms": pct(1.0),
            "v4_wins": self.v4_172_wins + self.v4_15_wins + self.v4_14_wins,
            "v6_wins": 0,
            "v4_172_wins": self.v4_172_wins,
            "v4_15_wins": self.v4_15_wins,
            "v4_14_wins": self.v4_14_wins
        })
    }

    fn p50_p95(&self) -> (f64, f64) {
        if self.samples.is_empty() {
            return (0.0, 0.0);
        }
        let mut s = self.samples.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = s.len();
        let p50 = r2(s[((n as f64 - 1.0) * 0.50).round() as usize]);
        let p95 = r2(s[((n as f64 - 1.0) * 0.95).round() as usize]);
        (p50, p95)
    }
}

struct LiveRoundState {
    round_slug: String,
    market_id: u64,
    condition_id: String,
    is_yield_bearing: bool,
    fee_rate: f64,
    split_done: bool,
    split_usd: f64,
    start_usdt_bal: f64,
    up_shares: f64,
    dn_shares: f64,
    net_cash_delta_usd: f64,
    volume_usd: f64,
    fees_usd: f64,
    unhedged_avg_up_mid: f64,
    unhedged_since_ms: Option<i64>,
    last_fill_ms: i64,
    sl_inflight_until_ms: i64,
    sl_pending_hash: Option<String>,
    sl_cool_up_until_ms: i64,
    sl_cool_dn_until_ms: i64,
    maker_fills: u32,
    taker_fills: u32,
    sl_count: u32,
    toxic_cancels: u32,
    orders_placed: u32,
    orders_cancelled: u32,
    post_only_rejects: u32,
    chop_paused: bool,
    exited_30s: bool,
    last_up_mid: f64,
    place_lat: LatencyTracker,
    cancel_lat: LatencyTracker,
}

impl LiveRoundState {
    fn new(m: &LiveMarketMeta, start_usdt_bal: f64) -> Self {
        Self {
            round_slug: m.round_slug.clone(),
            market_id: m.market_id,
            condition_id: m.condition_id.clone(),
            is_yield_bearing: m.is_yield_bearing,
            fee_rate: (m.fee_rate_bps as f64) / 10_000.0,
            split_done: false,
            split_usd: 0.0,
            start_usdt_bal,
            up_shares: 0.0,
            dn_shares: 0.0,
            net_cash_delta_usd: 0.0,
            volume_usd: 0.0,
            fees_usd: 0.0,
            unhedged_avg_up_mid: 0.50,
            unhedged_since_ms: None,
            last_fill_ms: 0,
            sl_inflight_until_ms: 0,
            sl_pending_hash: None,
            sl_cool_up_until_ms: 0,
            sl_cool_dn_until_ms: 0,
            maker_fills: 0,
            taker_fills: 0,
            sl_count: 0,
            toxic_cancels: 0,
            orders_placed: 0,
            orders_cancelled: 0,
            post_only_rejects: 0,
            chop_paused: false,
            exited_30s: false,
            last_up_mid: 0.50,
            place_lat: LatencyTracker::default(),
            cancel_lat: LatencyTracker::default(),
        }
    }

    fn net_unhedged(&self) -> f64 {
        self.up_shares - self.dn_shares
    }

    fn mtm_pnl(&self, up_mid: f64) -> f64 {
        let up_v = self.up_shares * up_mid.clamp(0.01, 0.99);
        let dn_v = self.dn_shares * (1.0 - up_mid).clamp(0.01, 0.99);
        self.net_cash_delta_usd + up_v + dn_v
    }

    fn free_buy_usdt(&self, locked_buy_usd: f64) -> f64 {
        (self.start_usdt_bal + self.net_cash_delta_usd
            - MM_MIN_USDT_RESERVE
            - locked_buy_usd)
            .max(0.0)
    }

    fn apply_ws_fill(
        &mut self,
        outcome: Outcome,
        side: Side,
        fill_price: f64,
        fill_qty: f64,
        up_mid: f64,
        is_taker_sl: bool,
    ) {
        if fill_qty <= 0.0 || fill_price <= 0.0 {
            return;
        }
        let prev_net = self.net_unhedged();
        let fee = if is_taker_sl {
            taker_fee_per_share(fill_price, self.fee_rate) * fill_qty
        } else {
            0.0
        };
        match (outcome, side) {
            (Outcome::Up, Side::Buy) => {
                self.up_shares += fill_qty;
                self.net_cash_delta_usd -= fill_qty * fill_price + fee;
            }
            (Outcome::Up, Side::Sell) => {
                self.up_shares = (self.up_shares - fill_qty).max(0.0);
                self.net_cash_delta_usd += fill_qty * fill_price - fee;
            }
            (Outcome::Down, Side::Buy) => {
                self.dn_shares += fill_qty;
                self.net_cash_delta_usd -= fill_qty * fill_price + fee;
            }
            (Outcome::Down, Side::Sell) => {
                self.dn_shares = (self.dn_shares - fill_qty).max(0.0);
                self.net_cash_delta_usd += fill_qty * fill_price - fee;
            }
        }
        if !is_taker_sl {
            self.maker_fills += 1;
        } else {
            self.taker_fills += 1;
        }
        self.volume_usd += fill_qty * fill_price;
        self.fees_usd += fee;
        self.last_fill_ms = now_ms();

        // Update volume-weighted cost basis (aligned with >= 0.99 SL trigger!)
        let new_net = self.net_unhedged();
        let fill_up_equiv = match outcome {
            Outcome::Up => fill_price,
            Outcome::Down => (1.0 - fill_price).clamp(0.01, 0.99),
        };
        if new_net.abs() < 0.99 {
            self.unhedged_since_ms = None;
            self.unhedged_avg_up_mid = up_mid;
        } else if prev_net.abs() < 0.99 || (prev_net.signum() != new_net.signum()) {
            self.unhedged_since_ms = Some(self.last_fill_ms);
            self.unhedged_avg_up_mid = fill_up_equiv;
        } else if new_net.abs() > prev_net.abs() {
            let added = new_net.abs() - prev_net.abs();
            self.unhedged_avg_up_mid =
                (self.unhedged_avg_up_mid * prev_net.abs() + fill_up_equiv * added) / new_net.abs();
        }
    }
}

// ============================================================================
// Ladder Builder (Identical proven logic + strict $1.05 notional guard)
// ============================================================================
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
) -> Vec<(String, i32, u64)> {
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
                // Wider +/-2c, +3c, +4c base spread (fewer bad fills on tiny BTC wiggles, bigger wins!)
                [
                    (2 + extra_widen_c + skew_c).max(2),
                    (3 + extra_widen_c + skew_c).max(3),
                    (4 + extra_widen_c + skew_c).max(4),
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
            let total_sh = max_shares.floor() as u64;
            let per_lvl = (total_sh / num_levels as u64).max(1);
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
                    total_sh.saturating_sub(per_lvl * (i as u64)).max(1)
                } else {
                    per_lvl
                };
                if (qty as f64) * cents_to_price(pc) >= MIN_ORDER_NOTIONAL {
                    prev_pc = Some(pc);
                    out.push((format!("{}_SELL_{}", outcome.as_str(), i), pc, qty));
                }
            }
        }
        Side::Buy => {
            let mut rem_sh = max_shares.floor() as u64;
            let mut rem_usd = available_buy_usd;
            if rem_sh < 1 || rem_usd < MIN_ORDER_NOTIONAL {
                return out;
            }
            let max_buy_c = (book_best_ask_c - 1).clamp(1, 98);
            let base_offsets = if aggressive_unwind {
                [0, 1, 2]
            } else {
                // Wider +/-2c, -3c, -4c base spread (fewer bad fills on tiny BTC wiggles, bigger wins!)
                [
                    (2 + extra_widen_c - skew_c).max(2),
                    (3 + extra_widen_c - skew_c).max(3),
                    (4 + extra_widen_c - skew_c).max(4),
                ]
            };
            let first_c = if aggressive_unwind {
                book_best_bid_c.min(max_buy_c).clamp(1, 98)
            } else {
                (fair_c - base_offsets[0]).min(max_buy_c).clamp(1, 98)
            };
            let num_levels = if rem_usd >= 3.0 * MIN_ORDER_NOTIONAL && rem_sh >= 3 {
                3
            } else if rem_usd >= 2.0 * MIN_ORDER_NOTIONAL && rem_sh >= 2 {
                2
            } else {
                1
            };
            let usd_per = rem_usd / (num_levels as f64);
            let mut prev_pc: Option<i32> = None;
            for i in 0..num_levels {
                if rem_sh < 1 || rem_usd < MIN_ORDER_NOTIONAL {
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
                let min_sh = (MIN_ORDER_NOTIONAL / px).ceil() as u64;
                let target_sh = ((lvl_usd / px).floor() as u64).max(min_sh);
                let qty = target_sh.min(rem_sh);
                let cost = (qty as f64) * px;
                if qty >= 1 && cost >= MIN_ORDER_NOTIONAL && cost <= rem_usd + 0.05 {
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

// ============================================================================
// Bybit & OKX 500ms Velocity Feeds (With Ping, Timeout & Staleness Timestamp)
// ============================================================================
fn spawn_venue_feed(venue: &'static str) -> watch::Receiver<(i64, f64)> {
    let (tx, rx) = watch::channel((0i64, 0.0f64));
    tokio::spawn(async move {
        use futures_util::{SinkExt, StreamExt};
        use tokio_tungstenite::tungstenite::Message;
        let url = match venue {
            "bybit" => "wss://stream.bybit.com/v5/public/linear",
            _ => "wss://ws.okx.com:8443/ws/v5/public",
        };
        let mut hist: VecDeque<(i64, f64)> = VecDeque::with_capacity(64);
        loop {
            if let Ok((mut ws, _)) = tokio_tungstenite::connect_async(url).await {
                let sub = match venue {
                    "bybit" => json!({"op":"subscribe","args":["tickers.BTCUSDT"]}).to_string(),
                    _ => json!({"op":"subscribe","args":[{"channel":"tickers","instId":"BTC-USDT-SWAP"}]}).to_string(),
                };
                let _ = ws.send(Message::Text(sub.into())).await;
                let mut ping_iv = tokio::time::interval(Duration::from_secs(15));
                loop {
                    tokio::select! {
                        _ = ping_iv.tick() => {
                            let ping_msg = if venue == "bybit" {
                                Message::Text(r#"{"op":"ping"}"#.into())
                            } else {
                                Message::Text("ping".into())
                            };
                            if ws.send(ping_msg).await.is_err() {
                                break;
                            }
                        }
                        res = tokio::time::timeout(Duration::from_secs(25), ws.next()) => {
                            match res {
                                Ok(Some(Ok(Message::Text(txt)))) => {
                                    if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                                        let px_opt = if venue == "bybit" {
                                            v.pointer("/data/lastPrice")
                                                .and_then(|x| x.as_str())
                                                .and_then(|s| s.parse::<f64>().ok())
                                        } else {
                                            v.pointer("/data/0/last")
                                                .and_then(|x| x.as_str())
                                                .and_then(|s| s.parse::<f64>().ok())
                                        };
                                        if let Some(px) = px_opt {
                                            if px > 1000.0 {
                                                let t = now_ms();
                                                hist.push_back((t, px));
                                                while hist.front().map(|(t0, _)| t - *t0 > 1_200).unwrap_or(false) {
                                                    hist.pop_front();
                                                }
                                                let d500 = delta_bps(&hist, t, 500, px);
                                                let _ = tx.send((t, d500));
                                            }
                                        }
                                    }
                                }
                                Ok(Some(Ok(Message::Ping(p)))) => {
                                    let _ = ws.send(Message::Pong(p)).await;
                                }
                                Ok(Some(Ok(_))) => {}
                                _ => break, // timeout or disconnect -> reconnect
                            }
                        }
                    }
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    });
    rx
}

#[inline]
fn fresh_venue_d500(rx: &watch::Receiver<(i64, f64)>, now_m: i64) -> f64 {
    let (ts, v) = *rx.borrow();
    if now_m - ts <= 2_000 {
        v
    } else {
        0.0
    }
}

// ============================================================================
// Neon DB Async Logger (Off Hot Path)
// ============================================================================
#[derive(Clone)]
struct NeonLiveLogger {
    http: Client,
    endpoint: String,
    conn_str: String,
    enabled: bool,
}

impl NeonLiveLogger {
    fn new() -> Self {
        let conn_str = secrets::DATABASE_URL.trim().to_string();
        let enabled = conn_str.starts_with("postgres");
        let endpoint = if enabled {
            Url::parse(&conn_str)
                .ok()
                .and_then(|u| u.host_str().map(|h| format!("https://{}/sql", h)))
                .unwrap_or_default()
        } else {
            String::new()
        };
        let is_enabled = enabled && !endpoint.is_empty();
        let http = Client::builder()
            .timeout(Duration::from_secs(8))
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            http,
            endpoint,
            conn_str,
            enabled: is_enabled,
        }
    }

    async fn exec(&self, query: &str, params: Vec<Value>) {
        if !self.enabled {
            return;
        }
        let _ = self
            .http
            .post(&self.endpoint)
            .header("Neon-Connection-String", &self.conn_str)
            .header("Content-Type", "application/json")
            .json(&json!({ "query": query, "params": params }))
            .send()
            .await;
    }

    async fn is_remote_halted(&self) -> bool {
        if !self.enabled {
            return false;
        }
        let Ok(resp) = self
            .http
            .post(&self.endpoint)
            .header("Neon-Connection-String", &self.conn_str)
            .header("Content-Type", "application/json")
            .json(&json!({
                "query": "SELECT val_bigint FROM dashboard_settings WHERE key = 'mm_live_halted' LIMIT 1",
                "params": []
            }))
            .send()
            .await
        else {
            return false;
        };
        let Ok(v) = resp.json::<Value>().await else {
            return false;
        };
        match v.pointer("/rows/0/val_bigint") {
            Some(Value::Number(n)) => n.as_i64().unwrap_or(0) == 1,
            Some(Value::String(s)) => s == "1",
            _ => false,
        }
    }

    async fn ensure_tables(&self) {
        self.exec(
            r#"
            CREATE TABLE IF NOT EXISTS mm_live_state (
                id INT PRIMARY KEY,
                updated_ts_ms BIGINT NOT NULL,
                payload JSONB NOT NULL
            );
            "#,
            vec![],
        )
        .await;
        self.exec(
            r#"
            CREATE TABLE IF NOT EXISTS mm_live_fills (
                id BIGSERIAL PRIMARY KEY,
                ts_ms BIGINT NOT NULL,
                round_slug TEXT NOT NULL,
                order_id TEXT,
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
                reason TEXT
            );
            "#,
            vec![],
        )
        .await;
        self.exec(
            r#"
            CREATE TABLE IF NOT EXISTS mm_live_rounds (
                id BIGSERIAL PRIMARY KEY,
                ended_ts_ms BIGINT NOT NULL,
                round_slug TEXT UNIQUE NOT NULL,
                split_usd DOUBLE PRECISION,
                maker_fills INT,
                taker_fills INT DEFAULT 0,
                sl_count INT,
                toxic_cancels INT,
                orders_placed INT,
                orders_cancelled INT,
                post_only_rejects INT,
                chop_paused BOOLEAN,
                loss_reason TEXT DEFAULT '',
                volume_usd DOUBLE PRECISION DEFAULT 0,
                fees_usd DOUBLE PRECISION DEFAULT 0,
                realized_pnl_usd DOUBLE PRECISION DEFAULT 0,
                est_pnl_usd DOUBLE PRECISION,
                cum_pnl_usd DOUBLE PRECISION,
                place_p50_ms DOUBLE PRECISION DEFAULT 0,
                place_p95_ms DOUBLE PRECISION DEFAULT 0,
                cancel_p50_ms DOUBLE PRECISION DEFAULT 0,
                cancel_p95_ms DOUBLE PRECISION DEFAULT 0
            );
            "#,
            vec![],
        )
        .await;
        for col in [
            "loss_reason TEXT DEFAULT ''",
            "taker_fills INT DEFAULT 0",
            "volume_usd DOUBLE PRECISION DEFAULT 0",
            "fees_usd DOUBLE PRECISION DEFAULT 0",
            "realized_pnl_usd DOUBLE PRECISION DEFAULT 0",
            "place_p50_ms DOUBLE PRECISION DEFAULT 0",
            "place_p95_ms DOUBLE PRECISION DEFAULT 0",
            "cancel_p50_ms DOUBLE PRECISION DEFAULT 0",
            "cancel_p95_ms DOUBLE PRECISION DEFAULT 0",
        ] {
            self.exec(
                &format!("ALTER TABLE mm_live_rounds ADD COLUMN IF NOT EXISTS {};", col),
                vec![],
            )
            .await;
        }
    }
}

// ============================================================================
// Background Auto-Redeem Task (Prevents Capital Drain on Settled Winners)
// ============================================================================
fn spawn_auto_redeem_loop(
    api: Arc<PredictApiClient>,
    rpc: Arc<BnbRpc>,
    signer: WalletSigner,
    tx_lock: Arc<Mutex<()>>,
) {
    tokio::spawn(async move {
        let mut iv = tokio::time::interval(Duration::from_secs(180));
        loop {
            iv.tick().await;
            let positions = match api.get_positions().await {
                Ok(p) => p,
                Err(_) => continue,
            };
            for pos in positions {
                if !pos.market_status.eq_ignore_ascii_case("RESOLVED") {
                    continue;
                }
                let ctf = ctf_address(pos.is_neg_risk, pos.is_yield_bearing);
                let bal = match rpc
                    .get_erc1155_balance_wei(ctf, signer.trading_address(), &pos.token_id)
                    .await
                {
                    Ok(b) => b,
                    Err(_) => continue,
                };
                if bal < U256::from(10_000_000_000_000_000u64) {
                    continue; // < 0.01 shares
                }
                let _guard = tx_lock.lock().await;
                match rpc
                    .redeem_positions(
                        &signer,
                        &pos.condition_id,
                        pos.index_set,
                        bal,
                        pos.is_neg_risk,
                        pos.is_yield_bearing,
                    )
                    .await
                {
                    Ok(txh) => info!(
                        market_id = pos.market_id,
                        shares = r2(wei_to_f64(bal)),
                        tx = %txh,
                        "Auto-redeemed resolved winning position"
                    ),
                    Err(e) => warn!(
                        market_id = pos.market_id,
                        err = %e,
                        "Auto-redeem skipped/reverted (may be losing outcome)"
                    ),
                }
            }
        }
    });
}

// ============================================================================
// Async Callbacks from Execution Tasks
// ============================================================================
enum ExecEvent {
    Placed {
        market_id: u64,
        order_hash: String,
        slot_key: String,
        outcome: Outcome,
        side: Side,
        price_c: i32,
        qty: f64,
        ack: PlaceAck,
    },
    Cancelled {
        order_hashes: Vec<String>,
        ack: CancelAck,
    },
    SplitDone {
        round_slug: String,
        split_usd: f64,
        start_usdt_bal: f64,
        ok: bool,
        err: Option<String>,
    },
    MergeDone {
        round_slug: String,
        pairs: f64,
        ok: bool,
    },
    SlSubmitted {
        market_id: u64,
        order_hash: String,
        outcome: Outcome,
        qty: f64,
        fallback_px: f64,
    },
    SlDone {
        order_hash: Option<String>,
        outcome: Outcome,
        qty: f64,
        ok: bool,
        err: Option<String>,
    },
}

/// Immediate 0ms-delay 3x IPv4 toxic cancel of exposed directional orders.
/// Keeps `cancel_hashes` strictly 1:1 with `cancel_ids` (never removes in-flight orders prematurely!).
fn cancel_exposed_3x(
    open_orders: &mut HashMap<String, LiveOrder>,
    cancel_up_bullish: bool,
    cancel_up_bearish: bool,
    exec: &LiveFastExec,
    cb_tx: &mpsc::Sender<ExecEvent>,
    round: Option<&mut LiveRoundState>,
    is_toxic: bool,
) -> usize {
    let mut cancel_hashes = Vec::new();
    let mut cancel_ids = Vec::new();
    let mut total_marked = 0usize;

    for (oh, ord) in open_orders.iter_mut() {
        if ord.pending_cancel {
            continue;
        }
        let is_up_bullish = (ord.outcome == Outcome::Up && ord.side == Side::Buy)
            || (ord.outcome == Outcome::Down && ord.side == Side::Sell);
        let is_up_bearish = (ord.outcome == Outcome::Up && ord.side == Side::Sell)
            || (ord.outcome == Outcome::Down && ord.side == Side::Buy);
        if (cancel_up_bullish && is_up_bullish) || (cancel_up_bearish && is_up_bearish) {
            ord.pending_cancel = true;
            total_marked += 1;
            if let Some(ref id) = ord.order_id {
                cancel_hashes.push(oh.clone());
                cancel_ids.push(id.clone());
            }
        }
    }
    if total_marked > 0 {
        if let Some(r) = round {
            if is_toxic {
                r.toxic_cancels += 1;
            }
            r.orders_cancelled += total_marked as u32;
        }
        if !cancel_ids.is_empty() {
            let ex = exec.clone();
            let cb = cb_tx.clone();
            tokio::spawn(async move {
                let ack = ex.cancel_fast_3x(&cancel_ids).await;
                let _ = cb
                    .send(ExecEvent::Cancelled {
                        order_hashes: cancel_hashes,
                        ack,
                    })
                    .await;
            });
        }
    }
    total_marked
}

fn cancel_all_open_3x(
    open_orders: &mut HashMap<String, LiveOrder>,
    exec: &LiveFastExec,
    cb_tx: &mpsc::Sender<ExecEvent>,
    round: Option<&mut LiveRoundState>,
) -> usize {
    cancel_exposed_3x(open_orders, true, true, exec, cb_tx, round, false)
}

async fn emergency_sweep_open_orders(api: &PredictApiClient, exec: &LiveFastExec) {
    if let Ok(jwt) = api.ensure_jwt().await {
        let url = format!(
            "{}/v1/orders?first=50&status=OPEN",
            secrets::PREDICT_REST_BASE.trim_end_matches('/')
        );
        let cs = exec.clients.read().await.clone();
        if let Ok(resp) = cs[0]
            .get(&url)
            .header(AUTHORIZATION, format!("Bearer {}", jwt))
            .send()
            .await
        {
            if let Ok(v) = resp.json::<Value>().await {
                if let Some(arr) = v.get("data").and_then(|d| d.as_array()) {
                    let ids: Vec<String> = arr
                        .iter()
                        .filter_map(|o| {
                            o.get("id")
                                .and_then(|x| x.as_str())
                                .map(|s| s.to_string())
                        })
                        .collect();
                    if !ids.is_empty() {
                        let ack = exec.cancel_fast_3x(&ids).await;
                        info!(
                            count = ids.len(),
                            ok = ack.ok,
                            ttfb_ms = r2(ack.ttfb_ms),
                            "Emergency sweep cancelled remaining open orders"
                        );
                    }
                }
            }
        }
    }
}

/// Emergency IOC Stop-Loss Sell over warm HTTP/2 IPv4 with live book & fail-safe on-chain balance!
#[allow(clippy::too_many_arguments)]
async fn execute_ioc_sl_exit(
    outcome: Outcome,
    qty: f64,
    m: LiveMarketMeta,
    book_rx: watch::Receiver<Option<PredictBook>>,
    exec: LiveFastExec,
    rpc: Arc<BnbRpc>,
    signer: WalletSigner,
    cb_tx: mpsc::Sender<ExecEvent>,
) {
    let token_id = m.token_id(outcome.is_yes());
    let ctf = ctf_address(m.is_neg_risk, m.is_yield_bearing);
    let onchain_bal = match rpc
        .get_erc1155_balance_wei(ctf, signer.trading_address(), token_id)
        .await
    {
        Ok(b) => b,
        Err(e) => {
            let _ = cb_tx
                .send(ExecEvent::SlDone {
                    order_hash: None,
                    outcome,
                    qty,
                    ok: false,
                    err: Some(format!("RPC balanceOf failed (fail-safe abort): {}", e)),
                })
                .await;
            return;
        }
    };
    let want_wei = f64_to_wei(qty);
    let sell_wei = onchain_bal.min(want_wei);
    if sell_wei < U256::from(10_000_000_000_000_000u64) {
        let _ = cb_tx
            .send(ExecEvent::SlDone {
                order_hash: None,
                outcome,
                qty: 0.0,
                ok: false,
                err: Some("On-chain balance < 0.01 shares".into()),
            })
            .await;
        return;
    }

    let latest_bk_opt = book_rx.borrow().clone();
    let latest_bk = match latest_bk_opt {
        Some(b) => b,
        None => {
            let _ = cb_tx
                .send(ExecEvent::SlDone {
                    order_hash: None,
                    outcome,
                    qty,
                    ok: false,
                    err: Some("No live book available for SL".into()),
                })
                .await;
            return;
        }
    };
    let bids = latest_bk.outcome_bids_vec(outcome.is_yes());
    let best_bid = bids.first().map(|x| x.0).unwrap_or(0.50);

    let amts = match compute_market_sell_ioc(&bids, sell_wei, SL_SLIPPAGE_BPS) {
        Ok(a) => a,
        Err(e) => {
            let _ = cb_tx
                .send(ExecEvent::SlDone {
                    order_hash: None,
                    outcome,
                    qty,
                    ok: false,
                    err: Some(e.to_string()),
                })
                .await;
            return;
        }
    };

    let signed = match signer.build_and_sign_market_order(
        OrderSide::Sell,
        token_id,
        amts.maker_amount_wei,
        amts.taker_amount_wei,
        m.fee_rate_bps,
        m.is_neg_risk,
        m.is_yield_bearing,
        (now_ms() / 1000) as u64,
        None,
    ) {
        Ok(s) => s,
        Err(e) => {
            let _ = cb_tx
                .send(ExecEvent::SlDone {
                    order_hash: None,
                    outcome,
                    qty,
                    ok: false,
                    err: Some(e.to_string()),
                })
                .await;
            return;
        }
    };

    let oh = signed.hash.to_lowercase();
    let body = build_market_ioc_body(&signed, &amts);

    // Pre-register SL hash in order_meta BEFORE HTTP submit so fast WS fill is never missed!
    let _ = cb_tx
        .send(ExecEvent::SlSubmitted {
            market_id: m.market_id,
            order_hash: oh.clone(),
            outcome,
            qty: wei_to_f64(sell_wei),
            fallback_px: best_bid,
        })
        .await;

    let ack = exec.place_market_ioc_fast(body, oh.clone()).await;
    let _ = cb_tx
        .send(ExecEvent::SlDone {
            order_hash: Some(oh),
            outcome,
            qty: wei_to_f64(sell_wei),
            ok: ack.accepted,
            err: ack.err_msg,
        })
        .await;
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    tracing_subscriber::fmt()
        .with_env_filter("mm_live_bot=info,live_bot::predict_api=info,live_bot::feeds=warn")
        .init();

    let args: Vec<String> = std::env::args().collect();
    let mode_preflight = args.iter().any(|a| a == "--preflight");
    let mode_approve = args.iter().any(|a| a == "--approve");
    let mode_live = args.iter().any(|a| a == "--live");

    let mut split_usd = DEFAULT_SPLIT_USD;
    let mut buy_budget_per_side = DEFAULT_BUY_BUDGET_PER_SIDE;
    for i in 0..args.len() {
        if args[i] == "--split-usd" && i + 1 < args.len() {
            if let Ok(v) = args[i + 1].parse::<f64>() {
                split_usd = v.clamp(2.0, MAX_SPLIT_USD);
            }
        } else if args[i] == "--buy-budget" && i + 1 < args.len() {
            if let Ok(v) = args[i + 1].parse::<f64>() {
                buy_budget_per_side = v.clamp(1.10, MAX_SPLIT_USD);
            }
        }
    }

    if !mode_preflight && !mode_approve && !mode_live {
        println!("Usage: mm_live_bot [--preflight | --approve | --live] [--split-usd 3.0] [--buy-budget 3.15]");
        println!("  --preflight : Check wallet, approvals, JWT, and 3x IPv4 HTTP/2 TTFB (zero orders)");
        println!("  --approve   : Run one-time on-chain USDT & ERC-1155 approvals");
        println!("  --live      : Start live market making (requires secrets::ARM_LIVE_TRADING == true)");
        return Ok(());
    }

    let signer =
        WalletSigner::from_hex(secrets::SIGNER_PRIVATE_KEY, secrets::PREDICT_ACCOUNT_ADDRESS)?;
    let rpc = Arc::new(BnbRpc::new(secrets::BNB_RPC_URL)?);
    let tx_lock = Arc::new(Mutex::new(()));
    let (api, jwt_rx) = PredictApiClient::new(signer.clone())?;
    let api = Arc::new(api);

    info!(
        trading_account = %signer.trading_address(),
        eoa = %signer.eoa_address,
        smart_account = signer.is_smart_account(),
        armed = secrets::ARM_LIVE_TRADING,
        split_usd = split_usd,
        buy_budget_per_side = buy_budget_per_side,
        "mm_live_bot starting"
    );

    if mode_approve {
        let _g = tx_lock.lock().await;
        rpc.ensure_all_approvals(&signer).await?;
        rpc.ensure_usdt_ctf_approval(&signer, f64_to_wei(100.0), false)
            .await?;
        rpc.ensure_usdt_ctf_approval(&signer, f64_to_wei(100.0), true)
            .await?;
        info!("All approvals confirmed on BNB Chain!");
        return Ok(());
    }

    // Preflight checks (runs for both --preflight and --live)
    let bnb_bal = rpc.bnb_balance_f64(&signer.eoa_address).await?;
    let usdt_bal = rpc.usdt_balance_f64(signer.trading_address()).await?;
    let approvals = rpc.check_core_approvals(signer.trading_address()).await?;
    let missing_approvals: Vec<String> = approvals
        .iter()
        .filter(|a| !a.satisfied)
        .map(|a| a.label.clone())
        .collect();

    if signer.is_smart_account() {
        let ok_owner = rpc
            .verify_predict_account_owner(signer.trading_address(), &signer.eoa_address)
            .await?;
        if !ok_owner {
            bail!("Signer EOA is NOT the authorized ECDSAValidator owner of PREDICT_ACCOUNT_ADDRESS!");
        }
    }

    let jwt = api.login_jwt().await?;
    let exec = LiveFastExec::new(&jwt, api.api_key())?;
    let ttfbs = exec.warm_all_and_benchmark().await;

    info!(
        bnb = r4(bnb_bal),
        usdt = r2(usdt_bal),
        missing_approvals = missing_approvals.len(),
        ttfb_v4_172 = r2(ttfbs[0]),
        ttfb_v4_15 = r2(ttfbs[1]),
        ttfb_v4_14 = r2(ttfbs[2]),
        "Preflight complete"
    );

    if mode_preflight {
        if !missing_approvals.is_empty() {
            warn!("Missing approvals (run --approve first): {:?}", missing_approvals);
        }
        return Ok(());
    }

    // Hard safety gates before --live
    if !secrets::ARM_LIVE_TRADING {
        bail!("Refusing to run --live because secrets::ARM_LIVE_TRADING is false! Flip it to true and recompile.");
    }
    if !missing_approvals.is_empty() {
        bail!("Missing on-chain approvals (run --approve first): {:?}", missing_approvals);
    }
    if bnb_bal < 0.002 {
        bail!("BNB gas balance too low ({:.5} BNB < 0.002 BNB)", bnb_bal);
    }
    let min_needed_usdt = split_usd + 2.0 * buy_budget_per_side + MM_MIN_USDT_RESERVE;
    if usdt_bal < min_needed_usdt {
        bail!(
            "USDT balance too low (${:.2} < ${:.2} needed for split + 2x buy budgets + reserve)",
            usdt_bal,
            min_needed_usdt
        );
    }

    let neon = NeonLiveLogger::new();
    neon.ensure_tables().await;

    // Background auto-redeem of settled winning positions
    spawn_auto_redeem_loop(api.clone(), rpc.clone(), signer.clone(), tx_lock.clone());

    // Background on-chain USDT balance sync (15s) + remote HALT button poll (2s, off hot path)
    let live_onchain_usdt = Arc::new(RwLock::new(usdt_bal));
    let remote_halted = Arc::new(AtomicBool::new(false));
    {
        let rpc_u = rpc.clone();
        let addr_u = signer.trading_address().to_string();
        let bal_u = live_onchain_usdt.clone();
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(Duration::from_secs(15));
            loop {
                iv.tick().await;
                if let Ok(b) = rpc_u.usdt_balance_f64(&addr_u).await {
                    *bal_u.write().await = b;
                }
            }
        });
    }
    {
        let neon_h = neon.clone();
        let halt_flag = remote_halted.clone();
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(Duration::from_secs(2));
            loop {
                iv.tick().await;
                let h = neon_h.is_remote_halted().await;
                halt_flag.store(h, Ordering::Relaxed);
            }
        });
    }

    // Start live market feeds (Binance Spot + Perp + Predict WS with authenticated predictWalletEvents!)
    let (tx, mut rx) = mpsc::channel::<FeedEvent>(8192);
    let (mid_tx, mid_rx) = watch::channel::<Option<u64>>(None);
    let (spot_tx, spot_rx) = watch::channel::<f64>(0.0);
    let (book_tx, book_rx) = watch::channel::<Option<PredictBook>>(None);
    tokio::spawn(run_binance_feed(false, tx.clone()));
    tokio::spawn(run_binance_feed(true, tx.clone()));
    tokio::spawn(run_market_discovery(tx.clone(), mid_tx, spot_rx));
    tokio::spawn(run_predict_ws(tx.clone(), mid_rx, jwt_rx));
    let bybit_rx = spawn_venue_feed("bybit");
    let okx_rx = spawn_venue_feed("okx");

    let (cb_tx, mut cb_rx) = mpsc::channel::<ExecEvent>(512);

    // Background JWT 401 immediate recovery + 10h refresh + 45s lightweight warm ping
    {
        let ex_w = exec.clone();
        let api_w = api.clone();
        tokio::spawn(async move {
            let mut last_jwt_refresh = Instant::now();
            let mut last_warm_ping = Instant::now();
            let mut iv = tokio::time::interval(Duration::from_secs(1));
            loop {
                iv.tick().await;
                let need_401 = ex_w.jwt_needs_refresh.load(Ordering::Relaxed);
                if need_401 || last_jwt_refresh.elapsed() >= Duration::from_secs(10 * 3600) {
                    if need_401 {
                        warn!("Detected 401 — immediately refreshing JWT & rebuilding 3x IPv4 H2 clients");
                    }
                    if let Ok(new_jwt) = api_w.login_jwt().await {
                        let _ = ex_w.refresh_jwt_clients(&new_jwt).await;
                        last_jwt_refresh = Instant::now();
                        last_warm_ping = Instant::now();
                        info!("JWT refreshed and 3x IPv4 H2 clients re-warmed");
                    }
                } else if last_warm_ping.elapsed() >= Duration::from_secs(45) {
                    ex_w.warm_ping_all().await;
                    last_warm_ping = Instant::now();
                }
            }
        });
    }

    // Core live state
    let mut active_market: Option<LiveMarketMeta> = None;
    let mut latest_book: Option<PredictBook> = None;
    let mut prev_book: Option<PredictBook> = None;
    let mut round: Option<LiveRoundState> = None;
    let mut open_orders: HashMap<String, LiveOrder> = HashMap::new();
    let mut order_meta: HashMap<String, OrderMeta> = HashMap::new(); // Tombstone map: NEVER drops late WS fills!
    let mut presigned = PreSignedPool::default();

    // Pricing & V8 feature state
    let mut latest_spot = 0.0f64;
    let mut latest_perp = 0.0f64;
    let mut latest_spot_obi5 = 0.0f64;
    let mut latest_perp_obi5 = 0.0f64;
    let mut spot_hist: VecDeque<(i64, f64)> = VecDeque::with_capacity(256);
    let mut perp_hist: VecDeque<(i64, f64)> = VecDeque::with_capacity(256);
    let mut spot_agg_1s: VecDeque<(i64, f64)> = VecDeque::with_capacity(256);
    let mut perp_agg_1s: VecDeque<(i64, f64, f64)> = VecDeque::with_capacity(256);
    let mut last_btc_move_ms = 0i64;
    let mut last_binance_tick_ms = 0i64;

    let mut sigma_iv = 0.55f64;
    let mut sigma_eff = 0.55f64;
    let mut iv_window: VecDeque<f64> = VecDeque::with_capacity(8);
    let mut rv_sq_window: VecDeque<f64> = VecDeque::with_capacity(32);
    let mut basis_ema: Option<f64> = None;
    let mut calm_anchor: Option<CalmAnchor> = None;
    let mut prev_scan_spot: Option<f64> = None;
    let mut prev_scan_perp: Option<f64> = None;
    let mut perp_scan_hist: VecDeque<f64> = VecDeque::with_capacity(10);
    let mut prev_scan_mid: Option<f64> = None;
    let mut prev_prev_scan_mid: Option<f64> = None;
    let mut prev_scan_spread_c = 1.0f64;
    let mut last_base_pred = 0.50f64;
    let mut last_scored_err_c = 0.0f64;
    let mut ema_abs_err_5s = 0.8f64;
    let mut last_v8_nudge = 0.0f64;
    let mut risk_score = 0.0f64;
    let mut risk_flag = false;
    let mut surge_flag = false;
    let mut fair_up = 0.50f64;
    let mut regime = String::from("STARTING");
    let mut recent_events: VecDeque<Value> = VecDeque::with_capacity(20);
    fn push_event(q: &mut VecDeque<Value>, kind: &str, msg: String) {
        q.push_front(json!({ "ts_ms": now_ms(), "kind": kind, "msg": msg }));
        while q.len() > 15 {
            q.pop_back();
        }
    }

    let started_at = Instant::now();
    let mut spike_pause_until_ms = 0i64;
    let mut last_requote_ms = 0i64;
    let mut split_inflight = false;
    let mut cum_pnl_usd = 0.0f64;
    let mut total_rounds_done = 0u32;
    let mut daily_halt = false;
    let mut global_place_lat = LatencyTracker::default();
    let mut global_cancel_lat = LatencyTracker::default();

    let mut scan_1s = tokio::time::interval(Duration::from_secs(1));
    let mut state_2s = tokio::time::interval(Duration::from_secs(2));
    let mut loop_50ms = tokio::time::interval(Duration::from_millis(50));

    #[cfg(unix)]
    let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;

    info!("mm_live_bot armed and listening to live feeds...");

    loop {
        #[cfg(unix)]
        let sigterm_fut = sigterm.recv();
        #[cfg(not(unix))]
        let sigterm_fut = std::future::pending::<Option<()>>();

        tokio::select! {
            biased;

            // 1) Graceful Shutdown on SIGINT or SIGTERM -> 3x IPv4 cancel + 300ms wait + sweep!
            _ = tokio::signal::ctrl_c() => {
                warn!("SIGINT received — cancelling ALL open orders on exchange...");
                cancel_all_open_3x(&mut open_orders, &exec, &cb_tx, round.as_mut());
                tokio::time::sleep(Duration::from_millis(300)).await;
                emergency_sweep_open_orders(&api, &exec).await;
                if let Some(ref r) = round {
                    warn!(slug = %r.round_slug, inv_up = r2(r.up_shares), inv_dn = r2(r.dn_shares), "Shutdown inventory snapshot");
                }
                break;
            }
            _ = sigterm_fut => {
                warn!("SIGTERM received — cancelling ALL open orders on exchange...");
                cancel_all_open_3x(&mut open_orders, &exec, &cb_tx, round.as_mut());
                tokio::time::sleep(Duration::from_millis(300)).await;
                emergency_sweep_open_orders(&api, &exec).await;
                if let Some(ref r) = round {
                    warn!(slug = %r.round_slug, inv_up = r2(r.up_shares), inv_dn = r2(r.dn_shares), "Shutdown inventory snapshot");
                }
                break;
            }

            // 2) Async Execution Callbacks (Place / Cancel / Split / Merge / SL)
            Some(ev) = cb_rx.recv() => {
                match ev {
                    ExecEvent::Placed { market_id, order_hash, slot_key, outcome, side, price_c, qty, ack } => {
                        if ack.accepted {
                            global_place_lat.record(ack.ttfb_ms, ack.winner_tag);
                            if let Some(ref mut r) = round {
                                if r.market_id == market_id {
                                    r.place_lat.record(ack.ttfb_ms, ack.winner_tag);
                                }
                            }
                            if ack.order_id.is_none() {
                                error!(hash = %order_hash, "Accepted order returned order_id=None — triggering safety sweep");
                                let api_c = api.clone();
                                let ex_c = exec.clone();
                                tokio::spawn(async move { emergency_sweep_open_orders(&api_c, &ex_c).await; });
                            }
                            if let Some(ord) = open_orders.get_mut(&order_hash) {
                                ord.order_id = ack.order_id.clone();
                                if ord.pending_cancel {
                                    if let Some(oid) = ack.order_id {
                                        let ex = exec.clone();
                                        let cb = cb_tx.clone();
                                        let oh_c = order_hash.clone();
                                        tokio::spawn(async move {
                                            let c_ack = ex.cancel_fast_3x(&[oid]).await;
                                            let _ = cb.send(ExecEvent::Cancelled { order_hashes: vec![oh_c], ack: c_ack }).await;
                                        });
                                    }
                                }
                            } else if let Some(oid) = ack.order_id {
                                let ex = exec.clone();
                                tokio::spawn(async move { let _ = ex.cancel_fast_3x(&[oid]).await; });
                            }
                            if let Some(ref mut r) = round {
                                if r.market_id == market_id {
                                    r.orders_placed += 1;
                                }
                            }
                        } else {
                            open_orders.remove(&order_hash);
                            let msg = ack.err_msg.as_deref().unwrap_or("");
                            if msg.to_lowercase().contains("post") || msg.to_lowercase().contains("cross") {
                                if let Some(ref mut r) = round {
                                    if r.market_id == market_id {
                                        r.post_only_rejects += 1;
                                    }
                                }
                            } else {
                                push_event(&mut recent_events, "REJECT", format!("Order {} {} @ {}c rejected: {}", side.as_str(), outcome.as_str(), price_c, msg.chars().take(80).collect::<String>()));
                                warn!(
                                    slot = %slot_key, outcome = outcome.as_str(), side = side.as_str(),
                                    price_c = price_c, qty = qty, status = ack.status, err = %msg,
                                    "Place limit rejected"
                                );
                            }
                        }
                    }
                    ExecEvent::Cancelled { order_hashes, ack } => {
                        if ack.ok {
                            global_cancel_lat.record(ack.ttfb_ms, ack.winner_tag);
                            if let Some(ref mut r) = round {
                                r.cancel_lat.record(ack.ttfb_ms, ack.winner_tag);
                            }
                            for oh in order_hashes {
                                open_orders.remove(&oh);
                            }
                        } else {
                            for oh in order_hashes {
                                if let Some(ord) = open_orders.get_mut(&oh) {
                                    ord.pending_cancel = false;
                                }
                            }
                            warn!(status = ack.status, ttfb_ms = r2(ack.ttfb_ms), "Cancel returned non-2xx; will retry");
                        }
                    }
                    ExecEvent::SplitDone { round_slug, split_usd: s_usd, start_usdt_bal, ok, err } => {
                        split_inflight = false;
                        if let Some(ref mut r) = round {
                            if r.round_slug == round_slug {
                                if ok {
                                    r.split_done = true;
                                    r.split_usd = s_usd;
                                    r.start_usdt_bal = start_usdt_bal;
                                    r.up_shares += s_usd;
                                    r.dn_shares += s_usd;
                                    r.net_cash_delta_usd -= s_usd;
                                    info!(slug = %round_slug, split_usd = s_usd, free_usdt = r2(start_usdt_bal - s_usd), "On-chain split confirmed! Quoting enabled.");
                                } else {
                                    error!(slug = %round_slug, err = ?err, "On-chain split failed — skipping this round");
                                    r.chop_paused = true;
                                }
                            }
                        }
                    }
                    ExecEvent::MergeDone { round_slug, pairs, ok } => {
                        if ok {
                            if let Some(ref mut r) = round {
                                if r.round_slug == round_slug {
                                    r.up_shares = (r.up_shares - pairs).max(0.0);
                                    r.dn_shares = (r.dn_shares - pairs).max(0.0);
                                    r.net_cash_delta_usd += pairs;
                                    info!(slug = %round_slug, pairs = pairs, "Confirmed merge applied to round accounting");
                                }
                            }
                        }
                    }
                    ExecEvent::SlSubmitted { market_id, order_hash, outcome, qty, fallback_px } => {
                        order_meta.insert(
                            order_hash.clone(),
                            OrderMeta {
                                market_id,
                                outcome,
                                side: Side::Sell,
                                fallback_px,
                                orig_qty: qty,
                                accounted_qty: 0.0,
                                is_sl: true,
                            },
                        );
                        if let Some(ref mut r) = round {
                            if r.market_id == market_id {
                                r.sl_pending_hash = Some(order_hash);
                            }
                        }
                    }
                    ExecEvent::SlDone { order_hash, outcome, qty, ok, err } => {
                        if ok {
                            info!(outcome = outcome.as_str(), qty = r2(qty), hash = ?order_hash, "Warm H2 SL IOC accepted");
                        } else {
                            warn!(outcome = outcome.as_str(), qty = r2(qty), err = ?err, "Warm H2 SL IOC failed — clearing cooldown for retry");
                            if let Some(ref mut r) = round {
                                r.sl_pending_hash = None;
                                r.sl_inflight_until_ms = now_ms() + 400;
                            }
                        }
                    }
                }
            }

            // 3) Live Market & Authenticated Wallet WebSocket Events (Hot Path!)
            Some(ev) = rx.recv() => {
                let ts_m = now_ms();
                match ev {
                    FeedEvent::Wallet(we) => {
                        match we {
                            WalletEvent::OrderTransactionSuccess { order_hash, price_wei, size_wei } => {
                                let oh = order_hash.to_lowercase();
                                let fill_px_ws = U256::from_dec_str(&price_wei).map(wei_to_f64).unwrap_or(0.0);
                                let fill_qty_ws = U256::from_dec_str(&size_wei).map(wei_to_f64).unwrap_or(0.0);
                                let up_mid = round.as_ref().map(|r| r.last_up_mid).unwrap_or(fair_up);

                                // Always check order_meta tombstone & cap by unaccounted_qty so duplicate WS events NEVER double-count!
                                if let Some(meta) = order_meta.get_mut(&oh) {
                                    let rem_unaccounted = (meta.orig_qty - meta.accounted_qty).max(0.0);
                                    if rem_unaccounted < 0.01 {
                                        continue;
                                    }
                                    let px = if fill_px_ws > 0.0 { fill_px_ws } else { meta.fallback_px };
                                    let mut qty = if fill_qty_ws > 0.0 {
                                        fill_qty_ws.min(rem_unaccounted)
                                    } else {
                                        rem_unaccounted
                                    };
                                    if let Some(ord) = open_orders.get_mut(&oh) {
                                        qty = qty.min(ord.remaining_qty().max(rem_unaccounted));
                                        ord.filled_qty += qty;
                                        if ord.remaining_qty() < 0.01 {
                                            open_orders.remove(&oh);
                                        }
                                    }
                                    meta.accounted_qty += qty;
                                    let m_market_id = meta.market_id;
                                    let m_outcome = meta.outcome;
                                    let m_side = meta.side;
                                    let m_is_sl = meta.is_sl;
                                    if let Some(ref mut r) = round {
                                        if r.market_id == m_market_id {
                                            let fill_fee = if m_is_sl {
                                                taker_fee_per_share(px, r.fee_rate) * qty
                                            } else {
                                                0.0
                                            };
                                            r.apply_ws_fill(m_outcome, m_side, px, qty, up_mid, m_is_sl);
                                            if m_is_sl && r.sl_pending_hash.as_deref() == Some(oh.as_str()) {
                                                r.sl_pending_hash = None;
                                                r.sl_inflight_until_ms = now_ms() + 500;
                                            }
                                            let mtm = r4(r.mtm_pnl(up_mid));
                                            let cash_now = r2(*live_onchain_usdt.read().await);
                                            let inv_u = r2(r.up_shares);
                                            let inv_d = r2(r.dn_shares);
                                            let slug_f = r.round_slug.clone();
                                            let neon_f = neon.clone();
                                            let oh_short: String = oh.chars().take(14).collect();
                                            let reason_f = if m_is_sl { "tight_sl_ioc" } else { "ws_maker_fill" };
                                            tokio::spawn(async move {
                                                neon_f.exec(
                                                    r#"
                                                    INSERT INTO mm_live_fills (
                                                        ts_ms, round_slug, order_id, outcome, side, is_maker,
                                                        price, qty, fee_usd, queue_wait_ms, inv_up, inv_dn,
                                                        cash_usd, round_pnl_usd, reason
                                                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15);
                                                    "#,
                                                    vec![
                                                        json!(now_ms()), json!(slug_f), json!(oh_short),
                                                        json!(m_outcome.as_str()), json!(m_side.as_str()),
                                                        json!(!m_is_sl), json!(r4(px)), json!(r4(qty)),
                                                        json!(r4(fill_fee)), json!(0.0), json!(inv_u), json!(inv_d),
                                                        json!(cash_now), json!(mtm), json!(reason_f),
                                                    ],
                                                ).await;
                                            });
                                            info!(
                                                kind = if m_is_sl { "SL_TAKER" } else { "MAKER" },
                                                outcome = m_outcome.as_str(),
                                                side = m_side.as_str(),
                                                px = r2(px),
                                                qty = r2(qty),
                                                inv_up = inv_u,
                                                inv_dn = inv_d,
                                                mtm_pnl = mtm,
                                                "WS FILL CONFIRMED"
                                            );
                                        }
                                    }
                                }
                            }
                            WalletEvent::OrderNotAccepted { order_hash, reason } => {
                                let oh = order_hash.to_lowercase();
                                open_orders.remove(&oh);
                                if let Some(ref mut r) = round {
                                    if r.sl_pending_hash.as_deref() == Some(oh.as_str()) {
                                        r.sl_pending_hash = None;
                                        r.sl_inflight_until_ms = now_ms() + 400;
                                    }
                                }
                                if reason != "rejectedPostOnly" {
                                    push_event(&mut recent_events, "WS_ERR", format!("Order rejected by exchange: {}", reason));
                                }
                                warn!(hash = %oh, reason = %reason, "WS OrderNotAccepted");
                            }
                            WalletEvent::NoMarketMatch { order_hash } => {
                                let oh = order_hash.to_lowercase();
                                if let Some(ref mut r) = round {
                                    if r.sl_pending_hash.as_deref() == Some(oh.as_str()) {
                                        r.sl_pending_hash = None;
                                        r.sl_inflight_until_ms = now_ms() + 400;
                                    }
                                }
                                push_event(&mut recent_events, "SL_MISS", "Stop-loss IOC missed (price moved too fast during 150ms delay) — retrying".into());
                                warn!(hash = %oh, "WS NoMarketMatch (IOC did not match; cleared SL lock)");
                            }
                            WalletEvent::OrderTransactionFailed { order_hash, reason } => {
                                let oh = order_hash.to_lowercase();
                                if let Some(ref mut r) = round {
                                    if r.sl_pending_hash.as_deref() == Some(oh.as_str()) {
                                        r.sl_pending_hash = None;
                                        r.sl_inflight_until_ms = now_ms() + 400;
                                    }
                                }
                                warn!(hash = %oh, reason = %reason, "WS OrderTransactionFailed");
                            }
                            _ => {}
                        }
                    }

                    FeedEvent::BinanceSpotTick(t) => {
                        let m_px = t.mid();
                        if m_px > 1000.0 {
                            latest_spot = m_px;
                            last_binance_tick_ms = ts_m;
                            let _ = spot_tx.send(m_px);
                            spot_hist.push_back((ts_m, m_px));
                            while spot_hist.front().map(|(t0, _)| ts_m - *t0 > 2_000).unwrap_or(false) {
                                spot_hist.pop_front();
                            }
                            if let Some(ref m) = active_market {
                                let rem_f = ((m.expiry_ts_ms - ts_m) as f64 / 1000.0).clamp(0.0, 300.0);
                                fair_up = compute_live_fair_up(
                                    latest_spot, latest_perp, m.strike_price, rem_f, sigma_eff,
                                    basis_ema, &calm_anchor, last_v8_nudge, fair_up,
                                );
                            }
                            let d500 = delta_bps(&spot_hist, ts_m, 500, m_px);
                            if d500.abs() >= 0.40 {
                                last_btc_move_ms = ts_m;
                                if !open_orders.is_empty() && ts_m >= spike_pause_until_ms {
                                    spike_pause_until_ms = ts_m + SPIKE_COOLDOWN_MS;
                                    cancel_exposed_3x(
                                        &mut open_orders,
                                        d500 < 0.0,
                                        d500 > 0.0,
                                        &exec,
                                        &cb_tx,
                                        round.as_mut(),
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
                            last_binance_tick_ms = ts_m;
                            perp_hist.push_back((ts_m, m_px));
                            while perp_hist.front().map(|(t0, _)| ts_m - *t0 > 2_000).unwrap_or(false) {
                                perp_hist.pop_front();
                            }
                            if let Some(ref m) = active_market {
                                let rem_f = ((m.expiry_ts_ms - ts_m) as f64 / 1000.0).clamp(0.0, 300.0);
                                fair_up = compute_live_fair_up(
                                    latest_spot, latest_perp, m.strike_price, rem_f, sigma_eff,
                                    basis_ema, &calm_anchor, last_v8_nudge, fair_up,
                                );
                            }
                            let d500 = delta_bps(&perp_hist, ts_m, 500, m_px);
                            if d500.abs() >= 0.55 {
                                last_btc_move_ms = ts_m;
                                if !open_orders.is_empty() && ts_m >= spike_pause_until_ms {
                                    spike_pause_until_ms = ts_m + SPIKE_COOLDOWN_MS;
                                    cancel_exposed_3x(
                                        &mut open_orders,
                                        d500 < 0.0,
                                        d500 > 0.0,
                                        &exec,
                                        &cb_tx,
                                        round.as_mut(),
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
                        if cvd_1s.abs() >= 200_000.0 && !open_orders.is_empty() && ts_m >= spike_pause_until_ms {
                            spike_pause_until_ms = ts_m + SPIKE_COOLDOWN_MS;
                            cancel_exposed_3x(
                                &mut open_orders,
                                cvd_1s < 0.0,
                                cvd_1s > 0.0,
                                &exec,
                                &cb_tx,
                                round.as_mut(),
                                true,
                            );
                        }
                    }
                    FeedEvent::PredictMarket(meta) => {
                        if let Some(prev_r) = round.take() {
                            if prev_r.round_slug != meta.round_slug && prev_r.split_done {
                                let est_pnl = r4(prev_r.mtm_pnl(prev_r.last_up_mid));
                                cum_pnl_usd = r4(cum_pnl_usd + est_pnl);
                                total_rounds_done += 1;
                                let (p50, p95) = prev_r.place_lat.p50_p95();
                                let (c50, c95) = prev_r.cancel_lat.p50_p95();
                                info!(
                                    slug = %prev_r.round_slug, est_pnl = est_pnl, cum_pnl = cum_pnl_usd,
                                    maker_fills = prev_r.maker_fills, sl_count = prev_r.sl_count,
                                    chop_paused = prev_r.chop_paused,
                                    "Finished live MM round"
                                );
                                if cum_pnl_usd <= -MAX_DAILY_LOSS_USD {
                                    error!(cum_pnl = cum_pnl_usd, limit = MAX_DAILY_LOSS_USD, "DAILY LOSS LIMIT HIT — HALTING LIVE TRADING");
                                    daily_halt = true;
                                }
                                let loss_reason = if est_pnl >= 0.0 {
                                    format!("Profit +${:.2}: {} maker fills, {} SLs", est_pnl, prev_r.maker_fills, prev_r.taker_fills)
                                } else if prev_r.chop_paused {
                                    format!("Choppy round (hit {} SLs, fees ${:.3}) — paused early to cap loss", prev_r.sl_count, prev_r.fees_usd)
                                } else if prev_r.taker_fills > 0 {
                                    format!("{} Stop-Loss dump(s) (fees ${:.3}) after adverse BTC move", prev_r.taker_fills, prev_r.fees_usd)
                                } else {
                                    format!("Adverse inventory mark-to-market ({} maker fills)", prev_r.maker_fills)
                                };
                                let neon_c = neon.clone();
                                let slug_db = prev_r.round_slug.clone();
                                tokio::spawn(async move {
                                    neon_c.exec(
                                        r#"
                                        INSERT INTO mm_live_rounds (
                                            ended_ts_ms, round_slug, split_usd, maker_fills, taker_fills, sl_count,
                                            toxic_cancels, orders_placed, orders_cancelled, post_only_rejects,
                                            chop_paused, loss_reason, volume_usd, fees_usd, realized_pnl_usd, est_pnl_usd, cum_pnl_usd,
                                            place_p50_ms, place_p95_ms, cancel_p50_ms, cancel_p95_ms
                                        ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21)
                                        ON CONFLICT (round_slug) DO UPDATE SET
                                            ended_ts_ms = EXCLUDED.ended_ts_ms,
                                            loss_reason = EXCLUDED.loss_reason,
                                            realized_pnl_usd = EXCLUDED.realized_pnl_usd,
                                            cum_pnl_usd = EXCLUDED.cum_pnl_usd;
                                        "#,
                                        vec![
                                            json!(now_ms()), json!(slug_db), json!(prev_r.split_usd),
                                            json!(prev_r.maker_fills as i32), json!(prev_r.taker_fills as i32),
                                            json!(prev_r.sl_count as i32),
                                            json!(prev_r.toxic_cancels as i32), json!(prev_r.orders_placed as i32),
                                            json!(prev_r.orders_cancelled as i32), json!(prev_r.post_only_rejects as i32),
                                            json!(prev_r.chop_paused), json!(loss_reason), json!(r2(prev_r.volume_usd)),
                                            json!(r4(prev_r.fees_usd)), json!(est_pnl), json!(est_pnl), json!(cum_pnl_usd),
                                            json!(p50), json!(p95), json!(c50), json!(c95),
                                        ],
                                    ).await;
                                });
                            }
                        }

                        open_orders.clear();
                        // Prune order_meta from markets older than the previous one
                        let new_mid = meta.market_id;
                        order_meta.retain(|_, v| v.market_id == new_mid);
                        presigned.clear();
                        {
                            let api_c = api.clone();
                            let ex_c = exec.clone();
                            tokio::spawn(async move { emergency_sweep_open_orders(&api_c, &ex_c).await; });
                        }

                        info!(slug = %meta.round_slug, market_id = meta.market_id, strike = meta.strike_price, "Switched to new 5m market");
                        round = Some(LiveRoundState::new(&meta, usdt_bal));
                        active_market = Some(meta);
                        latest_book = None;
                        prev_book = None;
                        let _ = book_tx.send(None);
                        calm_anchor = None;
                        prev_scan_spot = None;
                        prev_scan_perp = None;
                        perp_scan_hist.clear();
                        rv_sq_window.clear();
                        prev_scan_mid = None;
                        prev_prev_scan_mid = None;
                        last_scored_err_c = 0.0;
                        ema_abs_err_5s = 0.8;
                        last_v8_nudge = 0.0;
                        fair_up = 0.50;
                        risk_flag = false;
                        surge_flag = false;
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
                            r.last_up_mid = up_mid;
                        }
                        if let Some(ref pb) = prev_book {
                            if !open_orders.is_empty() && ts_m >= spike_pause_until_ms {
                                let d_perp_500 = delta_bps(
                                    &perp_hist, ts_m, 500,
                                    if latest_perp > 1000.0 { latest_perp } else { latest_spot },
                                );
                                if pb.yes_asks[0].size > 50.0 && d_perp_500 >= 0.25 {
                                    let prev_c = price_to_cents(pb.yes_asks[0].price);
                                    let cur_sz = level_size_at(&book.yes_asks, prev_c).unwrap_or(0.0);
                                    if cur_sz < pb.yes_asks[0].size * 0.30 {
                                        spike_pause_until_ms = ts_m + SPIKE_COOLDOWN_MS;
                                        cancel_exposed_3x(&mut open_orders, false, true, &exec, &cb_tx, round.as_mut(), true);
                                    }
                                }
                                if pb.yes_bids[0].size > 50.0 && d_perp_500 <= -0.25 {
                                    let prev_c = price_to_cents(pb.yes_bids[0].price);
                                    let cur_sz = level_size_at(&book.yes_bids, prev_c).unwrap_or(0.0);
                                    if cur_sz < pb.yes_bids[0].size * 0.30 {
                                        spike_pause_until_ms = ts_m + SPIKE_COOLDOWN_MS;
                                        cancel_exposed_3x(&mut open_orders, true, false, &exec, &cb_tx, round.as_mut(), true);
                                    }
                                }
                            }
                        }
                        let _ = book_tx.send(Some(book.clone()));
                        prev_book = latest_book.take();
                        latest_book = Some(book);
                    }
                    _ => {}
                }
            }

            // 4) 1-Second V8 GBDT Scan + Anchor Update + Pre-Sign Pool Top-Up
            _ = scan_1s.tick() => {
                let ts = now_ms();
                let (Some(ref m), Some(ref book)) = (&active_market, &latest_book) else { continue; };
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
                        while rv_sq_window.len() > 30 { rv_sq_window.pop_front(); }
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

                    let bybit_d500 = fresh_venue_d500(&bybit_rx, ts);
                    let okx_d500 = fresh_venue_d500(&okx_rx, ts);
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
                        last_v8_nudge = trained_gbdt::predict_gbdt_residual(&gbdt_feats);
                        risk_score = trained_gbdt::predict_risk_score(&gbdt_feats);
                        let sp = trained_gbdt::predict_surge_prob(&gbdt_feats);
                        risk_flag = risk_score >= trained_gbdt::RISK_ALARM_THRESHOLD;
                        surge_flag = sp >= trained_gbdt::SURGE_PRED_THRESHOLD;
                        fair_up = (base_pred + last_v8_nudge).clamp(0.015, 0.985);
                    } else {
                        last_v8_nudge = 0.0;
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
                prev_scan_spot = Some(latest_spot);
                prev_scan_perp = Some(perp);
                prev_scan_spread_c = (spread * 100.0).clamp(1.0, 10.0);
                perp_scan_hist.push_back(perp);
                while perp_scan_hist.len() > 8 { perp_scan_hist.pop_front(); }

                // Top up pre-signed EIP-712 order pool around current fair price (up to 16 orders/sec)
                if rem_sec_f > STOP_QUOTE_REM_SEC && !daily_halt {
                    presigned.top_up(&signer, m, price_to_cents(fair_up), (ts / 1000) as u64, 16);
                }
            }

            // 4.5) Every 2s: Push live dashboard snapshot to Neon `mm_live_state` (off hot path!)
            _ = state_2s.tick() => {
                let ts = now_ms();
                let (slug, strike, rem_sec, b_bid, b_ask) = match (&active_market, &latest_book) {
                    (Some(m), Some(b)) => (
                        m.round_slug.clone(),
                        m.strike_price,
                        ((m.expiry_ts_ms - ts) / 1000).clamp(0, 300),
                        b.yes_bid(),
                        b.yes_ask(),
                    ),
                    (Some(m), None) => (
                        m.round_slug.clone(),
                        m.strike_price,
                        ((m.expiry_ts_ms - ts) / 1000).clamp(0, 300),
                        0.0,
                        0.0,
                    ),
                    _ => (String::new(), 0.0, 0, 0.0, 0.0),
                };
                let up_mid = if b_bid > 0.0 && b_ask > 0.0 { 0.5 * (b_bid + b_ask) } else { fair_up };
                let real_usdt_now = r2(*live_onchain_usdt.read().await);
                let (inv_up, inv_dn, net_u, cash_u, rd_pnl, rd_vol, rd_fee, mf, tf, rej, tc) = match &round {
                    Some(r) => (
                        r2(r.up_shares),
                        r2(r.dn_shares),
                        r2(r.net_unhedged()),
                        real_usdt_now,
                        r4(r.mtm_pnl(up_mid)),
                        r2(r.volume_usd),
                        r4(r.fees_usd),
                        r.maker_fills,
                        r.taker_fills,
                        r.post_only_rejects,
                        r.toxic_cancels,
                    ),
                    None => (0.0, 0.0, 0.0, real_usdt_now, 0.0, 0.0, 0.0, 0, 0, 0, 0),
                };
                let open_arr: Vec<Value> = open_orders
                    .values()
                    .map(|o| {
                        json!({
                            "id": o.order_hash.chars().take(12).collect::<String>(),
                            "slot": o.slot_key,
                            "outcome": o.outcome.as_str(),
                            "side": o.side.as_str(),
                            "price": cents_to_price(o.price_c),
                            "qty": r2(o.remaining_qty()),
                            "qty_ahead": 0.0,
                            "state": if o.pending_cancel { "CANCELING" } else if o.order_id.is_some() { "LIVE" } else { "SENDING" },
                            "has_shadow": o.order_id.is_some(),
                        })
                    })
                    .collect();
                let payload = json!({
                    "mode": "LIVE",
                    "updated_ts_ms": ts,
                    "uptime_sec": started_at.elapsed().as_secs(),
                    "regime": regime,
                    "market": {
                        "slug": slug,
                        "strike": strike,
                        "rem_sec": rem_sec,
                        "btc_spot": r2(latest_spot),
                        "btc_perp": r2(latest_perp),
                        "fair_up": r4(fair_up),
                        "book_up_bid": b_bid,
                        "book_up_ask": b_ask,
                        "risk_flag": risk_flag,
                        "risk_score": r4(risk_score),
                    },
                    "inventory": {
                        "up_shares": inv_up,
                        "dn_shares": inv_dn,
                        "net_unhedged": net_u,
                        "cash_usd": cash_u,
                        "split_usd": split_usd,
                        "buy_budget": buy_budget_per_side,
                    },
                    "pnl": {
                        "cum_pnl_usd": r4(cum_pnl_usd + rd_pnl),
                        "realized_closed_pnl_usd": cum_pnl_usd,
                        "rounds_done": total_rounds_done,
                        "round_pnl_usd": rd_pnl,
                        "round_volume_usd": rd_vol,
                        "round_fees_usd": rd_fee,
                        "maker_fills": mf,
                        "taker_fills": tf,
                        "post_only_rejects": rej,
                        "toxic_cancels": tc,
                    },
                    "latency": {
                        "shadow_enabled": false,
                        "place": global_place_lat.summary_json(),
                        "cancel": global_cancel_lat.summary_json(),
                    },
                    "open_orders": open_arr,
                    "recent_events": recent_events.iter().cloned().collect::<Vec<Value>>(),
                });
                let neon_s = neon.clone();
                tokio::spawn(async move {
                    neon_s.exec(
                        r#"
                        INSERT INTO mm_live_state (id, updated_ts_ms, payload)
                        VALUES (1, $1, $2::jsonb)
                        ON CONFLICT (id) DO UPDATE SET
                            updated_ts_ms = EXCLUDED.updated_ts_ms,
                            payload = EXCLUDED.payload;
                        "#,
                        vec![json!(ts), json!(payload.to_string())],
                    ).await;
                });
            }

            // 5) 50ms Strategy, Tight Stop-Loss, Chop Circuit Breaker & Quoting Loop
            _ = loop_50ms.tick() => {
                if daily_halt || remote_halted.load(Ordering::Relaxed) {
                    if remote_halted.load(Ordering::Relaxed) {
                        regime = "MANUAL_HALT".into();
                    }
                    if !open_orders.is_empty() {
                        cancel_all_open_3x(&mut open_orders, &exec, &cb_tx, round.as_mut());
                    }
                    continue;
                }
                let ts_m = now_ms();
                let (Some(ref m), Some(ref book)) = (&active_market, &latest_book) else { continue; };
                let Some(ref mut r) = round else { continue; };

                // Feed staleness hard guard
                if ts_m - last_binance_tick_ms > secrets::MAX_BINANCE_STALE_MS
                    || (now_us() - book.recv_us) / 1000 > secrets::MAX_PREDICT_BOOK_STALE_MS
                {
                    if !open_orders.is_empty() {
                        cancel_all_open_3x(&mut open_orders, &exec, &cb_tx, Some(r));
                    }
                    continue;
                }

                let rem_sec_f = ((m.expiry_ts_ms - ts_m) as f64 / 1000.0).clamp(0.0, 300.0);
                let up_mid = if book.yes_bid() > 0.0 && book.yes_ask() > 0.0 {
                    0.5 * (book.yes_bid() + book.yes_ask())
                } else {
                    fair_up
                };

                // A) Execute on-chain split IMMEDIATELY during the 15s open halt so zero quoting time is wasted!
                if !r.split_done && !split_inflight && !r.chop_paused && rem_sec_f > STOP_QUOTE_REM_SEC + 15.0 {
                    split_inflight = true;
                    let rpc_c = rpc.clone();
                    let sig_c = signer.clone();
                    let cond_c = m.condition_id.clone();
                    let yb = m.is_yield_bearing;
                    let slug_c = m.round_slug.clone();
                    let cb = cb_tx.clone();
                    let txl = tx_lock.clone();
                    tokio::spawn(async move {
                        let _g = txl.lock().await;
                        let bal = rpc_c.usdt_balance_f64(sig_c.trading_address()).await.unwrap_or(0.0);
                        if bal < split_usd + MM_MIN_USDT_RESERVE {
                            let _ = cb.send(ExecEvent::SplitDone {
                                round_slug: slug_c, split_usd, start_usdt_bal: bal, ok: false,
                                err: Some(format!("USDT ${:.2} below split+reserve", bal)),
                            }).await;
                            return;
                        }
                        match rpc_c.split_position(&sig_c, &cond_c, f64_to_wei(split_usd), yb).await {
                            Ok(_tx) => {
                                let _ = cb.send(ExecEvent::SplitDone {
                                    round_slug: slug_c, split_usd, start_usdt_bal: bal, ok: true, err: None,
                                }).await;
                            }
                            Err(e) => {
                                let _ = cb.send(ExecEvent::SplitDone {
                                    round_slug: slug_c, split_usd, start_usdt_bal: bal, ok: false, err: Some(e.to_string()),
                                }).await;
                            }
                        }
                    });
                }

                // B) Wait out the 15s open halt (split & pre-signing already run during this halt!)
                if rem_sec_f > START_QUOTE_REM_SEC || !r.split_done {
                    regime = if r.split_done { "OPEN_15S_HALT".into() } else { "SPLITTING_ONCHAIN".into() };
                    continue;
                }

                // C) Sequenced Last-30s Exit: 1) Cancel all & sweep -> 2) Merge pairs -> 3) Warm H2 IOC SL
                if rem_sec_f <= STOP_QUOTE_REM_SEC {
                    regime = "LAST_30S_EXIT".into();
                    if !r.exited_30s {
                        r.exited_30s = true;
                        let mut c_hashes = Vec::new();
                        let mut c_ids = Vec::new();
                        for (oh, ord) in open_orders.iter_mut() {
                            if !ord.pending_cancel {
                                ord.pending_cancel = true;
                                if let Some(ref oid) = ord.order_id {
                                    c_hashes.push(oh.clone());
                                    c_ids.push(oid.clone());
                                }
                            }
                        }
                        let pairs = r.up_shares.min(r.dn_shares).floor();
                        let net = r.net_unhedged();
                        let m_c = m.clone();
                        let b_rx = book_rx.clone();
                        let ex_c = exec.clone();
                        let api_c = api.clone();
                        let rpc_c = rpc.clone();
                        let sig_c = signer.clone();
                        let cb_c = cb_tx.clone();
                        let txl = tx_lock.clone();
                        let slug_c = r.round_slug.clone();
                        let cond_c = r.condition_id.clone();
                        let yb = r.is_yield_bearing;
                        r.sl_inflight_until_ms = ts_m + SL_INFLIGHT_TIMEOUT_MS;

                        tokio::spawn(async move {
                            // Step 1: Cancel all resting orders & sweep
                            if !c_ids.is_empty() {
                                let ack = ex_c.cancel_fast_3x(&c_ids).await;
                                let _ = cb_c.send(ExecEvent::Cancelled { order_hashes: c_hashes, ack }).await;
                            }
                            emergency_sweep_open_orders(&api_c, &ex_c).await;

                            // Step 2: Merge balanced pairs (callback updates accounting only on success)
                            if pairs >= 1.0 {
                                let _g = txl.lock().await;
                                match rpc_c.merge_positions(&sig_c, &cond_c, f64_to_wei(pairs), yb).await {
                                    Ok(txh) => {
                                        info!(pairs = pairs, tx = %txh, "30s exit: merged pairs back to USDT");
                                        let _ = cb_c.send(ExecEvent::MergeDone { round_slug: slug_c, pairs, ok: true }).await;
                                    }
                                    Err(e) => {
                                        warn!(pairs = pairs, err = %e, "30s exit merge failed (will settle at expiry)");
                                        let _ = cb_c.send(ExecEvent::MergeDone { round_slug: slug_c, pairs, ok: false }).await;
                                    }
                                }
                            }

                            // Step 3: Flatten any remaining unhedged exposure via warm H2 IOC
                            if net.abs() >= 0.99 {
                                let (outcome, qty) = if net > 0.0 {
                                    (Outcome::Up, net.floor())
                                } else {
                                    (Outcome::Down, net.abs().floor())
                                };
                                execute_ioc_sl_exit(outcome, qty, m_c, b_rx, ex_c, rpc_c, sig_c, cb_c).await;
                            }
                        });
                    }
                    continue;
                }

                // D) Unconditional Round MTM Loss Circuit Breaker (checked every 50ms!)
                if !r.chop_paused && r.mtm_pnl(up_mid) <= -MAX_ROUND_LOSS_USD {
                    r.chop_paused = true;
                    warn!(
                        slug = %r.round_slug, mtm_pnl = r2(r.mtm_pnl(up_mid)), sl_count = r.sl_count,
                        "ROUND LOSS CAP HIT — pausing quoting for rest of round"
                    );
                    cancel_all_open_3x(&mut open_orders, &exec, &cb_tx, Some(r));
                }

                // E) TIGHT STOP-LOSS (3.0c hard after 800ms / 4.5c flash / 25s stale >= 1.5c)
                let net = r.net_unhedged();
                let sl_ready = r.sl_pending_hash.is_none() && ts_m >= r.sl_inflight_until_ms;
                if net.abs() >= 0.99 && sl_ready {
                    let adverse_c = if net > 0.0 {
                        (r.unhedged_avg_up_mid - up_mid) * 100.0
                    } else {
                        (up_mid - r.unhedged_avg_up_mid) * 100.0
                    };
                    let stuck_ms = r.unhedged_since_ms.map(|t0| ts_m - t0).unwrap_or(0);
                    let since_fill_ms = ts_m - r.last_fill_ms;
                    let trigger_flash = adverse_c >= TIGHT_FLASH_SL_CENTS;
                    let trigger_hard = adverse_c >= TIGHT_HARD_SL_CENTS && since_fill_ms >= POST_FILL_GRACE_MS;
                    let trigger_stale = stuck_ms >= TIGHT_STALE_MS && adverse_c >= TIGHT_STALE_CENTS;

                    if trigger_flash || trigger_hard || trigger_stale {
                        let (outcome, qty) = if net > 0.0 {
                            (Outcome::Up, net.floor())
                        } else {
                            (Outcome::Down, net.abs().floor())
                        };
                        r.sl_count += 1;
                        r.sl_inflight_until_ms = ts_m + SL_INFLIGHT_TIMEOUT_MS;
                        // Fix #3: 15s cooldown on the losing side so we don't immediately buy the falling knife again!
                        match outcome {
                            Outcome::Up => r.sl_cool_up_until_ms = ts_m + POST_SL_SIDE_COOLDOWN_MS,
                            Outcome::Down => r.sl_cool_dn_until_ms = ts_m + POST_SL_SIDE_COOLDOWN_MS,
                        }
                        push_event(&mut recent_events, "STOP_LOSS", format!("SL #{} on {} ({:.0} sh): -{:.1}c against us (15s cooldown on {} side)", r.sl_count, outcome.as_str(), qty, adverse_c, outcome.as_str()));
                        warn!(
                            outcome = outcome.as_str(), qty = qty, adverse_c = r2(adverse_c),
                            sl_count = r.sl_count, stuck_s = stuck_ms / 1000,
                            "TIGHT STOP-LOSS TRIGGERED"
                        );

                        // Cancel ALL resting SELL orders on that outcome via 3x IPv4 so shares unlock!
                        let mut unlock_ids = Vec::new();
                        let mut unlock_hashes = Vec::new();
                        let mut had_pending_sell = false;
                        for (oh, ord) in open_orders.iter_mut() {
                            if ord.outcome == outcome && ord.side == Side::Sell {
                                if ord.pending_cancel {
                                    had_pending_sell = true;
                                } else {
                                    ord.pending_cancel = true;
                                    if let Some(ref oid) = ord.order_id {
                                        unlock_hashes.push(oh.clone());
                                        unlock_ids.push(oid.clone());
                                    }
                                }
                            }
                        }
                        let ex_c = exec.clone();
                        let cb_c = cb_tx.clone();
                        let m_c = m.clone();
                        let b_rx = book_rx.clone();
                        let rpc_c = rpc.clone();
                        let sig_c = signer.clone();
                        tokio::spawn(async move {
                            if !unlock_ids.is_empty() {
                                let ack = ex_c.cancel_fast_3x(&unlock_ids).await;
                                let _ = cb_c.send(ExecEvent::Cancelled { order_hashes: unlock_hashes, ack }).await;
                            } else if had_pending_sell {
                                tokio::time::sleep(Duration::from_millis(30)).await;
                            }
                            execute_ioc_sl_exit(outcome, qty, m_c, b_rx, ex_c, rpc_c, sig_c, cb_c).await;
                        });

                        if r.sl_count >= MAX_SL_PER_ROUND {
                            r.chop_paused = true;
                            push_event(&mut recent_events, "CHOP_HALT", format!("Paused round after {} Stop-Losses to prevent further loss", r.sl_count));
                            warn!(
                                slug = %r.round_slug, sl_count = r.sl_count,
                                "CHOP CIRCUIT BREAKER TRIPPED (4 SLs) — pausing quoting for rest of round"
                            );
                            cancel_all_open_3x(&mut open_orders, &exec, &cb_tx, Some(r));
                        }
                        continue;
                    }
                }

                // F) Chop circuit breaker, rate-limit, or 401 refresh pause
                if r.chop_paused || exec.is_paused() {
                    continue;
                }

                // G) Quoting / Re-quoting Loop
                if ts_m < spike_pause_until_ms || ts_m - last_requote_ms < REQUOTE_COOLDOWN_MS {
                    continue;
                }
                last_requote_ms = ts_m;

                fair_up = compute_live_fair_up(
                    latest_spot, latest_perp, m.strike_price, rem_sec_f, sigma_eff,
                    basis_ema, &calm_anchor, last_v8_nudge, up_mid,
                );

                let d_perp_500 = delta_bps(
                    &perp_hist, ts_m, 500,
                    if latest_perp > 1000.0 { latest_perp } else { latest_spot },
                );
                let bn_perp_cvd_1s: f64 = perp_agg_1s.iter().map(|(_, s, _)| *s).sum();
                let bybit_d = fresh_venue_d500(&bybit_rx, ts_m);
                let okx_d = fresh_venue_d500(&okx_rx, ts_m);
                let xvenue_hot = bybit_d.abs() >= 0.70 && okx_d.abs() >= 0.70 && (bybit_d.signum() == okx_d.signum());
                let book_imb = book.depth5_imbalance(true);

                // Red regime -> 3x IPv4 cancel all!
                let is_red = risk_flag || surge_flag || d_perp_500.abs() >= 0.55 || bn_perp_cvd_1s.abs() >= 200_000.0 || xvenue_hot;
                if is_red || book.yes_bid() <= 0.04 || book.yes_ask() >= 0.96 || book.yes_ask() <= book.yes_bid() {
                    regime = if risk_flag { "RED_V81_RISK".into() } else if surge_flag { "RED_V81_SURGE".into() } else { "RED_FLOW_PAUSE".into() };
                    if !open_orders.is_empty() {
                        cancel_all_open_3x(&mut open_orders, &exec, &cb_tx, Some(r));
                    }
                    continue;
                }

                let yellow_up = latest_perp_obi5 >= 0.45 || book_imb >= 0.55 || d_perp_500 >= 0.30;
                let yellow_dn = latest_perp_obi5 <= -0.45 || book_imb <= -0.55 || d_perp_500 <= -0.30;
                let (w_up_s, w_up_b, w_dn_s, w_dn_b) = if yellow_up {
                    regime = "YELLOW_UP_FLOW".into();
                    (2, 0, 0, 2)
                } else if yellow_dn {
                    regime = "YELLOW_DN_FLOW".into();
                    (0, 2, 2, 0)
                } else {
                    regime = "GREEN_CALM".into();
                    (0, 0, 0, 0)
                };

                let unwind_long_up = net >= 1.5;
                let unwind_long_dn = net <= -1.5;
                let up_skew_c = (-(net / 2.0).round() as i32).clamp(-3, 3);
                let dn_skew_c = -up_skew_c;

                // Fix #1 (No double same-direction bets!) + Fix #3 (15s post-SL cooldown on losing side!)
                let max_net = MAX_NET_UNHEDGED_CAP.min(r.split_usd.max(3.0));
                let up_risk_room = if unwind_long_up { 0.0 } else { (max_net - net).max(0.0) };
                let dn_risk_room = if unwind_long_dn { 0.0 } else { (max_net + net).max(0.0) };

                // Bearish direction = SELL UP or BUY DN (NEVER double-stack both at once!)
                let bear_cool = ts_m < r.sl_cool_dn_until_ms;
                let (sell_up_sh, buy_dn_cap) = if unwind_long_up {
                    let u = net.ceil().max(2.0);
                    let su = r.up_shares.min(u);
                    (su, (u - su).max(0.0).min(dn_risk_room))
                } else if bear_cool {
                    (0.0, 0.0)
                } else if r.up_shares >= 2.0 {
                    // Already have UP shares to SELL -> do NOT also place BUY DN!
                    (r.up_shares.min(dn_risk_room), 0.0)
                } else {
                    (0.0, dn_risk_room)
                };

                // Bullish direction = SELL DN or BUY UP (NEVER double-stack both at once!)
                let bull_cool = ts_m < r.sl_cool_up_until_ms;
                let (sell_dn_sh, buy_up_cap) = if unwind_long_dn {
                    let u = net.abs().ceil().max(2.0);
                    let sd = r.dn_shares.min(u);
                    (sd, (u - sd).max(0.0).min(up_risk_room))
                } else if bull_cool {
                    (0.0, 0.0)
                } else if r.dn_shares >= 2.0 {
                    // Already have DN shares to SELL -> do NOT also place BUY UP!
                    (r.dn_shares.min(up_risk_room), 0.0)
                } else {
                    (0.0, up_risk_room)
                };

                // Bound BUY budgets by live tracked free USDT (minus locked open BUY orders)
                let locked_buy_usd: f64 = open_orders
                    .values()
                    .filter(|o| o.side == Side::Buy && !o.pending_cancel)
                    .map(|o| o.remaining_qty() * cents_to_price(o.price_c))
                    .sum();
                let free_per_side = (r.free_buy_usdt(locked_buy_usd) * 0.48).min(buy_budget_per_side);

                let up_bid_c = price_to_cents(book.yes_bid());
                let up_ask_c = price_to_cents(book.yes_ask());
                let dn_bid_c = (100 - up_ask_c).clamp(1, 98);
                let dn_ask_c = (100 - up_bid_c).clamp(2, 99);
                let fair_dn = (1.0 - fair_up).clamp(0.015, 0.985);

                let mut targets: Vec<(String, Outcome, Side, i32, u64)> = Vec::with_capacity(12);
                for (sk, pc, q) in build_ladder_targets(Outcome::Up, Side::Sell, fair_up, up_bid_c, up_ask_c, w_up_s, up_skew_c, sell_up_sh, 0.0, unwind_long_up) {
                    targets.push((sk, Outcome::Up, Side::Sell, pc, q));
                }
                for (sk, pc, q) in build_ladder_targets(Outcome::Down, Side::Sell, fair_dn, dn_bid_c, dn_ask_c, w_dn_s, dn_skew_c, sell_dn_sh, 0.0, unwind_long_dn) {
                    targets.push((sk, Outcome::Down, Side::Sell, pc, q));
                }
                for (sk, pc, q) in build_ladder_targets(Outcome::Up, Side::Buy, fair_up, up_bid_c, up_ask_c, w_up_b, up_skew_c, buy_up_cap, free_per_side, unwind_long_dn) {
                    targets.push((sk, Outcome::Up, Side::Buy, pc, q));
                }
                for (sk, pc, q) in build_ladder_targets(Outcome::Down, Side::Buy, fair_dn, dn_bid_c, dn_ask_c, w_dn_b, dn_skew_c, buy_dn_cap, free_per_side, unwind_long_up) {
                    targets.push((sk, Outcome::Down, Side::Buy, pc, q));
                }

                // Diff against existing open orders: keep unchanged orders to preserve queue priority!
                let target_map: HashMap<&str, (Outcome, Side, i32, u64)> = targets
                    .iter()
                    .map(|(sk, o, s, pc, q)| (sk.as_str(), (*o, *s, *pc, *q)))
                    .collect();

                let mut cancel_hashes = Vec::new();
                let mut cancel_ids = Vec::new();
                let mut kept_slots: HashSet<String> = HashSet::new();
                let mut blocked_sides: HashSet<(Outcome, Side)> = HashSet::new();

                for (oh, ord) in open_orders.iter_mut() {
                    if ord.pending_cancel {
                        blocked_sides.insert((ord.outcome, ord.side));
                        continue;
                    }
                    let keep = target_map
                        .get(ord.slot_key.as_str())
                        .map(|&(o, s, pc, q)| {
                            o == ord.outcome
                                && s == ord.side
                                && (pc - ord.price_c).abs() == 0
                                && (q as f64 - ord.remaining_qty()).abs() <= 0.5
                        })
                        .unwrap_or(false);
                    if keep {
                        kept_slots.insert(ord.slot_key.clone());
                    } else {
                        ord.pending_cancel = true;
                        blocked_sides.insert((ord.outcome, ord.side));
                        // Strictly 1:1 cancel_hashes vs cancel_ids!
                        if let Some(ref oid) = ord.order_id {
                            cancel_hashes.push(oh.clone());
                            cancel_ids.push(oid.clone());
                        }
                    }
                }

                if !cancel_ids.is_empty() {
                    r.orders_cancelled += cancel_ids.len() as u32;
                    let ex = exec.clone();
                    let cb = cb_tx.clone();
                    tokio::spawn(async move {
                        let ack = ex.cancel_fast_3x(&cancel_ids).await;
                        let _ = cb.send(ExecEvent::Cancelled { order_hashes: cancel_hashes, ack }).await;
                    });
                }

                // Place new/changed slots ONLY on (outcome, side) with NO in-flight cancels!
                // (Prevents share-locking errors on SELL and double-BUY exposure!)
                let to_place: Vec<(String, Outcome, Side, i32, u64)> = targets
                    .into_iter()
                    .filter(|(sk, o, s, _, _)| !kept_slots.contains(sk) && !blocked_sides.contains(&(*o, *s)))
                    .collect();
                let allow_2x = to_place.len() <= 3;
                let now_sec = (ts_m / 1000) as u64;

                for (sk, outcome, side, pc, qty) in to_place {
                    let key = PreSignKey {
                        market_id: m.market_id,
                        outcome,
                        side,
                        price_c: pc,
                        qty_int: qty,
                    };
                    let payload_opt = presigned.pop(&key, now_sec).or_else(|| {
                        let raw_qty_wei = U256::from(qty) * U256::from(WEI_ONE);
                        let amts = compute_limit_order_amounts(side.to_order_side(), pc as u64, raw_qty_wei).ok()?;
                        let signed = signer
                            .build_and_sign_market_order(
                                side.to_order_side(),
                                m.token_id(outcome.is_yes()),
                                amts.maker_amount_wei,
                                amts.taker_amount_wei,
                                m.fee_rate_bps,
                                m.is_neg_risk,
                                m.is_yield_bearing,
                                now_sec,
                                None,
                            )
                            .ok()?;
                        Some(PreSignedPayload {
                            order_hash: signed.hash.to_lowercase(),
                            body_json: build_limit_order_body(&signed, amts.price_per_share_wei),
                            created_unix_sec: now_sec,
                        })
                    });

                    if let Some(p) = payload_opt {
                        order_meta.insert(
                            p.order_hash.clone(),
                            OrderMeta {
                                market_id: m.market_id,
                                outcome,
                                side,
                                fallback_px: cents_to_price(pc),
                                orig_qty: qty as f64,
                                accounted_qty: 0.0,
                                is_sl: false,
                            },
                        );
                        open_orders.insert(
                            p.order_hash.clone(),
                            LiveOrder {
                                order_hash: p.order_hash.clone(),
                                order_id: None,
                                slot_key: sk.clone(),
                                outcome,
                                side,
                                price_c: pc,
                                orig_qty: qty as f64,
                                filled_qty: 0.0,
                                placed_ms: ts_m,
                                pending_cancel: false,
                            },
                        );
                        let ex = exec.clone();
                        let cb = cb_tx.clone();
                        let oh = p.order_hash;
                        let body = p.body_json;
                        let mid = m.market_id;
                        tokio::spawn(async move {
                            let ack = ex.place_limit_fast(body, oh.clone(), allow_2x).await;
                            let _ = cb
                                .send(ExecEvent::Placed {
                                    market_id: mid,
                                    order_hash: oh,
                                    slot_key: sk,
                                    outcome,
                                    side,
                                    price_c: pc,
                                    qty: qty as f64,
                                    ack,
                                })
                                .await;
                        });
                    }
                }
            }
        }
    }

    info!("mm_live_bot shut down cleanly.");
    Ok(())
}
