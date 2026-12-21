#![recursion_limit = "256"]
//! Continuous 1-Second Predict.fun 5m BTC Fair Bid/Ask Predictor (V2: Calm-Anchor + 400ms Scoring + Median IV + Perp45)
//!
//! - Scans continuously every 1 second (no gaps, whether BTC moved or stayed flat).
//! - Uses Binance Spot + Binance Perp + Predict.fun live orderbook WebSockets (TCP_NODELAY).
//! - 4 anti-spike fixes to push errors under 3c:
//!   1. Calm-Only Anchor: never overwrites anchor/vol/offset with a stale mid-spike Predict.fun book.
//!   2. +400ms Post-Reprice Scoring: scores prediction at t+400ms (after Predict.fun's ~105-350ms maker lag).
//!   3. 45% Basis-Adjusted Perp + Median-of-5 Calm Implied Volatility (no single-tick vol whipsaw).
//!   4. Endgame 12s time floor + Live Online Residual SGD/Ridge AI.
//! - Logs every scan to Neon Postgres (`surge_continuous_ticks`) and updates `cross_live_state` (`payload.surge_ai`).

use anyhow::{anyhow, Result};
use live_bot::feeds::{run_binance_feed, run_market_discovery, run_predict_ws};
use live_bot::secrets;
use live_bot::types::{now_ms, FeedEvent, LiveMarketMeta, PredictBook};
use reqwest::Client;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::time::Duration;
use tokio::sync::{mpsc, watch};
use tracing::{info, warn};
use url::Url;

mod trained_gbdt;

const SEC_PER_YEAR: f64 = 365.0 * 86_400.0;
const EVAL_DELAY_MS: i64 = 200;
const MODEL_VER: &str = "V8";

/// Background Bybit/OKX perp feed -> publishes the latest 500ms move (bp). 0.0 if feed down.
fn spawn_venue_feed(venue: &'static str) -> tokio::sync::watch::Receiver<f64> {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;
    let (tx, rx) = tokio::sync::watch::channel(0.0f64);
    tokio::spawn(async move {
        loop {
            let (url, sub) = if venue == "bybit" {
                ("wss://stream.bybit.com/v5/public/linear", r#"{"op":"subscribe","args":["orderbook.1.BTCUSDT"]}"#)
            } else {
                ("wss://ws.okx.com:8443/ws/v5/public", r#"{"op":"subscribe","args":[{"channel":"bbo-tbt","instId":"BTC-USDT-SWAP"}]}"#)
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
                        let past = hist.iter().rev().find(|(t0, _)| now - *t0 >= 500).map(|(_, m)| *m);
                        if let Some(p) = past {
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

#[derive(Clone)]
struct NeonClient {
    http: Client,
    endpoint: String,
    conn_str: String,
}

impl NeonClient {
    fn new(db_url: &str) -> Result<Self> {
        let trimmed = db_url.trim();
        let parsed = Url::parse(trimmed)?;
        let host = parsed
            .host_str()
            .ok_or_else(|| anyhow!("Missing host in DATABASE_URL"))?;
        let endpoint = format!("https://{}/sql", host);
        let http = Client::builder().timeout(Duration::from_secs(15)).build()?;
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
            CREATE TABLE IF NOT EXISTS surge_continuous_ticks (
                id BIGSERIAL PRIMARY KEY,
                ts_ms BIGINT NOT NULL,
                round_slug TEXT NOT NULL,
                rem_sec INTEGER NOT NULL,
                btc_spot DOUBLE PRECISION NOT NULL,
                btc_perp DOUBLE PRECISION NOT NULL,
                strike_price DOUBLE PRECISION NOT NULL,
                sigma_iv DOUBLE PRECISION NOT NULL,
                pred_mid DOUBLE PRECISION NOT NULL,
                pred_up_bid DOUBLE PRECISION NOT NULL,
                pred_up_ask DOUBLE PRECISION NOT NULL,
                pred_dn_bid DOUBLE PRECISION NOT NULL,
                pred_dn_ask DOUBLE PRECISION NOT NULL,
                actual_up_bid DOUBLE PRECISION NOT NULL,
                actual_up_ask DOUBLE PRECISION NOT NULL,
                actual_dn_bid DOUBLE PRECISION NOT NULL,
                actual_dn_ask DOUBLE PRECISION NOT NULL,
                err_mid_c DOUBLE PRECISION NOT NULL,
                err_up_bid_c DOUBLE PRECISION NOT NULL,
                err_up_ask_c DOUBLE PRECISION NOT NULL,
                within_1c BOOLEAN NOT NULL,
                within_2c BOOLEAN NOT NULL,
                exact_hit BOOLEAN NOT NULL,
                inside_spread BOOLEAN NOT NULL,
                price_changed BOOLEAN NOT NULL,
                shield_paused BOOLEAN NOT NULL,
                ai_nudge_c DOUBLE PRECISION NOT NULL DEFAULT 0.0
            );
            "#,
            vec![],
        )
        .await?;

        self.exec(
            "CREATE INDEX IF NOT EXISTS idx_surge_cont_ts ON surge_continuous_ticks (ts_ms DESC);",
            vec![],
        )
        .await?;

        // Safe additive migrations for Formula-vs-AI comparison, Risk Alarm, and Book Depth
        for ddl in [
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS base_pred_mid DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS base_err_mid_c DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS risk_score DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS risk_flag BOOLEAN NOT NULL DEFAULT FALSE;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS book_imbalance DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS up_bid_usd DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS up_ask_usd DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS surge_prob DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS surge_flag BOOLEAN NOT NULL DEFAULT FALSE;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS bn_spot_obi5 DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS bn_perp_obi5 DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS bn_spot_cvd_1s DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS bn_perp_cvd_1s DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS bn_perp_vol_1s DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS d_perp_500_bp DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS d_spot_500_bp DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS model_ver TEXT;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS bybit_d500_bp DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS okx_d500_bp DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS xvenue_lead_bp DOUBLE PRECISION;",
            "ALTER TABLE surge_continuous_ticks ADD COLUMN IF NOT EXISTS venue_agree INTEGER;",
        ] {
            self.exec(ddl, vec![]).await?;
        }

        self.exec(
            r#"
            CREATE TABLE IF NOT EXISTS cross_live_state (
                id INTEGER PRIMARY KEY,
                updated_ts_ms BIGINT NOT NULL,
                payload JSONB NOT NULL
            );
            "#,
            vec![],
        )
        .await?;

        Ok(())
    }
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
    // Fix 4: 4s endgame time floor prevents premature 1c/99c slamming in last seconds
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
    if base <= 0.0 {
        0.0
    } else {
        ((cur - base) / base) * 10_000.0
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

struct OnlineResidualAi {
    w: [f64; 4],
    samples: u64,
}

impl OnlineResidualAi {
    fn new() -> Self {
        Self {
            w: [0.0; 4],
            samples: 0,
        }
    }

    fn predict(&self, feats: [f64; 4]) -> f64 {
        if self.samples < 30 {
            return 0.0;
        }
        let mut out = 0.0;
        for i in 0..4 {
            out += self.w[i] * feats[i];
        }
        out.clamp(-0.018, 0.018)
    }

    fn update(&mut self, feats: [f64; 4], target_residual: f64) {
        let y = target_residual.clamp(-0.04, 0.04);
        let mut pred = 0.0;
        for i in 0..4 {
            pred += self.w[i] * feats[i];
        }
        let err = y - pred;
        let lr = 0.004;
        let l2 = 0.002;
        for i in 0..4 {
            self.w[i] = (self.w[i] + lr * (err * feats[i] - l2 * self.w[i])).clamp(-0.025, 0.025);
        }
        self.samples += 1;
    }
}

struct CalmAnchor {
    mid: f64,
    s_eff: f64,
    rem_sec: f64,
    spread: f64,
    updated_ms: i64,
}

struct PendingEval {
    ts_ms: i64,
    eval_at_ms: i64,
    round_slug: String,
    rem_sec: i32,
    btc_spot: f64,
    btc_perp: f64,
    strike_price: f64,
    sigma_iv: f64,
    pred_mid: f64,
    pred_up_bid: f64,
    pred_up_ask: f64,
    pred_dn_bid: f64,
    pred_dn_ask: f64,
    book_mid_t0: f64,
    shield_paused: bool,
    ai_feats: [f64; 4],
    ai_nudge: f64,
    base_pred: f64,
    risk_score: f64,
    risk_flag: bool,
    book_imbalance: f64,
    up_bid_usd: f64,
    up_ask_usd: f64,
    surge_prob: f64,
    surge_flag: bool,
    bn_spot_obi5: f64,
    bn_perp_obi5: f64,
    bn_spot_cvd_1s: f64,
    bn_perp_cvd_1s: f64,
    bn_perp_vol_1s: f64,
    d_perp_500_bp: f64,
    d_spot_500_bp: f64,
    bybit_d500_bp: f64,
    okx_d500_bp: f64,
    xvenue_lead_bp: f64,
    venue_agree: i32,
}

#[derive(Clone)]
struct ScoredTickRow {
    ts_ms: i64,
    round_slug: String,
    rem_sec: i32,
    btc_spot: f64,
    btc_perp: f64,
    strike_price: f64,
    sigma_iv: f64,
    pred_mid: f64,
    pred_up_bid: f64,
    pred_up_ask: f64,
    pred_dn_bid: f64,
    pred_dn_ask: f64,
    actual_up_bid: f64,
    actual_up_ask: f64,
    actual_dn_bid: f64,
    actual_dn_ask: f64,
    err_mid_c: f64,
    err_up_bid_c: f64,
    err_up_ask_c: f64,
    within_1c: bool,
    within_2c: bool,
    exact_hit: bool,
    inside_spread: bool,
    price_changed: bool,
    shield_paused: bool,
    ai_nudge_c: f64,
    base_pred_mid: f64,
    base_err_mid_c: f64,
    risk_score: f64,
    risk_flag: bool,
    book_imbalance: f64,
    up_bid_usd: f64,
    up_ask_usd: f64,
    surge_prob: f64,
    surge_flag: bool,
    bn_spot_obi5: f64,
    bn_perp_obi5: f64,
    bn_spot_cvd_1s: f64,
    bn_perp_cvd_1s: f64,
    bn_perp_vol_1s: f64,
    d_perp_500_bp: f64,
    d_spot_500_bp: f64,
    bybit_d500_bp: f64,
    okx_d500_bp: f64,
    xvenue_lead_bp: f64,
    venue_agree: i32,
}

struct RunningStats {
    total: u64,
    sum_abs_mid_c: f64,
    sum_abs_bid_c: f64,
    sum_abs_ask_c: f64,
    within_1c: u64,
    within_2c: u64,
    within_3c: u64,
    exact_hit: u64,
    inside_spread: u64,
    moved_total: u64,
    moved_within_1c: u64,
    moved_sum_abs_c: f64,
    flat_total: u64,
    flat_within_1c: u64,
    safe_total: u64,
    safe_sum_abs_c: f64,
    safe_within_1c: u64,
    safe_exact_hit: u64,
    shield_paused_cnt: u64,
}

impl RunningStats {
    fn new() -> Self {
        Self {
            total: 0,
            sum_abs_mid_c: 0.0,
            sum_abs_bid_c: 0.0,
            sum_abs_ask_c: 0.0,
            within_1c: 0,
            within_2c: 0,
            within_3c: 0,
            exact_hit: 0,
            inside_spread: 0,
            moved_total: 0,
            moved_within_1c: 0,
            moved_sum_abs_c: 0.0,
            flat_total: 0,
            flat_within_1c: 0,
            safe_total: 0,
            safe_sum_abs_c: 0.0,
            safe_within_1c: 0,
            safe_exact_hit: 0,
            shield_paused_cnt: 0,
        }
    }

    fn record(&mut self, r: &ScoredTickRow) {
        self.total += 1;
        let abs_mid = r.err_mid_c.abs();
        self.sum_abs_mid_c += abs_mid;
        self.sum_abs_bid_c += r.err_up_bid_c.abs();
        self.sum_abs_ask_c += r.err_up_ask_c.abs();
        if r.within_1c {
            self.within_1c += 1;
        }
        if r.within_2c {
            self.within_2c += 1;
        }
        if abs_mid <= 3.0 + 1e-6 {
            self.within_3c += 1;
        }
        if r.exact_hit {
            self.exact_hit += 1;
        }
        if r.inside_spread {
            self.inside_spread += 1;
        }
        if r.price_changed {
            self.moved_total += 1;
            self.moved_sum_abs_c += abs_mid;
            if r.within_1c {
                self.moved_within_1c += 1;
            }
        } else {
            self.flat_total += 1;
            if r.within_1c {
                self.flat_within_1c += 1;
            }
        }
        if r.shield_paused {
            self.shield_paused_cnt += 1;
        } else {
            self.safe_total += 1;
            self.safe_sum_abs_c += abs_mid;
            if r.within_1c {
                self.safe_within_1c += 1;
            }
            if r.exact_hit {
                self.safe_exact_hit += 1;
            }
        }
    }
}

async fn flush_batch(neon: &NeonClient, batch: &[ScoredTickRow]) -> Result<()> {
    if batch.is_empty() {
        return Ok(());
    }
    let mut query = String::from(
        "INSERT INTO surge_continuous_ticks (ts_ms, round_slug, rem_sec, btc_spot, btc_perp, strike_price, sigma_iv, pred_mid, pred_up_bid, pred_up_ask, pred_dn_bid, pred_dn_ask, actual_up_bid, actual_up_ask, actual_dn_bid, actual_dn_ask, err_mid_c, err_up_bid_c, err_up_ask_c, within_1c, within_2c, exact_hit, inside_spread, price_changed, shield_paused, ai_nudge_c, base_pred_mid, base_err_mid_c, risk_score, risk_flag, book_imbalance, up_bid_usd, up_ask_usd, surge_prob, surge_flag, bn_spot_obi5, bn_perp_obi5, bn_spot_cvd_1s, bn_perp_cvd_1s, bn_perp_vol_1s, d_perp_500_bp, d_spot_500_bp, model_ver, bybit_d500_bp, okx_d500_bp, xvenue_lead_bp, venue_agree) VALUES ",
    );
    let mut params: Vec<Value> = Vec::with_capacity(batch.len() * 47);
    for (idx, r) in batch.iter().enumerate() {
        if idx > 0 {
            query.push_str(", ");
        }
        let base = idx * 47;
        query.push('(');
        for col in 1..=47 {
            if col > 1 {
                query.push(',');
            }
            query.push_str(&format!("${}", base + col));
        }
        query.push(')');

        params.push(json!(r.ts_ms));
        params.push(json!(r.round_slug));
        params.push(json!(r.rem_sec));
        params.push(json!(r.btc_spot));
        params.push(json!(r.btc_perp));
        params.push(json!(r.strike_price));
        params.push(json!(r.sigma_iv));
        params.push(json!(r.pred_mid));
        params.push(json!(r.pred_up_bid));
        params.push(json!(r.pred_up_ask));
        params.push(json!(r.pred_dn_bid));
        params.push(json!(r.pred_dn_ask));
        params.push(json!(r.actual_up_bid));
        params.push(json!(r.actual_up_ask));
        params.push(json!(r.actual_dn_bid));
        params.push(json!(r.actual_dn_ask));
        params.push(json!(r.err_mid_c));
        params.push(json!(r.err_up_bid_c));
        params.push(json!(r.err_up_ask_c));
        params.push(json!(r.within_1c));
        params.push(json!(r.within_2c));
        params.push(json!(r.exact_hit));
        params.push(json!(r.inside_spread));
        params.push(json!(r.price_changed));
        params.push(json!(r.shield_paused));
        params.push(json!(r.ai_nudge_c));
        params.push(json!(r.base_pred_mid));
        params.push(json!(r.base_err_mid_c));
        params.push(json!(r.risk_score));
        params.push(json!(r.risk_flag));
        params.push(json!(r.book_imbalance));
        params.push(json!(r.up_bid_usd));
        params.push(json!(r.up_ask_usd));
        params.push(json!(r.surge_prob));
        params.push(json!(r.surge_flag));
        params.push(json!(r.bn_spot_obi5));
        params.push(json!(r.bn_perp_obi5));
        params.push(json!(r.bn_spot_cvd_1s));
        params.push(json!(r.bn_perp_cvd_1s));
        params.push(json!(r.bn_perp_vol_1s));
        params.push(json!(r.d_perp_500_bp));
        params.push(json!(r.d_spot_500_bp));
        params.push(json!(MODEL_VER));
        params.push(json!(r.bybit_d500_bp));
        params.push(json!(r.okx_d500_bp));
        params.push(json!(r.xvenue_lead_bp));
        params.push(json!(r.venue_agree));
    }
    neon.exec(&query, params).await?;
    Ok(())
}

async fn push_live_state(neon: &NeonClient, surge_ai_obj: Value, ts_ms: i64) -> Result<()> {
    let patch = json!({ "surge_ai": surge_ai_obj });
    neon.exec(
        r#"
        INSERT INTO cross_live_state (id, updated_ts_ms, payload)
        VALUES (1, $1, $2::jsonb)
        ON CONFLICT (id) DO UPDATE SET
            updated_ts_ms = EXCLUDED.updated_ts_ms,
            payload = COALESCE(cross_live_state.payload, '{}'::jsonb) || EXCLUDED.payload;
        "#,
        vec![json!(ts_ms), json!(patch.to_string())],
    )
    .await?;
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let _ = rustls::crypto::ring::default_provider().install_default();

    info!("Starting surge_continuous_bot V7 (Pure-Anchor + 38f Real-Live GBDT + Bybit/OKX recorder)");

    let neon = NeonClient::new(secrets::DATABASE_URL)?;
    neon.ensure_schema().await?;
    info!("Neon schema verified (surge_continuous_ticks + cross_live_state)");

    let (tx, mut rx) = mpsc::channel::<FeedEvent>(4096);
    let (market_watch_tx, market_watch_rx) = watch::channel::<Option<u64>>(None);
    let (spot_watch_tx, spot_watch_rx) = watch::channel::<f64>(0.0);
    let (_jwt_watch_tx, jwt_watch_rx) = watch::channel::<String>(String::new());

    tokio::spawn(run_binance_feed(false, tx.clone()));
    tokio::spawn(run_binance_feed(true, tx.clone()));
    tokio::spawn(run_market_discovery(tx.clone(), market_watch_tx, spot_watch_rx));
    tokio::spawn(run_predict_ws(tx.clone(), market_watch_rx, jwt_watch_rx));

    let mut latest_spot: f64 = 0.0;
    let mut latest_perp: f64 = 0.0;
    let bybit_rx = spawn_venue_feed("bybit");
    let okx_rx = spawn_venue_feed("okx");
    let mut latest_spot_obi5: f64 = 0.0;
    let mut latest_perp_obi5: f64 = 0.0;
    let mut spot_agg_1s: VecDeque<(i64, f64)> = VecDeque::with_capacity(256);
    let mut perp_agg_1s: VecDeque<(i64, f64, f64)> = VecDeque::with_capacity(256);
    let mut spot_hist: VecDeque<(i64, f64)> = VecDeque::with_capacity(200);
    let mut perp_hist: VecDeque<(i64, f64)> = VecDeque::with_capacity(200);
    let mut last_btc_move_ms: i64 = 0;

    let mut active_market: Option<LiveMarketMeta> = None;
    let mut latest_book: Option<PredictBook> = None;

    // V2/V4.1 Pricer State
    let mut sigma_iv: f64 = 0.50;
    let mut iv_window: VecDeque<f64> = VecDeque::with_capacity(6);
    let mut rv_sq_window: VecDeque<f64> = VecDeque::with_capacity(32);
    let mut basis_ema: Option<f64> = None;
    let mut off_ema: f64 = 0.0;
    let mut calm_anchor: Option<CalmAnchor> = None;
    let mut last_scored_mid: Option<f64> = None;
    let mut last_round_slug = String::new();

    let mut pending_evals: VecDeque<PendingEval> = VecDeque::with_capacity(16);
    let mut online_ai = OnlineResidualAi::new();
    let mut stats = RunningStats::new();
    let mut db_batch: Vec<ScoredTickRow> = Vec::with_capacity(16);

    // Causal 1s feature history for trained V4 28-feature GBDT
    let mut prev_scan_spot: Option<f64> = None;
    let mut prev_scan_perp: Option<f64> = None;
    let mut perp_scan_hist: VecDeque<f64> = VecDeque::with_capacity(8);
    let mut prev_scan_mid: Option<f64> = None;
    let mut prev_prev_scan_mid: Option<f64> = None;
    let mut prev_scan_spread_c: f64 = 1.0;
    let mut last_scored_err_c: f64 = 0.0;
    let mut prev_scored_err_c: f64 = 0.0;
    let mut ema_abs_err_5s: f64 = 0.8;

    let mut scan_tick = tokio::time::interval(Duration::from_secs(1));
    let mut eval_tick = tokio::time::interval(Duration::from_millis(50));
    let mut flush_tick = tokio::time::interval(Duration::from_secs(5));
    let mut live_tick = tokio::time::interval(Duration::from_secs(2));
    let mut prune_tick = tokio::time::interval(Duration::from_secs(900));
    let mut log_tick = tokio::time::interval(Duration::from_secs(30));

    let mut last_live_pred_up_bid: Option<f64> = None;
    let mut last_live_pred_up_ask: Option<f64> = None;
    let mut last_live_pred_dn_bid: Option<f64> = None;
    let mut last_live_pred_dn_ask: Option<f64> = None;
    let mut last_live_fair_up: Option<f64> = None;
    let mut last_live_risk_score: f64 = 0.0;
    let mut last_live_risk_flag: bool = false;
    let mut last_live_surge_prob: f64 = 0.0;
    let mut last_live_surge_flag: bool = false;
    let mut last_live_book_imb: f64 = 0.0;

    loop {
        tokio::select! {
            Some(ev) = rx.recv() => {
                let ts = now_ms();
                match ev {
                    FeedEvent::BinanceSpotTick(t) => {
                        let m = t.mid();
                        if m > 1000.0 {
                            latest_spot = m;
                            let _ = spot_watch_tx.send(m);
                            spot_hist.push_back((ts, m));
                            while spot_hist.front().map(|(t0, _)| ts - *t0 > 2_000).unwrap_or(false) {
                                spot_hist.pop_front();
                            }
                            if delta_bps(&spot_hist, ts, 500, m).abs() >= 0.40 {
                                last_btc_move_ms = ts;
                            }
                        }
                    }
                    FeedEvent::BinancePerpTick(t) => {
                        let m = t.mid();
                        if m > 1000.0 {
                            latest_perp = m;
                            perp_hist.push_back((ts, m));
                            while perp_hist.front().map(|(t0, _)| ts - *t0 > 2_000).unwrap_or(false) {
                                perp_hist.pop_front();
                            }
                            if delta_bps(&perp_hist, ts, 500, m).abs() >= 0.65 {
                                last_btc_move_ms = ts;
                            }
                        }
                    }
                    FeedEvent::BinanceSpotDepth5(d) => {
                        latest_spot_obi5 = d.imbalance().clamp(-1.0, 1.0);
                    }
                    FeedEvent::BinancePerpDepth5(d) => {
                        latest_perp_obi5 = d.imbalance().clamp(-1.0, 1.0);
                    }
                    FeedEvent::BinanceSpotAgg(a) => {
                        let signed = if a.is_buyer_initiated { a.notional_usd } else { -a.notional_usd };
                        spot_agg_1s.push_back((ts, signed));
                        while spot_agg_1s.front().map(|(t0, _)| ts - *t0 > 1_000).unwrap_or(false) {
                            spot_agg_1s.pop_front();
                        }
                    }
                    FeedEvent::BinancePerpAgg(a) => {
                        let signed = if a.is_buyer_initiated { a.notional_usd } else { -a.notional_usd };
                        perp_agg_1s.push_back((ts, signed, a.notional_usd));
                        while perp_agg_1s.front().map(|(t0, _, _)| ts - *t0 > 1_000).unwrap_or(false) {
                            perp_agg_1s.pop_front();
                        }
                    }
                    FeedEvent::PredictMarket(meta) => {
                        info!(slug = %meta.round_slug, strike = meta.strike_price, "Switched active 5m BTC market");
                        active_market = Some(meta);
                    }
                    FeedEvent::PredictBook(book) => {
                        if let Some(ref m) = active_market {
                            if book.market_id == m.market_id {
                                latest_book = Some(book);
                            }
                        }
                    }
                    _ => {}
                }
            }

            // Fix 2: Score predictions at t + 400ms (after Predict.fun makers finish repricing!)
            _ = eval_tick.tick() => {
                let ts = now_ms();
                while let Some(front) = pending_evals.front() {
                    if ts < front.eval_at_ms {
                        break;
                    }
                    let ev = pending_evals.pop_front().unwrap();
                    let Some(ref m) = active_market else { continue; };
                    let Some(ref book) = latest_book else { continue; };
                    if m.round_slug != ev.round_slug {
                        continue;
                    }
                    let ub = book.yes_bid();
                    let ua = book.yes_ask();
                    if ub <= 0.005 || ua >= 0.995 || ua <= ub {
                        continue;
                    }
                    let actual_mid = 0.5 * (ub + ua);
                    let db = r2((1.0 - ua).clamp(0.01, 0.99));
                    let da = r2((1.0 - ub).clamp(0.01, 0.99));

                    let err_mid_c = r2((ev.pred_mid - actual_mid) * 100.0);
                    let base_err_mid_c = r2((ev.base_pred - actual_mid) * 100.0);
                    let err_bid_c = r2((ev.pred_up_bid - ub) * 100.0);
                    let err_ask_c = r2((ev.pred_up_ask - ua) * 100.0);
                    let within_1c = err_mid_c.abs() <= 1.0 + 1e-6;
                    let within_2c = err_mid_c.abs() <= 2.0 + 1e-6;
                    let exact_hit = (ev.pred_up_bid - ub).abs() < 1e-6 && (ev.pred_up_ask - ua).abs() < 1e-6;
                    let inside_spread = ev.pred_mid >= ub - 1e-6 && ev.pred_mid <= ua + 1e-6;
                    let price_changed = (actual_mid - ev.book_mid_t0).abs() >= 0.0049
                        || last_scored_mid.map(|pm| (actual_mid - pm).abs() >= 0.0049).unwrap_or(false);
                    last_scored_mid = Some(actual_mid);

                    // Update Online Residual AI & V4 causal base error history strictly after scoring
                    prev_scored_err_c = last_scored_err_c;
                    last_scored_err_c = base_err_mid_c.clamp(-8.0, 8.0);
                    ema_abs_err_5s = 0.75 * ema_abs_err_5s + 0.25 * base_err_mid_c.abs().min(8.0);
                    online_ai.update(ev.ai_feats, actual_mid - ev.base_pred);

                    let row = ScoredTickRow {
                        ts_ms: ev.ts_ms,
                        round_slug: ev.round_slug,
                        rem_sec: ev.rem_sec,
                        btc_spot: ev.btc_spot,
                        btc_perp: ev.btc_perp,
                        strike_price: ev.strike_price,
                        sigma_iv: ev.sigma_iv,
                        pred_mid: r4(ev.pred_mid),
                        pred_up_bid: ev.pred_up_bid,
                        pred_up_ask: ev.pred_up_ask,
                        pred_dn_bid: ev.pred_dn_bid,
                        pred_dn_ask: ev.pred_dn_ask,
                        actual_up_bid: r2(ub),
                        actual_up_ask: r2(ua),
                        actual_dn_bid: db,
                        actual_dn_ask: da,
                        err_mid_c,
                        err_up_bid_c: err_bid_c,
                        err_up_ask_c: err_ask_c,
                        within_1c,
                        within_2c,
                        exact_hit,
                        inside_spread,
                        price_changed,
                        shield_paused: ev.shield_paused,
                        ai_nudge_c: r2(ev.ai_nudge * 100.0),
                        base_pred_mid: r4(ev.base_pred),
                        base_err_mid_c,
                        risk_score: r2(ev.risk_score),
                        risk_flag: ev.risk_flag,
                        book_imbalance: r4(ev.book_imbalance),
                        up_bid_usd: r2(ev.up_bid_usd),
                        up_ask_usd: r2(ev.up_ask_usd),
                        surge_prob: r4(ev.surge_prob),
                        surge_flag: ev.surge_flag,
                        bn_spot_obi5: r4(ev.bn_spot_obi5),
                        bn_perp_obi5: r4(ev.bn_perp_obi5),
                        bn_spot_cvd_1s: r2(ev.bn_spot_cvd_1s),
                        bn_perp_cvd_1s: r2(ev.bn_perp_cvd_1s),
                        bn_perp_vol_1s: r2(ev.bn_perp_vol_1s),
                        d_perp_500_bp: r4(ev.d_perp_500_bp),
                        d_spot_500_bp: r4(ev.d_spot_500_bp),
                        bybit_d500_bp: r4(ev.bybit_d500_bp),
                        okx_d500_bp: r4(ev.okx_d500_bp),
                        xvenue_lead_bp: r4(ev.xvenue_lead_bp),
                        venue_agree: ev.venue_agree,
                    };
                    stats.record(&row);
                    db_batch.push(row);
                }
            }

            // Continuous 1-second scan (NO gaps, whether BTC moved or stayed flat)
            _ = scan_tick.tick() => {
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
                let book_mid_t0 = 0.5 * (ub + ua);
                let spread_t0 = (ua - ub).max(0.01);
                let rem_sec_f = ((m.expiry_ts_ms - ts) as f64 / 1000.0).clamp(0.0, 300.0);
                if rem_sec_f <= 1.0 || rem_sec_f > 300.0 {
                    continue;
                }

                // Reset round-local state on new 5m round
                if m.round_slug != last_round_slug {
                    last_round_slug = m.round_slug.clone();
                    off_ema = 0.0;
                    calm_anchor = None;
                    last_scored_mid = None;
                    pending_evals.clear();
                    prev_scan_spot = None;
                    prev_scan_perp = None;
                    perp_scan_hist.clear();
                    rv_sq_window.clear();
                    prev_scan_mid = None;
                    prev_prev_scan_mid = None;
                    prev_scan_spread_c = 1.0;
                    last_scored_err_c = 0.0;
                    prev_scored_err_c = 0.0;
                    ema_abs_err_5s = 0.8;
                }

                // Update 30s realized volatility floor (catches vol explosions in 5s instead of 60s!)
                if let Some(ps) = prev_scan_spot {
                    if ps > 1000.0 && latest_spot > 1000.0 {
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
                let sigma_eff = sigma_iv.max(0.85 * rv_ann).clamp(0.25, 2.00);

                // V5.1 Optimized: 75% basis-adjusted Perp + 25% Spot
                let cur_basis = perp - latest_spot;
                let b_ema_prev = basis_ema.unwrap_or(cur_basis);
                let s_eff_now = 0.25 * latest_spot + 0.75 * (perp - b_ema_prev);
                let d_spot_500 = delta_bps(&spot_hist, ts, 500, latest_spot);
                let d_perp_500 = delta_bps(&perp_hist, ts, 500, perp);
                let d_perp_1s = delta_bps(&perp_hist, ts, 1000, perp);

                // V5.1 Pure-Anchor BS (no 0.15*p_level drag, iv*0.85, relaxed dampening)
                let sigma_bs = (sigma_eff * 0.85).clamp(0.25, 2.00);
                let p_bs_now = bs_exact(s_eff_now, m.strike_price, rem_sec_f, sigma_bs);
                if let Some(ref anc) = calm_anchor {
                    let p_bs_anc = bs_exact(anc.s_eff, m.strike_price, anc.rem_sec, sigma_bs);
                    let mut d_bs = p_bs_now - p_bs_anc;
                    let big_th = 0.025; // 2.5c
                    if d_bs.abs() > big_th {
                        d_bs = d_bs.signum() * (big_th + 0.90 * (d_bs.abs() - big_th));
                    }
                    d_bs = d_bs.clamp(-0.080, 0.080);
                    let p_anchor = anc.mid + d_bs;
                    let base_pred = p_anchor.clamp(0.015, 0.985);

                    let sign_dist = if latest_spot >= m.strike_price { 1.0 } else { -1.0 };
                    let inv_sqrt_t = (1.0 / rem_sec_f.max(12.0).sqrt()) * sign_dist;
                    let book_imb = book.depth5_imbalance(true);
                    let ai_feats = [
                        1.0,
                        (d_perp_1s / 5.0).clamp(-3.0, 3.0),
                        book_imb.clamp(-1.0, 1.0),
                        inv_sqrt_t,
                    ];

                    // Build exact 14 causal features for the trained 50-tree GBDT AI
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
                    let prev_mid_val = prev_scan_mid.unwrap_or(book_mid_t0);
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
                        base_pred - 0.5,
                        gamma,
                        sigma_eff,
                        inv_sqrt_rem,
                        dist_bp,
                        basis_usd,
                        d_spot_1s_bps,
                        d_perp_1s_bps,
                        d_perp_1s_bps - d_spot_1s_bps,
                        d_perp_3s_bps,
                        last_scored_err_c,
                        prev_scan_spread_c,
                        pred_delta_c,
                        if shield_paused { 1.0 } else { 0.0 },
                        d_spot_1s_bps.abs(),
                        d_perp_1s_bps.abs(),
                        d_perp_3s_bps.abs(),
                        last_scored_err_c.abs(),
                        pred_delta_c.abs(),
                        dist_bp.abs(),
                        perp_range_5s_bp,
                        d_perp_5s_bps,
                        d_perp_1s_bps - d_perp_3s_bps / 3.0,
                        (d_perp_1s_bps - d_spot_1s_bps).abs(),
                        prev_scored_err_c,
                        ema_abs_err_5s,
                        bs_sens,
                        prev_mid_delta_c,
                        latest_spot_obi5.clamp(-1.0, 1.0),
                        latest_perp_obi5.clamp(-1.0, 1.0),
                        (bn_spot_cvd_1s / 100_000.0).clamp(-20.0, 20.0),
                        (bn_perp_cvd_1s / 100_000.0).clamp(-20.0, 20.0),
                        (bn_perp_vol_1s / 100_000.0).clamp(0.0, 50.0),
                        d_perp_500.clamp(-15.0, 15.0),
                        d_spot_500.clamp(-15.0, 15.0),
                        (bn_perp_cvd_1s / 100_000.0).clamp(-20.0, 20.0).abs()
                            / (bn_perp_vol_1s / 100_000.0).clamp(0.0, 50.0).max(1e-6),
                        d_perp_500.clamp(-15.0, 15.0) * if dist_bp >= 0.0 { 1.0 } else { -1.0 },
                        ema_abs_err_5s * perp_range_5s_bp,
                        bybit_d500.clamp(-15.0, 15.0),
                        okx_d500.clamp(-15.0, 15.0),
                        xvenue_lead.clamp(-15.0, 15.0),
                        (venue_agree as f64).clamp(0.0, 3.0),
                    ];
                    let (ai_nudge, risk_score, surge_prob) = if prev_scan_spot.is_some() {
                        (
                            trained_gbdt::predict_gbdt_residual(&gbdt_feats),
                            trained_gbdt::predict_risk_score(&gbdt_feats),
                            trained_gbdt::predict_surge_prob(&gbdt_feats),
                        )
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    let risk_flag = risk_score >= trained_gbdt::RISK_ALARM_THRESHOLD;
                    let surge_flag = surge_prob >= trained_gbdt::SURGE_PRED_THRESHOLD;
                    let up_bid_usd: f64 = book.yes_bids.iter().map(|l| l.price * l.size).sum();
                    let up_ask_usd: f64 = book.yes_asks.iter().map(|l| l.price * l.size).sum();
                    let pred_mid = (base_pred + ai_nudge).clamp(0.015, 0.985);

                    let half_s = (anc.spread * 0.5).max(0.005);
                    let pred_up_bid = ((pred_mid - half_s + 0.0050001) * 100.0).floor().clamp(1.0, 98.0) / 100.0;
                    let mut pred_up_ask = ((pred_mid + half_s - 0.0050001) * 100.0).ceil().clamp(2.0, 99.0) / 100.0;
                    if pred_up_ask <= pred_up_bid {
                        pred_up_ask = (pred_up_bid + 0.01).min(0.99);
                    }
                    let pred_up_bid = r2(pred_up_bid);
                    let pred_up_ask = r2(pred_up_ask);
                    let pred_dn_bid = r2((1.0 - pred_up_ask).clamp(0.01, 0.99));
                    let pred_dn_ask = r2((1.0 - pred_up_bid).clamp(0.01, 0.99));

                    last_live_pred_up_bid = Some(pred_up_bid);
                    last_live_pred_up_ask = Some(pred_up_ask);
                    last_live_pred_dn_bid = Some(pred_dn_bid);
                    last_live_pred_dn_ask = Some(pred_dn_ask);
                    last_live_fair_up = Some(r4(pred_mid));
                    last_live_risk_score = r2(risk_score);
                    last_live_risk_flag = risk_flag;
                    last_live_surge_prob = r4(surge_prob);
                    last_live_surge_flag = surge_flag;
                    last_live_book_imb = r4(book_imb);

                    pending_evals.push_back(PendingEval {
                        ts_ms: ts,
                        eval_at_ms: ts + EVAL_DELAY_MS,
                        round_slug: m.round_slug.clone(),
                        rem_sec: rem_sec_f.round() as i32,
                        btc_spot: r2(latest_spot),
                        btc_perp: r2(perp),
                        strike_price: r2(m.strike_price),
                        sigma_iv: r4(sigma_eff),
                        pred_mid,
                        pred_up_bid,
                        pred_up_ask,
                        pred_dn_bid,
                        pred_dn_ask,
                        book_mid_t0,
                        shield_paused,
                        ai_feats,
                        ai_nudge,
                        base_pred,
                        risk_score,
                        risk_flag,
                        book_imbalance: book_imb,
                        up_bid_usd,
                        up_ask_usd,
                        surge_prob,
                        surge_flag,
                        bn_spot_obi5: latest_spot_obi5,
                        bn_perp_obi5: latest_perp_obi5,
                        bn_spot_cvd_1s,
                        bn_perp_cvd_1s,
                        bn_perp_vol_1s,
                        d_perp_500_bp: d_perp_500,
                        d_spot_500_bp: d_spot_500,
                        bybit_d500_bp: bybit_d500,
                        okx_d500_bp: okx_d500,
                        xvenue_lead_bp: xvenue_lead,
                        venue_agree,
                    });
                }

                // Fix 1: Calm-Only Anchor + Median-of-5 Calm Implied Vol update
                // Skip updating ONLY during a live BTC spike (<400ms); after 2s ALWAYS re-sync to the book so it never locks up!
                basis_ema = Some(0.90 * b_ema_prev + 0.10 * cur_basis);
                let is_btc_calm = d_spot_500.abs() < 0.40
                    && d_perp_500.abs() < 0.65
                    && (ts - last_btc_move_ms) >= 350;
                let book_caught_up = book.exch_ms >= last_btc_move_ms;
                let anchor_expired = calm_anchor
                    .as_ref()
                    .map(|a| ts - a.updated_ms >= 2_000)
                    .unwrap_or(true);

                if calm_anchor.is_none() || (is_btc_calm && book_caught_up) || anchor_expired {
                    if let Some(iv) = implied_sigma(s_eff_now, m.strike_price, rem_sec_f, book_mid_t0) {
                        if (0.25..=1.60).contains(&iv) {
                            iv_window.push_back(iv);
                            while iv_window.len() > 5 {
                                iv_window.pop_front();
                            }
                            if let Some(med_iv) = median_deque(&iv_window) {
                                let alpha = if (med_iv - sigma_iv).abs() > 0.12 { 0.50 } else { 0.25 };
                                sigma_iv = (1.0 - alpha) * sigma_iv + alpha * med_iv;
                            }
                        }
                    }
                    let raw_p = bs_exact(s_eff_now, m.strike_price, rem_sec_f, sigma_iv);
                    off_ema = (0.75 * off_ema + 0.25 * (book_mid_t0 - raw_p)).clamp(-0.07, 0.07);
                    calm_anchor = Some(CalmAnchor {
                        mid: book_mid_t0,
                        s_eff: s_eff_now,
                        rem_sec: rem_sec_f,
                        spread: spread_t0,
                        updated_ms: ts,
                    });
                }

                // Update 1s causal scan history for next tick's GBDT features
                prev_scan_spot = Some(latest_spot);
                prev_scan_perp = Some(perp);
                perp_scan_hist.push_back(perp);
                while perp_scan_hist.len() > 7 {
                    perp_scan_hist.pop_front();
                }
                prev_prev_scan_mid = prev_scan_mid;
                prev_scan_mid = Some(book_mid_t0);
                prev_scan_spread_c = spread_t0 * 100.0;
            }

            _ = flush_tick.tick() => {
                if !db_batch.is_empty() {
                    let to_send = std::mem::take(&mut db_batch);
                    if let Err(e) = flush_batch(&neon, &to_send).await {
                        warn!(error = %e, rows = to_send.len(), "Failed flushing batch to Neon");
                    }
                }
            }

            _ = live_tick.tick() => {
                let ts = now_ms();
                let denom = stats.total.max(1) as f64;
                let safe_d = stats.safe_total.max(1) as f64;
                let mov_d = stats.moved_total.max(1) as f64;
                let flat_d = stats.flat_total.max(1) as f64;

                let (actual_ub, actual_ua, actual_db, actual_da) = match latest_book {
                    Some(ref b) if b.yes_bid() > 0.0 && b.yes_ask() > 0.0 => (
                        Some(r2(b.yes_bid())),
                        Some(r2(b.yes_ask())),
                        Some(r2((1.0 - b.yes_ask()).clamp(0.01, 0.99))),
                        Some(r2((1.0 - b.yes_bid()).clamp(0.01, 0.99))),
                    ),
                    _ => (None, None, None, None),
                };

                let (slug, strike, rem_sec) = match active_market {
                    Some(ref m) => (
                        Some(m.round_slug.clone()),
                        Some(r2(m.strike_price)),
                        Some(((m.expiry_ts_ms - ts) / 1000).clamp(0, 300)),
                    ),
                    None => (None, None, None),
                };

                let summary = json!({
                    "mode": "CONTINUOUS_1S_V8_42F_XVENUE",
                    "updated_ts_ms": ts,
                    "round_slug": slug,
                    "rem_sec": rem_sec,
                    "strike_price": strike,
                    "live_spot": if latest_spot > 1000.0 { Some(r2(latest_spot)) } else { None },
                    "live_perp": if latest_perp > 1000.0 { Some(r2(latest_perp)) } else { None },
                    "perp_basis_usd": basis_ema.map(r2),
                    "sigma_iv": r4(sigma_iv),
                    "live_fair_up": last_live_fair_up,
                    "live_pred_up_bid": last_live_pred_up_bid,
                    "live_pred_up_ask": last_live_pred_up_ask,
                    "live_pred_dn_bid": last_live_pred_dn_bid,
                    "live_pred_dn_ask": last_live_pred_dn_ask,
                    "live_actual_up_bid": actual_ub,
                    "live_actual_up_ask": actual_ua,
                    "live_actual_dn_bid": actual_db,
                    "live_actual_dn_ask": actual_da,
                    "total_surges": stats.total,
                    "total_ticks": stats.total,
                    "within_1c_hits": stats.within_1c,
                    "within_1c_pct": if stats.total > 0 { r2((stats.within_1c as f64 / denom) * 100.0) } else { 0.0 },
                    "within_2c_pct": if stats.total > 0 { r2((stats.within_2c as f64 / denom) * 100.0) } else { 0.0 },
                    "within_3c_pct": if stats.total > 0 { r2((stats.within_3c as f64 / denom) * 100.0) } else { 0.0 },
                    "exact_hit_pct": if stats.total > 0 { r2((stats.exact_hit as f64 / denom) * 100.0) } else { 0.0 },
                    "inside_spread_pct": if stats.total > 0 { r2((stats.inside_spread as f64 / denom) * 100.0) } else { 0.0 },
                    "mae_mid_c": if stats.total > 0 { r2(stats.sum_abs_mid_c / denom) } else { 0.0 },
                    "mean_abs_err_up_c": if stats.total > 0 { r2(stats.sum_abs_ask_c / denom) } else { 0.0 },
                    "mean_abs_err_dn_c": if stats.total > 0 { r2(stats.sum_abs_bid_c / denom) } else { 0.0 },
                    "safe_total": stats.safe_total,
                    "safe_mae_c": if stats.safe_total > 0 { r2(stats.safe_sum_abs_c / safe_d) } else { 0.0 },
                    "safe_within_1c_pct": if stats.safe_total > 0 { r2((stats.safe_within_1c as f64 / safe_d) * 100.0) } else { 0.0 },
                    "safe_exact_hit_pct": if stats.safe_total > 0 { r2((stats.safe_exact_hit as f64 / safe_d) * 100.0) } else { 0.0 },
                    "moved_total": stats.moved_total,
                    "moved_within_1c_pct": if stats.moved_total > 0 { r2((stats.moved_within_1c as f64 / mov_d) * 100.0) } else { 0.0 },
                    "moved_mae_c": if stats.moved_total > 0 { r2(stats.moved_sum_abs_c / mov_d) } else { 0.0 },
                    "flat_total": stats.flat_total,
                    "flat_within_1c_pct": if stats.flat_total > 0 { r2((stats.flat_within_1c as f64 / flat_d) * 100.0) } else { 0.0 },
                    "shield_paused_cnt": stats.shield_paused_cnt,
                    "online_ai_active": true,
                    "online_ai_samples": stats.total,
                    "live_risk_score": last_live_risk_score,
                    "live_risk_flag": last_live_risk_flag,
                    "live_surge_prob": last_live_surge_prob,
                    "live_surge_flag": last_live_surge_flag,
                    "live_book_imb": last_live_book_imb,
                });

                if let Err(e) = push_live_state(&neon, summary, ts).await {
                    warn!(error = %e, "Failed updating cross_live_state in Neon");
                }
            }

            _ = prune_tick.tick() => {
                let cutoff = now_ms() - 48 * 3600 * 1000;
                if let Err(e) = neon.exec("DELETE FROM surge_continuous_ticks WHERE ts_ms < $1;", vec![json!(cutoff)]).await {
                    warn!(error = %e, "Prune failed");
                }
            }

            _ = log_tick.tick() => {
                if stats.total > 0 {
                    let d = stats.total as f64;
                    info!(
                        ticks = stats.total,
                        mae_c = format!("{:.2}", stats.sum_abs_mid_c / d),
                        w1_pct = format!("{:.1}%", (stats.within_1c as f64 / d) * 100.0),
                        w3_pct = format!("{:.1}%", (stats.within_3c as f64 / d) * 100.0),
                        exact_pct = format!("{:.1}%", (stats.exact_hit as f64 / d) * 100.0),
                        sigma_iv = format!("{:.2}", sigma_iv),
                        ai_samples = online_ai.samples,
                        "Continuous Surge Pricer V2 heartbeat"
                    );
                }
            }
        }
    }
}
