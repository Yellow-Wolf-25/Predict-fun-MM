//! Zero-fill safe Hedged Multi-IP / Multi-Copy Speed Probe for Predict.fun:
//! Tests whether sending the EXACT SAME order or cancel simultaneously across:
//!   - 1x IPv4 (104.26.14.7)
//!   - 1x IPv6 (2606:4700:20::681a:f07)
//!   - 2x Hedged (1 IPv4 + 1 IPv6)
//!   - 4x Hedged (2 IPv4 + 2 IPv6)
//!   - 6x Hedged (ALL 3 IPv4 + 3 IPv6 Cloudflare DNS IPs)
//!   - 4x Same-IP (4 separate TCP sockets to 1 IPv6)
//! makes order placement and cancellation faster, whether duplicate POST /v1/orders
//! are safely deduplicated, and whether rate limits (429) get hit.
//!
//! Safety: Strictly places LIMIT BUY POST_ONLY @ 1c x 105 shares ($1.05) on a side
//! with best bid >= 15c, cancels every order immediately, and checks open orders == 0.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use futures_util::future::join_all;
use primitive_types::U256;
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use reqwest::Client;
use serde_json::{json, Value};
use tokio::sync::{mpsc, watch};

use live_bot::crypto::{compute_limit_order_amounts, OrderSide, SignedPredictOrder, WalletSigner};
use live_bot::feeds::{run_binance_feed, run_market_discovery, run_predict_ws};
use live_bot::predict_api::PredictApiClient;
use live_bot::secrets;
use live_bot::types::{now_ms, FeedEvent, LiveMarketMeta, PredictBook};

const WEI_ONE: u128 = 1_000_000_000_000_000_000;

fn pct(vals: &[f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((s.len() as f64 - 1.0) * q).round() as usize;
    s[idx.min(s.len() - 1)]
}

fn summary(name: &str, vals: &[f64]) -> String {
    let mean = vals.iter().sum::<f64>() / vals.len().max(1) as f64;
    format!(
        "{:26} | n={:2} | min={:5.2}ms | p50={:5.2}ms | avg={:5.2}ms | p90={:5.2}ms | max={:5.2}ms",
        name,
        vals.len(),
        pct(vals, 0.0),
        pct(vals, 0.50),
        mean,
        pct(vals, 0.90),
        pct(vals, 1.0),
    )
}

fn build_client(ip: IpAddr, jwt: &str, api_key: &str) -> Result<Client> {
    let mut hdrs = HeaderMap::new();
    hdrs.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    hdrs.insert("x-api-key", HeaderValue::from_str(api_key)?);
    hdrs.insert(
        AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {}", jwt))?,
    );

    Ok(Client::builder()
        .default_headers(hdrs)
        .resolve("api.predict.fun", SocketAddr::new(ip, 443))
        .http1_only()
        .pool_max_idle_per_host(2)
        .pool_idle_timeout(None)
        .tcp_nodelay(true)
        .tcp_keepalive(Duration::from_secs(10))
        .tcp_keepalive_interval(Some(Duration::from_secs(5)))
        .timeout(Duration::from_secs(5))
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

#[derive(Debug, Clone)]
struct CopyResult {
    tag: String,
    status: u16,
    hdr_ms: f64,
    full_ms: f64,
    order_id: Option<String>,
    err_snippet: Option<String>,
    rl_headers: Vec<(String, String)>,
}

async fn send_post(client: &Client, tag: &str, url: &str, body: String) -> CopyResult {
    let t0 = Instant::now();
    match client.post(url).body(body).send().await {
        Ok(resp) => {
            let status = resp.status().as_u16();
            let hdr_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut rl_headers = Vec::new();
            for (k, v) in resp.headers().iter() {
                let ks = k.as_str().to_lowercase();
                if ks.contains("rate") || ks.contains("retry") || ks.contains("cf-ray") {
                    if let Ok(vs) = v.to_str() {
                        rl_headers.push((ks, vs.to_string()));
                    }
                }
            }
            let txt = resp.text().await.unwrap_or_default();
            let full_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut order_id = None;
            let mut err_snippet = None;
            if (200..300).contains(&status) {
                if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                    order_id = v
                        .pointer("/data/orderId")
                        .or_else(|| v.pointer("/data/id"))
                        .and_then(|x| x.as_str())
                        .map(|s| s.to_string());
                }
            } else {
                let s: String = txt.chars().take(120).collect();
                err_snippet = Some(s);
            }
            CopyResult {
                tag: tag.to_string(),
                status,
                hdr_ms,
                full_ms,
                order_id,
                err_snippet,
                rl_headers,
            }
        }
        Err(e) => CopyResult {
            tag: tag.to_string(),
            status: 0,
            hdr_ms: t0.elapsed().as_secs_f64() * 1000.0,
            full_ms: t0.elapsed().as_secs_f64() * 1000.0,
            order_id: None,
            err_snippet: Some(format!("ERR: {}", e)),
            rl_headers: vec![],
        },
    }
}

async fn hedged_post(
    clients: &[(&str, &Client)],
    url: &str,
    body: &str,
) -> (Option<CopyResult>, Vec<CopyResult>) {
    let futs = clients
        .iter()
        .map(|(tag, c)| send_post(c, tag, url, body.to_string()));
    let all = join_all(futs).await;
    // Winner = fastest 2xx by full_ms (or hdr_ms for cancel)
    let winner = all
        .iter()
        .filter(|r| (200..300).contains(&r.status))
        .min_by(|a, b| {
            a.hdr_ms
                .partial_cmp(&b.hdr_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .cloned();
    (winner, all)
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    tracing_subscriber::fmt()
        .with_env_filter("hedge_speed_probe=info,live_bot::predict_api=warn,live_bot::feeds=warn")
        .init();

    let signer =
        WalletSigner::from_hex(secrets::SIGNER_PRIVATE_KEY, secrets::PREDICT_ACCOUNT_ADDRESS)?;
    let (api, jwt_rx) = PredictApiClient::new(signer.clone())?;
    let jwt = api.login_jwt().await?;
    let base = secrets::PREDICT_REST_BASE.trim_end_matches('/');
    let orders_url = format!("{}/v1/orders", base);
    let cancel_url = format!("{}/v1/orders/remove", base);
    let ping_url = format!("{}/v1/orders?first=1&status=OPEN", base);

    // All 6 Cloudflare DNS IPs for api.predict.fun (3 IPv4 + 3 IPv6)
    let v4_1 = build_client(IpAddr::V4(Ipv4Addr::new(104, 26, 14, 7)), &jwt, api.api_key())?;
    let v4_2 = build_client(IpAddr::V4(Ipv4Addr::new(104, 26, 15, 7)), &jwt, api.api_key())?;
    let v4_3 = build_client(IpAddr::V4(Ipv4Addr::new(172, 67, 68, 75)), &jwt, api.api_key())?;

    let v6_1 = build_client(
        IpAddr::V6("2606:4700:20::681a:e07".parse::<Ipv6Addr>()?),
        &jwt,
        api.api_key(),
    )?;
    let v6_2 = build_client(
        IpAddr::V6("2606:4700:20::681a:f07".parse::<Ipv6Addr>()?),
        &jwt,
        api.api_key(),
    )?;
    let v6_3 = build_client(
        IpAddr::V6("2606:4700:20::ac43:444b".parse::<Ipv6Addr>()?),
        &jwt,
        api.api_key(),
    )?;

    // 4 separate independent TCP clients all pinned to the SAME IPv6 (2606:4700:20::681a:f07)
    let same_v6_a = build_client(
        IpAddr::V6("2606:4700:20::681a:f07".parse::<Ipv6Addr>()?),
        &jwt,
        api.api_key(),
    )?;
    let same_v6_b = build_client(
        IpAddr::V6("2606:4700:20::681a:f07".parse::<Ipv6Addr>()?),
        &jwt,
        api.api_key(),
    )?;
    let same_v6_c = build_client(
        IpAddr::V6("2606:4700:20::681a:f07".parse::<Ipv6Addr>()?),
        &jwt,
        api.api_key(),
    )?;
    let same_v6_d = build_client(
        IpAddr::V6("2606:4700:20::681a:f07".parse::<Ipv6Addr>()?),
        &jwt,
        api.api_key(),
    )?;

    // Warm ALL 10 clients so TCP+TLS+Cloudflare edge connections are hot!
    let all_clients: Vec<(&str, &Client)> = vec![
        ("v4_1", &v4_1),
        ("v4_2", &v4_2),
        ("v4_3", &v4_3),
        ("v6_1", &v6_1),
        ("v6_2", &v6_2),
        ("v6_3", &v6_3),
        ("s6_a", &same_v6_a),
        ("s6_b", &same_v6_b),
        ("s6_c", &same_v6_c),
        ("s6_d", &same_v6_d),
    ];
    println!("Warming 10 TCP+TLS sockets (3 IPv4 + 3 IPv6 + 4 same-IPv6)...");
    for _ in 0..3 {
        let futs = all_clients.iter().map(|(_, c)| c.get(&ping_url).send());
        let _ = join_all(futs).await;
        tokio::time::sleep(Duration::from_millis(80)).await;
    }

    // Discover active market + live book
    let (tx, mut rx) = mpsc::channel::<FeedEvent>(1024);
    let (mid_tx, mid_rx) = watch::channel::<Option<u64>>(None);
    let (spot_tx, spot_rx) = watch::channel::<f64>(0.0);
    tokio::spawn(run_binance_feed(false, tx.clone()));
    tokio::spawn(run_market_discovery(tx.clone(), mid_tx, spot_rx));
    tokio::spawn(run_predict_ws(tx.clone(), mid_rx, jwt_rx));

    let mut active_mkt: Option<LiveMarketMeta> = None;
    let mut latest_book: Option<PredictBook> = None;
    let deadline = Instant::now() + Duration::from_secs(25);
    while Instant::now() < deadline {
        if let Ok(Some(ev)) = tokio::time::timeout(Duration::from_millis(500), rx.recv()).await {
            match ev {
                FeedEvent::BinanceSpotTick(t) => {
                    let _ = spot_tx.send(t.mid());
                }
                FeedEvent::PredictMarket(m) => {
                    active_mkt = Some(m);
                }
                FeedEvent::PredictBook(b) => {
                    if active_mkt
                        .as_ref()
                        .map(|m| m.market_id == b.market_id)
                        .unwrap_or(false)
                    {
                        latest_book = Some(b);
                    }
                }
                _ => {}
            }
        }
        if let (Some(ref m), Some(ref b)) = (&active_mkt, &latest_book) {
            let rem_sec = (m.expiry_ts_ms - now_ms()) / 1000;
            if rem_sec >= 60 && b.yes_bid() > 0.0 && b.yes_ask() > 0.0 {
                break;
            }
        }
    }

    let mkt = active_mkt.ok_or_else(|| anyhow::anyhow!("No active market"))?;
    let bk = latest_book.ok_or_else(|| anyhow::anyhow!("No book"))?;
    let y_bid = bk.yes_bid();
    let n_bid = bk.no_bids()[0].price;
    let buy_yes = if y_bid >= 0.15 {
        true
    } else if n_bid >= 0.15 {
        false
    } else {
        bail!("Neither side bid >= 0.15; aborting safely");
    };
    println!(
        "MARKET: id={} slug={} side={} bid={:.2} | ZERO-FILL SAFE 1c POST_ONLY x 105",
        mkt.market_id,
        mkt.round_slug,
        if buy_yes { "UP" } else { "DOWN" },
        if buy_yes { y_bid } else { n_bid }
    );

    let raw_qty_wei = U256::from(105u64) * U256::from(WEI_ONE);
    let amts = compute_limit_order_amounts(OrderSide::Buy, 1, raw_qty_wei)?;

    let m_1v4: Vec<(&str, &Client)> = vec![("v4_1", &v4_1)];
    let m_1v6: Vec<(&str, &Client)> = vec![("v6_2", &v6_2)];
    let m_2x: Vec<(&str, &Client)> = vec![("v4_1", &v4_1), ("v6_2", &v6_2)];
    let m_4x_diff: Vec<(&str, &Client)> = vec![
        ("v4_1", &v4_1),
        ("v4_2", &v4_2),
        ("v6_1", &v6_1),
        ("v6_2", &v6_2),
    ];
    let m_6x_all: Vec<(&str, &Client)> = vec![
        ("v4_1", &v4_1),
        ("v4_2", &v4_2),
        ("v4_3", &v4_3),
        ("v6_1", &v6_1),
        ("v6_2", &v6_2),
        ("v6_3", &v6_3),
    ];
    let m_4x_same: Vec<(&str, &Client)> = vec![
        ("s6_a", &same_v6_a),
        ("s6_b", &same_v6_b),
        ("s6_c", &same_v6_c),
        ("s6_d", &same_v6_d),
    ];

    let modes: Vec<(&str, &Vec<(&str, &Client)>)> = vec![
        ("1x_V4", &m_1v4),
        ("1x_V6", &m_1v6),
        ("2x_V4+V6", &m_2x),
        ("4x_DIFF_IP", &m_4x_diff),
        ("6x_ALL_IP", &m_6x_all),
        ("4x_SAME_V6", &m_4x_same),
    ];

    // =========================================================================
    // PART 1: SEND ORDER (POST /v1/orders) — same signed order sent N times
    // =========================================================================
    println!("\n=== PART 1: SEND ORDER HEDGING (8 interleaved rounds) ===");
    let mut place_stats: HashMap<&str, Vec<f64>> = HashMap::new();
    let mut place_status_counts: HashMap<u16, usize> = HashMap::new();
    let mut place_winners: HashMap<String, usize> = HashMap::new();
    let mut dup_order_ids_seen = 0usize;
    let mut sample_err: Option<String> = None;
    let mut sample_rl: Option<Vec<(String, String)>> = None;

    for r in 1..=8 {
        let mut row_parts = Vec::new();
        for (mname, clients) in &modes {
            let signed = signer.build_and_sign_market_order(
                OrderSide::Buy,
                mkt.token_id(buy_yes),
                amts.maker_amount_wei,
                amts.taker_amount_wei,
                mkt.fee_rate_bps,
                mkt.is_neg_risk,
                mkt.is_yield_bearing,
                (now_ms() / 1000) as u64,
                None,
            )?;
            let body = build_order_body(&signed, amts.price_per_share_wei);
            let (winner, all) = hedged_post(clients, &orders_url, &body).await;

            let mut ids = Vec::new();
            for res in &all {
                *place_status_counts.entry(res.status).or_insert(0) += 1;
                if let Some(ref id) = res.order_id {
                    if !ids.contains(id) {
                        ids.push(id.clone());
                    }
                }
                if sample_err.is_none() && res.err_snippet.is_some() {
                    sample_err = Some(format!("HTTP {}: {}", res.status, res.err_snippet.as_ref().unwrap()));
                }
                if sample_rl.is_none() && !res.rl_headers.is_empty() {
                    sample_rl = Some(res.rl_headers.clone());
                }
            }
            if ids.len() > 1 {
                dup_order_ids_seen += 1;
            }
            if let Some(w) = winner {
                place_stats.entry(mname).or_default().push(w.full_ms);
                *place_winners.entry(w.tag.clone()).or_insert(0) += 1;
                row_parts.push(format!("{}={:5.1}ms({})", mname, w.full_ms, w.tag));
            } else {
                row_parts.push(format!("{}=FAIL", mname));
            }
            if !ids.is_empty() {
                let _ = api.remove_orders(&ids).await;
            }
            tokio::time::sleep(Duration::from_millis(120)).await;
        }
        println!("  R#{:02} | {}", r, row_parts.join(" | "));
    }

    let open_mid = api.count_open_orders().await.unwrap_or(999);
    println!("\n--- PART 1 SUMMARY (SEND ORDER, full response ms) ---");
    for (mname, _) in &modes {
        let v = place_stats.get(mname).cloned().unwrap_or_default();
        println!("  {}", summary(mname, &v));
    }
    println!("  Status codes across all copies: {:?}", place_status_counts);
    println!("  Duplicate orderIds created: {} | open_orders_now={}", dup_order_ids_seen, open_mid);
    if let Some(e) = &sample_err {
        println!("  Sample non-2xx loser response: {}", e);
    }
    if let Some(rl) = &sample_rl {
        println!("  Sample headers: {:?}", rl);
    }

    // =========================================================================
    // PART 2: CANCEL ORDER (POST /v1/orders/remove) — same cancel sent N times
    // =========================================================================
    println!("\n=== PART 2: CANCEL ORDER HEDGING (8 interleaved rounds) ===");
    let mut cancel_stats_hdr: HashMap<&str, Vec<f64>> = HashMap::new();
    let mut cancel_stats_full: HashMap<&str, Vec<f64>> = HashMap::new();
    let mut cancel_status_counts: HashMap<u16, usize> = HashMap::new();
    let mut cancel_winners: HashMap<String, usize> = HashMap::new();
    let mut cancel_sample_err: Option<String> = None;

    for r in 1..=8 {
        let mut row_parts = Vec::new();
        for (mname, clients) in &modes {
            let signed = signer.build_and_sign_market_order(
                OrderSide::Buy,
                mkt.token_id(buy_yes),
                amts.maker_amount_wei,
                amts.taker_amount_wei,
                mkt.fee_rate_bps,
                mkt.is_neg_risk,
                mkt.is_yield_bearing,
                (now_ms() / 1000) as u64,
                None,
            )?;
            let placed = api
                .place_limit_order(&signed, amts.price_per_share_wei, true)
                .await?;
            let cancel_body = format!("{{\"data\":{{\"ids\":[\"{}\"]}}}}", placed.order_id);
            let (winner, all) = hedged_post(clients, &cancel_url, &cancel_body).await;

            for res in &all {
                *cancel_status_counts.entry(res.status).or_insert(0) += 1;
                if cancel_sample_err.is_none() && res.err_snippet.is_some() {
                    cancel_sample_err = Some(format!(
                        "HTTP {}: {}",
                        res.status,
                        res.err_snippet.as_ref().unwrap()
                    ));
                }
            }
            if let Some(w) = winner {
                cancel_stats_hdr.entry(mname).or_default().push(w.hdr_ms);
                cancel_stats_full.entry(mname).or_default().push(w.full_ms);
                *cancel_winners.entry(w.tag.clone()).or_insert(0) += 1;
                row_parts.push(format!("{}={:5.1}ms({})", mname, w.hdr_ms, w.tag));
            } else {
                row_parts.push(format!("{}=FAIL", mname));
                let _ = api.remove_orders(&[placed.order_id]).await;
            }
            tokio::time::sleep(Duration::from_millis(120)).await;
        }
        println!("  R#{:02} | {}", r, row_parts.join(" | "));
    }

    let open_end = api.count_open_orders().await.unwrap_or(999);
    println!("\n--- PART 2 SUMMARY (CANCEL ORDER, header ms) ---");
    for (mname, _) in &modes {
        let v = cancel_stats_hdr.get(mname).cloned().unwrap_or_default();
        println!("  {}", summary(mname, &v));
    }
    println!("\n--- PART 2 SUMMARY (CANCEL ORDER, full ms) ---");
    for (mname, _) in &modes {
        let v = cancel_stats_full.get(mname).cloned().unwrap_or_default();
        println!("  {}", summary(mname, &v));
    }
    println!("  Cancel status codes across all copies: {:?}", cancel_status_counts);
    println!("  Cancel winners by socket: {:?}", cancel_winners);
    if let Some(e) = &cancel_sample_err {
        println!("  Sample cancel non-2xx loser response: {}", e);
    }
    println!("  open_orders_remaining={}", open_end);
    Ok(())
}
