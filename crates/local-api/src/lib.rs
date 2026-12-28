#![forbid(unsafe_code)]

pub mod protocol;
pub mod ws;

pub use protocol::*;

use std::io::{self, BufReader};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::ws::{
    WsError, WsMessage, read_http_request, read_ws_message, write_http_response, write_ws_close,
    write_ws_pong, write_ws_text, write_ws_upgrade_response,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LocalApiError {
    #[error("绑定本地端口 127.0.0.1:{port} 失败: {source}")]
    Bind { port: u16, source: io::Error },
}

#[derive(Debug, Default)]
struct SharedApiState {
    monitoring: bool,
    model_info: Option<ModelInfo>,
    state: StateSnapshot,
    bindings: BindingsSnapshot,
    state_seq: u64,
    last_craft_status: CraftStatus,
    last_rec_key: Option<(u16, u64, String, usize)>,
}

struct ClientSlot {
    id: u64,
    tx: mpsc::SyncSender<String>,
}

#[derive(Default)]
struct ClientHub {
    clients: Mutex<Vec<ClientSlot>>,
    next_id: AtomicU64,
    connected_count: AtomicUsize,
}

impl ClientHub {
    fn register(&self, tx: mpsc::SyncSender<String>) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        if let Ok(mut guard) = self.clients.lock() {
            guard.push(ClientSlot { id, tx });
            self.connected_count.store(guard.len(), Ordering::Relaxed);
        }
        id
    }

    fn unregister(&self, id: u64) {
        if let Ok(mut guard) = self.clients.lock() {
            guard.retain(|c| c.id != id);
            self.connected_count.store(guard.len(), Ordering::Relaxed);
        }
    }

    fn count(&self) -> usize {
        self.connected_count.load(Ordering::Relaxed)
    }

    fn broadcast_event(&self, event: &ServerEvent) {
        let Ok(json) = serde_json::to_string(event) else {
            return;
        };
        if let Ok(mut guard) = self.clients.lock() {
            guard.retain(|c| match c.tx.try_send(json.clone()) {
                Ok(()) => true,
                // If a slow client's queue is temporarily full, keep it alive unless disconnected.
                Err(mpsc::TrySendError::Full(_)) => true,
                Err(mpsc::TrySendError::Disconnected(_)) => false,
            });
            self.connected_count.store(guard.len(), Ordering::Relaxed);
        }
    }
}

/// Strictly read-only loopback (`127.0.0.1`) HTTP/1.1 + RFC 6455 WebSocket v1 server.
///
/// Zero keyboard/mouse input dependencies; safe to embed inside `icexiv-app` GUI.
pub struct LocalApiServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    shared: Arc<Mutex<SharedApiState>>,
    hub: Arc<ClientHub>,
    accept_thread: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for LocalApiServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalApiServer")
            .field("addr", &self.addr)
            .field("connected_clients", &self.connected_clients())
            .finish()
    }
}

impl LocalApiServer {
    /// Bind exclusively to `127.0.0.1:<port>` (pass `0` for an ephemeral test port) and start serving.
    pub fn start(port: u16) -> Result<Self, LocalApiError> {
        let listener = TcpListener::bind(("127.0.0.1", port))
            .map_err(|source| LocalApiError::Bind { port, source })?;
        let addr = listener
            .local_addr()
            .map_err(|source| LocalApiError::Bind { port, source })?;
        let _ = listener.set_nonblocking(true);

        let stop = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(Mutex::new(SharedApiState::default()));
        let hub = Arc::new(ClientHub::default());

        let stop_bg = Arc::clone(&stop);
        let shared_bg = Arc::clone(&shared);
        let hub_bg = Arc::clone(&hub);

        let accept_thread = thread::Builder::new()
            .name(format!("local-api-{}", addr.port()))
            .spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            let s = Arc::clone(&shared_bg);
                            let h = Arc::clone(&hub_bg);
                            let st = Arc::clone(&stop_bg);
                            let _ = thread::Builder::new().name("local-api-conn".into()).spawn(
                                move || {
                                    handle_connection(stream, s, h, st);
                                },
                            );
                        }
                        Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(60));
                        }
                        Err(_) => {
                            thread::sleep(Duration::from_millis(60));
                        }
                    }
                }
            })
            .ok();

        Ok(Self {
            addr,
            stop,
            shared,
            hub,
            accept_thread,
        })
    }

    pub fn bound_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn port(&self) -> u16 {
        self.addr.port()
    }

    pub fn connected_clients(&self) -> usize {
        self.hub.count()
    }

    /// Update health metadata (`monitoring` and loaded RL model info).
    pub fn update_health(&self, monitoring: bool, model_info: Option<ModelInfo>) {
        if let Ok(mut guard) = self.shared.lock() {
            let changed = guard.monitoring != monitoring || guard.model_info != model_info;
            guard.monitoring = monitoring;
            guard.model_info = model_info;
            guard.state.monitoring = monitoring;
            if changed {
                guard.state_seq = guard.state_seq.saturating_add(1);
                guard.state.state_seq = guard.state_seq;
                let ev = ServerEvent::CraftState {
                    state_seq: guard.state.state_seq,
                    monitoring: guard.state.monitoring,
                    window_open: guard.state.window_open,
                    craft_status: guard.state.craft_status,
                    is_casting_transition: guard.state.is_casting_transition,
                    is_settled: guard.state.is_settled,
                    craft_state: guard.state.craft_state.clone().map(Box::new),
                };
                drop(guard);
                self.hub.broadcast_event(&ev);
            }
        }
    }

    /// Update the 35-action + system bindings snapshot; broadcasts `bindings_updated` only on change.
    pub fn update_bindings(&self, mut bindings: BindingsSnapshot) {
        bindings.schema_version = PROTOCOL_SCHEMA_VERSION;
        if let Ok(mut guard) = self.shared.lock() {
            if guard.bindings == bindings {
                return;
            }
            guard.bindings = bindings.clone();
        }
        self.hub.broadcast_event(&ServerEvent::BindingsUpdated {
            bindings: Box::new(bindings),
        });
    }

    /// Publish a new state snapshot (and optional terminal `CraftEndedPayload`).
    ///
    /// Automatically increments `state_seq`, aligns `recommendation.state_seq`, and emits only
    /// meaningful state-transition WebSocket events (`craft_started`, `craft_state`, `recommendation`,
    /// `craft_ended`).
    pub fn publish_state(&self, mut next: StateSnapshot, ended: Option<CraftEndedPayload>) {
        let mut events_to_send: Vec<ServerEvent> = Vec::new();
        {
            let Ok(mut guard) = self.shared.lock() else {
                return;
            };
            next.schema_version = PROTOCOL_SCHEMA_VERSION;
            let prev_status = guard.last_craft_status;
            let prev_state = &guard.state;

            let core_changed = prev_state.monitoring != next.monitoring
                || prev_state.window_open != next.window_open
                || prev_state.craft_status != next.craft_status
                || prev_state.job != next.job
                || prev_state.level != next.level
                || prev_state.stats != next.stats
                || prev_state.recipe != next.recipe
                || prev_state.craft_state != next.craft_state
                || prev_state.is_casting_transition != next.is_casting_transition
                || prev_state.is_settled != next.is_settled;

            let rec_changed = prev_state.recommendation != next.recommendation;

            if !core_changed && !rec_changed && ended.is_none() {
                return;
            }

            guard.state_seq = guard.state_seq.saturating_add(1);
            let seq = guard.state_seq;
            next.state_seq = seq;
            if let Some(ref mut rec) = next.recommendation {
                rec.state_seq = seq;
            }
            guard.monitoring = next.monitoring;

            // 1. Detect fresh craft session start (Idle/terminal -> Crafting with open window)
            let started_fresh =
                next.craft_status == CraftStatus::Crafting && prev_status != CraftStatus::Crafting;
            if started_fresh
                && let (Some(recipe), Some(craft_state)) =
                    (next.recipe.clone(), next.craft_state.clone())
            {
                events_to_send.push(ServerEvent::CraftStarted {
                    state_seq: seq,
                    recipe: Box::new(recipe),
                    craft_state: Box::new(craft_state),
                });
            }

            // 2. Broadcast `craft_state` whenever core state changed
            if core_changed {
                events_to_send.push(ServerEvent::CraftState {
                    state_seq: seq,
                    monitoring: next.monitoring,
                    window_open: next.window_open,
                    craft_status: next.craft_status,
                    is_casting_transition: next.is_casting_transition,
                    is_settled: next.is_settled,
                    craft_state: next.craft_state.clone().map(Box::new),
                });
            }

            // 3. Broadcast `recommendation` whenever a settled recommendation is available
            if next.is_settled && !next.is_casting_transition {
                if let Some(ref rec) = next.recommendation
                    && !rec.top3.is_empty()
                {
                    let rec_key = (
                        rec.step,
                        seq,
                        rec.top3[0].canonical_name.clone(),
                        rec.top3.len(),
                    );
                    if guard.last_rec_key.as_ref() != Some(&rec_key) {
                        guard.last_rec_key = Some(rec_key);
                        events_to_send.push(ServerEvent::Recommendation {
                            recommendation: Box::new(rec.clone()),
                        });
                    }
                }
            } else if next.is_casting_transition || !next.window_open {
                guard.last_rec_key = None;
            }

            // 4. Broadcast `craft_ended` when a session terminates
            if let Some(mut end_payload) = ended {
                end_payload.state_seq = seq;
                guard.last_rec_key = None;
                events_to_send.push(ServerEvent::CraftEnded { ended: end_payload });
            }

            guard.last_craft_status = next.craft_status;
            guard.state = next;
        }

        for ev in &events_to_send {
            self.hub.broadcast_event(ev);
        }
    }

    /// Reset live crafting fields (`window_open`, `craft_status`, `recipe`, `craft_state`,
    /// `recommendation`) back to idle (e.g. when monitoring is paused) and notify WebSocket clients.
    pub fn clear_to_idle(&self) {
        let ev = {
            let Ok(mut guard) = self.shared.lock() else {
                return;
            };
            let changed = guard.state.window_open
                || guard.state.craft_status != CraftStatus::Idle
                || guard.state.recipe.is_some()
                || guard.state.craft_state.is_some()
                || guard.state.is_casting_transition
                || guard.state.is_settled
                || guard.state.recommendation.is_some()
                || guard.last_craft_status != CraftStatus::Idle
                || guard.last_rec_key.is_some();

            guard.state.window_open = false;
            guard.state.craft_status = CraftStatus::Idle;
            guard.state.recipe = None;
            guard.state.craft_state = None;
            guard.state.is_casting_transition = false;
            guard.state.is_settled = false;
            guard.state.recommendation = None;
            guard.last_craft_status = CraftStatus::Idle;
            guard.last_rec_key = None;

            if changed {
                guard.state_seq = guard.state_seq.saturating_add(1);
                guard.state.state_seq = guard.state_seq;
                Some(ServerEvent::CraftState {
                    state_seq: guard.state.state_seq,
                    monitoring: guard.state.monitoring,
                    window_open: false,
                    craft_status: CraftStatus::Idle,
                    is_casting_transition: false,
                    is_settled: false,
                    craft_state: None,
                })
            } else {
                None
            }
        };
        if let Some(ev) = ev {
            self.hub.broadcast_event(&ev);
        }
    }

    /// Signal background listener & active WebSocket connections to stop immediately (`&self` friendly for `Arc`).
    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Gracefully stop the listener and disconnect active WebSocket clients.
    pub fn stop(&mut self) {
        self.shutdown();
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for LocalApiServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn handle_connection(
    mut stream: TcpStream,
    shared: Arc<Mutex<SharedApiState>>,
    hub: Arc<ClientHub>,
    stop: Arc<AtomicBool>,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_nodelay(true);

    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(_) => return,
    };

    if !is_allowed_origin(req.header("origin")) {
        let body = br#"{"error":"forbidden origin"}"#;
        let _ = write_http_response(&mut stream, 403, "Forbidden", "application/json", body);
        return;
    }

    if !req.method.eq_ignore_ascii_case("GET") {
        let body = br#"{"error":"method not allowed (read-only API)"}"#;
        let _ = write_http_response(
            &mut stream,
            405,
            "Method Not Allowed",
            "application/json",
            body,
        );
        return;
    }

    match req.path.as_str() {
        "/v1/health" => {
            let resp = {
                let guard = shared.lock().ok();
                HealthResponse {
                    ok: true,
                    schema_version: PROTOCOL_SCHEMA_VERSION,
                    monitoring: guard.as_ref().is_some_and(|g| g.monitoring),
                    model_info: guard.as_ref().and_then(|g| g.model_info.clone()),
                    connected_clients: hub.count(),
                }
            };
            let body = serde_json::to_vec(&resp).unwrap_or_else(|_| b"{}".to_vec());
            let _ = write_http_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &body,
            );
        }
        "/v1/state" => {
            let snapshot = shared.lock().map(|g| g.state.clone()).unwrap_or_default();
            let body = serde_json::to_vec(&snapshot).unwrap_or_else(|_| b"{}".to_vec());
            let _ = write_http_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &body,
            );
        }
        "/v1/bindings" => {
            let bindings = shared
                .lock()
                .map(|g| g.bindings.clone())
                .unwrap_or_default();
            let body = serde_json::to_vec(&bindings).unwrap_or_else(|_| b"{}".to_vec());
            let _ = write_http_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &body,
            );
        }
        "/v1/events" => {
            if !req.is_websocket_upgrade() {
                let body = br#"{"error":"websocket upgrade required"}"#;
                let _ = write_http_response(
                    &mut stream,
                    426,
                    "Upgrade Required",
                    "application/json",
                    body,
                );
                return;
            }
            let Some(ws_key) = req.header("sec-websocket-key") else {
                let body = br#"{"error":"missing Sec-WebSocket-Key"}"#;
                let _ =
                    write_http_response(&mut stream, 400, "Bad Request", "application/json", body);
                return;
            };
            if write_ws_upgrade_response(&mut stream, ws_key).is_err() {
                return;
            }
            serve_ws_client(stream, shared, hub, stop);
        }
        _ => {
            let body = br#"{"error":"not found"}"#;
            let _ = write_http_response(&mut stream, 404, "Not Found", "application/json", body);
        }
    }
}

fn serve_ws_client(
    mut write_stream: TcpStream,
    shared: Arc<Mutex<SharedApiState>>,
    hub: Arc<ClientHub>,
    stop: Arc<AtomicBool>,
) {
    let Ok(read_stream) = write_stream.try_clone() else {
        return;
    };
    let _ = read_stream.set_read_timeout(Some(Duration::from_millis(80)));
    let _ = write_stream.set_write_timeout(Some(Duration::from_secs(2)));

    let (tx, rx) = mpsc::sync_channel::<String>(256);
    let client_id = hub.register(tx.clone());

    // Immediately emit `hello` with full current state + bindings
    let hello_json = {
        let guard = shared.lock().ok();
        let ev = ServerEvent::Hello {
            schema_version: PROTOCOL_SCHEMA_VERSION,
            monitoring: guard.as_ref().is_some_and(|g| g.monitoring),
            model_info: guard.as_ref().and_then(|g| g.model_info.clone()),
            state: Box::new(guard.as_ref().map(|g| g.state.clone()).unwrap_or_default()),
            bindings: Box::new(
                guard
                    .as_ref()
                    .map(|g| g.bindings.clone())
                    .unwrap_or_default(),
            ),
        };
        serde_json::to_string(&ev).ok()
    };
    if let Some(json) = hello_json
        && write_ws_text(&mut write_stream, &json, false).is_err()
    {
        hub.unregister(client_id);
        return;
    }

    // Spawn lightweight reader thread to respond to Ping and detect Close/EOF
    let client_closed = Arc::new(AtomicBool::new(false));
    let client_closed_r = Arc::clone(&client_closed);
    let stop_r = Arc::clone(&stop);
    let pong_tx = tx;
    let reader_handle = thread::Builder::new()
        .name(format!("local-api-ws-read-{client_id}"))
        .spawn(move || {
            let mut reader = BufReader::new(read_stream);
            while !stop_r.load(Ordering::Relaxed) && !client_closed_r.load(Ordering::Relaxed) {
                match read_ws_message(&mut reader) {
                    Ok(WsMessage::Ping(payload)) => {
                        let _ = pong_tx
                            .try_send(format!("__PONG__:{}", crate::ws::base64_encode(&payload)));
                    }
                    Ok(WsMessage::Close) => {
                        client_closed_r.store(true, Ordering::Relaxed);
                        break;
                    }
                    Ok(WsMessage::Text(_)) | Ok(WsMessage::Pong(_)) => {}
                    Err(WsError::Io(e))
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) => {}
                    Err(_) => {
                        client_closed_r.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }
        })
        .ok();

    while !stop.load(Ordering::Relaxed) && !client_closed.load(Ordering::Relaxed) {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(msg) => {
                if let Some(_pong_b64) = msg.strip_prefix("__PONG__:") {
                    if write_ws_pong(&mut write_stream, &[], false).is_err() {
                        break;
                    }
                } else if write_ws_text(&mut write_stream, &msg, false).is_err() {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    client_closed.store(true, Ordering::Relaxed);
    let _ = write_ws_close(&mut write_stream, false);
    hub.unregister(client_id);
    if let Some(h) = reader_handle {
        let _ = h.join();
    }
}

/// Optional helper for tests or external scripts: perform a simple synchronous HTTP GET against `addr`.
pub fn http_get_raw(
    addr: SocketAddr,
    path: &str,
    origin: Option<&str>,
) -> io::Result<(u16, String)> {
    use std::io::{Read, Write};
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    let mut req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    if let Some(o) = origin {
        req.push_str(&format!("Origin: {o}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut raw = String::new();
    stream.read_to_string(&mut raw)?;
    let status = raw
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let body = raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    Ok((status, body))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ws::WsClient;

    fn sample_recipe() -> RecipeSummaryDto {
        RecipeSummaryDto {
            name_cn: "人造暗物质β".to_string(),
            recipe_id: Some(36763),
            recipe_level: 740,
            max_progress: 5130,
            max_quality: 12716,
            target_quality: None,
            max_durability: 35,
            base_progress: 300,
            base_quality: 307,
            is_expert: false,
            utility_mode: "常规HQ".to_string(),
            stellar_steady_hand_charges: 0,
        }
    }

    fn sample_craft_state(step: u16, progress: u32, quality: u32) -> CraftStateDto {
        CraftStateDto {
            step,
            durability: 35,
            max_durability: 35,
            progress,
            max_progress: 5130,
            quality,
            max_quality: 12716,
            cp: 764,
            max_cp: 764,
            condition: "Normal".to_string(),
            condition_cn: "通常".to_string(),
            steady_hand_left: 0,
            steady_hand_charges: 0,
            buffs: BuffsDto::default(),
        }
    }

    #[test]
    fn rest_endpoints_origin_policy_and_ws_realtime_events_work_end_to_end() {
        let mut server = LocalApiServer::start(0).expect("start local api on ephemeral port");
        let addr = server.bound_addr();
        assert_eq!(addr.ip().to_string(), "127.0.0.1");

        server.update_health(
            true,
            Some(ModelInfo {
                engine: "RL-PUCT".to_string(),
                format_version: 1,
                feature_dim: 128,
                num_actions: 38,
                hidden_dim: 192,
                num_res_blocks: 3,
                file_name: "craft-rl-v1.icxv".to_string(),
            }),
        );
        server.update_bindings(BindingsSnapshot {
            schema_version: PROTOCOL_SCHEMA_VERSION,
            job: "Wvr".to_string(),
            job_cn: "裁衣".to_string(),
            actions: vec![ActionBindingDto {
                action_id: 23,
                canonical_name: "Reflect".to_string(),
                cn_name: "闲静".to_string(),
                keybind: Some("Shift+1".to_string()),
                is_keyboard_keybind: true,
                is_mouse_keybind: false,
                hotbar: Some(1),
                slot: Some(0),
                screen_rect: None,
            }],
            system: SystemKeybindsDto {
                confirm: Some("Num0".to_string()),
                cancel: Some("Num.".to_string()),
                escape: Some("Esc".to_string()),
                recipe_note: Some("N".to_string()),
                duty_action_1: None,
                duty_action_2: None,
            },
        });

        // 1. REST health / state / bindings (no Origin and localhost allowed)
        let (st, body) = http_get_raw(addr, "/v1/health", None).expect("health");
        assert_eq!(st, 200);
        let health: HealthResponse = serde_json::from_str(&body).expect("parse health");
        assert!(health.ok);
        assert_eq!(health.schema_version, 1);
        assert!(health.monitoring);
        assert_eq!(
            health
                .model_info
                .as_ref()
                .map(|m| (m.format_version, m.feature_dim)),
            Some((1, 128))
        );

        let (st, body) = http_get_raw(addr, "/v1/bindings", Some("http://localhost:3000"))
            .expect("bindings localhost");
        assert_eq!(st, 200);
        let bindings: BindingsSnapshot = serde_json::from_str(&body).expect("parse bindings");
        assert_eq!(bindings.system.confirm.as_deref(), Some("Num0"));
        assert_eq!(bindings.actions.len(), 1);

        let (st, _body) = http_get_raw(addr, "/v1/state", Some("http://127.0.0.1:8080"))
            .expect("state 127.0.0.1");
        assert_eq!(st, 200);

        // 2. Origin security guard: public domain must receive 403 Forbidden on both REST and WS
        let (st_bad_rest, _) = http_get_raw(addr, "/v1/health", Some("https://evil.example.com"))
            .expect("bad origin rest");
        assert_eq!(st_bad_rest, 403);

        let ws_url = format!("ws://{addr}/v1/events");
        let bad_ws = WsClient::connect(
            &ws_url,
            Some("https://attacker.example.org"),
            Duration::from_secs(2),
        );
        assert!(
            matches!(bad_ws, Err(WsError::Handshake(ref s)) if s.contains("403")),
            "public Origin must be rejected with 403 Forbidden"
        );

        // 3. Connect WS client (no Origin) -> immediately receives `hello`
        let mut ws = WsClient::connect(&ws_url, None, Duration::from_secs(2)).expect("ws connect");
        ws.set_read_timeout(Some(Duration::from_secs(2)))
            .expect("timeout");
        let hello_raw = ws.read_text().expect("read hello").expect("hello text");
        let hello: ServerEvent = serde_json::from_str(&hello_raw).expect("parse hello");
        match hello {
            ServerEvent::Hello {
                schema_version,
                monitoring,
                bindings,
                ..
            } => {
                assert_eq!(schema_version, 1);
                assert!(monitoring);
                assert_eq!(bindings.system.confirm.as_deref(), Some("Num0"));
            }
            other => panic!("expected Hello, got {other:?}"),
        }

        // Wait briefly so hub registers client count
        assert_eq!(server.connected_clients(), 1);

        // 4. Publish crafting start + recommendation -> receives craft_started, craft_state, recommendation
        let rec = RecommendationPayload {
            state_seq: 0,
            step: 1,
            source: "RL-PUCT".to_string(),
            in_kill_zone: false,
            win_prob: 0.99,
            predicted_completion_prob: 1.0,
            expected_steps: Some(14.0),
            effective_speed_pref: 0.65,
            auto_stance_label: "自动·均衡".to_string(),
            elapsed_us: 12000,
            simulations: 10000,
            top3: vec![RecommendedActionDto {
                action_id: 23,
                canonical_name: "Reflect".to_string(),
                cn_name: "闲静".to_string(),
                keybind: Some("Shift+1".to_string()),
                is_mouse_keybind: false,
                hotbar: Some(1),
                slot: Some(0),
                score: 0.97,
                expected_quality: 12716,
                completion_rate: 1.0,
                max_quality_prob: 0.99,
                expected_steps: Some(14.0),
                delta_cp: -6,
                delta_durability: -10,
                tag: "闲静起手".to_string(),
            }],
        };
        server.publish_state(
            StateSnapshot {
                monitoring: true,
                window_open: true,
                craft_status: CraftStatus::Crafting,
                job: "Wvr".to_string(),
                job_cn: "裁衣".to_string(),
                level: 100,
                recipe: Some(sample_recipe()),
                craft_state: Some(sample_craft_state(1, 0, 0)),
                is_casting_transition: false,
                is_settled: true,
                recommendation: Some(rec),
                ..Default::default()
            },
            None,
        );

        let mut received = Vec::new();
        for _ in 0..3 {
            let txt = ws.read_text().expect("read ev").expect("event text");
            received.push(serde_json::from_str::<ServerEvent>(&txt).expect("parse ev"));
        }
        assert!(matches!(received[0], ServerEvent::CraftStarted { .. }));
        assert!(matches!(
            received[1],
            ServerEvent::CraftState {
                is_settled: true,
                ..
            }
        ));
        assert!(matches!(
            received[2],
            ServerEvent::Recommendation { ref recommendation }
                if recommendation.step == 1 && recommendation.top3[0].canonical_name == "Reflect"
        ));

        // 5. Publish craft ended -> receives craft_state + craft_ended
        server.publish_state(
            StateSnapshot {
                monitoring: true,
                window_open: false,
                craft_status: CraftStatus::Completed,
                job: "Wvr".to_string(),
                job_cn: "裁衣".to_string(),
                level: 100,
                recipe: Some(sample_recipe()),
                craft_state: Some(sample_craft_state(14, 5130, 12716)),
                is_casting_transition: false,
                is_settled: false,
                recommendation: None,
                ..Default::default()
            },
            Some(CraftEndedPayload {
                state_seq: 0,
                outcome: CraftStatus::Completed,
                steps: 14,
                final_progress: 5130,
                max_progress: 5130,
                final_quality: 12716,
                max_quality: 12716,
                target_quality: None,
                hit_target: true,
            }),
        );

        let ev_s: ServerEvent = serde_json::from_str(&ws.read_text().unwrap().unwrap()).unwrap();
        let ev_e: ServerEvent = serde_json::from_str(&ws.read_text().unwrap().unwrap()).unwrap();
        assert!(matches!(
            ev_s,
            ServerEvent::CraftState {
                craft_status: CraftStatus::Completed,
                ..
            }
        ));
        assert!(matches!(
            ev_e,
            ServerEvent::CraftEnded { ref ended } if ended.outcome == CraftStatus::Completed && ended.hit_target
        ));

        ws.close();
        server.stop();
    }

    #[test]
    fn clear_to_idle_resets_live_crafting_fields_and_broadcasts_idle_event() {
        let mut server = LocalApiServer::start(0).expect("start local api on ephemeral port");
        let addr = server.bound_addr();

        server.publish_state(
            StateSnapshot {
                monitoring: true,
                window_open: true,
                craft_status: CraftStatus::Crafting,
                job: "Wvr".to_string(),
                job_cn: "裁衣".to_string(),
                level: 100,
                recipe: Some(sample_recipe()),
                craft_state: Some(sample_craft_state(3, 1200, 3400)),
                is_casting_transition: false,
                is_settled: true,
                recommendation: Some(RecommendationPayload {
                    state_seq: 0,
                    step: 3,
                    source: "RL-PUCT".to_string(),
                    in_kill_zone: false,
                    win_prob: 0.95,
                    predicted_completion_prob: 1.0,
                    expected_steps: Some(11.0),
                    effective_speed_pref: 0.5,
                    auto_stance_label: "自动·均衡".to_string(),
                    elapsed_us: 9000,
                    simulations: 4000,
                    top3: Vec::new(),
                }),
                ..Default::default()
            },
            None,
        );

        let ws_url = format!("ws://{addr}/v1/events");
        let mut ws = WsClient::connect(&ws_url, None, Duration::from_secs(2)).expect("ws connect");
        ws.set_read_timeout(Some(Duration::from_secs(2)))
            .expect("timeout");
        let _hello = ws.read_text().expect("read hello").expect("hello");

        server.clear_to_idle();

        let (st, body) = http_get_raw(addr, "/v1/state", None).expect("get state");
        assert_eq!(st, 200);
        let snap: StateSnapshot = serde_json::from_str(&body).expect("parse state");
        assert!(!snap.window_open);
        assert_eq!(snap.craft_status, CraftStatus::Idle);
        assert!(snap.recipe.is_none());
        assert!(snap.craft_state.is_none());
        assert!(snap.recommendation.is_none());
        assert!(!snap.is_settled);
        assert!(!snap.is_casting_transition);
        assert_eq!(snap.job, "Wvr");
        let seq_after_clear = snap.state_seq;

        let ev_raw = ws.read_text().expect("read idle ev").expect("idle text");
        let ev: ServerEvent = serde_json::from_str(&ev_raw).expect("parse idle ev");
        assert!(matches!(
            ev,
            ServerEvent::CraftState {
                window_open: false,
                craft_status: CraftStatus::Idle,
                is_casting_transition: false,
                is_settled: false,
                craft_state: None,
                ..
            }
        ));

        // Second clear_to_idle is an idempotent no-op (state_seq unchanged).
        server.clear_to_idle();
        let (_, body2) = http_get_raw(addr, "/v1/state", None).expect("get state 2");
        let snap2: StateSnapshot = serde_json::from_str(&body2).expect("parse state 2");
        assert_eq!(snap2.state_seq, seq_after_clear);

        ws.close();
        server.stop();
    }
}
