#import "notist/ssg": Page

@!Page {
    title: "接口说明",
    description: "icexiv-craft-helper 本地只读 HTTP REST 与 WebSocket v1 接口说明、限制与调用示例。",
}

# Local API 接口说明

`icexiv-craft-helper` 内置了一个本地只读 HTTP/1.1 + RFC 6455 WebSocket 服务（由 `local-api` 实现，启用 `#![forbid(unsafe_code)]`），用来给 OBS 浏览器源、自定义 HUD 或本地脚本读取实时制作状态和推荐动作。

本文档直接对照以下源码：

- 协议类型与 WS 帧：`crates/local-api/src/protocol.rs`、`crates/local-api/src/ws.rs`
- 服务端：`crates/local-api/src/lib.rs`
- 桌面端对接：`apps/icexiv-craft-helper/src/local_api_bridge.rs`、`apps/icexiv-craft-helper/src/runtime.rs`、`apps/icexiv-craft-helper/src/state.rs`

## 1. 安全限制与版本说明

| 项目 | 行为 |
| :--- | :--- |
| **默认关闭** | `config.json` 默认 `local_api_enabled: false`、`local_api_port: 17410`，需要在设置页手动打开。 |
| **仅监听回环地址** | `LocalApiServer::start(port)` 固定只绑 `127.0.0.1:<port>`，不监听局域网或 `0.0.0.0`。 |
| **只读无控制接口** | HTTP 只接受 `GET`，其他方法一律返回 `405 Method Not Allowed`。WebSocket 只推不收，客户端发过来的文本帧会被直接忽略，没有任何输入或控制接口。 |
| **`Origin` 白名单** | HTTP 和 WebSocket 握手都会过 `is_allowed_origin` 检查：允许**不带 `Origin` 头**（CLI / Rust / Python / OBS）、`null`、`file://...`、`tauri://...`，以及主机名为 `localhost` / `127.0.0.1` / `[::1]` 的 `http://` 和 `https://`；**其他域名（包括 `localhost.evil.com` 这类伪装）一律返回 `403 Forbidden`**，防止网页跨站连上本地 WS。 |
| **版本兼容** | 当前 `PROTOCOL_SCHEMA_VERSION = 1`，路由带 `/v1/` 前缀，`HealthResponse`、`StateSnapshot`、`BindingsSnapshot` 和 WS `hello` 里都有 `schema_version: 1`。v1 内只做向后兼容的新增字段（客户端解析时忽略未知字段即可），破坏性改动会升级版本号。 |

### 开启方式

在桌面端「设置」里勾选开启，或者改 `~/.config/icexiv-craft-helper/config.json`（Windows 在 `%APPDATA%\icexiv-craft-helper\config.json`）：

```json
{
  "local_api_enabled": true,
  "local_api_port": 17410
}
```

## 2. HTTP REST 接口

所有 HTTP 接口共用以下规则：

- 只支持 `GET`；
- **忽略查询参数**（服务端解析请求行时按 `?` 截断）；
- 成功响应头固定带 `Content-Type: application/json; charset=utf-8`、`Cache-Control: no-store`、`Connection: close`。

### 路由列表

| 方法 | 路径 | 返回结构 | 用途 |
| :--- | :--- | :--- | :--- |
| `GET` | `/v1/health` | `HealthResponse` | 服务状态、协议版本、是否在监控、当前 RL 模型信息、在线 WS 客户端数 |
| `GET` | `/v1/state` | `StateSnapshot` | 当前制作状态快照（职业、属性、配方、工次/球色/Buff、结算状态、Top-3 推荐） |
| `GET` | `/v1/bindings` | `BindingsSnapshot` | 当前职业 38 个制作技能的按键绑定、热键栏坐标和系统快捷键 |
| `GET` | `/v1/events` | WebSocket 升级 | 实时事件流（普通 HTTP GET 返回 `426`） |

### 错误状态码

错误响应同样返回 `Content-Type: application/json`：

| 状态码 | 原因 | 响应体 |
| :---: | :--- | :--- |
| `400 Bad Request` | `/v1/events` 握手缺少 `Sec-WebSocket-Key` | `{"error":"missing Sec-WebSocket-Key"}` |
| `403 Forbidden` | `Origin` 不在本地白名单内（REST 和 WS 均生效） | `{"error":"forbidden origin"}` |
| `404 Not Found` | 路径不存在 | `{"error":"not found"}` |
| `405 Method Not Allowed` | 使用了非 `GET` 方法 | `{"error":"method not allowed (read-only API)"}` |
| `426 Upgrade Required` | 直接 GET `/v1/events` 而未发起 WebSocket Upgrade | `{"error":"websocket upgrade required"}` |

### 返回示例

#### `GET /v1/health`

```json
{
  "ok": true,
  "schema_version": 1,
  "monitoring": true,
  "model_info": {
    "engine": "RL-PUCT",
    "format_version": 2,
    "feature_dim": 296,
    "num_actions": 38,
    "hidden_dim": 256,
    "num_res_blocks": 0,
    "file_name": "craft-rl-v2.icxv"
  },
  "connected_clients": 1
}
```

#### `GET /v1/state`

```json
{
  "schema_version": 1,
  "state_seq": 12,
  "monitoring": true,
  "window_open": true,
  "craft_status": "crafting",
  "job": "Wvr",
  "job_cn": "裁衣",
  "level": 100,
  "stats": {
    "craftsmanship": 5634,
    "control": 5629,
    "max_cp": 764,
    "specialist": false,
    "manipulation": true,
    "splendorous_good_bonus": false
  },
  "recipe": {
    "name_cn": "人造暗物质β",
    "recipe_id": 36763,
    "recipe_level": 740,
    "max_progress": 5130,
    "max_quality": 12716,
    "target_quality": null,
    "max_durability": 35,
    "base_progress": 300,
    "base_quality": 307,
    "is_expert": false,
    "utility_mode": "常规HQ",
    "stellar_steady_hand_charges": 0
  },
  "craft_state": {
    "step": 1,
    "durability": 35,
    "max_durability": 35,
    "progress": 0,
    "max_progress": 5130,
    "quality": 0,
    "max_quality": 12716,
    "cp": 764,
    "max_cp": 764,
    "condition": "Normal",
    "condition_cn": "通常",
    "steady_hand_left": 0,
    "steady_hand_charges": 0,
    "buffs": {
      "inner_quiet": 0,
      "waste_not": 0,
      "innovation": 0,
      "veneration": 0,
      "great_strides": 0,
      "muscle_memory": 0,
      "manipulation": 0,
      "expedience": false,
      "trained_perfection_available": true,
      "trained_perfection_active": false,
      "heart_and_soul_available": false,
      "heart_and_soul_active": false,
      "quick_innovation_available": false,
      "careful_observation_charges": 0
    }
  },
  "is_casting_transition": false,
  "is_settled": true,
  "recommendation": {
    "state_seq": 12,
    "step": 1,
    "source": "RL-SH",
    "in_kill_zone": false,
    "win_prob": 0.99,
    "predicted_completion_prob": 1.0,
    "expected_steps": 14.0,
    "effective_speed_pref": 0.65,
    "auto_stance_label": "自动·均衡",
    "elapsed_us": 12000,
    "simulations": 10000,
    "top3": [
      {
        "action_id": 1,
        "canonical_name": "Reflect",
        "cn_name": "闲静",
        "keybind": "Shift+1",
        "is_mouse_keybind": false,
        "hotbar": 1,
        "slot": 1,
        "score": 0.99,
        "expected_quality": 12716,
        "completion_rate": 1.0,
        "max_quality_prob": 0.99,
        "expected_steps": 14.0,
        "delta_cp": -6,
        "delta_durability": -10,
        "tag": "闲静起手"
      }
    ]
  }
}
```

#### `GET /v1/bindings`

```json
{
  "schema_version": 1,
  "job": "Wvr",
  "job_cn": "裁衣",
  "actions": [
    {
      "action_id": 1,
      "canonical_name": "Reflect",
      "cn_name": "闲静",
      "keybind": "Shift+1",
      "is_keyboard_keybind": true,
      "is_mouse_keybind": false,
      "hotbar": 1,
      "slot": 1,
      "screen_rect": {
        "x": 612.0,
        "y": 980.0,
        "width": 40.0,
        "height": 40.0
      }
    }
  ],
  "system": {
    "confirm": "Num0",
    "cancel": "Num.",
    "escape": "Esc",
    "recipe_note": "N",
    "duty_action_1": null,
    "duty_action_2": null
  }
}
```

## 3. WebSocket 事件流（`ws://127.0.0.1:17410/v1/events`）

### 建连与初始化

1. 客户端向 `/v1/events` 发起标准 RFC 6455 Upgrade 请求，服务端检查 `Origin` 和 `Sec-WebSocket-Key` 后返回 `101 Switching Protocols`。
2. 连上后服务端会**立刻发第一帧 `hello`**，里面已经带了完整的 `state` 和 `bindings`，不用再额外拉 REST。

### 6 种事件

每帧都是 UTF-8 JSON 文本，用 **`"event"`** 字段区分事件类型（不是 `"type"`）：

| `event` | 什么时候推送 | JSON 字段 |
| :--- | :--- | :--- |
| `hello` | 握手成功后立刻发一次 | `{ "event": "hello", "schema_version": 1, "monitoring": bool, "model_info": ModelInfo \| null, "state": StateSnapshot, "bindings": BindingsSnapshot }` |
| `bindings_updated` | 切职业、`.DAT` 热重载或分辨率/校准变动导致 `BindingsSnapshot` 变化时 | `{ "event": "bindings_updated", "bindings": BindingsSnapshot }` |
| `craft_started` | `craft_status` 从非 `crafting` 变成 `crafting`，且 `recipe` 和 `craft_state` 都非空时 | `{ "event": "craft_started", "state_seq": u64, "recipe": RecipeSummaryDto, "craft_state": CraftStateDto }` |
| `craft_state` | 核心制作字段变化（监控开关、窗口开闭、状态、职业/等级/三围、配方、工次/耐久/进展/品质/CP/球色/Buff、施法过渡或结算状态变化）或 `update_health` 变动时 | `{ "event": "craft_state", "state_seq": u64, "monitoring": bool, "window_open": bool, "craft_status": CraftStatus, "is_casting_transition": bool, "is_settled": bool, "craft_state": CraftStateDto \| null }` |
| `recommendation` | 仅在 `is_settled == true && !is_casting_transition` 且 `top3` 非空时推送；与同批 `craft_state` 共用同一个递增 `state_seq`，按 `(step, state_seq, top1_name, top3_len)` 去重 | `{ "event": "recommendation", "recommendation": RecommendationPayload }` |
| `craft_ended` | 本炉进入终态（`completed` / `broken` / `aborted`）时 | `{ "event": "craft_ended", "ended": CraftEndedPayload }` |

典型推送顺序：开炉时 `craft_started` → `craft_state` → `recommendation`；结束时 `craft_state` → `craft_ended`。

### 队列、心跳与重连

- **单帧大小上限**：`MAX_FRAME_PAYLOAD = 8 MiB`（`crates/local-api/src/ws.rs`）。
- **发送队列**：每个连接独立一个容量 `256` 的有界队列（`mpsc::sync_channel::<String>(256)`）。如果客户端消费太慢导致队列满，服务端会丢掉最新广播而不踢断开；客户端如果发现 `state_seq` 跳号，调一次 `GET /v1/state` 即可补齐。
- **Ping / Pong**：服务端不会主动发 `Ping`，但收到客户端发来的 `Ping` 会立刻回空载荷 `Pong`。客户端可以每 `15–30s` 发一次 `Ping` 做保活。
- **重连**：建议用指数退避（例如 `500ms → 1s → 2s → 5s`）；重连后直接用首帧 `hello` 覆盖本地状态即可。

## 4. 调用示例

### `curl`

```sh
curl -s http://127.0.0.1:17410/v1/health | jq .
curl -s http://127.0.0.1:17410/v1/state | jq '{seq: .state_seq, status: .craft_status, top1: .recommendation.top3[0].cn_name}'
curl -s http://127.0.0.1:17410/v1/bindings | jq '{job: .job_cn, confirm: .system.confirm, count: (.actions | length)}'

# 测试 Origin 拦截（应返回 403）
curl -i -H 'Origin: https://evil.example.com' http://127.0.0.1:17410/v1/health
```

### `websocat`

```sh
websocat ws://127.0.0.1:17410/v1/events | jq -c '{event, state_seq: (.state_seq // .recommendation.state_seq // .ended.state_seq)}'
```

### TypeScript（浏览器本地页 / Bun / Node 22+）

```ts
type ServerEvent =
  | { event: "hello"; schema_version: number; monitoring: boolean; state: any; bindings: any }
  | { event: "bindings_updated"; bindings: any }
  | { event: "craft_started"; state_seq: number; recipe: any; craft_state: any }
  | { event: "craft_state"; state_seq: number; craft_status: string; is_settled: boolean; craft_state: any | null }
  | { event: "recommendation"; recommendation: { state_seq: number; step: number; top3: Array<{ cn_name: string; keybind: string | null }> } }
  | { event: "craft_ended"; ended: { state_seq: number; outcome: string; steps: number; hit_target: boolean } };

function connect(url = "ws://127.0.0.1:17410/v1/events", retryMs = 500) {
  const ws = new WebSocket(url);

  ws.onmessage = (msg) => {
    const ev: ServerEvent = JSON.parse(String(msg.data));
    switch (ev.event) {
      case "hello":
        console.log(`[hello] schema=v${ev.schema_version} status=${ev.state.craft_status}`);
        break;
      case "recommendation": {
        const top1 = ev.recommendation.top3[0];
        if (top1) {
          console.log(`[step ${ev.recommendation.step}] ${top1.cn_name} (${top1.keybind ?? "无热键"})`);
        }
        break;
      }
      case "craft_ended":
        console.log(`[ended] ${ev.ended.outcome} in ${ev.ended.steps} steps (hit=${ev.ended.hit_target})`);
        break;
    }
  };

  ws.onclose = () => {
    const next = Math.min(retryMs * 2, 5000);
    setTimeout(() => connect(url, next), retryMs);
  };
}

connect();
```

### Rust（使用 `local-api` 自带的 `WsClient`）

```rust
use std::time::Duration;
use local_api::ws::WsClient;
use local_api::ServerEvent;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut ws = WsClient::connect(
        "ws://127.0.0.1:17410/v1/events",
        None,
        Duration::from_secs(3),
    )?;
    ws.set_read_timeout(Some(Duration::from_secs(1)))?;

    loop {
        if let Some(raw) = ws.read_text()? {
            match serde_json::from_str::<ServerEvent>(&raw)? {
                ServerEvent::Hello { state, .. } => {
                    println!("connected: status={:?}, seq={}", state.craft_status, state.state_seq);
                }
                ServerEvent::Recommendation { recommendation } => {
                    if let Some(top1) = recommendation.top3.first() {
                        println!(
                            "step {} -> {} ({:?})",
                            recommendation.step, top1.cn_name, top1.keybind
                        );
                    }
                }
                ServerEvent::CraftEnded { ended } => {
                    println!("craft ended: {:?}, hit_target={}", ended.outcome, ended.hit_target);
                }
                _ => {}
            }
        }
    }
}
```

完整字段和枚举值见[数据结构](schema.md)。
