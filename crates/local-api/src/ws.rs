use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use thiserror::Error;

const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_FRAME_PAYLOAD: usize = 8 * 1024 * 1024; // 8 MiB safety cap

#[derive(Debug, Error)]
pub enum WsError {
    #[error("IO 错误: {0}")]
    Io(#[from] io::Error),
    #[error("无效的 URL: {0}")]
    InvalidUrl(String),
    #[error("HTTP/WebSocket 握手失败: {0}")]
    Handshake(String),
    #[error("WebSocket 协议错误: {0}")]
    Protocol(String),
    #[error("对端已关闭连接")]
    Closed,
}

/// Parsed HTTP/1.1 request head (only GET endpoints are used).
#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: HashMap<String, String>,
}

impl HttpRequest {
    pub fn header(&self, lower_name: &str) -> Option<&str> {
        self.headers.get(lower_name).map(String::as_str)
    }

    pub fn is_websocket_upgrade(&self) -> bool {
        let upgrade_ok = self
            .header("upgrade")
            .is_some_and(|v| v.eq_ignore_ascii_case("websocket"));
        let conn_ok = self.header("connection").is_some_and(|v| {
            v.split(',')
                .any(|part| part.trim().eq_ignore_ascii_case("upgrade"))
        });
        upgrade_ok && conn_ok && self.header("sec-websocket-key").is_some()
    }
}

/// Read an HTTP/1.1 request head from a TCP stream.
pub fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, WsError> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Err(WsError::Closed);
    }
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| WsError::Handshake("missing HTTP method".into()))?
        .to_string();
    let raw_target = parts
        .next()
        .ok_or_else(|| WsError::Handshake("missing HTTP target".into()))?;
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut headers = HashMap::new();
    for _ in 0..64 {
        let mut line = String::new();
        let read = reader.read_line(&mut line)?;
        if read == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    Ok(HttpRequest {
        method,
        path,
        headers,
    })
}

/// Write a simple HTTP/1.1 JSON or plain response and flush.
pub fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)?;
    stream.flush()
}

/// Complete RFC 6455 server-side handshake (`101 Switching Protocols`).
pub fn write_ws_upgrade_response(stream: &mut TcpStream, sec_ws_key: &str) -> io::Result<()> {
    let accept = compute_ws_accept_key(sec_ws_key);
    write!(
        stream,
        "HTTP/1.1 101 Switching Protocols\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Accept: {accept}\r\n\r\n"
    )?;
    stream.flush()
}

/// RFC 6455 Sec-WebSocket-Accept = Base64(SHA-1(key + GUID)).
pub fn compute_ws_accept_key(client_key: &str) -> String {
    let mut input = Vec::with_capacity(client_key.len() + WS_GUID.len());
    input.extend_from_slice(client_key.trim().as_bytes());
    input.extend_from_slice(WS_GUID.as_bytes());
    let digest = sha1_digest(&input);
    base64_encode(&digest)
}

/// Decoded WebSocket message frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WsMessage {
    Text(String),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    Close,
}

/// Write a single RFC 6455 frame. Clients MUST set `mask = true`; servers MUST set `mask = false`.
pub fn write_ws_frame<W: Write>(
    writer: &mut W,
    opcode: u8,
    payload: &[u8],
    mask: bool,
) -> io::Result<()> {
    let mut header = Vec::with_capacity(14);
    header.push(0x80 | (opcode & 0x0F));
    let mask_bit = if mask { 0x80u8 } else { 0x00u8 };
    let len = payload.len();
    if len < 126 {
        header.push(mask_bit | (len as u8));
    } else if len <= 65_535 {
        header.push(mask_bit | 126);
        header.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        header.push(mask_bit | 127);
        header.extend_from_slice(&(len as u64).to_be_bytes());
    }
    if mask {
        let mask_key = next_mask_key();
        header.extend_from_slice(&mask_key);
        writer.write_all(&header)?;
        let mut masked = Vec::with_capacity(len);
        for (i, &b) in payload.iter().enumerate() {
            masked.push(b ^ mask_key[i & 3]);
        }
        writer.write_all(&masked)?;
    } else {
        writer.write_all(&header)?;
        writer.write_all(payload)?;
    }
    writer.flush()
}

pub fn write_ws_text<W: Write>(writer: &mut W, text: &str, mask: bool) -> io::Result<()> {
    write_ws_frame(writer, 0x1, text.as_bytes(), mask)
}

pub fn write_ws_pong<W: Write>(writer: &mut W, payload: &[u8], mask: bool) -> io::Result<()> {
    write_ws_frame(writer, 0xA, payload, mask)
}

pub fn write_ws_close<W: Write>(writer: &mut W, mask: bool) -> io::Result<()> {
    write_ws_frame(writer, 0x8, &[], mask)
}

/// Read one complete RFC 6455 message (handling fragmented text frames transparently).
pub fn read_ws_message<R: Read>(reader: &mut R) -> Result<WsMessage, WsError> {
    let mut assembled_opcode: Option<u8> = None;
    let mut assembled_buf: Vec<u8> = Vec::new();

    loop {
        let mut hdr = [0u8; 2];
        match reader.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Err(WsError::Closed),
            Err(e) => return Err(WsError::Io(e)),
        }
        let fin = (hdr[0] & 0x80) != 0;
        let opcode = hdr[0] & 0x0F;
        let masked = (hdr[1] & 0x80) != 0;
        let len_code = hdr[1] & 0x7F;

        let payload_len: usize = match len_code {
            0..=125 => usize::from(len_code),
            126 => {
                let mut ext = [0u8; 2];
                reader.read_exact(&mut ext)?;
                usize::from(u16::from_be_bytes(ext))
            }
            127 => {
                let mut ext = [0u8; 8];
                reader.read_exact(&mut ext)?;
                let v = u64::from_be_bytes(ext);
                usize::try_from(v)
                    .map_err(|_| WsError::Protocol("frame payload length overflow".into()))?
            }
            _ => unreachable!(),
        };

        if payload_len > MAX_FRAME_PAYLOAD {
            return Err(WsError::Protocol(format!(
                "frame payload {payload_len} exceeds max {MAX_FRAME_PAYLOAD}"
            )));
        }

        let mask_key = if masked {
            let mut k = [0u8; 4];
            reader.read_exact(&mut k)?;
            Some(k)
        } else {
            None
        };

        let mut payload = vec![0u8; payload_len];
        if payload_len > 0 {
            reader.read_exact(&mut payload)?;
            if let Some(k) = mask_key {
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= k[i & 3];
                }
            }
        }

        match opcode {
            0x8 => return Ok(WsMessage::Close),
            0x9 => return Ok(WsMessage::Ping(payload)),
            0xA => return Ok(WsMessage::Pong(payload)),
            0x1 | 0x2 => {
                if fin && assembled_opcode.is_none() {
                    let s = String::from_utf8(payload)
                        .map_err(|e| WsError::Protocol(format!("invalid UTF-8: {e}")))?;
                    return Ok(WsMessage::Text(s));
                }
                assembled_opcode = Some(opcode);
                assembled_buf.clear();
                assembled_buf.extend_from_slice(&payload);
            }
            0x0 => {
                if assembled_opcode.is_none() {
                    return Err(WsError::Protocol("unexpected continuation frame".into()));
                }
                if assembled_buf.len().saturating_add(payload.len()) > MAX_FRAME_PAYLOAD {
                    return Err(WsError::Protocol("fragmented message exceeds limit".into()));
                }
                assembled_buf.extend_from_slice(&payload);
                if fin {
                    let s = String::from_utf8(assembled_buf)
                        .map_err(|e| WsError::Protocol(format!("invalid UTF-8: {e}")))?;
                    return Ok(WsMessage::Text(s));
                }
            }
            other => {
                return Err(WsError::Protocol(format!("unsupported opcode 0x{other:x}")));
            }
        }
    }
}

/// Minimal synchronous RFC 6455 WebSocket client for loopback `ws://` URLs.
pub struct WsClient {
    stream: TcpStream,
    reader: BufReader<TcpStream>,
}

impl WsClient {
    /// Connect to a `ws://host:port/path` endpoint with an optional `Origin` header.
    pub fn connect(url: &str, origin: Option<&str>, timeout: Duration) -> Result<Self, WsError> {
        let (addr_str, host_header, path) = parse_ws_url(url)?;
        let addr: SocketAddr = addr_str.parse().or_else(|_| {
            std::net::ToSocketAddrs::to_socket_addrs(&addr_str)
                .ok()
                .and_then(|mut it| it.next())
                .ok_or_else(|| WsError::InvalidUrl(url.to_string()))
        })?;
        let mut stream = TcpStream::connect_timeout(&addr, timeout)?;
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        let _ = stream.set_nodelay(true);

        let key_bytes = [
            next_mask_key(),
            next_mask_key(),
            next_mask_key(),
            next_mask_key(),
        ];
        let mut raw_key = [0u8; 16];
        for (i, chunk) in key_bytes.iter().enumerate() {
            raw_key[i * 4..(i + 1) * 4].copy_from_slice(chunk);
        }
        let ws_key = base64_encode(&raw_key);

        let mut req = format!(
            "GET {path} HTTP/1.1\r\n\
             Host: {host_header}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: {ws_key}\r\n\
             Sec-WebSocket-Version: 13\r\n"
        );
        if let Some(orig) = origin {
            req.push_str(&format!("Origin: {orig}\r\n"));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let mut reader = BufReader::new(stream.try_clone()?);
        let mut status_line = String::new();
        let n = reader.read_line(&mut status_line)?;
        if n == 0 {
            return Err(WsError::Closed);
        }
        if !status_line.contains(" 101 ") {
            return Err(WsError::Handshake(status_line.trim().to_string()));
        }

        let mut accept_header: Option<String> = None;
        for _ in 0..64 {
            let mut line = String::new();
            let r = reader.read_line(&mut line)?;
            if r == 0 {
                break;
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':')
                && k.trim().eq_ignore_ascii_case("sec-websocket-accept")
            {
                accept_header = Some(v.trim().to_string());
            }
        }
        let expected_accept = compute_ws_accept_key(&ws_key);
        if accept_header.as_deref() != Some(expected_accept.as_str()) {
            return Err(WsError::Handshake(format!(
                "Sec-WebSocket-Accept mismatch: got {:?}, expected {}",
                accept_header, expected_accept
            )));
        }

        Ok(Self { stream, reader })
    }

    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.stream.set_read_timeout(timeout)
    }

    pub fn read_text(&mut self) -> Result<Option<String>, WsError> {
        loop {
            match read_ws_message(&mut self.reader) {
                Ok(WsMessage::Text(t)) => return Ok(Some(t)),
                Ok(WsMessage::Ping(p)) => {
                    write_ws_pong(&mut self.stream, &p, true)?;
                }
                Ok(WsMessage::Pong(_)) => {}
                Ok(WsMessage::Close) => return Err(WsError::Closed),
                Err(WsError::Io(e))
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    return Ok(None);
                }
                Err(e) => return Err(e),
            }
        }
    }

    pub fn send_text(&mut self, text: &str) -> io::Result<()> {
        write_ws_text(&mut self.stream, text, true)
    }

    pub fn close(&mut self) {
        let _ = write_ws_close(&mut self.stream, true);
    }
}

fn parse_ws_url(url: &str) -> Result<(String, String, String), WsError> {
    let rest = url
        .strip_prefix("ws://")
        .ok_or_else(|| WsError::InvalidUrl(format!("only ws:// supported: {url}")))?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if host_port.is_empty() {
        return Err(WsError::InvalidUrl(url.to_string()));
    }
    let addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };
    Ok((addr, host_port.to_string(), path.to_string()))
}

fn next_mask_key() -> [u8; 4] {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let c = COUNTER.fetch_add(0x517C_C1B7_2722_0A95, Ordering::Relaxed);
    let mixed = (t ^ c).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((mixed ^ (mixed >> 32)) as u32).to_be_bytes()
}

/// FIPS 180-4 SHA-1 digest (used exclusively for RFC 6455 Sec-WebSocket-Accept).
pub fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 80];
    for chunk in padded.as_chunks::<64>().0 {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC_u32),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    for (i, word) in [h0, h1, h2, h3, h4].iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Standard Base64 encoder (RFC 4648).
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc6455_accept_key_matches_spec_vector() {
        assert_eq!(
            compute_ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[test]
    fn frame_encode_decode_roundtrip_small_and_medium_masked_and_unmasked() {
        for mask in [false, true] {
            for payload in ["hello".to_string(), "x".repeat(300), "中".repeat(4000)] {
                let mut buf = Vec::new();
                write_ws_text(&mut buf, &payload, mask).expect("write");
                let mut cursor = io::Cursor::new(buf);
                let msg = read_ws_message(&mut cursor).expect("read");
                assert_eq!(msg, WsMessage::Text(payload));
            }
        }
    }
}
