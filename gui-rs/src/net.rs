//! Small loopback-only HTTP/1.1 client: JSON calls plus server-sent event streaming.

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};

const MAX_BODY: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NetError {
    /// Nothing is listening on the port.
    Offline,
    Cancelled,
    Io(String),
}

impl std::fmt::Display for NetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NetError::Offline => write!(f, "nothing is listening on this port"),
            NetError::Cancelled => write!(f, "cancelled"),
            NetError::Io(e) => write!(f, "{e}"),
        }
    }
}

#[derive(Debug)]
pub struct Reply {
    pub status: u16,
    pub body: String,
}

impl Reply {
    pub fn ok(&self) -> bool {
        (200..300).contains(&self.status)
    }

    /// The server's own explanation (`detail`, or OpenAI-style `error.message`).
    pub fn error_text(&self) -> String {
        let v: serde_json::Value = serde_json::from_str(&self.body).unwrap_or_default();
        let msg = v
            .get("detail")
            .or_else(|| v.pointer("/error/message"))
            .map(|d| d.as_str().map(str::to_string).unwrap_or_else(|| d.to_string()));
        match msg {
            Some(m) => format!("HTTP {}: {m}", self.status),
            None => format!("HTTP {}", self.status),
        }
    }
}

/// Incremental `Transfer-Encoding: chunked` decoder that tolerates any split point.
#[derive(Debug, Default)]
pub struct ChunkedDecoder {
    line: Vec<u8>,
    remaining: usize,
    /// Bytes of the CRLF that follows chunk data still to skip.
    skip: usize,
    pub done: bool,
}

impl ChunkedDecoder {
    pub fn feed(&mut self, mut input: &[u8], out: &mut Vec<u8>) -> Result<(), NetError> {
        while !input.is_empty() && !self.done {
            if self.remaining > 0 {
                let n = self.remaining.min(input.len());
                out.extend_from_slice(&input[..n]);
                self.remaining -= n;
                input = &input[n..];
                if self.remaining == 0 {
                    self.skip = 2;
                }
            } else if self.skip > 0 {
                let n = self.skip.min(input.len());
                self.skip -= n;
                input = &input[n..];
            } else {
                let b = input[0];
                input = &input[1..];
                if b != b'\n' {
                    if self.line.len() > 1024 {
                        return Err(NetError::Io("malformed chunk header".into()));
                    }
                    self.line.push(b);
                    continue;
                }
                let head = String::from_utf8_lossy(&self.line).into_owned();
                self.line.clear();
                let hex = head.split(';').next().unwrap_or("").trim();
                self.remaining = usize::from_str_radix(hex, 16)
                    .map_err(|_| NetError::Io("malformed chunk size".into()))?;
                self.done = self.remaining == 0;
            }
        }
        Ok(())
    }
}

/// Incremental SSE parser yielding each event's joined `data:` payload.
/// Works on bytes, so multi-byte characters may straddle reads.
#[derive(Debug, Default)]
pub struct SseParser {
    line: Vec<u8>,
    data: Vec<String>,
}

impl SseParser {
    pub fn feed(&mut self, input: &[u8]) -> Vec<String> {
        let mut events = Vec::new();
        for &b in input {
            if b != b'\n' {
                self.line.push(b);
                continue;
            }
            let raw = std::mem::take(&mut self.line);
            let line = String::from_utf8_lossy(&raw);
            let line = line.trim_end_matches('\r');
            if line.is_empty() {
                if !self.data.is_empty() {
                    events.push(self.data.join("\n"));
                    self.data.clear();
                }
            } else if let Some(d) = line.strip_prefix("data:") {
                self.data.push(d.strip_prefix(' ').unwrap_or(d).to_string());
            }
        }
        events
    }
}

struct Head {
    status: u16,
    chunked: bool,
    length: Option<usize>,
}

fn parse_head(raw: &[u8]) -> Option<Head> {
    let text = String::from_utf8_lossy(raw);
    let mut lines = text.lines();
    let status = lines.next()?.split_whitespace().nth(1)?.parse().ok()?;
    let mut head = Head {
        status,
        chunked: false,
        length: None,
    };
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            let v = v.trim();
            if k.eq_ignore_ascii_case("transfer-encoding") {
                head.chunked = v.to_ascii_lowercase().contains("chunked");
            } else if k.eq_ignore_ascii_case("content-length") {
                head.length = v.parse().ok();
            }
        }
    }
    Some(head)
}

/// Run one request. `on_body` receives decoded bytes as they arrive and returns `false` to
/// stop early. `cancelled` is polled at least every 200 ms. `idle` bounds silence, not total time.
fn exchange(
    method: &str,
    path: &str,
    port: u16,
    body: Option<&str>,
    idle: Duration,
    cancelled: &dyn Fn() -> bool,
    on_body: &mut dyn FnMut(u16, &[u8]) -> bool,
) -> Result<u16, NetError> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, idle.min(Duration::from_millis(900)))
        .map_err(|_| NetError::Offline)?;
    let io = |e: std::io::Error| NetError::Io(e.to_string());
    stream
        .set_read_timeout(Some(Duration::from_millis(200).min(idle)))
        .map_err(io)?;
    stream.set_write_timeout(Some(idle)).map_err(io)?;
    let _ = stream.set_nodelay(true);

    let payload = body.unwrap_or("");
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAccept: application/json, text/event-stream\r\nConnection: close\r\n"
    );
    if body.is_some() {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ));
    }
    req.push_str("\r\n");
    req.push_str(payload);
    stream.write_all(req.as_bytes()).map_err(io)?;

    let mut head: Option<Head> = None;
    let mut pending: Vec<u8> = Vec::new();
    let mut chunks = ChunkedDecoder::default();
    let mut received = 0usize;
    let mut last_data = Instant::now();
    let mut buf = [0u8; 8192];
    loop {
        if cancelled() {
            return Err(NetError::Cancelled);
        }
        let n = match stream.read(&mut buf) {
            Ok(n) => n,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                if last_data.elapsed() >= idle {
                    return Err(NetError::Io("timed out waiting for the engine".into()));
                }
                continue;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(io(e)),
        };
        if n == 0 {
            return match head {
                Some(h) if h.chunked && !chunks.done => {
                    Err(NetError::Io("connection closed mid-reply".into()))
                }
                Some(h) if h.length.is_some_and(|l| received < l) => {
                    Err(NetError::Io("connection closed mid-reply".into()))
                }
                Some(h) => Ok(h.status),
                None => Err(NetError::Io("connection closed before a reply".into())),
            };
        }
        last_data = Instant::now();

        let mut fresh = Vec::new();
        if head.is_none() {
            pending.extend_from_slice(&buf[..n]);
            let Some(end) = pending.windows(4).position(|w| w == b"\r\n\r\n") else {
                if pending.len() > 64 * 1024 {
                    return Err(NetError::Io("reply headers too large".into()));
                }
                continue;
            };
            head = Some(
                parse_head(&pending[..end])
                    .ok_or_else(|| NetError::Io("not an HTTP reply".into()))?,
            );
            fresh.extend_from_slice(&pending[end + 4..]);
        } else {
            fresh.extend_from_slice(&buf[..n]);
        }
        let h = head.as_ref().expect("head parsed above");
        let decoded = if h.chunked {
            let mut out = Vec::new();
            chunks.feed(&fresh, &mut out)?;
            out
        } else {
            fresh
        };
        received += decoded.len();
        if !decoded.is_empty() && !on_body(h.status, &decoded) {
            return Ok(h.status);
        }
        if chunks.done || h.length.is_some_and(|l| received >= l) {
            return Ok(h.status);
        }
    }
}

pub fn request(
    method: &str,
    path: &str,
    port: u16,
    body: Option<&str>,
    timeout: Duration,
) -> Result<Reply, NetError> {
    let started = Instant::now();
    let mut bytes = Vec::new();
    let status = exchange(
        method,
        path,
        port,
        body,
        timeout,
        &|| started.elapsed() > timeout * 2,
        &mut |_, chunk| {
            bytes.extend_from_slice(chunk);
            bytes.len() < MAX_BODY
        },
    )?;
    Ok(Reply {
        status,
        body: String::from_utf8_lossy(&bytes).into_owned(),
    })
}

/// POST and hand each SSE payload to `on_event` until it returns `false` or the stream ends.
/// A non-2xx reply is returned whole so its error text can be shown.
pub fn stream_sse(
    path: &str,
    port: u16,
    body: &str,
    idle: Duration,
    cancelled: &dyn Fn() -> bool,
    on_event: &mut dyn FnMut(&str) -> bool,
) -> Result<Reply, NetError> {
    let mut sse = SseParser::default();
    let mut error_body = Vec::new();
    let status = exchange(
        "POST",
        path,
        port,
        Some(body),
        idle,
        cancelled,
        &mut |status, chunk| {
            if !(200..300).contains(&status) {
                error_body.extend_from_slice(chunk);
                return error_body.len() < MAX_BODY;
            }
            sse.feed(chunk).iter().all(|ev| on_event(ev))
        },
    )?;
    Ok(Reply {
        status,
        body: String::from_utf8_lossy(&error_body).into_owned(),
    })
}

/// True when another program already owns the local port, which would break the tunnel.
pub fn port_in_use(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_err()
}
