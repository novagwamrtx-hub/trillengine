"""Self-contained live HTML/CSS/JS telemetry dashboard for TrillEngine (zero CDN)."""
from __future__ import annotations

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>TrillEngine · TPU v6e-1 Live Dashboard</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #131823;
    --panel-2: #192030;
    --border: #263147;
    --text: #e6ecf5;
    --muted: #8a99b5;
    --accent: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
    font-size: 14px; line-height: 1.45;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 20px; border-bottom: 1px solid var(--border);
    background: var(--panel); position: sticky; top: 0; z-index: 10;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .logo {
    width: 28px; height: 28px; border-radius: 7px;
    background: linear-gradient(135deg, var(--accent), var(--purple));
    display: grid; place-items: center; font-weight: 800; color: #06101b; font-size: 14px;
  }
  .title { font-weight: 700; font-size: 16px; letter-spacing: 0.2px; }
  .subtitle { color: var(--muted); font-size: 12px; }
  .controls { display: flex; align-items: center; gap: 8px; }
  .badge {
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
    border: 1px solid var(--border); background: var(--panel-2);
  }
  .badge.ok { color: var(--green); border-color: rgba(52,211,153,0.4); }
  .badge.paused { color: var(--amber); border-color: rgba(251,191,36,0.4); }
  .badge.err { color: var(--red); border-color: rgba(248,113,113,0.4); }
  button {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 600;
    cursor: pointer; transition: border-color 0.15s, background 0.15s;
  }
  button:hover { border-color: var(--accent); background: #202a40; }
  button.primary { background: var(--accent); color: #051320; border-color: var(--accent); }
  button.primary:hover { background: #67cdfa; }
  main { padding: 18px 20px; max-width: 1400px; margin: 0 auto; display: grid; gap: 16px; }
  .grid {
    display: grid; gap: 14px;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px 16px;
  }
  .card-label {
    color: var(--muted); font-size: 11px; text-transform: uppercase;
    letter-spacing: 0.7px; margin-bottom: 6px;
  }
  .metric { font-size: 26px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .metric-sub { color: var(--muted); font-size: 12px; margin-top: 4px; font-variant-numeric: tabular-nums; }
  .bar-wrap {
    width: 100%; height: 10px; border-radius: 999px;
    background: #0a0f18; border: 1px solid var(--border); overflow: hidden; margin-top: 10px;
  }
  .bar {
    height: 100%; border-radius: 999px; width: 0%;
    background: linear-gradient(90deg, var(--accent), var(--green));
    transition: width 0.35s ease;
  }
  .bar.warn { background: linear-gradient(90deg, var(--amber), var(--red)); }
  .wide { grid-column: 1 / -1; }
  .two-col { display: grid; gap: 14px; grid-template-columns: 1.4fr 1fr; }
  @media (max-width: 900px) { .two-col { grid-template-columns: 1fr; } }
  .chat-log {
    height: 300px; overflow-y: auto; background: #0a0f18;
    border: 1px solid var(--border); border-radius: 10px; padding: 12px;
    display: flex; flex-direction: column; gap: 10px;
  }
  .msg { padding: 8px 11px; border-radius: 8px; max-width: 92%; white-space: pre-wrap; word-break: break-word; }
  .msg.user { align-self: flex-end; background: #1c2f4a; border: 1px solid #2b4a73; }
  .msg.assistant { align-self: flex-start; background: var(--panel-2); border: 1px solid var(--border); }
  .msg .think {
    font-size: 12px; color: var(--purple); border-left: 2px solid var(--purple);
    padding-left: 8px; margin-bottom: 6px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  }
  .msg .tool {
    font-size: 12px; color: var(--amber); border-left: 2px solid var(--amber);
    padding-left: 8px; margin-top: 6px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  }
  .chat-input { display: flex; gap: 8px; margin-top: 10px; }
  textarea {
    flex: 1; resize: vertical; min-height: 44px; max-height: 120px;
    background: #0a0f18; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 11px; font: inherit;
  }
  textarea:focus { outline: none; border-color: var(--accent); }
  .kv-table { width: 100%; border-collapse: collapse; font-size: 13px; }
  .kv-table td { padding: 6px 0; border-bottom: 1px solid rgba(38,49,71,0.55); }
  .kv-table td:last-child { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
  .progress-line { color: var(--accent); font-size: 12px; margin-top: 6px; min-height: 16px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo">T</div>
    <div>
      <div class="title">TrillEngine · TPU v6e-1</div>
      <div class="subtitle" id="model-subtitle">loading model...</div>
    </div>
  </div>
  <div class="controls">
    <span class="badge ok" id="status-badge">READY</span>
    <button id="btn-pause" onclick="togglePause()">Pause</button>
    <button onclick="clearCache()">Clear Cache</button>
  </div>
</header>

<main>
  <section class="grid">
    <div class="card">
      <div class="card-label">HBM Memory (TPU v6e-1)</div>
      <div class="metric" id="hbm-text">—</div>
      <div class="metric-sub" id="hbm-sub">of 31.25 GiB usable</div>
      <div class="bar-wrap"><div class="bar" id="hbm-bar"></div></div>
    </div>

    <div class="card">
      <div class="card-label">Decode / Prefill Throughput</div>
      <div class="metric" id="decode-tps">—</div>
      <div class="metric-sub" id="prefill-tps">prefill: — tok/s</div>
    </div>

    <div class="card">
      <div class="card-label">HBM MBU</div>
      <div class="metric" id="mbu-val">—</div>
      <div class="metric-sub">peak: 1,638 GB/s</div>
      <div class="bar-wrap"><div class="bar" id="mbu-bar"></div></div>
    </div>

    <div class="card">
      <div class="card-label">Speculative Decoding</div>
      <div class="metric" id="spec-accept">—</div>
      <div class="metric-sub" id="spec-depth">draft depth K: —</div>
    </div>

    <div class="card">
      <div class="card-label">Maya Expert Tier Cache</div>
      <div class="metric" id="expert-hit">—</div>
      <div class="metric-sub" id="expert-swaps">swaps: — · misses: —</div>
    </div>

    <div class="card">
      <div class="card-label">PLE Host RowCache</div>
      <div class="metric" id="ple-hit">—</div>
      <div class="metric-sub" id="prefix-hit">APC prefix hit: —</div>
    </div>

    <div class="card">
      <div class="card-label">LoRA Adapters</div>
      <div class="metric" id="adapter-count">0</div>
      <div class="metric-sub" id="adapter-active">active: base model</div>
    </div>

    <div class="card">
      <div class="card-label">Training Jobs</div>
      <div class="metric" id="train-running">0</div>
      <div class="metric-sub" id="train-summary">total: 0 · backend: checking</div>
    </div>
  </section>

  <section class="two-col">
    <div class="card">
      <div class="card-label">Interactive Test Chat (SSE Streaming)</div>
      <div class="chat-log" id="chat-log"></div>
      <div class="progress-line" id="progress-line"></div>
      <div class="chat-input">
        <textarea id="prompt-input" placeholder="Send a prompt to /v1/chat/completions (Ctrl+Enter to send)..."></textarea>
        <button class="primary" id="btn-send" onclick="sendChat()">Send</button>
      </div>
    </div>

    <div class="card">
      <div class="card-label">Scheduler &amp; Engine Telemetry</div>
      <table class="kv-table">
        <tr><td>Active requests</td><td id="t-active">0</td></tr>
        <tr><td>Queued requests</td><td id="t-queued">0</td></tr>
        <tr><td>Total requests served</td><td id="t-total-req">0</td></tr>
        <tr><td>Total tokens generated</td><td id="t-total-tok">0</td></tr>
        <tr><td>HBM usable limit</td><td id="t-hbm-limit">31.25 GiB</td></tr>
        <tr><td>Host PLE table</td><td id="t-ple-bytes">—</td></tr>
        <tr><td>Expert swaps</td><td id="t-exp-swaps">0</td></tr>
        <tr><td>Expert misses</td><td id="t-exp-misses">0</td></tr>
        <tr><td>Architecture</td><td id="t-arch">—</td></tr>
        <tr><td>Engine state</td><td id="t-state">ready</td></tr>
      </table>
    </div>
  </section>

  <section class="two-col">
    <div class="card">
      <div class="card-label">Training Control Plane (Live Jobs)</div>
      <table class="kv-table" id="training-jobs-table">
        <tr><td style="color:var(--muted)">No training jobs submitted yet.</td><td>—</td></tr>
      </table>
    </div>

    <div class="card">
      <div class="card-label">Registered LoRA / DoRA Adapters</div>
      <table class="kv-table" id="adapters-table">
        <tr><td style="color:var(--muted)">No adapters loaded (serving base model).</td><td>—</td></tr>
      </table>
    </div>
  </section>
</main>

<script>
const HBM_DEFAULT_GIB = 31.25;
let pausedState = false;
let chatHistory = [];
let currentModel = "default";

function fmtPct(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  const n = Number(v);
  return (n <= 1.0 && n >= 0 ? n * 100 : n).toFixed(1) + "%";
}
function fmtNum(v, d = 1) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(d);
}
function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

async function pollMetrics() {
  try {
    const r = await fetch("/metrics", { headers: { "Accept": "application/json" } });
    if (!r.ok) throw new Error("HTTP " + r.status);
    const m = await r.json();
    currentModel = m.model_id || currentModel;
    pausedState = Boolean(m.paused);

    document.getElementById("model-subtitle").textContent =
      (m.model_id || "trill-engine") + " · " + (m.model_arch || "auto");
    const badge = document.getElementById("status-badge");
    badge.className = "badge " + (pausedState ? "paused" : "ok");
    badge.textContent = pausedState ? "PAUSED" : "READY";
    document.getElementById("btn-pause").textContent = pausedState ? "Wake" : "Pause";

    const usedGib = (m.hbm_used_bytes || 0) / (1024 ** 3);
    const limitGib = (m.hbm_limit_bytes || HBM_DEFAULT_GIB * (1024 ** 3)) / (1024 ** 3);
    const hbmPct = limitGib > 0 ? Math.min(100, (usedGib / limitGib) * 100) : 0;
    document.getElementById("hbm-text").textContent = fmtNum(usedGib, 2) + " GiB";
    document.getElementById("hbm-sub").textContent =
      fmtNum(hbmPct, 1) + "% of " + fmtNum(limitGib, 2) + " GiB usable";
    const hbmBar = document.getElementById("hbm-bar");
    hbmBar.style.width = hbmPct + "%";
    hbmBar.className = "bar" + (hbmPct > 90 ? " warn" : "");

    document.getElementById("decode-tps").textContent = fmtNum(m.decode_tok_s || 0, 1) + " tok/s";
    document.getElementById("prefill-tps").textContent =
      "prefill: " + fmtNum(m.prefill_tok_s || 0, 1) + " tok/s";

    const mbu = Number(m.hbm_mbu_pct || 0);
    document.getElementById("mbu-val").textContent = fmtNum(mbu, 1) + "%";
    document.getElementById("mbu-bar").style.width = Math.min(100, Math.max(0, mbu)) + "%";

    document.getElementById("spec-accept").textContent = fmtPct(m.spec_accept_rate || 0);
    document.getElementById("spec-depth").textContent =
      "draft depth K: " + (m.spec_draft_depth ?? 0);

    document.getElementById("expert-hit").textContent = fmtPct(m.expert_hit_rate ?? 1);
    document.getElementById("expert-swaps").textContent =
      "swaps: " + (m.expert_swaps || 0) + " · misses: " + (m.expert_misses || 0);

    document.getElementById("ple-hit").textContent = fmtPct(m.ple_cache_hit_rate ?? 1);
    document.getElementById("prefix-hit").textContent =
      "APC prefix hit: " + fmtPct(m.prefix_cache_hit_rate ?? 0);

    document.getElementById("t-active").textContent = m.active_requests ?? 0;
    document.getElementById("t-queued").textContent = m.queued_requests ?? 0;
    document.getElementById("t-total-req").textContent = m.total_requests ?? 0;
    document.getElementById("t-total-tok").textContent = m.total_generated_tokens ?? 0;
    document.getElementById("t-hbm-limit").textContent = fmtNum(limitGib, 2) + " GiB";
    document.getElementById("t-ple-bytes").textContent =
      m.ple_host_bytes ? fmtNum(m.ple_host_bytes / (1024 ** 3), 2) + " GiB" : "0 GiB";
    document.getElementById("t-exp-swaps").textContent = m.expert_swaps ?? 0;
    document.getElementById("t-exp-misses").textContent = m.expert_misses ?? 0;
    document.getElementById("t-arch").textContent = m.model_arch || "auto";
    document.getElementById("t-state").textContent = pausedState ? "paused" : "running";
  } catch (err) {
    const badge = document.getElementById("status-badge");
    badge.className = "badge err";
    badge.textContent = "OFFLINE";
  }
}

async function togglePause() {
  const endpoint = pausedState ? "/wake" : "/pause";
  await fetch(endpoint, { method: "POST" });
  pollMetrics();
}

async function clearCache() {
  await fetch("/v1/cache/clear", { method: "POST" });
  pollMetrics();
}

function appendBubble(role) {
  const log = document.getElementById("chat-log");
  const el = document.createElement("div");
  el.className = "msg " + role;
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
  return el;
}

async function sendChat() {
  const input = document.getElementById("prompt-input");
  const prompt = input.value.trim();
  if (!prompt) return;
  input.value = "";
  const prog = document.getElementById("progress-line");
  prog.textContent = "";

  chatHistory.push({ role: "user", content: prompt });
  appendBubble("user").textContent = prompt;
  const bubble = appendBubble("assistant");
  let reasoning = "";
  let content = "";
  let toolCalls = [];

  const render = () => {
    let html = "";
    if (reasoning) html += '<div class="think">' + esc(reasoning) + '</div>';
    if (content) html += '<div>' + esc(content) + '</div>';
    for (const tc of toolCalls) {
      html += '<div class="tool">tool: ' + esc(tc.name) + '(' + esc(tc.args) + ')</div>';
    }
    bubble.innerHTML = html || "<span style='color:var(--muted)'>...</span>";
    const log = document.getElementById("chat-log");
    log.scrollTop = log.scrollHeight;
  };
  render();

  const btn = document.getElementById("btn-send");
  btn.disabled = true;
  try {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: currentModel,
        messages: chatHistory,
        stream: true,
        return_progress: true
      })
    });
    if (!resp.ok) {
      content = "HTTP " + resp.status + ": " + (await resp.text());
      render();
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() || "";
      for (const frame of parts) {
        for (const line of frame.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") continue;
          let obj;
          try { obj = JSON.parse(data); } catch { continue; }
          if (obj.progress) {
            prog.textContent = "Prefill: " + obj.progress.prompt_processed + "/" + obj.progress.prompt_total + " tokens";
          }
          const ch = (obj.choices || [])[0];
          const delta = ch && ch.delta;
          if (!delta) continue;
          if (delta.reasoning_content) reasoning += delta.reasoning_content;
          if (delta.content) content += delta.content;
          if (delta.tool_calls) {
            for (const tc of delta.tool_calls) {
              const fn = tc.function || {};
              toolCalls.push({ name: fn.name || "", args: fn.arguments || "{}" });
            }
          }
          render();
        }
      }
    }
    chatHistory.push({ role: "assistant", content: content });
  } catch (e) {
    content = "Error: " + e.message;
    render();
  } finally {
    btn.disabled = false;
    pollMetrics();
  }
}

document.getElementById("prompt-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    sendChat();
  }
});

pollMetrics();
setInterval(pollMetrics, 1500);

async function pollControlPlane() {
  try {
    const [jr, ar] = await Promise.all([
      fetch("/v1/training/jobs"),
      fetch("/v1/adapters")
    ]);
    if (jr.ok) {
      const jd = await jr.json();
      const s = jd.summary || {};
      document.getElementById("train-running").textContent = String(s.running || 0);
      document.getElementById("train-summary").textContent =
        "total: " + (s.total_jobs || 0) + " · done: " + (s.completed || 0) +
        " · backend: " + (s.training_backend_available ? "ready" : "idle");
      const tbl = document.getElementById("training-jobs-table");
      const jobs = jd.data || [];
      if (!jobs.length) {
        tbl.innerHTML = '<tr><td style="color:var(--muted)">No training jobs submitted yet.</td><td>—</td></tr>';
      } else {
        tbl.innerHTML = jobs.slice(0, 6).map(j => {
          const lossStr = (j.latest_loss !== null && j.latest_loss !== undefined)
            ? Number(j.latest_loss).toFixed(4) : "—";
          return '<tr><td>' + esc(j.task) + ' · ' + esc(j.job_id) + ' (' + esc(j.status) + ')</td>' +
                 '<td>step ' + esc(j.current_step) + ' · loss ' + esc(lossStr) + '</td></tr>';
        }).join("");
      }
    }
    if (ar.ok) {
      const ad = await ar.json();
      const list = ad.data || [];
      document.getElementById("adapter-count").textContent = String(list.length);
      document.getElementById("adapter-active").textContent =
        "active: " + (ad.active_adapter || "base model");
      const tbl = document.getElementById("adapters-table");
      if (!list.length) {
        tbl.innerHTML = '<tr><td style="color:var(--muted)">No adapters loaded (serving base model).</td><td>—</td></tr>';
      } else {
        tbl.innerHTML = list.slice(0, 6).map(a =>
          '<tr><td>' + esc(a.name) + ' (r=' + esc(a.rank) + (a.merged ? ', merged' : '') + ')</td>' +
          '<td>' + esc(a.num_modules) + ' mods</td></tr>'
        ).join("");
      }
    }
  } catch (err) {
    // Non-fatal; main metrics poll drives connection badge.
  }
}
pollControlPlane();
setInterval(pollControlPlane, 2500);
</script>
</body>
</html>
"""


def get_dashboard_html() -> str:
    """Return the embedded single-file HTML telemetry dashboard."""
    return DASHBOARD_HTML
