# TrillEngine (`trill` v0.2.0)

Single-chip **Google Colab TPU `v6e-1` (Trillium)** unified **LLM Inference, Pre-Training, Fine-Tuning & Post-Training** engine synthesizing the strongest ideas from **Project Maya**, **Basalt**, and **vLLM-TPU** — pushing **30B Dense**, **56.8B Hybrid MoE + PLE**, and **95B-A7B Tiered MoE** models to the hardware roofline of a single `31.24 GiB` TPU chip.

> **Target Hardware:** Google Cloud TPU `v6e-1` (`TPU v6 lite` / Trillium) — **31.24 GiB HBM2e** (`1,638 GB/s`), **2× `256×256` MXUs** (`918 TFLOPS` BF16 / `1,836 TOPS` INT8 / **`3,680 TOPS` INT4**), `128 MiB` VMEM, `172 GiB` Host RAM, PCIe Gen5 x8 (`27.7 GB/s` pinned DMA).

---

## Live Verified TPU `v6e-1` Benchmark Scoreboard

*Every throughput result below was benchmarked live on a single Google Colab `tpu-v6e1` with 100% verified coherent outputs across Math, Code, JSON, and Explanation tasks — see [06-max-tps-optimization.md](docs/research/06-max-tps-optimization.md) for full methodology & sample outputs.*

| Model | HBM Footprint | Raw `B=1` | Peak Speculative `B=1` | Peak Multi-Stream Aggregate |
| :--- | :---: | :---: | :---: | :---: |
| **Muse Glimmer 1.5 (30B Dense)**<br>`Muse-Glimmer-1.5-30B-INT4` + `DFlash-2` | `~16.7 / 31.24 GiB`<br>*(100% All-in-HBM)* | **`64.7 tok/s`**<br>(`15.45 ms/tok`, `20.0×` vs naive) | **`521.7 tok/s`** Math *(Astra Tree `M=32`, `10.04 tok/step`)*<br>**`506.5 tok/s`** JSON *(DFlash-2 `M=16`, `8.88 tok/step`)* | **`8,579.4 AGG tok/s`** (`B=512` raw)<br>**`1,376.5 AGG tok/s`** (`B=8×16` DFlash-2) |
| **Qwen4-35B-A3B (56.8B MoE+PLE)**<br>`Qwen4-35B-A3B-FP8` → `INT4` + `DFlash-2` | `19.65 / 31.24 GiB`<br>+ `19.07 GiB` Host PLE | **`119.6 tok/s`**<br>(`8.36 ms/tok`, `3.77×` vs P1) | **`267.5 tok/s`** JSON *(`6.36/8.0`, DFlash-2 `23.7 ms/step`)*<br>**`200.9 tok/s`** Math *(DFlash-2)* · **`194.3 tok/s`** *(4-Stream MTP-5)* | **`2,329.3 AGG tok/s`** (`B=128`, `18.2 tok/s/user`)<br>**`1,702.1`** (`B=64`) · **`1,080.0`** (`B=32`) |
| **Mistral 5 Nano (95B-A7B MoE)**<br>`NemoChonk-Nano-95B-A7B-Preview` | `27.90 / 31.24 GiB`<br>*(224/512 hot HBM slots)* | **`11.5 tok/s`** Math<br>(`91.7%` HBM hit, zero drops) | **`13.9 tok/s`** Math *(Native `MTP-1`, `1.64 tok/step`, `93.0%` hit — **28× faster** than 16GB GPU offloading)* | **`260.8 AGG tok/s`** (`B=16` shared-prefix, `99.4%` hit) |

---

## Core TPU `v6e-1` Engineering Breakthroughs

1. **`M_pad >= 8` MXU Sublane Alignment:** Eliminates `16×` MXU stalls on small-batch integer `dot_general` (`3.24 → 64.7 tok/s` on Muse 30B).
2. **Bit-Exact `W4A8` MoE via `jax.lax.ragged_dot(i4, i4 -> i32)`:** Decomposes signed 8-bit activations `xi ∈ [-119, +119]` into two exact signed `jnp.int4` halves (`x_hi ∈ [-7, +7]`, `x_lo ∈ [-8, +7]` — avoiding the `+120 → int4(-8)` wraparound bug!) to unlock Trillium's `3,680 TOPS` INT4 MXU at `1,022–1,330 GB/s`.
3. **Walsh-Hadamard 1-Group INT4 Rotation (`H_2048` / `H_512`):** Spreads channel outliers so **2 `ragged_dot(i4, i4)` calls/layer** beat unrotated 4-group `g=512` cosine accuracy while cutting 40L MoE latency from `52.4 ms → 14.6–18.3 ms`.
4. **Standalone-3D Tuple Weight Layout + Zero-Copy `dynamic_slice`:** Eliminates both XLA's `20.6 ms` `lax.scan` `xs` copy and TPU's `2.8×` 5D-stack sub-byte re-layout copy inside `ragged_dot`.
5. **Fused BF16 Small Projections:** Hyper-connection mixers (`3.95 → 0.74 ms`, `5.3×`) and router+shared (`2.40 → 0.35 ms`, `6.8×`).
6. **Speculative Decoding Mastery:**
   - **Astra Provably Optimal Speculative Tree (`M=32`)** over DFlash-2's `CandidateSelector` bilinear lattice (`+36%` Math on Muse 30B → `521.7 tok/s`).
   - **Exact 4-Stream `per_stream_4x` Qwen4 MTP** (`25% → 91.7%–98.3%` acceptance).
   - **Zero-FLOP `RadixArk/Qwen4-35B-A3B-Dflash2` Tap:** Captures `next_attn_hc` entering layers `[20, 24, 28, 32, 36]` for free (`1.41 ms` parallel 7-token draft, up to `7.09 / 8.0` tok/step!).

---

## Desktop App

A native Windows console for the whole loop: hunt an accelerator, deploy, serve, chat, and watch the numbers. One 5.7 MB executable, no browser.

![Hunt: one cell per try, so progress and history are the same picture](docs/images/app-hunt.png)

| Screen | What it does |
| :--- | :--- |
| **Hunt** | Hunt one accelerator or race several. Every try lands on a ledger as refused, timed out or granted, each target with its own countdown. Past hunts show which hours Colab grants. Can deploy and serve by itself the moment a session locks. |
| **Serve** | Follow install, model load, tunnel and go-live step by step. Manage sessions, adopt ones started in a browser, and copy ready-made settings for OpenAI clients, Claude Code and OpenCode. |
| **Playground** | Streaming chat with the live engine: reasoning, Markdown, code blocks, time to first token and decode speed per reply. |
| **Telemetry** | Decode and prefill speed, HBM, draft acceptance and queue depth over the last hour, with CSV export. |
| **Activity** | Every line from the app and its processes, with search, filters and save to file. |

`Ctrl K` opens the command palette, `Ctrl 1` to `Ctrl 6` switch screens, `F5` refreshes the balance.

```bash
cd gui-rs
cargo build --release      # then double-click scripts/Launch-TrillGUI.bat
cargo test                 # never contacts Colab; needs Python on PATH
```

Settings, hunt history and saved logs live in `%LOCALAPPDATA%\TrillEngine`. Processes the app starts end with it, even after a crash; processes it did not start are never touched. The Colab session itself keeps running, and billing, until you stop it.

To review the interface with sample data: `cargo run --features devtools -- --demo hunting --view hunt`, adding `--shot out.png` to capture it.

---

## Architecture Synthesis (Project Maya + Basalt + vLLM-TPU)

| Pillar | Source | TrillEngine Implementation |
| :--- | :--- | :--- |
| **Tiered MoE & Host PLE** | **Project Maya** | O(1) exponentially decaying `HeatTable`, hysteresis swap gate, `lru_window_victim`, contiguous DMA coalescing, `STRP` v1 profiles, lock-free `os.pread` host-resident Qwen4 PLE (`<10 µs/tok`). |
| **Calibration, Spec Decode & Ops** | **Basalt** | Weighted-scale + damped Cholesky GPTQ, row-tagged continuous batching, DFlash-2 + Astra Tree + MTP + Suffix adaptive `DraftPolicy`, OpenAPI 3.1 + `/pause`+`/wake` + `x-session-conversations`. |
| **TPU/XLA & Pallas Mastery** | **vLLM-TPU** | Pallas RPA v3, Megablox GMM / Fused MoE, Bit-Exact W4A8 `ragged_dot(i4,i4)`, GDN v3 chunkwise WY + fused decode, APC v1 SHA-256 Merkle prefix cache, static shape bucketing + persistent XLA cache. |

---

## Quickstart (Google Colab TPU `v6e-1`)

```bash
# 1. Install locally or on Colab TPU v6e-1
pip install -e .

# 2. Get a TPU v6e-1 on Colab. They are rare: let this run for hours, with the job that shall start at once
#    (how it works and what to expect: docs/research/09-colab-hunting.md)
trill hunt --targets v6e1 --max-units 50 --on-lock-hook "cmd:python scripts/colab_deploy.py -s {session}" -- --max-cycles 0 --hook-timeout 0
#    (or offline simulation: trill hunt --simulate -- --sim-scenario measured)

# 3. Deploy & run preflight diagnostics + TPU v6e-1 HBM training/inference capacity plan
python scripts/colab_deploy.py -s tpu-v6e1
trill doctor --plan --params-b 7

# 4. Run live world-record benchmarks
python scripts/bench_qwen4_worldrecord.py
python scripts/bench_mistral5_live.py

# 5. Train / Fine-Tune / Post-Train (Pretrain, SFT, LoRA/rsLoRA/DoRA/QLoRA, DPO/SimPO/ORPO/GRPO/RLOO/Distill)
trill train estimate --params-b 7 --seq-len 2048
trill train lora --model <model_id> --config train.json --output-dir ./adapters/my-lora
trill train merge --base <base_path> --adapter ./adapters/my-lora --out ./merged

# 6. Serve OpenAI / Responses / Anthropic APIs + Adapters + Training Control Plane + zero-CDN dashboard
trill serve --turbo --model Qwen/Qwen4-35B-A3B-FP8 --drafter-dir RadixArk/Qwen4-35B-A3B-Dflash2 --port 8000

# 7. Measure what clients of that server get: first token, follow-up turns, tokens/s, parallel requests
python scripts/bench_serving_live.py --url http://127.0.0.1:8000
```

`trill serve` needs the `server` extra (`pip install -e .[server]`), and Mistral 5 also needs `mistral`.

---

## API Endpoints & Streaming Parsers

- **OpenAI:** `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `GET /v1/models`
- **Anthropic (Claude Code):** `POST /v1/messages`, `/v1/messages/count_tokens`
- **Runtime LoRA/DoRA Adapters:** `GET /v1/adapters`, `POST /v1/adapters/load`, `POST /v1/adapters/{name}/activate`, `DELETE /v1/adapters/{name}` *(without `--turbo`; running requests share the weights, so a request's `adapter` must be the active one)*
- **Training Control Plane:** `POST /v1/training/jobs`, `GET /v1/training/jobs`, `GET /v1/training/jobs/{id}`, `POST /v1/training/jobs/{id}/cancel`, `GET /v1/training/jobs/{id}/metrics`
- **Ops & UI:** `GET /health`, `GET /metrics` (JSON/Prometheus), `POST /pause`, `POST /wake`, `POST /v1/cache/clear`, `GET /dashboard`
- **Chat formats (`trill.server.chat_format`):** prompts are token-identical to each model's official encoder, tool loops work through all three APIs, and text from users or tools can never act as a control token.
- **Serving core (`--turbo`):** conversations resume where they left off, speculation is lossless at any temperature, up to 4 requests share the device. See [08-serving-core.md](docs/research/08-serving-core.md) for the design, the evidence and what is not measured yet.
- **Incremental Parsers (`trill.server.parsers`):** Qwen4 `<think>` + XML `<tool_call>`, Muse Glimmer `reasoning_effort` + ATEM XML, Mistral 5 `[THINK]` + `[TOOL_CALLS]` / `[ARGS]`.

---

## Local CPU Test Suite

```bash
pytest tests/ -q
```

---

## License

Copyright 2026 the TrillEngine authors. Licensed under the [Apache License 2.0](LICENSE).

`src/trill/server/templates/muse_glimmer.jinja` is Meta's chat template from Muse Glimmer 1.5, published under the same license. Model weights are not part of this repository and have licenses of their own.
