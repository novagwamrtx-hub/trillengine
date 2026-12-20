# Deep Technical Research: Project Maya, Basalt, and vLLM-TPU — Blueprint Synthesis for TPU v6e-1

> **Target Platform:** Google Colab **TPU v6e-1 (Trillium)** — 32 GB physical / **31.25 GiB usable HBM**, **1,638 GB/s HBM BW**, **1 TensorCore (2 × 256×256 MXUs)**, **918 TFLOPs BF16 / 1,836 TOPs INT8 / up to 4× INT4** (*no* native 2× FP8 MXU), **128 MiB VMEM**, **3rd-gen SparseCore (256 KiB scratchpad)**, **PCIe Gen5 x8 (~32 GB/s unidirectional)** host link, and large Colab host DRAM.
>
> **Scope:** Source-verified, code-level analysis of **Project Maya** (`mw00/project-maya`), **Basalt** (`jesdga95/basalt`), and **vLLM / vLLM-TPU** (`vllm-project/tpu-inference`, transitioning to `vllm-project/vllm-jax` and `vllm-project/vllm-torchtpu`), culminating in a concrete transfer & redesign matrix for our TPU v6e-1 inference engine.
>
> *All findings verified directly against upstream GitHub repositories, source files, and official Google Cloud / JAX documentation as of December 19, 2026.*

---

## Executive Summary

Each of the three engines dominates a different axis of modern LLM inference:

1. **Project Maya (`mw00/project-maya`)** solves **memory scarcity via intelligent tiered placement**: 3-tier HBM → Pinned RAM → NVMe offloading, O(1) exponentially decaying heat tables with hysteresis margins and LRU-window hybrid eviction, contiguous DMA upload coalescing, persistent `STRP` expert profiles, host-only n-gram/PLE tables, `FITQ-4.0bpw` integer-native quantization, and zero-friction multi-API ergonomics (OpenAI `/v1`, Responses `/v1/responses`, Anthropic `/v1/messages`, Ollama `/api/*`, Preact dashboard).
2. **Basalt (`jesdga95/basalt`)** solves **single-node hardware saturation**: Blackwell-locked custom kernels, calibrated 4-bit quantization (weighted scales + damped Cholesky GPTQ error feedback), per-layer non-blocking `spare_` expert prefetch slots, an 8-way set-associative LRU row cache for host PLE tables, **row-tagged window continuous batching** (unifying speculative verify and multi-request batching into one abstraction), bit-identical speculative verification, **DFlash 2 + MTP** with an adaptive cost-modeling `DraftPolicy`, and polished API/ops ergonomics (OpenAPI 3.1, `/pause`+`/wake`, `x-session-conversations`).
3. **vLLM-TPU (`vllm-project/tpu-inference`)** solves **TPU/XLA physics**: static shape bucketing + parallel precompilation + persistent XLA cache, **Pallas Ragged Paged Attention (RPA v2/v3)** with 32-bit sublane-packed KV layouts and fused KV updates, **Megablox GMM / Fused MoE**, **GDN v3** fused recurrence kernels, **StreamIndex Top-K** sparse indexers, **SparseCore `ragged_gather_v2`**, `continue_decode` on-device fused multi-step decode loops with async host scheduling, **MTP centroid logit masking** (`Gemma4MTPMaskedEmbedder`) + `index_share_for_mtp_iteration`, and unified hybrid attention+Mamba/GDN paging.

**The #1 Hardware Correction for TPU v6e-1:** Unlike TPU v7x (Ironwood) or NVIDIA Blackwell, **TPU v6e does NOT have a native 2× FP8 MXU** (verified via `cloud.google.com/tpu/docs/v6e`, `jax-ml.github.io/scaling-book/tpus/`, and `tpu_inference/docs/includes/quantization.md`). On v6e:
- **BF16:** 918 TFLOPs (`560 FLOP/B` roofline ridge point)
- **INT8:** **1,836 TOPs (2× BF16)** (`1,121 OP/B` ridge point)
- **INT4:** **up to 4× BF16** (MXU native INT4/INT8 paths; W4A16/W4A8 save 2–4× HBM bandwidth!)
- **FP8:** No native 2× hardware MXU — FP8 checkpoints run via dequant/cast in VMEM or BF16 fallback on v6e.

Therefore, **our TPU v6e engine should standardize on INT8/INT4 quantized execution (inspired by Maya's `FITQ-4.0bpw` and Basalt's GPTQ-calibrated packing), NOT native FP8 compute**, while keeping **BF16** for sensitive norms/routers/output heads and **INT8 (or BF16)** for KV cache.

**The #2 Architectural Reality — The 51:1 Bandwidth Cliff:**
- HBM bandwidth: **1,638 GB/s**
- Host ↔ Device PCIe Gen5 x8: **~32 GB/s unidirectional** (`3.2e10 B/s` per JAX Scaling Book)
- Ratio: **51:1**. Fetching a single cold 4-bit expert (~12–25 MB) over PCIe takes ~0.4–0.8 ms — equivalent to reading **0.65–1.3 GB** from HBM!
- **Implication:**
  - **Tiny random lookups** (like Qwen4-35B-A3B's 10.6 GB 4-bit **PLE / n-gram table**, fetching only a few rows per token) are **cheap** over PCIe (~kilobytes per step) → **ALWAYS keep PLE in Host RAM** (or hot cache in HBM/SparseCore).
  - **Per-token cold MoE expert streaming** over PCIe is **catastrophic** unless (a) hot working set stays in HBM (hit rate >90–95%), (b) promotions are async/coalesced behind compute with hysteresis, (c) speculative verification/batching amortizes each PCIe fetch over `K` tokens, and/or (d) low-weight misses are dropped (Maya's `MAYA_GLM_MISS_SKIP_W`) or computed on host CPU threads when faster than DMA.

---

## Verified TPU v6e-1 Hardware Envelope

| Metric | Value | Source | Engine Design Implication |
|---|---|---|---|
| Physical / Usable HBM | 32 GB / **31.25 GiB** | `cloud.google.com/tpu/docs/v6e` | Hard ceiling ~31.25 GiB including runtime buffers, XLA temp allocs, KV pool, and weights. |
| HBM Bandwidth | **1,638 GB/s** | `cloud.google.com/tpu/docs/v6e` | B=1 decode is strictly HBM-BW bound; target 70–85% MBU (~1.15–1.4 TB/s). |
| TensorCores / MXUs | 1 TensorCore, **2 × 256×256 MXUs** | `cloud.google.com/tpu/docs/v6e` | Tile M/N/K to multiples of **256** (≥512 total to saturate both MXUs). |
| MXU Native Instruction | `bf16[8,256] @ bf16[256,256] -> f32[8,256]` | JAX Scaling Book | Feeds 8 rows every 4 cycles. Small batch B=1 pads to 8–256 unless fused/speculative. |
| Peak Compute (BF16) | **918 TFLOPs** | `cloud.google.com/tpu/docs/v6e` | Ridge point = 560 FLOP/B. |
| Peak Compute (INT8) | **1,836 TOPs (2× BF16)** | `cloud.google.com/tpu/docs/v6e` | **Primary compute dtype target** for W8A8 & W4A8 (`acc_dtype=int32`). |
| Peak Compute (INT4) | **up to 4× BF16** | JAX Scaling Book | Highest upside if exposed via XLA/Pallas; at minimum W4A8/W4A16 cuts HBM BW by 2–4×. |
| Peak Compute (FP8) | **No native 2× MXU** (v7x only) | `v6e` docs + `tpu-inference` | Dequantize FP8 checkpoints offline to INT4/INT8, or in-VMEM to BF16/INT8. |
| VPU | 128 lanes × 8 sublanes; **packed BF16 VREG ops** | `v6e` docs + JAX Scaling Book | New in v6e: elementwise ops run directly on packed BF16 (2× lane throughput vs FP32-only v5e). |
| On-chip VMEM | **128 MiB** (~100 MiB safe kernel limit) | JAX Scaling Book + `tpu-inference` | Explicitly double-buffer DMA vs MXU in Pallas; keep `scratch_shapes` ≤100 MiB. |
| SparseCore | **Yes** (v6 scratchpad target: **256 KiB**) | `v6e` docs + `ragged_gather_v2.py` | Offload ragged embedding/PLE cache gathers & sparse scatter/reduce off TensorCore! |
| Host ↔ Device Link | **PCIe Gen5 x8 (~32 GB/s unidirectional)** | `v6e` docs + JAX Scaling Book | 51:1 slower than HBM. Never stream whole layers per token; only small rows or amortized hot-slot promotions. |
| Inter-Chip Interconnect | 800 GB/s bidi (4 ports, unused on v6e-1) | `cloud.google.com/tpu/docs/v6e` | Single-chip Colab instance: zero TP/EP all-reduce overhead! |

---

## 1. Project Maya (`mw00/project-maya`)

**Repository:** `mw00/project-maya` (~4,246 stars, MIT core license, actively pushed Dec 2026). Custom C++/CUDA/HIP/SYCL/Metal engines supporting GLM-5.3 (744B), DeepSeek-V4.1-Flash (748B), MiniMax-M3.1-Flash (428B), **Mistral 5 Nano (95B)**, **Qwen4-35B-A3B (35B)**, and more — down to 8 GB VRAM.

### 1.1 Three-Tier Memory Architecture (VRAM → Pinned System RAM → NVMe SSD)

Maya treats **VRAM + pinned RAM** as a single unified memory pool backed by NVMe SSD overflow (`docs/MEMORY.md`). Every tensor is classified into:
- **Fixed / Always-Resident Trunk:** Attention (QSA/MLA/DeltaNet), shared experts, routers, hyper-connections (`hc_*`), norms, indexer, and optionally MTP (`wo.pin_mtp_vram` in `src/qwen4moe/q4_dev_tiers.cpp`). For Qwen4-35B-A3B FITQ-4.0bpw, the non-routed trunk is only **2.6 GB** (`docs/qwen4moe/FITQ.md`).
- **Routed Experts (Tiered):** Per-expert granularity `(layer, expert_id)`. Experts are sorted by hotness profile and packed greedily into VRAM → Pinned RAM → NVMe SSD (`--ssd-policy lru|lfu` / `DS4_STORE_POLICY`).
- **Host-Only Large Tables (Never Copied to GPU):** Token embeddings and Qwen4's **10.6 GB 4-bit packed PLE (n-gram) table** (`per_layer_token_embd.weight`) are read directly in place on the host via `q4_dev_ple.cpp`.

#### Heat-Decay Eviction, Hysteresis & Victim Selection (`src/core/glm_heat_evict.cpp`)
Instead of naive LRU or raw LFU (which gets poisoned by old topics), Maya implements an **O(1) exponentially decaying heat table + LRU-window victim selector + hysteresis gate**:
- **O(1) Global Scale Decay:** `HeatTable::tick()` divides a global `scale_` scalar by `kDecay` (renormalizing the vector only when `scale_ > 1e30`). Every expert's heat is simply `h_[key] / scale_`, quantized to `uint32_t` via `heat(key) * 16.0`.
- **Hysteresis & Per-Layer Swap Cap:** `HeatTable::swap_ok(hot, cold, il, margin)` prevents cache thrashing with two guards:
  1. Hot challenger must beat cold victim by an explicit hysteresis margin: `hot >= cold + 16.0 * margin` (`MAYA_GLM_HEAT_MARGIN`).
  2. Per-layer cap: `swaps_[il] < kInsertCap` bounds DMA churn per boundary/step.
- **LRU-Window Hybrid Victim (`lru_window_victim`):** Instead of scanning the entire layer or evicting purely by recency, it runs `std::partial_sort` to select the **`window` oldest-tick resident slots** in a layer, then picks the slot with the **lowest heat** inside that window (ties break toward the older tick). This captures *both* recency and frequency in one cheap pass.
- **Upload Coalescing (`coalesce`):** Deferred H2D promotion copies (`Up{il, dst, src, bytes, ev}`) are sorted by `(layer, dst)` and adjacent contiguous `(dst, src)` spans are merged into a single larger `Run`, eliminating small-PCIe-transfer launch overhead.

#### Expert Profiles & Persistence (`src/core/expert_cache.cpp`, `docs/QWEN4.md`)
- Uses a compact binary format **`STRP` v1** (`magic="STRP"`, `version`, `n_layers`, `n_expert`, `slots`, `n_ranked`, followed by `uint16_t (layer, expert)` pairs).
- **Doubling-Interval Persistence:** Profile counts are saved after the initial warmup stretch, then **each time total counted steps double**, and on clean shutdown (`docs/QWEN4.md`). Old usage fades so profiles drift smoothly to the user's current domain without thrashing disk I/O.
- Pre-shipped baseline profiles live in `data/expert-profile-*.bin` (including `expert-profile-qwen.bin`!).

#### Pinned RAM Engineering & Linux Memory Hygiene (`src/core/glm_tier_plan.hpp`, `src/qwen4moe/q4_dev_tiers.cpp`)
- **Segmented Pinning (`kSegCapDefault = 16 GiB`):** Monolithic `cudaHostRegister` calls on 120+ GB stalled for minutes. Maya splits the RAM tier into ≤16 GiB segments pinned in parallel per NUMA node (`seg_plan`, `seg_pin`). If pinning fails, it releases tail segments and shrinks *only the last segment* using the backoff schedule `n*31/32` (×4), then `n*7/8`.
- **Preventing Double-Buffering OOM (`drop_src_cache`):** Immediately after copying mmap'd experts into pinned RAM, Maya calls `madvise(MADV_DONTNEED | MADV_PAGEOUT)` on the clean file-backed mmap pages so the Linux page cache doesn't hold a duplicate 10+ GiB copy alongside pinned RAM.
- **VRAM Lending (`MAYA_Q4_GPU_EXPERT_LEND`):** Unused KV cache pages and idle prefill scratch buffers are dynamically lent to hold extra hot routed experts (`q4_dev_tiers.cpp`, `docs/QWEN4.md`).
- **Async Table-Input Ring (`src/ds4/ds4_cache_swap.hpp`):** `take_table_input` cycles through a ring of host-mapped table-input slots, each guarded by its own completion event (`done(k)` / `wait(k)`), eliminating full-stream host stalls between decode windows.
- **NUMA Split & `DirectFile` (`src/nemochonk/gpu/nc_tiers.h`):** Supports Linux `O_DIRECT` + `statx(STATX_DIOALIGN)` auto-alignment probing (falls back gracefully when `stx_dio_mem_align == 0`).

#### Router Lookahead, Prefetch & Miss-Skipping (`docs/SETTINGS.md`, `src/qwen4moe/q4_dev_ple.cpp`)
- **Lookahead Prefetch (`MAYA_GLM_AHEAD`):** Anticipates next-layer / next-step routed experts and prefetches asynchronously; also leverages MTP draft tokens to prefetch guessed experts early.
- **PLE Row Prefetch:** `q4_dev_ple.cpp` issues `posix_madvise(..., POSIX_MADV_WILLNEED)` hints for predicted n-gram rows before decoding.
- **Weight-Threshold Miss Skipping (`MAYA_GLM_MISS_SKIP_W`, `MAYA_GLM_MISS_SKIP_FROM`):** *Lossy opt-in speed lever:* on RAM-bound decodes (from layer `_FROM` onward, avoiding early sensitive layers), any routed expert **not in VRAM** whose routing weight is below threshold `W` is **skipped entirely** (no PCIe fetch, no CPU lane work). `MAYA_GLM_AHEAD` then only prefetches ranks that a route will actually wait for.

### 1.2 Custom Quantization Profiles (`docs/qwen4moe/FITQ.md`, `QUANTS.md`, `docs/MEMORY.md`)

| Format | Details | Example Footprint (Qwen4-35B-A3B / GLM-5.3-Flash) |
|---|---|---|
| **`FITQ-4.0bpw`** | Maya's custom **integer-native** format (`peasantsmith/Qwen4-35B-A3B-FITQ`). Packed 3–6 bit codes (avg **3.89 bpw** for routed experts incl. scales/signs) that **decode to INT8 with a few integer ops and NO lookup table**. Activations rotated & rounded to INT8 once per projection; matmul runs purely in **INT8 integer arithmetic** across CPU/CUDA/HIP/SYCL. Sensitive/small matrices stay INT8 rows or BF16. PLE table is 4-bit packed. | **30.2 GB** disk; **19.2 GB** weights (18.7 GB GPU, **2.6 GB** trunk w/o experts); **10.6 GB** PLE table on host. |
| **`Maya-XS / S24 / S / M / L`** | Importance-calibrated mixed-precision GGUF profiles tailored per GPU VRAM class (e.g., `S24` specifically carved for 24 GB cards). Attention, routers, shared experts, and sensitive layers kept at higher precision; cold/deep routed experts aggressively compressed to 2–3 bpw IQ/K-quants. | GLM-5.3-Flash (321B): XS **73 GB**, S24 **95 GB**, S **97 GB**, M **116 GB**, L **156 GB**. |
| **`EXL3` (2.25–4.05 bpw)** | Trellis/codebook quantization run directly in place (`data/exl3-exllamav3/exl3_k2_*_cb*.bin`) with HIP/CUDA scalar-row & mmap expert support. | DeepSeek-V4.1-Flash: 2.25 / 2.9 / 3.5 bpw; GLM-5.3-Flash: 3.05 / 4.05 bpw. |

*Note on FITQ for TPU v6e:* **FITQ's core design — rotate activations → INT8, decode weights to INT8 without LUTs, execute pure INT8 matmul — maps *directly* to TPU v6e's 1,836 TOPs INT8 MXU!**

### 1.3 Multi-Model / API / Dashboard Ergonomics & Benchmarks
- **APIs:** OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`), **OpenAI Responses API** (`/v1/responses` with text/image, streaming, function calls, schema validation, background tasks, optional `store:true` / `previous_response_id`), **Anthropic Messages API** (`/v1/messages`, drop-in for Claude Code via `ANTHROPIC_BASE_URL`), and **Ollama-compatible model management** (`/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/pull`, `/api/delete`).
- **UX touches:** Streamed tool calls, `"return_progress": true` for long prompt prefill progress, explicit CORS allowlisting (`cors_origins`), bundled lightweight **Preact + htm** live web dashboard (hardware gauges, tier hit rates, token throughput), automated `--setup` hardware probing + `--bench` + `--report` standardized sharing.
- **Cited Real-World Benchmarks (`README.md`):** GLM-5.3-Flash (321B) reaches **148.6 tok/s** decode / **2,605 tok/s** prefill (2×5090+4090, DFlash2), **122.4 tok/s** (2×H100), **81.0 tok/s** (1×RTX PRO 6000 96 GB), **61.4 tok/s** (1×H100 80 GB, 1M ctx).

---

## 2. Basalt (`jesdga95/basalt`)

**Repository:** `jesdga95/basalt` (~8,439 stars, actively pushed Dec 19, 2026). C++20/CUDA 13 local inference engine with a thin Python API shell, laser-focused on **NVIDIA Blackwell (`sm_120` discrete RTX 50-series / `sm_121` DGX & RTX Spark)**.

### 2.1 Hardware-Locked Execution Philosophy
Rather than supporting 5 vendors via abstraction layers, Basalt commits 100% to Blackwell's native primitives:
- **Single-file `.basalt` container format:** Pre-packed, aligned, mixed-precision weights + vision tower + **embedded MTP & DFlash 2 drafters** + draft vocab shortlist + n-gram PLE table. Zero conversion/repacking jitter at startup.
- **CUDA 13 + Programmatic Dependent Launch (PDL)** + dynamic cuBLAS loading + custom fused `window_gemm_nvfp4.cu`, `nvfp4_grouped_mma.cuh`, `moe_fp4_tma.cuh`, and `sampler_*.cuh` kernels.
- **Decode vs Prefill Kernel Split:** On Qwen4-35B-A3B (`docs/models/qwen4-35b-a3b.md`), decode windows run experts with **16-bit activations on Tensor Core tiles** (CPU-spilled experts use 8-bit `q8_1`, 1 scale/32 elems), whereas **prefills ≥1,024 tokens switch to native FP4×FP4 Tensor Core GEMMs**.
- **Bit-Identical Verification Invariant:** Kernels accumulate each row's sums in a **fixed order independent of neighboring rows** (`docs/precision/mistral5.md`). Consequently, greedy output is **bitwise identical** whether drafting is on or off and at any window width (when experts stay resident).

### 2.2 Calibrated NVFP4 & Mixed-Precision Packing (`docs/precision/calibrated-nvfp4.md`, `qwen4-35b-a3b.md`)
- **Weighted Scales + GPTQ Error Feedback:**
  - Each group of **16 values** selects the **UE4M3 scale** in `[0.5, 4.0] × amax / 6` minimizing squared error **weighted by column input mean-square** (`x2` for gate/up, `h2` for down, smoothed with 16 tokens of layer mean so rare experts don't overfit).
  - **Damped Inverse Cholesky Error Feedback (GPTQ):** Columns are rounded sequentially in **blocks of 128**, propagating rounding error into unrounded columns via $H^{-1/2}$ damped by `0.01 × mean(diag(H))`. Gate/Up use layer correlation scaled by expert mean-squares; Down uses each expert's own $\sum h h^T$.
  - **Measured Quality (`docs/models/qwen4-35b-a3b.md`):** On Qwen4-35B-A3B vs BF16, **MXFP8** achieves **KLD 0.0390**, while **calibrated NVFP4** achieves **KLD 0.0711**.
- **Basalt Qwen4-35B-A3B Layer-by-Layer Mix:**
  - Routed experts: **Calibrated NVFP4** (or community **STQ-Trellis `PAIR1`** at 2.50 / 2.75 / 3.00 bpw → 9.52 / 10.46 / 11.39 GiB experts!).
  - Dense projections & decode `lm_head`: **INT8 rows with 1 FP32 scale per row**.
  - Hyper-connections (`hc_*`): **FP8 E4M3 rows with 1 BF16 scale per row**.
  - n-gram PLE table: **IQ4_NL (10.73 GiB)** — stays on SSD (`--ple-io direct`, default) or locked host RAM (`--ple-io ram`).
  - Fixed non-expert VRAM overhead: **~4.5 GiB** (with DFlash 2) or **~4.0 GiB** (with MTP) before KV cache.

### 2.3 Hybrid HBM/RAM MoE Spilling & PLE Row Cache
- **`ExpertTier` (`src/core/expert_tier_{plan,ram,lookup}.cpp`):**
  - Splits GPU slots into **Homes** (permanent residents) and **Borrowable/Extra slots** (lent to prefill scratch when needed, then restored via `recall()` + async `bulk_place()`).
  - Per-layer **`spare_`** slot enables issuing async H2D promotions (`cudaMemcpyAsync` on `copy_stream_`) right after a layer's lookup and calling `land(layer)` (`cudaEventSynchronize`) right before its *next* lookup — overlapping PCIe DMA with the full transformer depth!
- **8-Way Set-Associative LRU PLE `RowCache` (`src/ngram/ple_reader.cpp`):**
  - Fibonacci hashing: `set = (x ^ (x >> 29)) % sets` where `x = row * 0x9E3779B97F4A7C15ull`, `WAYS = 8`.
  - **Lazy 4,096-row block allocation:** Allocates only the index eagerly; packed row blocks are heap-allocated on demand as slots fill (zero wasted RAM on cold buckets).
  - **Hybrid spin-then-sleep:** `COLLECT_SPIN_US = 2000` spins before sleeping on the CV to avoid OS scheduler wake latency on fast SSD/RAM hits.

### 2.4 Row-Tagged Window Continuous Batching (`docs/architecture/batching.md`, `continuous.md`)
Basalt unifies **speculative decoding** and **multi-user batching** into a single elegant primitive:
- Every forward pass executes a **row-tagged window** of consecutive-position segments: segment `i` covers rows `row0[i] .. row0[i+1]-1` of session `i` starting at `pos0[i]`.
  - Plain decode batch = N segments of length 1.
  - Solo speculative verify = 1 segment of length `K`.
  - Batched speculative verify = N segments of length `K_i`!
- Linear/MoE/RMSNorm/head kernels are completely **row-agnostic**; only attention, short conv1d rings, and GDN recurrences consult segment boundaries (`row0`, `pos0`).
- **`PooledKv` Lazy State Slots:** A slot costs only its recurrent state + small buffers, mapped lazily on its first token (`add_fixed` / `add_cells`). Single-stream max context never shrinks to reserve idle slots.
- **Buffer Sizing Formula:** `model::batch_window_rows(slots, window, cap)` sizes scratch/staging/logits strictly for active slots so single-user starts keep maximum VRAM for the expert cache or KV pool.
- **Graph Caching:** Captures one CUDA Graph per `(sessions, row_counts)` composition, keeping an LRU of `16 × slots` graphs.

### 2.5 Speculative Decoding (`src/spec/controller.cpp`, `draft_policy.cpp`, `dflash2.cpp`)
- **Multiple Drafters:** Native **MTP** (`--drafter mtp`), **DFlash 2** block-diffusion drafter (`--drafter dflash2`, default on Qwen4), and **suffix lookup drafter** (`src/spec/suffix_drafter.cpp`).
- **Draft Vocabulary Shortlists (`data/draft-vocab/{qwen4-mtp,mistral5-mtp,inkling2-dflash2}.txt`):** Restricts the drafter's `lm_head` to high-frequency tokens, slashing draft head bandwidth.
- **Adaptive Cost-Modeling `DraftPolicy` (`src/spec/draft_policy.cpp`):**
  - Models step cost as `round_cost(t) = scale * base(t)`: `scale` adapts quickly (`EMA α = 0.2`) to context length/tier drift; `base(t)` adapts per window width (`α = 0.1`, goes stale after `kStale = 64` rounds).
  - Prior slope interpolates smoothly by `off_card_share` between **`kResidentRow = 0.14`** (flat Tensor Core slope when all experts sit in VRAM: `t=8 → 1.98×` cost!) and **`kShape`** (steep CPU-spilled MoE slope: `t=2 → 1.35×, t=4 → 2.05×, t=8 → 3.6×, t=16 → 6.4×`).
  - **Self-disabling backoff:** Measures drafting vs plain rounds (`kDraftStretch = 64`, `kProbeRounds = 8`); if drafting loses, pauses plain decoding with doubling backoff (`16 → 256` rounds) and re-checks every `kPlainStale = 512` rounds unless drafting yields ≥`1.5×`.
  - **Confidence-head calibration:** Bins predicted token probabilities at edges `{0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995}` with decay `0.98`, probing `window + 1` whenever joint acceptance ≥ `0.85`.
  - **Suffix lookup buckets:** Match lengths `<6 / <12 / <24 / ≥24` with priors `{0.75, 0.88, 0.93, 0.96}`.

### 2.6 Server/API/UX Strengths & Benchmarks
- **Full Spec Coverage:** OpenAPI 3.1 (`/openapi.json`, `/docs`, `/redoc`), OpenAI Chat/Completions/Responses, Anthropic `/v1/messages` & `/v1/messages/count_tokens` (including visual tokens), llama.cpp/KoboldCpp compatibility routes.
- **Production Controls:** `POST /pause` (503 + `Retry-After`, optional `{"unload": true}` with `"busy"` drain guard) & `POST /wake`, `/sleep`, `/v1/vram`, `/v1/cache/clear`, `/v1/answer_now`, `x-session-conversations: 1` per-conversation serialization, multi-media boundary checkpointing (keeps extra checkpoint right before final image block).
- **`basalt doctor`:** Single-line diagnostic checks for driver, GPU, cuBLAS, and Python deps before loading.
- **Cited Benchmarks (`docs/models/qwen4-35b-a3b.md`, `mistral5.md`):**
  - **Qwen4-35B-A3B** (RTX 5090 400W, `--kv int8`, `--ple-io ram`, 262K ctx): **313 tok/s** (no draft) → **392 / 529 / 346 tok/s** (MTP) → **445 / 1,080 / 369 tok/s** (**DFlash 2**, conv/struct/prose — **3.45×** on structured output!).
  - **Mistral 5 Nano 95B-A7B** (RTX 5090 400W, `--kv int8`): **204 tok/s** (no draft) → **283 / 447 / 268 tok/s** (MTP `--spec 4`); prefill **11,620 tok/s** (16K) / **11,956 tok/s** (64K). Even on a 16 GB **RTX 5060 Ti**: **65–67 tok/s** (no draft) / **80 / 143 / 79 tok/s** (MTP).

---

## 3. vLLM & vLLM-TPU (`vllm-project/tpu-inference`)

**Repository Evolution (important ecosystem context):**
- `vllm-project/tpu-inference` (491 stars, pushed Dec 19, 2026) is **migrating to `vllm-project/vllm-jax`** (pure JAX/Flax NNX TPU serving).
- PyTorch-native TPU serving split into **`vllm-project/vllm-torchtpu`** (using `torch.compile(backend="tpu")` + the same custom Pallas kernels).

### 3.1 Ragged Paged Attention (RPA v2/v3) (`tpu_inference/kernels/ragged_paged_attention/v3/kernel.py`, arXiv:2604.15464)
The single most important TPU inference kernel ever written:
- **Unified Mixed-Batch State Machine (`RpaCase`):** Handles `DECODE` (`q_len = 1`), `PREFILL` (`q_len > 1` static), and `MIXED` (dynamic `q_len > 1`) in one kernel driven by `distribution: i32[3]` = `[decode_end, prefill_end, mixed_end]`, with per-case tuned tile sizes (`bq_sz`, `bkv_sz`).
- **TPU Sublane-Friendly 32-Bit Packed KV Cache Layout:**
  ```
  kv_cache: [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
  where kv_packing = 32 // dtype_bits   # BF16 -> 2, INT8/FP8 -> 4, INT4 -> 8
  ```
  Interleaving K and V (`num_kv_heads_x2`) and packing to **32-bit word boundaries** aligns directly with TPU VMEM's 128-lane × 8-sublane geometry, avoiding costly sub-32-bit strided transpose penalties.
- **Fused KV Cache Update + Double-Buffered Software Pipelining:** Incoming `kv_hbm_ref` is written into `updated_kv_cache_hbm_ref` *inside the same Pallas pipeline* using double-buffered VMEM scratch (`bkv_x2_ref` of shape `[2, bkv_sz, ...]`), overlapping async HBM DMA with MXU attention compute.

### 3.2 Automatic Prefix Caching (APC v1) & Hybrid KV Paging
- **vLLM V1 Flat Merkle Hash Map** (replacing RadixTree overhead):
  - `vllm/v1/core/kv_cache_utils.py`: `BlockHash = hash(parent_hash, token_ids[0:block_size], extra_keys)` rooted at `NONE_HASH` (default seed `"vllm-none-hash"` for SHA-256 so cross-process/offload caches agree deterministically).
  - `BlockHashToBlockMap` / `cached_block_hash_to_id` (`block_pool.py`) provides O(1) per-block prefix lookup via `find_longest_cache_hit` (`single_type_kv_cache_manager.py`). Stops on first miss and allocates fresh blocks for the suffix.
- **Hybrid Attention + Mamba/GDN Uniform Paging (`tpu_inference/runner/kv_cache_manager.py`):**
  - `_set_hybrid_uniform_page_size` pads recurrent/Mamba/GDN state slots and paged attention blocks to a uniform page-size contract so **one block allocator** tracks both QSA/full attention KV pages AND DeltaNet recurrent/conv states seamlessly (essential for Qwen4-35B-A3B!).

### 3.3 TPU-Specific Kernel Suite (`tpu_inference/kernels/`)

| Kernel | Path | Key Engineering Details | Relevance to Our 3 Models |
|---|---|---|---|
| **RPA v3** (+ `hd64`) | `kernels/ragged_paged_attention/v3/` | `RpaCase` D/P/M, 32-bit `kv_packing`, fused KV write, double-buffered VMEM. | All 3 models (QSA, Mistral 5, Muse Glimmer 1.5). |
| **Megablox GMM** | `kernels/megablox/gmm.py` | `make_group_metadata(group_sizes, tm)` computes tile-aligned ragged group starts/ends/masks with zero-sized group skipping; configurable `(tm, tk, tn)` tiling + `interpret` test mode. | Qwen4-35B-A3B & Mistral 5 Nano MoE. |
| **Fused MoE v1** | `kernels/fused_moe/v1/kernel.py` | Fuses routing scoring (`softmax`/`sigmoid`), gate+up+act (`silu`/`gelu`/`swigluoai`), and down projection in one Pallas kernel with `broadcast_minor` 128-elem alignment. | Qwen4 & Mistral 5 Nano MoE decode/prefill. |
| **Blockwise QMM** | `kernels/quantized_matmul/blockwise_kernel.py` | `MXU_SIZE = 256`; on-the-fly activation quantization (`x_q_tmp, x_scale_tmp`), **`acc_dtype = jnp.int32`** for integer weights + FP32 scale epilogue. Supports W4A16/W8A8 on v5/v6! | **Core GEMM primitive on TPU v6e!** |
| **NVFP4 Lowering** | `layers/vllm/quantization/nvfp4.py` | For MoE: **keeps E2M1 packed in HBM**, pre-fuses `FP8 block scale × FP32 global scale → FP32 block_size=16`, **dequantizes in VMEM** inside `gmm_v2`. Linear unpacks FP4 at load. | Directly enables **Muse Glimmer 1.5 NVFP4** & Basalt packs on v6e! |
| **GDN v3** | `kernels/gdn/v3/wrapper.py` | Fuses `compute_conv1d` + `compute_gdn` gated delta rule + state updates (`conv_state_slot_ref`, `recurrent_slot_ref`) directly in VMEM scratch. | **Qwen4-35B-A3B** (30 of 40 layers are GDN!). |
| **StreamIndex Top-K** | `kernels/experimental/deepseek_v4/indexer/streamindex_topk.py` | Double-buffered async DMA (`bkv_x2_ref`, `bq_x2_ref`, `scores_block_x2_ref`, `sems[4,2]`), `DEFAULT_VMEM_LIMIT_BYTES = 100 MiB`. | **Qwen4 QSA** & **Mistral 5 Nano** sparse attention indexer! |
| **SparseCore Gather** | `kernels/sparse_core/ragged_gather_v2.py` | Generation-tuned scratchpad (`case 6: 256 KiB * 0.8`), 2-buffer DMA, col size aligned to 128. | Hot **PLE / n-gram cache** lookups & MoE ragged gather-reduce on v6e! |

### 3.4 Static Shape Bucketing, Persistent XLA Cache & Zero-Bubble Pipelining
- **Static Shape Bucketing (`tpu_runner.py`, `compilation_manager.py`):**
  - Precompiles discrete `(num_tokens_padding, num_reqs_padding)` buckets (`MIN_NUM_SEQS = 8`), plus optimized `_decode_only_backbone_shapes()` pairs so tiny request buckets (e.g., 4 requests → 16 tokens) don't run inflated prefill shapes.
  - Parallel precompilation pool via `CompilationManager._run_compilation` / `_flush_compilations`.
- **Persistent XLA Compilation Cache:**
  - Configures `jax_compilation_cache_dir`, `jax_persistent_cache_min_entry_size_bytes`, and `jax_persistent_cache_min_compile_time_secs` — turning 5–15 min cold XLA compile stalls into **seconds** on Colab restarts when cached to Drive/local disk!
- **Fused On-Device Decode Loop (`runner/decode_loop.py`):**
  - Runs `K` decode steps inside a single compiled `continue_decode` loop on TPU, eliminating Python/XLA host-dispatch bubbles between tokens.
  - Checks all-done EOS via `_ALL_DONE_CHECK_EVERY = 8` using `jax.lax.cond` so device reductions run only once every 8 steps instead of every step!
- **Async Host Scheduler Reconciliation (`runner/tpu_runner.py`):**
  - Host schedules step `T` **while step `T-1`'s `K`-token `continue_decode` burst is still executing on TPU** using a 1-token placeholder. Before `update_states()` on step `T`, `_modify_prev_results()` reconciles the true `K` output tokens and `num_computed_tokens` from `_pre_async_results`.

### 3.5 Speculative Decoding, MTP Optimizations & Qwen4 Parsers
- **MTP Index Sharing (`index_share_for_mtp_iteration`):** In vLLM's Qwen4 serving command (`--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'`), sparse indexer top-k selections computed on step 0 are **reused across MTP draft iterations 1+**, skipping redundant norm/RoPE/block-scoring passes!
- **Dynamic Centroid Logit Masking (`models/jax/gemma4_mtp.py`):** `Gemma4MTPMaskedEmbedder` projects hidden states to cluster centroids, selects `top_k` centroids, and computes drafter `lm_head` logits **only for tokens in those centroids** — dynamic counterpart to Basalt's static draft-vocab shortlist!
- **JAX DFlash Proposer (`spec_decode/jax/dflash.py`):** Native block-diffusion speculative proposer reusing target embedding/LM head weights with dedicated draft block tables.
- **`qwen4` Reasoning & Tool Call Parsers (`--reasoning-parser qwen4 --tool-call-parser qwen4`):** Parses `<think>...</think>` reasoning blocks and XML tool calls (`<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`) into OpenAI-compliant `tool_calls` JSON deltas using a streaming state machine (`ParserEngine`).

---

## 4. Synthesis Matrix: Mapping Everything to TPU v6e-1

### 4.1 Technique-by-Technique Transfer Matrix

| Winning Technique | Origin | Status on TPU v6e-1 | Concrete TPU v6e Implementation / Redesign |
|---|---|---|---|
| **INT4/INT8 Weight Quant + INT8 Activations (`acc=int32`)** | Maya `FITQ` + `tpu-inference` `blockwise_kernel` | **Transfer Directly (CRITICAL)** | Native v6e strength! **1,836 TOPs INT8** (2× BF16) + 2–4× HBM BW savings. Replace FP8 compute assumptions with **W4A8 / W8A8** (`block_size=128`, `int32` acc, FP32 scale epilogue). |
| **Calibrated Weighted Scales + GPTQ Error Feedback** | Basalt `calibrated-nvfp4` | **Transfer Directly (Offline)** | Same math, new target format! Apply weighted column MSE + damped Cholesky GPTQ (`0.01·diag`) when packing checkpoints offline to **INT4 (group 64/128) + INT8** instead of NVFP4. |
| **NVFP4 Dequant-in-VMEM Path** | `tpu-inference` `nvfp4.py` | **Transfer Directly (Fallback)** | For Muse Glimmer 1.5 NVFP4: keep E2M1 packed in HBM, pre-fuse `FP8_scale × FP32_global`, dequant in VMEM to BF16/INT8. Benchmark offline re-quant to INT4/INT8 vs in-VMEM E2M1 unpack! |
| **Host-Resident PLE / N-gram Table + 8-Way LRU RowCache** | Maya `q4_dev_ple.cpp` + Basalt `ple_reader.cpp` | **Transfer Directly (HUGE WIN)** | Keep Qwen4's **10.6 GB 4-bit PLE table** in Colab host RAM (or mmap SSD). Only a few KB/step cross PCIe (negligible even at 32 GB/s). Put a **small hot PLE cache in HBM** gathered by **SparseCore `ragged_gather_v2`** (256 KiB scratchpad)! |
| **Pallas RPA v3 (32-bit `kv_packing`, fused KV write)** | `tpu-inference` | **Transfer Directly (P0)** | Must-have attention kernel. Use `[pages, page_size, kv_x2//pack, pack, hd]`, `int8` KV (`kv_packing=4`) to **double** KV capacity in 31.25 GiB HBM, double-buffered VMEM ≤100 MiB. |
| **Hybrid Uniform Page Size + APC v1 Merkle Hashing** | `tpu-inference` + vLLM v1 | **Transfer Directly (P0)** | Single block pool for both paged KV and GDN recurrent/conv state slots; SHA-256 chained `BlockHash` rooted at `NONE_HASH` for instant multi-turn/agent prefix reuse. |
| **GDN v3 Fused Kernel & StreamIndex Top-K** | `tpu-inference` | **Transfer Directly (P0/P1)** | Essential for **Qwen4-35B-A3B** (30 GDN + 10 QSA layers) and **Mistral 5 Nano** sparse attention. |
| **Megablox GMM / Fused MoE v1** | `tpu-inference` | **Transfer Directly (P0)** | Tile `(tm, tk, tn)` to multiples of **256** for v6e's 2×256×256 MXUs! Avoid naive masked padding across 256–512 experts. |
| **Static Shape Bucketing + Persistent XLA Cache** | `tpu-inference` | **Transfer Directly (P0)** | Pre-compile compact buckets (e.g., `B=[1,2,4,8]`, `T=[1,4,8,16,64,256,1024,2048]`); persist `jax_compilation_cache_dir` to disk/Drive to eliminate Colab cold-compile pain. |
| **On-Device `continue_decode` Loop + Async Host Scheduler** | `tpu-inference` `decode_loop.py` | **Transfer Directly (P1)** | Fuse `K=8`–`16` decode steps in `jax.lax.while_loop`; check EOS every 8 steps; overlap host scheduling & PLE row gather for step `T` with TPU execution of step `T-1`. |
| **Row-Tagged Window Continuous Batching** | Basalt `batching.md` | **Transfer Directly (P1)** | Unify speculative verify (`1 × K`) and multi-user decode (`N × K_i`) into **one static-max-tokens window kernel** (`T_win = 16/32`)! Eliminates compiling separate batch vs spec graphs. |
| **MTP + DFlash 2 + `index_share_for_mtp_iteration`** | Basalt + `tpu-inference` | **Transfer Directly (P1)** | Huge win on v6e because **MXU is 918–1,836 T(F)OPs while B=1 decode is HBM-BW bound (ridge = 560–1,121!)**. Verifying `K=4–8` tokens reads weights *once* from HBM for near-free! |
| **Adaptive `DraftPolicy` + Draft Vocab Shortlist / Centroid Masking** | Basalt + `gemma4_mtp.py` | **Transfer Directly (P2)** | Self-tunes draft depth `K` by measured `scale·base(t)` with auto-pause backoff; slashes drafter `lm_head` bandwidth on large 150K–250K vocabs! |
| **Heat-Decay Table + Hysteresis + LRU-Window + Coalesced DMA** | Maya `glm_heat_evict.cpp` | **Redesign for TPU** | **HBM slot pool must be a *static-shape* JAX buffer** (no dynamic `cudaMalloc` / `cudaFree`). Implement **fixed-capacity slot array** `[L, S_max, expert_bytes]` + indirection table `slot_map: i32[L, E]` in HBM! Host manages `HeatTable` + `lru_window_victim` + `swap_ok` hysteresis + `coalesce`, then writes promoted experts into static HBM slots via **async host-to-device copy / `put`** between steps! |
| **VRAM Lending (Scratch ↔ Expert Pool)** | Maya `q4_dev_tiers.cpp` / Basalt `ExpertTier` | **Redesign for TPU** | XLA cannot dynamically resize live device allocations per step. Instead: either (a) pre-allocate a **single flat HBM arena** shared between decode extra-expert slots & prefill scratch (reload evicted extras on rare long prefill via async bulk DMA), OR (b) use `donate_argnums` with two static execution modes (high-residency decode vs wide-chunk prefill). |
| **Per-Layer `spare_` Async H2D Overlap** | Basalt `expert_tier_lookup.cpp` | **Redesign for TPU** | Inside a compiled JAX forward pass, you cannot call `cudaMemcpyAsync` per layer from Python without breaking `jit` fusion. Redesign into **step-boundary double-buffered promotion** (overlap PCIe H2D into spare ring *during* step `T`'s XLA compute using JAX async dispatch + `jax.experimental.io_callback` / separate device queue, swap `slot_map` index at start of step `T+1`) — OR split into **layer-group compiled calls** (e.g., 4 groups of 10 layers) if streaming large 95B models! |
| **Weight-Threshold Miss Skipping (`MISS_SKIP_W`)** | Maya `SETTINGS.md` | **Redesign (Optional Opt-In)** | Only relevant for **Mistral 5 Nano 95B** when experts spill to Host RAM. Easy to implement inside Pallas MoE router: mask out non-resident experts (`slot_map[l, e] < 0`) with routing weight `< W` on deep layers — zero PCIe wait! Always default **OFF** (changes logits). |
| **CPU-Lane Expert Compute (AVX-512)** | Maya & Basalt | **Conditional (Test First)** | At 32 GB/s PCIe, transferring one 15 MB expert takes **0.47 ms**. On Colab TPU v6e VMs with high vCPU count + AVX-512/VNNI, CPU compute of *single* cold expert misses (`B=1`) can beat DMA **only if** host RAM BW > ~40–80 GB/s and vCPU threads are fast. Benchmark empirically before committing — **prefer keeping hot experts in HBM + slot-map swap** first! |
| **OpenAI + Responses + Anthropic APIs, `/pause`, `doctor`, Preact UI** | Maya + Basalt | **Transfer Directly (P2)** | Run HTTP/SSE/tokenization/parsers (`qwen4` `<think>` & `<tool_call>`) on host CPU in a lightweight Python/FastAPI shell **strictly decoupled** from the JAX step loop thread; include `/health`, `/metrics`, `/pause`, `/wake`, and `engine doctor` preflight checks. |
| **CUDA Graphs / PDL / `sm_120` NVFP4 MMA / Multi-GPU P2P** | Basalt | **Do Not Port** | Replaced by XLA compiled executables (`jit` + `continue_decode`), Pallas VMEM pipelining, and INT4/INT8 MXU ops on single-chip v6e-1. |
| **Native 2× FP8 Matrix Multiply** | Basalt / v7x `tpu-inference` | **Do Not Port** | TPU v6e lacks native 2× FP8 MXU. Use **INT8 (2×)** or **INT4 (up to 4× BW savings)**! |
| **Dynamic Per-Step `O_DIRECT` NVMe Streaming of Hot Experts** | Maya | **Avoid on Colab** | Colab SSD/network-mounted disk is far slower and noisier than host DRAM. Target **2-tier only (HBM ↔ Pinned Host RAM)**; use disk only for cold checkpoint load and persistent XLA/STRP caches. |

---

## 4.2 Concrete Architectural Blueprint for Our TPU v6e-1 Engine

### Recommended Execution & Memory Stack
```
┌─────────────────────────────────────────────────────────────────────────┐
│ Host CPU Process (Python Asyncio / FastAPI + C++/Rust hot helpers)      │
│  • OpenAI (/v1/chat, /v1/responses), Anthropic (/v1/messages), /metrics │
│  • Streaming qwen4 <think> & <tool_call> state-machine parser           │
│  • APC v1 Merkle BlockHash table + Hybrid KV/GDN page allocator         │
│  • Async Scheduler: prepares step T while TPU runs step T-1 burst       │
│  • Host RAM Tier:                                                       │
│     - PLE / n-gram table (Qwen4 10.6 GB 4-bit) + 8-way LRU RowCache     │
│     - Cold MoE expert pool (pinned, segmented, madvise-cleaned)         │
│     - HeatTable (O(1) decay) + LRU-window + hysteresis + STRP profile   │
│  • DraftPolicy (adaptive K, auto-pause backoff, suffix lookup)          │
└───────────────────────────┬─────────────────────────────────────────────┘
                            │ PCIe Gen5 x8 (~32 GB/s unidirectional)
                            │  1. Tiny step metadata & PLE row bursts (KB/step)
                            │  2. Async coalesced H2D expert promotions (ring)
                            ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ TPU v6e-1 (31.25 GiB usable HBM, 1,638 GB/s, 128 MiB VMEM, 2×256 MXU)   │
│  • Static-Shape Compiled XLA Executables (persistent cache on disk!)    │
│  • Unified Pallas Kernels (VMEM budget ≤ 100 MiB, double-buffered DMA): │
│     - Attention: RPA v3 (INT8/BF16 packed KV, fused update, D/P/M)      │
│     - Linear Attn: GDN v3 fused conv1d + delta rule + state update      │
│     - Sparse Indexer: StreamIndex Top-K (with MTP index sharing!)       │
│     - MoE: Megablox GMM / Fused MoE (INT4/INT8 W4A8/W8A8, tile=256)     │
│     - Linear: Blockwise QMM (MXU_SIZE=256, int32 acc, FP32 scale)       │
│     - Gather: SparseCore ragged_gather_v2 (256 KiB v6 scratchpad)       │
│  • Static HBM Arena (31.25 GiB):                                        │
│     - Resident Trunk + Dense + Norms + Head (INT8/BF16)                 │
│     - Fixed Expert Slot Table [L, S_max] + slot_map[L, E]               │
│     - Unified Paged KV Pool (INT8 packed) + GDN State Slots             │
│     - Embedded Drafter (MTP / DFlash 2) + Draft Vocab Shortlist         │
│     - Double-buffered Decode Loop (continue_decode K=8, EOS check % 8)  │
└─────────────────────────────────────────────────────────────────────────┘
```

### Critical Roofline Insight: Why Speculative Decoding Is *Mandatory* on TPU v6e-1
On TPU v6e-1, INT8 peak compute is **1,836 TOPs** and HBM bandwidth is **1,638 GB/s** → **ridge point = 1,121 ops/byte** (vs ~100–250 on consumer RTX cards!).
- Single-token decode (`B=1, T=1`) operates at ~1–2 ops/byte → **>99% of the 256×256 MXUs sit idle waiting for HBM**.
- Running **DFlash 2 or MTP speculative verify (`T=8–16` tokens)** reads the *exact same weights from HBM once* while feeding the MXUs 8–16× more rows — **virtually free compute** until `T` approaches the hundreds!
- Combining **INT4/INT8 weights** (cuts HBM bytes/token 2–4×) + **DFlash 2/MTP** (multiplies accepted tokens/step 2–3.5×) yields a theoretical **4–10× decode tok/s multiplier** over naive BF16 autoregressive JAX decode!

### Key Architectural Tradeoffs & Phased Build Order
- **P0 — Core Fast Path (Single-Model End-to-End):**
  1. Offline quantizer implementing Basalt's **weighted-scale + damped Cholesky GPTQ** targeting **TPU-native INT4 (group 64/128) & INT8**.
  2. Persistent XLA compilation cache + minimal static shape buckets (`T=[1, 4, 8, 16, 64, 512, 2048]`).
  3. Pallas kernels: **RPA v3** (INT8 KV packing), **Blockwise QMM** (W4A8/W8A8, `int32` acc), **Megablox GMM / Fused MoE** (`tile=256`).
  4. Host-resident **PLE table + 8-way LRU `RowCache`** (unlocks Qwen4-35B-A3B fitting *comfortably* in 31.25 GiB HBM!).
- **P1 — Throughput Multipliers:**
  5. **GDN v3** fused kernel + **StreamIndex Top-K** (with `index_share_for_mtp_iteration`) + hybrid uniform page pool (APC v1 Merkle hashing).
  6. **Row-tagged window** unifying **MTP / DFlash 2** verify and continuous batching + `continue_decode` loop (`_ALL_DONE_CHECK_EVERY = 8`) + async host scheduler.
  7. **Static-slot MoE tiering engine** (Host pinned RAM → static HBM slot array) using Maya's `HeatTable` + `lru_window_victim` + hysteresis + coalesced async H2D promotions + `STRP` profile persistence (unlocks **Mistral 5 Nano 95B**!).
- **P2 — Polish & Production UX:**
  8. Adaptive **`DraftPolicy`**, draft vocab shortlist / centroid masking, SparseCore `ragged_gather_v2` for hot PLE cache, OpenAI/Responses/Anthropic API shell with `qwen4` parsers, `/pause`+`/wake`, live dashboard, and `engine doctor` preflight.

---

## 5. Verified Sources & Code References

- **Google Cloud TPU v6e Docs:** `https://cloud.google.com/tpu/docs/v6e` (32 GB / 31.25 GiB usable HBM, 1,638 GB/s, 918 TFLOPs BF16, 1,836 TOPs INT8, 2×256×256 MXU, PCIe Gen5 x8, SparseCore).
- **JAX Scaling Book (How to Scale Your Model — TPUs):** `https://jax-ml.github.io/scaling-book/tpus/` (v6e INT8/INT4 2×/4× vs BF16, TPU7x FP8 2×, 128 MiB VMEM, packed BF16 VPU, ~32 GB/s PCIe Gen5 x8 unidirectional).
- **Project Maya (`mw00/project-maya`):**
  - `docs/MEMORY.md`, `docs/QWEN4.md`, `docs/SETTINGS.md`, `docs/RESPONSES.md`, `docs/qwen4moe/FITQ.md`, `docs/qwen4moe/QUANTS.md`, `docs/qwen4moe/GPU_DESIGN.md`
  - `src/core/glm_heat_evict.cpp`, `src/core/glm_tier_plan.hpp`, `src/core/expert_cache.cpp`, `src/ds4/ds4_cache_swap.hpp`
  - `src/qwen4moe/q4_dev_tiers.cpp`, `src/qwen4moe/q4_dev_ple.cpp`, `src/nemochonk/gpu/nc_tiers.h`
- **Basalt (`jesdga95/basalt`):**
  - `docs/api.md`, `docs/architecture/{batching,continuous,serving}.md`, `docs/precision/{calibrated-nvfp4,qwen4-35b-a3b,mistral5}.md`, `docs/models/{qwen4-35b-a3b,mistral5}.md`
  - `src/core/expert_tier_{plan,ram,lookup}.cpp`, `src/ngram/ple_reader.cpp`, `src/spec/{controller,draft_policy}.cpp`, `src/models/inkling2/dflash2.cpp`
- **vLLM & vLLM-TPU (`vllm-project/tpu-inference`, `vllm-jax`, `vllm-torchtpu`):**
  - *Ragged Paged Attention: A High-Performance and Flexible LLM Inference Kernel for TPU* (arXiv:2604.15464)
  - `docs/includes/{core_features,quantization,kernel_support}.md`
  - `tpu_inference/kernels/ragged_paged_attention/v3/kernel.py`, `megablox/gmm.py`, `fused_moe/v1/kernel.py`, `quantized_matmul/blockwise_kernel.py`, `gdn/v3/wrapper.py`, `sparse_core/ragged_gather_v2.py`, `experimental/deepseek_v4/indexer/streamindex_topk.py`
  - `tpu_inference/runner/{compilation_manager,kv_cache_manager,decode_loop,tpu_runner}.py`, `models/jax/gemma4_mtp.py`, `spec_decode/jax/dflash.py`, `layers/vllm/quantization/nvfp4.py`
  - Upstream vLLM: `vllm/v1/core/{kv_cache_utils,block_pool,single_type_kv_cache_manager}.py`, Qwen3/Qwen4 XML tool/reasoning parser (`<think>`, `<tool_call>`).
