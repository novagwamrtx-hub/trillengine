# TrillEngine Universal God-Mode Architecture: Cross-Accelerator Inference, Sub-Byte KV Compression, Roofline Speculation, GaLore-Muon QAT & Unit-Economy Auto-Pilot

> **Document:** `docs/research/07-universal-godmode-architecture.md`  
> **Status:** Architecture & Mathematical Specification v1.0 (Verification metrics tracked in §9)  
> **Predecessor:** [06-max-tps-optimization.md](file:///C:/Users/novag/.t3/projects/local-ai/tpu-engine/docs/research/06-max-tps-optimization.md)  
> **Provenance Legend:** **`[MEASURED]`** = empirically measured live on TPU `v6e-1` ([06-max-tps-optimization.md](file:///C:/Users/novag/.t3/projects/local-ai/tpu-engine/docs/research/06-max-tps-optimization.md)) or offline JAX CPU tests (`#29`). **`[MODELLED]`** = analytical roofline, Amdahl law, theoretical bit-accounting, or offline synthetic estimate — NOT yet measured live on target silicon.  
> **Integration Status:** All Wave 1 modules (`src/trill/backends/`, `turbo_kv.py`, `adaptive_spec.py`, `chunked_scheduler.py`, `frontier_opt.py`, `spec_rlvr.py`, `roofline_planner.py`, `autopilot.py`) and Wave 2 control-plane surfaces (`cli.py`, `server/api.py`, `scripts/hunt_apex.py`, `gui-rs/`) are implemented and tested offline. **Live serving hot-path wiring into `engine.py` / `turbo_serve.py` / `scheduler.py` / `kv_pool.py` is NOT yet active** and is coordinated separately with the parallel serving-core refactor.  
> **Scope:** Unified inference + training engine across Google TPUs (`v6e1`, `v5e1`, multi-chip slices), datacenter & Colab GPUs (`h100`, `a100`, `g4`, `l4`, `t4`), consumer/ROCm GPUs (`rtx5090`, `rtx4090`, `rtx3090`, `rocm_mi300x`), and CPU fallback — optimizing **both raw latency/throughput AND Google Colab compute-unit ROI (`tokens/CU`, `train_tokens/CU`)**.

---

## Executive Summary

TrillEngine already holds live verified single-chip TPU `v6e-1` throughput records documented in [06-max-tps-optimization.md](file:///C:/Users/novag/.t3/projects/local-ai/tpu-engine/docs/research/06-max-tps-optimization.md) — **`[MEASURED]` 521.7 tok/s** (`B=1` Math, `M=32` Astra optimal tree) and **`[MEASURED]` 8,579.4 AGG tok/s** on Muse Glimmer 1.5 (30B Dense), **`[MEASURED]` 267.5 tok/s** (`B=1` JSON) / **`[MEASURED]` 2,329.3 AGG tok/s** (`B=128`) on Qwen4-35B-A3B (56.8B MoE+PLE), and **`[MEASURED]` 260.8 AGG tok/s** shared-prefix on Mistral 5 Nano (95B-A7B, zero dropped experts).

This whitepaper generalizes those TPU `v6e-1` breakthroughs into a **universal, mathematically grounded, hardware-adaptive inference + training architecture** built on **six pillars**:

1. **Universal Roofline Compiler & Multi-Backend Dispatch (`src/trill/backends/` — module ready, not yet wired into `engine.py`/`turbo_serve.py`):** One immutable hardware registry spanning 14 profiles (12+ accelerator classes), analytical ridge-point compilation $I^* = P / \mathrm{BW}$, auto-routing between TPU `ragged_dot(i4, i4 -> i32)` W4A8 (`[-119, +119]` guard), Hopper/Ada/Blackwell FP8 E4M3, Ampere/Turing W4A16 Marlin-style packing, online-softmax tiled FlashAttention, multi-chip TP/EP/FSDP mesh planning, and HBM/VRAM ↔ pinned-host RAM tiering.
2. **TurboQuant-WH Sub-Byte Rotated KV Cache (`src/trill/memory/turbo_kv.py` — module ready, not yet wired into `engine.py`/`kv_pool.py`):** Orthogonal Fast Walsh-Hadamard pre-rotation ($O(D \log D)$) with randomized Rademacher sign flips, supporting FP8, Lloyd-Max WH (`int4_wh`, `int3_wh` at **`[MODELLED]` 5.12×**, `int2_wh` at **`[MODELLED]` 7.53×**), PolarQuant (`polar_int4`/`polar_int3_5`/`polar_int3`), and **1-bit QJL** residual correction for **provably unbiased** attention-logit inner-product estimation in the **ultra-low-bit (`<= 2-bit` base) regime** (see §3.4 & §8 for why `int4_wh` strictly dominates `qjl_int4_1bit` at 4-bit!).
3. **Hardware-Roofline Adaptive Speculative Tree (`src/trill/runtime/adaptive_spec.py` — module ready, not yet wired into `engine.py`/`turbo_serve.py`):** Exact fractional-objective tree optimizer over aligned verify-token budgets maximizing $\mathbb{E}[L(T)] / (T_{\text{draft}}(D) + T_{\text{verify}}(|T|))$ across live token entropy and hardware ridge points, paired with an $O(n)$ online Suffix Automaton drafter, unified drafter ensemble, and exact zero-KL lossless residual verification.
4. **Chunked Prefill & Continuous Batching Scheduler v2 (`src/trill/runtime/chunked_scheduler.py` — module ready, not yet wired into `scheduler.py`):** Token-budgeted chunked prefill with guaranteed `decode_reserve_tokens` to bound p99 decode jitter under 100K+ prefill floods, starvation-free priority aging, Merkle prefix-affinity co-scheduling, TurboQuant page reservation/swap, and static `M_pad`-aligned bucket scheduling.
5. **GaLore-Muon, Walsh-Hadamard QAT & Closed-Loop Speculative RLVR (`src/trill/training/`):** Subspace-projected Newton-Schulz-5 orthogonalized momentum (**`[MODELLED]` 8.00×–24.89× lower FP32 optimizer state memory** vs AdamW, projector included), STE-based WH-INT4 (`[-119, +119]`) and FP8 (`[-448, +448]`) QAT, **zero-copy LoRA delta sync** for exact lossless speculative-rollout GRPO/DAPO/Dr.GRPO/RLOO (**`[MODELLED]` 1.92× wall-clock RL step speedup** at $f_{\text{roll}}=0.72, S_{\text{spec}}=3\times$), and a universal auto-roofline training planner.
6. **Colab Unit-Economy Auto-Pilot & Control-Plane Surfaces (`src/trill/autopilot.py`, `cli.py`, `server/api.py`, `scripts/hunt_apex.py`, `gui-rs/`):** Joint optimization of raw speed, HBM feasibility, `tokens/CU`, `train_tokens/CU`, and Beta-Binomial/Thompson-Sampling wait-time-adjusted ROI across all Colab targets, integrated into CLI, REST API, Apex Hunter, and the Rust desktop GUI (explicitly distinguishing active control-plane features vs planned serving-engine hooks).

---

## 1. System Architecture & End-to-End Flow

```mermaid
flowchart TB
    subgraph Surface["Control & Telemetry Surfaces"]
        CLI["CLI (trill hardware / auto)"]
        API["REST API (/v1/hardware, /v1/autopilot/plan)"]
        HUNT["Apex Hunter (scripts/hunt_apex.py)"]
        GUI["Rust GUI (gui-rs/src/views/hunt.rs)"]
    end

    subgraph AutoPilot["Unit-Economy Auto-Pilot (src/trill/autopilot.py)"]
        ROI["ROI Ranker: tok_s_per_cu, tokens_per_cu, train_tokens_per_cu"]
        TS["Thompson-Sampling Wait-Time Priors (7x24)"]
    end

    subgraph Backends["Universal Backends & Roofline Compiler (src/trill/backends/)"]
        HW["AcceleratorProfile Registry (hardware.py)"]
        ROOF["Roofline Compiler (roofline.py)"]
        DISP["BackendDispatcher (dispatch.py)"]
        GPUK["FP8 / W4A16 / Flash-SDPA (gpu_kernels.py)"]
        TIER["UniversalTieringPlanner (tiering.py)"]
    end

    subgraph Inference["Frontier Inference Stack"]
        TKV["TurboQuant-WH KV Cache (turbo_kv.py)"]
        ASPEC["Roofline Adaptive Spec-Tree (adaptive_spec.py)"]
        CSCHED["ChunkedSchedulerV2 (chunked_scheduler.py)"]
    end

    subgraph Training["Frontier Training & RLVR Stack"]
        GMUON["GaLore-Muon + WH-INT4/FP8 QAT (frontier_opt.py)"]
        SRLVR["Lossless Spec-RLVR + Zero-Copy Sync (spec_rlvr.py)"]
        TPLAN["Auto-Roofline Training Planner (roofline_planner.py)"]
    end

    CLI --> AutoPilot
    API --> AutoPilot
    HUNT --> AutoPilot
    GUI --> HUNT

    AutoPilot --> HW
    AutoPilot --> ROOF
    AutoPilot --> TPLAN
    ROI <--> TS

    ROOF --> DISP
    HW --> DISP
    DISP --> GPUK
    DISP --> TIER
    DISP --> TPU_EXIST["TPU v6e Kernels (quant_matmul, paged_attention, qwen4_hadamard)"]

    ROOF --> ASPEC
    TKV --> CSCHED
    ASPEC --> CSCHED
    TIER --> TKV

    GMUON --> SRLVR
    ASPEC -. "Exact verified rollouts" .-> SRLVR
    SRLVR -. "Zero-copy delta sync (A, B)" .-> ASPEC
    HW --> TPLAN
```

### Architectural Invariants Inherited from TrillEngine Core
- **TPU `v6e-1` Sublane Padding:** Every MXU matmul batch/token dimension pads to $M_{\text{pad}} = \max(8, 8\lceil M/8 \rceil)$ to eliminate the **`[MEASURED]` `16×`** sublane stall.
- **Exact `[-119, +119]` Signed INT4 Split Guard:** In `src/trill/models/qwen4_hadamard.py` (`decompose_int8_to_int4_pair`), $x_{\text{hi}} = \lfloor(x_i + 8)/16\rfloor \in [-7, 7]$ and $x_{\text{lo}} = x_i - 16 x_{\text{hi}} \in [-8, 7]$ guarantees bit-exact `16 * x_hi + x_lo == x_i` on `jax.lax.ragged_dot(i4, i4 -> i32)` with zero `int4` overflow (clipping to `120` overflows `(120+8)//16 = +8 -> -8` and sign-flips peak channels!).
- **Zero-Copy Weight Layout Rules:** Standalone Python tuples of 3D `[E, K, N]` arrays instead of 5D/6D stacked `ragged_dot` sources (**`[MEASURED]` `2.8×`** faster), `jax.lax.dynamic_slice` instead of multi-GB `lax.scan` `xs` (**`[MEASURED]` `-20.6 ms`**), and pure `jax.Array` PyTree leaves (no Python `bool` flags inside JIT-traced `NamedTuple`s).
- **Serving-Core Boundary:** Live serving-path integration into `src/trill/runtime/{engine,turbo_serve,scheduler,spec_decode,sampler,device_sampling,prefix_sessions}.py`, `src/trill/models/*_turbo.py`, `qwen4_hadamard.py`, and `src/trill/memory/kv_pool.py` is **not yet wired** and is intentionally decoupled so the parallel serving-core refactor can adopt each Wave 1 entry point cleanly.
- **Offline Safety & Zero Wasted CU:** Every module degrades gracefully to pure-JAX CPU execution without requiring CUDA, Triton, or live Colab accelerators during unit testing.

---

## 2. Canonical Hardware Physics & Arithmetic Roofline Table

For any accelerator with effective memory bandwidth $\mathrm{BW}$ (GB/s) and dense peak throughput $P_q$ (TFLOPS or TOPS in precision $q$), the **arithmetic intensity ridge point** is:
$$I^*_q = \frac{P_q \times 10^{12}}{\mathrm{BW} \times 10^9} = \frac{1000 \cdot P_q}{\mathrm{BW}} \quad \text{[ops/byte]}.$$

For a weight-streaming linear projection $Y = X W$ with $M$ tokens, weight tensor $W \in \mathbb{R}^{K \times N}$ stored at $b_w$ bytes/param (e.g., $b_w = 0.5$ for INT4, $1.0$ for FP8/INT8, $2.0$ for BF16), the asymptotic arithmetic intensity (when $M \ll \min(K, N)$) is:
$$I(M, b_w) = \frac{2 M K N}{K N b_w + M(K + N) b_a} \approx \frac{2 M}{b_w}.$$
Consequently, the **decode-to-compute ridge batch/tree size** is:
$$M^*_q(b_w) = \left\lfloor \frac{I^*_q \cdot b_w}{2} \right\rfloor.$$
Any token budget $M \le M^*_q(b_w)$ executes in the **memory-bandwidth-bound regime**, meaning additional speculative tree nodes or concurrent decode users incur near-zero incremental wall-clock latency (until reaching $M^*$ or suffering alignment steps).

### Table 2.1 — Canonical Hardware Specifications & Ridge Points

| ID | Device Class | Driver-Visible / Safe Usable (GiB) | BW (GB/s) | BF16 / FP16 / FP8 / INT8 / INT4 (dense TFLOPS/TOPS) | PCIe / DMA (GB/s) | Host RAM (GiB) | Canonical CU/hr* | Align `(M, K, N)` | Ridge $I^*$ `(BF16 / FP8 / INT4)` | Ridge $M^*$ at W4 ($b_w=0.5$) |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | :--- | :--- | ---: |
| `v6e1` | Google TPU v6e-1 (Trillium) | `31.24 / 29.5` | 1,638 | `918 / 918 / 918‡ / 1,836 / 3,672‡` | 27.7 (pinned) | 172.0 | 7.1 | `(8,128,128)` | `560.4 / 560.4 / 1,120.9‡` | `140` (BF16) · `280` (W4A8‡) |
| `v5e1` | Google TPU v5e-1 | `15.75 / 14.5` | 819 | `197 / 197 / 0 / 393 / 393` | 14.0 | 47.0 | 3.43 | `(8,128,128)` | `240.5 / — / 479.9 (i8)` | `60` (BF16) · `119` (INT8) |
| `h100` | NVIDIA H100 SXM 80GB (Hopper) | `74.50 / 71.0` | 3,350 | `989 / 989 / 1,979 / 1,979 / 0` | 50.0 (NVL 900) | 167.0 | 11.6 | `(16,128,128)` | `295.2 / 590.7 / —` | `73` (BF16) · `147` (FP8) |
| `a100` | NVIDIA A100 40GB (Ampere)† | `37.20 / 35.0` | 1,555 | `312 / 312 / 0 / 624 / 1,248` | 25.0 | 83.5 | 9.59 | `(16,128,128)` | `200.6 / — / 802.6` | `50` (BF16) · `200` (INT4) |
| `g4` | RTX PRO 6000 Blackwell (GCP G4) | `89.40 / 85.0` | 1,792 | `504 / 504 / 1,008 / 1,008 / 2,016 (fp4)` | 50.0 | 176.0 | 12.4 | `(16,128,128)` | `281.2 / 562.5 / 1,125.0` | `70` (BF16) · `281` (FP4) |
| `l4` | NVIDIA L4 24GB (Ada) | `22.40 / 20.5` | 300 | `121 / 121 / 242.5 / 242.5 / 0` | 24.0 | 53.0 | 2.73 | `(16,128,128)` | `403.3 / 808.3 / —` | `100` (BF16) · `202` (FP8) |
| `t4` | NVIDIA T4 16GB (Turing) | `14.80 / 13.5` | 320 | `0 / 65 / 0 / 130 / 260` | 12.5 | 12.7 | 1.2 | `(16,64,64)` | `203.1 (f16) / — / 812.5` | `50` (FP16) · `203` (INT4) |
| `rtx5090` | GeForce RTX 5090 32GB (Blackwell) | `30.50 / 29.0` | 1,792 | `209.5 / 209.5 / 838 (f16a) / 419 / 1,676 (fp4)` | 50.0 | 64.0 | 0.0 | `(16,128,128)` | `116.9 / 467.6 / 935.3` | `29` (BF16) · `233` (FP4) |
| `rtx4090` | GeForce RTX 4090 24GB (Ada) | `22.50 / 21.5` | 1,008 | `165.2 / 165.2 / 330.3 / 330.3 / 0` | 25.0 | 64.0 | 0.0 | `(16,128,128)` | `163.9 / 327.7 / —` | `40` (BF16) · `81` (FP8) |
| `rtx3090` | GeForce RTX 3090 24GB (Ampere) | `22.50 / 21.5` | 936 | `71 / 71 / 0 / 142 / 284` | 25.0 | 64.0 | 0.0 | `(16,128,128)` | `75.9 / — / 303.4` | `18` (BF16) · `75` (INT4) |
| `rocm_mi300x` | AMD Instinct MI300X 192GB (CDNA 3) | `179.00 / 170.0` | 5,300 | `1,307.4 / 1,307.4 / 2,614.9 / 2,614.9 / 0` | 50.0 (IF 896) | 256.0 | 0.0 | `(16,128,128)` | `246.7 / 493.4 / —` | `61` (BF16) · `123` (FP8) |
| `cpu` | x86_64 AVX-512 / AMX Fallback | `16.00 / 12.0` | 51.2 | `2.0 / 1.0 / 0 / 4.0 / 4.0` | 51.2 | 16.0 | 0.0 | `(1,16,16)` | `39.1 / — / 78.1` | `9` (BF16) · `19` (INT4) |

*\*Canonical CU/hr rates are locked to `scripts/hunt_apex.py` baselines for zero drift across `autopilot.py`, `roofline_planner.py`, and `hunt_apex.py`. `v6e1`, `v5e1`, `a100` (80GB: 13.1) and `l4` are what Colab billed on one account in December 2026 ([09-colab-hunting.md](09-colab-hunting.md)); `h100`, `g4` and `t4` are estimates. Community reports from 2025–2026 were lower (`v6e1` 3.7–4.8).*  
*†`a100_80` SXM4 variant: `74.5 / 71.0 GiB` driver-visible/safe usable, `2,039 GB/s` HBM2e, BF16 ridge `153.0`, INT8 `306.0`, INT4 `612.1`. On `g4` (RTX PRO 6000 Blackwell), `scripts/hunt_apex.py` stores `bf16_tflops=1000.0` (matching dense FP8 / 2:4-sparse BF16 spec); this architecture standardizes on **dense BF16 = 504 TFLOPS**, **dense FP8 = 1,008 TFLOPS**, **dense FP4 = 2,016 TFLOPS**. On `rtx5090`, dense FP8 is `419` (FP32-acc) / `838` (FP16-acc).*  
*‡Google Cloud's official TPU `v6e` (Trillium) datasheet specifies **918 TFLOPS BF16 / 1,836 TOPS INT8** (no native double-rate FP8 MXU; matching `src/trill/config.py:88`, `peak_fp8_tflops = 918.0`). Exact raw single-pass `i4×i4` peak is `918 × 4 = 3,672 TOPS` (matching `src/trill/backends/hardware.py`; often rounded to `3,680` in slides — `2,241.8 OP/B` ridge, `M* = 560`), whereas TrillEngine's bit-exact W4A8 dual-`int4` decomposition (`[x_hi; x_lo]`) doubles the activation rows and therefore runs at an effective **1,836 TOPS** (`1,120.9 OP/B` ridge, `M*_W4A8 = 280`).*

> **Crucial Architectural Insight:** TPU `v6e-1` has the **highest arithmetic ridge point in the entire table** ($I^*_{\text{BF16}} = 560.4$, $I^*_{\text{W4A8 eff}} = 1,120.9$ ops/byte; raw `i4×i4` peak $2,241.8$). Because its MXUs are massively over-provisioned relative to its `1,638 GB/s` HBM bandwidth, **speculative decoding trees ($M=16\text{–}32+$), chunked prefill co-scheduling, and high-batch decode (`B=128–512`) are disproportionately MORE rewarding on TPU `v6e-1` than on bandwidth-rich GPUs like `rtx5090` ($I^*_{\text{BF16}} = 116.9$)!**

### 2.1 Execution Latency & Dispatch Policy (`src/trill/backends/`)
The analytical roofline compiler models step latency for any `WorkloadSpec` as:
$$T_{\text{step}}(M, q) = \max\!\left(\frac{B_{\text{bytes}}(M_{\text{pad}}, q)}{\eta_{\text{bw}} \cdot \mathrm{BW}}, \; \frac{F_{\text{flops}}(M_{\text{pad}}, q)}{\eta_{\text{comp}} \cdot P_q}\right) + T_{\text{dma}}(\text{miss\_rate}) + T_{\text{launch}},$$
where $\eta_{\text{bw}} \in (0, 1]$ and $\eta_{\text{comp}} \in (0, 1]$ capture empirical hardware efficiency (e.g., **`[MEASURED]` `0.63–0.81`** HBM MBU on TPU `v6e-1`!).

| Target Class | Preferred Matmul Kernel | Attention Kernel | KV Cache Format | Tiering / Offload |
| :--- | :--- | :--- | :--- | :--- |
| `v6e1` | `W4A8` Hadamard `ragged_dot(i4, i4 -> i32)` (`[-119,+119]` guard); small matrices fused BF16 | Pallas RPA v3 (`seq_on_lane`) | `polar_int3` / `int4_wh` / `qjl_int4_1bit` | `pinned_host` 4-bit nibbles (`27.7 GB/s`) |
| `v5e1` | `W8A8` INT8 MXU / `W4A16` | Pallas RPA v3 | `polar_int3` / `int4_wh` | `pinned_host` (`14.0 GB/s`) |
| `h100`, `rocm_mi300x` | FP8 E4M3 (block-128 / per-tensor) or W4A16 | FlashAttention-2/3 (`tiled_flash_sdpa` / Triton) | `fp8_wh` / `polar_int3` / `qjl_int2_1bit` | NVLink / IF / PCIe Gen5 (`50 GB/s`) |
| `g4`, `rtx5090` | FP4/NVFP4 or FP8 E4M3 / W4A16 | FlashAttention-2/3 | `polar_int3` / `qjl_int2_1bit` | PCIe Gen5 (`50 GB/s`) |
| `l4`, `rtx4090` | FP8 E4M3 or W4A16 Marlin | `tiled_flash_sdpa` / Triton | `polar_int3` / `int4_wh` | PCIe Gen4 (`24–25 GB/s`) |
| `a100`, `rtx3090`, `t4` | W4A16 Marlin (INT4→FP16/BF16) / INT8 | `tiled_flash_sdpa` | `polar_int3` / `qjl_int2_1bit` | PCIe Gen3/4 (`12.5–25 GB/s`) |
| `cpu` | BF16 / FP32 / W4A16 reference | `tiled_flash_sdpa` (pure JAX) | `int4_wh` / `polar_int3` | System RAM |

Multi-chip scaling uses `MultiChipMeshPlan` to partition `(dp, fsdp, tp, ep)` across TPU slices (ICI) and multi-GPU nodes (NVLink / Infinity Fabric) — defaulting to TP for latency-bound `B=1` decode and EP+FSDP for high-batch MoE serving/training.

---

## 3. TurboQuant-WH: Sub-Byte Rotated KV Cache & Unbiased QJL Estimator

*Module:* `src/trill/memory/turbo_kv.py`  
*Literature Grounding:* **TurboQuant** (Zandieh, Daliri, Hadian, Mirrokni — Google Research, ICLR 2026), **PolarQuant** (Han et al., 2025), **QJL** (Zandieh et al., 2024), **QuaRot / SpinQuant** (Ashkboos et al., 2024; Liu et al., 2024).

### 3.1 Why Standard Sub-Byte KV Quantization Fails
1. **Channel Outliers:** Transformer keys exhibit extreme per-channel outlier spikes ($10\times\text{–}50\times$ RMS), destroying dynamic range under per-token uniform 3–4 bit quantization.
2. **Metadata Bloat:** Per-group FP16 scale + zero-point metadata (`g=32`) adds $32/32 = 1.0\text{ bit/element}$ — inflating nominal 3-bit storage to `4.0 b/el` (`+33%` overhead!).
3. **Attention-Logit Shrinkage Bias:** MSE-optimal quantizers shrink inner products systematically ($\mathbb{E}[\langle q, \hat{k}\rangle] < \langle q, k\rangle$), distorting softmax sharpness on long-context needle-in-a-haystack retrieval.

### 3.2 Stage 0: Orthogonal Randomized Walsh-Hadamard Pre-Rotation
For any key/value vector $x \in \mathbb{R}^D$, zero-pad to $D_p = 2^{\lceil \log_2 D \rceil}$ and apply a fixed Rademacher sign vector $\sigma \in \{-1, +1\}^{D_p}$ followed by the normalized Sylvester Walsh-Hadamard Transform:
$$T(x) = \frac{1}{\sqrt{D_p}} H_{D_p} \bigl(\sigma \odot x_{\text{pad}}\bigr), \qquad T^{-1}(y) = \Bigl(\sigma \odot \frac{1}{\sqrt{D_p}} H_{D_p} y\Bigr)_{[:D]}.$$

**Properties:**
- **Exact Isometry:** $H_{D_p}^T H_{D_p} = D_p I$ and $\operatorname{diag}(\sigma)^2 = I \implies T^T T = I_{D_p}$. Thus inner products and $\ell_2$ norms are preserved identically: $\langle T(q), T(k) \rangle = \langle q, k \rangle$ and $\|T(k)\|_2 = \|k\|_2$.
- **Fast Complexity:** Recursive butterfly computes $T(x)$ in $O(D_p \log_2 D_p)$ additions/subtractions with **zero matrix-multiply weight storage** (and exact relative reconstruction error $\|T^{-1}(T(x)) - x\|_2 / \|x\|_2 < 10^{-5}$ in FP32).
- **Coordinate Concentration (Sub-Gaussianity):** By Hoeffding's inequality over the random signs $\sigma$, every coordinate $u_j = T(x / \|x\|_2)_j$ of a unit vector concentrates around zero with marginal density converging to:
  $$u_j \sim \mathrm{Beta}\!\left(\frac{D_p - 1}{2}, \frac{D_p - 1}{2}\right) \text{ on } [-1, 1] \;\xrightarrow{\;D_p \to \infty\;}\; \mathcal{N}\!\left(0, \frac{1}{D_p}\right).$$
  Because the coordinate distribution is **data-oblivious and analytically known**, optimal Lloyd-Max / Beta-CDF quantization codebooks require **zero calibration data** and **zero per-group scale/zero-point metadata**!

### 3.3 Stage 1 (MSE-Optimal) & Distortion Bound
In `polar_int3` / `polar_int4`, store the radial norm $\rho = \|x\|_2 \in \mathrm{FP16}$ once per `(token, head)` and quantize the rotated unit coordinates $u = T(x)/\rho$ using the optimal $b$-bit scalar Lloyd-Max codebook for $\mathcal{N}(0, 1/D_p)$ (or analytic Beta-CDF).

> **Theorem 3.1 (Panter-Dite High-Rate Distortion Bound for Rotated Vectors).**  
> For any unit vector $u \in \mathbb{S}^{D_p - 1}$ preconditioned by random orthogonal rotation $T$ and quantized coordinate-wise with an optimal $b$-bit Lloyd-Max scalar quantizer, the expected relative MSE obeys:
> $$\frac{\mathbb{E}[\|x - \hat{x}\|_2^2]}{\|x\|_2^2} \le \frac{\pi \sqrt{3}}{2} \, 4^{-b} \approx 2.7207 \cdot 4^{-b}.$$
> Specifically: $b=2 \Rightarrow \le 0.170$ (exact Gaussian LM: $0.1175$); $b=3 \Rightarrow \le 0.0425$ (exact: $0.0345$); $b=4 \Rightarrow \le 0.0106$ (exact: $0.0095$).

### 3.4 Stage 2: Exact Unbiased 1-Bit QJL Residual Estimator
Let $r = k - \hat{k}_{\text{base}} \in \mathbb{R}^{D_p}$ be the Stage-1 residual vector. Draw a fixed random matrix $S \in \mathbb{R}^{m \times D_p}$ with i.i.d. entries $S_{ij} \sim \mathcal{N}(0, 1)$. Store only the 1-bit sign sketch $z = \operatorname{sign}(S r) \in \{-1, +1\}^m$ and the scalar residual norm $\|r\|_2 \in \mathrm{FP16}$.

> **Theorem 3.2 (Unbiasedness & Variance of QJL Residual Correction).**  
> Define:
> $$\hat{\Delta}(q, r) = \frac{\sqrt{\pi / 2}}{m} \|r\|_2 \langle S q, z \rangle, \qquad \hat{s}(q, k) = \langle q, \hat{k}_{\text{base}} \rangle + \hat{\Delta}(q, r).$$
> Then:
> 1. **Exact Unbiasedness:** $\mathbb{E}_{S}[\hat{s}(q, k)] = \langle q, k \rangle$ identically for every $q, k \in \mathbb{R}^{D_p}$.
> 2. **Exact Variance:**
>    $$\operatorname{Var}_{S}\bigl(\hat{\Delta}(q, r)\bigr) = \frac{1}{m}\left(\frac{\pi}{2} \|q\|_2^2 \|r\|_2^2 - \langle q, r \rangle^2\right) \le \frac{\pi}{2 m} \|q\|_2^2 \|r\|_2^2.$$
> 3. **Two-Stage TurboQuant Combined Error ($b_{\text{base}} = b - 1$ + 1-bit QJL, $m = D_p$):**
>    $$\mathbb{E}\bigl[(\hat{s}(q, k) - \langle q, k \rangle)^2\bigr] \le \frac{\sqrt{3}\pi^2}{D_p} \, 4^{-b} \, \|q\|_2^2 \|k\|_2^2 \approx \frac{17.095}{D_p} \, 4^{-b} \, \|q\|_2^2 \|k\|_2^2.$$

*Proof.* Decompose $q = \frac{\langle q, r \rangle}{\|r\|_2^2} r + q_\perp$ with $q_\perp \perp r$ (when $r = 0$, $\hat{\Delta} = 0$ trivially). Let $s_j \sim \mathcal{N}(0, I_{D_p})$ be the $j$-th row of $S$. By rotational invariance of the isotropic Gaussian, $\langle s_j, r \rangle$ and $\langle s_j, q_\perp \rangle$ are independent zero-mean Gaussians, so $\mathbb{E}[\operatorname{sign}(\langle s_j, r \rangle)\langle s_j, q_\perp \rangle] = 0$. For the parallel term, $\operatorname{sign}(g) g = |g|$ and $\mathbb{E}[|g|] = \sqrt{2/\pi} \, \sigma_g$ for $g \sim \mathcal{N}(0, \sigma_g^2)$, yielding:
$$\mathbb{E}[\operatorname{sign}(\langle s_j, r \rangle)\langle s_j, q \rangle] = \frac{\langle q, r \rangle}{\|r\|_2^2} \cdot \|r\|_2 \sqrt{\frac{2}{\pi}} = \sqrt{\frac{2}{\pi}} \frac{\langle q, r \rangle}{\|r\|_2}.$$
Multiplying by $\sqrt{\pi/2}\,\|r\|_2$ gives $\mathbb{E}[Z_j] = \langle q, r \rangle$, proving unbiasedness. Next, since $\operatorname{sign}(\langle s_j, r \rangle)^2 = 1$ almost surely, $\mathbb{E}[Z_j^2] = \frac{\pi}{2}\|r\|_2^2 \mathbb{E}[\langle s_j, q \rangle^2] = \frac{\pi}{2}\|r\|_2^2\|q\|_2^2$. Independence across $j = 1,\dots,m$ gives $\operatorname{Var}(\frac{1}{m}\sum_j Z_j) = \frac{1}{m}(\frac{\pi}{2}\|q\|_2^2\|r\|_2^2 - \langle q, r\rangle^2)$. Substituting Theorem 3.1 at $b-1$ bits ($\mathbb{E}[\|r\|_2^2] \le \frac{\pi\sqrt{3}}{2} 4^{-(b-1)}\|k\|_2^2 = 2\pi\sqrt{3}\cdot 4^{-b}\|k\|_2^2$) with $m = D_p$ yields $\frac{\pi}{2D_p} \cdot 2\pi\sqrt{3} \cdot 4^{-b}\|q\|_2^2\|k\|_2^2 = \frac{\sqrt{3}\pi^2}{D_p} 4^{-b}\|q\|_2^2\|k\|_2^2$. **Q.E.D.**

> **Honest Bit-Accounting Standard:** Unlike papers that hide metadata overhead, Table 3.1 reports **exact total bits/element including FP16 scales/norms** at $D = 128$ (`16 bits/head = 0.125 b/el` per scalar FP16 value).

### Table 3.1 — Exact TurboQuant-WH Bit Accounting & `[MODELLED]` Max-Context Capacity ($D = 128$)

| Mode | Payload + Metadata ($D=128$) | Total `b/el` | Exact Ratio vs BF16 | Inner-Product Bias | Qwen3/Llama 8B (`32L, n_kv=8`) `v6e1` 20 GiB KV `[MODELLED]` | 30B GQA-2 (`40L, n_kv=2`) `v6e1` 12.5 GiB KV `[MODELLED]` | Dense 70B (`80L, n_kv=8`) `G4` 50 GiB KV `[MODELLED]` |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| `bf16` (baseline) | 16.0 | `16.000` | `1.00×` | 0 | 163,840 | 327,680 | 163,840 |
| `fp8_wh` | 8.0 + 1×FP16 scale (`0.125`) | `8.125`* | `1.97×` | Small | 322,638 | 645,277 | 322,638 |
| `qjl_int4_1bit` (demoted†) | 4.0 + 1.0 QJL + 2×FP16 (`0.25`) | `5.250` | `3.05×` | **Exact 0** | 499,321 | 998,643 | 499,321 |
| `qjl_int3_1bit` | 3.0 + 1.0 QJL + 2×FP16 (`0.25`) | `4.250` | `3.76×` | **Exact 0** | 616,809 | 1,233,618 | 616,809 |
| `int4_wh` / `polar_int4` | 4.0 + 1×FP16 (`0.125`) | `4.125` | `3.88×` | Small | 635,500 | 1,271,001 | 635,500 |
| `qjl_int2_1bit` (QJL sweet spot†) | 2.0 + 1.0 QJL + 2×FP16 (`0.25`) | `3.250` | `4.92×` | **Exact 0** | 806,596 | 1,613,193 | 806,596 |
| **`int3_wh` / `polar_int3`** | **3.0 + 1×FP16 (`0.125`)** | **`3.125`** | **`5.12×`** | Small | **838,860 (819K)** | **1,677,721 (1.60M)** | **838,860 (819K)** |

*`[MEASURED]` offline synthetic verification (`D=128`, 25-sigma outliers, JAX 0.12.1 CPU, #29): `fp8_wh` cos `0.99968`, `int4_wh` cos `0.99584`, `int3_wh` (`3.125 b/el`, `5.12×`) cos `0.99103`, `int2_wh` (`2.125 b/el`, `7.53×`) cos `0.98300`, `polar_int4` cos `0.98726`, `polar_int3_5` (`3.625 b/el`, `4.41×`) cos `0.97953`, `polar_int3` cos `0.93575`; GQA+causal attention cos vs FP32 ref (`8×`/`6×` K/V outliers): `fp8_wh >0.999`, `int4_wh >0.990`, `qjl_int4_1bit+int4_wh = 0.98699`, `polar_int4 >0.980`, `int3_wh = 0.96509`.*

*†**Candid Empirical Verdict on QJL (`[MEASURED]` `#37`, `d=128`, 1024 pure Gaussian vectors, aligned `q = k`):** Theorem 3.2 predicts an exact $2\pi\times$ variance overhead for 1-bit QJL vs pure MSE quantization at the same bit budget. Empirically:
- **`int4_wh` (`4.125 b/el`, `3.88×`)** bias `-0.8370%`, RMSE `1.6252%`, GQA attn cos **`0.99006`** vs `qjl_int4_1bit` (`5.250 b/el`, `3.05×`, `+27%` bytes) bias `+0.0049%`, RMSE `1.0854%`, GQA attn cos **`0.98699`** — **`qjl_int4_1bit` is NOT recommended for general 4-bit GQA attention!**
- **`int3_wh` (`3.125 b/el`, `5.12×`)** bias `-3.2967%`, RMSE `4.1524%` vs `qjl_int3_1bit` (`4.250 b/el`, `3.76×`) bias `-0.0233%`, RMSE `1.9633%`.
- **`int2_wh` (`2.125 b/el`, `7.53×`)** bias `-11.4771%`, RMSE `11.9549%` vs **`qjl_int2_1bit` (`3.250 b/el`, `4.92×`)** bias **`-0.0441%` (`260×` lower!)**, RMSE **`3.4968%`** — **genuine Pareto winner**, beating `int3_wh` (`3.125 b/el`) in BOTH bias (`75×` lower) and aligned RMSE (`3.50%` vs `4.15%`)!*

*\*Single-byte FP8 per-tensor scale amortizes to `8.0625 b/el` (`1.98×`) across K/V or `8.125 b/el` (`1.97×`) per-vector FP16 scale. `[MODELLED]` capacity extrapolations: on `MI300X` (170 GiB safe usable; ~131 GiB KV headroom after 70B INT4 + overhead), Dense 70B `polar_int3` reaches **2.20M tokens**; on `T4` (13.5 GiB safe usable; ~8.0 GiB KV headroom after 8B INT4 + overhead), 8B `polar_int3` reaches **335K tokens**.*

### 3.5 Unified `TurboPagedKVCache` Architecture
`TurboPagedKVCache` pairs quantized rotated KV pages with:
1. **Content-Addressed Merkle/Radix Block Sharing:** Reuses `hash_block` / `NONE_HASH` semantics from `src/trill/memory/kv_pool.py` so identical system prompts, multi-turn prefixes, and GRPO sibling rollouts share **one physical compressed page** with refcounted copy-on-write safety.
2. **Two-Tier HBM/VRAM ↔ Host RAM LRU Eviction:** Cold zero-ref pages spill seamlessly to host RAM and prefetch on hit, bounding peak device memory without dropping long-context sessions.

---

## 4. Hardware-Roofline Adaptive Speculative Tree Engine

*Module:* `src/trill/runtime/adaptive_spec.py`  
*Literature Grounding:* **EAGLE-3** (Li et al., 2025 — multi-layer feature fusion + training-time testing), **DFlash / DDTree** (2025–2026 — single-pass parallel block diffusion + ancestor-only tree verification), **GTO** (Group Tree Optimization, 2025), and TrillEngine's live Astra Tree breakthrough (**`[MEASURED]` `+36.0%`** Math on Muse Glimmer 1.5, `M=32`!).

### 4.1 Unified Drafter Protocol & $O(n)$ Suffix Automaton
Every drafter implements one `SpecDrafter` interface producing candidate trees / distributions:
- **`SuffixAutomatonDrafter`:** True **online $O(n)$ Dawg/Suffix Automaton** maintaining suffix links and endpos transitions in amortized $O(1)$ per appended token — instantly predicts arbitrarily long exact repetitions in code refactoring, JSON schemas, math derivations, and RLVR reasoning traces at **zero neural FLOPs**.
- **`NGramDrafter`:** Lightweight recency-biased fallback for ultra-short matches.
- **`MTPDrafter`:** Hooks native multi-token-prediction heads (e.g., Qwen4 4-stream `per_stream_4x` MTP achieving **`[MEASURED]` `91.7%`** 1-step acceptance, Mistral 5 `MTP-1`).
- **`DFlashDrafterAdapter`:** Hooks parallel block-diffusion drafters (`block_size = 8..16`, **`[MEASURED]` `1.41 ms`** draft on Qwen4 `v6e-1`).
- **`DraftModelAdapter`:** Small autoregressive external draft model.
- **`HybridEnsembleDrafter`:** Fuses zero-cost suffix automaton hits with neural draft probabilities, prioritizing high-confidence deterministic continuations before spending tree nodes on uncertain branches.

### 4.2 Exact Fractional Objective & Matroid/Prefix-Closed Optimality Theorem
Let a candidate draft lattice $\mathcal{C}$ be rooted at $r$ with maximum depth $D_{\max}$. Each candidate node $u \in \mathcal{C} \setminus \{r\}$ has conditional acceptance probability $\alpha_u(H_d) \in [0, 1]$ modulated by live token entropy $H_d = -\sum_v q_v \log q_v$:
$$\alpha_u(H_d) = \operatorname{clip}\!\left(\hat{\alpha}_u \cdot \exp\bigl(-\gamma \max(0, H_d - H_0)\bigr), \; 0, \; 1\right),$$
and cumulative path survival weight:
$$w(u) = \prod_{e \in \mathrm{path}(r \to u)} \alpha_e(H_d).$$

We seek the connected, prefix-closed rooted tree $T \subseteq \mathcal{C}$ maximizing **expected emitted tokens per second**:
$$\max_{D \in \{1,\dots,D_{\max}\}} \; \max_{\substack{T \ni r \text{ prefix-closed} \\ |T| \le M \le M_{\max},\; \mathrm{depth}(T) \le D}} \; \frac{\mathbb{E}[L(T)]}{T_{\text{draft}}(D) + T_{\text{verify}}(M_{\text{pad}})}, \qquad \mathbb{E}[L(T)] = 1 + \sum_{u \in T \setminus \{r\}} w(u),$$
where $M_{\text{pad}} = \operatorname{align}(M, m_{\text{pad}})$ (`m_pad = 8` on TPUs, `16` on Tensor Core GPUs, `1` on CPU).

> **Theorem 4.1 (Global Optimality of Top-$(M-1)$ Prefix-Closed Selection).**  
> For any fixed $(D, M)$ with $\alpha_e \in [0, 1]$ and mutually exclusive sibling acceptance events along any verified path, let $T^*(D, M)$ consist of $r$ plus the top-$(M-1)$ nodes of $\mathcal{C}_{\le D} \setminus \{r\}$ ranked by descending $w(u)$ (breaking ties by smaller depth). Then:
> 1. $T^*(D, M)$ is **automatically connected and prefix-closed**, and
> 2. $T^*(D, M)$ **globally maximizes $\mathbb{E}[L(T)]$** over all feasible prefix-closed trees of size $\le M$ and depth $\le D$.

*Proof.* Because $0 \le \alpha_u \le 1$, every child satisfies $w(u) = w(\mathrm{pa}(u))\,\alpha_u \le w(\mathrm{pa}(u))$. If $u \in T^*(D, M)$ and $u \neq r$, then either $w(\mathrm{pa}(u)) > w(u)$ or $w(\mathrm{pa}(u)) = w(u)$ with $\mathrm{depth}(\mathrm{pa}(u)) = \mathrm{depth}(u) - 1 < \mathrm{depth}(u)$. Under `(−w(u), depth(u))` ordering, $\mathrm{pa}(u)$ strictly precedes $u$ and must lie in $T^*(D, M)$. By induction, the entire root-to-$u$ path is contained in $T^*(D, M)$. Since any feasible tree $T$ with $|T| \le M$ contains at most $M-1$ non-root nodes from $\mathcal{C}_{\le D}$, its sum $\sum_{u \in T\setminus\{r\}} w(u)$ cannot exceed the sum of the globally largest $M-1$ values. **Q.E.D.**

**Outer Optimization & Complexity:** Enumerating the discrete grid $D \in \{1,\dots,D_{\max}\}$ and $M \in \{m_{\text{pad}}, 2m_{\text{pad}}, \dots, M_{\max}\}$ finds the **exact global optimum** in $O(|\mathcal{C}| \log |\mathcal{C}|)$ (heap) or $O(|\mathcal{C}|)$ vectorized `lax.top_k` per $(D, M)$ slice on accelerator — zero dynamic Python loops during steady-state inference!

### 4.3 Qualitative Hardware & Entropy Adaptation Regimes **`[MODELLED]`**

| Hardware Profile | Ridge $M^*$ (W4) | Low Entropy ($H_d < 0.3$, JSON/Code) | Medium Entropy ($H_d \approx 1.0$, Math) | High Entropy ($H_d > 2.5$, Creative) |
| :--- | ---: | :--- | :--- | :--- |
| TPU `v6e1` (`m_pad=8`) | `280` (W4A8 eff.) | Deep + wide (`D=8–16, M=24–32+`) | Balanced wide tree (`D=6–8, M=16–32`) | Shallow/lean (`D=1–2, M=8`) or auto-pause |
| GPU `h100` (`m_pad=16`) | `147` (FP8) | Deep chain/tree (`D=8, M=16–32`) | Moderate tree (`D=4–6, M=16`) | Plain decode (`M=1`) |
| GPU `l4` / `t4` (`m_pad=16`) | `100` / `203` | Tight chain (`D=4–8, M=8–16`) | Lean tree (`D=2–4, M=16`) | Plain decode (`M=1`) |
| `rtx5090` (`m_pad=16`) | `29` (BF16) | Short chain (`D=4–6, M=8–16`) | Shallow (`D=2–3, M=8–16`) | Plain decode (`M=1`) |

### 4.4 Lossless Verification (Zero KL Divergence)
At each tree node $u$ with target distribution $p(\cdot \mid \text{path}(u))$ and draft proposal $q(\cdot \mid \text{path}(u))$, verification walks sequentially down the accepted branch using standard rejection sampling with acceptance probability $\min(1, p(y)/q(y))$; upon first rejection at $u$, sample the replacement token from the normalized residual distribution:
$$q'(y) = \frac{\max(0, \, p(y) - q(y))}{\sum_{y'} \max(0, \, p(y') - q(y'))}.$$
Summing accepted and residual branches yields $\mathbb{P}(Y = y) = q(y)\min(1, \frac{p(y)}{q(y)}) + \bigl(1 - \sum_{y'}\min(p(y'), q(y'))\bigr) q'(y) = \min(p(y), q(y)) + [p(y) - q(y)]_+ = p(y)$ identically — **$\mathrm{KL}(p_{\text{spec}} \,\|\, p) = 0$ mathematically**, enabling lossless acceleration of **both serving and RLVR training rollouts**.

---

## 5. Chunked Prefill & Continuous Batching Scheduler v2

*Module:* `src/trill/runtime/chunked_scheduler.py`

Long-context serving (128K–1M+ tokens) collapses naive continuous batchers: one 100K-token prefill request monopolizes the accelerator for hundreds of milliseconds to seconds, producing catastrophic **inter-token latency (ITL) spikes** for active decode users.

`ChunkedSchedulerV2` enforces four invariants per step:
1. **Strict Decode Reservation:** Given static step token budget $B_{\max}$ and reservation $B_{\text{dec}} \le B_{\max}$, active decode rows (including speculative verification windows) always receive first claim on up to $\min(N_{\text{dec\_tokens}}, B_{\max})$ tokens; remaining budget $B_{\text{pref}} = B_{\max} - N_{\text{dec\_tokens}}$ slices incoming prefills into exact chunks. Decode starvation is **impossible by construction** (bounded p99 ITL jitter!).
2. **Priority Tiers with Starvation-Free Aging:** Requests carry effective priority:
   $$\pi_{\text{eff}}(r, t) = \pi_{\text{base}}(r) + \lambda_{\text{age}} \cdot \max\bigl(0, \, t - t_{\text{enqueue}}(r)\bigr),$$
   guaranteeing interactive/low-TTFT requests jump ahead of background/RL-rollout batches without starving long-running batch jobs.
3. **Merkle Prefix-Affinity Co-Scheduling:** Waiting requests are grouped by shared prefix block hash (`hash_block`) so sibling prompts execute in the same step window — maximizing `TurboPagedKVCache` hit rates and avoiding thrashing evictions.
4. **Static `M_pad` Bucket Alignment & Preemption:** Total packed step rows snap to the smallest static bucket $B_{\text{bucket}} \ge N_{\text{rows}}$ divisible by `m_pad` (`8` TPU / `16` GPU), delivering **zero XLA recompilation** under dynamic traffic bursts. Under memory pressure, lowest-priority requests swap compressed pages cleanly to host RAM and resume losslessly.

---

## 6. GaLore-Muon, Walsh-Hadamard QAT & Lossless Speculative RLVR

*Modules:* `src/trill/training/frontier_opt.py`, `src/trill/training/spec_rlvr.py`, `src/trill/training/roofline_planner.py`  
*Literature Grounding:* **Muon** (Jordan, 2024; Moonlight/Kimi, 2025), **GaLore** (Zhao et al., ICML 2024), **Quartet / Quartet II** (2025–2026), **QAD** (NVIDIA, 2025), **SPEC-RL / EfficientRollout / NeMo-RL Speculative Rollouts** (2025–2026), **GRPO / Dr.GRPO / DAPO** (2024–2025).

### 6.1 GaLore-Muon: Low-Rank Subspace Orthogonalized Momentum
For any 2D linear weight matrix $W \in \mathbb{R}^{m \times n}$ (transpose internally if $m > n$ so $m \le n$), 1D parameters/embeddings/norms/routers route to AdamW fallback. Every `update_proj_gap` ($K_{\text{gap}}$) steps, compute a rank-$r$ left orthonormal basis $P_t \in \mathbb{R}^{m \times r}$ ($P_t^T P_t = I_r$) via truncated SVD or randomized subspace iteration on $G_t$. On every step:
1. **Project into compact subspace:** $R_t = P_t^T G_t \in \mathbb{R}^{r \times n}$.
2. **Subspace momentum:** $B_t = \beta B_{t-1} + R_t \in \mathbb{R}^{r \times n}$ (Nesterov: $U_t = R_t + \beta B_t$, else $B_t$).
3. **Quintic Newton-Schulz-5 orthogonalization inside $(r, n)$:** Normalize $X_0 = U_t / (\|U_t\|_F + \epsilon)$, iterate $X_{k+1} = a X_k + (b G_k + c G_k^2) X_k$ with $G_k = X_k X_k^T$ and $(a, b, c) = (3.4445, -4.7750, 2.0315)$ for $k=0,\dots,4$ (zero SVD during inner steps, pure BF16/FP32 MXU matmuls!).
4. **Isometric lifting & exact RMS-matched update:**
   $$W_{t+1} = W_t (1 - \eta_t \lambda) - \eta_t \cdot s(m, n, r) \cdot \bigl(P_t X_5\bigr), \qquad s(m, n, r) = 0.2\sqrt{\frac{mn}{r}}.$$
   Because $P_t X_5$ has $r$ unit singular values spread across $mn$ weight entries, $\mathrm{RMS}(P_t X_5) = \sqrt{r / (mn)}$, so $s(m, n, r) = 0.2\sqrt{mn/r}$ preserves $\mathrm{RMS}(\Delta W) \approx 0.2$ and reduces identically to Moonlight/Kimi Muon's $0.2\sqrt{n} = 0.2\sqrt{\max(m,n)}$ at full rank $r = m$. When $P$ refreshes every $K_{\text{gap}}$ steps, compact momentum re-aligns via the tiny $(r \times r)$ Procrustes projection $B \leftarrow (P_{\text{new}}^T P_{\text{old}}) B$.

> **Theorem 6.1 (Isometric Spectral Preservation & Memory Compression of GaLore-Muon).**  
> Since $P_t^T P_t = I_r$, if $X_5 = Q \Sigma V^T$ is the thin SVD of the orthogonalized subspace update, then $(P_t X_5) = (P_t Q) \Sigma V^T$ has $(P_t Q)^T(P_t Q) = I_r$, so **all $r$ nonzero singular values of the lifted update $P_t X_5$ equal those of $X_5$ identically** (spectral flattening is preserved without distortion!). Moreover, FP32 optimizer state memory per 2D matrix drops from $8mn$ B (AdamW) or $4mn$ B (full Muon) to $4r(m + n)$ B (**projector $P$ + compact momentum $B$ included**):
> $$\text{Savings vs AdamW} = \frac{2mn}{r(m+n)}, \qquad \text{Savings vs Muon} = \frac{mn}{r(m+n)}.$$
> For example, at $r = m/8$: a **square** matrix ($m = n$) achieves exactly **$8.00\times$ vs AdamW / $4.00\times$ vs Muon** (since $4r(2m) = mn$), while a **wide $n = 4m$ FFN** matrix achieves **$12.80\times$ vs AdamW / $6.40\times$ vs Muon**.

| Matrix Shape $(m, n)$ | Rank $r$ | AdamW FP32 State `[MODELLED]` | Full Muon FP32 State `[MODELLED]` | GaLore-Muon FP32 State `[MODELLED]` | Ratio vs AdamW | Ratio vs Muon |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096 × 4096` (attn) | `512` | `128.0 MiB` | `64.0 MiB` | `16.0 MiB` | **`8.00×`** | **`4.00×`** |
| `4096 × 4096` (attn) | `256` | `128.0 MiB` | `64.0 MiB` | `8.0 MiB` | **`16.00×`** | **`8.00×`** |
| `4096 × 14336` (SwiGLU FFN) | `256` | `448.0 MiB` | `224.0 MiB` | `18.0 MiB` | **`24.89×`** | **`12.44×`** |

*Note on Subspace FLOPs:* Computing $G_k = X_k X_k^T$ in $(r, n)$ costs $O(r^2 n)$ instead of $O(m^2 n)$ — **$(m/r)^2 = 64\times\text{–}256\times$ fewer Newton-Schulz FLOPs**!

### 6.2 Walsh-Hadamard INT4 & FP8 E4M3 Quantization-Aware Training (QAT)
To train weights that deploy **losslessly** into TrillEngine's fastest W4A8 and FP8 kernels:
- **`hadamard_int4_qat_linear`:** Rotates both $x$ and $W$ via normalized FWHT, applies symmetric fake-quantization with **exact TPU `[-119, +119]` activation clip** (never `120`!) and INT4 weight quantization `[-7, +7]` (or asymmetric `[-8, +7]`), and passes gradients via the Straight-Through Estimator (STE):
  $$\hat{u} = u + \operatorname{stop\_grad}\bigl(Q(u) - u\bigr), \qquad \frac{\partial \hat{u}}{\partial u} = \mathbf{1}[|u| \le c_{\max}].$$
- **`fp8_e4m3_qat_linear`:** Clamps scaled tensors to finite E4M3 range `[-448.0, +448.0]` (round-tripping through `float8_e4m3fn` with STE) for zero-surprise Hopper/Ada/Blackwell deployment.

### 6.3 Closed-Loop Lossless Speculative-Rollout RLVR / GRPO
In reasoning RL post-training (GRPO / Dr.GRPO / DAPO / RLOO), autoregressive CoT rollout generation consumes **$f_{\text{roll}} \approx 65\%\text{–}75\%$** of total wall-clock step time. `SpeculativeRLVREngine` eliminates this bottleneck **with zero off-policy drift**:
1. **`ZeroCopyAdapterSync`:** Frozen base model weights remain resident once in HBM/VRAM, shared between learner and rollout engine. After every policy update, only compact LoRA/DoRA adapter deltas `(A, B)` synchronize with a monotonic `policy_version` counter (microseconds vs seconds for full-weight broadcasts!).
2. **Exact On-Policy Log-Prob Parity:** Drafted sequences (via n-gram/suffix/previous-iteration trajectory reuse or lightweight drafter) are verified in parallel by the **target policy** $\pi_{\theta_{\text{old}}}$. Exact token log-probabilities $\log \pi_{\theta_{\text{old}}}(y_t \mid x, y_{<t})$ are extracted directly from the verified logits — guaranteeing $|\log \pi_{\text{spec}} - \log \pi_{\text{AR}}| < 10^{-4}$ (zero importance-ratio bias!).
3. **Amdahl Speedup Law `[MODELLED]`:** With rollout fraction $f_{\text{roll}}$ and speculative rollout speedup $S_{\text{spec}}$:
   $$S_{\text{RLVR}} = \frac{1}{(1 - f_{\text{roll}}) + f_{\text{roll}} / S_{\text{spec}}}.$$
   At $f_{\text{roll}} = 0.72$: $S_{\text{spec}} = 2.0\times \Rightarrow 1.56\times$; $S_{\text{spec}} = 3.0\times \Rightarrow \mathbf{1.92\times}$; $S_{\text{spec}} = 4.0\times \Rightarrow \mathbf{2.17\times}$ `[MODELLED]` end-to-end RL step speedup with **100% identical reward/KL trajectory**!

---

## 7. Colab Unit-Economy Auto-Pilot & End-to-End Surface Integration

*Modules:* `src/trill/autopilot.py`, `src/trill/cli.py`, `src/trill/server/api.py`, `scripts/hunt_apex.py`, `gui-rs/src/`

Raw `tok/s` ignores **cost** and **acquisition wait time**. Auto-Pilot evaluates every feasible target $a \in \{\text{v6e1}, \text{h100}, \text{g4}, \text{a100}, \text{l4}, \text{v5e1}, \text{t4}, \text{local/cpu}\}$ using explicit, unit-consistent equations:

1. **Instantaneous Rate Efficiency (`tok_s_per_cu`, matching `hunt_apex.py`):**
   $$\eta_{\text{rate}}(a) = \frac{\mathrm{TPS}(a)}{C_{\text{CU/hr}}(a)} \qquad \left[\frac{\text{tok/s}}{\text{CU/hr}}\right].$$
2. **Cumulative Token Yield per Compute Unit (`tokens_per_cu` / `train_tokens_per_cu`):**
   $$Y_{\text{inf}}(a) = \frac{3600 \cdot \mathrm{TPS}_{\text{inf}}(a)}{C_{\text{CU/hr}}(a)}, \qquad Y_{\text{train}}(a) = \frac{3600 \cdot \mathrm{TPS}_{\text{train}}(a)}{C_{\text{CU/hr}}(a)} \qquad \left[\frac{\text{tokens}}{\text{CU}}\right].$$
3. **Wait-Time-Adjusted Effective ROI (coupling to `hunt_apex.py` 7×24 Thompson-Sampling availability prior $p_a \in (0, 1]$):**
   $$\mathrm{ROI}_{\text{wait}}(a) = Y(a) \cdot \frac{T_{\text{job}}(a)}{T_{\text{job}}(a) + \mathbb{E}[T_{\text{wait}}(a)]}, \qquad \mathbb{E}[T_{\text{wait}}(a)] \approx \frac{1 - p_a}{\max(p_a, \epsilon)} \cdot T_{\text{probe}}.$$
4. **Hard Feasibility Gate:** Target $a$ fits on-device iff $\mathrm{Mem}_{\text{peak}}(a) \le \mathrm{Mem}_{\text{usable\_safe}}(a)$ (using `hardware.py`'s already-discounted `usable_memory_gib` directly, avoiding double-discounting); otherwise either host-offload DMA penalty is explicitly subtracted or the target is marked infeasible.

### Empirical Live `v6e-1` Unit-Economy Benchmarks — **`[MEASURED]` `tok/s`** ([06-max-tps-optimization.md](file:///C:/Users/novag/.t3/projects/local-ai/tpu-engine/docs/research/06-max-tps-optimization.md)) · **`[MODELLED]` CU Rates**

The table was computed with 4.8 CU/hr. Colab now bills 7.1 for a v6e-1, so multiply the yields per CU by 0.68.

| Model & Mode (`tpu-v6e1`) | `tok/s` **`[MEASURED]`** | `tok_s_per_cu` (@ `4.8 CU/hr`) **`[MODELLED]`** | `tokens_per_cu` (@ `4.8 CU/hr`) **`[MODELLED]`** | `tokens_per_cu` (@ `4.1 CU/hr` low obs.) **`[MODELLED]`** |
| :--- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Raw `B=1` | `119.6` | `24.92` | `89,700` | `105,015` |
| Qwen4-35B-A3B DFlash-2 JSON `B=1` | `267.5` | `55.73` | `200,625` | `234,878` |
| Qwen4-35B-A3B Batched `B=128` | `2,329.3` | `485.27` | `1,746,975` | `2,045,239` |
| Muse Glimmer 1.5 (30B) Astra Tree Math `B=1` | `521.7` | `108.69` | `391,275` | `458,078` |
| Muse Glimmer 1.5 (30B) Batched `B=512` | `8,579.4` | `1,787.38` | `6,434,550` | `7,533,132` |

*(At ~$0.10/CU, **`[MODELLED]`** unit economics imply Muse Glimmer 1.5 30B at `B=512` on a single Colab TPU `v6e-1` emits **~43.5M tokens per $1** — **~$0.023 per 1M output tokens** at the billed 7.1 CU/hr! Auto-Pilot analytical predictions for non-`v6e1` accelerators such as `h100`/`g4`/`a100`/`l4`/`t4` are **`[MODELLED]`** until live-benchmarked.)*

### Surface Integration Contract & Live Wiring Status
- **CLI (`src/trill/cli.py`):** `trill hardware` (detected profile + ridge points) and `trill auto` (ROI ranking table + config JSON/YAML via `--json`) — **ACTIVE** (control plane; planned serving hooks labeled honestly as not yet wired into `engine.py`/`turbo_serve.py`).
- **REST API (`src/trill/server/api.py`):** `GET /v1/hardware` and `POST /v1/autopilot/plan` — **ACTIVE** (control plane).
- **Apex Hunter (`scripts/hunt_apex.py`):** Optional `--auto-target`, `--workload`, `--model-params-b`, `--context-len` ROI-guided target ordering preserving 100% backward compatibility with `v1` JSONL telemetry and `test_hunter.py` — **ACTIVE**.
- **Rust GUI (`gui-rs/src/hunt.rs`, `gui-rs/src/views/hunt.rs`):** Auto-Pilot ROI badge and workload preset selector with zero compiler warnings — **ACTIVE**.
- **Live Serving Hot Path (`engine.py`, `turbo_serve.py`, `scheduler.py`, `kv_pool.py`):** **NOT YET WIRED** (owned by parallel serving-core refactor; integration entry points documented cleanly for handoff).

---

## 8. Complete Module Map & Known Limitations

| Pillar | Owned Files | Key Public Symbols |
| :--- | :--- | :--- |
| Backends & Roofline | `src/trill/backends/{hardware,roofline,gpu_kernels,dispatch,tiering}.py` | `AcceleratorProfile`, `HARDWARE_PROFILES` (14 keys incl. `a100_80`, `tpu_multichip`), `detect_hardware`, `make_multichip_profile`, `compile_execution_plan`, `estimate_roofline`, `optimal_verify_m`, `BackendDispatcher`, `decompose_w4a8_exact`, `w4a8_ragged_dot_safe`, `MultiChipMeshPlan`, `UniversalTieringPlanner`, `tiled_flash_sdpa`, `fp8_e4m3_matmul`, `w4a16_matmul` |
| Sub-Byte KV Cache | `src/trill/memory/turbo_kv.py` | `fwht`, `ifwht`, `TurboRotation`, `CompressedKVTensor`, `quantize_turbo_kv`, `dequantize_turbo_kv`, `turbo_inner_product`, `turbo_kv_attention`, `TurboPagedKVCache`, `estimate_max_context_tokens` |
| Adaptive Spec-Tree | `src/trill/runtime/adaptive_spec.py` | `SuffixAutomatonDrafter`, `HybridEnsembleDrafter`, `RooflineTreeOptimizer`, `AdaptiveSpecTreeBuilder`, `verify_spec_tree_exact` |
| Chunked Scheduler | `src/trill/runtime/chunked_scheduler.py` | `ChunkedSchedulerV2` |
| GaLore-Muon & QAT | `src/trill/training/frontier_opt.py` | `GaLoreMuon`, `GaLoreMuonConfig`, `make_galore_muon`, `galore_project_svd`, `galore_subspace_step`, `galore_muon_memory_bytes`, `fast_walsh_hadamard`, `quantize_w4a8_act_ste`, `hadamard_int4_qat_linear`, `fp8_e4m3_qat_linear`, `QATConfig` |
| Lossless Spec-RLVR | `src/trill/training/spec_rlvr.py` | `ZeroCopyAdapterSync`, `AdapterDeltaPacket`, `OnlineRewardNGramDrafter`, `SpecRLVRConfig`, `SpeculativeRLVREngine`, `generate_speculative_with_logprobs` |
| Training Planner | `src/trill/training/roofline_planner.py` | `ALL_TRAINING_TASKS`, `TrainingHardwareSpec`, `ModelRooflineSpec`, `TrainingMemoryBreakdown`, `TrainingPlan`, `resolve_hardware_spec`, `plan_training`, `compare_training_targets` |
| Unit-Economy Auto-Pilot | `src/trill/autopilot.py` | `AutoPilotRequest`, `UnitROIRecommendation`, `AutoPilotPlan`, `recommend_best_accelerator`, `build_autopilot_config` |

### Honest Tradeoffs & Future Live-Hardware Next Steps
1. **QJL Variance Constant vs Pure-MSE Bit Budget (`[MEASURED]` `#29`):** At 4-bit base, `int4_wh` (`4.125 b/el`, attn cos `>0.990`) **beats `qjl_int4_1bit` (`5.250 b/el`, attn cos `0.98699`)** in both memory and accuracy because 4-bit bias is tiny while 1-bit QJL adds $2\pi\times$ variance overhead (Theorem 3.2). Use `fp8_wh` / `int4_wh` at $\ge 4$ bits, `int3_wh` / `polar_int3` for `5.12×` compression, and reserve QJL (`qjl_int2_1bit`) strictly for the **ultra-low-bit (`<= 2-bit` base) unbiased inner-product / attention-sink regime**.
2. **Offline vs Live Kernels & Serving-Core Wiring:** Pure-JAX kernels in `gpu_kernels.py` verify mathematical correctness on CPU; CUDA/Triton source emitters are ready for live Hopper/Blackwell benchmarking without spending Colab CUs during CI. Wiring `backends`, `turbo_kv`, `adaptive_spec`, and `chunked_scheduler` into the live serving hot path (`engine.py` / `turbo_serve.py` / `scheduler.py` / `kv_pool.py`) is deferred to coordinate cleanly with the parallel serving-core refactor.
3. **Mistral 5 95B Cold-Miss Offload (`[MODELLED]`):** Upgrading pageable NumPy host pools (`[MEASURED]` `11.2 GB/s`) to packed 4-bit `pinned_host` (`[MEASURED]` `27.7 GB/s`) via `UniversalTieringPlanner` targets **`[MODELLED]` `~4.8×`** faster cold-miss DMA on diverse multi-prompt MoE workloads.
4. **Live Colab Calibration:** Live sweeps on `h100`, `g4`, `a100`, `l4`, `v5e1`, and `t4` should replace conservative `[MODELLED]` efficiency factors $\eta_{\text{bw}}, \eta_{\text{comp}}$ with empirical per-kernel telemetry (just as `v6e1` already is).

---

## 9. Verification Matrix & Final Test Gate

> **STATUS: ALL GATES PASSED — VERIFIED BY `@verifier` (`#44`, zero live Colab CU spent).**

| Verification Gate | Expected Target | Status (`[MEASURED]`) |
| :--- | :--- | :--- |
| Baseline Python test suite (`pytest tests/ -q`) | `298 passed` | **PASSED** (`298 passed, 1 pre-existing warning`) |
| Baseline Rust GUI test suite (`cargo test` in `gui-rs/`) | `55 passed, 0 warnings` | **PASSED** (`55 passed, 2 ignored, 0 warnings`) |
| Backends (`test_backends.py`) | All 14 profiles, roofline monotonicity, FP8/W4A16/W4A8/Flash-SDPA parity, Triton template, dispatch & tiering | **APPROVED** (`15 passed`, `#16`) |
| Inference (`test_inference_innovations.py`) | FWHT orthogonality `<1e-5`, TurboQuant-WH bit accounting & QJL unbiasedness + `qjl_int2_1bit` Pareto win, strict `fp8_wh >0.999` / `int4_wh >0.990` attn cos, adaptive tree optimality & zero-KL verify, chunked scheduler starvation guard | **APPROVED** (`22 passed`, `#39`) |
| Training (`test_training_innovations.py`) | GaLore-Muon memory savings & NS-5 subspace orthogonality, WH-INT4 `[-119,+119]` / FP8 STE grads, Spec-RLVR log-prob parity `<1e-4` & speedup, planner scaling | **APPROVED** (`12 passed`, `#23`) |
| Auto-Pilot Wave 1 (`test_autopilot.py`) | 12 targets, `HARDWARE_PROFILES` exact sync, exact BF16 GaLore-Muon `4r/m`, wait-amortized ROI | **APPROVED** (`11 passed`, `#19`) |
| Wave 2 Control-Plane Surfaces (`cli.py`, `api.py`, `hunt_apex.py`, `gui-rs/`) | `trill hardware` / `auto --json`, `/v1/hardware`, `/v1/autopilot/plan`, `--auto-target`, Rust GUI ROI badge, honest `serving_wired: false` / `[MODELLED]` labels | **APPROVED** (`test_autopilot + test_hunter + test_server`: `60 passed`; `cargo test`: `56 passed, 0 failed, 2 ignored, 0 warnings`, `#39`/`#44`) |
| Cross-Module Harmony Sweep | Identical hardware constants, CU rates, `v6e1` FP8=`918.0`, `26` `trill.__all__` exports, `14` `HARDWARE_PROFILES` | **PASSED** (`MISMATCHES: []`, `#44`) |
| **Full Final Regression Gate (`pytest tests/ -q` + `cargo test`)** | All baseline + new tests passing, `0` failures, `0` new warnings | **PASSED** — Python **`361 passed, 0 failed, 1 warning`** (`1077.08s`, pre-existing deprecation in `test_mistral5_pinned_dma.py:113`) · Rust **`56 passed, 0 failed, 2 ignored, 0 compiler warnings`** (`9.19s`) |

---

## References
1. Zandieh, A., Daliri, M., Hadian, M., & Mirrokni, V. (2025/2026). *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*. Google Research / ICLR 2026. arXiv:2504.19874.
2. Han, I., et al. (2025). *PolarQuant: Quantizing KV Caches with Polar Transformation*. Google Research.
3. Zandieh, A., Daliri, M., & Han, I. (2024). *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead*.
4. Li, Y., et al. (2025). *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*.
5. DFlash / DDTree (2025–2026). *Block Diffusion for Flash Speculative Decoding & Diffusion Draft Tree Verification*.
6. Group Tree Optimization (GTO) (2025). *Aligning Speculative Draft Training with Tree Verification Policies*.
7. Jordan, K. (2024) & Liu, J., et al. (2025). *Muon: MomentUm Orthogonalized by Newton-Schulz* & *Muon is Scalable for LLM Training (Moonlight / Kimi)*.
8. Zhao, J., et al. (2024). *GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection*. ICML 2024.
9. Ashkboos, S., et al. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*; Liu, Z., et al. (2024). *SpinQuant*.
10. Castro, R. L., et al. (2025–2026). *Quartet & Quartet II: Native FP4 Training with MS-EDEN*.
11. SPEC-RL / EfficientRollout / NeMo-RL (2025–2026). *Lossless Speculative Decoding for RLVR / GRPO Post-Training Rollouts*.
12. TrillEngine (2026). [06-max-tps-optimization.md](file:///C:/Users/novag/.t3/projects/local-ai/tpu-engine/docs/research/06-max-tps-optimization.md) — Verified live TPU `v6e-1` benchmarks for Muse Glimmer 1.5, Qwen4-35B-A3B, and Mistral 5 Nano.
