# Google Cloud TPU v6e-1 (Trillium) Engineering Blueprint for Single-Chip LLM Inference

> **Purpose:** Definitive hardware, compiler (JAX/XLA), and custom kernel (Pallas/Mosaic TPU) blueprint for building an ultra-fast single-chip LLM inference engine on a **Google Colab TPU v6e-1 (Trillium)** runtime.
>
> **Scope:** Microarchitecture & roofline physics, Host ↔ TPU tiered memory & async offloading, SOTA Pallas/Mosaic TPU kernels (quantized matmul, MoE GMM + static-shape expert caching, Ragged Paged Attention v3, Gated DeltaNet, sparse attention, MTP speculative decoding), and Colab/libtpu runtime configuration.
>
> **Verification note:** All theoretical specs are drawn from official Google Cloud TPU v6e, JAX/Pallas, OpenXLA, and `jax-ml/scaling-book` documentation (2025–2026). Items marked **[VERIFY LIVE]** depend on the exact Colab VM allocation or `libtpu` build and should be cross-checked against `04-live-v6e1-telemetry.md`.

---

## 0. Executive Summary: Top 10 Engineering Laws for TPU v6e-1

1. **Decode at `B=1` is radically more bandwidth-bound on v6e than on v5e.** Because compute scaled ~4.7× (dual `256×256` MXUs + higher clock) while HBM bandwidth scaled ~2.0× (1,638 GB/s), the BF16 roofline ridge point jumped from ~240 to **560 FLOP/byte**. Single-token `B=1` decode uses **0.18% (BF16)** to **0.69% (W4 g=128)** of the MXUs.
2. **Every 2× drop in weight bytes/param doubles the `B=1` decode ceiling.** Aggressive sub-byte weight quantization (W4 / W3 / W2 with Pallas in-VMEM unpacking) is the single highest-leverage throughput lever on v6e-1.
3. **CRITICAL v6e trap — FP8 is NOT 2× BF16 on Trillium.** Unlike TPU v7 (Ironwood), TPU v6e executes **FP8 at 918 TFLOPS** (same peak as BF16), while **INT8 executes at 1,836 TOPS**. Still, FP8 halves weight/KV HBM traffic vs BF16, cutting the tokens-to-ridge from **560 → 280** for W8A8 FP8.
4. **Never let XLA dequantize packed weights into HBM.** Naive `jnp.unpack`/dequant + `jnp.dot` materializes BF16 weights back in HBM, paying the full BF16 bandwidth penalty. Use **Pallas fused HBM → VMEM → VPU unpack (`pltpu.unpack_elementwise` / `uint32` packed) → MXU** kernels (`tokamax` / `tpu-inference` style).
5. **Speculative decoding / MTP is nearly latency-free up to K=8–32+.** Verifying `K=4–8` draft tokens in a single static-shape step reads the same weight bytes from HBM while moving MXU utilization from ~0.7% to ~5.5%.
6. **Respect the `8×128` VREG/VMEM tile law.** TPU vector registers are `8 sublanes × 128 lanes × 32-bit`. Trailing dimensions `< 128` trigger silent XLA padding. For FP8 KV caches, use **sequence-on-lane (`seq_on_lane`)** layout (as in Ragged Paged Attention v3) so you don't waste 50% of HBM KV capacity.
7. **PCIe Gen5 x8 (~31.5 GB/s uni theoretical, ~20–26 GB/s realistic) is 65–80× slower than HBM (1,638 GB/s).** For MoE offloading, a *single* missed 8 MB Q4 expert DMA takes ~0.3–0.4 ms — huge next to a ~1.3–2.8 ms decode step. High **HBM expert cache hit rate (95–99%+)** + **router-lookahead prefetch** + **batched/MTP amortization** are mandatory.
8. **For huge lookup tables (e.g., Qwen4 20.5B PLE), keep the table on Host CPU and transfer only activations.** Look up rows in Host RAM (`mmap`/pinned numpy/C++) and ship `[B, S, hidden]` (16–256 KB, <0.01 ms payload time) to TPU — never stream multi-MB table slices over PCIe.
9. **Static-shape XLA graphs with fixed-size slot tables.** Never recompile on variable expert counts, batch sizes, or sequence lengths. Bucket `(batch_tokens, seq_bucket)` into a handful of compiled shapes, back the MoE HBM cache with a fixed `[MAX_SLOTS, ...]` buffer + dynamic slot index table, and persist compiled artifacts via `jax_compilation_cache_dir`.
10. **Drop cargo-cult GPU flags.** `XLA_PYTHON_CLIENT_MEM_FRACTION` is a GPU-only preallocation flag (deprecated in favor of `XLA_CLIENT_MEM_FRACTION`). On TPU, manage HBM/VMEM/host-DMA with `libtpu` flags: `TPU_PREMAPPED_BUFFER_SIZE`, `--xla_tpu_scoped_vmem_limit_kib`, and `memory_kind="pinned_host"`.

---

## 1. TPU v6e-1 (Trillium) Microarchitecture & Roofline Physics

### 1.1 Exact Per-Chip Hardware Specifications

| Subsystem | TPU v6e-1 (Trillium) | Notes / Comparison vs v5e & v7 |
| :--- | :--- | :--- |
| **TensorCores / chip** | **1** | Same as v5e (1 TC/chip); v5p/v7 have 2 TC/chip |
| **MXUs / TensorCore** | **2 × (256 × 256)** | Upgraded from v5e's 4 × (128×128) → **131,072 MACs/cycle** (2× v5e MACs/cycle, 4× per MXU) |
| **VPU Geometry** | **8 sublanes × 128 lanes** | 32-bit vector register (`VREG`) tile = `[8, 128]` = 1,024 elements (4 KiB) |
| **VMEM (Vector SRAM)** | **128 MiB** / TensorCore | Programmer-managed scratchpad in Pallas (`pltpu.VMEM`) |
| **SMEM (Scalar SRAM)** | **1,024 KiB (1 MiB)** / TC | Holds loop bounds, dynamic block-sparse index tables (`PrefetchScalarGridSpec`) |
| **HBM Capacity (physical)** | **32 GiB** (marketed as "32 GB" HBM3) | 2× v5e capacity (16 GiB) |
| **HBM Capacity (usable)** | **31.25 GiB** (~0.75 GiB reserved) | Official Google Cloud doc lists 31.25 GiB user-allocatable; confirm exact `bytes_limit` via `04-live-v6e1-telemetry.md` **[VERIFY LIVE]** |
| **HBM Bandwidth** | **1,638 GB/s** (~1.64 TB/s) | ~2.0× v5e (~819 GB/s) |
| **BF16 Peak Compute** | **918 TFLOPS** | ~4.7× v5e (~197 TFLOPS) |
| **FP8 Peak Compute (`e4m3fn`/`e5m2`)** | **918 TFLOPS** | **NOT 2× BF16 on v6e!** (Doubled FP8 MXU starts at v7 Ironwood: 4,614 TFLOPS) |
| **INT8 Peak Compute** | **1,836 TOPS** | True 2× BF16 integer systolic throughput |
| **SparseCore** | **2 × 3rd-gen SparseCore** / chip | Accelerates sparse embedding gathers/scatters & MoE routing; usable via XLA & Pallas `pltpu.CoreType.SC` (`SC_SCALAR_SUBCORE` / `SC_VECTOR_SUBCORE`) |
| **Host Interface** | **PCIe Gen5 x8** / chip | 32 GT/s × 8 lanes × 128b/130b ≈ **31.5 GB/s unidirectional** (**~63 GB/s bidirectional**); realistic DMA payload typically **~20–26 GB/s** **[VERIFY LIVE]** |
| **Standard Cloud Host RAM** | 1,536 GiB per 8-chip host (≈192 GiB/chip share) | On **Colab `v6e-1`**, host VM RAM/disk are VM/cgroup-capped **[VERIFY LIVE]** |
| **ICI Interconnect** | 400 GB/s bidirectional (single-chip irrelevant) | Unused on `v6e-1` |

> **Arithmetic sanity check on PCIe Gen5 x8:** Do not confuse *bidirectional* and *unidirectional* bandwidth, or x8 vs x16. PCIe 5.0 is `32 GT/s × 128/130 ÷ 8 = 3.938 GB/s per lane unidirectional`. An **x8** link therefore carries **31.5 GB/s unidirectional** (~63 GB/s full-duplex bidirectional). Host→TPU weight/expert streaming only uses one direction, so budget calculations against **20–26 GB/s effective** until live DMA telemetry confirms the exact Colab ceiling.

### 1.2 Can JAX / Pallas Use the v6e SparseCore?

Yes — TPU v6e includes **3rd-generation SparseCores** (2 per chip). Each SparseCore consists of scalar subcores (`SC_SCALAR_SUBCORE`) and vector subcores (`SC_VECTOR_SUBCORE`) with independent HBM DMA paths tailored for irregular gather/scatter and embedding ops.

- **Automatic (XLA):** XLA can automatically offload supported embedding/gather/ragged-scatter ops onto SparseCore inside compiled graphs.
- **Explicit (JAX/Pallas):** Modern JAX exposes `jax.experimental.compute_on` (e.g., `tpu_sparsecore`) and Pallas `pl.core_map` with `pltpu.CoreType.SC` (mosaic SparseCore lowering).
- **Practical reality for a single-chip LLM engine:**
  - SparseCore **excels** at **HBM-resident** irregular gathers (e.g., MoE token-to-expert permutation/scatter, paged KV block-table gather, sparse-attention index lookup).
  - SparseCore does **not** bypass PCIe for Host-RAM tables (for a 20.5B Host-RAM table like Qwen4 PLE, Host CPU lookup still beats PCIe gather of raw table rows).
  - Pallas SparseCore APIs are still rapidly evolving across `libtpu` versions; verify `pltpu.CoreType` / `compute_on` availability on the live Colab `jax`/`libtpu` version before making SparseCore a hard dependency.

### 1.3 Arithmetic Intensity & Roofline Ridge Points on v6e-1

Using exact v6e-1 peak numbers (`BW_HBM = 1,638 GB/s`, `BF16 = FP8 = 918 TFLOPS`, `INT8 = 1,836 TOPS`) and assuming dense matmul `2 × M × K × N` ops with weight size `B/param`:

$$\text{Ridge Point} = \frac{\text{Peak Compute}}{\text{BW}_{\text{HBM}}}, \qquad \text{AI}_{\text{tok}} = \frac{2}{\text{bytes/param}}, \qquad \text{Tokens@Ridge} = \frac{\text{Ridge Point}}{\text{AI}_{\text{tok}}}$$

| Weight / Activation Format | Effective B/param | Ridge Point (op/B) | Tokens @ Ridge (M) | `B=1` MXU Util | HBM BW-Roof (params/s @ `B=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BF16** (`W16A16`) | `2.0000` | `560.4` FLOP/B | **560** | 0.18% | 0.82 T params/s |
| **FP8** (`W8A8 e4m3fn`) | `1.0000` | `560.4` FLOP/B | **280** | 0.36% | 1.64 T params/s |
| **INT8** (`W8A8`) | `1.0000` | `1,120.9` OP/B | **560** | 0.18% | 1.64 T params/s |
| **W4A16** (`g=128`, BF16 scale) | `0.5156` | `560.4` FLOP/B | **145** | 0.69% | 3.18 T params/s |
| **W4A16** (`g=64`, BF16 scale) | `0.5313` | `560.4` FLOP/B | **149** | 0.67% | 3.08 T params/s |
| **W4A16** (`g=32`, BF16 scale) | `0.5625` | `560.4` FLOP/B | **158** | 0.63% | 2.91 T params/s |
| **NVFP4** (`g=16`, FP8 scale) | `0.5625` | `560.4` FLOP/B | **158** | 0.63% | 2.91 T params/s |
| **W4A8-FP8** (`g=128`, BF16 scale) | `0.5156` | `560.4` FLOP/B | **145** | 0.69% | 3.18 T params/s |
| **W4A8-INT8** (`g=128`, BF16 scale) | `0.5156` | `1,120.9` OP/B | **289** | 0.35% | 3.18 T params/s |
| **W3A16** (`g=128`, BF16 scale) | `0.3906` | `560.4` FLOP/B | **110** | 0.91% | 4.19 T params/s |
| **W2A16** (`g=128`, BF16 scale) | `0.2656` | `560.4` FLOP/B | **74** | 1.34% | 6.17 T params/s |

*(Note: table assumes pure HBM weight traffic; at high `M` or long context, KV-cache reads and activation/dequant overhead shift the effective ridge.)*

### 1.4 Decode Upper Bounds (Active Weights Only, `B=1`)

Assuming realistic **75% Memory Bandwidth Utilization (MBU)** = **1,228.5 GB/s** (best-in-class Pallas kernels hit 70–85% MBU on decode; verify actual MBU live):

| Active Parameter Footprint / Token | 100% HBM BW Ceiling | Realistic @ 75% MBU | Step Time @ 75% MBU |
| :--- | :---: | :---: | :---: |
| **3B active BF16** (6.0 GB — e.g., Qwen4 MoE) | 273.0 tok/s | **204.8 tok/s** | 4.88 ms |
| **3B active FP8** (3.0 GB) | 546.0 tok/s | **409.5 tok/s** | 2.44 ms |
| **3B active W4 g128** (1.55 GB) | 1,056.8 tok/s | **792.6 tok/s** | 1.26 ms |
| **6.7B active BF16** (13.4 GB — e.g., Mistral 5 Nano) | 122.2 tok/s | **91.7 tok/s** | 10.91 ms |
| **6.7B active FP8** (6.7 GB) | 244.5 tok/s | **183.4 tok/s** | 5.45 ms |
| **6.7B active W4 g128** (3.46 GB) | 473.4 tok/s | **355.1 tok/s** | 2.82 ms |
| **30B dense BF16** (60.0 GB — doesn't fit in HBM!) | 27.3 tok/s | *OOM* | — |
| **30B dense NVFP4** (16.9 GB — e.g., Muse 1.5) | 96.9 tok/s | **72.7 tok/s** | 13.76 ms |
| **30B dense W4 g128** (15.5 GB) | 105.7 tok/s | **79.3 tok/s** | 12.62 ms |
| **30B dense W3 g128** (11.7 GB) | 140.0 tok/s | **105.0 tok/s** | 9.52 ms |

> **Key VPU Unpacking Insight:** At 1,638 GB/s HBM BW, streaming `W4 g=128` weights (`0.5156 B/param`) feeds **3.18 trillion 4-bit weights/second** into the TensorCore! Each `VREG` holds `8×128 = 1,024` lanes. Therefore, your Pallas dequant kernel **cannot afford bloated unpacking sequences** (multiple casts, branches, non-fused scales). Use **`uint32` packed containers + `pltpu.unpack_elementwise` / vectorized shift-mask-scale**, and strongly consider **unpacking INT4 → INT8 for the 1,836 TOPS INT8 MXU** on prefill (`M ≥ 64`) while using **W4A16 (BF16)** or **W4A8-FP8** when activation quantization accuracy matters at low `M` (since both BF16 and FP8 run at 918 TFLOPS and `M=1..144` is memory-bound anyway!).

---

## 2. Host ↔ TPU Tiered Memory & Async Offloading on v6e-1

### 2.1 Transfer Latency Math: HBM vs PCIe Gen5 x8

| Payload | HBM (1,638 GB/s) | PCIe @ 20 GB/s | PCIe @ 26 GB/s | PCIe @ 31.5 GB/s (theo) |
| :--- | :---: | :---: | :---: | :---: |
| **PLE token slice (16 KiB)** | 0.000 ms | 0.001 ms (+DMA lat) | 0.001 ms (+DMA lat) | 0.001 ms (+DMA lat) |
| **PLE batch slice (256 KiB)** | 0.000 ms | 0.013 ms | 0.010 ms | 0.008 ms |
| **MoE expert Q4 (4 MiB)** | 0.003 ms | **0.21 ms** | **0.16 ms** | 0.13 ms |
| **MoE expert Q4 (8 MiB)** | 0.005 ms | **0.42 ms** | **0.32 ms** | 0.27 ms |
| **MoE expert Q4 (12 MiB)** | 0.008 ms | **0.63 ms** | **0.48 ms** | 0.40 ms |
| **MoE expert BF16 (16 MiB)** | 0.010 ms | **0.84 ms** | **0.65 ms** | 0.53 ms |
| **MoE expert BF16 (32 MiB)** | 0.020 ms | **1.68 ms** | **1.29 ms** | 1.07 ms |
| **Full MoE layer Q4 (64 MiB)** | 0.041 ms | **3.36 ms** | **2.58 ms** | 2.13 ms |
| **1 GiB chunk** | 0.656 ms | 53.69 ms | 41.30 ms | 34.09 ms |

*(Small payloads `< 256 KiB` are dominated by fixed PCIe/runtime launch latency — typically ~15–80 µs in JAX host↔device roundtrips — NOT bandwidth.)*

### 2.2 `pinned_host` vs `unpinned_host` on Cloud TPU (libtpu)

Modern JAX (0.4.35–0.9+ in 2026) exposes two distinct host memory spaces on Cloud TPU:
- **`pinned_host` (`memory_kind="pinned_host"` / `jax.memory.Space.Host`):** Page-locked host DRAM **storing tensors in the TPU's native tiled device layout**. Enables direct Host ↔ HBM DMA with **zero CPU layout-conversion** and **no per-transfer DMA pin/unpin syscalls**. Essential for persistent weight/expert/KV offloading.
- **`unpinned_host` (default NumPy / `copy_to_host_async()`):** Staged through `libtpu`'s fixed pre-mapped DMA bounce pool (`TPU_PREMAPPED_BUFFER_SIZE`, default **4 GiB**). Good for ad-hoc transfers; slower and contended if you stream large tensors every step.

### 2.3 Four Tiered-Memory Patterns Compared

| Mechanism | How It Works | True Compute/DMA Overlap? | Latency & Gotchas | Best Use Case on v6e-1 |
| :--- | :--- | :---: | :--- | :--- |
| **A. Background Thread `jax.device_put` + Double-Buffered HBM Slots** | Python thread issues `jax.device_put(expert_pinned_host, dev_sharding)` into Ping slot while TPU executes Pong slot; swap slot index passed as scalar arg | **Partial–High** (async PJRT queue; **verify live!**) | Requires keeping cold experts in `pinned_host` (tiled layout) so `device_put` doesn't hit CPU relayout; Python GIL/dispatch jitter if unbatched; watch `jax.Array` lifetime to avoid buffer aliasing stalls | **Dynamic LRU/LFU MoE expert cache miss backfill** & background promotion between decode steps or during attention |
| **B. XLA Host Offload (`memory_kind="pinned_host"` inside `jax.jit`)** | Model args/intermediates carry `NamedSharding(..., memory_kind="pinned_host")`; `jax.device_put` / `with_sharding_constraint` inside `jit` triggers XLA async Host↔HBM DMA overlapped by XLA's Latency Hiding Scheduler (LHS) | **High** (compiler-scheduled DMA queues inside one HLO!) | **Static shapes only!** Works cleanly for *predictable* layer-by-layer prefetch (e.g. layer `L+1` streamed while layer `L` computes); fragile for data-dependent random expert IDs unless wrapped around a fixed-size staging slice; use `jax.lax.optimization_barrier` if LHS reorders unexpectedly | **Layer-pipelined weight/KV offloading** (e.g. streaming cold KV blocks or full dense/MoE layers from pinned host RAM on long-context prefill) |
| **C. Pallas TPU `pl.HOST` (`pltpu.async_copy` / `pltpu.make_async_copy`)** | Kernel directly declares `pl.HOST` (deprecated alias: `pltpu.HOST` / `pltpu.MemorySpace.HOST`) refs and fires semaphore-tracked `async_copy` into HBM/VMEM | **Highest (fine-grained!)** — but **check `libtpu` support on v6e!** | API surface moved from `pltpu.HOST` → `pl.HOST`; direct `HOST → VMEM` vs `HOST → HBM` DMA support & alignment rules vary sharply by `libtpu` release; requires manual semaphores & strict shape/tiling alignment **[VERIFY LIVE]** | **Zero-host-roundtrip data-dependent expert fetch** inside a single fused MoE/attention kernel *if* live probe confirms `pl.HOST` DMA on Colab `libtpu` |
| **D. Split Host-CPU Lookup + Tiny Activation Transfer** (or `compute_on("device_host")`) | Keep massive embedding table (e.g., Qwen4 20.5B PLE) in Host RAM (`mmap`/numpy/C++). CPU gathers tiny `[B, S, hidden]` rows and transfers **only 16–256 KiB** over PCIe. Optionally fuse via `jax.experimental.compute_on("device_host")` | **High** if CPU gathers layer `L+1`'s N-gram rows (since token IDs are known before layer 0!) in parallel with layer `0..L` TPU compute! | If done synchronously per-layer via Python callback (`jax.pure_callback`), 30+ round-trips × 50 µs = 1.5 ms overhead! **HUGE FIX:** Since PLE token N-grams depend only on token IDs (known at step start!), gather **ALL layers' PLE slices in ONE vectorized CPU batch at step start** and send ONE contiguous `[num_layers, B, S, d_ple]` tensor over PCIe once per step! | **MANDATORY for Qwen4 PLE (20.5B table)!** Turns 20+ GB HBM footprint into ~0 MB HBM and ~0.05–0.2 ms total PCIe cost per step! |

> **Architectural Breakthrough for Qwen4 PLE:** Because N-gram embedding lookups depend purely on input token IDs (NOT intermediate hidden states!), you can issue **one batched Host-CPU gather across all layers** using NumPy/C++ worker threads *while the previous token's TPU step executes* (zero-sync host pipeline), then DMA a single `[L, B, S, d_ple]` tensor (<1 MB for `B=1`!) into HBM. **Zero per-layer host sync, zero SparseCore dependency, ~0.05 ms overhead.**

### 2.4 Critical Truth About MoE Streaming on v6e-1

Let's be brutally honest about physics for **95B-class MoE (e.g., Mistral 5 Nano, ~6.7B active)** and **35B-class MoE (e.g., Qwen4-35B-A3B, ~3B active)**:
- Suppose 1 token misses **1 expert of 8 MiB (Q4)** in HBM: PCIe fetch = `0.32–0.42 ms`.
- If you miss **10 experts** across layers in a single token step (e.g., random uniform routing without caching), PCIe fetch = **`3.2–4.2 ms`** — already slower than an entire 3B-active W4 decode step (`1.26 ms`)!
- Therefore, the TPU v6e-1 MoE tiering architecture **must follow a strict priority stack**:
  1. **Fit ALL experts in HBM if physically possible** via quantization (e.g., Qwen4-35B-A3B with PLE offloaded to Host RAM has only ~14–15B transformer params → in W4 (~8 GB) or even FP8 (~15 GB), **100% of Qwen4 experts fit natively inside 31.25 GiB HBM!** No expert miss penalty ever!).
  2. **Only spill cold experts to `pinned_host` when total quantized transformer > ~26 GiB** (e.g., Mistral 5 Nano 95B: at W4 ≈ 49 GB > 31.25 GiB; at W2/W3 mixed-precision ≈ 26–36 GB).
  3. **When spilling is required**, combine:
     - **Shared experts + attention + router + norms + top-K globally hottest experts pinned in HBM** (static hot partition).
     - **Dynamic LFU/LRU + hysteresis HBM slot cache** (Project Maya style) for warm experts.
     - **Mixed-precision per-expert quantization**: hot experts in Q4, warm/cold experts in Q3/Q2 (cuts PCIe miss bytes by **2–2.5×**!).
     - **Router lookahead / overlapped prefetch** (if available) + **MTP speculative verification** (`K=4–8` tokens per step amortizes any missed expert PCIe transfer across multiple accepted tokens!).

---

## 3. SOTA Pallas / Mosaic TPU Kernel Architecture

### 3.1 Quantized MatMul (`W4A16`, `W4A8`, `NVFP4`, `W3`, `W2`)

Existing open-source reference stacks:
- **`openxla/tokamax`** (multi-framework JAX/PyTorch TPU kernel library with autotuner)
- **`vllm-project/tpu-inference` / `vllm-project/vllm-jax`** (production quantized matmul, AWQ W4A16, W8A8 FP8/INT8, RPA v3, fused MoE)
- **`qwix`** / **`jetstream`** / **`maxtext`** (Google reference quantization & inference kernels)

**Why a custom Pallas kernel is mandatory for sub-byte weights:**
1. Load packed weights (`uint32` holding `8 × int4` or `16 × int2`, or packed 3-bit word layouts) via **async DMA HBM → VMEM** double-buffered along `K` or `N` tile dimensions.
2. **Unpack inside the VPU directly in VMEM:**
   - Use **`pltpu.unpack_elementwise`** where supported — **GOTCHA:** `unpack_elementwise` requires `uint32` packed source tensors (NOT `int8` packed!) and strict TPU tile alignment on the minor dimensions (multiples of `8`/`128`).
   - Otherwise, use branchless **shift + mask + bias-subtract + group-scale multiply** in VREGs (e.g., for `W4`, `(w_u32 >> shifts) & 0xF` → float/int conversion → `(w - zp) * scale`).
   - For **NVFP4 (`E2M1` + FP8 `E4M3` block-16 scales)**: pre-convert at load time to **TPU-native `uint32`-packed INT4/LUT + BF16/FP8 scale layout** (repacked once during checkpoint load or cached to disk!) OR decode `E2M1` via a tiny 16-entry VPU LUT/shift formula inside VMEM. Pre-repacking into TPU `8×128`-aligned tiles at load time eliminates runtime transpose/padding stalls!
3. **Choose the right MXU target dtype on v6e:**
   - **Decode (`M ≤ 144`):** `W4A16` (unpack to BF16) or `W4A8-FP8` (unpack to FP8 e4m3fn). Both hit **918 TFLOPS** MXU peak, and decode is completely HBM-bound anyway — so `W4A16` avoids activation-quantization quality loss for **zero latency cost**!
   - **Prefill (`M ≥ 256`):** `W4A8-INT8` (unpack to INT8, dynamic per-token INT8 activation quant) unlocks the **1,836 TOPS INT8 MXU** (2× BF16/FP8 peak!). Keep accumulator in `int32` and rescale once in epilogue.
4. **HBM → VMEM layout & alignment rules:**
   - Tile `(BK, BN)` so `BN % 256 == 0` (matches `256×256` MXU width on v6e!) and `BK % 128 == 0` (or `256`).
   - Double- or triple-buffer weight tiles in **128 MiB VMEM**: e.g., `[BK=256, BN=512]` in packed W4 is only **64 KiB**; unpacked BF16 is **256 KiB** — leaving huge room for deep pipelines and fused SwiGLU (`gate` + `up` fused into one kernel pass!).

### 3.2 MoE Grouped MatMul (`Megablox` / `ragged_dot`) + Static-Shape Dynamic Expert Cache

**Core primitives:**
- **`jax.lax.ragged_dot(lhs, rhs, group_sizes)`**: Native JAX primitive for `[M, K] × [G, K, N]`.
- **`jax.experimental.pallas.ops.tpu.megablox`**: Hand-tuned block-sparse Pallas GMM kernel using `PrefetchScalarGridSpec` to keep `group_sizes` / tile metadata in **SMEM (1 MiB)** and skip empty expert blocks dynamically! On v6e, JAXBench / MaxText tuning sweeps show block-size tuning (`bm, bn, bk`) yields **up to ~2.79×** speedup over default heuristics.
- **For `B=1` / small-`M` decode (very sparse routing, e.g., 8 active experts out of 128–512!):**
  - Classic Megablox sorts tokens into `[M*top_k, K]` and calls GMM over all `G` experts (skipping empty tiles via SMEM). That works cleanly **if all experts sit in HBM**.
  - **Better for v6e-1 Tiered Expert Caching (Fixed Static Shape!):**
    - Allocate a **fixed HBM slot table**: `expert_cache_w: [NUM_SLOTS, ...]` (e.g., `NUM_SLOTS = 200` for a 256-expert layer pool).
    - Maintain a tiny `expert_id_to_slot: [NUM_LAYERS, NUM_EXPERTS]` `int32` table in HBM (updated asynchronously in-place on cache promote/evict — **zero XLA recompilation!**).
    - During a decode step (`M*top_k` tokens), map `slot_ids = expert_id_to_slot[layer, topk_ids]`, then run a **fused Pallas indirect-indexed quantized matmul**: using `pltpu.PrefetchScalarGridSpec` to prefetch `slot_ids` into SMEM, the `index_map` DMAs *only* the `K_active` expert slices directly from `expert_cache_w[slot_id]` into VMEM!
    - **Why this crushes naive `jnp.take`:** Zero gather materialization in HBM, zero sorting overhead at `B=1`, zero XLA recompilation when the cached expert set changes!

### 3.3 Ragged Paged Attention v3 (RPA v3) + Quantized KV Cache

Adopt the `vllm-project/tpu-inference` **RPA v3** design verbatim (with v6e tuning):
1. **Three specialized sub-kernels** (separate `bq_sz`, `bkv_sz` per phase):
   - `DECODE`: `bq_sz = 1` (or `K_spec` for MTP verify!), large `bkv_sz` for maximum HBM KV streaming efficiency.
   - `PREFILL`: large `bq_sz` (`128`/`256`) to saturate dual `256×256` MXUs.
   - `MIXED`: continuous batching chunked-prefill + active decode in a single kernel launch.
2. **Fused in-place KV cache write:** Use Pallas **`input_output_aliases`** so new `K, V` tokens are written directly into their paged physical slots inside the attention kernel itself (zero separate scatter kernel, zero HBM pipeline bubble!).
3. **`seq_on_lane` layout for FP8/INT8 KV caches (CRITICAL on v6e!):**
   - Standard head-major packing wastes lanes whenever `head_dim < 128` or `kv_heads` doesn't fill the 128-lane VREG (in FP8, 4 elements pack per 32-bit slot, multiplying the lane requirement!).
   - **`seq_on_lane`** maps **page/sequence tokens onto the 128-lane axis** and `head_dim` onto the sublane/major axis — eliminating silent XLA padding, **doubling usable KV pages in HBM**, cleanly supporting `head_dim = 64` or `128`, and slashing TTFT + decode latency.
4. **Triple/double-buffer KV prefetch in VMEM:** Separate compute block size from DMA fetch block size to hide HBM latency behind MXU `QK^T` / `PV` tiles.
5. **Prefix caching compatibility:** Because physical pages are addressed strictly via `page_indices` prefetched into SMEM (`PrefetchScalarGridSpec`), Radix/hash block reuse across requests costs **zero kernel changes**.

### 3.4 Linear / Recurrent Attention (Gated DeltaNet) on TPU v6e

Target models like Qwen4-35B-A3B combine **Gated DeltaNet (linear attention)** layers with sparse full-attention layers. Reference open-source JAX/Pallas implementations: `maelie-labs/deltanet-tpu` and `atomic-ops` (`atomic_gdn2`).

Two distinct kernel paths (do **NOT** use `jax.lax.associative_scan` — it materializes `O(H · L · d²)` intermediates and OOMs HBM!):

1. **Prefill — Chunkwise WY Parallel Form (MXU-bound):**
   - Partition sequence into chunks of `C = 64` or `128` (prefer `128` on v6e to align with VREG lanes and `256×256` MXU!).
   - Express the intra-chunk delta-rule recurrence via the **WY factorization** (lower-triangular solve `(I + L)^{-1}` of size `C × C` per chunk).
   - **TPU gotcha:** Forward substitution across small scalar elements is slow on TPU VPUs (no GPU warp shuffle). Solve the strict lower-triangular `C × C` inversion in VMEM via **recursive block inversion** or **Neumann series** (`(I + L)^{-1} = I - L + L² - ...` for small blocks) so the math maps onto MXU/VPU matrix ops!
   - Keep the recurrent state `S ∈ [H, d_k, d_v]` **resident inside 128 MiB VMEM** across chunks (e.g., for `d_k=d_v=128` in FP32, one head state is only **64 KiB** — 32 heads = **2 MiB**, fitting effortlessly inside v6e's 128 MiB VMEM!).
   - Run inter-chunk state propagation strictly sequentially over chunks using fused Pallas loop, emitting `y` to HBM while keeping state `S` on-chip until the final chunk writes `S_final` back to HBM.

2. **Decode (and MTP `K`-token verify!) — Fused Recurrent Step:**
   - Single-step update per head: decay state `S = g * S`, read `v_pred = S^T k`, write delta `S = S + beta * outer(k, v - v_pred)`, query `o = S^T q` (check exact Qwen4 equations in `02-target-models-architecture.md`!).
   - Keep `S` in **FP32** (or BF16 with careful precision validation — FP32 state for 32 heads is tiny in HBM!) and fuse `decay + read + delta update + query` into **ONE Pallas kernel** with `input_output_aliases` on `S` so the state matrix is read/written **once** instead of 4×!
   - **MTP rollback gotcha:** Unlike paged KV cache (free rollback by resetting `seq_len`), a recurrent DeltaNet state mutated in-place over `K` draft tokens **cannot be naively undone without either**:
     - **(a) Checkpoint-and-commit (cheapest!):** Write the final accepted state only after verification (`K` tiny candidate states in VMEM/HBM scratch, pick `S_cand[n_accepted]` via `jax.lax.switch`/index!), OR
     - **(b) Small-`K` unrolled ring buffer:** Store `K+1` lightweight post-token states (only `K × 2 MiB` = 8–16 MiB) in HBM scratch and copy the accepted index in-place during the next step!

### 3.5 Sparse Attention (e.g., Qwen Sparse Attention / QSA)

For top-`k` block-sparse attention layers:
1. Run the lightweight indexer (`Q_idx · K_idx^T` over compressed blocks) to select top-`k` physical KV page IDs per query/head.
2. **Do NOT use dynamic scatter/gather in HBM!** Feed the selected `top_k` page indices directly into the **same RPA-style Pallas `PrefetchScalarGridSpec` kernel** (index table prefetched into SMEM; DMA only the selected pages into VMEM!).
3. Ensure indexer block scores and top-`k` selection run in a single fused kernel (with `jax.lax.top_k` / Pallas bitonic sort on VREGs) to avoid materializing `[B, S_q, S_kv]` score matrices in HBM.

### 3.6 Speculative Decoding / MTP & Zero-Sync Host Loop

On TPU v6e-1, speculative decoding (native **MTP heads**, EAGLE-3, or parallel draft blocks like DFlash) is an extraordinary multiplier because `B=1` decode is `<1%` MXU-utilized:
- **Static verify graph:** Compile ONE `verify_step` accepting fixed `K_verify = num_speculative_tokens + 1` tokens per sequence with a static causal/tree attention mask and fixed `q_lens`.
- **Single-step fusion:** Fuse `(verify_K_tokens → accept_mask + bonus_token → MTP_draft_next_K_tokens)` inside **one** `jax.jit` call wherever possible, returning only tiny metadata (`accepted_tokens[B, K+1]`, `n_accepted[B]`) to host!
- **KV & DeltaNet rollback:**
  - Paged KV cache: advance `seq_len` only by `n_accepted` (rejected draft KV slots are overwritten automatically on the next step).
  - DeltaNet recurrent state: commit `S_cand[n_accepted]` (see §3.4).
- **Zero-sync async host pipelining:** Never call `int(token_id)` or `.block_until_ready()` before launching step `t+1`! Submit `step(t+1)` to the async PJRT execution queue immediately, then read back/detokenize `step(t)` outputs on the host CPU **while TPU executes `step(t+1)`**. With `step ≈ 1.5–5 ms`, eliminating host-sync stalls saves **0.3–1.0 ms per step (10–30% end-to-end tok/s!)**.

---

## 4. Colab TPU v6e-1 Environment & XLA/`libtpu` Configuration

### 4.1 Environment Flags — What ACTUALLY Matters on TPU (vs GPU Cargo-Cult)

Set **before** importing `jax`:

```python
import os

# 1. Host DMA bounce pool for unpinned_host / async staging (default: 4 GiB)
# Bump if streaming large checkpoints or KV chunks via unpinned staging;
# keep <= ~15-20% of available Colab host RAM to avoid cgroup OOM!
os.environ["TPU_PREMAPPED_BUFFER_SIZE"] = str(8 * 1024**3)  # 8 GiB [tune to live RAM]

# 2. libtpu / XLA compiler tuning flags for single-chip v6e-1 LLM inference
os.environ["LIBTPU_INIT_ARGS"] = " ".join([
    # Reserve scoped VMEM per op for big Pallas kernels; remainder stays for compiler prefetch.
    # On v6e (128 MiB = 131072 KiB), 65536 (64 MiB) or 98304 (96 MiB) works well.
    "--xla_tpu_scoped_vmem_limit_kib=65536",
    # NOTE: Multi-chip flags like --xla_enable_async_all_gather /
    # --xla_tpu_enable_async_collective_permute are unnecessary on single-chip v6e-1!
])

# 3. Persistent XLA compilation cache (CRITICAL on Colab — skips multi-minute recompiles!)
os.environ["JAX_COMPILATION_CACHE_DIR"] = "/content/xla_cache"  # or Google Drive for persistence!
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0.5"
os.environ["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "0"

# DO NOT rely on XLA_PYTHON_CLIENT_MEM_FRACTION — it is a GPU-only preallocation flag
# (deprecated in favor of XLA_CLIENT_MEM_FRACTION). On TPU, libtpu manages HBM directly!

import jax
```

> **Colab-specific quirks to watch (`[VERIFY LIVE]` in `04-live-v6e1-telemetry.md`):**
> - **Host RAM vs cgroup caps:** Cloud TPU v6e hosts have huge physical RAM, *but* Colab containers may expose ~47 GiB, ~172 GiB, or ~330 GiB depending on backend/tier and occasionally enforce cgroup limits below `free -h`. **Always check `/sys/fs/cgroup/memory.max`** (or `memory.limit_in_bytes`) before allocating giant `pinned_host` pools!
> - **Ephemeral disk:** `/content` is local SSD (typically ~100–225 GB); Google Drive mount is useful for persisting `JAX_COMPILATION_CACHE_DIR` and repacked TPU weight caches across Colab disconnects (though Drive I/O is slow — copy hot files to `/content` once per session).
> - **`libtpu` version floor:** Require **`libtpu >= 0.0.50`** for v6e accuracy/compiler fixes (`expm1`/`log1p`, Mosaic v6e lowering).
> - **First-step compilation latency:** First run of each `(batch_bucket, seq_bucket, mode)` bucket triggers XLA/Mosaic compilation (5–90s). Always **pre-warm** buckets during engine init and persist to `JAX_COMPILATION_CACHE_DIR`.
> - **One-process-per-TPU:** Only one Python process can hold the v6e-1 chip lock. Don't leave stray Jupyter kernels running.

### 4.2 Static Shape Bucketing Strategy

Never pass unbucketed dynamic shapes into `jax.jit`. Use a small fixed bucket schedule:
- **Decode batch tokens `M_decode`:** `[1, 2, 4, 8, 16, 32]` (for `B=1` + MTP `K=3..7`, `M_decode = 4` or `8` covers almost all interactive traffic!)
- **Prefill chunk tokens `M_prefill`:** `[128, 256, 512, 1024, 2048]` (always multiples of `256` to match v6e dual `256×256` MXUs!).
- **Attention KV context length:** Paged KV eliminates recompilation per token — you only bucket `max_num_pages` / `max_seqs` (e.g., `page_size ∈ {16, 32, 64, 128}`; verify optimal size against RPA v3 `seq_on_lane` packing!).
- **Use `donate_argnums`** on KV cache, DeltaNet state, and MoE cache slot buffers so XLA mutates them **in-place in HBM** instead of allocating a 2× copy!

---

## 5. Reference Code Patterns (Modern JAX 0.6–0.9+ / Pallas TPU)

### 5.1 Placing Cold Weights in `pinned_host` (Tiled DMA Layout)

```python
import functools
import jax
import jax.numpy as jnp
from jax.sharding import SingleDeviceSharding

dev = jax.devices()[0]
s_hbm = SingleDeviceSharding(dev, memory_kind="device")
s_host = SingleDeviceSharding(dev, memory_kind="pinned_host")

# Cold MoE expert pool pinned in native TPU tiled host DRAM (zero CPU relayout on DMA!)
cold_experts_host = jax.device_put(packed_experts_np, s_host)

# Fixed-size HBM cache slots + slot lookup table (donated in-place via jit donate_argnums!)
hot_slots_hbm = jax.device_put(jnp.zeros((NUM_SLOTS, *expert_shape), dtype=jnp.uint32), s_hbm)
slot_table_hbm = jax.device_put(jnp.full((NUM_LAYERS, NUM_EXPERTS), -1, dtype=jnp.int32), s_hbm)

# Donate hot_slots_hbm in-place so XLA updates the slot without allocating a 2x copy:
@functools.partial(jax.jit, donate_argnums=(0,))
def write_slot_inplace(hot_slots_hbm, slot_id: int, fetched_expert):
    return hot_slots_hbm.at[slot_id].set(fetched_expert)

def promote_expert_to_slot(expert_id: int, slot_id: int, hot_slots_hbm):
    # Slices from pinned_host -> HBM via DMA (avoid host sync!)
    fetched = jax.device_put(cold_experts_host[expert_id], s_hbm)
    return write_slot_inplace(hot_slots_hbm, slot_id, fetched)
```

### 5.2 Double-Buffered Pallas TPU MatMul Skeleton with `PrefetchScalarGridSpec`

```python
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Note: In newer JAX releases, jax.pallas.tpu / pl.HOST are also exported directly.
def w4_matmul_v6e_skeleton(x_ref, w_packed_ref, scales_ref, out_ref, acc_vmem):
    # x_ref: [BM, BK] BF16 (in VMEM)
    # w_packed_ref: [BK // 8, BN] uint32 (8x int4 packed along K, in VMEM)
    # scales_ref: [BK // GROUP, BN] BF16 (in VMEM)
    # acc_vmem: [BM, BN] float32 scratch in VMEM
    if pl.program_id(2) == 0:
        acc_vmem[...] = jnp.zeros_like(acc_vmem)

    # Unpack inside VPU (never write BF16 weights back to HBM!)
    # Check pltpu.unpack_elementwise availability + uint32 alignment on live libtpu.
    w_i4_as_bf16 = unpack_int4_vpu(w_packed_ref[...], scales_ref[...])  # [BK, BN] BF16
    acc_vmem[...] += jnp.dot(
        x_ref[...], w_i4_as_bf16, preferred_element_type=jnp.float32
    )

    if pl.program_id(2) == pl.num_programs(2) - 1:
        out_ref[...] = acc_vmem[...].astype(out_ref.dtype)

# Launch with vmem_limit_bytes sized for v6e's 128 MiB VMEM + pipeline buffering
out = pl.pallas_call(
    w4_matmul_v6e_skeleton,
    out_shape=jax.ShapeDtypeStruct((M, N), jnp.bfloat16),
    grid_spec=pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        grid=(M // BM, N // BN, K // BK),
        in_specs=[
            pl.BlockSpec((BM, BK), lambda i, j, k: (i, k)),
            pl.BlockSpec((BK // 8, BN), lambda i, j, k: (k, j)),
            pl.BlockSpec((BK // GROUP, BN), lambda i, j, k: (k, j)),
        ],
        out_specs=pl.BlockSpec((BM, BN), lambda i, j, k: (i, j)),
        scratch_shapes=[pltpu.VMEM((BM, BN), jnp.float32)],
    ),
    compiler_params=pltpu.CompilerParams(
        dimension_semantics=("parallel", "parallel", "arbitrary"),
        vmem_limit_bytes=64 * 1024 * 1024,  # 64 MiB of 128 MiB VMEM
    ),
)(x, w_packed, scales)
```

> **Production rule:** Before writing every kernel from scratch, benchmark/reuse `openxla/tokamax` and `vllm-project/tpu-inference` Pallas kernels (`ragged_paged_attention_v3`, `megablox` GMM, `quantized_matmul`) first, and write custom Pallas kernels specifically for the unique operators (`W4/W3/W2` packed VPU unpacking, **static-shape indirect MoE slot table GMM**, **Qwen4 Gated DeltaNet WY + MTP rollback**, and **QSA SMEM-prefetched top-k attention**).

---

## 6. Live Verification Checklist (Cross-Ref `04-live-v6e1-telemetry.md`)

When `@infra-colab` finishes probing `tpu-v6e1`, lock down these exact empirical numbers and replace theoretical estimates:

- [ ] Exact usable HBM bytes (`jax.devices()[0].memory_stats()["bytes_limit"]` — confirm 31.25 GiB)
- [ ] Actual Colab host RAM, cgroup memory limit, CPU core count, and `/content` disk space
- [ ] Installed `jax`, `jaxlib`, `libtpu`, `tokamax`, `tpu-inference`, `qwix` versions
- [ ] Measured HBM streaming bandwidth (GB/s) vs 1,638 GB/s peak (expected ~1,300–1,500 GB/s)
- [ ] Measured MXU GEMM TFLOPS/TOPS for BF16, FP8 (`e4m3fn`), and INT8 across `M = 1..2048` (confirm FP8 = ~918 TFLOPS peak vs INT8 = ~1,836 TOPS peak, and exact empirical ridge points!)
- [ ] Measured `pinned_host` ↔ HBM DMA bandwidth (GB/s) & small-payload latency (`16 KiB`–`256 MiB`)
- [ ] Empirical async overlap ratio: streaming 16–64 MiB from `pinned_host` concurrently with an HBM GEMM
- [ ] Pallas API probe: `pl.HOST` / `pltpu.async_copy` from `HOST`, `pltpu.unpack_elementwise`, `pltpu.CoreType.SC` (SparseCore), `megablox`, `ragged_paged_attention_v3`
- [ ] HuggingFace download speed into `/content` (determines whether repacked checkpoints should cache to `/content` vs Google Drive)

---

## 7. Key References & Primary Sources

- **Google Cloud TPU v6e (Trillium) Architecture Specs:** `cloud.google.com/tpu/docs/v6e` (1 TC, 2× `256×256` MXU, 32 GB HBM / 31.25 GiB usable, 1,638 GB/s BW, 918 TFLOPS BF16/FP8, 1,836 TOPS INT8, PCIe Gen5 x8, SparseCore).
- **JAX Scaling Book (`jax-ml/scaling-book`, `02_v6e_trillium.ipynb`):** Trillium roofline shift (~240 → ~574 FLOP/B).
- **JAX Pallas TPU Docs (`docs.jax.dev`):** VMEM = 128 MiB, SMEM = 1 MiB, `PrefetchScalarGridSpec`, `pltpu.async_copy`, `pl.HOST`, SparseCore `SC_SCALAR_SUBCORE` / `SC_VECTOR_SUBCORE`, `jax.experimental.compute_on`.
- **JAX Host Offloading & `libtpu` Docs:** `memory_kind="pinned_host"` (native tiled host layout), `TPU_PREMAPPED_BUFFER_SIZE`, `--xla_tpu_scoped_vmem_limit_kib`, `jax_compilation_cache_dir`, `XLA_CLIENT_MEM_FRACTION` (GPU-only).
- **Serving & Kernel Libraries:** `vllm-project/tpu-inference` (`vllm-jax`), `openxla/tokamax`, `jax.experimental.pallas.ops.tpu.megablox`, `jax.lax.ragged_dot`, `maelie-labs/deltanet-tpu`, `atomic-ops` (`atomic_gdn2`), SemiAnalysis TPU RPA v3 (`seq_on_lane`) analysis.
