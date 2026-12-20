# 04 — Live TPU v6e-1 Telemetry (measured on Colab `tpu-v6e1`)

Session: `tpu-v6e1` = `tpu-v6e1-s-euw4a0-sab6q1gm374e` (Hardware `V6E1`, Variant `TPU`, Colab image `release-colab-external-images_20261217-060052_RC01`, region EU-W4). Allocated on hunter cycle 22/200 after ~1h08m of 503/502 "no capacity" responses (see §9). **Never stop this session.**

Everything below is **measured** unless marked *(theory)*. Raw outputs: [`raw/`](./raw/) (`probe_part1_results.json`, `probe_part2_results.json`, `probe_part3_out.txt`, `probe_part4_out.txt`). Scripts: [`probe_v6e1.py`](../../scripts/probe_v6e1.py) (suite), [`part2`](../../scripts/probe_v6e1_part2.py) (device-time GEMM, honest transfers), [`part3`](../../scripts/probe_v6e1_part3.py), [`part4`](../../scripts/probe_v6e1_part4.py) (overlap). Hunter: [`hunt_tpu_v6e1.py`](../../scripts/hunt_tpu_v6e1.py).

> [!IMPORTANT]
> **Version trap:** Colab ships **JAX/jaxlib 0.11.2 + libtpu 0.0.50 + Python 3.13.18**. The local `.venv` (where all kernels were tested in `interpret` mode) runs **JAX 0.12.1**. Anything that depends on a 0.12-only API must be guarded (see §6). Do **not** `pip install -U jax` on the VM without re-checking `libtpu` pairing.

## 1. Host system

| Item | Value |
|---|---|
| CPU | **AMD EPYC 9B14**, 44 logical (22 cores × 2 threads), 1 NUMA node |
| Host RAM | **172 GiB total, ~165 GiB available** (`free -h`); swap 0 |
| cgroup memory limit | `/sys/fs/cgroup/memory.max = max` (**no cap**; `memory.current` ≈ 0.65 GiB at idle) |
| Disk | `/` and `/content` overlay **226 GB, 21 MB used (≈226 GB free)**; `/tmp` same overlay; `/dev/shm` **85 GB** tmpfs |
| Python | 3.13.18 (GCC 13.3.0) |
| `LIBTPU_INIT_ARGS` | ` --xla_tpu_use_enhanced_launch_barrier=true` |
| Other TPU env | `TPU_ACCELERATOR_TYPE=v6e-1`, `TPU_CHIPS_PER_HOST_BOUNDS=2,2,1`, `TPU_ML_PLATFORM_VERSION=0.11.2`, `TPU_SKIP_MDS_QUERY=1`, `TPU_RUNTIME_METRICS_PORTS=8431..8434`, `COLAB_ENABLE_SSH=1` |

**Implication:** 165 GiB of RAM is large enough to hold *all* of NemoChonk-95B MXFP4 (44.6 GiB) **and** Qwen4 PLE FP8 (19.1 GiB) pinned at once; RAM is not the constraint on this VM — PCIe/H2D is. (The VM RAM is a property of this allocation; the Colab docs promise nothing — re-run `trill doctor` each session.)

### Installed packages (Colab image)

`jax 0.11.2`, `jaxlib 0.11.2`, `libtpu 0.0.50`, `flax 0.11.2`, `optax 0.2.9`, `orbax-checkpoint 0.12.13`, `safetensors 0.8.0`, `transformers 5.24.1`, `huggingface-hub 1.33.0`, `tokenizers 0.23.3`, `torch 2.14.1+cpu`, `numpy 2.4.6`, `scipy 1.16.3`, `einops 0.8.2`, `chex 0.1.90`, `numba 0.68.1`, `ml-dtypes 0.7.0`, `accelerate 1.16.0`, `sentencepiece 0.2.3`, `uv` CLI 0.13.17.
**Not installed:** `tokamax`, `tpu-inference`, `qwix`, `vllm`, `torch-xla`, `hf-transfer`, `tiktoken`, `aqt`, `jaxtyping`, `tunix`. (`HF_TOKEN` Colab-secret is unavailable from `colab exec`; all 4 target repos are ungated so no token needed.)

## 2. TPU device

| Item | Value |
|---|---|
| `jax.devices()` | `[TPU_0(process=0,(0,0,0,0))]`, `device_kind = "TPU v6 lite"`, 1 device |
| HBM `bytes_limit` | **33,546,042,880 B = 31.242 GiB** (`largest_free_block` 33,545,988,608 B at start; ~54 KB in use) |
| `memory_kind`s | `device`, `pinned_host`, `unpinned_host` all work with `SingleDeviceSharding`; `jax.memory.Space = {Any, Device, Host}` |
| Persistent XLA cache | `jax.config.update("jax_compilation_cache_dir", ...)` accepted |
| `pltpu.get_tpu_info()` | `chip v6e, gen 6, 1 core, 128 lanes × 8 sublanes, 2 MXU (256-col), VMEM 134,217,728 B (128 MiB), SMEM 1,048,576 B (1 MiB), CMEM 0, HBM 34.4e9 B, 1.64 TB/s, bf16 920 T, int8 1840 T, fp8 920 T, int4 3680 T, SparseCore: 2 cores × 16 subcores × 8 lanes, 256 KiB VMEM, DMA granule 32 B` |

## 3. HBM streaming bandwidth (peak 1,640 GB/s)

Elementwise kernels, bf16, large buffers (256 MiB–2 GiB), median of steady state:

| Op (traffic) | Median GB/s | Best GB/s | % of 1.64 TB/s |
|---|---|---|---|
| copy (1R+1W) | 1,205–1,218 | 1,363 | 74% |
| `x+1` (1R+1W) | 1,209–1,319 | 1,368 | 74–80% |
| triad `a*x+y` (2R+1W) | 1,072–1,292 | **1,411** | 65–79% (best 86%) |
| RMSNorm h=4096 (fp32 internal) | **768–875** | 940 | 47–53% |

* **Practical roof for XLA-generated streaming ≈ 1.2–1.3 TB/s (≈75%).** Use **1.2 TB/s** when computing MBU targets; 1.64 TB/s is a theoretical ceiling nothing reached.
* RMSNorm is ~35% slower than a plain copy → fuse it into neighbouring matmul prologues/epilogues in Pallas (never a separate HBM pass) — each separate fp32-internal norm over a `[B,4096]` activation is negligible at decode but the 0.8 TB/s ceiling matters for prefill.

## 4. MXU GEMM throughput

Two methods because naive `jit` timing hits a **~25–40 µs per-call dispatch floor** that dominates small GEMMs:

* **Method 1** (`probe_v6e1.py`): standalone `jit` per shape — valid only where kernel time ≫ 40 µs (large M).
* **Method 2** (`part2`): `lax.scan` over ~1 GiB of *distinct* stacked weights → true device time, weights streamed from HBM each iteration (no dispatch floor). **Use Method 2 for decode; Method 1/large-M for compute-bound peaks.**

### 4.1 Compute-bound peaks (measured)

| dtype | Peak measured | Shape / M | % of spec | Note |
|---|---|---|---|---|
| **BF16** (f32 acc) | **797 TFLOPS** (scan: 763 for `s4→bf16`) | 4096×14336, M=2048 | 87% of 920 | M=1024 → 753 |
| **INT8** (i32 acc) | **1,486 TOPS** | 4096×14336, M=1024 | 81% of 1,840 | M=512 → 1,380; M=2048 4096² → 1,185 |
| **FP8 e4m3 × e4m3** | **580 TFLOPS** | 4096², M=1024 | 63% of 920 | **slower than BF16**; collapses to 26–260 TFLOPS in scan context for M≥128 (XLA fp8 dot path is poor) |
| W4A16 via XLA (`jnp.int4`→bf16 convert→dot) | 763 TFLOPS @M=2048 | 4096×14336 | — | see §4.3 |

**FP8 verdict (confirms research #6/#10):** FP8 gives **no compute advantage** on v6e and the current XLA lowering is erratic. FP8 is useful only as a *storage* format (halves HBM bytes) and must be dequantized to BF16/INT8 before the MXU — or just requantize FP8 checkpoints to INT8/W4. Do **not** rely on `dot(fp8, fp8)`.

### 4.2 Decode regime — device time per GEMM (Method 2, weights from HBM)

`µs per matmul` / effective weight-stream GB/s. Weight bytes per matrix: bf16 2·K·N, int8 K·N, s4 K·N/2.

| K×N | dtype | M=1 | M=8 | M=64 | M=256 | M=1024 |
|---|---|---|---|---|---|---|
| **4096×4096** (32 MiB bf16) | bf16 | 29.5 µs (1,136) | 29.5 µs | 30.1 µs | 32.9 µs | 54.0 µs |
| | int8 weights, int8 acts (W8A8) | 19.4 µs (867) | 19.3 µs | 18.6 µs | 56 µs ⚠ | 70.8 µs ⚠ |
| | int8 weights → bf16 (**W8A16**) | **20.2 µs** (832) | 19.7 µs | 19.8 µs | 25.0 µs | 51.5 µs |
| | native `jnp.int4` → bf16 (**W4A16-XLA**) | 22.7 µs | **17.4 µs** | 19.7 µs | 24.1 µs | 52.4 µs |
| | fp8 e4m3 | 31.4 µs | 28.1 µs | 30.6 µs | 165 µs ⚠ | 203 µs ⚠ |
| **4096×14336** (112 MiB bf16) | bf16 | 101.4 µs (1,158) | 99.3 µs | 101.4 µs | 105.9 µs | 181.6 µs |
| | W8A8 | 59.0 µs (996) | 59.3 µs | 59.0 µs | 195 µs ⚠ | 230 µs ⚠ |
| | W8A16 | 67.8 µs | 63.7 µs | 62.1 µs | 76.9 µs | 189 µs |
| | **W4A16-XLA (s4)** | 73.5 µs (M=1) | **48.8 µs** | 55.7 µs | 67.3 µs | 171.9 µs |
| **2048×1024** (MoE expert-size, 4 MiB bf16) | bf16 | 5.8 µs | 5.0 µs | 5.25 µs | 6.5 µs | 12.1 µs |
| | W8A16 | 4.7 µs | 3.6 µs | 3.8 µs | 5.1 µs | 9.9 µs |
| | W4A16-XLA | 4.5 µs | 3.4 µs | 3.7 µs | 4.6 µs | 9.6 µs |

⚠ = XLA picked a bad schedule inside `scan` for int8×int8 / fp8 at M≥128 (3× slower than the standalone 40 µs call of Method 1). Treat W8A8 / fp8 numbers at M≥128 in this table as *XLA-lowering artefacts*, not hardware limits — standalone calls reach 1.4–1.5 POPS (§4.1). **Practical takeaway: do not assume `jnp.dot(int8,int8)` inside `scan`/`while` is MXU-optimal; verify in the real graph or use the Pallas kernel.**

Decode-regime facts:

* **Dense BF16 decode weight-streaming = 1.14–1.18 TB/s ≈ 70–72% of 1.64 TB/s**, flat from M=1 to **M≈64** (time constant) → batch up to **64 tokens is free** (spec-decode K up to ~64 verifies for the cost of 1). Memory→compute crossover (time starts rising) is **M≈128–256** for 4096² and **M≈256–512** for 4096×14336 — *lower* than the 560 FLOP/B theoretical ridge because achievable BW is 70% of peak and matmul efficiency 85%.
* **INT8 weights (W8A16/W8A8) = 1.5× faster than BF16** at decode (59–68 µs vs 101 µs on 4096×14336).
* **XLA-native `jnp.int4`→bf16 dot is only ~2.0× faster than BF16** on the large FFN matrix (48.8 vs 99 µs) and 1.7× on 4096² — i.e. an effective weight stream of only **~0.6 TB/s** (29 MB / 49 µs), **2× short of the 4× ideal** (4096×14336 W4 at 1.2 TB/s ≈ 25 µs). That gap is the headroom for a hand-written Pallas W4 kernel, but the XLA s4 path is a **solid baseline fallback** and **requires no custom code**.
* **Manual `uint8`-nibble unpack in plain XLA is a trap** (probe part 1): `(wp & 15) − 8`, `(wp >> 4) − 8`, stack, scale-multiply, dot → **133–162 µs for 4096²** (53–112 GB/s) = **4.5–5.5× slower than dense BF16 (29 µs)** because XLA materialises the unpacked bf16 weights. Never ship that; use `jnp.int4` dtype or the Pallas in-VMEM kernels.
* Small MoE-expert GEMMs (2048×1024): ~3.5–5 µs device time each. Running 8 experts/token/layer ⇒ launch-/dependency-bound, not bandwidth-bound; keep experts in a **single grouped (ragged_dot/Megablox) call**.

### 4.3 Roofline summary for decode (single matrix 4096×14336)

| scheme | µs | vs BF16 |
|---|---|---|
| BF16 | 100 | 1.0× |
| W8A16 (XLA) | 62–68 | 1.5–1.6× |
| W8A8 (XLA, scan, M≤64) | 59 | 1.7× |
| **W4A16 (XLA s4)** | **49** | **2.0×** |
| ideal W4 @ 1.2 TB/s | ~25 | 4.0× *(theory, needs Pallas)* |

## 5. Host RAM ↔ HBM transfers (**critical for Maya/Basalt tiering**)

PCIe path measured through `jax.device_put` / jit `out_shardings`. All numbers: *honest* (fresh arrays; the first probe's `device_get` numbers were invalid because JAX caches the host copy — ignore them).

### 5.1 Host → HBM

Sync latency = one blocking transfer; pipelined = back-to-back async (probe part 1).

| Payload | pageable `numpy` → HBM | **`pinned_host` → HBM** | pinned, pipelined (async) |
|---|---|---|---|
| 16 KB (PLE slice) | 116 µs | **103 µs** | ~43 µs (0.38 GB/s) |
| 256 KB | 136 µs (1.9 GB/s) | 116 µs (2.3 GB/s) | 45 µs |
| 4 MB | 403 µs (10.4 GB/s) | **272 µs (15.4 GB/s)** | 149 µs (28.1 GB/s) |
| **16 MB (one MoE expert)** | 1,395 µs (12.0 GB/s) | **725 µs (23.2 GB/s)** | **597 µs (28.1 GB/s)** |
| 64 MB | 6,007 µs (11.2 GB/s) | 2,524 µs (26.6 GB/s) | 2,527 µs |
| 256 MB | 24.8 ms (10.8 GB/s) | **9.69 ms (27.7 GB/s)** | 9.69 ms |

* **Sustained pinned→HBM = ~27.7 GB/s** (≈ 88% of PCIe Gen5 ×8 theory 31.5 GB/s), **only 1/43 of HBM bandwidth.** Pageable numpy memory caps at **~11–12 GB/s** → *always stage into `pinned_host` first* (2.4× faster). `device_put(pinned, device)` ≈ jit identity copy (same speed).
* Latency floor ≈ **100 µs sync / ~45 µs pipelined** — the 16 KB PLE slice is latency-, not bandwidth-bound.
* **Cost table @ 27.7 GB/s:** Mistral-5 MXFP4 expert (3.19 MiB) ≈ **0.12–0.2 ms** (small-transfer efficiency applies, ~15 GB/s at 4 MB); Qwen4 INT4 expert ≈ 1.0 MiB ≈ 70–100 µs; full active set of Mistral-5 if *all* missed (892.5 MiB/token) ≈ **33 ms/token**; one 16 MB payload ≈ 0.6–0.7 ms.
* **CPU PLE path (Qwen4):** NumPy gather of 8 rows×4096 int8→fp16 = **91 µs**; gather + H2D = **181 µs** per step (single-threaded, ≈ per-token latency of the host PLE route; fully hideable behind a ≥0.2 ms decode step).

### 5.2 HBM → Host (**slow — design around it**)

| Path | 256 KB | 4 MB | 16 MB | 64 MB | 256 MB |
|---|---|---|---|---|---|
| HBM → `pinned_host` (jit out_shardings) | 0.30 GB/s | 0.73 GB/s | 0.52 GB/s | 1.07 GB/s | 1.82 GB/s |
| HBM → NumPy (fresh array, `np.asarray`) | 1.6 GB/s | 6.2 GB/s | 5.7 GB/s | 2.6 GB/s | 1.7 GB/s |
| `copy_to_host_async()` + `np.asarray` (part 3) | 4.8 GB/s @1 MB | — | **8.7 GB/s** | — | 1.6 GB/s @128 MB |

D2H is **3–15× slower than H2D** and erratic. **Do not plan any HBM→host offload on the hot path** (KV spill, expert write-back). Keep host tiers **read-only** (experts, PLE), and move only tiny results (logits/token ids ≈ 64 KB → ~117 µs) back per step. Per-step token readback latency ≈ **0.12–0.14 ms** — fuse N decode steps per host sync (`continue_decode` loop) to amortise.

### 5.3 DMA ↔ compute overlap (**measured; ordering matters!**)

Setup: ~33 ms dependent BF16 GEMM chain (835 TFLOPS, `lax.scan` of 200 4096³ matmuls) vs pinned→HBM transfers issued from a background Python thread.

| Scenario | compute | DMA time (vs alone) | total | verdict |
|---|---|---|---|---|
| 16 MB × 16 (9.7 ms alone), **compute enqueued first** | 32.92 ms (**+0.1%**) | 9.80 ms (+1.3%), 27.4 GB/s | 32.93 ms (= compute alone; serial would be 42.6) | **100% hidden** |
| 64 MB × 8 (19.2 ms alone), **compute first** | 32.94 ms (+0.1%) | 19.29 ms (+0.7%), 27.8 GB/s | 32.94 ms (serial 52.1) | **100% hidden** |
| 16 MB × 16, **DMA enqueued first**, then compute | 40.88 ms (+24%) | 9.8 ms | 40.9 ms (serial 42.6) | compute **waits** for queued DMAs |
| 64 MB × 8, **DMA first**, then compute | 52.2 ms (+59%) | 19.3 ms | 52.2 ms (serial 52.1) | **fully serialised** |
| inside one jit (`device_put` pinned→device + 4 GEMMs, 64 MB) | 0.16 ms / DMA 2.6 ms / both 2.67 ms | — | — | DMA-bound; XLA schedules the copy concurrently |

* **A transfer that is issued while a program is *running* proceeds at full speed and does not slow that program (compute +0.1%, DMA +0.7–1.3%).** HBM contention is negligible (28 GB/s vs 1.2–1.6 TB/s).
* **But a program enqueued *behind* an in-flight transfer on the same device waits for the transfer to finish** — a tiny decode GEMM issued right after an async 64 MB `device_put` took **2.53 ms** instead of ~0.14 ms (part 3). Hence host→HBM streaming does **not** overlap with the *next* step; it overlaps only with the step already executing when the DMA is enqueued.
* **Interleaved decode-loop test (`step` = 28 µs, one chunk per 4 steps):** 1 MB chunk → 53 µs/step (vs 28 µs), 4 MB → 56 µs, 16 MB → 151 µs — i.e. exposed cost ≈ `max(0, t_dma − t_step_running)` + queue wait; for **tiny** steps almost nothing is hidden.
* **Design rules that follow:**
  1. Enqueue step *N+1*'s prefetch DMA **immediately after dispatching step *N*** (not before). A 16 MB expert (0.6 ms) is fully hidden under any step ≥ 0.6 ms (all real 3B–7B-active MoE steps at 27 layers are ≥ 1 ms).
  2. Chunk prefetches to **≤ the running step's duration** (≈ 4–16 MB) so the next program never waits long.
  3. Issue prefetches from a **dedicated thread** (GIL released inside PJRT), double-buffered into a fixed `[S_hot, …]` slot array updated by a donated jit `dynamic_update_slice`.
  4. Budget: 27.7 GB/s × step_time = bytes you can prefetch per step (e.g. 1 ms → ~27 MiB ≈ 8 MXFP4 Nemo experts ≈ 1 layer's top-10 misses).

## 6. Pallas / Mosaic TPU capability (JAX 0.11.2)

| API | Present? |
|---|---|
| `pl.pallas_call`, `pl.BlockSpec`, `pl.when`, `pl.run_scoped`, `pl.Buffered`, `pl.Element`, `pl.BoundedSlice`, `pl.Indirect`, `pl.CostEstimate` | ✅ (note: `pltpu.BlockSpec` and `pltpu.run_scoped` **absent** → use `pl.*`) |
| `pltpu.PrefetchScalarGridSpec`, `pltpu.CompilerParams` (✅; `MosaicCompilerParams` ❌), `pltpu.emit_pipeline` (+ `_with_allocations`, `_with_async_prefetch`), `pltpu.make_async_copy`, `pltpu.async_copy`, `pltpu.sync_copy`, `pltpu.async_remote_copy`/`make_async_remote_copy` | ✅ |
| `pltpu.MemorySpace` members | **`VMEM, VMEM_SHARED, SMEM, CMEM, SEMAPHORE, HBM`** — **no `HOST`, no `ANY` on `pltpu`** (`pl.ANY`, `pl.HOST` exist as top-level `pl` symbols) |
| `pltpu.SemaphoreType.DMA`, `pltpu.VMEM/SMEM/HBM/CMEM`, `pltpu.bitcast`, `pltpu.roll`, `pltpu.load/store`, `pltpu.prng_seed`, `pltpu.reciprocal`, `pltpu.stochastic_round`, `pltpu.einshape` | ✅ |
| **`pltpu.unpack_elementwise` / `pltpu.pack_elementwise`** | ✅ (low-precision pack/unpack primitives for W4/W2) |
| MXU low-level: `pltpu.matmul_push_rhs / matmul_acc_lhs / matmul_pop / matmul_lhs_fifo` | ✅ (explicit MXU control) |
| `pltpu.CoreType` | `TC, SC_SCALAR_SUBCORE, SC_VECTOR_SUBCORE` (SparseCore programmable) |
| `pltpu.InterpretParams`, `set_tpu_interpret_mode`, `force_tpu_interpret_mode` | ✅ |
| `pltpu.get_tpu_info()` | ✅ (values in §2) |
| `jax.experimental.pallas.ops.tpu.*` | `megablox` (`gmm`, `make_group_metadata`), **`ragged_paged_attention`** (single version; **no `_v3`**), `paged_attention`, `flash_attention`, `splash_attention`, `matmul`, `all_gather`, `random`, `example_kernel` |
| `jax.lax.ragged_dot` | ✅ |
| `jax.experimental.compute_on` | ❌ missing (use `jax.device_put(..., memory_kind=…)` + `out_shardings` for host offload) |

Functional tests **PASS on v6e**: Pallas BlockSpec vec-add (1024×128 bf16) and tiled bf16 matmul (512³, `dimension_semantics=("parallel","parallel","arbitrary")`, `pl.when` accumulator init, max_err 0.0).

**Pallas host-memory DMA:** `pl.pallas_call` with `in_specs=[BlockSpec(memory_space=pl.HOST)]` and `make_async_copy(host_ref → VMEM)` → **`FAILED_PRECONDITION: Unimplemented DMA from host to vmem`** on libtpu 0.0.50. `pl.ANY`+VMEM scratch → Mosaic "Failed to convert a memory space". HOST→HBM variant failed at trace time (`jnp` op on a host-space ref). **Conclusion: no in-kernel host→HBM/VMEM DMA on this stack; tiered MoE must use XLA-level `device_put(pinned_host → device)`** (which works inside `jit` too: `jit-internal pinned->device device_put` PASS).

**Impact on already-written kernels:** the `audit-pallas-tpu` tests used JAX 0.12.1 interpret mode; on 0.11.2 re-verify `pltpu.InterpretParams(detect_races=…)` kwargs, `CompilerParams(vmem_limit_bytes=…)`, `pltpu.SemaphoreType.DMA((n,))` shape syntax, and any use of `pl.HOST`/`pltpu.MemorySpace.HOST`. `ragged_paged_attention_v3` is **not importable** — our own `trill.kernels.paged_attention` (RPA v3-style) is the path.

## 7. HuggingFace network & repos

Metadata via `HfApi.model_info(files_metadata=True)` — all **accessible, ungated, no token**:

| Repo | Files | `.safetensors` | Total |
|---|---|---|---|
| `Qwen/Qwen4-35B-A3B-FP8` | 55 | 33 | **60.2 GB = 56.07 GiB** |
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | 10 | 4 | **63.33 GB = 58.98 GiB** |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | 18 | 5 | **17.43 GB = 16.23 GiB** |
| `meta-models/Muse-Glimmer-1.5-30B-INT4` | 17 | 4 | **16.05 GB = 14.95 GiB** |

**Download speed (single HTTP stream, 256 MiB range of a Qwen4 shard):** 256 MiB in **2.22 s = 121 MB/s (0.97 Gbps)**. Single-stream ETAs: Qwen4-FP8 ≈ **8.3 min**, Nemo ≈ **8.7 min**, Muse-NVFP4 ≈ 2.4 min, Muse-INT4 ≈ 2.2 min. Parallel shard downloads (`hf_transfer` not installed; `pip install hf_transfer`, `HF_HUB_ENABLE_HF_TRANSFER=1`) may be faster — **untested**. Disk is plentiful (226 GB) so cache directly under `/content/models/` and keep the original shards; use `.trill` repacked cache only to speed re-loads within a session (VM is ephemeral — everything is lost on release).

## 8. What this changes in the design (action items)

| # | Finding | Action |
|---|---|---|
| 1 | Colab = **JAX 0.11.2/libtpu 0.0.50**, local = 0.12.1 | Add 0.11.2 CI-style smoke (`trill doctor`, kernel smoke tests) on the live VM **before** model work; guard 0.12-only APIs (`InterpretParams` kwargs etc.) |
| 2 | Usable HBM = **31.242 GiB** (33.546 GB) | Budget ≤ ~29 GiB incl. XLA temp + KV; the `HBM gauge 31.25 GiB` in the dashboard is correct |
| 3 | Realistic stream BW ≈ **1.2 TB/s** dense bf16 (1.14–1.18 in GEMM), not 1.64 | Compute MBU vs 1.2 TB/s; set decode-roof from there |
| 4 | **FP8 compute is no faster than BF16** (and erratic) | Re-encode Qwen4 FP8 experts → INT4/INT8; keep FP8 only as storage (PLE tables host-side); never `dot(fp8,fp8)` |
| 5 | **Plain-XLA nibble unpack = 4.5–5.5× slower than BF16** | Use `jnp.int4` (2× faster than bf16 for free) as fallback; custom Pallas W4 kernel with `pltpu.unpack_elementwise` should target ~25 µs on 4096×14336 |
| 6 | **Batch ≤ 64 tokens/step costs the same as 1** | MTP/DFlash spec-verify windows up to 32–64 are free; set default `K` high; chunked-prefill/decode mixing up to ~128 tokens is also "free" |
| 7 | Dense BF16 `M=1` 4096²: **29.5 µs**; ~25–40 µs XLA dispatch floor per standalone op | Everything per-step must be in **one jitted program**; the 28-layer decode step cannot be a Python loop of ops |
| 8 | Pinned H2D = **27.7 GB/s**, pageable = 11 GB/s | All host tiers (`pinned_host` only); preallocate pinned pools at startup; never `np→device` on the hot path |
| 9 | Compute **enqueued behind** a DMA waits for it; DMA enqueued **during** a running step is free | Issue prefetch right *after* dispatching step N; ≤ step-duration chunks; dedicated prefetch thread |
| 10 | **D2H is 0.5–9 GB/s** and ~120 µs latency | No write-back tiers; fuse ≥8 decode steps per host sync; return token ids not logits |
| 11 | No in-kernel host DMA in Pallas on this libtpu | Tiered MoE = XLA `device_put` + donated slot write; Pallas only reads HBM slot pool |
| 12 | 165 GiB host RAM, no cgroup cap | Both Qwen4 PLE (19.1 GiB) and Nemo MXFP4 pool (44.6 GiB) fit pinned simultaneously; 85 GB `/dev/shm` available for fast cross-process caches |
| 13 | HF 121 MB/s single stream | First load ≈ 8–9 min for the 56–59 GiB repos; prefetch the download while XLA-compiling buckets |

## 9. Allocation log (Colab TPU availability, `COLAB_CLI_ASSIGN_RETRIES=0`)

* Account: 632.8 compute units, 0 active before; auth OK (`oauth2`, all scopes). `--public-api` returns **403** (use default tunnel API).
* `COLAB_CLI_REQUEST_TIMEOUT=180`: 4 cycles → "Allocation request … timed out". With **300 s**: cycles 1–10 returned **HTTP 503 in ~4 s** (no capacity), cycles 11–21 held ~4 min then **HTTP 502**, **cycle 22 (15:05:20→15:08:36) succeeded** (~3 min 16 s allocation). Total hunt: ~1 h 08 m (14:00→15:08 local).
* Allocate takes up to ~3+ min *when capacity exists*; a 503 in seconds = none. Hunter cadence 25–60 s is polite and sufficient. Re-running `python scripts/hunt_tpu_v6e1.py` re-adopts/verifies an existing session.

## 10. Reproduce

```
colab exec -s tpu-v6e1 -f tpu-engine/scripts/probe_v6e1.py          # full suite (~3.5 min)
colab exec -s tpu-v6e1 -f tpu-engine/scripts/probe_v6e1_part2.py    # device-time GEMM + honest xfers (~2.7 min)
colab exec -s tpu-v6e1 -f tpu-engine/scripts/probe_v6e1_part3.py    # latency penalty, D2H async, pallas host
colab exec -s tpu-v6e1 -f tpu-engine/scripts/probe_v6e1_part4.py    # 33 ms compute vs DMA overlap
```

Known measurement caveats: (1) part-1 `device_get_to_numpy` rows are cached copies (invalid); (2) part-1 small-GEMM latency is dispatch-floor-bound (use part 2); (3) part-3 "long compute" was hoisted by XLA (invalid; part 4 is the valid overlap test); (4) W8A8/fp8 GEMM at M≥128 inside `scan` are XLA-schedule artefacts (§4.2 ⚠).
