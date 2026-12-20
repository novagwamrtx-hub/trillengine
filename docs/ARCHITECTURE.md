# TrillEngine (`trill`) — Master Architecture & Interface Contract

> **Target:** Single-chip **Google Colab TPU v6e-1 (Trillium)** — 31.25 GiB usable HBM, 1,638 GB/s HBM BW, 2× `256×256` MXUs (918 TFLOPS BF16/FP8, **1,836 TOPS INT8**), 128 MiB VMEM, 1 MiB SMEM, 3rd-gen SparseCore, PCIe Gen5 x8 (~20–32 GB/s uni), large Colab Host DRAM.
>
> **Synthesis:** Project Maya (tiered heat-decay eviction, coalesced DMA, STRP profiles, host PLE, integer-native quant) + Basalt (calibrated GPTQ, row-tagged window continuous batching, DFlash-2/MTP `DraftPolicy`, 8-way LRU PLE `RowCache`, `/pause`+`/wake` ops) + vLLM-TPU (Pallas RPA v3 `seq_on_lane`, Megablox GMM, Blockwise QMM, GDN v3, StreamIndex Top-K, APC v1 Merkle prefix cache, static shape bucketing + persistent XLA cache, `continue_decode` fused loop).

---

## 1. Repository Layout (`C:\Users\novag\.t3\projects\local-ai\tpu-engine\`)

```
tpu-engine/
├── pyproject.toml
├── docs/
│   ├── ARCHITECTURE.md                 # This contract
│   └── research/                       # Completed Phase 1 verified specs & configs
├── scripts/
│   ├── hunt_tpu_v6e1.py                # Polite Colab TPU v6e-1 allocator/adopter
│   ├── probe_v6e1.py                   # Live TPU v6e-1 microbenchmark telemetry
│   └── colab_deploy.py                 # Sync, install, compile, test & benchmark on tpu-v6e1
├── src/trill/
│   ├── __init__.py
│   ├── config.py                       # EngineConfig, ModelConfig, QuantConfig, RuntimeEnv (libtpu flags)
│   ├── kernels/                        # Owner: build-kernels
│   │   ├── __init__.py
│   │   ├── quant_matmul.py             # W4A16 / W4A8-INT8 / Muse-INT4 / NVFP4 / MXFP4 / FP8-b128 / W2 Pallas + JAX ref
│   │   ├── paged_attention.py          # RPA v3 (DECODE/PREFILL/MIXED, seq_on_lane INT8/BF16 KV, SWA, NoPE, Sparse top-k)
│   │   ├── gdn.py                      # Gated DeltaNet & GDP (H=3 Householder) chunkwise WY prefill + fused decode + MTP rollback
│   │   ├── moe.py                      # Resident Megablox/GMM + Indirect-Slot Tiered MoE (slot_map in SMEM), SwiGLU & ClampedReLU2
│   │   └── sparse_indexer.py           # StreamIndex Top-K for Qwen4 QSA (compress-4) & Mistral 5 DSA (token-level) + MTP index sharing
│   ├── memory/                         # Owner: build-memory-weights
│   │   ├── __init__.py
│   │   ├── kv_pool.py                  # Hybrid Uniform Page Pool + APC v1 SHA-256 Merkle prefix cache (KV + GDN/GDP + SWA)
│   │   ├── expert_tier.py              # Maya HeatTable + LRU-window + hysteresis + coalesce + STRP v1 + pinned_host + static HBM slots
│   │   └── ple_host.py                 # Qwen4 SplitMix64 XOR bigram/trigram + 128-shard host table + Basalt 8-way LRU RowCache
│   ├── weights/                        # Owner: build-memory-weights
│   │   ├── __init__.py
│   │   ├── quantizer.py                # Basalt weighted-scale + damped Cholesky GPTQ -> TPU W4/INT8/W2 uint32-packed
│   │   └── loader.py                   # Streaming safetensors loader (Muse INT4/NVFP4, Qwen4 FP8, NemoChonk MXFP4) + .trill cache
│   ├── models/                         # Owner: build-models
│   │   ├── __init__.py
│   │   ├── base.py                     # ModelBase, ForwardInput (row-tagged window), ForwardOutput, ModelState PyTrees
│   │   ├── muse_glimmer.py             # Muse Glimmer 1.5 (30B) + DFlash-2 5L drafter
│   │   ├── qwen4.py                    # Qwen4-35B-A3B (4-stream HC, 30 GDN, 10 QSA, 256E MoE, PLE, 1L MTP)
│   │   └── mistral5.py                 # Mistral 5 Nano (3-stream WideRes, 32 GDP H=3, 8 DSA MQA, 28 Latent MoE, 4 Dense, MTP-3)
│   ├── runtime/                        # Owner: build-runtime
│   │   ├── __init__.py
│   │   ├── sampler.py                  # Bit-identical row-ordered sampler (greedy, temp, top_p, top_k, min_p, presence_penalty)
│   │   ├── spec_decode.py              # MTP + DFlash-2 + Suffix drafter + Basalt DraftPolicy + KV/GDN rollback + vocab shortlists
│   │   ├── scheduler.py                # Continuous batching, chunked prefill, row-tagged window builder, async host reconciliation
│   │   └── engine.py                   # TrillEngine: static buckets, XLA persistent cache, continue_decode loop, donate_argnums
│   ├── server/                         # Owner: build-server
│   │   ├── __init__.py
│   │   ├── parsers.py                  # Streaming parsers: Qwen4 (<think> + XML tools), Muse (ATEM XML + effort), Mistral 5
│   │   ├── dashboard.py                # Embedded lightweight live HTML telemetry dashboard
│   │   └── api.py                      # FastAPI server: OpenAI /v1/chat, /v1/completions, /v1/responses; Anthropic /v1/messages; /pause, /wake, /metrics
│   └── cli.py                          # Owner: build-server: trill doctor | serve | bench | convert
└── tests/                              # Every owner adds unit + parity tests for their modules!
```

---

## 2. Shared Data Contracts (PyTrees & Types)

Every component MUST honor these canonical interfaces so modules compose with zero glue hacks:

### 2.1 Quantized Tensor Containers (`trill.kernels.quant_matmul`)
All quantized weight containers are registered JAX PyTrees (`@jax.tree_util.register_pytree_node_class`):
- `QuantizedLinear`:
  - `scheme: str` — one of `"bf16"`, `"int8_row"`, `"fp8_b128"`, `"muse_int4_g256"`, `"w4_g128"`, `"nvfp4_g16"`, `"mxfp4_g32"`, `"w2_g128"`
  - `weight: jax.Array` — packed storage (`uint32` or `uint8` or `int8` or `bfloat16` or `float8_e4m3fn`)
  - `scale: jax.Array | None` — group/row/block scale (`bfloat16`, `float16`, `float32`, or `uint8` E8M0)
  - `offset: jax.Array | None` — zero-point / fractional offset (for `muse_int4_g256` & asymmetric W4/W2)
  - `global_scale: jax.Array | None` — scalar `weight_scale_2` (for `nvfp4_g16`)
  - `out_features: int`, `in_features: int`, `group_size: int`
- Canonical function: `quant_matmul(x: jax.Array, w: QuantizedLinear, *, mode: Literal["auto", "pallas", "jax"] = "auto", prefer_int8_mxu: bool = False) -> jax.Array`
  - `x`: `[..., K]` (typically `[T, K]` BF16) → returns `[..., N]` BF16.
  - On TPU (`jax.default_backend() == "tpu"`), `"auto"` dispatches to Pallas v6e kernel (W4A16 for `T <= 144`, W4A8-INT8 `acc=int32` for `T >= 256` when `prefer_int8_mxu=True`); on CPU/tests, `"auto"` cleanly uses exact pure-JAX reference math (matching Pallas bit-for-bit / `<1e-2` BF16 tolerance!).

### 2.2 Row-Tagged Window & Cache State (`trill.models.base`)
Inspired by Basalt's `batching.md` + vLLM-TPU's RPA v3:
- `WindowBatch` (JAX PyTree):
  - `token_ids: i32[T_pad]` — flat concatenated token IDs for all active segments (padded to static bucket `T_pad`)
  - `positions: i32[T_pad]` — per-token position indices (or `[3, T_pad]` for Qwen4 M-RoPE)
  - `seq_ids: i32[T_pad]` — which request slot `0..B_max-1` owns each row (`-1` for padding rows)
  - `cu_q_lens: i32[B_max + 1]` — cumulative query lengths per active segment
  - `kv_lens: i32[B_max]` — total KV length *after* appending current segment
  - `block_tables: i32[B_max, MAX_PAGES]` — physical page indices in unified KV pool
  - `distribution: i32[3]` — `[decode_end, prefill_end, mixed_end]` for RPA v3
  - `ple_embeddings: bf16[T_pad, 2048] | None` — Host-gathered PLE rows for Qwen4 (None for Muse/Mistral)
  - `spec_num_draft: int` — `0` for normal decode/prefill, `K` for speculative verify
  - `cached_sparse_indices: i32[N_sparse_layers, T_pad, TOP_K] | None` — optional reused indices for `index_share_for_mtp_iteration`
- `HybridCacheState` (JAX PyTree, mutated in-place via `donate_argnums`):
  - `kv_pages: jax.Array` — `[num_attn_layers, num_pages, page_size, ...]` (32-bit packed `seq_on_lane` for INT8/FP8/BF16, or `fp8_ds_mla` packed bytes for Mistral 5)
  - `kv_scales: jax.Array | None` — per-group/per-page scales when KV is INT8/INT4/FP8
  - `indexer_k_pages: jax.Array | None` — compressed (Qwen4 compress-4) or token-level (Mistral 5) indexer K cache + tail buffer
  - `ssm_states: jax.Array | None` — `[num_recurrent_layers, B_max, H, d_k, d_v]` FP32 (GDN / GDP recurrent state)
  - `conv_states: jax.Array | None` — `[num_recurrent_layers, B_max, C_conv, K_conv - 1]` BF16 (causal conv1d ring)
  - `swa_pos: i32[B_max] | None` — circular ring cursor for Muse Glimmer SWA-2048 layers
- `TieredExpertSlots` (JAX PyTree, mutated in-place via `donate_argnums` for spilled MoE like Mistral 5):
  - `slot_weights: jax.Array` — static HBM pool `[L_moe, S_hot, ...]`
  - `slot_scales: jax.Array | None` — matching scales `[L_moe, S_hot, ...]`
  - `slot_map: i32[L_moe, E_total]` — maps `(layer, expert_id) -> slot_idx` (`-1` if resident only in pinned Host RAM)
- `ForwardOutput` (JAX PyTree):
  - `logits: f32[T_pad, V]` (or sliced to active query tail rows `[N_sample, V]`)
  - `hidden_states: bf16[T_pad, D]` — last-layer (or selected target layers `[len(target_layer_ids), T_pad, D]` for DFlash-2!)
  - `cache_state: HybridCacheState`
  - `candidate_ssm_states: jax.Array | None` — `[K+1, num_recurrent_layers, B_max, H, d_k, d_v]` for exact MTP rollback on GDN/GDP!
  - `sparse_indices: i32[...] | None` — exported for `index_share_for_mtp_iteration`
  - `routed_expert_ids: i32[L_moe, T_pad, TOP_K] | None` — exported for Host `HeatTable` tracking & miss detection!

### 2.3 TPU v6e-1 Hard Invariants (All Modules MUST Enforce)
1. **No GPU cargo-cult flags** — `config.py` sets `TPU_PREMAPPED_BUFFER_SIZE`, `LIBTPU_INIT_ARGS="--xla_tpu_scoped_vmem_limit_kib=65536"`, `JAX_COMPILATION_CACHE_DIR` (NEVER `XLA_PYTHON_CLIENT_MEM_FRACTION`).
2. **NO native 2× FP8 compute assumption on v6e** — default quantized compute is **W4A16 (decode)** and **W4A8-INT8 / W8A8-INT8 (`acc=int32`, prefill)**.
3. **Static shapes everywhere inside `jax.jit`** — pad token counts to buckets `(1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)` and batch slots to `(1, 4, 8, 16, 32, 64)`.
4. **CPU-testable with zero TPU required for unit/parity tests** — every Pallas kernel has a clean pure-JAX reference fallback that runs identically on Windows CPU JAX/NumPy AND verifies numerical parity against the Pallas TPU kernel on Colab `tpu-v6e1`!
5. **Exact model parity** — every model forward pass (`muse_glimmer.py`, `qwen4.py`, `mistral5.py`) MUST match the official reference modeling code in `docs/research/configs/_src/` on synthetic tiny configs (`<1e-3` FP32 / `<1e-2` BF16 max abs diff)!
