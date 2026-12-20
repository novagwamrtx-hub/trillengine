# Target Model Architectures & Checkpoints Specification (TPU v6e-1 Engine)

> **Scope:** Byte-level, tensor-level, and equation-level reference for all three target models running on a single **Google Colab TPU v6e-1 (Trillium, 32 GiB HBM + Host RAM)**.  
> **Verification basis:** Every number, shape, dtype, equation, and tensor name below was fetched directly from Hugging Face metadata/index files, **HTTP Range reads of all `.safetensors` headers** (zero multi-GB weight downloads), and the **official modeling source code** saved under [`configs/`](configs/).

---

## 0. Executive Comparison Matrix

| Property | **Qwen4-35B-A3B** | **Mistral 5 Nano (`NemoChonk`)** | **Muse Glimmer 1.5 (`30B`)** |
| :--- | :--- | :--- | :--- |
| **Primary HF Repo** | `Qwen/Qwen4-35B-A3B` (`-FP8`) | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | `meta-models/Muse-Glimmer-1.5-30B` (`-INT4`, `-NVFP4`) |
| **License / Gated** | `apache-2.0` / Public | Mistral 5 Ecosystem Open-Weight / Public | `apache-2.0` / Public |
| **Total Params (exact)** | **56.823 B** (35.038 B text + 20.481 B PLE + 0.859 B MTP + 0.447 B vis) | **~95.2 B** routed/shared/text (90.06 B routed exp + 5.03 B non-exp text + MTP + vis) | **29.777 B** (27.855 B text incl. 2.690 B emb/head + 1.922 B vis) |
| **Active Params / Token** | ~3 B | ~6.7 B | ~27.85 B (dense) |
| **Native Context Window** | **1,048,576** (1M) | **1,048,576** (1M) | **1,048,576** (1M) |
| **Disk Size (Official)** | BF16: **105.842 GiB** (33 shards)<br>FP8: **56.025 GiB** (33 shards) | Mixed MXFP4+BF16: **58.938 GiB** (4 shards) | BF16: **55.463 GiB** (12 shards)<br>NVFP4: **16.206 GiB** (5 shards)<br>INT4: **14.920 GiB** (4 shards) |
| **Layer Mix** | **40 layers**, 3:1 hybrid:<br>30 Gated DeltaNet + 10 QSA | **72 pattern slots** (`44` indexed layers):<br>32 GDP (`H=3`) + 8 DSA MQA + 28 MoE + 4 Dense | **52 layers**, 3:1 hybrid:<br>39 SWA-2048 (RoPE) + 13 Global (**NoPE**) |
| **Residual Topology** | **4-stream** Gated Residual Hyper-Connections (`hc_lowrank=256`) | **3-stream** Wide Residual with learnable retention | Standard single-stream + Centered pre/post RMSNorm |
| **FFN / Activation** | MoE 256E top-8 + 1 shared; SwiGLU (`silu`) | **Shortcut Latent MoE** 512E top-10 + 1 shared (`latent=768`); **non-gated tanh-clamped ReLU²** | Dense SwiGLU (`silu`), `I=19,968` |
| **Speculative Head / Draft** | Built-in **1-layer MTP** (`0.850 GiB` FP8 / `1.599 GiB` BF16) | Built-in **1-layer MTP**, depth=3 (`1.750 GiB` MXFP4+BF16) | Official **DFlash-2** 5-layer drafter (`1.74 GiB` NVFP4 / `5.16 GiB` BF16) |
| **Vision Encoder** | ViT 27L, `d=1152` (`0.832 GiB` BF16) | Pixtral 30L, `d=2048` (`3.049 GiB` BF16) | ViT-G/14 50L, `d=1536` (`1.54 GiB` INT4 / `1.61 GiB` NVFP4 / `3.58 GiB` BF16) |
| **KV+State @ 1M (quant)** | **5.997 GiB** (INT4 KV + FP8 idx) / 10.372 GiB (FP8) | **5.183 GiB** (`fp8_ds_mla` + FP8 idx) | **3.732 GiB** (Global NVFP4 / Local BF16) / **4.139 GiB** (INT4) |
| **32 GiB TPU v6e-1 Fit** | **YES — 100% text+experts in HBM** if experts quantized to INT4 (~21.2 GiB) + **PLE in Host RAM** (19.1 GiB FP8) | **NO at MXFP4** (44.6 GiB experts) → needs **HBM hot-expert cache + Host RAM streaming** OR **2-bit quant** (`24.92 GiB`) | **YES — ALL-IN-HBM natively!** (`13.38 GiB` INT4 text + `1.54 GiB` vis + `~1.7 GiB` DFlash-2 = **~16.6 GiB**!) |

---

## 1. Model 1: Qwen4-35B-A3B

### 1.1 Official Repos & Community Quants

| Repository | Format | Exact Shard Count | Exact Size | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `Qwen/Qwen4-35B-A3B` | BF16 safetensors | 33 | **105.842 GiB** (113.647 GB) | 1,466 tensors; `apache-2.0`; `transformers` `5.26.0.dev0` |
| `Qwen/Qwen4-35B-A3B-FP8` | FP8 (`F8_E4M3` block-128) + BF16 | 33 | **56.025 GiB** (60.157 GB) | 64,361 tensors; experts & PLE quantized to `F8_E4M3` |
| `unsloth/Qwen4-35B-A3B-GGUF` | Dynamic GGUF (`UD-IQ1_S` .. `Q8_0`) | 2–3/quant | 19.81 – 105.06 GiB | Shard 2 is separate ngram table (`10.73 GiB` in UD quants); also has `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (**0.22 GiB**) & `mtp-Q4_K.gguf` (**1.47 GiB**) |
| `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | GSQ-RCO mixed-precision GGUF | 2/quant | `Q4_K_S` shard 1: **19.49 GiB** | Separate `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (**20.27 GiB**) & `BF16` (**38.15 GiB**), `mmproj-BF16` (**0.84 GiB**) |
| `lmstudio-community/Qwen4-35B-A3B-MLX-{4,6,8}bit` | MLX safetensors | — | — | Also `jesdga/Qwen4-35B-A3B-Basalt` (NVFP4/Blackwell) |

### 1.2 Exact `config.json` Parameters (`Qwen4MoeForConditionalGeneration`)

Raw files: [`configs/Qwen__Qwen4-35B-A3B/config.json`](configs/Qwen__Qwen4-35B-A3B/config.json), [`configs/Qwen__Qwen4-35B-A3B-FP8/config.json`](configs/Qwen__Qwen4-35B-A3B-FP8/config.json), modeling source: [`configs/_src/modeling_qwen4_moe.py`](configs/_src/modeling_qwen4_moe.py).

- **Text Backbone:** `model_type="qwen4_moe_text"`, `vocab_size=248320` (padded), `tie_word_embeddings=false`, `hidden_size=2048`, `num_hidden_layers=40`, `max_position_embeddings=1048576`, `rms_norm_eps=1e-6`, `hidden_act="silu"`, `bos_token_id=248044`, `eos_token_id=[248046, 248044]`, `pad_token_id=248044` (gen config).
- **Hybrid Layer Schedule (`full_attention_interval=4`):**  
  `10 × [linear_attention, linear_attention, linear_attention, full_attention]`  
  - 30 Gated DeltaNet layers (`0..2, 4..6, ..., 36..38`)
  - 10 QSA full-attention layers (`3, 7, 11, 15, 19, 23, 27, 31, 35, 39`)
- **Gated DeltaNet (GDN):** `linear_num_key_heads=16`, `linear_key_head_dim=128` (`key_dim=2048`), `linear_num_value_heads=32`, `linear_value_head_dim=128` (`value_dim=4096`), `linear_conv_kernel_dim=4`, `output_gate_type="sigmoid"`, `mamba_ssm_dtype="float32"`.
- **Qwen Sparse Attention (QSA):** `num_attention_heads=16`, `num_key_value_heads=2` (GQA 8:1), `head_dim=256`, `attention_bias=false`, `indexer_budget=2048` tokens (512 compressed blocks), `indexer_compress_ratio=4`, `indexer_n_heads=4`, `indexer_kv_heads=1`, `indexer_head_dim=128`.
- **RoPE (M-RoPE interleaved):** `rope_type="default"`, `rope_theta=10_000_000`, `partial_rotary_factor=0.25` (**64 rotary dims**, 192 NoPE dims out of 256), `mrope_interleaved=true`, `mrope_section=[11, 11, 10]` (sum = 32 pairs = 64 dims).
- **MoE:** `num_experts=256`, `num_experts_per_tok=8`, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`, `norm_topk_prob=true` (config default), `router_aux_loss_coef=0.001`.
- **Hyper-Connections:** `hc_count=4`, `hc_lowrank=256` (residual stream width between layers = `4 × 2048 = 8192`).
- **PLE (Per-Layer N-gram Embedding):** `ple_layer_ids=[2]` (**1-indexed** → decoder `layer_idx=1`!), `ngram_size=3` (bigrams + trigrams), `heads_per_ngram=8` (16 total heads), `ngram_vocab_size_base=10_000_000`, `make_ngram_vocab_size_divisible_by=512`, `split_ngram_parts=128`, `ple_embed_dim=2048`, `ple_conv_kernel_size=4`, `seed=1234` (config default).
- **MTP:** `mtp_num_hidden_layers=1`, `mtp_use_dedicated_embeddings=false`, `mtp.layer_types=["full_attention"]`, `mtp.hybrid=true`, `mtp.rope_theta=10_000_000`.
- **Vision Encoder (`qwen4_moe_vision`):** `depth=27`, `hidden_size=1152`, `intermediate_size=4304`, `num_heads=16`, `hidden_act="gelu_pytorch_tanh"`, `patch_size=16`, `temporal_patch_size=2`, `spatial_merge_size=2`, `num_position_embeddings=2304`, `out_hidden_size=2048`. Special token IDs: `vision_start=248053`, `vision_end=248054`, `image_token=248056`, `video_token=248057`.

### 1.3 Exact Safetensors Byte Breakdown (BF16 vs FP8)

| Component | Exact Params | BF16 Repo (GiB) | BF16 Tensors | FP8 Repo (GiB) | FP8 Tensors | FP8 Dtypes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `MoE_routed_experts` (40L × 256E) | 32.2123 B | **60.0000** | 80 | **30.0073** | 61,440 | `F8_E4M3` + `F32` `scale_inv` |
| `PLE_ngram_table` (layer 1, 128 shards) | 20.4805 B | **38.1478** | 131 | **19.0739** | 132 | `F8_E4M3` + 1× `BF16` `weight_scale` |
| `GDN_linear_attn` (30L) | 1.0115 B | **1.8842** | 270 | **1.8842** | 270 | `BF16` (unquantized) |
| `MTP_head` (1L, full_attn + 256E MoE) | 0.8586 B | **1.5993** | 31 | **0.8495** | 1,565 | Experts `F8_E4M3`+`F32`; rest `BF16` |
| `embed_tokens` `[248320, 2048]` | 0.5086 B | **0.9473** | 1 | **0.9473** | 1 | `BF16` |
| `lm_head` `[248320, 2048]` | 0.5086 B | **0.9473** | 1 | **0.9473** | 1 | `BF16` |
| `vision_encoder` | 0.4466 B | **0.8318** | 333 | **0.8318** | 333 | `BF16` |
| `hyper_connection` (80 blocks + mixer) | 0.3430 B | **0.6389** | 323 | **0.6389** | 323 | `BF16` |
| `QSA_attention` (10L) | 0.2726 B | **0.5078** | 60 | **0.5078** | 60 | `BF16` |
| `MoE_shared_expert` (40L) | 0.1259 B | **0.2345** | 160 | **0.2345** | 160 | `BF16` |
| `PLE_proj_conv_norm` (layer 1) | 0.0210 B | **0.0392** | 6 | **0.0392** | 6 | `BF16` |
| `MoE_router` (40L) | 0.0210 B | **0.0391** | 40 | **0.0391** | 40 | `BF16` |
| `QSA_indexer` (10L) | 0.0131 B | **0.0244** | 30 | **0.0244** | 30 | `BF16` |
| **TOTAL** | **56.8233 B** | **105.842** | **1,466** | **56.025** | **64,361** | — |

> **Key TPU insight:** Non-expert text weights (excl. vision, MTP, PLE, routed experts) total just **5.262 GiB** in BF16.

### 1.4 Special Architectural Equations & Tensor Names

#### A. 4-Stream Gated Residual Hyper-Connections (`Qwen4MoeTextGatedResidual`)
Input/output between decoder layers is $\mathbf{H} \in \mathbb{R}^{B \times T \times (4 \cdot 2048)}$ (`hc_count=4`, `hidden_size=2048`):
$$\hat{\mathbf{H}} = \text{GroupRMSNorm}(\mathbf{H}, \text{group\_size}=2048, \epsilon=10^{-6})$$
$$\mathbf{m} = \sigma\!\left(W_{\text{up}} \cdot \text{SiLU}\!\left(\frac{W_{\text{down}} \hat{\mathbf{H}}}{4}\right)\right) \in \mathbb{R}^{B \times T \times 4 \times 2048}$$
$$\mathbf{x}_{\text{in}} = \frac{1}{4}\sum_{s=0}^{3} \mathbf{m}_s \odot \hat{\mathbf{H}}_s \in \mathbb{R}^{B \times T \times 2048}, \qquad \boldsymbol{\alpha} = 2\sigma\!\left(\frac{W_{\text{inj}} \hat{\mathbf{H}}}{4}\right) \in \mathbb{R}^{B \times T \times 4}$$
$$\mathbf{H}'_s = \mathbf{H}_s + \alpha_s \cdot \text{SubLayer}(\mathbf{x}_{\text{in}})$$
Tensor names: `layers.{i}.{attn,mlp}_hyper_connection.{hc_norm.weight [8192], input_mix_weight_down.weight [256,8192], input_mix_weight_up.weight [8192,256], block_inject_weight.weight [4,8192]}`.

#### B. Gated DeltaNet (30 layers)
Projections (`conv_dim = 2·2048 + 4096 = 8192`):
- `mixed_qkv = SiLU(CausalDepthwiseConv1d(in_proj_qkv(x), k=4))` → split into `q [B,T,16,128]`, `k [B,T,16,128]`, `v [B,T,32,128]`
- `z = in_proj_z(x).view(B,T,32,128)`, `beta = sigmoid(in_proj_b(x))` `[B,T,32]`
- `g = -exp(A_log.float()) * softplus(in_proj_a(x).float() + dt_bias)` `[B,T,32]` (all decay math in **FP32**!)
- GVA repeat: repeat `q`, `k` 2× along head dim (`16 → 32` value heads).
- L2-normalize `q`, `k` along `head_dim` with `eps=1e-6` (`rsqrt(sum(x^2)+1e-6)`), then scale `q *= 128**-0.5`.

**Exact Recurrence (Decode, FP32 state $\mathbf{S}_t \in \mathbb{R}^{B \times 32 \times 128 \times 128}$):**
$$\mathbf{S}_t \leftarrow e^{g_t} \mathbf{S}_{t-1}, \qquad \mathbf{m}_t = \mathbf{S}_t^\top \mathbf{k}_t, \qquad \boldsymbol{\delta}_t = \beta_t (\mathbf{v}_t - \mathbf{m}_t)$$
$$\mathbf{S}_t \leftarrow \mathbf{S}_t + \mathbf{k}_t \boldsymbol{\delta}_t^\top, \qquad \mathbf{o}_t = \mathbf{S}_t^\top \mathbf{q}_t$$
**Chunkwise WY / UT Transform (Prefill, `chunk_size=64`):**
- Cumulative decay within chunk: $C_t = \sum_{\tau \le t} g_\tau$, pairwise lower-triangular decay $P_{ij} = \exp(C_i - C_j)$ ($i \ge j$, masked strictly upper to $-\infty$).
- Solve unitriangular system $(I + \text{tril}(\text{diag}(\boldsymbol{\beta}) K K^\top \odot P, -1)) \, [U, W] = [\text{diag}(\boldsymbol{\beta}) V, \text{diag}(\boldsymbol{\beta} e^C) K]$.
- Per-chunk sequential scan: $V_{\text{new}} = U - W \mathbf{S}$, $O = (Q e^C) \mathbf{S} + ((Q K^\top) \odot P) V_{\text{new}}$, $\mathbf{S} \leftarrow e^{C_{c-1}} \mathbf{S} + (K e^{C_{c-1}-C})^\top V_{\text{new}}$.
- **Output:** `y = out_proj(RMSNormGated(o, z, activation="sigmoid"))`.
- **State footprint per sequence (30 layers):**
  - SSM state: $30 \times 32 \times 128 \times 128 \times 4\text{ B} = \mathbf{60.00\text{ MiB}}$ (FP32)
  - Conv state: $30 \times 8192 \times 3 \times 2\text{ B} = \mathbf{1.41\text{ MiB}}$ (BF16)
  - **Total fixed recurrent state:** **61.41 MiB / seq** (independent of context length!).

#### C. Qwen Sparse Attention (QSA) & Indexer (10 layers: `3, 7, 11, ..., 39`)
- **Output-gated QKV:** `q_proj` outputs `[B, T, 16, 256*2]` (split into `q` and `gate` of dim 256!). `q_norm`, `k_norm` are RMSNorm(256, eps=1e-6). Apply interleaved M-RoPE on first **64 dims** (`partial_rotary_factor=0.25`, `theta=1e7`).
- **Indexer (`Qwen4MoeTextQSAIndexer`):**
  - `index_qk_proj(x)` → split into `q_idx [B,T,4,128]`, `k_idx [B,T,1,128]`.
  - `q_idx = apply_rope(RMSNorm(q_idx), cos, sin)`.
  - **Compressed Key Blocks (`compress_ratio=4`):** Group consecutive valid `k_idx` tokens into blocks of 4; mean-pool over the 4 tokens in FP32, apply `k_layernorm` (RMSNorm), then apply M-RoPE using the **first token's** `(cos, sin)` of that block! (Keep a 4-token `tail` buffer in cache across decode steps.)
  - **Block Scoring & Top-K:**
    $$s_{b,t,j} = \frac{1}{\sqrt{128}} \sum_{h=0}^{3} \text{ReLU}\!\left(\mathbf{q}^{\text{idx}}_{b,t,h} \cdot \mathbf{k}^{\text{idx,comp}}_{b,j}\right)$$
    Select top `budget / compress_ratio = 2048 / 4 = 512` blocks (expanded to **2,048 tokens**).
- **Sparse Attention Output:** Standard softmax attention over selected ≤2,048 KV positions (`scaling = 256**-0.5`), then `o_proj(attn_out * sigmoid(gate))`.

#### D. Per-Layer N-gram Embedding (PLE) — 20.48 B Table (Layer `idx=1`)
**EXACT Hashing Algorithm (`Qwen4MoeTextNGramEmbedding`):**
1. Keep previous `context_len = ngram_size - 1 = 2` token IDs per sequence (EOS-padded `248044`).
2. `_shift_right_ignore_eos`: shift history by `0, 1, 2`, resetting segments at EOS (`248044`).
3. Odd 64-bit multipliers built via SplitMix64 (`seed=1234`, `PRIME_1=10007`, `γ=0x9E3779B97F4A7C15`, `M1=0xBF58476D1CE4E5B9`, `M2=0x94D049BB133111EB`).
4. 16 prime-sized hash buckets starting at `10,000,000` (`_find_nth_prime_after(9_999_999, head_idx+1)`), concatenated & padded to multiple of 512:
   - Bigram (`ngram=2`, heads `0..7`): `h = (t[i] * m0) ^ (t[i-1] * m1)`
   - Trigram (`ngram=3`, heads `8..15`): `h = (t[i] * m0) ^ (t[i-1] * m1) ^ (t[i-2] * m2)`
   - `row_id[head] = (h % prime[head]) + offset[head]`
5. Gather 16 rows × `128` dim → concat to `emb [B, T, 2048]`.
6. **Checkpoints store table in 128 equal shards:**
   - BF16: `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` — shape `[1250028, 128]` (`320,007,168 B` each = **38.148 GiB total**)
   - FP8: same names in **`F8_E4M3`** (`160,003,584 B` each = **19.074 GiB total**) + **1 global scalar** `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale` (`BF16 [1]`)!
7. **PLE Layer Projection (`Qwen4MoeTextPLELayer`, runs on TPU):**
   - `k = GroupRMSNorm(key_proj(emb))` `[B,T,4,2048]`, `v = value_proj(emb)` `[B,T,2048]`, `q = GroupRMSNorm(H)` `[B,T,4,2048]`
   - `g = (k * q).sum(-1, keepdim=True) / sqrt(2048)`, `g = sign(g) * sqrt(max(|g|, 1e-6))`
   - `gv = sigmoid(g) * v.unsqueeze(-2)` `[B,T,4,2048]`
   - `out = gv.flatten(-2) + SiLU(CausalDepthwiseConv1d(GroupRMSNorm(gv.flatten(-2)), k=4, dilation=3))`
   - Add directly to `hidden_states` before layer 1's `attn_hyper_connection`.

> **HUGE TPU v6e-1 WIN:** `ple_embedding` depends **strictly on `input_ids`** (+2 cached prev IDs). Keep the **19.074 GiB FP8 table in Host RAM** (zero HBM!). Each decode step performs 16 scalar row lookups on CPU = **16 × 128 B = 2.0 KiB per token** (<5 µs in RAM!) and DMAs `[B, T, 2048]` (**2–4 KiB/token**) to TPU over PCIe!

#### E. FP8 Block-128 Quantization & MoE Format
- **FP8 checkpoints (`Qwen4-35B-A3B-FP8`):** `quant_method="fp8"`, `activation_scheme="dynamic"`, `weight_block_size=[128, 128]`.
  - Every routed expert weight is stored **unstacked per expert**:
    `layers.{L}.mlp.experts.{E}.{gate_proj,up_proj}.weight` (`F8_E4M3 [512, 2048]`) + `.weight_scale_inv` (`F32 [4, 16]`)
    `layers.{L}.mlp.experts.{E}.down_proj.weight` (`F8_E4M3 [2048, 512]`) + `.weight_scale_inv` (`F32 [16, 4]`)
  - Dequant: `W_f32 = W_fp8.f32 * repeat_128x128(weight_scale_inv)`.
  - BF16 checkpoints stack experts as `gate_up_proj [256, 1024, 2048]` and `down_proj [256, 2048, 512]`.
- **Router (`Qwen4MoeTextTopKRouter`):** `softmax(linear(x, gate.weight))` in FP32 → `topk(8)` → renormalize top-8 weights to sum to 1.
- **Shared expert:** `sigmoid(shared_expert_gate(x)) * shared_expert(x)` added to routed output.

#### F. Tokenizer, Chat Format & Reasoning Effort
- Custom `Qwen4Tokenizer` (`tiktoken`-based, `trust_remote_code=True`), `bos=None`, `eos=<|im_end|>` (`248046`), `pad=<|endoftext|>` (`248044`). Reference parser in `encoding_qwen4.py`; fallback template in `tokenizer-compat/chat_template.jinja`.
- **Special tokens:** `<|im_start|>` (`248045`), `<|im_end|>` (`248046`), `<tool_call>` (`248058`), `<|vision_start|>` (`248053`), `<|vision_end|>` (`248054`), `<|image_pad|>` (`248056`), `<|video_pad|>` (`248057`).
- **Reasoning effort:** `xhigh`, `high` (default), `low`, `off` (also `enable_thinking=False` ≡ `off`, `preserve_thinking=True` default).
- **Recommended sampling:** Thinking `temp=1.0, top_p=0.95, top_k=20`; Non-thinking `temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`.
- **Tools:** XML `<tool_call>\n<function=NAME>\n<parameter=K>V</parameter>\n</function>\n</tool_call>`.

---

## 2. Model 2: Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)

### 2.1 Official Repo & Community Quants

| Repository | Format | Exact Shard Count | Exact Size | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Packed **MXFP4** routed experts + **BF16** rest (+ F32 `qscale_weight` sidecars) | 4 (`consolidated.*.safetensors`) | **58.938 GiB** (63.284 GB) | 60,861 tensors; Mistral 5 Ecosystem Open-Weight License; `tekken.json` (`n4-v6`, 262k vocab) |
| `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` | Dynamic GGUF | 1–2/quant | `UD-IQ2_XXS`: **24.92 GiB**<br>`UD-Q2_K_XL`: **35.69 GiB**<br>`UD-IQ3_XXS`: **38.56 GiB**<br>`UD-Q3_K_XL`: **46.48 GiB**<br>`UD-Q4_K_XL`: **49.71 GiB**<br>`UD-Q8_K_XL`: **54.04 GiB** | `mmproj-BF16` (**3.14 GiB**), `mtp-Q8_0` (**3.29 GiB**), `mtp-BF16` (**4.76 GiB**) |
| `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` | GGUF | — | — | Also `AtomicChat/`, `mudler/*APEX*`, `L3Digital/*Basalt` |

### 2.2 Exact `params.json` & Verified 44-Layer Map

Raw files: [`configs/mistralai__NemoChonk-Nano-95B-A7B-Preview/params.json`](configs/mistralai__NemoChonk-Nano-95B-A7B-Preview/params.json), modeling source: [`configs/_src/m5_nvidia_model.py`](configs/_src/m5_nvidia_model.py), [`m5_nvidia_gdp.py`](configs/_src/m5_nvidia_gdp.py), [`m5l5_moe.py`](configs/_src/m5l5_moe.py), [`m5l5_mlp.py`](configs/_src/m5l5_mlp.py), [`m5_nvidia_wide_residual.py`](configs/_src/m5_nvidia_wide_residual.py), [`m5_nvidia_sparse_mqa.py`](configs/_src/m5_nvidia_sparse_mqa.py), [`m5_nvidia_sparse_mqa_fp8_cache.py`](configs/_src/m5_nvidia_sparse_mqa_fp8_cache.py), [`m5_nvidia_mxfp4_routed_experts.py`](configs/_src/m5_nvidia_mxfp4_routed_experts.py), [`m5_nvidia_mtp.py`](configs/_src/m5_nvidia_mtp.py).

- **Core:** `dim=3072`, `n_layers=72`, `hidden_dim=12288` (dense FFN), `vocab_size=262144`, `tied_embeddings=false`, `max_position_embeddings=1048576`, `norm_eps=1e-5`, `unemb_logits_in_fp32=true`, `ffn_type="squared_relu"`, `squared_relu_tanh_clamp_scale=16.0`.
- **Hybrid Pattern (`len=72` sublayer slots, `44` distinct checkpoint `layers.{i}.*` indices!):**  
  `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`
  - **32 GDP (`M`):** `[0, 2, 4, 7, 9, 11, 14, 16, 18, 20, 23, 25, 27, 29, 32, 34, 36, 38, 41, 43, 45, 47, 50, 52, 54, 56, 59, 61, 63, 66, 68, 70]`
  - **8 DSA Sparse MQA (`*`):** `[5, 12, 21, 30, 39, 48, 57, 64]` (same 8 indices where `dsa.sharing == "full"`!)
  - **28 MoE (`E`):** `[5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66]` *(note: checkpoint pairs each FFN with the preceding attention slot index — e.g. slot `5` has both DSA and MoE!)*
  - **4 Dense FFN (`-`):** `[1, 3, 69, 71]`
- **Attention (DSA Sparse MQA, 8 layers):** `n_heads=16`, **`n_kv_heads=1` (MQA)**, `head_dim=256`, **`nope="nope"` (NO RoPE anywhere!)**, `dsa={topk: 2048, n_heads: 4, head_dim: 128, rope_head_dim: 0, match_nope: true, norm_eps: 1e-6, fp8_indexer: true, fp8_kv_cache: true}`.
- **GDP (Gated DeltaProduct, 32 layers):** `n_qk_heads=24`, `n_v_heads=24`, `qk_head_dim=128`, `v_head_dim=64`, **`num_householder=3`**, `conv_kernel_size=4`, `output_gate="mamba2"`, `decay={activation: "softplus", lower_bound: null}`.
- **Wide Residual:** `num_residuals=3`, `wide_embedding=false`, `write_init_scale=0.01`, `retention={init: 0.999, max_forget: 0.1}`.
- **Shortcut Latent MoE (28 layers):** `num_experts=512`, `num_experts_per_tok=10`, `num_shared_experts=1`, `expert_latent_dim=768`, `expert_hidden_dim=4096`, `expert_latent_rms_norm=true`, `shortcut_moe_pos1=true`, `routed_scale=3.16`, `renorm_strategy="NORMALIZED_SIGMOID"`, `use_load_balancing_bias=true`, `router_bias_space="score"`, `experts_fake_quant="mxfp4"`, `converted.PackMxfp4RoutedExperts=true`.
- **Quantization (`params.json`):** `qformat_weight="fp8_e4m3"`, `qformat_act="fp8_e4m3"`, `qscheme_weight="BLOCK"`, `block_size_out=1`, `block_size_in=32`, `use_ue8m0_for_qscales=true` (MXFP8 **runtime** target; weights on disk are **BF16 + `F32 qscale_weight`** for non-experts and **packed `U8` MXFP4 + E8M0** for routed experts!).
- **MTP:** `n_layers=1`, `depth=3`, `target_activation_layers="-1"`, `norm_strategy="megatron"`, `is_moe=true`, `nope="nope"`, `shortcut_moe=true`, `dsa={topk: 2048, n_heads: 4, head_dim: 128, fp8_indexer: true, fp8_kv_cache: false}`.
- **Vision Encoder (Pixtral-style):** `num_hidden_layers=30`, `hidden_size=2048`, `intermediate_size=6144`, `num_attention_heads=16`, `patch_size=14`, `image_size=1540`, `spatial_merge_size=2`, `mm_projector_id="patch_merge"`, `rope_theta=10000.0`, `image_token_id=10`, `image_break=12`, `image_end=13`.

### 2.3 Exact Safetensors Byte Breakdown (`consolidated.00001..00004.safetensors`)

| Component | Exact GiB | Tensors | Dtypes / Layout |
| :--- | ---: | ---: | :--- |
| `MoE_routed_experts` (28L × 512E, MXFP4) | **44.6250** | 57,344 | `U8` packed FP4 + `U8` E8M0 scales (**3.1875 MiB / expert**, **1.59375 GiB / layer**) |
| `GDP + DSA attention projections` (32+8L) | **4.1013** | 480 | `BF16` (+ `F32` `qscale_weight` on DSA) |
| `vision_encoder` (Pixtral 30L + projector) | **3.0494** | 273 | `BF16` |
| `MTP_head` (1L, DSA + 512E MoE) | **1.7495** | 2,081 | Routed experts MXFP4 `U8`; rest `BF16`/`F32` |
| `tok_embeddings` `[262144, 3072]` | **1.5000** | 1 | `BF16` |
| `output` (`lm_head`) `[262144, 3072]` | **1.5000** | 1 | `BF16` |
| `MoE_shared_experts` (28L) | **1.3945** | 112 | `BF16` + `F32` `qscale_weight` |
| `dense_FFN` (4L: `1, 3, 69, 71`) | **0.5977** | 16 | `BF16` + `F32` `qscale_weight` |
| `MoE_latent_proj_router` + misc | **0.3888** | 144 | `BF16` (`routed_expert_{down,up}_proj [768,3072]`, `gate [512,3072]`, `router_biases F32 [512]`) |
| `DSA_indexer` (8L) | **0.0310** | 64 | `BF16` + `F32` `qscale_weight` |
| `norms` + `wide_residual` logits | **0.0006** | 345 | `BF16` |
| **TOTAL** | **58.938** | **60,861** | (`U8=46.219`, `BF16=12.567`, `F32=0.152` GiB) |

> **Non-expert text total:** **5.0306 B params = 9.370 GiB BF16** (+ `0.144 GiB` `qscale_weight`). If converted to FP8/MXFP8: **~4.8 GiB**.  
> **Active routed experts per token:** `28 × 10 × 3.1875 MiB =` **892.5 MiB (0.872 GiB) / token**!

### 2.4 Special Architectural Equations & Tensor Layouts

#### A. Wide Residual Streams (`num_residuals=3`, `m5_nvidia_wide_residual.py`)
Maintains 3 parallel residual streams $\mathbf{R} \in \mathbb{R}^{B \times T \times 3 \times 3072}$. Each sublayer has 3 tiny learnable vectors of length 3 (`read_logit`, `write_logit`, `retention_logit`):
$$\mathbf{R}'_s = \mathbf{R}_s \cdot \big(1 - \text{max\_forget} \cdot \sigma(-\ell^{\text{ret}}_s)\big) + \big(2\sigma(\ell^{\text{write}}_s)\big) \cdot \mathbf{u}, \qquad \text{max\_forget}=0.1$$
$$\mathbf{x}_{\text{in}} = \text{RMSNorm}\!\left(\sum_{s=0}^{2} \sigma(\ell^{\text{read}}_s) \cdot \mathbf{R}'_s,\; \epsilon=10^{-5}\right)$$

#### B. Gated DeltaProduct (`H = 3` Householder updates per token, `m5_nvidia_gdp.py`)
Per-layer projections (verified on `layers.0`):
- `wq [3072, 3072]` (`24 × 128`), `wk [9216, 3072]` (`24 × 3 × 128`), `wv [4608, 3072]` (`24 × 3 × 64`)
- Depthwise `conv1d` kernel 4 on each: `q_conv1d [3072, 4]`, `k_conv1d [9216, 4]`, `v_conv1d [4608, 4]`
- `w_decay [24, 3072]`, `w_beta [72, 3072]` (`24 × 3`), `wo_gate [1536, 3072]`, `o_norm [1536]`, `wo [3072, 1536]`
- **Exact Expansion (`_expand_householder_updates`):** Each token $t$ maps to **3 consecutive Gated DeltaNet steps** $j \in \{0, 1, 2\}$:
  - Only step $j=0$ applies the decay $g_t = -\exp(A_{\log}) \cdot \text{softplus}(\text{decay}_t + \text{dt\_bias})$; steps $j=1, 2$ have $g = 0$ (no decay!).
  - All 3 steps apply Householder delta updates with $(\mathbf{k}_{t,j}, \mathbf{v}_{t,j}, \beta_{t,j})$ (L2-normalized `q`, `k`).
  - Only step $j=2$ reads out with $\mathbf{q}_t$!
  - Output uses Mamba2-style gated RMSNorm (`o_norm` + `wo_gate`) → `wo`.
- **Equivalent to standard chunked Gated DeltaNet on `seq_len * 3` steps!** (Huge TPU simplification — reuses the exact same Pallas/XLA chunkwise WY kernel as Qwen4!).
- **State footprint per sequence (32 layers):**
  - SSM state: $32 \times 24 \times 64 \times 128 \times 4\text{ B} = \mathbf{24.00\text{ MiB}}$ (FP32)
  - Conv state: $32 \times (3072+9216+4608) \times 3 \times 2\text{ B} = \mathbf{3.09\text{ MiB}}$ (BF16)
  - **Total fixed recurrent state:** **27.09 MiB / seq**.

#### C. Clamped Squared-ReLU FFN & Shortcut Latent MoE
- **Activation (`m5l5_mlp.py`):** Non-gated!
  $$\text{ClampedReLU2}(x) = \Big(\max\!\big(0,\; 16 \cdot \tanh(x / 16)\big)\Big)^2$$
- **Routing (`m5l5_moe.py`):**
  - FP32 logits $\mathbf{l} = W_{\text{gate}} \mathbf{x}_{\text{shortcut}}$, scores $\mathbf{s} = \sigma(\mathbf{l})$.
  - `router_bias_space="score"`: pick top-10 by $\mathbf{s} + \mathbf{b}_{\text{router}}$ (`router_biases`, F32 `[512]`).
  - Weights: gather true $\mathbf{s}_{\text{topk}}$ (without bias!), renormalize to sum to 1, multiply by `routed_scale=3.16`.
- **Latent Shortcut Path:** `shortcut_in` is read from wide residual via `shortcut_moe_reader` + `shortcut_moe_pre_norm` (`RMSNorm`). Project down `3072 → 768` (`routed_expert_down_proj`), run 10 selected experts (`768 → 4096 → 768`), apply `routed_expert_norm` (`RMSNorm(768)`), project up `768 → 3072` (`routed_expert_up_proj`), add `shared_experts(ffn_in)` (`3072 → 4096 → 3072`).
- **MXFP4 Packed Expert Tensor Layout (verified on `layers.5.experts.0`):**
  - `w1.weight`: `U8 [4096, 384]` (unpacked `[4096, 768]` FP4 E2M1, 2 elements/byte)
  - `w1.weight_scale`: `U8 [4096, 24]` (linear **E8M0** uint8 exponent, 1 scale per 32 unpacked elems: `scale_f32 = (e8m0 << 23).view(f32)`)
  - `w2.weight`: `U8 [768, 2048]` (unpacked `[768, 4096]` FP4 E2M1)
  - `w2.weight_scale`: `U8 [768, 128]` (linear **E8M0**, 1 scale per 32 unpacked elems)
  - Exact size per expert: `2 × (1,572,864 + 98,304) = 3,342,336 B =` **3.1875 MiB**.

#### D. DSA Sparse MQA & `fp8_ds_mla` KV Cache (8 layers)
- **Indexer (`m5l5_indexer.py`):** `q_input_norm` (`LayerNorm(3072)`), `wq_b [512, 3072]` (4×128), `wk [128, 3072]` + `k_norm` (`LayerNorm(128)`), `weights_proj [4, 3072]`. **No RoPE** (`rope_head_dim=0, match_nope=true`). Token-level top-`2048` selection (no block pooling!).
- **FP8 KV cache row (`sparse_mqa_fp8_cache.py`):** **528 bytes / token / layer** = `[K e4m3 (256 B) | V e4m3 (256 B) | 4× fp32 power-of-two scales (16 B)]` (1 scale per 128 dims).
- **FP8 indexer K cache row:** `128 B` FP8 + `4 B` fp32 scale = **132 bytes / token / layer**.

#### E. Tokenizer, Reasoning & Sampling
- `tekken.json` (`n4-v6`, `vocab_size=262144`), `--tokenizer-mode mistral --reasoning-parser mistral --tool-call-parser mistral`.
- **Reasoning effort:** `low`, `high` (default), `max`.
- **Recommended sampling:** `temperature=1.0, top_p=1.0, min_p=0.005`.

---

## 3. Model 3: Muse Glimmer 1.5 (`30B` Dense)

### 3.1 Official Repos & Community Quants

| Repository | Format | Exact Shard Count | Exact Size | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `meta-models/Muse-Glimmer-1.5-30B` | BF16 safetensors | 12 | **55.463 GiB** (59.553 GB) | 1,436 tensors; `apache-2.0`; `transformers` `5.15.0.dev0` |
| `meta-models/Muse-Glimmer-1.5-30B-INT4` | **QAT Fractional-INT4 (g256)** + PTQ ViT (INT4/INT8) | **4** | **14.920 GiB** (16.020 GB) | 2,772 tensors; **BEST TPU v6e-1 CHECKPOINT!** (no FP4 LUT needed!) |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | **QAT NVFP4 (g16)** + PTQ ViT (NVFP4/MXFP8) | **5** | **16.206 GiB** (17.401 GB) | 2,778 tensors; ModelOpt 0.39.0 `MIXED_PRECISION`; `1.3%` loss vs `2.0%` INT4 |
| `meta-models/Muse-Glimmer-1.5-30B-assistant` | BF16 DFlash-2 drafter (5L) | 1 | **5.16 GiB** (5.54 GB) | `DFlash2DraftModel`, `block_size=16` |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | NVFP4 DFlash-2 drafter (5L) | 1 | **1.74 GiB** (1.87 GB) | Matches NVFP4 target |
| `meta-models/Muse-Glimmer-1.5-30B-GGUF` | Official GGUF (`INT4-Q4_K`) | 1 ea | `14.61 GiB` + `1.75` dflash + `1.55` mmproj | Also `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`UD-IQ2_XXS=10.00 GiB` .. `Q8_0=27.58 GiB`) |

### 3.2 Exact `config.json` Parameters (`MuseGlimmerForConditionalGeneration`)

Raw files: [`configs/meta-models__Muse-Glimmer-1.5-30B/config.json`](configs/meta-models__Muse-Glimmer-1.5-30B/config.json), [`configs/meta-models__Muse-Glimmer-1.5-30B-INT4/packed_quant_config.json`](configs/meta-models__Muse-Glimmer-1.5-30B-INT4/packed_quant_config.json), [`configs/meta-models__Muse-Glimmer-1.5-30B-NVFP4/qat_quantization_spec.json`](configs/meta-models__Muse-Glimmer-1.5-30B-NVFP4/qat_quantization_spec.json), modeling source: [`configs/_src/modeling_muse_glimmer.py`](configs/_src/modeling_muse_glimmer.py).

- **Text Backbone (`muse_glimmer_text`):** `vocab_size=202048` (`200k` BPE + `2,048` special), `tie_word_embeddings=false`, `hidden_size=6656`, `intermediate_size=19968`, `num_hidden_layers=52`, `max_position_embeddings=1048576`, `hidden_activation="silu"`, `attention_bias=false`, `rms_norm_eps=1e-5`, **`post_norm_eps=1e-8`**, **`qk_scale_factor=3.87`**, **`output_multiplier=0.19611613513818404`**, **`final_logit_softcapping=20.0`**, `bos=200000`, `eos=[200001, 200008]`, `pad=200018`.
- **Hybrid Attention Schedule (`3:1`):**  
  `13 × [sliding_attention, sliding_attention, sliding_attention, full_attention]`
  - **39 Local SWA layers:** `sliding_window=2048`, `layer_rope_theta=500000.0` (RoPE).
  - **13 Global layers (`3, 7, 11, ..., 51`):** `sliding_window=None`, **`layer_rope_theta=0` (NoPE!)**.
  - **GQA 16:1:** `num_attention_heads=32`, `num_key_value_heads=2`, `head_dim=128`.
- **Vision Encoder (`muse_glimmer_vision`, ViT-G/14):** `num_hidden_layers=50` (3:1 `window_attention`/`full_attention`, last 2 layers `[48=win, 49=full]`), `hidden_size=1536`, `intermediate_size=8960`, `num_attention_heads=16`, `patch_size=14`, `patch_temporal=2`, `merge_size=2`, `pos_emb=32×32`, `rope_theta=10000.0`, `video_compression_ratio=4`, `projector_hidden_size=4096`, `out_hidden_size=6144`. Special IDs: `image=200092`, `video=200091`.
- **DFlash-2 Drafter (`DFlash2DraftModel`):** `num_hidden_layers=5`, `hidden_size=6656`, `intermediate_size=19968`, `num_attention_heads=32`, `num_key_value_heads=8`, `head_dim=128`, `is_causal=false`, `dflash_config={block_size: 16, mask_token_id: 201818, target_layer_ids: [1, 13, 25, 37, 49]}`.

### 3.3 Exact Safetensors Byte Breakdown (BF16 vs NVFP4 vs INT4)

| Component | Exact Params | BF16 (GiB) | NVFP4 (GiB) | **INT4 (GiB)** |
| :--- | ---: | ---: | ---: | ---: |
| `MLP` (52L × `{gate,up,down}`) | 20.733 B | 38.6191 | 10.8616 | **9.9565** |
| `self_attn` (52L × `{q,k,v,gate,o}`) | 4.430 B | 8.2520 | 2.3209 | **2.1275** |
| `embed_tokens` `[202048, 6656]` | 1.345 B | 2.5049 | 0.7045 | **0.6458** |
| `lm_head` `[202048, 6656]` | 1.345 B | 2.5049 | 0.7045 | **0.6458** |
| `norms` (209 tensors, BF16) | 0.001 B | 0.0026 | 0.0026 | **0.0026** |
| *Text-only Subtotal* | *27.855 B* | *51.8835* | *14.5941* | ***13.3782*** |
| `vision_tower` (50L) | 1.853 B | 3.4508 | 1.4830 | **1.4126** |
| `vision_adapter_proj` (BF16) | 0.069 B | 0.1289 | 0.1289 | **0.1289** |
| **TOTAL** | **29.777 B** | **55.463** | **16.206** | **14.920** |

### 3.4 Special Architectural Equations & Quantization Unpacking

#### A. Forward Equations (`modeling_muse_glimmer.py`)
- **Normed Embedding:** $\mathbf{h}_0 = \text{RMSNorm}_{\text{no\_scale}}(\text{embed}(\text{ids}), \epsilon=10^{-5})$.
- **Centered RMSNorm (`MuseGlimmerTextCenteredRMSNorm`):** $\text{CRMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\text{mean}(\mathbf{x}^2)+\epsilon}} \odot (1 + \mathbf{w})$ (weights initialized to 0).
- **Sandwich Pre/Post Norms:**
  $$\mathbf{h} \leftarrow \mathbf{h} + \text{CRMSNorm}_{\text{post\_attn}, 10^{-8}}\!\big(\text{Attn}(\text{CRMSNorm}_{\text{in}, 10^{-5}}(\mathbf{h}))\big)$$
  $$\mathbf{h} \leftarrow \mathbf{h} + \text{CRMSNorm}_{\text{post\_ffn}, 10^{-8}}\!\big(\text{MLP}(\text{CRMSNorm}_{\text{pre\_ffn}, 10^{-5}}(\mathbf{h}))\big)$$
- **Gated Attention with Weightless QK-Norm:**
  $$\mathbf{q} = 3.87 \cdot \text{RMSNorm}_{\text{no\_scale}}(W_q \mathbf{x}), \qquad \mathbf{k} = \text{RMSNorm}_{\text{no\_scale}}(W_k \mathbf{x})$$
  Apply RoPE (`θ=500k`) only on SWA-2048 layers; skip on global layers. Softmax scale = $128^{-0.5}$. Output: $W_o \big(\text{AttnOut} \odot \sigma(W_{\text{gate}} \mathbf{x})\big)$.
- **Logits:** $\text{logits} = 20.0 \cdot \tanh\!\left(\frac{0.19611613513818404 \cdot W_{\text{lm\_head}} \text{RMSNorm}(\mathbf{h})}{20.0}\right)$.

#### B. Exact Weight Unpacking: **INT4** (Recommended for TPU v6e-1!)
From `packed_quant_config.json` (418 LLM modules, **bit-exact** to QAT trained BF16!):
- `weight_packed`: `uint8 [N, K/2]`, **`low_nibble_even_col`**:
  `q_even = p & 0x0F`, `q_odd = p >> 4`, `q ∈ [0, 15]` (unsigned!).
- `weight_scale`: `float16 [N, K/256]`, `weight_offset`: `float16 [N, K/256]` (fractional zero point).
- **Dequant:**
  $$W[n, k] = \big(q[n, k] + \text{weight\_offset}[n, \lfloor k/256 \rfloor]\big) \cdot \text{weight\_scale}[n, \lfloor k/256 \rfloor]$$
- Vision PTQ: 200 modules `int4_affine` (group 32, `q * scale + weight_min`, matches `Q4_1`), 100 modules `int8_symmetric` (group 32, `q * scale`, matches `Q8_0`), 718 unquantized BF16 tensors.
- `q_proj` / `k_proj` rows (and their scale/offset rows) are **already in HF half-split (`rotate_half`) order**.

#### C. Exact Weight Unpacking: **NVFP4** (Alternative, +0.7% accuracy, +1.29 GiB)
From `qat_quantization_spec.json` (ModelOpt 0.39.0 `MIXED_PRECISION`):
- `weight`: `uint8 [N, K/2]` (two `fp4_e2m1` nibbles per byte; decode via 16-entry BF16/F32 LUT: `[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]`).
- `weight_scale`: `fp8_e4m3fn [N, K/16]` (clamped `[2^-9, 448.0]`, 1 scale per 16 weights).
- `weight_scale_2`: `fp32 [1]` or `[]` = **`amax / 2688.0`** (reciprocal of training `2688.0 / amax`; shared across fused `[q,k,v,gate]` and `[gate,up]` groups!).
- **Dequant:** $W[n, k] = \text{fp4\_e2m1}(q[n, k]) \cdot \text{weight\_scale}[n, \lfloor k/16 \rfloor] \cdot \text{weight\_scale\_2}$.
- **Warning:** Do NOT re-quantize NVFP4 to INT4 — Meta explicitly states *"use `Muse-Glimmer-1.5-30B-INT4` for INT4 rather than converting this package."*
- **Global KV cache QAT recipe:** NVFP4, group 16 along `head_dim`, **unit global scale `1.0`** (no dynamic global scale!), post-`qk_norm` for K and post-`v_proj` for V, on the **13 global NoPE layers only** (39 SWA-2048 stay BF16, capped at 78 MiB!).

#### D. Tokenizer, Reasoning Effort & Tool Format
- `TokenizersBackend`, `bos=<|begin_of_text|>` (`200000`), `eos=[200001, 200008]`, `pad=<|finetune_right_pad|>` (`200018`).
- Special markers: `<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`, `<|patch|>`, `<|video|>`.
- **Reasoning effort** (default `xhigh`): mapped in `chat_template.jinja` to **`{'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}`**.
- **Tools:** ATEM XML `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`.
- **Recommended sampling:** `temperature=1.0, top_p=0.95, top_k=64`.

---

## 4. Exact Memory Budget Analysis on TPU v6e-1 (32.0 GiB HBM)

### 4.1 KV Cache + Recurrent State per Sequence (Machine-Verified)

| Model / KV Scheme | Fixed State | **4K** | **32K** | **128K** | **1M (1,048,576)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** — BF16 KV + BF16 idx | 61.41 MiB | 143.91 MiB | 721.41 MiB | 2.638 GiB | **20.685 GiB** |
| **Qwen4-35B-A3B** — FP8 KV + FP8 idx | 61.41 MiB | 102.66 MiB | 391.41 MiB | 1.349 GiB | **10.372 GiB** |
| **Qwen4-35B-A3B** — INT4 KV (g64) + FP8 idx | 61.41 MiB | 85.16 MiB | 251.41 MiB | 821.41 MiB | **5.997 GiB** |
| **Mistral 5 Nano** — BF16 KV + BF16 idx | 27.09 MiB | 67.09 MiB | 347.09 MiB | 1.276 GiB | **10.026 GiB** |
| **Mistral 5 Nano** — `fp8_ds_mla` + FP8 idx | 27.09 MiB | 47.72 MiB | 192.09 MiB | 687.09 MiB | **5.183 GiB** |
| **Muse Glimmer 1.5** — All BF16 | 78.00 MiB* | 130.00 MiB | 494.00 MiB | 1.701 GiB | **13.076 GiB** |
| **Muse Glimmer 1.5** — All FP8 (e4m3) | 39.00 MiB* | 65.00 MiB | 247.00 MiB | 871.00 MiB | **6.538 GiB** |
| **Muse Glimmer 1.5** — Global NVFP4 / Local BF16 | 78.00 MiB* | 92.62 MiB | 195.00 MiB | 546.00 MiB | **3.732 GiB** |
| **Muse Glimmer 1.5** — Global INT4(g32) / Local BF16 | 78.00 MiB* | 94.25 MiB | 208.00 MiB | 598.00 MiB | **4.139 GiB** |

*\*Muse Glimmer 1.5's 39 local SWA-2048 layers cap strictly at 2,048 tokens (`78.00 MiB` BF16 / `39.00 MiB` FP8).*

### 4.2 Recommended TPU v6e-1 Quantization & Tiering Strategy

Assuming ~**2.0 GiB** reserved for XLA runtime buffers, scratchpad/VMEM staging, and prefill activations (**~30.0 GiB usable HBM**):

| Model | HBM Footprint (Weights) | Host RAM Footprint | Free HBM for KV / States | Max Single-Seq Context | Winning TPU v6e-1 Strategy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Muse Glimmer 1.5 (`INT4` official)** | **13.38 GiB** text + **1.54 GiB** vis *(optional)* + **~1.75 GiB** DFlash-2 *(INT4)* = **16.67 GiB** (or **15.13 GiB** text+DFlash) | **0 GiB** (only staging at load) | **~13.3 – 14.9 GiB** | **1M native** (4.14 GiB INT4 KV leaves **~10.7 GiB** for extra batch slots!) | **100% All-in-HBM + DFlash-2 (block 16)!** Unpack `uint4` g256 directly in Pallas TPU VPU (`(q + off) * scale` → BF16/INT8 MXU). Zero PCIe traffic during decode! |
| **2. Qwen4-35B-A3B (INT4 experts + BF16 dense)** | **5.26 GiB** BF16 dense + **15.47 GiB** INT4(g128) experts *(or 15.94 g64)* + **0.45 GiB** MTP(INT4) = **21.18 GiB** *(+0.83 GiB vis if needed)* | **19.07 GiB** FP8 PLE table (**2.0 KiB/tok** CPU gather!) | **~8.3 – 8.8 GiB** | **1M native** (6.00 GiB INT4 KV leaves **~2.3 GiB**; or 128K in 0.80 GiB!) | **PLE-on-CPU + INT4 Experts-in-HBM + MTP-1!** Per-token HBM read: `3.37 GiB` non-head dense + `0.95 GiB` `lm_head` + `0.48 GiB` active experts (`8/256`) = **~4.80 GiB/tok** (**~333 tok/s** ceiling at 1.6 TB/s before MTP; **~550+ tok/s** if dense+`lm_head` quantized to FP8/INT8 -> `~2.6 GiB/tok`!). *Alternative (zero re-quant):* Official FP8 repo with ~21 GiB hot-expert cache in HBM + ~9 GiB cold experts in Host RAM. |
| **3. Mistral 5 Nano (`NemoChonk-95B`)** | **Path A (Quality, MXFP4):** `~4.8 GiB` MXFP8 non-exp + **22.0 GiB HBM hot-expert cache** (~49% of 14,336 experts!) = **26.8 GiB**<br>**Path B (All-in-HBM, 2-bit):** `UD-IQ2_XXS`-equiv **~24.9 GiB** | **Path A:** **44.6 GiB** full MXFP4 expert pool pinned in Host RAM<br>**Path B:** 0 GiB | **~3.2 – 5.1 GiB** | **512K – 1M** (`fp8_ds_mla` @ 1M = 5.18 GiB; 128K = **0.67 GiB**!) | **Path A (High Quality):** Static-shape HBM expert cache (LRU/LFU + async PCIe prefetch on hit-miss) + **MTP depth=3** (critical to amortize cold-expert PCIe fetch across 3–4 verified tokens!).<br>**Path B (Zero-PCIe Speed):** 2-bit experts all-in-HBM (`~24.9 GiB`, ~128K+ context). Note: `active experts/token = 892.5 MiB` at MXFP4! |

---

## 5. Saved Reference Artifacts (`configs/`)

All metadata, index files, raw modeling sources, and safetensors header dumps are stored locally for engineering reference:

- [`configs/Qwen__Qwen4-35B-A3B/`](configs/Qwen__Qwen4-35B-A3B/) — `config.json`, `generation_config.json`, `model.safetensors.index.json`, `tokenizer_config.json`, `encoding_qwen4.py`, `tokenizer-compat__chat_template.jinja`, `README.md`, `_tensor_headers.json`
- [`configs/Qwen__Qwen4-35B-A3B-FP8/`](configs/Qwen__Qwen4-35B-A3B-FP8/) — `config.json`, `model.safetensors.index.json`, `_tensor_headers.json`
- [`configs/mistralai__NemoChonk-Nano-95B-A7B-Preview/`](configs/mistralai__NemoChonk-Nano-95B-A7B-Preview/) — `params.json`, `consolidated.safetensors.index.json`, `LICENSE.md`, `README.md`, `_tensor_headers.json`
- [`configs/meta-models__Muse-Glimmer-1.5-30B/`](configs/meta-models__Muse-Glimmer-1.5-30B/) — `config.json`, `generation_config.json`, `chat_template.jinja`, `model.safetensors.index.json`, `README.md`, `_tensor_headers.json`
- [`configs/meta-models__Muse-Glimmer-1.5-30B-INT4/`](configs/meta-models__Muse-Glimmer-1.5-30B-INT4/) — `config.json`, `packed_quant_config.json`, `qat_quantization_spec.json`, `model.safetensors.index.json`, `_tensor_headers.json`
- [`configs/meta-models__Muse-Glimmer-1.5-30B-NVFP4/`](configs/meta-models__Muse-Glimmer-1.5-30B-NVFP4/) — `config.json`, `hf_quant_config.json`, `qat_quantization_spec.json`, `model.safetensors.index.json`, `_tensor_headers.json`
- [`configs/meta-models__Muse-Glimmer-1.5-30B-assistant/`](configs/meta-models__Muse-Glimmer-1.5-30B-assistant/) & [`-NVFP4-assistant/`](configs/meta-models__Muse-Glimmer-1.5-30B-NVFP4-assistant/) — `config.json`, `README.md`
- [`configs/_src/`](configs/_src/) — `modeling_qwen4_moe.py`, `configuration_qwen4_moe.py`, `modeling_muse_glimmer.py`, `m5_nvidia_model.py`, `m5_nvidia_gdp.py`, `m5_nvidia_wide_residual.py`, `m5l5_moe.py`, `m5l5_mlp.py`, `m5l5_indexer.py`, `m5_nvidia_sparse_mqa.py`, `m5_nvidia_sparse_mqa_fp8_cache.py`, `m5_nvidia_mxfp4_routed_experts.py`, `m5_nvidia_mtp.py`.
