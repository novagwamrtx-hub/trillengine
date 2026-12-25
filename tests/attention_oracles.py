"""Pure-numpy float64 reference for Qwen4 QSA and Mistral 5 (ML5) DSA attention.

All inputs are tensors taken AFTER the linear projections. One whole causal
sequence, position 0 .. T-1, no cache, batch of one. Clarity over speed.

Sources (C = tpu-engine/docs/research/configs/_src):
  Qwen4  : C/modeling_qwen4_moe.py
  Mistral: C/m5l5_indexer.py, C/m5_nvidia_sparse_mqa.py, C/m5_nvidia_model.py
           (m5_nvidia_indexer.py / m5_nvidia_attention.py are the MLA variant,
           which NemoChonk's tensor headers do not match)
  ML5 scoring kernel is NOT in C; taken from upstream vLLM `main`:
  csrc/cpu/sgl-kernels/paged_mqa_logits.cpp and topk.cpp.
"""
import numpy as np


def _f(x):
    return np.asarray(x, dtype=np.float64)


def _stable_top(scores, n):
    """Indices of the n largest scores; ties go to the LOWER index."""
    order = np.argsort(-scores, kind="stable")
    return order[: min(n, len(scores))]


def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def _attend(q_t, k, v, sel, scale):
    """q_t [H,D], k [T,KV,D], v [T,KV,Dv] -> [H*Dv]. KV head = h // (H//KV)."""
    heads, kv_heads = q_t.shape[0], k.shape[1]
    groups = heads // kv_heads
    out = np.zeros((heads, v.shape[2]))
    for h in range(heads):
        g = h // groups
        p = _softmax((k[sel, g] @ q_t[h]) * scale)
        out[h] = p @ v[sel, g]
    return out.reshape(-1)


# --------------------------------------------------------------------- Qwen4

def rmsnorm_centred(x, w, eps):
    """Qwen4MoeTextRMSNorm: x / sqrt(mean(x^2)+eps) * (1 + w). No mean removal."""
    x = _f(x)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * (1.0 + _f(w))


def rope(x, pos, theta, rope_dim):
    """Rotate the first rope_dim entries of 1-D x (rotate-half layout).
    Text only: M-RoPE with t=h=w=pos equals ordinary 1-D RoPE."""
    half = rope_dim // 2
    inv = theta ** (-np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim)
    c, s = np.cos(pos * inv), np.sin(pos * inv)
    out = np.array(x, dtype=np.float64)
    a, b = out[:half].copy(), out[half:rope_dim].copy()
    out[:half] = a * c - b * s
    out[half:rope_dim] = b * c + a * s
    return out


def qwen4_qsa_select(idx_q_raw, idx_k_raw, idx_q_norm, idx_k_norm, *, rope_dim,
                     budget=2048, ratio=4, theta=1e7, eps=1e-6):
    """List of T sorted int arrays: token positions query t may attend to."""
    idx_q_raw, idx_k_raw = _f(idx_q_raw), _f(idx_k_raw)
    T, H, D = idx_q_raw.shape
    assert rope_dim % 2 == 0 and rope_dim <= D

    # Block key: mean of RAW projected keys -> norm -> RoPE at the block's FIRST token.
    blocks = []
    for g in range(T // ratio):
        mean = idx_k_raw[g * ratio:(g + 1) * ratio].mean(axis=0)
        blocks.append(rope(rmsnorm_centred(mean, idx_k_norm, eps), g * ratio, theta, rope_dim))

    selected = []
    for t in range(T):
        complete = (t + 1) // ratio          # blocks whose last token is <= t
        picked = np.zeros(0, dtype=np.int64)
        if complete:
            q = [rope(rmsnorm_centred(idx_q_raw[t, h], idx_q_norm, eps), t, theta, rope_dim)
                 for h in range(H)]
            scores = np.zeros(complete)
            for g in range(complete):
                for h in range(H):
                    scores[g] += max(float(q[h] @ blocks[g]), 0.0)   # relu per head
                scores[g] /= np.sqrt(D)
            picked = _stable_top(scores, budget // ratio)
        toks = [g * ratio + o for g in picked for o in range(ratio)]
        toks += list(range(complete * ratio, t + 1))   # unfinished tail: free
        selected.append(np.array(sorted(toks), dtype=np.int64))
    return selected


def qwen4_qsa_oracle(q_raw, gate, k_raw, v, idx_q_raw, idx_k_raw, q_norm, k_norm,
                     idx_q_norm, idx_k_norm, *, budget=2048, ratio=4, theta=1e7,
                     eps=1e-6, partial_rotary_factor=0.25):
    """Returns (out[T, H*D] = attn * sigmoid(gate), selected[list of T arrays]).

    q_raw [T,H,D]; gate [T,H*D] (head h occupies gate[:, h*D:(h+1)*D]);
    k_raw, v [T,KV,D]; idx_q_raw [T,Hi,Di]; idx_k_raw [T,Di];
    *_norm are the raw stored RMSNorm weights (1 is added here).
    budget counts TOKENS and excludes the tail. budget >= ratio required.
    """
    q_raw, gate, k_raw, v = _f(q_raw), _f(gate), _f(k_raw), _f(v)
    T, H, D = q_raw.shape
    KV = k_raw.shape[1]
    assert H % KV == 0 and gate.shape == (T, H * D) and budget >= ratio
    rope_dim = int(D * partial_rotary_factor)      # 64 for D=256; indexer uses it too

    selected = qwen4_qsa_select(idx_q_raw, idx_k_raw, idx_q_norm, idx_k_norm,
                                rope_dim=rope_dim, budget=budget, ratio=ratio,
                                theta=theta, eps=eps)

    qn, kn = rmsnorm_centred(q_raw, q_norm, eps), rmsnorm_centred(k_raw, k_norm, eps)
    q = np.array([[rope(qn[t, h], t, theta, rope_dim) for h in range(H)] for t in range(T)])
    k = np.array([[rope(kn[t, j], t, theta, rope_dim) for j in range(KV)] for t in range(T)])

    out = np.zeros((T, H * D))
    for t in range(T):
        attn = _attend(q[t], k, v, selected[t], D ** -0.5)
        out[t] = attn / (1.0 + np.exp(-gate[t]))
    return out, selected


# ----------------------------------------------------------------- Mistral 5

def layernorm(x, w, b, eps):
    """Standard LayerNorm (mean removed, biased variance); w is NOT w+1."""
    x = _f(x)
    mu = x.mean(axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * _f(w) + _f(b)


def mistral5_dsa_select(idx_q, idx_k, idx_weights, k_norm_weight, k_norm_bias, *,
                        budget=2048, eps=1e-6):
    """Token-level top-budget over positions 0..t (self included). No blocks, no tail."""
    idx_q, idx_weights = _f(idx_q), _f(idx_weights)
    T, H, D = idx_q.shape
    assert idx_weights.shape == (T, H)
    k = layernorm(idx_k, k_norm_weight, k_norm_bias, eps)
    selected = []
    for t in range(T):
        scores = np.zeros(t + 1)
        for s in range(t + 1):
            for h in range(H):
                scores[s] += idx_weights[t, h] * max(float(idx_q[t, h] @ k[s]), 0.0)
        scores *= D ** -0.5 * H ** -0.5
        selected.append(np.sort(_stable_top(scores, budget)).astype(np.int64))
    return selected


def mistral5_dsa_oracle(q, k, v, idx_q, idx_k, idx_weights, k_norm_weight,
                        k_norm_bias, *, budget=2048, eps=1e-6):
    """Returns (out[T, H*Dv] before wo, selected[list of T arrays]).

    q [T,16,256] (wq), k [T,1,256] (wk), v [T,1,256] (wv): used as-is, no norm,
    no RoPE, no gate. idx_q [T,4,128] (indexer.wq_b), idx_k [T,128] (indexer.wk),
    idx_weights [T,4] (indexer.weights_proj, raw: no activation),
    k_norm_weight/bias [128] (indexer.k_norm, a true LayerNorm).
    """
    q, k, v = _f(q), _f(k), _f(v)
    T, H, D = q.shape
    assert H % k.shape[1] == 0 and budget >= 1
    selected = mistral5_dsa_select(idx_q, idx_k, idx_weights, k_norm_weight,
                                   k_norm_bias, budget=budget, eps=eps)
    out = np.zeros((T, H * v.shape[2]))
    for t in range(T):
        out[t] = _attend(q[t], k, v, selected[t], D ** -0.5)
    return out, selected
