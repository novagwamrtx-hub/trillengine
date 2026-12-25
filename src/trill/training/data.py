"""High-throughput training data pipelines, sequence packing, and RLVR verifiers.

Includes:
  - Sequence packing with exact ``doc_ids`` & reset RoPE ``position_ids`` (zero leakage!)
  - Chat/SFT templates (ChatML/Qwen, Mistral, Gemma/Muse, Plain) with assistant-only loss mask
  - Preference dataset (DPO/SimPO/ORPO/IPO) & binary feedback dataset (KTO)
  - RLVR verifiable prompt dataset + pluggable ``RewardRegistry``
    (exact_match, math_equivalence, json_schema, think_format, regex_match, composite)
  - Streaming JSONL loader + deterministic ``ResumableBatcher``
"""
from __future__ import annotations

import fractions
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import jax.numpy as jnp
import numpy as np


# ---------------------------------------------------------------------------
# Sequence Packing (Zero Cross-Document Attention Leakage!)
# ---------------------------------------------------------------------------

@dataclass
class PackedBatch:
    """Packed training batch with reset RoPE positions and exact document IDs."""

    input_ids: np.ndarray     # int32 [B, T]
    labels: np.ndarray        # int32 [B, T] (-100 where masked)
    position_ids: np.ndarray  # int32 [B, T] (reset to 0 at every document boundary)
    doc_ids: np.ndarray       # int32 [B, T] (0, 1, 2, ... per doc; -1 for padding)
    loss_mask: np.ndarray     # float32 [B, T] (1.0 on supervised target tokens, 0.0 else)


def pack_sequences(
    token_seqs: Sequence[Sequence[int]],
    max_seq_len: int,
    *,
    pad_token_id: int = 0,
    ignore_index: int = -100,
    loss_mask_seqs: Optional[Sequence[Sequence[float]]] = None,
) -> PackedBatch:
    """Pack variable-length token sequences into dense ``[B, max_seq_len]`` rows.

    Every packed document gets:
      - A unique ``doc_id >= 0`` within its row (padding gets ``doc_id = -1``)
      - Reset ``position_ids`` starting from ``0``
      - Next-token shifted ``labels`` that NEVER cross a document boundary!
    """
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")
    if loss_mask_seqs is not None and len(loss_mask_seqs) != len(token_seqs):
        raise ValueError("loss_mask_seqs must have same length as token_seqs")

    rows_ids: List[np.ndarray] = []
    rows_lbl: List[np.ndarray] = []
    rows_pos: List[np.ndarray] = []
    rows_doc: List[np.ndarray] = []
    rows_msk: List[np.ndarray] = []

    cur_ids: List[int] = []
    cur_lbl: List[int] = []
    cur_pos: List[int] = []
    cur_doc: List[int] = []
    cur_msk: List[float] = []
    cur_doc_id = 0

    def _flush() -> None:
        nonlocal cur_ids, cur_lbl, cur_pos, cur_doc, cur_msk, cur_doc_id
        if not cur_ids:
            return
        pad_len = max_seq_len - len(cur_ids)
        rows_ids.append(np.asarray(cur_ids + [pad_token_id] * pad_len, dtype=np.int32))
        rows_lbl.append(np.asarray(cur_lbl + [ignore_index] * pad_len, dtype=np.int32))
        rows_pos.append(np.asarray(cur_pos + [0] * pad_len, dtype=np.int32))
        rows_doc.append(np.asarray(cur_doc + [-1] * pad_len, dtype=np.int32))
        rows_msk.append(np.asarray(cur_msk + [0.0] * pad_len, dtype=np.float32))
        cur_ids, cur_lbl, cur_pos, cur_doc, cur_msk = [], [], [], [], []
        cur_doc_id = 0

    for i, seq in enumerate(token_seqs):
        toks = [int(t) for t in seq]
        if len(toks) < 2:
            continue
        if len(toks) > max_seq_len:
            toks = toks[:max_seq_len]
        raw_mask = (
            [float(m) for m in loss_mask_seqs[i][: len(toks)]]
            if loss_mask_seqs is not None
            else [1.0] * len(toks)
        )
        # Shifted labels: token j predicts token j+1; last token has no target within this doc!
        lbl = toks[1:] + [ignore_index]
        msk = raw_mask[1:] + [0.0]
        # Mask out any position where raw_mask == 0
        lbl = [l if m > 0.0 else ignore_index for l, m in zip(lbl, msk)]

        if cur_ids and len(cur_ids) + len(toks) > max_seq_len:
            _flush()
        doc_id = cur_doc_id
        cur_doc_id += 1
        cur_ids.extend(toks)
        cur_lbl.extend(lbl)
        cur_pos.extend(range(len(toks)))
        cur_doc.extend([doc_id] * len(toks))
        cur_msk.extend(msk)

    _flush()

    if not rows_ids:
        empty_i = np.full((1, max_seq_len), pad_token_id, dtype=np.int32)
        empty_l = np.full((1, max_seq_len), ignore_index, dtype=np.int32)
        return PackedBatch(
            input_ids=empty_i,
            labels=empty_l,
            position_ids=np.zeros((1, max_seq_len), dtype=np.int32),
            doc_ids=np.full((1, max_seq_len), -1, dtype=np.int32),
            loss_mask=np.zeros((1, max_seq_len), dtype=np.float32),
        )

    return PackedBatch(
        input_ids=np.stack(rows_ids, axis=0),
        labels=np.stack(rows_lbl, axis=0),
        position_ids=np.stack(rows_pos, axis=0),
        doc_ids=np.stack(rows_doc, axis=0),
        loss_mask=np.stack(rows_msk, axis=0),
    )


def build_packed_causal_mask(doc_ids: np.ndarray | jnp.ndarray) -> np.ndarray:
    """NumPy/JAX reference block-diagonal causal mask ``[B, 1, T, T]``."""
    d = np.asarray(doc_ids)
    t = d.shape[1]
    idx = np.arange(t)
    causal = idx[:, None] >= idx[None, :]
    same = (d[:, :, None] == d[:, None, :]) & (d[:, :, None] >= 0) & (d[:, None, :] >= 0)
    return (causal[None, None, :, :] & same[:, None, :, :])


# ---------------------------------------------------------------------------
# Chat Templates & SFT Assistant-Only Label Masking
# ---------------------------------------------------------------------------

CHAT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "chatml": {
        "system": "<|im_start|>system\n{content}<|im_end|>\n",
        "user": "<|im_start|>user\n{content}<|im_end|>\n",
        "assistant_prefix": "<|im_start|>assistant\n",
        "assistant_suffix": "<|im_end|>\n",
    },
    "mistral": {
        "system": "[SYSTEM_PROMPT]{content}[/SYSTEM_PROMPT]",
        "user": "[INST]{content}[/INST]",
        "assistant_prefix": "",
        "assistant_suffix": "</s>",
    },
    "gemma": {
        "system": "<start_of_turn>system\n{content}<end_of_turn>\n",
        "user": "<start_of_turn>user\n{content}<end_of_turn>\n",
        "assistant_prefix": "<start_of_turn>model\n",
        "assistant_suffix": "<end_of_turn>\n",
    },
    "plain": {
        "system": "{content}\n",
        "user": "User: {content}\n",
        "assistant_prefix": "Assistant: ",
        "assistant_suffix": "\n",
    },
}


def tokenize_sft_example(
    messages: Sequence[Dict[str, str]],
    encode_fn: Callable[[str], Sequence[int]],
    *,
    template: str = "chatml",
    max_seq_len: int = 2048,
    assistant_only_loss: bool = True,
) -> Tuple[List[int], List[float]]:
    """Tokenize chat messages producing ``(input_ids, loss_mask)``.

    With ``assistant_only_loss=True``, loss is computed strictly on assistant
    response tokens (system/user/role-header tokens get mask ``0.0``!).
    """
    tmpl = CHAT_TEMPLATES.get(template, CHAT_TEMPLATES["chatml"])
    ids: List[int] = []
    mask: List[float] = []

    for msg in messages:
        role = msg.get("role", "user").lower()
        content = str(msg.get("content", ""))
        if role == "assistant":
            prefix_toks = list(encode_fn(tmpl["assistant_prefix"])) if tmpl["assistant_prefix"] else []
            body_toks = list(encode_fn(content + tmpl["assistant_suffix"]))
            ids.extend(prefix_toks)
            mask.extend([0.0 if assistant_only_loss else 1.0] * len(prefix_toks))
            ids.extend(body_toks)
            mask.extend([1.0] * len(body_toks))
        else:
            fmt = tmpl.get(role, tmpl["user"])
            seg_toks = list(encode_fn(fmt.format(content=content)))
            ids.extend(seg_toks)
            mask.extend([0.0 if assistant_only_loss else 1.0] * len(seg_toks))

    return ids[:max_seq_len], mask[:max_seq_len]


# ---------------------------------------------------------------------------
# Preference / KTO / RLVR Data Structures
# ---------------------------------------------------------------------------

@dataclass
class PreferenceExample:
    prompt_ids: List[int]
    chosen_ids: List[int]
    rejected_ids: List[int]


@dataclass
class KTOExample:
    prompt_ids: List[int]
    response_ids: List[int]
    desirable: bool


@dataclass
class RLVRExample:
    prompt: str
    prompt_ids: List[int]
    ground_truth: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def pad_pair_batch(
    examples: Sequence[PreferenceExample],
    max_seq_len: int,
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> Dict[str, np.ndarray]:
    """Pad preference pairs into aligned ``[B, T]`` tensors with response-only masks."""
    b = len(examples)
    c_in = np.full((b, max_seq_len), pad_token_id, dtype=np.int32)
    c_lbl = np.full((b, max_seq_len), ignore_index, dtype=np.int32)
    c_msk = np.zeros((b, max_seq_len), dtype=np.float32)
    r_in = np.full((b, max_seq_len), pad_token_id, dtype=np.int32)
    r_lbl = np.full((b, max_seq_len), ignore_index, dtype=np.int32)
    r_msk = np.zeros((b, max_seq_len), dtype=np.float32)

    for i, ex in enumerate(examples):
        for seq_resp, inp, lbl, msk in (
            (ex.chosen_ids, c_in, c_lbl, c_msk),
            (ex.rejected_ids, r_in, r_lbl, r_msk),
        ):
            full = (list(ex.prompt_ids) + list(seq_resp))[:max_seq_len]
            if len(full) < 2:
                continue
            p_len = min(len(ex.prompt_ids), max(0, len(full) - 1))
            inp[i, : len(full)] = full
            # Shift targets: position j predicts full[j+1]
            for j in range(len(full) - 1):
                if j >= max(0, p_len - 1):
                    lbl[i, j] = full[j + 1]
                    msk[i, j] = 1.0
    return {
        "chosen_input_ids": c_in,
        "chosen_labels": c_lbl,
        "chosen_mask": c_msk,
        "rejected_input_ids": r_in,
        "rejected_labels": r_lbl,
        "rejected_mask": r_msk,
    }


def pad_kto_batch(
    examples: Sequence[KTOExample],
    max_seq_len: int,
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> Dict[str, np.ndarray]:
    b = len(examples)
    inp = np.full((b, max_seq_len), pad_token_id, dtype=np.int32)
    lbl = np.full((b, max_seq_len), ignore_index, dtype=np.int32)
    msk = np.zeros((b, max_seq_len), dtype=np.float32)
    des = np.zeros((b,), dtype=np.float32)

    for i, ex in enumerate(examples):
        full = (list(ex.prompt_ids) + list(ex.response_ids))[:max_seq_len]
        des[i] = 1.0 if ex.desirable else 0.0
        if len(full) < 2:
            continue
        p_len = min(len(ex.prompt_ids), max(0, len(full) - 1))
        inp[i, : len(full)] = full
        for j in range(len(full) - 1):
            if j >= max(0, p_len - 1):
                lbl[i, j] = full[j + 1]
                msk[i, j] = 1.0
    return {"input_ids": inp, "labels": lbl, "mask": msk, "desirable": des}


# ---------------------------------------------------------------------------
# RLVR Reward / Verifier Registry
# ---------------------------------------------------------------------------

VerifierFn = Callable[[str, str, Optional[Dict[str, Any]]], float]


def _extract_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for pos in range(start, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            if depth == 0:
                return text[start:pos].strip()
            depth -= 1
    return None


def _parse_numeric(s: str) -> Optional[float]:
    s = s.strip().replace(",", "").replace("$", "").strip()
    if not s:
        return None
    # Handle LaTeX \frac{a}{b}
    m = re.fullmatch(r"\\frac\{([^}]+)\}\{([^}]+)\}", s)
    if m:
        try:
            num = float(m.group(1))
            den = float(m.group(2))
            return num / den if den != 0 else None
        except ValueError:
            return None
    try:
        return float(fractions.Fraction(s))
    except (ValueError, ZeroDivisionError):
        pass
    try:
        return float(s)
    except ValueError:
        return None


def verify_exact_match(response: str, ground_truth: str, _meta: Optional[Dict[str, Any]] = None) -> float:
    return 1.0 if response.strip() == ground_truth.strip() else 0.0


def verify_math_equivalence(response: str, ground_truth: str, _meta: Optional[Dict[str, Any]] = None) -> float:
    cand = _extract_boxed(response)
    if cand is None:
        m = re.findall(r"[-+]?\d+(?:/\d+|\.\d+)?", response)
        cand = m[-1] if m else response.strip()
    gt = _extract_boxed(ground_truth) or ground_truth.strip()
    if cand.strip().lower() == gt.strip().lower():
        return 1.0
    c_num = _parse_numeric(cand)
    g_num = _parse_numeric(gt)
    if c_num is not None and g_num is not None:
        return 1.0 if math.isclose(c_num, g_num, rel_tol=1e-6, abs_tol=1e-6) else 0.0
    return 0.0


def verify_json_schema(response: str, ground_truth: str, meta: Optional[Dict[str, Any]] = None) -> float:
    """Validate that response contains valid JSON matching required keys/schema."""
    text = response.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, flags=re.DOTALL)
    if m:
        text = m.group(1).strip()
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return 0.0
    required_keys: List[str] = []
    if meta and "required_keys" in meta:
        required_keys = list(meta["required_keys"])
    elif ground_truth.strip():
        try:
            gt_obj = json.loads(ground_truth)
            if isinstance(gt_obj, dict) and isinstance(obj, dict):
                return 1.0 if obj == gt_obj else 0.5
        except Exception:
            pass
    if required_keys:
        if not isinstance(obj, dict):
            return 0.0
        hits = sum(1 for k in required_keys if k in obj)
        return hits / float(len(required_keys))
    return 1.0


def verify_think_format(response: str, _ground_truth: str, _meta: Optional[Dict[str, Any]] = None) -> float:
    """Reward well-formed ``<think>...</think>`` reasoning followed by a non-empty answer."""
    m = re.match(r"^\s*<think>(.+?)</think>\s*(.+?)\s*$", response, flags=re.DOTALL)
    if not m:
        return 0.0
    if len(m.group(1).strip()) == 0 or len(m.group(2).strip()) == 0:
        return 0.0
    return 1.0


def verify_regex_match(response: str, ground_truth: str, meta: Optional[Dict[str, Any]] = None) -> float:
    pattern = (meta or {}).get("pattern", ground_truth)
    if not pattern:
        return 0.0
    return 1.0 if re.search(pattern, response, flags=re.DOTALL) else 0.0


class RewardRegistry:
    """Pluggable RLVR reward / verifier registry with composite weighted scoring."""

    def __init__(self) -> None:
        self._fns: Dict[str, VerifierFn] = {}

    def register(self, name: str, fn: VerifierFn) -> None:
        self._fns[name] = fn

    def get(self, name: str) -> VerifierFn:
        if name not in self._fns:
            raise KeyError(f"Unknown verifier {name!r}. Available: {sorted(self._fns)}")
        return self._fns[name]

    def names(self) -> List[str]:
        return sorted(self._fns)

    def score(self, name: str, response: str, ground_truth: str, meta: Optional[Dict[str, Any]] = None) -> float:
        return float(self.get(name)(response, ground_truth, meta))

    def make_composite(self, specs: Sequence[Tuple[str, float]]) -> VerifierFn:
        total_w = sum(w for _, w in specs)
        if total_w <= 0:
            raise ValueError("Composite reward weights must sum to > 0")
        resolved = [(self.get(n), float(w)) for n, w in specs]

        def _composite(resp: str, gt: str, meta: Optional[Dict[str, Any]] = None) -> float:
            return sum(w * fn(resp, gt, meta) for fn, w in resolved) / total_w

        return _composite


def default_reward_registry() -> RewardRegistry:
    reg = RewardRegistry()
    reg.register("exact_match", verify_exact_match)
    reg.register("math_equivalence", verify_math_equivalence)
    reg.register("json_schema", verify_json_schema)
    reg.register("think_format", verify_think_format)
    reg.register("regex_match", verify_regex_match)
    return reg


# ---------------------------------------------------------------------------
# Streaming JSONL Loader & Deterministic Resumable Batcher
# ---------------------------------------------------------------------------

def iter_jsonl(path: str | Path, *, max_samples: Optional[int] = None) -> Iterator[Dict[str, Any]]:
    """Stream JSONL records lazily from disk."""
    count = 0
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            yield json.loads(raw)
            count += 1
            if max_samples is not None and count >= max_samples:
                return


class ResumableBatcher:
    """Deterministic epoch-shuffling batcher with exact checkpoint/resume state."""

    def __init__(self, items: Sequence[Any], batch_size: int, *, seed: int = 42, drop_last: bool = False):
        if len(items) == 0:
            raise ValueError("ResumableBatcher requires at least one item")
        self.items = list(items)
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self.cursor = 0
        self._order = self._make_order(0)

    def _make_order(self, epoch: int) -> List[int]:
        rng = random.Random(self.seed + epoch * 100003)
        order = list(range(len(self.items)))
        rng.shuffle(order)
        return order

    def next_batch(self) -> List[Any]:
        batch: List[Any] = []
        while len(batch) < self.batch_size:
            if self.cursor >= len(self._order):
                if batch and not self.drop_last:
                    break
                self.epoch += 1
                self.cursor = 0
                self._order = self._make_order(self.epoch)
            batch.append(self.items[self._order[self.cursor]])
            self.cursor += 1
        return batch

    def state_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "cursor": self.cursor,
            "seed": self.seed,
            "batch_size": self.batch_size,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.seed = int(state.get("seed", self.seed))
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        self._order = self._make_order(self.epoch)
