"""Inspect any Hugging Face model URL or repo ID and emit a TrillEngine Hub entry.

Accepts:
  - Full repo URL:   https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF
  - Direct file URL: https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/main/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf
  - Resolve URL:     https://huggingface.co/org/repo/resolve/main/file.gguf?download=true
  - Tree URL:        https://huggingface.co/Qwen/Qwen3-32B-AWQ/tree/main
  - Short URL:       hf.co/unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q6_K_XL
  - Repo ID:         org/repo or org/repo:QUANT

Uses only the Python standard library; no API key required for public repos.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

GIB = 1024 ** 3


def _read_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok and tok.strip():
        return tok.strip()
    for p in (
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".huggingface" / "token",
    ):
        if p.is_file():
            try:
                val = p.read_text(encoding="utf-8").strip()
                if val:
                    return val
            except Exception:
                pass
    return None


def _get_json(url: str, token: str | None, timeout: float = 15.0) -> Any:
    headers = {"User-Agent": "TrillEngine-Hub/1.2", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _slugify(raw: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    return s or "custom-model"


def _infer_family(repo: str, model_type: str) -> str:
    low = f"{repo} {model_type}".lower()
    for key, name in (
        ("muse", "Muse"),
        ("glimmer", "Muse"),
        ("qwen", "Qwen"),
        ("deepseek", "DeepSeek"),
        ("mistral", "Mistral"),
        ("devstral", "Mistral"),
        ("nemochonk", "Mistral"),
        ("gemma", "Gemma"),
        ("llama", "Llama"),
        ("phi", "Phi"),
        ("glm", "GLM"),
    ):
        if key in low:
            return name
    return "Custom"


def parse_model_input(raw_input: str) -> tuple[str, str]:
    """Parse any Hugging Face URL, file link, or `org/repo[:QUANT]` into `(repo, quant_hint)`."""
    s = raw_input.strip()
    if not s:
        raise ValueError("Paste a Hugging Face link or org/model")

    # Strip query string / fragment first
    s = s.split("#", 1)[0].split("?", 1)[0].strip()

    # Handle URLs (https://huggingface.co/..., http://hf.co/..., huggingface.co/...)
    url_m = re.match(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/(.+)$", s, re.IGNORECASE)
    if url_m:
        path = urllib.parse.unquote(url_m.group(1)).strip("/")
        # Strip optional leading `models/` prefix
        if path.lower().startswith("models/"):
            path = path[7:]
        parts = [p for p in path.split("/") if p]
        if len(parts) < 2:
            raise ValueError("Link must point to a Hugging Face model repo (huggingface.co/org/model)")
        repo = f"{parts[0]}/{parts[1]}"
        quant_hint = ""
        # Check if repo part had `:QUANT`
        if ":" in repo:
            repo, quant_hint = repo.split(":", 1)
        # Check if URL pointed to a specific `.gguf` file via /blob/<rev>/... or /resolve/<rev>/...
        if len(parts) >= 4 and parts[2] in ("blob", "resolve", "raw"):
            filename = parts[-1]
            if filename.lower().endswith(".gguf"):
                from hf_search import _QUANT_RE

                base_no_shard = re.sub(r"-\d{5}-of-\d{5}\.gguf$", ".gguf", filename, flags=re.IGNORECASE)
                found = _QUANT_RE.findall(base_no_shard)
                quant_hint = found[-1].upper() if found else base_no_shard.removesuffix(".gguf")
        return repo, quant_hint.strip()

    # Plain `org/repo` or `org/repo:QUANT`
    quant_hint = ""
    if ":" in s:
        repo, quant_hint = s.split(":", 1)
    else:
        repo = s
    repo = repo.strip("/")
    if repo.count("/") != 1:
        raise ValueError("Use a Hugging Face URL or org/model format (optional :QUANT for GGUF)")
    return repo, quant_hint.strip()


def _detect_quant(repo: str, cfg: dict[str, Any]) -> tuple[str, list[str]]:
    qcfg = cfg.get("quantization_config")
    if isinstance(qcfg, dict):
        method = str(qcfg.get("quant_method") or qcfg.get("quant_type") or "").lower()
        bits = qcfg.get("bits")
        if "awq" in method:
            return "AWQ", ["--quantization", "awq_marlin"]
        if "gptq" in method:
            return "GPTQ", ["--quantization", "gptq_marlin"]
        if "fp8" in method:
            return "FP8", []
        if "mxfp4" in method:
            return "MXFP4", []
        if bits == 4 or "int4" in method or "w4" in method:
            return "INT4", []
        if bits == 8 or "int8" in method:
            return "INT8", []

    low = repo.lower()
    if "awq" in low:
        return "AWQ", ["--quantization", "awq_marlin"]
    if "gptq" in low:
        return "GPTQ", ["--quantization", "gptq_marlin"]
    if "fp8" in low:
        return "FP8", []
    if "mxfp4" in low:
        return "MXFP4", []
    if "int4" in low or "w4a16" in low or "w4a8" in low or "4bit" in low:
        return "INT4", []
    if "int8" in low or "w8a8" in low:
        return "INT8", []
    dtype = str(cfg.get("torch_dtype") or "bfloat16").lower()
    if "float16" in dtype:
        return "FP16", []
    return "BF16", []


def _bytes_per_param(quant: str) -> float:
    return {
        "INT4": 0.56,
        "AWQ": 0.56,
        "GPTQ": 0.56,
        "MXFP4": 0.56,
        "FP8": 1.05,
        "INT8": 1.05,
        "FP16": 2.0,
        "BF16": 2.0,
    }.get(quant, 2.0)


def _estimate_vram_gib(meta: dict[str, Any], cfg: dict[str, Any], quant: str) -> float:
    # 1. Exact on-disk `.safetensors` file size sum
    siblings = meta.get("siblings")
    if isinstance(siblings, list):
        total_b = 0
        for s in siblings:
            if not isinstance(s, dict):
                continue
            fn = str(s.get("rfilename") or "")
            if fn.endswith(".safetensors"):
                sz = s.get("size")
                if not sz and isinstance(s.get("lfs"), dict):
                    sz = s["lfs"].get("size")
                if isinstance(sz, (int, float)) and sz > 0:
                    total_b += int(sz)
        if total_b > 100 * 1024 ** 2:
            return round((total_b / GIB) * 1.08, 2)

    # 2. Fallback: safetensors total parameter count * bytes_per_param(quant)
    st = meta.get("safetensors")
    if isinstance(st, dict):
        total_params = st.get("total")
        if isinstance(total_params, (int, float)) and total_params > 1e7:
            return round((float(total_params) * _bytes_per_param(quant) / GIB) * 1.08, 2)

    # 3. Fallback: parse parameter count from repo name
    m = re.search(r"(\d+(?:\.\d+)?)\s*b\b", str(meta.get("id") or ""), re.IGNORECASE)
    if m:
        billions = float(m.group(1))
        return round(max(1.0, billions * _bytes_per_param(quant) * 1.08), 2)

    # 4. Rough config-based estimate
    h = int(cfg.get("hidden_size") or 4096)
    l = int(cfg.get("num_hidden_layers") or 32)
    inter = int(cfg.get("intermediate_size") or h * 3)
    approx_params = l * (4 * h * h + 3 * h * inter)
    return round(max(2.0, approx_params * _bytes_per_param(quant) / GIB), 2)


def inspect_repo(raw_input: str) -> dict[str, Any]:
    repo, quant_tag = parse_model_input(raw_input)
    token = _read_hf_token()
    quoted = urllib.parse.quote(repo, safe="/")
    meta = _get_json(f"https://huggingface.co/api/models/{quoted}?blobs=true", token)

    downloads = int(meta.get("downloads") or 0)
    likes = int(meta.get("likes") or 0)
    siblings = meta.get("siblings") if isinstance(meta.get("siblings"), list) else []
    tags_raw = [str(t) for t in (meta.get("tags") or [])]
    is_gguf = bool(quant_tag) or ("gguf" in tags_raw) or ("gguf" in repo.lower()) or any(
        str(s.get("rfilename") or "").lower().endswith(".gguf") for s in siblings
    )

    if is_gguf:
        from hf_search import _extract_gguf_quants, _format_downloads

        gguf_meta = meta.get("gguf") if isinstance(meta.get("gguf"), dict) else {}
        total_params = float(gguf_meta.get("total") or 0.0)
        variants, has_dflash = _extract_gguf_quants(siblings, total_params=total_params)
        chosen = None
        if quant_tag:
            q_up = quant_tag.upper()
            chosen = next(
                (v for v in variants if v["quant"].upper() == q_up or q_up in v["file"].upper()),
                None,
            )
            # Move explicitly requested quant to index 0 so UI highlights it!
            if chosen is not None:
                variants = [chosen] + [v for v in variants if v is not chosen]
        if chosen is None and variants:
            chosen = variants[0]
        q_label = chosen["quant"] if chosen else (quant_tag.upper() or "Q6_K")
        vram_gib = chosen["hbm_gib"] if chosen else 16.0
        family = _infer_family(repo, "")
        short_name = repo.split("/")[-1].removesuffix("-GGUF").removesuffix("-gguf")
        llama_args = (
            ["--no-mmproj", "--spec-type", "draft-dflash2", "--spec-draft-n-max", "7", "-ctk", "q8_0", "-ctv", "q8_0"]
            if has_dflash
            else ["-ctk", "q8_0", "-ctv", "q8_0"]
        )
        tags = ["GGUF"] + (["DFlash-2"] if has_dflash else [])
        if any(k in repo.lower() for k in ("coder", "devstral")):
            tags.append("Coding")
        if any(k in repo.lower() for k in ("muse", "qwen3", "r1")):
            tags.append("Reasoning")
        ctx_raw = int(gguf_meta.get("context_length") or 0)
        if ctx_raw >= 131_072:
            max_len = 131_072
        elif ctx_raw >= 4096:
            max_len = ctx_raw
        else:
            max_len = 131_072 if any(k in repo.lower() for k in ("muse", "qwen3", "gemma-3", "llama-3")) else 32_768
        return {
            "id": _slugify(f"{short_name}-{q_label}"),
            "label": f"{short_name} ({q_label})",
            "detail": f"{family} GGUF · {_format_downloads(downloads)} dl · {len(variants)} quants",
            "family": family,
            "model": f"{repo}:{q_label}",
            "repo": repo,
            "drafter": "",
            "quant": q_label,
            "max_model_len": max_len,
            "hbm_gib": vram_gib,
            "kv_headroom_gib": round(max(2.0, min(5.0, vram_gib * 0.14)), 1),
            "tags": tags,
            "backends": ["llamacpp"],
            "vllm_args": llama_args,
            "downloads": downloads,
            "likes": likes,
            "variants": variants[:10],
            "explicit_quant": bool(quant_tag),
            "custom": True,
        }

    cfg: dict[str, Any] = {}
    try:
        cfg = _get_json(f"https://huggingface.co/{quoted}/resolve/main/config.json", token)
    except Exception:
        cfg = meta.get("config") if isinstance(meta.get("config"), dict) else {}

    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    model_type = str(tc.get("model_type") or cfg.get("model_type") or "")
    family = _infer_family(repo, model_type)
    quant, vllm_args = _detect_quant(repo, cfg)
    vram_gib = _estimate_vram_gib(meta, tc, quant)

    max_pos = (
        tc.get("max_position_embeddings")
        or cfg.get("max_position_embeddings")
        or tc.get("max_sequence_length")
        or 32768
    )
    try:
        max_model_len = max(4096, min(1_048_576, int(max_pos)))
    except Exception:
        max_model_len = 32768

    low = repo.lower()
    is_trill_native = any(k in low for k in ("muse-glimmer-1.5-30b-int4", "qwen4-35b", "nemochonk"))
    backends = ["trill"] if is_trill_native else ["vllm"]

    if "vllm" in backends:
        if "qwen3" in low and "coder" in low:
            vllm_args.extend(["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"])
        elif "qwen3" in low:
            vllm_args.extend(["--reasoning-parser", "qwen3"])
        elif "deepseek-r1" in low:
            vllm_args.extend(["--reasoning-parser", "deepseek_r1"])

    tags = []
    if any(k in low for k in ("coder", "devstral", "code")):
        tags.append("Coding")
    if any(k in low for k in ("r1", "thinking", "reason", "qwen3")):
        tags.append("Reasoning")
    if tc.get("num_experts") or tc.get("num_local_experts") or "moe" in low or re.search(r"a\d+b", low):
        tags.append("MoE")
    else:
        tags.append("Dense")
    if max_model_len >= 131_072:
        tags.append("Long Context")

    short_name = repo.split("/")[-1]
    ctx_k = f"{max_model_len // 1024}K" if max_model_len < 1_048_576 else f"{max_model_len // 1_048_576}M"
    detail = f"{family}, {quant}, {ctx_k} context"

    return {
        "id": _slugify(short_name),
        "label": short_name,
        "detail": detail,
        "family": family,
        "model": repo,
        "repo": repo,
        "drafter": "",
        "quant": quant,
        "max_model_len": max_model_len,
        "hbm_gib": vram_gib,
        "kv_headroom_gib": round(max(2.0, min(6.0, vram_gib * 0.16)), 1),
        "tags": tags,
        "backends": backends,
        "vllm_args": vllm_args,
        "downloads": downloads,
        "likes": likes,
        "variants": [],
        "explicit_quant": False,
        "custom": True,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect a Hugging Face link or repo for TrillEngine Model Hub")
    ap.add_argument("repo_id", help="Hugging Face URL or repo ID")
    args = ap.parse_args(argv)
    try:
        data = inspect_repo(args.repo_id)
    except urllib.error.HTTPError as exc:
        msg = f"Hugging Face HTTP {exc.code}"
        if exc.code == 401:
            msg += " (gated repo: set HF_TOKEN)"
        elif exc.code == 404:
            msg += " (repo not found)"
        print(msg, file=sys.stderr)
        return 1
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
