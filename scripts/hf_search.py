"""Live Hugging Face Hub search for TrillEngine Model Hub.

Uses only the Python standard library and the public Hugging Face Hub API
(no API key required for public repos; uses `HF_TOKEN` when present for gated repos).
Expands GGUF repositories into per-quant candidates with exact file sizes so
TrillEngine can show which exact quantizations fit the active GPU/TPU.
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
from concurrent.futures import ThreadPoolExecutor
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


def _get_json(url: str, token: str | None, timeout: float = 18.0) -> Any:
    headers = {"User-Agent": "TrillEngine-Hub/1.1", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _slugify(raw: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    return s or "hf-model"


def _infer_family(repo: str) -> str:
    low = repo.lower()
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
    return "HF"


_QUANT_RE = re.compile(
    r"(UD-Q[0-9]_[A-Z0-9_]+|UD-IQ[0-9]_[A-Z0-9_]+|IQ[0-9]_[A-Z0-9_]+|Q[0-9]_[A-Z0-9_]+|BF16|F16|FP16|FP8)",
    re.IGNORECASE,
)


def _gguf_bpp(qtag: str) -> float:
    q = qtag.upper()
    if "BF16" in q or "F16" in q or "FP16" in q:
        return 2.02
    if "Q8" in q or "FP8" in q:
        return 1.06
    if "Q6" in q:
        return 0.85
    if "Q5" in q:
        return 0.72
    if "Q4" in q:
        return 0.58
    if "Q3" in q:
        return 0.48
    if "Q2" in q:
        return 0.36
    return 0.65


def _extract_gguf_quants(
    siblings: list[dict[str, Any]],
    *,
    total_params: float = 0.0,
) -> tuple[list[dict[str, Any]], bool]:
    """Return `(quant_variants, has_dflash_drafter)` from a GGUF repo's file list."""
    grouped: dict[str, dict[str, Any]] = {}
    has_dflash = False

    for s in siblings:
        if not isinstance(s, dict):
            continue
        fn = str(s.get("rfilename") or "")
        low = fn.lower()
        if not low.endswith(".gguf"):
            continue
        if "dflash" in low:
            has_dflash = True
            continue
        if "mmproj" in low or "imatrix" in low or "draft" in low:
            continue
        sz = s.get("size")
        if not sz and isinstance(s.get("lfs"), dict):
            sz = s["lfs"].get("size")
        size_b = int(sz) if isinstance(sz, (int, float)) and sz > 0 else 0

        base = fn.rsplit("/", 1)[-1]
        base_no_shard = re.sub(r"-\d{5}-of-\d{5}\.gguf$", ".gguf", base, flags=re.IGNORECASE)
        matches = _QUANT_RE.findall(base_no_shard)
        qtag = matches[-1].upper() if matches else base_no_shard.removesuffix(".gguf")

        entry = grouped.setdefault(qtag, {"quant": qtag, "size_bytes": 0, "file": base_no_shard})
        entry["size_bytes"] += size_b

    variants = []
    for qtag, info in grouped.items():
        if info["size_bytes"] >= 200 * 1024 ** 2:
            gib = round((info["size_bytes"] / GIB) * 1.04, 2)
        elif total_params >= 5e8:
            gib = round((total_params * _gguf_bpp(qtag) / GIB) * 1.04, 2)
        else:
            continue
        variants.append({"quant": qtag, "hbm_gib": gib, "file": info["file"]})

    order_pref = [
        "UD-Q6_K_XL", "Q6_K", "Q6_K_L", "Q6_K_M",
        "Q8_0", "UD-Q8_K_XL",
        "UD-Q5_K_XL", "Q5_K_M", "UD-Q5_K_M",
        "UD-Q4_K_XL", "Q4_K_M", "Q4_K", "UD-IQ4_XS",
        "BF16", "F16",
    ]

    def _sort_key(v: dict[str, Any]) -> tuple[int, float]:
        q = v["quant"]
        idx = order_pref.index(q) if q in order_pref else 99
        return (idx, v["hbm_gib"])

    variants.sort(key=_sort_key)
    return variants, has_dflash


def _detect_safetensors_quant(repo: str) -> tuple[str, list[str]]:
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
    return "BF16", []


def _format_downloads(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def search_hf(query: str, *, mode: str = "all", sort: str = "downloads", limit: int = 16) -> list[dict[str, Any]]:
    token = _read_hf_token()
    params: list[tuple[str, str]] = [
        ("limit", str(max(8, min(32, limit * 2)))),
        ("expand[]", "siblings"),
        ("expand[]", "downloads"),
        ("expand[]", "likes"),
        ("expand[]", "tags"),
        ("expand[]", "gguf"),
        ("expand[]", "safetensors"),
    ]
    if query.strip():
        params.append(("search", query.strip()))
    if mode == "gguf":
        params.append(("filter", "gguf"))
    elif mode == "safetensors":
        params.append(("pipeline_tag", "text-generation"))
    elif not query.strip():
        params.append(("pipeline_tag", "text-generation"))

    if sort == "trending":
        params.extend([("sort", "trendingScore"), ("direction", "-1")])
    elif sort == "likes":
        params.extend([("sort", "likes"), ("direction", "-1")])
    else:
        params.extend([("sort", "downloads"), ("direction", "-1")])

    url = "https://huggingface.co/api/models?" + urllib.parse.urlencode(params)
    raw = _get_json(url, token)
    if not isinstance(raw, list):
        return []

    candidates: list[dict[str, Any]] = []
    for m in raw:
        if not isinstance(m, dict):
            continue
        repo = str(m.get("id") or "")
        if "/" not in repo:
            continue
        low = repo.lower()
        tags = [str(t) for t in (m.get("tags") or [])]
        if any(k in low for k in ("-mlx", "executorch", "-onnx", "gguf-split", "lora")) or "mlx" in tags:
            continue
        siblings = m.get("siblings") if isinstance(m.get("siblings"), list) else []
        has_weights = any(
            str(s.get("rfilename") or "").lower().endswith((".gguf", ".safetensors"))
            for s in siblings
        )
        if not has_weights:
            continue
        candidates.append(m)
        if len(candidates) >= limit:
            break

    # Fetch exact blob sizes in parallel for the top candidates (~0.4s total!).
    def _fetch_blobs(repo_id: str) -> list[dict[str, Any]] | None:
        try:
            q = urllib.parse.quote(repo_id, safe="/")
            detail = _get_json(f"https://huggingface.co/api/models/{q}?blobs=true", token, timeout=8.0)
            sibs = detail.get("siblings")
            return sibs if isinstance(sibs, list) else None
        except Exception:
            return None

    blob_map: dict[str, list[dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(_fetch_blobs, str(m["id"])): str(m["id"]) for m in candidates}
        for fut, repo_id in futs.items():
            sibs = fut.result()
            if sibs is not None:
                blob_map[repo_id] = sibs

    results: list[dict[str, Any]] = []
    for m in candidates:
        repo = str(m["id"])
        low = repo.lower()
        tags = [str(t) for t in (m.get("tags") or [])]
        downloads = int(m.get("downloads") or 0)
        likes = int(m.get("likes") or 0)
        siblings = blob_map.get(repo) or (m.get("siblings") if isinstance(m.get("siblings"), list) else [])
        is_gguf = ("gguf" in tags) or ("gguf" in low) or any(
            str(s.get("rfilename") or "").lower().endswith(".gguf") for s in siblings
        )

        family = _infer_family(repo)
        short_name = repo.split("/")[-1]
        base_tags: list[str] = []
        if any(k in low for k in ("coder", "devstral", "code")):
            base_tags.append("Coding")
        if any(k in low for k in ("r1", "thinking", "reason", "qwen3", "muse", "glimmer")):
            base_tags.append("Reasoning")
        if "moe" in low or re.search(r"a\d+b", low):
            base_tags.append("MoE")

        if is_gguf:
            gguf_meta = m.get("gguf") if isinstance(m.get("gguf"), dict) else {}
            total_params = float(gguf_meta.get("total") or 0.0)
            variants, has_dflash = _extract_gguf_quants(siblings, total_params=total_params)
            if not variants:
                continue
            chosen = variants[0]
            llama_args = (
                ["--no-mmproj", "--spec-type", "draft-dflash2", "--spec-draft-n-max", "7", "-ctk", "q8_0", "-ctv", "q8_0"]
                if has_dflash
                else ["-ctk", "q8_0", "-ctv", "q8_0"]
            )
            if has_dflash:
                base_tags.append("DFlash-2")
            base_tags.append("GGUF")
            ctx_raw = int(gguf_meta.get("context_length") or 0)
            if ctx_raw >= 131_072:
                ctx = 131_072
            elif ctx_raw >= 4096:
                ctx = ctx_raw
            else:
                ctx = 131_072 if any(k in low for k in ("muse", "qwen3", "qwen4", "gemma-3", "llama-3")) else 32_768
            results.append({
                "id": _slugify(f"{short_name}-{chosen['quant']}"),
                "label": f"{short_name.removesuffix('-GGUF').removesuffix('-gguf')} ({chosen['quant']})",
                "detail": f"{family} GGUF · {_format_downloads(downloads)} dl · {len(variants)} quants",
                "family": family,
                "model": f"{repo}:{chosen['quant']}",
                "repo": repo,
                "drafter": "",
                "quant": chosen["quant"],
                "max_model_len": ctx,
                "hbm_gib": chosen["hbm_gib"],
                "kv_headroom_gib": round(max(2.0, min(5.0, chosen["hbm_gib"] * 0.14)), 1),
                "tags": base_tags[:4],
                "backends": ["llamacpp"],
                "vllm_args": llama_args,
                "downloads": downloads,
                "likes": likes,
                "variants": variants[:10],
                "custom": True,
            })
        else:
            st_bytes = 0
            for s in siblings:
                if isinstance(s, dict) and str(s.get("rfilename") or "").endswith(".safetensors"):
                    sz = s.get("size") or (s.get("lfs") or {}).get("size") or 0
                    if isinstance(sz, (int, float)) and sz > 0:
                        st_bytes += int(sz)
            quant, vargs = _detect_safetensors_quant(repo)
            if st_bytes >= 200 * 1024 ** 2:
                vram_gib = round((st_bytes / GIB) * 1.08, 2)
            else:
                st_meta = m.get("safetensors") if isinstance(m.get("safetensors"), dict) else {}
                tot_p = float(st_meta.get("total") or 0.0)
                if tot_p < 5e8:
                    continue
                bpp = {"AWQ": 0.56, "GPTQ": 0.56, "INT4": 0.56, "MXFP4": 0.56, "FP8": 1.05}.get(quant, 2.0)
                vram_gib = round((tot_p * bpp / GIB) * 1.08, 2)
            is_trill = any(k in low for k in ("muse-glimmer-1.5-30b-int4", "qwen4-35b-a3b-fp8", "nemochonk-nano"))
            backends = ["trill"] if is_trill else ["vllm"]
            if "vllm" in backends:
                if "qwen3" in low and "coder" in low:
                    vargs.extend(["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"])
                elif "qwen3" in low:
                    vargs.extend(["--reasoning-parser", "qwen3"])
                elif "deepseek-r1" in low:
                    vargs.extend(["--reasoning-parser", "deepseek_r1"])
            ctx = 131_072 if any(k in low for k in ("qwen3", "qwen4", "gemma-3", "llama-3", "devstral", "muse")) else 32_768
            results.append({
                "id": _slugify(short_name),
                "label": short_name,
                "detail": f"{family} · {quant} · {_format_downloads(downloads)} dl",
                "family": family,
                "model": repo,
                "repo": repo,
                "drafter": "",
                "quant": quant,
                "max_model_len": ctx,
                "hbm_gib": vram_gib,
                "kv_headroom_gib": round(max(2.0, min(6.0, vram_gib * 0.16)), 1),
                "tags": base_tags[:4],
                "backends": backends,
                "vllm_args": vargs,
                "downloads": downloads,
                "likes": likes,
                "variants": [],
                "custom": True,
            })

    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live Hugging Face search for TrillEngine Model Hub")
    ap.add_argument("--query", default="", help="Search query")
    ap.add_argument("--mode", choices=("all", "gguf", "safetensors"), default="all")
    ap.add_argument("--sort", choices=("downloads", "trending", "likes"), default="downloads")
    ap.add_argument("--limit", type=int, default=16)
    args = ap.parse_args(argv)
    try:
        items = search_hf(args.query, mode=args.mode, sort=args.sort, limit=args.limit)
    except urllib.error.HTTPError as exc:
        print(f"Hugging Face HTTP {exc.code}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(items))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
