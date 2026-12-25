"""Lightweight zero-dependency MCP server exposing local TrillEngine sd-server (:8001) to OpenCode.

Tools:
  - `generate_image`: Text-to-image via `POST /v1/images/generations`
  - `edit_image`:     Image editing via `POST /v1/images/edits` (multipart/form-data)

Automatically injects the Qwen-Image-2.1 Uncensored Omni v0.2 8-step Turbo LoRA tag
when enabled (default) so every generation runs in ~8 steps at CFG 1.0 (~15s on A100).
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

BASE_URL = os.environ.get("TRILL_IMAGE_URL", "http://127.0.0.1:8001").rstrip("/")
DEFAULT_LORA = os.environ.get("TRILL_IMAGE_LORA", "<lora:chatrlabs-omni-turbo-v0.2-8step-fp32:1>")
DEFAULT_OUT_DIR = Path(
    os.environ.get("TRILL_IMAGE_OUT_DIR") or (Path.home() / "Pictures" / "TrillEngine")
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "generate_image",
        "description": (
            "Generate an image using the local Qwen-Image-2.1 Uncensored Omni v0.2 Q6_K "
            "server (sd-server on localhost:8001) and save it as a PNG file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Detailed visual prompt describing the image to generate.",
                },
                "size": {
                    "type": "string",
                    "description": "Resolution WxH, e.g. '1024x1024', '768x1152', '1152x768', '1280x720'.",
                    "default": "1024x1024",
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional absolute file path for the saved PNG. Defaults to ~/Pictures/TrillEngine/.",
                },
                "use_turbo_lora": {
                    "type": "boolean",
                    "description": "Append the 8-step Turbo LoRA tag automatically (default: true).",
                    "default": True,
                },
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "edit_image",
        "description": (
            "Edit an existing image (or combine multiple reference images) using the local "
            "Qwen-Image-2.1 Uncensored Omni v0.2 Q6_K server and save the result as a PNG file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "One or more local file paths to reference image(s) to edit.",
                },
                "prompt": {
                    "type": "string",
                    "description": "Editing instructions describing what to change or preserve.",
                },
                "size": {
                    "type": "string",
                    "description": "Output resolution WxH, e.g. '1024x1024', '768x1152', '1152x768'.",
                    "default": "1024x1024",
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional absolute file path for the saved PNG. Defaults to ~/Pictures/TrillEngine/.",
                },
                "use_turbo_lora": {
                    "type": "boolean",
                    "description": "Append the 8-step Turbo LoRA tag automatically (default: true).",
                    "default": True,
                },
            },
            "required": ["image_paths", "prompt"],
        },
    },
]


def _with_lora(prompt: str, use_turbo: bool) -> str:
    p = prompt.strip()
    if use_turbo and DEFAULT_LORA and "<lora:" not in p.lower():
        return f"{p} {DEFAULT_LORA}"
    return p


def _resolve_out_path(output_path: str | None, prefix: str) -> Path:
    if output_path and output_path.strip():
        out = Path(output_path.strip()).expanduser()
        if out.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            out = out.with_suffix(".png")
        out.parent.mkdir(parents=True, exist_ok=True)
        return out
    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return DEFAULT_OUT_DIR / f"{prefix}-{stamp}-{uuid.uuid4().hex[:6]}.png"


def _call_generate(args: dict[str, Any]) -> dict[str, Any]:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")
    size = str(args.get("size") or "1024x1024").strip()
    use_turbo = bool(args.get("use_turbo_lora", True))
    out_path = _resolve_out_path(args.get("output_path"), "gen")

    payload = json.dumps({
        "prompt": _with_lora(prompt, use_turbo),
        "size": size,
        "n": 1,
        "response_format": "b64_json",
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/images/generations",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    dt = time.perf_counter() - t0

    b64 = (data.get("data") or [{}])[0].get("b64_json")
    if not b64:
        raise RuntimeError(f"Unexpected response from sd-server: {json.dumps(data)[:300]}")
    raw = base64.b64decode(b64)
    out_path.write_bytes(raw)
    return {
        "saved_path": str(out_path.resolve()),
        "size": size,
        "bytes": len(raw),
        "elapsed_s": round(dt, 2),
    }


def _encode_multipart(fields: list[tuple[str, str]], files: list[tuple[str, str, str, bytes]]) -> tuple[bytes, str]:
    boundary = f"----TrillImgMCP{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        chunks.append(value.encode("utf-8"))
        chunks.append(b"\r\n")
    for field_name, filename, content_type, body in files:
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode()
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode())
        chunks.append(body)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _call_edit(args: dict[str, Any]) -> dict[str, Any]:
    raw_paths = args.get("image_paths")
    if isinstance(raw_paths, str):
        raw_paths = [raw_paths]
    if not isinstance(raw_paths, list) or not raw_paths:
        raise ValueError("image_paths must be a non-empty list of local image paths")
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")
    size = str(args.get("size") or "1024x1024").strip()
    use_turbo = bool(args.get("use_turbo_lora", True))
    out_path = _resolve_out_path(args.get("output_path"), "edit")

    files: list[tuple[str, str, str, bytes]] = []
    field_name = "image[]" if len(raw_paths) > 1 else "image"
    for rp in raw_paths:
        p = Path(str(rp)).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Reference image not found: {p}")
        ctype = mimetypes.guess_type(p.name)[0] or "image/png"
        files.append((field_name, p.name, ctype, p.read_bytes()))

    fields = [
        ("prompt", _with_lora(prompt, use_turbo)),
        ("size", size),
        ("n", "1"),
        ("response_format", "b64_json"),
    ]
    body, content_type = _encode_multipart(fields, files)
    req = urllib.request.Request(
        f"{BASE_URL}/v1/images/edits",
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    dt = time.perf_counter() - t0

    b64 = (data.get("data") or [{}])[0].get("b64_json")
    if not b64:
        raise RuntimeError(f"Unexpected response from sd-server: {json.dumps(data)[:300]}")
    raw = base64.b64decode(b64)
    out_path.write_bytes(raw)
    return {
        "saved_path": str(out_path.resolve()),
        "inputs": [str(Path(str(rp)).expanduser()) for rp in raw_paths],
        "size": size,
        "bytes": len(raw),
        "elapsed_s": round(dt, 2),
    }


def _send(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def _handle(req: dict[str, Any]) -> None:
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return
    if method == "initialize":
        proto = str(params.get("protocolVersion") or "2024-11-05")
        _send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "trill-image", "version": "1.0.0"},
            },
        })
        return
    if method == "ping":
        _send({"jsonrpc": "2.0", "id": req_id, "result": {}})
        return
    if method == "tools/list":
        _send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        return
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        try:
            if name == "generate_image":
                res = _call_generate(arguments)
            elif name == "edit_image":
                res = _call_edit(arguments)
            else:
                raise ValueError(f"Unknown tool: {name}")
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, indent=2)}],
                    "isError": False,
                },
            })
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"sd-server HTTP {exc.code}: {detail}"}],
                    "isError": True,
                },
            })
        except Exception as exc:
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            })
        return

    if req_id is not None:
        _send({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        })


def main() -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(msg, dict):
            _handle(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
