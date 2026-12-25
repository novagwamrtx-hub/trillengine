"""Measure what a client of `trill serve` really gets, over HTTP.

The kernel benchmarks in this folder time the model alone. This one times the server, so it includes sampling,
prefix reuse, detokenisation and queueing:

  1. chat     time to first token on the first turn, and on follow-up turns that repeat the conversation
  2. decode   tokens per second at temperature 0 and 0.7 (speculation must help at both)
  3. load     several requests at once: total tokens per second and the slowest first token

    python scripts/bench_serving_live.py --url http://127.0.0.1:8000 --json-out serving.json

Uses only the standard library. The first request of each kind also compiles kernels, so every section runs an
unmeasured warm-up first.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List

TASKS = {
    "math": "A train travels 180 km at 60 km/h, then 240 km at 80 km/h. What is its average speed? Show each step.",
    "json": "Return a JSON array with the 8 planets: name, radius_km, moons, distance_from_sun_million_km. JSON only.",
    "code": "Write a Python function for the longest increasing subsequence in O(n log n), with a docstring and three tests.",
}
WORDS = "engine tensor cache token memory layer update review branch window server client request signal buffer kernel".split()


def ask(url: str, messages: List[Dict[str, str]], *, max_tokens: int, temperature: float, seed: int = 1) -> Dict[str, Any]:
    """One streamed chat request."""
    body = {
        "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "seed": seed, "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, first, text, usage = time.perf_counter(), None, [], {}
    try:
        reply = urllib.request.urlopen(req, timeout=1800)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}") from exc
    with reply:
        for raw in reply:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: {"):
                continue
            event = json.loads(line[6:])
            if event.get("error"):
                raise SystemExit(f"the server failed mid-stream: {event['error'].get('message')}")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                    first = first or time.perf_counter()
                    text.append(delta.get("content") or "")
    if not usage:
        raise SystemExit("the stream ended without usage numbers, so nothing can be measured")
    end = time.perf_counter()
    first = first or end
    tokens = int(usage.get("completion_tokens", 0))
    return {
        "ttft_s": first - start,
        "tok_s": (tokens - 1) / (end - first) if tokens > 1 and end > first else 0.0,
        "tokens": tokens,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
        "text": "".join(text),
        "seconds": end - start,
    }


def filler(words: int, seed: int) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(words))


def bench_chat(url: str, sizes: List[int], turns: int) -> List[Dict[str, Any]]:
    rows = []
    for size in sizes:
        messages = [{"role": "user", "content": f"Notes {time.time_ns()}: {filler(size, size)}\n\nReply with one short sentence."}]
        for turn in range(turns):
            r = ask(url, messages, max_tokens=48, temperature=0.0)
            rows.append({"section": "chat", "words": size, "turn": turn + 1, **{k: r[k] for k in ("prompt_tokens", "cached_tokens", "ttft_s")}})
            messages += [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": f"Tool result: {filler(150, turn)}. Continue."}]
    return rows


def bench_decode(url: str, tokens: int, repeats: int) -> List[Dict[str, Any]]:
    rows = []
    for name, prompt in TASKS.items():
        for temperature in (0.0, 0.7):
            runs = [ask(url, [{"role": "user", "content": prompt}], max_tokens=tokens, temperature=temperature, seed=s) for s in range(repeats)]
            rows.append({"section": "decode", "task": name, "temperature": temperature, "tok_s": statistics.median(r["tok_s"] for r in runs), "tokens": sum(r["tokens"] for r in runs)})
    return rows


def bench_load(url: str, levels: List[int], tokens: int) -> List[Dict[str, Any]]:
    rows = []
    for n in levels:
        out: List[Dict[str, Any]] = []
        prompts = list(TASKS.values())
        threads = [
            threading.Thread(target=lambda i=i: out.append(ask(url, [{"role": "user", "content": f"({i}) {prompts[i % len(prompts)]}"}], max_tokens=tokens, temperature=0.7, seed=i)))
            for i in range(n)
        ]
        start = time.perf_counter()
        [t.start() for t in threads]
        [t.join() for t in threads]
        wall = time.perf_counter() - start
        if len(out) != n:
            raise SystemExit(f"{n - len(out)} of {n} parallel requests failed")
        rows.append({"section": "load", "parallel": n, "total_tok_s": sum(r["tokens"] for r in out) / wall, "worst_ttft_s": max(r["ttft_s"] for r in out)})
    return rows


def table(rows: List[Dict[str, Any]]) -> str:
    cols = [c for c in rows[0] if c != "section"]
    show = lambda v: f"{v:.3f}" if isinstance(v, float) and v < 10 else f"{v:,.0f}" if isinstance(v, (int, float)) else str(v)  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    return "\n".join(lines + ["| " + " | ".join(show(r[c]) for c in cols) + " |" for r in rows])


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--sizes", default="1500,6000,20000", help="words in the first chat message")
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=384)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--parallel", default="1,4")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    url = args.url.rstrip("/")

    print("warming up (compiles kernels)...", flush=True)
    for temperature in (0.0, 0.7):
        ask(url, [{"role": "user", "content": filler(600, 0)}], max_tokens=args.tokens, temperature=temperature)
    rows: List[Dict[str, Any]] = []
    for title, part in (
        ("Chat: time to first token", lambda: bench_chat(url, [int(x) for x in args.sizes.split(",")], args.turns)),
        ("Decode speed, one request", lambda: bench_decode(url, args.tokens, args.repeats)),
        ("Parallel requests", lambda: bench_load(url, [int(x) for x in args.parallel.split(",")], args.tokens)),
    ):
        got = part()
        rows += got
        print(f"\n### {title}\n\n{table(got)}", flush=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({"url": url, "rows": rows}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
