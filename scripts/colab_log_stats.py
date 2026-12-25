"""What Google did with the TPU and GPU requests in the `colab` tool's own log, and how well the rule explains it:
a half-hour window starts with the first TPU request, 6 requests are worked on in each, the others are refused.

    python scripts/colab_log_stats.py [colab.log]

Prints counts only: no tokens, addresses or names. The evidence behind docs/research/09-colab-hunting.md.
"""
from __future__ import annotations

import collections
import datetime as dt
import re
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d{3}) - \S+ - \w+ - (.*)$")
SENT = re.compile(r"^Request: POST https://\S+/tun/m/assign\?(\S+)")
ANSWERED = re.compile(r'"POST /tun/m/assign\?(\S+) HTTP/1\.\d" (\d+)')
WINDOW_S, PER_WINDOW, QUIET_S = 1800, 6, 600


class Request(NamedTuple):
    at: float
    target: str
    status: Optional[int]  # None: the client gave up before an answer came
    seconds: Optional[float]

    @property
    def refused(self) -> bool:
        return self.status == 503 and (self.seconds or 0) < 10


def read(path: Path) -> List[Request]:
    waiting: Dict[str, List[float]] = collections.defaultdict(list)
    done: List[Request] = []

    def target(query: str) -> str:
        return dict(p.split("=", 1) for p in query.split("&") if "=" in p).get("accelerator", "CPU")

    def key(query: str) -> str:
        return "&".join(p for p in query.split("&") if not p.startswith("authuser"))

    with path.open(encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = LINE.match(raw)
            if not line:
                continue
            now = dt.datetime.strptime(line[1], "%Y-%m-%d %H:%M:%S").timestamp() + int(line[2]) / 1000
            if sent := SENT.match(line[3]):
                waiting[key(sent[1])].append(now)
            elif (got := ANSWERED.search(line[3])) and waiting[key(got[1])]:
                start = waiting[key(got[1])].pop()
                done.append(Request(start, target(got[1]), int(got[2]), now - start))
    done += [Request(t, target(q), None, None) for q, times in waiting.items() for t in times]
    return sorted(done)


def explained(tpu: List[Request]) -> tuple[int, int]:
    """How many answers the rule predicts: refused at once, or worked on."""
    right = total = used = window = 0
    start = last = -1e18
    for r in tpu:
        if r.at - last > QUIET_S:
            start, window, used = r.at, 0, 0
        last = r.at
        if (n := int((r.at - start) // WINDOW_S)) != window:
            window, used = n, 0
        if r.status == 412:  # the account holds a machine; that uses up nothing
            continue
        total += 1
        right += (used >= PER_WINDOW) == r.refused
        used += not r.refused
    return right, total


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".config" / "colab-cli" / "colab.log"
    rows = read(path)
    table: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in rows:
        what = "refused at once" if r.refused else {200: "a machine", 412: "holds one already", None: "client gave up"}.get(r.status, "nothing found")
        table[r.target][what] += 1
    print(f"{len(rows)} requests for a machine" + (f", {dt.datetime.fromtimestamp(rows[0].at):%b %d} to {dt.datetime.fromtimestamp(rows[-1].at):%b %d}" if rows else ""))
    for name, counts in sorted(table.items()):
        print(f"  {name:5s} " + ", ".join(f"{n} {what}" for what, n in counts.most_common()))
    came = [f"{r.seconds:.0f} s" for r in rows if r.target in ("V6E1", "V5E1") and r.status == 200]
    if came:
        print("  TPUs arrived after " + ", ".join(came))
    right, total = explained([r for r in rows if r.target in ("V6E1", "V5E1")])
    print(f"The rule of {PER_WINDOW} TPU requests per half hour fits {right} of {total} requests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
