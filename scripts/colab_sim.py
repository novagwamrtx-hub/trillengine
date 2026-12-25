"""A Colab for tests that behaves like the real one did in three weeks of logged requests.

Time is virtual and nothing leaves the computer. The rules, with their evidence, are in
docs/research/09-colab-hunting.md:

TPU  A half-hour window starts with the first request, or with the first after ten quiet minutes. Google works
     on 6 requests per window, v5e1 and v6e1 together, and refuses the others within a second (503). A request
     that is worked on ends with a 502 after 240 s, unless a machine appears after 193 to 220 s. That happens
     whether or not somebody still waits for the answer. While a TPU is held, every TPU request gets a 412.
GPU  Turned down after 30 s (503), or a machine.
     A machine nobody uses disappears after 21 minutes.
"""
from __future__ import annotations

import dataclasses
import heapq
import itertools
import random
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import hunt_apex as ha

WINDOW_S, PER_WINDOW, QUIET_S = 1800.0, 6, 600.0
UNUSED_S = 21 * 60.0


class MeasuredColab:
    tick_s = 1.0

    def __init__(
        self,
        *,
        seed: int = 1,
        chance: Optional[Dict[str, float]] = None,  # per request that is worked on, e.g. {"v6e1": 0.017}
        start_epoch: float = 1_798_200_000.0,
        balance: float = 500.0,
    ) -> None:
        self.rng = random.Random(seed)
        self.chance = chance or {}
        self.balance = balance
        self._now = start_epoch
        self.t0 = start_epoch
        self._due: List[Tuple[float, int, Callable[[], None]]] = []
        self._ids = itertools.count(1)
        self.machines: Dict[str, ha.SessionEntry] = {}
        self.used: set[str] = set()  # endpoints that somebody works on
        self.requests: List[Tuple[float, str, str]] = []  # (seconds since the start, target, what became of it)
        self.asked: Dict[str, int] = {}  # requests per target, whatever became of them
        self.stopped: List[str] = []
        self.hooks: List[str] = []
        self.probes = 0
        self._window = self._last_tpu = -1e18
        self._in_window = 0
        # What a test can arrange, by number of the request for that target (1, 2, ...)
        self.deliver: Dict[Tuple[str, int], float] = {}  # a machine this many seconds after the request
        self.cut: Dict[Tuple[str, int], Tuple[float, ha.Answer]] = {}  # the connection ends early; Google goes on
        self.answer: Dict[Tuple[str, int], ha.Answer] = {}  # an answer Google gives at once
        self.unreadable: Callable[[float], bool] = lambda t: False  # the list of machines cannot be read
        self.empty: Callable[[float], bool] = lambda t: False  # the list is wrongly empty
        self.probe: Optional[Callable[[str, str], Dict[str, Any]]] = None

    # -- time ----------------------------------------------------------------------------------------------

    def now(self) -> float:
        return self._now

    @property
    def elapsed(self) -> float:
        return self._now - self.t0

    def at(self, seconds: float, do: Callable[[], None]) -> None:
        """Let something happen this many seconds after the start."""
        heapq.heappush(self._due, (self.t0 + seconds, next(self._ids), do))

    def sleep(self, seconds: float, stop_event: threading.Event) -> None:
        until = self._now + max(0.0, seconds)
        while self._due and self._due[0][0] <= until:
            self._now, _, do = heapq.heappop(self._due)
            do()
        self._now = until

    # -- machines ------------------------------------------------------------------------------------------

    def add(self, key: str, name: str = "?") -> str:
        endpoint = f"sim-{key}-{next(self._ids)}"
        kind = ha.ACCELERATOR_CATALOG[key].kind.upper()
        self.machines[endpoint] = ha.SessionEntry(name, endpoint, key.upper(), "STANDARD", kind, orphan=name == "?", hw_key=key)
        self.at(self.elapsed + UNUSED_S, lambda: self._reclaim(endpoint))
        return endpoint

    def _reclaim(self, endpoint: str) -> None:
        if endpoint not in self.used:
            self.machines.pop(endpoint, None)

    def look(self) -> Optional[List[ha.SessionEntry]]:
        if self.unreadable(self.elapsed):
            return None
        return [] if self.empty(self.elapsed) else [dataclasses.replace(m) for m in self.machines.values()]

    def list_sessions(self) -> List[ha.SessionEntry]:
        return self.look() or []

    def adopt_session(self, target_key: str, session_name: str, endpoint: str = "") -> Tuple[bool, str]:
        m = next((m for m in self.machines.values() if m.hw_key == target_key and endpoint in ("", m.endpoint)), None)
        if m is None:
            return False, "NO_MATCHING_ASSIGNMENTS"
        m.name, m.orphan = session_name, False
        return True, f"ADOPTED name={session_name} endpoint={m.endpoint} accelerator={m.hardware}"

    def stop_session(self, session_name: str) -> Tuple[bool, str]:
        gone = [e for e, m in self.machines.items() if session_name in (e, m.name)]
        for endpoint in gone:
            del self.machines[endpoint]
        self.stopped.append(session_name)
        return bool(gone), "stopped" if gone else "no such session"

    # -- requests ------------------------------------------------------------------------------------------

    def begin_request(self, target_key: str, session_name: str, limit_s: float) -> ha.PendingRequest:
        n = self.asked[target_key] = self.asked.get(target_key, 0) + 1
        verdict, after, ans = self._decide(target_key, n)
        self.requests.append((round(self.elapsed, 1), target_key, verdict))
        if verdict == "machine":
            granted, waits_until = ha.Answer(0, "", after), min(limit_s, self.cut.get((target_key, n), (1e9, None))[0])
            named = session_name if after <= waits_until else "?"

            def arrive() -> None:
                granted.endpoint = self.add(target_key, named)
                granted.session, granted.out = session_name, f"Allocated {granted.endpoint}"

            self.at(self.elapsed + after, arrive)
            ans = granted
        if (target_key, n) in self.cut and self.cut[target_key, n][0] < after:
            after, ans = self.cut[target_key, n]
        if limit_s < after:
            after, ans = limit_s, ha.Answer(124, f"TIMEOUT after {limit_s:.0f}s", limit_s)
        return ha._SimulatedRequest(self, self._now + after, ans)

    def _decide(self, key: str, n: int) -> Tuple[str, float, ha.Answer]:
        if (key, n) in self.answer:
            ans = self.answer[key, n]
            return "answered", ans.elapsed, ans
        tpu = ha.ACCELERATOR_CATALOG[key].kind == "tpu"
        if tpu:
            if self._now - self._last_tpu > QUIET_S:
                self._window, self._in_window = self._now, 0
            self._last_tpu = self._now
            if self._now - self._window >= WINDOW_S:
                self._window += WINDOW_S * ((self._now - self._window) // WINDOW_S)
                self._in_window = 0
            if self._in_window >= PER_WINDOW:
                return "refused", 0.6, ha.Answer(1, "HTTP 503 Service Unavailable", 0.6, 503)
            if any(m.variant == "TPU" for m in self.machines.values()) or len(self.machines) >= 3:
                return "412", 0.6, ha.Answer(1, "HTTP 412 Precondition Failed", 0.6, 412)
            self._in_window += 1
        if (key, n) in self.deliver:
            return "machine", self.deliver[key, n], ha.Answer(0, "", 0)
        if self.rng.random() < self.chance.get(key, 0.0):
            return "machine", self.rng.uniform(193, 220) if tpu else self.rng.uniform(8, 25), ha.Answer(0, "", 0)
        if tpu:
            return "worked on", 240.6, ha.Answer(1, "HTTP 502 Bad Gateway", 240.6, 502)
        return "worked on", 30.6, ha.Answer(1, "HTTP 503 Service Unavailable", 30.6, 503)

    # -- the rest of the interface -------------------------------------------------------------------------

    def usage(self) -> ha.UsageSnapshot:
        rate = sum(ha.ACCELERATOR_CATALOG[m.hw_key].est_cu_per_hr for m in self.machines.values())
        return ha.UsageSnapshot(True, self.balance, rate, len(self.machines))

    def probe_hardware(self, session_name: str, target_key: str) -> Dict[str, Any]:
        self.probes += 1
        self.used |= {e for e, m in self.machines.items() if m.name == session_name}
        if self.probe is not None:
            return self.probe(session_name, target_key)
        return ha.SimulatedColabBackend().probe_hardware(session_name, target_key)

    def run_hook(self, cmd: str, timeout: int, env: Dict[str, str], on_line: Optional[Callable[[str], None]] = None) -> Tuple[int, str]:
        self.hooks.append(cmd)
        return 0, "ok"

    def send_webhook(self, url: str, payload: Dict[str, Any]) -> Tuple[bool, str]:
        return True, "ok"

    def close(self) -> None:
        pass
