#!/usr/bin/env python3
"""The hunter's line to Colab. Runs in the Python of the official `colab` tool and uses its login.

Reads one JSON command per line from stdin and writes one JSON answer per line to stdout. Every command runs
in its own thread: Google works on a TPU request for up to four minutes, and the hunter has to see the
account's machines during that time. The process ends when stdin closes.

  {"id": 1, "do": "list"}
      -> {"id": 1, "machines": [{"endpoint", "accelerator", "variant", "shape", "name"}]}     name "?" = no local session
  {"id": 2, "do": "ask", "accelerator": "V6E1", "session": "tpu-v6e1"}
      -> {"id": 2, "endpoint": ..., "session": "tpu-v6e1", "seconds": 217.3}                  a machine, registered as a session
      -> {"id": 2, "error": ..., "status": 502, "outcome": null, "seconds": 240.9}            none
         with "sent": false if it failed before the request itself
  {"id": 3, "do": "adopt", "endpoint": ..., "session": "tpu-v6e1"}
      -> {"id": 3, "endpoint": ..., "session": "tpu-v6e1"}
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import threading
import time
import uuid
from typing import Any, Dict, List, NamedTuple, Optional
from urllib.parse import urljoin

ANSWER_LIMIT_S = 285.0  # Google cuts a request after 240 s
LOOK_LIMIT_S = 20.0

# The tool prints messages and may ask for input. Neither may end up in the conversation with the hunter.
commands, answers = sys.stdin, sys.stdout
sys.stdin, sys.stdout = open(os.devnull, encoding="utf-8"), sys.stderr

from colab_cli.client import (  # noqa: E402
    Accelerator,
    Assignment,
    ColabRequestError,
    PostAssignmentResponse,
    RuntimeProxyInfo,
    Shape,
    Variant,
)
from colab_cli.common import State, _apply_proxy_info  # noqa: E402
from colab_cli.state import SessionState  # noqa: E402

_write_lock = threading.Lock()
_states: Dict[str, State] = {}
_states_lock = threading.Lock()


def connection(purpose: str, limit_s: float) -> State:
    """A login with its own connection and its own time limit, so that a held request blocks nothing else."""
    with _states_lock:
        if purpose not in _states:
            state = State()
            session = state.client.session
            send = session.request
            session.request = lambda *a, **k: send(*a, **{**k, "timeout": limit_s})
            _states[purpose] = state
        return _states[purpose]


def look() -> State:
    return connection("look", LOOK_LIMIT_S)


class Machine(NamedTuple):
    endpoint: str
    accelerator: str
    variant: str
    shape: str
    proxy: Optional[RuntimeProxyInfo]  # None while the machine cannot be reached yet


def machines() -> List[Machine]:
    """The account's machines, read leniently: one accelerator that the tool does not know must not hide the others."""
    client = look().client
    if client.use_public_api:
        return [Machine(m.endpoint, m.accelerator.value, m.variant.name, m.machine_shape.name, m.runtime_proxy_info) for m in client.list_assignments()]
    answer = client._issue_request(urljoin(client.colab_domain, "/tun/m/assignments"), schema=Dict[str, Any]) or {}
    found = []
    for m in answer.get("assignments") or []:
        try:
            proxy = RuntimeProxyInfo.model_validate(m.get("runtimeProxyInfo"))
        except ValueError:
            proxy = None
        variant = {1: "GPU", 2: "TPU"}.get(m.get("variant"), "DEFAULT")
        shape = "HIGH_RAM" if m.get("machineShape") == 1 else "STANDARD"
        found.append(Machine(m["endpoint"], str(m.get("accelerator") or "NONE"), variant, shape, proxy))
    return found


def register(state: State, session: str, m: Machine) -> str:
    """Store the machine under a local name, like `colab new` does. Never takes over the name of another live machine."""
    try:
        alive = {each.endpoint for each in machines()}
    except Exception:
        alive = None  # cannot tell, so every name that is known counts as taken
    name, n = session, 2
    while (known := state.store.get(name)) is not None and known.endpoint != m.endpoint and (alive is None or known.endpoint in alive):
        name, n = f"{session}-{n}", n + 1
    s = SessionState(name=name, token="", url="", endpoint=m.endpoint, variant=m.variant, accelerator=m.accelerator, machine_shape=m.shape)
    _apply_proxy_info(s, m.proxy)
    state.store.add(s)
    with contextlib.suppress(Exception):
        details = {"endpoint": m.endpoint, "variant": m.variant, "accelerator": m.accelerator, "machine_shape": m.shape}
        state.history.log_event(name, "session_created", details)
    return name


def do_list(_: Dict[str, Any]) -> Dict[str, Any]:
    names = {s.endpoint: s.name for s in look().store.list().values()}
    return {
        "machines": [
            {"endpoint": m.endpoint, "accelerator": m.accelerator, "variant": m.variant, "shape": m.shape, "name": names.get(m.endpoint, "?")}
            for m in machines()
        ]
    }


def do_adopt(cmd: Dict[str, Any]) -> Dict[str, Any]:
    m = next((m for m in machines() if m.endpoint == cmd["endpoint"]), None)
    if m is None:
        return {"error": "the machine is no longer in the account's list"}
    if m.proxy is None:
        return {"error": "the machine cannot be reached yet"}
    return {"endpoint": m.endpoint, "session": register(look(), cmd["session"], m)}


def do_ask(cmd: Dict[str, Any]) -> Dict[str, Any]:
    accelerator = Accelerator(cmd["accelerator"])
    variant = Variant.TPU if accelerator in (Accelerator.V5E1, Accelerator.V6E1) else Variant.GPU
    state = connection(variant.value, ANSWER_LIMIT_S)
    notebook, client = uuid.uuid4(), state.client
    try:
        got = client._get_assignment(notebook, variant, accelerator, Shape.STANDARD)
    except BaseException as exc:
        return {**explain(exc), "sent": False}
    if not isinstance(got, Assignment):
        got = client._post_assignment(notebook, got.token, variant, accelerator, Shape.STANDARD)
    if not isinstance(got, (Assignment, PostAssignmentResponse)):
        return {"error": "an answer without a machine"}
    machine = Machine(got.endpoint, accelerator.value, variant.value, Shape.STANDARD.name, got.runtime_proxy_info)
    return {"endpoint": got.endpoint, "session": register(state, cmd["session"], machine)}


def explain(exc: BaseException) -> Dict[str, Any]:
    """What went wrong, without addresses or tokens: the HTTP status and Colab's own result code say it all."""
    if isinstance(exc, ColabRequestError):
        status: Optional[int] = getattr(exc.response, "status_code", None)
        body = str(getattr(exc, "response_body", "") or "")
        outcome = re.search(r'"outcome"\s*:\s*(\d+)', body)
        reason = getattr(exc.response, "reason", "") or "refused"
        return {"error": f"HTTP {status} {reason}", "status": status, "outcome": int(outcome[1]) if outcome else None}
    if type(exc).__name__ == "ValidationError":  # HTTP 200, but no machine in it
        outcome = re.search(r"['\"]outcome['\"]\s*:\s*(\d+)", str(getattr(exc, "errors", lambda: "")()))
        return {"error": "an answer without a machine", "status": 200, "outcome": int(outcome[1]) if outcome else None}
    kind = type(exc).__name__
    # No login: the tool gives up, asks for a code that nobody can type here, or Google refuses to renew it.
    if isinstance(exc, (SystemExit, EOFError)) or (kind == "RefreshError" and not getattr(exc, "retryable", False)):
        return {"error": "login required: not authenticated", "status": 401}
    if "Timeout" in kind:
        return {"error": f"timed out ({kind})"}
    return {"error": f"connection aborted ({kind})"}


DO = {"list": do_list, "ask": do_ask, "adopt": do_adopt}


def tell(answer: Dict[str, Any]) -> None:
    with _write_lock:
        answers.write(json.dumps(answer) + "\n")
        answers.flush()


def serve(cmd: Dict[str, Any]) -> None:
    started = time.monotonic()
    try:
        answer = DO[cmd["do"]](cmd)
    except BaseException as exc:  # a login problem ends in SystemExit
        answer = explain(exc)
    tell({"id": cmd.get("id"), "seconds": round(time.monotonic() - started, 1), **answer})


def main() -> int:
    tell({"id": 0, "ready": True})
    for line in commands:
        if line.strip():
            threading.Thread(target=serve, args=(json.loads(line),), daemon=True).start()
    return 0


if __name__ == "__main__":
    code = main()
    sys.stderr.flush()
    os._exit(code)  # a request that is still held must not keep the process alive
