"""A first-come-first-served gate, used by both serving engines."""
from __future__ import annotations

import collections
import threading
from typing import Any, Callable, Deque, Optional


class FairGate:
    """Lets at most `capacity` holders in, in the order they asked. Not re-entrant.

    Its methods are safe to call from a finaliser: an abandoned generator is closed by the garbage collector in
    whatever thread happens to allocate next, possibly one that is inside these very methods. Hence the re-entrant
    lock behind the condition. A finaliser must still never wait for a place, so it uses `try_acquire`.
    """

    def __init__(self, capacity: int = 1) -> None:
        self._cond = threading.Condition(threading.RLock())
        self._queue: Deque[object] = collections.deque()
        self.free = capacity

    def acquire(self, give_up: Optional[Callable[[], bool]] = None) -> bool:
        """Wait for a place. Returns False if `give_up()` turned true first (checked on every release)."""
        me = object()
        with self._cond:
            self._queue.append(me)
            try:
                while not self.free or self._queue[0] is not me:
                    if give_up is not None and give_up():
                        return False
                    self._cond.wait(None if give_up is None else 0.05)
                self.free -= 1
                return True
            finally:
                self._queue.remove(me)
                self._cond.notify_all()

    def try_acquire(self) -> bool:
        """Take a place only if one is free and nobody is waiting for it."""
        with self._cond:
            if not self.free or self._queue:
                return False
            self.free -= 1
            return True

    def release(self) -> None:
        with self._cond:
            self.free += 1
            self._cond.notify_all()

    def __enter__(self) -> "FairGate":
        self.acquire()
        return self

    def __exit__(self, *_: Any) -> None:
        self.release()


__all__ = ["FairGate"]
