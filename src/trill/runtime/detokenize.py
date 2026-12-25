"""Streaming detokenizer whose cost per step does not grow with the reply.

Token ids cannot be decoded one by one: a character may be split over several tokens, and many tokenizers drop
or add a space at the start of a sequence. Decoding the whole reply again at every step is correct but
quadratic. This decodes a short sliding window instead: the text of the last finished piece plus the new
tokens, minus the text of that piece alone.
"""
from __future__ import annotations

from typing import Callable, List, Sequence

_REPLACEMENT = "\ufffd"


class IncrementalDecoder:
    """Feed token ids, get back the text that became final."""

    def __init__(self, decode: Callable[[List[int]], str]) -> None:
        self._decode = decode
        self._ids: List[int] = []
        self._start = 0  # the window starts here
        self._read = 0   # text up to here has been emitted

    def push(self, token_ids: Sequence[int]) -> str:
        """Add tokens. Returns new text, or "" while the last character is still incomplete."""
        self._ids.extend(int(t) for t in token_ids)
        return self._advance(final=False)

    def flush(self) -> str:
        """Emit whatever is left, even if it ends in an incomplete character."""
        return self._advance(final=True)

    def _advance(self, *, final: bool) -> str:
        if self._read == len(self._ids):
            return ""
        before = self._decode(self._ids[self._start : self._read]) if self._read > self._start else ""
        after = self._decode(self._ids[self._start :])
        if after.endswith(_REPLACEMENT) and not final:
            return ""
        same = len(before)
        if not after.startswith(before):  # a tokenizer that rewrites text across token boundaries
            same = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b), min(len(before), len(after)))
        self._start, self._read = self._read, len(self._ids)
        return after[same:]


__all__ = ["IncrementalDecoder"]
