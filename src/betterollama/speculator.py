"""Prompt-Lookup Suffix/N-gram Speculative Cache & Speculative Telemetry Tracker.

Implements zero-VRAM Prompt Lookup Decoding (PLD / REST-inspired suffix matching)
that accelerates code refactoring, JSON generation, and multi-turn chat by indexing
token/word n-grams across conversation history, plus tracks draft acceptance rates.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass
class SpeculativeStats:
    total_requests: int = 0
    total_tokens_generated: int = 0
    total_eval_seconds: float = 0.0
    drafted_tokens: int = 0
    accepted_tokens: int = 0

    @property
    def avg_tokens_per_sec(self) -> float:
        if self.total_eval_seconds <= 0:
            return 0.0
        return self.total_tokens_generated / self.total_eval_seconds

    @property
    def acceptance_rate_pct(self) -> float:
        if self.drafted_tokens <= 0:
            return 0.0
        return (self.accepted_tokens / self.drafted_tokens) * 100.0


class PromptLookupCache:
    """Fast bounded Suffix/N-gram index for zero-VRAM code & context speculation.

    Indexes 3-grams to 5-grams in reverse recency order (most recent context wins)
    and proposes up to `max_draft` continuation tokens in O(1) dictionary lookup.
    """

    def __init__(self, ngram_min: int = 3, ngram_max: int = 5, max_entries: int = 32768) -> None:
        self.ngram_min = max(2, ngram_min)
        self.ngram_max = max(self.ngram_min, ngram_max)
        self.max_entries = max_entries
        self._table: Dict[Tuple[str, ...], Tuple[str, ...]] = {}

    def clear(self) -> None:
        self._table.clear()

    def ingest_tokens(self, tokens: Sequence[str], draft_horizon: int = 8) -> None:
        n = len(tokens)
        if n <= self.ngram_min:
            return
        if len(self._table) > self.max_entries:
            self._table.clear()

        for k in range(self.ngram_min, self.ngram_max + 1):
            limit = n - k
            for i in range(limit):
                key = tuple(tokens[i : i + k])
                continuation = tuple(tokens[i + k : min(n, i + k + draft_horizon)])
                if continuation:
                    # Later occurrences overwrite earlier ones (recency bias for code edits)
                    self._table[key] = continuation

    def propose(self, prefix_tokens: Sequence[str], max_draft: int = 6) -> List[str]:
        if len(prefix_tokens) < self.ngram_min:
            return []
        # Try longest suffix match first (highest precision)
        for k in range(min(self.ngram_max, len(prefix_tokens)), self.ngram_min - 1, -1):
            key = tuple(prefix_tokens[-k:])
            hit = self._table.get(key)
            if hit:
                return list(hit[:max_draft])
        return []
