"""Timing utilities."""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class Timer:
    start: float = 0.0
    end: float = 0.0

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.end = time.time()

    @property
    def elapsed(self) -> float:
        return self.end - self.start