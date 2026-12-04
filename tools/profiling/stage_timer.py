"""Low-interference staged timers. Default unused outside profiling scripts."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Dict, List, Optional


def _stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p90": None,
            "std": None,
            "min": None,
            "max": None,
        }
    xs = sorted(float(v) for v in values)
    n = len(xs)
    mean = sum(xs) / n
    if n == 1:
        std = 0.0
    else:
        std = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1))
    mid = n // 2
    if n % 2:
        median = xs[mid]
    else:
        median = 0.5 * (xs[mid - 1] + xs[mid])
    p90_i = min(n - 1, max(0, int(math.ceil(0.9 * n) - 1)))
    return {
        "n": n,
        "mean": mean,
        "median": median,
        "p90": xs[p90_i],
        "std": std,
        "min": xs[0],
        "max": xs[-1],
    }


class StageTimer:
    """CUDA Event timing for GPU stages; perf_counter for CPU-only stages.

    Events are recorded on the current stream. ``flush()`` synchronizes once
    per training step so individual ops are not fenced.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self._pending = []
        self.gpu_ms = defaultdict(list)
        self.cpu_ms = defaultdict(list)
        self._active = 0

    def reset_records(self) -> None:
        self.gpu_ms.clear()
        self.cpu_ms.clear()
        self._pending.clear()
        self._active = 0

    @contextmanager
    def stage(self, name: str, *, cuda: bool = True):
        if not self.enabled:
            yield
            return
        import torch

        self._active += 1
        try:
            if cuda and torch.cuda.is_available():
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                cpu0 = time.perf_counter()
                start.record()
                try:
                    yield
                finally:
                    end.record()
                    cpu1 = time.perf_counter()
                    self._pending.append((name, start, end, (cpu1 - cpu0) * 1000.0))
            else:
                cpu0 = time.perf_counter()
                try:
                    yield
                finally:
                    self.cpu_ms[name].append((time.perf_counter() - cpu0) * 1000.0)
        finally:
            self._active -= 1

    def flush(self) -> None:
        """Resolve pending CUDA events. Call once at the end of a step."""
        if not self._pending:
            return
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for name, start, end, cpu_ms in self._pending:
            self.gpu_ms[name].append(float(start.elapsed_time(end)))
            self.cpu_ms[name + "_launch"].append(float(cpu_ms))
        self._pending.clear()

    def snapshot(self) -> Dict[str, dict]:
        names = sorted(set(self.gpu_ms) | set(self.cpu_ms))
        out = {}
        for name in names:
            out[name] = {
                "gpu_ms": _stats(self.gpu_ms.get(name, [])),
                "cpu_or_launch_ms": _stats(self.cpu_ms.get(name, [])),
                "unit": "milliseconds",
            }
        return out
