"""Official query strategy: native query entry, one REVIS correction after tracking.

REVIS query propagation is unchanged. Legacy aliases ``adaptive_pareto`` and
``pmt`` map to ``revis``. Names ``original`` / ``proposed`` / ``fixed_correction``
are rejected.
"""

from __future__ import annotations


def parse_query_strategy(raw) -> str:
    mode = str(raw).strip().lower()
    if mode in ("adaptive_pareto", "pmt"):
        mode = "revis"
    if mode != "revis":
        raise ValueError(
            "MODEL.QUERY_STRATEGY must be 'revis' "
            f"(retired: original / proposed / fixed_correction), got {raw!r}"
        )
    return mode
