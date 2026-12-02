"""Analyse the 50 snow CT scans of Dick et al. (2026) with openMinCut, along x, y and z.

Reads data/snowct_dick/*.mhd and writes one row per scan and axis to
results/snowct/results_dick.csv. The analysis is the one of run_schoettner.py, imported from there
so that both data sets are treated identically; see its description for the details.

    uv run python scripts/snowct/run_dick.py
"""

from __future__ import annotations

from pathlib import Path

from run_schoettner import run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

if __name__ == "__main__":
    raise SystemExit(
        run(
            ROOT / "data" / "snowct_dick",
            ROOT / "results" / "snowct" / "results_dick.csv",
            __doc__,
        )
    )
