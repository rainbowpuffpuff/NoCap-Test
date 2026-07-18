#!/usr/bin/env python3
"""Stdlib-only recompute of claim-stack first-cross times vs F1_seal."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

TH = 3.3821
# F1_seal first-cross train_time_ms (step 4736, val 3.381538)
BASE_MS = 13_918_667.5
EVIDENCE = Path(__file__).resolve().parent / "evidence"

FILES = [
    "f1_seal",
    "s1337_cand",
    "s2029_cand",
    "s4242_cand",
    "s1337_stock",
    "s2029_stock",
    "f1_claim_w2",
]


def main() -> int:
    print(f"threshold val_disjoint ≤ {TH}")
    print(f"F1_seal baseline train_time_ms = {BASE_MS}  ({BASE_MS / 3.6e6:.4f} h)")
    print()
    for fn in FILES:
        path = EVIDENCE / f"{fn}.csv"
        if not path.is_file():
            print(f"{fn}: MISSING {path}")
            continue
        rows = [
            r
            for r in csv.DictReader(path.open())
            if r.get("val_disjoint", "").strip()
        ]
        cross = next((r for r in rows if float(r["val_disjoint"]) <= TH), None)
        if cross:
            t_ms = float(cross["train_time_ms"])
            t_h = t_ms / 3.6e6
            dtp = 100.0 * (BASE_MS - t_ms) / BASE_MS
            print(
                f"{fn:14s}  cross@step={cross['step']:>5s}  "
                f"val={float(cross['val_disjoint']):.6f}  "
                f"T={t_h:.4f} h  ΔT%={dtp:+.1f}"
            )
        else:
            vmin = min(float(r["val_disjoint"]) for r in rows)
            term = float(rows[-1]["val_disjoint"])
            print(
                f"{fn:14s}  NEVER CROSSES  min_val={vmin:.6f}  "
                f"terminal={term:.6f}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
