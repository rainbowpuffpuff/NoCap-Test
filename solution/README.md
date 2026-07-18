# Public solution package — claim-stack v1

Minimal, self-contained package for reviewers and for a BottleCap **git bundle** submission.

| Path | Contents |
|------|----------|
| [`../RESULTS.md`](../RESULTS.md) | Timing, hardware, settings, honesty bounds (BottleCap-requested) |
| [`REPRODUCE.md`](REPRODUCE.md) | CSV recompute + recipe pin |
| [`recompute.py`](recompute.py) | Stdlib-only first-cross / ΔT% check |
| [`kit/`](kit/) | Sealed trainer + Muon (PREREG SHA freeze) |
| [`evidence/`](evidence/) | Public CSVs + seed summaries |

Upstream baseline of this fork is unchanged at repo root (`train_gpt2.py`, `run.sh`).

**Writeup:** https://nocap.think2earn.com  

**Do not expect:** operator Modal configs, multi-hundred-GB checkpoints, or research dead-end trees.
