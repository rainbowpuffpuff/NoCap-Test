# F1_seal — rainbowpuffpuff (2026-07-11) — **COMPLETE**

Sealed stock baseline on clock account. Sole speed denominator for claims.

| | |
|--|--|
| Profile | `rainbowpuffpuff` |
| App | `ap-bWq1ZYnXFOfFe98SbgxhRs` (stopped) |
| Run | `runs/f1_baseline` |
| Recipe | stock AdamW · zloss 0 · no prior · no EMA · WD 1024 · raw FineWeb |
| GPU | NVIDIA A100-SXM4-40GB |
| torch | **2.13.0+cu130** (pin `torch==2.13.0`) |
| Steps | 4768/4768 · `final.pt` present |

## Primary DV

| Metric | Value |
|--------|-------|
| **First cross** val ≤ 3.3821 | step **4736**, val **3.381538** |
| **\(T_{F1\_seal}\)** train_time | **13,918,667.5 ms** = **231.978 min** = **3.866 h** |
| step_avg at cross | 2938.91 ms |
| Final val (disjoint) | **3.379813** @ 4768 |
| Final train_time | 14,011,910.7 ms = 233.532 min = 3.892 h |
| Final step_avg | 2938.74 ms |

## Compare historical F1 (provisional, notebook-era)

| | Historical F1 | **F1_seal** |
|--|---------------|-------------|
| Cross step | 4736 | **4736** (same) |
| \(T\) | 229.1 min (3.82 h) | **232.0 min (3.866 h)** |
| step_avg | 2903 ms | **~2939 ms** |
| Final val | 3.3795 | **3.3798** |
| torch | unlogged | **2.13.0+cu130** |

Seal is ~1.3% slower wall than historical F1 at same cross step — stack/pin drift, not recipe change. **Use seal \(T\) only** for published %.

## Claim bar

Speedup \(X = (T_{F1\_seal} - T_M) / T_{F1\_seal}\).  
Single-seed publish if \|X\| ≥ ~6% (or 2 seeds if 6–10%).  
Next: Muon + parallel + curated/prior full claim on **same** account.
