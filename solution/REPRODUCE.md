# Reproduce / recompute the claim

## 1. Recompute from CSVs only (no GPU)

From the repository root:

```bash
python solution/recompute.py
```

Or manually:

```python
import csv
TH, BASE_MS = 3.3821, 13_918_667.5  # F1_seal first-cross train_time_ms
for fn in [
    "f1_seal", "s1337_cand", "s2029_cand", "s4242_cand",
    "s1337_stock", "s2029_stock", "f1_claim_w2",
]:
    path = f"solution/evidence/{fn}.csv"
    rows = [r for r in csv.DictReader(open(path)) if r["val_disjoint"].strip()]
    cross = next((r for r in rows if float(r["val_disjoint"]) <= TH), None)
    if cross:
        T = float(cross["train_time_ms"])
        print(fn, "step", cross["step"], "T_h=%.4f" % (T / 3.6e6),
              "dT%%=%+.1f" % (100 * (BASE_MS - T) / BASE_MS))
    else:
        print(fn, "never crosses; min val",
              min(float(r["val_disjoint"]) for r in rows))
```

Expected (rounded): candidates **+8.1 / +7.7 / +9.2%** vs F1_seal; stocks never cross.

## 2. Recipe pin (to re-train)

| Knob | Value |
|------|--------|
| GPU | NVIDIA A100-SXM4-40GB |
| Torch | 2.13.x |
| Batch | `--batch_size 32` with gradient accumulation **16** (effective 524,288 tok/update at seq 1024) |
| Steps | 4768 · warmup 476 · warmdown 1192 |
| Muon | lr 0.02 · momentum 0.95 · weight decay 0.1 · Newton–Schulz **5** |
| Adam (embed/lm_head groups) | lr 0.0018 · WD 0.1 |
| z-loss | 0 · EMA off |
| Data | FineWeb train `*.bin` + official val (same layout as upstream `data/`) |
| Prior | frozen unigram prior file (see trainer `--logit_prior`) |

**Candidate**

```bash
cd solution/kit
# Example shape only — wire data paths and remaining flags to your environment.
python train_gpt2_split_qkv_cheap_v1.py \
  --muon_split_qkv 1 \
  --muon_split_qkv_match_joint 0 \
  --seed 1337
  # ... plus sealed batch / LR / warmup / prior / data args from RESULTS.md
```

**Joint stock control:** same command with `--muon_split_qkv 0`.

Exact CLI defaults live in `train_gpt2_split_qkv_cheap_v1.py` argparse. Sealed runs used a Modal volume with `kit_override/` matching the SHA freeze in [`RESULTS.md`](../RESULTS.md).

## 3. Fair clock

- Metric: **first** logged `val_disjoint ≤ 3.3821`.
- Clock: `train_time_ms` only (validation paused; compile warmup inside measured path on sealed runs).
- Headline denominator: **F1_seal** (stock AdamW), not joint Muon stock.

## 4. SHA check

```bash
sha256sum solution/kit/train_gpt2_split_qkv_cheap_v1.py \
          solution/kit/muon_opt_split_qkv_cheap_v1.py
# expect:
# becfce387c3f82ba1a98d2c83d69b8382a99cb406e283e19882a6072a7ac9cbc  ...train...
# 9086531ff1c70e1eb30473a020f5ec555b91cd489900d8ee8c5e7f3bf06b1b20  ...muon...
```

## 5. Privacy / ops

This public package does **not** include Modal profile names, billing dumps, or private inventory maps. Research history and orchestration stay in a separate private campaign repo.
