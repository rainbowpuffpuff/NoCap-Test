# IDEA

Orthogonalize Q, K and V as **three separate matrices** instead of one fused block (timing-cheap split-QKV Muon), and hand the model the FineWeb unigram statistics **for free at step 0** (frozen logit prior). First-cross of val ≤ 3.3821 lands about **8% faster** than the stock AdamW baseline on the same hardware, **3/3 seeds**.

---

## Motivation

Two observations about the baseline:

- **The fused QKV weight is three maps pretending to be one matrix.** Orthogonalized updates (Muon-style Newton–Schulz) work per matrix. Applied to the fused `(3n × n)` QKV projection, a single orthogonalization couples three functionally different projections — Q's update geometry is forced to share a spectrum with K and V.
- **Early training is mostly learning the token frequency intercept.** The first big loss drop of every LM run is the softmax learning FineWeb's (very skewed) unigram distribution. That is a statistic of the training set itself — we can give it away at step 0 instead of spending steps on it.

Both ideas are general: split-QKV applies to any transformer with fused projections, the prior to any LM with a fixed vocabulary. Nothing is tuned to a specific GPU.

---

## Method

Trainer: [`solution/kit/train_gpt2_split_qkv_cheap_v1.py`](solution/kit/train_gpt2_split_qkv_cheap_v1.py) — a fork of `train_gpt2.py` where **every change is opt-in behind a flag** and all defaults reproduce the baseline exactly (same model, same loss, same schedule, same timing protocol: clock pauses during validation).

### 1. Timing-cheap split-QKV Muon — `--muon_split_qkv 1`

Muon orthogonalizes each hidden weight update with 5 Newton–Schulz iterations. Instead of one NS map over the fused QKV matrix, we run **three independent NS5 maps** — one each for Q, K, V. "Timing-cheap" means exactly that: no dual-polar / Frobenius match-joint pass (`--muon_split_qkv_match_joint 0`), just three plain maps, so the wall-clock delta vs fused is negligible. Muon itself is [Keller Jordan's](https://github.com/KellerJordan/Muon) — the split is ours.

### 2. Frozen unigram logit prior — `--logit_prior prior_full.pt`

Precompute the log-unigram distribution of the FineWeb train shards and add it to the logits as a **fixed vocabulary intercept** (a buffer, not a parameter). The model starts with the token frequencies already priced in and spends its updates on structure instead. Cost: one vector add per forward. No new data — rule 2 says modify the current dataset, and this is a statistic of it.

### 3. B32 systems path

Microbatch **32** × grad accumulation **16** = **524,288** tokens/update — identical effective batch to the stock 16 × 32, fewer accumulation passes, pure wall-clock win. This is the batch/accum trade the Technical Notes already sanction.

Recipe pin: Muon lr 0.02 · momentum 0.95 · WD 0.1 · NS5; Adam groups lr 0.0018 · WD 0.1; warmup 476 · warmdown 1192; 4768 steps; z-loss 0; EMA off. Total tokens: **2.5B** (half the 5B budget). Full settings in [`RESULTS.md`](RESULTS.md).

---

## Results

Hardware: **A100-SXM4-40GB · torch 2.13** — so per the rules we benchmarked the stock baseline ourselves on the same setup (**F1_seal**: stock AdamW, first-cross **3.866 h** @ step 4736) and report speedup against that.

| Seed | First-cross step | val | T (h) | ΔT% vs F1_seal | Terminal CE |
|-----:|-----------------:|----:|------:|---------------:|------------:|
| 1337 | 4736 | 3.3741 | **3.553** | **+8.1%** | 3.3710 |
| 2029 | 4736 | 3.3726 | **3.567** | **+7.7%** | 3.3695 |
| 4242 | 4736 | 3.3733 | **3.511** | **+9.2%** | 3.3702 |

Mean candidate T ≈ **3.544 h** → mean speedup ≈ **+8.3%**. All three seeds cross at the same step.

Recompute from the shipped CSVs, no GPU needed:

```bash
python solution/recompute.py
```

---

## What worked / what didn't

**Worked**

- **Split-QKV was the difference between crossing and missing.** The matched joint-QKV control (same stack, `--muon_split_qkv 0`) **never crossed** the bar: terminal CE 3.3848 (seed 1337) and 3.3840 (seed 2029). Three block maps beat one fused map at zero extra cost.
- Frozen unigram prior: free intercept, terminal CE ≈ 3.37 with the stack.
- B32: same optimization trajectory, less wall clock.

**Didn't**

- **Joint-QKV Muon at this recipe misses the quality bar.** We publish this as a negative result rather than claiming a candidate-vs-stock speedup (you can't speed-ratio against a run that never crossed).
- z-loss and weight EMA are implemented in the trainer (`--zloss`, `--ema_beta`) but neither earned a place in the sealed recipe — both shipped off.
- The match-joint (Frobenius-matched) split variant exists behind a flag but wasn't worth its extra cost — the timing-cheap path is the claim.

Honesty note: the headline +8.3% is **candidate vs stock AdamW** (the official baseline), not vs joint-Muon stock. Full honesty bounds, seed summaries and CSVs live in [`solution/evidence/`](solution/evidence/).

---

## Reproduce

See [`solution/REPRODUCE.md`](solution/REPRODUCE.md) — CSV recompute, recipe pin, and SHA-256 freeze of the sealed kit. Writeup: https://nocap.think2earn.com
