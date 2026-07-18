# RESULTS — claim-stack v1 (public package)

**Status:** Self-paced evidence package for [BottleCapAI NoCap-Test](https://github.com/BottleCapAI/NoCap-Test).  
**Not** an official organizer “won the competition” decision.

Public writeup: https://nocap.think2earn.com  
Code package: [`solution/`](solution/)

## Headline

On **three independent seeds** (1337, 2029, 4242), a **Muon + B32 systems path + timing-cheap split-QKV** candidate first-crosses disjoint validation loss **≤ 3.3821** about **8% faster** (mean) than our sealed stock **AdamW** baseline **F1_seal** (\(T\) = **3.866 h**), with terminal CE ≈ **3.37**.

| Seed | First-cross step | val | \(T\) (h) | ΔT% vs F1_seal | Terminal CE |
|-----:|-----------------:|----:|----------:|---------------:|------------:|
| 1337 | 4736 | 3.3741 | **3.553** | **+8.1%** | 3.3710 |
| 2029 | 4736 | 3.3726 | **3.567** | **+7.7%** | 3.3695 |
| 4242 | 4736 | 3.3733 | **3.511** | **+9.2%** | 3.3702 |

Mean candidate \(T\) ≈ **3.544 h** · mean ΔT% ≈ **+8.3%**.

**Definition**

\[
\Delta T\% = 100 \times \frac{T_{\mathrm{F1\_seal}} - T_{\mathrm{cand}}}{T_{\mathrm{F1\_seal}}}
\]

\(T\) = `train_time_ms` at the **first** logged row with `val_disjoint ≤ 3.3821`, converted to hours (`/ 3.6e6`).

## Hardware & software pin (sealed runs)

| Item | Value |
|------|--------|
| GPU | **NVIDIA A100-SXM4-40GB** (exact class) |
| Torch | **2.13.0+cu130** |
| Effective batch | microbatch **32** × accum **16** · seq **1024** → **524,288** tokens/update |
| Horizon | **4768** steps · warmup **476** · warmdown **1192** |
| Optimizer | **Muon** lr 0.02 · mom **0.95** · Muon WD **0.1** · NS **5** |
| Adam groups | lr **0.0018** · WD **0.1** |
| z-loss / EMA | **0** / **off** |
| Data | raw FineWeb train shards + official val |
| Prior | frozen unigram prior (`prior_full.pt`) |

**Candidate-only flags**

```text
--muon_split_qkv 1
--muon_split_qkv_match_joint 0
```

**Joint-QKV stock control** (same recipe, ablation): `--muon_split_qkv 0`.

## Denominators

| Label | Role | First-cross \(T\) |
|-------|------|------------------:|
| **F1_seal** | Sealed stock **AdamW** public denominator | **3.866 h** @ step 4736 |
| **F1_Claim-W2** | Same-stack-workspace AdamW re-seal (sanity) | **3.858 h** @ step 4768 (~+0.2% vs F1_seal) |

## Stock control honesty

| Seed | Joint stock first-cross | Terminal CE |
|-----:|-------------------------|------------:|
| 1337 | **NONE** | 3.3848 |
| 2029 | **NONE** | 3.3840 |
| 4242 | not run (candidate-only 3rd seed) | — |

Matched candidate-vs-stock **first-cross ΔT% = N/A** (stock never crossed where measured).  
The published speed claim is **candidate vs F1_seal**, not vs joint Muon stock.

## Software freeze (PREREG)

| File | SHA-256 |
|------|---------|
| `solution/kit/train_gpt2_split_qkv_cheap_v1.py` | `becfce387c3f82ba1a98d2c83d69b8382a99cb406e283e19882a6072a7ac9cbc` |
| `solution/kit/muon_opt_split_qkv_cheap_v1.py` | `9086531ff1c70e1eb30473a020f5ec555b91cd489900d8ee8c5e7f3bf06b1b20` |

## Evidence files

Under [`solution/evidence/`](solution/evidence/):

| File | Content |
|------|---------|
| `f1_seal.csv` | AdamW baseline log |
| `s1337_cand.csv` / `s1337_stock.csv` | Seed 1337 pair |
| `s2029_cand.csv` / `s2029_stock.csv` | Seed 2029 pair |
| `s4242_cand.csv` | Seed 4242 candidate |
| `f1_claim_w2.csv` | Same-workspace AdamW re-seal |
| `MULTI_SEED_CLAIM.md` + `SEED*_SUMMARY.md` | Narrative tables |

Recompute: [`solution/REPRODUCE.md`](solution/REPRODUCE.md) and `python solution/recompute.py`.

## Attribution

- **Muon / orthogonalized updates:** [Keller Jordan](https://github.com/KellerJordan/Muon) (and Modded-NanoGPT lineage).
- **Timing-cheap split-QKV** (three block NS maps; no dual-polar match-joint path): this campaign.
- Baseline repo: [BottleCapAI/NoCap-Test](https://github.com/BottleCapAI/NoCap-Test) (fork of Modded-NanoGPT for single-GPU FineWeb).

## What this package is not

- Not a dump of research dead-ends, Modal orchestration, or operator credentials.
- Not a claim that joint-QKV stock is faster/slower at first-cross (stock missed the quality bar).
- Not guaranteed bit-identical wall-clock on different GPU SKUs; pin is **A100-SXM4-40GB · torch 2.13**.
