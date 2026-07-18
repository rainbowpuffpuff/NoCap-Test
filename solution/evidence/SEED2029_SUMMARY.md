# Claim-stack v1 — seed 2029 seal (Claim-W2)

Date: 2026-07-15 → 2026-07-16  
Workspace: **Claim-W2**  
Phase: `claim_stack_s2_v1` · seed **2029** · both arms completed  
Launched in parallel with F1 re-seal on same workspace

| Arm | App name |
|---|---|
| stock (joint) | `nocap-claim-stack-s2-v1-stock` |
| candidate (cheap split) | `nocap-claim-stack-s2-v1-candidate` |

## Recipe (same as seed 1337)

- B32 × accum16 · Muon 0.02 · mom 0.95 · WD 0.1 · zloss 0 · prior · raw FineWeb  
- wu 476 / wd 1192 · 4768 steps · A100-SXM4-40GB · torch 2.13  
- stock = joint QKV · candidate = timing-cheap split-QKV  

## Results

| Arm | Terminal CE | First-cross ≤3.3821 | train_time @ cross | Full-run train_time | step_avg |
|---|---:|---|---:|---:|---:|
| **stock** (joint) | **3.384017** | **NONE** | — | 3.558 h | 2687 ms |
| **candidate** (cheap split) | **3.369498** | **@4736 · val 3.372588** | **3.5669 h** | 3.591 h | 2711 ms |

- Terminal CE gain (stock − cand): **+0.0145**  
- step_avg ratio cand/stock: **1.009**  
- vs F1_seal \(T\)=3.866 h: **ΔT% ≈ +7.7%**  
- vs F1_Claim-W2 \(T\)=3.858 h: **ΔT% ≈ +7.5%**  
- Matched first-cross vs stock: **N/A**

## Late vals

| step | stock | candidate | gain |
|---:|---:|---:|---:|
| 3584 | 3.686191 | 3.666546 | +0.020 |
| 4096 | 3.563848 | 3.545659 | +0.018 |
| 4608 | 3.417709 | 3.401826 | +0.016 |
| 4736 | 3.387063 | **3.372588** | +0.014 |
| 4768 | **3.384017** | **3.369498** | **+0.015** |

## Artifacts

- Local: `results/claim_stack_v1/seed2029/*.csv`  
- Companion: `F1_CLAIM_W2_SUMMARY.md` · `SEED1337_SUMMARY.md`
