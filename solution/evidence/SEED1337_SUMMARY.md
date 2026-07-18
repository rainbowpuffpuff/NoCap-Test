# Claim-stack v1 — seed 1337 seal (Claim-W1)

Date: 2026-07-15  
Workspace: **Claim-W1**  
Phase: `claim_stack_v1` · both arms completed

## Results

| Arm | Terminal CE | First-cross ≤3.3821 | train_time @ cross | Full-run train_time | step_avg |
|---|---:|---|---:|---:|---:|
| **stock** (joint) | **3.3848** | **NONE** | — | 3.618 h | 2732 ms |
| **candidate** (cheap split) | **3.3710** | **@4736 · val 3.3741** | **3.553 h** | 3.576 h | 2700 ms |

- Terminal CE gain (stock − cand): **+0.0138**  
- step_avg ratio cand/stock: **0.988** (cand slightly faster)  
- vs F1_seal \(T\)=3.866 h: candidate first-cross **ΔT% ≈ +8.1%** (≥6% bar)  
- Matched first-cross vs stock: **N/A** (stock never crossed)

## Late vals

| step | stock | candidate | gain |
|---:|---:|---:|---:|
| 3584 | 3.6909 | 3.6660 | +0.025 |
| 4096 | 3.5635 | 3.5445 | +0.019 |
| 4608 | 3.4176 | 3.4038 | +0.014 |
| 4736 | 3.3879 | **3.3741** | +0.014 |
| 4768 | **3.3848** | **3.3710** | **+0.014** |

## Verdict (seed 1337)
- Candidate: **quality HIT** + **~8% under F1_seal first-cross** (same GPU class + torch 2.13).  
- Stock control: quality **MISS** by ~0.003 CE.  
- Matched 6% vs stock first-cross incomplete.  
- Strongest full-horizon stack result at the time; claim language needed replicate seeds.
