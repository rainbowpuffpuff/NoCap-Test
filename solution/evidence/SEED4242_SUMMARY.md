# Claim-stack v1 — seed 4242 seal (Claim-W1 · candidate only)

Date: 2026-07-16  
Workspace: **Claim-W1**  
Phase: `claim_stack_s3_v1` · **candidate only** (no matched stock arm)  
App name: `nocap-claim-stack-s3-v1-candidate`  
Run: `runs/claim_stack_s3_cand_seed4242_4768`

## Preflight

- Smoke: A100-SXM4-40GB · torch 2.13.0+cu130  
- First spawn failed GPU guard (provider gave A100-SXM4-**80GB**)  
- Relaunch got **40GB** · fire-and-forget spawn  

## Results (candidate)

| Metric | Value |
|---|---:|
| Terminal CE | **3.370249** |
| First-cross ≤3.3821 | **@4736 · val 3.373309** |
| train_time @ cross \(T\) | **12,640,470.5 ms = 3.5112 h** |
| Full-run train_time | **3.5346 h** |
| step_avg | **2669 ms** |
| vs F1_seal \(T\)=3.866 h | **ΔT% ≈ +9.2%** (≥6% bar) |

### Late vals

| step | val_disjoint | train_time h |
|---:|---:|---:|
| 4608 | 3.403540 | 3.4177 |
| 4736 | **3.373309** | **3.5112** |
| 4768 | **3.370249** | **3.5346** |

## Multi-seed (candidate vs F1_seal)

| Seed | Workspace | Cross | val | \(T\) | vs F1_seal | Terminal |
|---:|---|---:|---:|---:|---:|---:|
| 1337 | Claim-W1 | 4736 | 3.3741 | **3.553 h** | **+8.1%** | 3.3710 |
| 2029 | Claim-W2 | 4736 | 3.3726 | **3.567 h** | **+7.7%** | 3.3695 |
| **4242** | Claim-W1 | 4736 | 3.3733 | **3.511 h** | **+9.2%** | 3.3702 |

**3/3 seeds** candidate quality HIT + first-cross ≥6% under sealed F1.  
Mean cand \(T\) ≈ **3.544 h** · mean ΔT% ≈ **+8.3%**.

## Artifacts

- Local CSV: `results/claim_stack_v1/seed4242/cand_log.csv`  
- Companion: `MULTI_SEED_CLAIM.md`
