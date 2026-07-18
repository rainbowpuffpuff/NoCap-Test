# Multi-seed claim table — claim-stack v1 candidate

Date: 2026-07-16  
Status: **3/3 seeds sealed** · candidate first-cross ≥6% under F1

## Denominators

| Label | Workspace | First-cross \(T\) | Notes |
|---|---|---:|---|
| **F1_seal** | Clock-W | **3.866 h** | Public sealed stock AdamW @4736 |
| **F1_Claim-W2** | Claim-W2 | **3.858 h** | Same-workspace re-seal @4768 · +0.2% vs F1_seal |

## Candidate (timing-cheap split-QKV claim recipe)

| Seed | Workspace | Cross step | val | \(T\) | vs F1_seal | vs F1_Claim-W2 | Terminal CE |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1337 | Claim-W1 | 4736 | 3.3741 | **3.553 h** | **+8.1%** | — | 3.3710 |
| 2029 | Claim-W2 | 4736 | 3.3726 | **3.567 h** | **+7.7%** | **+7.5%** | 3.3695 |
| **4242** | Claim-W1 | 4736 | 3.3733 | **3.511 h** | **+9.2%** | — | 3.3702 |

Mean candidate first-cross \(T\) ≈ **3.544 h** · mean ΔT% vs F1_seal ≈ **+8.3%**.  
All three seeds first-cross at step **4736**.

## Stock control (joint QKV · same stack minus split)

| Seed | Terminal CE | First-cross | Note |
|---:|---:|---|---|
| 1337 | 3.3848 | **NONE** | matched pair |
| 2029 | 3.3840 | **NONE** | matched pair |
| 4242 | — | — | **not run** (candidate-only 3rd seed) |

## Fair-clock / attribution

- GPU: **A100-SXM4-40GB** · torch **2.13** · train_time only  
- Systems: B32×accum16 · Muon 0.02 · mom 0.95 · Adam WD 0.1 · zloss 0 · prior · raw FineWeb · wu476/wd1192  
- Mechanism: timing-cheap split-QKV (this campaign) + Keller Jordan Muon  
- Honest: joint stock control quality-missed on seeds that ran the pair; seed 4242 has no stock arm  
- Campaign executed across **multiple Modal workspaces**; public labels use workspace codes only

## Pass checklist

1. ✅ Candidate first-crosses ≤ 3.3821 — **3/3 seeds**  
2. ✅ Candidate \(T\) vs F1_seal ≥ 6% — **3/3** (+8.1%, +7.7%, +9.2%)  
3. ✅ Terminal CE cand ≤ stock — where stock ran  
4. ✅ Soft: stock may miss — observed on 1337 and 2029  
5. ✅ Same-workspace F1 on Claim-W2 for seed-2029 ratios  

## Language (defensible)

> On three independent seeds (1337, 2029, 4242), the claim-stack candidate (Muon B32 + timing-cheap split-QKV) first-crosses val ≤ 3.3821 about **8% faster** than the sealed stock AdamW F1 baseline (3.866 h), with terminal CE ≈ 3.37. Where measured, the joint-QKV stock control misses the quality bar.

Do **not** claim matched first-cross speedup vs joint stock (stock never crossed on 1337/2029; not run on 4242).
