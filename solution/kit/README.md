# Sealed claim-stack kit

| File | Role | SHA-256 (PREREG freeze) |
|------|------|-------------------------|
| `train_gpt2_split_qkv_cheap_v1.py` | Trainer (candidate + joint control) | `becfce387c3f82ba1a98d2c83d69b8382a99cb406e283e19882a6072a7ac9cbc` |
| `muon_opt_split_qkv_cheap_v1.py` | Timing-cheap split-QKV Muon (NS×5) | `9086531ff1c70e1eb30473a020f5ec555b91cd489900d8ee8c5e7f3bf06b1b20` |

## Candidate flags

```text
--muon_split_qkv 1
--muon_split_qkv_match_joint 0
```

| Mode | Flags | Behavior |
|------|-------|----------|
| Joint stock control | `split=0` | Fused QKV |
| Timing-cheap (sealed) | `split=1`, `match_joint=0` | Three block NS5 maps only |

Muon attribution: [Keller Jordan](https://github.com/KellerJordan/Muon).
