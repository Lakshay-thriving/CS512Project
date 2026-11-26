# EF estimation: results and model architecture

## 1. Performance on complete and missing-frame clips

**Complete clips**

| Model | MAE (EF points) ↓ | RMSE (EF points) ↓ | R² ↑ |
|---|---:|---:|---:|
| R(2+1)D-18 baseline | **4.264** | **5.609** | **0.790** |
| Missing-frame-aware Mamba-style model | 4.926 | 6.737 | 0.696 |

**Missing-frame clips — MAE in EF percentage points (lower is better)**

| Missing pattern | Frames removed | R(2+1)D-18 | Mamba-style model |
|---|---:|---:|---:|
| Random | 10% | **4.408** | 4.956 |
| Random | 25% | **4.592** | 4.967 |
| Random | 50% | 6.633 | **5.068** |
| Random | 75% | 9.495 | **5.504** |
| Consecutive block | 10% | **4.420** | 4.945 |
| Consecutive block | 25% | 5.978 | **5.071** |
| Consecutive block | 50% | 7.636 | **5.712** |
| Consecutive block | 75% | 9.511 | **6.096** |

Paired TEST evaluation on 1,276 EchoNet-Dynamic videos: one fixed 32-frame clip sampled at stride 2 per video, with identical removed frames for both models. The baseline was trained on complete clips; the Mamba-style model was trained on a mix of complete and missing-frame clips. The baseline is more accurate on complete and lightly corrupted clips; the Mamba-style model is more robust to substantial frame removal.

## 2. Architecture of the trained Mamba-style EF model

```mermaid
flowchart LR
    A[32-frame clip<br/>sampled at stride 2] --> B[Remove missing frames]
    I[Observed frame indices] --> G[Compute elapsed gaps<br/>between observed frames]
    B --> C[Shared ResNet-18 2D encoder<br/>one 128-D feature per observed frame]
    C --> D[Two selective state-space blocks<br/>width 128; state size 16]
    G --> D
    D --> E[Mean pool across observed frames]
    E --> F[LayerNorm → Dropout → Linear]
    F --> H[One output: estimated EF]
```

Each state-space block uses an input-dependent update, causal depthwise convolution, elapsed-gap-scaled state decay, and a learned gap-dependent write gate. The model is a custom pure-PyTorch Mamba-style implementation, not the official fused Mamba package. Missing frames are removed rather than filled with synthetic images.

