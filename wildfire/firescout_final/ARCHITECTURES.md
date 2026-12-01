# FireScout architecture and workflow

All final models are our own trained PyTorch implementations, using standard neural layers and our preserved pilot utilities. Full definitions are in `final_core.py`; exact training settings/checkpoint identities are in `results/*training.json` and `data/label_teacher.json`.

## Mask-aware forecaster · 77,745 parameters

Input: `[batch, 15, 64, 64]`: 11 environmental fields, wind cosine/sine, visible fire, validity. Zero visible fire with validity zero means unknown, not observed non-fire.

```mermaid
flowchart LR
    A[15-channel observable input] --> B[Conv block: 12 channels at 64×64]
    B --> C[Average pool + Conv block: 24 at 32×32]
    C --> D[Average pool + Conv block: 32 at 16×16]
    D --> E[Residual dilated context: 32→48→32]
    E --> F[Upsample + 24-channel skip + decoder]
    C --> F
    F --> G[Upsample + 12-channel skip + decoder]
    B --> G
    G --> H[1×1 convolution + calibrated sigmoid]
    H --> I[64×64 next-day fire probabilities]
```

Blocks use convolution, GroupNorm and ReLU. Context convolutions have dilation 2 and 4. Warm-start uses our own pilot, with the last context convolution zero-initialized. Entire model is then fine-tuned. Validation-only positive affine-logit calibration preserves score ordering within a forecast but affects confidence and entropy ranking.

## Shared spatial acquisition · 78,465 parameters

Input: `[batch, 21, 64, 64]`: observable forecast input (15), probability (1), entropy (1), distance to visible fire (1), relative grid x/y (2), recoverability (1). Cache uses float16 inputs, converted back to float32 for training/inference consistently. No future label or hidden fire value enters this input.

```mermaid
flowchart LR
    A[21 observable channels at 64×64] --> B[3×3 Conv: 24 at 64×64]
    B --> C[Stride-2 Conv: 32 at 32×32]
    C --> D[Dilated Conv: 48 at 32×32]
    D --> E[Stride-2 Conv: 48 at 16×16]
    E --> F[Dilated Conv: 64 at 16×16]
    F --> G[Adaptive local pool: 64 at 8×8]
    F --> H[Global mean: 64 → broadcast at 8×8]
    G --> I[Concatenate: 128 channels]
    H --> I
    I --> J[1×1 head: 128→32→1]
    J --> K[64 signed utility scores; mask ineligible blocks]
```

Local receptive field: 37 input pixels before pooling; global mean context adds patch-wide information. Only eligible originally known/current-day hidden pixels can be acquired. A single forward pass scores all blocks, followed by static descending ranking and exact-pixel budget allocation.

## Observation-acquisition workflow

```mermaid
flowchart LR
    A[Historical environment + current fire] --> B[Independent synthetic visibility mask]
    B --> C[Visible fire + explicit validity]
    C --> D[Shared frozen forecaster]
    D --> E[Initial next-day probability]
    E --> F[Random / proximity / risk / uncertainty / utility strategy]
    C --> F
    F --> G[Rank eligible 8×8 regions]
    G --> H[Recover equal-budget current observations]
    H --> I[Same frozen forecaster]
    I --> J[Updated next-day probability]
    T[Actual next-day truth] -. Evaluation only .-> J
```

Teacher training reveals each candidate independently and uses actual next-day truth to calculate forecast improvement. This privileged information is restricted to supervision/oracle diagnostics; deployable strategy inputs contain only observable information. The final forecaster is frozen before teacher-label generation and remains identical across compared acquisition methods.

Controls: linear Ridge (40 coefficients including intercept, plus normalization); pilot/retrained MLP `39→64→32→1` (4,673 trainable parameters). Their pooled feature construction is timed as acquisition overhead. Retrospective oracle scores are not deployable outputs or a guaranteed optimal multi-region upper bound.
