# Hybrid acquisition architecture

The final forecasting model stays frozen. Observation strategies receive only observable current-day inputs and its initial forecast.

```mermaid
flowchart LR
    A[21 observable spatial channels] --> B[Shared CNN encoder]
    B --> C[8×8 local features + global context]
    D[39 engineered candidate features] --> E[Fixed training normalization]
    E --> F[Frozen Ridge score]
    E --> G[Candidate feature channels]
    C --> H[1×1 correction head]
    G --> H
    F --> H
    H --> I[Signed neural correction]
    F --> J[Add]
    I --> J
    J --> K[Final combined priority score]
    K --> L[Rank eligible regions; exact observed-pixel budget]
    L --> M[Simulate current-day observation recovery]
    M --> N[Same frozen forecaster]
```

CNN encoder matches the prior spatial model: 21→24→32→48→48→64 channels, two stride-2 layers, two dilation-2 layers, GroupNorm and ReLU. Adaptive local 8×8 pooling is concatenated with broadcast global mean (128 channels), 39 candidate features and one Ridge score (168 channels total). The head is 168→32→1. The last convolution is exactly zero-initialized, so initial scores equal Ridge precisely. Linear coefficients are not trainable.

Three-fold out-of-fold Ridge predictions anchor training, grouping all scenarios from an original map together. At validation/inference, Ridge is fitted on all maps in the corresponding 25%, 50% or 100% training subset. Feature normalization and target units are fitted from that subset. OOF/full score discrepancy is recorded.

Regression: Huber on the final combined score and the cached AP/balanced-loss utility target, plus 0.01 mean squared correction. Ranking: sample 64 pairs per state, discard differences below 0.05 standardized target units, and apply gain-weighted logistic ranking to the final combined scores, plus the same correction regularizer. No rank target is supplied at inference.

Future fire and hidden current fire are used only for cached teacher labels, simulated recovery, retrospective oracle diagnostics and evaluation. They are excluded from deployable feature signatures. Candidate masks identify where originally known observations can be recovered, not hidden fire occupancy. Natural unknown labels remain unrecoverable.

Controls retain the original spatial CNN, its ranking-only counterpart, frozen existing Ridge and the existing feature-matched 39→64→32→1 MLP. The original spatial objective already mixed Huber and ranking; the new comparison is combined objective versus ranking-only, not pure regression versus ranking. Hybrid regression/ranking provide the cleaner fixed-architecture objective ablation.
