# Presentation technical Q&A

### What is the research contribution?

A forecast-utility acquisition implementation and controlled, equal-budget empirical study under missing current observations. Active sensing, entropy selection, CNNs and U-Net are established ideas.

### Is this the best wildfire forecaster?

No. The backbone is fixed so acquisition methods can be compared fairly; forecasting limits and non-monotonic information use are part of the findings.

### What are the principal model sizes?

Final forecaster 77,745 parameters; spatial acquisition 78,465; MLP 4,673; Ridge 40 coefficients. Hybrids add 79,745 trainable correction parameters to a frozen Ridge anchor.

### What is the exact forecasting input?

15 channels at 64×64:11 environmental variables, valid wind cosine/sine, visible fire and validity. No continuous history or true total fire size.

### What is the acquisition input?

21 channels:the 15 observable inputs plus initial next-day probability/entropy, distance to visible fire, x/ygrid coordinates and recoverability. No future labels or hidden fire values.

### How is missingness represented?

Fire 0/valid 0 for natural or synthetic missingness; known non-fire is 0/valid 1. Acquisition eligibility marks artificially hidden originally known pixels. Natural unknowns remain unrecoverable.

### Is visible fire density explicitly supplied?

Not as a scalar to the spatial CNN; its binary fire channel carries locations. Linear and hybrid engineered features contain local/global visible fractions.

### What happens with no visible fire?

Distance channel becomes 1 everywhere. Proximity falls back to risk. CNN still has environment, forecast, coordinates and masks; that does not prove any particular internal reliance.

### What is uncertainty?

Mean binary entropy in bits of calibrated next-day probabilities over eligible missing pixels in each region; not hidden-current-fire reconstruction or Bayesian epistemic uncertainty.

### What does the utility target mean?

Forecast improvement after independently revealing a region, combining standardized per-map AP and balanced-loss gain. It is not a fire-occupancy label and differs from the pooled global metric.

### Why can non-fire observations help?

They distinguish known non-fire from unknown and can change false positives/spatial context; this is a possible mechanism, not a claim about exact neural reasoning.

### How are candidates selected?

64 potential 8×8 regions. Score once, rank eligible regions, reveal exact rounded pixel budget, using a partial last region. There is no sequential re-ranking.

### What does 20% mean?

20% of initially missing recoverable pixels, not 20% of the full map, hidden fire, drone range or an optimized operational budget.

### Why do many examples get worse?

The forecaster is imperfect and information use is not guaranteed monotonic.295 defined CNN scenarios improve and 179 worsen; global pooled AP and scenario means differ.

### Does the CNN beat linear or uncertainty?

Only by small point estimates here; map-bootstrap intervals cross zero. The supported contrast is versus random/no acquisition, with map-level limitations.

### Were the previous test sets reused improperly?

Phase 2 used 199 previously unused maps after the 599-map study influenced model development. They have now been inspected; the final subgroup analysis is retrospective, not a new confirmatory test. Cohorts are not pooled.

### Why group the bootstrap by map?

Three masks of one map share source data and are not independent events. All variants stay with their map in resampling. Maps may still share incidents; event independence cannot be verified.

### Can fire size mean age?

No. A small observed fire can be new, declining, partly sampled or a fragment of a larger incident. Verified incident ages/time sequences are absent.

### Why is visibility confounded by size?

A one-pixel fire is either 0% or 100% visible. Extreme categories contain many small fires; joint count/contrast heatmaps expose sparse conditional evidence.

### What does the sensitivity study establish?

Only how fixed acquisition selections/forecast outcomes change under documented neutral-input interventions on 24 validation scenarios. It is not causal training feature importance. Entropy is perturbed jointly with probability.

### Can a stronger external forecaster be substituted?

Only after aligning channel/preprocessing/grid/target/missingness semantics and checking data provenance. Utility labels depend on the forecaster; current acquisition weights do not automatically transfer.

### How could fully hidden fires be handled better?

Future independent historical sequences, earlier satellites or other sensors may help, but exact original unmasked fire count is privileged. Estimated extent must be independently available and validated.

### What is not implemented?

Operational drone routing/travel cost, actual cloud physics, sensor-noise uncertainty, sequential surveys and independent-incident deployment validation.

### What should the presentation claim?

Intelligent acquisition improves aggregate forecasts over random/no acquisition under matched simulated budgets, while simpler uncertainty/linear strategies remain competitive and individual failures are common.
