# Presentation findings

Use only the Phase 2 cohort for the main aggregate/subgroup story:199 maps,597 scenarios,20% of initially missing recoverable pixels. All new subgroup evidence is retrospective/exploratory.

- Spatial CNN AP 0.264399 versus initial 0.226178: **+3.822 absolute percentage points**, map-bootstrap 95% CI[+2.730,+4.940]pp.
- Spatial CNN versus random 0.242363: **+2.204 pp**, CI[+1.196,+3.198]pp.
- Versus uncertainty 0.263734 and linear 0.263072: only+0.0665/+0.1327 pp; intervals cross zero. **Do not claim established superiority.**
- Individual outcomes: **56.2% improve,34.1% worsen,9.7% unchanged**, among 525 defined cases;72 AP-undefined cases retained in global/recovery metrics.
-0%-visible group:209 scenarios/152 maps; CNN recovers 58.5% of hidden fire pixels and has+4.835 pp global gain. Recovery is not guaranteed or equivalent to early ignition detection.
- Medium/large fire groups have greater point gains than very small/small, but the joint analysis is sparse and age/causality are unknown.
- Phase 2 ranking hybrid did not establish a gain; retain these negative findings. No more training was performed.

Suggested sequence: figure 10 aggregate →05 reliability →01/01 bvisibility (global vs macro) →03 size →04 joint counts →07 hidden discovery →08 budget curves →09 conditional sensitivity. Use demoAto explain the workflow, thenB/C/D/Eto show typical behavior, hidden-fire difficulty, failure and all-fire-visible conditions. Selected demos are not performance estimates.

Claims to avoid: AP is accuracy; CNN always beats simpler strategies; more discovered fire always helps; larger fires are older; maps are verified independent incidents; simulated recovery is drone routing; sensitivity establishes training importance;20% is an optimal operational budget; better hardware necessarily fixes limitations.
