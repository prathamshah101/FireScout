# FireScout

**[Public research website](https://prathamshah101.github.io/FireScout/)** · [17-slide presentation](https://prathamshah101.github.io/FireScout/presentation.html) · [Interactive saved-results Demo Lab](https://prathamshah101.github.io/FireScout/demo.html)

The static site runs without Python and presents saved results, not live inference. [Speaking guide](PRESENTATION_GUIDE.md).
Learned observation acquisition for next-day wildfire forecasting under incomplete historical satellite observations. A frozen mask-aware U-Net forecasts fire; a spatial utility CNN ranks missing regions under the same observation budget as conventional strategies.

## Findings
On 199 held-out historical maps × three visibility variants (597 scenarios), at 20% recovery of initially missing recoverable pixels: initial pooled-pixel AP 0.226177; random 0.242363; proximity 0.256640; uncertainty 0.263734; linear 0.263072; spatial CNN 0.264399; full recoverable information 0.287072. CNN gain over random: +2.204 percentage points. Its +0.0665-point advantage over uncertainty is not established by the paired map-bootstrap confidence interval. Among 525 scenarios with defined individual AP, 56.19% improve and 34.10% worsen. AP is not classification accuracy.

## Run locally
Use Python 3.11 (3.10 also locally verified), CPU only:
```sh
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1 ; Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run wildfire/firescout_final/dashboard/app.py
```
Choose preset A, Generate initial forecast, then Simulate equal-budget collection. Expected initial AP 0.5652672078; spatial CNN AP 0.9436868687; 410 recovered pixels, including nine active-fire pixels. All five presets perform actual CPU inference using committed trained weights.

## Evidence and source
- [Final analysis](wildfire/firescout_final_analysis/FINAL_ANALYSIS_REPORT.md)
- [Architecture and inputs](wildfire/firescout_final_analysis/MODEL_INPUTS_AND_ARCHITECTURE.md)
- [Demonstration guide](wildfire/firescout_final_analysis/DEMO_GUIDE.md)
- [Presentation questions](wildfire/firescout_final_analysis/PRESENTATION_QA.md)
- Saved CSV/JSON metrics and PNG/SVG figures accompany the reports. Earlier cohorts remain explicitly separate.
- Original implementation: forecasting/acquisition models, controlled missingness, utility supervision, evaluation, analysis and dashboard. Libraries: PyTorch, Streamlit, NumPy, SciPy, scikit-learn, pandas, Altair and Matplotlib. Historical data attribution: [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md).

This is a retrospective research demonstration, not operational drone routing, a physical wildfire simulator or a safety system. Fire size is not verified incident age. Favorable demonstrations are selected examples, not unbiased aggregate estimates. Training/analysis scripts are archived for transparency; full training arrays and counterfactual caches are deliberately excluded, so reproducing training requires the original datasets and split protocol.

Deployment and future updates: [DEPLOYMENT.md](DEPLOYMENT.md).
