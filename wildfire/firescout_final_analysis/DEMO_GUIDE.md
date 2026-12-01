# Verified live demonstration guide

From PowerShell:
```powershell
Set-Location '<PROJECT_ROOT>'
& ./.venv/Scripts/python.exe -m streamlit run ./wildfire/firescout_final/dashboard/app.py --server.address 127.0.0.1 --server.port 8503 --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false
```
Open http://127.0.0.1:8503. Use **Final spatial model**, choose the named presentation preset, click **Generate initial forecast**, then **Simulate equal-budget collection**. Default compared strategies are Random, Uncertainty, Linear utility and Spatial CNN utility; add Proximity for the fifth comparison. Presets set exact pattern/coverage/seed and 20% budget. Do not alter controls if reproducing the values below. Source split is official test, now post-evaluation demonstration material.

StartA(strong selected case), thenB(central case),C(no visible fire),D(failure),E(all recorded fire already visible). Explain counts marked retrospective and why area missingness differs from active-fire missingness. No observation values are hallucinated; recovery reveals original current-day pixels.

## A — Strong positive selected case

Patch **1160**, variant **1**, pattern **cloud**, hidden geography **50%**, exact seed **103337177**, recovery **20%**. Fire originally recorded **35**, initially visible **26**, hidden **9**; initial AP **0.565267**.

| method | updated_ap | ap_gain | recovered_fire_count | surveyed_pixels |
| --- | --- | --- | --- | --- |
| random | 0.5838 | 0.0185 | 0 | 410 |
| proximity | 0.5795 | 0.0142 | 0 | 410 |
| uncertainty | 0.9329 | 0.3676 | 9 | 410 |
| linear | 0.9329 | 0.3676 | 9 | 410 |
| spatial | 0.9437 | 0.3784 | 9 | 410 |

![Example A](figures/demo_A.png)

## B — Typical medium/partial-visibility case

Patch **1094**, variant **2**, pattern **multiple**, hidden geography **75%**, exact seed **103330528**, recovery **20%**. Fire originally recorded **33**, initially visible **10**, hidden **23**; initial AP **0.499774**.

| method | updated_ap | ap_gain | recovered_fire_count | surveyed_pixels |
| --- | --- | --- | --- | --- |
| random | 0.5144 | 0.0146 | 0 | 614 |
| proximity | 0.5044 | 0.0046 | 23 | 614 |
| uncertainty | 0.5276 | 0.0279 | 1 | 614 |
| linear | 0.5110 | 0.0113 | 23 | 614 |
| spatial | 0.5208 | 0.0210 | 1 | 614 |

![Example B](figures/demo_B.png)

## C — Completely hidden fire

Patch **696**, variant **2**, pattern **regional**, hidden geography **75%**, exact seed **103290330**, recovery **20%**. Fire originally recorded **318**, initially visible **0**, hidden **318**; initial AP **0.251694**.

| method | updated_ap | ap_gain | recovered_fire_count | surveyed_pixels |
| --- | --- | --- | --- | --- |
| random | 0.4646 | 0.2129 | 37 | 614 |
| proximity | 0.4395 | 0.1878 | 37 | 614 |
| uncertainty | 0.4395 | 0.1878 | 37 | 614 |
| linear | 0.3843 | 0.1326 | 68 | 614 |
| spatial | 0.4356 | 0.1839 | 37 | 614 |

![Example C](figures/demo_C.png)

## D — Failure case

Patch **628**, variant **2**, pattern **cloud**, hidden geography **75%**, exact seed **103283462**, recovery **20%**. Fire originally recorded **10**, initially visible **0**, hidden **10**; initial AP **0.916667**.

| method | updated_ap | ap_gain | recovered_fire_count | surveyed_pixels |
| --- | --- | --- | --- | --- |
| random | 0.9167 | 0.0000 | 0 | 614 |
| proximity | 0.3556 | -0.5611 | 10 | 614 |
| uncertainty | 0.3556 | -0.5611 | 10 | 614 |
| linear | 0.3889 | -0.5278 | 10 | 614 |
| spatial | 0.3333 | -0.5833 | 10 | 614 |

![Example D](figures/demo_D.png)

## E — All recorded active fire visible

Patch **1154**, variant **0**, pattern **regional**, hidden geography **25%**, exact seed **103336554**, recovery **20%**. Fire originally recorded **141**, initially visible **141**, hidden **0**; initial AP **0.287407**.

| method | updated_ap | ap_gain | recovered_fire_count | surveyed_pixels |
| --- | --- | --- | --- | --- |
| random | 0.2901 | 0.0027 | 0 | 205 |
| proximity | 0.2960 | 0.0086 | 0 | 205 |
| uncertainty | 0.2960 | 0.0086 | 0 | 205 |
| linear | 0.2981 | 0.0107 | 0 | 205 |
| spatial | 0.2986 | 0.0112 | 0 | 205 |

![Example E](figures/demo_E.png)

Changing only strategy or budget retains the mask. Regenerate Missing Region increments the explicit seed; changing the saved case loads its own seed. Custom changes invalidate exact expected results. A failure is not evidence of UI error after sanity checks pass.

Resume remaining analysis:
```powershell
& ./.venv/Scripts/python.exe -u ./wildfire/firescout_final_analysis/scripts/run.py
```
