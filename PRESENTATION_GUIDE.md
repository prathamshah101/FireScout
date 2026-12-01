# FireScout speaking guide — 13 minutes 15 seconds

Open https://prathamshah101.github.io/FireScout/presentation.html . Use arrows, Space, Home/End or the jump menu. Full screen hides navigation; if the embedded viewer restricts native full-screen use a normal browser and F11. Click slide background before keyboard shortcuts if a control has focus. Print / PDF provides one slide per landscape page; enable background graphics.

| Slide | Time | Speaking point and transition |
|---|---:|---|
| 1 Introduction | 0:35 | “The question is not only where fire will spread. It is where we should look to make that forecast better.” Introduce the individual project and research question. |
| 2 Problem | 0:35 | Forecasting needs observations, but missing coverage creates a resource-allocation problem. Our masks simulate missingness, not cloud physics. |
| 3 Contribution | 0:35 | Separate forecasting from information acquisition. These hypotheses were tested, not assumed true. |
| 4 Data | 0:40 | Distinguish X inputs, probability output and binary Y target; explain layers and daily horizon. Training counts describe different stages. Map independence is not incident independence. |
| 5 Budget | 0:40 | Use the 4,096 → 2,048 → 410 worked example, assuming original observations are all known. Twenty percent is of missing recoverable pixels. All methods spend exactly the same count. |
| 6 Forecaster | 0:45 | Trace encoder, context, skips and decoder. This is a controlled shared backbone, not a state-of-the-art claim. |
| 7 Conventional methods | 0:45 | Explain random, proximity and entropy before learned methods. Entropy peaks at 0.5; it describes next-day prediction ambiguity. |
| 8 Linear model | 0:40 | Engineered regional summaries are informative. Ridge is a serious competitor; linear does not mean uninformed. |
| 9 CNN | 0:50 | Use the supplied overview to explain spatial extraction, local/global context and 64 region scores; detailed layers remain in Methodology. Signed utility is not hidden-fire probability. |
| 10 Supervision | 0:55 | “We can look at historical truth to teach a decision without supplying that truth when making the decision.” Walk through the educational independent-reveal example; its AP numbers are illustrative, while the actual target mixes AP and balanced loss. |
| 11 Evaluation | 0:40 | Same forecaster, mask and budget. Explain pooled AP versus individual AP and grouped bootstrap. |
| 12 Aggregate | 1:00 | Emphasize +3.822 pp vs initial and +2.204 pp vs random. Intervals against uncertainty and linear cross zero; complexity has no established win. |
| 13 Subgroups | 0:50 | Enlarge visibility then size graphs. Intermediate competitor wins matter. Greater opportunity is an association; size is not age. |
| 14 Hidden fire | 0:45 | CNN recovers 58.54% versus random 14.68%. All regions contain recorded fire, so this does not prove unrestricted ignition discovery. |
| 15 Reliability | 0:50 | Compare overall reliability with measured visibility groups: 70% improve at low nonzero visibility; 48.9% worsen near complete visibility; 17.3% unchanged at exactly 100%. Describe associations, not causes; non-fire recovery still affects forecasts. |
| 16 Demo | 1:00 | Open Demo Lab. A: show fixed configuration, updated forecast and table. D: show errors and negative gain despite all hidden fire recovered. Return to the preserved slide. Use B/C/E only during Q&A. |
| 17 Conclusion | 0:50 | “Intelligent acquisition helps; neural complexity is not automatically justified.” Name the frozen forecaster limitation and strongest next experiments. Invite questions. |

Transition into results: “Now we hold the forecast model and observation allowance fixed and ask whether these choices matter.” Transition into failure: “An average gain is not a guarantee for the map in front of us.” Transition into future work: “The next step is to test the framework under stronger forecasting and more realistic sensing conditions, not assume that more training fixes these failures.”

Q&A: open Methodology for exact channels, architecture diagrams and expandable answers; Research Results for paired intervals, joint counts, budgets and sensitivity. Discuss why utility depends on the backbone, unknown-label exclusion, fallback behavior, and why the linear/CNN comparison is not feature-matched. Avoid causal feature-importance claims, verified fire age, operational drone routing or superiority over strong baselines.

Discussion-thread materials: student Pratham Shah; project title “FireScout: Learning Where to Look for Improved Wildfire Forecasting Under Incomplete Observations”; copy the abstract from Resources and include the website and repository links. Submission itself is left to the student.
