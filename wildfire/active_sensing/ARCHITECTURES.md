# FireScout pilot models

## Forecasting network

49,705-parameter compact U-Net. Inputs:11training-standardized environmental variables,
partially observed current fire (0/1) and observation validity (0/1). Natural unknowns and
synthetic visibility loss both have validity0; they are distinct from known non-fire.

Two3x3conv+GroupNorm+ReLU blocks per resolution. Encoder13->12channels at64x64,
12->24 at32x32,24->32 at16x16; average pooling. Bilinear upsampling and skip concatenation
decode56->24 at32x32 and36->12 at64x64;1x1 output gives one next-day fire logit per pixel.
No auxiliary reconstruction head. Unknown next-day labels are ignored.

Forecasting objective: positive-weight10BCE +.3Dice; newly active positive BCE weight1.25.
Training varies all0/25/50/75/100%visibility loss, retains all environmental variables and
uses independent cloud-like, multiple-obstruction and regional masks. A validation-fitted
positive affine logit transform is applied before scoring probabilities. Entropy is predictive,
not epistemic, and the transform is not a calibration guarantee.

## Acquisition network

4,673-parameter MLP:39pooled observable/context features ->64ReLU ->32ReLU ->1signed
forecast-utility prediction per eligible8x8region. It does not receive hidden current fire
or tomorrow's truth. Features include environmental mean/std, observed fire/validity, initial
forecast and entropy, distance to visible fire, relative grid location, overall observed fire/
missingness, circular wind components/alignment and recoverable missing fraction.

Target: actual per-map class-balanced forecast BCE reduction after independently revealing
one candidate region. Negative outcomes are retained. Huber regression plus within-scenario
pairwise ranking. Training maps are held out from fitting the forecaster. A Ridge linear
utility predictor uses the same examples; map-based/scenario-based learning curves and a
second fixed neural seed run when the measured budget permits.

No external pretrained wildfire model is used. Checkpoints and histories are saved alongside
source. Utility predictions are expected gains, not guarantees of future improvement.
