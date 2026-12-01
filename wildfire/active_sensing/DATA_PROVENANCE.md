# Provenance and scope

Dataset: Next Day Wildfire Spread (NDWS), existing local mirror acquired during the
original project exploration. Original source links, download audit and licenses are
in ../../resource_audit.json, ../../provenance.json and ../references/.
The local Zarr mirror was TheRootOf3's NDWS resource (CC BY4.0 as recorded previously).
No new dataset or checkpoint was downloaded for this pilot.

Actual local paths: ../samples/train_subset.zarr, ../samples/eval.zarr.zip,
../samples/test.zarr.zip. audit.py verifies physical chunks rather than trusting declared
array shapes. Only complete available rows are used. The training store declares14979
positions but only the first1873 are populated. Official eval/test archives contain1877/1689.
time/x/y coordinates are checked for initialized chunks; numerical row/grid indices are
not interpreted as dates/geographical coordinates. No reliable incident identity is known.

All11 environmental channels are retained. Zero temperature fill and nonfinite environmental
entries are mean-imputed after training-only normalization. Fire labels-1 remain unknown.
Visibility masks are synthetic and reproducible; next-day labels are never changed.
Survey reveals only artificially hidden pixels with known original current observations.

New original code: data audit, mask-aware U-Net, candidate marginal-utility supervision,
pooled-feature neural utility model, baselines, equal-cost evaluation and plots. Standard
third-party components: PyTorch, NumPy, SciPy, scikit-learn, Zarr and Matplotlib. No pretrained
wildfire network is used. Existing repositories remain separate and unchanged.

These are daily satellite active-fire labels, not a physically simulated perimeter or
continuous spread trajectory. Retrospective recovery is not equivalent to real drone
sensing, and this pilot is not operationally validated. Active sensing/reconstruction
are prior research topics; novelty is not claimed for those broad ideas.
