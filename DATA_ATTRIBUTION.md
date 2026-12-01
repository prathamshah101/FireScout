# Historical data attribution
The bundled 199 historical test maps are a numeric subset of Next Day Wildfire Spread (NDWS), Huot, Hu, Goyal, Sankar, Ihme and Chen (2022), IEEE TGRS 60, doi:10.1109/TGRS.2022.3192974.
Source: https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread ; local acquisition used TheRootOf3 Zarr mirror (see preserved DATA_PROVENANCE.md).
License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ . Corroborating dataset description: https://huggingface.co/datasets/isp-uv-es/next-day-wildfire-spread-taco . This is not a download of that TACO repackaging.
Providers include Google Research, gridMET, USGS and NASA MODIS. Changes: subset selection, NumPy packaging and numeric array extraction. Original values, unknown labels and historical row IDs are preserved. Synthetic masks and normalized inputs are generated at inference. No invented coordinates or dates.
Only test maps needed for the dashboard's 597 saved scenarios are included; no training data, raw archives or utility-label caches are distributed.
