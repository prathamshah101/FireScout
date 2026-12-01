# Publication status

Prepared on 2026-12-01. Original research workspace preserved without changes.

Completed: curated 53 MB publication copy, public-data attribution, CPU dependency pins, Streamlit configuration, relative-path compact data adapter, README and deployment instructions, local Git commit, credential/personal-path scan. All five presets reproduce saved initial/updated AP within 1e-6 using actual model inference; additional acquisition strategies and pilot fallback pass. All 16 published checkpoint copies are byte-identical to original files. No training or research experiment was run.

Pending external steps: GitHub authentication, public repository creation/push, Streamlit account authorization and deployment, signed-out public accessibility verification. The existing GitHub CLI credential is invalid. No public repository or live dashboard URL has been claimed as verified.

Resume from this directory:

```powershell
gh auth login --hostname github.com --git-protocol https --web
./publish.ps1
```

Then follow DEPLOYMENT.md at https://share.streamlit.io/. Select branch main, app wildfire/firescout_final/dashboard/app.py, Python 3.11 and public sharing. No secrets or paid service are required.
