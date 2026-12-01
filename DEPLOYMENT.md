# Publish and deploy
The original research workspace is preserved separately. This folder is the curated Git working copy.

## GitHub (one-time authentication)
From this directory, run `gh auth login --hostname github.com --git-protocol https --web`, completing the browser sign-in yourself. Then run `./publish.ps1`. It checks whether FireScout exists, refuses to overwrite an unrelated nonempty remote, creates a public repository if absent and pushes main. No token belongs in a source file or chat.

## Free Streamlit Community Cloud
1. Sign in at https://share.streamlit.io/ and connect GitHub if requested.
2. Create app / Deploy from existing repository. Select your FireScout repository, branch `main`, main file `wildfire/firescout_final/dashboard/app.py`.
3. Advanced settings: choose Python **3.11**; requirements.txt installs the CPU-only PyTorch wheel. No secrets or GPU are required. Choose an available app subdomain; its final URL is assigned by Streamlit.
4. Deploy. Set sharing to public (anyone with the link), then test in a signed-out/private browser.
5. Preset A: Generate initial forecast; Simulate equal-budget collection. Expected initial AP 0.5652672078; spatial CNN AP 0.9436868687 (tolerance 1e-6), surveyed 410 pixels, recovered active fire 9. Confirm B–E, other strategies, Research results and Methods tabs.

## Future updates
Edit this publication working copy, then `git add .`, `git commit -m "Describe update"`, `git push origin main`. Community Cloud watches the configured branch and updates the app. Dependency changes rebuild the environment; use Manage app / Reboot if needed. Do not commit secrets or replace historical results silently. Research workspace updates must be deliberately copied into this publication copy.

## Verification status
Local publication verification is in publication_verification.json. Public repository and cloud availability remain **unverified until authentication and deployment are completed**. No live public URL is claimed in advance.

Official instructions: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
