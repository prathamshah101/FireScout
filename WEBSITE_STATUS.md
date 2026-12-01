# Static research website — completed

Public website: https://prathamshah101.github.io/FireScout/
Presentation: https://prathamshah101.github.io/FireScout/presentation.html
Demo Lab: https://prathamshah101.github.io/FireScout/demo.html

GitHub Pages is enabled from main /docs. First build succeeded. Public home and preset A were checked in a browser without sign-in. The original research files and Streamlit remain preserved.

Six sections: Overview; 17-slide Presentation; Demo Lab; Research Results; Methodology with entropy control and Q&A; Resources with report, metrics and figure downloads. The speaking guide is PRESENTATION_GUIDE.md.

Verification: all links/assets pass; five scenarios and all 25 saved predictions match within 1e-6 AP; counts match; every final-analysis figure is byte-identical. Browser checked scenario switches, forecast errors, results tables, slide navigation, Home/End/Space and 390px no horizontal overflow. See docs/data/site_verification.json.

Verification limits: the embedded browser did not confirm native full-screen, but the distraction-free presentation fallback works. Use a normal browser or F11. Landscape one-slide-per-page print CSS is provided; physical PDF pagination was not verified. Large research figures can be enlarged for slide readability. No live inference is performed.

Development: edit docs HTML/CSS/JS directly; no build or installation is required. Preview with `python -m http.server 8765` and visit /docs/. Evidence-export helper requires the preserved sibling research workspace; it is not necessary to view, host or update the static website. It rewrites generated pages, so deliberately reconcile hand edits if regenerating.

Future publication: `git add docs README.md PRESENTATION_GUIDE.md WEBSITE_STATUS.md`; `git commit -m "Update website"`; `git push origin main`. Pages republishes main/docs automatically. No paid services or manual deployment step remain.
