$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
gh auth status
if ($LASTEXITCODE -ne 0) { throw 'Run gh auth login --hostname github.com --git-protocol https --web first.' }
$owner = gh api user --jq .login
if ($LASTEXITCODE -ne 0) { throw 'Cannot determine authenticated GitHub owner.' }
$repo = "$owner/FireScout"
$existing = gh repo view $repo --json nameWithOwner,isEmpty,visibility | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) {
    gh repo create $repo --public --description 'Wildfire forecasting with learned equal-budget observation acquisition'
    if ($LASTEXITCODE -ne 0) { throw 'Repository creation failed; no push attempted.' }
} elseif (-not $existing.isEmpty) {
    $knownRemote = git remote get-url origin 2>$null
    if (-not $knownRemote -or $knownRemote -ne "https://github.com/$repo.git") { throw 'Existing nonempty repository requires manual review before attaching this project.' }
} elseif ($existing.visibility -ne 'PUBLIC') { throw 'Existing repository is not public; review its visibility manually.' }
$remote = git remote get-url origin 2>$null
if (-not $remote) { git remote add origin "https://github.com/$repo.git" }
if ($remote -and $remote -ne "https://github.com/$repo.git") { throw 'Existing origin differs from intended repository.' }
gh auth setup-git
git push -u origin main
if ($LASTEXITCODE -ne 0) { throw 'Push failed; no force push attempted.' }
gh repo view $repo --json url,visibility
