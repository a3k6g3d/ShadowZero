Set-Location J:\ShadowZero
$msg = 'STATUS 311: heavy routing-trace capture (84226 tokens, 4 prompts of ~20k) - pinned+LRU and plain LRU tie at 66.9 pct hits, decayed LFU loses harder on the heavier trace (58.8-64.5): eviction order is not the lever, tier residency is'
git commit -m $msg
Write-Output '--- after commit:'
git rev-parse --short HEAD
git show --stat --oneline HEAD | Select-Object -First 6
Write-Output '--- staged now (should be empty):'
git diff --cached --name-only
Write-Output '--- ahead/behind origin:'
git rev-list --left-right --count origin/main...HEAD
