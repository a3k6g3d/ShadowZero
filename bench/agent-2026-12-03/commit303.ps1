Set-Location J:\ShadowZero
$msg = "STATUS 303: web_fetch reader-proxy ladder for bot-blocked pages (off-switch SHADOWZERO_WEB_READER=0) - a 401/403/406/429/503 from our plain curl now retries https://r.jina.ai/<url> and accepts it only when the proxy answers 2xx without its own 'Target URL returned error' line; probes: nytimes/discogs 403 direct and 200 through the reader, reddit www .json 403 even through it and even in real Chromium (IP/TLS wall, header spoofing won nothing), so no header changes; web_search unchanged; target-dev cargo test -p shadowzero-serve 156 pass / 0 fail / 7 ignored incl 5 new webtools tests; USAGE.md row staged as my hunk alone"
cmd /c "git commit -m ""$msg"""
Write-Output "commit exit: $LASTEXITCODE"
git log -1 --stat | Select-Object -First 12
Write-Output "=== status after:"
git status --porcelain | Select-String -Pattern '^[MARC]' | ForEach-Object { $_.Line }
Write-Output "=== (empty above = index clean)"
