# STATUS 328: detached spec-decode A/B (base / minp7 / minp3), runs as scheduled task ShadowSpec328.
# The harness parks 8081 itself and resumes it at the end; this wrapper only redirects the log
# and deletes its own task when done. No > redirection inside a cmd call (rule 2026-11-23).
$ErrorActionPreference = 'Continue'
Set-Location J:\ShadowZero
$log = 'J:\ShadowZero\target\bench\spec-2026-12-09.log'
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
& python tools\spec_decode_ab.py base minp7 minp3 *>&1 | Out-File -FilePath $log -Encoding utf8
"EXIT $LASTEXITCODE $(Get-Date -Format o)" | Out-File -FilePath $log -Append -Encoding utf8
schtasks /delete /tn ShadowSpec328 /f | Out-Null
