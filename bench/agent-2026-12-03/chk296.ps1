Set-Location J:\ShadowZero
$fwd = (git diff --cached --name-only | Out-String) -split "`n" | Where-Object { $_ -match 'forward' }
$st = (git diff --cached --name-only | Out-String) -split "`n" | Where-Object { $_ -match 'STATUS' }
cmd /c "git cat-file blob $(git rev-parse :crates/shadowzero-model/src/forward.rs) > target\bench\blobfwd296.bin"
cmd /c "git cat-file blob $(git rev-parse :docs/STATUS.md) > target\bench\blobst296.bin"
$t = [IO.File]::ReadAllText('J:\ShadowZero\target\bench\blobfwd296.bin')
"forward blob lines: " + ($t -split "`n").Count + " CRs: " + ([regex]::Matches($t, "`r")).Count + " gateflip: " + ($t.Contains('map(|v| v != "0").unwrap_or(true)')) + " optinleft: " + ($t.Contains('is_ok_and(|v| v == "1")'))
$u = [IO.File]::ReadAllText('J:\ShadowZero\target\bench\blobst296.bin')
$ul = $u -split "`n"
"STATUS blob lines: " + $ul.Count + " CRs: " + ([regex]::Matches($u, "`r")).Count
"296 header line: " + ($ul | Select-String -SimpleMatch '## 2026-12-06 - 296.' | ForEach-Object { $_.LineNumber })
"last line: " + $ul[-2]
