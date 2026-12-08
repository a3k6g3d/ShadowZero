# Dump my forward.rs + lib.rs diff (raw LF) and show hunk headers + CR check.
Set-Location J:\ShadowZero
cmd /c "git diff -U0 -- crates/shadowzero-model/src/forward.rs crates/shadowzero-model/src/lib.rs > target\bench\d295.txt"
$t = [IO.File]::ReadAllText('J:\ShadowZero\target\bench\d295.txt')
"CR count: " + ([regex]::Matches($t, "`r")).Count
"Lines: " + ($t -split "`n").Count
($t -split "`n") | Where-Object { $_ -match '^(@@|diff|---|\+\+\+)' }
