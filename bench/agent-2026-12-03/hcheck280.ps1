$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
# Raw-bytes check of HEAD's engine.rs blob (no PowerShell string munging).
$blobhash = git rev-parse HEAD:crates/shadowzero-serve/src/engine.rs
"HEAD blob hash: $blobhash"
"HEAD blob hash: $tmp_check"
git cat-file blob HEAD:crates/shadowzero-serve/src/engine.rs | Out-File -Encoding utf8NoBOM bench/agent-2026-12-03/head_eng_now.rs
$bytes = [IO.File]::ReadAllBytes("bench/agent-2026-12-03/head_eng_now.rs")
"file bytes: $($bytes.Length)"
$raw = [Text.Encoding]::UTF8.GetString($bytes)
"merge_out: " + ([regex]::Matches($raw, 'merge_out')).Count
"STATUS 279: " + ([regex]::Matches($raw, 'STATUS 279')).Count
"cleared_tool_output: " + ([regex]::Matches($raw, 'cleared_tool_output')).Count
"CR bytes: " + ([regex]::Matches($raw, [char]13)).Count
"lines: " + ($raw -split "`n").Count
# Also ask git directly, encoding-independent:
"ls-tree: " + (git ls-tree HEAD -- crates/shadowzero-serve/src/engine.rs)
"grep 279 in HEAD blob via git grep: " + (git grep -c 'STATUS 279' HEAD -- crates/shadowzero-serve/src/engine.rs)
