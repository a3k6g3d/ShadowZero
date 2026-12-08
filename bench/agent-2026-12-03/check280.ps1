# HEAD 624be2b engine.rs: where compacted_turns is declared vs my insertion points 2349/2352.
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
git cat-file blob HEAD:crates/shadowzero-serve/src/engine.rs > bench/agent-2026-12-03/head_engine280.rs
$raw = [IO.File]::ReadAllText("bench/agent-2026-12-03/head_engine280.rs")
$cr = ([regex]::Matches($raw, "`r")).Count
"CR bytes in HEAD blob: $cr"
$lines = $raw -split "`r?`n"
"total lines: $($lines.Count)"
"--- lines 2320..2360 (numbered) ---"
for ($i = 2320; $i -le 2360; $i++) { "{0}: {1}" -f $i, $lines[$i-1] }
"--- compacted_turns declarations (first 6) ---"
$hits = $lines | Select-String -Pattern 'let mut compacted_turns' | Select-Object -First 6
foreach ($h in $hits) { "decl at line $($h.LineNumber): $($h.Line.Trim())" }
