# mkpatch285: STATUS pure-add + my 4 session.rs enqueue-block hunks renumbered for index apply.
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
$entry = Get-Content J:\ShadowZero\bench\agent-2026-12-03\entry285.txt
$nl = $entry.Count
$total = @(git show HEAD:docs/STATUS.md).Count   # all lines incl empties
Write-Host "HEAD STATUS total lines: $total nonempty: $head entry lines: $nl"
$statusHunk = "@@ -$total,0 +$($total+1),$nl @@"
$patch = @()
$patch += "diff --git a/docs/STATUS.md b/docs/STATUS.md"
$patch += "--- a/docs/STATUS.md"
$patch += "+++ b/docs/STATUS.md"
$patch += $statusHunk
foreach ($l in $entry) { $patch += "+$l" }
# session.rs: my 4 hunks from s285.diff, headers renumbered (+ side for index-only apply)
$d = Get-Content J:\ShadowZero\target\bench\s285.diff
$i = ($d | Select-String -Pattern "^@@ -8238,0" | Select-Object -First 1).LineNumber - 1
$j = ($d | Select-String -Pattern "^@@ -8709,2" | Select-Object -First 1).LineNumber - 1
$myn = $d[$i..($j-1)]
$hdrs = @("@@ -8238,0 +8239,5 @@", "@@ -8242,2 +8247,11 @@", "@@ -8245,2 +8259,9 @@", "@@ -8250,0 +8271,2 @@")
$seen = 0
for ($k = 0; $k -lt $myn.Count; $k++) {
  if ($myn[$k] -match "^@@ ") { $myn[$k] = $hdrs[$seen]; $seen++ }
}
if ($seen -ne 4) { Write-Host "BAD hunk count $seen"; exit 1 }
$patch += "diff --git a/crates/shadowzero-cuda/src/session.rs b/crates/shadowzero-cuda/src/session.rs"
$patch += "--- a/crates/shadowzero-cuda/src/session.rs"
$patch += "+++ b/crates/shadowzero-cuda/src/session.rs"
$patch += $myn
[IO.File]::WriteAllText("J:\ShadowZero\target\bench\p285.patch", ($patch -join "`n") + "`n")
Write-Host "patch written lines: $($patch.Count)"
