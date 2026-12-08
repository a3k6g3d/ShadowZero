Set-Location J:\ShadowZero
foreach ($spec in @(
  @{n='STATUS'; h=(git rev-parse ":docs/STATUS.md")},
  @{n='plehot'; h=(git rev-parse ":crates/shadowzero-model/src/plehot.rs")},
  @{n='forward'; h=(git rev-parse ":crates/shadowzero-model/src/forward.rs")},
  @{n='lib'; h=(git rev-parse ":crates/shadowzero-model/src/lib.rs")}
)) {
  $f = "J:\ShadowZero\target\bench\blob295_$($spec.n).bin"
  cmd /c "git cat-file blob $($spec.h) > $f"
  $t = [IO.File]::ReadAllText($f)
  $lines = $t -split "`n"
  if ($lines[-1] -eq '') { $lines = $lines[0..($lines.Count - 2)] }
  "$($spec.n): blob $($spec.h) lines $($lines.Count) CRs $(([regex]::Matches($t, ""r"")).Count)"
}
$f = 'J:\ShadowZero\target\bench\blob295_STATUS.bin'
$t = [IO.File]::ReadAllText($f)
$lines = $t -split "`n"
$i = 0
foreach ($l in $lines) { $i++; if ($l -match '^## 2026-12-06 - 29[45]\.') { "header at line $i : $l" } }
"STATUS last line: " + $lines[-2]
