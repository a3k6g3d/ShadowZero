# Verify the staged blobs of the STATUS 304 commit: 0 CR, expected content.
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
$B = "bench\agent-2026-12-03"
git diff --cached --name-only
foreach ($p in @(
  @{ f = "docs/STATUS.md"; must = "## 304 (2026-12-07) phone steering" },
  @{ f = "docs/USAGE.md"; must = "Busy on the PC" },
  @{ f = "crates/shadowzero-serve/src/ui.rs"; must = "steering: !!(text || atts.length)" },
  @{ f = "clients/android/app/src/main/java/com/shadowzero/remote/ChatModel.kt"; must = "The PC is stopping its current step" }
)) {
  $h = (git show ":$($p.f)") -join "`n"
  $tmp = "$B\staged_304.tmp"
  cmd /c "git cat-file blob HEAD:$($p.f) > $tmp" | Out-Null   # blob HEAD version for CR baseline
  $head = [IO.File]::ReadAllText((Resolve-Path $tmp))
  cmd /c "git cat-file blob $(git rev-parse ":$($p.f)") > $tmp" | Out-Null
  $staged = [IO.File]::ReadAllText((Resolve-Path $tmp))
  $cr = [regex]::Matches($staged, "`r").Count
  $ok = $staged.Contains($p.must)
  "$($p.f): staged CR=$cr contains=$ok (HEAD CR=$([regex]::Matches($head,'`r').Count))"
  if ($cr -ne 0) { throw "staged blob has CR" }
  if (-not $ok) { throw "staged blob missing: $($p.must)" }
}
Remove-Item "$B\staged_304.tmp" -ErrorAction SilentlyContinue
"ALL STAGED BLOBS OK"
