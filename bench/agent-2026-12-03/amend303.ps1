Set-Location J:\ShadowZero
$blob = git show HEAD:docs/STATUS.md
# guard: confirm the 4 lines we replace
$old = @(
'**Not measured / open:** the ladder is not live on 8081 yet (its exe is the',
'12/7 10:07 build, before this edit) - it lands at the next rebuild; the live',
'proxy rescue itself is the #[ignore] test, run by hand only; jina is a',
'third-party service (rate limits, privacy: the URL leaves this machine).'
)
for ($i = 0; $i -lt 4; $i++) {
  if ($blob[2728 + $i] -ne $old[$i]) { Write-Output "GUARD FAIL line $(2729+$i): [$($blob[2728+$i])]"; exit 1 }
}
$p = @(
'diff --git a/docs/STATUS.md b/docs/STATUS.md',
'--- a/docs/STATUS.md',
'+++ b/docs/STATUS.md',
'@@ -2729,4 +2729,6 @@',
('-' + $old[0]), ('-' + $old[1]), ('-' + $old[2]), ('-' + $old[3]),
'+**Not measured / open:** the ladder is not live on 8081 yet (its exe is the',
'+12/7 10:07 build, before this edit) - it lands at the next rebuild. The live',
'+proxy rescue WAS measured by hand: #[ignore]',
'+a_blocked_page_is_rescued_by_the_reader run with --ignored passed in 2.50 s',
'+(discogs answers 403 direct, rescued through the reader). jina is a',
'+third-party service (rate limits, privacy: the URL leaves this machine).'
)
[IO.File]::WriteAllText('J:\ShadowZero\bench\agent-2026-12-03\fix303.patch', (($p -join "`n") + "`n"))
git apply --cached --unidiff-zero bench\agent-2026-12-03\fix303.patch
Write-Output "apply exit: $LASTEXITCODE"
git diff --cached --stat
cmd /c "git cat-file blob :docs/STATUS.md > bench\agent-2026-12-03\staged303fix.txt"
$t = [IO.File]::ReadAllText('J:\ShadowZero\bench\agent-2026-12-03\staged303fix.txt')
Write-Output ("CR count: " + ([regex]::Matches($t, "`r")).Count)
Write-Output ("lines: " + ($t -split "`n").Count)
if ($LASTEXITCODE -ne 0) { exit 1 }
git commit --amend --no-edit
Write-Output "amend exit: $LASTEXITCODE"
git log -1 --stat | Select-Object -First 12
Write-Output '=== status after:'
git status --porcelain | Select-String '^[MA]'
Write-Output '=== (empty above = index clean)'
