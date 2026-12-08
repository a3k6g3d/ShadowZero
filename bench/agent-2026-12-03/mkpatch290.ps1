# STATUS 290 patch: pure-add of entry290.txt onto the HEAD STATUS blob (no code change this time).
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
$total = @(git show HEAD:docs/STATUS.md).Count
$entry = Get-Content bench\agent-2026-12-03\entry290.txt
if ($entry[-1] -eq "") { $entry = $entry[0..($entry.Count-2)] }
$lines = @("diff --git a/docs/STATUS.md b/docs/STATUS.md", "--- a/docs/STATUS.md", "+++ b/docs/STATUS.md",
           "@@ -$total,0 +$($total+1),$($entry.Count) @@") + ($entry | ForEach-Object { "+$_" })
[System.IO.File]::WriteAllText("J:\ShadowZero\target\bench\p290.patch", ($lines -join "`n") + "`n")
Write-Host "total $total entry $($entry.Count) lines; patch $((Get-Content target\bench\p290.patch).Count) lines; CRs: $(([IO.File]::ReadAllText('J:\ShadowZero\target\bench\p290.patch')).ToCharArray() | Where-Object {$_ -eq [char]13}).Count"
