Set-Location J:\ShadowZero
$sha = (git show 'refs/staged:docs/STATUS.md' 2>$null)
cmd /c 'git show :docs/STATUS.md > bench\agent-2026-12-07\status_staged_309.bin'
$raw = [IO.File]::ReadAllBytes('bench\agent-2026-12-07\status_staged_309.bin')
$cr = 0; foreach ($b in $raw) { if ($b -eq 13) { $cr++ } }
$lines = @([IO.File]::ReadAllText('bench\agent-2026-12-07\status_staged_309.bin') -split "`n")
Write-Output ("staged blob: bytes={0} CR={1} lines={2} tail={3}" -f $raw.Length, $cr, $lines.Count, $lines[-2].Substring(0,40))
if ($cr -ne 0) { Write-Output 'ABORT'; exit 1 }
$msg = 'STATUS 309: expert-fetch bytes-over-PCIe - plumbing read end to end (fetch_experts_batch/issue_moe_copies/counters), no dumb paths found; link ceilings consolidated (raw 28 GB/s pinned, 23-28 RAM-tier kind, staged copies about half, check pass 19.0 achieved, decode 15.4 at 296 MB a token, SSD misses 6, zero-copy gathers 11 reverted); where the room is: bytes not rate (308 says pinned+LRU best on light trace), the unexplained staged-copy half-rate gap, the idle copy engine between layers; analysis only, nothing measured today'
git commit -m $msg --no-verify | Out-Null
Write-Output '--- HEAD:'
git log --oneline -1
Write-Output '--- index vs HEAD:'
git diff --cached --name-only
Write-Output '--- ahead/behind origin:'
git rev-list --left-right --count origin/main...HEAD
