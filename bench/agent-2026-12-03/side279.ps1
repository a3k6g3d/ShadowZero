# Side-by-side of HEAD blob vs worktree at the ambiguous diff spots, so I can tell which
# deletions/moves are mine (task 2 fold merge) and which are other agents' (grammar/auto-profile).
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$dir = 'J:\ShadowZero\bench\agent-2026-12-03'
$enc1 = [System.Text.Encoding]::GetEncoding(28591)   # latin1: byte-safe
$tmp = Join-Path $dir 'raw_head_engine.rs'
cmd /c "git cat-file blob HEAD:crates/shadowzero-serve/src/engine.rs > `"$tmp`"" 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'cat-file failed' }
$head = $enc1.GetString([System.IO.File]::ReadAllBytes($tmp)) -split "`n"
$work = $enc1.GetString([System.IO.File]::ReadAllBytes('crates/shadowzero-serve/src/engine.rs')) -split "`n"
Write-Host "HEAD lines: $($head.Count)  worktree lines: $($work.Count)"

function Show([string]$label, [int]$hl, [int]$hn, [int]$wl, [int]$wn) {
    Write-Host "=== $label  HEAD $hl..$hn  vs  worktree $wl..$wn ==="
    Write-Host '--- HEAD ---'
    for ($i = $hl; $i -le $hn; $i++) { Write-Host ("H{0,4}| {1}" -f $i, $head[$i-1].TrimEnd()) }
    Write-Host '--- worktree ---'
    for ($i = $wl; $i -le $wn; $i++) { Write-Host ("W{0,4}| {1}" -f $i, $work[$i-1].TrimEnd()) }
}

# 1. the deleted doc line near PrefixCache (hunk @@ -227 +230,0 @@)
Show 'PrefixCache doc + merge field' 224 240 224 240
# 2. the fused pair-path initializer (hunk @@ -804 +847 @@)
Show 'pair-path prefix init' 802 806 845 849
# 3. the deleted "Find the next User turn" comment (hunk @@ -2400 +2472,0 @@)
Show 'group_end comment area' 2396 2404 2468 2476
# 4. fold_files_on block move (hunk @@ -2438,16 +2525,0 @@ and @@ -2454,0 +2527,15 @@)
Show 'fold_files_on block' 2436 2470 2520 2560
# 5. the deleted "#[test]" (hunk @@ -4614,18 +4929,0 @@) -- what 18 lines were removed at HEAD 4614?
Show 'test area deleted block' 4612 4634 4925 4992
