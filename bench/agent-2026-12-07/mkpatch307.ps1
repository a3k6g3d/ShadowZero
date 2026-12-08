# mkpatch307: patch307.raw = my 2 session.rs hunks (against HEAD) + STATUS 307 pure-add. All LF, guards on HEAD anchors.
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
$dir = "bench\agent-2026-12-07"

cmd /c "git show HEAD:crates/shadowzero-cuda/src/session.rs > $dir\session_head_307.bin" 2>&1 | Out-Null
cmd /c "git show HEAD:docs/STATUS.md > $dir\status_head_307.bin" 2>&1 | Out-Null

$sess = [IO.File]::ReadAllText("$dir\session_head_307.bin")
$stat = [IO.File]::ReadAllText("$dir\status_head_307.bin")
$entry = [IO.File]::ReadAllText("$dir\entry307.txt")
foreach ($p in @(@("session",$sess), @("status",$stat), @("entry",$entry))) {
    $cr = ($p[1].ToCharArray() | Where-Object {$_ -eq "`r"}).Count
    if ($cr -ne 0) { Write-Output "ABORT: $($p[0]) has $cr CR"; exit 1 }
}
$sl = $sess -split "`n"
$kl = $stat -split "`n"
$slEnd = $sl.Count; if ($sl[$slEnd-1] -eq "") { $slEnd-- }
$klEnd = $kl.Count; if ($kl[$klEnd-1] -eq "") { $klEnd-- }
Write-Output "session HEAD content lines: $slEnd ; STATUS HEAD content lines: $klEnd"

# Guards on HEAD anchors (0-based = line-1)
if ($sl[1158] -notmatch 'parts\.join' -or $sl[1159] -notmatch '^\s+\}$' -or $sl[1160] -notmatch '^\}$' -or $sl[1161] -ne '' -or $sl[1162] -notmatch 'SHADOWZERO_SHARED_EARLY') { Write-Output "ABORT: anchor1 wrong: [$($sl[1158])] [$($sl[1159])] [$($sl[1160])] [$($sl[1161])] [$($sl[1162])]"; exit 1 }
if ($sl[10980] -notmatch 'start = end;' -or $sl[10981] -notmatch 'vt_lap..mut vt, 10' -or $sl[10982] -notmatch 'vt\.is_some\(\) && start == m' -or $sl[10983] -notmatch 'VT\[0\]\.fetch_add' -or $sl[10984] -notmatch 'vt_report' -or $sl[10987] -notmatch 'vpf_finish') { Write-Output "ABORT: anchor2 wrong: [$($sl[10980])] [$($sl[10983])] [$($sl[10987])]"; exit 1 }
if ($kl[$klEnd-1] -notmatch 'steady-state ranges given separately') { Write-Output "ABORT: STATUS end anchor wrong: [$($kl[$klEnd-1].Substring(0,60))]"; exit 1 }

# My inserted block, verbatim from the worktree (session.rs 1599-1615 + a blank separator)
$block = @(
'/// `SHADOWZERO_HOST_DELAY=<us>` (STATUS 307): spin the host this many microseconds at the end of a verify layer''s host work,',
'/// once per layer, only where vtime counts it (replay on, a verify pass). If decode slows by the share of the check pass the',
'/// injected time is, the host''s rebuild is EXPOSED (the GPU sits idle while it runs) and the graph-replay copy-list lead is',
'/// worth building; if the loss lands inside the noise, it is hidden behind the GPU''s tail and the lead is shelved.',
'fn host_delay_us() -> u64 {',
'    static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();',
'    *US.get_or_init(|| std::env::var("SHADOWZERO_HOST_DELAY").ok().and_then(|v| v.parse().ok()).unwrap_or(0))',
'}',
'',
'fn host_spin(vt: &Option<std::time::Instant>) {',
'    let us = host_delay_us();',
'    if us == 0 || vt.is_none() {',
'        return;',
'    }',
'    let t0 = std::time::Instant::now();',
'    while t0.elapsed().as_micros() < us as u128 {}',
'}',
'')
if ($block.Count -ne 18) { Write-Output "ABORT: block has $($block.Count) lines, want 18"; exit 1 }

$out = New-Object System.Collections.Generic.List[string]
# ---- hunk 1: insert after HEAD line 1161 (the blank between vt_report's close and the SHARED_EARLY comment)
$out.Add("diff --git a/crates/shadowzero-cuda/src/session.rs b/crates/shadowzero-cuda/src/session.rs")
$out.Add("--- a/crates/shadowzero-cuda/src/session.rs")
$out.Add("+++ b/crates/shadowzero-cuda/src/session.rs")
$out.Add("@@ -1159,7 +1159,25 @@")
foreach ($l in ($sl[1158..1161])) { $out.Add(" $l") }
foreach ($l in $block) { $out.Add("+$l") }
foreach ($l in ($sl[1162..1164])) { $out.Add(" $l") }
# ---- hunk 2: add host_spin line only (HEAD's closing brace stays at its column; other agents' reindent not staged)
$out.Add("@@ -10981,6 +10981,7 @@")
foreach ($l in ($sl[10980..10982])) { $out.Add(" $l") }
$out.Add("+                host_spin(&vt);")
foreach ($l in ($sl[10983..10985])) { $out.Add(" $l") }
# ---- STATUS pure-add
$el = $entry.TrimEnd("`n") -split "`n"
$out.Add("diff --git a/docs/STATUS.md b/docs/STATUS.md")
$out.Add("--- a/docs/STATUS.md")
$out.Add("+++ b/docs/STATUS.md")
$out.Add("@@ -$klEnd,0 +$($klEnd+1),$($el.Count) @@")
foreach ($l in $el) { $out.Add("+$l") }

$txt = ($out -join "`n") + "`n"
$cr2 = ($txt.ToCharArray() | Where-Object {$_ -eq "`r"}).Count
if ($cr2 -ne 0) { Write-Output "ABORT: patch has $cr2 CR"; exit 1 }
[IO.File]::WriteAllText("$dir\patch307.raw", $txt, (New-Object System.Text.UTF8Encoding($false)))
Write-Output "patch307.raw OK: $($txt.Length) chars; hunk1 old=6 new=24; hunk2 old=6 new=7; STATUS add=$($el.Count) total=$klEnd"
