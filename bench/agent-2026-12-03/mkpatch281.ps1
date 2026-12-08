# Build an LF-only staged patch for STATUS 281 (pure add at HEAD blob end) + build_delta.bat path fix.
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero

# HEAD STATUS blob raw (cmd redirect keeps bytes)
cmd /c "git show HEAD:docs/STATUS.md > %TEMP%\head_status.txt" | Out-Null
$head = [IO.File]::ReadAllText("$env:TEMP\head_status.txt", [Text.Encoding]::UTF8)
if ($head.Contains("`r")) { throw "HEAD STATUS blob has CR" }
$head_lines = $head -split "`n"
# last element is '' because blob ends with newline
$n = $head_lines.Count - 1
Write-Host "HEAD STATUS raw lines: $n ; last: $($head_lines[$n-1].Substring(0,80))"

# my entry, LF, pure ASCII
$entry = [IO.File]::ReadAllText("bench\agent-2026-12-03\entry281.txt", [Text.Encoding]::UTF8)
if ($entry.Contains("`r")) { throw "entry has CR" }
foreach ($ch in $entry.ToCharArray()) { if ([int]$ch -gt 127) { throw "entry non-ASCII: $([int]$ch)" } }
$entry_lines = $entry.TrimEnd("`n") -split "`n"
Write-Host "entry lines: $($entry_lines.Count) (first blank: [$($entry_lines[0])])"

# STATUS pure-add hunk: after line $n add blank + entry
$patch = @()
$patch += "--- a/docs/STATUS.md"
$patch += "+++ b/docs/STATUS.md"
$patch += "@@ -$n,0 +$($n+1),$($entry_lines.Count) @@"
foreach ($l in $entry_lines) { $patch += "+$l" }
# build_delta.bat path fix hunk (pure ASCII, from the verified git diff)
$patch += "--- a/bench/mmabench/build_delta.bat"
$patch += "+++ b/bench/mmabench/build_delta.bat"
$patch += "@@ -1,6 +1,6 @@"
$patch += " @echo off"
$patch += " rem usage: build_delta.bat OUT      the DeltaNet kernels' standalone check and timing (bench/delta_bench.cu; delta_stub.cpp gives forward.cu's g_rope_tab a host symbol to link)"
$patch += ' call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1'
$patch += "-cd /d J:\Shadow\bench\mmabench"
$patch += "+cd /d J:\ShadowZero\bench\mmabench"
$patch += ' nvcc -O3 -arch=sm_120 -std=c++17 -I..\..\kernels -I. -o %1 ..\delta_bench.cu ..\delta_stub.cpp 2>&1 | findstr /i "error fatal"'
$patch += " echo built %1"
$text = ($patch -join "`n") + "`n"
[IO.File]::WriteAllText("bench\agent-2026-12-03\p281.patch", $text, [Text.Encoding]::ASCII)
Write-Host "patch bytes: $((Get-Item bench\agent-2026-12-03\p281.patch).Length)"
