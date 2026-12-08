# Build the LF-only patch for STATUS 280: engine.rs (4 hunks recounted), USAGE.md (row add), STATUS.md (pure add).
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero

# --- engine.rs: keep my 4 hunks, recounted from their body lines ---
$diff = git diff -U0 -- crates/shadowzero-serve/src/engine.rs | Out-String
$lines = $diff -split "`r?`n"
$hunks = @()
$cur = $null
foreach ($ln in $lines) {
  if ($ln -match '^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@') {
    if ($cur) { $hunks += ,$cur }
    $cur = [pscustomobject]@{ Old = [int]$Matches[1]; New = [int]$Matches[3]; Body = @() }
  } elseif ($cur) { $cur.Body += $ln }
}
if ($cur) { $hunks += ,$cur }
$eng = New-Object System.Collections.Generic.List[string]
$eng.Add("--- a/crates/shadowzero-serve/src/engine.rs")
$eng.Add("+++ b/crates/shadowzero-serve/src/engine.rs")
foreach ($h in $hunks) {
  $added = ($h.Body | Where-Object { $_ -match '^\+' }) -join "`n"
  $mine = ($added -match 'cleared_tool_output' -or $added -match 'MICROCOMPACT' -or $added -match 'compacted_turns\)\);' -or $added -match 'fit_context_microcompact_clears')
  if ($mine) {
    $ctx = @($h.Body | Where-Object { $_ -match '^ ' }).Count
    $del = @($h.Body | Where-Object { $_ -match '^-' }).Count
    $ins = @($h.Body | Where-Object { $_ -match '^\+' }).Count
    $eng.Add("@@ -" + $h.Old + "," + ($del + $ctx) + " +" + $h.New + "," + ($ins + $ctx) + " @@")
    foreach ($b in $h.Body) { $eng.Add($b) }
    "engine hunk old $($h.Old) -$del +$ins ctx $ctx"
  }
}

# --- USAGE.md: add my MICROCOMPACT row after HEAD's FOLD_MERGE row (line 154) ---
$wt = [IO.File]::ReadAllLines("docs/USAGE.md")
$row = ($wt | Where-Object { $_ -match 'SHADOWZERO_MICROCOMPACT' } | Select-Object -First 1)
"USAGE row chars: $($row.Length)"
$usg = New-Object System.Collections.Generic.List[string]
$usg.Add("--- a/docs/USAGE.md")
$usg.Add("+++ b/docs/USAGE.md")
$usg.Add("@@ -154,0 +155 @@")
$usg.Add("+" + $row)

# --- STATUS.md: pure add of blank + entry at end (HEAD blob = 2184 lines) ---
$entry = [IO.File]::ReadAllText("bench/agent-2026-12-03/entry280.txt")
$entry = ($entry -replace "`r?`n", " ").Trim()
$st = New-Object System.Collections.Generic.List[string]
$st.Add("--- a/docs/STATUS.md")
$st.Add("+++ b/docs/STATUS.md")
$st.Add("@@ -2184,0 +2185,2 @@")
$st.Add("+")
$st.Add("+" + $entry)
[IO.File]::WriteAllText("bench/agent-2026-12-03/p280_all.patch", (($eng + $usg + $st) -join "`n") + "`n")
$all = (($eng + $usg + $st) -join "`n") + "`n"
"CR bytes in patch: " + ([regex]::Matches($all, [char]13)).Count
"patch lines: " + ($all -split "`n").Count
"entry line: " + $entry
