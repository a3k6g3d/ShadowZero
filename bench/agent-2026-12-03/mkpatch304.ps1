# Build the STATUS 304 staging patch: my ui.rs hunk + ChatModel.kt hunk + USAGE row + STATUS entry (all LF, 0 CR).
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
$B = "bench\agent-2026-12-03"

# guards
$s = @(git show HEAD:docs/STATUS.md)
"STATUS HEAD lines: $($s.Count)"
if ($s.Count -lt 2700 -or $s.Count -gt 2736) { throw "STATUS blob lines: $($s.Count)" }
if (($s -join "`n") -match "## 304") { throw "304 already in HEAD" }
if (-not (($s -join "`n") -match "## 303 \(2026-12-07\)")) { throw "303 missing from HEAD" }
$u = @(git show HEAD:docs/USAGE.md)
"USAGE HEAD lines: $($u.Count)"
if ($u.Count -lt 232 -or $u.Count -gt 264) { throw "USAGE blob lines: $($u.Count)" }
if ($u[231] -notlike "- **In the app:*") { throw "USAGE line 232 is not the In-the-app bullet: $($u[231])" }
$i = @(git show HEAD:crates/shadowzero-serve/src/ui.rs)
"ui HEAD lines: $($i.Count)"
if ($i.Count -lt 8200 -or $i.Count -gt 8223) { throw "ui.rs blob lines: $($i.Count)" }
if ($i[7115].TrimStart() -notlike "// busy in the same chat: queued*") { throw "ui.rs line 7116 mismatch: $($i[7115])" }
$c = @(git show HEAD:clients/android/app/src/main/java/com/shadowzero/remote/ChatModel.kt)
if ($c.Count -lt 500 -or $c.Count -gt 540) { throw "ChatModel blob lines: $($c.Count)" }
if ($c[157].TrimStart() -notlike 'if (ack*jsonPrimitive*booleanOrNull == true)') { throw "ChatModel line 158 mismatch: $($c[157])" }
if ($c[158].TrimStart() -notlike '*"The PC is still answering*') { throw "ChatModel line 159 mismatch: $($c[158])" }

# extract my ui.rs hunk (the @@ -7113,12 one) from the 0-CR diff
$du = [IO.File]::ReadAllLines("$B\diff_ui_304b.raw")
$hi = -1
for ($n = 0; $n -lt $du.Count; $n++) { if ($du[$n].StartsWith("@@ -7113,12 ")) { $hi = $n; break } }
if ($hi -lt 0) { throw "my ui.rs hunk not found" }
$he = $hi + 1
while ($du[$he] -notlike "@@ *") { $he++ }
$hunk = $du[$hi..($he - 1)]
"ui hunk lines: $($hunk.Count) (old side: $($hunk | Where-Object { $_ -match '^[- ]' }).Count)"

# ChatModel.kt diff (headers + single hunk), raw LF file
$dc = [IO.File]::ReadAllLines("$B\diff_chatmodel2.raw")

# STATUS entry
$entry = [IO.File]::ReadAllLines("$B\entry304.txt")

$patch = New-Object System.Collections.Generic.List[string]
$patch.Add("diff --git a/docs/STATUS.md b/docs/STATUS.md")
$patch.Add("--- a/docs/STATUS.md")
$patch.Add("+++ b/docs/STATUS.md")
$patch.Add("@@ -$($s.Count),0 +$($s.Count+1),$($entry.Count) @@")
foreach ($e in $entry) { $patch.Add("+$e") }
$patch.Add("diff --git a/docs/USAGE.md b/docs/USAGE.md")
$patch.Add("--- a/docs/USAGE.md")
$patch.Add("+++ b/docs/USAGE.md")
$patch.Add("@@ -232,0 +233,1 @@")
$patch.Add('+- **Busy on the PC:** a message sent while the PC is writing a reply steers it exactly like typing on the PC page does (STATUS 304): the current step stops and the message goes next (the app says "The PC is stopping its current step; your message goes next"); a send while the PC is busy with *another* chat is refused.')
$patch.Add("diff --git a/crates/shadowzero-serve/src/ui.rs b/crates/shadowzero-serve/src/ui.rs")
$patch.Add("--- a/crates/shadowzero-serve/src/ui.rs")
$patch.Add("+++ b/crates/shadowzero-serve/src/ui.rs")
foreach ($h in $hunk) { $patch.Add($h) }
foreach ($d in $dc) { $patch.Add($d) }

$txt = ($patch -join "`n") + "`n"
if ($txt.Contains("`r")) { throw "patch has CR" }
[IO.File]::WriteAllText("$B\patch304.raw", $txt.Replace("`r",""), (New-Object System.Text.UTF8Encoding($false)))
"patch lines: $($patch.Count)"
git apply --cached --unidiff-zero "$B\patch304.raw"
if ($LASTEXITCODE -ne 0) { throw "git apply failed" }
"APPLIED"
git diff --cached --stat
