$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$msg = 'STATUS 315: cold first prompt analysed offline from the copy310 nsys trace - all 3 prompts move the same 32.31 GB H2D and the same kernels, so the 7.3 s gap is not PCIe bytes nor slower kernels; it is host-side waiting on cold sources (7.27 s pre-window with only 22 ms of CUDA API busy); the mitigations already in-tree (slot pre-warm session.rs:4031/4069, idle warmPrompt ui.rs:4771, calibrator guard engine.rs:2082) are recorded, no engine change follows'
git commit -m $msg
if ($LASTEXITCODE -ne 0) { throw "commit failed" }
git log -1 --oneline
git show --stat HEAD | Select-Object -First 12
git status --short
git rev-list --count origin/main..HEAD
