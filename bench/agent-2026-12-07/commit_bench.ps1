Set-Location J:\ShadowZero
git add bench/agent-2026-12-03 bench/agent-2026-12-07
$msg = @'
bench: agent 2026-12-03 and 2026-12-07 harnesses and records - route capture (route_capture_308.ps1, route_light_client.py), STATUS 276-309 entries and staging patches, ple/PLE bench harnesses, VTIME and host-delay scripts, psparse; regenerable blobs deleted, old_remote.apk moved to outputs
'@
cmd /c 'git commit -m "bench: agent 2026-12-03/07 harnesses and records - route capture, STATUS 276-309 entries and staging patches, ple harnesses, VTIME/host-delay scripts; regenerable blobs deleted"'
'--- staged/committed check ---'
git status --porcelain bench/
git log --oneline -2
'--- counts ---'
git diff --cached --stat HEAD~1 HEAD | Select-Object -Last 1
