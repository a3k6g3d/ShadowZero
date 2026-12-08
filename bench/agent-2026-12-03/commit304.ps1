# Commit the staged STATUS 304 hunk set (no pathspec), then show the result.
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
$msg = "STATUS 304: phone steering - a send while the PC is writing a reply now interrupts the current step and goes next, exactly like typing on the PC page (ui.rs remote send: merge into interruptPending + abort the step, ack {session, steering}; ChatModel.kt reads the steering ack with its own line; USAGE busy row). node --check on the extracted page script exit 0; cargo build --release -p shadowzero-serve target-dev Finished 46.44 s; NOT measured: no APK built, no device run, not live on 8081 until the next rebuild"
git commit -m $msg | Select-Object -First 4
git log --oneline -1
git status --porcelain | Select-String "^M |^A |^R " | ForEach-Object { "STAGED LEFT: $_" }
git diff --cached --stat
"HEAD now: $(git rev-parse --short HEAD)"
git log -1 --stat --format="" | Select-Object -First 12
