# STATUS 300 commit (own hunks only: the pure-add STATUS.md staged above; no pathspec).
Set-Location J:\ShadowZero
$msg = "STATUS 300: live 8081 rebuilt onto the hot-tier binaries via tools/rebuild_restart.ps1 detached (task ShadowRebuild, deleted after) - old exe 12/5 20:53 pre-tier, new exe 12/6 19:33:06, build 48.3 s incl other agents' dirty hunks (compiled clean), stop-to-smoke 2 min 18 s, smoke 86.7 tok/s; tier confirmed live by one cold 9,538-tok prompt on 8081: 11,572.2 ms inside 299's tier-ON band (11,119.6/11,765.8) far below tier-OFF (16,013.9/16,250.4), hot file 171,966,464 B already primed, no env needed; output hash now db0a6ef6 (was ce1d5f5e) - expected, the new binary carries other agents' uncommitted decode-path hunks, not a tier error (tier rows are bit-identical reads, 296/298/299 held the hash across tier on/off); one prompt not an A/B pair, perplexity/quality suites not run on this binary"
cmd /c "git commit -m ""$msg"""
if ($LASTEXITCODE -ne 0) { "COMMIT FAILED"; exit 1 }
git log --oneline -1
git show --stat --format= HEAD
"--- status after ---"
git status --porcelain | Where-Object { $_ -match '^(M|A|R|D)' }
