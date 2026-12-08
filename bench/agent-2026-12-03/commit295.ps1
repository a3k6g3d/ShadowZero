Set-Location J:\ShadowZero
cmd /c 'git commit -m "STATUS 295: decoded-row hot tier (plehot.rs, opt-in SHADOWZERO_PLE_HOT=1) - persistent OS-cached file of DECODED PLE rows (656-B slots: 16-B header fingerprint+row id, 160 f32), async writer thread, read_rows via the existing ReadPool before any raw shard read; fixed A/B: cold 9538-tok first prompt 17,677 ms hot-OFF vs 12,304 ms hot-ON (-30.4 percent, no overlap, n=4 A-B-B-A); unit test hot_round_trip passes; bench1 loss (+302 percent) was my writer seeking byte offsets 340x out of range (57 GiB sparse file) - fixed, corrupt file deleted"'
"commit exit: $LASTEXITCODE"
cmd /c "git log --oneline -3"
cmd /c "git status --porcelain" | Select-String 'shadowzero-model|STATUS'
cmd /c "git diff --cached --stat"
