Set-Location J:\ShadowZero
$msg = 'STATUS 298: PLE hot tier survives server exit+restart (identical output hash, hot file 171,966,464 B stable across shutdown); six-turn gather A/B - cold first prompt -14.4% clean pair (13,179.3 vs 15,390.1 ms, 32 GiB tier both arms; -23% noisy mean), warm turns 1-5 flat (+0.1% clean), pred -6.3%; X1 arm and S2 restart confounded by RAM-tier starvation, recorded plainly; needle 8/8 both arms, long_agree ON-vs-OFF 0.464 1-of-8 identical = same scale as 89/112/140 fast-mode comparisons (different, not shown worse); one ON-arm turn3 speculation divergence (pred_n 3, fast-mode draft noise precedent 106/112/140). Default-on flip of 296 stands.'
$msg = "STATUS 298: PLE hot tier survives server exit+restart (identical output hash ce1d5f5e, hot file 171,966,464 B stable across shutdown); six-turn gather A/B - cold first prompt -14.4% clean pair (ON mean 13,179.3 vs X2 15,390.1 ms, 32 GiB tier both arms; -23.0% noisy mean), warm turns 1-5 flat (+0.1% clean pair), pred_ms -6.3%; X1 arm and the S2 restart confounded by RAM-tier starvation (20 GiB / 0 GiB vs 32 GiB), recorded plainly; needle 8/8 both arms; long_agree ON-vs-OFF mean prefix match 0.464, 1 of 8 identical = same scale as 89/112/140 fast-mode cross-comparisons (different, not shown worse); one ON-arm turn3 speculation divergence (082fa562 pred_n 3, fast-mode draft noise precedent 106/112/140). The default-on flip of 296 stands."
cmd /c "git commit -m ""$msg"""
git log -1 --stat --oneline
"--- index ---"
git diff --cached --stat
"clean: " + ((git diff --cached --stat) -eq $null)
