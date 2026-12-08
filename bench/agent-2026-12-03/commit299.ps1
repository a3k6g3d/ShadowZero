Set-Location J:\ShadowZero
$msg = "STATUS 299: PLE hot tier CLEAN re-run with every 298 confound removed (WaitFreeRam >= 30 GiB before every server, equal 30 GiB RAM tier printed by all six servers): cold first prompt -29.1% (ON mean 11,442.7 vs X mean 16,132.2 ms, every ON sample beating every X sample, no overlap, turn0 hash ce1d5f5e all four arms); survives exit+restart now unconfounded - S2 11,841.3 ms FASTER than S1 13,721.4 (warm OS cache), identical hash, hot file 171,966,464 B stable; warm turns 1-5 flat (+1.7%), pred_ms/turn +3.4% (writer thread); 298's 2x-slow S2 was entirely the starved restart. Flag recorded plainly: turn3 hash 082fa562 pred_n 3 in ON3 only (verified ON0 = 86e1de74 pred_n 1), same single-ON-server branch as 298 ON3 - speculation-path divergence (fast mode inexact, precedent 106/112/140), needle 8/8 unaffected."
cmd /c "git commit -m ""$msg"""
git log -1 --stat --oneline
"--- index ---"
git diff --cached --stat
"clean: " + ((git diff --cached --stat) -eq $null)
