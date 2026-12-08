Set-Location J:\ShadowZero
cmd /c 'git commit -m "STATUS 296: PLE decoded-row hot tier DEFAULT-ON for EXL3 (off-switch SHADOWZERO_PLE_HOT=0); n=8 fresh-server A/B confirms the win -16.1%% (cold first prompt 15,740 -> 13,214 ms, 6 of 8 B samples beat every X, one overlap); decode +9.4%% slower with the tier (writer thread background writes); hot file stable at cap x slot 171,966,464 B; outputs identical hash"' | Out-String
git log --oneline -3 | Out-String
git status --porcelain=v1 | Select-String -NotMatch '^\?\?' | Out-String
