# STATUS 311 step 2: run tools\cache_sim.py offline on the heavy route log (no GPU, no parking)
$ErrorActionPreference = 'Continue'
$marker = 'J:\ShadowZero\target\bench\cache_sim311-run.log'
function Say($m) { Add-Content -Path $marker -Value ("{0:HH:mm:ss} {1}" -f (Get-Date), $m) }
Say 'cache_sim wrapper start'
Set-Location J:\ShadowZero
Remove-Item 'J:\ShadowZero\target\bench\cache_sim311.txt','J:\ShadowZero\target\bench\cache_sim311.err' -ErrorAction SilentlyContinue
python tools\cache_sim.py target\bench\route311.log.bin target\bench\route311.dump.txt > target\bench\cache_sim311.txt 2> target\bench\cache_sim311.err
Say "cache_sim exit $LASTEXITCODE"
Say 'wrapperdone'
