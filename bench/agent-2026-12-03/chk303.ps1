$ErrorActionPreference = "Continue"
Set-Location J:\ShadowZero
"health:"
try { $r = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8081/health -TimeoutSec 10; "  {0} {1}" -f $r.StatusCode, $r.Content } catch { "  ERR $($_.Exception.Message)" }
"`n--- web_fetch via the live tools endpoint, single-file grep check too ---"
$body = '{"name":"grep","arguments":{"pattern":"SHADOWZERO_PLE_HOT","path":"crates/shadowzero-model/src/forward.rs","max_results":5}}'
$g = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8081/v1/tools -ContentType "application/json" -Body $body -TimeoutSec 60
"grep single file output:"
($g | ConvertTo-Json -Depth 6 -Compress).Substring(0, [Math]::Min(600, ($g | ConvertTo-Json -Depth 6 -Compress).Length))
