Set-Location J:\ShadowZero
try { $r = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8081/health -TimeoutSec 10
      Write-Output ("health " + $r.StatusCode + " " + $r.Content) }
catch { Write-Output ("health FAIL " + $_.Exception.Message) }
try { $e = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8081/v1/engine -TimeoutSec 10
      Write-Output ("engine " + $e.StatusCode + " " + $e.Content) }
catch { Write-Output ("engine FAIL " + $_.Exception.Message) }
