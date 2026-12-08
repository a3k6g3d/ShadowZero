$t = Get-Content 'J:\ShadowZero\bench\agent-2026-12-07\route_capture_308.ps1' -Raw
$e = $null
$null = [System.Management.Automation.PSParser]::Tokenize($t, [ref]$e)
if ($e.Count -gt 0) { $e | ForEach-Object { "ERR L$($_.Token.StartLine): $($_.Message)" } } else { 'PARSE OK' }
