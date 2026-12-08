$ErrorActionPreference = 'Stop'
$dir = 'J:\ShadowZero\bench\agent-2026-12-07'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
foreach ($tag in 'v0.2.27','v0.2.26') {
  $out = Join-Path $dir ("strata_$tag.json")
  Invoke-RestMethod -Uri "https://api.github.com/repos/Niko1221/Strata/releases/tags/$tag" -Headers @{ 'User-Agent' = 'shadowzero-research' } |
    Select-Object -ExpandProperty body |
    Set-Content -Path $out -Encoding utf8
  Write-Output ("$tag body -> $out " + (Get-Item $out).Length + ' bytes')
}
