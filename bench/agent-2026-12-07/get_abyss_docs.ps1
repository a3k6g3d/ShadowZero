$ErrorActionPreference = 'Stop'
$dir = 'J:\ShadowZero\bench\agent-2026-12-07'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$map = @{
  'abyss_manual.md'  = 'https://raw.githubusercontent.com/zephel01/Abyss/main/docs/MANUAL.md'
  'abyss_readme.md'  = 'https://raw.githubusercontent.com/zephel01/Abyss/main/README.md'
  'maya_readme.md'   = 'https://raw.githubusercontent.com/mw00/project-maya/main/README.md'
}
foreach ($k in $map.Keys) {
  $out = Join-Path $dir $k
  Invoke-WebRequest -Uri $map[$k] -Headers @{ 'User-Agent' = 'shadowzero-research' } -UseBasicParsing |
    Select-Object -ExpandProperty Content | Set-Content -Path $out -Encoding utf8
  Write-Output ("$k -> $out " + (Get-Item $out).Length + ' bytes')
}
