# STATUS 303 probe v2: curl --config files (no shell quoting), three profiles
# against the sites that blocked plain curl (reddit .json, nytimes, discogs).
$ErrorActionPreference = "Continue"
$tmp = "J:\ShadowZero\target\bench\probe2"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

# Profile A = exactly what our webtools http_get sends today.
Set-Content -Path "$tmp\A.cfg" -Encoding ascii -Value @(
  'url = "URLPLACE"',
  '-sSL',
  '--max-time 25',
  '--compressed',
  '-A "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"',
  '-H "Accept-Language: en"',
  '-w "\nCODE=%{http_code}\n"'
)

# Profile B = full Chrome header set, HTTP/2, cookie jar (two-step so cookies
# from the first hit are replayed on the second).
Set-Content -Path "$tmp\B.cfg" -Encoding ascii -Value @(
  'url = "URLPLACE"',
  '-sSL',
  '--max-time 25',
  '--compressed',
  '-c "COOPLACE"',
  '-b "COOPLACE"',
  '-A "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"',
  '-H "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8"',
  '-H "Accept-Language: en-US,en;q=0.9"',
  '-H "Accept-Encoding: gzip, deflate, br, zstd"',
  '-H "sec-ch-ua: \"Chromium\";v=\"131\", \"Not_A Brand\";v=\"24\", \"Google Chrome\";v=\"131\""',
  '-H "sec-ch-ua-mobile: ?0"',
  '-H "sec-ch-ua-platform: \"Windows\""',
  '-H "sec-fetch-dest: document"',
  '-H "sec-fetch-mode: navigate"',
  '-H "sec-fetch-site: none"',
  '-H "sec-fetch-user: ?1"',
  '-H "upgrade-insecure-requests: 1"',
  '-w "\nCODE=%{http_code}\nSIZE=%{size_download}\n"'
)

# Profile C = profile B minus sec-ch-ua / sec-fetch (test which headers matter).
(Get-Content "$tmp\B.cfg") | Where-Object { $_ -notmatch 'sec-' } |
  Set-Content -Path "$tmp\C.cfg" -Encoding ascii

$urls = @(
  "https://www.reddit.com/r/linux/comments/.json?limit=5",
  "https://old.reddit.com/r/linux/comments/.json?limit=5",
  "https://www.nytimes.com",
  "https://www.discogs.com/",
  "https://r.jina.ai/https://www.nytimes.com",
  "https://r.jina.ai/https://www.reddit.com/r/linux/comments/.json?limit=5"
)

foreach ($prof in "A","B","C") {
  foreach ($u in $urls) {
    $cfg = (Get-Content "$tmp\$prof.cfg") -replace 'URLPLACE', $u -replace 'COOPLACE', "$tmp\$prof-$($u.GetHashCode()).cookies"
    $cfgfile = "$tmp\run.cfg"
    Set-Content -Path $cfgfile -Value $cfg -Encoding ascii
    Write-Output "== profile $prof : $u"
    $out = & curl.exe --config $cfgfile 2>&1 | Out-String
    $code = ($out -split "`n" | Select-String -Pattern 'CODE=(\d+)' | ForEach-Object { $_.Matches[0].Groups[1].Value } | Select-Object -Last 1)
    $size = ($out -split "`n" | Select-String -Pattern 'SIZE=(\d+)' | ForEach-Object { $_.Matches[0].Groups[1].Value } | Select-Object -Last 1)
    $body = ($out -replace '(?s)\nCODE=.*$','')
    $head = if ($body.Length -gt 160) { $body.Substring(0,160) } else { $body }
    Write-Output ("   CODE={0} SIZE={1} BODYHEAD={2}" -f $code, $size, ($head -replace '\s+',' '))
  }
}
Write-Output "probe2done"
