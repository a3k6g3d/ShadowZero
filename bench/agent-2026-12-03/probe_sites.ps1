Set-Location J:\ShadowZero
$UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
$urls = @(
  "https://www.reddit.com/r/linux/comments/",
  "https://old.reddit.com/r/linux/comments/",
  "https://www.reddit.com/r/linux/comments.json?limit=5",
  "https://old.reddit.com/r/linux/comments.json?limit=5",
  "https://r.jina.ai/https://www.reddit.com/r/linux/comments/",
  "https://developer.mozilla.org/en-US/docs/Web/HTTP",
  "https://en.wikipedia.org/wiki/DuckDuckGo",
  "https://raw.githubusercontent.com/ggml-org/llama.master/README.md",
  "https://github.com/ggml-org/llama.master/blob/master/README.md",
  "https://api.github.com/repos/ggml-org/llama.master",
  "https://html.duckduckgo.com/html/?q=cloudflare+bot+blocking",
  "https://www.cloudflare.com",
  "https://www.amazon.com/s?k=rtx+5070",
  "https://www.nytimes.com",
  "https://x.com/rohanpaul_ai",
  "https://nitter.net/rohanpaul_ai",
  "https://www.soundcloud.com",
  "https://www.discogs.com"
)
"curl version line:"
curl.exe --version | Select-Object -First 1
"`nplain curl (our current flags, UA only):"
foreach ($u in $urls) {
  $code = curl.exe -s -o NUL -w "%{http_code}" --max-time 20 --compressed -A $UA -H "Accept-Language: en" -- $u
  "  {0,-6} {1}" -f $code, $u
}
"`nfull browser-ish headers (sec-ch-ua + referer + accept):"
foreach ($u in $urls) {
  $code = curl.exe -s -o NUL -w "%{http_code}" --max-time 20 --compressed -A $UA `
    -H "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8" `
    -H "Accept-Encoding: gzip, deflate, br, zstd" `
    -H "Accept-Language: en-US,en;q=0.9" `
    -H "sec-ch-ua: `"Chromium`";v=`"124`", `"Google Chrome`";v=`"124`", `"Not?A_Brand`";v=`"24`"" `
    -H "sec-ch-ua-mobile: ?0" -H "sec-ch-ua-platform: `"Windows`"" `
    -H "sec-fetch-dest: document" -H "sec-fetch-mode: navigate" -H "sec-fetch-site: none" -H "sec-fetch-user: ?1" `
    -H "upgrade-insecure-requests: 1" -H "Referer: https://duckduckgo.com/" `
    -- $u
  "  {0,-6} {1}" -f $code, $u
}
