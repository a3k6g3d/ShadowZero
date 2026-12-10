#!/usr/bin/env python3
"""grab.py - fetch pages web_fetch chokes on: PDFs (extract text) and JS-only pages
(render-less HTML scraped with browser headers; JSON payloads; <script> __NEXT_DATA__).

Usage:
  python tools/grab.py URL                     # text of the page (or PDF text)
  python tools/grab.py URL --start N --max M   # page through long text
  python tools/grab.py URL --raw               # raw HTML (no text extraction)
  python tools/grab.py URL --grep PATTERN      # only lines matching a regex
  python tools/grab.py URL --links             # list same-site links (find sub-pages)
  python tools/grab.py URL --pdf               # force PDF parsing
  python tools/grab.py URL --cache             # reuse/refresh target/bench/grab-cache
Exit: prints plain text with [page P of N] markers for PDFs.
Cache: target/bench/grab-cache/<sha1>.<ext>; --cache reuses a cached copy if fresh (<24h).
"""
import sys, os, re, hashlib, argparse, datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import requests
from bs4 import BeautifulSoup

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "target", "bench", "grab-cache")

def cache_path(url, ext):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, hashlib.sha1(url.encode()).hexdigest() + "." + ext)

def fetch(url, use_cache):
    key = cache_path(url, "bin")
    if use_cache and os.path.exists(key):
        age = (datetime.datetime.now() - datetime.datetime.fromtimestamp(os.path.getmtime(key))).total_seconds()
        if age < 24 * 3600:
            return open(key, "rb").read(), "cached"
    r = requests.get(url, headers={
        "User-Agent": UA, "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.google.com/", "Sec-Fetch-Mode": "navigate"},
        timeout=45, allow_redirects=True)
    r.raise_for_status()
    open(key, "wb").write(r.content)
    return r.content, r.headers.get("content-type", "")

def pdf_text(data):
    import io
    from pypdf import PdfReader
    rd = PdfReader(io.BytesIO(data))
    out = []
    for i, p in enumerate(rd.pages):
        try:
            t = p.extract_text() or ""
        except Exception as e:
            t = "[extract failed: %s]" % e
        out.append("[page %d of %d]\n%s" % (i + 1, len(rd.pages), t))
    return "\n".join(out)

def html_text(data):
    soup = BeautifulSoup(data, "lxml")
    for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav"]):
        tag.decompose()
    # JS-only SPA pages: look for embedded JSON payloads
    txt = soup.get_text("\n", strip=True)
    if len(txt) < 2000:
        m = re.search(rb'"__NEXT_DATA__"\s*:\s*(\{.*?\})\s*}</script>', data, re.S)
        if m:
            import json
            def walk(o, depth=0):
                if isinstance(o, dict):
                    for v in o.values(): yield from walk(v, depth + 1)
                elif isinstance(o, list):
                    for v in o: yield from walk(v, depth + 1)
                elif isinstance(o, str) and len(o) > 40:
                    yield o
            try:
                j = json.loads(m.group(1))
                txt += "\n" + "\n".join(walk(j))
            except Exception:
                pass
    return txt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max", dest="max_chars", type=int, default=12000)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--grep", default=None)
    ap.add_argument("--links", action="store_true")
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--cache", action="store_true")
    a = ap.parse_args()

    data, ctype = fetch(a.url, a.cache)
    is_pdf = a.pdf or data[:5] == b"%PDF-" or "pdf" in ctype.lower()
    if is_pdf:
        text = pdf_text(data)
    elif a.raw:
        text = data.decode("utf-8", "replace")
    else:
        text = html_text(data)

    if a.links:
        soup = BeautifulSoup(data, "lxml")
        base = re.match(r"(https?://[^/]+)", a.url).group(1)
        seen = set()
        for h in soup.find_all("a", href=True):
            href = h["href"]
            if href.startswith("/"): href = base + href
            if (href.startswith("http") and base in href and href not in seen
                    and not re.search(r"\.(png|jpg|svg|ico|zip|mp4)$", href)):
                seen.add(href)
                print(href)
        return

    if a.grep:
        pat = re.compile(a.grep, re.I)
        text = "\n".join(l for l in text.splitlines() if pat.search(l))
    total = len(text)
    print("[total %d chars, %s, %s]" % (total, ctype or "pdf", "cache" if ctype == "cached" else "live"))
    print(text[a.start:a.start + a.max_chars])

if __name__ == "__main__":
    main()
