import os
p = r"J:\ShadowZero\docs\STATUS.md"
b = open(p, "rb").read()
print("size", len(b))
print("last 32 bytes repr:", repr(b[-32:]))
# how many lines, and whether the last line ends with a newline
print("ends_with_newline", b.endswith(b"\n"))
print("crlf_count", b.count(b"\r\n"))
print("lf_only_count", b.count(b"\n") - b.count(b"\r\n"))
# show the last entry's start
tail = b[-260:].decode("utf-8", "replace")
print("tail_text:", tail)
