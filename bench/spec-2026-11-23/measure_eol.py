import subprocess

def count(b):
    return b.count(b'\r'), b.count(b'\n')

head = subprocess.run(['git', 'cat-file', 'blob', 'HEAD:docs/STATUS.md'],
                      capture_output=True, cwd=r'J:\ShadowZero').stdout
work = open(r'J:\ShadowZero\docs\STATUS.md', 'rb').read()
hr, hl = count(head)
wr, wl = count(work)
print(f"HEAD  STATUS.md: bytes={len(head)} CR={hr} LF={hl}  -> {'CRLF' if hr==hl else 'LF' if hr==0 else 'mixed'}")
print(f"WORK  STATUS.md: bytes={len(work)} CR={wr} LF={wl}  -> {'CRLF' if wr==wl else 'LF' if wr==0 else 'mixed'}")
