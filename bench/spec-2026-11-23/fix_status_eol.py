import subprocess

head = subprocess.run(['git', 'cat-file', 'blob', 'HEAD:docs/STATUS.md'],
                      capture_output=True, cwd=r'J:\ShadowZero').stdout
work = open(r'J:\ShadowZero\docs\STATUS.md', 'rb').read()

head_nocr = head.replace(b'\r', b'')
work_nocr = work.replace(b'\r', b'')

n = 0
lim = min(len(head_nocr), len(work_nocr))
while n < lim and head_nocr[n] == work_nocr[n]:
    n += 1
print("content-only common prefix: %d of head %d / work %d" % (n, len(head_nocr), len(work_nocr)))
print("head_nocr is a prefix of work_nocr: %s" % (n == len(head_nocr)))

suffix = work_nocr[n:]  # my appended entries (214, 215), CRs stripped -> LF
print("suffix bytes: %d; starts %r; 214: %s; 215: %s" % (
    len(suffix), suffix[:30], b'(214)' in suffix, b'(215)' in suffix))

new = head + suffix  # HEAD's exact bytes (its CRs preserved) + my LF entries
open(r'J:\ShadowZero\docs\STATUS.md', 'wb').write(new)
print("wrote STATUS.md %d bytes (was %d); CR=%d LF=%d" % (
    len(new), len(work), new.count(bytes([13])), new.count(bytes([10]))))
