# STATUS 293: pre-touch reader (vLLM's own recipe, docs.vllm.ai/en/latest/features/engram/:
# "for a fast first request, read the PLE shard files once after the server has started").
# Reads the whole ngram file sequentially with plain buffered reads so the bytes land in the
# OS file cache; our default readpool path is buffered too (readpool.rs:40-61), so the first
# cold PLE pass should then hit the cache instead of the NVMe.
import sys, time
import ctypes

path = r"J:\Models\Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18\ngram_embedding.safetensors"
chunk = 16 << 20
args = sys.argv[1:]
if "--tail" in args:  # only the last N GiB (cache cannot hold the whole 24.4 GiB on a small-RAM box)
    n = int(args[args.index("--tail") + 1])
else:
    n = None

def free_gib():
    class MEM(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MEM(); m.dwLength = ctypes.sizeof(MEM)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(m.ullAvailPhys / 2**30, 2)

sz = 0
t0 = time.time()
with open(path, "rb") as f:
    if n:
        import os
        total = os.path.getsize(path)
        f.seek(max(0, total - n * 2**30))
    while True:
        b = f.read(chunk)
        if not b:
            break
        sz += len(b)
        if n and sz >= n * 2**30:
            break
print(f"warm293: read {sz/2**30:.2f} GiB in {time.time()-t0:.1f} s; free RAM now {free_gib()} GiB")
