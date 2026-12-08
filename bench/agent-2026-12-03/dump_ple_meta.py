import json, struct, os
d = r'J:\Models\Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18'
# find the safetensors with the ngram table header (metadata has ple keys)
for f in sorted(os.listdir(d)):
    if f.endswith('.safetensors'):
        p = os.path.join(d, f)
        with open(p, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        meta = hdr.get('__metadata__', {})
        if any('ngram' in k or 'head_offsets' in k or 'ple' in k for k in meta):
            print('FILE', f, 'meta keys:', sorted(meta.keys()))
            for k in sorted(meta.keys()):
                if 'ngram' in k or 'head' in k or 'ple' in k or 'multiplier' in k or 'vocab' in k:
                    v = meta[k]
                    if len(str(v)) > 300: v = str(v)[:300] + '...'
                    print(' ', k, '=', v)
            break
