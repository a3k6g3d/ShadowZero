import json, os, math, random
from collections import Counter

d = r'J:\Models\Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18'
cfg = json.load(open(os.path.join(d, 'config.json'), encoding='utf-8'))

# find the ple/ngram config wherever it lives (top level or nested)
def find_keys(obj, path=''):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = path + '.' + k if path else k
            if any(s in k.lower() for s in ('ple', 'ngram', 'multiplier', 'head_vocab', 'head_offset', 'per_layer')):
                out[p] = v
            if isinstance(v, dict) and k not in ('ple_config',):
                out.update(find_keys(v, p))
            if k in ('text_config', 'ple_config') and isinstance(v, dict):
                out.update(find_keys(v, p))
    return out

found = find_keys(cfg)
for k, v in sorted(found.items()):
    s = str(v)
    if len(s) > 200: s = s[:200] + '...'
    print(k, '=', s)
