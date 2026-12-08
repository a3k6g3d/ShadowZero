import json, struct, os

d = r'J:\Models\Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18'
p = os.path.join(d, 'ngram_embedding.safetensors')

with open(p, 'rb') as fh:
    n = struct.unpack('<Q', fh.read(8))[0]
    hdr = json.loads(fh.read(n))
    data_start = 8 + n + (8 - ((8 + n) % 8)) % 8

    PFX = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.'

    def read_tensor(name):
        key = PFX + name
        t = hdr.get(key)
        if t is None:
            for L in range(0, 6):
                alt = f'model.language_model.layers.{L}.ple.ple_embedding.ngram_embedding.{name}'
                if alt in hdr:
                    key = alt; t = hdr[alt]; print('  (found under layer', L, ')'); break
        if t is None:
            print('  MISSING', name, '— keys with that suffix:')
            for k in hdr:
                if k.endswith('.' + name): print('    ', k)
            return None, None
        dt = t['dtype']; b, e = t['data_offsets']
        esz = {'I64':8,'U64':8,'I32':4,'U32':4,'I16':2,'U16':2,'F32':4}[dt]
        fmt = {'I64':'<q','U64':'<Q','I32':'<i','U32':'<I','I16':'<h','U16':'<H','F32':'<f'}[dt]
        cnt = (e - b) // esz
        fh.seek(data_start + b)
        raw = fh.read(e - b)
        vals = [struct.unpack(fmt, raw[i*esz:(i+1)*esz])[0] for i in range(cnt)]
        return dt, vals

    for name in ('head_offsets', 'head_vocab_sizes', 'layer_multipliers'):
        dt, vals = read_tensor(name)
        print(name, 'dtype', dt, 'count', len(vals) if vals else 0)
        print('  values:', vals)
