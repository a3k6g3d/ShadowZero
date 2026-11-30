# Writes a metadata-only GGUF (every key/value of SRC except split.*, no tensors) for the picture helper's vocab-only load.
# (STATUS 243: models/Qwen3.8-Flash-Next.vocab.gguf is made by this from a Qwen3.8-Flash-Next GGUF shard 1.)
#   python tools/make_vision_vocab_gguf.py SRC.gguf OUT.gguf
import sys
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

src, out = sys.argv[1], sys.argv[2]
r = GGUFReader(src)
arch = r.fields['general.architecture'].contents()
w = GGUFWriter(out, arch)
skipped = []
for name, f in r.fields.items():
    if name.startswith('GGUF.') or name == 'general.architecture':
        continue
    if name.startswith('split.'):
        skipped.append(name)
        continue
    t = f.types[0]
    if t == GGUFValueType.ARRAY:
        sub = f.types[1] if len(f.types) > 1 else GGUFValueType.INT32
        w.add_key_value(name, f.contents(), t, sub_type=sub)
    else:
        w.add_key_value(name, f.contents(), t)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print('arch', arch, 'keys', len(r.fields), 'skipped', skipped)
