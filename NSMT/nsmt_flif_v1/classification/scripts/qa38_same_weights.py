"""MODI 2026-12-28 (qa38 / E40): are the final weights of a reproduction run those of the stored run, bit by bit?
usage: <env python> -I -B scripts/qa38_same_weights.py <run folder> <stored run folder> <stored weights sha256> <out.json>"""
import hashlib
import json
import os
import sys

import torch

a, b, s, out = sys.argv[1:5]
pa, pb = (os.path.join(x, 'model_state', 'best+model.pt') for x in (a, b))
h = hashlib.sha256(open(pb, 'rb').read()).hexdigest()
if h != s:
    raise SystemExit(f'the stored weights changed: {h}')
x, y = torch.load(pa, map_location='cpu'), torch.load(pb, map_location='cpu')
diff = [k for k in y if k not in x or x[k].dtype != y[k].dtype or not torch.equal(x[k], y[k])] + [k for k in x if k not in y]
json.dump(dict(equal=not diff and list(x) == list(y), n=len(y), different=diff, run=a, stored=b, same_file=hashlib.sha256(open(pa, 'rb').read()).hexdigest() == h),
          open(out + '.tmp', 'w'), indent=1)
os.replace(out + '.tmp', out)
print('equal' if not diff else f'{len(diff)} tensors differ')
