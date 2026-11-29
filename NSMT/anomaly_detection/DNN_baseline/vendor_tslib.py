"""Copy the five TSLib model files (and the layer files they import) into this package (2026-11-29, exp/f-lif-pop-v3; user
11-29: "TSLib DNN 5개를 ... 'DNN baseline' 폴더를 만들고 ... 'model 구현 python 파일만' 별도로 github에서 가져오고 우리 학습 환경에
맞추어 수정한 다음 우리 모델이 학습 및 평가하는 코드로 학습/평가").
Source: https://github.com/thuml/Time-Series-Library at commit 2665a3143dae12d1cbcc31ddd396bbff48773bce (2023-03-31, the last
commit before the TimesNet arXiv version of 2023-04-12 whose Table 15 we cite; also before the 2024-06-03 PatchTST normalisation
change, so it is the code generation of One Fits All Table 27 too). Licence: MIT (LICENSE_TSLib).
The only change: package-internal imports become relative imports of this package (`from layers.X` -> `from ..layers.X`,
`from utils.masking` -> `from ..utils.masking`), because cinc_mixer_v1 has its own top-level layers.py / utils.py. Every other
byte is the original; MANIFEST.json records the md5 of the original and of the copy and every changed line.
usage: python -I vendor_tslib.py <TSLib checkout at the commit>     (refuses another commit; overwrites the copies)
"""
import hashlib
import json
import os
import re
import subprocess
import sys

COMMIT = '2665a3143dae12d1cbcc31ddd396bbff48773bce'
FILES = ['models/Informer.py', 'models/Autoformer.py', 'models/FEDformer.py', 'models/ETSformer.py', 'models/PatchTST.py',
         'layers/Embed.py', 'layers/AutoCorrelation.py', 'layers/Autoformer_EncDec.py', 'layers/SelfAttention_Family.py',
         'layers/Transformer_EncDec.py', 'layers/FourierCorrelation.py', 'layers/MultiWaveletCorrelation.py',
         'layers/ETSformer_EncDec.py', 'utils/masking.py', 'models/__init__.py', 'layers/__init__.py', 'utils/__init__.py']
RULES = [(re.compile(r'^from layers\.'), 'from ..layers.'), (re.compile(r'^from utils\.masking '), 'from ..utils.masking ')]
HERE = os.path.dirname(os.path.abspath(__file__))
md5 = lambda b: hashlib.md5(b).hexdigest()


def main():
    src = os.path.abspath(sys.argv[1])
    head = subprocess.run(['git', '-C', src, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    if head != COMMIT:
        sys.exit(f'STOP: checkout is at {head}, want {COMMIT}')
    dirty = subprocess.run(['git', '-C', src, 'status', '--porcelain', '--'] + FILES + ['LICENSE'], capture_output=True, text=True, check=True).stdout
    if dirty.strip():
        sys.exit(f'STOP: checkout has local changes:\n{dirty}')
    man = dict(repo='https://github.com/thuml/Time-Series-Library', commit=COMMIT, files={})
    for f in FILES + ['LICENSE']:
        raw = open(os.path.join(src, f), 'rb').read()
        lines = raw.decode('utf-8').split('\n')
        changed = []
        for i, l in enumerate(lines):
            for rx, rep in RULES:
                if rx.match(l):
                    new = rx.sub(rep, l, count=1)
                    changed.append(dict(line=i + 1, original=l, copy=new))
                    lines[i] = new
        out = '\n'.join(lines).encode('utf-8')
        dst = os.path.join(HERE, 'LICENSE_TSLib' if f == 'LICENSE' else f)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        open(dst, 'wb').write(out)
        man['files'][f] = dict(copy=os.path.relpath(dst, HERE), md5_original=md5(raw), md5_copy=md5(out), changed=changed)
        print(f'{f}: {len(changed)} import line(s) changed')
    json.dump(man, open(os.path.join(HERE, 'MANIFEST.json'), 'w'), indent=1)
    print(f'{sum(len(v["changed"]) for v in man["files"].values())} lines changed in {len(man["files"])} files; MANIFEST.json written')


if __name__ == '__main__':
    main()
