"""MODI 2026-12-02 (neuron swap, plan 1-snuggly-galaxy.md checks 1 / 2): the DH-SNN code appended to neurons.py is the official code,
byte for byte, and nothing else in neurons.py changed except the declared lines. Fail closed.
  - the clone is at commit 79ab1fb7a5944535f4395ffdc2c5487d343f365c with no local change, and its three files have the recorded sha256
  - every block between '# ---- DH-SNN block: <file> lines a-b ----' markers equals lines a..b of that official file exactly
  - with --before <neurons.py before the change>: the text before the BEGIN marker equals the old file except the one declared
    edit (SelectiveFLIF added to the analog 'pre' readout); no name the appended code defines existed in the old file
usage (classification folder): python check_dh_verbatim.py --repo <clone of eva1801/DH-SNN> [--before <old neurons.py>]
"""
import argparse
import ast
import hashlib
import os
import re
import subprocess
import symtable
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COMMIT = '79ab1fb7a5944535f4395ffdc2c5487d343f365c'
SHA = {'SHD/SNN_layers/spike_neuron.py': '1be2d27f5a67776ed56c813c23058bac05c903c245eed053206574e8738ba1a6',
       'SHD/SNN_layers/spike_dense.py': '4d1c72e046fa03d6ba83f9f0a6b326344963cd5779296c8c9663f999db99cb20',
       'LICENSE': '8125dee452c97468527fb92749731cd7f30b7f1de4be67f07b210783d8efbe4a'}
WANT_BLOCKS = [('SHD/SNN_layers/spike_neuron.py', 1, 117), ('SHD/SNN_layers/spike_dense.py', 5, 5), ('SHD/SNN_layers/spike_dense.py', 47, 158)]
EDIT_OLD = "type(self) in (LIFNeuron, FLIFNeuron) and self.members_fire"
EDIT_NEW = "type(self) in (LIFNeuron, FLIFNeuron, SelectiveFLIF) and self.members_fire"
FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--repo', required=True); ap.add_argument('--before', default=None); a = ap.parse_args(argv)
    head = subprocess.run(['git', '-C', a.repo, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', a.repo, 'status', '--porcelain'], capture_output=True, text=True).stdout.strip()
    ok('clone at the official commit, unchanged', head == COMMIT and not dirty, f'{head[:9]} dirty={bool(dirty)}')
    for rel, h in SHA.items():
        ok(f'sha256 {rel}', hashlib.sha256(open(os.path.join(a.repo, rel), 'rb').read()).hexdigest() == h)
    src = open(os.path.join(HERE, 'neurons.py'), encoding='utf-8').read()
    ok('one BEGIN / END marker', src.count('# BEGIN DH-SNN OFFICIAL CODE') == 1 and src.count('# END DH-SNN OFFICIAL CODE') == 1)
    tail = src[src.index('# BEGIN DH-SNN OFFICIAL CODE'):src.index('# END DH-SNN OFFICIAL CODE')]
    lines = tail.split('\n')
    marks = [(i, m) for i, l in enumerate(lines) for m in [re.match(r'^# ---- DH-SNN block: (\S+) lines (\d+)-(\d+) ----$', l)] if m]
    got = [(m.group(1), int(m.group(2)), int(m.group(3))) for _, m in marks]
    ok('blocks as declared', got == WANT_BLOCKS, str(got))
    for k, (i, m) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(lines) - 1     # the END marker line follows the last block
        body = lines[i + 1:end]
        rel, b0, b1 = got[k]
        off = open(os.path.join(a.repo, rel), 'rb').read().decode('utf-8').split('\n')[b0 - 1:b1]
        ok(f'block {rel} {b0}-{b1} byte-identical', body == off, f'{len(body)} vs {len(off)} lines')
    if a.before:
        old = open(a.before, encoding='utf-8').read()
        sep = '\n\n# ' + '=' * 118                    # the appender adds '\n\n# ===...' after the old text (which ends in '\n')
        pre = src[:src.index(sep)] if sep in src else None
        ok('text before the appended block = old file + the declared edit only', pre is not None and old.count(EDIT_OLD) == 1 and
           re.sub(r'\n        # MODI 2026-12-02 \(neuron swap, memory\+f-LIF\)[^\n]*', '', pre).replace(EDIT_NEW, EDIT_OLD) == old)
        # every name the old file binds or reads at module level, or reads as a global inside a function / class (symtable:
        # implicit globals); local variables of the same spelling (e.g. F in 'F, s = n.rhs(...)') are not affected
        def global_names(st):
            out = set(st.get_identifiers()) if st.get_type() == 'module' else {x.get_name() for x in st.get_symbols() if x.is_global()}
            for ch in st.get_children():
                out |= global_names(ch)
            return out
        names_old = global_names(symtable.symtable(old, 'neurons.py', 'exec'))
        appended = ast.parse(src[src.index('# BEGIN DH-SNN OFFICIAL CODE'):])
        defined = {t.id for n in appended.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)} | \
                  {n.name for n in appended.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))} | \
                  {(al.asname or al.name).split('.')[0] for n in appended.body if isinstance(n, (ast.Import, ast.ImportFrom)) for al in n.names}
        clash = sorted(defined & names_old - {'torch', 'nn', 'math'})
        ok('no name of the appended code is used in the old file (torch / nn / math are the same modules)', not clash, str(clash))
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
