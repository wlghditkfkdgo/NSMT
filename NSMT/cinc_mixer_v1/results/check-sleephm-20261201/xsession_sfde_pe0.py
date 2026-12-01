"""xsession_sfde_pe0.py (2026-12-02, exp/f-lif-pop-v3; PROJECT_LOG 21:40 pre-registration §2 "report only"): compare our Sleep-EDF
sfde_pe0 runs (suite flif-v1-sleep-spk, cinc_mixer_v1 code) with the other session's Spikformer(DE) Sleep runs (cond spkall_lif,
exp/nsmt-flif-neo, nsmt_flif_v1 code; read only) fold by fold at lr 0.001 and 0.003, on every result field the two RESULT lines share
(except paths, sha, time). Fails (exit 2) if a run is missing or duplicated; prints the fields that differ.
usage: python xsession_sfde_pe0.py <main-tree nsmt_flif_v1/classification/results> <our flif-v1-sleep-spk/raw.txt>
"""
import sys

OTHER_SUITES = {('0.001', '0'): 'flif-v1-sleep-lr', ('0.003', '0'): 'flif-v1-sleep-lr'}
for f in '1234':
    OTHER_SUITES[('0.001', f)] = 'flif-v1-sleep'
    OTHER_SUITES[('0.003', f)] = 'flif-v1-sleep2'
SKIP_KEYS = {'exp', 'cond', 'arm', 'tag', 'sha', 'time_s', 'dir', 'out'}


def rows(path):
    out = []
    for line in open(path):
        if line.startswith('RESULT '):
            out.append(dict(kv.split('=', 1) for kv in line.split()[1:] if '=' in kv))
    return out


def one(rs, what):
    if len(rs) != 1:
        print(f'FAIL {what}: {len(rs)} rows'); sys.exit(2)
    return rs[0]


other_dir, ours_raw = sys.argv[1], sys.argv[2]
ours = [r for r in rows(ours_raw) if r.get('arm') == 'sfde_pe0']
n_same = n_diff = 0
for lr in ('0.001', '0.003'):
    mf_o, mf_t = [], []
    for f in '01234':
        a = one([r for r in ours if r['lr'] == lr and r['fold'] == f], f'ours lr {lr} fold {f}')
        b = one([r for r in rows(f'{other_dir}/{OTHER_SUITES[(lr, f)]}/raw.txt')
                 if r.get('cond') == 'spkall_lif' and r['lr'] == lr and r['fold'] == f], f'other lr {lr} fold {f}')
        keys = sorted((set(a) & set(b)) - SKIP_KEYS)
        diff = [k for k in keys if a[k] != b[k]]
        if len(keys) < 30:
            print(f'FAIL lr {lr} fold {f}: only {len(keys)} shared fields'); sys.exit(2)
        mf_o.append(float(a['macro_f1'])); mf_t.append(float(b['macro_f1']))
        n_same += not diff; n_diff += bool(diff)
        print(f'lr {lr} fold {f}: {len(keys)} shared fields, differ {len(diff)} {diff[:6]} | macro-F1 ours {a["macro_f1"]} '
              f'other {b["macro_f1"]} | energy {a["syn_energy_uJ"]} / {b["syn_energy_uJ"]} | sha {a["sha"]} / {b["sha"]}')
    print(f'lr {lr}: mean macro-F1 ours {100 * sum(mf_o) / 5:.4f} other {100 * sum(mf_t) / 5:.4f} '
          f'diff {100 * (sum(mf_o) - sum(mf_t)) / 5:+.4f} %p')
print(f'{n_same} / 10 runs identical on every shared field, {n_diff} differ')
