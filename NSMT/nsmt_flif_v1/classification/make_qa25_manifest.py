"""MODI 2026-12-23 (qa25 = X0; Codex plan audit BC P1-3): write the registration manifest qa25_manifest.json of the 24 stored ETT
checkpoints of qint_eval_ett.py, read only: per key (KEYS order) the suite, the sha256 of its RESULT line, the run folder, the paths and
real paths of model_state/checkpoint.pth (best-validation weights) and config.pt with their sha256, and the ETT CSV the config points to
(path, real path, sha256 = summarize_qa21.DATA_SHA). Also the sha256 of the 24 lines 'model dataset horizon seed weight_sha256
config_sha256' + LF in KEYS order (the independent value of Codex BC: 7b838b47...0c05). Nothing is loaded into a model. Refuses to
overwrite an existing manifest. usage (classification folder): python -I -B make_qa25_manifest.py"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qint_eval_ett as E  # noqa: E402


def main():
    if os.path.exists(E.MANIFEST):
        E.stop(f'{E.MANIFEST} exists')
    out = []
    for key in E.KEYS:
        suite, line, d = E.result_row(key)
        ck, cf = E.ckpt_files(d)
        cfg = torch.load(cf, map_location='cpu')
        data = os.path.join(cfg['root_path'], cfg['data_path'])
        if not os.path.isfile(data):
            E.stop(f'{key}: data file {data} missing')
        ent = dict(key=list(key), suite=suite, raw_sha256=E.RAW_SHA256[suite], result_sha256=E.sha_text(line), dir=d['dir'],
                   checkpoint=ck, checkpoint_real=os.path.realpath(ck), weight_sha256=E.QI.file_sha(ck),
                   config=cf, config_real=os.path.realpath(cf), config_sha256=E.QI.file_sha(cf),
                   data=data, data_real=os.path.realpath(data), data_sha256=E.QI.file_sha(data))
        if ent['data_sha256'] != E.DATA_SHA256[cfg['data_path']]:
            E.stop(f'{key}: {data} sha256 {ent["data_sha256"]} != the pinned {E.DATA_SHA256[cfg["data_path"]]}')
        out.append(ent)
    man = dict(note='qa25 registration manifest (make_qa25_manifest.py); read-only hashes of the 24 stored checkpoints, configs and data files',
               concat_sha256=E.concat_sha(out), keys=out)
    if man['concat_sha256'] != E.AUDIT_CONCAT_SHA256:
        E.stop(f'concatenated weight / config hash {man["concat_sha256"]} != Codex BC {E.AUDIT_CONCAT_SHA256}')
    with open(E.MANIFEST, 'x') as fh:
        json.dump(man, fh, indent=1, allow_nan=False)
        fh.write('\n')
    print(f'wrote {E.MANIFEST}: {len(out)} keys, concat sha256 {man["concat_sha256"]} (= Codex BC), file sha256 {E.QI.file_sha(E.MANIFEST)}')


if __name__ == '__main__':
    main()
