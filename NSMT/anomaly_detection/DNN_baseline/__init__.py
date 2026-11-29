"""TSLib DNN baselines (ETSformer, PatchTST, Informer, Autoformer, FEDformer) as reconstruction anomaly detectors, trained and
evaluated by the cinc_mixer_v1 AD pipeline (train_ad.py --dnn <name>; 2026-11-29, exp/f-lif-pop-v3; README.md).

DNNReconstructor(name, ds, n_channels) holds the unchanged TSLib Model(configs) and calls it the way TSLib's
exp_anomaly_detection does: model(x, None, None, None) -> reconstruction [B, L, C]. No normalisation is added outside the model:
each model keeps its own (PatchTST normalises the window inside its anomaly_detection; the other four do not), as in TSLib.
"""
import torch.nn as nn

from .settings import TSLIB_COMMIT, TSLIB_REPO, MODEL_NAMES, DATASETS, configs, source, check_training
from .models import ETSformer, PatchTST, Informer, Autoformer, FEDformer

MODELS = {'ETSformer': ETSformer, 'PatchTST': PatchTST, 'Informer': Informer, 'Autoformer': Autoformer, 'FEDformer': FEDformer}

__all__ = ['DNNReconstructor', 'MODELS', 'MODEL_NAMES', 'DATASETS', 'TSLIB_COMMIT', 'TSLIB_REPO', 'configs', 'source', 'check_training']


class DNNReconstructor(nn.Module):
    kind = 'dnn'

    def __init__(self, name, ds, n_channels, cfg=None):
        super().__init__()
        cfg = cfg if cfg is not None else configs(name, ds)
        if int(cfg.enc_in) != int(n_channels) or int(cfg.c_out) != int(n_channels):
            raise ValueError(f'{name} {ds}: enc_in / c_out {cfg.enc_in} / {cfg.c_out}, data has {n_channels} channels')
        self.name, self.ds, self.cfg = name, ds, cfg
        self.net = MODELS[name].Model(cfg).float()                    # as TSLib exp_basic: self.model_dict[...].Model(self.args).float()

    def forward(self, x):
        return self.net(x, None, None, None)                           # as TSLib exp_anomaly_detection: self.model(batch_x, None, None, None)
