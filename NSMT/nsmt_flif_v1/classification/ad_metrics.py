"""MODI 2026-12-02 (AD batch; user request 12-02 "AD 데이터셋(SwaT 제외)에 대해서 Pop LIF (나)와 pop LIF (나) + aux 모델을 실험해줘"):
anomaly-detection metrics of the NSMT / TSLib protocol.

As NSMT's own test (nsmt_base/anomaly_detection/test.py, the authors' code): the score of a time step is the channel mean of the squared
reconstruction error; the test score vector is the concatenation of the test windows in loader order; the threshold is the
(100 - anomaly_ratio) percentile of the training scores and the test scores together; pred = score > threshold; point adjustment
(`adjustment`, one hit inside a labelled segment marks the whole segment) before precision / recall / F1. NSMT Table 9 reports this
point-adjusted F1. Added (threshold-free, no point adjustment): AUC-PR (average precision) and AUC-ROC, and the raw (unadjusted) F1.
"""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


# ---- verbatim from nsmt_base/anomaly_detection/utils.py (the authors' code; this repository, last changed in commit dd2d4c9ea) ----
def adjustment(gt, pred):
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, 0, -1):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            pred[i] = 1
    return gt, pred
# ---- end of the verbatim block ----


def threshold(train_score, test_score, anomaly_ratio):
    """nsmt_base/anomaly_detection/test.py: np.percentile(concatenate([train_energy, test_energy]), 100 - anomaly_ratio)."""
    return float(np.percentile(np.concatenate([train_score, test_score], axis=0), 100 - anomaly_ratio))


def free_metrics(test_score, labels):
    """threshold-free metrics only (AUC-PR, AUC-ROC); used for the test-time reliance variants."""
    s = np.asarray(test_score, dtype=np.float64)
    gt = np.asarray(labels).astype(int)
    if s.shape != gt.shape or s.ndim != 1:
        raise ValueError(f'scores {s.shape} vs labels {gt.shape}')
    if not np.isfinite(s).all():
        raise ValueError('non-finite test scores')
    if gt.min() < 0 or gt.max() > 1 or gt.sum() == 0 or gt.sum() == gt.size:
        raise ValueError('labels must be 0 / 1 with both classes present')
    return dict(aucpr=float(average_precision_score(gt, s)), aucroc=float(roc_auc_score(gt, s)))


def ad_metrics(train_score, test_score, labels, anomaly_ratio):
    """every metric of one run; scores and labels are 1-D arrays over the concatenated windows."""
    out = free_metrics(test_score, labels)
    s = np.asarray(test_score, dtype=np.float64)
    gt = np.asarray(labels).astype(int)
    tr = np.asarray(train_score, dtype=np.float64)
    if tr.ndim != 1 or not np.isfinite(tr).all():
        raise ValueError('train scores: 1-D and finite')
    thr = threshold(tr, s, anomaly_ratio)
    pred = (s > thr).astype(int)
    rp, rr, rf, _ = precision_recall_fscore_support(gt, pred, average='binary', zero_division=0)
    g2, p2 = adjustment(gt.copy(), pred.copy())
    pp, pr, pf, _ = precision_recall_fscore_support(np.array(g2), np.array(p2), average='binary', zero_division=0)
    out.update(thr=thr, raw_p=float(rp), raw_r=float(rr), raw_f1=float(rf), pa_p=float(pp), pa_r=float(pr), pa_f1=float(pf),
               n_points=int(gt.size), anomaly_frac=float(gt.mean()))
    return out
