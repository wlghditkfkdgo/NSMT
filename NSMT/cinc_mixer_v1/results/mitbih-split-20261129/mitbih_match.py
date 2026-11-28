# 2026-11-29 exp/f-lif-pop-v3 (no training): row-level match of the Kaggle MIT-BIH files (Kachuee 2018) with the 70/30 files used by the NSMT code and by us.
import sys, collections
import numpy as np
import pandas as pd
K = '/home/yschoi/snn/bin_classification/MIT_BIH_ECG/'
O = '/home/yschoi/CLS_spiking_transformer/data/'
kt = pd.read_csv(K + 'mitbih_train.csv', header=None).values
ke = pd.read_csv(K + 'mitbih_test.csv', header=None).values
o7 = pd.read_csv(O + '5class_mitbih_train_7_187.csv', header=None).values
o3 = pd.read_csv(O + '5class_mitbih_test_3_187.csv', header=None).values
for n, a in (('kaggle train', kt), ('kaggle test', ke), ('ours 7', o7), ('ours 3', o3)):
    print(n, a.shape, dict(sorted(collections.Counter(a[:, -1].astype(int)).items())))
key = lambda a: [np.round(r, 5).tobytes() for r in a]
K_all = np.vstack([kt, ke]); O_all = np.vstack([o7, o3])
kc = collections.Counter(key(K_all)); oc = collections.Counter(key(O_all))
print('kaggle unique rows', len(kc), 'dupes', sum(v - 1 for v in kc.values()), '| ours unique', len(oc), 'dupes', sum(v - 1 for v in oc.values()))
inter = sum((kc & oc).values()); print('rows in both (multiset)', inter, 'kaggle-only', sum((kc - oc).values()), 'ours-only', sum((oc - kc).values()))
ko = kc - oc
for k in list(ko)[:3]:
    r = np.frombuffer(k, dtype=np.float64); print('kaggle-only row label', r[-1], 'first values', r[:4])
# where do our 7/3 rows come from (kaggle train or test)?
kt_c = collections.Counter(key(kt)); ke_c = collections.Counter(key(ke))
for n, a in (('ours 7', o7), ('ours 3', o3)):
    ks = key(a); print(n, 'from kaggle train', sum(1 for k in ks if k in kt_c), 'from kaggle test', sum(1 for k in ks if k in ke_c and k not in kt_c))
