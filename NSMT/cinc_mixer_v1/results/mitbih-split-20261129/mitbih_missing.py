# 2026-11-29 exp/f-lif-pop-v3 (no training): row-level match of the Kaggle MIT-BIH files (Kachuee 2018) with the 70/30 files used by the NSMT code and by us.
import collections
import numpy as np, pandas as pd
K = '/home/yschoi/snn/bin_classification/MIT_BIH_ECG/'; O = '/home/yschoi/CLS_spiking_transformer/data/'
kt = pd.read_csv(K + 'mitbih_train.csv', header=None).values; ke = pd.read_csv(K + 'mitbih_test.csv', header=None).values
o = np.vstack([pd.read_csv(O + f, header=None).values for f in ('5class_mitbih_train_7_187.csv', '5class_mitbih_test_3_187.csv')])
oc = collections.Counter(np.round(r, 5).tobytes() for r in o)
for n, a in (('kaggle train', kt), ('kaggle test', ke)):
    miss = [i for i, r in enumerate(a) if np.round(r, 5).tobytes() not in oc]
    print(n, 'rows missing from ours:', miss, '(of', len(a), ')')
