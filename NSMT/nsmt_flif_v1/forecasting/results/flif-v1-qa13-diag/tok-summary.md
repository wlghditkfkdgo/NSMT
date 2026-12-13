# qa13 diagnostics — tok (report only; eval sha f342105ba)

Attention additions are sums of float32 counters inside layers.py (Codex F P3: not exact integers above 2^24 per batch); attention µJ = additions x 0.9 pJ (an estimate under that AC cost, on 4096 test beats), not hardware energy.

| condition | tokens | val F1 (%) | syops µJ | attention adds / beat | attention µJ | attn_lif input mean absolute value | attn_lif rate |
|---|---|---|---|---|---|---|---|
| asm | 46 | 89.160 | 25.00 | 570,050 | 0.513 | 0.2744 | 0.0324 |
| b11 | 11 | 91.408 | 7.91 | 33,586 | 0.030 | 0.2932 | 0.0355 |
| e90 | 46 | 90.487 | 24.91 | 384,915 | 0.346 | 0.4604 | 0.0544 |
| lp | 46 | 91.688 | 33.65 | 418,922 | 0.377 | 0.4801 | 0.0605 |
| lpn | 46 | 91.476 | 32.17 | 441,831 | 0.398 | 0.4670 | 0.0662 |
| lpu | 46 | 90.946 | 31.30 | 436,346 | 0.393 | 0.4332 | 0.0557 |
| n11 | 11 | 90.931 | 7.51 | 32,998 | 0.030 | 0.2191 | 0.0262 |
| p8 | 46 | 89.019 | 25.19 | 425,782 | 0.383 | 0.5471 | 0.0568 |
| u11 | 11 | 91.217 | 7.45 | 31,909 | 0.029 | 0.2003 | 0.0215 |
