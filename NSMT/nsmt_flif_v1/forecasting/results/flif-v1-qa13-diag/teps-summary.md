# qa13 diagnostics — teps (report only; eval sha f342105ba)

| task | model | dataset | seed | neuron | effective tau (2 / 4 / 8 / 16 + tanh eps) | saturated |
|---|---|---|---|---|---|---|
| ett | teps | ETTh1 | 42 | inner.encoding_neo.emb_lif.neuron | 1.922 / 3.972 / 7.965 / 15.979 | 0 |
| ett | teps | ETTh1 | 42 | inner.time_block.Mem.0.lif.neuron | 2.144 / 3.956 / 7.851 / 15.872 | 0 |
| ett | teps | ETTh1 | 42 | inner.time_block.Mem.1.lif.neuron | 1.954 / 4.007 / 8.015 / 15.937 | 0 |
| ett | teps | ETTh1 | 7 | inner.encoding_neo.emb_lif.neuron | 1.995 / 4.004 / 7.992 / 15.982 | 0 |
| ett | teps | ETTh1 | 7 | inner.time_block.Mem.0.lif.neuron | 2.062 / 4.012 / 7.950 / 15.932 | 0 |
| ett | teps | ETTh1 | 7 | inner.time_block.Mem.1.lif.neuron | 1.983 / 4.026 / 8.008 / 15.945 | 0 |
| ett | teps | ETTh1 | 2026 | inner.encoding_neo.emb_lif.neuron | 1.991 / 4.000 / 7.979 / 15.967 | 0 |
| ett | teps | ETTh1 | 2026 | inner.time_block.Mem.0.lif.neuron | 2.071 / 4.031 / 7.972 / 15.936 | 0 |
| ett | teps | ETTh1 | 2026 | inner.time_block.Mem.1.lif.neuron | 2.008 / 4.021 / 7.955 / 15.940 | 0 |
| ett | teps | ETTh2 | 42 | inner.encoding_neo.emb_lif.neuron | 1.951 / 3.968 / 7.974 / 16.005 | 0 |
| ett | teps | ETTh2 | 42 | inner.time_block.Mem.0.lif.neuron | 1.971 / 3.997 / 7.997 / 15.950 | 0 |
| ett | teps | ETTh2 | 7 | inner.encoding_neo.emb_lif.neuron | 1.969 / 3.988 / 8.006 / 16.008 | 0 |
| ett | teps | ETTh2 | 7 | inner.time_block.Mem.0.lif.neuron | 1.996 / 3.997 / 7.999 / 16.002 | 0 |
| ett | teps | ETTh2 | 2026 | inner.encoding_neo.emb_lif.neuron | 1.975 / 3.986 / 8.001 / 16.016 | 0 |
| ett | teps | ETTh2 | 2026 | inner.time_block.Mem.0.lif.neuron | 1.977 / 3.988 / 7.990 / 16.002 | 0 |
| ett | teps | ETTm1 | 42 | inner.encoding_neo.emb_lif.neuron | 1.453 / 3.250 / 7.422 / 16.004 | 0 |
| ett | teps | ETTm1 | 42 | inner.time_block.Mem.0.lif.neuron | 1.547 / 3.438 / 7.528 / 15.650 | 0 |
| ett | teps | ETTm1 | 42 | inner.time_block.Mem.1.lif.neuron | 2.218 / 3.892 / 7.628 / 15.451 | 0 |
| ett | teps | ETTm1 | 7 | inner.encoding_neo.emb_lif.neuron | 1.517 / 3.464 / 7.743 / 16.105 | 0 |
| ett | teps | ETTm1 | 7 | inner.time_block.Mem.0.lif.neuron | 1.964 / 3.750 / 7.626 / 15.734 | 0 |
| ett | teps | ETTm1 | 7 | inner.time_block.Mem.1.lif.neuron | 1.855 / 3.793 / 7.799 / 15.927 | 0 |
| ett | teps | ETTm1 | 2026 | inner.encoding_neo.emb_lif.neuron | 1.346 / 3.285 / 7.652 / 16.196 | 0 |
| ett | teps | ETTm1 | 2026 | inner.time_block.Mem.0.lif.neuron | 1.879 / 3.580 / 7.533 / 15.608 | 0 |
| ett | teps | ETTm1 | 2026 | inner.time_block.Mem.1.lif.neuron | 2.220 / 3.896 / 7.519 / 15.445 | 0 |
| ett | teps | ETTm2 | 42 | inner.encoding_neo.emb_lif.neuron | 2.041 / 4.075 / 8.020 / 15.974 | 0 |
| ett | teps | ETTm2 | 42 | inner.time_block.Mem.0.lif.neuron | 2.120 / 4.076 / 7.976 / 15.904 | 0 |
| ett | teps | ETTm2 | 42 | inner.time_block.Mem.1.lif.neuron | 2.080 / 4.059 / 8.013 / 15.917 | 0 |
| ett | teps | ETTm2 | 7 | inner.encoding_neo.emb_lif.neuron | 1.996 / 4.037 / 8.052 / 16.009 | 0 |
| ett | teps | ETTm2 | 7 | inner.time_block.Mem.0.lif.neuron | 1.964 / 3.969 / 7.989 / 15.992 | 0 |
| ett | teps | ETTm2 | 7 | inner.time_block.Mem.1.lif.neuron | 2.060 / 4.032 / 8.007 / 15.928 | 0 |
| ett | teps | ETTm2 | 2026 | inner.encoding_neo.emb_lif.neuron | 2.005 / 4.028 / 8.019 / 15.995 | 0 |
| ett | teps | ETTm2 | 2026 | inner.time_block.Mem.0.lif.neuron | 2.003 / 3.992 / 7.993 / 15.988 | 0 |
| ett | teps | ETTm2 | 2026 | inner.time_block.Mem.1.lif.neuron | 2.024 / 4.025 / 8.006 / 15.962 | 0 |
| mit | teps | MITBIH | 42 | encoding_neo.emb_lif.neuron | 2.386 / 3.867 / 7.707 / 15.704 | 0 |
| mit | teps | MITBIH | 42 | time_block.Mem.0.lif.neuron | 2.449 / 3.811 / 7.286 / 15.180 | 0 |
| mit | teps | MITBIH | 42 | time_block.Mem.1.lif.neuron | 2.820 / 4.881 / 8.107 / 15.067 | 1 |
| mit | teps | MITBIH | 7 | encoding_neo.emb_lif.neuron | 2.362 / 3.843 / 7.879 / 16.056 | 0 |
| mit | teps | MITBIH | 7 | time_block.Mem.0.lif.neuron | 2.130 / 3.715 / 7.553 / 15.479 | 0 |
| mit | teps | MITBIH | 7 | time_block.Mem.1.lif.neuron | 2.714 / 4.799 / 8.531 / 15.136 | 0 |
| mit | teps | MITBIH | 2026 | encoding_neo.emb_lif.neuron | 2.398 / 3.788 / 7.718 / 15.797 | 0 |
| mit | teps | MITBIH | 2026 | time_block.Mem.0.lif.neuron | 2.169 / 3.488 / 7.291 / 15.238 | 0 |
| mit | teps | MITBIH | 2026 | time_block.Mem.1.lif.neuron | 2.724 / 4.837 / 8.128 / 15.122 | 0 |

saturated branches (|tanh eps| > 0.9): 1 of 168 teps branches; max |eps| over all: 1.6809; tauh rows carry 2 / 4 / 8 / 16 without eps (checked).
