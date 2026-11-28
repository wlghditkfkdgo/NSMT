# Neocortex readout x accumulation aux: three tasks (adoption bar vs Spikformer(DE), user 11-27)

| model | MIT-BIH | Sleep-EDF | ETT | mean energy × | all three pass | ETT vs SpikF (paper / rerun / SpikF-LIF) |
|---|---|---|---|---|---|---|
| lif spk | +0.11 %p (1.19×) pass | -0.64 %p (1.21×) below | +0.0019 / +0.0012 (1.03×) pass | 1.14 | no | not passed / not passed / not passed |
| lif spk+acc | +0.38 %p (1.21×) pass | +1.38 %p (1.22×) pass | +0.0002 / +0.0004 (1.05×) below | 1.16 | no | not passed / not passed / not passed |
| lif mem | +0.21 %p (2.02×) energy over | -0.58 %p (1.73×) below | +0.0016 / +0.0009 (1.14×) below | 1.63 | no | not passed / not passed / not passed |
| lif mem+acc | +0.17 %p (2.03×) energy over | +0.62 %p (1.73×) energy over | +0.0005 / +0.0003 (1.14×) below | 1.64 | no | not passed / not passed / not passed |
| lif memd | +0.45 %p (1.04×) pass | +1.88 %p (1.05×) pass | -0.0004 / +0.0001 (1.01×) below | 1.03 | no | not passed / not passed / not passed |
| lif memd+acc | +0.09 %p (1.04×) below | +1.34 %p (1.05×) pass | -0.0010 / -0.0002 (1.01×) below | 1.03 | no | not passed / not passed / not passed |
| flif spk | +0.30 %p (1.17×) pass | +0.37 %p (1.19×) pass | +0.0013 / +0.0010 (1.03×) below | 1.13 | no | not passed / not passed / not passed |
| flif spk+acc | +0.14 %p (1.18×) pass | +0.97 %p (1.21×) pass | +0.0015 / +0.0011 (1.05×) pass | 1.14 | yes | not passed / not passed / not passed |
| flif mem | +0.27 %p (2.02×) energy over | +0.01 %p (1.72×) below | +0.0007 / +0.0007 (1.14×) below | 1.63 | no | not passed / not passed / not passed |
| flif mem+acc | +0.29 %p (2.01×) energy over | +1.37 %p (1.73×) energy over | +0.0010 / +0.0010 (1.14×) below | 1.63 | no | not passed / not passed / not passed |
| flif memd | +0.18 %p (1.03×) pass | -0.12 %p (1.05×) below | -0.0022 / -0.0008 (1.01×) below | 1.03 | no | not passed / not passed / not passed |
| flif memd+acc | +0.25 %p (1.03×) pass | +0.48 %p (1.05×) pass | -0.0007 / -0.0002 (1.01×) below | 1.03 | no | not passed / not passed / not passed |
| pop_lif spk | +0.18 %p (1.17×) pass | +0.13 %p (1.15×) pass | +0.0020 / +0.0014 (1.02×) pass | 1.12 | yes | not passed / not passed / not passed |
| pop_lif spk+acc | +0.09 %p (1.19×) below | -0.16 %p (1.20×) below | +0.0019 / +0.0014 (1.04×) pass | 1.14 | no | not passed / not passed / not passed |
| pop_lif mem | +0.14 %p (2.03×) energy over | +0.60 %p (1.73×) energy over | +0.0004 / +0.0007 (1.14×) below | 1.63 | no | not passed / not passed / not passed |
| pop_lif mem+acc | +0.02 %p (2.04×) below | +0.14 %p (1.73×) energy over | +0.0015 / +0.0014 (1.14×) pass | 1.64 | no | not passed / not passed / not passed |
| pop_lif memd | +0.51 %p (1.04×) pass | +0.67 %p (1.04×) pass | +0.0012 / +0.0012 (1.00×) pass | 1.03 | yes | not passed / not passed / not passed |
| pop_lif memd+acc | +0.17 %p (1.04×) pass | +0.28 %p (1.05×) pass | +0.0020 / +0.0015 (1.01×) pass | 1.03 | yes | not passed / not passed / not passed |

**Reading (pre-registered):** candidates (lowest mean energy first): pop_lif memd (1.03×), pop_lif memd+acc (1.03×), pop_lif spk (1.12×), flif spk+acc (1.14×).
