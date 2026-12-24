# qa35 joint label: dendrite proposal stage 2, the soma-free Neocortex (sha 81f03ddc9; both judges re-run with every check on)

**not supported**: the soma-kept branch-state readout (Q1) was clearly better than the soma-free Neocortex (S2) in SHD -> the soma-free network is not adopted on accuracy; the user decides

G1 input = the G1 = S2 - Q1 status (better -> shown, worse -> reversed, else not shown; MIT-BIH withheld when its verdict, bar A or bar B differs at a rounding corner: the one way a bar enters, Codex BX-07) and the S2 activity check (fail -> withheld). MIT-BIH G1 rounding: stable.

| task | G1 S2 - Q1 verdict (input) | G1 reading | G2 S2 - F reading | G3 S2 - S2q reading | activity S2 / S2q |
|---|---|---|---|---|---|
| MIT-BIH | no clear difference (not shown) | bar only | not shown | not shown | pass / pass |
| SHD | worse (reversed) | reversed | reverse bar only | shown | pass / pass |

G2 and G3 are shown beside the label; they do not change it. SHD comparisons with an adoption bar withheld at the energy rounding (the accuracy verdict stands; from the comparison records): none.

Time + memory (qa35_efficiency.py, official attempt 1 = results/flif-v1-qa35-eff-a1, verified; earlier attempts kept: none; beside the label, not part of it; E1 primary, E2 / E3 supporting):


| comparison | task | train time | train peak | inference time | inference peak | both lower |
|---|---|---|---|---|---|---|
| E1 S2 / S2q | mitbih | lower | similar | lower | similar | - |
| E1 S2 / S2q | shd | similar | similar | similar | similar | - |
| E2 S2 / F | mitbih | lower | similar | lower | higher | - |
| E2 S2 / F | shd | lower | higher | lower | higher | - |
| E3 S2 / Q1 | mitbih | lower | lower | lower | similar | training |
| E3 S2 / Q1 | shd | lower | similar | lower | similar | - |

MIT-BIH weight files: 55 listed after stage 2, all with their hash, = the 55 run-end hashes; the 11 the judge read are among them; the list of lists holds the 3 lists with their hashes; the SHD weight list is checked inside the SHD judge (44 files).
