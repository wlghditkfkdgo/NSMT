# qa35 time + memory (sha 81f03ddc9; registered True: code True, complete True, idle True, protocol True, consistent True)

GPU 0 (GPU-ff4b2f8e-8d5e-9a52-e96f-58dad0cbf5e2); batch per task: mitbih 512; shd 32

| comparison | task | metric | S2 / B per repeat | label |
|---|---|---|---|---|
| E1 S2 / S2q | mitbih | train_step_s | 0.9391 / 0.9414 / 0.9410 | lower |
| E1 S2 / S2q | mitbih | train_peak_bytes | 0.9625 / 0.9625 / 0.9625 | similar |
| E1 S2 / S2q | mitbih | infer_s | 0.9467 / 0.9321 / 0.9318 | lower |
| E1 S2 / S2q | mitbih | infer_peak_bytes | 1.0000 / 1.0000 / 1.0000 | similar |
| E1 S2 / S2q | shd | train_step_s | 0.9738 / 0.9764 / 0.8019 | similar |
| E1 S2 / S2q | shd | train_peak_bytes | 0.9737 / 0.9737 / 0.9737 | similar |
| E1 S2 / S2q | shd | infer_s | 0.9697 / 0.9863 / 0.9767 | similar |
| E1 S2 / S2q | shd | infer_peak_bytes | 1.0000 / 1.0000 / 1.0000 | similar |
| E2 S2 / F | mitbih | train_step_s | 0.7459 / 0.7439 / 0.7455 | lower |
| E2 S2 / F | mitbih | train_peak_bytes | 1.0350 / 1.0350 / 1.0350 | similar |
| E2 S2 / F | mitbih | infer_s | 0.6493 / 0.6351 / 0.6377 | lower |
| E2 S2 / F | mitbih | infer_peak_bytes | 1.3852 / 1.3852 / 1.3852 | higher |
| E2 S2 / F | shd | train_step_s | 0.5339 / 0.5384 / 0.4478 | lower |
| E2 S2 / F | shd | train_peak_bytes | 1.1333 / 1.1333 / 1.1333 | higher |
| E2 S2 / F | shd | infer_s | 0.4434 / 0.4489 / 0.4431 | lower |
| E2 S2 / F | shd | infer_peak_bytes | 1.1713 / 1.1713 / 1.1713 | higher |
| E3 S2 / Q1 | mitbih | train_step_s | 0.7162 / 0.7157 / 0.7161 | lower |
| E3 S2 / Q1 | mitbih | train_peak_bytes | 0.8875 / 0.8875 / 0.8875 | lower |
| E3 S2 / Q1 | mitbih | infer_s | 0.6277 / 0.6153 / 0.6181 | lower |
| E3 S2 / Q1 | mitbih | infer_peak_bytes | 0.9504 / 0.9504 / 0.9504 | similar |
| E3 S2 / Q1 | shd | train_step_s | 0.5073 / 0.5028 / 0.4868 | lower |
| E3 S2 / Q1 | shd | train_peak_bytes | 1.0159 / 1.0159 / 1.0159 | similar |
| E3 S2 / Q1 | shd | infer_s | 0.4251 / 0.4182 / 0.4253 | lower |
| E3 S2 / Q1 | shd | infer_peak_bytes | 0.9690 / 0.9690 / 0.9690 | similar |

Primary: E1 (the query without spikes); supporting: E2, E3. "Time and memory both lower" only where a task and execution kind has both labels lower; no combined label.
