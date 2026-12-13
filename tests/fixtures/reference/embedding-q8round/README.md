# embedding-q8round: diagnostic, not a gate

The official model code in float32 on the CPU with the seven linears (q_proj, k_proj, v_proj, o_proj, gate_proj,
up_proj, down_proj) of the 36 text layers rounded through Q8_0 (`tools/reference/capture.py --q8-text-linears`,
rounding by `tools/reference/q8_round.py`, the twin of the engine's at-load quantizer); everything else float32. It
separates the cost of the Q8_0 rounding from any engine error when the device results of `docs/QUALITY.md` are read.
It decides nothing: the gates are G-emb / G-emb-q8r and G-rr / G-rr-q8r.

Status: run once (CPU lane, 24 cases, 574 s, max RSS 34.99 GiB, 2026-12-13); `reference.json`, `embeddings.f32`,
`capture.log`, `compare.txt` (the cosine of each case against `../embedding`, the FP32 reference).

Result: the Q8_0 rounding alone moves the official code to min 0.999005 (m04_scene_text), mean 0.999505 over the 24
cases; text min 0.999542 mean 0.999690; images min 0.999220 mean 0.999406; mixed min 0.999005 mean 0.999150. Read
against the BF16 figures of 0.1.0 (mean 0.999560): the rounding alone uses most of the 0.00005 that G-emb's mean
(0.9995) leaves, so the device result can be expected to fall between G-emb and G-emb-q8r. That is a prediction, not
a result: nothing has run on a device.
