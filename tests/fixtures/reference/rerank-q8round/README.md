# rerank-q8round: diagnostic, not a gate

The official model code in float32 on the CPU with the seven linears (q_proj, k_proj, v_proj, o_proj, gate_proj,
up_proj, down_proj) of the 36 text layers rounded through Q8_0 (`tools/reference/capture.py --q8-text-linears`,
rounding by `tools/reference/q8_round.py`, the twin of the engine's at-load quantizer); everything else float32. It
separates the cost of the Q8_0 rounding from any engine error when the device results of `docs/QUALITY.md` are read.
It decides nothing: the gates are G-emb / G-emb-q8r and G-rr / G-rr-q8r.

Status: run once (CPU lane, 16 pairs, 166 s, max RSS 35.66 GiB, 2026-12-13); `reference.json`, `capture.log`,
`compare.txt` (score differences against `../rerank`, the FP32 reference).

Result: the Q8_0 rounding alone moves the scores by at most 0.011729 (q1_text_text/d1) and 0.002820 on average, with 0
of 18 ordered pairs in the wrong order. G-rr allows 0.02 and G-rr-q8r 0.04; the BF16 engine of 0.1.0 reached 0.011601.
The device figure for Q8_0 combines the two error sources and is not predicted by this file: nothing has run on a
device.
