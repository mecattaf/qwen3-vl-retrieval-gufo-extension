# embedding-q8round: diagnostic, not a gate

The official model code in float32 on the CPU with the seven linears (q_proj, k_proj, v_proj, o_proj, gate_proj,
up_proj, down_proj) of the 36 text layers rounded through Q8_0 (`tools/reference/capture.py --q8-text-linears`,
rounding by `tools/reference/q8_round.py`, the twin of the engine's at-load quantizer); everything else float32. It
separates the cost of the Q8_0 rounding from any engine error when the device results of `docs/QUALITY.md` are read.
It decides nothing: the gates are G-emb / G-emb-q8r and G-rr / G-rr-q8r.

Status: not run
