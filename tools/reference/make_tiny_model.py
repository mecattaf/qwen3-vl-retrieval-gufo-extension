#!/usr/bin/env python3
"""Self-test helper: write a tiny random-weight Qwen3-VL checkpoint (same layer count, DeepStack indexes,
tokenizer, templates and tensor names as the real ones, width 64) so capture.py can be exercised end to end
in seconds, including model loading, taps and the acceptance code. Numbers from it mean nothing.

  python -I tools/reference/make_tiny_model.py --small <dir with config/tokenizer files> --out <dir>
"""
import argparse
import json
import os
import shutil

import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = Qwen3VLConfig.from_pretrained(a.small)
    t, v = cfg.text_config, cfg.vision_config
    t.hidden_size, t.intermediate_size, t.num_attention_heads, t.num_key_value_heads, t.head_dim = 64, 128, 4, 2, 16
    t.rope_scaling = {"mrope_interleaved": True, "mrope_section": [4, 2, 2], "rope_type": "default"}
    v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 64, 128, 4, 64
    torch.manual_seed(0)
    model = Qwen3VLForConditionalGeneration(cfg).to(torch.float32)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    for f in os.listdir(a.small):
        p = os.path.join(a.small, f)
        if f in ("config.json", "index.json", "README.md", "scripts") or f.startswith("model"):
            continue
        if os.path.isfile(p):
            shutil.copy(p, a.out)
    print("tiny model in", a.out)


if __name__ == "__main__":
    main()
