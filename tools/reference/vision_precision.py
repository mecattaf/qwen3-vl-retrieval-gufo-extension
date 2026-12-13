"""Measurement tool (official model code, vision tower only, CPU): HF vision tower: which BF16 roundings cost the vision output its precision. Variants against FP32:
 bf16        : the official BF16 forward
 res32       : BF16 block internals, FP32 residual stream (norms read FP32, round their output to BF16)
 res32_mlp32 : res32 + the vision MLP (fc1, GELU, fc2) in FP32 activations (BF16 weights upcast)
 res32_all32blk : blocks fully FP32 activations (attention too), patch embed and mergers BF16 with FP32 norm input
argv: repo model_dir"""
import json, os, sys
import torch
import torch.nn.functional as F
repo, model_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(repo, "tools", "reference"))
import capture as C
from safetensors import safe_open
from transformers import Qwen3VLConfig
from transformers.models.qwen3_vl import modeling_qwen3_vl as M
torch.set_num_threads(12)
bf = torch.bfloat16
cfg = Qwen3VLConfig.from_pretrained(model_dir)
idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
sd = {}
for shard in sorted(set(v for k, v in idx.items() if k.startswith("model.visual."))):
    with safe_open(os.path.join(model_dir, shard), "pt") as f:
        for k in f.keys():
            if k.startswith("model.visual."):
                sd[k[len("model.visual."):]] = f.get_tensor(k)
def make(dtype):
    vc = cfg.vision_config; vc._attn_implementation = "sdpa"
    m = M.Qwen3VLVisionModel._from_config(vc, torch_dtype=dtype)
    m.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=False)
    return m.eval()
m32, m16 = make(torch.float32), make(bf)
MODE = {"v": "bf16"}
orig_block, orig_merger = M.Qwen3VLVisionBlock.forward, M.Qwen3VLVisionPatchMerger.forward
def ln(x, mod):
    return F.layer_norm(x.float(), (x.shape[-1],), mod.weight.float(), mod.bias.float(), mod.eps)
def mlp32(mlp, x):
    h = F.linear(x.float(), mlp.linear_fc1.weight.float(), mlp.linear_fc1.bias.float())
    h = mlp.act_fn(h)
    return F.linear(h, mlp.linear_fc2.weight.float(), mlp.linear_fc2.bias.float())
def block(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None, **kw):
    v = MODE["v"]
    if v == "bf16" or self.norm1.weight.dtype == torch.float32:
        return orig_block(self, hidden_states, cu_seqlens, rotary_pos_emb=rotary_pos_emb, position_embeddings=position_embeddings, **kw)
    h = hidden_states.float()
    if v == "res32_all32blk":
        a = self.attn.float()(ln(h, self.norm1), cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb, position_embeddings=tuple(p.float() for p in position_embeddings), **kw)
        self.attn.to(bf)
        h = h + a.float()
        return h + mlp32(self.mlp, ln(h, self.norm2))
    h = h + self.attn(ln(h, self.norm1).to(bf), cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb, position_embeddings=position_embeddings, **kw).float()
    n2 = ln(h, self.norm2)
    h = h + (mlp32(self.mlp, n2) if v == "res32_mlp32" else self.mlp(n2.to(bf)).float())
    return h
def merger(self, x):
    if MODE["v"] == "bf16" or self.norm.weight.dtype == torch.float32:
        return orig_merger(self, x)
    x = x.float()
    xx = x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x
    xx = ln(xx, self.norm).to(bf).view(-1, self.hidden_size)
    return self.linear_fc2(self.act_fn(self.linear_fc1(xx)))
M.Qwen3VLVisionBlock.forward, M.Qwen3VLVisionPatchMerger.forward = block, merger
proc = C.load_processor(model_dir, "right"); rope = C.rope_model(model_dir)
def cos(a, b):
    a = a.double().flatten(); b = b.double().flatten(); return float(a @ b / a.norm() / b.norm())
def rowmin(a, b):
    a = a.double(); b = b.double(); return float(((a * b).sum(-1) / a.norm(dim=-1) / b.norm(dim=-1)).min())
seen = set()
variants = ["bf16", "res32", "res32_mlp32", "res32_all32blk"]
print("case                      " + "  ".join(f"{v:>22s}" for v in variants) + "   (output cos / worst row; deep2 cos)")
with torch.inference_mode():
    for tag, e, inputs in C.build_all("embedding", proc, rope, os.path.join(repo, "tests", "fixtures", "cases")):
        if "pixel_values" not in inputs or inputs["pixel_values"] is None or not tag.startswith("i"):
            continue
        pv, g = inputs["pixel_values"], inputs["image_grid_thw"]
        o32, d32 = m32(pv.float(), grid_thw=g)
        cells = []
        for v in variants:
            MODE["v"] = v
            o, d = m16(pv.to(bf), grid_thw=g)
            cells.append(f"{cos(o, o32):.6f}/{rowmin(o, o32):.3f};{cos(d[2], d32[2]):.5f}")
        print(f"{tag:24s} " + "  ".join(f"{c:>22s}" for c in cells), flush=True)
