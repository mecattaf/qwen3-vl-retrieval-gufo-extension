"""Measurement tool (official model code, vision tower only, CPU): After res32 (FP32 residual stream, BF16 block internals): what the input path and the mergers still cost.
 res32             : BF16 patch embedding and position add (rounded), FP32 stream, mergers BF16 after an FP32-input norm
 res32_in32        : res32, but the patch embedding and position add in FP32 (the stream starts unrounded)
 res32_in32_m32    : res32_in32 plus the mergers fully FP32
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
def ln(x, mod):
    return F.layer_norm(x.float(), (x.shape[-1],), mod.weight.float(), mod.bias.float(), mod.eps)
def block(blk, h, cu, pe):
    h = h + blk.attn(ln(h, blk.norm1).to(bf), cu_seqlens=cu, position_embeddings=pe).float()
    return h + blk.mlp(ln(h, blk.norm2).to(bf)).float()
def merger16(mg, x):
    xx = x.view(-1, mg.hidden_size) if mg.use_postshuffle_norm else x
    xx = ln(xx, mg.norm).to(bf).view(-1, mg.hidden_size)
    return mg.linear_fc2(mg.act_fn(mg.linear_fc1(xx))).float()
def forward(pv, g, inp32, m32merge):
    if inp32:
        h = m32.patch_embed(pv.float()) + m32.fast_pos_embed_interpolate(g)
    else:
        h = (m16.patch_embed(pv.to(bf)) + m16.fast_pos_embed_interpolate(g)).float()
    r = m16.rot_pos_emb(g)
    n = h.shape[0]
    r = r.reshape(n, -1); emb = torch.cat((r, r), dim=-1); pe = (emb.cos(), emb.sin())
    cu = F.pad(torch.repeat_interleave(g[:, 1] * g[:, 2], g[:, 0]).cumsum(0, dtype=torch.int32), (1, 0), value=0)
    deep = []
    for i, blk in enumerate(m16.blocks):
        h = block(blk, h, cu, pe)
        if i in m16.deepstack_visual_indexes:
            j = m16.deepstack_visual_indexes.index(i)
            deep.append(m32.deepstack_merger_list[j](h) if m32merge else merger16(m16.deepstack_merger_list[j], h))
    out = m32.merger(h) if m32merge else merger16(m16.merger, h)
    return out, deep
proc = C.load_processor(model_dir, "right"); rope = C.rope_model(model_dir)
def cos(a, b):
    a = a.double().flatten(); b = b.double().flatten(); return float(a @ b / a.norm() / b.norm())
def rowmin(a, b):
    a = a.double(); b = b.double(); return float(((a * b).sum(-1) / a.norm(dim=-1) / b.norm(dim=-1)).min())
variants = [("res32", False, False), ("res32_in32", True, False), ("res32_in32_m32", True, True)]
print("case                      " + "  ".join(f"{v[0]:>22s}" for v in variants) + "   (output cos / worst row; deep2 cos)")
with torch.inference_mode():
    for tag, e, inputs in C.build_all("embedding", proc, rope, os.path.join(repo, "tests", "fixtures", "cases")):
        if "pixel_values" not in inputs or inputs["pixel_values"] is None or not tag.startswith("i"):
            continue
        pv, g = inputs["pixel_values"], inputs["image_grid_thw"]
        o32, d32 = m32(pv.float(), grid_thw=g)
        cells = []
        for _, a, b in variants:
            o, d = forward(pv, g, a, b)
            cells.append(f"{cos(o, o32):.6f}/{rowmin(o, o32):.3f};{cos(d[2], d32[2]):.5f}")
        print(f"{tag:24s} " + "  ".join(f"{c:>22s}" for c in cells), flush=True)
