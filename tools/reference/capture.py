#!/usr/bin/env python3
"""FP32 CPU reference capture for Qwen3-VL-Embedding-8B and Qwen3-VL-Reranker-8B.

Builds every input exactly as the official scripts (scripts/qwen3_vl_embedding.py and
scripts/qwen3_vl_reranker.py of the model repositories) do, without qwen_vl_utils:

  * conversation layout, the instruction punctuation rule (embedding), the NULL rule,
  * processor.apply_chat_template(add_generation_prompt=True),
  * images: convert to RGB (alpha composited over white), smart_resize (factor 32,
    min_pixels 4096, max_pixels 1800*32*32 embedding / 1280*32*32 rerank) imported from
    transformers, PIL resize((w, h)) with Pillow's default filter, then
    Qwen3VLProcessor(..., do_resize=False).

Modes:
  embedding   Qwen3VLModel, last-token hidden state after the final norm, L2-normalised.
  rerank      Qwen3VLForConditionalGeneration, score = sigmoid((W[9693]-W[2152]) . h_last).
  --dry       builds all inputs with only the small files (config, tokenizer, templates):
              prints token counts and grids, checks internal consistency, loads no weights.

Run with the transformers 4.57.1 environment, python -I, e.g. (on <build-host>):
  python -I tools/reference/capture.py embedding --model <weights dir> --out tests/fixtures/reference/embedding

Outputs (--out): reference.json, embeddings.f32 (embedding only, N x 4096 float32 little endian),
taps_summary.json; the tap tensors themselves go to --taps-dir (not committed).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_CASES = os.path.join(REPO, "tests", "fixtures", "cases")

IMAGE_FACTOR = 32
MIN_PIXELS = 4 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_PIXELS = {"embedding": 1800 * IMAGE_FACTOR * IMAGE_FACTOR, "rerank": 1280 * IMAGE_FACTOR * IMAGE_FACTOR}
MAX_LENGTH = 8192
EMB_DEFAULT_INSTRUCTION = "Represent the user's input."
RR_DEFAULT_INSTRUCTION = "Given a search query, retrieve relevant candidates that answer the query."
RR_SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
             'Note that the answer can only be "yes" or "no".')
YES_ID, NO_ID = 9693, 2152
# Two cases per model get tap dumps: one text, one image.
TAP_CASES = {"embedding": ["t01_cat", "i02_shapes_448x320"], "rerank": ["q1_text_text/d1", "q3_image_text/d1"]}
EMB_DIM = 4096


def sha256(b):
    return hashlib.sha256(b).hexdigest()


# --------------------------------------------------------------------------- inputs

def load_rgb(path):
    """Official rule: RGB; transparent images are composited over white."""
    from PIL import Image
    img = Image.open(path)
    img.load()
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return img.convert("RGB")


def prepare_image(path, max_pixels):
    """Returns (resized PIL image, record)."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    img = load_rgb(path)
    w, h = img.size
    rh, rw = smart_resize(h, w, factor=IMAGE_FACTOR, min_pixels=MIN_PIXELS, max_pixels=max_pixels)
    out = img.resize((rw, rh))
    rec = {"file": os.path.basename(path), "orig": [w, h], "resized": [rw, rh],
           "rgb_sha256": sha256(out.tobytes())}
    return out, rec


def fix_instruction(instruction):
    """Embedding punctuation rule of the official script."""
    if instruction:
        instruction = instruction.strip()
        if instruction and not unicodedata.category(instruction[-1]).startswith("P"):
            instruction = instruction + "."
    return instruction


def parts_to_content(parts, cases_dir, max_pixels, images, records, prefix=None):
    """Official order: [prefix text], image(s) first, then text. Returns content list."""
    content = []
    if prefix is not None:
        content.append({"type": "text", "text": prefix})
    texts = [p["text"] for p in parts if p["type"] == "text"]
    imgs = [p for p in parts if p["type"] == "image"]
    seen_text = False
    for p in parts:  # the scripts always put images before text: refuse other orders
        if p["type"] == "text":
            seen_text = True
        elif seen_text:
            raise ValueError("fixtures must list image parts before text parts (official script order)")
    text = "".join(texts)
    if not text and not imgs:
        content.append({"type": "text", "text": "NULL"})
        return content
    for p in imgs:
        img, rec = prepare_image(os.path.join(cases_dir, p["file"]), max_pixels)
        images.append(img)
        records.append(rec)
        content.append({"type": "image", "image": img})
    if text:
        content.append({"type": "text", "text": text})
    return content


def embedding_conversation(case, cases_dir, default_instruction):
    images, records = [], []
    instruction = fix_instruction(case.get("instruction")) or default_instruction
    content = parts_to_content(case["parts"], cases_dir, MAX_PIXELS["embedding"], images, records)
    conv = [{"role": "system", "content": [{"type": "text", "text": instruction}]},
            {"role": "user", "content": content}]
    return conv, images, records


def rerank_conversation(instruction, query, document, cases_dir):
    images, records = [], []
    mp = MAX_PIXELS["rerank"]
    contents = [{"type": "text", "text": "<Instruct>: " + instruction}]
    contents += parts_to_content(query["parts"], cases_dir, mp, images, records, prefix="<Query>:")
    contents += parts_to_content(document["parts"], cases_dir, mp, images, records, prefix="\n<Document>:")
    conv = [{"role": "system", "content": [{"type": "text", "text": RR_SYSTEM}]},
            {"role": "user", "content": contents}]
    return conv, images, records


def truncate_ids(ids, max_length, special_ids):
    """Official truncation: keep every special token, cut the rest (rerank applies it to all but the last 5)."""
    if len(ids) <= max_length:
        return ids
    special = set(special_ids)
    keep = max_length - sum(1 for t in ids if t in special)
    out, kept = [], 0
    for t in ids:
        if t in special:
            out.append(t)
        elif kept < keep:
            out.append(t)
            kept += 1
    return out


def process(proc, conv, images, mode):
    """Template + processor. Returns (prompt text, BatchFeature with torch tensors, truncated flag)."""
    text = proc.apply_chat_template([conv], add_generation_prompt=True, tokenize=False)
    if mode == "embedding":
        inputs = proc(text=text, images=images or None, truncation=True, max_length=MAX_LENGTH,
                      padding=True, do_resize=False, return_tensors="pt")
        return text[0], inputs, False
    inputs = proc(text=text, images=images or None, truncation=False, padding=False, do_resize=False,
                  return_tensors="pt")
    ids = inputs["input_ids"][0].tolist()
    new = truncate_ids(ids[:-5], MAX_LENGTH, proc.tokenizer.all_special_ids) + ids[-5:]
    truncated = len(new) != len(ids)
    if truncated:
        import torch
        inputs["input_ids"] = torch.tensor([new])
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    return text[0], inputs, truncated


# --------------------------------------------------------------------------- shared helpers

def rope_model(model_dir):
    """A 1-layer meta-device model of the same config, used only for get_rope_index (no weights)."""
    import torch
    from transformers import Qwen3VLConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
    cfg = Qwen3VLConfig.from_pretrained(model_dir)
    cfg.text_config.num_hidden_layers = 1
    cfg.vision_config.depth = 1
    cfg.vision_config.deepstack_visual_indexes = [0]
    with torch.device("meta"):
        return Qwen3VLModel(cfg)


def describe(case_id, kind, text, inputs, records, truncated, rope):
    import numpy as np
    import torch
    ids = inputs["input_ids"][0].tolist()
    entry = {"id": case_id, "kind": kind, "prompt": text, "input_ids": ids, "n_tokens": len(ids),
             "truncated": truncated, "grids": [], "images": records}
    if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
        grid = inputs["image_grid_thw"]
        entry["grids"] = grid.tolist()
        pos, _ = rope.get_rope_index(inputs["input_ids"], grid, None, inputs["attention_mask"])
        entry["positions"] = pos[:, 0, :].tolist()  # [3][L]: t, h, w
        pv = inputs["pixel_values"].to(torch.float32).contiguous()
        entry["pixel_shape"] = list(pv.shape)
        entry["pixel_sha256"] = sha256(pv.numpy().astype("<f4").tobytes())
        entry["pixel_first_row"] = [float(x) for x in pv[0].tolist()]
        pad = sum(1 for t in ids if t == 151655)
        want = sum(int(t * h * w) // 4 for t, h, w in entry["grids"])
        assert pad == want, f"{case_id}: {pad} image tokens, grids say {want}"
    return entry


def summarize_tap(name, t):
    import numpy as np
    a = t.detach().to("cpu").float().contiguous().numpy()
    return {"shape": list(a.shape), "mean": float(a.mean()), "std": float(a.std()),
            "first8": [float(x) for x in a.reshape(-1)[:8]], "sha256": sha256(a.astype("<f4").tobytes())}


class Taps:
    """Forward hooks recording the tensors named in plan section 1.4 (clone at capture time:
    the DeepStack step edits the layer output in place)."""

    def __init__(self, model, out_dir):
        import torch
        self.out_dir, self.data, self.handles = out_dir, {}, []
        v, lm = model.visual, model.language_model
        last = len(v.blocks) - 1

        def rec(name):
            def f(_m, _i, out):
                o = out[0] if isinstance(out, tuple) else out
                self.data[name] = o.detach().clone()
            return f

        # vision.embedding = patch embedding + interpolated position embedding (input of block 0)
        self.handles.append(v.blocks[0].register_forward_pre_hook(
            lambda _m, a, kw: self.data.__setitem__("vision.embedding", (a[0] if a else kw["hidden_states"]).detach().clone()),
            with_kwargs=True))
        self.handles.append(v.patch_embed.register_forward_hook(rec("vision.patch_embed")))
        for n in [i for i in (8, 16, 24, last) if i <= last]:  # output of blocks[n], 0-based
            self.handles.append(v.blocks[n].register_forward_hook(rec(f"vision.block.{n}")))
        self.handles.append(v.merger.register_forward_hook(rec("vision.output")))
        for k, m in enumerate(v.deepstack_merger_list):
            self.handles.append(m.register_forward_hook(rec(f"vision.deep.{k}")))
        self.handles.append(lm.register_forward_pre_hook(
            lambda _m, a, kw: self.data.__setitem__("text.embedding", kw["inputs_embeds"].detach().clone()),
            with_kwargs=True))
        for n in (0, 1, 2, 17, 35):  # output of layers[n] before DeepStack (clone), 0-based
            self.handles.append(lm.layers[n].register_forward_hook(rec(f"text.block.{n}")))
        self.handles.append(lm.norm.register_forward_hook(rec("text.final")))
        orig = lm._deepstack_process
        counter = {"n": 0}

        def wrapped(hidden, mask, emb):
            out = orig(hidden, mask, emb)
            self.data[f"text.block.{counter['n']}.post_deepstack"] = out.detach().clone()
            counter["n"] += 1
            return out
        lm._deepstack_process = wrapped
        self._restore = (lm, orig)

    def dump(self, case_tag):
        d = os.path.join(self.out_dir, case_tag.replace("/", "_"))
        os.makedirs(d, exist_ok=True)
        summary = {}
        for name, t in sorted(self.data.items()):
            a = t.detach().float().contiguous().numpy()
            a.astype("<f4").tofile(os.path.join(d, name + ".f32"))
            summary[name] = summarize_tap(name, t)
        return summary

    def close(self):
        for h in self.handles:
            h.remove()
        lm, orig = self._restore
        lm._deepstack_process = orig



# --------------------------------------------------------------------------- modes

def build_all(mode, proc, rope, cases_dir):
    """Yields (tag, entry, inputs) for every case of the mode."""
    if mode == "embedding":
        spec = json.load(open(os.path.join(cases_dir, "embedding_cases.json")))
        for case in spec["cases"]:
            conv, images, records = embedding_conversation(case, cases_dir, spec["default_instruction"])
            text, inputs, trunc = process(proc, conv, images, mode)
            e = describe(case["id"], "embedding", text, inputs, records, trunc, rope)
            e["tier"] = case["tier"]
            e["instruction"] = fix_instruction(case.get("instruction")) or spec["default_instruction"]
            yield case["id"], e, inputs
    else:
        spec = json.load(open(os.path.join(cases_dir, "rerank_cases.json")))
        for q in spec["queries"]:
            instruction = q.get("instruction") or spec["default_instruction"]
            for d in q["documents"]:
                tag = f"{q['id']}/{d['id']}"
                conv, images, records = rerank_conversation(instruction, q["query"], d, cases_dir)
                text, inputs, trunc = process(proc, conv, images, mode)
                e = describe(tag, "rerank", text, inputs, records, trunc, rope)
                e["tier"] = q["tier"]
                e["query"] = q["id"]
                e["relevant"] = d.get("relevant")
                e["instruction"] = instruction
                yield tag, e, inputs


def check_dry(mode, entries):
    problems = []
    for e in entries:
        for r in e["images"]:
            rw, rh = r["resized"]
            if (e["tier"] == "A") and r["orig"] != r["resized"]:
                problems.append(f"{e['id']}: tier A image {r['file']} was resized {r['orig']} -> {r['resized']}")
            if rw % 32 or rh % 32:
                problems.append(f"{e['id']}: resized size {rw}x{rh} not a multiple of 32")
        if e["n_tokens"] > MAX_LENGTH:
            problems.append(f"{e['id']}: {e['n_tokens']} tokens over {MAX_LENGTH}")
        if mode == "embedding" and e["tier"] == "B" and not any(r["orig"] != r["resized"] for r in e["images"]):
            problems.append(f"{e['id']}: tier B case without a resized image")
    return problems


def load_processor(path, padding_side):
    """Qwen3VLProcessor. Without torchvision (the reference venv on <build-host> has none) the video processor
    cannot load, so the processor is assembled from the slow image processor (same maths with
    do_resize=False) and the tokenizer; videos are not used by any case."""
    from transformers import Qwen3VLProcessor
    try:
        return Qwen3VLProcessor.from_pretrained(path, padding_side=padding_side)
    except ImportError:
        from transformers import AutoTokenizer, Qwen2VLImageProcessor
        from transformers.processing_utils import ProcessorMixin
        ProcessorMixin.check_argument_for_proper_class = lambda self, name, arg: None
        tok = AutoTokenizer.from_pretrained(path, padding_side=padding_side)
        ip = Qwen2VLImageProcessor.from_pretrained(path)
        template = open(os.path.join(path, "chat_template.jinja")).read()
        return Qwen3VLProcessor(image_processor=ip, tokenizer=tok, video_processor=None, chat_template=template)


def run(args):
    import torch
    torch.set_num_threads(args.threads)
    mode = args.mode
    model_dir = args.model or args.processor_dir
    proc = load_processor(args.processor_dir or model_dir, "right" if mode == "embedding" else "left")
    rope = rope_model(args.processor_dir or model_dir)
    only = set(args.only.split(",")) if args.only else None
    t0 = time.time()
    built = [(t, e, i) for t, e, i in build_all(mode, proc, rope, args.cases) if not only or t in only]
    print(f"built {len(built)} {mode} inputs in {time.time() - t0:.1f}s", flush=True)
    for t, e, _ in built:
        g = ",".join(f"{h}x{w}" for _, h, w in e["grids"]) if e["grids"] else "-"
        sizes = ",".join(f"{r['orig'][0]}x{r['orig'][1]}->{r['resized'][0]}x{r['resized'][1]}" for r in e["images"]) or "-"
        print(f"  {t:34s} tier {e['tier']} tokens {e['n_tokens']:5d} grids {g:10s} images {sizes}", flush=True)
    if args.dry:
        problems = check_dry(mode, [e for _, e, _ in built])
        for p in problems:
            print("PROBLEM", p)
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            json.dump({"mode": mode, "dry": True, "cases": [e for _, e, _ in built]},
                      open(os.path.join(args.out, "inputs.dry.json"), "w"))
        print(f"DRY {'FAIL' if problems else 'PASS'}: {len(built)} cases, "
              f"{sum(e['n_tokens'] for _, e, _ in built)} tokens total")
        return 1 if problems else 0
    return capture(args, mode, model_dir, built, proc)


Q8_LINEARS = (("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "o_proj"),
              ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"))


def round_text_linears(model):
    """--q8-text-linears: replace the seven linear weights of each of the 36 text layers with their Q8_0
    round trip (q8_round.py, the twin of the engine's at-load quantizer). The checkpoint is BF16 and was
    widened to float32 on load, so the rounding sees the values the engine sees. Everything else (vision
    tower, embedding table, norms, heads) stays float32."""
    import numpy as np
    import torch
    sys.path.insert(0, HERE)
    from q8_round import q8_0_blocks
    layers = model.language_model.layers
    if len(layers) != 36:
        raise SystemExit(f"--q8-text-linears: expected 36 text layers, found {len(layers)}")
    count = 0
    for i, layer in enumerate(layers):
        for block, name in Q8_LINEARS:
            lin = getattr(getattr(layer, block), name)
            w = lin.weight.data
            if w.dtype != torch.float32 or w.dim() != 2 or w.shape[1] % 32:
                raise SystemExit(f"--q8-text-linears: layer {i} {name}: need a float32 [rows, cols % 32] weight")
            _, deq = q8_0_blocks(w.numpy())
            w.copy_(torch.from_numpy(deq))
            count += 1
    print(f"q8_0 rounded {count} text linears (36 layers x 7)", flush=True)


def capture(args, mode, model_dir, built, proc):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import Qwen3VLForConditionalGeneration
    t0 = time.time()
    # Both checkpoints store tensors as "model.visual.*" / "model.language_model.*" (+ "lm_head.weight" for the
    # reranker). Qwen3VLModel.from_pretrained does not strip that prefix (measured: every weight silently
    # re-initialised), so both modes load Qwen3VLForConditionalGeneration and use its .model, which is the
    # Qwen3VLModel the official embedding script wraps. The embedding checkpoint has no lm_head: that
    # unused head stays random and is dropped.
    full, info = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, torch_dtype=getattr(torch, args.dtype),
                                                                 output_loading_info=True)
    bad = [k for k in info["missing_keys"] if k != "lm_head.weight"]
    if bad or info["unexpected_keys"] or (mode == "rerank" and "lm_head.weight" in info["missing_keys"]):
        raise SystemExit(f"checkpoint did not load cleanly: missing {bad[:5]} unexpected {info['unexpected_keys'][:5]}")
    model = full.model
    head = None
    if mode == "rerank":
        w = full.lm_head.weight.data
        head = (w[YES_ID] - w[NO_ID]).to(torch.float32).clone()
        del w
    full.lm_head = None
    if args.q8_text_linears:
        round_text_linears(model)
    model.eval()
    print(f"loaded {model_dir} in {time.time() - t0:.1f}s", flush=True)
    rev = ""
    try:
        rev = open(os.path.join(model_dir, ".revision")).read().strip()
    except OSError:
        pass
    meta = {"model_id": args.model_id, "revision": args.revision or rev, "torch": torch.__version__,
            "transformers": transformers.__version__, "dtype": args.dtype, "device": "cpu",
            "mode": mode, "image_processor": type(proc.image_processor).__name__, "max_pixels": MAX_PIXELS[mode], "min_pixels": MIN_PIXELS, "max_length": MAX_LENGTH,
            "q8_text_linears": bool(args.q8_text_linears)}
    os.makedirs(args.out, exist_ok=True)
    tap_ids = set(args.tap_cases.split(",")) if args.tap_cases else set(TAP_CASES[mode])
    summaries, vecs, entries = {}, [], []
    with torch.inference_mode():
        for n, (tag, e, inputs) in enumerate(built):
            t1 = time.time()
            taps = Taps(model, args.taps_dir) if tag in tap_ids and args.taps_dir else None
            out = model(**{k: v for k, v in inputs.items()})
            h = out.last_hidden_state[0, -1].to(torch.float32)
            if mode == "embedding":
                v = F.normalize(h, p=2, dim=-1)
                vecs.append(v.numpy().astype("<f4"))
                e["norm"] = float(v.norm())
            else:
                ld = float(torch.dot(head, h))
                e["logit_diff"] = ld
                e["score"] = float(torch.sigmoid(torch.tensor(ld)))
            if taps:
                summaries[tag] = taps.dump(tag)
                taps.close()
            entries.append(e)
            extra = f"score {e['score']:.4f}" if mode == "rerank" else f"norm {e['norm']:.6f}"
            print(f"[{n + 1}/{len(built)}] {tag} tokens {e['n_tokens']} {extra} {time.time() - t1:.1f}s", flush=True)
    result = {"meta": meta, "cases": entries}
    if mode == "embedding":
        mat = np.stack(vecs).astype("<f4")
        mat.tofile(os.path.join(args.out, "embeddings.f32"))
        result["embeddings"] = {"file": "embeddings.f32", "rows": int(mat.shape[0]), "dim": int(mat.shape[1]),
                                "order": [e["id"] for e in entries]}
    result["acceptance"] = acceptance(mode, entries, vecs if mode == "embedding" else None)
    json.dump(result, open(os.path.join(args.out, "reference.json"), "w"))
    if summaries:
        json.dump({"tap_dir": "<taps-dir>", "cases": summaries},
                  open(os.path.join(args.out, "taps_summary.json"), "w"), indent=1)
    print("ACCEPTANCE", json.dumps(result["acceptance"]), flush=True)
    return 0 if result["acceptance"]["pass"] else 2


def acceptance(mode, entries, vecs):
    import numpy as np
    r = {}
    if mode == "embedding":
        mat = np.stack(vecs).astype(np.float64)
        norm_err = float(np.abs(np.linalg.norm(mat, axis=1) - 1).max())
        r["max_norm_error"] = norm_err
        r["unit_norm"] = norm_err < 1e-4
        # same-topic pairs vs unrelated, among the no-instruction text cases
        spec = json.load(open(os.path.join(DEFAULT_CASES, "embedding_cases.json")))
        group = {c["id"]: c.get("group") for c in spec["cases"] if c["instruction"] is None and c["parts"][0]["type"] == "text"}
        idx = {e["id"]: i for i, e in enumerate(entries)}
        ids = [i for i in group if group[i] and i in idx]
        bad, total = [], 0
        for a in ids:
            for b in ids:
                if a >= b or group[a] != group[b]:
                    continue
                same = float(mat[idx[a]] @ mat[idx[b]])
                for c in ids:
                    if group[c] != group[a]:
                        total += 1
                        diff = float(mat[idx[a]] @ mat[idx[c]])
                        if same <= diff:
                            bad.append([a, b, c, same, diff])
        r["topic_checks"] = total
        r["topic_violations"] = bad
        r["topic_ok"] = total > 0 and not bad
        r["pass"] = bool(r["unit_norm"] and r["topic_ok"])
    else:
        sc = [e["score"] for e in entries]
        r["scores_in_open_unit_interval"] = all(0 < s < 1 for s in sc)
        by = {}
        for e in entries:
            by.setdefault(e["query"], []).append(e)
        order = {}
        for q, es in by.items():
            rel = [e["score"] for e in es if e["relevant"]]
            irr = [e["score"] for e in es if not e["relevant"]]
            order[q] = {"min_relevant": min(rel), "max_irrelevant": max(irr), "separated": min(rel) > max(irr)}
        r["per_query"] = order
        r["text_text_ordered"] = order["q1_text_text"]["separated"]
        r["pass"] = bool(r["scores_in_open_unit_interval"] and r["text_text_ordered"])
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["embedding", "rerank"])
    ap.add_argument("--model", help="weights directory (not needed with --dry)")
    ap.add_argument("--processor-dir", help="directory with config, tokenizer and templates (default: --model)")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--cases", default=DEFAULT_CASES)
    ap.add_argument("--out", help="output directory (reference.json etc.)")
    ap.add_argument("--taps-dir", help="where the tap tensors go (outside the repo)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "24")))
    ap.add_argument("--only", help="comma separated case ids (debugging)")
    ap.add_argument("--dry", action="store_true", help="build inputs only, no weights")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32",
                    help="model dtype; the reference is float32, bfloat16 measures the official scripts' default")
    ap.add_argument("--q8-text-linears", action="store_true",
                    help="diagnostic: round q/k/v/o/gate/up/down of the 36 text layers through Q8_0 (q8_round.py); "
                         "float32 otherwise. Needs --dtype float32")
    ap.add_argument("--tap-cases", help="comma separated case ids that get tap dumps (default: the two fixed ones)")
    args = ap.parse_args()
    if not args.dry and not (args.model and args.out):
        ap.error("--model and --out are required without --dry")
    if args.dry and not (args.model or args.processor_dir):
        ap.error("--dry needs --processor-dir (or --model) with the small files")
    if args.q8_text_linears and args.dtype != "float32":
        ap.error("--q8-text-linears needs --dtype float32")
    if args.model_id is None:
        args.model_id = {"embedding": "Qwen/Qwen3-VL-Embedding-8B", "rerank": "Qwen/Qwen3-VL-Reranker-8B"}[args.mode]
    sys.exit(run(args))


if __name__ == "__main__":
    main()
