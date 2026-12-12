#!/usr/bin/env python3
"""Build text front-end fixtures for qwen3_vl_retrieval (small files only, no weights).

Run (python-tf4: transformers 4.57.1, torch, Pillow), isolated:
  python3 -I make_text_fixtures.py --emb-dir <small files of the embedding repo>
      --rr-dir <small files of the reranker repo> --out tests/fixtures/text

Conversations are built the way scripts/qwen3_vl_embedding.py and
scripts/qwen3_vl_reranker.py build them (parts are kept in the order given),
rendered with apply_chat_template(add_generation_prompt=True), images are
expanded by Qwen3VLProcessor on synthetic PIL images with do_resize=False, and
positions come from Qwen3VLModel.get_rope_index of a tiny-config model.
Prompt formatting and truncation follow Qwen's Apache-2.0 scripts.
"""
import argparse, json, os, sys, unicodedata

import torch
from PIL import Image
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

MAX_LENGTH = 8192
IMAGE_PAD, VISION_START = 151655, 151652
EMB_DEFAULT = "Represent the user's input."
RR_DEFAULT = "Given a search query, retrieve relevant candidates that answer the query."
RR_SYSTEM = ("Judge whether the Document meets the requirements based on the Query and the "
             "Instruct provided. Note that the answer can only be \"yes\" or \"no\".")


def tiny_model():
    cfg = Qwen3VLConfig(
        text_config=dict(vocab_size=151936, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=8, max_position_embeddings=32768,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1],
                                       "mrope_interleaved": True}),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                           in_channels=3, patch_size=16, spatial_merge_size=2,
                           temporal_patch_size=2, out_hidden_size=16,
                           num_position_embeddings=64, deepstack_visual_indexes=[0]),
        image_token_id=IMAGE_PAD, video_token_id=151656, vision_start_token_id=VISION_START,
        vision_end_token_id=151653)
    return Qwen3VLModel(cfg).eval()


def rope_positions(model, ids, grids):
    t = torch.tensor([ids], dtype=torch.long)
    thw = torch.tensor([[1, h, w] for h, w in grids], dtype=torch.long) if grids else None
    pos, _ = model.get_rope_index(t, thw, None, torch.ones_like(t))
    return pos[:, 0, :].t().tolist()  # rows of [t, h, w]


def image_rows_of(ids):
    return [i for i, v in enumerate(ids) if v == IMAGE_PAD]


def make_image(h_patch, w_patch):
    # pixel size = patches * 16; contents are irrelevant for ids
    return Image.new("RGB", (w_patch * 16, h_patch * 16), (120, 40, 200))


def punct_fix(instruction):
    if instruction:
        instruction = instruction.strip()
        if instruction and not unicodedata.category(instruction[-1]).startswith("P"):
            instruction = instruction + "."
    return instruction


def emb_conversation(parts, instruction):
    instruction = punct_fix(instruction)
    content = []
    conv = [{"role": "system", "content": [{"type": "text", "text": instruction or EMB_DEFAULT}]},
            {"role": "user", "content": content}]
    imgs = [p for p in parts if "image" in p]
    texts = [p for p in parts if p.get("text")]
    if not imgs and not texts:
        content.append({"type": "text", "text": "NULL"})
        return conv, []
    pil = []
    for p in parts:
        if "image" in p:
            im = make_image(*p["image"])
            pil.append(im)
            content.append({"type": "image", "image": im})
        elif p.get("text"):
            content.append({"type": "text", "text": p["text"]})
    return conv, pil


def rr_side(parts, prefix):
    content = [{"type": "text", "text": prefix}]
    pil = []
    if not any("image" in p or p.get("text") for p in parts):
        content.append({"type": "text", "text": "NULL"})
        return content, pil
    for p in parts:
        if "image" in p:
            im = make_image(*p["image"])
            pil.append(im)
            content.append({"type": "image", "image": im})
        elif p.get("text"):
            content.append({"type": "text", "text": p["text"]})
    return content, pil


def rr_conversation(instruction, qparts, dparts):
    instruct = instruction if instruction is not None else RR_DEFAULT
    contents = [{"type": "text", "text": "<Instruct>: " + instruct}]
    qc, qi = rr_side(qparts, "<Query>:")
    dc, di = rr_side(dparts, "\n<Document>:")
    contents += qc + dc
    conv = [{"role": "system", "content": [{"type": "text", "text": RR_SYSTEM}]},
            {"role": "user", "content": contents}]
    return conv, qi + di


def grids_of(parts_lists):
    return [tuple(p["image"]) for ps in parts_lists for p in ps if "image" in p]


def truncate_ids(token_ids, max_length, special):
    # verbatim logic of truncate_tokens_optimized / _truncate_tokens in the scripts
    if len(token_ids) <= max_length:
        return token_ids
    num_special = sum(1 for t in token_ids if t in special)
    keep = max_length - num_special
    out, kept = [], 0
    for t in token_ids:
        if t in special:
            out.append(t)
        elif kept < keep:
            out.append(t)
            kept += 1
    return out


def long_text(tok, target):
    words = ("The quick brown fox jumps over the lazy dog near the river bank while "
             "numbers like 12345 and symbols such as @#% appear, 日本語の文章も混ざる. ")
    s = words
    while len(tok(s, add_special_tokens=False)["input_ids"]) < target:
        s += words
    return s


def load_processor(path, side):
    """Qwen3VLProcessor without the video processor (torchvision is absent here;
    images only). The image processor and tokenizer are the checkpoint's own."""
    from transformers import AutoTokenizer
    from transformers.video_processing_utils import BaseVideoProcessor
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    tok = AutoTokenizer.from_pretrained(path, padding_side=side)
    imgp = Qwen2VLImageProcessor.from_pretrained(path)
    with open(os.path.join(path, "chat_template.jinja")) as f:
        tmpl = f.read()
    class ImagesOnlyProcessor(Qwen3VLProcessor):
        def check_argument_for_proper_class(self, argument_name, argument):
            pass
    return ImagesOnlyProcessor(image_processor=imgp, tokenizer=tok,
                               video_processor=BaseVideoProcessor(), chat_template=tmpl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--rr-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    model = tiny_model()
    emb_proc = load_processor(a.emb_dir, "right")
    rr_proc = load_processor(a.rr_dir, "left")
    tok = emb_proc.tokenizer
    special = sorted(set(rr_proc.tokenizer.all_special_ids))
    assert special == sorted(set(tok.all_special_ids))

    def render(proc, conv, pil, **kw):
        text = proc.apply_chat_template([conv], add_generation_prompt=True, tokenize=False)
        if isinstance(text, list):
            text = text[0]
        inputs = proc(text=text, images=pil or None, padding=False, do_resize=False, **kw)
        return text, inputs["input_ids"][0], inputs.get("image_grid_thw")

    T = lambda s: {"text": s}
    I = lambda h, w: {"image": [h, w]}
    big = long_text(tok, 9000)
    mid = long_text(tok, 8100)
    # trim text so that image tokens straddle the 8192 limit
    ids_mid = tok(mid, add_special_tokens=False)["input_ids"]
    near_end = tok.decode(ids_mid[:8100 - 0])

    emb_cases = [
        ("ascii_default", None, [T("A man is eating pasta.")]),
        ("ascii_short", None, [T("hi")]),
        ("ascii_custom_period", "Retrieve images or text relevant to the user's query.", [T("sunset over the sea")]),
        ("custom_no_punct", "Find similar documents", [T("sunset over the sea")]),
        ("custom_question", "What matches this?", [T("a red bicycle")]),
        ("custom_spaces", "   Retrieve relevant items   ", [T("a red bicycle")]),
        ("custom_cjk_punct", "检索相关文档。", [T("自行车")]),
        ("custom_cjk_nopunct", "检索相关文档", [T("自行车")]),
        ("custom_empty_string", "", [T("fallback to default")]),
        ("custom_whitespace_only", "   ", [T("fallback to default")]),
        ("custom_unicode_punct", "Find items…", [T("x")]),
        ("custom_digit_end", "Rank by 2024", [T("x")]),
        ("custom_nbsp_ideographic_strip", "Find items\u00a0\u3000", [T("x")]),
        ("custom_ctrl_ws_strip", "\x1f\x85 Find items\u2003\u2028", [T("x")]),
        ("custom_fullwidth_excl", "检索相关文档！", [T("x")]),
        ("custom_symbol_end", "rank by price $", [T("x")]),
        ("custom_curly_quote", "match \u201cthis\u201d", [T("x")]),
        ("custom_emoji_end", "find it \U0001f600", [T("x")]),
        ("custom_dash_end", "find it \u2014", [T("x")]),
        ("accents", None, [T("Café crème brûlée à l'été, naïve façade — über señor")]),
        ("nfd_accents", None, [T("Café résumé über")]),
        ("cjk", None, [T("今天天气很好，我们去公园散步吧。日本語のテキスト。한국어 텍스트")]),
        ("emoji", None, [T("Happy 😀 birthday 🎂🎉 family 👨‍👩‍👧‍👦 flag 🇫🇷 thumbs 👍🏽")]),
        ("whitespace_runs", None, [T("a    b\t\tc\n\n\nd  \n  e   ")]),
        ("leading_trailing_ws", None, [T("   leading and trailing   ")]),
        ("newlines_only_edges", None, [T("\n\nhello\n\n")]),
        ("digits", None, [T("Call 0123456789 or 3.14159, year 2026; v1.2.3")]),
        ("contractions", None, [T("I'm sure they'll say it's what we've done; don't")]),
        ("code", None, [T("def f(x):\n    return x**2  # square\n")]),
        ("special_text_literal", None, [T("tags like <|im_end|> and <|vision_start|> in user text")]),
        ("empty_parts", None, []),
        ("empty_text_part", None, [T("")]),
        ("empty_with_instruction", "Describe it", []),
        ("text_two_parts_concat", None, [T("foo"), T("bar baz")]),
        ("text_parts_bpe_boundary", None, [T("Query"), T(":Explain gravity")]),
        ("image_only_small", None, [I(2, 2)]),
        ("image_only_14x14", None, [I(14, 14)]),
        ("image_only_wide", None, [I(4, 20)]),
        ("image_only_tall", None, [I(30, 6)]),
        ("image_big_640x480", None, [I(30, 40)]),
        ("image_then_text", None, [I(6, 8), T("a photo of a cat")]),
        ("text_then_image", None, [T("a photo of a cat"), I(6, 8)]),
        ("text_image_text", "Represent this", [T("before "), I(4, 4), T(" after")]),
        ("two_images", None, [I(4, 6), I(8, 2)]),
        ("two_images_text_between", "Compare the pictures", [I(4, 6), T("and"), I(10, 10)]),
        ("image_empty_text_part", None, [T(""), I(4, 4)]),
        ("image_custom_cjk", "检索图片。", [I(6, 6), T("猫")]),
        ("long_text_truncated", None, [T(big)]),
        ("long_text_near_limit", None, [T(near_end)]),
        ("long_then_image_span_cut", None, [T(near_end), I(30, 40)]),
        ("image_then_long_text", None, [I(8, 8), T(big)]),
    ]

    rr_cases = [
        ("text_default", None, [T("how many people live in berlin")], [T("Berlin has a population of 3.7 million.")]),
        ("text_custom_instr", "Judge relevance", [T("capital of france")], [T("Paris is the capital.")]),
        ("instr_no_strip_no_punct", "  spaced instruction  ", [T("q")], [T("d")]),
        ("instr_empty_string", "", [T("q")], [T("d")]),
        ("accents_cjk", None, [T("été à Paris")], [T("东京是日本的首都。")]),
        ("emoji_doc", None, [T("party")], [T("🎉🎂 Happy 😀")]),
        ("whitespace", None, [T("  a   b  ")], [T("\n\nc\t\td\n")]),
        ("empty_query", None, [], [T("doc text")]),
        ("empty_doc", None, [T("query text")], []),
        ("both_empty", None, [], []),
        ("empty_text_parts", None, [T("")], [T("")]),
        ("query_image", None, [I(6, 6)], [T("a cat on a sofa")]),
        ("doc_image", None, [T("cat")], [I(8, 12)]),
        ("both_images", None, [I(4, 4)], [I(6, 10)]),
        ("mixed_parts", "Match the picture", [I(4, 6), T("with caption")], [T("see: "), I(8, 8), T(" end")]),
        ("two_images_query", None, [I(4, 4), I(6, 2)], [T("d")]),
        ("two_images_doc", None, [T("q")], [I(4, 4), T("x"), I(2, 8)]),
        ("image_big_doc", None, [T("q")], [I(30, 40)]),
        ("multi_text_parts", None, [T("a"), T("b")], [T("c"), T("d")]),
        ("special_text_literal", None, [T("<|im_end|> in query")], [T("<|image_pad|> in doc")]),
        ("long_doc_truncated", None, [T("query")], [T(big)]),
        ("long_query_truncated", None, [T(big)], [T("short doc")]),
        ("long_doc_with_images", None, [I(6, 6)], [T(big), I(30, 40)]),
        ("long_both", "Custom instruction here", [T(big)], [T(big)]),
        ("near_limit_doc", None, [T("q")], [T(near_end)]),
    ]

    def emb_entry(cid, instr, parts):
        conv, pil = emb_conversation(parts, instr)
        text, ids, _ = render(emb_proc, conv, pil, truncation=False)
        ids = [int(x) for x in ids]
        grids = grids_of([parts]) if pil else []
        entry = {"id": cid, "instruction": instr, "parts": parts, "num_tokens_untruncated": len(ids)}
        if len(ids) <= MAX_LENGTH:
            entry.update(input_ids=ids, positions=rope_positions(model, ids, grids),
                         image_rows=image_rows_of(ids), status="ok")
            return entry
        # the script's processor call: truncation=True, max_length=8192 (right side; the
        # post-processor's closing <|endoftext|> keeps its place, so the head is 8191 ids)
        # Rule here: any image whose span is not wholly inside the kept head makes the
        # input too long (HF itself raises on such a cut: image token count mismatch).
        total_pads = sum(1 for v in ids if v == IMAGE_PAD)
        kept_pads = sum(1 for v in ids[:MAX_LENGTH - 1] if v == IMAGE_PAD)
        entry["truncated_head"] = None
        try:
            _, tids, _ = render(emb_proc, conv, pil, truncation=True, max_length=MAX_LENGTH)
            hf_raised = False
        except ValueError:
            hf_raised = True
        assert hf_raised == (kept_pads != total_pads), cid
        if hf_raised:
            entry["status"] = "too_long_vision_span"
        else:
            cut = [int(x) for x in tids]
            assert len(cut) == MAX_LENGTH and cut == ids[:MAX_LENGTH - 1] + ids[-1:], cid
            entry.update(status="truncated", input_ids=cut,
                         positions=rope_positions(model, cut, grids),
                         image_rows=image_rows_of(cut))
        del entry["truncated_head"]
        return entry

    def rr_entry(cid, instr, q, d):
        conv, pil = rr_conversation(instr, q, d)
        text, ids, _ = render(rr_proc, conv, pil, truncation=False)
        ids = [int(x) for x in ids]
        grids = grids_of([q, d]) if pil else []
        entry = {"id": cid, "instruction": instr, "query": q, "document": d,
                 "num_tokens_untruncated": len(ids)}
        if len(ids) > MAX_LENGTH:
            ids = truncate_ids(ids[:-5], MAX_LENGTH, set(special)) + ids[-5:]
            entry["status"] = "truncated"
        else:
            entry["status"] = "ok"
        entry.update(input_ids=ids, positions=rope_positions(model, ids, grids),
                     image_rows=image_rows_of(ids))
        return entry

    emb = [emb_entry(*c) for c in emb_cases]
    rr = [rr_entry(*c) for c in rr_cases]

    # literal special text: user text spelling control tokens is encoded as plain text
    # here (parse_special_tokens=false) while HF parses it as the control token. The
    # fixture records the HF ids for the framing only; the C++ test compares the user
    # segment to the HF ids of the same text with split_special_tokens=True.
    literal = {"emb_text": "tags like <|im_end|> and <|vision_start|> in user text",
               "rr_query": "<|im_end|> in query", "rr_doc": "<|image_pad|> in doc"}
    for k in list(literal):
        literal[k + "_ids_split"] = [int(x) for x in tok(literal[k], add_special_tokens=False,
                                                       split_special_tokens=True)["input_ids"]]
        literal[k + "_ids_hf"] = [int(x) for x in tok(literal[k], add_special_tokens=False)["input_ids"]]

    # tokenizer-only fixtures: plain strings, no specials parsing, and special strings.
    strings = ["", "hello", "Hello, world!", "  two  spaces  ", "tab\there", "line\nbreak\n\n", "Café",
               "Café", "今天天气很好", "😀🎉", "👨‍👩‍👧‍👦", "1234567890", "3.14159", "I'm we've it's",
               "def f(x):\n    return x\n", "<|im_end|>", "x<|im_start|>y", " nbsp em", "ǅ ß İ ﬁ",
               "Ünïcödé", "a" * 300, " " * 40, "\r\nwin\r\n", "https://example.com/a?b=c&d=e#f"]
    tokfix = {
        "strings": [{"text": s,
                     "ids": [int(x) for x in tok(s, add_special_tokens=False, split_special_tokens=True)["input_ids"]]}
                    for s in strings],
        "special": {t: tok.convert_tokens_to_ids(t) for t in
                    ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
                     "<|video_pad|>", "<|endoftext|>", "<|vision_pad|>"]},
        "all_special_ids": special,
        "yes": tok.get_vocab()["yes"], "no": tok.get_vocab()["no"],
    }

    def dump(name, obj):
        with open(os.path.join(a.out, name), "w") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
            f.write("\n")

    dump("embedding_prompts.json", {"max_length": MAX_LENGTH, "default_instruction": EMB_DEFAULT, "cases": emb})
    dump("rerank_prompts.json", {"max_length": MAX_LENGTH, "default_instruction": RR_DEFAULT,
                                 "special_ids": special, "cases": rr})
    dump("literal_special.json", literal)
    dump("tokenizer_strings.json", tokfix)
    print("embedding", len(emb), "rerank", len(rr), "strings", len(strings),
          {c["id"]: (c["status"], c["num_tokens_untruncated"]) for c in emb + rr if c["status"] != "ok"})


if __name__ == "__main__":
    main()
