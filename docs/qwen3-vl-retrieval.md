# Qwen3-VL retrieval: user guide

`qwen3_vl_retrieval` serves Qwen3-VL-Embedding-8B (`gufo serve embedding`, `POST /v1/embeddings`) and
Qwen3-VL-Reranker-8B (`gufo serve rerank`, `POST /v1/rerank`). Both run the same Qwen3-VL-8B forward on the GPU (HIP, gfx1151) from the official BF16
safetensors. There is no CPU provider and no CPU model id. Status of each part: `STATUS.md`; gates and results:
`QUALITY.md` (measured on gfx1151; runs in `EVIDENCE.md`).

## Install and serve

```
gufo extension install https://github.com/mecattaf/qwen3-vl-retrieval-gufo-extension
gufo model install qwen3-vl-embedding-8b      # and qwen3-vl-reranker-8b for the reranker
gufo serve embedding --model <Qwen3-VL-Embedding-8B directory> --served-model-name qwen3-vl-embedding-8b
```

The probe accepts a directory only if its `config.json` is the 8B Qwen3-VL geometry (36 text layers, hidden size
4096, 27 vision layers, DeepStack taps 8/16/24), it has `1_Pooling` with last-token pooling, and the safetensors
index has no `lm_head.weight`. The 2B checkpoints fail with a message naming the mismatched field.

## Embedding endpoint

`POST /v1/embeddings` with `model` (the served name) and `input`: a string, or a list of inputs. An input is a
string or `{"content": [parts]}`; a part is `{"type": "text", "text": ...}` or
`{"type": "image_url", "image_url": {"url": ...}}`. Parts keep the client's order; the reference scripts put the
image first. The text parts of one input are joined without a separator. An empty input is embedded as the text
`NULL`, as the official script does.

Each input becomes one prompt and one forward:

```
<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{parts}<|im_end|>\n<|im_start|>assistant\n<|endoftext|>
```

An image part is `<|vision_start|>` followed by one `<|image_pad|>` per merged vision token and
`<|vision_end|>`. The vector is the last token's hidden state after the final RMSNorm, L2-normalised, 4096 wide.

| Request field | Behaviour |
|---|---|
| `dimensions` | handled by Gufo: it truncates the 4096-wide vector (Matryoshka) and renormalises; the extension always returns the full width |
| `prompt_name` | the host reads the checkpoint's `config_sentence_transformers.json` itself and inserts the prompt text as a first text part; the runner reads such a part (a text part equal to one of the checkpoint's prompts, followed by at least one more part) as the instruction of that input. `"default"` therefore gives the same vector as no prompt |
| `truncate` | a longer input is cut to 8192 tokens, keeping the head and the closing token; never through an image: an input whose cut would touch an image is refused |
| `image_soft_tokens` / `mm_processor_kwargs.max_soft_tokens` | a value other than the host default (280) lowers the image bound for that request; it never raises it |

Statuses (the host's status codes): `kInputTooLong` (with the index of the input), `kInvalidInput` (an unreadable or refused image, more
than 32 images, an engine refusal), `kInvalidAudioInput`, `kInvalidVideoInput` (audio and video parts are not
supported), `kCancelled`, `kDeviceLost` (a HIP failure; only a server restart recovers it), `kFailed` (engine out of
memory, non-finite output; the service stays up). `usage` counts the tokens of the sequences; `queue_ms` reports
the wait for the forward lock.

Images: PNG, JPEG or WebP as a data URL or a URL the host's own bounded reader fetches (public HTTPS; the
extension contains no socket, file or process code). RGB; alpha is composited over white; the size goes through
Qwen's `smart_resize` (factor 32, at least 4096 and at most 1800 x 32 x 32 pixels, aspect ratio at most 200) with
Pillow's bicubic filter; pixels are normalised to `(u8/255 - 0.5)/0.5`, cut into 16x16 patches (two identical
temporal frames) in 2x2 merge-block order. The mRoPE positions of text are (p, p, p); a merged image token at
(y, x) gets (p, p + y, p + x), and p advances by max(h, w) after the image.

### Options

| Option | Commands | Meaning |
|---|---|---|
| `--qwen3-vl-instruction TEXT` | `serve embedding` | the system instruction of every prompt for this server process; default `Represent the user's input.` (the checkpoint's own). A given instruction is stripped and gets a `.` appended if its last character is not punctuation, as the model's script does. Blank is refused |
| `--qwen3-vl-max-image-tokens N` | `serve embedding`, `serve rerank` | lowers the bound on the merged vision tokens of one image: 4 to 1800 for the embedding, 4 to 1280 for the reranker; a value above the checkpoint's bound is refused, not clamped |

## Reranker endpoint

`POST /v1/rerank` with `model`, `query`, `documents` and an optional `instruction`; the query and each document
are strings or `{"content": [parts]}` as above. One forward per document. The prompt is the checkpoint script's:

```
<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n<Instruct>: {instruction}<Query>:{query parts}\n<Document>:{document parts}<|im_end|>\n<|im_start|>assistant\n
```

The default instruction is `Given a search query, retrieve relevant candidates that answer the query.`; an empty
query or document is `NULL`. The score is `sigmoid((w_yes - w_no) . h)` where `h` is the last token's hidden state
after the final norm and the two rows are those of `lm_head.weight` for token ids 9693 and 2152 (read on the host;
the 1.2 GB head is not uploaded). The query's images come first in a pair's sequence. A pair that exceeds 8192
tokens is cut as the script does (all but the last 5 tokens, keeping every special token) with `truncate`, refused
as `kInputTooLong` without it. There is no per-request image knob. Audio and video parts are `kUnsupportedInput`.

## Decisions on what the host contract does not cover

1. **The embedding instruction is per server process.** `EmbeddingRequestOptions` has no instruction field at API
   0.3.76 (rerank has one). The server option sets it; the resolver returns an empty prompt map.
2. **`prompt_name` works through the host's own insertion** (see the table above). A multi-part input whose first
   part is literally the prompt text is read as an instruction.
3. **Embedding sequences end with `<|endoftext|>`** (the checkpoint's tokenizer post-processor appends it and
   `1_Pooling` pools that position). The reranker's prompts do not.
4. **Control-token spellings typed in user text stay text** (`<|im_end|>` in a document cannot close a turn). Hugging
   Face's tokenizer would turn them into control tokens; this is deliberate.
5. **Image budget:** the official pixel bounds by default; the option and the request value only lower them.
6. **Text-only inputs are checked before any forward; inputs with images are read just before their own forward.**
   An unreadable image in input k therefore fails the request after the inputs before k have run.
7. **One sequence per forward, serialised.** No batching and no shared query prefix.
8. **8B only**, BF16 weights, BF16 activations, FP32 accumulation; the final norm, pooling, L2 normalisation and the
   yes/no head run on the host in FP32.
9. **Video and audio parts are not supported** in 0.1.0.
10. **Image embeddings are slightly less exact than text ones.** Against the FP32 reference, text inputs reach cosine
   0.99979 or more and inputs with images 0.99862 or more (the official model code in BF16 reaches 0.99698 on the
   same images). The vision tower's last blocks carry very large activations; the engine keeps the vision residual
   stream in FP32 to limit the effect (`ENGINE.md`, `QUALITY.md`).

## Memory and speed

Measured on gfx1151: 16289587680 bytes (15.17 GiB) of resident weights; peak GPU memory (GTT) 15.5 to 15.7 GiB over
the fixture cases (up to 1905 tokens and a 992x672 image) and while serving; server peak RSS about 560 MB. About
80 ms for a short text, 1.0 s for 1905 tokens, 0.1 to 0.9 s for an image input, 0.23 s per reranked document on
average (measured under concurrent CPU load). The load reads the weights once: 4 s from the page cache, about
5 minutes from a network mount backed by one hard drive.
