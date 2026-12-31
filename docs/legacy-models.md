# The legacy harness: model notes

> Moved out of the README on 2026-12-31. The text is as it stood there; lines changed since are marked.

## Default target models

*(Added 2026-12-31.)* The tables below are of the four models of September 2026. The config now names eight
local models; the README lists them with their settings. `qwen4-35b-a3b`, `qwen4-35b-a3b-iq3s`,
`muse-glimmer-30b` and `bonsai2-27b-ptq1` have no row here, and "the only model with `native_tools: true`"
below no longer holds: three have it.

Specs read from the GGUF headers on the reference host, not from model cards.
Parameter counts are summed over actual tensor elements, so they include the
embedding matrices and will differ slightly from the marketing number.

`qwen3.5-27b`, `qwen3.5-9b` and `qwen3.6-35b-a3b-strix` were retired after
`run-20260901-043322`. They finished in a four-way tie at the bottom (0.58,
0.59, 0.59, alongside gemma4) that the run could not separate, so each cost
15 tasks of GPU per sweep to reproduce a result already known to be
indistinguishable. They remain in that run's table below as the measurement
that retired them.

`qwopus3.8-27b-q4km`, `qwopus3.8-27b-q5km`, `lfm2.5-2.6b` and `lfm2.5-8b-a1b`
were retired on 2026-12-07 after `run-20261207-060119`, where they scored 0.68,
0.59, 0.56 and 0.46 composite against qwen3.8-27b's 0.83. Their GGUFs were
deleted from the reference host, so re-adding one means downloading it again.
Their earlier results stay in the tables below and in the
[Qwopus vs Qwen3.8 comparison](comparisons/qwopus3.8-vs-qwen3.8-2026-09-05.md).

| Name | Arch | Params | Layers | Experts (active) | Quant | GGUF | VRAM @ 64k |
|------|------|-------:|-------:|------------------|-------|-----:|-----------:|
| `gemma4-26b-a4b` | `gemma4` MoE | 25.23B | 30 | 128 (8) | Q4_K_M | 15.6 GiB | 17853 MiB |
| `qwen3.6-35b-a3b` | `qwen35moe` MoE | 34.66B | 40 | 256 (8) | UD-Q4_K_S | 19.5 GiB | not measured |
| `qwen3.8-27b` | `qwen35` hybrid | 27.32B | 65 | — | UD-Q4_K_XL | 16.4 GiB | 19211 MiB |
| `ornith-1.5-35b-a3b` | `qwen35moe` MoE | 35.51B | 41 | 256 (8) | Q4_K_M | 20.2 GiB | 21412 MiB |

Attention geometry, which is what determines how fast KV cache grows with context:

| Name | Q heads | KV heads | Key length | Embedding | Vocab | Trained ctx | Tensors |
|------|--------:|----------|-----------:|----------:|------:|------------:|--------:|
| `gemma4-26b-a4b` | 16 | 8, but 2 on every 6th layer | 512 | 2816 | 262144 | 262144 | 658 |
| `qwen3.6-35b-a3b` | 16 | 2 | 256 | 2048 | 248320 | 262144 | 733 |
| `qwen3.8-27b` | 24 | 4 | 256 | 5120 | 248320 | 262144 | 866 |
| `ornith-1.5-35b-a3b` | 16 | 2 | 256 | 2048 | 248320 | 262144 | 753 |

Every Qwen-derived model here shares the same 248320 vocabulary, including
ornith; only gemma4 differs at 262144. So a parameter-count difference between
two of them is architecture, not tokenizer — ornith's extra 0.85B over
qwen3.6 is its multi-token-prediction block, not a larger vocab.

All four run under llama-swap with identical flags — `-ngl 999 --ctx-size 65536
-fa on --cache-type-k q8_0 --cache-type-v q8_0` — pinned to the 3090 by UUID and
in an `exclusive: true` group so only one is resident at a time. **Context is
65536, not the 262144 the models were trained for**; see the VRAM measurements in
`CLAUDE.md` before raising it. `ornith-1.5-35b-a3b` is now the binding model at
21412 MiB, a hair above `qwen3.6-35b-a3b-strix` at 21393, leaving ~3.1 GB
headroom on the 24 GB card.

Per-model notes:

- **`gemma4-26b-a4b`** emits tool calls in a Harmony-style format
  (`<|tool_call>call:FUNC{…}<tool_call|>`) rather than Hermes; the parser handles
  both. Its `key_length` of 512 is twice every other model's, so on paper its KV
  cache should be the largest here — in practice llama.cpp gives it
  sliding-window attention (the `2` KV heads on every 6th layer above), and
  doubling context cost it only ~500 MiB.
- **`qwen3.6-35b-a3b` and `-strix`** are the same base model at different quants
  (unsloth UD-Q4_K_S vs Sero/Strix Q4_K_M) — byte-for-byte identical metadata,
  733 tensors each, differing only in quantization. Both are MoE reasoning models
  and need `system_suffix: "/no_think"`, or they burn the whole token budget
  inside `<think>…</think>`.
- **`qwen3.8-27b`** reports `general.architecture = qwen35` but is not a plain
  dense Qwen: it is a hybrid, with 336 SSM tensors across 48 of its 65 blocks and
  conventional attention in only 17. **Requires llama.cpp ≥ Aug 2026** — older
  builds fail with `missing tensor 'blk.64.ssm_conv1d.weight'` because they assume
  the final layer is an SSM block. **Needs `chat_template_kwargs:
  {reasoning_effort: medium}`**: its chat template has no `/no_think` branch, so
  that string is inert filler and the template defaults to `xhigh`. Without the
  override it exhausts the whole `max_tokens` budget inside `reasoning_content`
  on long prompts and returns `finish_reason=length` with empty `content` —
  observed on all 4 coding tasks in `run-20260829-040649` (11k–16k chars of
  reasoning, no answer). A short prompt returns `stop` normally, so this does not
  reproduce on a quick smoke test. It also emits some tool calls as
  `{"function": ...}` instead of the Hermes `{"name": ...}`; the parser accepts both.

- **`ornith-1.5-35b-a3b`** (`ornith-ai/Ornith-1.5-35B-A3B-GGUF`, Q4_K_M) is
  structurally close to `qwen3.6-35b-a3b` — same `qwen35moe` arch, 256 experts
  with 8 active, 16/2 heads — but it is a hybrid: of its 40 transformer layers
  only 10 carry full attention (blocks 3, 7, … 39, every 4th) and the other 30
  are linear attention. `block_count` reads 41 because the GGUF also carries a
  multi-token-prediction block (`blk.40.nextn.*`); whether llama.cpp uses it is
  unverified. That extra block accounts for the parameter difference against
  qwen3.6 (35.51B vs 34.66B); the two share an identical 248320 vocabulary, so
  it is not that. It runs with `enable_thinking: false`
  and is the only model with `native_tools: true` — see "Native tool calling"
  below. The two go together: thinking off used to wreck its hand-written
  tool-call JSON (1/8 parseable against 8/8), which no longer matters once the
  server produces the call. Measured both ways on 15 tasks, thinking off is
  +0.05 composite and 15/15 tasks against 12/15, almost all of it coding
  (0.22 -> 0.49) against a smaller agentic loss (0.80 -> 0.72). This is not
  qwen3.8's finding, where thinking off cost research 0.80 -> 0.63; Ornith's
  research did not move. It
  needs `chat_template_kwargs: {enable_thinking: false}`; its template has no
  `/no_think` branch and no `reasoning_effort`, so the reasoning switch is
  binary. **Not yet validated on this harness:** at 20.2 GiB it is the largest
  target here and its VRAM at 64k is unmeasured, and it was post-trained on an
  XML tool-call format (`<function=NAME><parameter=KEY>…`) that
  `hermes_parser` cannot parse. nite-eval injects tool definitions as prompt
  text rather than via a `tools` field, so the model is instructed in Hermes
  JSON and that template branch never fires — whether it complies is untested.

Add or replace models by editing `config/llama_swap_config.yaml` and the `models:`
block in `config/eval_config.yaml`. The `models:` block accepts an optional
`system_suffix` per model for chat-template triggers like `/no_think`, and
`chat_template_kwargs` for templates that take structured options.
