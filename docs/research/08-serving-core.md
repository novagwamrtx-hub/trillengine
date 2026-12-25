# The serving core

What happens between an HTTP request and the model kernels in `trill serve --turbo`: chat formats, prefix reuse,
sampling, speculation at any temperature, batching, memory.

**Nothing in this document was measured on a TPU.** The correctness results come from tests against reference
implementations. Speeds marked *CPU* were taken on a desktop CPU with tiny models and only show how something scales.
`scripts/bench_serving_live.py` takes the real numbers, see the last section.

## 1. Running it

```bash
trill serve --turbo --model Qwen/Qwen4-35B-A3B-FP8 --drafter-dir RadixArk/Qwen4-35B-A3B-Dflash2
```

| Flag | Default | Meaning |
|---|---|---|
| `--max-model-len` | what fits | Longest context. Large values cost nothing until a conversation needs them. |
| `--max-concurrency` | 4 | Requests served at once. Others queue in order of arrival. |
| `--prefix-cache-gib` | all free memory | Finished conversations kept on the device. Requests take the memory back when they need it. |
| `--host-prefix-cache-gib` | 0 | Host RAM for conversations that no longer fit on the device. |
| `--no-warmup` | off | Skip compiling every cache size in the background at startup. |

Clients: OpenAI chat and Responses, Anthropic Messages (Claude Code). Tool loops, reply schemas, namespaces, stop
sequences, `seed`, cached-token counts and errors in mid-stream work as those APIs define them; the official OpenAI and
Anthropic SDKs were used to check that. Without `thinking` in an Anthropic request Qwen4 does not think; Muse and Mistral
cannot switch it off, so they think as little as possible and the client does not see it.

## 2. What was broken

Speed benchmarks could not show any of these, because they time the kernels with prompts of their own.

| Problem | Effect | Now |
|---|---|---|
| Hand-written chat prompts for Muse and Qwen4 differed from the official formats | The model saw prompts unlike its training data | Token-identical to the official code |
| Earlier tool calls, `tool_result` blocks and `function_call_output` items were dropped | An agent never saw what its tools returned | All three APIs keep them |
| Tool arguments that look like JSON were converted, whatever the tool declares | Writing a `package.json` sent an object, and the client refused it | The tool's schema decides |
| Merely mentioning `<think>` or `<tool_call>` in an answer was taken for the real thing | The rest of the answer disappeared | Tags count only where the format puts them |
| Mistral control tokens were spelled out as text; `[THINK]` and `[TOOL_CALLS]` were lost when decoding | No separate reasoning, no tool calls, or a failed request | Translated both ways |
| Two BOS tokens in front of Muse prompts | Unusual start of every prompt | One |
| `tokenizers` 1.0 has no `Tokenizer.encode`, and `pyproject.toml` allows it | The first request failed on a fresh install | Both versions work |
| Muse with DFlash-2 unpacked four values into two | Every request failed since `3342652` | Fixed |
| Mistral's MTP head was looked up under the wrong name | Speculation never ran | Fixed |
| Muse speculated only at temperature 0; the API default is 0.7 | Normal requests ran without speculation | Lossless speculation at any temperature |
| Qwen4 and Mistral served at most 2,048 tokens | Agents did not fit | 262,144 and 131,072, memory permitting |
| Every request read its whole prompt again | Each agent turn cost as much as the first | Prefix reuse |
| A failed expert upload left Mistral's table claiming the expert was there | Every later request computed with the wrong weights, without an error | The table is put back |
| Mistral returned its whole cache from each of 29 kernels per step | About 36 GiB of copying per speculative step at 128K (calculated) | None |
| Paged engine: tokens of parallel requests were mixed up; it hung when pages ran out; replies ended in `<\|im_end\|>` | Wrong text, dead server | Fixed, with preemption |
| `trill bench --turbo` counted nothing | It reported 0 tokens | Counts tokens |

## 3. How it works

**Chat formats** (`server/chat_format.py`). The three request formats become one, which the model's own format renders:
the published Jinja template for Muse, transcriptions of the reference encoders for Qwen4 and Mistral. Control tokens
written by the template become ids; text from users, files and tools is always encoded as plain text. A web page that
contains `<|im_end|>` can therefore not end a turn or fake a system message. The tokens of each message are remembered,
so a follow-up only encodes what is new.

**Prefix reuse** (`runtime/prefix_sessions.py`). None of the three models can reuse a prefix by cutting off KV rows: two
have recurrent state, and Muse overwrites its sliding window. A finished conversation therefore keeps small checkpoints
of that state (0.07 to 0.12 GiB), taken at the end of each prompt and where conversations branch, for example behind a
shared system prompt. Checkpointing at branch points follows [Marconi](https://arxiv.org/abs/2411.19379).

**Sampling and speculation** (`runtime/device_sampling.py`). Sampling is an argmax over logits plus Gumbel noise that
depends only on the seed, the position and the token. So the target's choice at each position is fixed, a draft is
accepted if it equals that choice, and speculation cannot change the text at any temperature. The drafter sees the same
noise and aims for the token that will be *drawn*, not the likeliest one
([drafter-invariant speculative decoding](https://arxiv.org/abs/2408.07978)). Up to rounding, a seed gives the same
text with and without speculation.

**Long contexts** (`models/tiled_sparse_attention.py`). Qwen4 and Mistral attend to the roughly 2,048 best past tokens.
The selection is a mask inside a tiled loop over the cache, so no rows are gathered and empty tiles are skipped.

**Several requests** (`runtime/turbo_serve.py`). The thread that gets the device advances every waiting stream of the
same cache size in one batched pass; each stream keeps its own cache. Prompt chunks take turns with these passes.
Mistral has no batched pass yet, its streams alternate.

**Memory**. Clients ask for 32K output tokens and use a few hundred. A stream starts with the smallest cache that fits
its prompt plus 4,096 tokens and grows if the reply needs more:

| State of one request | 32K | 128K | 256K | 512K | 1M |
|---|---:|---:|---:|---:|---:|
| Muse | 0.52 GiB | 0.94 GiB | | 3.42 GiB | 6.72 GiB |
| Qwen4 | 0.79 GiB | 2.96 GiB | 5.85 GiB | | |

## 4. Evidence

| Claim | Check |
|---|---|
| Prompts are exact | 1,500 random conversations per model, including hostile text, against `encoding_qwen4.py`, mistral-common and the Muse template with the real tokenizer files: all token-identical |
| Tool calls survive | 3,000 random calls per model, rendered in the model's format, cut into random chunks and parsed: all identical, types included |
| Emitted tokens are right | Every token compared with the model run over the full context: plain, speculative, resumed, branched, grown and batched, for all three models |
| Sparse attention is right | An independent float64 implementation written from the reference sources |
| Sampling is right | 0 mismatches in 600 random settings; same distance to the true distribution as an exact sampler |
| Prefix reuse pays | In agent loops with the real tokenizers, all 2,520 follow-up prompts start with the complete previous prompt. Simulated token counts: a 30-turn agent reads 17.6 times fewer prompt tokens, four agents with one system prompt 12.6 times |
| Follow-ups are cheap to prepare | *CPU*, 130,000 to 140,000 tokens: 0.2 to 0.5 s for the first request, 14 to 28 ms for the next turn |
| Nothing deadlocks or leaks | More than 20,000 requests with random cancels, errors, lost generators and too little memory, by two independent fuzzers |
| Reviewed | Two rounds of independent review; every confirmed finding is fixed and has a regression test |
| No step copies a cache | Compiled memory use of every kernel at two cache sizes |

## 5. Limits

- Batched passes, noise-aware drafting and long contexts have not run on a TPU. In simulations noise-aware drafting gave
  between nothing and 2.7 times more tokens per step; the real gain depends on how well drafter and model agree.
- Two runs with one seed can part at a rounding tie, for example when one of them speculates.
- Mistral compiles larger cache sizes when they are first needed, which holds up everyone for that time.
- LoRA adapters work with the paged engine only. The turbo engine refuses them.
- Images are replaced by the note `[image]`. Reply schemas are shown to the model, not enforced.
- A tool call that `max_tokens` cuts off in the middle arrives as plain text.
- Sessions live in memory only; a restart forgets them.

## 6. Measuring it on a TPU

```bash
python scripts/colab_deploy.py -s tpu-v6e1 --skip-tests --skip-bench
python scripts/colab_serve.py -s tpu-v6e1 --model Qwen/Qwen4-35B-A3B-FP8   # prints the tunnel command; run that in a second terminal
python scripts/bench_serving_live.py --url http://127.0.0.1:8000 --json-out serving.json
```

This uses Colab units for as long as the session runs; `colab stop -s tpu-v6e1` ends it.

The last command reports time to first token for first and follow-up turns, tokens per second at temperature 0 and 0.7,
and total throughput with 1 and 4 parallel requests. Look at the two temperatures first: they should be about equally
fast. For Muse they were not, because it only speculated at temperature 0.
