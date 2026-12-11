# Before and after

Every change that moves speed, memory or accuracy gets a row here with the numbers before and after, measured the
same way, and the check that the answers did not change. Newest first. The long story is in
[review.md](review.md) and [speed-progress.md](speed-progress.md); what each finding taught is in
[lessons-intel-arc-igpu.md](lessons-intel-arc-igpu.md).

**Test machine:** Intel Core Ultra 5 125H (Arc iGPU, 7 Xe-cores / 112 EUs, no XMX), 32 GB LPDDR5x-6400, Kingston
NVMe SSD (3.5-4.3 GB/s for 1-4 MB reads), Windows 11, nothing else on the GPU. Pauses between runs (the laptop
slows down by 5-10 % when hot); one run per cell unless noted. tok/s = tokens per second.

**How "answers did not change" is checked:** the logits of every prompt position are dumped (`runz --dump-logits`)
and compared byte for byte with the run before the change, or the generated greedy text is compared character for
character. "Bit-identical" below means exactly that, not "close". Changes that are allowed to change the numbers
(new quantization, 4-bit V) are measured as KL divergence against a reference instead.

## Where it stands

(Updated 2026-10-25; each row's date and measurement are in the rows below.)

| Model | Prompt | Generation | Accuracy |
|---|---|---|---|
| Qwen3.6 35B-A3B UD-IQ4_XS (MoE, experts on the SSD) | 604 tok/s (32K prompt), 324 tok/s (128K) | 20.6 tok/s; Python code 49.9 with DFlash2, Indonesian 21.9 with MTP; 12.6 at 128K depth | KL 0.004-0.008 against an f32 reference (generation path) |
| Qwen3.8 27B (IQ3_S GSQ, dense) | ~135 tok/s (4K prompt) | 4.9 tok/s; code 18.1 with DFlash2 + MTP | KL 0.0003-0.0004 |
| Qwen3.8 27B-AP IQ4_XS, GPU + NPU (`--npu on`, 2026-10-25) | 153.8 tok/s (2K; off 133.5), 152.6 (11K; off 132.7), 131.3 (34K, time to first token 258 s; off 116.2, 292 s) | unchanged (~3.8 tok/s) | KL 0.0028-0.0031 (off 0.00066); 0.37 GiB of RAM outside the GPU budget |
| Qwen3.8 Flash Next (IQ3_S, 512 experts on the SSD) | ~164 tok/s (4K, 2026-10-23), 163 (32K), 123 (125K) | 6-7 tok/s | KL 0.0143 prompt / 0.0147 decode on 363 tokens of README text; 0.0186 / 0.0177 on a 3,584-token prompt (QSA sparse); `ARC_FN_PRECISE=1` (opt-in, about half the prompt speed) 0.0127 / 0.0132 |
| Qwen3.5 4B | 911 tok/s (2K prompt) | 17.6 tok/s | KL 0.0021; perplexity 6.056 (llama.cpp 6.141) |
| Gemma 4 E4B (Google QAT) | 724 tok/s (4K prompt), 615 (14K) | 32 tok/s with its drafter | KL 0.00088 (one int8 pass, float attention; int8 K / V for the global layers of prompts) |
| Gemma 4 12B (Google QAT) | 137 tok/s (4K prompt), 102 (14K); `--npu on` +10 % (2026-10-25) | 19.0 tok/s with its drafter | KL 0.0002 (two-pass mode, the only one since 2026-10-22) |
| Gemma 4 26B-A4B (Google QAT Q4_0, MoE, experts on the SSD) | 252 tok/s (4K prompt), 210 (14K; laptop on a cooling pad) | ~25 tok/s with its drafter; 14.0 after a 14K prompt without | KL 0.0042 against the CPU reference (480 tokens; two-pass mode, the only one since 2026-10-22) |
| Qwen3-ASR 1.7B Q8_0 (speech recognition, 2026-10-28) | 927 tok/s (2K); 2:34 of audio in 23-25 s end to end; 3.72 GiB GPU | 25.5 tok/s | KL < 0.00001 (float attention, two passes); encoder 0.08 % from its f32 reference |

Two conversations at once (`--slots 2`), both writing their answers, their next tokens in one engine pass (tok/s of
the two together): 27B prose 7.3 -> 10.5, code 11.6 -> 15.4; 35B 20.2 -> 24.7, 29.0 -> 30.7; Gemma 4 26B 19.8 -> 26.2
(taking turns -> batched; logits bit-identical to each slot alone).

Against llama.cpp on the same files and laptop (10 October, the project's first, OpenCL engine; the Level Zero engine gives the same
logits as that engine and the newer numbers in the table above):

| Model | Prompt, 2K tokens: arcinferzero / llama.cpp Vulkan / SYCL | 34K-token code prompt, time to first token | Generation after the 34K prompt |
|---|---|---|---|
| Qwen3.5 4B | 911 / 242 / 337 tok/s (**2.7-3.8x**) | 57.5 s / 376 s / 163 s | 15.7 / 10.6 / 8.2 tok/s |
| Qwen3.5 9B | 402 / 151 / 189 | 96 s / 461 s / 243 s | 8.6 / 7.3 / 6.4 |
| Qwen3.8 27B | 113 / 23 / 25 (**4.5-4.9x**) | 327 s / 2,418 s / 1,624 s | 3.7 / 2.1 / 1.1 |
| Gemma 4 12B | 240 / 96 / – | 240 s / 1,165 s / – | 6.1 / 4.6 / – |

## Accuracy, consistency and answer quality

**Accuracy against a full-precision reference.** `tools/ref_forward` is an independent f32 CPU implementation of
each model; the KL divergence of the next-token distributions (0 = identical, averaged over the prompt positions)
measures how far the int8 GPU arithmetic moves the model:

| Model | KL vs f32 | What it means |
|---|---:|---|
| Qwen3.6 35B-A3B (GSQ) | 0.0008 | the int8 engine and the f32 reference pick the same tokens with nearly the same probabilities |
| Qwen3.5 4B | 0.0021 | 0.0006 of it is int8 attention |
| Qwen3.8 27B (generation path) | 0.0003-0.0004 | run-to-run rounding noise is of the same size |
| Qwen3.6 35B-A3B UD-IQ4_XS (generation path) | 0.004-0.008 | a small change in attention can pick other experts |
| Gemma 4 12B (QAT, 480-token code prompt) | 0.0002 | Gemma 4 is ~7x more sensitive to int8 activations: float attention and two int8 passes (value + rounding residual); one pass gave 0.021 |
| Gemma 4 26B-A4B (QAT) | 0.0042 | two passes; one pass gave 0.0985 |
| Gemma 4 E4B (QAT) | 0.00088 | one pass is enough here |
| Qwen3.8 Flash Next (363 tokens / 3.5K prompt, QSA) | 0.0143 / 0.0186 | the most sensitive model; `ARC_FN_PRECISE=1` 0.0117 / 0.0127 at about half the prompt speed |
| Qwen3-ASR 1.7B text model (Qwen3 dense, 72-token prompt) | < 0.00001 | int8 attention gave 0.236; float attention with one int8 pass 0.0064 / 0.0093 (decode); limit for this model 0.01 |

**Perplexity against llama.cpp** (40 chunks of llama.cpp documentation, lower is better): Qwen3.5 4B 6.056 vs
6.141 (Vulkan), 9B 5.417 vs 5.499, 27B 4.274 vs 4.311. Speed did not cost quality: on the same GGUF files
arcinferzero's int8 path scores as well as llama.cpp's.

**Consistency.** The engine is deterministic: the same prompt gives the same logits, bit for bit, run after run.
That property is what every speed change is held to:

- arcinferzero (Level Zero) gave bit-identical logits to the OpenCL engine on every model, checked until that engine
  was removed (2026-10-20); since then every change is checked against the previous build.
- Speculative decoding (MTP block, DFlash2, both) gives exactly the text of plain decoding; a drift after ~40
  tokens on the 35B was found this way and fixed (the verification rows took another attention kernel).
- The SSD expert streaming gives the same logits whatever the cache size (41 % or 97 % of the 35B's experts,
  13-23 % of Flash Next's) and whether the GPU runs out of memory midway (the cache gives back memory in 1 GiB
  pieces): 56 of 56 regression runs identical, including 40 Flash Next prompts in a row.
- Tokenization equals `llama-tokenize`; chat templates render exactly like the GGUF's Jinja templates.

## Changes, newest first

- **2026-12-10, `--split layer --mtp`: MTP speculative decoding over layer-split stages** (`zero/mgpu/engine_pp.h`,
  `zero/engine_drafters.h`, `zero/engine_alloc.h`, `zero/engine_flashnext.h`, `zero/engine_slots.h`, `zero/runz.cpp`,
  `tools/server_load.h`; no kernel changes):
  - 2 × Arc A770 16 GB (Windows 11, driver `32.0.101.9175`, PCIe 4.0 x16 + 3.0 x4), `--gpus 2 --split layer`, 0 spills:
    - Accuracy: `Tiel-Coder-35B-A3B-MTP-UD-Q4_K_S` plain vs `--mtp` (`gemm_golden_prompt.txt`, `--n 64`, 68 drafts / 29
      accepted): 64 rows bit-identical (`diffs=0`, SHA256 `9E3A4F47...`). `Qwen4-35B-A3B-UD-IQ4_XS` single-GPU `--mtp`
      vs `ARC_TP_SIM=1 --gpus 2 --split layer --mtp` (`--n 32`, 26 drafts / 16 accepted): bit-identical (SHA256
      `73879333...`). `Qwen4` 3,584-token QSA active range (`qwen-prose-3584.ids.txt`, `--n 32`): greedy 32/32
      identical. All 256-token A/B/B/A runs: greedy 256/256 identical.
    - Speed (A/B/B/A on a C++20 code prompt, `--n 256`): `Tiel-Coder-35B-A3B-MTP` plain `70.67 / 70.89` vs `--mtp`
      `66.93 / 67.31` (3.20 tok/pass, 67.2 % accepted), with `ARC_MTP_VOCAB=32768` `69.40 / 69.50` (spot `73.49`,
      drafting `645 -> 385-392 ms`), `serverz --gpus 2 --split layer --mtp` live chat `72.68 tok/s` (33/46 accepted).
      `Qwen4-35B-A3B` Precise `49.00 / 52.40 -> 36.94 / 38.18` (2.37 tok/pass), Fast `57.50 / 59.12 -> 47.77 / 43.74`
      (`50.01` with `ARC_MTP_VOCAB=32768`). On 35B-A3B MoE models, `T=4..5` verification activates ~2x experts per pass
      (as on one GPU); dense models keep ~1x weights per pass.

- **2026-12-11, Alchemist (the A770): attn_fa's decode at one sub-group a work-group (`fz` 16 -> 1)**
  (`zero/gemm/kind_defaults.h` `kAttnXeHPG`), as on the 125H below:
  - hansong80's A770 (Windows, driver 32.0.101.9175, #125), Qwen4 35B-A3B UD-IQ4_XS precise,
    `gpu_sweep -AttnDec` on e029e511, tg128 after the prompt, A B B A (A: fz 16, B: `ARC_ATTN_PLAN=fz=1`; tok/s):

    | Prompt | A | B | B | A | B vs A | drift | attention |
    |---|---|---|---|---|---|---|---|
    | 512 | 37.67 | 38.63 | 38.50 | 37.65 | +2.4 % | 0.1 % | +2.7 % |
    | 4,096 | 35.50 | 36.56 | 36.54 | 35.75 | +2.6 % | 0.7 % | -29.7 % |

    After 32K only single runs of 8 tokens: 24.90 -> 25.69 tok/s. The A B B A there stopped at a GPU hang in an fz 1
    run's prompt, which did not come back on a second try. The same card hung in a Qwen4 prompt on 2026-12-10, before
    `fz` existed; the cause of both is not known.
  - The same output bit for bit (that A770's logits after 4K, fz 1 against 16). The kernel's build is the same at every `fz`,
    only its work-groups change; ocloc 26.40, dg2-g10: 0 scratch messages in the decode's forms.
  - `fcomb=1` and `fgate=1` stay off there: -0.8 % / -0.5 % after 512, -2.5 % / +0.1 % after 4K, both together
    -1.6 % / -2.0 %.
  - The A750 and A580 take it too, not measured. Every other kind unchanged.

- **2026-12-11, Alchemist and the Arc 140T: more of a prompt's kernels at 256 registers (128 before;
  `ARC_PROMPT_GRF=128` / `256`)** (`zero/gemm/kind_defaults.h` `w8dec_grf256` / `chunk_grf256`, `zero/engine.h`
  `prompt_grf`). Both: the W8 decode in front of the prompt GEMMs. Alchemist also: `gated_norm_quant`,
  `conv_state_update` and Qwen4's `hc_gate_mean_quant`, over 8 rows only. One token and 2-8 rows run the same builds as
  before, so generation should not change.
  - **This build's own speed is not measured yet.** The owners' numbers below come from forcing registers with
    `ARC_GRF` on earlier builds:

    | GPU | Run | Before | With it |
    |---|---|---|---|
    | A770 (hansong80, #125) | 27B IQ3_S pp4096, a list of 20 kernels | 1,831 tok/s | 1,940 tok/s (+6.0 %) |
    | A770 (hansong80, #125) | the same, A B B A, 4 of them; only the decode differs from the defaults | 1,828.2 tok/s | 1,868.9 tok/s (+2.2 %) |
    | A770 (hansong80, #125) | the same, `decode_w8` alone | 52.4 ms | 15.9 ms |
    | A770 (lact-lab, #125) | Qwen4 35B-A3B fast pp4096, `decode_w8`, every kernel at 256 | 551 ms | 475 ms |
    | A770 (lact-lab, #125) | Qwen4 35B-A3B precise / fast pp4096, `hc_mix`, every kernel at 256 | 78.7 / 74.6 ms | 68.7 / 62.6 ms |
    | 140T (tof06, #127) | 27B IQ3_S pp4096, `decode_w8` | 160.9 ms | 92.0 ms |
    | 140T (tof06, #127) | Qwen4 35B-A3B fast pp4096, `decode_w8` | 1,316.9 ms | 941.3 ms |

  - **The list of 20 also made generation 6.6 % slower, and is not taken whole.** On the release it was
    measured with, fdf578bf, `--spill-scan` with the defaults and with the list (the laptop, the Alchemist preset forced)
    shows six kernels that change, in their register file alone; the other 14 have it already. `gemm` also differs there,
    but only because `ARC_XMX_TRY` builds it at 128. `attn_combine`, `gemv` and `gemv_v` run for 1-8 rows and stay at 128, the prompt's
    last row through the head included. The other three are the decode, `conv_state_update` and `gated_norm_quant`,
    all at 256 here.
  - **Where +3.8 of the +6.0 points come from is not known.** lact-lab's A770 shows no gain from `conv_state_update`
    and `gated_norm_quant` in a Qwen4 prompt (0.26 ms both ways; 16.2 and 16.35 ms). They are at 256 because the 27B's
    list had them there.
  - **Spills:** ocloc 26.40: the decode, dg2-g10 and arl-h, every form over 18 weight types (plain, `-DXCACHE`,
    `-DW8_MINS`, `-DIQ3T`, `SL_NSB` 2-16), 440 builds at 128 and 256; the other three kernels, dg2-g10, 10 builds: 0
    scratch messages. The laptop's driver agrees on the decode forms the 27B, 35B and Qwen4 take at 256
    (`--spill-scan`). Some still keep up to 8.7 KB a thread in private memory, as at 128. The owners' drivers have not
    checked the new builds.
  - **Bit for bit, the decode** on the laptop, main against the decode at its default and at 256, the prompt's last row
    and 16 tokens: Qwen3.5 4B, Qwen3.8 27B, Qwen3.6 35B-A3B, Qwen4 35B-A3B in both modes. The same hashes with
    the other three kernels at 256 too (`ARC_PROMPT_GRF=256`), and 0 bytes spilled by them on the laptop's driver.

- **2026-12-11, layer-by-layer prompts: the experts a segment reads stay at the back of the cache's list until it ends**
  (`zero/xcache.h` `SegmentOrder`, `forward_layer_major`). It concerns prompts of several chunks in one call: runz
  without `--feed-step`, and DeepSeek-V4.1 with `ARC_DS_LM`. The server feeds Qwen4 chunk by chunk and is unchanged.
  - **The cause, found by reading and a simulation.** An expert a prompt reads goes to the back of the list, as its
    next use is a whole sweep away. Chunk by chunk that holds. Layer by layer, the segment's second chunk used it
    again at once and took it to the front, where it pushed out experts the next layers needed. The counters below
    agree.
  - **Measured.** The laptop (125H), Qwen4 35B-A3B UD-IQ4_XS, 16,384 tokens in 8,192-token segments, a fresh process
    per run, a warm run first, then A O N N O A (A: chunks, `--feed-step`; O: layer by layer before; N: after).
    Means, the drift between a form's two runs in brackets; experts = read ahead + read on demand:

    | Mode, cache, chunk | A tok/s | O tok/s | N tok/s | A experts | O experts | N experts |
    |---|---|---|---|---|---|---|
    | precise, auto (81 % of the experts), 4,096 | 180.4 (1.7 %) | 180.8 (1.8 %) | 183.5 (1.5 %) | 9,263 | 18,173 | 4,889 |
    | precise, auto, 2,048 | 174.2 (1.1 %) | - | 174.9 (1.6 %) | 13,142 | - | 3,291 |
    | precise, 4 GB (26 %), 4,096 | 192.3 (1.8 %) | 195.0 (0.4 %) | 197.3 (0.4 %) | 33,059 | 20,315 | 16,542 |
    | precise, 4 GB, 2,048 | 176.4 (1.1 %) | 183.9 (2.1 %) | 183.8 (2.2 %) | 66,065 | 20,322 | 16,549 |
    | fast, auto, 4,096 | 369.6 (8.0 %) | - | 343.7 (3.0 %) | 7,165 | - | 3,585 |

  - **The gain is in the reads.** At auto and 4,096 the prompt's SSD reads fell from ~31 to ~8.4 GB (A: ~15.9;
    without the cache's 14.5 GB fill at the load), and N is 1.5 % faster than O, within the drift. At 4 GB and 2,048, N
    is 4.2 % faster than A, but so was O: that gain is the layer-by-layer order's own, not this change's.
  - **The fast mode is open.** The laptop slowed down during that round (A 385.0, then 354.2), so its -7 % proves
    nothing either way; the repeat was stopped after one timed run.
  - **The logits are equal:** Qwen4 in both modes, A = O = N (6F78CEAD489D628E precise, EFAB82999ADD1D7D fast). A
    small DeepSeek-V4.1 with random weights (`make_tiny_deepseek41`), 1,536 tokens in chunks of 256: `ARC_DS_LM` at 1,
    2 and 3 chunks a segment, before and after, with caches of 100 %, 64 % and 38 % of the experts, on one GPU and as
    `ARC_TP_SIM=1 --gpus 2`. There the experts read ahead fell at 2 / 3 chunks from 398 / 254 to 206 / 138 (64 %) and
    from 427 / 283 to 345 / 231 (38 %).
  - **Not measured:** a discrete card, whose missing experts may come from RAM over PCIe, and the real DeepSeek.

- **2026-12-11, `runz --gpus N --mtp` without `--mtp-drafts`: the count the engine chose, not 1** (`zero/runz.cpp`
  `run_tp`). The split's loop passed the option as given, 0 when unset, which drafting clamps to 1. The server used the
  engine's count already. The laptop, `ARC_TP_SIM=1 --gpus 2` (correctness only: a simulated split's speed says
  nothing), greedy, 160 tokens of C++ code; the text is the plain run's in every case:

  | Model | Count | Drafts | Accepted | Tokens a main-model pass | Passes |
  |---|---|---|---|---|---|
  | Qwen3.5 4B | unset before, or 1 given | 84 | 89.3 % | 1.89 | 84 |
  | Qwen3.5 4B | unset now, or 3 given | 137 | 80.3 % | 3.20 | 50 |
  | Qwen3.6 35B-A3B | unset before, or 1 given | 82 | 93.9 % | 1.94 | 82 |
  | Qwen3.6 35B-A3B | unset now, or 5 given | 161 | 75.2 % | 4.10 | 39 |

  Not measured: the speed on real cards. Each verification pass also has more rows to sum between the GPUs.

- **2026-12-11, the server: a long prompt's progress as the GPU finishes each layer** (`zero/clrt.h` `mark_add` /
  `marks_and_list`, `zero/engine.h` `forward`, `tools/server_chat.h`): an event after each layer of a prompt piece of
  256 tokens or more (1,024 on a discrete GPU), read by the wait that was there before; no wait added. Where kernels
  are recorded in lists (`ARC_BATCH`, Alchemist's default), a mark submits the list, so there one every 8 layers.
  - The laptop (125H), Qwen4 35B-A3B UD-IQ4_XS, precise mode, a 9,871-token prompt streamed to `serverz`, A (main)
    B B A:

    | | A | B | B | A |
    |---|---|---|---|---|
    | first count | 650 ms | 63 ms | 50 ms | 613 ms |
    | longest time without a new count | 20.3 s | 1.0 s | 1.2 s | 20.6 s |
    | prompt, tok/s | 208.9 | 201.1 | 208.8 | 204.4 |

    The prompt's speed: -0.8 %, within the spread of either side (A 2.2 %, B 3.8 %). The same text.
  - The same logits bit for bit with the marks on and off (`ARC_PP_MARKS=1`, `--dump-logits`, + 16 tokens): precise
    A0357BBF05FA0C37 (4,096) and CFC2ADEE5C08829B (8,192), fast FEB169BA9FB84B6B and C67BAC3ACCEA5EEE; 40 counts each,
    in order. No memory added on the GPU but the events.
  - With `ARC_BATCH=64` (the laptop, Qwen4 precise, 4,096 tokens, marks off / on / on / off): 253.5 / 249.9 / 255.6 /
    258.6 tok/s, -1.3 % with the marks (drift 2.0 % / 2.3 %); 5 counts, the same logits. Not measured on a discrete
    card, where a launch costs more.
  - Not on a model split over several GPUs: there one count a piece, as before, after one at the start.

- **2026-12-11, tried and dropped: one token's experts summed inside the MoE down kernel (step 2c of
  [plan-b60-generation.md](plan-b60-generation.md)).** The last of a token's experts to finish a row group of
  `moe_down_q` added them up, so the `moe_combine` launch went. Not on main: branch `feat/moe-comb`, 93d75856 and
  1f5109f4. Anyone who tries it again needs these four points:
  - **No gain.** The laptop (125H), Qwen4 35B-A3B UD-IQ4_XS, precise mode, `gpu_sweep -MoeDec` (A: the defaults, B:
    with the sum inside; tok/s tg128, the MoE layer's kernel time, launches a token):

    | Plan, prompt | A | B | B | A | B vs A | MoE time | launches |
    |---|---|---|---|---|---|---|---|
    | `qin` 1, 512 | 15.28 | 15.25 | 14.93 | 15.07 | -0.6 % (drift 1.4 %) | +7.4 % | -40 |
    | `qin` 1, 4,096 | 13.69 | 13.42 | 12.48 | 12.70 | -1.9 % (drift 7.2 %) | +8.0 % | -40 |
    | `qin` 0, 512 | 15.33 | 14.93 | 14.84 | 14.89 | -1.5 % (drift 2.9 %) | +12.0 % | 0 |

    The kernel's extra time takes back what the launches saved. The fast mode, and `qin` 0 at 4,096, were not timed.
  - **One wrong result, not explained.** A precise run of 512 + 16 tokens gave the logits B8027C85A4C151A5, not
    EE15E23252AF67B1. Two earlier runs of the same command were right, and so were 10 fresh runs later under CPU load.
    In one process (512 + 32 tokens), 29 repeats idle and 40 under load equalled their first run. It is not
    proven that the sum caused it. The fences and the count in the ISA (ocloc 26.40, mtl-h) are in the order intended.
  - **The counts outlive an error.** A failed SSD read between a split layer's two down launches left the hits' count
    behind, and every later layer summed too early. 1f5109f4 starts them at zero again; an error forced there gives a
    clean run's logits with it and wrong ones without.
  - **Buffers the driver was not told about.** The kernel reaches its inputs by address, not as arguments. Only kernels
    built with `-DXCACHE` get indirect access (`zero/clrt.h`), so where every expert is in VRAM nothing keeps those
    buffers resident. Found by reading, not fixed.

- **2026-12-11, Xe-LPG (the 125H): one token's MoE down quantizes its input itself by default (`qin` 0 -> 1, both
  modes)** (`zero/gemm/kind_defaults.h` `kMoeXeLPG`):
  - The laptop, Qwen4 35B-A3B UD-IQ4_XS, `gpu_sweep -MoeDec` (the row below; A: qin 0, B: `ARC_MOE_PLAN=qin=1`; tok/s
    tg128, MoE ms over 128 tokens, launches a token):

    | Mode, prompt | A | B | B | A | B vs A | MoE ms | launches |
    |---|---|---|---|---|---|---|---|
    | precise, 512 | 17.87 | 18.04 | 18.08 | 17.93 | +0.9 % (drift 0.3 %) | -4.2 % | -40 |
    | precise, 4,096 | 16.93 | 17.24 | 17.23 | 17.05 | +1.4 % (drift 0.7 %) | -4.3 % | -41 |
    | fast, 512 | 18.57 | 19.70 | 19.70 | 19.57 | +3.3 % (drift 5.4 %) | -2.5 % | -42 |
    | fast, 4,096 | 17.25 | 18.91 | 18.93 | 18.84 | +4.8 % (drift 9.2 %) | -2.3 % | -43 |

    The precise mode wins past its drift at both prompts. The fast mode is even, not slower: its first A ran cold,
    and against the second A, B is +0.6 % / +0.4 %. One setting for both modes.
  - The same output bit for bit: the new defaults' `--dump-logits` after 512 prompt tokens + 16 equal 2a's (qin 0 and
    1 alike) in both modes, precise EE15E23252AF67B1, fast FF01CE915F10ACBF (`ARC_XCPU=0`).
  - The plan line says the register file: precise `moe_down_q [grf256 ... -DQ2F ... -DDN_QIN]` (256 registers, half the
    threads an EU of 128's, the speed above with it), fast `[... -DDN_QIN]` at 128 (Q4_K spills nothing there). No
    memory added.
  - Measured again the same day, while the laptop ran slower (A: `qin` 1, B: `ARC_MOE_PLAN=qin=0`; precise, A B B A):
    512 tokens 15.43 / 14.90 / 14.94 / 14.74, -1.1 % without `qin` (drift 4.5 %); 4,096 tokens 13.58 / 13.53 / 14.00 /
    14.08, -0.5 % (drift 3.7 %). So the gain is not repeated past the drift. The default stays: bit for bit, 40
    launches a token fewer and not slower.
  - Not the Arc 140T (Xe-LPG+): off until its owner runs `-MoeDec`. Every other kind unchanged.

- **2026-12-11, one token's MoE down quantizes its input itself in both modes and on every down type (`ARC_MOE_PLAN=qin=1`,
  opt-in; plan-b60-generation step 2a)** (`zero/kernels/decode_moe.cl` moe_down_q `-DDN_QIN`, `zero/gemm/moe_plan.h`,
  `zero/gemm/strategies/expert.h` plan_experts, `bench/gpu_sweep.ps1` / `.sh` `-MoeDec`):
  - Before, `ARC_MOE_DN_QIN=1` took only the fast mode's vector-decoder down rows; the laptop's Qwen4 (Q4_K down)
    never used it. Now the precise mode's two planes and the staged window's types (Q4_K / Q5_K / Q2_K / Q3_K) too.
  - The laptop, Qwen4 35B-A3B UD-IQ4_XS, `gpu_sweep -MoeModel <it> -Phases A -MoeDec` (`ARC_XCPU=0` for the logits),
    tg128 after the prompt, A B B A (A: the defaults, qin 0; B: `ARC_MOE_PLAN=qin=1`; MoE ms: moe_route ... moe_combine
    over 128 tokens, `--prof-gen`; launches a token, `ARC_LAUNCH_STATS=1`):

    | Mode, prompt | A | B | B | A | B vs A | MoE ms | launches |
    |---|---|---|---|---|---|---|---|
    | precise, 512 | 17.87 | 18.04 | 18.08 | 17.93 | +0.9 % (drift 0.3 %) | -4.2 % | -40 |
    | precise, 4,096 | 16.93 | 17.24 | 17.23 | 17.05 | +1.4 % (drift 0.7 %) | -4.3 % | -41 |
    | fast, 512 | 18.57 | 19.70 | 19.70 | 19.57 | +3.3 % (drift 5.4 %) | -2.5 % | -42 |
    | fast, 4,096 | 17.25 | 18.91 | 18.93 | 18.84 | +4.8 % (drift 9.2 %) | -2.3 % | -43 |

    The fast mode's first A ran cold; against its second A, B is +0.6 % / +0.4 %, within the noise.
  - The same output bit for bit: `--dump-logits` after 512 / 4,096 prompt tokens + 16, both modes, qin 1 against qin 0
    twice (precise EE15E232... / A0357BBF..., fast FF01CE91... / FEB169BA...); the sweep's 4K logits "same" in both.
  - No spills: ocloc 26.40, every down type on mtl-h / arl-h / dg2-g10 / bmg-g21 / bmg-g31 (TM 1, 2 and 4 rows, with
    and without the expert cache). The precise mode at 256 registers (128 spilled 106-156 scratch messages), with
    IQ1_S / IQ3_XXS / IQ3_S at 2 rows (4 rows spilled 2-6 at 256); the fast mode at the plan's own register file but
    Q3_K / Q5_K / Q6_K / IQ2_XS / IQ3_S / IQ2_S at 4 rows, at 256 (2-9 at 128). No memory added (the f32 h it reads
    is moe_gateup's own buffer).
  - Every default unchanged (`KindMoe::qin` false on every kind). The laptop's precise mode beats its drift at 512 and
    4K: the iGPU default is the Researcher's call.

- **2026-12-11, Xe-LPG (the 125H): attn_fa's decode at one sub-group a work-group (`fz` 16 -> 1)**
  (`zero/gemm/kind_defaults.h` `kAttnXeLPG`):
  - The laptop, Qwen4 35B-A3B UD-IQ4_XS precise, `ARC_XCPU=0`, tg128 after the prompt, A B B A (A: fz 16, B:
    `ARC_ATTN_PLAN=fz=1`; tok/s, attention ms over 128 tokens):

    | Prompt | A | B | B | A | B vs A | attention |
    |---|---|---|---|---|---|---|
    | 512 (`gpu_sweep -AttnDec -Quick`) | 17.20 | 17.60 | 17.99 | 17.88 | +1.5 % (drift 4.0 %) | -15.2 % |
    | 4,096 (the same sweep) | 16.20 | 17.07 | 17.08 | 16.76 | +3.6 % (drift 3.5 %) | -28.5 % |
    | 32,768 (`runz --bench-pp 32768 --n 128 --prof-gen`) | 14.92 | 15.30 | 15.35 | 14.96 | +2.7 % (drift 0.3 %) | -28.1 % |

    Against the sweep's other rows' A (~17.9 after 512, ~16.75 after 4K): ~0 after 512, +1.9 % after 4K.
  - The same output bit for bit (`--dump-logits` after 512 / 4,096 prompt tokens + 16, fz 1 against 16).
  - Not the Arc 140T: its kind (Xe-LPG+, `kAttnXeLPGPlus`) keeps 16 until its owner measures `fz=1`. Every other kind
    unchanged.

- **2026-12-11, attn_fa's decode: plan keys `fz`, `fcomb`, `fgate` (opt-in, every default unchanged)**
  (`zero/gemm/attn_plan.h`, `zero/gemm/kind_defaults.h`, `zero/engine_qwen.h` `qsa_float_attention`,
  `zero/kernels/ops_attn.cl` `attn_fa`; `bench/gpu_sweep` `-AttnDec` / `--attn-dec`):
  - `fz` (1 / 2 / 4 / 8 / 16, default 16): attn_fa's sub-groups a work-group. `fcomb=1`: the decode split's parts
    combined in attn_fa by the last split of each row and head group, no `qsa_fa_combine` launch. `fgate=1`:
    attn_gate_quant's work done in attn_fa for up to 8 rows, no `attn_gate_quant` launch.
  - The same output bit for bit: the laptop, Qwen4 35B-A3B UD-IQ4_XS precise, `--dump-logits` after 64 / 512 / 4,096
    prompt tokens + 16: every form (fz 1-16; fcomb 0 / 1; fgate with and without fcomb, with fz=1) equal to the
    defaults. No spills: mtl at GQ 2; ocloc 26.40 bmg-g21 / bmg-g31 at GQ 4 and GQ 8 with u1 (0 scratch messages).
  - The laptop's sweep (`gpu_sweep -Phases A -AttnDec -Quick`, `ARC_XCPU=0`, tg128 A B B A, tok/s B vs A /
    attention ms):

    | Plan | after 512 | after 4,096 | after 32,768 |
    |---|---|---|---|
    | `fz=1` | +1.5 % (drift 4.0 %) / -15.2 % | +3.6 % (drift 3.5 %) / -28.5 % | +2.7 % (drift 0.3 %) / -28.1 % |
    | `fz=2` | -0.9 % / +0.9 % | +0.7 % / -8.4 % | +0.9 % (drift 0.1 %) / -8.4 % |
    | `fz=4` | -1.0 % / -0.8 % | +0.6 % / -8.2 % | – |
    | `fz=8` | -0.5 % / -3.2 % | +0.6 % / -8.4 % | – |
    | `fcomb=1` | -1.4 % / +9.5 % | -1.2 % / +14.4 % | – |
    | `fgate=1` | -1.1 % / -0.2 % | +0.0 % / -0.1 % | – |
    | `fcomb=1,fgate=1` | -1.6 % / +19.2 % | -1.3 % / +16.7 % | – |

    At 512 each row's first B ran ~0.35 tok/s under its second (a first run's cost, not the plan's). At 32K (fz=2 /
    fz=1 only, `runz --bench-pp 32768 --n 128 --prof-gen`, A B B A 14.89 / 15.00 / 15.07 / 14.90 and 14.92 / 15.30 /
    15.35 / 14.96 tok/s; attention 797 -> 730 and 791 -> 568 ms over 128 tokens): `fz=1` gains more the longer the context, and is the candidate for the laptop's
    default (bit for bit; a default change to decide on its own). `fcomb` costs more than the launch it saves here.
    Discrete cards, where a launch costs more, to be measured with the sweep.

- **2026-12-10, `ARC_XCPU`'s default on discrete 16-lane cards: Flash Next only** (`zero/cpu/engine_xcpu.h`
  `xcpu_on`: `hp.hc && !hp.qwen4`; `scripts/options.tsv`):
  - Before: on for every standard MoE model on the B-series (and a Max). After: on for Flash Next only; other models
    off unless `ARC_XCPU=1` / `--opt xcpu`.
  - Andr010 (#123), Qwen4 35B-A3B GSQ IQ3_S, streamed experts, tg256 (tok/s):

    | Card | `ARC_XCPU` on (the old default) | off |
    |---|---|---|
    | B580, Linux (as `ARC_XSPLIT=0`, which also turns XCPU off) | 41.3 | 56.9 |
    | Pro B60 24 GB, `ARC_XCACHE_GB=8`, A B B A (as `ARC_XSPLIT=0`) | 44.45 | 54.68 |

    `ARC_LAUNCH_STATS` on the B580: the same launches a token (816.5 / 814) and host waits (13.8 ms), but 36 waits
    in "XCPU: tiles read" with the GPU idle 8.86 ms a token, against 41 plain reads and 1.93 ms without.
  - With the split kept (C: `ARC_XCPU=0` alone), 2026-12-11, Andr010's Pro B60 (#121, Qwen4, tg256, A default /
    B `OMP_WAIT_POLICY=PASSIVE` / C `ARC_XCPU=0`, A B C C B A): 51.40 / 52.92 / 53.62 / 56.83 / 48.71 / 54.28 tok/s;
    the median step A 17.8 / 17.7, B 17.9 / 18.2, C 17.5 / 17.4 ms. With XCPU on, ~0.3 ms more a step in the median
    and more slow steps. OpenMP's passive wait does not recover it: its CPU experts got slower (0.26-0.33 ms an
    expert, the threads woken each layer).
  - On main after fix/xcpu-gap (the hits queued before the CPU's misses), their B580 (#123), XCPU on in both, A
    default / B `ARC_XSPLIT=0`: 47.96 / 47.26 / 48.27 tok/s. Up from 41.3 before the fix, still under 56.9 with XCPU
    off (on .05).
  - Kept for Flash Next: a Pro B60 on PCIe 3.0 x8, Flash Next IQ3_S, 22.5 -> 26.3 tok/s with it (11-20).
  - Why a default per model and not per run: a choice made from timing would let the timing decide which experts the
    CPU computes, and the CPU's sums differ from the GPU's, so the same prompt at temperature 0 could give other text.
  - Bit for bit wherever the default does not change (iGPUs, Alchemist, Flash Next). Elsewhere the results are those of
    `ARC_XCPU=0`, the GPU's own experts (KL-checked when XCPU came in: it was the CPU's share that moved the logits).

- **2026-12-10, `ARC_XCPU` without the split (bit for bit)** (`zero/engine_moe.h` layer_moe):
  - Before: layer_moe took its split branch, where the CPU's experts are, only with `ARC_XSPLIT` on; `ARC_XSPLIT=0`
    turned `ARC_XCPU` off too (Andr010's B580 / B60 numbers for `XSPLIT=0` were both at once). After: the branch is
    taken where the split is on or `ARC_XCPU` takes the layer. Without the split, the GPU's experts (hits and the
    misses copied over) go in one list, the hits first so ensure sees them in the split's order: one gate / up and
    one down launch after ensure, the CPU's misses beside them.
  - The laptop, Qwen4 35B UD-IQ4_XS, `ARC_XCPU=1 ARC_XCPU_GGUF=1 ARC_XCACHE_GB=4 ARC_XWARM=0`, prompt + 64 tokens:
    main (split on), the branch with `ARC_XSPLIT=0` (twice) and `=1`, and fix/xcpu-gap: `--dump-logits` all equal
    (fast D224DA3BEADEB513, precise 285B47922BC84FFD), 6,869 / 6,826 experts on the CPU in each. tg64 the same
    (fast 16.32-16.43, precise 14.22-14.33 tok/s). With the split off the split layers' line reads "misses read first
    2,338" (one launch after ensure), with it on "hits and misses 2,294".
  - No default changes: the B-series question is now one A B on a card, `ARC_XSPLIT=0` with `ARC_XCPU` on against the
    default.

- **2026-12-10, `ARC_XCPU`: a split layer's hits queued right after the routing read when the CPU takes every miss
  (bit for bit)** (`zero/engine_moe.h` layer_moe, `hits_early`; #123):
  - Before: with every miss on the CPU (no miss copied to the GPU), the hits' kernels waited for ensure, the misses'
    table copy and the checks ("misses read first" in the split layers' line). After: right after the routing read,
    as when the GPU also has misses; no later GPU launch and no table copy when no GPU miss is left.
  - Andr010's B580 (#123, Qwen4 GSQ IQ3_S, streamed experts, `ARC_LAUNCH_STATS`): the GPU idle 8.86 ms a token after
    XCPU's 36 routing reads, against 1.93 ms without XCPU; its effect there is to be measured.
  - The laptop, Qwen4 35B UD-IQ4_XS, `ARC_XCPU=1 ARC_XCPU_GGUF=1 ARC_XCACHE_GB=4 ARC_XWARM=0`, prompt + 64 tokens,
    main / after / after / main: `--dump-logits` equal (fast D224DA3BEADEB513, precise 285B47922BC84FFD). The split
    layers (2,600 reads, fast): hits and misses 0 / misses read first 2,338 (0.019-0.022 ms each) before, 2,294 /
    44 (0.015-0.017 ms) after. tg64 the same (fast 16.11 / 16.14-16.33, precise 14.17 / 14.10 tok/s, warm runs): the
    laptop's gap was already ~0.02 ms, and its GGUF test misses fill no cache.

- **2026-12-10, the expert cache's one-token copies on the copy engine (`ARC_XCOPY`, on by default on discrete cards
  with a copy engine, #165 by lact-lab)** (`zero/xcache.h` ensure, `zero/engine_moe.h`, `zero/clrt.h`):
  - Before: a step's misses (from the RAM tier or the SSD) and the evictions to the tier copied on the compute queue.
  - After: on the copy engine, the RAM tier's and the prefetched copies started before the SSD reads; with the split
    on, the hits' recorded batch is flushed first so they compute meanwhile. iGPUs and cards without a copy engine:
    unchanged.
  - Arc A770 16 GB, Windows, 32.0.101.9175, PCIe 4.0 x16, golden prompt + 128 tokens, `ARC_XWARM=0`, A B B A (A
    `ARC_XCOPY=0`), measured by the author, every pair bit-identical:
    - split off (`ARC_XSPLIT=0`, Alchemist's default since this date): Tiel-Coder 35B-A3B Q4_K_S, `ARC_XCACHE_GB=3
      ARC_XRAM_GB=8` (67 % hits): 19.28 / 19.21 -> 21.10 / 21.10 tok/s (+9.6 %); Qwen4 35B-A3B UD-IQ4_XS precise,
      `ARC_XCACHE_GB=4 ARC_XRAM_GB=8` (87 %): 27.98 / 28.14 -> 28.12 / 27.67 (flat).
    - split on: Tiel-Coder 17.00 / 17.07 -> 19.01 / 19.02 (+11.6 %); Qwen4 precise 24.69 / 24.66 -> 25.83 / 26.03
      (+5.1 %), fast 26.21 -> 27.50 (+4.9 %); Tiel-Coder on a PCIe 3.0 x4 card 4.11 -> 4.29 (+4.5 %).
  - Checks by the author: `ARC_REPLAY` and `ARC_BATCH` on / off bit-identical, with and without the RAM tier; a 2-GPU
    layer split unchanged; `ARC_XVERIFY=1` 0 mismatches over 19,213 tier evictions. On the laptop (an iGPU: the old path),
    Qwen4 35B-A3B UD-IQ4_XS with `ARC_XCPU=1 ARC_XCPU_GGUF=1 ARC_XCACHE_GB=4 ARC_XWARM=0`, 64 tokens: the logits equal
    main's, fast D224DA3BEADEB513, precise 285B47922BC84FFD; the launch budget clean.

- **2026-12-10, `ARC_XSPLIT` off by default on Alchemist (bit for bit)** (`zero/xe2/engine_xe2.h` `xe2_xsplit`,
  `zero/engine_moe.h`):
  - Before: a one-token MoE layer with cached and missed experts ran the cached ones, then read and ran the others
    (two launches each for gate / up and down). After, on Alchemist: the misses read first, then one launch for all.
    Kept on where `ARC_XCPU` is on (its CPU experts are in the split path) and on the B-series and iGPUs.
  - lact-lab's A770 (#165), Windows, PCIe 4.0 x16, the golden prompt + 128 tokens, A B B A, the logits bit for bit
    (tok/s):

    | Model | `ARC_XSPLIT=1` (the old default) | `=0` |
    |---|---|---|
    | Qwen4 35B-A3B precise, `ARC_XCACHE_GB=4`, `ARC_XRAM_GB=8`, 87 % hits | 24.97 | 28.21 (+13.0 %) |
    | Tiel-Coder 35B-A3B, 67 % hits | 17.20 | 19.30 (+12.2 %) |

  - The laptop (iGPU) keeps it: its A B (the Qwen4 35B, `ARC_XCACHE_GB=4`) was within its drift.

- **2026-12-10, MTP drafting on the tensor split (`--gpus N --mtp`, #160 by catduckgnaf)** (`zero/engine_drafters.h`
  mtp_draft_split, `zero/mgpu/engine_tp.h`, `zero/mgpu/engine_tp_shard.h`):
  - Before: drafting off on every split model; `--mtp` with `--gpus N` generated plainly.
  - After: GPU 0 runs the MTP layer, every shard applies its slice of the output head and agrees on the draft.
  - 3 x Arc Pro B50, Linux, compute runtime 26.44, a fresh `serverz -c 16384 --slots 1 --gpus 3` per run, A B B A
    (A plain, B `--mtp --mtp-drafts 3`), measured by the author:
    - Qwen3.8 27B IQ3_S, code edit: 29.14 / 42.10 / 41.71 / 29.07 tok/s (+43.7 %); summary 28.76 / 40.28 / 40.08 /
      29.01 (+39.5 %).
    - Ornith 35B-A3B Q4_K_M, code edit: 81.67 / 73.37 / 66.16 / 81.48 (-14.5 %); summary -11.8 %. With
      `--mtp-drafts 1`: code edit 82.0 -> 96.6 (+18 %), summary +4 %, chat -2 %.
  - Same greedy text with drafting on and off, both models. Without `--mtp` the logits are unchanged bit for bit
    (the author's 1- and 3-GPU dumps against .04; the laptop's `ARC_TP_SIM=1` dumps over 1-4 shards equal main's).
  - Laptop check, Qwen3.8 27B IQ3_S, `ARC_TP_SIM=1`, golden prompt + 64 tokens: the greedy text with `--mtp` equals
    the text without it at 1, 2, 3 and 4 shards, accepting 62 / 85 / 66 / 62 % of the drafts.

- **2026-12-10, sampled constrained output (#151): the first draw from a compacted row** (`tools/sampler.h`
  `sample_first` with a `SparseRow`, `compact_row`; `tools/server_chat.h` reads the full row only when needed):
  - Before (2026.12.10.05): every sampled `json_object` / `json_schema` token read the full row and ran `sample()`
    over it (adjusted()'s copy, the max, the 40 T window, the top k). After: the GPU's compacted row when the server
    has one (one slot, no logprobs); else the full row compacted on the CPU (the m = k + 1 + touched largest logits
    in a small heap, the 40 T window's cut raised to the m-th, every token at or above it), then `sample_sparse`.
  - Same tokens and random draws: `tests/test_sampler.cpp` against `sample()` and the old `sample_first`, 2 x 2,400
    steps with ties, NaN rows, penalties and bias, 0 differ; rows with ties in the top k + 1 fall back to `sample()`.
  - CPU, 248,320 logits (laptop, 200 rows), `sample()` / `compact_row` + `sample_sparse`, ms a token: top k 20, top
    p 0.95, T 0.7: 2.35 / 0.65; with presence 1.0 and 200 recent tokens 2.46 / 0.85; the widest cut it takes, top k 0
    (256), top p 1.0, T 1.5: 2.11 / 0.82, with presence 2.43 / 0.91. No top k (`top_k` -1): its 40 T window held the
    whole vocabulary (32.9 against 30.2 ms), so it keeps `sample()` on the full row. `test_sampler` checks the first
    two cases are no slower than `sample()`.
  - The laptop's 4B, `serverz --slots 1`, sampled `json_object` at zchef2k's settings, 5 timed requests per server, the
    reverse pass (tok/s):

    | Row | .03's order (`ARC_JSON_FIRST=0`) | 2026.12.10.05 | after |
    |---|---|---|---|
    | compacted on the GPU | 20.88 | 20.41 | 21.10 |
    | full (`ARC_LOGITS_FULL=1`, zchef2k's `--slots 4`) | 20.95 / 20.96 | 20.40 / 20.41 | 20.50 (stable requests 20.45-20.68) |

    The full row's "after" in a second run (a warm server first, then the configs forward and reverse): its forward
    pass was disturbed (requests at 14-18 tok/s), so the stable requests: .03's order 20.79-20.90, .05 20.37-20.42,
    after 20.45-20.68 (5 in a row; the reverse pass fell from 20.57 to 18.00 within one server), the compacted row
    21.08-21.10. The full row keeps ~2 % against .03's order: `compact_row`, the first draw's check and, when the
    model's own draw is refused, `sample_allowed` over the row as well. That order is #145's (llama.cpp's: draw from the
    whole chain, then check the token; json_schema length bounds at top k 0), so it stays.

- **2026-12-10, QSA's single-token attention with `ARC_KV_V4R=1`: one q head a sub-group, no spill (bit for bit)**
  (`zero/engine_qwen.h` qsa_attention):
  - Before: Qwen4's QSA decode form with the 4-bit V cache (`attn_decode -DHPG=8 -DHS=2 -DQSA -DQR=4 -DV4R -DQLIST`)
    spilled 384 bytes a thread with the laptop's driver (32.0.101.9175; `runz --spill-scan`, the only one of 113
    forms). Offline builds of the same source (ocloc 26.40, and the driver's own compiler through
    `tools\kernel_isa.ps1 -DriverIgc`, every Meteor Lake name) showed none: only the runtime build spills.
  - After: with `ARC_KV_V4R=1` the form takes 1 q head a sub-group (HS 1): 0 bytes. The key splits are still sized for
    the usual 2 heads a sub-group, so each partial sum and their combination are unchanged. Without `ARC_KV_V4R` nothing
    changes.
  - Bit for bit, Qwen4 35B-A3B UD-IQ4_XS, `--dump-logits` of a 3,949-token prompt and 64 generated tokens, main / this:
    fast FC98BDEF4F4441DB both, precise B7AA1B01286CEA17 both, fast + `ARC_KV_V4R_WIN=256` 9F6F489C1DA2C64E both. (A
    first try that sized the splits for 1 head a sub-group changed the fast mode's logits: halving the splits changes
    the combined sums.)
  - Speed, the laptop's 125H, fast mode, `--bench-pp 8192 --n 64`, A B B A: tg64 16.83 / 18.21 / 18.24 / 18.03 tok/s
    (the first run cold). With the window, tg128 17.56 and 18.16 against 18.13 without.

- **2026-12-10, the expert cache's split launches on the GPU kind's plain row forms (bit for bit, #123)**
  (`zero/engine_moe.h` layer_moe `ex_for`; `zero/gemm/strategies/expert.h` plan_experts' `*_part`;
  `zero/gemm/gemm_op.h` ExpertParams; the warm-up's `warm_split`, `zero/engine.h`):
  - Before: a one-token layer whose experts are part cached and part missed (`ARC_XSPLIT`, on by default) ran its
    cached and its missed experts in two launches, each with the layer's plan made for all NU experts. On the B-series
    that plan holds the HC models' `moe_hc_*` row groups (R 4), so a launch of 1-7 experts ran a quarter of the
    sub-groups. Andr010's B580 (#123, release .05, Qwen4 GSQ IQ3_S precise, `--n 256`): moe_down 335.1 ms with the
    split, 277.3 with `ARC_XSPLIT=0`, tg256 37.1 / 57.2 tok/s.
  - After: a launch over fewer than NU experts (the split's hits, its misses, or the hits alone under `ARC_XCPU`) takes
    the kind's plain rows (`moe_gr_gu`, `moe_rl_gu`, `moe_rl_dn`); whole layers keep the plan's. Switches set by hand
    (`ARC_MOE_GR_GU`, `ARC_MOE_RL_GU`, `ARC_MOE_RL_DN`) still set both. The warm-up runs one token with every layer
    on the partial forms (the same results) so a first split does not build them after ready.
  - Bit for bit, the laptop (whose kind has no `moe_hc_*`, so a build whose partial forms ignore the hand switches
    stood in for the B-series): Qwen4 35B-A3B UD-IQ4_XS, `ARC_XCACHE_GB=4` (1,508-1,603 of 2,600 layers split), 64
    tokens' logits, main and that build with `ARC_MOE_GR_GU=4 ARC_MOE_RL_GU=4 ARC_MOE_RL_DN=4` (whole layers R 4,
    partial launches R 1 in the test build): precise 6CA070F8FECDDBA5 both, fast 0B365FB2967E27FC both; this branch
    without the switches the same two hashes.
  - Speed: the B580's own run decides (`ARC_XSPLIT=0` against the default, as above). On the laptop nothing changes
    (no `moe_hc_*` there).
  - The laptop's `ARC_XSPLIT` on / off with this branch (`ARC_XCACHE_GB=4`, 256 tokens, A B B A): fast 14.44 / 14.56 /
    14.50 / 15.30 tok/s, precise 14.05 / 14.17 / 14.22 / 14.86. The split is no loss here (+2 %, with drift); the host
    waits for the GPU once a layer either way (~1.0-1.1 ms at the routing read).

- **2026-12-10, attn_fa at 8 q heads a sub-group: two passes of 4 where the driver still spills it (bit for bit,
  #123)** (`zero/kernels/ops_attn.cl` -DFA_HP; `zero/clrt.h` narrow_form):
  - Before: the Linux B-series' default (GQ 8 with FA_U1) builds without a spill with ocloc 26.40, but cbetti's B580
    (#123, Linux under KVM, compute runtime 26.05, Qwen4 UD-IQ4_XS precise) spilled the QSA forms 3,392 bytes a
    thread (`-DFA_QSA -DFA_VB`) and 4,288 (`-DFA_QSA -DFA_QSA_SPLIT`) at 256 registers, with no larger register file to
    rebuild at. The laptop driver's compiler (32.0.101.9175) for bmg-g21 through `tools\kernel_isa.ps1 -DriverIgc`
    shows the same: 192 / 207 scratch messages (GQ 4: 0).
  - After: `-DFA_HP=2` runs a sub-group's 8 heads in two passes of 4, each reading the tiles' keys and values again;
    the grid and each head's sums in the same order. The same compiler: 0 scratch messages for all three QSA forms
    (2,063 / 1,500 / 1,287 instructions). It is the rebuild on spill's narrower form for attn_fa at GQ 8, so only a
    driver that spills the usual form takes it. Without it the kernel's code is unchanged (4,257 / 2,926
    instructions, as before).
  - Bit for bit, the laptop, Qwen4 35B-A3B UD-IQ4_XS with `ARC_ATTN_PLAN=gq=8`, a 3,949-token prompt in chunks of 512
    and 16 tokens' logits, GQ 8 / GQ 8 with `ARC_ATTN_FA_DEFS=-DFA_HP=2`: precise 370BD479F099D065 both, fast
    B3C39C29BB37E0B2 both. (This iGPU spills GQ 8 3-12 KB a thread and keeps GQ 2 by default; there the two passes cut
    the precise prompt 65.7 -> 19.3 s.)
  - Speed on the B-series: the owners' run decides (the narrower form engages only where the driver spills).
  - No extra memory.

- **2026-12-10, `ARC_KV_V4R_WIN=N` (opt-in, with `ARC_KV_V4R=1`, KL-checked): the last N keys' V kept as int8 too**
  (`zero/kernels/ops_attn.cl` -DV4W: attn_prep writes it, attn_decode / attn_dsplit / attn_split / QSA's attn_decode
  read it; `zero/engine_setup.h` kv_v4w, `Layer::vwin`):
  - Before: with `ARC_KV_V4R=1` every key's V in 4 bits. After: also a ring of int8 16-key blocks a layer and kv head
    (N keys rounded up to 64), each tagged with the cache block it holds; the generation's attention reads a block's
    int8 copy where the tag matches, else its 4-bit block, which is always written. Prompt chunks read the 4-bit cache
    as before. Not saved with a session (the tags cleared on load, so loaded positions read 4 bits). The 27B's
    single-token form at 6 q heads a kv head takes 2 heads a sub-group with the window: at 3 the laptop's driver
    spilled it 5,664 bytes a thread (0 at 2; each head's sums unchanged).
  - KL on the laptop's 125H, `runz --kl-decode` (the 480 positions of USAGE.md fed token by token), the same f32
    reference; int8 / V4R / V4R + `ARC_KV_V4R_WIN=256` (mean, same top token without near-ties): 4B 0.00104 100 % /
    0.00519 98.3 % / **0.00100 99.6 %**; 27B 0.00065 99.6 % / 0.00314 98.7 % / **0.00085 100 %**; 35B-A3B 0.00477
    98.7 % / 0.00923 97.6 % / **0.00446 98.9 %**; Qwen4 fast, full attention 0.0208 / 0.0272 / 0.0215; Qwen4 fast, QSA
    64 keys 0.0521 / 0.0582 / 0.0515. The 35B by window size: 64 keys 0.00549, 128 0.00491, 256 0.00446, 512 and up
    0.00467. A 2-GPU split (the 4B, `ARC_TP_SIM`): 0.00453 -> 0.00088.
  - Speed, the 27B GSQ-RCO IQ3_S, V4R alone / with the window, A B B A: 8K tg64 4.51 / 4.53 / 4.53 / 4.54 tok/s, 32K
    4.26 / 4.28 / 4.23 / 4.23; the prompts 137.3 / 139.6 / 138.5 / 136.4 and 123.3 / 123.8 / 123.6 / 120.4. Flat. MTP
    with it: 63-69 % of drafts accepted either way (96 tokens of code).
  - Without the switch: `--dump-logits` the same as 2026.12.10.05's bit for bit (27B and 35B-A3B, int8 and V4R).
  - Memory: (128 + 4.25 bytes a dim) x 16 keys a block, ~66 KB a layer and kv head at 256 keys; the 27B's 16 attention
    layers x 4 kv heads 4.2 MB. The memory plan counts it.
- **2026-12-10, the server drafts only while drafting is faster (#127)** (`tools/server.cpp` DraftGuard, its hooks
  in `tools/server_chat.h`; `ARC_MTP_AUTO=0`: off):
  - The laptop (Core Ultra 5 125H), `serverz --mtp --ctx 8192`, two answers of up to 500 tokens per server start,
    thinking off, A B B A (each a fresh server); tok/s of the first / second answer:

    | | drafting at every step (before) | plain (no `--mtp`) | the guard (after) |
    |---|---|---|---|
    | Qwen3.6 35B-A3B UD-IQ4_XS, temperature 1.3, `--mtp-drafts 7` (most drafts refused) | 10.0-10.2 / 11.4-11.6 | 14.8-14.9 / 14.8-15.0 | **13.5-13.8 / 14.0-14.2** |
    | Qwen3.6 35B-A3B, greedy | 25.8 / 32.9 | 21.1 / 21.2-21.4 | **25.3-25.7 / 33.0-33.1** |
    | Qwen3.8 27B GSQ-RCO IQ3_S, greedy | 9.2-9.3 / 13.7-13.8 | 4.6-4.8 / 4.6-4.9 | **9.2-9.6 / 13.3-13.9** |

  - Where drafting loses, the guard ends 5-6 % below plain: the drafted steps before each decision and the tries
    after 256, 512 and 1,024 steps. Where it wins, the probes' cost is within the noise (±1 %).
  - Answers the same: in every row the reasoning and answer text were equal across the three modes (the sampled ones
    with a fixed seed).
  - Tried first and dropped: the average of each step's ms per token (steps whose drafts were all refused weighed as
    much as those that commit four; the greedy 35B-A3B went off, 18-20 tok/s), a decision after 12 drafted steps at
    a 3 % margin (its first answer went off at 21.0-21.4), probes of 3 steps every 32 (the 27B 3-5 % slower).

- **2026-12-10, the B-series' one-token experts on the HC models (#121)** (`zero/gemm/kind_defaults.h`
  moe_hc_rl_dn / moe_hc_gr_gu_2p / moe_hc_rl_gu_1p, read in `zero/gemm/strategies/expert.h` plan_experts; Qwen4 and
  Flash Next only, one token only):
  - Before: gate / up 1 row a sub-group, row groups of 1; after: precise (two passes) gate / up 4 rows a sub-group,
    down row groups of 4 (`ARC_MOE_GR_GU=4` + `ARC_MOE_RL_DN=4`); fast (one pass) gate / up and down row groups of 4
    (`ARC_MOE_RL_GU=4` + `ARC_MOE_RL_DN=4`). The fast mode does not take 4 gate / up rows: its one-pass form spilled at
    128 registers on the B60.
  - Measured by the owners: three Pro B60s agree on the forms; metalchef1's A B B A of the combination, Qwen4
    UD-IQ4_XS precise, generation +1.6 %.
  - Answers the same: the laptop (Core Ultra 5 125H), `runz --tokens-file` (480 code tokens) `--n 16 --dump-logits`,
    `ARC_XCPU=0`, SHA256 equal to the defaults' with each switch alone and both combinations: Qwen4 UD-IQ4_XS fast
    `23CF312ACFC758F6` (6 of 6), precise `9E40D2857928E24F` (the combinations and RL_DN alone), Qwen3.6 35B-A3B
    `51FC2C2A1565D0D9` (6 of 6).
  - Spills: ocloc 26.40 bmg-g21, at 128 registers, moe_gateup_q / moe_down_q with these forms and today's, IQ4_XS /
    Q4_K / Q5_K / Q6_K, with and without the expert cache: 0 scratch lines in all 96. (The laptop's mtl builds spill at
    128 even with today's forms, and GR_GU=4 more: there the kernels run at 256 as before; this default is the
    B-series' only.)

- **2026-12-10, single-GPU runs pick the best-linked alike discrete card (`gpu_order.txt`)** (`zero/clrt.h`
  `ClRt::link_order`):
  - Before: when `--gpus` is 1, `link_order` stopped at 1 GPU, leaving the driver's GPU 0 even on hosts where
    GPU 0 sits on a slower chipset PCIe slot.
  - After: for single-GPU runs without `ARC_GPU_ORDER` or `ZE_AFFINITY_MASK`, `link_order` orders all alike discrete
    GPUs by host-link bandwidth, picking the fastest-linked card as GPU 0.
  - Measured on Windows 11, 2x Intel Arc A770 16 GB (GPU 0 PCIe 3.0 x4 ~1.82 GB/s, GPU 1 PCIe 4.0 x16 ~16.11 GB/s,
    driver 32.0.101.9175), `Qwen3.5-9B-UD-Q4_K_XL`: load 5.6 -> 3.0 s (`5613 -> 3049 ms`), `tg8` 48.8 -> 51.6 tok/s
    (`48.84 -> 51.59`); logits bit-identical (`SHA256 18A29644F061F6A72AE89080804201FD744DDF5C3844D89A74B74F8C187BDFCA`).

- **2026-12-10, the server's warm-up builds the forms a long prompt and a batched step use (#151)** (`zero/engine.h`
  warm_up_once: with `--slots` > 1 the batched step over 2 .. slots slots; on every start a 64-row chunk (the 9-319 row
  forms of a long prompt's last chunk); after an update, on QSA models, a prompt past the trained 2,048 keys and 1-8
  row steps there; the marker "w3" -> "w4"):
  - The laptop (Core Ultra 5 125H), Qwen4 35B-A3B UD-IQ4_XS, `serverz --slots 2 --ctx 16384 --fast`, `ARC_KLIST=1`:
    kernel forms first used after the server was ready. Before: 11 in a first 4,300-token prompt, 3 in the first two
    requests at once. After, first start after an update: 0 and 0 (the warm-up 10.1-10.6 s); later starts: the
    prompt's 23 forms come from the kernel cache (about 0.1 s in all).
  - Answers the same: a 4,300-token prompt and two requests at once, greedy, reasoning and answer text equal to
    main's (the marker path and the full warm-up).

- **2026-12-10, Alchemist (XeHPG): `ARC_HC_W8`, `ARC_MOE_Q2_GEMM` and `ARC_MOE_Q2F_GRF=fit` by default, owner-measured**
  (`zero/gemm/kind_defaults.h` kind_entry's XeHPG row):
  - Before: all three off on Alchemist (`ARC_MOE_RG_KQ` on there since 2026-12-07); on by default on Xe-LPG /
    Xe-LPG+ / the 140T, Xe2-LPG (HC_W8 and fit), the B-series and Xe3-LPG.
  - After: all three on for Alchemist. HC_W8 and Q2_GEMM move the logits the way they do on the other kinds
    (KL-checked as theirs); Q2F at 128 is bit for bit, the register file only.
  - Measured by an owner, an A770 16 GB (#125, Windows 11, driver 32.0.101.9175, PCI 0x56a0), Qwen4 35B-A3B
    UD-IQ4_XS precise on dab6c2ea:
    - HC_W8, pp4096 A B B A: 809.8 / 809.9 -> 846.9 / 848.4 tok/s (+4.7 %), the mixers 654 -> 432 ms; KL-checked as on
      the other kinds.
    - Q2_GEMM, pp4096 A B B A: 810.4 / 809.3 -> 912.7 / 911.8 tok/s (+12.6 %), `moe_gateup` 1,569 -> 733 ms plus
      `decode_w8` 18.5 -> 317 ms; bit-identical SHA256 on a 1,998-token prompt. Both together: 809.8 / 808.5 ->
      959.1 / 961.6 tok/s (+18.7 %). 0 spills everywhere.
    - Q2F=fit, `--bench-pp 512 --n 128 --prof-gen` A B B A: tg128 34.64 / 35.44 -> 36.72 / 36.15 tok/s (+4.0 % mean,
      +2.8 % against the warm A2), `moe_gateup` 251.5 -> 225.5 / 222.7 ms (-10.9 %); bit-identical SHA256, 0 spills.
      `gpu_sweep -Grf`: `moe_gateup_q` -12.1 % at 128, 0 spills.
  - `ARC_HC_W8=0`, `ARC_MOE_Q2_GEMM=0` and `ARC_MOE_Q2F_GRF=256` turn them back. The other kinds unchanged.

- **2026-12-10, JSON output and tool calls with `top_k` 0: the drawn token checked first, and bounded strings' plain
  tokens without a parse (#145)** (`tools/sampler.h` sample_first, `tools/json_constraint.h` free_room_after,
  `tools/server_chat.h`; `ARC_JSON_FIRST=0` the old order, `ARC_JSON_FREE=0` every candidate parsed):
  - The laptop (Core Ultra 5 125H), Qwen4 35B-A3B UD-IQ4_XS, `serverz --ctx 8192`, thinking off, 160 tokens, a
    `json_schema` shaped like the owner's (an anyOf of two objects with a free-text string, with and without
    `minLength` / `maxLength`), min_p 0.05, repeat_penalty 1.05, temperature 0.8, seed 7. A = main before, B = this;
    A B B A, tok/s (A1 overlapped a CPU-heavy job, so A2 is the before):

    | Row | A1 | B1 | B2 | A2 |
    |---|---|---|---|---|
    | `top_k` 0, bounded string | 1.70 | 15.50 | 15.52 | 1.78 |
    | `top_k` 0, free string | 8.12 | 15.50 | 15.48 | 8.60 |
    | `top_k` 40, bounded string | 15.17 | 16.15 | 16.17 | 16.69 |
    | `top_k` 40, free string | 15.20 | 16.17 | 16.20 | 16.73 |

    `top_k` 0 is about 9x faster with bounds and 1.8x without; `top_k` 40 is within A's drift.
  - Answers: greedy tokens unchanged. Sampled tokens differ from before (the draw comes first, as in llama.cpp). B's
    four answers at 1,500 tokens all finished (460-475 tokens) and passed the schema: a valid kind, the content's
    length within its bounds. A tool call with a required array parameter came out the same and valid with
    `ARC_JSON_FIRST` 1 and 0 at `top_k` 0 and 40.
  - Unit tests (`tests/test_json.cpp`, `tests/test_sampler.cpp`): 9,142 plain pieces within a string's remaining
    length all accepted by the full check, 1,148 pieces one character too long all refused; a `pattern` string
    gets no shortcut.

- **2026-12-10, one token's MoE down kernel quantizes its own input: `moe_quant`'s launch gone, opt-in
  (`ARC_MOE_DN_QIN=1`), bit for bit** (`zero/kernels/decode_moe.cl` moe_down_q -DDN_QIN dn_q32,
  `zero/gemm/strategies/expert.h` plan_experts; plan-b60-generation step 2 (a)):
  - With the switch, `moe_down_q` at one token reads the slot's f32 h from `moe_gateup_q`, and each lane quantizes
    the 32-value block it multiplies in that step with `moe_quant`'s steps (the block's amax, the same products and
    roundings). The `moe_quant` launch goes: one launch fewer a MoE layer.
  - Where: the one-token vector path (down rows with a vector decoder: Q4_0, Q8_0, IQ4_NL, IQ4_XS, Q6_K, MXFP4, the
    IQ1-IQ3 codebook types), not the down through decode + GEMM with mins (q2dn, which needs `moe_quant`'s sums).
    Left out because no model on the laptop reaches them to check bit for bit: padded expert rows (Flash Next's 640
    in 768, Inkling's padding: `-DFV`'s packed tail) and two passes (`-DQ2F`: Gemma 4, Flash Next precise). K-quant
    down rows keep `moe_quant` (Qwen4's UD-IQ4_XS: every layer's down rows Q4_K, so the switch changes nothing there).
  - Logits bit for bit, `runz --dump-logits`, 48 generated tokens, =0 against =1: Qwen3.6 35B-A3B UD-IQ4_XS (its
    IQ4_XS and Q6_K down layers). Launches a token (`ARC_LAUNCH_STATS=1`): 632 -> 592.
  - Registers: its Q6_K form spilled 64 bytes a thread at 128 on Meteor Lake (`--spill-scan`, 4 rows), so with the
    switch that form is built at 256 (the scan then 0 of 83 forms; the logits the same). Other kinds unscanned.
  - Speed on the laptop's 125H (the 35B, `--bench-pp 512 --n 128 --prof-gen`, =0 / =1 / =1 / =0 / =0 / =1, before
    the Q6_K form's 256 registers: its 128-register build spilled there, so its time is the rebuild's at 256): tg128
    20.45 / 21.69 / 20.96 / 20.68 / 19.84 / 20.44 tok/s, =1 +3.5 % on average but inside the laptop's drift. The
    profile is the firmer number: `moe_down` 554 -> 596 ms over 128 tokens against `moe_quant`'s 29 ms gone, the
    kernels +0.10 ms a token (+2 %), the launches 40 fewer. So opt-in: a discrete card, where a token's launches
    weigh more against its kernels, to measure (the B60's `--prof-gen` A B B A).
  - A first form, h quantized once per work-group into local memory behind a barrier, was bit for bit too but
    slower (the 35B tg128 21.66 -> 21.43, `moe_down` +10 %): dropped.
  - Defaults unchanged (the launch budget's 35B row equal). No extra memory.

- **2026-12-10, `moe_rg`'s tile in two halves when the driver says the whole tile spills, bit for bit** (`zero/clrt.h`
  the rebuild on spill's narrower forms; #125, #151):
  - Before: zchef2k's A770 on Linux (compute runtime 26.05) built the 16-slot `moe_rg` at 256 registers with spills:
    896 bytes a thread for Q4_K experts (QT 12), 288 for Q5_K (QT 13). The rebuild on spill had no narrower form of it.
  - After: the rebuild's second step lists `-DRG_TH=8` (the tile in two halves, `ARC_MOE_RG_TH=8`'s form) for the
    DP4a `moe_rg`, used when it spills less. Not for the XMX forms or a form with `RG_TH` already set. ocloc 26.40
    (dg2-g10, QT 12 / 13 / 21 / 23, with and without XCACHE) spills in neither form, so the users' compiler and the
    Windows driver keep the whole tile.
  - Speed, the owner's A770 (#151, zchef2k, Qwen4 35B-A3B Q4_K_M, `--gpus 1`, pp4096, a6630b07, A B B A):
    `ARC_SPILL_REBUILD=0` (the whole tile, spilling) 697.6 / 705.4 and 705.3 / 706.4, mean 703.7 tok/s; the default
    (halves for QT 12 / 13, both logged) 721.8 / 721.6 and 721.1 / 722.3, mean 721.7: **+2.6 %**, runs within 1 tok/s
    of each other on each side.
  - Results: bit for bit by construction (the same sums in the same order per slot, as the opt-in switch's goldens
    showed on 2026-12-08).
  - Memory: none.

- **2026-12-10, the B-series' verification GEMV `gemv_mt_v` at 256 registers from rows x tokens 20 on, bit for bit**
  (`zero/gemm/kind_defaults.h` gemv_mt_v_grf256_from, `strategies/gemv.h` plan_gemv_mt; #121):
  - manoreken2's Pro B60 (Windows, .10.01, the 27B GSQ IQ3_S `--mtp --spill-scan`) printed 22 `gemv_mt_v` forms
    spilling at 128: `-DGROWS=5` at TB 4-8, QT 16-29, 128-1,920 bytes a thread. The 2026-12-09 rule (256 from rows x
    tokens 15) took `gemv_mt` only, since ocloc 26.40 bmg-g21 gives `gemv_mt_v` 0 at 128; that card's driver
    compiles it differently. catduckgnaf's B50 (#154) had shown the same forms (QT 16-22, TB 5-7).
  - The B-series now builds one-pass `gemv_mt_v` at 256 from rows x tokens 20 (5 rows x 4 tokens, the smallest
    form that spilled), at once instead of twice through the rebuild. The fused two-pass form (`-DQ2F`) keeps 128,
    which a B60 measured faster for MTP. `ARC_GEMV_MT_GRF=128` keeps 128 for an A B.
  - Outside `--spill-scan` the rebuild on spill (`ARC_SPILL_REBUILD`, `zero/clrt.h` spill_rebuild, checked at every
    kernel's creation, cached builds included) already ran these forms at 256 on that card: the change saves the
    second build of each form and makes the scan clean. No speed change expected.
  - The register file changes no result. The other kinds unchanged (the rule reads 0 there). No extra memory.
- **2026-12-10, the Arc 140T / 130T: Flash Next precise mode's PLE pair as the file's weights when BF16 does not hold
  them (#127)** (`zero/engine_load.h` ple_exact_ok, `zero/engine.h` the load's line):
  - Precise mode loads the PLE key and value as exact rows (`load_exact`): BF16 where the values are BF16, else f32.
    The PLE block runs those in `hc_gemm_f32` from 9 rows, and f32 rows mean `-DHC_F32`, the form that lost the 140T's
    GPU (the mixers' rows, the item below). A Flash Next file whose PLE matrices are quantized reaches it there in
    every prompt.
  - On the 140T / 130T such a pair now loads as the file's own weights, the fast mode's PLE path (the int8 GEMMs),
    with a line in the load's log; a BF16-exact pair stays as it was. The pair goes together: `ple_block` picks its
    path from the key's type.
  - Cost there: the PLE block as in fast mode, 0.15 % (key) and 0.45 % (value) off the two-pass reference on 83
    tokens (2026-11-22's measurement of Q8_0 rows); the rest of precise mode unchanged.
  - Not run: no Flash Next file fits on the laptop's drive now. The other kinds unchanged (the rule reads false), so
    their logits are the same by construction; runz and serverz build. No extra memory (less on the 140T).
- **2026-12-10, the Arc 140T / 130T: HC mixer rows that no Q8 form holds exactly load as Q8_0, not f32 (#127)**
  (`zero/engine_load.h` hc_f32_rows_refused / hc_mixer_weight, `zero/engine.h` the load's line):
  - pengsolaris's 140T (Linux, Qwen4 UD-Q4_K_XL, fast mode, `--bench-pp 4096 --n 64 --mtp`, `ARC_ZE_SYNC_EACH=1
    ARC_GPU_WAIT_S=10`): "kernel hc_gemm_f32 did not finish within 10 s". Without `--mtp` no hang, fast or precise.
  - The cause: the UD files' MTP block has Q5_K mixers (blk.40.hc_attn / hc_ffn up and down_inject,
    nextn.hc_head_down / up: 6 matrices). Neither exact Q8 form holds them, so they loaded as f32 rows even where
    12-08's rule refuses ARC_HC_Q8EXACT=0's f32 rows. With `--mtp` the MTP block's mixers run over every prompt chunk
    in `hc_gemm_f32 -DHC_F32`, the form that lost that card's GPU on 12-08. The laptop's load: "6 as f32".
  - Now on the 140T / 130T such a matrix is requantized to Q8_0, with a line in the load's log. The main layers of
    this file are Q8_0 / Q6_K and stay exact.
  - Laptop, Qwen4 UD-IQ4_XS, the rule forced (a test hook, not committed), the golden prompt `--n 128 --mtp`: tokens
    and `--dump-logits` the same bit for bit in both modes; MTP acceptance fast 50.0 -> 48.7 %, precise 56.2 -> 57.3 %;
    the MTP block takes the int8 mixers, so no `hc_gemm_f32` runs; the owner's bench line runs clean.
  - Which files the rule could reach beyond the MTP block: those whose main layers' mixers are neither Q8_0 nor Q6_K
    nor BF16 (Q5_K, Q4_K or IQ mixers in a lower quant). Emulated on the laptop by passing Qwen4's mixers through
    Q5_0 rounding, KL against the f32 reference (480 tokens): f32 rows 0.093 / 0.116 (precise / fast), requantized
    0.107 / 0.097, the file as is 0.0056 / 0.029. Such a file loses far more to its own mixers' rounding than to the
    requantization.
  - The other GPU kinds unchanged (the rule reads false there). Memory: a requantized matrix takes a quarter of its
    f32 bytes (the MTP block's 6, about 12.6 M values: ~50 MB as f32, ~13 MB as Q8_0, ~37 MB less on the 140T).
- **2026-12-10, the B-series' Q8_0 expert tiles on XMX at 256 registers, bit for bit** (`zero/gemm/layer.h`
  xmx_fits128; #121):
  - manoreken2's Pro B60 (Windows, .10.01, `--spill-scan`) printed `gemm -DACT32 -DMOE_TILES -DQTYPE=8 -DXMX -DTP=8`
    spilling 4,544 bytes a thread at 128. Ocloc 26.40 bmg-g21 gives it 0, so 12-09's table kept the tiles of 8 at 128.
  - The B-series (Xe2-HPG) now builds them at 256. Lunar Lake, Panther Lake and the Max keep 128 (no spill reported).
  - Outside `--spill-scan` the rebuild on spill (`ARC_SPILL_REBUILD`) already ran this form at 256 on that card: one
    build instead of two and a clean scan, no speed change expected. `ARC_MOE_GRF=128` still decides by hand.
  - The register file changes no result. Other kinds unchanged. No extra memory.

- **2026-12-10, `ARC_TP_ATT_QSPLIT=1` over uneven GPU counts, and the attention plan per split GPU (opt-in)**
  (`zero/mgpu/engine_tp_shard.h` qsplit_ok / tp_range, `zero/gemm/strategies/attn.h` attn_plan; #157 by catduckgnaf):
  - Before: the q-head split needed the GPU count to be a multiple of the kv-heads, so Qwen4 over 3 kept its attention
    whole on every GPU. The attention plan was built before the split divided the heads.
  - After: q-heads 4 / 4 / 8 over 3; the plan rebuilt when a GPU's q-heads per kv-head change.
  - Speed (3 x Pro B50, Linux, Qwen4 UD-IQ4_XS, A B B A, drift under 0.25 %): pp4096 1,043 -> 1,081 (+3.6 %), tg128
    44.8 -> 46.6 (+4.1 %), pp16384 916 -> 1,020 (+11.3 %). Ornith 35B-A3B -2.6 % / -1.5 % (it keeps `ARC_TP_ATT_KVSPLIT`).
  - Accuracy: KL against one GPU 0.00792 / 0.00419 (prompt / decode), default split 0.00735 / 0.00343; same top token
    98.6 % decode, 97.9 % prompt: opt-in. Without the switch, logits byte-identical to main (their runs; here: see the
    merge check). Server logprobs = `runz` logits within 1e-13.
  - Memory: none added.

- **2026-12-10, runz ends when a split model gives up on a GPU** (`zero/mgpu/engine_tp.h` tp_gave_up_exit,
  `zero/runz.cpp` main; #131):
  - Before: catduckgnaf's Pro B50 (Linux), `ARC_TP_OVERLAP=1 ARC_TP_SIM=1 --gpus 3`. "no sum completed for 120 s",
    "GPU 0 does not answer: given up on", then no exit: 215 % CPU after 11 minutes, killed by hand, dmesg clean. On
    the 3 real cards the same run is fine.
  - After: when the split gives up on a GPU outside serverz, runz's main ends with `_Exit` and code 5 (gpufail's
    Other) as soon as the error is printed: no destructors or exit handlers, which can wait on the threads given up on.
    A 20 s backstop ends the process if anything still blocks before that. serverz is unchanged.
  - Checked on the laptop (Windows), the 4B, `ARC_TP_SIM=1 --gpus 3 ARC_TP_TIMEOUT=10 ARC_TP_HANG=1:5`, with
    `ARC_TP_OVERLAP` 0 and 1: the error, then exit code 5 after ~30 s. On main the same runs exit with code 1 after
    ~30 s, so the Windows path did not spin. The spin is Linux's, not reproduced here.
  - Not reproduced: the hang itself. SIM + OVERLAP over 3 and 2 runs clean here, even with every simulated shard
    forced onto one compute queue (a temporary local build).
  - Speed, accuracy and memory: unchanged (only the path after a give-up).

- **2026-12-10, Qwen4's precise mode batches its slots** (`zero/engine_slots.h` batch_ok; #151):
  - Before: `batch_ok` required int8 attention, and Qwen4's default precise mode turns it off (f32 scores), so its
    slots ran one at a time, on one GPU and on every split. zchef2k's 2 x A770 (`serverz --split layer`, no `--mtp`):
    precise 44.6 / 42.5 / 44.9 tok/s together at 1 / 2 / 4 slots, while the fast mode went 55.5 / 68.1 / 72.3.
    The batched pass already ran precise mode's float attention per sequence (since the precise repair of
    2026-11-13); only the gate was closed.
  - After: `batch_ok` also passes for an HC model in precise mode. A model with an MTP head loaded still doesn't batch
    (an HC model's batched verification: not done).
  - Laptop (Core Ultra 5 125H), Qwen4-35B-A3B UD-IQ4_XS, `runz --bench-batch 4 --ctx 8192`, tok/s of all slots
    together at 1 / 2 / 3 / 4 slots (before: each slot alone, 1.0x):

    | Case | 1 | 2 | 3 | 4 | 4 slots |
    |---|---|---|---|---|---|
    | precise, ~400-token prompt | 17.4 | 21.3 | 27.7 | 31.1 | 1.78x |
    | precise, `ARC_QSA_TOPK=64` (sparse rows) | 17.4 | 21.4 | 27.4 | 31.4 | 1.80x |
    | precise, ~3K tokens a slot (past 2,048 keys) | 16.5 | 19.8 | 24.9 | 28.6 | 1.73x |
    | fast (unchanged), ~400 tokens / ~3K | 19.0 / 18.6 | 28.2 / 26.9 | 36.7 / 35.0 | 41.2 / 39.4 | 2.15x / 2.11x |

  - Accuracy: **bit for bit**. In all five cases the batched steps' logits (4 slots x 8 steps) equal each slot's
    alone. One slot is unchanged (the gate only applies with 2 or more slots).
  - Memory: none extra (the batch rows' buffers were already made for the slots).

- **2026-12-10, the tensor split's per-GPU fit check** (`zero/mgpu/engine_tp.h` fit_warnings, `zero/runz.cpp` run_tp,
  `tools/server_load.h`; #131):
  - Before: manoreken2's 4 x B60 on a 1 TB Windows box. Every `--ctx` given on the tensor split was taken without a
    word. The fit check (`fits_share`) ran on one GPU and per layer-split stage only, and the split's fall-back to one
    GPU needs a failed allocation, which WDDM doesn't give (it pages to RAM). Their 262K runs did fit (16.66 GiB a
    GPU); the "RAM the GPU maps" there was the expert RAM tier, and the 76 s first token is a first-step cost.
  - After: each shard is checked on its own GPU as one GPU is: a line per GPU that doesn't fit, with the `--ctx` that
    would. `runz --must-fit` exits with code 6; serverz warns when `--ctx` is given. Under `ARC_TP_SIM` a shard
    counts 1 / N of the one GPU, as `--ctx auto` does there.
  - Checked on the laptop, the 4B, `ARC_TP_SIM=1 --gpus 2 --ctx 4096`: no line. With `ARC_GPU_MEM_GB=3`, a line per GPU
    ("2.06 GiB of its 1.50 GiB share less 0.2 for the driver"), and with `--must-fit` exit 6. The one-GPU line is unchanged.
  - Speed, accuracy and memory: unchanged (a check at load).

- **2026-12-10, a split model's direct GPU-to-GPU sums: opt-in on Alchemist, and only at least as fast as host memory
  elsewhere** (`zero/mgpu/engine_tp.h` choose_sums, `zero/clrt.h` kind_for; #156):
  - Before: zchef2k's 2 x A770 (Linux xe, compute runtime 26.05), `serverz --gpus 2 --split tensor`. The links timed
    9.3 GB/s direct against 10.9 through host memory, and the 0.8x rule chose direct. The whole host reset in the
    kernel warm-up, with no kernel log. With `ARC_TP_P2P=0` it was stable on 2026.12.05.05 and 2026.12.09.09.
  - After:
    - on Alchemist, host memory unless `ARC_TP_P2P=1` / `=prompt`, and no direct copy timed at start;
    - elsewhere, direct only at >= 1.0x of host memory (B-series pairs 0.98x, for #17's two B60s at 14.1 against 14.2
      GB/s, measured +13-17 % on the 4K prompt);
    - the 0.5-0.8x prompt-only split only on Max stacks (#48).
  - Speed: two A770s lose nothing measured (their direct path wasn't measured faster, and it reset the host).
    MaineTim's chipset-x4 board (#19: 2.4 host, 2.4-2.7 direct) and #17's B60s choose as before.
  - Accuracy: **bit for bit**. The path only moves the same parts, added in rank order. Hashes from earlier runs: host,
    direct and `=prompt` equal under `ARC_TP_SIM` (11-19); #17's `cmp` of 16 tokens' logits on two B60s. Not run on two
    GPUs here (no second GPU); built for Windows.

- **2026-12-10, Alchemist's `attn_fa` one row at a time from 3 q heads a sub-group (`u1`), bit for bit**
  (`zero/gemm/attn_plan.h` plan_attention; #125):
  - Before: zchef2k's A770 (Linux, compute runtime 26.05) printed `attn_fa` at GQ 4 spilling 3,296 / 3,456 bytes a
    thread with `FA_QSA` / `FA_QSA_SPLIT`. `u1` was on only above 6 q heads.
  - Ocloc 26.40 dg2-g10 at 256 registers, scratch messages plain / split, without -> with `FA_U1`:

    | GQ | `FA_QSA` | `FA_QSA_SPLIT` |
    |---|---|---|
    | 2 (the default) | 0 -> 0 | 0 -> 0 |
    | 3 | 37 -> 0 | 40 -> 0 |
    | 4 | 128 -> 0 | 161 -> 0 |
    | 6 | 276 -> 91 | 361 -> 161 |
    | 8 | 797 -> 386 | 870 -> 500 |

    At 128 registers GQ 4 still spills with it (277 / 309). Above 4 q heads Alchemist spills either way.
  - After:
    - `u1` on Alchemist from 3 q heads;
    - `gq` at most 4 there: a larger value, by hand or from the sweep, is lowered to 4 with a note.

    The default (2) is unchanged, so this applies only to `gq` set by hand or by the sweep. Speed: not measured (no
    Alchemist here); the spill-free forms are the ones to time.
  - Accuracy: **bit for bit** (`FA_U1` only changes the loop's unrolling). `tests/test_attn_plan` covers the new rule.
  - Also checked: `moe_rg` Q4_K / Q5_K (QT 12 / 13) with and without `XCACHE` and `RG_IMUL` has 0 scratch on dg2-g10
    and bmg-g21 with 26.40. Nothing changed there.

- **2026-12-10, QSA's decode attention, step 2: the dense rows split too, the precise combine once a split, a cheaper
  list, and the shard target `qsh` (opt-in); KL-checked** (`zero/engine_qwen.h` qsa_float_attention / qsa_attention /
  qsa_seq, `zero/kernels/ops_attn.cl` qsa_fa_combine -DFA_COMB_LDS, `ops_flashnext.cl` qsa_select -DQSA_LIST and
  qsa_tq, `zero/gemm/attn_plan.h` qsh):
  - What changed, under `qsl` 1 (the default; `qsl=0` the way back):
    - rows up to 2,048 keys (dense: every key read) split over the tiles toward `dsg` sub-groups too;
    - the split count capped at half the seen tiles (2 tiles a split at least), the seen tiles counted as top-k / QR + 2;
    - precise mode's combine: each split's max, sum and scale read and computed once, into local memory, not by each
      of the 256 work-items. Same sums in the same order;
    - `qsa_select`'s list built from each word's tile mask (1,944 instructions on mtl-h against step 1's 2,009);
    - the tail's copy and the indexer's queries in one kernel, `qsa_tq`;
    - `qsh=N` (opt-in, 0 the default): a tensor shard's own target in place of `dsg`. One GPU never reads it.
  - Laptop (Core Ultra 5 125H), Qwen4 35B-A3B UD-IQ4_XS, A B B A of `qsl` 0 / 1 / 1 / 0, the kernels' ms over the run:

    | | tok/s | attention | combine | select |
    |---|---|---|---|---|
    | precise 512 keys, tg128 | 17.29 / 17.68 / 17.66 / 17.65 | 169 -> 110 | – | – |
    | precise 4K, tg64 | 16.39 / 16.62 / 16.63 / 16.55 | 251 -> 217 | 36 / 36 | 50 / 50 |
    | precise 32K, tg64 | 14.78 / 15.35 / 15.38 / 14.88 | 536 -> 397 | 37 / 37 | 71 -> 72 |
    | fast 512 keys, tg128 | 18.59 / 19.34 / 19.39 / 19.42 | 66 / 66 | 9 / 9 | – |
    | fast 4K, tg64 | 18.42 / 17.20 / 18.53 / 18.47 | 73 -> 58 | 28 -> 18 | 49 -> 54 |
    | fast 32K, tg64 | 17.43 / 17.70 / 17.88 / 17.55 | 152 -> 105 | 34 -> 18 | 70 -> 75 |

    (fast 4K's 17.20: one slow run, its kernels the same as the next run's; fast 512 has no dense split, the first
    run cold.) The precise combine, a build without `FA_COMB_LDS` against one with it, 32K tg64, A B B A: 14.79 /
    15.30 / 14.99 / 15.25 tok/s, combine 81.0 (cold) / 25.8 / 25.8 / 39.1 ms: -34 % against the warm run.
  - The B60 (Andr010, step 1 at 32K precise: select 74, combine 62, attention 48 ms) is the card this was for: its
    numbers to come from a run of this build.
  - Accuracy:
    - bit for bit with `qsl=0` in both modes (topk 64 hashes = main), the 4B and 27B = main, `FA_COMB_LDS` = the
      combine before it (c1fca41406a576b7);
    - against f32, 480 positions, `qsl=2` (the list checked every step, 0 rows differ): precise KL 0.01057, max 0.747
      (pos 327, margin 0.71), 99.1 % the same top token without near-ties; fast 0.0343, max 0.991 (pos 229), 94.6 %;
    - against `qsl=0`, 128 decoded: precise 512 0.00007 / max 0.0089, 4K 0.00007 / 0.0054, 32K 0.00088 / 0.0193,
      100 % without near-ties; fast 4K 0.0064 / 0.073, 32K 0.0050 / 0.087. The 32K max comes from the text: step 1's
      build (main) on the same text gives the same numbers (0.00088 / 0.01931, 121 / 121).
    - `qsh`: on one GPU not read (precise topk 64, `qsh=128` = c1fca41406a576b7). On a 2-GPU tensor split
      (`ARC_TP_SIM=1`, precise, a 4,096-token prompt, 64 tokens generated, logit dumps compared row by row up to the
      first different top token), against `qsl=0`: `qsl=1` KL mean 0.00023 / max 0.0072, the top tokens first apart at
      row 55 of 65; `qsh=128` 0.00000 / 0.00018, the same top token at all 65 rows (by the formula, the earlier split's
      32 splits of 8 tiles); `qsh=256` as `qsl=1` to 5 decimals. Four different hashes. Speed under `ARC_TP_SIM` says
      nothing (one GPU runs both shards).
    - Launch budget: 6 models, 0 over.
  - Spills (ocloc 26.40), 0 scratch messages: `qsa_select`'s list and `qsa_tq` on mtl-h / arl-h / dg2-g10 / bmg-g21;
    both combines on mtl-h / dg2-g10 / bmg-g21 / ptl-h.
  - Memory: none added (the combine's 4 KB of local memory a work-group).

- **2026-12-09, the B-series' verification GEMV `gemv_mt` at 256 registers from rows x tokens 15 on, bit for bit**
  (`zero/gemm/kind_defaults.h` gemv_mt_grf256_from, `strategies/gemv.h` plan_gemv_mt):
  - catduckgnaf's Pro B50 (#154, the kit's MTP set, the 27B IQ3_S, .09) printed `gemv_mt -DQT=10 -DGROWS=5` at TB
    7 / 6 / 5 / 3 spilling 2,304 / 1,984 / 1,664 / 960 bytes a thread at 128, QT=12 at TB 7 / 6 / 5 1,600 / 1,280 / 960.
    .09's rebuild on spill then built each of them twice.
  - Ocloc 26.40 bmg-g21, scratch messages at 128 / 256: QT=10 5 rows TB 3 / 5 / 6 / 7 25 / 95 / 116 / 141 -> 0, QT=12
    TB 5 / 6 / 7 53 / 76 / 95 -> 0. Over QT 10 / 12 / 13 / 14 / 20, rows 1-5 and 2-8 tokens at 128: none below rows x
    tokens 15; from 15 on all but four forms spill (QT=10 4 x 6 13, 5 x 3 25; QT=13 5 x 3 5; QT=12 4 x 8 12). So the
    B-series builds gemv_mt at 256 from 15 on; `ARC_GEMV_MT_GRF=128` keeps 128 for an A B.
  - `gemv_mt_v` (QT 16-22, TB 5-7: 128-896 bytes on that B50) gives 0 at 128 with ocloc 26.40: left to the rebuild
    where a driver spills.
  - The register file changes no result. Speed: the B-series owners to measure (MTP tg, A B B A with
    `ARC_GEMV_MT_GRF=128`). The other kinds unchanged. No extra memory.
- **2026-12-09, QSA's decode attention split over the tiles each row sees (the attention plan's `qsl`, default 1;
  KL-checked)** (`zero/kernels/ops_flashnext.cl` qsa_select -DQSA_LIST, `ops_attn.cl` attn_fa -DFA_QLIST and
  attn_decode -DQLIST, `engine_qwen.h` qsa_seq / qsa_float_attention / qsa_attention, `zero/gemm/attn_plan.h`):
  - Qwen4 / Flash Next with QSA sparse (past 2,048 keys at the trained top-k), up to 8 rows: qsa_select writes each
    row's seen 16-key tiles (its selected blocks and the incomplete tail block). The decode attention splits that list
    toward the plan's dec_sg sub-groups (at most 512 splits a row, so fa_part_ / apart_ don't grow), instead of equal
    shares of every key, of which QSA leaves ~94 % unseen at 32K. `ARC_ATTN_PLAN=qsl=0` is the earlier split;
    `qsl=2` checks each decode step's list against the mask on the host (a test; it found the last tile of rows ending
    on a block boundary listed when none of its blocks was selected, harmless, fixed).
  - The plan's expected: ~1 ms a token of attention on a B60 at 4K instead of 3.6 (docs/plan-b60-generation.md).
    Measured on the laptop's 125H (tg64, A B B A qsl 0 / 1 / 1 / 0, Qwen4-35B-A3B UD-IQ4_XS):
    | mode | depth | tok/s | attention ms / 64 tokens | qsa_select | combine |
    |---|---|---|---|---|---|
    | precise | 4K | 16.21 / 16.43 / 16.50 / 16.46 | 252 -> 217 | 46 -> 59 | 22 -> 37 |
    | precise | 32K | 14.61 / 15.14 / 15.10 / 14.66 | 535 -> 397 | 68 -> 88 | 38 -> 38 |
    | fast | 4K | 17.61 / 16.70 / 18.62 / 18.64 | 67 -> 58 | 45 -> 59 | 19.5 -> 18.5 |
    | fast | 32K | 17.18 / 17.37 / 17.51 / 17.31 | 153 -> 105 | 67 -> 88 | 34 -> 18.6 |
    At 512 keys (tg128) the same within noise (precise 17.10 / 17.40 / 17.44 / 17.61, fast 18.77 / 19.04 / 19.14 /
    19.17): below 2,048 keys QSA is dense and the list unused. The list's ~0.2-0.3 ms a token in qsa_select is step 2's
    (score and select in one launch). The B60 to measure.
  - KL against f32 (480 positions of USAGE.md, decode path, ARC_QSA_TOPK=64, ref_sparse64), qsl=0 -> 2: precise mean
    0.01051 -> 0.01059, max 0.742 -> 0.734, the same top token without near-ties 98.9 -> 99.1 %; fast 0.0293 -> 0.0309,
    max 0.520 -> 1.103, 94.6 -> 95.7 %. Against the old split on the GPU (128 tokens decoded after 4K / 32K, the
    trained 2,048 keys): precise mean 0.00007 / 0.00002, max 0.0054 / 0.00055, 100 %; fast 0.0064 / 0.0079, max
    0.073 / 0.097, 97.5 / 96.9 %. Fast mode moves as much under any change of the sums' order: the list against itself
    with only the split count changed (dsg=256) gives 0.0077, max 0.167, 96.7 %. The check mode: 0 rows differ in every
    run.
  - Logits (the printing-press text, --n 120 --chunk 16, ARC_QSA_TOPK=64): qsl=0 = main in both modes (precise
    01ab463e39a704dc, fast ca56b87f4e570ae1); qsl=1 precise 5b934fc788acd183, fast 65044e816e5c746e. The 4B and the 27B
    (no QSA) bit for bit against main (6d74c67e01c76e20, 786d217ed37d83f9). Launch budget: 0 over.
  - Ocloc 26.40: no new spill on bmg-g21, arl-h, mtl-h and dg2-g10 (attn_fa's list form the same or fewer scratch
    messages than without; attn_decode and qsa_select 0).
  - Memory: the tile lists, 8 x (ctx / 16 + 2) ints on QSA models (0.5 MB at 256K), counted in the slot plan.
- **2026-12-09, the XMX start-up check without its MoE tile cases on dense models (start-up only; the logits bit for
  bit)** (`zero/engine_setup.h` xmx_check_moe, `zero/engine.h` the cached result's key): the 100 / 101 / 8 "moe" cases
  only where the model has experts. Before: a dense model built and ran them, QTYPE 8's tile spilling on cbetti's
  B580 at every start. After: not built; the dense GEMMs' cases as before, so XMX on or off the same as before unless
  only a MoE tile differed. The per-device cache keyed by whether they ran: a MoE model after a dense one in a server
  checks its tiles (before, any second model took the first one's result). Not measured: the laptop has no XMX, the
  check never runs there; the start-up times and the "XMX on" line to come from a B580 / B60 log.
- **2026-12-09, the 140T preset's `gemm_x8` at 256 registers but for H8R: its spills removed, bit for
  bit** (`zero/engine_setup.h` p140_g128):
  - The 140T preset's XMX form (`gemm_x8.cl`, 32 tokens, 2 column groups) was built at 128 registers for every layout;
    now 128 only for H8R (111), 256 for the others. ocloc 26.40 arl-h / dg2-g10, scratch messages at 128 / 256: 111
    0 / 0; 110 297 / 0; 100-103 133-677 / 0 with and without `-DACT32`, the same or fewer instructions at 256. tof06's
    140T (#127, driver 26.44, gpu_sweep --grf) printed those forms spilling 1,568-9,984 bytes a thread. They run where
    `gemm_xw8` does not take a chunk's shape, and in the start-up check; the 140T to measure.
  - And `gemm` QTYPE 101 (IQ3-class W8) without `-DACT32`, on DP4a at 16 tokens, on the 8-lane kinds: `-DTP=8` (8
    tokens a step instead of 16). ocloc 26.40 mtl-h / arl-h / dg2-g10 at 256: 15 scratch messages -> 0, 1,793 / 1,792
    instructions (tof06's 140T, driver 26.44: 288 bytes a thread). Bit for bit: each token's sums keep their order.
    The laptop's 125H (its driver spills neither), the 27B GSQ-RCO IQ3_S `--act256` pp4096, A B B A (TP 16 / 8 / 8 / 16):
    111.5 / 137.6 / 127.0 / 109.4 tok/s, gate + up + down 23.7 / 17.8 / 19.8 / 23.9 s.
  - No extra memory.
- **2026-12-09, the rebuild on spill (`ARC_SPILL_REBUILD`, on by default), bit for bit** (`zero/clrt.h` spill_rebuild,
  narrow_form):
  - Before: a kernel the driver spilled was said in the log and run as it was. After: one built at 128 registers that
    the driver says spills is built again at 256 and used if it spills less; one that still spills, or was built at
    256, takes its narrower form where `zrt::narrow_form` lists one (`gemm` QTYPE 101 without `-DACT32`: `-DTP=8`).
    One log line each.
  - Bit for bit: `ARC_SPILL_REBUILD=2` (a test: every kernel taken as spilling, both steps used where they build) on
    the laptop's 125H, the 27B GSQ-RCO IQ3_S: 42 kernels rebuilt at 256, logits 786d217ed37d83f9 as `=0` and the
    default; with `--act256` (QTYPE 101 without `-DACT32`) the narrower form used, logits 9eeab57d8634a984 as `=0`.
  - TP 8 against TP 16 on QTYPE 101 without `-DACT32`, the laptop (whose driver spills neither): the 27B `--act256`
    pp4096, A B B A (`ARC_GEMM_DEFS` unset / `-DTP=8` / `-DTP=8` / unset) 111.5 / 137.6 / 127.0 / 109.4 tok/s, gate +
    up + down 23.7 / 17.8 / 19.8 / 23.9 s. (An earlier "-3.1 %" without `--act256` compared two identical kernels:
    the 27B builds 101 with `-DACT32` there.)
  - No extra memory beyond the sources kept for the programs that may need a rebuild (one copy per distinct source).
- **2026-12-09, `ARC_KV_V4R=1` (opt-in, KL-checked): the int8 KV cache's V rotated per head and stored in 4 bits**
  (`zero/kernels/ops_attn.cl` attn_prep / the V readers / attn_gate_quant -DV4R, `zero/engine_setup.h` kv_v4r):
  - Before: V as int8, 16-key blocks, 520 bytes a position and kv head with K. After: V rotated (a fixed sign per dim,
    then Walsh-Hadamard, / 16) and stored as 4-bit codes (scale amax / 7 per key, 15 levels), unpacked to int8 where
    each reader loads it, so the DP4a / DPAS products are unchanged; rotated back once a head before the gate. 392
    bytes a position and kv head (-25 %). The 27B, the 4B, the 35B-A3B and Qwen4's fast mode; not Qwen4's precise mode
    (f16 rows) or Gemma. Off by default.
  - KL on the laptop's 125H, 480 positions of USAGE.md, the same f32 reference and positions with and without
    (mean / max / same top token without near-ties): 4B 0.00166 / 0.0226 / 99.8 % -> 0.00510 / 0.0917 / 98.7 %;
    35B-A3B 0.00423 / 0.0708 / 98.3 % -> 0.00880 / 0.1598 / 97.6 %; 27B 0.00065 / 0.0219 / 99.6 % -> 0.00284 / 0.0369
    / 98.9 %; Qwen4 fast, full attention 0.0289 / 2.24 / 94.4 % -> 0.0302 / 0.587 / 94.0 %, QSA 64 keys 0.0341 / 1.23
    / 95.2 % -> 0.0341 / 0.524 / 93.7 %. The 35B's 97.6 % (under the 98 % rule) keeps it opt-in.
  - Speed, the 27B GSQ-RCO IQ3_S at 8K, A B B A (V4R 0 / 1 / 1 / 0): pp8192 126.2 / 129.3 / 131.9 / 128.4 tok/s, tg64
    after it 4.42 / 4.62 / 4.52 / 4.57 tok/s, the attention's GPU time 398 / 346 / 359 / 395 ms (-11 %).
  - Memory: the KV cache 25 % smaller with it (the memory plan counts it); none extra.
- **2026-12-09, `ARC_BATCH=64` by default on the Arc 140T / 130T, bit for bit** (`zero/clrt.h` batch_default_kind):
  - Before: kernels appended to the immediate list one by one on every iGPU (the default 64 only on Alchemist).
  - After: lists of up to 64 kernels on the 140T / 130T (Xe-LPG+ by device ID), Windows and Linux; `ARC_BATCH=0`
    the way back. The same commands in the same order: the same results.
  - Measured by an owner, a 140T on Linux (xe driver, 26.05; #127), Qwen4 35B-A3B UD-Q4_K_XL, `--bench-pp 512 --n 64
    --prof-gen` on 2026.12.09.02, A B B A (0 / 64 / 64 / 0): tg64 14.13 / 21.17 / 21.18 / 14.67 tok/s (+48 %), the GPU
    idle 14.5 of 70.8 and 12.7 of 68.2 ms a token at 0, none at 64; pp512 409.0 / 438.8 / 437.7 / 410.3 (+7 %). 16:
    20.24, 128: 21.46 tok/s. Windows not measured.
  - Not taken for Xe-LPG: the laptop's 125H (Windows), Qwen4 35B-A3B UD-IQ4_XS, the same command, A B B A (0 / 64 /
    64 / 0): tg64 16.99 / 16.15 / 16.30 / 17.37 tok/s (-5.5 %), pp512 208.3 / 197.2 / 205.4 / 207.3; its GPU idles
    under 0.1 ms a token unbatched, 2.4-2.8 ms batched. Logits of the golden prompt + 64 tokens the same at 0 and 64
    (38C37B74F1D5CB37).
- **2026-12-09, three owner-measured defaults missed before: the 140T's `ARC_MOE_RG_KQ` and small expert forms at 128,
  the B-series' attention `vb`** (`zero/gemm/kind_defaults.h`, `zero/gemm/strategies/expert.h` s256):
  - The 140T, `ARC_MOE_RG_KQ` on (KL-checked, as on Xe-LPG / Alchemist / the B-series / Xe3-LPG): tof06 (#127, comment
    7523858697, .08.14, Linux), Qwen4 UD-IQ4_XS precise pp4096 A B B A 203.4 / 202.8 -> 320.9 / 317.1, 320.8 / 316.4
    -> 204.3 / 204.4 tok/s (+57 %); moe_gateup 7,002 -> 1,729 ms, moe_down 4,542 -> 2,050 ms. The owner's driver
    (26.05) printed a 224-byte spill in `moe_rg -DQT=23`; ocloc 26.40 arl-h builds it clean at 256 with `-DXCACHE`:
    the 26.05 compiler, which the rebuild on spill covers.
  - The 140T, the per-tile expert kernels' 1-8 token forms at 128 (bit for bit): tof06 (#127, comments 7512632045 /
    7513720836, .05, Qwen4 fast, `--chunk 128`, default / 128 / 128 / default) tg16 13.24 / 17.26 / 16.61 / 14.76
    tok/s, `--mtp --n 256` 16.12 / 17.98 / 17.55 / 16.50; pp within noise. ocloc 26.40 arl-h, 420 forms: the 1-8
    token forms (`-DGU_TWO`) 0 scratch messages at 128 for every type, TM and flag; without `-DGU_TWO` (a prompt
    chunk's tiles) the K-quants' TM 4 / 8 and every TM 8 down tile spill 5-174, so those stay at 256
    (`moe_small256_chunks`). Alchemist keeps 256 for all.
  - The B-series, the attention plan's `vb` on (bit for bit; already on Xe-LPG, the 140T, Xe3-LPG): cbetti's B580
    (#123, comment 7522452694, .08.05, Linux), Qwen4 precise pp16384, vb 0 / 1 / 1 / 0: attention 4,859.86 /
    3,555.52 / 3,550.08 / 4,856.00 ms (-27 %, drift 0.1 %); the pp itself storage-bound. The B60 / B70 to confirm.

- **2026-12-09, Lunar Lake (Xe2-LPG): `ARC_MOE_RG_KQ` and `ARC_HC_W8` by default, KL-checked**
  (`zero/gemm/kind_defaults.h` kind_entry's Xe2LPG row):
  - Before: both off on Lunar Lake; on by default on Xe-LPG, Xe3-LPG and the B-series (and RG_KQ on Alchemist, HC_W8
    on the 140T) since 2026-12-08.
  - After: both on for Lunar Lake. The same kernels and arithmetic as on those kinds: their KL against f32 (Qwen4
    precise, docs/before-after.md 2026-12-08) applies here.
  - Measured by an owner, a1ex4's 140V (#128, Windows, driver 32.0.101.9175, 2026.12.07.22), Qwen4 35B-A3B
    UD-IQ4_XS precise, `--bench-pp 4096 --prof`, runs 0 / 1 / 2: defaults 146.5 / 147.3 / 147.0 tok/s; HC_W8 156.4 /
    155.3 / 154.9 (+5.6 %, `hc_gemm_f32` 2,336 -> 125 ms); RG_KQ 290.0 / 278.1 / 279.0 (+90 %, `moe_gateup` + `moe_down`
    19,414 -> 5,792 ms); both 336.1 / 309.8 / 304.2 (2.1x). One order, not A B B A. Measured 2026-12-08 and missed
    then.
  - `ARC_HC_Q8EXACT` (the same run, tg128 off / on / on / off 17.37 / 22.91 / 22.61 / 18.18, +27 %): already on by
    default on every kind (since before 2026.12.07.22); the owner's "on" runs were the default. The load line, which
    said "(ARC_HC_Q8EXACT=0: neither Q8 form)", now says the Q8 forms are the default.

- **2026-12-09, Lunar Lake (Xe2-LPG): the experts' kernels at 128 registers, bit for bit** (`zero/gemm/kind_defaults.h`
  moe_rg_grf128 and q2f_fit, `zero/gemm/strategies/expert.h` moe_rg):
  - Before: `moe_rg` (a prompt chunk's experts) always at 256 registers; precise mode's one-token expert tile at 256
    on Lunar Lake.
  - After: `moe_rg`'s DP4a form at 128 on Lunar Lake (`ARC_MOE_RG_GRF`); the one-token tile at 128 for the types
    that fit (`ARC_MOE_Q2F_GRF=fit`, as on Xe-LPG and the 140T). ocloc 26.40 lnl-m: every `moe_rg` form (8 types,
    with and without `-DRG_IMUL` and `-DXCACHE`) 0 scratch messages at 128, the same instructions as at 256.
  - Measured by an owner, a 140V (#128, driver 26.40, Qwen4 35B-A3B UD-IQ3_S precise), the `-Grf` sweep's per-kernel
    list against the defaults, A B B A: pp4096 195.5 -> 221.6 tok/s (+13 %), pp512 193.5 -> 222.3 (+15 %), tg64 27.33
    -> 28.13 (+2.9 %). Of the list's 31 entries these two carry the gain: prompt `moe_gateup` 6,657 -> 5,110 ms and
    `moe_down` 4,106 -> 3,036 ms (`moe_rg`); generation's `moe_down` 221.5 -> 181.9 ms and `moe_gateup` 298.2 ->
    277.3 ms over 64 tokens (the one-token tile). No other kernel moved by more than 3 ms. Not taken: `gemm=128`
    (the fits-128 table decides it), the forms that spill at 128. The exact build waits for the owner's A B B A.
  - The laptop (Xe-LPG, unchanged by default): `ARC_MOE_RG_GRF=128` forced gives the same logits as 256 and the
    default (golden prompt + 16 tokens, 50C7814142361C7A), but its driver spills `moe_rg` there (IQ4_XS 1,760 bytes a
    thread, Q4_K 15,552). The same 64 forms with ocloc 26.40 on the other kinds: bmg-g21 / bmg-g31 all fit 128 (the
    same instructions, IQ4_XS slightly fewer); ptl-h Q4_K / Q5_K spill at 128 (96-165 scratch messages), the rest fit;
    mtl-h all spill, arl-h / dg2-g10 24 of 32. Those kinds keep 256 until measured.
  - Also the per-tile expert kernels' prompt tiles (`moe_gateup_q` / `moe_down_q`: precise TM 4 / 8 with `-DQ2F`,
    fast TM 8 / 16) at 128 on Lunar Lake (gemm::GpuDefaults::moe_tiles128), where the other types and fast mode
    still run them. ocloc 26.40 lnl-m, the 8 types, with and without `-DXCACHE` / `-DASCT` / `-DGU_TWO`, 1 and 4
    down rows: 352 forms, 0 scratch messages at 128, the same instructions as at 256 within 6; IQ4_NL's down at TM 4
    and 4 rows has the compiler's own spill note at 128 and stays at 256. a1ex4's 140V (#128, before RG_KQ) had
    measured these at 128: `moe_gateup` 11,959 -> 9,035 ms, `moe_down` 7,711 -> 5,848 ms (precise pp4096); with
    `ARC_GRF=all=256` gate / up 20.5 s. `ARC_MOE_GRF=256` / `ARC_MOE_Q2F_GRF=256` give 256 back.
  - Golden (the laptop, Xe-LPG, where none of this applies): Qwen4 base / short / mtp / fusion equal to main
    fdf578bf.

- **2026-12-09, the register file of the forms that spill at 128: the XMX prompt GEMM's fits-128 table and the
  8-lane two-row GEMVs, bit for bit** (`zero/gemm/layer.h` xmx_fits128, `zero/engine_setup.h` gemm_kernel,
  `zero/gemm/strategies/expert.h` moe_gemm_grf and plan_experts, `zero/gemm/strategies/gemv.h`):
  - Before: on the 64-byte-register kinds every 16-lane XMX GEMM form built at 128. QTYPE 102 (with and without
    `-DACT32`), 14, 100 and the expert tiles 14 / 100 spilled: ocloc 26.40 17-201 scratch messages; the B60's and the
    B580's drivers 768-4,288 bytes a thread (#121, #123), the B50's 4,160 (#124). On the 8-lane kinds, the fused
    two-pass GEMV at 2 rows (Q5_K, Q4_K, gemv_v Q6_K) and Xe-LPG's Q3_K / Q5_K one-token down tile without
    `-DXCACHE` built at 128 and spilled (mtl-h 2-32, arl-h / dg2-g10 3; the 140T's driver: 64 bytes, #127).
  - After: those forms at 256, 0 scratch messages on every kind checked (bmg-g21, bmg-g31, lnl-m, ptl-h, pvc; mtl-h,
    arl-h, dg2-g10); the rest unchanged. Table: [kernel-limits.md](kernel-limits.md).
  - Measured by owners, the 27B pp4096 with the GEMMs at 256 (`-Grf` sweep, A B B A): B60 2,015 -> 2,064 (+2.4 %),
    B580 1,995 -> 2,032 (+1.9 %), generation unchanged. The exact build of this branch waits for the B-series owners.
  - The laptop (Xe-LPG: no XMX, so only the GEMV rule applies; one form changes, `-DQT=14 -DGROWS=2 -DQ2F` at 256),
    Qwen4 35B-A3B UD-IQ4_XS precise, against main 5843bc9c: logits of the golden prompt + 64 tokens the same in
    precise and fast mode (38C37B74F1D5CB37 / 4F10634FFDFD1BA5); `gemm_golden.ps1` base 50C7814142361C7A, mtp
    CA02665EBB044BBF; launch budget 0 over. `--n 128 --prof-gen`, main / branch / branch / main: 15.22 / 15.71 / 15.70
    / 16.06 tok/s, the GEMV rows within 1 %. This model has no 2-row Q5_K GEMV and keeps its experts behind the
    cache, so the other two rules don't run here.

- **2026-12-09, `ARC_HC_LFUSE`: the FFN combine inside the next layer's mixer (Qwen4 / Flash Next, one token), bit
  for bit** (`zero/engine.h` run_layer, `zero/engine_flashnext.h` hc_lfuse_ok):
  - Before: a layer ended with `hc_combine_rms`, the FFN block's output added to the streams, a launch of its own
    (40 a token).
  - After: the next layer's attention mixer does it (`hc_down1` / `hc_up1 -DHC_CMB`, the forms `ARC_HC_CFUSE` uses
    for the attention combine), except after the last layer and before the PLE layer. Also not in the chunked prompt
    loop or with DFlash2's capture. Launches a token 852 -> 814 (`test_launch_budget`, row lowered).
  - Bit for bit: `--dump-logits` of the golden prompt + 64 tokens, `ARC_HC_LFUSE=0` vs 1, the same hash in precise
    and fast mode. `gemm_golden.ps1`: base 50C7814142361C7A and mtp CA02665EBB044BBF unchanged. Kernel forms with it
    on: 44 against 45 (no new form; `hc_down1 -DHC_RINV` no longer used). The `-DHC_CMB` forms for every mixer weight
    type (Q8_0, Q8S, BF16, f32) on mtl-h, arl-h, dg2-g10, bmg-g21 and ptl-h, ocloc 26.40: 0 scratch messages.
  - The laptop (Xe-LPG), Qwen4 35B-A3B UD-IQ4_XS precise, the golden prompt, `--n 128 --prof-gen`, off / on / on / off:

    | | off | on | on | off |
    |---|---|---|---|---|
    | tok/s | 14.82 | 16.07 | 16.24 | 15.87 |
    | `hc_combine_rms` ms (launches) | 44.3 (5,120) | 2.4 (256) | 2.4 (256) | 44.8 (5,120) |
    | `hc_down1` ms | 481.5 | 493.6 | 492.9 | 481.1 |
    | `hc_up1` ms | 712.3 | 704.0 | 702.0 | 717.5 |

    Without the profiler, 64 tokens: precise 15.83 -> 16.79, fast 17.54 -> 18.63 tok/s.

- **2026-12-09, prompt checkpoints for DeltaNet models** (#147; `tools/server_chat.h`, `prepare_prefix`,
  `zero/engine_slots.h` `ckpt_*`, `ARC_PROMPT_CKPT_GB`):
  - Before: a DeltaNet hybrid resumed a cached prompt at the system prompt's end or a turn start only. A request
    that changed past the system prompt processed everything after it again.
  - After: host snapshots at the chunk boundaries after the system prompt (every `max(--chunk, 2048)` tokens, at the
    chunks' own splits), up to the next turn's cut, under 1 GiB of host RAM by default (all slots together; thinned
    evenly past it). `prepare_prefix` resumes at the last one before the request diverges.
  - The laptop, serverz, Qwen4 35B-A3B UD-IQ4_XS (precise mode), `--chunk 2048 --ctx 32768 --no-prefix-cache`. A 10K-token system
    prompt (330 rules), then a user message growing by ~900 tokens a request (a coding agent's steps to classify), 8
    tokens at temperature 0. The first answer's time in seconds, and the cached tokens:

    | request | 1 | 2 | 3 | 4 | 5 | 6 |
    |---|---|---|---|---|---|---|
    | prompt tokens | 11,388 | 12,271 | 13,176 | 14,086 | 14,996 | 15,906 |
    | before (`ARC_PROMPT_CKPT_GB=0`) | 61.3 | 10.8 (10,480) | 16.2 (10,480) | 20.6 (10,480) | 26.1 (10,480) | 31.2 (10,480) |
    | after | 60.9 | 10.8 (10,480) | 16.0 (10,480) | 8.6 (12,528) | 14.1 (12,528) | 8.4 (14,576) |

    The answers: the same top token at all 48 positions, and the top-10 log-probs the same at every one (KL 0),
    with checkpoints and without. The same with 2 slots and 0.15 GiB (one 73 MiB checkpoint a slot, the deepest).
    Taking them: no cost seen (request 1, 60.9 against 61.3 s). Host RAM: 73 MiB a checkpoint for the 35B. A 1 GiB
    budget holds 14, which covers ~28K tokens at 2,048 apart. Longer prompts thin them evenly.
  - Memory: the budget is planned at load, for a model with DeltaNet layers only. An automatically sized RAM tier is
    1 GiB smaller, so the tier and the checkpoints together take the room the tier had before. A hand-set tier is
    capped at the free RAM less 2 GiB and the budget. At the end of the load the budget is capped to the RAM free
    then, less 2 GiB for the system and the tier's part not filled yet, and a line says the result ("prompt
    checkpoints: up to 1.00 GiB of host RAM (... the RAM free now, 4.0 GiB, less 2 for the system)" on the laptop).
    No GPU memory. `ARC_PROMPT_CKPT_GB=0` gives the tier its old size.

- **2026-12-09, CPU experts for K-quants** (#146; `zero/cpu/cpu_experts.h` `dot_kq`, `zero/cpu/engine_xcpu.h`
  `xcpu_q2`):
  - Before: `ARC_XCPU` had no kernels for Q2_K-Q6_K experts. On Q3_K_M / Q4_K_M MoE files the CPU took none of the
    misses: every miss was read and copied to the GPU.
  - After: AVX2 kernels for the five types, in the GGUF layout and the GPU's padded form (`test_cpu_kquants`: 750
    rows against `dequant_row` in double, both forms bit for bit the same). Qwen4's precise mode runs both passes on
    the CPU by default (`ARC_XCPU_Q2`; other models keep one pass).
  - The laptop, Qwen4 35B-A3B UD-IQ4_XS (gate / up IQ4_XS, down Q4_K in all 40 layers: the down products on the new
    Q4_K kernel; Q2_K / Q3_K / Q5_K / Q6_K checked by `test_cpu_kquants` only, no K_M file on the laptop), a 22 % cache
    (`ARC_XCACHE_GB=3.3`), `--kl-decode` over 480 positions against f32, every miss on the CPU through the test
    switch `ARC_XCPU_GGUF=1` (an iGPU has no RAM tier):

    | | KL prose (max) | top token | KL code (max) | top token |
    |---|---|---|---|---|
    | GPU experts (`ARC_XCPU=0`) | 0.00126 (0.035) | 100 % | 0.00124 (0.024) | 100 % |
    | CPU, one pass (the old rule) | 0.01099 (0.383) | 96.8 % | 0.01377 (0.332) | 96.5 % |
    | CPU, both passes (the new default) | 0.00380 (0.198) | 99.1 % | 0.00143 (0.021) | 100 % |
    | fast mode: GPU / CPU | 0.01566 / 0.01802 | 96.1 / 96.1 % | | |

    (top token: without the reference's near-ties.) The CPU: 0.44 ms an expert, 9 threads, 16,522 experts over 64
    tokens. Speed on a B-series card with a RAM tier is for the owners to measure.

- **2026-12-09, the RAM tier evicts nothing on prompt chunks** (#123; `zero/xcache.h` demote, `ARC_XTIER_SCAN`):
  - Before: in complement mode a full tier took the record of the expert demoted longest ago for every demotion. A
    prompt chunk sweeps the layers in order, so it evicted what the next chunk read again (a B580, the 35B, ~7x the
    shortfall a chunk: 31.7 GB over three chunks, 12,073 evicted).
  - After: on a prompt chunk with the tier full, the demotion is dropped ("on prompts" in the experts line);
    generation keeps the two-level LRU.
  - `bench/xtrace_sim --tier` (now with these rules and the prompt's reads apart) on a laptop trace: Qwen3.6 35B-A3B
    UD-IQ4_XS, 15,396 prompt tokens in chunks of 2,048, then 256 tokens, a 22 % cache (`ARC_XCACHE_GB=3.3`), SSD reads
    of records, old rule -> this:

    | Tier (cache + tier) | All | Prompt | Generation's second half | Re-reads |
    |---|---|---|---|---|
    | 0.30 (52 %) | 24,845 -> 20,535 | 16,623 -> 12,371 | 3,251 -> 3,251 | 17,100 -> 12,790 |
    | 0.50 (72 %) | 20,328 -> 13,800 | 16,559 -> 10,291 | 1,105 -> 1,112 | 12,583 -> 6,055 |
    | 0.63 (85 %) | 17,398 -> 10,242 | 16,300 -> 8,988 | 338 -> 298 | 9,653 -> 2,497 |
    | 0.68 (90 %) | 12,917 -> 9,214 | 12,493 -> 8,461 | 97 -> 136 | 5,172 -> 1,469 |
    | 0.73 (95 %) | 8,288 -> 7,872 | 8,030 -> 7,570 | 14 -> 20 | 543 -> 127 |

    Evicting the newest record on prompts instead gave the same within 0.3 %; dropping the demotion is simpler.
  - The laptop (an iGPU, no tier): the same trace's run A B B A with `ARC_XTIER_SCAN=0` / `1`, logits 7E3DDA604DCC836E
    in all four. A B580 owner's run measures the real tier.

- **2026-12-09, Qwen4: the system-prompt cut covers the request's system messages** (#147; `system_end`,
  `tools/server.cpp`):
  - Before: the cut ended after Qwen4's own first system turn (the effort line, the tools), 13 tokens without tools, so
    the request's system message was processed on every request.
  - After: a run of system turns counts as one system prompt; the host snapshot and the prefix file sit after all of
    them. Other templates write one system turn: their cut is the same.
  - The laptop (125H), Qwen4 35B-A3B UD-IQ4_XS, serverz `--fast --slots 1`, a 3.7K-token system message (7.6K with a
    developer message and tools), requests that differ only in the user message, time to first token:
    - one system message: cached 13 -> 3,756 of 3,772 tokens, 10.3 / 10.5 -> 0.41 / 0.35 s;
    - system + developer + tools: cached 147 -> 7,633 of 7,646, 21.4 -> 0.38 s;
    - another conversation in between, then the first system message again: cached 0 -> 3,756 (prefix file loaded in
      0.11 s), 10.8 -> 0.48 s;
    - `--slots 2` (each request in an empty slot): the prefix file loaded each time, 3,756 / 7,633 cached, 0.47-0.87 s.
  - Memory: each prefix file holds the whole system prompt now (115 MB at 3.7K tokens, 158 MB at 7.6K), under
    `--prefix-cache-gb` as before. Logits unchanged (the cut moves only where the prompt is cached).

- **2026-12-09, precise mode's MoE down projection through decode + GEMM with the mins, opt-in** (`ARC_MOE_Q2_DOWN=1`;
  `zero/gemm/strategies/expert.h`, `gemm.cl` MOE_TILES with 102 / 103, `moe_quant -DMSUM`):
  - Before: Qwen4's Q4_K / Q5_K down projection of a long prompt chunk on `moe_rg`, even with `ARC_MOE_Q2_GEMM`.
  - After (opt-in): decoded once per group of experts to the W8 layout with mins, then the expert GEMM in two passes
    (values, residual), each with the min term from per-16 activation sums. About 4 MiB more VRAM (the sums), only
    with the switch.
  - The laptop (125H), Qwen4 35B-A3B UD-IQ4_XS precise, `--bench-pp 4096 --n 0 --prof`, A B B A (runs 1 / 2 of each):
    262.8 / 260.9 -> 269.3 / 267.3 -> 259.4 / 252.8 -> 242.6 / 246.2 tok/s (A drifted 7 %). By GPU time: `moe_down`
    2,663 / 2,699 -> 1,937 / 1,994 ms, `decode_w8` 731 / 768 -> 1,192 / 1,224 ms: about -265 ms of ~16 s (+1.7 %).
  - KL against f32 over 480 positions, moe_rg -> this: prose 0.00350 (max 0.191) -> 0.00569 (max 0.112), the same top
    token 99.8 -> 98.1 %; code 0.00176 (max 0.063) -> 0.00331 (max 0.050), 100 -> 98.7 %. Within the 0.015 limit, but
    twice moe_rg's for a gain inside the noise: opt-in until an owner measures more.
  - Not taken (kept out on purpose): the Q4_K one-token down at 2 rows and 128 registers on Xe-LPG. Bit for bit and no
    spills, but `moe_down` 341 / 332 -> 382 / 381 ms over 64 tokens, A B B A (docs/kernel-limits.md).

- **2026-12-09, precise mode's one-token expert tile at 128 registers on Xe-LPG and the 140T** (`q2f_t1_fits128`
  and the register-file rule in `zero/gemm/strategies/expert.h` `plan_experts`; `gemm::GpuDefaults::q2f_fit` in
  `zero/gemm/kind_defaults.h`; `ARC_MOE_Q2F_GRF`):
  - Before: `moe_gateup_q` / `moe_down_q -DQ2F -DTM=1` at 256 registers on every kind (since 2026-12-08).
  - After: on Xe-LPG and the 140T, at 128 for the expert types that spill nothing there (ocloc 26.40). Qwen4 35B
    UD-IQ4_XS: IQ4_XS gate / up at 128, its Q4_K down still at 256.
  - The laptop (125H), Qwen4 35B-A3B UD-IQ4_XS precise mode, the golden prompt in chunks of 512 then 64 generated
    tokens; before = `ARC_MOE_Q2F_GRF=256`, A B B A:
    - `--prof-gen`: `moe_gateup` 443.4 / 440.8 -> 410.6 / 405.8 ms (-8 %; 70-71 % -> 77 % of bandwidth);
      `moe_down` 337.4 / 335.8 -> 328.5 / 325.9 ms; the 64 tokens 4,094 / 4,048 -> 4,077 / 4,010 ms.
    - Plain generation, two A B B A rounds: 16.94 / 16.73 / 17.02 / 17.02 -> 16.05 (the first run of the series) /
      17.13 / 17.07 / 16.98 tok/s. About 1 % a token, the size of the run-to-run noise.
  - Logits: precise 50C7814142361C7A, fast 73B43D2E7F77DB23, `--mtp` CA02665EBB044BBF at both register files (bit
    for bit).
  - The 256 forms tried in its place, all slower and all bit for bit: [kernel-limits.md](kernel-limits.md). The 140T
    follows the 125H, not measured on its own yet (#127). No extra memory.

- **2026-12-08, the B390's attention reads value rows as block reads by default (`vb`)** (`zero/gemm/kind_defaults.h`:
  `kAttnXe3LPG`, the Xe3LPG row):
  - Before: Xe3-LPG took `kAttnXmx16`, `vb` off.
  - gee456's B390 (#126), Qwen4 35B pp16384 on 2026.12.08.11, A B B A with `vb=0` / `vb=1` by hand: 409 / 390 ->
    434 / 423 tok/s (about +7 %).
  - Logits: bit for bit (`vb` reads the same values). Xe2-LPG (Lunar Lake) keeps `kAttnXmx16` until measured. No
    extra memory.

- **2026-12-08, the 140T's Qwen4 defaults: `HC_W8`, `MOE_Q2_GEMM` and attention's `vb` on** (`zero/gemm/kind_defaults.h`:
  `kAttnXeLPGPlus`, the XeLPGPlus row, `moe_q2_gemm`):
  - Before: the 140T ran the mixers in f32, precise mode's gate / up on `moe_rg` and attention without `vb`.
  - tof06's 140T (#127), Qwen4 35B precise mode pp4096 on 2026.12.08.10, A B B A with the three switches set by hand:
    177.2 / 178.9 -> 196.9 / 197.7 tok/s (+10.9 %). `MOE_RG_KQ` stays off there.
  - Logits: each form's own check (`HC_W8` and `MOE_Q2_GEMM` KL-checked, `vb` bit for bit); the defaults give the same
    logits as the switches set by hand. No extra memory.

- **2026-12-08, the server's sampling without top-k and JSON output in free strings (#145)** (`Sampler::draw_wide`
  / `allowed_wide` in `tools/sampler.h`; `Checker::free_string_after` / `plain_prefix` in `tools/json_constraint.h`;
  the JSON predicate's plain tokens and tails in `tools/server_chat.h`; `ARC_JSON_FREE`):
  - Before: with `top_k` 0 every token sorted the whole vocabulary (pairs of logit and id); under a `json_schema`,
    every candidate token ran the checker on its bytes.
  - After:
    - The logits alone go through a radix sort (11 / 11 / 10 bits); only the drawn prefix gets its ids. Equal logits
      inside that prefix take the old path. The sum is added in the same order as before, so the same tokens come out.
    - In a string value bound by no `pattern`, `format`, `maxLength` or `allOf`, a plain token is accepted at once;
      any other token is judged by its rest after the plain start, one check per distinct rest a step.
  - Checks: `tests/test_sampler.cpp` (720 draws and 600 constrained draws against the old path, 0 differ);
    `tests/test_json.cpp` (474 states, 112 free; 22,288 plain pieces kept, 0 wrong; 15,792 rests, 0 differ).
  - The sampler alone, a 248K vocabulary with `top_k` 0: 20.5 -> 5.5 ms a token.
  - The laptop (125H), Qwen4 35B-A3B UD-IQ4_XS, `serverz`, #145's settings (temperature 0.8, `min_p` 0.05,
    `repeat_penalty` 1.05, seed 7), 120 tokens, the same texts before and after:

    | request | before tok/s | after tok/s |
    |---|---|---|
    | `top_k` 40 | 17.6 | 17.6 |
    | `top_k` 0 | 13.7 | 16.2-16.4 |
    | `top_k` 40, `json_schema` | 14.6-15.8 | 15.7 |
    | `top_k` 0, `json_schema` | 4.9 | 8.1 |

  - No extra GPU memory; host memory: one byte a vocabulary entry for the plain flags and four arrays of the row's
    size for the radix sort.

- **2026-12-08, `--prof`'s bytes and operations for MoE experts, attention, `hc_gemm_f32` and `h8_decode`**
  (`launch_bytes` / `launch_flops` at their launches: `zero/gemm/strategies/expert.h`, `zero/engine_qwen.h`,
  `zero/engine.h` `attn_ops` / `attn_f_bytes`, `zero/gemm/strategies/f32.h`, `zero/engine_h8.h`; the chunk's slots per
  expert read after routing, `zero/engine_moe.h`, only when profiling; the f32 peak probe `f32_tflops`, the
  operation kinds and the note in `zero/runz.cpp`):
  - Before: these kernels printed time only ("-"): 63-78 % of a Qwen4 prompt in the owners' logs
    ([kernel-limits.md](kernel-limits.md)).
  - What is counted:
    - Experts: each launch's experts' weight rows once, the slots' activation rows (two passes where precise mode
      takes two), the outputs (read and written where they accumulate); operations 2 x slots x N x K a pass, slots
      padded to the tile.
    - Attention: the K / V of every position up to the chunk's end once, the query and output rows; operations
      4 x head dim x q heads a (row, key) pair, a row's keys up to its position, at most the window or QSA's top keys.
      int8 routes on DP4a or XMX, float routes as f32 or f16 on XMX.
    - `hc_gemm_f32`: the rows, the inputs and the f32 outputs; 2 x M x N x K. `h8_decode`: as `decode_w8`.
  - The laptop (125H), Qwen4 35B IQ4_XS, README.md (8,172 tokens), 2,048-token chunks, `--prof`:
    - Precise mode: `attention` 9,532 ms, 82.7 MB a call, 0.25 TFLOPS f32 (7 % of the probed 3.58); `moe_down`
      337.6 MB a call, 29 % of bandwidth, 2.04 TOPS (16 %); `moe_gateup` 88.2 MB, 79 %, 5.04 TOPS (39 %);
      `hc_gemm_f32` 79.7 MB, 0.46 TFLOPS (13 %).
    - Fast mode: `attention` 47.3 MB a call, 3.27 TOPS on DP4a (25 %); `moe_gateup` 87.4 MB, 71 %, 5.31 TOPS (41 %);
      `moe_down` 101.2 MB, 72 %, 4.61 TOPS (36 %).
  - Logits: the 35B's golden 50C7814142361C7A with and without `--prof`. No extra memory; the slots' read (one
    small read a MoE layer) only when profiling.

- **2026-12-08, the RAM tier in slots where record sizes are close, no slivers elsewhere, and its size checked
  (#133)** (`ExpertStore::set_complement` / `tier_bytes` in `zero/expert_store.h`, `TierFree::set_sizes` in
  `zero/tier_free.h`, `fit_tier_to_complement` and the hand-set cap in `zero/engine_stream.h`; host model
  `tests/test_tier_free.cpp` case 8):
  - Before: in complement mode, a free record was a range merged with its neighbours, and a record was cut from the
    best fit. StealthDrifter's B580 (the 35B Q3_K_M, records of 1.38 and 1.51 MB, a 6.85 GiB complement) showed:
    - `--expert-ram-gb 7.5`: free 0.39 GB in 1,157 ranges, the largest 1.38 MB, ~0.39 GB waiting, the tier full and
      evicting;
    - `--expert-ram-gb 8.5`: free 1.10 GB in 1,437 ranges.
  - After:
    - Record sizes within an eighth of each other: every record takes a slot of the largest size.
    - Sizes further apart: the best-fitting range that leaves nothing, or at least the smallest record (else the
      plain best fit).
    - One record size: neither applies. Every choice is the one of before, call for call (case 6).
  - The model (5,086 experts, 1 GiB pieces, 300,000 cache events, xcache.h's eviction). Idle: bytes counted as the
    tier's that hold no expert, the mean over the second half. End: the free bytes and ranges at the end, as in the
    room line:

    | tier, mix of sizes | merged (before) | no slivers | slots at 1.51 MB (now, for these sizes) | his run |
    |---|---|---|---|---|
    | 7.5 GiB, steady 50 / 50 | idle 0.18 GB; end 0.19 GB in 802 ranges; 0 evicted | 0.13; 0.13 in 109; 0 | 0.34; 0 | free 0.39 GB in 1,157 ranges, evicting |
    | 7.5 GiB, moving 90 / 10 to 10 / 90 | 0.76; 0.91 in 1,628; 3,157 evicted | 0.80; 0.91 in 1,455; 4,377 | 0.32; 0 | |
    | 8.5 GiB, steady | 0.18; 0.19 in 802 | 0.13; 0.13 in 109 | 0.34 | free 1.10 GB in 1,437 ranges |
    | 8.5 GiB, moving | 1.26; 1.49 in 1,641 | 1.24; 1.47 in 1,050 | 0.32 | |

    His two states sit between the model's two mixes, nearer the moving one (at 8.5 GiB: 1.10 GB in 1,437 ranges
    against the model's 1.49 GB / 1,641 moving and 0.19 GB / 802 steady). The model leaves out the waiting records,
    which split ranges too.
  - Slots cost a fixed ~0.33 GB here (each 1.38 MB record pads to 1.51) whatever the mix. No-sliver is better on a
    steady mix (0.13) but no help on a moving one. Slots apply only where the padding is at most an eighth.
  - Tried and dropped: slabs, one record size per 1 GiB piece with a piece back to the pool once empty. Idle 0.28 GB
    steady, but 2.13 GB on the moving mix with 58,376 evictions: a piece rarely empties.
  - Waiting records: a demotion's record holds its expert while the copy runs, so it is room the complement uses.
    Only records freed and not yet given back (`tc_free_`, given back at the next `settle_imm`) hold none. The end
    line now gives that part on its own, and the slot size with its padding.
  - The tier's size:
    - `--expert-ram-gb` / `ARC_XRAM_GB` above the RAM free at load less 2 GiB is lowered to it, with a line (his 7.5
      with 6.9 free paged Windows out: now 4.9; their 8.5 with 11.0 free, the run that stopped their SSD reads, stays);
    - the automatic size is lowered to the complement (in slot bytes where slots apply) plus max(1 GiB, an eighth),
      never raised, with a line when RAM leaves it short.
  - Memory: never more pinned RAM than before: the automatic size only shrinks, a hand-set size only where the RAM
    is not there. Speed: to be measured by the owner (the room line and the SSD's bytes, A B B A).
  - The laptop (125H, which has no tier): golden 50C7814142361C7A, also with `ARC_XRAM_GB=64`.

- **2026-12-08, the MoE expert tiles on 8-lane XMX in wide tiles, opt-in (`ARC_MOE_XW8=1`; #125 / #127)**
  (`zero/kernels/moe_xw8.cl`, new: 16 slots × 32 columns a sub-group for the per-32 layout 101, × 16 for the per-16
  layout 100, two column sub-groups a work-group, the next weights chunk prefetched; `zero/gemm/strategies/expert.h`
  `moe_xw8_shape` / `moe_xw8_kernel` and moe_gemm's launch; `zero/engine_setup.h` xmx_check's moe_xw8 cases,
  `moe_xw8_ok_`). For the A770 / A750 / A580 and the 140T, whose `ARC_MOE_X8` tiles are 16 × 8:
  - Before: `ARC_MOE_X8`'s 16 × 8 tile, or the DP4a tile kernel.
  - After: the same 16 slots a weight load, but each activation load feeds four times the columns (101) or twice
    (100), with fewer sub-groups re-reading them. `=16` takes 16 columns for 101 too, for the owners' A B; 64 columns spill (653 bytes) and are not built.
  - Registers, ocloc 26.40 at 256 (arl-h and dg2-g10 alike): 101 at 32 columns 241 in use, at 16 columns 228; 100 at
    16 columns 230; no spill in any. The first-use check's line to compare an owner's log against: "the MoE expert
    GEMMs on 8-lane XMX, wide tiles (moe_xw8, ARC_MOE_XW8=1): the same results as DP4a bit for bit".
  - The laptop, DPAS emulated (`ARC_XMX_TRY=2 ARC_140T=1`), the 35B UD-IQ4_XS, README.md as the prompt (8,172 tokens),
    `--chunk 2048 --n 8 --dump-logits`: the DP4a tiles, `=1` and `=16` wrote the same logits, SHA-256 A39EE3F5...;
    the start check passed in all eight cases (100 / 101, plain / SwiGLU, one and two column sub-groups). The
    emulation is no speed figure (179.5 and 186.4 tok/s against 86.2 for the DP4a run, which compiled its kernels
    first); the emulated 32-column form spills 160 bytes with the laptop's driver (none with ocloc 26.40 on mtl-h),
    the test's form only. `ARC_XMX_TRY=3` (a wrong DPAS) fails all eight cases and keeps the other kernels, and the
    unused-switch line names `ARC_MOE_XW8`. Switch unset: the golden 50C7814142361C7A as before.
  - On an 8-lane iGPU whose XMX stays off for the dense GEMMs (the 140T without its preset or `ARC_XMX_FORCE`, as
    for Qwen4), `ARC_MOE_XW8=1` alone is enough: its tiles are checked by themselves and used, the dense GEMMs staying
    on DP4a; the start line then says "alone, the dense GEMMs stay on DP4a". The laptop, as such a GPU
    (`ARC_MOE_XW8_TEST=2`, the DPAS emulated, no `ARC_XMX_TRY`), the same prompt: the check passes; precise mode's logits
    A39EE3F5... with DP4a, `=1` and `=16`; fast mode (`ARC_FN_PRECISE=0`) 285181B1... with DP4a and `=1`, its plan
    line `moe_gateup` / `moe_down` -> moe_xw8; `ARC_MOE_XW8_TEST=3` fails the check, which keeps DP4a.
  - Which Qwen4 chunks reach these tiles (`ARC_GEMM_PLAN=1`, 2,048-token chunks): fast mode, gate / up and down
    through decode + GEMM on every kind; precise mode, gate / up only where `ARC_MOE_Q2_GEMM` is on (the default on
    Xe-LPG only; `=1` on the 140T and Alchemist), its down always on moe_rg. Without it, precise mode's experts stay
    on moe_rg (the laptop with `ARC_MOE_Q2_GEMM=0`: the same logits, A39EE3F5...).
  - Speed: an A770 and a 140T to measure (`bench\gpu_sweep` row `ARC_MOE_XW8`, `=16` against `=1`).

- **2026-12-08, structured output: what llama.cpp enforces enforced, other keywords refused (#144)**
  (`tools/json_regex.h`, new: a pattern compiled once per schema node into an NFA over code points, run without
  backtracking; `tools/json_constraint.h` `str_value`, `int_value`, `all_of`, prefixItems in `array`, `utf8_len`,
  `unsupported`; `tools/server_chat.h` the 400 and the tool schemas' warning):
  - Before: a string's minLength / maxLength and pattern, an integer's bounds, allOf, prefixItems and format were
    ignored without a word; raw bytes in a string were not checked as UTF-8.
  - After: the string bounds are counted in code points of the decoded string; a string that can no longer match its
    pattern (or format: date / time / date-time / uuid, llama.cpp's grammars) within maxLength is refused at its first
    character; an integer whose digits can no longer end inside its bounds likewise; allOf's object parts merged into
    one object; strings only valid UTF-8. A keyword not enforced gets a 400 naming it and its path (tool schemas: one
    log warning a request).
  - The server on the laptop (Qwen3.5 4B, 2026.12.08.08 = faa13b86 against this branch): the #144 owner's prose
    field with maxLength 4000 and a 400-item list asked for: before, 3,072 tokens, no closing quote
    (`finish_reason: length`, the answer not JSON); after, 4,000 code points, closed, 884 tokens, `stop`. The owner's
    pattern asked for actor_0003 / record 17 / the current turn: before actor_0003, 17, $CURRENT_TURN; after
    direct_current_turn, record_17, direct_current_turn. Format and a lookahead: before 200, after 400. Integer
    10..20 asked for 500 / -3 / 15: 10 / 10 / 15. A tool's tries (1..3) asked for 9: 3.
  - Cost per checked candidate, the CPU (`bin\test_json.exe`, a 3,000-byte answer checked prefix by prefix as the
    sampler does, the answer so far set as the prefix each step): 2.0 us with no bound, 5.9 us with maxLength 4000,
    9.6 us with maxLength and a pattern. The pattern's states are kept every 16 bytes, so a check re-runs only the last
    few characters: without that, 485 us a check at the same length.
  - Answers: generation without a schema takes none of this code: the 4B's greedy 200-token answer byte for byte the
    same as faa13b86's, and runz's Qwen4 35B-A3B precise golden 50C7814142361C7A. The checker's tests in
    `tests\test_json.cpp` (bounds at 0 / 1 / N with UTF-8, escapes and surrogate pairs; patterns accepted and refused;
    dead prefixes; overlong and invalid UTF-8; integer bounds at both int64 ends; allOf merged and joined; prefixItems;
    the four formats; the 400's messages; arrays, anyOf, `$ref`).

- **2026-12-08, the Arc 140T / 130T no longer take `ARC_HC_Q8EXACT=0`'s f32 mixer rows** (#127; `Engine::hc_q8exact`
  in `zero/engine_load.h`):
  - Before: `ARC_HC_Q8EXACT=0` gave Qwen4's HC mixers f32 rows on every GPU. On tof06's 140T (Linux xe, 30.8 GiB),
    that run lost the GPU in `hc_gemm_f32` twice: layer 33 of a 4,096-token chunk (30.8 s in), then layer 1 of a
    later 512-token chunk (191.7 s in). The default run (exact Q8 rows) passed.
  - After: on `gemm::Kind::XeLPGPlus` the switch is refused with one line, and the exact Q8 rows run. They give the
    same sums as the f32 rows, so the prompt loses nothing. Other GPUs keep `=0` as before.
  - The cause is not settled. No out-of-range access, no register spills (ocloc arl-h / mtl-h / dg2-g10). The f32
    run held ~1 GiB more GPU buffers (6.11 vs 5.18 GiB), had 5.70 vs 7.30 GiB of RAM free, and showed 18-21 GB
    gpu_active at the reset. So memory pressure on xe's residency is as likely as the f32 rows themselves.
  - The laptop (125H, not affected): default golden 50C7814142361C7A unchanged. `ARC_HC_Q8EXACT=0` still runs the f32
    rows (162 matrices), golden 11598FA4405DC423, and pp4096 completes (warm 206 tok/s) with
    `ARC_ZE_SYNC_EACH=1`.
  - Speed and memory: none on any GPU's default path.

- **2026-12-08, `ARC_MOE_RG_TM=32` / `64`: moe_rg's XMX form in tiles of 32 / 64 slots (opt-in, bit for bit)**
  (`zero/kernels/decode_moe.cl` `RG_TM` / `RG_TK` / `RG_S`; `zero/kernels/moe.cl` moe_scan `-DTM2`;
  `zero/gemm/strategies/expert.h` `moe_rg_tm_want`, `moe_rg`; `zero/gemm/kind_defaults.h` `moe_rg_tm`; item 7 step 1):
  - Before: moe_rg's 16-lane XMX form took tiles of 16 slots, so each expert weight row was decoded once per 16
    slots.
  - After, with `ARC_MOE_RG_TM=32` / `64`: tiles of 32 / 64 slots for that form only. Lane l holds slots l, l + 16,
    ...; each slot's steps are the 16-slot tile's. `moe_scan -DTM2` writes those tiles as a second list in the same
    launch. Every other kernel, and the DP4a form that checks the XMX one at its first use, keep the 16-slot tiles.
    Only on 16 lanes with whole tiles (not the 8-lane form, not `ARC_MOE_RG_TH=8`). IQ4_XS reads its blocks with
    vblock in the larger tiles: its superblock copy spilled there.
  - Registers, ocloc 26.40, 256 registers: 0 scratch messages at 32 and 64 on bmg-g21 / bmg-g31 / lnl-m / ptl-h for
    every XMX expert type. That covers IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, Q4_K, Q5_K and the per-32 types (NVFP4 and
    AR4_128 included), the fold, XCACHE and the emulated form. The first version spilled (IQ4_XS at 32: 69, 4
    with vblock; IQ3_S at 32: 69; IQ4_XS at 64: 146). The cause was the store loop's `break`, which kept it rolled, so the per-slot scales went to
    private memory; `continue` unrolls it. The emulated test form spills at 64 on mtl-h (a test form only).
  - The 16-slot forms keep the code they had: the same ISA as before, byte for byte (asm compared on mtl-h /
    dg2-g10 / bmg-g21 / ptl-h: the DP4a, XMX, fold and `RG_TH=8` forms).
  - Accuracy: **bit for bit**. The laptop, Qwen4 35B-A3B UD-IQ4_XS, `--dump-logits` on the golden prompt (`--chunk 512
    --n 16`): 50C7814142361C7A with the defaults and with the emulated XMX form (`ARC_NO_SG8=1 ARC_MOE_RG_XMX=1
    ARC_MOE_RG_XEMU=1`) at 16, 32, 32 with `ARC_MOE_RG_FOLD=1`, and 64. The first-use checks said "the same results as
    DP4a bit for bit" for IQ4_XS and Q4_K, on 384 tile work-groups at 32 against 512.
  - Found on the way: a first version put the kind default's field before `hc_w8` in the positional kind rows. It
    took `hc_w8`'s value (the tile 1, which the kernel refuses, and the int8 mixers off on Xe-LPG, Xe3-LPG and the
    B-series). The laptop's first-use check caught it ("does not build"); the field is last now.
  - Speed: the XMX forms cannot be timed on the laptop. The B-series and B390 owners to measure: Qwen4 precise pp4096 /
    pp16384 with `ARC_MOE_RG_TM=32` and `=64` against unset (moe_rg XMX at 16, the B-series default) and against
    `ARC_MOE_Q2_GEMM=1`. Also Qwen3.6 with `ARC_MOE_RG_XMX=1` at 16 / 32 / 64 against decode + GEMM.
  - Memory: only with the switch, the second tile list: (1 + 3 x (slots / 32 + experts)) x 4 bytes, ~6 KiB at 16K
    slots.

- **2026-12-08, the RAM tier's free records merged across record sizes (#133)** (`zero/tier_free.h`;
  `zero/expert_store.h` comp_new / give_back / ram_bump; `zero/xcache.h` tier_evict, cache_real_bytes;
  `zero/engine_stream.h` xbuf_auto and the end line):
  - Before: in complement mode a record freed when the cache took its expert back went on a list for its own size,
    and only a demotion of that size took it again; a full tier evicted only experts of the demotion's size.
    StealthDrifter's B580 (the 35B Q3_K_M, a 6.90 GiB cache, a 7.5 GiB tier over a 6.85 GiB complement): the tier full
    by request 5 and evicting all session (32,661 evictions, 0.07-0.28 GB from the SSD a request); its counters leave
    ~0.69 GB of the tier allocated but holding no expert.
  - After: a free record is a range of its piece, merged with the free ranges beside it (never across pieces), and a
    record of any size is cut from the smallest range that holds it; a full tier evicts the oldest of the same size as
    before, else the oldest of any size, each freed into the merged space until a range holds the record (at most
    64). A piece's end too short for a record is free space for a smaller one. The choices follow the calls, not the
    pieces' addresses (run to run the same). With one record size the tier holds the same experts as before (only
    where their records sit in RAM differs).
  - Host test (`tests/test_tier_free.cpp`): two sizes 10 % apart, the cache's mix of them moving from 90 % to 10 % and
    back, a tier of 1,800 records + 9 %: of 400,000 demotions 153,662 found no room with free lists per size, 13,580
    with the merged space.
  - "GPU cache + RAM tier" (xbuf_auto) counts the cache's expert bytes without its pools' padding (files with more than
    two record sizes; with one or two, as before).
  - The end line adds a "RAM tier room" line: the tier's free bytes, their ranges and the largest, how many records of
    each size they hold now; the most bytes at once in records waiting to be published or given back (ensure's chain
    until its copies ran, a deep prefetch's or a fill's demotions until they settle); and the experts held by both the
    cache and the tier. The next owner's run shows which part of the gap is left; the waiting records are sized from
    it before anything changes there.
  - Not measured on a card yet: the laptop's iGPU has no RAM tier. The same output bit for bit by construction (which
    expert a GPU slot holds and the bytes copied are unchanged; only where a tier record sits in RAM). No extra memory.

- **2026-12-08, `ARC_HC_W8` on by default on Xe-LPG (KL-checked)** (`zero/gemm/kind_defaults.h` the XeLPG row's `hc_w8`):
  - Before: Qwen4's mixers of prompt chunks in f32 on Meteor Lake iGPUs unless `ARC_HC_W8=1`.
  - After: int8 GEMMs in two passes there by default (the B-series and Xe3-LPG took it earlier the same day).
  - Speed, Qwen4 35B-A3B UD-IQ4_XS pp4096, A B B A: the laptop's 125H (the Researcher's run) fast 432 / 463 / 443 / 410
    tok/s (+7.6 %), precise 216 -> 238 in the clean pair (+10 %); dramaDM's 125H (#129, driver 9175) precise 183.27 ->
    199.38 tok/s (+8.8 %; the slowest B 5 % above the fastest A), the mixers 4,053 -> 620 / 542 ms.
  - KL against f32, 480 tokens, mean / max / the same top token without near-ties:
    - precise, on: prose 0.00350 / 0.191 / 99.8 %, code 0.00176 / 0.063 / 100 %; off: prose 0.00440 / 0.119 / 98.5 %,
      code 0.00126 / 0.027 / 100 %;
    - fast, on: prose 0.01844 / 0.874 / 95.7 %, code 0.02017 / 0.348 / 94.4 %; off: prose 0.01826 / 0.511 / 95.7 %, code
      0.02118 / 0.417 / 95.0 % (fast mode's budget ~0.05).
  - Not the 140T (Xe-LPG+) until its owner measures it. No extra memory.

- **2026-12-08, attn_fa at 8 q heads a sub-group without spills: its loops one row at a time (bit for bit)**
  (`zero/gemm/attn_plan.h` the plan's `u1`; `zero/engine_setup.h` fa_u1_def; `-DFA_U1`, `zero/kernels/ops_attn.cl`):
  - Before: the B-series' Linux default (gq 8, 2026-12-07) built attn_fa with its key and value loops two rows at a
    time; ocloc 26.40 at 256 registers, scratch messages a thread, plain / FA_QSA / FA_QSA_SPLIT: 169 / 197 / 198 on
    bmg-g21, and FA_QSA 197 on bmg-g31, lnl-m and ptl-h.
  - After: above 6 q heads a sub-group the loops run one row at a time (FA_U1: the same fma chains in the same order),
    0 on all four for every form (FA_QSA with FA_VB too). GQ 6 is 0 either way and keeps two rows; the kinds' other
    defaults (2 and 4) are unchanged.
  - Speed: not measured; the Linux B-series' gq 8 gains (+3.4 % to +7.4 % at 32K) were measured with the spills. The
    owners' A B B A: `ARC_ATTN_PLAN=u1=0` (the spilling form) against the default, and against `gq=4`.
  - Accuracy: the laptop's golden prompt in chunks of 512, 50C7814142361C7A by default (gq 2), with `u1=1` and with
    `gq=8` (u1 on by itself; the prompt, QSA and split builds all at GQ 8 with FA_U1).

- **2026-12-08, attn_fa's value rows as sub-group block reads on Xe-LPG (bit for bit)** (`zero/kernels/ops_attn.cl`
  `-DFA_VB`; the attention plan's `vb`, `zero/gemm/attn_plan.h`; the kind's `fa_vb`, `zero/gemm/kind_defaults.h`):
  - Before: attn_fa's P·V loop read a value row with `vload_half16` at 16 x lane, one address a lane (a gather), and
    wrote the output the same way.
  - After: two `intel_sub_group_block_read_us8` a row (lane l holds dims 16 i + l) and two block writes of the output;
    each dim's sum in the same order. Not in the QSA decode's key split (its parts keep the old layout).
  - Speed, the laptop's 125H, Qwen4 35B-A3B UD-IQ4_XS precise pp4096 `--prof`, forms in order then reversed: plain 271.3
    / 272.3 tok/s, attention 2,567 / 2,595 ms; vb 285.0 / 289.3 tok/s, 1,876 / 1,902 ms (-27 %, +5.7 %). Tried in the
    same round and dropped: the QSA block as a constant (`-DFA_QR=4`, the divisions as shifts) 272.1 / 273.0 tok/s, 2,569
    / 2,588 ms, no gain; GQ 4 + FA_U1 + vb 289.6 / 292.6, 2,050 / 1,969 ms, slower attention than GQ 2 + vb.
  - Accuracy: the golden prompt in chunks of 512, 50C7814142361C7A with vb on and off; fast mode 73B43D2E7F77DB23
    (untouched).
  - Spills, ocloc 26.40 at 256 registers: 0 at the kinds' GQ (plain and FA_QSA) on mtl-h, arl-h, dg2-g10, bmg-g21,
    lnl-m, ptl-h; GQ 4 on the 64-byte-register kinds 0. (Seen in passing: the B-series' Linux GQ 8 spills 197 scratch
    messages without vb, 195 with it, bmg-g21 / g31.)
  - Xe-LPG only by default; other kinds with `ARC_ATTN_PLAN=vb=1` until measured. No extra memory.

- **2026-12-08, `ARC_MOE_Q2_GEMM`: precise mode's expert gate / up through decode + GEMM on Xe-LPG (bit for bit)**
  (`zero/gemm/strategies/expert.h` plan_experts' `q2gemm`, moe_gemm's two passes; the kind's default in
  `zero/gemm/kind_defaults.h`):
  - Before: a two-pass model's (Qwen4 precise mode's) prompt chunks ran every expert on moe_rg, which decodes an
    expert's rows again for each 16-token tile.
  - After: in chunks of 1,280+ tokens (where a one-pass model takes decode + GEMM) gate / up are decoded once per group
    of experts and the GEMM runs on the values, then on their residual, added; silu(gate) x up after both. Gate / up of
    types with mins (Q2_K / Q4_K / Q5_K), which decode_w8 requantizes for the GEMM, stay on moe_rg, and so does the down
    projection of every type: Qwen4's Q4_K down through the GEMM gave KL 0.0104 / 0.0088 (prose / code) against 0.0035 /
    0.0018 and the same top token 97.4 / 96.3 %, and no local file has a down of another type to check it on.
  - Speed, the laptop's 125H, Qwen4 35B-A3B UD-IQ4_XS precise pp4096, A B B A (`ARC_MOE_Q2_GEMM` 0 / 1 / 1 / 0): 238.1 /
    278.9 / 278.9 / 238.4 tok/s (+17 %); moe_gateup 4,913 -> 1,808 ms, decode_w8 41 -> 676 ms, moe_down 2,243 ms as
    before. Generation unchanged (tg16 14.0-14.9 both ways).
  - Accuracy: the logits bit for bit (the golden prompt, 999 tokens in chunks of 512 with `ARC_MOE_RG_MAX=256
    ARC_MOE_GEMM_MIN=256` so they take the GEMM: 50C7814142361C7A both ways); KL against f32 over 480 tokens the same
    as moe_rg's (prose 0.00350, code 0.00176). Fast mode untouched (one pass).
  - Xe-LPG only; the other kinds keep moe_rg until measured (`ARC_MOE_Q2_GEMM=1` on them). No extra memory: the W8
    area of decode + GEMM is there for fast mode already.

- **2026-12-08, decode_w8_sb's loops unrolled on the 16-lane kinds (bit for bit)** (`zero/kernels/decode.cl`
  `-DW8_UNROLL`; `zero/gemm/kind_defaults.h` `w8sb_unroll` / `w8sb_q4k256`; `zero/engine.h` `w8sb_defs`; `ARC_W8SB_UNROLL`):
  - Before: the superblock decode loops rolled (but Q5_K's requantization), so the copy of the superblock was read at
    run-time offsets and went to private memory. ocloc 26.40 bmg-g21 / bmg-g31 / lnl-m / ptl-h, scratch messages: Q6_K
    22, IQ4_XS 18, Q4_K with mins 34, requantized Q4_K 82, Q2_K 62, the same at 256 registers.
  - After, on the kinds with 16-lane sub-groups: unrolled, 0 on all four for every type checked (Q2_K-Q6_K, Q4_1, IQ3_XXS,
    IQ3_S, IQ4_NL, IQ4_XS, Q4_K with mins, the XCACHE forms); requantized Q4_K / Q2_K at 256 registers on the B-series
    and Lunar Lake (0; 15-22 at 128), at 128 on Panther Lake (0; 2-19 at 256).
  - Bit for bit, checked on the laptop with the unroll forced (`ARC_W8SB_UNROLL=1`): Qwen3.5 9B UD-Q4_K_XL (Q4_K /
    Q5_K / Q6_K through decode_w8_sb) 5E65E3BD605C2168 both, Qwen4 35B-A3B UD-IQ4_XS (Q5_K with mins) 9B99C79E1BE920F6
    both. The laptop's default is unchanged: unrolled, mtl-h / dg2-g10 spill 14-16 in requantized Q4_K (rolled 0).
  - Speed: the B-series / Lunar Lake / Panther Lake owners to measure (decode_w8 in `--prof`, `ARC_W8SB_UNROLL=0` against
    the default). No extra memory.

- **2026-12-08, the per-tile expert kernels' smaller forms at 256 registers on the 140T and Alchemist (bit for bit)**
  (`zero/gemm/strategies/expert.h` `gu_grf256` / `dn_grf256`; `zero/gemm/kind_defaults.h` `moe_small256`;
  `ARC_MOE_SMALL_GRF`):
  - Before: `moe_gateup_q` / `moe_down_q` at 128 registers below 16 tokens a tile (fast mode; precise mode's fused two
    passes were at 256 already). An A770's logs (#125, driver 26.40): gate / up TM 8 1,056-1,216 bytes a thread, down
    TM 8 1,024-1,696. ocloc 26.40 at 128, scratch messages (dg2-g10 / arl-h / mtl-h): gate / up TM 8 the K-quants
    22-68 and the other types 0 / 0 / 21-46, TM 4 the K-quants 0-37, TM 1 Q3_K / Q5_K 16-42; down TM 8 every type
    67-219, TM 4 every type on mtl-h 14-88 and the K-quants on dg2-g10 / arl-h 16-42, TM 1-2 Q3_K / Q5_K 10-36.
  - After, on the 140T and Alchemist: those forms at 256 (gate / up TM 8, the K-quants from TM 4, Q3_K / Q5_K at any
    TM; down from TM 4, the K-quants from TM 2, Q3_K / Q5_K at any TM): 0 scratch messages on all three, every type.
  - Bit for bit (the register file only): Qwen4 35B-A3B UD-IQ4_XS on the laptop with the forms at 256, the hashes
    the same as before for fast mode with `--mtp` (6FD05C36C51036BD), fast at 128-token chunks (4FC8EF7D8258DBA3),
    `ARC_MOE_RG_KQ=0` fast (4FC8EF7D8258DBA3), precise at 128-token chunks (9B99C79E1BE920F6) and precise `--mtp`
    (E096BC6D27E9B94B); the plan lines showed the forms at 256.
  - Speed: the laptop's 125H (Windows driver 9175, whose compiler does not spill these as much), fast mode pp512 at
    128-token chunks, A B B A: 203.6 / 207.7 -> 196.7 / 195.2 tok/s (-4 %), so not Xe-LPG's default
    (`ARC_MOE_SMALL_GRF=256` to try). The 140T / A770 owners to measure: fast mode with `--mtp`, and prompts at
    `--chunk 128`, with `ARC_MOE_SMALL_GRF=128` against the default.
  - No extra memory.

- **2026-12-08, the B-series and Xe3-LPG's MoE and mixer defaults from the owners' runs** (`zero/gemm/kind_defaults.h`
  `moe_rg_kq`, `moe_rg_xmx`, `moe_rg_fold`, `hc_w8`; read by `zero/gemm/strategies/expert.h`,
  `zero/xe2/engine_moe_xw.h`, `zero/engine_flashnext.h`):
  - Before: `ARC_MOE_RG_KQ`, `ARC_MOE_RG_XMX`, `ARC_MOE_RG_FOLD` and `ARC_HC_W8` off on both kinds unless set.
  - After: on the B-series (B60 / B580 / B70) all four on; on Xe3-LPG (the B390, Panther Lake) `ARC_MOE_RG_KQ` and
    `ARC_HC_W8`. Each switch, 0 or 1, still wins. The XMX default applies only where moe_rg runs anyway (a two-pass
    model's chunks, chunks under 1,152 tokens, down projections); moe_rg in place of decode + GEMM stays
    `ARC_MOE_RG_XMX=1`'s, since a Pro B70's 35B was slower that way (2026-11-17, #27).
  - The owners' numbers, Qwen4 35B-A3B UD-IQ4_XS, precise mode:
    - a B60 (#121, MaineTim, Linux, driver 26.40, A B B A): 4K 805 tok/s with KQ, 841 + XMX, 912 + XMX + FOLD; 16K
      706 / 733 / 786;
    - a B580 (#123, cbetti, driver 26.05; experts over NFS, so kernel times, not tok/s), 4K: the mixers 900 -> 231 ms
      with HC_W8, the experts 5,767 -> 2,964 ms with KQ, all kernels 8,479 -> 5,017 ms with both;
    - a B390 (#126, gee456, Windows 9175, one order): 276 tok/s default, 289 HC_W8, 460 KQ, 497 both; the experts
      9,648 -> 3,696 ms.
  - Accuracy: KQ and HC_W8 are KL-checked changes (rows 2026-12-08 below: KQ 0.0044 / 0.0013, HC_W8 0.0038 / 0.0017
    against f32); XMX and FOLD are bit for bit moe_rg's results (the B60 run: both IQ4_XS and Q4_K on XMX, the
    first-use checks passed). The laptop (Xe-LPG) is unchanged: the goldens precise 9B99C79E1BE920F6, fast
    5AE479342CDF24CF, `--mtp` E096BC6D27E9B94B, `ARC_MOE_RG_KQ=0` A509AFA87F48CDF2, the same before and after.
  - No extra memory (moe_rg's first-use check holds one copy of a layer's output, freed after it, as with the switch).
  - The B60's A B B A against the old default (#121, MaineTim, 2026-12-08, 4K, the same in both orders): 446.7 tok/s
    before; 913 with KQ + XMX + FOLD (+104 %); 1,110 with HC_W8 too (+148 %, the new default).
  - The B390's on one order only (+66 % / +80 %, far above run-to-run noise, as with the A770's KQ default): an A B B A
    is asked on #126; if it disagrees, the Xe3-LPG defaults go off again.

- **2026-12-08, `ARC_MOE_RG_TH=8`: moe_rg's tile in two halves (opt-in, bit for bit)** (`zero/kernels/decode_moe.cl`
  `RG_TH`; `zero/gemm/kind_defaults.h` `moe_rg_th`; `zero/gemm/strategies/expert.h` `moe_rg_th`):
  - Before: the 16-lane moe_rg held its 16 slots' sums for the whole row. With the users' compiler (ocloc 26.40, 256
    registers, the default 4 tokens a step) the 32-byte-register kinds spilled in many expert types: arl-h (the 140T) up
    to 28 scratch messages (IQ4_XS, IQ2_S, IQ3_S, IQ3_XXS among them), dg2-g10 (the A770) up to 92, mtl-h up to 94.
    Smaller steps (2 / 1 tokens) moved the spills between types without removing them.
  - After, with `ARC_MOE_RG_TH=8`: the tile in two halves of 8 slots, each over the whole row; half the sums live, the
    weights decoded twice. Every type with and without XCACHE: 0 scratch messages on arl-h, dg2-g10 and mtl-h, but mtl-h
    Q4_1 (10 -> 189). Xe-LP (tgllp) spills with both forms.
  - Bit for bit: Qwen4 35B-A3B UD-IQ4_XS goldens with halves the same as without (precise 9B99C79E1BE920F6, fast
    5AE479342CDF24CF, `--mtp` E096BC6D27E9B94B, `ARC_MOE_RG_KQ=0` A509AFA87F48CDF2, `ARC_MOE_RG_FOLD=1`; the emulated
    XMX form's first-use check bit for bit for IQ4_XS and Q4_K).
  - Speed, the laptop (Core Ultra 5 125H, whose driver builds the whole tile without a spill), Qwen4 UD-IQ4_XS precise
    pp4096, A B B A: 16 slots 204.9 / 214.8 tok/s, halves 168.2 / 176.2: 18 % slower. So off by default on every kind;
    a 140T and an A770 to measure it. With `ARC_MOE_RG_FOLD=1` too the laptop's driver spills (1,632 bytes, IQ4_XS).
  - Memory: none.

- **2026-12-08, Q4_K / Q5_K experts on XMX (`ARC_MOE_RG_XMX=1`, 16 lanes), and `ARC_MOE_RG_FOLD=1`: a two-pass
  model's moe_rg in one launch (opt-in)** (`zero/kernels/decode_moe.cl` `RG_MIN` under `RG_XMX`, `-DRG_Q2A` /
  `-DRG_Q2S`; `zero/xe2/engine_moe_xw.h` `rgx_type`; `zero/gemm/strategies/expert.h` `moe_rg`):
  - Before: moe_rg's XMX form took only the types with one scale per 32 values. In Unsloth's UD files a Q4_K down
    projection (Qwen4 35B-A3B UD-IQ4_XS: every layer) kept the whole layer off XMX: with `ARC_MOE_RG_KQ=1` a B60's
    Qwen4 prompt ran its experts on DP4a moe_rg. And a two-pass model (Qwen4) launched moe_rg twice a matrix (the
    values, then their residual) plus `moe_gelu_mul`: 7 launches a layer against the per-tile kernels' 2 (the launch
    budget's Qwen4 row, 1,688 -> 1,888 at a 512 chunk).
  - After:
    - Q4_K / Q5_K on 16-lane XMX where `ARC_MOE_RG_KQ` sends them to moe_rg: the integer sums as DPAS, and the mins'
      activation sums as a DPAS against ones (every column gets the row's sum); the float steps are the DP4a form's.
      Not on 8-lane XMX (Alchemist, the 140T): those keep DP4a moe_rg.
    - `ARC_MOE_RG_FOLD=1`: both passes in one launch, each weight block decoded once for both, each pass's sums kept
      apart and added at the store as the two launches did; and silu(gate) x up in the up pass's store. 7 launches a
      layer -> 3 where all three matrices take it. Not Q4_K / Q5_K (their folded DP4a form, the XMX
      form's first-use reference, spills on ptl-h) nor the 8-lane XMX form.
    - Under `ARC_MOE_RG_XEMU` (the DPAS emulated, a test) a launch per 16 experts: the laptop's GPU was reset once in
      a whole-chunk emulated launch of the folded Q4_K check, with the bug below.
    - Fixed in review: the DP4a Q4_K / Q5_K branch named its activation sum `ps`, shadowing the pass index, so
      `res[ps]` was written out of bounds (the default path on Xe-LPG and Alchemist; the laptop's compiler gave the
      right logits by chance). Renamed; the out-of-bounds write may be what reset the GPU.
  - Accuracy: **bit for bit**. `--dump-logits` on the golden prompt (`--chunk 512 --n 16`), the laptop: precise
    9B99C79E1BE920F6, fast 5AE479342CDF24CF, `--mtp` E096BC6D27E9B94B with the defaults and with
    `ARC_MOE_RG_FOLD=1`. The XMX forms emulated (`ARC_NO_SG8=1 ARC_MOE_RG_XMX=1 ARC_MOE_RG_XEMU=1`, with and without
    the fold): the first-use checks "the same results as DP4a bit for bit" for IQ4_XS and Q4_K, precise
    9B99C79E1BE920F6.
  - Registers, ocloc 26.40, scratch messages: the XMX forms of IQ4_XS / Q4_K / Q5_K, with and without the fold and
    the expert cache, 0 on bmg-g21 and ptl-h. The DP4a Q4_K / Q5_K form (the default on Xe-LPG and
    Alchemist) 0 on mtl-h / arl-h / dg2-g10 / bmg-g21 / ptl-h, with and without the expert cache; folded 0 there but
    ptl-h 34-37: not used. (With the shadowing bug: 68-168 folded on every kind.)
  - Speed, the laptop (DP4a, Qwen4 UD-IQ4_XS precise, pp512, `--prof`): the fold made the IQ4_XS gate / up 829 ->
    1,764 ms (200 -> 80 launches), so it stays opt-in; the XMX forms cannot be timed on the laptop. The B60 / B70
    owners to measure: `ARC_MOE_RG_KQ=1 ARC_MOE_RG_XMX=1`, with and without `ARC_MOE_RG_FOLD=1`, pp4096 / pp16384.
  - Memory: none.
  - Found on the way, already on main: moe_rg's DP4a form spills on ocloc 26.40 for several types and kinds (IQ4_XS
    on mtl-h 64 / arl-h 8 / dg2-g10 with the expert cache 58; IQ2_S, IQ3_S, IQ3_XXS on arl-h and dg2-g10), at every
    step size on some; queued (a step size per GPU kind).

- **2026-12-08, attn_fa (Qwen4 / Flash Next's precise mode) at 2 q heads a sub-group on the 140T and Alchemist, 1 on
  Xe-LP: their spill gone** (`zero/gemm/kind_defaults.h` `kAttnXeLPGPlus`, `kAttnDp4a`, `kAttnXeLP`, `kAttnXeLPG`):
  - Before: 2 only on Xe-LPG without DPAS (2026-12-02), else 4. tof06's 140T (#127, Linux) printed "kernel attn_fa
    spills 2592 / 2432 bytes per thread" at GQ 4.
  - Now: 2 on every kind with 32-byte registers (Xe-LPG with or without DPAS, the 140T, Alchemist), 1 on Xe-LP (an
    iGPU or DG1). The B-series, Lunar Lake, Panther Lake and a Max keep theirs (4; 8 on a B-series under Linux).
  - Scratch messages, ocloc 26.40, 256 registers, plain / `-DFA_QSA` / `-DFA_QSA -DFA_QSA_SPLIT`:
    - arl-h: GQ 4 131 / 132 / 166, GQ 2 0;
    - dg2-g10: GQ 4 125 / 128 / 161, GQ 2 0;
    - mtl-h: GQ 4 121 / 152 / 172, GQ 2 0;
    - dg1: GQ 4 ~500, GQ 2 71 / 78 / 124, GQ 1 0.
  - Accuracy: **bit-identical** across gq. The changed kinds can't run here, so the check is on the laptop with gq
    forced: `--dump-logits` on the golden prompt (`--chunk 512 --n 16`), Qwen4 precise, default (2),
    `ARC_ATTN_FA_GQ=1` and `=4` all A509AFA87F48CDF2. At 4 the laptop's driver printed "attn_fa spills 3296 / 3456
    bytes per thread" (`-DFA_QSA`, `-DFA_QSA_SPLIT`). The laptop's own default is unchanged (2).
  - `tests/test_attn_plan.cpp`: the rule it checks against updated; 17,804 cases, 0 failed.
  - Speed: the 140T and an A770 to measure (Qwen4 precise at 4K-32K); fewer q heads a sub-group read each K / V tile
    more often, but without the spill.
  - Memory: none.

- **2026-12-08, the W8 tile's layouts with mins keep their former tokens a step only at 256 registers: the B-series'
  spill gone, bit for bit** (`zero/engine_setup.h` `gemm_kernel`):
  - Before: 2026-12-07 gave the kinds with 64-byte registers `-DW8M_TP_KEEP` (TP 16 / 8 for QTYPE 102 / 103), checked
    at 256 registers. The discrete cards build the prompt GEMM at 128 (`gemm_grf128`), where it spilled. MaineTim's
    B60 (#121, driver 26.40): "kernel gemm spills 1024 / 1920 / 2176 bytes per thread" for 103, 102 `-DACT32` and
    103 `-DACT32`.
  - Now: `-DW8M_TP_KEEP` only with 256 registers. At 128 those forms take the smaller TP, as the 32-byte-register
    kinds do.
  - Scratch messages at 128, ocloc 26.40, with → without it:
    - bmg-g21, bmg-g31, lnl-m: 103 29 → 0, 102 `-DACT32` 73 → 0, 103 `-DACT32` 52 → 0;
    - ptl-h: 103 27 → 0;
    - 102 0 either way.
    - The XMX forms (`-DXMX -DTP=8`) set TP themselves and are unchanged. Their 128-register spills (#121) are a
      separate question: `ARC_GEMM_GRF=256` removes them, but 128 was measured faster on a B60 (2026-11-02).
  - Accuracy: **bit-identical** by construction: each token's sums keep their terms and order at any TP (gemm.cl, as on
    2026-12-07). Not run here: the laptop's Xe-LPG takes neither form, so its logits are unchanged by this. The B60 to
    confirm.
  - Speed: the B-series to measure (the Q4_K / Q5_K prompt chunks of the dense GEMMs).
  - Memory: none.

- **2026-12-08, `ARC_HC_CFUSE` on by default on every GPU kind (Qwen4 / Flash Next, one token), bit for bit**
  (`zero/engine_flashnext.h` `hc_cfuse_on`):
  - Before: opt-in (2026-12-07, the row below). Now on by default, with `ARC_HC_FLAT`, which it implies;
    `ARC_HC_CFUSE=0` turns both off (FLAT stays with `ARC_HC_FLAT=1`).
  - Speed:
    - MaineTim's B60 (#121), Qwen4 tg128: 52.54 -> 53.21 tok/s (+1.3 %); `ARC_HC_FLAT=1` alone +0.8 %;
    - the laptop: +5 % (the row below, two rounds of A B B A).
  - Accuracy: **bit-identical**, as when added (Qwen4 precise A509AFA87F48CDF2, fast 4FC8EF7D8258DBA3, `--mtp`
    CCF812E58282EC91 with the switch off and on).
  - Memory: 256 bytes (the streams' combine weights).

- **2026-12-08, precise generation's gate / up expert tile at 256 registers: its spill gone, bit for bit**
  (`zero/gemm/strategies/expert.h` `plan_experts`, `gu_grf256`):
  - Before: the per-tile gate / up kernel (`moe_gateup_q`) took the large register file for the fused two passes
    (Q2F, precise mode) only at tiles of more than one slot, so a single token's tile (TM 1: precise generation and
    `--mtp` verification) was built at 128. On the laptop, Qwen4 UD-IQ4_XS's `--mtp` run printed "kernel
    moe_gateup_q spills 896 bytes per thread (... -DQT=13 -DTM=1 -DXCACHE -DGU_TWO -DQ2F ...)". The spill was there
    before 2026-12-08's moe_rg change; ocloc counts the same before and after that change, and a cached kernel hid
    the warning.
  - Now: Q2F's gate / up tiles take 256 at every tile size, as the down projection's already did.
  - Scratch messages, ocloc 26.40, TM 1 with Q2F, 128 → 256:
    - mtl-h: Q4_K 32 → 0, Q5_K 70 → 0, Q6_K 44 → 0;
    - dg2-g10: Q4_K 6 → 0, Q5_K 41 → 0;
    - bmg-g21: 0 before;
    - at 256, 0 on mtl-h, arl-h, lnl-m, dg2-g10, bmg-g21 and ptl-h for Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL and
      IQ4_XS, with and without XCACHE (84 forms).
    - The forms without Q2F spill nothing at 128 and stay there.
  - Accuracy: **bit-identical**. `--dump-logits` on the golden prompt (`--chunk 512 --n 16`) from the branch's
    worktree: Qwen4 precise A509AFA87F48CDF2, fast 4FC8EF7D8258DBA3, `--mtp` CCF812E58282EC91, each equal to
    main's. The spill warning is gone.
  - Speed, laptop (Core Ultra 5 125H), Qwen4 UD-IQ4_XS, golden prompt then `--n 256`, main / fix / fix / main:
    - precise: 15.68 / 16.45 / 16.32 / 16.92 tok/s;
    - `--mtp`: 14.28 / 15.18 / 15.22 / 15.25 tok/s (52.2 % accepted in all four);
    - flat within noise; the first run of each set ran cold.
  - Memory: none.
  - Not measured on discrete cards: the A770's Q4_K / Q5_K forms spilled too; the B-series' did not, and theirs
    change only in the register file asked for.

- **2026-12-08, `ARC_MOE_RG_KQ` on by default for Xe-LPG and Alchemist** (`zero/gemm/kind_defaults.h`
  `KindEntry::moe_rg_kq`, `zero/gemm/strategies/expert.h` `moe_rg_kq_on`):
  - Before: Q4_K / Q5_K experts through moe_rg only with `ARC_MOE_RG_KQ=1` (opt-in, the entry below).
  - After: the default where the kind's entry says so, Xe-LPG (Meteor Lake, Arrow Lake-S / U) and Alchemist; `=0`
    off there, `=1` on everywhere. The other kinds unchanged until their owners measure it.
  - Speed, Qwen4 35B-A3B UD-IQ4_XS precise, pp4096:
    - an A770 16 GB (#125, waskadegamo-cpu, 2026-12-07, release 2026.12.07.19, Windows driver 32.0.101.9175), runs 1 /
      2: 592.8 / 592.9 off, 771.7 / 763.4 on (+29.5 %). One pair, not A B B A; an A B B A in both modes is asked, and
      if it disagrees the default goes back off;
    - the laptop's 125H: +23 % (A B B A, the entry below).
  - Accuracy: the opt-in's KL (the entry below): precise 0.00440 prose / 0.00126 code against f32, the same top
    token 98.5 % / 100 %.
  - Goldens follow the defaults (the Researcher, 2026-12-08). `--dump-logits` on the golden prompt (`--chunk 512
    --n 16`), the laptop: precise A509AFA87F48CDF2 -> **9B99C79E1BE920F6**, fast 4FC8EF7D8258DBA3 ->
    **5AE479342CDF24CF**, `--mtp` CCF812E58282EC91 -> **E096BC6D27E9B94B**. `ARC_MOE_RG_KQ=0` gives the old three bit for
    bit.
  - Memory: none.
  - Also: with `ARC_HC_W8=1` taken, the start no longer prints the f32 mixer line as well.

- **2026-12-08, Flash Next's mixers of prompt chunks as int8 GEMMs, `ARC_HC_W8=1` (opt-in)**
  (`zero/engine_flashnext.h` `hc_mix`, `zero/kernels/ops_flashnext.cl` `hc_gemm_q8s` / `hc_xn_quant_res`):
  - Before: Qwen4's mixers take f32 in both modes (`hc_bf16()`), so every prompt chunk ran `hc_down` (K = 8,192,
    N = 265) and `hc_up` (K = 256, N = 8,192) as `hc_gemm_f32`, f32 FMAs from the exact int8 rows
    (`ARC_HC_Q8EXACT`'s Q8_0 down, Q8S up).
  - After: both as int8 GEMMs. The inputs are quantized per 256 values and stored twice, the int8 values and their
    rounding residual quantized again (the two-pass layout Qwen4's other GEMMs use, `Q2_AQ`), and summed. The down
    projection goes through `linear` (Q8_0, both passes); the up projection's Q8S rows (an f32 scale per 16 values)
    through a new kernel, `hc_gemm_q8s`, DP4a per 16 values times their scale. A model without the two-pass layout
    quantizes the residual separately (`hc_xn_quant_res` / `hc_lo_quant_res`) and adds a second pass.
  - How the precision was chosen: the f32 path with its inputs rounded as P int8 passes per G values (a test form,
    removed again), KL against the f32 reference, Qwen4 35B-A3B UD-IQ4_XS, 480 positions (mean / max / the same top
    token without the reference's near-ties):

    | Inputs | Prose | Code |
    |---|---|---|
    | f32 (before) | 0.00232 / 0.171 / 99.8 % | 0.00121 / 0.021 / 100 % |
    | 1 pass, per 32 | 0.0171 / – / 94.4 % | 0.0202 / – / 95.7 % |
    | 2 passes, per 32 | 0.00540 / 0.307 / 98.7 % | 0.00134 / – / 99.8 % |
    | 2 passes, per 256 | 0.00469 / 0.090 / 99.1 % | 0.00166 / – / 100 % |
    | 3 passes, per 32 | 0.00359 | 0.00130 |
    | 4 passes (the rounding's floor) | 0.00390 / 0.137 / 98.9 % | 0.00130 |

    Two passes per 256 sit inside the noise of any change to the mixers' rounding (about +-0.0015 on prose); one pass
    does not.
  - Accuracy of the kernels, the same set: precise 0.00380 / 0.190 / 99.1 % prose, 0.00171 / 0.041 / 100 % code;
    fast mode (`ARC_FN_PRECISE=0`) 0.01850 / 96.6 % and 0.01890 / 95.0 % (0.02027 / 94.4 % and 0.01998 / 96.1 %
    without it). With the other opt-ins: `ARC_MOE_RG_KQ=1` 0.00350 / 99.8 % and 0.00176 / 100 %; all three
    (`ARC_MOE_RG_KQ=1 ARC_QSA_FX16=2`) 0.00391 / 0.214 / 99.6 % and 0.00155 / 0.054 / 99.6 %; KQ and fx16 without it
    0.00401 / 98.9 % and 0.00183 / 100 %.
  - Speed, the laptop (Core Ultra 5 125H), Qwen4 precise, `--bench-pp 4096 --n 1 --prof`, off / on / on / off: 168.1 /
    178.0 / 180.0 / 166.3 tok/s (+7 %). The profile: `hc_gemm_f32` 3,346 ms -> `hc_down` 699 + `hc_up` 640 + 209 ms
    left in `hc_gemm_f32` (2 launches: the output head's mixer after the last layer, not on the int8 path yet).
  - Memory: none (the int8 rows were resident already; the activations use the chunk's int8 buffers).
  - Off by default: bit for bit the same logits (precise A509AFA87F48CDF2, fast 4FC8EF7D8258DBA3, `--mtp`
    CCF812E58282EC91). Discrete cards not measured: the B60 / B70 owners to measure.

- **2026-12-08, precise QSA's prompt attention in f16 on XMX, `ARC_QSA_FX16=1` (opt-in)** (`zero/kernels/attn_fx16.cl`,
  `zero/engine_qwen.h` `qsa_fx16_kernel`):
  - Before: Qwen4 / Flash Next's precise mode ran its prompt attention through `attn_fa` on every GPU, f32 FMAs, one
    token a sub-group, no XMX.
  - After: flash attention with f16 DPAS, 8 tokens a sub-group. q is rounded to f16 from the f32 q; K / V come from
    the f16 cache. Sums are f32; P is rounded to f16 for P . V. QSA's selected-block mask is applied, and 16-key tiles
    no row selects are skipped. q is held in local memory: in registers, with the output's 128, it spilled 201 scratch
    messages on bmg-g21. Now 0 with ocloc 26.24 and 26.40 on bmg-g21, bmg-g31, lnl-m, ptl-h (HPG 4 and 8).
  - Failsafes: heads of 256 dims only. Keys past the chunk's last token are not read for V (rows this pass did not
    write: 0 x NaN in a DPAS is NaN), and K is read from the last token's row there (inside the buffer whatever the
    context). A start check once per device and form: three random cases against `attn_fa -DFA_QSA` (partial 8-row
    groups, a QSA mask with unselected blocks, cache rows past the chunk at +-30,000). More than 2e-2 of the output
    range apart, or not built: `attn_fa`. The laptop, emulated: 3.7e-4. With the rescale removed on purpose: 2.19,
    `attn_fa` taken.
  - Accuracy, the laptop with the DPAS emulated (`ARC_QSA_FX16=2`), Qwen4 35B-A3B UD-IQ4_XS, KL against the f32
    reference over 480 positions (mean, the same top token without the reference's near-ties):
    - prose: 0.00232 / 99.8 % -> 0.00353 / 98.9 %; code: 0.00121 / 100 % -> 0.00127 / 100 %;
    - with `ARC_MOE_RG_KQ=1` too: prose 0.00401 / 98.9 %, code 0.00183 / 100 % (max 0.177 / 0.047);
    - the same roundings inside `attn_fa` (q and P to f16, a test form): 0.00381 / 99.4 % prose, 0.00130 / 100 % code;
    - int8 attention (`attn_q8`, the fast mode's) for comparison: 0.01142 / 97.0 %, 0.01058 / 97.2 %.
  - Speed: not measured yet; the B60 / B70 owners to measure (prompt at 4K / 16K, =0 against =1).
  - Memory: 16 KB of local memory a work-group (4 x 1); none in VRAM.
  - Off by default: bit for bit the same logits without the switch.

- **2026-12-08, Q4_K / Q5_K experts through moe_rg, `ARC_MOE_RG_KQ=1` (opt-in)** (`zero/kernels/decode_moe.cl`
  `RG_MIN`, `zero/gemm/strategies/expert.h` `moe_rg_type`):
  - Before: moe_rg took no expert type with mins, so a layer with a Q4_K or Q5_K expert matrix took none of it.
    Unsloth's UD files mix them in: Qwen4 35B-A3B UD-IQ4_XS has gate / up IQ4_XS and down Q4_K in every layer. Its
    precise mode (the default) ran every prompt chunk through the per-tile kernels.
  - After: moe_rg decodes Q4_K / Q5_K with their mins. Each 32-value block gives d x (scale x dot) - dmin x (min x the
    sum of the int8 activations), as the per-tile kernels' `moe_term`. The activation sums come from the int8 rows. The
    blocks are read with `vblock`. ocloc 26.40: 0 scratch messages on mtl-h, arl-h, lnl-m, dg2-g10, bmg-g21 and ptl-h,
    with and without the expert cache (a form copying the superblock spilled 8-75 on mtl / arl / dg2 / ptl).
  - Speed, the laptop's 125H, Qwen4 UD-IQ4_XS, pp4096 precise, A B B A (runs 1-2 of each): off 156.1 / 157.0 and
    162.2 / 162.5, on 196.4 / 196.4 and 197.6 / 197.4 tok/s (+23 %). GPU time 25.6 -> 20.8 s: `moe_gateup` + `moe_down`
    12.6 -> 7.8 s. Generation unchanged (13.2-14.2 tok/s either way).
  - Fast mode (`ARC_FN_PRECISE=0`) with it: 379.9 tok/s at pp4096. Its 4K chunks take decode + GEMM as before; moe_rg
    takes its chunks of 320-1,279 tokens.
  - Accuracy, KL against the f32 reference over 480 positions (mean, max, the same top token without the
    reference's near-ties):

    | text | mode | off | on |
    |---|---|---|---|
    | prose | precise | 0.00232, 0.171, 99.8 % | 0.00440, 0.119, 98.5 % |
    | prose | fast | 0.02027, 0.837, 94.4 % | 0.01826, 0.511, 95.7 % |
    | code | precise | 0.00121, 0.021, 100 % | 0.00126, 0.027, 100 % |
    | code | fast | 0.01998, 0.829, 96.1 % | 0.02118, 0.417, 95.0 % |

    Fast mode is above 0.015 with the switch off too; on, it stays at the same level.
  - Where precise mode's prose step comes from: a temporary split of each layer between moe_rg and the per-tile
    kernels. The Q4_K down alone on moe_rg gives 0.00283 (max 0.157, 99.6 %). IQ4_XS gate / up alone on moe_rg, an
    existing path, gives 0.00258 (max 0.127, 100 %). Both together give 0.00440. Each half moves the KL about as
    much; both come from the order of the sums (block by block in one f32 sum against per lane, then across the
    sub-group), not from the mins term. The per-tile path's result cannot be matched bit for bit.
  - Memory: none.
  - Not measured: discrete cards. A B60 / B580 / A770 to measure, then the default where it wins.

- **2026-12-07, a Linux iGPU keeps more RAM for the system, and its expert cache is checked against the RAM available
  when it is allocated** (#127; `src/igpu_share.h` `avail_floor` / `cache_room`, `Engine::igpu_cache_ram_check` in
  `zero/engine_stream.h`, `Engine::igpu_share` in `zero/engine_slots.h`; `ARC_IGPU_RAM_CHECK=0` turns the check off):
  - Before:
    - The share counted at most the RAM available at load less max(2 GiB, 1/16 of the RAM).
    - The cache filled what the plan left, whatever RAM was available when it was allocated.
    - tof06's 140T (Linux xe, 30.8 GiB, `job_timeout_ms` 5000) ran Qwen4 IQ4_XS with f32 mixers (`ARC_HC_Q8EXACT=0`)
      at a 20-GiB share. The engine allocated 19.1 GiB, and the device was lost during the first 4,096-token prompt
      benchmark, twice. At the reset, the kernel's Mem-Info showed 0.27 GB free in the Normal zone and 21.06 GB
      gpu_active.
    - The default run (Q8 mixers, the same 19.1 GiB) passed. Its log printed only the `ARC_GPU_MEM_GB` share, not
      what the available RAM allowed.
  - After:
    - The floor is max(4 GiB, 1/8 of the RAM). On his 140T with 22.28 GiB available, the share goes from 20.0 to
      18.0 GiB.
    - The cache takes at most the RAM available just before it is allocated, less the floor, less what is still to
      come beside it, less the part of the model's buffers the RAM has not given yet. This holds for every way the
      cache is sized, and the cache shrinks with a line saying so.
    - A load where not even one layer's experts fit stops with the figures. This also covers a run started while a
      run before still held its memory (his `free -g`: 10 GiB available until `drop_caches`).
    - With `ARC_GPU_MEM_GB`, the share line also gives what the available RAM would allow.
  - Speed: a smaller expert cache on Linux iGPUs, ~2 GiB less on his 140T (14.4 -> ~12.4 GiB, 86 -> ~74 % of Qwen4's
    experts at 4K). Prompts read more experts from the SSD; generation at 4K was 100 % hits and keeps most of them.
    The owner to measure.
  - Accuracy: no change: the cache's size moves no logit. Windows unchanged: `tests/test_igpu_share.cpp` keeps the
    125H's share.
  - Memory: on Linux iGPUs the plans keep 2 GiB more RAM free (on machines over 32 GiB, 1/8 of the RAM instead of
    1/16). The GPU's share shrinks by the same amount, and so does what `--ctx auto` and the expert cache get: a
    16-GB machine with ~12 GiB available goes from a 10-GiB share to 8 GiB.

- **2026-12-07, the three hyper-connection mixer forms on by default (Qwen4 / Flash Next, one token and verification
  passes), bit for bit** (`zero/engine_flashnext.h`: `ARC_HC_UPQSG`, `ARC_HC_UPN`, `ARC_HC_RINV` read as on unless
  set to 0):
  - Before: all three were opt-in (2026.12.07.12; what each does is in the row of that day below).
  - After: on by default, each with `=0` to turn it off. The form for 2-8 rows and the spill limits are unchanged:
    `ARC_HC_UPN` still applies to single tokens only.
  - Speed, measured by owners with all three off, then all three on, same release, same session:
    - Arc B580, Linux, 2026.12.07.12, Qwen4 35B-A3B UD-IQ4_XS, `--prof-gen` 128 tokens (cbetti, #123): `hc_up1`
      255.28 -> 190.04 ms, `hc_down1` 137.90 -> 113.20 ms, the two -23 %; the greedy token ids equal.
    - B390 with slow RAM, 2026.12.07.13, Qwen4 35B-A3B UD-IQ4_XS (gee456, #126): generation 14.7 -> 20.3 tok/s.
    - The laptop (Core Ultra 5 125H), Qwen4 precise, runs off / on / on / off: 15.54 / 16.25 / 16.12 / 15.70 tok/s
      (+3.6 %; the mixer kernels 1,586 -> 1,304 ms over 128 tokens).
  - Accuracy: **bit-identical**, as each form was when added (Qwen4 precise A509AFA87F48CDF2, fast 4FC8EF7D8258DBA3,
    `--mtp` CCF812E58282EC91 with the switches off and on). At merge, the defaults and all three `=0` gave the same three hashes.
  - Memory: none.

- **2026-12-07, two opt-in forms of the one-token hyper-connection mixers for the B60 (#121): `ARC_HC_FLAT` and
  `ARC_HC_CFUSE`, bit for bit** (`zero/kernels/ops_flashnext.cl` `hc_down1` / `hc_up1` -DHC_SHAPE, -DHC_CMB;
  `zero/engine_flashnext.h` `hc_mix`, `zero/engine.h` the layer's attention combine):
  - Before: a B60's `hc_up1` took 44.5 µs a launch and `hc_down1` 32.7 µs, for ~2.4 MB each. Each launch has 136 /
    128 work-groups. Every work-group of `hc_down1` ran three loops of runtime length (the stream's RMS: 8 steps, its
    slice: 4, its superblocks: 4), each step a memory latency. `hc_up1` read each stream's gate operands after that
    stream's reduction. The combine after the attention block was a launch of its own.
  - After, both off by default:
    - `ARC_HC_FLAT=1` (-DHC_SHAPE): the shape (E, HC, N, KP, LR, work-groups of 256) as build constants. Every loop's
      trip count is known and unrolled, and `hc_up1` loads all streams' gate operands before its dots. `hc_down1` at
      any row count; `hc_up1` for one row only.
    - `ARC_HC_CFUSE=1` (-DHC_CMB, implies FLAT): one row's combine after the attention block, done inside the FFN
      mixer. `hc_down1` combines the values where it reads them and writes no stream. `hc_up1` combines each
      (stream, value) it gates, its one reader, and writes it back. The combine launches halve (2,560 -> 1,280 over
      the run below).
  - Logits: the laptop's Qwen4 35B-A3B UD-IQ4_XS, golden prompt plus 32 generated tokens, all equal to the default:
    - precise C0E533341DACF524: FLAT; CFUSE; FLAT + `ARC_HC_RINV`; CFUSE with `ARC_HC_UPN`, `ARC_HC_UPQSG` and
      `ARC_HC_RINV`;
    - fast (`ARC_FN_PRECISE=0`) 2A9B47FFF972F072: FLAT; CFUSE; CFUSE with the three;
    - `--mtp` F35D465720EDE7F4: FLAT; CFUSE; CFUSE with the three.
    - After the rebase onto 2026.12.07.15 (the three on by default): precise C0E533341DACF524 with CFUSE off and on;
      a model split over two GPUs, simulated on one (`ARC_TP_SIM=1 --gpus 2`), F5839CAAC0412AD9 with CFUSE off and on.
  - Spills: none in the forms the engine builds (ocloc 26.40 on mtl-h, arl-h, dg2-g10, bmg-g21, lnl-m, ptl-h, 1 and
    8 rows, Q8 and Q8S; and the laptop's driver in the runs above). `hc_up1` with the shape at 3-8 rows spilled
    1,056-4,224 bytes on the laptop's driver, so it gets the shape for one row only.
  - Speed, laptop, one run each (indicative only, the B60 decides), `--prof-gen` over 32 tokens, precise:
    - `hc_down1` 134.6 -> 124.3 ms with FLAT;
    - `hc_up1` 246.8 -> 228.0 ms with FLAT;
    - `hc_combine` 15.7 -> 7.3 ms with CFUSE.
  - Speed, laptop, generation with CFUSE, on 2026.12.07.15's defaults: golden prompt, 128 tokens with `--prof-gen`,
    precise, two rounds of A B B A (A the defaults, B `ARC_HC_CFUSE=1`):
    - A 13.74 / 14.43 / 14.91 / 15.13 t/s, mean 14.55; B 15.43 / 15.24 / 15.24 / 15.23, mean 15.29 (+5 %);
    - per 128 tokens: `hc_combine_rms` ~88 -> ~47 ms, `hc_up1` ~739 -> ~718 ms, `hc_down1` ~492 -> ~489 ms;
    - B is steadier than A (A's first run 13.74). The B60, which the forms are for, still has to measure them; they
      stay opt-in until then.
  - Memory: 256 bytes (the streams' combine weights).

- **2026-12-07, two opt-in forms of the one-token GEMV for the B60 (#121): `ARC_GV_DEEP` and `ARC_GEMV_WIDE`, bit for
  bit** (`zero/kernels/decode.cl` `gemv_v` -DGV_DEEP, `gemv` -DGEMV_WIDE; `zero/gemm/strategies/gemv.h`):
  - Before:
    - `gemv_v`, which runs the 27B's IQ3_XXS gate, read each block just before decoding it. A sub-group had ~200 bytes
      in flight.
    - `gemv`, which runs IQ3_S up / down, read one 224-byte window ahead in four block reads.
  - After, both off by default:
    - `ARC_GV_DEEP=D` (2-16): the gate's loads go into a ring of D blocks in registers, in the order they are used.
    - `ARC_GEMV_WIDE=1`: a row's two steps (448 bytes) come in three block reads (4 + 2 + 1 words a lane), every row's
      at once: 1.8 KB a sub-group at 4 rows. `=2` also reads the next two steps while these decode.
  - Logits: the laptop's 27B IQ3_S, golden prompt plus 32 generated tokens, all D8FA9857BCB8CB0E, equal to the default:
    `ARC_GV_DEEP=4`, `=16`, `=8` with `ARC_GV_SGNMASK=1`, `ARC_GEMV_WIDE=1`, `=2`, `=2` with `ARC_GV_SGNMASK=1`, and
    `ARC_GEMV_WIDE=2` with `ARC_GV_DEEP=8`. The kernel cache shows each form built with its define.
  - Spills: no scratch messages in any form as the engine builds it (ocloc 26.40: mtl-h, arl-h, dg2-g10, bmg-g21,
    bmg-g31, lnl-m, ptl-h). Where the 128-register form spilled, the plan takes 256:
    - on the 32-byte-register kinds, both forms (at 128, mtl-h `GV_DEEP=4` 25, `=8` 105; `GEMV_WIDE=1` 139);
    - everywhere, a ring deeper than 8 (bmg-g21 `GV_DEEP=16` 23 at 128).
    - `GEMV_WIDE=2` at more than 2 rows spills even at 256 on Xe-LPG / Xe-LPG+ (mtl-h 37, arl-h 33), so it is built
      as `=1` there.
    - Neither form is used in the fused two-pass GEMV (it spilled there: bmg-g21 `GEMV_WIDE=2` 95).
  - Speed: not measured on the laptop. Its forms run at 256 registers there (half the threads), and the matrices a
    switch does not touch slowed as much as the ones it does over the eight runs (heat): the laptop's 70-76 GB/s does
    not depend on bytes in flight (`gemv_probe -Shapes`). The B60 measures them: `bench\gemv_probe.ps1 -Shapes` has
    the rows `gvdeep4 / 8 / 16`, `wide1 / 2` and `wide2_gv8`.

- **2026-12-07, the W8 tile's layouts with mins (QTYPE 102 / 103) at fewer tokens a step on the 32-byte-register
  kinds: their spill gone, bit for bit** (`zero/kernels/gemm.cl` TP, `zero/gemm/kind_defaults.h`
  `GpuDefaults::w8min_tp_keep`, `zero/engine_setup.h` `gemm_kernel`):
  - Before: W8 took TP 16 tokens a step with per-32 scales at TM 16, else 8, mins or not. With mins (Q4_K / Q5_K kept
    as their own values, scales and mins) the min sums came on top. The laptop printed "kernel gemm spills 1920 bytes
    per thread (... 256-GRF -DQTYPE=103 -DACT32)"; tof06's 140T on Linux printed 2,080 (#127).
  - Now: 103 takes TP 8, and 102 takes 4 with `-DACT32` and 8 without. The kinds with 64-byte registers (the kind
    entry's `lanes16`: Battlemage, Lunar Lake, Panther Lake, the Max) never spilled there; they get `-DW8M_TP_KEEP`
    and keep the former TP, so nothing changes for them.
  - Scratch messages at 256 registers, before → after:
    - the laptop's driver 32.0.101.9175 (mtl): 103 `-DACT32` 86 → 0, 103 46 → 0, 102 `-DACT32` 89 → 0;
    - ocloc 26.40: 103 `-DACT32` 75 → 0, 103 43 → 0, 102 `-DACT32` 105 → 0 on mtl-h, arl-h and dg2-g10;
    - bmg-g21, bmg-g31, lnl-m and ptl-h: 0 before; with `-DW8M_TP_KEEP` 0 on bmg-g21;
    - 100 / 101 `-DACT32` unchanged and 0 everywhere.
  - Accuracy: **bit-identical**. `--dump-logits` on the golden prompt (`--chunk 512 --n 16`), main 6d2bc6c0 against
    the branch, each runz from its own worktree: Qwen3.5-9B UD-Q4_K_XL 5E65E3BD605C2168, Qwen4 35B-A3B UD-IQ4_XS
    precise A509AFA87F48CDF2, each equal. The spill warning is gone.
  - Speed, laptop (Core Ultra 5 125H), `--bench-pp 4096 --n 0`, runs before / after / after / before, the last two
    of three each:
    - Qwen4 precise: 158.4 / 159.0, 159.5 / 159.3, 161.0 / 160.9, 159.9 / 160.0 tok/s, about +0.5 %. `--prof`:
      `gemm_qkv` 1,487 → 1,339 ms (-10 %), `gemm_z` 748 → 669 ms (-10.5 %), the two GEMMs that took 103;
    - Qwen3.5-9B: 492.5 / 492.3, 502.0 / 502.5, 499.9 / 498.7, 501.5 / 501.8 tok/s, within the drift. Its GEMMs never
      built the spilling form (no warning before either).
  - Memory: none.

- **2026-12-07, the per-tile MoE gate / up kernel's 16-slot prompt tile at 256 registers, Q2F or not: its spill
  gone, bit for bit** (`zero/gemm/strategies/expert.h`, `x.gu_grf256`):
  - Before: `moe_gateup_q` took 256 registers only with Q2F (precise mode) or `ARC_MOE_GRF=256`. Fast mode's prompt
    tile (`-DMOE_Q -DQT=23 -DGROWS=1 -DTM=16 -DXCACHE -DASCT`, Qwen4 / Flash Next IQ4_XS) built at 128, and on the
    laptop the driver said "spills 1152 bytes per thread".
  - Now: TM 16 takes 256 as well. TM 8 and smaller and the down projection's tiles stay at 128; they spill nothing
    there.
  - Kernels, scratch messages at 128 → 256:
    - laptop driver 32.0.101.9175 (mtl): IQ4_XS 62 → 0, Q4_K 111 → 0;
    - ocloc 26.40 (the Linux users' compiler), IQ4_XS: mtl-h 123 → 0, arl-h 72 → 0, dg2-g10 72 → 0; bmg-g21, bmg-g31,
      lnl-m and ptl-h 0 at both;
    - at 256, Q4_K, Q5_K and Q8_0 are 0 on all seven;
    - TM 8 (IQ4_XS) and `moe_down_q` (Q4_K, TM 16 / 8) are 0 at 128 on the laptop's driver.
  - Accuracy: **bit-identical**. Qwen4 35B-A3B UD-IQ4_XS fast mode (`ARC_FN_PRECISE=0`), `--dump-logits` on the golden
    prompt (`--chunk 512 --n 16`): 4FC8EF7D8258DBA3 before and after, each runz started from its own worktree.
  - Speed, laptop (Core Ultra 5 125H), the same model, fast, `--bench-pp 4096 --n 0`, runs before / after / after /
    before (the last two of three runs each): 392.2 / 391.9, 394.2 / 394.9, 394.4 / 395.0, 407.2 / 407.5 tok/s. That
    is within the drift: fast mode's prompt takes the decode + GEMM path (`gemm -DMOE_TILES`) for most of its chunk,
    and the per-tile kernel for the rest.
  - Memory: none.

- **2026-12-07, three opt-in forms of the hyper-connection mixers (Qwen4 / Flash Next, one token and verification
  passes), bit for bit** (`zero/kernels/ops_flashnext.cl`, `zero/engine_flashnext.h`; `--prof-gen` now counts both
  mixer kernels' bytes):
  - `ARC_HC_UPQSG=1`: `hc_up1`'s fused quantization (`-DHC_UPQ`, the default) spreads the superblock's 16 rows over
    the last work-group's 16 sub-groups (`-DHC_UPQ_SG`) instead of one sub-group quantizing all 16 in turn at the
    kernel's end.
  - `ARC_HC_UPN=1`: `hc_up1` loads all four stream rows before any reduction (`-DHC_UPN=4`), one token only: with 8
    rows and Q8S the 32 sums spill on mtl / dg2-g10 (ocloc 26.24), so the verification passes keep the other form.
  - `ARC_HC_RINV=1`: `hc_combine_rms` replaces `hc_combine` for up to 8 rows, adds the block output and sums each
    stream's squares as `hc_down1`'s prologue does (same 16-lane sub-groups, stride, order and work-group
    reduction); the mixer right after it (tagged by layer and block) reads that `rinv` (`-DHC_RINV`) instead of its
    136 work-groups each summing a stream again.
  - Where the time went first (laptop, `ARC_HC_UPQ=0`, `--prof-gen` 128 tokens, a launch, with deliberately wrong
    builds that change the tokens): `hc_down1` 52.6 µs, of it 29 µs reading its 2.37 MB weights (~80 GB/s) and
    7.6 µs the per-work-group RMS; `hc_up1` 66.7 µs, of it 52 µs its 2.23 MB weights (~43 GB/s, one 272-byte row per
    reduction), 9 µs the gates. With the default fused quantization `hc_up1` took 983 ms against 689 + 73 unfused:
    the tail.
  - Speed, laptop (Core Ultra 5 125H), Qwen4 35B-A3B UD-IQ4_XS precise, `--prof-gen`, 128 tokens, runs off / on /
    on / off: `ARC_HC_UPQSG=1` `hc_up1` 981 / 766 / 753 / 978 ms, generation 15.66 / 16.07 / 16.10 / 15.60 tok/s;
    `ARC_HC_UPN=1` `hc_up1` 985 / 936 / 933 / 982 ms; `ARC_HC_RINV=1` `hc_down1` 540 / 481 / 491 / 540 ms and the
    combine 67 -> 82 ms; all three: the three mixer kernels 1,586 -> 1,304 ms (-18 %), generation 15.54 / 16.25 /
    16.12 / 15.70 tok/s (+3.6 %).
  - Accuracy: **bit-identical**: `--dump-logits` on the golden prompt (`--chunk 512 --n 16`), runz started from
    the branch's worktree, each switch off and on, and all three together: Qwen4 precise A509AFA87F48CDF2, fast
    4FC8EF7D8258DBA3, `--mtp` CCF812E58282EC91, each equal.
  - Kernels: no spills on mtl, dg2-g10 or bmg-g31 for every form launched (ocloc 26.24; `hc_up1` 1 and 8 rows, Q8
    and Q8S, `hc_down1 -DHC_RINV`, `hc_combine_rms`).
  - Memory: none. Off by default until the B60 / A770 / B70 owners measure them.

- **2026-12-07, the WDDM budget caps the automatic expert cache and the fit checks on a Windows discrete card**
  (#125; `Engine::wddm_room` in `zero/engine_slots.h`, `zrt::video_budget_this` in `zero/clrt.h`: the DXGI adapter
  whose LUID is the device's (Level Zero's `ZE_extension_device_luid`), or the only Intel card with 1 GiB or more of
  its own when the driver gives no LUID, so hansong80's and lact-lab's two A770s are covered; a one-GPU engine;
  `ARC_WDDM_BUDGET=0` off).
  - The automatic cache is at most the budget less what the process keeps on the card (the larger of Windows' figure
    and the engine's own count), what is still to come beside the cache, and the driver's slack, read just before
    `set_cache`. `device_mem()` counts at most the budget, read once at load, for `--ctx auto`, the `--ctx` check,
    the host-weight plans and the server's memory line. The options and `ARC_XCACHE_GB` are unchanged.
  - Before (hansong80's desktop A770, Windows, Qwen4 IQ4_XS, package .04): "1 of the model's 60 large buffers (0.40
    of 1.98 GiB) are in system memory". That buffer is the output head: 17.9 GB/s, 45.7 % of generation, ~23 ms of a
    ~34 ms token (the same head on Qwen3.6: 393 GB/s).
  - After: not measured yet (the laptop's iGPU takes the old path). The owners of Windows A770 / B580 / B60 cards
    measure it: the `memory limit` line, no placement warning, the head's rate in `--prof-gen`.
  - Accuracy: bit-identical on the laptop: `--dump-logits` on the golden prompt, main's runz against the branch's:
    Qwen4 precise A509AFA87F48CDF2, 27B 5C199FD26C0DEF20, each equal; its `memory limit` line as before. The cache's
    size changes no logit. The Linux build compiles (g++, runz and serverz).
  - Memory: on a card whose budget is below its size, a smaller automatic cache (fewer expert hits) and possibly a
    shorter `--ctx auto`, in exchange for the model's buffers staying on the card.

- **2026-12-07, `ARC_GV_SGNMASK=1` extended to `gemv`, the window path, for plain IQ3_S** (opt-in; decode32's two IQ3_S
  branches apply signs through `IQ3S_SIGNS`: with `-DSGN_MASKS` the masks from a 256 x 2 table every decode32 kernel
  stages (`MASK3_STAGE`, 2 KB a work-group), without it `apply_signs4` as before; `gv_mask_def` passes it for plain
  IQ3_S on `gemv` / `gemv -DGU2`, never with `ARC_IQ3S_TILE`).
  - Hot loop, instructions, ocloc 26.24, spills 0 (`docs/xe2-tuning.md` 16c): bmg-g31 `-DGEMV_DB` 1 / 4 rows 240 / 860
    -> 207 / 725 (1.07 / 0.96 -> 0.92 / 0.81 instructions a byte), with `-DGV_WORDS` 214 / 750 -> 198 / 689, gate + up
    448 -> 383; dg2-g10 `-DGEMV_DB` 220 / 788 -> 196 / 669, plain 208 / 385 / 752 -> 188 / 339 / 639; ptl-h and mtl
    alike (prototype). The other decode32 kernels (decode_w8_sb / _vb / _sl, gemv_mt) build with the table too.
  - Accuracy: **bit-identical**: `bench/gemv_bench` `GB_CMP` on the 27B's 25 IQ3_S `ffn_up` matrices, masks on vs
    off: 16 lanes 1 row `-DGEMV_DB`, 4 rows with `-DGV_WORDS`, 8 lanes 4 rows, identical. `--dump-logits` (corrected
    2026-12-07): the hashes first written here came from a run that started the previous branch's runz (gv-sgnmask),
    so they did not check this change. The check that does: the 2026.12.07.11 package, each case started from inside
    its own package folder, 27B on the golden prompt (`--chunk 512 --n 16`): 5C199FD26C0DEF20 with `ARC_GV_SGNMASK=1`,
    with it and `ARC_NO_SG8=1`, with the IQ3_S path, and with the IQ3_S path plus `ARC_GV_SGNMASK=1`, each equal to
    the switch off and to the .05 / .06 / .07 packages'.
  - Speed: not measured (opt-in; the laptop measured `gemv_v`'s masks ~2 % slower, the entry below). The B70 / A770
    owners' `bench/gemv_probe` `masks` row now covers the up / down columns.

- **2026-12-07, `ARC_GV_SGNMASK=1`, opt-in: the codebook types' sign masks from a local table in `gemv_v` /
  `gemv_mt_v`** (the 99 % row's B70 / A770 tg step; `gv_mask_def` in `zero/gemm/strategies/gemv.h` passes
  `decode.cl`'s `-DSGN_MASKS`, a form written 2026-10-16 that no plan took, for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS /
  IQ3_S when the plan takes `gemv_v` / `gemv_mt_v`). Each sign byte's two 0xFF masks are staged with the codebook (128
  or 256 entries of two words: 1-2 KB more local memory a work-group) and read with one 8-byte local load, in place of
  the sign-table byte read and the multiplies of `apply_signs4`.
  - Hot loop, instructions, ocloc 26.24, spills 0 everywhere (`docs/xe2-tuning.md` 16c): bmg-g31 IQ3_XXS gemv_v 1 / 4
    rows 178 / 602 -> 134 / 424 (0.86 -> 0.64 instructions a byte at 1 row), IQ3_S gemv_v 189 / 651 -> 170 / 559,
    IQ2_XXS 166 / 559 -> 124 / 379, IQ2_XS 578 -> 398, IQ2_S 165 / 553 -> 139 / 452, gemv_mt_v IQ3_XXS 188 / 400 ->
    143 / 310; ptl-h alike; dg2-g10 IQ3_XXS 179 / 586 -> 146 / 426, IQ3_S 221 / 774 -> 179 / 572; mtl alike.
  - Accuracy: **bit-identical**: `--dump-logits` on the golden prompt, the branch's runz off and on: 27B
    5C199FD26C0DEF20 (8 lanes and `ARC_NO_SG8=1`), 27B `--mtp` 7124CD2145DB132D (`gemv_mt_v` with the masks, TB 3-8),
    35B-A3B EF37993715CC7D39, Qwen4 precise A509AFA87F48CDF2, fast 4FC8EF7D8258DBA3, each equal.
  - Speed, the laptop, the 27B, `--bench-pp 512 --n 128 --prof-gen`, two rounds (A B B A, then B A A B; A off):

    | Run | off | on |
    |---|---|---|
    | round 1, step ms | 186.8 (cold) / 202.7 | 202.8 / 208.3 |
    | round 2, step ms | 200.3 / 199.8 | 204.5 / 204.2 |
    | round 2, the IQ3_XXS gates (8,192 launches) | 5,108 / 5,112 ms, 60.0 GB/s | 5,361 / 5,331 ms, 57.2-57.5 GB/s |

    ~2 % slower on the laptop: its GEMVs wait on memory (the gates at 85-87 % of its bandwidth), so the shorter loop
    gains nothing, and each work-group stages twice the table. Hence opt-in: for the cards whose IQ2 / IQ3 GEMVs are
    bound by issuing instructions (the B70's IQ3, 16c; the A770's, 16b), to measure with `bench\gemv_probe.ps1`'s
    `masks` / `masks_v` rows.

- **2026-12-07, the codebook sign masks without the second multiply, every GPU** (the 99 % row's B70 tg step;
  `apply_signs4` in `zero/kernels/decode.cl`: the 0xFF byte masks as `(b << 8) - b` instead of `b * 0xFF`, equal
  modulo 2^32; used by the IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S decodes of `gemv`, `gemv_v`, `gemv_mt(_v)` and
  `decode_moe.cl`).
  - Hot loop, instructions, ocloc 26.24, every one-token form of the 27B, Qwen4 and the 35B plans (34 forms on each
    of bmg-g31 with `-DNO_SG8`, ptl-h with `-DNO_SG8`, dg2-g10, mtl; `gemv_bf16` is in another file): the 10 that use the signs shorter on all four,
    the rest the same code; spills 0 (`docs/xe2-tuning.md` 16c). bmg-g31: IQ3_S gemv 1 / 2 / 4 rows 235 / 439 / 849
    -> 227 / 423 / 810, with `-DGV_WORDS -DGEMV_DB` 224 / 790 -> 214 / 750; IQ3_XXS gemv_v 185 / 632 -> 178 / 602;
    IQ2_XS / IQ2_XXS / IQ2_S at 4 rows 612 / 592 / 584 -> 578 / 559 / 553; moe_gateup_q IQ3_S 344 -> 326. dg2-g10:
    IQ3_S 219 / 400 / 762 -> 208 / 385 / 752; IQ3_XXS 185 / 606 -> 179 / 586; IQ2 4 rows -5 %; mtl alike.
  - Tried and dropped: s4's bits spread with shifts instead of the first multiply, +30-40 instructions.
  - Accuracy: **bit-identical**: `--dump-logits` on the golden prompt, the same runz with main's kernels and the
    branch's: 4B 70906E39A9EE61BB, 9B 5E65E3BD605C2168, 27B 5C199FD26C0DEF20, 35B-A3B EF37993715CC7D39, Qwen4 precise
    A509AFA87F48CDF2, fast 4FC8EF7D8258DBA3, each equal; the 27B with `ARC_NO_SG8=1` (the 16-lane kernels), with and
    without `ARC_GV_WORDS=1`, 5C199FD26C0DEF20; `bench/gemv_bench` `GB_CMP` against main's `decode.cl` on the 27B's
    21 IQ3_XXS gates (16 lanes 1 row, 8 lanes 4 rows) and 25 IQ3_S up matrices (`-DGV_WORDS`): identical.
  - Speed: not measured on the laptop (its GEMVs wait on memory, as with the 16-bit multiplies above). The B70 and
    the A770, where the IQ3 GEMVs are at their issue limit, to measure (#122, #125).

- **2026-12-07, `ARC_GV_WORDS=1`, opt-in: plain IQ3_S's one-token `gemv` decodes from words, 16-lane GPUs only** (the
  99 % row's B70 tg step; `zero/kernels/decode.cl` decode32 `-DGV_WORDS`, `gv_words_def` in
  `zero/gemm/strategies/gemv.h` for `gemv` and `gemv -DGU2`; several tokens take `gemv_mt_v` for plain IQ3_S). The branch reads the superblock from the
  local window as 32-bit words (qs, signs, qh, scales, d) and takes the bytes with shifts, in place of byte reads
  widened one by one: the same bytes, the same values. Not on 8-lane GPUs, not with `ARC_IQ3S_TILE` (an `#error`
  guards both layouts).
  - Hot loop, instructions, ocloc 26.24, spills 0 everywhere (`docs/xe2-tuning.md` 16c): bmg-g31 / g21 gemv 1 / 4
    rows 250 / 900 -> 224 / 790 (1.12 / 1.00 -> 1.00 / 0.88 instructions a byte; moves 67 -> 31 at 1 row), gate + up
    2 rows 468 -> 413; ptl-h 246 / 883 -> 224 / 782; dg2-g10 and mtl longer (228 / 808 -> 244 / 880), so never passed
    there; gemv_v and gemv_mt_v unchanged (their own reads).
  - Tried first and dropped: the window's block reads kept in registers and handed out with per-lane
    `sub_group_shuffle`, the form 16c proposed: bmg-g31 250 -> 348, 900 -> 1,270 (each shuffle a loop with branches).
  - Accuracy: **bit-identical**: `bench/gemv_bench` `GB_CMP` on the 27B's 25 IQ3_S `ffn_up` matrices, 1 and 4 rows,
    identical; `--dump-logits` on the golden prompt with the 16-lane kernels forced (`ARC_NO_SG8=1`), off and on:
    5C199FD26C0DEF20 both, the default path's hash; the default 8-lane path with `ARC_GV_WORDS=1` the same (the switch is not passed there).
  - Speed: not measured; the laptop's iGPU has 8-lane sub-groups and waits on memory. B70 / B60 / B390 owners:
    `bench\gemv_probe.ps1`'s `words` row (A B against `normal`).

- **2026-12-07, 16-bit multiplies in the codebook decode on 8-lane GPUs** (the 99 % row's step 2; `MUL16` / `IMUL16` in
  `zero/kernels/decode.cl`, used in `apply_signs4`, the scale x dot-sum products of `gemv`, `gemv_v`, `gemv_mt`,
  `gemv_mt_v` and `decode_moe.cl`'s expert sum). Xe-HPG and Xe-LPG have no 32 x 32 integer multiply: each 32-bit
  product is `mul` + `mach`. The operands fit in 16 bits (a sign nibble <= 15, a scale or min at most 8 bits), so a
  cast to `ushort` / `short` gives a 32 x 16 multiply, one instruction, and the same product. Not with `-DNO_SG8`
  (Xe2 / Xe3 multiply 32 x 32 natively; there the casts added moves, bmg-g31 IQ3_S 849 -> 888). Not for Q2_K
  (`-DQT=10`): the casts cost it 3 instructions on dg2-g10.
  - Hot loop, instructions, ocloc 26.24, dg2-g10 (the A770), as the laptop's plan builds the forms (`docs/xe2-tuning.md`
    16b): IQ3_S gemv 4 / 2 / 1 rows 798 / 411 / 225 -> 762 / 400 / 219; IQ3_XXS gemv_v 4 / 1 rows 636 / 192 -> 606 / 185;
    IQ2_XS 614 -> 581; IQ2_XXS 574 -> 549; IQ2_S 683 -> 680; Q6_K moe_down 626 -> 618, gemv_v 238 -> 234; IQ1_M 1,058 ->
    1,060; every other form the same. mtl and arl-h alike (IQ3_S 794 -> 757). bmg-g31 and ptl-h with `-DNO_SG8`: every
    form the same code as before. No new spill on any of them.
  - Accuracy: **bit-identical**: `--dump-logits` on the golden prompt (~1,100 tokens in chunks of 512, 16 generated),
    the same runz with HEAD's kernels and the branch's: 4B 70906E39A9EE61BB, 9B 5E65E3BD605C2168, 27B 5C199FD26C0DEF20,
    35B-A3B EF37993715CC7D39, Qwen4 precise A509AFA87F48CDF2, fast 4FC8EF7D8258DBA3, each equal.
  - Speed, the laptop, the 27B IQ3_S, `--bench-pp 4096 --n 128`, A B B A (A HEAD's kernels), tok/s:

    | Run | tg128 | median step | pp4096 (run 2) |
    |---|---|---|---|
    | A | 5.49 | 182.0 ms | 135.2 |
    | B | 5.19 (its first step compiled the kernels: 1,203 ms) | 184.4 ms | 138.5 |
    | B | 5.47 | 182.3 ms | 135.6 |
    | A | 5.50 | 180.9 ms | 136.0 |

    Flat on the laptop, as expected: its GEMVs read at 79 % of its bandwidth, so they wait on memory, not on issue.
    The A770's IQ3_S GEMVs are at 0.89-1.00 instructions a byte against a budget of ~1.1 (16b): there the shorter
    loop is what should count. Its owners to measure (#125).

- **2026-12-07, the fused two-pass one-token GEMV in 256 registers on 8-lane GPUs** (the 99 % row's step 3;
  `plan_gemv` in `zero/gemm/strategies/gemv.h`). A register file: the same kernels and sums.
  - One token (`gemv` / `gemv_v -DQ2F`): 256 on GPUs with 8-lane sub-groups (Alchemist, Xe-LPG) at 4 or more rows a
    sub-group. With 128, ocloc 26.24 (dg2-g10 and mtl alike), scratch messages a thread: gemv Q5_K 36, Q3_K 35, Q6_K
    23, Q2_K 12, Q4_K / Q8_0 6; gemv_v Q5_K / Q6_K 28; with 256 none, and Q5_K's hot loop 716 -> 689 instructions.
    The codebook types and 1-2 rows did not spill (Q5_K at 2 rows: 3 messages, left as it is). 16-lane GPUs'
    registers are twice as wide: no spill there, unchanged.
  - To measure, not changed: 2-8 tokens (`gemv_mt_v -DQ2F`) on the B-series, which builds it with 128, spill at rows x
    slots >= 32 (bmg-g31: 4 rows and 4 tokens 14-50 messages, 2 rows and 8 tokens 21-55, IQ3_S / IQ3_XXS / IQ4_XS /
    Q6_K; 16 or fewer none; with 256 none). 128 stays: a B60 measured it faster for MTP, and 256 halves the threads an
    EU. A B60 / B70 MTP A B with `ARC_GEMV_MT_GRF=256` decides (docs/spills.md). 8-lane GPUs and iGPUs build it with 256
    already.
  - Tried first and dropped: reading the residual's int8 values per row instead of once a step (fewer registers held):
    Q5_K's loop 716 -> 805 instructions and still 25 messages.
  - The laptop's driver (32.0.101.9175), `runz --spill-scan` on Qwen4-35B-A3B precise: before, `gemv -DQT=13 -DGROWS=4
    -DQ2F` 352 bytes a thread; after, none (the one form left spilling, `gemm -DQTYPE=103`, 1,920 bytes, as before).
    Qwen4 now has its rows in `tests/spill_budget.txt` for this card (`test_spill_budget.ps1`: 0 new or over).
  - Accuracy: **bit-identical**: `--dump-logits` on the golden prompt, A509AFA87F48CDF2 plain and CCF812E58282EC91 with
    `--mtp`, before (`ARC_GEMV_GRF=128 ARC_GEMV_MT_GRF=128`) and after.
  - Speed, the laptop, Qwen4-35B-A3B precise, `--bench-pp 4096 --n 128`, A B B A (A: `ARC_GEMV_GRF=128`), tok/s:

    | Run | tg128 | pp4096 (run 2) |
    |---|---|---|
    | A (128) | 14.33 (the first run, cold) | 168.4 |
    | B (256) | 15.74 | 168.0 |
    | B (256) | 15.77 | 169.3 |
    | A (128) | 15.39 | 168.7 |

    tg +2.3 % against the warm A; the prompt unchanged. Alchemist and the B-series to measure.

- **2026-12-07, fixed: `ARC_XPREDICT=1` refused (Qwen4) ran the statistics anyway** (`zero/engine_stream.h`
  `xpredict_ok`). Before, a refused `=1` still launched the next layer's router and read each prediction back on the
  CPU, blocking. Owners' Qwen4: a B60 tg256 43.5 -> 42.0 (-3.5 %, drift 0.3 %), the split path's "all hits ... to the
  first expert kernel" 6 -> 74-77 ms; a B580 -2.6 %; another B60 about -4 %. After: off, one note, nothing launched.
  - The laptop, Qwen4 precise, a 4 GB expert cache: the logits of unset and `=1` the same (golden prompt, 32
    generated tokens); tg128 unset / `=1` / `=1` / unset 14.50 (the first, cold run) / 15.93 / 16.26 / 16.33 tok/s;
    no stats lines. The 35B (allowed) still reads ahead: 3,461 misses caught in 128 tokens.

- **2026-12-07, the B-series on Linux: `attn_fa`'s 8 q heads a sub-group by default** (Qwen4 / Flash Next's precise
  mode; `zero/gemm/kind_defaults.h` `fa_gq_linux`, `zero/gemm/attn_plan.h`). Owners' cards (`gpu_sweep`'s attention
  kit, Qwen4-35B-A3B's precise mode at 32K, gq 4 -> 8, A B B A), every one with the logits unchanged:
  - Linux: a B580 +3.4 % twice (attention -22 %); two B60s +6.7 % and +7.4 %; a B70 attention -14 / -17 %.
  - Windows (a B580): attention +34 %, so Windows keeps 4 until a rerun there.
  - The laptop (Windows, Xe-LPG): not affected, bit for bit. `tests/test_attn_plan.cpp`: every kind on Windows as
    before; on Linux only the B-series with DPAS changes.

- **2026-12-07, `ARC_GDN_NORM_EPI=1`: `gated_norm_quant` in one token's `gdn_recur`** (opt-in on every GPU; Phase 2
  item 3, the DeltaNet chain; `zero/kernels/ops.cl` -DGNORM_EPI, `zero/engine_qwen.h` layer_gdn). gdn_recur's 64-item
  work-groups write a 256-value superblock in fours; each counts in on the superblock's counter (device-scope
  release / acquire, as hc_up1's HC_UPQ) and the last to arrive runs gated_norm_quant's arithmetic in its order, its
  shuffles as local memory. In Qwen4's precise mode it also writes the residual's int8 pass. The residual's
  `v - q * s` is written as an explicit fma: that is what the driver (32.0.101.9175) made of quant_store16's line
  inside gated_norm_quant, and the plain line compiled otherwise inside gdn_recur (logits 28F6... / 37782... until
  then). Another driver may contract it otherwise, so the sweep's kit compares the logits on each card.
  - Accuracy, the laptop (125H), `--dump-logits` on the golden prompt (chunks of 512, 16 generated), off against on:
    the same on Qwen3.5 4B / 9B, Qwen3.8 27B, Qwen3.6 35B-A3B, Qwen4 35B-A3B precise (A509AFA8..., main's) and fast;
    the epilogue taken in every on run (`ARC_GEMM_PLAN=1`), no separate gated_norm_quant at one token.
  - Spills (`runz --spill-scan`): 0 in each GNORM_EPI form (4B with H8F, 27B, 35B, Qwen4 precise and fast).
  - Launches a token, off -> on: 4B 426 -> 402, 27B 837 -> 789, 35B-A3B 632 -> 602, Qwen4 precise 892 -> 862, fast
    852 -> 822.
  - Generation, tg128 after a 4,096-token prompt, off / on / on / off (tok/s): 4B 20.65 / 20.74 / 20.72 / 20.65;
    27B 4.96 / 4.83 / 4.92 / 4.80; 35B-A3B 21.60 / 21.51 / 21.48 / 21.75; Qwen4 precise 13.94 (the first, cold
    run) / 15.02 / 15.28 / 15.39; fast 17.12 (cold) / 17.91 / 18.27 / 18.30. Flat within the drift.
  - Other GPUs: off until an owner measures it (`gpu_sweep`'s attention kit, the DeltaNet step).

- **2026-12-07, Qwen4-35B-A3B: the mixers' up projections as -DHC_Q8S, not f32** (`hc_q8s_rows` in
  `zero/engine_load.h`, `q8ssb_dot_v` and `HC_SBB` / `HC_SBQ` / `HC_SBD` in `zero/kernels/ops_flashnext.cl`; the type
  tag `kHcQ8S` in `zero/engine.h`). The entry below kept the down projections as Q8_0 but not the up projections:
  `blk.N.hc_*_up.weight` are Q6_K [256, 8192] in the file, and their values are not exact in Q8_0 (two Q6_K sub-block
  scales in a 32-value block). The new load line showed it: 82 matrices as Q8_0, 80 as f32. So `hc_up1` still read f32
  rows, and the entry below's hc_bench row "Q8_0 (after)" held only for `hc_down1`.
  - The form: 320 bytes a 256-value superblock: 16 f32 scales (the Q6_K sub-block's d x sc, exact: an f16 times an
    int8), then the 256 values q - 32 as int8. s x q is the file's value exactly (24 bits at most); the loader checks
    every value against the f32 rows (`decode_sb`, compared byte for byte) and keeps f32 for the whole matrix if one
    differs. Lane l of `hc_down1` / `hc_up1` takes the 16 values of one scale; `hc_gemm_f32` reads the scale per 16
    values. Each product is taken as (s x q) x x in the f32 form's order: the sums are the f32 rows' bit for bit.
  - Load line (serverz): "HC mixer matrices: 82 as Q8_0, 80 as Q8 with Q6_K's scales, 0 as BF16, 0 as f32".
  - Accuracy: **bit-identical** to main (the f32 up rows): `--dump-logits` on the golden prompt (~1,100 tokens in chunks of
    512, 16 generated) precise A509AFA87F48CDF2, fast 4FC8EF7D8258DBA3 with both builds.
  - Speed, the laptop, `--bench-pp 4096 --n 128`, A B B A (A main's runz, B this branch), tok/s:

    | Mode | tg128 | pp4096 (best of 3) |
    |---|---|---|
    | Precise | 13.30 -> 15.34 (+15.3 %, drift 7.8 %) | 159.8 -> 168.3 (+5.3 %, drift 1.1 %) |
    | Fast | 15.45 -> 18.30 (+18.5 %, drift 7.7 %) | 377.7 -> 401.4 (+6.3 %, drift 7.3 %) |

    (A first precise run had B2 at 4.76 tok/s generation, the first run after the build; the rerun above is the
    one kept.)
  - VRAM: the up rows 8.4 -> 2.6 MB a matrix, ~0.45 GiB less for 80 of them, which goes to the expert cache.
  - Spills: none in the mixer kernels (`tests\test_spill_budget.ps1 -Write` on Qwen4: the two forms that spill on
    this card are a `gemm` (QTYPE 103) and a `gemv` (Q2F) form, as on main; Qwen4 has no rows for this card yet).
  - Launches: unchanged. The `--ctx auto` key adds the form ("|hcb8"), so sizes worked out with the f32 rows are
    worked out again.
  - **Arc Pro B60** (MaineTim, #121; Linux, driver 26.40.40196, precise mode, every expert cached), `--bench-pp 4096
    --n 128`, A B B A with `ARC_HC_Q8EXACT` (A 0, B 1), tok/s:

    | Release | tg128 A / B / B / A | tg128 off -> on | pp4096 off -> on | Weights a token |
    |---|---|---|---|---|
    | 2026.12.07.03 (down rows only) | 40.22 / 47.86 / 47.81 / 44.64 | 44.6 -> 47.8 (+7.2 %) | 439.2 -> 443.7 (+1.0 %) | 3,620 -> 3,085 MB |
    | 2026.12.07.04 (both) | 41.30 / 52.25 / 52.12 / 44.59 | 44.6 -> 52.2 (+17.0 %) | 439.2 -> 445.4 (+1.4 %) | 3,620 -> 2,623 MB |

    (Off is the second A run each time: .03's first A run had 135 expert misses, and .04's first A run spent 8.1 s
    building the generation kernels after the update, 41.30 without that step.) The median step went 22.0 -> 18.9
    ms. The card's driver reports no spills for the mixer kernels. At 52 tok/s the B60 reads 137 GB/s, 31 % of its
    measured 446 GB/s. 2,623 MB at that bandwidth would take 5.9 ms, so most of the 18.9 ms step is not weight reads.
  - **Arc B390** (gee456, #126; Windows, driver 32.0.101.9175, slow RAM, precise mode), on 2026.12.07.03 (the down
    rows only), A B B A with `ARC_HC_Q8EXACT`:
    - tg128 16.64 / 19.16 / 19.09 / 16.93: 16.79 -> 19.13, +13.9 % (drift 1.7 %);
    - pp4096 276.3 -> 277.8, +0.6 %, inside the drift.

- **2026-12-07, Qwen4-35B-A3B: the HC mixers' rows as Q8_0, not f32** (`hc_mixer_weight` in `zero/engine_load.h`;
  `ARC_HC_Q8EXACT=0` the f32 rows of before). Qwen4's mixer tensors are Q8_0 in its file
  (`blk.N.hc_attn_down_inject.weight` Q8_0 [8192, 260] and so on). `hc_bf16()` is on in both of Qwen4's modes, and
  `hc_exact_weight` kept every value that is not exact in BF16 as f32. The loader now requantizes the values to the
  engine's Q8_0 form and keeps that form when it dequantizes to the same floats, compared byte for byte. The kernels
  are the existing default forms of `hc_down1` / `hc_up1` / `hc_gemm_f32`, still on f32 inputs; no kernel changed.
  - Where the time was (`--bench-pp 4096 --n 128 --prof-gen`, before): `hc_up1` + `hc_down1` were 33.5 % of a
    generated token's GPU time in precise mode (1,911 + 1,712 ms over 10,368 calls each) and 35.1 % in fast mode.
  - `bench/hc_bench` at Qwen4's shape (E 2048, 4 streams, low rank 256, 80 mixers back to back), µs a call:

    | Rows | hc_down1 | hc_up1 | Both |
    |---|---|---|---|
    | f32 (before) | 156.9 | 161.3 | 318 |
    | BF16 | 84.9 | 77.4 | 162 |
    | Q8_0 (after) | 40.8 | 40.3 | 81 |

  - Speed, the laptop, `--bench-pp 4096 --n 128`, A B B A (A `ARC_HC_Q8EXACT=0`, B the default), tok/s:

    | Mode | tg128 | pp4096 (best of 3) |
    |---|---|---|
    | Precise | 11.75 -> 13.17 (+12.1 %, drift 7.0 %); again 11.82 -> 13.77 (+16.5 %, drift 6.9 %) | 147.3 -> 154.0 (+4.5 %, drift 1.0 %) |
    | Fast | 12.88 -> 15.40 (+19.6 %, drift 1.8 %) | 324.7 -> 357.8 (+10.2 %, drift 0.1 %) |

  - Accuracy, against the f32 reference (`tools/ref_forward`), 480 tokens of prose (qwen-prose-3584's first 480):
    - The prompt path (`hc_gemm_f32`): the same KL with both forms. Its Q8_0 form multiplies each value as d x q,
      the products of the f32 form. Precise 0.00232 (max 0.171, same top token 474 / 480); fast 0.02027 (max 0.837,
      444 / 480; the fast mode's limit is ~0.05).
    - The decode path (`--kl-decode`), f32 -> Q8_0 rows: precise 0.00394 (max 0.208, 99.1 % without near-ties) ->
      0.00126 (max 0.035, 100 %); fast 0.01737 (max 0.670, 95.7 %) -> 0.01566 (max 0.371, 96.1 %). This gain is
      rounding order, not accuracy: `hc_down1` / `hc_up1` sum q x x and then multiply by d. With the Q8_0 kernels
      changed for a test to multiply d x q into each product, the Q8_0 rows gave exactly the f32 rows' 0.00394 /
      0.208. Qwen4's one-token path is that sensitive to rounding at this level. Both forms are accurate to ~1e-7
      against a double-precision sum (`hc_bench HC_CMP=1`). The same with a 12 GiB expert cache for both forms and
      with `ARC_HC_UPQ=0` (the fused quantization: bit-identical).
  - VRAM: 0.5 GiB less for the mixers (the engine's buffers 17.68 -> 17.18 GiB with a 12 GiB cache). By default the
    expert cache takes it: 13.98 -> 14.46 GiB (8,740 -> 9,044 slots).
  - `ARC_HC_Q8EXACT=0` is the code of before, bit for bit (`--dump-logits` on the golden prompt against main's runz:
    precise 9022F2FA10582843, fast A8CD0394EE4B1A42). Golden set, the default: new hashes for base A509AFA87F48CDF2,
    short, mtp and tp2; `fusion` (`ARC_GDN_FUSE=0`) equals base; `layer` is not run (`--split layer` refuses Qwen4).
  - Launches: unchanged. Flash Next's BF16 mixer rows are kept as BF16, as before.

- **2026-12-07, streamed MoE models: the next layer's experts read ahead in one-token steps, opt-in
  (`ARC_XPREDICT=1`, qwen35moe only)** (`zero/engine_stream.h`, `zero/engine_moe.h`, `XCache::read_ahead` in
  `zero/xcache.h`). Layer l+1's router runs on layer l's MoE input (its own weight type, the existing GEMV path). The
  top 8 experts not cached are read from the SSD into staging while layer l's kernels run. A staged record is
  copied by `ensure(l+1)` only if the routing chose its expert; nothing is evicted for a guess, and the routing is
  computed and used as before. Engaged while the last 8 tokens missed >= 4 experts a token on average.
  - The prediction's stats (`ARC_XPREDICT=stats`, kept in the build; tg128 after a 3,000-character prompt, a 4 GB
    cache): the share of the misses that the top 8 caught, and the records read for nothing per caught one:

    | Model | All layers | Layers 1-4 | Layers 5+ |
    |---|---|---|---|
    | Qwen3.6 35B-A3B | 69.1 % at 0.63 | 56.4 % at 1.23 | 71.6 % at 0.54 |
    | Qwen4 35B-A3B, fast | 48.7 % at 2.13 | 41.1 % at 3.45 | 49.8 % at 1.97 |
    | Qwen4 35B-A3B, precise | 46.5 % at 2.69 | 38.4 % at 4.76 | 47.7 % at 2.44 |

    Qwen4 is below the 50 % bar (a per-layer gate does not lift it), so `=1` reads nothing for it and says so; a
    family joins the allow-list only after its own stats pass (>= 50 % caught, <= ~1 wasted a caught).
  - Speed, the laptop (125H), the 35B, tg128 after the same prompt, A B B A (A off, B on), tok/s:

    | Cache | Read one at a time | Read two at a time (the default) |
    |---|---|---|
    | 4 GB, cold | 13.46 -> 14.15 (+5.1 %, drift 0.1 %) | 13.33 -> 14.58 (+9.3 %, drift 1.8 %); another run +10.1 % |
    | 4 GB, warm | 13.73 -> 14.11 (+2.7 %, drift 4.1 %) | – |
    | 8 GB, cold | 17.77 -> 18.10 (+1.9 %, drift 0 %) | 17.73 -> 18.67 (+5.3 %, drift 0.2 %) |
    | 8 GB, warm | 18.23 -> 19.03 (+4.4 %, drift 8.0 %) | – |
    | 14 GB, cold (one run each) | – | 20.50 -> 20.67 (98.1 % hits: engaged 48 tokens, off 81) |

    Batches of 4 and 8 records at 4 GB, cold: +9.6 % and +8.0 %, with more records wasted (3,231 and 3,586 against
    2,562 with 2). At 4 GB, two at a time, 4,800 of 8,827 misses were read ahead and ~2,500 records wasted (about 3.8 GB
    of extra SSD reads in 128 tokens); `ensure` waited ~0.8 s in all for the read-ahead to stop between batches
    before reading the real misses. With the threshold at 40 (8 GB) it ran in 20 tokens of 129.
  - Accuracy: bit for bit (`--dump-logits`, the prompt + 32 tokens, a 4 GB cold cache): the 35B, the 35B with
    `ARC_TP_SIM=1 --gpus 2` and with `--gpus 2 --split layer` (`=1` and `=stats`; a stage predicts only the layers
    it holds), Qwen4 fast and precise (no read-ahead), Inkling 2 Mini (not a standard router: none).
  - Launches: none by default; while engaged, one router GEMV a layer (39 a token on the 35B). No kernel changed.
  - VRAM / RAM: none (staging is the prefetch's). SSD: the wasted reads above.
  - Open: a RAM tier (`ARC_XRAM_GB`, discrete cards only, so not measurable on the laptop) turns many misses into
    RAM copies, which shrinks what a read-ahead can win and changes the threshold's meaning; a B580 / B60 owner's
    streamed run with the tier full decides whether it helps there.

- **2026-12-06, one token's experts: a row loop, opt-in (`ARC_MOE_RL_GU` / `ARC_MOE_RL_DN`, off by default)**
  (`zero/kernels/decode_moe.cl` `-DGU_RL` / `-DDN_RL`; the plan in `zero/gemm/strategies/expert.h`). A sub-group of
  `moe_gateup_q` / `moe_down_q` at TM 1 takes R groups of its rows in turn: the grid R times smaller, the decode tables
  staged in shared memory once for R times the rows.
  - Kernels, `moe_bench` (the 35B, 40 layers, the 125H): gate / up R 1 / 2 / 4 / 8 151 / 141 / 140 / 200 us; down (4
    rows) R 1 / 2 / 4 97 / 93 / 91 us. Bit for bit against R 1 (h and y, every layer).
  - Generation, the laptop, `--bench-pp N --n 256`, A B B A (A off, B R 4 / 4), tok/s:

    | Model | 4K: A / B / B / A | 32K: A / B / B / A |
    |---|---|---|
    | Qwen3.6 35B-A3B | 21.48 / 21.56 / 21.88 / 21.77 (+0.4 %) | 19.97 / 19.68 / 19.76 / 19.96 (-1.2 %) |
    | Qwen4 35B-A3B, precise | 11.77 / 12.32 / 12.12 / 11.62 (+4.5 %) | 10.89 / 10.97 / 10.97 / 10.95 (+0.5 %) |
    | Qwen4 35B-A3B, fast | 13.38 / 13.77 / 13.88 / 13.85 (+1.5 %) | 13.24 / 13.28 / 13.15 / 13.18 (0 %) |

    Qwen4's first A runs at 4K still read experts from the SSD (169-428 misses; none after). The kernel gain is ~0.3 ms
    a token of ~47-90: within the drift, and not the same at 4K and 32K. Off by default on every kind.
  - The logits: bit for bit with R 4 / 4 (`--dump-logits`, a 3,000-character prompt + 32 tokens): the 35B, Qwen4
    precise and fast, Inkling 2 Mini.
  - Spills (ocloc 26.40; mtl-h, arl-h, dg2-g10, bmg-g21, ptl-h): 0 with R 1 and 4 for every one-token form of the
    Qwen models and Inkling, but NVFP4's down rows with `-DFV` (Inkling): 32 bytes on Meteor Lake with R 4, so the
    plan keeps NVFP4's down at R 1.
  - VRAM / RAM: none.

- **2026-12-06, `attn_q8`'s tile loop: 1,074 -> 973 instructions, the same results** (`zero/kernels/ops_attn.cl`:
  `b % nbc` carried by the loop; the V scale read in every lane, then selected; the K / V / scale reads as 32-bit
  offsets from pointers set once; P's 8-bit factor by `native_divide`, `PV_PACK`, shared with `attn_split` and the
  decode kernels). Phase 2's E, after the ISA count (ocloc 26.40, mtl-h, the 35B's form with k4: the loop's steady
  path without the softmax's rescale blocks).
  - Instructions a tile: 1,074 (512 DP4a) -> 1,000 (the divisions) -> 996 (the scale read) -> 990 (the offsets) -> 973
    (`native_divide`).
  - Speed, the laptop (125H), the 35B-A3B at a 32K prompt (`--bench-pp 32768 --n 0 --prof`, two passes, the first
    timed), main / branch / branch / main: attention 14.93 / 14.40 / 14.41 / 14.91 s (-3.4 %), prompt 599.1 / 600.8
    / 607.7 / 585.3 tok/s (+2.0 %). The last two changes, in one A B B A against the first two: 14.55 / 14.45 / 14.44
    / 14.58 s (-0.8 %; `native_divide` alone -0.2 to -0.4 %, the offsets alone within noise).
  - Accuracy: bit for bit. 4K logits (the prompt and 8 tokens) against main: the 27B, the 35B-A3B with k4 on and off,
    Qwen4 precise and fast; Qwen4 fast at 8K (its QSA form) the same. Golden base and short, 12 / 12 against main.
    `native_divide` on the other kinds, ocloc 26.40 (arl-h, dg2-g10, bmg-g21, ptl-h, as on mtl-h): the exact division
    is `math.inv` of the bound times 255, plus branches for a bound at or above 2^73, a denormal one and one equal to
    255; `native_divide` is the same `math.inv` and multiply without them. The bounds that reach it (above 2^-100,
    `pb` <= 1 times a V scale) take the same path on each, so the bits stay the same there too.
  - Spills, ocloc 26.40: 0 on mtl-h, arl-h, dg2-g10 and bmg-g21 in the forms that run (the 35B, the 27B, the 4B / 9B,
    with and without k4), but Qwen4's QSA form on mtl-h, 256 -> 192 and 320 -> 256 with k4 (the laptop's driver: 0).
    The 27B's k4 form, which the plan never builds (3 q heads a sub-group), 384 -> 480 on arl-h / dg2-g10.
  - Launches: the launch budget on six models, 0 over.
  - Not kept: double-buffered tiles (`-DDOUBLE_BUF`, one barrier a tile), the same results and the same time (14.13 /
    14.22 / 14.22 / 14.23 s); P . V summed in integers across tiles (`docs/lessons-intel-arc-igpu.md`, section 5).

- **2026-12-06, `attn_q8` reads K's tile as uint4 (`ARC_ATTN_PLAN` key `k4`; on by default for Meteor Lake)**
  (`zero/kernels/ops_attn.cl` `-DQ8_K4`: K's half of the shared-memory tile stored [word / 4][key][word % 4], QK's
  sums from one 16-byte read a lane for 4 words, 16 reads a tile instead of 64; `zero/gemm/attn_plan.h`,
  `zero/gemm/kind_defaults.h` `q8_k4`). Phase 2's E, the first step.
  - Speed, the laptop (125H), the 35B-A3B at a 32K prompt (`--bench-pp 32768 --n 0 --prof`, two passes, the first
    timed), off / on / on / off: attention 15.61 / 14.87 / 14.91 / 15.70 s, prompt 665.1 / 675.1 / 673.9 / 662.8 tok/s
    (+1.5 %).
  - Where the time went before (each part of the loop removed alone, timing only): QK 5.9 s, P . V 6.3 s, the softmax
    1.9 s, the tile fetch and barriers 3.0 s (mostly under the arithmetic). Double-buffered tiles: no change.
  - Accuracy: bit for bit. 4K logits on and off: the 27B, the 35B-A3B, Qwen4 precise and fast the same; Qwen4 fast at
    8K (its sparse QSA form, built with `-DQ8_K4`) the same. Golden base and short on six models, 12 / 12 against
    main.
  - Spills: 0 on the laptop's driver in every form it runs. With 3 q heads a sub-group (the 27B) the form spilled 416
    bytes on the laptop (ocloc 26.40: 384 on arl-h and dg2-g10, 0 on mtl-h and bmg-g21), so `k4` needs 4 or more.
    ocloc 26.40, 4 heads (the 35B, the 4B / 9B, Qwen4's QSA form): 0 on mtl-h, arl-h, dg2-g10, bmg-g21, but Qwen4's
    QSA form on mtl-h 256 -> 320 (the driver: 0 and 0). The laptop's spill budget: 5 models, 0 new or over.
  - Launches: the launch budget on six models, 0 over (the same kernels and launches; only attn_q8's options change).
  - Not kept: two 16-key blocks a step (one softmax reduction and P packing for 32 keys) spilled 7,712 bytes, the
    attention 25.9 s; an L1 prefetch of the tile after next did not build on this driver.
  - Other GPUs: off until an owner measures it (the attention kit's `k4=1` on Alchemist, the 140T, the B-series' Qwen4
    fast mode).

- **2026-12-05, `ARC_GDN_CONV_EPI=1`: the DeltaNet conv in the qkv GEMV's last step** (opt-in on every GPU; Phase 2
  item 5, slice 1). For one generated token, the GEMV that writes a DeltaNet layer's qkv rows also runs the short
  conv and its history update, so the separate `gdn_conv` launch goes away. Not where the activations take two passes
  (Qwen4 / Flash Next's precise mode: that kernel spilled 896 bytes a thread with the conv), not on split models, not
  for drafts or batches.
  - Accuracy, the laptop (125H): bit for bit. Golden runs: off 12/12 against main (the conv's code is now a function
    `gdn_conv` and the GEMV share); on 20/20 (Qwen3.5 4B / 9B, Qwen3.8 27B, Qwen3.6 35B-A3B, Qwen4 35B-A3B; base,
    short, MTP, slots); `ARC_BATCH=64` 2/2; split over 2 and 3 GPUs (`ARC_TP_SIM`) the same as off; Qwen4's fast mode
    2/2; a cold expert cache (`ARC_XCACHE_GB=4` / `3`, `ARC_XWARM=0`) 4/4. Spills 0 in every form it runs.
  - Launches a token, off -> on: 4B / 9B 426 -> 402, 27B 837 -> 789, 35B-A3B 632 -> 602, Qwen4 fast 902 -> 862.
  - Generation, 256 tokens after a 4,096-token prompt, off / on / on / off (tok/s): 35B-A3B 21.17 / 21.06 / 20.98 /
    21.72 (1.5-3 % slower); 27B 5.35 / 4.91 / 4.86 / 4.94 (noisy, not faster); Qwen4 fast 12.61 (the first, cold run)
    / 13.68 / 13.67 / 13.62 (equal).
  - Why the laptop does not gain (35B-A3B, `--prof-gen`, 64 tokens after the 4K prompt): `gemm_qkvz` 707.9 -> 812.7 ms
    and 73.0 -> 64.6 GB/s, minus `gdn_conv`'s 32.8 ms: net about +72 ms per 64 tokens. The conv at the end of a GEMV
    that waits on memory keeps its threads longer than the separate launch costs; the launches saved are ~0.1 ms of
    host time a token.
  - Next: an A B B A on the B-series (the B70's 35B runs ~600 kernels in ~10 ms a step, where launches limit). Slices
    2-4 (more work moved into the GEMVs) wait for that verdict.

- **2026-12-05, replay removed** (`zero/replay.h` deleted, its hooks in `zero/clrt.h` and `zero/engine.h`; the user:
  "can you do housekeeping by deleting these slow replay"). Removed, no speed change: off by default everywhere since
  2026.12.05.03, so the default path is the same code.
  - Accuracy, the laptop (125H): golden base and short on six models (Qwen3.5 4B / 9B, Qwen3.8 27B, Qwen3.6 35B-A3B,
    Inkling 2 Mini, Qwen4-35B-A3B), 12 / 12 bit for bit against main; `ARC_BATCH=64` (Alchemist's batched lists,
    forced) on the 4B, 2 / 2 bit for bit; `ARC_REPLAY=1 ARC_REPLAY_PROBE=1` on the 4B, bit for bit, each with its
    one "ignored" line.
  - Launches: the launch budget on the six models, launches and activation bytes a token and a 512 chunk as their
    rows. Host time a token, the 4B / 9B, the lowest of 5, A B B A against main's build: main 1,490 / 2,560 and
    2,010 / 2,460 µs, removed 1,580 / 1,950 and 1,620 / 2,290 µs (the same within the laptop's noise; the first
    pass, lowest of 3, had both over the 1.5x line under load, as main's merge run did with the 9B).

- **2026-12-05, replay off by default on every GPU** (`zero/xe2/engine_xe2.h` `xe2_replay_default`: false; the user:
  "just use immediate list if it faster"). A default change on the B-series only; `ARC_REPLAY=1` turns replay on.
  - Speed: the B-series' generation as with `ARC_REPLAY=0`, measured by users against replay on:

    | Card, model, release (issue) | replay on | the immediate list |
    |---|---|---|
    | Pro B60, Inkling 2 Mini / 35B-A3B / 27B, 2026.12.02.03 | 35.32 / 94.16 / 23.44 tok/s | 35.37 / 95.71 / 23.65 |
    | Pro B60, Qwen4 Q4_K_M, 2026.12.05.01 (#121) | 44.66 / 45.18 | 46.97 / 46.40 (+3.5 %) |
    | Pro B60, Qwen4 IQ4_XS, 2026.12.05.01 (#131) | 44.83 / 44.80 | 45.11 / 45.09 (+0.6 %) |
    | Pro B50, Qwen4, 2026.12.05.01 (#124) | 28.12 / 28.58 | 30.14 / 29.86 (+5 %) |

  - Accuracy: unchanged. Replay was bit for bit against `ARC_REPLAY=0` where experts are not streamed, and the iGPUs
    and Alchemist were off already (the laptop's golden equals as before: no run needed).

- **2026-12-05, fix: replay not used where experts are streamed** (`zero/engine.h` replay_family). An accuracy fix:
  replayed steps with expert-cache misses gave wrong logits. The laptop (125H), golden base and short, a small cold
  cache (`ARC_XWARM=0`), against the baselines (replay off):

  | Model, cache | replay off | replay forced, before | replay forced, `ARC_XSPLIT=0` | after the fix |
  |---|---|---|---|---|
  | Qwen4-35B-A3B, `ARC_XCACHE_GB=4` (72-78 % hits) | ok / ok | changed / changed | ok / ok | ok / ok |
  | Qwen3.6-35B-A3B, `ARC_XCACHE_GB=3` (64-74 %) | ok / ok | changed / changed | ok / ok | ok / ok |
  | Inkling 2 Mini, `ARC_XCACHE_GB=3` (68-82 %) | ok / ok | changed / changed | ok / ok | ok / ok |

  - "After the fix": the gate's test with replay forced through it (a test build); the release build with
    `ARC_REPLAY=1` gives the same.
  - The CPU's share of dense matrices kept in RAM is not gated: the 4B with `ARC_HOST_CPU=1 ARC_HOST_WEIGHTS_GB=1`,
    replay forced against off, base and short equal (5B0091E489ED8C8D / DA402E6884A71BB4, 16 steps replayed).
  - Speed: a streamed MoE model now generates as with `ARC_REPLAY=0` on the B-series. Dense models and MoE models
    with every expert on the GPU are unchanged.

- **2026-12-05, Phase 2 item 4, first part: replay's step event, the bounce buffer's free, the probe**
  (`zero/replay.h`, `zero/clrt.h`). The laptop (125H, driver 32.0.101.9175), Qwen4-35B-A3B UD-IQ4_XS,
  `--bench-pp 4096 --n 128`, replay forced (`ARC_REPLAY=1 ARC_REPLAY_FORCE=1`) where on; the laptop is not a B-series
  card, so its default is replay off and does not change:

  | Run | Median step | From a wait's end to the GPU's next work | Steps recorded |
  |---|---|---|---|
  | replay off | 81.7 ms | 83.5 us a wait | - |
  | replay before (a list's event each segment, the second step recording again) | 88.9 ms | - | 44 segments in step 2 for "memory freed" |
  | replay, one event a step | 86.7-90.9 ms | 187.6-241.2 us | 10 new shapes in step 2, memory freed 0 |

  - Where replay loses: after each host wait (Qwen4's MoE routing reads, about 40 a step) the GPU stays idle until
    the whole segment is noted, updated and appended, 188-241 us a wait against 84-134 us without replay, where the
    GPU starts on the first kernel. Sending a segment's first launch at once as a list of its own (tried, not in this
    change) brought the step to 83.2 ms and the gap to 97 us, but changed Qwen4's logits on its split-token path
    (greedy "5 0 0 0"; `ARC_XSPLIT=0` right): to be understood before it comes back.
  - The probe a step, replay on (one event a step): 81-117 us in 10-13 update calls (92-95 arguments), 614-643 us
    appending 41-42 lists, 57-73 us noting about 920 launches. The arguments updated, by kernel (`ARC_REPLAY_WHY=2`):
    the position in attn_fa, attn_prep and the QSA kernels (about 71 a step), the MoE kernels' weight bases and
    tables (about 20).
  - Answers: golden base and short, every model (4B, 9B, 27B, 35B, Inkling, Qwen4), equal to the baselines with
    replay off and forced on (one event a step); Qwen4 also with `ARC_REPLAY_EV=seg`.
  - Memory: 16 events a GPU for the steps.
  - The B-series' gain is what the owners measure: the iGPU's flushes are cheap.

- **2026-12-05, replay off by default for the qwen4exp family (Qwen4-35B-A3B, Flash Next) on the B-series**
  (`zero/xe2/engine_xe2.h` `xe2_replay_default`: `!hp.hc`). `ARC_REPLAY=1` still turns it on. Users' cards on release
  2026.12.05.01, Qwen4 `--bench-pp 4096 --n 256`, two runs each (tok/s, median step), before = replay on by default:

  | Card, file (issue) | Before (replay on) | After (= `ARC_REPLAY=0`) | |
  |---|---|---|---|
  | Pro B60, Q4_K_M (#121) | 44.66 / 45.18 (21.6 ms) | 46.97 / 46.40 (21.0 ms) | +3.6 % |
  | Pro B60, IQ4_XS (#131) | 44.83 / 44.80 (22.1 ms) | 45.11 / 45.09 (22.0 ms) | +0.6 % |
  | Pro B50 (#124) | 28.12 / 28.58 (33.4 ms) | 30.14 / 29.86 (31.55 ms) | +5.8 % |

  - Answers: replay is bit for bit against `ARC_REPLAY=0` (checked 2026-12-05 with the lists by segment shape), so the
    logits do not change. The laptop, not a B-series card, runs as before.
  - Memory: the recorded lists (a few hundred KB) no longer made for these two models by default.

- **2026-12-05, Phase 2's item 3 (Qwen4 as the pilot, the 35B second): the expert strategy** (`zero/gemm/strategies/`
  `expert.h`: `plan_experts` and the expert route functions; the experts' per-kind defaults in
  `zero/gemm/kind_defaults.h`, `xe2_moe_grf` out of `zero/xe2/engine_xe2.h`). Meant to change nothing in speed or
  results.
  - **Setup:** the laptop (125H, driver 32.0.101.9175), on main 94b165ef. The baseline is step 0's golden with main's
    four tp2 rows added. "Off" and "on" mean `ARC_GEMM_SHARED` unset and `=1`.
  - **Logits:** bit for bit, off and on, 27 runs each: the six models' base, short, mtp, slots and tp2.
  - **Check mode** (`ARC_GEMM_SHARED=1 ARC_GEMM_PLAN=1`; Qwen4, the 35B, Inkling): no product outside the layer, no
    plan missing from the catalog. The expert plans are today's choices. Qwen4 takes the fused two-pass tiles (TM 1 /
    8). The 35B takes moe_rg for 512-row chunks. Inkling's down projection runs per tile on the iGPU.
  - **gemm_check**, 0 not ok on each model:

    | Model | ok | skipped |
    |---|---:|---:|
    | Qwen4 | 1,260 | 104 |
    | 35B | 1,312 | 104 |
    | Inkling | 1,187 | 156 |

    The experts stage (`--stage experts`) covers the 35B, the standard MoE model. Its table equals main's run of the
    same command row for row: 63 cases, including the 18 where the per-tile form's sums differ from moe_rg's, as on
    main. With the check mode on, the same 63 cases give no outside products.
  - **Launches and activation bytes:** every row equal.
  - **Per-kind defaults:** `tests/test_gemm_params.cpp`, 10,656 cases equal (37 switch settings, the MoE ones
    included). One test-only case changes, as in the dense entries' change: `ARC_NO_SG8=1` (the 16-lane kernels forced
    on an 8-lane GPU) on an Alchemist card that offers DPAS builds moe_gemm with 256 registers instead of 128. The
    128 default is now the B-series kind's, not a trait's. Real hardware gets the same value as before on every kind.
  - **Host time a token** (`ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 32`, A B B A against main's build, appending +
    arguments): noise. The budget test's one OVER, the 27B at 4.38 ms against its row's 2.83, is the laptop's spread:
    main's own 27B gave 4.95 ms in run 1 below. The 27B is a dense model, which the change does not touch.

    | Model | Run 1 main | Run 2 branch | Run 3 branch | Run 4 main | tg32 main / branch (tok/s) |
    |---|---:|---:|---:|---:|---|
    | 27B | 3.52 + 1.43 | 3.39 + 1.37 | 2.15 + 1.04 | 2.86 + 1.27 | 5.31, 5.09 / 5.05, 4.91 |
    | Qwen4 | 5.65 + 1.84 | 4.77 + 1.66 | 2.51 + 1.10 | 2.30 + 1.04 | 11.27, 12.04 / 12.00, 11.98 |
    | 35B | 1.53 + 0.60 | 1.57 + 0.63 | 1.57 + 0.66 | 1.51 + 0.65 | 21.30, 21.43 / 21.26, 21.27 |

  - **Inkling's host time**, the model that runs `plan_experts` most (its loop runs layers 6-17 three times a token). A B B A twice,
    the same settings, µs a token:

    | Build | Runs | Mean | Lowest |
    |---|---|---:|---:|
    | main | 5,130 / 6,810 / 7,790 / 6,490 | 6,555 | 5,130 |
    | branch | 5,800 / 6,730 / 7,760 / 6,350 | 6,660 | 5,800 |

    The means differ by 1.6 %, inside the 5.1-7.8 ms spread of either build.
  - **The budget's host time** is now the lowest of three runs, in the test (`-HostRuns 3`) and in the rows, the
    Researcher's decision. Re-measured on main 94b165ef, µs a token:

    | Model | Three runs | New row | Old row (the higher of two) |
    |---|---|---:|---:|
    | 4B | 1,440 / 3,570 / 2,700 | 1,440 | 1,680 |
    | 9B | 1,810 / 2,310 / 2,620 | 1,810 | 1,720 |
    | 27B | 4,010 / 4,260 / 4,670 | 4,010 | 2,830 |
    | 35B | 2,200 / 3,090 / 2,940 | 2,200 | 1,900 |
    | Inkling | 5,830 / 6,860 / 5,950 | 5,830 | 4,700 |
    | Qwen4 | 3,520 / 6,640 / 4,180 | 3,520 | 2,970 |

    Most rows rose: the laptop runs slower today than when the old rows were measured, on main's own build.
  - **Speed:** not measured at `--bench-pp 4096 --n 256`, because everything is bit for bit.

- **2026-12-05, Phase 2's item 2 (Qwen4 as the pilot): the GEMV, tile and f32 strategies** (`zero/gemm/strategies/`
  `gemv.h`, `tile.h`, `f32.h`; the GEMV / tile switches and rules moved from `zero/xe2/engine_xe2.h`; the head a fact
  of the plan). Meant to change nothing in speed or results.
  - **Setup:** the laptop (125H, driver 32.0.101.9175), on main 668b1e26. The baseline is step 0's golden. "Off" and
    "on" mean `ARC_GEMM_SHARED` unset and `=1`.
  - **Logits:** bit for bit, off and on, 27 runs each:
    - the six models' base and short prompts;
    - mtp (the 2-8-row GEMVs), slots, tp2;
    - the four tp2 rows the baseline lacks (4B, 9B, 27B, 35B) equal main's own run.
  - **Check mode** (`ARC_GEMM_SHARED=1 ARC_GEMM_PLAN=1`, Qwen4): no product outside the layer, no plan missing from the
    catalog. The f32 products plan as gemv_bf16 (1 x 1 for one token, 4 x 4 for a chunk) or hc_gemm_f32's tiles.
  - **gemm_check** (Qwen4): 1,260 cases ok, 0 not ok.
  - **Launches:** every row equal.
  - **Activation bytes:** equal for five models. Qwen4's rose because its f32 / BF16 products are counted now: the
    PLE key / value, the f32 router, `gemm_ab` and the HC mixers' `hc_gemm_f32`. The bytes are those products'
    f32 inputs and outputs. The kernels and their traffic are as before.

    | Qwen4 35B-A3B | Before (int8 products only) | After (+ the f32 products) |
    |---|---:|---:|
    | A token | 8,411,648 | 9,093,632 |
    | A 512 chunk | 4,767,769,088 | 7,887,806,976 |

  - **Host time a token** (Qwen4, `ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 32`, A B B A), appending + arguments:

    | Run | Build | Host (ms a token) | tg32 (tok/s) |
    |---|---|---:|---:|
    | 1 | main | 2.34 + 1.02 | 11.91 |
    | 2 | branch | 2.10 + 0.99 | 12.26 |
    | 3 | branch | 2.50 + 1.10 | 12.15 |
    | 4 | main | 2.12 + 0.87 | 12.11 |

    The difference is noise.

- **2026-12-05, Phase 2's last part of item 1: the activation-bytes and host-time budgets** (`zero/gemm/gemm_op.h`
  `act_bytes`; `zero/engine.h` `matmul1`; `zero/runz.cpp`; `tests/test_launch_budget.ps1`, `tests/launch_budget.txt`).
  Meant to change nothing: the count is only summed with `ARC_LAUNCH_STATS=1`.
  - **Setup:** the laptop (125H, driver 32.0.101.9175), on main c5354a22. The baseline is step 0's golden. "Off" and
    "on" mean `ARC_GEMM_SHARED` unset and `=1`.
  - **Logits:** bit for bit, off and on, 12 runs each (the six models' base and short prompts).
  - **Launches:** every row equal, off and on.
  - **The new rows** (`ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 32`; the bytes equal off and on; host µs the higher
    of the two runs):

    | Model | Activation bytes a token | Activation bytes a 512 chunk | Host µs a token (off / on) |
    |---|---:|---:|---:|
    | Qwen3.5 4B | 7,119,680 | 3,740,218,176 | 1,680 / 1,640 |
    | Qwen3.5 9B | 9,081,344 | 4,945,033,728 | 1,580 / 1,720 |
    | Qwen3.8 27B | 22,700,544 | 17,458,740,864 | 2,700 / 2,830 |
    | Qwen3.6 35B-A3B | 4,492,544 | 1,989,357,824 | 1,770 / 1,900 |
    | Inkling 2 Mini | 3,977,216 | 1,763,462,944 | 4,700 / 4,310 |
    | Qwen4 35B-A3B | 8,411,648 | 4,767,769,088 | 2,970 / 2,950 |

- **2026-12-05, Phase 2's third part, Qwen4 as the pilot: each GPU kind's entry of defaults**
  (`zero/gemm/kind_defaults.h` `kind_entry` / `defaults_for`; `zero/gemm/layer.h` `gemm_defaults`, `plan_tile`;
  `zero/xe2/engine_xe2.h` `xe2_grf128`, `xe2_gemv_pf_kind`, `xe2_gemv_threads`, `xe2_gemv_rows`). Meant to change
  nothing.
  - **Setup:** the laptop (125H, driver 32.0.101.9175), on main 5eb2ca54. The baseline is step 0's golden. "Off" and
    "on" mean `ARC_GEMM_SHARED` unset and `=1`.
  - **The entries against the rules they replaced** (`tests/test_gemm_params.cpp`, on any PC): every kind, DPAS on
    and off, 29 switch settings: 8,352 cases, all equal.
  - **Logits:** bit for bit, off and on:
    - Qwen4 base 9022F2FA10582843, short 0718BB0210A1001A, mtp A6DCD027346E9F12, slots ok, tp2 9E9D1D2453D9AA40;
    - the 4B, 9B, 27B, 35B and Inkling 2 Mini, base and short: equal to their rows.
  - **Launches:** the launch budget 12 / 12 ok, off and on.
  - **One test-only case differs:** `ARC_NO_SG8=1` on an Alchemist card no longer takes the B-series' GEMV rules and
    register file (no card measured that way; the kind is the hardware).
  - **Speed:** not claimed; no kernel or default changed on any real GPU. **VRAM / RAM:** none.

- **2026-12-05, replay's lists by segment shape** (`zero/replay.h`; `zero/engine.h` `replay_key` removed). Meant to
  change no result: the same kernels with the same arguments in the same order.
  - **Setup:** the laptop (125H, driver 32.0.101.9175), `ARC_REPLAY=1 ARC_REPLAY_FORCE=1` (its device reports no
    kernel-argument bit) against `ARC_REPLAY=0`; "old" is the replay as on main (043d9dc6's build), one recording a step.
  - **Logits,** `runz --dump-logits`, a two-sentence prompt and 128 generated tokens, bit for bit on every model; the exit
    line's steps replayed whole / steps with a list recorded (lists):

    | Model | Replay on against off | Steps | Nothing fell back |
    |---|---|---|---|
    | Qwen4 35B-A3B UD-IQ4_XS | bit for bit | 124 / 5 (73 lists) | yes |
    | Qwen4, `ARC_QSA_TOPK=64` | bit for bit | 122 / 7 (93 lists) | yes |
    | Inkling 2 Mini UD-IQ4_XS | bit for bit | 127 / 2 (3) | yes |
    | Inkling 2 Mini Q4_K_M (bartowski) | bit for bit | 127 / 2 (3) | yes |
    | Qwen3.5 4B | bit for bit | 127 / 2 (3) | yes |
    | Qwen3.8 27B (MTP file) | bit for bit | 127 / 2 (3) | yes |
    | Qwen3.6 35B-A3B | bit for bit | 127 / 2 (3) | yes |

    Flash Next was not run: its file (78 GB) does not fit on the laptop's disk next to the others.
  - **At depth,** `--bench-pp 4096 --n 256`, `ARC_LAUNCH_STATS=1` (the laptop's speed is not the point: replay is off
    by default on iGPUs):

    | | Off | Old | New |
    |---|---:|---:|---:|
    | Qwen4: tg median step, ms | 89.1 | 86.7 | 86.4 |
    | Qwen4: host waits a token | 41.0 | 81.7 | 41.0 |
    | Qwen4: host appending / setting arguments a token, ms | 2.23 / 0.95 | 0.77 / 0.79 | 0.09 / 0.90 |
    | Qwen4: steps replayed / recorded / fell back | | 254 / 3 / 0 | 254 / 3 (92 lists) / 0 |
    | 27B: tg median step, ms (A B B A: old, new, new, old) | 191.1 | 196.5, 207.9 | 206.9, 211.0 |
    | 27B: host appending / setting arguments a token, ms | 1.87 / 0.92 | 0.16-0.17 / 0.80-0.82 | 0.05 / 0.79-0.80 |

    The old replay's 40.7 extra waits a token were its wait before each segment's update ("replay: the segment's last
    run"); the new one queries the event instead and found every list done. The 27B is one segment of 837 kernels:
    its runs moved by up to 11 ms between two runs of the same build (old 196.5 and 207.9), and the host's share is
    the same or lower, so the laptop cannot tell old from new there. Qwen4 at 32K (`--bench-pp 32768 --n 64`): off
    103.0 ms, new 101.0 ms a step, 62 steps replayed whole, 3 recorded, nothing fell back.
  - **Speed on the B-series:** not measured; asked of the B60 / B580 owners (#121, #123), the default unchanged.
  - **Memory:** lists of the shapes seen (Qwen4 92, the dense models 3), each a few KB; a second list of a shape only
    when its first is still running (none on the laptop).

- **2026-12-05, Phase 2's second part, Qwen4 as the pilot: the routes' parameters are in the plan**
  (`zero/gemm/gemm_op.h` `GemvParams` / `GemvMtParams` / `TileParams`; `zero/gemm/layer.h` `plan_gemv`,
  `plan_gemv_mt`, `plan_tile`; `zero/engine.h` `mm_host_cpu`, `mm_gemv`, `mm_gemv_mt`, `mm_tile`;
  `zero/xe2/engine_hostcpu.h` `host_cpu_takes`). Meant to change nothing.
  - **Setup:** the laptop (125H, driver 32.0.101.9175), on main 86f60447. The baseline is step 0's golden.
    "Off" and "on" mean `ARC_GEMM_SHARED` unset and `=1`.
  - **Logits:** bit for bit, off and on:
    - Qwen4 base 9022F2FA10582843, short 0718BB0210A1001A, mtp A6DCD027346E9F12, slots ok, tp2 9E9D1D2453D9AA40;
    - the 4B, 9B, 27B, 35B and Inkling 2 Mini, base and short: equal to their rows.
  - **The CPU share** (`ARC_HOST_CPU=1`, `ARC_HOST_WEIGHTS_GB=1`, the 4B): the same logits as main
    (5B0091E489ED8C8D). The plan now names the CPU's products as a route of their own, so the GEMV's register
    rows are no longer worked out for them.
  - **Launches:** the `ARC_GEMM_PLAN=1` lists equal main's (Qwen4, 27B); the launch budget 12 / 12 ok, off and on.
  - **gemm_check --quick** on Qwen4's file: 1,260 ok, 0 failed, as before.
  - **Per-call cost:** the register-file option strings are worked out once per engine, not per product.
  - **Speed:** not claimed; nothing in a kernel changed. **VRAM / RAM:** none.

- **2026-12-04, Phase 2's first part, Qwen4 as the pilot: the planner, the catalogs' selectors, the layer's coverage
  check** (`zero/gemm/layer.h` `plan_dense`, `gemm_check_plan`, `gemm_note_outside`; `zero/gemm/catalog.h`;
  `zero/engine.h` `matmul1` split into `mm_gemv` / `mm_gemv_mt` / `mm_tile`). Meant to change nothing.
  - **Setup:** the laptop (125H, driver 32.0.101.9175). The baseline is step 0's golden (483135d0, plus its tp2
    row). Main is 7081c443. "Off" and "on" mean `ARC_GEMM_SHARED` unset and `=1`.
  - **Logits:** bit for bit, off and on:
    - Qwen4 base 9022F2FA10582843, short 0718BB0210A1001A, mtp A6DCD027346E9F12, slots ok, tp2 9E9D1D2453D9AA40;
    - the 4B, 9B, 27B, 35B and Inkling 2 Mini, base and short: equal to their rows.
  - **Launches:**
    - every launch `ARC_GEMM_PLAN=1` lists (kernel, options, grid, local size), for `runz --bench-pp 512 --n 8`
      with the warm-up forced: the same on main, off and on (Qwen4 206 distinct launches, the router's and PLE's
      included; 27B 618);
    - the launch budget: 12 / 12 ok, off and on.
  - **gemm_check --quick** on Qwen4's file: 1,385 rows, 1,260 ok and 0 failed, equal off and on.
  - **Coverage:** with the layer on, Qwen4 has no product kernel outside the layer, and no plan without a catalog
    entry, in prompt and generation.
  - **The checks' cost (a commit on top):** the catalog lookup and the coverage check now run only with
    `ARC_GEMM_PLAN=1` too, so with the plan log off the layer on adds no per-launch or per-product check. Qwen4's
    golden base / short / mtp equal step 0's, off and on; in the check mode the coverage run still reports (47 plan
    lines, 0 outside, 0 misses), and with the layer on and no plan log it prints none.
  - **Speed:** A = main, B = the branch with the layer off, A B B A, each run through gpu_guard:

    | | A | B | B | A |
    |---|---:|---:|---:|---:|
    | 27B pp4096 (best of 3), tok/s | 138.2 | 131.9 | 132.3 | 131.1 |
    | 27B pp512 (best of 3), tok/s | 106.4 | 105.0 | 109.5 | 109.1 |
    | Qwen4 pp512 (best of 3), tok/s | 155.1 | 155.5 | 155.8 | 156.4 |
    | Qwen4 tg64, median step ms | 82.0 | 79.5 | 79.9 | 79.7 |

    The 27B's generation, median step in ms:
    - `--bench-pp 512 --n 128`, A B B A: 208.0 / 209.3 / 216.9 / 208.5;
    - `--bench-pp 128 --n 128`, A B B A B A A B: A 208.0, 205.6, 197.9, 198.5 (mean 202.5), B 207.4, 209.4, 202.6,
      202.6 (mean 205.5).

    The branch reads 1-2 % slower there, while Qwen4's generation reads 2 % faster. Within one set the laptop drifted
    by 5 % (208 -> 198 ms), and the host work added per GEMM is a compare and a switch, so no cost is claimed either
    way. A B-series card's A B B A, where the host's share of a step is larger, decides it.
  - **VRAM / RAM:** none.
  - **Also:**
    - `tests/gemm_golden.ps1 -Set NAME=VALUE`;
    - `docs/routes.md` regenerated (main's lacked five kernels);
    - `zero/gemm/catalog.h.n` deleted.

- **2026-12-04, a replay key of their own for QSA's pooling steps** (`zero/engine.h` `replay_key`; `zero/replay.h`
  `ARC_REPLAY_WHY`; runz's first-step note).
  - **Setup:** the laptop (125H, driver 32.0.101.9175), Qwen4-35B-A3B UD-IQ4_XS, `ARC_REPLAY=1 ARC_REPLAY_FORCE=1`
    (replay is off by default on the iGPU), with a 22-token prompt and 64 generated tokens.

    | | before | after |
    |---|---|---|
    | `--bench-pp 512 --n 32` | 15 replayed, 9 recorded, 9 fell back (the B580 the same, #123) | - |
    | 64 tokens, the default top-k | - | 61 replayed, 3 recorded, **1 fell back** |
    | 64 tokens, `ARC_QSA_TOPK=64` (past the dense range) | - | 59 replayed, 5 recorded, **1 fell back** |

  - **Why it fell back:** `ARC_REPLAY_WHY=1` gave "`qsa_pool` where `qsa_tail` was recorded" (and the reverse) on
    every fallback.
  - **The one fallback left:** the first replayed step after the prompt, "a launch more than the 1 recorded in the
    segment: `hc_up1`" (the first step's cuts differ). A note for Phase 2's submission layer.
  - **Results:** the logits of every step are bit-identical to `ARC_REPLAY=0` at both top-k settings.
  - **Speed:** not measured. Replay is off by default on the iGPU, and its gain on a B-series card is for owners to
    measure.

- **2026-12-04, Qwen4-35B-A3B's image encoder reserve** (`tools/server_catalog.h` `encoder_reserve`: `qwen4exp`
  counted).
  - **Setup:** the laptop (125H, 32 GB, driver 32.0.101.9175), serverz with `--ctx 8192 --mmproj mmproj-BF16.gguf
    --fast`, `ARC_QSA_TOPK=64`, `ARC_CHECK_ROUTES=1`. A saved text conversation is continued, then a saved image
    conversation (1,364 tokens) is switched in and continued.
  - **Memory:** the change takes RAM and GPU room from the expert cache, only when an image projector is loaded.

    | | before | after |
    |---|---:|---|
    | expert cache | 13.97 GiB (8,733 slots, 83 %) | 12.73 GiB (7,954 slots, 76 %) |
    | GPU shared in use before the image | 20.16 GiB of a 21.18 GiB budget | 18.90 GiB |
    | free RAM before the image | 2.12 GiB | 3.46 GiB |
    | the text continuation's generation, check on | 2.18 tok/s | **12.07 tok/s** |
    | generation hits | 99.7 % (main, without the check) | 97.5 % |
    | the image continuation | hung `moe_gateup_q` (first run, 16:14); 2.83 tok/s on a first image request | **11.81 tok/s**, answered |

  - **Results:** the text answer is the same as main's byte for byte. runz and the golden don't use the reserve.
  - **The engine's own state was ruled out first:** vision_testz with `ARC_VIS_STATE` saved an image conversation and
    loaded it in a fresh process (293 and 1,318 positions, `--ctx` 8192, with and without the check). The logits
    were the same bit for bit, with no hang.

- **2026-12-04, QSA's indexer at the image rows' M-RoPE positions** (`zero/kernels/ops_flashnext.cl`
  `qsa_norm_rope` / `qsa_pool` / `qsa_tail` / `qsa_q`, `zero/engine_qwen.h` `qsa_seq`, `zero/engine_stream.h` the
  tail page). Qwen4 and Flash Next.
  - **The fix:** the indexer's keys, pooled keys and queries now rotate with the main attention's (t, h, w)
    sections instead of the token index.
  - **The saved state:** a block's first member's position offsets are kept in 16 bytes after the tail keys. Older
    state holds zeros there, which read as text positions.
  - **Setup:** the laptop (125H, driver 32.0.101.9175), Qwen4-35B-A3B UD-IQ4_XS.
  - **The image prompt, measured against the f32 reference:** part 2's picture and prompt (260 image rows), 32
    forced steps, with the indexer forced to choose (`ARC_QSA_TOPK=64` / `REF_TOPK=64`), standing in for prompts past
    2,048 positions:

    | | KL mean | KL max | same top token |
    |---|---:|---:|---:|
    | before (9897063a) | 0.01285 | 0.07914 | 31 / 32 |
    | after | **0.00728** | **0.05125** | **32 / 32** |

  - **Text, unchanged bit for bit:** golden equals main's.
    - Qwen4 base / short / mtp / slots: 9022F2FA10582843, 0718BB0210A1001A, A6DCD027346E9F12, OK.
    - The 4B, 27B and 35B rows (base / short / mtp): all equal.
  - **State checks on Qwen4, at the forced top-64 and at the default:** bit-identical.
    - `--slots-check`, with and without `--mtp`;
    - `--snap-test`, the device and host snapshots.
  - **More golden rows, against main's runs:** all equal main's.
    - The 35B with its DFlash2 drafter (D2C88781C7E33EA5): `dfl_norm_rope` calls the changed helper with `(t, t, t)`
      and no sections.
    - Qwen4 split over 2 GPUs (`ARC_TP_SIM`, 9E9D1D2453D9AA40).
    - `--split layer` refuses Qwen4 on main as on the branch.
  - **serverz, `ARC_QSA_TOPK=64`:**
    - A 1,898-token text conversation saved by main's serverz (`--fast`; precise mode saves none) and continued on
      the branch gives main's 48 tokens with the same log-probs.
    - The image prompt (1,316 tokens) with the MTP block drafting (`--mtp --draft mtp`, 28 of 48 drafts accepted)
      gives plain decoding's 48 tokens. Two plain runs equal each other.
  - **Not checked:** continuing an image conversation saved on main. Main's own serverz lost the GPU on it
    (`moe_gateup_q`, right after the session loaded; 9897063a, before this change), so it waits for that hang's cause.

- **2026-12-04, an iGPU's share on Linux at most the RAM available at load less a floor (#127, second part)**
  (`src/igpu_share.h`, `zero/engine_slots.h` `igpu_share` / `note_ram_available`, `tools/server_catalog.h`
  `device_global_mem`, `tools/server_load.h`; `tests/test_igpu_share.cpp`).
  - **The rule:** the share counts at most the MemAvailable read at the load, less max(2 GiB, RAM/16), rounded down
    to 0.5 GiB. The total-based cap (RAM less max(4 GiB, RAM/8)) stays too.
  - **When it is read:** once per load. The server reads it before each model; runz reads it at the engine's start.
    The catalog's `--ctx auto` plan and the engine count the same figure.
  - **The arithmetic, measured with `tests/test_igpu_share.cpp`** (ALL OK on Windows and in WSL with g++):

    | Machine | RAM | share offered | before | after |
    |---|---:|---:|---:|---:|
    | tof06's 140T, Linux, 22 GiB available | 30.8 GiB | 28.51 GiB | 26.80 GiB (Inkling 434K tokens, GPU lost) | **20.00 GiB** (his working `--ctx 262144` used ~20.2) |
    | the same with ~29 GiB available | 30.8 GiB | 28.51 GiB | 26.80 GiB | 26.80 GiB (the total cap binds) |
    | the 125H, Windows | 31.71 GiB | 18.34 GiB | 18.34 GiB | 18.34 GiB (not counted on Windows) |

    Counted on Windows, 12 GiB free would give the 125H 10.0 GiB. That is why Windows is left out: its plans would
    move with what else is open.
  - **Unchanged on the laptop:** the code path does not run on Windows, so its plans and golden stay the same.
  - **Not measured:** on a Linux iGPU; that waits for tof06's run.

- **2026-12-04, Qwen4-35B-A3B step 0 part 2: vision and the MTP sidecar, references only** (`zero/vision_testz.cpp`,
  `tools/ref_forward.cpp` `REF_POS`, `zero/engine_load.h` `adopt_mtp_file`, `src/gguf.h` `adopt`,
  `zero/expert_store.h` `fp_extra`, `tests/launch_budget.txt`; docs/design-qwen4.md). The laptop (125H, driver
  32.0.101.9175), unsloth's UD-IQ4_XS with its mmproj-BF16 and mtp-Qwen4-35B-A3B-Q8_0.gguf.
  - **Vision against the f32 reference:** a 640x400 picture (three shapes and "INVOICE 4821", 260 image rows),
    "Describe this image in detail.", 32 greedy steps. `ref_forward` takes the GPU encoder's rows (`REF_EMB`) at their
    M-RoPE positions (`REF_POS`). KL mean 0.00091, max 0.0086; the same top token 32 / 32.
  - **Against llama.cpp b12973's mtmd** (the same prompt through a template file, greedy): the texts part at the
    third token, "This image displays" against our "This image is". The reference gives "is" 0.825 and "displays"
    0.028 (ours: 0.822 / 0.029). Qwen3.6-35B (the same encoder shape) and Qwen3.5-4B on the same picture agree with
    llama.cpp for 13 and 7 tokens, up to near-ties.
  - **The MTP sidecar** (`--mtp-model`, in place of the file's own blk.40), 256 tokens:

    | Prompt | in-file block (Q5_K): accepted, tokens a pass | sidecar (Q8_0) |
    |---|---|---|
    | chat (three paragraphs) | 107 / 225 (47.6 %), 2.01 | 106 / 222 (47.7 %), 1.99 |
    | code (C++) | 156 / 262 (59.5 %), 2.56 | 157 / 256 (61.3 %), 2.61 |

    All four give plain decoding's tokens. Model and buffers 6.51 → 7.24 GiB (the head's experts pinned on the GPU,
    0.80 GiB); an expert file of its own, 17.4 GB, next to the default's 18.0 GB.
  - **Unchanged:** without `--mtp-model` Qwen4's golden base / short / mtp / slots equal part 1's (9022F2FA10582843,
    0718BB0210A1001A, A6DCD027346E9F12, OK). `ref_forward` on text: every position's log-probs equal the base
    build's, byte for byte. Launch budget: Qwen4's row added, 892 a token (floor 403) and 1,688 a 512-row chunk,
    measured on step 0's path.

- **2026-12-04, Qwen4-35B-A3B on Flash Next's path: step 0, the reference only** (`src/gguf.h` `split_fused`,
  `zero/engine_setup.h` `hp.qwen4`, `zero/kernels/ops_flashnext.cl` `hc_up1`, `zero/engine_stream.h` the F32 router,
  `src/tokenizer.h`, `src/chat.h` `render_qwen4`, `tools/server_catalog.h`; docs/design-qwen4.md). Measured on the laptop
  (125H, driver 32.0.101.9175), unsloth's UD-IQ4_XS (2 parts, 32.0 GB).
  - **Accuracy** (`bench/kl_options.ps1`, 480 USAGE.md tokens, the same table in PowerShell 5.1 and 7):

    | Option | Against | KL mean | KL max | Same top token | Without near-ties |
    |---|---|---|---|---|---|
    | default, precise, sparse (64-key cut) | sparse reference | 0.01325 | 1.121 | 466 / 480 | 454 / 460 |
    | `ARC_QSA=0` (full attention) | full reference | 0.00536 | 0.124 | 469 / 480 | 456 / 464 |
    | `ARC_FN_PRECISE=0` (fast) | sparse reference | 0.03237 | 0.952 | 449 / 480 | 440 / 460 |
    | `ARC_FN_PRECISE=0`, `ARC_QSA=0` | full reference | 0.02708 | 2.633 | 449 / 480 | 442 / 464 |

    Flash Next's precise mode, for scale: 0.0209 at the same 64-key cut, 0.00334 with full attention. `--mtp` and
    `ARC_MTP_VOCAB=32768` give the same text (its MTP block is in the file).
  - **Against llama.cpp b12973** (Vulkan, `--cpu-moe`): the tokenizer identical on four texts (263, 8,713, 6,656 and
    34 tokens: mixed scripts and chat tokens, USAGE.md, C++). Greedy text, 96 tokens of a chat prompt: the first 48
    identical; at the 49th the f32 reference gives ours 0.5177 and llama.cpp's 0.4532.
  - **Bit for bit elsewhere:** `hc_up1` old against new (`bench/hc_up1_check.cpp`) at Flash Next's shapes, 18 forms
    identical; ocloc 26.40 and the driver's compiler, bmg-g21 / g31, lnl-m, ptl-h, 128 / 256 registers: 192 builds,
    0 spill messages. Golden base / short / mtp of the 4B, 9B, 27B and 35B and Inkling's base / short equal main's
    (14 rows); Qwen4's own: base 9022F2FA10582843, short 0718BB0210A1001A, mtp A6DCD027346E9F12, slots OK. Launch budget
    0 over, 0 under.
  - **Speed** (one run each, not A B B A): 96 tokens at 7.37 tok/s precise (the run after writing the expert file),
    12.83 fast; load 17 s with the expert file written, 277 s the first time (18.0 GB, once).
  - **Memory:** model and buffers 6.03 GiB precise (the HC rows in f32, not exact in BF16), 5.80 GiB fast; the expert
    cache takes the rest of the 19.9 GiB share (83-85 % of the experts). Other models: none.

- **2026-12-04, `ARC_ATTN_FX_QRE=1`: `attn_fx -DFX_QRE` as a switch, off by default**
  - **What changed:** the 2026-12-02 test form (until now only through `ARC_ATTN_FX_DEFS`) gets its own switch
    (`zero/xe2/engine_xe2.h` `attnfx_defs`), with its default per GPU kind in `xe2_fx_qre`, off everywhere for now.
    The query's 32-dim slices are read from L1 in each span's score loop instead of held in 32 registers: the same
    bytes into the same DPAS.
  - **Spills, scratch messages** (`tools/kernel_isa.ps1`, counting Xe2's LSC scratch since `fix/kernel-isa-lsc`):

    | Form | Compiler | bmg-g21 | bmg-g31 | ptl-h |
    |---|---|---|---|---|
    | HD 256 (16 x 2 or 32 x 1), default | driver 32.0.101.9175 (`-DriverIgc`) | 158 | 158 | 165 |
    | HD 256, default | Windows oneAPI ocloc 26.24 | 167 | 167 | 170 |
    | HD 256, default | Linux ocloc 26.40 | 0 | 0 | 0 |
    | HD 256, `FX_QRE` | all three | 0 | 0 | 0 |
    | HD 128, either form | both Windows compilers | 0 | 0 | 0 |

    - That matches the reports: 2,176 bytes on a Windows Pro B70 (#98), 2,496 on gee456's B390 (driver 9175, #1),
      0 on Linux (#117).
    - Instructions, HD 256 with the driver's compiler: 3,584 → 2,985 on bmg, 3,608 → 2,860 on ptl-h.
  - **Answers:**
    - The laptop's golden base / short of the 4B, 9B and 27B equal main's. The laptop has no 16-lane XMX, so it never
      builds `attn_fx`, and `ARC_ATTN_FX_QRE=1` leaves its logits as they were.
    - On the owners' cards the start-up check compares the form with `attn_q8` before it is used.
  - **Speed:** not measured. It needs a B60 / B70 A B B A on Windows: the 27B at 4K and 16K, `ARC_ATTN_FX_QRE=0` / `1`,
    with `--prof` for `attn_fx`'s time. An earlier form that read q again each span cost a B70 4K attention 64 → 96 ms
    (before the spill was known).
  - **Memory:** none.

- **2026-12-04, the fused H8 norms in form 2 on the 8-lane kinds, `h8r_weights` value by value**
  - **What changed:**
    - `zero/xe2/engine_xe2.h` `xe2_h8n_form2`: the fused norms get `-DH8N_FORM=2` for blocks of 1,024 on GPUs with
      8-lane sub-groups. That adds Alchemist and the 140T; Xe-LPG already had it.
    - `zero/kernels/rot.cl` `-DROT_BYVAL`, set for `h8r_weights` only: each value's 4 lane stages run one after the
      other instead of each stage over all values. A value's stages read only that value's lanes, so the results are
      the same.
    - Form 2 writes the rotated floats into the row's local block and reads them back. The same rotation and amax, so
      the same words and scale.
  - **Spills, ocloc 26.40 under WSL.** Scratch messages; main → branch.

    | Kernel, form | dg2-g10 | arl-h | mtl-h | lnl-m | bmg-g21 |
    |---|---|---|---|---|---|
    | `rmsnorm_h8r`, form 0 (main's default off Xe-LPG) | 37 | 41 | 45 | 0 | 0 |
    | `gated_norm_h8r`, form 0 | 40 | 50 | 47 | 0 | 0 |
    | `attn_gate_h8r`, form 0, packed | 40 | 44 | 47 | 0 | 0 |
    | all three, form 2 (now the default on dg2, arl-h, mtl-h) | 0 | 0 | 0 | 0 | 0 |
    | `h8r_weights` SRC 100, packed, main → branch | 8 → 0 | 8 → 0 | 0 | 0 | 0 |

    - Blocks of 1,024, `H8N_K` 6,144, plain and packed order. The norms' spill sizes the owners reported were
      1.3-1.5 KB (Alchemist, the 140T; #117, #99).
    - `h8r_weights`: 128 bytes reported on Alchemist (#99). On arl-h, main's compiler also noted "spilled around 24" for
      SRC 101; the branch has no such note.
    - Every other `rot.cl` user is unchanged on all five families: `h8r_colmax`, `h8r_act` (plain, `-DH8F`, `-DQ2`,
      packed), `h8r_decode`, and form 0 at HB 512.
    - Instructions, form 0 → 2: `rmsnorm_h8r` packed 1,720 → 2,268 on dg2-g10 (+32 %), 1,634 → 2,011 on bmg-g21
      (+23 %). That is why the 16-lane kinds keep form 0.
  - **A first try was dropped.** Value-by-value lane stages for every kernel moved `h8r_act -DH8F` from 0 to 14
    scratch messages on dg2-g10 and arl-h, and `attn_gate_h8r` plain form 0 from 0 to 21-28.
  - **Answers, laptop:** the golden base / short / fusion of the 4B, 9B and 27B equal main's (27 runs, 0 not ok). The
    9B's base logits are 5E65E3BD605C2168 with `ARC_H8N_FORM` unset, `0`, `1` and `2`.
  - **The laptop's driver (9175), `runz --spill-scan`:** the 4B 0 of 62 kernel forms spill, the 9B 0 of 57, with every
    `h8r_weights` form built with `-DROT_BYVAL`. `test_launch_budget`: 5 models, 0 over, 0 under.
  - **Speed:**
    - The laptop's 9B (HB 1,024, form 2 since 2026-12-02): a 4K prompt, A B B A with `--prof`, the norm + `h8_act`
      367-369 ms in form 0 against 358-362 in form 2. That is the 2026-12-02 measurement.
    - Alchemist and the 140T: not measured. The owners' kits on the next release will show it.
  - **Memory:** no change (form 2 uses the row's local block, already allocated).

- **2026-12-04, the RAM tier as the GPU cache's complement made the default (`ARC_XTIER_COMP`, #133)**
  (`zero/engine_stream.h`; the user). Measured by three owners on 2026.12.03.03, `ARC_XTIER_COMP=1` against the old
  tier, the same answers both ways:

  | Card, model, run | Old tier (now `ARC_XTIER_COMP=0`) | Complement (now the default) |
  |---|---|---|
  | B580 12 GB, Windows, 35B-A3B Q3_K_M, 35 recorded requests (StealthDrifter) | SSD 815 GB, generation median 23.5 tok/s, ensure 0.535 ms a wait | SSD 215 GB (automatic 5.7 GiB tier) / 21.9 GB (`--expert-ram-gb 7.5`), 41.0 / 45.0 tok/s, 0.069 / 0.011 ms |
  | B580, Windows, Inkling 2 Mini Q4_K_M, 1,484-token prompt + 268, A B B A (menaechus) | 6.19 tok/s, first token 12.9 s, SSD 62.3 GB | 12.23 tok/s, 10.7 s, 20.7 GB; golden hash equal |
  | Pro B70, Linux, Inkling Q4_K, ARC_GPU_MEM_GB=18 ARC_XRAM_GB=4, six requests (hb12za45b-collab) | SSD 196.5 GB, reads 22.0 s | 132.3 GB, 13.3 s; the same text |

  Memory: the same (the tier's size is unchanged; it holds other experts). iGPUs have no tier: the laptop's logits
  are the same bit for bit (below).

- **2026-12-04, the expert cache never loses its slots (#134)** (`zero/xcache.h`: `unlink` leaves a slot that is not on
  the list alone; `relink` puts back the slots that fell off it when `ensure()` finds no free one, with one line).
  The laptop, Flash Next IQ3_S, `ARC_XCACHE_GB=1.45` (546 slots in one pool, 512 experts a layer), README.md as the
  prompt, `--chunk 2048 --n 8 --dump-logits`: main, the branch, and the branch with its list emptied at layer 5 on
  purpose (a temporary build, not committed) all wrote the same logits, SHA-256 B4C5DAAC... (8,939,520 bytes). The
  emptied list, which made main stop with "no free slot", gave "516 slots were out of the list ... put back" and went
  on. `--bench-pp 16384 --chunk 8192` at 546 slots finished on main too (60.2-63.9 tok/s): the B580's own path is not
  reproduced here. Speed and memory: the same (the walk is the same; the repair runs only when it would have failed).

- **2026-12-04, an integrated GPU's plans keep RAM for the system (#127)** (`zero/engine_slots.h` `igpu_share`,
  `tools/server_catalog.h`).
  - Before: an iGPU's plans counted the whole share the driver offers less 0.5 GiB. On Linux that is nearly all
    the RAM: tof06's Arc 140T (31 GB, a 28.51-GiB share), Inkling `--ctx auto` 487,424 tokens, 0.00 GiB left, GPU
    lost at the first prompt (ENOMEM). After: the share counts at most the RAM less max(4 GiB, 1/8 of it); on the
    140T about 1.5 GiB less for the context (Inkling ~440K tokens at 32.2 MiB per 1K, to confirm on that card).
  - Memory: the plans use up to that much less GPU memory on a Linux iGPU; nothing else changes. Windows' share is
    about half the RAM, so the cap does not bind: the 125H (31.71 GiB of RAM, 18.34-GiB share, cap 27.71 GiB) keeps
    every plan (checked: runz on the 4B prints no cap line, so `device_mem()` and every plan built on it are as
    before). Discrete cards: untouched. Not run on a Linux iGPU here: the 140T's new context is to confirm there.

- **2026-12-03, the RAM tier as the GPU cache's complement (`ARC_XTIER_COMP=1`, opt-in, #133)**
  (`zero/expert_store.h` the complement's records, `zero/xcache.h` demote / settle, `zero/engine_stream.h`;
  `bench/xtrace_sim.cpp --tier`).
  - Before: the tier kept what the SSD read while it had room, most of it experts the GPU's cache held too. After:
    an expert the cache drops is copied into the tier on the GPU's list that overwrites its slot, one the cache takes
    from the tier leaves it (its record reused), and the SSD's reads stay out. A full tier evicts the expert it took
    in longest ago for the new one (an exclusive two-level LRU); `ARC_XRAM_FILL=1` is ignored with the switch.
  - Simulated (`bench/xtrace_sim --tier`, `--cache` to size the cache) on a laptop trace: the 35B-A3B UD-IQ4_XS,
    9,000 bytes of `docs/architecture.md` and 196 generated tokens, 10,496 experts. SSD reads in all / in the second
    half of the generation / re-reads (experts read or cached before; the rest are first touches):

    | Cache + tier (of the experts) | Old | Complement, no eviction | Complement + eviction (this change) |
    |---|---|---|---|
    | 50 % + 50 % (the owner's case) | 8,146 / 676 / 972 | 7,174 / 177 / 0 | 7,174 / 177 / 0 |
    | 20 % (the trace's 3 GiB) + 80 % | 8,691 / 645 / 1,517 | 7,174 / 177 / 0 | 7,174 / 177 / 0 |
    | 50 % + 30 % | 9,399 / 947 / 2,225 | 7,623 / 390 / 449 | 7,727 / 354 / 553 |
    | 20 % + 50 % | 14,379 / 4,680 / 7,205 | 11,696 / 3,287 / 4,522 | 8,727 / 418 / 1,553 |

    With cache and tier holding every expert, the complement re-reads nothing: its 177 late reads are experts the
    trace touches for the first time. Without eviction, a tier short of the rest filled once and kept it.
  - The engine on the laptop, with the tier forced on the iGPU for this test only (a temporary build, not committed:
    an iGPU never takes a tier): the 35B, a 3 GiB cache and a 2 GiB tier, the same 64-token run. Old tier: 597 records
    from it, 21.45 GB from the SSD; complement: 2,028 from it, 19.34 GB (-9.8 %; 12,035 demoted, 8,555 evicted, 743 not
    kept), the same counts in two runs. Logits of no tier, the old tier and the complement equal bit for bit.
  - Without the switch nothing changes: main, the branch and the branch with `ARC_XTIER_COMP=1` on the iGPU (no
    tier) give equal logits and expert counts (80.5 % hit, 22.34 GB read). Memory: no more than before (the tier's
    cap unchanged; records reused, not added). The owner's B580 run decides the default.

- **2026-12-03, step 5 of the step-waits design: the server's logits compacted on the GPU for its sampler**
  (`zero/kernels/ops.cl` `lg_max` / `lg_hist` / `lg_compact`, `zero/engine_compact.h`, `tools/sampler.h`
  `sample_sparse`, `tools/server_chat.h`; `ARC_LOGITS_FULL=1` reads every row whole; runz `--sample-check`; runz's
  `--bench-pp` generation by the GPU's argmax).
  - The 40 T window measured (`--sample-check`, logits within 24 / 40 nats of the row's maximum, of 248,320):
    - the 4B: median 202,438 / 248,320, p90 244,287 / 248,320;
    - the 27B: 210,308 / all, p90 247,063 / all;
    - Flash Next: 211,122 / all, p90 245,071 / all.

    So the cut comes from top-k (a histogram of quarter-nat buckets), and the host proves each draw exact (rule A:
    the 40 T window above the cut; rule B: the top k + 1 values distinct) or reads the whole row.
  - Answers:
    - the 12 golden hashes = the baselines; Flash Next with a cold small cache = the baselines;
    - `--sample-check`: the GPU's compaction equals the CPU's bit for bit on every row (six compactions a row, NaN
      rows, the penalty mask), and 72 sampler settings (T 0 / 0.6 / 1, top-k 20 / none / 0, four penalty and bias
      sets, two seeds) draw the same tokens as from the full row; after the review, 90 settings (a fifth set:
      `repeat_penalty` 1.1 alone, `repeat_last_n` 64):

      | run | rows | draws | from the compacted row | differ |
      |---|---|---|---|---|
      | the 4B `--mtp` | 93 | 6,696 | 5,208 | 0 |
      | the 27B `--mtp` | 42 | 3,024 | 2,336 | 0 |
      | Flash Next `--dflash` | 25 | 1,800 | 1,400 | 0 |
      | the 4B `--mtp`, 90 settings (after the review) | 93 | 8,370 | 6,510 | 0 |

      The 1,860 full-row draws are all T 1 with top-k 0 ("a NaN or more candidates than read", the reason now printed).
    - The review's fixes (2026-12-03): with a penalty or a draft chain, the tokens gathered are the union of every
      row's window (the generated tokens' last n and the drafts), `repeat_penalty` alone included; `forward()`,
      `verify()` and `dsp_verify()` clear the deferred flag first, so a call that does not compact cannot leave the
      last one's set; a deferred call returns an empty row (`host_rows`), never the stale host buffer;
      `tests/test_sampler` adds the masked-R case (R the maximum over untouched tokens, touched tokens above the cut
      among the candidates): ALL OK, 1,310 / 1,265 drawn from the compacted row, 0 differ. After the fixes: the 12
      golden hashes = the baselines again, and the server (the 4B `--mtp`, nine requests, a `repeat_penalty`-only one
      added) the same text full and compacted, every step sparse but `top_k: 0` at T 1 (95 / 95 on the repeat-only one);

    - `tests/test_sampler` (CPU compactions at six cuts, 2,400 cases with and without penalties): every sparse draw
      equals the full one; dropping the tie check makes it fail (599 differ);
    - the server, eight seeded requests (greedy, penalties, top-k / top-p / min-p, a logit bias, no thinking, tools
      with `tool_choice: none`), `ARC_LOGITS_FULL=1` against the default: the same text on the 4B, the 4B `--mtp` and
      the 27B `--mtp`. Every step was sparse except client `top_k: 0` at T 1, which has no top-k and reads the whole
      row ("a NaN or more candidates than read").
  - Speed:
    - the server, the 4B, ms a token, whole rows -> compacted: plain ~54 -> ~54; with penalties 56.5 -> 54.5; no
      thinking 59.7 -> 54.3; tools 63.8 -> 54.5;
    - `ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 128 --prof-gen`: host waits 1.0 a token on main and the branch;
      tg within the laptop's drift (the 4B 20.59 / 20.62 main, 20.72 / 19.31 branch; the 27B 4.97 / 4.45 main, 4.73 /
      4.37 branch, as the laptop warmed); `ARC_LOGITS_FULL=1` 17.73 (4B) and 4.66 (27B);
    - the B-series to measure after the merge.
  - Memory: VRAM ~128 KB a compacted row (at most 16,384 candidates read; more reads the row) plus a 256-bucket
    histogram, the mask and the extra tokens, allocated at the first compaction. Host none beyond the read rows.
  - Kernels: explicit local size 256; no private memory and no spills on the laptop (`ARC_ZE_KPROPS=1`); no scratch
    messages with the users' ocloc 26.40 (`tools/kernel_isa.sh`) on mtl-h, dg2-g10 and bmg.
    *Checked again 2026-12-04* (the bmg figure was read before `kernel_isa` counted Xe2's spills): `lg_max` /
    `lg_hist` / `lg_compact` 0 spill messages on bmg-g21, bmg-g31, lnl-m and ptl-h, 128 and 256 registers, with ocloc
    26.40 and with the Windows driver's compiler (`kernel_isa.ps1 -DriverIgc`, driver 9175). The claim holds.
  - **The review's second round (2026-12-03): the greedy token from the output head's own launch** (way 7 of the
    design: `zero/kernels/decode.cl` `-DHEAD_AMAX` in `gemv` / `gemv_v`, `zero/engine_compact.h` `head_argmax`).
    runz's `--bench-pp` read its greedy token through `lg_max`, a launch of its own. Now each sub-group of the
    one-token head folds its rows into a 64-bit key (the value's bits ordered as floats, a NaN on top, -0 as +0, the
    row inverted below them) and `atom_max`es it into one of two 8-byte slots, zeroing the other. The host reads 8 bytes.
    - Not with the fused two-pass head (Q2F: Flash Next), a split-K head or a split model: those read as before.
    - Needs `cl_khr_int64_base_atomics` and `cl_khr_int64_extended_atomics` from the device at run time (else
      `lg_max`, one line).
    - A self-check at first use compares the row with `max_element`, then seven synthetic rows (all -inf; negative
      ties in different work-groups; +0 before -0 and the reverse; -inf around one finite value; all equal; positive
      ties 1,024 apart). A mismatch turns it off for the run, with a warning. `--sample-check` prints both.
    - Answers:
      - the 12 golden hashes = the baselines;
      - `--sample-check --n 24`: the head's token equal to `max_element` on 24 of 24 rows on the 4B (plain and
        `--mtp`), the 27B and Inkling 2; Flash Next 24 rows without it (Q2F); the synthetic rows equal;
      - replay forced on the iGPU (`ARC_REPLAY=1 ARC_REPLAY_FORCE=1`): the 4B, the 4B `--mtp` and the 27B `--mtp`
        24 of 24 each, 22 steps replayed and 0 fallen back each. The slot is a plain argument that replay compares and
        updates.
    - Launches a token (test_launch_budget): the 4B / 9B 426, the 27B 837, the 35B 632, each equal to its row.
    - Speed, runz `--bench-pp 512 --n 128`, tg tok/s, three runs each, before -> after (the laptop slows as it warms):
      the 4B 20.08 / 19.11 / 18.08 -> 19.64 / 19.47 / 19.80; the 27B 5.18 / 4.73 / 4.56 -> 5.13 / 4.85 / 4.67.
      Neutral on the iGPU, where a launch is cheap. The B-series to measure.
    - Memory: 16 bytes of VRAM. Kernels: no scratch with ocloc 26.40 on tgllp, mtl-h, dg2-g10 and bmg (`gemv` /
      `gemv_v` +40-64 instructions; `amax_probe`). *Checked again 2026-12-04* with the Xe2 count (`gemv` / `gemv_v`
      `-DHEAD_AMAX`, `amax_probe`): 0 on bmg-g21, bmg-g31, lnl-m and ptl-h, 128 and 256 registers, ocloc 26.40 and the
      Windows driver's compiler (driver 9175). The claim holds.

- **2026-12-03, the prompt chunk's launch count measured alone, and the MoE combine's zeroing folded into it**
  (`zero/runz.cpp` `--bench-pp --prof`; `zero/kernels/moe.cl` `moe_combine`'s `z`, `zero/engine_moe.h`).
  - The measurement: `--bench-pp 512 --n 1 --prof` left the profile on after the prompt, so its table counted the
    generated token's launches too (and timed that token with an event a kernel). Every chunk count read was the row
    plus the model's token count: 4B / 9B 964 = 538 + 426, the 27B 2,359 = 1,522 + 837, the 35B 1,864 = 1,232 + 632.
    The profile now stops after the prompt runs; the rows were right.
  - Inkling's 48 real extra a chunk: the unfused `ink_mo_` combine of the prompt was zeroed by `zero_k` before
    `moe_combine` in each of its 48 MoE layer visits. `moe_combine` now takes `z` (bit 1: x read as 0, bit 2: the
    shared expert's input read as 0) and the zeroing launch is gone: Inkling z 3, Flash Next / DeepSeek-V4.1's block
    output z 1 (their `zero_k(hco_)` of 2026-12-03 gone too: 48 launches a Flash Next token fewer, outside the budget's
    models). The sum is the same, 0 + (v + g * 0), whatever the buffer held.
  - `test_launch_budget` (the laptop): every token and chunk count = its row, 0 over, 0 under; Inkling's chunk 3,776
    -> **2,341** (the row; 3,776 was 2,341 + 48 + 1,387).
  - Answers: the 12 golden hashes = the baselines (Flash Next and Inkling included). `moe_combine`: no scratch on
    ocloc 26.40 mtl-h / dg2-g10 / bmg. *Checked again 2026-12-04* with the Xe2 count (TM 2 and 16): 0 on bmg-g21,
    bmg-g31, lnl-m and ptl-h, 128 and 256 registers, ocloc 26.40 and the Windows driver's compiler (driver 9175).
    The claim holds.
  - Memory: none.

- **2026-12-03, Inkling's copies gone (step 1's follow-up)** (`zero/kernels/ops_inkling.cl` `ink_conv1k` / `ink_convk`,
  `zero/engine_inkling.h` `ink_conv_push`, `ink_forward`'s loop). Step 1's `wcopy` launches cost the B60 2.8 %: same
  owner, Inkling IQ3_S, tg 38.88 / 38.88 -> 37.78 / 37.82 tok/s, 1,475 -> 1,498 launches a token, the same GPU time.
  - What changed: 23 copies a token gone.
    - A block's first layer: the conv's launch also writes the stream to its block and its output into the stream
      (two copies each, 8 a token).
    - The loop's later passes:
      - the prelude's stream is read in its block (block 1, pushed by the core's first layer in every pass);
      - the previous pass's output stays in its buffer (the stream and the bank's output swap, twice a token);
      - the bank's one block is read in the blocks until the pass overwrites it; the overwriting launch moves it to
        the bank first.

      That is 7 copies a token: one before the loop and three in each later pass.
    - DSpark, or another loop shape, keeps the copies (`ink_copy`): DSpark's taps read the stream.
  - Answers: the 12 golden hashes = the baselines; Inkling with `ARC_INK_FUSE=0` = the baselines. Inkling `--snap-test`: device and host snapshots bit-identical. Inkling
    `--slots-check` fails on main 4bdf3a5f the same way (rows from the first generated one differ), so not this change:
    a row of its own. DSpark not run (no drafter on the laptop).
  - Inkling 2 Mini UD-IQ4_XS, `ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 64 --prof-gen`, per token, main 4bdf3a5f ->
    the branch, A B B A: launches 1,410 -> **1,387** (`tests/launch_budget.txt`'s row again), segments 1 = 1, host waits
    1 = 1; a 512-row prompt chunk 3,822 -> 3,776 launches (`--bench-pp 512 --n 1 --prof`). `test_launch_budget`: every
    model's token count = its row. tg 11.07 / 10.83 (main) against 10.77 / 11.02 (the branch): the laptop's run to run spread.
  - **A B60's A B B A, 2026.12.03.01 (A) against 2026.12.03.02 (B), which carries this change and the other 12-03 rows**
    (metalchef1, #121, Linux 26.40.40196.15, `runz --bench-pp 512 --n 128`, tg tok/s A / B / B / A): the 35B-A3B
    IQ4_XS 69.37 / 84.12 / 86.17 / 70.14 (+22-24 %), Inkling 2 Mini UD-IQ4_XS 29.95 / 31.83 / 31.94 / 29.96 (+6-7 %),
    the 27B IQ3_S 22.00 / 23.28 / 23.33 / 22.07 (+6 %); replay 0 fallbacks in all 12 runs. `ARC_LAUNCH_STATS=1` on B:
    2.5 host waits a token on Inkling and the 27B (the sampled token's read); weights read at 22 % (Inkling) and 58 %
    (the 27B) of the card's measured bandwidth.
  - Kernels: `ink_conv1k` / `ink_convk` are `ink_conv1` / `ink_conv` with the pushes added, no spills on the laptop; no
    scratch messages with ocloc 26.40 on mtl-h, dg2-g10 and bmg. *Checked again 2026-12-04* with the Xe2 count: 0
    on bmg-g21, bmg-g31, lnl-m and ptl-h, 128 and 256 registers, ocloc 26.40 and the Windows driver's compiler
    (driver 9175). The claim holds.
  - Memory: none (views of the blocks).
  - `tests/test_launch_budget.ps1` ran runz in the folder it was started from, so runz read that folder's kernels. From
    the main checkout, the branch's runz failed (`zeKernelCreate(ink_convk)`). It now starts its runs in its own root.
    Its 512-chunk rows are behind main on every model (main 4bdf3a5f: the 4B 964 against 538, the 27B 2,359 against
    1,522, the 35B 1,864 against 1,232, Inkling 3,822 against 2,341; the prompt's H8R path since the rows were
    measured): not changed here.

- **2026-12-03, gemm_check's 12 FAIL rows on a B580 (#123): the CPU's one-token GEMV, checked against its own form**
  (`zero/gemm_check.h`, `zero/engine_load.h` `free_buf`, `tools/gemm_check.cpp` `--chunk`, `zero/runz.cpp`
  `--spill-dry`).
  - The cause: gemm_check loads the model without its matrices, so plan_tight's share of the weights in host memory
    (0.52 GiB on the B580's 27B) was left over, and gemm_check's own case matrices took it. With `ARC_HOST_CPU` (on by
    default on discrete cards) a one-token GEMV of such a matrix runs on the CPU from its int8 copy (one scale per 32):
    no kernel, so the kernels column showed only `rmsnorm_quant`, and the reference took the raw rows: 2e-3 - 9e-3, the
    copy's rounding.
  - A second bug, found with it: a freed matrix's CPU copy (`host_mat_` / `host_raw_`) stayed keyed by its buffer, and
    a later buffer at the same address used it: on the laptop one Q3_K row read another matrix's copy (error 0.989).
    `free_buf` now drops them.
  - Now: those rows say form "host CPU", kernel "host_cpu_gemv (CPU)", reference "the CPU's int8 copy x int8".
  - The laptop as the B580 (the 27B, `ARC_GPU_MEM_GB=11.5 ARC_HOST_CPU=1 ARC_H8=1`, `gemm_check --quick --seed 1`):

    | build | ok | not ok | host CPU rows |
    |---|---|---|---|
    | main 4bdf3a5f | 1,242 | 41 (one-token rows of Q8_0 / Q4_0 / Q4_1 / Q5_0 / Q5_1, 1e-3 - 1e-2; Q3_K 0.989) | - |
    | the branch | 1,284 | **0** | 46, errors ~1e-7 |
    | the branch, no cap (no host memory) | 1,272 | 0 | 0 (as before) |

  - `runz --spill-scan --spill-dry` with weights in host memory runs its passes (the CPU reads the activations), as
    with MoE models, and says so. `gemm_check --chunk N` sets the prompt chunk (the B580 ran at 1,024).
  - Speed and the model's answers: unchanged (gemm_check and runz's scan only; `free_buf`'s erase touches no live
    matrix).
  - runz's tight plan sized by a dry load (`zero/runz.cpp`, before the load): on a discrete card where plan_tight puts
    weights in host memory and the load it plans is over the card (`fits_share`), the host share is raised by the
    overflow and 0.25 GiB (not past the RAM free less 4 GiB at 4 bytes a byte). The B580's 27B (#123): 0.52 GiB in
    host memory, 11.43 GiB on an 11.33 GiB card, "does not fit"; serverz fitted only with its 1.39 GiB encoder reserve
    (its room grows by it). Not run on a discrete card yet (the laptop's iGPU skips it): the B580 owner's run, with
    `ARC_FIT_PARTS=1` asked on #123 to calibrate plan_tight's room itself.

- **2026-12-03, step 2 of the step-waits design: Flash Next's PLE token pair kept on the host** (`zero/engine_flashnext.h`
  `ple_refresh`: `forward()` reads the pair back only when the host doesn't know it; `ple_known_` set by `ple_sync`, the
  one-token `ple_embed` and `hc_rollback`, cleared by `reset`, a batched `ple_embed`, `cancel_block` and `unpark`.
  `ARC_PLE_CHECK=1`, a test switch: read and compare every step, exit 9 on a difference).
  - Answers: the 12 golden hashes = the baselines, with the check off and on; Flash Next with a cold small cache = the
    baselines. With the check on, main's build against the branch, logits hashed: `--mtp` and `--mtp --copy-draft`
    equal (the file has no MTP block: plain decoding); `--dflash` and `--dflash --copy-draft` equal (B16522B9..., 13
    drafts, 8 accepted, the rejected ones rolled back); `--slots-check` passed (interleaved and batched bit-identical);
    `--snap-test` device and host snapshots bit-identical; the saved conversation in fast mode (`ARC_FN_PRECISE=0`,
    precise mode can't save one): half the file refused, load ok, the next 334 tokens bit-identical, its snapshot
    restored after 332 other tokens bit-identical, as on main. No check failure in any run.
  - Flash Next, `ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 64 --prof-gen`, per token: host waits 50 -> 49 (reads 2
    -> 1: only the logits); tg 6.56 = 6.56 tok/s.
  - Memory: none.

- **2026-12-03, `ARC_XALL` on by default on iGPUs too** (`zero/xe2/engine_xe2.h` `xe2_xall`: every GPU; before it,
  discrete cards only, since 2026-11-09). It was off on iGPUs because they never cached every expert: on 2026-11-08 the
  laptop held 83-87 % of the 35B's, and `ARC_XALL=1` changed nothing. Not a measured slowdown. The laptop (125H,
  32 GB) now caches all of the 35B's (14.7 GiB) and Inkling 2 Mini's (13.6 GiB) experts.
  - Answers: `ARC_XALL=1` on the 35B and Inkling, golden base and short = the baselines; with the new default, the
    12 golden hashes and Flash Next with a cold small cache = the baselines. The 35B with `--mtp` (64 tokens, 57
    drafts): the same hash with `ARC_XALL=0` and the default; `--slots-check` (interleaved and batched) passed.
  - `ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 64 --prof-gen`, `ARC_XALL=0` -> `=1`, per token:
    - 35B-A3B UD-IQ4_XS: host waits 41 -> 1 (the 40 routing reads gone), segments 41 -> 1, step 46.1 -> 45.0 ms median.
    - Inkling 2 Mini UD-IQ4_XS: host waits 49 -> 1 (48 routing reads), segments 49 -> 1, step 89.9 -> 88.4 ms.
    - The GPU was busy through the routing reads (no idle to measure either way): the gain is the host's round trips.
  - tg64 A B B A (`=0`, `=1`, `=1`, `=0`, `--bench-pp 512 --n 64`): 35B 21.39 / 22.24 / 21.82 / 21.50 tok/s (+2.6 %),
    Inkling 11.33 / 11.52 / 11.52 / 11.33 (+1.7 %).
  - A model not all cached keeps its path (`all_in` checked once a token): Flash Next, tg A B B A (`=0`, default,
    default, `=0`) 6.39 / 6.36 / 6.41 / 6.40 tok/s, 83-85 % hits.
  - Memory: none.

- **2026-12-03, step 2 of the step-waits design: Flash Next's last write per token** (`zero/engine.h` `embed`: the
  hc_n-wide embedding row of a one-token step through `write_nowait`, as the one-stream models' since step 2; not
  DeepSeek-V4.1's, whose `ds_prepare` writes still wait and which is not on the laptop).
  - Answers: the 12 golden hashes = the baselines; Flash Next with a cold small cache = the baselines.
  - Flash Next, `ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 64 --prof-gen`, per token: host waits 52 -> 50, no write
    waits left (2 -> 0); what is left is the 48 routing reads and the 2 reads (logits, `ple_sync`). tg 6.26 -> 6.58
    tok/s, within the misses' spread.
  - Memory: host only, the row's staging (hc_n x n_embd x 4 bytes).

- **2026-12-03, `runz --host-usm-check`: `ARC_XCPU_KCOPY`'s host-memory check tested on the driver**
  (`zrt::host_usm`, moved from the engine to `zero/clrt.h`; the merge of fix/step-waits-1b fixed its structure type,
  0x15 -> 0x17, with which the driver would have refused every query and the copy kernel never run).
  - The laptop (driver 32.0.101.9175): 6 of 6 cases right, both loader calls found. `host_alloc(4096)` whole and its
    last 1,024 bytes: true. Malloc'd memory, device memory, 4,100 bytes from the start, 8 bytes from the last 4: false.
  - Answers: no engine path changes (the check moved, the same code).

- **2026-12-03, step 2 of the step-waits design: a one-token step's first writes without a round trip**
  (`zero/engine_load.h` `write_nowait`: pinned staging per call site and an appended copy, reused only once
  `zrt::sync()` has finished since its copy (`Dev::sync_gen`, `zero/clrt.h`), else the blocking write; `zero/engine.h`:
  the embedding row `x_` and `ple_tok_`; `zero/engine_flashnext.h`: `ple_emb_` and the `conv_state` token pair. The
  prompt keeps its blocking writes).
  - Answers: the 12 golden hashes = the baselines; Flash Next with a cold small cache = the baselines.
  - `ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 64 --prof-gen`, host waits per token:
    - Qwen3.5 4B: 3 -> 1. tg 21.14 -> 21.07 tok/s, a 47.3 ms step either way: the GPU was busy through the writes'
      round trips.
    - Qwen3.8 27B: 3 -> 1. tg 5.14 -> 4.97 tok/s: within the laptop's drift; the step's GPU time moved by as much
      (194.4 -> 199.6 ms).
    - Flash Next (after the expert-table commit): 56 -> 52, the writes' 6 waits -> 2. tg 6.37 -> 6.26 tok/s, within
      the misses' spread.
  - Memory: host only, each call site's staging at its size (the embedding row: n_embd x 4 bytes).

- **2026-12-03, step 1 of the step-waits design: `ARC_XCPU`'s rows by the copy kernel, opt-in as
  `ARC_XCPU_KCOPY=1`** (`zero/xe2/engine_xcpu.h`; `zero/engine_load.h` `copy_from_host_k`: `wcopy_w` reading the CPU's
  rows in host USM where they are, instead of an appended copy a miss; off: the appended copies as before).
  `copy_from_host_k` reads only host USM whose allocation covers the range (`zeMemGetAllocProperties` /
  `zeMemGetAddressRange`, optional in `zero/ze_min.h`); anything else gets the appended copy and one warning.
  - Answers: off by default, so nothing changes; the 12 golden hashes = the baselines. On: not run on the laptop (an
    iGPU has no RAM tier, so `ARC_XCPU` takes no miss there).
  - The owners' check: Flash Next on a B60 / B70, `--dump-logits` with `ARC_XCPU_KCOPY=0` and `=1`, hashes equal, and
    the `ARC_LAUNCH_STATS` lines (cuts a token). Then it becomes the default in a commit of its own.
  - Memory: none.

- **2026-12-03, step 1 of the step-waits design: the split layer's expert table without a host wait**
  (`zero/engine_moe.h`, `ARC_XSPLIT_TAB=1`, the default: the `xaddr` row the missed experts' kernels read, copied into
  `xt_tab_` from pinned host staging with a slot per layer and an appended copy, as `write_lists` does, instead of a
  blocking write's two waits; `ARC_XLIST_SYNC=1` the blocking write as before). Also: `k_zfill_` / `k_wcopy_` set back
  to null when the engine's kernels are released, so a reload builds them again.
  - Answers: the 12 golden hashes = the baselines; Flash Next with a cold small cache (`ARC_XCACHE_GB=2 ARC_XWARM=0
    ARC_XRAM_GB=0`, golden base and short) the same hashes on main and the branch.
  - Flash Next, `ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 64 --prof-gen`, per token: host waits 115.5 -> 56.0, the
    writes' 65.5 waits (4.9 ms) -> 6.0 (0.06 ms); segments 78.8 -> 78.7 (the copies sit where the expert cache already
    cuts). tg 6.52 -> 6.37 tok/s, GPU idle 45.1 -> 47.3 ms a token: within the misses' run to run spread (steps
    117-280 ms); the B60 / B70 owners' numbers decide the speed.
  - Memory: host only, one table row a MoE layer (8 bytes an expert).

- **2026-12-03, step 1 of the step-waits design: Inkling's `ink_copy` by a kernel, no cut** (`zero/kernels/ops.cl`
  `wcopy_w`, `zero/engine_load.h` `copy_k`: the same words as `clEnqueueCopyBuffer`; whole words in bounds and no
  overlap, else the copy as before, which no call takes today). `wcopy_w`: local size 256, spill 0 / private 0.
  - Answers: the 12 golden hashes = the baselines; Flash Next with a cold small cache the same on main and the branch.
  - Inkling 2 Mini UD-IQ4_XS, `ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 64 --prof-gen`, per token: segments 60 -> 49
    (`ink_copy`'s 11 cuts gone), launches 1,387 -> 1,410 (23 `wcopy` a token, 0.13 ms of GPU time), host waits 51
    as before (the routing reads: the laptop has no `ARC_XALL`). tg 10.26 -> 10.93 tok/s, within the laptop's run to run
    spread today (8.09-10.93 with the same code). On the B-series replay now keeps a step in fewer segments.
  - Memory: none.

- **2026-12-03, step 1 of the step-waits design: the MoE combine's zeroing by a kernel, no host wait** (`zero/kernels/ops.cl`
  `zfill_w`, `zero/engine_load.h` `zero_k`: the same zero words as `clEnqueueFillBuffer`, which waited on the host;
  `engine_moe.h`: Flash Next's and DeepSeek-V4.1's `hco_`, Inkling's unfused `ink_mo_`; `engine_ds41.h`: `ds_cand_`,
  `ds_nsel_`. Gemma 4 keeps `fill()` until its rebuild). `zfill_w`: local size 256, spill 0 / private 0 on the laptop.
  - Answers: the 12 golden hashes = the baselines; Flash Next with a cold small cache (`ARC_XCACHE_GB=2 ARC_XWARM=0
    ARC_XRAM_GB=0`, golden base and short) the same hashes on main and the branch. DeepSeek-V4.1 is not on the laptop.
  - Flash Next, `ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 64 --prof-gen`, per token: host waits 162.9 -> 115.6
    (the combine fill's 48 waits, 15.3 ms, gone), segments 126.5 -> 78.8, 3,072 `zfill` launches over the profiled
    pass taking 10.2 ms in all (0.16 ms a token). tg 6.16 -> 6.20 tok/s, GPU idle 46.1 -> 51.9 ms a token: the misses'
    SSD reads vary from run to run (steps 120-280 ms), so the idle needs the B60 / B70 owners' numbers. Inkling's
    generation is unchanged (its combine is fused there).
  - Memory: none.

- **2026-12-03, step 0 of the step-waits design: a generated token's host waits, segments and GPU idle, measured**
  (`zero/clrt.h` `zrt::Why` / `WaitNote` / `cut_note`, the causes named in `xcache.h`, `xe2/engine_xcpu.h`,
  `engine_moe.h`, `engine_ds41.h`, `engine_inkling.h`, `replay.h`; `zero/runz.cpp` `print_step_waits`, `--prof-gen`'s
  profiled pass then a plain one). Nothing is counted without `ARC_LAUNCH_STATS` / `--prof-gen`; golden base and
  short `--dump-logits`, every model, with the switch unset and with `ARC_LAUNCH_STATS=1`: 12 of 12 hashes = the
  baselines each time. The laptop (125H, not a B-series: no replay, `ARC_XALL` off), `ARC_LAUNCH_STATS=1 runz <model>
  --bench-pp 512 --n 64 --prof-gen`, per generated token:

  | Model | Step | Host waits (ms) | By cause | Segments | GPU idle |
  |---|---|---|---|---|---|
  | Qwen3.5 4B | 48.1 ms | 3 (46.2) | the logits read 1, the step's writes 2 | 1 | none (-0.39 ms: within the profile's own cost) |
  | Qwen3.5 9B | 87.4 | 3 (85.4) | the same | 1 | none (-0.24) |
  | Qwen3.8 27B | 205.5 | 3 (201.7) | the same | 1 | none (-0.92) |
  | Qwen3.6 35B-A3B (all cached) | 47.2 | 43 (44.2) | MoE routing read 40 (38.0 ms), logits 1, writes 2 | 41 | none (-0.51) |
  | Inkling 2 Mini (all cached) | 97.5 | 51 (90.8) | MoE routing read 48 (84.8 ms), logits 1, writes 2; `ink_copy` cuts 11 | 60 | 0.10 ms |
  | Flash Next (83.7 % hits, misses from the SSD) | 162.3 | 162.9 (102.4) | MoE routing read 48 (74.0), MoE combine fill 48 (15.3), writes 64.9 (5.5), reads 2 (the logits and the PLE history); the expert cache's copies cut 29.5 | 126.5 | **46.1 ms (72 % busy)** |

  - On the 125H a wait is almost always the GPU still working: the dense models and the all-cached MoE models keep it
    busy through their waits. Flash Next with experts missing is the one with idle time (the misses' SSD reads, the
    combine's fills, its ~65 blocking writes). The B60 / B70 numbers are the owners' to give (`host waits per token`,
    `segments per token`, `GPU idle per token`): with `ARC_XALL` on there, the routing reads leave the all-cached models.
  - The older `host, one-token steps:` line counts the routing reads of `ensure()`'s path only (1 ms over the run
    here), not the split path's read before the hits run (38-85 ms a token above).
  - Memory: none.

- **2026-12-03, Phase 1 of the shared GEMM layer: every GEMM call through `linear()` / `linear_gu()` / `experts()`
  behind `ARC_GEMM_SHARED`** (off by default; branches 1-5: `zero/gemm/`, the model files, the encoders, the split
  model's shards, the spill record). Meant to change nothing: the logits bit for bit with the switch off and on (the
  golden prompts on the 4B, 9B, 27B, 35B, Inkling 2 Mini and Flash Next, equal to the baselines; `ARC_TP_SIM=1` on the
  4B and 27B at 2 and 3 GPUs, off vs on equal; the speech encoders' output and text equal, f16 and int8),
  gemm_check --quick 1,399 rows equal, the launch counts equal. Speed, laptop (Core Ultra 5 125H), Qwen3.8 27B GSQ-RCO
  IQ3_S, A B B A, `runz --bench-pp 4096 --n 1` and `--bench-pp 512 --n 128`: off pp4096 127.8 tok/s (125.6-130.0),
  tg128 5.33 (5.18-5.48); on **130.4** (127.2-133.5), tg128 **5.39** (5.26-5.51): within the runs' spread, no cost.
  VRAM / RAM: none.

- **2026-12-03, runz's resident W8 without the fixed 9 GB budget; no 16 GiB partial-W8 ceiling** (follow-up of item 3
  C; `zero/runz.cpp`: without `--budget`, a dry probe with every layer's decoded copy resident at the run's own context,
  taken where it fits the GPU less the driver's part, else the engine's default as before; `zero/engine_load.h`
  `w8_part_auto`: the 16 GiB cap on 16-lane iGPUs with a 64+ GiB share removed). Laptop (Core Ultra 5 125H, 20.4 GiB
  share), Qwen3.5 9B UD-Q4_K_XL, runz `--bench-pp N --n 0`, A = `--budget 9` (the old default: 5.71 GiB file + 6.61
  GiB copy over 9 GB, so just in time), B = the new default (resident), A B B A, each through gpu_guard:
  - pp512: 290.8 / 491.2 / 498.5 / 299.2 tok/s: **295 -> 495 (+68 %)**;
  - pp4096: 445.1 / 467.0 / 466.3 / 489.0: 467 -> 467 (the same within noise);
  - GPU buffers 6.63 -> 12.72 GiB: **+6.1 GiB of the share, system RAM on this iGPU** (said at start: "W8 resident for
    faster prompts: 6.61 GiB of system RAM (the GPU's share) ... (a speed choice, not a leak; --budget 0 ...)").

  Logits bit for bit: the 9B's `--dump-logits` over a 12,000-character prompt and 16 steps, just in time and resident,
  the same SHA-256 (8E21341E88A94A3C). serverz unchanged in what it loads (its plan already had no ceiling since item 3
  C); `/health` now `{"status":"ok","w8_resident_bytes":7092273032,"w8_in":"system-ram"}` for the 9B. The 16 GiB
  partial-W8 ceiling only applied to iGPUs with 16-lane XMX and a 64+ GiB share (B390 class): not measurable here; such
  a machine now keeps as much as the room after the context (more prompt speed, more RAM, said at start).

- **2026-12-02, `attn_fa` at 2 q heads a sub-group on Xe-LPG iGPUs** (`zero/xe2/engine_xe2.h` `xe2_fa_gq_cap`: 2 where
  `zrt::xe_lpg()` without XMX, else 4; `zero/engine_setup.h` `fa_gq()` for `k_attn_`, its launch and the QSA forms;
  `ARC_ATTN_FA_GQ=n` the cap on any GPU). Flash Next's precise mode (QSA) takes `attn_fa`.
  - Laptop (driver 9175), Flash Next GSQ-RCO IQ3_S, `--spill-scan --spill-depth 0`: `-DFA_QSA` / `-DFA_QSA_SPLIT`
    3,296 / 3,456 bytes at GQ 4, 2,272 / 2,592 with `-DFA_U1`, 0 / 448 at GQ 3, 0 / 0 at GQ 2 (and with `-DFA_U1`).
    6 of 131 forms spill before, 4 after (the GEMM's and the experts', Phase 2).
  - Answers: golden base / short D8DCE90B20FFE6D6 / F67B1D15B4D02D71 at GQ 4, 3, 2 and 2 + FA_U1; golden 4B / 27B /
    35B / Inkling = baseline.
  - Speed, A B B A: `--bench-pp 4096 --prof` attention 4,713.5 / 5,447.8 ms at 4, 4,874.8 / 4,874.3 at 2; generation
    after golden's prompt 5.06 (cold) / 8.76 tok/s at 4, 8.91 / 8.80 at 2. Within the runs' noise.
  - Other kinds keep 4: the A750, 140T and ARL-S under Linux reported 2,592 bytes at GQ 4 (the plain form); their
    scans with `ARC_ATTN_FA_GQ=2` decide theirs.

- **2026-12-02, `attn_fa -DFA_U1` (through `ARC_ATTN_FA_DEFS`, new), a test form** (`zero/kernels/ops_attn.cl`: the
  score loop over 16 dim chunks and the P.V loop over 16 keys at `#pragma unroll 1` instead of 2; the fma chains and
  their order unchanged; `zero/engine_setup.h` `attn_fa_defs()`, appended to `k_attn_` and the QSA forms). For Linux's
  2,592 bytes a thread at GQ 4 on the A750, 140T and ARL-S (#117): Flash Next's precise mode and `--attn-f32`.
  - ocloc 26.40, `-cl-intel-256-GRF-per-thread -DGQ=4`: the default 121 scratch messages (mtl-h, arl-s) and 125
    (dg2-g10), `-DFA_U1` 0 on all three; ~1,375 -> ~1,027 instructions (mtl-h).
  - Laptop (driver 9175): the 4B with `--attn-f32`, golden's base / short A2484731F3D6AE69 / F30733D5978FECCE with
    and without the form; its spill scan 0 of 60 forms either way (`attn_fa` 0 in both). Golden 4B / 27B / 35B /
    Inkling = baseline. The QSA forms (`-DFA_QSA`) were not run here: the local Flash Next file stops at load
    ("unsupported QSA block size", the GGUF's header, with or without the form).
  - `attn_fa_gh` on the 140T (672 bytes, Windows): no new form. `ARC_FA_GR=1` and `ARC_FA_HL=4` already give the same
    results with fewer output floats a lane; ocloc 26.40 arl-h 0 for both, 91 scratch messages for the default.
  - To be measured by the owners: the spill scans, and Flash Next's prompt time with and without (`attn_fa`), the
    Gemma 4 26B's with `ARC_FA_GR=1` / `ARC_FA_HL=4` on the 140T (`attn_fa_gh`).

- **2026-12-02, the fused H8 norm on Xe-LPG for rotation blocks of 1,024, in form 2** (`zero/engine_h8.h`
  `h8_norm_env`: `h8_dp4a_ && hb > 0`, was `hb <= 512`; `h8n_form_defs(hb)`: form 2 where `h8_dp4a_` and HB 1,024
  unless `ARC_H8N_FORM` is set). The rule came from ocloc mtl's 42 scratch messages at HB 1,024 (2026-11-26); the
  laptop's driver (9175) builds form 0 and form 2 with 0. ocloc 26.40 `rmsnorm_h8r -DHB=1024 -DH8N_K=4096`: form 0
  1,472 bytes on mtl-h and arl-s, form 2 0 on both (HB 512, the 4B's, 0 as before): form 2, for Linux's drivers.
  - Laptop, Qwen3.5 9B UD-Q4_K_XL (H8 by default: Q4_K FFN, just-in-time W8), `runz --bench-pp 4096 --prof`, A B B A:
    the rule kept: rmsnorm_quant + h8_act 211.2 + 233.8 = 445.0 ms and 216.2 + 224.4 = 440.6 (pp 463.8-469.7 /
    480.2-488.9 tok/s); form 2: rmsnorm_h8r + h8_act 203.1 + 154.9 = 358.0 and 208.1 + 153.9 = 362.0 (pp 464.0-468.1 /
    485.6-495.4); form 0 in an earlier A B B A: 214.7 + 152.0 = 366.7 and 215.4 + 153.3 = 368.7. h8_act 128 -> 64
    launches. tok/s within the runs' drift.
  - Answers: the 9B's golden base / short 5E65E3BD605C2168 / 63E6B8DDF0B15F32 with the rule kept, forms 0 and 2 forced
    and the branch's default; golden 4B / 27B / 35B / Inkling = baseline. The 9B's spill scan: 0 of 59 forms
    (`rmsnorm_h8r -DHB=1024 -DH8N_K=4096 -DH8N_FORM=2`, 0).
  - Other Xe-LPG iGPUs (Arrow Lake-S on Linux, #129): the spill scan's line for that form, to confirm.

- **2026-12-02, `attn_fx -DFX_QRE` (through `ARC_ATTN_FX_DEFS`), a test form** (`zero/kernels/attn_fx.cl`: the query's
  32-dim slices read from global memory in each span's score loop, `FX_QA(kb)`, instead of `qa[FX_KB]` held from the
  start; the default reads `qa[kb]` as before). For the Windows drivers' spill on the B390 (9033), B60 and B70 (8976):
  2,176-2,496 bytes a thread at HD 256, 16 x 2, where Linux 26.40 reports 0 for the same form (#117). The same bytes
  into the same DPAS: the same output; the start-up check against `attn_q8` runs on the form as on any.
  - ocloc 26.40, bmg-g21 and lnl-m, `-DHD=256 -DHPG=6 -DNT=16 -DNH=2 -DFX_PF -DNO_SG8`: both forms build, no spill
    (as Linux reports), ~2,320 instructions the default and ~2,187 FX_QRE. The laptop has no XMX: nothing to run here.
  - To be measured on Windows by a B60 / B70 owner: the spill scan with and without, and the 27B 4K / 16K prompt (a
    B70 measured q read again each span slower once, 4K attention 64 -> 96 ms, before the spill was known).

- **2026-12-02, `ARC_H8N_FORM=1` / `=2`: the fused H8 norms' rotation in two other shapes** (`zero/kernels/ops.cl`
  `h8n_rotate`, `-DH8N_FORM`; `rmsnorm_h8r` takes the shared function in forms 1 and 2, its own copy in 0;
  `zero/engine_h8.h` `h8n_form_defs`). Form 1: the scale computed by every sub-group, each packed store tested on its
  own (`mine`), no branch around the stores. Form 2: the sub-groups past the row read zeros instead of the row's last
  block, so each block has one reader, which writes its rotated values back over it in local memory before the
  barrier and packs from there, one 4-value group per store. Opt-in; the default form is unchanged.
  - Answers: the laptop, `ARC_H8=1 ARC_H8_NORM=1 ARC_H8_OUT=1`, golden's base run, forms 0 / 1 / 2: the 27B
    5BBD0D45B20C102E in all three (rotation blocks of 1,024), the 4B 70906E39A9EE61BB in all three.
  - Spills: the laptop's driver (9175) 0 for every fused form in all three, as before (so the laptop cannot choose).
    ocloc 26.40, `-DXW_PACKA_OUT -DXW_WGLA=32` (a hint: it gives 1,472 for a form the laptop's driver builds with 0):
    dg2-g10 form 0 1,216 / 1,440 / 1,344 (rmsnorm / gated_norm / attn_gate), form 1 1,216 / 1,344 / 1,344, form 2 0 / 0
    / 0; arl-h form 0 1,344 / 1,568 / 1,472, form 1 the same, form 2 0 / 0 / 0. The drivers' counts on Alchemist and
    the 140T and form 2's speed (a local-memory write and read of the row more) are the owners' to measure.

- **2026-12-02, `gdn_conv` and `attn_prep` without register spills** (`zero/kernels/ops.cl` `gdn_conv`: each channel's
  four conv taps read as a float4 where its sum takes them, not all eight channels' taps held; `zero/kernels/ops_attn.cl`
  `attn_prep`: each RoPE partner value shuffled in its own step, by every lane, not 16 shuffled first). The drivers'
  reports before: `gdn_conv` 1,024 bytes a thread (`-DCT=1`) and 1,600 (`-DCONV_UPD`) on the laptop's 125H, 1,536-1,728
  on Alchemist, the 140T and Arrow Lake (#117); `attn_prep` 224 on the laptop, 544-576 on those. Laptop, the 4B's
  `runz --spill-scan` (the driver's count): 3 of 61 kernel forms spill before, 0 after (the eight taps as float4s, a
  first try, still spilled 768: at 16 lanes a float takes 2 of Xe-LPG's 128 32-byte registers, so the taps alone took 64).
  - Answers: golden base / short = baseline on the 4B, 27B, 35B and Inkling 2 Mini.
  - Speed, the laptop's 4B, the same runz with main's kernels then these, 999-token prompt (chunk 512) + 128 generated,
    two rounds: prompt 708.5 / 732.0 before, 747.5 / 716.4 after tok/s; generation 20.14 / 20.74 before, 20.73 / 20.75
    after: no change beyond noise. The other families' spill scans and speed not measured yet.

- **2026-12-02, the memory plan under every share size** (item 3 C; `tools/server_catalog.h` `auto_ctx`: the chosen
  probe's W8 budget kept with its row, `AutoCtx::budget_gb`, and taken by the load, `tools/server_load.h`; a last
  probe with `plan_tight`'s tight plan forced, `EngineOptions::tight`, when no context fits with every weight on the
  GPU; `--fit auto|speed|context|weights`, `g_fit_mode`, in the ctx-auto key (m30, with the resident W8 bytes); a
  `--ctx N` on a dense model through the same forms; `Engine::w8_resident_bytes` in the start line and
  `--list-models`; `Engine::expert_room_bytes` in the memory line). Laptop (Core Ultra 5 125H, 20.4
  GiB device), serverz `--ctx auto` under `ARC_GPU_MEM_GB` from 4 to 20 GiB in steps of 0.5, a fresh ctx-auto.txt each
  run; context, GPU GiB loaded, the W8 form, weights in host memory. Before (main 23dbe8ea):
  - Qwen3.5 4B: refused at 4-5.5; 6: 20,480, 4.35, just in time; 6.5-8: 49,152 / 81,920 / 114,688 / 147,456 planned
    just in time but **loaded resident, 7.51 / 8.02 / 8.53 / 9.04 GiB** (over the cap at 7.5 and 8); 8.5: 4,096
    resident, 6.81; then 32,768 more a GiB to 262,144 at 12.5 and up (10.84).
  - Qwen3.8 27B GSQ IQ3_S: refused at 4-7; 7.5-12.5: 4,096 to 65,536, just in time, 6.72 to 3.97 GiB of the weights in
    host memory; **refused at 13-15** ("needs 12.6 GiB without any context"); 15.5-20: 8,192 to 151,552, no host
    weights.
  - Qwen3.6 35B-A3B: refused at 4-4.5; 28,672 at 5 up to 241,664 at 20, resident throughout: never decreasing.
  - Inkling 2 Mini IQ4_XS, 16-20: 73,728 to 106,496, resident; the memory line "left 0.78" at every cap.

  After, `--fit speed` (the rule before, with its two fixes): the 4B at 6.5-8 loads just in time, **4.79 / 5.30 / 5.81
  / 6.32 GiB**, the same contexts; the 27B at 13-15 loads **73,728 to 102,400** tokens with 3.70 to 2.60 GiB of the
  weights in host memory (the load's own line agrees: "3.15 GiB of the weights in host memory" at 14). Every load at
  or under its cap.

  After, the four `--fit` modes (`auto` the default: the faster form when it leaves at least 75 % of the most context
  any form gives; `context`: the most context; `speed`: as above; `weights`: as context, host weights on a discrete card
  too, not measured here: the laptop has no discrete card). Context at each cap, r = W8 resident, j = just in time,
  +h = GiB of the weights in host memory (the 9B, Qwen3.5 9B UD-Q4_K_XL, new in this sweep):

  | cap GiB | 4B auto | 4B context | 4B speed | 9B auto | 9B context | 9B speed | 27B auto | 27B context | 27B speed |
  |---|---|---|---|---|---|---|---|---|---|
  | 6 | 61,440 j | 61,440 j | 20,480 j | 8,192 j +2.00 | same | same | refused | refused | refused |
  | 8 | 147,456 j | 192,512 j | 147,456 j | 61,440 j +0.90 | same | same | 8,192 j +6.45 | same | same |
  | 8.5 | 180,224 j | 221,184 j | **4,096 r** | 73,728 j +0.63 | same | same | 12,288 j +6.17 | same | same |
  | 9 | 212,992 j | 253,952 j | 36,864 r | 90,112 j +0.35 | 90,112 j +0.35 | **12,288 j** | 16,384 j +5.90 | same | same |
  | 10 | 262,144 j | 262,144 j | 102,400 r | 131,072 j | 131,072 j | 77,824 j | 32,768 j +5.35 | same | same |
  | 11.5 | 196,608 r | 262,144 j | 196,608 r | 172,032 j | 225,280 j | 172,032 j | 53,248 j +4.52 | same | same |
  | 12 | 229,376 r | 262,144 j | 229,376 r | 204,800 j | 258,048 j | 204,800 j | 61,440 j +4.25 | same | same |
  | 13-14 | 262,144 r | 262,144 r | 262,144 r | 262,144 j | same | same | 73,728-90,112 j +3.70-3.15 | same | same |
  | 15.5 | 262,144 r | same | same | 262,144 j | same | same | 110,592 j +2.32 | 110,592 j +2.32 | **8,192 j** |
  | 16 | 262,144 r | same | same | 262,144 j | same | same | 118,784 j +2.05 | 118,784 j +2.05 | 20,480 j |
  | 17 | 262,144 r | same | same | 262,144 j | 262,144 j | 147,456 r | 131,072 j +1.50 | same | 53,248 j |
  | 18 | 262,144 r | same | same | 212,992 r | 262,144 j | 212,992 r | 147,456 j +0.95 | same | 86,016 j |
  | 19.5 | 262,144 r | same | same | 262,144 r | same | same | 135,168 j | 167,936 j +0.12 (tight) | 135,168 j |
  | 20 | 262,144 r | same | same | 262,144 r | same | same | 151,552 j | 180,224 j (tight) | 151,552 j |

  The 35B-A3B is the same in all three modes at every cap (28,672 at 5 to 241,664 at 20, resident: a MoE model keeps its
  own expert tiers). Checks over all 132 rows a mode (`capcheck.sh`): `context` never decreases as the cap grows on the
  4B, 9B, 27B and 35B; `auto` is at least 75 % of `context` at every cap (lowest: the 4B at 11.5, 196,608 of 262,144)
  and never refused where `context` loads; no mode refuses where a lower cap loaded. Where `auto` gives less than the
  cap below, it is the 75 % rule taking the faster form (the 4B at 8 and 11.5, the 9B at 11.5 and 18, the 27B at 19.5).
  `speed` keeps its drops (bold): the 4B at 8.5 (147,456 -> 4,096), the 9B at 9 (73,728 -> 12,288), the 27B at 15.5
  (102,400 -> 8,192). Inkling 2 Mini IQ4_XS, 16-20 in `auto` and `context`: the same in both and as before, 73,728 to
  106,496 resident, never decreasing, so `context` needs no one-step tolerance (nor the 35B).

  The 27B's generation with part of its weights in host memory (what `auto` / `context` take at 16 GiB) against every
  weight on the GPU (`speed`): runz `--bench-pp 1024 --n 128`, `ARC_HOST_WEIGHTS_GB` 2.05 against 0, A B B A: **5.21 /
  5.23 / 5.09 / 5.37 tok/s, 5.29 on the GPU against 5.16 (-2.5 %)**, median step 188 -> 194 ms: on an iGPU host memory
  is the same DRAM. On a discrete card the weights would be read over PCIe, much slower, which is why only `weights`
  puts them there.

  A large `--ctx` under each mode (131,072 and 262,144 tokens at 8 / 12 / 16 GiB, then one 24-token chat request):
  every one of the 72 loads takes the context asked and answers. The 4B 19.5-21.1 tok/s, the 9B 10.2-12.2, the 27B
  4.5-4.9 (with 6.45 / 4.25 / 2.05 GiB of its weights in host memory at 8 / 12 / 16), the 35B 5.5-18.0 with its expert
  cache at 3-66 % of its 14.70 GiB of experts (8 GiB, 262,144: 0.48 GiB, 3 %, 5.6 tok/s; 16 GiB, 131,072: 9.69 GiB, 66
  %, 18.0). Where no form holds the context on the GPU (the 27B at 8 and 12, the 27B at 16 with 262,144, the 9B at 8
  with 262,144) the load warns "does not fit ... expect paging"; they ran here because the laptop's real share is 20.4
  GiB.

  The resident W8 copies are named at the start: "W8 resident for faster prompts: 6.61 GiB of system RAM (the GPU's
  share) hold the decoded weights, beside the model's 5.71 GiB (a speed choice, not a leak)" (the 9B, `--ctx 32768`
  at 16 GiB); `serverz --list-models` gives the same bytes (`memory.w8_resident`), the Windows launcher shows them.

  Inkling's "left 0.78" is the expert staging (0.68 GiB of host USM) and the 0.1 GiB margin the automatic cache size
  keeps: the line now reads "expert staging 0.78 + left 0.00"; its buffers are the same in the dry plan and the load
  (`ARC_DUMP_BUFS=8`). Extra memory: none beyond the share at the default; the resident W8 copies are what the plan
  counted before. Logits bit for bit (4B, 27B, 35B, Inkling).

- **2026-12-02, `gemm_check` without a dense model's matrices on the GPU** (`EngineOptions::no_weights`, set by
  `tools/gemm_check.cpp`: `upload_padded` registers each matrix of the model's load as a buffer with no memory,
  `zrt::absent_buffer`; no resident W8 or repacked Q8_0 copy; `h8_e2e_check`, `buffers_placement_check` and
  `w8_part_auto` off in that mode; a MoE model loads as before). Laptop, `gemm_check`'s load (before: the model's
  matrices on the GPU too): Qwen3.5 4B 0.42 GiB, 2.72 GiB of matrices left out; Qwen3.8 27B IQ3_S 2.18 GiB, 10.79 GiB
  left out; the 35B-A3B 3.75 GiB, as before. A kernel argument, copy, read, write, fill, map or view of a matrix left
  out stops with its name (the new `no_weights guard` row: "kernel add_rmsnorm reads blk.0.attn_qkv.weight +
  attn_gate.weight, which this load did not upload").
  - Answers: `gemm_check --quick --seed 1` on the 4B and the 27B, every row's status as before (1,286 / 1,272 ok, 104
    skipped by shape in both, 0 not ok) besides the new guard row (ok); golden on the 4B, 27B and 35B = baseline.
  - Not measured yet: the skips on a 16 GB card (the A770's 27B skipped 208 cases as "no room", #117).

- **2026-12-02, Inkling 2's attention rows in the experts' output buffer** (`zero/engine_inkling.h` `alloc_inkling`:
  q, gate, the attention's output, k / v as projected and convolved, the relative weights as sub-buffers of
  `moe_yb_`, `alloc_buffers`' buffer of `my_`; separate buffers where it is too small; `ARC_INK_ATTN_OWN=1` as
  before, an A/B). The attention's rows live from the projections to the o projection (`ink_layer`); `my_` from the
  expert GEMMs to their combine (`moe_combine` or `ink_moe_out`, later in the same `ink_layer`): never at the same
  time. Laptop, Inkling 2 Mini UD-IQ4_XS, the load line's GPU buffers, ctx 4,096 (own / shared): chunk 512 15.41 /
  15.39 GiB, chunk 2,048 16.39 / 16.29 (~55 KB a chunk token, ~0.2 GiB at 4,096); the expert cache 100 % in each.
  - Answers: golden base / short = main's on Inkling at the default and with every attention form (`ARC_INK_ATTN_QB=1`
    0F070FF0..., `ARC_INK_ATTN_PS=1` 0EB5A177..., the decode and prompt attention off DE5E8415... / 3501F8CD...),
    `ARC_INK_ATTN_OWN=1` = baseline, bartowski's Q4_K_M 6E746FA1... / 7FC5A990... as before, the 35B = baseline; 512
    prompt tokens + 128 generated, shared against own, bit for bit (D37BDA77...).
  - Memory: ~55 KB a chunk token less.

- **2026-12-02, Inkling 2 on integrated GPUs: chunk 4,096 and the prompt's experts through decode + GEMM from 1,024
  rows** (`zero/engine_inkling.h` `ink_chunk_igpu`, from `fix/ink-chunk-igpu-r`; `zero/engine_moe.h`
  `ink_moe_gemm_on` / `ink_gemm_min`: integrated GPUs more than 1,023 rows, discrete cards more than 256 as before;
  `ARC_INK_CHUNK_AUTO=0`: 512 per tile; the start line says the chunk). 4,096 on every integrated GPU whatever its
  memory (the user's choice: "just make it 4096, we'll ask users to test"), clamped only by the context's length. On
  the laptop's 125H (32 GB) every expert stays in the cache at 4,096 (13.56 GiB, 100 %); at 8,192 the cache kept 81-88
  % and was no faster. Unmeasured on the Arc 140T / 140V, the B390, Iris Xe and the Xe-LPG desktops: a 16 GB-RAM iGPU
  may keep fewer experts resident at 4,096, the RAM tier holding the rest. Laptop, Inkling 2 Mini UD-IQ4_XS,
  `--bench-pp N --n 1`, tok/s (3 runs each), old = `ARC_INK_CHUNK_AUTO=0 ARC_INK_MOE_GEMM=0` (chunk 512, per tile),
  A B B A:

  | Prompt | Old | New | |
  |---|---|---|---|
  | 512 | 153-158 | 152-156 | the same (below the GEMM's minimum; chunk 1,024 from the context's length) |
  | 1,024 | 143-150 | 188-195 | +30 % |
  | 4,096 | 128-130 | 197-202 | +54 % |
  | 16,384 | 84-91 | 113-121 | +30 % |
  | 32,768 | 54-64 | 75-80 | +30 % (one pair) |

  - Where the GEMM starts, at chunk 4,096, per tile / GEMM: pp512 151 / 112-123 (at chunk 512), pp1024 141-143 /
    160-167, pp2048 133-142 / 190-195, pp3072 131-135 / 194-195: from 1,024 rows.
  - Chunk 8,192 against 4,096 (the GEMM): pp8192 150 / 152-170 (the cache 88 %), pp16384 113-121 / 105-115 (85 %),
    pp32768 75-80 / 71-87 (81 %): no clear gain, 4,096 kept.
  - Answers: KL against f32 (480 tokens: the prompt stays below the GEMM's minimum) prompt 0.00447 / max 0.268 / 98.1
    %, decode 0.00397 / 0.084 / 98.5 % (as before); 2,048 prompt tokens at `--chunk 2048`, mean / max / the same top
    token without near-ties: per tile 0.00672 / 0.626 / 98.4 %, the GEMM 0.00564 / 0.118 / 98.1 %. Golden base /
    short on Inkling and the 35B = baseline (golden's `--chunk 512` stays on the per-tile path).
  - Memory: ~0.5 MB a chunk token (`ARC_DUMP_BUFS`): ~1.8 GiB more at 4,096 than at 512 on Inkling 2 Mini, plus the
    expert GEMM's W8 area of 64 experts.
  - Discrete cards are unchanged (their chunk by memory: 8,192 on a B70, 4,096 on a B60, 2,048 on an A770 / B580).

- **2026-12-02, a split's GPU 0 is the best-linked card** (`zero/clrt.h` `link_order`, `src/gpu_order.h`; PR #120 by
  catduckgnaf, #113; `ARC_GPU_ORDER` the override). 3 x Arc Pro B50, Linux, driver 26.40, the driver's first card on
  PCIe 3.0 x4 (2.8 GB/s each way), the others on x8 (5.6); Ornith 35B-A3B Q4_K_M, `--bench-pp 512 --n 64`,
  `ARC_TP_P2P=0`:

  | GPUs | Driver's order (`ARC_GPU_ORDER=0,1,2`) | From the links |
  |---|---|---|
  | 3 | 1,336 / 70.3 tok/s | **1,378-1,390** / 67.9-69.5 (order 1,2,0) |

  Prompt +3-4 %, generation the same within noise; 2 GPUs order 1,0 (1,171 / 64.7). One GPU and iGPUs: the same
  device as before (the link timing runs only for `--gpus` above 1 on alike discrete cards). Not run on the laptop's
  GPU before merging (the user's call); `test_gpu_order` passes.

- **2026-12-02, the tool-call constraint's step shares the call so far** (`tools/tool_constraint.h`, PR #111 by
  catduckgnaf; `ARC_TOOL_PREFIX=0` the old check). Laptop (CPU), `test_tool_constraint` with the Qwen3.5-4B
  vocabulary, 400 steps a call, one whole-vocabulary step before / after:

  | Call | Before | After |
  |---|---|---|
  | Qwen, create_tasks (array of objects, 2,514 chars) | 6,254 ms | **153 ms** (41x) |
  | Qwen, search (enum, object, anyOf) | 552 ms | 39 ms (14x) |
  | Qwen, patch (escapes) | 638 ms | 71 ms (9x) |
  | Gemma, create_tasks (1,210 chars) | 4,182 ms | 835 ms (5x) |
  | Gemma, terminal | 141 ms | 33 ms (4x) |

  Answers: 829,395,480 verdicts compared with the reference check, 0 different; `tool_stream_test 3000` passes.

- **2026-12-02, split MoE attention by kv-head when the GPUs outnumber them** (`ARC_TP_ATT_KVSPLIT=1`, opt-in,
  multi-GPU only; PR #112 by catduckgnaf). The 35B over 3 GPUs: the first 2 GPUs hold one kv-head each with its
  q-heads, the third keeps one kv-head's shape and weights but skips the attention and adds zeros to the sum.
  3 x Arc Pro B50, Linux, driver 26.40, Qwen3.6 35B-A3B UD-IQ4_XS, `--gpus 3`, main 5350391 against the PR rebased
  on it, off and on alternated, a fresh process each:
  - off: logits byte for byte equal to main's (`--dump-logits`, 480-token prompt, `--n 32`);
  - KL against f32 (480 positions, near-ties < 0.08 left out), off / on: prompt 0.00397 / 0.00441, 98.5 / 98.7 %
    same top token; decode 0.00431 / **0.00447**, 98.3 / **97.8 %** (455 of 465): under the 98 % rule, so off by
    default;
  - Ornith 1.5 35B-A3B Q4_K_M (earlier head): 0.00967 off, 0.00997 on; 97.2 / 97.4 %;
  - 2 GPUs: no change (as many kv-heads as GPUs).

  | Prompt | Off: prompt / generation / GiB per GPU | On |
  |---|---|---|
  | 4K, `--n 16` | 2,159-2,163 / 58.3-58.4 / 6.80 | 2,078-2,092 (-3.5 %) / 46.6-63.5 (noisy) / 6.52 |
  | 64K, `--n 128` | 1,657-1,665 / 47.2-54.1 / 7.43 | **1,852 (+11 %) / 61.3-61.4 / 6.86** |

  Not checked under `ARC_TP_SIM` on the laptop before merging (the user's call).

- **2026-12-02, Inkling 2: two unused buffers no longer made** (`zero/engine_alloc.h` `lm_stream_alloc`: the
  layer-major residual stream `x_all_` not for Inkling, which never takes that path (`engine.h` forward); `msh_`, the
  shared expert's output, 64 bytes for Inkling, whose experts sum into `ink_mo_`; `zero/engine_slots.h`'s context
  estimate counts `x_all_` as it is made). Found with `ARC_DUMP_BUFS` (Inkling's buffers: ~535 KB a chunk token, 334
  of them `alloc_inkling`'s). Laptop, Inkling 2 Mini UD-IQ4_XS, the load line's GPU buffers (main / this; the expert
  cache 13.56 GiB, 100 %, in every row):

  | Chunk | ctx 4,096 | ctx 32,768 |
  |---|---|---|
  | 512 | 15.46 / 15.41 GiB | 16.44 / 16.29 |
  | 2,048 | 16.46 / 16.39 | 17.44 / 17.27 |
  | 4,096 | 17.64 / 17.54 | 18.78 / 18.57 |

  - Answers: golden base / short on Inkling, the 35B and the 4B = baseline (the other models' buffers as before).
  - Memory: 0.05-0.21 GiB less; the segment's part grows with the context (up to 16,384 rows at a server's).

- **2026-12-03, replay on by default on the B-series (Xe2-HPG, discrete with 16-lane XMX); `ARC_REPLAY=0` turns it
  off** (`zero/xe2/engine_xe2.h` `xe2_replay_default`, `zero/replay.h` `rp_default_on` / `rp_env(gpu)`, a per-GPU
  default; off on the A770 / Alchemist, the iGPUs and Xe-LP). The B60's numbers so far: neutral (the dense 27B 23.65
  -> 23.44 tok/s, within its spread), no fallbacks, bit for bit; the default is the working mechanism the step-waits
  design builds on (docs/design-step-waits.md). Laptop (not a B-series: the default does not apply there), golden
  base and short `--dump-logits`, every model:

  | Run | 4B, 9B, 27B, 35B, Inkling, Flash Next |
  |---|---|
  | switch unset | = the baselines (12 hashes): no replay, as before |
  | `ARC_REPLAY=0` | = the baselines |
  | `ARC_REPLAY=1 ARC_REPLAY_FORCE=1` | = the baselines; 15-16 steps replayed, 0 fell back on each, Flash Next with its expert cache's misses excepted (another kernel count: off after 8 steps, run as without replay) |

  - Speed: the B60 / B70 owners' tg A B B A, the default against `ARC_REPLAY=0`, asked.
  - Memory: the recorded lists (a few hundred KB) on the B-series.

- **2026-12-02, `ARC_REPLAY=1` (opt-in): one-token generation steps recorded once into mutable command lists and
  replayed, every model** (`zero/replay.h`, `zero/engine.h` `replay_family` / `zrt::RpScope`; the command-list replay
  plan's (b), written 11-24, first run here today). Laptop, correctness only (its launches are cheap): its driver lists
  `ZE_experimental_mutable_command_list` but the device reports mutable command flags 0x3e, without the
  kernel-arguments bit, so the runs force it (`ARC_REPLAY_FORCE=1`, a test switch); the argument updates then go
  through (none refused). `runz --dump-logits` against `ARC_REPLAY=0`, the exit line's counts:

  | Model | Golden base (512 + 16) | 128 generated tokens |
  |---|---|---|
  | Inkling 2 Mini UD-IQ4_XS | bit for bit; 15 replayed, 2 recorded, 0 fell back | bit for bit; 128 / 1 / 0 (12,384 arguments updated) |
  | Inkling 2 Mini Q4_K_M (bartowski) | bit for bit; 15 / 2 / 0 | bit for bit; 128 / 1 / 0 |
  | Qwen3.5 4B | bit for bit; 16 / 1 / 0 | bit for bit; 128 / 1 / 0 |
  | Qwen3.8 27B (MTP file) | bit for bit; 15 / 2 / 0 | bit for bit; 60 / 1 / 0 (its MTP drafts: the verification passes, 2-8 rows, run as without replay) |
  | Qwen3.6 35B-A3B | bit for bit; 16 / 1 / 0 | bit for bit; 128 / 1 / 0 |

  Also Inkling after a 512-token prompt with 128 generated: bit for bit, 127 / 2 / 0. A second recording follows a
  prompt chunk that frees or makes buffers (the exit line's "memory freed 1").
  - Speed on the laptop, Inkling tg128 after 512, off / on / on / off: 11.59 / 10.72 / 10.40 / 11.38 tok/s (-8 %):
    the 125H appends kernels cheaply; replay is for the discrete cards (replay_probe: a B60's launch -49 %, a B70's
    1.19 -> 0.57-0.63 us). Their owners measure it.
  - Not covered yet: drafting's verification passes (one recording per row count would; `RpScope` takes a key),
    DSpark, the profiler, split models. Each says so in one line.
  - Memory: the recorded lists (a few hundred KB).

- **2026-12-02, Inkling 2's decode attention in 32-lane sub-groups on Panther Lake (`ARC_INK_ATTN_DEC_SG`)**
  (`zero/kernels/ops_inkling.cl` `ink_attn_dec` `IAD_SG`: 4 values of D a lane, the 16-lane code unchanged;
  `zero/engine_inkling.h` `ink_attn_dec_sg`: 32 where `zrt::panther_lake()`, else 16; `=16` / `=32` force; the local
  size 32 x G, explicit). The user: "make sure to use simd32 for xe3 igpu"; the speed is for the B390 owners to
  measure. Checked on the laptop, which takes 32-lane sub-groups too:
  - Answers: 16 lanes bit for bit (golden base / short = baseline). 32 lanes another order of the dot's sums, against
    f32 token by token (`--kl-decode`, Inkling 2 Mini UD-IQ4_XS, KL mean / max / the same top token without
    near-ties):

    | Tokens | 16 lanes | 32 lanes |
    |---|---|---|
    | 480 | 0.00397 / 0.084 / 98.5 % | 0.00351 / 0.056 / 98.3 % |
    | 2,048 | 0.00636 / 0.211 / 98.1 % | 0.00629 / 0.439 (one position) / 98.2 % |

  - Spills, the users' ocloc 26.40 (`tools/kernel_isa.sh`), 4 keys ahead: ptl-h 0 at 16 and 32 lanes; bmg-g21 0 / 0;
    dg2-g10 0 / 35 scratch messages; mtl-h 0 / 45 (32 lanes at 2 keys: 0 everywhere). 32 is taken only on Panther
    Lake, where it does not spill; the laptop's forced 32 spills, so its speed there says nothing (attn_dec a token
    after 512: 8.4 at 16, 9.0 at 32 ms; after 4,096: 19.7 / 20.0). *Checked again 2026-12-04* (the ptl-h and bmg-g21
    zeros were read before `kernel_isa` counted Xe2's spills): `ink_attn_dec` 0 at 16 and 32 lanes on bmg-g21,
    bmg-g31, lnl-m and ptl-h, 128 and 256 registers, ocloc 26.40 and the Windows driver's compiler (driver 9175).
    The claim holds.
  - Memory: none.

- **2026-12-02, Inkling 2 on B-series (B580, Pro B50 / B60 / B70 / B65): four switches on by default; the decode
  attention on every GPU; Alchemist's GU2 for generation only** (`zero/xe2/engine_xe2.h` `ink_bseries`: a discrete
  card with 16-lane XMX running Inkling; `ARC_INK_ATTN_PP`, `ARC_INK_ATTN_DEC`, `ARC_INK_CTRL_TILE` and
  `ARC_INK_MOE_GEMM` as their `=1`; `ARC_INK_DOWN_TILE` and `ARC_MOE_GU2` stay off there; `=0` turns each off; the
  start lines say "B-series"). hb12za45b-collab's Pro B70, Linux, Inkling 2 Mini Q4_K, release 2026.12.01.03, issue
  #117 ([results](https://github.com/rizagp/inferzero/issues/117#issuecomment-7319564587) and the next comment),
  pp4096 / tg128 tok/s:

  | | pp4096 | tg128 |
  |---|---|---|
  | Defaults before | 448 | 17.3 |
  | `ARC_INK_ATTN_PP=1` alone | 657 | 17.3 |
  | `ARC_INK_ATTN_DEC=1` alone | 448 | 39.6 |
  | `ARC_INK_CTRL_TILE=1` alone | 474 | 17.3 |
  | `ARC_INK_MOE_GEMM=1` alone | 562 | 17.2 |
  | `ARC_INK_DOWN_TILE=1` alone | 448 | 17.3 (neutral: off) |
  | `ARC_MOE_GU2=1` alone | 422 | 17.3 (-6 % prompt: off) |
  | **The four (now the default)** | **1,062** | **39.4** |
  | The four + DOWN_TILE + GU2 | 1,059.5 | - |
  | The four, after a 32K prompt | 527 | 29.8 |

  - `gemm_check` on that card: 1,187 ok, 0 not ok.
  - The decode attention is on by default on every GPU kind now (iGPUs and Alchemist before). It costs its parts
    buffer, 6.4 MB on Inkling 2 Mini, where it was off.
  - Alchemist: `ARC_MOE_GU2` back to the iGPUs' rule (chunks of up to 8 rows). In prompt chunks the per-tile form with
    it was 6 % slower on the B70; on Alchemist the expert GEMM (on by default) takes the prompt's experts anyway.
  - Answers: the switches' own forms, KL-checked on the laptop when they were added. The iGPU path is untouched:
    golden base / short on Inkling as before.

- **2026-12-02, Inkling 2's decode attention: keys loaded 4 at a time, the KV cache per KV head**
  (`zero/kernels/ops_inkling.cl` `ink_attn_dec` `IAD_KB`, `ink_kv_store` and every reader of the cache;
  `zero/engine_inkling.h` `ARC_INK_ATTN_DEC_KB`, default 4; `ink_ring_segs` for the server's snapshots). The cache is
  `[kv head][position][128]` (as `ops_attn_g.cl`'s), so a head's keys are one run; the loop loads 4 keys' K / V rows,
  then does their steps in the same order with the same sums. A probe first: with the K / V loads skipped (timing
  only), the attention after 4,096 tokens took 11.1 ms of its 26.7: the loop waited on each key's load. The layout
  alone changed nothing measurable (26.6 -> 26.35 ms). Laptop, Inkling 2 Mini UD-IQ4_XS, `runz --bench-pp N --n 32
  --prof-gen`, `ink_attn_dec` ms a token (its share of the measured bandwidth), one key a time / 4:

  | Prompt | `ARC_INK_ATTN_DEC_KB=1` | 4 (default) | 8 |
  |---|---|---|---|
  | 512 | 11.5 / 12.1 (15-16 %) | 8.5 / 8.9 (19-20 %) | 13.4 (spills) |
  | 4,096 | 29.2 / 26.4 (16-18 %) | 19.7 / 19.8 (22-24 %) | 29.2 (spills) |
  | 16,384 | 45.0 (23 %) | 32.1 (35 %) | - |

  - Answers: bit for bit. Golden base / short on Inkling equal the baseline at 1, 2, 4 and 8, and with every
    attention form main's hashes (`ARC_INK_ATTN_QB=1`, `ARC_INK_ATTN_PS=1`, the decode and prompt attention off).
  - Spills: `ink_attn_dec` spills 0 at 1, 2 and 4; 8 spills 2,656 bytes (not used).
  - Memory: none (the same cache bytes in another order).
  - The step times move with the laptop's state (95-135 ms in these runs), so the token's gain is the kernel's:
    ~3 ms a token at 512, ~10 at 4K, ~13 at 16K.

- **2026-12-02, Inkling 2 on Alchemist (A770 / A750 / A580): six switches on by default** (`zero/xe2/engine_xe2.h`
  `ink_alch`: a discrete card with 8-lane XMX running Inkling; `ARC_INK_ATTN_PP`, `ARC_INK_ATTN_DEC`,
  `ARC_INK_DOWN_TILE`, `ARC_INK_CTRL_TILE`, `ARC_MOE_GU2` and `ARC_INK_MOE_GEMM`, each as its `=1`; `=0` turns each
  off; the start lines say "Alchemist"). Two owners' A770s, issue #117, release 2026.12.01.03, `--bench-pp 4096 --n
  128`, pp4096 / tg128 tok/s:

  | | Defaults before | The five switches `=1` | The five + `ARC_INK_MOE_GEMM=1` (now the default) |
  |---|---|---|---|
  | lact-lab, Windows 11, PCIe 4.0 x16, UD-IQ4_XS ([results](https://github.com/rizagp/inferzero/issues/117#issuecomment-7317936844)) | 252.4 / 10.67 | 417.6 / 18.56 | **835.6 / 18.46** (3.3x / 1.7x) |
  | casteng, Ubuntu 26.04, ISTA-DASLab GSQ-RCO IQ3_S ([results](https://github.com/rizagp/inferzero/issues/117#issuecomment-7318784258)) | 312.9 / 11.84 | 417.4 / 23.36 | **868.0 / 23.62** (2.8x / 2.0x; llama.cpp ~20 tg there) |

  - The expert GEMM's first prompt pass is slow in both runs (run 0 263.1 and 361.8 tok/s against 835.6 and 868.0):
    its kernels compile on first use. They are kept in the kernel cache (`%USERPROFILE%\.inferzero\kernels`,
    `~/.inferzero/kernels`), so a later start loads them instead of compiling; that a later start's first pass is
    fast is not measured yet (asked on #117).
  - Spills, lact-lab's logs: with the defaults before, 4 forms of `moe_gateup_q` and one of `moe_rg` spill (416-1,600
    bytes); with the six on, none of the expert kernels do. The 3 forms of the dense `gemm` (QTYPE 102 / 103, 736-1,920
    bytes at 256 registers) spill in every run, unchanged.
  - Answers: these are the switches' own forms, KL-checked on the laptop when they were added (attn-pp, attn-dec,
    down-tile, ink-moe-gemm rows below; ctrl-tile and GU2 bit for bit). The iGPU path is untouched: golden base /
    short on Inkling as before.
  - Memory: the expert GEMM's W8 area of 64 experts, as with `ARC_INK_MOE_GEMM=1` (its start line).
  - B-series keeps its defaults until its owners post on #117.

- **2026-12-01, Inkling 2's controllers in prompt chunks as a tiled product, on by default on integrated GPUs
  (`ARC_INK_CTRL_TILE`)** (`zero/engine_inkling.h`, `zero/kernels/ops_inkling.cl` `ink_ctrl_fused_t`: chunks of more
  than 8 rows, 16 rows x 16 outputs a work-group, the weights and low-rank rows staged in local memory; `=0` off; `=1`
  on discrete cards too, not measured there yet). Laptop, Inkling 2 Mini UD-IQ4_XS, `runz --bench-pp N --n 1`:
  - pp512, off / on / on / off: 102.4 / 119.9 / 119.9 / 102.6 tok/s (+17 %); `--prof`: `ink_ctrl_fused` 985.9 -> 271.5
    ms of 5,011 -> 4,283 ms (19.7 -> 6.3 %).
  - pp4096, off / on / on / off: 60.4 / 66.1 / 66.1 / 60.6 tok/s (+9 %). Both measured before attn-pp's prompt
    attention was the default.
  - Again on today's defaults (release 2026.12.01.03: attn-pp, attn-dec, down-tile on), `ARC_INK_CTRL_TILE=0` /
    default / default / `=0`: pp512 128.6 / 157.4 / 157.2 / 128.7 tok/s (+22 %), pp4096 109.0 / 128.8 / 128.6 / 108.9
    (+18 %). The faster attention leaves the controller a larger share of the prompt.
  - Answers: bit for bit (golden base / short on Inkling at the default, with it on and off; the 35B unchanged): the
    same sums in the same order.
  - Spills: `ink_ctrl_fused_t` spills 0.
  - Memory: none.

- **2026-12-01, two more forms of Inkling 2's prompt attention, both opt-in: keys in slices (`ARC_INK_ATTN_PS=S`) and
  query blocks (`ARC_INK_ATTN_QB=1`)** (`zero/engine_inkling.h`, `zero/kernels/ops_inkling.cl` `ink_attn_ps` /
  `ink_attn_qb`; ahead of the default form, `ink_attn_pp`, when set). Laptop, Inkling 2 Mini UD-IQ4_XS, `runz
  --bench-pp N --n 1`, the default / PS / QB / QB / PS / the default:
  - pp512: 127.6 / 124.1 / 121.1 / 121.1 / 124.3 / 128.2 tok/s; pp4096: 108.9 / 94.6 / 93.4 / 93.5 / 94.6 / 109.0. Both
    slower than the default form (PS -3 % / -13 %, QB -6 % / -14 %).
  - Answers, KL against f32 (480 tokens of USAGE.md, one chunk): PS mean 0.00394, max 0.051, the same top token without
    near-ties 98.1 %; QB 0.00361, 0.077, 97.6 % (under the 98 %). At 2,048 tokens in one chunk: PS 0.00562, max 0.292
    (pos 1139), 97.9 % (under the 98 %). Neither passes at every length, and the default form is faster: both stay
    opt-in. Unset: the default's hashes (Inkling base 17960EF0B12E160B).
  - Spills: `ink_attn_ps` and `ink_attn_qb` spill 0.
  - Memory: none.

- **2026-12-01, Inkling 2's prompt attention one sub-group a row and query head, on by default on integrated GPUs
  (`ARC_INK_ATTN_PP`)** (`zero/engine_inkling.h`, `zero/kernels/ops_inkling.cl` `ink_attn_pp`: chunks of more than 8
  rows; `=0` off; `=1` on discrete cards too, not measured there yet). Laptop, Inkling 2 Mini UD-IQ4_XS, `runz
  --bench-pp N --n 1`, off / on / on / off:
  - pp512: 102.4 / 128.7 / 128.7 / 102.6 tok/s (+26 %); pp4096: 60.0 / 109.0 / 108.9 / 60.0 tok/s (+82 %).
  - Answers: KL against f32 (480 tokens of USAGE.md, the prompt path, one chunk of 480 rows): mean 0.00370 -> 0.00447,
    max 0.149 (pos 126) -> 0.268 (pos 126, where the per-tile experts' error is too), the same top token without the
    reference's near-ties 454 / 463 (98.1 %) both; positions over 0.015: 20 -> 31. Within the rule, closer to its
    edge than before. At length (the same text, 2,048 tokens in one chunk of 2,048 rows, its own f32 reference): mean
    0.00564 -> 0.00672 (+19 %, as at 480), max 0.262 (pos 1573) -> 0.626 (pos 1139), the same top token without
    near-ties 1934 / 1970 (98.2 %) -> 1938 / 1970 (98.4 %), positions over 0.015: 169 -> 219. Within the rule at length.
    (`ARC_INK_ATTN_PS=1`, attn-split's form, at 2,048: mean 0.00562, max 0.292 (pos 1139), 97.9 %: under the 98 %.) Generation untouched (its KL and the short prompt's hash unchanged). Off: bit for bit. Golden's
    Inkling base on an iGPU changes with it: 31C1A57CB066A453 -> 17960EF0B12E160B (`=0` the old one).
  - Spills: `ink_attn_pp` spills 0.
  - Memory: none.

- **2026-12-01, Inkling 2's decode attention with the keys split over many work-groups, on by default on integrated
  GPUs (`ARC_INK_ATTN_DEC`)** (`zero/engine_inkling.h`, `zero/kernels/ops_inkling.cl` `ink_attn_dec`: up to 8 rows,
  generation and DSpark's verification; `=0` off; `=1` on discrete cards too, not measured there yet). Laptop, Inkling 2
  Mini UD-IQ4_XS, `runz --bench-pp N --n 128` with one prompt pass, generation after the prompt:
  - after 4,096 tokens, off / on / on / off: 6.99 / 9.22 / 9.56 / 7.79 tok/s (+27 %; median step 142 / 108 / 104 / 128
    ms);
  - after 16,384 tokens, off / on: 5.17 / 8.13 tok/s (+57 %; median step 194 / 123 ms).
  - Answers: KL against f32 token by token (480 tokens of USAGE.md, `--kl-decode`): mean 0.00346 -> 0.00397, max 0.051
    (pos 116) -> 0.084 (pos 49), the same top token without the reference's near-ties 455 / 463 (98.3 %) -> 456 / 463
    (98.5 %). Off: bit for bit (golden base / short on Inkling and the 35B). Golden's Inkling hashes on an iGPU change
    with it: base DE5E8415DE35CD96 -> 31C1A57CB066A453, short 3501F8CDC91475A1 -> BBF74B17EED343AA (`=0` the old ones).
  - Spills: `ink_attn_dec` spills 0.
  - Memory: 6.4 MB (its chunk parts and counters, made at load where it is on).

- **2026-12-01, Inkling 2's prompt experts through decode + the int8 GEMM, opt-in (`ARC_INK_MOE_GEMM=1`)**
  (`zero/engine_moe.h`: per layer, chunks of more than `ARC_INK_MOE_GEMM_MIN` rows (256), gate / up and the down
  projection; NVFP4 in the GEMM's Q8_16 form, exact per 16; the other per-32 types as Q8_0, the rest W8). Laptop,
  Inkling 2 Mini UD-IQ4_XS (NVFP4 experts in layers 0-19; every layer 0-23 took it), against today's default (the down
  projection per tile), `runz --bench-pp N --n 1`, off / on / on / off:
  - pp512: 100.0 / 91.8 / 87.0 / 100.9 tok/s (about -10 %); pp4096: 60.0 / 60.0 / 60.0 / 60.4 (no change). On DP4a the
    per-tile kernels are as fast; it stays opt-in, for the XMX cards to measure (the GEMM on XMX).
  - Answers: KL against f32 (480 tokens of USAGE.md, the prompt path, one chunk of 480 rows): mean 0.00370 -> 0.00347,
    max 0.149 (pos 126) -> 0.053 (pos 126), the same top token without the reference's near-ties 454 / 463 (98.1 %) ->
    457 / 463 (98.7 %). Off: Inkling's base equals the default's (DE5E8415DE35CD96), short and the 35B their baselines.
    Generation untouched (the short prompt equal with it on).
  - Spills: none new (the GEMM tile forms spill 0).
  - Memory: the W8 area of 64 experts (the start line), with it on.

- **2026-12-01, Inkling 2's prompt expert down projection per tile, on by default on integrated GPUs
  (`ARC_INK_DOWN_TILE`)** (`zero/engine_moe.h`: chunks of more than 8 rows take `moe_down_q` instead of `moe_rg`;
  `ARC_INK_DOWN_TILE=0` off; `=1` also where XMX is off or the down experts are NVFP4 on a discrete card, not measured
  there yet; `ARC_MOE_RG_MIN` set decides instead). Laptop, Inkling 2 Mini UD-IQ4_XS (NVFP4 experts in layers 0-19,
  so these are the NVFP4 path's figures: exact per 16 instead of `moe_rg`'s fold per 32), `runz --bench-pp N --n 1`,
  off / on / on / off:
  - pp512: 67.5 / 96.4 / 93.9 / 66.0 tok/s (+43 %).
  - pp4096: 44.5 / 54.5 / 57.2 / 46.6 tok/s (+23 %).
  - Answers: KL against f32 (ref_forward, 480 tokens of USAGE.md, the prompt path, one chunk of 480 rows): mean 0.00353
    -> 0.00370, the same top token without the reference's near-ties 452 / 463 (97.6 %) -> 454 / 463 (98.1 %), max
    0.040 (position 24) -> 0.149 (position 126). The max is the per-tile kernels' own: main with every chunk per tile
    (`ARC_MOE_RG_MIN=1000000`) gives the same numbers, and the 35B-A3B's generation, per tile already, has 0.161 at one
    position (docs/gemm-inventory.md). Switch off: bit for bit (golden base / short on Inkling and the 35B).
    Generation's kernels are not touched (the short prompt's logits equal main's with it on).
  - Spills: with it on `moe_rg`'s form (768 bytes) is not built; the per-tile forms it takes spill 0.
  - Memory: none. Golden's Inkling base hash on an integrated GPU changes with it (8C9B0CF29F635EFC ->
    DE5E8415DE35CD96); `ARC_INK_DOWN_TILE=0` gives the old one.

- **2026-12-01, the MoE expert tiles in two passes over K on iGPUs for up to 8 rows (`ARC_MOE_GU2`)**
  (`zero/engine_moe.h`, `zero/kernels/decode_moe.cl` `-DGU_TWO`: the gate's sums, then the up's, `ARC_MOE_GU_MC` slots
  a pass). On by default on an integrated GPU for 8 rows or fewer; `ARC_MOE_GU2=0` off, `=1` every chunk. Laptop,
  `runz --bench-pp 512 --n 128`, off / on / on / off:
  - Inkling 2 Mini UD-IQ4_XS: tg128 9.00 / 9.00 / 9.05 / 9.05 tok/s, pp512 67.2 / 66.5 / 68.4 / 69.3: no change.
    `--prof-gen`: `moe_gateup` 599.6 -> 595.1 ms, `moe_down` 336.7 -> 335.3 ms of 3.1 s.
  - Qwen3.6 35B-A3B UD-IQ4_XS: tg128 21.95 / 21.76 / 22.02 / 22.05, pp512 541.8 / 538.9 / 542.8 / 539.8: no change.
  - Spills (`runz --spill-scan --spill-depth 0`, main against this): the 35B's spilling kernel forms 9 -> 5 (3 with
    `=1`), Inkling's 14 -> 5 (1 with `=1`); every expert tile form that spilled builds with `-DGU_TWO` and spills 0.
  - Answers: bit-identical. Golden's base and short `--dump-logits` on the 4B, the 35B and Inkling with the switch off,
    at its default and at `=1` all equal main's baseline (2026-12-01, 347b454); the log lines show `-DGU_TWO` built (TM
    4 and, with `=1`, 16).
  - Memory: none.
  - Not measured: the other integrated GPUs (Arc 140T, 140V, B390, Iris Xe, the Xe-LPG desktops). The default changes
    their generation build too, bit-identically, at a speed their next kit files will show.
  - Also in this change: `ARC_MOE_GRF=256` gives the down projection's prompt tiles (TM 8 / 16) 256 registers too, as
    gate / up had them; not measured here (the default is 128).

- **2026-11-30, the Arc 140T preset: `ARC_140T_BIG` on by default** (`zero/xe2/engine_xw.h` `p140_big_env`; the user,
  "make ARC_140T_BIG the default"; `ARC_140T_BIG=0` turns it off). The preset's prompt GEMMs take the big tile with
  PascalSoftwares' sweep settings: 32 x 32, 4 x 8 sub-groups, `EPI2`, `PTR`, one chunk a stage, `ARC_GEMM_RG` 2 from
  2K tokens and 8 below. Bit for bit, checked at start like every big-tile form. Measured on contributors' 140Ts, not
  on the laptop, opt-in against off:
  - PascalSoftwares (#5, Windows, driver 8864), the 27B IQ3_S: pp4096 405.0 -> 469.9 tok/s (+16 %), pp512 247.8 ->
    268.8 (+8.5 %), the same logits.
  - mejoudeh (#84, Core Ultra 255H, Windows, driver 9030), the 27B Q4_K_S: +13 % at 4K, +14 % at 8K. Gemma 4 mxfp4
    unchanged (174 / 175, 204 / 208): the preset doesn't take it.
  - tof06 (#11, Core Ultra 285H, Linux, driver 26.40): 329.6 -> 357.7 (+8.5 %). The big tile alone was -7 % and
    `EPI2` alone -3 %, so the pair is the gain. Generation was unchanged in every run (5.23-5.26 tok/s): only the
    prompt GEMMs change.
  - Laptop (the 125H, no XMX: it never takes the preset): the golden base hashes equal the earlier full run's, so
    the iGPU path is untouched.

- **2026-11-27, serverz warms up split models too** (`tools/server_load.h`, `zero/engine.h`; the user: "maybe we need
  to add warm up for all gpus", zchef2k's first request ~15 s on 2 x A770 with `--split layer`, #102).
  - **The change:**
    - The warm-up (`warm_up_once`) runs for `--gpus N`, both splits. Its `forward` / `reset` calls are mirrored on
      every shard (at once) or stage (in turn), each building its own GPU's kernels.
    - A split's marker adds its shape: `|tpN|` + the hash of tp.cl, or `|ppN|` + every stage's layers and GPU kind.
      It is empty on one GPU, so the one-GPU marker is unchanged.
    - The line ends ", on N GPUs" for a split.
  - **Checks on the laptop**, serverz with the 4B under `ARC_TP_SIM=1`, `--ctx 4096`, fresh starts, one greedy chat
    request (48 tokens, logprobs top 5). main (a901620, no warm-up on splits) against the branch, then the branch again
    (its marker set):

    | Split | First request: main / branch / branch again | Second request | Warm-up line | Logprobs (all three) |
    |---|---|---|---|---|
    | `--gpus 2` | 3.82 / 3.06 / 3.08 s (an earlier pair: 5.17 / 3.11) | 2.91-2.96 s | 1.7 s, on 2 GPUs | 432875BD1502D91C |
    | `--gpus 3` | 3.65 / 3.32 / 3.52 s | 3.15-3.27 s | 1.8 s, on 3 GPUs | B9893D799EFDF8F1 |
    | `--gpus 2 --split layer` | 3.07 / 2.67 / 2.68 s | 2.57-2.61 s | 1.5 s, on 2 GPUs | 6EA7250170685100 |
    | one GPU | 2.91 / 2.51 / 2.51 s | 2.40-2.42 s | main's run warmed; the branch found its marker | 6EA7250170685100 |

  - **What the laptop's numbers show:** the first request's answer is the same with the warm-up, and its time comes near
    the second's. The laptop's kernels were already compiled in its cache, so its gain is only the first use in a
    process. The compile case after an update (zchef2k's ~15 s) is for 2 x A770 to confirm.
  - Load time: +0.5-1.5 s for the warm-up's full pass, once after an update; later starts run its short pass, as on one
    GPU.
  - Memory: unchanged.

- **2026-11-27, fixes from the Researcher's review of the day's changes** (`zero/engine.h`, `engine_load*.h`,
  `engine_stream.h`, `engine_drafters.h`, `engine_inkling.h`, `scripts/pc-kinds.ps1`).
  - **The changes:**
    - `GpuWeight::host` is set at every `upload_padded`, not only in `make_weight`, and views take their stack's flag.
      Missed before: the DeltaNet qz stack and its views, Gemma's weights and output head, the Qwen output head, the
      drafter heads, Inkling's stacks, and the MoE router + shared gate / up stack.
    - `ARC_HOST_GEMV_MB`'s default is decided per GPU at each call. It was decided once a process, from the first GPU.
    - `ARC_GEMV_GU` leaves host weights to the split path.
    - The automatic `ARC_XBUF` rule runs on discrete cards only.
    - `ARC_GV_SMALL=2` respects `ARC_GV_K4=0`.
    - The Windows launcher maps PCI IDs 0x7D51 / 0x7DD1 to the 140T.
    - The host-memory start line says how the one-token GEMVs run.
  - **Checks on the laptop** (iGPU, so the piece size defaults to 0 there), logits after 480 prompt tokens + 16
    generated, against main (254bee8), all bit-identical:
    - 4B FD80019BB2B03363;
    - 9B AC0566D93FEBB567;
    - 35B 3C82741014675164 on one GPU, and BC64319553885402 on two shards (`ARC_TP_SIM=1 --gpus 2`);
    - 4B with `ARC_HOST_WEIGHTS_GB=1.2`: FD80019BB2B03363, also with `ARC_HOST_GEMV_MB=1`.
  - **What the flag fix changes (4B, 1.2 GiB forced into host memory, `ARC_HOST_GEMV_MB=1`, `--prof-gen`, 32 tokens):**
    - The output head now runs in pieces: 32 → 16,448 launches, 273.5 → 461.8 ms. Every other kernel's launch count is
      unchanged. Before this fix the head escaped the split, as one long launch over host memory: the case #99 guards
      against.
    - Token step: 67.1 → 74.4 ms (two runs: 74.4, 74.5), from those launches.
    - The DeltaNet qz stack (the 4B's UD file mixes types and has none; the 27B GSQ IQ3_S has it), 3 GiB forced
      into host memory, `ARC_HOST_GEMV_MB=1`, 16 tokens: `gemm_qkvz` 208 → 2,560 launches (135.0 → 187.3 ms),
      `lm_head` 16 → 10,928; token step 299.4 → 321.6 ms. Logits after 480 tokens + 8 equal main's
      (E809E8C622634FD7).
    - Not a cost on iGPUs, where the default is one launch. A discrete card's default (4 MB) gives about a quarter as
      many pieces; its speed is measured on users' cards.
  - Memory: unchanged.

- **2026-11-27, a hand-set expert RAM tier capped to the safe room; ignored on iGPUs** (`zero/engine_stream.h`; the
  user: "ARC_XRAM_GB as big as possible when ARC_XBUF is active").
  - **The change:**
    - Windows: a hand-set tier above the room (the automatic size's: budget less use and 4 GiB, a split budget / N less use
      and 8 GiB, / N) is capped to it, with one line from GPU 0. It was only a warning before (#82), and manoreken2's
      serverz with ARC_XBUF and a hand-set ARC_XRAM_GB hung or ran out of memory (his sweep: 47 GiB a GPU runs, 48 hangs).
    - Linux, a split model: the 32 / 128 GiB caps. A budget read as 0 counts as unknown.
    - The tier is set before xbuf_auto reads ram_cap(), so the rule sees the capped size.
  - **Checks on the laptop**, a test build letting the iGPU through the cap (its budget reads 0 there, so the room was 0
    and the tier none). The 35B's logits equal main's (c35a301):
    - one GPU: 3C82741014675164, with `ARC_XRAM_GB=64`, and with `ARC_XRAM_GB=64 ARC_XBUF=1`;
    - two shards (`ARC_TP_SIM=1 --gpus 2`): BC64319553885402, with and without ARC_XBUF.
  - **A GPU hang in testing:** a second test build, with a 0 budget taken as unknown, gave the iGPU a 14.7 GiB pinned
    tier beside 17.4 GiB of GPU buffers on 32 GB, and the run with ARC_XBUF=1 hung the GPU (moe_quant, 07:08 UTC; the
    marker set, no GPU runs until a restart). From it: an iGPU now ignores a hand-set tier, which main still takes.
  - **After the restart, this build** (no iGPU bypass), the 35B with `ARC_XRAM_GB=64`: the iGPU ignores it with one line
    (GPU 0's, also on two shards), and the logits equal main's on one GPU (3C82741014675164, also with `ARC_XBUF=1`) and
    on two shards under `ARC_TP_SIM=1 --gpus 2` (BC64319553885402, also with `ARC_XBUF=1`). No hang; the old marker
    cleared itself.
  - **Not run yet:** the cap itself, a hand-set size above the room on a discrete card. It is compiled but has not run
    on a discrete GPU, since the laptop's iGPU now ignores a hand-set tier. manoreken2's runs, asked on PR #100, are the
    check for it.

- **2026-11-27, `ARC_XBUF` decided at load when not set** (`zero/engine_stream.h` xbuf_auto, `zero/expert_store.h`
  reopen_buffered; the user: "only when needed then, like in manoreken2's DeepSeek").
  - **The rule:** on when this GPU's experts (xcache all_bytes) exceed its expert cache plus its RAM tier, and free RAM
    (GlobalMemoryStatusEx / MemAvailable) less every GPU's tier and 8 GiB is at least 16 GiB. The file is opened
    unbuffered as before and, when the rule says so, opened again through the cache before the cache's warm-up, while no
    read is in flight. One start line: the file, cache + tier and free RAM in GiB (a split model: summed over its GPUs,
    each deciding for its own share), and the choice. `ARC_XBUF=1` / `0`: forced as before.
  - **What it turns on:** manoreken2's DeepSeek-V4.1-Flash Q8_K_XL on 4 x B60 (268.95 GiB of experts against ~46 GiB of
    tier a GPU): pp8192 64.0 / 63.2 -> 95.8 / 96.2 tok/s, TG4096 16.3 / 16.5 -> 15.8 / 15.9 (PR #100, ARC_XBUF=1).
  - **What it leaves off:** hansong80's 2 x A770 / 96 GB / the 35B (its caches and tier hold every expert; A B B A the
    same speed once warm). The laptop's 35B: "expert file 14.7 GiB, GPU cache + RAM tier 14.7 GiB, free RAM 17.0 GiB:
    reads unbuffered", logits unchanged (F354268F...). Inkling 2 Mini UD-Q8_K_XL: 15.3 / 15.3 GiB, off.
  - **The reopen path:** no model on the laptop (32 GB) reaches the rule's on side, every one's experts fitting its
    cache. A test build with the condition at `>=` and no RAM floor took it on the 35B ("reads through the OS file
    cache"): the logits equal `ARC_XBUF=0`'s (F354268F...).
  - **The laptop's 35B with `ARC_XBUF=1` forced** (32 GB RAM, `--bench-pp 4096 --n 128`, cold = after ~32 GB of other
    files read through the cache), for the RAM it takes: on / off alternated, pp4096 771-800 / 779-800 tok/s, tg128
    19.08-21.38 / 19.27-20.99, experts 100 % hit in every run. Commit charge 14.7-14.9 of 46 GiB throughout. Pages input
    up to ~530,000-625,000 a second with it (the 15.8 GB file read through the cache at load) against 2,400-90,000
    without. Lowest available RAM 2.4-3.7 against 3.4-3.8 GiB. No paging, no speed lost.

- **2026-11-27, `ARC_XBUF=1` (opt-in): the expert file through the OS file cache** (`src/platform.h` AsyncFile::open's
  `buffered`: no FILE_FLAG_NO_BUFFERING / O_DIRECT, no O_DIRECT probe; `zero/expert_store.h` reads it once at open, one
  start line). manoreken2's PR #100, merged with our own text.
  - **manoreken2:** DeepSeek-V4.1-Flash-1017 UD-Q8_K_XL, 4 x Pro B60, 1 TB RAM, Windows, A B B A
    (20261127b_runz_abba.txt): pp8192 (run 2) 64.0 / 63.2 -> 95.8 / 96.2 tok/s, TG4096 16.3 / 16.5 -> 15.8 / 15.9. The
    NVMe drive stays mostly idle with the switch, where without it it reads the same file over and over.
  - **hansong80:** 2 x A770 (16 GB each), 96 GB RAM, Qwen3.6-35B-A3B UD-IQ4_XS (14.7 GiB of experts, 81 % in the cards'
    caches, the rest in the RAM tier), `--bench-pp 4096 --n 64`, A B B A: pp 2,762.0 / 2,767.5 / 2,762.9 / 2,761.0;
    tg64 36.92 (the first, cold run: 1,309 expert misses) / 45.56 / 45.86 / 45.62. No gain where the experts already fit.
  - **The laptop:** the 35B UD-IQ4_XS (experts streamed from the SSD), 480 tokens of USAGE.md + 32 generated. Logits the
    same bit for bit on main, the merge, and the merge with `ARC_XBUF=1` twice (F354268F...); tg32 20.38 / 20.96 /
    21.16 / 21.02 tok/s.
  - Opt-in: a tier record is also held in the file cache (RAM counted twice), and generation was ~3 % lower on the
    B60 box. Linux (page cache, O_DIRECT off) not measured.

- **2026-11-27, `ARC_GV_SMALL=1` / `2` (opt-in, a test): small Xe-LPG iGPUs' GEMV choices** (`zero/engine.h`
  gemv1_rows). Only on an iGPU without XMX that is Xe-LPG with at most 640 hardware threads (`ARC_GV_SMALL_ANY=1`: any
  iGPU, for testing).
  - **The modes:** `1` runs gemv's matrices of up to 65,536 rows at 4 rows a sub-group; `2` also takes every Q4_K / Q5_K
    matrix through gemv_v.
  - **The evidence:** jac2424's 64-EU Arrow Lake-S (#97, Linux 26.40), where `ARC_GEMV_ROWS=4` gave tg64 10.10 -> 11.47
    (+13.6 %) and the tall Q5_K through gemv_v read 38-41 GB/s against Q4_K's 25-28 through gemv.
  - **On the laptop** (112 EUs, forced with `_ANY`), the 9B tg64: off 12.15 / 12.45 tok/s, `1` 11.76, `2` 11.52, so not
    for GPUs this size. The logits are bit for bit the same in all four (BD727501...).
  - To be measured on the 64-EU part before any default.

- **2026-11-27, one-token GEMVs over host-memory weights in row pieces on discrete cards** (`zero/engine.h` matmul1,
  GpuWeight::host set in load_weight; #99).
  - **The report:** LukaszBrzyszkiewicz's Arc A380, the 4B at `--bench-pp 131072 --must-fit`, 0.43 GiB of the weights in
    host memory. dmesg showed "GPU HANG ... context reset" at the first generated token (also with `--n 1`), and our
    marker named gemv_v.
  - **The change:** for a matrix that plan_tight put in host memory, the GEMV runs in pieces of whole row groups, each
    reading at most `ARC_HOST_GEMV_MB` (default 4 on discrete cards, 0 = off on iGPUs). Each piece is the same kernel on a
    view of its rows (c_off moved), so each row's sum is unchanged.
  - **A caveat:** the A380 runs `ARC_BATCH=64`, so the marker's last kernel is the last one recorded in a list of up to
    64, not necessarily the one that hung. If the hang stays, another kernel of that token is next.
  - **Checks on the laptop:** `ARC_HOST_WEIGHTS_GB=1.2` forces layer matrices into host memory. With
    `ARC_HOST_GEMV_MB` default (forced on, a test build), 0 and 1, the 4B's logits equal main's (57967119...), and the
    launches split (gemm_down 1,024 -> 2,144 over 32 tokens). The cost here: 53.1 -> 56.7 ms a token. An iGPU's host
    memory is its own DRAM, so the default leaves iGPUs at one launch.

- **2026-11-27, decode_w8_sb's Q5_K requantization unrolled** (`zero/kernels/decode.cl`, W8RQ_UNROLL; #101). A Pro B70
  (hb12za45b-collab, 2026.11.26.03, the 27B, `--prof` at 4K) showed decode_w8 at 0.71 ms a launch on a Q4_K_M file and
  7.26 / 6.81 ms on Q5_K_M / UD-Q4_K_XL (Q5_K-heavy). Fitting 4K against 16K, the fixed cost per pass was decode_w8
  (1.17 s vs 1.31 s on the UD file).
  - **Not a spill:** decode_w8_sb is spill-free for Q4_K and Q5_K on bmg-g31 / bmg-g21 / mtl / dg2-g10 / tgllp (ocloc
    26.40), and Q5_K and Q4_K take the same kernel. The difference is in the compiled loops. Q5_K: 17 branches against
    Q4_K's 7, and 124 indirect register accesses against 83 on bmg-g31 (59 / 27 on mtl). Its loops stayed rolled, so wv /
    fs / fm / am were indexed at run time.
  - **The fix:** every loop of the requantization unrolled for Q5_K only. bmg-g31: 0 indirect accesses; no spill on any
    of the five devices. Unrolled, Q2_K / Q4_K spilled (8-16 registers on bmg, mtl, dg2, tgllp), so they keep their
    code and their builds are unchanged.
  - **Checks:** logits bit for bit against main (2c86eb4) over 480 tokens + 32 generated: the 9B (Q5_K decoded just in
    time) with H8 BD727501... and with `ARC_H8=0` 2F892F5C...; the 4B 57967119....
  - **Speed** on the laptop, the 9B UD-Q4_K_XL, `--bench-pp 4096 --n 0 --prof`, `ARC_PROF_W8TYPE=1`, two alternated
    rounds: decode_w8_Q5_K 149.3 / 149.1 -> 42.6 / 39.3 ms (43 launches), Q4_K 383 / 363 -> 383 / 361 (unchanged); the
    prompt in round 2 478.8-483.1 -> 482.5-488.9 tok/s (round 1's first branch pass compiled the kernel). The B70's
    gain to be measured there.

- **2026-11-26, drafting verification off H8 for just-in-time weights on Xe-LPG** (`zero/engine_h8.h`
  h8_igpu_rows_ok: `h8_dp4a_ && !h8_env() && spec_` -> false; the Researcher's audit of 2026.11.26.03). A verification
  pass of more than 8 rows (h8_takes' cur_T_ > 8: a DFlash2 block of 16) took H8 under h8_dp4a_, so a weight decoded
  just in time was decoded and rotated again at every pass. Now it takes the plain path, as before .03. Resident
  weights keep H8 (rotated in place once, the A1 rule), and the plain path decodes a staged weight again when the
  stage holds the rotated form (engine.h stage_h8_), so it never reads it. Reached only by a just-in-time Q4_K / Q5_K
  dense model with more than 8 verification rows: a Qwen3.8 27B UD-Q4_K_XL with DFlash2. Not measurable on the
  laptop: MTP verifies at most 8 rows (kMaxDrafts 7), and `--bench-batch 2 --mtp` caps the drafts at the batch's 8
  rows (2 x 4). Checks: the 4B's and 9B's logits equal main's (c987ada) bit for bit (57967119..., BD727501...); the 9B
  `--bench-batch 2 --mtp`, two alternated rounds, main 231.0 / 231.2 ms per batched draft step against the branch's
  231.2 / 231.3, batched logits bit-identical to each slot alone on both.
  The `--ctx auto` cost by context size (the Researcher's question): the 4B, 4K prompt + 64 tokens, two rounds, 16K /
  32K / 64K / 128K 913-952 tok/s and 48.3-48.5 ms a token, 262K 879-900 and 49.2-49.4: flat to 128K, a step at 262K.
  The KV is per layer (~0.5 GiB a full-attention layer at 262K), so not one buffer over 4 GiB. For the plan, not fixed.

- **2026-11-26, H8 by default for the Qwen3.5 4B / 9B-type prompts on iGPUs without XMX** (`zero/xe2/engine_xe2.h`
  h8_dp4a_). Qwen dense models whose decoded weights are resident, or decoded just in time with a Q4_K / Q5_K FFN, take
  H8 on every prompt chunk: one path, so a prompt gives the same logits fed whole or resumed from the cache. Not the
  27B IQ3_S (just in time, IQ3_S), MoE, Gemma, Flash Next, two-pass models or GPUs with XMX. `ARC_H8=0`: off.
  Xe-LPG only (PCI 0x7D00-0x7DFF: Meteor Lake, Arrow Lake-S), not Xe-LP (Iris Xe / UHD). With ocloc 26.40 on tgllp,
  h8r_act at HB=1024 (the 4B's down input) has 350 scratch messages, against 0 on mtl. H8's GEMM (QTYPE 111) has 616
  there, against 863 for the W8 GEMM Xe-LP runs today (101). The H8F forms of the quantization kernels are as their
  plain ones (gated_norm_quant 33 / 31). Xe-LP stays on the old path until someone measures it (`ARC_H8=1` forces it).
  On mtl, rmsnorm_quant's -DH8F form has 2 scratch messages with 26.40: a real register spill, one register written to
  scratch (an hword block write) and read back after a branch, 0 without H8F. Built with 256 registers on Xe-LPG
  when it writes the float copy: 0, with the same instructions (~381); arl-h 0 either way. attn_gate_quant -DH8F:
  0 on mtl / arl-h. rmsnorm_h8r (ARC_H8_NORM): the 4B's form (HB 512) 0 on mtl, the 9B's (HB 1024) 42; tgllp 2 / 398.
  So with H8 on Xe-LPG the fused norm is on by default for HB <= 512 only (h8_norm_env(hb)): the 4B, 4K prompt, two
  alternated rounds, h8_act + the norm 297-305 -> 244-249 ms, tok/s within noise (883-914 -> 887-919); its logits
  equal the unfused ones bit for bit (57967119...), the 9B's are unchanged (BD727501...: its 4,096-wide rows stay
  unfused). A 128-token prompt on the 4B: h8_act 6.8 ms of ~170 ms.
  Release-fix checks (the 256-register rmsnorm_quant and the Xe-LPG limit): the 4B's and 9B's logits equal 573f929's,
  H8 on (PCI 0x7D55); 4K prompt against 573f929 887-925 -> 883-914 tok/s, rmsnorm_quant 125-127 -> 123-129 ms.
  Generation, where rmsnorm_quant now runs at 256 registers too (the Researcher's review): the 4B, `--bench-pp 512 --n
  128` unprofiled, three alternated rounds, tg128 21.14 / 21.04 / 21.05 -> 21.04 / 20.95 / 21.05 tok/s, median step
  47.2-47.4 -> 47.4-47.6 ms: no change.
  Seen while checking a user's serverz session (prompt 540-613 tok/s, generation 11-12.6, contexts 4.6-12K): not
  reproduced. runz at 577 / 5,047 / 11,380 tokens 588 (the first prompt: H8's one-time rotation) / 881 / 836 tok/s,
  generation 20.7 / 20.6 / 19.9; serverz by curl 842 / 19.3 (H8 off 833 / 19.8); through the web UI in a browser 779 /
  18.0-18.2. A real cost found on the way: `--ctx auto`'s 262K context against `--ctx 16384` at the same 5K used,
  serverz 843 -> 899-903 tok/s prompt, 19.4-19.7 -> 20.4-20.5 generation (two alternated pairs); every weight-reading
  kernel 2-6 % slower and gdn_recur +11 %, not one kernel: the 4.13 GiB context reservation. Not fixed (a context
  grown with the conversation is a design change).
  Memory plan: H8's buffers and float copy are allocated in alloc_buffers (h8_reserve, aq_ with h8f_off_), which
  `--ctx auto`'s dry run goes through, so the context it picks leaves room for them.
  Measured on the laptop (125H), tok/s over three passes, `ARC_H8=0` and the default alternated, two pairs:
  - 4B UD-Q4_K_XL (W8 resident): 4K 841-867 -> 852-896; 512 891-930 -> 891-937 (the first pass 584-603: the copy
    rotated in place once, ~0.3 s); 128 789-804 -> 746-749 (forced H8 at 128, 256 and 384: -6 / -3 / -1 %).
  - 9B UD-Q4_K_XL (just in time): 4K 455-461 -> 462-476; 3K 451-471 -> 433-482; 2K 440-460 -> 434-449; 1K 410-427 ->
    382-386; 512 339-344 -> 287-289; 128 151-153 -> 108-109.
  - 27B GSQ-RCO IQ3_S (left out): 512 105-109 -> 98-100, 4K 124-127 -> 124-125, +0.33 GiB.
  - Generation: unchanged (4B tg32 19.4-20.5 both ways, 9B 12.0-12.3).
  - Memory: +0.02 GiB GPU buffers on the 4B (6.74 -> 6.76), +0.24 GiB on the 9B (6.42 -> 6.66).
  - **KL against f32,** 480 tokens of USAGE.md (`bench/kl_options.ps1`'s tokens):
    - 4B: default 0.01221 (max 5.39) -> 0.00166 (max 0.023), top token 475 -> 470 / 480, without near-ties
      460 -> 462 / 463. The 5.39 is one position, a markdown table's next row ("| `zero-pi"): the requantized Q4_K / Q5_K
      weights of the default prompt GEMM flip f32's " |" (0.96) to " `" (0.98). The token-by-token path gives 0.17
      there (its KL 0.00104).
    - 9B: 0.00109 (max 0.016) -> 0.00168 (max 0.025).
  - **Checks:** the default's logits equal `ARC_H8=1`'s bit for bit (4B, 9B), `ARC_H8=0`'s equal main's (4B, 9B), the
    27B's equal main's. `--snap-test` passes on both (device / host snapshots, saved conversation: the next 159
    tokens' logits bit-identical). No H8 kernel spills on this driver (`ARC_ZE_KPROPS=1`: only gdn_conv and
    attn_prep, as on main).
  - Also `ARC_W8_MINS=1` (a test): the exact Q4_K / Q5_K mins form for every model's prompt GEMMs. 4B KL 0.00091 (max
    0.10), but 4K prompt 630-659 tok/s (-27 %); with H8 0.00154 at H8's speed.
  - **H8R's GEMM against oneDNN** (the Researcher's question): gate 2.78 ms per 512-token chunk = 8.7 TOPS (qkv 8.6,
    down 8.0) against the W8 GEMM's 8.1 and oneDNN's s8:s8 12.1 TOPS with one scale per row and column: ~71 %. Its
    kernel is next.

- **2026-11-26, tall Q5_K one-token GEMVs through `gemv_v` at 2 rows, by default on iGPUs without XMX:** the rule
  below's measurements kept only where `gemv_v` was faster (the user: "keep the faster for that specific ones"). The
  test is on the matrix, not its role: Q5_K, N >= 8,192 and N >= 2K. That takes in the 4B's and 9B's Q5_K gate / up and
  q. Q4_K, Q5_K z / down and the output head stay on `gemv`; so do two-pass models, 2-8 tokens, the MoE experts and
  GPUs with XMX. `ARC_GV_K4=0`: off; `=1`: every Q4_K / Q5_K matrix, the test below.
  - **Output:** bit-identical. `--dump-logits` over a prompt and 128 generated steps gives the same SHA-256 for main,
    the branch and the branch with `ARC_GV_K4=1`: 4B BBE66846..., 9B A83466B4....
  - **Speed:** the laptop, `--bench-pp 512 --n 64`, `ARC_GV_K4=0` and the default alternated, two pairs a model.
    `--prof-gen` with `ARC_PROF_GVTYPE=1`, ms over 64 steps:
    - 4B: Q5_K gate 85.2 / 85.7 -> 78.9 / 78.2 (-8 %), up 83.9 / 84.4 -> 78.5 / 77.9 (-7 %), q 30.5 / 30.9 -> 28.1 /
      27.8 (-9 %).
    - 9B: Q5_K gate 169.1 / 175.0 -> 153.3 / 151.5 (-10 to -13 %), up 167.0 / 173.2 -> 152.9 / 150.7, q 46.5 / 48.0
      -> 43.2 / 41.4.
    - Matrices outside the rule: unchanged within 1-3 % both ways (Q5_K z 194.6 / 189.9 -> 190.7 / 189.4 on the 4B).
  - **Generation unprofiled:** 4B tg64 19.74 / 20.56 -> 20.45 / 20.80 tok/s; 9B 12.27 / 12.15 -> 12.13 / 11.94. The
    kernel time saved is ~0.3 ms a token on the 4B and ~0.6 ms on the 9B, under 1 % of a step: within run-to-run
    noise here. The gain is the matrices' own.
  - **Spills:** none for the forms the rule builds (`gemv_v`, Q5_K, 2 rows, no `-DQ2F`), with ocloc 26.40 on mtl and
    arl-h. None either for the forms it reaches with opt-in switches: `ARC_GEMV_GU=1` (`-DGU2`) and `ARC_GEMV_SPLITK=1`
    (`-DSPLITK=2 / 4 / 8`), at 1, 2 and 4 rows.

- **2026-11-26, `ARC_GV_K4=1` (opt-in, a test): Q4_K / Q5_K one-token GEMVs through `gemv_v`, no change by
  default:** the laptop, Qwen3.5 4B UD-Q4_K_XL, `--bench-pp 512 --n 64 --prof-gen`, two alternated runs each. The
  question was why Q4_K / Q5_K read slower than Q6_K. Per type (`ARC_PROF_GVTYPE=1`, new), ms over 64 steps, then
  GB/s:
  - Q4_K gate: 347.6 ms over 1,728 launches, 66 GB/s.
  - Q4_K qkv: 64.5 GB/s.
  - Q6_K qkv: 68.5 GB/s; Q6_K down: 67 GB/s.
  - Q8_0 ssm_out: 69 GB/s.
  - Q5_K gate: 61 GB/s; Q5_K z: 58.6 GB/s.

  So Q4_K is within ~3 % of Q6_K. The "gate 59 GB/s" came from the `gemm_gate` row, which holds 5 Q5_K layers as well.
  In the model every type reads ~10 % under its `bench/gemv_bench` speed, Q6_K too (gemv_bench: Q4_K gate 76.6, Q6_K
  qkv 76.4, Q5_K gate 69-70).

  - **The decode is not what limits it:** with the decode taken out (`ARC_GV_PROBE=1`) the gate's `gemv` goes 471 ->
    456 ms; decoding cached bytes (`ARC_GV_PROBE=2`) takes 283 ms. So unpacking the scales at load would not pay.
  - **`gemv_v` (weights straight into registers) for these types:** bit-identical to `gemv` (gemv_bench `GB_CMP` on
    every Q4_K gate and Q5_K gate / z matrix; the 4B's logits over a prompt and 128 generated steps, SHA-256
    BBE66846... for main, the branch and the branch with the switch).
    - In the model, 4 rows: gate 430.6 / 433.5 -> 442.2 / 443.3 ms; 2 rows: 447.6 / 453.2. Q5_K z unchanged, 188-189
      -> 193 ms.
    - Unprofiled: tg64 19.58 / 20.68 -> 20.31 / 20.31 tok/s, within run-to-run noise.
    - gemv_bench, Q5_K at 2 rows: gemv_v is faster than gemv, gate 70.3 -> 75.2 GB/s and z 64.7 -> 69.4. At the
      engine's rows it is not: gate at 4 rows 69.2 -> 68.5, z at 1 row 74.6 -> 72.4.

  Kept as a switch for iGPUs where decoding limits the GEMV (a 64-EU Arrow Lake-S, #97, reads even Q6_K at 30-40 GB/s).
  - **Instruction counts** (ocloc 26.40, Q4_K at 4 rows): `gemv` 543 against `gemv_v` 658 on Meteor Lake; 448 against
    447 on Arrow Lake-H.
  - **Spills:** none, except Q5_K's two-pass form (`-DQ2F`) on Meteor Lake (7 scratch messages), so two-pass models
    stay on `gemv`.
  - **Not affected:** the iGPU's and the B-series' defaults (`gemv` as before), the MoE experts, and 2-8 tokens
    (`gemv_mt`).
  - **Qwen3.5 9B UD-Q4_K_XL (the second model):** logits bit-identical over a prompt and 128 generated steps, SHA-256
    A83466B4... for main, the branch and the branch with the switch. `--prof-gen`, ms over 64 steps:
    - At gemv_v's default rows (4 for these matrices) the Q4_K gate / up gain (849 / 848 -> 816 / 793), but the Q4_K
      down (K = 12,288) loses (335 -> 461).
    - With `ARC_GVROWS=2` (two alternated pairs; the laptop sped up between them, so only the pairs compare): step
      88.7 -> 87.3 and 85.7 -> 85.2 ms. The Q5_K gate / up gain 16-18 % (gate 205 -> 167, 185 -> 155). The Q4_K
      gate / up stay equal. The Q4_K down / qkv and the Q5_K z lose 2-4 %.
    - About 1 % in all, within run-to-run spread: not made the default.

- **2026-11-18, `ARC_TP_EVSUM=1` (opt-in): generation's split sums on GPU events:** the laptop, Qwen3.5 4B over 2
  shards (`ARC_TP_SIM`, on 2 queues), logits of every generated token against the host sums: a 48-token answer 6 / 6
  runs 901D5D90... both ways; `USAGE.md` (18.6K tokens, the reduce-scatter, then event sums) + 8 tokens 52771C66... both
  ways, twice; 200 generated tokens (the event ring wraps ~13 times) AD3AEC83... both ways, twice; 3 shards on 2 queues:
  the switch off, as it says, 4EBE5A8D... both ways. The first form (each event reset just before its reuse) gave 1 run
  in 3 other logits: fixed by the reset per half ring behind a sync and a barrier. Speed: two real GPUs to measure (the
  simulated shards share one GPU).

- **2026-11-18, Alchemist: the preset over resident weights when `--budget` is not given:** an Arc A770 (hansong80,
  issue #35, release .02), Qwen3.5 4B UD-Q4_K_XL 4K prompt: resident DP4a at chunk 4096 3,575-3,605 tok/s (7.40 GiB),
  `--budget 0` (the preset) 4,819.6 / 4,820.8 (3.98 GiB); generation 38.17 / 37.80 tok/s. The same card: 9B
  `ARC_GEMM_XW_WGX=1` 2,927-2,940 against WGX 2's 3,069-3,071 (+4.4 %), split 34 2,990-3,000 against 17's (+2.4 %),
  chunk 8192 3,063-3,067 (no gain, +1.2 GiB); 27B one card 4K 1,177, generation 4.63 tok/s (52.5 GB/s, 19 %); over
  both cards 1,126 / 11.75 tok/s (no peer access: 71.7 of each 79 ms token waits for the host sums). KL, the laptop's
  4B, the emulated preset against resident DP4a: 0.0039 (max 4.37, same top 97.1 %).

- **2026-11-18, Alchemist: `h8_splits` 17 superblocks a piece (34 before):** an Arc A770 (TheUniKian, issue #36,
  release .08), 27B IQ3_S 4K prompt, best of 3: default (34) 1,150.0 tok/s (`gemm_down` 822.9 ms, 128 launches),
  `ARC_GEMM_SPLIT=0` 1,154.7 (815.1, 64), `=17` 1,222.7 (622.9, 256), `ARC_GEMM_XW_WGX=4` 1,158.3 (down 853.0, up
  550 -> 523, gate 486 -> 452). KL, the laptop's emulated 140T preset (`ARC_XMX_TRY=2 ARC_140T=1`), `USAGE.md` 2 x
  4,096 tokens: 17 against 34 pieces mean 0.00110, max 0.1501, same top 98.46 % (perplexity 6.1688 / 6.1800). The
  laptop's own default is 17 already: unchanged.

- **2026-11-18, measured: `ARC_GEMM_XW_2D` on a B60 under Linux** (MaineTim, issue #19, main 1b5bd69), 27B
  UD-Q5_K_XL 4K prompt, 2 rounds alternating: 2D 1,644.9 / 1,645.7 tok/s, `ARC_GEMM_XW_2D=0` 1,576.4 / 1,580.3 (+4.1 %;
  the B70 +4.6 %). An Arc A770 (TheUniKian, issue #36, release .08, the 140T preset): 27B IQ3_S 4K 1,140.7, 9B 3,042.1,
  Gemma 4 12B 671.7 tok/s (DP4a: the XMX check lost, 2.4 vs 4.9 ms); its 27B `gemm_down` 825 ms against `gemm_up`'s
  550 (2 split-K pieces a layer). Website: the B60 bar 1,522 -> 1,726 (manoreken2, issue #4, .08), an A770 bar.

- **2026-11-19, the 4,096-token chunks of resident weights reach 12 GB cards (self audit):** the line was 12 GiB,
  so a B580 12 GB (11.33 GiB reported) kept 512; now 11 GiB. Not measured on a 12 GB card yet. The A770's 512 / 4096
  of the row below (3,211-3,219 / 3,594-3,598 tok/s) is what to expect; the laptop's KL 0.00000 between the two
  chunks holds. Memory: +0.6 GiB of buffers on such a card, as on 16 GB ones. Laptop (an iGPU): unchanged, the 4B and
  27B logits bit-identical (`--dump-logits`, 64 tokens). `ARC_HOST_KEEP_GB` deciding "tight" again: only when set.

- **2026-11-18, `ARC_GEMM_XW_2D`'s fallback straight to the plain form:** a B60 under Windows (manoreken2, issue #4,
  release .08), 27B IQ3_S 4K prompt, 2 rounds: the loads alone (the full form failed its check) 1,705.2 / 1,705.6 /
  1,705.1 / 1,705.3 tok/s, `ARC_GEMM_XW_2D=0` 1,725.9 / 1,726.0 / 1,725.6 / 1,725.8; logits sha256 equal (ABE2A162...).
  A B60 under Linux (MaineTim, issue #19, main da448e8): the full form passes, 27B UD-Q5_K_XL 4K 1,635.4 / 1,643.9,
  18.6K 1,556.4 tok/s, logits sha256 equal with and without it (0203f631...). Laptop: unchanged (C45938EA..., the
  emulated 16-lane `gemm_xw`).

- **2026-11-18, resident weights: 4,096-token prompt chunks on discrete cards of 12 GB+ (512 before):** an Arc A770
  16 GB (hansong80, issue #35, release .08), Qwen3.5 4B UD-Q4_K_XL 4K prompt, best of 3: chunk 512 (the default)
  3,211-3,219 tok/s, `--chunk 4096` 3,594-3,598; 8K prompt 3,098-3,109 at 512. Its 9B (preset on, decoded just in
  time): 2,969-3,017, `ARC_140T=0` 2,082-2,099, `--chunk 512` 2,606-2,614. Laptop (unchanged, an iGPU): the 4B over
  `USAGE.md` 2 x 4,096 tokens, chunk 512 against 4096: perplexity 11.3651 both, KL 0.00000, same top token 100 %.

- **2026-11-17, the Arc 140T preset: `ARC_GEMM_XW_WGX=2` and `ARC_H8_NORM=1` by default:** a 140T (PascalSoftwares,
  issue #5, release .07, 27B IQ3_S 4K prompt, best of 3): default 368.3 tok/s, `WGX=2` 390.0, `WGX=4` 383.2, `WGX=4
  LOCK=1` 365.8, `NC=2 WGX=2` 341.5, `NC=2 WGX=4` 327.5, `ARC_H8_NORM=1` 382.1 (`USAGE.md` logits sha256 equal,
  313934E4...). Its `xw_peak`: packed 32 x 16 26.1 -> 28.3 TOPS with 2 column sub-groups, 29.3 with `--lock`. Laptop,
  the emulated preset (`ARC_XMX_TRY=2 ARC_140T=1`, 3 perplexity chunks): C45938EA... as before, with `gemm_xw work-
  groups of up to 2 column sub-groups` and `rmsnorm_h8r` running (128 launches) where `rmsnorm_quant` was.

- **2026-11-17, expert types checked before the expert file; float shared experts requantized:** no speed or
  logit change. Laptop: Flash Next IQ3_S, 96 generated tokens, the same logits as before (2591150D...); the 35B-A3B
  loads and generates as before.

- **2026-11-17, `ARC_GEMM_XW_2D`'s fallback (C's 2D form, then the loads):** no speed change where the full form
  passes (the B70; its kernel is the same: ocloc `bmg` / `ptl` 93 sends, 7,048 instructions). The loads-only form:
  ocloc `bmg` / `ptl` 445 sends (the epilogue's row messages back), 8,038 instructions, no spills. Laptop: unchanged
  (no 2D loads). A B60 under Windows to measure: release .06 fell back to the plain form there, 1,714-1,724 tok/s on
  the 27B's 4K prompt (issue #4).

- **2026-11-17, `ARC_GEMM_XW_2D` the default on discrete cards, the prefetch 3 / 2 with it:** a Pro B70 under Linux
  (joshdev-de, issue #27, main 1a7ac94, 312 W, best of 3), 27B IQ3_S 4K prompt: default 2,771.7 / 2,768.1 tok/s, `2D=1`
  2,853.2, `2D=1 PF=3 PFD=2` 2,896.7; `PF=3 PFD=2` without 2D 2,711.4; with `LOCK=1` every form slower; `NC=2`
  (32 x 32) 2,555.2. Logits: the default's and the 2D form's dumps have the same sha256 (8e3b24fa...). Laptop: unchanged
  (iGPUs keep the old default; the change is in `zero/xe2/engine_xw.h` only). ocloc `bmg` / `ptl` at 256 registers:
  2D with PF 1 / PFD 1 77 sends, 6,866 instructions; with PF 3 / PFD 2 93 sends, 7,048 instructions; no spills.

- **2026-11-17, `ARC_GEMM_XW_2D=1`, opt-in (gemm_xw in fewer messages):** ocloc `bmg` / `ptl`, 32 x 64 with 2D
  activations, the weight prefetch and WGX 4: sends 489 -> 77, instructions 7,957 -> 6,866, no spills (16 x 64: 64
  sends; with LOCK 89; 32 x 96 spills 2 KB: left without it). Laptop: the emulated 16-lane `gemm_xw` (`ARC_GEMM_XW_TRY=1
  _LANES=16`) gives the same logits as before (C45938EA..., 3 perplexity chunks), and with `ARC_GEMM_XW_2D=1` says it is
  not used (no 2D loads). Speed: a B70 / B60 / B390 to measure.

- **2026-11-17, `ARC_H8_GRF=128` and `ARC_MOE_GEMM_PAD=1` the defaults on discrete 16-lane cards; `ARC_MOE_RG_XMX`
  stays off:** a Pro B70 under Linux (joshdev-de, issue #27, release 2026.11.17.03, best of 3), 27B IQ3_S 4K prompt
  2,725.3 -> 2,771.7 tok/s with GRF 128 (`h8_decode` 61.86 -> 43.66 ms, `h8_act` 95.00 -> 88.47), logits the same
  SHA-256 (8e3b24fa...); Flash Next 4K 1,182.3 -> 1,414.2 with GEMM_PAD (`moe_gateup` 1,504 -> 506 ms, `decode_w8` 71 ->
  473); the 35B 4K 5,176.6 -> 4,370.8 and 16K 5,435.4 -> 4,465.2 with RG_XMX (slower). Laptop: default 27B and the
  emulated 140T preset's logits unchanged (27C8A2B853C5, C45938EA...).

- **2026-11-17, `ARC_GEMM_XW_WGX=2 / 4`, `ARC_GEMM_XW_LOCK=1` on 8 lanes (`gemm_xw8`), opt-in:** laptop, DPAS
  emulated: `xw_peak --emu` every variant with `--wgx 2`, `--wgx 4 --lock` and `--lock` bit-identical to the default;
  `runz --dump-logits` (1,753 tokens, chunks of 512) the 4B and 27B the same SHA-256 as before with the switches off,
  the 27B in the 140T preset (`ARC_140T=1 ARC_XMX_TRY=2`) the same with WGX 2 / 4, the lock, `ARC_GEMM_XW_NC=2` with
  WGX, `ARC_GEMM_XW_PF=3` with WGX. Speed: a 140T to measure (issue #5; the emulation's is not one).

- **2026-11-17, H8's rotation in `rot.cl`, the H8R kernels spill-free; `ARC_H8_GRF=128`, `ARC_GEMM_XW_WGX` / `_LOCK` on
  8 lanes, `ARC_H8_NORM` in the 140T preset (all three opt-in):** laptop, 27B, `ARC_H8=1`, `--bench-pp 4096 --n 0
  --prof`, old kernels against new, two rounds each: `h8_weights` 331 / 333 -> 200 / 200 ms, `h8_act` 713 / 738 ->
  702 / 698, `h8_decode` 859 / 880 -> 868 / 866 (memory-bound here), the prompt 119-128 -> 125-127 tok/s. ocloc:
  every `h8r_*` and `h8r_decode` build spill-free on `bmg` / `mtl` / `arl-h` / `ptl` (before: 1 KB on Xe-LPG for the
  packed weight writer, `h8r_decode` IQ3_S, `rmsnorm_h8r`; the last keeps it), 10-43 % fewer instructions. Logits the
  same SHA-256 as before: 9 H8 paths on a 3,414-token prompt (`ARC_H8=1`; `_D=1`; `_NORM=1` with and without `_D`;
  `_INT=1 _FUSE=0`; `_SB=1`; `_DEC_PRIV=1 _DEC_R=1`; the 140T preset with DPAS emulated; the 16-lane `gemm_xw`
  emulated), the same with `ARC_H8_GRF=-128`; and, so the fused `h8r_decode` runs (from a weight's second decode),
  3 perplexity chunks of 1,024 in chunks of 512, the saved logits of every scored position (C45938EA...) for H8 and the
  140T preset with the old and the new kernels, the new with `ARC_H8_GRF=-128`, `ARC_GEMM_XW_WGX=2`, `=4` with
  `_LOCK=1`, and `ARC_H8_NORM=1`. The switches' speed: the B60 / B70 / B390 owners (GRF) and the 140T / 285H /
  Alchemist owners (WGX, NORM) to measure.

- **2026-11-17, resident decoded weights on large-share 16-lane iGPUs, up to 16 GiB:** B390 (gee456, issue #1, release
  .07, 27B `--bench-pp 4096 --n 0`): H8 on gemm_xw + attn_fx 547.9 / 552.4 / 539.7 tok/s; + `ARC_W8_PARTIAL_GB=16`
  591.6 / 584.2 / 583.1 (`h8_decode` 1,186 -> 466 ms). Not taken where the share is under 64 GiB (the 140T's 64 GB:
  26 GiB resident 340-357 -> 176). Laptop: not reached (no XMX).

- **2026-11-17, `ARC_MOE_RG_XMX=1`, opt-in (X1: moe_rg's 32-scale types on DPAS):** laptop, DPAS emulated, Flash Next,
  a 3,131-token prompt + 8 tokens: logits the same SHA-256 as the default (830C3700...); the first-use checks against
  DP4a bit for bit for IQ3_XXS, IQ4_NL, Q2_0, IQ3_S, IQ4_XS. Not taken: Flash Next's gate / up through moe_rg (KL
  0.0181 against the per-tile kernel, 2 x 2,048 tokens). Speed: a B60 / B70 to measure (the emulation's is not one).
- **2026-11-17, the B390's default prompt path: H8 on `gemm_xw` + `attn_fx`** (gee456, issue #1, release .07, 27B
  IQ3_S `--bench-pp 4096 --n 0`, runs 0 / 1 / 2): as before 267.9 / 258.2 / 250.0; `ARC_H8=1 ARC_GEMM_XW=1` 315.1 /
  560.5 / 546.1; + `ARC_GEMM_XW_WGX=4 ARC_ATTN_FX=1` 547.9 / 552.4 / 539.7; + `ARC_W8_PARTIAL_GB=16` 591.6 / 584.2 /
  583.1. KL (C against A, 2 x 4,096 tokens): 0.00175, max 0.149, same top 98.07 %. Generation with `ARC_GEMV_WAVE=1
  ARC_GEMV_DB=1`: 5.81 -> 4.40 tok/s (not taken). Laptop: not taken (no XMX), the 27B's logits the same SHA-256.
- **2026-11-17, `ARC_MOE_GEMM_PAD=1`, opt-in** (Flash Next's gate / up through decode + GEMM): laptop, KL against the
  default 0.00000 over 2 x 2,048 tokens (bit-identical); 4K prompt 181.4-185.3 -> 160.7-176.2 tok/s (`decode_w8` 454 ->
  4,768 ms, `moe_gateup` 6,744 -> 3,145 ms; no XMX here). A B70 to measure.

- **2026-11-17, H8 on Flash Next, measured, not taken:** B60 (manoreken2, issue #4, .16) 8K prompt default / H8
  alternated 515.7 / 541.2, 550.8 / 610.2 tok/s; laptop KL against the default (`--perplexity USAGE.md --ppl-ctx 2048
  --ppl-chunks 2 --ppl-kl`) 0.0256, max 1.2232, same top 93.26 %, perplexity 5.2626 -> 5.2096. Over Flash Next's limit
  on top of its ~0.017 against f32: stays opt-in.
- **2026-11-17, a split model's RAM tier capped at 128 GiB in all:** 4 B60s, 32 GiB per GPU ran (24.0 / 8.32 tok/s),
  48 and 64 stopped after loading. Laptop: not reached, the 27B's logits the same SHA-256.

- **2026-11-16, a split model's RAM tier back, bounded to 32 GiB per GPU** (zero/engine_stream.h): DeepSeek-V4.1-Flash
  UD-Q8_K_XL over 4 Pro B60s, 1 TB of RAM (manoreken2, issue #4, release .10, `--bench-pp 512 --n 64 --gpus 4`):
  `ARC_XRAM_GB` 0 / 8 / 16 / 32: prompt 14.4 / 14.5 / 15.9 / 23.9 tok/s, generation 3.55 / 6.69 / 8.51 / 9.25 tok/s.
  The default now takes 32 there. Laptop: not reached (one iGPU), the 27B's logits the same SHA-256.

- **2026-11-16, `ARC_MOE_GRF=128` on discrete cards and `ARC_GEMM_XW_PF=1` in the 140T preset, by default** (users'
  runs on release 2026.11.16.12, best of 3 at 8,192 tokens): Pro B70 35B-A3B 5,377.3 / 5,338.2 -> 5,612.5 tok/s
  (joshdev-de, issue #27); Arc 140T 27B 359.0 / 359.3 -> 366.4 / 366.9 (PascalSoftwares, issue #5). Laptop: neither
  taken, the 27B's logits the same SHA-256; the 140T preset emulated (`ARC_XMX_TRY=2 ARC_140T=1`) with the prefetch
  now default: the same SHA-256 as off.

- **2026-11-16, XMX prompt attention by default on iGPUs with 16-lane XMX** (`ARC_ATTN_XMX`, measured by gee456's
  Arc B390, issue #31, f33_sweep on 2026.11.16.07, best of 3): 65K prompt default -> attn XMX: 4B 950.1 -> 1,079.3,
  27B 205.7 -> 215.4, 35B 794.9 -> 903.9, Flash Next 315.3 -> 313.4 tok/s; 4K 2,101 -> 2,133, 309.3 -> 309.1,
  1,369.8 -> 1,367.8, 394.8 -> 412.4; logits bit-identical (its own check). Laptop: not taken (no XMX), the 27B's
  logits the same SHA-256.

- **2026-11-16, `gemm_xw8` prefetches its next chunk, opt-in** (`ARC_GEMM_XW_PF=1/2/3` on 8 lanes; the 140T preset):
  laptop, DPAS emulated (`ARC_XMX_TRY=2 ARC_140T=1`), 27B, 1,753-token prompt + 8 tokens: logits the same SHA-256 off /
  1 / 3; prompt 78.8 / 93.2 / 65.7 tok/s (emulated DPAS: shows the loop waiting on loads, not the 140T's numbers).
  The 140T to measure (issue #5).

- **2026-11-16, a dense model larger than a discrete card: part of its weights in RAM** (zero/engine_sessions.h
  `plan_tight`): the weights past what leaves 2.5 GiB of the card free go to pinned host memory, read over PCIe.
  Laptop (not reached on an iGPU by default; checked by forcing it, `ARC_HOST_WEIGHTS_GB=3`): Qwen3.8 27B IQ3_S with
  3 GiB of its weights in host memory, `--dump-logits` prompt + 24 tokens bit-identical to all on the GPU (the same
  SHA-256); generation 5.06 -> 4.47 tok/s here (the same DRAM, so not what a card sees over PCIe). Speed on a card:
  not measured (asked of the B580 owner).

- **2026-11-16, H8 on Gemma 4 12B, measured and dropped** (not kept): KL against f32 (480 tokens of USAGE.md) two
  int8 passes 0.00001 (4K prompt 140.7 / 142.8 tok/s), one pass 0.064 (228.3 / 232.6), one H8 pass from the f32 rows
  0.155 (183.8 / 203.4); `ref_forward REF_HAD=1024` 0.549, with `REF_HAD_ACTB=256` 0.267. One int8 rounding of the
  12B's activations is too coarse whatever the scales; H8 would need two passes there.

- **2026-11-16, the resident W8 default leaves room for speech to text and the third snapshot** (zero/engine_load.h
  `w8_part_auto`, audit): skipped for an engine that asks for no resident W8 (the server's Qwen3-ASR, `runz --budget
  0`), and the third server snapshot counted. Memory only: on the 27B ~150 MiB fewer resident weights, not measured
  on a card (a prompt speed change below the noise expected: 16 GiB resident gave +8 % over 0). Laptop: not reached
  on an iGPU; the 4B's logits bit-identical (`--dump-logits`, prompt + 24 tokens, the same SHA-256 as before).

- **2026-11-16, the Arc 140T preset on Alchemist cards by default** (discrete cards with 8-lane DPAS: A770, A750,
  A580; zero/xe2/engine_xe2.h `p140_wanted`, zero/engine_load.h; `ARC_140T=0`: off). Such a card took the plain
  `gemm_x8` or DP4a, whichever won the start-time speed check (on a 140T `gemm_x8` was 1.6x slower than DP4a, issue
  #5); now it takes the 140T's H8 on `gemm_xw8`, its weights decoded just in time. Speed: not measured, no one has
  an A-series card here yet. Laptop: the 4B's logits bit-identical before and after (Qwen3.5 4B UD-Q4_K_XL,
  `--dump-logits`, prompt + 24 tokens, the same SHA-256).
- **2026-11-15, the single-token GEMV's window reads one window ahead, opt-in** (`ARC_GEMV_DB=1`, decode.cl
  `-DGEMV_DB`, zero/xe2/engine_xe2.h; after urakozz's GEMV, whose loads stay in flight across its dequantization).
  `gemv` (IQ3_S, Q4_K, Q5_K, Q8_0, ...) loads the next row's or the next step's window into registers before it
  decodes the current one; in place of `ARC_GEMV_PF`. Laptop, `runz --bench-pp 512`, off and on alternated: Qwen3.5 4B
  Q4_K_XL `--n 128` 17.49 / 19.66 / 19.94 / 20.23 -> 18.63 / 19.88 / 19.95 / 20.30 tok/s (within noise; `gemm_gate`
  876.8 -> 875.8 ms over 128 tokens); 27B IQ3_S `--n 32` 4.77 / 4.70 -> 4.84 / 4.65. **No gain on the laptop**, and
  none was expected there: the probes (`ARC_GV_PROBE`, now for every type on the `gemv` path) show the 4B's GEMVs
  bound by memory (no decode at all: `gemm_gate` 877 -> 900 ms, not faster; gate / up already ~64 GB/s) and the
  27B's IQ3_S layers by their decoding (decode only, no streaming: `gemm_gate` 1,273 -> 1,226 ms, `gemm_down` 1,309
  -> 1,215, though only a quarter to a third of the layers take the `gemv` path). Speed on B-series cards: not
  measured. Logits bit-identical (`--dump-logits`, a 21-token prompt: 4B + 64 generated tokens, 27B + 24); the
  default build's code is unchanged. ocloc `bmg` and `mtl-h`: IQ3_S (2 rows), Q4_K (4), Q5_K and Q8_0 (1) build, no
  spills in `gemv`.
- **2026-11-14, an AutoRound package checks its expert file's checkpoint** (src/autoround_revision.h; pull request #25
  by chumbleyjl). No speed or numbers change: a metadata check at load. Measured by its author on a B70: the matching
  package's logits bit-identical before and after (two prompts, their last rows); a synthetic package with the same
  shapes and another fingerprint, accepted before, refused.
- **2026-11-14, Linux: expert files compared field by field, `EFAULT` reads through aligned memory, split shards freed
  in turn** (zero/expert_store.h, src/platform.h, zero/mgpu/engine_tp.h; pull request #24 by chumbleyjl). Measured by
  its author on a B70 (Linux, GCC 15): the AutoRound package, refused before (`memcmp` over the layer table's padding
  bytes 12-15), opens; its first streamed expert, `expert read failed (14)` before, is read and the cache fills; a
  two-shard Flash Next run (`ARC_TP_SIM`, 209 tokens), which crashed in Intel's runtime while both shards freed, ends
  normally, its last prompt row bit-identical before and after. No change to what any model computes; Windows' reads
  and frees unchanged.
- **2026-11-14, AutoRound INT4 experts merged** (AR4_128, pull request #22 by chumbleyjl). Measured by its author on a
  B70 with 96 GB of RAM before the merge, on his own optimized build, not this one: against the UD-Q4_K_XL whose
  non-expert tensors the package keeps, a warm 15,599-token prompt 695.6 -> 783.6 tok/s and generation 25.8 -> 42.4
  (the smaller experts fit his 64 GiB RAM tier); a first-use prompt 484.5 -> 300.8 tok/s (cold reads and kernel builds
  not separated). KL against each package's own f32 reference, his workflow prompts: 0.0070 -> 0.0107 mean. On this
  build: docs/autoround.md and the AR4 checks in the 2026-11-14 entries above.
- **2026-11-14, `h8_decode` from local memory, 4 blocks a work-group, the per-32 types too** (kernels/decode.cl
  `h8r_decode`, zero/engine_h8.h; B60 prefill plan 13.3). Laptop (125H), the 27B GSQ-RCO IQ3_S, `ARC_H8=1`, 2K prompt,
  `--prof`, the kernel's GPU time, three interleaved rounds: registers (before) 1,180.3 / 1,200.8 / 1,144.8 ms, local
  memory 942.3 / 964.2 / 952.8, local memory with 4 blocks a work-group 859.1 / 875.5 / 927.6 (median 1,180 -> 876);
  against release 2026.11.14.09 in alternating pairs 923.7 / 937.7 -> 871.6 / 870.7 ms (the pass 124.4 / 124.1 ->
  124.1 / 125.4 tok/s). The 4B (`--budget 0`): decode_w8 + h8_weights + h8_decode 489 / 460 -> 443 / 443 ms, 732.7 /
  831.1 -> 837.1 / 838.2 tok/s. Logits bit-identical against the two passes (`ARC_H8_FUSE=0`), the old kernel and
  .09 (27B, 4B), the defaults against .09. Tried and left out: the requantized types in the fused kernel, -33 % of
  the 27B's decode time (1,444 -> 970 ms) but ~2 values in a million 1 apart (KL 0.0001-0.0009 per row).
- **2026-11-14, `ARC_W8_PARTIAL_GB` (opt-in): part of the decoded weights resident** (zero/engine_load.h; plan 13.6).
  Laptop, 27B, `ARC_H8=1`, 512-token prompt, alternating: none 98.1 / 98.1 tok/s, 4 GB (62 of 400 matrices) 101.2 /
  102.6 (h8_decode 856 / 853 -> 710 / 702 ms). Logits bit-identical to none (with and without H8).

- **2026-11-14, `ARC_GEMM_XW_PF=1 PFD=1` by default on 16-lane XMX cards** (zero/xe2/engine_xw.h). Measured by
  manoreken2 on a Pro B60 with release 2026.11.14.05 (`bench\xw_sweep.ps1 -Prefetch`, the 27B GSQ-RCO IQ3_S, one
  run each): 512 tokens 737.3 -> 867.2 tok/s, 4K 1,321.7 -> 1,529.0 (pf1 d2 859.7 / 1,509.8, pf1 d4 845.2 / 1,467.3,
  pf2 no gain, pf3 d1 867.4 / 1,478.8); logits identical in every set. The laptop (no XMX): logits bit-identical to
  release 2026.11.14.08 (4B, 27B, the tiny DeepSeek models), and with DPAS emulated (`ARC_XMX_TRY=2 ARC_H8=1`) the
  prefetch on and off give the same logits.

- **2026-11-14, DeepSeek-V4.1-Flash over several GPUs** (zero/mgpu/engine_tp_shard.h `tp_setup`, `tp_moe_combine`;
  zero/engine_ds41.h). Speed: not measured (needs several GPUs and the 231-508 GB model). Accuracy: the tiny model
  with MXFP4 experts, every expert used, KL against tools/ref_forward 0.0052 / 0.0052 (1 GPU), 0.0053 / 0.0052 (2),
  0.0053 / 0.0052 (3), 0.0051 / 0.0052 (4); at the real widths (--real --unsloth: 384 experts, top 6, MXFP4) 0.066 on 1 GPU, 0.067 on 2 and on 4 (the random router's near-tied experts; the split adds nothing). The 4B split (`--gpus 2`, `ARC_TP_SIM`): logits
  bit-identical to release 2026.11.14.08.

- **2026-11-14, Flash Next precise mode repaired (PR #21, chumbleyjl, merged)**: source values kept (F32 where BF16
  cannot hold them), DeltaNet alpha / beta in F32, float attention with QSA masks in precise mode. Measured on the
  laptop (ISTA-DASLab Flash Next GSQ-RCO IQ3_S, against tools/ref_forward; release 2026.11.14.07 -> merged):
  precise KL on 160 code tokens 0.00455 / 0.02056 -> 0.00173 / 0.00221 (prompt / generation; the generation path
  was over 0.015 before), max 0.137 / 2.56 -> 0.043 / 0.067; over 2 shards (`ARC_TP_SIM`) 0.0055 / 0.0023. Precise
  speed `--bench-pp 1024 --n 32`: prompt 67.9 -> 67.8 tok/s, generation 5.39 -> 6.88 (one run each), GPU buffers
  19.24 GiB both (this file's mixer rows are exact in BF16). Default mode, the 4B, the 27B, their `--attn-f32` and the
  27B's `--attn-f32 --slots-check`: logits bit-identical to release 2026.11.14.07. A 3,584-token code prompt with QSA
  (last 256 positions): precise 0.184 -> 0.096, default 0.184 unchanged; that prompt's KL is four digit / identifier
  positions where llama.cpp b12292 also disagrees with both. A fair long prompt, 3,584 tokens of prose
  (`bench/prompts/qwen-prose-3584.ids.txt`, last 256 positions, QSA on): default 0.0105 (max 0.161) both, precise
  0.00596 -> 0.00599 (max 0.056 -> 0.069): long contexts are within the limit in both modes.

- **2026-11-14, MXFP4 experts and MXFP8 Engram rows (DeepSeek-V4.1-Flash UD-Q8_K_XL)** (src/quants.h,
  kernels/decode.cl, decode_moe.cl). Speed: not measured (a new format; the real model needs ~600 GB of RAM).
  Accuracy: the tiny `deepseek41` model with Unsloth's types (`tools/make_tiny_deepseek41.py --unsloth`, 100 random
  tokens) against tools/ref_forward, which decodes the same bytes: every expert used (16 of 16) KL 0.0052 prompt /
  0.0052 generation (max 0.028 / 0.023); 4 of 16 experts 0.070 / 0.062, where the same model in Q8_0 gives 0.084
  (router near-ties, docs/deepseek41-spec.md). Expert cache at 19 % of the experts and no RAM tier: logits bit-identical
  to the default run. The 4B, the 27B, Flash Next and the tiny `deepseek41` model in Q8_0: logits bit-identical to
  release 2026.11.14.06.

- **2026-11-14, the direct GPU-to-GPU sums from 0.8x the host link** (was 1.1x; zero/mgpu/engine_tp.h
  `choose_sums`). Measured by scenic6942 on two Pro B60s, Linux, PCIe 4.0 x8 each (issue #17), the 27B GSQ-RCO
  IQ3_S, the same build (release 2026.11.14.05) with `ARC_TP_P2P=0` (host memory, what the 1.1x rule chose: 14.1 GB/s
  direct against 14.2) and `=1` (direct, what 0.8x chooses): `--bench-pp 4096 --n 128`, three prompt runs each,
  1,383.9 / 1,431.0 / 1,442.2 -> 1,578.5 / 1,630.1 / 1,625.2 tok/s, generation 36.07 -> 37.82; a 4,210-token prompt
  1,293.3 -> 1,515.3. Accuracy: the logits identical (`cmp` of `--dump-logits`, prompt + 16 tokens).

- **2026-11-13, Flash Next precise mode: source values, DeltaNet alpha / beta in F32, QSA in float attention**
  (zero/engine_load.h, engine_qwen.h, kernels/ops_attn.cl, ops_flashnext.cl; pull request #21 by chumbleyjl, as a
  draft). Measured by its author before the pull request, on his own B70 build, not on the rebased branch: UD-Q4_K_XL
  with Q5_1 expert-down tensors, mean KL against its own f32 reference, eight fixed ids 0.11597 -> <0.000005; the
  209-position workflow with the DeltaNet projections in F32 0.07673 -> 0.00324 prefill, 0.04018 -> 0.00864 decode
  (maxima 0.19503 / 0.32222). Speed and memory, model KL on the branch and the default path's bit checks were left
  for before the merge: the 2026-11-14 entry "Flash Next precise mode repaired" above. The batched changes are Flash
  Next's only; `--attn-f32` in its default mode stays refused. docs/flash-precise-repair-2026-11-13.md.

- **2026-11-13, the CPU reference decodes Q5_1 rows** (src/quants.h `dequant_row`, tests/test_quant_rows.cpp; pull
  request #20 by chumbleyjl). Before: rows of K < 256 left unwritten, K >= 256 threw `decode_sb: unsupported type`.
  After: 3,424 independently encoded values at eight widths (32, 64, 128, 256, 512, 640, 768, 1,024) and the output
  guards pass; AddressSanitizer and UndefinedBehaviorSanitizer pass. CPU only: the GPU loader refused Q5_1 then (it
  decodes it since 2026-11-14: the table row "Q5_1 weights on the GPU" below), so no speed or KL change of a model
  main could run.

- **2026-11-14, a split model's sums straight from GPU to GPU** (`ARC_TP_P2P`, auto: chosen from the links timed at
  start; zero/mgpu/engine_tp.h; docs/multi-gpu.md, "Sums straight between GPUs"). **Speed: not measured** when it was
  built; measured later the same day on issue #17's two Linux B60s, see the 0.8x entry above (4K prompt 1,442 -> 1,630
  tok/s with the direct sums). It needs
  GPUs with peer access (Linux B60s, issue #17); the laptop has one GPU and, under `ARC_TP_SIM`, keeps host memory
  unless forced. Expected on #17's two B60s: the sum time to roughly 40 % (direct ~13 GB/s, one crossing, against
  ~5 GB/s through host, two). Accuracy: logits bit-identical with it forced on (`ARC_TP_SIM`, `ARC_TP_P2P=1`) against
  off and against release 2026.11.14.04: 4B, 2 and 3 shards, chunk 256, the prompt's logits and 12 generation steps',
  also with `ARC_TP_PIPE=0` and `ARC_TP_SUM=f32`; the default (auto) path and one GPU against .04 too.

- **2026-11-12, a split model's FFN sums beside the next chunk's work, opt-in** (`ARC_TP_OVERLAP=1`,
  zero/mgpu/engine_tp.h; docs/multi-gpu.md, "Sums beside the next chunk's work"). **Speed: not measured** (the laptop
  has one GPU; with `ARC_TP_SIM` all shards share its one compute queue). Laptop numbers say nothing either way:
  27B over 2, 8,678 tokens at chunk 512, one run each: off 139.1 tok/s (6640be9: 96.9, the same code path: the
  noise of runs back to back), on 127.0; the "waiting" figure means nothing with it on (the sum thread waits, not
  the shard). Accuracy: logits bit-identical, off
  against 6640be9 and on against off (27B, `ARC_TP_SIM`, `--budget 0`: 2 / 3 / 4 shards, chunk 512 and 4096,
  `ARC_TP_PIPE=1`, the f16 failsafe forced, a 40-row last chunk; every prompt position and 3 generated tokens).
  Memory: one more partial buffer per GPU (80 MB for the 27B at chunk 4096). Asked of testers: `--bench-pp 32768 --n 0
  --gpus 2` off / on.

- **2026-11-09, chunked DeltaNet and prompt attention on XMX, opt-in** (`ARC_GDN_CHUNK=1` / `2` / `3`,
  `ARC_ATTN_XMX=1`; zero/kernels/ops_gdn.cl, gdn_x.cl, attn_x.cl; QUEUE F33.1 / F33.2). Default path: logits
  bit-identical to bb8fd33 (4B, 27B, 35B; ~1,500-token prompt, 24 tokens; all seven laptop models, E4B, 4B, 9B,
  Gemma 26B, 27B, 35B, Flash Next, with `bench\f33_sweep.ps1`). Laptop 125H, 4K prompt, best of 3, the
  DeltaNet kernel's time from `--prof`: 4B `gdn_recur` 873-942 tok/s (241-244 ms) against `gdn_chunk` `=1` 520 tok/s
  (3,506 ms), `=2` 628 (2,367); 27B 136 (782-806 ms) / 95 (12,420) / 110 (8,832); 35B 777-782 (538-542) / 381
  (5,802) / 454 (4,448): the vector form loses here, `=3` without XMX runs `gdn_recur`. KL against `gdn_recur` (4
  perplexity chunks of USAGE.md): 4B 0.00084 (`=3` DPAS emulated: 0.00087 / 0.00091 at 16 / 8 lanes), 9B 0.00071,
  27B 0.00063, 35B 0.0052, Flash Next 0.025 (but against f32, 480 tokens: 0.0134 vs `gdn_recur`'s 0.0117, precise
  mode 0.00879 vs 0.00875). 9B / Flash Next 4K: `gdn_recur` 235 / 435 ms, `=1` 3,507 / 7,492, `=2` 2,358 / 5,090. Attention on XMX: bit-identical (DPAS emulated: start check and the three models' logits). XMX speed:
  the B60 / 140T owners' runs (`bench\f33_sweep.ps1`).
- **2026-11-09, discrete cards: `ARC_XALL` on, and the GEMV prefetch off for MoE models** (`zero/xe2/engine_xe2.h`,
  `zero/engine_moe.h`). Measured by a Pro B60's owner (issue #4, package 2c132a9, `decode_try.ps1`, 256 tokens, best
  of 2), 35B-A3B UD-IQ4_XS with every expert cached: plain 78.77 tok/s; XALL=1 **88.05** (the same tokens, host
  waits 43 -> 3 a token); GEMV_PF=0 **85.15**. Both together not measured yet (asked). Dense models keep the
  prefetch (27B 23.21 with it, 22.45 without). iGPUs: both stay off (`!zrt::integrated()` in each switch), so their
  kernels and steps are the ones they ran before; not checked with `--dump-logits` on the laptop yet (the user's
  server was running).
- **2026-11-09, the line-break exemption below undone** (`tools/server_chat.h`). Sampling only, logits unchanged.
  After it, the 35B's reasoning looped twice in one chat (short lines such as "(Done)." and `<br>`, 82 of them once,
  18,038 characters) instead of closing; the code is back to the state before it (git diff: a comment only).
  Kept out on purpose; see "What did not pay off".
- **2026-11-09, Qwen's reasoning: line breaks free of its presence penalty** (`tools/server_chat.h`,
  `tools/sampler.h`). Sampling only, logits unchanged (no KL). Measured on the 35B chat where "ctlsc" appeared: the
  exact prompt up to the stray token, the server's top-20 log-probabilities. Before: the penalty of 1.5 hit "\n\n"
  (56.7 % -> 48.6 %) and "\n" (33.5 % -> 28.7 %), both used earlier in the reasoning, and raised "ctl" from 4.4 % to
  ~17 %. After: the 422 tokens of spaces / line breaks alone (35B vocab) keep their logits, so "ctl" stays near the
  model's own ~4 %; word tokens are still penalized. Only when the request sets no presence_penalty; Gemma
  unchanged. `test_sampler`: ALL OK, with three new checks.
- **2026-11-09, exes linked with `/CETCOMPAT`** (CPU shadow stack allowed; build.ps1), plus load-time checks of
  tensor shapes and a GGUF's array counts (`zero/engine_load.h`, `zero/engine_setup.h`, `src/gguf.h`). Meant to be
  bit-identical: `runz --dump-logits`, 24 tokens, the build before (8b975c4) against the build after: Qwen3.5 4B
  Q4_K_XL identical, Gemma 4 E4B Q4_0 identical; Qwen3.6 35B-A3B package (experts streamed), 12 tokens: identical.
  Speed: 4B 16.13 -> 17.43 tok/s, E4B 18.72 -> 18.33 (one run each, the laptop's usual spread).

- **2026-11-03, every exe built with Control Flow Guard** (`/guard:cf`, compiler and linker; build.ps1). Gemma 4
  E4B, `runz --bench-pp 1024 --n 64`, best of 2 per build, builds alternated: without 14.06 tok/s generation / 691.6
  prompt, then 15.00 / 737.1; with 13.46 / 701.9, 13.56 / 704.5, then 15.28 / 743.9: no difference beyond the laptop's
  run-to-run noise. Logits (`--dump-logits`, 16 tokens) bit-identical.

- **2026-11-03, the 2-8 token GEMV (MTP / DFlash2 verification) with 128 registers per thread on discrete GPUs**
  (`ARC_GEMV_MT_GRF=256` goes back). Measured by the owner of 4x Arc Pro B60 (issue #4, `decode_try.ps1`, one B60,
  Qwen3.8 27B IQ3_S, 256 tokens greedy, best of 2): MTP 43.3 -> 47.1 tok/s (+8.8 %), 61.1 % of drafts accepted in
  both. The iGPUs keep 256: on the 125H, forced to 128 (27B `--mtp`, 256 tokens, warm run) 11.78 -> 9.57 tok/s, the
  same tokens. Laptop default: the same kernel builds as before, greedy tokens identical to the run before the change.

- **2026-11-02, Gemma 4 31B (new) and a tight-memory mode for dense models that nearly fill an iGPU's share**
  (Engine::plan_tight). It applies when weights are over 85 % of the share, so only the 31B among the models here:
  27B, 35B and E4B plan the same contexts as before.
  - Before: the 31B planned 4,096 tokens, which did not fit (rings of 9,216 rows at chunk 4096).
  - After: chunk 1024, rings of one chunk's margin, and part of the weights in host memory, bounded by the RAM
    free. 2,048 tokens of context with ~25 GB of RAM free (1,024 with images).
  - Host-memory weights: logits bit-identical to none.
  - Prompt (2K): chunk 1024 48.6 tok/s vs chunk 2048 47.8.
  - Generation: 3.08 vs 3.11 tok/s with and without host weights; 3.62 plain and 7.82 with the drafter in the
    server (the same answer).
  - KL against f32 (536-token code prompt): 0.00000 prompt and decode.
- **2026-11-02, split 35B attention by q-head** (`ARC_TP_ATT_QSPLIT=1`, opt-in, multi-GPU only). ARC_TP_SIM 4
  shards: KL to one GPU 0.0109 vs 0.0076 with the attention whole (both in the 4-shard range); 2 shards
  bit-identical. Speed: to be measured on B60s.

- **2026-11-02, split MoE prompts: gate / up through moe_rg** (multi-GPU only). Laptop, ARC_TP_SIM (one iGPU:
  ratios only), Qwen3.6 35B over 2, `--bench-pp 1024`: 498.7 -> 511.9 tok/s. KL against one GPU, 5 positions with
  the same context: mean 0.0113 -> 0.0066. One GPU bit-identical; split 27B bit-identical.

- **2026-11-02, an f16 XMX prompt GEMM for W8 weights** (`ARC_X16=1`, discrete GPUs with XMX; off by default
  until measured). Before, on a Pro B60, 27B 4K prompt: int8 XMX 450 tok/s, DP4a 406, int8 XMX with 128 registers
  617. After: to be measured on the B60. This laptop has no XMX, so DPAS was emulated (`ARC_X16_TRY=1`) on Qwen3.8 27B
  IQ3_S, `--perplexity USAGE.md`, 4 chunks of 512:
  - perplexity 6.2847 -> 6.2797;
  - KL against the DP4a path: mean 0.00069, max 0.0178;
  - same top token: 98.6 %.
  The start-time check's largest error was 3.1e-4 of the result. Without `ARC_X16` the logits are bit-identical
  (35B, one GPU).

- **2026-11-02, batched decoding over a split model** (multi-GPU only). Laptop, ARC_TP_SIM (one iGPU: ratios only),
  `runz --bench-batch 4`: 27B over 2 "GPUs" 4.0 -> 12.4 tok/s together with 4 slots (3.26x); 35B over 4 10.2 -> 24.6
  (2.41x; one GPU 2.82x). Batched logits bit-identical to each slot alone (8 steps x 4 slots); one GPU bit-identical
  to the build before. Speed on B60s: to be measured.

- **2026-11-02, split prompts sum through an f16 reduce-scatter** (multi-GPU only). Bytes through host memory per
  sum and GPU, in f32 part sizes: 4 GPUs 5 -> 1.1 (4.4x fewer), 2 GPUs 3 -> 0.75 (4x). Speed: to be measured on the 4x
  B60 (before: 35B prompt 3,232 tok/s on 1 GPU, 2,040-2,122 on 2-4). Accuracy, ARC_TP_SIM on the laptop, 1,687-token
  prompt + 8 tokens against one GPU: 27B KL mean 0.0016 (2 GPUs) / 0.0018 (4), max 0.0035, before 0.0012 / 0.0009;
  greedy text the same. One GPU: bit-identical to the build before.

- **2026-11-02, dense prompt GEMM with 128 registers per thread on discrete GPUs** (measured by the owner of 4x Arc
  Pro B60, issue #4; one B60, Qwen3.8 27B IQ3_S, 4,096-token prompt, best of 3): 449.7 -> 617.5 tok/s (+37 %); the XMX
  check passed. DP4a only: 406.5. The MoE expert GEMMs keep 256 (`ARC_MOE_GRF=128` to measure). iGPUs, with XMX or
  not, keep 256: on the 125H (35B, forced on with `ARC_XMX_TRY`) 128 gave 519 -> 194 tok/s, and 148 with the MoE
  GEMMs at 128 too. Laptop default: the same kernel builds as before, logits bit-identical. Same B60, Qwen3.6
  35B-A3B (`--gpus N`, before this change): prompt 3,232 / 2,076 / 2,122 / 2,040 tok/s on 1 / 2 / 3 / 4 GPUs, 65-80
  % of the split runs waiting on the sums through host memory; generation 77.5 / 92.2 / 95.3 / 101.7 tok/s.

- **2026-11-01, multi-GPU MoE (Qwen3.6 35B-A3B) and experts in RAM.** One GPU: logits bit-identical to the build
  before (1,687-token prompt + 32 tokens; full cache, and 1.2 GiB at 50 % hits); speed best of two 608 vs 612 tok/s
  prompt, 21.6 vs 21.8 tok/s generation (noise). Split (ARC_TP_SIM, one iGPU: speeds mean nothing): KL to one GPU
  over the first 4 positions 0.007-0.023, as one GPU's own between chunk sizes 512 and 8192 (0.0026-0.017). RAM
  tier forced on the laptop (4 GiB cache): bit-identical; generation 13.1 vs 13.3 tok/s, prompt 275 vs 372 tok/s
  (off by default on an iGPU). Flash Next after its re-download, the same 1,687-token prompt: bit-identical to the
  build before in the default and precise modes; default 98.1 (before) vs 93.4-97.0 tok/s prompt, 6.19 vs 6.15-6.37
  tok/s generation; precise 54.4 vs 55.5-59.6 / 5.28 vs 5.20-5.21.

| Date | Change | Before | After | Answers |
|---|---|---|---|---|
| 11-21 | **A layer split, `runz --gpus N --split layer` (first form; QUEUE row 50's L1 + L2)** (`zero/mgpu/engine_pp.h` PpEngine; `EngineOptions` pp_begin / pp_end: a stage loads its layers only, the first embeds, the last has the head; `--tensor-split` shares) | only the tensor split (sums every layer) | a stage per GPU, one hand-off a chunk / token through host memory; speed on real GPUs not measured yet (asked) | `ARC_TP_SIM=1` against one GPU, the logits of the prompt and every generated token byte for byte: the 4B (40 / 2,290-token prompts, 32 / 16 tokens) and the 27B (2,290 tokens, 4,096- and 512-token chunks, the layer-major path), 2 and 3 stages, `--tensor-split 1,3`; the default path byte for byte .21.15's (4B, 27B) |
| 11-21 | **The layer split in the server, `serverz --gpus N --split layer` / `--tensor-split`** (`zero/mgpu/engine_pp.h` serve / pp_mirror_start / finish: the last stage, now on GPU 0, is the server's engine and each call that changes a conversation runs on the earlier stages first; `forward_batch` with a stage's rows in and out; `--ctx auto` probes every stage on its GPU and takes the smallest context; the catalog row `split_layer`, with a value placeholder now written `<GiB>`) | serverz: only the tensor split; runz: GPU 0 held the first layers | serverz with 2 and 3 stages; in runz too GPU 0 holds the last layers and the head; speed on real GPUs not measured yet | `ARC_TP_SIM=1`, the 4B, `--slots 2`: two prompts one at a time and two at once (90-92 batched steps), 96 tokens each with the reasoning, the same text as one GPU for 2 and 3 stages; runz's logits byte for byte as before the change (one GPU, 2 and 3 stages: 9F9B575CD4340C40 for all three); `--ctx auto --tensor-split 1,3`: stages of 24 and 8 layers sized, served; without a split the code takes the same branches as before (pp_first / pp_last true, no mirror front), not measured separately |
| 11-21 | **The B60's die, its own defaults (`xe2_g21`: discrete, 16-lane XMX, PCI device 0xE200-0xE21F, BMG-G21: a Pro B60, B580, B50; not the B65, 0xE222, the B70's die)**: the prompt GEMM 64 x 32, WGX 8, the 2D prefetch 1 chunk ahead (`zero/xe2/engine_xw.h` xw_tm / xw_nc / xw_wgx / xw_pfd_v); the one-token GEMVs' rows by type (`ARC_GEMV_WAVE`'s single-token part off, `xe2_gemv_rows`) | a Pro B60, the 27B IQ3_S: prompt 512 / 4K / 32K 1,109.9 / 1,872.5 / 1,619.3 tok/s (skipzx-lab, #57, Linux, ec99a4a); generation 23.29 (skipzx-lab, .21.13) and 23.36 (MaineTim, #19, 0cf5283) | prompt **1,171.8 / 1,954.2 / 1,680.0** (+5.6 / +4.4 / +3.7 %, the same switches by hand, phase X's x4); generation **24.10** (+3.5 %) and **23.91** (+2.4 %) with `ARC_GEMV_WAVE=0` | the logits the same as the defaults' at each context and in each generation run (the sweeps' hash checks); the prompt form checked bit for bit at start as every form; the laptop's logits byte for byte as before (9F9B575CD4340C40, the 4B, 32 tokens); the B70 and other GPUs: the same code path as before (`xe2_g21` false) |
| 11-21 | **1,280 GPU threads or fewer (`xe2_t1280`: the B60's die and the Pro B65): the one-token GEMVs' rows by type and 4 MTP drafts** (`zero/xe2/engine_xe2.h` xe2_gemv_rows, xe2_mtp_drafts; before, the GEMV rule went by the B60's device ID and the drafts were 3) | a Pro B65 (teodortomas, #47, release .21.02), the 27B IQ3_S: generation 24.21 tok/s; drafting on the sweep's code question 41.63 (3 drafts) | **25.36** (+4.8 %) with `ARC_GEMV_WAVE=0`; **46.22** (+11 %) with 4 drafts (6: 46.59) | the logits the same as the defaults' (the sweep's H phase), every drafted text the plain one's; the laptop's logits byte for byte as before (9F9B575CD4340C40); the B70 (2,048 threads) unchanged |
| 11-21 | **The QSA 27B with its trained indexer (QUEUE LC2)** (`zero/engine_setup.h` the QSA settings for a dense qwen35; `engine_stream.h` the indexer and its `k_norm.pre_weight`; `kernels/ops_flashnext.cl` qsa_pool / qsa_tail `-DQSA_PRE`, qsa_select `-DQSA_OWN`; the tails in the first DeltaNet layer's state, `engine_qwen.h` qsa_spec_save / qsa_rollback for drafting; `engine_alloc.h` the indexer buffers for any QSA model, not only Flash Next; `tools/ref_forward.cpp` the same selection) | the file read as a dense qwen35, its indexer ignored | QSA on 16 layers; a prompt up to 2,048 tokens still dense, so the same logits as before (KL 0.00079 both ways); speed of long prompts not measured | the laptop, 480 tokens of USAGE.md, the selection cut to 64 keys on both sides (`ARC_QSA_TOPK=64`, `REF_TOPK=64`): KL against its own f32 reference **0.00140** (max 0.0376), top token 475 / 480; dense against dense 0.00079 (max 0.0276), 471 / 480; QSA against the dense reference 0.0184 (450 / 480). `--mtp`: the same text as plain with 64 keys (92 drafts rejected, the tails rolled back) and with the default. Flash Next: logits and text byte for byte release .21.18's, plain and with DFlash2 drafting |
| 11-21 | **The leaner 16-lane prefetch, opt-in (`ARC_GEMM_XW_PFL=1`; the user: "make gemm leaner")** (`zero/kernels/gemm_xw.cl` -DXW_PFL: the chunk index clamped, the weights' bases before the loop, each sub-group's token rows by construction; `zero/xe2/engine_xw.h` xw_pfl) | ocloc, the loop for 128 DPAS: bmg-g31 default 718 (37 branches), its gate+up 658, bmg-g21 64 x 32 821 (69), ptl-h plain 574 | **503** (1 branch), 502, **464** (1), 502; no spill; speed not measured yet (asked) | the same prefetches, so bit-identical by construction; the laptop with the 16-lane kernel emulated (`ARC_GEMM_XW_TRY=1 ARC_GEMM_XW_LANES=16 ARC_GEMM_XW_PF=1`), the 4B on 480 tokens: logits byte for byte with and without it (08F6BF2B40281DA7), the start check passed; off: the kernel's code as before (`#if`) |
| 11-21 | **The QSA 27B with full attention by default; its indexer opt-in, `ARC_QSA=1`** (the user: "Actually I like full attention"; `zero/engine_setup.h`; the catalog row `qsa`) | release .21.19: QSA on by default (KL against full attention 0.0184 at 64 keys) | full attention unless `ARC_QSA=1`; `ARC_QSA_DENSE=1` still full attention | the default's logits byte for byte .21.19's with `ARC_QSA_DENSE=1` (F2763E4E6A48FE5E, the 27B on 480 tokens + 8); `ARC_QSA=1` with 64 keys against its own sparse reference 0.00140 again (475 / 480); Flash Next unchanged |
| 11-22 | **`ARC_GEMV_DEEP=D`, opt-in: D windows of the one-token GEMV in flight** (`zero/kernels/decode.cl` -DGEMV_DEEP: a ring of D windows in registers, read in GEMV_DB's order; `zero/xe2/engine_xe2.h` xe2_gemv_pf kind 3) | GEMV_DB: one ~220-byte window a sub-group in flight; a Pro B65 at 42 % of its bandwidth with the decode skipped (#47) | ocloc: the IQ3_S loop 250 -> 279 / 280 / 296 instructions at D 2 / 4 / 8 (bmg), no spill on bmg-g21 / g31 up to D 8 with 4 rows; dg2 spills from D 4 with 4 rows (30 / 72 scratch messages); speed asked of the B65 / B70 | bit-identical: the laptop's 4B (06EAEB9DEEDFEB05) and 27B IQ3_S (210A9AE496A42A77) byte for byte at D 2 / 4 / 8 against off; off: the kernel as before (`#ifdef`); the laptop slower with it (its reads near its bandwidth already) |
| 11-22 | **`ARC_GV_SGNPOP=1`, opt-in: the GEMV's signs computed, not looked up (skipzx-lab's PR #79)** (`zero/kernels/decode.cl` vblock `KSG`: the sign table `ksigns_iq2xs` is the 7-bit index with its parity as bit 7, all 128 entries (checked against `src/iq_tables.h`), so IQ3_XXS / IQ2_XXS / IQ2_XS take a popcount instead of 4 random local-memory reads a 32-block; `zero/xe2/engine_xe2.h` xe2_gv_sgn in the gemv / gemv_gu / gemv_mt builds) | a Pro B60 (skipzx-lab, #57, Linux, 8ecffa8), the 27B `--bench-pp 128 --n 64`, A B B A twice: 24.04 / 24.08 / 24.13 / 24.12 tok/s; `bench/gemv_bench` its 21 IQ3_XXS gates (`GB_TYPE=18`): 0.122 ms a matrix at best | 24.50 / 24.49 / 24.50 / 24.45 tok/s (**+1.6 %**); 0.113 ms | bit for bit: the B60's logits the same hash both ways (9333c5551ddebfb2); the laptop's 27B (555119547C064415), the 27B with `--mtp` (692EEA9F1FE48406) and the 4B (3590BA8FF976100E) byte for byte on and off; gemv_bench's bitwise check the same on IQ3_XXS / IQ2_XXS / IQ2_XS / IQ2_S |
| 11-22 | **`ARC_GV_SGNPOP=1` on a Pro B65 (measured, stays opt-in)** (teodortomas, #47, release 2026.11.22.08, the 27B `--bench-pp 128 --n 64`, A B B A) | off: tg64 23.24 / 22.85 tok/s, median step 43.15 ms | on: 23.29 / 23.16 tok/s (**+0.8 %**), median 42.75 ms | logits the same hash both ways (9333c555...). With the B60's +1.3-1.6 % under the 2 % bar on its own: opt-in; the B70 still asked (#27). The larger gain left is the IQ3_XXS gemv_v codebook lookups |
| 11-22 | **Flash Next: full attention as an option (`ARC_QSA=0`), its trained sparse attention the default** (`zero/engine_setup.h` qsa_env, hp.qsa_off: the QSA layers take the dense branch, the indexer's work skipped; the QSA 27B unchanged, full unless `ARC_QSA=1`) | release .21.21: Flash Next sparse only | `ARC_QSA=0` full attention | the laptop, prose3584, the last 256 positions (REF_ALL_FROM / ARC_KL_FROM 3328): full against its dense f32 reference **0.00855** (max 0.215, top 241 / 256); the sparse default against its sparse reference 0.00914 (239 / 256); full against sparse 0.01116, sparse against dense 0.01087; precise full 0.00471, precise sparse 0.00599. The default byte for byte .21.21's (9941A1C32BA71B86, 3,584 tokens; C98DD4D6AB4AF401 with DFlash2); the QSA 27B's default .21.21's (F2763E4E6A48FE5E); speed not measured here (asked of the cards) |
| 11-22 | **Panther Lake's iGPU: the 2D GEMM form by default** (`zrt::panther_lake`, device 0xB080-0xB0BF; `zero/xe2/engine_xw.h` xw_2d_discrete_) | an Arc B390 (n005, #74, Core Ultra X7 358H, LPDDR5-7467, Linux, .21.18), the 27B: 4K prompt 428.8 / 417.2 tok/s (plain loads) | **504.2 / 485.0** (+16-18 %, `ARC_GEMM_XW_2D=1`); generation 6.8 either way | the logits the same (his d0 / d3 hashes 9333c555...); the start check bit for bit as every form; Lunar Lake (0x64A0) and the laptop unchanged (9F9B575CD4340C40) |
| 11-22 | **Panther Lake's 2D GEMM default under Linux only** (`zero/xe2/engine_xw.h` xw_init, `#ifdef _WIN32`) | release .22.01: the 2D form by default on every Panther Lake iGPU | Windows: the plain form again; Linux: 2D as before | a B390 under Windows (gee456, #49, SO-DIMM DDR5 ~75 GB/s, the full sweep on .21.05): pp4096 631.0 default, 550.2 with `ARC_GEMM_XW_2D=1` (-12.8 %), 540.5 with =2, drift 608.0; against n005's Linux +16-18 % (#74); the form's results unchanged (checked at start) |
| 11-22 | **A layer split over unlike GPUs (QUEUE P0)** (`zero/clrt.h`: `rcl::device_for` a compiler device and context per GPU kind, `ClRt::init` reads and builds for the engine's own GPU, `open_devices(..., mixed)` for `--split layer`; `ARC_GEMM_XW_WGX`'s default per engine) | `--split layer` refused GPUs of another kind (every engine compiled through GPU 0's compiler) | each stage compiles for its own GPU; the tensor split still one kind | one GPU: the laptop's logits byte for byte as before (9F9B575CD4340C40); `ARC_TP_SIM` 2 and 3 stages byte for byte one GPU's; on real unlike cards a KL check (each runs its own kernel forms), asked of skipzx-lab's B60 + A770 |
| 11-22 | **DeepSeek-V4.1 prompts layer by layer (`ARC_DS_LM`, opt-in; QUEUE K1's rest)** (`zero/engine_ds41.h`: `DsChunkBufs`, a set of the buffers a chunk carries between layers (RoPE tables, Engram rows, the FFN mix, the indexer's selection, the candidate map) per chunk of the segment; `forward_layer_major` takes DeepSeek with `ARC_DS_LM`) | chunk by chunk: each matrix and streamed expert read once per 1,024-token chunk | `ARC_DS_LM=1`: once per 4,096-token segment (`=N`: N tokens); VRAM +~400 MB on the real model (the segment's residual streams, 4 x 5,120 floats a row over 4,096 + 1,024 rows, from the expert cache; counted by `--ctx auto`) | the tiny DeepSeek, 1,500 tokens in 256-token chunks: `--dump-logits` byte for byte at 1, 2 and 3 chunks a segment and under `ARC_TP_SIM=1 --gpus 2`; the per-chunk buffers switched off: different (the path runs); speed asked of the DeepSeek owners |
| 11-22 | **`ARC_GEMM_XW_PFL=2` on a B60 (measured, no change)** (skipzx-lab, #57, .22.01, the 27B, A B B A) | `ARC_GEMM_XW_PFL` unset (0 on the B60): pp4096 1,951.0 / 1,950.4, pp512 1,171.1 / 1,165.7 tok/s | `=2`: pp4096 1,951.1 / 1,951.8, pp512 1,172.8 / 1,171.2 tok/s | a tie: form 2 wins back form 1's -6.6 %, nothing more; the B60 keeps 0 by default (the B65 keeps 1) |
| 11-22 | **`ARC_GEMV_DEEP` on a B60 (measured, no change)** (skipzx-lab, #57, .22.01, the 27B) | default (GEMV_DB): tg64 24.09, again 24.10 tok/s | D 2 / 4 / 8: 22.25 / 22.02 / 21.76 tok/s (-7.7 to -9.7 %) | logits byte for byte the same; no default on the B60. Its per-type GEMV bench: IQ3_XXS gate on gemv_v 278-282 GB/s at 2 / 4 / 8 rows (the slowest; GEMV_DEEP does not touch gemv_v), IQ3_S up 293, IQ3_S down 344, IQ4_XS gate 362, Q4_K gate 380 |
| 11-22 | **`ARC_GEMV_DEEP` on a Pro B65 (measured, no change)** (teodortomas, #47, .22.02, the 27B, `ARC_GV_PROBE=1`) | default: 243.7 GB/s (21.53 tok/s); the probe alone (reads, no math) 253.6 GB/s | probe + D 2 / 4 / 8: 245.0 / 246.8 / 243.1 GB/s; gate / up / down 2-6 % below the probe alone | flat, as on the B60: more windows in flight do not raise the reads, so the bytes-in-flight model is not the whole story (the probe without math stops at ~42 % of gpu_bench's 598 GB/s); no default. Next: a layout probe (rows interleaved by window against row-major) |
| 11-22 | **`--ctx auto` with `--mtp` trades the prompt chunk for context (QUEUE row 20, skipzx-lab #45)** (`tools/server_catalog.h` `mtp_trade_chunk`: under 32,768 tokens (or none), chunks of 2,048 then 1,024 tried, the most context kept; the server's load and the model list; `ARC_GPU_MEM_GB` caps the GPU memory the fit checks count) | the laptop's 27B `--mtp --no-dflash --ctx auto`, `ARC_GPU_MEM_GB=15`: 12,288 tokens at chunk 4,096; `=14`: refused (13.4 GiB without context) | 40,960 tokens at chunk 1,024; `=14`: 12,288 at 1,024 | `--dump-logits` at chunks 4,096 / 2,048 / 1,024 byte for byte (6,359-token prompt + 32 tokens); the prompt 57.0 -> 58.7 -> 59.5 s on the laptop |
| 11-22 | **Flash Next's full attention on a B60 (measured, no change)** (skipzx-lab, #57, 8ecffa8, 14.9 GiB of experts cached) | default (its trained sparse attention): pp4096 501.7, pp32768 628.5, pp65536 572.0 tok/s | `ARC_QSA=0` (full): pp4096 536.9 (a repeat in reverse order: 533-535 both, so ~0 %), pp32768 692.9 (+10 %), pp65536 644.0 (+13 %) tok/s | generation noise (expert misses, 30 ms - 1 s steps); the default stays sparse (the user's choice) until the other cards' pairs come (#27 / #73 / #47) |
| 11-22 | **Flash Next's full attention on a Pro B70 (measured, no change)** (Daleang, #73) | default (its trained sparse attention): pp4096 1,124.6, pp32768 1,062.7, pp65536 975.2 tok/s; tg64 26-31 | `ARC_QSA=0` (full): pp4096 1,183.9 (+5 %), pp32768 1,161.0 (+9 %), pp65536 1,089.1 (+12 %) tok/s; tg64 27-34 | the second B-series card after the B60 (+10-13 % at 32K / 64K). The default stays sparse (the user's choice). The same card's KL is over the limit in both forms (0.057 default, 0.051 full, kl_options.sh on 211ecd6), under study; a full default waits on that |
| 11-22 | **MoE models on a layer split** (`zero/engine_load.h` the split's model check; `zero/xcache.h` init's keep: a stage's cache for its own layers' experts; `zero/engine_stream.h` the stage's .lru; `zero/engine.h` --ctx auto's cache floor for a split and the stage line) | `--split layer` refused MoE models | Qwen's standard MoE models run; each stage caches its own experts (the laptop's 35B: 7.03 + 7.67 GiB = the model's 14.7) | the 35B over 2 simulated stages (ARC_TP_SIM=1), a prompt + 8: byte for byte one GPU's (8008AB0B1E2171F4), also with 2 GiB caches (26-28 % of each stage's experts, misses streamed); the 4B split unchanged (286C2E2C46A53B1C); speed on two cards asked (skipzx-lab #57) |
| 11-22 | **A layer split's RAM tier: one budget** (`zero/mgpu/engine_pp.h`: half the free RAM beyond 16 GiB, at most 32 GiB a stage and 128 GiB in all, by the stage's share of the layers, measured before any stage pins) | each stage the one-GPU rule, the free RAM less 16 GiB, the stages built one after another | shared, as a tensor split's | not measurable on the laptop (an iGPU has no tier); the stage lines on two cards asked |
| 11-22 | **Flash Next's KL on markdown (measured, no change)** (bench/kl_options.ps1 on the laptop, 480 tokens of USAGE.md from position 0, the IQ3_S package, 2cc3252) | Daleang's B70 (#73, 211ecd6): default 0.05698, full 0.05103, precise 0.03376, precise + full 0.02883 | the laptop: default **0.04974** (max 0.710, top 438 / 480), full 0.04150 (450), precise 0.03556 (455), precise + full 0.02851 (448) | the same on both GPUs, so no B-series path: over the limit (0.02 default, 0.015 precise) on this text everywhere; the earlier 0.0086-0.0091 were prose at positions 3,328-3,583. Precise's two passes halve it: the activations' int8 rounding on this text is the suspect (QUEUE) |
| 11-22 | **Flash Next on markdown: what int8 activations allow (measured, no change)** (tools/ref_forward REF_Q=all with REF_Q2 per group, per-32 blocks, against the pure f32 reference; the 480 USAGE.md tokens, dense attention) | the engine: default 0.0415, precise 0.0285 (ARC_QSA=0 against the dense reference) | the reference with its inputs rounded: once **0.0556**; two passes for the router alone 0.0599, the routed experts alone 0.0548, the dense rest alone 0.0549, router + dense 0.0504, router + experts 0.0599; every input on two passes **0.0073** | the default mode is what one-pass int8 activations allow on this text (the engine 0.042 against the simulation's 0.056): no engine bug. No group can stay on one pass: the expert choices at near ties (10th / 11th 0.002-0.05 apart) flip from whatever error is left, 15-16 of 48 layers at the worst token. Precise mode is 4x its floor (0.0285 against 0.0073): a prompt-only kernel at layer 0 and the PLE block at layer 1 (QUEUE). Test switch ARC_FN_RT32=1 (the router in f32 on BF16 rows alone: 0.0441); ref_forward REF_ROUTES for qwen4exp |
| 11-22 | **Flash Next's precise mode exact where it was not: the PLE block's key / value as the file's BF16 rows on f32 inputs, and the prompt chunks' Q4_K / Q5_K / Q2_K rows with their mins (gemm.cl 102 / 103) instead of requantized** (runz --kl-ref on the laptop, ARC_FN_PRECISE=1: 480 USAGE.md tokens against the dense f32 reference with ARC_QSA=0; prose: the last 256 of 3,584 tokens against the dense reference, ARC_KL_FROM=3328) | markdown 0.0285 (max 0.847, top 448 / 480), token by token 0.0274; prose 0.00789 (240 / 256); 3,584-token prompt 76.3 tok/s; generation GPU time 7,575 ms for 64 tokens | markdown **0.00334** (max 0.246, 471 / 480), token by token **0.00207** (474 / 480); prose 0.00725 (243 / 256); 74.8 tok/s (-2 %); 7,731 ms (+2 %, the PLE GEMVs 39 -> 62 ms) | Block by block against the reference with two-pass int8 inputs (83 tokens): the PLE value was 0.45 % off and its key 0.15 % (BF16 rows requantized to Q8_0 at load), now 0.0001 %; layer 0's prompt chunk 0.074 % -> 0.009 %, as token by token (its Q4_K attn_gate was requantized for the min-free GEMM, ~1/16 of a step). Below the 0.0073 the simulation allowed, the PLE block being f32 now. The fast mode bit-identical (the rows dump 8E443C7E66F1F7D1 before and after). ARC_W8_MINS=0: the requantized rows again. +30 MB of GPU memory in precise mode (the PLE rows in BF16, not Q8_0). Sparse attention: 3,584 tokens of prose against the sparse reference (the last 256) precise 0.00304 (252 / 256), fast 0.00914; the 480 markdown tokens with the 64-key test cut (ARC_QSA_TOPK=64 against ref_sparse64, the selection at short positions) precise 0.0356 -> 0.0209 (451 / 480), token by token 0.0221, fast 0.0497: over the limit only under that cut, the block selection's near ties a part of their own (QUEUE) |
| 11-22 | **Flash Next's default: the precise mode (the user's choice)** (the laptop, runz, as the row above) | the default (fast mode): markdown 0.0415 (max 0.626, 450 / 480), token by token 0.0413; prose 0.0109 (238 / 256); 3,584-token prompt 127.7 tok/s; generation 5.37-5.52 tok/s (128 tokens; the experts on the SSD make it noisy); automatic context 131,072 | precise: 0.0033 / 0.0021, 0.0073; **74.8 tok/s (59 %)**; 4.82-4.91 tok/s; automatic context 106,496 (f16 keys and values) | `ARC_FN_PRECISE=0`, `serverz --fast`, `zero-server -Fast`, the model `flash-fast`: the fast mode, bit-identical to the default before (8E443C7E66F1F7D1). In precise mode the system-prompt cache and saved conversations are off (float attention) |
| 11-22 | **A layer split's weights kept on the cards** (`zero/engine_sessions.h` plan_tight: a stage counts only the tensors it loads; MaineTim, two B60s, #44) | 211ecd6, the 27B over 2 B60s, `serverz --split layer --ctx auto`: 4.64 / 6.15 GiB of each stage's weights in host memory, 0.91 tok/s, first token 41.2 s (runz on the same split 23.2-23.3) | 2cc3252: `--ctx auto` 172,032 (stage 0's resident answer), no weights in host memory, 159 W8 matrices resident (10.12 GiB); server generation **23.11 tok/s**, first token 1.08 s; memory weights 17.83 + buffers 1.49 + context 2.73 of 22.71 GiB | the 4B over 2 simulated stages (ARC_TP_SIM=1) byte for byte one GPU's (286C2E2C46A53B1C); one GPU's path unchanged (its range is every layer); confirmed on MaineTim's 2 B60s (#44). Left for plan B.1: stage 1 still reports "262144 tokens with just-in-time weights" beside its resident answer (the smallest over the stages hides it) |
| 11-22 | **MoE generation: the expert lists copied without a host wait** (`zero/engine_moe.h` write_lists; `ARC_XLIST_SYNC=1` the old blocking writes) | each split layer: two blocking writes, four host waits (clrt.h's bounce buffer); skipzx-lab's B60 (#57, Flash Next + 128, `ARC_XCPU=1`): ~2.0-2.2 s of "input reads" a run | the two lists from host memory of their own, copied in order with the kernels, no wait | Flash Next on the laptop, a text prompt + 32: the logits of every step byte for byte the same (DEC1BE2C459C04BE), through split layers (1,077-3,669 misses); speed to measure on a B60 (ARC_XCPU=0 / 1, with and without ARC_XLIST_SYNC=1) |
| 11-22 | **`gpu_bench --gemv-layout` on a B60 (measured; the layout idea ruled out)** (skipzx-lab, #57, .22.06) | the GEMV's reads, rows one after the other: 448-453 GB/s at every window (64-512 B) and rows a sub-group (1-8); dense reads 452.8 | interleaved by window: the same (only 64 B / 1 row 429 and interleaved 512 B / 8 rows 433 lower) | no weight re-layout; next, `--rows N` (one matrix a launch, back to back): whether short launches cost the bandwidth |
| 11-22 | **`gpu_bench --gemv-layout` on a Pro B65 (measured; the layout idea ruled out there too)** (teodortomas, #47, .22.06) | rows one after the other: 597-602 GB/s at windows of 256 B and more; dense reads 597.8-600.7 | interleaved by window: the same | only the smallest windows lower (1 row x 64 B 433.6, 128 B 564); no re-layout; `--rows N` next |
| 11-22 | **`gpu_bench --gemv-layout` on a Pro B70 (measured; the layout idea ruled out on all three B-series dies)** (friskens, #12, Windows, .22.06) | rows one after the other: 600-603 GB/s | interleaved by window: the same; dense reads 601-602 | as the B60 (448-453) and the B65 (597-602): the layout of the weights is not what holds the GEMV; no re-layout |
| 11-22 | **`gpu_bench --gemv-layout --rows N` on a B60 (measured, no change)** (skipzx-lab, #57, 812668f) | one launch over the whole buffer: 448-453 GB/s | one matrix a launch, back to back: 17,408 rows 406-440 GB/s (-2 to -10 %), 5,120 rows 367-419 (-8 to -19 %) | short launches cost a little, not the GEMV's gap (~280 GB/s on IQ3_XXS): the kernel's own work is the larger part (its signs: PR #79; its codebook next) |
| 11-22 | **The two-driver layer split on real cards (P0's real test)** (skipzx-lab, #57, 812668f, Linux: a B60 on driver 0, an A770 on driver 1) | the B60 alone, the 27B on his ~7.6K-token text: prompt 1,720.4 tok/s, generation 23.66 | `--gpus 2 --split layer`: "GPU 1 is on another Level Zero driver than GPU 0: its own context"; the A770's stage on its own forms (gemm_xw8 32 x 16, the 140T preset, `ARC_BATCH=64`), the B60's on 64 x 32; prompt 1,115.8 / 1,123.8, generation 21.97 / 22.07 tok/s | the top-10 the same as the B60 alone to 4 decimals; it runs and agrees. Slower than the B60 alone, as a layer split over a slower second card is (a token visits both) |
| 11-22 | **`--ctx auto` with `--mtp` on an A770 (row 20 confirmed)** (skipzx-lab, #45, `serverz --mtp --ctx auto`, the 27B) | .21.x: 8,192 tokens of context with `--mtp` | "prompt chunks of 1024 tokens instead of the default, for 40960 tokens of context instead of 8192" | as on the laptop at a 15 GiB cap (12,288 -> 40,960); the logits byte for byte at chunks 4,096 / 2,048 / 1,024 (the laptop) |
| 11-22 | **Flash Next's BF16 mixer rows: where their cost is, and `ARC_HCF_NB` (opt-in)** (`zero/kernels/ops_flashnext.cl` hc_gemm_f32 -DHCF_NB: 1 / 2 / 4 output columns a work-item, each input read once into registers for all of them; NB 4 at 256 registers) | a Pro B70 (Daleang, #73, .22.10), pp4096: default 1,169.6 / 1,120.2 tok/s, `ARC_FN_HCBF16=0` (the Q8_0 rows) 1,270.3 (+11 %); the laptop's 2K prompt --prof: the BF16 rows' prompt mixers on hc_gemm_f32 5,974 ms (37.1 %, 192 launches) against the Q8_0 rows' int8 hc_up + hc_down 953 ms | `ARC_HCF_NB=2` / `4`: on the laptop's iGPU slower (its 480-token hc_gemm_f32 1,086 -> 5,924 / 1,488 ms: spills, ocloc mtl 450 / 1,515 scratch messages at 128 registers); ocloc bmg-g31 no spill, the loop 1,102 / 1,772 / 3,030 instructions for 1 / 2 / 4 columns (about 0.7x a column at 4); the B70's speed asked | bit-identical (the same sums in the same order: the laptop's Flash Next 588171A4C3837739 at NB 1 / 2 / 4); the default (NB 1) the kernel as before. The gap to int8 is f32 vector arithmetic against XMX: the next step is an XMX form (two int8 planes for the BF16 rows and two for the inputs, KL-checked) |
| 11-22 | **A B390's 35B prompt in larger chunks (measured; `ARC_MOE_BIG_CHUNK=1`, opt-in)** (cjm801, #75, Core Ultra X9 378H, LPDDR5X-8533, Windows, .22.08, a 25.36 GiB share, Qwen3.6-35B-A3B-UD-Q4_K_M, experts 18.24 GiB all cached; `tools/server_catalog.h` moe_grow_chunk: `--ctx auto` on a standard MoE takes 16,384 or 8,192 where the context stays what 4,096 gave or at least 32,768) | pp16384 at the default chunk 4,096: 1,170.8 / 1,161.5 tok/s; at 4,096 decode_w8 5,076 ms (36.3 %, 2,240 launches), moe_gateup 2,005, moe_down 1,356, attention 999, gdn_recur 850, gemm_qkv 725 | `--chunk 8192` 1,342.4; `--chunk 16384` **1,713.8** (+47 %; OpenVINO GenAI 2026.4 on the same machine ~1,453 at 18K); runs 0 / 1 / 2 1,550 / 1,607 / 1,714 | opt-in until his logits are shown the same at --chunk 4096 and 16384 (asked); GU + WPF 1,140.9, `ARC_GEMM_XW_2D=1` 1,159.1, `ARC_XRAM_GB=0` 1,157.6: noise. A Q4_K expert form on XMX without the W8 pass (O3) would take the decode away at every chunk |
| 11-22 | **The RAM tier on smaller machines, and no copies of the cached experts in it (#80, StealthDrifter's B580)** (`zero/engine_stream.h`: one discrete GPU's tier the larger of the free RAM less 16 GiB and min(half the free RAM, the free RAM less 4 GiB); `zero/xcache.h`: the warm fill into the tier only where the tier alone holds the GPU's share) | a 32 GB machine: no tier; the 35B Q3_K_M (14.09 GB of experts, 6.31 GiB cached): 92 % of the experts found, 174 GB from the SSD in 150 s; with a tier, the cache's experts copied into it too (cache + tier >= share), 4-5 GB of SSD reads a reply | his own `--expert-ram-gb 7-8` (the size the new rule gives ~16 GB free): 97-98 % found, an uncached prompt 94-681 -> 1,358-1,532 tok/s; the new default not measured on his card yet (asked) | the same values computed: no logits change. A machine with more free RAM keeps its tier (the old rule wins there); iGPUs have none, as before; `ARC_XRAM_FILL=1` / `--expert-ram-gb` as before |
| 11-22 | **A standard MoE model's prompt chunk 8,192 by default under `--ctx auto` where it costs nothing (the user: "set --chunk of 35B to 8192"; the repair list A1 / B5)** (`tools/server_catalog.h` moe_grow_chunk: 8,192 when the same context and the same weights on the GPU as 4,096; `ARC_MOE_BIG_CHUNK=1`: 16,384 first, `=0`: off) | 4,096 (8,192 / 16,384 only with `ARC_MOE_BIG_CHUNK=1`, accepted down to a 32K context) | the laptop's 35B IQ4_XS, every expert cached, 10,752 tokens: 664.5 / 669.8 -> 695.8 / 698.2 tok/s at 8,192 (+4 %); a B390 with every expert on the GPU, 16K prompt 1,362-1,411 -> 1,659 (kludged, #74) | the logits byte for byte the same at 4,096 / 8,192 / 16,384 (the laptop: 4604C1913CE17557, 10,752 tokens; cjm801's B390, #75, .13, the 35B UD-Q4_K_M on 19,187 tokens of USAGE.md at 4,096 and 16,384: one SHA-256, 17f5db0f..., the same greedy tokens, the prompt 938 -> 1,403 tok/s at 16,384; there 16,384 would take the expert cache 18.24 -> 17.19 GiB, which the rule refuses: its weights on the GPU fall). Not where it costs: the laptop under `--ctx auto` (131,072 tokens) stays at 4,096, as 8,192 / 16,384 would take ~1 / 2.5 GB of its expert cache; before, `ARC_MOE_BIG_CHUNK=1` took 16,384 there silently. A split keeps 4,096 (list and load the same). runz keeps 4,096 unless `--chunk` |
| 11-22 | **A second Windows B390: the 2D GEMM form slower there too (measured, no change)** (cjm801, #75, LPDDR5X-8533, .22.08, the 27B) | pp4096 default (plain loads on Windows since .22.03): 632.7 / 620.6 / 623.1 | `ARC_GEMM_XW_2D=1` 529.5 / 531.7 (-15 %); gee456's GU + WPF=8 639.3 / 663.4 (+2-6 %) | as gee456's B390 (-12.8 %, #49), now with fast LPDDR5X, so the driver, not the memory: .22.03's Linux-only 2D rule stands; GU + WPF no default yet |
| 11-22 | **The B60's die keeps its 64 x 32 tile on compute runtime 26.40, with the lean loop (Linux)** (`zero/xe2/engine_xe2.h` xe2_g21_tile always the B60's tile, xe2_g21_lean the lean loop from 26.40; `zero/xe2/engine_xw.h` xw_pfl_form keys on it) | .22.09 on 26.40: the general 32 x 64 tile with the lean loop: skipzx-lab (#57, 26.40.40196.8, A B B A twice) 1,948.4 / 1,946.3, 1,949.4 / 1,948.9 tok/s | 64 x 32 with the lean loop (TM 64 NC 2 WGX 8 PF 3 PFD 1): **1,991.8 / 1,989.1, 1,989.4 / 1,984.6 (+2.2 % every pair**, +3.5 % over the plain 32 x 64); MaineTim (#19) 1,984.5 / 1,984.6 | two B60s agree; bit for bit (both cards 9333c5551ddebfb2; the laptop as before, 9F9B575CD4340C40); below 26.40 and on Windows unchanged (64 x 32 without the lean loop). Release .22.10 confirmed with the defaults on MaineTim's B60 (#19): the log "compute runtime 26.40 (26.40.40196): the B60's die's 64 x 32 prompt tile with the lean loop", pp4096 **1,984.1** tok/s, against 1,733 with .22.08's plain 64 x 32 on 26.40 (+14.5 %) |
| 11-22 | **The lean prompt loop on the B60's die from compute runtime 26.40 (Linux)** (`zero/xe2/engine_xw.h` xw_pfl_form: on where the B60's die takes the general 32 x 64 tile, xe2_g21_tile; below 26.40 and on Windows off as before) | two B60s on 26.40.40196, the 27B 4K prompt, the general tile (32 x 64): MaineTim (#19) 1,921.5; skipzx-lab (#57) 1,917-1,925 in four pairs | with `ARC_GEMM_XW_PFL=1`: 1,943.3 (+1.1 %); 1,947-1,949 (+1.3 %, every pair) | bit for bit (the same prefetches; both cards' logits 9333c5551ddebfb2); the laptop's as before (9F9B575CD4340C40). Also on 26.40: 64 x 32 + PFL=1 1,984.5 / 1,984.6 (MaineTim, +3.3 % over this), 64 x 32 + PFL=2 1,699.9 (the plain 64 x 32's level: the chunk test is what costs 64 x 32 there); skipzx-lab asked for 32 x 64 + PFL=1 against 64 x 32 + PFL=1 before that becomes the default |
| 11-22 | **Compute runtime 26.40 on a B60 and an A770 (measured, no change)** (skipzx-lab, #57, 26.40.40196.8, IGC 2.42.6) | 26.05.37020: B60 64 x 32 +4.3 % over 32 x 64; B60 generation 24.04-24.13; A770 4K prompt ~1,528 | B60: 32 x 64 1,916.4 / 1,923.1, 64 x 32 1,738.1 / 1,731.8 (-9.8 %, as MaineTim's: a second card); generation 24.33 / 24.38, `ARC_GV_SGNPOP=1` 24.59 / 24.70 (+1.3 %); A770: 4K 1,545 / 1,541, generation 22.47 | the same 104 spills in `xw_peak --all` stage 0, none of them 64 x 32; the logits on 26.40 the same bytes as on 26.05 (9333c5551ddebfb2) |
| 11-22 | **The B60's 64 x 32 prompt tile only below compute runtime 26.40 (Linux)** (`zero/xe2/engine_xe2.h` neo_ver / xe2_g21_tile: TM, NC, WGX and the 2D prefetch distance go to the general form from 26.40; Windows unchanged) | a B60 on 26.40.40196 (MaineTim, #19, CachyOS, the 27B), A B A B pp4096: 64 x 32 1,732.5 / 1,733.5; `--prof` gemm_gateup 677.6, down 355.2, qkv 155.1, z 94.8, q 62.0 ms | the general form (TM 32 NC 4 WGX 4 PFD 2): **1,922.0 / 1,922.3 (+11 %)**; 568.5, 291.7, 128.0, 82.8, 51.6 ms; h8_decode 123.8 / 123.9 and decode_w8 18.4 both | not the residency (127 matrices / 7.98 GiB against skipzx-lab's 121 / 7.86) nor the clock (XMX at 100 % of paper): likely 26.40's compiler; skipzx-lab's B60 on 26.05.37020 keeps 64 x 32 (+4.3 %); bit for bit either way (the start check); the laptop's logits as before (9F9B575CD4340C40) |
| 11-22 | **A layer split over GPUs on two Level Zero drivers (skipzx-lab #57: Linux, the B60 on driver 0, the A770 on driver 1)** (`zero/clrt.h`: `Dev::zctx` and `ctx_of` / `C()`, every allocation, module, list and event pool in its GPU's context; `open_devices(..., mixed)` looks at every driver; batching off on another driver's GPU unless the loader exports the list append) | `--gpus 2 --split layer`: "2 GPUs asked for, the driver has 1" | each GPU in its own driver's context | one GPU 9F9B575CD4340C40 as before; `ARC_TP_SIM` layer split 2 and 3 the same; tensor split 2 0F036581FC17426A, .22.03's; two drivers not testable here |
| 11-22 | **The Pro B65: the lean prompt GEMM loop by default** (`ARC_GEMM_XW_PFL`, xw_pfl_form: the B70's die with 1,280 threads or fewer) | a Pro B65 (teodortomas, #47, .21.20), the 27B: 4K 1,776-1,825, 512 1,257-1,268 tok/s | **1,859-1,917** (three pairs), 512 **1,327-1,336** | bit-identical (the same prefetches; emulated on the laptop, 08F6BF2B40281DA7 with each form); the B60 (-6.6 % with it, #57) and the B70 unchanged until measured |
| 11-22 | **`ARC_GEMM_XW_PFL=2`, opt-in** (gemm_xw.cl `XW_PFL == 2`: the lean loop's set-once bases with the chunk index tested, not clamped) | ocloc bmg-g21 (the B60's 64 x 32): form 1 464 instructions, 33 syncs, 21 single-DPAS runs | **472**, 21 syncs, runs of 3-16 (the old loop 821, runs of 6-20); bmg-g31 554 (form 1 503) | the same prefetches as the old loop: bit-identical, emulated on the laptop; speed asked on #57 / #4 |
| 11-21 | **Drafts from the common tokens, opt-in (`ARC_MTP_VOCAB=N`, QUEUE D1; the idea from FR-Spec)** (`zero/engine_drafters.h` load_draft_head: N rows of the output head gathered at load, every control token included; the drafts' argmax over them, mapped back to the token id; verification over the whole vocabulary. The list: `scripts/draft-vocab/vocab-248320.txt`, `tools/make_draft_vocab.ps1`, the repository's files and the model's own answers in Indonesian, Chinese and Spanish) | the laptop, `--mtp`, 256 tokens, prompts held out of the list's corpus: the 4B on code 35.9 / 36.8 / 37.3 tok/s (78-83 % accepted), Indonesian 27.4 (59 %), Chinese 31.6 (68 %); the 27B on code, 128 tokens, 10.9 (65 %) | 32K rows (69 MB on the 4B): code **44.3 / 44.5 / 45.8** (+21-23 %; 78-82 %), the 27B **12.6** (+15 %); Indonesian 28.9 (+5 %; 45 %); Chinese **26.7 (-15 %**; 34 %). 16K: code 43.5, Chinese 26.9; 64K: code 43.4, its drafts exactly the full head's. With the repository's English-only list Chinese was 24.6, Indonesian 28.5. An A770 (skipzx-lab, #45, Linux), the 27B on the coding prompt: 45.05 -> 50.65 / 50.58 tok/s (+12.4 %), the same 67 passes. A Windows card (hansong80, #45, .21.15), the same prompt: 37.04 / 37.41 -> 40.14 / 39.82 tok/s (+7 %) | every run's tokens the plain run's (the A770: the text's sha256 the same in all four runs; the Windows card: sha256 a43fa077b68c31e2 for both, checked on one pair) (the 4B code / Indonesian / Chinese, the 27B, Flash Next's draft path); off: nothing loaded, unchanged. For English and code, not Chinese |
| 11-21 | **H8 in two passes, opt-in (`ARC_H8_Q2=1`)** (kernels/h8.cl h8r_act -DQ2: a second int8 plane of the residual with its own per-token scale; engine_h8.h h8_matmul: each H8 GEMM again on it, added; the fused norm / SwiGLU / gate + up fall back to their separate kernels while on) | the laptop's 27B with H8 (`ARC_H8=1`), 480 tokens of USAGE.md against f32: KL 0.00112 (max 0.0377), top token 467 / 480; 4K prompt 114.9 / 119.9 tok/s | KL **0.00061** (max 0.0159), top token **474 / 480**, against the plain path's 0.00056 / 469; 4K prompt 62.5 tok/s (about 2x the time: the laptop's H8 GEMMs are DP4a and most of its prompt) | off: the 27B's logits byte for byte .21.12's (300 tokens, ARC_H8=1); a second activation buffer as big as the first only while on. To measure on XMX (the 140V, #60; the B390, #1) |
| 11-21 | **`ARC_GEMM_XW_PTR` the default on Alchemist** (the big tile's copy with its addresses set once; `=0` off) | an A770 (xe, 150 W, .21.07; skipzx-lab, #45), the 27B `--bench-pp 4096`, rounds 0 / 1 / 0 / 1: 1,432.6 / 1,431.8 tok/s; gemm_down / up / gate 444.3 / 437.6 / 382.9 ms; xw_peak "slm 32x32 4x4 e2" 103.5 T (45 % of peak) | **1,527.8 / 1,528.0 (+6.7 %)**; 413.9 / 386.8 / 329.7 ms (-7 / -12 / -14 %); xw_peak "... e2 p" 114.9 T (49 %). Windows (hansong80's A770, 225 W, #45): .21.08 opt-in 1,396.6 / 1,383.9 -> 1,562.0 / 1,536.5 (+12.0 %), xw_peak 98.3 -> 111.7 T; .21.10's default against `=0` 1,387.6 / 1,401.0 -> 1,489.0 / 1,492.9 (+6.9 %): the Windows prompt gap to Linux gone | the logits' sha256 the same with and without (the card); Windows' md5 the same too; xw_peak "identical"; the laptop and the 140T unchanged (iGPUs: opt-in) |
| 11-21 | **4 MTP drafts a step on Alchemist by default** (`zero/xe2/engine_xe2.h` xe2_mtp_drafts; it kept the 27B's 7) | an A770 (xe, 150 W, release .21.02's code; skipzx-lab, #45, the full sweep's D phase), the 27B on a coding question, 256 tokens: plain 22.02 tok/s, 7 drafts 40.75 (60.4 % accepted) | 4 drafts 46.08 (+13 %; 76.8 % accepted); 2 / 3 / 5 / 6: 42.06 / 45.56 / 45.11 / 43.74. Windows (hansong80's A770, .21.09): 4 / 7 / 3 drafts 37.84 / 37.54 / 37.11 (71.7 / 63.1 / 75.5 % accepted): 4 the best there too, by 0.8 % | every text the plain run's; drafting decides only how many tokens a pass verifies, never which (greedy); iGPUs and B-series cards unchanged |
| 11-21 | **The big tile's local-memory copy with its addresses set once (`ARC_GEMM_XW_PTR=1`, opt-in)** (`gemm_xw8.cl -DXW_PTR`, the kernel-loop audit L4) | ocloc dg2-g10 (A770), the big tile (32 x 32, 4 x 4 sub-groups, EPI2): its K loop 410 instructions for 33 DPAS (12.4 each), 79 moves, 158 integer, 36 branches; the laptop's emulated xw_peak at 256 tokens 6.09 T (times meaningless) | 184 instructions (5.6 a DPAS), 9 moves, 60 integer, 6 branches, no spill; 2 chunks a stage 989 -> 458 (15.2 -> 7.0). Emulated 7.03 T. On an A770: to be measured (asked on #45) | xw_peak bit for bit with the default at 256 and 1,024 tokens (gate, up + SwiGLU, down), three forms; the 27B through the engine's big tile (the 140T test preset, emulated DPAS), 512 tokens: logits byte for byte with it off |
| 11-21 | **`ARC_XSPLIT_TAB=1` the default on every GPU** (`zero/engine_moe.h`; was Alchemist only): issue #74's corrupted Flash Next on a B390 under Linux | the B390 (kludged, #74), Flash Next, a cold cache, 13-token prompt against ref_forward: KL 0.878 mean / 10.31 max, top token 10 / 13; the laptop, Flash Next, generation with `--bench-pp 128 --n 64` alternated: medians 152.7 / 148.0 ms a step (6.24 / 6.59 tok/s) | the B390 with it: KL 0.0075 / 0.026, 13 / 13 (as `ARC_XSPLIT=0`); the laptop: 163.0 / 152.2 ms (5.88 / 6.39 tok/s), ~4 % slower (one host wait more a split layer) | the laptop's Flash Next, 3,584-token prompt + 64 tokens: logits byte-identical with 0 and 1 |
| 11-21 | **`ARC_BATCH=64` the default on Alchemist under Linux too: fixed in .21.06** (`zero/clrt.h`) | release .21.05 on one A750 under Linux, no ARC_BATCH (hakangit, #72): MTP 68.2 tok/s (4B) / 55.3 (9B), the same as ARC_BATCH=0 (68.6 / 55.5): .21.05 set the Linux default only for a split model's other GPUs, GPU 0's line was still Windows-only | ARC_BATCH=64 on .21.05 (what .21.06 does with no variable): 88.4 / 68.5; 128 the same (88.2 / 68.4), GU + DB on top within noise | every MTP run's tokens the plain greedy run's (4B 81 / 108 drafts accepted, 9B 79 / 91); Windows unchanged (the same line, now on both) |
| 11-21 | **`ARC_BATCH=64` the default on Alchemist under Linux too** (`zero/clrt.h` batch_default_for; Windows since 11-18; on one GPU only from .21.06, the row above) | an A750, i915 (hakangit, #72), the 4B: tg128 46.0 tok/s, with MTP 68.4; an A770, xe (skipzx-lab, #45): the 27B 22.48 | the A750: 64 per list 66.28, 128 66.59 (+44 %); with MTP and GU / DB 88.5; the A770: 128 22.36, 64 22.21 (within its 1.7 % drift) | the same commands in the same order: the logits the same (the A750's sweep H: same); with batching on, gemv1_rows' one-row rule for unbatched Alchemist no longer applies (bit-identical: a row's sums do not depend on its sub-group) |
| 11-21 | **The one-token GEMV's kernel kept on its weight** (`GpuWeight::g1k` / `guk`, `zero/engine.h` matmul1 / gemv_gu): no kernel key built and looked up per launch, the rest of issue #4's split fix | ~330 launches a token, each ~6 std::string pieces and a kcache_ lookup (the Windows heap's one lock, shared by a split model's shard threads). The laptop, the 4B's tg128 alternated: 49.4 / 50.0 ms median | 49.4 / 50.0 ms (one GPU: no change, as expected); manoreken2's 4 B60s to measure (with aa80e99) | logits byte-identical, 1,024-token prompt + 32 (Flash Next: 8 + 24): the 4B, the 4B over 2 simulated GPUs, the 27B, Flash Next |
| 11-22 | **The B390 under Linux back to the plain GEMM form (2D block loads off on Panther Lake, as under Windows; `ARC_GEMM_XW_2D=1` still on)** (`zero/xe2/engine_xw.h` xw_init: xw_2d_discrete_ = !integrated) | 2D by default on Panther Lake under Linux since .22.0x (n005's +16-18 % at 4K on .21.18) | the plain form: n005 (#74, Fedora 45, runtime 26.35.39758.21) the 27B 4K 2D 542.0 / 587.5 against plain 686.3; kludged (#74, Arch, 26.35.39758) 586.6 / 598.9 against 717.2 / 714.7 (+20 %); the 35B at 16K about even (1,384-1,411 against 1,367) | bit for bit either way (a load form; the start check proves each). Something between .21.18 and .22.12 flipped n005's gain; Lunar Lake and Windows kept the plain form already |
| 11-22 | **Structured output: completed values kept, enum options made once (#80, the Researcher: "check each candidate only from there")** (`tools/json_constraint.h`: memo_ of (schema node, start) -> end for values completed inside the answer so far, set_prefix each step; enum_opts_ per node; the rest compared in place) | after f61bef5: the 42,855-character schema 14.2 / 13.9 s (the enum options built per check: with `ARC_JSON_PREFIX=0` 15.3 / 23.7); 20 anyOf branches with a 60-item array each, 1,363 tokens: 18.34 tok/s | 13.3 / 13.2 s (`ARC_JSON_PREFIX=0`, the enum cache alone: 13.6 / 16.1); 19.12 tok/s | the answers byte for byte the same each way; the checker's tests: every prefix of an answer and five continuations each give the same verdict with and without the memo (numbers ending at the prefix's end included). The 4B on this laptop is held by its generation, not the checker: the same two prompts without response_format 18.6 / 19.7 tok/s (91 / 118 tokens in 4.9 / 6.0 s) against 19.3 with the schema; a slower check (StealthDrifter's 9B, 13x) is where it shows |
| 11-22 | **Structured output: a step's verdicts on candidates' first one / two bytes kept (#80)** (`tools/server_chat.h`, the JSON constraint's predicate: after 8 refused candidates of a step, a token whose first byte or first two bytes were refused is refused without parsing the answer again; the checker is prefix-closed) | every candidate parsed in full: the 4B at temperature 0, a 42,855-character schema (a 600-value enum, an anyOf of 20 objects with enum fields), two answers of 255 / 253 tokens: 15.3 / 23.7 s, 15.0 / 22.2 s | 14.2 / 13.9 s, 13.4 / 13.2 s | the answers byte for byte the same in both runs (the same tokens are allowed). StealthDrifter's 9B case (13x slower) not re-measured yet. `ARC_JSON_PREFIX=0`: as before |
| 11-23 | **Q4_1, Q5_0 and Q8_1 on the GPU in their own form** (`zero/kernels/decode.cl` decode32: Q4_1 requantized per block as Q5_1, s = max(abs(m), abs(m + 15 d)) / 127; Q5_0 d (q - 16) and Q8_1 d q exact in int8; `src/quants.h` the per-32 / small-block / W8 type lists; the CPU's requant to Q8_0 at load removed, `stored_bytes` their own bytes) | the laptop, Qwen3.5 4B requantized by llama-quantize (40 tensors of the type each), 480 tokens of ids480 against ref_forward of the same file, HEAD's build (the CPU requant): Q4_1 7.95 GiB, load 49.1 s, generation 15.2 tok/s, prompt KL 0.00136 / max 0.0209 (471 / 480), decode path 0.00133 / 0.0186 (471); Q5_0 7.95 GiB, prompt KL 0.00133 / 0.0331 (470), decode path 0.00120 / 0.0189 (464) | Q4_1: 6.60 GiB, load 5.2 s, 22.2 tok/s (2,754 MB a token read against 4,314), prompt KL 0.00144 / 0.0230 (472), decode path 0.00129 / 0.0119 (471); Q5_0: 6.81 GiB, prompt KL 0.00093 / 0.0310 (476), decode path 0.00099 / 0.0323 (473) | KL within 0.015 (Q4_1 the CPU path's, Q5_0 lower: exact values). H8 forced (the big tile, DPAS emulated): Q4_1 KL 0.00251 against the CPU path's 0.00252, Q5_0 0.00204 against 0.00207, the fused h8r_decode and ARC_H8_FUSE=0 the same logits bit for bit. Experts (tools/make_tiny_deepseek41 --exps-type): Q8_1 experts holding a Q8_0 file's values give its logits bit for bit, one chunk and chunks of 8; Q4_1 / Q5_0 experts run, their KL the tiny file's own (the Q5_1 control's level); moe_rg's forms for them compiled only (DeepSeek takes the per-tile kernels). Every decode form builds for mtl / dg2-g10 / bmg-g31 (ocloc 26.40). The 4B 709A33CF..., the 35B 1CFAD0B5..., the tiny Inkling the same. Memory: less (their own bytes) |
| 11-23 | **Inkling 2's experts streamed through the shared MoE path, the default** (`zero/engine_inkling.h` ink_streamed_, I1.7 steps 2-7: the cache in execution order, moe.cl ROUTE_SIG, MOE_SITU with the gate-up scales, the combine into ink_mo_, the layers' record types, the expert width padded to superblocks) | the tiny file (make_tiny_inkling2 --scale 0.3 --all-experts), 40 positions against ref_forward, I1.5's exact path (every expert raw, read per 16): prompt KL 0.00022 mean / 0.00047 max, decode path 0.00021 / 0.00049 | streamed: prompt 0.00043 / 0.00127, decode path 0.00044 / 0.00122; a 53 % cache (3,696 of 4,224 lookups missed): the same logits bit for bit | KL within 0.015 (the int8 activations and NVFP4's per-32 fold); `ARC_INK_RESIDENT=1` the exact path's hash as before. Memory: no raw experts on the GPU (the real file: 18.3 GiB raw -> a cache of the room left, 14.7 GiB of records) |
| 11-23 | **5 MTP drafts a step by default on a Data Center GPU Max** (`zero/xe2/engine_xe2.h` xe2_mtp_drafts: xehpc_on -> 5; it took the B-series rule's 3) | hibagus's Max 1550 (#89 / #92), MTP at 4 drafts a step | 5 drafts +7.5 % on the mean, the 5th draft costing 0-0.6 ms a pass | drafting verifies every token: the text is plain decoding's; other GPUs unchanged (the laptop's 4B as before) |
| 11-23 | **The memory plans count Q4_1 / Q5_0 / Q8_1 tensors at their Q8_0 size on the card** (`zero/engine_load.h` stored_bytes, in plan_tight's total and plan_weights' raw bytes) | xtronema's B580 (#88, CachyOS, 15.4 GiB RAM), a 27B with Q4_1 tensors (11.3 GB file): planned at the file's bytes, 2.29 GiB of weights in host memory, the card overfilled; the kernel's out-of-memory report 22 s before the GPU was lost | a Q4_1 tensor counted at 34 bytes per 32 values (1.7x its 20): more of the weights in host memory, within the RAM rule that was already there (free RAM less 4 GiB, per byte with its CPU copy). Not measured (no such file on the laptop): xtronema's re-test | files without those types: the same plans; the laptop's 4B 709A33CF... unchanged. Memory: the plan's figures for such files grow to what they already used |
| 11-23 | **The long-context decode attention on discrete Alchemist cards: `attn_dsplit` for every Qwen model from position 16,384 on** (`zero/engine.h` attention decode: `ARC_QWEN_DSPLIT_FROM`, 16,384 by default on discrete GPUs with 8-lane sub-groups, the `ARC_QWEN_DSPLIT=1` form; a row takes it by its own position and a group of rows stops at it, so drafting verifies as plain decoding does) | skipzx-lab's A770 (#45, Linux 26.40.40196), the 27B at 92K (the 92,605-token text, `--n 32 --prof-gen`): default 14.88 / 14.64 tok/s, attention 369.8 / 373.6 ms, attn_combine 58.3 / 59.2 | `ARC_QWEN_DSPLIT=1`: 15.12 tok/s (+2.6 %), attention 307.9 ms (-17 %), attn_combine 59.1. `ARC_ATTN_DEC_SMAX=512` alone 15.09 / 336.9 / 31.2, but it is a no-op under DSPLIT (attn_dsplit keeps its own 256-key splits: `both` gave DSPLIT's KL to the last digit), so only DSPLIT is the default | KL against the default GPU path, `bench/dec_attn_kl.sh`, 256 positions after the prompt: 16K mean 0.00035 / max 0.00367, top token 253 / 256; 32K 0.00023 / 0.00330, 253 / 256; 64K 0.00039 / **0.00445**, 253 / 256 (98.8 %). Below 16,384 positions and on every other GPU unchanged: the laptop's 4B 709A33CF... as before; with the switch let through on the laptop for a test (from 500): plain and MTP decoding the same 48 tokens across it, the logits changed past it. No extra memory |
| 11-23 | **The split DPAS (dpasw) the default on discrete Alchemist cards** (`zero/xe2/engine_xw.h` xw_dpasw_env: on with 8-lane XMX on a discrete GPU unless `ARC_GEMM_XW_DPASW=0`; the big tile and the fused gate / up, where the work-group has an even count of column sub-groups; the A770 GEMM plan after oneDNN's kernel, step 3) | skipzx-lab's A770 (#45, Linux 26.40.40196), the 27B IQ3_S 4K prompt, A B B A with `--prof`, the plain DPAS: 1,703.7-1,715.0 tok/s, gemm_gateup 584.7 ms, gemm_down 360.5; xw_peak `slm 32x32 4x8 e2 p wgl split` 139.7 T | ARC_GEMM_XW_DPASW=1: 1,774.4 / 1,772.1 tok/s (+3.6 %), gemm_gateup 538.9 ms, gemm_down 343.5; xw_peak 144.3 T (a later run 143.5-144.7 T against 134.5-135.1). The users' ocloc 26.40 (dg2-g10): 24 local reads for 32 DPAS against 32, no scratch, also in the fused gate / up | bit for bit (the start check passes on his card; a failing check drops only the split DPAS); the laptop's 4B with H8 and the big tile forced (DPAS emulated): 3E36E196... with and without; the plain default 709A33CF... unchanged. No extra VRAM |
| 11-23 | **The A770 GEMM plan's other forms measured and removed: `ARC_GEMM_XW_UL`, `ARC_GEMM_XW_K32`, `ARC_GEMM_XW_SNAKE`, the 32 x 48 tile (`ARC_GEMM_XW_SLM_TILE=32x48`, XS_BSTREAM, XW_EPI3), the hb2 loop order** (`zero/kernels/gemm_xw8.cl`, `zero/xe2/engine_xw.h`, `bench/xw_peak.cpp`) | skipzx-lab's A770 (#45), the 27B 4K, A B B A: the default 1,697.9-1,715.7 tok/s; xw_peak today's `4x8 wgl split` 134.5-147.4 T | UL 256-B local reads -9.6 %; K32 1,639.0 / 1,645.3 (-4.3 %: gemm_down 360 -> 403 ms, gemm_qkv 129 -> 154; xw_peak 119.8 T against 135.1); SNAKE 1,713.9 / 1,713.9 (+0.6 %, within the drift, the GEMM rows unchanged; xw_peak +3.1 % on the up shape only); hb2 -9 % in xw_peak; 32 x 48: spill-free with B streamed and dpasw 68.2 T, the e2 forms 99-102 T with 928-1,440 B spilled, against 147.4 T | the default path's kernels unchanged (only #ifdef blocks removed): the laptop's hashes as before, xw_peak's rows identical, the users' ocloc 26.40 the same messages and no scratch |
| 11-23 | **`ARC_GEMM_XW_K32=1`: the big tile's k32 stages in 4 buffers, opt-in** (`zero/kernels/gemm_xw8.cl` -DXS_K32: a stage is half a chunk, A's units of one k-half and B's parts of it, 12 KB at 4 x 8; loads 3 stages ahead; iteration s: the loads of s + 3, the DPAS of s, the wait for iteration s - 1's arrive, the stores of s + 3 into the buffer s - 1 left, the arrive; the A770 GEMM plan step 5) | the users' ocloc 26.40 (dg2-g10), 32 x 32 at 4 x 8 with the split barrier: k64 stages in 2 buffers, the barrier's wait right before the next stage's reads, 3,974 instructions, 627 moves; skipzx-lab's probe: the barrier took 4 x 8 from 84 % to 53 % of peak (#45) | no spill, 3,904 instructions, 530 moves, the same 32 local reads; the wait a stage of DPAS after its arrive. Speed: skipzx-lab's A770 to measure (xw_peak `slm 32x32 4x8 e2 p wgl split k32`) | **bit for bit**: xw_peak's row identical (DPAS emulated), the 4B's logits with H8 and the big tile forced the same hash with and without, the start check passes |
| 11-23 | **The 32 x 48 tile without spills: B streamed with the split DPAS and the per-block epilogue** (`zero/kernels/gemm_xw8.cl` -DXS_BSTREAM -DXS_DPASW without -DXW_EPI2; -DXW_EPI3, the EPI2 epilogue's row words in an array; xw_peak rows only so far; the A770 GEMM plan step 4) | the users' ocloc 26.40 (dg2-g10), 32 x 48 at 8 x 4 with the split barrier: 119 scratch messages, all after the last DPAS (the epilogue's; the K loop clean), the runtime's 1,440 B a thread on skipzx-lab's A770 and 103 T (44 %) against 150 T (65 %) for 32 x 32 (#45) | the per-block epilogue alone 13; EPI2 + EPI3 73; B streamed + dpasw + EPI2 + EPI3 49; **B streamed + dpasw + the per-block epilogue 0** (58 dpasw). His runtime spill column and T to measure on xw_peak's `slm 32x48 8x4 p split`, `... e2 p split epi3`, `... p split bs dpasw`, `... e2 p split bs dpasw epi3` | **bit for bit**: the five 32 x 48 rows identical to the reference on the laptop (DPAS emulated; the pairing checked on an A770) |
| 11-23 | **`ARC_GEMM_XW_DPASW=1`: the big tile's DPAS split over fused EU pairs (dpasw), opt-in** (`zero/kernels/gemm_xw8.cl` -DXS_DPASW: `intel_sub_group_i8_i8_split_matrix_mad_k32`, the even sub-group of a pair reading rows 0-3 of each 256-B token unit and the odd one rows 4-7; the A770 GEMM plan after oneDNN's kernel, step 3) | the users' ocloc 26.40 (dg2-g10), 32 x 32 at 4 x 8 with the split barrier: 32 local reads (16 of A, 16 of B) for 32 DPAS, 3,974 instructions | all 34 DPAS `dpasw`, 24 local reads (A's halved), 3,979 instructions, the same moves, no spill (also with the fused gate / up). oneDNN's A770 kernel uses dpasw throughout. Speed: skipzx-lab's A770 to measure (xw_peak `slm 32x32 4x8 e2 p wgl split dpasw`) | **bit for bit** where it can be run here: xw_peak's row identical and the 4B's logits with H8 and the big tile forced the same hash, but on the laptop the operand is read whole and the DPAS emulated (no XMX, no pairs): the pairing itself is checked by the start check on an A770 |
| 11-23 | **`ARC_GEMM_XW_UL=1`: the big tile's local reads in 256-B messages, opt-in** (`zero/kernels/gemm_xw8.cl` -DXS_UL with XS_LATE: 64-bit block reads and writes; the A770 GEMM plan after oneDNN's kernel, step 1) | the users' ocloc 26.40 (dg2-g10), 32 x 32 at 4 x 8 with the split barrier: 32 local reads of 128 B (`load.slm.d32x32t`) for 32 DPAS, 3,976 instructions, 627 moves; oneDNN's A770 kernel: 7 reads of 256 B a 24 DPAS | 16 reads of 256 B (`d64x32t`), 4,140 instructions, 803 moves (a lane's 4 ulongs into DPAS's word layout); no spill, also with the fused gate / up (without XS_LATE: 99 scratch messages). Speed: skipzx-lab's A770 to measure (xw_peak `slm 32x32 4x8 e2 p wgl split ul`). Also measured there: the `hb2` loop order chains 26 of 37 DPAS `{Atomic}` against 16 of 33 (xw_peak `... split hb2`) | **bit for bit**: xw_peak's ul / hb2 / ul hb2 rows identical (DPAS emulated); the 4B's logits with H8 and the big tile forced the same hash; the start check passes |
| 11-23 | **`ARC_H8_NORM_ONCE=1` measured on the A770: no gain, removed** (ops.cl -DH8N_ONCE and its switch; rmsnorm_h8r as before) | skipzx-lab's A770 (#45), the 27B 4K: rmsnorm_h8r 88.1 ms, 1,716 / 1,713 tok/s | 86.3 ms (-2 %), 1,714 / 1,708 tok/s, within drift: the second read of the row came from the caches. Not extended to gated_norm_h8r / h8_act | bit for bit (the default path was never changed; the switch is gone) |
| 11-23 | **`ARC_ATTN_DEC_KW8=1`: the decode attention's K tile in 8-word block reads, opt-in** (`zero/kernels/ops_attn.cl` attn_decode -DDEC_KW8, QK_TILE_DEC: two block_read8 a 64-dim chunk; the Qwen shapes with one scale a row and up to 3 q heads a sub-group, the 27B's) | skipzx-lab's A770 at 92K (#45, db9d86d): attention 382.8 + attn_combine 61.3 + attn_prep 41.3 ms over the profile, ~15.2 ms of a ~71 ms token, ~50 % of the bandwidth its KV needs; ocloc 26.40 (dg2-g10): K read as 64 loads of 64 bytes a 16-key tile | 32 loads of 128 bytes, no spill; his card to measure (--prof-gen at 32K / 64K / 92K with and without). The laptop's 4B (64 tokens after 480, attention 0.7 % there): no conclusion | **bit for bit**: the 4B's --dump-logits over 64 generated tokens the same hash with and without |
| 11-23 | **`ARC_GEMM_XW_AG=1` measured on the A770: slower, removed** (gemm_xw8.cl -DXS_AG and its switch; the big tile as before) | skipzx-lab's A770 (#45, .15), the 27B 4K: 1,716 / 1,711 tok/s; xw_peak `slm 32x32 4x8 e2 p wgl split` 144.5 T (62 %) | `ARC_GEMM_XW_AG=1`: 1,320 / 1,313 tok/s (-23 %): gemm_gateup 585 -> 967 ms, gemm_down 360 -> 549, gemm_qkv 129 -> 220; xw_peak `ag` 87-89 T (37-38 %), 4 x 4 59 T. The probe's 76 % read A from cached data. And with it, though unchanged: gdn_recur 342 -> 306 ms, attention 133 -> 118 (less of L3 taken by the GEMMs) | bit for bit (the default path was never changed; the switch is gone) |
| 11-23 | **The tight plan's 512 / 4K step on the A770 at 92K** (the row above of the middle step, measured) | skipzx-lab's A770 (#45, .15), the 27B at 92K, before (.14, 256 / 4K not reached: the spill): prompt 675.8 tok/s, generation 11.43 | "room 3.981, fits, with 0.056 GiB": prompt 625.8 tok/s (-7 %), generation 15.61 (+37 %) | no value changes (chunk and segment sizes) |
| 11-23 | **`ARC_H8_NORM_ONCE=1`: the fused norm's row read from global memory once, opt-in** (`zero/kernels/ops.cl` rmsnorm_h8r -DH8N_ONCE: the row stored in its local-memory copy during the sum of squares, the values taken from there) | skipzx-lab's A770 (#45, full profile at 4K): rmsnorm_h8r 88.2 ms, ~0.69 ms a launch for ~105 MB (~150 GB/s of ~405); the row (20 KB on the 27B) read twice | his card to measure (--prof's rmsnorm_h8r row with and without); the laptop's 4B (H8 and the fused norm forced): 16.4 -> 15.8 ms, its caches hold the row. ocloc 26.40 (dg2-g10): no spill, 889 -> 895 instructions | **bit for bit**: the 4B's --dump-logits (480 tokens) the same hash with and without |
| 11-23 | **`ARC_GEMM_XW_AG=1`: the big tile with only B in local memory, A from global memory, four chunks a barrier, opt-in** (`zero/kernels/gemm_xw8.cl` -DXS_AG with XS_LATE, `zero/xe2/engine_xw.h` pack bit 32, checked at start as ARC_GEMM_XW_BG; with ARC_GEMM_XW_WGL) | skipzx-lab's A770 (#45), `xw_peak --probe` (db9d86d), the 4 x 8 work-group on cached data: both operands staged with a barrier a chunk 149.4 T (64 % of peak); today's full GEMM ~65 %; the GEMMs ~1.35 s of a 2.32 s 4K prompt | the probe's `B only, bar/4` row: 176.3 T (76 %), 4 x 4 54 % against 34 %. The full GEMM and the 4K prompt on his card to measure (xw_peak `slm 32x32 4x8 e2 p wgl ag split`, then `ARC_GEMM_XW_AG=1`). The users' ocloc 26.40 (dg2-g10): no spill at 4 x 4 and 4 x 8, with and without the fused gate / up (11 scratch messages at 4 x 8 before XS_LATE) | **bit for bit**: xw_peak's rows identical to the reference (DPAS emulated on the laptop); the 4B's --dump-logits (480 tokens, H8 and the big tile forced on, XMX emulated) the same hash with and without; the engine's start check passes |
| 11-23 | **The tight plan's middle step: 512-token chunks with 4K residual segments** (`zero/engine_sessions.h` plan_tight: the steps 512 / 8K, 512 / 4K, 256 / 4K; the step's line says what it costs the prompt) | skipzx-lab's A770 (#45, .14), the 27B at 92K: 512 / 8K short by 0.022 GiB, so 256 / 4K: generation 11.43 -> 15.11 tok/s, the prompt 675.8 -> 310.8 tok/s | 512 / 4K: 80 MiB less residual (4K x 5,120 x 4 bytes) with the 512-token chunk kept; his card to measure | no value changes (chunk and segment sizes only: the KL rule of the small plan); the laptop (an iGPU, not this path) unchanged |
| 11-23 | **`ARC_HOST_CPU_NATIVE=1`: the CPU's IQ3_S matrices from the file's own blocks, opt-in** (`zero/xe2/engine_hostcpu.h` host_dot_iq3s: the grid values and signs decoded in the dot loop, an exact integer sum a block of 32, then d x the block's scale x the activation's scale; AVX2, else plain C) | the int8 copy: 1.125 bytes a weight read from RAM every token and kept in RAM; skipzx-lab's A770 at 92K (#45, 828dc86): the CPU's matrices 1,716 ms over 32 tokens, ~54 ms of a ~100 ms step | 0.43 bytes a weight (2.6x less read and RAM); his card to measure (`--prof-gen` at 92K). The laptop's 27B with 1 GiB in RAM: load 40 -> 19 s (no requantizing) | KL against f32 token by token (`--kl-decode`, 480 positions, the 27B, 1 GiB on the CPU): native 0.00060 mean, 0.0133 max, top token 473 / 480; the int8 copy 0.00063, 0.0109, 464; all on the GPU 0.00058, 0.0062, 466 |
| 11-23 | **The tight plan's room at long contexts: the MTP block's KV and buffers, the decode partials, the driver's credit only below 32K of KV** (`zero/engine_sessions.h` keep_auto: + the MTP layer's KV (ctx x kv heads x kv_pos_bytes) and 0.12 GiB of its buffers with --mtp, + apart_, the driver's 0.5 GiB credited less the KV past 32K; `ARC_FIT_PARTS=1` prints the room by part) | skipzx-lab's A770 16 GB (#45 issuecomment-7084467203, 1b44aec), the 27B --ctx 92672 --mtp --chunk 1024: room 3.47 GiB against 4.45 used (buffers 1.02 + context 3.43), 0.32 GiB of the weights in RAM, 15.59 GiB on the card against a 15.11 GiB share: "does not fit", paging; pp4096 1,542 tok/s (1,710 without), a 92,605-token prompt 645 tok/s, generation 12.4 | to be measured on his card: the room by the estimate ~4.3 GiB there (+0.18 MTP KV, +0.12 its buffers, +0.04 partials, +0.5 the credit gone), ~1.15 GiB of the weights in RAM, ~14.75 GiB on the card; at 4K (d-dorok's B580, #37) the room as before but for +0.05 (partials) and +0.12 with --mtp | no value changes (where weights live); the laptop (an iGPU, not this path) unchanged |
| 11-23 | **Self-audit fixes to the tight plan's room: the MTP part only when the block loads, the extra slots' recurrent states, the credit against all slots' KV** (`zero/engine_sessions.h` keep_auto: mtp_loads (--mtp, the block in the file, the last stage); + (slots - 1) x the recurrent states (x 2 with MTP); kv_long = slots x KV - one 32K context) | the room counted 0.12 GiB + the MTP KV for a file without the block or an earlier layer-split stage (~0.6 GiB a slot at 262K on the 27B); with --slots N it left out (N - 1) x the states (~0.85 GiB at --slots 4 --mtp, 92K, 27B: paging); 2 slots of 32K kept the 0.5 GiB credit | one slot with the block: the room as before; the cases above: more room, weights to RAM instead of paging. Not measured (no card here) | no value changes (where weights live); the laptop (an iGPU, not this path) unchanged |
| 11-23 | **The tight plan's room not capped at the old rule's (2.5 GiB + the KV past 32K)** (`zero/engine_sessions.h` keep_auto: max(0, the estimate) instead of min(keep_def, ...); the Researcher's answer to audit item 4, "fitting wins") | where the estimate was above the cap, the cap's room: the 27B at --slots 2 --mtp and 16K ~3.1 GiB needed, 2.5 kept, the card short by ~0.6 GiB (paging) | the estimate's room there (more of the weights in RAM); below the cap the same room (d-dorok's B580, the 27B 4K one slot ~0.9 GiB). Not measured (no card here) | no value changes (where weights live); the laptop (an iGPU, not this path) unchanged |
| 11-23 | **runz: BOS in front of every text prompt of a model that expects it (Gemma)** (`zero/runz.cpp`: `tokenizer.ggml.add_bos_token`, as llama.cpp; before, for `--dump-ids` only) | a Gemma text prompt run by runz without its BOS (mejoudeh's 140T, #84: 19,529 tokens run for 19,530 dumped ids) | the same ids as `--dump-ids` and llama.cpp, BOS first | Gemma's runz logits on text prompts move (to the reference's prompt: the KL checks already fed dumped ids with BOS); Qwen and the server unchanged. Not run here |
| 11-23 | **The tight plan per stage and per ring: a layer split's stage counts its own layers' KV and states; Gemma's rings at their int8 size, the shared-KV layers none** (`zero/engine_sessions.h` kv_est / rec over [pp_begin, pp_end); exact KV on swa_rings models as ctx_bytes allocates it, through the shared ring_pos_bytes / swa_ring_cap (the float rows of the two-pass attention, the int8 rows with their scales where the load makes them, the ring at the window + the chunk + the margin), layers from n_layer_kv on skipped; audit 2026-11-23 M1 / M2, the second form after the review of 71d3fa0: the first counted 2 hd + 8 and a window + 2,048 ring, 4-5 % and a chunk short) | each stage of a layer split counted the whole model's KV and states (2x B580 27B at 64K: ~1.4 GiB more of each stage's weights in RAM, by the audit's count); Gemma 4 31B's KV counted ~2.8x | the stage's and the rings' own sizes: fewer weights in RAM there | not measured (no such card here); one GPU and Qwen unchanged; no value changes |
| 11-23 | **The RAM cap counts the CPU path's int8 copy** (`zero/engine_sessions.h`: the RAM free less 4 GiB divided by 1 + 1.125 x values / bytes when ARC_HOST_CPU is on; audit M3) | the weights sent to RAM capped by their raw bytes; with ARC_HOST_CPU (the discrete default) an IQ3_S matrix costs ~3.6x that in RAM: a 16 GB PC paged or failed | at most what the RAM holds with the copy: fewer weights in RAM where RAM is short (more on the card) | not measured; where RAM is plentiful unchanged; no value changes |
| 11-23 | **The host CPU path reads an input once for the matrices that share it** (`zero/xe2/engine_hostcpu.h` host_cpu_gemv: the activations' copy reused while `zrt::gpu_writes`, a count of the enqueued kernels / writes / copies / fills, has not moved; `ARC_HOST_CPU_THREADS` for an A / B) | each matrix in host memory read aq_ / asc_ with a blocking read (the queue drained): ~1.37 ms a call of fixed cost on skipzx-lab's A770 at 92K (#45, ~54 ms a token for 0.39 GiB) | one read for gate + up and for qkv / z / ab where all are in host memory. Laptop, the 4B with ARC_HOST_CPU=1 ARC_HOST_WEIGHTS_GB=0.5, one run each: generation 14.26 -> 14.74 tok/s (noise level); the A770 to measure | bit for bit: the 4B's --dump-logits (32 tokens) equal before / after |
| 11-23 | **A small spill to RAM traded for 512-token chunks and 8K residual segments** (`zero/engine_sessions.h` plan_tight: a spill of at most 0.5 GiB with the automatic room, no chunk asked, where room_for(512, 8K) leaves every weight on the card: small_plan_, max_chunk 512, lm_seg_for 8K; ARC_TIGHT_SMALL=0 off) | skipzx-lab's A770, the 27B at 92K (#45, 828dc86): 0.39 GiB of the weights in RAM, generation 10.00 tok/s (22.38 at a 128-token context) | to be measured there: every weight on the card, generation expected toward ~20 tok/s at 92K, the prompt ~5-10 % slower | no value changes (where weights live, the chunk size: the prompt's sums in another chunking are the engine's usual chunk independence); the laptop (an iGPU) unchanged |
| 11-23 | **`ARC_GDN_SPLIT=2` / `4`: the prompt's DeltaNet with 2 / 4 work-items a state column, opt-in** (`zero/kernels/gdn_split.cl` gdn_recur_split; each work-item owns whole sum chains of gdn_recur (P 4 the chain p, P 2 the chains p and p + 2) and the four chain sums are gathered by shuffles and added as (c0 + c1) + (c2 + c3); 256 registers, spill-free on dg2-g10 and mtl; one token's step 512 / 391 instructions against gdn_recur's 676) | skipzx-lab's A770 (#45): gdn_recur 343 ms of the 27B's 4K prompt (~1.2x a B60), 768 sub-groups for ~2,048 hardware threads at 256 registers. The laptop, the 4B, 4 x 512 tokens of USAGE.md: 10.5 s | the laptop: 12.0 / 11.9 s (slower: its gdn_recur fills the iGPU; off by default); the A770 to measure | **bit for bit**: the 4B's --dump-logits (480 tokens + 8) the same hash at 2 and 4; perplexity 12.7311 at each, KL against the default 0 (1,020 positions, 100 % the same top token). A first form that split a column into halves summed in another order: KL 0.0008 mean, 0.024 max, replaced (the user: the KL as before the change) |
| 11-23 | **`ARC_GDN_SPLIT=2` / `4` measured on the A770 it was made for: slower, removed** (`zero/kernels/gdn_split.cl` and its switch; `gdn_recur` as before for every GPU) | skipzx-lab's A770 (#45), the 27B IQ3_S, 4K prompt, two runs each: default 1,711.8 / 1,720.6 tok/s, `gdn_recur` 343.6 ms | `ARC_GDN_SPLIT=2`: 1,425.9 / 1,434.2 tok/s, 860.6 ms; `=4`: 1,182.7 / 1,189.4 tok/s, 1,454.9 ms (the shuffles that gather a column's sums cost more than the extra threads bought). After the removal: the default's path is unchanged | bit for bit (the default path was never changed; the switch is gone) |
| 11-23 | **The host CPU path on the physical cores by default** (`zero/xe2/engine_hostcpu.h`: OpenMP's threads = plat::physical_cores(), GetLogicalProcessorInformationEx / /sys topology; `ARC_HOST_CPU_THREADS` overrides) | skipzx-lab's A770 + Xeon W-2155 (10 cores, 20 threads), the 27B at 92K, 0.39 GiB in host memory (#45 issuecomment-7090843510, 4885221): 9.96 / 9.66 tok/s (OpenMP's 20) | ARC_HOST_CPU_THREADS=10 (what the default now is there): 11.43 tok/s (+15 %) | the same sums per row (each row on one thread either way): no value changes |
| 11-23 | **The A770 at 1,710 tok/s: the big tile's barrier split and every GEMM at 4 x 8, by default** (discrete 8-lane cards: `ARC_GEMM_XW_SPLIT` on, `ARC_GEMM_XW_SLM_WG` 4,8; `zero/xe2/engine_xw.h` xw_split_env, xw_big_cfg) | skipzx-lab's A770 (Linux, #45 issuecomment-7083696815, 728cd95), the 27B 4K prompt, A B B A, the defaults of 2026.11.23.01 (WGL, GU, WG_GU 4,8 with the rest 4,4, H8_OUT): 1,594.3 / 1,593.1 tok/s; xw_peak (issuecomment-7083288652): wgl 4x4 130.3 T, 4x8 126.2 | `ARC_GEMM_XW_SPLIT=1`: 1,687.8 / 1,701.3 (gateup 666 -> 585, down 394 -> 353, qkv 145 -> 130 ms); with every GEMM at 4 x 8: **1,710.3 / 1,710.0 (+7.3 %)** (down 361, gdn_recur / attention 343 / 133.5 against 357 / 139 on the per-GEMM shapes); xw_peak split 145.8 T at 4x4 (+11.9 %, 63 % of peak), 143.6 at 4x8 (+13.8 %). Linux measured; Windows: hansong80's A770 (#45 issuecomment-7089289168, .23.07 / .23.08) 1,760.3 / 1,762.7 against 1,653 with ARC_GEMM_XW_SPLIT=0 (+6.5 %), generation the same, the split line with no fallback | bit for bit (no fallback line in his runs; the start check keeps the plain barrier where the split differs or does not build); the laptop (an iGPU) unchanged (5B9ED11B700A5C52); `ARC_GEMM_XW_SPLIT=0` gives the barrier and the shapes of before |
| 11-23 | **The automatic host room of a model the card cannot hold, smaller; the false "does not fit" fixed** (`zero/engine_sessions.h` the room: a dense model's activations from alloc_buffers' rows x 1.1, the fixed part 0.25 GiB (0.4); `zero/engine_slots.h` fits_share: with weights in host memory on a discrete card, against the card's whole memory as plan_tight fills it) | d-dorok's B580 12 GB (#37 issuecomment-7083475011, 4f24052), the 27B pp4096 / tg128: the automatic room ~1.28 GiB, 1.02 GiB of weights in RAM, 2,057 / **9.69** tok/s; by hand (`ARC_HOST_KEEP_GB`) 1.0: 0.74 GiB, 2,112 / 12.87; 0.75: 0.49, 2,058 / 13.22; 0.6: 0.34, 2,081 / **15.18**; 0.5: 0.24, pages (643 / 9.94). Every run printed "does not fit ... expect paging" | to be measured on his card: the room ~0.9 GiB by the estimate (activations 0.63 -> 0.43 GiB with the margin, the fixed part -0.15), between the 1.0 and the 0.75 that ran 12.87-13.22 tok/s; the warning only past the card's memory (as at 0.5). No extra memory: fewer weights in RAM | no change to any value computed (where weights live, not what they are); the laptop (an iGPU, not this path) unchanged |
| 11-23 | **The big tile's barrier split, opt-in in the engine (`ARC_GEMM_XW_SPLIT=1`)** (`zero/xe2/engine_xw.h` xw_split_: -DXS_SPLIT in the big tile's and the fused gate / up's builds, checked at start, the plain barrier where that fails) | one barrier a stage (skipzx-lab's probe, #45: 37 % of the 4 x 8 loop) | to be measured on an A770 (xw_peak's split forms first). ocloc dg2-g10: +3 instructions a chunk, no spill, the GU form too. Not built: a 4 x 4 form with the next k-half's reads before the current DPAS, 100-149 scratch messages | bit for bit: the start checks; the laptop's 4B (DPAS emulated, where the split is a plain barrier) logits byte for byte (5B9ED11B700A5C52) with split + WGL + GU 4,8 + H8_OUT and split at 4,8; the default unchanged |
| 11-23 | **The big tile shaped per input group, and its barrier split, opt-in tests (`ARC_GEMM_XW_SLM_WG_ROLES`, xw_peak "wgl split")** (`zero/xe2/engine_xw.h` xw_role_cfg / xw_big_for, the fused gate / up taking the gate's group; `zero/kernels/gemm_xw8.cl` -DXS_SPLIT; `zero/engine_h8.h` h8_out_kernel's role) | one shape for all GEMMs but the gate / up; skipzx-lab's local-memory probe (#45 issuecomment-7082536183): reads alone 98.7 B/clk a Xe-core at 4x4, 77.3 at 4x8; at 4x8 reads and DPAS overlap (84 % of peak) but the barrier costs 37 % (2.83 -> 4.48 ms); bg 98.3 / 83.1 T against wgl 4x4's 127.2 | to be measured on an A770 (dn=4,8 against the default, and the split forms in xw_peak). ocloc dg2-g10: split +3 instructions a chunk (179 -> 182 at 4x8), no spill | bit for bit: the start checks with each listed shape; the laptop's 4B (DPAS emulated, 512 tokens in 2 chunks) logits byte for byte (5B9ED11B700A5C52) with dn=4,8, with dn=4,8;attn=8,4;ffn=4,8;out=4,8 (100467AD4BF1EE8A before h8_out_kernel took the GEMM's role: the ssm_out / o inputs in the default order, the default unaffected) and with ffn=8,4;down=4,8 and the copy path forced; xw_peak's split forms identical; the default unchanged |
| 11-23 | **The A770's prompt defaults: the work-group order, the fused gate / up at 4 x 8, the outputs rotated where they are made** (discrete 8-lane cards: `ARC_GEMM_XW_WGL`, `ARC_GEMM_XW_GU`, `ARC_GEMM_XW_SLM_WG_GU` 4,8 with the rest 4,4, `ARC_H8_OUT` on by default; `zero/xe2/engine_xw.h`, `zero/engine_h8.h`) | skipzx-lab's A770 (Linux, 150 W, #45 issuecomment-7082277254, 3267a4f), the 27B 4K prompt, A B B A: the best before, GU + WGL + `ARC_GEMM_XW_SLM_WG=4,8`, 1,585.1 / 1,585.4 tok/s (the plain default ~1,530) | GU + WGL + WG_GU 4,8 (the rest 4,4) 1,589.7 / 1,597.6 (gemm_down 418 -> 394 ms, qkv 151 -> 145); with `ARC_H8_OUT=1` **1,604.5 / 1,609.0** (h8_act 101 -> 75 ms): ~+5 % over the plain default. Linux measured; Windows: hansong80's A770 (#45 issuecomment-7089289168, .23.07 / .23.08) 1,760.3 / 1,762.7 against 1,653 with ARC_GEMM_XW_SPLIT=0 (+6.5 %), generation the same, the split line with no fallback. Confirmed with nothing set (#45 issuecomment-7082905818, main 3cb4854): 1,616.0 / 1,620.9 against 1,556.3 / 1,556.7 with ARC_GEMM_XW_WGL=0 ARC_GEMM_XW_GU=0 ARC_H8_OUT=0, **+4.0 %** in both pairs. `ARC_GDN_FUSE2=1` on top: 1,559.5 / 1,570.4 (gdn_recur 338 -> 392), kept off | every switch bit for bit (start checks: no "differs" line in his runs); the logits the same; the laptop (an iGPU) unchanged (5B9ED11B700A5C52); `=0` turns each off |
| 11-24 | **The MoE expert GEMMs of prompt chunks on 8-lane XMX, opt-in (`ARC_MOE_X8=1`)** (`zero/kernels/gemm_x8.cl -DMOE_TILES`: gemm.cl's tile GEMM over decode_w8's experts on 8-lane DPAS, lane l = slots l and l + 8; `zero/engine_setup.h` moe_gemm_kernel, xmx_check's tile cases for 8-lane GPUs, moe_x8_ok_). For Alchemist (an A770's 35B: 52-57 % of the prompt in the DP4a expert GEMMs and decode_w8, #45) and the 140T | the DP4a tile kernel on 8-lane GPUs | laptop, DPAS emulated (`ARC_XMX_TRY=2`), the 35B at a 2,048-token chunk: moe_gateup 560 -> 929 ms, moe_down 319 -> 483 ms (the emulation: no speed figure here); an A770 to measure (`bench\gpu_sweep` row `ARC_MOE_X8`). ocloc 26.40, 256 registers: no spills on dg2-g10 or arl-h (layouts 100 / 101, with and without situ; 128 registers spill layout 100) | the start check passes (two experts, partial tiles, a row map, routing weights, SwiGLU, 2 x 2 work-groups), and `ARC_XMX_TRY=3` (a wrong DPAS) fails it and keeps DP4a for the tiles only; the 35B's logits at 2,048 tokens the same bit for bit (18778638...); switch unset: the 4B 709A33CF..., the 35B 1CFAD0B5... as before |
| 11-24 | **moe_rg on 8-lane XMX: the expert GEMMs from the raw rows, without decode_w8, on Alchemist and the 140T (`ARC_MOE_RG_XMX=1` now takes 8-lane GPUs too)** (`zero/kernels/decode_moe.cl -DRG_SG8`: lanes = 8 weight rows, two of a tile's 16 slots a lane, the A operand a uint block read per token row; `zero/xe2/engine_moe_xw.h` moe_rgx_on, rgx_defs; `ARC_MOE_RG_XEMU=2` a wrong DPAS for the check). For an A770's 35B, whose decode_w8 was about as long as its expert GEMMs (#45) | decode_w8 + the tile GEMM on 8-lane GPUs | laptop, DPAS emulated (`ARC_MOE_RG_XEMU=1`), the 35B at a 2,048-token chunk: decode_w8 905 -> 164 ms (the layers whose three types have one scale per 32 values: IQ4_XS, IQ3_S); an A770 to measure. ocloc 26.40, 256 registers: no spills on dg2-g10 or arl-h (IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, Q8_0, Q4_0, with and without the expert cache) | the first-use check: IQ3_S and IQ4_XS the same as DP4a bit for bit, and `ARC_MOE_RG_XEMU=2` DIFFERS for both and keeps DP4a; the 35B's logits the same (18778638...); switch unset: the 35B 1CFAD0B5... as before |
| 11-24 | **The split DPAS (dpasw) in the 8-lane expert kernels, opt-in (`ARC_MOE_DPASW=1`, discrete 8-lane cards: Alchemist)** (`zero/kernels/decode_moe.cl -DRG_DPASW`, `zero/kernels/gemm_x8.cl -DX8_DPASW`: a work-group's two sub-groups, the halves of a 16-row group on one tile, each read half of the token rows; `zero/engine_setup.h` moe_dpasw_on) | the plain DPAS | ocloc 26.40, dg2-g10, 256 registers: every DPAS a dpasw, no spills; moe_rg IQ4_XS: global block loads 160 -> 96 (the token rows 128 -> 64); gemm_x8 tiles 100 / 101 with and without situ the same; an A770 to measure | the same start checks as the plain forms (xmx_check's tiles, moe_rg's first use) on the card; the laptop has no DPAS (the switch does not apply there: the 35B's logits with every new switch set 18778638... as before) |
| 11-24 | **Inkling 2 from ggml-org's GGUF (`ggml-org/Inkling-2-Mini-GGUF`, #83): IQ4_NL experts taken on the streamed path** (`zero/engine_inkling.h`: the expert check takes IQ4_NL when streamed, the default; `ARC_INK_RESIDENT=1` says it needs NVFP4 / BF16 / Q8_0 / F32; `tools/make_tiny_inkling2 --ggml-org` (and `-mats` / `-exps`): that file's types, IQ4_NL experts in the NVFP4 layers, Q8_0 in the others, the 2D matrices Q8_0, the loop controller F32). The same architecture name and tensor names as unsloth's file; its 17.6 GB IQ4_NL file refused to load before | refused at load ("expert type IQ4_NL not supported yet") | the tiny file (`--scale 0.3 --all-experts`), KL against ref_forward of the same file, prompt / decode path: unsloth's types 0.00043 / 0.00044; ggml-org's 2D types 0.00030 / 0.00030, expert types 0.00029 / 0.00029, all 0.00020 / 0.00020 | the unsloth-typed path unchanged (its tiny file 0.00043 as on 11-23) |
| 11-24 | **Inkling 2: fewer launches a generated token (I2 step 1, first part)** (`zero/engine_inkling.h`, `zero/kernels/ops_inkling.cl`): the depth mix writes the rows the layer reads (no `ink_take` copies); each attention input quantized once for all its projections (q / rel / sink / gate, k / kcp, v / vcp: `ink_mm` reuse); the controller's f32 gain, forget and apply in one kernel (`ink_ctrl_fused`); one token's short conv and its state's move in one kernel (`ink_conv1`). `ARC_INK_FUSE=0`: the controller and conv launches of before | the tiny file (`--scale 0.3 --all-experts`), 32 tokens, `--prof-gen`: ~905 launches a token, 80.6 tok/s | ~698 launches a token (-23 %: ink_take 37 -> 0, quant 144 -> 102, the controller 96 -> 32, conv 128 -> 64 a token), 86.8 tok/s on the laptop | bit for bit: the streamed logits C7BE46B8... with and without `ARC_INK_FUSE=0` and as before; resident FCD10220... as before; the ggml-org-typed file's KL 0.00020 as before |
| 11-24 | **Inkling 2: the q / r / k / v row passes and the cache store in one launch (I2 step 1, second part)** (`zero/kernels/ops_inkling.cl` ink_rows_kv: one work-group a row as ink_rows, its steps in an inline function both kernels call; a k / v row also stored into the f16 cache as ink_kv_store does; `ARC_INK_FUSE=0` the five launches of before) | the tiny file, 32 tokens, `--prof-gen`, `ARC_INK_FUSE=0`: ~905 launches a token, 80.9 tok/s | ~634 launches a token (rows + store 80 -> 16 a token; -30 % since the first part's baseline), 95.0 tok/s on the laptop | bit for bit: C7BE46B8... both ways; resident FCD10220... |
| 11-24 | **Inkling 2: a norm and its GEMM's quantization in one launch (I2 step 1, third part)** (`zero/kernels/ops_inkling.cl` ink_rmsnorm_quant: ink_rmsnorm's steps, then the rows quantized from its output with swiglu_quant's quant_store16; `zero/engine_inkling.h` ink_rmsnorm_q: the attention input that q / rel / sink / gate read (its norm now last of the three), and the FFN norm whose rows the experts read; `ARC_INK_FUSE=0` the two launches) | the tiny file, 32 tokens, `--prof-gen`: ~634 launches a token, 95.0 tok/s | ~570 launches a token (norm + quant 157 -> 125 a token), 94.3 tok/s on the laptop (the same within its noise: the laptop's launches are cheap; the cards' are not) | bit for bit: C7BE46B8... both ways; resident FCD10220... |
| 11-24 | **Inkling 2: the controller's input and its quantization in one launch (I2 step 1, fourth part)** (`zero/kernels/ops_inkling.cl` ink_rms2_quant: ink_rms2's 2E row, then quantized from it as swiglu_quant does, for ctrl_down; `ARC_INK_FUSE=0` the two launches) | the tiny file, 32 tokens, `--prof-gen`: ~570 launches a token | ~538 launches a token (the controllers' quant 32 -> 0 a token; ~905 -> ~538 over the four parts, -41 %), 93.2 tok/s on the laptop (81.0 with `ARC_INK_FUSE=0`) | bit for bit: C7BE46B8... both ways; resident FCD10220... |
| 11-24 | **Inkling 2: the MoE output, the FFN conv and the residuals in one launch (I2 step 1, fifth part)** (`zero/kernels/ops_inkling.cl` ink_moe_out: moe_combine's sum for one token as it forms it for Inkling, then ink_conv1's conv, then cur + out; ink_conv1's add: the attention output's residual in its conv's launch; `zero/engine_moe.h` layer_moe leaves the one token's combine to it (`ink_defer_combine_`, Inkling only). The add reads the stored output back (volatile): with `-cl-mad-enable` the compiler had fused the conv's last multiply and the add into one fma, which changed the 23rd generated token) | the tiny file, 32 tokens, `--prof-gen`: ~538 launches a token | ~498 launches a token (ink_add 24 -> 0, moe_combine 16 -> 0 a token; ~905 -> ~498 over the five parts, -45 %), 103.5 tok/s on the laptop (78.2 with `ARC_INK_FUSE=0`) | bit for bit: C7BE46B8... both ways; resident FCD10220...; the 35B 1CFAD0B5... as before |
| 11-24 | **Inkling 2: the f32 sinks and router one sub-group an output (I2 step 2)** (`zero/kernels/ops_inkling.cl` ink_mm_f32_sg: 16 lanes over the row, sub_group_reduce_add; for f32 matrices with K >= 256: the 24-row sinks and the 128-row router; `ARC_INK_F32SG=0` the one work-item an output of before) | the tiny file (K = 256), 32 tokens, `--prof-gen`: ink_sink 11.4 ms, ink_router 11.7 ms; 89.0 tok/s with `ARC_INK_FUSE=0` (78.2 before) | ink_sink 5.0 ms, ink_router 4.8 ms; 101.3 tok/s fused (103.5 before: within the laptop's noise). The real model's rows are 2,304 long, so the gain there is larger | another sum order: KL against ref_forward of each tiny file, prompt / decode: unsloth's types 0.00043 / 0.00042 (before 0.00043 / 0.00044), ggml-org's 0.00022 / 0.00021 (0.00020 / 0.00020) |
| 11-24 | **Inkling 2: the prompt chunk by GPU kind (I2 step 3)** (`zero/engine_inkling.h` ink_chunk_default: iGPUs 512; discrete 8,192 from 30 GiB, 4,096 from 22 GiB, else 2,048; halved, not below 2,048, while the file's tensors and the chunk's buffers (ink_row_bytes) would pass 92 % of the card; the exact path's expert rows one row's worth when streamed) | 512 on every GPU; a chunk row ~0.53 MB on the real model (estimate) | B70 / B65 8,192, B60 4,096 (2,048 with the 21.8 GB Q8_K_XL file: the room check), A770 / B580 2,048, iGPUs 512; a row ~0.36 MB streamed. Tiny file, a 2,100-token prompt: 2,389 tok/s at 512, 2,503 at 1,024, 2,637 at 2,048 on the laptop (its default stays 512). The cards to measure | KL against ref_forward over the last chunk's 52 positions: 0.00040 (max 0.00218, top 48 / 52) at 512, 1,024 and 2,048 alike, the same top-10 and greedy text |
| 11-24 | **Inkling 2: DSpark drafting, first form (I2 step 6; runz `--dspark FILE`)** (`zero/engine_dspark.h`; `ops_inkling.cl` `dsp_*`, `ink_conv_commit`, `ink_conv`'s save; the conv states in one arena of sub-buffers; `make_tiny_inkling2 --dspark`). Greedy; 3 drafts a step (`ARC_DSP_DRAFTS`), top-64 candidates (`ARC_DSP_TOPK`, 0 the exact chain) | plain decoding | the tiny file, 48 tokens, laptop: plain 148 tok/s; the random drafter accepts nothing (78 tok/s: a verify pass and a draft a step for one token); oracle drafts (`ARC_DSP_ORACLE`, every acceptance count) 2.4 tokens a pass at 3 drafts (125 tok/s), 3.7 at 7 (140 tok/s). Drafting cost (corrected 11-24): ~0.9 ms a step after a one-time ~150-200 ms at the first draft, not the 4-8 ms first written (that spread the one-time cost over the steps). The real file's acceptance to measure. **Memory and launches, with `--dspark` only:** the taps buffer 4 x max_chunk x n_embd floats (the real model: ~75 MB at chunk 2,048, ~300 MB at 8,192), the drafter's weights (0.36 GB) and caches (per committed token ~4 KB for the global layer, the sliding layers' rings of 1,024), the conv save arena (8 rows of every visit's conv channels, ~5 MB); every prompt chunk adds the drafter's context commit, ~5 launches x 3 layers per 8 rows (a 2,048-token chunk ~3,900 launches). Not yet in the memory plan. (Later: the commit in larger groups once the drafter's weights take the GEMM path) | the greedy text the plain one in every case (random, oracle 3 / 7, exact chain): as far as the 8-row verification pass and the one-token path round alike, as for MTP's verification, not a guarantee; `ARC_DSP_CHECK=1`: the conv states after each rollback the same bit for bit as `ink_conv_state` over the same saved inputs (33 of 33), the unit test of the rollback; without `--dspark` the tiny file's logits (40-token prompt + 32 tokens) 4464F33C..., resident 5596CB02..., as since ddabe4a |
| 11-24 | **`ARC_HEAD_Q=q5_0` / `q4_0`: the output head requantized at load, from any type (I2 step 5, opt-in)** (`zero/engine_load_gemma.h` load_head; `src/quants.h` quantize_rows_q5_0, as ggml's reference) | Q8_0 (from a float head) or the file's own type; Inkling 2 Mini 0.49 GB | Q5_0 0.32 GB, Q4_0 0.26 GB (a head read once a token: ~5 / ~6 % of Inkling's 3.6 GB a token). Speed on the cards to measure | the tiny file, KL against ref_forward, prompt / decode: Q8_0 0.00043 / 0.00042; Q5_0 0.00061 / 0.00061; Q4_0 0.00120 / 0.00119. Unset: nothing changes (the tiny file 4464F33C... at 40 + 32 tokens). The real file's KL first |
| 11-24 | **Inkling 2: DSpark's chain on the GPU** (`zero/engine_dspark.h` dsp_fold, the GPU branch of dsp_draft; `ops_inkling.cl` dsp_fold, dsp_topk, dsp_select, dsp_w1_gather): the head folded into hidden_out at load (F = lm_head hidden_out f16, fb = lm_head b_h), markov_w1 in f16, the top-K and the chain without a host wait a row; the host chain stays for `ARC_DSP_TOPK=0` (exact) and K > 64 | the host chain: 7 rows of logits read and scanned a step, a round trip a draft | the tiny file (vocabulary 512), marginal drafting cost a step (96 against 48 tokens): 0.87 -> 0.63 ms; one-time ~150-200 ms at the first draft either way. +~206 MB on Inkling 2 Mini (F and markov_w1, V x 256 x 2 bytes each), with `--dspark` only; the fold costs 32 head passes at load | the drafts the host chain's on 145 of 146 (`ARC_DSP_CMP=1`); the greedy text the plain one (random, oracle 3 / 7, exact, host chain); `ARC_DSP_CHECK` 40 of 40; `ARC_DSP_CMP` gave 145 of 146 or 138 of 139 by run: not a run-to-run difference of the drafts (`ARC_DSP_DUMP`: the GPU chain's ids the same on every run, 4 runs) but runz's warm-up, whose drafts (7, all the same) were counted when it ran in full (its marker missing: an `ARC_*` switch changed); the counts are now reset after it. Review fixes (the Researcher's, the same day): after a restore the rings' floor is set to its window (it only rose before, so a later conversation's snapshots below an earlier one's restore went unused); `--slots` above 1 falls back to one slot (the hparams check refused it first); a tool call after a thinking message ends the reasoning (a thinking budget forced the text header into the call); `tool_choice: "none"` bans `<|content_invoke_tool_text|>` too; no session-cache write for Inkling (none possible; it dropped the prompt-end snapshot and logged a failure) |
| 11-24 | **Inkling 2 in the server: snapshots, its chat format, DSpark (I2 step 7)** (`zero/engine_inkling.h` ink_snapshot / ink_restore / ink_snapshot_host / ink_restore_host / ink_ring_guard: the conv arena and the drafter's feature row copied on the GPU, the sliding slots' and the drafter's sliding layers' window [p - 1,024, p) to host memory only when a pass is about to overwrite it, as Gemma's ring_guard; `written_hi_` / `swa_lo_` kept for Inkling; `src/chat_inkling.h` inkling::OutputParser and parse(s, final); `tools/server*.{cpp,h}`: the refusal removed, the format's render / parser / stop token / effort, the system prompt's end at the first user message, the turn start at the prompt's end, `--dspark`, a warm-up draft at load, sampled requests without drafts unless `ARC_DSP_SAMPLED=1`; `--slots` > 1 falls back to 1 for Inkling; `make_tiny_inkling2 --byte-vocab`) | the server refused Inkling | no speed change measured: the warm-up moves runz's one-time ~150-200 ms first-draft cost to the server's load (not timed separately in the server). **Memory:** per snapshot ~4 MB on the GPU (the conv arena, 3 snapshots) and, once the rings would overwrite its window, ~168 MB of RAM on Inkling 2 Mini (40 sliding slots x 1,024 positions x 4 KB, the drafter's 2 sliding layers x 1,024 x 4 KB); the host snapshot copies it at once. With `--dspark` the drafter's sliding rings hold 1,024 + one chunk, rounded to 256 (before: 1,024): +768 positions on iGPUs (+6 MB), up to +8,448 at 8,192-token chunks (+66 MB) | the tiny file with a byte vocabulary, serverz `--ctx 4096 --chunk 16 --dspark`, temperature 0: a follow-up resumed at the last prompt's end (194 tokens) after 300 generated tokens (the window from the host copy) and after 40 (still in the rings), a new conversation at the system prompt's end (102, the host snapshot), and a streamed follow-up: each answer the same as a fresh server's for the same request (content and reasoning); tests/test_inkling_chat (the streaming parser: the deltas add up, no call text as content while it is written, the call whole at its end); runz unchanged: the tiny file's logits 4464F33C..., resident 5596CB02..., the DSpark tests' greedy text the plain one, oracle 28 / 60 and 35 / 91 accepted as before, `ARC_DSP_CHECK` bit for bit. `ARC_DSP_CMP` gave 145 of 146 and 138 of 139 on two runs of one binary (one draft differs either way, at a different step: run to run, not this change) |
| 11-24 | **Inkling 2 Mini, the real file: KL, the catalog, packages** (unsloth's Inkling-2-Mini-UD-Q8_K_XL; `tools/server_catalog.h` supported; `zero/gguf_pack.h` the expert store's float_to_q8 for Inkling, as the engine sets it (the fingerprint and records the same); `zero/engine_inkling.h` the expert data required only with ARC_INK_RESIDENT=1 (a package lists them without), ink_ones_ / ink_zeros_ made with their data (a dry run allocates nothing: the model list stopped with error -30)) | runz only, not in the catalog; a package refused at load | laptop iGPU, ctx 2048, every expert in the GPU cache (15.26 GiB, 100 %; RAM free 1.6 GiB): load 141 s the first time (the expert file 108.8 s), 20-28 s after; a 24-token chat prompt TTFT 8.7 s (first run), generation 5.34 tok/s (3.67 GB read a pass, 19.6 GB/s, 27 % of the measured 74 GB/s; profiled next) | **KL against ref_forward** (f32 activations, double sums, the weights dequantized from the file; 78 s on the CPU) over the chat prompt + the model's 64 greedy tokens, 88 positions: prompt path 0.00478 (max 0.171), top token 88 / 88; decode path token by token 0.00428 (max 0.110), 87 / 88. The text coherent (its reasoning about Rayleigh scattering). The tiny file's package: the logits the GGUF's, 4464F33C...; the tiny file 4464F33C..., resident 5596CB02... as before |
| 11-24 | **Inkling 2: every quant type** (`zero/engine_inkling.h`: streamed experts gated on is_w8_type, the shared MoE path's list, plus the float types as Q8_0 records; the resident path NVFP4 / BF16 / Q8_0 / F32 as before, its error naming both lists; `tools/make_tiny_inkling2.cpp --exps-type T --mats-type T` (any GGUF type: Q4_K / Q6_K / IQ4_XS quantized, the others random codes with the blocks' scale fields set to the source rms, each block checked through dequant_row; the FFN 256 wide so the down rows are whole superblocks), the default file unchanged byte for byte) | streamed experts NVFP4 / BF16 / Q8_0 / IQ4_NL only: Q4_K_M, UD-Q4_K_XL, IQ4_XS ... refused at load | no speed change (a type's own path, as the other MoE models') | the tiny file in each type, experts and 2D matrices, against ref_forward (40 positions, prompt / decode): Q2_K 0.00000 (rel L2 0.33 %), Q3_K 0.00024, Q4_K 0.00033 / 0.00023, Q5_K 0.00000 (0.23 %), Q6_K 0.00021, Q4_0 / Q4_1 / Q5_1 0.00000 (0.45-0.68 %), Q5_0 0.00008, Q8_0 0.00023, Q8_1 0.00017, IQ1_S 0.00015, IQ1_M 0.00021, IQ2_XXS 0.00023, IQ2_XS / IQ2_S 0.00018, IQ3_XXS 0.00020, IQ3_S 0.00019, IQ4_NL 0.00024, IQ4_XS 0.00021, MXFP4 0.00022, NVFP4 0.00029, BF16 0.00043, F16 0.00046, F32 0.00041; the largest at one position 0.0015; worst cosine 0.9938 or above; the top-token shares 33-40 / 40 (a near-flat tiny model: top probability ~0.005, its ties flip) |
| 11-24 | **Inkling 2: the projections of one input as one stack of rows, one GEMV a token** (`zero/engine_inkling.h` ink_stack_load: q, gate, rel, and k / v on a sliding layer, each a view of the stack; ARC_INK_STACK=0 apart) | a GEMV each, 1,548 launches a token | skipzx-lab, a Pro B60, Inkling 2 Mini IQ4_NL, `--bench-pp 512 --n 128`, A B B A: 24.44 / 24.44 -> 24.61 / 24.62 tok/s (+0.7 %), 1,548 -> 1,412 launches a token (`ARC_LAUNCH_STATS=1`), host 2.78 -> 2.60 ms a token | `--dump-logits` the same as main bit for bit (4e0dadf3...); no more memory (views) |
| 11-24 | **Inkling 2: in[1] / in[2]'s norms with their quantization in one launch** (`zero/engine_inkling.h` ink_layer: ink_rmsnorm_q right before the k / kcp and v / vcp GEMVs where those inputs are their own; a one-query global layer's normed at once, as before) | ink_rmsnorm, then quant_rows inside each GEMM | skipzx-lab, the same card and run: 24.43 tok/s, level; 1,548 -> 1,492 launches a token | `--dump-logits` the same as main bit for bit (4e0dadf3...). Merged together with the stack: about 1,356 a token by reading, the combination's hash asked |
| 11-24 | **NVFP4 in the expert kernels' vector decoder (#45)** (`zero/kernels/decode.cl` vblock's NVFP4 branch under NV16 only (VB_TYPE through NV16_ON, so gemv_v, decode_w8 and moe_rg keep decode32's fold): each 32-block's 16 code bytes in one load, the E2M1 codes through the MXFP4 table, the two UE4M3 scales as decode32 reads them) | decode32 from a sub-group-staged window in local memory | skipzx-lab, a Pro B60, Inkling 2 Mini UD-Q4_K_XL, tg128: 20.24 -> 21.73 tok/s (+7.4 %); `--prof`: moe_gateup 832 -> 596 ms, moe_down 496 -> 297 ms (IQ4_NL 556 / 303) | `runz --dump-logits` the same as main 13bfe95 bit for bit (skipzx-lab); built and run only on his card |
| 11-24 | **NVFP4 experts read exactly per 16 in the per-tile expert kernels (#45, the users' bug 4)** (`zero/kernels/decode.cl` NV16 under `-DMOE_Q`: the codes as they are, each 16-value half's DP4a sum times its own UE4M3 scale in `decode_moe.cl` moe_term; `ARC_NVFP4_FOLD=1` the fold as before; the start line says which path folds: with decode + GEMM off (Inkling 2's BF16 / Q8_0 layers 20-23), every chunk's gate / up exact, the down projection of chunks of 320+ tokens folded on moe_rg) | the two half scales folded into one per 32, the smaller half's codes rounded, an integer division a value | skipzx-lab, a Pro B60, Inkling 2 Mini UD-Q4_K_XL, tg128: 11.40 -> 20.22 tok/s; `--prof`: moe_gateup 3,859 -> 832 ms, moe_down 2,343 -> 496 ms (still 1.50x / 1.64x IQ4_NL's 556 / 303) | KL against the f32 reference (`bench/kl_options`, 480 positions of USAGE.md, token by token): 0.00468 / max 0.144 -> 0.00450 / max 0.137, top token without near-ties 452 / 460 -> 451 / 460; `ARC_NVFP4_FOLD=1` gives main's numbers exactly (skipzx-lab); built and run only on contributors' cards (the laptop does no runs since 2026-11-24) |
| 11-24 | **DSpark: the drafter's second file layout (`zero/engine_dspark.h` load_dspark_v2, #45 / #96)** (unsloth's re-export through llama.cpp's convert, ggml-org/llama.cpp e4b1cb5's conversion/inkling2.py: blk.N.ctx_mix and markov_ctx_mix softmaxed at export, markov_w2 = unembed hidden_out folded in fp64, markov_w1 cut to the tokenizer's rows, a mask row per slot, the window written + 1; picked by the tensors present) | the file refused ("not a DSpark drafter") | skipzx-lab, a Pro B60, Inkling 2 Mini IQ4_NL with `--dspark`: the new file 207 drafts / 59 accepted, the same as the old file; +4.7 % over plain | the old file's `--dump-logits` the same on main and the branch; the new file's text the same as without `--dspark`; `ARC_DSP_CMP` 207 / 207 drafts the same on the GPU chain as on the host's |
| 11-24 | **The Max 1550's prompt attention with the 128-register file by default (`ARC_ATTN_FX_GRF`)** (`zero/xe2/engine_xe2.h` attnfx defs: 128 registers where xehpc_on, `=256` the former form, `=128` any GPU; the B-series keep 256 until they measure it) | 256 registers a thread (`-cl-intel-256-GRF-per-thread`) | hibagus, one Max 1550 stack, the 27B, release .23.21 (04a9b33), `--bench-pp 32768 --n 1 --prof` (#48): attention 8,050 -> 6,232 ms at 32K (-22.6 %; 6,216 with the prefetch 2 spans ahead, -22.8 %), the 32K prompt 1,770 -> 1,944 tok/s; 262K prompt 428.1 -> 529.0 tok/s (+24 %; 530.5 with PFD 2), attention 527.7 -> 410.0 s. The work-group shape and the prefetch distance within 2 % once it is on (16,2 best) | every form passed the start check (attention against the CPU at start); the same kernel's arithmetic in another register allocation. The laptop's attention unchanged (not a Max) |
| 11-24 | **The 16-lane prompt GEMM in step every 128 values, opt-in (`ARC_GEMM_XW_K128=1` with `ARC_GEMM_XW_LOCK=1`)** (`zero/kernels/gemm_xw.cl` -DXW_K128: the split barrier's arrive on even chunks, its wait on odd ones; `zero/xe2/engine_xw.h` xw_k128; `bench/xw_all.h`: each 16-lane form with " L128" too), after oneDNN 3.14's B70 kernel (hibagus #92: `64 32 ... wg 4x8 ... k128 grf256`, 233-237 TOPS against xw_peak's best 232). Its 64x32 tile at 4x8 sub-groups was already a form (" 64x32 w4": TM 64, NC 2, WGX 4, the token sub-groups 8 by the engine's rule) | the lock around every 64-value chunk | not measured: B-series cards only (owners' runs asked) | ocloc 26.40 (the users' compiler) for bmg-g21 and bmg-g31, 64x32 w4, 64x32 w8 2dc rnd and 32x64: no spill, 4 -> 2 barriers in the loop, the same instructions otherwise (10,378 -> 10,364); xw_peak --all on the laptop with the DPAS emulated: every " L128" form's output identical to the plain kernel's (16x16 w1 / w2 / w4 / w8; the larger tiles spill in emulation only); only the barriers move, so the sums are those of the lock form; the start check on each card as for every form |
| 11-24 | **The 98 % same-top-token bar without near-ties (the user's rule, 2026-11-24), re-measured** (runz's KL lines, ARC_KL_TIE 0.08 nats) | the strict share only | - | over USAGE.md (480 positions) and Inkling's long answer (341), prompt / decode: **Inkling 2 Mini** KL 0.0080 / 0.0049, strict 98.2 / 97.7 %, without near-ties 328 / 331 and 326 / 331 (99.1 / 98.5 %): passes; **27B GSQ-RCO IQ3_S** KL 0.00070 / 0.00058, strict 98.3 / 97.1 %, without near-ties 443 / 444 (99.8 %) both: passes; **35B-A3B UD-IQ4_XS** KL 0.00557 / 0.00554, strict 97.3 / 96.9 %, without near-ties 456 / 466 (97.9 %) both: still under, the open "fix it" item |
| 11-24 | **A split model's generated-token sums meet on the GPUs, opt-in (`ARC_TP_DEVSYNC=1`; hibagus, #90, merged with the review's fixes)** (`zero/mgpu/engine_tp.h` tp_reduce_at: after its copies into the others' inboxes each GPU writes the sum's number into a 64-byte slot of every receiver (zexCommandListAppendWriteToMemory) and its list waits on its GPU until every sender's slot has it (WaitOnMemory, >=): no host wait and no host barrier a sum; the 32-bit numbers zeroed by every GPU before they reach 2^31 (a wrap would let every wait pass); set, generated tokens' sums take the direct path whatever the link check says; the start line names the form, or why it is not used; after a failure, a line that a GPU timing out was most likely waiting for another's part) | the host waits for every GPU's copies and meets the others at a barrier, ~128 times a token on the 27B | hibagus, 2 x Arc Pro B70 (26.40.40196.8), `--n 128 --gpus 2`, three rounds: with `ARC_TP_P2P=1` the 27B 51.56 / 47.77 / 48.82 -> 55.36 / 54.20 / 53.95 tok/s (+10.4 %, median step 18.2-18.4 -> 17.4 ms), the 35B-A3B 133.94 / 131.38 / 133.75 -> 144.13 / 143.92 / 139.88 (+7.2 %, 6.7-6.8 -> 6.3 ms); without P2P the 35B 134.0 / 132.2 / 132.4 -> 138.8 / 140.1 / 139.1 (its link check took the direct path), the 27B only where its check did (now always). From the PR: 4 Max 1550 stacks over Xe Link slower (35B +47 % step time): not for that host | the logits the same off / on, with and without ARC_TP_P2P (27B 7b4f73d5..., 35B-A3B 5e9371b4..., hibagus); built only here (no two GPUs), ARC_TP_SIM unchanged (it does not engage there: 9E3602A2... before and after the merge) |
| 11-24 | **ARC_GEMV_SPLITK=1 (opt-in; hibagus, #91, merged with the review's fix)** (`zero/kernels/decode.cl` -DSPLITK, `zero/engine.h` gemv_splitk: S sub-groups of one work-group share a row group, each every S-th step of its rows, their sums added in a fixed order; G rows a sub-group and S chosen so that the most sub-groups fit one round of the GPU's threads; where none fits the default rows stay; `ARC_GEMV_SPLITK_FORCE=S` a test) | one sub-group walks its G rows' steps alone | hibagus, the 27B, `--n 128`, three rounds: one Max 1550 stack 29.00 / 29.51 / 29.28 -> 29.97 / 29.97 / 30.20 tok/s (+2.7 %), an Arc Pro B70 33.84 / 33.80 / 33.72 -> 33.96 / 33.87 / 33.76 (+0.2 %, level). From the PR (before the fix): Max 1 / 2 / 4 stacks -5 / -3.5 / -5.5 % step time | another order of sums, so not bit for bit: the laptop's 4B / 27B over 480 positions token by token, forced to split 2 / 4 / 8 ways, KL 0.00089 / 0.00058 and top-1 474 / 466 of 480, the same as main; off, main bit for bit; hibagus: the 128 greedy tokens the same in all 12 runs (Max, B70); the PR: KL 0.00028-0.00032 against main, perplexity 10.1654 -> 10.176-10.189 |
| 11-22 | **The A770's big tile with B from global memory, opt-in (`ARC_GEMM_XW_BG=1` with WGL; the A770 plan's GEMM step)** (`zero/kernels/gemm_xw8.cl` -DXS_BG: only A staged in local memory, B block-read from global memory by each sub-group, with and without XW_GU; `zero/xe2/engine_xw.h` xw_bg_*, pack bit 16; `zero/engine_h8.h` h8_matmul1) | the big tile reads 128 B of operands from local memory a DPAS (32 block reads of 128 B a chunk); its K loop 184 instructions for 33 DPAS (ocloc dg2-g10); the A770's GEMMs at ~56 % of peak (skipzx-lab, #45) | to be measured on an A770 (`xw_peak --probe`'s local-memory rows and "slm 32x32 4x4 e2 p wgl bg" first). ocloc: the K loop 169 instructions, 19 local-memory messages (16 A reads) + 21 global (16 B reads), no spill. Local memory per work-group: A's only (half) | bit for bit: the start checks (xw_check forms 27 / 31, xw_gu_check8 at one and two blocks); the laptop's 4B (DPAS emulated, 512 tokens in 2 chunks, `--budget 0.1`) logits byte for byte (5B9ED11B700A5C52) with BG, BG + GU, BG + GU at 4,8 and BG with the copy path forced; the default unchanged |
| 11-22 | **attn_x8's lazy rescale, opt-in and parked (`ARC_ATTN_X8_LAZY=1`)** (`zero/kernels/attn_x8.cl` -DX8_LAZY: where sub_group_all(corr == 1) the P . V update o = fma(acc, pr, o), one rounding instead of two; `zero/xe2/engine_xe2.h` x8_lazy_env) | attn_x8 + PSH on skipzx-lab's A770 (#45, a67517b): 266.6 ms at 4K, 3,915 at 16K; at work-group 1 x 1 183.6 / 2,903, 1.48x / 1.41x attn_q8's 123.9-127.8 / 2,051-2,071 | not measured (parked: the gap is not this). ocloc dg2-g10: no spill, its branch 128 mad in place of 128 mul + 128 mad, ~-12 % of a PSH pair's instructions a span. Also measured: attn_q8's tile loop 1,055 instructions for 384 DP4a (16 keys x 3 heads x 1 token a sub-group), ~44 eight-lane slots a key x token x head, attn_x8 + PSH ~8: attn_x8 is not ALU-bound, its loss is K / V reads per sub-group pair without a shared local-memory tile | KL against f32, the 27B, 480 tokens of USAGE.md, token by token (DPAS emulated on the laptop): attn_q8 0.00056 (max 0.01328, top 469 / 480), attn_x8 0.00060 (max 0.01005, 476 / 480), attn_x8 + PSH + LAZY **0.00059 (max 0.01569, 471 / 480 = 98.1 %)**: within 0.015 mean and 98 %; the default unchanged |
| 11-22 | **The DeltaNet recurrence in one sweep a token, opt-in (`ARC_GDN_FUSE2=1`; the A770 plan's DeltaNet step)** (`zero/kernels/ops.cl` gdn_recur -DGDN_FUSE2: token t's update + q sums and token t + 1's decay + k sums in one pass, 8 sum chains in flight instead of 4; t + 1's k and decay requested a token earlier, q / v / beta one ahead as before; `zero/engine_load.h`) | the 27B on an A770: gdn_recur 315-337 ms at 4K against the B60's ~290 (#45); 48 v-heads x 128 lanes = 768 eight-lane threads on 512 EUs, each token two sweeps of 4 chains of 32 dependent FMAs. ocloc dg2-g10: the token loop 676 instructions, no spill | to be measured on an A770. ocloc: no spill on dg2-g10 or bmg-g21 (with all operands two tokens ahead dg2 spilled 102 messages, so only k and decay are); the laptop's 125H (8 lanes natively, few EUs: throughput-bound there) slower: gdn_recur 37.2 -> 40.6 ms on 512 prompt tokens, 39.1 -> 46.0 with 16 generated | bit for bit: the laptop's 4B logits byte for byte, 512 tokens in chunks of 256 (62F0A19492AFE9E4) and 16 generated after chunks of 100 (53AEDBE69A724FD4), with and without ARC_GDN_L1PF=2; the default unchanged |
| 11-22 | **The A770's big tile shaped per GEMM, opt-in (`ARC_GEMM_XW_SLM_WG_GU=X,Y`; the A770 plan's per-shape step)** (`zero/xe2/engine_xw.h` xw_big_gu_cfg / xw_big_for / XwRole: the gate / up GEMMs' column x token sub-groups, every other GEMM ARC_GEMM_XW_SLM_WG's; each input in the order of the GEMM that reads it, `zero/engine_h8.h` h8_matmul1 / rmsnorm_h8) | one work-group shape for every big-tile GEMM. skipzx-lab's A770 (#45, 413151a, GU + WGL, A B C C B A): 4,8 + WGL 1,597 / 1,572 tok/s, 4,4 + WGL 1,564 / 1,556; gemm_gateup 667 ms at 4,8 against 700 at 4,4, gemm_down / gemm_qkv 394 / 145 at 4,4 against 418 / 151 at 4,8 | to be measured on an A770: `ARC_GEMM_XW_SLM_WG_GU=4,8` with 4,4 elsewhere, all with GU and WGL; his rows sum to ~-60 ms (~+2.3 %) | bit for bit: the start checks with both shapes (xw_check a shape as the gate, xw_gu_check8 at the GU shape); the laptop's 4B (DPAS emulated, 512 tokens in 2 chunks, `--budget 0.1`) logits byte for byte (5B9ED11B700A5C52) with GU 4,8, without WGL, without the fused launch, the reverse (4,8 for the rest, 4,4 for GU) and GU 8,4 with the copy path forced (`ARC_GEMM_XW_WGL=2`); the default unchanged |
| 11-22 | **The A770's XMX prompt attention without its doubled softmax, opt-in (`ARC_ATTN_X8_PSH=1` with `ARC_ATTN_X8=1`; the A770 plan's attention step)** (`zero/kernels/attn_x8.cl` -DX8_PSH / -DX8_LEAN, `zero/xe2/engine_xe2.h` x8_psh_env; and the fix of `ARC_ATTN_FX_DEFS`, which never reached the build) | attn_x8 at 4K 289.9 ms against attn_q8's 121.6 on an A770, 1.6x slower at its best 1 x 1 work-group (skipzx-lab, #45). ocloc dg2-g10, the 27B's form (HD 256, HPG 6): no spill, the span loop 1,460 instructions for 36 DPAS (40.6 each; the GEMM's big tile 5.6): 259 float mul, 128 mad, 276 mov, 34 exp, two barriers a span; both sub-groups of a head make the same softmax | to be measured on an A770. ocloc: no spill; the pair's work a span ~2,780 -> ~2,040 instructions (the second sub-group P . V only), one barrier a span; LEAN alone 1,460 -> 1,389 | bit for bit attn_x8: the laptop's 4B (DPAS emulated, 512 tokens in 2 chunks) logits byte for byte (FC43BD0B851B0376) at work-groups 2 x 4, 1 x 1 and 1 x 4, with LEAN, PSH and both, and through the switch; the 27B's at its default 1 x 6 (A698CB2180B10407); a deliberately wrong P scale in the second sub-group was caught by the start check (0.5 of the output range) and changed the logits; the default unchanged |
| 11-22 | **The DeltaNet and attention outputs rotated where they are made, opt-in (`ARC_H8_OUT=1`; the A770 plan for 1,700 tok/s, the H8 passes)** (`zero/kernels/ops.cl` gated_norm_h8r and h8n_rotate (rmsnorm_h8r's rotation, now shared), `ops_attn.cl` attn_gate_h8r; `zero/engine_h8.h` h8_out_ok / h8_out_kernel / h8_out_run, `zero/engine_qwen.h`) | gated_norm_quant / attn_gate_quant write the f32 copy (H8F, K x 4 bytes a token: 100 MB a layer of the 27B at 4K), h8_act reads it back and rotates: 128 h8_act launches in a 27B prompt chunk, 101 ms of the A770's 4K prompt with rmsnorm_h8r 86 (skipzx-lab, #45) | to be measured on an A770: 64 h8_act launches fewer a chunk and the copy's write and read (~13 GB at 4K on the 27B). The laptop's 4B (512 tokens in 2 chunks): h8_act 128 -> 64 launches, gated_norm_h8r 48 and attn_gate_h8r 16 in place of the norm / gate; the laptop's 27B (512 tokens in 2 chunks) h8_act + gated_norm + attn_gate 75.1 + 43.3 + 14.2 = 132.5 -> 55.3 + 32.3 + 10.9 = 98.4 ms (-26 %). No extra memory | bit for bit: the laptop's 4B logits byte for byte (5B9ED11B700A5C52) and the 27B's (C18BAF746A4801E2) on and off, with the fused norm, the packed orders, WGL + GU, and without gemm_xw (ARC_GEMM_XW=0); rmsnorm_h8r's source restored as before 413151a (h8n_rotate a copy of its rotation for the new kernels only, so the default build cannot change: the Researcher's review), its logits the same at 8 and 16 lanes (ARC_GEMM_XW=0); the default unchanged |
| 11-22 | **The A770's GEMM operands in its work-group order, opt-in (`ARC_GEMM_XW_WGL=1`; the A770 plan for 1,700 tok/s, step 4)** (`zero/kernels/h8.cl` h8r_act and `ops.cl` rmsnorm_h8r -DXW_WGLA, `decode.cl` h8r_decode -DXW_WGLB, `gemm_xw8.cl` -DXS_WGLA / -DXS_WGLB with and without XW_GU, `h8.cl` h8_unwgl; `zero/xe2/engine_xw.h` xw_wgl_*, `zero/engine_h8.h` h8_prepare / h8_matmul1) | the packed order: a big-tile work-group's chunk is 16 pieces of A and 32 of B, 256 bytes each, spread over the matrix; the A770's 27B 4K prompt 1,588.7 tok/s with GU + 4,8 (skipzx-lab, #45) | to be measured on an A770 (xw_peak there: 126.9 T against 119.1, +6.5 %, e41f40b). No extra pass, buffer or launch on the main path; a GEMM the big tile does not take adds one copy of its input (`h8_unwgl`, a buffer as big as the H8 input, made only then) | bit for bit the packed order: the start checks on random data (xw_check's three WGL forms on the big tile's shapes, xw_gu_check8 at one and two blocks); the laptop's 4B (DPAS emulated, 512 tokens in 2 chunks of 256, `--budget 0.1`), logits byte for byte (5B9ED11B700A5C52) with WGL, WGL + GU, 4 x 8 sub-groups, the fused norm, and the copy path forced (`ARC_GEMM_XW_WGL=2`); the default unchanged |
| 11-22 | **The FFN's gate and up in one launch on 8 lanes, opt-in (`ARC_GEMM_XW_GU=1` on Alchemist; the A770 plan for 1,700 tok/s)** (`zero/kernels/gemm_xw8.cl` -DXW_GU with the big tile, -DXW_SLM -DXW_PTR -DXW_EPI2: a sub-group's two column groups the gate's and the up's rows of 16 output columns, the epilogue writing silu(gate) x up; `zero/xe2/engine_xw.h` xw_gu_matmul8 / xw_gu_check8) | two launches: the gate's f32 rows written to big_ and read back by the up GEMM (285 MB a layer each way at 4K on the 27B); the A770's 27B 4K prompt 1,535 / 1,545 tok/s (skipzx-lab, #45) | not measured on an A770 yet (asked, #45; the B60's 16-lane form gave +3.3 % / +3.8 % at 4K / 16K, #57). ocloc dg2-g10: no spill, the K loop 198 instructions for its 33 DPAS (the big tile's 184) | bit for bit the two launches: the start check on random packed data (two widths), and the laptop's 4B (DPAS emulated, 512 tokens, every FFN through `gemm_gateup`) byte for byte (5B9ED11B700A5C52); the default (two launches) unchanged |
| 11-22 | **The A770's 32 x 48 tile, opt-in (`ARC_GEMM_XW_SLM_TILE=32x48 ARC_GEMM_XW_SLM_WG=8,4`; QUEUE A4, after oneDNN's int8 GEMM strategy, #45)** (`zero/kernels/gemm_xw8.cl` XW_NC 3 with -DXW_SLM: B a column group and k-half at a time (XW_HB 2), the next stage read after the DPAS (XS_LATE); `zero/xe2/engine_xw.h` xw_piece: a width's part beyond a multiple of 384 by the 32 x 32 tile, through views of the packed weights) | the big tile 32 x 32 (4 x 4): 4K 1,540-1,545 tok/s on an A770 under Linux (skipzx-lab, 4f24052) | not measured on an A770 yet (asked, #45). ocloc dg2-g10 at 256 registers, 8 x 4 sub-groups: the K loop 235 instructions, 4.2 a DPAS, no scratch inside it (84 messages outside, the epilogue's); with B whole (XW_HB 1) or 4 x 8 sub-groups the loop spills | bit for bit: `xw_peak --emu` on the 125H "identical" on 17280x5120, 17280x5120:2 (up + SwiGLU) and 4992x17408; the 4B's 512-token logits with the tile (every GEMM through it, the widths' rests too: 2,304 of 2,560, 8,064 of 8,192) byte for byte the 32 x 32 tile's (5B9ED11B700A5C52), the start check passed on a width with a rest; the default forms' code unchanged |
| 11-22 | **The split regression's fix confirmed: aa80e99 (device properties and getenv read once, not per GEMV)** (manoreken2, #4, 4 x Pro B60, Windows, host sums, release 2026.11.22.12, the 27B `--bench-pp 512 --n 64`, twice, once after a reboot) | 2026.11.21.01, 4 cards: median step 48.8 ms (18.6 tok/s); 2026-11-07: 18.4 ms | tensor parallel, pp512 / tg / median step / sums waiting a step: 1 card 1,224.8 / 23.60 / 41.0 ms / -; 2 cards 1,342.6 (357 ms waiting) / 37.41 / 25.3 / 19.00 ms; 3 cards 1,435.9 (328) / 42.62 / 21.6 / 16.39; 4 cards **2,084-2,092** (218) / **53.0-53.2** / **17.3** / 11.7. The layer split over 4: pp512 1,790-1,801, tg 22.08, 42.1 ms | fixed: 17.3 ms against November's 18.4. What is left is the sums: 68 % of a 4-card step and 75 % of a 2-card step wait for them, the multi-GPU speed row's T1 / T2 for generation too (each sum overlapped with the next layer's work; their size, f16 on the host path, int8 with a scale per row as an option, KL-checked) |
| 11-21 | **The device's properties read once (`zrt::integrated()` / `xehpc()` / `hw_threads()` per Dev), the GEMV read-ahead choice once per engine, five per-layer getenv calls cached** (`zero/clrt.h`, `zero/xe2/engine_xe2.h`, `zero/engine_moe.h`, `zero/engine_qwen.h`): a split model's generation (issue #4) | manoreken2's 4 Pro B60s, Windows, release 2026.11.21.01, the 27B: 1 / 2 / 3 / 4 cards 22.5 / 19.0 / 19.0 / 18.6 tok/s, over 4 a median step of 48.8 ms (2026-11-07: 18.4 ms); the 35B 39.0 / 27.9 / 24.7 / 25.1. Cause (read from the code and her logs): host_cpu_on() (ARC_HOST_CPU default, 992ea08, 11-19) and xe2_gemv_pf() (the ARC_GEMV_DB default, 6466672, 11-15) on every GEMV, each a zeDeviceGetProperties, and getenv under the CRT lock, from every shard's thread at once | to be measured on the 4 B60s (release 2026.11.21.04). The laptop, one GPU, the 4B's tg128 alternated: 49.5 / 47.6 ms median before, 49.2 / 47.6 after (no change: there the calls were cheap and on one thread) | logits byte-identical, 1,024-token prompt + 32 tokens: the 4B, the 4B over 2 simulated GPUs (`ARC_TP_SIM=1 --gpus 2`), the 27B |
| 11-21 | **`ARC_FN_KV16=1` (a test switch): Flash Next's f16 K / V and f32 attention scores outside precise mode** (`zero/engine.h`, `zero/engine_load.h` fn_kv16, `zero/engine_setup.h`: the refusal lifted for it); `bench/stray_words.ps1` | the laptop, Flash Next IQ3_S (31 GB file), `bench/prompts/qwen-prose-3584.ids.txt` + 128 greedy tokens: the default 5.18 tok/s generation | KV16 4.69 tok/s (-9 %); precise 4.40; a 2-way split (`ARC_TP_SIM=1 --gpus 2`) runs, prompt 50-53 / generation 3.7 tok/s (4 ways: out of memory on the laptop's one GPU) | KL against precise mode token by token, up to the first token where the two choose differently: the default 0.0076 mean / 0.0211 max over 17 tokens, KV16 0.0045 / 0.0178 over 24 (the f32 reference on disk is the split 78 GB file's, which this laptop can't stream: an f32 KL for this file not made); unset, the code path is unchanged |
| 11-21 | **R1: copy drafting, `--copy-draft` / `ARC_COPY_DRAFT=1` (opt-in, with `--mtp`)**: where the last 8 down to 4 tokens appeared earlier in the context, the tokens after them are the drafts (`zero/engine_drafters.h` copy_lookup, mtp_sync_rows; `zero/runz.cpp`, `tools/server.cpp`) | the laptop, `--mtp`, 256 tokens, greedy: a code edit (a 2,690-character bash function, "add a parameter, give back the whole function"): the 4B 42.0 tok/s (39.2 in an earlier run), the 27B IQ3_S 17.5 (92 % of 240 drafts accepted); a summary of the README's first 6,000 characters: the 4B 29.4, the 27B 9.7 | the code edit: the 4B 58.5 tok/s (61 of 67 steps copied, 97.3 % of their drafts accepted), the 27B 22.1 (31 of 36 steps, 91.7 %); the summary: the 4B 30.2 (3 steps copied), the 27B 9.3 (1 step; the same passes, 78: within the laptop's noise). Matches from 4 down to 2 tokens: the 4B 56.8 / 28.7 (2-token matches 27 % right), 3 to 2 51.6 / 28.1. The lookup: up to 5 scans of the context per step without a match (estimated well under 1 ms at 100K tokens; not timed) | the same text as `--mtp` in every run; the dumped logits byte-identical to `--mtp`'s (the 4B edit 95D6B883..., summary 84FFE3E7...; the 27B edit D75954AA..., summary A1877EFC...) |
| 11-21 | **K1: every matrix of a layer-major prompt decoded once per segment: the shared expert, the router, DeltaNet's a / b and the indexer get staging slots of their own** (`zero/engine_load.h` weight_role, `zero/engine_stream.h`, `zero/engine_sessions.h` kRoles 16 -> 20) | the laptop, Flash Next IQ3_S, `--chunk 512`: decode_w8 398 launches at 512 tokens, 640 at 1,024, 1,124 at 2,048 (these five matrices shared one slot and were decoded again in every chunk, ~242 launches a chunk); 2,048 tokens 119.4 / 103.8 tok/s (alternated), 4K at the default chunk 149.0 / 149.4 | 398 / 496 / 692 launches (what grows is only a 64-token warm-up's own decodes); with a trace every matrix once per pass (48 MoE layers, 36 DeltaNet, 12 attention); 2,048 tokens 108.3 / 124.9, 4K 149.9 / 149.9 (the laptop's decoding is 2-7 % of its prompt time: the gain is for cards where it is 8-13 %, a B70's Flash Next). VRAM: ~9 MB more on Flash Next (a staging buffer for each new role, sized for its largest weight: the shared expert 768 x 2,560 x 3, the router 528 x 2,560, a / b, the indexer); none where a role has no weight (dense models unchanged) | byte-identical logits, 1,024-token prompt + 4 tokens, old build against new: Flash Next at chunk 512 and at its default (F7742E8C..., both the same as each other), the 27B at chunk 512 (9C7A7B34...), the 4B at chunk 256 (B32FD929...) |
| 11-21 | **The whole sweep: `xw_peak --all` (every gemm_xw8 form, staged) and gpu_sweep's phase X, -Contexts, going on after a stop; the engine takes any `ARC_GEMM_XW_SLM_TILE` and `ARC_GEMM_XW_DB=1` on every tile (opt-in)** (`bench/xw_all.h`, `bench/xw_peak.cpp`, `bench/gpu_sweep.ps1` / `.sh`, `zero/xe2/engine_xw.h`, `zero/clrt.h`) | the tile sweep: phase T's 8 fixed tiles; SLM tiles 32x32 / 64x16 / 32x16 only; a stopped sweep started again from the start | ~600 forms on 8-lane XMX, the best checked bit for bit and run in the model at 512 / 4K / 32K / max; speed: to be measured on the cards. The laptop (DPAS emulated): xw_peak --all 30 forms x 2 shapes and 24 local-memory forms, all identical to plain; gpu_sweep.sh's X and its resume run on stand-in programs | defaults unchanged: no switch set, the same code path; the laptop's 27B, the A770 preset emulated, 1,024 tokens: the default, 16x32 4x4, 32x64 2x4, 16x16 4x4 CPS 2 byte-identical (1E4CA6F9...); 64x64 8x4 CPS 4 refused (384 KB of local memory) and the default taken |
| 11-21 | **Alchemist: ARC_GEMM_XW_SLM_TILE / _WG / _CPS (opt-in), bigger work-groups through local memory** (`zero/kernels/gemm_xw8.cl -DXS_CPS`, XW_WGX 8 with XW_SLM; `zero/xe2/engine_xw.h`; `bench/xw_peak.cpp`) | the default big tile, 32 x 32 4 x 4 CPS 1: an A770's 27B 4K 1,491 tok/s (skipzx-lab, #45) | to be measured (xw_peak rows and the 27B asked on #45); ocloc dg2-g10 256 registers, spill / local memory: 32 x 32 4x8 / 8x4 0 / 48 KB, 64 x 16 4x4 0 / 40 KB, 8x4 0 / 48 KB, 8x2 0 / 32 KB, 32 x 16 8x4 0 / 32 KB, its CPS 2 0 / 64 KB; 32 x 32 CPS 2 3.1-3.6 KB (not offered) | bit for bit by construction (the same integer sums in chunk order); xw_peak --emu all identical; the laptop's 27B, the A770 preset emulated: four shapes byte-identical |
| 11-21 | **Q4_1, Q5_0 and Q8_1 weights load: decoded on the CPU, kept as Q8_0** (`src/quants.h`, `src/gguf.h`, `zero/engine_load.h`) | Qwen3.5 4B in Q4_1 / Q5_0 (llama-quantize from UD-Q4_K_XL): "unsupported weight type" | both load and run; against each model's own f32 reference over 480 positions: Q4_1 KL 0.00128 (max 0.0245), top token 473 / 480 (98.5 %), Q5_0 0.00103 (max 0.0118), 472 / 480 (98.3 %); Q8_1 not measured: no Q8_1 model at hand; against the UD-Q4_K_XL reference Q4_1 0.042, Q5_0 0.020 (llama-quantize's 4-bit to 4-bit); memory: 1.06 bytes a value (Q8_0) against Q4_1's 0.63 / Q5_0's 0.69 | the types that loaded before: the 4B and the 27B logits byte-identical before and after |
| 11-21 | **Measured, not taken: Flash Next's HC mixer rows in Q8_0 with f32 inputs** (`ARC_FN_HCBF16=0 ARC_HC_F32=1`; the idea: half the bytes read, the B65's hc_gemm_f32 23 % of its GPU time) | the laptop, Flash Next IQ3_S, the default (BF16 rows): prose 3,584 tokens 96.4 tok/s, KL 0.00914 (max 0.0634), 239 / 256; code 160 tokens KL 0.00459 (max 0.126), 155 / 160 | Q8_0 rows: prose 115.5 tok/s (+20 %), KL 0.00991 (max 0.121), 239 / 256; code KL 0.03392 (max 2.65), 156 / 160: over 0.015 on code, so the BF16 rows stay the default | against the f32 reference (tools/ref_forward), token by token |
| 11-21 | **Alchemist: the 32 x 32 tile through local memory by default where it fits, EPI2 on every tile** (`zero/xe2/engine_xw.h`) | an A770 at 150 W, Linux (skipzx-lab, #45, b9f011c, the 27B IQ3_S, paused runs), the defaults: 4K 1,286.0, 16K 1,191.6 tok/s; GEMMs 2,168 ms; xw_peak 93.5 TOPS (40 %) | EPI2 + NC 2 + WGX 4 + SLM 4: 4K 1,488.4 (+15.7 %), 16K 1,358.1 (+14.0 %); GEMMs 1,690 ms, every one faster; xw_peak 116.7 TOPS (50 %); EPI2 alone 1,322; 32 x 32 without SLM 548.8 (so not a fallback); memory: 32 KB local memory a work-group, the same buffers | bit-identical: checked at start (a 256 x 256 shape for the big tile); the laptop (the A770 preset emulated, the 27B): logits byte-identical at 1,024 and 600 tokens |
| 11-21 | **ARC_XCPU: the background copies committed at fixed points, the RAM tier's records for prefetches taken in order on the main thread** (`zero/xcache.h`, `zero/expert_store.h`, `zero/engine_moe.h`) | the laptop, Flash Next, ARC_XCPU=1, a 2 GiB tier, 8 GiB cache, 256 + 64 tokens, each run from the same .lru: three runs identical (115 CPU experts); the B-series' run-to-run differences (precise one-pass KL 0.00168-0.00519 over 6 runs) not reproduced here | three runs identical (116 CPU experts); speed on the laptop the same (the CPU experts 31-34 ms of a run); a B60 confirmation and its speed asked (#57); memory the same | ARC_XCPU on: one expert of 116 taken differently (the new commit points); off: unchanged; same-start runs byte-identical |
| 11-21 | **Measured: `ARC_GEMM_XW_SLM` (opt-in) on an A770** | skipzx-lab (#45, main a5deeff, 150 W, Linux, a 45 s pause before each run), the 27B IQ3_S at the defaults: 4K 1,288.3 / 1,280.3, 16K 1,195.9 tok/s; GEMMs 2,168 / 8,641 ms; xw_peak (the 27B's gate / up / down at 4K) 94.5 TOPS, 41 % of 232.4 | SLM=1 / 2 / 8: 4K 1,209.7 / 1,024.6 / 1,196.2, 16K 1,126.2 / 963.5 / 1,122.8; every 32 x 16 GEMM slower (+5-32 %); SLM=8 faster on the 16 x 32 ones (ssm_out 163.2 -> 150.4, o 54.9 -> 50.2 ms, -8-9 %: ~19 ms of the 4K prompt). xw_peak: slm 32 x 16 4 x 4 87.6 T, 2 x 8 39.0, 32 x 32 4 x 4 79.2 (down 7.81 ms against 8.38, up+SwiGLU 12.67 against 8.13). Stays opt-in | bit-identical (xw_peak: identical; checked at start) |
| 11-21 | **Data Center GPU Max: one GEMV row a sub-group by default (as `ARC_GVROWS=1`)** (`zero/engine.h`, `zero/xe2/engine_xe2.h`) | a Max 1550, one stack (hibagus, #48, main 03c310a): the 27B's generation 27.77 tok/s | 29.70 (+6.9 %), measured alone; memory the same | logits the same as the defaults' on that card (#48); other GPUs unchanged: the laptop's 27B at 4,096 tokens byte-identical |
| 11-21 | **Data Center GPU Max: `ARC_H8_NORM=0`, `ARC_H8_REUSE=0`, `ARC_GEMM_XW_PF=2`, `ARC_GEMM_XW_WGX=8` by default** (`zero/engine_h8.h`, `zero/xe2/engine_xw.h`) | the same card: the 27B's prompt 512 / 4K / 16K 1,936 / 2,645 / 2,129 tok/s | alone +5.9 / +4.6 / +2.9 / +2.1 %; together (with PFD=8, the default PFD now: PFD 1-8 were within 0.3 %) 2,066 / 2,910 / 2,306 (+10.0 % at 4K); memory the same | logits the same as the defaults' on that card (#48); other GPUs unchanged: the laptop's 27B at 4,096 tokens byte-identical |
| 11-21 | **Data Center GPU Max: `ARC_MOE_GR_GU=4`, `ARC_MOE_GR_DN=8` by default** (`zero/engine_moe.h`) | the same card: the 35B-A3B's generation 81.6 tok/s | 88.0 (+7.9 %), these two together; memory the same | logits the same as the defaults' on that card (#48); other GPUs unchanged: the laptop's 27B at 4,096 tokens byte-identical |
| 11-21 | **Data Center GPU Max: `ARC_MOE_GRF=256`, `ARC_MOE_CG=4` by default** (`zero/engine_moe.h`, `zero/xe2/engine_xe2.h`) | the same card: the 35B-A3B's prompt 4K / 16K 4,665 / 3,994 tok/s | GRF 256 alone +9.9 %, CG 4 alone +4.2 %; together (with CG 8) 5,138 / 4,348 (+10.1 % / +8.9 %); memory the same | logits the same as the defaults' on that card (#48); other GPUs unchanged: the laptop's 27B at 4,096 tokens byte-identical |
| 11-21 | **`ARC_GEMM_XW_EPI2` (opt-in, 8-lane XMX): the prompt GEMM's epilogue a row at a time** (`zero/kernels/gemm_xw8.cl -DXW_EPI2`, `zero/xe2/engine_xw.h`, `bench/xw_peak.cpp`) | an A770 at 150 W (skipzx-lab, #45, main a5deeff): `xw_peak --m 4096` default (32 x 16 w4, read-ahead) gate 6.67 / up+SwiGLU 8.13 / down 8.38 ms (41 % of 232 TOPS); 32 x 32 through local memory 7.19 / 12.67 / 7.81; the 27B 4K prompt 1,288.3 / 1,280.3 tok/s; ocloc dg2-g10 messages 239 (default), 525 (32 x 32), 457 (32 x 32 local memory) | to be measured on an A770; ocloc dg2-g10: 175 / 269 / 201 messages, no spill; memory the same | bit for bit (the same operations per value): `xw_peak --emu` on the 125H, 256 tokens, store / SwiGLU / split-K: identical (a fused add in its own loop differed by an ulp on split-K, so the add keeps its per-value condition); checked at start; the laptop's 27B, 1,024 tokens, the A770 preset emulated: logits byte-identical with EPI2 alone, with 32 x 32 tiles (NC 2) and with SLM=8 |
| 11-21 | **`ARC_GEMM_XW_SLM` (opt-in, 8-lane XMX): the prompt GEMM's operands through local memory, double-buffered** (`zero/kernels/gemm_xw8.cl -DXW_SLM`, `zero/xe2/engine_xw.h`, `bench/xw_peak.cpp`) | an A770 at 150 W (skipzx-lab, #45, main 9675fa5), the 27B 4K prompt 1,288.6 / 1,282.4 tok/s, GEMMs 2,169 ms (~28 % of its measured 232 TOPS); a Pro B60 1,866; ocloc dg2-g10 32 x 16 w4 with the read-ahead loop: 299 memory messages, no spill | to be measured on an A770 (`xw_peak` and `ARC_GEMM_XW_SLM=1`); ocloc dg2-g10: 32 x 16 4 x 4 249 messages, no spill, 24 KB local memory; 32 x 32 4 x 4 no spill, 32 KB; memory otherwise the same | bit for bit by construction (the same integer sums in the same order); `xw_peak --emu` on the 125H, 256 tokens, 512 x 1024 store and SwiGLU, 256 x 9216 split-K: identical; checked at start; the laptop's 27B, 1,024 tokens, the A770 preset emulated with its per-shape tiles: logits byte-identical at SLM unset / 1 / 2 / 8, the local-memory kernel built for the 16 x 32 and 32 x 16 tiles |
| 11-21 | **Measured: `ARC_GEMM_XW_DB` on the 32-token tiles (the Alchemist default) and `=2` (opt-in)** | an A770 at 150 W, Linux (skipzx-lab, #45, main 9675fa5, the 27B IQ3_S, a 45 s pause before each run), DB=0: 4K 1,241.5 / 1,242.1, 16K 1,163.8 tok/s; GEMMs 2,306 / 9,198 ms | DB=1 (default): 1,288.6 / 1,282.4 (+3.5 %), 16K 1,190.1 (+2.3 %); GEMMs 2,169 / 8,644; every 32 x 16 GEMM -2 to -11 %, the 16 x 32 ones as at DB=0. DB=2: 1,209.8 / 1,210.6, 16K 1,143.9: slower than DB=0 on every GEMM (32 x 16 +1-3 %, ssm_out / o +24 %), so it stays opt-in | bit-identical (both, checked at start; the laptop emulated) |
| 11-21 | **Streamed MoE: the expert cache's start-up fill out of the RAM tier by default where the tier and the cache cannot hold every expert** (`zero/xcache.h`, `zero/expert_store.h`) | a B65 32 GB (teodortomas, #47), Flash Next IQ3_S, serverz, 3.4K-token prompts, fill in the tier (main 3e00ff9 / 8c02980 default): 22.83 / 22.01 / 20.62 s; the SSD 26-28 GB a later request; generation hits 80-83 % | `ARC_XRAM_FILL=0` (main 8c02980, now the default there): 27.0 / 13.0 / 11.5 s (later prompts -41 / -44 %, 272-292 tok/s); the SSD 13 GB a later request; the tier ~12,000 records a request against ~6,000; generation hits 89-90 %; memory the same | the same results: the laptop's Flash Next, a 2 GiB tier forced, 256 tokens + 8: logits byte-identical at =1, =0 and the default |
| 11-21 | **`ARC_XRAM_FILL=0` (opt-in): the expert cache's fill at start kept out of the RAM tier** (`zero/xcache.h`, `zero/expert_store.h`) | a B65 32 GB (teodortomas, #47, main 3e00ff9, Flash Next IQ3_S, serverz, 3.4K-token prompts): later requests 27.99 / 25.95 GB from the SSD, 21.0 / 19.7 s; RAM tier 25.3 GiB | to be measured on the B65; at most ~11 GB less a request (the tier's copies of the GPU cache's records); memory the same | the same results: the laptop's Flash Next, a 2 GiB tier forced (ARC_XRAM_GB=2), 256 tokens + 8: logits byte-identical; records taken from the tier 128 -> 1 there (its cache state differed between the runs) |
| 11-21 | **Self audit: Alchemist's tile per GEMM shape off by default on split models; attn_split only where its work-group divides the tile; ARC_XCPU's default kept per engine** (`zero/xe2/engine_xw.h`, `zero/kernels/ops_attn.cl`, `zero/xe2/engine_xcpu.h`) | split models on A770s: the per-shape rule on a shard's sliced N / K (3-4 GPUs: the 27B's gate / up / down on the 16 x 32 tile, measured slower for them on one card); not measured split | split models: the one tile they had before 2026-11-20; speed not measured (no multi-A770 owner yet); memory the same | the same results bit for bit: the laptop's 27B, 4,096 tokens, HEAD's kernels against the new ones: logits byte-identical (the iGPU takes none of the host changes) |
| 11-21 | **Alchemist: `ARC_GEMM_XW_DB=2` (opt-in): the read-ahead loop with the next weights in place, unrolled over 4 chunks, on every tile** (`zero/kernels/gemm_xw8.cl -DXW_DB2`, `zero/xe2/engine_xw.h`) | ocloc 2026.1 dg2-g10, 256 registers: `=1` no spill, 18 DPAS (not unrolled); `=1` unrolled by 4: spills 5,696 bytes (16 x 32), 1,824 (32 x 16); A770 timings of `=1`: the 11-21 row above | `=2`: no spill, 76 DPAS (16 x 32), 72 (32 x 16); speed to be measured on an A770 (#45); memory the same | bit for bit by construction (the same DPAS in the same order); the laptop (the A770 preset emulated, 1,024 tokens of the 27B): logits byte-identical for `=0`, `=1`, `=2` |
| 11-21 | **Alchemist: `ARC_GEMM_XW_DB` by default, for 32-token tiles only** (`zero/xe2/engine_xw.h`) | an A770 (hansong80, #45, main 2a78721), the 27B 4K prompt, DB off: gemm_down 646.9 / 644.2, up 559.6, gate 473.8, qkv 235.4, z 155.6, q 92.1, ssm_out 169.7, o 55.3 ms; 1,151.3 / 1,151.6 tok/s | DB on every tile: down 583.0, up 526.2, gate 454.8, qkv 216.1, z 142.5, q 86.1, but ssm_out 405.2, o 131.0 ms: 1,094.4 / 1,095.5 (-4.9 %); now on the 32 x 16 GEMMs only: ~150 ms gained (+4 % expected, to be measured); memory the same | bit-identical: checked at start; the laptop (the preset emulated, 1,024 tokens of the 27B): logits byte for byte |
| 11-20 | **`ARC_GEMM_XW_DB=1` (opt-in, 8 lanes): gemm_xw8's packed loop with its reads one step ahead** (`zero/kernels/gemm_xw8.cl -DXW_DB`) | the A770's H8 GEMMs 1.5-2x a B60's (skipzx-lab, #45); ocloc dg2 32 x 16 WGX 4: 2,447 instructions, 303 sends | to be measured on an A770 / 140T (asked); ocloc dg2: 2,452 instructions, 240 sends, no reads between the loop's DPAS, no spills | the laptop (the preset emulated, 1,024 tokens of the 27B): logits byte for byte; checked at start |
| 11-20 | **Alchemist: a tile per prompt GEMM by default** (`zero/xe2/engine_xw.h` xw_tile_for, `ARC_GEMM_XW_SHAPE`) | A770 16 GB, the 27B IQ3_S, one tile (32 x 16, WGX 2): GEMMs at 16K 10,688.5 ms (skipzx-lab, 150 W) / 9,640.9 (hansong80, 225 W), at 4K 2,441.3 (hansong80) | each GEMM at its fastest of xw_pergemm's tiles: 9,988.3 (-6.6 %) / 9,251.6 (-4.0 %) / 2,355.7 (-3.5 %), the rule chosen from those (whole-prompt tok/s to be confirmed); memory the same | checked at start with a long-K shape; the laptop (the preset emulated, 1,024 tokens of the 27B): logits byte for byte with and without |
| 11-20 | **Flash Next: 4,096-token chunks on split models whatever the card's memory** (`zero/engine.h` fn_4k) | two A770s 16 GB (hansong80, #45, .20.03) at 2,048: prompt 465.9 / 466.3 tok/s, generation 12.17 / 12.76 | at 4,096: 527.0 / 528.3 (+13 %), 13.13 / 13.43 (+5 %); one 16 GB card keeps 2,048 | KL the same at both chunk sizes (skipzx-lab's A770, #57) |
| 11-20 | **`ARC_GEMM_XW_GU` on a Pro B70** (the default on discrete cards since fd9daa1) | joshdev-de (#27, Linux, 312 W, main e93fac1), the 27B 4K prompt 2,971.6 / 2,974.1 tok/s with 238 matrices' W8 resident, 2,811.1 with ARC_W8_PARTIAL_GB=0; gemm_gate + gemm_up 170.0 + 218.7 = 388.7 ms, GPU total 1,355.6 | **3,099.9 / 3,098.5** (+4.3 %), 2,929.7 (+4.2 %); gemm_gateup 331.3 ms, total 1,299.5 (-56.1); generation 35.0 both; memory the same | the start check "results checked bit for bit"; the B60's code prompt byte for byte (#57) |
| 11-20 | **`ARC_GEMM_XW_NC_E=2` (opt-in, 8-lane XMX): the n_embd-wide H8 GEMMs at 32 x 32** (`zero/xe2/engine_xw.h`) | an A770 (skipzx-lab, #45, 150 W) 27B 4K 1,217 tok/s: gemm_down 622.5, gemm_ssm_out 178.5, gemm_o 59.3 ms (a B60 313.9 / 88.0 / 29.0); ocloc dg2 gemm_xw8 32 x 16: 2,447 instructions, 68 DPAS, 303 sends, 80 syncs between first and last DPAS | to be measured on an A770 / 140T (asked); ocloc dg2 32 x 32: 4,964 instructions, 132 DPAS, 533 sends, 127 syncs; no spills | the laptop (the preset emulated, 1,024 tokens of the 27B): logits byte for byte; checked at start with an n_embd-wide shape |
| 11-20 | **`ARC_XCPU` on by default on discrete B-series cards** (`zero/xe2/engine_xcpu.h`; the user) | a Pro B60 (Linux, PCIe 3.0 x8, skipzx-lab, #57, a62be02), Flash Next IQ3_S, ~4,200-token prompt + 256: 22.66 / 22.59 / 22.25 tok/s (90 % hits) | 26.33 / 26.34 / 26.11 (+17 %, 99.6 % with the CPU's), ~13,340 experts on the CPU at 0.10-0.11 ms; RAM / VRAM the same | KL-checked (top token 701 -> 695 / 708 on the laptop, 241 -> 237 / 256 on the B60); not reproducible run to run (the fills' timing); the laptop (iGPU, off): Flash Next's logits byte for byte |
| 11-20 | **Flash Next's 4,096 chunk from 20 GiB on discrete cards, 2,048 below** (`zero/engine.h` fn_4k; the user: "keep the faster one") | an A770 16 GB (Linux, 150 W, skipzx-lab, #57) at 4,096: prompt 4K / 16K / 32K 428 / 535 / 500 tok/s, generation after 16K / 32K 13.3 / 12.8, cache 14 % | at 2,048: 416 / 517 / 486, generation 15.1 / 15.2 (+14 / +19 %), cache 16 %; the B60 24 GB keeps 4,096 (531 / 672 / 629, generation 23.3 / 23.0); memory: the smaller chunk's buffers back to the cache | KL against f32 (256 positions) the same at both: the A770 0.00774, the B60 0.00740 / 0.00897 |
| 11-20 | **`ARC_GEMM_XW_GU` on by default on discrete 16-lane cards** (`zero/xe2/engine_xw.h`) | a Pro B60 (Linux, PCIe 3.0 x8, skipzx-lab, #57, main a62be02), the 27B 4K / 16K prompt 1,805.8 / 1,764.9 tok/s | 1,865.9 / 1,831.6 (+3.3 / +3.8 %); memory the same | a 4K code prompt's logits byte for byte; the laptop (iGPU, off there): Flash Next's logits byte for byte |
| 11-20 | **Precise mode's CPU experts in one pass by default** (`ARC_XCPU_Q2=1`: both; the user's choice; `zero/xe2/engine_xcpu.h`) | ARC_XCPU=1 in --precise: two passes on the CPU (A2): KL 0.00076 / 0.00222 (548 chat / 160 code positions against f32), top token 702 / 708, 0.302 ms an expert | one pass: 0.00126 / 0.00251, 700 / 708, 0.187 ms an expert; run to run (which experts the CPU takes follows the background fills' timing) code 0.00168-0.00519 over 6 runs, chat 0.00084-0.00152 over 3, worst 697 / 708 = 98.4 % (two passes: 0.00222-0.00224); the laptop: no tok/s change from ARC_XCPU on an iGPU; the B60's asked | ARC_XCPU unset: logits byte for byte as before; ARC_XCPU_Q2=1: A2's logits |
| 11-20 | **`ARC_XCPU_Q2=0` (opt-in): precise mode's CPU experts in one pass** (`zero/xe2/engine_xcpu.h`, `zero/engine_moe.h`) | the laptop (driver 32.0.101.9175), Flash Next IQ3_S package, 4 GiB cache + 8 GiB RAM tier, --precise, ARC_XCPU=1 (two passes on the CPU, A2): 0.302 ms an expert, 4.00 tok/s | one pass: 0.187 ms an expert, 4.20 tok/s (the iGPU: no ARC_XCPU gain here; a B60's asked); RAM / VRAM the same | token by token against f32, 548 chat + 160 code positions: KL 0.00076 / 0.00222 (two) -> 0.00126 / 0.00251 (one), top token 702 -> 700 / 708; off 0.00075 / 0.00221, 702; unset: logits byte for byte as after A2 |
| 11-20 | **`ARC_GEMM_XW_GU=1` (opt-in): the FFN's gate and up GEMMs in one gemm_xw launch, silu(gate) * up in its epilogue** (`zero/kernels/gemm_xw.cl -DXW_GU`, `zero/xe2/engine_xw.h`, `zero/engine_qwen.h`; the B70's 3,000 plan) | a Pro B70's 27B 4K prompt 2,962-2,972 tok/s, gemm_gate 170 + gemm_up 219 ms (joshdev-de, #27, main 7368768); ocloc bmg: 4,683 instructions, first-to-last DPAS 285, 93 sends, no spills | to be measured on a B70 (asked, #27): with and without resident weights; ocloc bmg: 2,253 instructions, first-to-last DPAS 237, 128 DPAS as before, 70 sends, no spills; memory the same | the laptop (DPAS emulated, driver 32.0.101.9175): the 27B's 480 + 16 tokens, logits byte for byte with and without; checked at start against the two launches |
| 11-20 | **`ARC_XCPU=1`: the CPU runs precise mode's second pass too, and works on packaged models** (`zero/xe2/engine_xcpu.h`, `cpu_experts.h` `quant_act32_q2`, `zero/engine_moe.h`; self audit A2) | the laptop (driver 32.0.101.9175), Flash Next IQ3_S as the launcher packs it, 4 GiB expert cache, 8 GiB RAM tier: `ARC_XCPU=1` computed no expert (a package's expert tensors are virtual, and the CPU refused layers without GGUF data); on a raw GGUF in `--precise` the CPU's experts ran one int8 pass where the GPU runs two | the CPU computes the misses on packages too: 128 generated tokens, ~10,700 experts on the CPU; precise 0.301 ms an expert (both passes; default 0.176), 9 threads; 3.92 tok/s precise, 4.29 default (the iGPU reads RAM directly: no speed gain here, as before); RAM / VRAM the same (two residual buffers of a few KB) | KL token by token against f32 (160 code tokens): precise 0.00221 off -> 0.00222 on (max 0.0667 -> 0.0659, top token 158 / 160 both); default 0.00827 off -> 0.00379 on (top 158 -> 156 / 160); `ARC_XCPU=0`: logits byte for byte as before, default and precise (64 tokens) |
| 11-20 | **`ARC_ATTN_X8=1` (opt-in): the prompt attention as flash attention on 8-lane XMX** (`zero/kernels/attn_x8.cl`, `zero/xe2/engine_xe2.h`; QUEUE A6 / T4) | an A770's 27B: `attn_q8` on DP4a, 13.6 % of its 16K prompt; 4K prompt 1,223 tok/s; the 140T's 4K prompt 10.1 s | **to measure on an A770 / 140T** (`--bench-pp 4096` / `16384` / `65536` with `--prof`, attention's ms); ocloc `dg2` / `arl-h` for the 27B's shape: 256 registers, no spills, 1,459 / 1,446 instructions and 72 memory messages per 32-key span (32 DPAS); memory: 12 KB SLM a work-group, nothing else | the laptop with the DPAS emulated (`=2`), against `attn_q8`: 27B 4 x 512 tokens of USAGE.md KL 0.00058 (max 0.0128, same top 98.53 %, perplexity 6.1498 -> 6.1582), one 4,096-token chunk 0.00056 (max 0.0146, 98.83 %); 4B 4 x 512 0.00078 (max 0.0176, 98.33 %, perplexity 12.7311 both); start-up check 1.1e-2 / 6.5e-3 of the output range (limit 2e-2); against f32 (`--kl-ref`, the 27B, 480 positions of USAGE.md, driver 32.0.101.9175): `attn_q8` 0.00056 (max 0.0133, top token 469 / 480) -> 0.00060 (max 0.0101, 476 / 480 = 99.2 %). Off: the 4B / 27B logits bit-identical (480 tokens + 16) |
| 11-20 | **Prompt chunks of 4,096 for Flash Next (from 2,048, on 15 GiB+) and the streamed MoE models (from 8,192)** (`zero/engine.h`; the user's choice) | Flash Next: a Pro B70 4K / 16K 1,150 / 1,110 tok/s, cache 23.35 GiB; the laptop (driver 32.0.101.9150) 4K 156, generation after 5.3; the streamed 35B (laptop sweep, QUEUE 19.4) 32K 604, cache 77 % | Flash Next 1,257 / 1,216 (+9 %), cache 22.53 GiB; the laptop 164, 5.8; the 35B 533 (-12 %), cache 81 %; Gemma 4 unchanged (2,048) | Flash Next KL against f32 (3,584 tokens, driver 32.0.101.9175) the same at both: default 0.00894 (max 0.062), precise 0.00583 (max 0.068) |
| 11-20 | **The warm-up runs passes of 2-8 rows** (`zero/engine.h` warm_up_once; joshdev-de, PR #65) | a Pro B70, `serverz --slots 4`, 27B, after an update: the warm-up 10.9 s; first request 35.2 s (3.6 tok/s), first round of 4 19.3 s | the warm-up **85.6 s (~75 s more, once after each update)**; first request 4.0 s (32.1 tok/s), first round 9.0 s; later starts the same | **bit-identical** (`--dump-logits` on the B70's 27B / 35B-A3B) |
| 11-20 | **The warm-up covers an MTP head's multi-row passes and the `ARC_*` switches** (`zero/engine.h` warm_up_once; joshdev-de, PRs #62 / #63) | a Pro B70, kernels cold after an update: Flash Next's first MTP answer 5.03 tok/s (drafting 17.6 of 19 s), the 35B-A3B's 11.4; the 27B's first run with `ARC_GEMV_WAVE_MT=0` 18.1 | 56.1, 131.3, 64.8 tok/s; later answers the same; one warm-up more per switch set | **bit-identical** (`--dump-logits` on the B70's 27B / 35B / Flash Next; the laptop's 4B with and without MTP) |
| 11-20 | **`ARC_140T_RES=1` (opt-in): Alchemist keeps the decoded weights for chunks under 768 tokens** (skipzx-lab, PR #61) | an A770, Linux: 4B 128 / 512 / 4K tokens 1,161 / 2,744 / 5,025 tok/s; 9B 684 / 1,621 / 3,175 | 2,030 / 3,170 / 5,006; 9B (`--budget 14`) 1,487 / 1,854 / 3,182; GPU buffers 4B 3.9 -> 7.7 GiB, 9B 6.6 -> 13.9 | each chunk one of the existing paths, bit for bit; KL on 512 tokens 4B 0.00197 -> 0.00102, 9B 0.00186 -> 0.00118 |
| 11-19 | **Split models: `ARC_TP_P2P=prompt`'s split by default when direct is 0.5-0.8 of host memory** (`zero/mgpu/engine_tp.h` choose_sums) | hibagus's 4 Max 1550 stacks (#48), 27B `--gpus 4`, 5 rounds: the timed choice (host memory) pp512 2,204-2,239 tok/s, tg64 46.99-47.23 | `=prompt` (now the timed choice there): 2,676-2,697 tok/s (+21 %), 46.83-47.30; memory: the inboxes, as `=1` | **bit-identical**: the paths sum the same values (laptop `ARC_TP_SIM`, `=prompt` / `=1` / `=0`) |
| 11-19 | **iGPUs with 16-lane XMX: H8 from 256 tokens** (`ARC_H8_MIN` 1024 -> 256) | release .05 on a1ex4's Arc 140V (#60), 27B `--bench-pp` best of 3: 256 tokens 96 tok/s, 512 176, 1K 185 (no H8 below 1,024) | 256: 156, 512: 252, 1K: 339 (H8; the .04 speeds), 128: unchanged (89-93, no H8); memory the same | prompts of 256+ tokens back on the H8 path (480-token KL 0.00117, top 470 / 480, as in .04); under 256 the plain XMX path (0.00057) |
| 11-19 | **`ARC_TP_P2P=prompt`** (opt-in: the prompt's reduce-scatter direct, generated tokens' sums through host memory; `zero/mgpu/engine_tp.h`) | hibagus's 4 Max 1550 stacks (#48), 27B: host memory (the timed choice) 512-token prompt 2,137-2,161 tok/s, step 19.7-20.0 ms; `=1` 2,548-2,573, 20.4-20.9 ms | expected: the prompt of `=1` with the steps of host memory; to be timed there; memory the same as `=1` (the inboxes) | **bit-identical**: logits of `=prompt`, `=1`, `=0` equal (laptop, `ARC_TP_SIM`, 4B over 2) |
| 11-19 | **iGPUs with 16-lane XMX: H8 from chunks of 1,024 tokens** (`ARC_H8_MIN`, `zero/engine_h8.h` h8_igpu_rows_ok; Arc 140V / B390) | a1ex4's Arc 140V (issue #60), 27B: 480-token prompt with H8 126 tok/s; 128 tokens 83-86 tok/s (70 % weight decode); 4K 444 | 480 tokens without H8 (now the default below 1,024): 147 tok/s; 128 tokens without H8 93-98; 4K unchanged (H8); VRAM the same | 480 tokens: KL 0.00117 (max 0.029, top token 470 / 480) -> 0.00057 (max 0.007, 473 / 480); both paths were already measured and KL-checked; the 125H and discrete cards unchanged |
| 11-19 | **`ARC_XCPU=1` for DeepSeek-V4.1** (MXFP4 / Q5_1 / Q8_0 CPU kernels, the clamped SwiGLU; `zero/xe2/cpu_experts.h`, `engine_xcpu.h`) | the laptop, a real-width DeepSeek-V4.1 with Unsloth's types (random weights), 0.75 GiB expert cache, RAM tier on, 64 tokens: 47.0 tok/s, 25.4 % hits | 44.5 tok/s (the iGPU reads RAM directly: no gain there), 84.2 % hits, 1,067 experts on the CPU at 0.135 ms each; RAM / VRAM the same | the kernels against exact dequantized sums: within ~1e-8; KL over 160 tokens 0.0572 against 0.0578 off (the random model's level); off: Flash Next's logits byte for byte as before |
| 11-19 | **`ARC_XCPU=1` (opt-in): a generated token's experts missing from the GPU cache computed by the CPU** (`zero/xe2/engine_xcpu.h`, `cpu_experts.h`, `xcache.h` fill; skipzx-lab, PR #55) | a Pro B60 in a PCIe 3.0 x8 slot (Linux, Xeon W-2155), Flash Next IQ3_S, ~4,200-token prompt then 256 tokens, alternated: 22.55 / 22.54 tok/s (89.7 % hits; a miss ~0.36 ms over the link); an A770 on PCIe 3.0 x16, Flash Next Coder IQ1_M: 20.0 / 20.6 | **27.30 / 27.53 (+22 %)**, ~10 % of the expert lookups on the CPU at ~0.1 ms each (10 threads); the A770 18.9 / 20.1 (no gain, so opt-in); RAM: small buffers; VRAM the same | KL over 480 tokens (`--kl-decode`) 0.0134 / 0.0157 in two cache states against 0.0141 off; off: logits byte for byte as before (Flash Next, 64 tokens) |
| 11-19 | **A split token's missed experts read their table from a GPU copy** (`ARC_XSPLIT_TAB`, `zero/engine_moe.h`; default on Alchemist, issue #56: the A770's 35B-A3B text corrupted with experts streamed) | the laptop forced (`ARC_XSPLIT_TAB=0`), Flash Next IQ3_S streamed (87.3 % hits, the split on), 48 tokens, warm cache: 6.87 / 6.98 tok/s | `=1`: 7.04 / 6.93 tok/s (noise); `=2` (the wait alone) 6.94; VRAM + one table row (n_expert x 8 bytes) | **bit-identical**: `--dump-logits` of `=1` and `=2` equal `=0` byte for byte; the iGPU and Battlemage keep `=0`. Not run on an A770 yet |
| 11-19 | **Pack and expert-file failsafes** (`zero/gguf_pack.h`, `zero/expert_store.h`, `src/platform.h`): B2 a same-named package from another file refused; D1 Ctrl+C / SIGTERM stops between batches, the `.tmp` removed; S3 the free space checked first; S7 a stale `.tmp` removed with a line; S11 no idle sleep on Windows; B6 Linux `madvise(MADV_DONTNEED)` on copied source pages | `serverz --pack` Gemma 4 26B Q4_0 from the laptop's SSD: the Researcher's baseline (2026-11-19, ca51ae5) | 130 s from nothing; a folder with stale `.tmp` files: both removed, logged; another source recorded under the same name: exit 1, the package GGUF unchanged; the same source again: accepted, the expert file reused; Flash Next IQ3_S (83.6 GB) packed in 809 s through it; RAM / VRAM the same | **byte-identical**: the expert file (404376F9...) and the package GGUF (CAC3643A...) equal the baseline's SHA-256 on all three packs that wrote them |
| 11-19 | **The expert file written from a batch's source rows read in order** (`zero/expert_store.h` `build`, `src/platform.h` `prefetch_mapped`; `ARC_XBUILD_POOL=0` the old reads): a batch's 32 experts are one contiguous range in each expert tensor, copied out of the mapping in one pass (the next batch's prefetched meanwhile) before the threads convert it, where the threads faulted ~96 scattered small reads at once | `serverz --pack`, Gemma 4 26B Q4_0 from the laptop's SSD (warm cache): 120 s cold / 102 s warm; Flash Next IQ4_XS from an external USB disk: ~17-80 MB/s, cancelled | **102 s cold / 73 s warm (-28 %)**; the USB disk reads 156 MB/s sequentially (a plain copy), the pattern the build now uses; RAM: one batch of source rows (~85 MB for Flash Next IQ4_XS), freed after each layer | the expert file and the package GGUF byte-identical (SHA-256) to main's build (Gemma 4 26B: a fused gate_up and 704-wide down rows, the padded path) |
| 11-19 | **`ARC_HOST_CPU` on by default on discrete cards: the weights kept in RAM computed by the CPU** (`zero/xe2/engine_hostcpu.h`) | d-dorok's B580 (PCIe 3.0, i9-9900KF), the 27B `--bench-pp 512 --n 64`, two rounds: 0.49 GiB in RAM 7.11 / 7.11 tok/s, 0.85 GiB 4.54 / 4.54, 1.02 GiB (4K) 3.90 / 3.90 | 13.70 / 13.68, 11.88 / 11.87, 10.26 / 10.27; the prompt the same or faster; RAM + ~1.1 bytes a weight of those matrices | KL-checked: the laptop's 4B token by token 0.00138 / 0.00156 / 0.00174 (1 / 2 / 4 GiB on the CPU) against 0.00336 on the GPU; the 27B's greedy tokens the same |
| 11-19 | **Alchemist: gemv_v's types one row a sub-group** (`zero/engine.h` gemv1_rows) | an A770, the 27B, `--prof-gen` 32 tokens: gemm_down 395.7, gate 284.4, up 280.5, qkv 109.7 ms | 321.2, 273.0, 272.7, 104.4 ms; in the model (a second A770, two rounds) unbatched 12.62 -> 13.20 tok/s, with ARC_BATCH=64 21.40 -> 21.19 (so only without batching, Linux, since the same day); VRAM the same | **bit-identical** (a row's sums do not depend on its sub-group: the laptop's 8-lane path, the 27B's `--dump-logits` equal with ARC_GVROWS=1) |
| 11-19 | **gemm_xw's 2D C stores retried with the add's product rounded first (`-DXW_C_RND`) when the start check fails** (`zero/kernels/gemm_xw.cl`, `zero/xe2/engine_xw.h`; hibagus, PR #51) | a Data Center GPU Max 1550 (one stack, driver 25.18, Linux), the 27B: 4K prompt 2,459-2,462 tok/s, 512 1,745-1,751, `--gpus 2` 4K 3,254-3,265 (the plain form: the 2D one failed by 1-6 ulp) | 2,641-2,642, 1,938-1,940, 3,369-3,380; VRAM the same | **bit-identical**: the check is bit for bit against gemm.cl; logits equal before and after on an 11K-token prompt (27B, 35B-A3B) |
| 11-19 | **`ARC_HOST_CPU=1` (opt-in): the host-memory weights' one-token GEMV on the CPU** (`zero/xe2/engine_hostcpu.h`) | the laptop, `ARC_HOST_WEIGHTS_GB` forced: the 4B with 1 GiB in host memory 19.80 tok/s; the 27B with 0.5 GiB 5.03 | 13.05 / 4.22 tok/s (the laptop's GPU reads host memory at full speed: the B580 over PCIe is the target); RAM +~1.1 bytes a weight of those matrices | 4B KL against f32 token by token 0.00138 / 0.00156 / 0.00174 (1 / 2 / 4 GiB) against 0.00336 on the GPU; 27B: the same 48 greedy tokens |
| 11-19 | **Flash Next: the HC mixer rows in BF16 by default** (`zero/engine_load.h`, `zero/engine_slots.h`; `ARC_FN_HCBF16=0` the old Q8_0 rows) | the laptop, IQ3_S: 2,048 prompt 138.1 / 136.9 tok/s, generation 7.71 / 7.98; expert cache 14.50 GiB | 115.9 / 115.3 tok/s, 7.37 / 7.36; expert cache 13.76 GiB (0.73 GiB to the mixer rows) | KL against f32 (mean, max): 160 code tokens 0.0153 / 0.555 -> 0.0046 / 0.126 (this build: 0.00459, `=0` 0.01525), token by token 0.0283 / 2.533 -> 0.0083 / 0.189, prose 3,584 0.0105 / 0.161 -> 0.0091 / 0.063; same top token 95.0 / 95.6 / 93.0 -> 96.9 / 98.8 / 93.4 % (the code prompt and the prose still under 98 %: F3 / F5) |
| 11-18 | **Tried, not kept: `moe_combine` and the next layer's `rmsnorm_quant` in one kernel (QUEUE 35-1)** | the laptop, the 35B, `--bench-pp 128 --n 64`: 21.20 / 21.42 tok/s, 632 launches a token | 21.15 / 21.23 tok/s, 593 launches | not bit-identical (`--dump-logits`, a USAGE.md prompt + 16 tokens), even with the norm's sub-group size; reverted |
| 11-18 | **Alchemist on Windows: `ARC_BATCH=64` by default** (`zero/clrt.h`) | two A770s (issue #45), 27B `--bench-pp 128 --n 64`: 12.67 / 14.33 tok/s, a step 78.6 / 69.4 ms | 21.58 / 22.66 tok/s, 46.1 / 43.8 ms; VRAM and RAM the same | **bit-identical**: `--dump-logits` hashes equal at 0 / 16 / 64 / 256 on both cards; the laptop unchanged (off there), forced 64 bit-identical (4B) |
| 11-18 | **`ARC_IQ3S_TILE=1` v2: every row's loads of a pair before any decode, and the next pair's with `GEMV_PF` / `GEMV_DB`** (`zero/kernels/decode.cl`) | the laptop, the 27B, `runz --bench-pp 128 --n 64`, tile off: 5.52 / 5.52 tok/s | tile on: 5.46 / 5.48 tok/s (the laptop has no read-ahead; the B70's v1 drop 35.24 -> 32.7 is what v2 targets); VRAM the same | **bit-identical** on against off: generation, MTP text, H8 and 140T perplexity hashes, `ARC_GEMV_PF=1` and `ARC_GEMV_DB=1` forced |
| 11-18 | **Flash Next: `hc_gemm_f32`'s store loop over `HCF_ROWS`** (`zero/kernels/ops_flashnext.cl`) | `ARC_HCF_ROWS=32`: rows 17-32 of each group unwritten (KL 4.6) | bit-identical to 16; precise 2,048 prompt 16 rows 91.6 / 90.4 tok/s, 32 rows 75.7 / 75.1: 16 stays | `--dump-logits`, precise, 32 against 16 |
| 11-18 | **DeepSeek-V4.1 Engram: a blocked shift blocks every longer one** (`zero/engine_ds41.h`, `tools/ref_forward.cpp`) | the pad for that one shift only | as llama.cpp's `engram_hash`; the same rows on text without a dead token | tiny model, 300 tokens, KL 0.00208 against the reference changed the same way |
| 11-18 | **H8 turned off after build: its float copy dropped, kernels rebuilt** (`zero/engine.h`) | the float copy written and sized into `aq_` | not written | the laptop's 27B `ARC_140T=1` (no XMX) bit-identical to the default |
| 11-18 | **`ARC_XPRED` tried, removed: the next layer's experts guessed and read early** | Flash Next, the laptop, 64 tokens: 8.39 / 8.20 tok/s, 94.4 % hits | 7.43 / 7.40 tok/s, 91.3 % hits, 27 % of the guesses used | not bit-identical; not kept |
| 11-18 | **Flash Next: `hc_up1` quantizes its own output** (`-DHC_UPQ`, `zero/kernels/ops_flashnext.cl`, `zero/engine_flashnext.h`) | the laptop, Flash Next IQ3_S, 48 tokens after a 6 KB README prompt: 6.08 tok/s; 97 `quant` launches a token | 7.75 tok/s (one pair of runs, noisy); those 97 launches gone; VRAM: + E / 256 ints (40 bytes) | **bit-identical**: default and precise generation, MTP verify passes (`--dump-logits`, `ARC_HC_UPQ=0` against 1) |
| 11-18 | **`runz --mtp`: the server's kernel warm-up first** (`warm_up_once`), and an `MTP time` line | the laptop, the first `--mtp` run after a build: the 35B 4.6 tok/s (verify pass 493 ms, a draft 86 ms), Flash Next 1.94 (pass 942 ms) | the kernels built before the timed run: the 35B 34.1 tok/s on that first run (pass 85 ms), Flash Next 7.74 (pass 334 ms); VRAM / RAM the same | the 35B's `--mtp --dump-logits` bit-identical before and after |
| 11-18 | **`ARC_H8_NORM` on by default on discrete cards; 3 MTP drafts for the 27B there** (`zero/engine_h8.h`, `zero/xe2/engine_xe2.h`) | a Pro B70, Linux, 312 W, the 27B, main 7368768 (joshdev-de, issue #27): 4K prompt 2,890 tok/s (`--bench-pp 4096`, best of 3); `--mtp` code prompt 4 drafts 57.5 tok/s | 2,972 tok/s with it; 3 drafts 59.8 tok/s (2: 58.2); VRAM / RAM the same (no buffer added; the f32 copy is no longer written) | `ARC_H8_NORM`: hashes equal on the B70; MTP drafts change the passes, not the greedy answer; the iGPU path unchanged |
| 11-18 | **`ARC_IQ3S_TILE=1`, opt-in: dense IQ3_S rows repacked as planes at load for the one-token GEMV** (branch iq3s-tile merged; `zero/engine_load.h`, `zero/kernels/decode.cl`) | the laptop, the 27B, `runz --bench-pp 512 --n 64`, alternated: tg64 4.13, 4.49 tok/s | 4.34, 4.57 tok/s (noise: bandwidth-bound); VRAM and RAM the same (in place) | **bit-identical** on against off and off against the build before (4B, 27B, `--dump-logits`); the B70 A/B asked for (issue #27) |
| 11-18 | **The automatic room beside a dense model's weights on a discrete card: the KV cache as allocated, the card's whole reported memory** (`plan_tight`) | an Arc B580 12 GB, PCIe 3.0, the 27B at 4K, `runz --bench-pp 4096 --n 64` (d-dorok, issue #37, commit 7703141), `ARC_HOST_KEEP_GB` swept: 2.5 (old rule) 2.24 GiB in RAM, pp 1,606, tg 1.94; 1.75: 1.49, 1,711, 2.80; 1.25: 0.99, 1,783, 3.98; 1.0: 0.74, 1,827, 5.03; 0.75: 0.49, 1,877, 7.08; 0.5: 0.24, 701 (over the card's memory), 7.51 | automatic: ~1.21 GiB of room, ~0.95 GiB in RAM (computed from the sweep: weights 10.57 GiB, card 11.33 GiB, buffers 1.56 GiB); d-dorok to measure | a placement change (which weights are in RAM), not the arithmetic; the iGPU path bit-identical (4B, `--dump-logits`) |
| 11-18 | **Review fixes** (CHANGELOG 2026-11-18): tight by the old rule, the automatic room for RAM weights only; ARC_TP_EVSUM failsafe; QSA rows with no key give 0; two-pass experts; server, XLSX, web page and UTF-8 fixes | the laptop, 4B and 27B, a 104-character prompt + 24 tokens (`runz --dump-logits`) | the same | **bit-identical** (4B, 27B); serverz checks: an unknown `tool_choice` name answered in 5.5 s with a call; `stop: ["\n"]` after indented code ends at the newline; a bare string part 30 prompt tokens as its text part. `ARC_TP_EVSUM=1` over 2 (`ARC_TP_SIM`, 4B): bit-identical to the build before; `ARC_TP_HANG=1:20:wait` with `ARC_TP_TIMEOUT=5` ends with its error in 8.1 s (12.2 s before: the 10-s grace, then the release). The 27B on a 12 GB card at 4K (by hand, not measured): `runz` keeps ~0.4 GiB more weights on the card than the old rule, `serverz` the same as it |
| 11-18 | **A dense model near a discrete card's size: the room kept beside its weights worked out from the model and the context** (`plan_tight`, at most the old 2.5 GiB rule; ce50be5) | an Arc B580 12 GB, the 27B, a 4,240-token context (d-dorok, issue #37): 2.24 GiB of weights in RAM, ~1.5 GiB of the card unused, 1.94 tok/s generation | d-dorok to measure | a placement change only (which weights are in RAM), not the arithmetic; the iGPU path unchanged |
| 11-15 | **`attn_fx`: the plain causal prompt attention as flash attention on XMX, on by default on discrete cards** (PR #29, joshdev-de; `zero/kernels/attn_fx.cl`, `zero/xe2/engine_xe2.h`) | a Pro B70 (joshdev-de, issue #27, `069d7d5`, 27B IQ3_S, 312 W, best of 3), `attn_q8` on XMX: attention 117.4 ms at 4K, 1,706 ms at 16K, 26.94 s at 64K; prompt 2,310 / 2,123 / 1,284 tok/s | attention 44.7 ms / 625 ms / 9.63 s; prompt 2,406 / 2,477 / 1,943 tok/s (+4 % / +17 % / +51 %); 512 tokens 1,199 -> 1,205 | not bit-identical (P in 32-key blocks, attn_q8 16): KL against the plain path, 4 x 512 tokens 0.00152 -> 0.00146 (top token 98.14 -> 98.24 %), one 16K chunk 0.00141 -> 0.00138; greedy text the same, with and without MTP; checked at start against attn_q8 (2e-2 of the output range, else attn_q8); the laptop's iGPU bit-identical (not used there, 1,798-token prompt) |
| 11-15 | **4 MTP drafts a step by default for the 27B on discrete cards** (7 on iGPUs; `xe2_mtp_drafts`, `zero/xe2/engine_xe2.h`) | a Pro B70 (joshdev-de, issue #27, `a51686e`, 312 W), `serverz --mtp`, greedy, 400-token answers, 7 drafts: code 57.9, prose 49.6, json 79.1 tok/s (mean 62.2) | 4 drafts: 64.9 / 53.4 / 79.1 (mean 65.8, +6 %; code +12 %); 3 drafts 64.4 / 54.7 / 71.9 | the same greedy text (speculative decoding keeps the main model's tokens); the laptop's 4B MTP run bit-identical (its default is 3) |
| 11-15 | **`ARC_W8_PARTIAL_GB=auto`, opt-in: as many layer matrices keep a resident W8 copy as the room left after the model, its buffers and its context allows** (`w8_part_auto`, `zero/engine_load.h`; after a B70's 27B showed `W8 just-in-time` with 13.3 GiB of its 32 GB used, issue #27) | laptop, 4B with `--budget 0` (weights just in time), 1,798-token prompt: first token 3,119 ms; fully resident 2,096 ms | `auto`: 176 matrices, 3.57 GiB resident, first token 2,140 ms; serverz `--ctx auto` keeps its 262,144 tokens | logits identical to just in time (`auto`, `ARC_W8_PARTIAL_GB=1.5`, fully resident: `--dump-logits`); the B70 / B60 to measure |
| 11-15 | **`ARC_W8_PARTIAL_GB=auto` on an iGPU: slower, so discrete cards only** (`w8_part_auto`; a number still works on iGPUs) | a Core Ultra 9 285H, Arc 140T, 64 GB DDR5-5600 (PascalSoftwares, issue #5, 2026.11.15.11), 27B IQ3_S, 4K prompt, W8 just in time: 290 / 343 / 340 tok/s, after it 304 / 357 / 357 | `auto`: 400 matrices, 26.2 GiB resident (39.5 GiB on the GPU in all): 174 / 176 / 177 tok/s (-50 %) | logits unchanged (the switch is now ignored on iGPUs, with a line saying so) |
| 11-16 | **`ARC_W8_PARTIAL_GB=auto` on by default on discrete cards** (resident W8 in the room the context leaves; `ARC_W8_PARTIAL_GB=0` off) and the server's `memory (--ctx auto)` line with a `resident W8` term | a Pro B70 (joshdev-de, issue #27, `e431da2`, 312 W, 27B IQ3_S), W8 just in time: 4K prompt 2,491.7 / 2,489.9 / 2,479.1 tok/s at runz's 4K context, 2,478.0 / 2,475.5 at `--ctx 262144`; `h8_decode` 159-160 ms | `auto`: 2,694.1 / 2,697.2 / 2,687.7 (+8.1 %; 244 matrices, 15.71 GiB; `h8_decode` 64 ms) and 2,580.3 / 2,574.9 (+4.1 %; 113 matrices, 7.43 GiB; 116 ms); serverz `--ctx auto` the same 262,144 tokens | logits bit-identical (18,566-token prompt + 8, sha256 `4d7229b53d064ba9` both); iGPUs unchanged (the laptop bit for bit) |
| 11-16 | **The GEMVs' rows per sub-group from the GPU's thread count on discrete cards** (joshdev-de's `b70-gemv-wave`; `ARC_GEMV_WAVE`, `ARC_GEMV_WAVE_MT`, `zero/xe2/engine_xe2.h`; one token: T < N <= 4T rows 4 a sub-group, N > 4T one; 2-8 tokens: 3 / 4 / 5 rows, whichever fills the last round) | a Pro B70 (joshdev-de, issue #27, 312 W, 27B IQ3_S): generation 32.33 / 32.28 tok/s (median step 30.8 ms), Q4_K_M 26.03 / 26.04; serverz MTP 4 drafts 66.0 (code / prose / json 65.1 / 53.5 / 79.4) | generation 35.23 / 35.23 (+9 %, 28.2 ms), Q4_K_M 27.75 (+6.6 %); MTP 4 drafts 70.6 (69.4 / 57.5 / 84.8, +7 %), 7 drafts 62.5 -> 69.5; the prompt unchanged | bit-identical (`--dump-logits`, plain and 2 / 4 / 7 drafts, with and without each switch; KL 0.00146); the laptop's iGPU bit for bit (off there) |
| 11-16 | **A split model keeps no experts in RAM by default** (`zero/engine_stream.h`; `ARC_XRAM_GB=N` gives N GiB per GPU) | manoreken2's 4 Pro B60s, 1 TB RAM, DeepSeek-V4.1-Flash UD-Q8_K_XL, 2026.11.16.04: `runz --gpus 4 --bench-pp 512` and serverz out of GPU memory at the first prompt (`xcache.h:340`, each GPU 13.5-20.8 of 23 GiB in use) with every expert cache size tried | `ARC_XRAM_GB=0`: serverz `--ctx 32768` answers, a 2,560-token prompt 20.9 tok/s, generation 1.06 tok/s | a memory placement only: the same values (the experts are read from the SSD instead of RAM); one GPU keeps the RAM tier |
| 11-15 | **`ARC_GDN_CHUNK=3` on a Pro B70: slower, stays off** (the chunked DeltaNet on XMX, `gdn_chunk_x`) | joshdev-de, issue #27, `5faefcd`, 27B IQ3_S: `gdn_recur` 244 ms, 4K prompt 2,405 / 2,400 / 2,393 tok/s, 16K 2,202 | `gdn_chunk_x` 295 ms; 4K 2,327 / 2,328 / 2,329 (-3 %), 16K 2,146 (-2.5 %) | KL against the plain path 0.00152 -> 0.00141, perplexity 6.3341 -> 6.3511 |
| 11-15 | **The H8 GEMMs' split-K in pieces of 34 superblocks on discrete cards** (`ARC_GEMM_SPLIT`; the 27B's FFN down in 2 pieces, not 4) | a Pro B70 (joshdev-de, issue #27, `25ee32c`, 27B IQ3_S 4K prompt, three interleaved rounds, best of 3 each): 2,243.8 / 2,240.8 / 2,244.6 tok/s, `gemm_down` 253.3 ms | **2,316.3 / 2,309.4 / 2,314.7** (+3.1-3.2 %), `gemm_down` 214.5 ms, GPU total 1,803 -> 1,752 ms; one piece (`=0`) 2,287-2,290 | KL against the plain path (no H8, 4 chunks of USAGE.md): mean 0.00145 -> 0.00152, max 0.0388 -> 0.0517, same top token 97.55 -> 98.14 %, perplexity 6.3300 -> 6.3341 (plain 6.3149). iGPUs: 17 as before, the same bits |
| 11-15 | **`ARC_GDN_L1PF=2` on by default on discrete cards** (`gdn_recur`'s next operands prefetched into L1) | a Pro B70 (joshdev-de, issue #27, `cfdb293`, 27B IQ3_S 4K prompt, best of 3 after a warm-up): 2,216.5 / 2,214.1 tok/s (before / after the set), `gdn_recur` 293.3 / 288.9 ms | **2,247.2** tok/s, `gdn_recur` **263.3** ms (`=4` 2,246.5 / 265.0; `=8` 2,242.3; `=16` 2,238.7; `=32` 2,231.0). `ARC_GDN_PF=2`: 2,202.5 / 304.6 ms. chumbleyjl's B70, the 27B UD-Q5_K_XL: `=8` `gdn_recur` 253 -> 228 ms, its prompt bound by `decode_w8` (52 %) | logits bit-identical on the B70 (18,566-token prompt + 8: the same SHA-256 for `L1PF=2`, `=4`, `PF=2` and off); iGPUs: the same kernel as before |
| 11-15 | **`gdn_recur`'s operands further ahead, opt-in** (`ARC_GDN_PF=2` in registers, `ARC_GDN_L1PF=D` into L1; for the B70, issue #27) | a B70's 27B 4K prompt: `gdn_recur` 292 ms of 1,827 (16 %), as a B60's 289: latency-bound | laptop 4B 4K prompt, `gdn_recur` 238 ms -> 1,394 (`=2`) / 2,919 ms (`=4`): its 8-lane build spills; a B70's 16-lane build has no spill at `=2` (ocloc); `ARC_GDN_L1PF` does nothing on the laptop (no buffer prefetch). The B70: to measure | logits bit-identical (4B, 3,584 tokens + 8, `=2` and `=4` against off); off by default, so the default path is the same code |
| 11-14 | **serverz: the startup model keeps its `--ctx` when it is loaded again** (after `/v1/server/unload` or a failed switch to another model; PR #26, chumbleyjl) | started with `--ctx 262144`, unloaded, named again in a request: loaded at the automatic context (131,072 for the AutoRound Flash Next on a B70) | 262,144 again, after the unload and after a failed switch's recovery; other models still choose their own context, a startup `--ctx auto` stays automatic | server state only (tools/server.cpp), no engine or kernel change; the B70: the same reply to the same request before and after the reload |
| 11-14 | **Q5_1 weights on the GPU** (Unsloth's UD-Q4_K_XL Flash Next: its down experts; issue #23): decoded per 32-block into the per-32 int8 form, requantized with the block's own scale max(\|m\|, \|m + 31 d\|) / 127 | not loadable: "unexpected expert tensor blk.0.ffn_down_exps.weight" (PR #20 added the CPU reference only) | loads and runs on every path (decode_w8, the GEMVs, the experts' kernels: all through decode32) | tiny DeepSeek-V4.1, every expert used, 100 tokens, against tools/ref_forward (exact Q5_1): Q5_1 down experts KL 0.00363 prompt / 0.00362 token by token, top token 83 / 84 of 100; the Q8_0 control 0.00340 / 0.00343, 84 / 87. Rows of K = 640 (Flash Next's padded rows): not testable on the tiny model (DeepSeek rejects that width), the real model's KL to measure. Other types: their kernels compile to the same code (the new branches are QT == Q5_1 only) |
| 11-14 | **A dense split model with resident weights runs long prompts layer by layer when `ARC_TP_OVERLAP=1`** (or `ARC_TP_LM=1` without the overlap), so the overlap applies to it (issue #4) | manoreken2's 4 B60s, 27B IQ3_S at 64K (resident, chunk 512): 1,169 tok/s, with `ARC_TP_OVERLAP=1` 1,172: the overlap never switched on (chunk-by-chunk passes) | laptop (`ARC_TP_SIM`, 4B over 2, 3,584 tokens): the overlap's sum threads now start; speed: the B60s to measure | logits bit-identical: chunk by chunk = `ARC_TP_LM=1` = `ARC_TP_OVERLAP=1` (4B over 2, 3,584 tokens + 8); off (the default) and one GPU: the same code as before |
| 11-14 | **DeepSeek-V4.1's context memory counted by its own caches** (`ctx_bytes` / `ctx_buf_bytes`: the KV-source layers' compressed rows and index keys, the indexer's score buffers), and a split model's first-pass sum buffers counted when its expert cache is sized | the Qwen formula: 40 layers x 1,032 bytes per position + Qwen's `apart_`, 10.1 GiB at 262K for ~1.0 GiB real (tiny model, 4K -> 131K: 1.22 GiB counted); the sum buffers (~0.05 GiB at chunk 1,024) not reserved: manoreken2's 4 B60s, DeepSeek UD-Q8_K_XL at 262K, the cache planned to 0.01 GiB of the limit, out of device memory at the first prompt | tiny model, 4K -> 131K: **0.625 GiB** counted, the allocations' 0.62 measured (GPU buffers 0.19 -> 0.81 GiB); the cache leaves the sum buffers their room | memory sizing only, no arithmetic changed |
| 11-13 | **Flash Next's PLE history refreshed after a snapshot restore** (PR #15, chumbleyjl: `restore_host()` and `restore(slot)` read the token ids back, as `forward()` does; `verify()` does not) | native Linux B70, an 8,304-token prompt and a 1,024-token replay after a restore: drifted at character 344 of the reasoning | restored and cold continuations bit-identical (two restore paths, 256 tokens each, 127,139,840 logits compared) | the owner's runs; laptop: the 4B's `--snap-test` and logits unchanged (no PLE); Flash Next not on the laptop to run the new check |
| 11-13 | **Expert records copied without their pool's padding** (PR #14, chumbleyjl: warm-up, demand and deep-prefetch copies take the layer's record size, `zero/xcache.h`) | with the RAM tier, a padded copy read past a record in RAM: Flash Next with a 32 GiB tier crashed on a native Linux Arc Pro B70 | 32 / 64 GiB tiers complete there (the owner's runs) | laptop: the 35B-A3B forced into padded pools (`ARC_XCACHE_GB=1.2`: 1.47 MB x 37 layers and 2.00 MB x 4, 0.21 GiB padding), `ARC_XDEEP_MIN=256`, a 4,299-token prompt + 16 tokens, RAM tier off and `ARC_XRAM_GB=4`: bit-identical to main (`--dump-logits`) |
| 11-13 | **runz on Linux** (Ubuntu 24.04 in WSL2 on the laptop, Ubuntu's compute runtime 23.43; the engine's Windows calls behind `src/platform.h`) | Windows only: the 4B 32 tokens at 16.6-19.1 tok/s, KL 0.00100 against its f32 reference (480 positions, max 0.032, top token 472 / 480) | Linux (WSL): the same 32 greedy tokens at 14.7 tok/s (model read through `/mnt/c`); **KL 0.00090** (max 0.0071, top token 472 / 480); against the Windows run's logits KL 3.5e-4 mean (not bit-identical: another kernel compiler) | Windows build bit-identical to release 2026.11.13.09 (`--dump-logits`, the 4B 32 tokens and the 35B-A3B 16 tokens) |
| 11-13 | **Qwen3.8 Flash Next over several GPUs** (`--gpus N`; experts by expert, DeltaNet by k-head, attention by kv-head over 2 and whole over 3-4, the mixers / PLE / QSA indexer / shared expert whole on every GPU, each block output summed into `hco_`; docs/multi-gpu.md "Flash Next") | refused | runs over 2, 3, 4 (ARC_TP_SIM on the laptop: speed not measured); per GPU 3.66-3.93 GiB of weights and buffers plus 1/N of the 52.1 GiB of experts (over 4 B60s: 13.0 GiB each, all in GPU memory) | KL against the f32 reference, 450 tokens, prompt / decode: one GPU 0.0168 / 0.0151, over 2 / 3 / 4 0.0157 / 0.0140, 0.0159 / 0.0176, 0.0165 / 0.0162; `ARC_FN_PRECISE=1` one GPU 0.0093 / 0.0096, split 0.0083-0.0110; failsafes (`ARC_TP_HANG`) end cleanly; Flash Next on one GPU, 27B over 2, 35B over 2 and 4 **bit-identical** to the build before (`--dump-logits`) |
| 11-13 | **Pro B60 runs of release 2026.11.13.11** (manoreken2, issue #4) | 27B over 3 B60s: only pp512 measured (531); Flash Next over several GPUs: refused | **27B 4K over 3: 1,723.9 tok/s** (1 / 2 / 4: 1,322 / 1,597 / 1,888); **Flash Next 4K prompt 665 / 1,202 / 1,491 tok/s, generation 5.72 / 34.4 / 32.7 tok/s on 1 / 2 / 4 B60s** (over 4 every expert on the GPUs) | `runz --bench-pp 4096`, best of 3 |
| 11-15 | **The wide-tile H8 GEMM in larger work-groups, opt-in** (`ARC_GEMM_XW_WGX=2/4/8` column sub-groups per work-group, `ARC_GEMM_XW_LOCK=1` a split barrier each 64-value chunk; after urakozz's `pf_gemm_i8`) | B70 (issue #27, 25ee32c): GEMMs ~62 % of the XMX int8 peak, 27B 4K ~2,315 tok/s | speed: B-series cards to measure (`xw_sweep.ps1 -Group`) | laptop, DPAS emulated, 4B 703-token prompt: logits identical to the default in 6 variants; the start-up check passed in each |
| 11-15 | **A split model's sum waits count from the last expert read from the SSD** (`g_expert_reads_done`, `zero/io_beat.h`; the 120-s failsafe, `ARC_TP_TIMEOUT`) | manoreken2's 4 B60s, DeepSeek-V4.1-Flash Q8_K_XL, `runz --gpus 4 --bench-pp 512` on 2026.11.15.02: "GPU 1 did not bring a piece of its sums within 120 s" in the cold first run (every shard reading its experts from the SSD; one B60 alone takes 47.7 s for that run) | the B60s to measure | logits bit-identical (laptop, 4B over 2 with `ARC_TP_SIM=1`, 5 + 16 tokens, `--dump-logits` before and after); a timing failsafe only |
| 11-15 | **`ARC_GEMM_XW_WGX=4` and `ARC_GEMV_DB=1` the defaults on discrete cards** (the H8 GEMM in work-groups of 4 column sub-groups; the single-token GEMV one window ahead, dense models) | a Pro B70 (joshdev-de, issue #27, `6466672`, 312 W, 27B IQ3_S): 4K prompt 2,311.8 / 2,310.5 tok/s (two rounds), generation 31.88 / 31.90 / 31.84 tok/s (three rounds) | 4K prompt 2,395.5 / 2,396.6 (+3.7 %; `gemm_down` 214.7 -> 190.6 ms, `gemm_gate` 185.5 -> 180.3, `gemm_up` 249.4 -> 247.3); generation 32.25 / 32.32 / 32.32 (+1.4 %, median step 31.2 -> 30.8 ms) | logits identical on the B70 for every `WGX` / `LOCK` setting and `GEMV_DB=1` (`--dump-logits`, sha256 `148b802b39713384`); the laptop's iGPU bit-identical (unchanged path, 1,798-token prompt + 8) |
| 11-14 | **Arc 140T: gemm_xw8's operands in the DPAS order** (`ARC_GEMM_XW_PACK=3`, the 140T preset's default; issue #5) | the 285H's `xw_peak`, 27B FFN shapes: default 23.4 TOPS (4K), 21.6 (512); model 329.7 tok/s at 4K | `xw_peak` packAW 25.0 / 24.5 TOPS (+7 / +13 %); the model: the owner to measure (expected +4-5 % at 4K) | laptop, 140T preset with DPAS emulated: 27B logits identical with packing 3 / 1 / 2 and 0; default path identical to 2026.11.14.02 |
| 11-14 | **The norm and the H8 rotation of its rows in one kernel, opt-in** (`ARC_H8_NORM=1`, `ops.cl rmsnorm_h8r`; B60 prefill plan 13.5) | laptop, `ARC_H8=1`, 27B 2,048-token prompt: `rmsnorm_quant` + `h8_act` 687-694 ms | **498-545 ms** (the fused norm 267-270 ms, the remaining rotations 228-275); prompt within noise (122.3-122.7 -> 121.4-125.7 tok/s); B60: to measure (232 ms of its 4K prompt) | logits bit-identical on and off (4B chunks of 512, 27B, 4B over 2 with `ARC_TP_SIM`); off: identical to 2026.11.14.01 |
| 11-13 | **The wide-tile GEMM's prefetch of the next chunks, opt-in** (`ARC_GEMM_XW_PF=1/2/3`, `_PFD=1/2/4`; B60 prefill plan 13.2) | B60 27B: GEMMs ~52 % of XMX peak | speed: the B60s to measure (`xw_sweep.ps1 -Prefetch`); ocloc bmg: no spills, +16 messages a superblock per part | start-up check passes; DPAS emulated: 4B logits identical to gemm.cl's at every setting; default identical to 2026.11.13.11 |
| 11-13 | **A split model's W8 residency decided by its own share** (`tp_weight_share`; B60 prefill plan 13.1) | the 27B over 2-4 GPUs: weights decoded per prompt chunk at any `--budget` (the whole model's 37 GB counted) | resident with `--budget 20` over 2, `--budget 10` over 4 (the shard's ~18.5 / ~9.3 GB); speed: the B60s to measure | `ARC_TP_SIM`: resident = just-in-time bit for bit (4B over 2 / 3, with and without H8); one GPU identical to 2026.11.13.11 |
| 11-13 | **Wider H8 tiles for a sweep, opt-in** (`ARC_GEMM_XW_TM=64`, `ARC_GEMM_XW_NC=6 / 8` on 16 lanes, `4` and `TM=64` on 8 lanes; `xw_sweep.ps1 -Wide`, `xw_peak`'s new variants) | B60: 32 x 64 the widest; 140T: 32 x 32 | 32 x 96 (the rest of a width 64 wide), 16 x 128, 64 x 32, 32 x 128, 64 x 64; 140T 16 x 64, 64 x 16, 32 x 64; speed: the owners to measure | laptop, DPAS emulated: every shape's start-up check passes, 4B logits (2,710-token prompt, chunk 512) identical to gemm.cl's at all 10 shapes; xw_peak's 13 variants identical; the default path identical to release 2026.11.13.06 |
| 11-13 | **The wide-tile H8 GEMM on split models** (release 2026.11.13.05, each shard on gemm_xw 32 x 64) | 27B IQ3_S 4K prompt over 2 / 4 Pro B60s 1,368.8 / 1,734.0 tok/s (2026-11-12, `ARC_TP_PIPE` on) | **1,596.6 / 1,887.6 tok/s** (+16.6 / +8.9 %) | issue #4 (manoreken2), `runz --gpus N --bench-pp 4096 --n 0`, best of 3; each shard's kernel checked bit for bit at start |
| 11-13 | **The wide-tile H8 GEMM on by default on discrete cards** (`ARC_GEMM_XW`, 32 x 64 tiles, `gemm_xw.cl`; QUEUE 33.4) | a Pro B60, 27B IQ3_S, 512 / 4K / 16K prompts 691.1 / 1,066.5 / 978.9 tok/s; GEMMs gate / up / down 571 / 622 / 658 ms at 4K | **716.8 / 1,291.7 / 1,169.5 tok/s** (+4 / +21 / +19 %); gate / up / down 399 / 488 / 495 ms. 32 x 32: 739.5 / 1,267.5 / 1,147.6; 16 x 64: 598.2 / 940.5 / 871.1; 32 x 16: 636.9 / 955.9 / 884.1 | issue #4 (manoreken2), package 2026.11.13.04, `bench\xw_sweep.ps1`; logits identical at every shape; the laptop's default path identical to 2026.11.13.04 |
| 11-13 | **The chunked DeltaNet on XMX measured on a B60: not taken** (`ARC_GDN_CHUNK=3`) | 27B 4K prompt 1,087.1 tok/s (`gdn_recur` 290 ms) | `=3` 918.3 tok/s (`gdn_chunk_x` 886 ms), `=1` / `=2` 886.4 / 892.5; KL against `gdn_recur` 0.00102 (`=3`), 0.00106 (`=1` / `=2`) | issue #4, `bench\f33_sweep.ps1 -Quick`, best of 3; 512 tokens: 703.3 default, 639.5 with `=3` |
| 11-13 | **On a Pro B60: the rotation reuse and the swiglu skip** (`ARC_H8_REUSE`, `ARC_H8_SWI`; releases 2026.11.12.18-.19) | 27B IQ3_S 4K prompt, both off: 1,017.7-1,024.5 tok/s, `h8_act` 180 ms (400 launches), `swiglu_quant` 159 ms | the skip alone 1,048.2-1,068.7; **both 1,071.5-1,080.9 tok/s** (+5.5 %), `h8_act` 137 ms (256 launches), no `swiglu_quant` | issue #4 (manoreken2), package 2026.11.13.02, `runz --bench-pp 4096 --n 0 --prof`, 3 runs each |
| 11-12 | **The H8 down GEMM's rotation reads the up GEMM's output; `swiglu_quant` left out** (`ARC_H8_SWI=0` off) | laptop `ARC_H8=1`: 27B 2K prompt 120.7-123.0 tok/s, `swiglu_quant` 495-511 ms, `h8_act` 329-351 ms; 4B 823-898 tok/s | **27B 123.9-125.3 tok/s** (+2-2.5 %), no `swiglu_quant`, `h8_act` 374-404 ms; **4B 911-958 tok/s** | `runz --bench-pp 2048 --n 0 --prof`, 2 rounds of 3 runs, alternated; logits bit-identical on and off (4B, 27B, 711 tokens; `ARC_TP_SIM` 2 shards); the default path identical to 2026.11.12.18 |
| 11-12 | **H8 GEMMs on the same input rotate it once** (q / k / v, gate / up, qkv / z; `ARC_H8_REUSE=0` off) | laptop `ARC_H8=1`: 4B 2K prompt 922-927 tok/s, `h8_act` 800 launches 110-113 ms; 27B 118.9-121.6 tok/s, 400 launches 463-501 ms | **4B 934-937 tok/s**, 512 launches 82-84 ms; **27B 120.9-123.4 tok/s**, 256 launches 344-347 ms (about +1-2 %) | `runz --bench-pp 2048 --prof`, 2 rounds of 3 runs, alternated (the 27B's first run after a cold load left out); logits bit-identical on and off (4B, 27B, 711 tokens; `ARC_TP_SIM` 2 shards); the default path identical to 2026.11.12.17 |
| 11-12 | **Gemma's head-512 attention shapes at 32K (opt-in `ARC_FA_HL`, none taken)** | 12B 32K prompt 375 s (as it is, `--prof`, 416 B spilled) | `ARC_FA_HL=8` 418 s, `=4` 564 s; `ARC_FA_GR=2` 866 s (7.5 KB spilled); `ARC_FA_FS=4` 1,018 s: all slower | laptop, `runz --bench-pp 32768 --n 0`, one run each (ARC_BENCH_RUNS=1); logits bit-identical (2,311 tokens + 4) |
| 11-12 | **`ARC_TP_PIPE` on by default** (a split model's prompt sums in pieces) | 27B 4K prompt over 2 / 4 Pro B60s 1,298.9 / 1,629.6 tok/s; 27B IQ4_XS 32K over two Arcs (PCIe x4) 903.9 | **1,368.8 / 1,734.0** (+5 / +6 %); **1,033.7** (+14 %); the same logits bit for bit (ARC_TP_SIM 2 / 3 shards) | `runz --gpus N --bench-pp 4096 --n 0`, best of 3, with and without (issue #4, package fffaf1a; Reddit) |
| 11-12 | **The GEMV prefetch (`ARC_GEMV_PF`) for MoE models** on discrete cards | 35B-A3B generation on a Pro B60 79.93 tok/s | **88.91** (+11 %), bit-identical | `bench\decode_try.ps1`, 256 tokens, best of 2 (issue #4, package fffaf1a) |
| 11-12 | **The static audit's fixes** (docs/audit-2026-11-12.md): a sub-group guard in `gemv`, `gemv_v`, `moe_gateup_q`, `moe_down_q`; the CPU references `ref_qwen3a`, `gemma4v_ref`, `gemma4a_ref` built `/fp:precise`; the kernel cache per driver | logits of four models (27B, 35B-A3B, Gemma 4 26B, the DeepSeek-V4.1 test model; prompt + 8 tokens) | **bit-identical**, all four; the Qwen3-ASR encoder against its now `/fp:precise` reference: 0.024 % relative error (worst token 0.135 %), lowest cosine 0.999999 (8-s synthetic clip) | `--dump-logits` before and after, compared byte for byte; split-K measured on the way: not bit-identical to one pass (KL 0.00067), unchanged |
| 11-12 | **DeepSeek-V4.1's `joyai-llm` pre-tokenizer** (`pretokenize_ds3`: llama.cpp's DeepSeek-V3 split) | text split as Qwen's: a mixed 506-character text 205 tokens, llama.cpp 185 (the first difference at 2026: single digits against groups of three) | 185, the same as llama.cpp; 16 texts, ~140,000 tokens, all the same as llama.cpp b12292's `llama-tokenize` on the real vocabulary | tokens, not logits: every token id against llama.cpp; Qwen3.6-35B / Gemma 4 26B ids unchanged (3 texts each) |
| 11-12 | **`ARC_GEMV_SMALL_WG` off again by default on discrete cards** (the single-token GEMV of matrices with at most 512 sub-groups back to work-groups of 256) | a Pro B60 (issue #4, manoreken2, package 18acafc, `decode_try.ps1`, 256 tokens, best of 2), the small work-groups on: 35B-A3B UD-IQ4_XS 55.85 tok/s; 27B IQ3_S 23.52 | off: **35B 80.35 (+44 %)**, 27B 23.57; both off (with `WIDE_ROWS=0`) 80.50 / 23.05; `GEMV_PF=1` with them on 79.12 | the same tokens (decode_try's check against plain); bit-identical by construction (each row's sums unchanged); iGPUs unchanged |
| 11-12 | **DeepSeek-V4.1: RoPE of the queries touches only the rotated dims** (in place, no norm: the lanes below the last 64 dims return) | the real-widths test model, 1,200-token prompt: `ds_rope` 65 ms | 13.6 ms (the prompt within noise: 967-1,000 against 986 tok/s) | logits bit-identical (two test models, 300-token prompt + 16 tokens) |
| 11-12 | **DeepSeek-V4.1's indexer scores with a lane per compressed row** (`ds_ix_scores16`: each row's key read once for all heads, the queries broadcast; `ARC_DS_IX1=1`: one work-item per score) | the real-widths test model, 1,200-token prompt: `ds_ix_scores` 318 ms, 763 tok/s | **21 ms, 986 tok/s (+29 %)** (171 ms with the head count a run-time loop bound: d[] left registers); the share grows with the context (rows x queries) | logits bit-identical (two test models, 300-token prompt + 16 tokens) |
| 11-12 | **DeepSeek-V4.1 prompt attention: 16 heads a work-group, lane = key** (`ds_attn_gh`, the layout of Gemma's attn_fa_gh; `ARC_DS_ATTN_GH=0`: the one-head-a-sub-group ds_attn) | the real-widths test model, 1,200-token prompt on the laptop: `ds_attn` 1,756 ms of 2,907 ms GPU time, 407 tok/s (0.23 TFLOPS in the attention); heads per work-group 1 / 4 / 16 / 32 / 64 made no difference (1,756-1,861 ms) | **`ds_attn_gh` 275 ms of 1,439 ms, 765 tok/s (+88 %)** | a 16-head tiny model (`--heads 16 --nu 16`), 300 tokens, KL against f32: 0.00308 (ds_attn 0.00304; token by token 0.00303); the 8-head tiny model's paths unchanged; `--snap-test` bit-identical |
| 11-12 | **DeepSeek-V4.1 generation: the hyper-connection mixes over 16 work-groups a token, attention of 1-8 rows split over 8 sub-groups per head, keys in vector loads** (`ARC_DS_MIX1=1` / `ARC_DS_ATTN1=1`: the single kernels) | the real-widths test model (4 layers, laptop), 16 tokens after a 1,200-token prompt: 32.2 tok/s; `ds_mix` 99.4 ms, `ds_attn` 90.1 ms of 479 ms GPU time | **41.2 tok/s (+28 %)**; `ds_mix` 18.2 ms, `ds_attn` 60.6 ms of 369 ms (on the real model's 40 layers: ~62 -> ~11 ms and ~56 -> ~38 ms a token) | tiny model, every expert, KL against f32: 100 tokens 0.00300 prompt / 0.00318 token by token, 300 tokens 0.00367 / 0.00366 (before 0.00295 / 0.00318, 0.00363 / 0.00362); the vector loads bit-identical; `--snap-test` bit-identical |
| 11-12 | **DeepSeek-V4.1's key caches in f16** (window ring and the chunk's keys, compressed rows, index keys; `ARC_DS_KV32=1`: f32) | f32: 2 KB a compressed row, ~650 MB of caches at 128K context on the real model | f16: half (~325 MB at 128K, ~2.5 GB less at 1M) | tiny model, every expert, KL against the f32 reference (f16 / f32 caches): 100 tokens 0.00295 / 0.00323 prompt, 0.00318 / 0.00328 token by token; 300 tokens 0.00363 / 0.00361, 0.00362 / 0.00360; the real widths (1,200 positions, token by token) median 0.001 both, mean 0.051 / 0.049 (expert near-ties); `--snap-test` bit-identical with both |
| 11-11 | **The Arc 140T's H8 prompt GEMMs through gemm_xw8, 32 x 16 tiles at 256 registers, on by default** (its preset; `ARC_GEMM_XW=0`: off) | the 140T (issue #5, `bench\xw_sweep.ps1`, package 4b88121), Qwen3.8 27B IQ3_S: 512 / 4K / 16K prompt 147.6 / 214.1 / 205.4 tok/s; `--prof` 4K: gate / up / down 2,979 / 3,066 / 3,132 ms | **204.9 / 298.6 / 283.1 tok/s (+39 / +39 / +38 %)**; gate / up / down 1,904 / 1,971 / 2,132 ms. The other shapes: 16 x 16 at 128 registers 185.0 / 273.7 / 262.7, 16 x 32 185.5 / 275.9 / 256.7, 32 x 32 181.5 / 257.9 / 243.5 | logits identical to the old path at every shape (the 140T's sweep); the start-time check bit for bit; other GPUs unchanged |
| 11-11 | **Gemma's head-512 prompt attention: two query chunks per read, opt-in** (`ARC_FA_QB=2`; attn_fa_gh `-DFA_QB`; `bench\gattn_bench.cpp` new) | 12B global layer, gattn_bench, 32K deep: 574 ms (512 queries), 4,067 ms (4,096); engine 8K prompt attn_global 8,970 ms, 134.3 tok/s; 32K prompt attn_global 133.3 s, 96.8 tok/s | gattn_bench 484 / 3,432 ms (-16 %); engine 8K 8,567 ms, 136.8 tok/s; **32K 162.2 s, 89.1 tok/s (slower)**; again in the reverse order (opt-in first): 139.1 s, 95.2 tok/s against 133.7 s, 96.5 tok/s, still 4 % slower: off by default (the bench's random data and one chunk do not show what the engine's chunks at every depth do). Also tried: a lane per (row, q head), keys as uniform loads with no broadcasts: 706-928 ms (slower), dropped | 12B logits bit-identical (1,500-token prompt + 8 tokens) |
| 11-11 | **DeepSeek-V4.1-Flash (`deepseek41`), first engine path** (zero/engine_ds41.h, kernels/ops_ds41.cl; the tiny synthetic model of tools/make_tiny_deepseek41.py: the real model is ~231 GB) | not supported | tiny model (10 layers, window 16, top-k 8, 16 experts): 100 / 300-token prompts run, prompt or token by token | KL against tools/ref_forward (f32), every expert used (`--nu 16`, no expert choice to flip on a tie): 100 tokens 0.0032 prompt / 0.0033 token by token (mean over the positions), 300 tokens 0.0036 / 0.0036; last row 0.0039 in one chunk, chunks of 128, steps of 7 and of 1. With 4 of 16 experts KL 0.003-0.05 (near-ties flip an expert under int8 rounding, checked layer by layer). Qwen3.6 35B, Gemma 4 26B, Qwen3.5 4B logits bit-identical to 00cfa5d (300-token prompt + 16 tokens) |
| 11-11 | **Gemma 4's attention keys in f16** (`ARC_G4_KF16=0`: f32 as before) | f32 K: 26B automatic context 102,400 (images 110,592); 12B 8K prompt 128.4 tok/s, 26B 229.7 | f16 K: 26B 131,072 (images 131,072); 12B 129.0, 26B 230.7 (the same) | 20-token KL against f32: 12B 0.00000 (0.00000), E4B 0.00395 (0.00389), 26B 0.01013 (0.01014); 12B after an 8,839-token prompt, 33 tokens: KL 0.00007 against f32 K, top tokens 33 / 33 |
| 11-11 | **Tried, dropped: Gemma prompt attention with the softmax once** (attn_fa_gh `-DFA_SMX`: split over the sub-groups, the probabilities in local memory, P.V without a check per key) | 12B 8K prompt 129.6 / 127.5 tok/s; 26B 232.6 / 238.5 | 126.1 / 127.3; 26B 165.1 / 209.9 (a second local array: 12B 102.7 / 101.5) | bit-identical (12B, E4B, 26B, 2,428 tokens + 16 steps); no gain: the scores' loop over the keys bounds it |
| 11-11 | **The 140T's H8 GEMM with coalesced loads and a wider tile, opt-in** (`ARC_GEMM_XW=1` on an 8-lane GPU, `zero/kernels/gemm_xw8.cl`, QUEUE 33.4b) | ocloc arl-h, gemm_x8 as the 140T preset runs it (32 x 8, 128 registers): 110 instructions and 13.3 sends per DPAS; the 140T's 27B prompt 221-231 tok/s | 16 x 16 at 128 registers: 90 and 6.3, no spills (32 x 32 at 256: 75 and 4.6); the speed: a 140T to measure (`bench\xw_sweep.ps1`) | bit-identical: the 27B with the preset emulated (`ARC_XMX_TRY=2 ARC_140T=1`) against gemm_x8 at four shapes, the 4B with H8 against gemm.cl |
| 11-11 | **The FFN gate + up GEMVs of one token in one launch, opt-in** (`ARC_GEMV_GU=1`, decode.cl `-DGU2`, QUEUE 33.5): 2F rows in one launch instead of two of F | laptop, 256-token coding answer, 3 runs alternated: 27B 4.88 / 4.76 / 4.83 tok/s; 4B 19.28 / 19.10 / 19.61 | 27B 4.75 / 4.63 / 4.56 (about 3 % slower); 4B 19.58 / 19.76 / 19.46 (noise): off by default; a B60 (57 % of its bandwidth, 837 launches a token) to measure (`decode_try.ps1` row `GEMV_GU=1`) | every step's logits identical bit for bit (48 steps: 4B, 9B, 27B); the default path unchanged |
| 11-11 | **The H8 prompt GEMMs with wider XMX tiles, opt-in** (`ARC_GEMM_XW=1`, `zero/kernels/gemm_xw.cl`, QUEUE 33.4): 32 tokens x 64 columns per sub-group instead of 16 / 32 x 16 | laptop: no XMX, so no speed meaning (DPAS emulated: 4B prompt 678 tok/s with H8 through gemm.cl, 285-524 emulated); the B60's 27B 4K prompt 1,018-1,024 tok/s, FFN GEMMs ~33 of ~197 TOPS | the speed: a B60 to measure (`bench\xw_sweep.ps1`) | the start-up check bit for bit at 32 x 64, 32 x 32, 16 x 64, 16 x 16 (emulated); the 4B's logits with gemm_xw identical to gemm.cl's H8 at all four; the default path and H8 bit-identical to the build before (4B, 1,315 tokens, SHA 63D29233...) |
| 11-10 | **The row kernels spread (`ARC_WIDE_ROWS`) and the small GEMV work-groups (`ARC_GEMV_SMALL_WG`) measured on a Pro B60** by its owner (package 97d225b, `decode_try.ps1`, 27B IQ3_S, 256 tokens, best of 2; issue #4) | both off: 23.18 tok/s; WIDE_ROWS=0: 23.19; profile (package 2c132a9): swiglu_quant 31.44 ms, rmsnorm_quant 28.97, gated_norm_quant 7.74, attn_gate_quant 2.52, gemm_ab 13.35 per 32 steps | **23.72 tok/s** (+2.3 %); SMALL_WG=0: 23.71 (no gain from it); swiglu_quant **8.81** (-72 %), rmsnorm_quant 25.13, gated_norm_quant 5.13, attn_gate_quant 1.60, gemm_ab 12.72 | same tokens as plain in every row (checked by the script) |
| 11-10 | **Row kernels spread over work-groups for 1-8 token passes** (`ARC_WIDE_ROWS`, every GPU: swiglu_quant on the Qwen / MoE paths, gated_norm_quant, attn_gate_quant one sub-group per superblock, rmsnorm_quant a work-group per 16 superblocks; `ARC_GEMV_SMALL_WG` on discrete cards: GEMVs of at most 512 sub-groups in work-groups of 64). This laptop, 27B IQ3_S, `--prof-gen` 32 steps and 64-token runs alternated | swiglu_quant 67.37 ms, gated_norm_quant 41.43, rmsnorm_quant 98.65, attn_gate_quant 7.81; step median 204.4 ms; 5.14 / 4.82 tok/s | **35.91**, **32.57**, 97.92, 7.40; step median 202.4 ms; 5.16 / 4.96 tok/s (~+1 %, within the spread). SMALL_WG forced here: 4.95 / 5.00 -> 4.98 / 5.14 (noise: stays off on iGPUs). The B60 (swiglu 15 us x 64, rmsnorm 7 us x 129 a token, gemm_ab at 14 % of its bandwidth) not measured yet: `decode_try.ps1` rows | logits bit-identical, Qwen3.5 4B plain and `--mtp`, old launches vs new vs SMALL_WG forced (SHA-256 FA2AA877... / 716DD3BF..., as before the change) |
| 11-10 | **Prompt attention on XMX on by default on discrete cards** (`ARC_ATTN_XMX`, QUEUE F33.2; iGPUs unchanged). Measured by the B60's owner, package bb8952f, `bench\f33_sweep.ps1`, best of 3 | 64K-token prompts: 4B 2,016.7, 9B 1,871.0, 27B 605.0, 35B-A3B 1,814.2 tok/s; 4K: 4,909.8 / 2,977.0 / 1,029.0 / 3,507.1 | 64K: **2,252.6 / 2,027.7 / 617.7 / 1,999.7** (+11.7 / +8.4 / +2.1 / +10.2 %); 4K: 4,970.0 / 3,000.0 / 1,031.0 / 3,543.3 | logits bit-identical to attn_q8 on all four (USAGE.md, 16 tokens); a start-time check against attn_q8 on random data keeps attn_q8 if they ever differ |
| 11-10 | **Qwen3.8 Flash Next MTP from its head file** (QUEUE F34, GitHub #7): `mtp-Qwen3.8-Flash-Next-Q4_0.gguf` (llama.cpp's form, from SC117's Swift repository) next to the model or `--mtp-model`; its 512 Q4_0 experts pinned on the GPU (1.41 GiB, taken from the expert cache); 3 drafts a step. Laptop, code prompt, 128 tokens, best of 2 | plain 6.65 tok/s (no MTP for this model) | **7.84 tok/s (+18 %)**, 96 % of the drafts accepted, 3.88 tokens a main-model pass; 1 / 2 / 5 drafts 7.02 / 7.57 / 7.06 (5: 81 % accepted, 4.92 a pass, but each verification pass reads every row's experts from the SSD) | Greedy text = plain on every run; the default path (no `--mtp`) bit-identical to the build before (Flash Next, 35B, 4B, `--dump-logits`, 16 tokens); serverz with DFlash2 + the head picked per step: MTP 25 / 30 accepted |
| 11-08 | **`ARC_BATCH=n` and `ARC_XALL=1`, both off by default, for the B60 to measure:** kernels recorded into command lists of up to n, each appended to the immediate list when full; MoE tokens without the per-layer expert-id read when every expert is cached. Laptop, `--bench-pp 128 --n 64`, off / 32 alternated, 3 rounds | 4B 20.07 / 20.35 / 20.30 tok/s; 35B 21.14 / 21.33 / 21.25 | `ARC_BATCH=32`: 4B 20.41 / 20.31 / 20.43 (same); 35B 20.05 / 20.37 / 20.09 (**-5 %**: on the laptop its cache holds 83-87 % of the experts, so each token waits on the host 43 times and the lists stay short; the 4B waits 3 times). `ARC_XALL=1`: no change on the laptop (never every expert cached) | Logits bit-identical with `ARC_BATCH` 8 / 32 / 256 (4B, 35B, 48 tokens), with MTP (4B) and over a 2,161-token prompt (4B, 35B); `ARC_XALL=1` + `ARC_BATCH=32` bit-identical (35B) |
| 11-08 | **Pro B60 defaults (measured by the owner, package d980970, `b60_sweep.ps1`):** H8 + `ARC_GEMM_CG=4` for Qwen dense models on discrete cards; `ARC_GEMV_PF=1` on discrete cards | 27B prompt 512 / 4K / 16K: 615 / 766 / 706 tok/s; generation 22.33 | **677 / 1,024 / 937**; H8 without the fused decode 919 at 4K; generation with the prefetch 23.08; 2 cards 1,292, 4 cards 1,624 (4K, H8); 35B `ARC_MOE_WY=4` +1.6 %, H8 -0.8 % (left off for MoE) | H8 KL against the plain path 0.00154 (max 0.064), perplexity 6.2847 -> 6.2851; GEMV prefetch bit-identical; the laptop's default logits bit-identical |
| 11-08 | **Arc 140T preset on by default** (XMX + H8 + TM 32 + CG 2 + 128 registers for chunks of 512+ tokens on weights decoded just in time; DP4a below; `ARC_140T=0` off). Measured by the 140T's owner, package 65e9e81, 27B, two runs | DP4a: 512 154 tok/s, 2K 180-181, 8K 184-186 | 512 154-159, **2K 221, 8K 230-232**; without the fused H8 decode 123 / 201 / 226 | KL against DP4a 0.00154 (max 0.064); laptop with DPAS emulated: short prompt bit-identical to the default, all-H8 chunks bit-identical to H8, mixed chunks the same greedy text |
| 11-08 | **Arc 140T, `bench\igpu_grf_sweep.ps1` (package 4aae0c5, before the fused H8 decode; measured by the owner, two runs):** 27B IQ3_S, 2K prompt | DP4a default 173-182 tok/s; no DP4a setting gains (split-K 34: 182-183) | **XMX + 128 registers + H8 + `ARC_GEMM_TM=32` + `ARC_GEMM_CG=2`: 200.5-200.6 (+10 %)**; random signs 197; XMX + 128 registers + CG 4 without H8 183 (= DP4a); DP4a + H8 161-162; per-256 H8 94; f16 XMX at best 74.7 (128 registers), so no f16 on the 140T | KL against DP4a: XMX + H8 best 0.00154 (max 0.064, top token 98.0 %), perplexity 6.2847 -> 6.2851; XMX without H8 bit-identical; f16 0.00068 |
| 11-08 | H8: the weight rotation in the decode pass (`decode.cl h8r_decode`, `ARC_H8_FUSE=0` off). Laptop 125H, `ARC_H8=1 --bench-pp 2048 --chunk 1024 --prof`, best of 3 | 27B 101.5 tok/s; decode_w8 1,279 + h8_weights 3,290 ms | 27B **114.3 tok/s**; h8_decode 943 + the first decodes' two passes 623 ms; 4B (resident weights) unchanged 875 -> 878 | logits bit-identical, 27B and 4B (a ~6,000-token prompt in 1,024-token chunks, SHA-256) |
| 11-08 | **Pro B60, `b60_sweep.ps1` and `gemm_sweep.ps1` (package 4aae0c5, measured by the owner):** 27B IQ3_S and 35B-A3B UD-IQ4_XS, best of 3 passes | 27B default 770 tok/s (4K), 710 (16K), 619 (512); H8 924 / 892 / 493; 35B 16K 3,172 | 27B: no setting 3 % past the default (CG 4 780, split-K off 781); **H8 + `ARC_GEMM_CG=4` 966 (4K) / 930 (16K)**, but 500 at 512 tokens, below the default; 256 registers 514 / 788 (worse). 35B: `ARC_MOE_WY=4` 3,221 (+1.5 %; 2 and 8 alike), `ARC_MOE_CG` and H8 no gain, f16 XMX no change, chunk 8192 best | H8 KL against the default 0.00136 (max 0.024, top token 97.8 %), perplexity 6.2865 -> 6.2951, CG 4 the same numbers; MoE shapes bit-identical |
| 11-08 | f16 XMX at 8 lanes for the 140T, opt-in (`ARC_X16=1`, `gemm_x16.cl -DX16_SG8`). Laptop 125H with DPAS emulated (no speed meaning), 4 perplexity chunks of USAGE.md | DP4a: 4B perplexity 12.8829, 27B 6.2847 | f16: 4B 12.8971, 27B 6.2797; speed: the 140T to measure | KL against DP4a: 4B 0.00087 (max 0.048, top token 98.5 %), 27B 0.00069 (max 0.018, 98.6 %); start-time check largest error 2.9e-4; ocloc `arl-h`: real DPAS, no spills |
| 11-07 | **Arc 140T, `bench\igpu_sweep.ps1` (package 6b8fb75, measured by the owner, two runs):** the 8-lane XMX variants against DP4a, 27B IQ3_S | DP4a: 2K prompt 172-183 tok/s; 512 / 2K / 8K 153-154 / 182 / 185; generation 5.9-6.0 tok/s | XMX 108-114; best variant 128 registers 162-168 (512 / 2K / 8K: 142 / 167-168 / 168), then 32 tokens per sub-group 156-162; `ARC_X8_W` 107 (no help), with 128 registers 88; CG / WGY / RG / H8 101-120. Generation: every GEMV switch within noise in the second run (5.89-6.09 tok/s, median step 163-169 ms). **DP4a stays the default** | logits bit-identical (the start-time check passed for every variant) |
| 11-07 | 8-lane XMX GEMM variants for the 140T, opt-in: `ARC_X8_W=1` (both column halves in one sub-group), `ARC_GEMM_GRF=128` on 8-lane GPUs; `bench\igpu_sweep.ps1`. Defaults unchanged | ocloc `arl-h` per DPAS: 152 instructions, 16.6 memory messages | X8W: 126 instructions, 11.9 memory messages, no spills; speed: the 140T to measure | 125H, DP4a in place of DPAS: logits bit-identical (4B, 27B; X8W, + 32 tokens, + 128 registers; X8W + H8 = H8); a wrong kernel refused |
| 11-07 | iGPUs with 16-lane XMX (Lunar / Panther Lake): a start-time speed check on a 512 x 17,408 x 5,120 GEMM, XMX kept only if 3 % faster, DP4a timed with the iGPU's own settings; discrete cards and the 125H unchanged. Laptop 125H, test mode only (`ARC_XMX_TRY=2 ARC_XMX_SPEED=1`, DP4a in the XMX slot) | (no check: XMX taken whenever the bit-for-bit check passed) | DP4a 10.0-10.3 ms, the stand-in 15.6-15.7 ms: DP4a kept; DP4a with the discrete settings would have timed 47 ms | 4B greedy text the same with and without the check |
| 11-07 | **Arc 140T (Arrow Lake H, issue #5, measured by the owner), package 911b6fa:** `gemm_x8.cl` on real DPAS, then XMX turned off again on 8-lane GPUs (`ARC_XMX_FORCE=1` to take it). 27B IQ3_S, `--bench-pp 2048 --n 16 --prof`, two runs each | DP4a (`ARC_NO_XMX=1`): 178-182 tok/s, gate / up / down 2.25-2.30 s each | XMX (picked by the start-time speed check): 113-120 tok/s, gate / up / down 3.54-3.70 s; with H8 106-112. Now the default is DP4a again, as in the left column | logits of a short prompt bit-identical with and without XMX (`fc`), the same greedy text; generation 5.9-6.0 tok/s either way |
| 11-07 | MoE expert GEMM (`moe_gemm`, gemm.cl MOE_TILES): work-groups of several sub-groups, `ARC_MOE_CG` (column groups of a tile) x `ARC_MOE_WY` (tiles), default 1 x 1 unchanged. Laptop, 35B-A3B UD-IQ4_XS, `--bench-pp 4096 --n 4 --prof`, best of 3 passes, two runs each | 1 x 1: 745 / 760 tok/s (gate / up 1,051 / 1,059 ms, down 531 / 518 ms) | 2 x 2: 765 / 766; 4 x 4: 766 / 720; 1 x 8: 751 / 756 (gate / up 1,134 ms); 2 x 8: 759 / 754. All within the laptop's noise: default kept, the B60 to measure (gemm_sweep rows MOECG / MOEWY) | logits bit-identical for all five shapes (~6,000-token prompt in 2048-token chunks, `--dump-logits`, SHA-256); the start-time XMX check also runs a 2 x 2 shape |
| 11-07 | **Pro B60, commit 515f416 (measured by the owner):** the default with 2D loads and H8 per column and token. 27B, `--bench-pp 4096 --n 16 --prof`, three runs each | 2026-11-06: default 608 tok/s; per-256 H8 570; over 4 cards 1,232 (per-256 H8) | default **764**, H8 **918**; over 2 cards 1,097 (default); over 4 cards 1,501 (default), **1,570** (H8) | 2D loads: logits bit-identical on a short prompt (`fc`); H8: KL against the default path 0.00144, max 0.027, perplexity 6.6371 -> 6.6501 |
| 11-07 | **H8 (opt-in): activations rotated from f32, no random signs** (Qwen models; `ARC_H8_INT=1`, `ARC_H8_D=1`; [xe2-tuning.md](xe2-tuning.md) section 8). Laptop iGPU, 27B, `--bench-pp 4096`, alternated with the default; KL against f32, 480 tokens | from int8 with signs: 121.2-122.5 tok/s; KL 27B 0.00141, 4B 0.00274 | **115.8-117.2 tok/s** (+285 MB), **KL 27B 0.00113, 4B 0.00195**; the default 138-142 tok/s, KL 0.00054, 0.00100 | the default path's logits bit-identical (4B, 27B); `ARC_TP_SIM` 2 / 4 shards: 27B greedy text as one GPU; not yet run on an XMX GPU |
| 11-06 | **H8 (opt-in, `ARC_H8=1`): one scale per column and per token, the rotation in registers, random signs** (gemm.cl QTYPE 111, h8.cl `h8r_*`; [xe2-tuning.md](xe2-tuning.md) section 8). Laptop iGPU, 27B, `--bench-pp 4096 --n 16 --prof`, best of 3, alternated | H8 111.9 tok/s, rotations 6.64 s; KL against the default path 27B 0.00100, 4B 0.00403 (max 2.41) | **H8 121.2-122.5 tok/s**, rotations 4.3 s; KL 27B 0.00148, 4B 0.00243 (max 0.072). The default stays faster: 139.9-140.3 | the default path's logits bit-identical (4B, 27B); `ARC_TP_SIM` 2 / 4 shards work; not yet run on an XMX GPU |
| 11-06 | **Pro B60: 2D block loads with a prefetch for the XMX prompt GEMM, on by default on discrete cards** (`gemm.cl -DX2D -DX2D_PF`; `ARC_GEMM_2D=0` off; [xe2-tuning.md](xe2-tuning.md) section 8). The owner's B60, 27B IQ3_S, `--bench-pp 4096 --n 16 --prof`, three runs each, switched by hand before the default changed | 607-609 tok/s | 752-753 with 2D; **762-764** with the prefetch (+25 %) | start-time check against DP4a bit for bit (random data) passes; **logits on a real model on a B60 not yet compared, and not yet run over several GPUs**; laptop iGPU (not on these kernels): 4B logits bit-identical |
| 11-04 | **Codebook GEMVs (IQ1 / IQ2 / IQ3_XXS) 4 rows per sub-group** where other types take 2 (one generated token; `Engine::gemv_v_rows`, `ARC_GV4=0` off). `runz --bench-pp 128 --n 64`, ms per generated token, 4 alternated runs | 27B 181.8 / 182.0 (best / median); 35B 46.4 / 46.5 | **27B 179.2 / 179.25** (-1.4 %, every run faster); 35B 46.5 / 46.5 (no such matrices); bench/gemv_bench 27B IQ2_XS gate 62.9 -> 69.1 GB/s | logits bit-identical (27B, 35B, Flash Next, 4B; MTP on 27B and 4B) |
| 11-04 | **DeltaNet: two launches fewer per layer** (`gdn_conv -DCONV_UPD` stores the conv history for one token, `gdn_recur -DFUSE_GATES` computes the gates; not in verification passes; `ARC_GDN_FUSE=0` off). `runz --bench-pp 128 --n 64`, median ms per generated token, alternated runs | 4B 48.8 (4 runs), 27B 200.3 (3 runs); launches per 4B token 474 | 4B 48.7, 27B 198.0 (noise: the iGPU's time per token is the kernels', the gaps between launches hidden); 4B 426 launches a token | logits bit-identical (4B, 9B, 27B, 35B a short and a 2.5K-token prompt, Flash Next short, MTP on 4B and 27B, ARC_TP_SIM 2 / 4 shards on 4B and 27B) |
| 11-03 | **Kernel arguments not set again when unchanged** (`clSetKernelArg`, zero/clrt.h; `ARC_ARG_CACHE=0` off). `ARC_LAUNCH_STATS=1 runz --bench-pp 128 --n 64`, host time per generated token, best of two | setting arguments 4B 0.82, 27B 1.02, 35B 0.67, E4B 0.79 ms | **0.65, 0.92, 0.65, 0.66 ms**; appending unchanged (2.3-2.8 ms 27B, noise); the GPU's time per token unchanged (the host's share is hidden behind it on the iGPU; it matters where the host waits, as between a split model's sums) | logits bit-identical |
| 11-03 | **Files split: ops.cl in 6 parts, decode.cl in 2, engine.h in 8, server.cpp's file tools** (code moved; a kernel builds from its part and the ones before it) | one ops.cl (3,516 lines) compiled in full for every build of any of its kernels | each build compiles its part and the parts before it (a norm: 494 lines); the kernel cache rebuilt once | logits bit-identical against dfb79fa on 4B, 9B, 27B, 35B, E4B, 12B, 26B, Qwen3-ASR 1.7B (a short prompt with 8 generated tokens and a 3K-token prompt each) and Flash Next; Whisper encoder output, first-window logits and a 90 s transcript identical |
| 10-31 | **Gemma 4: a tool call rendered without its reasoning, ring snapshots** (`tools/server_chat.h` gemma_history; `zero/engine.h` Snap::ring, `tools/server.cpp` prepare_prefix). Web UI, Gemma 4 E4B, "Ringkas file README.md" (read_file: 20K tokens), then "Model apa saja yang didukung?" | follow-up: 2,234 of 22K prompt tokens from the cache, 38.4 s | **21,846 of 22,092 from the cache, 0.8 s** | `runz --ring-snap-test` on E4B: a snapshot restored after 6,000 more tokens, the next 600 tokens' logits bit-identical to a fresh run (snapshot 13.7 ms, restore 6.4 ms); the web UI's answers not compared word for word (a model sampling) |
| 10-31 | **The web UI's tool texts said once** (system texts and tool descriptions; every rule kept). Prompt tokens of a one-word chat on Qwen3.5 4B, minus the chat itself | every tool on 2,870, Files 2,132, Terminal 805; the answer after 8 tool rounds: the tools left out, the whole chat processed again | **2,680, 1,995, 752**; that answer with `tool_choice: "none"`: the same 2,680-token prompt, the cache kept | the web UI: list_files -> read_file (whole) -> a 5-point summary of README.md; `tool_choice: "none"` after a tool round: 3 of 3 answers in words, no call |
| 10-31 | **Qwen tool calls with a number: no token refused after it** (`tools/tool_constraint.h`). A value closed by `</parameter>` is checked as one that has ended; jcon took a final `12` as a number that may go on, so every token after an integer's `</parameter`, to the call's end, was refused, each one a scan of the whole vocabulary before the unconstrained fallback. Web UI, Qwen3.5 4B, "read section 12 and section 31 of the .md", same prompt both times | tool-call answers 13.5 / 10.5 tok/s, 7 of 56 tokens "corrected" per call (two rounds: one call each) | **18.1 tok/s, 0 corrected** (both calls in one round) | the calls the same text: the fallback had sampled the model's own first choice; `test_api_compat` +2 checks (an integer parameter then the call's end, `1.5` refused) |
| 10-31 | **Float (BF16) models: their matrices stacked as quantized ones are**: DeltaNet qkv + z + alpha / beta, FFN gate + up, gated attention q + k + v (one GEMV each instead of 2-3; Xiaomi-OCR-0, Qwen3.5 0.8B: 9 launches per layer fewer). Before / after measured alternately, twice (`ARC_NO_QZ_FLT=1 ARC_NO_GU_FLT=1 ARC_NO_QKV_FLT=1` = before) | Xiaomi-OCR-0: generation 69.3 / 69.2 tok/s, pp2048 4,840 / 4,921 | **73.1 / 73.3 tok/s, 4,942 / 5,007** | logits bit-identical (48 tokens); KL vs f32 (300 positions) 0.00153 both; 4B greedy unchanged (quantized models take none of these paths). Tried and left out: the output head as Q4_0 (86 tok/s, KL 0.048), other GEMV rows per sub-group (1-8: slower), other vision-attention work-groups (no change: the image encoder stays at ~1.44 s for a 2,000-token page) |
| 10-31 | **Multi-GPU groundwork: the runtime's state per GPU; `runz --gpus N` (tensor parallel, dense Qwen)** (docs/multi-gpu.md) | one GPU: 4B 2,280-token prompt + 32 tokens, 27B 552 + 16 | one GPU **unchanged** (speed within noise: 4B 918 tok/s prompt, 27B 4.5 tok/s); split speed not measured (one GPU here) | one GPU: logits bit-identical (4B, 27B). Split on one GPU (`ARC_TP_SIM=1`): greedy text identical; KL vs f32 reference (4B, 200 positions) 1 / 2 / 4 shards 0.00113 / 0.00096 / 0.00109 |
| 10-31 | **Qwen3-ASR: the audio encoder's weights and kernels loaded when the server starts** (they loaded on the first clip) | the first transcript after a start, 60 s of a voice message: encoder 4.1 s (later ones 0.5 s) | **0.49 s** from the first one; the server's start ~3.6 s longer (13 s with Qwen3-ASR alone) | the same encoder, nothing else changed |
| 10-30 | **Gemma 4 12B: short prompts in passes of 8 rows too, up to 32 tokens** (two-pass matmuls: each pass costs more than the 27B's, so the limit is lower; Qwen 9B keeps its weights resident, unaffected) | 12B server (new tokens per request, including the turn header): 16 / 22 / 27 / 32 / 45 1.1 / 1.2 / 1.2 / 1.25 / 1.25 s; with the 27B's limit of 40, 45 tokens took 1.4 s | **0.6 / 0.7 / 0.9 / 1.1 / 1.2 s** | 3 greedy replies byte-identical before / after; 9B prompt times and replies identical |
| 10-30 | **Short prompts of just-in-time models in passes of 8 rows** (zero/engine.h `forward`: up to 40 new tokens, e.g. a tool result's tail and the assistant header, go through the generation's multi-row GEMVs instead of a chunk that decodes every matrix first; DFlash2's capture writes each pass at its rows of the chunk's accumulator) | 27B-AP IQ4_XS (server, tool-call turns): 10 / 26 / 40 / 49 new tokens 2.0 / 2.0 / 2.1 / 2.15 s; a tool turn's prompt 2.3 s | **0.65 / 1.4 / 1.7 s** (49: unchanged path); **a tool turn's prompt 1.3-1.4 s**, the whole turn 5.5 -> 4.5 s | the same tool calls and token counts over 4 tool turns; DFlash2 acceptance as before (45/53, 45/46); those rows now take the generation path, whose KL is the model's (27B 0.0003-0.0004) |
| 10-30 | **Whisper: one f32 buffer for every decoder layer's cross keys / values** before they are packed to f16 (zero/whisper_engine.h `ckv_buf_`) | large-v3 4.39 GiB of GPU memory | **3.94 GiB** (NPU mode 3.28) | first-window logits greedy / beam 5 and a 2:43 recording's beam-5 JSON / SRT / TXT byte-identical |
| 10-30 | **Qwen3-ASR's encoder on two int8 passes** (the blocks and the projector: Q8_0 weights, which are the mmproj's own Q8_0 blocks again; the convolutions stay f16; `ARC_ASR_Q2=0`: all f16) and **one Qwen3-ASR slot by default** (`--asr-slots` / `arc-server -AsrSlots` 1-4) | encoder f16: 60 s of a recording 767 ms, 0.059 % from the f32 encoder; Qwen3-ASR alone in the server 5.37 GiB (4 slots), the 35B's expert cache 40 % | **503 ms (-34 %), 0.037 %; 3.15 GiB, the expert cache 55 %**; 240 s of audio 1.87-1.91 s. Tile sizes checked: GEMM rows 8 instead of 16 +7 % (int8) / +36 % (f16), kept 16; no spills (driver and ocloc) | the f32 text model fed the f32 / f16 / int8 encoder rows (tools/ref_forward REF_EMB), 167 transcript positions: KL max 0.000003 (f16) / 0.000002 (int8), top token 100 %; the same transcript through the server; one slot decodes a clip over 4 minutes part after part (the 14-minute file 80 -> 129 s, as measured on 10-29) |
| 10-29 | **Qwen3-ASR: up to 4 parts of a long clip decoded together** (a slot each, `q3asr::transcribe_ranges`; `Engine::forward_batch` over the float-attention slots; 2-4-row Q8_0 GEMVs in two-pass mode through `gemv_mt_v -DQ2F`, one read of the weights for both passes; server `--asr-slots`, default up to 4 within 15 % of the GPU share) and **Gemma 4 E4B transcripts: up to `--slots` parts at once** | batched step (`runz --bench-batch 4`, ctx 6144) 2 / 3 / 4 rows 64.7 / 68.1 / 72.8 ms (one row 38.5); 20:49 file (the 14-minute file + its first 400 s, 6 parts of <= 240 s, `asr_testz --max-part 240 --ctx 6144`) 194.9 s, decoding 158.8 s; the 14-minute file 128.8 s (decoding 105.0); server 256 s (decoding 208.7); E4B 6:10 clip (4 parts) 51 s | **32.5 / 35.9 / 39.6 ms (one 31.0); 136.2 s (-30 %), decoding 98.7 s; 80.3 s (decoding 55.4, -47 %); server 169 s (decoding 127.4); E4B with `--slots 4` 30 s**; +1.97 GiB GPU for 3 more slots (server speech 7.79 -> 9.76 GiB) | every part's text and token count identical to one part at a time (the 20:49 file two runs each way, the 14-minute file one with 4 slots, two without); the server's JSON byte-identical with `--asr-slots 1` and 4, the E4B transcript identical with `--slots 1` and 4; `runz --slots-check` bit-identical |
| 10-29 | **Image prompts in one pass** (Qwen images, causal: `Engine::set_media`, the image rows inside the token chunks with every row's M-RoPE position; models without an MTP block or DFlash2 drafter, so Flash Next; `ARC_MEDIA_PASSES=1`: the old way) | the text runs and each image as their own passes (Flash Next reads its streamed experts in each): prompt 16.5 / 19.4 / 20.3 / 14.5 s for 296 / 798 / 798 / 290 tokens | **12.6 / 17.8 / 18.0 / 12.1 s** (-8 to -24 %; time to the first token 22.6 -> 18.3, 21.3 -> 19.7, 23.6 -> 20.6, 15.1 -> 12.7 s) | the answers the same (two word for word, two worded slightly differently: short text runs now go through the chunk's int8 activations as any prompt's); text-only prompts unchanged |
| 10-29 | **Flash Next encoder options measured again** after the image fix (5 images, 32 teacher-forced tokens, against its f16 encoder) | f16: 1.76-1.79 s for 768 tokens (GEMM 70 %), 0.57 s for 260 | int8 two passes (`ARC_VIT_Q2=1`) 1.28-1.37 / 0.41 s (-26 to -28 %) at KL 0.0040-0.0098 (max 0.053, 31 / 32); tiles of 8 keys no faster at KL 0.0059-0.0226; tile and work-group sizes (VTM 8 / 32, VWGY 4 / 16, VCG 2 / 4, ARSG 2 / 8) all slower or the same | **kept f16 and its defaults**: the lowest KL (Flash Next's text alone is at 0.0143) |
| 10-29 | **Flash Next images: rows laid out as its residual streams** (`Engine::forward_embd`: each image row as the hc_n copies a token's embedding has, its PLE n-gram rows of `<|image_pad|>` = `ple.image_token_id`) | image rows of n_embd written as one stream (four image rows in one row's streams), the PLE block on the last text chunk's rows: a 640x400 test picture (red circle, blue square, "PROFIL RISIKO 2026") read as "PFILIKO 2013" | **"PROFIL RISIKO 2026"**, the shapes, colours, white background and layout right (the 35B with the same picture: the same text) | text-only prompts unchanged (the token path is untouched); no f32 reference with images for Flash Next yet (ref_forward has no M-RoPE image rows) |
| 10-28 | **Qwen3-ASR: f16 K rows in its float attention** (ops.cl -DK_F16 for Qwen3 only; `ARC_Q3_KF32=1`: f32) | f32 K: attention 503-523 ms per 64 tokens at 2048 of context, generation 26.8 tok/s (best of 3); recordings' text 19.07 / 15.45 s; KV cache 6 bytes a dim | **455-463 ms (-10 %), 27.9 tok/s (+4 %); 18.67 / 14.99 s (-2 / -3 %); 4 bytes a dim (server -0.32 GiB)** | KL < 0.00001 (max 0.00004) prompt and token-by-token paths, top token 71 / 72 as the f32 reference's own f16-K simulation (a near tie); both transcripts identical; Qwen3.5 4B, Gemma 4 E4B and 12B bit-identical to main |
| 10-28 | **Qwen3-ASR: q / k / v and gate / up each one stacked matrix** (their Q8_0 rows copied as they are into one weight: one GEMV / GEMM instead of three / two) | one token at 2048 of context: q + k + v 0.166 ms a layer, gate + up 0.437; generation 23.8 tok/s; the 2:34 recording's 507 tokens 20.27 / 19.82 / 19.81 s | **0.139, 0.414; 25.1 tok/s; 19.37 / 19.80 / 19.50 s (-2 %)**; 2048-token prompt 919 -> 937 tok/s | logits bit-identical (prompt and generation), the same transcript, KL < 0.00001; Qwen3.5 4B and Gemma 4 E4B bit-identical to main. Rows per sub-group 1 / 2 / 4 / 8 for every Qwen3-ASR matrix: within 1 %, unchanged |
| 10-28 | **Qwen3-ASR: the GEMM form of the weights just in time** (512-token chunks, not kept next to the raw Q8_0 rows) | 5.09 GiB GPU (server with Whisper 6.68); 2048-token prompt 938 tok/s, generation 25.9; 2:34 recording 23.2 s | **3.72 GiB (server 5.31)**; 927 tok/s, 25.5; 23.2 s (best of two each) | KL < 0.00001 both ways, the same transcript |
| 10-28 | **Qwen3-ASR 1.7B** (new: Qwen3 dense text path with float attention and two-pass matmuls, the qwen3a encoder on the GPU, `--asr`; [qwen3-asr.md](qwen3-asr.md)) | the user's 2:34 noisy id / en recording: Whisper turbo 10.3 s (lost two sentences, Japanese / "Terima kasih" over the quiet end), large-v3 39.5 s (Thai over it), Gemma 4 E4B 50 s (sentences added, an invented paragraph at the end) | **23-30 s; every utterance there, English kept, 3 invented words over the quiet end** | text model KL < 0.00001 vs f32 (int8 attention: 0.236); encoder relative error 0.078 %, cosine >= 0.999992 vs f32; one pass 0.0064 / 0.0093 (`ARC_Q3_Q2=0`, prompt 1,376 vs 901 tok/s, generation 24.5 vs 22.2) |
| 10-28 | **Whisper live (W6)**: the partial text of the utterance being said; the queue's windows waiting while live utterances are queued (`EngineTurn`) | live text only at an utterance's end (cut at 0.6 s or 25 s): 2.2 s median, 16.5 s p90 after it; with a file transcribing at the same time 6.8 s median behind the audio | **2.0 s median, 3.3 s p90 behind the audio; 2.5 / 3.8 s while the queue transcribes a file (beam 5)** | two tracks at 48 kHz sent in real time; the queue's file finished after the live part instead of during it |
| 10-28 | **Whisper W3 / W4**: the format read again when the decoder changes it, samples placed by their times (an MP4 track's start delay from its edit list), Ogg Opus repacked for Media Foundation, files decoded as they are read; subtitle lines laid out before a cue takes a word, VTT word times inside their cue | MKV with 16-kHz AAC: 15 s of garbage; audio starting 2 s into a video: words 2 s early; Ogg Opus: not read; 14 of 136 SRT cues of the 14-minute file with a line past 42 characters; one VTT word time at its cue's start | **all read, the late track at +2.00 s; every line within 42 characters; Chrome's WebVTT parser and Remotion's `parseSrt` take every cue** | every file read before gives a bit-identical transcript (MP4, MOV, WebM, MKV Opus, AVI MP3 / PCM, M4A, MP3, the 14-minute WAV); the streamed resampler bit-identical to the one-piece one (`tests/test_audio.cpp`) |
| 10-28 | **Whisper W2**: a glossary (`--terms`) before every window; `--lang id,en`: each utterance's language (pauses, the encoder on the utterance alone), each run decoded alone in its language; the previous text as prompt off by default | 14-minute file 14 / 24 hard terms greedy, 16 / 24 beam 5; mixed test file (Indonesian pieces + English sentences) 45.7 % / 43.5 % words wrong (Indonesian / English, beam 5, auto); with the previous text the 14-minute file 23.4 % different from faster-whisper | **21 / 24 terms with a glossary (faster-whisper with the same hotwords: 21); mixed file 18.5 % / 6.9 % with `id,en` (faster-whisper multilingual 61.6 % / 19.1 %); 9.1 % without the previous text** | `id,en` ~3x slower (14-minute file 71.9 s greedy) and the same transcript on that Indonesian file; `--lang id` and `auto` identical to W1; a bare glossary list makes the text formal (17.2 % vs 13.2 % for the terms inside a casual sentence) |
| 10-28 | **Whisper W1**: cross-attention rows per work-group as the pass has (up to 5), LayerNorm / residual / GELU fused with the quantization, the word timestamps' host work on every core, the decoder's 1-8-row passes through the engine's Q8_0 GEMVs | 14-minute file greedy 30.8 s, beam 5 38.2 s | **greedy 25.1 s (33.8x realtime), beam 5 32.2 s** | decoder logits KL vs the f32 reference 0.00040 (was 0.00039), top tokens 64 / 64; word differences vs faster-whisper beam 5 9.1 % greedy (was 11.7 % in the table), 13.3 % beam 5 (13.6 %); the fusion and the parallel host work transcript-identical |
| 10-27 | **Activation quantization kernels with vector loads** (swiglu_quant, rmsnorm_quant, gated_norm_quant, attn_gate_quant: the row flags tested once instead of per element, 16 floats per lane as one load; from the ocloc audit) | per 64 decode tokens: swiglu_quant 35B 71.4-71.9 ms, 9B 90.5; 27B 11.6K prompt rmsnorm_quant 968 ms | **35B 22.9-23.0 ms, 9B 40.9-47.8; 27B rmsnorm_quant 636 ms** (gated_norm -8 to -13 %) | `--dump-logits` bit-identical on 9B, 27B, 35B, Flash Next, Gemma 4 E4B (prompt and generation) |
| 10-27 | **Prompt attention QK with two integer sums per head** (attn_q8, HS <= 3: the 27B; from the ocloc audit: one DP4a chain per head made most DP4a wait on the one before) | 27B, 11,598-token prompt: attention 5.09-5.14 s | **4.52-4.72 s (-9 %)** | `--dump-logits` bit-identical (integer sums are exact); 35B (HS 4) and 9B no faster: HS >= 4 unchanged |
| 10-27 | **moe_rg scale multiply in float** (prompt MoE chunks of 320-1279 tokens, types with 32-bit block sums: the 35B's IQ3_S gate / up; from the ocloc audit) | 35B, 11,598-token prompt, 1024-token chunks: 523-525 tok/s, moe_gateup 7.58-7.62 s | **532-537 tok/s (+2 %), moe_gateup 7.25-7.30 s** | `--dump-logits` bit-identical (the int product is exact and both forms round it once); moe_down (IQ4_XS) unchanged |
| 10-27 | **Batched decoding for Flash Next** (`--slots`: two or more conversations' next tokens in one pass; PLE token ids, conv and history and the QSA blocks per slot) | two slots took turns: the same tok/s as one | `runz --bench-batch` (experts cached, the same tokens every step): **2 slots 1.43x, 3 1.57x, 4 1.75x** together. Server, two chats of 250 new tokens each (IQ4_XS): **5.8-6.4 tok/s together vs 5.5-6.3 for one (1.03-1.06x)**: each chat's expert misses are its own, read from the SSD one after the other | `runz --slots-check`: alone, interleaved, batched bit-identical (18-token and 5,799-token prompts, QSA selecting blocks); no drafter only (DFlash2: turns as before) |
| 10-27 | **MoE tiles for 2-8 rows: the 35B's MTP verification** (5 drafts = 6 rows: TM 8, 4 rows per sub-group in the down projection, which spills 768-832 B and is still the fastest) | 26.76-26.91 tok/s (TM 16, 256 tokens, 3 runs each) | **27.78-27.84 tok/s (+3.5 %)** | `--dump-logits` of the whole run bit-identical, the same drafts accepted (180 / 280); GROWS 2 at TM 8 (no spill) slower: 5 / 6 slots moe_down 18.4 / 20.2 vs 16.8 / 18.1 ms |
| 10-27 | **MoE tiles for 2-8 rows** (batched steps, verification passes): tiles of 2 / 4 / 8 slots instead of 16, the down projection 4 rows per sub-group as single tokens | Flash Next 2 slots: gate / up 34.8 ms, down 27.5 ms per step; 35B 2 / 3 / 4 slots 1.33x / 1.70x / 1.99x | **29.1 ms, 20.7 ms; 35B 1.44x / 1.86x / 2.19x** (73.2 -> 67.1 ms per 2-slot step) | bit-identical (`--slots-check` on Flash Next and the 35B); `ARC_MOE_TM_SMALL=0`, `ARC_MOE_GR_DN_S=1`: as before |
| 10-27 | **Qwen vision encoder on two int8 passes** (dense models: Qwen3.5 4B / 9B, Qwen3.8 27B): the matrix products on the engine's int8 GEMM, Q8_0 weights, activations plus their rounding residual (as the Gemma 4 encoder's), this encoder's own buffers | 768-token image: 27B 1.76-1.84 s, 9B 1.77-1.82, 4B 1.24-1.32; a 266-token photo 27B 571 ms | **27B 1.26-1.35 s, 9B 1.28-1.30, 4B 0.96-0.97; photo 450 ms** (-22 to -30 %) | the model's KL against the f16 encoder, 32 teacher-forced tokens, 5 images (shapes, bar chart, small text, 2 photos): 27B 0.0008-0.0016, 9B 0.0006-0.0024, 4B 0.0004-0.0018, 31-32 / 32. The 35B (MoE) 0.003-0.011, 30-31 / 32: it turns int8 on any single matrix kind into as much KL as on all of them; it and Flash Next keep f16 (`ARC_VIT_Q2=1`: int8 anyway, 1.81 -> 1.29 s). 35B default bit-identical to before |
| 10-27 | **NPU on the MoE models measured** (`--npu force`, 4K prompt, best of two; no code change) | 35B 743 tok/s, Flash Next IQ4_XS 188 | 35B **683-721 (-3 to -8 %)**, Flash Next **181-191 (noise)** | the GPU waits for the NPU 2.8 s of 5.5 (35B) and 4.4-5.7 s of 22 (Flash Next); Flash Next's attn_qkv share 0.08 / 0.14 / 0.20: still 2.3 / 3.7 / 5.3 s of waiting (~11 ms fixed per NPU run): a split matrix overlaps only with the GPU's own part of it. `--npu on` stays off for both |
| 10-26 | **Audio resampling once per phase** (`src/audio.h`): the windowed-sinc weights are computed per phase of the rate ratio instead of a sin and two cos per tap and output sample (MP3 / M4A / video audio at 44.1 / 48 kHz, chat audio and Whisper) | 14-minute 48-kHz MP3 decoded to 16 kHz in 21.4 s (Whisper beam-1 transcription of the WAV: 31.8 s) | **1.6 s** (13x; Media Foundation's own MP3 / AAC decoding is ~1.5 s of it, resampling 43 ms) | bit-identical at 8, 11.025, 24, 32, 44.1, 48, 96 kHz; 22.05 kHz: one sample in 48,000 differs by 6e-8 |
| 10-25 | **The NPU on every model** (`--npu force`; `--npu on` where it pays off): Gemma 4 FFNs in f16 (`npu_gemma_ffn`), the Q8_0 GEMM form (Gemma QAT Q4_0, the 35B's attn_qkv), Flash Next's attn_qkv | Gemma 4 12B 4K prompt 125-129 tok/s | **135-144 tok/s (+10 %)**, KL 0.0027 | on by `--npu on` for the 27B and the 12B only; measured no gain: 4B, E4B, 35B (-5 %), Gemma 26B; Flash Next not measured (disk full); off: Qwen bit-identical to before |
| 10-25 | **NPU path without its weight copy** (branch npu-experiment, `ARC_NPU=1`): the NPU's weight rows are decoded per layer by the GPU from its W8 form into the shared block (`npu_w8rows`) instead of a resident copy | 27B-AP: 6.10 GiB of RAM outside the GPU budget, 4K prompt 160-162 tok/s | **0.37 GiB**, 159-163 tok/s | KL 0.00278 -> 0.0028; off bit-identical to main; on deterministic; MTP / DFlash2 = plain bitwise |
| 10-25 | **NPU next to the GPU for prompts** (branch npu-experiment, `ARC_NPU=1`, off by default; [npu-experiment.md](npu-experiment.md)): in 4096-token chunks the Meteor Lake NPU computes 1/3 of ffn_gate / ffn_up in per-row int8 and 27.5 / 29 % of ffn_down / attn_qkv in f16, through Level Zero's graph extension, while the GPU computes the rest | 27B-AP 4,096-token prompt 132-140 tok/s, 11,240 tokens 134 | **150-162 tok/s (+15-20 %)**, **154.7 (+15.6 %)** | off: bit-identical to main (27B, 35B); on: bit-identical run to run, MTP / DFlash2 = plain decoding bitwise; KL vs f32 0.00066 -> 0.00278 (128 tokens); 4B / 9B / 35B (resident W8) no real gain: off for them |
| 10-25 | Flint support removed (the user): the `flint` architecture, its tokenizer, GLM tool calls, attention sinks, f32 V rows and sigmoid routing are gone from the engine, kernels, server and tests; the 10-24 Flint rows below are history | – | – | the other models' logits bit-identical before / after (runz --dump-logits: 4B, E4B, 12B, 26B, 35B, 27B; plain and with the drafters) |
| 10-24 | **Gemma 4 E2B / E4B images: the vision attention built for the right head size** (an earlier `#define HD 256` in ops.cl made it read 256-dim rows of 64-dim heads: wrong results and register spills) | E4B, 1,064-token image: 51.5 s, the model saw "a rainbow spectrum of colors" | **3.1 s**; embeddings 0.035 % from the f32 reference; "several geometric shapes of different colors set against a gradient background" | the f32 reference (tools/gemma4v_ref) |
| 10-24 | Qwen vision attention, head 72 (Qwen3.5 9B, Qwen3.8 27B, not Flash Next): tiles of 8 keys | 1,064-token image: 9B 794-858 / 604-608 ms, 27B 838 / 646-659 ms (shapes / texture) | 9B **778-783 / 585-593 ms**, 27B **780-815 / 609-620 ms** | KL against 4-key tiles 0.0003-0.0006, 31-32 / 32; Flash Next KL 0.015 with it: keeps 4; E4B and 4B no faster |
| 10-24 | Gemma 4 vision attention: K / V rows with one 8-wide block read (2 messages per row instead of 9); for head 72 (26B) tiles of 8 keys | 26B, 1,064-token image: attention 5.43 s, encoder 9.05 s | attention **3.81 s**, encoder **7.36 s** | block reads bit-identical (also Qwen 9B's head 72); 8-key tiles: the model's KL against an exact encoder 0.0009-0.0030 (was 0.0010-0.0039), 32 / 32 on 4 images |
| 10-24 | Gemma 4 26B images: the encoder's matrix products on the engine's int8 GEMM, two passes (Q8_0 weights, K padded to whole superblocks) | 1,064-token image 12.7 s (GEMM 4.9 s) | **9.05 s** (GEMM 2.9 s) | the model's KL against an exact f32 encoder 0.00084 -> 0.00107, 32 / 32 tokens the same |
| 10-24 | Gemma 4 26B prompts: the router's f32 GEMV with 4 rows x 4 tokens per sub-group (gemv_bf16 -DW_F32; the f32 rows of the file kept), each weight / input load used for several products | 4,844-token prompt 239.7 tok/s, router 460 ms | **250.7 tok/s**, router **163 ms** | logits bit-identical |
| 10-24 | Flint, from reading the GPU assembly (ocloc): attn_prep_g without the int8 copies and the in-kernel RoPE angles (8,855 -> 481 instructions), the two-pass expert down kernels on 256 registers (28-61 spill messages -> 0), the router as BF16 rows in gemv_bf16 (4 rows x 4 tokens per sub-group in prompts) | 4K prompt 240 tok/s (router 744 ms, down 387 ms per 64 generated tokens) | **248 tok/s** (router 229 ms; down 297 ms, router 121 -> 77 ms per 64 tokens) | KL the same (0.0043 / 0.0027); Gemma 26B / E4B, 35B bit-identical, Gemma 26B generation 17.3 tok/s either way |
| 10-24 | **Flint** (unsloth/flint-GGUF UD-Q4_K_XL, 256 experts on the SSD) runs: Gemma 4's float attention with sinks and NoPE global layers, sigmoid-routed experts, two int8 passes like Gemma (the experts too), V rows and the router in f32 | not supported | 4K prompt **240 tok/s** (405 with one pass, ARC_FL_Q1=1), generation **13-17 tok/s** (74 % of the experts cached) | KL vs the f32 reference **0.0043** prompt / **0.0027** decode (360-token README prompt; 512 tokens of C++: 0.0035 / 0.00014); f16 V rows and the Q8_0 router gave 0.024 / 0.017, one pass 0.029 / 0.067 |
| 10-24 | Gemma 4 prompt attention, sliding layers (head 256, at most 8 q rows per work-group: 26B, 12B): each sub-group scores 2 blocks of 16 keys per step (attn_fa_gh -DKB=2), so each q load serves 32 keys; the same fma chain per key. E4B (16 rows) and the head-512 layers keep 1 (slower with 2); without the cooling pad, alternated | 11K-token code prompt: 26B sliding attention 8.6-8.7 s, TTFT 64.9 s; 12B 16.5 / 20.1 s, TTFT 120.3 / 124.7 s | 26B **7.1-7.2 s**, TTFT 63.3 s; 12B **13.4 / 14.0 s**, TTFT 119.0 / 120.7 s; E4B unchanged | logits bit-identical (26B, 12B, E4B; bitcheck of every model) |
| 10-24 | Gemma 4 prompt attention: the ring slot of a 16-key block computed once per block (cap is a multiple of 16) instead of a modulo per key, in attn_fa_g and in attn_fa_gh for head 512 (head 256 kept per key: 5 % slower otherwise); without the cooling pad, alternated with the committed kernels | 26B 13,921 tokens: TTFT 65.9-69.9 s, global attention 16.3-18.5 s | **64.4 / 64.5 s**, **15.2 s**; sliding attention unchanged (8.7 s); E4B unchanged | logits bit-identical (26B, E4B; same addresses) |
| 10-23 | Gemma 4 E4B (and E2B) prompts: the global layers' attention on the int8 K / V copy again (attn_ps, as before 2026-10-22), the sliding layers and generation stay float; laptop without the cooling pad, runs alternated | 13,921-token prompt 30.2 / 30.3 s (461 tok/s); 4K 648 tok/s; generation 14.1-14.3 tok/s; GPU 8.28 GiB | **22.6 / 22.7 s (615 tok/s)**, +33 %; **724 tok/s** (+12 %); 14.3 tok/s; 8.62 GiB, auto context unchanged (40,960) | KL 0.00075 -> **0.00088** (480 tokens, top token 476 / 480 both; f32 simulation 0.00081 -> 0.00145 with V and P rounded too); drafter text = plain; other models bit-identical; `ARC_G4_ATT8=0`: float |
| 10-23 | Flash Next prompt: the per-tile expert gate / up kernel reads the activation scales transposed to [token][K/32] (`asc_transpose` + -DASCT), one coalesced read per token instead of 16 lanes in 16 rows | 4K prompt (ids): gate / up 8.08 / 8.18 s GPU, 160.2 / 158.4 tok/s | **7.01 / 7.12 s**, **164.1 tok/s** (one run at 137 with a cold file cache) | bit-identical (Flash Next 4K logits; bitcheck of every model) |
| 10-23 | **Baseline with the laptop on a cooling pad** (no code change; runz, 64 tokens generated without a drafter, two runs each) | earlier single runs without the pad: 26B 14K TTFT 74-84 s, 12B 4K 73.7 tok/s (DeepSeek's audit run), E4B 14K 30.1 s | 26B **252 / 252 tok/s** (4K, gen 15.6-16.4), **210 / 210** (14K, TTFT 66 s, gen 14.0-14.2); 12B **137 / 137** (4K, gen 7.4-7.6); E4B **570 / 571** (4K, gen 15.0-15.3), 14K 30.5-34.5 s (the slower run right after loading from D:); Flash Next 162 / 162 (4K ids, gen 4.6-4.9), 3,291-token text 98-99 tok/s with the expert file out of Windows' file cache (174 when it was in it), gen 6.6-6.7 | – (measurement only) |
| 10-23 | Qwen3.8 Flash Next with the DFlash2 drafter (`--dflash DIR`; HC mean features, 8-row verification with single-token mixers, PLE / QSA rollback) | plain decoding, 1,097-token prompt, 128 tokens: 6.44 / 6.78 tok/s | **5.82 / 6.57 tok/s** (79 % accepted, 3.66 tokens per pass; ~370 expert misses per pass against ~76 per token): no gain, opt-in only | logits bit-identical to plain (128 tokens; 3,291-token prompt with QSA, 96 tokens); other models bit-identical |
| 10-23 | Gemma 4 E4B: the matmuls in one int8 pass again, the float attention kept (the user's KL limit is now 0.015) | KL 0.00000 (480 tokens, prompt and generation); 13,921-token prompt 45.4 s (306 tok/s); 200 tokens with the drafter 29.3 tok/s | KL **0.00075** prompt, **0.00093** generation (top token 476 / 474 of 480); **30.1 s (463 tok/s)**; **32.2 tok/s** | drafter text = plain; 26B / 12B / Qwen / Flash Next unchanged (bit-identical); `ARC_G4_Q2MM=1`: the two passes |
| 10-23 | Gemma 4 26B `--ctx auto`: the expert cache keeps at least 0.6 of the free memory (was 0.75) | auto context 32K-61K by variant; at 36K of depth with 49K: 11.4 tok/s (89 % of the experts cached) | **90K-131K**; with 131K: 10.5 tok/s (70 %), -8 % | same answers (memory split only) |
| 10-23 | Server start: the warm-up also runs a 512-token prompt (the large-chunk kernels' first use), not only one token | 35B with drafters, first 1,749-token request after the start 8.6 s (203 tok/s), later ones 3.5 s | **4.0-4.4 s** (439-444 tok/s); ready after 13 s | same answers; a model switched in for a request keeps the short warm-up |
| 10-23 | Gemma 4 sliding-window layers (head 256) in prompts: `attn_fa_gh` with 4 sub-groups and 4 rows per work-group instead of attn_fa_g with 32 rows | 26B 4K prompt 230 tok/s (sliding attention 4.17 s), 13,921 tokens 77.7 s; E4B sliding attention 4.3 s at 13,921 tokens | **254 tok/s** (2.26 s), **73.8 s**; **2.6 s**; with tonight's other two attention changes: 26B 14K 90.7 -> 73.8 s, E4B 83.5 -> 45-47 s, 12B 194-210 -> 136 s | logits bit-identical against attn_fa_g on 13,921-token prompts (26B, E4B, 12B: the windows in use) |
| 10-23 | Gemma 4 head-512 prompt attention: several query rows per work-group (`attn_fa_gh -DGR`), each key / value row read once for all of them; as many rows as fit 64 output floats per lane (E4B 4, 26B 2, 12B 1) | E4B 13,921-token prompt 59.8 s (after the 8 sub-groups) | **45-47 s** (+27 %; 83.5 s before both changes) | logits bit-identical (E4B 13,921 tokens; 26B, Qwen 35B / 27B, Flash Next 480-token checks) |
| 10-23 | Gemma 4 head-512 prompt attention (`attn_fa_gh`): 8 sub-groups per work-group, 4 output dims per lane (was 4 and 8); the 12B's 16 q heads per kv head now fit it too (64 floats per lane, no spill) | 26B 13,921-token prompt 90.7 s, 4K 220 tok/s; E4B 13,921 tokens 83.5 s; 12B 194-210 s (attn_fa_g) | **77.7 s** (+17 %), **230**; **71.1 s**; **138-144 s** (+40 %) | logits bit-identical (26B 480 tokens, E4B / 12B 13,921 tokens against the old kernel choice); Qwen 35B / 27B, Flash Next unchanged |
| 10-23 | Flash Next, opt-in experiment `ARC_FN_Q2=1`: the dense matmuls' inputs as two int8 passes (Gemma 4's mechanism; experts, attention and the Q8_0 HC weights unchanged) | KL 0.0483 (363 tokens, top token 331 / 363), generation path 0.0375; 4K prompt 191 tok/s | KL **0.0384** (337 / 363), generation path 0.0353; **160 tok/s** (-16 %) | not the default: the simulation shows the HC weights as Q8_0 alone cost 0.035, so < 0.01 needs every part precise (QUEUE F21.13, the user decides) |
| 10-22 | Gemma 4: the int8 K / V copy only for the layers the assistant drafter reads (the sources of the last sliding and global layers; none without the drafter) | context memory per 1K tokens: 26B 42.6 MB, E4B 34.3 MB; a saved 1,511-token 26B conversation 492 MB | **33.7** (31.5 without the drafter), **27.7**; **363 MB**; the freed memory goes to the 26B's expert cache | logits bit-identical (26B, E4B; with and without the drafter); session round trip identical; `--slots-check` passed (26B, both) |
| 10-22 | Gemma 4 E2B / E4B (shared KV layers): sliding-window layers keep the ring of window + chunk + 4096 like the others instead of the full context | E4B: ~115 KB per token in the sliding layers' caches, auto context 94,208 (110,592 without images); ctx 16K 8.84 GiB | **auto context 131,072** (the trained maximum); ctx 16K **7.96 GiB** | 13,921-token prompt in a 16K context (the ring wraps) + 32 tokens: logits bit-identical with and without the drafter; `--slots-check` passed |
| 10-22 | Gemma 4 two-pass mode with streamed experts: prompt chunk 2048 instead of 8192 (the sliding layers' float K / V rings hold window + chunk + 4096 rows) | 26B, ctx 16K: expert cache 39 %, generation after a 13,921-token prompt 9.9 tok/s; 4K prompt 216.5 tok/s | **77 %**, **13.0 tok/s**; 216.6 (same); TTFT of the 14K prompt the same (92 s) | chunk size does not change a prompt's logits here (moe_rg and the row-independent attention) |
| 10-22 | Gemma 4 two-pass mode, generation / verification attention: flash-decoding (`attn_fa_g -DFA_SPLIT` + `attn_fa_gc`: a row's keys in up to 64 splits of >= 8 blocks, chosen from the row alone) | 26B at 13,921 tokens of context: global attention 9.16 s per 64 tokens, generation 16.9 s (profiled); E4B 200 tokens 17.2 / 34.5 tok/s with the drafter | **1.01 s**, **9.6 s**; E4B **18.8 / 38.1** | KL decode 26B 0.00419 (unchanged; top-1 474 / 476 of 480), E4B 0.00000 (480 / 480); greedy text with the drafter = without (26B, E4B) |
| 10-22 | Gemma 4 two-pass mode, prompt attention of the head-512 layers: `attn_fa_gh` (a work-group per row and kv head: each block of keys scored for all 8 q heads with one read of the key rows, the output dims split over 4 sub-groups) | 26B: global attention 4K prompt 2.1 s, 13,921-token prompt 24.2 s (TTFT 83.5 s) | **1.5 s**; **18.2 s** (TTFT **77.4 s**) | prompt + generation logits bit-identical (480 tokens) |
| 10-22 | moe_rg (prompt experts): Q4_0 / Q8_0 blocks read with vblock instead of copying each superblock into registers (2.6 KB spill per thread gone) | 26B 4K prompt: 508-514 tok/s, two-pass mode 200 | **526**, **218** | two-pass prompt + generation logits bit-identical (480 tokens) |
| 10-22 | Gemma 4 two-pass mode, drafter verification (2-4 tokens): `gemv_mt_v -DQ2F` takes the residuals as further token slots, both passes in one launch | with the drafter, 200 tokens: E4B 22.9, 12B 11.3, 26B 23.2 tok/s (plain mode 42.5 / 21.9 / 26.8) | **34.5**, **19.0**, **25.2** | E4B logits with the drafter bit-identical to the two-launch form (120 tokens); 26B greedy text with the drafter = without (200 tokens) |
| 10-22 | Gemma 4 two-pass mode, prompt attention (`attn_fa_g`, F21.11 phase 4b): sliding layers 16 rows per work-group sharing each key block in local memory (`-DFA_ROWS`), global layers 2 q heads per sub-group (spill) | 26B, 4K prompt: 141-146 tok/s (attention: sliding 10.5 s, global 6.2 s) | **200** (4.5 s, 4.0 s) | prompt and generation logits bit-identical (480-token prompt + 16 tokens) |
| 10-22 | Gemma 4 two-pass mode: the experts of generation and verification (T <= 8) through the per-tile kernels with both passes fused (`moe_gateup_q` / `moe_down_q -DQ2F`, tiles of 4 / 8 slots; F21.11 phase 3) instead of two `moe_rg` passes each | 26B, 200 tokens: 9.63 tok/s, with the drafter 15.85 | **16.76**, **17.50** | KL decode path 0.00444 -> **0.00419**, top-1 475 -> 476 / 480; greedy text unchanged (200 tokens) and the drafter's equal to plain decoding; prompt chunks > 8 tokens still through `moe_rg` |
| 10-22 | Gemma 4 two-pass mode (`--q2`): one-token GEMVs read the weights once for both passes (`-DQ2F`, F21.11 phase 1) | 26B, 128 tokens, A/B alternated: 9.42 / 9.45 tok/s | **11.18 / 11.60** (+18-23 %); with the drafter 15.9 (200 tokens) | logits of 64 generated tokens bit-identical to the two-launch form (so KL unchanged, 0.0044); greedy text with the drafter = without (200 tokens) |
| 10-21 | Sampled tool calls: constrained sampling skips a negligible vocabulary tail (`tools/sampler.h`) | 35B, temperature 0.7 / top_k 20 (as Pi): short tool call 4.8 tok/s, Pi's first `monitor_start` call 2.45 (greedy 32.2) | **20.4**; a 1,240-token `write` call 24.3 (greedy 24.4) | the same tokens as before in all 9,000 seeded test draws (`test_sampler`); greedy unchanged (it never reaches the tail) |
| 10-20 | **Gemma 4 26B drafter** (Unsloth's assistant, 3 drafts) | server, 400-token answers: code 18.8 tok/s, Indonesian 19.4 | **27.0**, **21.7** | greedy text bit-identical to plain decoding (128 tokens) |
| 10-20 | Gemma 4 verification attention one row per launch | drafter logits off plain decoding (26B up to 2.2, text changed after 7 tokens; 12B 1.3; E4B 0.85); 12B short / 11K 21.3 / 14.8, E4B 47.4 / 30.9, 26B 11K 21.0 tok/s | bit-identical; 23.2 / 14.9, 48.9 / 30.0, 21.0 | 12B KL 0.02061 (unchanged), greedy = llama.cpp |
| 10-20 | Gemma 4 26B prompt: experts' gate / up through moe_rg (GELU epilogue) | 4K 451 tok/s, 8K 405 | **506**, **457** | KL 0.0985 -> 0.0993 (480 tokens, noise); same greedy text |
| 10-20 | MTP block + DFlash2 (both drafters, picked per step): a DFlash2 step now also writes its token's row of the MTP block's KV cache (it was left unwritten, so the MTP drafts after DFlash2 steps read stale memory) | 256-token answers, best of two: 35B prose 20.56 tok/s, code 37.45; 27B prose 8.91, code 15.76 | 21.01, 38.65; 8.78, 16.29 (noise level) | text identical; drafts now independent of what the slot held before (runz `--slots-check` 35B + DFlash2: was DIFFERENT, alone vs interleaved) |
| 10-20 | Flash Next: the two-pass int8 HC mixer input (`ARC_HC_F32=4`) is now the default (`ARC_HC_F32=0`: one pass) | KL 0.0647, top token 324 / 363; prompt 4096 tokens 168.4 tok/s, 9000: 148.3 | KL **0.0483**, top token **331 / 363**; 159.8, 138.6 | the user chose accuracy over the 5-7 % |
| 10-19 | **Gemma 4 26B-A4B** (MoE, Google QAT Q4_0) on arcinferzero: experts streamed from the SSD (13.2 GB expert file, written in 73 s) | not supported | prompt 450 tok/s (4K), 410 (8K); generation 19.6-20.6 tok/s; expert cache 85-93 % (runz), 72 % at the server's 106K context | KL 0.073 prompt / 0.068 decode path; f32 router (was 0.079 with an int8 router); greedy answers correct in English and Indonesian; images: embeddings against the numpy reference cosine >= 0.999997, a test picture described correctly |
| 10-19 | **Batched decoding for Gemma 4** (26B-A4B; `--slots 2`) and `--ctx auto` for slots of streamed MoE models: 128K in all, at least 32K per slot | two answers at once taking turns: prose 19.80 tok/s together, code 19.60; 2 slots of the 26B got 8,192 tokens each (the cache's 3/4 floor), 35B 110,592 | **26.15** (1.32x), **26.47** (1.35x); engine 2 / 3 slots 1.30 / 1.58x; 26B 2 x **32,768** (cache 65 %), 35B 2 x 65,536 (73 %); one slot unchanged (106,496 / 131,072) | bit-identical to each slot alone (runz `--slots-check`, 220 and 1,500-token prompts: the 1,024-token windows wrap); server texts equal batched / turns |
| 10-19 | **Batched decoding over slots** (`--slots 2`, Qwen): both requests' next tokens and drafts in one pass | two answers at once taking turns: 27B 7.32 tok/s together (prose), 11.63 (code); 35B 20.24, 28.97 | **10.48** (1.43x), **15.42** (1.33x); **24.65** (1.22x), **30.73** (1.06x); engine without drafts 27B 2 / 3 / 4 slots 1.78 / 2.43 / 3.04x, 35B 1.35 / 1.67 / 1.91x | bit-identical to each slot alone (runz `--slots-check`: 27B and 35B plain / MTP / DFlash2); server texts equal with and without batching; one slot unchanged (logits dumps of the previous build) |
| 10-19 | **Two conversations at once** (`--slots 2`): each slot its own KV cache and states, requests take turns step by step by GPU time | a second Pi window waits for the first one's whole answer; switching conversations goes through the session cache | both answer at the same time; a question during another slot's 46K-token prompt (35B) answered after **9.6 s** (first try, turns every step: 49 s); context per slot: 27B 49,152, 35B 110,592 (expert cache 67 %) | bit-identical alone vs interleaved (runz `--slots-check`: 27B, 35B + MTP / DFlash2, Flash Next 9000 tokens); server greedy text the same with 1 and 2 slots |
| 10-19 | Flash Next prompt chunks: the HC mixers' up input as **two int8 passes** (values + rounding residual), opt-in `ARC_HC_F32=4` | KL 0.0647 against the f32 reference (363 tokens, max 1.56), top token 324 / 363; prompt 4096 tokens 168.4 tok/s, 9000: 148.3 | KL **0.0483** (max 0.78), top token **331 / 363**; 159.8 (-5.1 %), 138.6 (-6.5 %); not the default (cost above 5 %) | default unchanged (same KL to the last digit); f32 mixers (`=1`) KL 0.0369 at -22 % |
| 10-19 | **MoE models as arcinferzero packages** (`serverz --pack`): the non-expert weights + the expert file, the GGUF deleted; the expert file the engine already wrote moves into the package instead of being written again | on disk: Flash Next GGUF 78.7 GiB + expert file 52.1 GiB; 35B GGUF 17.0 GiB + expert file 14.7 GiB | Flash Next **31.0 + 52.1 GiB** (pack 5 min 20 s), 35B **2.4 + 14.7 GiB** (1 min 22 s): about 65 GiB freed, the same speed | bit-identical to the GGUF (Flash Next 9000 / 4096-token prompts; 35B 9000-token prompt + 32 generation steps) |
| 10-18 | **Deep expert prefetch** on the GPU's copy engine: while the GPU runs layer L of a prompt, every missing expert of L+1 is read from the SSD and copied into its slot | Flash Next prompt 4096 tokens 107 tok/s, 9000: 116.9, 32K: 131.7 (GPU idle on SSD reads 62.4 s); 35B 32K at ctx 131K 488.6; 35B with a 41 % cache 541 | **166**, **144.5**, **162.6** (idle 5.8 s); **557**; **592** | bit-identical (56 regression runs) |
| 10-18 | 35B prompt chunks 4096 -> **8192** tokens (ctx 262K) | 32K prompt 533 tok/s, 128K 306; generation at 128K 12.8 tok/s; expert cache 81 % | **604**, **324**; 12.6; 77 % | not compared bit for bit (the chunk size groups the prompt arithmetic differently) |
| 10-18 | **Drafter per model in Pi's /model**: `-nodf` (MTP block only), `-df` (DFlash2 only, MTP block not loaded) | one setting: both drafters picked per step | 35B Python code: both 45.1 tok/s, **DFlash2 only 49.9**; Indonesian: both 21.0, **MTP only 21.9**; 27B `-df` context 69,632 -> **94,208** tokens | greedy text identical in every mode |
| 10-18 | Server **model switch** keeps one Level Zero context (copy list, events and staging of the old one were reused by the new model) | handles of a destroyed context after a switch | 35B -> 35B-df -> Flash Next -> 35B in one server, correct answers | – |
| 10-18 | `--v4`: a 4-bit copy of V for generation (opt-in) | 35B at 250K depth 92.5 ms per token (10.6 tok/s) | **84.9 ms (11.5 tok/s)**; 125K prompt 321 -> 316 tok/s; KV memory +25 % | KL 0.005-0.008 vs int8 with the int8 sink / recent windows |
| 10-18 | Flash Next QSA block scores: 8 query rows per work-group (`qsa_score_rt`) | 125K prompt 78.6 tok/s (26.5 min); 32K 131-146 | **123.4 (16.9 min)**; 153-154 | bit-identical |
| 10-18 | Automatic context reserves 128K tokens before sizing the expert cache | MoE models ~32-40K by default | **131,072** tokens for 35B and Flash Next (35B cache 81 %, generation as fast as at 64K) | – |
| 10-17 | Host work out of the speculative loop (one-pass top-16, vectorized float exp) | 35B code DFlash2 48.4 tok/s, 27B 16.9 (one code prompt, measured back to back) | **52.7**, **18.3** | identical |
| 10-17 | DFlash2 drafter weights in Q4_0 | 27B drafter layers 539 ms per answer | **296 ms**, 0.84 GiB less memory | drafts accepted as often |
| 10-16 | **DFlash2 block drafter** (7 tokens per guess) + MTP | 27B Python code 4.85 tok/s; 35B 15.7 | first version 11.5 / 44.4; **18.1** / **49.8** in the 17 Oct table (96-token answers; other prompts give 45-53 on the 35B, e.g. 49.9 with DFlash2 only on 18 Oct) | identical to plain decoding |
| 10-16 | arcinferzero (Level Zero) becomes the default engine | – | the same speed or faster on every model | bit-identical to OpenCL |
| 10-14 | 35B experts streamed from the SSD (arcinferzero) | context limited by the GPU memory | the full 262K context fits with images and MTP | bit-identical |
| 10-13 | MTP speculative decoding for the 35B (MoE in the MTP block, Q3_K / K-quant experts) | 19.7 tok/s | **22.3** | identical to plain decoding |
| 10-13 | MoE prompts through an int8 GEMM (experts decoded per group of 64) | 35B 2048-token prompt 476 tok/s | **642** | per-layer outputs equal to the old kernel within ~1e-7 |
| 10-12 | Just-in-time weight decoding with vector loads (27B prompts) | IQ3_S / IQ3_XXS / IQ4_XS decoding 5.8 s (11K prompt) | **2.2 s** | bit-identical |
| up to 10-12 | The prompt path: int8 DP4a GEMM, int8 attention end to end, layer-major prefill, split-K | 27B 11,240-token prompt: first version 116 s (llama.cpp Vulkan 590 s, SYCL 504 s) | **89 s** (OpenCL), now pp4096 ~135 tok/s | measured against the f32 reference |
| before 10-10 | Gemma 4: one int8 scale per 64 dims for q/K/V instead of per row | code KL 0.23 with flipped predictions | **0.018** | accuracy fix (Gemma's attention 1.5-1.8x slower) |

### What did not pay off (kept out on purpose)

- The RAM tier's prompt rule per request ("epoch", 2026-12-09, #123): a full tier on a prompt chunk would evict its
  oldest record demoted by an earlier request and drop the demotion only when every record is this request's, so a
  repeated or new prompt could refresh the tier. `bench/xtrace_sim --tier` (`--repeat N`, `--relabel` added for it), the
  laptop's Qwen3.6 35B trace (15K-token prompt in chunks of 2,048, 256 tokens), SSD records read, the rule before
  `ARC_XTIER_SCAN` / today's scan / epoch: tier 0.63, one prompt 17,398 / 10,242 / 10,496; the same prompt twice
  28,654 / 13,996 / 16,434; two different prompts 28,843 / 14,402 / 16,627; three times 39,910 / 17,765 / 22,372.
  Tier 0.30: 24,845 / 20,535 / 20,758; 47,707 / 38,912 / 40,231; 47,838 / 39,047 / 40,299; 70,569 / 57,289 / 59,704.
  Scan is best in every pattern: generation's oldest-first eviction turns the tier over between requests, and
  evicting during a prompt's sweep only re-reads. Not built in the engine.

- Every Q4_K / Q5_K one-token GEMV through `gemv_v` by default (2026-11-26): bit-identical, but 2-5 % slower than
  `gemv` for the 4B's Q4_K gate / up and the 9B's Q4_K down / qkv on the 125H. `gemv`'s reads, not its decode, set its
  speed, so scales unpacked at load would not help either. Only the tall Q5_K matrices took it (the row above); the
  rest is `ARC_GV_K4=1`, to measure on smaller iGPUs.
- Line breaks free of Qwen's reasoning presence penalty (2026-11-09): it kept the model's stray "ctlsc" at its own
  4.4 % instead of ~17 %, but the 35B then looped in short indented lines without closing its reasoning.
- Larger expert staging by default (`ARC_XSTAGE=256`): prompts +5-11 % but generation -2-3 % (host RAM taken from
  the cache). Deep prefetch gets the overlap without it.
- GEMM tile / split-K / work-group autotune: the defaults were already the fastest on 27B and 35B.
- 35B expert decoding once per layer across chunks: ~1 GB of extra buffers would come out of the expert cache;
  8192-token chunks give most of the gain.
- Faster attention variants for Qwen prompts (`attn_ps`, other tilings): slower than `attn_q8` with 256 registers.
- **Dense prompt GEMM straight from the raw rows, DP4a (2026-11-08):** `decode_w8` fused into the GEMM. Each
  work-group decoded its 16 weight rows once per 512 tokens into local memory, then ran `gemm.cl`'s dot products on
  them.
  - The aim: on the 125H, `decode_w8` takes 1.1 s of a 4.6 s 512-token 27B prompt, a fixed cost per chunk.
  - Bit-identical to decode + GEMM (2,161 tokens in 512-token chunks).
  - Not faster: `--bench-pp 512` 106-110 against 110 tok/s, and 2,161 tokens in 512-token chunks 100.7 against 122.1.
    `decode_w8` fell to 275 ms, but gate / up / down took 24-33 % longer.
  - Why: the GEMM already runs at about half the iGPU's DP4a peak (gate: ~3.9 T int8 MAC/s), and `decode_w8` is
    vector work too (codebook lookups), not memory traffic. Fused, the decoding takes the same vector units, so
    nothing is saved. The 140T's DP4a chunks are in the same position.
  - Where it could pay: an XMX version (`gemm.cl -DXMX`, with H8's rotation), where DPAS runs on the matrix engine
    while the vector units decode. Not built; only a B-series card can measure it.
- More in [lessons-intel-arc-igpu.md](lessons-intel-arc-igpu.md#5-tried-and-not-kept).

## Adding a row

Measure before and after on the same build options with a pause in between, best of two when a single number is
noisy, and state the check: bit-identical logits (`runz --dump-logits A.bin` vs `B.bin`, `cmp`), identical greedy
text, or KL against the f32 reference / the int8 cache (`runz --ppl-kl-save` / `--ppl-kl`) for changes that are
meant to change the numbers.
