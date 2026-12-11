# Changelog

## 2026-12-11 (unreleased)

- **`--split layer --mtp` now drafts with the model's MTP block over several GPUs (`runz` and `serverz`).** The last
  stage (GPU 0) loads and runs the MTP block locally, every stage verifies the candidate tokens in one pass, and every
  stage rolls back its own DeltaNet, PLE and QSA state on rejected drafts (including non-PLE stages' QSA tails on
  Qwen4 / Flash Next). Checked on 2 × Arc A770: bit-identical to plain layer split on Qwen3.5 MoE (64 rows / 15.89M
  logits, 0 diffs) and bit-identical to single-GPU `--mtp` under `ARC_TP_SIM=1` on Qwen4 (32 rows), greedy-identical
  at 3,584 tokens (QSA active range) and across 256-token runs, 0 spills; `serverz --gpus 2 --split layer --mtp`
  serves with MTP (72.68 tok/s, 33/46 accepted on Tiel-Coder 35B-A3B-MTP). DFlash2 stays off on split models.

## 2026-12-11: released as 2026.12.11.02

- **Arc A770 / A750: Qwen4 and Flash Next generate ~2.5 % faster in the precise mode.** The attention for one token
  runs one sub-group a work-group instead of 16, as on the Core Ultra 100H: on hansong80's A770, Qwen4 35B-A3B 37.7 ->
  38.6 tok/s after a 512-token prompt and 35.6 -> 36.6 after 4K (measured with `ARC_ATTN_PLAN=fz=1` on the version
  before). The same output bit for bit. `ARC_ATTN_PLAN=fz=16` gives the old form.

- **Split models: `ARC_TP_SIM=0` is off in the memory plan too.** The switch that runs a split's shards on one GPU (a
  test) counted as on in a few places when set to 0: each GPU's memory was divided by the number of GPUs when the
  automatic context was worked out. Unset or 1: unchanged.

- **`runz --gpus N --mtp`: the model's own number of drafts a step, not 1.** Without `--mtp-drafts`, a split model
  drafted one token a step; it now drafts as many as on one GPU (Qwen3.5 4B 3, Qwen3.6 35B-A3B 5 on the laptop).
  `--mtp-drafts N` and the server: unchanged.
- **Arc A770 / A750 and the Arc 140T: long prompts a little faster, more of a prompt's kernels with more registers.**
  The step that unpacks the weights before each prompt product now uses 256 registers a thread on these GPUs, and on the
  A-series three small prompt kernels too. Measured by their owners forcing such settings on earlier versions, not yet
  with this one: an A770's 27B 4K prompt +2.2 % with the unpacking alone (1,828 -> 1,869 tok/s), +6.0 % with a longer
  list that also slowed generation by 6.6 % (hansong80); a 140T's unpacking 161 -> 92 ms (tof06). Generation's kernels
  and the output are unchanged. `ARC_PROMPT_GRF=128` gives the old form, `=256` tries it on other GPUs.

- **Linux: what to do when the server hangs at startup on a card without a monitor (#148).** On an Arc Pro B50 in a
  Proxmox VM, the `xe` driver's search for a monitor blocked the server. The Linux part of
  [docs/install.md](docs/install.md) has the signs and the two kernel settings that fixed it there (reported by
  sheetsg77).

- **MoE models, long prompts run layer by layer: far fewer experts read from the SSD.** When a prompt went through the
  layers once per 8,192 tokens instead of once per chunk, the expert cache threw out experts the next layers still
  needed. On the laptop, Qwen4 35B-A3B now reads 4,889 experts instead of 18,173 for a 16K prompt, with the same output
  bit for bit; the speed is about the same there. This is for `runz` prompts fed in one call and for DeepSeek-V4.1 with
  `ARC_DS_LM=1`. The server feeds Qwen4 chunk by chunk as before.

- **Server and web UI: a long prompt's progress shows at once and moves steadily.** The count came only after each
  whole piece of the prompt, 4,096 tokens, ~22 s on a Core Ultra 5 125H: "processing prompt…" stood still until then.
  The total and the cached part now show as soon as the prompt starts, and the count moves as the GPU finishes each
  layer (every 8 layers on Arc A-series cards). A model split over several GPUs: at once, then after each piece as before.

- **Server: a model switch shows what it is doing, and the server answers while it does.** The first load of a model
  after an update compiles its GPU kernels, which can take minutes (4.5 on a Core Ultra 5 125H for Qwen4 with its MTP
  head). The progress line said "up to a minute" and did not move. Compiling is now a phase of its own, "Compiling
  kernels: 40 so far", in the log, the launcher, zero-server's progress bar and the web UI, where the waiting answer
  said "loading the model…"; with every kernel cached it does not show. `/health`, `/v1/models`, `/props` and the web
  UI's page got no reply until the switch ended; they now answer at once, `/health` with 503 and `"status": "loading"`
  or `"compiling"`, as llama-server does while it loads (docs/server.md).

- **Core Ultra 100H iGPUs (Meteor Lake, Xe-LPG): Qwen4 generates ~1 % faster in the precise mode.** One
  launch fewer a MoE layer (`qin` below, now on by default there): on the laptop's 125H, Qwen4 35B-A3B 1.4 % faster
  after a 4K prompt and 0.9 % after 512, the MoE kernels 4 % shorter; the fast mode about the same speed. The same
  output bit for bit. `ARC_MOE_PLAN=qin=0` gives the old form. The Arc 140T and other GPUs: unchanged.

- **Contributors: one launch fewer a MoE layer when generating, opt-in, and `gpu_sweep -MoeDec` to measure it.**
  `ARC_MOE_PLAN=qin=1` (`ARC_MOE_DN_QIN=1` still works) lets the MoE down kernel quantize its own input, so the
  separate `moe_quant` launch goes: 40 fewer launches a token on Qwen4 35B-A3B. It now works in Qwen4 / Flash Next's
  precise mode and on every expert type (Q4_K / Q5_K down included), with the same output bit for bit. On the laptop
  the precise mode generates ~1 % faster after 512 and 4K tokens (the MoE kernels 4 % shorter). Every default is
  unchanged. `bench\gpu_sweep.ps1 -MoeModel <MoE model> -Phases A -MoeDec` (`--moe-dec` in `gpu_sweep.sh`) times it
  against the defaults in both modes, for discrete cards where a launch costs more.

- **Core Ultra 100H iGPUs (Meteor Lake, Xe-LPG): Qwen4 generates up to ~3 % faster after long prompts.**
  The precise mode's attention for one token runs one sub-group a work-group (`fz=1` above) instead of 16: on the
  laptop's 125H, Qwen4 35B-A3B 14.94 -> 15.33 tok/s after a 32K prompt (the attention 28 % shorter), ~2 % after 4K,
  no change after 512. The same output bit for bit. `ARC_ATTN_PLAN=fz=16` gives the old form. The Arc 140T:
  unchanged.

- **Contributors: three opt-in settings for Qwen4 / Flash Next generation's attention, and `gpu_sweep -AttnDec` to
  measure them.** `ARC_ATTN_PLAN=fz=N` (1 / 2 / 4 / 8 / 16) sets how many sub-groups share a work-group,
  `fcomb=1` combines the attention's split parts inside the attention kernel (one launch less a layer), and `fgate=1`
  also gates and quantizes its output there (one more launch less). The output is the same bit for bit; every
  default is unchanged. On the laptop `fz=1` is the one that pays: generation 2.7 % faster after a 32K prompt (the
  attention 28 % shorter), about 2 % after 4K, nothing after 512; `fcomb` costs more than the launch it saves there. `bench\gpu_sweep.ps1 -MoeModel <Qwen4> -Phases A
  -AttnDec` (`--attn-dec` in `gpu_sweep.sh`) times each against the defaults after 512, 4K and 32K tokens, for
  discrete cards where a launch costs more.

## 2026-12-10 to 2026-12-11: released up to 2026.12.11.01

- **B-series cards: the CPU no longer computes missing MoE experts by default, except for Flash Next (#123).** With
  experts streamed from RAM, `ARC_XCPU` had the CPU compute the experts the card's cache missed. On Qwen4 35B-A3B the
  GPU sat idle while it waited for them: Andr010's B580 generated 41.3 tok/s with it and 56.9 without, their B60 with
  an 8 GB expert cache 44.45 and 54.68. Flash Next, where a B60 on PCIe 3.0 x8 measured it 17 % faster, keeps it.
  `--opt xcpu` (`ARC_XCPU=1`) turns it on for any model, `ARC_XCPU=0` off. iGPUs and Alchemist cards: no change.

- **`ARC_XCPU` works with `ARC_XSPLIT=0` (#123, #165).** The CPU's share of a token's missing MoE experts used to
  run only inside the expert cache's split (cached experts first, the rest after their reads), so turning the split
  off also turned the CPU's experts off. Now they are separate: with the split off, the card runs all of its own
  experts in one launch while the CPU computes the others. The same output bit for bit. No default changes yet; this
  lets each GPU kind choose the split and the CPU's experts on their own measurements.

- **Streamed MoE models with `ARC_XCPU` (the B-series default): a layer's cached experts start sooner when the CPU
  computes all of its missing ones (#123).** They waited for bookkeeping that only the GPU's own misses need. The
  same output bit for bit; on the laptop no change in speed (its wait there was already short), on B-series cards
  to be measured.
- **Discrete cards: MoE generation with experts streamed from RAM copies them on the copy engine (#165 by
  lact-lab).** On a one-token step, the expert cache now moves its misses and evictions on the GPU's copy engine,
  starting the copies from RAM before it waits on the SSD, while the GPU computes. On an Arc A770 with the split off
  (Alchemist's new default): Tiel-Coder 35B-A3B at a 67 % hit rate 19.25 -> 21.10 tok/s (+9.6 %); Qwen4 35B-A3B at
  87 % unchanged (28.06 / 27.90). The same text, bit for bit. `ARC_XCOPY=0` turns it off; iGPUs and cards without a
  copy engine keep the old path.

- **Alchemist cards (A770 / A750 / A580): MoE generation 12-13 % faster with streamed experts (#165).** When a
  token's MoE layer had experts both in the card's cache and not, the cached ones ran first while the others were
  read, then the others (`ARC_XSPLIT`). On an A770 that cost more than it saved: lact-lab measured Qwen4 35B
  (precise, 87 % of the experts in the cache) 24.97 -> 28.21 tok/s and Tiel-Coder 35B-A3B (67 %) 17.20 -> 19.30 with
  it off. Off by default there now; the text is the same bit for bit. `ARC_XSPLIT=1` turns it back on; with
  `ARC_XCPU=1` it stays on. B-series cards and iGPUs: unchanged.

- **New: MTP drafting on a split model (`--gpus N --mtp`, #160 by catduckgnaf).** GPU 0 holds and runs the MTP
  layer; every shard applies its part of the output head to the draft and verifies the same tokens. On three Pro
  B50s the 27B generates 40-44 % faster with 3 drafts, the same text as without drafting. MoE models gain less, or
  lose at 3 drafts (Ornith 35B-A3B: -12 to -15 %; +18 % at `--mtp-drafts 1` on a code edit). Without `--mtp` the
  logits are unchanged bit for bit. Checked on the laptop with `ARC_TP_SIM=1` over 2, 3 and 4 shards: the plain
  dumps equal main's, and the greedy text with `--mtp` equals the text without it, drafting on every split.

- **runz: `ARC_LAUNCH_STATS=1` also for plain generation.** The launches, host waits and their causes per token
  were printed only after `--bench-pp`'s tg run; `runz <model> "<prompt>" --n N` printed none of them. Now it prints
  the same lines after its "generation:" line. (The line on the GPU's idle time after waits goes to stderr at exit,
  as before.)


- **The server: sampled JSON output faster again (#151).** Since `json_object` / `json_schema`
  output began with the model's own draw, every sampled token read the whole logits row (248,320 values) and ran the
  full sampler over it, even where the GPU had already compacted the row. zchef2k's two A770s went 54.3 -> 52.9 tok/s.
  Now the draw uses the compacted row when there is one, and otherwise compacts the full row on the CPU first (about
  0.5 ms a token instead of 2 ms on the laptop). The tokens and the random draws are the same as before, checked
  against the old sampler over 9,600 test steps. On the laptop's 4B with sampled `json_object`: 20.41 -> 21.10 tok/s
  with one slot (the compacted row; 20.88 before 2026.12.10.05). With several slots (the full row, zchef2k's case)
  20.40 -> ~20.5, still ~2 % below 2026.12.10.03's 20.85: the first draw is checked before the allowed tokens' draw,
  as llama.cpp's sampler does (#145), which costs a second pass when the model's own token is refused.

- **The server: `--mtp-min-p P`, as runz has had (#160).** With `--mtp`, a further token is drafted only while the
  MTP block gives the last one at least this probability (default 0.5, as before). Lower drafts more, higher fewer;
  the output is the same at any value. A value outside 0 to 1 is refused at start.

- **New, opt-in: the 4-bit V cache as accurate as the 8-bit one (`ARC_KV_V4R_WIN=256` with `ARC_KV_V4R=1`).** The
  last N keys' values are also kept in 8 bits, and generation reads those from the 8-bit copy, older ones in 4 bits.
  On the laptop the 4-bit cache's KL against an f32 reference went back to the 8-bit cache's level: the 4B 0.0052 ->
  0.0010 (8-bit: 0.0010), the 27B 0.0031 -> 0.0009 (0.0007), Qwen3.6 35B-A3B 0.0092 -> 0.0045 (0.0048), with the same
  generation speed at 8K and 32K on the 27B. It costs ~66 KB a layer and kv head at 256 keys (the 27B: 4 MB). Saved
  sessions keep the 4-bit layout only; their loaded keys are read in 4 bits.

- **Qwen4 with the 4-bit V cache (`ARC_KV_V4R=1`): generation's attention no longer spills.** Its sparse-attention
  kernel for one token spilled 384 bytes a thread with the laptop's driver; it now takes one q head a sub-group instead
  of two and builds without a spill. The output is bit for bit the same; on the laptop, Qwen4 35B-A3B fast mode after
  an 8K prompt, generation 18.0 -> 18.2 tok/s. Without `ARC_KV_V4R` nothing changes.

- **B-series cards: MoE generation with experts streamed from the SSD / RAM is no longer held back by the split
  launches (#123).** When a token's layer has some experts in the GPU's cache and some not, it runs them in two
  launches. Those launches used the rows tuned for a whole layer's experts, which on a B580 left most of the GPU idle
  for a handful of experts: Qwen4's precise mode ran at 37.1 tok/s with the split and 57.2 without it. The two
  launches now take the plain rows, and the warm-up builds them. The output is bit for bit the same; other GPUs are
  unchanged (they have no separate whole-layer rows).

- **B-series on Linux with older drivers: Qwen4's prompt attention no longer spills (#123).** On the B-series under
  Linux the prompt attention handles 8 query heads at a time. Newer compilers build that without a spill, but a B580
  with compute runtime 26.05 spilled it 3-4 KB a thread. Where a driver's build still spills, the kernel is now built
  to handle the 8 heads in two halves, which needs fewer registers; other drivers keep the usual build. The output is
  bit for bit the same.

- **Multi-GPU by layers (`--split layer`): automatic layer split by cross-process free VRAM (#163).** When
  `--tensor-split` is omitted, `PpEngine` now queries each GPU's cross-process free local VRAM via Level Zero Sysman
  (`zesMemoryGetState`) and divides layers in proportion to free VRAM, logging `(auto VRAM x/y GiB)`. Where Sysman
  is unavailable on any GPU (or under `ARC_TP_SIM=1`), the split falls back to equal shares. On 2× Arc A770 with a
  second server occupying ~9.3 GiB on one card (`auto VRAM 15.9/6.6 GiB`), equal 20/20 splitting overcommitted the
  occupied card (`10.00 GiB`) and triggered a GPU TDR (`0x70000001`), whereas Sysman auto VRAM split `12/28` layers
  (`6.32 / 14.29 GiB`) and ran cleanly at up to 62.8 tok/s (`--n 64`, bit-identical logits). Review fixes:
  `ZES_ENABLE_SYSMAN=1` is set before the process's first `zeInit` (a user's own setting untouched) only for that
  auto split, the stages' memory plans count their GPU's free VRAM instead of the card's whole memory, and
  `--ctx auto` keeps no `ctx-auto.txt` row for it, as the figure moves with other processes. Before any stage
  loads, a dry probe of each on its own GPU refuses a stage that cannot hold its layers -- under the auto shares
  always, with a hand-given `--tensor-split` only where no context fits at all -- saying what it needs, what the
  GPU has less the driver's part, and the ways out (`--ctx <fit>`, `--tensor-split`, fewer GPUs). After a load,
  each stage that would page says so, as the tensor split's shards do (`runz --must-fit`: exit code 6).

## 2026-12-07 to 2026-12-10: released up to 2026.12.10.05

- **The server: `--mtp` drafts only while drafting is faster (#127).** On some cards and texts MTP drafting is slower
  than plain decoding: on an Arc 140T, Flash Next `--fast` on Chinese prompts with thinking ran 15.2-16.8 tok/s with
  `--mtp` against 17.3-17.7 without. The server now times, per slot, its drafted steps against a few plain ones and
  decodes without drafts while drafting costs more than plain decoding plus 5 %, trying again after 256 steps (each
  try that loses again waits twice as long, up to 4,096). Where drafting wins, nothing changes. Answers are the same
  either way: drafts are verified as before. On the laptop, Qwen3.6 35B-A3B at temperature 1.3 (most drafts refused):
  10.0-11.6 tok/s drafting at every step, 14.8-15.0 plain, 13.5-14.2 now; greedy, where drafting wins, within 1 % of
  before on the 35B-A3B (25.8 / 32.9 tok/s) and the 27B (9.3 / 13.7). `ARC_MTP_AUTO=0`: drafting at every step, as
  before.

- **B-series cards: Qwen4 and Flash Next generate a little faster (#121).** One token's experts now group their
  rows as three B60 owners measured fastest: in the precise mode 4 gate / up rows a sub-group and the down rows in
  groups of 4; in the fast mode gate / up and down rows in groups of 4. On a B60, Qwen4 UD-IQ4_XS precise, generation
  +1.6 % (A B B A). The output is bit for bit the same. The other B-series cards (B580, B570, Pro B50, B65, B70) get
  the same forms, not measured there yet; other models and GPUs are unchanged. `ARC_MOE_GR_GU`, `ARC_MOE_RL_GU` and
  `ARC_MOE_RL_DN` still set them.

- **Single-GPU runs on multi-GPU hosts pick the best-linked alike discrete card (`gpu_order.txt`).** When
  `ARC_GPU_ORDER` and `ZE_AFFINITY_MASK` are unset and `--gpus` is 1, `ClRt::link_order()` now orders all alike
  discrete GPUs by host-link bandwidth instead of stopping at 1, so a single-GPU run does not land on a slower
  chipset slot (e.g. PCIe 3.0 x4 instead of PCIe 4.0 x16). On 2x Arc A770 with `Qwen3.5-9B-UD-Q4_K_XL`: load
  5.6 -> 3.0 s, `tg8` 48.8 -> 51.6 tok/s, bit-identical. `ARC_GPU_ORDER` and `ZE_AFFINITY_MASK` still override it.

- **Removed: AutoRound support (`setup -Models flash-ar4`).** Flash Next with Intel's AutoRound INT4 experts, imported
  into a package, is gone: less code to keep (the importers, the AR4_128 expert type and its kernels, the setup and
  launcher entries). Use a GGUF of Flash Next instead (`setup -Models flash`). A package imported before is listed as
  unsupported and refused when loaded, with one message that says so and that its folder
  (`%USERPROFILE%\.inferzero\zero\models\Qwen3.8-Flash-Next-AutoRound-INT4`) can be deleted; `setup -Models flash-ar4`
  says the same. Every other model runs as before.

- **A split model whose first part was renamed no longer loads without its other parts (#121).** Renamed so it no
  longer ended in `-00001-of-0000N`, the first file of a split GGUF loaded alone: Qwen4's GSQ file lost its n-gram table
  in part 2, and nothing said so. Loading now stops with a message that names the parts and asks to keep their names
  as downloaded, in one folder; a missing or unreadable later part is named the same way. The server's model list
  shows such a file as unsupported with that note. A later part opened on its own and packages load as before.

- **`bench/gpu_sweep`: a hung kernel stops its run (#125).** The sweep ran runz with no limit on a GPU wait, so on an
  A770 a kernel that hung at `ARC_GRF=all=128` waited 34 minutes until the GPU was lost. Every runz run of the sweep
  now ends as a hang when one wait lasts longer than 600 s plus its prompt at 20 tok/s (805 s for the short runs,
  where most hangs show; a whole prompt is one wait, 125 s for 16K tokens on the laptop), with the hang marker naming
  the last kernel queued (`-WaitS S` / `--wait-s S` to change the 600, 0 for no limit; an `ARC_GPU_WAIT_S` set before
  is kept). docs/gpu-failsafe.md now says
  that the named kernel is the last one queued, which may not be the one that hung, and that `ARC_ZE_SYNC_EACH=1`
  names the exact one.

- **The server: `--copy-draft` works without `--mtp` (#127).** Started with `--copy-draft` alone, the server crashed
  at the first chat request (the copy found nothing to reuse and the step fell through to an MTP drafter that was never
  loaded). Copy drafting now stands on its own: where the last tokens appeared earlier in the conversation it drafts
  what followed them there; elsewhere the token decodes alone, as without drafting. This is useful on cards where MTP
  drafting is slower than plain decoding. With `--mtp` nothing changes. The launcher offers Copy drafting with
  Drafting off too, and the start-up warm-up builds its verification kernels, so the first answer doesn't pay for
  them (the laptop's Qwen3.5 4B, no kernel cache: 4.5 tok/s before, 18.5 after). On the laptop, a code edit with copy
  drafting alone: the 4B 19.1 tok/s; Qwen4 35B-A3B 17.7 precise, 21.0 fast.

- **The web UI: files keep names in any script (#158).** A document the model wrote with a Chinese title downloaded as
  `AI____...-v1.0.docx`: each byte outside ASCII became `_` when the file was saved. Saved files (documents the model
  writes, uploads, screenshots) now keep their names' characters in any script on disk, and a download sends the name
  as UTF-8 (`filename*`) with an ASCII fallback for older clients. Characters that are unsafe in a file name (Windows'
  reserved ones, control characters, invisible and right-to-left marks) and broken UTF-8 still become `_`; a name
  stays within 80 bytes, cut between characters.

- **The server: the first long prompt and the first requests at once no longer build kernels (#151).** The start-up
  warm-up now also runs a batched step over 2 or more slots (with `--slots` above 1) and a mid-size prompt chunk. After an
  update, models with trained sparse attention (Qwen4, Flash Next) also warm their steps past 2,048 tokens of context.
  On a 2 x A770 the first 2-stream step ran at 43.4 tok/s against ~70 once its kernel was built. On the laptop, Qwen4
  35B now builds no kernel after the server is ready (before: 11 in a first long prompt, 3 in the first two requests
  at once). The first start after an update takes about 4 s longer there; the answers stay the same.

- **Alchemist (Arc A770): Qwen4's precise prompts ~19 % faster, generation ~3 % faster.** Two settings other Intel
  GPUs already use by default now apply to Alchemist too: the HC mixers run as int8 products (`ARC_HC_W8`) and precise
  mode's long chunks' gate / up go through decode + GEMM (`ARC_MOE_Q2_GEMM`). An owner's A770 with Qwen4 35B-A3B
  UD-IQ4_XS: a 4K prompt 809.8 -> 959.1 tok/s (+18.7 %). The one-token expert tile also takes 128 registers where it
  fits (`ARC_MOE_Q2F_GRF=fit`): generation 34.6 -> 36.7 tok/s. The answers are checked as on the other kinds (the
  register change bit for bit, the int8 mixers KL-checked against f32). `ARC_HC_W8=0`, `ARC_MOE_Q2_GEMM=0` and
  `ARC_MOE_Q2F_GRF=256` turn them back.
- **MoE models: `ARC_MOE_DN_QIN=1` drops one launch per MoE layer when generating (opt-in, same results).** The
  experts' down kernel quantizes its own input, so the separate `moe_quant` launch goes (Qwen3.6 35B: 632 -> 592
  launches a token). On the laptop the kernels end up slightly slower (+2 %) for 40 fewer launches, so it stays off
  until a discrete card measures it. It applies to down rows with a vector decoder (IQ4_XS, Q4_0, Q6_K, the IQ
  codebook types and others), not to K-quant down rows (Qwen4's UD files), padded experts (Flash Next, Inkling) or
  two-pass modes (Gemma 4, Flash Next precise).
- **The server: JSON output with `top_k` 0 is fast again, also when strings have length bounds (#145).** On a B580, a
  `json_schema` whose free-text string carried `minLength` / `maxLength` generated 1.37 tok/s at `top_k` 0 after .14's
  bounds fix (1.98 before it; 46-49 at `top_k` 40). Two changes:
  - the sampler now works as llama.cpp's does: it draws from the whole chain (penalties, top-k, top-p, min-p,
    temperature) and checks only the drawn token against the schema; only when that token is refused does it draw
    again from the tokens the schema allows. Greedy output is unchanged. With a fixed seed, sampled tokens can differ
    from earlier releases, as they would in llama.cpp. Tool calls are sampled the same way, and their count of
    corrected tokens (`constraint_fixed`) now counts drawn tokens the call refused. `ARC_JSON_FIRST=0` brings back the
    old order for both;
  - inside a string limited only by `minLength` / `maxLength`, a token of plain characters that fits the length still
    allowed is accepted without parsing the answer again (each token's length is counted once). Strings with a
    `pattern` or `format` are checked as before. The bounds are still enforced (`ARC_JSON_FREE=0` turns this part off).

  On the laptop (Qwen4 35B-A3B), `top_k` 0 with a bounded string went from 1.8 to 15.5 tok/s, and without bounds from 8.6 to 15.5; `top_k` 40 is unchanged. The B580 is still to measure.
- **Alchemist on older drivers: the prompt's expert kernel `moe_rg` no longer spills where the driver's compiler
  spilled it (#125).** zchef2k's A770 on Linux (compute runtime 26.05) printed `moe_rg` spilling at 256 registers,
  896 bytes a thread for Q4_K experts and 288 for Q5_K. When a driver says so, the engine now builds that kernel again
  with its tile in two halves (the form `ARC_MOE_RG_TH=8` asks for), half the sums live, and uses it if it spills less.
  The results are the same bit for bit. Drivers that don't spill it (Intel's 26.40 compiler, the Windows driver) keep
  the whole tile. On zchef2k's A770 (Qwen4 35B-A3B Q4_K_M, 4K prompt, measured A B B A) the prompt went from 703.7 to
  721.7 tok/s (+2.6 %), with the narrower form logged for both spilling forms (#151).
- **B-series cards: no more spills in MTP verification's `gemv_mt_v` (#121).** A Pro B60 on Windows printed 22
  forms of it spilling up to 1,920 bytes a thread in `runz --mtp --spill-scan`, all at 5 rows and 4-8 tokens. Those forms now get 256
  registers on Battlemage cards from the start, as `gemv_mt` got in .10. Normal runs already rebuilt them at 256 once
  the driver reported the spill, so speed and results don't change: each form is now built once instead of twice,
  and the scan comes out clean.
- **Arc 140T / 130T: Flash Next's precise mode avoids the same hang form in its PLE block (#127).** Its PLE matrices
  loaded as f32 rows unless the file stored them as BF16, and the prompt then ran them in the `hc_gemm_f32` form that
  hangs this GPU. There they now load as in fast mode, and the load's log says so. Untested on a 140T.

- **Arc 140T / 130T: Qwen4 with `--mtp` no longer hangs the GPU in `hc_gemm_f32` (#127).** In Qwen4's UD files the
  MTP block's mixer matrices are Q5_K, which loaded as f32 rows, the form that hung this GPU before. On these
  GPUs they now load as Q8_0, and the load's log says how many. Generated text is the same; only the drafts' own
  numbers move (acceptance within noise on the laptop).
- **B-series cards: the Q8_0 expert tiles on XMX get 256 registers from the start (#121).** A Pro B60 on Windows
  printed the form spilling 4,544 bytes a thread in `runz --spill-scan`. Normal runs already rebuilt it at 256 when
  the driver reported the spill, so speed and results don't change: it is now built once, and the scan is clean.

- **Qwen4 over 3 GPUs: the attention can be split by q-head (`ARC_TP_ATT_QSPLIT=1`, opt-in).** With 2 kv-heads its
  attention stayed whole on every one of 3 GPUs; now the q-heads go 4 / 4 / 8. Three Pro B50s: prompt +3.6 % at 4K
  and +11 % at 16K, generation +4.1 %. Opt-in, because the prompt path's same top token against one GPU is 97.9 %.
  Also fixed with it: a split GPU now builds its own attention plan when it holds fewer q-heads per kv-head than the
  model (before, such a GPU skipped its attention). Without the switch nothing changes. (#157, catduckgnaf)

- **A split model that gives up on a GPU now ends `runz` (#131).** After "GPU N does not answer: given up on",
  runz printed the error, but on Linux it could keep running at full CPU without exiting: one B50,
  `ARC_TP_OVERLAP=1` under `ARC_TP_SIM=1 --gpus 3`, killed by hand after 11 minutes. runz now ends right after the
  error with exit code 5, without the clean-up that can wait on the threads left behind. If anything still blocks,
  the process ends 20 s after the give-up. serverz is unchanged: the request gets the error, and the model is
  marked broken until it's loaded again.
- **Qwen4 in its default precise mode now batches several conversations (#151).** With 2 or more slots, `serverz`
  ran them one at a time, so total speed stayed flat (two A770s: 44.6 / 42.5 / 44.9 tok/s at 1 / 2 / 4 slots). Now
  the slots share each step, as the fast mode's already did. On the laptop, 4 slots give 1.73-1.80x the total speed
  of one. The output is the same bit for bit. Not yet with `--mtp`.

- **A split model now says when a GPU's part doesn't fit (#131).** `runz --gpus N` and `serverz --gpus N --ctx N`
  checked the context against the GPU's memory on one GPU and per layer-split stage, but not on the tensor split.
  On Windows an allocation past a card's memory still succeeds (the driver pages it to RAM), so a `--ctx` too large
  for a GPU ran far slower without a word. Each GPU whose part doesn't fit now gets a line with the context that
  would. `runz --must-fit` exits with code 6, as on one GPU. Nothing is refused; `--ctx auto` already fits.
- **`bench/gpu_sweep`: no false "differs" in its logits checks on MoE models that stream experts.** With `ARC_XCPU`
  on, the CPU computes the experts the GPU's cache misses, so the logits follow the cache's state and the same
  setting could hash differently from run to run (a Pro B50, #124). The sweep's logits checks now run with
  `ARC_XCPU=0`, except when the setting being checked is `ARC_XCPU` itself.
- **Split models on two or more A770s: no more GPU-to-GPU sums unless asked (#156).** On two A770s under Linux the
  first direct sums reset the whole host. The split now keeps the sums in host memory on Alchemist, and doesn't even
  time a direct copy there, unless `ARC_TP_P2P=1`; the start-up line says why. On other GPUs the direct path is
  chosen only when it times at least as fast as host memory (B-series pairs: within 2 %), no longer at 0.8x of it.
  The prompt-only direct split stays on Max stacks only. The numbers don't change: every path adds the same parts in
  the same order.

- **Alchemist: the decode attention no longer spills when set to 3 or more q heads a sub-group.** At 4 q heads
  (`ARC_ATTN_PLAN=gq=4`, as the sweep tries) `attn_fa` spilled 3.3 KB a thread on an A770 (#125). From 3 q heads it
  now runs its loops one row at a time, the form the B-series takes above 6, with the same results bit for bit.
  Above 4 q heads it spills either way, so Alchemist now takes at most 4 (a larger value is lowered, with a note).
  Alchemist's default, 2 q heads, doesn't change.
- **Copy drafting on the tensor split (`serverz --gpus N --mtp --copy-draft`).** The drafts come from the context, so
  the split only verifies them. Three Pro B50s: the 27B's code edit +14.5 %, Ornith 35B-A3B and summaries unchanged,
  the text the same as without it. (#140, catduckgnaf)
- **`ARC_TP_WEIGHTS=a,b,...`: the tensor split's shares by weight**, for GPUs with different memory or speed. Unset,
  the shares are as before, bit for bit. `runz --gpus N` also prints each GPU's weight bytes per block type. (#139,
  #137, catduckgnaf)
- **`runz --gpus N` builds the generation kernels before the timed runs.** The first run after a build had reported
  a fraction of the real speed (three B50s: 4.1 against 29.8 tok/s, the same median step). (#155, catduckgnaf)

- **Qwen4 and Flash Next over several GPUs by layers (`--split layer`).** They ran only with the tensor split before. On
  two A770s, one in a PCIe 3.0 x4 slot, generation went 16.9 -> 42.0 tok/s against the tensor split, whose sums per
  layer wait on the slow link. The same logits as one GPU, bit for bit. (#151, lact-lab)
- **`runz --spill-scan` on the tensor split (`--gpus N`):** every shard's kernel forms and the multi-GPU sums' are
  scanned too. (#153, catduckgnaf)
- **The contributor kit's spill scan also runs with `--mtp`** on models with an MTP head, so drafting's own kernels are
  scanned. Its first run found the B-series verification spills fixed below. (#154, catduckgnaf)
- **`ARC_TP_SIM=1` with `--split layer`:** each simulated stage's expert cache now gets its share of the one GPU's
  memory, as the tensor split's shards do. (#152, lact-lab)
- **B-series cards: drafting's verification step without spills.** The GEMV that checks MTP drafts spilled 960-2,304
  bytes a thread on a Pro B50 when it handled 15 or more rows x tokens at once. It is now built with 256 registers
  there, at once instead of once at 128 and again after the spill. Bit for bit.
- **Qwen4: faster generation at long context.** Past 2,048 keys, Qwen4's sparse attention reads only the key blocks it
  selected. Its decode attention now shares out those blocks among the GPU's threads, instead of splitting every key
  evenly. On the laptop the attention at 32K takes 26-31 % less time, and precise-mode generation is ~3 % faster. GPUs
  with many more threads should gain more. `ARC_ATTN_PLAN=qsl=0` restores the earlier split.
- **XMX GPUs: dense models start faster.** The start-up check that compares XMX against DP4a no longer builds and runs
  the MoE expert tiles for models without experts, which never use them. On a B580 one of those tiles spilled
  registers at every start. A MoE model loaded after a dense one in the same server still runs its own check.

- **Qwen4: the decode attention's second step.**
  - Short contexts (up to 2,048 keys, where every key is read) now split their keys across the GPU too. On the laptop
    that cuts the attention at 512 keys by a third.
  - The step that merges the splits' results in precise mode is a third faster at 32K, with the same results.
  - Selecting each token's key blocks takes fewer instructions.
  - Split models get `ARC_ATTN_PLAN=qsh=N`, opt-in: each GPU's own split target. Use it if a split model's generation
    got slower with the new decode attention (two A770s, #151); 128 gives the earlier split's count there.

- **Arc 140T / 130T: prompt GEMMs without spills.** The 140T preset's XMX GEMM now uses 256 registers except for its
  H8R layout, where 128 fits; the other layouts spilled 1,568-9,984 bytes a thread with 128. Bit for bit.
- **Faster prompts for IQ3-class weights on Xe-LPG, the 140T and Alchemist without `--act` int8 rows.** Their DP4a GEMM
  now works on 8 tokens a step instead of 16: no spill with the newer compilers, and on the laptop the 27B (`--act256`)
  prompt went from ~110 to ~130 tok/s. Bit for bit.
- **New, opt-in: a 25 % smaller KV cache (`ARC_KV_V4R=1`).** The cache's values (V) are rotated and stored in 4 bits
  instead of 8, for the Qwen 3.5 / 3.6 / 3.8 models and Qwen4's fast mode. More context fits in the same memory, and
  long prompts' attention is ~11 % faster. It costs some accuracy (the 35B-A3B's KL 0.004 -> 0.009), so it stays off
  by default. Saved sessions record it and refuse to load with the other setting.
- **Arc 140T / 130T (Arrow Lake H): generation ~48 % faster.** The engine now hands the GPU its kernels in recorded
  lists of up to 64 by default (`ARC_BATCH=64`), as on Alchemist cards. Kernels sent one at a time left this iGPU
  idle 13-15 ms of each ~70 ms token. An owner's 140T on Linux with Qwen4 35B-A3B: generation 14.1 -> 21.2 tok/s, a
  512-token prompt +7 %. The same kernels run in the same order, so the answers are the same bit for bit. Measured on
  Linux; Windows gets the same default. `ARC_BATCH=0` turns it off.
- **Arc 140T / 130T: Qwen4's precise prompts ~57 % faster, fast-mode generation ~20 % faster.** Q4_K / Q5_K experts
  now take the faster expert kernel there too (`ARC_MOE_RG_KQ`, KL-checked as on the other kinds), and the expert
  kernels for 1-8 tokens use 128 registers. An owner's 140T: a 4K prompt 203 -> 319 tok/s; fast-mode generation
  13.2-14.8 -> 16.6-17.3 tok/s. `ARC_MOE_RG_KQ=0` / `ARC_MOE_SMALL_GRF=256` turn them back.
- **B-series: the attention ~27 % faster in long prompts.** The attention reads value rows in two block reads (the
  plan's `vb`), as on the iGPUs. A B580 owner's 16K prompt: attention 4.86 -> 3.55 s. Bit for bit. `ARC_ATTN_PLAN=vb=0`
  turns it off.

- **Lunar Lake (Arc 140V / 130V): Qwen4's precise prompts about twice as fast.** Two settings that other Intel GPUs
  already use by default now apply to Lunar Lake too: Q4_K / Q5_K experts go through the faster expert kernel
  (`ARC_MOE_RG_KQ`), and the HC mixers run as int8 products (`ARC_HC_W8`). An owner's 140V with Qwen4 35B-A3B
  UD-IQ4_XS: a 4K prompt 147.0 -> 304.2 tok/s. Both were measured on 12-08 but not switched on then. Accuracy is
  checked as on the other kinds (KL against f32). `=0` turns either off.
- **Lunar Lake (Arc 140V / 130V): MoE prompts ~13 % faster, generation ~3 % faster.** The kernels that run a
  prompt's experts (`moe_rg`, and the per-tile kernels' prompt tiles) and precise mode's one-token expert tile now use
  128 registers on Lunar Lake instead of 256. They need no more than 128 there, so the larger register file only halved the threads each core runs. An
  owner's 140V with Qwen4 35B-A3B: a 4K prompt 195.5 -> 221.6 tok/s, generation 27.3 -> 28.1 tok/s. The answers are
  the same bit for bit. `ARC_MOE_RG_GRF=256` and `ARC_MOE_Q2F_GRF=256` turn them back.

- **B-series and other 16-lane cards: the prompt GEMMs that spilled now don't.** The XMX prompt GEMM is built with
  128 registers a thread on these cards. For four weight layouts, and for two expert tiles, that was too few: they
  spilled 768-4,288 bytes a thread on a Pro B60, a B580 and a B50. Those forms now build with 256, and every other
  form keeps 128. A B60's and a B580's 27B prompt with them at 256: pp4096 +2.4 % and +1.9 %. The answers are the same
  bit for bit. `ARC_GEMM_GRF=128`, `ARC_MOE_GRF=128` or `ARC_GRF` still choose by hand.
- **iGPUs and Alchemist: three more spill-free forms.** In Qwen4's precise mode, the one-token GEMV at 2 rows a
  sub-group (Q5_K, Q4_K, and Q6_K's gemv_v) spilled on the 140T and the 125H; those forms now take 256 registers. So
  do the 125H's Q3_K / Q5_K one-token down tiles when the experts are not behind the expert cache. Bit for bit.
- **`bench\gpu_sweep` `-Grf`: a kernel that spills at 128 is no longer a 128 winner.** One kernel name covers several
  forms, and the per-kernel list could pick 128 for one that spilled there (the 140T's `moe_gateup_q`, 1.8-2 KB a
  thread). Such kernels keep their defaults, and the sweep lists them.
- **No register spills on any driver: a kernel that spills at 128 registers is rebuilt at 256 (`ARC_SPILL_REBUILD`,
  on by default).** Whether a kernel spills depends on the driver's compiler, so a form that is clean with one driver
  can spill with another. The engine now reads the driver's own spill count for every kernel it makes at 128 registers.
  When it is not 0, the engine builds that kernel again at 256 and uses it, and the log says so in one line. The
  answers are the same bit for bit. A kernel that still spills, or was built at 256 already, takes a narrower form
  where one is listed: so far IQ3-class weights' DP4a prompt GEMM, 8 tokens a step instead of 16, which spilled on a
  140T's Linux driver. `ARC_SPILL_REBUILD=0` turns both off.

- **Qwen4 / Flash Next generation faster again: one launch fewer a layer (`ARC_HC_LFUSE`, on by default).** The
  combine after each layer's FFN block is now done inside the next layer's first mixer. That is the same kernel form
  that already did the attention block's combine inside the FFN mixer. A token takes 814 launches instead of 852. The
  answers are the same bit for bit. The laptop: 15.3 -> 16.2 tok/s (A B B A, 128 tokens). `ARC_HC_LFUSE=0` turns it
  off; the owners' runs decide the default per GPU kind.

- **Long prompts resume near where they change, on DeltaNet models (#147).** Qwen4 and the other models with DeltaNet
  layers can resume a cached prompt only where their recurrent states were kept. That was the system prompt's end and
  the turn starts, so a request that shared a long start with the last one past the system prompt processed all of it
  again. Examples: a classifier whose conversation changes at its end, or an agent's user message that grows. The
  server now also keeps those states in host RAM at the chunk boundaries of a long prompt, and such a request resumes
  at the last one before it diverges. Qwen4 35B on the laptop, a 10K-token system prompt and a user message growing by
  ~900 tokens a request: the sixth request answered after 9.0 s instead of 31.8 s. The answers are the same token for
  token, log-probs included. Up to `ARC_PROMPT_CKPT_GB` of RAM (default 1, all slots together; 0 turns them off);
  73 MiB a checkpoint for the 35B. The RAM is planned at load: an automatic RAM tier for the experts is that much
  smaller, and the budget is capped to the RAM left after the load, as its load line says ("prompt checkpoints: up to
  X GiB of host RAM"). The request's log line says how many it holds.

- **MoE models from the SSD: long prompts keep the RAM tier's experts (#123).** With the GPU's expert cache and the
  RAM tier together short of every expert, a full tier evicted the expert demoted longest ago for each new one. A
  prompt chunk sweeps the layers in order and touches nearly every expert, so that evicted exactly what the next chunk
  needed: a B580 read about 7 times the shortfall each chunk. Now a full tier keeps what it holds during prompt chunks;
  generation still evicts oldest first. In a simulation of a 15K-token prompt and 256 tokens on Qwen3.6 35B (a 22 %
  cache, a 63 % tier), the SSD reads fell 41 % (the prompt's 45 %), and generation's stayed as low. Answers are the same
  bit for bit. `ARC_XTIER_SCAN=0` restores the old rule. Discrete cards only: iGPUs have no RAM tier.

- **Qwen4: the request's system message is cached again (#147).** Qwen4's template opens with its own system turn (the
  effort line and the tools), and the request's system / developer messages follow as system turns of their own. The
  server ended the system prompt after the first of them, about 13 tokens, so a long system message was processed
  again on every request: an agent harness's 46K-token classifier prompt took 115 s each time. A run of system turns
  now counts as one system prompt; its snapshot and its prefix file cover all of it. The other models' templates
  write a single system turn, so their cut is unchanged.
- **CPU experts (`ARC_XCPU`) say when they can't run (#146).** The switch is on by default on the B-series, but the CPU
  has no kernels yet for Q3_K / Q4_K / Q5_K / Q6_K experts, so on Q3_K_M / Q4_K_M MoE files it did nothing, and
  nothing said so. The load now prints, for example, "CPU experts (ARC_XCPU): off for 40 of 40 layers: no CPU kernel
  for Q3_K, Q5_K". Since the next entry, the K-quants have kernels and the line names only what is left.

- **CPU experts for K-quant MoE files (#146).** `ARC_XCPU` now has AVX2 kernels for Q2_K, Q3_K, Q4_K, Q5_K and Q6_K
  experts, read from the GGUF or from the RAM tier's copies, so Q3_K_M / Q4_K_M MoE models get the CPU's help on
  B-series cards too. A test with no model checks each type against the reference dequantization (`test_cpu_kquants`).
  Qwen4's precise mode now runs both of its passes on the CPU as well. One pass, the rule for other models, put its
  top token below 98 % of the reference's on the laptop. `ARC_XCPU_Q2=0` / `1` still decides for every model.
  The laptop, every expert-cache miss on the CPU: KL against f32 0.0038 (prose) / 0.0014 (code), the same top token
  99.1 / 100 %; 0.44 ms an expert on 9 threads.

- **A register-file sweep for every kernel: `ARC_GRF` and `bench\gpu_sweep -Grf` (a test, no default changes).**
  - `ARC_GRF=all=128` or `all=256` builds every kernel at that register file. `ARC_GRF=attn_q8=256,moe_gateup_q=128`
    does it for the named kernels only. Either wins over the family switches (`ARC_MOE_GRF` and the others). A start-up
    line names the overrides.
  - Failsafes:
    - 256 is ignored on Xe-LP, which has no such mode: a log line, not an error.
    - A kernel whose launch needs a bigger work-group than its overridden build allows goes back to its own build,
      with one warning a kernel name. With a list the own build is kept ready; with `all=` it is made only when a
      launch is refused (nothing extra built where every launch fits), and given the arguments set so far. Checked on
      the 125H by capping that limit to 64 for a test: 8 kernels went back, the 9B's logits the same as the defaults'.
    - The spill warning still names every build that spills, so the log of an `all=128` run lists each kernel that
      spills at 128 on that GPU. Owners' logs so far: `gemm_x8` (TM 32, CG 2) at 128 and `attn_fa` (FA_QSA) at 256;
      on the laptop's 125H `attn_fa` and `gdn_recur` at 128.
  - The same logits with and without it on the laptop's 125H: the golden prompt at the defaults, all=128 and all=256
    for Qwen4 35B (precise, fast, MTP), the 27B, the 9B and Qwen3.6 35B.
  - With `ARC_GRF` set, runz's `--prof` lists the kernels behind each row (`grf-names`).
  - `bench\gpu_sweep.ps1 -Grf` (`.sh --grf`) runs it per model and mode:
    - pp4096, pp16384 and 64 generated tokens;
    - the defaults, all=128 and all=256 in A B B A order, profiled;
    - a table of which register file each kernel wants;
    - a confirming A B B A of the winners' mix against the defaults.
    It writes every run's output to one file per GPU. The owners' files decide each kernel's default per GPU kind:
    256 must beat 128 to be chosen.
  - `bench\gpu_sweep` (every mode, not only `-Grf`) now runs runz from the repository root, so it works when started
    from another folder; before, every run there failed with "cannot open zero/kernels/gemm.cl". A run that fails
    with the defaults now says so and skips that model, instead of printing a table of zeros.

- **Qwen4's precise mode: the MoE down projection of long prompts through decode + GEMM, opt-in
  (`ARC_MOE_Q2_DOWN=1`).** With `ARC_MOE_Q2_GEMM` (the default on Meteor Lake and the 140T), the Q4_K / Q5_K down
  projection now has its own decode + GEMM form, which keeps the K-quants' mins (the old attempt without them gave KL
  0.0104). The laptop: `moe_down` about 27 % less GPU time, the whole 4K prompt about 1.7 % faster, KL 0.0057 / 0.0033
  (prose / code) against moe_rg's 0.0035 / 0.0018. Off by default until an owner measures it. Costs about 4 MiB of
  VRAM with the switch. Also tried and not taken: the one-token Q4_K down at 128 registers (slower; see
  docs/kernel-limits.md).

- **Meteor Lake and the 140T: precise mode's MoE generation builds its one-token expert tile at 128 registers
  again.** Since 2026-12-08 that tile (`moe_gateup_q` / `moe_down_q`, one token) was built at 256 registers on
  every GPU. On these 32-byte-register kinds that halves the threads, and the tile uses only about 100 registers.
  The 128 build is now the default there, for the expert types that spill nothing at 128 with the owners' compiler
  (Qwen4 35B's IQ4_XS gate / up, for example; its Q4_K down stays at 256). The laptop's 125H, Qwen4 35B-A3B
  UD-IQ4_XS: `moe_gateup` 443 / 441 -> 411 / 406 ms over 64 tokens, generation about 1 % faster. Bit for bit.
  Every 256-register form tried instead was slower: reads ahead, byte-pair tables, shuffles
  (docs/kernel-limits.md). The 140T follows the 125H until its owner measures it (#127).
  `ARC_MOE_Q2F_GRF=256` brings back the 256 build; `=fit` takes the 128 build on other GPUs.

- **The B390: long Qwen4 prompts about 7 % faster by default (#126).** Attention's value rows are read as sub-group
  block reads (`ARC_ATTN_PLAN`'s `vb`, bit for bit) on Xe3-LPG too. gee456's B390, Qwen4 pp16384 A B B A:
  409 / 390 -> 434 / 423 tok/s. `ARC_ATTN_PLAN=vb=0` turns it off.
- **The Arc 140T: Qwen4's precise prompts about 11 % faster by default (#127).** The three forms its owner measured
  together are now the 140T's defaults: the mixers' rows in int8 (`ARC_HC_W8`), precise mode's long chunks' gate / up
  through decode + GEMM (`ARC_MOE_Q2_GEMM`) and attention's value rows read as block reads (`ARC_ATTN_PLAN`'s `vb`).
  tof06's 140T, Qwen4 precise pp4096 A B B A: 177.2 / 178.9 -> 196.9 / 197.7 tok/s. `=0` (`vb=0`) turns each off.

- **The server: sampling without top-k, and JSON-constrained output, cost less a token (#145).** The texts are the
  same as before, token for token.
  - With `top_k` 0 (or below 0), the sampler sorted the whole vocabulary each token. It now radix-sorts the logits
    alone and gives ids only to the tokens it can draw, when no two of those have equal logits (otherwise it takes the
    old path). The sum it divides by is added in the same order, so the draws are the same. The constrained sampler
    (`sample_allowed`) does the same without top-k.
  - Inside a JSON string value bound by no `pattern`, `format`, `maxLength` or `allOf`, a token made only of plain
    characters (no quote, backslash or control byte; whole UTF-8) is accepted without running the checker. Any other
    token is judged by what follows its plain start, once per distinct rest a step. `ARC_JSON_FREE=0` turns this off.
  - On the laptop (Qwen4 35B-A3B IQ4_XS, 120 tokens): `top_k` 0 13.7 -> 16.3 tok/s; `top_k` 0 with a `json_schema`
    4.9 -> 8.1 tok/s; `top_k` 40 unchanged (17.6).

- **`--prof` counts bytes and operations for the biggest prompt kernels too.** `moe_gateup` and `moe_down` (every
  per-tile, `moe_rg` and `moe_gemm` form, from the chunk's slots per expert), `attention` (every route: the int8
  ones, XMX included, and the float ones), `hc_gemm_f32` and `h8_decode` now print MB a call, GB/s and the share of
  bandwidth, and the products' TOPS with their share of the peak. Together they were 63-78 % of a Qwen4 prompt with
  no counts. Float kernels print TFLOPS against a measured f32 peak (a probe at the first profile, `f32_peak`); f16
  products on XMX count against half the int8 XMX peak; the note above the table names the peaks. Profiling only: the
  logits are unchanged.
- **MoE models on discrete cards: the RAM tier wastes less room in files with two record sizes, and its size is
  safer (#133).**
  - Where a file's expert records differ by at most an eighth (StealthDrifter's 35B Q3_K_M: 1.38 and 1.51 MB), each
    record in the tier now takes a slot of the larger size. Any freed slot then fits any expert, and no gaps are left
    when the mix of sizes changes. In a model of their B580's tier, idle room went from 0.76-1.26 GB to 0.32 GB and
    evictions from 3,157 to 0. Records further apart are placed so they leave no gap too small for a record. Files
    with one record size are unchanged.
  - `--expert-ram-gb` / `ARC_XRAM_GB` above the RAM free at load less 2 GiB is lowered to that, with a line: his
    7.5 GiB with 6.9 GiB free made Windows page out (now 4.9 GiB). Their 8.5 GiB with 11.0 GiB free stays as it is.
  - The automatic size is no larger than the experts the GPU's cache does not hold plus room to pack them, so RAM the
    tier would never use stays free. A line says how far short the tier is when RAM is short.
  - The session's end line now shows the slot size and its padding, and which part of the waiting records is free
    room.

- **MoE prompts on the Arc A770 / A750 / A580 and the 140T: the expert GEMMs on XMX in wide tiles (opt-in, same
  output, bit for bit).**
  - `ARC_MOE_XW8=1` runs the expert tiles of prompt chunks (after decode_w8) in a new 8-lane XMX kernel,
    `moe_xw8.cl`: 16 tokens × 32 columns a sub-group for the layout with one scale per 32 values, 16 × 16 for the
    per-16 layout. `ARC_MOE_X8`'s tiles are 16 × 8, so each activation load now feeds 2-4 times the columns.
    `ARC_MOE_XW8=16` takes 16 columns for both layouts, for an A B.
  - The sums are added in the same order as in the DP4a tile kernel: checked at start bit for bit against it, per
    layout, with and without SwiGLU; a difference keeps the other kernels and says so.
  - On the 140T, where XMX stays off for Qwen4's dense GEMMs, the switch alone is enough: these tiles are checked and
    used by themselves, the dense GEMMs staying on DP4a.
  - Which Qwen4 chunks take them: fast mode's long chunks (gate / up and down); in precise mode, gate / up only with
    `ARC_MOE_Q2_GEMM=1` on the 140T and Alchemist (its default on Meteor Lake only); the rest stays on moe_rg.
  - 256 registers without spills (ocloc 26.40 on dg2-g10, arl-h and, emulated, mtl-h).
  - Off until an A770 or a 140T measures it (`bench\gpu_sweep` row `ARC_MOE_XW8`). Without the switch nothing changes.
  - The line for XMX expert switches set on a GPU where XMX is off now names `ARC_MOE_XW8` too.

- **Fixed (#144): JSON answers now keep to what llama.cpp enforces (string lengths, patterns, integer bounds, allOf,
  prefixItems, four formats), and a schema keyword that cannot be enforced gets a 400 instead of being ignored.**
  - `response_format` `json_schema`: a string's minLength / maxLength (counted in characters of the decoded string, so
    `\n` or `é` is one) and its `pattern` are enforced while the answer is written, in arrays, anyOf and `$ref` too.
    At maxLength only the closing quote may come; a string that could no longer match its pattern (within maxLength)
    is never begun. Until now they were ignored: a 4,000-character prose field ran to the token limit, and a
    `record_` pattern took `actor_0003`.
  - Also enforced now: an integer's minimum / maximum / exclusiveMinimum / exclusiveMaximum, allOf, prefixItems, and
    `format` `date` / `time` / `date-time` / `uuid` with llama.cpp's grammars. Strings are valid UTF-8: a model could
    spell a pattern's word in overlong byte forms before.
  - Keywords beside a `$ref` or an anyOf / oneOf (`"$ref": ..., "maxLength": 2`) are enforced as well.
  - `pattern`: literals, `.`, classes, `\d \w \s`, groups, `|`, `? * + {m,n}`, `^ $` at a top-level branch's ends
    (`^a|b$`: starts with a, or ends with b), checked without backtracking; at most 4,096 bytes and 64 nested groups,
    so a client's pattern cannot exhaust the server's stack. Lookarounds and backreferences get a 400, as do other
    formats, minimum / maximum on numbers, uniqueItems and the other keywords not enforced; annotations (`title`,
    `description`, `examples` and so on) are accepted. A tool's parameters are not refused: what can be enforced is,
    the rest is named in one log warning a request. The list: [docs/server.md](docs/server.md).
  - Cost: a check of a candidate token in a 1,500-character string took 2.0 us with no bound, 5.9 us with maxLength
    and 9.6 us with a pattern too (the CPU, `bin\test_json.exe`). Answers without a schema are unchanged.

- **Arc 140T / 130T: `ARC_HC_Q8EXACT=0` is no longer taken (#127).**
  - On an owner's 140T on Linux, Qwen4's f32 mixer rows lost the GPU twice during prompts. That GPU now keeps the
    exact Q8 rows, which give the same sums, and says so in one line. Other GPUs are unchanged.
  - The cause is open. That run held ~1 GiB more GPU memory and had less RAM free, so memory pressure is as likely
    as the f32 rows themselves.

- **MoE prompts on B-series and Xe2 / Xe3 GPUs: the XMX expert kernel can take 32 or 64 tokens a tile (opt-in, same
  output, bit for bit).**
  - With `ARC_MOE_RG_TM=32` or `=64`, each expert weight row is decoded once for 32 or 64 tokens instead of once per
    16, where the experts already run on XMX straight from their raw rows (`ARC_MOE_RG_XMX`).
  - The same logits bit for bit; no register spills with the users' compiler on any of those GPUs. Off by default
    until the cards' owners measure it.

- **B-series on Linux: Qwen4 / Flash Next precise mode's attention without register spills (same output, bit for
  bit).**
  - At 8 query heads per sub-group (the Linux default on B-series cards since 2026-12-07), the float attention kernel
    spilled registers to memory. It now walks its keys and values one row at a time there and spills none. Speed to
    be measured by the owners; `ARC_ATTN_PLAN=u1=0` gives the old form.

- **Qwen4 / Flash Next precise mode: attention 27 % faster in long prompts on Meteor Lake iGPUs (same output, bit for
  bit).**
  - The float attention kernel now reads each value row as two sub-group block reads instead of one 16-value read a
    lane. The laptop's 125H, Qwen4 35B-A3B UD-IQ4_XS precise, 4K prompt: attention 2,581 -> 1,889 ms, 272 -> 287 tok/s.
  - Other GPUs try it with `ARC_ATTN_PLAN=vb=1`; `vb=0` gives the old form.

- **MoE models on discrete cards with a RAM tier: the tier no longer leaves room idle in files whose experts come in
  several sizes (#133).**
  - A free spot in the tier can now take an expert of any size, where before it waited for one of its own size while
    experts of another size were dropped and read from the SSD again. On StealthDrifter's B580 with the 35B Q3_K_M,
    about 0.7 GB of a 7.5 GiB tier sat unused that way.
  - The session's end line now also shows the tier's free space and how many experts sit in both the GPU's cache and
    the tier.
  - Same output. To be measured on the owners' cards.

- **Qwen4 / Flash Next prompts faster on Core Ultra (Meteor Lake) iGPUs: `ARC_HC_W8` is now on by default there.**
  - The mixers run as int8 GEMMs instead of f32. Qwen4 35B-A3B UD-IQ4_XS, 4K prompt: the laptop's 125H precise +10 %,
    fast +7.6 %; another 125H (#129) precise 183.3 -> 199.4 tok/s, its mixers 4,053 -> ~580 ms.
  - KL against f32 stays within the limits: precise 0.0035 prose / 0.0018 code (0.0044 / 0.0013 without it), fast
    0.018 / 0.020 (the same as without it). `ARC_HC_W8=0` gives the old output.

- **Qwen4 precise mode's long prompts 17 % faster on Meteor Lake iGPUs (same output, bit for bit).**
  - In prompt chunks of 1,280+ tokens the experts' gate / up projections are decoded once per group of experts and run
    through the int8 GEMM in two passes, instead of decoding the experts again for every 16 tokens. The laptop's 125H,
    Qwen4 35B-A3B UD-IQ4_XS, 4K prompt: 238 -> 279 tok/s. `ARC_MOE_Q2_GEMM=0` turns it off, `=1` tries it on other
    GPUs.

- **B-series, Lunar Lake, Panther Lake: the prompt's weight decode (decode_w8) without spills.**
  - Its loops over a weight block are now unrolled on these GPUs. Before, the block's copy sat in slow private
    memory (Q4_K, Q2_K, Q6_K, IQ4_XS and Q4_K with mins), with 128 or 256 registers alike.
  - Same output bit for bit. Speed to be measured by the owners. `ARC_W8SB_UNROLL=0` gives the old form; `=1` tries
    it on other GPUs.

- **A770 / A-series and Arc 140T: MoE expert kernels without register spills in short prompt chunks and MTP.**
  - With the drivers those GPUs' owners use (26.40), the expert kernels for 2-8 tokens at a time spilled to memory
    (an A770's logs: 1,024-1,696 bytes a thread), mostly in K-quant expert types (Q3_K-Q6_K) and in every type's
    8-token down projection. They now build with 256 registers there, where none spill.
  - Same output bit for bit. Speed to be measured by the owners.
  - New switch `ARC_MOE_SMALL_GRF=256` / `128` to try it on other GPUs or turn it off. Not the default on Core Ultra
    (Meteor Lake) iGPUs: 4 % slower on the laptop's 125H.

- **Faster MoE prompts by default on the Arc B-series and Xe3 (B390 / Panther Lake).**
  - B-series (B60 / B580 / B70): `ARC_MOE_RG_KQ`, `ARC_MOE_RG_XMX`, `ARC_MOE_RG_FOLD` and `ARC_HC_W8` are now on by
    default. A B60's Qwen4 35B-A3B UD-IQ4_XS precise 4K prompt: 447 -> 1,110 tok/s (2.5x, A B B A); a B580's expert kernels at 4K 5,767 -> 2,964 ms, its mixers 900 -> 231 ms.
  - Xe3 (B390 / Panther Lake): `ARC_MOE_RG_KQ` and `ARC_HC_W8` on by default. A B390's 4K prompt 276 -> 497 tok/s.
  - KQ and HC_W8 change the output slightly (KL within the limit, 0.0044 and 0.0038 against f32); XMX and the fold
    are bit for bit. Each switch set to 0 gives the old path.
  - XMX in place of the full expert decode + GEMM (models such as Qwen3.6 35B at 1,152+ token chunks) stays opt-in
    with `ARC_MOE_RG_XMX=1`: a B70 measured it slower in November.

- **New, opt-in: `ARC_MOE_RG_TH=8` for the Arc 140T and the A770 / A-series to try on MoE prompts.**
  - The MoE expert kernel works on half its tokens at a time, so its sums fit in the registers. With the compiler
    those GPUs use, it otherwise spills to memory in many expert types (IQ4_XS, IQ2_S, IQ3_S, IQ3_XXS among them).
  - Same output bit for bit. 18 % slower on the laptop's Core Ultra 5 125H, which does not spill without it, so it is
    off by default; it becomes the default on a GPU where its owner measures it faster.

- **MoE prompts on XMX for Unsloth's UD files too (B-series, Lunar Lake, Panther Lake), opt-in:
  `ARC_MOE_RG_KQ=1 ARC_MOE_RG_XMX=1`.**
  - Expert matrices in Q4_K / Q5_K can now run on XMX. Before, one such matrix in a layer (Qwen4 35B-A3B
    UD-IQ4_XS's down projection) kept the whole layer off XMX.
  - New, opt-in: `ARC_MOE_RG_FOLD=1` runs Qwen4's two passes over the experts in one launch per matrix (7 launches a
    layer -> 3). Slower on the laptop's iGPU without XMX; for B-series owners to measure with XMX.
  - Same output bit for bit. Speed to be measured on a B60 / B70.

- **MoE prompts faster on the A770 / A-series and on Core Ultra iGPUs without XMX (Meteor Lake, Arrow Lake-S / U):
  `ARC_MOE_RG_KQ` is now on by default there.**
  - Layers whose experts include Q4_K / Q5_K matrices (Unsloth's UD files, such as Qwen4 35B-A3B UD-IQ4_XS) now take
    the faster expert kernel there.
  - Qwen4 35B-A3B UD-IQ4_XS, precise mode, 4K prompt: an A770 592.8 -> 771.7 tok/s (+29.5 %, #125); the laptop
    (Core Ultra 5 125H) 160 -> 197 tok/s (+23 %).
  - Not bit for bit: KL 0.0044 prose / 0.0013 code against f32, within the limit. `ARC_MOE_RG_KQ=0` gives the old
    output; `=1` turns it on for other GPUs.
- The start no longer prints the f32 mixer line when `ARC_HC_W8=1` is taken.

- **Qwen4 / Flash Next precise mode: the mixers of a prompt chunk as int8 GEMMs, opt-in: `ARC_HC_W8=1`.**
  - Precise mode ran the mixers (`hc_down` / `hc_up`, 160 GEMMs a 4K prompt) with f32 FMAs: 14 % of a 4K prompt's
    time on the laptop. With the switch they run as int8 dot products on the exact int8 rows the model already keeps,
    the inputs in two passes (their int8 values, then their rounding error).
  - The laptop (Core Ultra 5 125H), pp4096: 167 -> 179 tok/s (+7 %); the mixers 3.35 s -> 1.55 s.
  - Accuracy stays inside the limit: KL 0.0038 prose / 0.0017 code against f32 (0.0023 / 0.0012 without it), the
    same top token 99.1 % / 100 %. Off by default: the same output bit for bit without it.

- **Qwen4 / Flash Next precise mode: prompt attention on XMX, opt-in: `ARC_QSA_FX16=1`.**
  - Precise mode's prompt attention ran in f32 without XMX on every GPU. With the switch, discrete Arc B-series cards
    and 16-lane XMX iGPUs run it as flash attention in f16 on XMX (f32 sums).
  - Accuracy stays well inside the limit: KL 0.0035 prose / 0.0013 code against f32 (0.0023 / 0.0012 without it).
  - Speed to be measured on a B60 / B70. `ARC_QSA_FX16=2` runs it emulated on any GPU (checks only, slow).

- **Fixed: a register spill in Qwen4 / Flash Next's precise-mode attention on the Arc 140T, the A770 and DG1.**
  - The 140T printed "kernel attn_fa spills 2592 bytes per thread" (#127).
  - The kernel now takes 2 query heads at a time on these GPUs (1 on DG1) instead of 4: no spills there.

- **Fixed: register spills in the prompt GEMM on discrete Arc B-series cards, for Q4_K / Q5_K weights.**
  - A B60 printed "kernel gemm spills 1024 / 1920 / 2176 bytes per thread" (#121).
  - Those forms now process fewer tokens a step at the 128 registers these cards use, as the iGPUs already do.
  - Same output bit for bit.

- **Qwen4 / Flash Next generation a little faster on every GPU: `ARC_HC_CFUSE` is now on by default.**
  - The combine after each attention block runs inside the next mixer, one launch fewer a layer.
  - A B60: 52.54 -> 53.21 tok/s (+1.3 %); the laptop: +5 %. Same output bit for bit.
  - `ARC_HC_CFUSE=0` turns it off.

- **Fixed: a register spill in precise mode's generation on MoE models with Q4_K / Q5_K / Q6_K experts.**
  - The gate / up expert kernel for a single token was built with the small register file and spilled on Intel iGPUs
    (Core Ultra) and the A770. The laptop printed "kernel moe_gateup_q spills 896 bytes per thread".
  - It now uses the large register file, as larger tiles and the down projection already did. No spills on any GPU
    family.
  - Bit for bit the same output. Generation speed on the laptop: unchanged within noise (Qwen4 precise and `--mtp`).

- **Faster Qwen4 prompts from Unsloth's UD files, opt-in: `ARC_MOE_RG_KQ=1`.**
  - The UD files mix Q4_K / Q5_K into the experts (Qwen4 35B-A3B UD-IQ4_XS: the down projection is Q4_K). The
    prompt's faster expert kernel (moe_rg) didn't take those types, so every layer fell back to the slower per-tile
    kernels. Owners measured ~450 tok/s on a B60 against 818-1,085 for files whose experts it takes.
  - With the switch, moe_rg takes Q4_K and Q5_K too, with their mins.
  - The laptop's 125H, Qwen4 UD-IQ4_XS, 4K prompt: 157-162 -> 196-198 tok/s (+23 %). Generation unchanged.
  - Accuracy: KL-checked, not bit for bit (another order of sums). Against the f32 reference over 480 tokens, precise
    mode 0.0023 -> 0.0044 on prose and 0.0012 -> 0.0013 on code; fast mode stays at its level (0.018-0.021).
  - Off by default until B60 / B580 / A770 owners measure it.

- **A new probe, `bin/gemv_grid`, in both packages.**
  - Generation's matrix reads (the GEMVs) reach only part of a card's bandwidth. On a B60 the 27B's gate reads at
    ~300 GB/s of 456, even with the decode taken out.
  - The probe reads a matrix of the same shape with no decode at all. It compares a plain stream with the GEMV's way
    of splitting the matrix (rows per sub-group, work-group size).
  - That shows whether the split itself loses bandwidth or the GEMV's reads within a row do.
  - Run: `bin\gemv_grid.exe` (Linux: `bin/gemv_grid`); `--rows` / `--row-bytes` for another matrix.

- **Fixed: on Linux, `bench/gemv_probe.sh` couldn't measure the card's read rate or name the GPU.** `build.sh` and
  the Linux package now include `membw_probe` and `clinfo`, as the Windows package does. Without them the probe
  skipped its read-rate rows and its header said "GPU ?, driver ?, 0 EUs" (#121). `membw_probe` also compiles on Linux
  now: it used a Windows-only aligned allocation.

- **Linux integrated GPUs keep more RAM free, and the expert cache never takes RAM that isn't there (#127).**
  - On Linux, an integrated GPU's memory is system RAM. An Arc 140T lost the GPU twice with only 2 GiB of RAM left
    to the system.
  - The plans now keep max(4 GiB, 1/8 of the RAM) free, up from max(2 GiB, 1/16). The GPU gets that much less, so
    `--ctx auto` and the expert cache get less: a 16-GB machine with ~12 GiB free gets an 8-GiB share instead of 10.
  - The expert cache is checked against the RAM available when it is allocated. If other programs, or a run before
    that hasn't returned its memory, took RAM since the load, the cache shrinks and a line says so.
  - If not even the smallest cache fits, the load stops and says why.
  - `ARC_GPU_MEM_GB` can lower the GPU's share but never raise it above what the RAM allows; the log now shows both.
  - `ARC_IGPU_RAM_CHECK=0` turns the cache check off.
  - Windows is unchanged.

- **Faster Qwen4 and Flash Next generation by default: the three mixer forms of 2026.12.07.12 are now on (same
  results bit for bit).** These are `ARC_HC_UPQSG`, `ARC_HC_UPN` and `ARC_HC_RINV`. Owners measured them faster on
  three kinds of GPU:
  - an Arc B580: the mixer kernels' time 23 % lower (#123);
  - a B390 with slow RAM: 14.7 to 20.3 tok/s (#126);
  - the laptop's Core Ultra 125H: +3.6 %.

  `=0` turns each one off.

- **Two new opt-in forms of Qwen4 and Flash Next's generation mixers, for the Arc Pro B60 (same results bit for
  bit).**
  - `ARC_HC_FLAT=1`: the mixer kernels are built for the model's exact shape. Their loops are unrolled, so each step's
    reads from memory go out together instead of one after another.
  - `ARC_HC_CFUSE=1`: the combine after each attention block is done inside the next mixer, one launch fewer a layer.

  A B60 spends 33-45 µs a launch in these kernels for ~2.4 MB: few work-groups for its many cores, each waiting on
  one read after another. Both are off until B60 owners measure them.

- **Two new opt-in forms of the generation GEMV, for the Arc Pro B60 (same results bit for bit).**
  - `ARC_GV_DEEP=D` (2-16): the kernel of the 27B's IQ3_XXS gate reads D blocks ahead instead of none.
  - `ARC_GEMV_WIDE=1` or `2`: the IQ3_S kernel (up / down) reads two steps of every row at once, with fewer and wider
    reads. `2` also reads the next two steps ahead.

  They keep more bytes on their way from memory, which the B60's GEMVs may need to reach its bandwidth. Both are off
  until B60 owners measure them: `bench\gemv_probe.ps1 -Shapes` (`bash bench/gemv_probe.sh MODEL --shapes`) now has
  rows for them. They take 256 registers where the 128 form would spill.

- **Fixed: a register spill in the prompt GEMM of Q4_K / Q5_K weights on iGPUs and Alchemist.** The prompt GEMM's
  form for weights kept with their mins printed "kernel gemm spills 1920 bytes per thread" on the laptop (2,080 on a
  140T). It now handles 8 tokens a step instead of 16 (4 instead of 8 for the per-16 form). Results are the same bit
  for bit. On the laptop, Qwen4 35B-A3B's two GEMMs that used it run 10 % faster; the whole prompt is about the same.
  Battlemage, Lunar Lake, Panther Lake and the Max never spilled there and keep the old form.

- **`bench/gemv_probe` gets a shapes mode (`-Shapes` in PowerShell, `--shapes` in bash).** It times the one-token
  GEMVs in 19 forms: reads only, reads ahead 2-16 windows deep, prefetch, 256 registers, 1 / 2 / 8 rows a sub-group,
  waves, and the IQ3_S tile. It also measures membw_probe with 1-16 loads in flight. The table gives each form's
  register file and threads, and the header gives the GPU, driver, model and release. A row whose switch the runz
  binary lacks is skipped. This is for the B60's GEMV work: it shows whether more bytes in flight bring the gate and
  up reads closer to the card's bandwidth.

- **Fixed: a register spill in a MoE kernel in Qwen4 / Flash Next fast mode.** The per-tile gate / up kernel built its
  16-token prompt tile with 128 registers. Outside precise mode, the laptop printed "kernel moe_gateup_q spills 1152
  bytes per thread". It now takes 256 registers, as precise mode's tiles already did, and spills nothing on any GPU
  family checked. Results are the same bit for bit. On the laptop the prompt speed is unchanged, because this kernel
  does only a small part of a fast-mode prompt.

- **Faster hyper-connection mixers for Qwen4 and Flash Next generation (three opt-in switches, same results).** On
  the laptop the two mixer kernels took ~20 % of a Qwen4 token. Three switches, off by default until the discrete
  cards measure them; each gives the same logits bit for bit:
  - `ARC_HC_UPQSG=1`: the mixer's built-in quantization now spreads its rows over 16 sub-groups instead of one. The
    biggest of the three: that kernel -22 % on the laptop.
  - `ARC_HC_UPN=1`: the mixer reads its four stream rows at once instead of one after another (-5 %).
  - `ARC_HC_RINV=1`: each stream's norm is computed once, while the block's output is added, instead of in every
    work-group of the next mixer.

  All three together: Qwen4 35B-A3B generation 15.6 -> 16.2 tok/s on the laptop (+3.6 %). `--prof-gen` now shows the
  mixers' bytes and bandwidth.

- **runz and serverz say which kernel folder they read.** At load, a line gives the folder's full path. A warning
  follows when it is not the `zero\kernels` next to the program (`bin\..\zero\kernels`, as in the packages and the
  build). A program started from another folder reads that folder's kernels, so a program built in one copy of the
  source could run another copy's kernels without a word. Nothing else changes.

- **Fixed (Windows builds): `ARC_GEMM_DEFS` and `ARC_WH_FT` did nothing.** The Visual C++ compiler the builds use
  (19.51.36256) leaves a `static std::string` empty when it is set from a `cond ? std::string(...) : std::string()`
  expression, at every optimization level. GCC gets it right, so the Linux builds were unaffected. These two
  experiment switches were the only places with that form. They now read their value inside a small function, and
  `tests/test_static_ternary.ps1` (in `tests/run_tests.ps1`) fails if the form comes back. Defaults are unchanged.

- **Fixed (Windows, discrete cards): the automatic expert cache no longer pushes the model's own buffers into system
  memory.** The cache was sized from the card's full memory. On a card that also drives the displays, Windows lets a
  program keep less than that on the card, and it quietly placed part of the model in system memory. On a desktop
  A770 with Qwen4 IQ4_XS that was the output head, read over PCIe at 18 GB/s: nearly half of each token's time
  (#125). Now, on Windows, for a model on one GPU (on a machine with two cards too: the budget is read from the card the
  model runs on):
  - The automatic cache takes at most what Windows' budget for the program leaves, measured just before the cache is
    allocated. The `memory limit` line shows the budget, the memory in use, the card it was read from and the cache's
    ceiling.
  - `--ctx auto` and the other memory checks count at most that budget, not the card's full memory. A line at load
    says so, with the card's name, when the budget is the smaller.
  - `--expert-cache-gb`, `--expert-cache-pct` and `ARC_XCACHE_GB` still set the cache as before. `ARC_WDDM_BUDGET=0`
    turns the new limit off. Linux and integrated GPUs are unchanged; the logits are bit for bit those of before.

- **`ARC_GV_SGNMASK=1` now also shortens the default IQ3_S GEMV (opt-in, any GPU).** The switch's sign-mask table
  now also serves the window form that IQ3_S takes by default for one token, with the same results. On a Pro B70
  that loop drops from 240 to 207 instructions at 1 row a sub-group and from 860 to 725 at 4; the A770's 788 -> 669.
  With it, one switch covers every IQ3 matrix of the 27B: its IQ3_XXS gates and its IQ3_S up / down / attention
  matrices. Still off by default until owners measure it; `bench/gemv_probe`'s `masks` row now shows it on the up and
  down columns too.

- **`bench/gemv_probe.sh`: the one-token GEMV probe on Linux.** It does the same as `bench\gemv_probe.ps1`: the
  normal / words / masks / masks_v / reads / decode rows, each a `runz --prof-gen` run, as microseconds per gate / up
  / down launch. Both now run each row under the GPU watchdog (`gpu_guard`).

- **New opt-in switch for any GPU: `ARC_GV_SGNMASK=1`, 15-35 % shorter one-token GEMV loops for IQ2_XXS / IQ2_XS /
  IQ2_S / IQ3_XXS / IQ3_S.** These GEMVs now take each block's sign masks from a small table in local memory instead
  of computing them. The results are the same. On a Pro B70 the 27B's IQ3_XXS gates drop from 178 to 134
  instructions per loop, below what the card can issue at full bandwidth. The A770's IQ3_XXS GEMV at 4 rows drops
  586 -> 426. It costs 1-2 KB more local memory per work-group. On the laptop's iGPU, whose GEMVs wait on memory,
  it is ~2 % slower, so it is off by default until B70 / B60 / A770 owners measure it.
  - The logits are bit for bit those of before (27B with and without `--mtp`, 35B-A3B, Qwen4 precise and fast).
  - With `ARC_GV_IQ3S=1`, IQ3_S also takes this path. On the B70 that loop is shorter than `ARC_GV_WORDS=1`'s.
  - `bench\gemv_probe.ps1` has `masks` and `masks_v` rows; `docs/xe2-tuning.md` section 16c has the counts.

- **Shorter one-token GEMV loops for the IQ2 / IQ3 types on every GPU.** Applying a codebook block's signs took two
  multiplies; one of them is now a shift and a subtract, with the same results. Loops are 3-6 % shorter: on a Pro B70
  IQ3_XXS 185 -> 178 instructions (1 row a sub-group), IQ3_S 849 -> 810 (4 rows), IQ2 types 5 %; the A770 and Meteor
  Lake alike. This counts where a GEMV is limited by issuing instructions (the B70's and the A770's IQ3 GEMVs); the
  laptop's iGPU waits on memory there.
  - The logits are bit for bit those of before on six model runs (4B, 9B, 27B, 35B-A3B, Qwen4 precise and fast),
    and on the 27B with the 16-lane kernels forced, with and without `ARC_GV_WORDS=1`.

- **New opt-in switch for B-series cards, Lunar Lake and Panther Lake: `ARC_GV_WORDS=1`, a shorter IQ3_S GEMV loop
  for generation.** The one-token IQ3_S GEMV decodes each block from 32-bit words instead of byte by byte, with the
  same results. Its loop on a Pro B70 is 10-12 % shorter (250 -> 224 instructions at 1 row a sub-group, 900 -> 790
  at 4). The B70's IQ3_S GEMV was at its issue limit: 1.12 instructions a byte, against ~1.19 at perfect issue.
  Off by default until a B70 / B60 / B390 measures it. 8-lane GPUs (Alchemist, Meteor / Arrow Lake) never take it:
  there it costs instructions.
  - The logits are bit for bit those of before (the laptop with the 16-lane kernels forced, the 27B).
  - `bench\gemv_probe.ps1` has a `words` row; `docs/xe2-tuning.md` section 16c has the counts per GPU and a
    one-tensor `gemv_bench` check.
  - The first form tried, sub-group shuffles in place of the local window, made the loop longer (250 -> 348) and
    was dropped.

- **Shorter IQ3_S / IQ3_XXS / IQ2 GEMV loops on Alchemist (A-series) and Xe-LPG GPUs.** These GPUs need two
  instructions for a 32-bit integer multiply. The codebook decode's sign multiply and the scale products now use
  16-bit operands, one instruction each, with the same results. The A770's IQ3_S loop is 4.5 % shorter (798 -> 762
  instructions), IQ2_XS / IQ2_XXS / IQ3_XXS 4-5 %. It is meant for the A770, whose IQ3_S GEMVs are limited by issuing
  instructions; the laptop's iGPU waits on memory there, so its speed is unchanged. B-series, B390 and Lunar Lake:
  the same code as before.
  - The logits are bit for bit those of before on six model runs (4B, 9B, 27B, 35B-A3B, Qwen4 precise and fast).
  - `docs/xe2-tuning.md` section 16b: the A770's one-token GEMVs, counted instruction by instruction against its
    bandwidth.
- **Qwen4's precise mode generates ~2 % faster on the laptop's iGPU: a GEMV no longer spills.** With two int8 passes
  (Qwen4's precise mode, Gemma 4), one token's GEMV keeps two sets of sums and activations. On GPUs with 8-lane
  sub-groups (Xe-LPG iGPUs, Alchemist), at 4 rows a sub-group, that did not fit in 128 registers: the laptop's driver
  moved 352 bytes a thread to memory in Qwen4's qkvz GEMV. Those forms now take 256 registers.
  - The laptop, tg128 after a 4K prompt: 15.39 -> 15.74-15.77 tok/s. The logits are bit for bit those of before,
    with and without `--mtp`. Alchemist to measure.
  - `ARC_GEMV_GRF=128` keeps 128 registers.

- **Fixed: `ARC_XPREDICT=1` on a model it does not read ahead for (Qwen4) slowed generation by 2.6-4 %.** The engine
  said it would not read ahead, but it still ran the guesses' statistics, which wait for each prediction on the CPU
  (B60: tg256 43.5 -> 42.0; B580: -2.6 %). `=1` is now off on such a model, with a one-line note: nothing runs, the
  same output and speed as without the switch. `ARC_XPREDICT=stats` still prints the statistics for any
  standard-router MoE model.
- **Qwen4 / Flash Next's precise mode on B-series cards under Linux: the attention groups 8 query heads, not 4.**
  Owners measured long prompts 3-7 % faster at 32K tokens (B580 +3.4 %, B60 +6.7 % and +7.4 %, the B70's attention
  14-17 % shorter), with the same logits. Windows keeps 4: a Windows B580's attention took 34 % longer with 8.
  `ARC_ATTN_PLAN=gq=4` gives a Linux card the old value.
- **New opt-in switch `ARC_GDN_NORM_EPI=1`: the DeltaNet output's norm inside the recurrence kernel.** For each
  generated token, a DeltaNet layer's gated norm and its int8 quantization run at the end of the recurrence kernel
  instead of a launch of their own: one launch fewer a DeltaNet layer (the 27B 837 -> 789 a token, the 35B-A3B
  632 -> 602, Qwen4 892 -> 862). The output is the same bit for bit on every Qwen model with DeltaNet, Qwen4's
  precise mode included. Not faster on the laptop; B-series owners can measure it with `gpu_sweep`'s attention kit,
  which now runs it next to `ARC_GDN_CONV_EPI=1`.
- **Qwen4-35B-A3B generates another 15-18 % faster: the mixers' up projections read 0.31 of their bytes.** Qwen4's
  file stores them as Q6_K, which the Q8_0 form below cannot hold exactly, so they were still f32. They are now kept
  in a form of their own: each 16 values' Q6_K scale as a float, and the values as int8. It holds the file's
  values exactly, and the loader checks every value.
  - The laptop, tg128 after a 4K prompt: precise mode 13.3 -> 15.3 tok/s (+15 %), fast mode 15.5 -> 18.3 (+18.5 %).
    The 4K prompt: +5 % precise, +6 % fast.
  - The logits are bit for bit those of before, in both modes.
  - The load's log now says how many mixer matrices took each form ("HC mixer matrices: ..."). `ARC_HC_Q8EXACT=0`
    turns off both new forms. The server works out the largest context that fits again for these models.
- **Qwen4-35B-A3B generates 12-20 % faster: its hyper-connection mixers' down projections read a quarter of the
  bytes.** Qwen4's file stores those matrices as Q8_0. The engine kept them as f32 (about 4.3 MB a matrix, 81 a token),
  which, with the up projections, made the two mixer kernels a third of a generated token's GPU time on the laptop.
  They are now kept as Q8_0 when the values come back exactly the same, which the loader checks value by value. The
  mixers still compute with f32 inputs, as before.
  - The laptop, tg128 after a 4K prompt: precise mode 11.8 -> 13.2-13.8 tok/s (+12-17 %), fast mode 12.9 -> 15.4
    (+20 %). The 4K prompt: +4.5 % precise, +10 % fast. About 0.5 GiB more of the expert cache fits on the GPU.
  - Accuracy: the prompt path's logits do not change. Single tokens add their sums in another order. The KL
    against the f32 reference stays within the limits (precise 0.0013, fast 0.016 on 480 tokens).
  - `ARC_HC_Q8EXACT=0` keeps the f32 rows. Flash Next is not affected (its mixers are BF16).
- **`bench/hc_bench`: a micro-benchmark of the one-token HC mixers** (`hc_down1` + `hc_up1`, Q8_0 / BF16 / f32
  rows, any shape; `HC_CMP=1` checks the Q8_0 and f32 forms against a double-precision sum).
- **Streamed MoE models can read the next layer's experts ahead, opt-in (`ARC_XPREDICT=1`; Qwen3.5 / 3.6 MoE models
  only).** When a model's experts do not all fit on the GPU, each generated token waits for the experts it misses
  to be read from the SSD. With `ARC_XPREDICT=1`, the next layer's router is run early on this layer's input, and
  the 8 experts it ranks highest that are not cached are read while this layer computes. A record read this way is
  used only if the real routing picks that expert, so the answers do not change and the cache keeps what it had.
  - The 35B-A3B on the laptop, 128 tokens: +9-10 % with a 4 GB expert cache and +5 % with 8 GB. It switches itself
    off while the last 8 tokens missed fewer than 4 experts a token (`ARC_XPREDICT_MIN`). The cost is extra SSD
    reads: about half as many records as it catches are read for nothing.
  - Qwen4's guesses catch too few of its misses (under 50 %), so it reads nothing ahead for Qwen4 and says so.
    `ARC_XPREDICT=stats` prints how well the guesses would do for any standard-router MoE model, without reading.
  - Not measured yet with a RAM tier (discrete cards), where many misses are RAM copies rather than SSD reads.

## 2026-12-06 (unreleased)

- **One token's experts can loop over rows, opt-in (`ARC_MOE_RL_GU` / `ARC_MOE_RL_DN`).** In a generated token, each
  work-group of the expert kernels first copies its weight type's decode tables into shared memory. With
  `ARC_MOE_RL_GU=R` (gate / up) or `ARC_MOE_RL_DN=R` (down), a sub-group takes R groups of rows in turn, so the tables
  are copied once for R times the rows. The logits do not change.
  - On the laptop the kernels are ~7 % faster at R 4, but generation at 4K and 32K moved within the run-to-run drift,
    so it stays off on every GPU. A discrete card may measure it.
  - NVFP4's down rows keep R 1 (that form spilled on Meteor Lake).
- **`bench/gdn_bench`: a micro-benchmark of the one-token DeltaNet recurrence.** It shows `gdn_recur` at the speed of
  reading and writing its state (64-69 GB/s on the laptop), when measured back to back (`GDN_BUSY=1`).
- **`gpu_sweep`'s attention kit now tunes Qwen4's fast mode on the layers that use it.** Two fixes, in
  `bench/gpu_sweep.ps1` and `bench/gpu_sweep.sh`, for both the kit (`-AttnKit`) and the full phase A:
  - Qwen4's fast mode attends with sparse masks (`attn_q8 -DQSA`) only once a row sees more than 2,048 keys. The probe
    ran a 512-token prompt, so it read the dense route's plan, and the kit offered that route's values (`attn_fx`'s)
    for the sparse layers. The fast mode's probe now runs a 4,096-token prompt and reads the sparse masks' plan:
    `attn_q8`'s `hs` and `tpw`, and `k4` where it applies. The kit's 4K logits check is past the 2,048 keys too.
  - A plan value whose name holds a digit (`k4`) was never read, so the kit never offered `k4` on any GPU.

- **The prompt attention's tile loop runs fewer instructions, with the same results.** `attn_q8`, the prompt
  attention on DP4a, loops over 16-key tiles. Four changes take its loop from 1,074 to 973 instructions a tile in the
  35B-A3B's form on Meteor Lake (Intel's offline compiler); the logits do not change.
  - The tile's place in the cache (`b % blocks`) is carried from one tile to the next. Before, each tile computed it
    with two integer divisions, about 70 instructions on this GPU.
  - Each V scale is read in every lane, then the unused ones are set to 0. Before, the read sat inside a branch.
  - The K, V and scale reads add a 32-bit offset to pointers set once per work-group, not 64-bit sums every tile.
  - The factor that scales P to 8 bits uses `native_divide`. For these values it gives the same bits as the exact
    division, without that division's cases for huge, tiny or equal operands, on every GPU kind (checked in the
    compiled code for Meteor Lake, Arrow Lake, Alchemist, Battlemage and Panther Lake).
  - On the laptop, the 35B-A3B at a 32K prompt: attention 14.9 -> 14.4 s, the prompt +2 %.

- **Meteor Lake: the prompt attention reads K four words at a time (`ARC_ATTN_PLAN` key `k4`).** `attn_q8`, the prompt
  attention on DP4a, keeps each 16-key tile of K and V in shared local memory. Each lane read its key's K words one at
  a time: 64 reads a tile. With `k4` the tile's K half is stored so that a lane reads 4 words as one 16-byte read: 16
  reads a tile. The sums are the same, in the same order, so the logits do not change.
  - On by default for Meteor Lake (Xe-LPG). On the laptop, the 35B-A3B at a 32K prompt: attention 15.6 -> 14.9 s,
    the prompt +1.5 %.
  - Off on every other GPU until an owner measures it: the shared memory's banks differ by family. `gpu_sweep`'s
    attention kit tries `k4=1` on Alchemist, the Arc 140T, and the B-series' Qwen4 fast mode.
  - Only with 4 or more q heads a sub-group (the 35B-A3B, Qwen4, the 4B and 9B). With 3 (the 27B) the form spilled
    416 bytes a thread, so the plan leaves `k4` out there, with a note when it was set by hand.
  - Only the Qwen models' attention, the sparse (QSA) form included. Gemma's `attn_q8` builds as before.

- **`gpu_sweep` has an attention kit for owners' cards: `-Phases A -AttnKit`.** Phase A's full grid takes hours. The kit
  tries a short list of `ARC_ATTN_PLAN` values chosen for the GPU's kind, read from runz's start line:
  - the B-series, Lunar Lake and Panther Lake get `attn_fx`'s prefetch, register and tile values, and `q8x`;
  - Alchemist gets `attn_q8`'s `hs`, `tpw` and two split-prompt forms;
  - the Max gets `attn_fx`'s values;
  - Qwen4 gets `gq` in its precise mode and `hs` / `tpw` in its fast mode;
  - Meteor Lake and the 140T get no values: only the attention's share of the prompt, and the GDN epi.

  How it measures:
  - Each value's logits are hashed once at 4K.
  - Each value runs as defaults, it, it, defaults on a 16K prompt. It goes on to 32K only when both pairs beat the
    drift.
  - It prints the attention's share of the prompt at 16K and 32K for each model.
  - It measures `ARC_GDN_CONV_EPI=1` on generation after a 4K prompt, the same way.
  - A context that does not fit the card is skipped with a line.
  - The expected time is printed at the start.

  `-Model` or `-MoeModel` alone runs only that model's part. `bench/gpu_sweep.sh` has the same (`--attn-kit`).

- **Fix: `ARC_ATTN_PLAN` work-groups too large for the driver no longer end the run.** On the laptop, the 27B with
  `ARC_ATTN_PLAN=tpw=32` asked `attn_q8` for 1,024 work-items; the driver refused that at the first launch, and
  runz stopped (exit 5). Two changes:
  - the plan leaves out an `attn_q8` or `attn_ps` work-group above 512 (the kernels' 256-register file), with a note;
  - the built kernel's own limit is checked with the driver before its first launch. A hand-set value past it goes
    back to the default, with one line naming the key, the size and the limit.

  The defaults never reach it, so the logits stay the same. `gpu_sweep`'s phase A no longer offers such values
  (`-AttnAll` included).

- **Fix: `gpu_sweep`'s phase A now reports the attention's real time.** Its attention column added up the profile
  rows whose names start with `attn` (`attn_prep`, `attn_gate_quant`), and missed the attention kernel itself,
  whose row is `attention`. It now adds `attention` and `attn_combine`. For example, the 27B's 16K prompt on the
  laptop shows 9.6 s of attention (7.5 % of the prompt), not 0.7 s.

- **`gpu_sweep` has a phase for the attention at depth (A).** It reads the model's attention plan, then tries each
  `ARC_ATTN_PLAN` value the kernels take on that GPU against the defaults, at 4K, 16K and 32K-token prompts
  (`-AttnContexts`). For each value it gives the prompt's speed, the attention kernels' time, the generation speed
  at that depth (256 tokens), and whether the logits stay the same: the prompt's last position and 8 generated
  tokens, hashed. A faster value with other logits is listed as needing a KL check first.
  - Qwen4 and Flash Next are swept in both modes.
  - `-AttnPlans "a;b"` runs a list of your own, `-AttnAll` the whole grid, and `-AttnAbba` runs each value as
    defaults, it, it, defaults for noisy GPUs.
  - It prints the expected time once the defaults are measured.
  - It runs only when asked, `-Phases A` (or `-Phases GPAXDTKM` with the others): the default phases stay
    `GPXDTKM`, so a sweep run for other reasons takes no longer. `bench/gpu_sweep.sh` has the same
    phase (`--attn-contexts`, `--attn-plans`, `--attn-all`, `--attn-abba`).

- **The Qwen models' attention choices moved into the shared GEMM layer.** Which attention kernel a step runs
  (`attn_q8`, `attn_q8` on XMX, the flash attention `attn_fx`, the split prompt attention, `attn_fa`, the decode
  kernels) and its settings were picked in several places. A plan now holds them: `plan_attention` in
  `zero/gemm/attn_plan.h`, with each GPU kind's defaults in its entry in `zero/gemm/kind_defaults.h`. Nothing changes
  in what runs: the plan gives today's values on every GPU kind (a unit test compares them over 17,594 cases), and the
  launches are the same as before.
  - New switch `ARC_ATTN_PLAN="route,key=value,..."` sets the plan by hand: the route (`q8`, `q8x`, `fx`, `ps` or
    `auto`) and its keys (the list is in `zero/gemm/attn_plan.h` and `docs/xe2-tuning.md`). A value the kernels cannot
    take is left out, with a note in the log.
  - `ARC_QWEN_PS`, `ARC_ATTN_FX_WG` and `ARC_ATTN_FA_GQ` keep working as aliases of its keys; when one is set, the log
    says once which keys it stands for.
  - `ARC_GEMM_PLAN=1` prints a `gemm-layer plan: attention | ...` line for each route a model uses.
  - Gemma and Inkling do not read the plan yet; their attention is unchanged.
  - One test switch acts differently: with `ARC_NO_SG8=1` on Alchemist, the prompt attention no longer runs on XMX by
    default (set `ARC_ATTN_PLAN=q8x` or `fx` for it).

- **The attention and chunked DeltaNet kernels share their tile functions.** The online softmax's step, P's 8-bit
  packing, the 8-row reductions and the XMX products with their emulation were written several times over in
  `ops_attn.cl`, `attn_x.cl`, `attn_fx.cl` and `gdn_x.cl`. They now live once, in a new kernel file,
  `zero/kernels/gemm/tile.h.cl`. Nothing changes in what runs: every kernel compiles to the same GPU instructions as
  before (39 kernel forms compared with Intel's offline compiler for the 125H's iGPU, a B60 and the Arc 140T, the
  XMX kernels included). Since their source text changes, the attention and DeltaNet kernels are compiled once more
  after the update, so the first prompt after it takes a little longer. Tools that build `ops_attn.cl` themselves
  put `gemm/tile.h.cl` in front of it (the repository's benchmarks and tests do).

- **New opt-in switch `ARC_GDN_CONV_EPI=1`: the DeltaNet conv in the qkv GEMV.** For each generated token, the GEMV
  that writes a DeltaNet layer's qkv rows also runs the layer's short conv, so one launch a layer goes away (the 27B:
  837 -> 789 a token). The output is the same bit for bit. It is off by default on every GPU: on the laptop's iGPU
  it is not faster (the 35B-A3B 1.5-3 % slower), and B-series owners are asked to measure it. It does not run in
  Qwen4 / Flash Next's precise mode, on models split over several GPUs, or for drafts and batches.

- **Replay removed.** The engine no longer records generation steps into mutable command lists and replays them
  (`zero/replay.h` and its hooks are gone). It measured slower than the immediate list wherever users measured it,
  and it was off by default on every GPU since 2026.12.05.03, so nothing changes for anyone who did not set it.
  - `ARC_REPLAY` is ignored: if it is set, the log says once
    `ARC_REPLAY: replay was removed on 2026-12-05 (it measured slower than the immediate list); ignored`.
  - `ARC_REPLAY_FORCE`, `ARC_REPLAY_WHY`, `ARC_REPLAY_EV` and `ARC_REPLAY_HEAD` are gone.
  - `ARC_REPLAY_PROBE` is ignored with a line of its own, too. Its measurement of the GPU's idle time after a host
    wait stays, under `ARC_LAUNCH_STATS=1`, and the line says so.
  - Alchemist's batched lists (`ARC_BATCH`, on by default there) stay as they are, with the same launches.
  - `bench/replay_probe.cpp` stays as a standalone probe of a card's launch costs.

- **The expert stats time the host's gap after each routing read.** For a MoE model whose experts are streamed, every
  layer of a generated token waits for its routing, then the host splits the experts into cached and missing ones
  before the GPU gets its next kernel. A new line in the expert stats gives that read and that gap, by the layer's
  experts: hits and misses, all hits, misses read first. It measures how much moving the split to the GPU could save.
  Nothing else changes.

- **Replay is off by default on every GPU.** Generation steps go to the immediate list again on the B-series, as on
  the other GPUs. Replay was neutral or slower wherever users measured it: within the noise on a Pro B60, 0.6 to 5 %
  slower with Qwen4 on two Pro B60s and a Pro B50, and 12 % slower with a 35B on an older release. `ARC_REPLAY=1`
  still turns it on, except where experts are streamed (the fix below). Replay comes back as a default only on a card
  where it measures faster than the immediate list. Only replay (mutable command lists, `ARC_REPLAY`) changes:
  Alchemist's batched lists (`ARC_BATCH`, on by default there) stay as they are.

- **Fix: wrong output with replay on MoE models whose experts are streamed.** With replay on, a generated token whose
  experts were not all in the GPU's expert cache could give wrong logits, and so wrong text.
  - **Who was affected:** B-series cards (Pro B50, Pro B60, B580, B570) running a MoE model that does not fit in VRAM,
    on releases 2026.12.05.01 and 2026.12.05.02. Such a model streams its experts (from the SSD, the RAM tier or the
    CPU's share), so some tokens miss the cache. Replay is on by default on the B-series, so these users got wrong
    output without setting anything: on 2026.12.05.01 with every MoE model, on 2026.12.05.02 with every one but Qwen4
    and Flash Next (replay off by default for them there). `ARC_REPLAY=1` did the same on any card with those releases.
  - **2026.12.04.04 was not affected:** on it, the last release before replay recorded per segment shape
    (2026.12.05.01), the same check with replay forced equals replay off on the 35B-A3B, Qwen4 and Inkling 2 Mini.
    Replay did not run there for such models: every step with misses differed from its recording and fell back, and
    replay turned itself off after 8 in a row.
  - **Not affected:** dense models, MoE models with every expert on the GPU, other GPUs (replay is off by default there).
  - **The fix:** replay is not used for a step that can miss an expert: a model with an expert cache, unless every
    expert is in it. That holds even with `ARC_REPLAY=1`. The log says once:
    `ARC_REPLAY=1 set but not used: streamed experts (replay with cache misses gave wrong output, 2026-12-05;
    ARC_REPLAY_FORCE=1 for tests only)`. Those steps run as with `ARC_REPLAY=0`. Models with every expert on the GPU
    replay as before. The check runs at every step. If the cache gives memory back during a step (a launch ran out
    of memory), replay stops at that step's next MoE layer.
  - **Found by:** the laptop's golden check with a small cold expert cache (`ARC_XCACHE_GB=3` or `4`,
    `ARC_XWARM=0`). Qwen4, the 35B-A3B and Inkling 2 Mini changed with replay forced and were right with replay off.
    The earlier golden runs had every expert cached, so they never missed. The cause is still being looked for; with
    the split token off (`ARC_XSPLIT=0`) replay was right too.

- **Replay: fewer re-recordings and flushes, and tools to measure it (Phase 2, item 4, first part).** Replay is on
  by default for B-series cards (not Qwen4 or Flash Next). The logits are bit for bit the same with replay off and on.
  - **No re-recording in the second step.** The bounce buffer for reads and writes grew during the first generation
    step. Its free made every recorded list record again in the second step: Qwen4's "memory freed since its
    recording" on a Pro B50. It is never a kernel argument, so its free no longer counts.
  - **One event a step.** Each segment's list used to signal a host-visible event of its own, about 45 a step on
    Qwen4. Now one event follows the step's last segment, and a list is known to be over when its step is.
    `ARC_REPLAY_EV=seg` brings back the old way, to measure the two against each other.
  - **Measuring:**
    - `ARC_REPLAY_PROBE=1` prints the host's time a step in replay's calls (updates, appends, noting the launches,
      waits). With replay on or off, it also prints the time from a host wait's end to the GPU's next work.
    - The exit line counts the arguments updated a step and the update calls a step.
    - `ARC_REPLAY_WHY=1` names the caller of a GPU free after the first step. `ARC_REPLAY_WHY=2` lists the updated
      arguments by kernel.
  - `tests/test_launch_budget.ps1 -Models` takes a bare file name and finds it in the Hugging Face cache.
  - **Fix: the bounce buffer shared by two threads.** The buffer belongs to the GPU, not to a thread. A second thread
    on the same GPU, such as the server's speech model, could grow it (freeing the old one) or fill it while the first
    thread still copied through it. Reads and writes through it now hold a lock until their copy is over.

- **Replay is off by default for Qwen4 and Flash Next on B-series cards.** On release 2026.12.05.01, Qwen4's
  generation replayed with nothing falling back but ran slower than `ARC_REPLAY=0`: -3.5 % and -0.6 % on two Pro B60s,
  -5 % on a Pro B50 (#121, #131, #124). Replay stays the default only where it is not slower, so these two models
  generate as with `ARC_REPLAY=0` unless `ARC_REPLAY=1` is set. The other models keep replay on by default on the
  B-series. The logits are bit for bit the same either way; `docs/xe2-tuning.md` section 20 has the numbers.

- **The shared GEMM layer takes over the MoE experts (Phase 2, Qwen4's item 3, ExpertTiles).** Nothing changes for
  users: the logits are bit for bit the same, with `ARC_GEMM_SHARED` off and on.
  - **New source file** `zero/gemm/strategies/expert.h`. `plan_experts` plans a MoE layer's experts once per chunk
    with the rules `layer_moe` had inline: the routes of gate / up and down, the tile, the rows a sub-group, the
    per-tile options, moe_rg's and moe_gemm's launch shapes. The route functions (the per-tile kernels, `moe_rg`,
    `moe_gemm` and its kernel) only read the plan. `zero/engine_moe.h` keeps the routing, the expert cache's split
    token, the CPU's share and the combine.
  - **Each GPU kind's expert defaults** are now columns of its entry in `zero/gemm/kind_defaults.h`: the Data Center
    GPU Max's 4 / 8 rows a sub-group and 4 column groups, and the B-series' 128-register expert GEMM
    (`xe2_moe_grf` before, in `zero/xe2/engine_xe2.h`). A switch set by hand still wins. `tests/test_gemm_params.cpp`
    checks every kind against the old expressions, with the MoE switches among its 37 settings: 10,656 cases, all
    equal. One test-only case changes, as with the dense entries: `ARC_NO_SG8=1` on an Alchemist card that offers DPAS
    now builds the expert GEMM with 256 registers, not 128, because the 128 default belongs to the B-series kind.
  - **The check mode** (`ARC_GEMM_SHARED=1 ARC_GEMM_PLAN=1`) prints each expert plan with its values.
  - No switch changed name or meaning.
  - **The launch budget's host time is the lowest of three runs.** `tests/test_launch_budget.ps1` (`-HostRuns 3`)
    and the rows in `tests/launch_budget.txt`, which were re-measured that way on main. One run was too noisy on the
    laptop: main's own 27B went past 1.5 times its row.

- **The shared GEMM layer takes over the GEMV, prompt tile and f32 routes (Phase 2, Qwen4's item 2).** Nothing
  changes for users: the logits are bit for bit the same, with `ARC_GEMM_SHARED` off and on.
  - **New source files** in `zero/gemm/strategies/`: `gemv.h` (one token, 2-8 rows, gate + up), `tile.h` (prompt
    chunks on the W8 form) and `f32.h` (the f32 / BF16 products). Each holds its rules, switches, plan and route
    functions.
  - **Moved there from `zero/xe2/engine_xe2.h`:** the GEMV and tile switches and per-GPU-kind rules, with their switch
    reads. These are the reads ahead, rows by thread count, register files, column groups, small work-groups and the
    sign table. No switch changed name or meaning.
  - **Planned products:** the f32 / BF16 products of Qwen4 and Flash Next (the HC mixers, the PLE key and value in
    precise mode, the f32 router, DeltaNet's f32 alpha / beta) are now planned like the int8 matrices: the same kernels
    as before.
  - **The output head** is a fact of the plan.
  - **The activation-bytes budget** now counts the f32 products too, so Qwen4's row in `tests/launch_budget.txt` is
    higher.

- **Two more budgets checked: activation bytes and host time a token.** Nothing changes for users; the logits are bit
  for bit the same.
  - With `ARC_LAUNCH_STATS=1`, runz prints the dense products' activation bytes a token and a prompt chunk. They are
    computed from each product's plan (the int8 rows and scales it reads, the f32 output it writes).
  - `tests/launch_budget.txt` has three optional columns: activation bytes a token, a 512 chunk, host µs a token.
    `tests/test_launch_budget.ps1` checks the bytes exactly and fails a host time above 1.5 times its row. Rows
    without the columns are checked as before.

- **Source layout: the CPU's code has a folder of its own, `zero/cpu/`.** `engine_hostcpu.h` (`ARC_HOST_CPU`),
  `engine_xcpu.h` (`ARC_XCPU`) and `cpu_experts.h` moved there from `zero/xe2/`, which keeps the GPU kinds' switches and
  the XMX code. Nothing else changes: the same code, the same results. AGENTS.md and docs/architecture.md show the new
  folder.

- **Phase 2 of the shared GEMM layer, third part: each GPU kind has an entry of defaults.** Nothing changes for users.
  The logits are bit for bit the same, with `ARC_GEMM_SHARED` off and on.
  - **The entries** (`zero/gemm/kind_defaults.h`): the GEMV rules of the 16-lane cards, the one-token rows by type
    (the B60 / B65's and the Data Center GPU Max's exceptions), the register file and the prompt tile's defaults now
    come from the GPU kind's entry, not from expressions of its traits. A switch set by hand still wins.
  - **The check:** `tests/test_gemm_params.cpp` compares every kind's entry with the expressions it replaced, with
    DPAS on and off and 29 switch settings: 8,352 cases, all equal.
  - One test-only case changes: `ARC_NO_SG8=1` (the 16-lane kernels forced on an 8-lane GPU) no longer gives an
    Alchemist card the B-series' GEMV rules and register file, because the kind is the hardware.
- **Replay no longer turns itself off when a generation step changes shape** (on by default on the B-series).
  - **Before:** a step was one recording. When a step launched other kernels than the one before it (a kernel built
    during the first generation step, a QSA block step, an expert cache miss), the step fell back and recorded again,
    and after 8 such steps in a row replay was off for the run. Inkling on a B580 and Qwen4's first 4K run on a Pro B60
    turned off this way (#121, #123).
  - **Now:** each segment of a step (the kernels between two host waits or copies) has a list of its own, found by
    its kernels. A shape that comes back keeps its list; a new shape records only its own segments. On the laptop,
    every model replayed with nothing falling back, the logits bit for bit the same as without replay.
  - **Less host work a token:** a list is no longer waited for before its update when its last run is over (Qwen4: 41
    waits a token fewer, 0.77 -> 0.09 ms appending a token on the laptop). If a list's last run is still going, a
    second list of the same shape takes turns with it, so the host does not wait. The speed on a B-series card is not
    measured yet.
  - `ARC_REPLAY_WHY=1` now says, for each list recorded after the first step, why (a new shape, a second list, memory
    freed). The exit line counts steps replayed whole, steps with a list recorded, lists, and arguments updated.

- **Fixed: `/v1/models` now says that Qwen4-35B-A3B is experimental**, as `--list-models` already did. The note is on
  the loaded model and on its catalog entries, so the web UI and other clients can show it.

- **Qwen4 and Flash Next now replay their generation steps** (on by default on the B-series).
  - **Before:** every recording fell back, because one step in four launches one more kernel (`qsa_pool`).
  - **Now:** those steps have a recording of their own. On the laptop, 64 tokens of Qwen4 fell back once instead of
    9 times, with the same results bit for bit. The speed on a B-series card is not measured yet.
  - **Also:** `ARC_REPLAY_WHY=1` names what broke a recording. When runz's first generation step takes over 20 times
    the median, runz says so and gives the speed without it: the first run after an update builds the generation
    kernels there (14.7 s on a B580's Qwen4).

- **Phase 2 of the shared GEMM layer, second part: the routes' parameters are in the plan.** Nothing changes for
  users. The logits are bit for bit the same, with `ARC_GEMM_SHARED` off and on.
  - **The parameters:** the plan of a dense matrix now carries its route's values: rows per sub-group, split-K and
    the reads ahead for the one-token GEMV; rows and the register file for 2-8 rows; the tile's tokens, column
    groups, split-K pieces, token tiles and row sweep for prompt chunks. `plan_dense` computes them with today's
    rules, and the route functions only read them. `ARC_GEMM_PLAN=1` prints them.
  - **The CPU's share** (`ARC_HOST_CPU=1`, a matrix in host memory) is a route of its own in the plan, picked first
    as before. Its test no longer chooses or stores any GEMV value for a matrix the CPU computes.
  - Nothing is computed for a call that did not compute it before: the plan reads the register-file and reads-ahead
    switches once, not a string per call.

- **Phase 2 of the shared GEMM layer starts, with Qwen4-35B-A3B as the pilot: the planner, the catalog's selectors
  and the check that every product runs through the layer.** Nothing changes for users. The logits are bit for bit
  the same, with `ARC_GEMM_SHARED` off and on.
  - **The planner:** a dense matrix's route (the one-token GEMV, the 2-8 row GEMV, H8 or the W8 tile) is now chosen
    in one place, `plan_dense` (`zero/gemm/layer.h`). It uses today's tests in today's order, and each route runs
    as its own function (`matmul1` was one function with every branch inside).
  - **The catalogs:** every entry says which product kinds and row counts it serves (one token, 2-8, 9-255,
    256 and more). In the check mode (below), a plan with no matching entry is reported once.
  - **The coverage check:** in the check mode, a GEMV, GEMM, expert or f32 product launched outside `linear` /
    `experts` / `linear_f32` is reported once. Qwen4 has none.
  - **The check mode** is `ARC_GEMM_SHARED=1` with `ARC_GEMM_PLAN=1`. It also prints each plan once: the product, its
    weight type, the row class, the route, the reason and the catalog entry. With the plan log off, the layer runs
    no checks, so a speed comparison of the layer off and on measures the layer alone (the contributor kit's step A
    sets both).
  - `tests/gemm_golden.ps1 -Set NAME=VALUE`: switches set for every run, written in the results' header (the
    shared layer's own runs).
  - `docs/routes.md` regenerated. The Flash Next kernels' turn is now the Qwen4 pilot's. Five kernels had no row:
    `amax_probe`, `wcopy_w`, `zfill_w`, `ink_conv1k`, `ink_convk`.

- **Fixed: Qwen4-35B-A3B keeps room for its image encoder.**
  - **Before:** the server kept no GPU memory for Qwen4's image encoder, so the expert cache took it all. The first
    image request then pushed the encoder past the GPU's share:
    - generation slowed from 11 to 2.8 tok/s;
    - on the laptop, continuing a saved image conversation in `--fast` mode hung the GPU.
  - **Now:** the encoder's room is kept, as for Qwen3.5 / 3.6 / 3.8. The expert cache is smaller by that much
    (laptop: 13.97 -> 12.73 GiB). `--mmproj -` (no images) gives the room back.
  - **Also:** `ARC_CHECK_ROUTES=1`, a debug check that stops an MoE model on the host when an expert's routing or cache
    address is wrong, before the GPU reads it (docs/gpu-failsafe.md).

- **Fixed: `--mtp` no longer loads a DFlash2 drafter made for another Qwen version.**
  - **Before:** the server matched a drafter to a model by its width and layer count only, and Qwen4-35B-A3B has the
    same as Qwen3.6-35B-A3B (2,048 and 40), so Qwen4 loaded the 35B's drafter.
  - **Now:** a drafter whose folder names a different Qwen version than the model's file name (or its `general.name`)
    is skipped. Qwen4 drafts with its own MTP block only.
  - **Unchanged:** the 35B and the 27B still find their drafters. A model whose names carry no version is matched by
    its sizes, as before.

- **Qwen4-35B-A3B is offered as experimental.** The server, the launcher and the web UI now list it, and requests
  can load it. It runs on Flash Next's path (step 0 below).
  - **Accuracy:** within the limit, KL 0.0133 with its sparse attention.
  - **Speed:** untuned. A faster version comes with the shared GEMM layer and will replace this path.
  - **Saying so:** the model list marks it experimental, and a line at load says the same.
  - **Known issue, fixed above:** continuing a saved image conversation in `--fast` mode lost the GPU once on the
    laptop. The cause was no memory kept for the image encoder. (A second issue, `--mtp` loading another model's
    drafter, is fixed above too.)

- **Image prompts past the sparse attention's dense range now use image positions in its indexer too.**
  - **The bug:** in Qwen4's and Flash Next's sparse attention (QSA), the indexer scored keys and queries at plain
    text positions, while the main attention used the image rows' M-RoPE positions.
  - **When it matters:** only once a prompt that holds an image runs past the indexer's top-k (2,048 positions). From
    there the indexer starts to choose which keys to keep.
  - **The fix:** the indexer now uses the same positions as the main attention.
  - **What changes:** text prompts stay bit for bit the same. Flash Next's long image prompts change the same way as
    Qwen4's.
  - **Saved state:** sessions and slots saved before the fix still load. Blocks begun before it keep text positions.
  - **Measured on Qwen4:** a test picture, with the indexer forced to choose. Against the f32 reference with image
    rows, KL falls from 0.0128 to 0.0073 and the top token now matches at 32 of 32 steps (31 before).

- **Fixed: on Linux an integrated GPU's plans now leave room for what other programs use (#127, second part).**
  - **Before:** the first part's cap (RAM less max(4 GiB, 1/8 of it)) counted only the total RAM. tof06's Arc 140T (30.8 GiB, 8.6 GiB already used by
    services) planned Inkling at 434K tokens with 26.28 GiB on the GPU, and lost the GPU at the first prompt.
  - **Now:** on Linux the share also counts at most the RAM available when the model loads, less max(2 GiB, 1/16 of
    the RAM). It is read again for each load, so a model loaded after an unload counts the memory freed.
  - **His machine:** 22 GiB available gives 20.0 GiB, just under the 20.2 GiB his working `--ctx 262144` used.
  - **Unchanged:** Windows, where the share is about half the RAM, and discrete cards.
  - `ARC_GPU_MEM_GB` still lowers the share further.

- **Qwen4-35B-A3B's vision and its separate MTP head, checked as references (step 0, part 2).** Neither is
  offered to users: the separate MTP head is for tests, and the model itself is now experimental (above).
  - Images: unsloth's BF16 vision file works. On a test picture our answer matches the f32 reference (KL 0.0009, the
    same top token at every step). llama.cpp b12973 words it differently from the third token. Our reference, which
    now takes image rows at their M-RoPE positions, favours our choice 0.83 to 0.03.
  - `--mtp-model mtp-Qwen4-35B-A3B-Q8_0.gguf` replaces the model file's own MTP block with the separate one. It keeps
    its own expert file, so the default one is not rewritten. It accepts about as many drafts as the built-in block
    (47.7 / 61.3 % against 47.6 / 59.5 % on chat / code) and uses 0.73 GiB more memory.
  - `tests/launch_budget.txt` has Qwen4's row (892 launches a token, 1,688 a 512-token chunk).

- **Qwen4-35B-A3B runs, as a reference only (step 0 of its move to the shared GEMM layer).** It has Flash Next's
  architecture at a smaller size, so today's Flash Next path runs it. That run is the bit-for-bit baseline for the
  shared-layer version. (Later the same day it was offered as experimental, above.) At first the server listed it as not supported
  yet, and only `runz` or `serverz -m <file>` loads it.
  - What it needed: llama.cpp's fused tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) read as the
    pairs they hold, the Qwen4 tokenizer, its chat template (reasoning effort, thinking kept, XML tool calls), the f32
    router kept in f32, and the mixer kernel `hc_up1` writing inject logits past the padded low rank.
  - Accuracy against the f32 reference, 480 positions: KL 0.0133 with its sparse attention (same top token 454 / 460
    without near-ties) and 0.0054 with full attention (456 / 464). The fast mode is 0.032 and stays opt-in.
  - The tokenizer equals llama.cpp's on every test text. Greedy text equals llama.cpp's (b12973) for the first 48
    tokens; at the 49th we take the f32 reference's top token ("every" 0.518 against "all" 0.453, 0.13 nats), where
    llama.cpp takes the other.
  - Flash Next is unchanged: the old and new `hc_up1` give the same bytes in all 18 forms at Flash Next's shapes, and
    Qwen4's inject logits equal the CPU's sums (`bench/hc_up1_check.cpp`). No new spills: 192 builds, 0 spill messages,
    on the B580 / B60, B70, Lunar Lake and Panther Lake with both compilers. The other models' golden hashes equal main's.
  - Two spills in main's kernels showed up on the laptop with Qwen4's Q5_K weights; `docs/spills.md` lists them.

- **The spill check counts Xe2's spills.** `tools/kernel_isa.sh` and `kernel_isa.ps1` looked for the word "scratch"
  in the GPU assembly. On Xe2 (B-series, Lunar Lake, Panther Lake) the compiler writes a spill as a memory message
  through the scratch surface, which never says it, so every Xe2 spill read 0. Both count that form now. For example,
  `attn_fx` on a B580 / B60 (bmg-g21) has 167 spill messages with Windows' compiler.
- **`kernel_isa.ps1 -DriverIgc`** compiles with the installed graphics driver's own compiler instead of ocloc's, for
  any GPU. The Windows drivers spill kernels that Linux's compiler builds clean, and this shows it without the card.
- **The earlier "no spills on B-series" notes checked again** with the corrected count, both compilers, on B580 / B60
  (bmg-g21), B70 (bmg-g31), Lunar Lake and Panther Lake: the sampled-token compaction, the head's argmax, the MoE
  combine, Inkling's convolutions and its decode attention. None spills; the notes in `docs/before-after.md` say so.
- **`ARC_ATTN_FX_QRE=1` (opt-in): the prompt attention without its spill on Windows B-series.** On Windows, the
  B60, B70 and B390 spill `attn_fx` 2.2-2.5 KB a thread at 256-dim heads (every Qwen 3.5 / 3.6 / 3.8 model); Linux
  doesn't. With this switch each 32-key span reads the query again from cache instead of holding it in registers. It
  computes the same numbers, and the start-up check against `attn_q8` runs on it.
  - Compiled offline with the Windows driver's compiler for the B580 / B60, B70 and B390: 158-165 spill messages
    before, 0 with the switch.
  - It's off by default until B60 / B70 owners time it against the default on Windows. Reading the query again cost a
    B70 time once, before the spill was known. `zero/xe2/engine_xe2.h` holds the default per GPU kind.

- **The H8 norm and weight kernels no longer spill on Alchemist and the Arc 140T.** Owners reported
  `rmsnorm_h8r`, `gated_norm_h8r` and `attn_gate_h8r` spilling 1.3-1.5 KB a thread there (#117, #99), and
  `h8r_weights` 128 bytes on Alchemist (#99).
  - The three norms now build in their form 2 on GPUs with 8-lane sub-groups: Alchemist, the 140T, and Meteor /
    Arrow Lake, which already used it. Form 2 passes the rotated values through local memory. The B-series and
    Lunar Lake keep form 0, which doesn't spill there and runs fewer instructions.
  - `h8r_weights` now does its rotation's lane steps one value at a time.
  - Both write the same numbers bit for bit. On the laptop the golden hashes of the 4B, 9B and 27B equal main's, and
    the 9B's logits are the same with `ARC_H8N_FORM=0`, `1` and `2`.
  - Intel's offline compiler (26.40) builds them with 0 spills on Alchemist, the 140T, Meteor Lake, Lunar Lake and
    the B-series. The owners' drivers will confirm it.
  - `ARC_H8N_FORM=0` / `1` / `2` still picks a form on any GPU.

- **The contributor kit keeps the server's host-weights line (#123).** Section F's excerpt of `serverz --ctx auto`
  now includes "X GiB of the weights in host memory". The server's plan counts the encoder reserve and the snapshots,
  so it can put more of the weights on the host than `runz` does: on a B580 12 GB with the 27B it kept 7.80 GiB of
  them on the GPU against `runz`'s ~10.3, about 2.5 GiB more on the host.
  The excerpt dropped that line, so the kit didn't show why the server's generation can be slower than `runz`'s.
  Both `contrib_kit.ps1` and `contrib_kit.sh`.

- **`ARC_XPLACE=3`: the placement check again after the prompt runs (#123).** `runz --bench-pp` rates every large
  buffer and the expert cache's pieces once more after its prompt passes. A buffer the driver moved to system memory
  after the load then shows. With `=2` or `=3` each buffer's line names where it was made (`engine_alloc.h:164` is
  the MoE W8 area). It's for a B580 12 GB whose Inkling 2 Mini pp512 fell from 328 to 37 tok/s with
  `ARC_GEMM_SHARED=1`: the same kernels and launches, with three of them 9-40x slower. Nothing else changes; the
  default (`1`) checks at load as before.

- **The RAM tier holds the experts the GPU's cache does not, by default (#133).** `ARC_XTIER_COMP` is now on wherever
  there is a RAM tier (discrete cards) and the tier can't hold every expert by itself; `ARC_XTIER_COMP=0` gives the
  old tier, which kept the experts read first. Three owners' runs on 2026.12.03.03, the same answers both ways:
  StealthDrifter's B580 12 GB, the 35B-A3B Q3_K_M, 35 recorded requests: the SSD read 815 -> 215 GB (automatic
  5.7 GiB tier) or 21.9 GB (`--expert-ram-gb 7.5`), generation median 23.5 -> 41.0 / 45.0 tok/s. menaechus' B580,
  Inkling 2 Mini Q4_K_M, a 1,484-token prompt and 268 tokens: generation 6.19 -> 12.23 tok/s, first token
  12.9 -> 10.7 s, the SSD 62.3 -> 20.7 GB. hb12za45b-collab's Pro B70, Inkling Q4_K, six requests: the SSD
  196.5 -> 132.3 GB. The load line says the tier holds what the cache doesn't; `ARC_XRAM_FILL=1` is ignored unless
  `ARC_XTIER_COMP=0`. Integrated GPUs have no RAM tier and are unchanged.

- **Fixed: "expert cache: no free slot for layer N" with a small cache and long chunks (#134).** A B580 12 GB with
  Flash Next IQ3_XXS stopped a 16K prompt at `--chunk 8192` (615 slots, 512 experts a layer). Each cache pool holds at
  least one layer's experts, so a free slot always exists as long as every slot is on the pool's least-recently-used
  list. A slot could leave that list for good: taking a slot out that wasn't on it emptied the whole list. Now that
  does nothing. If a search still finds no slot, the slots that fell off the list are put back, one line says how
  many, and the prompt goes on. The error stays only for a pool with too few slots, and now gives its counts. The
  laptop can't reproduce the B580's case (546 slots, chunk 8192, 16K: it finished), so the line, if it appears, is
  what tells which path lost the slots. The logits are the same bit for bit.

- **Fixed: the Linux test guard refused on a GPU hang record more than 12 hours old (#130).** `bench/gpu_guard.sh`
  counted any record of this boot, so a kit run a day after a hang stopped every step at it, while the engine and
  `gpu_guard.ps1` already treat a record over 12 hours old as stale. It now reads the record's `time=` the same way. The
  contributor kit's last-lines excerpts (`contrib_kit.sh` / `.ps1`) now start at the record's `time=` line when the
  record began before them, so the `time=` / `program=` / `kernel=` lines are kept.

- **Fixed: on Linux an integrated GPU's `--ctx auto` plan could leave the system no RAM (#127).** An iGPU's share is
  system RAM, and Linux's driver offers nearly all of it: tof06's Arc 140T (31 GB of RAM, a 28.51-GiB share) planned
  Inkling at 487,424 tokens with 0.00 GiB left, and the GPU was lost at the first prompt (ENOMEM). Every memory plan
  on an integrated GPU (`--ctx auto`, the `--ctx` check, the expert cache, resident weights) now counts at most the
  RAM less max(4 GiB, 1/8 of it), the same 4 GiB the host-weight plans already keep; a line at load says so when it
  binds. On the 140T that is about 1.5 GiB less for the context (~45K tokens of Inkling's). On Windows the share is
  about half the RAM and nothing changes: the 125H laptop (31.71 GiB of RAM, an 18.34-GiB share) keeps its plans.
  Discrete cards are not touched.

- **`serverz --trust-local-proxy` (opt-in, #109): a proxy on the same machine that adds forwarding headers.**
  llama-swap and other local proxies add `X-Forwarded-For`, and `serverz` refused every POST carrying it unless it
  came through remote access with a password. With the flag such a request is accepted when its connection comes from
  127.0.0.1 / ::1 and remote access is off; it reaches the model API but not this computer's tools, files, memory,
  slots or remote access settings, and its Host must still name this machine. `serverz` refuses to start with the flag
  while remote access is on (a line says why), and turning remote access on later ends the trust at once. A tunnel
  connects from 127.0.0.1 too, so the help text says to use it only when no tunnel points at the port. Also in the
  launchers' option catalog (`-Opt trust_local_proxy`).

- **Fixed: after unloading the chat model (Settings, or `/v1/server/unload`), a request naming it did not load it
  again.** A model started with `-m <file>` is served under the file's name (`Qwen3.5-4B-UD-Q4_K_XL`), while the
  model list knows it under its own alias. The unload was offered as one a request undoes, since the list holds that
  file, but the request named the old name and got "no chat model is loaded". The server now remembers each name a
  model was served under and loads that file's entry for it; switching back by that name after a model switch works
  the same way.

## 2026-12-03 (unreleased): where a generated token's host waits go

- **`ARC_XTIER_COMP=1` (opt-in): the RAM tier holds the experts the GPU's cache does not (#133).** A mixture-of-experts
  model whose experts fit in neither the GPU's cache nor the RAM tier kept, in the tier, whatever the SSD read while
  the tier had room: mostly the same experts the GPU's cache already held, so a miss that left the cache went back to
  the SSD. With the switch, an expert the cache drops is copied into the tier on the GPU's own command list (no SSD
  read), an expert the cache takes from the tier leaves it and its record is reused, and the SSD's reads stay out of
  the tier. A full tier gives the record of the expert it took in longest ago to the next one the cache drops (never
  a record a copy or the CPU may still read). `ARC_XRAM_FILL=1` is ignored with the switch (a line says so): the
  cache's own experts never enter the tier. Routing is not touched; answers are the same bit for bit. The expert
  line at exit counts the experts demoted, reused, evicted and not kept. `bench\xtrace_sim trace --tier 0.3,0.5
  [--cache 0.5]` compares the policies' SSD reads on a recorded trace (`ARC_XTRACE`), after warm-up and re-reads
  apart. Off by default until a B580 run shows fewer SSD reads.

- **Fixed: JSON output (`response_format` `json_schema` / `json_object`) broke on indented JSON four levels deep**
  (#132). Whitespace was limited to 8 characters in a row, the line break included, so the model couldn't write a
  new line and 8 spaces of indent. It wrote 7, and in an object that takes any key this could turn into a key
  like `": "`. Now a run may hold 2 line breaks and up to 32 spaces or tabs on each line, still bounded so a model
  can't pad forever.
- **Fixed: JSON output with `maxItems` could end in the middle of the value** (#132). Once an array held its
  maximum items, a comma was still accepted, after which nothing could follow, so the reply stopped at `...},`.
  Only `]` may follow now.
- **`runz --slots-check` on Inkling 2 says it is skipped instead of failing.** Inkling 2 holds one conversation at a
  time (the server has kept it at one slot since 2026-11-24): its caches are not yet in a slot's state, so the check
  had run two conversations on one shared state. Conversation slots now refuse Inkling 2 for every caller. Answers
  are unchanged.

- **`gemm_check` on a card too small for the model checks the CPU's one-token products against the CPU's own form.**
  On such a card (an Arc B580 with the 27B), part of the weights live in host memory and the CPU computes their
  one-token products from an 8-bit copy. gemm_check's own test matrices could land there too, and their rows were
  checked against the original weights, so 12 rows failed by the copy's rounding. They now say "host CPU" and are
  checked against that copy. `--chunk N` sets the prompt chunk.
- **Fixed: a new matrix could be computed with an old one's weights on a card too small for the model.** When a
  matrix kept in host memory was freed, the CPU's copy of it stayed behind, and a buffer made later at the same
  address could take that copy for its own, so the CPU computed with the wrong weights. Any run that frees matrices
  and makes new ones could hit it (unloading a model and loading another, gemm_check's test matrices); gemm_check
  showed it, one row 99 % off. The copy now goes with its matrix.
- **runz on a card the model nearly fills sizes its load as serverz does.** Where its plan would overflow the card's
  memory (an Arc B580's 27B: 11.43 GiB on an 11.33 GiB card, "does not fit"), a trial load without the GPU finds by
  how much, and that much more of the weights (plus a 0.25 GiB margin) goes to host memory, said in one line.
  `ARC_HOST_WEIGHTS_GB=N` still decides it by hand. iGPUs are unchanged.
- **`runz --spill-scan --spill-dry` runs its passes when part of the weights is in host memory**, as with MoE
  models (the CPU reads the activations there), and says so.
- **serverz `--ctx auto` says when the room kept for the image / audio encoders moves weights to host memory.** On a
  card the model nearly fills, that room (1.39 GiB for the 27B's encoders) leaves less of the GPU for the weights, so
  more of them are read from host memory and text is slower. A line now gives how much more and that `--mmproj -`
  (no images or audio) keeps them on the GPU. The room itself is kept as it was, so images always work.

- **MoE models whose experts all fit in the GPU's cache skip the per-layer expert check on iGPUs too.** It was on
  only on discrete cards, because an iGPU used to hold too few experts for it to matter. A 32 GB Core Ultra laptop now
  holds every expert of the Qwen3.6 35B-A3B and of Inkling 2 Mini: the host stops waiting once a layer (41 and 49
  waits a token down to 1), generation +2-3 %, the same answers bit for bit. `ARC_XALL=0` turns it off.

- **No host wait in Flash Next's and DeepSeek-V4.1's MoE layers to zero a buffer.** The buffer the experts' outputs
  are summed into is zeroed by a small kernel instead of a fill that waited for the GPU, 48 waits a Flash Next token
  fewer. The answers are bit for bit the same on the models checked; DeepSeek-V4.1 was not run on the laptop (its
  change is the same swap of the fill for the kernel).
- **No zeroing launch at all before the MoE combine** (Flash Next, DeepSeek-V4.1, and Inkling 2's prompt). The
  combine kernel reads its output buffer as zero itself, so the small zeroing kernel above is gone: one launch a MoE
  layer fewer (48 a 512-token Inkling prompt chunk). Bit for bit the same.
- **`runz --bench-pp --prof` profiles the prompt pass alone.** The profile stayed on for the generated token after
  it, so its table counted that token's launches too, and the token ran with a timing event on every kernel.
- **Inkling 2's buffer copies inside a token by a kernel.** They no longer break the token's work into separate
  pieces (11 a token fewer), which replay on the B-series records and runs as one; bit for bit the same.
- **Inkling 2's buffer copies removed.** The copy kernels above cost a B60 2.8 % of its generation speed (23 more
  launches a token, each waiting for the one before). The copies are gone instead:
  - a block's first layer pushes the stream to its block in the launch that computes the new stream;
  - the loop's later passes read the earlier pass's values where they already are.

  Launches a token are 1,387 again (1,410 with the copy kernels), still in one piece for replay, bit for bit the same.
  `tests/test_launch_budget.ps1` now runs the checkout's own kernels whatever folder it starts in.
- **No host wait to copy the expert table of a layer whose experts are part cached, part not** (Flash Next and the
  other MoE models when the expert cache misses). The table is copied in order with the GPU's work, without waiting:
  Flash Next with misses went from 65.5 host waits a token for writes to 6. Bit for bit the same. `ARC_XLIST_SYNC=1`
  gives the old waiting copy.
- **A generated token's first writes without a round trip.** The token's embedding (and Flash Next's per-layer token
  inputs) go to the GPU without the host waiting twice for each: 2 host waits a token fewer on every model, 4 on Flash
  Next. Bit for bit the same.
- **Flash Next doesn't read its per-layer token history back each token.** The host keeps the two token ids it last
  wrote and reads them back only after something else may have changed them (a reset, a prompt, a cancelled reply, a
  switch of conversation): 1 host wait a token fewer, bit for bit the same, drafts' rollbacks included.
  `ARC_PLE_CHECK=1` (a test switch) reads and compares them every token.
- **The server reads only the logits its sampler can use.** Each step, the GPU keeps only the tokens the sampler
  could pick (top-k, greedy, logit bias and penalties included), and the host reads those instead of all 248K logits.
  The host proves the draw is the same as from the whole row, or else reads the whole row. The answers are the same
  text with every sampler setting checked (90 of them, `repeat_penalty` alone among them), drafts (`--mtp`,
  `--dflash`) included. On the laptop, a 4B token with
  penalties or tools takes 54.5 ms instead of 56.5-64 ms; without them, speed is unchanged.
  - The whole row is still read for logprobs, tool / JSON constraints, several slots and split models.
  - runz's `--bench-pp` takes its greedy token from the output head's own launch, without a launch of its own: the
    host reads 8 bytes. It needs 64-bit atomics on the GPU (checked at start; otherwise a kernel of its own finds
    it, as before) and checks itself against the CPU's choice at first use. Flash Next's head reads as before.
  - `ARC_LOGITS_FULL=1` reads every row whole.
  - `ARC_LAUNCH_STATS=1` logs per request how many steps were read sparse.
  - `runz --sample-check` tests it.
- **`ARC_XCPU_KCOPY=1` (opt-in): the CPU's expert results copied into the GPU's sum by a kernel.** With `ARC_XCPU`,
  the rows the CPU computed reach the GPU without breaking the token's work into separate pieces. It reads host
  memory directly, so it checks that the memory is the kind the GPU can read and otherwise copies as before. It can't
  run on an iGPU, so it stays off until a B60 / B70 owner's run gives the same answers bit for bit with it on and off.

- **`ARC_LAUNCH_STATS=1 runz <model> --bench-pp 512 --n 64` names each host wait of a generated token.** Under the
  launches line, a table gives per token, by cause, the host's waits, their milliseconds and the segments they end
  (a segment: the kernels between two commands that are not kernels or host waits, what replay records as one list).
  The causes: the reads, writes, fills, copies and maps of the GPU's memory, and by name the MoE combine's fill,
  DeepSeek-V4.1's candidate fill, Inkling's buffer copies, the MoE routing read, the expert cache, `ARC_XCPU` and
  replay's own wait. Waits on events and other command lists are counted now too. Only the generated tokens are
  counted, never the prompt. With `--prof-gen`, the tokens are generated once without the profile and once with it,
  and a line gives the GPU's idle time per token: the plain step's time less its kernels' own times. Nothing is
  counted or timed without the switches, and results are unchanged with or without them (docs/design-step-waits.md,
  step 0).

## 2026-12-03 (unreleased): replay on by default on the B-series

- **Generation steps replay from recorded command lists by default on B-series cards** (B580 / B570, Pro B50 / B60 /
  B65 / B70, known by PCI id). A Pro B60 replayed every step of Inkling 2 Mini, the 35B-A3B and the 27B with none
  falling back, and the results are bit for bit the same as without it. The speed is within noise for now: most of a
  step is GPU time, and the host waits left inside a step (docs/design-step-waits.md) are the next work. `ARC_REPLAY=0` turns it off.
  Alchemist, the iGPUs and Xe-LP stay off, where replay measured slower; `ARC_REPLAY=1` still turns it on anywhere
  the driver allows. The default is per GPU.

## 2026-12-03 (unreleased): the contributor kit, faster and resumable

- **The spill scan covers every switch set in minutes.** The kit's step S runs the defaults' scan in full and every
  other set with `runz --spill-scan --spill-dry`: after the load, the passes' kernels are made but not run. Each form is
  recorded when its kernel is made, with the driver's spill bytes, so the forms and their spill numbers are the same
  as the full scan's (docs/spills.md has the check); a set costs a load instead of a minute of passes on a big model.
  MoE models still run their passes (the host reads their routing), and runz says so. The engine's self-checks that
  run at a path's first use always run for real, so a dry set takes the same paths as a real run; any other read of
  results nothing wrote during a dry pass is named in a line under the set.
- **Only the switch sets that apply to the model are scanned.** The kit picks them with the launcher's rules (the
  model's words, which runz now prints as `model words: ...`, the GPU kind, one GPU, an option's needs) and lists each
  set it left out with the reason.
- **A step that hangs ends after 10 minutes** (`-StepLimit` / `--step-limit`, default 600 s; it was 30 minutes). The
  runs at depth keep their own limits.
- **A stopped kit picks up where it stopped.** Run it again on the same release: the newest unfinished kit file in the
  folder keeps its finished steps and only the others run (a step that failed runs again). `-NoResume` /
  `--no-resume` starts a new file. The file is saved after every step. A file from another card (`-Device`) or from
  a `-Shared` run is not taken up by a run without them.
- **Progress and `-Only`.** A line per step shows where the kit is, the time so far and an estimate of what is left.
  `-Only S,E` / `--only S,E` runs just those steps (A, P, S, E, G, F, D).
- **No more spill-scan rows cut by other output.** `gpu_guard.ps1` copies only whole lines while a program runs, and
  runz writes each scan row at once; a load message could land inside a row and the kit lost that kernel form.
- **Plain help, and where to post.** The kit's help (its head comment, printed when it starts without a model, and
  `--help` on Linux) begins with the one command to run, where the file lands and `-Device` for a second card, then
  one line per option, as in CONTRIBUTING.md section 1. At the end the kit names the card's thread to post the file in
  (#121-#131), picked from the card it ran on.

## 2026-12-03 (unreleased): the shared GEMM layer, Phase 1 begins

- **The shared GEMM layer's interface, behind `ARC_GEMM_SHARED=1` (off by default).** `zero/gemm/` holds the
  description of one product (`GemmOp`), today's routes, the eight GPU kinds and one catalog per kind listing the routes
  that kind can build (docs/design-shared-gemm.md 3.1, 3.5; plan item 4). The model files' call, `linear`, runs today's
  code unchanged either way, so every result stays bit for bit the same; the model files move onto it in the next
  branches. `ARC_GEMM_PLAN=1` with the switch on names the GPU kind and its catalog once. The switch is registered and
  goes at Phase 4. The GPU kind is the hardware, read from the PCI device ID (`zero/gemm/kind.h`): DG1 is Xe-LP, the
  140T stays the 140T with `ARC_NO_XMX=1` or a driver without DPAS, Lunar Lake is known by its IDs, and the traits
  decide only for an ID not in the table (`tests/test_gemm_kind.cpp`, in `run_tests`).
- **The dense products on the layer.** Every model file's dense matrix (Qwen, Gemma 4, Flash Next, DeepSeek-V4.1,
  Inkling's, the drafters', the NPU path's GPU share), the encoders' (Qwen3-VL, Gemma 4's vision, Qwen3-ASR's text
  model) and gemm_check's now call `linear`, and the FFN's gate and up in one launch (`xw_gu_matmul`, `gemv_gu`)
  `linear_gu`. Bit for bit with the switch off and on. `tests\test_launch_budget.ps1` keeps the caller's
  `ARC_GEMM_SHARED`, so the launch counts can be checked with the layer off and on.
- **The MoE experts and the float products on the layer.** The experts' gate / up, down and CPU share (`experts`), the
  MoE router and shared expert, and the f32 / bf16 products (`linear_f32`: Gemma 4's and Flash Next's routers, the
  DeltaNet a / b input, Flash Next's HC mixers and PLE block, Inkling's and DSpark's f32 rows) and the encoders' f16
  GEMMs (Qwen3-VL, Gemma 4's vision and audio, Qwen3-ASR's audio) go through the layer. Each passes today's code with
  the route it takes (`expert_rg`, `expert_gemm`, `expert_small`, `expert_tile`, `expert_cpu`, `f32`, `vit_f16`);
  with the switch on the layer notes the route and checks that the GPU kind's catalog lists it (a warning once if
  not). The dense H8 and XMX products already went through `linear` (they are branches of `matmul`). Bit for bit with
  the switch off and on.
- **A split model's shards on the layer.** The shards' output projections (`tp_out`, `tp_out_hc`, the overlapped sum's
  part) and the DeltaNet a / b projection of a split model (`gdn_ab`) call `linear`: every GPU product of one model,
  on one GPU or several, now goes through the layer. Bit for bit with the switch off and on (`ARC_TP_SIM=1`, 2 and 3
  shards).
- **The layer's spill record.** With the switch on, every kernel a route builds is recorded once with the GPU kind,
  the route (`matmul`'s own branches now name theirs: `gemv`, `gemv_mt`, `h8`, `x16`, `tile`; `xw_gu` / `gemv_gu`
  for gate and up) and the driver's spill and private bytes; `ARC_GEMM_PLAN=1` prints each as a `gemm-layer: form`
  line. The contributor kit's new `-Shared` (`--shared` in `contrib_kit.sh`) runs every step with the layer on, keeps
  those lines in step A and counts the forms and the spilling ones. Check-only: nothing is chosen by the record yet.

## 2026-12-03 (unreleased): gemm_check on two-pass models and small staging buffers

- **gemm_check no longer reports false failures with Gemma 4 26B / 31B, Qwen3 dense and Qwen3-ASR.** These models
  run each matmul on two int8 activation planes, the second holding what the first rounds away; gemm_check's
  raw-rows and W8 references took the first plane alone, so every such row failed by about the second plane's size
  (err 2e-3 to 7e-3 against the 1e-3 limit: 784 rows on a B50, every row on an A770, #125). They now take both
  ("..., two planes"), as the H8R reference does since 2026-12-02. Qwen3-ASR 1.7B on the laptop: 1,222 not ok -> 0.
- **No ERROR rows from small staging buffers.** A just-in-time case gets staging buffers of its own size, but the
  engine's size check (2026-12-02) still saw the model's: every case larger than the model's own matrices of that
  role stopped with "larger than the staging buffers" (440 rows on the B50 with Gemma 4 26B, #125). The check now
  sees the case's buffers. The engine and its numbers are unchanged: both were gemm_check's own faults. The
  stacked-rows and SwiGLU cases make their weights another way and kept the old sizes: 2 ERROR rows left on the B50
  ("stacked rows (prompt)"), now gone too. On the laptop the 4B and Qwen3-ASR 1.7B stay at 0 not ok.

## 2026-12-03 (unreleased): `ARC_DUMP_ROWS` with Gemma 4

- **`runz` with `ARC_DUMP_ROWS=file` now writes Gemma 4's residual rows** after each half of every layer, as for the
  other models; the Gemma layer returned before the dump, so the file stayed empty (duracell, #125). Debug only: the
  logits are unchanged.

## 2026-12-03 (unreleased): the launchers ask only for the model

- **Select a model and press Start: the rest is picked for you.**
  - Both launchers show a plain summary of what Start will do: the GPU, the context, the memory (Windows), how much
    RAM is kept to make prompts faster, and the drafting and images picked.
  - After the start they say where to open the chat and give the API's addresses (OpenAI, Anthropic, Ollama).
  - Every other option sits under **Advanced**, closed by default. On Windows that is the drafting, images,
    switches, context and memory bar that were on the main panel; on Linux the full-screen menu's switches, plus the
    context, the decoded weights kept, API only and the GPUs.
- **The decoded weights can be turned off from the launchers.**
  - Windows: Advanced > Decoded weights kept > off; `zero-server start -BudgetGb 0` now passes `--budget 0`. Before,
    0 meant automatic and nothing turned the copy off. A 0 saved in `launcher.json` by an older launcher is read as
    automatic.
  - Linux: `--budget off` or the menu's Advanced.
  - The memory estimate drops the copy when it is off.
- **Every recent change is in the launchers, or is said to stay a switch.**
  - Fit sits under Advanced.
  - A larger context than fits now reads "fits with the decoded weights made just in time" or "the server tries part
    of the weights in RAM". It no longer reads "won't fit": since item 3 C the server serves such a context through
    the memory tiers.
  - The GPU order (#120): `zero-server -GpuOrder`, Advanced > GPU order on Windows, `zero-launcher.sh --gpu-order`.
  - The layer split's shares: Advanced > Layer shares on Windows.
  - The kv-head attention split over 3+ GPUs (#112) is a catalog switch now, "Attention by kv-head (3+ GPUs)",
    greyed below 2 GPUs and for dense models.
  - `ARC_TOOL_PREFIX` (#111) and `ARC_INK_CHUNK_AUTO` stay failsafes. Inkling 2's iGPU chunk is automatic and the
    Prompt chunk field still sets one.
  - The table is in `docs/launcher-design.md`.
- **`/health` reports what the server runs with:** `model`, `n_ctx`, `fit`, `gpus`, `split`, `webui`, beside the
  decoded weights kept.
  - A layer split's `/props` `gpus` said 1; it now gives the GPUs.
  - The Linux launcher's ready line adds the context and the split.

## 2026-12-03 (unreleased): resident decoded weights as large as memory allows, and always said

- **runz keeps the decoded weights resident where they fit, as the server does.** Without `--budget` it no longer
  stops at a fixed 9 GB: where the model, its decoded copy and the run's context fit the GPU, every layer's copy stays
  resident. The 9B on the laptop: a 512-token prompt 295 -> 495 tok/s (4K the same, 467), with 6.6 GiB more of the
  GPU's share (system RAM on an iGPU). Logits bit for bit. `--budget N` works as before; `--budget 0` decodes just in
  time.
- **No 16 GiB ceiling on iGPUs with a large share.** The decoded copy of a just-in-time model's first layers (iGPUs with
  16-lane XMX and a GPU share of 64 GiB or more, as on discrete cards) now takes the room the context leaves, as on a
  card; 16 GiB was the one size measured, not a limit found.
- **Always said where it lives:** runz and the server name the GiB at start, in system RAM or GPU memory, "for faster
  prompts", "not a leak", and how to free it (the partial copy's line too); `/health` gives `w8_resident_bytes` and
  `w8_in`, `/props` `memory.w8_resident` and `memory.integrated`; the Windows launcher's running-server panel,
  `zero-server doctor` and the Linux launcher's "ready" line show it; the speed / auto option text and `--budget`'s
  cost name the RAM.

## 2026-12-02 (unreleased): no command lists on Iris Xe / UHD

- **The contributor kit no longer tries `ARC_BATCH=64` on Iris Xe and UHD iGPUs (Xe-LP), and the launchers no longer
  offer it there.** On an i7-1355U's Iris Xe under Linux (runtime 26.05) a token's kernels sent as recorded command
  lists never finished: the GPU hung for the kit's full 30-minute limit, twice (#130). The kernel the hang record names,
  the 9B's output layer (`gemv_v`), is only the list's last one: it runs in every other set there, and the offline
  compiler builds it without spills on Tiger, Alder and Raptor Lake. `ARC_BATCH` was never on by default there; the
  option listed no GPU kinds, so the kit's spill scan took it on every PC. It now lists every kind but Xe-LP.
  `docs/options.md` regenerated (two options it had missed).

## 2026-12-02 (unreleased): `runz --bench-pp` with a short generation

- **`runz <model> --bench-pp N --n 16` (or fewer tokens) no longer stops with "context overflow"** on the first run
  after a build. Its warm-up of the generation kernels started where the prompt warm-up had left off, past the
  context sized for the prompt and the tokens. Any model (#125 found it on Gemma 4; the 4B shows it too). Later runs,
  with the kernels' warm-up marker in place, were not affected.

## 2026-12-02 (unreleased): Flash Next's attention without spills on Meteor Lake and Arrow Lake

- **On Xe-LPG iGPUs, Flash Next's precise-mode attention no longer spills registers.** Each sub-group of `attn_fa`
  now works on 2 query heads instead of 4, so its output fits the register file. The laptop's driver reported 3.3-3.5
  KB a thread before and 0 now. The logits are the same bit for bit, and the prompt and generation speed are the same
  within noise. Other GPUs keep 4; `ARC_ATTN_FA_GQ=n` sets the number on any GPU, for the owners' tests.

## 2026-12-02 (unreleased): a test form of the float attention for Linux's spill

- **`ARC_ATTN_FA_DEFS=-DFA_U1` builds `attn_fa` without its two-way loop unrolls.** Under Linux the A750, the Arc
  140T and Arrow Lake-S report it spilling 2,592 bytes a thread (#117). That is the attention of Flash Next's precise
  mode and of `--attn-f32`. This form keeps one key or value row a lane in registers instead of two; the arithmetic is
  the same, in the same order, so the logits are the same bit for bit. Opt-in, for the owners' spill scans and
  timings; the default is unchanged.

## 2026-12-02 (unreleased): the fused H8 norm for wider rows on Meteor Lake and Arrow Lake

- **On Xe-LPG iGPUs the norm and H8's rotation now run as one kernel for the 9B too.** It was on only for rotation
  blocks of up to 512 values (the 4B), because a compiler count said the 1,024 form spills. That form now builds in the
  shape that does not spill (`h8n_rotate`'s form 2), and the laptop's driver reports 0 for it. The laptop's 9B, 4K
  prompt: the norm and the rotation 441-445 ms -> 358-362 ms, about 80 ms less; tok/s within noise. The same logits
  bit for bit. `ARC_H8_NORM=0` turns the fused norm off as before; `ARC_H8N_FORM=0` keeps the old shape.

## 2026-12-02 (unreleased): a test form of the XMX prompt attention for the Windows drivers' spill

- **`ARC_ATTN_FX_DEFS=-DFX_QRE` builds `attn_fx` without holding the query in registers.** The Windows drivers report
  the prompt attention spilling 2.2-2.5 KB a thread on the B390, B60 and B70 (#117); Linux reports 0. In this form each
  32-key span reads the 8 query rows again from memory (L1) instead of holding them: 32 registers fewer, the same bytes
  into the same matrix instructions, so the same results. Opt-in, for the owners' spill scans and a speed A/B on
  Windows; the default is unchanged.

## 2026-12-02 (unreleased): two other shapes of the fused H8 norms, for spill scans

- **`ARC_H8N_FORM=1` / `=2` (opt-in) build the fused H8 norm kernels' rotation in another shape.** On Alchemist and
  the Arc 140T under Linux, `rmsnorm_h8r`, `gated_norm_h8r` and `attn_gate_h8r` spill 1.3-1.5 KB a thread (#117);
  this laptop's driver builds them without a spill, so it cannot tell which change fixes them. Form 1 tests each store
  on its own instead of one branch around all of them; form 2 puts the rotated values back in local memory and packs
  them from there, so they are not held across the barrier. Both give the same rotated words and scales: the 27B's and
  the 4B's logits with H8 on are the same bit for bit in forms 0, 1 and 2. The default is unchanged.

## 2026-12-02 (unreleased): two Qwen kernels no longer spill registers

- **`gdn_conv` and `attn_prep` fit their registers.** Every Qwen 3.5 / 3.6 / 3.8 model runs both on every token, and
  drivers reported them spilling: `gdn_conv` 1.0-1.7 KB a thread and `attn_prep` 0.2-0.6 KB on the laptop's Core Ultra
  5 125H, Alchemist, the Arc 140T and Arrow Lake (#117). `gdn_conv` now reads each channel's four conv weights where
  it uses them instead of holding all of them; `attn_prep` takes each RoPE partner value in its own step instead of
  all 16 first. The laptop's driver now reports 0 for both (the 4B's spill scan: 0 of 61 kernel forms spill, 3
  before). The same sums in the same order: the logits bit for bit as before.

## 2026-12-02 (unreleased): the memory plan under every share size

- **`--fit auto|speed|context|weights`: what `--ctx auto` puts first when memory is short.** Auto, the new default,
  keeps the faster form (decoded weights resident, every weight on the GPU) when it leaves at least 75 % of the most
  context any form gives, and the most context otherwise. Speed is the rule before, with the two fixes below. Context
  gives the most context; weights does the same and also puts part of the weights in RAM on a discrete card (over
  PCIe, slower generation). The launchers have it as Auto / Speed / Context under Advanced (the Windows launcher's
  Advanced part, the Linux launcher's options screen), kept with the profile; the main path keeps Auto. On the laptop's
  iGPU: the 4B at an 8.5 GiB share gets 180,224 tokens under auto where the old rule took 4,096; the 27B at 15.5 GiB
  gets 110,592 (2.32 GiB of its weights in RAM, generation 2.5 % slower) where it took 8,192.
- **A large `--ctx` loads through the memory tiers in every mode.** A dense model given a context the resident form
  cannot hold takes the fastest form that holds it (resident, the default budget, just in time, part of the weights in
  host memory) and says which: 131,072 and 262,144 tokens load and answer on the 4B, 9B, 27B and 35B at 8, 12 and 16
  GiB in every mode, with a "does not fit ... expect paging" warning where no form holds it on the GPU.
- **Resident decoded weights are never silent.** The server's start line says how many GiB they take, where (system
  RAM on an iGPU, GPU memory on a card), that they are there for faster prompts and not a leak, and that `--budget 0`
  frees them. The Windows launcher's model details and fit line show the same figure (`serverz --list-models`:
  `memory.w8_resident`, `memory.integrated`).
- **`--ctx auto` no longer loads more than it planned.** Where it chose the weights decoded just in time because keeping
  them decoded on the GPU left no room for context, the load still kept them decoded: the 4B under an 8 GiB share
  planned 147,456 tokens and took 9.04 GiB. The load now takes the plan's own choice: 6.32 GiB.
- **A model that loads with less memory no longer gets refused with more.** The 27B loaded on a 12.5 GiB share (part
  of its weights in host memory) and on 15.5 GiB, but was refused from 13 to 15: its weights were under the line where
  part of them goes to host memory, yet left no context. Now that case puts part of them in host memory: 73,728 to
  102,400 tokens there.
- **The server's memory line names the room a streamed-expert model keeps beside its expert cache** ("expert staging"):
  Inkling 2 Mini's said "left 0.78", which read as memory planned and not used.
- **The start log no longer shows another model's plan.** Two `--ctx auto:` lines of the model list's scan were
  printed at the info level, so a 35B start said "1.05 GiB of the weights in host memory" (the 4B's); they are now
  printed only for the model being loaded, as the scan's other lines (issue #39).
- Every model runs as before (their logits bit for bit); what changes is which form and context `--ctx auto` and a
  large `--ctx` pick.

## 2026-12-02 (unreleased): gemm_check without a dense model's weights

- **`gemm_check` no longer puts a dense model's matrices on the GPU.** Its checks run on matrices of their own, so
  the model's took the room a check needs: an A770 16 GB skipped 208 cases of the 27B as "no room". Now the 27B's load
  takes 2.18 GiB on the laptop instead of ~13 (10.79 GiB of matrices left out), the 4B's 0.42. A matrix left out has
  no memory behind it, and anything that reaches one stops with an error naming it (a new `no_weights guard` row
  checks that). A model with experts loads as before. The laptop's table is the same as before, row by row; models
  run as before (their logits bit for bit).

## 2026-12-02 (unreleased): checks from the GEMM inventory's table B

- **Five failsafes and fixes from the GEMM inventory's audit (table B).** The XMX result cache is kept apart for the
  Arc 140T preset, so a run with the preset no longer reuses the plain device's answer; a streamed layer whose weights
  are not 512-byte aligned stops with a message instead of reading the wrong rows; a weight larger than its staging
  buffer stops with a message before decoding past the buffer's end; a kernel's spill warning is said once per build
  options and device, not once per name; and an OpenCL error goes through the log and the GPU failsafe's exit code
  like a Level Zero one. Inkling's chunk line is printed once, and not in a dry memory plan. Bit-identical: the logits
  of the 4B, 27B, 35B and Inkling 2 Mini as before, and `gemm_check --quick` passes. The inventory gains the steering
  switches table H left out (93 rows, each with its fate).

## 2026-12-02 (unreleased): Inkling 2's attention buffers

- **Inkling 2's attention rows share memory with its experts' outputs**, which are never in use at the same time: about
  55 KB less GPU memory a prompt-chunk token (0.2 GiB at chunk 4,096), left to the expert cache. The same answers, bit
  for bit. `ARC_INK_ATTN_OWN=1` gives them buffers of their own again.

## 2026-12-02 (unreleased): Inkling 2's prompts on integrated GPUs

- **Inkling 2 reads prompts of 1,024 tokens and more up to 1.5x faster on integrated GPUs.** Its prompt chunk is 4,096
  there (it was 512), and the experts of a chunk of more than 1,023 tokens go through one int8 GEMM, each decoded once
  a chunk instead of every 16 tokens; shorter chunks keep the per-tile kernels, faster there. On a Core Ultra 5 125H,
  Inkling 2 Mini: 1,024 tokens 143-150 -> 188-195 tok/s, 4,096 128-130 -> 197-202, 16,384 84-91 -> 113-121, 32,768
  54-64 -> 75-80; 512 tokens as before. The chunk's buffers take ~0.5 MB a token more (~1.8 GiB at 4,096); where the
  GPU's share cannot then hold every expert, the rest come from the RAM tier. Not bit-identical in long prompts (the
  experts' sums in another order): against an f32 reference over 2,048 prompt tokens the KL mean is 0.0056 (0.0067
  before) and the top token agrees as often. `ARC_INK_CHUNK_AUTO=0` keeps chunk 512 per tile; `--chunk` sets the chunk;
  `ARC_INK_MOE_GEMM=0` keeps the per-tile kernels; `ARC_INK_MOE_GEMM_MIN=N` moves the GEMM's start.

## 2026-12-02 (unreleased): a split model's GPU order

- **A model split over several alike cards puts the best-linked card first.** GPU 0 does the most work (the largest
  shares, the shared expert, the head), so a card in a slow slot there slows every token. At the start the GPUs the
  split takes are timed copying to and from host memory, and the fastest becomes GPU 0; cards within 15 % of each
  other keep the driver's order. The result is kept in `gpu_order.txt` and timed again only when the driver or the
  GPUs change. `ARC_GPU_ORDER=a,b,...` sets the order by hand. One GPU, and the integrated GPUs, are not touched.
  On 3 Arc Pro B50s with the driver's first card in a PCIe x4 slot: a 512-token prompt about 3-4 % faster. By
  catduckgnaf (PR #120, issue #113).

## 2026-12-02 (unreleased): faster tool-call checks

- **The server checks a constrained tool call's next token 4-41x faster.** When a tool call is held to its schema,
  each step tests the whole vocabulary against the call so far; the candidates now share the work done for the part
  they have in common instead of each starting again from the call's beginning. The verdicts are the same: 829
  million compared with the old check on Qwen and Gemma tool calls, none different. `ARC_TOOL_PREFIX=0` brings the
  old check back, as a failsafe for one release. By catduckgnaf (PR #111).

## 2026-12-02 (unreleased): the 35B's attention over 3 GPUs

- **`ARC_TP_ATT_KVSPLIT=1` (opt-in): a MoE model's attention split by kv-head when there are more GPUs than
  kv-heads**, as the 35B-A3B over 3: two GPUs do the attention, one kv-head each, and the third skips it. On 3 Arc
  Pro B50s: a 64K prompt 11 % faster, generation after it faster, 0.57 GiB less per GPU; a 4K prompt 3.5 % slower. It
  stays off by default: the same top token as the f32 reference 97.8 % of the time, just under the 98 % the rule
  asks. Off, the answers are the same bit for bit. By catduckgnaf (PR #112).

## 2026-12-02 (unreleased): Inkling 2's buffers

- **Inkling 2 takes less GPU memory for its working buffers** (0.05-0.21 GiB, more with a long context and a big
  prompt chunk), left to its expert cache: two buffers it never used are no longer made (the layer-major prompt
  stream other models use, and the shared expert's output). The answers are the same, bit for bit.

## 2026-12-02 (unreleased): gemm_check with two-pass H8

- **`gemm_check` checks H8's prompt GEMMs right with `ARC_H8_Q2=1`** (two int8 planes, the value and its residual):
  its reference took the first plane only, so every H8 row reported a failure about the residual's size while the
  answers were closer to the exact ones. The reference takes both planes now: the 4B's 780 H8 rows pass with it, as
  without it.

## 2026-12-02 (unreleased): replay of generation steps

- **`ARC_REPLAY=1` (opt-in): every model's generated tokens replayed from recorded command lists.** The first token's
  kernels are recorded once into mutable command lists; each later token updates only what changed (the position, a
  ring's slot, a buffer) and submits the lists again, instead of appending every kernel anew. The same kernels with the
  same arguments in the same order: the same answers bit for bit. It is for discrete cards, where appending a kernel
  costs the most (Intel's replay probe on a Pro B60: about half the launch time); on integrated GPUs launches are
  cheap and it is slower (a Core Ultra 5 125H: 8 % slower), so it stays off there. Drafting's verification steps, the
  DSpark drafter, the profiler and split models run as without it. The start line says whether the driver offers it
  and the exit line counts the steps replayed and any that fell back, with the reason.

## 2026-12-02 (unreleased): Inkling 2 on Panther Lake

- **Inkling 2's attention for new tokens runs in 32-lane sub-groups on Panther Lake iGPUs (Arc B390 and the other
  Xe3 iGPUs)**, as their non-matrix kernels should: 4 values of each head a lane instead of 8. Other GPUs keep 16
  lanes. Not bit-identical to the 16-lane form (the lanes' sums add in another order); against an f32 reference,
  token by token over 2,048 generated tokens, the KL mean is 0.0063 either way and the top token agrees as often.
  `ARC_INK_ATTN_DEC_SG=16` keeps 16 lanes there; `=32` asks for 32 elsewhere.

## 2026-12-02 (unreleased): two fixes from users' runs

- **`gemm_check` no longer reports the SwiGLU-in-the-up-GEMM rows as errors with two-pass activations** (#117: 12 `not ok`
  on a Pro B50 with Gemma 4 26B). The engine never takes that fused form there (Gemma 4, `ARC_H8_Q2`); the rows now
  say `not taken`.
- **A GPU that runs out of memory while the expert cache fills no longer stops the load** (#118: GPU 2 of three Pro
  B50s with Flash Next). The cache gives back its last piece, says so in one line, and the model runs with the slots
  it filled; the answers are the same.

## 2026-12-02 (unreleased): Inkling 2 on B-series

- **Inkling 2 runs 2.4x faster on prompts and 2.3x faster in generation on Arc B-series cards (B580, Pro B50 / B60 /
  B70 / B65)**, with four of its switches now on by default there: on an owner's Pro B70, a 4,096-token prompt 448 ->
  1,062 tok/s, generation 17.3 -> 39.4 tok/s; after a 32K prompt 527 / 29.8. `ARC_INK_ATTN_PP`, `ARC_INK_ATTN_DEC`,
  `ARC_INK_CTRL_TILE` and `ARC_INK_MOE_GEMM` each turn off with `=0`.
- **Inkling 2's decode attention (`ARC_INK_ATTN_DEC`) is on by default on every GPU** (it was on integrated GPUs and
  Alchemist only).
- **On Alchemist cards `ARC_MOE_GU2` now applies to generation only**, as on integrated GPUs: in prompts the per-tile
  form with it was 6 % slower on a B70, and with the expert GEMM on (the default there) prompts do not use it.

## 2026-12-02 (unreleased): Inkling 2's attention for new tokens

- **Inkling 2's attention for each new token takes about a third less time**, with the same results bit for bit: it
  loads the next 4 keys' rows before working on them, instead of waiting on each key's in turn, and the cache keeps
  each KV head's keys together. On a Core Ultra 5 125H, Inkling 2 Mini's attention a token after a 4,096-token prompt
  29.2 -> 19.7 ms, after 16,384 tokens 45.0 -> 32.1 ms. `ARC_INK_ATTN_DEC_KB=1` loads one key at a time as before.

## 2026-12-02 (unreleased): Inkling 2 on Alchemist

- **Inkling 2 runs 2.8-3.3x faster on prompts and 1.7-2.0x faster in generation on Arc A-series cards (A770 / A750 /
  A580)**, with six of its switches now on by default there: on two owners' A770s, a 4,096-token prompt 252 -> 836 and
  313 -> 868 tok/s, generation 10.7 -> 18.5 and 11.8 -> 23.6 tok/s. The first prompt after the expert GEMM's kernels
  are new is slow while they compile; they are cached for later starts. `ARC_INK_ATTN_PP`, `ARC_INK_ATTN_DEC`,
  `ARC_INK_DOWN_TILE`, `ARC_INK_CTRL_TILE`, `ARC_MOE_GU2` and `ARC_INK_MOE_GEMM` each turn off with `=0`. B-series
  cards keep their defaults until they are measured.
- **On B-series cards, Inkling 2's expert GEMM (`ARC_INK_MOE_GEMM=1`) now checks its XMX tiles before using them.**
  The expert types it decodes to plain int8 per 32 (Q8_0, Q5_0, IQ4_NL, and NVFP4 with `ARC_NVFP4_FOLD=1`) ran on
  an XMX tile the start-up check did not cover; it now compares that tile with DP4a bit for bit, and a difference
  keeps DP4a for those tiles alone, with a line saying so. NVFP4 read exactly per 16 never runs on XMX (it has no
  XMX form). Alchemist cards are unaffected: these tiles run on DP4a there.
- **The launchers start Inkling 2 with its DSpark drafter** (#119): `zero-server start`, the launcher window and
  `./zero-launcher.sh --model <file>` find `dspark-*.gguf` next to the model, in any snapshot folder of its Hugging
  Face repository (unsloth's drafter came in another commit than the model), or a drafter for the same model in
  another repository, and pass `--dspark` to the server, as `--mtp` is passed for models with an MTP block. Before,
  only `serverz --dspark FILE` by hand drafted. Off with `-Drafter off` / `-DSpark off` / `-NoMtp` (Linux:
  `--dspark off`), the window's Drafting: Off; another file with `-DSpark <file>` / `-Drafter <file>` (Linux:
  `--dspark FILE`); `-Drafter dspark` asks for it and says so when none is found. Presets keep `DSpark`. Never passed
  for another model, and `--mtp` is no longer passed for an Inkling 2 file outside the model list.

## 2026-12-01 (unreleased): MoE expert tiles without spills on iGPUs

- **Inkling 2's controllers run as a tiled product in prompts on integrated GPUs**, with the same results bit for bit:
  on a Core Ultra 5 125H, Inkling 2 Mini's 512-token prompt 102 -> 120 tok/s, 4,096 tokens 60 -> 66.
  `ARC_INK_CTRL_TILE=0` turns it off; on a discrete card `ARC_INK_CTRL_TILE=1` turns it on (not measured there yet).

- **Two more forms of Inkling 2's prompt attention to try, opt-in:** `ARC_INK_ATTN_PS=S` (each row's keys in slices)
  and `ARC_INK_ATTN_QB=1` (query blocks with the keys staged in local memory). On a Core Ultra 5 125H both are slower
  than the default and less close to an f32 reference at some lengths, so they stay off; they are there for GPUs where
  they may pay.

- **Inkling 2 reads long prompts much faster on integrated GPUs.** Its prompt attention runs one sub-group a row and
  query head, without the old kernel's table and barriers: on a Core Ultra 5 125H, Inkling 2 Mini's 512-token prompt
  102 -> 129 tok/s, 4,096 tokens 60 -> 109. Not bit-identical: against an f32 reference the KL mean is 0.0045 (0.0037
  before), the top token agrees as often. `ARC_INK_ATTN_PP=0` turns it off; on a discrete card `ARC_INK_ATTN_PP=1`
  turns it on (not measured there yet).

- **Inkling 2 generates faster on integrated GPUs, more so in long conversations.** Its attention for new tokens
  splits the keys over many work-groups: on a Core Ultra 5 125H, Inkling 2 Mini after a 4,096-token prompt 7.0-7.8 ->
  9.2-9.6 tok/s, after 16,384 tokens 5.2 -> 8.1. Not bit-identical (another order of sums): against an f32 reference,
  token by token, the KL mean is 0.0040 (0.0035 before) and the top token agrees as often or more.
  `ARC_INK_ATTN_DEC=0` turns it off; on a discrete card `ARC_INK_ATTN_DEC=1` turns it on (not measured there yet).

- **`gemm_check` runs most of its cases on a 16 GB card with a MoE model** (the kit's proof step). It loads the model
  with a 1 GiB expert cache (unless `ARC_XCACHE_GB` is set): the automatic size filled the card, and an A770 with the
  35B-A3B skipped 832 of 1,005 cases for lack of room. The expert checks run through the smaller cache with the same
  values.
- **The Linux kit gives a linked model's size** (`stat -L`): a model reached through a symbolic link said "0.00 GB".
- **Inkling 2's prompt experts through one GEMM a layer, opt-in: `ARC_INK_MOE_GEMM=1`.** Each prompt chunk decodes a
  layer's experts once and runs one int8 GEMM over them, NVFP4 experts read exactly. On a Core Ultra 5 125H it is
  closer to an f32 reference than the default (the top token agrees 98.7 % of the time against 98.1 %, the worst
  position's KL 0.05 against 0.15) but not faster (512-token prompts about 10 % slower, 4,096 the same): it is meant for
  GPUs with XMX, not measured there yet. Takes room for 64 experts' decoded weights.
- **The NVFP4 start line says which paths read NVFP4 experts exactly per 16 and which fold them per 32.**

- **Inkling 2 prompts faster on integrated GPUs.** The experts' down projection of prompt chunks runs per tile instead
  of `moe_rg`: on a Core Ultra 5 125H, Inkling 2 Mini UD-IQ4_XS's 512-token prompt 67 -> 95 tok/s, 4,096 tokens 45 ->
  56. Its NVFP4 experts are now read exactly per 16 there too, so the numbers change a little: against an f32
  reference the KL mean is 0.0037 (0.0035 before) and the top token agrees as often or more, with one position's KL at
  0.15 (the per-tile kernels' own, which generation already uses). `ARC_INK_DOWN_TILE=0` turns it off; on a discrete
  card `ARC_INK_DOWN_TILE=1` turns it on (not measured there yet).

- **The MoE expert tiles of small batches no longer spill on integrated GPUs** (the 35B-A3B, Inkling 2 Mini): for up
  to 8 rows they work through K in two passes, the gate's sums then the up's. On the laptop the spilling kernel forms
  fall from 9 to 5 (35B) and 14 to 5 (Inkling); speed and answers are unchanged (bit for bit). `ARC_MOE_GU2=0` turns
  it off, `ARC_MOE_GU2=1` uses it for every chunk (prompts too). Measured on a Core Ultra 5 125H only: the other iGPUs
  (Arc 140T, 140V, B390, Iris Xe, the Xe-LPG desktops) take it too, with the same answers, at a speed not measured yet.
- **`ARC_MOE_GRF=256` now also gives the MoE down projection's prompt tiles 256 registers** (8 and 16 tokens a tile),
  as it did gate / up's before: a setting of 256 from the tuner or the catalog changes one more kernel.

## 2026-12-01 (unreleased): the server's memory line and --ctx auto's saved sizes

- **The server's memory line shows what the loaded model really takes** (`memory (--ctx auto): ...`). It took its
  parts from the context-size plan, made at the default prompt chunk, and the resident W8 copy from the real load: on a
  Pro B60 whose server took chunk 1,024 the line said "left -0.53" where 0.65 GiB were free. It now takes the loaded
  model's own parts.
- **--ctx auto never reuses a size worked out under another memory plan.** A saved row carried the plan it was made
  with, and the laptop's 27B got "kept free 1.17" and "left -0.59" back from a plan of before. The saved key now holds
  the memory kept free, and a row whose device size or kept-free figure differs from now is worked out again (all rows
  once, after this update).
- **Discrete cards: the resident W8 copy is sized from what is really allocated on the GPU**, the model's buffers made
  outside its own count included, and the log says so when the two differ.

## 2026-12-01 (unreleased): the contributor kit on Linux

- **`bench/gpu_guard.sh` no longer fails every run where `systemd-inhibit` is refused** (over SSH, polkit asks for
  interactive authentication; in an LXC container, "Failed to connect to bus"). It tries it once and, when refused,
  runs without it with one warning line.
- **The contributor kit runs from any folder** (`bench/contrib_kit.sh` and `.ps1`). Started outside the package
  folder, every run failed with "cannot open zero/kernels/gemm.cl", because the programs read their kernels under the
  folder they start in. The kit now runs them from the package folder; relative model paths and `--out` / `-Out` still
  mean the folder you started in, and the Windows kit returns you there.
- **The kit's spill scan reads the kind of the GPU its runs use**, from the PCI id runz prints, not from every card in
  the PC. On Linux a B390 that `lspci` showed only as "Device [8086:b080]" was taken for an older iGPU (15 switch sets
  instead of Panther Lake's 18), and a B60 picked with `--device` on a B60 + A770 PC got the A770's options too. The
  launchers read the PCI id first as well (`zero-launcher.sh`, `scripts/pc-kinds.ps1`, one table), so an unnamed card
  gets its options there too.
- **The kit's memory step always says how the server's run ended**: listening, ended before listening (with its exit
  code, a SIGKILL named as one, and its last lines), or not listening in time. A server killed while loading printed
  none of the lines the step keeps, so the step was empty. The kit's file now ends with "# end: the kit finished", or
  with a line saying it ended early (Ctrl+C, a closed terminal or SSH session, an error), so a file cut short is told
  from a finished one.
- **`gemm_check` runs its cases on discrete cards** (the kit's proof step). On a B60 and an A770 it skipped 936 of 1,006
  cases: the engine fills what the model's 4K context leaves on a discrete card with a resident W8 copy of the model's
  matrices (`ARC_W8_PARTIAL_GB=auto`), so no room was left for the cases' own buffers. gemm_check never reads the
  model's matrices, so it now loads the model without that copy (unless `ARC_W8_PARTIAL_GB` is set). iGPUs take no such
  copy, so their runs are as before. The kit also counts the skipped cases by reason.

## 2026-12-01 (unreleased): the spill scan, in runz and the contributor kit

- **`runz MODEL --spill-scan`** lists every kernel form the engine builds for that model on your GPU, with the bytes
  each one spills to memory (the driver's own count; 0 is the goal), worst first, and exits without writing text. It
  runs short passes of each kind the engine tells apart, drafting when a drafter is loaded, two conversations at once,
  and a pass deep in the context (`--spill-depth N`, default 20,000), and names what it could not reach.
- **The contributor kit has a step S:** the scan once with the defaults and once for each option the launcher offers
  on your kind of PC and each best-setup row for it (18 runs on a Core Ultra 5 125H). The report lists the forms that
  spill and which settings made them. `-Full` / `--full` adds the tuner's settings (many more runs).
- **For developers:** `tests/test_spill_budget.ps1` (in `run_tests`) fails when a model's kernel forms on the laptop
  spill where `tests/spill_budget.txt` says they do not, or spill more.

## 2026-12-01 (unreleased): the contributor kit proves the numbers; gemm_check in the packages

- **`gemm_check` comes built in the Windows and Linux packages** (`bin\gemm_check.exe`, `bin/gemm_check`). It checks
  the engine's matrix products on your card against a CPU reference.
- **The contributor kit proves the numbers too** (`bench\contrib_kit.ps1`, `bench/contrib_kit.sh`, a new step P): the
  hashes of the logits of the golden prompts (the same ones `tests/gemm_golden.ps1` hashes) and `gemm_check --quick`
  with any case that is not right. A report then shows that the card computes the right numbers as well as how fast.
  About 2 more minutes for a 4B model on a laptop's Arc iGPU (`gemm_check --quick` 83 s of it; the whole kit took 3.5
  minutes there); a larger model takes longer to load.
- **For developers:** `tests/test_route_table.ps1` (in `run_tests`) fails when a kernel in `zero/kernels/*.cl` or an
  engine header has no row in `docs/routes.md`, when a row has no destination, or when a row names a kernel that is
  gone. `scripts/gen-routes.ps1` now reads every engine header and writes a kernel defined twice under `#if` once;
  the int8 peak probe got its row. `scripts/switches.tsv` (`scripts\gen-switch-registry.ps1`,
  `tests/test_switch_registry.ps1`) lists all 362 `ARC_*` switches with what they touch and what the migration does
  with each. It is the switch registry's first step.

## 2026-12-01 (unreleased): the Linux launcher's menu answers keys faster again (#81)

- **The menu no longer starts a stack of small programs on every key.** d-dorok saw the CPU use and the input delay
  come back over SSH. Each redraw still ran a few dozen subshells for the model's fields, the drafting default and
  every row. These are now read once when the menu opens, and the rows are built in place. The menu shows the same
  text, with one change: the folded options' row reads "N more that do not apply, folded" (or "..., shown"), and the
  `a` key that folds them appears only once, in the keys line at the bottom.

## 2026-11-30 (unreleased): Arc 140T prompts 8-16 % faster by default

- **The Arc 140T preset's prompt GEMMs now use the big tile by default** (`ARC_140T_BIG`, opt-in since 2026-11-23).
  Three owners measured it on the 27B, with the same logits:
  - PascalSoftwares (Windows): 4K prompt 405.0 -> 469.9 tok/s (+16 %), 512 +8.5 %.
  - mejoudeh (255H, Windows): +13 % at 4K and +14 % at 8K.
  - tof06 (285H, Linux): +8.5 %.

  Generation speed is unchanged. `ARC_140T_BIG=0` turns it off, and each of its switches set by hand still wins.
  Other GPUs, the laptop's iGPU among them, are unchanged.

## 2026-11-30 (unreleased): on Linux, a discrete card the driver recovered is tested instead of asking for a restart (#114)

- **A discrete card under Linux no longer needs a restart after a hang the driver recovered from.** On Linux the
  `xe` driver resets an engine whose job stops answering, and the card usually works again. A Pro B60 lost its
  device once on the first long prompt after a driver install; llama.cpp ran on the same card minutes later, but
  inferzero's hang marker refused every start until a restart. Now the next start tests that card first, with a
  small fill and copy whose result is checked, waiting at most 10 s. If the test passes, the marker is deleted with
  one warning line and the program goes on. If it fails, the start is refused as before (exit code 3). If the card
  does not answer at all, from the start of the GPU runtime to the end of the test, the program ends after 30 s with
  code 3 instead of waiting forever.
- **Unchanged:** an iGPU still needs a restart, because a hung iGPU can freeze the screen. Windows is as before. A
  marker written by an older version is refused as before. `ARC_IGNORE_HANG=1` still runs anyway.
- **The marker says what ran:** besides the kernel, the last launch's grid and work-group size, the layer and its
  token rows, the GPU's PCI address and kind, and the seconds since the program started. These are values the
  program already kept, so nothing new is computed while it runs. docs/gpu-failsafe.md has the details, with the
  driver's job timeout on Linux.
- **Tested:** the decision is a plain function, tested without a GPU by `tests/test_hang_probe.cpp`. On the laptop's
  iGPU the marker is still refused. The probe itself needs a discrete card under Linux, so it is proven by a user's
  run.

## 2026-11-30 (unreleased): a split model's first run after an update no longer gives up while it compiles

- **A model split over several GPUs no longer stops at its first prompt after an update.** The first run after an
  update compiles the kernels, on every GPU, in the middle of the first prompt. The multi-GPU safety timer, which gives
  up when no sum completes for 120 s, took that for a GPU that hangs: 4 Pro B60s with DeepSeek-V4.1-Flash stopped at
  the first chunk ("no sum completed for 120 s", every GPU "does not answer"), and ran on the next start. A kernel
  compiling now counts as progress, as an expert read from the SSD already did, so a slow first run is waited for
  and a real hang is still caught.

## 2026-11-30 (unreleased): each kernel's GB/s in the profile

- **`--prof` and `--prof-gen` show how close each kernel comes to the card's memory speed.** Each kernel's row now
  also gives its bytes read and written a call, its GB/s, and its share of the bandwidth the engine measures on that
  card; a prompt's matrix product its int8 TOPS. `ARC_GEMM_PLAN=1`'s lines end with the launch's bytes. The bytes are
  counted where the code that launches a kernel knows its shapes: the matrix products and their decode, the norm, one
  token's experts, attention and DeltaNet's recurrence. Others show "-" (a prompt chunk's experts, Inkling 2's mixes),
  never a guess. Logging only: the output is unchanged. On the laptop the large one-token products read at 82-100 %
  of its 72-77 GB/s; Inkling 2's attention, a quarter of its generation step, at 5 %.
- **A matrix product's TOPS gets a share of the card's int8 peak.** The engine measures that peak once per GPU and
  driver (DP4a, and XMX where the card has it, with gpu_bench's probes) and keeps it in the data folder's
  `int8_peak.txt`, so later runs read it instead of measuring again. The laptop's DP4a: 13.0 TOPS; the 4B's prompt
  products reach 58-69 % of it. A product on the matrix units (XMX) is counted against the XMX peak and one on DP4a
  against the DP4a peak, so a prompt mixing both gets one share. A model split over several GPUs by layers gets each
  GPU's tables against that GPU's own peaks. The peak is kept only when the measurement ran alone (no other GPU
  program running) and the file is written whole or not at all; a damaged line is measured again.
- **The launch-budget test** (`tests/test_launch_budget.ps1`) tells cards apart by their PCI id too: one OpenCL name
  covers several iGPUs. runz's "kernels compiled by" line now ends with the PCI id.
- **The contributor kit** keeps those rows, the measured bandwidth and the int8 peak in its file (both
  `contrib_kit.ps1` and `.sh`).
- **The contributor kit measures generation after long prompts** with `-Depth` (`--depth` on Linux): after prompts
  of 4,096, 32,768 and 131,072 tokens and at the model's longest context on that card, how fast the prompt ran and
  each generated token's time, once each. About 10-30 more minutes a model.

## 2026-11-28 (unreleased): the RAM tier no longer runs a split model out of memory (PR #100)

- **The RAM tier stops itself before Windows' limit.** On Windows, before the tier takes each new 1 GiB of pinned
  RAM, it reads how much RAM the GPU maps now. It stops growing a few GiB before the limit (budget / the number of
  GPUs on a split model), with one line saying so: "the RAM tier stopped at X GiB". The tier fills while the model
  runs, so a size set too big now costs speed instead of a crash or a hang. 4 Pro B60s with DeepSeek-V4.1-Flash and
  the automatic size (49.1 GiB a GPU) ran out of memory or hung at 204.5-205.5 GiB mapped; 47 GiB a GPU ran.
- **The automatic size of a split model** subtracts what the GPUs map outside the tier: every GPU's expert staging
  (2.2 GiB each there), the sums' buffers and a little more, not only the memory in use when GPU 0 asks (0.0 there:
  the other GPUs had not made their staging yet). The margin grows with the budget: 8 GiB or 5 %, whichever is more.
  On that machine: 46.0 GiB a GPU. One GPU: the same, with a margin of 4 GiB or 2.5 %. The checks are plain
  functions (`zero/xram_plan.h`), tested with these machines' numbers by `tests/test_xram_plan.cpp`, no GPU needed.
- **A size set by hand** (`--expert-ram-gb`, `ARC_XRAM_GB`) above that is capped to it, with a line, as before; the
  new estimate makes that line appear at 48 GiB a GPU there. The stop above applies to it too.
- **serverz's start line marks a switch no program reads:** `ARC_* switches set: ... (unknown: no program reads it,
  ignored)`, so a mistyped name shows in the log. The list is `src/arc_switches.h`, written by
  `scripts\gen-switch-list.ps1`; `tests\test_switch_list.ps1` checks that it is current.

## 2026-11-28 (unreleased): `gemm_check`, today's matrix kernels against CPU references

- **`bin\gemm_check`** (new, `tools/gemm_check.cpp` with `zero/gemm_check.h`): checks the engine's matrix products
  on random weights of every GGUF type it takes, at the shapes that break kernels (N not a multiple of 16, K = 640,
  F = 1,152 and 512, the head's 200,058 and 248,320 rows) and random ones. It uses 1, 2, 8, 9, 127, 128, 129 and a
  chunk's rows, with the weights resident and just in time. The weights go through the same load step as a model's, so
  they take the same kernels. Each result is compared with a CPU sum, in double, of what that kernel itself read:
  - the raw rows for the one-token and 2-8-token GEMVs;
  - the W8 form for the prompt GEMM, so Q2_K / Q4_K / Q5_K against their requantized values;
  - the rotated int8 forms for H8;
  - decode32's int8 codes for Q4_1, Q5_1 and NVFP4.

  It also runs each case twice and compares the bits, compares the resident and just-in-time results, and lists each
  case's kernels with their build options, private and spill bytes. A shape past the given model's buffers is listed
  as skipped, with the reason.

  An `end_to_end` column compares each result with the plain product, the file's weights times the unquantized
  activations, so it holds the quantization's own error. It is reported, not failed. A prompt form whose end-to-end
  error is over 8x its type's one-token GEMV is noted. On the laptop the W8 prompt GEMM's median is 1.0x, and H8's
  is 3.4x: one scale per token over the whole row. Every run also draws the types with a min (Q4_1, Q5_1, Q2_K,
  Q4_K, Q5_K, Q2_0) a second time with block means far from zero (the `end_to_end_offsets` column). H8's error then
  rises to 12-30x, the W8 GEMM's stays under 3x: H8's one scale a row after the rotation must cover the row's mean.

  It also checks today's fused forms against their unfused chains, bit for bit, at random sizes:
  - **equal on the laptop:** the norm and H8's rotation in one kernel (`rmsnorm_h8r`); the SwiGLU in the up GEMM's
    epilogue; the down GEMM rotating that SwiGLU itself (`ARC_H8_SWI`); stacked matrices against each one alone (one
    token, 2-8 tokens, a prompt chunk); gate + up in one GEMV (`gemv_gu`, with `ARC_GEMV_GU=1`);
  - **not equal:** Gemma 4's `add_norm_quant` against `add_rmsnorm` + `rmsnorm_quant`. The residual differs in its last
    bits (2-4 % of its bytes, under 1e-6 of the range), which flips 0.4-0.7 % of the next input's int8 bytes. No
    golden row covers it on the laptop (no Gemma 4 file);
  - a form this GPU does not take is listed as "not taken". The DeltaNet's fused forms, attention's preparation and
    `ARC_H8_OUT` need a layer's own state: the golden set's fusion rows still prove them on the models.

  On a MoE model (`--stage experts`, the 35B-A3B) it checks the expert paths on the model's own experts, with
  routings of its own: random, every expert hit, and one expert in every row with half the experts unused. The same
  rows run at the chunk sizes that pick each path, and each path is compared with the next:
  - `moe_rg` equals decode + GEMM bit for bit (layers 0, 20 and 39, every routing), as the code says;
  - the per-tile kernels differ from `moe_rg` by up to 4e-4 of the experts' output range (other kernels, other
    rounding), and tiles of 8 differ from 16 in their last bits (the down kernel's 4 rows a sub-group against 1);
  - 8, 4 and 2 slots and one token give the same results; every pass repeats bit for bit.

  `--stage all | dense | fused | experts` runs one part. A model with an expert cache runs the dense and fused parts
  at `--quick`'s sizes. A case's buffers are checked against the GPU memory left first.
- **`decode_w8`** refuses a buffer too small for the decoded weight or its scales, or none, with an error, instead of
  running. `gemm_check`'s first form gave a weight no buffer, on the 35B-A3B, and the GPU hung. No model reaches it.

  `gemm_check --weights <model.gguf>` (no GPU) shows where a model's own rows sit: the 4B's, the 27B's and the 35B-A3B's
  are at the centred level. Their largest rotation-block means are in the DeltaNet output projections, about 3x it
  (docs/gemm-inventory.md K).

  Usage: `gemm_check --model <model.gguf> --out <file.tsv> [--quick]`, through `bench\gpu_guard`. It needs a model
  for the engine's buffers only (its own weights are not checked). On the laptop (the 4B, with H8, and the 27B, W8
  GEMMs) all 1,222 cases of `--quick` pass, the largest error 7.9e-7 of the output's range; every case repeats bit
  for bit, and every resident / just-in-time pair is equal. It found NVFP4's one-token GEMV spilling 512-2,912 bytes
  on Meteor Lake (no model takes that path: Inkling 2's NVFP4 tensors are its experts).

## 2026-11-28 (unreleased): fixes from the audit of the GEMM inventory's tools

- **`ARC_GEMM_PLAN=1`'s summary** has a memory line: the GPU memory the engine counts (what `--ctx auto` plans with)
  against the device memory allocated on its GPU at that moment, with the GPU's number. A gap is a buffer the memory
  plan does not count.
- **The layer split (`--split layer`)** drafts on no stage: the last stage kept the MTP setting before, so
  `runz --split layer --mtp` loaded the MTP block there while it said it decoded plainly (serverz cleared it already).
- **`runz` on a split model** (`--gpus N`, `--split layer`) prints the `generation: N tokens` line as on one GPU.
- **`tests/gemm_golden.ps1`**:
  - the split rows were all ERROR since that line was required: they pass again, with the same hashes as before;
  - a fusion row says whether its fused form ran (the `form` column: `taken`, `NOT TAKEN`, `-`), read from
    `ARC_GEMM_PLAN=1`'s lines only; a row whose form did not run proves nothing, and the summary counts them;
  - under `-Baseline`, a row the baseline lacks is `MISSING`, a baseline row not run is `GONE`, and a default model
    not found counts as a failure;
  - a `switch ARC_BATCH=64` row for the models without MoE.
- **The contributor kit** (`bench\contrib_kit.ps1`, `bench/contrib_kit.sh`):
  - it starts only when no other GPU job runs (a server of yours included), and stops only the server it started;
  - the file also hides this folder (`<inferzero>`), the temporary folder (`<temp>`, its short 8.3 form too), the
    computer's full DNS name, and any other absolute path: from its start to the end of the line becomes `<path>`
    (folder names may hold spaces), or `<path>` plus the file name when it names a given model; gpu_guard's own lines
    are left out;
  - a warning names any driver variables set (`ZE_*`, `IGC_*`, `NEO*`), which the runs keep;
  - the memory step's lines appear once (they were doubled on Windows);
  - on Linux the watchdog is called as `bash bench/gpu_guard.sh`, and every shell script is executable in git and in
    the Linux package.
- **The server's quick look at a model's architecture** (which decides whether to look for a DFlash2 drafter) reads
  every key until `general.architecture`, skipping long strings and the vocabulary, instead of giving up after 32 keys
  or at a string over 4 KiB.
- **The engine's count of GPU memory** is atomic: the expert prefetch thread and a split model's shards change it while
  another thread reads it.

## 2026-11-28 (unreleased): more fused forms in the golden test set

- **`tests/gemm_golden.ps1`'s fusion rows** now also switch off the DeltaNet fusions (`ARC_GDN_FUSE=0`, every Qwen
  model, the 35B-A3B's too) and Inkling 2's fused controller (`ARC_INK_FUSE=0`). For the MoE models, a row runs the
  experts without `moe_rg` (`ARC_MOE_RG_MIN=1000000 ARC_MOE_GEMM_MIN=1`). On the 35B-A3B every chunk then takes decode
  + GEMM, and the logits equal `moe_rg`'s bit for bit, as the code says. On Inkling 2 the down layers take the per-tile
  kernels instead, which give other numbers: that row records its own hash.

## 2026-11-28 (unreleased): a contributor kit for the shared GEMM layer's measurements

- **`bench\contrib_kit.ps1`** (Windows) and **`bench/contrib_kit.sh`** (Linux): one command on your card writes one file
  to attach to the GitHub issue, in about 10-20 minutes a model. It holds:
  - which kernel each matrix product takes on your GPU (`ARC_GEMM_PLAN=1`), and the start-up lines;
  - the prompt speed at 512 and 4,096 tokens and the generation speed over 128 tokens, two runs each;
  - the kernel launches a generated token, and each kernel's launch count;
  - what `--ctx auto` picks and the GPU memory the server reports for it.

  Usage: `powershell -File bench\contrib_kit.ps1 -Model <model.gguf>` or `bash bench/contrib_kit.sh --model <model.gguf>`
  (`-Device N` for another GPU, `-Quick` for one run each). The runs use the default settings: switches set in your
  shell are left out for them. The file has no user or host name, in any casing, and no paths but the model's file
  name: the models' folders become `<model dir>`, the home folder `~`, and the user and computer names `<user>` /
  `<host>` wherever they stand as a word (`-SelfTest` shows the hiding on sample lines). On Linux the header also
  lists the compute runtime's package versions. Close any server you run before starting: the kit starts one for its
  memory step and stops it. Every run goes through the GPU watchdog (`bench/gpu_guard`).

## 2026-11-27 (unreleased): the golden test set of the shared GEMM layer

- **`tests/gemm_golden.ps1`** records, per model, the hash of `runz --dump-logits` for each kind of path:
  - the fixed prompt (`tests/gemm_golden_prompt.txt`) in chunks of 512, then 16 generated tokens;
  - a 4-token prompt;
  - drafting with the MTP block;
  - two batched conversations (`--slots-check`);
  - weights in host memory;
  - the splits over 2 and 3 GPUs and the layer split, simulated on one GPU;
  - each fused form switched off or on (`ARC_H8_NORM`, `ARC_H8_REUSE`, `ARC_H8_SWI`, `ARC_GEMV_GU`, `ARC_GDN_FUSE2`,
    `ARC_BATCH`);
  - the options page's `ARC_H8=0`.

  The paths that must give the same numbers as the base run are checked against it in the same run. With `-Baseline`
  every hash is compared with an earlier run's. The commit and the GPU driver are recorded with the hashes, since a
  baseline holds for one build and driver. Every run goes through `bench\gpu_guard.ps1`; the results go to a temporary
  folder, not the repository.
- **`ARC_GEMM_PLAN=1`** now gives the model file's line for the norm, quantization and rotation steps launched by
  helpers too (`rmsnorm_quant`, `add_norm_quant`, `add_rmsnorm`, `rmsnorm_h8`).

## 2026-11-27 (unreleased): `ARC_GEMM_PLAN=1`, a log of which kernel each step takes

- **`ARC_GEMM_PLAN=1`** logs one line the first time each distinct case launches:
  - the role (`gemm_gate`, `rmsnorm_quant`, ...), the weight type and the rows (load, 1, 2-8 or a prompt chunk);
  - what the kernel reads: a GEMV the raw rows ("raw", "host raw"), a GEMM its W8 form ("w8 resident", "w8 jit", or
    "host" for rows in host memory);
  - the kernel with its `-D` options, its grid and work-group size;
  - what a fused launch fuses (gate+up, norm+rot, swiglu+quant, ...);
  - the launch's line in the source and the model-file line that asked for the product;
  - the GPU, and a split model's shard or stage.

  A summary line gives the model's routes, kernels and fused forms: runz prints it at the end, serverz after its
  start-up warm-up (what the warm-up took) and again for the old model when it switches models. A stopped server
  prints no final summary, since it is ended without its destructors. It records what ran, after the
  start checks, the memory plan and the row counts have decided, so it is the source for the inventory of every GEMM
  path (docs/gemm-inventory.md). Logging only: the logits are the same with it on and off. Off by default.

## 2026-11-27 (unreleased): two silent paths refused with a message

- **Inkling 2 Mini is refused on `--split layer`** with a message, as it already was on `--gpus N` (the tensor split).
  The layer split let it through, but every stage loaded all of Inkling's layers and ran the whole looped model, so each
  stage ran the model again on the previous stage's output.
- **Gemma 4 refuses `--dflash`** with a message: DFlash2 drafters are for the Qwen3.8 27B, Qwen3.6 35B-A3B and Flash
  Next, and Gemma 4 drafts with its own drafter. Before, the option was ignored without a word. The server's automatic
  search for a DFlash2 drafter now skips the models that can't take one (Gemma 4, DeepSeek-V4.1, Inkling 2). Checked by
  reading; no Gemma 4 run (no Gemma 4 file on the test laptop).
- Five code comments that described what a model supports out of date are corrected (Inkling 2's, the NPU's, the
  splits', batched decoding's, the multi-GPU sums').

## 2026-11-27 (2026.11.27.04): API only for use behind a reverse proxy

- **`serverz --no-webui`** (or `INFERZERO_NO_WEBUI=1`) **serves only the OpenAI-compatible API**: `/v1/chat/completions`,
  `/v1/completions`, `/v1/models`, `/v1/embeddings`, `/v1/messages`, `/v1/responses`, `/v1/audio/transcriptions` /
  `translations`, plus `/health` and `/props`. Everything else answers 404, for every client, this computer included:
  - the web UI and its files;
  - projects, memory, MCP, the tools (the terminal, web search, the file tools);
  - saved files and chats, sessions, slots, the server settings, remote access, `/metrics`.

  A chat request may not name a saved file, and an OCR request may not save to a folder. This is for use from other
  machines behind a reverse proxy, which adds TLS and a key. A proxy on the same machine connects from 127.0.0.1, so
  without this mode its requests would pass as "this computer" and reach the local-only endpoints. One start line
  says so: "API only: /v1/*, /health, /props (--no-webui)". Off by default: the local app is unchanged.
- **The launchers have the option:**
  - Windows: "API only (no web UI)" in the advanced options, and `zero-server -NoWebui`;
  - Linux: `zero-launcher.sh --no-webui`.

  When it is on, the web UI is not opened after the start.
- **The 403s a reverse proxy meets** (a host name instead of 127.0.0.1, or forwarding headers) now say how to set one
  up: forward to 127.0.0.1 with `Host: 127.0.0.1` and no `X-Forwarded-For` / `X-Real-IP`. The rules are unchanged.

## 2026-11-27 (2026.11.27.04): the server warms up a split model's kernels too

- **`serverz --gpus N` (both `--split tensor` and `--split layer`) warms up the kernels before it serves**, as on one
  GPU. Before, a split model skipped the warm-up, and its first request waited while every GPU built its kernels:
  ~15 s on two Arc A770s with `--split layer` (zchef2k, #102). The warm-up runs on every GPU: the tensor split's
  shards at once, the layer split's stages in turn, each building its own GPU's kernels. It leaves nothing behind: the
  first request's answer is the same as without it. The "kernels warmed up ... in N s" line says how many GPUs.
  Each split (its GPU count, its stages' layers and GPUs) is warmed once after an update, apart from a one-GPU run of
  the same model.

## 2026-11-27 (2026.11.27.03): fixes from the review of the day's changes

- **Weights kept in host memory have their one-token GEMVs split into pieces on every model kind**, not only on
  some. Since 2026.11.27.01 a discrete card that holds part of a dense model in host memory reads it in pieces of at
  most 4 MB (#99, the A380's hang). A few kinds of weights were not marked as being in host memory, so they still ran
  as one long launch: the output head, Qwen's DeltaNet projections, Gemma's weights and output head, the drafters' heads, Inkling's
  stacked weights, and the MoE models' router with the shared expert's gate and up. Gate and up in one launch (`ARC_GEMV_GU=1`) now leave host weights to the split
  path. The start line says how those GEMVs run.
- **A split over an iGPU and a discrete card picks the piece size per GPU**: the first GPU's choice was kept for the
  whole process.
- **The expert file goes through the OS file cache automatically on discrete cards only** (an iGPU's GPU memory is the
  RAM already). `ARC_XBUF=1` still forces it anywhere.
- **The Windows launcher knows an Arc 140T by its PCI device ID** (0x7D51 / 0x7DD1) when Windows names it only
  "Intel(R) Arc(TM) Graphics", as the Linux launcher already did.
- **`ARC_GV_SMALL=2` leaves Q4_K / Q5_K alone when `ARC_GV_K4=0` is set.**

## 2026-11-27 (2026.11.27.03): a hand-set expert RAM tier is capped to what is safe

- **`--expert-ram-gb` / `ARC_XRAM_GB` set by hand above what Windows lets the GPUs map is capped to it**, not only
  warned about. A tier past it hung the GPUs or ran out of memory (manoreken2: 47 GiB a GPU ran, 48 hung). One start
  line names the size asked for and the size used. Below that limit the size you set is used as before. On Linux a
  split model's hand-set tier keeps the automatic size's caps (32 GiB a GPU, 128 in all) until a Linux run measures the
  limit. The automatic size was already the largest safe one, with `ARC_XBUF` or without.
- **An integrated GPU ignores a hand-set tier**: its GPU memory is the RAM already, and pinned copies only took RAM
  from it.

## 2026-11-27 (2026.11.27.02): the launchers tell Iris Xe / UHD from Meteor Lake; options for H8 and the expert file cache

- **The launchers tell the iGPUs apart by their PCI device ID**, as the engine does. Iris Xe and UHD Graphics (Tiger /
  Alder / Raptor Lake) were taken for Meteor Lake on Windows, with its options and its NPU setting on PCs that have no
  NPU. On Linux they had no kind, and an Arrow Lake-S desktop was taken for the Arc 140T. Now 0x7Dxx is Meteor Lake /
  Arrow Lake-S (the 140T's 0x7D51 / 0x7DD1 excepted), and any other Intel iGPU is a new kind, "Iris Xe / UHD".
- **The options pages list "Prompts without H8"** (`ARC_H8=0`: faster short prompts on models decoded per prompt, such
  as the 9B) and **"Expert file through the OS file cache"** (`ARC_XBUF=1`). More precise prompt reading now lists
  Meteor Lake / Arrow Lake-S, where H8 runs since 2026.11.26.03.

## 2026-11-27 (2026.11.27.02): the expert file through the OS file cache when it is needed

- **`ARC_XBUF` is decided at load when it is not set.** The OS file cache is used when the GPU's expert cache and the
  RAM tier together cannot hold every expert, and at least 16 GiB of RAM stays free after the tier and an 8 GiB
  margin: a DeepSeek-V4.1-Flash on four B60s, where it took an 8K prompt from 64 to 96 tok/s (manoreken2, PR #100).
  Where they hold every expert it stays off: there it gains nothing and keeps the records twice. A start line names
  the sizes and the choice. `ARC_XBUF=1` / `0` still force it on / off.

## 2026-11-27 (2026.11.27.01): `ARC_XBUF=1` reads the expert file through the OS file cache (manoreken2, PR #100)

- **`ARC_XBUF=1`** (opt-in): a mixture-of-experts model's expert file is read through the operating system's file cache
  instead of unbuffered. On a machine whose RAM can hold the whole file, an expert missed by the GPU's cache and the
  RAM tier then comes from RAM instead of the SSD, and the SSD stays mostly idle. DeepSeek-V4.1-Flash on four Pro B60s
  with 1 TB of RAM (Windows, manoreken2): an 8K prompt 63-64 -> 96 tok/s, generation 16.3-16.5 -> 15.8-15.9.
  - **Where the experts already fit** the GPU cache and the RAM tier, it gains nothing (hansong80's two A770s, the
    Qwen3.6 35B-A3B: the same speed once warm).
  - **Costs:** a record in the RAM tier is then also held in the file cache, so it counts RAM twice.
  - **Logits:** unchanged (the same bytes are read).
  - **Linux** is not measured yet.

## 2026-11-27 (2026.11.27.01): `ARC_GV_SMALL`, a generation test for small Xe-LPG iGPUs

- **`ARC_GV_SMALL=1` / `2`** (off by default), for Xe-LPG iGPUs with at most 640 hardware threads, such as a 64-EU
  Core Ultra 200S desktop (#97). `1` runs generation's GEMVs at 4 rows a sub-group, which gave such an iGPU +13.6 %.
  `2` also reads every Q4_K / Q5_K matrix straight into registers. The output is the same bit for bit. Both are slower
  on our 112-EU Core Ultra 5 125H, so they apply only to the smaller GPUs, once measured there.

## 2026-11-27 (2026.11.27.01): serverz stops at once as a container's first process; no crash on an empty warm-up token

- **`podman stop` / `docker stop` stop serverz at once** when it is the container's first process (#102). As PID 1 the
  kernel gives it no default action for SIGTERM / SIGINT, so a stop waited its 15 s and killed it. serverz now ends at
  once on either, as any other process does (exit status 128 + the signal; checked under `unshare --pid`: 2 ms, 143,
  against still running without the handler). Only as PID 1, on Linux. `--init` was the workaround.
- **A model whose tokenizer gives no token for "Hi" no longer crashes serverz at start** (#102, a tiny test model): the
  kernels' warm-up is skipped with a warning, and they compile on the first request.

## 2026-11-27 (2026.11.27.01): generation reads weights in host memory in short pieces on discrete cards

- **A matrix kept in host memory is read in pieces of at most 4 MB per GEMV launch** on discrete cards (#99). On an Arc
  A380 the Qwen3.5 4B at a 131K context keeps 0.43 GiB of its weights in host memory. Its first generated token hung the
  GPU, and the driver reset it; the last kernel recorded was this GEMV, reading over PCIe. The pieces give the same
  results bit for bit. `ARC_HOST_GEMV_MB=N` sets the size, `0` keeps one launch. Integrated GPUs are unchanged.

## 2026-11-27 (2026.11.27.01): Q5_K weights decoded faster for prompts (3.5x on a 125H; a Pro B70's Q5_K decode took ~10x Q4_K's)

- **Q5_K matrices decode to the prompt GEMMs' int8 form 3.5-3.8x faster** (#101). The decoder's loops for Q5_K were
  left rolled by the compiler, so it reached its per-block values through slow indirect register accesses. On a Pro
  B70 a Q5_K matrix took 10x a Q4_K one's time, and Q5_K_M / UD-Q4_K_XL files paid ~1.2-1.8 s per prompt pass. That
  made a 4K prompt half as fast as with a Q4_K_M file. On our Core Ultra 5 125H: the 9B UD-Q4_K_XL's Q5_K decode
  149 -> 39-43 ms per 4K prompt. The decoded weights are the same bit for bit (the 4B / 9B logits with H8 and without).
  Q2_K / Q4_K are unchanged.

## 2026-11-27 (2026.11.27.01): the Docker image includes ffmpeg

- **`docker/Dockerfile` installs ffmpeg** (#104). On Linux the server decodes every image, and audio and video files,
  with ffmpeg, and the image had none: a request with an image (an opencode client and the 27B on a B60) failed with
  "ffmpeg missing" until it was installed in the container by hand.

## 2026-11-26 (2026.11.27.01): drafting verification keeps its old path for weights decoded per chunk on Xe-LPG

- **Verification passes of more than 8 rows** (a DFlash2 block of 16) no longer take H8 for weights decoded per chunk on
  Xe-LPG iGPUs: they take the path they had before 2026.11.26.03. Only a model like a Qwen3.8 27B UD-Q4_K_XL with a
  DFlash2 drafter reaches this; H8 would decode and rotate its weights again at every pass. Not measured: no model on our
  laptop reaches it (MTP verifies at most 8 rows), and the 4B / 9B give the same logits as before. Prompts, and weights
  kept on the GPU, are unchanged.

## 2026-11-26: H8 prompt GEMMs on iGPUs without XMX for the Qwen3.5 4B / 9B (4K prompt +3-5 %, the 4B's KL 7x lower)

- **Xe-LPG iGPUs** (Meteor Lake such as the Core Ultra 5 125H, and Arrow Lake-S; no XMX) now use H8 for every prompt chunk
  of the Qwen dense models whose decoded weights stay on the GPU, or are decoded per chunk from a Q4_K / Q5_K file (the
  Qwen3.5 4B and 9B UD-Q4_K_XL). Xe-LP (Iris Xe, UHD) keeps the old path: H8's rotation spills there, and it is
  unmeasured. Where the norm's rows take 512-value rotation blocks (the 4B), the norm and the rotation run as one kernel
  (`ARC_H8_NORM`): 18 % less time in those two steps, the same logits.
  - **Long prompts are faster:** a 4K prompt 841-867 -> 852-896 tok/s (4B) and 455-461 -> 462-476 (9B).
  - **Short prompts are slower:** -6 % for the 4B at 128 tokens, and -16 % to -29 % for the 9B below 1K tokens (about
    0.3 s).
  - **The 4B's first long prompt after loading** takes ~0.3 s once.
  - **Accuracy against f32:** the 4B's KL goes from 0.0122 (one position fully flipped by the default's requantized
    weights) to 0.0017; the 9B's from 0.0011 to 0.0017.
  - **Unchanged:** generation, the 27B IQ3_S (slower with H8), MoE models, Gemma, two-pass models and GPUs with XMX.
    One path, so a prompt resumed from the cache gives the same logits as fed whole. `ARC_H8=0` turns it off.
- **`ARC_W8_MINS=1`** (a test): every model's prompt GEMMs on the exact Q4_K / Q5_K weights with their mins (Flash
  Next's precise mode had them alone). The 4B's KL 0.0009, at 27 % less prompt speed.

## 2026-11-26: tall Q5_K GEMVs 7-13 % faster on iGPUs without XMX; Q4_K / Q5_K GEMVs measured per type

- **Tall Q5_K matrices read their weights straight into registers** (`gemv_v` at 2 rows a sub-group) in one-token
  generation, on iGPUs without XMX (such as the Core Ultra 5 125H). Tall means N >= 8,192 and N >= 2K: the Qwen3.5 4B's
  and 9B's Q5_K gate / up and q. Those matrices are 7-9 % faster on the 4B and 8-14 % on the 9B, with the same output
  bit for bit. Generation as a whole moves under 1 %, within noise. The other matrices keep the usual kernel, as do
  two-pass models, discrete cards and the iGPUs with XMX. `ARC_GV_K4=0` turns it off.
- **`ARC_GV_K4=1` (a test)**: every one-token Q4_K and Q5_K GEMV through `gemv_v`, with its own row counts. The
  output is the same bit for bit (the 4B and the 9B). On the 125H it is not faster as a whole: the 4B's Q4_K gate
  goes 430 -> 442 ms over 64 steps, and the 9B's Q4_K down and qkv are 2-4 % slower. It is there to measure on smaller
  iGPUs, where decoding limits the GEMV (#97). Models in two-pass mode (Qwen3 dense, Gemma 4) keep the usual kernel.
- **`ARC_PROF_GVTYPE=1`**: `--prof-gen` splits each one-token GEMV's row by weight type (`gemm_gate Q4_K`,
  `gemm_gate Q5_K`), so a row that mixes types no longer averages them. On the 4B, Q4_K reads at 66 GB/s and Q6_K at
  67-68; Q5_K is the slow one, at 59-61.
- **`tools/kernel_isa.sh` counts the kernel it is given**: it took the first assembly file whose name contains the
  kernel's name, so `gemv` was reported with `gemv_v`'s or `gemv_mt`'s numbers. It now uses the exact name, as
  `tools/kernel_isa.ps1` did.

## 2026-11-26: a split model's experts in RAM sized from the machine (DeepSeek-V4.1 over 4 B60s: an 8K prompt 2.2x)

- **The RAM tier of a model split over several GPUs is sized from its parts** (manoreken2, PR #100): each GPU keeps up to its own share of the experts in RAM, and on Windows up to the budget divided by the GPUs, less what is mapped already and 8 GiB, divided by the GPUs again. Each GPU counts the shared pinned memory against Windows' budget in full: on 4 Pro B60s with 1 TB of RAM every failure came at 205.45 GiB mapped against an ~818 GiB budget, 818 / 4. The fixed caps of 32 GiB a GPU and 128 GiB in all are gone on Windows. DeepSeek-V4.1-Flash Q8_K_XL, `--gpus 4`: the automatic size goes from 32 to ~46 GiB a GPU, where `ARC_XRAM_GB=47` took an 8K prompt from 63.5 to 142.3 tok/s. A layer split (`--split layer`) shares the same room by its stages' layers. Linux, which has no such budget, keeps half the free RAM beyond 16 GiB over the GPUs and the 32 / 128 GiB caps (until a Linux run measures the limit), now also at most each GPU's share. One start line names the parts: the GPU's share, the budget, what is in use and the size chosen. `ARC_XRAM_GB` / `--expert-ram-gb` still set it by hand, with a warning past the same limit. One GPU and integrated GPUs: unchanged.

## 2026-11-26: the website benchmark goes on after a failed size

- **`bench/website_bench.sh` / `.ps1` keep going after a prompt size fails** (#99): a size that runs but gives no prompt speed (a lost GPU, an error) is recorded as failed with its error line, the model's larger sizes are marked skipped, and the generation modes and the KL still run. The KL run is tried once more after the cooldown, and where it still gives nothing the line says why instead of printing empty fields. An Arc A380's 4B reset its GPU at a 131,072-token context, and the KL line after it came out blank.
- **The sizes that run with part of the weights in host RAM say so** (the memory tiers): each size's row records how much of the weights sat in host RAM (`host_weights_gib`), so such a size runs and is shown as what it is.

## 2026-11-25: small cards load models whose decoded copy does not fit (Arc A380)

- **A model whose decoded weights do not fit the card is decoded just in time instead of failing to load** (#99): an Arc A380 (5.6 GiB) could not load the 4B. The file and its decoded copy (7.3 GiB) were within the 9 GB budget, so the copy was planned on a card that cannot hold it, `--ctx auto` found no room for any context, and the server refused the model. The copy is now also checked against the GPU's own memory (less the driver's part); where it does not fit, the weights are decoded just in time (the file's copy only, ~3 GiB for the 4B), with a line saying so. runz and the server alike. Where the copy fits, nothing changes. `--budget N` still keeps it resident on request.
- **Memory tiers in `--ctx auto` for every model**: resident weights that leave no context fall back to the weights decoded just in time, and from there to part of them in host memory (as the 27B already did on a B580). A model is refused only when even that leaves no context.
- **`ARC_140T_RES=1`** (resident and just in time together, on Alchemist cards) keeps the copy only where it fits, and says so when it does not.
- **Launchers**: the "best measured" setting for the 4B / 9B on Alchemist (resident weights for short prompts, measured on a 16 GB A770) now applies to an A770 only (the need `a770` in `scripts/best-setups.tsv`), not to an A380 or A580. `./zero-launcher.sh`'s check asks for 8 GB of RAM with a discrete card (it asked for 15, so a 14.3 GiB PC with an A380 could not start it); 16 GB on an integrated GPU as before.
- **The refusal message names the driver on Linux**, not Windows.
- **A limit**: the engine's own check counts the weights only, not the buffers or the context. So a card where the weights fit but a long context does not (an 8 GB A770 with the 4B) still keeps them resident, and relies on `--ctx auto`'s fallback; `runz` with a large `--ctx` given is refused there rather than falling back, for now.

## 2026-11-24: Inkling 2 generates with about 190 fewer GPU launches a token

- **Inkling 2's attention projections run as one matrix a token** (#45): q, gate and rel (and k and v on a sliding layer) read the same input, so they are stored as one stack of rows and a generated token runs one GEMV over them; no more memory. The same numbers bit for bit. A Pro B60, Inkling 2 Mini IQ4_NL: 1,548 -> 1,412 GPU launches a token, generation +0.7 % (skipzx-lab).
- **The k and v inputs' norms and quantization in one launch** where they have their own inputs (the loop's later passes, the global layers): 1,548 -> 1,492 launches a token on the same card, the same numbers bit for bit (skipzx-lab). Both together: about 1,356 a token.

## 2026-11-24: NVFP4 experts another 7 % faster in generation; a warning when a kernel spills registers

- **A warning when a GPU kernel spills registers** to memory on your card (one line per kernel, naming it and its build options): such a kernel runs slower than it should, so please report the line with your GPU's name. `ARC_ZE_KPROPS=1` lists every kernel's private and spill memory as before; `ARC_ZE_KPROPS=0` turns both off.

- **NVFP4 experts read straight into registers in generation** (#45): each 32-value block of an expert's weights is now loaded in one go, as MXFP4's are, instead of through a staged copy in local memory. The same numbers bit for bit. A Pro B60, Inkling 2 Mini UD-Q4_K_XL: generation 20.24 -> 21.73 tok/s (+7.4 %); the expert GEMVs moe_gateup 832 -> 596 ms, moe_down 496 -> 297 ms over 128 tokens, now level with IQ4_NL's 556 / 303 (skipzx-lab).

## 2026-11-24: NVFP4 experts about 1.8x faster in generation; DSpark's new drafter file

- **NVFP4 experts read exactly, and about 1.8x faster in generation** (Inkling 2 Mini UD files, #45): each 16 values now use their own scale, as the file stores them, instead of the two scales of a 32-value block being merged into one (which rounded the smaller half and cost a division a value). A Pro B60, Inkling 2 Mini UD-Q4_K_XL: generation 11.40 -> 20.22 tok/s; KL against the f32 reference 0.00468 -> 0.00450 (skipzx-lab). This covers generation and, for Inkling 2, every prompt chunk's gate / up; the down projection of prompt chunks of 320 tokens or more still merges the two scales (the start line says which). `ARC_NVFP4_FOLD=1` merges them everywhere, as before.
- **DSpark's drafter in its new file layout loads** (#45, #96): unsloth's re-exported `dspark-Inkling-2-Mini` (made with llama.cpp's converter, which folds some of the drafter's constants into the file) was refused as "not a DSpark drafter". It is the same drafter, so it drafts as the old file does: on a Pro B60 the same 207 drafts and 59 accepted, the text the same as without drafting, +4.7 % over plain (skipzx-lab). The old file runs as before, bit for bit.
- **`./build.sh` builds `gguf_dump` on Linux** too (the tool that prints a model file's header and tensors, asked of users for a new file layout).
- **A line when `ARC_MOE_X8` / `ARC_MOE_RG_XMX` are set but unused** because XMX is off on the GPU (the start-up speed check chose DP4a, or its kernels do not build or differ): they did nothing without a word (#45). Where the speed check chose DP4a, it says that `ARC_XMX_FORCE=1` forces XMX, for the dense prompt GEMMs too.

## 2026-11-24: the Max 1550's prompt attention; split models' sums on the GPUs; xw_peak on 16-lane cards

- **Two or more GPUs: a generated token's sums can meet on the GPUs** (`ARC_TP_DEVSYNC=1`, opt-in; hibagus, #90): the GPUs wait for each other's parts themselves, through small counters in each other's memory, instead of the host waiting for every copy about 128 times a token. On two Arc Pro B70s with `ARC_TP_P2P=1`: the 27B 49.4 -> 54.5 tok/s (+10 %), the 35B-A3B 133 -> 143 (+7 %); the same results. With it set, generated tokens' sums now always take the direct GPU-to-GPU path (a link check that measured host memory faster left it doing nothing); the prompt chunks keep the link check's choice, and the start line says which form it runs or why it is not used. Not for GPUs linked only through a slow fabric (four Max 1550 stacks over Xe Link were slower). Checked on Linux drivers only.
- **`ARC_GEMV_SPLITK=1`** (opt-in; hibagus, #91): a generated token's matrix rows are split across more GPU threads where a matrix has few rows for the GPU (a split model's share, a long down projection). A Max 1550 stack: the 27B +2.7 %; an Arc Pro B70 level. The text the same in every run; the sums in another order (KL as before).
- **`ARC_TP_EVSUM` is removed** (#89): it hung or failed on several drivers; `ARC_TP_DEVSYNC=1` does the same job. Set, it says so and the sums go as without it.
- **Data Center GPU Max: long prompts about a quarter faster** (hibagus, #48): the prompt attention runs with the 128-register file by default there. One Max 1550 stack, the 27B: attention at 32K 8,050 -> 6,232 ms, the 262K prompt 428 -> 529 tok/s. `ARC_ATTN_FX_GRF=256` gives the former form; other GPUs keep it until they measure it (`ARC_ATTN_FX_GRF=128` to try).
- **The KL checks also give the same-top-token share without near-ties** (`runz --kl-ref` / `--kl-decode`, `bench/kl_options`, `bench/website_bench`): positions where the f32 reference's own top two are within 0.08 nats (`ARC_KL_TIE`) are left out of that share, the user's rule of 2026-11-24 for the 98 % bar; the KL counts every position as before.
- **`ARC_GEMM_XW_K128=1`** (with `ARC_GEMM_XW_LOCK=1`, B-series and other 16-lane cards, opt-in): the prompt GEMM's sub-groups wait for each other every 128 values instead of every 64, as oneDNN's fastest B70 kernel does; the same results. In `xw_peak --all` as the " L128" forms. Not measured yet (B-series owners).
- **Accuracy under the near-tie rule:** Inkling 2 Mini 98.5 % (token by token, near-ties left out), the 27B 99.8 %; the 35B-A3B 97.9 %, still being worked on.
- **`xw_peak --shape NxK` on a 16-lane card** (B-series, Lunar Lake / Panther Lake, a Max) runs the 16-lane GEMM's forms on those shapes at `--m` tokens, as `--all --ms M` does; it stopped with "--lanes 16 is for --all" before (#92, #4).

## 2026-11-24: Inkling 2 in the server

- **`serverz` runs Inkling 2** (it refused the model before). Its own chat format: the prompt as the model's template writes it, the reasoning and the answer streamed apart, tool calls returned once their message ends, and the model's end-of-answer token as the stop. `reasoning_effort` sets the model's thinking effort (a name such as `low` / `high`, or a number from 0 to 0.99); thinking off is effort 0. `tool_choice: "none"` works; a required tool call is not forced yet, and the tool-call check that Qwen and Gemma get is not there yet. Images are refused.
- **Inkling 2 Mini checked on the real file** (unsloth's Inkling-2-Mini-UD-Q8_K_XL, on the laptop): KL against the f32 reference over a chat prompt and 64 generated tokens (88 positions) 0.0048 on the prompt path and 0.0043 token by token (largest 0.17 / 0.11), the same top token at 88 of 88 / 87 of 88 positions. The model list now offers it (`inkling-2-mini`, `inkling`). Its answers are coherent; it writes a short reasoning even at thinking effort 0 (the model's own template has no switch that turns it off). First load: the expert file (14.7 GB) is written in about 2 minutes.
- **Inkling 2 can be packaged** (`serverz --pack FILE.gguf`, `zero-server pack`): the package was refused at load before ("the package's expert file does not match"). A small test model gives the same results from its package as from its GGUF, bit for bit.
- The model list (and `--ctx auto`) no longer stops with an error on an Inkling 2 file.
- **Inkling 2 files in every quantization load** (streamed experts, the default): Q4_K_M / UD-Q4_K_XL and the other K-quants, IQ1-IQ4, Q4_0 to Q8_1, MXFP4 / NVFP4, BF16 / F16 / F32, experts and the other matrices alike; only NVFP4, BF16, Q8_0 and IQ4_NL experts loaded before. Checked on a small test model in each of 25 types against the f32 reference: KL at most 0.0005 (0.0015 at the worst position). With `ARC_INK_RESIDENT=1` the experts stay NVFP4 / BF16 / Q8_0 / F32, and the error says so.
- **Follow-up requests reuse the cached prompt**, as with Qwen: the state at the end of the last prompt and at the end of the system prompt is kept and resumed (the conv states, and the sliding-window caches' last 1,024 positions, copied to RAM only when the next tokens would overwrite them: about 170 MB each on Inkling 2 Mini). Saved conversations on disk and `--slots` above 1 are not supported for Inkling yet (one slot).
- **`serverz --dspark FILE`**: drafting with the DSpark drafter, for greedy requests (temperature 0). A request with a temperature above 0 decodes without drafts, and the log says so once (`ARC_DSP_SAMPLED=1` drafts anyway: the text then still follows the model's own distribution, but few drafts are accepted). The drafter's one-time start-up cost (~150-200 ms in runz) is paid while the server loads, not by the first answer. The drafter's sliding-window caches hold one prompt chunk more than before (6 MB on the laptop, up to ~66 MB with 8,192-token chunks), so a resumed prompt still finds them.
- **`serverz --slots 2` with Inkling now loads with one slot** and says so (it refused to load). With a thinking budget, a tool call written right after the reasoning stays a call (the budget's end of reasoning was written into it). `tool_choice: "none"` also keeps the model's text-form call out.
- **runz's DSpark counts are the run's own**: when runz's warm-up ran in full (the first start after an update, or after an `ARC_*` switch changed), its drafts were counted in the acceptance and `ARC_DSP_CMP` lines. `ARC_DSP_DUMP=FILE` (tests) writes every step's draft ids.
- **The Linux launcher takes `--ctx N`** (#39), in place of its default `--ctx auto`; `--help` points to `./bin/serverz --help all` for the server's other options. The Windows `zero-server` already had `-Ctx`.

## 2026-11-24: `--ctx N` after `--ctx auto` is kept (#39); the Linux launcher's menu (#81)

- **The last `--ctx` decides** (#39): `serverz ... --ctx auto ... --ctx 50000` ran with the automatic context, so a context given to the Linux launcher after `--` (which it passes after its own `--ctx auto`) was ignored. Now 50,000 is used; `--ctx 3000 --ctx auto` gives auto, as written.
- **The Linux launcher leaves out its own `--ctx auto`, `--think-budget` and `--session-cache-gb`** when the arguments after `--` give them, so the printed command shows the user's values alone.
- **The launcher's menu** (#81, d-dorok): after Space or `a`, the focus stays on the same option (with options that do not apply folded, a toggle that folded or unfolded another one moved the focus, and the next Space switched the wrong option); the menu takes the whole width of wide terminals (it stopped at 200 columns); the `a` key is listed with the others at the bottom.

## 2026-11-24: the MoE expert GEMMs on 8-lane XMX (opt-in, Alchemist)

- **`ARC_MOE_X8=1`** runs the expert GEMMs of MoE prompt chunks on the matrix units of GPUs with 8-lane XMX (Arc A770 / A750 / A580, and the 140T where XMX is on) instead of DP4a. An A770's 35B spent more than half of its prompt there (#45). The results are the same bit for bit: checked at start against the DP4a kernel, which stays in use if they differ. Off until an A770 measures it (`bench\gpu_sweep` has a row for it). Without the switch nothing changes.
- **`ARC_MOE_RG_XMX=1` now works on 8-lane GPUs too:** for the common expert types (IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, Q8_0, Q4_0) the experts are decoded inside the matrix kernel, so the separate decode pass, about as long as the GEMMs themselves, is skipped. The results are the same bit for bit (checked at the first use of each type). Off until an A770 measures it.
- **Inkling 2 generates with about 45 % fewer GPU launches a token** (the controller, the short convolutions, the attention rows and cache store, the norms with their quantization, the experts' output with the residuals, the depth mix's copies and repeated quantizations merged): the same results bit for bit. A small test model: 78-81 -> 103 tok/s on the laptop. `ARC_INK_FUSE=0` gives back the launches of before.
- **Inkling 2's small f32 matrices (the attention sinks and the expert router) use 16 GPU lanes per output** instead of one, where only 24 or 128 threads worked: on a small test model their time fell by more than half. The sums run in another order, so the results differ slightly (checked against the f32 reference: the same accuracy). `ARC_INK_F32SG=0` gives the kernel of before.
- **`ARC_HEAD_Q=q5_0` / `q4_0`** (opt-in, any model): the output head requantized at load to 5.5 / 4.5 bits, from whatever type the file has (Inkling 2 Mini's head 0.49 -> 0.32 / 0.26 GB, read once a token). It changes the logits slightly: measure the KL before using it (a small test model: 0.00043 -> 0.00061 / 0.00120).
- **Inkling 2 can draft with its DSpark drafter** (`runz --dspark dspark-Inkling-2-Mini-Q8_0.gguf`, the file unsloth publishes next to the model): a few tokens are guessed per step and checked in one pass of the model, so the text stays exactly what it is without drafting. Greedy decoding in runz for now (the server does not run Inkling yet); `ARC_DSP_DRAFTS` sets the drafts per step (3). Its speed on real text is not measured yet.
- **Inkling 2's prompt chunk now follows the card** (it was 512 everywhere): 8,192 tokens on 32 GB cards (Pro B70 / B65), 4,096 on 24 GB (B60), 2,048 on 16 GB and smaller (A770, B580), and smaller when the model file and the chunk's buffers would leave the expert cache short of room; iGPUs keep 512. A chunk's buffers are also about a third smaller (rows only the exact path used). `--chunk` still decides. A small test model gives the same accuracy at chunks of 512, 1,024 and 2,048.
- **Inkling 2 Mini from ggml-org's GGUF files** (`ggml-org/Inkling-2-Mini-GGUF`, #83): the IQ4_NL file (17.6 GB) no longer stops at load with "expert type IQ4_NL not supported"; its Q8_0 and BF16 files load as before. Checked on a small test model with that file's types.
- **`ARC_MOE_DPASW=1`** (Arc A-series cards): both of these expert kernels use the A-series' paired matrix instruction, which halves the token reads. The same checks apply. Off until an A770 measures it.

## 2026-11-23: the Arc 140T's big-tile settings in one switch (opt-in)

- **`ARC_140T_BIG=1`** turns on, in the Arc 140T preset, the prompt-GEMM settings that measured best in the 140T sweep (#5): the 32 x 32 tile through local memory with work-groups of 4 x 8 sub-groups and 1 chunk a stage, the epilogue a row at a time, the copy's addresses set once, and 2 row groups for chunks of 2K tokens or more (8 below). It stays off until a run on a 140T confirms the gain; then it becomes the preset's default. The results are the same bit for bit (checked on the laptop with DPAS emulated: the same logits with and without it); without the switch nothing changes (the 4B's logits as before). dpasw stays off on iGPUs.

## 2026-11-23: the placement check covers the model's own buffers

- **The system-memory warning now also checks the model's own buffers** (the weights, the KV cache, the DeltaNet state, the work buffers: the 256 largest of 16 MB or more), not only the expert cache. lact-lab's two A770s under Windows (#93) ran the 35B's 4K prompt at 193 tok/s with `gdn_recur` ten times slower than on another A770: buffers the driver had put in system memory. Discrete cards; about 0.1 s at load.

## 2026-11-23: Q4_1, Q5_0 and Q8_1 run on the GPU in their own form

- **Files with Q4_1, Q5_0 or Q8_1 tensors** are no longer requantized to Q8_0 on the CPU at load: the GPU reads them as they are. A Q4_1 copy of the Qwen3.5 4B on the laptop: GPU memory 7.95 -> 6.60 GiB, load 49 -> 5 s, generation 15.2 -> 22.2 tok/s, the same accuracy (KL against f32 0.00144 against 0.00136). Q5_0: 7.95 -> 6.81 GiB, KL 0.00133 -> 0.00093 (its values are exact on the GPU). This also removes the memory pressure behind #88.

## 2026-11-23: the Linux launcher's menu fits the terminal (#81)

- **The whole terminal:** the menu takes the terminal's width and height: the panes grow with the width, the tip takes the rows the lists leave (up to 6 lines), and a tall terminal shows the options that do not apply too, with their reasons. A resized window is redrawn at its new size.
- **Narrow terminals:** under 80 columns (down to 40) the models are stacked above the options, so nothing wraps or overlaps; short of rows, the models become a window around the selection.
- **Changed options marked:** a `*` next to every option that differs from its default.
- **Remembered:** each model's Drafting and Images choices are kept between runs (`~/.inferzero/launcher-models`), as the switches already were in `options.json`.
- **The keys set apart:** in brackets, and bold where the terminal has it.

(d-dorok's suggestions.)

## 2026-11-23: attn_x8 removed

- **Removed:** `ARC_ATTN_X8` (and `_WG`, `_PSH`, `_LAZY`), the prompt attention as flash attention on 8-lane XMX. It was slower on both GPUs it was for: the A770 1.4-1.6x, PascalSoftwares' Arc 140T -3 % at 4K (#5). Those GPUs keep their default attention; nothing changes for anyone who did not set the switch.

## 2026-11-23: a warning when part of the expert cache lands in system memory

- **New: a check of where the expert cache was placed** (discrete cards). A card nearly full of buffers can get part of a large allocation put in system memory by the driver without an error; its experts are then read over PCIe, and generation can run at half speed in some runs and not others (hansong80's A770 with the 35B, #45: 43.7 against 23.2 tok/s with the same load lines). After the cache is filled, each 1 GiB piece is read once and timed; a piece slower than the card's own memory gets a warning with how much is affected and a smaller `--expert-cache-gb` that keeps the cache on the card. About 1 ms a GiB; `ARC_XPLACE=0` skips it, `=2` prints each piece's rate.

## 2026-11-23: the benchmark scripts take unquoted lists

- **Fixed:** `bench\gpu_sweep.ps1 -Contexts 512,4096` stopped with a parameter error when the list was not quoted (PascalSoftwares, #5); `bench\prompt_bench.ps1 -Models` had the same fault. Both take the list quoted or not, in Windows PowerShell 5.1 and PowerShell 7.

## 2026-11-23: Inkling 2 Mini's experts streamed, as the 35B-A3B's (not in the server yet)

- **Inkling 2 Mini runs with its experts streamed from an expert file** through the engine's shared MoE path (sigmoid routing, situ, the per-expert scales), so it no longer needs a 32 GB card: the GPU keeps a cache of the experts, the rest comes from the SSD (and the RAM tier on discrete cards). Checked on a small synthetic Inkling file: KL against the f32 reference 0.00043 (the exact path 0.00022), and the same results bit for bit with most experts missing from the cache. `ARC_INK_RESIDENT=1` keeps the exact path. The real model and the server's support come next (docs/inkling2.md).

## 2026-11-23: from hibagus's 2 x B70 and Max 1550 reports

- **A split model now says it decodes without drafting:** `--gpus 2 --mtp` (or a DFlash2 drafter) printed nothing and ran
  plainly. It now prints "MTP / drafting is not used on a split model yet" at start (#92). Drafting over several GPUs
  is queued: one B70 with MTP ran 69.3 tok/s against 52.7 for two without it.
- **Data Center GPU Max: 5 MTP drafts a step by default** (was 3): hibagus's Max 1550, +7.5 % on the mean, the 5th draft
  costing 0-0.6 ms a pass. `--mtp-drafts N` overrides it.
- **New knobs for the prompt attention's sweep on the Max** (attn_fx runs at a third of a B70's rate there):
  `ARC_ATTN_FX_PFD=N` (the prefetch 1-4 spans ahead, default 1) and `ARC_ATTN_FX_GRF=128` (the default register file).
  The same results; the start-up check runs on each form.
- **`ARC_TP_EVSUM` warns at start** that it is known to hang or fail on some drivers (#89).

## 2026-11-23: fixes from the day's reports, and faster long-context generation on Arc A-series

- **Faster on Arc A-series (Alchemist) cards at long contexts:** past 16,384 tokens of context, the Qwen models' decode
  attention reads each key and value once for all the heads that share it. skipzx-lab's A770, the 27B at 92K:
  attention -17 %, generation 14.64-14.88 -> 15.12 tok/s. Its KL against the previous path stays at 0.0045 or less
  (16K / 32K / 64K). `ARC_QWEN_DSPLIT_FROM=N` moves the start, `-1` turns it off (#45).
- **`ARC_ATTN_DEC_SMAX` has no effect with `ARC_QWEN_DSPLIT=1`:** that path keeps its own split size. The docs say so now.
- **Fixed:** `bench/dec_attn_kl.sh` stopped at once with exit 141 on Linux (its `head` ended a pipe early under
  `pipefail`; skipzx-lab, #45).
- **Fixed:** the Linux launcher's full-screen menu took about a second for each key on some systems (d-dorok, NixOS over
  SSH, #81). It now finds each model's facts once when it opens instead of at every key, the option rules run without
  extra processes, and keys typed ahead are handled before the next redraw.
- **Fixed:** `runz` printed a far too low "measured" bandwidth (for example "12 GB/s" on an A770 with the 35B under
  Windows, #45) when the driver had put its test buffer in system memory. A figure that cannot be the card's own
  memory is no longer printed.
- **Fixed:** files with Q4_1, Q5_0 or Q8_1 tensors were planned at their file size, but those tensors are stored on the
  card as Q8_0 (1.7x a Q4_1's size). On a B580 with such a 27B and 15.4 GiB of RAM, too few weights went to host
  memory, the card overfilled, and the driver's eviction into system RAM ran the PC out of memory (xtronema, #88). The
  plans now count those tensors at their size on the card. Other files are planned as before.

## 2026-11-23: the A770 GEMM plan finished: the split DPAS by default on Arc A-series cards

- **Faster on Arc A-series (Alchemist) cards:** the big prompt tile's matrix instructions now run in their split form over
  pairs of execution units by default (`ARC_GEMM_XW_DPASW`, opt-in until now). skipzx-lab's A770: the 27B's 4K prompt
  1,703.7-1,715.0 -> 1,774.4 / 1,772.1 tok/s (+3.6 %). The results are the same bit for bit, checked at start;
  `ARC_GEMM_XW_DPASW=0` turns it off.
- **Removed, slower on the A770:** `ARC_GEMM_XW_UL` (-9.6 %), `ARC_GEMM_XW_K32` (-4.3 %), `ARC_GEMM_XW_SNAKE` (no
  gain), the 32 x 48 tile (`ARC_GEMM_XW_SLM_TILE=32x48`) and their `xw_peak` rows (#45).
- `bench/dec_attn_kl.ps1` / `.sh` state the limit as AGENTS.md does: max KL 0.015.

## 2026-11-23: fixed, wrong prompt results with resident W8 copies since 2026-11-23.18

- **Fixed (a regression in 2026.11.23.18):** on a discrete card running a dense Qwen with H8 and the automatic resident
  W8 copies (`ARC_W8_PARTIAL_GB=auto`, the default there), every prompt of 48+ tokens gave wrong results
  (StealthDrifter's B580, #80). The new start-up check of the H8 GEMMs left a record behind that made one matrix look
  already prepared after it was made resident, so layer 0's first GEMM used unprepared weights. The check now leaves
  everything as it found it, and a resident copy keeps its own record of being prepared. Cards and models without
  those resident copies (the A-series preset, MoE models, iGPUs) were not affected. Use 2026.11.23.19. (The fix's first
  form, never released, prepared copies resident from load twice; checked both ways: resident from load and resident
  after the check, with and without the check, give the same logits as before 2026.11.23.18.)

## 2026-11-23: a long-context accuracy check for the decode attention's switches

- **New: `bench/dec_attn_kl.ps1` / `.sh`.** For a card at a long context, it decodes a few hundred positions one by one after
  a long prompt with `ARC_QWEN_DSPLIT=1`, `ARC_ATTN_DEC_SMAX=512` and both, and gives each one's KL and top-token
  agreement against the default path at the same positions. runz's `ARC_KL_SAVE=F` writes that reference (at most 2,048
  positions). An A770's 92K generation was faster with both switches (#45); they become defaults only if they pass.

## 2026-11-23: the A770 GEMM plan, steps 4 and 5 (opt-in, to measure)

- **New, opt-in: `ARC_GEMM_XW_K32=1`** (8-lane discrete cards, the big prompt tile): the tile works through its input
  in smaller steps with four buffers, loading three steps ahead, so a slow part of the GPU holds the others up less, as
  oneDNN's A770 kernel does. The results are the same bit for bit, checked at start.
- **New, opt-in: `ARC_GEMM_XW_SNAKE=1`**: the big prompt tile's work-groups visit the matrix in a back-and-forth order, so
  the weights one row of them finishes on are where the next starts. The results are the same bit for bit.
- **The 32 x 48 tile without register spills:** a form that compiles without spills for the A770 is in `xw_peak` (its rows
  "slm 32x48 8x4 ..."), for the A770 to measure before it goes into the engine (#45).

## 2026-11-23: the A770 GEMM plan, step 3: the split DPAS (opt-in)

- **New, opt-in: `ARC_GEMM_XW_DPASW=1`** (Arc A-series and other Alchemist cards). The big prompt tile's matrix
  instructions run in their split form over pairs of execution units, as oneDNN's A770 kernel does, so each reads half
  of the token operand from local memory. The results are the same bit for bit, checked at start; its speed is for the
  A770 to measure (#45).

## 2026-11-23: the A770 GEMM plan, step 1: 256-byte local-memory reads (opt-in)

- **New, opt-in: `ARC_GEMM_XW_UL=1`** (8-lane discrete cards, the big prompt tile). The tile reads its operands from local
  memory in 256-byte messages, half as many, as oneDNN's A770 kernel does. The results are the same bit for bit; its
  speed is for the A770 to measure (#45). `xw_peak` also has a row with consecutive matrix operations sharing their weights.

## 2026-11-23: fixed, wrong prompt results on discrete cards in 2026.11.23.16

- **Fixed (a regression in 2026.11.23.16, commit 326febb):** on cards where the prompt GEMMs run in H8 (discrete Arc cards
  by default: A770, B-series), most prompt GEMMs read a stale input. An edit that removed a switch merged the call that
  prepares their input into a comment, so the prompt's logits were wrong. Generation from a correct prompt was not
  affected, but the prompt's state was. The laptop's iGPU, which runs without H8 by default, did not show it. Use
  2026.11.23.17; .16 is marked broken.
- **A guard against it:** every H8 prompt GEMM now checks that its input was prepared since its call began, and stops
  with an error naming the GEMM if not, on any card at the first prompt.
- **And a check at start:** one H8 prompt GEMM is replayed end to end at load (the norm, the input's preparation, the GEMM)
  on random rows A, B, then A again. A's two results must match bit for bit and B's must differ, or the load stops with
  an error (`ARC_H8=0` runs without H8). Checked on the laptop with H8 forced: it passes, and it stops the load when the
  input's preparation is skipped on purpose.

## 2026-11-23: `ARC_H8_NORM_ONCE` removed

- **Removed: `ARC_H8_NORM_ONCE`.** On the A770 it gained nothing (rmsnorm_h8r 88.1 -> 86.3 ms, the 4K prompt within
  drift, #45): the norm's second read already came from the caches.

## 2026-11-23: wider K reads in the one-token attention (opt-in)

- **New, opt-in: `ARC_ATTN_DEC_KW8=1`.** The attention of each generated token reads the cached keys in larger blocks (half
  the read messages on an A770). At 92K on an A770 this attention was ~15 ms of a ~71 ms token, at about half the
  memory speed it needs (#45). The results are the same bit for bit. Not measured on a card yet.

## 2026-11-23: `ARC_GEMM_XW_AG` removed; the long-context plan step measured

- **Removed: `ARC_GEMM_XW_AG`.** On the A770 it was 23 % slower on the 27B's 4K prompt (1,716 -> 1,320 tok/s, #45). The
  default was never changed.
- **Measured:** the tight plan's 512 / 4K step on an A770's 27B at 92K: generation 11.4 -> 15.6 tok/s (+37 %), the prompt
  676 -> 626 (-7 %), where weights had been left in RAM before.
- **Fixed: `runz --prof` / `--prof-gen` with `--gpus N`** printed nothing on either split (MaineTim, #44). They now print one
  table per GPU: each stage of a layer split, each shard of a tensor split.

## 2026-11-23: the fused norm reads its row once (opt-in)

- **New, opt-in: `ARC_H8_NORM_ONCE=1`.** The norm before the prompt GEMMs (rmsnorm_h8r) reads each token's row from
  memory once instead of twice. On an A770 it took 88 ms of the 27B's 4K prompt at about 150 GB/s (#45). The results are
  the same bit for bit. Not measured on a card yet.

## 2026-11-23: Inkling 2 kept out of the server for now; review fixes

- **`serverz` refuses an Inkling 2 file** with a clear message, before taking any GPU memory, until the server's chat
  format and saved prompts are done. Otherwise a new conversation could have continued on another one's state, since
  Inkling's prompts can't be saved yet. To find a model's kind it reads only the start of the file's header.
- **`runz --kl-ref` / `--kl-decode`** on one GPU compare Inkling's real vocabulary (200,058 tokens), not its head's
  201,024 padded rows.
- The Inkling loader refuses more file shapes it can't run yet, with a message naming them
  ([docs/inkling2.md](docs/inkling2.md)). Other models are unchanged.

## 2026-11-23: Inkling 2's memory plan and catalog entry (step I1.6; not run yet)

- **`--ctx auto`** counts Inkling 2's caches: 48 layer passes, the 8 global ones holding the whole context and the
  sliding ones a ring.
- **The model list** knows Unsloth's `Inkling-2-Mini-UD-Q8_K_XL.gguf` as `inkling-2-mini`, but marks it not supported
  by the server yet. The server's chat format, streaming and saved prompts come next
  ([docs/inkling2.md](docs/inkling2.md)).

## 2026-11-23: the engine's Inkling 2 graph (step I1.5, the correctness path; not run yet)

- **The engine can load and run Inkling 2** (`inkling2`, `inkling2_loop`), written for correctness first: the
  looped layers with their controllers, the attention over depth, the relative-position attention with sinks, the
  short convolutions, and the situ experts read exactly from their NVFP4 / BF16 rows
  ([docs/inkling2.md](docs/inkling2.md)). Speed work comes after the accuracy checks.
- One conversation at a time for now. Slots, drafting, several GPUs and saved prompts are refused, and the 23 GB
  Q8_K_XL needs a 32 GB card.
- Other models: unchanged (each new line runs only for Inkling 2; its kernels are in a file of their own, loaded after
  every other).

## 2026-11-23: a tiny synthetic Inkling 2 for tests (step I1.4; not run yet)

- **`tools/make_tiny_inkling2`** writes a small Inkling 2 GGUF with random weights and the real file's layout: 8
  layers with a 3-pass loop, sliding-window and global layers, NVFP4 and BF16 experts, a padded vocabulary. The
  engine's support can then be checked against `ref_forward` in seconds instead of on the 23 GB model
  ([docs/inkling2.md](docs/inkling2.md)).

## 2026-11-23: A770 work: a GEMM form with fewer barriers, a middle tight-plan step, the CPU's IQ3_S from its own blocks

- **New, opt-in: `ARC_GEMM_XW_AG=1`** (8-lane discrete cards, the big prompt tile). Only B goes through local memory,
  four chunks a stage with one barrier per stage, and each sub-group reads its A straight from global memory. The
  A770's probe put this form at 76 % of the matrix units' peak, against 64 % for today's (#45). The results are the
  same bit for bit, checked at start; a difference turns it off. Not measured in a full GEMM on a card yet.
- **The tight plan's middle step:** between 512-token chunks with 8K residual segments and 256-token chunks with 4K
  segments, 512 with 4K is now tried. An A770's 27B at 92K missed the first step by 22 MB and took the 256 step:
  generation 11.4 -> 15.1 tok/s, but the prompt 676 -> 311 tok/s. The 512 / 4K step frees 80 MB and keeps the
  512-token chunks. The plan's line now says what each step costs the prompt.
- **New, opt-in: `ARC_HOST_CPU_NATIVE=1`** (weights in host memory, computed by the CPU): IQ3_S matrices stay as the
  file's own blocks (0.43 bytes a weight) and are decoded in the CPU's dot loop, in place of an int8 copy (1.125 bytes
  a weight, read every token, and that much RAM). On an A770 at 92K the CPU's matrices were ~54 ms of a ~100 ms
  step (#45). Other types keep the int8 copy.

## 2026-11-23: ref_forward runs Inkling 2 (step I1.3; not run yet)

- **`ref_forward`** now covers Inkling 2 (`inkling2`, `inkling2_loop`): the f32 reference forward pass, operation by
  operation as llama.cpp's graph (`tools/ref_inkling2.h`; [docs/inkling2.md](docs/inkling2.md)). It is the
  reference for the engine's KL checks once the engine runs the model.
- The output head now drops the rows past a model's vocabulary (Inkling's head is padded to 201,024 rows for 200,058
  tokens). For every other model the head has as many rows as the vocabulary, and nothing changes.

## 2026-11-23: Inkling 2's tokenizer and chat format (step I1.2; not run yet)

- **Tokenizer:** the GGUF's pre-tokenizer `inkling2`, which is GPT-4o's split as llama.cpp runs it, plus llama.cpp's
  "ignore merges" (a word that is a whole token is that token) and no BOS. Other tokenizers are unchanged.
- **Chat format** (`src/chat_inkling.h`): Inkling 2's template, written out natively because minja can't run it. It
  covers turns, thinking, the thinking-effort message, tool declarations and calls, and parses the model's output back
  into reasoning, content and tool calls. The server doesn't use it yet; that comes once the engine loads the model
  ([docs/inkling2.md](docs/inkling2.md), I1.6).

## 2026-11-23: NVFP4 weights (Inkling 2 Mini, step I1.1; not run yet)

- **New weight type NVFP4** (ggml type 40, blocks of 64 with a UE4M3 scale per 16), the experts of Unsloth's Inkling 2
  Mini Q8_K_XL. `gguf_dump` and the loaders now open such files, and `dequant_row` reads NVFP4 exactly as ggml does.
- **On the GPU,** the engine's int8 form has one scale per 32 values. Two 16-value halves with the same scale keep their
  codes; otherwise one half is rounded, by at most 1/192 of the largest value the block can hold (exact for power-of-two scale
  ratios up to 8). Every path (one token, the expert GEMV, the prompt's expert tiles) decodes the same way.
- Inkling 2 Mini does not run yet: this is the first of its support steps ([docs/inkling2.md](docs/inkling2.md)), written
  and compiled only. Every other type decodes as before (its kernels are built from the same source with the new
  branch compiled out).

## 2026-11-23: `ARC_GDN_SPLIT` removed

- **Removed: `ARC_GDN_SPLIT=2` / `4`,** the prompt's DeltaNet with 2 or 4 work-items per state column. On skipzx-lab's
  A770, the card it was made for, it was slower: the 27B's 4K prompt went from 1,712 to 1,426 / 1,183 tok/s (#45). The
  default was never changed.

## 2026-11-23: bench/stray_words.ps1 counts the answer, not the thinking

- **Fixed:** the Latin and other-script columns counted the whole saved file, thinking included. A thinking part in
  English with Japanese quotes made ~10 stray words per 1,000 characters in every answer, where only a few answers had
  any (manoreken2, #4: 9.39 -> 0.13 on his 13 answers). Every column now counts the answer part, and `script_think` /
  `latin_think` count the thinking part apart, as `simp_think` already did.
- **New column `romanized`:** a romanization in parentheses right after Han text, such as a name followed by (Zhao), is
  counted there and not as a stray Latin word.

## 2026-11-23: pruned Flash Next files load again; MoE errors name the dimensions

- **Fixed (a regression since 2026-11-20):** an expert-pruned Flash Next, such as ISTA-DASLab's
  Qwen3.8-Flash-Next-GSQ-RCO-Coder (gee456, #1), stopped with "unsupported MoE dimensions". It loaded before. The check
  for pruned Qwen MoE models (b8824ac) took Flash Next at exactly 512 experts, where 256 had been accepted too. Flash
  Next now takes 16..512, routed with masked lanes as the pruned Qwen models are.
- **`unsupported MoE dimensions`** now names the values (experts, experts used, the expert and shared FFN widths, the
  expert format) and the ranges taken.

## 2026-11-23: weights in host memory: the CPU's physical cores by default; a second, smaller tight plan

- **Faster generation with weights in host memory:** the CPU's matrix loop runs on the physical cores, not every logical
  processor (`ARC_HOST_CPU_THREADS` still sets it). skipzx-lab's Xeon W-2155 (10 cores, 20 threads), the 27B at 92K on
  his A770: 9.96 / 9.66 tok/s with 20 threads, 11.43 with 10 (#45). The log's system line shows the core count.
- **The small plan's second step:** where 512-token chunks with 8K segments still leave a small spill (at most 0.5
  GiB), 256-token chunks with 4K segments are tried before the weights go to RAM. `ARC_FIT_PARTS` prints each step's room.
  His 92K run was 0.35 GiB short at the first step.

## 2026-11-23: a layer split's RAM tier capped as an automatic size, one budget for all the stages

- **Fixed (Windows, a layer split of MoE models):** each stage's automatic RAM tier was taken for a size set by hand.
  It got no cap against what Windows lets the GPU map of RAM, and its warning named `--expert-ram-gb` /
  `ARC_XRAM_GB`, which nobody had set (issue #82's failure, on a split).
  - The split now measures that budget once for all the stages and shares it by their layers.
  - Each stage's share is capped as an automatic size.
- **Fixed:** `ARC_GPU_MEM_GB` (and a stage's own GPU) is now respected by the expert cache's size too.

## 2026-11-23: a layer split says which stage a context does not fit

- `serverz --gpus N --split layer --ctx C`: when C does not fit a stage's GPU, a warning names that GPU and its layers,
  what it needs against its share, its weights in RAM if any, and the context that stage would fit. Before, a split
  checked nothing here and a stage past its card paged unseen. `--ctx auto` is unchanged (the smallest over the stages).

## 2026-11-23: the DeltaNet's prompt steps over 2 or 4 work-items a column (opt-in, to measure on an A770)

- **New, opt-in: `ARC_GDN_SPLIT=2` / `4`.** The prompt's DeltaNet (`gdn_recur`) runs with 2 or 4 work-items per
  state column instead of one: more threads in flight where one token's step is bound by latency. On the A770 it
  is 343 ms of a 27B 4K prompt, ~1.2x a B60's (#45).
- **Bit for bit:** each work-item owns whole sum chains of the default and adds them in its order. On the laptop's
  4B: the logits the same (480 tokens, and 1,020 scored tokens of USAGE.md, KL exactly 0). On the laptop itself it is
  slower (12.0 against 10.5 s), so it stays off unless set; one-token steps and verification passes keep `gdn_recur`.

## 2026-11-23: an opt-in tile setting refused where it gave wrong logits

- `ARC_GEMM_XW_SLM_WG_ROLES` (an opt-in test of the A770's per-GEMM tile shapes): a `dn` or `attn` entry with a
  shape other than the default is refused with a warning. GEMMs outside those groups read the same input and gave
  wrong logits with it. `ffn`, `down` and `out` work as before.

## 2026-11-23: a small spill to RAM traded for smaller prompt chunks

- **Faster generation where only a little of the model spills to RAM (to be measured):** a card that would keep at
  most 0.5 GiB of the weights in RAM now takes prompt chunks of 512 and residual segments of 8K tokens instead, when
  that leaves room for every weight. Weights in RAM cost every token: skipzx-lab's A770 with the 27B at 92K ran
  10.0 tok/s with 0.39 GiB there, 22.4 with none (#45). The smaller chunk costs ~5-10 % of the prompt speed. The log
  says which it chose; `ARC_TIGHT_SMALL=0` keeps the weights in RAM as before. Not when a chunk is set by hand.

## 2026-11-23: weights in host memory: one read of the input for the matrices that share it

- **Faster (to be measured on a card):** the CPU's matrices of one input in host memory (gate and up; qkv, z and
  ab) read the input from the GPU once, not once each. skipzx-lab's A770 at 92K paid ~1.4 ms of fixed cost per
  such matrix (#45). The same values, so the same results bit for bit (the 4B on the laptop with 0.5 GiB forced
  into host memory: the logits equal).
- **New:** `ARC_HOST_CPU_THREADS=N` sets the threads of the CPU's matrix loop, for an A / B of cores against
  hyperthreads. Unset: as before.

## 2026-11-23: a check on the memory plan's KV estimate

- After a model that cannot fit the card loads, the plan's KV estimate is compared with what was allocated. Past
  2 % apart, a warning says the plan's copy of the load's rules has drifted. One GPU only, no change to what is planned.

## 2026-11-23: the data folder without HOME

- **Fixed:** without `HOME` (or with it empty), the data folder was `./.inferzero`, relative to wherever serverz was
  started. Its parts then split over folders: the kernel cache, the logs, `model-dirs.txt` and the GPU hang marker,
  which then only worked when started from the same folder. A B580 under CachyOS hit it.
  - It now falls back to the account's own home folder (Linux: the password database; Windows: the Profile folder,
    where `USERPROFILE` is unset), with a warning.
  - The folder is always absolute; a relative `ARC_DATA_DIR` is made absolute too.

## 2026-11-23: audit fixes: the memory plan of layer splits and Gemma, the RAM of the CPU path, the failsafe

- **Cards that cannot hold the model:**
  - A layer split's stage counted the whole model's KV and recurrent states in its room, so more of each stage's
    weights went to RAM than needed. It now counts its own layers.
  - Gemma's KV was counted at 6 bytes a value; it is now counted as the engine allocates it (the two-pass
    attention's float rows, the int8 rows only where they are made, the sliding ring with its chunk), through one
    helper shared with the allocation. The layers that reuse another's KV cache are no longer counted again.
  - The RAM cap counted the weights' own bytes only. With the CPU path for weights in RAM (on by default on discrete
    cards) each also gets an int8 copy, ~3.6x the RAM for an IQ3_S model. A 16 GB PC could page or fail; the cap
    now counts it.
- **The GPU failsafe:**
  - Two threads failing at once (a split model losing both GPUs) no longer garble the hang marker.
  - A split model's GPU that hangs now writes the marker too.
- **A layer split that fails to load** frees each stage's memory on its own GPU (GPU 0 freed another driver's GPU's
  memory before).
- **`zero-server start -Preset X`** keeps the preset's `-Opt` / `-NoOpt` switches (they were dropped).
- **The launcher window** says to restart the computer after a GPU hang or a lost GPU, not to shrink the context.
- **Smaller fixes:**
  - An empty `log-dir.txt` no longer stops every `zero-server` command and the window.
  - On Linux, packaged models no longer trigger a catalog scan at every model switch.
  - The 256 MB log roll zips in the background, not with the log locked.
  - `./zero-launcher.sh` exits 4 for a busy port (as `zero-server`) and makes `--log-dir` absolute.
  - runz's `--mtp-drafts` help gives the real defaults.

## 2026-11-23: the server log: a second server no longer damages the first one's

- **Fixed:** a second serverz on the same logs folder rotated the running server's log before it stopped on the
  busy port. On Windows that truncated the live `server.log`, leaving NUL bytes and two servers' lines in one file.
  On Linux the running server went on writing into the renamed file.
  - The first server now holds `logs/server.lock` for its whole run. A second one rotates nothing and writes
    `server_pid<N>.log`, with a warning.
  - A `server.log` that cannot be moved is never truncated.
- **A long run's log rolls over at 256 MB** instead of growing without end, and old logs are zipped in pieces, not
  read into memory whole.
- **A start refused by the GPU hang marker rotates nothing,** so the log of the run that hung is kept. Under a
  service's restarts it used to be zipped and deleted after ten tries.
- `zero-server -LogDir` is made absolute and kept for later starts (`-LogDir default` forgets it).
- On Linux, after a GPU fault, `dmesg` is read when `journalctl -k` gives nothing (an unprivileged user).

## 2026-11-23: model folders from the window and the command line; runz's BOS; clearer start-up lines

- **New: model folders without editing a file (#81).** A folder of models elsewhere, e.g. `D:\ai\models`, was found
  only by writing it into `model-dirs.txt` by hand. Now:
  - `zero-server model-dirs` lists the folders, and `-Add D` / `-Remove D` change them (the folder is checked to
    exist);
  - the launcher window has **More > Model folders...**, with Add (a folder picker) and Remove, and the model list
    reads again;
  - `./zero-launcher.sh --model-dirs` / `--add-model-dir D` / `--remove-model-dir D` on Linux.
  - With no models found, `zero-server list` and the window say how to add a folder.
- **Fixed:** a `model-dirs.txt` saved with a BOM (Windows PowerShell 5.1's `Set-Content -Encoding UTF8`, Notepad's
  "UTF-8 with BOM") lost its first folder.
- **Fixed: runz gives a model that expects BOS (Gemma) its BOS for every text prompt,** as llama.cpp does. It was
  added for `--dump-ids` only, so a run of the same text went without it (#84: "prompt: 19529 tokens" for 19,530
  dumped ids). The server was not affected: its chat templates add BOS.
- **The start-up log names the OpenCL platform that compiles the kernels**, with the device, the driver and every
  platform found. A non-Intel stack (Mesa's rusticl, PoCL) chosen there is a warning.
- **`--mtp` on a file without the MTP block, with a DFlash2 drafter:** the log says the drafter is used instead
  of MTP. The MTP steps stayed at 0 without a word (#81).
- `zero-server -DryRun` on a model started by its path says the server sizes it at the start, not "no memory
  estimate for this model".

## 2026-11-23: the server keeps a log file by default, on Linux too

- **New:** serverz writes its log to `~/.inferzero/logs/server.log` (`%USERPROFILE%\.inferzero\logs\server.log` on
  Windows) as well as to stderr. Before, on Linux the log was only on the terminal, the journal or `docker logs`.
  A B580 owner who lost the GPU found no log to send.
- **Earlier runs** are kept next to it as `server_<date>_<time>.log`. The newest 10 stay as they are; older ones
  are zipped, and zips older than 90 days or past 200 MB together are removed. This is the scheme `zero-server`
  used on Windows, now with every log in the `logs` folder.
  - The old `%USERPROFILE%\.inferzero\server.log` moves in as an earlier run at the first start.
  - `server.out.log` moves into `logs` too.
- **Another folder:**
  - `--log-dir D` (serverz and `zero-launcher.sh`; it goes into a systemd unit too);
  - `zero-server -LogDir D`;
  - or `ARC_LOG_DIR`.
  A folder that cannot be written gives a warning and the default; the server runs on in any case.
- **Logs after a GPU fault:** the error lines and the crash report go into the file. The hang marker names the log
  of that run (`log=`), and the next start's refusal says where it is. On Linux, after a hang or a lost GPU, the
  kernel's last lines (`journalctl -k` or `dmesg`, where readable) go in too.
- `zero-server logs`, `zero-server doctor` and `./zero-launcher.sh --logs` show the path. `--log-disable` turns the
  file off as well.

## 2026-11-23: audit follow-ups: the room without the old cap, a mixed process's GPUs each their own

- **The long-context room is no longer capped at the old rule's** on a card that cannot hold the model. Where the
  estimate is above it, the old room did not fit either. Example: the 27B at `--slots 2 --mtp` and 16K needs ~3.1
  GiB against a 2.5 GiB cap. Since a card that pages is slower than one with more of the weights in RAM, the estimate
  now wins. Below the cap nothing changes (d-dorok's B580, the 27B at 4K with one slot: ~0.9 GiB, as before).
- **`runz --must-fit` exits with code 6**, not 3, which is now a GPU hang (docs/gpu-failsafe.md). website_bench
  reads the message, not the code.
- **A770 sweeps:** `ARC_GEMM_XW_SLM_TILE=32x32` or `ARC_GEMM_XW_SLM_CPS=1`, the default values, no longer turn
  off the 4 x 8 default. A sweep row that named them measured the old 4 x 4 shapes.
- **A layer split of unlike cards (one process):**
  - each GPU says its own XMX-off, 140T-preset and H8 lines, not only the first GPU;
  - a GPU on a second Level Zero driver (Linux) looks up that driver's list-append function for `ARC_BATCH`,
    instead of using GPU 0's.
- One GPU is unchanged.

## 2026-11-23: profiles show the CPU's share of the weights in host memory

- **Fixed:** `--prof` and `--prof-gen` turned off the CPU path for the weights kept in host memory
  (`ARC_HOST_CPU`, on by default on discrete cards). A profile therefore timed the GPU reading those matrices over
  PCIe, which the plain run never does. On skipzx-lab's A770 at 92K (#45), the profile showed every GEMV 2-4x
  slower than at 128 tokens.
- A profile now runs the same path as the plain run. The CPU's time is a row of its own, named after the matrix:
  `gemm_up (CPU)`.
- The plain run is unchanged.

## 2026-11-23: self-audit fixes: the long-context room, the big tile per GPU kind, the free's wait

- **The long-context room** (cards that cannot hold the model):
  - The MTP part is counted only when the block really loads. It was counted for a file without the block, or for
    a layer split's earlier stage: at 262K on the 27B that sent ~0.6 GiB of weights to RAM for nothing.
  - Every slot past the first counts its own recurrent states, two copies with MTP. With `--slots 4 --mtp` at 92K
    on a 27B, ~0.85 GiB was missing, enough to page.
  - The driver's credit ends once the slots' KV together passes one 32K context, as the old rule counts it. Before,
    2 slots of 32K kept the whole credit.
  - One slot is as before.
- **The A770's big-tile defaults per GPU kind.** In a process with an iGPU and a discrete 8-lane card (a layer
  split, with `ARC_GEMM_XW_BIG=1` on the iGPU), the big tile's shape and the fused gate / up default were decided
  once, for whichever GPU came first. Each kind now gets its own. One GPU is as before.
- **The XMX start check runs once per kind of GPU, not once per process** (the Researcher's part of the audit). In a
  layer split of unlike cards, the second card took the first one's results:
  - a B60 first gave the A770 2D block loads, which Alchemist has not, and its own XMX kernels went unchecked;
  - an A770 first took the B60's 2D loads away, or all of its XMX if its own check failed.
  The H8 kernels' check is kept per GPU kind too. A tensor split of one kind still checks once.
- **The failsafe:** with `ARC_GPU_WAIT_S` set, a buffer's free that waits past the limit is a hang too.
- Not measured: there is no GPU run on the laptop for these. A single GPU and a single slot take the same paths as
  before.

## 2026-11-23: a GPU failsafe: a hang named and ended, and one hang stays one

- **New: exit codes for GPU faults.** A GPU fault now ends the process with a code of its own:
  - 3: a GPU hang;
  - 4: a lost device (the driver reset the GPU);
  - 5: another Level Zero failure mid-work.
  No GPU call is made after a lost device. The error line names the last kernel launched and the program
  ([docs/gpu-failsafe.md](docs/gpu-failsafe.md), [docs/logging.md](docs/logging.md)).
- **New: `ARC_GPU_WAIT_S`, a limit in seconds for one GPU wait.** Past it the process ends as a hang. It is off
  unless set, and at least 5 s. `ARC_WAIT_STATS=1` prints the run's longest wait, to pick a default for iGPUs later.
- **New: the hang marker**, `%USERPROFILE%\.inferzero\gpu_hang.txt`. After a hang or a lost device, the GPU
  programs refuse to start until the computer restarts (Restart, not Shut down, which keeps Windows' boot time
  with Fast Startup) or for 12 hours. `runz --clear-hang` deletes the marker, and `ARC_IGNORE_HANG=1` runs anyway.
- **The launchers no longer restart onto a hung GPU:**
  - `zero-server` prints the marker;
  - the Linux launcher's systemd unit stops restarting on 3 / 4;
  - the Docker container stays up idle.
- **New: `bench/gpu_guard.ps1` / `.sh`, a watchdog for GPU test runs.** It:
  - refuses while a marker or another GPU job is there;
  - keeps the screen awake;
  - sets the wait limit;
  - kills the run past its timeout.
- Why: a hung test kernel (an attention prototype, not in any release) froze the development laptop's screen twice
  on 2026-11-23.
- With the defaults, results and speed are unchanged: no kernel changed, and the waits are the same calls as before.
- **Errors that were swallowed silently now leave a line:** an engine that could not be bound again, a failed
  access line, `/metrics` or an MCP server's tools give a `W` line. An exception that reaches `serverz`'s `main` is an
  `E` line and code 1 (it was a crash).
- **Fixed in the long-context room (the entry below):**
  - the MTP block's part is counted only when the block loads (`--mtp` on a model that has one);
  - its KV is counted per slot.

## 2026-11-23: long contexts on cards that cannot hold the model: enough weights in RAM, no paging (#45)

- **Fixed:** at a long context on a card that cannot hold the whole model, too few weights went to RAM and the GPU
  paged. skipzx-lab's A770 (16 GB) with the 27B at 92,672 tokens and MTP: 0.32 GiB in RAM where ~1 GiB was needed,
  15.59 GiB on a 15.11 GiB share, a 92K prompt at 645 tok/s.
- The room the plan leaves on the GPU now counts:
  - the MTP block's KV cache and working buffers;
  - the decode partials, which grow with the context;
  - the driver's reserve only while the context is small (it was subtracted twice, which left no margin at 92K).
- At 4K the room is as before, give or take the MTP parts (d-dorok's B580 setting, #37).
- `ARC_FIT_PARTS=1` also prints the room by part.

## 2026-11-23: the A770 at 1,710 tok/s: its GEMM barrier split, every GEMM at 4 x 8

- **New defaults on discrete Alchemist cards (A770 / A750 / A580):** the big tile's barrier between local-memory
  stages is split into an arrive and a wait (`ARC_GEMM_XW_SPLIT`), and every GEMM's big tile runs 4 x 8 sub-groups
  (`ARC_GEMM_XW_SLM_WG`). The work-group order, the fused gate / up and `ARC_H8_OUT` stay on as before.
- **Measured:** skipzx-lab's A770 (Linux), the 27B at a 4K prompt, A B B A: 1,594.3 / 1,593.1 tok/s with the
  defaults of before -> **1,710.3 / 1,710.0** (+7.3 %). That is the 1,700 goal. The Windows pair (hansong80) is still
  to confirm.
- Bit for bit the same results. If the start check finds the split barrier differing or missing in the driver, the
  plain barrier is kept. `ARC_GEMM_XW_SPLIT=0` gives the shapes and the barrier of before. The Arc 140T and other
  iGPUs are unchanged.

## 2026-11-23: fewer weights in RAM on 12 GB cards that cannot hold the whole model; no false "does not fit"

- **The automatic room on a discrete card that cannot hold the whole model is smaller,** so fewer of the weights go
  to host memory. d-dorok's B580 (12 GB) with the 27B at 4K: the automatic room kept 1.02 GiB of weights in RAM
  (generation 9.69 tok/s), where `ARC_HOST_KEEP_GB=0.6` kept 0.34 (15.18 tok/s) and 0.5 started paging.
  - A dense model's activations are now counted from the buffers the engine makes (0.37 GiB for the 27B's
    1,024-token chunks, counted as 0.63 before).
  - The fixed part is 0.25 GiB instead of 0.4.
  - The room comes out at ~0.9 GiB there: below the 1.0 that measured 12.87 tok/s, and well above the 0.5 that paged.
  - To be measured on his card. `ARC_HOST_KEEP_GB` still sets it by hand.
- **Fixed: "does not fit ... expect paging"** was printed on every run with weights in host memory, the fastest
  included. The check now uses the limit the planner fills: the card's whole memory.
- **The smaller fixed part applies to dense models only** (since 2026.11.23.06): MoE models, Flash Next and
  DeepSeek-V4.1 keep 0.4 GiB, as only a dense model was measured.
- **A room set by hand below the automatic one is warned of at load** (`ARC_HOST_KEEP_GB` with the model tight):
  "its buffers may not fit and the GPU may page", with both values.

## 2026-11-23: the A770's big-tile barrier split, opt-in in the engine (`ARC_GEMM_XW_SPLIT=1`)

- **`ARC_GEMM_XW_SPLIT=1`:** the big tile's barrier between local-memory stages is split into an arrive and a wait,
  in the plain tile and the fused gate / up. xw_peak's "split" forms (2026.11.23.03) test the same kernel. Bit for
  bit: checked at start, and where it fails or the driver lacks the split barrier, the plain barrier is kept.
- **Not built:** a 4 x 4 form with the next k-half's reads issued before the current DPAS. On the A770 it spills
  (100-149 scratch messages at 32 x 32: the operands of both halves next to the 128 registers of sums).

## 2026-11-23: the A770's big tile shaped per input, and its barrier split (both opt-in, tests)

- **`ARC_GEMM_XW_SLM_WG_ROLES="group=X,Y;..."`:** the big tile's sub-group shape per group of GEMMs that read the
  same input: `dn` (the DeltaNet's qkv and z), `attn` (q, k, v), `ffn` (gate and up), `down`, `out` (ssm_out and o).
  For example `dn=4,8` to see whether the DeltaNet's input GEMMs prefer 4 x 8 as the gate / up do. Bit for bit,
  checked at start for each listed shape.
- **`xw_peak`'s "split" forms** ("slm 32x32 4x4 / 4x8 e2 p wgl split", gemm_xw8.cl `-DXS_SPLIT`): the big tile's
  barrier a chunk split into arrive and wait. skipzx-lab's local-memory probe put that barrier at 37 % of the 4 x 8
  loop's time. Bit for bit; in xw_peak only so far.
- **Fixed** before it could matter: with `ARC_H8_OUT`, the ssm_out / o inputs were written in the default shape's
  order whatever their GEMMs' shape. That is the same under today's defaults; only a role list with `out` differed.
- `xw_peak`'s "bg" forms measured slower on the A770 (98 / 83 T against 127): `ARC_GEMM_XW_BG` stays off.

## 2026-11-23: no more out-of-memory at the first prompt on Windows machines with a lot of RAM (#82)

- **Fixed:** on Windows, a discrete card with a lot of RAM (a B70 with 96 GB, Flash Next) ran out of memory at its
  first prompt. The automatic RAM tier for MoE experts grew past what Windows lets the GPU map of system memory
  (about half the RAM): 52.1 GiB against a 47.9 GiB budget. The automatic tier is now capped at that budget, less
  what the GPU maps already and 4 GiB, and its log line says so when the cap applies. A size set by hand
  (`--expert-ram-gb`, `ARC_XRAM_GB`) is kept, with a warning when it is larger. Linux is unchanged.
- **The GPU memory lines describe the right GPU:** on a desktop with an Intel iGPU and an Arc card, they read the
  iGPU's numbers ("Windows budget 47.13 GiB" on a 32 GB B70). They now take the adapter of the engine's GPU, and on a
  discrete card add a line for the RAM the GPU maps.

## 2026-11-23: the A770's prompt defaults: its GEMMs in the work-group order, the fused gate / up at 4 x 8

- **New defaults on discrete Alchemist cards (A770 / A750 / A580):**
  - the big tile's operands in its work-group order (`ARC_GEMM_XW_WGL`);
  - the fused gate / up launch (`ARC_GEMM_XW_GU`), at 4 x 8 sub-groups while every other GEMM keeps 4 x 4
    (`ARC_GEMM_XW_SLM_WG_GU`);
  - the DeltaNet and attention outputs rotated where they are made (`ARC_H8_OUT`).
- **Measured:** skipzx-lab's A770 (Linux), the 27B at a 4K prompt, A B B A: 1,585 tok/s with the best settings of
  before -> **1,604.5 / 1,609.0** with these, about +5 % over the previous default. The Windows pair (hansong80) is
  still to confirm.
- Bit for bit the same results (each checked at start). `=0` turns each one off. The Arc 140T and other iGPUs are
  unchanged.
- **`ARC_GDN_FUSE2=1` measured slower on the A770** (gdn_recur 338 -> 392 ms, -1.9 %): it stays off.

## 2026-11-22: the A770's big tile with B from global memory, opt-in (`ARC_GEMM_XW_BG=1`)

- **`ARC_GEMM_XW_BG=1`** (with `ARC_GEMM_XW_WGL=1`): the big tile keeps only A in local memory, and each sub-group
  reads its B straight from global memory, where the work-group's token sub-groups share it in L1. Local-memory reads
  per XMX operation halve, for the A770, where local-memory bandwidth may be what holds the GEMMs at ~56 % of peak
  (`xw_peak --probe` measures it). Also with the fused gate / up (`ARC_GEMM_XW_GU=1`).
- Bit for bit: checked at every start (a failure turns off only this). On the laptop (XMX emulated), the 4B's logits
  are byte for byte the same with it, with the fused gate / up, with `ARC_GEMM_XW_SLM_WG_GU=4,8` and with the copy
  path forced.

## 2026-11-22: xw_peak times the big tile's local-memory loop; model ids without "-mtp-mtp"; --bench-batch on one GPU

- **`xw_peak --probe` has local-memory rows:** the A770's big tile reads its operands from local memory, which the
  probe did not time before. The new rows time that inner loop on local memory alone (reads with the XMX work, reads
  only, the XMX work only, and with a barrier a chunk, at 4 x 4 and 4 x 8 sub-groups), in bytes a clock per Xe-core.
  They say whether local-memory bandwidth is what holds the A770's GEMMs at ~56 % of their peak.
- **`xw_peak`'s "bg" forms** ("slm 32x32 4x4 / 4x8 e2 p wgl bg"): the big tile with only A in local memory and B read
  from global memory, halving the local-memory reads per XMX operation. Bit for bit; in xw_peak only so far.
- **Model ids:** for a repository whose GGUF id already ends in "-mtp" (Unsloth's MTP GGUFs), the variants are now
  `…-mtp-novision`, `…-vision` and `…-std` instead of `…-mtp-mtp`, `…-mtp-vision` and `…-mtp-std`. The main id and
  every shortcut (`35b-mtp-std`, …) stay the same.
  The old ids are still accepted in requests (`/api/show`, a chat's `model`, a switch), only no longer listed.
- **`runz --bench-batch N` on one GPU** sizes the engine for N slots at load, as on several GPUs, so batched decoding
  is no longer capped at 1 + the drafts ("forward_batch: not for this model or too many rows").

## 2026-11-22: attn_x8's lazy rescale, opt-in and parked (`ARC_ATTN_X8_LAZY=1`)

- **`ARC_ATTN_X8_LAZY=1`** (with `ARC_ATTN_X8=1`): where no token's running maximum moved in a span, the XMX prompt
  attention's output update is one fused multiply-add instead of a multiply and a multiply-add. The compiler counts
  128 fewer instructions a span per sub-group.
- **Not bit for bit:** each such update is rounded once instead of twice. The 27B on 480 tokens against full
  precision, token by token: KL 0.00059 (max 0.0157), the top token the same on 471 / 480 (98.1 %). Without it,
  attn_x8 gives 0.00060 (max 0.0100, 476 / 480) and the default attention 0.00056 (max 0.0133, 469 / 480).
- **Parked:** the A770 runs put attn_x8 1.4-1.5x behind the default attention even at its best, and this step alone
  cannot close that.

## 2026-11-22: the DeltaNet recurrence in one sweep a token, opt-in (`ARC_GDN_FUSE2=1`)

- **`ARC_GDN_FUSE2=1`:** `gdn_recur` merges each token's state update with the next token's first sum into one sweep
  over the state, with twice as many independent sums in flight. The 27B runs only 768 threads of it on an A770's 512
  EUs, so each thread waits on its chains of 32 dependent multiply-adds, and this is the lever for that.
- Bit for bit the same: every element and sum keeps its order. The 4B's logits are byte for byte the same on the
  laptop for prompt chunks and generated tokens.
- On the laptop's 125H it is slower (gdn_recur 37.2 -> 40.6 ms on a 512-token prompt): that GPU has few EUs and
  enough threads to hide the wait. Opt-in until the A770s measure it; not with `ARC_GDN_PF`.

## 2026-11-22: the A770's big tile shaped per GEMM, opt-in (`ARC_GEMM_XW_SLM_WG_GU`)

- **`ARC_GEMM_XW_SLM_WG_GU="X,Y"`:** the FFN's gate and up GEMMs use their own work-group shape on the A770's big
  tile, while every other GEMM keeps `ARC_GEMM_XW_SLM_WG`'s. skipzx-lab's A770 measured the fused gate / up fastest
  at 4 x 8 sub-groups (667 against 700 ms at 4 x 4), but the down and qkv GEMMs fastest at 4 x 4 (394 / 145 against
  418 / 151 ms). His best is therefore `ARC_GEMM_XW_SLM_WG_GU=4,8` with the default 4 x 4 for the rest.
- Each GEMM's input is written in the order of the GEMM that reads it, so the FFN's and the attention's inputs can
  differ, as `ARC_GEMM_XW_WGL` needs.
- Bit for bit: the start checks run both shapes. On the laptop (XMX emulated), the 4B's logits are byte for byte the
  same with GU 4 x 8, 8 x 4 and the reverse, with and without WGL and the fused launch.

## 2026-11-22: the A770's XMX prompt attention without its doubled softmax, opt-in (`ARC_ATTN_X8_PSH=1`)

- **Why `attn_x8` lost to `attn_q8` on the A770:** the compiler's output for the A770 shows its span loop at 1,460
  instructions for 36 XMX operations. They are nearly all float work, not memory or integer math. The 27B's heads
  of 256 dims are split over two sub-groups, and both computed the whole softmax of the same tokens.
- **`ARC_ATTN_X8_PSH=1`:** one sub-group of each pair computes the scores over all 256 dims and the softmax once,
  and hands P to the other through local memory. It needs one barrier a span instead of two. The span's cache
  blocks are also counted without a division. Bit for bit the same as `attn_x8`: on the laptop (XMX emulated), the
  4B's logits match byte for byte at three work-group shapes, and the 27B's at the A770's default one.
- **Fixed:** `ARC_ATTN_FX_DEFS` (extra build options for the attention kernels, for tests) never reached the build.
  Its value was cached as empty. Runs that used it measured the default kernel.
- Opt-in, with `ARC_ATTN_X8=1`, until the A770s measure it.

## 2026-11-22: the fused norm's kernel source back as it was

- **`rmsnorm_h8r` (the fused norm, on by default on discrete cards) has its source as before 2026.11.22.20.** That
  release had moved its rotation into a function shared with the new `ARC_H8_OUT` kernels. The math was the same,
  but a compiler can round code differently once it is moved, so the default kernel is back to its old text. The new
  kernels use a copy of the function.
- The 4B's logits are byte for byte the same at 8 and 16 lanes, with and without `ARC_H8_OUT`.

## 2026-11-22: the attention and DeltaNet outputs rotated where they are made, opt-in (`ARC_H8_OUT=1`)

- **What changes:** the inputs of the output GEMMs (`ssm_out` after the DeltaNet norm, `wo` after the attention
  gate) are rotated for H8 by the kernels that make them (`gated_norm_h8r`, `attn_gate_h8r`). The fused norm
  (`rmsnorm_h8r`) already does this for the layer norms. Each row stays in local memory.
- **What it saves:** the f32 copy of the row is no longer written and read back (100 MB a layer of the 27B at a 4K
  prompt), and the separate `h8_act` launch goes: 64 of a 27B prompt's 128 `h8_act` launches.
- **Results:** bit for bit the same. On the laptop, the 4B's logits are byte for byte the same with it on and off,
  with and without the A770's packed orders, `ARC_GEMM_XW_WGL` and `ARC_GEMM_XW_GU`. The 27B's logits are the same too, and its three passes take
  98.4 ms instead of 132.5 on the laptop (-26 %).
- **Where it applies:** where H8 rotates from the f32 copy, the same cases as the fused norm (`ARC_H8_NORM`: on by
  default on discrete cards).
- Opt-in until the A770s measure it.

## 2026-11-22: the A770's GEMM operands in its work-group order, opt-in (`ARC_GEMM_XW_WGL=1`)

- **The engine writes the work-group order `xw_peak` measured** (+6.5 % on skipzx-lab's A770 there): with
  `ARC_GEMM_XW_WGL=1` on Alchemist, the big tile's activations and weights are laid out so each work-group's
  64-value chunk is one contiguous run of each. The kernels that make them write that order directly, with no
  extra pass:
  - the activations: `h8r_act` and the fused norm `rmsnorm_h8r`;
  - the weights: `h8r_decode`.
- **Works with `ARC_GEMM_XW_GU=1`**, the fused gate / up launch.
- **The exceptions:**
  - a weight's first chunk, made in two passes, keeps the packed order;
  - a GEMM the big tile does not take reads a copy of its input in the packed order.
- Not with the 32 x 48 tile, `ARC_H8_Q2` or the 140T preset's resident weights.
- Bit for bit the packed order. Every start checks it, and a failed check turns off only this option. On the laptop
  (DPAS emulated), the 4B's logits matched byte for byte in every combination:
  - with and without the fused gate / up;
  - the fused norm;
  - 4 x 8 sub-groups;
  - the copy path (`ARC_GEMM_XW_WGL=2`, a test that forces it).
- Opt-in until the A770s measure it.

## 2026-11-22: the B390 under Linux on the plain GEMM form; tensor parallel offered only for identical cards

- **Panther Lake's B390 under Linux runs the plain GEMM form again**, as under Windows: both Linux B390s measured it
  about 20 % faster at a 4K prompt than the 2D block loads (the 27B: 686 against 542-588 tok/s, and 715-717 against
  587-599). The results are bit for bit the same either way; `ARC_GEMM_XW_2D=1` still turns them on.
- **The launchers' automatic preset offers tensor parallel only for cards of one PCI device ID** (a new PC word,
  `multi-same`): tensor parallel takes no other mix, so a B60 + B70 or an A770 + A750 no longer gets `-Gpus` set.

## 2026-11-22: the launchers' automatic "best measured" preset; options they could not set

- **"Automatic (best measured)" is the launchers' default preset.** It applies `scripts/best-setups.tsv`: settings
  measured faster than the defaults on a kind of PC, each with its reason shown and its evidence in the file.
  - a B390 with the 35B-A3B: prompt chunks of 16,384 where they cost nothing (`moe_big_chunk`, a new option);
  - a Meteor Lake laptop with the 27B or Gemma 4 12B: the NPU next to the GPU;
  - an Alchemist card under Linux with the 4B / 9B: decoded weights kept for short prompts;
  - two or more B-series cards of one kind: the 27B, 9B, 4B, 35B or Flash Next over all of them;
  - a model that does not fit the card: no drafting (MTP was 30-42 % slower there on a B580).

  Any setting changed by hand wins; "(none)" is the engine's defaults. The Linux launcher's `--no-auto` leaves them out.
- **Options the launchers could not set:**
  - zero-server: `-ExpertRamGb`, `-ExpertCacheGb` / `-ExpertCachePct`, `-MtpModel`, `-Mmproj`, `-Alias`,
    `-NoWebTools`, `-NoTerminal`, `-LogFile`, `-LogVerbosity`;
  - the Windows launcher's Advanced section: fields for those, any listen address, the driver's reserve and the
    speech requests at once;
  - the Linux launcher: `--think-budget`, `--session-cache-gb` (8 by default, as on Windows), `--chunk`.
- **Fixed:**
  - presets kept `-Opt` / `-NoOpt` / `-DefaultOpt` on load;
  - no option passed twice (`-ListenHost`, `-Drafter`, `--budget`);
  - the chunk "auto" (the server's choice) and 16,384;
  - the longest clip up to 600 minutes (as serverz takes it);
  - a thinking budget of -1 for no limit.
- **The layer split is offered for the 35B-A3B** (a new model word, `moe_std`) and not for Flash Next.

## 2026-11-22: structured output checks only what is new (#80)

- **Completed values are no longer parsed again.** A value the checker completed inside the answer so far (a key's
  string, an enum value, an array's item) ends where it ended for every later check, so it is kept with its schema
  node and position, and skipped. A check now costs the member being written, not the whole answer, and nothing it
  decides changes.
- **An enum's options are made once,** not for every candidate token (a 600-value enum built 600 strings each time),
  and the rest of the answer is compared in place instead of copied.
- **Measured on the 4B at temperature 0, the answers byte for byte the same:**
  - a 42,855-character schema with a 600-value enum: 15.0 / 22.2 s -> 13.3 / 13.2 s for two ~250-token answers;
  - 20 anyOf branches, each starting with a 60-item array, a 1,363-token answer: 18.3 -> 19.1 tok/s.

  Without a schema the same prompts run at 18.6 / 19.7 tok/s, against 19.3 with it: on the laptop the 4B is held by its generation. StealthDrifter's own 32K schema on the 9B (13x slower before) is still to be measured.
- `ARC_JSON_PREFIX=0` turns the memo and the first-bytes verdicts off; the enum cache stays.

## 2026-11-22: faster structured output with large schemas (#80)

- **Each candidate token was checked by parsing the whole answer against the whole schema again.** Where few tokens
  fit (an enum, a key), the sampler goes far down the vocabulary; with a 32K-character schema that made the 9B 13x
  slower (StealthDrifter, #80).
- **Now:** once the first few candidates of a step are refused, the verdict on a candidate's first byte and first
  two bytes is kept for that step. A text that cannot become a valid value has no continuation that can, so a token
  whose start was refused is refused without a parse.
- **The same tokens are allowed, so the answers are the same.** The 4B at temperature 0 with a 42,855-character
  schema (a 600-value enum and an anyOf of 20 objects): byte for byte the same answers, 15.0 / 22.2 -> 13.4 / 13.2 s
  for two answers of ~250 tokens. `ARC_JSON_PREFIX=0` checks every candidate in full, as before.

## 2026-11-22: work-group-ordered operands for the A770's GEMM, in xw_peak

- **`xw_peak`'s " wgl" forms** ("slm 32x32 4x4 / 8x4 / 4x8 e2 p wgl"): the A770's big tile reading A and B in its
  work-group's order (`gemm_xw8.cl -DXS_WGL`), so a work-group's 64-value chunk is one contiguous run of each,
  after oneDNN's blocked layouts. Our packed order already gives each DPAS operand in one block read; this adds the
  locality.
- Bit for bit the reference (emulated on the laptop). ocloc for the A770: no spill, the loops as the plain forms'.
- In `xw_peak` only: the engine would need `h8r_act` / `h8r_decode` to write that order, worth doing if an A770
  shows a gain.

## 2026-11-22: the FFN's gate and up in one launch on the A770, opt-in

- **`ARC_GEMM_XW_GU=1` on Alchemist:** the FFN's gate and up GEMMs in one launch of the A770's big tile, whose
  epilogue writes silu(gate) x up. The gate's values (285 MB a layer of the 27B at a 4K prompt) are no longer written
  out and read back. The B-series' 16-lane form gave a B60 +3.3 % at 4K.
- Bit for bit the two launches: checked at every start, and on the laptop with emulated DPAS (the 4B's logits).
- Opt-in until the A770s measure it.

## 2026-11-22: xw_peak against the A770's own tile; two bigger local-memory work-groups to measure

- **`xw_peak`'s reference is the model's tile:** on a discrete 8-lane GPU (Alchemist), "slm 32x32 4x4 e2 p", the
  engine's big tile there; elsewhere "default 32x16" as before (`--ref NAME` picks another). `--only` takes several
  names (a comma list, or `--only` again).
- **Two forms to measure on an A770:** "slm 32x32 8x4 e2 p" and "slm 32x32 4x8 e2 p", the 32 x 32 tile in work-groups
  of 256 x 128 / 128 x 256 values with both operands in local memory. ocloc for the A770: no spill, 5.3 / 5.5
  instructions a DPAS against 5.6. Bit for bit the reference's (emulated on the laptop). The engine takes them with
  `ARC_GEMM_XW_SLM_WG=8,4` / `4,8`.
- The 32 x 48 tile stays opt-in: on an A770 it was 11 % slower, and the 26.40 driver's compiler spills it (1,440 B a
  thread), where ocloc did not.

## 2026-11-22: repairs of options that disagreed or clashed; the 35B's 8,192-token chunk

- **The 35B-A3B (a standard MoE model) reads prompts in chunks of 8,192 tokens** under `--ctx auto`, where that
  keeps the same context and every expert the GPU held at 4,096 (the user's request).
  - The logits are byte for byte the same at 4,096, 8,192 and 16,384.
  - Speed: a B390 with every expert on the GPU, 16K prompt 1,362-1,411 -> 1,659 tok/s; the laptop +4 %.
  - Where 8,192 would take context or expert cache it stays at 4,096: the laptop's 131,072-token context, for one.
    `ARC_MOE_BIG_CHUNK=1` tries 16,384 first, by the same rule (before, it could cut the context to 32K or take
    expert cache without a word); `=0` keeps 4,096.
- **The model list shows the chunk and drafts the server uses:** it said "MoE 8192" while the server ran 4,096,
  counted Flash Next as MoE (5 drafts, not 3), and showed the 27B's 7 drafts on every card (4 on Alchemist and the
  B60 / B65 / B580, 3 on the B70). The three help pages say the same rules now.
- **Options win over their variables:** `--expert-ram-gb` over `ARC_XRAM_GB`, `--expert-cache-gb` /
  `--expert-cache-pct` over `ARC_XCACHE_GB`, as `--npu` and `--precise` already did.
- **The DFlash2 drafter is kept where a smaller prompt chunk makes room for it:** with `--dflash auto` it was
  dropped before the smaller chunks were tried, so a 16 GB card lost it.
- **The RAM tier on smaller machines (#80):** half the free RAM, leaving at least 4 GiB, where that is more than the
  free RAM less 16 GiB. A 32 GB machine had none. The experts the GPU's cache holds are no longer copied into the
  tier unless the tier alone holds them all, so it keeps room for the others.
- **runz's bandwidth line** ("N % of this GPU's measured X GB/s") no longer measures system memory on a nearly full
  card (a B580 with the 35B read "1326 % of 14 GB/s"): its test buffer is sized by the room left, or the figure is
  left out.
- **zero-server:**
  - `-SplitLayer` and `-TensorSplit a,b` (serverz `--split layer` / `--tensor-split`);
  - `-Model` takes a model's variant by its id or shortcut (`flash-fast`, `27b-precise-prompt`);
  - presets can hold `-Opt` / `-NoOpt` / `-DefaultOpt`.
- **zero-pi:**
  - `--port`, passed to zero-server; Pi's model list now follows the server's port;
  - variant shortcuts (`zero-pi flash-fast`);
  - `--vision` without a value says so.
- **Help pages:** what a split takes (Gemma 4 runs on one GPU; the layer split takes Qwen dense and standard MoE;
  no drafting, images or saved conversations on a split yet), the shortcuts 35b-m / flash-ar4 / g31, and
  `-BudgetGb`'s default.

## 2026-11-22: a 32 x 48 GEMM tile for the A770, opt-in

- **`ARC_GEMM_XW_SLM_TILE=32x48 ARC_GEMM_XW_SLM_WG=8,4`:** the prompt GEMMs on Alchemist in 32 x 48 tiles, a
  work-group of 8 column x 4 token sub-groups through local memory, after the strategy of oneDNN's int8 GEMM (ideas
  only; credited in NOTICE).
  - To fit 256 registers, the weights are read a k-half at a time, and the next chunk is read after this one's
    DPAS. In the K loop, ocloc for the A770 counts 4.2 instructions a DPAS and no spill.
  - A width that is not a multiple of 384 (the 27B's 5,120 and 17,408) runs its rest with today's 32 x 32 tile.
  - Bit for bit the same results: checked with emulated DPAS on the laptop (`xw_peak` and the 4B's logits) and at
    every start.
- **Not measured on an A770 yet**, so it stays opt-in. `xw_peak --only "slm 32x48 8x4 e2 p" --shape 17280x5120`
  times the kernel on widths it fits.

## 2026-11-22: structured output no longer stops on an escape (#80)

- **A JSON schema answer could stop mid-key with invalid JSON** (StealthDrifter, #80: `{"message_\u000` for the
  key `message_kind`). The constraint let an unfinished `\u` escape through as if it could still become the key, and
  a finished one always read as `?`, so nothing could follow.
  - `\uXXXX` escapes, surrogate pairs included, are now decoded to UTF-8.
  - In keys and in enum / const strings, an unfinished escape is allowed only when it can still become the next
    character of a name that fits. Enum and const strings are compared by their decoded text, so `café`
    matches "café".
  - A `\u` escape of a plain printable ASCII character (`\u0074` for `t`) is refused: JSON allows it, but a model
    whose next word did not fit fell back to them letter by letter. It now writes the letter.
- **Checked:**
  - the checker's tests (`tests/test_api_compat.cpp`), including his schema and the same object inside anyOf;
  - the 4B at temperature 0 with seed 181: 8 of 8 answers valid, plain keys and `"story_turn"`.
- **For tests:** `ARC_DEBUG_JSON=1` (with `ARC_LOG_LEVEL=debug`) logs each token the constraint refused, with the
  token taken instead.

## 2026-11-22: Flash Next runs in its precise mode by default, now exact where it was not

- **Precise mode is the default for Qwen3.8 Flash Next** (the user's choice). On 480 tokens of markdown its KL
  against the f32 reference is 0.0033, against 0.0415 in the fast mode; on 3,584 tokens of prose 0.0073, against
  0.0109.
  - The cost on the laptop: prompts at 59 % of the fast mode's speed (3,584 tokens: 74.8 against 127.7 tok/s),
    generation a little slower, and the automatic context 106,496 instead of 131,072 (f16 keys and values).
  - In precise mode the system-prompt cache and saved conversations are off, as before.
- **The fast mode stays, bit-identical to the default before:**
  - `zero-server -Fast` (`-NoPrecise` too), `zero-pi --fast`;
  - the model `flash-fast`;
  - the launchers' "Precise mode" switch off;
  - `serverz --fast`, or `ARC_FN_PRECISE=0`.

  It is kept on a restart and a model switch, like `-Npu`; `-Precise` goes back (and passes `--precise`, which wins
  over an `ARC_FN_PRECISE=0` in options.json). A faster-whisper folder in `-Whisper` no longer reads as `--fast` on
  the next start: the state file keeps the Whisper and ASR folders in fields of their own.
- **With sparse attention** at 3,584 tokens of prose, precise mode is 0.0030 against the sparse reference (fast
  0.0091). Under the 64-key test cut on the markdown it is 0.0209 (fast 0.0497), still over the limit there: the
  block selection's near ties are left to look at.
- **Two fixes made precise mode 8x more exact on markdown** (0.0285 -> 0.0033; token by token 0.0274 -> 0.0021):
  - **The per-layer embedding block:** its key and value matrices are BF16 in the file and were turned into Q8_0 at
    load, 0.45 % off. They are now computed from the file's values on f32 inputs.
  - **Q4_K, Q5_K and Q2_K matrices in prompts:** they were requantized to plain int8 for the prompt GEMM, which a
    generated token never sees. They now keep their own values, scales and minimums (the GEMM's layouts 102 / 103).
    `ARC_W8_MINS=0` turns this off.
- **For tests:** `ARC_DBG_PLE=file` (runz) and `REF_DBG_PLE=file` (`ref_forward`) write the per-layer embedding
  block's values at the last row.

## 2026-11-22: Flash Next's KL on markdown, explained (no change to the defaults)

- **The default mode is what one-pass int8 activations allow on such text.** The f32 reference with only its matmul
  inputs rounded to int8 once is KL 0.0556 from pure f32 on 480 tokens of USAGE.md. The engine's default is 0.0415.
  With every input on two passes the reference is 0.0073.
- **Why markdown:** Flash Next's 10th and 11th experts are often nearly tied (0.002-0.05 apart in logit), so a small
  error flips a choice. At the worst token 15-16 of the 48 layers pick a different expert, and each flip is a jump in
  the error.
- **No cheap fix:** two passes for the router alone, the experts alone, the rest alone, or any pair of them all stay
  at 0.050-0.060. Only all of them together brings it down.
- **Precise mode is 4x above its own floor** (0.0285 against 0.0073):
  - a kernel used only for prompt chunks of more than 8 tokens adds error at layer 0;
  - the per-layer embedding block adds error at layer 1.
  
  To fix next.
- **For tests:**
  - `ARC_FN_RT32=1`: Flash Next's router in f32 on BF16 rows, alone;
  - `ref_forward` with `REF_ROUTES`: Flash Next's chosen experts too.

## 2026-11-22: MoE models on a layer split; the launchers' review fixes; Flash Next's KL on markdown

- **Qwen's standard MoE models run on `--split layer`.** For example, the 35B-A3B over a B60 and an A770.
  - Each stage has an expert cache for its own layers' experts, and its own list of cached experts for the next start.
  - The stages share one RAM-tier budget (half the free RAM beyond 16 GiB, at most 32 GiB a stage, 128 GiB in all).
    Before, each stage took all the free RAM less 16 GiB, so the first could pin nearly all of it.
  - `--ctx auto` on a split gives the largest context with everything on the GPUs; the experts that don't fit then
    come from RAM.
  - Each stage says at load what its GPU holds.
  - On the laptop, the 35B over 2 simulated stages gives logits byte for byte the same as one GPU, with full and
    with small caches. Flash Next, Gemma and DeepSeek are not yet supported on a split.
- **Launchers** (the Researcher's review):
  - Images is greyed where the drafting mode chosen has no row with images;
  - a greyed switch is no longer passed at Start;
  - the Linux menu keeps within the terminal's height (the options list scrolls);
  - MTP with no DFlash2 drafter found starts with plain `--mtp`.
- **Expert lists:** their host memory has two halves used in turn and is freed with the engine. The CPU experts' two
  host buffers, never freed before, are now freed with it too.
- **Flash Next's KL on 480 tokens of USAGE.md** (markdown and commands, from position 0) is over the limit on every
  GPU, not only on a B70:
  - default: 0.0497 on the laptop, 0.0570 on the B70;
  - precise mode: 0.0356 on the laptop, 0.0338 on the B70.
  
  The earlier ~0.009 was measured on prose at positions 3,328-3,583. Under study; no change yet.

## 2026-11-22: a layer split keeps its weights on the cards; faster CPU experts; KL script folders

- **Fixed: `--split layer` put weights in host memory for no reason** (MaineTim, two B60s, #44). Each stage counted
  the whole model's weights when deciding how much to keep in RAM, though it holds only its own layers. The 27B over
  two cards put 4.64 / 6.15 GiB of each stage's weights in RAM, and the server generated 0.91 tok/s instead of ~23.
  Each stage now counts the tensors it loads. One GPU is unchanged; the split's logits are the same as one GPU's
  (simulated, the 4B).
- **`--tensor-split` with the wrong number of shares** says so ("3 shares for 2 GPUs") instead of "at least one above
  0".
- **MoE generation with the expert cache: two host waits fewer for each layer, four when `ARC_XCPU=1`.** The hit and
  miss lists are copied to the GPU without waiting. With `ARC_XCPU=1` a B60 spent ~2 s of 128 tokens in those waits
  (skipzx-lab, #57). The results are the same bit for bit (Flash Next, 32 generated tokens, the logits of every step);
  the speed is to measure on a card. `ARC_XLIST_SYNC=1` restores the old writes.
- **`runz --bench-pp`** prints the experts line (cache hits, reads, the CPU experts' times) as a text prompt does.
- **`bench/kl_options.sh` / `.ps1`:** each model file gets its own folder of cached references. The bash script's
  `tr` failed on a reverse range, so every model shared one folder and could read another model's references
  (Daleang, #73).

## 2026-11-22: the launchers show one row per model, its options as switches (QUEUE row 15, step 3)

- **One row per model file** in both launchers. The up-to-six rows a file had (MTP + images, MTP, images, standard,
  MTP block only, DFlash2 only) are now the model's **Drafting** choice (Off / MTP / MTP + DFlash2 / DFlash2, the ones
  it has) and its **Images** switch.
- **The selected model's options sit next to it as switches,** each with its tip (hover, or the line under the
  switches) and a line saying what it needs or can't be combined with, whether the output stays the same, and its
  cost. An option that doesn't apply is greyed with one short reason ("for MoE models only", "turn Drafting on
  first", "needs 2 or more GPUs", "not with Multi-GPU by layers"). The ones that don't apply are folded into one line
  that shows them, so the panel stays short.
- **Choose-one groups:** Attention (the model's default / Sparse / Full) and Multi-GPU (one GPU / split by tensors /
  split by layers).
- **"Changed from the defaults"** lists what you turned on or off, with **Reset**. A switch left alone stays the
  engine's default, so a later release's better default still reaches you. The choices are kept in
  `options.json` as before.
- **Windows:** the models on the left, the switches on the right. There's a fit bar of the GPU memory (weights,
  context, buffers), and Advanced (port, network, slots, presets, speech, the rest) is collapsed by default. Other
  changes:
  - the info marks use Windows' own info icon;
  - the window has its own taskbar button with the inferzero icon;
  - the splash screen's blue line is now a progress bar.
- **Linux:** `./zero-launcher.sh` opens a full-screen menu in plain text, 80 columns, no colour:
  - arrow keys move, Tab switches between the models and the options, Space switches, Enter starts;
  - number keys still pick a model;
  - the numbered menu is kept for a terminal that can't draw it.
  
  Drafting and Images go to `serverz` as `--mtp` / `--draft` / `--no-mmproj`. `--opt ID --model KEY` now refuses an
  option that model can't take, with the same reason, before saving it.
- **One source for both:** the rules come from `scripts/options.tsv` (`scripts/launcher-switches.ps1` on Windows, the
  same rules in bash). Both are checked against one table of cases (`tests/launcher_switch_cases.tsv`):
  `tests/test_launcher_switches.ps1` and `tests/test_zero_launcher.sh`.
- **zero-server:** `-Drafter mtp` / `dflash` with `-Vision off` works now: when the model list has no row for that
  pair, the drafter is passed as `--draft` itself.
- `h8_exact`'s default reads "off (H8 from 256-token chunks)" in the catalog, so the launchers read it as off.

## 2026-11-22: Flash Next's prompt mixers, where the BF16 rows cost, and `ARC_HCF_NB` (opt-in)

- **Found:** with the BF16 mixer rows (the default since 11-19, for accuracy), Flash Next's prompt mixers run as f32
  arithmetic (`hc_gemm_f32`), where the old Q8_0 rows ran as int8. On the laptop that's 37 % of a 2K prompt, about 6x
  the int8 form. On a Pro B70 the prompt is 11 % slower than with the Q8_0 rows (#73).
- **`ARC_HCF_NB=2` / `4`:** each work-item computes 2 or 4 output columns instead of 1, reading each input once for
  all of them.
  - The results are the same bit for bit.
  - It's slower on the laptop's GPU, which runs out of registers, so it's opt-in until a B-series card measures it.
    The compiler shows no spills for the B70's GPU.
- **Next:** an XMX form of these mixers that keeps their accuracy (KL-checked).

## 2026-11-22: larger prompt chunks for MoE models (`ARC_MOE_BIG_CHUNK=1`, opt-in)

- **`ARC_MOE_BIG_CHUNK=1`:** with `--ctx auto`, a standard MoE model (such as Qwen3.6-35B-A3B) takes prompt chunks of
  16,384 or 8,192 tokens instead of 4,096, where the context stays what 4,096 gave or at least 32,768 tokens.
- **Why:** each chunk converts every expert to int8 once, so larger chunks do that less often.
- **Measured on a B390** (cjm801, #75, Windows, the 35B UD-Q4_K_M): the 16K prompt went from 1,166 to 1,714 tok/s
  (+47 %), above OpenVINO's ~1,453 on the same machine.
- **Opt-in for now:** it becomes the default once the logits are shown the same at both chunk sizes on that model.
- **Fixed:** the experts line printed an absurd SSD rate ("19.59 GB in 0 ms (19587399680000.00 GB/s)") when the
  bytes came from the cache's fill. The rate now shows only when reads were timed.
- **Measured, no change:** a second Windows B390 is 15 % slower with the 2D GEMM form too, so it stays Linux-only.
- **The option list:** an `h8` model word, so "More precise prompt reading" is offered only on dense Qwen models.

## 2026-11-22: the server loads a model's option variant by name (QUEUE row 15, step 2)

- **A request can name a variant:** `"model": "qwen3.5-4b-mtp-fastdraft"` loads the 4B with MTP drafts from the common
  tokens. The variants are the ones `--list-models` gives under each entry: `-precise`, `-full` / `-sparse`,
  `-fastdraft`, `-precise-prompt`. Each now has its own context there (`ctx`). `/v1/models` lists a loaded variant
  first, and naming the plain entry again loads it without the option.
- **One server holds a model and its variant one after the other:** the four options behind the variants (attention,
  MTP draft vocabulary, the second prompt pass, Flash Next's precise mode) are now set per engine. Their environment
  variables (`ARC_QSA`, `ARC_MTP_VOCAB`, `ARC_H8_Q2`, `ARC_FN_PRECISE`) still work as before.
- **Checked:** with each environment variable, the logits are byte for byte the same as release .22.03's (the 4B, the
  4B with `--mtp` and `ARC_MTP_VOCAB`, the 27B with `ARC_H8_Q2`, the QSA 27B with `ARC_QSA=1`, Flash Next with
  `ARC_FN_PRECISE=1`). Through the server, the 4B and its `-fastdraft` variant gave the same text.
- Not yet: the launchers' redesign that shows these as switches of one model (step 3), and Pi's `/model` list
  (step 4).

## 2026-11-22: the option catalog for the new launchers (QUEUE row 15, step 1)

- **`scripts/options.tsv` has four new columns,** the data the redesigned launchers will be built on:
  - `tip`: two or three plain sentences for a tooltip;
  - `relates`: what an option needs, goes with, can't be combined with, or replaces (`needs:` / `has:` / `not:` /
    `or:`), for example Copy drafting needs `--mtp`;
  - `applies`: the models (dense, MoE, QSA, Flash Next, MTP) and PCs an option fits;
  - `variant`: how it shows in the model list, for example `-precise` for Flash Next's precise mode, `-sparse` /
    `-full` for the attention, `-fastdraft` for MTP drafts from the common tokens.
- **`serverz --list-models`:** each entry now has `opts`, its model words, and `variants`, the options that fit it
  under their own ids (`qwen3.8-27b-mtp-fastdraft`). They sit inside the entry, so Pi's model list and the launchers
  are unchanged. The server can't load a variant by name yet; that's the next step.
- **`tests/test_launcher_options.ps1`** checks the catalog: every tip, every word, and the relations both ways.
- **`docs/options.md`** says what each option works with and how it shows in the model list.

## 2026-11-22: `bench/stray_words.ps1` counts Simplified Chinese characters in Japanese answers

- **A new count, `simp`:** Simplified Chinese characters that Japanese text can't hold. These are the characters not in
  code page 932 (Shift-JIS) that are on `bench/simplified_han.txt`, the code points of manoreken2's list from #4.
  Characters Japanese shares with Chinese are in CP932, so they never count.
- **`outside CP932`, apart:** other Han characters outside CP932. These are mostly rare characters Japanese and Chinese share,
  such as the surname U+90A2, which Japanese fonts show (JIS X 0213). An earlier form of this count called them
  Simplified.
- **Answer and thinking apart:** when a file has "=== thinking" and "=== answer" lines, `simp` and `rare` count the
  answer, and `simp_think` the thinking. Checked in Windows PowerShell 5.1 and PowerShell 7.
- **From #4:** manoreken2's Flash Next answers had them mainly when sampling (min_p), and in the thinking part. So it's
  the model's habit at temperature, not the engine's precision. An opt-in ban for Japanese answers is a QUEUE idea for
  the user to decide.

## 2026-11-22: the B60 on compute runtime 26.40 keeps its 64 x 32 tile, with the lean loop

- **On Linux with compute runtime 26.40 or newer, the B60's die keeps its own 64 x 32 prompt tile and adds the lean
  loop** (`ARC_GEMM_XW_PFL=1`). Since .22.09 it had taken the general tile there.
- **Two B60s on 26.40.40196, the 27B's 4K prompt:**
  - skipzx-lab (#57): 1,984.6-1,991.8 tok/s against 1,946.3-1,949.4 for .22.09's form, +2.2 % in every pair;
  - MaineTim (#19): 1,984.5 / 1,984.6.
  - That's +3.5 % over the general tile without the lean loop, and +14.5 % over 64 x 32 without it.
- **The results are the same bit for bit.**
- **Below 26.40, and on Windows, nothing changes:** 64 x 32 without the lean loop.

## 2026-11-22: the lean prompt loop on a B60 with compute runtime 26.40

- **On Linux with compute runtime 26.40 or newer, the B60's die now runs the lean prompt loop** (`ARC_GEMM_XW_PFL=1`)
  with the general tile it takes there. Two B60s on 26.40.40196, the 27B's 4K prompt: 1,921.5 -> 1,943.3 tok/s
  (MaineTim, #19) and 1,917-1,925 -> 1,947-1,949 in four pairs (skipzx-lab, #57).
- **The results are the same bit for bit:** the same prefetches, and both cards' logits gave the same hash.
- **Below 26.40, and on Windows, nothing changes:** the B60's own 64 x 32 tile, without the lean loop. There the lean
  loop was 6.6 % slower.
- **Next, maybe:** on 26.40, the 64 x 32 tile with the lean loop read 1,984.5 on one card, another 2 % up. A second
  card is asked before it becomes the default.
- The B60 on Linux now says which compute runtime it read and which tile it took. Compute runtime 26.40 measured on a
  B60 and an A770 is in docs/before-after.md.

## 2026-11-22: the B60's own prompt tile only below compute runtime 26.40

- **The problem (MaineTim, #19):** a B60 on Linux with compute runtime 26.40.40196 ran the B60's 64 x 32 prompt tile
  10 % slower than the general form: the 27B's 4K prompt at 1,733 against 1,922 tok/s. Every prompt GEMM was
  16-19 % slower, while decoding the weights took the same time.
- **What it isn't:** the weights kept resident are the same as on skipzx-lab's B60, and XMX runs at 100 % of paper.
  skipzx-lab's B60, on 26.05.37020, is 4.3 % faster with 64 x 32. So the likely cause is the newer driver's compiler.
- **Now:** on Linux, from compute runtime 26.40, the B60's die takes the general prompt tile. The log says so. Older
  runtimes and Windows keep 64 x 32. Switches set by hand still win. The results are the same bit for bit either way.
- **Measured on real cards** (rows in docs/before-after.md):
  - the layer split over two drivers (a B60 and an A770, #57): it runs, and its top-10 is the B60's;
  - `--ctx auto` with `--mtp` on an A770 (#45): 40,960 tokens of context instead of 8,192;
  - `gpu_bench --gemv-layout --rows` on a B60: short launches cost only 2-19 %.
- **`xw_peak --all` names the forms that spill or don't build**, each with its spill size, after stage 0's count. A
  newer compiler that spills a form an older one did not now shows which (#19).

## 2026-11-22: `ARC_GV_SGNPOP=1`, the GEMV's signs computed instead of looked up (opt-in; skipzx-lab's PR #79)

- **What it does:** IQ3_XXS, IQ2_XXS and IQ2_XS store each group of 8 weights' signs as a 7-bit index into a table
  (`ksigns_iq2xs`). That table is just the index with its parity added as bit 7, for all 128 entries. So the
  one-token GEMVs (`gemv_v`, and `gemv_mt_v` for 2-8 tokens) can work the signs out with a popcount instead of
  reading the table. That saves 4 random local-memory reads per 32 weights. IQ2_S has its own sign bytes and is
  unchanged.
- **The results are the same bit for bit.** On the laptop: the 27B, the 27B with `--mtp` and the 4B gave the same
  logits with it on and off. Skipzx-lab's B60 gave the same hash both ways.
- **Speed, on a Pro B60** (skipzx-lab, #57, the 27B): generation 24.09 -> 24.49 tok/s (+1.6 %), four alternated
  pairs. IQ3_XXS is the 27B's main gate / up type and its slowest GEMV there.
- **Off by default** until the B65 and B70 measure it.
- `bench/gemv_bench`: `GB_TYPE=<ggml type number>` times only that type's layers, for models that mix types.

## 2026-11-22: a layer split over GPUs on two Level Zero drivers

- **The bug (skipzx-lab, #57):** on Linux, a B60 and an A770 can show up on two Level Zero drivers, one per kind.
  `--gpus 2 --split layer` only looked at GPU 0's driver, so it said "the driver has 1".
- **Now:** a layer split looks at the GPUs of every driver, GPU 0's driver first. A GPU on another driver gets that
  driver's own context, and its memory, kernels, command lists and events are made there. The hand-off between stages
  already goes through host memory, so nothing crosses contexts. The log says "GPU 1 is on another Level Zero driver
  than GPU 0: its own context".
- **Batching on such a GPU:** off by default (`ARC_BATCH`) unless the Level Zero loader exports the list-append call.
  Otherwise its address would come from GPU 0's driver.
- **The tensor split stays on GPU 0's driver:** its shards share one context's memory and events.
- **The expert cache and its RAM tier** (streamed MoE models) keep the context of the GPU they were made for, and free
  their memory there. MoE models don't run on a layer split yet, so this prepares for that.
- **`gpu_bench --gemv-layout --rows N`:** one matrix of N rows per launch, the launches back to back over the buffer,
  as a token's GEMVs run. On the B60 (#57) the layout made no difference over one big launch (448-453 GB/s either way,
  452.8 dense), so no re-layout of the weights. `--rows` tests the next idea: short launches.
- **Checked on the laptop (one driver):** one GPU, and the simulated layer split over 2 and 3 GPUs, are byte for byte
  as before. The simulated tensor split is byte for byte .22.03's. Two drivers can't be tested here: skipzx-lab asked.
- Also: `f33_sweep.ps1` does an untimed run before its first timed one (#78). Flash Next's full attention measured on a
  B60 is in docs/before-after.md.

## 2026-11-22: `--ctx auto` with `--mtp` trades the prompt chunk for context

- **The problem (skipzx-lab, #45):** on a 16 GB card, the MTP head and the default 4,096-token prompt chunk's buffers
  left little room. The 27B with `serverz --mtp` on an A770 got 8,192 tokens of context from `--ctx auto`, where plain
  got 28,672.
- **Now:** with `--mtp`, `--ctx auto` and no `--chunk`, when the context would be under 32,768 tokens (or nothing
  fits), the server tries prompt chunks of 2,048 and then 1,024 tokens, and keeps the one with the most context. The
  log says so: "--ctx auto: with --mtp, prompt chunks of 1024 tokens instead of the default, for 40960 tokens of
  context instead of 12288". The model list (`--list-models`) counts the same way.
- **Measured on the laptop:**
  - the 27B with `ARC_GPU_MEM_GB=15`: 12,288 -> 40,960 tokens;
  - with `=14`: refused -> 12,288 tokens;
  - the logits at chunks 4,096, 2,048 and 1,024 are the same bit for bit (a 6,359-token prompt and 32 tokens);
  - the prompt's time was 4 % longer at 1,024 (57.0 -> 59.5 s).
- **`--chunk N`** keeps the chunk you give.
- **New test switch `ARC_GPU_MEM_GB=N`:** the fit checks count at most N GiB of GPU memory, as on a smaller card.

## 2026-11-22: `gpu_bench --gemv-layout`, the one-token GEMV's reads in two layouts

- **Why:** on a B60 and a Pro B65, more reads in flight (`ARC_GEMV_DEEP`) did not speed up the GEMV. On the B65, the
  GEMV's reads alone, with no math (`ARC_GV_PROBE=1`), stop at ~42 % of what gpu_bench reads densely.
- **One idea:** each sub-group walks its own rows one window at a time, so at any moment the grid reads a small part
  of every row. The memory may not like that pattern.
- **The test:** `bin\gpu_bench.exe --gemv-layout` reads a 1 GiB buffer the way the GEMV does, without its math:
  - its rows one after the other (today's layout);
  - a sub-group's rows interleaved window by window, so each step reads one contiguous run;
  - windows of 64-512 bytes, 1 to 8 rows a sub-group (`--row-bytes`, default 2048).
- **What it decides:** if the interleaved layout reads much faster on discrete cards, the next step is to re-lay out
  the weights at load for the one-token GEMV (bit for bit). If not, the idea is ruled out.
- **On the laptop's iGPU:** all forms read ~75 GB/s, the memory's limit. Discrete cards are asked.
- `ARC_GEMV_DEEP` on the B60 and B65, and `ARC_GEMM_XW_PFL=2` on the B60: rows in docs/before-after.md as measured.
  No default changed.

## 2026-11-22: DeepSeek-V4.1's prompts layer by layer (`ARC_DS_LM`, opt-in)

- **`ARC_DS_LM=1`:** a DeepSeek-V4.1 prompt longer than a chunk goes layer by layer, in segments of 4,096 tokens.
  `ARC_DS_LM=N` sets N tokens instead. Each matrix and each streamed expert is then read once per segment, not once
  per 1,024-token chunk. This is the last part of QUEUE's K1: other models already worked this way.
- **The logits are the same bit for bit.** Checked on the tiny DeepSeek model (1,500 tokens in 256-token chunks, at 1,
  2 and 3 chunks a segment), and under `ARC_TP_SIM=1 --gpus 2`. With its per-chunk buffers switched off, the logits
  change, so the path really runs.
- **Why it is opt-in:** about 400 MB of VRAM on the real model, for the segment's residual streams (4 streams of 5,120 floats a row, 4,096 + 1,024 rows). That memory is
  taken from the expert cache. `--ctx auto` counts it.
- **Not measured yet:** speed pairs are asked of the DeepSeek owners.

## 2026-11-22: a layer split over unlike cards (`--split layer` with, e.g., a B60 and an A770)

- **`--gpus N --split layer` takes GPUs of different kinds now** (QUEUE P0). Each GPU's stage compiles its kernels for
  its own GPU and reads its own GPU's features: 8- or 16-lane, XMX, 2D loads. Before, every engine in a process
  compiled through GPU 0's compiler, so a split was refused unless all its GPUs were of one kind. The order is GPU
  0's kind first, then other discrete GPUs, then integrated ones.
- **The tensor split stays one kind:** its shards share GPU 0's kernels. Its error now says when `--split layer` could
  use the other GPUs.
- **Accuracy on unlike cards** is a KL check, not bit for bit: each card runs its own kernel forms. On one kind it is
  bit for bit as before (`ARC_TP_SIM`: 2 and 3 stages byte for byte one GPU's).
- Also P0: `ARC_GEMM_XW_WGX`'s default per engine (from its GPU), not once a process.
- Not measured on real unlike cards yet: skipzx-lab's B60 + A770 asked.

## 2026-11-22: the B390's 2D GEMM default is Linux only for now

- **Under Windows, a B390 goes back to the plain prompt GEMM form.** gee456's full sweep on his B390 under Windows
  measured the 2D form 12.8 % slower at 4K (631.0 -> 550.2 tok/s, #49), where n005's under Linux was 16-18 % faster
  (#74). His machine has slower SO-DIMM memory, so either the driver or the memory makes the difference. Pairs from
  two Windows B390s are asked (#1, #75). Linux keeps the 2D form. `ARC_GEMM_XW_2D=1` turns it on anywhere.

## 2026-11-22: more weight reads in flight for generation (opt-in `ARC_GEMV_DEEP=D`)

- **`ARC_GEMV_DEEP=D`** (2-16): the one-token GEMV keeps D windows of weights in flight instead of one. A Pro B65's
  generation reads its weights at about 42 % of its bandwidth even with the decode skipped (#47). The likely limit is
  how little each sub-group has in flight: about 220 bytes, against the 2 KB that reaches the card's full bandwidth in
  `gpu_bench`. The same bytes and the same arithmetic in the same order, so bit-identical (the laptop's 4B and 27B
  byte for byte at D = 2 / 4 / 8). `ARC_GV_PROBE=1` works with it, to measure the reads' ceiling per D.
- **Registers** (Intel's offline compiler): no spills on B-series at D up to 8, with 1 or 4 rows a sub-group. The
  A770 spills from D = 4 with 4 rows, so D = 2 there.
- **Off everywhere until a card measures it.** On the laptop's iGPU, whose reads already sit near its bandwidth, it
  is slower, as was the one-window read-ahead it extends. `bench/gpu_sweep` phase G tries D = 2 / 4 / 8.

## 2026-11-22: Panther Lake's 2D GEMM, the B65's lean loop, a second lean form, and KL checks for contributors

- **Flash Next can read with full attention: `ARC_QSA=0`** (the user: "set QSA as the default for QFN, meanwhile add
  full attention as option"). Its trained sparse attention stays the default.
  - The switch means the same on both QSA models: `ARC_QSA=1` sparse, `ARC_QSA=0` full, unset each model's own
    default. That's full attention for the QSA 27B and sparse for Flash Next. The start says which one runs.
  - **Accuracy** over the last 256 of 3,584 tokens, past the 2,048 keys sparse attention selects from: full attention
    against its dense f32 reference KL 0.00855, against the sparse default's own 0.00914. The two forms are about
    0.011 apart. With precise mode: 0.00471 full, 0.00599 sparse.
  - The sparse default is byte for byte .21.21's (3,584 tokens, and with DFlash2 drafting).
  - Its speed on long prompts is for the cards to measure.

- **The Arc B390 (Panther Lake) reads its prompt GEMMs in 2D blocks by default:** the 27B's 4K prompt 428.8 /
  417.2 -> 504.2 / 485.0 tok/s, the same logits (n005, #74, Linux). The engine tells Panther Lake's Xe3 iGPU apart by
  its device ID (0xB080-0xB0BF). Lunar Lake's 140V keeps the plain form, which was faster there. Each GPU's form is
  still checked bit for bit at start. `ARC_GEMM_XW_2D=0` turns it off.
- **The Pro B65 runs the lean prompt GEMM loop by default** (`ARC_GEMM_XW_PFL`): the 27B's 4K prompt 1,776-1,825 ->
  1,859-1,917 tok/s in three pairs, bit-identical (teodortomas, #47). The rule is the B70's die with 1,280 threads or
  fewer. Not the B60, where the same loop was 6.6 % slower. A B70's pair is asked.
- **`ARC_GEMM_XW_PFL=2`** (opt-in, for the B60) keeps the lean loop's set-once addresses but tests the chunk index
  instead of clamping it. On the B60's 64 x 32 tile the clamp let the compiler move the next chunk's loads among this
  chunk's XMX steps, breaking their chain. It's the same prefetches, so the same results bit for bit. The start-up line
  names the form, and `bench/gpu_sweep` tries 0 / 1 / 2.
- **`bench/kl_options.ps1` / `.sh`:** one command builds the f32 reference on your CPU and prints a table: every
  option that applies to the model, against the reference, with the KL mean and max and the same top token. Those
  options are attention, more precise prompt reading, precise mode, and faster drafting's text check. It needs a
  few GB of RAM and CPU time (about 30 minutes for 480 tokens of the 27B on a laptop).

## 2026-11-21: the QSA 27B reads with full attention by default; sparse attention opt-in (`ARC_QSA=1`)

- **The QSA-trained 27B now uses full attention unless asked** (the user: "Actually I like full attention"). The start
  says `QSA indexer present, not used (full attention; ARC_QSA=1: sparse)`.
- **`ARC_QSA=1`** turns its trained indexer on, as release .21.19 had it by default. It's the option "Sparse attention
  for long prompts" in the launchers, `zero-server -Opt qsa` and Docker's `OPTIONS=qsa`.
  - Its KL against full attention is 0.0184 (64 keys), above the 0.015 rule; against its own sparse reference it's
    0.0014.
- `ARC_QSA_DENSE=1` still means full attention, and wins over `ARC_QSA=1`.
- The default's logits are byte for byte .21.19's `ARC_QSA_DENSE=1` run (F2763E4E..., 480 tokens + 8). Flash Next is
  unchanged: QSA is its own trained form.

## 2026-11-21: a leaner prompt GEMM loop for 16-lane GPUs (opt-in `ARC_GEMM_XW_PFL=1`)

- **`ARC_GEMM_XW_PFL=1`** issues the 16-lane prompt GEMM's prefetches without tests or address arithmetic inside the
  loop. These are B-series cards, the B390 and Lunar Lake. The chunk index is clamped instead of tested, the weights'
  addresses are set once before the loop, and each sub-group's token rows follow from its index. It's the same
  prefetches, so the results are the same bit for bit, and they're checked at start as every form is.
- **The loop for 128 XMX steps**, counted with Intel's offline compiler:

  | form | before | with `ARC_GEMM_XW_PFL=1` | branches |
  |---|---|---|---|
  | B70 / B65 default | 718 | 503 | 37 -> 1 |
  | B60 64 x 32 | 821 | 464 | 69 -> 1 |
  | B390 / Lunar Lake plain loads | 574 | 502 | 5 -> 1 |

- Its speed needs the cards: asked on the B60, B65 and B390 issues. It becomes a default where it's faster.
- `bench/gpu_sweep` phase P tries it.

## 2026-11-21: the QSA 27B reads with its trained indexer (sparse attention on the dense 27B)

- **The QSA-trained Qwen3.8 27B** (a GGUF of Unsloth's tensors plus a trained indexer on its 16 full-attention layers,
  e.g. `Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf`) now uses its indexer, as Flash Next uses its own. Each query attends
  to its top 2,048 keys, in blocks of 4, plus its own block. Until a prompt passes 2,048 tokens every block is chosen,
  so short work is the dense model's, byte for byte.
  - It differs from Flash Next's indexer in two ways, which come from the engine the model was made for: each raw
    key is RMS-normed before its block is pooled (`indexer.k_norm.pre_weight`), and a query always sees its own
    block.
  - Its partial blocks' keys live in the first DeltaNet layer's state. Snapshots, `--slots` and saved conversations
    carry them, and drafting rolls them back when drafts are rejected.
  - `ARC_QSA_DENSE=1` reads the file as a dense model. The indexer is off, with a line saying so, under `--attn-f32`
    and on a layer split.
- **Accuracy**, against its own f32 reference (`tools/ref_forward` now selects as the engine does), on 480 tokens with
  the selection cut to 64 keys, so most positions were sparse: KL 0.00140 (max 0.0376), the same top token at 475 of
  480 positions. Read dense on both sides: 0.00079. QSA against the dense reference: 0.0184, so the selection really
  changes the logits, and the engine selects as the reference does.
- **Drafting:** the same text with `--mtp` as without it (6.97 against 3.46 tok/s on the laptop).
- **Flash Next is unchanged:** byte for byte release .21.18's logits and text, with DFlash2 drafting and its roll-backs
  too. Its drafts' roll-back had lost two kernel arguments while this was built; that was caught before any release.
- `ARC_QSA_TOPK` (a test switch) is taken only as a positive multiple of the block size, and a top-K of 0 is refused.
- Not measured yet: the speed of long prompts. Their attention runs `attn_q8` with the block masks; the flash attention
  form with the QSA mask is the next step (QUEUE LC2).

## 2026-11-21: the Pro B65's generation defaults (+4.8 % plain, +11 % with drafting)

- **Cards with 1,280 GPU threads or fewer** (the B60's die and the Pro B65) now pick the one-token GEMVs' rows by
  type, and draft 4 tokens a step instead of 3. A B65's 27B: generation 24.21 -> 25.36 tok/s, drafting on a code
  question 41.6 -> 46.2 tok/s, with the same logits and the same text (teodortomas, #47, the full sweep).
- These two follow the thread count, as both depend on how many threads fill the GPU. The B65 is the B70's die with
  the B60's 160 EUs, and it measured them as the B60s did. The B60's prompt tile stays the B60's die only, by device
  ID: nobody has measured it on a B65 yet.
- The B70 (2,048 threads) keeps its defaults.

## 2026-11-21: model downloads resume correctly after a cut

- **A cut download could grow past its size and start over from nothing** (`scripts\hf-get.ps1`, the Linux
  launcher's downloads). A 16.67 GB file grew to 17.8 GB after a connection reset and was downloaded again in full.
  Two causes, both fixed:
  - curl's own `--retry` with `-C -` resumed from the offset it found at its start, so bytes were written twice. The
    scripts now make the tries themselves: up to 6, each resuming from the `.part` file's length measured just before.
  - Two downloads of the same file at once (two windows, or the launcher and a script) appended to one `.part`. Now a
    lock file (`<file>.part.lock`, `flock` on Linux) refuses the second one with a message.
- Checked with a forced cut: curl killed mid-file at a limited rate. The same run resumed, the file's SHA-256 matched,
  and a second run started at the same time was refused. Checked in Windows PowerShell 5.1, PowerShell 7 and bash.

## 2026-11-21: the B60's own defaults (prompt +4-6 %, generation +2-3 %), and the sweep's verdict

- **A Pro B60, B580 or B50 (the B60's die) now has its own prompt GEMM tile:** 64 x 32 with 8 column sub-groups a
  work-group, prefetching 1 chunk ahead. A B60's 27B prompt: 512 / 4K / 32K tokens 1,109.9 / 1,872.5 / 1,619.3 ->
  1,171.8 / 1,954.2 / 1,680.0 tok/s, the same logits (skipzx-lab, #57).
- **Its generation** picks the one-token GEMVs' rows by type again, not by the GPU's thread count (the B70's rule):
  +3.5 % and +2.4 % on two B60s (23.29 -> 24.10, 23.36 -> 23.91 tok/s), the same logits (skipzx-lab #57, MaineTim
  #19).
- The B70, the B65 and every other GPU keep their defaults: the engine tells the B60's die apart by its PCI device
  ID (BMG-G21, 0xE200-0xE21F). Release .21.17 went by the thread count, which also caught a Pro B65 (the B70's die
  with 160 EUs); .21.18 corrects that.
- **`bench/gpu_sweep` phase X named the wrong winner:** a form had to beat the best one so far by 2 %, so a later,
  faster form was not named (on skipzx-lab's B60 it named x1 while x4 was faster at all three contexts). Now the bar
  is 2 % over the defaults, and the fastest form past it wins.
- **`--mtp` on a model file without the MTP block** now says so at load, instead of decoding plainly in silence.
  Unsloth's Qwen3.6-35B-A3B-UD-Q4_K_M.gguf has none; a B390 owner saw `--mtp` run at plain speed with no MTP line
  (#75).

## 2026-11-21: the layer split in the server (`serverz --gpus N --split layer`)

- **`serverz --gpus N --split layer`** (and `--tensor-split a,b,...`) serves a model split by layers, as runz runs
  it. The server's text chat works on it as on the tensor split: prompts, generation, `--slots` with their batched
  steps.
  - `--ctx auto` sizes every GPU's stage on that GPU and takes the smallest context that all of them fit.
  - The server drives the last stage, and each call that changes a conversation runs on the earlier stages first.
- **The GPUs' order changed, in runz too:** GPU 0 now holds the last layers and the head, and GPU 1 the first layers
  (the server's threads work on GPU 0). `--tensor-split` shares are in GPU order, so the first share is GPU 0's (the
  last layers).
- A split that fails to load (not a Qwen dense model, not enough memory) loads on one GPU instead, as the tensor split
  does. A GPU failing in the middle of a call leaves the split broken until the server restarts, and `/health` says so.
- The launchers, `zero-server -Opt split_layer` and Docker's `OPTIONS=split_layer` get it as the option "Multi-GPU by
  layers".
- The same answers as one GPU: under `ARC_TP_SIM`, the 4B's answers to two prompts were the same text for 2 and 3
  stages, one at a time and two at once (batched steps), and runz's logits stayed byte for byte one GPU's.
- The options catalog now marks a value the user gives in angle brackets (`budget`: `<GiB>`). A word there is the
  value that turns the option on (`split_layer`: `layer`). Before, any word read as "needs a value", so `-Opt
  split_layer` would have been refused.
- Not yet: saved prompts and sessions (off with either split), images, `--mtp`, MoE models.

## 2026-11-21: split a model over GPUs by layers (`--split layer`, runz, first form)

- **`runz --gpus N --split layer`** gives each GPU whole layers instead of a part of every layer. GPU 0 embeds the
  token and runs its layers, then hands its rows on to the next GPU; the last GPU runs the norm and the head. There
  are no sums after every layer.
  - It's for slow links, mixed cards, and models one card can't hold.
  - For a single request it isn't faster than one card: a token visits the GPUs in turn.
  - `--split tensor`, the split by matrices with sums per layer, stays the default and the fast form on matching,
    well-linked cards.
- `--tensor-split a,b,...` sets each GPU's share of the layers.
- The same logits bit for bit as one GPU: checked under `ARC_TP_SIM` byte for byte, with the 4B and the 27B, 2 and 3
  stages, short and long prompts, and both prompt paths.
- First form: runz only, Qwen's dense models, no `--mtp`. The hand-off goes through host memory. The server, MoE
  models, drafting and GPU-to-GPU copies are next.

## 2026-11-21: the full GEMM sweep for 16-lane GPUs (B-series, Lunar Lake, Panther Lake)

- **`xw_peak --all` now sweeps the 16-lane prompt GEMM too** (`gemm_xw`, which B-series cards, the 140V, the B390 and
  a Max run). It picks the GPU's own kernel, and `--lanes 16` asks for it.
  - The forms: tiles of 16 / 32 / 64 tokens by 16-128 columns, 1 / 2 / 4 / 8 column sub-groups, with and without the
    lock.
  - Where the GPU has 2D block loads, each 2D form too: the loads only, the loads and C, and the loads and C rounded
    apart.
  - Every form is checked bit for bit against the plain kernel, in the same stages as the 8-lane sweep.
- `bench/gpu_sweep` phase X runs it on 16-lane cards, where it was skipped; its winners go into the model as the
  engine's own switches.
- Checked on the laptop with the DPAS emulated: all 44 forms that build without a spill gave the plain kernel's
  results bit for bit (gate, up + SwiGLU, a split-K down). The 8-lane sweep is unchanged. Speed needs a 16-lane card.

## 2026-11-21: the context a "does not fit" warning suggests now fits the first time

- **Fix (issue #45):** following the warning's `--ctx N fits` on a 16 GB A770 took three steps with `--mtp` (92,752 ->
  73,728 -> 56,320 -> 53,248) and two without.
  - On a discrete card, a context too big for the card makes the engine keep some of the weights in host memory
    (read over PCIe), so the GPU's total falls by much less than the context does.
  - The suggestion now counts those weights too: it's the largest context with every weight on the GPU, where
    nothing goes to host memory. The warning also says how much of the weights is in host memory.
  - runz and the server alike. Unchanged where no weights are in host memory (the laptop: the same 55,296).
- `ARC_FIT_PARTS=1` (runz): the memory count the check reads, by part.

## 2026-11-21: faster drafting for English and code (opt-in)

- **`ARC_MTP_VOCAB=32768`** (catalog option `mtp_vocab`): with `--mtp`, each drafted token reads only the 32,768 most
  common tokens' rows of the output head instead of all 248,320. The model still checks every draft against the full
  vocabulary, so the text is exactly the plain run's. A token outside the list is just never drafted. The idea is
  from FR-Spec (Zhao et al., ACL 2025); no code is taken.
  - On the laptop: the 4B on a coding prompt 36-37 -> 44-46 tok/s (+21-23 %), the 27B 10.9 -> 12.6 (+15 %),
    Indonesian +5 %.
  - **Chinese drafts less well: 31.6 -> 26.7 tok/s.** That's why it stays off by default.
  - It needs 69 MB more GPU memory on the 4B, more for a wider model.
- The token list (`scripts/draft-vocab/vocab-248320.txt`, for Qwen3.5 / 3.6 / 3.8) is ranked over this repository's
  files and the model's own answers in Indonesian, Chinese and Spanish. `tools/make_draft_vocab.ps1` makes it again.
- `bench/gpu_sweep.ps1` (Windows) lost its G, P, C and M tables and then stopped at phase K with "The specified
  wildcard character pattern is not valid" (manoreken2's B60, #4): the functions' printed tables went into the
  variables that were meant to hold their results. Fixed; the bash sweep was right.

## 2026-11-21: H8 in two passes, for exact prompts (opt-in)

- **`ARC_H8_Q2=1`** (catalog option `h8_q2`; `zero-server -Opt h8_q2`, `./zero-launcher.sh --opt h8_q2`): H8 reads
  a prompt in two int8 passes instead of one. The first pass's rounding error is quantized and multiplied through
  the same weights, then added.
  - H8's own rounding doubled the KL against f32 on every GPU where it runs. With the second pass it's back at the
    plain path's level: the laptop's 27B over 480 tokens, KL 0.00112 -> 0.00061 (plain 0.00056), and the same top
    token as f32 at 474 of 480 positions instead of 467.
  - The cost: the H8 GEMMs take about twice as long. On the laptop, whose GEMMs are most of the prompt, the 4K prompt
    goes from 115-120 to 62.5 tok/s. It also needs a second activation buffer as large as the first.
  - It's for work that needs the exact answer; the default stays as it was, byte for byte.

## 2026-11-21: after an update into a new folder, the launcher offers to point the shortcut and PATH there

- When inferzero is unpacked into a new folder, the desktop shortcut and the PATH entry (for `zero-server` in a
  terminal) still opened the old folder. Now the Windows launcher notices this when its window opens, and asks once
  whether to point them to the folder it runs from. A "No" is remembered for that folder.
- The launcher review's other high findings were checked against the code: the window fits the screen's work area,
  the labels are plain words, the network option warns and shows the LAN address, serverz's default port is 8090,
  `serverz --help` is short (with `--help all`), and zero-server lists every model. Still open: downloads in the
  main window instead of a dialog.

## 2026-11-21: the speed and accuracy options in Docker

- **`OPTIONS` in `docker/compose.yaml` and `docker/kubernetes.yaml`** chooses the options of `docs/options.md` for the
  container. It's a comma or space list: `copy_draft` turns one on, `xcpu=off` turns one off, `budget=12` gives one a
  value. Exactly these apply at each start, starting from the defaults; nothing is kept in the data volume, so an
  option removed from the list is off again at the next start.
- The entrypoint passes them to the launcher's new `--no-saved-options` (only the options given, nothing saved), and
  serverz's log names them.

## 2026-11-21: the server's log names the options in effect

- At start, serverz writes one line naming the speed and accuracy options in effect, by their titles:
  `options: CPU experts: off; Resident weights (3); Copy drafting; Kernels sent in lists`, or `none (the defaults)`.
  - It names any option set, however it was chosen: either launcher, `zero-server -Opt`, Docker, or by hand.
  - The catalog (`scripts/options.tsv`) is read from the package.
  - A value the catalog doesn't name shows as `(NAME=value)`.

## 2026-11-21: the speed and accuracy options in the Linux launcher

- **`zero-launcher.sh` has the options** (those in `scripts/options.tsv`, as on Windows):
  - `--options` lists each one: what it's set to now, its default, what it does, the PCs it's for, and its cost.
  - `--opt <id>` turns one on (`--opt budget=12` for one that takes a value), `--no-opt <id>` off, and
    `--default-opt <id>` back to the default. Each takes a comma list.
  - `o` in the menu changes them one by one.
- **The same choices file as zero-server on Windows** (`~/.inferzero/options.json`), kept for later starts. The
  launcher puts each choice into serverz's environment or onto its command line, says them in words at start, and
  `--install-service` writes them into the systemd unit.
- Bash and the system's tools only, no jq or Python. `tests/test_launcher_options.sh` (21 cases) runs in CI. Both
  PowerShells read the file the launcher writes.

## 2026-11-21: the A770's leaner prompt GEMM loop, on by default

- **`ARC_GEMM_XW_PTR` is on by default on Alchemist cards** (A770, A750, A580; `=0` turns it off). It was opt-in in
  2026.11.21.07.
  - skipzx-lab's A770 (#45): the 27B's 4K prompt went 1,432 -> 1,528 tok/s (+6.7 %, the same in two rounds). The
    three FFN GEMMs are 7-14 % faster. xw_peak went from 45 % of the card's peak to 49 %.
  - The logits are the same bit for bit on the card.
- iGPUs (the 140T) keep it opt-in until measured.
- The same A770's driver has no `cl_intel_subgroup_buffer_prefetch`, so DeltaNet's L1 prefetch can't run on
  Alchemist. That isn't a build-guard bug.

## 2026-11-21: 4 drafts a step on Alchemist cards

- **Alchemist (A770, A750, A580) drafts 4 tokens a step by default with `--mtp`,** where it kept the 27B's 7.
  - skipzx-lab's A770 (#45), the 27B on a coding question: plain 22.02 tok/s, 7 drafts 40.75, **4 drafts 46.08
    (+13 %)**. 2 to 6 drafts: 42.06 / 45.56 / 46.08 / 45.11 / 43.74.
  - Every count gave the plain run's text.
  - The A770's verify pass costs more than a B-series card's (84 ms against a B60's 54), so later drafts pay less
    there.
- B-series cards keep 3, and iGPUs keep their counts. `--mtp-drafts N` still overrides.

## 2026-11-21: a context too big for the GPU is reported the same way with and without drafting, by runz and the server

- **The server checked nothing when `--ctx` was given by hand** (issue #45): a context past the GPU's share paged
  without a word. skipzx-lab's 16 GB A770 ran the 27B at 92K with `--mtp` at 11 tok/s. Now it warns, as runz does:
  how much it needs, the share, and the largest `--ctx` that fits. The context stays the one asked for. `--ctx auto`
  already counted drafting and is unchanged.
- **Both programs name the context that fits, counted the same way for every mode:**
  - everything the engine holds but the context, plus the context's own bytes at that length;
  - with `--mtp`, the MTP block, its KV rows and the draft buffers are in that count, so drafting gets a smaller
    context than plain, never a pass.
  - On the laptop: the 27B at 230K, plain "--ctx 219136 fits" (19.89 GiB, no warning; 1,024 more warns), with
    `--mtp` 182,272.
  - On an A770's share (15.11 GiB, imitated with `ARC_DRIVER_RESERVE_GB`), `--chunk 1024`: plain fits to 78,848,
    `--mtp` to 55,296, so `--mtp` at 64K pages as well.

## 2026-11-21: a leaner loop for the A770's prompt GEMM (opt-in)

- `ARC_GEMM_XW_PTR=1` (Alchemist's big tile): the copy of each chunk into local memory has its addresses set once
  before the loop, and each step adds a constant. Before, every unit rebuilt a 64-bit address from the chunk index
  and tested whether it was real, inside a branch.
  - The kernel-loop audit had found the GEMM's inner loop bound by issuing its own instructions: 410 for 33 DPAS on
    an A770 (12.4 each), which caps it near 65 % of the card's peak. With the switch: 184 (5.6 each), no spill.
  - The same bytes to the same places: the same results bit for bit. xw_peak compares it with the default, and the
    27B's logits through the engine are byte for byte the same (the laptop, DPAS emulated).
  - Its speed on an A770 is not measured yet: asked on #45. If it wins there, it becomes Alchemist's default.
  - The start-up line says when it's on.

## 2026-11-21: batching on one Alchemist card under Linux, as the last release meant

- **Fix (issue #72):** release 2026.11.21.05 meant to send an Alchemist card's kernels in recorded lists under Linux
  too (`ARC_BATCH=64` by default), but on one GPU it didn't: GPU 0's default was still set only under Windows, so
  only a split model's other GPUs got it.
  - hakangit's A750 (i915) on .21.05 with no variable: MTP 68.2 tok/s (4B) / 55.3 (9B), the same as `ARC_BATCH=0`.
    With `ARC_BATCH=64`: 88.4 / 68.5, which is now the default. 128 gives the same (88.2 / 68.4).
  - Every drafting run gave the plain run's tokens. Windows is unchanged: the same line, now on both.

## 2026-11-21: the kernel loops counted for any GPU

- `tools\kernel_isa.ps1` compiles for any Intel GPU now (`-Device dg2-g10`, `bmg-g31`, `ptl-h` ...; `mtl` as
  before). It also counts DPAS, local-memory and 2D block messages, and with `-Loops` each loop's body, biggest first,
  with its instructions per DPAS or DP4a.
- What it found (docs/xe2-tuning.md section 16, the kernel-loop audit's step L2):
  - **The A770's prompt GEMM is bound by issuing its own loop:** 410 instructions for 33 DPAS (12.4 each), which caps
    it near 65 % of peak, as hansong80's `xw_peak --probe` measured. Each global load recomputes its 64-bit address,
    about 20 scalar instructions. A leaner loop is the next opt-in form (QUEUE).
  - **The B390's GEMM loop uses plain loads:** 1,323 instructions for 128 DPAS, against 317 with the 2D block loads,
    which are on by default only on discrete cards. Asked on #1 and #74 to measure them (`ARC_GEMM_XW_2D=1`).
  - gdn_recur's L1 prefetch is absent from the A770's offline build: its guard needs an extension that ocloc doesn't
    define for dg2. To check on a card.

## 2026-11-21: the chat template checks without Python; no .py left in the repository

- `tests\test_chat_golden.ps1` replaces `tests/test_chat_render.py` and `tests/test_chat_jinja.py`. It renders the
  same cases with `bin\chat_render.exe` and compares each rendering with a committed golden, byte for byte:
  - the native Qwen rendering, 7 cases with and without Qwen3.8's form (14);
  - minja on the three Gemma 4 templates in `tests\data`, 9 cases each (27).

  `tests\run_tests.ps1` runs it, so it no longer skips where Python or Jinja2 is missing.
- The goldens are what Jinja2 rendered, made without running Python: both .py checks passed on 2026-11-10, every case
  identical, and nothing they render has changed since. The templates, `src\json.h` and minja are untouched, and the
  two later changes to the renderer are a conversation that opens with a tool message (no case does) and an error
  message moved to the log. The test says how to update a golden after a change.
- Checked in Windows PowerShell 5.1 and 7: all 41 identical. A golden changed by one letter is reported, with the
  byte where it differs.
- With this, the repository holds no Python at all. The packages already held none.

## 2026-11-21: the tiny DeepSeek-V4.1 test model made in C++

- `tools\make_tiny_deepseek41.cpp` replaces `tools/make_tiny_deepseek41.py`. It writes the same keys, tensors,
  shapes and types, with the same options (`--seed --nu --heads --real --unsloth --q5_1-down`), and each encoder
  rounds as the .py's did. Build it with `.\build.ps1 tools\make_tiny_deepseek41.cpp`.
  - Its random numbers come from its own generator, not NumPy's, so a seed gives other weights than the .py's did.
  - Checked against `tools\ref_forward` (100 random tokens, mean over every position, prompt / token by token):
    - every expert used (`--nu 16`): KL 0.0027 / 0.0028 (the .py's model: 0.0032 / 0.0033);
    - Unsloth's types: 0.0044 / 0.0044 (0.0052 / 0.0052);
    - Q5_1 down experts: 0.0029 / 0.0029;
    - 4 of 16 experts: 0.055 / 0.054 (router near-ties flip experts, as before: 0.003-0.084).
  - `--real` (4.4 GB, experts made and written one at a time) loads and generates.
- `tools/gemma4v_ref.py` is removed: `tools\gemma4v_ref.cpp` already did all it did, and more (the 26B's
  encoder).

## 2026-11-21: the expert-cache simulators in C++

- `bench\cache_sim.cpp` replaces `zero/cache_sim.py` (routes recorded with `ARC_DUMP_ROUTES`), and
  `bench\xtrace_sim.cpp` replaces `bench/xtrace_sim.py` (traces recorded with `ARC_XTRACE`). Build them with
  `.\build.ps1 bench\cache_sim.cpp bench\xtrace_sim.cpp`; they also build with g++ on Linux.
  - The same policies, options and tables as the .py files. xtrace_sim breaks ties the same way. cache_sim's `lfu`
    now picks the smallest (layer, expert) among equally used victims; the .py took whichever its hash set listed
    first, so on ties its lfu rows could differ a little.
  - Checked on hand-made traces whose counts were worked out by hand: every policy of both tools gives the expected
    misses. Then on the laptop's Flash Next (256-token prompt, 48 tokens): no policy beats the engine's LRU (slru
    +0.3 to +5.1 %, fewest uses +0.1 to +5.5 %), and Belady's bound is -42.7 %, as the earlier study found.

## 2026-11-21: the prompt benchmark in PowerShell

- `bench\prompt_bench.ps1` replaces `bench/prompt_bench.py`: the same request (one landing-page task on every model,
  a fixed seed, reasoning off), the same saved answer and page, and the same summary record in
  `bench\results\landing\summary.jsonl`, which `bench\review_data.ps1` reads.
  - The .py could hang for good: the serverz that zero-server started in the background held its captured output
    open. The .ps1 waits for zero-server's own process and reads its output from files.
  - Checked in Windows PowerShell 5.1 and PowerShell 7 on the laptop's 4B (64 tokens): the same answer, tokens and
    draft counts in both.

## 2026-11-21: streamed MoE right on every GPU; Alchemist sends kernels in lists on Linux too

- **Fix (issue #74):** on a Panther Lake B390 under Linux, Flash Next generated broken text while its expert cache
  was cold: stray CJK characters, words cut in the middle (KL against f32 0.88 mean, 10 of 13 top tokens). It was
  the race of #56: a token's missed experts read their address row while the host was still writing it.
  - The fix of #56 (the row copied to the GPU first, `ARC_XSPLIT_TAB=1`) was the default only on Alchemist. It is
    the default on every GPU now. With it the reporter measured KL 0.0075 and 13 of 13 top tokens, the same as with
    no split at all.
  - The same results bit for bit where the race didn't strike (the laptop's Flash Next, 64 tokens after a 3,584-token
    prompt). It costs one more host wait per split layer: about 4 % of generation on the laptop, whose experts stream
    from its SSD.
- **Alchemist cards (A770, A750, A580) under Linux send a token's kernels in recorded lists**, as under Windows since
  2026-11-18.
  - An A750 with the i915 driver: the 4B's generation 46.0 -> 66.3 tok/s (128 per list: 66.6), with MTP 68.4 -> 88.5
    (hakangit, #72).
  - An A770 with the xe driver: no change either way (skipzx-lab, #45).
  - The same commands in the same order, so the same results. The one-row matrix-vector rule for unbatched Alchemist
    no longer applies there (the same sums, other rows a sub-group).
- `AGENTS.md`: no Python anywhere in the repository; every `.ps1` works in Windows PowerShell 5.1 and 7.

## 2026-11-21: every script reads text the same in Windows PowerShell 5.1 and PowerShell 7

- 5.1 read a UTF-8 file without a BOM as the ANSI code page; 7 reads it as UTF-8. So a non-ASCII character in a
  model path, a preset or a setting came out as 2-3 wrong characters under 5.1. The prompts `bench\gpu_sweep.ps1`
  and `bench\website_bench.ps1` build from README.md and USAGE.md came out differently too.
  - Every `Get-Content` of a text file now says `-Encoding UTF8` (59 lines in 13 scripts).
  - Those two benchmarks' prompts are now the same in both. Under 5.1 they differ from before, so a 5.1 run from
    before this is not comparable with one after it; 7's are unchanged.
- `tests\test_ps_compat.ps1` (in run_tests) parses every script with both, and refuses a `Get-Content` without
  `-Encoding`.

## 2026-11-21: the launcher's speed and accuracy options

- The Windows launcher's Server options card has a section "Speed and accuracy options": each option of the catalog
  with a default / on / off choice, what it does, whether its output stays the same, what it costs, and whether it is
  for this PC (one that is not is greyed, with the reason, not hidden).
- Start passes the options you changed to `zero-server`, which keeps them for later starts; `-DefaultOpt <id>`
  puts one back to its default.

## 2026-11-21: zero-server turns the speed and accuracy options on and off

- `zero-server start -Opt copy_draft` turns an option of the catalog on, `-NoOpt xcpu` off (an option that is on
  by default, off). `-Opt budget=12` gives one its value; several go with commas.
- The choices are kept for later starts (`%USERPROFILE%\.inferzero\options.json`); the command line, the dry run
  and the start lines say which are on. A change restarts a running server.
- `zero-server options` lists every option: its state, what it does, its cost, whether its output is the same or
  checked, and whether it is for this PC, from the PC's graphics.

## 2026-11-21: one list of the options you can turn on

- `scripts/options.tsv` lists the opt-in switches people may want, ten for now, each checked against the code:
  - what each does and its default;
  - which PCs it is for and what it costs;
  - whether the output stays the same;
  - what it measured, and on whose card.
- The launchers will read it for their options screens (next).
- `docs/options.md` is the same list for reading, made from that file (`powershell -File tools\gen_options_md.ps1`).

## 2026-11-21: expert files carry a checksum per layer

- A new expert file records each layer's checksum in its header, in room the layout already keeps (marked "SUMS"):
  the layers' bytes and offsets, and the header's version, are as before.
- **Nothing is rebuilt**, in either direction: existing expert files load as before (they just have no sums to
  check), and older releases load the new files as they are (the first form, a version 2 header, would have made them
  rebuild it; caught in review before a release).
- `ARC_EXPERTS_CHECK=1` reads a file with sums back at load and names the first layer that differs from what was
  written. `ARC_XBUILD_VERIFY=1` does the same right after a build.
- Tested on a small model:
  - an old file loaded unchanged, and an older release loaded a new file unchanged;
  - a new one has the same layer bytes;
  - a build resumed after a stop matches one built in one go;
  - a flipped byte is caught, with its layer named.
- The package check (S8) now reads both files through the guarded copy, and the stall watch covers it.

## 2026-11-21: a package's first part read in large pieces

- Making a package (`serverz --pack`) first writes every tensor but the experts. Those were written straight out of
  the mapped model file, so each page was read on its own as it was reached, which is slow on a USB disk and hung a
  drive that struggles with that pattern.
- Now each 64 MB piece is copied into a buffer while the next one is read ahead in large requests, and the copy has
  S4's protection (a page that can't be read is read again).
- The package is the same bit for bit: the test model's package and expert file byte-identical the old way, the new
  way, and with read faults forced. `ARC_XBUILD_PREFETCH=0`: as before.
- **A package is checked before it's used**: its GGUF is read back and compared with the source (its keys, its
  tensor list, every kept tensor's bytes). One that differs is never put in place. A write gone wrong on a bad drive
  then shows at once, not as a broken model later. `ARC_PACK_CHECK=0` skips it.

## 2026-11-21: less host work per generated token; an expert file's build survives a bad read

- **Each one-token matrix-vector product keeps its kernel** after its first launch. Before, every launch put together
  the kernel's name from ~6 strings and looked it up, ~330 times a token. On Windows those allocations share one
  lock, which a split model's GPU threads wait on. The rest of the fix for split generation (issue #4): the same
  kernels, logits byte-identical (the 4B, the 4B over 2 simulated GPUs, the 27B, Flash Next). No change on one GPU on
  the laptop.
- **A page of the model that can't be read while the expert file is written** (a drive error, a file changed under
  the build) ended the process before: Windows' in-page error, Linux's SIGBUS.
  - Now those bytes are read again with ordinary reads, up to 3 tries. If that fails, the build stops with the file
    and offset, and its finished layers are kept.
  - A SIGBUS anywhere else still reaches the crash log as before.
  - Tested: three copies made to fail on purpose, the expert file the same bit for bit; on Linux, a truncated
    mapping's pages come back as errors.

## 2026-11-21: a fix for slow generation over several GPUs (to be confirmed on 4 B60s)

- Generation split over several GPUs had become no faster than one card: the 27B over 4 Pro B60s took 48.8 ms a
  token (18.6 tok/s), against 18.4 ms in early November (issue #4).
- The likely cause: two checks added on the path of every matrix-vector product asked the GPU driver for its
  properties each time, ~660 driver calls a token on each GPU. They also read environment variables, which on Windows
  take a lock all threads share. A split model's GPUs, one thread each, then waited on each other inside the driver.
- These answers never change, so they are read once now: the GPU's kind and thread count, the GEMV's read-ahead
  choice, and five switches read per layer.
- The same results bit for bit (the 4B, the 4B over 2 simulated GPUs, the 27B). One GPU is not slower or faster on the
  laptop. The 4 B60s will show whether this was all of it.
- Expert files: a build kept after a stop (S2) now says its size and how to remove it, and the start-up names one
  left more than 7 days (`ARC_XTMP_DAYS`).

## 2026-11-21: an expert file's build goes on where it stopped

- Writing a MoE model's expert file (once per model: Flash Next 52 GB, tens of minutes) began again from zero after
  any stop. Now it goes on from the next layer, whether the stop was Ctrl+C, a stopped container, a power cut or a
  full disk.
  - After each layer the file is flushed to the drive, and a small `.tmp.done` file records where the next layer
    starts.
  - The next start takes it up only when that record and the `.tmp`'s header match this model's build exactly;
    anything else is removed and built from zero, as before.
- The finished file is the same bit for bit: a test model's expert file stopped after 2 of its 10 layers and finished
  at the next start, byte-identical to one built in one go.
- `ARC_XBUILD_RESUME=0` turns it off. (`ARC_XBUILD_TEST_STOP=N` stops a build after N layers, for tests.)

## 2026-11-21: a test for Flash Next's stray words: f16 keys alone, and a counter

- **`ARC_FN_KV16=1`** (a test switch): Flash Next's default mode with one part of precise mode, the attention's K / V
  cache in f16 and its scores in f32. Everything else stays as in the default mode (one pass, the same experts).
  It tests whether the int8 keys cause the stray words of other languages in Japanese answers (issue #4).
  - The laptop, a 3,584-token prose prompt, 128 tokens, against precise mode: KL 0.0045 mean / 0.0178 max over the
    first 24 tokens (the top token the same up to there), the default 0.0076 / 0.0211 over 17.
  - Generation 5.18 -> 4.69 tok/s on the laptop. Unset, nothing changes.
- **`bench\stray_words.ps1`** counts them in answer files, per answer and per 1,000 characters: characters of
  scripts Japanese doesn't use (Hangul, Hebrew, Cyrillic, Greek, Arabic, Thai, Devanagari), and Latin words of 4+
  letters inside Japanese sentences.

## 2026-11-21: copy drafting (opt-in): code edits and other repeated text up to 39 % faster, the same output

- **`--copy-draft`** (runz and serverz, with `--mtp`; or `ARC_COPY_DRAFT=1`): when the last 4-8 tokens appeared
  earlier in the conversation, the tokens that followed them there become the drafts. Otherwise the MTP block drafts
  as before.
- The model checks every draft as it checks MTP's, so the text stays the same as without it.
- A copied step skips the MTP block's own drafting, which is most of the gain where the answer repeats the context:
  - a code edit (give back a function with one change), 256 tokens: the 4B 42.0 -> 58.5 tok/s, the 27B 17.5 -> 22.1;
  - a summary, where little repeats: unchanged within the noise (the 4B 29.4 / 30.2, the 27B 9.7 / 9.3).
- `ARC_COPY_NGRAM` / `ARC_COPY_MIN` set the longest and shortest match (default 8 / 4). Shorter matches made the
  summary slower (2 tokens: 27 % of their drafts right).

## 2026-11-21: long MoE prompts decode each matrix once (Flash Next, the 35B)

- A prompt longer than a chunk goes through the model layer by layer. Each matrix is decoded into a staging slot
  once and used for every chunk.
- But the shared expert's gate / up / down, the router, DeltaNet's a / b and Flash Next's indexer all used one slot
  together. They took it from each other, so they were decoded again in every chunk: in Flash Next, ~242 decodes a
  chunk.
- Now each has a slot of its own. On the laptop, at 4 chunks of 512, the decodes fell from 1,124 to 692. On the
  laptop the prompt speed stays within its noise (decoding is a few % of its time); on a B70, decoding was 8-13 % of
  Flash Next's prompt time.
- The same results bit for bit (Flash Next, the 27B, the 4B). About 9 MB more VRAM on Flash Next; none on dense
  models.

## 2026-11-21: the whole sweep: every form of the 8-lane XMX GEMM, at every context, and it goes on after a stop

- **`bin\xw_peak.exe --all`** builds every form of the A-series / 140T prompt GEMM (`gemm_xw8`) with both operands
  packed, about 600: tiles, work-groups, the double buffer, the epilogue and local memory stages. It runs in stages:
  - stage 0 drops the forms that spill or do not build;
  - stage 1 times every survivor quickly on the 27B's six GEMM shapes, an untimed launch first;
  - stage 2 times the best 10 again and checks them bit for bit;
  - stage 3 tries the best 3 with the row order and the prefetch.
- It shows a progress bar with the time left. Each part can be chosen (`--family`, `--tm`, `--nc`, `--wg`, `--cps`,
  `--db`, `--epi2`, `--ms`, `--stages`, `--limit`, `--top`). `--env-out` writes each winner as the engine's switches.
- **`bench\gpu_sweep.ps1` / `.sh`, phase X** (on by default, 8-lane XMX GPUs only) runs it, then each winner in the
  model at each context with the logits compared.
- **`-Contexts`** (default `512,4096,32768,max`; max is the longest of 262K / 131K / 64K that runs) also sets phase
  C's lengths.
- **A stopped sweep goes on where it stopped** (each finished run saved under `%USERPROFILE%\.inferzero\gpu-sweep`;
  `-Fresh` starts again).
- **Engine, opt-in:**
  - `ARC_GEMM_XW_SLM_TILE` takes any TMxCOLS of 16 / 32 / 64. A shape over 64 KB of local memory is refused, and the
    default is used.
  - `ARC_GEMM_XW_DB=1` works on every tile.
  - The start-up line names the big tile in use.
- Unset, nothing changes. The new shapes give byte-identical logits (the laptop, the A770 preset emulated).

## 2026-11-21: Alchemist: switches for bigger work-groups through local memory, for a sweep

- The A770's big tile (32 x 32, 4 x 4 sub-groups through local memory) can now take other shapes, all opt-in, for a
  sweep on the cards:
  - `ARC_GEMM_XW_SLM_TILE=32x32 / 64x16 / 32x16` sets the sub-group tile;
  - `ARC_GEMM_XW_SLM_WG="X,Y"` sets column x token sub-groups, 2, 4 or 8 each, at most 32 (8 columns is new);
  - `ARC_GEMM_XW_SLM_CPS=1 / 2 / 4` sets how many 64-value chunks one barrier covers (`gemm_xw8 -DXS_CPS`).
- Each prompt GEMM takes the chosen shape where it divides the matrix and the tokens, and otherwise the fallback tiles
  as before. Unset, nothing changes.
- On DG2 at 256 registers (ocloc), these build without a spill: 32 x 32 at 4x4 / 4x8 / 8x4, 64 x 16 at 4x4 / 8x4 /
  8x2, and 32 x 16 at 8x4, with CPS 1. With CPS 2, only 32 x 16 8x4 (at 32 x 32 it spills 3.1-3.6 KB). xw_peak has a
  row for each.
- The same results bit for bit: xw_peak with the DPAS emulated, every row identical, and the laptop's 27B with the
  A770 preset emulated, logits byte-identical in four of the shapes.
- The XMX speed check's log line names the kernel it timed: a model in the 140T / Alchemist preset is not judged by it
  (issue #71).

## 2026-11-21: confirmed on cards: the A770's default, ARC_XCPU run to run, MTP's gain

- **The A770's new default** (b443eff), skipzx-lab at 150 W with no switches: the 27B 4K prompt 1,490.5 tok/s, 16K
  1,369.2; with `ARC_GEMM_XW_BIG=0` 1,326.0, so the big tile is +12.4 % on its own. The fallback tiles run at 128
  tokens and the big one at 512, as the log says.
- **ARC_XCPU** on a B60 (Flash Next, a ~4,200-token prompt then 128 tokens, each run from the same `.lru`): three
  runs byte-identical, the same 5,691 experts on the CPU each time, 26.6-27.1 tok/s.
- **MTP on a real prompt** (the 27B, a coding question in the chat template, 256 tokens): the A770 22.4 -> 48.6 tok/s
  (+117 %), the B60 23.3 -> 54.3 (+133 %). On the site and in the README.

## 2026-11-21: Q4_1, Q5_0 and Q8_1 models load (decoded on the CPU, kept as Q8_0)

- GGUFs whose weights are Q4_1, Q5_0 or Q8_1 now load. These types have no GPU kernel here yet, so their matrices are
  decoded on the CPU at load and kept as Q8_0, with one line in the log per type; before, loading stopped with
  "unsupported weight type". Q8_0 has finer steps than those types, so little is lost. The conversion runs 1,024
  rows at a time, never a whole matrix of floats in RAM (a vocab-sized output head would have been 5 GB; the
  Researcher's review).
- Checked on the laptop with Qwen3.5 4B, converted by llama.cpp's llama-quantize from its UD-Q4_K_XL:
  - each against its own f32 reference, all 480 positions (corrected 2026-11-21: the first figure, 0.00188, was one
    position): Q4_1 KL 0.00128 (max 0.0245), the same top token 473 / 480; Q5_0 0.00103 (max 0.0118), 472 / 480;
    so the conversion to Q8_0 costs almost nothing;
  - against the original UD-Q4_K_XL's reference: Q4_1 KL 0.042 and Q5_0 0.020, mostly llama-quantize re-quantizing
    an already 4-bit model;
  - a test of each decoder against the source tensor found and fixed a wrong sign in Q5_0's (correlation 0.9991
    after);
  - Q8_1 is converted per block too (Q8_0 takes its own scale), so it is close but not exact.
- Q8_K, TQ1_0 and TQ2_0 are known now, so a file holding them opens; a weight of theirs still stops with a message
  naming the type.
- The types that loaded before are unchanged: Qwen3.5 4B and the 27B give byte-identical logits before and after.

## 2026-11-21: bench/gpu_sweep waits for other GPU runs, and warms drafting with the question

- `gpu_sweep.ps1` / `.sh` wait at start, up to 30 minutes, while another runz, serverz or xw_peak is running. Two
  programs on one GPU made a whole phase's numbers wrong: on the laptop, MTP measured 2-2.5x slower than plain, when it
  is 80 % faster.
- The untimed warm-up of a drafting setting (`--mtp`, `--dflash`) now runs the question itself. `--bench-pp` decodes
  plain, so MTP's verification kernels were first built inside a timed run.

## 2026-11-21: Alchemist: the 27B's prompt +15.7 % (a 32 x 32 tile through local memory by default)

- **Measured** by skipzx-lab (an A770 held to 150 W, Linux, issue #45, main b9f011c, the 27B IQ3_S, a 45 s pause
  before each run). Every prompt GEMM at 32 x 32 with 4 column sub-groups, its operands through local memory with 4
  token sub-groups a work-group, and the epilogue a row at a time:
  - the 4K prompt 1,286.0 -> 1,488.4 tok/s (+15.7 %), 16K 1,191.6 -> 1,358.1 (+14.0 %);
  - the GEMMs 2,168 -> 1,690 ms, every one faster, the small ones too (ssm_out 164.2 -> 114.6, o 55.0 -> 38.3);
  - xw_peak 116.7 TOPS, 50 % of this card's measured 232, against 40 % before.
- **Now the default on Alchemist** (A770 / A750 / A580) wherever that tile fits: both operands packed, N a multiple
  of 128, and the tokens a multiple of 128. Elsewhere, short prompts for example, a GEMM keeps the per-shape tiles of
  before: 32 x 32 without local memory is far slower there (548.8 tok/s in the same round). It is decided per GEMM, so
  a split model's GPU decides for its own slice. The row-at-a-time epilogue (`ARC_GEMM_XW_EPI2`) is on by default on
  Alchemist for every tile (+2.8 % on its own). The same results bit for bit: the laptop's 27B with the A770 preset
  emulated, logits byte-identical at 1,024 tokens (the big tile) and at 600 (the fallback), and checked at start.
  `ARC_GEMM_XW_BIG=0` and `ARC_GEMM_XW_EPI2=0` turn them off. The Arc 140T keeps its preset until measured.

## 2026-11-21: expert-file and package builds stop when the source drive stops answering (S1); B3, B5

- **A stall watchdog (S1):** writing an expert file or a package reads a whole GGUF, and some drives hang under it (a
  D: drive did on 2026-11-19), which used to hang the build for good. Now:
  - when no data comes from the source for 60 s, the log names the drive and advises copying the model to an internal
    SSD;
  - the build stops at its next check with a clear error, removes its `.tmp`, and a server stays up;
  - only a read that never returns (3x the limit) ends the process, with exit code 4. The next start removes a
    leftover `.tmp`, as before.
  - Packages are written in 64 MB pieces, each counted as progress, so a slow USB disk is never taken for a hung one.
    `ARC_XBUILD_STALL_S=N` sets the limit; 0 waits forever. Checked by a forced stall (`ARC_XBUILD_STALL_TEST=1`): the
    error, then nothing left in the destination.
- **B3:** the 4 alignment bytes in each layer entry of the expert file's header are now written as zeros. Before, they
  were whatever the compiler left, so two builds could differ by them. Same size and layout: files already written
  read as before. Checked: packing Gemma 4 26B gave an expert file byte-identical (SHA-256) to the one already there.
- **B5:** a failed write of the expert folder's `source.txt` is now reported. Only the cleanup of orphaned folders
  reads it.
- B4 / S18, paths with any characters and longer than 260 on Windows, were already done: every exe embeds a UTF-8
  code page and long-path manifest (e82fa74).
- The start-up GEMM self-check (W3) now runs once per engine, not once per process, so each GPU of a split over unlike
  cards is checked (the Researcher's review).

## 2026-11-21: each encoder says what its GEMMs run on

- The first time an image or audio encoder runs, the log says what its matrix products run on, for example `the vision
  encoder (Qwen3-VL): int8 GEMMs, two passes, on the prompt GEMM (XMX)`, or `(DP4a)`, or `f16 GEMMs (vit_gemm_f16, no
  XMX)`. That covers the Qwen3-VL and Gemma 4 vision encoders, the Qwen3 and Gemma 4 audio encoders, and Whisper. On a
  card owner's log it answers whether the encoders already use the matrix engines, before work starts on putting them
  there (QUEUE E0). Results are unchanged.

## 2026-11-21: a start-up check of the GPU's matrix kernels; the launcher's button to Intel's driver page

- **A start-up self-check** for a bad driver whose version looks fine: runz and serverz put a small Q8_0 matrix (64
  x 1,024 random values) and a few tokens through the GPU's prompt GEMM, and compare with the CPU's result of the
  same int8 values. A relative error past 1e-3, or a value that is not a number, gives the same warning as an old
  driver: in the log, in the web UI's bar and in the launcher. It never refuses to start. It runs once per process and
  takes a few milliseconds. The XMX kernels were already checked against this one at start, bit for bit, so this also
  covers them. On the laptop (32.0.101.9175) the error is 1.7e-07. `ARC_SELF_CHECK=0` skips it; `=2` shows the
  warning as if it had failed (a test).
- **The Windows launcher** shows a bar with a button to Intel's driver page when the server reports an old driver or
  a failed check, once per server start.

## 2026-11-21: ARC_XCPU's choice of experts no longer depends on timing; guarded waits; the RAM tier rule per GPU

- **ARC_XCPU** (on by default on discrete 16-lane cards) computes on the CPU the experts that are missing from the
  GPU's cache, and copies them into the cache in the background. Which experts the CPU takes depended on two kinds of
  timing, so a temp-0 output could differ between two runs with the same start:
  - the background copies were committed whenever they had finished (a query at every layer). Now each one is
    committed at a fixed point: at its layer in the next token, after waiting for it, which it has nearly always
    finished by then;
  - near the RAM tier's cap, the main thread and the prefetch threads raced for its last records. Now the main
    thread takes the records for each prefetch, in order, before its thread starts, and the threads take none.
- **Checked on the laptop** (Flash Next, ARC_XCPU forced on, a 2 GiB tier, an 8 GiB cache, 256 tokens and 64
  generated, every run from the same saved cache state): three runs byte-identical, 116 experts on the CPU each time.
  The code before this was also identical there (115 each): on an iGPU the copies finish too quickly for the timing to
  show. The race was seen on B-series cards over PCIe, where it is to be confirmed. With ARC_XCPU on, the results
  differ from before by which expert the CPU takes (one in 116 here), within the KL measured for ARC_XCPU. Without it,
  nothing changes.
- Note for anyone comparing runs: the expert cache saves its contents at the end of a run (the model's `.lru` file)
  and fills from it at the next start, so two runs start from different caches unless that file is the same.
- The waits for the background copies honour a split model's abort, as the other waits do: a GPU that fails ends
  the run with an error instead of hanging the other GPUs (the Researcher's review).
- The start-up fill's RAM tier rule (`ARC_XRAM_FILL`) compares against each GPU's own share of the experts on a split
  model, not the whole file (the Researcher's review). One GPU: unchanged.

## 2026-11-21: `ARC_XHIST=1`, the prompt's missing experts by tokens; `ARC_ATTN_X8=1` only where XMX passed its checks

- `ARC_XHIST=1` (diagnostics): at the end of a run with streamed experts, the prompt's experts that were not in the
  cache when their layer began, counted by how many of the chunk's tokens route to each (1, 2, 3-4, ... 129+), with
  their GB. It is the first measurement for computing thinly routed missing experts on the CPU. It changes no result
  (the laptop's Flash Next: logits byte-identical); there, a 256-token prompt's 5,929 misses had 1,900 experts with one token.
- `ARC_ATTN_X8=1` on an iGPU (the Arc 140T) now needs XMX to have passed its start-time checks, as the other XMX
  attention does: a 140T whose check failed, e.g. with an old driver, keeps `attn_q8`. Discrete cards unchanged.

## 2026-11-21: help texts and docs for PRs #67 / #68; the Max defaults' switches read once

- `runz --help`, `serverz --help`, docs/server.md and docs/models.md describe the borrowed MTP block for dense
  Qwen3.5 / 3.8 fine-tunes, and say that pruned MoE models with 16 to 256 experts load.
- The Data Center GPU Max defaults' environment checks (`ARC_GVROWS`, `ARC_GEMM_XW_PF` / `_PFD`, `ARC_GEMM_XW_WGX`,
  `ARC_MOE_WY`) are read once, not at every GEMV / GEMM / MoE launch. The same results on every GPU (the laptop's 27B
  at 4,096 tokens and Flash Next: logits byte-identical).
- `ARC_GEMM_XW_SLM` and `ARC_GEMM_XW_EPI2` say at start when they are on (skipzx-lab, #45).

## 2026-11-21: `ARC_GEMM_XW_EPI2` (opt-in, 8-lane XMX): the prompt GEMM's epilogue a row at a time

- **Why:** skipzx-lab's A770 (issue #45, 150 W, main a5deeff) measured `ARC_GEMM_XW_SLM`.
  - The local-memory loop lost on the 32 x 16 GEMMs: the 27B's 4K prompt 1,288 -> 1,210 tok/s at `=1`.
  - It won only on the 16 x 32 ones at `=8` (ssm_out / o / k / v -8 to -9 %).
  - In `xw_peak`, the 32 x 32 tile through local memory was the fastest down GEMM (7.81 against 8.38 ms) but lost
    badly on up + SwiGLU (12.67 against 8.13). The plain 32 x 32 tile showed the same gap in the model (up 898
    against gate 636 ms, where 32 x 16 has 551 against 489).
  - The difference is the epilogue: a row's C was read and written in 32-byte pieces spread over the tile, and the
    accumulate mode was decided for every value.
- **New:** `ARC_GEMM_XW_EPI2=1`, `gemm_xw8.cl -DXW_EPI2`.
  - A row's columns are read and written in one block message, and the SwiGLU mode is decided once.
  - Store and add keep the add under its per-value condition. In a loop of its own, `-cl-mad-enable` fused the
    product into the add, and split-K sums differed by an ulp (caught by `xw_peak --emu`).
  - ocloc dg2-g10 at 256 registers, no spill: 32 x 16 with the read-ahead loop 239 -> 175 memory messages, 32 x 32
    525 -> 269, 32 x 32 through local memory 457 -> 201.
  - The same operations per value: bit for bit, `xw_peak --emu` on the 125H (store, SwiGLU, split-K: identical),
    checked at start.
- `bench/xw_peak`: `e2` variants of the default, of 32 x 32 with 2 column sub-groups and of 32 x 32 through local
  memory. Speed to be measured on an A770.

## 2026-11-21: pruned MoE models, and borrowed MTP heads for dense fine-tunes (PRs #67, #68 by triblax)

- **MoE models with 16 to 256 experts** load, not only 256. A pruned model whose expert count is not a multiple of
  16 (e.g. 184 of the 35B-A3B's 256) routes with its last lanes masked. Models whose count is a multiple of 16 run
  the same kernels as before, token for token (Flash Next on the laptop: logits byte-identical). Flash Next keeps its
  512.
- **`--mtp-model` for dense Qwen3.5 / 3.8 fine-tunes** shipped without their own MTP block: the base model's GGUF
  lends its block (e.g. a 27B fine-tune with the Qwen3.8 27B's). Drafts are verified, so the output stays the
  fine-tune's own. A head is taken only when it matches the model: the same width, layer count, expert count, heads,
  head sizes, FFN width and vocabulary. The last four checks were added at the merge, and a head that doesn't match
  is refused with a message.

## 2026-11-21: Data Center GPU Max (Xe-HPC): its own defaults, from hibagus's sweeps

- A Data Center GPU Max (Ponte Vecchio: device IDs 0x0BD0-0x0BDB, or the name) now takes the settings hibagus's
  one-stack Max 1550 sweep found faster (issue #48, 2026-11-20, main 03c310a). In every case the logits were the same
  as with the defaults:
  - the 27B's generation: one GEMV row a sub-group, as `ARC_GVROWS=1` (27.77 -> 29.70 tok/s, +6.9 %);
  - the 27B's prompt: `ARC_H8_NORM=0`, `ARC_H8_REUSE=0`, `ARC_GEMM_XW_PF=2`, `ARC_GEMM_XW_WGX=8` (alone +5.9 / +4.6 /
    +2.9 / +2.1 %; together 4K 2,645 -> 2,910 tok/s, +10.0 %, 16K 2,129 -> 2,306, +8.3 %);
  - the 35B-A3B's generation: `ARC_MOE_GR_GU=4`, `ARC_MOE_GR_DN=8` (81.6 -> 88.0 tok/s, +7.9 %);
  - the 35B-A3B's prompt: `ARC_MOE_GRF=256`, `ARC_MOE_CG=4` (4K 4,665 -> 5,138 tok/s, +10.1 %; 16K 3,994 -> 4,348).
- Each of these set by hand decides as before. Other GPUs are unchanged: the laptop's 27B at 4,096 tokens gives the
  same logits byte for byte. Each GPU of a split model decides for its own. Two of the pairs were measured together
  only with a value next to these (the combined 27B prompt run with `ARC_GEMM_XW_PFD=8`, the 35B prompt with
  `ARC_MOE_CG=8`), so a clean run on the new defaults is asked for.

## 2026-11-21: build.sh builds bench/xw_peak (`./build.sh xw_peak`)

- The 8-lane XMX GEMM probe now builds on Linux too, so Alchemist owners there can measure `ARC_GEMM_XW_SLM`'s
  variants in a minute. It is not in the default list: `./build.sh` builds what it built before.

## 2026-11-21: `ARC_GEMM_XW_SLM` (opt-in, 8-lane XMX): the prompt GEMM's operands through local memory

- **Why:** an A770's H8 prompt GEMMs take 1.5-2x a Pro B60's (skipzx-lab, issue #45: the 27B's 4K prompt 1,289
  against 1,866 tok/s) although it measures more int8 XMX (232 against 196 TOPS); its GEMMs run at ~28 % of that.
  The Arc 140T's `xw_peak --probe` (issue #5) reached 85 % with the loop's operands already in L1, so they arrive
  late. No tile, column sub-group, prefetch or lock setting closed it.
- **New:** `ARC_GEMM_XW_SLM=1` (or `=2` / `=4` / `=8`: token sub-groups a work-group, `=1` means 4).
  - `gemm_xw8.cl -DXW_SLM`: all a work-group's sub-groups copy its packed chunk (A and B) into local memory together,
    one block read each, and double-buffer it, so the next chunk's reads go out before this chunk's DPAS. Every byte
    is read from L2 once a work-group instead of once a sub-group.
  - Only where both operands are packed (the Alchemist / 140T preset) and the token tiles divide; elsewhere the
    kernel as before.
  - The same integer sums in the same order: bit for bit. Checked at start (a new check shape that runs it), and with
    `xw_peak --emu` on the 125H (store, fused SwiGLU and split-K shapes: identical).
  - ocloc dg2-g10 at 256 registers, 32 x 16 tiles with 4 x 4 sub-groups: no spill, 24 KB of local memory, 249
    memory messages against 299 for the default; 32 x 32 with 4 x 4: no spill, 32 KB.
- `bench/xw_peak`: the engine's Alchemist default (`A770 32x16 w4 DB`) and three `slm` variants, to measure on an
  A770 in a minute. Speed to be measured (asked on #45).

## 2026-11-21: streamed MoE in a server: later prompts up to 44 % faster (the start-up fill out of the RAM tier by default)

- **Measured** by teodortomas (a Pro B65 32 GB, Linux, issue #47, main 8c02980): Flash Next IQ3_S (52 GB of experts),
  a 26.4 GiB RAM tier, serverz, three 3.4K-token prompts in a row:
  - fill in the tier: 22.83 / 22.01 / 20.62 s;
  - with `ARC_XRAM_FILL=0`: 27.0 / 13.0 / 11.5 s, so the second and third prompts are 41 / 44 % faster.
  - With it, the SSD reads 13 GB a later request instead of 26-28, the tier serves ~12,000 records a request against
    ~6,000, and the generation's cache hits went from 80-83 % to 89-90 %.
  - The first request (27.0 s) was on a fresh build; that run's kernels were built during it.
- **Now the default** where the RAM tier and the GPU's expert cache together cannot hold every expert: the cache's
  fill at start goes to the GPU only, and the tier fills with what the cache does not hold. Elsewhere, including any
  GPU without a tier (iGPUs), nothing changes. The same results bit for bit (the laptop's Flash Next with a 2 GiB tier
  forced: logits byte-identical with the fill in the tier, out of it, and at the default). `ARC_XRAM_FILL=1` puts the
  fill in the tier as before, `=0` never.

## 2026-11-21: `ARC_XRAM_FILL=0` (opt-in): the expert cache's fill at start kept out of the RAM tier

- **Why:** on a B65 (teodortomas, issue #47) the second and later 3.4K-token Flash Next prompts in one serverz still
  read 26-28 GB from the SSD each (19.7-21.0 s). A request touched ~17,300 experts that were not in the GPU's cache
  when used; the 25.3 GiB RAM tier holds ~10,400 of the 2.44 MB records. If the tier held none of what the GPU cache
  holds, ~6,900 would be left for the SSD (~17 GB), but ~11,500 were read. The tier keeps the first records read and
  never replaces any, and the GPU cache's fill at start went into it too, so part of it held copies of what the cache
  already had.
- **New:** with `ARC_XRAM_FILL=0` that fill goes to the GPU cache only, and the tier fills with the records read
  later. The same data either way: the same results (the laptop's Flash Next with a 2 GiB tier forced, 256 tokens
  and 8 generated: logits byte-identical). Speed to be measured on a discrete card; the most it can save is the
  ~11 GB above, ~4-5 s of a 21 s prompt.

## 2026-11-21: self audit: an attention kernel's guard, split models' GEMM tiles, help texts

- **attn_split** (the long-prompt attention over key splits) builds only where its work-group divides the K / V tile,
  as attn_q8 does. The `#error` that kept bad sizes out was dropped for issue #70, so a build with such sizes would
  have loaded only part of each tile, with no error. No model shipped today has such sizes (head dims 64-512 all
  divide), so nothing changed for them: the same kernels as before where the sizes fit.
- **Alchemist's tile per GEMM shape** is no longer the default on split models. A shard's GEMMs are sliced while the
  rule's n_embd is not, so with 3 or 4 A770s the 27B's gate / up / down took the 16 x 32 tile that was measured
  slower for them on one card. Split models go back to the one tile they had before 2026-11-20 (the same results;
  `ARC_GEMM_XW_SHAPE=1` still turns it on).
- **ARC_XCPU's default** is decided once per engine, not with a driver call on every MoE layer of every token.
  The help texts now say where it is on: any discrete GPU without 8-lane sub-groups, a Data Center Max included. They
  also say that results move run to run with it on, so bit-for-bit checks set `ARC_XCPU=0`.
- `serverz --help` lists the discrete defaults `runz --help` already did (`ARC_GEMM_XW_GU`, `_SHAPE`, `_DB`). Stale
  comments that still called these switches opt-in are fixed. The docs now say that `ARC_GEMM_XW_NC_E=2` turns the
  per-shape tiles off. serverz's new expert line logs each of its lines with the log's prefix.

## 2026-11-21: serverz logs each request's expert reads (streamed MoE)

- After each request of a model whose experts stream from the SSD, serverz logs runz's expert line: hits and misses,
  the GB read from the SSD and how fast, and the RAM tier's size and the records taken from it. The numbers count from
  the server's start, so a request's own reads are the difference to the line before. Asked for by issue #47: on a
  B65, later prompts in one server were barely faster than the first (21.6 / 20.7 / 19.9 s), and serverz printed
  nothing that showed why.

## 2026-11-21: Alchemist: `ARC_GEMM_XW_DB=2` (opt-in), the read-ahead loop unrolled for every tile

- **Why:** with the reads one step ahead (`=1`, the default on the 32 x 16 tiles), hansong80's A770 (#45) lost on
  the 16 x 32 GEMMs (ssm_out / o +137-139 %). ocloc (2026.1, dg2-g10, 256 registers) shows no register spill in that
  loop at either tile. What changed is the unrolling: the plain loop is unrolled over 4 chunks (65 DPAS in the
  binary), the read-ahead loop is not (18). Unrolling it as it stands spills (16 x 32: 5,952 bytes at 2 chunks, 5,696
  at 4).
- **New:** `=2` reads the next chunk's weights into the same registers, a column group's right after its last DPAS of
  the chunk, so the loop unrolls over 4 chunks without a spill (76 DPAS at 16 x 32, 72 at 32 x 16). It is on every
  tile, 16 x 32 included. The same DPAS in the same order: the same results bit for bit (the laptop's 27B with the
  A770 preset emulated, 1,024 tokens: logits byte-identical for `=0`, `=1` and `=2`). The default is unchanged; its
  speed is to be measured on an A770.

## 2026-11-21: Alchemist: the 32 x 16 prompt GEMMs read one step ahead by default (`ARC_GEMM_XW_DB`)

- **Measured** by hansong80 (an A770 16 GB, issue #45, main 2a78721, the 27B's 4K prompt, two rounds): with the reads
  one step ahead, every GEMM on the 32 x 16 tile got faster (down 646.9 -> 583.0 ms, -10 %; qkv / z -8 %; q -7 %; up
  -6 %; gate -4 %), and every one on the per-shape 16 x 32 tile slower (ssm_out 169.7 -> 405.2 ms, o 55.3 -> 131.0,
  k / v +72-82 %): -4.9 % in all with it on every tile.
- **Now:** only the 32-token tiles take it, and on Alchemist that is the default; the 16 x 32 tiles keep the plain
  loop. From the gains above, about 150 ms of a 3.56 s prompt (+4 %), to be confirmed on the whole prompt. The same
  results bit for bit (checked at start; the laptop's 27B with the preset emulated: byte-identical logits).
  `ARC_GEMM_XW_DB=0` turns it off; `=1` turns it on for 32-token tiles on any 8-lane GPU (the 140T included).

## 2026-11-20: a fix for B-series cards and Lunar / Panther Lake: an image no longer ends the server (issue #70)

- **What happened:** on a GPU with 16-lane sub-groups (the B-series, the 140V / B390) the first chat request with an
  image ended serverz: building the Qwen3-VL vision encoder's attention kernel failed on an `#error` in another kernel.
  The ops kernels build each kernel together with the parts before it, so the vision kernel's build also compiled
  `attn_q8` with the vision heads' size (72) and a work-group that does not divide its tile (kemnitzs, a Pro B70).
- **The fix:** `attn_q8` is compiled only where its work-group divides the tile; in a build for another kernel it is
  left out. The text path is unchanged: the 27B's logits byte for byte as before.
- **Checked** on the laptop with the 16-lane kernels forced (`ARC_NO_SG8=1`, as a B70 takes them): before, the same
  `#error` and the server gone; after, the 27B with its mmproj describes a test image right ("a red circle, a blue
  square, and the black text HELLO 42") and the server stays up.

## 2026-11-20: `bench/gpu_sweep.ps1` / `.sh`: one sweep for every Intel GPU, in place of eleven

- Every switch a user can change, measured on one GPU with a real model: generation and the prompt one setting at a
  time (smallest to largest), each setting's best value checked against the defaults' logits, the best combination
  built greedily (only each setting's best value, kept when faster), drafting (MTP 2-7, DFlash2, texts against plain),
  the XMX tile per GEMM kind, where the time goes by kernel, and the MoE settings with `ARC_XCPU`. An untimed warm-up
  the first time a model meets a set of switches, so no timed run includes a kernel build; progress on the console.
- Removed: gemm_sweep, b60_sweep (2), decode_try (2), xw_sweep, xw_pergemm (2), xehpc_sweep, igpu_sweep, igpu_grf_sweep
  (`f33_sweep` stays for the chunked DeltaNet's KL checks). Their results stay in the docs and issues.

## 2026-11-20: Alchemist / Arc 140T: the prompt GEMM's loads one step ahead, opt-in (`ARC_GEMM_XW_DB=1`)

- **Why:** the user asked for the A770's slow GEMMs to reach the ratio its other kernels already have against a B60
  (1.15-1.25x, against 1.5-2x for the H8 GEMMs). In gemm_xw8's packed loop every read is waited on right where it is
  used: a token group's activations just before its DPAS, a chunk's weights at the chunk's start. With 256 registers
  an Xe-core runs half its threads, so little else covers that wait.
- **What:** `ARC_GEMM_XW_DB=1` (gemm_xw8.cl -DXW_DB, where both operands are packed): the next token group's
  activations are read before this group's DPAS, and at a chunk's last group the next chunk's weights too. The same
  DPAS in the same order, so the same results bit for bit (checked at start; the laptop's 27B, the preset emulated:
  byte-identical logits). ocloc dg2 at 32 x 16 WGX 4 / 16 x 32 WGX 2: no spills, no reads left between the loop's DPAS.
- **Opt-in** until an A770 / 140T measures it; it is the first of three steps toward that ratio (next: the down GEMM's
  split-K pieces in one launch, then the 128-register form if the registers allow).

## 2026-11-20: Alchemist: a tile per prompt GEMM by default; Flash Next keeps 4,096-token chunks on split models

- **A tile per GEMM shape on Alchemist (A770 / A750 / A580):** `bench/xw_pergemm` on two A770s 16 GB (issue #45:
  skipzx-lab at 150 W, hansong80 at 225 W; the 27B IQ3_S at 4K and 16K) gave the same split: 32 x 16 with 4 column
  sub-groups a work-group for the big GEMMs (down, up, gate, qkv, q, z: 1-9 % faster each), 16 x 32 for those with
  N <= n_embd and K <= 8,192 (ssm_out, o, k, v: 7-27 % faster). The GEMMs' time with each at its best: -3.5 to -6.6 %
  against the one default tile. The same sums in each column: checked at start (with a long-K shape for the big
  tile), and the laptop's 27B gives byte-identical logits with the preset emulated. `ARC_GEMM_XW_SHAPE=0` keeps one
  tile; setting `ARC_GEMM_XW_TM` / `_NC` / `_WGX` does too. The Arc 140T keeps its preset's tile until measured.
- **Flash Next on a split model keeps 4,096-token prompt chunks on any card:** on two A770s 16 GB (hansong80, #45,
  .20.03) 2,048 against 4,096 gave the prompt 466 against 527 tok/s and generation 12.2-12.8 against 13.1-13.4. A chunk's
  sums go across the split (192 at 2,048, 96 at 4,096), so the smaller chunk pays them twice; one 16 GB card keeps
  2,048 (14-19 % faster generation there).

## 2026-11-20: bench/xw_pergemm.ps1 / .sh: which XMX tile each of a model's prompt GEMMs wants

- For every tile setting, the real model's prompt (`runz --bench-pp N --n 0 --prof`) and each GEMM kind's GPU time
  (gemm_down / up / gate / qkv / o / ssm_out / z ...): two rounds in alternating order after an untimed warm-up, the
  fastest setting per GEMM, and the total if each GEMM took its own. 8-lane XMX (Alchemist, the 140T): 32 x 16, 32 x 32,
  16 x 32, WGX 4, and with all settings 16 x 64, 64 x 16, WGX 1, 32 x 32 WGX 4; 16-lane (B-series): 32 x 64, 32 x 32,
  32 x 96, 32 x 128, and 16 x 128, 64 x 64, WGX 1 / 2. Every setting gives the same results (checked at start). It decides
  whether the engine should pick the tile per GEMM (`ARC_GEMM_XW_NC_E` does it for the n_embd-wide ones by hand).

## 2026-11-20: Alchemist / Arc 140T: wider tiles for the n_embd-wide H8 GEMMs, opt-in (`ARC_GEMM_XW_NC_E=2`)

- **Why:** skipzx-lab's A770 profile (issue #45) has every H8 GEMM 1.5-2x a B60's although the A770 measures more int8
  XMX, and the three whose N is n_embd (down, o, ssm_out: K up to 17,408 against N 5,120) the most, ~2x. At gemm_xw8's
  32 x 16 tile each activation chunk serves 16 columns, so a long K's activations are read again for every 16 (the
  B-series' 32 x 64 serves 64). ocloc for dg2 (the A770): gemm_xw8 32 x 16 has 303 sends for 68 DPAS and 80 syncs
  between its first and last DPAS, against gemm_xw 32 x 64 on bmg's 93 sends for 128 DPAS and 30 syncs.
- **What:** `ARC_GEMM_XW_NC_E=2` runs those n_embd-wide GEMMs at 32 x 32 (two column groups a sub-group) and leaves the
  others at 32 x 16. Each column's sum is the same: checked at start with an n_embd-wide shape, and the laptop (the
  preset emulated, a 1,024-token prompt of the 27B) gives byte-identical logits with and without it.
- **Opt-in** until an A770 / 140T measures it; skipzx-lab's sweep set one tile for every GEMM (32 x 32 for all:
  1,004 tok/s against 1,217), which would hide a win on these three alone.

## 2026-11-20: the CPU computes MoE experts missing from the GPU cache by default on B-series cards (`ARC_XCPU`)

- **Why:** a Pro B60 on PCIe 3.0 x8 (skipzx-lab, issue #57, a62be02), Flash Next IQ3_S, a ~4,200-token prompt then 256
  tokens, three pairs: 22.66 / 22.59 / 22.25 tok/s off against 26.33 / 26.34 / 26.11 on (+17 %), ~13,340 experts on
  the CPU at 0.10-0.11 ms each. The user: make it the default.
- **Where:** discrete Battlemage cards (the B-series: B580, Pro B50 / B60 / B65 / B70). Not on Alchemist (an A770 on
  PCIe 3.0 x16 measured no gain, 20.0 / 20.6 -> 18.9 / 20.1) and not on iGPUs (they read RAM directly). `ARC_XCPU=0`
  turns it off, `=1` on, anywhere. Split models only with the test switch, as before.
- **What changes in the answers:** the CPU's sums are not the GPU's bit for bit (KL-checked: over 708 positions the
  top token 701 -> 695, 98.2 %; skipzx-lab's generation 241 -> 237 / 256), and which experts the CPU takes follows the
  background fills' timing, so a temp-0 answer can differ slightly between runs until the fills are committed at fixed
  points (queued). `ARC_XCPU=0` gives the reproducible path.
- **A timing trap:** `--bench-pp N --n 128` in the default mode showed it slower on the B60 (early stalls of
  190-340 ms a step); a real prompt then generation is the measure. With the GGUF on a USB disk the gain fell to ~10 %.

## 2026-11-20: Flash Next's 4,096-token prompt chunks from 20 GiB on discrete cards (16 GB cards keep 2,048)

- **Why:** on a 16 GB A770 (skipzx-lab, issue #57, Linux, held to 150 W) the bigger chunk gained the prompt only
  3-6 % (16K 517 -> 535 tok/s) and cost generation after it 12-16 % (15.1 -> 13.3 tok/s after 16K, 15.2 -> 12.8
  after 32K), because its buffers take room from the expert cache (16 -> 14 % of the experts). On a 24 GB B60 it gained
  the prompt 10 % for 2 % of generation. The user: "keep the faster one".
- **What:** Flash Next takes 4,096 on discrete cards with 20 GiB or more (the B60, B65, B70) and 2,048 below (the
  A770 / A750 16 GB, Pro B50 16 GB, B580 12 GB). iGPUs keep the 15 GiB line. `--chunk` still overrides it.
- **Accuracy:** the same at every chunk size (skipzx-lab's KL against f32, 256 positions: the B60 0.00740 at 4,096,
  0.00897 at 2,048; the A770 0.00774 at both).

## 2026-11-20: the FFN's gate and up in one launch by default on discrete cards (`ARC_GEMM_XW_GU`)

- A Pro B60 under Linux (skipzx-lab, issue #57, main a62be02): the 27B's 4K / 16K prompt 1,805.8 / 1,764.9 ->
  1,865.9 / 1,831.6 tok/s (+3.3 / +3.8 %), the logits of a 4K code prompt byte for byte the default's. So it is the
  default on discrete cards with 16-lane XMX (the B-series); `ARC_GEMM_XW_GU=0` turns it off. iGPUs with 16-lane XMX
  (the 140V / B390) keep it opt-in until measured; the laptop's logits are byte for byte as before.
- Also measured by skipzx-lab, nothing changed for it: `ARC_ATTN_X8=1` on an A770 (150 W) is slower than `attn_q8`
  (27B 4K 1,217 -> 1,160 tok/s, 16K 1,135 -> 923; its best work-group, 1 x 1, still 1.6x attn_q8's time): it stays
  opt-in. The A770's gemm_xw8 tile, group and prefetch sweep: nothing beats the defaults (every set bit-identical).

## 2026-11-20: precise mode's CPU experts in one pass by default; the old-driver warning in the web UI and launchers; ARC_BATCH per GPU

- **ARC_XCPU in `--precise`: one pass on the CPU by default** (the user's choice). With `ARC_XCPU=1` the CPU's
  experts run one int8 pass, while the GPU's experts and everything else keep both. Measured (Flash Next, token by
  token against f32, 548 chat + 160 code positions): KL 0.00126 / 0.00251, top token 700 / 708 (98.9 %), 0.187 ms an
  expert. `ARC_XCPU_Q2=1` selects both passes on the CPU (A2's form: 0.00076 / 0.00222, 702 / 708, 0.302 ms). This
  replaces the `ARC_XCPU_Q2=0` of the entry below, whose default was two passes. With ARC_XCPU unset nothing changes.
- **Run to run:** which experts the CPU takes depends on when the background fills finish (fill_commit only polls
  them), so ARC_XCPU's logits differ between runs of the same prompt. With one pass that shows: 6 runs of the code
  tokens KL 0.00168-0.00519 (top token 157-158 / 160), 3 of the chat 0.00084-0.00152 (540-543 / 548); the worst
  pair 697 / 708 = 98.4 %, all far under precise's 0.015. Two passes stay at 0.00222-0.00224 (158 / 160).
- **The old-driver warning, shown (W2):** serverz's `/props` carries `driver_warning` when the Intel graphics driver
  is older than 32.0.101.8976. The web UI shows it in a bar above the chat (with a link to Intel's driver page; hidden
  until the page is reloaded), the Windows launcher in its status line and details, `zero-server status` in yellow,
  and `zero-server doctor` as a FAIL line (from the driver's own version, the server running or not). Windows only,
  as the check itself; Linux reports its driver differently.
- **ARC_BATCH per GPU (tiered placement P0):** the recorded-list default (64 on Alchemist under Windows) is now each
  GPU's own, from its own kind, instead of GPU 0's for the whole process, so a later split over unlike cards gives each
  card its setting. Today's splits are of one kind: nothing changes for them or for one GPU.

## 2026-11-20: `ARC_XCPU_Q2=0`, precise mode with a faster CPU (opt-in); ARC_XCPU's top token over 708 positions

- **`ARC_XCPU_Q2=0`** (opt-in): in Flash Next's precise mode the CPU's experts run one int8 pass, as before A2, while
  the GPU's experts and everything else keep both. Unset, the CPU runs both passes (A2), since precise is chosen for
  exactness. Flash Next IQ3_S, token by token against f32, the Japanese chat (548 positions) and 160 code tokens, a
  4 GiB cache with the RAM tier:

  | Precise mode | KL (chat / code) | top token | CPU, ms an expert |
  |---|---|---|---|
  | CPU off | 0.00075 / 0.00221 | 702 / 708 | - |
  | CPU on, two passes (default) | 0.00076 / 0.00222 | 702 / 708 | 0.302 |
  | CPU on, one pass (`ARC_XCPU_Q2=0`; before A2) | 0.00126 / 0.00251 | 700 / 708 | 0.187 |

  All within precise's 0.015 and above 98 %. The laptop's iGPU gains no speed from ARC_XCPU (it reads RAM directly);
  a discrete card on a slow link does (skipzx-lab's B60: Flash Next 22.5 -> 27.3-28.2), so the speed is asked there.
- **ARC_XCPU in the default mode** over the same 708 positions: top token 701 off, 695 on (98.2 %, the rule is 98 %);
  KL 0.00220 -> 0.00263 (chat), 0.00827 -> 0.00379 (code). Every flip is a near tie of the f32 reference (top-two
  margins 0.0004-0.21 in log-prob). The 156 / 160 of A2's row was those 160 code tokens alone.
- With `ARC_XCPU_Q2` unset: logits byte for byte as after A2 (precise, ARC_XCPU=0).

## 2026-11-20: the FFN's gate and up GEMMs in one launch on 16-lane XMX, opt-in (`ARC_GEMM_XW_GU=1`)

- **Why:** on a Pro B70 the 27B's 4K prompt takes 1,378 ms (2,962-2,972 tok/s); 3,000 needs 1,365. `gemm_up` takes
  219 ms against `gemm_gate`'s 170 on the same shape: the gate GEMM writes its f32 result to `big_` and the up GEMM's
  fused SwiGLU reads it back, 285 MB a layer each way (18 GB per 4K prompt).
- **What:** `gemm_xw.cl -DXW_GU`: one launch computes both. A sub-group's first half of column groups reads the gate
  weights, the second half the up weights of the same 32 columns, and its epilogue writes silu(gate) * up. The gate
  value is computed as the gate GEMM stores it and the product as the fused SwiGLU computes it, so the results are the
  same bit for bit. ocloc for a B70 (32 x 64, 2D loads and stores, prefetch, WGX 4, 256 registers): the same 128 DPAS
  a chunk, first-to-last DPAS 285 -> 237 instructions, the kernel 4,683 -> 2,253 instructions, sends 93 -> 70, no
  spills.
- **Opt-in** on 16-lane XMX (discrete Battlemage, the 140V / B390); checked at start against the two launches on
  random data, and off with a line if it differs. Without the switch nothing changes.
- **Checked here** (the laptop, `gemm_xw`'s DPAS emulated): the 27B's 480-token prompt + 16 tokens, logits byte for
  byte with and without it. The speed is for a B70 owner to measure (with and without resident weights).
- **Not built:** moving part of `h8_act`'s rotation into this epilogue. In H8's stage order only the two lowest index
  bits could move there and stay bit-identical; that is a few ms at most, less than it would add to the epilogue.

## 2026-11-20: the expert cache's background fills: four races and a leak (self audit A3-A6)

These are the copies `ARC_XCPU=1` queues so that a token's CPU-computed experts enter the GPU cache for the next tokens.
- **A3:** `shrink()` (a launch that ran out of memory) could free a 1 GiB piece of the cache while a fill was still
  copying into it, and the fill's commit then set a slot past the shortened arrays. Fills now finish and commit first.
- **A4:** a fill could take the slot a deep prefetch was writing on its thread. No fills are queued while one runs.
  Fills are only a head start for later tokens; the CPU computes the miss either way.
- **A5:** the destructor left the fills' copy list and its 512 events behind at every model switch. It now waits for
  the fills and destroys both.
- **A6:** an error while queuing a fill left its slots outside every list and its experts marked pending. They are
  now given back before the error goes on.
- Checked: `ARC_XCPU=0`, Flash Next's logits byte for byte as before (64 tokens). `ARC_XCPU=1`: 128 tokens,
  13,521 experts on the CPU and as many fills, none dropped. The out-of-memory and model-switch paths were not
  run here.

## 2026-11-20: packing and expert-file builds: a moved source, two processes, the stop guard (self audit A7-A10)

- **A moved or copied source (A7):** packing a model again from its new place (copied from D: to C:, say) was
  refused as "made from another file". Now the package's tensor table (every tensor's name, type and shape) is
  compared with the file's: the same tensors are taken as the same model, with a line saying so; a model of the same
  name made otherwise is still refused.
- **Two processes building the same file (A9):** a build now holds a lock beside its `.tmp` (`plat::BuildLock`:
  Windows opens it unshared and deleted on close, Linux uses `flock`). A second process that finds the lock held stops
  with "another inferzero is writing ... now" instead of removing the `.tmp` the first is still writing. The line
  about an old `.tmp` now says "removed" only when it was.
- **The stop guard (A8):** guards are counted, so two builds on two threads restore the Ctrl+C / SIGTERM handlers in
  the right order; a signal the process ignores (SIG_IGN) stays ignored and no longer stops a build.
- **Docker (A10):** `compose.yaml` and `kubernetes.yaml` no longer say SIGTERM handling is "not yet".
- Inference is untouched: no kernel or engine path changed.

## 2026-11-20: ARC_XCPU in precise mode runs both passes, and works on packaged models (self audit A2)

- **Precise mode (`--precise`):** the GPU's experts run two int8 passes there (the activations and their rounding
  residual), but the CPU's experts under `ARC_XCPU=1` ran one. Now the CPU does both, as the GPU's fused kernels do:
  gate / up against the activations and their residual, the two sums added; h quantized with its residual
  (`quant_act32_q2`, as `moe_quant`); the down rows against both. Flash Next, 160 code tokens token by token against
  f32: KL 0.00221 with the CPU off, 0.00222 with it computing ~10,700 experts (top token 158 / 160 both). Two passes
  cost the CPU 0.301 ms an expert against 0.176 in the default mode.
- **Packaged models:** a launcher package keeps the experts in its `.experts` file only, so its GGUF's expert tensors
  have no data, and `ARC_XCPU=1` refused every such layer: it did nothing on a packaged model. The CPU only ever
  computes experts whose record is in the RAM tier (where records stay once read), so it now reads those alone and no
  longer needs the GGUF's copy.
- With `ARC_XCPU=0` (the default) nothing changes: Flash Next's logits byte for byte as before, default and precise.

## 2026-11-20: the prompt attention as flash attention on 8-lane XMX, opt-in (A770 / A750, Arc 140T)

- **Why:** the A770's 27B 4K prompt is ~1,223 tok/s against a B60's ~1,726, and attention is 13.6 % of its 16K
  prompt: Alchemist and the 140T ran `attn_q8` on DP4a, since `attn_fx` (Battlemage) needs 16-lane DPAS.
- **What:** `zero/kernels/attn_x8.cl`, the 8-lane form of `attn_fx`: 8 query tokens a sub-group, 8 x 8 x 32 int8
  DPAS, K / V straight from the int8 cache, `attn_fx`'s online softmax and P quantization per 32 keys. The scores are
  computed transposed (keys as the DPAS rows, one token a lane), so K is read in full cache lines and the softmax needs
  no reductions; one 8 x 8 transpose a span turns P into the A operand. Heads of 256 dims run on two sub-groups that
  add their integer partial scores through SLM. ocloc (`dg2`, `arl-h`), the 27B's shape: no spills, 1,459 / 1,446
  instructions and 72 memory messages per 32-key span.
- **Opt-in:** `ARC_ATTN_X8=1` (on GPUs with 8-lane XMX), checked at start against `attn_q8` like `attn_fx`;
  `ARC_ATTN_X8=2` emulates the DPAS with DP4a on any GPU with 8-lane sub-groups (tests). Owners of an A770 / 140T:
  to measure (`--bench-pp 4096` / `16384` / `65536` with `--prof`).
- **Accuracy** (the laptop, DPAS emulated), against `attn_q8`: the 27B over 4 x 512 tokens of USAGE.md KL 0.00058
  (max 0.0128, same top token 98.53 %), one 4,096-token chunk 0.00056 (max 0.0146, 98.83 %); the 4B 0.00078
  (max 0.0176, 98.33 %). Against f32 (the 27B, 480 positions): 0.00056 (`attn_q8`) -> 0.00060, max
  0.0133 -> 0.0101, top token 469 -> 476 of 480.
- Without the switch every GPU runs as before: the laptop's 4B and 27B logits bit for bit (480 tokens of USAGE.md + 16).

## 2026-11-20: 4,096-token chunks for MoE models fully on the card too; the driver warning's threshold; a warm-up fix

- **The 35B-A3B (and other MoE models) with every expert on the GPU: chunk 2,048 -> 4,096** (the user: "Yes, 4096
  for all", "gemma4 2048 then"). Gemma 4 keeps 2,048. Speed and KL to be measured on a B70 / B60 (asked; the laptop
  streams the 35B's experts, so it can't run this case): not in a release until that's back.
- **The old-driver warning** (self audit F1): from 32.0.101.8976, the oldest driver users measured right
  (manoreken2's B60s; a1ex4's 140V ran 8991), instead of 9033, which warned those. Checked with `ARC_TEST_DRIVER`:
  8976 and 8991 silent, 31.0.101.5328 warns.
- **The warm-up's 2-8-row passes** read past their token list when a context was under 20 tokens (self audit F4): the
  list now holds at least 8.

## 2026-11-20: `bench/xehpc_sweep.sh`: every kernel and tile setting swept on one GPU

- For the Data Center GPU Max 1550 (issue #48), whose settings were never tuned (the defaults are the B-series ones), and any discrete card: each generation and prompt setting changed alone from the defaults, from the smallest value to the largest (prompt chunks at most 4,096), a winner at +2 %; each winner's logits then hashed against the defaults (`same`, or `differs`: a KL check before it could be a default), and a phase's winners run together at tg128 / pp512 / pp4096 / pp16384. `--moe-model` adds the MoE settings, `--quick` takes fewer values. Linux, bash only. Written by the Researcher session; not run on a GPU yet.

## 2026-11-20: a warning when Windows has put an old Intel graphics driver in place

- **Why:** a Windows Update put a February 2024 Intel driver (31.0.101.5328) in place of 32.0.101.9150 on the laptop.
  On it, Flash Next's logits were wrong (KL against f32 1.5-5, against 0.0022 on 32.0.101.9175) and a run ended in a
  device lost, with nothing to say why.
- **What:** on Windows, runz and serverz compare the driver with 32.0.101.9033 (the oldest docs/install.md lists) and,
  when it is older, log once: the version, that answers may be wrong, and to install Intel's current driver. They still
  start. (`ARC_TEST_DRIVER=x.y.z.w` checks a given version, a test of the warning.) The launcher and web UI showing it,
  and a start-up self-check of the GPU's results, are next (QUEUE).

## 2026-11-20: prompt chunks of 4,096 tokens for Flash Next and the streamed MoE models

- **The user's choice:** 4,096 is the prompt chunk, and the largest. Flash Next goes 2,048 -> 4,096 on GPUs with 15 GiB
  or more (smaller cards keep 2,048); the other streamed MoE models (the 35B-A3B when its experts are streamed) 8,192 ->
  4,096. Gemma 4 keeps 2,048, which was faster for it.
- **Flash Next:** a Pro B70 (joshdev-de, issue #27): 4K / 16K prompt 1,150 / 1,110 -> 1,257 / 1,216 tok/s (+9 %), its
  expert cache 23.35 -> 22.53 GiB; the laptop (driver 32.0.101.9150): 4K 156 -> 164 tok/s, generation after it 5.3 ->
  5.8. KL against f32 on 3,584 tokens the same at both sizes (default 0.00894, precise 0.00583; driver 32.0.101.9175).
- **The streamed 35B-A3B:** from the laptop's earlier sweep, a 32K prompt 604 -> 533 tok/s (-12 %), its expert cache
  77 -> 81 %, generation at 128K 12.6 -> 12.8 tok/s. `--chunk 8192` gives the old speed back.

## 2026-11-20: a fix for Lunar Lake / Panther Lake: wrong answers after a short follow-up with a resident model

- **The bug** (self audit, A1; releases 2026.11.19.05-.07): on iGPUs with 16-lane XMX (Arc 140V, Arc B390), a
  model whose decoded weights are kept on the GPU (a 4B, maybe a 9B) has them converted to H8's rotated form the
  first time a prompt of 256+ tokens runs. A later chunk under the H8 threshold (a short follow-up message, a long
  prompt's tail) then took the plain path over those rotated weights: wrong logits. Models whose weights are decoded
  just in time (the 27B there) were not affected.
- **The fix:** weights kept on the GPU always take H8 there, as before release .05; the threshold (`ARC_H8_MIN`)
  applies only to weights decoded just in time. Not run on a 140V or B390 here (the laptop has no XMX); the owners
  are asked to check a 4B with a long prompt and then a short one.

## 2026-11-20: the first requests after an update don't wait for the 2-8-row kernels (one longer warm-up instead)

- **What** (joshdev-de, PR #65): the warm-up also runs passes of 2 to 8 rows, which short prompts, short follow-up
  turns and `serverz --slots` use. A Pro B70's `serverz --slots 4`, 27B, after an update: the first request 35.2 ->
  4.0 s, the first round of 4 at once 19.3 -> 9.0 s.
- **The cost:** the one-time warm-up after each update takes longer, 10.9 -> 85.6 s on the B70 with the driver's
  compiler cache off (~75 s more, once); later starts skip it as before. Bit-identical: the warm-up's output is
  thrown away.

## 2026-11-20: the first answers after an update no longer wait for kernels: the warm-up covers MTP heads and switches

- **An MTP head in a file of its own is warmed over every row count** (joshdev-de, PR #62). The warm-up rejected every
  draft, so the MTP block only ever ran on one row there; Flash Next's Q8_0 head (`mtp-*.gguf`, its own matrices and
  experts) then compiled 11 kernels in the first real answer. A Pro B70, first MTP answer after an update: Flash Next
  5.0 -> 56.1 tok/s, the 35B-A3B 11.4 -> 131.3. Installs warm up once more after this release.
- **A run with other `ARC_*` switches, or another MTP head, warms its own kernels** (joshdev-de, PR #63). The warm-up's
  marker ignored them, so such a run skipped the warm-up and compiled in generation: a B70's 27B with
  `ARC_GEMV_WAVE_MT=0`, first run 18.1 -> 64.8 tok/s. Each combination warms up once.
- Both bit-identical: the warm-up's output is thrown away (`--dump-logits` the same before and after on the B70's
  27B, 35B-A3B and Flash Next, and here on the 4B with and without MTP: both builds on the same driver, 31.0.101.5328,
  which Windows Update had installed; the identity holds, the speeds of that morning don't).

## 2026-11-20: Alchemist: the decoded weights kept for short prompts, beside the 140T preset (`ARC_140T_RES=1`, opt-in)

- **Why:** on Alchemist the 140T preset keeps no decoded copy of the weights, so a prompt chunk under 512 tokens
  decodes every weight first (~45-55 ms on an A770's 4B at any length).
- **What** (skipzx-lab, PR #61): with `ARC_140T_RES=1`, where the decoded copy fits it stays for chunks under 768
  tokens (the DP4a GEMM), and the preset still takes longer chunks from the raw weights. An A770 on Linux, best of 3:
  the 4B's 128-token prompt 1,161 -> 2,030 tok/s, 512 2,744 -> 3,170, 4K unchanged (5,025 / 5,006); the 9B (with
  `--budget 14`) 684 -> 1,487 at 128. Generation the same. The cost is the copy: the 4B's GPU buffers 3.9 -> 7.7 GiB,
  the 9B's 6.6 -> 13.9, less room for the context, so it stays opt-in.
- **Accuracy:** each chunk takes one of the two existing paths, bit for bit (17- and 640-token prompts equal to the
  resident path, 3,584 tokens equal to the default). KL against f32 on 512 tokens goes down, as the short chunks read
  the plain int8 weights instead of the rotated ones: the 4B 0.00197 -> 0.00102 (top token 490 -> 501 / 512).

## 2026-11-20: `serverz --gpus N` says what a split model leaves out

- With `--gpus 2`, `--mmproj` was accepted and then dropped without a word (`/props`: vision false; catduckgnaf,
  issue #59). The server now logs that images are not read with a split model yet, and that drafting is off.

## 2026-11-19: split models: the prompt's sums direct by themselves where the direct links are a little slower

- **Measured:** hibagus's 4 stacks of Max 1550s (issue #48), the 27B, 5 rounds of the three settings: host memory
  (the timed choice there) 512-token prompt 2,204-2,239 tok/s, generation 47.0-47.2; `ARC_TP_P2P=1` 2,666-2,688 and
  44.8-45.1; `ARC_TP_P2P=prompt` 2,676-2,697 and 46.8-47.3: both best ones.
- **What:** when the links' timing finds the direct path at 0.5-0.8 of host memory's speed (hibagus: 31 against 46
  GB/s), a split model now takes `=prompt`'s split by itself: the prompt's sums straight from GPU to GPU, a generated
  token's through host memory. At 0.8 or more both go direct, below 0.5 both through host memory, as before; the
  load line says which. The logits are the same on every path.
- **Confirmed on release .07** (hibagus, 5 rounds, the default against `=prompt`): the default picked the split by
  itself every time (31.0-31.1 against 45.6-46.6 GB/s), prompt 2,670-2,686 tok/s and generation 45.9-47.2, the same
  as `=prompt`; the two stacks of one card still go direct for both.

## 2026-11-19: Lunar Lake / Panther Lake: H8 from 256 tokens, not 1,024 (a correction to release .05)

- **Why:** a1ex4's crossover runs on the Arc 140V (issue #60, release .05, `--bench-pp` best of 3) put it at ~140
  tokens: H8 / without it 128 tokens 86 / 89-93 tok/s, 256 156 / 96, 512 252 / 176, 1K 339 / 185, 4K 384 / 170. The
  1,024 of release .05 came from one cold prompt each and made prompts of 256-1,023 tokens 1.4-1.8x slower.
- **What:** `ARC_H8_MIN`'s default on iGPUs with 16-lane XMX is now 256: only chunks under 256 tokens skip H8.
- **Accuracy:** on a 480-token prompt, KL against f32 0.00117 (max 0.029, the top token 470 / 480) with H8 against
  0.00057 (473 / 480) without, both far inside 0.015; generation never runs H8. `ARC_H8_MIN=100000` keeps every
  prompt off H8 for those who want the second.

## 2026-11-19: `ARC_TP_P2P=prompt`: a split model's prompt sums direct, its generated tokens' through host memory

- **Why:** on hibagus's 4 stacks of Data Center GPU Max 1550s (Xe Link between the cards, issue #48), the links'
  timing (31 GB/s direct across cards against 46 through host memory) rightly puts generated tokens' sums in host
  memory (a step 19.7-20.0 ms against 20.4-20.9 direct), but the prompt was 19 % faster direct (512 tokens 2,137-2,161
  -> 2,548-2,573 tok/s): one switch chose for both.
- **What:** `ARC_TP_P2P=prompt` sends the prompt chunks' sums (the reduce-scatter, 64 rows and more) straight from
  GPU to GPU and keeps the one-step sums of generated tokens in host memory. Opt-in: `=1` / `=0` and the timed
  choice are unchanged.
- **Checked:** the laptop (`ARC_TP_SIM`, the 4B over 2): `=prompt`, `=1` and `=0` give byte for byte the same logits.
  hibagus is asked to time it.

## 2026-11-19: Lunar Lake and Panther Lake laptops: short prompts without H8 (`ARC_H8_MIN`)

- **Why:** on a1ex4's Core Ultra 7 258V (Arc 140V, issue #60), the 27B on a 480-token prompt ran at 126 tok/s with
  H8 (the Hadamard-rotated int8 prompt GEMMs) and 147 without, and H8 cost accuracy there: KL against f32 0.00117
  (max 0.029, the top token 470 / 480, under 98 %) against 0.00057 (max 0.007, 473 / 480). A 128-token prompt spent
  70 % of its 1.5 s decoding weights for H8. At 4K, H8 stays well ahead (444 against 324 tok/s).
- **What:** on iGPUs with 16-lane XMX (Arc 140V, Arc B390), prompt chunks shorter than 1,024 tokens take the plain
  XMX GEMM; longer ones keep H8. `ARC_H8_MIN=N` moves the threshold (0: H8 at every length, as before); `ARC_H8=1`
  forces H8 everywhere. Discrete cards, the Arc 140T's preset and the 125H (no XMX) are unchanged.
- **Checked:** not on a 140V or B390 here: the numbers above are a1ex4's runs with H8 on and off, which this
  threshold picks between by chunk size. On the laptop's 125H nothing changes (no H8 there). The owners are asked
  for the crossover.

## 2026-11-19: `ARC_XCPU=1` for DeepSeek-V4.1 (opt-in)

- **What:** the CPU now also computes DeepSeek-V4.1's experts missing from the GPU's cache: kernels for MXFP4 (the
  experts of Unsloth's UD-Q8_K_XL), Q5_1 (some of its down projections) and Q8_0, and DeepSeek's clamped SwiGLU
  (`zero/xe2/cpu_experts.h`, `zero/xe2/engine_xcpu.h`). Each kernel gives the exact dequantized values' sums to
  ~1e-8 of the sum of its terms, in the GGUF layout and the expert file's (a test of random rows of 2,304 and 5,120
  values).
- **Checked on the laptop** with a DeepSeek-V4.1 of the real widths and Unsloth's types (random weights,
  `tools/make_tiny_deepseek41.py --real --unsloth --q5_1-down`), its experts streamed through a 0.75 GiB cache with
  the RAM tier on: the CPU computed 1,067 of the generated tokens' experts at 0.135 ms each, the copies in the
  background raised the cache's hits from 25 % to 84 %, and KL against the f32 reference over 160 tokens was 0.0572
  against 0.0578 without it (that model's own level: random routers with many near ties). No faster on the iGPU,
  which reads RAM directly (44.5 against 47.0 tok/s): it is for cards on a PCIe link. Off, the logits are byte for
  byte as before.
- **One model over several GPUs: with `ARC_XSPLIT_TP=1` too** (a test switch). It lets a split model run a token's
  cached experts before its missed ones arrive, which `ARC_XCPU` builds on; that was off for split models since logits
  changed from run to run with it (QUEUE F30). On the laptop (`ARC_TP_SIM`) F30 did not come back: Flash Next over 2
  with 3 GiB caches gave the same logits run to run and the same as with it off, with the expert table in host memory
  or its GPU copy; the DeepSeek model over 2 the same KL with it on (0.05696), and 0.05735 with `ARC_XCPU=1` as well.
  Real cards will say whether it holds there.

## 2026-11-19: `runz --bench-batch` checks batched decoding against each conversation alone on one GPU too

- **What:** `runz --bench-batch N` (several conversations' next tokens in one pass, as `serverz --slots` does) only
  timed it on one GPU; the split-model form also checked the logits. Now both do: 8 greedy steps of every slot in
  one pass against each slot alone, compared byte for byte; where they differ, the number of rows, the largest
  difference and how often the top token agrees. It also says so when a model has no batched decoding.
- **The laptop's iGPU, 4 slots, all bit-identical:** together against one slot alone, 4B 58.8 against 20.8 tok/s
  (2.83x), 27B 17.0 against 5.3 (3.19x), Flash Next IQ3_S (experts streamed) 15.1 against 8.2 (1.84x), Gemma 4 26B
  38.9 against 19.2 (2.02x). Split over 2 / 3 / 4 "GPUs" on the one iGPU (`ARC_TP_SIM=1`, correctness only): the 4B,
  the 27B and Flash Next bit-identical at every count (the 27B's 4 slots 3.18x / 3.15x / 3.04x; Gemma 4 cannot be
  split yet). No discrete card has run it yet: the testers are asked to.

## 2026-11-19: A770: a 35B-A3B token's missed experts read their table from the GPU (issue #56)

- **On an A770 the 35B-A3B wrote corrupted text when its experts were streamed** (skipzx-lab, issue #56, Linux): its
  logits changed from run to run from the 6th-12th token on, `ARC_XSPLIT=0` gave the right text, and a B60 with
  the same binary was right either way. A token whose experts are partly missing runs the cached ones first, while
  the others are copied in (`ARC_XSPLIT`); the missed experts' entries in the expert table, which lives in host
  memory, are written just after the cached experts' kernels read the same row. The missed experts' kernels now read
  a copy of that finished row in GPU memory (`ARC_XSPLIT_TAB`, `zero/engine_moe.h`): the same addresses, so the same
  results bit for bit, for one host wait more per split layer.
- **Default on Alchemist** (8-lane discrete cards); Battlemage and the iGPUs keep the row in host memory, as before.
  `ARC_XSPLIT_TAB=1` / `0` force it on / off; `2` only adds the wait, keeping the row in host memory (a test of which
  part matters).
- **Checked:** not on an A770 yet (skipzx-lab is asked to). On the laptop with it forced, Flash Next IQ3_S streamed
  (the split runs at 87 % hits): logits with `=1` and `=2` byte for byte equal to `=0`, the speed the same (6.9-7.0
  tok/s).

## 2026-11-19: pack and expert-file failsafes: a same-named package, Ctrl+C / SIGTERM, a full disk, sleep, stale .tmp

- **A package of the same name made from another file is no longer overwritten** (B2). Two folders' GGUFs of the
  same file name make the same package folder; `--pack` now reads its `package-source.txt` and refuses, naming both
  files, when it records another one. A folder that records none is packed as before, with a line saying so.
- **Ctrl+C and SIGTERM stop a pack or an expert-file build cleanly** (D1): between two batches, the half-written
  `.tmp` removed, then the signal does what it did before. `docker compose stop` and a pod's deletion send SIGTERM;
  their 60 s grace periods (2026-11-19) now let that cleanup run instead of leaving tens of GB for the next start.
- **A drive without room is refused before anything is written** (S3): the expert file and the package GGUF each
  check their drive's free space (their size + 256 MB), naming both numbers; before, a full disk stopped a build
  after tens of minutes.
- **A `.tmp` left by a build that was killed** (a power cut, SIGKILL) is removed first, with a line giving its size
  (S7).
- **Windows does not sleep while a pack or an expert-file build runs** (S11, `SetThreadExecutionState`).
- **Linux: the source pages a build has copied leave the process at once** (B6, `madvise(MADV_DONTNEED)` per batch
  and per package tensor), instead of staying mapped until the whole GGUF was read, which counted against a
  container's memory limit. Windows already trimmed them per layer.
- **Checked:** Gemma 4 26B Q4_0 packed three times: the expert file and the package GGUF byte for byte the same as
  before these changes (SHA-256); stale `.tmp` files removed and logged; another source under the same name refused,
  the package unchanged. Flash Next IQ3_S (83.6 GB) packed through it in 809 s. Linux: compiled, not run.

## 2026-11-19: Flash Next on a card in a slow slot: the experts missing from the GPU computed by the CPU (`ARC_XCPU=1`, opt-in)

- **Why:** a Pro B60 in a PCIe 3.0 x8 slot spent ~17 ms of each ~44 ms Flash Next token waiting for experts missing
  from its cache: each one is ~2.3 MB copied over the link, ~0.36 ms (skipzx-lab, pull request #55).
- **What:** with `ARC_XCPU=1`, a generated token's missing experts whose records are already in RAM are computed by
  the CPU while the GPU runs the cached ones. The CPU uses the GPU's own int8 inputs, and its results go straight into
  the rows the GPU sums, with no wait for them. The missing experts are still copied into the cache in the background
  for the next tokens; without that the hit rate fell from ~90 % to 38 %. An expert not in RAM yet goes to the GPU as
  before. The CPU code (`zero/xe2/cpu_experts.h`, `zero/xe2/engine_xcpu.h`) is AVX2, for IQ2_S, IQ3_XXS, IQ3_S,
  IQ4_XS, IQ4_NL and Q2_0; a CPU without AVX2, or another type, keeps the GPU path. `ARC_XCPU_THREADS=n` sets its threads (half the logical CPUs by
  default). Not for Gemma 4, DeepSeek-V4.1 or one model over several GPUs.
- **Speed:** that B60, Flash Next IQ3_S, 4K prompt then 256 tokens: 22.5 -> 27.3-28.2 tok/s (+22 %). An A770 in a
  PCIe 3.0 x16 slot gains nothing (Flash Next Coder IQ1_M: 20.0-20.6 -> 18.9-20.1), so it stays opt-in.
- **Accuracy:** not bit-identical when on (the CPU adds in another order): KL over 480 generated tokens 0.0134-0.0157,
  against 0.0141 off. Off, the logits are the same as before, byte for byte.

## 2026-11-19: `serverz --pack` refuses a package as its source

- **`serverz --pack <a package's .gguf>` could destroy the package** (self review, B1). A package's expert tensors
  have no data of their own, so the new GGUF lacked them, nothing was built, and the final rename replaced the
  package's own GGUF with it. On Linux that succeeds even while the file is mapped, and if the original GGUF was
  already removed, the model was lost. Only `zero-server.ps1` refused it; `serverz --pack` and the Linux launcher did
  not. It now stops at once with "is already a package: pack the original GGUF instead", before anything is written
  (checked on the laptop's Flash Next IQ4_XS package: exit 1, the package untouched).

## 2026-11-19: the expert file written from source rows read in order (`--pack`, a MoE model's first load)

- **Why:** packing bartowski's Flash Next IQ4_XS from an external USB disk ran at ~17-80 MB/s, and that disk hangs
  under scattered reads. The expert file's build (`zero/expert_store.h`) converted 32 experts at once, each thread
  reading its expert's rows from the mapped GGUF itself: ~96 small reads at a time across three tensors.
- **What:** a batch's 32 experts are one contiguous range of rows in each expert tensor (gate, up, down; Gemma 4's
  gate_up holds both halves). The build now copies those ranges out of the mapping in one pass, prefetching the next
  batch's ranges while this one converts (`plat::prefetch_mapped`: `PrefetchVirtualMemory`, `madvise` on Linux), then
  converts from RAM on the same threads as before. RAM: one batch of source rows (~85 MB for Flash Next IQ4_XS),
  freed after each layer; if it cannot be had, the build reads in place as before. `ARC_XBUILD_POOL=0`: the old reads.
- **Checked:** `serverz --pack` of Gemma 4 26B Q4_0 from the laptop's SSD, main's build against this one: the expert
  file (12.33 GB) and the package GGUF byte-identical (SHA-256). Time 120 -> 102 s (the second run from a warmer
  cache), then with both warm 102 -> 73 s. The same code writes a MoE model's expert file at its first load, so that
  is faster too.

## 2026-11-19: a 12 GB card's 27B nearly twice as fast: the weights in RAM computed by the CPU, by default

- **`ARC_HOST_CPU` is on by default on discrete cards.** When a model doesn't fit the card (the 27B on a 12 GB B580),
  the matrices kept in RAM are now computed by the CPU for each generated token, instead of being read by the GPU
  over PCIe. d-dorok's B580 (PCIe 3.0, an i9-9900KF), the 27B, two rounds each:
  - 0.49 GiB in RAM (`ARC_HOST_KEEP_GB=0.75`): 7.11 -> 13.70 tok/s (a step 140.6 -> 72.6 ms);
  - the default room (0.85 GiB in RAM): 4.54 -> 11.88;
  - a 4K context (1.02 GiB in RAM): 3.90 -> 10.27.

  The prompt is the same or faster (the 512 prompt 836 -> 1,022 tok/s). llama.cpp SYCL on the same card: 11.4. The
  cost is RAM: ~1.1 bytes per weight of those matrices (~0.55 GiB at 0.49 GiB in RAM). The KL is the GPU path's or
  lower (the laptop's 4B: 0.0014-0.0017 against 0.0034). iGPUs keep it off: their GPU reads RAM at full speed.
  `ARC_HOST_CPU=0` turns it off; `=1` forces it. Issue #37.
- **Measured, not changed:** `ARC_BATCH=64` on that B580 under Linux, the 4B 93.57 -> 92.87 and the 9B 56.80 -> 56.47
  tok/s. It stays an Alchemist-on-Windows default. The 9B's GEMVs on that card: with the reads alone
  (`ARC_GV_PROBE=1`) as slow as the real kernels, with the decode alone (`=2`) 20-30 % faster. Its access pattern is
  the limit (plan item G6).

## 2026-11-19: `runz --kl-ref` shows where the top token flips (`ARC_KL_FLIPS=1`)

- **With `ARC_KL_FLIPS=1`, every KL path of `runz --kl-ref` prints each position whose top token is not the
  reference's**: the reference's top two tokens, their margin in log-probability, and where our pick stands in the
  reference. It works on one GPU and with `--gpus`, for prompts and `--kl-decode`. It shows whether a missed top token
  is a near-tie or a real miss. Flash Next IQ3_S on the 3,584-token prose prompt, the laptop: default 239 / 256 (KL
  0.0091, max 0.063), precise 240 / 256 (0.0060, max 0.069); most flips have margins under 0.1 (e.g. 11.75 % against
  11.74 %), so precise mode's ~15-bit activations do not fix them.
- **Compact f32 references for `--kl-ref`** (`bench/prompts/refs/`, `.izkl`): each position's top 512 log-probs and the
  probability left over, ~1 MB a prompt instead of ~250 MB, so they ship in the repository and the packages. The top
  token and the margins are exact; the KL is ~2 % low (the rest taken as one bucket: Flash Next's prose 0.00894
  against the full reference's 0.00914). `ARC_KL_PACK=out.izkl runz <model> --kl-ref full.bin` makes one. The first:
  Flash Next GSQ-RCO IQ3_S on `qwen-prose-3584.ids.txt`, so a card owner can measure Flash Next's accuracy without
  the hours of the 125B's CPU reference.

## 2026-11-19: Alchemist's codebook GEMVs one row a sub-group

- **The A770 / A750 / A580 run the one-token GEMV of the codebook and IQ4 / Q6 types with one row per sub-group**
  (ARC_GVROWS=1's choice; 2 or 4 before, by type). An A770, the 27B's `--prof-gen` over 32 tokens: `gemm_down`
  395.7 -> 321.2 ms, gate 284.4 -> 273.0, up 280.5 -> 272.7, qkv 109.7 -> 104.4; 2 rows and 4 rows were slower
  (TheUniKian, issue #45). **Only where the kernels are not batched** (Alchemist on Linux): a second A770, two
  rounds, unbatched 12.62 -> 13.20 tok/s (+4.8 %), with `ARC_BATCH=64` (the Windows default) 21.40 -> 21.19 (-0.6 %).
  With batching the step is not bound by the kernels' time, and the profiled kernel times (which run unbatched)
  overstated it (hansong80). So on Windows the A770 keeps the rows it had. Bit-identical: a row's sums do not
  depend on its sub-group (the laptop's 8-lane GEMV gives the 27B's logits unchanged with ARC_GVROWS=1). iGPUs and the
  B-series are unchanged. `ARC_GVROWS=N` still sets it.
- **Measured on the same A770, not changed yet:** its XMX probe with the data in L1 reaches 37 % of the 231 TOPS peak
  with the 32 x 16 tile its preset uses (38 % with the DPAS alone), and 54 % with 32 x 32. Its FFN prompt GEMMs run at
  the same 37 %. But in the model 32 x 32 is slower: the 27B 4K 1,227 -> 965 tok/s (TheUniKian), and the full
  sweep (hansong80) has 32 x 16 near the best at 4K / 16K (WGX 4 +0.8 %), 16 x 16 at 128 registers +3.9 % at 512
  tokens only. The tile stays. At 16K, attention is 13.6 % of the A770's prompt: the 8-lane XMX attention (A6) is
  worth more there than any tile.

## 2026-11-19: `runz --bench-pp` warms the generation kernels up before timing them

- **`--bench-pp`'s `tg` line no longer includes the generation kernels' first-use cost.** Its warm-up ran a prompt
  pass only, so the first generated token compiled the one-token kernels inside the timed run. On a dense model that
  was tens of ms. On the 35B it was seconds: a B580's step 0 took 4,225 ms against a 12.6 ms median, tg128 21.5 tok/s
  for a ~79 tok/s steady state (tenken, issue #53). The bench now runs the server's warm-up first. The laptop's 35B:
  the first step 55.8 ms against a 51.9 median. Earlier MoE `tg` figures from `--bench-pp` read low by that one step;
  the `tg steps` median was right all along.

## 2026-11-19: serverz listens on 8090 by default, as everything else

- **`serverz` started without `--port` now listens on 8090** (8080 before), the port zero-server, both launchers,
  Docker, the README and USAGE already used. The launchers always pass the port, so they are unchanged; only a bare
  `bin\serverz.exe -m ...` moves. `--port 8080` keeps the old one. `scripts\remote-tunnel.ps1` falls back to 8090
  too; docs/server.md and zero-pi's help say 8090. (The launcher review of 2026-11-19, docs/launcher-research.md
  section 7.)
- zero-server's help lists the `g31` shortcut (the server knew it), and says `g26` is a file `pull` does not fetch.
- **`serverz --help` is a short page:** the ten options most starts use, three examples, and where the rest is.
  `serverz --help all` (or `--help-all`) prints the whole text as before (136 lines). Started without a model it
  prints the short page and exits 1, as before.
- **The Windows launcher (`zero-launcher.cmd`):**
  - The window fits the screen: its size is clamped to the work area, so at 150 % on a 1080p or 1200p laptop Start /
    Stop no longer sit below the edge.
  - Ticking "reachable from other computers" shows the addresses other computers use and that the server has no
    password.
  - Plain labels: the command-line names (`-NoMtp`, `-NoStream`, `-Precise`, `-Whisper`, `-Asr`, `--no-swap`) moved
    into tooltips, "Id (Pi /model)" became "Model id", "Resident W8 weights" became "Decoded weights kept".
  - MTP drafts and Accuracy moved to the advanced view; the test-only "f32 attention" left the window (a preset
    that sets it still does).
  - Precise mode's tooltip has Flash Next's current default KL (0.0091 on prose, not 0.0105).

## 2026-11-19: the wide-tile GEMM's 2D stores kept where a compiler fuses their add

- **`gemm_xw`'s output in 2D blocks is no longer dropped when it misses the start check by a rounding** (hibagus,
  PR #51). On a Data Center GPU Max 1550 (driver 25.18) the 2D form failed in the add and split-K modes only, by
  1-6 ulp. That driver's compiler fuses the 2D epilogue's `product + old` into one multiply-add, and gemm.cl's not.
  The check now tries the 2D form once more with the product rounded before the add (`-DXW_C_RND`), and keeps it if
  it then matches gemm.cl bit for bit. Max 1550, the 27B: 4K prompt 2,460 -> 2,641 tok/s on one stack, 512 tokens
  1,748 -> 1,939, `--gpus 2` 3,260 -> 3,375; logits identical. Where the 2D form passed already, nothing changes.
  The Arc B390 and Pro B65 logs failed the same two modes, so they may gain too. `ARC_GEMM_XW_DIAG=1` prints the
  first differences and their size; `ARC_GEMM_XW_C_RND=1` from the start, `=0` never.

## 2026-11-19: `ARC_HOST_CPU=1` (opt-in): weights kept in RAM computed by the CPU, not read over PCIe

- **For cards too small for the whole model** (the 27B on a 12 GB B580): the matrices that stay in host memory are
  read by the GPU over PCIe on every generated token. On d-dorok's B580 (PCIe 3.0, 0.49 GiB in RAM) that gives 7.1
  tok/s, where llama.cpp runs the layers it cannot fit on the CPU and makes 11.4 (issue #37). With `ARC_HOST_CPU=1`
  the CPU computes those matrices for one token instead (`zero/xe2/engine_hostcpu.h`). Each is converted once at
  load to int8 with a scale per 32 values, ~1.1 bytes a weight of extra RAM. Its GEMV runs on the CPU's cores
  against the GPU's int8 activations; only the vectors cross the bus. One kernel for every weight type: AVX2,
  SSSE3 (Ivy Bridge, older AMD, built with `build.sh` there), or plain C.
- **Accuracy:** KL-checked, not bit-identical. The laptop's 4B token by token against f32: 0.00138 / 0.00156 /
  0.00174 with 1 / 2 / 4 GiB on the CPU, against 0.00336 all on the GPU. The 27B with 0.5 GiB gives the same 48 greedy
  tokens.
- **Speed:** to be measured on a B580. On the laptop the GPU reads host memory at full speed, so the CPU can only be
  slower there (27B 5.03 -> 4.22 tok/s). Prompts and 2-8 row passes (MTP) still read those weights on the GPU.

## 2026-11-19: Flash Next's default mode at KL under 0.01

- **Flash Next keeps its hyper-connection mixer rows in BF16 by default**, as the file has them, instead of
  requantizing them to Q8_0 (the user's choice). The default mode's KL against f32 on the laptop: 160 code tokens
  0.0153 -> 0.0046 (same top token 95.0 -> 96.9 %), token by token 0.0283 -> 0.0083 (95.6 -> 98.8 %), 3,584 tokens of
  prose 0.0105 -> 0.0091. The maxima: 0.555 -> 0.126, 2.533 -> 0.189, 0.161 -> 0.063. The same top token is at
  98.8 % token by token, but 96.9 % on the 160 code tokens' prompt and 93.4 % on the prose, under the 98 % rule: the
  prose's misses are near-ties where llama.cpp disagrees too, and the code prompt's are what F3 / F5 are for. The cost: 0.73 GiB more read each token, taken from the expert cache (14.50 -> 13.76 GiB on
  the laptop); a 2,048 prompt 138 -> 116 tok/s, generation 7.7-8.0 -> 7.4 tok/s here. On a B70 the extra read is about
  3 % of a step. F2 (the mixer GEMMs in BF16 on XMX) is meant to take the prompt cost back on discrete cards. `ARC_FN_HCBF16=0` gives
  the Q8_0 rows of before. Precise mode is unchanged (KL 0.0017 / 0.0022 / 0.0060). `--ctx auto` works Flash Next's
  context out again (its key now says which rows); other models keep theirs.

## 2026-11-19: Linux builds for CPUs without AVX2

- **`build.sh` on a CPU without AVX2 / FMA builds for that CPU** (`-march=native`) and says so, instead of a build
  whose start-up check stopped it (ThatGuy-Bob, issue #50: an E5-2697 v2, Ivy Bridge, with an A770 / A750). The
  engine uses no AVX2 code of its own; its CPU side works on what the compiler gives it. `src/cpu_check.h` on Linux
  now checks the instructions the build was compiled for, not AVX2 always. `INFERZERO_MARCH=<arch>` picks another
  target. The release packages are unchanged (AVX2 / FMA / F16C).

## 2026-11-19: setup's 35B 2-bit GSQ install fixed

- **`setup.cmd` with `35b-gsq` failed after its download** ("Cannot find drive. A drive with the name '@{key=4b; ...'",
  gee456, issue #49). setup kept the models folder in `$arcModels`. PowerShell names ignore case, so the shared model
  list's `$ArcModels`, loaded just after, replaced it, and the step before the conversion made a folder named after
  the list. The folder now has a name of its own. The download is kept, so running setup again converts it.

## 2026-11-19: self audit of 2026-11-18's changes

- **`ARC_HOST_KEEP_GB` decides again whether a dense model is tight on a discrete card**, as before 2026-11-18. The
  automatic room had left it only the share of the weights kept in RAM, while "tight" was always decided by the old
  2.5 GiB line. So `=4` with a model under that line kept every weight on the card, and `=0.5` with a model just over
  it gave 1,024-token chunks and nothing in RAM. Without the switch nothing changes.
- **Resident weights' 4096-token prompt chunks now reach 12 GB cards.** The line was 12 GiB, and a "12 GB" card
  reports ~11.3 GiB (a B580: 11.33), so only 16 GB cards got them. It is now 11 GiB. iGPUs are unchanged.
- **Security:** a page of another local server could send a chat request naming a saved audio file. Whisper wrote
  that file as text before the check that refuses saved files to such pages, so the transcript reached the page in
  the answer. The check now runs before Whisper.
- **serverz:** a package made while the server runs (`zero-server pack`) is found by name. The model-list fingerprint
  did not look in the packages folder, so the request failed until a restart. The fingerprint also reads the model
  folders only as deep as the scan does: an extra folder such as a drive's root was walked whole, under the server's
  lock.
- **Flash Next `-DHC_UPQ`:** the last work-group of a superblock now reads the others' values behind device-scope
  release and acquire fences. Before, only work-group fences ordered them, and the other work-groups may run on other
  Xe-cores. The logits are the same bit for bit on the laptop. `ARC_HCF_ROWS=64` is refused (16 is used): its rows
  took the whole 64 KiB of local memory.
- **Image encoders:** the Qwen3-VL position table's rank is checked before it is read. Gemma 4 and Qwen3-VL patch
  weights are checked against 3 x patch x patch, and Qwen3-VL's second patch weight against the first. The f16 fallback
  of 2026-11-18 covers every model that sets `hp.qwen3`, so every dense Qwen3-VL model unless `ARC_Q3_Q2=0`. Its
  comment said only Flash Next `--precise` and a qwen3 model given such a projector.
- **Launcher:** the Get models dialog counts the memory of an Arc Pro B65 and of the laptops' Arc A-series (A370M to
  A770M). Their names did not match, so only the RAM was counted.
- **Small:** the IQ tables' GPU buffer is made once. A second kernel build (H8 off after its checks) leaked the first
  until the engine ended.
- **Text:** the help (runz, serverz, zero-pi) and docs/server.md say 3 MTP drafts for the 27B on B-series cards, as
  the code does since 2026-11-18. Comments on `ARC_H8_NORM` (on by default on discrete cards) and on
  `ARC_TP_EVSUM=1` corrected: under that switch a context overflow loads the split model again.
- Checked: the 4B and 27B logits bit-identical to the build before (`--dump-logits`, 64 tokens); Flash Next too;
  the Linux build.

## 2026-11-19: `--gpus`: the host staging buffers sized at load

- **A split model no longer fails at its first long prompt for want of pinned host memory** (hibagus, PR #48). Each
  GPU's staging buffer (the bounce buffer for host copies) started at 4 MB and grew on the first prompt with a
  larger input, on every shard's thread at the same moment. With 4 Data Center GPU Max 1550 stacks, that
  `zeMemAllocHost` failed now and then (7 of 56 runs of a 512-token 27B prompt) with ~1 TB of RAM free. The buffers
  are now sized at load to a prompt chunk's input, one GPU at a time (80 MB a GPU for the 27B at chunk 4096): 0 of
  40 failed. If that allocation fails, the load throws and the server loads the model on one GPU, as for the shards'
  other allocations. The results are the same (a bounce buffer). The RAM is the same as after a first long prompt
  before. `ARC_TP_STAGE_PRE=0`: as before.

## 2026-11-19: the `--ctx auto` memory line's "kept free", an Arc Pro B65 on the site, Docker tested

- **serverz's `memory (--ctx auto):` line showed 1.17 GiB kept free**, a figure of an older plan, while the plan keeps
  `ARC_DRIVER_RESERVE_GB` free (0.5 GiB by default). So its "left" read 0.67 GiB too low: -0.65 on a B580 that had
  ~0.02 left (tenken, issue #40). The context chosen was right; only the line (and `/metrics`' `keep_free`) was wrong.
- **Docker:** the image from `docker/` ran on Unraid with an Arc B580, without `ipc: host` or `privileged` (tenken,
  issue #40). The Kubernetes file is still untested.
- **Site:** an Arc Pro B65 (32 GB, Linux, release .08; teodortomas, issue #47): the 27B 4K prompt 1,735 tok/s,
  generation 21.6, 46.7 with MTP.

## 2026-11-18: Alchemist on Windows: kernels sent in recorded lists, the 27B's generation +58-70 %

- **`ARC_BATCH=64` by default on Alchemist (A770 / A750 / A580) on Windows.** Each kernel appended to the GPU's queue
  on its own cost 33-44 us there (`replay_probe`), against ~2.5 us in a recorded list. The 27B makes 837 launches a
  token, so ~19 ms of a 73 ms step was the GPU waiting. Two A770s, 27B generation, `--bench-pp 128 --n 64`:
  12.67 -> 21.58 tok/s (78.6 -> 46.1 ms a step, hansong80) and 14.33 -> 22.66 (69.4 -> 43.8 ms, TheUniKian, issue
  #45). The logits are the same bit for bit at 0, 16, 64 and 256. `ARC_BATCH=0` turns it off. Other GPUs are
  unchanged: a Pro B60 gained nothing from it (2026-11-12). The 35B-A3B on an A770: 24.87 -> 42.00 tok/s, the same
  logits (hansong80).
- **MTP on top of it:** a code answer of 95 tokens, 21.71 / 23.06 tok/s plain, 30.14 / 31.31 with MTP (50 % of
  the drafts accepted, 3.06 tokens a pass). In `--bench-pp`'s synthetic prompt few drafts are accepted, so MTP
  loses there (21.32 plain, 20.47 MTP): that is the prompt, not the batching (855 launches and 5 host waits a token,
  2.4 us a launch). `runz --bench-pp` now says so when it is given `--mtp`: its generation line never drafts.
- **Measured:** an Arc 140T's 27B 4K prompt 405 tok/s on release .07's defaults, `ARC_GEMM_XW_LOCK=1` 387 (stays
  off). An A770's `ARC_H8_NORM` off / on: 1,210 / 1,223 tok/s, it stays on.

## 2026-11-18: `--npu on` warns where it costs the GPU its H8 prompt path

- **A line at load when `--npu on` turns off H8 on a GPU where H8 is the default** (discrete cards, the B390, the 140T
  preset): the GPU alone is likely faster there. An Arc B390's 27B 4K prompt ran 613-628 tok/s alone and 193-330
  with the NPU at every share from 0.12 to 0.5 (gee456, issue #31; docs/xe2-tuning.md, section 15). A log line only:
  nothing else changes.

## 2026-11-18: IQ3T reads ahead, Flash Next precise mode's 32-row fix, DeepSeek Engram as llama.cpp

- **`ARC_IQ3S_TILE=1` v2 (opt-in):** the planar IQ3_S GEMV now issues every row's loads of a pair before decoding
  any of them. With `GEMV_PF` / `GEMV_DB` (on by default on discrete cards) it also loads the next pair while this
  one decodes, as the default path does. The first form waited for each row's loads in turn: a Pro B70's 27B was
  35.24 -> 32.7 tok/s (issue #27). Bit-identical on the laptop's 27B: generation, MTP, H8, the 140T preset, and
  with `ARC_GEMV_PF=1` / `ARC_GEMV_DB=1` forced on. The laptop's speed is unchanged (5.52 against 5.46-5.48 tok/s,
  no read-ahead there); the B70 decides.
- **Flash Next, `ARC_HCF_ROWS=32` / `64` now exact:** the f32 mixer GEMM's store loop wrote only the first 16 rows
  of a work-group. Now 32 rows are bit-identical to 16. The default stays 16: on the laptop, precise mode's 2,048
  prompt was 91.6 / 90.4 tok/s at 16 and 75.7 / 75.1 at 32.
- **DeepSeek-V4.1's Engram hash as llama.cpp's:** once a shift reaches the sequence start or a token outside the
  map, every longer shift uses the pad id too (before, only that one shift did). The f32 reference
  (`tools/ref_forward`) changed the same way. The tiny test model, 300 tokens, against the reference: KL 0.00208.
  Text without such a token inside it gets the same rows as before.
- **H8 turned off after its kernels were built** (an XMX check failed, or the 140T preset without XMX): the
  float copy of the activations is dropped and the kernels are built again without it. The laptop's 27B with
  `ARC_140T=1` gives logits bit-identical to the default.
- Measured, not kept: `ARC_XPRED` (the next layer's experts guessed from this layer's input and read from the SSD
  early). Flash Next on the laptop went 8.39 / 8.20 -> 7.43 / 7.40 tok/s: 27 % of the guesses were used, and the
  hit rate fell from 94.4 to 91.3 %. Removed.

## 2026-11-18: Flash Next's mixer quantizes its own output, one launch fewer per mixer

- **`hc_up1` quantizes the block input itself** (`-DHC_UPQ`), instead of a separate `quant_rows` launch after it: 97
  launches fewer a Flash Next token (48 layers x 2 mixers + the last). Each 256-value superblock is quantized by the
  last of its 16 work-groups to finish (an atomic count, nobody waits), with the same `quant_store16` on the same
  floats, padding rows included. Bit-identical: the default and precise modes' generation and MTP's 2-8 row verify
  passes, `--dump-logits` with and without. The laptop, one pair of runs: 6.08 -> 7.75 tok/s generation (this
  laptop's noise is large; a card's measurement decides). `ARC_HC_UPQ=0`: the separate launch.
- Test switches for measuring Flash Next's error part by part (the plan's F1), all off unless set:
  `ARC_FN_HCBF16=1` (the HC mixers' rows as the file has them), `ARC_FN_AB32=1` (DeltaNet's alpha / beta in f32),
  `ARC_HCF_ROWS=16 / 32 / 64` (the rows per work-group of the f32 mixer GEMM in precise mode; 32: its time 3.74 ->
  2.30 s of a 2,048-token prompt, the prompt 84.5 -> 88.2 tok/s, but not bit-identical, so 16 stays until its KL is
  measured).
- runz `--mtp`: the per-phase time line (`MTP time`).

## 2026-11-18: `runz --mtp` warms up the verification kernels first, and says where an MTP step's time goes

- **The first `runz --mtp` run after an update no longer compiles inside the timed generation.** The server already
  built every draft count's drafting and verification kernels before serving (`warm_up_once`); `runz` warmed up
  one plain token only. So the first MTP run after a build looked several times slower than plain: the laptop's
  35B 4.6 tok/s with MTP against 21.3 plain, ~35 after; Flash Next 1.94 against 4.42, 7.74 after. A Pro B70's 27B
  ran 8.4-8.7 tok/s in its first MTP round (issue #27). Its Flash Next drop from 38.55 to 5.44 with MTP was most
  likely the same. Logits bit-identical (the 35B with `--mtp`, before and after).
- **A new line after an MTP run:** `MTP time: drafting X ms, verification Y ms (Z ms a pass), verify_done W ms`.
- Measured on the laptop with the kernels built: the 35B (every expert cached) 21.2 tok/s plain, 32.7-35.3 with
  MTP (a verify pass of ~6 rows 85-90 ms, ~1.9 plain steps); Flash Next 6.71 plain, 7.74 with MTP. The 2-8 row expert
  kernels already read each distinct expert once for all the rows of a pass (the plan's G2 "union read").

## 2026-11-18: discrete cards: the norm and the H8 rotation in one kernel, 3 MTP drafts for the 27B

- **`ARC_H8_NORM` on by default on discrete cards** (it was on in the 140T preset only). A Pro B70's 27B 4K prompt
  2,890 -> 2,972 tok/s: `h8_act` 88.4 -> 60.3 ms, the norm 69.7 -> 60.0 ms, hashes equal (joshdev-de, issue #27,
  7368768). The B60's no gain of 11-14 was before the 128-register default. `ARC_H8_NORM=0` turns it off. iGPUs
  unchanged.
- **3 MTP drafts a step for the 27B on discrete cards** (4 before): the same B70, a code prompt, drafts 2 / 3 / 4
  58.2 / 59.8 / 57.5 tok/s, accepted 75.0 / 70.6 / 60.4 %. The 4th draft is accepted too seldom to pay for its
  verification. `--mtp-drafts N` still sets it.
- Measured, not changed: `ARC_GDN_L1PF=8` no gain (2,893); `ARC_IQ3S_TILE=1` slower on the B70 (35.24 -> 32.7 tok/s
  generation, every FFN GEMV slower), so it stays off. The B70's `gpu_bench`: memory read 603 GB/s, INT8 XMX
  366.6 of 367 TOPS.

## 2026-11-18: a request naming a model the server doesn't list no longer waits for a rescan

- **serverz:** a request whose `model` is not in the list (a benchmark's or a client's own name, `gpt-4o`) rescanned
  every model once a minute, and the request waited for it. The rescan parsed every GGUF header again and, for a
  model that nearly fills the card, repeated its trial loads. A benchmark saw seconds of apparent prompt time now
  and then (ThatGuy-Bob, issue #39). Now the folders are only listed (paths and sizes), and the models are scanned
  again only when that changed (a download, a file added, removed or packed). The model list's context figures are
  kept for the process. The laptop, 4B, a `gpt-4o` request: first 7.9 s, one a minute later 1.67 s; now 0.49 and
  0.36 s, as any request.

## 2026-11-18: every doc and help text brought up to date; a guide for contributors

- **CONTRIBUTING.md (new):** where the speed is still missing on each card, measured (the Arc 140T's prompt GEMM at
  ~33 % of its XMX peak, a B70's prompt GEMMs and generation at ~62 %), how to measure a card with one script, how to
  build, and the rules a change is checked against. Issue templates for hardware results and bugs.
- **Help texts:** runz, serverz, gpu_bench, xw_peak, zero-server.ps1 and zero-pi.ps1 checked option by option against
  their parsers: the Alchemist and B390 defaults, `--chunk`, `--mtp-drafts` (2..7, 4 on B-series cards), `--gpus`
  for DeepSeek-V4.1, `--expert-ram-gb`'s caps on split models, `--mtp-model`; precise mode's KL as measured last
  (0.0105 -> 0.0060 at 3.5K tokens; serverz and the scripts still said 0.0186 -> 0.0127, a measurement before PR #21).
- **User docs** (README, USAGE, features, install, server, models, remote access, the website's text): Alchemist and
  the B580 among the supported cards with their results, the B60 / B70 / 140T numbers of the latest releases, the
  four-engine web search, the Docker and Kubernetes files (untested), BF16 MoE files refused, Flash Next's Q8_0 MTP
  head and `--mtp-model`, the 35b-gsq conversion without Python.
- **Hardware docs:** docs/xe2-tuning.md opens with a table of each switch's default per GPU kind (B-series, B390 /
  Lunar Lake, 140T, Alchemist, the 125H), read from the code, with the switches it lacked; docs/multi-gpu.md a switch
  table and the RAM tier's limits; docs/architecture.md's source layout and AGENTS.md's map rebuilt against the tree.
- `runz`: the pipelined sums' count printed with the right format (a compiler warning).
## 2026-11-18: `ARC_IQ3S_TILE=1`, opt-in: the 27B's IQ3_S rows repacked for the one-token GEMV

- **For a B70 generation A/B** (plan G5, docs/arc-plan-2026-11-17.md). A dense matrix's IQ3_S rows are repacked once
  at load, in place, as planes in pairs of superblocks: the same bytes in another order, no extra VRAM or RAM. The
  one-token GEMV then reads each lane's bytes with block reads and no local window. Every other reader knows the
  layout (`decode_w8_sb` / `_sl`, `h8r_decode`, `gemv_mt`, `gemv_gu`, the NPU's range decode). Experts are never
  repacked.
- Bit-identical: on and off, and off against the build before (the laptop's 4B and 27B, `--dump-logits`). The
  laptop is bandwidth-bound: generation 4.13 / 4.49 tok/s off, 4.34 / 4.57 on, alternated, within its noise. The B70
  is decode-bound, where the repack is meant to help (its FFN GEMVs at ~62 % of the bandwidth).

## 2026-11-18: the model list no longer logs "--ctx auto" as if the model were loaded again

- **`serverz --ctx N`:** the model list (`/v1/models`, read when the web UI opens) works out every model's
  automatic context for the picker, and logged it as "--ctx auto: ... tokens", which read as the loaded model's
  context being replaced. It was not: the model kept its `--ctx` (`/props` n_ctx 8000 after the list and a chat,
  `-c 8000`). Those lines now say "model list: ... would get ..." and are debug-level (ThatGuy-Bob, issue #39).

## 2026-11-18: the rest of the review's fixes

- **A hostile PDF** (which `web_fetch` can bring in from a page) no longer fills memory through its fonts. A
  ToUnicode entry keeps at most 32 UTF-16 units, each font's maps and the text they expand to are charged to the
  document's work budget, and once that is spent a font builds no maps. One code mapped to 1 MB, repeated in a 1 KB
  content stream, gave a TB of text; a thousand fonts sharing one `/W` array built ~50 GB of maps.
- **The server:**
  - a page of another local server (allowed the model API) can no longer name the user's chats, transcripts or
    saved files in a chat request (`file` parts, `/files/` references), whose text the answer would show it;
  - a missing `/files/<id>` reads the chat folders again at most every 2 s (any web page could load it in a loop);
  - an MCP server started through a `.cmd` / `.bat` gets an argument with `& | < > ^ ( )` quoted
    (`npx mcp-remote https://h/sse?a=1&b=2` ran `b=2` as a second command);
  - Anthropic streaming reports the prompt's tokens in `message_delta` (it said 0);
  - an HTTP body of many small chunks, and slow headers, no longer cost quadratic time;
  - an audio upload named without an extension no longer takes the whole name as its format.
- **Files and formats:**
  - a GGUF tensor must be whole blocks in every row, as ggml requires;
  - Whisper's `model.bin`: every variable's shape is checked against its bytes, and the f16 copies no longer read
    64 bytes past the variable; conv1's padding is checked against the mel bins;
  - Gemma 4 and Qwen3-VL image encoders, Gemma 4 audio: the position tables, patch weights, output projection and
    depthwise convolution are checked against the widths the kernels use;
  - a Word template unpacks to 512 MB at most; an audio file's gaps add an hour of silence at most;
  - a saved conversation with a negative position is refused.
- **Chat template (Qwen):** a conversation that starts with a tool message opens its user turn.
- **The Qwen3-VL image encoder** runs in f16 where the engine runs two int8 passes of its own (Flash Next
  `--precise` with `ARC_VIT_Q2=1`, a qwen3 text model with a Qwen3-VL mmproj), which wrote past its buffer.
- **Test switches** clamped to what the buffers hold: `ARC_ATTN_DEC_SG`, `ARC_QWEN_DS_S`, `ARC_MOE_GR_GU`,
  `ARC_MOE_GR_DN`, `ARC_MOE_GR_DN_S`. The multi-GPU sum counter is 64-bit.
- Checked: the 4B and 27B bit-identical to the build before; Flash Next loads and answers; the 4B's image encoder
  and Whisper large-v3 load and answer; `test_doc_read` passes; a foreign page's file part 403, its plain chat 200.

## 2026-11-18: the automatic room beside a dense model's weights, measured on a B580

- **A dense model that nearly fills a discrete card keeps fewer of its weights in RAM.** d-dorok swept
  `ARC_HOST_KEEP_GB` with the 27B on an Arc B580 12 GB at 4K (issue #37): room 2.5 GiB (the old rule) 2.24 GiB of
  weights in RAM, 1.94 tok/s generation; 1.25: 3.98; 1.0: 5.03; 0.75: 7.08 tok/s, prompt 1,606 -> 1,877 tok/s,
  no error; 0.5: the prompt fell to 701 tok/s (the card over its memory). Its buffers were 1.56 GiB.
  - The estimate now takes the KV cache as allocated (Qwen: int8 K and V with their scales, a third of the 6 bytes
    a value it counted);
  - and it fills the card's whole reported memory: the driver's 0.5 GiB reserve is not kept a second time (the
    card had 0.3 GiB more than it reports, and the estimate is ~0.15 GiB high).
  - For that run: ~0.95 GiB of the weights in RAM, between the measured 1.25 and 1.0 points (~4-5 tok/s), 0.7 GiB
    short of where the prompt fell. `ARC_HOST_KEEP_GB=0.75` is the measured best for 4K. Whether a model counts as
    tight is unchanged.
- **Linux launcher:** Ctrl+C stops the server again. A background command of a non-interactive shell starts with
  SIGINT ignored, so the INT the launcher passed on never stopped `serverz`; it now passes TERM (d-dorok).

## 2026-11-18: fixes from a review of the kernels, the failsafes and the headers

A review of every kernel, the multi-GPU failsafes and the `.h` files, each finding checked in the code first. The
iGPU path is bit-identical to the build before (4B and 27B, `--dump-logits`, every prompt and generated position).

- **A dense model that nearly fills a discrete card** (today's automatic room, `plan_tight`):
  - whether it counts as tight is decided by the old rule again. The new, smaller room was worked out for a tight
    model's buffers (1,024-token chunks), but deciding by it let a model just under the old line come out not
    tight: every weight on the card and 4,096-token chunks, out of memory. It also changed with the context, so the
    server's `--ctx auto` probe and the real load could disagree;
  - the room now only says how many of a tight model's weights go to RAM. It also counts the just-in-time staging
    of every weight role, the layer-major residual, the asked `--chunk`, the MTP check's state, and the server's
    three state snapshots per slot. For the 27B on a 12 GB card at 4K, `runz` keeps ~0.4 GiB more of the weights on
    the card than the old 2.5 GiB rule; `serverz` keeps what the old rule kept, which is what it allocates.
- **Multi-GPU, `ARC_TP_EVSUM=1` (opt-in):** a shard that fails releases its events at once. Before, GPU 0, whose
  waits have no abort, stayed parked on them until the time limit, and the model faulted. A model held after a
  fault releases them too, so the server's other users of GPU 0 (speech to text) are not left behind them. A
  failed pass after such a release always loads the model again.
- **The gemm_xw start check:** a GPU that hangs during it is reported as a hang, as in the other checks, not as
  "the kernel differs", which turned gemm_xw off for the whole process.
- **The XMX start check** frees its buffers on every way out (they stayed for the process).
- **Flash Next's sparse attention:** a query whose selected blocks hold none of its keys gets 0, not NaN.
- **Two-pass experts (Gemma 4, Flash Next `--precise`):**
  - `ARC_G4_ONE=1` on an expert model no longer builds a broken kernel or doubles gate and up;
  - a prompt chunk that `moe_rg` cannot take (`ARC_MOE_TM`, `ARC_MOE_RG_MIN`, an expert width not a multiple of
    64) now runs both passes through the fused per-tile kernels, not one pass silently.
- **A malformed model file** now gives an error instead of a crash: Flash Next PLE hash columns past the table, a
  vision or audio encoder with 0 heads.
- **The server:**
  - special tokens in a bare string inside a content array are made plain text, as in a text part;
  - a `tool_choice` naming a tool that is not in `tools` asks for any tool. Before, no call could pass, so every
    token scanned the whole vocabulary until the context was full;
  - a stop sequence is found when a long token runs past it;
  - tool-call ids carry their own request's number (two requests at once on `--slots` gave the same ids);
  - `/sessions` (clear, save) only from this computer;
  - a downloaded file's name on Linux has its quotes and control bytes replaced.
- **Documents and the web:**
  - an XLSX cell keeps at most 32,767 bytes of text, and a sheet 64 MB. One long shared string used by many cells
    was copied into each of them, many GB from a small file;
  - turning a web page into text is no longer quadratic on many nested `<form>`, `<nav>` or `<svg>` tags.
- **The tokenizer:** a UTF-8 lead byte without its continuation bytes is one invalid byte (U+FFFD), as llama.cpp
  does, so the ASCII after it stays text.

## 2026-11-18: Docker and Kubernetes files (not tested yet)

- **`docker/`:** a `Dockerfile` (Ubuntu 24.04, Intel's GPU runtime, a release's Linux package), a `compose.yaml`
  (`docker compose up -d`: the GPU passed through, the models and compiled kernels kept on the host) and a
  `kubernetes.yaml` (the GPU from Intel's device plugin, a volume for the cache). The container starts the launcher
  with `MODEL`, `GPUS` and `SERVER_ARGS`; it downloads the model on the first start. See docs/install.md, Linux, step 6.

## 2026-11-18: a dense model that nearly fills a discrete card keeps more of its weights on it

- **The memory kept free for the buffers and the context is now worked out from the model and the context asked**,
  not a fixed 2.5 GiB (sized for a 32K context): the activations of a prompt chunk, the just-in-time decode's
  copies, the context's KV caches, the server's reserve. What does not fit then goes to RAM, as before. An Arc B580
  12 GB ran the 27B at a 4,240-token context with 2.24 GiB of its weights in RAM and ~1.5 GiB of its card unused:
  every token read those over PCIe 3.0, 1.94 tok/s (d-dorok, issue #37). Never more room than the old rule, so a
  32K context keeps what it had. `ARC_HOST_KEEP_GB=N` still sets it by hand. iGPUs are unchanged.

## 2026-11-18: a split model's generation sums without host round trips (opt-in)

- **`ARC_TP_EVSUM=1`: the sums of a model split over several GPUs meet on the GPUs during generation** (and drafts,
  under 64 rows), not on the host. Each GPU's copy of its part signals an event, and each GPU waits on every GPU's
  events of that sum before adding the parts: no wait for the GPU and no barrier on the host per sum, the host
  queueing ahead. Two Arc A770s under Windows spent 73.5 ms of an 81 ms token in 128 such sums, ~0.57 ms each for
  ~20 KB a part: a round trip each, not bandwidth (hansong80, issue #35). The same kernels on the same parts in the
  same order: the logits are the same bit for bit. Once per 512 sums each GPU waits and the shards meet, so the
  events can be reused (resetting each one just before its reuse let a shard ahead pass on a stale signal: found
  and fixed in testing). Prompt chunks keep the reduce-scatter; after event sums, a GPU waits and the shards meet
  before it. A shard that fails gets its events signalled from the host, so no GPU stays blocked. Off by default
  until two real GPUs measure it.
- **`ARC_TP_SIM` puts its shards on the GPU's compute queues in turn** (one queue for all before): a shard waiting on
  another's event would otherwise hold up the queue that event needs. The same logits as before (the old and new
  builds 901D5D90... three times each). With fewer queues than shards, `ARC_TP_EVSUM` stays off under it, and says so.

## 2026-11-18: memory bandwidth measured closer to a fast card's peak

- **The bandwidth runz compares generation against ("% of this GPU's measured N GB/s") is the best of two read
  patterns over 1 GiB** (256 MB where that does not fit), not one pattern over 256 MB. An Arc A770 measured 273-293
  GB/s against 560 on paper, so its generation looked at 52 % of the card when it read about a quarter of it
  (issue #35): at its speed a 256 MB read lasts ~0.5 ms, near a Windows launch's own cost, and each sub-group had
  one read in flight. The second pattern keeps 2 KB in flight per sub-group, the sub-groups side by side; the
  laptop's iGPU still reads fastest with the first (72-73 GB/s against 58-60), so both are timed.
- **`gpu_bench`'s memory row tries three ways** (16-byte loads, the same with 4 times the work-groups, sub-group block
  reads with 2 KB in flight) and shows each and the best: on an A770 the 16-byte loads gave 406 GB/s of 560.

## 2026-11-18: the launcher's model list counts a discrete card's own memory

- **Fixed: on a PC with a discrete Arc card, the launcher's "Get models" dialog refused models larger than the RAM**:
  an Arc A770 16 GB with 16 GB of RAM could not tick the 27B, the 35B-A3B or Flash Next (hhunaid, issue #34). Their RAM
  figure is a laptop's, whose iGPU's memory is that RAM; a discrete card holds the weights in its own. The dialog now
  adds the card's memory (from the registry's 64-bit size; discrete A-series and B-series cards by name, not iGPUs,
  whose figure there is their share of the RAM) and says "This PC has 16 GB of RAM and a GPU with 16 GB of its own".
  Laptops are unchanged.

## 2026-11-18: `gpu_bench` says the clock each test ran at

- **`bin\gpu_bench.exe` reads the GPU's actual clock and throttle reasons while each test runs** (Level Zero Sysman,
  sampled every 5 ms) and gives each row's share at that clock too: `FP32 (vector) ... 46%   at 1,100 MHz: 96%, held by
  average power`. An Arc A770 measured FP32 at 46 % of paper, XMX at 73 % (issue #35), where the same kernels give the
  laptop 98 %; the compiler makes the same code for both, so the clock under load is the likely reason, which the
  bench could not show. Where the driver gives no Sysman, the rows read as before. The laptop: 2,199-2,200 MHz in
  every test, FP32 98 % at its clock.

## 2026-11-18: Alchemist cards take the Arc 140T preset for small models too

- **On Arc A-series cards a dense Qwen model whose decoded weights would fit now runs the Arc 140T preset** (weights
  decoded just in time into H8 on XMX) instead of keeping them resident for DP4a, unless `--budget` is given. An Arc
  A770's Qwen3.5 4B 4K prompt 3,600 -> 4,821 tok/s (+34 %) with 3.98 GiB of buffers against 7.40, generation the same
  (37.8 / 38.2 tok/s; hansong80, issue #35, release .02). On the laptop, the 4B through the emulated preset against its
  resident DP4a path: KL 0.0039 over 2 x 4,096 tokens (perplexity 11.3685 / 11.3651). The log says so; `--budget 9`
  (or any value) keeps the old choice. The 140T iGPU and the B-series are unchanged.

## 2026-11-18: Alchemist cards split the long H8 GEMMs as the Arc 140T does

- **The Arc A-series (Alchemist) cuts the H8 prompt GEMMs over 8,192 values long into pieces of 17 superblocks**, as
  iGPUs and the Arc 140T do (34 before, the B-series' figure). An Arc A770's Qwen3.8 27B 4K prompt 1,150 -> 1,223 tok/s,
  its `gemm_down` 823 -> 623 ms (TheUniKian, issue #36, release .08; one piece: 1,155). Another order of the pieces'
  sums: the laptop's emulated preset, 2 x 4,096 tokens of the 27B, 17 against 34 pieces: KL 0.00110 (max 0.150, the
  same top token 98.5 %). `ARC_GEMM_SPLIT=34` as before. The B-series and the laptop are unchanged.

## 2026-11-18: the 2D prompt GEMM's fallback goes to the plain form

- **A failed check of the 2D prompt GEMM now runs the plain form**, not the 2D loads alone: on the B60 under Windows
  that fails the full form's check (release .07's fix), the loads alone took the 27B's 4K prompt to 1,705 tok/s
  against the plain form's 1,726, with equal logits (manoreken2, issue #4, release .08). `ARC_GEMM_XW_2D=2` still
  asks for the loads alone. A B60 under Linux passes the full form (MaineTim, issue #19: 1,635-1,644 tok/s on the
  27B UD-Q5_K_XL, the same logits with and without it), as the B70 does.

## 2026-11-18: the first Arc A770 runs; resident weights in longer prompt chunks on discrete cards

- **A model whose decoded weights stay resident now runs prompts in 4,096-token chunks on discrete cards of 12 GB or
  more**, as the others do (512 before, a figure tuned on the laptop's iGPU, which keeps it). With resident weights
  nothing is decoded per chunk, so a longer chunk only means fewer passes over them: an Arc A770's Qwen3.5 4B 4K
  prompt 3,211-3,219 -> 3,594-3,598 tok/s (hansong80, issue #35, the first A-series report). On the laptop the 4B's
  perplexity over 2 x 4,096 tokens is the same with either chunk (KL 0.00000); the buffers take 0.6 GiB more, hence
  the 12 GB. `--chunk 512` as before.
- **The log says why the Arc 140T preset is off when the weights stay resident** ("--budget 0 ... turns it on"): on
  the A770 the 4B kept its decoded weights and so ran DP4a, while the 9B, decoded just in time, took the preset
  (2,969-3,017 tok/s against 2,082-2,099 without it).

## 2026-11-17: two Arc 140T results become its preset's defaults

- **The Arc 140T preset's H8 GEMM in work-groups of 2 column sub-groups (`ARC_GEMM_XW_WGX=2`)** and **the norm and the
  rotation of its rows in one kernel (`ARC_H8_NORM=1`)**, both on by default there now. A Core Ultra 9 285H's Arc
  140T, Qwen3.8 27B IQ3_S 4K prompt, best of 3 (PascalSoftwares, issue #5, release .07): 368.3 tok/s as it was,
  390.0 with `WGX=2` (`WGX=4` 383.2, `WGX=4 LOCK=1` 365.8), 382.1 with `ARC_H8_NORM=1` (logits identical; `h8_act`
  658 -> 459 ms, `rmsnorm_quant`'s 456 ms -> `rmsnorm_h8r` 306). Both together are not measured yet. The laptop's
  emulated 140T preset gives the same logits as before. `ARC_GEMM_XW_WGX=1` / `ARC_H8_NORM=0` turn them off; other
  GPUs keep their defaults (the preset also covers Alchemist cards, unmeasured).

## 2026-11-17: a BF16 MoE model refused before its expert file is written

- **A runz / serverz older than its kernels now says so:** since the H8 rewrite, `h8.cl` needs `rot.cl` in front of
  it, which only the new engine adds. An older binary with the new kernel files stopped with "use of undeclared
  identifier 'rot_pack'" (MaineTim, issue #19); now the build error says to rebuild both.
- **Fixed: a Flash Next GGUF in BF16 wrote its 257.7 GB expert file first, then stopped** with "unsupported weight
  type BF16" (manoreken2, issue #4). The experts run in quantized types only; their types are now checked before
  the expert file is written, and the message says so (a Q8_0 GGUF is close to the unquantized model).
- Flash Next's 640-wide shared expert in F32 / F16 / BF16 is requantized to Q8_0 as every other float matrix is
  (it was refused).

## 2026-11-17: the 2D prompt GEMM on drivers where its epilogue differs (a B60 under Windows)

- **Fixed: on a Pro B60 under Windows, release 2026.11.17.06's 2D prompt GEMM failed its start check**, so the card
  ran the plain form (correctly, but without the gain), and the log asked for a report (manoreken2, issue #4). Only
  the modes that add C's old value to the product differed (the split-K pieces and the add mode): that driver's
  compiler fuses `product + old` into one multiply-add differently in the 2D epilogue than in the reference kernel.
  The stores and the fused SwiGLU, which reads C the same way, were right, and so were the 2D loads. Now a failed
  check drops C's 2D form first and keeps the loads in 2D blocks, where the loop's message savings are (16 -> 9 a
  64-value chunk); the epilogue is then the reference's code. Only if that differs too does it run the plain form.
  `ARC_GEMM_XW_2D=2` asks for the loads only. A B70 under Linux, which passed the full form's check, is unchanged.
- The log no longer says "needs 16-lane XMX with 2D block loads" after such a fallback.

## 2026-11-17: the B-series' H8 prompt GEMM in 2D messages by default, with a deeper prefetch

- **`ARC_GEMM_XW_2D` on by default on discrete cards** (the B-series), with the prefetch of the weights and the
  activations 2 chunks ahead when neither `ARC_GEMM_XW_PF` nor `ARC_GEMM_XW_PFD` is set. A Pro B70's Qwen3.8 27B IQ3_S
  4K prompt: 2,768.1 tok/s as it was, 2,853.2 with the 2D form, 2,896.7 with the deeper prefetch added (+4.6 %; `gemm_up`
  247.0 -> 218.8 ms, `gemm_down` 190.5 -> 176.5, `gemm_gate` 179.5 -> 169.9). The logits' hashes are equal (joshdev-de,
  issue #27, main 1a7ac94, best of 3). The same prefetch without the 2D form was slower (2,711.4), so the plain form
  keeps the weights 1 chunk ahead. ocloc `bmg` / `ptl`: no spills (sends 77 -> 93 with the deeper prefetch).
  `ARC_GEMM_XW_2D=0` turns it off. iGPUs (Lunar / Panther Lake's B390) keep it opt-in until one measures it.
- **The Gemma 4 drafter's loader checks its matrices' shapes** as the main model's does (`gemv_weight` through `mat()`):
  a malformed drafter file is refused instead of read out of bounds (from a review by Gemini).

## 2026-11-17: the B-series' and Panther Lake's H8 prompt GEMM in fewer messages (opt-in)

- **`ARC_GEMM_XW_2D=1`:** `gemm_xw` (the 32 x 64 H8 GEMM of 16-lane XMX GPUs) moves the same bytes into the same DPAS
  operands with fewer memory messages: a chunk's 32 activation rows in one 2D read instead of four, a column group's
  1 KB of weights in one 2D read instead of two block reads, and the output 8 rows x 16 columns a message instead of a
  row a message. ocloc `bmg` / `ptl`: send instructions 489 -> 77, instructions 7,957 -> 6,866, no spills; the loop's
  messages a chunk 16 -> 9, the epilogue's 128 -> 16. Bit-identical by construction and checked at start like every
  shape; a failed check keeps `gemm_xw` without it. Not for the 32 x 96 tiles (they spill with it). The laptop has no
  2D block loads, so a card has to measure it.

## 2026-11-17: two B70 results become defaults on discrete cards; one test switch stays off

- **`ARC_H8_GRF=128` by default on discrete cards with 16-lane registers (B-series):** a Pro B70's Qwen3.8 27B 4K
  prompt 2,725 -> 2,772 tok/s (`h8_decode` 61.9 -> 43.7 ms, `h8_act` 95.0 -> 88.5 ms), the same logits (joshdev-de,
  issue #27, release 2026.11.17.03). The B60 is the same chip. Lunar / Panther Lake keep 256 until a B390 measures it;
  `ARC_H8_GRF=256` turns it off.
- **`ARC_MOE_GEMM_PAD=1` by default on discrete cards with 16-lane XMX:** Flash Next's expert gate / up through decode +
  the XMX GEMM, a Pro B70's 4K prompt 1,182 -> 1,414 tok/s (+20 %; `moe_gateup` 1,504 -> 506 ms). The laptop's KL against
  the per-tile kernel was 0.00000. iGPUs and 8-lane GPUs keep the per-tile kernel; `ARC_MOE_GEMM_PAD=0` turns it off.
- **`ARC_MOE_RG_XMX=1` stays off:** the same B70's 35B-A3B was slower with it (4K 5,177 -> 4,371, 16K 5,435 -> 4,465 tok/s),
  though bit-identical: its expert GEMM from the raw rows is slower on XMX than decode + the tiled GEMM.
- The laptop's logits are unchanged (both defaults are for discrete cards only).

## 2026-11-17: safety checks from a review (Gemini, checked against the code)

- **The GEMMs' output alignment:** `matmul1` refuses a row stride or column offset that is not a multiple of 4 floats.
  The kernels write C 16 floats at a time with block writes, which need 16-byte addresses; a misaligned one would
  write wrong places without an error. Every model's shapes are multiples of 16 today.
- **H8's int32 sums:** `h8_matmul` refuses a piece of K over 133,000 values (a split's whole dot product is one int32
  sum, at most 127 x 127 x K). The models' K is 17-22K and split-K cuts it further.
- **`ARC_MOE_RG_XMX=1`'s first-use check** (discrete cards, opt-in): the 128 MiB copy it compares with is outside the
  memory plan, and on a nearly full card its allocation ended the process. Now it keeps DP4a for that type and says
  so; the copy is freed on every way out.
- **Multi-GPU prompt sums (`ARC_TP_PIPE`):** the pieces' counters were `long`, 32-bit on Windows, and grow for the
  life of a load: a server running prompts without a break could wrap them in ~4-33 days, then a shard could pass a
  wait early (wrong sums) or wait forever. Now 64-bit.
- **`clrt.h`'s kernel-argument cache:** a free is counted before `zeMemFree`, not after, so no other thread can get
  the same address and set it on a kernel before the count moves (no case of it is known; a one-line hardening).
- `gemm.cl`: the SwiGLU gate value is `gate`, not `g` (which also names the column group).
- Not changed, checked: the epilogue's block reads cannot be widened (rows are `ldc` apart); `native_exp` would move
  every model's logits for a negligible cost; `moe_scan` at 512 experts, sub-buffer alignment (our `clCreateSubBuffer`
  is a pointer offset over Level Zero), `asc_transpose` twice and `ARC_GDN_PF` on the 140T (spills) were not issues.
- Checked: logits identical bit for bit before and after on Qwen3.5 4B, Gemma 4 E4B and Qwen3.8 27B, and the 4B over
  2 GPUs (`ARC_TP_SIM=1`).


## 2026-11-17: L1 column sharing for the Arc 140T's prompt GEMM, its full form (opt-in)

(Release 2026.11.17.02 carried a first form of these two switches on 8 lanes, the section below; this one replaces
it: the packed 32 x 32 tile with them, the prefetch shared out, the narrower-tile fallback, `xw_peak`'s flags. The
switches' names and defaults are the same.)

- **`ARC_GEMM_XW_WGX=2 / 4` and `ARC_GEMM_XW_LOCK=1` on 8 lanes (`gemm_xw8`, the Arc 140T):** as the 16-lane kernel's
  (+3.7 % on a B70), 2 or 4 column sub-groups a work-group read the same activation chunk while it is in L1, and the
  lock holds the work-group in step around each 64-value chunk (a split barrier). With the activations' prefetch
  (`ARC_GEMM_XW_PF=2 / 3`) each column sub-group prefetches only its share of the token groups. The 140T's
  `xw_peak --probe` reached 85 % of the XMX peak with its operands in L1, against ~33 % in the engine; this tests
  whether sharing brings them there. Off by default: the 140T's default is unchanged.
- **Packed 32 x 32 tiles with column sharing:** `ARC_GEMM_XW_NC=2` keeps the packed operands (`ARC_GEMM_XW_PACK`,
  on in the 140T preset) when `ARC_GEMM_XW_WGX` is 2 or 4 (alone it was slower: 28 % of the peak against 33 %). A
  width that is not a multiple of 32 runs one column group a sub-group, so a packed input always reaches `gemm_xw8`
  (the packed orders do not depend on the tile width).
- **`bin\xw_peak.exe --wgx 2|4` and `--lock`:** every variant again with the column sub-groups and / or the lock, in
  the same run, compared bit for bit with the plain default.
- Checked on the laptop with DPAS emulated: every `xw_peak` variant with `--wgx 2`, `--wgx 4 --lock` and `--lock`
  bit-identical; `runz --dump-logits` (1,753 tokens in 512-token chunks) on the 4B and 27B the same SHA-256 as before
  with the switches off, and on the 27B in the emulated 140T preset (`ARC_140T=1 ARC_XMX_TRY=2`, which runs it on
  `gemm_xw8`) the same with WGX 2 / 4, the lock, 32 x 32 with WGX and the activations' prefetch with WGX; the
  start-time check passed in each. ocloc `arl-h`, 256 registers:
  no spills in any combination (32 x 16 and packed 32 x 32, WGX 1 / 2 / 4, with and without the lock and prefetch).

## 2026-11-17: H8's rotation rewritten, spill-free; three opt-in switches for the 140T, Alchemist and the Xe2 / Xe3 GPUs

- **The rotation in one file of our own, `zero/kernels/rot.cl`.** The Walsh-Hadamard transform of H8's blocks (its
  sign hash, the stages in registers and across lanes, the int8 rounding and the scale) was written three times, in
  `h8.cl`, `decode.cl` (`h8r_decode`) and `ops.cl` (`rmsnorm_h8r`). The engine now puts `rot.cl` in front of those three
  kernels' sources (`engine_setup.h kernel()`), and the H8R kernels are rewritten around it. The arithmetic is the same
  in the same order: every H8 path's logits are the same bit for bit (below). The `NOTICE` file no longer lists the H8
  code.
- **No register spills on the 125H, the 140T, the 285H and Alchemist.** ocloc for `mtl` / `arl-h` (Xe-LPG, where a
  16-lane float takes 2 registers) showed three H8 kernels spilling 1 KB at 256 registers: the packed weight writer
  (`h8r_weights -DXW_PACKW_OUT`, the 140T preset's), `h8r_decode` for the codebook types and `rmsnorm_h8r`. Their
  addresses are now one base and small offsets (a block's region of the weights is 4 x HB uints from its first; the
  packed order keeps each 16 words in the same 256), so the unrolled loops hold no 64-bit arithmetic. Now spill-free:
  every `h8r_*` kernel and `h8r_decode` on `bmg`, `mtl`, `arl-h` and `ptl` (150 of 152 builds); `rmsnorm_h8r` keeps its
  1 KB on Xe-LPG (opt-in there). Instructions down 10-43 % (`arl-h`: the packed writer 4,633 -> 2,661,
  `h8r_decode` IQ3_S 3,434 -> 2,868, `h8r_colmax` 2,732 -> 2,239).
- **`ARC_H8_GRF=128` (opt-in):** the rotation kernels at 128 registers, twice the threads per core, where a register
  holds 16 floats (Xe2 / Xe3: the B-series, Lunar / Panther Lake); ignored on Xe-LPG, which spills 8-16 KB there.
  ocloc `bmg` / `ptl`: no spills at 128. The same logits (checked on the laptop with the 128-register builds forced,
  `ARC_H8_GRF=-128`, a test setting). Its speed: the B60 / B70 / B390 owners to measure.
- **`ARC_GEMM_XW_WGX` / `ARC_GEMM_XW_LOCK` on 8 lanes (opt-in):** the 140T's and Alchemist's `gemm_xw8` with 2 / 4 / 8
  column sub-groups per work-group, which then share their activations in L1, as the 16-lane `gemm_xw` has done since
  2026-11-15 (a Pro B70 +3.7 %). The 140T's `xw_peak --probe` reached 85 % of the XMX peak with the operands in L1,
  ~33 % in the engine. Bit-identical (checked at start for every shape used); ocloc `arl-h`: no spills. Off by
  default on 8 lanes; `bench\xw_sweep.ps1 -Group` now runs there too.
- **`ARC_H8_NORM=1` now works in the 140T preset:** `rmsnorm_h8r` writes `gemm_xw8`'s packed order (`-DXW_PACKA_OUT`,
  as `h8r_act`). Before, it fell back to `rmsnorm_quant` wherever the packed activations were used, so the fused norm
  never ran on a 140T. Bit-identical.

## 2026-11-17: the launcher's icons in the website's colours

- The tray icon, the window's icon and the splash's logo draw the inferzero mark in `site/icon.svg`'s colours (lit
  `#0078d4`, dim `#c9d3de`; on dark `#59a7e3` / `#2b3440`), so it is one icon in the browser, the web UI and the
  launcher. Before: the Windows accent colour, with half-transparent dim tiles in the tray. The tray icon lights up
  while a model runs (the Z in the icon's blue, with the green dot) and is grey when stopped; it follows the
  taskbar's light or dark setting.

## 2026-11-17: the B390 keeps up to 16 GB of decoded weights when its GPU share is large

- **Why:** gee456's B390 (128 GB of RAM, a 114.5 GiB GPU share, issue #1) ran the 27B's 4K prompt at 583-592 tok/s
  with 16 GB of decoded weights kept resident, against 540-552 without (release .07, the path that is the default
  since 2026.11.17.01). iGPUs had no resident decoded weights by default, because on an Arc 140T with 64 GB the
  automatic size (26 GiB) made its prompt slower (340-357 -> 176 tok/s): on an iGPU that memory is the system's RAM.
- **What:** an iGPU with 16-lane XMX (passed at start) and a GPU share of 64 GiB or more keeps up to 16 GiB of decoded
  weights resident (`ARC_W8_PARTIAL_GB=auto`, `zero/engine_load.h`). The 140T (8 lanes; a 64 GB machine's share is
  ~32 GiB) and iGPUs without XMX are unchanged; `ARC_W8_PARTIAL_GB=0` turns it off, a number of GB sets it. A resident
  copy is decoded by the same code as the just-in-time one: the same logits.

## 2026-11-17: the B390's fast prompt path by default, Flash Next's Q8_0 MTP head, `--mtp-model` in the server

- **Panther Lake's Arc B390 (and Lunar Lake): H8 on the wide-tile XMX GEMM and flash attention by default.** gee456's
  runs on release .07 (issue #1), the 27B IQ3_S 4K prompt: as before 258-268 tok/s; H8 on `gemm_xw` 546-560; plus the
  flash attention 540-552 (attention 377 -> 160 ms); plus 16 GB of decoded weights resident 583-592. KL against the
  plain XMX path 0.00175 (same top token 98.1 %, two 4,096-token chunks of USAGE.md). iGPUs with 16-lane XMX now take
  H8 (`h8_auto_wanted`, `gemm_xw` follows it) and `attn_fx` where XMX passed its start-time checks; they keep one
  column group, 1-wide work-groups, weights decoded just in time (RAM is the GPU's memory), and the GEMV defaults (the
  discrete cards' GEMV rules made generation slower there: 5.81 -> 4.40 tok/s). `ARC_H8=0` / `ARC_ATTN_FX=0` turn them
  off. The 125H (no XMX) and the Arc 140T (8 lanes, its own preset) are unchanged: the laptop's 27B logits the same
  SHA-256.
- **Flash Next's MTP head in Q8_0:** SC117's `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` stopped the load with "unexpected
  expert tensor blk.48.ffn_down_exps.weight" (gee456, issue #31): rows of 640 values were allowed for some 32-value
  block types and Q4_0, not Q8_0. Every 32-value block type is allowed now (`is_per32_type`; the padding with zero
  blocks was already generic). The Q4_0 head checked again on the laptop: it loads and drafts (74 % accepted).
- **`serverz --mtp-model FILE`:** as runz's. Without it the server only took an `mtp-*.gguf` next to the model. A head
  or drafter that is not the loaded model's (after a model switch) is skipped with a line (`mtp_model_soft`; runz keeps
  the error); the `--ctx auto` cache key includes it (a Q8_0 head pins about twice a Q4_0 one's GPU memory).
- **`ARC_MOE_GEMM_PAD=1` (opt-in, the plan's X5):** Flash Next's expert gate / up of prompt chunks of 1,152+ tokens
  through decode + the int8 GEMM (XMX on discrete cards) instead of the per-tile DP4a kernel, its down projection
  staying on `moe_rg`. Bit-identical to the per-tile kernel (Flash Next, 2 x 2,048 tokens of USAGE.md: KL 0.00000,
  perplexity the same). On the laptop (no XMX) slower: 4K prompt 181-185 -> 161-176 tok/s, the decode of every expert
  (`decode_w8` 0.45 -> 4.77 s) costing more than the GEMM saves (`moe_gateup` 6.74 -> 3.14 s); a B70 to measure. Not
  for Gemma 4 26B (GELU experts).
- **`ARC_MOE_RG_XMX=1` (opt-in, the plan's X1): the expert GEMMs of prompt chunks on XMX from the raw expert rows.**
  `moe_rg` (the int8 GEMM that decodes each expert row in registers, no `decode_w8` pass) takes each 64-value chunk's
  dot products as int8 DPAS for the types with one scale per 32 values (IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS and the per-32
  float types): a lane's decoded row is DPAS's weight operand as it is, the tile's 16 tokens two row groups of 8, the
  float steps after the integer sums unchanged. It replaces decode + GEMM where that ran (the 35B and other unpadded
  MoE models, from 320 tokens a chunk instead of 1,152) and gives Flash Next's down projection, on `moe_rg` already,
  the XMX form; Flash Next's gate / up stay where they were (`moe_rg` there is not the per-tile kernel's results: KL
  0.0181). Each expert type is checked at its first use: the DP4a kernel writes the output, the XMX one a copy, compared
  byte for byte; a difference keeps DP4a for that type, with a line (`zero/xe2/engine_moe_xw.h`). Laptop, DPAS
  emulated (`ARC_MOE_RG_XEMU=1`): IQ3_XXS, IQ4_NL, Q2_0, IQ3_S and IQ4_XS the same as DP4a bit for bit, and Flash
  Next's logits with the switch the same SHA-256 as without. Speed: a B60 / B70 to measure.
- **Self audit before committing (fixed):** the server's own head test refused Gemma 4 drafters and was looser than
  the engine's; a dry run (`--ctx auto`) never counted H8's buffers when H8 came from the default (`h8_auto_` or the
  140T preset: XMX is not checked in a dry run); the iGPU XMX attention defaults now wait for XMX to pass its checks.
- **The release packages** leave out the Markdown notes (only CHANGELOG.md, README.md and USAGE.md stay: the
  benchmarks and the KL commands read USAGE.md, the tests README.md) and the test PDFs (`tests/test_doc_read.cpp`
  skips their checks without them: 26 ok, 2 skipped; 40 ok in the repository).
## 2026-11-17: a split model's RAM tier at most 128 GiB in all; H8 measured on Flash Next, not taken

- **The RAM tier:** manoreken2's 4 Pro B60s (issue #4, release .16): the default 32 GiB per GPU ran as measured
  (DeepSeek-V4.1 Q8_K_XL, 512-token prompt 24.0 tok/s, generation 8.32), while 48 and 64 GiB per GPU (192 / 256 GiB
  pinned in all) stopped after loading. The per-GPU size is now also capped at 128 GiB divided by the GPUs
  (`zero/engine_stream.h`), so more than 4 GPUs cannot cross what ran; 4 or fewer are unchanged.
- **H8 on Flash Next:** faster on the B60 (8K prompt, alternated: 515.7 -> 541.2 and 550.8 -> 610.2 tok/s), but
  less accurate than its limit allows: KL against the default path 0.0256 (max 1.22, the same top token 93.3 %; laptop,
  2 x 2,048 tokens of USAGE.md), on top of the default's own ~0.017 against f32. It stays opt-in (`ARC_H8=1`). Flash
  Next's H8 rotates the int8 activations (its quantization kernels keep no f32 copy for H8); the f32 copy, as for the
  Qwen models, is what would have to come first.
## 2026-11-16: a split model keeps experts in RAM again, up to 32 GiB per GPU (DeepSeek-V4.1 over 4 B60s)

- **Why:** since 2026-11-16 (release .05) a model split over several GPUs kept no experts in RAM, after an unbounded
  tier (a quarter of the free RAM per GPU) ran DeepSeek-V4.1-Flash UD-Q8_K_XL over 4 Pro B60s out of memory.
  manoreken2's sweep of the tier's size on the same machine (1 TB of RAM, issue #4, release .10), per GPU 0 / 8 / 16 /
  32 GiB: 512-token prompt 14.4 / 14.5 / 15.9 / 23.9 tok/s, generation 3.55 / 6.69 / 8.51 / 9.25 tok/s (the wait at
  the sums per token 117 / 46 / 30 / 24 ms), each size without an error.
- **What:** a split model's RAM tier is at most 32 GiB per GPU and at most half the RAM free beyond 16 GiB shared by
  the GPUs (`zero/engine_stream.h`). `ARC_XRAM_GB=0` turns it off, `=N` sets N GiB per GPU. One GPU is unchanged.
  The values are the same: the experts come from RAM instead of the SSD.
- **Also confirmed today (joshdev-de's B70, issue #27, release .15):** `ARC_MOE_GRF=128` gives the same logits as 256
  (the same SHA-256), and the 35B's generation is 95-98 tok/s once the kernels are cached (the 3.6 s first step of
  the earlier run was the kernels being compiled). The B60's sweep (manoreken2) shows `ARC_MOE_GRF=128` neutral there
  (35B 3,891 against 3,907-3,912 tok/s) and nothing faster than the defaults on the 27B and 35B.
## 2026-11-16: the Windows launcher stays in the tray when minimized (issue #33)

- **Why:** minimizing the launcher closed it, and the tray icon disappeared with it (PascalSoftwares, release
  2026.11.16.12). The window was shown with `ShowDialog`, and hiding a form shown that way ends its message loop: the
  Resize handler's `Hide` (minimize to the tray) made `ShowDialog` return, and the script ended. Windows PowerShell 5.1,
  a test form: the loop returned 0.02 s after the hide.
- **What:** `scripts/zero-launcher.ps1` runs its window with `Application.Run`, whose loop goes on while the window is
  hidden: minimized, it waits in the tray, and the tray's Show the window brings it back. The server was not affected
  (a process of its own). Checked: the test form stays 3 s after the hide; the launcher's `-SelfTest` opens, lists the
  models and closes as before.
## 2026-11-16: two defaults from users' runs: the MoE GEMMs' register file on discrete cards, the 140T's prefetch

- **`ARC_MOE_GRF=128` by default on discrete cards with 16-lane XMX:** a Pro B70's Qwen3.6 35B-A3B 8K prompt 5,377.3 /
  5,338.2 -> 5,612.5 tok/s, +4.4-5.1 % (joshdev-de, issue #27, release 2026.11.16.12; the only switch of his sweep
  past 3 %). The same kernel source with more threads per Xe-core; iGPUs keep 256 registers (the 128 build spilled
  there). `ARC_MOE_GRF=256`: as before.
- **`ARC_GEMM_XW_PF=1` by default in the Arc 140T preset** (also Alchemist cards): a 140T's 27B 8K prompt 359.0 /
  359.3 -> 366.4 / 366.9 tok/s, +2 % (PascalSoftwares, issue #5, release .12); `2` and `3` were slower (341.9 /
  338.5), two chunks ahead the same as one (366.8). `ARC_GEMM_XW_PF=0`: off.
- **Checked:** the laptop takes neither (the 27B's logits the same SHA-256); the 140T preset with DPAS emulated, now
  with the prefetch by default, the same SHA-256 as without it.
- The same B70 sweep found nothing on the 27B (2,727 tok/s at 8K; every tile and group switch slower), and its 35B
  profile shows where the MoE prompt goes next: the expert GEMMs 39 % (`moe_gateup` + `moe_down`), `gdn_recur` 18.5 %,
  and `decode_w8` 11.6 % at 4K, the experts' per-chunk decode (QUEUE: experts kept in their decoded form).
## 2026-11-16: XMX prompt attention on iGPUs with 16-lane XMX too (Panther Lake's Arc B390, Lunar Lake)

- **Why:** gee456's Arc B390 ran `bench\f33_sweep.ps1` and the website benchmark on release 2026.11.16.07 (issue
  #31). The prompt attention on XMX (`ARC_ATTN_XMX`, on by default on discrete cards since 2026-11-10, off on iGPUs
  until one measured it) at 65K tokens: Qwen3.5 4B 950 -> 1,079 tok/s, Qwen3.8 27B 206 -> 215, Qwen3.6 35B 795 ->
  904; at 512-16K within about 1 % either way; logits bit-identical.
- **What:** on by default on iGPUs with 16-lane XMX as well (`zero/xe2/engine_xe2.h attnx_wanted`); `ARC_ATTN_XMX=0`
  turns it off. The 125H (no XMX) and the Arc 140T (8 lanes) never take it: their logits unchanged (the 27B's, the
  same SHA-256 on the laptop).
- The same sweep: the chunked DeltaNet forms (`ARC_GDN_CHUNK=1/2/3`) were slower on the B390 at every length; they
  stay off.
## 2026-11-16: the Arc 140T's wide-tile GEMM can prefetch its next chunk (opt-in, `ARC_GEMM_XW_PF`)

- **Why:** the 140T's `xw_peak --probe` (PascalSoftwares, issue #5) shows its XMX loop reaching 85 % of the int8 peak
  at 32 x 32 tiles, and the loads alone ~128 bytes a clock per Xe-core, when the data is in the first-level cache;
  the engine's GEMM runs at ~33 %. So the core can load fast enough: the operands are not in L1 when the loop wants
  them. The same day's sweep of the engine's other switches on the 140T found nothing beyond 1 % (27B and Flash
  Next), and `ARC_GEMV_WAVE=1` no gain in generation (6.05 against 5.97 tok/s).
- **What:** `gemm_xw8` (8 lanes: the 140T, Alchemist cards) takes the B-series cards' `ARC_GEMM_XW_PF`: 1 prefetches
  the next chunk's weights, 2 its activations (packed layout only), 3 both, with the portable `prefetch()` built-in
  (`zero/kernels/gemm_xw8.cl`, `zero/xe2/engine_xw.h`). Off on 8 lanes unless set; 16 lanes unchanged.
- **Checked:** bit-identical (laptop, the 140T preset with DPAS emulated, 27B, `--dump-logits`: off / 1 / 3 the same
  SHA-256). Speed on a 140T: asked for on issue #5.
## 2026-11-16: a dense model larger than a discrete card keeps part of its weights in RAM (an Arc B580 for the 27B)

- **Why:** a B580 owner wants Qwen3.8 27B, whose weights (about 11.7 GB for IQ3_S) do not fit a 12 GB card with any
  context. The engine already kept part of a dense model's weights in host memory on an iGPU whose share it nearly
  fills (Gemma 4 31B), but only on iGPUs.
- **What:** on a discrete card, the weights that would leave less than 2.5 GiB of the card's memory for the working
  buffers and the context go to host memory (pinned, read by the card over PCIe), at most the RAM free at the start
  less 4 GiB (`Engine::plan_tight`, `zero/engine_sessions.h`; `ARC_HOST_KEEP_GB` sets the room kept,
  `ARC_HOST_WEIGHTS_GB=N` the amount, 0 none). Prompt chunks are 1,024 tokens, as on a tight iGPU. The same kernels
  read the same bytes: the logits are bit-identical (checked on the laptop with weights forced into host memory).
- **Speed:** the prompt reads each host-resident matrix once per chunk, so it loses little; generation reads them
  on every token over PCIe (a B580 is PCIe 4.0 x8, ~13 GB/s, against 456 GB/s for its own memory), so it slows with
  the share kept there. MTP drafts help: a verification reads the weights once for several tokens. Not measured on a
  card yet.
- **The launcher and `--list-models`:** the model list's memory now has `host_weights` (bytes), and the launcher's
  fit line says how much of the weights is in RAM and that generation is slower for it.
- Models that fit are unchanged: the plan only acts when the weights would leave less than 2.5 GiB free.
- **Found in an audit the same evening, fixed before release:** the server's `--ctx auto` cache (`m26`) would have
  kept a "does not fit" from before for that very model; the room kept now also holds the encoders' and speech to
  text's reserve and any context or slot count past one 32K slot (estimated from the model's shape), where before
  speech to text left a B580 no context and `--ctx 65536` ran out of the card's memory; the MTP block's layer counts
  only when it is loaded; and the model list shows the 1,024-token chunk such a model takes.

## 2026-11-16: H8 does not fit Gemma 4 12B (measured, not built)

- One H8 pass instead of Gemma's two int8 passes would have taken the 12B's 4K prompt from ~142 tok/s toward the
  one-pass ~230, but its activations do not survive one int8 rounding, rotated or not: KL against f32 on 480 tokens
  of USAGE.md, two passes 0.00001; one pass 0.064; one H8 pass from the f32 rows 0.155 (engine); the f32 reference
  with H8's rounding simulated (`REF_HAD`) 0.549 with one scale per token row, 0.267 per 256 values. The engine change
  that tried it was not kept. Left to try: H8 in two passes (the rotated rows and their residual), which would let
  discrete cards run Gemma's two passes on the wide-tile XMX GEMM.
## 2026-11-16: the resident W8 default on discrete cards leaves room for speech to text and the third snapshot

- **Why (an audit of the last two days' engine changes):** `ARC_W8_PARTIAL_GB=auto` keeps decoded weights resident
  in the room an engine sees left. Two things it did not see:
  - a Qwen3-ASR engine loaded in the server next to the chat model asks for no resident W8 (`w8_budget_gb = 0`), but
    auto W8 still ran for it, counting only its own memory: with a large chat model on a B60 / B70 and an ASR GGUF
    other than Q8_0, its load could run out of GPU memory (the shipped Q8_0 file has nothing to decode);
  - the server keeps 3 recurrent-state snapshots, the room counted 2: the third, made at the first chat, took ~150
    MiB of the 27B's 0.5 GiB margin.
- **What:** auto W8 is skipped for an engine with `w8_budget_gb <= 0` (the ASR engine, `runz --budget 0`), and its
  room counts the third snapshot (`zero/engine_load.h`). `snapshot_bytes()` itself, which the `--ctx auto` plans and
  the expert cache use, is unchanged, so contexts stay as they were. On the 27B about 150 MiB fewer resident weights.
  The values are the same: a resident copy and a just-in-time one are made by the same `decode_w8`.
- Not changed: with resident W8 at 262K, loading Whisper / ASR while the chat model is loaded is refused by the
  free-memory check, as it should be; loading it first, then the model, leaves it room.
## 2026-11-16: the Arc 140T preset on Alchemist cards (A770, A750, A580) by default

- **Why:** the Alchemist A-series has the 140T's 8-lane XMX (the 140T's Xe-LPG Plus cores are Alchemist's with XMX),
  but the 140T preset (H8 on `gemm_xw8`, 357 tok/s on the 27B's 4K prompt) was for iGPUs only, and the discrete
  cards' path needs 16-lane XMX. So an A770 took the plain 8-lane `gemm_x8` or DP4a, whichever won a start-time
  speed check, never H8 on the wide-tile GEMM (on a 140T `gemm_x8` was 1.6x slower than DP4a, issue #5, and the
  preset 1.2x faster than DP4a).
- **What:** discrete cards with 8-lane DPAS take the preset by default, for the models it covers on the 140T (Qwen
  dense), with the weights decoded just in time as there (`ARC_W8_PARTIAL_GB=auto` skips them;
  `zero/xe2/engine_xe2.h`, `zero/engine_load.h`). `ARC_140T=0`: the path before. The start-time checks still turn it
  off if its kernels differ or do not build. Unlike on the 140T, the H8 GEMM's split-K keeps the discrete cards' 34
  superblocks a piece (KL measured with both).
- **Not measured:** no one has run inferzero on an A-series card yet; A770 / A750 / A580 owners, a run with and
  without `ARC_140T=0` is welcome. iGPUs and the B-series are unchanged: the 125H's logits bit-identical before and
  after (Qwen3.5 4B, `--dump-logits`, prompt + 24 tokens).
## 2026-11-16: web search over four engines at once, merged as SearXNG does

- **Why:** the web UI's search asked Brave Search and, only when Brave gave nothing, Bing. A captcha or a rate limit
  left one engine's results or none. SearXNG (a Python program) gets better results by asking many engines and
  merging them; this does the same inside the server, with no new library and nothing to install.
- **What:** `web_search` asks Brave Search, Bing, DuckDuckGo (its HTML page) and Wikipedia (its API) at the same time,
  12 s at most each, and merges the results by page (the same address without `www.`, a trailing `/` or a fragment
  counts once). The ranking is SearXNG's: a page found by k engines at positions p1..pk scores k x sum(weight / p),
  Wikipedia at half weight (its full-text search often matches off-topic articles); the longer snippet is kept.
  `"engine"` still takes `brave` or `bing` alone, and now `duckduckgo`, `wikipedia` or a list (`bing,wikipedia`).
- **Bing:** its address now sets the market (`setlang=en-US&cc=US&mkt=en-US`). Without it Bing answered from some
  hosts with Office and Microsoft 365 pages whatever the query, which the old fallback passed on too.
- Not added: Mojeek (refuses automated queries with HTTP 403).
- Checked: the parsers and the merge on fixed pages (`tests/test_web_tools.cpp`); live on Windows (all four engines
  answered) and on Linux (Bing and Wikipedia; Brave and DuckDuckGo had started refusing this machine after the test
  runs, HTTP 429 and their bot check, and the merged search still answered from the other two). Not measured: the
  server's endpoint end to end (a user's server was running on the GPU).

## 2026-11-16: the Windows launcher with more than 2^31 bytes in a number (132 GB of RAM, issue #31)

- **Why:** with 132 GB of RAM the launcher stopped at its status update: "Cannot convert argument "val2", with value:
  "122933022720", for "Max" to type "System.Int32"" (gee456, issue #31). Windows PowerShell picks `[math]::Max` /
  `Min`'s Int32 overload for an integer literal next to a large number, and the GPU's memory share in bytes (half of
  132 GB) does not fit.
- **What:** those calls take doubles now: the GPU memory bar of `scripts/zero-launcher.ps1`, the download progress
  of `scripts/launcher-downloads.ps1` and `launcher-firstrun.ps1` (downloads past 2 GiB), and the free-space need of
  `scripts/zero-server.ps1`. Checked in Windows PowerShell 5.1 with the reported value: the old line fails as
  reported, the new one gives 50 %.
- `clinfo --all`: also every extension the device reports, one per line (a new GPU's features: an Arc B390's,
  Xe3, were asked for on issue #31).
## 2026-11-16: a split model keeps no experts in RAM by default (DeepSeek-V4.1 over 4 GPUs)

- **Why:** DeepSeek-V4.1-Flash UD-Q8_K_XL over manoreken2's 4 Pro B60s (1 TB of RAM, issue #4) ran out of GPU memory
  at its first prompt in every run: `runz --gpus 4` and serverz, with the expert cache at its default, 9 GB or 4 GB,
  and `--ctx auto`, while each card had only 13.5-20.8 of its 23 GiB in use. Each GPU's RAM tier (the experts read
  from the SSD kept in pinned host memory, a quarter of the free RAM each, ~240 GiB) was what grew at the first
  prompt. With `ARC_XRAM_GB=0` serverz answered: a 2,560-token prompt at 20.9 tok/s.
- **What:** a model split over several GPUs keeps no RAM tier unless `ARC_XRAM_GB=N` gives it N GiB per GPU, with a
  line saying so (`zero/engine_stream.h`). One GPU is unchanged. The values are the same: the experts come from the
  SSD instead of RAM. The size a split model can keep safely is still to be measured.
## 2026-11-16: `xw_peak --probe`, where the Arc 140T's prompt GEMM loses its time

- The 140T's best prompt GEMM (packed 32 x 16 tiles) runs at ~33 % of its 76.8 int8 TOPS, and larger tiles were
  slower although they need fewer loads per DPAS. `bin\xw_peak.exe --probe` times the GEMM's packed loop on data that
  stays in the first-level cache, for 32 x 16, 32 x 32, 16 x 32 and 16 x 16, three ways: loads and DPAS, loads only
  (bytes a clock per Xe-core), DPAS only. It says whether the loop is short of load bandwidth (then ~50 % is the most
  this kind of kernel gives) or waits on latency (then software pipelining is next). docs/xe2-tuning.md section 12.
- Laptop (125H, DPAS emulated): builds and runs; the loads alone reach ~84 B/clk per Xe-core there. A bench tool
  only: the engine is unchanged.

## 2026-11-16: `ref_forward REF_CMP`: the block-by-block comparison of the engine's dump, without a script

- `REF_CMP=engine.bin` next to `REF_DUMP=ref.bin` makes `tools/ref_forward` compare its residual streams with the
  engine's (`runz ARC_DUMP_ROWS=engine.bin`, the same layout) after the pass: per half-layer (DeepSeek-V4.1) or per
  layer, the relative L2 distance and the largest difference, so the first block where the engine leaves the
  reference shows at once. Before, the comparison was a Python snippet in an issue comment; nothing a user runs needs
  Python. Checked on the tiny synthetic DeepSeek-V4.1 (`make_tiny_deepseek41.py`): 20 half-layers, 0.4 % -> 2.7 %.
- The help of every packaged program is up to date (commit `2233bd6`): every option with its real default, `--help` /
  `-h` in the 11 tools that had none, Linux paths in the Linux build.
- The audit reports (`docs/*audit-2026*.md`, 15 files) are removed; this changelog keeps their findings.
## 2026-11-16: the GEMVs' rows per sub-group from the GPU's thread count on discrete cards (joshdev-de)

- **Why:** on a Pro B70 the 27B's codebook GEMVs read 340-450 GB/s where Q4_K's read ~530. Part of the gap was the
  rows per sub-group, chosen by weight type: they left the GPU's last round of sub-groups mostly empty. A B70 runs
  2,048 sub-groups at once; its 5,120-row matrices at 2 rows made 2,560 sub-groups (1.25 rounds), its 17,408-row gate /
  up at 4 rows 4,352 (2.1 rounds). Found and written by joshdev-de (issue #27, branch `b70-gemv-wave`), after
  oneDNN's kernel selector, which prices the full rounds and the part-filled last one.
- **What** (`zero/xe2/engine_xe2.h`; the thread count T from Level Zero, `zrt::hw_threads` in `zero/clrt.h`):
  - one token (`gemv`, `gemv_v`): T < N <= 4T rows take 4 rows a sub-group (one round), N > 4T one row (many rounds,
    the last one's waste small); N <= T and the output heads as before (`xe2_gemv_rows`);
  - 2-8 tokens (MTP verification, `gemv_mt`, `gemv_mt_v`): N > T rows take 3, 4 or 5 rows, whichever fills the last
    round best; where 4 rows fit one round, 4 below 6 tokens and 3 from 6 (`xe2_gemv_mt_rows`). On the 27B: `qkv` 5
    rows (2,048 sub-groups, one full round), `q` and gate / up 3. N <= T, the heads, Q6_K and the fused two-pass GEMV
    as before. 6 rows or more were slower everywhere.
- **Speed (the B70, 312 W, 27B IQ3_S):** plain generation 32.3 -> 35.2 tok/s (+9 %, median step 30.8 -> 28.2 ms);
  Q4_K_M 26.0 -> 27.8; MTP with 4 drafts (the default) 66.0 -> 70.6 through serverz (+7 %). The prompt is unchanged.
- **Accuracy:** bit-identical: a row's sums don't depend on which sub-group computes it (`--dump-logits` the same,
  plain and with 2, 4 and 7 drafts; KL 0.00146 either way).
- On discrete cards only; iGPUs unchanged (the laptop bit for bit). `ARC_GEMV_WAVE=0` turns both off,
  `ARC_GEMV_WAVE_MT=0` the 2-8-token part. A B60 (1,280 threads) gets other counts: not measured there yet.
- Tried and dropped: splitting K inside the work-group (oneDNN's few-token kernels). Only the 5,120-row matrices
  gained, below 6 tokens (~2 % of the GPU time), and the sums' order changes, so verification would no longer match
  plain decoding bit for bit.
## 2026-11-16: resident decoded weights in the room the context leaves, on by default on discrete cards

- **Why:** joshdev-de measured `ARC_W8_PARTIAL_GB=auto` on a Pro B70 (issue #27, 27B IQ3_S): the 4K prompt 2,490 ->
  2,694 tok/s at runz's 4K context (+8.1 %, 15.7 GiB resident, `h8_decode` 159 -> 64 ms) and 2,477 -> 2,578 at the
  server's 262K context (+4.1 %, 7.4 GiB); the logits bit-identical, `--ctx auto` the same 262,144 tokens.
- **What:** on discrete cards a model whose decoded weights don't all fit keeps as many layer matrices' W8 resident
  as the room after the model, its buffers and its context allows, without the switch (`zero/engine_load.h`).
  `ARC_W8_PARTIAL_GB=0` turns it off, a number keeps that many GB as before; iGPUs keep their weights just in time
  (a 140T was half as fast with it) unless a number is given; split models and MoE models as before.
- **The server's memory line** (`memory (--ctx auto)`) has a `resident W8` term now, taken from `left`: it said
  7.33 GiB left with 7.43 GiB of it in use by the resident copy (joshdev-de).
## 2026-11-15: `ARC_W8_PARTIAL_GB=auto` for discrete cards only

- On an Arc 140T (a Core Ultra 9 285H with 64 GB, PascalSoftwares, issue #5) `auto` kept 26.2 GiB of the 27B's
  decoded weights resident, 39.5 GiB on the GPU in all, and the 4K prompt fell from 340-357 to 176 tok/s: there the
  GPU's memory is the RAM Windows runs in. On iGPUs `auto` is now ignored, with a line saying so; a number of GB
  (`ARC_W8_PARTIAL_GB=4`) still works there. Discrete cards are unchanged.
- The same run's generation sweep (`decode_try.ps1`): no GEMV switch gains on the 140T (plain 6.05 tok/s; the read
  is 84 % of the measured 79 GB/s, ~74 % of the DDR5-5600's 89.6 GB/s). The website's 140T prompt bar is that run's
  357 tok/s (release 2026.11.15.11).
## 2026-11-15: `ARC_W8_PARTIAL_GB=auto`: resident decoded weights in the room the context leaves (opt-in)

- **Why:** a Pro B70 runs the 27B with its weights decoded again for every prompt (`W8 just-in-time`: raw + W8 are
  ~39 GB, more than its 32 GB) while only 13.3 GiB of the card is in use at a 4K context; `h8_decode` is 159 ms of
  its 4K prompt. By hand, 16 GB of resident W8 (`ARC_W8_PARTIAL_GB=16`) took that prompt 2,217 -> 2,358 tok/s
  (joshdev-de, issue #27).
- **What:** `ARC_W8_PARTIAL_GB=auto` (`w8_part_auto`, `zero/engine_load.h`) gives the layer matrices a resident W8
  copy, in load order, once the model, its buffers and its context are on the GPU, while the GPU share less the
  driver's reserve, the server's snapshots, the encoders' room and 0.5 GiB more leaves room. The automatic context
  (`--ctx auto`) is sized as before: its dry load takes none. A number (`ARC_W8_PARTIAL_GB=16`) works as before.
- **Laptop** (4B with `--budget 0`, 1,798-token prompt): first token 3,119 ms just in time, 2,140 ms with `auto`
  (176 matrices, 3.57 GiB), 2,096 ms fully resident. Logits identical in all three, and with a partial 1.5 GB; serverz
  with `--ctx auto` keeps its 262,144 tokens.
- Opt-in until a B70 and a B60 measure it.
## 2026-11-15: 4 MTP drafts a step by default for the 27B on discrete cards

- **Why:** joshdev-de measured the 27B's MTP drafts on a Pro B70 (issue #27, release 2026.11.15.09): through
  `serverz --mtp`, greedy, three 400-token answers, 4 drafts gave code 64.9, prose 53.4 and json 79.1 tok/s against
  57.9 / 49.6 / 79.1 with the default 7 (mean +6 %, code +12 %). Each draft past 3 adds ~6-7 ms of verification a
  pass on that card, and the later drafts are accepted less (`runz`: 73 / 60 / 92 % at 4, 61 / 53 / 86 % at 7).
- **What:** the default is 4 where it was 7 (the 27B) on discrete cards (`xe2_mtp_drafts`, `zero/xe2/engine_xe2.h`).
  iGPUs keep 7 (the laptop: 3 -> 7 drafts 12.6 -> 14.7 tok/s), other models keep theirs, DFlash2 keeps its 7, and
  `--mtp-drafts N` overrides it. The text is the same: speculative decoding keeps the main model's tokens.
- Also measured there: `ARC_GDN_CHUNK=3` (the chunked DeltaNet on XMX) is slower than `gdn_recur` on the B70 (295
  against 244 ms, the 4K prompt -3 %), so it stays off (docs/xe2-tuning.md).
## 2026-11-15: the prompt attention as flash attention on XMX on discrete cards (`attn_fx`, PR #29)

- **Why:** at long context the attention is most of a discrete card's prompt time: a Pro B70's 27B at 64K spent
  ~27 s of ~51 s in `attn_q8` (joshdev-de, issue #27).
- **What:** a new kernel, `zero/kernels/attn_fx.cl`, from joshdev-de's PR #29 (run on his B70). Each sub-group takes 8 query tokens, so every int8 DPAS has all 8 rows (`attn_q8`: one token x up to 4
  heads); the keys come in spans of 32, read straight from the int8 K / V cache with the next span prefetched into
  L1; 32 sub-groups a work-group. The same operands, online softmax, cache and output as `attn_q8`.
- **Where:** on by default on discrete cards with 16-lane XMX, for the plain causal prompt attention only. Sliding
  windows, images, Flash Next's sparse masks, Gemma and iGPUs keep `attn_q8`. Checked at start against `attn_q8` on
  random data; over 2e-2 of the output range, or a build failure, and `attn_q8` is used. `ARC_ATTN_FX=0` turns it
  off.
- **Speed (the B70, 27B IQ3_S):** attention 117 ms -> 45 ms at 4K, 1,706 -> 625 ms at 16K, 26.9 -> 9.6 s at 64K; the
  prompt +4 % / +17 % / +51 % (1,284 -> 1,943 tok/s at 64K).
- **Accuracy:** not bit-identical (P is quantized per 32 keys instead of 16). KL against the plain path 0.00152 ->
  0.00146 (4 chunks of 512), 0.00141 -> 0.00138 (one 16K chunk); greedy text the same, with and without MTP.
- Measured on one B70 with the 27B only; B60s and other head dims to confirm. The laptop's iGPU path is bit-identical.
## 2026-11-15: the H8 GEMM's wider work-groups and the GEMV's read-ahead on by default on discrete cards

- **Why:** joshdev-de measured both opt-in switches of 2026-11-15 on a Pro B70 (issue #27, `6466672`, 27B IQ3_S,
  312 W), each in alternated rounds, with a bit check of every setting.
- **`ARC_GEMM_XW_WGX=4`** (the H8 GEMM in work-groups of 4 column sub-groups): the 4K prompt 2,311 -> 2,396 tok/s
  (+3.7 % in both rounds; `gemm_down` 215 -> 191 ms). `2` gave +2.6 %; `LOCK=1` nothing alone and less with `WGX`;
  `8` -1.7 %. The default on discrete cards now (`zero/xe2/engine_xw.h`); `ARC_GEMM_XW_WGX=1` is the old one.
- **`ARC_GEMV_DB=1`** (the single-token GEMV one window ahead instead of the prefetch): generation 31.9 -> 32.3 tok/s
  (+1.4 % in all three rounds). The default for dense models on discrete cards now (`zero/xe2/engine_xe2.h`); MoE
  models keep the prefetch, whose +11 % on a B60's 35B was not measured against it. `ARC_GEMV_DB=0` is the old one.
- Logits identical on the B70 for every setting; iGPUs unchanged (the laptop's 4B bit for bit).
## 2026-11-15: a split model's sum waits count from the last expert read from the SSD

- **Why:** manoreken2's DeepSeek-V4.1-Flash over 4 Pro B60s (issue #4, release 2026.11.15.02) stopped in the cold
  first prompt of `runz --gpus 4 --bench-pp 512`: "GPU 1 did not bring a piece of its sums within 120 s (a GPU
  hangs?)". Nothing hung: every shard was reading its experts from the SSD at once (one B60 alone takes 47.7 s for
  that first run), and the failsafe counted from the start of the wait.
- **What:** `ExpertStore::read_ssd` counts every finished expert read in a process-wide counter
  (`g_expert_reads_done`, `zero/io_beat.h`), and the split model's waits (`TpComm::barrier`, `wait_all`) start their
  120-s limit (`ARC_TP_TIMEOUT`) again whenever it moved. A GPU that really hangs is still caught once the reads stop.
- Logits bit-identical (laptop, the 4B over 2 shards with `ARC_TP_SIM=1`, `--dump-logits` before and after).
## 2026-11-15: the single-token GEMV reads one window ahead, opt-in (after a look at urakozz's decode GEMV)

- **Why:** on a Pro B70 urakozz's plain 27B decode streams ~88 % of his measured bandwidth (int4 g64 weights,
  lane per output column, split-K for the 5,120-row matrices). Ours is at ~67 %, its FFN GEMVs at ~62 % (issues #12,
  #27). His loads stay in flight while he dequantizes. Ours, in `gemv`, issues each row's window reads and waits for
  them before decoding.
- **What:** `ARC_GEMV_DB=1` (any GPU): `gemv` (IQ3_S, Q4_K, Q5_K, Q8_0, ...) loads the next window (the next row's,
  or the next step's first row) into registers before it decodes the current one, in place of `ARC_GEMV_PF`. The
  same bytes, the same arithmetic: bit-identical. Off by default until a B-series card measures it.
- **Also:** the `ARC_GV_PROBE=1 / 2` measurement now covers every type on the `gemv` path, not only IQ3_S.
- **Checked** (laptop): logits bit-identical (the 4B and the 27B, prompt and generated tokens). The speed is the
  same within noise (4B 17.5-20.2 -> 18.6-20.3 tok/s, four alternated runs; 27B 4.70-4.77 -> 4.65-4.84). The probes
  say why: the laptop's Q4_K GEMVs are memory-bound (skipping the decode is no faster), and its IQ3_S ones are close
  to decode-bound (the decode alone, from cache, is nearly as slow as the streamed GEMV). By that ratio, on a B70
  (about 8x the bandwidth for ~4.6-5.8x the vector compute, worked out) the codebook decode, not the access
  pattern, would cap those GEMVs at roughly 60-80 % of bandwidth, around the ~62 % measured. Builds for Battlemage (ocloc `bmg`) without spills. Comparison:
  docs/xe2-tuning.md section 10.

## 2026-11-15: the wide-tile H8 GEMM in larger work-groups, opt-in (after a comparison with urakozz's engine)

- **Why:** on a Pro B70 our prompt GEMMs run at ~62 % of the XMX int8 peak, urakozz's at 72-81 %
  (urakozz/intel-arc-inference-server, Apache-2.0, `src/kernels/prefill/pf_int8.cl`). Its work-group is 32 sub-groups
  over 256 tokens x 128 columns, kept in step each 64-value chunk by a split barrier, so the work-group shares both its
  activations and its weights in L1. Ours stacks 8 sub-groups on the tokens only (256 x 64, not in step), so every
  64-column block reads the same activation rows again.
- **What** (`gemm_xw.cl`, `zero/xe2/engine_xw.h`, 16-lane XMX only):
  - `ARC_GEMM_XW_WGX=2 / 4 / 8`: that many column sub-groups per work-group beside the token ones, each sub-group
    computing what it did before. Where a matrix's column blocks do not divide, the widest count that does; fewer
    token sub-groups where the work-group would not fit a Xe-core (32 threads at 256 registers).
  - `ARC_GEMM_XW_LOCK=1`: a split barrier around each 64-value chunk.
  - With `ARC_GEMM_XW_PF`, the column sub-groups share the activation prefetch.
  - Off by default until a B-series card measures it: `.\bench\xw_sweep.ps1 -Model <gguf> -Group`.
- **Checked** (laptop, DPAS emulated: `ARC_H8=1 ARC_GEMM_XW_TRY=1 ARC_GEMM_XW_LANES=16`, Qwen3.5 4B, a 703-token
  prompt): logits identical to the default for WGX 2 / 4, LOCK, WGX 4 + LOCK, WGX 8 + LOCK and WGX 2 + PF 3; the
  start-up check, which now has a shape of two whole work-groups of column blocks, passed each time. All variants
  build for Battlemage (ocloc `bmg-g21`, 256 registers, 2D loads). Speed: not measured (no XMX here). Without the
  switches the kernel compiles as before; the iGPU's default path does not run it.
- **Also found:** urakozz's DeltaNet is not ahead of ours. His `gdn_scan` row is the last of the chunked form's ten
  launches. His six recurrence kernels take ~155 ms per 2,048 tokens (his probe of 2026-11-10), ~310 ms at 4K, against
  `gdn_recur`'s 263 ms on a B70 (issue #27).

## 2026-11-15: no Python in the release packages: the 35b-gsq conversion and the AutoRound import in C++

The packages hold no `.py` file any more, and no step of setup, the launchers, the downloads or the tests a user
runs needs Python, on Windows as on Linux.
- **`bin\convert_gsq.exe`** (`tools/convert_gsq.cpp`) replaces `tools/convert_gsq.py` for `setup -Models 35b-gsq`;
  setup downloads the checkpoint with `scripts\hf-get.ps1` (curl) instead of `huggingface_hub`. On fake GSQ
  checkpoints, one with the real 4B vocabulary (109.5 MB out), it writes the same GGUF as the Python script, byte for
  byte, and refuses the same bad inputs with the same messages. `A = -exp(A_log)` follows NumPy's float32 `exp`
  kernel (AVX2 + FMA), checked against NumPy over all 2^32 float32 inputs: 0 differences.
- **`bin\import_autoround_experts.exe`** (`tools/import_autoround_experts.cpp`) replaces
  `tools/import_autoround_experts.py` for `setup -Models flash-ar4`: byte-identical expert files on fake checkpoints
  (3 layers x 64 experts, 535 MB out; 2 x 4), the same checks (SHA-256 of every shard, the pinned revision, every
  code and scale decoded again) and refusals; about 1-3 s against ~10 s for the Python on the same data (the
  shards hashed ahead on two threads, the experts converted on every core). A failed run removes its partial file.
- **`bench\report.ps1`** replaces `bench\report.py` (`bench\run_all.ps1`'s tables, the same output byte for byte on
  `bench\results\results.jsonl`); **`tests\test_tools.ps1`** replaces `tests\test_tools.py` (the server API check of
  `tests\run_tests.ps1`: tool call, then prefix reuse; checked against serverz with the 4B).
- **The packages** (`scripts/make-package.ps1`, `scripts/make-package-linux.sh`) copy every tracked file but the
  `.py` ones; the Windows package adds the two converters to `bin\`. The developers' Python scripts (the Jinja2
  template checks, simulators, table generators) stay in the repository; `run_tests.ps1` skips the two Jinja2 checks
  where they are absent.
- Docs: `docs/install.md` (the download table with `get-models.ps1` / `hf-get.ps1`, the GSQ conversion by hand),
  `docs/autoround.md`, setup's help, the catalog's texts. CI builds the converters.
- The engine and the kernels are unchanged: the same logits on every GPU.
## 2026-11-15: no Python on Linux either: the launcher, its downloads, tests and the benchmarks in bash

inferzero is a standalone engine: nothing a user runs to install or use it needs Python (the README's promise for
Windows). The Linux launcher and the benchmark ports of the last two days broke that; they are bash now.
- **`zero-launcher.sh`** is the whole launcher (bash and the system's tools: curl, sha256sum, coreutils), with every
  feature and fix of the Python one it replaces (`scripts/zero_launcher.py`, deleted): `--check`, `--list`,
  `--download`, `--model`, the port check, the readiness wait, `--install-service` with `--service-name` /
  `--replace-service` (an existing unit never overwritten, refused before any download, a file system without hard
  links handled, `$` kept in `Environment=`).
- **Downloads with curl** into the Hugging Face cache layout (`snapshots/<commit>/<file>`, `refs/main`), resumed from
  `.part`, each file's size and, for LFS files, its SHA-256 taken from the repository's own headers (`X-Repo-Commit`,
  `X-Linked-Size`, `X-Linked-Etag`: no JSON to parse), the free space checked first, `HF_TOKEN` for gated
  repositories. `scripts/hf-download.py` (unused now) is deleted.
- **The benchmarks:** `bench/website_bench.sh`, `bench/b60_sweep.sh`, `bench/decode_try.sh`, the Linux twins of the
  `.ps1` files (the same runs, records and printed output); the Python ports `bench/*.py` of 2026-11-15 are deleted.
- **Tests:** `tests/test_zero_launcher.sh` (13 cases, as the Python tests) and `tests/check_catalog_sync.sh` (the
  launcher's catalog against `scripts/model-catalog.ps1`) in CI's `linux-package` job, which also syntax-checks the
  four bash scripts.
- Checked in WSL2 (Ubuntu 24.04): the launcher's tests 13 / 13, the catalog 8 / 8; a download of a plain and an LFS
  file into a scratch cache (SHA-256 checked; a second run finds both there); the 4B started from the cache, `/health`,
  the web UI, a chat answer, a busy port refused, SIGTERM ending the server; `decode_try.sh` against the real `runz`,
  every row parsed.
- Still Python, and optional on Windows: the `35b-gsq` conversion and the `flash-ar4` AutoRound import (NumPy);
  both C++ since the entry above.

## 2026-11-15: a self audit and a DeepSeek audit of the day's changes; `website_bench` and `ref_forward` on Linux

Changes since release 2026.11.14.13 reviewed twice, separately, by DeepSeek-V4.1 through Pi and by a second reviewer.
Both found the `gdn_recur` prefetch paths bit-identical, in bounds, and the iGPU path unchanged. Fixed from their
findings:
- **`bench/b60_sweep.py` / `.ps1`:** the H8 baseline's split-K was still 17 after the default became 34, so the sweep
  re-ran the default as a "change" and never measured 17. Its base is now 34 on discrete cards; `--quick` measures 34
  too (both reviewers).
- **`h8_splits` (`zero/engine_h8.h`):** cached the first GPU's iGPU / card status, so in a split over an iGPU and a
  card one of them got the other's default; now only the variable is cached. `ARC_GEMM_SPLIT` is clamped to 0..4096
  in its three readers (a huge value overflowed the piece count and left the output unwritten).
- **The launcher:** `--install-service` refuses an existing unit before downloading a model, not after; a file system
  without hard links falls back to an exclusive create instead of a traceback; `Environment=` lines keep `$` (systemd
  expands it in `ExecStart=` only). Three tests added (`tests/test_zero_launcher.py`: 13).
- **Docs:** `ARC_GEMM_SPLIT`'s new default is for the H8 GEMMs only; `ARC_GDN_L1PF=1` is off and `ARC_GDN_PF` >= 2
  makes it do nothing; each B70's L1PF result is attributed to its card; the site's header named the old release; the
  README and site's B70 numbers are now the Linux card's 2,315 tok/s (issue #27).
- **Linux:** `tools/ref_forward.cpp` called `_fseeki64` (Windows only): now `plat::fseek64`, so the f32 reference builds
  with g++. `build.sh` and the Linux package now hold `ref_forward` and `gpu_bench` too.
- **`bench/website_bench.py`:** the website benchmark in Python for Linux and Windows (the same phases, records and
  tables as the `.ps1`), its default models now also Gemma 4 31B and DeepSeek-V4.1-Flash IQ2_XS.
- Not fixed, noted: the split-K 34 default's accuracy was checked against the plain path (KL 0.00152), not yet against
  the f32 reference; asked for on a B70.

## 2026-11-15: the H8 GEMMs' split-K in larger pieces on discrete cards (+3 % on a B70's 27B prompt)

- `ARC_GEMM_SPLIT` defaults to 34 superblocks for the H8 GEMMs on discrete cards (was 17; the plain W8 and the
  x16 GEMMs keep 17, so models without H8 there, the MoE ones and Gemma 4, do not change): the 27B's FFN down projection (K = 17,408)
  runs in 2 split-K pieces instead of 4. A Pro B70's 4K prompt +3.1-3.2 % in three interleaved rounds (2,244 ->
  2,315 tok/s; `gemm_down` 253 -> 214 ms). Not bit-identical (each piece is rounded on its own): KL against the
  plain path 0.00145 -> 0.00152 (max 0.039 -> 0.052), same top token 97.55 -> 98.14 % (joshdev-de, issue #27).
  iGPUs keep 17 and their bits; `ARC_GEMM_SPLIT=17` restores the old default.

## 2026-11-15: `runz --kl-ref` with `--feed-step` scores the right positions (issue #23, chumbleyjl)

- With `--feed-step N` and a reference of every position, `runz` scored the last piece's rows against the
  reference's first positions, then stopped at `logits_at: row 15 is not one of the 15 the last pass left`: the first
  readable position was counted from 0, not from the last piece's start. Now it is, and a reference that covers
  positions no longer readable says which ones are (`ARC_KL_FROM=N` with `ref_forward REF_ALL_FROM=N`); a reference
  of the wrong size says so too (before: nothing printed). Tooling only: no engine change.

## 2026-11-15: the DeltaNet recurrence's L1 prefetch on by default on discrete cards (+1.4 % on a B70's 27B prompt)

- `ARC_GDN_L1PF=2` is the default on discrete cards (`zero/xe2/engine_xe2.h` `xe2_gdn_l1pf`): a Pro B70's 27B 4K
  prompt, `gdn_recur` 293 -> 263 ms, 2,216 -> 2,247 tok/s, the logits identical over 18,566 tokens (joshdev-de,
  issue #27). `ARC_GDN_L1PF=0` turns it off. iGPUs: unchanged. `ARC_GDN_PF=2` stays off (slower on the B70).

## 2026-11-15: the GPU sweeps in Python, for Linux and Windows alike (issue #27)

- `bench/b60_sweep.py` and `bench/decode_try.py`: the same runs, order, variables, best-of and 3 % rules, KL and
  token checks and printed output as the `.ps1` versions, standard library only (`bin/runz` on Linux,
  `bin/runz.exe` on Windows). Linux owners of discrete cards could not run the `.ps1` sweeps (joshdev-de asked for
  one script for both systems). The `.ps1` files stay, with a line that the two must stay the same. Checked:
  `decode_try.py` on the laptop's 4B, every row parsed as the `.ps1` prints it.

## 2026-11-15: the DeltaNet recurrence's loads further ahead, opt-in (`ARC_GDN_PF`, `ARC_GDN_L1PF`; the B70)

- A B70's 4K prompt on the 27B spent 292 ms in `gdn_recur`, as a B60 did (289 ms), with 60 % more Xe-cores (issue
  #27, joshdev-de): each token's step waits for its q / k / v loads, about 1 us of global memory latency, against
  ~0.2 us of arithmetic, and the kernel asked for them only one token ahead.
- **`ARC_GDN_PF=2`** (up to 8): the operands of that many tokens in registers. On a B70's 16-lane build no spill at
  2, 15 KB of spill at 4 (ocloc, Battlemage), so 2 is the one to try there. On the laptop's 8-lane build it spills
  already at 2: `gdn_recur` 238 -> 1,394 ms (4B, 4K prompt).
- **`ARC_GDN_L1PF=D`** (e.g. 4, 8, 16): token t+D's k / q / v rows prefetched into L1 with
  `intel_sub_group_block_prefetch`, no registers; only where the driver has `cl_intel_subgroup_buffer_prefetch`
  (Battlemage yes, no spill; Meteor Lake no, where the switch does nothing).
- Both keep the arithmetic and its order: logits bit-identical (4B, 3,584 tokens: `ARC_GDN_PF=2` and `=4` against the
  default). Off by default; the B70 owners measure them.

## 2026-11-14: Linux service installation preserves existing units

- `--install-service` refuses to overwrite an existing unit unless
  `--replace-service` is explicit. `--service-name` supports a separate instance.
- Unit writes are atomic, do not follow existing symlinks, and reject line
  breaks in cache environment values. Ten model-free tests cover these cases.

## 2026-11-14: builds with GCC 16 (issue #27, joshdev-de)

- GCC 16's libstdc++ no longer brings in `<climits>` through other headers, so `INT_MAX` was undeclared in
  `zero/engine_drafters.h`, `zero/mgpu/engine_tp.h`, `tools/server.cpp` and `tools/server_chat.h` (Fedora 45).
  `#include <climits>` in `zero/engine.h` and `tools/server.cpp`. No code change: Windows (MSVC) and g++ 13 build
  as before.

## 2026-11-14: a Linux package and a terminal launcher

- **`inferzero-<version>-linux-x64.tar.gz`** (`scripts/make-package-linux.sh`): the tracked files plus `bin/runz`,
  `bin/serverz` and `bin/mgpu_probe` built on Ubuntu 24.04 (g++ 13), for Ubuntu 24.04 and newer. Needs Intel's GPU
  runtime, libgomp and Python 3; [docs/install.md](docs/install.md#linux) has the steps. `./build.sh` builds the
  same programs from the sources.
- **`./zero-launcher.sh`** (`scripts/zero_launcher.py`, standard library only): a terminal menu with the Windows
  launcher's steps. It checks the system (`--check`: CPU, Level Zero, OpenCL, libgomp, Intel's driver, the GPU node
  and its `render` group, RAM), lists the catalog (the same models as `scripts/model-catalog.ps1`, kept equal by
  `tests/check_catalog_sync.py` in CI), downloads with `scripts/hf-download.py`, starts `serverz` and opens the web UI
  once it answers. `--model KEY|FILE`, `--download`, `--port`, `--host`, `--gpus`, `--install-service` (a systemd
  user unit). Not offered there: Flash Next's AutoRound import and the speech models.
- **CI**: a `linux-package` job builds the package on Ubuntu 24.04 and runs what needs no GPU.
- **The website and the README** say what runs on Linux.
- **Reviewed before release** by DeepSeek-V4.1 through Pi and by a second reviewer, separately; fixed from their
  findings:
  - the wrapper changed folder, so a relative `--model` path, and a symlinked launcher, broke;
  - "downloaded" looked only at `refs/main`'s snapshot, so a model could be fetched again;
  - no port check, so a server already on 8090 answered for the new one;
  - `--host ::` was never reported ready (the server's IPv6 socket is IPv6-only);
  - a Gemma drafter's copy was not atomic;
  - the free-space check ignored what was already downloaded;
  - the browser shared the server's process group and closed with Ctrl+C;
  - SIGINT sent to the launcher alone did not reach the server;
  - the systemd unit: no cache variables, no line-break check, `XDG_CONFIG_HOME`;
  - `$XDG_CACHE_HOME` was not honoured (the engine does; `hf-download.py` too, on Linux only);
  - libgomp not checked;
  - `-ldl` for glibc before 2.34;
  - the archive held the builder's uid;
  - the package cleanup could delete other folders in `dist/`;
  - `--release` without a value was ignored;
  - a rebuild in a package kept its `PREBUILT.txt`;
  - CI piped `--help` into `head` without `pipefail`.
  Also found by the self audit: Ctrl+C was sent to the server twice, a proxy could catch the health check, the
  exit code of a server killed by a signal, and WSL2's `/dev/dxg` not counted as a GPU.
- Windows: nothing changes (no engine, kernel or Windows script touched, except `hf-download.py`'s Linux-only cache
  path).

## 2026-11-14: an AutoRound package refuses an expert file from another checkpoint (PR #25, chumbleyjl)

- The package's `inferzero.autoround.revision` (the checkpoint's 40-digit SHA) is checked against the expert file's
  fingerprint, which the importer sets to the SHA's first 16 hex digits (src/autoround_revision.h): an expert file of
  the same shapes from another import used to load without a word and decode other weights. Both loaders check it,
  the engine (zero/expert_store.h `valid`) and tools/ref_forward. A malformed or missing revision is refused too;
  packages without AR4_128 experts and plain models are not affected. Found by the pair audit of 2026-11-14.
- `tests/test_autoround_revision.cpp` (no model, no GPU): 23 checks, in CI.
- Checked by chumbleyjl on the B70: the matching package's logits bit-identical before and after. Checked here: see
  the merge's commit.

## 2026-11-14: Linux: AutoRound packages open, expert reads into host memory, split models freed in turn (PR #24, chumbleyjl)

- **The expert file's layer table compared field by field** (zero/expert_store.h `LayerInfo::operator==`), not with
  `memcmp`: its 4 padding bytes after the three types are not set on GCC, so a matching file could be refused (the
  AutoRound package on chumbleyjl's B70) or a plain model's expert file written again. The file layout is unchanged.
  `tests/test_expert_layout.cpp`.
- **Linux: an expert read into Level Zero host memory that fails with `EFAULT`** (`O_DIRECT` cannot pin that memory
  on some drivers, though the CPU can write it) is read through a 4 KB-aligned buffer of the read slot, then copied
  (src/platform.h `AsyncFile`). It goes with this audit's realignment of short `O_DIRECT` reads: the staged bytes are
  copied before the read advances. `tests/test_platform_read.cpp`, built and run by a new Linux job in CI.
- **Linux: a split model's shards are freed one at a time**, each on its own thread (zero/mgpu/engine_tp.h
  `shutdown`): Intel's Linux runtime crashed while two shards freed their kernels at once (B70, `ARC_TP_SIM`). With
  this audit's frees: through pointers taken out first, one limit each, and a free given up on does not stop the
  others'. Windows frees them together as before.
- Checked by chumbleyjl on the B70 (Linux, GCC 15): the AutoRound package opens and runs; the two-shard run ends
  normally. Checked here: see the merge's commit (logits bit-identical on Windows, the tests on both systems).

## 2026-11-14: serverz keeps the startup model's context when it loads it again (PR #26, chumbleyjl)

- A model started with an explicit `--ctx` (262,144 on chumbleyjl's B70) came back at its automatic context (131,072)
  when it was loaded again: after `/v1/server/unload` and a request naming it, or when a failed switch to another
  model restored it. Both paths set `--ctx auto` for every model; now only for models other than the startup file,
  as the startup `--dflash` drafter already was (tools/server.cpp). Other models still choose their own context; a
  startup `--ctx auto` stays automatic. No engine or kernel change. Checked on the B70 (Linux): 262,144 after both
  paths, the same reply to the same request before and after.

## 2026-11-14: Q5_1 weights on the GPU (Flash Next UD-Q4_K_XL's down experts)

- Unsloth's UD-Q4_K_XL Qwen3.8 Flash Next keeps its down experts in Q5_1, which the engine refused ("unexpected expert
  tensor blk.0.ffn_down_exps.weight"; PR #20 had added only the CPU reference decoder; issue #23, chumbleyjl).
- Q5_1 (w = d q + m, q = 0..31) stays in its GGUF layout on the GPU and is decoded per 32-block into the per-32 int8
  form every kernel already reads. That form has no offset, so each block is requantized with its own scale
  max(|m|, |m + 31 d|) / 127: at most half a step off, ~0.4 % of the block's largest value, as Q4_K / Q5_K are
  requantized for the min-free GEMM. Prompt and generation decode through the same function and see the same values.
  Rows of K = 640 are padded with zero blocks as the other small-block types' (src/quants.h, zero/kernels/decode.cl).
- Checked on the tiny DeepSeek-V4.1 (`tools/make_tiny_deepseek41.py --q5_1-down`, every expert used) against
  tools/ref_forward, which decodes Q5_1 exactly: KL 0.00363 prompt / 0.00362 token by token against the Q8_0
  control's 0.00340 / 0.00343. Not checked here: Flash Next itself (the 640-wide rows; its file is not on the
  laptop): its KL against f32 is the next step, on a machine that has it.

## 2026-11-14: a pair audit (DeepSeek-V4.1 through Pi and a second reviewer) and its fixes

Six parts reviewed twice by reviewers that did not see each other's results: the engine since the morning's audit, the
tools and scripts, the contributor pull requests, the Linux port, the web UI and the multi-GPU failsafes.
docs/audit-2026-11-14-pair.md lists every finding, who found it, the verdict and the
fix. The logits stay bit-identical; nothing found changes a model's results.

- **Multi-GPU failsafes:**
  - **Unloading a split model:**
    - after a failure, a shard's free that took over 10 s was given up on, and its thread then wrote into the freed
      model;
    - without one, a GPU that stopped while freeing hung the unload;
    - now one limit for the frees, and a thread given up on touches nothing of the model when its job ends.
  - **Waits:** the overlap's sum thread and the expert prefetch's copies now have a limit.
  - **The link test:** a timed copy that does not finish keeps its buffers.
  - **The direct sums' inboxes** no longer take the first pass's sum buffers' room.
  - **Smaller:** `~XCache` throws nothing; a leaked model's caches no longer shadow GPU 0's.
- **Precise mode and AR4:**
  - precise mode is per engine;
  - the system-prompt cache and saved conversations are off in precise mode, where the server had deleted files the
    model saved in its fast mode;
  - the `--ctx auto` key records precise mode;
  - a Flash Next shape other than `hc_n × n_embd = 10240` is refused.
- **DeepSeek-V4.1:**
  - `ARC_TP_ATT_QSPLIT=1` no longer applies to it;
  - a `candidate_block_size` of 0 is refused.
- **Scripts:**
  - `setup -Yes` was reset by the AutoRound script (its functions moved to `scripts/autoround.ps1`);
  - deleting the shards resolved symlinks against the wrong folder;
  - free-space checks broke UNC and relative cache paths;
  - `HOME="~"` looped at server start.
- **Linux:**
  - the terminal ignored its timeout while output kept coming;
  - file dates came out around 1453;
  - ffmpeg allowed every protocol on untrusted bytes;
  - an MCP child that stopped reading hung its stop;
  - PDF page counts were read from anywhere in pdfinfo's output;
  - FIFOs blocked a model's open.
- **Web UI:**
  - a deleted chat came back through its queued messages;
  - messages typed during Compact were never sent;
  - the folder picker failed on Linux;
  - images a tool showed split turns;
  - Enter during an IME composition sent the message;
  - and smaller ones.
- **Left on purpose:**
  - the layer table's padding compare (pull request #24 fixes it; both reviewers judge it safe to merge);
  - the Windows half of the MCP stop deadlock;
  - Linux children outliving a killed server (documented).

## 2026-11-14: Flash Next with Intel's AutoRound INT4 experts in one step (`setup -Models flash-ar4`)

- **`scripts/get-autoround.ps1`** (and `setup -Models flash-ar4`): Intel's AutoRound checkpoint is safetensors, so it
  is imported: the expert shards at the importer's pinned revision (~78 GB; the index says which hold experts, the
  102 GB shard without any is skipped), `model-info.json` from the Hugging Face API (every file's size and SHA-256,
  which the importer checks), `tools/import_autoround_experts.py`, Unsloth's UD-Q4_K_XL (~111 GB) for the rest and
  its image projector, then `bin/import_autoround_pack.exe` (now in the release package) writes the package where
  the server lists it. The AutoRound shards are deleted afterwards when the user agrees (`-DeleteSource`).
  `scripts/hf-get.ps1`: `-Revision` for a pinned commit (refs/main left as it was).
- **Precise mode by itself** (zero/engine.h `FnPreciseHold`): a model with AR4_128 experts turns Flash Next's precise
  mode on while it is loaded, without `--precise`; unloaded, it is off again, so the GSQ Flash Next loaded after it
  in the same server runs in its default mode. `engine_flashnext.h`'s mixer mode is no longer cached once per process.
- **The model list** (tools/server_catalog.h): an AutoRound package keeps the UD-Q4_K_XL it was made from listed (it
  is another model; a package made with `--pack` still hides its source); its alias `qwen3.8-flash-next-autoround`,
  shortcut `flash-ar4` (zero-pi too). Tested with metadata-only GGUFs in a temporary data folder against release
  2026.11.14.10, which hid the UD-Q4_K_XL.
- Checked here: the pinned download and `model-info.json` against the API, the importer's checks on them, the shard
  list from the real index (15 files), the scripts parse. Not run here: the full download and import (~290 GB of
  disk); to be run by a tester.

## 2026-11-14: the per-type lists in one place; the AutoRound files tidied

- **One list per kind of type** instead of a copy in every place that needs it (adding MXFP4, MXFP8 and AR4_128 meant
  editing about ten lists, and pull request #22's merge conflicted in six of them): `is_per32_type()` in
  `src/quants.h` (the per-32-scale types, used by `w8_variant`, `gpu_regrouped` and `moe_rg_type`), with its kernel
  twin `PER32`, and `VB_TYPE` in `kernels/decode.cl` (the types with a vector decoder, used by `gemv_v` and the
  experts' `MOE_VB`).
- `kernels/ar4.cl` folded into `kernels/decode.cl`: one `AR4_128` definition next to the other type ids (it was in
  both), and `bench/gemv_bench` / `bench/moe_bench`, which read `decode.cl` alone, now get `ar4_unpack` too.
- `tools/import_autoround_pack.cpp`, `tests/test_autoround_decode.cpp` and `tests/test_autoround_package.cpp`
  rewritten in the project's style (the same checks; usage and exit codes explained, a message on each failure).
- Logits bit-identical to release 2026.11.14.10 (Qwen3.5 4B, Qwen3.8 27B, Qwen3.6 35B-A3B, Flash Next IQ3_S); the
  AR4 decode test passes; the expert kernels build for AR4_128, Q4_0, IQ4_XS and MXFP4.

## 2026-11-14: a split model's GPU out of memory shrinks its expert cache; AR4 experts on iGPUs

- **Out of device memory on a split model** (zero/xcache.h, zero/engine_stream.h): a kernel launch or allocation that
  runs out of memory on one of the GPUs now shrinks that GPU's expert cache and retries, as on one GPU. A split had
  no such hook, so the first prompt of DeepSeek-V4.1 over 4 B60s at 262K ended serverz (layer 27, `ds_expand`, with
  the cache planned to 0.01 GiB of the limit; issue #4). Tested with `ARC_FAKE_OOM=400`: Flash Next over 2 GPUs
  (`ARC_TP_SIM`), both caches 5.99 -> 5.00 GiB, the run finished and its logits are bit-identical to the run without
  it. One GPU unchanged.
- **The hook after a review by DeepSeek-V4.1 (through Pi):** one hook installed once (`std::call_once`) and never
  cleared, which finds the cache of the failing thread's GPU (a destroyed cache could clear another engine's hook;
  shards loading together wrote it at once); an ARC_BATCH flush of another GPU's list no longer shrinks from the
  wrong thread; `shrink()` does not re-enter when its own copies run out of memory. `ARC_FAKE_OOM=400`, Flash Next:
  split over 2 and one GPU, the caches shrink, logits bit-identical to the runs without it. CI builds and runs
  `tests/test_autoround_blocks.cpp`.
- **AR4_128 experts on iGPUs** (zero/engine_stream.h): the iGPU refusal removed (Xe-LPG / Xe-LPG+ / Xe3 have strong
  int4 DP4a paths). On the laptop's Xe-LPG: `tests/test_autoround_decode` on synthetic AR4 data (4.9 M weights),
  GPU decode bit-identical to the CPU decoder; the expert kernels (`moe_gateup_q`, `moe_down_q`, `moe_rg`,
  `decode_w8_sb` / `_sl`, `gemv_v`) build for AR4. A whole AR4 model on an iGPU is still to be run (the import does
  not fit the laptop's SSD). Still precise Flash Next only.

## 2026-11-14: AutoRound INT4 experts (AR4_128, pull request #22 by chumbleyjl)

- An experimental private AR4_128 importer (`tools/import_autoround_experts.py`, `tools/import_autoround_pack.cpp`),
  CPU/reference and generic native decode plumbing (`ar4_unpack` in `kernels/decode.cl`), plus source/package checks. Existing model
  defaults kept. Downstream AutoRound-hybrid benchmarks and accuracy limits are separate from upstream-branch
  validation; see docs/autoround.md.
- Merged with main's MXFP4 / MXFP8 types (both kept). AR4 experts also run on a split model (`--gpus`): each GPU
  streams its experts as on one GPU; and on iGPUs (the laptop: AR4 GPU decode bit-identical to the CPU decoder on
  4.9 M synthetic weights, the expert kernels build for AR4). Still precise Flash Next only.
- Logits bit-identical to release 2026.11.14.10 for the other models (laptop: Qwen3.5 4B, Qwen3.8 27B, Qwen3.6
  35B-A3B, Flash Next IQ3_S; prompt + 8 generated tokens). The AR4 path's GPU KL on this branch is asked of the PR's
  author (B70), one GPU and split.

## 2026-11-14: `h8_decode` reads each superblock once and covers the per-32 types; part of the decoded weights resident (opt-in)

- **`h8_decode`** (H8's decode + rotation in one pass, the B60 prefill plan's step 13.3): a work-group's 16 rows of
  superblocks are read once, in row order, into local memory, and each work-group does 4 rotation blocks (its codebook
  copied once for them). Before, each lane loaded a whole superblock into registers to decode one or two of its eight
  32-blocks. The laptop's 27B, 2K prompt, `ARC_H8=1`, interleaved runs: 1,180 -> 876 ms (the kernel alone; against
  release 2026.11.14.09 in back-to-back pairs 924 / 938 -> 872 / 871 ms). `ARC_H8_DEC_PRIV=1`: the old loads;
  `ARC_H8_DEC_R=1 / 2 / 4 / 8`: blocks per work-group.
- It now also takes the per-32 float types (Q8_0, Q4_0, IQ4_NL, Q2_0, MXFP4), which kept two passes (the 4B's Q8_0
  matrices: 33 -> 57 fused decodes per 2K prompt). The requantized types (Q2_K / Q4_K / Q5_K) keep two passes: their
  requantization repeated in the fused kernel gave ~2 values in a million 1 apart (the rounding of decode_w8's division
  and multiply-adds under `-cl-mad-enable`), so they are not bit-identical there.
- **`ARC_W8_PARTIAL_GB=x`** (step 13.6, opt-in): with the weights decoded just in time, the layer matrices loaded first
  keep their decoded copy resident up to x GB, so a prompt chunk decodes only the rest. The laptop's 27B with 4 GB (62
  of 400 matrices): 512-token prompt 98.1 -> 101.2 / 102.6 tok/s. A B60's best size is to be measured (issue #4).
- Logits bit-identical: H8 against the two-pass path, the old kernel and release 2026.11.14.09 (27B, 4B with
  `--budget 0`), the partial residency against none (27B, with and without H8), the default paths against .09.

## 2026-11-14: DeepSeek-V4.1's context memory counted right; the split overlap with resident weights

- **DeepSeek-V4.1's context memory** (`--ctx auto`, the memory lines): counted by its own caches (the KV-source
  layers' compressed rows and index keys, the indexer's score buffers, zero/engine_ds41.h) instead of the Qwen
  formula, which took 10.1 GiB at 262K for ~1.0 GiB real, so `--ctx auto` chose a context far below what fits. Tiny
  model, 4K -> 131K: 0.625 GiB counted, 0.62 measured.
- **A split model's expert cache leaves room for the sum buffers** its first pass allocates (~max_chunk x n_embd x
  10 bytes; only a dry load counted them). DeepSeek over 4 B60s at 262K had its cache planned to 0.01 GiB of the
  limit and ran out of device memory at the first prompt (manoreken2, issue #4). Whether this was the whole cause
  is for his rerun to show: the GPU's own count still had ~2.2 GiB free at the error.
- **`ARC_TP_OVERLAP=1` on a dense split model with resident weights**: its prompts longer than a chunk now go
  layer by layer, so the sums overlap the next chunk's work; before, chunk-by-chunk passes left it nothing to do
  (the 27B over 4 B60s at 64K: 1,169 tok/s off, 1,172 on). `ARC_TP_LM=1`: layer by layer without the overlap.
  Logits bit-identical either way (4B over 2, `ARC_TP_SIM`, 3,584 tokens); the default and one GPU unchanged.
  Speed: the B60s to measure.

## 2026-11-14: the XMX prompt GEMM prefetches its weights a chunk ahead by default on B60 / B70 (+16 % prompt)

- `ARC_GEMM_XW_PF` now defaults to 1 (the weights) and `ARC_GEMM_XW_PFD` to 1 (one chunk ahead) on 16-lane XMX cards.
  A Pro B60's `bench\xw_sweep.ps1` (manoreken2, issue #4, release 2026.11.14.05), the 27B IQ3_S: 4K prompt 1,321.7 ->
  1,529.0 tok/s, 512 tokens 737.3 -> 867.2, logits identical (the prefetch changes no arithmetic). `=0` turns it off.
  iGPUs, the 140T's 8-lane kernel and generation: unchanged.

## 2026-11-14: DeepSeek-V4.1-Flash over several GPUs (`--gpus N`)

- Its routed experts are split over the GPUs (each caches and computes its own range, as Flash Next's), everything
  else whole on every GPU: the attention (one kv-head), the indexer, the hyper-connection mixing, the shared expert's
  part on GPU 0; the Engram rows are read on the host by each. The MoE's partial outputs are summed into the block
  output (hco_) before the mixing. The experts in RAM are one pinned pool every GPU reads from.
- Checked on the tiny model with Unsloth's types (MXFP4 experts, every expert used) against tools/ref_forward,
  `ARC_TP_SIM`: KL 0.0052 / 0.0052 on 1 GPU, 0.0053 / 0.0052 on 2, 0.0053 / 0.0052 on 3, 0.0051 / 0.0052 on 4
  (prompt / generation); at the real widths (--real --unsloth: 384 experts, top 6, MXFP4) 0.066 on 1 GPU, 0.067 on 2 and on 4 (the random router's near-tied experts; the split adds nothing). The 4B split bit-identical to release 2026.11.14.08.
  Speed: not measured (manoreken2's 4 B60s, issue #4).

## 2026-11-14: Flash Next's long-prompt KL on prose; a prose prompt for long-context checks

- `bench/prompts/qwen-prose-3584.ids.txt` (3,584 tokens of docs/lessons-intel-arc-igpu.md): Flash Next KL over its last
  256 positions with QSA on, against tools/ref_forward: default 0.0105, precise 0.0060 (main with PR #21; release
  2026.11.14.07 the same). The code prompt's 0.18 comes from four digit / identifier positions where the engine,
  ref_forward and llama.cpp b12292 each predict a different token (bench/prompts/README.md).

## 2026-11-14: a split GGUF whose first part holds metadata only and ends without padding is read (issue #4)

- `src/gguf.h`: a part with no tensors may end right after its header (Unsloth's DeepSeek-V4.1-Flash UD-Q8_K_XL part 1
  of 9, 5.8 MB of metadata). It was refused as "gguf: truncated", so runz could not open the model at all.
- `scripts\hf-get.ps1` takes a folder of a repository and downloads every file in it, a split model's parts whole
  (`hf-get.ps1 unsloth/DeepSeek-V4.1-Flash-1017-GGUF UD-Q8_K_XL`: its 9 parts, 508 GB; no merging needed). Before
  downloading it checks the drive's free space against what is left to fetch, and at the end prints the runz command
  with the model's first part.
- `runz --kl-ref` with `ARC_KL_SHOW=x`: each position above x also prints both sides' probability of the prompt's next
  token and their top tokens (which side the text agrees with).

## 2026-11-14: DeepSeek-V4.1-Flash in Unsloth's UD-Q8_K_XL types: MXFP4 experts, MXFP8 Engram (issue #4)

- **MXFP4 weights** (ggml type 39: 32 E2M1 codes and one E8M0 scale): decoded on the GPU into the per-32 int8 form
  the GEMMs read, exactly (the codes 0..12 times 2^(e - 128); src/quants.h, kernels/decode.cl, decode_moe.cl), so
  routed experts in MXFP4 run on the MoE paths, the expert file and the expert cache as IQ4_NL ones do.
- **MXFP8 rows** (type 43 of Unsloth's llama.cpp fork: 32 E4M3 codes and one E8M0 scale; upstream ggml's 43 is plain
  F8_E4M3): decoded on the CPU, where the engine reads the Engram table's rows.
- Unsloth's file (`unsloth/DeepSeek-V4.1-Flash-1017-GGUF`, UD-Q8_K_XL, 508 GB in 9 parts): experts MXFP4, every
  other matrix BF16 (taken as Q8_0 at load, as before), the router F32, the Engram table MXFP8; the metadata keys as
  the ISTA-DASLab files'. Checked on the tiny model with these types (`tools/make_tiny_deepseek41.py --unsloth`): KL
  against tools/ref_forward 0.0052 prompt / 0.0052 generation with every expert used; with 4 of 16 experts 0.070
  (the same model in Q8_0 0.084: the random router's near-ties); the expert cache at 19 % and no RAM tier gives the
  same logits bit for bit. Every other model's logits identical to release 2026.11.14.06. Not run yet: the real model
  (it needs a tester with ~600 GB of RAM).

## 2026-11-14: a split model takes the direct GPU-to-GPU sums at equal link speeds too (issue #17)

- **Multi-GPU (`--gpus`):** the sums go straight from GPU to GPU when the slowest direct copy is at least 0.8x the
  host link (it was 1.1x). Two Pro B60s on Linux with 14.1 GB/s direct and 14.2 through host memory (issue #17):
  the 27B's 4K prompt 1,384-1,442 -> 1,578-1,630 tok/s, a 4,210-token prompt 1,293 -> 1,515, generation 36.1 -> 37.8,
  the logits identical. Each GPU's kernels read their own memory instead of the other GPU's parts across PCIe.
  Windows (no peer access) and one GPU: unchanged.

## 2026-11-13: Flash Next's precise mode keeps its source values; QSA in float attention (PR #21, chumbleyjl)

- **Precise mode** (`--precise`, `ARC_FN_PRECISE=1`): the mixers' source values kept (F32 where BF16 cannot hold
  them exactly; zero/engine_load.h); DeltaNet's alpha / beta projections in F32 on one GPU, out of the Q8 qkv / z
  stack (engine_qwen.h); float attention with the QSA masks, its short decode calls split over key ranges
  (kernels/ops_attn.cl, ops_flashnext.cl). The batched changes are Flash Next's only; `--attn-f32` in the default
  mode is still refused. docs/flash-precise-repair-2026-11-13.md.
- Submitted as a draft: GPU and model checks on the rebased code, and speed and memory before and after, were to come
  before the merge. Checked here before the merge (laptop, 2026-11-14): precise KL on 160 code tokens 0.00455 /
  0.02056 -> 0.00173 / 0.00221 (prompt / generation), the default mode and the other models bit-identical to release
  2026.11.14.07 (docs/before-after.md).

## 2026-11-13: the CPU reference decodes Q5_1 rows (PR #20, chumbleyjl)

- `dequant_row` (src/quants.h) decodes Q5_1 in blocks of 32 values, rows of K = 640 included. Before: rows of fewer
  than 256 values were left unwritten, and rows of 256 or more threw an unsupported-type error.
- `tests/test_quant_rows.cpp`: a model-free regression, in CI.
- CPU only: the GPU refused Q5_1 then, so this fixed the f32 reference, not the KL of a model main could run. Since
  2026-11-14 the GPU takes Q5_1 too (the entry "Q5_1 weights on the GPU" above).

## 2026-11-14: a split model's sums straight from GPU to GPU where the links allow it; `Connection: close` honoured

- **Multi-GPU (`--gpus`):** the engine times every link at start: each GPU to host memory and back and, when the
  driver reports peer access (Linux), each GPU to every other. Both go to the log. When direct copies are faster, every
  GPU gets an inbox in its own memory that the others' parts and sums are copied straight into: one PCIe crossing
  instead of two, and the kernels read local memory. The logits are the same bit for bit
  (`ARC_TP_SIM`, forced on: 2 and 3 shards, against release 2026.11.14.04). `ARC_TP_P2P=0` / `=1` forces it off / on.
  Windows' B60s report no peer access: unchanged there. Speed on Linux B60s: not measured yet (issue #17); measured
  later the same day, see the 0.8x entry above (4K prompt 1,442 -> 1,630 tok/s).
- **Server:** a request with `Connection: close`, or HTTP/1.0 without `keep-alive`, gets `Connection: close` and the
  connection ends after the reply. Before, the server answered `keep-alive` and kept the connection waiting for up to
  600 s.

## 2026-11-14: the Linux port audited as a whole; its findings fixed (issue #11)

- **Audit:** Pi with DeepSeek read every Linux code path of the port, statically (docs/audit-2026-11-14-linux.md): no
  Windows change; every fix of the first audit in place.
- **Fixed on Linux:** models in the Hugging Face cache are found where `hf download` puts them (`~/.cache/huggingface`,
  or `$XDG_CACHE_HOME`), without `HF_HOME` (before: the model list was empty on a stock install); the expert file's
  writer survives a short `write(2)`; a child process (the terminal's shell, an MCP server, ffmpeg) gets only its own
  three files, not the server's log; the terminal's session state is safe with two commands at once and with a command
  that runs `set --`; a filesystem that takes `O_DIRECT` only at open is read cached; smaller ones (an error number,
  `PATH` when none is set, `runz`'s process scan, the probes' kernel-cache paths, `-rdynamic` in the build line).
- **Checked:** Linux (WSL, the 4B) and Windows give the same server replies; the terminal and project-folder tests on
  both; Windows' CI build and unit tests; the 4B's logits on Windows bit-identical to release 2026.11.14.01.
- **Found while testing, left for later (both systems, older than the port):** the HTTP server keeps a connection open
  when the request says `Connection: close`.

## 2026-11-14: DeepSeek's audit of the day's changes (docs/audit-2026-11-14.md): no high or medium findings; 5 small fixes

- `clEnqueueMapBuffer` bounds- and null-checked; unmap writes back only maps for writing; `logit_bias` ids past
  INT_MAX ignored (they wrapped to another token); `rmsnorm_h8r`'s limits as build errors; a plain norm ends the fused
  norm's rotation mark; `tests/test_pbkdf2.cpp` in CI. Logits identical to release 2026.11.14.03 (default, the fused
  norm, the 140T packing emulated).

## 2026-11-14: the Arc 140T's prompt GEMM reads its operands in the DPAS order (issue #5)

- **Why:** PascalSoftwares' `xw_peak` on a Core Ultra 9 285H (2026-11-13): `gemm_xw8` 32 x 16 with both operands in
  the DPAS operand order ("packAW") ran the 27B's FFN shapes at 25.0 TOPS against the default's 23.4 (4,096 tokens,
  +7 %) and 24.5 against 21.6 (512, +13 %), bit-identical. Only `xw_peak` made those layouts (on the CPU); the engine
  wrote the plain order. His model sweep found the default 32 x 16 already the best tile (329.7 tok/s at 4K).
- **What:** `ARC_GEMM_XW_PACK=3` (the 140T preset's default; `1` activations, `2` weights, `0` off): the kernels that
  make the GEMM's inputs write them in that order themselves, with no repacking pass: `h8r_act` the activations,
  `h8r_decode` (or `h8r_weights` on a weight's first decode) the staged weights, and `gemm_xw8` reads them with
  `-DXW_PACKA -DXW_PACKW`. Only where `gemm_xw8` takes the GEMM (one column group a sub-group, its shapes); resident
  weights stay plain; a staged weight records its order and is decoded again for a GEMM that needs the other one; the
  fused norm (`ARC_H8_NORM`) steps aside. The start-up check also tests each packed form against gemm.cl.
- **Checked** (laptop, the 140T preset with DPAS emulated, `ARC_140T=1 ARC_XMX_TRY=2`): the 27B's logits with packing
  3 / 1 / 2 identical to 0, and the packed kernels built (`ARC_KLIST`); the 4B with weights decoded just in time the
  same; the default path identical to release 2026.11.14.02. Expected on a 140T: the 27B's prompt +4-5 % at 4K,
  ~+7 % at 512 (its GEMMs are ~72 % of the prompt); the owner to measure. Review: no defect; packing limited to one
  column group a sub-group (with wider tiles a packed input could reach a GEMM gemm_xw8 declines).

## 2026-11-14: the kernels are compiled for the GPU they run on (issue #11)

- **Why:** the engine runs its kernels through Level Zero, which only Intel's driver has, but compiles them with
  OpenCL and loads the result as a native binary. OpenCL used the first GPU of the first platform that had one. A
  machine can list others' OpenCL first: Mesa's rusticl on Linux (a `clinfo` of 2 Pro B60s on issue #11 shows it next to
  Intel's platform), Microsoft's OpenCLOn12 on Windows (a B70 on issue #12 has it), or an Intel iGPU before an Arc card.
  Then the kernels would be compiled for the wrong device: the load fails, or the card's features (8-lane sub-groups,
  XMX, 2D loads) are read from the other one.
- **What** (`zero/clrt.h`): Level Zero starts first; OpenCL then takes Intel's platforms before others' (rusticl,
  OpenCLOn12, Clover, PoCL last), and on them the GPU with Level Zero GPU 0's PCI device id, else its name, else the
  first Intel GPU, else the first GPU as before.
- **Checked** (laptop, one Arc iGPU, Intel's GPU and CPU platforms): the same device as before, logits bit-identical to
  release 2026.11.14.02; `serverz`, `mgpu_probe`, `gpu_bench` start as before. The cases it fixes need such machines;
  the review traced them in the code.

## 2026-11-14: the norm and the H8 rotation of its rows in one kernel, opt-in (B60 prefill plan 13.5)

- **Why:** with H8 (the default on Arc B-series cards) each layer input was normalized by `rmsnorm_quant`, which also
  wrote an f32 copy of the rows, and then `h8r_act` read that copy back to rotate it: on a Pro B60's 27B 4K prompt
  232 ms of 3,051 (docs/xe2-tuning.md section 13).
- **What:** `ARC_H8_NORM=1` runs the norm of the DeltaNet, attention and FFN inputs inside the H8Share scope of the
  GEMMs that read them, as one kernel (`ops.cl rmsnorm_h8r`): `rmsnorm_quant`'s body unchanged (the same work-group
  and reduction, the same int8 rows), the f32 values in local memory instead of the copy, and `h8r_act`'s rotation
  made from them. The copy's write and read and 128 of a prompt's 256 rotation launches are gone. Off by default
  until a B60 measures it.
- **Checked** (laptop, `ARC_H8=1`): logits bit-identical with and without it (the 4B over chunks of 512 with a padded
  last chunk, the 27B, the 4B split over 2 with `ARC_TP_SIM`); without it the default and H8 paths identical to
  release 2026.11.14.01. The 27B's 2,048-token prompt: norm + rotation 687-694 ms -> 498-545 ms of GPU time (the
  fused norm 267-270 ms against `rmsnorm_quant`'s 327); the whole prompt within noise on the laptop, whose GEMMs
  dominate. Review: no defect; a size check added (a row past ~15,000 values would not fit in local memory).

## 2026-11-13 (evening): serverz runs on Linux (step 3 of the port, issue #11)

- **What:** `serverz` builds and runs on Linux (checked in WSL with the 4B on the Arc iGPU). Images, audio and PDF
  pages go through `ffmpeg`, `ffprobe` and poppler when installed (`src/platform_proc.h` runs them with time and size
  limits, in a process group), with a message naming the package when not. The terminal tool runs bash with the same
  chat sessions; MCP servers through `posix_spawn`; the remote access password hash in C++ (`src/pbkdf2.h`, the same
  hashes as Windows' CNG); a crash report from the crash signals. The web UI words the terminal for bash when
  `/props` says `"platform": "linux"`. `web_view` and the recorder stay Windows-only for now.
- **Checked:** the server test gives the same replies in WSL as on Windows, generated text included; the terminal,
  project folders and the media functions tested on both systems (docs/linux-port.md, Progress). Windows: every CI
  target builds, its unit tests pass, the server's replies as release 2026.11.13.09's.
- **Audited:** by Pi with DeepSeek (docs/audit-2026-11-13b.md): no Windows change found; its findings fixed before the
  commit, among them a PDF page error that could end an OCR batch, a wait that could outlive its deadline, the project
  folder checks on Linux, and the crash handler's safety. A stereo file's mix is the channels' average, as on Windows.

## 2026-11-13: the wide-tile GEMM prefetches its next chunks, opt-in (B60 prefill plan 13.2)

- **Why:** on a Pro B60 the 27B's prompt GEMMs run at ~52 % of the XMX peak (~103 of ~197 TOPS), and the tile
  sweep found no better shape than 32 x 64 (docs/xe2-tuning.md section 13): what is left is feeding the engines.
- **What:** `ARC_GEMM_XW_PF=1` prefetches into L1 the weights of the 64-value chunk `ARC_GEMM_XW_PFD` (1 / 2 / 4,
  default 2) chunks ahead, one 2D prefetch per column group (its 1 KB chunk as a 64-byte-wide surface of 16 rows:
  a quarter of the messages two buffer prefetches made); `=2` the activations (2D loads only), `=3` both. ocloc
  `bmg`: no spills, 128 DPAS a superblock as before, +16 messages a superblock for each part. Off by default;
  `bench\xw_sweep.ps1 -Prefetch` tries the nine settings.
- **Checked:** the start-up check passes for each setting; with DPAS emulated (16 lanes, H8) the 4B's logits are
  identical to gemm.cl's at PF 1 (PFD 1 / 2 / 4) and 3; the default path identical to release 2026.11.13.11.
  Without 2D loads (or emulated) only the weights' part is built, and the log says so (found by the review).

## 2026-11-13: a split model keeps its decoded weights when its own share fits `--budget` (B60 prefill plan 13.1)

- **Why:** `plan_weights()` compared the whole model's raw + decoded W8 weights with `--budget`, also on a split, so
  the 27B (~11 GB raw + ~26 GB W8) decoded its weights for every prompt chunk on 2-4 B60s, though a shard of 2 needs
  ~5.7 + ~13 GB. At a 512-token prompt that decode is ~40 % of one B60's prompt time (docs/xe2-tuning.md section 13).
- **What:** each layer matrix counts by the share a shard holds (`tp_weight_share`, `zero/mgpu/engine_tp_shard.h`,
  the same rules as the split itself), rank 0's share on every shard: on an uneven split (the 27B over 3: k-heads
  6 / 6 / 4) the shards must decide alike, or the split's layout check fails it over to one GPU (found by the
  review). Under `ARC_TP_SIM` the budget is divided by the shards, which all sit on the one GPU. The default budget
  (9 GB) is unchanged: the 27B over 2 B60s keeps its weights with `--budget 20`, over 4 with `--budget 10`. One GPU:
  the same sum as before.
- **Checked** (laptop, `ARC_TP_SIM`): the 27B's decision from serverz's `--ctx auto` dry probe; a split's resident
  weights against just-in-time (`--budget 0`), the 4B over 2 / 3 shards, with and without `ARC_H8=1`: logits
  bit-identical; the uneven 27B split over 3 at a budget between its shards' shares loads and runs; one GPU
  bit-identical to release 2026.11.13.11. Speed: the B60s to measure.

## 2026-11-13: Flash Next's PLE history after a snapshot restore (chumbleyjl, PR #15)

- **The bug:** Flash Next's n-gram embedding (PLE) needs the two token ids before each position; the GPU keeps them in
  the PLE layer's state, the host a copy that `forward()` refreshes (`ple_sync`). `verify()` (speculative decoding)
  embeds without that refresh, so a verification right after restoring a snapshot used the ids of the continuation
  that was dropped. On a native Linux B70 a replayed reasoning answer drifted at character 344.
- **The fix:** both restores refresh the host's ids from the restored state: `restore_host()` (the PR) and
  `restore(slot)`, the device snapshot, which had the same gap (added to the PR; the server uses both). `runz
  --snap-test` checks a verification straight after each restore against a cold one, bit for bit, for a Flash Next
  model with MTP.
- **Checked:** the owner's B70 runs: restored and cold continuations bit-identical (two restore paths, 256 tokens
  each). Laptop: other models unchanged (the 4B's `--snap-test` and logits as before; the change runs only with PLE).

## 2026-11-13: expert records copied without their pool's padding (chumbleyjl, PR #14)

- **The bug:** a pool's slots are padded to its largest record. With the RAM tier (discrete cards with free RAM,
  `ARC_XRAM_GB`), a record is copied to the GPU from where it sits in RAM, packed at its layer's own size, and the
  warm-up, demand and deep-prefetch copies read a whole padded slot from it: past the record, past a 1 GiB piece for
  the last one. On a native Linux Arc Pro B70 with a 32 GiB tier that crashed Flash Next; on the laptop it read
  readable memory without a crash.
- **The fix:** every copy takes the layer's record size (`zero/xcache.h`; the deep-prefetch copy added to the PR).
  No kernel or weight change; the padding is never read.
- **Checked:** the 35B-A3B forced into padded pools, RAM tier off and on, the same logits as before bit for bit
  (docs/before-after.md); the B70 owner's runs with 32 / 64 GiB tiers complete.

## 2026-11-13: the peer-access probe on Linux; a newer compute runtime in WSL

- **`mgpu_probe` builds on Linux** (`zero/mgpu_probe.cpp`: the library lookup and page memory through `src/platform.h`),
  so whether Arc cards copy to each other directly on Linux (they cannot on Windows) can be measured by an owner of two
  or more cards on native Linux. WSL cannot answer it: one GPU on the laptop, and ~77 us per GPU round trip there
  against 4.7 us on Windows (the same probe, the same machine), which is also why WSL generates ~15 % slower.
- **WSL's compute runtime 26.40** (Intel's packages for Ubuntu 24.04, in place of Ubuntu's 23.43): the 4B's logits on
  Linux bit-identical between the two runtimes, KL 0.00090 against the f32 reference. Windows' build unchanged
  (mgpu_probe rebuilt, the same output shape). docs/linux-port.md, Progress.

## 2026-11-13: runz runs on Linux (WSL2, the laptop's Arc iGPU)

- **What:** `zero/runz.cpp` and the engine build with g++ 13.3 on Ubuntu 24.04 and run on the iGPU through Ubuntu's
  compute runtime in WSL2. The engine's last Windows calls went behind `src/platform.h` (free RAM, 64-bit seeks, ids,
  environment, path separators) or `#ifdef _WIN32` (the CPU check, power throttling, DXGI's budget, the process list).
- **Measured:** the 4B gives the same 32 greedy tokens as on Windows, 14.7 tok/s (Windows 16.6-19.1), and KL 0.00090
  against its f32 reference (Windows 0.00100; the limit 0.015). Not bit-identical to Windows (another kernel compiler).
- **Windows unchanged:** bit-identical to release 2026.11.13.09 (the 4B, 32 tokens; the 35B-A3B, 16 tokens).
  docs/linux-port.md (Progress) has the build line and what is not tried yet; docs/before-after.md a row.

## 2026-11-13: the web tools on Linux through libcurl (Linux port, issue #11)

- **What:** `tools/web_tools.h` (web_fetch, web_search, the downloads behind them) has a Linux half on libcurl,
  loaded at run time (`src/curl_min.h`, no curl headers needed to build; `libcurl.so.4` from a standard Ubuntu
  install). The same rules as on Windows: public addresses only (each address checked before libcurl connects to
  it), web ports, http(s), redirects by hand, no proxy, the same limits and flags.
- **Checked:** one test program built on Windows (WinHTTP) and Linux (libcurl in WSL) gives the same results for 18
  cases, the refusals included; the Windows serverz's web_fetch / web_search identical to release 2026.11.13.09
  (the Windows code is the same; its Latin-1 conversion moved into a function both halves use).

## 2026-11-13: the HTTP server runs on Linux (WSL), its first Linux build

- `tests/test_http.cpp` (the HTTP server with its test client) builds with g++ 13.3 on Ubuntu 24.04 in WSL, with
  `-Wall -Wextra` and no warnings, and passes all its cases there. The files step 1 of the port moved behind the
  platform layer pass a Linux syntax check. Fixed on the way: the log (`src/log.h`) used `<io.h>`, `localtime_s` and
  `_isatty`, now behind `#ifdef _WIN32` with `localtime_r` / `isatty` on Linux. Windows unchanged (the same lines
  under `_WIN32`; runz, serverz and test_http rebuilt, test_http passes). docs/linux-port.md, Progress.

## 2026-11-13: `zero-server -Host` / `--host`, as serverz's own option

- **`zero-server start -Host 0.0.0.0`** (also `--host 0.0.0.0`, `--host=0.0.0.0`, `-host:0.0.0.0`): the listen
  address, before only `-ListenHost` (PowerShell keeps `$Host` for itself, so it is an alias of `-ListenHost`, which
  still works). `--port=8091` too. Before, `--host 0.0.0.0` stopped with "unknown option --host: did you mean -Port?".
- The "did you mean" hint knows the aliases and prefers a name with the same first letter on a tie (`--hots`:
  `-Host`, not `-Slots`). Checked with `-DryRun` through `zero-server.cmd`: each form gives serverz `--host 0.0.0.0`,
  the port forms `--port 8091`, and the `=` forms count as given options (restarts keep them). USAGE.md shows both.

## 2026-11-13: the NPU on the website; `bench\npu_try.ps1` for newer NPUs

- **Website:** a card for the NPU next to the GPU (`--npu on`): Qwen3.8 27B 4K prompt 133 -> 153-162 tok/s, Gemma 4
  12B +10 % on a Core Ultra 5 125H; mixture-of-experts and small models leave it off; newer NPUs untested.
- **`bench\npu_try.ps1 -Model <dense gguf>`:** the prompt with the NPU off, on, and with its three shares scaled
  together (x0.3 / 0.5 / 0.7 / 1.3), the time the GPU waited for it, and the KL against NPU-off over two 4,096-token
  perplexity chunks. The shares were set on the 125H, whose GPU does ~8.6 int8 TOPS; a Lunar Lake or Panther Lake
  GPU with XMX is several times faster and likely wants a smaller share. The 125H's 27B at 4K: off 128.4 tok/s, on
  151.4 (+18 %), x0.3 / 0.5 / 0.7 / 1.3 129.3 / 137.9 / 133.5 / 125.8; KL 0.0012-0.0034 (limit 0.015).

## 2026-11-13: Qwen3.8 Flash Next over several GPUs (`--gpus N`)

- **Why:** over 4 Pro B60s (96 GB) Flash Next's 52 GB of experts fit in the GPUs' memory instead of streaming from
  the SSD (manoreken2, issue #4). `--gpus` refused it until now.
- **How it is split** (docs/multi-gpu.md, "Flash Next"): the 512 experts by expert as the 35B-A3B's (128 per GPU over
  4, each GPU streaming and caching only its own); DeltaNet by k-head; attention by kv-head over 2 GPUs, whole on
  every GPU over 3-4; the hyper-connection mixers, PLE, the QSA indexer and the shared expert whole on every GPU.
  Each block's output is summed over the GPUs into the block-output buffer, then added to the 4 residual streams as
  on one GPU.
- **Accuracy** (laptop, `ARC_TP_SIM`, KL against the f32 reference on 450 tokens, prompt / decode): one GPU 0.0168 /
  0.0151, over 2-4 GPUs 0.0140-0.0176; with `ARC_FN_PRECISE=1` one GPU 0.0093 / 0.0096, split 0.0083-0.0110. One GPU
  and the existing splits (27B, 35B-A3B) give the same logits bit for bit as before.
- **runz:** `--kl-ref` with `--gpus` measures the prompt path too (before: the tokens one by one only).
- Speed on several cards is to be measured by their owners.

## 2026-11-13: the HTTP server's sockets behind the platform layer (Linux port, issue #11)

- **What:** `src/http.h` (the server's HTTP layer) no longer calls Winsock or Win32 directly: its sockets go through
  a new `src/platform_net.h` (socket setup, accept, send / receive with time limits, the poll that sees a client
  leave, shutdown, the library's start), its media files (`/files/<id>`, Whisper's recordings, with Range) through
  `plat::SeqFile` in `src/platform.h`. Each has a POSIX half, so the file can build on Linux.
- **Windows unchanged:** every call is the one made before, with the same arguments. Checked with the 4B against
  release 2026.11.13.09's serverz: `/health`, the web UI, `/v1/models`, keep-alive, HEAD, a plain and a streaming
  chat (the same text), a stream the client closes after five events (the next request answered at once), two
  clients at once, a chunked request body, a 3 MB file in full and by four ranges (416 included); `test_http` passes.
  No speed or logits change (the engine is untouched). Not compiled on Linux yet. docs/linux-port.md, Progress.
- **Also on the platform layer:** the web_view proxy's sockets (`tools/web_view.h`) and `tests/test_http.cpp`'s
  client. web_view checked against release 2026.11.13.09's serverz: the same replies for an https and an http page
  and a refused port.

## 2026-11-13: a fuller GEMV sweep for generation on discrete cards (`bench\decode_try.ps1`)

- **Why:** a Pro B70 generates the 27B at 32.2 tok/s, 30.8 ms a token, where reading its 11.3 GB of weights at the
  measured 547 GB/s would take ~20.7 ms (issue #12): ~10 ms a token goes somewhere else.
- **New rows:** `ARC_GVROWS=8`, `ARC_GV4=0`, the IQ3_S path at 1 to 8 rows, and for MoE models the verification's
  experts' down GEMV at 1 / 2 / 8 rows (`ARC_MOE_GR_DN_S`) and `ARC_MOE_GRF=128`. **Generation after a long prompt**
  (`-Ctx`, 16,384 by default): plain and the generation attention's switches (`ARC_ATTN_DEC_GRF=128`,
  `ARC_ATTN_DEC_SG=256 / 1024`, `ARC_ATTN_DEC_SMAX=128 / 512`), with a per-kernel profile there too.
- Run on the laptop with the 4B (`-N 32 -Ctx 2048`): every row runs, the bit-identical switches give the same
  tokens as plain. The B60 / B70 owners to measure.

## 2026-11-13: gpu_bench's FP16 vector test fixed; a 32-wide FP16 row on Xe2 (issue #12)

- **Why:** a Pro B70 measured FP16 (vector) at 21.4 of 45.9 TFLOPS on paper (47 %), a B580 the same share
  (friskens, issue #12).
- **What ocloc shows** (bmg-g21): a 16-lane sub-group's f16 multiply-add compiles to `mad (16|M0) :hf`, half of
  Xe2's 64-byte register, so it runs at the FP32 rate; a 32-lane one compiles to `mad (32|M0) :hf`, the whole
  register, the packed form. Also, the test started every lane from the same values, and ocloc then made the chains
  scalar (`(W) mad (1|M0) :hf`): the values now differ per lane.
- **`bin\gpu_bench.exe`:** the FP16 row with per-lane values, and a new row "FP16 (vector, 32-wide)" on Xe2 / Xe3
  (on Xe-LPG, 32-byte registers, 16 lanes already fill one: the laptop's 125H 7.66 of 7.88 TFLOPS, 97 %). The B70's
  number for the new row is to come.

## 2026-11-13: wider H8 tiles to sweep (B60, Arc 140T); the multi-GPU sum overlap merged

- **Tiles beyond 32 x 64, opt-in, for a sweep** (`bench\xw_sweep.ps1 -Wide`, docs/xe2-tuning.md section 11): on
  16-lane cards `ARC_GEMM_XW_NC=6` (32 x 96: a width's first 96-column blocks, the rest 64 wide from a column offset)
  and `8`, `ARC_GEMM_XW_TM=64`; on the 140T `ARC_GEMM_XW_NC=4` and `ARC_GEMM_XW_TM=64`, and six more `xw_peak`
  variants. ocloc at 256 registers: on a B60 32 x 96 spills ~2 bytes and is the one wider tile that loads less per
  DPAS; 32 x 128 and 64 x 64 spill heavily. Defaults unchanged; every shape checked bit for bit (start-up check, and
  the 4B's logits with DPAS emulated).
- **Merged: the multi-GPU FFN sums beside the next chunk's work** (`ARC_TP_OVERLAP=1`, opt-in; the entry of
  2026-11-12 below). After the merge: one GPU identical to release 2026.11.13.06, and the 27B split over 2 / 3
  simulated shards identical to that release's with the switch off and on.

## 2026-11-13 (morning): split models with the wide tiles measured; Flash Next over several GPUs queued

- **A split 27B on Pro B60s with the wide-tile H8 GEMM** (release 2026.11.13.05, issue #4): the 4K prompt over 2 GPUs
  1,368.8 -> 1,596.6 tok/s, over 4 1,734.0 -> 1,887.6; website, docs/multi-gpu.md.
- **Queued: Flash Next (qwen4exp) over several GPUs** (asked for in issue #4); refused with a message today.

## 2026-11-13 (morning): the Linux port, Whisper's model file through the platform layer

- **`plat::FileMap::open_fs`** (`src/platform.h`): a file opened by a `std::filesystem::path` (CreateFileW on Windows);
  Whisper's model.bin (`src/whisper.h`) is mapped through it. Windows: the same calls and messages as before. Checked
  against release 2026.11.13.05: a synthesized 8-s clip transcribed with large-v3 gives the same text and JSON (and the
  same speed, 1.6-1.7 s), a missing model the same error; runz's logits identical. Left (as before): the model path
  goes through a narrow string on its way, so a folder name outside the code page still fails.

## 2026-11-13 (dawn): the wide-tile H8 GEMM on by default on discrete cards (a B60: 27B 4K prompt +21 %)

- **`ARC_GEMM_XW` on by default where H8 is** (the Qwen dense models on discrete cards with 16-lane XMX; it was on only
  in the Arc 140T preset): the H8 prompt GEMMs with 32 x 64 tiles per sub-group (`gemm_xw.cl`, QUEUE 33.4), checked
  bit for bit at start. A Pro B60's sweep (issue #4, manoreken2, `bench\xw_sweep.ps1`), Qwen3.8 27B: 512 / 4K / 16K
  prompts 691.1 / 1,066.5 / 978.9 -> **716.8 / 1,291.7 / 1,169.5 tok/s**, logits identical; 32 x 32 tiles 739.5 /
  1,267.5 / 1,147.6, 16 x 64 and 32 x 16 slower than without. `ARC_GEMM_XW=0`: as before. The laptop's path unchanged
  (runz's logits identical to release 2026.11.13.04). The run of 2026-11-12 that kept it off (the default faster at every
  size) was on a slowed card: its default's passes fell from 486.6 to 421.3 tok/s and it measured 316 GB/s against 433
  (docs/xe2-tuning.md section 11).
- **The chunked DeltaNet on XMX stays off** (`ARC_GDN_CHUNK=3`, QUEUE 33.1): on the same B60 the 27B's 4K prompt 918.3
  tok/s against 1,087.1 (`gdn_chunk_x` 886 ms against `gdn_recur`'s 290), KL 0.00102 against the sequential kernel;
  the vector forms 886-893 tok/s.

## 2026-11-13 (before dawn): the Linux port, the expert file's writing through the platform layer

- **`plat::DirectWriter`, `page_alloc` / `page_free`, `trim_working_set`, `replace_file`, `remove_file`,
  `last_error`** (`src/platform.h`): the expert file's writing (`ExpertStore::build`, zero/expert_store.h) uses them,
  so expert_store.h has no Windows calls left. Windows: the same calls as before (an unbuffered write-through file,
  VirtualAlloc, SetProcessWorkingSetSize, MoveFileExA). Linux: O_DIRECT writes (plain where a filesystem has none),
  mmap, rename. Checked against release 2026.11.13.03: two test models' expert files written again by both builds
  byte-identical (33.4 MB each, no .tmp left), and the logits identical for the 35B-A3B, Flash Next and the 4B.

## 2026-11-13 (night): the Linux port, the expert file's reads through the platform layer; B60 numbers

- **`plat::AsyncFile`** (`src/platform.h`): a file read without the OS file cache, reads in flight on numbered slots;
  the expert store (`zero/expert_store.h`) reads its experts through it. Windows: the same calls as before (unbuffered
  overlapped reads, an event per slot). Linux, a first form: `O_DIRECT` with `pread` (buffered where a filesystem has
  no `O_DIRECT`), `io_uring` later. Checked against release 2026.11.13.02: logits identical for the 35B-A3B (experts
  cached) and Flash Next (34.9 GB of experts read from the SSD in the run, 4.5-6.0 GB/s against 5.4), and the 4B.
- **A Pro B60's numbers** for the rotation reuse and the swiglu skip (issue #4): the 27B's 4K prompt 1,024.5 -> 1,080.9
  tok/s (+5.5 %); website and README updated.

## 2026-11-13 (early morning): the Linux port, model files through the platform layer

- **`plat::FileMap`** (`src/platform.h`, docs/linux-port.md step 1): a file mapped read-only, in three steps (open,
  size, map). GGUF model files (`src/gguf.h`, the parts of a split model too) and the DFlash2 drafter's safetensors
  (`zero/engine_drafters.h`) use it; on Linux it is `open` / `fstat` / `mmap`. On Windows the same calls, checks and
  messages as before: runz's logits identical to release 2026.11.13.01 for the 4B, a split GGUF (Flash Next, 2 parts)
  and the 27B with its DFlash2 drafter (the same greedy text); a missing and an empty file give the same errors.

## 2026-11-13 (night): the Linux port's first piece, a platform layer

- **`src/platform.h`** (docs/linux-port.md, step 1): the GPU runtimes' loading (`ze_loader.dll` / `OpenCL.dll`,
  on Linux `libze_loader.so.1` / `libOpenCL.so.1`) and the user's home folder (`%USERPROFILE%`, on Linux `$HOME`)
  behind one small interface; `zero/ze_min.h`, `src/cl_min.h`, `zero/clrt.h` and `src/app_dir.h` call it. On Windows
  each call is the Win32 call made before: runz's output and logits identical to release 2026.11.12.19, all 13
  packaged programs and the bench / test tools build. Nothing runs on Linux yet; files, mapping, sockets and processes
  follow.

## 2026-11-12 (midnight): the H8 down GEMM reads the up GEMM's output; `runz --n 0` fixed

- **No `swiglu_quant` before an H8 down GEMM** (QUEUE 33.3). In a prompt chunk, the up GEMM already writes
  silu(gate) * up in f32, and `swiglu_quant` only copied those values for the H8 rotation (and wrote int8 rows that an
  H8 GEMM does not read). The down GEMM's rotation now reads the up GEMM's output itself, and `swiglu_quant` is left
  out (`ARC_H8_SWI=0`: as before). Bit-identical: 4B and 27B logits on and off (a 711-token prompt, padding rows in its
  last chunk), and a two-shard split (`ARC_TP_SIM`); the default laptop path identical to release 2026.11.12.18.
- Laptop, `ARC_H8=1 --bench-pp 2048`, 2 alternated rounds of 3 runs: 27B 120.7-123.0 -> 123.9-125.3 tok/s (+2-2.5 %;
  `swiglu_quant` 495-511 ms gone, the rotation 23-75 ms slower as it reads f32 values of its own), 4B 823-898 -> 911-958
  tok/s.
- **`runz --bench-pp N --n 0` crashed** after the prompt runs (an empty list of step times was read), and the crash lost
  the `pp` lines still buffered: the generation summary is now printed only when `--n` is above 0.

## 2026-11-12 (late): H8 prompt GEMMs on the same input rotate it once

- **The H8 prompt GEMMs** (on by default on discrete cards; `ARC_H8=1` elsewhere) rotated their input before each
  GEMM, even when the next GEMM reads the same input: q / k / v, gate / up, and DeltaNet's qkv / z. Those now rotate
  it once (QUEUE 33.3; `ARC_H8_REUSE=0` rotates before each as before). The same kernel on the same input, so the
  results are bit-identical (4B and 27B logits, a 711-token prompt, on and off; a split over two shards with
  `ARC_TP_SIM`; the default laptop path's logits identical to release 2026.11.12.17).
- Laptop, `ARC_H8=1 --bench-pp 2048`, alternated, 2 rounds of 3 runs: `h8_act` 800 -> 512 launches and 111 -> 83 ms
  on the 4B, 400 -> 256 and 463-501 -> 344-347 ms on the 27B; the prompt 4B 922-927 -> 934-937 tok/s, 27B 118.9-121.6
  -> 120.9-123.4 tok/s (about +1-2 %). On a B60 `h8_act` was 14 % of the GEMMs' time (2026-11-06): to be measured
  there.

## 2026-11-12 (night): Gemma's long-prompt attention, three shapes measured at 32K (none faster); the Linux plan

- **Gemma 4 12B, 32K-token prompt, one run each on the laptop** (the head-512 global attention, `attn_fa_gh`; the
  12B's 16 q heads per kv head spill 416 bytes per thread as it is): as it is 375 s (with `--prof`); two query rows
  per work-group (`ARC_FA_GR=2`) 866 s (7.5 KB spilled); 4 sub-groups of 8 dims (`ARC_FA_FS=4`) 1,018 s; and a new
  switch, **`ARC_FA_HL=n`** (n of the 16 q heads per work-group, the rest in other work-groups: no spill, each key row
  read 16 / n times) 418 s with 8, 564 s with 4. All bit-identical (12B logits, 2,311-token prompt, against the
  default and against release 2026.11.12.16). So the spill does not bound this kernel; the key reads do: the default
  stays, `ARC_FA_HL` is opt-in (for discrete cards to measure).
- **A Linux port: the plan** (issue #11), [docs/linux-port.md](docs/linux-port.md): what is Windows-only (measured by a
  search of the sources), the order (a platform layer with the Windows build bit-identical, then runz, serverz headless,
  packaging), and how to test it (WSL2 on the laptop; a 285H on Ubuntu for the speed). Nothing built yet.

## 2026-11-12 (evening): the fixes of DeepSeek's audit (docs/audit-2026-11-13.md)

A static audit by DeepSeek-V4.1-Flash through Pi (read-only tools, no server), every finding checked in the code:
- **MCP:** stopping an MCP server whose child left the job and still holds the pipe no longer hangs: a reader that
  does not end after 5 s of cancels is left behind, its client kept alive so it reads nothing freed.
- **Model files:** a GGUF may hold at most 1,000,000 tensors or keys, 64 M array elements and 1,024 split parts,
  refused before anything is allocated (a crafted 1-2 GB file could ask for 10+ GB of RAM).
- **PDFs:** object numbers, counts, page indexes and offsets range-checked before they are cast (undefined behaviour
  on a hostile file's 1e999).
- **The `--ctx auto` cache:** a damaged row is skipped and computed again ("invalid stoi argument" failed the load; a
  row cut inside its digits gave a 12-token context); `ctx-auto.txt` keeps its newest 1,000 rows past 512 KB.
- **Chats:** a `CHAT.JSON` in a chat's folder is the chat's own file (Windows' names are case-blind), not a user file.
- **The log and `/metrics`:** control bytes from a model file or a request (CR, ESC, NUL) show as `?`.
- `.gitignore`: video recordings under `tests/data/` too; `docs/logging.md`: three drifts corrected.
- Results unchanged: runz's output and logits identical to 2026.11.12.15; the PDF tests (300 damaged PDFs) pass.

## 2026-11-12 (evening): the sums in pieces on by default; the GEMV prefetch for MoE models on discrete cards

From a Pro B60 owner's runs (issue #4, package fffaf1a) and a Reddit user's two Arcs:
- **`ARC_TP_PIPE` is on by default** (a split model's prompt sums in pieces, both link directions at once): the 27B's
  4K prompt over 2 B60s 1,298.9 -> 1,368.8 tok/s (+5 %), over 4 B60s 1,629.6 -> 1,734.0 (+6 %); a 27B IQ4_XS 32K
  prompt over two Arcs (the second on PCIe x4) 903.9 -> 1,033.7 (+14 %). The same logits bit for bit (laptop,
  `ARC_TP_SIM`, 2 and 3 shards, against `ARC_TP_PIPE=0`). `ARC_TP_PIPE=0`: as before.
- **The single-token GEMV's prefetch (`ARC_GEMV_PF`) for MoE models too** on discrete cards: the 35B-A3B's generation
  79.93 -> 88.91 tok/s on a B60 (+11 %; dense models had it already). Bit-identical. An earlier run (2026-11-09, older
  code) had shown the opposite; asked for a rerun. `ARC_GEMV_PF=0`: off.
- **Measured and kept as they are:** `ARC_GEMV_GU=1` (gate and up in one launch) 22.79 against 23.72 on the 27B, so
  off; the wide XMX tiles (`ARC_GEMM_XW`) slower than the B60's default at every size (27B 4K: 992.9 default, 944.6
  at 32 x 64), so off on discrete cards; `ARC_BATCH` no gain on the 27B (35B: 85.1 at 16, not taken with the prefetch
  on, to measure together).
- **DeepSeek-V4.1-Flash ran on real hardware for the first time** (IQ2_XS, one B60, 1 TB of RAM): the expert file
  (161.8 GB) written in 129 s, "The capital of France is" -> " Paris." (top token 0.90), 3.6 tok/s with 9 % of the
  experts on the GPU, the rest from RAM.

## 2026-11-12 (evening): the GPU's fatal errors in words; the launcher's "Copy for an issue"; release names that sort

- **A GPU error that ends the process now says what it was** (an `E` line): "device lost: the GPU was reset, by a
  driver timeout or a fault; the process must restart", "out of memory: other programs, or this one, use the GPU
  memory", "not initialized: the Level Zero driver did not start", on `ZE_CHECK`'s line and on the kernel launch and
  wait errors. A device allocation that fails is an `E` line too (it was an `I`), with what to do, followed by the GPU
  budget, its use, the engine's allocations and the free RAM (the line `ZE_CHECK` already printed).
- **The launcher's log tab: "Copy for an issue".** The log since the start (its first lines name the build, system,
  GPU and switches) as a GitHub code block, with your user folder as `%USERPROFILE%` and your user name taken out of
  paths; 2,040 lines at most (the first 40 and the last 2,000).
- **Release names that sort (manoreken2, issue #4):** GitHub lists files by name, so `2026.11.12.13` came after
  `2026.11.12.9`. From tomorrow the counter has two digits (`2026.11.13.01`), and `scripts\make-package.ps1 -Release
  <number>` puts it in the package's name (`inferzero-2026.11.13.01-<commit>-win64.zip`); without it, as before.

## 2026-11-12: a split model's automatic context sized per GPU; -Gpus in zero-server, zero-pi and the launcher

- **`--ctx auto` with `--gpus N`** sizes the context for one GPU's share (a dry probe of shard 0 of N) instead of the
  whole model on one GPU: a model bigger than one card got only 4,096 tokens (e.g. a 27B over two B580s). Laptop:
  the 27B's weights per GPU 10.94 -> 5.47 GiB on 2 GPUs, the context's cost per 1K tokens halved; the 4B split over 2
  (`ARC_TP_SIM`) loaded at 262,144 tokens, 5.41 GiB on each GPU. A model that cannot be split is sized as on one GPU.
- **Start a split model from the scripts:** `zero-server -Gpus N`, `zero-pi --gpus N`, a "GPUs (one model split)"
  field in the launcher (kept on a restart like `-Slots`; the memory estimate per GPU). `serverz --list-models --gpus N`
  and `/props` "gpus": Pi's model list gives each model the context a split server loads it with.

## 2026-11-12: a split model's FFN sums beside the next chunk's work (opt-in, `ARC_TP_OVERLAP=1`, stage 1)

- **Why:** a tester's two Arcs (27B IQ4_XS, 32K prompt over 2 GPUs) spent ~31 s of a 31.7-s pass inside the 1,024
  sums, the GPU mostly idle while its thread waited; `ARC_TP_PIPE=1` gave only +14 %.
- **What:** in prompts that run layer by layer (just-in-time weights, longer than a chunk) each shard's sums go to a
  sum thread of its own, with its own command lists and kernels (`zero/mgpu/engine_tp.h`, `TpOverlap`). Chunk c's
  FFN sum is waited for only when the next layer reaches chunk c, so the GPU computes chunk c+1's attention while it
  crosses PCIe. Attention / DeltaNet sums are still waited for at once. One more partial buffer per GPU (80 MB for the
  27B at chunk 4096). Dense models only (not the 35B MoE); generation and chunk-by-chunk prompts unchanged.
- The sums run the same code as before (`tp_reduce_rs` / `_pipe` now take their buffers as arguments) in the same
  order on every shard: **the logits are the same bit for bit** with the switch on and off, and off equals the build
  before. Checked: see `docs/before-after.md` (2026-11-12) and `docs/multi-gpu.md`, "Sums beside the next chunk's
  work".
- **Failsafes:** a sum's error is thrown on the main thread; a pass that stops with sums queued fails the split model
  so the others leave their barriers; the hang tests (`ARC_TP_HANG`) end as before.
- Found on the way: on a GPU with one compute queue (the laptop's iGPU) a GPU-side wait of one list for an event of
  the other never ends; every wait between the two lists is a host wait first.
- **Off by default, speed unmeasured** (the laptop has one GPU). Stages 2 (the attention sums hidden too) and 3
  (chunk-major prompts) are written up, not built.

## 2026-11-12: the server's log, as llama.cpp's; GET /metrics, as vLLM's

[docs/logging.md](docs/logging.md) describes all of it.
- **Every line has a time and a level:** `2026-11-12 14:58:09.716 I ...` (E / W / I / D). Each line is written whole
  under one lock, so a line built in parts no longer gets another thread's text inside it. The old
  `fprintf(stderr)` calls in `src/`, `zero/` and `tools/` go through the log (all but the CLI tools' usage texts and
  the crash report) (`src/log.h`, force-included like the CPU check). runz and the tools print
  as before, byte for byte: runz's output and logits were checked against 2026.11.12.12's.
- **Options, llama.cpp's names:** `--log-verbosity N` / `-lv N` (0 errors ... 3 debug; `ARC_LOG_LEVEL`),
  `--log-timestamps`, `--log-colors`, `--log-file`, `--log-disable`.
- **At start:** the build, Windows, CPU and RAM, the GPU (name, driver, EUs, clock, memory, XMX), and every `ARC_*`
  switch set (secrets as "(set)").
- **At each model load:** the model's shape (arch, layers, heads, vocab, trained context, experts, file). With
  `--ctx auto`, how the GPU memory was shared out: kept free, snapshots, encoders and speech, weights, drafter, buffers,
  context per 1K tokens, what is left.
- **Per request:** an access line (method, path, status, bytes, time, client). Polls show at debug only. An error
  reply is a W / E line with its message (an overflow says the prompt and the context sizes). The completion line
  adds the time to the first token, the context used / served and the slot. At `-lv 3`, llama.cpp's
  `prompt eval time` / `eval time` / `total time` lines.
- **Loading:** the `progress:` lines (read by zero-server and the launcher, without the prefix) are one per 5 points or
  2 s: ~20 a load instead of ~100.
- **`GET /metrics`:** Prometheus' format with vLLM's names under `inferzero:`. Requests running / waiting, context use,
  tokens, prefix-cache hits, drafts accepted, finish reasons, HTTP requests, and histograms of the time to the first
  token, the end-to-end latency, the time per token, the prompt and generation times and sizes. Numbers only.
- **Old logs:** the newest 10 as `.log`, older ones each in a zip of the same name (about 10x smaller), and those older than 90
  days or past 200 MB removed.

## 2026-11-12: Pi's context for every model counts speech to text

- **Pi's model list now gives each model the context a switch to it would really get.** With Whisper or Qwen3-ASR
  loaded, the server keeps their GPU memory free when it sizes a model's context (`--ctx auto`), but Pi's list
  (`~/.pi/agent/models.json`, written by `zero-server` / `zero-pi` at each start) took the other models' contexts
  from `--list-models`, which did not: after `/model` inside Pi, Pi could count on more context than the server
  served, and compacted only after an overflow error.
- The server's `/props` reports `speech_reserve_bytes` (the GPU memory it keeps for speech to text now);
  `serverz --list-models --speech-reserve BYTES` keeps that much free in every model's context, as a load does;
  `zero-server`'s Pi sync passes the running server's value. The running model's context still comes from the
  server itself. Without speech to text nothing changes.

## 2026-11-12: `xw_peak`, the Arc 140T's XMX prompt GEMM in TOPS; layouts in the DPAS order to measure

The 140T's prompt GEMM (`gemm_xw8`, 32 x 16 tiles) runs the 27B's FFN at ~23 int8 TOPS, ~30 % of the 76.75 its
owner's `gpu_bench` measured; the whole 4K prompt ~16 TOPS. Toward ~80 % (issue #5), a bench first:
- **`bin\xw_peak.exe`** (`bench\xw_peak.cpp`, in the package): the GEMM alone at the 27B's FFN shapes (gate, up with
  the fused SwiGLU, down in 4 split-K pieces; `--shape NxK[:a]`, `--m`), the engine's launch geometry, TOPS and the
  share of the int8 peak it measures in the same run; each variant's output compared bit for bit with the default.
  It also prints what the f16 DPAS keeps (products, the sum inside one DPAS, the accumulator, chained against
  added in f32): which of them loses bits would say how to fix the chunked DeltaNet on XMX, which missed its
  start-up check on the 140T by about f16's precision (QUEUE row 4). About a minute; 8-lane GPUs only.
- **`gemm_xw8.cl -DXW_PACKA / -DXW_PACKW`** (not used by the engine): activations and weights in the order the DPAS
  operands take them, made on the CPU by the bench. ocloc `arl-h`, 256 registers, no spills in any: the main loop's
  instructions per DPAS 11.8 (default) -> 5.7 (both, 32 x 16) -> 4.1 (both, 32 x 32), its register moves 399 -> 0,
  its loads ~2.6 -> ~1.6 -> ~1.0 per DPAS. The 32 x 32 tile also loads 1/3 fewer bytes per DPAS than 32 x 16.
- Checked on the laptop (DPAS emulated): every variant's output identical to the default's at three shapes (split-K
  and SwiGLU included); the engine's logits with the kernel before and after the change bit-identical (4B, H8 + the
  wide tile, 853 tokens). The engine's path is the old code unchanged (`#if` around it). The speed needs a 140T.

## 2026-11-12: the fixes of the static audit (docs/audit-2026-11-12.md)

Every finding of the audit fixed (numbers as in the audit):
- **Kernel cache (#3):** one folder per driver (`kernels\drv-<version>\`); at start the old flat files, other
  drivers' folders unused for 7 days and temporary files older than an hour are removed, and the current folder is
  trimmed to `ARC_KCACHE_GB` (default 2 GB) by last use. Each process writes under a name of its own before the
  rename, so two compiling the same kernel cannot install a mixed file. The first start after the update compiles
  every kernel once (the laptop's 1.4 GB / 2,797 old files and its warm-up markers went).
- **Launcher (#12):** a Hugging Face file name with `..`, a drive letter or a UNC prefix is refused before anything
  is written (it could write outside the cache). **(#13)** the alias and the drafter path are quoted when the server
  starts. **(#11)** `make-package.ps1` keeps the newest 3 packages in `dist\` (`ARC_DIST_KEEP`).
- **Server:** a request body has a total deadline, 60 s plus 10 s per MiB (#14: a client trickling one byte every
  29 s held a connection); the MCP client keeps a reply only for a request that waits for it (#16); the terminal
  and MCP pipe readers are cancelled with `CancelSynchronousIo`, and a terminal read that still never ends is left
  behind instead of waited for (#15); a folder that cannot be read is remembered for 60 s (#10); the web UI shows a
  stored chat's image or audio only from an address `safeUrl` accepts (#17).
- **Engine and tools:** `runz --ppl-ctx` below 3 and a text shorter than one chunk are refused (#1: 0 divided by zero, 2 gave nan); the DXGI adapter loop stops on
  any error (#5); `ds_norm_rope` refuses rows it cannot hold (#6); `ARC_GVROWS` outside 1-8 and `ARC_MOE_TM_SMALL`
  outside 0 / 1 / 2 / 4 / 8 / 16 are ignored with a note (#8); the GEMV and MoE kernels laid out for 16 sub-groups
  return in a larger work-group instead of sharing windows (#7; logits bit-identical, four models); the bandwidth
  probe's allocation throws instead of ending runz.
- **Build:** the three f32 references `ref_qwen3a`, `gemma4v_ref` and `gemma4a_ref` are built `/fp:precise` like the
  others (#2); every program checks for AVX2 / FMA at start and says so instead of dying with an illegal
  instruction (#4, `src/cpu_check.h`, force-included).
- **Rules:** AGENTS.md says a kernel launched without a local size must not depend on it (#9).
- **Measured for the audit's "needs a GPU" #1:** split-K is not bit-identical to one pass (the pieces' sums in
  another order): 27B, KL against `ARC_GEMM_SPLIT=0` mean 0.00067, max 0.0017, the same greedy tokens.

## 2026-11-12: a split model's prompt sums in pieces (opt-in, `ARC_TP_PIPE=1`)

- **The f16 reduce-scatter of prompt chunks can run in pieces** (`zero/mgpu/engine_tp.h`, `tp_reduce_rs_pipe`),
  after manoreken2's HostCopy (PR #10: a block cut into pieces and copied by two command lists, 1.85x on two B60s).
  Each GPU's rows are cut into 2-8 pieces of ~2 MB. A copy list of its own (a copy engine) puts the pieces to host
  memory while the compute list already sums the pieces every GPU has put, so both directions of each GPU's link
  work at once, where the three steps of the sum ran one after another. Counters in host memory say which pieces
  have arrived; every wait keeps the barrier's time limit.
- The same results bit for bit (the 27B split over 2, 3 and 4 GPUs with `ARC_TP_SIM` on the laptop, chunks of 128
  and 512, 1 / 3 / default pieces, the f16-overflow failsafe forced: every logit the same as without it). The
  failsafes checked with it: a GPU that stops (`ARC_TP_HANG=1:20`) and a wait that fails (`1:20:wait`).
- **Off by default** until it is measured on B60s and B580s: the laptop runs every shard on one GPU and says
  nothing about the speed. Expected: the sums up to ~2x faster on 2 GPUs and ~1.7x on 4. `ARC_TP_PIPE_PIECES=N`
  sets the pieces per GPU block. Generation's per-token sums are unchanged.

## 2026-11-12: gpu_bench's memory read on discrete cards

- **`gpu_bench` and `membw_probe` read random data** instead of a buffer filled with one value. An Arc B580's run
  (Reddit, 2026-11-12) read 1,149 GB/s from 1 GiB, with 456 GB/s on paper and an 18 MB L2: the constant fill made
  the reads cheap, as the discrete cards' memory compression can. The laptop's iGPU reads the same as before (76.2 ->
  77.6 GB/s). Earlier read figures from discrete cards with these tools are not valid; the engine's own probe
  (`runz --prof-gen`, an unwritten buffer: a Pro B60 428 GB/s) was not affected.

## 2026-11-12: DeepSeek-V4.1's tokenizer

- **The `joyai-llm` pre-tokenizer** (DeepSeek-V4.1's GGUFs; llama.cpp's DeepSeek-V3 split, also taken for
  `deepseek-v3`): digits in groups of up to three, runs of CJK ideographs and kana apart, then DeepSeek-V3's word
  rule, applied in turn as llama.cpp does (`src/tokenizer.h`, `pretokenize_ds3`). Before, such models were split as
  Qwen's (single digits), so text prompts gave other tokens than llama.cpp's. Checked against llama.cpp b12292's
  `llama-tokenize` on the real model's vocabulary (its first shard): 16 texts, about 140,000 tokens (edge-case
  Unicode, random codepoint soup, the repository's docs and code), every token the same. Other models' tokens
  unchanged (Qwen3.6-35B and Gemma 4 26B, three texts each, before and after). DeepSeek-V4.1 runs can take text now
  instead of token ids.

## 2026-11-12: the 35B MoE's generation on discrete cards back to its speed

- **`ARC_GEMV_SMALL_WG` is off again by default** (discrete cards, `zero/xe2/`). A Pro B60's `decode_try` on package
  18acafc (issue #4, best of 2): the 35B-A3B generated 55.85 tok/s with it and 80.35 without (+44 %), the same tokens;
  the 27B 23.52 with it, 23.57 without. The single-token GEMV of the small matrices goes back to work-groups of 256,
  as before 2026-11-10. Bit-identical (only the work-group size changes). iGPUs unchanged (they always used 256).
  `ARC_GEMV_SMALL_WG=1` turns it on; `bench\decode_try.ps1` now has a `SMALL_WG=1` row instead of `SMALL_WG=0`.

## 2026-11-12: DeepSeek-V4.1's indexer scores faster, the same results

- The indexer's scores take a lane per compressed row: each row's index key is read once for all its heads (the
  real-widths test model's 1,200-token prompt: 318 -> 21 ms, 763 -> 986 tok/s), bit-identical. It matters more with
  long prompts, where the scores grow with rows x queries. `ARC_DS_IX1=1`: the previous kernel.
- The queries' RoPE reads and writes only the rotated 64 dims of each 512-wide head (65 -> 14 ms on that prompt),
  bit-identical.

## 2026-11-12: DeepSeek-V4.1 prompts nearly twice as fast on the test model

- **Prompt attention takes 16 heads at a time** (`ds_attn_gh`: a lane per key, the 16 heads' queries broadcast, as
  Gemma's head-512 prompt attention does), instead of one sub-group per head that read the keys again for each head
  and paid a reduction and an exp per key and head. The real-widths test model's 1,200-token prompt: attention 1,756
  -> 275 ms, the prompt 407 -> 765 tok/s on the laptop. KL against f32 as before (16-head test model 0.00308 against
  0.00304). `ARC_DS_ATTN_GH=0`: the old kernel. `tools/make_tiny_deepseek41.py --heads N` for such test models.

## 2026-11-12: DeepSeek-V4.1 generation 28 % faster on the test model

- The hyper-connection mixes of a token now run over 16 work-groups instead of one (`ds_mix` 99 -> 18 ms on the
  real-widths test model), and attention of 1-8 rows splits each head's keys over 8 sub-groups (`ds_attn` 90 -> 61
  ms); keys come in vector loads. Generation on the real-widths test model 32.2 -> 41.2 tok/s on the laptop. KL
  against the f32 reference unchanged within noise. `ARC_DS_MIX1=1` / `ARC_DS_ATTN1=1`: the single kernels.

## 2026-11-12: DeepSeek-V4.1's key caches in f16

- **The window ring, the compressed rows and the index keys of DeepSeek-V4.1 are kept in f16** (the chunk's own keys
  rounded the same way, so the results do not depend on how a prompt is cut): half the cache memory, ~325 MB less at
  128K of context on the real model. KL against the f32 reference unchanged within noise (tiny model 100 / 300 tokens:
  0.00295 / 0.00363 against 0.00323 / 0.00361 with f32). `ARC_DS_KV32=1` keeps f32. Saved DeepSeek conversations from
  before (f32) are processed again once.

## 2026-11-11: DeepSeek-V4.1 conversations saved to disk

- **The server's saved conversations now cover DeepSeek-V4.1** (a format of its own, version 3: the window rings,
  the compressed rows and index keys up to the saved position, the pending compressor rows, the Engram history, the
  snapshots' copies). `runz --snap-test` now also saves a conversation with a snapshot to a file, resets, loads it,
  continues, then restores the loaded snapshot and continues again: bit-identical against a fresh run on the tiny
  DeepSeek model and on Qwen3.5 4B.

## 2026-11-11: DeepSeek-V4.1 checked at the real model's widths

- `tools/make_tiny_deepseek41.py --real`: a 4.4 GB test model with the real widths (embedding 5120, 64 heads of 512,
  q LoRA 1280, 8 output groups of 1024, window 128, top-k 512, a 2048-block candidate pool, 32 indexer heads, 384
  experts with 6 active, Engram rows of 256) in 4 layers that cover every layer role, expert FFN 256, experts Q4_0.
  The engine loads and runs it (1,200-token prompt in two chunks: 7.5 s; generation 35 tok/s on the laptop).
- Against the f32 reference: up to 417 tokens every half-layer within 3 % of the reference (attention halves within
  2 % also at 600 tokens, where top-k 512 is active); over 1,200 positions token by token the median KL is 0.001 at
  every depth, the mean 0.049 from positions where an expert near-tie flips (the reference's 6th and 7th experts
  0.014 apart in the case traced): a random-weight router of 384 experts. The real model's check is against
  llama.cpp on the same prompts.

## 2026-11-11: DeepSeek-V4.1-Flash in the server's prompt cache

- **The server's snapshots now cover DeepSeek-V4.1** (`zero/engine_ds41.h` ds_save / ds_load): a follow-up
  request or a new conversation sharing the system prompt resumes from the cached prefix instead of processing it
  again. A snapshot copies what a step leaves besides the position-indexed compressed rows: every layer's window
  ring, the pending compressor rows, the Engram token history (~10 MB on the real model). Checked with the new
  `runz --snap-test` (a snapshot at an odd position, 100 other tokens fed, the snapshot restored, the next tokens'
  logits against a fresh run): bit-identical, device and host snapshots, in one chunk and in chunks of 128; the
  Qwen3.5 4B passes it too. Saved conversations (to disk) are still not for this model.

## 2026-11-11: the Arc 140T's prompts about 40 % faster (gemm_xw8 by default)

- **On the Arc 140T (its preset), the H8 prompt GEMMs now run through `gemm_xw8` with 32 x 16 tiles at 256
  registers.** Measured by its owner (issue #5), Qwen3.8 27B: 512 / 4K / 16K-token prompts 147.6 / 214.1 / 205.4 ->
  204.9 / 298.6 / 283.1 tok/s, the logits identical; the start-time check compares it with the old kernel bit for bit.
  `ARC_GEMM_XW=0` turns it off. Other GPUs: unchanged (it stays opt-in there, `ARC_GEMM_XW=1`).
- `bench\xw_sweep.ps1` on an 8-lane GPU: its "default" row is the old path, so the comparison stays the same.

## 2026-11-11: Gemma's long-prompt attention, an opt-in read pattern and a benchmark for it

- **`bench\gattn_bench.exe`** times Gemma 4's head-512 prompt attention (`attn_fa_gh`) at any depth on random data
  and compares variants bit for bit: the 12B's global layer, 32K deep, 4,096 queries: 4.07 s (1.0 TFLOPS of the
  laptop's 3.9).
- **`ARC_FA_QB=2`** (opt-in): the query of each head read two 16-dim chunks at a time in the scores (half the reads
  of the query). Bit-identical. 16 % faster in the benchmark, 4.5 % less attention time in the 12B's 8K prompt, but
  slower in the 12B's 32K prompt (attention 133 -> 162 s; in the reverse order 133.7 against 139.1 s, still 4 % slower), so it stays off.
- Tried and dropped: one lane per (query row, q head) so keys and values are read once for all lanes, without the
  per-multiply broadcast (bit-identical, but 23-60 % slower: more reads per key than before).

## 2026-11-11: DeepSeek-V4.1-Flash, a first engine path (tested on a small synthetic model)

- **`deepseek41` loads and runs** (`zero/engine_ds41.h`, `zero/kernels/ops_ds41.cl`), written from
  [docs/deepseek41-spec.md](docs/deepseek41-spec.md): the 4 hyper-connection streams with their Sinkhorn mixes, the
  Engram n-gram rows (read by rows from the GGUF, as Flash Next's PLE table), one 512-wide KV head over a sliding
  window plus up to top-k compressed rows picked by the indexer (ratio 2 and 1 compressors, the candidate block pool,
  attention sinks), the grouped output LoRA, and a MoE with 384 experts streamed from the SSD through the existing
  expert path: its router in f32, a sqrt(softplus) choice with the selection bias (`moe.cl -DROUTE_DS`), SwiGLU
  clamped at 10 (`-DSWI_CLAMP`).
- The real model is ~231 GB (ISTA-DASLab IQ1_M + its Engram table): it cannot run on the laptop. It was built and
  checked on `tools/make_tiny_deepseek41.py`, a 39 MB GGUF with the real keys, tensor names and layer roles and random
  weights: KL against the f32 reference (`tools/ref_forward`) 0.0032-0.0039 for 100 / 300-token prompts, in one
  chunk, in chunks of 128 and token by token. Not yet for this model: server prompt-cache snapshots, saved
  conversations, slots, drafters, multi-GPU; the caches are f32 and the kernels plain (speed comes after the real
  model's first run).
- Other models: their logits are bit-identical (Qwen3.6 35B, Gemma 4 26B, Qwen3.5 4B checked against the commit
  before); the MoE kernels' new switches are off for them.

## 2026-11-11: Gemma 4's attention keys in f16 (more context); a faster attention tried and dropped

- **Gemma 4's float attention keeps its K rows in f16** instead of f32, as Qwen3 dense does (`ARC_G4_KF16=0`: f32 as
  before). Half the key memory, so a larger automatic context: Gemma 4 26B 102,400 -> 131,072 tokens (with images
  110,592 -> 131,072; `-std` 131,072 -> 163,840); the 12B and E4B were at their caps already. The same speed (8K
  prompts within 1 %: the laptop's prompt attention is bound by its instructions, not by bytes). Accuracy as f32:
  20-token KL 12B 0.00000, E4B 0.00395 (0.00389 with f32), 26B 0.01013 (0.01014); after an 8,839-token prompt the
  12B's next 33 tokens KL 0.00007 against f32 K, every top token the same. Gemma conversations saved to disk with f32
  keys are processed again once (another layout).
- The automatic context is estimated again once (its cache's layout version is new, and the K row switches
  `ARC_G4_KF16` / `ARC_Q3_KF32` are part of its key: a context sized for f16 K is never taken for f32 K). The
  two-pass fallback attention (`ARC_FA_GH=0`) takes one row a work-group with f16 K (its multi-row form copies f32
  words), the same results. From a self audit of the change.
- **Tried and dropped:** Gemma's prompt attention with the softmax computed once instead of by every sub-group and a
  P.V without a check per key (ocloc: ~2 -> ~1.45 instructions per FMA where it matters). Bit-identical, but no
  faster: 12B 8K prompt 129.6 / 127.5 tok/s against 126.1 / 127.3 (twice as slow with the probabilities in a second
  local array: half the work-groups per core). The scores' loop over the keys, unchanged, is what bounds it.

## 2026-11-11: a GPU benchmark, in the launcher too

- **`bin\gpu_bench.exe`** (and the launcher's More > Benchmark this GPU) measures what the GPU really does: its
  matrix engines (XMX: int8, f16, bf16 DPAS, in the sub-group size its DPAS takes), its vector engines (FP32, FP16,
  int8 DP4a) and memory read bandwidth, each next to the GPU's figure on paper (EUs x maximum clock x the per-EU
  rate of its kind: the rates behind Intel's numbers, a multiply-add counted as two). The kind and generation come
  from the driver's IP version (Meteor Lake 12.70 / 12.71, Arrow Lake H 12.74, Battlemage 20.1, Lunar Lake 20.4,
  Panther Lake 30.x). It writes a result file and a page in `%USERPROFILE%\.inferzero\bench\gpu`: a comparison table
  of every result file in that folder (results from other PCs dropped there too), then a card per GPU in the layout
  of a spec database's page, with its notes.
- The laptop (Core Ultra 5 125H): FP32 3.85 of 3.94 TFLOPS on paper, FP16 7.69 of 7.88, int8 DP4a 12.98 of 15.77
  TOPS, memory 76.2 GB/s. To check the vendors' matrix figures (the 140T: Intel 77 int8 TOPS, a spec database 154;
  a Pro B60 ~197) on the cards themselves.
- `bench/peak_bench.cpp` removed: the laptop-only DP4a / FMA probe it was, with the 125H's EU count fixed in it.

## 2026-11-11: the 140T's H8 GEMM with coalesced loads and a wider tile, opt-in (QUEUE 33.4b)

- **`ARC_GEMM_XW=1` on a GPU with 8-lane XMX** (Arrow Lake H's Arc 140T): the H8 prompt GEMMs, the 140T preset's
  chunks of 512+ tokens included, run through `zero/kernels/gemm_xw8.cl` instead of `gemm_x8.cl`. A 16-column
  group's weights come in 4 block reads instead of 32 single-word ones, an activation row in one instead of two, and a
  sub-group holds 16 tokens x 16 columns (both 8-column halves). ocloc for the 140T (`arl-h`): 90 instructions and
  6.3 memory reads per DPAS instead of 110 and 13.3, no spills at the default register file. Larger shapes
  (`ARC_GEMM_XW_TM=32`, `_NC=2`) need `ARC_GEMM_XW_GRF=256`.
- Bit for bit gemm_x8's results: checked on the laptop with the 140T preset emulated (the 27B at four shapes) and
  at start against gemm.cl. Off until a 140T measures it; `bench\xw_sweep.ps1` finds the 8-lane shapes by itself.

## 2026-11-11: self audit of gemm_xw and the fused GEMV; the 140T's XMX described

- **gemm_xw's start-up check** built its gemm.cl reference with `ARC_GEMM_TM`'s tokens: with `ARC_GEMM_TM=32` and
  `ARC_GEMM_XW_TM=16` it always failed (the reference left rows unwritten) and turned gemm_xw off. It takes 16 now.
- **`ARC_GEMM_XW_TRY=1` on an 8-lane XMX GPU** (the 140T, Alchemist) ran the 16-lane DPAS instead of emulating it.
- **The split-K pieces of an H8 GEMM** come from one helper (`h8_splits`) for gemm.cl and gemm_xw: the pieces decide
  the result's bits, so two copies of the rule could drift apart; the one-token GEMV's kernel and rows likewise
  (`gemv1_rows`, matmul1 and the fused gate + up).
- **`bench\xw_sweep.ps1`** marks a shape "xw not used" when gemm_xw did not run (H8 off, its check failed) instead of
  "identical"; **`decode_try.ps1`** compares `GEMV_GU=1`'s logits with plain's bit for bit (32 steps), not only tokens.
- Checked: the default path's logits as before (4B, 48 steps), gemm_xw = gemm.cl (emulated), GEMV_GU = two launches.
- **The Arc 140T** in docs/xe2-tuning.md section 12: an Alchemist-kind XMX (16 engines of 1024 bits a core, ~77 int8
  TOPS), where the 27B's prompt reaches ~12; its GEMM's loads per DPAS read with ocloc, and QUEUE 33.4b.

## 2026-11-11: gate + up in one GEMV launch (opt-in), website_bench warmed up

- **`ARC_GEMV_GU=1`** (QUEUE 33.5): for one token, the FFN's gate and up GEMVs run as one launch of both matrices'
  rows, each row as in its own launch (bit-identical: every step's logits of the 4B, 9B and 27B). On the laptop no
  faster (27B about 3 % slower, 4B within noise: its iGPU already reads at ~84 % of its bandwidth), so it is off; a
  B60, at 57 % of its bandwidth with 837 launches a token, measures it with `decode_try.ps1`'s new `GEMV_GU=1` row.
- **`bench\website_bench.ps1`** makes one run per model that is not counted before the sizes: a model's first run
  compiles its kernels, which landed in the first size's generation (a B60: the 4B at 128 tokens 12.8 tok/s, 61 at
  512).

## 2026-11-11: the H8 prompt GEMMs with wider XMX tiles, opt-in (QUEUE 33.4)

- **`ARC_GEMM_XW=1`** (GPUs with 16-lane XMX; off until a B60 measures it): the H8 prompt GEMMs (per-column and
  per-token scales, the Qwen dense models' default on discrete cards) run through a new kernel,
  `zero/kernels/gemm_xw.cl`, whose sub-group holds 32 tokens x 64 columns instead of 16 or 32 x 16. A 64-value chunk
  of activations is then loaded once for 64 columns and a column group's weights once for 32 tokens: twice the
  matrix work per byte loaded. On a B60 the 27B's FFN GEMMs ran at ~33 of ~197 int8 TOPS.
- Bit for bit the results of `gemm.cl`: the same integer sums, split-K pieces and epilogue; checked at start bit for
  bit (a difference keeps gemm.cl and says so). `ARC_GEMM_XW_TM` / `_NC` / `_GRF` change the tile;
  `bench\xw_sweep.ps1` measures them against the default and compares the logits.
- Checked on the laptop with DPAS emulated (`ARC_GEMM_XW_TRY=1`): the start-up check passes at four tile shapes and
  the 4B's logits are identical to gemm.cl's H8; without the switch the default path and H8 are bit-identical to
  the build before. ocloc for the B60 (`bmg`): 32 x 64 without spills at 256 registers. For Panther Lake (`ptl-h`)
  the compiler sizes the register file itself when 256 is not asked for (192 at 32 x 64, 96 at the small shapes).

## 2026-11-11: packing a MoE model from the launcher, and deleting its original

- **More > Pack the selected MoE model** in the launcher (or `scripts\zero-server.ps1 pack -Model <name or path>`)
  makes the package `serverz --pack` makes (the GGUF's experts are kept once, not twice) and copies the model's own
  `mmproj` / `mtp-` files into it. It refuses a dense model, a package, a model the running server has loaded (or
  a server that does not say which it has), and a disk without room. The default model (`last-model.txt`) moves to
  the package. Run again on a packed model, it only copies the side files that are missing.
- Then it offers to **delete the original GGUF** (`zero-server remove-original`), with a warning: deleted for good,
  and the package runs in inferzero only. It deletes nothing unless the package's GGUF and expert file are both
  there and the package was made from that very file: a package now holds `package-source.txt`, its source's full path
  (two folders' models of one file name make one package folder). Every part of a split model goes, and in a
  Hugging Face cache the file the snapshot links to; a link whose file is missing stops it before anything goes.

### Self audit of the 2026-11-11 changes

- **`"cache_prompt": false` could make a later answer wrong:** the system prompt's saved state (the hybrid Qwen
  models: the DeltaNet states at its end) stayed after the request dropped the rest, and a later request that shared
  the start of the `cache_prompt: false` prompt got it restored under its own tokens. It is dropped now, and the
  conversation the server held is saved to the session cache first (it was lost).
- **Projector names** match at a `-` / `_` only: `mmproj-qwen3` is no longer Qwen3.5-4B's in a shared folder. The
  launcher's copy uses the same rules, independent of Windows' language.
- **`runz --kl-ref`** takes the prompt in one chunk only with a reference of every position: a last-position
  reference (and `--kl-decode`) checks the passes the server takes, as before 2026-11-11.

### Second self audit (pack and remove-original)

- **A running server picked the original after a pack:** its model list was from its start, so switching to the
  packed model loaded the original GGUF and wrote its whole expert file again next to the package (or failed once
  the original was gone). A model that has a package since, or whose file is gone, now makes it read the list again.
- **The package's record of its source is a file of its own** (`package-source.txt`): the folder's `source.txt` is
  the expert store's, rewritten whenever a same-named GGUF from another folder runs, so it could name a file the
  package was not made from. Packing again a package of another same-named file is refused too.
- **remove-original deletes nothing when any part is open** (a server, another program) and moves the default model
  first: before, it could stop halfway with the default model pointing at deleted files. The launcher's own model
  list being read, or a pack running, no longer counts as a running server; the launcher passes its port; it reads
  the list again only after the delete question; it does not start the model being packed. The free-space check
  leaves out an expert file the engine wrote before (it moves into the package).

## 2026-11-11: Gemma 4 12B's every-position KL check fixed (it was the check, not the model)

- **Why `tests\run_tests.ps1`'s Gemma 4 12B KL read 10.75:** with weights decoded just in time, a prompt of up to
  32 tokens (two-pass models; 40 otherwise) goes through the layers in passes of 8 tokens. After the 20-token test
  prompt the residual stream held the last pass's 4 rows only, and `runz --kl-ref` read rows 0..19 of it: every
  position compared garbage, while the model's own next token and text were right. E4B and 26B (weights resident:
  one chunk) passed.
- **Fix:** `Engine::keep_rows` (set by runz for `--kl-ref` and `--perplexity`) takes the prompt in one chunk, and
  `logits_at()` refuses a row the last pass did not leave instead of reading it. The server is unchanged.
- Checked: Gemma 4 12B KL 0.00000 (max 0.00001), top token 20 / 20; E4B 0.00389 and 26B 0.01014 as before; the
  4B's logits bit-identical; `--perplexity` runs (4B, 2 x 512: 12.11).

## 2026-11-11: the update notice, old packages explained, `cache_prompt`, projectors in a shared folder

- **The launcher said a newer package was out when it was this one** (issue #8): a check made by an older package
  was kept for 20 hours in the data folder every package shares. A check now holds for the package that made it
  (its folder and serverz.exe's time).
- **A package or GSQ conversion from before 2026-11-10 says why it cannot load:** the model list and the launcher
  show what to do (delete the package's folder, then load the original GGUF or `--pack` it again; convert a GSQ
  model again) instead of "NOT supported". The launcher's update bar no longer promises more than it keeps.
- **`"cache_prompt": false`** in a chat request evaluates the whole prompt (llama.cpp's option); it was ignored, and
  a repeated prompt came back from the cache (a user's report from a Panther Lake B390). Checked: 376 tokens
  evaluated again with it, 371 cached without.
- **A projector in a folder of several models** is taken only by the model it is named after (`mmproj-<name>...`);
  in a Hugging Face snapshot folder, or a folder with one model, as before. The first `mmproj*.gguf` of a folder
  went with every model in it (the same report: an unrelated one on a Qwen3.8 27B fine-tune). The log says when it
  found others; `--mmproj FILE` takes any.
- **Measured on a B60 (issue #4):** `ARC_WIDE_ROWS` +2.3 % on the 27B's generation (swiglu_quant -72 %),
  `ARC_GEMV_SMALL_WG` no gain (kept, bit-identical); docs/before-after.md.

## 2026-11-10 (evening): self audit after the transcription crash (docs/self-audit-2026-11-10b.md)

- **A live recording's draft is kept** when its accurate pass is stopped or a part of it fails: before, the partial
  text was written over the whole meeting's draft. Checked through the API: a 5-minute live recording's 70-segment
  draft survived a cancelled pass.
- **A live recording goes on after a failed write** (disk full): the WAV stream's error state is cleared, so the
  page's retry is written once there is room; before, every later piece failed.
- **A recording whose compression failed can be merged** (it was refused for good as "still being compressed").
- **Model files checked against their dimensions when loaded:** a tensor with more rows than the model's dimension
  overflowed a host buffer (`load_w_pad`); attention, DeltaNet and FFN matrices and the norms are now checked
  (`expect`, `load_vec`); `expert_used_count` 0, `full_attention_interval` out of range, tensors with too few
  dims and short scale vectors are refused with the tensor's name.
- **Launches:** a zero-size one runs nothing, one past 32 bits is refused. Staging buffers made again drop their
  "already decoded" mark; the crash log no longer reads a released kernel; Whisper's copies are checked.
- Checked: every model on the laptop loads and answers, the 4B's logits bit-identical (plain and MTP), Gemma 4
  E4B / 26B KL as before, Qwen3-ASR after a warm-up, Whisper.

## 2026-11-10: prompt attention on XMX by default on discrete cards; website_bench in a package

- **`ARC_ATTN_XMX` is on by default on discrete cards** (Xe2 / Xe3 with 16-lane DPAS; iGPUs unchanged, `=1`
  forces it, `=0` turns it off): a Pro B60's 64K-token prompts 4B +11.7 %, 9B +8.4 %, 27B +2.1 %, 35B-A3B +10.2 %,
  4K prompts +0.2-1 %, logits bit-identical (issue #4, package bb8952f; docs/before-after.md).
- **`bench\website_bench.ps1` ran nowhere but in a git folder:** it asked git for the commit, and in a package
  (no `.git`) Windows PowerShell stopped the whole benchmark at git's error (issue #4). The commit now comes from the
  package's `bin\PREBUILT.txt`, else from git when there is one.
- Found while testing: `tests\run_tests.ps1`'s Gemma 4 12B KL fails (10.75, every position) with the last commit's
  runz too, so not from today. Not its reference (made again: the same KL, and its last position equals the engine's):
  the every-position logits `--kl-ref` takes for the dense 12B are wrong; generation is not affected (QUEUE).

## 2026-11-10: the server's crash at the start of a meeting's transcription, found and fixed

- **What happened:** an 83-minute meeting (two tracks) recorded fine with its live text, then the server ended at
  the start of its accurate pass, every time it was started again (three times), with nothing in its log: an access
  violation in `ze_intel_gpu64.dll` (0xC0000005, offset 0x386975; the same as a crash on 2026-11-04).
- **Why:** the engine's argument cache (`zero/clrt.h`) skipped setting a kernel argument whose value was the same
  as at its last launch. Level Zero keeps the *allocation* an argument was set with, not only its address. The
  server warms Qwen3-ASR's encoder up on 1 s of silence at start, so a recording's first long part grows the
  encoder's buffers (freed, made again); a new buffer at the address of a freed one kept the kernel's argument on
  the freed allocation, and the next launch (`q3a_gather`) read it inside `zeCommandListAppendLaunchKernel`.
  Reproduced outside the server with `asr_testz --warm` (a 1-s clip, then 5 minutes): it crashed with the cache on
  and ran with `ARC_ARG_CACHE=0`.
- **Fix:** every free of Level Zero memory the engine makes goes through `zrt::mem_free`, which counts it; a cached
  argument counts as unchanged only within the same count, so after any free each kernel sets its arguments again
  once. The case that crashed runs (twice, and with its text: the same as without the warm-up); the 4B's logits are
  bit-identical, plain and with MTP; the meeting was transcribed to its end.
- **A crash now names itself in the log** (`src/crash_log.h`, the server): the exception and the address it read,
  the launch the thread was appending (kernel, sizes, arguments, any argument in no live buffer), and the stack
  with module!function (file:line with a .pdb next to the exe).
- `asr_testz --warm` encodes 1 s of silence first, as the server; `tests\run_tests.ps1` runs it on a generated
  300-s clip (section 7).

## 2026-11-10: small kernels and matrices of few rows in a generation step

- **Measured first:** a Pro B60's 27B GEMVs read 68 % of its bandwidth over all; the Q4_K output head 99 %, the
  codebook FFN 64-77 %, the 1,024-row K / V projections 45 % and DeltaNet's 96-row alpha / beta 14 % (issue #4's
  per-kernel profile against each matrix's bytes in the GGUF; docs/xe2-tuning.md section 10). `swiglu_quant` (15 us
  x 64 a token) and `rmsnorm_quant` (7 us x 129) ran one work-group per row.
- **`ARC_WIDE_ROWS`** (on, every GPU): a 1-8 token pass's `swiglu_quant` (Qwen and MoE paths), `gated_norm_quant`
  and `attn_gate_quant` run one sub-group per superblock (as Gemma's `swiglu_quant` did), `rmsnorm_quant` one
  work-group per 16 superblocks; the same arithmetic. `=0`: as before.
- **`ARC_GEMV_SMALL_WG`** (on, discrete cards, `zero/xe2/`): the single-token GEMV of a matrix with at most 512
  sub-groups in work-groups of 64 instead of 256; the same sums. `=0`: as before.
- `bench\decode_try.ps1` has rows for both off, their tokens checked against plain. Not measured yet: the laptop's
  check (bit-identical logits, speed) waits for a free GPU; the B60's speed for its owner.

## 2026-11-10: the GGUF keys are inferzero.*

- **The metadata keys inferzero writes into a GGUF** are `inferzero.package`, `inferzero.experts_file`,
  `inferzero.source`, `inferzero.virtual.names` / `.types` / `.dims` (a package, `zero/gguf_pack.h`) and
  `inferzero.expert_format` (a GSQ conversion, `tools/convert_gsq.py`). The old names `arcinferzero.*` (and
  `arcinfer.expert_format`) are no longer read: a package or a GSQ model made before this is refused when opened,
  with the way out in the message. A package: delete its folder under `%USERPROFILE%\.inferzero\zero\models`,
  then load the original GGUF (its first start writes the expert file again: 15 GB for the 35B, 52 GB for Flash
  Next) or make the package again with `serverz --pack <the original GGUF>`. A GSQ model: convert it again
  (`setup -Models 35b-gsq`). The server's model list shows such a file as unsupported and the log says why, once
  per file; setup no longer counts it as downloaded. The expert file format (`.experts`) is unchanged.
- **The desktop shortcut from before the rename** (`arcinferzero.lnk`, which opened the removed
  `arc-launcher.cmd`) counts as a shortcut only while its target exists, and a new `inferzero.lnk` replaces it.
- `tools/gguf_dump` prints why a file is refused (an old package, a truncated file) instead of aborting.
- Metadata names only: the logits are bit-identical (Qwen3.5 4B, `runz --dump-logits` before and after).

## 2026-11-10: the old command names are gone

- **Removed:** `arc-launcher.cmd`, `arc-server.cmd`, `scripts\arc-launcher.ps1`, `scripts\arc-server.ps1` and
  `scripts\pi-arc.ps1` (the aliases kept at the rename earlier today), zero-pi's `--arc-model`, and the `pi-arc` /
  `arc-server` shims `install-pi` wrote into Pi's bin folder (`install-pi` now deletes them). The commands are
  `zero-launcher`, `zero-server`, `zero-pi` and `zero-recorder` only; scripts and shortcuts that used the old names
  need the new ones.
- **Pi's command shims hold the folder's path:** after the repository folder is moved or renamed (this laptop's was,
  with the project), `zero-pi` and `zero-server` in a terminal fail with a missing-file error until `install-pi` (or
  `setup`) runs again; `install-pi` says so now.
- Also: three stale git worktrees from the old folder pruned; `.gitignore`'s comment names the data folder
  `%USERPROFILE%\.inferzero`.

## 2026-11-10: self audit of the website, logo and renames (docs/self-audit-2026-11-10.md)

- **The package's key filter** (`zero/gguf_pack.h`) is `arcinferzero.` again: the rename had made it `inferzero.`,
  so a re-pack doubled the package keys and a GSQ model's `expert_format` was copied into new packages.
- **Recordings of an older recorder** are recognised by the server (not imported while still written) and block a
  second `zero_recorder start`.
- **`zero/kernels/decode.cl`** is back to its text before the rename (a comment): the kernel cache stays valid.
- **Old names still found:** a model asked for as `arcinferzero/<name>`; `%TEMP%\arcinferzero-view-*` cleaned up; bench
  results recorded as `arcinferzero`; `bin\arc_recorder.exe` of an older build; Pi `settings.json` entries.
- **The alias scripts** return the script's exit code; the web UI's prompt explains the name as infer + zero.
- **Website and docs:** the grid animation, the speed-up claim (2.7-7.4x, as the bars show), numbers that disagreed,
  the code tabs' accessibility; `zero_recorder.exe` spelled right; the recording commands; links to the archived log;
  a note for packages from before the rename.
- Checked: serverz, runz and zero_recorder build; Qwen3.5 4B logits bit-identical to the package from before the rename
  (4ee6693, SHA-256); every changed script parses; the recorder and alias commands run.

## 2026-11-10: the commands start with zero-, as the logo

- `arc-launcher` -> **`zero-launcher`**, `arc-server` -> **`zero-server`**, `pi-arc` -> **`zero-pi`**, `arc-recorder` ->
  **`zero-recorder`** (`bin\zero_recorder.exe`); the files moved (`zero-launcher.cmd`, `zero-server.cmd`,
  `scripts\zero-launcher.ps1`, `scripts\zero-server.ps1`, `scripts\zero-pi.ps1`, `tools\zero_recorder.cpp`) and every
  living doc and help text with them (560 uses in 38 files; the planned `arc-transcribe` is `zero-transcribe`, zero-pi's
  `--arc-model` is `--zero-model`).
- **The old names still work:** `arc-launcher.cmd`, `arc-server.cmd`, `scripts\arc-server.ps1`, `scripts\pi-arc.ps1` and
  `scripts\arc-launcher.ps1` hand over to the new ones; `install-pi` puts `zero-pi`, `zero-server`, `pi-arc` and
  `arc-server` on PATH (shims installed before point at the old scripts, which hand over); `--arc-model` is still taken.
- **The recorder's stop event** became `inferzero-recorder-stop` with the project's rename; `bin\zero_recorder.exe
  stop` / `status` (what `zero-server record-stop` / `record-status` run) now also find a recording an older exe
  started (`arcinferzero-recorder-stop`).
- Checked: `zero-recorder` builds and reports "not recording"; every changed script parses; `zero-server help` and
  `status`, `zero-pi --help`, and the same through `arc-server.cmd`, `scripts\arc-server.ps1` and `scripts\pi-arc.ps1`;
  `zero-launcher -SelfTest`; `install-pi` on this laptop (the four shims; Pi's provider "inferzero" alone).

## 2026-11-10: arcinferzero is now inferzero

- **Why:** Intel's trademark guidelines ask third parties not to put an Intel mark, or any part of one, into a product
  name, and "Arc" is Intel's graphics brand. The new name keeps the rest; the 4 x 4 "Z" logo stays.
- **Renamed:** the code, the scripts, the web UI, the launcher, the website and the living docs (672 uses in 120
  files); packages are now `inferzero-<version>-win64.zip`; the README and the website say "formerly arcinferzero"
  and carry Intel's trademark notice.
- **Carried over by themselves:**
  - the data folder `%USERPROFILE%\.arcinferzero` moves once to `%USERPROFILE%\.inferzero` (the same drive: a rename,
    instant), and the paths in `last-model.txt`, `launcher.json`, `server.json` and `zero\ctx-auto.txt` follow it;
    if a file is held open (an older server running) the old folder is used as it is (`src/app_dir.h`,
    `scripts/app-dir.ps1`); the bench scripts and the launcher's Downloads dialog now ask `Get-AppDir` too;
  - Pi: the provider becomes "inferzero" (the "arcinferzero" and "arcinfer" entries are replaced), and `pi-arc`
    takes `arcinferzero/<id>` and `arcinfer/<id>` as before;
  - the web UI's settings in the browser (`arcinferzero-prefs` is read when `inferzero-prefs` is not there yet);
  - a desktop shortcut `arcinferzero.lnk` counts as the launcher's shortcut;
  - `arc-server` reads a package's `VERSION.txt` and the server log with either name.
- **Kept on purpose:** the GGUF keys packages already carry (`arcinferzero.package`, `.virtual.*`, `.experts_file`,
  `.expert_format`, `.source`: an older engine must still read a newer package); the `ARC_*` switches (settings
  people have in their scripts); the command names `arc-launcher`, `arc-server`, `pi-arc`, `arc-recorder` (renamed
  later the same day: the entry above); history
  (older CHANGELOG entries, `docs/archive`, dated reports, `docs/before-after.md`, `BUGS.md`).
- **Checked:** the ten package exes build; every changed PowerShell script parses; the data-folder move in a test
  profile for the scripts and an exe (the three state files rewritten, JSON's doubled backslashes and the lower-case
  context file included; a second start uses the new folder); `arc-launcher -SelfTest` in the real profile (it moved
  this laptop's data folder; the state files followed).

## 2026-11-10: the logo: a 4 x 4 grid drawing a Z, everywhere

- The "az" circle (two letters of a system font) becomes a drawn mark: 4 x 4 rounded tiles, ten lit, drawing a Z
  for zero; the tiles are the engine's int8 GEMM tiles and its mixture-of-experts slots, only some of them in memory.
  The launcher's accent colours stay (Windows' #0078D4, on a dark theme #59A7E3); the dim tiles are #C9D3DE /
  #2B3440. No font, so it looks the same on every system.
- Where: the launcher's splash, window and tray icon (`Draw-ArcMark` in scripts/arc-launcher.ps1, snapped to whole
  pixels at 16 / 32 px; the tray is accent when a model runs with a smaller green dot, grey when stopped), the web
  UI's `/icon.svg`, and the website's favicon, nav and footer (`site/icon.svg`, byte for byte the server's).
- Checked: `arc-launcher -SelfTest` in light and dark (the splash), the tray icon at 32 and 16 px on a light and a
  dark taskbar, the website in the browser; serverz rebuilt. The concepts compared (the grid, a slashed zero, a gauge,
  a drawn monogram) are in a local research page, not in the repository.

## 2026-11-10: one logo: the launcher's "az" mark on the website and the web UI

- The web UI's icon (`/icon.svg`: the browser tab, and the app icon when installed) was a green chat bubble, and the
  website had an arc of its own. Both are now the launcher's splash mark: a circle in Windows' default accent
  (#0078D4) with a bold white "az" in Segoe UI; on a dark browser theme the accent 35 % lighter (#59A7E3) with a black
  "az", as the launcher draws it on a dark window.
- `site/icon.svg` is the website's favicon and the same SVG the server sends; the website's wordmark is Segoe UI
  semibold, as in the splash. The app manifest lists the icon as `any` (a round mark, not a full-bleed one).
- Checked: the server's SVG is byte for byte `site/icon.svg`; both themes rendered in the browser next to
  `arc-launcher -SelfTest`'s splash picture.

## 2026-11-10: Qwen3.8 Flash Next MTP from its head file (QUEUE F34, GitHub #7)

- **MTP for Flash Next**: its MTP head as a file of its own, llama.cpp's form (`mtp-Qwen3.8-Flash-Next-Q4_0.gguf`,
  base Flash Next's head, in SC117's Swift-1.5 repository), found next to the model or given with `--mtp-model FILE`
  (runz; the server and the catalog list such a model with MTP). Its `blk.48.*` tensors join the model file's tensor
  list (`GgufFile::adopt`), so the existing loaders read the layer; the model's expert file is not touched (the
  layer is left out of it).
- The head as llama.cpp's `qwen4exp` `graph_mtp`: per row and residual stream `eh_proj([rmsnorm(e) * enorm |
  rmsnorm(h_s) * hnorm_s])` (new kernel `mtp_concat_hc`; the (row, stream) pairs as rows of one matmul), then a
  Flash Next layer (mixers, QSA attention with its own KV and QSA state, 512-expert MoE), its next h the layer's
  residual streams, logits through its own head mixer and the model's lm_head. The model's hidden rows for it are
  the residual streams before the head mixer (hc x E: `mtp_hw()`, also in slots, snapshots and sessions).
- Its 512 Q4_0 experts **pinned** in the expert cache: built in the expert file's record form into one device buffer
  (1.41 GiB, counted before the cache is sized; a dry load counts it too), the cache's table row fixed
  (`XCache::pin`, kept when the table is reset), no `ensure()` for that layer. Q4_0 experts with K 640 accepted.
- Laptop, code prompt, 128 tokens: plain 6.65 tok/s, MTP 1 / 2 / **3** / 5 drafts 7.02 / 7.57 / **7.84** / 7.06
  (96 % accepted at 3, 3.88 tokens a pass; more drafts read more experts from the SSD per pass): **3 by default**.
  Greedy text equal to plain on every run; the default path bit-identical to the build before (Flash Next, 35B,
  4B). serverz with DFlash2 and the head: both picked per step.

## 2026-11-10: website benchmark's KL for Gemma with BOS

- **`run-tests.cmd`** (bench\run_tests.ps1) for testers: double-click, leave it running, drag the zip it puts on the
  Desktop into the GitHub issue. It finds the models (Hugging Face cache, packages, and every folder the server
  reads), runs `f33_sweep` (Qwen models) and `website_bench`, keeps the PC awake, writes the user's folder in paths as
  %USERPROFILE%, and packs the logs. `run-tests.cmd quick` (about an hour), `run-tests.cmd quick 27B` (one model).
- **`website_bench.ps1` found no models outside the Hugging Face cache** (issue #4: models in `C:\hf`) and then stopped
  at its summary: it now also asks `serverz --list-models` (model-dirs.txt folders), takes DFlash2 drafters from
  there too, and ends with a plain message when nothing is found. Flash Next's split first part is found too.
- **`mgpu_probe`: host memory <-> GPU one way** (pinned / pageable, compute queue / copy engine, 40 / 256 MB) and every
  GPU at once: the link that MoE experts streamed from RAM come over. The 6.6 GB/s measured on the B60s before was
  GPU -> host -> GPU (two copies), not this. Laptop iGPU: pinned 36.8 GB/s host -> GPU, pageable 12.5, copy engine
  20.5.
- B60 results of 2026-11-10 (issue #4, `f33_sweep`, one GPU): `ARC_ATTN_XMX=1` bit-identical and faster where
  attention weighs most (35B 64K prompt 1,808 -> 1,993 tok/s, +10 %; 27B +2 %; attention kernel time -5 to -15 %);
  the chunked DeltaNet on XMX slower than `gdn_recur` (27B 4K: 900 vs 290 ms), so it stays off.

- `runz --dump-ids` (used by `bench\website_bench.ps1` for its KL against f32) now puts BOS first when the model
  asks for it (`tokenizer.ggml.add_bos_token`, the Gemma models); Qwen ids are unchanged. Without it the KL measured
  a prompt the model never sees: Gemma 4 E4B 0.01644 -> **0.00273**, 26B-A4B 0.09272 -> **0.00479** (480 tokens of
  USAGE.md, laptop). Only the measurement changed; the engine did not.
- runz warns when the model and its context need more GPU memory than the share less the driver's part
  ("does not fit: ... expect paging"); `--must-fit` stops there with exit code 3. `website_bench.ps1` passes it and
  marks such a size "does not fit" instead of measuring hours of paging: Qwen3.8 27B at 131K needs 17.13 GiB, over this
  laptop's 16.5 GiB share (back to its default after a driver update), and had measured 8.6 tok/s and a first token
  after 4.2 hours (at 32K: 14.09 GiB, 125 tok/s). The server's `--ctx auto` already stays inside the share.
- **Qwen3.8 Flash Next in setup's model list** (`setup -Models flash`, the launcher's first run; asked for in issue #4):
  the two IQ3_S parts from ISTA-DASLab (84.5 GB) and bartowski's f16 image projector, copied next to them. The disk
  check counts 141 GB (the first start writes the 56 GB expert file; `serverz --pack` then makes a package and the
  parts can go to a backup disk). `-Models all` leaves it out. A model kept as a package counts as present.
- **Launcher: a Downloads dialog** (Get models, and More > Download models; `scripts\launcher-downloads.ps1`): several
  models of the list at once, or a Hugging Face link (a repository, a folder or a file; the other parts of a split file
  and an image projector ticked with it, the projector copied next to a model in another folder); Pause / Continue
  (curl stopped, the `.part` files kept, resumed with `-C -`); a speed limit (`ARC_HF_RATE`, curl `--limit-rate`),
  changed while it runs; a cut connection tried again without end (5 s doubling to 60 s, back to 5 s once data flows;
  a token or a missing file shown at once instead); models kept as packages count as here. `hf-get.ps1` ends a
  stalled connection after 2 minutes under 1 byte/s (`--speed-time`), so it is tried again. Tested in Windows
  PowerShell 5.1: 5 MB/s measured 4.5-5.0, 1 MB/s 1.0; pause, continue and two cut connections on a 0.67 GB file; the
  first-run welcome dialog is unchanged.
- **Launcher splash screen**: shown as soon as the theme's colours are read, while the fonts and the window are made
  (before, a few seconds with nothing on the screen); the "az" mark in the Windows accent colour, a status line, the
  theme's light / dark colours and rounded corners. Nothing new to load: WinForms and System.Drawing as before, the
  mark drawn in code. It closes just before the window shows (closed in the window's Shown event it was the window's
  owner and took the window with it). `-SelfTest x.png` also saves it as `x-splash.png`.

## 2026-11-09: DeltaNet in chunks and prompt attention on XMX, opt-in (QUEUE F33.1 / F33.2)

For the Arc Pro B60 (issue #4) and the Arc 140T (issue #5); every switch is off by default, the default path is
bit-identical to before (laptop, `--dump-logits` of a ~1,500-token prompt and 24 tokens: Qwen3.5 4B, Qwen3.8 27B,
Qwen3.6 35B-A3B against the build before tonight's work, bb8fd33; `bench\f33_sweep.ps1`'s check, USAGE.md as the
prompt and 16 tokens, all seven models of the laptop: Gemma 4 E4B, Qwen3.5 4B and 9B, Gemma 4 26B-A4B, 27B, 35B,
Qwen3.8 Flash Next).

- **Chunked DeltaNet, `ARC_GDN_CHUNK`** (prompt passes of 32+ tokens; MTP / DFlash2 verification keeps `gdn_recur`):
  - The rule in chunks of 32 tokens: per chunk lg = the cumulative log decay, A = beta exp(lg_l - lg_m) k_l.k_m and
    P = exp(lg_i - lg_l) q_i.k_l; the tokens' deltas by one forward substitution, the outputs from P and the state at
    the chunk's start, the state moved once a chunk.
  - `=3`: on XMX. `gdn_chunk_x` (zero/kernels/gdn_x.cl, 16-lane DPAS: B580 / B60) holds the state as DPAS
    accumulators and does every product of the chunk as f16 DPAS (k.k and q.k, state x k, state x q, the deltas
    through (I + A)^-1, the outputs, the state update): 192 DPAS per sub-group and chunk, no spills (ocloc,
    Battlemage). `gdn_chunk_x8`: the same at 8 lanes for the 140T (264 DPAS, ocloc Arrow Lake H). Every f16
    operand is scaled by a power of two and split into high and low halves (~22 bits): the low halves stay out of
    f16's subnormal range, which a DPAS may flush (found by an independent review of the kernels). Checked once per
    device at start against `gdn_chunk`; a difference above 1e-4 keeps `gdn_recur`. Without XMX `=3` runs
    `gdn_recur`.
  - `=1` / `=2`: the vector form `gdn_chunk` (any GPU; 4 work-items per state row, 4x `gdn_recur`'s). **No gain on
    the laptop** (4K prompt, DeltaNet kernel time): 4B `gdn_recur` 241-272 ms, `=1` 3,506-3,662 ms, `=2` 2,367-2,409 ms;
    9B 235 / 3,507 / 2,358 ms (512 -> 353 / 388 tok/s); 27B 782-806 / 12,420 / 8,832 ms (prompt 136 -> 95 / 110
    tok/s); 35B 538-542 / 5,802 / 4,448 ms (782 -> 381 / 454 tok/s); Flash Next 435 / 7,492 / 5,090 ms (207 -> 156 /
    172 tok/s). Kept for a B60 to measure.
  - Its own kernel part, zero/kernels/ops_gdn.cl (the last ops part), so ops.cl and the other ops kernels' cache are
    as before.
- **Prompt attention on XMX, `ARC_ATTN_XMX=1`** (zero/kernels/attn_x.cl, put in front of the ops parts for
  `attn_q8`; 16-lane DPAS, Qwen): attn_q8's int8 q.k sums (8 DPAS per 16-key tile at 256 dims) and its u8 P x int8 V
  sums (16 DPAS) replace 2 x 256 DP4a per tile; everything else is attn_q8's in the same order. DPAS sums integers
  exactly: bit-identical, checked at start bit for bit (else attn_q8). Not for the 140T: its attention kernels run
  16-lane sub-groups, its DPAS takes 8 (QUEUE F33.2b).
- **Checks without XMX:**
  - The chunked math in numpy against the sequential rule (f32: 1e-7 relative, chunks of 16 and 64, decays to 1e-6).
  - On the CPU's OpenCL (oneAPI), against a double-precision reference, 100 tokens (three chunks and a short one),
    gated and fused gates: `gdn_chunk` output 5.5e-7, `gdn_chunk_x` / `gdn_chunk_x8` with DPAS emulated 6.8e-7
    (state 1.4e-7); `gdn_recur` 1.4e-7.
  - Laptop GPU with DPAS emulated (`ARC_GDN_XEMU=16` / `8`, `ARC_ATTN_XEMU=1`): both DeltaNet forms pass their start
    check (4.5e-7 of the result); the attention's start check and the logits of the 4B, 27B and 35B (~1,500-token
    prompt, 24 tokens) bit-identical to attn_q8, five shapes of the kernel test too (33 to 100 tokens, 3 and 4
    heads per sub-group).
  - The laptop GPU compiler got a byte of a shuffled word wrong in an unrolled loop (the emulation's first form):
    every attention output of the check apart, the CPU's OpenCL exact. The emulation now splits bytes before the
    shuffle (both agree). Only the emulation was affected; real DPAS does not shuffle.
- **KL against `gdn_recur`** (4 perplexity chunks of USAGE.md): 4B `=1` / `=2` 0.00084 (perplexity 13.2847 ->
  13.2987), `=3` emulated 0.00087 (16 lanes) / 0.00091 (8 lanes); 27B `=1` / `=2` 0.00063 (6.3926 -> 6.3941); 35B
  `=1` / `=2` 0.0052 (9.9937 -> 9.9532). Not bit-identical sums change later int8 roundings (and in the 35B the
  experts some tokens pick, as a prompt chunk size of 512 instead of 8,192 does: 0.0026-0.017): that is this size of
  KL, below 0.015. 9B `=1` / `=2` 0.00071 (10.9342 -> 10.9305), `=3` emulated (8 lanes) 0.00078; 27B and 35B `=3`
  emulated 0.00062 / 0.0053.
- **Flash Next** moves more: `=1` against `gdn_recur` 0.025 (perplexity 7.2929 -> 7.3449; precise mode 0.0125), `=3`
  emulated 0.026. Against the f32 reference (`ref_forward`, 480 tokens of USAGE.md) the chunked kernel is as close as
  `gdn_recur`: fast mode 0.0134 against 0.0117 (top token 456 / 480 against 451), precise 0.00879 against 0.00875
  (463 against 464): within its limits (~0.02 fast, 0.015 precise). The two runs sit ~0.012 from f32 each, on
  different sides, so they are 0.025 apart.
- `bench\f33_sweep.ps1` for the B60 / 140T owners: per model, prompt speed at 512 to 65,536 tokens for every mode,
  the kernels' own time, KL, and the attention's logits against attn_q8. `ref_forward.exe` is in the package now,
  for `bench\website_bench.ps1`'s KL against f32.

## 2026-11-09: MoE expert files kept with their model

- A MoE GGUF's expert file went loose into `%USERPROFILE%\.arcinferzero\zero\`, so a deleted GGUF left it there
  unnoticed (a Gemma 4 26B's 12.3 GB, found and deleted by hand). It is now written next to the GGUF when the GGUF is
  inside the data folder (`models\`, or a package in `zero\models\<name>\` as before), else into a folder of its
  own, `zero\models\<model name>\`, with a `source.txt` naming the GGUF (`zero/expert_store.h`, `place`).
- One written to `zero\` before moves to its place (a rename, with its `.lru` state) the next time its model is
  loaded: not written again. A package made from a GGUF still takes that file over as before.
- At each MoE load the log names an expert folder whose GGUF no longer exists (on a drive that is there: an unplugged
  drive's GGUF is not "gone") and any expert file still loose in `zero\`. Nothing is deleted automatically.
- Checked with a test in a temporary data folder (no model, no GPU): the outside and inside places, `source.txt`, an
  old file and its `.lru` moved, nothing moved while a package is made, and both log notes.
- Self-audit the same day: a package made from a GGUF lands in that GGUF's folder, and the original GGUF is usually
  deleted afterwards; the log then called the package's folder deletable. A folder holding `<folder>.gguf` (a
  package) is never named now. A split GGUF's folder is named without its `-00001-of-N`, as its package would be,
  and `source.txt` holds the GGUF's full path. Both cases added to the test.

## 2026-11-09: earlier server logs kept

- `arc-server` (and so the launcher) wrote `server.log` anew at each start, so the log of the server before a restart
  or a crash was lost. That log now moves to `%USERPROFILE%\.arcinferzero\logs\`, named by the local date and time
  of its last line, `server_2026-11-09_14-13-48.log` (readable, sorted by name = by time; two in the same second:
  `server_... (2).log`), and the newest 10 are kept. `server.log` stays the running server's. Checked over 14 starts
  in a test folder: 10 files, one from the day before removed as the oldest, a same-second pair kept apart; a log
  still held open is left as it is without an error.

## 2026-11-09: discrete cards, MoE generation defaults from a B60's run

- `ARC_XALL` is on by default on discrete cards: when every expert of a MoE model is in the GPU's cache, a token's
  layers no longer read their experts' ids on the host. A Pro B60's 35B: 78.77 -> 88.05 tok/s, host waits 43 -> 3 a
  token, the same tokens. `ARC_XALL=0` turns it off.
- The single-token GEMV prefetch (`ARC_GEMV_PF`) is off for MoE models on discrete cards (the same B60's 35B 78.77
  with it, 85.15 without); dense models keep it (27B 23.21 with it, 22.45 without).
- iGPUs are unchanged: both switches stay off there.
- `bench\decode_try.ps1`: for MoE models the rows now try the old settings (`XALL=0`, `XALL=0 GEMV_PF=1`, `mtp XALL=0`)
  against the new defaults; dense models keep `GEMV_PF=0`.
- `docs/xe2-tuning.md`: the B60's 2026-11-09 generation and prompt numbers.

## 2026-11-09: web UI, queue and steer messages while an answer runs

- Send (or Enter) while the model answers no longer does nothing: the message goes into a queue above the message
  box and is sent when the answer ends, the queue in order; the draft in the box is kept. A queue belongs to its chat
  and goes on when the chat is opened again.
- Each queued message has **Steer**, **Edit** (back into the box) and **×**. Steer puts it into the answer under
  way: while tools run it is added to the conversation before the model's next round (the tools are not stopped);
  while the model writes, the answer stops where it is (kept) and the message is sent at once.
- Checked in the browser with the server's replies simulated in the page (no request reached the model, no chat
  saved): two queued messages sent in order after the answer, the draft kept; Steer while writing stopped the answer
  after 11 of 30 words and sent the message within 0.6 s; Steer while a 2.5 s web search ran left it running and the
  next request held assistant (call), tool, user (the steered message).

## 2026-11-09: web UI, the menu button on your own messages visible

- The ▾ button of a message (Edit, Copy, Delete) was drawn in muted grey on the user's green bubble, nearly
  invisible, so deleting one's own message looked impossible. It now takes the bubble's text colour. Checked: the
  user's menu holds Edit, Copy and "Delete (and its files)", an answer's Copy and Delete.
- Near the bottom of the chat the menu opened under the message box (its place assumed a 140 px menu; yours has three
  rows), so its Delete could not be clicked. It is now measured and opens above the button when there is no room
  below. Checked at 1280x800: the last message's menu at y 518-636 above its button (647), every row clickable (it
  was placed down to y 769, under the box at 742); the first message's still opens downwards.

## 2026-11-09: Qwen's reasoning: the line-break exemption undone

- The change below ("no stray ctlsc") is undone: every token the reasoning used is penalized again, line breaks
  included. With line breaks free of the penalty the 35B circled twice in one chat within hours, writing short lines
  ("(Done).", "(End).", "<br>", indented) without closing its reasoning (18,038 characters once, 82 `<br>` lines;
  the second stopped by hand). The presence penalty is there against such loops, and these lines are mostly line
  breaks and indents. A stray "ctlsc" now and then is the smaller harm. `Sampler::set_presence_penalty` keeps its
  optional exempt list (unused, tested in `test_sampler`).

## 2026-11-09: web UI, the thinking box rendered as Markdown

- The thinking box showed the reasoning as plain text, so a model's `**bold**`, tables and `<br>` appeared as
  written (the 35B uses them often). It is now rendered with the answer's Markdown renderer (HTML escaped as there;
  `<br>` the only tag kept), while streaming, when the box is opened and in a reopened chat. Checked: bold, a table
  with `<br>`, a list, and a `<script>` line shown as text.

## 2026-11-09: web UI, several files attached at once

- Choosing several files with the attach button (or dropping them on the chat) attached only the first. The page
  cleared the file input right away, which also empties the browser's live list of the chosen files while the first
  upload was still running. The list is now copied first (checked: 3 files chosen, the live list 0 after clearing,
  the copy 3). Every model was affected, OCR ones included; the transcript upload already copied its list.

## 2026-11-09: Qwen's reasoning, no stray "ctlsc"

- The 35B sometimes ended its reasoning with a stray "ctlsc" (as in "Let's investigate.ctlsc") and then copied it
  in later turns of the same chat. Cause: the presence penalty of 1.5 the server uses while a Qwen model thinks
  also hit "\n" and "\n\n", which every reasoning uses, so the line break before `</think>` lost to the model's
  4.4 % "ctl" (raised to ~17 %). Tokens of spaces and line breaks alone are now free of that penalty; words are
  still penalized. A request's own presence_penalty and Gemma are unchanged. DFlash2 / MTP were not involved:
  their drafts never change which token is drawn. A chat that already holds "ctlsc" may keep copying it: start a
  new one.

## 2026-11-09: web UI, the time in an answer's bubble

- The time under a model's answer sat on the bubble's bottom edge (0 px): the floated time fell below the answer's
  blocks with the message bubble's -4 px offset. It is now its own right-aligned line with 8 px below it, as in the
  user's bubble (checked: user, short and long answers all 8 px).

## 2026-11-09: self-audit: web UI headers, OCR Stop and saves, model file checks, CET

- **Web UI page:** `X-Frame-Options: DENY` and a CSP (`frame-ancestors 'none'; object-src 'none'; base-uri 'none'`):
  no other site can frame it and trick a click. **Every reply:** `X-Content-Type-Options: nosniff`.
- **Web UI:** a chat file's link only to this server's files, `data:` or `blob:`; a stream's error event is shown
  (it was skipped: the answer just stopped); a summary answer with no text, a damaged saved tool call and a minutes
  answer that is not an object give a clear error instead of a TypeError.
- **OCR:** Stop ends the page being read (it ran to the end of the page); a `.md` that cannot be written stops the
  reading with "could not write ... (is the disk full?)"; saving into the chat's folder is refused (403) from a page
  another local program serves, as a folder of one's own was; a file name with bad UTF-8 is cleaned (it threw); a
  project's image up to 64 MB and sent with its own type; a PDF page at most 4000 px on its long side.
- **Model files:** the embedding tables' width is checked against `n_embd` (and Gemma's per-layer table against
  `n_ple x n_layer`), every matrix is checked to be 2-D with int-sized dimensions and bytes, a GGUF's array counts
  against their element width, tensors without data only for a package's experts, and the package's expert file
  name must be a plain name. A damaged or hostile GGUF now stops with an error at load instead of reading past a
  tensor.
- **Fatal errors:** `CL_CHECK`, a failed device allocation and a failed kernel module end the process with
  `_Exit(1)` like `ZE_CHECK` (no destructors run under the server's threads); a module build log is no longer left
  behind on a soft failure.
- **Build:** linked with `/CETCOMPAT` (the CPU's shadow stack may be used).
- Checked: `runz --dump-logits` bit-identical before / after for Qwen3.5 4B, Gemma 4 E4B and the Qwen3.6 35B-A3B
  package; serverz headers read back; Xiaomi-OCR-0: two images into one `both.md`, the same request with a foreign
  Origin 403, a bad UTF-8 name answered; `node --check` of the web UI's script. Stop during a page was not tried
  by hand. Findings left as they are, and why: BUGS.md "Audit 2026-11-09".

## 2026-11-09: the session cache's size holds for all models together

- **`--session-cache-gb` (default 8 GB in arc-server, pi-arc and the launcher) is one limit for every model now.**
  Before, each model file (and each layout of it: `-std`, `-nomtp`, `-q2`) had its own 8 GB folder, so trying many
  models filled the disk: 49 GB of saved conversations on the laptop, 20 folders, most of models no longer there.
  When the server starts and after each save, other models' saved conversations go first, oldest first, until all
  of them fit; then this model's least recently used ones, as before (`prune_other_sessions`, `tools/server_cache.h`).
  Only finished `.arcs` files are removed (a `.tmp` being written is left). The size is set in the launcher's
  "Session cache (GB on disk)" field ("Set as default" keeps it), `arc-server start -SessionCacheGb N`, a preset, or
  `serverz --session-cache-gb N`; 0 turns it off.
- Checked: a sessions folder with another model's five 3 MB files and a 10 MB limit: the server removed the two
  oldest at start (9 MB left), left the `.tmp` and its own folder alone. Its own folder is found by file identity
  (a model renamed only in case), and only files that start with the conversation header are removed.

## 2026-11-09: launcher and CLI, stages 0 and 1 of docs/launcher-research.md

- **Launcher, look:** follows Windows' light / dark mode and accent colour; Segoe UI Variable; on Windows 11 a dark
  or light title bar, rounded corners and Mica behind the title bar (`DwmSetWindowAttribute`); sharp at 125-200 %
  scaling (DPI-aware, sizes scaled). Main actions in one row (Start, Stop, Get models), the rest under **More**; the
  running server, the selected model and the **Log** (live) as tabs; a GPU memory bar.
- **Launcher, behaviour:** the server state is read by a background runspace, so a busy or hung server no longer
  freezes the window; errors and notices go to a bar under the title ("Copy details", "Show log") instead of boxes, and
  an error in a WinForms event too (GitHub #5: boxes repeated under the ticking timer); a failed start says what its
  exit code means.
- **Launcher, new:** whether the options fit the GPU memory, under the context field; **presets** (save, pick, delete;
  the same files `arc-server start -Preset` reads); a **tray icon** (on / off, Start the default model, Stop, web UI;
  minimized, the window waits there); a **doctor report** with Copy; an **update check** once a day against the latest
  GitHub release (a link only; off in More).
- **No terminal window next to the launcher:** `arc-launcher.cmd` runs PowerShell in `conhost --headless`; with Windows
  Terminal as the default terminal, `-WindowStyle Hidden` still opened one (GitHub #5).
- **`arc-server`, new commands:** `list`, `logs [-Follow]`, `doctor`, `version [-Check]`, `pull <keys>`, `presets`,
  `save-preset -Preset <name>`; `-Json` on `status`, `list`, `doctor`, `version`, `presets`.
- **`arc-server start`, new options:** `-Preset <name>` (the command line wins), `-DryRun` (checks everything, prints
  the `serverz.exe` command and a GPU memory estimate, starts nothing), `-Drafter auto|mtp|dflash|off|<folder>` (one
  name for `-NoMtp`, `-DFlash` and the `-nodf` / `-df` ids). A start whose estimate does not fit prints a warning.
- **Exit codes:** 1 a wrong option, 2 the server stopped while loading, 3 not ready within 10 minutes, 4 the port is
  used by another program (checked before the server starts).
- **`arc-server help`** is a short page now; `help options`, `help writing`, `help errors`, `help all` show the rest.
- **`arc-server.cmd` in the package root**, so the command works without Pi; setup offers to put the folder on PATH
  when Pi is not installed.
- Checked: both scripts parse on PowerShell 5.1 and 7; every new command run on both (the dry runs, presets, `-Drafter`,
  exit 4 with a port held by another program); the launcher's `-SelfTest` (opens, lists 26 models, loads a preset,
  saves a picture, closes) on 5.1 and 7, light and dark. No server was started for these checks (other sessions'
  servers were running).

## 2026-11-08: the launcher's start command (issue #6); self-audit of ARC_BATCH / ARC_XALL

- **Launcher, "Copy command" (GitHub issue #6):** copies the command that starts the server the way Start would,
  with the selected model and the options as set, for a script or shortcut of one's own:
  `powershell -NoProfile -ExecutionPolicy Bypass -File "...\scripts\arc-server.ps1" start -Model <id> ... -Port N`
  (also shown as `arc-server ...` when Pi's commands are installed).
- **`arc-server` prints the server's own command line** (`bin\serverz.exe -m ... --ctx ...`) when it starts one and
  in `arc-server status`; it is kept in `server.json`, and the launcher's "Running server" panel shows it.
- **Self-audit fix, ARC_BATCH on a split model:** a recorded list that had to wait for an earlier one (64 lists
  behind) waited without the multi-GPU time limit and abort; it now waits through the guarded wait. One GPU and
  ARC_BATCH off: unchanged. Checked: 4B tokens the same plain / ARC_BATCH=32 / 2 GPUs simulated / both.
- Audit notes, no change needed: ARC_XALL refuses while an expert prefetch thread exists (its copies finish before
  it ends), counts the MTP layer (n_layer + 1 layers), and drops to the usual path after a shrink(); the recorded
  lists and their events live as long as the process (no growth on model switches); the server's engine lock keeps
  Whisper and the chat model from recording at the same time.

## 2026-11-08: batch OCR: many images and PDFs into Markdown at once

- **Several images and PDFs in one message** to an OCR model (Xiaomi-OCR-0) are read one after another, in their
  order, each under `# File K / F: name`, a PDF's pages under `## Page N / M` (`ocr_batch`, `tools/server_ocr.h`).
  Before, two images went into one prompt together, and of a PDF with other files only the PDF was read.
- **Saving (`ocr_save` gets `per_file`):** one merged `.md` with every file under its own `# name` heading, or one
  `.md` per file named after it. The web UI asks with a dialog when 2+ such files are sent: one Markdown per file,
  one merged Markdown, or just show it, and a folder.
- The single PDF's rules hold: no existing file is written over (`name (2).md`), 50 pages a request over all the
  files (an image is one), and "lanjut" goes on from the last file and page with text. The bar shows the file and
  page under way.
- **OCR from a project's folder, no upload:** file parts `project:<id>/<path>` are read in place (`ocr_file`), with
  read_file's rule: only the chat's own project (`project_id`, which the web UI now sends in OCR mode), from this
  computer and the server's own page. A project's chat saves its `.md` into the project's `ocr` folder by default
  (made when needed; the `name (2).md` rule holds), with no copy in the chat's files: every chat of the project lists
  it. A folder named inside the project is treated the same. The web UI's new folder button next to the paperclip
  (an OCR model in a project's chat) lists the project's PDFs and images, subfolders too, to tick several or all.
  A chat model later in the same chat sees such a part as a pointer to `read_file`.
- **Self audit fixes** (single PDF too, where the cause was older):
  - A heading is a whole line `# File K / F: ` / `## Page N / M`. Before, the model's own "## File menu" or
    "## Page 9" in a page's text moved the place "lanjut" starts from, so pages were read twice or skipped.
  - A page or file that failed is read again by the next "lanjut". Before, its error counted as its text; the web
    UI's kept note now names the page before it.
  - Per-file saving makes the first `.md` before the stream begins, so a folder that cannot be written is an HTTP
    error. A later file's error stops the answer with a note.
  - "lanjut" after Stop appends only to a `.md` named after the file in progress, never into an earlier file's.
  - A refused project file stops only its own turn, not every later turn of the chat.
  - The project's `ocr` folder is made only when the `.md` goes there.
- `ocr_pdf`'s file handling is now shared helpers (names, folder check, a new `.md`, appending, one image read);
  its output is the same. A save error (bad folder, every name taken) now comes before the stream begins, as a
  proper HTTP error.

## 2026-11-08: generation switches for the B60: recorded command lists (`ARC_BATCH`), MoE tokens without host waits (`ARC_XALL`)

Both are off by default and bit-identical; they wait for a Pro B60's numbers (issue #4).

- **`ARC_BATCH=n`:** kernels are recorded into regular in-order command lists of up to n kernels. Each list is
  appended to the immediate list when full (`zeCommandListImmediateAppendCommandListsExp`, Level Zero 1.9), instead
  of every kernel being appended there on its own.
  - On a B60, `replay_probe` measured 2.56 us a kernel appended one by one against 0.66 replayed. The 27B's
    generation step has ~3 ms between kernels (46.6 ms against 43.6 of kernel time).
  - The lists start at 4 kernels after every host wait and double up to n.
  - Copies, fills, barriers and waits first append the list being recorded (`zrt::imm()`, `zrt::sync()`).
  - Kernels with an event (profiling, `ARC_ZE_WATCH`) and `ARC_ZE_SYNC_EACH` go to the immediate list as before.
  - A driver without the call says so and runs as before.
- **`ARC_XALL=1`:** a MoE model whose experts are all in the GPU's expert cache (the 35B-A3B on a 24 GB card) no
  longer reads each layer's expert ids on the host. That read is ~40 host waits a 35B token, and each one leaves the
  GPU idle.
  - The check runs once a token (`XCache::all_in`) and sets every expert's address, as `ensure()` does for its hits.
  - It is cleared when a launch that ran out of memory takes slots away.
  - Not used for multi-GPU or prompt chunks.
- **`ARC_LAUNCH_STATS=1`** also prints the host waits per token.
- **`bench\replay_probe.exe`** also times lists appended to the immediate list and lists recorded again each step
  in chunks of 8 / 32 / 128 / all.
- **`bench\decode_try.ps1`:**
  - new rows `BATCH=16/32/128`, `mtp BATCH=32`, and for MoE models `XALL=1` and `XALL=1 BATCH=32`; these rows say
    whether the tokens match plain;
  - launches and host waits per token;
  - the prefetch row is now `GEMV_PF=0`, since the prefetch is the default on discrete cards.
- **Laptop (no gain expected there):**
  - Logits bit-identical with `ARC_BATCH` 8 / 32 / 256 on the 4B and the 35B, with MTP, and over a 2,161-token
    prompt.
  - Speed: the 4B the same; the 35B -5 %. Its cache holds 83-87 % of the experts, so a token waits 43 times and the
    lists stay short.
- **Tried and removed: a dense prompt GEMM straight from the raw rows (DP4a)**, meant for short prompts.
  - On the laptop `decode_w8` takes 1.1 s of a 4.6 s 512-token 27B prompt.
  - The fused kernel was bit-identical but not faster (512 tokens 106-110 against 110 tok/s): the GEMM and the
    decoding both run on the vector units.
  - An XMX version could still pay on B-series cards; see `docs/before-after.md`.

## 2026-11-08: B60 defaults: H8 + 4 column groups for Qwen dense models, GEMV prefetch; arc-server -DFlash

- **H8 + `ARC_GEMM_CG=4` by default** on discrete cards with 16-lane XMX, for the Qwen dense models. A Pro B60
  (issue #4, package d980970) measured the 27B at 512 tokens 615 -> 677 tok/s, 4K 766 -> 1,024 and 16K 706 -> 937.
  The fused H8 decode made H8 win at short prompts too. KL against the plain path 0.00154 (max 0.064).
  - Not for MoE models (the 35B: H8 -1 %), Gemma, Flash Next or two-pass models.
  - Off again if XMX does not pass its start-time check, which now runs the H8 kernel with 4 column groups.
  - `ARC_H8=0` turns it off.
- **`ARC_GEMV_PF=1` by default on discrete cards** (bit-identical). The B60's 27B generated 22.33 -> 23.08 tok/s, as
  in an earlier run (22.39 -> 23.11). iGPUs keep it off. `ARC_GEMV_PF=0` turns it off.
- **`scripts\arc-server.ps1 -DFlash <folder>|off`:** a DFlash2 drafter of your own, e.g. for a fine-tuned variant the
  model list does not pair with one (asked for on issue #5).
- **`bench\b60_sweep.ps1` / `gemm_sweep.ps1`:** their "no H8" rows set `ARC_H8=0`; the KL base is the plain path.
- **Also measured on the B60:** `ARC_GEMM_WPF=2` +3.6 % without H8 (794 tok/s) but slower with it; f16 XMX 400-550,
  so f16 is out on the B60 too. Two cards with H8: 1,292 tok/s at 4K, four cards 1,624. MTP 47.7 tok/s.
- The laptop's iGPU path is unchanged: logits bit-identical (4B, ~6,000-token prompt in 1,024-token chunks).
- **The GPU memory left to the driver is 0.5 GiB instead of 1.2**, on iGPUs and discrete cards alike (the user's
  choice). On four B60s that frees 2.8 GiB for context and the expert cache. The auto context and the expert cache use
  the share less 0.5 GiB. It is a setting, not fixed: `arc-server -DriverReserveGb N`, `serverz` / `runz
  --driver-reserve-gb N`, or `ARC_DRIVER_RESERVE_GB=N` (0 to 8 GiB). The laptop: the 35B's expert cache 83 % of its
  experts.
- **Self audit of these changes:**
  - The `--ctx auto` estimate now counts H8's buffers (~0.35 GB on the 27B).
  - The H8 kernels are checked apart from the rest of XMX, and per kind of check, not once per process. A failing H8
    kernel turns H8 off, not XMX.
  - The 140T check covers split-K.
  - The 140T preset keeps to Qwen dense models and stays off with `ARC_H8_SB=1`.
  - The per-256 H8 path tracks its staged form.
  - `-DFlash` takes an absolute path and refuses `-NoMtp`.
  - The B60 sweep's FUSE rows and its CG labels for H8 (4 column groups now by default).

## 2026-11-08: web UI: bold that holds italic

- `**not *clean* yet**` was shown with its asterisks: the bold pattern allowed no `*` inside, so italic inside bold, as
  models often write it, broke the whole pair. Bold may now hold single asterisks, and the italic inside it is
  formatted too. `***both***` stays `<em><strong>`. Checked with the web UI's own functions on the answer where it
  showed (22 bold pairs, none left raw) and on edge cases (two bolds on a line, an unclosed `**`).

## 2026-11-08: the Arc 140T preset (XMX + H8 for long prompt chunks), on by default

- **Measured on a 140T** (issue #5, package 65e9e81, 27B, two runs): XMX + H8 + 32 tokens per sub-group + 2 column
  groups + 128 registers, against DP4a: 512 tokens 154-159 / 154 tok/s, 2K 221 / 180-181, 8K 230-232 / 184-186.
  The fused H8 decode is part of the gain: without it 123 / 201 / 226. KL against DP4a 0.00154.
- **On iGPUs with 8-lane DPAS and weights decoded just in time, it is now the default, per GEMM.** Chunks of 512+
  tokens take XMX + H8 with those tiles; shorter chunks and resident weights keep the DP4a default (16 tokens, 256
  registers). TM 32 needs a multiple of 32 tokens, and DP4a spills with 128 registers.
- `gemm_kernel` takes its tokens per sub-group and register file per call. The staging buffer remembers whether it
  holds the W8 or the rotated H8 form. The start-time check runs the preset's kernels against DP4a bit for bit.
  `ARC_140T=0` turns it off.
- **Laptop 125H, the preset forced with DP4a standing in for DPAS** (`ARC_140T=1 ARC_XMX_TRY=2`, 27B):
  - a short prompt is bit-identical to the default;
  - 2,048 tokens in 1,024-token chunks are bit-identical to H8;
  - 2,148 tokens (H8, H8, then a W8 chunk) run with the same greedy text as the default.

## 2026-11-08: generation switches on every GPU (for the 140T)

- `ARC_GEMV_GRF`, `ARC_GEMV_PF` and `ARC_GEMV_MT_GRF=128` now act on any GPU when set. They had needed the xe2
  switches, which the 140T no longer has since it keeps DP4a for prompts, so its generation runs ignored them.
  Unset, nothing changes.
- `bench\decode_try.ps1`: a row for MTP with 128 registers (iGPUs default to 256).
- Docs: the 140T's generation is within ~15 % of its bandwidth bound; MTP / DFlash2 drafting is the lever.

## 2026-11-08: generation switches for the B60, and a generation profile in decode_try

- `ARC_GV_IQ3S=1`: single-token IQ3_S weights (the 27B) through `gemv_v`, loaded straight into registers, instead of
  `gemv`'s local window with two barriers a step. Bit-identical (27B logits). The 125H's iGPU is 6 % slower with it
  (27B step 210 -> 223 ms), so it is off until a B60 measures it.
- `bench\decode_try.ps1`: rows for it (with 2 and 4 rows per sub-group) and, for MoE models, the experts' GEMV rows per
  sub-group (`ARC_MOE_GR_GU` / `ARC_MOE_GR_DN`). It ends with a `--prof-gen` table per model.
- Docs: where a B60's generation time goes, and command-list replay as the largest lever left (35B ~10 %, from
  `replay_probe`: 2.56 against 0.66 us a kernel).

## 2026-11-08: H8's weight rotation in the decode pass; a weight prefetch switch for the B60

- H8 with weights decoded just in time (the 27B on a B60): `decode.cl h8r_decode` decodes the raw rows and rotates
  them in one pass. Before, `decode_w8` wrote a W8 copy and `h8r_weights` read it back. It runs from a weight's second
  decode on, once its column scales are known. Q2_K / Q4_K / Q5_K and the per-32-float types keep the two passes.
  `ARC_H8_FUSE=0` turns it off.
- Laptop 125H, 27B, 2K prompt in 1K chunks, H8: logits bit-identical; decode + rotation 4,569 -> 1,566 ms of GPU time;
  101.5 -> 114.3 tok/s. A B60 spent 561 ms there per 4K prompt.
- `ARC_GEMM_WPF=n`: the XMX prompt GEMM prefetches its weights n 64-value chunks ahead. Off by default, a B60 to
  measure; bit-identical.
- `bench\b60_sweep.ps1`: rows WPF and FUSE, and a phase E over several GPUs (`-Gpus 2,4`).
- Self audit (`docs/self-audit-2026-11-08.md`):
  - XMX is off again only on iGPUs with 8-lane DPAS. Discrete Alchemist cards had been caught too; they now go
    through the model-sized speed check.
  - The sweeps' FUSE rows and f16 labels fixed.
  - `ARC_MOE_CG` x `ARC_MOE_WY` bounded.

## 2026-11-08: f16 XMX at 8 lanes for the Arc 140T (opt-in)

- `ARC_X16=1` now also works on iGPUs with 8-lane DPAS (`gemm_x16.cl -DX16_SG8`). The weights and activations are f16,
  so one DPAS sums the whole row with no per-32 rescaling between DPAS, where the 140T's int8 XMX kernel lost to DP4a.
  Strata chose f16 XMX for the A770, the same 8-lane XMX generation.
- ocloc for Arrow Lake H: real DPAS, no spills at 8 / 16 / 32 tokens and 128 / 256 registers.
- On the 125H with DPAS emulated: the start-time check passes (largest error 2.9e-4). KL against DP4a: 4B 0.00087, 27B
  0.00069.
- `bench\igpu_grf_sweep.ps1` measures it with its own settings, and its KL.
- Off by default; the 140T has to measure it.

## 2026-11-08: a 140T sweep with 128 registers and H8; its last results recorded

- The 140T's `igpu_sweep` (issue #5): DP4a still ahead, 172-185 tok/s on the 27B's prompt. The best XMX variant was 128
  registers at 162-168 tok/s; `ARC_X8_W` did not help. GEMV switches stayed within noise.
- `bench\igpu_grf_sweep.ps1` sweeps the tiles of XMX with 128 registers and of DP4a, each without and with H8. Then the
  H8 forms, and KL / perplexity against DP4a.
- `ARC_GEMM_GRF=128` and `ARC_GEMM_CG` also act on the DP4a GEMM of iGPUs when set. Bit-identical on the 125H (4B,
  27B, H8). Defaults unchanged.
- ocloc: DP4a with 128 registers spills on Arrow Lake H as on the 125H, so the sweep measures it once only.

## 2026-11-07: variants of the 8-lane XMX GEMM for the 140T, and a sweep script

- `ARC_X8_W=1`: `gemm_x8.cl` with one 8-lane sub-group for both halves of a 16-column group, so 8 tokens' activations
  are loaded once for 16 columns. ocloc (`arl-h`): 28 % fewer memory messages and 17 % fewer instructions per DPAS, no
  spills.
- `ARC_GEMM_GRF=128` now also applies on 8-lane GPUs.
- `bench\igpu_sweep.ps1`: prompt GEMM settings with XMX forced; prompts of real use (512 / 2048 / 8192 tokens, chunk
  sizes); the GEMV switches for generation.
- `bench\b60_sweep.ps1` for the B60: every tile, register and 2D-load setting changed alone from the default (764 tok/s)
  and from H8 (918), the winners put together; then prompts of real use (512 / 4K / 16K, 16K in 4K chunks), KL and
  perplexity against the default, and the 35B's expert GEMM shapes.
- Bit-identical on the 125H with DP4a standing in for DPAS (4B, 27B, H8). Defaults unchanged: XMX stays off on 8-lane
  GPUs until a 140T measures a variant faster than DP4a.

## 2026-11-07: a model-sized XMX speed check on iGPUs; Panther Lake's XMX code read

- iGPUs with 16-lane XMX (Lunar Lake, Panther Lake such as the B390) now time a 512 x 17,408 x 5,120 GEMM at start, XMX
  against DP4a, and keep XMX only if it is at least 3 % faster. DP4a is timed with the iGPU's own settings. If XMX loses,
  the discrete cards' settings are dropped too, so the GPU runs as one without XMX.
- Discrete cards skip the check (`ARC_XMX_SPEED=1` runs it). `ARC_XMX_FORCE=1` skips it anywhere.
- ocloc for Panther Lake (`ptl-h`): real DPAS in all 19 builds, 2D loads, no spills. The 140T's `gemm_x8` (`arl-h`, the
  options of its log): no spills either, but about 2.5x the vector work per multiply.
- Tested on the 125H only with DP4a standing in for XMX: DP4a kept, the same text. No iGPU with XMX has run it yet.

## 2026-11-07: XMX off again on 8-lane GPUs (Arc 140T)

- A 140T ran package 911b6fa (issue #5): `gemm_x8.cl` passed the start-time check, and the 27B's logits were
  bit-identical to DP4a on real DPAS. But its 2K prompt fell from 178-182 to 113-120 tok/s (GEMMs 1.6x slower).
- The start-time speed check had picked XMX: its 64 x 64 x 1024 GEMM stays in the caches. It is removed.
- 8-lane GPUs run as with `ARC_NO_XMX=1` again; `ARC_XMX_FORCE=1` still takes XMX after the bit-for-bit check. Other GPUs
  are unchanged (the 125H: no XMX; `ARC_XMX_TRY=2` still runs).

## 2026-11-07: MoE expert GEMM work-group shapes (for the B60)

- A B60's profile of the 35B-A3B (16K prompt, issue #4) showed the expert GEMMs at about 21 TOPS, against about 50 for
  the dense GEMMs: each work-group held one sub-group, 16 columns x 16 slots, so nothing was shared through L1.
- `ARC_MOE_CG` / `ARC_MOE_WY`: several sub-groups per work-group, along a tile's columns (activations shared) and along
  the tiles, mostly one expert's (weights shared). Default 1 x 1, as before.
- Logits bit-identical at every shape (35B on the laptop, five shapes). Laptop speed within noise (745-766 tok/s), so
  the default stays until a B60 measures it: `bench\gemm_sweep.ps1` has the rows MOECG and MOEWY.

## 2026-11-07: an XMX kernel for GPUs with 8-lane sub-groups (Arc 140T)

- A 140T's log (issue #5) showed the 16-lane XMX GEMM differing from DP4a in every layout. The extension requires an 8-lane
  sub-group on such GPUs, so that form was undefined there, and the earlier note that its DPAS looked emulated was wrong.
- `zero/kernels/gemm_x8.cl`: the W8 and H8 layouts at 8 lanes, with real `dpas` for Arrow Lake H in ocloc and no spills.
  Native types and MoE tiles stay on DP4a on these GPUs. It is checked against DP4a at start, then taken only if at least
  5 % faster.
- Not run on real DPAS yet. On the 125H with DP4a in its place (`ARC_XMX_TRY=2`): logits bit-identical (4B, 27B, H8).
  GPUs without XMX, as the 125H, are unchanged.

## 2026-11-07: self audit of remote access, speech, the web UI and H8

Full list: docs/self-audit-2026-11-07.md. The ones that matter most:

- **Security:** with `--host`, a peer on the network could set the remote password through `/v1/remote/config`: it is from
  this computer only now. A sign-in being checked can no longer outlive a new password or "sign everyone out". Bodies
  through a tunnel with access off are refused before they are read. `/sessions` is fenced, and plain http moves to https.
- **Crash:** the first load of an offered speech model could end the server when GPU memory was short. It is an error now.
- **Lost work:** the transcript model, accuracy, kept format and glossary were not being saved (a stray comment in
  `trSavePrefs`). A pass again could replace a good transcript with an empty one, or an open edit could overwrite the new
  text.
- **Audio without speech models:** a chat with audio and `/v1/audio/*` reach a model that hears again.
- The tool loop guard looks at results too: a cycle stops, and polling a job whose output changes goes on.
- The default path's logits are bit-identical (4B, 27B). H8's KL is unchanged. Tests: 53 passed, 5 skipped.

## 2026-11-07: a Pro B60 measures the new H8 (no code changed)

- 27B, 4K prompt, one card: default with 2D loads 764 tok/s, `ARC_H8=1` 918 tok/s (+20 %). KL against the default path
  0.00144. Wider tiles (750) and 256 registers (783) do not help H8.
- Over 2 and 4 cards: default 1,097 and 1,501 tok/s, H8 1,570 over 4. The sums limit it there.
- 2D loads gave bit-identical logits on a short prompt. H8 stays opt-in until the 35B and a model with resident weights
  have run on it.

## 2026-11-07: iGPUs with XMX use it, with the discrete cards' defaults

- Lunar Lake, Panther Lake and Arrow Lake H now go through the XMX check and take the defaults found on the B60: XMX
  GEMMs, 2D block loads with a prefetch where the driver has them, and 128 registers on GPUs with 64-byte registers.
  None of this has been measured on such an iGPU yet.
- Arrow Lake H (Arc 140T) was refused XMX until now because it has 8-lane sub-groups. XMX is taken there only if a
  start-time speed check finds it at least 5 % faster than DP4a; the log gives both times. `ARC_XMX_FORCE=1` takes it
  anyway. It keeps 256 registers (128 spills). (Its kernel: see the entry above.)
- A GPU without XMX, as the 125H, is unchanged: logits bit-identical (4B, 27B).

## 2026-11-06: H8 with one scale per column and token, the rotation in registers

- `ARC_H8=1` (opt-in) now works as urakozz's int8 prefill does: one scale per column, computed once per weight, and one
  per token, so a GEMM's dot products over K are one integer sum; the rotation in registers instead of a barrier per
  stage through local memory; random signs before it; on XMX the sums stay in the DPAS accumulators. `ARC_H8_SB=1`
  keeps the per-256 form, `ARC_H8_NOD=1` leaves out the signs.
- Laptop iGPU, 27B 4K prompt: H8 111.9 -> 122.5 tok/s, rotations 6.64 -> 4.3 s, and KL against the default path 4B
  0.00403 -> 0.00243 (largest row 2.41 -> 0.072), 27B 0.00100 -> 0.00148. **The default path stays faster on the iGPU
  (140 tok/s) and stays the default:** DP4a's GEMMs gained only 1-4 % from the scales.
- Not run on an XMX GPU yet; a B60 has to say what it gains (docs/xe2-tuning.md section 8 has the commands and the
  comparison with urakozz's code).
- The start-time XMX check tests an H8 kernel only when H8 is asked for, so one cannot take XMX away from other runs.
- The default path's logits are bit-identical (4B, 27B).
- Against f32, 480 tokens: 27B default KL 0.00054, H8 0.00141, urakozz's method simulated on our model 0.00080; 4B
  0.00100, 0.00274, 0.00150. `runz --kl-ref` also prints the logits' relative L2, worst cosine and top-5 overlap;
  `ref_forward REF_HAD_D=1` simulates the signs. The signs show no clear gain.
- H8 on Qwen models now rotates the activations from f32 instead of their int8 form, without the signs (`ARC_H8_INT=1`:
  from int8; `ARC_H8_D=1`: with signs). KL against f32: 27B 0.00141 -> 0.00113, 4B 0.00274 -> 0.00195. The iGPU's 27B
  H8 prompt goes 122 -> 116-117 tok/s, +285 MB. The default path's logits stay bit-identical (4B, 27B); its memory and
  kernels do not change.

## 2026-11-06: 2D block loads by default on discrete cards; the B60 and 140T results

- **Prompts on discrete cards:** the XMX GEMM now loads its activations with 2D block loads and a prefetch. A Pro B60's
  27B prompt goes 608 -> 763 tok/s (+25 %, the owner's runs with the switches on). `ARC_GEMM_2D=0` and
  `ARC_GEMM_2D_PF=0` turn them off. If they do not build or differ from DP4a at start, XMX goes on without them. iGPUs
  are unchanged (laptop: 4B logits bit-identical). Logits on a B60 and runs over several GPUs are still to be checked.
- `bench\gemm_sweep.ps1`: the X2D row is pf (default), on, off.
- **Measured and recorded, nothing changed** (docs/xe2-tuning.md section 8, docs/multi-gpu.md):
  - H8 stays off: 570 tok/s on one B60 against 608, because the rotations cost more than the GEMMs gain. KL 0.0012
    against the default path.
  - H8 over 2 and 4 B60s: 863 and 1,232 tok/s (27B).
  - `ARC_TP_ATT_QSPLIT=1`, 35B over 4 B60s: 3,441 -> 4,290 tok/s. It stays opt-in.
  - The 140T has not run XMX or H8 yet: the engine's XMX GEMM needs a GPU without 8-lane sub-groups, and its H8 runs
    came from a package older than H8.

## 2026-11-06: the speech models load from Settings whatever the server was started with

- Settings > GPU memory said "not on this server" for Whisper when the server had started without `--whisper`, with
  the model in the Hugging Face cache, and a server started with a chat model alone offered no speech models at all.
  Now Whisper and Qwen3-ASR found in the cache can be loaded and unloaded there, and by Transcribe again, whatever the
  start said. They are not loaded at the start, so they take no GPU memory until asked. Only an explicit
  `--whisper off` or `--asr off` keeps one away.
- The Transcripts tab is therefore there on every server, with its saved transcripts.

## 2026-11-05 (night): remote access with a password; motion in the web UI; expert cache policies measured

- **Remote access** (docs/remote-access.md): the web UI from a phone or anywhere through a Cloudflare Tunnel, with a
  password.
  - Settings > Remote access (on this computer only): on / off, the tunnel's host names (`*.trycloudflare.com` for
    a quick tunnel), the password, sign everyone out. `scripts\remote-tunnel.ps1` starts the tunnel.
  - The password is kept as PBKDF2-HMAC-SHA256 (200,000 rounds, random salt) in `remote.json`. A session cookie is
    `HttpOnly`, `Secure` and `SameSite=Strict`, valid for 30 days.
  - Wrong passwords: one second's wait each. 8 within 15 minutes lock that visitor out; 40 from everyone lock every
    sign-in. Parallel guesses count before they finish.
  - Before signing in, a remote request may only fetch the sign-in page or send a small sign-in. Anything else is
    refused before its body is read.
  - A remote page may only send its own origin. A request through a tunnel or proxy for any other host is refused,
    so a tunnel that rewrites the Host header cannot pass as local.
  - Unless "Full access remotely" is on, a remote session is not "this computer". Every local-only check refuses
    it: the terminal, projects and their folders, memory, MCP servers (their tokens too), slots, loading models by
    hand, and the OCR save into a folder.
  - Local use is unchanged: requests that name localhost go through the same checks as before.
- **Files the model wrote (HTML, SVG, XML) open sandboxed at their own address** (`/files/<id>`): a page with
  scripts cannot act as the web UI. The web UI already showed them in a sandboxed frame.
- A self audit (an independent review of this change) found the gaps fixed above before they shipped:
  - `local_peer` was true for every tunnel request;
  - `mcp.json` was readable remotely;
  - bodies were read before the password check;
  - parallel guesses passed the lockout;
  - the app manifest needed the cookie;
  - sessions outlived turning access off;
  - forwarding headers of other proxies were not checked.
- **The web UI installs as an app** (`/manifest.webmanifest`, `/icon.svg`): "Add to home screen" on a phone.
- **Motion** (docs/webui-plan.md):
  - new messages slide in from their side;
  - three dots wait in the answer until the first token;
  - the prompt bar shows a sheen until the server reports progress;
  - menus and dropdowns pop in, buttons press, and on a phone a chat slides in.
  - Opening a chat draws its messages at once. Everything uses transform and opacity, and nothing animates with
    reduced motion on.
- **Security fix:** a page of another local server (`http://localhost:<another port>`) could reach `/v1/mcp`, which
  starts MCP servers (programs). `/v1/mcp` is now only for the server's own page or a client without an Origin, as
  the tools and files already were.
- **Measured, not changed: the expert cache by use instead of recency** (QUEUE). Every expert route was recorded
  (`ARC_XTRACE=file`, zero/xcache.h) and replayed with the cache's own slots (`bench/xtrace_sim.py`).
  - Flash Next, 19 % cached: a protected part for experts used again saves at most 2.8 % of the generation misses;
    choosing the least-used victim costs 0.5-19 % more.
  - Qwen3.6 35B, 98.4 % hits: -1.1 to +1.1 %.
  - The bound with the future known (Belady) is -52 % / -76 %: what would help is predicting the next layer's
    experts, not counting the past. The LRU cache stays.
- **Measured, not changed: Flash Next's prompt gate / up** (QUEUE 21.15). The 4K prompt runs at 186-194 tok/s, and
  gate / up take 6.2-6.3 s of its 20.6 s of GPU time. Two variants were slower, so both were left out:
  - through moe_rg, as the down projection: 8.6 s, 170-174 tok/s;
  - the tile's activations shared through local memory: bit-identical, but 9.6 s, 166-170 tok/s.
- **Tests:** `test_hc` and `test_fa` (hyper-connection and float attention kernels) failed in `run_tests.ps1` since
  `ops.cl` was split into parts on 2026-11-03. They built from `ops.cl` alone, so their kernels were not found.
  They now build from every part in order and pass. The whole suite: 53 passed, 5 skipped (4B, E4B, 27B, 35B, Flash
  Next, DFlash2, server, error paths).

## 2026-11-05 (evening): measured, not changed: Vulkan, fewer kernels, GEMVs inside the model

- **Vulkan instead of Level Zero: not worth a port** (`bench/vk_probe`). Bandwidth 74.1 against 72-75 GB/s; a
  launch 1.07 against 1.50 µs. llama.cpp's Vulkan backend on the 4B: prompt 254 against 855 tok/s, generation
  15.0 against 16.9.
- **Fewer kernels per token: not worth it.** 426-852 empty kernels added to every 4B token cost nothing. Fusing would
  save only the small kernels' own work (~1.7 ms a token, 3 %). Gate and up as one stacked GEMV were 1-2 ms a token
  slower.
- **The GEMVs are not slower inside the model.** Every GEMV of the 4B back to back, with no other kernel, took
  43.7 ms, and ~45 ms in the model (`--prof-gen`, measured right after). The earlier 48-60 GB/s profile was taken
  while other programs used the memory: one CPU thread copying memory slows the GEMVs from 67.5 to 55 GB/s, while CPU
  arithmetic changes nothing. The size of the data read and the weights' alignment change nothing either. This
  corrects the 2026-11-04 note below that put the lower profile numbers on its events.
- Details: `docs/lessons-intel-arc-igpu.md` section 5, QUEUE 31.13.

## 2026-11-05 (afternoon): transcribe again with another model; summaries kept per model; minutes not cut short

- **↻ Transcribe again** (a transcript's header): a finished, failed or stopped transcript is transcribed again with
  the speech model, language, accuracy and glossary chosen in the list's options (`POST /v1/transcripts/<id>/redo`).
  - The text there now stays until the new pass is done.
  - If the new pass is stopped or fails, the record and the text are put back as they were.
  - A two-track recording (Me / Others) kept as M4A or MP3 is read one channel per track. Before, only its WAV could
    be read, and a second pass failed with "not a WAV file".
- **Summarize again keeps the summary before it.** The button reads "↻ Summarize again" once there is a summary.
  - Each summary is saved with the chat model that wrote it.
  - A list above the summary shows up to 10 earlier ones (model and time); picking one shows it and puts it in the
    minutes, and the shown one is kept in its place (`summaries.json`, `PUT {summary_use: k}`).
- **Transcribe again loads the speech model it needs.**
  - Whisper or Qwen3-ASR are offered also while they are unloaded, marked "(unloaded)". The page loads the chosen
    one first, for Transcribe again and for new uploads; before, a new upload waited in the queue forever.
  - If the GPU memory is short, the page unloads the chat model first. The next chat loads it again. It does not
    unload it while this page is writing an answer.
  - Gemma 4 E4B transcribes as the chat model, so Whisper and Qwen3-ASR are unloaded to give it room, after a
    question.
  - Gemma 4 E4B is offered while Whisper and Qwen3-ASR are unloaded too (`/v1/server/memory` names it). Before, it
    was missing from the list just when it was the only speech model there.
- **Failsafes of Transcribe again:**
  - stopped while it waits in the queue, the transcript is put back as it was (before, it was marked stopped);
  - if the server stops twice during it, the record is put back with a note, not marked failed;
  - a pass again that failed is noted apart from the record's error (`redo_error`), shown after its details. The
    first build wrote it as the record's error, and the page then said "could not open the transcript".
- **No length limit on summaries and minutes.** Each answer goes on until the model ends it or the context is full.
  - The notes of each part of a long meeting had 1200 tokens. On a 2-hour meeting, part 2 reached that limit and its
    notes stopped mid-way, so the rest of that part was missing from the minutes.
  - The part summaries (700 tokens, at most 15 points), the merges (900, at most 20) and the form (6000) had limits too.

## 2026-11-05: a recording survives a muted or switched microphone; a tab's sound without the speakers

- **A live recording no longer stops when the microphone goes away.** Muting it, Bluetooth earphones connected or
  disconnected, or another default input all ended the microphone's track, and the page took that as Stop: a
  meeting was cut into three recordings. Now the page opens the microphone again (the new default) and the same
  recording goes on.
  - The gap is silence on that track, so the timeline stays right.
  - If the device is still switching, the page tries again after 1, 2, 3 ... s.
  - If the microphone cannot be opened, the recording continues with silence on its track.
  - Stopping a share from the browser's bar still ends the recording.
- New source **"A tab's sound, silent here"**: a tab's sound (a video) is recorded and transcribed without being
  played on the speakers (`suppressLocalAudioPlayback`, Chrome / Edge). It works for browser tabs only; a desktop app
  such as Zoom is captured through "Entire screen" with "Share system audio".
- Every dropdown takes the page's colours. The minutes form's dropdown was the browser's white, and open lists were
  light in the dark theme (`color-scheme` now follows the theme).
- Every dropdown has one look:
  - rounded corners, an arrow, a ring on hover and on keyboard focus;
  - in Chrome / Edge with `appearance: base-select` (checked in Chrome 152), the open list is a rounded card with
    rounded rows, and the arrow turns while it is open;
  - a choice longer than its room wraps instead of running under the arrow;
  - the minutes form's dropdown looks like the buttons beside it.
- Self audit of these changes:
  - a microphone retry still pending after Stop could join the next recording and replace its tab sound; each
    retry now belongs to its own recording;
  - "silent here" with a window or the screen picked says to pick a tab, and the dialog opens on the Tab list;
  - the arrow sits at the right edge of a wide dropdown;
  - buttons, dropdowns and Run / Don't run share an 8 px corner;
  - neutral buttons hover in the accent colour, and only the delete buttons turn red;
  - disabled buttons look disabled.
- Talk and voice messages keep their microphone as a live recording does. When its track ends (Bluetooth
  earphones switched, connected or gone), the new default input is opened and feeds the same capture: Talk keeps
  listening, and a voice message keeps recording. Retries come after 1, 2, 3 ... s, only for the session they
  started in. Checked in the page with stand-in microphones: replaced twice, and nothing after a stop.
- **A shared sound that drops no longer stops a live recording.** Chrome ends the shared sound's track (a tab's, or
  the system's with the screen) when the sound output changes, for example Bluetooth earphones on or off, while the
  share itself goes on. The recording now goes on with that track silent (the microphone keeps recording in a Me /
  Others recording), and a "↻ Share sound again" button takes it up again. The browser's dialog needs a click, so
  this cannot be done for you. Stop sharing in the browser's bar still ends the recording. Checked in the page with
  stand-in shares: kept on, shared again, and the old share's late end ignored.
- **Transcripts stays open with speech to text unloaded.** Unloading Whisper and Qwen3-ASR to make room for
  Qwen3.6 35B locked the whole menu, saved transcripts, summaries and minutes forms included, though none of them
  needs a speech model. The menu is now open while the server has its transcript library, and says that new
  transcriptions need speech to text loaded again. `@` on a transcript in a chat works then too. Checked with the 35B
  loaded and both speech models unloaded: the menu opens, a transcript shows Summarize and the forms.
- **No limit on tool rounds in the web UI.** An answer stopped after 8 rounds of tool calls (the model said it had
  run out), whereas Pi has no such limit. Now it goes on until the model answers. Stop ends an answer at any time,
  and a full context is compacted as before. Only a loop ends it: the very same calls (names and arguments) a third
  time in a row are not run, and the model is asked to answer from what it has.

## 2026-11-04 (night): MCP servers for the model, a self audit of every kernel, the web UI and speech

- **MCP servers** (docs/mcp.md): the web UI's model can use the tools of other programs on this computer, Blender
  through blender-mcp for example. The server is the MCP client:
  - stdio servers come from `%USERPROFILE%\.arcinferzero\mcp.json` in the usual `mcpServers` form;
  - each server is switched on per project, or for the chats outside projects;
  - a server starts at its first use and runs in a job object;
  - its tools reach the model as `<server>__<tool>`;
  - a call that may change something asks Run / Always for this tool / Don't run;
  - returned images go into the chat's files.

  Settings has a section for the servers, their switches and the file. The endpoints are `/v1/mcp*`, from this
  computer only. Checked against a test server: 22 API checks, covering tools over two pages, a missing program,
  the instructions, text, image and error results, an unknown tool, a timeout, parallel calls, a crash and its
  restart, stop, and a config change. In the browser with Qwen3.5 4B: a read-only tool ran without asking, a tool
  that changes something asked for Run, and its image was saved and described by the model.
- **Self audit** (docs/self-audit-2026-11-04.md). Six static reviews covered the 15 kernel files against their
  launches, the web UI against the server routes, and the audio and speech code. Each finding was checked before
  it was fixed.
  - The kernel findings were all latent. They are now errors or harmless, with logits bit-identical to the commit
    before (4B, 9B, 27B, E4B, 12B, 26B).
  - Speech:
    - a job that ends the process (a lost GPU) is no longer restarted at every start: after two attempts it is
      marked failed;
    - live audio keeps its timeline when a piece is lost;
    - utterances can no longer be queued after the recording's finish;
    - a deleted merge stops;
    - merged audio follows an MP4's start delay and gaps, as the pieces' transcripts did;
    - the engine is rebound to slot 0 after a failed part;
    - a lost wakeup after loading a speech model is fixed.
  - Web UI:
    - unloading the chat model no longer leaves the page thinking it is loaded, and the page keeps that model
      instead of the catalog's first (`/v1/models` lists the unloaded model first);
    - a U+0000 HTML injection is closed;
    - transcript preferences are no longer reset;
    - Summarize and Minutes cannot run twice;
    - an upload whose last answer was lost is no longer reported as failed;
    - Talk is refused during a recording;
    - plus smaller fixes.
- QUEUE 31.11 (1), measured and not taken: the driver's wait for the GPU does not spin a CPU core.
  - Default: Qwen3.8 27B, prompt 2048 + 32 tokens, used 16-25 s of user CPU time in ~70 s, most of it loading.
  - Polling with 200-µs sleeps: no faster (prompt 132-137 tok/s either way, generation step 204-206 against 208-212
    ms).

## 2026-11-04 (afternoon): unload models, a model that does not fit refused

- **A chat model that does not fit is refused instead of loaded**: `--ctx auto` raised "no context fits" to 4,096
  tokens and loaded anyway. After a restart Windows gave the GPU 16.55 GiB (20.42 before), Gemma 4 12B needed 8.1 GiB
  next to Whisper and Qwen3-ASR's 7.7, ran out of GPU memory at layer 40 and ended the server. Now the switch fails
  with what it needs and what is free, and the server stays up (`ctx-auto.txt` entries made again: m24).
- **Unload / load** (Settings, GPU memory; `GET /v1/server/memory`, `POST /v1/server/unload {"which": "model" |
  "whisper" | "asr"}`, `POST /v1/server/load`): the chat model, Whisper or Qwen3-ASR freed, the speech models loaded
  again as at start (Whisper 16 s, Qwen3-ASR 10 s), each only while nothing of it runs (no recording; a running
  transcription makes it say busy). The next chat model's `--ctx auto` counts the speech memory as it is then:
  Gemma 4 12B with both speech models unloaded loaded with 106,496 tokens of context.
- **Minutes in your own Word forms**: any `.docx` in `%USERPROFILE%\.arcinferzero\templates` (a company's minutes form
  with its letterhead and signature block) is offered next to "Minutes DOCX" in a transcript. The loaded chat model
  reads the transcript (a long one through notes of its parts) and answers the form's content as JSON held to the
  form's shape (`response_format` json_schema); the server fills the form's tables (tools/doc_template.h: the first
  table's "Label : value" rows by label, every other numbered table rebuilt row by row from its first data row; the
  signature block, header, footer and styles kept) and saves it as a file. Today's 2-hour meeting in the user's
  event form with Qwen3.6 35B: agenda, date and time, 11 participants, 6 agenda items, the Q&A with units, in ~2 min
  of generation; Word opens it. New endpoints: `POST /v1/tools/minutes_templates`, `POST /v1/tools/minutes_docx`.
- A data row that repeats a table's header ("No | Acara", "No. | Acara", "Nomor | Catatan") is left out by the
  server too: the 35B began each table with it and the minutes showed the header twice.
- A form is written whole: a numbered table the model left empty gets one row of "-", a field "-", so a form's own
  sample text (a template made from an earlier meeting's minutes) never stays in new minutes. Keep the templates
  clean anyway: fields empty, one empty row per numbered table, the signature block as it should appear.
- Summarize and the forms load the chat model first when none is loaded, so the transcript is cut to its context
  (it was cut to 8K characters: a 2-hour meeting in 12 parts on a 100K model).
- create_file: a model asked for a 2-hour meeting's minutes wrote six files (one per part, and versions). The tool's
  description now says one call per file, a long document whole in one call, never one file per part; its reply says
  the file is done instead of inviting "a new version".
- A `<br>` in an answer (models write it in table cells) is a line break, not the tag's text; any other HTML stays
  shown as text, and a `<br>` inside a code span as written.
- **Select** in the Transcripts list: a circle on each row; the picked ones are numbered in the order Merge joins
  them (the order they were made), Merge N then joins them, Cancel drops the picks (Ctrl+click and a long press start
  it too).
- **Transcripts and Meetings are one menu** (they were the same list and tools; a recording is not always a meeting):
  one list of files, recordings and meetings; **Record** takes the microphone, a tab's or the screen's sound, or both
  as two tracks (Me / Others, named "Meeting ..."); **upload files**; Summarize and the DOCX / PDF minutes for every
  finished transcript, not only meetings.
- After a bug hunt of the above: loading Whisper / Qwen3-ASR back checks the free GPU memory first (next to Gemma 4 12B
  it is refused: "unload the chat model first"; it would run out of memory); a split model (`--gpus`) keeps the old
  4,096 floor; the speech engines are read under their lock (a request during an unload could read a freed one) and a
  job whose engine was unloaded takes the other one; with both unloaded `/props` has no speech to text, queued
  transcripts wait instead of failing one by one, recordings and transcriptions are refused with the reason; the chat
  model cannot be unloaded where a request could not load it again (`--no-swap`); a model that does not fit at start
  leaves the server running without it (models switchable); the image variant is not the default when it fits no
  context. Web UI: the page is always asked again (no-cache), a stray 22-px SVG that let the page scroll and cut the
  header off is gone, and "GPU memory settings" scrolls the Settings list only.
- A failed answer in a chat is a box with a title and the server's message as text (it was the raw JSON); a model
  that does not fit offers "Unload speech to text" and "GPU memory settings".

## 2026-11-04: transcripts through E4B keep a timeline, warm-up after an update

- A transcript or meeting transcribed by Gemma 4 E4B was one segment per 2 minutes (the model gives no times), so a
  meeting whose live draft showed its utterances with times finished as one block. Its parts are now cut at the
  first pause after 10 s, at most 30 s (the quietest 100 ms near it in speech without pauses), a segment each: an
  89-s meeting 1 -> 5 segments, a 163-s voice message 2 -> 6. Words against Qwen3-ASR's text: 0.129 -> 0.133 on
  the voice message (one word of 241), 0.436 -> 0.487 on the meeting (four words; casual speech the reference also
  got wrong). `/v1/audio/transcriptions` keeps its 2-minute parts.
- **Merge**: recordings picked in the Transcripts or Meetings list (Ctrl+click or a long press, then Merge;
  `POST /v1/transcripts/merge {"ids": [...]}`) become one transcript: their audio one after another as one mono
  48-kHz M4A (a two-track meeting's Me / Others mixed; each segment keeps its speaker), their segments on that
  timeline, each piece's start a mark, `pieces` naming them with their clock times; the pieces stay. Today's meeting,
  four pieces after two server crashes (8 + 1 + 67 + 45 min), merged in 175 s into 2:01:03, 33 segments, 118 MB.
- Merge after a self audit: a merge the server stopped in (or a crash) is "failed" at the next start with its partial
  audio removed (it stayed "merging" for good); a failed merge removes its WAV (gigabytes, a full disk); the server
  waits for merges at its stop; pieces still being compressed are refused for a minute; the 4-GB WAV limit is checked
  as it writes; a merging transcript cannot be edited; a read error inside a piece's audio fails the merge instead of
  cutting the piece short (every later piece's times shifted). Checked: refused requests, a 2-piece merge, a server
  killed mid-merge.
- Web UI after the same audit: a failing part of a meeting summary stops the others and its error stays shown; picks
  for Merge stay in their tab; a voice message keeps the name of what wrote it at recording time; a long press on a
  row no longer selects text.
- The Transcripts tab records mono only (the Mono / Stereo choice is gone; the text was made from the mono mix
  anyway).
- Debug switches `ARC_ZE_SYNC_EACH`, `ARC_LAUNCH_STATS`, `ARC_ZE_KPROPS`: `=0` now means off (any value turned
  them on).
- `ARC_ZE_WATCH=ms` (diagnostics, after docs/device-lost-recording.md §5): every launch signals an event of its own
  and is waited for on it, timed; a launch over `ms` prints as "slow kernel" with its sizes and arguments (device
  addresses), one still running after 1.5 s is printed while it runs (Windows resets the GPU at 2 s), and an error
  prints the last 64 launches before the process ends. For finding the kernels behind the GPU timeouts (TDR,
  LiveKernelEvent 141) Windows logged dozens of times on 2026-11-01..04; slow (4B generation 1.2 tok/s with it on).
- A long meeting's summary asks for its parts' summaries (and each merging round's groups) at once, as many as the
  server has slots (`--slots`, or Slots in the web UI's Settings), so they run together instead of one after
  another; with one slot nothing changes. Not measured yet.
- The web UI's Speech setting picks what writes voice messages and Talk as text: Qwen3-ASR, Whisper, or Gemma 4 E4B
  (while the chat is with E4B). A model no longer hears the clip itself when the server has speech to text (Gemma 4
  12B's own hearing was less exact).
- The first start after an update warms Gemma 4's drafter (MTP) with the generation kernels, and the audio encoder
  with a second of silence: a first meeting after this morning's update took 116 s for 89 s of audio (E4B
  generating at 3.7 tok/s and its audio encoder 21.6 s while their kernels compiled), the next one 3.4 s.

## 2026-11-04: codebook GEMVs, DeltaNet with fewer launches

- One generated token of a DeltaNet layer launches two kernels fewer: `gdn_conv` stores the conv history itself (`conv_state_update` was a launch of its own) and `gdn_recur` turns the raw alpha / beta into decay and beta (`gdn_gates` was one). The same expressions, so the logits are bit-identical on every Qwen3.5 / 3.6 / 3.8 model, with MTP and on split models. Verification passes keep the separate kernels (their replay needs the gated values and the history before the pass). `ARC_GDN_FUSE=0` turns it off. On the laptop's iGPU the speed is unchanged (4B 48.8 -> 48.7 ms a token, 27B within noise): there the GPU's work, not the gaps between launches, sets the time; it is for GPUs where the host's launches show, as between a split model's sums.
- Generation through the codebook types (IQ1_M / IQ1_S / IQ2_* / IQ3_XXS) reads 4 rows per sub-group where it read 2 (`ARC_GV4=0` for 2): Qwen3.8 27B, whose FFN is mostly these types, 181.8 -> 179.2 ms a token (1.4 %), bit-identical; the other models have no such matrices.
- Measured, not changed (QUEUE 31.13): the GEMVs on their own (`bench/gemv_bench`, weights streaming) read 68-76 GB/s on the 4B's Q5_K, Q4_K and Q6_K matrices; the lower numbers of `--prof-gen` come from its events. Q6_K FFN down projections through `gemv` instead of `gemv_v` were 4 % faster alone but no faster in the models (4B 49.0 -> 48.8, 27B slower), so the choice stays.

## 2026-11-03: kernel audit, files split, lighter launches

- **Kernel self audit (every `.cl` file, read against the code that launches it; each finding checked):**
  - Qwen3 dense with 5 q heads per kv head (Qwen3-14B): the split decode attention (`attn_fa_g -DFA_SPLIT`) took 4 q
    heads per sub-group and read the first one's kv head for all four, so heads 5-7 of each group attended with the
    wrong K / V at every generated token. Now the largest divisor of the ratio (`Engine::gq_div`); Gemma 4 (2, 4, 8)
    and the Qwen3 models with 2 or 4 are unchanged.
  - MoE routing: a router row of NaN logits picked no expert, and the id NE then wrote past the counts and read past
    the experts (device lost). The id is clamped to the last expert (`moe_route`, `moe_route1`); finite logits are
    unchanged.
  - `ARC_H8=1` with `ARC_NPU`: the NPU shares copy a weight over the same buffers, so the in-place H8 conversion ran
    twice on shared rows and the NPU read H8 rows as W8. H8 is now off with the NPU, with a line saying so.
  - Guards for shapes no shipped model has (each one silently wrong before): Qwen3.5 attention with a q / kv ratio
    that leaves key tile words unloaded (5, 7, 10 ...) and a RoPE width other than 64; Flash Next with hc_n not
    dividing 8 or inject logits past the padded low rank; QSA's local block kept within 32 KB; Whisper text contexts
    over 448; a DFlash2 window below 1. Gemma 4 vision K / V buffers got the 64-byte slack the other encoders had
    (head 72 read 16 bytes past). Multi-GPU f16 sums keep 1/1024 below the f16 limit (parts that each rounded up could
    add to inf).
- **Files split** (code moved, not changed: logits bit-identical on every model):
  - `zero/kernels/ops.cl` (3,516 lines) into `ops.cl`, `ops_attn.cl`, `ops_attn_g.cl`, `ops_vit.cl`,
    `ops_flashnext.cl`, `ops_dflash.cl`; `decode.cl` (2,047) into `decode.cl` and `decode_moe.cl`. A kernel builds from
    its part and the ones before it (`KernelParts`, zero/clrt.h), the same text it had in the one file, so a norm's
    or a GEMV's build no longer compiles every attention, encoder, Flash Next and MoE kernel: shorter first-run
    kernel builds. The cache of compiled kernels is rebuilt once.
  - `zero/engine.h` (4,262 lines -> 1,378) into `engine_setup.h`, `engine_load.h`, `engine_load_gemma.h`,
    `engine_alloc.h`, `engine_stream.h`, `engine_slots.h`, `engine_sessions.h`; `tools/server.cpp` (3,308 -> 2,185)
    gives its file tools to `server_file_tools.h`. Each part is included where it was cut, so the compiled class is
    the same text.
- **Lighter kernel launches:** an argument given the same value as at the kernel's last launch (as passed to Level
  Zero: a buffer as its device pointer) is not set again; most arguments of a decode step repeat. `ARC_ARG_CACHE=0`
  sets every argument as before.
- **Web UI tool and system prompts tightened**: 3,013 -> 2,520 prompt tokens with every tool on (-16 %); on Gemma 4
  E4B the same tool chosen with the same arguments in 8 of 8 test requests (web, page view, memory, Word / Excel
  file, terminal, file list, no tool).

## 2026-11-03: launcher without serverz.exe

- **2D block loads for the XMX prompt GEMM (QUEUE 31.8; built, not yet run, off by default: `ARC_GEMM_2D=1`).** On
  Arc B-series cards a step's activations, 8 token rows x 64 bytes, come in one 2D block load
  (`cl_intel_subgroup_2d_block_io`) shaped as the DPAS A operand, instead of 16 one-row reads; `ARC_GEMM_2D_PF=1`
  prefetches the next 64 bytes. Checked against DP4a at start with the other XMX layouts; when it fails, XMX stays
  on without it. GPUs without the extension (the Core Ultra 125H's Xe-LPG) are unchanged: logits bit-identical.
  `bench/gemm_sweep.ps1` row X2D.
- **H8 prompt GEMMs (QUEUE 31.12; built, not yet run, off by default: `ARC_H8=1`).** Weights and activations rotated
  by a Walsh-Hadamard transform in blocks of up to 1024 values along K, both int8 with one scale per 256 values, so
  the GEMM is pure int8 dot products with one multiply-add per 256 values instead of a rescale every 16 or 32
  (zero/engine_h8.h, zero/kernels/h8.cl, gemm.cl QTYPE 110). One kernel for the iGPU (DP4a), Arc B-series (int8 DPAS,
  checked against DP4a at start like every XMX layout) and split models (each shard rotates within its own K).
  Accuracy simulated first on the CPU (`tools/ref_forward` `REF_HAD`): Qwen3.8 27B KL 0.00057 against f32 (plain
  per-row int8 0.038), Gemma 4 E4B 0.00198. Two-pass models (Gemma 4 26B / 12B) and expert GEMMs keep their path.
  `bench/gemm_sweep.ps1` has an H8 row for B-series owners.
- **Second self audit of the web tools and multi-GPU** (a static review, each finding checked in the code; built, not
  yet run: the GPU was busy):
  - web tools: audio from a URL decoded with a 30-minute cap (~115 MB of samples instead of up to 700 MB) and 60 MB
    at most; each kind's size decided from the headers before the body (a refused type or a too-large Content-Length
    reads nothing); a body cut at its size or the deadline says so; a read of 0 bytes ends the loop; any web port
    (browsers' restricted service ports refused) instead of 80 / 443 only, on every redirect too; one URL parser.
  - web_view: Edge must run inside its job (else not at all), a timed-out run's read is cancelled so a request
    cannot hang; the job holds at most 3 GB and 32 processes; the proxy serves only Edge's processes of a render
    running now (no other program can tunnel through it), counts connections atomically and stops a tunnel at
    256 MB; the URL is percent-encoded on Edge's command line; the DOM read from its first 4 MB; profile folders
    swept at every render; WIC's buffer lock checked.
  - multi-GPU: a pass with no barrier completing for `ARC_TP_TIMEOUT` + 30 s is given up on (a shard stuck inside
    a driver call waited forever), with a log line 30 s before; after a fault left a split model unfreed, no new split
    model in that process; a job is never published over one still running, the stuck list read under its lock;
    `ARC_TP_TIMEOUT` 5-3600 s; odd row lengths, a bad layer number and a vocabulary too small for the GPU count
    refused at load.
  - the re-audit of these fixes: the size check from Content-Length applies only to files (whole or nothing; a page,
    a search page or a GitHub API reply is read up to its limit as before, which the first fix had broken); a file too
    large is 413 and one cut by the deadline 504 (both had come back as 415); a page or text that is not cut no longer
    falls into the file path (a slip of the first fix, found in the re-check); internationalized hosts (münchen.de) are
    checked and opened as punycode; the proxy looks a connection up again before refusing it and logs refusals; a page
    stopped by Edge's 3 GB limit says so; a 304 is not reported as a redirect; `WSAStartup` once in `check_host` too.
    tests/test_web_tools.cpp checks the kept links, the web ports, the URL parser, IDN hosts and web_view's
    command-line URL.
  - the third round: a body that stalls or drops mid-way marks itself not whole, so a cut file is refused (504)
    instead of saved as whole; web_fetch connects to an internationalized host by the punycode name it checked; the
    proxy's refusal log never goes silent (every 100th after 20); Edge's memory note kept next to a timeout's.
- **web_view** (new tool, tools/web_view.h): a page as a browser shows it. Microsoft Edge, headless, takes a
  screenshot of one screen (shown to a model that sees images) and gives the page's text after its scripts ran, so
  pages built by scripts are read too (a GitHub issue page: its comments). Edge's requests go through a proxy in the
  server that reaches public addresses on ports 80 / 443 only; a new empty profile each run, removed after.
- **Audio from a URL**: web_fetch saves MP3, M4A, WAV, FLAC, Ogg Opus... (up to 60 MB, 30 minutes transcribed) and returns its speech as
  text from Qwen3-ASR or Whisper (whisper.cpp's jfk.wav: 5.7 s, word for word).
- Self audit of the web tools: Edge inherited every inheritable handle of the server (other clients' sockets): now
  only its output pipe; a page or text is read from its first 4 MB inside the request (100 MB was for any URL), and at
  most 4 fetches or views run at once (64 at once could hold 6 GB); the proxy's listener cannot spin a core on errors;
  COM set up and taken down in pairs; Edge's profile folders removed with retries and old ones swept; the Latin-1 to
  UTF-8 conversion only for text (it could change a PDF's bytes).
- Every exe is built with Control Flow Guard (`/guard:cf`; build.ps1), as the server now parses files from the
  internet. Logits bit-identical; Gemma 4 E4B generation 14.06 / 15.00 without against 13.46 / 13.56 / 15.28 tok/s
  with, run-to-run noise (docs/before-after.md).
- **web_fetch reads what a person reads** (tools/web_tools.h, tools/web_github.h; docs/server.md):
  - links to files and to other issues / pull requests keep their URLs (`[text](url)`), so the model can open them;
    the other links show their text, and `"links": true` gives every URL to explore a site (the URLs of every link made
    pages 30-75 % longer; this way 0-22 %);
  - a GitHub issue or pull request comes from GitHub's API with every comment, the files attached in the thread listed
    at the top (its page, built by scripts, often had no comments);
  - PDF, Word, Excel and PowerPoint files (up to 20 MB) are read and saved in the chat's files; images are saved and
    shown to a model that sees images; text attachments (`.txt`, `.log`) read as before; archives and programs refused.
  - Checked: Gemma 4 E4B asked about the event_probe log attached to issue #4 opened the issue, picked that attachment
    from the list and answered from it; it read a screenshot fetched from issue #5.
- `bin\membw_probe.exe` (new, in the package): memory read bandwidth of the CPU (1..all threads), the GPU, and both
  at once. On the 125H the iGPU reads 73-74.5 GB/s, the CPU at most 72.5 (all 18 threads), both together ~84: decoding on
  the CPU (xenolith's choice on Raptor Lake) would not be faster here (docs/speed-progress.md).
- Discrete GPUs: the 2-8 token GEMV of MTP / DFlash2 verification now uses 128 registers per thread by default (a
  Pro B60: 27B MTP 43.3 -> 47.1 tok/s). `ARC_GEMV_MT_GRF=256` goes back; `decode_try.ps1`'s row is now "mtp
  MT_GRF=256". iGPUs unchanged.
- When `bin\serverz.exe` is missing (a git clone has no exes), the launcher says so in the model panel: download the
  ready package from the releases page, or run `setup.cmd` to build it. It also offers to run `setup.cmd` once per
  window. Before, only the line under the empty list said it, which was easy to miss (issue #5).
- `ARC_GEMV_MT_GRF=128` tried on the 125H iGPU: 27B with MTP 11.78 -> 9.57 tok/s, so the iGPUs keep 256 registers
  (docs/xe2-tuning.md). Nothing changed in the engine.

## 2026-11-02 (night): Gemma 4 31B, memory and projects in the web UI, B60 switches

**Gemma 4 31B QAT** (`g31` in setup and the catalog; Google's Q4_0, Unsloth's drafter)
- KL against the f32 reference on a 536-token prompt: 0.00000 on the prompt path and the decode path (max 7e-5),
  the same top token at every position.
- A tight-memory mode for a dense model whose weights fill more than 85 % of an iGPU's share
  (`Engine::plan_tight`): part of the weights in host memory (bit-identical logits), prompt chunks of 1024,
  sliding-window rings with a margin of one chunk, `--ctx auto` from 1024 tokens. Only the 31B here; the other
  models plan as before. The host share is bounded by the RAM free at the start and is not cached; the server's load
  places the same amount its context probe did.
- On this laptop: generation 3.6 tok/s, 7.8 with the drafter; context 2048 (1024 with vision).

**Web UI memory and projects**
- `MEMORY.md` in the data folder: the model's `remember` / `forget` tools and Settings > Memory. A chat keeps the
  notes it started with; chats from before memory keep their prompt.
- Projects: a folder of yours, with its `AGENTS.md` (or `CLAUDE.md`) as instructions, a memory of its own, its
  files for the file tools (`project:<id>/<path>`) and the terminal opening there.
- Self audit: a chat reads only its own project's files; memory and projects only on this computer; `forget`
  removes at most 3 notes; the user folder, AppData and key folders cannot be projects; project files have a
  document cache of their own; a removed project's chats show under "No project"; a project file's digest notes
  get their own name.
- `AGENTS.md` for coding agents (Claude Code reads it through `CLAUDE.md`).

**Discrete GPUs and multi-GPU** (off by default; no change on the iGPU)
- `ARC_GEMV_PF=1`: the single-token GEMV issues all its rows' reads first (bit-identical; a row in
  `bench/decode_try.ps1`).
- `ARC_TP_ATT_QSPLIT=1`: the 35B's attention split by q-head over 4 GPUs (KL to one GPU 0.011 vs 0.008 whole).

## 2026-11-02 (late night): self audit of the day's B60 work

Three independent reviews (f16 XMX GEMM, multi-GPU changes, event probe and scripts). Each finding was checked in
the code before it was fixed.

**`event_probe`**
- Events were reused every 2 sums. A GPU that ran ahead could pass its wait on a peer's signal from 2 sums earlier
  and read stale data. The probe now uses a ring of 3 events and checks the data of 200 sums. QUEUE F31.3's design
  is corrected to match.
- A wait that never ends now releases every GPU and stops the probe instead of hanging it.
- Every call's result is checked.
- Output is unbuffered, so nothing is lost when it goes to a file.
- On real GPUs, one thread per GPU appends the work, as the engine does.

**f16 XMX GEMM**
- Weights are decoded times 16, not 256. With 256, a weight of 256 or more became inf and its column NaN.
- The f16 activations' buffer is reserved with the others, so the memory plan counts it (143 MB on the 27B).
- Chunks of 41-127 tokens whose size is not a multiple of 32 now use 16 or 8 tokens per sub-group instead of
  falling back to DP4a. A 48-token prompt: KL against DP4a 0.00019.
- The start-up check covers more cases and goes through the engine's own launch.
- The check's verdict is kept per device. A GPU wait that gives up during the check (this applies to
  `xmx_check` too) is not taken as a verdict.
- `act_half` is built without the GEMM.
- Checked: CG 1 / 2 / 4 bit-identical; 27B KL against DP4a 0.00069, unchanged by the new scale.

**Multi-GPU**
- A faulted split model now also sets every GPU's abort, so a given-up thread stops polling its wait.
- The wait-limit fields are atomic.
- The weight upload's staging buffer comes from the throwing allocation, so a shard short of host memory falls back
  to one GPU.
- Freeing a half-built shard keeps the first error.

**Also**
- A fused SwiGLU is never cut into split-K pieces (gemm.cl too; no model reached it).
- `gemm_sweep.ps1` / `decode_try.ps1`:
  - environment variables are removed even after Ctrl+C;
  - stderr no longer stops a sweep;
  - X16 rows are skipped where the f16 GEMM does not run;
  - X16 is never combined with DP4a only.

**Regression:** one GPU bit-identical; split 27B as before; split 35B as before with `ARC_TP_RG_GU=0`, and equal to
b3da0bf by default; f16 fallback equal to f32; the server's wait fault, OOM fallback and E4B tests pass.

## 2026-11-02 (night, 2): B60 queue F31.1 and F31.2

- **`ARC_X16_CG=2 / 4`**: the f16 XMX GEMM covers 2 or 4 column groups per sub-group, so each activation read feeds
  that many DPAS. With 1 group, every 16 columns re-read the activations from L2, which likely caps it far below
  XMX's rate. Logits are bit-identical for CG 1 / 2 / 4 (27B, DPAS emulated). `gemm_sweep.ps1` has an X16CG row.
- **`bin\event_probe.exe`** (in the package): can GPUs wait on each other's events through host memory, without
  peer access, and what does a sum cost that way against today's host wait and CPU barrier? It also checks the
  failsafe (the host releases a GPU waiting on a dead peer) and the driver's memory-wait extension. Laptop
  (`--sim 2`, one iGPU, a test of the tool): parts intact, 22.4 -> 16.7 us per sum, failsafe works.

## 2026-11-02 (late): B60 checklist items

- **Split MoE prompts: gate / up through moe_rg** as the down projection already was. Before, gate / up ran the
  per-tile kernel. Laptop (simulated 2-GPU split, 35B, 1K prompt): 498.7 -> 511.9 tok/s; KL to one GPU 0.0113 ->
  0.0066. `ARC_TP_RG_GU=0`: as before.
- `ARC_GEMV_MT_GRF=128` (the 2-8 token GEMV's register file, discrete GPUs) and `ARC_TP_RS_MIN=N` (the f16
  reduce-scatter's row threshold), for measuring on B60s.
- The XMX checks run once per process, not once per GPU of a split model.
- `tp_half` no longer writes a GPU's own rows (only range-checks them). Bit-identical.
- One GPU: logits bit-identical; split 27B and split 35B with gate / up per tile: bit-identical to before.

## 2026-11-02 (night): an f16 XMX prompt GEMM for discrete GPUs (`ARC_X16=1`)

- **`kernels/gemm_x16.cl`**: the prompt GEMM for W8 weights (the 27B's IQ3_S) in f16 on the XMX engines. Weights are
  decoded to f16 once per 16 columns with their scales applied, activations are made f16 once per GEMM, and one
  DPAS accumulator per 8 tokens runs over the whole row. The int8 XMX kernel rescaled every 32-value block on the
  vector unit, so it was only ~10 % faster than DP4a on a B60.
- Off until a B60 measures it: `ARC_X16=1` on a discrete GPU with XMX, checked against DP4a at start.
  `bench/gemm_sweep.ps1` has rows for it (X16, X16TM, X16GRF). Checked on the laptop with DPAS emulated
  (`ARC_X16_TRY=1`): KL against DP4a 0.00069 on the 27B. iGPUs: unchanged, logits bit-identical.

## 2026-11-02 (night): fixes from a second audit (DeepSeek, static)

- **A split shard out of memory ended the server** instead of loading the model on one GPU: its allocations now
  throw while it is made (`ARC_TP_OOM=r` tests it).
- **Whisper / Qwen3-ASR on GPU 0 shared the split model's wait limit**: a long wait of theirs could mark the split
  model faulty. The limit now applies only to the split model's own work.
- **A faulted split model left its wait limit on the GPUs** for the next model loaded; it is now taken back.
- `verify_batch` reads this engine's own logits rows (a split shard has a part of the vocabulary; not reachable yet,
  a split model has no MTP); the RAM tier's size is read under its lock. One GPU: logits bit-identical.

## 2026-11-02 (evening): multi-GPU self audit and failsafes

- **f16 sums out of range**: a prompt chunk's partial sum beyond f16 (65504 / GPUs) on any GPU makes every GPU sum
  that projection in f32 instead of turning it into inf / NaN (`ARC_TP_F16_LIMIT=0`, tests: bit-identical to f32).
- **A GPU wait that gave up was taken as "in step"** (from a review): with 2 GPUs a hung GPU 1 could leave the
  barrier count off by one and later sums silently wrong. Now any barrier or wait give-up breaks the split model
  for good (`/health` 503); a clean failure needs every GPU to have stopped alike, the same sums and no barrier in
  progress.
- **Unloading after a GPU fault** could end the process (a wait throwing in a destructor) or free memory a GPU or
  thread still used: the waits go back to no limit first, and after a fault nothing is freed until a restart.
- Shards with another weight layout / chunk / context than GPU 0 fail at load (runz too); `serverz --gpus` loads a
  model that cannot be split, or a split that fails, on one GPU; the three new sum kernels are released; a broken
  model's mirror no longer writes to the other shards first. One GPU: logits bit-identical.

## 2026-11-02: `serverz --gpus`, with a failsafe for a GPU that hangs

- **`serverz --gpus N`**: the server runs a split model (Qwen3.5 / 3.6 / 3.8 dense, the 35B-A3B) with `--slots` and
  batched steps. Shard 0 is the server's engine; its state-changing calls are mirrored on the other shards
  (`zero/mgpu/tp_mirror.h`) and their logits joined; a request's cancel is decided once for all. Text chat only for
  now (no MTP / DFlash2, images, prompt or session caches on disk). Over HTTP on the laptop (simulated split): the
  same greedy answers as one GPU, two chats at once the same as each alone, cancel and the next request fine.
- **Failsafe**: a shard waiting at a sum longer than `ARC_TP_TIMEOUT` s (default 120), or a split model's GPU wait that
  long, stops every shard with an error naming the GPUs that did not come; a thread stuck in the driver is given up
  on. The request fails, the server stays up, `/health` answers 503 until it is restarted. One GPU: no limit as
  before, logits bit-identical.

## 2026-11-02: batched decoding over a split model

- **Slots and batched decoding with `--gpus`**: a split model keeps its conversation slots (each GPU its part of
  every slot's state) and `TpEngine::forward_batch` runs several slots' generation steps in one pass, the sums
  carrying all their rows at once. `runz --gpus N --bench-batch M` checks the batched logits against each slot alone
  (bit-identical for the 27B over 2 and the 35B over 4, simulated on the laptop) and times 1..M slots. Not yet in
  `serverz`. One GPU: logits bit-identical.

## 2026-11-02: multi-GPU prompt sums in f16, reduce-scatter

- **A split model's prompt chunks sum through a reduce-scatter in f16** (`zero/mgpu`, `tp.cl`): each GPU sums one
  block of rows over all parts and shares that sum, instead of every GPU reading every part in f32. About 4.4x fewer
  bytes through host memory per sum on 4 GPUs, 4x on 2: on 4x B60 the split 35B's prompt spent 65-80 % of its time
  in the sums and ran slower than one GPU. Not yet measured there. Generation keeps the one-step f32 sum;
  `ARC_TP_SUM=f32` for the old sum everywhere. KL against one GPU (laptop, split simulated): 27B 0.0016-0.0018 mean
  (f32 sums 0.0009-0.0012), the same greedy text; one GPU unchanged (bit-identical).

## 2026-11-02: 128 registers for the prompt GEMM on discrete GPUs

- **Arc B-series (one card or several): the dense prompt GEMM now uses 128 registers per thread**, from the B60
  owner's sweep (issue #4: Qwen3.8 27B 450 -> 617 tok/s). `ARC_GEMM_GRF=256` for the old build; the MoE expert
  GEMMs keep 256 until measured (`ARC_MOE_GRF=128`).
- The `zero/xe2` switches act on discrete GPUs only: iGPUs with XMX (Lunar Lake, Arrow Lake) keep the iGPU kernels,
  where 128 registers made the 35B's prompt about 3x slower on the 125H. iGPUs: the same kernel builds as before,
  logits bit-identical.
- `bench\gemm_sweep.ps1`: GRF 128 is the default it sweeps from; new `MOEGRF` row for MoE models.

## 2026-11-02: launcher "Failed" pop-ups (issue #5)

- **Every start and stop showed "Failed:" over and over in Windows PowerShell 5.1**: there `Start-Process
  -PassThru` gives a `$null` ExitCode once the process ends, unless its handle was taken while it ran, so a start
  that went well counted as failed. The launcher now takes the handle (start / stop and recording), and clears
  the finished process before showing a message box: the timer goes on ticking while one is open, which showed
  the same box again every 0.5 s. The box now also gives the exit code. PowerShell 7 was not affected.

## 2026-11-01 (night): switches for Arc B-series tuning

- **Switches to measure on GPUs with XMX** (B580 / B60), in `zero/xe2/engine_xe2.h`: `ARC_GEMM_GRF=128` (the prompt
  GEMMs without 256 registers per thread), `ARC_GEMM_CG=2|4` (column groups per work-group), `ARC_GEMV_GRF=256`.
  Ignored on the iGPUs, where every kernel is built as before (checked: the same kernel builds, bit-identical logits,
  same speed); with them on, the XMX check passes and the logits are bit-identical.
- `serverz --act256` (as in `runz`): one activation scale per 256 values; less accurate (35B: KL 0.009-0.026 against
  the default), a switch to measure, not a default.
- `bench\gemm_sweep.ps1` sweeps `GRF`, `CG` and `ACT` too; new `bench\decode_try.ps1` (generation plain, MTP,
  DFlash2, GEMV switches); what to run on a B-series card: [docs/xe2-tuning.md](docs/xe2-tuning.md).

## 2026-11-01 (evening): XMX check at 32 tokens per sub-group

- **`ARC_GEMM_TM=32` kept DP4a on XMX GPUs**: the XMX check's 64 test tokens gave its split-K case an empty grid
  at 32 tokens per sub-group, so the check failed and `bench/gemm_sweep.ps1`'s TM 32 rows measured DP4a. It now
  tests 4 tiles of whatever TM is set (64 tokens at the default 16, unchanged). Found in a DeepSeek review.
- `ARC_GEMM_TM` takes only 16 or 32 (others warn and use 16; `gemm.cl` stops at build time on any other TM).

## 2026-11-01 (later): multi-GPU MoE, experts in RAM

- **Qwen3.6 35B-A3B over several GPUs** (`runz --gpus N`, and its fine-tunes such as Ornith 1.5 35B): the routed
  experts divided over the GPUs, each streaming and caching only its own; the attention layers stay whole on every
  GPU over 3-4 GPUs (the 35B has 2 kv-heads). Checked on one GPU with `ARC_TP_SIM` over 2, 3 and 4 shards: KL to
  one GPU no larger than one GPU's own between two chunk sizes. Details: [docs/multi-gpu.md](docs/multi-gpu.md).
- **Experts in RAM** on GPUs with memory of their own (B580 / B60): each expert read from the SSD stays in pinned
  RAM (up to the free RAM less 16 GiB, `serverz --expert-ram-gb N`, 0: off) and is copied from there by the GPU
  the next time. Never on an iGPU. Logits bit-identical.

## 2026-11-01: Ornith 1.5 35B-A3B checked

- **Ornith 1.5 35B-A3B** (a Qwen 3.5 MoE fine-tune for coding agents, MIT) runs as it is: the official Q4_K_M GGUF
  with its MTP block and `mmproj`, listed with MTP and images; generation 15.9 tok/s plain, ~23-24 with drafts (its
  MTP block 71 % accepted, Qwen3.6's DFlash2 83 %). Its Q4_K_M experts are 28 % larger than Qwen3.6's UD-IQ4_XS, so
  less of them fit the cache. Details: [docs/models.md](docs/models.md).

## 2026-10-31 (late): fixes from a static review ([BUGS.md](BUGS.md))

- **OCR save to a folder of your own** only from the server's own page or a client without an Origin: a page
  another local program serves could call the chat API and write a `.md` into any folder (checked: 403).
- An OCR save never replaces a file after 999 taken names (409); `chat.json.tmp` and `CHAT.JSON` are reserved names
  in a chat's folder; chat file references found in pretty-printed chat JSON too (they could be deleted as unused).
- Numbers from requests and prompts read without overflow (`read_file` offset / pages, OCR page numbers, transcript
  export options); `read_file` never starts inside a UTF-8 character; error replies say `Connection: close`;
  `ARC_QWEN_PS` checked; the web UI skips a non-JSON stream event; smaller hardening from `/analyze`.

## 2026-10-31 (last): multi-GPU measured on 4 Arc Pro B60

- **First numbers from real GPUs** (issue #4): Qwen3.8 27B generation 1.63x on 2 B60s, 1.97x on 3, 2.44x on 4
  (45.7 -> 18.7 ms a token, ~53 tok/s); pp512 1.28-1.38x. Table and what limits it: [docs/multi-gpu.md](docs/multi-gpu.md).
- **Fixed**: `serverz --npu on` found no NPU when started without Whisper / Qwen3-ASR (Gemma 4 12B: "no NPU device
  in Level Zero"): Level Zero was initialized for every driver type only in the speech service's start, after its
  early return, and `--ctx auto` started the GPU runtime (GPUs only) before the engine could. The server now does it
  first, right after reading its options.
- **Fixed**: 3 and 4 GPUs sometimes ended while loading in the driver's "Abort was called at 252 line in file:":
  the shards after the first were made at the same time on one Level Zero context; now one after another
  (`ARC_TP_PARALLEL_LOAD=1` for the old way).

## 2026-10-31 (late night): self audit fixes, the README as a landing page

- **Gemma ring snapshots, after an audit** (docs/self-audit-2026-10-31.md):
  - after a restore no rewind reaches below the restored window (it could read an abandoned conversation's keys);
  - the rings' copy is taken only when the rings are about to overwrite it, not at every snapshot: a turn that never
    goes ~4K positions past its start costs nothing (a copy: E4B 30 MB, 12B 480 MB of RAM, 12B 233 ms);
  - `runz --ring-snap-test` sizes its run to the model's rings and also checks the rewind below; E4B and 12B pass.
- **OCR**: a page stopped while being read is read again by the next "lanjut" (its heading had counted it as read).
- **digest_file**: a combining step that does not shrink the notes keeps the ones before it.
- **Documentation**: the README is a landing page (what it is, why, how to try it, results, models, an index of the
  docs); its long sections moved word for word to [docs/install.md](docs/install.md),
  [docs/server.md](docs/server.md), [docs/models.md](docs/models.md) and [docs/architecture.md](docs/architecture.md);
  [docs/features.md](docs/features.md) tours the best features.

## 2026-10-31 (night): Gemma 4 conversations keep their cache after long answers and tool results

- **The same prompt every turn**: Gemma 4's template keeps an assistant tool call's reasoning while the turn's tool
  rounds go on and drops it once the user writes again, so the next turn's prompt differed right before the tool
  results. The server now renders a tool call without its reasoning every time (`gemma_history`). E4B in the web UI,
  "Ringkas README.md" (a 20K-token read) then "Model apa saja yang didukung?": the follow-up's prompt 22,092 tokens,
  **21,846 from the cache, 0.8 s** (it was 2,234 from the cache, 38.4 s).
- **Ring snapshots**: Gemma's sliding-window layers keep a ring of ~4K positions beyond their window, so the cache
  could go back only that far (`rewind`). The engine's snapshots (end of the prompt, start of the model's turn) now
  also keep a host copy of the rings' last window (13.7 ms to take, 6.4 ms to restore on E4B); when a request
  differs further back than the rings reach, the latest snapshot before it is restored instead of processing the
  whole conversation again. `runz --ring-snap-test` (a Gemma model, a prompt of 7,600+ tokens): restored after 6,000
  more tokens, the next 600 tokens' logits bit-identical to a fresh run.
- `digest_file`'s outline note says "do not answer from it": E4B, asked about all of a 159 KB file, had answered from
  the outline alone; now it called `digest_file` (4 parts, 306 s) and answered from the notes.
- `ARC_DUMP_PROMPT=file`: every rendered prompt appended to the file (where two turns' prompts differ).

## 2026-10-31 (late night): digest_file, tool-call fixes from an audit, a shorter prompt

- **`digest_file {file_id, focus}`** (Files on): a document longer than one read, for all of it (a summary, a review,
  its weak points). The server reads it part by part with the loaded model, each part a request of its own (no
  compaction, no tool rounds used), and returns notes of every part with their pages.
  - Parts end before a section's heading (a function's start in source files), else a page's heading, else a
    paragraph's end; a paragraph longer than a part is cut at its lines; a part that starts inside a section is
    told which one it goes on with.
  - The notes are saved as `<name> (notes).md` in the chat's files: a later call reads them at once (whatever its
    focus), an unfinished one goes on from its last part (Stop keeps the notes so far).
  - Notes longer than one read are combined again until they fit, and never come back longer than one read.
  - Checked with Qwen3.5 4B at 16K context: README.md (57 KB) 3 parts in 177 s; `tools/server_ocr.h` (30 KB) 3 parts in
    85-92 s; the same call again 0 s.
- **Fixed** (an audit of the tool-call path):
  - Qwen: a `<tool_call>` written in the reasoning was taken as an open call, so after `</think>` every token failed
    the constraint (a scan of the whole vocabulary each) and the real call went unchecked.
  - Qwen: string parameters with an `enum` (list_files' `scope` / `kind`, create_file's `page`, terminal_panel's
    `action`) took any text; now one of their values.
  - `tool_choice: "none"` keeps the tools in the prompt and only stops the call's open marker, so the web UI's last
    answer after 8 tool rounds no longer processes the whole chat again (the prompt is the same 2,680 tokens; three
    tries answered in words).
  - A chat answer that no longer fits in the middle of its tool rounds shortens its own earlier rounds' results
    before it gives up (a compaction keeps them).
  - `list_files` 20 files by default and `search_chats` without a query: at most one read of the context.
  - `read_file`: the outline for any text one read cannot hold (it was only over 24,000 characters), and its parts
    point to `digest_file`.
- **Shorter tool texts:** what a system text and a tool's description both said is said once (the sheet and slide
  layout, the terminal's session rules, digest_file's use), and two texts that disagreed on who allows a command now
  agree. The prompt with every tool on: 2,870 -> 2,680 tokens (Files alone 2,132 -> 1,995).

## 2026-10-31 (night): reading an OCR .md with a chat model

- **`read_file` reads a document whole** when the model's context takes it in one read (`files::read_budget`) and
  no `max_chars` is asked: without arguments, and from an `offset` too (the rest at once); a longer one still gets
  its outline, and parts. Qwen3.5 4B (262K context) read the 56-page OCR `.md` (98 KB, 25K tokens) a page-section at
  a time, then with `offset: 0` in 12,000-character parts, and ran out of its 8 tool rounds at 80K of 98K. Now, in
  the web UI, "Baca seluruh file ... lalu berikan kekurangannya": one call, the whole file (23K-token prompt,
  670 t/s), the answer from all of it.
- **`pages: "A-B"` in a Markdown file with `## Page N / M` headings** (an OCR model's `.md`): those pages' sections
  in one call ("26-30" said "no text" before). The web UI's `read_file` description says so.
- **Qwen tool calls with a number argument** (`section: 12`): every token after its `</parameter` was refused by the
  call's constraint, each one a scan of the whole vocabulary, so tool calls ran at ~13.5 tok/s instead of ~18.
  Fixed in `tools/tool_constraint.h` (a closed value is checked as one that has ended); details in
  [docs/before-after.md](docs/before-after.md). `ARC_DEBUG_TOOLFIX=1` logs each refused first choice.

## 2026-10-31 (late evening): saved OCR text stays in the file

- **Saved to a .md**, the OCR answer shows only the bar of the pages done ("reading page N / M…": the server now
  sends each page's heading before it reads the page), not the text.
- The chat keeps a note instead of the pages: the last page's heading (the next "lanjut" goes on after it) and
  "the text of pages A-B is saved in the file NAME in this chat's files (read_file it)". A chat model switched to in
  the same chat reads the file from there.
- A folder of the user's gets a copy in the chat's files under the same name (a chat model's `read_file` reads no
  folder of this computer). Checked in the web UI on a 2-page PDF: the bar only; the external `.md` and its copy the
  same 1,881 bytes; `list_files` / `read_file doc_sample.md` of that chat find it.
- Not saved: every page shows, as before.

## 2026-10-31 (evening): launcher errors, PDFs of a new chat, NPU messages

- **Launcher** (issue #5): the server monitor and the model details popped up "Index (zero based) must be greater
  than or equal to zero..." every 2 s. In `$L.Add("... {0} {1}" -f a, b)` the commas split the method's arguments,
  so `-f` got one value; each such line now has its own parentheses (`scripts/arc-launcher.ps1`).
- **PDFs for OCR models**: the first PDF of a new chat could fail with "An item cannot be found at the specified
  path". The chat's folder is renamed when the chat is first saved, which came while the PDF was being opened. The
  PDF is now read into memory once and rendered from there (`tools/pdf_render.h`).
- **Self audit** of the OCR mode (docs/self-audit-2026-10-31.md, evening):
  - a page the model could not read stops the pages (`[OCR: stopped at page P: why]`), so the web UI no longer
    sends "lanjut" into the same error to the PDF's end;
  - PDF answers carry the pages' `timings` (the statistics line said "stopped");
  - an `.md` that cannot be written is refused before any page; `CON` / `NUL` / `COM1` as its name become
    `ocr CON.md`.
- **NPU**: a driver's newer graph extension (1.9 and up) is taken too, and "no NPU" now says what is missing: no NPU
  device in Level Zero (the Intel NPU driver), or a driver too old for graph extension 1.8.

## 2026-10-31 (late night): long PDFs for OCR models

- **Every page, by itself**: a PDF is read 50 pages a turn. An answer with pages left ends with
  `[OCR: N more page(s); "lanjut" reads pages A-B]`, and the web UI sends "lanjut" itself until the last page
  (Stop ends it). The words may also name pages (`halaman 51-100`, `page 7`). A "lanjut" goes on with the same
  PDF and task after the highest `## Page N` of the answers so far.
- **Saved to a file**: when a PDF is sent to an OCR model, the web UI offers to save its text to
  `<the PDF's name>.md` in the chat's files (`ocr_save`, `chat_id`).
  - The question comes in a modal of the page, asked again with every PDF sent, not the browser's confirm box:
    - the file's name (`<the PDF's name>.md`) and folder (empty: the chat's files; or a folder of this computer,
      taken from requests of this computer only);
    - Save to .md / Just show it (Esc: just show it).
  - An existing file is never written over: `name (2).md` then. The "lanjut" turns go on with the file the server
    named at the end of its answer.
  - Each page is appended once read, and the file shows in the Files panel.
  - Saved or not, the answer shows every page under a bar of the pages done, and the chat keeps them all. A chat
    with an OCR model is not compacted (the server reads only its last turn), so no page is lost to a summary.
  - Checked on a 450-page service manual: pages 1-2, then 449-450 appended to the same file; in the web UI the bar
    counted on and "lanjut" went by itself.

## 2026-10-31 (night): faster BF16 models (the OCR model)

- **Float matrices stacked as quantized ones are** (`zero/engine.h`):
  - DeltaNet `qkv` + `z` + alpha / beta: one GEMV, since a BF16 GGUF's float matrices become the same Q8_0 rows
    first; alpha / beta join the stack when their rows come in 16s, not only 64s;
  - FFN `gate` + `up`;
  - gated attention `q` + `k` + `v`.

  Xiaomi-OCR-0 (Qwen3.5 0.8B) runs 9 GEMV launches fewer per layer:
  - generation 69.3 -> 73.2 tok/s, prompts +2 %;
  - logits bit-identical;
  - quantized models take none of these paths.

  The output head as Q4_0 was 86 tok/s, but KL 0.048 against f32 (the limit is 0.015), so it stays Q8_0. The image
  encoder (~1.44 s for a 2,000-token page) is already near the iGPU's f32 rate; its attention in f16 is left as the
  next step. Switches for A/B tests: `ARC_NO_QZ_FLT`, `ARC_NO_GU_FLT`, `ARC_NO_QKV_FLT`, `ARC_NO_QZAB16`.

## 2026-10-31 (evening): OCR mode

- **OCR models get their own task prompts** (`tools/server_ocr.h`). Xiaomi-OCR-0 (Qwen3.5 0.8B with an image
  encoder, converted to GGUF with llama.cpp's `convert_hf_to_gguf.py`, model + mmproj) knows a few English task
  prompts only:
  - from the web UI (a long system prompt, tools, thinking, sampling) it answered in Chinese;
  - asked in Indonesian it wrote a letter's title only.

  A model whose name says "OCR" is now asked the way it was trained:
  - its last turn with the image and the task its words name (text by default; `dokumen` / `document`, `tabel` /
    `table`, `rumus` / `formula`, `json` + fields);
  - no system prompt, tools or thinking, greedy;
  - fields named in Indonesian become the model's English keys (`tanggal` -> date, `nama toko` -> seller_name).

  Checked with a chat client's long system prompt, a tool, thinking and temperature 0.8:
  - an Indonesian letter: word for word (similarity 1.000), also with no text at all; as a document 0.995;
  - the README's receipt: `json: tanggal, total, nama toko, alamat toko, pajak` all right;
  - the repo's examples: 0.975 / 0.988 to its outputs.

  The web UI's message box shows the tasks.
- **OCR mode from the web UI** (the same evening): the web UI sends its images as saved files (`"type": "file"`),
  which became image parts only after the OCR rewrite looked for one, so its requests went through unchanged (and
  still came back in Chinese). The rewrite now runs after the files are expanded and skips their `[file: ...]`
  lines. A follow-up without an image ("now as a table") takes the conversation's latest image. Checked with
  files from a Downloads folder through the web UI's way (file part, system prompt, thinking, temperature 0.8), all
  in Indonesian words: no Chinese in any answer.
- **PDFs for OCR models**: a PDF in the last turn is rendered page by page by Windows (`tools/pdf_render.h`,
  Windows.Data.Pdf: every kind of page, as a viewer draws it, ~0.2 s a page at 150 dpi). Each page is read as an image
  and streamed under `## Page N / M` (at most 50 pages a request). Before, a PDF went in as its text layer, and
  the follow-up rule took the conversation's last image instead (the user's report came back as an earlier picture);
  a turn that brings a file now never looks back for an image. A 5-page report: first page after 12 s, all in 50 s.
- **OCR tables as Markdown**: the model writes tables in OTSL (`<fcel>cell<fcel>cell<nl>...`). The server turns
  them into Markdown tables in non-streamed answers, and the web UI does so while an answer streams. A report page's
  similarity to its PDF text layer went from 0.61 to 0.87.

## 2026-10-31 (afternoon): multi-GPU audit, uneven splits

- **Self audit** (docs/self-audit-2026-10-31.md):
  - a constructor error ended `runz --gpus` without a message (worker threads still running);
  - the cut tensors' host copies held the model a second time in RAM;
  - a failed shard left the others out of step;
  - the 27B over 4 GPUs could not load prompts (24 alpha / beta rows; padded to 16 now).
- **Any number of GPUs** the model's heads allow: counts that do not divide are split as evenly as their units allow
  (27B over 3 GPUs: 6 / 6 / 4 k-heads, 2 / 1 / 1 kv-heads). 27B over 2 / 3 / 4 shards: greedy text identical to one
  GPU.
- **The multi-GPU code moved apart:** `zero/mgpu/` and `zero/kernels/tp.cl`; the one-GPU code only calls hooks,
  and its logits stay bit-identical.

## 2026-10-31: one model over several GPUs (runz --gpus N)

- **Tensor parallel for dense Qwen3.5 / 3.6 / 3.8** (docs/multi-gpu.md):
  - `runz --gpus N` splits the DeltaNet and attention heads, the FFN columns and the output head's vocabulary over N
    GPUs, so each GPU reads 1/N of the weights per token.
  - The output projections' partial sums meet in pinned host memory (B60s on Windows have no peer access).
  - Checked on one GPU with `ARC_TP_SIM=1`: greedy text identical, KL against an f32 reference the same as one GPU
    (4B: 0.00113 / 0.00096 / 0.00109 for 1 / 2 / 4 shards).
  - Speed needs a machine with several GPUs; the server does not use it yet.
- **The runtime keeps its state per GPU** (`zero/clrt.h` `zrt::Dev`, `zrt::D()`):
  - one Level Zero context holds every GPU of the driver;
  - a thread works on the GPU it chose, GPU 0 by default;
  - one GPU is unchanged, with logits of the 4B and 27B bit-identical to before.

## 2026-10-31: speech to text without a chat model

- **`serverz -m none`** (`arc-server start -Model none`, the launcher's **Speech only** button): only the speech
  service loads (Qwen3-ASR alone, ~3.2 GB of GPU memory; `--whisper auto` adds Whisper), for transcripts through
  the web UI's Transcripts tab or `POST /v1/audio/transcriptions`. `/health`, `/props` and `/v1/models` answer with no
  model loaded (the model started last listed first, none `loaded`), and the first chat request naming a model loads
  it, context auto next to the speech models. A 2:43 voice message: 25 s.
- **The first transcript after a start no longer waits for the encoder**: Qwen3-ASR's audio encoder loaded its
  weights and kernels on its first clip (60 s of audio: encoder 4.1 s instead of 0.5); now when the server starts.
- **Web UI recordings: the MP3 bitrate is a choice** (Transcripts tab, "MP3 96 / 128 / 160 / 192 / 256 /
  320 kbps", or WAV) instead of a fixed 192. Windows' MP3 encoder takes at most 128 kbps for one track (a
  microphone): higher choices give 128 there; a meeting's two tracks get the bitrate chosen (checked: 96, 192, 320).
- **Recordings kept as M4A (AAC)**: "M4A 96 / 128 / 160 / 192 kbps" next to WAV and MP3 (`POST /v1/live`
  `keep: "m4a"`), with Windows' AAC encoder through Media Foundation as the MP3 (on the CPU: audio encoding is
  sequential and light, and the GPU has no audio unit). AAC takes 192 kbps for one track too (MP3 stops at 128);
  60 s at 96 / 128 / 192 kbps: 0.73 / 0.97 / 1.45 MB, mono and stereo, played back by the page (audio/mp4).
- **Mono or stereo recordings**: the Transcripts tab's new Mono / Stereo choice (default Mono). Stereo keeps left
  and right of the one source as it plays them (a tab's music or video; a stereo microphone, then without the
  browser's echo and noise suppression; `POST /v1/live` `channels: 2` with one track), so the MP3 gets the bitrate
  chosen; the transcript is made from its mono mix (60 s: the same 164 tokens as the mono recording). A source that
  reports one channel stays mono; the Meetings tab keeps one mono track per source.

## 2026-10-30 (night): multi-GPU groundwork

- **bin\mgpu_probe.exe** (zero/mgpu_probe.cpp, in the package): lists the GPUs and measures what moving data between
  them costs: peer access, a 20 KB transfer (a tensor-parallel sync of token generation, ~128 per 27B token) and a
  40 MB one (a prompt chunk), GPU to GPU directly and through host memory, on the compute queue and the copy engine.
  Its numbers decide how a multi-GPU arcinferzero splits the work. On this laptop (one GPU, to itself): 20 KB 5 us
  on the compute queue, 70 us on the copy engine; through host memory 11 us.
- **bench\gemm_sweep.ps1**: sweeps the prompt GEMM's settings (XMX on / off, tokens per sub-group, row groups,
  work-group height, split-K, chunk size) one at a time from the defaults with `runz --bench-pp`, then the best of
  each together, and prints which path ran (XMX, or DP4a when the XMX check failed). For B-series owners to report
  what their GPU prefers: the XMX kernel was written without an XMX GPU at hand (on a B60 the 27B's prompt runs at
  ~12 % of the card's int8 peak). Reading it for this: each DPAS sums only 32 values before the per-token unpack and
  the per-16 / per-32 scales, and the per-16 layouts fill half of every DPAS tile with zeros, so the large gain on
  XMX needs a kernel that accumulates longer runs, beyond what these settings reach.
- **runz compares its GB/s with the GPU it runs on**: it measures the GPU's read bandwidth (Engine::read_gbs, a
  256 MB block-read stream) instead of assuming this laptop's ~75 GB/s (measured here: 70 GB/s).

## 2026-10-30 (evening): faster tool-call turns on the 27B

- **Short prompts of just-in-time models in passes of 8 rows**: a chunk of a model whose weights are decoded just in
  time (the 27B) decoded every matrix first, ~2 s however few tokens it held, so every tool-call turn waited ~2 s
  before its first token. Up to 40 new tokens now go through the generation's multi-row GEMVs (~0.35 s per 8):
  a tool turn's prompt 2.3 -> 1.3-1.4 s. DFlash2's capture writes each pass at its own rows (it overwrote the first
  rows and the drafter fell back to MTP).
- **Gemma 4 12B the same up to 32 tokens** (its two-pass passes cost more; past ~32 the chunk is faster again): 16 /
  22 / 27 new tokens 1.1 / 1.2 / 1.2 -> 0.6 / 0.7 / 0.9 s, replies byte-identical. Qwen 9B (resident weights) and
  the 4B, E4B and MoE models are unaffected.

## 2026-10-30 (afternoon): a progress bar while the model loads

- **arc-server and the launcher show how far the load is**: the server writes `progress: P % <step>` lines to its
  log while it loads (src/load_progress.h): Qwen3-ASR's and the model's weights (the bytes uploaded, without the
  experts streamed from the SSD), Whisper's layers, the expert file written on a first start, the expert cache filled
  from the SSD, and the kernels' warm-up (no percentage: a busy bar). `arc-server start` draws them as a PowerShell
  progress bar with the seconds so far; the launcher has a bar under its status line and the step in the message
  line (a switch reads the log only once the new start has rewritten it, not the stopped server's lines). The
  command-line tools (runz, transcribez, asr_testz) print none.
- Self audit of today's changes, fixed: the web UI no longer follows Gemma 4 E4B when the speech service loads it for
  a transcript (the chat keeps its model); `--asr` without Whisper that cannot load Qwen3-ASR stops the server with
  the reason instead of advertising speech to text with no model behind it; the expert file's per-layer line is
  back for the command-line tools; the weights bar leaves out the tensors kept on the host (E4B's stalled at ~60 %).

## 2026-10-30 (later): Qwen3-ASR in 3.15 GiB

- **Qwen3-ASR's encoder on two int8 passes** (its blocks and projector; the convolutions stay f16): 0.037 % from
  the f32 encoder instead of 0.059 % (the int8 GEMM reproduces the mmproj's Q8_0 blocks exactly, f16 rounded them),
  34 % faster, 0.26 GiB less; the f32 text model's KL over a transcript max 0.000002, the same text. `ARC_ASR_Q2=0`:
  f16. On the way: in two-pass engines the encoder's quantization wrote its residual at the engine's offsets (the
  ops program carries them), so the encoder now uses the engine's layout there.
- **One Qwen3-ASR slot by default** (`--asr-slots N`, new `arc-server -AsrSlots N`, 1-4, kept like `-Asr`): each
  slot past the first ~0.6 GiB, faster only for clips over 4 minutes (a 14-minute file 129 s with one, 80 s with 4).
  Qwen3-ASR alone in the server: 5.37 -> 3.15 GiB; the 35B keeps 55 % of its experts cached (40 % before, 10 % with
  Whisper too).
- `asr_testz --kl-files P` and `ref_forward` `REF_EMB` for the Qwen models: the encoder's effect on the text model's
  KL.
- **The web UI shows the model the server has loaded**: a server started on another model than the one used last
  (arc-server, pi-arc, Pi) still showed the earlier one, because opening a chat took the model saved with it (the
  page reopens the last chat), and the next message then switched the server back to that model. The page now
  follows the loaded model unless a model is picked in its menu (that pick stays until the server loads another
  one), and asks the server again whenever the page is shown again.
- **Whisper large-v3 in 3.94 GiB instead of 4.39** (NPU mode 3.28): the decoder layers' cross keys / values share one
  f32 buffer before they are packed to f16 (it was one per layer); logits and transcripts byte-identical.

## 2026-10-30: Qwen3-ASR without Whisper; the terminal asks once

- **Qwen3-ASR alone**: `--asr auto` (or a GGUF) without `--whisper` (`arc-server start -Asr auto`) starts the speech
  service without Whisper: 5.37 GiB of GPU memory with its 4 parts at a time instead of 9.76 with Whisper, so the 35B
  kept 40 % of its experts cached instead of 10 %. Transcription requests, the Transcripts and Meetings tabs and chat
  audio go to Qwen3-ASR (a 2:43 voice note in 29 s, SRT included). What needs Whisper says so: translations and a
  request naming Whisper get 400; a live recording keeps recording and gets its text from the pass after Stop (none
  while recording; the web UI notes it). The web UI hides and disables "Model: Whisper" then (`/props` "whisper":
  {"whisper": false}). arc-server keeps `-Asr` on a restart with or without `-Whisper`.
- **The web UI's terminal asks once per session**: Settings > Terminal is now **Ask once per terminal session** (the
  default: the first command of a session waits for Run), **Ask before every command** or **Model never**. The old
  default asked before every command, and "Run without asking" in fact asked once: both saved choices become the
  first. The calls of one answer that run at once wait for the first one's Run instead of each asking (three
  `run_command` calls in one answer: one Run, all three ran; the next answer's command ran without asking).

## 2026-10-30: Qwen's reasoning with a presence penalty

- **Qwen models reason with presence_penalty 1.5** (Qwen's recommendation for thinking) when the request sets none:
  the Qwen3.6 35B, asked in the web UI to turn a sprite sheet into a GIF, circled its plan ("Let's run.", "Wait, ...")
  for 7,000 tokens without closing `</think>`, so its `run_command` call never came (17 minutes with Whisper and
  Qwen3-ASR loaded beside it). `</think>` was never held back: at those points it was the most likely token (~50 %),
  and temperature 1.0 drew another. The penalty applies to the reasoning only; the answer and its tool calls keep
  the request's value (0 by default), so code is not penalized for reusing its tokens. A request's own
  `presence_penalty` applies to both, as before. Gemma 4 unchanged.

## 2026-10-29 (evening): a ready-to-use package for people who never open a terminal

- **Downloads in a Windows PowerShell started from PowerShell 7** (GitHub issue #3: "The term 'Get-FileHash' is not
  recognized" at the SHA256 check): the hash is computed with .NET, and setup.cmd, arc-launcher.cmd and the pi-arc /
  arc-server commands clear the inherited PSModulePath, so Windows PowerShell loads its own modules.
- **setup (the installer from the sources)**: a model the server already finds outside the Hugging Face cache (a
  package in `.arcinferzero\zero\models`, a `model-dirs.txt` folder) counts as there (the packaged 35B was offered for
  download again); `setup.cmd` ends with setup's exit code (it said 0 after a failure) and, double-clicked, keeps its
  window open at the end; the last lines point to `arc-launcher.cmd`.
- **Precise mode as an option**: `arc-server start -Precise` / `-NoPrecise`, `pi-arc --precise`, the launcher's
  "Accuracy" box (Flash Next only) and the server's `--precise` (the same as `ARC_FN_PRECISE=1`, which works as
  before); kept on a restart and a model switch like `-Npu`, reported by `arc-server status` and in the server log.
  `arc-server restart` without `-Model` now restarts the running model (it kept the server without restarting it).
- **Flash Next starts with images through arc-server, the launcher and pi-arc**: the model list did not look for a
  projector next to a `qwen4exp` model, so it listed Flash Next without images and arc-server passed --no-mmproj.
  Now it lists `qwen3.8-flash-next-iq4_xs` (images, the default) and `...-std` (none).
- **The launcher sets everything up**: unpack the zip, double-click `arc-launcher.cmd`. The first time, a window
  offers a model in plain words (the one that suits the laptop's RAM ticked: 4B on 16 GB, the 35B on 32 GB), speech
  to text as an add-on and a desktop shortcut; "Download and start" downloads it with a progress bar, starts it and
  opens the web UI. "Get models" adds more later; "Open the web UI when started" opens it after every start. The
  package's files are unblocked once (a zip from the internet marks them), and a missing Intel driver is named with
  Intel's download page (scripts\launcher-firstrun.ps1).
- **No compiler, no Python, no Visual C++ Redistributable**: `scripts\make-package.ps1` makes
  `dist\arcinferzero-<version>-win64.zip` (6 MB: every tracked file, the built exes, `bin\PREBUILT.txt`); setup
  keeps the shipped exes (`setup -Rebuild` builds them). The exes are built with `/MT` (the C++ runtime inside) and
  classic `/openmp`, whose `vcomp140.dll` may be shipped (build.ps1 copies it into bin); `/openmp:llvm`'s
  libomp140 may not. Logits bit-identical to the old build, speeds the same (4B: prompt 840-894 against 857-876 tok/s,
  generation 18.6-18.7 against 18.0-18.4).
- **Model downloads without Python**: `scripts\hf-get.ps1` (curl.exe, part of Windows: resumed after a cut, each
  file's SHA256 checked, the Hugging Face cache layout the server reads; HF_TOKEN for gated repositories) and
  `scripts\get-models.ps1` over one catalog for setup and the launcher (`scripts\model-catalog.ps1`). The 4B, 9B
  and 27B come with their image projectors now; `35b` is Unsloth's UD-IQ4_XS (MTP, images, no conversion) and
  `35b-gsq` the converted 2-bit file (the one step that still needs Python).


## 2026-10-29: the data folder is %USERPROFILE%\.arcinferzero; Qwen3-ASR keeps the language; Flash Next images

- The data folder (kernel cache, model packages and expert files, caches, logs, settings, chats, transcripts,
  recordings) is now `%USERPROFILE%\.arcinferzero`, a dot folder like the other tools' folders in the user's profile
  (`.cache`, `.pi`, `.vscode`). The first exe or script that finds only the old `%USERPROFILE%\arcinferzero` (or an
  older `%LOCALAPPDATA%` one) moves it: a rename on the same drive, instant, nothing is copied. The paths in
  `last-model.txt`, `launcher.json`, `server.json` and `zero\ctx-auto.txt` follow it, in any case (the context
  cache's keys are lower case; until now that file was not rewritten, so an earlier move left its entries behind and
  the contexts were computed again). `ARC_DATA_DIR` still overrides the place.
- The help's file lists line up again after the longer folder name.
- **Option mistakes say what is expected** (serverz, arc-server, pi-arc): a value missing (`--whisper` at the end, or
  followed by the next option), a file where a folder belongs or the other way round, a path with a stray quote (a
  quoted path ending in a backslash), a .gguf that is not one, an unknown option (with the closest one: `--wisper`:
  did you mean `--whisper`?; `-whisper` to serverz: it takes two dashes), each with the kind of value it takes.
  arc-server no longer ignores an option it does not have (`-Whispr on` started the server without speech), checks
  `-Whisper` / `-Asr` paths and drops a path's last backslash; pi-arc passes `--whisper`, `--asr`,
  `--whisper-device` and `--whisper-max-minutes` to arc-server (they went to Pi). The helps of both have WRITING
  OPTIONS (dashes, on / off, paths, what each path is) and WHEN IT FAILS (each message and what to do).
- **`--whisper on`** was taken for a folder named "on" and stopped the server with "cannot open model.bin". on / yes / true / 1
  now mean auto (off / no / false / 0: off), for `--whisper` and `--asr` in serverz and in arc-server, and a folder
  without a model.bin is named in the message. arc-server's help says that options take one dash or two (`-Whisper`,
  `--whisper`).
- **arc-server start without -Model and no console** (a script, a scheduled task, a tool with its input
  redirected, `-NonInteractive`): the model menu asked again on every empty answer, forever, at full CPU. Now a
  running server is kept, else the model used last starts (as Enter and pi-arc do), else it stops with a message.
- **Web UI on a phone**: tapping a chat in the list did not open it: the row's delete button appeared on hover, and a
  touch screen (iOS) takes the first tap that shows something as the hover alone. Touch screens now show the delete
  button (and a message's menu button) all the time; with a mouse they appear on hover as before.
- **Web UI lighter on the browser**: the transcript player's word highlight runs a frame loop only while the media
  plays (it ran 60 times a second all the time, so the page never went idle); a streaming answer is rendered again
  only when its text changed, at a gap that grows with the render's cost (8x its time, at least 120 ms, so a very
  long answer no longer takes the browser's time quadratically); the transcript list's rows are rewritten only
  when what they show changed.
- **Image prompts in one pass** (Qwen images on models without an MTP block or DFlash2 drafter, so Flash Next):
  the text and the image rows go through the layers together instead of a pass per piece, so the streamed experts
  are read once: prompt time -8 to -24 % (290-798 tokens with a picture), the same answers. `ARC_MEDIA_PASSES=1`:
  the old way. Flash Next's image encoder stays f16 (int8 two passes would be 26-28 % faster at KL up to 0.0098).
- **Flash Next reads images right**: an image's rows went into the model as single rows of its width, while Flash
  Next keeps every row as 4 hyper-connection streams, so four image rows shared one row and the PLE n-gram block read
  the previous text's rows. Each row now goes in as its 4 streams with the n-gram rows of `<|image_pad|>` (the model's
  `ple.image_token_id`). A test picture's "PROFIL RISIKO 2026", read as "PFILIKO 2013" before, is now read right.
  Its image projector: `mmproj-Qwen3.8-Flash-Next-f16.gguf` from bartowski/Qwen3.8-Flash-Next-GGUF, next to the
  model (or its package).
- **Qwen3-ASR keeps to the transcript's language**: the request's language (a code, or the first of a list such as
  `id,en`) is now forced (`language Indonesian<asr_text>`), and the Web UI's default is Indonesian. Detection named
  most parts of a 26-min Indonesian meeting Malay, and one part drifted into Malay words; forced Indonesian kept every
  English term the detected text had. A glossary (the Transcripts tab's field) spells the jargon as given and gives
  the punctuation back (docs/qwen3-asr.md).
- **Qwen3-ASR BF16** (`Qwen3-ASR-1.7B-bf16.gguf`) loads: the stacked Q / K / V and gate / up matrices refused BF16 /
  F16 / F32 matrices; they are now requantized to Q8_0 row by row, as a single matrix already was. The transcript is
  word for word the one of the Q8_0 file (the engine holds both as Q8_0), the load takes 17.6 s instead of 5.4 s, so
  the BF16 file brings nothing over Q8_0.

## 2026-10-28: the launcher, setup and the docs brought up to date

- **arc-launcher**: every arc-server option now has its field: speech to text (Speech, Qwen3-ASR, Whisper's encoder,
  the longest clip), NPU, conversations at once, images / audio, no MTP, no streaming, earlier turns' reasoning;
  Record / Stop recording buttons for meetings (when `bin\arc_recorder.exe` is there).
- **setup**: `-Models whisper asr` downloads the speech models (Whisper large-v3, Qwen3-ASR 1.7B with its projector).
- **Transcripts tab**: Accurate (beam 5) / Fast (greedy) shows only for Whisper: Qwen3-ASR and Gemma 4 E4B always
  decode greedily.
- **Docs**: what was written two or three times (setup, Pi, the launcher, troubleshooting, the web UI, NPU, speech)
  now lives in one place with links from the others; out-of-date statements corrected (chats are kept by the server,
  the speech models, files copied between chats); the finished Gemma two-pass plan moved to docs/archive/.

## 2026-10-28: an external audit checked and fixed

A further static audit (23 findings) was checked finding by finding in the code; all held and are fixed:

- **Model and file input checked**: a Whisper model whose tokenizer or alignment heads point outside the model is
  refused at load (it could write past a buffer); a PDF's stream length past the file no longer overflows; JSON
  with a lone surrogate gives U+FFFD, raw control characters (other than tab / newline) are refused; numbers from a
  request are clamped before they are converted (slots, top_k, max_tokens, offsets, live recording rates).
- **Files**: uploads are written to a temporary file and moved into place (a crash left a cut file under the full
  file's id); a file edited to the same size gets a new id (its time is kept); a file reused for an upload is
  compared byte for byte first; an extension longer than 16 characters no longer escapes the name limit.
- **Terminal**: a command never inherits the server's other handles; its output reader cannot end the server.
- **API**: `seed: 0` is a seed (it was taken as none); `top_k: 0` means no top-k; the last streamed token's
  logprobs are sent; web_fetch keeps one deadline over its redirects; `http://[::1]:port` pages are recognised;
  a chunked body with a broken chunk end gets 400; saved conversations with positions outside the context are
  not loaded.

## 2026-10-28: an audit of every source and document

Six reviews (server, file tools, speech, web UI, the GPU engine's host code, scripts and docs); what they found is
fixed (docs/self-audit-2026-10-28.md, "All sources"):

- **Other local pages are kept out**: a page of another server on this computer (another port: a dev server, a
  folder served by Python) could call the terminal tool, the slots, chats, files and transcripts. It now reaches
  only the model endpoints (chat completions, the audio ones, /tokenize); the web UI, Pi and command-line clients
  work as before. Text inside a fetched page, a file or your message that looks like the model's control tokens is
  read as text, no longer as a turn of the conversation.
- **PDFs that hung the server**: a broken font map looped forever, and some files took hours to parse; reading a
  PDF now has a work limit and keeps what it read with a note. Very long paragraphs, a huge word in a written PDF
  and long CSV fields no longer slow to a crawl.
- **Qwen3-ASR keeps the end of long recordings** (parts of 4 minutes, with room for their text; 6-minute parts lost
  their last minute), lets voice messages in between a queued file's parts, falls back to Whisper when it cannot
  load, and keeps the text before a part that failed. Two-track meetings come out in the order they were said.
- **Web UI**: a double click on Talk or the microphone no longer opens it twice (an echo and a microphone that
  stayed on); Compact, Stop, background chats in Talk and a chat's model after switching fixed.
- **A file attached in another chat is copied there**, not linked: a command run in one chat no longer changes the
  other chat's copy.
- `arc-server stop -Port N` stops only that port's server; `setup` downloads E4B's projector (images, audio); the
  launcher offers 1-7 drafts and chunks up to 8192.

## 2026-10-28: Gemma 4 E4B audio encoder checked against f32

- **E4B's GPU conformer matches an f32 reference** (new `tools/gemma4a_ref.cpp`, written from llama.cpp's
  `models/gemma4a.cpp` and `mtmd_audio_preprocessor_gemma4a`: log-mel in double, the two convolutions, 12 conformer
  blocks with every clamp, f32 activations, the mmproj's BF16 weights as f32). Rows: cosine 1.000000, relative error
  max 0.004 % (the 49.8-s test clip, 1,246 tokens; rec1 part_00 / part_03, 722 / 612 tokens). Rounding the weights
  to f16 as the GPU stores them changes nothing measurable. The model's KL, 48 forced reply tokens of the test clip:
  arcinferzero against the full f32 path (`ref_forward` REF_EMB on the reference rows) mean 0.00018, max 0.0054,
  top-1 48 / 48; the encoder alone (the GPU model on GPU rows vs on f32 rows) 0.00019 / 0.0047 (test clip), 0.00058
  / 0.0025 (part_00), 0.00068 / 0.0038 (part_03). Nothing to fix; E4B's noisy-clip mistakes are the model's.
- `vision_testz`: `ARC_AUDIO_EMB=file` runs the model on audio rows from a file (as `ARC_VIS_EMB` for images).

## 2026-10-28: Qwen3-ASR's attention with f16 K

- **f16 K rows in Qwen3's float attention** (Gemma 4 keeps f32): attention -10 %, generation +4 %, the two
  recordings' text 2-3 % sooner, the KV cache a third smaller (server -0.32 GiB); KL < 0.00001, the transcripts
  identical, Gemma 4 E4B / 12B and Qwen3.5 4B bit-identical. `ARC_Q3_KF32=1`: f32 K.

## 2026-10-28: Qwen3-ASR GEMV / GEMM; the speech code in its own files

- **Qwen3-ASR's q / k / v and gate / up each one matrix** (their Q8_0 rows stacked as they are): one token at 2048
  of context 23.8 -> 25.1 tok/s, the 2:34 recording's text 2 % sooner; logits bit-identical. Measured and left: rows
  per sub-group (within 1 %), the prompt GEMMs (11 % of a transcription, ~half the DP4a peak, shared by every
  model); the GEMVs run at 58-70 GB/s of ~75. The larger remaining parts of a token are the float attention (21 %:
  f32 K rows) and the 152K-word output head (12 %).
- **Speech code out of tools/server.cpp**: tools/server_speech.h (starting Whisper / Qwen3-ASR, Gemma 4 E4B for
  transcripts, `/v1/audio/*`), tools/server_whisper_asr.h (Qwen3-ASR / E4B inside the speech service); the Qwen3-ASR
  encoder's kernels in zero/kernels/asr.cl instead of ops.cl. Behaviour unchanged (every route, the queue, the
  encoder's error against f32, the transcript checked).

## 2026-10-28: Qwen3-ASR the default speech model; Gemma 4 E4B and Whisper large-v3 the other choices

- **Transcript models: Qwen3-ASR (default), Gemma 4 E4B, Whisper large-v3** (the user's choice after comparing two
  recordings, [docs/qwen3-asr.md](docs/qwen3-asr.md)): `--whisper auto` loads large-v3 (turbo only without it) and
  Qwen3-ASR with it (`--asr auto` is the default); the Transcripts tab picks the model per file, changeable any
  time; `/v1/audio/transcriptions` without a model (or OpenAI's `whisper-1`) and the chat's voice messages / audio
  go to Qwen3-ASR; `gemma4-e4b` transcribes through the chat model in 2-minute parts; Gemma 4 12B is refused for
  transcription (it garbled a clear recording and summarized a noisy one). Live text while speaking stays Whisper's.
- **Fixed**: a transcription request naming an audio chat model other than the loaded one sent its clip to the
  speech service instead of that model (now `"speech": "model"` in its chat request).

- **Qwen3-ASR 1.7B** ([docs/qwen3-asr.md](docs/qwen3-asr.md)): `serverz --whisper auto --asr auto`, then
  `/v1/audio/transcriptions` with `model=qwen3-asr` or "Model: Qwen3-ASR" in the Transcripts tab (a live
  recording's pass after Stop; its text while spoken stays Whisper's). On the user's 2:34 recording of noisy mixed
  Indonesian and English: every utterance, English kept, punctuation, 3 invented words over the last 40 s of
  background sound (Whisper turbo lost two sentences and wrote Japanese there, large-v3 Thai, Gemma 4 E4B a
  paragraph); 23-25 s for the 2:34. No timestamps (one segment per part of up to 6 minutes); the model calls this
  Indonesian "Malay" (reported as `id` when the request's languages have `id`).
- **Qwen3 dense on the engine** (GGUF arch `qwen3` / `qwen3vl`): float attention and two int8 passes, KL < 0.00001
  against the f32 reference; the int8 attention of the Qwen3.5 path gave 0.236 on it. `tools/ref_forward` takes
  these models; `ARC_Q3_Q2=0`: one pass (KL 0.0064 / 0.0093, prompt +50 %).
- **The qwen3a audio encoder on the GPU** (zero/audio_qwen3a.h; f32 CPU reference tools/ref_qwen3a.cpp: 0.08 %);
  zero/asr_testz.cpp runs and checks it from the command line.
- **1.37 GiB less GPU memory for Qwen3-ASR**: its weights' GEMM form decoded just in time per 512-token chunk
  instead of kept (3.72 GiB with the encoder; the server with Whisper 5.31 instead of 6.68). The same transcript and
  KL, the 2:34 recording 23.2 s either way. The server logs each Qwen3-ASR transcription's times.

## 2026-10-28: a live recording's language preferred, not forced; recordings kept as WAV; a cap for audio to a chat model

- **English in an Indonesian live recording stays English** (src/whisper.h `prefer_language`, tools/server_whisper.h
  `live_lock`): the language a recording locked to was forced on every utterance, and Whisper forced to one language
  translates the others: "How come you translate my words to Indonesian?" came out in Indonesian. It is preferred
  now: an utterance detected in another language with less than 0.7 is decoded in it (noise, short words), one
  clearly in another keeps its own. Checked with the user's 2:34 recording through the live API: its English
  utterances in English in the draft.
- **Recordings kept as WAV** (Transcripts tab: "Keep recordings as WAV / MP3", WAV by default; `mp3_kbps: 0`):
  lossless for a later pass by another model (~5.5 MB a minute a track; MP3 192 kbps ~1.4 MB). Checked: the
  recording's ext stays wav, its header 153.0 s, ranges read back whole.
- **Audio to a chat model** (`/v1/audio/transcriptions` with a Gemma model): at most 8 tokens a second of audio
  (+64) and repeat_penalty 1.1 unless given: greedy, Gemma 4 E4B fell into a loop on a 29-s clip and wrote 16,687
  tokens in 489 s. Compared on that recording (mixed Indonesian and English, a noisy microphone): Whisper turbo 11
  s, large-v3 40 s (no better: repeats, Thai over the closing silence), Gemma 4 E4B 26 s (the most readable, English
  kept, but a whole made-up paragraph over a nearly silent piece), Gemma 4 12B: its audio does not reach the model
  ("the audio is not provided"), to be looked into.

## 2026-10-28: the model's tools audited; create_document is create_file

- **create_file** replaces create_document (it writes any text file now, not only documents): the tool, its texts,
  `/v1/tools/create_file` and the minutes' DOCX / PDF. The old name is gone, from the server too (one tool, one
  name); older chats still show their create_document cards and files.
- **search_chats** replaces list_chats and search_chats (the same job, two tools in every prompt): no query lists
  the other chats newest first, a query finds their exchanges (BM25); `limit` for both. `/v1/tools/list_chats` is
  gone. The six file tools are five.
- **Talk mode**: every tool runs in the background there, but only the web tools' calls were explained, and only
  with Web on: with Files alone a model did not know its read_file results come later, and could say a file was
  written before create_file ran. The text now covers every tool whenever tools are on; a result's label names its
  file ("[Results of #3: read_file laporan.pdf]", before "read_file " alone).
- **The 8-round limit**: calls in the 8th round were dropped without a word, the answer often empty. Now they get
  a "not run" result and their card says so, and the model answers once more without tools from what it has.
- **read_file of a file the model wrote** returns its source within the model's read budget, in parts by offset
  (a 60 KB page overflowed a small context). **web_fetch** keeps to the same budget (12,000 characters a fetch
  whatever the context before).
- **search_file** with nothing to search (an image or audio file, a chat without documents) says so, instead of
  "no passage has these words: try other words", which sent the model off retrying.
- create_file: an empty filename takes the title (it made `file.docx`); md with a title and content that starts
  with its own `# ` heading no longer has the heading twice.
- Earlier exchanges' long call arguments (a file's whole content, a long script) are shortened in what is sent, as
  long results already were; search_chats results too. The card labels: "PDF" / ".html" formats, search_file
  "searching…", read_file without file_id.

## 2026-10-28: a pipe inside a table cell

- **`\|` and a `|` inside a code span stay in their table cell** (webui/index.html `mdCells`, tools/doc_writer.h
  `cells`): "`` `ls | sort` ``" or "a \| b" split the cell in two and moved the row's later cells one column right,
  in the chat and in the docx / pdf / rtf / xlsx files create_document writes. A row with an odd number of backticks
  has no code spans (one would take the rest of the row). Checked: the chat's table in the browser; a docx and an
  xlsx read back cell by cell.

## 2026-10-28: create_document writes any text file

- **The model can save HTML, SVG, code and other text files** (tools/server.cpp `create_document`, webui/index.html
  `FILE_TOOLS`): before, the format had to be docx, pdf, doc, rtf, md or xlsx, so a page the model wrote stayed a code
  block in its answer (Open / Download only) and never became a saved file. Now every other text extension (html,
  svg, css, js, py, json, csv, txt, xml...) is saved exactly as written; no format: the file name's extension.
  Binary formats (images, audio, video, pptx, zip, exe...) are refused with a note. The tool's text says a code
  block is not a file. Source and markup files are served as text/plain with nosniff (never run as this origin);
  an .html / .svg card opens sandboxed (`openPage`).

## 2026-10-28: the prompt cache kept with the terminal; terminal_panel; HTML pages open sandboxed

- **Opening or closing the terminal no longer recomputes the whole chat** (webui/index.html `TERM_SYSTEM`): the
  terminal's system text changed with its state (open / closed, the shell note added once it opened), and the
  system text comes before the tools in the prompt, so each change made the server compute the tools and the whole
  conversation again (the log: "cached 0", 20 s for 2,400 tokens on the 27B instead of 2.7 s). It is one text now;
  the shell's version goes in the session's first result. Checked: the system text the same open and closed.
- **terminal_panel** (open / hide / exit) for the model: asked only to open the terminal, a model made up a command
  to open it with (Get-Location; hostname; python --version) that waited for Run. Checked with the 27B: "open
  terminal" and "buka terminal dong" -> open, "Python versi berapa" -> run_command, "venv vs conda" -> no tool. The
  power button is called Exit now (it was Close, and the model took "tutup" for exit).
- The system text names the server (a model's thinking read "arcinferzero" in its paths as "Arc Infra Zero").
- **HTML and SVG open in a new tab, sandboxed** (`openPage`): a code block's Open (next to Copy and Download) and a
  saved .html / .svg chip. An iframe sandboxed without allow-same-origin and a CSP of https only: checked from inside
  the page, its origin is null, fetch to /props, POST to run_command (also no-cors), an <img> of 127.0.0.1, the web
  UI's localStorage and window are all blocked; its scripts run, an https image loads. The server still sends .html
  as text/plain (a blob: URL or text/html would have run as the web UI's origin, with its API).

## 2026-10-28: the model opens the chat's terminal itself; shorter tool texts

- **The model opens a closed terminal itself** (webui/index.html `runTermTool`, `termOffered`): before, `run_command`
  was there only while the user had opened the chat's terminal, so a model that had to make a `.venv` could not.
  Now it is offered in every chat unless Settings > Terminal is "Model never"; a call in a closed terminal waits for
  Run / Don't run, and the terminal opens once allowed. The first command of every terminal session asks, with
  "Run without asking" too (like a coding agent's approval), so nothing runs on the computer unasked.
- **The tools' texts are shorter, each rule and parameter kept**: what the system text and a tool's description both
  said is said once, the wording is tighter. Measured with the server's tokenizer: all tools 2,320 -> 1,884 tokens
  (-19 %), Files alone with the time 1,732 -> 1,421. The rest is mostly the parameters' JSON (create_document: 20).

## 2026-10-28: Whisper over silence, a live recording's language, replay after the MP3, the Transcripts tab

- **No more text over silence and noise** (src/whisper.h `drop_unvoiced`): a live recording in Indonesian came out
  "Продолжение следует...", "Спасибо.", "Obrigada.", "MBC 뉴스", "Thank you." in its quiet stretches. large-v3-turbo
  writes these with a no-speech probability near 0 (the f32 reference too), so the no-speech check never skipped
  them. Segments with almost no voice under them are left out now, Whisper's stock credit lines and thanks in
  another language when short; a spoken "terima kasih" stays. 12 s of silence: no segment (before: one, Russian with
  auto, "Terima kasih." with id). docs/whisper-native-status.md; tests/test_audio.cpp.
- **A live recording with language auto keeps one language** (tools/server_whisper.h `live_lock`): each utterance
  was detected alone, and quiet ones came out Russian, Spanish, Portuguese; once two clear utterances are in one
  language, the rest is decoded in it ("id,en" for mixed speech is left as it is).
- **Replay stopped mid-way after a recording ended** (~0:55 of 2 minutes): once the recording was kept as MP3, the
  WAV was deleted and the same media URL gave the player, reading the WAV in ranges, the MP3's bytes. The page asks
  for the file by its type (`/media?f=wav`), the server keeps the WAV 30 minutes for it, and the player takes the MP3
  when it is not playing, at the same time.
- Stop in the Live panel now hides the header's Stop at once (it stayed while the last audio was sent, the server
  still saying "live"); the glossary box has 3 lines and grows with its text.

## 2026-10-28: `arc-server restart` keeps -Npu and -Whisper

- `arc-server restart` (e.g. `restart -Model 27b -Whisper auto`) kept the slots but turned the NPU and Whisper off
  unless they were given again: the 27B lost `--npu on` when Whisper was added. Both are now kept like the slots;
  `-Npu off` / `-Whisper off` turn them off, a start after `stop` still begins with both off (scripts/arc-server.ps1).
- A kept `-WhisperDevice npu` read as "npu|think" (the state's options end in "|think N"), so a switch to another
  model moved Whisper's encoder back to the iGPU; the option is now read up to the "|".

## 2026-10-28: Transcripts and Meetings in the web UI

- **A self audit of all of it, and its fixes** (docs/self-audit-2026-10-28.md):
  among them a 32-byte MP4 that hung the server, an open in the Transcripts tab that was slow or failed (Delete
  then deleted another transcript), recordings past 4 GB that lost their end, a recorder killed or a power cut
  (the recording is now picked up at the server's next start), a headset plugged in mid-meeting (now followed),
  a live recording whose page closed (stopped and transcribed when the page has sent nothing for 5 minutes), subtitle cues of
  two speakers that ended before they started. Recordings up to 6 hours are transcribed (180 minutes before). A
  3-hour unattended recording passed, and showed that recordings' WAV header overwrote their first samples (fixed).
- **A chat reads your other chats and recordings**: type `@` to attach an earlier chat or a recording / meeting
  next to the files, or just ask ("what budget did we settle on for Bali?"): the model searches your other chats
  (list_chats / search_chats) and reads the part it needs. Files now tell the model an image's size and a
  recording's length.
- **Meetings recorded apart from the browser**: `arc-server record -App Zoom.exe` records your microphone and
  the Zoom (or Teams, or any app's) sound as two tracks until `arc-server record-stop`; it goes on if the server
  stops, and the Meetings tab transcribes it as Me / Others when it ends.
- **Every model hears**: an audio file or voice note attached in a chat is written by Whisper, so Qwen and the
  others answer about it (a 10-minute voice note: 39 s the first time, 4 s for each next question). Settings >
  Voice > **Speech** chooses, for Gemma 4 E4B / 12B, whether Whisper writes it or the model hears it itself.
- **Transcripts tab**: drop audio or video files; each is transcribed in the queue with its progress; the
  transcript plays with its media, the word being said lit; click a word to play from it, double-click a line to
  correct it, find and replace a term everywhere, and export SRT, VTT, YouTube, ASS, TTML, text, Markdown, CSV,
  Remotion or JSON.
- **Live**: record the microphone or a tab's / the screen's sound and read the text about 2 s behind; when you
  stop, the whole recording is transcribed again accurately and kept as MP3 (192 kbps).
- **Meetings tab**: "Start a meeting" records your microphone as "Me" and the meeting (a browser tab, or the
  screen's sound) as "Others"; afterwards "Summarize" (the loaded chat model: summary, decisions, tasks, open
  questions with their minute, in the meeting's language) and the minutes as DOCX or PDF.

## 2026-10-28: Whisper takes video files and keeps transcripts

- **Video and voice notes**: the audio of MP4, MOV, MKV, WebM, AVI and WMV files, and Ogg Opus voice notes
  (WhatsApp, Telegram), is transcribed; the times follow the video even when its audio starts late. An MKV with
  16-kHz AAC used to come out as garbage. Long files are read as they go instead of into memory first.
- **Saved transcripts** on the server (`/v1/transcripts`, for the Transcript tab): upload files of any size, a queue
  with progress, cancel, delete, export in every format, edits saved; a server restart continues the queue.
- **Subtitles**: no line longer than 42 characters any more (the second line could be), and two lines evened out;
  WebVTT word timing as the standard asks. Checked in Remotion's caption library and Chrome's subtitle parser.

## 2026-10-28: Whisper for mixed languages and jargon

- **Indonesian and English in one recording**: `--lang id,en` (server `language=id,en`) checks each utterance's
  language and transcribes it in that language, instead of translating the other language's sentences or leaving
  them out. On a test file alternating Indonesian speech and English sentences: 18.5 % / 6.9 % of the words wrong
  (was 45.7 % / 43.5 %; faster-whisper 61.6 % / 19.1 %). About 3x slower than one language (14 minutes in 72 s).
- **A glossary**: `--terms "Qwen, GGUF, Level Zero, ..."` (server `terms`) before every window: the 14-minute
  channel recording's hard terms 14 -> 21 of 24. Tip: the terms inside a casual sentence keep the casual spelling.
- **The previous text is no longer the next window's prompt by default** (`--previous-text` turns it on): with it
  Whisper dropped whole windows (one became "Terima kasih.") and carried errors over.

## 2026-10-28: Whisper faster

- **A 14-minute recording transcribed in 25 s** (greedy, 33.8x realtime; 30.8 s before) and 32 s with beam 5
  (38.2 s): 2.27x OpenVINO's speed on the same iGPU. The decoder reads its weights through the engine's GEMVs, small
  kernels are fused, the cross-attention computes only the rows a pass has, and the word timestamps' host work runs
  on every core. Same accuracy (decoder logits KL 0.0004 against the f32 reference). Whisper takes 0.16 GiB more
  GPU memory (1.55 GiB).

## 2026-10-27: failure paths cleaned up (a static audit by DeepSeek, each finding checked)

- **A model or Whisper that fails to load frees what it already put on the GPU**: a constructor that throws runs
  no destructor, so a failed model switch in the server kept the half-loaded engine's buffers, kernels and programs
  until the process ended (Engine, WhisperEngine); Whisper's `model.bin` is closed when it is malformed.
- **No more process abort from a background save**: the threads writing saved conversations and system-prompt
  states are joined by their owner however it lets go (a `std::thread` still joinable when destroyed ends the process).
- **Request bodies: 1 GiB for all connections at once** (64 connections x 256 MiB could ask for 16 GiB); past it,
  503. The per-request limit stays 256 MiB.
- **Gemma 4 image and audio projectors of another model size are refused** at load, as the Qwen one already was
  (their embeddings would have been read at the wrong width).
- GGUF tensors must hold whole blocks (also the virtual expert tensors, whose unknown type divided by zero); the
  base64 table is built thread-safely; WIC and Media Foundation objects, the terminal tool's pipe / job / process
  and a compiled program are released when an allocation throws; the expert cache's saved state is written whole
  or not at all, never from a throwing destructor; NPU memory import and `OpenCL.dll` cleaned up on failure.
- Checked and not changed: the encoders' GPU buffers when a projector is refused (they load lazily: nothing is
  allocated yet); tokenizing before the context check (memory now bounded by the body budget).
- **Web UI** (DeepSeek's second audit, each finding tried in the browser):
  - Talk while every slot was busy could delete an older message and everything after it (the next utterance
    "joined" a message that was not its own); background web results could overwrite an older message's bubble.
    Both now act only on a message they really posted, and the results wait until a slot is free.
  - Stopping Talk clears its utterance state; something said just before stopping lands in the message box instead
    of being sent.
  - Opening chat A and then chat B quickly could show A (its slower load won); a file upload going on while you
    switch chats stays in the chat it was dropped on.
  - The microphone is released when the browser cannot build its audio graph; closing the terminal ends the command
    still running; deleting an answer not in the history no longer throws; voice conversion errors are shown; pages
    in browsers without speech output keep working.
- **DeepSeek's re-audit of the fixes above** (each finding checked):
  - A model or Whisper failing before the GPU runtime existed (no GPU / driver) gives its error again instead of
    crashing: the cleanup added above waited on a command list that was not there yet.
  - The DFlash2 drafter's file is closed when the model is unloaded, and a damaged one is refused (header length,
    tensor ranges, shapes, codebook sizes checked against the file and the model).
  - Saved-conversation and system-prompt files are closed when loading or saving throws; Whisper decodes an upload
    in its turn (four waiting 3-hour uploads were decoded at once, ~2 GB each); requests with both
    `Transfer-Encoding` and `Content-Length`, or two different lengths, get 400 (request smuggling behind a proxy).
  - Web UI: Compact by hand no longer writes its summary into another chat opened meanwhile (on screen and on
    disk); deleting a file that is attached to the message being written takes it off the message; Talk stopped
    and started again does not send what was said before; a voice message is not sent into a chat opened while it
    was written down, and its file stays in its own chat.
  - Smaller: `OpenCL.dll` let go on every failed start; a model folder that hangs is checked by one thread, not
    one more per model list; the terminal's allocations before its handles; JSON mode's limit on leading
    whitespace; the sampler refuses empty logits.
  - Not changed: tokenizing before the context check (as above).
- **Third round** (each finding checked):
  - A prompt longer than the context can possibly hold (more than context x the longest token's bytes) is refused
    before tokenizing: 30 MB in 0.8 s, with the usual context-overflow error ("at least N tokens"); every prompt that
    might fit is tokenized and checked exactly as before.
  - `/v1/completions` with `n` > 1 returns n completions (the API adapters skipped the n > 1 handling: one came back).
  - Closing the terminal stops the model's running command too (the answer goes on, told the terminal was closed).
  - Web UI: Talk stopped and started again leaves no clip of the old session attached (without Whisper); a file the
    server could not delete stays attached and the failure is shown.
  - Smaller: a half-written cache file is removed when saving throws; DFlash2 dimensions past INT_MAX refused; COM
    released when a server thread that decoded an image ends.
  - Not changed: background web results are not capped (they pile up only while you never pause; capping them
    would drop results the model was promised).
- **Fourth round** (each finding checked): a model's terminal command that is waiting for Run is cancelled when
  the terminal is closed (Run no longer starts it in a reset session), and one whose answer was stopped just
  before it began does not run or ask; a half-written `chat.json.tmp` is removed when saving fails; a model folder
  check that cannot get a thread skips the folder instead of failing the model list. Not changed: re-checking a
  folder once its hanging check has answered (its state may have changed: a drive plugged back in).

## 2026-10-27: web UI audit: every function tried, security and robustness fixes

- **Tried with Qwen3.5 4B (vision, Whisper) in the web UI**, each passing:
  - a voice message through Whisper; DOCX, XLSX (two sheets) and PPTX attachments (speaker notes, the hidden slide);
  - a scanned PDF transcribed by the vision encoder; an XLSX the model wrote, opened in Excel (2 sheets, numbers as numbers);
  - the terminal panel (folder and environment carried, PowerShell variables not, as designed), the model's commands
    with Run / Don't run, and no terminal tool for the model while the panel is closed;
  - web search, the Files panel (@, delete unused keeping an unsent attachment), deleting a message with its file, edit;
  - two chats answering at once after switching to 2 slots in Settings, reopening a running chat, Stop all, Compact.
- **Fixed**:
  - **DNS rebinding through a name that starts like an address** (security): "127.0.0.1.evil.com" passed the Host check
    (it only looked at the "127." start), so a page of that site could run terminal commands and read their output.
    The Host must now be an address literal (or localhost); a server opened to the network (--host) also refuses
    names (open it by its IP). src/http.h; tests/test_http.cpp.
  - **Voice messages and Talk never used Whisper**: the page read /props "speech_to_text", the server sends "whisper".
  - **Run / Don't run took the keyboard focus**: a key typed for the message box could approve a command. A chat whose
    answer waits for that choice in the background now says "needs your OK" in the chat list.
  - **Stop and Esc end a running command** (it ran on to its timeout, up to 10 minutes): the server polls the client and
    ends the command with every process in its job; Esc in the terminal panel stops the command typed there. A command
    whose process left its job no longer blocks the reply (the pipe read ends 2 s after the command).
  - **Command output within the model's context** (the share a read_file part gets), its start and end kept.
  - The terminal session's paths (cwd, VIRTUAL_ENV, PATH) follow the chat folder when it is renamed to its title.
  - A file put into a chat folder (e.g. a download from the terminal) is hashed in parts, not read whole into RAM;
    files over 512 MB are not read as documents.
  - A chat saved in the middle of a tool round gets placeholder results for its unfinished calls (a valid history after
    a closed page); opening a chat waits for a save on its way.
  - XLSX: elapsed times ([h]:mm) as 30:00, not a 1900 date; phone and account numbers (+62..., 12+ digits) stay text;
    slash dates month first in a US table. PPTX: mc:AlternateContent read once. Office files: at most 512 MB unpacked.
  - The terminal tool's description says which programs can outlive a command (COM objects, WMI, scheduled tasks).
  - **Answers render Markdown fully** (webui/index.html `mdBlocks`): tables (column alignment, a header row, scrolling
    sideways in the bubble on a phone; before, they showed as "| a | b |" text), numbered and nested lists, task boxes,
    quotes, rules, links (http(s) and mailto only, in a new tab) and bare URLs, strike; empty lines make one gap.
    Text is escaped first, quotes too (a URL could otherwise leave its href); every prefix of a streamed answer
    renders, a 2,000-row table in 7 ms.
- Not changed, by design: a program on this computer can call run_command without the page's Run (it has the user's
  rights already); the approval guards against the model. Not tried live: a request from another computer to a
  server opened with --host (a firewall prompt), Talk with a real microphone.

## 2026-10-27: scanned PDFs read by the vision model

- **Scanned PDF pages (images without a text layer) are read in the web UI**: `read_file` with `pages` on such a page
  has the loaded vision model (Qwen 3.5 4B / 9B, Gemma 4 E4B / 12B / 26B) transcribe it from its image, up to 4
  pages a call; the text is kept per file and page (the chat folder's `.pages\<id>.json`), so later reads and
  `search_file` find it without the vision model. A model without an image encoder names the scanned pages and says
  a vision model is needed. The server transcribes (a chat request of its own) instead of the web UI attaching the
  page images to the model's next turn: the text can be kept and searched, a page costs its text in the
  conversation rather than ~1,000 image tokens on every later turn, and no chat template has to take images in
  tool results. The cost: with one slot the chat's prompt is processed again at its next turn.
- `tools/pdf_images.h`: the image a page draws (its content stream and form XObjects), out of the PDF on the CPU
  without a library: DCTDecode as the JPEG it is, FlateDecode or unfiltered samples (gray, RGB, CMYK, ICCBased,
  Indexed, image masks, 1-16 bits, PNG predictors) as a BMP, CCITTFaxDecode (Group 4, Group 3) behind a minimal
  TIFF header, all decoded by WIC; JBIG2 and JPEG 2000 a note. Sizes capped as uploads (16384 pixels a side, 64
  megapixels), raw samples only as far as they decoded. `tools/doc_reader.h`: PNG predictors for more than one byte
  a pixel, decode parameters per filter.
- Checks: `tests/test_pdf_scan.cpp` (model-free; in `tests/run_tests.ps1`, CI and setup): PDFs built from known
  images give the same pixels back (raw, CCITT G4 made by WIC) or the same JPEG bytes; scanned pages found, a page
  with text is not one; transcriptions merged and searched; huge sizes, broken streams, a form that draws itself and
  300 randomly damaged PDFs. `test_pdf_scan FILE.pdf` lists any PDF's scanned pages and their images.

## 2026-10-27: batched decoding for Flash Next

- **Flash Next generates for several conversations in one pass** (`--slots 2` or more, without a drafter): the
  PLE n-gram state and history and the QSA blocks run per conversation, everything else once. Bit-identical to each
  conversation alone. With the experts cached 2 slots give 1.43x the tokens per second together; in real chats on
  this laptop only ~1.05x, as each conversation brings its own expert reads from the SSD.
- Batched steps and verification passes of MoE models run their experts on smaller tiles: the 35B 2 / 4 slots
  1.33x -> 1.44x / 1.99x -> 2.19x together, bit-identical.
- `runz --bench-batch N --prof-gen`: the GPU time per kernel of a step alone and batched.
- Prompt MoE on the 35B 2 % faster (an emulated integer multiply in the expert kernel done in float, same results);
  found by reading the kernels' GPU assembly with ocloc (docs/kernel-audit-2026-10-27.md).
- Prompt attention of the 27B 9 % faster (two independent sums per head in the score loop, same results).
- The small kernels that quantize activations between the matrix products read their inputs as vectors: about 1 ms
  less per generated token on the 35B (~2 %), the 27B's prompt normalization a third faster; same results.

## 2026-10-27: Qwen vision encoder faster on the dense models

- **Images 22-30 % faster to encode on Qwen3.5 4B / 9B and Qwen3.8 27B**: the vision encoder's matrix products run on
  the engine's int8 GEMM in two passes, as the Gemma 4 encoder's (27B: a 768-token image 1.76 -> 1.27 s, a photo
  571 -> 450 ms); the model's KL against the f16 encoder 0.0004-0.0024 on 5 test images. The 35B and Flash Next keep
  the f16 encoder (their models are too sensitive to it); `ARC_VIT_Q2=0 / 1` turns it off / on for any model.
- Measured, not changed: the NPU next to the GPU does not pay off on the 35B (-3 to -8 %) or Flash Next (noise),
  whatever share it gets; `--npu on` keeps them off.

## 2026-10-27: the chat's terminal in a right panel, a venv that stays

- **Terminal panel** (webui/index.html, the Terminal button above the chat): the chat's PowerShell on the right of the
  chat, as an editor's terminal pane. You type commands there; the model's `run_command` calls show in the same log
  (marked AI). It belongs to the chat (chat.json `terminal`: open or not, the log, folder, venv) and is there again
  when the chat is opened. **The model gets `run_command` only while the chat's terminal is open**; Close ends it
  (the model loses it, the next one starts fresh in the chat's folder), × only hides the panel. Settings > Terminal is
  now the model's access to an open terminal: Ask each time (the default), Run without asking, Model never.
- **The model knows which shell it writes for**: when the terminal opens, it is asked once for PowerShell's version
  and edition and Windows' name, version and build (kept with the chat), and the system prompt says it ("Windows
  PowerShell 5.1.26100 (Desktop) on Microsoft Windows 11 Home Single Language 25H2 (build 26200), AMD64") with the
  syntax that differs: PowerShell, not bash or cmd; curl.exe / where.exe; and for 5.1 no `&&` / `||`, no ternary or
  `??`, Set-Content's encoding.
- **Folder and environment kept between commands** (tools/server_terminal.h, `run_command` with `session: true`):
  each command still runs in its own PowerShell, and the variables that differ from a fresh one plus the folder are
  written to the chat folder's `.terminal.json` after it and set again before the next. `cd`, `$env:X`, an activated
  `.venv` (and its `deactivate`) stay; exit codes are as before. `reset: true` ends the session. Checked:
  test_chat_store (folder, variable set and removed, exit codes, PATH not doubled, a venv and deactivate) and a real
  `python -m venv`: the next command's `python` and `pip` were the venv's, after `deactivate` the system Python.
- **Thinking card follows the newest text** while it streams (unless scrolled up to read), and opens at its end.

## 2026-10-27: web UI sends earlier tool results shortened

- **Long tool results of earlier exchanges go to the server as a short stub** (webui/index.html `trimTools`): a
  `read_file` part, a `web_fetch` page, `search_file` passages or `run_command` output (1,500+ characters) from
  before the previous user message becomes one line with what was read and how to read it again (file id and name,
  section and title, pages, size, next_offset; the query and the passages' sections; the URL), e.g. `[read earlier:
  read_file doc1 (kontrak.docx), section 3 "PASAL 3" pages 3, 12,000 characters of 20,000; shortened here: read it
  again with read_file if needed]`. Whole: the last exchange, every round of the answer running now, and the last 2
  results before them; `list_files` and `create_document` results always. Only in the request: the saved chat and
  the screen keep every result. The cut moves only when the user sends a message, so the server's prompt cache holds
  through the rounds of an answer. A few reads of a long document no longer fill the context, and compaction comes
  later (the context estimate counts the shortened form). Compaction's summary request gets the same shortened
  messages, so it reads less and starts as the last request did (the server's cache still fits). Checked in the browser with a scripted fake server: three
  12,000-character reads, a search and a page over four questions; the fourth request had the two oldest reads as
  stubs, the requests within one answer kept the same start, the summary request matched the last request's start,
  and the saved history stayed whole.

## 2026-10-27: Excel spreadsheets in the web UI (read and written), PowerPoint read

- **Uploaded .xlsx / .xlsm are read** (tools/xlsx.h, no library; `read_file` / `search_file` and attachments): each
  sheet is a heading "Sheet: <name>" and each row a line "A | B | C"; with a header row every line repeats the
  column names ("Nama: Budi | Nilai: 80"), so a passage `search_file` finds still says what each value is. Shared and
  inline strings (rich text joined), numbers, booleans, errors, formula cells as their cached value, dates and
  times from the cell's number format (built-in and custom) as yyyy-mm-dd / hh:mm, percentages, a currency prefix
  ("Rp 1234000"), merged cells (the value in the first cell), hidden sheets marked; empty rows and columns left out,
  at most 200,000 cells (a note says so). A binary .xls gets a note (save it as XLSX). **CSV / TSV** now read the same
  way (delimiter , ; or tab, quotes, line breaks inside quotes) instead of as plain text.
- **`create_document` format "xlsx"**: from the same Markdown, each table becomes a sheet named by the heading before
  it (31 characters, no `[ ] : * ? / \`, a repeated name gets "(2)"); the text around the tables goes to a first
  "Notes" sheet (with a line where each table was), and the workbook opens on the first table. Numbers become real
  numbers with a number format ("1.234,5", "1,234.5", "12.500", "Rp 1.234.000", "$12.50", "15 %", "12,5%"; Indonesian
  or US style per table: "1.500" / "1,500" alone cannot tell, so each table goes by its numbers that do, "1.234,5" or
  "2,5" against "1,234.5" or "3.14", else the whole document's, else Indonesian; `number_format: "id" | "us"` fixes
  it), dates
  real dates ("2026-10-27", "27/10/2026", with a time); a leading zero ("0812...") or a text starting with "=" stays
  text. The header row is bold on a fill, frozen, with an autofilter; column widths from the content. Checked with
  Excel itself (COM): the file opens without repair (a copy with one element out of order does not open), values,
  number formats, frozen pane and filter as written, and Excel's own re-save reads back the same.
- **Uploaded PowerPoint .pptx / .pptm / .ppsx / .potx are read** (tools/pptx.h): each slide is a heading "Slide N:
  <title>" on page N (the outline lists the slides, `read_file` pages are slides), then its text in the slide's
  order: bullet points with their level, tables as rows ("Column: value" with a header row), SmartArt text, a
  picture's alt text as "[image: ...]", the speaker notes as "Notes: ..."; footer, date and slide number left out,
  hidden slides marked. A binary .ppt gets a note (save it as PPTX). Not read: text inside charts and embedded objects.
- Checks: `tests/test_office.cpp` (a workbook made in Excel, `tests/data/xlsx_sample.xlsx`, and a deck made in
  PowerPoint, `tests/data/pptx_sample.pptx`, metadata scrubbed: dates, percent, currency, formulas, an error, rich
  text, merged cells; titles, bullet levels, a table, notes, alt text, a hidden slide; Markdown -> xlsx -> text; the
  element order; hostile input: huge references, bad shared string indexes, 200,000-deep nesting, 20,000 merges over
  the whole sheet, 260,000 cells, 100,000 slide ids, a part whose notes point at itself; CSV), in
  `tests/run_tests.ps1`, CI and setup. It runs in 0.5 s.

## 2026-10-26: Whisper native (speech to text on the iGPU or the NPU)

- **`arc-transcribe` / `bin\transcribez.exe`**: Whisper large-v3-turbo (faster-whisper's `model.bin` from the
  Hugging Face cache) on Level Zero: files, folders or wildcards to json, fw / captions (Remotion), srt, vtt, sbv,
  srv3, ass, ttml, txt, md, csv, tsv in `%USERPROFILE%\arcinferzero\transcripts`; language auto per window, fixed or
  a list (`id,en`); greedy or beam 5; word timestamps; a progress bar or `--progress` JSON lines. `--device npu`: the
  encoder on the NPU, the decoder on the iGPU. 14-minute file: iGPU greedy 31.8 s (26.7x realtime, 1.8x OpenVINO's
  iGPU), beam 5 39.3 s; NPU mode 81 s (OpenVINO NPU 144 s); decoder logits KL 0.00039 (iGPU) / 0.00052 (NPU) against
  the f32 reference (`tools\ref_whisper`).
- **Server**: `serverz --whisper auto [--whisper-device npu]` (`arc-server -Whisper auto`) answers
  `/v1/audio/transcriptions` and `/translations` as OpenAI's API (json, text, srt, vtt, verbose_json with words,
  `stream=true`) plus the formats above; its GPU memory comes off `--ctx auto`'s context; it takes turns with the
  model on the GPU; limits: 180 minutes, one at a time and 4 waiting. Details: [docs/whisper-native.md](docs/whisper-native.md).
- **MP3 / M4A / video audio 13x faster to decode**: the resampler to 16 kHz computes its filter weights once per
  phase (a 14-minute 48-kHz MP3: 21.4 s -> 1.6 s; bit-identical samples). Checked: MP3 and M4A through
  `arc-transcribe` and `/v1/audio/transcriptions`.

## 2026-10-27: PDF outlines from bookmarks, fewer false headings

- **PDF bookmarks are the outline** when a PDF has them (tools/doc_reader.h: /Outlines, /Dest or a GoTo action,
  explicit or named destinations, PDFDocEncoding or UTF-16 titles): each marks the first paragraph on its page that
  starts with its title (the rest split off as body text); a title not in the page's text (PowerPoint's "Slide 5")
  marks the page's top heading by font instead, or is put in when the page has none; font headings before the first
  bookmark's page stay (bookmarks for only a part of the document).
- **Fewer false headings by font**: list items (a bullet, "a.", "1)") and lines ending in ':' ',' ';', table of
  contents lines (dot leaders), numbers ("39,84%") and sentences are never headings; a bold line counts only when it
  stands apart (a gap before it larger than a line's), not as a table's cell (the next cell a little up the page) and
  not when the same heading comes three times or more ("Done", a table's labels); a larger font's line of 16 words or
  more is a sentence. Numbered lines in capitals ("II. PIHAK KEDUA") and short numbered titles in a larger font
  ("1. Peserta") stay headings. On real documents: a 215-page memo 817 -> 108 headings (its sections and risks
  R1-R10, not its list items), a 70-page slide deck 523 -> 0 level-4+ headings (one slide title per slide; 138 by font
  alone), a 18-page agreement keeps all its PASAL headings.
- **Heading levels with many font sizes**: with more than five sizes above the body text's, the levels go to the five
  on the most pages in short lines, the others take the level of the nearest of them below. A 142-page requirements
  document with a cover and slides attached: its chapters, sections and subsections (I, II.1, II.3.1, IV.1.1.1) at
  four levels instead of all at one (the cover's and the slides' sizes had taken the five levels).
- **Long documents within a small context**: a long section without headings over several pages (a five-page risk
  table, a chapter without subheadings) shows in the outline with its pages as parts one level below it (about 3,600+
  characters each), so the model reads it a piece at a time: a 215-page memo's largest section 34,900 -> 7,300
  characters. One `read_file` gives at most a fifth of the loaded model's context (3 characters a token; 4,900
  characters at 8K, the old 12,000 from 20K up) whatever `max_chars` asks, cut at a paragraph's end, the rest by
  `next_offset` with a note; `search_file`'s passages together stay within it too (the best one always). A document
  in a message goes in whole only when it takes at most a quarter of the context (else its outline, as above
  24,000 characters before). The context is read without waiting during a model switch (then the old limits).
- Checks: `tests/test_doc_read.cpp` with a Word-made bookmarked fixture (`tests/data/doc_bookmarks.pdf`: headings
  1-3, bold list items; also read with its bookmarks taken out), a hand-made PDF (a named destination, a GoTo action,
  a UTF-16 title, a title not in the text), PDF text strings and a long section's page parts;
  `tests/test_chat_store.cpp`: a document in a message whole or as its outline by the context, the read budget.

## 2026-10-27: web UI answers in the background, conversations at once from Settings

- **An answer goes on when another chat is opened** (webui/index.html: one job per chat): its chat in the list shows
  "answering…", opening it again shows the answer as it runs (with Stop), and it is saved when it ends; the question
  is saved at once and each tool round too, so a closed page keeps them. At most as many answers run as the server
  has slots: with every slot answering, New chat is off and a message in another chat stays in its box (no queue)
  until one ends or is stopped. Failsafes: a bar over the chat list
  ("2 chats answering, 1 waiting", **Stop all**), a watchdog that stops an answer after 10 minutes without a byte from
  the server, deleting or clearing a chat stops its answer (and nothing is saved again), closing the page ends every
  request (the server cancels a request whose connection closes).
- **Conversations at once** in Settings (`POST /v1/server/slots {"slots": N}`, this computer only): the loaded model
  again with N slots (5-40 s, after the running requests), the context shared out (`--ctx auto`); later model switches
  keep N, a server restart goes back to its `--slots`. A chat that no longer fits (more slots, a smaller model, a chat
  opened again) is compacted before its next answer, from an estimate of its size against the target model's
  context; when the server still says it does not fit, every tool round compacts and tries once more. The session
  cache skips (keeps) saved conversations longer than the context instead of failing to load and dropping them.
- Fixes from a review: Talk background results stay in their chat (the old chat's abort is checked, not the new
  one's); Stop while a command waits for Run / Don't run stops the answer instead of saving a refusal; the overflow
  retry compacts everything before the question (it kept the last exchange); two commands at once no longer wait for
  each other (only the command's own handles go to it: PROC_THREAD_ATTRIBUTE_HANDLE_LIST); "delete unused" leaves the
  files of a chat whose first answer runs, of the message box and of running answers; editing a message keeps images
  and audio sent inside it; Talk results never take the message box's attachments; an upload that ends after another
  chat was opened stays out of that chat; a streamed answer's redraw no longer waits for an animation frame (one that
  never came, in a hidden tab, stopped every later redraw).
- Small screens: the gear in the chat header too; a written document's card also under the final answer.

## 2026-10-26: long DOCX / PDF without a long prompt

- **Uploaded DOCX and PDF are read** (tools/doc_reader.h, tools/inflate.h: DEFLATE, ZIP, a PDF object and content
  stream reader, no libraries): paragraphs with their page and heading level. DOCX: headings from the styles
  ("heading N", outline levels), tables as `a | b | c` rows, lists, pages from Word's page breaks or, when it marked
  few, from `docProps/app.xml` spread over the text. PDF: fonts with ToUnicode maps, simple encodings and their
  Differences, glyph widths for the spaces, form XObjects, object streams; lines grouped into paragraphs by their
  spacing, headings by font size and by short bold lines, table rows by column gaps, running headers and footers
  (the same line on most pages) left out; a scan without a text layer, an encrypted PDF or a binary .doc gets a note
  instead. A 227-page PDF reads in 0.25 s, the same document as DOCX in 0.04 s.
- **A long document is not put into the prompt whole**: above ~6K tokens the model gets its outline (the top heading
  levels, at most ~60-120 sections, with pages and sizes) and its beginning, and reads what the question needs:
  `read_file` with `section` (a chapter with its subsections) or `pages`, or the new `search_file` (BM25 over chunks
  of ~2,400 characters within sections; Indonesian particles -nya / -lah / -kah / -pun folded, words of 5+ letters
  also find longer words; one document or every document of the chat), each passage with its section and pages.
  Tried with Qwen3.5 4B on a 227-page PDF (~219K tokens whole): the question about a fact on page 151 took a 6,357-token
  prompt (8.1 s) and one search, and the answer named the page; a chapter summary came from its pages 8-10.
- Checks: `tests/test_doc_read.cpp` (inflate, Word-made DOCX and PDF fixtures in `tests/data/`, doc_writer output,
  search, damaged and hostile files: delimiter runs, self-referencing forms, a 512 MB decode budget per PDF), in
  `tests/run_tests.ps1`, CI and setup. `test_doc_read FILE [QUERY]` shows any document's outline or search hits.

## 2026-10-26: web UI documents, one folder per chat, terminal tool

- **One folder per chat** (tools/server_files.h): `chats\<date> <first words> (<id>)\` with `chat.json` and the
  chat's files under their own names (a name taken: `name (2).ext`), `.files.json` (id, name, time) and `.src\` (the
  sources of the documents the model wrote). The folder gets its name at the chat's first save. A file attached from
  another chat (@) becomes a hard link, so its bytes are kept once; deleting a chat deletes its folder (a file another
  chat holds stays there); files put into a folder or deleted by hand show up in the Files panel at its next listing.
  Uploads take a `chat_id` (form field or query). The first version's `uploads\` and `chats\<id>.json` are still read.
- **Documents the model writes** (tools/doc_writer.h, `POST /v1/tools/create_document`): DOCX (every part in the
  schema's element order, checked in Word: no repair prompt), PDF 1.4 (standard fonts, real text, justified lines,
  tables that continue on the next page with their header row, page numbers), DOC (RTF, which Word opens as a
  document), RTF and Markdown, from Markdown with inline HTML for underline, colors and sizes. Options: page size and
  orientation, margins, font, size, line spacing, heading / table / text colors, header, footer, page numbers. The
  file shows as a card in the answer. `POST /v1/tools/list_files` and `/v1/tools/read_file` (a text file in parts; a
  document the model wrote: its source, so a correction makes a new version; a file's name works as well as its id).
  The **Files** setting (on) gives the model the three tools.
- **Terminal tool** (tools/server_terminal.h, `POST /v1/tools/run_command`): one PowerShell command in the chat's
  folder, with arcinferzero's folder on PATH, 2 minutes by default (up to 10), ended with every process it started
  (a job object), output up to 64 KB (the start and the end of a longer one). The **Terminal** setting: off (default)
  / ask each time (Run / Don't run in the command's card) / run without asking. Refused to every connection that does
  not come from this computer (`--host` too), to foreign pages (Origin check), and with `--no-terminal`.
- Per-message **Edit** and **Delete** (with the message's files), and **Data** in the settings (clear the chats, or
  the chats and files). Saved chats show their tool cards again (documents as file cards, commands with their output).
- Checks: `tests/test_chat_store.cpp` (28 checks: folders, renames, hard links, files changed by hand, deleting; the
  terminal's output, exit code, timeout and long output), in `tests/run_tests.ps1`; `tools/doc_test.cpp` writes a
  sample in every format. Tried with Qwen3.5 4B in the web UI: notes to DOCX, a corrected version (Arial, dark red
  headings; Word opens it), a command allowed and one refused (the model asked instead of trying again), @ a file into
  a new chat, the old chat deleted.

## 2026-10-25: the NPU next to the GPU (`--npu on`); Flint support removed; the model list without duplicates

- **Web UI rebuilt, laid out like WhatsApp Web**: the chats kept in the browser (searchable), the model picker in the
  chat header (the server switches on the next message), message bubbles with times, the settings behind a gear.
  No max-tokens field any more and nothing sent for it: an answer may use the rest of the context (before, the UI's
  4096 counted the reasoning too, so a long thinking pass could end the reply before its answer). No temperature
  sent unless set: the server samples as the model file recommends. Thinking offered as the model has it (Qwen3.8
  off / low / medium / high, others on / off), from `/props` (new: `thinking`, `reasoning_effort`, `sampling`,
  `think_budget`). Voice messages (record, then send) next to Talk, both ready for Whisper speech to text
  (`speech_to_text` in `/props`). Streamed answers are drawn once per frame instead of per token.
- **Chats and files on disk** (tools/server_files.h): the web UI's chats in `%USERPROFILE%\arcinferzero\chats\`, attached
  files uploaded once into `uploads\<yyyy-mm>\` (content-addressed: the same file kept once) and sent as references
  (`{"type": "file", "file": {"file_id"}}` parts; the server reads documents as text with their name, type, size and
  upload time, images and audio from disk). `@` in the message attaches an earlier file again; a Files panel lists
  every file with the chats using it and deletes files (one, selected, or all unused). New endpoints: `/v1/files`
  (POST upload, GET list, DELETE `/v1/files/<id>`, POST `/v1/files/delete_unused`), `/files/<id>`, `/v1/chats`
  (GET, PUT, DELETE per chat). Every user message carries the time it was sent, so the model knows the day and time.

- **The data folder moved to `%USERPROFILE%\arcinferzero`** (`C:\Users\<name>\arcinferzero`, visible in Explorer;
  `ARC_DATA_DIR` overrides it): kernel cache, NPU graphs, model packages and expert files, sessions, prefix cache,
  logs, settings, and later transcripts and recordings. The exes and scripts move `%LOCALAPPDATA%\arcinferzero` there
  once on the first start (a rename on the same drive: instant) and fix the paths in `last-model.txt`,
  `launcher.json` and `ctx-auto.txt`. Results unchanged (27B with the NPU, 35B, 4B bit-identical to the previous
  build).

- **Cleanup** (no change in results: 4B, E4B, Gemma 4 12B, 35B, 27B with and without MTP / the NPU bit-identical
  before and after; Qwen3.5 4B and Gemma 4 26B images checked): unused code removed (`zero/kernels/gemm8.cl`,
  `weight_ext` / `gemm_ext`, the `attn_decode` kernel built at load and never used, the next-layer expert guess and
  its always-zero counters, the `scale_rows` / `vit_ln_quant` / `vit_quant` kernels, a few unused helpers); the
  JSON / tool-call constraint checkers share one copy of their type / literal helpers; outdated help texts and docs
  fixed (Gemma 4 26B prompt chunks 2048, no Windows RAM reserve since 10-22, Gemma 4 26B's default of 3 drafts, the
  model folders, the NPU), QUEUE's open list tidied.

- **The NPU next to the GPU for prompts** (`--npu on|off|force` for serverz / runz, `arc-server -Npu on`, `pi-arc
  --npu on`; off by default; docs/npu-experiment.md; built on the branch npu-experiment, merged): the Meteor Lake NPU
  computes part of the Qwen3.8 27B's FFN and DeltaNet projections in each prompt chunk through Level Zero's graph
  extension alone (no OpenVINO): 2K prompt +15 %, 11K +15 %, 34K +13 % (time to first token 292 -> 258 s), KL vs
  f32 0.0028-0.0031; off bit-identical to before, MTP / DFlash2 still bit-identical to plain decoding. The setting
  is the server's: switching models keeps it, a restart turns it off. Models with resident W8 (4B, 9B, 35B) gain
  nothing and stay off. Every model can use it (`--npu force`): Gemma 4 (its FFN in f16; the 12B gains +10 % and is
  on with `--npu on`), the Q8_0-form matrices (Gemma QAT Q4_0, the 35B's attn_qkv), Flash Next's attn_qkv. RAM: 0.37 GiB (the NPU's weight rows decoded per layer by the GPU into the shared block; a
  resident copy took 6.1 GiB, same speed).
- **Flint is no longer supported** (the user's decision): the `flint` architecture in the engine and the f32
  reference, its pre-tokenizer (and `src/unicode_ps.h`), the GLM-style tool calls, the server's Flint template and
  thinking handling, the catalog entry and the `flint` shortcut, and the kernel options only it used (attention
  sinks, f32 V rows, attention prep without int8 copies, sigmoid routing with an ungated shared FFN) are gone. Kept,
  as Flash Next's precise mode uses them: BF16 router rows, two passes for the experts, `moe_gelu_mul -DSILU`. The
  other models' logits are bit-identical before and after.
- **The model list shows each model once**: a copy with the same file name and size in another folder (e.g. a
  backup on an external drive) and the GGUF an arcinferzero package was made from are no longer listed as extra
  `-2` entries; the package, then the Hugging Face cache, then the Windows drive keep the entry (35B and Gemma 4 26B
  on D: next to their C: packages: 39 -> 33 entries).
- A plain folder of `.gguf` files inside the Hugging Face cache or a model folder (a copied model, not the
  `models--org--repo\snapshots\...` layout) is listed too, one level deep (e.g. a copied Qwen3.8-27B-AP-IQ4_XS).

## 2026-10-24: renamed to arcinferzero; Flint runs; Gemma sliding attention, /W4 and CI

- **Self-audit fixes** (all source files read for bugs, each finding checked against the code):
  - Server: the Anthropic / Ollama / Responses adapter no longer outlives its request (a cancel or an engine error
    called into freed memory); their streams end once (the finish chunk and the usage chunk both ended them: Ollama
    sent its tool calls twice); a Responses stream with two tool calls closes each with its own data; a stop string
    split over tokens is held back in streams (it reached the client before the cut); a request naming a model no
    catalog has ("gpt-4o", "claude-...") no longer takes the switch lock and rescans every time (a minute's memory);
    `-m model.gguf` without a folder loads.
  - Kernels: `gemv_f32` (Gemma 4 26B's router) and `vit_gemm_f16` (every vision / audio encoder) had lost their
    16-lane sub-group requirement to a kernel inserted before them (right today only because the compiler chose 16).
  - Engine: the vision / audio encoders free their smaller buffers when they grow (a server getting larger and
    larger images kept every set); a Gemma image chunk that throws no longer leaves its non-causal span set;
    DFlash2's head rows fit `logits_` with `--mtp-drafts` below its block; `selector_rank` is bounded (a stack
    array); the MTP layer is prefetched only when the MTP block runs; a second engine reuses the OpenCL compiler
    context; a damaged kernel-cache file is rebuilt from source instead of ending every start, and a short write is
    never installed; the expert cache's shrink also unlinks slots a failed prefetch freed.
  - Tools: GGUF files that fail to parse close their handle and mapping; very thin images stay within the image
    token budget; `runz` checks option values and `--bench-batch` prompts, reads `--kl-ref` files over 2 GB;
    `hf-download.py` keeps `HF_TOKEN` on huggingface.co (urllib copied it to the CDN); `setup.ps1` downloads the 4B
    before the 35B conversion that reads it; `arc-server -NoStream` restarts a running server that streams.
- **Flint** (unsloth/flint-GGUF UD-Q4_K_XL, arch `flint`) runs: Gemma 4's float attention with attention sinks,
  1/sqrt(d), no RoPE on the global layers and a 513-token window on the sliding ones; two leading dense SwiGLU
  layers, then 256 experts (sigmoid routing, streamed from the SSD) and a shared FFN without a gate. Server: its
  template through minja, its stop tokens, `</think>`, tool calls in its GLM form (`<tool_call>NAME<arg_key>..`),
  model id / shortcut `flint`. 4K prompt 248 tok/s, generation 13-17 tok/s.
- **Flint's accuracy, KL 0.029 -> 0.0043** (prompt; token by token 0.067 -> 0.0027) against the f32 reference: two
  int8 passes as Gemma (the experts too), the **V rows in f32** (f16 V alone, simulated in the f32 reference,
  moved it as far as the whole engine and flipped the same near-tie expert choice) and the **router on the file's
  BF16 rows with f32 inputs** (its sigmoid scores have near-ties 0.005 apart). `ARC_FL_Q1=1`: one pass.
- **From reading the GPU assembly (ocloc)**: Flint's attn_prep_g 8,855 -> 481 instructions (no unused int8 copies;
  the in-kernel RoPE angles only where no table is passed, the Gemma drafter); the two-pass expert down kernels no
  longer spill (256 registers, as gate / up); Flint's router GEMV 4 rows x 4 tokens per sub-group (744 -> 229 ms per
  4K prompt). **Gemma 4 26B** gets the same router tiling on its f32 rows: prompt +4.6 %, logits bit-identical.
- **Flash Next precise mode** (`ARC_FN_PRECISE=1`, opt-in): BF16 mixer and router rows, two passes for every
  matmul input: KL 0.0143 / 0.0147 -> 0.0117 / 0.0096 at about half the prompt speed. On a 3,584-token prompt with
  QSA the default measures 0.0186 / 0.0177, precise 0.0127 / 0.0132; the user keeps the fast default (a float
  attention is not needed).
- **KL on the tail of long prompts**: `REF_ALL_FROM=N` (ref_forward) writes the reference from position N on,
  `ARC_KL_FROM=N` (runz) compares from there.
- **Tests**: 27B long-prompt MTP / DFlash2 logits equal plain decoding bit for bit; Flint's tokenizer against
  llama-tokenize; Flash Next auto-detect takes the packaged single file first (its expert file exists; the GGUF parts
  would write a 56 GB one).
- `tools/server.cpp` split into `server_cache.h`, `server_chat.h`, `server_catalog.h` and `server_load.h` (3,337 ->
  1,316 lines, the same code); setup rebuilds serverz when `tools\*.h` change.
- (The 2026-10-24 entries IQ1_S weights, the Qwen verification rows bit-identical again and the Gemma ring slot per
  16-key block are listed under 2026-10-23 below.)
- **Gemma 4 E2B / E4B images fixed** (wrong since the Level Zero engine): the vision attention kernel was built for
  256-dim heads (an earlier default in the kernel file won), so it read the wrong rows; now 3.1 s instead of 51.5 s
  for a 1,064-token image, and the model sees what is in it.
- **Gemma 4 26B images 12.7 -> 7.4 s**: the encoder's matrix products on the engine's int8 GEMM with two passes, and
  its attention with 8-wide block reads and tiles of 8 keys; the model's KL against an exact encoder stays ~0.001-0.003
  (4 test images). An int8 attention was measured too: accurate enough, but no faster, not taken. Tools: `tools/gemma4v_ref.cpp` (the f32 encoder reference in
  C++, 3x faster than the numpy one) and `vision_testz` `ARC_VIS_LM` (the model's KL on an image).
- Qwen3.5 9B / Qwen3.8 27B images: the vision attention in tiles of 8 keys, 3-7 % faster (KL <= 0.0006). `vision_testz`
  now also runs Qwen3-VL mmprojs (timing, `ARC_VIS_LM`).
- **Setup / build** find Visual Studio in more places (scripts/vcvars.ps1: vswhere anywhere, every drive's usual
  folders, a Developer prompt's own compiler).

- **The project is now called arcinferzero** (the repository `rizagp/arcinferzero`; GitHub forwards the old
  `rizagp/arcinfer` address). Entries below this one keep the old name: there "arcinfer" is the project, and before
  2026-10-20 also its first, OpenCL engine. What moved with the name:
  - the data folder is `%LOCALAPPDATA%\arcinferzero` (kernel cache, model packages and expert files, context /
    prefix / session caches, logs, `model-dirs.txt`): an existing `%LOCALAPPDATA%\arcinfer` is renamed once by the
    first exe or script that runs (`src/app_dir.h`, `scripts/app-dir.ps1`), on the same drive, so nothing is copied;
  - Pi's provider is `arcinferzero` (models `arcinferzero/<id>`): the next `pi-arc`, `arc-server` or `setup` replaces
    the old `arcinfer` entry in `~/.pi/agent/models.json`; `pi-arc --model arcinfer/<id>` is still understood;
  - models converted with `tools/convert_gsq.py` carry `arcinferzero.expert_format`; files with the old
    `arcinfer.expert_format` load as before. The web UI keeps its settings (the old storage key is read once).
- **Gemma 4 26B / 12B long prompts**: the sliding layers' attention scores two blocks of 16 keys per step, each
  query load used for both: 11K-token prompt, sliding attention 26B 8.6 -> 7.1 s, 12B 16.5-20.1 -> 13.4-14.0 s,
  bit-identical. E4B and the global layers keep one block (slower with two).
- **Flint groundwork**: the float attention kernels take 128-dim heads and
  attention sinks, attn_prep_g has V without a norm and layers without RoPE, the MoE routing has sigmoid weights
  with an ungated shared FFN. New GPU tests against double / CPU computations: `tests/test_fa.cpp` (every
  attention form, heads 128 / 256, global / sliding ring, with and without sinks) and `tests/test_route.cpp`.
- **Build**: `/W4 /permissive-` (our sources warning-free; third_party as external headers) and a GitHub Actions
  workflow that builds every exe and runs the model-free unit tests on Windows.
- Measured and dropped: Flash Next gate / up on 32-slot tiles (bit-identical, 6.7 -> 8.4 s); larger key blocks or
  other shapes for the head-512 attention (all slower).

## 2026-10-23: Xe2 / Xe3 GPUs (no 8-lane sub-groups); Unsloth Studio statistics and context

- Every exe embeds a UTF-8 code page manifest: model and data paths with any characters work.
- **Gemma 4 26B long prompts ~2 % faster**: the attention's ring slot computed once per 16-key block (global
  layers 16.4 -> 15.2 s at 13,921 tokens), bit-identical.
- **IQ1_S weights** (CPU and GPU decoders; IQ1_M's codebook with one scale per 32 values): agentionai's
  Qwen3.8-27B-AP quants (two IQ1_S `ffn_up` matrices in the IQ3_S file) load. Against ISTA's IQ3_S on this laptop:
  AP-IQ3_S same prompt speed (116 tok/s), generation 4.9 -> 5.05 tok/s, with MTP 11.6-11.9 -> 12.4-12.6 (drafts
  accepted 76 -> 81 %); AP-IQ4_XS generation 4.44, with MTP 12.25 (83.5 % accepted), 18.3 GiB GPU with MTP + DFlash2;
  auto context 40,960 for all three. KL of AP-IQ3_S against its own f32 reference 0.00071 (64 tokens, top token 64 / 64).
- **Qwen 27B MTP / DFlash2 output equals plain decoding again** (verification rows' attention one by one, as single
  tokens: they had been summed differently once the context needed more than one key split); MTP -3 %.
- **Gemma 4 E4B prompts +12-33 %**: its global layers' prompt attention reads an int8 copy of K / V again
  (`attn_ps`), the sliding layers and generation stay float: 13,921 tokens 30.2 -> 22.6 s, 4K 648 -> 724 tok/s;
  KL 0.00075 -> 0.00088 (the limit is 0.015); +0.34 GiB GPU. `ARC_G4_ATT8=0` turns it off.
- **Fixes from DeepSeek's second audit** (static reading, confirmed in the code):
  - a model switch whose model and then the previous model both fail to load no longer leaves the server to crash on
    the next request: it answers 503 until a request names a model that loads;
  - a stop string is cut where it matched at the end of the text, not at an earlier copy of it;
  - a server bound to this machine (the default) answers only requests whose Host names it (localhost, 127.x,
    [::1]): a web page under a name that resolves to 127.0.0.1 can no longer drive it (DNS rebinding);
  - web fetch connects directly, never through a system proxy (through one the checked address was the proxy's);
  - GGUF files: every bound checked without overflow, counts and alignment validated, tensor ranges checked before
    use; invalid head counts / layer counts refused before they divide anything;
  - images larger than 16384 pixels a side or 64 megapixels refused before decoding; `/tokenize` answers 400 to
    invalid JSON; `--ctx`, `--chunk` and the cache sizes clamped (no nan / inf).
- **Flash Next prompt**: the per-tile expert gate / up kernel reads the activation scales token by token (a small
  transpose first): gate / up 8.1 -> 7.0 s per 4K prompt, bit-identical.
- **XMX safer** (from DeepSeek's audit): a GPU module or kernel that cannot be created during the start-up check no
  longer ends the process (it keeps DP4a), and the check now launches the kernels as the engine does (split-K pieces,
  accumulation, the fused SwiGLU, several work-group shapes) and covers the mixture-of-experts tile kernel, which now
  takes XMX too when the check passes (it had been left on DP4a). The check itself is tested here with a right and a
  wrong DP4a variant in the XMX slot (`ARC_XMX_TRY=2` / `=3`); the XMX tile kernels compile for Lunar Lake,
  Battlemage and Panther Lake.
- **Web fetch hardened** (same audit): the address WinHTTP actually connected to is checked before anything is read
  (a host that resolves to a public address first and a local one at connection, DNS rebinding, gets nothing back);
  more reserved ranges refused (192.0.0.0/24, documentation and benchmark ranges, 240/4, IPv4 inside IPv6 judged
  as IPv4: compatible, NAT64, 6to4; Teredo, site-local, 2001:db8::/32, 100::/64); a read never grows the body past its
  limit.
- **Qwen3.8 Flash Next with the DFlash2 drafter** (`--dflash DIR`, incoai/Qwen3.8-Flash-Next-DFlash2): the drafter's
  features are the means of the 4 residual streams, a verification pass of up to 8 rows computes every row as a single
  token is (the HC mixers' single-token kernels for several rows), and rejected drafts roll back the PLE history and
  token ids and the QSA tails. Greedy logits bit-identical to plain decoding (1,097-token prompt, 128 tokens;
  3,291-token prompt with QSA, 96 tokens); 79 % of the drafts accepted, 3.66 tokens per pass, but 5.8-6.6 tok/s
  against 6.4-6.8 plain: decoding here waits on the SSD, and a pass reads the experts of all its rows. Not picked
  automatically.

- **GPUs without 8-lane sub-groups** (Xe2 / Xe3: Lunar Lake, Battlemage, Panther Lake's Arc B390; GitHub issue #1):
  the engine reads the sub-group sizes the GPU supports and builds the two 8-lane kernels (`gdn_recur`, Qwen
  DeltaNet layers; `vit_attn_rows`, Qwen image encoder) with 16 lanes there. Same arithmetic in the same order:
  forced on this Xe-LPG laptop (`ARC_NO_SG8=1`) the 35B's logits are bit-identical and Qwen3.5 4B / 9B describe
  images as before (the 16-lane DeltaNet kernel spills here, Xe-LPG's registers are half as wide; not on Xe2 / Xe3).
- **Gemma 4 E4B: matmuls in one int8 pass** (the float attention stays): KL against f32 0.00075 / 0.00093
  (prompt / generation, 480 tokens), within the user's new limit of 0.015; 13,921-token prompt 45.4 -> 30.1 s,
  generation with the drafter 29.3 -> 32.2 tok/s. 26B and 12B keep both passes (their one-pass KL was 0.098 /
  0.033). Saved E4B states of the two-pass mode are not loaded (state flag 16). `ARC_G4_Q2MM=1`: two passes.
- **XMX for prompt GEMMs** (Xe2 / Xe3 GPUs with XMX, e.g. Arc B390; not this laptop's Xe-LPG): the prompt GEMMs'
  int8 dot products on DPAS, picked automatically and only after a start-up check that the XMX kernels give the DP4a
  kernels' results bit for bit (else DP4a stays). `ARC_NO_XMX=1` turns it off. Untested on XMX hardware so far
  (compiled for Lunar Lake / Battlemage / Panther Lake with ocloc); waiting for a report from issue #1.
- **Unsloth Studio** (arcinfer as a llama.cpp endpoint): the last streamed chunk carries `usage` and `timings`
  together, as llama-server's does (Studio keeps the timings only from a chunk with usage, so it showed no token
  statistics), and `/v1/models` gives the served window as llama-server's `meta.n_ctx` (plus `max_model_len`), which
  Studio reads for the context size.


- **Talk** (web UI, Gemma 4 E4B / 12B): an always-open microphone with speech detection, each utterance sent as
  audio to the model, the answer read aloud sentence by sentence while it streams (browser speech synthesis, voice
  and speed settings), speaking interrupts the AI, a pause inside a sentence joins the two parts. Tested with
  synthesized speech fed to the detector (E4B: speech starts 2.3 s after the user stops talking).
- **Web search while talking** (Talk + Web): the tools run in the background; the AI says it is looking it up
  and talks about the results when they arrive (a message of their own), as the user designed it (F22.4 / F24.5).

## 2026-10-22 (night): web search in the web UI

- **Web search and page reading in the web UI** (the **Web** checkbox): the model gets `web_search` and
  `web_fetch`; the server runs them (`tools/web_tools.h`, WinHTTP: Brave Search's result page, Bing as the
  fallback; HTML to plain text with headings and lists) at `POST /v1/tools/web_search` / `web_fetch`, also while a
  model loads or generates. Each call shows as a card; the answer continues with the results (8 tool turns at
  most); Stop keeps the conversation valid. Only public http(s) addresses are fetched (every host and redirect is
  resolved first; loopback, private, link-local, multicast and reserved addresses are refused, and the connection's
  address is checked again). `--no-web-tools` turns the
  endpoints off. An independent implementation (no code from the AGPL `pi-unsloth-webtools`).

## 2026-10-22: Gemma 4 runs only in its accurate mode; faster sampled tool calls

- **Gemma 4's two-pass mode is its only mode** (the user's decision: "buat apa mode tidak akurat"; Qwen models are
  unchanged). KL against an f32 reference, 480-token code prompt: 26B 0.0042, 12B 0.0002, E4B 0.00003 (one-pass:
  0.0985 / 0.033 / 0.0010). The day's speed work for it: one-token and verification GEMVs and the experts read each
  weight once for both passes, head-512 prompt attention reads each key row once per row, flash-decoding for
  generation, 2048-token chunks with streamed experts. 26B with its drafter ~25 tok/s (one-pass 26.8), after a 14K
  prompt 13.0 (14.9), 4K prompt ~220 tok/s (526); E4B with its drafter 38.1 (42.5). `--q2`, `-Q2` and `ARC_Q2` are
  gone; saved one-pass Gemma conversations are not loaded.

- **The two-pass mode's saved state** (first as the option `--q2`). It is part of the server's context key, its saved conversations and system-prompt cache get their own folders
  (`-q2`), and the saved state carries a flag and the float K / V rows: a conversation saved, a second one held,
  the first one loaded again gives the same greedy answer as a fresh server (26B, 1,511 tokens); a plain server
  refuses the file. Saved states of the other modes are unchanged.
- **GPU memory = the GPU share Windows reports - 1.2 GB** (the user's rule): the share is the user's own setting, so
  the 14 GB Windows RAM reserve and `--windows-reserve-gb` are gone (with a 22 GB share: 17.7 -> 19.2 GiB for
  arcinfer). Gemma 4 26B prompts of the head-512 layers keep `attn_fa_gh` only up to 8 q heads per kv head (the 12B's
  16 spilled and were slower: 4K prompt global attention 4.4-4.9 -> 3.5 s; DeepSeek's audit).
- **`--v4` removed** (the 4-bit V copy for Qwen generation at very long contexts; the user does not use it): the
  option, `-V4`, `ARC_V4`, `ARC_V4_SINK` / `ARC_V4_RECENT`, its kernel paths and buffers (-179 lines). Default
  output unchanged bit for bit (Qwen 35B / 27B with and without drafting, Gemma 26B).
- **Gemma 4 one-pass code removed** (-227 lines): its int8 attention paths, `gemv_glu` and its buffers, the fused
  GELU epilogues, `ARC_Q2_FUSE` / `ARC_Q2_ATT` / `ARC_Q2_KF32`; output bit-identical.
- **Server hardening (audit by DeepSeek, reviewed)**: a request with an `Origin` from another site gets 403 (a web
  page elsewhere could otherwise drive this no-authentication server; local pages and the server's own web UI, also
  opened from another device with `--host`, keep working; command-line clients send no Origin), CORS only for those,
  at most 64 connections, request heads up to 1 MB, an unknown `--host` is an error instead of every interface (IPv6
  literals and names accepted), and a bad option value (`--port abc`) is a message instead of a crash.
- **Sampled tool calls 4x faster**: constrained sampling with top_k > 1 sorted and tested the whole 248K vocabulary
  whenever the 512 most likely tokens held too few allowed ones (after every JSON key); it now stops when the rest
  could not be drawn (e^-20 below the best allowed token). 35B, as Pi samples: 4.8 -> 20.4 tok/s; a 1,240-token
  `write` call 24.3 (greedy 24.4). The same tokens as before in the seeded tests.

## 2026-10-20: the OpenCL engine removed; robustness fixes

- **Two-pass mode for Gemma 4 (`ARC_Q2=1`, opt-in, slow for now)**: every activation in two int8 passes (the value,
  then its rounding residual), the experts too, and the attention in float (f32 query and K, f16 V). KL against the
  f32 reference, 480-token code prompt: 26B 0.0985 -> 0.0045 (decode path 0.104 -> 0.0045), 12B 0.033 -> 0.0003,
  E4B 0.0010 -> 0.00003; drafters stay bit-identical, slots too. Speed work comes next (QUEUE F21.11).
  `tools/ref_forward` now has Gemma 4's per-layer embeddings (E2B / E4B).
- **Gemma 4 26B-A4B with its drafter** (Unsloth's `mtp-gemma-4-26B-A4B-it.gguf`, next to the model): 3 drafts per
  step; server answers of 400 tokens, code 18.8 -> 27.0 tok/s, Indonesian 19.4 -> 21.7.
- **Gemma 4 drafts verified bit for bit**: a verification pass ran several rows per attention launch with the keys
  split by the last row's position, so its logits were not those of decoding each token alone (26B: greedy text
  changed after 7 tokens; 12B / E4B logits up to 1.3 / 0.85 off). One row per launch now: bit-identical over 128
  tokens on the 26B, 12B and E4B, as fast or faster (12B 21.3 -> 23.2 tok/s with the drafter).
- Gemma 4 26B prompts: the experts' gate / up through `moe_rg` with a GELU epilogue (they were per tile because of
  the 704 -> 768 padding): 4K 451 -> 506 tok/s, 8K 405 -> 457; KL unchanged (0.0985 -> 0.0993).
- `tools/ref_forward` reads the 26B's package (its experts from the expert file) and simulates two int8 passes
  (`REF_Q2`, `REF_ATTQ2`): with the matrix inputs and the attention's q / k / v in two passes the 26B's KL would fall
  from 0.0985 to 0.0053 (QUEUE F21: the plan). `runz --dump-logits` also with `--mtp`; `vision_testz` with
  `ARC_PROF=1` prints the encoder's kernels.

- **The OpenCL engine is removed** (`bin\server.exe`, `bin\run.exe`, `src/engine.h`, `kernels/`, the OpenCL copies of
  the vision / audio encoders, `tools/run.cpp`, `bitcheck`, `test_gemm`, `vision_test`, `bench/gemm_bench`, the old
  `stable/` server). arcinferzero (`bin\serverz.exe`, `bin\runz.exe`), which matched its output bit for bit on every
  model, is the only engine: `arc-server -OpenCL` / `pi-arc --opencl` stop with a message, `-Zero` / `--zero` are
  still accepted, the launcher has no Engine field, `setup` builds serverz / runz / clinfo, `tests\run_tests.ps1`
  has no `-Engine opencl|both`. The micro-benchmarks read `zero\kernels`. `runz` now warns about a running serverz /
  runz (it looked for the old names).
- Slots and batches refuse misuse instead of corrupting state: a slot out of range or given twice, a batch over
  drafts not yet settled. A batch pass that throws binds the slot it started from again and changes no slot's
  position or pending drafts (they change once the pass is done); the server fails every request of that pass
  (requests waiting for it to lead their step no longer wait for good) and starts their conversations over. The
  estimated memory per slot equals the allocation exactly (`ARC_SLOT_BYTES=1` prints both; `runz --slots-check`
  and `tests\run_tests.ps1` fail when it counts less).
- MTP block + DFlash2: a step drafted by DFlash2 now also writes its token's row of the MTP block's KV cache; the
  MTP drafts after DFlash2 steps read stale memory there (output was always right; drafts depended on what the
  slot held before). Speed unchanged (35B / 27B, prose and code).
- A failed generation step (alone or batched) fails its request(s) and starts the slot's conversation over; a
  streamed request ends with an error event (`data: {"error": ...}`) instead of a cut stream, and a 500's message is
  escaped as JSON. Tested by `tests/fail_inject.ps1` (in `run_tests`): `ARC_FAIL_PASS=N` makes the engine's N-th
  verification or batched pass throw after its layers.
- QUASAR-QAT's Q4_0 files load (ids from their file names): the Qwen3.5 4B is about as accurate as Unsloth's
  UD-Q4_K_XL (perplexity 14.93 vs 14.83), its Gemma 4 E4B clearly worse than Google's QAT file (48.0 vs 30.4;
  llama.cpp the same). `serverz --list-models` marks mixture-of-experts files (`moe`), which `arc-server` uses for
  its engine line (Gemma 4 26B was described as dense).
- The expert cache's prefetch thread passes its errors to the caller instead of ending the process; the expert
  file is written to a `.tmp` and renamed only when complete.
- JSON nested more than 256 deep is a 400 (it overflowed the connection thread's stack); the build uses `/utf-8`.
- Saved conversations remember the MTP draft count and the slot layout (an older save is not reused).

## 2026-10-19: two conversations at once, Gemma 4 26B-A4B, Flash Next accuracy knob

- **Gemma 4 26B-A4B** (Google QAT Q4_0; arcinferzero, `pi-arc g26`): the dense FFN and 128 routed experts side by
  side, experts streamed from the SSD like the 35B's (gate / up from one tensor; GELU; the router in f32 on its own
  input norm; a scale per expert). Prompt 450 tok/s (4K), generation ~20 tok/s; KL 0.07 against the CPU reference
  (`tools/ref_forward` now runs its experts), the size of int8 activations' own effect. Images too: its vision
  encoder's 72-dim heads (`g4v_qkv_hd`) and std_bias / std_scale; the embeddings match `tools/gemma4v_ref.py` (cosine
  >= 0.999997; `bin\vision_testz.exe` writes them for arcinferzero). `--ctx auto` keeps no memory for an encoder it
  cannot run.
- The server prints why a model cannot load instead of stopping silently.

- **Conversation slots** (arcinferzero; `serverz --slots N`, `arc-server -Slots N`, `pi-arc --slots N`): the server
  holds N conversations, each with its own KV caches, DeltaNet / conv states, QSA keys, MTP / DFlash2 state and
  snapshots (`Engine::add_slots` / `bind`: the state buffers are re-pointed to the slot's memory, no copies).
  Requests in different slots take turns step by step by GPU time used, so two Pi sessions answer at the same time;
  a short question during another slot's 46K-token prompt: 49 -> 9.6 s. Logits bit-identical alone and interleaved
  (`runz --slots-check`: 27B, 35B with MTP and DFlash2, Flash Next with QSA); one slot unchanged.
- **Batched decoding for Gemma 4** too (26B-A4B: two answers at once 19.8 -> 26.2 tok/s); `--ctx auto` with slots on
  streamed MoE models aims at 128K in all and keeps at least 32K per slot (26B 2 x 32,768 instead of 2 x 8,192).
- **Batched decoding over slots** (Qwen dense and MoE): requests generating at the same time run their next tokens
  and drafts in one engine pass (`Engine::forward_batch` / `verify_batch`; every slot drafts in its own state, each
  settles its own drafts). Two answers at once: 27B 7.3 -> 10.5 tok/s together (prose), 11.6 -> 15.4 (code); 35B
  20.2 -> 24.7, 29.0 -> 30.7. Logits bit-identical to each slot alone; `runz --bench-batch N` times it (27B, no
  drafts: 2 / 3 / 4 slots 1.78 / 2.43 / 3.04x).

- `ARC_HC_F32` (arcinferzero, Flash Next prompts; `4` the default since 20 Oct, `0` the old single int8 pass): the hyper-connection mixers of prompt chunks with more
  precision. `4` takes the up projection's input as two int8 passes (values, then their rounding residual): KL
  against the f32 reference 0.0647 -> 0.0483, top token 324 -> 331 of 363, prompts 5-7 % slower. `1` f32 for both
  projections (KL 0.0369, about 22 % slower), `2` / `3` the down / up projection only. The default (int8) is unchanged.
- `tools/ref_forward` reads arcinferzero packages; `runz --kl-ref` reports top-token agreement.

## 2026-10-18: SSD expert prefetch on the copy engine, 35B chunks of 8192, drafter per model, long contexts

- **Deep expert prefetch** (arcinferzero, prompts of >= 2048 tokens): while the GPU runs a layer, a thread reads every
  missing expert of the next layer from the SSD and the GPU's copy engine copies them into their cache slots; the
  kernels wait on an event. Flash Next prompts 4096 tokens 107 -> 166 tok/s, 9000 116.9 -> 144.5, 32K 131.7 -> 162.6;
  35B 32K at ctx 131K 488.6 -> 557. Logits bit-identical; 56 regression runs (small caches, simulated GPU
  out-of-memory, 40 prompts in a row) identical. `ARC_XCOPY=0` turns it off.
- **Qwen3.6 35B prompts in 8192-token chunks** (streamed MoE): 32K prompt 533 -> 604 tok/s, 128K 306 -> 324,
  generation about the same (ctx 262K; expert cache 81 -> 77 %).
- **Drafter per model** in Pi's `/model` and `pi-arc`: `<id>-nodf` drafts with the MTP block only, `<id>-df` with
  DFlash2 only (the MTP block is not loaded: 27B context 69,632 -> 94,208). 35B: Python code fastest with `-df`
  (49.9 tok/s), Indonesian with `-nodf` (21.9). `--draft auto|mtp|dflash` for the server and `runz`.
- `--v4`: a 4-bit copy of V for generation, opt-in (35B at 250K depth 10.6 -> 11.5 tok/s, KV +25 %); the
  automatic context gives the 35B and Flash Next 131,072 tokens; Flash Next's QSA scores 8 rows per work-group
  (125K prompt 78.6 -> 123.4 tok/s).
- Fixes: a server switching models now keeps one Level Zero context (the new model used the old context's copy
  list, events and staging buffer); the expert prefetch thread's read errors no longer end the process; GPU
  out-of-memory during a prefetch is handled; numeric `ARC_*` knobs that divide are kept >= 1; `/fp:precise` for the
  accuracy tools.
- `scripts/hf-download.py` keeps trying until a download is complete (a router that drops out is waited out), with
  no speed limit by default and several files per command.
- Docs: [docs/before-after.md](docs/before-after.md) (every change with its numbers before and after, accuracy and
  consistency), a new README overview.

## 2026-10-16 (night): DFlash2 block drafter for Qwen3.8 27B

- `--dflash DIR` (runz, serverz) loads a z-lab DFlash2 drafter (z-lab/Qwen3.8-27B-DFlash2): 5 layers fed by the
  target's hidden states after layers 5 / 19 / 33 / 47 / 61 (fc + norm into a context K/V ring of 4096 positions,
  attention window 2048), a block of 8 rows [token, mask x 7] per draft with two-tap grouped dynamic convolutions
  around attention and MLP, the target's output head and the candidate selector (top 16, greedy bilinear path).
  Weights BF16 -> Q8_0 on the GPU (~1.9 GB), selector codebooks read from the mapped file.
- With the model's MTP block also loaded (the default with `--dflash`), each step picks the drafter: DFlash2 while
  its recent accepted drafts per pass stay >= 2 (`ARC_DFL_MIN`), else the MTP block (3 drafts), with a DFlash2 step
  every 8th to re-check. `ARC_DFL_P` (default 0.3) drops a DFlash2 path's tail below that probability.
- 27B, greedy, answers identical to plain decoding: Python code 4.85 -> 11.5 tok/s (MTP alone ~8.9; 89 % of drafts
  taken, 6.9 tokens per main-model pass); Indonesian prose 4.67 -> 5.6 (MTP alone 5.8-6.3; DFlash2 takes ~11 % of
  its drafts there: its training data is mostly English and code).

## 2026-10-16 (evening): Qwen3.8 Flash Next on arcinferzero

- New architecture `qwen4exp` (Qwen3.8 Flash Next, ISTA-DASLab GSQ-RCO IQ3_S, split GGUF of 2 parts) in arcinferzero:
  4 hyper-connection streams with their mixers before every block, Gated DeltaNet with a sigmoid output gate, gated
  attention, 512-expert MoE (10 active) streamed from the SSD with 640-wide experts (down rows padded to 768), the
  PLE n-gram block (rows read from the 26.8 GiB table in part 2 per token, its conv history kept with the recurrent
  state) and QSA sparse attention (indexer, pooled block keys, top 512 blocks per query; dense below ~2K tokens).
- Accuracy against the CPU reference (`tools/ref_forward`, which now covers QSA and dumps per-block residuals):
  short chat prompt KL 0.0014 ("Jakarta" 0.92 vs 0.93). On a 337-token raw text the KL is 0.15, the same as the
  reference with int8 activations (0.13): this model is more sensitive to int8 activation quantization than the
  others (every matrix group adds 0.02-0.10).
- Speed (first numbers, 32 GB laptop, expert cache 7.9 GiB = 12 %): generation ~4 tok/s, short prompts 3-6 tok/s
  while the cache is cold. The expert file (56 GB) is written once on the first start (~9.5 minutes).
- Expert cache: with more than two record sizes (Flash Next has 5 type mixes) one pool of the largest record serves
  every layer; separate pools each needed a whole layer and ran out of GPU memory.
- `src/quants.h`: Q8_0 rows whose length is not a multiple of 256 dequantize fully (the CPU reference read only the
  first 512 of 640 values of Flash Next's last shared expert).
- 27B and 35B logits unchanged (bit-identical).

## 2026-10-16 (afternoon): extra model folders, kernel timings on Level Zero

- Models can live on another drive: `%LOCALAPPDATA%\arcinfer\model-dirs.txt` (one folder per line) or
  `ARC_MODEL_DIRS` (`;`-separated) adds folders in the Hugging Face cache layout or with `.gguf` files directly in
  them. The Hugging Face cache is searched first, so a model kept in both places still loads from there.
- `runz --prof-gen` on arcinferzero now reports per-kernel times (Level Zero kernel timestamps; before: 0 ms).
- `zero/page_probe.cpp`: GPU page size and random-read speed by span (2 MiB pages, ~4 MiB GPU cache, random 256 B
  reads slow down above ~1 GiB; the Level Zero virtual-memory API is refused on this Windows driver).

## 2026-10-16: arcinferzero is the default engine; MTP up to 7 drafts

- `arc-server`, `pi-arc` and the launcher start arcinferzero (Level Zero) by default; `--opencl` / `-OpenCL` (launcher:
  Engine "arcinfer") runs the OpenCL server as before. `--zero` is still accepted. Tested the night before: identical
  logits to OpenCL for every model (35B with the same prompt chunking), images and audio identical (E4B, 12B, 9B),
  every API format, Pi, tool calls, MTP identical to plain decoding.
- MTP drafts up to 7 on arcinferzero (`--mtp-drafts 1..7`): a verification pass writes its DeltaNet states to a second
  buffer and keeps its inputs; rejected drafts are undone by replaying the recurrence over the accepted tokens (one
  state copy instead of one per draft, no 150 MB copies per step). Default drafts: 35B 1 -> 3 (23.9 -> 26.1 tok/s),
  4B 2 -> 3 (22.9 -> 24.8); 9B 2, 27B 3 (5 and 7 are not faster yet: each draft runs the MTP block with the full
  output head).
- Multi-token GEMVs (verification of 3..7 drafts) load each token's activations where they are used instead of
  holding all of them in registers: 4-7 drafts no longer spill (27B, 5 drafts: 3.8 -> 9.2 tok/s).
- Qwen3.6 35B decode attention: attn_dsplit (4 q heads per sub-group, dims split over 4), 1.16 -> 0.94 ms per layer at
  64K; verification rows stay bit-identical to single-token decoding (fixed key splits, per-row P bound).
- Gemma kernels without register spills: attention prep with the large register file and its norm / RoPE work in
  pieces of 8 (8.8 KB -> 0 per thread), the post-attention / post-FFN norm sized to the model (3.7 KB -> 64 B);
  identical logits. E4B prompt 2K 733 -> 827 tok/s, 16K 571 -> 625; 12B 271 -> 289, 218 -> 228.
- Fixes: constrained JSON / tool calls no longer allow a comma after the last allowed key (a `json_schema` answer
  dead-ended as `{"name": "x", "age": 34,`); `/api/tags` lists the loaded model with `--no-swap`.
- `arc-server stop` waits for the process to end plus 5 s: a server started while Windows was still releasing the
  previous one's memory sometimes ran at half speed for its whole life. The server and runz opt out of Windows power
  throttling (EcoQoS) as a precaution (no effect measured).
- Diagnostics: `ARC_ZE_KPROPS=1` prints each kernel's spill and its build options; `zero/grf_probe.cpp` (also
  `grf_probe FILE.cl KERNEL "OPTIONS"`: one kernel's spill); `runz --bench-pp` prints the time of each generation step
  (min / median / max) and takes `--prof-gen`; `ARC_CONV_GRF=256` (experiment: no spill, not faster).
- `ARC_DRAFT_VOCAB=N` (off): the drafts' output head over the first N token ids only; faster for English code, slower
  for Indonesian (its tokens lie beyond 65536).

## 2026-10-15 (night): Level Zero tests, Qwen tool-call constraint, saving the held conversation

- Constrained tool calls also for Qwen's XML format (`<tool_call><function=..><parameter=..>`): the function and
  parameter names are the tool's own, every required parameter is there before `</function>`, non-string values are
  JSON of their schema type, string values cannot contain `</parameter>` / `<parameter=` (the parser would cut them
  there). Qwen: only after the reasoning (it never calls tools inside it). Gemma stress test (E4B, temperature 1.3, a
  long edit forced through tool_choice): 2/10 well-formed calls without the constraint, 9/10 with it.
- `POST /sessions/save`: the held conversation goes to the session cache and the call returns once it is on disk;
  `arc-server stop` / `restart` call it first, and the server does it before a model switch, so continuing that
  conversation afterwards loads it instead of processing it again.
- `ARC_LOG_TOOLCALLS=file`: every answer that writes a tool call is appended as a JSON line (raw text, parsed calls,
  tokens the constraint corrected), to see what a model wrote when a call fails.
- Fix: `logprobs` sent tokens that are part of a UTF-8 character as raw bytes, making the JSON invalid; the text is
  now valid UTF-8 (U+FFFD for a partial character), `bytes` keeps the exact bytes.
- Web UI compaction: the summary request asks for a list that copies every specific item exactly (temperature 0);
  with the first wording Qwen 4B dropped one of seven code words, now none.

## 2026-10-15: web UI compaction

- `--preserve-thinking` (server; `pi-arc --preserve-thinking`, `arc-server -PreserveThinking`): Qwen3.6's template
  option, earlier turns keep their reasoning in the prompt (requests can set `chat_template_kwargs.preserve_thinking`).
  The prompt then only grows, so a new message reuses the whole cache; the context fills sooner. Only for models
  whose template has the option (Qwen3.6 35B); Qwen3.8 27B always keeps the reasoning.

- Qwen: a third recurrent-state snapshot at the start of the assistant turn that follows the user's last message.
  Qwen's chat template drops the reasoning of earlier turns once the user writes again, so every new message in a
  Pi session diverged right after the previous user message and was processed again from the end of the system
  prompt; now only the last turn is processed again. In `server-new.exe` until tested on the GPU.

- Constrained tool calls (Gemma 4; `tools/tool_constraint.h`): while the model writes a tool call, only tokens that
  keep the call well formed and fitting the tool's parameter schema are drawn: required arguments cannot be left
  out (Pi's edit without `path`), keys are the tool's own (no code as a key, no `edits` inside an edit), strings use
  `<|"|>`, enum values and integers are respected, and the call ends with `<tool_call|>`. A call that is already well
  formed is sampled exactly as before. The request log shows "tool call: N of M tokens corrected" when the
  constraint changed something; `ARC_TOOL_CONSTRAINT=0` turns it off. In `server-new.exe` until tested on the GPU.

- The disk session cache is on by default (16 GB; `pi-arc --session-cache 0` turns it off): a Pi conversation that
  another session or the web UI pushed out of the GPU is loaded from disk in seconds instead of processed again.

- The web UI shows the context the conversation uses ("context 12.3K / 40.9K") and compacts it: when the next
  request would nearly fill the context, or the server answers `exceed_context_size_error`, the earlier messages are
  summarized by the model (thinking off, the cached prefix reused) and the conversation goes on with that summary
  plus the latest exchange. A history too long to summarize at once is summarized in parts. The Compact button does
  it on demand; Stop cancels it and keeps the conversation. The old messages stay on screen, dimmed, with the
  summary under "Earlier messages compacted".

## 2026-10-15: the full API (OpenAI, Anthropic, Ollama formats), structured output, one server source

- One server source: `zero/serverz.cpp` is `tools/server.cpp` built with `ARC_ZERO` (Level Zero engine, its own
  data folder `%LOCALAPPDATA%\arcinfer\zero`); `setup.ps1` builds both, and `runz`.
- Sampling: `frequency_penalty`, `repeat_penalty` / `repeat_last_n`, `logit_bias`; `logprobs` / `top_logprobs`;
  `n` > 1 (without streaming).
- Structured output: `response_format` `json_object` / `json_schema` constrains sampling with a JSON-schema prefix
  checker (`tools/json_constraint.h`), so the answer always parses and fits; `tool_choice` `required` / a named
  function starts the answer with a tool call.
- Other formats on the same handler (`tools/api_compat.h`): OpenAI `/v1/completions` (raw prompt) and
  `/v1/responses`; Anthropic `/v1/messages` (+ `count_tokens`); Ollama `/api/chat`, `/api/generate`, `/api/tags`,
  `/api/show`, `/api/ps`, `/api/version`; `/v1/audio/transcriptions` and `/translations` (Gemma 4 audio).
- `tests/test_api_compat.cpp`: 44 CPU-only checks of the JSON checker and the request translation (all pass).
- Launcher: the API address for each format with a Copy button. `pi-arc --zero` / `--no-stream`, `arc-server -Zero`
  / `-NoStream`; startup messages name the engine.
- Not yet: `/v1/embeddings` (needs an embedding model architecture the engine does not have).

## 2026-10-14: arcinferzero: Qwen3.6 35B with its experts streamed from the SSD (Level Zero)

- New engine in `zero/` (arcinfer itself is unchanged): `zero/clrt.h` runs arcinfer's OpenCL kernels under Level
  Zero (native binaries from the shared kernel cache, USM buffers). Same results bit for bit, faster: 35B TTFT 6.45 ->
  4.07 s, generation 16.9 -> 18.3 tok/s; load 4.3 -> 2.3 s (4B).
- Routed experts live in `%LOCALAPPDATA%\arcinfer\zero\<model>-<id>.experts` (GPU block form, one 4 KB-aligned record
  per expert; made once from the GGUF, 15.1 GB / 144 s for 35B; remade when the GGUF changes; may be deleted) and are
  read with unbuffered I/O (no Windows file cache) into an LRU cache on the GPU. The expert kernels take each
  expert's address from a table (`-DXCACHE`); prompts use the back of the LRU list as their transient area and read
  the next layer's missing experts on a thread while the GPU works; the cache's contents are saved (`.lru`) and loaded
  again at start (10.6 GB in ~6 s).
- Cache size: automatic so the process stays within RAM - 14 GiB (Windows) and the GPU share - 1.4 GiB;
  `--expert-cache-gb`, `--expert-cache-pct`, `--windows-reserve-gb`, `--no-stream`. When the GPU runs out of memory
  anyway (the share is shared with every program), the cache gives back 1 GiB and the launch is retried.
- Qwen3.6 35B at 262K context, 4096-token chunks: MTP 22.2 tok/s (cache 79 %, hit 97.6 %), without MTP 19.3 tok/s,
  time to first token 3.3-3.5 s for 2,216 tokens (arcinfer: 4.1-6.5 s at 40K context); output identical to arcinfer.
  With images and MTP together: 262K context, cache ~70 %.
- `bin\runz.exe` / `bin\serverz.exe` (build `zero\runz.cpp` / `zero\serverz.cpp`); `arc-server -Zero`,
  `pi-arc --zero` and the launcher's Engine field choose it; without them the usual arcinfer runs.

## 2026-10-14: Qwen3.6 35B images; projectors that leave too little context are opt-in

- Qwen3.6 35B-A3B reads images with Unsloth's `mmproj-BF16.gguf` (Qwen3-VL, 27 layers, 72-dim heads): text in a
  1920x1080 screenshot quoted exactly; 1,008 image tokens encoded in ~3 s (~60 s the first time: kernel compile).
- `--ctx auto` now counts the image encoder of MoE models too (it reserved nothing). For 35B the encoder (~1.1-1.3 GB)
  leaves only 4,096 tokens at 18.3 GiB, so a projector that cuts a model's auto context below 16K (to less than
  half of it) is no longer part of the default variant: `35b` stays MTP without images (40,960 tokens), images go
  through `35b-vision`. Other models keep their variants.

## 2026-10-14: launcher window, GPU memory by part, monitoring

- `arc-launcher.cmd` / `scripts/arc-launcher.ps1`: a window with every model and variant (MTP, images, automatic
  context, GPU memory at that context, compatibility), how the automatic context was counted for the selected one,
  a field for every server option, and the running server's state, GPU memory by part, requests and speeds. Start /
  Stop go through `arc-server`; the server keeps running when the window closes. Every field starts at the selected
  model's best value (`--list-models` "defaults": chunk, MTP drafts, image tokens, ...); changed fields are marked
  and are the only ones passed on; "Set as default" saves them and the default model, "Reset options" clears them.
- `arc-server.ps1`: every server option (`-MtpDrafts`, `-ThinkBudget`, `-ImageMinTokens` / `-ImageMaxTokens`,
  `-BudgetGb`, `-AttnF32`, `-NoPrefixCache`, `-PrefixCacheGb`, `-NoSwap`, `-ListenHost`, `-SessionDir`); a running
  server is restarted when one given differs (a plain `start`, as pi-arc does, keeps it).
- The engine counts its GPU memory by part (weights, MTP block / drafter, working buffers, context); `server.exe
  --list-models` gives each variant's counts as `--ctx auto` used them ("memory": device, kept free, snapshots,
  encoders, weights, mtp, buffers, context, context per 1K tokens), `/props` the loaded model's ("memory") and
  monitoring ("stats": requests, busy, filled context, the last request's timings). `/props` reports audio when the
  model has an audio encoder (it said false). The ctx-auto cache key carries layout version m9.

## 2026-10-13: Qwen3.6 35B: prompt experts through the int8 GEMM, MTP, more context; Qwen prompt attention

- MoE prompt chunks of >= 1152 tokens run the experts through the int8 GEMM (kernels/gemm.cl `MOE_TILES`): per group
  of 64 experts the raw rows are decoded to W8, then one GEMM over that group's slot tiles. Qwen3.6 35B UD-Q3_K_M,
  2048-token prompt: 476 -> 642 tok/s; per-layer outputs equal to the per-tile kernels (differences ~1e-7).
- `decode_w8_sl`: whole rows (up to 16 superblocks) are copied to local memory with coalesced loads, then decoded
  from there (types without mins). IQ3_XXS 1038 -> 518 ms, IQ4_XS 433 -> 303 ms per 2048-token chunk; Q8_0 / Q4_0
  use their vector block decoder (`decode_w8_vb`): Q8_0 211 -> 72 ms.
- MoE buffers share memory with buffers only used in the attention / DeltaNet half of a layer (expert activations
  over z_, expert outputs over conv_out_ / o_ / qrope_): 167 MB. Automatic context: `35b` 86K -> 102K (94K before
  the GEMM staging), `35b-s` 217K.
- Single tokens: DeltaNet qkv + z (+ alpha / beta when Q8_0) stacked into one GEMV (views, nothing stored twice).
  35B 19.2 -> 19.8 tok/s, 27B 4.75 -> 4.8-5.0, output identical; 9B unchanged (qkv / z types differ in most layers).
- MTP for Qwen3.6 35B (Unsloth's MTP repository, `35b-mtp`): MoE in the MTP block, Q3_K on the GPU (decode32), expert
  types with mins (Q4_K / Q2_K / Q5_K) in the expert kernels (activation sums computed in the kernel). Output
  bit-identical to plain decoding; 19.7 -> 22.3 tok/s (83 % of drafts accepted), prompts -3.4 %, automatic context
  40,960 (`35b-mtp-std`: 98,304). MoE models default to 1 draft per step (1 and 2 equally fast; one DeltaNet state
  copy less). Verification rows of models whose single token takes `attn_decode` (35B: 2 kv heads) now take it as
  well, row by row: `attn_split` split the keys differently and MTP output drifted after ~40 tokens of a 2K prompt.
- Qwen prompt attention (`attn_q8`): 4 q heads per sub-group where the GQA ratio allows. 21,590-token prompt:
  35B 9.4 -> 8.4 s, 9B 8.2 -> 7.0 s of attention, same output; 27B (6 q heads per kv head) unchanged.
- Server: Qwen3-VL projectors also load for MoE models (a projector whose output width does not match the model is
  refused); no 35B mmproj was available to test with.
- tools/bitcheck: residual stream per layer and logits of single-token vs 2-token passes and of the MTP flow
  (draft, verify, reject / accept); tools/ref_forward reads standard GGUF experts.
- Tried and left off: Q8_0 GEMV through `gemv_v` (slower), down + combine fused for single tokens (212 vs 211 ms),
  `attn_ps` for Qwen shapes (slower), Q4_0 requantization of the MTP block's experts (replaced by native Q3_K / Q4_K).
- The ctx-auto cache key carries layout version m8.

## 2026-10-13: Qwen3.6 35B: both Unsloth files selectable, router + shared expert in one GEMV

- `35b` = UD-Q3_K_M (IQ4_XS down experts; automatic context 94,208), `35b-s` = UD-Q3_K_S (204,800); both in Pi's
  /model (several files of one repository are named with their file), and the server switches between them.
- MoE layers keep the router rows (padded to 384) and the shared expert's gate and up rows in one Q8_0 buffer:
  a single token runs one GEMV over the 1,408 rows instead of three small ones (each paid a launch's fixed cost);
  the three matrices are sub-buffers of it for prompts, so nothing is stored twice. Qwen3.6 35B UD-Q3_K_M
  generation 17.4 / 17.8 / 18.5 -> 18.2 / 18.8 / 18.8 tok/s (alternating runs), output identical.
- Tried and left off: split-K GEMV for matrices with few rows (`ARC_SPLITK`): 512-row matrices 10-15 % faster,
  larger ones slower, no gain overall; per-type GEMV rows / kernels tuned on single repeated matrices: no gain in
  the model (Qwen3.8 27B). Qwen3.8 27B with its MTP block measured 4.5 -> 7.9 tok/s on code (2 drafts, 91 %
  accepted).
- The ctx-auto cache key carries layout version m4.

## 2026-10-13: memory: Q8_0 stored once, encoders reserved by --ctx auto; `35b` alias for Unsloth's GGUF

- Q8_0 matrices keep their repacked GEMM copy only with resident weights of a dense model; MoE models and
  just-in-time models decode the raw rows into the same form per prompt chunk (decode_w8, PER32). Qwen3.6-35B-A3B
  UD-Q3_K_S: GPU 16.47 -> 15.04 GiB, load 62 -> 28 s, automatic context 61,440 -> 208,896 tokens (a 24K-token prompt
  at 356 tok/s); prompts ~4 % slower (decoding per chunk), results identical.
- `--ctx auto` keeps the GPU encoders' memory free (weights + buffers for the largest image / a 30-second clip; they
  upload on first use and were not counted): Qwen3.5 9B 217,088 -> 143,360 tokens (~1.4 GB for the vision encoder at
  2048 image tokens), Gemma 4 E4B unchanged at 131,072 with 1.6 GB kept. The ctx-auto cache key carries an engine
  memory-layout version ("m2"), so stale contexts are computed again.
- `qwen3.6-35b-a3b` / `35b` (`pi-arc 35b`) also name Unsloth's `Qwen3.6-35B-A3B-UD-Q3_K_S.gguf`.
- Qwen3.5 9B vision attention (72-dim heads): q read again per key tile instead of held in registers (spills
  295 -> 164); speed unchanged at ~1.9 TFLOPS (64-dim heads: 2.8). The compiler keeps 128 registers per thread for
  this kernel despite -cl-intel-256-GRF-per-thread; going further needs another kernel layout.

## 2026-10-12: GEMV bandwidth, Qwen3.5 9B images, Qwen3.6-35B-A3B from standard GGUFs

- GPU raw forms regrouped for aligned vector loads: Q8_0 (the 8 scales first; GEMV 37 -> 77 GB/s), IQ2_XXS /
  IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S (the f16 scale moved behind the quants; IQ2_XXS 27 -> 60, IQ3_XXS 41 -> 62,
  IQ3_S 61 -> 66 GB/s); `gemv_v` vector decoders for the codebook types where faster. Token generation, share of
  the measured ~75 GB/s: Qwen3.5 4B 77 -> 79 %, 9B 83 -> 86 %, Gemma 4 E4B 76 -> 81 %, 12B 80 -> 82 %, Qwen3.8 27B
  65 -> 72 % (4.3 -> 4.7 tok/s). All regression tests pass.
- Qwen3.5 9B images (head size 72, width 1152): `vit_attn_rows` / `vit_qkv_rope` take the head size as a build
  option (72-dim heads read K / V with interleaved sub-group block reads: 6.0 -> 1.6 s of attention for a 1222-token
  image), a LayerNorm for any width; 0.38 % from the f32 reference (tools/vision_test.cpp, generalized).
- Qwen3.6-35B-A3B from standard GGUFs (Unsloth UD-Q3_K_S: IQ3_XXS / IQ3_S / IQ4_XS experts): `moe_gateup_q` /
  `moe_down_q` (kernels/decode.cl) on the experts' raw rows, each decoded weight serving a tile of 16 slots;
  generation 17-18 tok/s, 2048-token prompts 473 tok/s (150 with 8-slot tiles re-decoding per tile), automatic
  context 61K at 17 GiB. Prefill and token-by-token agree (top-1 0.9718 / 0.9712).

## 2026-10-12: Google's Gemma 4 QAT models (Q4_0), E4B images and audio on the GPU

- **Q4_0** weights (Google's QAT GGUFs): the GPU raw form regroups each 8-block superblock (8 scales, then the
  16-byte nibble groups, same 144 bytes) so every block is one aligned vector load. Token generation reads them in
  `gemv_v` / `gemv_mt_v` / the fused `gemv_glu` at 66-73 GB/s (bit-identical to `gemv`, ~1e-7 from the CPU
  reference); prompts decode them losslessly into the GEMM's native Q8_0 form (per-32 f32 scales; there is no such
  W8 variant: code 104 was read as per-16 + mins). Google Gemma 4 12B: 9.1 tok/s (85 % of the measured bandwidth),
  17-20 with the drafter; KL 0.0206 vs its f32 reference, greedy = llama.cpp's. E4B: 20.9 tok/s, 26.8 with the
  drafter, prompts 788 tok/s.
- Google's GGUFs omit `attn_k_norm` on shared-KV layers (they compute no K): optional there.
- Google's chat template (2026-07-09) concatenates adjacent string literals (`"a " "b"`), which minja cannot parse:
  the server crashed at start. Adjacent literals inside `{{ }}` / `{% %}` are now joined first; renders identical
  to jinja2 (tests/test_chat_jinja.py, new tests/data/gemma4_google_template.jinja).
- **E2B / E4B images** (mmproj gemma4v, src/vision_gemma4v.h): a 16-layer ViT on the GPU (f16 weights, f32
  activations, clamped linears, RMS sandwich norms, NEOX 2-D rotary, unscaled attention, 3x3 pooling), 0.11-0.17 %
  from an f32 numpy reference (tools/gemma4v_ref.py); a 1120-token image in 3.2 s. The FFN uses gelu_tanh as
  Google's config says (llama.cpp falls back to gelu_quick for these files). In the language model, image rows take
  the per-layer embedding of token 0 and stay causal (llama.cpp: E2B / E4B are always causal).
- **E2B / E4B audio** (mmproj gemma4a, src/audio_gemma4a.h): log-mel and the subsampling convolutions on the CPU, the
  12-layer conformer on the GPU; 7.2 s of speech encoded in 226 ms and transcribed word for word.
- `--image-min-tokens` / `--image-max-tokens` for Gemma 4 12B (default 1120..2048: small screenshots were read
  wrongly at ~140 tokens); Gemma models with an image projector keep one image per prompt step (`min_chunk`).
- Model list: projectors named `*-mmproj.gguf` (Google) are no longer listed as models; Qwen3.6-35B-A3B GGUFs
  without GSQ experts are listed as unsupported (they failed to load). setup.ps1 / docs: g12 and e4b now download
  Google's QAT files plus Unsloth's drafters (copied next to the model).
- `run.exe` prints the weight bytes the GEMVs read per token and the resulting GB/s.

## 2026-10-12: Gemma 4 12B reads small text in images (1120..2048 tokens per image)

- Gemma 4 12B images now become 1120 tokens by default (`--image-min-tokens` default 1120, was 70 as in
  llama.cpp): its encoder turns each 48x48-pixel patch into one token with a single linear layer, so a ~550-pixel
  screenshot became ~140 tokens with ~10-pixel text per patch, and the model misread words ("BORENK", "AEROWR") and
  invented numbers in a spec table. Scaled up to 1089 tokens it read both test screenshots exactly (five 5x3
  tables, part numbers, prices). Large images may now use up to 2048 tokens (`--image-max-tokens` default 2048,
  was 1120, the most Gemma 4 was trained with); at 2025 tokens it still read the logo and the 4x-upscaled table
  screenshot exactly. Cost: 1120 tokens ~0.7 s encoder (CPU) + ~7 s prefill; 2025 tokens ~1.5 s + ~11 s.
- `--image-min-tokens` / `--image-max-tokens` apply to Gemma 4 12B too (before: Qwen only); scaling up no longer
  rounds past the maximum.
- Image placeholder ids in the prefix cache include the token count, so a saved conversation whose image was
  encoded with other limits is not matched against the new image tokens.

## 2026-10-12: Qwen3.5 9B keeps its decoded weights (short prompts ~4x sooner)

- `--ctx auto` now also chooses whether the decoded int8 (W8) weights stay on the GPU: they do when that still
  leaves at least min(128K, trained) tokens of context; otherwise they are decoded just in time, with the largest
  context, as before. Before, a fixed 9 GB budget decided, so the 9B (raw + W8 12.4 GB) decoded every matrix again
  on every request. Qwen3.5 9B profile (11,240-token prompt, 27.4 s): GEMMs 76 % at ~7.7 TOPS (the kernel's
  practical ceiling; its Q6_K per-16 matrices cost only ~4 % more than the per-32 ones, not worth requantizing),
  decoding 1.4 s. Resident: 83-token prompt 1.05 -> 0.27 s to the first token, 11K prompt 27.4 -> 26.6 s; context
  262,144 -> 217,088 at 18.3 GiB (17.0 GiB used). The other models keep their mode and context (4B, E4B resident;
  12B, 27B just in time: resident would not fit). An explicit `--budget` keeps the old rule.
- The `ctx-auto.txt` cache key now includes this choice (before, a `--budget` run reused a context computed for
  just-in-time weights: the 9B with resident weights then took 17.8 GiB).

## 2026-10-12: image input for Qwen3.5 4B (in Pi, the web UI and the API)

- Qwen3.5 4B reads images: its `mmproj-F16.gguf` (Qwen3-VL projector) is found next to the model and runs on the GPU
  (`src/vision_qwen3vl.h`). `--list-models` and Pi's model list mark it `text, image`; Pi's `read` tool, the web
  UI's Media button and OpenAI `image_url` parts work. Checked in real Pi: it read the text of a test image exactly
  ("HELLO 42") and described a photo correctly (ship, terminal and crane names), 2,320-token prompt with two images
  in 2.2 s.
- Encoder precision: with the language model's int8 GEMMs the encoder drifted 10-23 % from an f32 CPU reference on
  photos. A CPU emulation of each rounding (`vision_test`, `VT_EMU`) showed every layer's int8 activations
  contributing, and int8 attention a further 7-9 %. The encoder now runs f16 weights with f32 activations
  (`vit_gemm_f16`, 2.4 TFLOPS) and f32 attention: 0.2-0.5 % error, worst token cosine 0.999. A typical image
  (~250 tokens) encodes in ~0.4 s, a full-size 1080p screenshot (1008 tokens) in ~2.3 s; the first image after a
  start also uploads the encoder (~3 s).
- Language model: M-RoPE (Qwen3-VL interleaved sections 11/11/10): image tokens get (t, h, w) = start + (0, row,
  column) of the merged-token grid, and the text after an image runs max(grid w, h) positions on instead of the
  token count (`Engine::rope_shift`, per-row positions in `attn_prep`). Text-only output is bitwise unchanged
  (regression tests: same KL to 5 decimals).
- `/v1/models` also carries llama-server's own list: a `models` array whose `capabilities` hold `multimodal` for
  the models with an image encoder (next to OpenAI's `data` with `capabilities`, `input_modalities`, `type: vlm`),
  for clients that treat arcinfer as a llama.cpp server.
- Encoder attention: one query row per lane (SIMD8) with q and the accumulators in registers, K / V rows broadcast,
  4-key tiles, native_exp (`vit_attn_rows`): 1008-token image 1118 -> 588 ms (2.7 TFLOPS), 4096 tokens 36.1 ->
  15.3 s, 2048 ~11 -> 5.0 s; error against the f32 reference unchanged (0.2-0.6 %).
- Images are scaled to 256-2048 tokens (32x32 pixels each; `--image-min-tokens`, `--image-max-tokens`): at 1024 a
  6750-pixel logo was misread ("Logan" for "Logam", llama.cpp at 1024 too), at 2048 read right (~8 s to encode). Not yet:
  Qwen3.5 9B (its encoder is 1152 wide with 72-dim heads), Gemma 4 E4B, the 12B's encoder on the GPU.

## 2026-10-12: just-in-time weight decoding 2.7x faster (27B prompts); GEMM measured against its ceilings

- `decode_w8_sb` (the W8 conversion of models whose weights do not stay decoded, e.g. Qwen3.8 27B) loads each
  superblock into registers with vector loads and decodes it from there, and is now used for every type. The
  per-32-block kernel used for IQ3_S / IQ3_XXS / IQ4_XS read global memory byte by byte. 27B, 11,240-token prompt:
  those three types 5.8 -> 2.2 s (all decoding ~6.3 -> ~2.6 s, ~3.5 % of the time to first token). The prompt
  logits are bitwise identical (6,615-token prompt; `ARC_W8_SB=0` selects the old kernel). It also shortens model
  loads that decode at load time (E4B).
- `run --dump-logits` writes the prompt's logits too; `ARC_PROF_W8TYPE=1` profiles decoding per weight type.
- GEMM, measured in isolation (new `bench/gemm_w8_bench`, 27B shapes, bitwise comparison with the original):
  W8 with per-32 scales 8.3-8.6 TOPS, per-16 7.1; no-load ablation 9.7, no loads and no scale epilogue 11.0, against
  13.2 TOPS for signed DP4a with a broadcast operand (`peak_ss_bc_a`; the 7.1 TOPS `peak_dp4a_bcast` is the slower
  signed x unsigned form). Tried and not kept: a software-pipelined chunk loop (identical results, 7.0 TOPS: it
  loses the unrolled superblock), 32 tokens per sub-group (2.6 TOPS), 24-bit multiplies in the scale step (no
  change). In the model the 27B's GEMMs run at ~6.8 TOPS over a 100 s prompt: sustained heat, the per-16-scale
  types (about a fifth of its weights) and the kernels in between, not the kernel's shapes (all 8.3-8.4 alone).
  Experiment switches: `ARC_GEMM_DEFS`, `ARC_GEMM_TM`, `ARC_GEMM_WGY`, `ARC_GEMM_RG`.

## 2026-10-12: web UI follows the reply; Copy / Download on code blocks

- Every code block in a reply has **Copy** and **Download** buttons, above and below it (no scrolling to either end
  of a long block), and shows its language. Download names the file
  from the block's language (```` ```html ```` -> `code.html`, `py`, `js`, `ps1`, ...; `code.txt` when none). The
  copied / saved text is the code exactly as written (HTML special characters included).

- The chat view stays at the newest output whenever the thread grows (streamed text, the thinking box appearing or
  opened, images loading, tool calls, the stats line). Before, it only scrolled when a new piece of text arrived,
  and it pulled the view back down on every piece even when you had scrolled up to read. Now scrolling up (wheel,
  touch, scrollbar, PageUp / Home / arrow keys outside text boxes) pauses following at once and shows a "↓ Latest"
  button; scrolling back to the bottom, the button, or sending a message resumes it. Checked in the browser against
  the server: 0 px behind while following (also with the thinking box opened mid-stream), the view stays put while
  paused.

## 2026-10-12: Gemma 4 E4B generation 17 -> 21 tok/s (31 with the drafter), faster long prompts

Profile of one generated token (E4B IQ4_XS, short context): 56.5 ms of GPU time; the matrices (2.74 GB read per
token) would take ~37 ms at the 75 GB/s the iGPU reads. The IQ4_XS GEMVs ran at 44-65 GB/s, and ablations showed
why: without its memory loads the kernel still took 75-90 % of its time, i.e. decoding the 4-bit codebook indices
(byte-wise reads from local memory, a table lookup and shift / or packing per weight) cost as much as reading them.

- **`gemv_v` / `gemv_mt_v`** (`kernels/decode.cl`): each lane vector-loads its block's header and indices straight
  from global memory (no local-memory window, no barriers), and IQ4_XS's codebook comes from four local tables
  pre-shifted into byte 0..3, so a packed int8x4 word is four lookups ORed together (~8 -> ~4 instructions per
  weight). Used for IQ4_XS and for Q6_K output heads; Q4_K / Q5_K stay on `gemv` (their decoding is cheap, and there
  `gemv` was as fast or faster). gemv_bench, weights streaming from memory: E4B FFN gate 65 -> 70 GB/s, down 57 ->
  69, attention q 44 -> 67, output 48 -> 69; Q6_K output heads (E4B, Qwen3.5 4B) 66-67 -> 72 GB/s. Results are
  bit-identical to `gemv` / `gemv_mt` (new `GB_CMP` mode of `bench/gemv_bench`: every matrix compared bitwise).
- **`gemv_glu`**: Gemma's FFN for 1-8 tokens in one launch: gate and up rows of each 32-value block in the same
  work-group, then `gelu_tanh(gate) * up` quantized per 32 values in the epilogue (the same formulas as
  `swiglu_quant`), into a second activation buffer that the down projection reads. Replaces gemm_gate + gemm_up +
  swiglu_quant (two launches per layer fewer).
- `attn_prep_g` / `add_norm_quant`: vector loads for each lane's run of values (same arithmetic; ~5 % faster).
- Result, E4B on `bench/prompts/gemma-code160` (128 tokens, same session): 17.2 -> 21.2 tok/s without drafting,
  ~23 -> 30.7 tok/s with the assistant drafter (`run --mtp`; the drafter itself is unchanged); through the server
  with sampling (temperature 0.7) 30.9 tok/s. GPU time per token 56.5 -> 46.6 ms. The logits of 64 generation steps
  are bitwise identical to before (new `run --dump-logits F`; `ARC_NO_GEMV_V=1` / `ARC_NO_GLU=1` select the old
  path for such comparisons).
- **Long prompts**: Gemma 4 E4B's global layers (head size 512, 4 q heads per kv head) now use `attn_ps` (head dims
  split over sub-groups) like the 12B's, with 8 tokens per work-group: attn_q8 spilled 2 KB of registers there.
  `bench/attn_bench` at 13,921 tokens: 870 -> 619 ms per layer (same error against the CPU reference). E4B, 13,921-
  token prompt: time to first token 23.5 -> 21.8 s (591 -> 638 t/s). Not bit-identical (partial scores summed in
  another order): perplexity over 6 chunks of 4,096 tokens 88.44 -> 88.34.
- Prompt speed in context: E4B does ~27 % more arithmetic per token than Qwen3.5 4B (wider FFN, head-512 global
  attention); pp2048 789 t/s (Qwen 4B: 880).
- `tests/run_tests.ps1` (Qwen3.5 4B, Gemma 4 12B): all checks pass (Gemma KL 0.0188, greedy = llama.cpp, drafter
  and MTP output identical).

## 2026-10-12: pi-arc opens the model it started

- Fixed: pi-arc started Swift but Pi opened Gemma 4 E4B, shown with Swift's context (86,016). `last-model.txt`
  holds the path as `server.exe --list-models` wrote it, with mixed separators (`C:\Users\me/.cache/huggingface/
  hub\models--...`); arc-server compared it to the resolved path as text, found no model and started the file under
  a name made from the file name (`swift-...-iq3_s-mtp`). That name was not in `/v1/models`, whose first entry was
  then `gemma4-e4b`; pi-arc and arc-server took the first entry as the running model, so Pi was given
  `gemma4-e4b`, its list got the running context, and Pi's first request made the server switch to the E4B.
  - server: the scanned paths have one kind of separator; model files are compared as files
    (`std::filesystem::equivalent`), so the loaded model is listed first and marked `loaded` however its path was
    spelled, and a request for its catalog id does not load it again. A model file outside the scanned folders is
    listed first under the alias it was started with.
  - arc-server / pi-arc: model paths compared as full paths; the running model is the entry marked `loaded`.
- web_search on networks where DuckDuckGo is blocked (Indonesia): pi-unsloth-webtools searches DuckDuckGo and
  Startpage by default, and from here DuckDuckGo times out while Startpage returns nothing, so every search ended
  in "No results found" (or was cancelled while waiting). Yandex answers (5 results in ~1 s), so Pi's
  `settings.json` now has `"webSearch": {"engines": ["yandex", "startpage", "duckduckgo"]}` (Pi's `/search-config`
  changes it). Not an arcinfer change: the model's `web_search` calls were well formed.

## 2026-10-11 (late night): image input published per model

- `/v1/models` says per model whether it takes images, in the fields clients read: `capabilities` (llama-server /
  Ollama style: `completion`, `tools`, `vision`, `multimodal`), `architecture.input_modalities` (OpenRouter style),
  `type` (`vlm` / `llm`, LM Studio style), `modalities`; `/props` adds llama-server's `modalities` block. Before,
  only `/props` had a `vision` flag, for the loaded model only, so a client such as Unsloth Studio could not see
  that `gemma4-12b` reads images. Only models whose image encoder arcinfer runs are marked: Gemma 4 12B
  (`gemma4uv`). Qwen3.5 4B / 9B (`qwen3vl_merger`) and Gemma 4 E4B (`gemma4v`) ship an mmproj whose encoder is
  not implemented yet, so they stay text-only.

## 2026-10-11 (late night): Pi's edit streams; Pi's model list follows the disk

- Tool calls: array and object arguments now stream while they are generated, as the model's JSON text kept as
  written (`chat::json_prefix` cuts it where strict JSON can continue: never inside an escape, a number, a literal
  or a UTF-8 character). Before, only string arguments streamed, and Pi's `edit` (its whole change is the `edits`
  array) arrived in one piece at the end. Measured on Swift 1.5 Qwen3.8 27B: a 282-character edit arrived in 95
  pieces over 14 s instead of at once. If the model's JSON is not strict (e.g. a raw line break inside a string),
  the part already sent is closed and the parameter is repeated with the whole-response value; JSON readers take the
  last one, so Pi sees exactly what it saw before. `tools/tool_stream_test`: new cases (streams before the array is
  closed, non-strict JSON, numbers and literals), 20,000 random responses; regression tests pass.
- All of Pi's tools checked (pi-coding-agent 1.1 with pi-unsloth-webtools, pi-browser-control and MCP `codemode`:
  17 tools, their parameter types captured from Pi's own request): `tools/tool_stream_test` now calls each of them
  as Qwen writes it and checks the final types against the schema and that every long string / array value
  streams before its parameter closes (bash command, edit edits, write content, browser_type text, codemode
  code, ...); numbers and booleans arrive when their parameter closes. Boolean parameters also accept Python-style
  `True` / `False` (before: passed on as the string "True", which Pi's validation rejects).
- Live, Swift 1.5 Qwen3.8 27B with Pi's real tool list (one streamed request per tool, nothing executed): all 17
  tools give arguments that match their schema; long values stream (write: 282 pieces over 54 s, edit: 99 over
  19 s, codemode: 34, bash: 22). Before the boolean fix 5 of them failed: this model writes `True` for
  browser_navigate, browser_screenshot, browser_click, browser_type and browser_console_logs.
- `arc-server start` / `restart` bring Pi's model list up to date (they rescan the Hugging Face cache), also when
  the server is already running, so a deleted model leaves Pi's `/model` without running `pi-arc` (which no longer
  writes the list itself). Checked with a model deleted from a temporary cache.

## 2026-10-11 (late night): help for every option, README brought up to date

- Every command documents all of its options: `pi-arc --help` (aliases, `-c` / `-r`, setup, what happens to the
  caches when you continue a session, all server options and files), `arc-server help`, `bin\server.exe --help`,
  `bin\run.exe --help` (all 24 options; before: a one-line usage) and `setup.cmd --help` (new: steps, models,
  what it does not install). `--help` exits with 0 everywhere.
- `pi-arc --model <text>` (or `--model arcinfer/<id>`, as in Pi) chooses the model like `-Model`; before, it went
  to Pi next to the `--model` pi-arc sets.
- README: "Using Pi" rewritten (model choice and `/model`, contexts per GPU memory setting, `--ctx auto`, a table of
  what the server processes for each way of starting or continuing a session, Esc), the Pi commands, the server's
  model switching and `--list-models`, the prompt cache under "How it works", troubleshooting (compiler search,
  Windows slow after raising the GPU memory, the first session in a project), layout.

## 2026-10-11 (late night): system prompts kept per project folder

- Pi's saved system prompts are grouped by project folder, read from the `<cwd>` section of Pi's system prompt
  (`<folder>-<folder hash>-<prompt hash>-<tokens>.arcp`; the folder's spelling normalized, so `C:/X` and `c:\x` are
  one folder). Each folder keeps its 2 latest versions (an `AGENTS.md` edit or a Pi update replaces the oldest;
  two variants used in turn both stay), and other folders do not replace them; only the size limit below removes a
  folder's files, least recently used first. Before: the 8 used last per model,
  across all folders. Prompts without a folder (other clients): the 8 used last, as before. All models' files
  together stay under `--prefix-cache-gb` (default 8; least recently used first). Files saved before this are
  renamed into their folder's group the first time they are used (no reprocessing).
- Checked on an isolated 4B server: per-folder names, 2 versions per folder, other folders untouched, load after a
  restart (0.07 s), a pre-change file adopted, the size cap; and in real Pi (file named after its folder).
- Not changed: the session cache (whole conversations, `--session-cache`) stays separate and off by default. Only a
  request that starts with exactly the saved tokens can reuse a saved state, so a folder's cache can cover the
  system prompt its sessions share but not one session's conversation for another.

## 2026-10-11 (late night): one setup command

- `setup.cmd` (`setup.ps1`): checks the requirements (Windows, Intel Arc GPU, Visual Studio C++ compiler, Python,
  Pi; says where to get what is missing), builds `server.exe` / `run.exe` / `clinfo.exe` when missing or older than
  the sources (compiler output in `%LOCALAPPDATA%\arcinfer\build.log`, shown on failure), checks the GPU with
  `clinfo` (OpenCL 3.0, DP4a, sub-groups, GPU memory), downloads the chosen models (`-Models 27b,4b`, `all`, `none`,
  or asked; Gemma with drafter and projector; the 35B downloaded and converted, with the 4B for its tokenizer),
  installs `huggingface_hub` / `numpy` with pip after asking, connects Pi, and runs the regression tests with
  `-Tests`. Safe to run again: done steps are skipped.
- `build.ps1` finds the compiler with `vswhere` (any Visual Studio / Build Tools with `vcvars64.bat`;
  `$env:ARC_VCVARS` overrides) instead of a fixed path, and builds with `_CRT_SECURE_NO_WARNINGS` (no
  getenv / fopen deprecation notes).
- `install-pi.ps1` writes Pi's model list from `server.exe --list-models` (every model found, each with its
  context) instead of a fixed list with fixed contexts; `scripts\pi-models.ps1` holds that code for it and `pi-arc`.

## 2026-10-11 (night): Esc in Pi stops the server right away

- A client that closes its connection (Pi's Esc) cancels the request: the server polls the socket (no write needed)
  after every layer of prompt processing and before every generated token. Before, a prompt kept being processed to
  its end (a 7K-token prompt on the 27B kept the GPU ~73 s after Esc; 50K tokens: ~10 minutes) and the next request
  waited for it.
- Prompt processing stops within one layer (`Engine::cancel`): the block it was in (layer-major segment or chunk) is
  undone (DeltaNet states from a host copy taken at the block start, 27B: 157 MB, ~20 ms per block; Gemma moves back
  in its sliding-window rings, else resets), complete blocks stay cached.
- Pi drops an aborted (or failed) reply and sends the conversation without it, so the next request diverges inside
  the `<|im_start|>assistant` header. The resume snapshot was right after that header: the whole conversation after
  the system prompt was processed again (2.5K-token conversation: 21.5 s). It is now taken at the header's start:
  5.0 s.
- Checked in real Pi on the 27B (a scratch project with Pi's normal tools and extensions plus a local MCP server):
  parallel tool calls, edits, files with backslashes, quotes, braces and Unicode, bash with long output and failing
  commands, MCP through codemode, git, follow-ups: 27 replies, 21 tool calls, all arguments valid, no errors from the
  server or Pi; files on disk exactly as asked. The regression tests' server runs with `--no-prefix-cache`.
- `pi-arc --ctx auto` / `arc-server -Ctx auto` work (pi-arc failed on a non-number): auto, and a server running a
  fixed context is restarted with auto; without the option a running server keeps its context. Bad values give a
  message instead of a PowerShell error.
- Help: `server.exe --help` (exit code 0) lists every option with its default; `pi-arc --help` has a WORKING IN PI
  section (Esc, new sessions, project folders); `arc-server help` says where saved system prompts are.
- `docs/review.html` and `docs/review_notes.md` (now docs/archive/) updated: stages 12–14, contexts at 17.4 GiB, Pi on the 27B with
  today's measurements and the use-case run, two new limits.

## 2026-10-11 (evening): system prompt kept on disk

- The state after a client's system prompt is saved to `%LOCALAPPDATA%\arcinfer\prefix\<model>` the first time it is
  processed and loaded when a request starts with it while the server holds something else (server start, model
  switch, a conversation with another system prompt). Pi's system prompt contains the project folder and its
  `AGENTS.md`, so each project has its own file; the 8 used last per model are kept. `--no-prefix-cache` turns it
  off. Measured in Pi, Qwen3.8 27B, 4146-token system prompt: first new session after a server restart 40.2 s ->
  5.3 s to the first token (file loaded in 0.53 s); the file (290 MB) is written in the background.
- The state is saved without the duplicate host snapshot at the same position (157 MB less per file; the snapshot
  is taken again after loading). Works for Gemma 4 too (its system turn is recognised the same way).
- `--ctx auto` measures with a dry load that only adds up the GPU allocations (seconds, nothing uploaded), so
  `--list-models` reports every model's context and Pi's `/model` list gets each model's own context.

## 2026-10-11 (later): one command for Pi, models switched from inside Pi

- `pi-arc` starts Pi right away on the model the server runs, else the one used last (`--pick`: choose from the
  list of every supported GGUF model in the Hugging Face cache, by full name). It registers all those models in
  Pi's `models.json`, so Pi's `/model` lists them.
- The server switches models itself: a request whose `model` is another model of `server.exe --list-models` (its
  id, `org/repo` name or file) unloads the current one and loads that one (`--no-swap` turns this off).
  `/v1/models` lists them all, the loaded one first. E4B <-> 4B: 4-9 s; GPU memory is the same after any number of
  switches (the engine now releases its buffers, kernels and context: the `--ctx auto` measuring load used to stay
  in memory).
- `--ctx auto` for every model by default (the context follows the GPU memory setting); `--list-models` reports each
  model's id, shortcut, image support (a `gemma4uv` projector: Gemma 4 12B, not the E4B's) and computed context.
- Disk session cache off by default (`pi-arc --session-cache 16`); `pi-arc --help` documents every option.

## 2026-10-11: session cache (switching between conversations), 27B back to 4096-token chunks

### Saved conversations

The server held one conversation: a new Pi session, or going back to an older one, processed the whole prompt again
(Qwen also its ~4.2K-token system prompt: the DeltaNet state can only be resumed where a snapshot was taken). Pi on
the 27B, two sessions taking turns: every first request had 0 tokens cached, 36 s for a new session, 55–64 s to go
back to a 6.6–7.5K-token one.

- `Engine::save_state` / `load_state`: the KV cache (int8 blocks and scales of every layer with its own cache; for
  sliding-window layers only the window before the resume point), the MTP block's cache and hidden state, the DeltaNet
  states and snapshots; copied in batches of up to 256 MB.
- Server: when a request does not continue the held conversation's last prompt, that conversation is saved to
  `%LOCALAPPDATA%\arcinfer\sessions\<model>-<size>\` first; a saved conversation that shares at least 512 more
  reusable tokens with the request is loaded. `--session-cache-gb` (default 0 = off; least recently used first),
  `--session-dir`; `GET /sessions` (size), `DELETE /sessions` (clear); `arc-server status` / `arc-server clear-cache`.
- Qwen: a recurrent-state snapshot at the end of the system prompt, kept in host memory (no GPU memory), so a new
  conversation with the same system prompt processes only its own messages.
- Answers are identical with and without other conversations in between (greedy; Qwen3.5 4B, Gemma 4 E4B, Gemma 4
  12B). Saved size for ~4.5K tokens: 4B 225 MB, E4B 49 MB, 12B 215 MB; saving 0.1–0.9 s, loading 0.05–0.3 s.

### Qwen3.8 27B: 86,016 tokens with 4096-token chunks

Default changed from 118,784 tokens with 1024-token chunks to 86,016 with 4096 (the largest that fits with the same
~1 GiB left for other apps). `arc-server start -Model 27b -Ctx 118784 -Chunk 1024` (or `pi-arc --ctx 118784
--chunk 1024`) gives the larger context; Pi's configured window stays 86,016.

## 2026-10-10 (evening): prompts at 90 % of the context

GPU memory is now 18.34 GiB (`CL_DEVICE_GLOBAL_MEM_SIZE`, was 16.5); the desktop and other apps hold 0.7–1.0 GiB of
it, and the driver ~0.22 GiB on top of the server's own buffers (Windows counter `GPU Process Memory(*)\Shared Usage`).

### Measured: a prompt of 90 % of the default context (arcinfer's own sources, `arc-server` settings)

| model | context | prompt | prompt processing | time to first token | generation after it |
|---|---|---|---|---|---|
| Qwen3.8 27B (before) | 90,112 | 81,100 | 82.5 t/s | 16.4 min | 4.92 t/s (MTP) |
| Qwen3.8 27B (2048-token chunks) | 106,496 | 95,846 | 78.6 t/s | 20.3 min | 4.55 t/s (MTP) |
| Qwen3.8 27B (now, 1024-token chunks) | 118,784 | 106,906 | 72.8 t/s | 24.5 min | 4.59 t/s (MTP) |
| Gemma 4 E4B | 131,072 | 117,965 | 165.5 t/s | 11.9 min | 11.6 t/s (drafter) |
| Qwen3.5 4B | 262,144 | 235,929 | 144 t/s | 27.3 min | 9.0 t/s (MTP) |

(35B-A3B, 9B and Gemma 4 12B were not run to the end.) At that depth attention takes a large share: ~38 % of the
27B's time at 81K, about half of the 4B's at 236K, most of the Gemma 4 12B's.

### Prompt attention (`bench/attn_bench`, new `ATT_P0`: only the queries from a position on, i.e. one chunk at depth)

- `attn_q8` at depth: 1.9–2.2 T MAC/s for the Qwen shapes (head 256), 0.87–0.91 for Gemma's head-512 global layers,
  which spill 1984 bytes of registers. Ablations on the 27B shape (compile-time `ABL_NOQK` / `ABL_NOSM` / `ABL_NOPV`):
  tile loads + barriers 19 %, QK 24 %, P·V with P packing 33 %, online softmax 19 %.
- **Gemma 4 12B global layers now use `attn_ps`** (new, `kernels/ops.cl`): the head dims are split over sub-groups
  (4 groups of 128 dims, 4 q heads each, 2 tokens per work-group) and partial scores are summed through SLM, so no
  registers spill: 1.25–1.4x faster at every prompt length (0.96 → 1.34 T MAC/s at 4K, 0.87 → 1.10 at 102K). KL vs
  the f32 reference on 160 code positions 0.0174 (0.0180 before); greedy output and drafter tests unchanged.
  `ARC_NO_PS=1` switches back. With one scale per row (Qwen) `attn_ps` is bit-identical to `attn_q8`
  (`ATT_CMP=1` checks it), but it is slower there (1.0–1.6 T MAC/s): splitting the dims doubles the per-row softmax
  and P packing work, which already take ~40 %. E4B's global layers (4 q heads) gain nothing either.
- Tried and removed: 32-key tiles (one max reduction and barrier pair per 32 keys): the extra live state spills
  (2–3 KB) and is 14–20 % slower for Qwen; 4 heads per sub-group: +19 % on the 4B / 35B shapes but spills.
  `attn_q8` is at the register limit of the Qwen shapes.

### Qwen3.8 27B: context 90,112 → 118,784 tokens

- The Qwen KV scale buffers were sized for one scale per 64 dims while Qwen uses one per row: 1,632 bytes per token
  less (36,992 → 35,360; −0.14 GiB at 90K).
- `arc-server` runs the 27B with 1024-token prompt chunks (`--chunk 1024`), which frees 1.1 GiB of activation
  buffers (GPU buffers at 106,496 tokens: 4096-token chunks ~17.5, 2048 16.78, 1024 16.41 GiB). Same outputs. Time
  to first token, 11,240 tokens: 90.1 s (4096), 91.9 s (2048), 94.0 s (1024); 33,937 tokens: 321.6 s (2048),
  322.2 s (1024); at 96K–107K the per-16K-segment times equal those of 4096-token chunks.
- At 118,784 the server holds 17.29 GiB; with 0.88 GiB of other apps that is 18.17 of 18.34 GiB. The previous
  90,112 with 4096-token chunks needs 17.62 GiB: over the budget once other apps hold more than ~0.7 GiB (paging).
- Not done: switching the chunk size during a session (2048 while the context is small). The KV cache is
  allocated for the whole context at load, so the memory for larger chunk buffers is never free; it would need a
  growing KV cache, for ~2 s on an 11K-token first prompt and nothing on long prompts or ordinary agent turns.

### Streaming

- A character whose UTF-8 bytes are split over two tokens (e.g. emoji) was streamed in two invalid pieces (the
  client shows two replacement characters). `emit` now holds back an incomplete character at the end of the text
  (Qwen and Gemma parsers); `tools/tool_stream_test` checks every delta byte by byte.

## 2026-10-10 (later): streamed tool calls

- **Tool calls are streamed while they are generated** (`tools/server.cpp`, `chat::partial_tool_calls`,
  `gemma4::partial_tool_calls`). Before, the server held a tool call back until the end of the response and sent it
  in one piece, so Pi showed nothing while the model wrote a file through its `write` tool (one call: 2,368 tokens,
  6 minutes without output). Now the first delta of a call carries its id and name, and the following ones the
  arguments JSON piece by piece, as OpenAI and llama-server send them. String parameters grow token by token;
  Qwen's non-string parameters (e.g. the `edits` array of Pi's `edit` tool) appear once the parameter is closed,
  because the model's JSON may still turn out invalid (it then becomes a string, as before). Gemma 4 delimits its
  strings, so all of its arguments stream. The pieces of a call only grow and end as the arguments of the
  whole-response parser, so non-streaming responses are unchanged.
- `tools/tool_stream_test.cpp` checks this for every prefix of hand-written and 3,000 random responses (both
  formats); part of `tests/run_tests.ps1`. The web UI and `tests/test_tools.py` join the pieces by index.
- Gemma 4 tool-call parser: an array closed by a stray `}` (`call:x{a:[1}`) made it loop forever while allocating
  memory (the server hung). A stray `}` now ends the array.
- `run.exe` warns when other GPU processes (`server.exe`, `run.exe`, `llama-*`) are running. This explains the
  "`run.exe --mtp` on E4B at 3–5 tok/s" below: alone, `run.exe --mtp` gives 23 tok/s on E4B (17 without drafting;
  20.5 after a 13.9K-token prompt), but with a 27B server processing a prompt at the same time it gave 8 tok/s
  (5–6 without drafting), and with an idle 27B server loaded the E4B load took 13–43 s instead of 2 s. The iGPU
  and its 16.5 GiB are shared between processes.

## 2026-10-10: token generation for Gemma 4 (12B and E4B)

Goal: faster generation on Gemma 4 12B and E4B, at short and long context, without changing the model's output.
The Gemma 4 assistant drafter (speculative decoding) was deliberately left as it was.

### Where the time went (Gemma 4 12B, before)

Profile of a single-token step after a short prompt: 134 ms per token (7.45 tok/s), 139–144 ms of GPU time when
profiled. The 7.4 GB of weights would take ~100 ms at the 72–77 GB/s the iGPU reads from memory, so ~30 % was
overhead:

| part | ms / token | note |
|---|---|---|
| FFN GEMVs (gate, up, down) | 78 | 61–71 GB/s, close to the limit |
| lm_head (262,144 × 3840, Q6_K, 826 MB) | 21–28 | **30 GB/s**, half the speed of the same kernel in isolation |
| attention GEMVs (q, k, v, o) | 24 | 50–60 GB/s |
| small kernels (attn_prep, swiglu, norms, attention, combine) | ~11 | attn_prep alone 55 µs per layer |

At 13.9K context the step grew to 157 ms: decode attention of the 8 global layers (head size 512, 16 q heads on
one kv head) ran at only ~20 GB/s, 0.7 ms per layer.

### Changes

1. **Output head allocated first** (`src/engine.h`, `load_weights`). The GPU read the 826 MB head buffer at about
   half speed when it was allocated after gigabytes of other weights (the same kernel on the same data took
   13–14 ms in isolation, 21–28 ms in the engine; loading the head first gives 14 ms in the engine). Applies to
   every architecture.
2. **Gemma's final logit soft-capping on the GPU.** `c·tanh(x/c)` is now the epilogue of the head's GEMV
   (`-DSOFTCAP`, `kernels/decode.cl`), instead of a host loop over 262K logits per token whose OpenMP worker
   threads kept spinning between tokens.
3. **RoPE table once per pass** (`rope_table` kernel). `attn_prep_g` used to compute `pow`, `sin` and `cos` for
   every element in all 48 layers; the angles are now computed once per pass for the sliding and the global layer
   type and read from a table (bit-identical values). attn_prep: 3.4 → 1.9 ms per token.
4. **Fused residual + norm + quantization** (`add_norm_quant`). For single-token and verification passes, the
   post-attention / post-FFN sandwich norm with the residual add and the next block's input norm and int8
   quantization run as one kernel (2 launches fewer per layer). Output is identical to the two separate kernels.
5. **Quantization of the SwiGLU and attention outputs** for single-token passes: one sub-group per 256-value block
   of the valid rows instead of one work-group per padded row (swiglu_quant 2.4 → 1.2 ms per token).
6. **Decode attention**:
   - New kernel `attn_dsplit` (`kernels/ops.cl`): a work-group covers one key split of one kv head; its sub-groups
     split the head dimensions (64 dims each) and the q heads, so every byte of the K/V cache is read once for all
     heads and up to 4 query rows. Partial scores of the dim groups are summed through local memory; softmax and
     P·V use the same int8 math as before. Used for Gemma 4 (not for the drafter's own layers, not for Qwen).
   - K/V tiles in local memory are single-buffered (`attn_q8`, `attn_split`): twice the work-groups per Xe-core.
     Decode with head size 512: 1.5× faster; prompt processing unchanged or up to 4 % faster.
   - New `attn_combine`: the lanes of a sub-group take the per-split maxima 16 at a time, no data-dependent
     branch; 3–5× faster (26 → 5 µs for 33 splits).

   Attention + combine per layer, `bench/attn_dec_bench` at 14K context:

   | layer type | rows | before | after |
   |---|---|---|---|
   | 12B global (16 q / 1 kv, head 512) | 1 | 742 µs | 310 µs |
   | 12B global, 36K context | 1 | 1,818 µs | 803 µs |
   | 12B sliding (window 1024) | 1 | 125–220 µs | 73 µs |
   | E4B global (8 q / 2 kv, head 512) | 1 | 1,008 µs | 420 µs |
   | E4B sliding (window 512) | 1 | 56 µs | 17 µs |
   | 12B global, verification | 2 | 779 µs | 520 µs |
   | E4B global, verification | 2 | 944 µs | 465 µs |
   | 12B sliding, verification | 2 | 142 µs | 78 µs |

   At 14K context this saves about 6–8 ms per token on the 12B (8 global + 40 sliding layers, plus attn_prep) and
   ~5.5 ms on the E4B (7 global + 35 sliding layers); at 36K the 12B's global layers alone save 8 ms.
7. **Server sampler** (`tools/server.cpp`): the top-k candidates are taken from the tokens within 40 temperatures
   of the best logit (one pass) instead of building and partially sorting a pair for each of the 262K vocabulary
   entries per token; when fewer than k candidates are left after penalties it falls back to the full vocabulary,
   so the sampled distribution is exactly the same.

### Results

- Gemma 4 12B, short context, 128 tokens, same session A/B: 7.79–7.83 → 8.09–8.16 tok/s without drafting
  (a later run on a warm laptop: 7.66); with the assistant drafter 8.74 tok/s (50 % of drafts accepted,
  1.94 tokens per main-model pass). GPU time per token 139–144 → 123 ms (profiled).
- Gemma 4 E4B, short context: 16.9 tok/s without drafting; with the drafter through the server 17.4–18.1 tok/s on a
  story prompt (40 % of drafts accepted; code accepts more).
- Long-context end-to-end generation after these changes was not measured; the per-layer attention savings above
  were. Before them, the 12B generated 6.4 tok/s after a 13.9K-token prompt (llama.cpp Vulkan 5.5).
- At short context the end-to-end gain is within the laptop's run-to-run variation (±4 %); the gains are at long
  context, where attention grows.

### Accuracy

- `tests/run_tests.ps1` with Qwen3.5-4B and Gemma 4 12B: all 10 checks pass (Gemma KL vs the f32 reference
  0.02927, greedy equal to llama.cpp, drafter output identical, Qwen MTP output identical).
- New `run --kl-decode`: feeds a prompt token by token through the generation path and reports the KL against the
  f32 reference at every position. Gemma 4 12B, 160 code positions: 0.013 (0.020 before the changes); 120 raw-text
  positions: 0.029 (0.034 before). A 20-position test swung between 0.009 and 0.043 between builds whose
  intermediate values differ by at most 1e-6: one near-tied position flips. Use the longer references.

### Tried and not kept

- IQ4_XS (E4B) weight decoding: a 256-entry byte-pair lookup table was slower (local-memory bank conflicts,
  66 → 55 GB/s), and register shuffles with a variable lane index halved the speed. The 16-byte table stays.
- `attn_dsplit` for Qwen: up to 2× faster for 2-row verification, but the verification rows are then no longer
  bit-identical to single-token decoding, which the MTP regression test requires. Qwen keeps the previous kernels.
- Drafter changes (native Q4_0 GEMV for the drafter's weights, which halves their bytes; draft argmax on the GPU
  instead of reading 1 MB of logits per draft): written and tested, then reverted on request. The drafter runs as
  before.

### New tools

- `bench/gemv_bench.cpp`: the single-token GEMV on real tensors of a GGUF (all layers in turn, so weights stream
  from memory), checked against the CPU dequantization; variants via build defines or another kernel file.
- `bench/attn_dec_bench.cpp`: decode attention (attn_dsplit / attn_split / attn_decode + combine) for 1–4 query
  rows at any head shape and window, checked against a CPU reference.
- `run --kl-decode` (with `--kl-ref` of every position) and `ARC_PROF_LAYERS=n` (profile per layer group).

### Known issues

- ~~`bin\run.exe --mtp` on Gemma 4 E4B generates at only 3–5 tok/s~~: not reproducible on an otherwise idle GPU
  (23 tok/s); the slow runs shared the GPU with other processes (see the entry above).
- E4B still has headroom: its q/o projections (IQ4_XS, K = 2560) run at 38–49 GB/s, the per-layer-embedding
  projections (256 rows, or K = 256) at 11–22 GB/s, and its small kernels take ~7 ms per token.
- Gemma 4 audio input (12B): the code compiles and is loaded when the mmproj has the audio projector; not yet tested.

## Earlier in this round (before 2026-10-10)

- Qwen3.6-35B-A3B, ISTA-DASLab GSQ 2-bit: `tools/convert_gsq.py` (safetensors → GGUF with the exact 2-bit expert
  codes) and `kernels/moe.cl` (routing, counting sort, DP4a GEMMs on the 2-bit codes). 11K-token prompt in ~14 s,
  ~15 tok/s generation, KL vs f32 0.0008.
- `gelu_tanh` attribute fix in `kernels/ops.cl`.
- Gemma 4 at long context: attention for head size 512 and windows, the assistant drafters, a persistent kernel
  binary cache (`%LOCALAPPDATA%\arcinfer\kernels`), lm_head tuning.
- Gemma 4 accuracy: one int8 scale per 64 dims for q/K/V (was one per row): KL on code 0.23 → 0.018.
- Segmented layer-major prefill (16K tokens) and the largest contexts that fit 16.5 GiB for every model
  (`scripts/arc-server.ps1`, `scripts/install-pi.ps1`).
- Review page `docs/review.html` (EN/ID) with `bench/review_data.py`; prompt benchmark `bench/prompt_bench.py`.

