# Tuning: what makes inferzero fast, every switch, and how to measure a GPU

One page for speed and accuracy tuning, since 2026-12-29 in place of the lessons, the Xe2 tuning notes, the speed log
and the review page. What changed and by how much: [before-after.md](before-after.md). The switches a user may want:
[options.md](options.md). Split models: [multi-gpu.md](multi-gpu.md).

- **To look something up:** the defaults per GPU kind (section 2), every switch (3), switches for tests (18).
- **To make a kernel faster:** what helped (4-6, 9), what did not (7), the compiler (8), mistakes (10).
- **To measure a GPU:** the sweep (16) and the kernel kit (17).

Numbers name their GPU. Those without one are from the laptop the engine was first written on: a Core Ultra 5 125H (Arc
iGPU, Xe-LPG, 112 EUs, no XMX), 32 GB LPDDR5x-6400, Windows 11.

## 1. Know the hardware first (measured)

| What | Measured | Consequence |
|---|---|---|
| int8 dot products (DP4a, signed x signed, broadcast operand) | 11.2–13.3 TOPS peak, 13.0 sustained for 2 minutes; signed x unsigned only 9.1 | the fastest arithmetic this GPU has: build the matrix products on it, in the signed x signed form |
| FP16 / FP32 FMA | 7.32 / 3.88 TFLOPS | fp16 GEMM is about half of int8 |
| GPU memory reads | 75–77 GB/s (102 GB/s theoretical) | generation can never beat "read every weight once per token" (27B, ~11 GB: ~6.5 tok/s without drafting) |
| XMX / DPAS / 2D block IO | **not present** on Xe-LPG | tutorials and tools built for Arc discrete GPUs, Lunar Lake or Panther Lake (XMX tiles, joint_matrix) do not apply |
| GPU cache | ±4 MiB (random reads ±900 GB/s up to 4 MiB, RAM speed from ±32 MiB) | keep data that many work-groups reuse under ~4 MiB |
| GPU page size | 2 MiB for large allocations (64 KiB for small ones) | random 256-byte reads spread over more than ~1 GiB drop to ±21 GB/s; reads of >= 4 KiB contiguous stay at ±75 GB/s |
| Level Zero virtual memory (`zeVirtualMemMap`) | refused on this Windows driver | page-level tricks (custom pages, read-only mappings, paged KV through page tables) are not available; use block tables in the kernel |
| Host memory used by the GPU beyond its share | 9–21 GB/s (Windows moves it around) | keep everything hot inside the GPU share |
| GPU memory share | a driver setting: 16.5, 18.34, 20 (Windows became unresponsive), 17.44, 18.3 GiB over these weeks; the desktop and apps hold 0.7–1.0 GiB of it, the driver ±0.22 GiB on top | compute the context at every start; keep ~1.4 GiB free for the driver (1.13 GiB left: out of device memory at kernel launch); Windows needs >= 14 GB of the 32 GB RAM |
| NVMe SSD (Kingston) | random 1–4 MB reads 3.5–4.2 GB/s with 16 requests in flight; random 2 MB reads top out at 3.6–3.8 GB/s at any queue depth | the ceiling for anything streamed from disk (MoE experts) |
| Sustained load | 5–8 % slower after minutes (heat); back-to-back runs 5–10 % slower than the first | benchmark with idle gaps (30 s before each measurement); take the best of two runs |
| The iGPU is shared with every process | E4B 23 tok/s alone, 8 tok/s while a 27B server processed a prompt | nothing else on the GPU while measuring |

Measure these yourself (`bin\gpu_bench.exe`, `bench/bw_bench`, `bench/ssd_bench`, `zero/page_probe.cpp`) before
believing any document, including generated "blueprints" that quote bandwidths or features this chip does not have.

### Measured against the paper figures

**Measured with `gpu_bench` (2026-11-11), against EUs x maximum clock x the per-EU rate of the GPU's kind:**

| GPU | INT8 XMX | FP16 XMX | FP32 vector | FP16 vector | INT8 DP4a | Memory read |
|---|---|---|---|---|---|---|
| Core Ultra 5 125H (Xe-LPG, 112 EUs, 2.2 GHz) | none | none | 3.85 of 3.94 TFLOPS (98 %) | 7.69 of 7.88 (98 %) | 12.98 of 15.77 TOPS (82 %) | 76.2 GB/s |
| Arc 140T (Xe-LPG Plus, 128 EUs, 2.35 GHz; issue #5, 2026-11-11) | 76.75 of 77.0 TOPS (100 %) | 38.38 of 38.5 TFLOPS (100 %); BF16 37.56 (98 %) | 4.70 of 4.81 (98 %) | 9.39 of 9.63 (98 %) | 15.07 of 19.25 TOPS (78 %) | 81.5 GB/s |
| Arc B580 (Xe2-HPG, 160 EUs, 2.85 GHz; Reddit, 2026-11-12, driver 101.9175) | 233.21 of 233.47 TOPS (100 %) | 116.60 of 116.74 TFLOPS (100 %); BF16 116.60 (100 %) | 14.52 of 14.59 (99.5 %) | 13.72 of 29.18 (47 %: the FP32 rate, no packed FP16) | 55.24 of 58.37 TOPS (95 %) | 1,149 GB/s, **not valid** (a one-value buffer, 456 on paper; random data since 2026-11-12) |
| Pro B60 (Xe2-HPG, 160 EUs, 2.4 GHz; issue #4, 2026-11-11, driver 101.8976) | 196.36 of 196.61 TOPS (100 %) | 98.18 of 98.30 TFLOPS (100 %); BF16 98.18 (100 %) | 11.80 of 12.29 (96 %) | 11.56 of 24.58 (47 %: the FP32 rate, as the B580) | 46.49 of 49.15 TOPS (95 %) | 1,068 GB/s, **not valid** (the probe before 2026-11-12, as the B580's) |
| Pro B70 (Xe2, 256 EUs, 2.8 GHz; issue #12, 2026-11-13, driver 101.9150) | not posted | not posted | 22.98 / 22.94 TFLOPS (as posted) | 21.41 of 45.88 (47 %; needs 32 lanes: section 9) | 87.49 / 91.75 TOPS (as posted) | not posted |
| Arc B390 | | | | | | waiting for its owner's run |

The 140T run settles its matrix figures: Intel's 77 int8 TOPS is what its XMX does (a spec database's 154 int8 TOPS
and 77 FP16 TFLOPS are twice that), and the engines run at their maximum clock under load. Its 27B prompt (~12 int8
TOPS at 4K) uses about a sixth of them: the room is in the kernels, not the hardware.

## 2. The defaults per kind of GPU

The defaults per kind of GPU (2026-11-18, the B60's die 2026-11-21, from the code: `zero/gemm/switches.h`,
`h8_wide.h`, `zero/engine_h8.h`,
`engine_load.h`, `engine_sessions.h`). "Qwen dense" is Qwen3.5 / 3.6 / 3.8 without experts; MoE models,
Flash Next and Qwen3 keep the plain XMX or DP4a GEMM. An iGPU takes its XMX defaults only where XMX passed its
start-time checks, the speed check included; one that failed runs as a GPU without XMX.

| Switch | B-series (discrete, 16-lane XMX) | B390, Lunar Lake (iGPU, 16-lane XMX) | Arc 140T (iGPU, 8-lane XMX) | Alchemist A770 / A750 / A580 (discrete, 8-lane XMX) | 125H (no XMX) |
|---|---|---|---|---|---|
| XMX for the prompt GEMMs | on (checked bit for bit at start) | on (the same check, since 2026-12-26) | the 140T preset; other models `gemm_x8` (since 2026-12-26) | the 140T preset; other models `gemm_x8` if the speed check finds it faster | none |
| `ARC_140T` (the preset) | – | – | on: Qwen dense, weights decoded just in time | on: Qwen dense; since 2026-11-18 also where the decoded weights would fit (unless `--budget` is given) | – |
| `ARC_H8` | on: Qwen dense, 4 column groups | on: Qwen dense, 1 column group | in the preset (chunks of 512+ tokens) | in the preset | off |
| `ARC_GEMM_XW` | on with H8 (`gemm_xw` 32 x 64; the B60's die, B60 / B580 / B50, 64 x 32 since 2026-11-21; on Linux from compute runtime 26.40 with the lean loop, ARC_GEMM_XW_PFL=1, without which it was 10 % slower there, #19 / #57) | on with H8 (`gemm_xw` 32 x 64) | in the preset (`gemm_xw8` 32 x 16) | in the preset (`gemm_xw8` 32 x 16) | – |
| `ARC_GEMM_XW_WGX` / `_LOCK` | 4 / off (the B60's die: 8 / off) | 1 / off | 2 / off | 2 / off | – |
| `ARC_GEMM_XW_2D` | 1 (a failed check: the plain form) | 0 on iGPUs: Panther Lake (the B390) under Linux had it on for a day (2026-11-22), until both Linux B390s measured the plain form faster on .22.12 / .13 (the 27B 4K: 542-588 against 686, 587-599 against 715-717); -12.8 % under Windows; Lunar Lake -9-15 % | – (16 lanes only) | – | – |
| `ARC_GEMM_XW_PF` / `_PFD` | 3 / 2 with the 2D form (the B60's die: 3 / 1), 1 / 1 without | 1 / 1 | 1 / 1 | 1 / 1 | – |
| `ARC_GEMM_XW_PFL` (the lean prefetch loop, 2026-11-21; =2 its form with the chunk test) | 1 on the B65 (the B70's die with 1,280 threads or fewer: +3-7 % at 4K); 0 elsewhere, the B60 -6.6 % with 1 | 0 (opt-in) | – (16 lanes only) | – | – |
| `ARC_XCPU` (the CPU computes MoE experts missing from the GPU cache, 2026-11-20; on any discrete 16-lane GPU, a Data Center Max too; since 2026-11-21 the same results run to run from the same cache state (the model's `.lru` file; a B60's three runs byte-identical, skipzx-lab #57); before, they moved with the copies' timing) | Flash Next 1 (a B60 on PCIe 3.0 x8: +17 %); other models 0 since 2026-12-10 (a B580, Qwen4 35B-A3B: 41.3 with it, 56.9 without, the GPU idle in its waits) | 0 (no gain: the iGPU reads RAM directly) | 0 | 0 (an A770 on x16: no gain) | 0 |
| `ARC_XSPLIT` (a token's MoE layer with cached and missed experts: the cached ones run while the others are read, then the others; the same results bit for bit) | 1 | 1 | 1 | 0 since 2026-12-10 (1 where `ARC_XCPU` is on): an A770 on PCIe 4.0 x16 (#165), Qwen4 35B precise 87 % hits 24.97 -> 28.21 tok/s off, Tiel-Coder 35B-A3B 67 % hits 17.20 -> 19.30 | 1 |
| `ARC_FN_PRECISE` (Qwen4: 2, the default since 2026-12-22, precise mode with the int8 KV cache, four 64-dim scale blocks a row, or since 2026-12-27 on every GPU with XMX one a row with q, K and V rotated (`ARC_KV_V8R=3`; `0`: the four blocks), which puts its prompt attention on XMX, and a f16 ring of the last 128 tokens for decode; 1 precise, the f16 cache of before; 0 fast; serverz `--mode balanced` / `precise` / `fast`. `ARC_KV8_PRECISE`, the switch of before: =1 as 2, =0 as 1. Flash Next takes the same values since 2026-12-24, `ARC_KV8_PRECISE=1` included (before, 2 ran as 1, the f16 cache): 1 by default, 2 since 2026-12-27, there with the four scale blocks. `on`: 2) | 2 | 2 | 2 | 2: A750, Qwen4 IQ4_XS USAGE KL prompt 0.01107 / 98.0 %, decode 0.00738 / 98.3 %; IQ3 64K precise 33.8-35.0 tok/s vs 25.2-27.3 with 1 | 2 (the laptop's KL 0.00908 / 0.00651 against 0.00560 / 0.00293 with 1) |
| `ARC_GEMM_XW_GU` (gate + up in one launch, 2026-11-20) | 1 (a B60: +3.3 / +3.8 % at 4K / 16K, the same logits) | 0 (opt-in) | – (16 lanes only; the 8-lane form with `=1`) | 1 since 2026-11-23 (8 lanes, the big tile; skipzx-lab's A770, #45) | – |
| `ARC_GEMM_XW_PACK` | – | – | 3 | 3 | – |
| `ARC_GEMM_XW_PTR` (the local-memory forms' copy with its addresses set once before the K loop, gemm_xw8 `-DXW_PTR`, 2026-11-21; bit for bit; WGL needs it) | – | – | 0 (iGPU: `=1` to try) | 1 (discrete 8-lane cards) | – |
| `ARC_GEMM_XW_NC_E` (the n_embd-wide H8 GEMMs at 32 x 32, 2026-11-20; `=2` turns the per-shape tiles off) | – | – | 0 (opt-in) | 0 (opt-in) | – |
| `ARC_GEMM_XW_DB` (the 32-token tiles' reads one step ahead, 2026-11-21; `=2`: every tile, the next weights in place and the loop unrolled by 4, opt-in) | – | – | 0 (opt-in) | 1 (32 x 16 GEMMs: -4 to -10 % each) | – |
| `ARC_GEMM_XW_BIG` / `_EPI2` (32 x 32 through local memory where it fits / the epilogue a row at a time, 2026-11-21) | – | – | 0 (measured 2026-11-23, PascalSoftwares' 140T, #5: the 27B 4K 401 -> 362 tok/s, -10 %, the FFN GEMMs slower: the 32 x 16 tiles stay) | 1 / 1 (the 27B 4K +15.7 %) | – |
| `ARC_140T_BIG` (2026-11-23 opt-in; on by default since 2026-11-30; `=0` off) | – | – | 1: the big tile with the 140T's best settings from PascalSoftwares' sweep (32 x 32, work-groups of 4 x 8 sub-groups, 1 chunk a stage, `EPI2`, `PTR`; `ARC_GEMM_RG` 2 for chunks of 2K tokens or more, 8 below). Measured by three owners, the same logits: PascalSoftwares (#5, Windows, driver 8864) the 27B 4K 405.0 -> 469.9 tok/s (+16 %), 512 +8.5 %; mejoudeh (#84, 255H, Windows, driver 9030) the 27B Q4_K_S +13 % / +14 % at 4K / 8K, Gemma 4 mxfp4 unchanged; tof06 (#11, 285H, Linux, driver 26.40) +8.5 % (329.6 -> 357.7; the big tile alone -7 %, `EPI2` alone -3 %), generation unchanged (5.23-5.26 tok/s). Each switch set by hand still wins | – | – |
| `ARC_GEMM_XW_SLM_WG_GU` (the gate / up GEMMs' big-tile sub-groups, "X,Y", the others keeping `ARC_GEMM_XW_SLM_WG`'s, 2026-11-22; bit for bit) | – | – | – | 4,8 for dense models under Linux since 2026-12-25 (an A770, the 27B 4K +0.7 %), else 4,4 since 2026-12-22, as every GEMM (below); 4,8 from 2026-11-23 (with every GEMM at 4,8 since the split barrier; before it the rest at 4,4, GU fastest at 4,8, #45) | – |
| `ARC_GEMM_XW_SLM_WG_ROLES` ("group=X,Y;...": dn, attn, ffn, down, out, each a group of GEMMs reading one input, 2026-11-23; bit for bit) | – | – | – | unset (a test) | – |
| `ARC_GEMM_XW_SPLIT` (the big tile's stage barrier as arrive / wait, 2026-11-23; bit for bit, the plain barrier where its check fails) | – | – | – | 1 since 2026-11-23, with every GEMM at 4,8 (`ARC_GEMM_XW_SLM_WG`) until 2026-12-22 (4,4 since, below): the 27B 4K 1,594 -> 1,710 tok/s, skipzx-lab, #45 (Linux); Windows 1,653 -> 1,760-1,763 against SPLIT=0, hansong80, #45 | – |
| `ARC_140T_Q8` (the preset's chunks of 512+ tokens with the Q8_0-type weights, a GGUF's Q8_0 and Q6_K, in H8 too, as `ARC_H8=1` runs them, 2026-12-22; other logits) | – | – | 0 (`=1` with the preset to try) | 1 since 2026-12-22: the Qwen3.5 9B UD-Q4_K_XL pp4096 5,105.7 -> 5,489.2 tok/s (+7.5 %, hansong80), the 4B 7,283.7 -> 7,985.1 (+9.6 %, skipzx-lab), #125; the 4B's KL against f32 0.01444 (max 6.10) -> 0.00166 (max 0.023), the laptop with the preset emulated | – |
| `ARC_GEMM_RG` / `ARC_GEMM_XW_SLM_WG` (the H8 / XMX prompt GEMMs' token rows swept together per weight slice / the big tile's column x token sub-groups, every GEMM; bit for bit) | 4 / – | 4 / – | the 140T preset's own (2 from 2K tokens, 8 below / 4,8) | 8 / 4,4 since 2026-12-22 (`gemm::GpuDefaults::prompt_rg`, `xw_wg44`), in place of 4 / 4,8: lact-lab (#125, Windows) the 27B GSQ IQ3_S pp4096 1,974.2 -> 2,056.3 tok/s (+4.2 %), 8K +4.1 %, 16K +3.8 %, 32K +0.5 %, the logits bit for bit; hansong80 (#125, Windows) +3.7 % at 4K, +7.0 % at 32K with four more switches, the same logits; skipzx-lab (#125, Linux) +0.9 % / +0.7 % | – |
| `ARC_GEMM_XW_WGL` (the big tile's operands in its work-group order, 2026-11-22; written by h8r_act / rmsnorm_h8r / h8r_decode, checked bit for bit at start) | – | – | – (with `ARC_GEMM_XW_BIG=1` only) | 1 since 2026-11-23 (xw_peak +6.5 % / +11.8 % on every 27B shape; in the model with the split above, #45) | – |
| `ARC_GEMM_XW_BG` (the big tile's B from global memory, only A in local memory, 2026-11-22; with WGL; bit for bit) | – | – | – | 0 (measured slower: xw_peak 98 / 83 T against 127, #45) | – |
| `ARC_GEMM_XW_SHAPE` (a tile per GEMM shape, 2026-11-20; one GPU only, not on a split model) | – | – | 0 (until measured) | 1: 16 x 32 where N <= n_embd and K <= 8,192, else 32 x 16 WGX 4 | – |
| `ARC_H8_NORM` | on | off | on | on | off |
| `ARC_H8_OUT` (the DeltaNet / attention outputs rotated by the kernels that make them, 2026-11-22; bit for bit) | 1 since 2026-12-26 (a B580, the 27B 4K 2,145 -> 2,198 tok/s) | 1 since 2026-12-26, by architecture | 1 since 2026-12-26, by architecture | 1 since 2026-11-23 (skipzx-lab's A770: h8_act 101 -> 75 ms, the 27B 4K +0.7 %) | – |
| `ARC_H8_GRF` | 128 | 256 | 256 (128 ignored: spills) | 256 (128 ignored) | 256 |
| `ARC_GEMM_SPLIT` (H8 GEMMs) | 34 | 17 | 17 | 17 (since 2026-11-18) | 17 |
| `ARC_GEMM_GRF` / `ARC_GEMV_MT_GRF` | 128 / 128 | 128 / 128 | 256 / 256 | 256 / 256 | 256 / 256 |
| `ARC_MOE_GRF` | 128 | 256 | 256 | 256 | 256 |
| `ARC_ATTN_XMX` / `ARC_ATTN_FX` | on / on | on / on | off / off | off / off | off / off |
| `ARC_MOE_GEMM_PAD` (Flash Next) | on | off | off | off | off |
| `ARC_GEMV_DB` / `ARC_GEMV_PF` | DB for dense models, PF for MoE models | off / off | off / off | DB for dense models (since 2026-12-13) and Inkling 2 / off | off / off |
| `ARC_GEMV_WAVE` / `_MT` | on / on (1,280 GPU threads or fewer, the B60's die and the B65: off / on since 2026-11-21) | off | off | off | off |
| `ARC_GDN_L1PF` | 2 | 0 | 0 | 2 | 0 |
| `ARC_XALL` (MoE) | on | on (since 2026-12-03) | on (since 2026-12-03) | on | on (since 2026-12-03) |
| `ARC_BATCH` (64 on every kind under Linux's i915 driver since 2026-12-23) | off | off | 64 (since 2026-12-09; measured on Linux) | 64 (Windows and Linux) | off |
| `ARC_W8_PARTIAL_GB` | auto (dense models, not split) | auto with a GPU share of 64 GiB+ (no ceiling since 2026-12-03, was 16 GiB), else off | off | off in the preset; auto for other dense models | off |
| `ARC_HOST_KEEP_GB` | automatic (what the model and context need; no cap since 2026-11-23) | – (iGPUs: their own rule) | – | automatic | – |
| `ARC_HOST_CPU` | on (since 2026-11-19) | – | – | on | – |
| `ARC_GEMM_2D` / `_PF` | on where the driver offers them | the same | the same | the same | – |
| MTP drafts a step (the 27B, not a switch) | 3 (1,280 GPU threads or fewer: 4, since 2026-11-21; a Data Center GPU Max: 5 since 2026-11-23, hibagus's Max 1550 +7.5 %) | 7 | 7 | 7 | 7 |

Qwen4 and Flash Next's one-token experts: the two-pass gate / up and the down launch take 4 rows a work-group only from
1,280 hardware threads up (`moe_hc_gr_gu_2p`, `moe_hc_rl_dn`). A Pro B50 (1,024) lost 3.3 % of precise generation with
them (#124) and takes gate / up at 8 rows a sub-group and the down in 2 groups of its rows since 2026-12-24 (#303,
+1.6-3.0 %); a B570 (1,152) is on the same side, not measured. The fast mode's `moe_hc_rl_gu_1p` is 4 on every card.
At exactly 1,280 threads (B580, B60) the precise mode also takes gate / up in 2 groups of its rows and the down launch 8
rows a sub-group (`moe_hc_rl_gu_2p`, `moe_hc_gr_dn_2p`, since 2026-12-23): +1.3-1.6 % on a B580; not measured on a B60.

### The iGPUs with XMX take the cards' forms (2026-12-26)

An Arc 140T / 130T has the 8-lane XMX cores of Alchemist, an Arc 140V / 130V (Lunar Lake) and a B390 / B370 (Panther
Lake) the 16-lane ones of the B-series. Since 2026-12-26 a form that was measured on the card is on by default on the
iGPU with the same XMX: **set by architecture**. Owners then measured all of them together, release against release:
Qwen4's prompts are +48 to +96 % on a 140V (#128, 2026-12-29), and the 140T's row is in
[before-after.md](before-after.md) (2026-12-28, #127). None was timed alone, and the B390 not at all. Where an older row
of this page says otherwise for these iGPUs, this table is the newer one. The kernels are the cards' own, so what moves
the logits has the KL measured on the card. A slower one on your iGPU: set its switch to the value in the last column,
and please say so in its issue (#126 the B390, #127 the 140T, #128 Lunar Lake).
`kinds_xmx8` / `kinds_xmx16` in `zero/gemm/kind_defaults.h`.

| Switch | 140T / 130T | 140V / 130V | B390 / B370 | Off |
|---|---|---|---|---|
| `ARC_HC_UPMIX_X8` (Qwen4's mixers on 8-lane DPAS, 8 tokens a tile) | 1 | – | – | 0 |
| `ARC_HC_UPMIX_2D` (their rows in 2D block reads) | – | 1 | 1 | 0 |
| `ARC_HC_DEC` (one token's mixers and a check's rows) | 2 | 3 | 3 | 0 |
| `ARC_HC_DOWN_XT4` (`hc_down1` 4-float SLM reads + 2-barrier 1-row RMS, bit for bit; not timed on 140T) | 1 | – | – | 0 |
| XMX itself, without a speed check against DP4a at start (on 8 lanes also outside the preset: MoE models) | on | on | on | `ARC_XMX_SPEED=1`: DP4a where it is faster |
| `ARC_HC_DOWN2` (both passes of the mixers' down projection in one launch, 8-lane DPAS) | 1 | – | – | 0 |
| `ARC_HC_CNORM` (on before but on Lunar Lake) | 1 | 1 | 1 | 0 |
| `ARC_GEMM_XW_DPASW` (the wide prompt tile on the split DPAS) | 1 | – | – | 0 |
| `ARC_HC_CNORM_VEC` | 1 | 1 | 1 | 0 |
| `ARC_HC_CNORM_ILP` | – | 1 | 1 | 0 |
| `ARC_HC_UP1_QUANT` | 1 | 1 | 1 | 0 |
| `ARC_HC_Q6S` (the mixers' Q6_K rows as 6-bit steps) | 1 | – | – | 0 |
| `ARC_HC_W8_ONE` (fast mode; other logits) | 1 | – | – | 1 (2026-12-27) |
| `ARC_MOE_ONE` (Qwen4's experts with one scale a column; other logits) | precise modes | every mode | every mode | 0 |
| `ARC_H8_DENSE` (other logits), `ARC_H8_W2` (the precise modes' second plane) | 1, 2 | 1, 2 | 1, 2 | 0, 0 |
| `ARC_140T_Q8` (other logits) | 1 | – | – | 0 |
| `ARC_F32_XMX` (a prompt chunk's f32 products) | – | 1 | 1 | 0 |
| `ARC_W8_FAST` | 3 | 3 | 3 | 0 |
| `ARC_H8_OUT` (bit for bit) | 1 | 1 | 1 | 0 |
| a prompt's DeltaNet gates in a launch of their own (bit for bit; Xe-LPG and Alchemist too; not the B-series, which makes them ahead) | on | on | on | `ARC_GDN_FUSE=1` |
| `ARC_MOE_Q2_GEMM` (on before but on the B390) | 1 | 1 | 1 | 0 |
| `ARC_MOE_Q2_DOWN` | 2 | 2 | 2 | 0 |
| `ARC_MOE_RG_XMX`, `ARC_MOE_RG_FOLD` (on before on the B390) | – | 1, 1 | 1, 1 | 0, 0 |
| `ARC_MOE_LEAN`, the down in its 2D form (on before on the B390 without that form, 3.02 -> 2.95 ms in its kit) | – | 1 | 1 | 0 |
| `ARC_MTP_VOCAB` (the drafter's head; with `--mtp` only, about 110 MB on the 35B models, 210 MB on Qwen3.5 9B) | 65536 | 65536 (before) | 65536 | 0 |
| `ARC_MOE_GEMM_Q8` | – | 1 | 1 | 0 |
| `ARC_QSA_PAR` (the sparse attention's key selection, a long chat's 1-8 token passes) | – | from 32,768 blocks | from 32,768 blocks | 0 |
| `ARC_MOE_T1_AHEAD` (Q4_K experts only) | – | 1 | 1 | 0 |
| `ARC_MOE_RL_GU_S`, `ARC_MOE_RL_DN_S` (a check's 2-8 rows) | 2, 2 | 2, 2 | 2, 2 | 1, 1 |
| `ARC_MOE_GR_GU` 8, `ARC_MOE_RL_DN` 2 precise; `ARC_MOE_RL_GU` 4 fast (one token of Qwen4, a B50's) | – | on | on | 1, 1, 1 |
| `ARC_MOE_PLAN=qin` | 1 | – | – | `qin=0` |
| `ARC_MT_STACK` | 1 | 1 | 1 | 0 |
| `ARC_ROPE_TAB` | 1 | 1 | 1 | 0 |
| `ARC_NORM_ONE` (a token's norms read ahead and folded), `ARC_H8_ROWS` (rows nothing reads written too) | 1, 0 (2026-12-28) | 1, 0 | 1, 0 | 1, 0 |
| `ARC_GV_REGS` (one token's Q8_0 and IQ4_NL products through `gemv_v`) | 1 (2026-12-28) | 1 | 1 | 1 |
| `ARC_GEMV_ROUND` (one token's rows a sub-group: one round of the threads) | – | 2 (2026-12-31) | 2 | 0 |
| `ARC_GEMV_Q6_FIRST` (one token's Q6_K: every row's reads before the first is used) | – | 1 (2026-12-31) | 1 | 0 |
| `ARC_HC_UPMIX_SEQ` (`hc_upmix`'s products added one by one, one int8 pass) | 1 (2026-12-28) | – | – | – |
| `ARC_GV_SGNPOP`, `ARC_GEMV_PAIR64`, `ARC_GEMV_MT_Q2F` | 1, 0 (2026-12-27), 1 | – | – | 0, 1 (any rows, 2026-12-26), 1 (2026-12-27) |
| `ARC_DFL_P` (Qwen4's DFlash2) | 0.5 | 0.5 | 0.5 | 0.3 |
| `ARC_ATTN_PLAN` (`vb` on before on the 140T and the B390) | – | `vb=1`, Qwen4 `qfx=1` | Qwen4 `qfx=1` | `vb=0`, `qfx=0` |
| `ARC_INK_Q16_XMX` (Inkling 2: a prompt's NVFP4 experts on XMX) | – | 1 | 1 | 0 |
| `ARC_INK_MIX_BATCH` (Inkling 2: a prompt's block mixing with fewer barriers) | 1 | – | – | 0 |
| Inkling 2: `ARC_INK_SG`, `ARC_INK_F32SG`, its prompt attention on XMX | 3, 2, on | 3, 2, on | 3, 2, on | 0, 0, `ARC_ATTN_XMX=0` |
| `ARC_VIT_XMX`, `ARC_VIT_ATTN_XMX` (the encoders) | 1 (before), 0 | 1, 1 | 1, 1 | 0, 0 |

Left off on purpose:
- **Alchemist does not take it either:** `ARC_VIT_ATTN_XMX` on the 140T.
- **It fills a card's threads:** `ARC_GEMV_ROWS`, `ARC_HC_DOWN_WAVE`, the GEMVs' rows by thread count.
- **It is about the card's own memory:** the GEMVs' reads ahead (`ARC_GEMV_DB`, `ARC_GEMV_PF`), `ARC_QWEN_DSPLIT_FROM`.
- **An owner timed it slower with the very kernel of today:** `ARC_ATTN_PLAN`'s `fz=1` on the 140T (1,894 -> 2,253 ms,
  #127); on the B390 `ARC_GDN_AHEAD` (10.4-11 -> 17.5-18.5 ms a layer, #126; off on Lunar Lake too, not timed there).
  Both stay off (the user, 2026-12-26) until an owner times them faster. Off since before
  for the same reason: the wide tile's 2D block reads on the 140V / B390 (`ARC_GEMM_XW_2D`, two B390s under Windows,
  -13 and
  -15 %, #49, #75), 8 query heads a sub-group there (`gq=8`, a B390 -2.3 %, a 140V -0.7 %, #126, #128) and
  `ARC_W8_PARTIAL_GB=auto` on iGPUs (a 140T, -50 %, #5). Every new gain of the discrete cards still comes to these
  iGPUs, new DeltaNet and attention forms included.

**On although an owner timed it slower there before.** Those timings came before the wide H8 tile and DPAS / DPASW, so
they do not keep a form off: `ARC_HC_DOWN2` on the 140T (its DP4a form, `hc_down` +32 %, #127) and `ARC_HC_CNORM` with
`ARC_HC_UPMIX` on a 130V (622 -> 600 tok/s, #128). If your laptop's prompt got slower, try `ARC_XMX_SPEED=1` first.

**The split DPAS on the 140T / 130T.** Its driver does not list `cl_intel_subgroup_split_matrix_multiply_accumulate`, so
the kernels declare the function themselves; ocloc 26.40 builds the big tile so for `arl-h` (32 `dpasw`, no `dpas`). An
owner ran the instruction on a 140T: 0 of 128 values wrong, the same rate as `dpas` (Uzlopak, #127, 2026-12-24). This
engine's own tile has not run there. The start check compares it with the plain form bit for bit and drops it where it
differs; `ARC_GEMM_XW_DPASW=0` turns it off. Lunar and Panther Lake have no fused EUs, so no such DPAS.

### Data Center GPU Max (Xe-HPC) defaults (2026-11-21)

A Data Center GPU Max (Ponte Vecchio, device IDs 0x0BD0-0x0BDB) takes the B-series column above, with these
differences, from hibagus's one-stack Max 1550 sweeps (issue #48): `ARC_GVROWS` 1, `ARC_H8_NORM` 0, `ARC_H8_REUSE` 0,
`ARC_GEMM_XW_PF` 2 (PFD 1), `ARC_GEMM_XW_WGX` 8, `ARC_MOE_GR_GU` 4, `ARC_MOE_GR_DN` 8, `ARC_MOE_GRF` 256, `ARC_MOE_CG` 4.
Measured slower there, so not to use: `ARC_GEMV_PF=0 / 1` (-9.4 / -5.6 %), `ARC_GEMV_GRF=256` (-8.6 %),
`ARC_IQ3S_TILE=1` (-5.0 %), `ARC_GDN_CHUNK=1 / 2` (-9 / -15 %), prompt chunks below 4,096.

## 3. Every switch


All the switches (environment variables; each is read once per process):

| Switch | Default | What it does | Section |
|---|---|---|---|
| `ARC_GEMM_GRF=256` | 128 on GPUs with 16-lane XMX (discrete cards, Lunar / Panther Lake) | the dense prompt GEMM's register file | 16 |
| `ARC_MOE_GRF=128` / `256` | 128 on discrete cards with 16-lane XMX since 2026-11-16 (a Pro B70's 35B 8K prompt 5,377 -> 5,612 tok/s, issue #27; a B60 neutral), 256 elsewhere. There the layouts that spill at 128 take 256, but for Inkling 2's layout 8 and every model's gate / up of layout 100, faster at 128 (2026-12-16, #121, #122) | the MoE expert GEMMs' register file (the same logits) | 16 |
| `ARC_MOE_CG` / `ARC_MOE_WY` | 1 / 1 | sub-groups per work-group of the MoE expert GEMM (prompt chunks of 1,280+ tokens): along a tile's columns (its activation rows shared through L1) / along the tiles, mostly one expert's (its weights shared). Bit-identical at every shape. A B60's 35B 16K prompt spent 1.55 s of 5.08 in these GEMMs (+0.26 s `decode_w8`), about 21 TOPS against ~50 for the dense GEMMs; laptop: no gain (2026-11-07) | 16 |
| `ARC_MOE_RL_GU` / `ARC_MOE_RL_DN` = 1..8 | 1 / 1 on every kind, but the B-series on Qwen4 / Flash Next (2026-12-10, #121, three B60s): down 4 in both modes, gate / up 4 in the fast mode; the precise mode's gate / up takes 4 rows a sub-group instead (`ARC_MOE_GR_GU` 4, one token only); precise generation +1.6 % on a B60. The fast gate / up since 2026-12-12: 4 for every type up to 1,280 threads, above (a B70) only for IQ1 / IQ2 / IQ3 experts (#122) | one token's experts (`moe_gateup_q` / `moe_down_q` at TM 1): a sub-group takes R groups of its rows in turn, so the grid is R times smaller and a work-group stages its decode tables once for R times the rows. Bit-identical (the 35B, Qwen4 both modes, Inkling). The laptop, 2026-12-06: the kernels ~7 % faster in `moe_bench` at R 4, but tg256 at 4K / 32K within the drift (the 35B +0.4 / -1.2 %, Qwen4 precise +4.5 / +0.5 %, fast +1.5 / 0 %), so it stays off. Not for NVFP4 down rows (Inkling's form spilled 32 bytes on Meteor Lake). A discrete card to measure | – |
| `ARC_MOE_PLAN=qin=1` (alias `ARC_MOE_DN_QIN=1`) | on Xe-LPG (the 125H) since 2026-12-11 (`kMoeXeLPG`: the laptop's precise tg +0.9 % / +1.4 % after 512 / 4K, the fast mode even) and on Alchemist since 2026-12-24 (`kMoeXeHPG`: an A770, with the routing fold below, the Qwen3.6 35B +2.5 %, Qwen4 +2.6 %); off on every other kind, the 140T included (`zero/gemm/kind_defaults.h` `KindMoe`); `ARC_MOE_PLAN=qin=0` off | one token's `moe_down_q` quantizes its f32 input itself, each 32-value block, and the `moe_quant` launch goes (one fewer a MoE layer). Bit-identical (the 35B, both modes, 512 / 4K). Since 2026-12-11 in the precise mode's two passes too, and on every down type (the K-quants' staged window as well), not padded experts or the down with mins (`qin 1 (not on ...)` in the plan line when asked for there). Its register file and rows from ocloc 26.40's spill scan: the precise mode at 256 (IQ1_S / IQ3_XXS / IQ3_S at 2 rows), the fast mode at the plan's own but Q3_K / Q5_K / Q6_K / IQ2_XS / IQ3_S / IQ2_S at more than 2 rows at 256. The owners' runs: `-MoeDec` (section 0, item 7) | 16 |
| `ARC_MOE_PLAN=wave=1` | off on every kind (`KindMoe` `wave`) | one token's gate / up and down take the row groups a sub-group runs in turn (`GU_RL` / `DN_RL`: 1, 2 or 4) whose launch leaves the least of its last wave idle on this GPU (its hardware threads, half at 256 registers; `gemm::wave_rl`), instead of the kind's `ARC_MOE_RL_*` defaults (plan-b60-generation step 2d). Not where `ARC_MOE_RL_GU` / `_DN` is set, nor NVFP4's down rows. Bit-identical. A kind's default only where its `-MoeDec` sweep measures it faster | 16 |
| `ARC_MOE_PLAN=slab=1` (`slab_gu`, `slab_dn`, `slab_min`) | off on every kind (`KindMoe` `slab`; 16 / 4 / 96) | a prompt chunk's expert products in the tile that decodes its own weights (`gemm.cl -DW8_INLINE`), each expert's weights read once and no `decode_w8`, at 256 registers: where the chunk has `slab_min` tokens an expert or more on average, `slab_gu` sub-groups a work-group for gate / up, `slab_dn` for down (QUEUE row 23). Each form's first launch is checked against `decode_w8` + the tile, bit for bit; a form that differs keeps that path, said in a line. Not where `ARC_MOE_W8_INLINE` is set. From `pp_kit slab` on a B580 (the same bits): -12 to -21 % from 128 tokens an expert, slower at 64. A kind's default only where an owner's prompt A B B A measures it faster | 16 |
| `ARC_GEMM_TM` / `_RG` / `_WGY` / `_SPLIT` / `_CG` | 16 / 4 / 8 / 17 / 1 | the int8 prompt GEMM's tiles | 16 |
| `ARC_NO_XMX=1` | XMX where the GPU has it | DP4a only | 16 |
| `ARC_GEMM_XW_PF=0` / `1` / `2` / `3`, `ARC_GEMM_XW_PFD=1` / `2` / `4` | 16 lanes: 1 / 1 (since 2026-11-14), 3 / 2 with the 2D form (since 2026-11-17, a Pro B70's 27B 4K prompt 2,853 -> 2,897 tok/s); 8 lanes: 1 in the Arc 140T preset (the 140T and Alchemist, since 2026-11-16: the 140T's 27B 8K prompt +2 %), off elsewhere | the wide-tile H8 GEMM prefetches the weights (1), the activations (2: 2D loads on 16 lanes, the packed layout on 8) or both (3) of the chunk `PFD` chunks ahead into L1. The 140T's `xw_peak --probe` (issue #5, 2026-11-16): 85 % of the XMX peak at 32 x 32 with the data in L1, ~33 % in the engine. Bit-identical (checked at start) | 9 |
| `ARC_MOE_RG_XMX=1` / `0` / `ARC_MOE_RG_XEMU=1` | on for the B-series since 2026-12-08 where moe_rg runs anyway (a two-pass model's chunks such as Qwen4's, chunks under 1,152 tokens, down projections; a B60's Qwen4 UD-IQ4_XS precise 4K 805 -> 841 tok/s, #121) and for Xe3-LPG since 2026-12-16 (a B390, #126, the same: 514 -> 589 tok/s) (gemm::KindEntry::moe_rg_xmx; `=0` off); moe_rg in place of decode + GEMM only with `=1`; off elsewhere (**a Pro B70, 2026-11-17: the 35B's 4K prompt 5,177 -> 4,371, 16K 5,435 -> 4,465 tok/s, slower: stays off**, issue #27) | the MoE expert GEMMs of prompt chunks on XMX from the raw expert rows (moe_rg with DPAS for IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS and the per-32 types; since 2026-12-08 Q4_K / Q5_K too on 16 lanes, where `ARC_MOE_RG_KQ` takes them: a Qwen4 UD-IQ4_XS layer's Q4_K down kept the whole layer off XMX), instead of decode + GEMM from 320 tokens a chunk; Flash Next's down projection too. Bit for bit the DP4a moe_rg's and decode + GEMM's results (checked per expert type at its first use). `_XEMU`: DPAS emulated, tests on a GPU without XMX. A B60 / B70 to measure (the plan's X1) | – |
| `ARC_MOE_X8=1` | off (2026-11-24, opt-in until an A770 measures it) | the MoE expert GEMMs of prompt chunks (decode_w8 + the tile GEMM, chunks of 1,152+ tokens) on 8-lane XMX: `gemm_x8.cl -DMOE_TILES`, for Alchemist and the 140T where XMX is on. Checked at start bit for bit against the DP4a tile kernel; a difference keeps DP4a for the tiles only. An A770's 35B spent 52-57 % of its prompt in the DP4a expert GEMMs and decode_w8 (#45): `bench\gpu_sweep` row `ARC_MOE_X8` | – |
| `ARC_MOE_XW8=1` | off (2026-12-08, opt-in until an A770 or the 140T measures it) | the same expert tiles on 8-lane XMX in wide tiles: `moe_xw8.cl`, 16 tokens × 32 columns a sub-group for the layout with one scale per 32 values (101), 16 × 16 for the per-16 layout (100), two column sub-groups a work-group; gemm_x8's tiles are 16 × 8, so each activation load feeds two or four times the columns, at 256 registers without spills (ocloc 26.40, arl-h and dg2-g10: 241 registers in use for 101, 230 for 100). `=16` takes 16 columns for 101 too (228 in use), for the owners' A B. On an 8-lane iGPU whose XMX stays off (the 140T for Qwen4), the switch alone checks and uses these tiles by themselves, the dense GEMMs on DP4a (`ARC_MOE_XW8_TEST=2` / `3` tests that path on a GPU without XMX). Qwen4 reaches them in fast mode's long chunks, and in precise mode with `ARC_MOE_Q2_GEMM=1` (gate / up). The same order of sums as the DP4a tile kernel: checked at start bit for bit against it, per layout, plain and SwiGLU; a difference keeps the other kernels. Takes precedence over `ARC_MOE_X8` for the layouts 100 / 101; `ARC_MOE_RG_XMX` still takes precedence over both where it applies. `bench\gpu_sweep` row `ARC_MOE_XW8` | – |
| `ARC_GEMM_W8X=1` / `16` / `0` | on for Nanbeige's products off H8 (its precise mode, `ARC_140T=0`) on Alchemist, for each weight layout the start check finds equal to DP4a and 3 % faster (2026-12-25), and on the Arc 140T / 130T, equal to DP4a, by architecture without the timing (2026-12-29); on an A770 even with DP4a at the start check (2026-12-30), so DP4a stays there; off elsewhere | the W8 prompt tile without H8 on 8-lane XMX in wide tiles: `gemm_w8x.cl`, 32 tokens × 16 columns a sub-group (`=16`: 16 × 32), two column sub-groups a work-group sharing the token rows (the split DPAS), layouts 100-103 and 8 (Q8_0's form). The min term of 102 / 103 runs on DPAS too. ocloc 26.40, dg2-g10, layout 101: 21 instructions and 1.6 loads a DPAS in the loop, against ~110 and ~13 of `gemm_x8`, which an A770 ran slower than DP4a (4.6 against 2.7 ms, 512 × 17,408 × 5,120). Bit for bit gemm.cl's DP4a, checked at start a layout at a time: one that differs stays on DP4a. `=1` / `=16` skip the timing and take any model | – |
| `ARC_MOE_RG_GRF=256` / `128` | 128 on Lunar Lake since 2026-12-09 (gemm::GpuDefaults::moe_rg_grf128), 256 elsewhere | `moe_rg`'s DP4a form (a prompt chunk's experts) at 128 registers: every form 0 scratch messages at 128 on lnl-m (ocloc 26.40, 8 types, with and without `-DRG_IMUL` / `-DXCACHE`), the same instructions as at 256. A 140V, Qwen4 35B-A3B UD-IQ3_S precise pp4096 195.5 -> 221.6 tok/s with the one-token tile's `fit` (#128). The XMX form, the folded passes and Inkling's up pass stay at 256. Bit for bit | – |
| `ARC_MOE_RG_KQ=1` / `0` | on for Xe-LPG and Alchemist since 2026-12-08, for the 140T since 2026-12-09 (tof06, #127, Qwen4 UD-IQ4_XS precise pp4096 A B B A 203 -> 319 tok/s, +57 %), for Lunar Lake since 2026-12-09 (a 140V, #128, Qwen4 UD-IQ4_XS precise pp4096 147.0 -> 279.0 tok/s, +90 %; with `ARC_HC_W8` 304.2, 2.1x; measured 2026-12-08, missed then), for the B-series and Xe3-LPG since the same day's owners' runs (a B580's experts at 4K 5,767 -> 2,964 ms, #123; a B390 276 -> 460 tok/s, #126) (`=0` off there; gemm::KindEntry::moe_rg_kq); off on the other kinds until measured (`=1` on) | moe_rg for Q4_K / Q5_K experts too, with their mins (`decode_moe.cl` `RG_MIN`), so layers of Unsloth's UD files (Qwen4 35B-A3B UD-IQ4_XS: down Q4_K) take moe_rg instead of the per-tile kernels. DP4a only (not with `ARC_MOE_RG_XMX`'s XMX form). The laptop: Qwen4 precise pp4096 +23 %; KL-checked, not bit for bit (docs/before-after.md 2026-12-08) | – |
| `ARC_HC_DOWN_GRF=128` / `256` | 128 on the 140T since 2026-12-19 (Qwen4 fast pp4096 622 / 637 -> 653.6 / 653.5 tok/s, +2.7 %, #127), 256 elsewhere (opt-in since 2026-12-18) | Qwen4 / Flash Next prompts: the mixers' down product (`hc_down`) on the DP4a tile with 128 registers a thread, every other product as before. A 140T with every GEMM at 128: `hc_down` 747.5 -> 613.5 ms, the prompt 31 % slower (#127); the switch is for that one product. Bit for bit | [before-after.md](before-after.md) |
| `ARC_HC_W8=1` / `0` | on for the B-series, Xe3-LPG, Xe-LPG and the 140T since 2026-12-08, Lunar Lake since 2026-12-09 (a 140V, Qwen4 UD-IQ4_XS precise pp4096 147.0 -> 154.9 tok/s, `hc_gemm_f32` 2,336 -> 125 ms, #128), Alchemist since 2026-12-10 (an A770, #125, Qwen4 35B-A3B UD-IQ4_XS precise pp4096 A B B A 809.8 / 809.9 -> 846.9 / 848.4 tok/s, +4.7 %, the mixers 654 -> 432 ms; with `ARC_MOE_Q2_GEMM` 959.1 / 961.6, +18.7 %; a 140T with `ARC_MOE_Q2_GEMM` and the attention plan's vb, Qwen4 precise pp4096 177.2 / 178.9 -> 196.9 / 197.7 tok/s, #127; a B580's mixers at 4K 900 -> 231 ms, #123; a B390 276 -> 289 tok/s, #126; Meteor Lake 125Hs precise pp4096 +10 % and 183.27 -> 199.38 tok/s, #129; gemm::KindEntry::hc_w8; `=0` off), off elsewhere | Qwen4 / Flash Next's mixers of prompt chunks (`hc_down` / `hc_up`, f32 in both modes) as int8 GEMMs on the exact int8 rows (`ARC_HC_Q8EXACT`'s Q8_0 down, Q8S up), the inputs per 256 values in two passes (values, then their rounding residual); `hc_gemm_q8s` for the Q8S rows. DP4a, every GPU. The laptop: precise pp4096 +7 %. KL-checked, not bit for bit (docs/before-after.md 2026-12-08) | – |
| `ARC_HC_W8_ONE=1` / `0` | on for Alchemist since 2026-12-25 (every Alchemist card with DPAS and the 140T / 130T since 2026-12-26; Xe-LPG without XMX since 2026-12-27), off elsewhere | fast mode only: the down projection of `ARC_HC_W8`'s mixers in one int8 pass with activation scales per 32 values, not two passes per 256. KL-checked, not bit for bit: an A770's 4K prompt -4.7 % GPU time, the KL level (rwbautech-coder, #125, #307; docs/before-after.md) | – |
| `ARC_HC_EXACT=1` | off (opt-in, 2026-12-26; the Arc 140T / 130T only) | the mixers' Q4_K matrices (Qwen4 UD-IQ2_XXS: 80 up projections) loaded as their own steps, exact, as on every other GPU, where this kind requantizes them to Q8_0 (`hc_gemm_f32` lost the GPU on f32 rows, #127). Only where the int8 GEMMs can take the matrix, and those then take its prompt chunks even with `ARC_HC_W8=0`, so none reaches `hc_gemm_f32`. Not run on a 140T yet: measured on an A770 with the 140T's defaults (docs/before-after.md) | – |
| `ARC_HC_UPMIX=1` / `0` | on for Xe-LPG (a 125H, Qwen4 UD-IQ4_XS fast pp4096 +6.8 %), the Arc 140T, Alchemist and the B-series since 2026-12-15, Panther Lake (B390) since 2026-12-16 (with `ARC_HC_CNORM`: a B390 +25 % fast, +7 % precise; a 140T +14.6 % fast, +6.1 % precise; an A770 +4.1 % fast, +2.1 % precise; a B580 +10.8 % fast, +6.2 % precise; a Pro B60 +9.7 % fast), Lunar Lake since 2026-12-22 without `ARC_HC_CNORM` (a 130V +9 % fast, +1.4 % precise; a 140V +4.5 % / +1.1 %; #128); off elsewhere until a card measures it | Qwen4 only, with `ARC_HC_W8`'s int8 mixers: the up projection's two passes and the gated mean of a prompt chunk in one launch (`zero/kernels/hc_x.cl`), the gates kept in registers; bit for bit, checked at each form's first use. `=8` / `16` / `32`: on, with so many tokens a sub-group (default 32 with 16-lane XMX, 8 on Alchemist since 2026-12-23 and on Xe-LP, 16 with DP4a elsewhere) | – |
| `ARC_HC_Q6S=1` / `0` | on for Alchemist since 2026-12-24 (`hc_q6s`), off elsewhere | the mixers' Q6_K rows on the GPU as their own 6-bit steps with one f32 and 16 int8 scales (224 bytes a superblock, `-DHC_Q6S` / `-DHX_Q6S`), not as int8 with 16 f32 scales (320): the same sums bit for bit, 60 MiB less for Qwen4 UD-IQ4_XS. An A770: generation +0.7 % fast, +1.0 % in the default mode, prompt -0.1 %. A 245K's iGPU: `hc_up1` 5 % slower. The B-series not measured yet |
| `ARC_HC_UPMIX_2D=1` / `0` | on for the B-series since 2026-12-23 (`hc_upmix_2d`), off elsewhere | `hc_upmix`'s activation rows in 2D block reads on 16-lane XMX (`-DHX_2D`, 128 registers: 8 tokens fast, 16 precise, `wgy` up to 8), each row's scale read once, bit for bit; a form that does not build or differs keeps the single reads. A B580: `hc_upmix` -30 to -45 %, Qwen4 pp4096 fast +3.4 to +4.8 %, precise about +1 % |
| `ARC_HC_UPMIX_X8=1` / `0` | on for Alchemist (with DPAS) since 2026-12-23 (#284, `hc_upmix_x8`), off elsewhere | `hc_upmix` on 8-lane DPAS (`-DHX_XMX8`, 128 registers: 8 tokens fast Q8S/Q4S, 16 precise/Q8_0, `wgy` up to 8; `=0` off; `=2` emulates `-DX8_EMU` on 8-lane GPUs without XMX), bit for bit; on build failure keeps the fused DP4a form | – |
| `ARC_FN_QWEN4=1` / `0` | on in balanced and precise on Alchemist since 2026-12-31 (two A770s, IQ3_S, #308: precise +1.2 % over a 3,584-token prompt, balanced mixed; KL on code 0.0006 / 0.0004), where it means `ARC_HC_CNORM` and the two planes; off elsewhere, not timed, and in fast mode, which needs `ARC_H8_DENSE=0` with it (`docs/design-three-modes.md`) | Flash Next with the settings that were Qwen4's alone: the GPU kind's `ARC_HC_CNORM` (bit for bit), `ARC_GDN_AHEAD`, in fast mode `ARC_H8_DENSE` and the plan's `qfx`, in the precise modes the dense products in two planes (`ARC_H8_DENSE=1` with `ARC_H8_W2=2`); a DFlash2 drafter's learned mix (`ARC_DFL_MIX`; by `=1` only, not by the default: not timed). `=0`: none of it. Each one's own switch still wins. Its saved chats and system prompts have a folder of their own (`-q4`). On the synthetic model `ARC_H8_DENSE` causes all of fast mode's higher KL (0.0002 -> 0.0019 over 1,500 tokens, B580 and A770; 0.0002 again with `ARC_H8_DENSE=0`). Left out: `ARC_MOE_ONE` (it does not take Flash Next's padded experts), 4,096-token chunks on a B580 / A770, the image encoder's XMX forms |
| `ARC_HC_CNORM=1` / `0` | on for Qwen4 on Xe-LPG (a 125H, UD-IQ4_XS pp4096 +12 % fast, +3.9 % precise), the Arc 140T, Alchemist and the B-series since 2026-12-15, Panther Lake since 2026-12-16, in the mixers whose `ARC_HC_UPMIX` form reads the streams (`=1`: in all); off on other GPUs until a card measures it, and for Flash Next but in balanced and precise on Alchemist (`ARC_FN_QWEN4`, 2026-12-31) until `--dump-logits` of `0` and `1` match on a real file (release 2026.12.15.01 had it on there too on Xe-LPG) | Qwen4 / Flash Next: a prompt chunk's combine done inside the next mixer's norm (`hc_norm_quant -DHN_ADD`); with `ARC_HC_UPMIX` (Qwen4) the normed streams are no longer stored either, `hc_upmix` makes them from the streams and their 1 / rms. Bit for bit, no new VRAM | – |
| `ARC_HC_CNORM_ILP=1` / `0` | on for the B-series since 2026-12-25 (a B60 +1.2 %, a B580 +0.4-0.9 % prompt, #302), the B70 since 2026-12-30 (+0.2-0.5 %, #122), and the iGPUs with 16-lane XMX; off elsewhere | `hc_cnorm` / `hc_norm` (a prompt chunk's mixer norms): every stream's values read in one loop before the reductions, instead of each stream's reads after the last stream's reduction (`-DHN_HC`). Bit for bit. The laptop's 125H was already at ~95 % of its bandwidth there and measured it a little slower (422 -> 429-440 ms). |
| `ARC_QSA_FX16=1` / `2` | off (2026-12-08; slower on two Pro B60s: attention 399 -> 470 ms at 4K, 4,382 -> 8,285 ms at 16K, [#121](https://github.com/rizagp/inferzero/issues/121)) | Qwen4 / Flash Next's precise-mode prompt attention (QSA's selected blocks) as flash attention on XMX in f16 (`zero/kernels/attn_fx16.cl`) instead of `attn_fa`'s f32 FMAs: 8 tokens a sub-group, f16 q / K / V, f32 sums, P in f16. Chunks of more than 8 tokens; decode keeps `attn_fa`. `1` on 16-lane XMX GPUs, `2` with the DPAS emulated on any GPU (the laptop's check, slow). `ARC_QSA_FX16_WG=NT,NH` its work-group (default `4,1`). Heads of 256 dims only. Checked at first use against `attn_fa` on random data (the start line prints the max difference; more than 2e-2 of the output range: `attn_fa`, "please report"). No spills (ocloc 26.24 / 26.40, Xe2 / Xe3). KL-checked, not bit for bit (docs/before-after.md 2026-12-08) | – |
| `ARC_MOE_RG_FOLD=1` / `0` | on for the B-series since 2026-12-08 (a B60's Qwen4 precise 4K 841 -> 912, 16K 733 -> 786 tok/s on top of XMX, #121) and for Xe3-LPG since 2026-12-16 (a B390, #126: 589 -> 616 tok/s on top of XMX) (gemm::KindEntry::moe_rg_fold; `=0` off), off elsewhere | a two-pass model's (Qwen4's) moe_rg in one launch for both passes (`decode_moe.cl -DRG_Q2A / -DRG_Q2S`: each weight block decoded once for both), and Flash Next's silu(gate) x up in the up pass's store instead of `moe_gelu_mul`: 7 launches a layer -> 3 on XMX. Bit for bit. Not Q4_K / Q5_K (their folded DP4a form spills on ptl-h) nor the 8-lane XMX form. The laptop's DP4a: IQ4_XS gate / up 2x slower with it (829 -> 1,764 ms at pp512) | – |
| `ARC_MOE_Q2_GEMM=1` / `0` | on for the B-series since 2026-12-16 (a B580, #123, Qwen4 GSQ-RCO IQ3_S precise, A B B A, equal logits: pp4096 1,331 -> 1,368 tok/s, pp16384 1,248 -> 1,281; nothing for files whose gate / up are Q4_K / Q5_K, such as UD-Q4_K_XL), for Xe-LPG since 2026-12-08 (the laptop's 125H, Qwen4 precise pp4096 238.4 -> 279.2 tok/s) and the 140T (with `ARC_HC_W8` and vb, +10.9 %, #127), Alchemist since 2026-12-10 (an A770, #125, Qwen4 35B-A3B UD-IQ4_XS precise pp4096 A B B A 810.4 / 809.3 -> 912.7 / 911.8 tok/s, +12.6 %; with `ARC_HC_W8` 959.1 / 961.6, +18.7 %), Lunar Lake since 2026-12-20 (a1ex4's 140V, #128, Qwen4 UD-IQ4_XS precise pp4096 plain X Y Y X plain 290.8 -> 333.6 tok/s, +14.7 %, `moe_gateup` 4,331 ms on DP4a -> 1,898 on XMX); off on the other kinds until measured (gemm::GpuDefaults::moe_q2_gemm) | a two-pass model's (Qwen4 precise mode's) prompt chunks of 1,280+ tokens: gate / up through decode + GEMM instead of moe_rg, each group of experts decoded once, the GEMM on the values then on their residual, added, silu(gate) x up after both. Gate / up of Q2_K / Q4_K / Q5_K types stay on moe_rg (the GEMM's tiles have no min term), and so does the down projection of every type unless `ARC_MOE_Q2_DOWN=1` (next row). Not where moe_rg is on XMX. KL against f32 as moe_rg's | – |
| `ARC_MOE_Q2_DOWN=1` | off everywhere (2026-12-09: the laptop +1.7 % by GPU time, within its run-to-run drift, for about twice moe_rg's KL) | with `ARC_MOE_Q2_GEMM`, the Q4_K / Q5_K down projection of those chunks through decode + GEMM too, with the mins: the W8 layout 103 / 102 (`decode_w8 -DW8_MINS`) and an expert tile with the min term (`gemm -DMOE_TILES -DQTYPE=103`, TP 2: no spills on mtl-h / arl-h / dg2-g10 / bmg-g21, ocloc 26.40), the per-16 activation sums from `moe_quant -DMSUM` (about 4 MiB more VRAM). The laptop's Qwen4 35B UD-IQ4_XS precise pp4096: `moe_down` ~2,680 -> ~1,965 ms, `decode_w8` ~750 -> ~1,210 ms; KL 0.00350 -> 0.00569 (prose 480, max 0.112), 0.00176 -> 0.00331 (code 480), the same top token 98.1 / 98.7 %. The old route without the mins gave 0.0104. For the owners of Xe-LPG / the 140T to measure (A B B A at 4K) | – |
| `ARC_MOE_Q2_DOWN=2` (`=3`: with `=1`'s) | on for the B-series and Alchemist since 2026-12-23 (the box's B580 and A770, Qwen4 UD-IQ2_XXS precise pp4096 A B B A: +7.6 % / +11.4 %; KL 0.0080 / 0.0062 prose / code against 0.0070 / 0.0066, the same top token 98.0 % against 97.9 %; the B60 / B70 extrapolated), off on the iGPUs | the down projections without mins that `decode_w8` gives exactly (IQ2_XS, IQ2_S and the other W8 types) through decode + GEMM in precise mode's long chunks, two passes as gate / up, on the plain expert tile: XMX where it is on. `moe_rg` has no XMX form for their per-16 scales, so they ran on DP4a: a B580's Qwen4 UD-IQ2_XXS precise pp4096 spent 504 ms in its IQ2_XS / IQ2_S down at 8-10 TOPS, where fast mode's down runs on XMX at 29. The Q4_K / Q5_K down stays on `moe_rg` (`=3`: as with `=1`). Not bit for bit with `moe_rg` (the same operands, the sums in another order) | – |
| `ARC_MOE_RG_TH=8` | off: 16 (the whole tile) on every kind (2026-12-08; gemm::KindEntry::moe_rg_th) | moe_rg's 16-slot tile in two halves of 8 (`decode_moe.cl -DRG_TH=8`): each half over the whole row, half the sums live, the weights decoded twice. Bit for bit. Removes the 32-byte-register kinds' spills with the users' compiler (ocloc 26.40, 256 registers, every expert type with and without XCACHE: arl-h up to 28 scratch messages, dg2-g10 up to 92, mtl-h up to 94 -> 0, but mtl-h Q4_1 10 -> 189). The laptop's 125H, whose driver builds the whole tile without a spill, is slower with it: Qwen4 UD-IQ4_XS pp4096 205 / 215 -> 168 / 176 tok/s (A B B A). Not Xe-LP (tgllp spills with both forms). Where the driver spills the whole tile, the rebuild takes the halves by itself, but on Xe-LPG iGPUs and Alchemist, whose default keeps the whole tile (`GpuDefaults::moe_rg_whole`, 2026-12-25: faster with its spill). `=16`: the whole tile kept on any kind. A 140T to measure | – |
| `ARC_MOE_RG_TM=32` / `64` | off: 16 on every kind (2026-12-08; gemm::KindEntry::moe_rg_tm) | moe_rg's XMX form on 16 lanes (the B-series, Xe2 / Xe3 iGPUs) in tiles of 32 / 64 slots (`decode_moe.cl -DRG_TM`): each expert weight row decoded once for 32 / 64 slots instead of once per 16. `moe_scan -DTM2` writes those tiles as a second list in the same launch; every other kernel, and the DP4a form that checks the XMX one at its first use, keep the 16-slot tiles. Bit for bit (each slot's steps are the 16-slot tile's). 0 scratch messages with the users' compiler (ocloc 26.40, 256 registers, bmg-g21 / bmg-g31 / lnl-m / ptl-h, every XMX expert type, with XCACHE and emulated); the 16-slot forms' code unchanged (the same ISA as before). Where the 8-lane form or `ARC_MOE_RG_TH=8` runs, 16. The B-series and the B390 to measure (pp4096 / pp16384, `ARC_MOE_RG_TM=32` and `=64` against unset), then the default where it wins | – |
| `ARC_VIT_XMX=1` / `2` | on for Qwen's image encoders but Flash Next's on the B-series since 2026-12-18 (a Pro B60 727 -> 420 ms, KL 0.00042; a B580 626 -> 360 ms), on the 140T and Alchemist since 2026-12-22 (a 140T 5,360 -> 3,901 ms, #127; an A770 1,427 -> 1,219 ms, #125; the same tokens), off elsewhere (docs/before-after.md 2026-12-16, 2026-12-18); `=0` off | The image and audio encoders whose weights stay in f16 (Qwen4, the Qwen3.6 35B, Flash Next, Gemma 4; a dense Qwen model only with `ARC_VIT_Q2=0`): their matrix products as f16 DPAS, 16 or 8 lanes by the GPU, instead of f32 multiply-adds (`zero/kernels/vit_x.cl`). Not bit for bit: each input row is rounded to f16 after scaling it by a power of two; the weights are unchanged and the sums stay f32. One picture, 32 tokens, emulated: KL mean 0.0010-0.0090, max 0.075, the same top tokens (docs/before-after.md). Checked at first use against the form without XMX on random data, which stays if they differ. `2`: the DPAS emulated on any GPU, for tests; `ARC_VIT_XMX_LANES=8` / `16` picks its lanes | - |
| `ARC_VIT_ATTN_XMX=1` / `2` | as `ARC_VIT_XMX`, since 2026-12-18 (both: a Pro B60 727 -> 260 ms, a B580 640 -> 226, KL at most 0.0007; a 140T and an A770 are slower with it: docs/before-after.md 2026-12-16, 2026-12-18); `=0` off | The attention of every Qwen image and audio encoder and of Gemma 4's image encoder, the dense models' included: scores and P . V as f16 DPAS, 16 or 8 lanes, after one launch a layer that lays the whole spans of 16 rows of K and V out for it in place. Not bit for bit: P is rounded to f16. 256 registers, but 128 for heads of 64 at 16 lanes. Checked at first use against `vit_attn_rows`, which stays if they differ. `2` and `ARC_VIT_XMX_LANES`: as above. `pp_kit vit` times it and the products without a model | - |
| `ARC_INK_SUMS=1` / `0` | on on Alchemist, the B-series, Xe-LPG and the iGPUs with XMX since 2026-12-28 (UD-IQ4_XS: an A770 40.0 -> 41.7 tok/s, a B580 45.3 -> 47.2, a 245K's iGPU 11.44 -> 11.56); off elsewhere | Inkling 2, one token and the drafts' rows, up to 8 rows (prompt chunks as before): the norms with the quantization and the state mixing (`ink_rmsnorm_quant`, `ink_rms2_quant`, their three-in-one forms, `ink_mix_sums`, `ink_mix_out`) with 0 to 5 barriers, not 10 to 21, and nothing read back; bit for bit, no GPU memory | – |
| `ARC_INK_F32_AHEAD=1` / `0` | on with 16-lane XMX since 2026-12-27 (a B580: a token of UD-IQ4_XS 18.2 -> 17.9 ms); off on Alchemist (an A770 is slower with it) and without XMX | Inkling 2, one token and the drafts' rows: the router and the sinks (`ink_mm_f32_sg`) ask for their whole row of f32 weights before the loop and read it in blocks; bit for bit, no memory | – |
| `ARC_INK_DOWN_RG=1` | off everywhere (2026-12-15) | Inkling 2 on 16-lane XMX: the prompt's expert down projection through moe_rg on the raw rows, in tiles of 64 slots (`ARC_MOE_RG_TM=16` / `32` another size), while gate / up stay on decode + GEMM. Without it the down takes decode + GEMM too, in tiles of 16. Chunks of 320+ tokens, layers whose down is not NVFP4 (moe_rg folds its two scales per 32). Checked against DP4a at a type's first use. A B70 and a B60 to measure (pp4096 / pp16384, unset against `=1`) | – |
| `ARC_W8SB_UNROLL=1` / `0` | on for the kinds with 16-lane sub-groups (B-series, Lunar Lake, Panther Lake, a Max) since 2026-12-08 (gemm::GpuDefaults::w8sb_unroll), off elsewhere | `decode_w8_sb` (the raw rows to W8 before the prompt GEMM, `decode.cl -DW8_UNROLL`) with its superblock loops unrolled. Rolled, they read the superblock's copy at run-time offsets, so it went to private memory: ocloc 26.40 bmg-g21 / bmg-g31 / lnl-m / ptl-h Q6_K 22, IQ4_XS 18, Q4_K with mins 34, requantized Q4_K 82 / Q2_K 62 scratch messages, the same at 256; unrolled 0, with requantized Q4_K / Q2_K at 256 on the B-series and Lunar Lake (`w8sb_q4k256`; Panther Lake 0 at 128). Bit for bit | – |
| `ARC_W8_ROWS=16` / `32` / `64` | 64 on Alchemist (an A770: `decode_w8` 137 -> 125 ms in Qwen4's 4K prompt, fast mode) and, by architecture, the Arc 140T / 130T since 2026-12-27; 16 on every other kind | `decode_w8_sl`: the rows of an expert a work-group decodes, so that more of them share one copy of the type's tables; fewer where they do not fit in 40 KiB of local memory; bit for bit | – |
| `ARC_PROMPT_GRF=128` / `256` | 256 since 2026-12-11: the W8 decode on Alchemist and the Arc 140T (gemm::GpuDefaults::w8dec_grf256), `gated_norm_quant`, `conv_state_update` and `hc_gate_mean_quant` on Alchemist (chunk_grf256); 128 elsewhere (but requantized Q4_K / Q2_K where `w8sb_q4k256` says so) | these prompt kernels' registers a thread, all of them on any kind when set. The W8 decode (`decode_w8_sb` / `_sl` / `_vb`) runs in prompts only; the other three take it over 8 rows, and 1-8 rows keep 128. An A770 (#125), the 27B IQ3_S pp4096: the decode 52.4 -> 15.9 ms; a 140T (#127): 160.9 -> 92.0 ms. Bit for bit | – |

| `ARC_MOE_SMALL_GRF=256` / `128` | 256 on Alchemist since 2026-12-08 (gemm::GpuDefaults::moe_small256); on the 140T only its prompt chunks' tiles since 2026-12-09 (moe_small256_chunks: its 1-8 token forms, built with `-DGU_TWO`, have 0 scratch messages at 128 on arl-h, the chunk tiles 5-174; tof06's 140T, #127, Qwen4 fast `--chunk 128` A B B A: tg16 13.24 / 17.26 / 16.61 / 14.76 tok/s, `--mtp` 16.12 / 17.98 / 17.55 / 16.50), 128 elsewhere | the per-tile expert kernels' smaller forms (`moe_gateup_q` / `moe_down_q`: prompt tiles of 4-8 tokens, MTP's verification, and Q3_K / Q5_K at 1-2 tokens) at 256 registers. With the owners' compiler (26.40) they spill at 128 on the 32-byte-register kinds: an A770's logs (#125) 1,024-1,696 bytes a thread; ocloc 26.40 dg2-g10 / arl-h / mtl-h up to 219 scratch messages, 0 at 256. Bit for bit. The laptop's 125H (Windows driver) 4 % slower with it at 128-token chunks, so not its default | – |
| `ARC_MOE_Q2F_GRF=256` / `fit` | fit on Xe-LPG, the 140T and Lunar Lake since 2026-12-09 (gemm::GpuDefaults::q2f_fit; a 140V's generation moe_down 221.5 -> 181.9 ms over 64 tokens, #128), Alchemist since 2026-12-10 (an A770, #125, Qwen4 35B-A3B UD-IQ4_XS precise `--bench-pp 512 --n 128 --prof-gen` A B B A: tg128 34.64 / 35.44 -> 36.72 / 36.15 tok/s, `moe_gateup` 251.5 -> 225.5 / 222.7 ms, -10.9 %; bit-identical SHA256, 0 spills), 256 elsewhere | precise mode's one-token expert tile (`moe_gateup_q` / `moe_down_q -DQ2F -DTM=1`) at 128 registers for the expert types that spill nothing there on the kind (ocloc 26.40, with and without the expert cache; `q2f_t1_fits128` in `zero/gemm/strategies/expert.h`). Meteor Lake: gate / up Q4_0, Q8_0, IQ2_XXS, IQ3_XXS, IQ4_NL, IQ4_XS; down Q4_0, IQ2_XXS, IQ4_NL, IQ4_XS. 140T / Alchemist: gate / up also Q6_K, down also Q2_K. B-series, Lunar / Panther Lake: the twelve types checked. The laptop's 125H, Qwen4 35B IQ4_XS gate / up 448 / 443 -> 407 / 406 ms over 64 tokens; every 256 form tried was slower ([kernel-limits.md](kernel-limits.md)). The 140T follows the 125H until its owner measures it. Bit for bit | – |
| `ARC_GRF=all=128` / `all=256` / `name=128,name=256,...` | not set: a test, never a default (2026-12-09) | every kernel's register file by hand, over the family switches (`ARC_MOE_GRF`, `ARC_MOE_SMALL_GRF`, the kinds' defaults): `all=` every program, a kernel's build name (`grf-names` lines in runz's `--prof` with `ARC_GRF` set) that kernel only; the names win over `all=`. One start-up line says the overrides. Failsafes: Xe-LP has no 256-register mode, so 256 is ignored there (said); a kernel whose launch asks more work-items than its build at the other register file takes keeps its own build (said); the spill warning still names any form that spills. The register file only: the same logits. `bench\gpu_sweep -Grf` sweeps it per model, phase and kernel ([kernel-limits.md](kernel-limits.md): 256 must beat 128) | – |
| `ARC_MOE_RG_XMX=1` on 8-lane GPUs | off (2026-11-24, opt-in until an A770 measures it) | moe_rg's 8-lane XMX form (`decode_moe.cl -DRG_SG8`): the expert GEMMs of prompt chunks straight from the raw rows, without the decode_w8 pass, for layers whose three expert types have one scale per 32 values (IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, the per-32 types); the same first-use check per type as on 16 lanes. Takes precedence over `ARC_MOE_X8` for those layers | – |
| `ARC_MOE_DPASW=1` | off: on an A770 faster than plain XMX in these kernels, slower than their DP4a default (Qwen3.6 35B-A3B, 4K prompt, GPU ms, 2026-12-26: `gemm_x8` 2,250 -> 1,856, `moe_rg` 2,236 -> 1,800, the default 1,566). Until that day the compiler turned the fused pair off there and the start check kept DP4a (skipzx-lab's A770, #45) | the split DPAS (dpasw, a fused EU pair) in `ARC_MOE_X8` and the 8-lane `ARC_MOE_RG_XMX`; the start check falls back to DP4a | – |
| `ARC_IQ3S_TILE=1` | off (**a Pro B70, 2026-11-18: slower**, 35.24 -> 32.7 tok/s, `gemm_gate` / `up` / `down` 176 / 167 / 173 -> 186 / 185 / 195 ms, hashes equal, issue #27) | dense IQ3_S rows (the 27B GSQ-RCO's FFN) repacked as planes in pairs of superblocks at load, in place; the one-token GEMV reads each lane's bytes by block reads without the local window and its barriers. Bit-identical. The laptop (bandwidth-bound) is no faster; the B70 (decode-bound, FFN GEMVs ~62 % of the bandwidth) to measure (plan G5, issue #27) | – |
| `ARC_MOE_GEMM_PAD=1` / `0` | on on discrete cards with 16-lane XMX since 2026-11-17 (a Pro B70's Flash Next 4K prompt 1,182 -> 1,414 tok/s, issue #27), off elsewhere | MoE models with padded experts (Flash Next: 640 in rows of 768): the gate / up of prompt chunks of 1,152+ tokens through decode + the int8 GEMM (XMX on discrete cards) instead of the per-tile DP4a kernel; down stays on `moe_rg`. Bit-identical (laptop, KL 0.00000). Slower on the laptop (no XMX: the decode of every expert costs more than the GEMM saves); a B70's Flash Next spent 45 % of its 4K prompt in the per-tile gate / up | – |
| `ARC_HOST_KEEP_GB` / `ARC_HOST_WEIGHTS_GB` | automatic (no cap since 2026-11-23) / automatic | a dense model larger than the card (the 27B on a 12 GB B580): the weights past what leaves `ARC_HOST_KEEP_GB` of the card free stay in pinned host memory, read over PCIe (once per prompt chunk, on every token in generation); at most the RAM free less 4 GiB. Automatic since 2026-11-18: the model's buffers and the context's KV cache, the card's whole reported memory. `ARC_HOST_WEIGHTS_GB=N`: N GiB there, 0 none. Bit-identical logits; generation slows with the share | d-dorok's B580 12 GB, PCIe 3.0, Linux, the 27B (issue #37): automatic 1.02 GiB in RAM at 4K (tg 3.53, pp 1,783), 1.63 at 16K (2.58, 1,865); `ARC_HOST_KEEP_GB=0.75` 0.49 GiB at both (4K: 7.08 / 1,877; 16K: 4.77 / 1,890), 12.24 GiB in use of the 11.33 reported with no slowdown at 16K; 0.5 at 4K: the prompt 701 tok/s. **On that card and driver, 0.75 is the setting to use**; the default keeps a margin for drivers that do not take the excess |
| `ARC_HOST_CPU=0` / `1` | on on discrete cards since 2026-11-19 (a B580's 27B 7.11 -> 13.70 tok/s with 0.49 GiB in RAM, 4.54 -> 11.88 with the default 0.85 GiB; d-dorok, issue #37), off on iGPUs | the weights `ARC_HOST_KEEP_GB` / `ARC_HOST_WEIGHTS_GB` put in host memory computed by the CPU for one token (`zero/cpu/engine_hostcpu.h`): each such matrix requantized at load to int8 with a scale per 32 (~1.1 bytes a weight of RAM), its GEMV on the CPU (AVX2, SSSE3 or plain C) against the GPU's int8 activations, only the vectors over the bus; a host wait per matrix. KL-checked, not bit-identical. For cards whose PCIe is slow next to their RAM (a B580 on PCIe 3.0: llama.cpp, which runs the layers it cannot fit on the CPU, 11.4 tok/s on the 27B against 7.1) | the laptop (the GPU reads host memory at full speed there, so no gain is possible): the 4B with 1 / 2 / 4 GiB on the CPU, KL against f32 token by token 0.00138 / 0.00156 / 0.00174 (all on the GPU 0.00336), generation 19.7 -> 13.1 tok/s at 1 GiB; the 27B with 0.5 GiB: the same 48 greedy tokens, 5.03 -> 4.22 tok/s. A B580 to measure (issue #37) |
| `ARC_W8_PARTIAL_GB=auto` / `N` / `0` | auto on discrete cards since 2026-11-16 (dense models whose weights are decoded just in time; not split models, MoE models or the 140T preset); on 16-lane iGPUs with a GPU share of 64 GiB or more since 2026-11-17 (at most 16 GiB until 2026-12-03, the size measured, then the room after the context as on a card, said at start; a B390's 27B 4K prompt 540-552 -> 583-592 tok/s with 16 GiB, issue #1); off on other iGPUs (a 140T's 27B with 26 GiB resident: 357 -> 176 tok/s, issue #5) | the decoded W8 copies of the layer matrices loaded first stay resident in the room the model, its buffers and its context leave, so a prompt chunk decodes only the rest (a Pro B70's 27B 4K prompt 2,490 -> 2,694 tok/s with 15.7 GiB resident, issue #27). `N`: N GB on any GPU. Bit-identical (one decoder) | 16 |
| `ARC_DRIVER_RESERVE_GB=N` | 0.5 on every GPU (1.2 until 2026-11-08) | GPU memory left to the driver in every memory plan (`--ctx auto`, the expert cache, resident weights); 0 to 8; also `--driver-reserve-gb N` | – |
| `ARC_XRAM_GB=N` / `0` | discrete cards: one GPU the free RAM less 16 GiB; a split model at most 32 GiB per GPU and 128 GiB in all (since 2026-11-17); iGPUs none | MoE experts read from the SSD kept in pinned host memory, copied to the card from there on a later miss; also `serverz --expert-ram-gb N` | [multi-gpu.md](multi-gpu.md) |
| `ARC_XPREDICT=1` / `stats` | off on every kind | streamed MoE models in one-token steps: layer l+1's router on layer l's MoE input, its top 8 experts not cached read from the SSD into staging while layer l runs, a record used only if the routing chose its expert (nothing evicted). For qwen35moe only (an allow-list; elsewhere `=1` is off, said once, nothing run; Qwen4's guesses caught 47-49 % of the misses at 2.1-2.7 wasted a caught). `stats`: the guesses' hit rate per layer, no reads, any standard-router MoE model. Bit-identical. The laptop, the 35B, tg128 cold: 4 GB +9.3 %, 8 GB +5.3 %, 14 GB (98 % hits) +0.8 %, mostly off. `ARC_XPREDICT_MIN=N`: engaged while the last 8 tokens missed >= N experts a token (4). `ARC_XPREDICT_BATCH=N`: records read together (2; 1 +5.1 %, 4 +9.6 %, 8 +8.0 % at 4 GB). A card with the RAM tier full to measure | – |
| `ARC_W8_RESIDENT=1` | off | MoE models that stream their experts: the dense matrices' W8 copies stay resident even when the experts do not all fit (an A/B test) | – |
| `ARC_W8_RESIDENT=0` | off | MoE models that stream their experts, on one GPU, with experts smaller than the card's memory (not DeepSeek-V4.1 / Inkling 2, and off elsewhere with a message): the dense matrices' W8 copies are decoded just in time and the expert cache takes their room; the prompt runs in chunks of max_chunk with its checkpoints on the server's token path (zero/engine_setup.h `plan_weights`), as with resident weights. A runz call with more tokens than max_chunk still goes layer by layer, as with no switch. Off elsewhere: said once, nothing changes | – |
| `ARC_X16=1` | off | the f16 XMX GEMM for W8 weights, on discrete cards with XMX and iGPUs with 8-lane DPAS (the 140T: `gemm_x16.cl -DX16_SG8`, since 2026-11-08); taken once its results match DP4a within f16 rounding. `ARC_X16_TRY=1`: on any GPU, DPAS emulated where it has none (tests). **A B60 (manoreken2, 2026-11-14): 27B 4K prompt 1,522 -> 1,522 tok/s, no gain: stays off.** | 9 |
| `ARC_140T=0` | on, on GPUs with 8-lane DPAS (the 140T, Alchemist) for Qwen dense models with weights decoded just in time; Muse Glimmer, Nanbeige4.3 and Spark-X2.6 take it by the same rule (Nanbeige4.3 and Spark-X2.6: KL and speed not measured yet, 2026-12-24) | the Arc 140T preset off: per GEMM, chunks of 512+ tokens take XMX + H8 on `gemm_xw8` (32 x 16, 256 registers, packed operands, `WGX=2`, the norm fused), shorter chunks and resident weights the DP4a default (140T 27B 4K: 214 before `gemm_xw8`, 390 tok/s on release .07). `=1` with `ARC_XMX_TRY=2`: the preset on a GPU without XMX, for tests. Alchemist cards (the same XMX as the 140T) take it since 2026-11-16, and since 2026-11-18 also where their decoded weights would fit and stay resident (an A770's 4B 4K prompt 3,600 -> 4,821 tok/s, KL 0.0039, issue #35; `--budget N` keeps resident DP4a, the log says why the preset is off); an A770's 27B 4K prompt 1,223 tok/s (issue #36). Its weights stay decoded just in time (no `ARC_W8_PARTIAL_GB=auto`) | 9 |
| `ARC_XMX_FORCE=1` | off | on Alchemist: XMX without the start's speed check, still checked against DP4a bit for bit. The iGPUs with XMX skip that speed check by themselves since 2026-12-26 | 9 |
| `ARC_X8_W=1` | off | 8-lane GPUs with `ARC_XMX_FORCE=1`: gemm_x8 with one sub-group for both 8-column halves of a 16-column group, the activations loaded once (ocloc `arl-h`: 28 % fewer memory messages and 17 % fewer instructions per DPAS, no spills at 256 registers and 16 tokens); bit-identical | 9 |
| `ARC_GEMM_GRF=128` on 8-lane GPUs | 256 there | the default register file for gemm_x8 too (no spills at 16 tokens without `ARC_X8_W`; spills with it or with 32 tokens, except H8). Since 2026-11-08 also the DP4a GEMM of iGPUs (it spills there: 6x slower on the 125H) | 9 |
| `ARC_GEMM_CG` on iGPUs | 1 | since 2026-11-08 also the DP4a GEMM of iGPUs without XMX switches, when set (bit-identical) | 9 |
| `ARC_GEMM_WPF=n` | off | the XMX prompt GEMM prefetches its weights n 64-value chunks ahead (4: the next superblock), within its column group; bit-identical (2026-11-08) | 9 |
| `ARC_H8_SWI=0` | on | `swiglu_quant` before an H8 down GEMM again; by default the rotation reads the up GEMM's output (silu(gate) * up in f32) itself and `swiglu_quant` is left out (2026-11-12, the same results: the 27B on the laptop +2-2.5 % a prompt; a B60's 27B 4K prompt with both 1,024.5 -> 1,080.9 tok/s, issue #4) | 9 |
| `ARC_FFN_GELU=1` | off (opt-in, 2026-12-24, not measured yet) | models whose FFN is gated through the exact gelu (Spark-X2.6): prompt chunks compute gelu(gate) * up in the up GEMM, as silu models do, so `swiglu_quant` is left out where the down GEMM is on H8 and `ARC_GEMM_XW_GU` applies | 8 |
| `ARC_H8_OUT=1`, `ARC_ATTN_FX=1`, `ARC_ATTN_XMX=1` for Muse Glimmer, Nanbeige4.3 and Spark-X2.6 | off on every GPU, whatever the kind's default (2026-12-24, not measured yet), but `ARC_ATTN_FX` for Nanbeige4.3: the kind's default since 2026-12-27 (a B580's 4K prompt +47 %, 32K 2.28x) | the attention output rotated by the kernel that gates it (bit for bit); the prompt attention as flash attention on 16-lane XMX, at the model's head size and with its sliding windows and rings (checked against `attn_q8` at start; needs a KL); `attn_q8` on 16-lane XMX (bit for bit) | 8 |
| `ARC_H8_REUSE=0` | on | H8 GEMMs on the same input (q / k / v, gate / up, qkv / z) rotate it before each GEMM again, instead of once (`h8_act`; 2026-11-12, the same results: the 27B on the laptop 400 -> 256 rotations a prompt, -30 % of their time) | 9 |
| `ARC_H8_FUSE=0` | on | H8's weight rotation after `decode_w8` again, instead of in one pass with the decode (`decode.cl h8r_decode`); the same values | 9 |
| `ARC_H8_GRF=128` / `256` | 128 on discrete cards with 16-lane registers since 2026-11-17 (a Pro B70's 27B 4K prompt 2,725 -> 2,772 tok/s, `h8_decode` 61.9 -> 43.7 ms, the same logits; issue #27), 256 on iGPUs | the H8 rotation kernels (`h8r_colmax`, `h8r_weights`, `h8r_act`, `h8r_decode`, `rmsnorm_h8r`) at 128 registers, twice the threads per core, on GPUs whose registers hold 16 floats (Xe2 / Xe3: the B-series, Lunar / Panther Lake); ignored on Xe-LPG (the 125H, 140T, 285H), where 128 spills 8-16 KB. ocloc `bmg` / `ptl` (2026-11-17): no spill in any of them at 128. The register file changes no arithmetic; a B60 / B70 / B390 to measure (`--prof`: `h8_decode`, `h8_act`) | – |
| `ARC_XMX_SPEED=1` | off | the start-time speed check (a model-sized GEMM, XMX against DP4a) on every GPU with XMX, and under `ARC_XMX_TRY` (tests): DP4a then stays where it is faster. Without the switch only Alchemist runs it, for models outside its preset (the iGPUs too until 2026-12-26) | 9 |
| `ARC_XMX_TRY=1` / `2` / `3` | off | tests on a GPU without XMX (or any GPU): the XMX check and switches as if it had XMX; `2` DP4a in place of DPAS (right), `3` a wrong kernel (the check must refuse it). With `ARC_140T=1`: the 140T preset emulated | 9 |
| `ARC_NO_SG8=1` | off | the 16-lane kernels on a GPU with 8-lane sub-groups (tests) | – |
| `ARC_GEMM_2D=0` / `ARC_GEMM_2D_PF=0` | on, where the driver offers them with XMX | the XMX prompt GEMM's activations by 2D block loads (one load for 8 token rows x 64 bytes), with a prefetch of the next 64 bytes; these switches turn them off | 9 |
| `ARC_H8=0` | on for Qwen dense models on GPUs with 16-lane XMX: discrete cards (with `ARC_GEMM_CG=4`) and, since 2026-11-17, iGPUs where XMX passed its checks (the B390, Lunar Lake: 1 column group); and in the 140T preset; since release 2026.11.26.03 also on Xe-LPG iGPUs without XMX (Meteor Lake, Arrow Lake-S: `h8_dp4a_`, every prompt chunk) for Qwen3.5 dense models whose decoded weights stay resident or that have a Q4_K / Q5_K FFN (the 4B's 4K prompt +2-5 % and KL 0.0122 -> 0.0017; the 9B +3-5 % at 4K, -16 to -29 % under 1K tokens; an Arrow Lake-S's 4B +3.9 % at 4K, +4.1 % at 512, #97). Not on Xe-LP (Iris Xe, UHD), whose compiler spills H8's rotation | H8 off (2026-11-08: B60 27B 512 / 4K / 16K 615 / 766 / 706 -> 677 / 1,024 / 937 tok/s with it; a B390's 27B 4K prompt 258-268 -> 546-560 with H8 on `gemm_xw`, KL 0.00175, issue #1) | 9 |
| `ARC_H8_PARTS=0` / `1` / `2` | the model's mode: 0 in every model's so far | the matrices H8 runs on where it is on: all it takes / not the FFN's down product / the FFN's gate and up products only. The others keep a scale every 32 values: more exact, slower prompts (KL and top tokens: docs/design-three-modes.md) | – |
| `ARC_HEAD_Q2=1` / `0` | the model's mode: off in every model's so far | the output head alone on two int8 passes, for a model whose other products run on one. One token reads the head's weights once for both. Not with a logit softcap, on Flash Next, Qwen4 or DeepSeek-V4.1. The greedy token is then found by a launch of its own | – |
| `ARC_H8=1` | off | the H8 GEMM (QUEUE 31.12): weights and activations Hadamard-rotated, int8 with one scale per column and per token; DPAS on XMX, DP4a else; iGPU too. Qwen models rotate the activations from f32 (`ARC_H8_INT=1`: from int8). `ARC_H8_SB=1`: one scale per 256 values, as the B60 ran it on 2026-11-06. `ARC_H8_D=1`: with random signs. On a B60's 27B the fastest so far (918 tok/s against 764); slower than the default on the laptop **A B60 on the 35B-A3B (manoreken2, 2026-11-14): 4K prompt 3,536 -> 3,491 tok/s, generation 73.8 -> 75.5; KL against the default 0.0077 (USAGE.md, 20 chunks), within the limit but no gain: stays off for MoE models.** | 9 |
| `ARC_GEMM_XW=1` | on where H8 is on by default (discrete cards since 2026-11-13, 16-lane iGPUs since 2026-11-17) (gemm_xw 32 x 64: a B60's 27B 512 / 4K / 16K prompts 691 / 1,067 / 979 -> 717 / 1,292 / 1,170 tok/s) and in the Arc 140T preset (gemm_xw8 32 x 16 at 256 registers, 2026-11-11: 27B 4K prompt 214 -> 299 tok/s); off elsewhere; `=0` off | the H8 (per-column / per-token scale) prompt GEMMs through `gemm_xw.cl` (QUEUE 33.4, 2026-11-11): a sub-group holds 32 tokens x 64 columns instead of 16 or 32 x 16, so each 64-value chunk of activations is loaded once for 64 columns and each column group's weights once for 32 tokens (twice the DPAS work per byte loaded). Bit-identical to `gemm.cl` (checked at start bit for bit; the laptop with DPAS emulated: the 4B's logits identical at every shape). `_TM=16/32/64` (32), `_NC=1/2/4` (16-column groups; 4 on 16 lanes, 1 on 8; 6 / 8 on 16 lanes for sweeps), `_GRF=128` (256); `_TRY=1`: on any GPU with H8, DPAS emulated where it has none (tests); `_LANES=16`: the 16-lane kernel on an 8-lane GPU, emulated (tests); `bench\xw_sweep.ps1`. ocloc `bmg`: 32 x 64 at 256 registers no spills (128 DPAS a superblock), at 128 registers 5.6 KB spilled; the smaller shapes no spills at either | 9 |
| `ARC_GEMM_XW_2D` | on on discrete cards since 2026-11-17 (`=0` off; iGPUs `=1`; `=2` the loads only) | a failed start check runs the plain form (a B60 under Windows fails the full form in the add modes, and its loads alone were slower than plain, 1,705 vs 1,726, issue #4; a B60 under Linux passes it, issue #19);  a Pro B70's 27B 4K prompt 2,768 -> 2,853 tok/s, 2,897 with the weights and activations prefetched 2 chunks ahead (then the default with it when `ARC_GEMM_XW_PF` / `_PFD` are unset; without 2D that prefetch is slower, 2,711), logits identical (joshdev-de, issue #27). 16-lane XMX with 2D block loads (B-series, Lunar / Panther Lake): `gemm_xw` reads a chunk's 32 activation rows in one 2D message, a column group's weights in one, and writes C 8 rows a message; the same bytes in the same DPAS operands (ocloc `bmg` / `ptl`: sends 489 -> 77, instructions 7,957 -> 6,866, no spills), checked at start, a failed check keeps the plain form. Not the 32 x 96 tiles (spill). A card to measure (2026-11-17) | - |
| `ARC_GEMM_XW_WGX=1` / `2` / `4` / `8`, `ARC_GEMM_XW_LOCK=1` | 4 on discrete cards with 16-lane XMX (since 2026-11-15: a Pro B70's 27B 4K prompt +3.7 %, issue #27), 2 in the Arc 140T preset, so on the 140T and Alchemist (since 2026-11-17: the 140T's 27B 4K prompt 368 -> 390 tok/s, issue #5), 1 on 16-lane iGPUs (the B390) and other 8-lane GPUs; `LOCK` off everywhere | `WGX` column sub-groups per work-group beside the token ones (the widest count up to it that divides a matrix's column blocks; fewer token sub-groups past 32 a work-group at 256 registers), so the work-group shares its activations in L1 as well as its weights; `LOCK` a split barrier around each 64-value chunk, the work-group in step. 16 lanes since 2026-11-15 (after another engine's prefill GEMM); 8 lanes (`gemm_xw8`) since 2026-11-17, with the packed 32 x 32 tile allowed (`_NC=2`); 8 lanes take 2 or 4 only. Bit-identical (checked at start; the laptop, DPAS emulated: the 4B's and 27B's logits identical; ocloc `arl-h`: no spills); `bench\xw_sweep.ps1 -Group` | 9 |
| `ARC_GEMM_XW_PACK=0` / `1` / `2` / `3` | 3 in the Arc 140T preset (the 140T, Alchemist), 0 elsewhere | 8 lanes: the activations (1), the weights (2) or both (3) written in `gemm_xw8`'s DPAS operand order by the kernels that make them (`h8r_act`, `rmsnorm_h8r`, `h8r_decode`, `h8r_weights`), no repacking pass. The 140T's `xw_peak` (2026-11-13): the 27B's FFN shapes 23.4 -> 25.0 TOPS at 4K. The same values in another order, checked at start | 9 |
| `ARC_GEMM_XW_DPASW=0` / `1` | on on discrete 8-lane cards (Alchemist) since 2026-11-23 (skipzx-lab's A770, the 27B 4K prompt 1,703.7-1,715.0 -> 1,774.4 / 1,772.1 tok/s, gemm_gateup 584.7 -> 538.9 ms, issue #45), off elsewhere | the big prompt tile's DPAS in its split form over fused EU pairs (`dpasw`): each sub-group of a pair reads half of the token operand from local memory. Bit for bit, checked at start; a failed check drops only it | 9 |
| `ARC_H8_NORM=1` / `0` | on in the Arc 140T preset since 2026-11-17 (the 140T's 27B 4K prompt 368 -> 382 tok/s, logits identical, issue #5), on on discrete cards since 2026-11-18 (a Pro B70: 2,890 -> 2,972 tok/s, `h8_act` 88.4 -> 60.3 ms, hashes equal, issue #27; the B60 of 11-14, 1,522 -> 1,509, was before the 128-register default), off on iGPUs except Xe-LPG with H8 for rotation blocks of up to 512 values (since release 2026.11.26.03: the 125H's 4B, `h8_act` + norm 297-305 -> 244-249 ms over a 4K prompt, logits identical; the 1,024-value form spills there and isn't built) | the norm of a layer's input and the H8 rotation of its rows in one kernel (`rmsnorm_h8r`), which leaves the rotated rows for the GEMMs that read them; bit-identical | 9 |
| `ARC_H8_SB`, `ARC_H8_INT`, `ARC_H8_D`, `ARC_H8_HB=N`, `ARC_H8_DEC_PRIV=1`, `ARC_H8_DEC_R=n` | off / off / off / 1024 / off / 4 | tests of H8: one scale per 256 values, the rotation from int8, random signs, the largest rotation block, `h8r_decode` loading each superblock into a lane's registers (as before 2026-11-14) instead of local memory, rotation blocks per work-group (1 / 2 / 4 / 8) | 9 |
| `ARC_GEMV_GU=1` | off | one token: the FFN's gate and up GEMVs in one launch of 2F rows instead of two of F (QUEUE 33.5, 2026-11-11), each row as in its own launch; bit-identical. The laptop: no faster (27B ~3 % slower); `decode_try.ps1` row `GEMV_GU=1` | 9 |
| `ARC_GDN_CONV_EPI=1` | off (2026-12-05) | one token: a DeltaNet layer's short conv and its history update run in the qkv GEMV's last step instead of the separate `gdn_conv` (one launch a layer fewer); not with the two-pass activations (Qwen4 / Flash Next precise), splits, drafts or batches; bit-identical. The laptop: not faster (the 35B-A3B 1.5-3 % slower, `gemm_qkvz` 73.0 -> 64.6 GB/s); B-series to measure | 16 |
| `ARC_GDN_SLOTS=1` / `=0` | the kind's (2026-12-28) | several chats in one step, one token each: a DeltaNet layer's short conv and recurrence (`gdn_conv`, `gdn_recur`) each run once for all of them, each chat on its own state, not once a chat, one after the other; on by default on Alchemist, the B-series, Xe-LPG and the iGPUs with XMX (Qwen3.5 4B with 8 chats, ms a step: an A770 32.5 -> 29.5, a B580 23.8 -> 22.3, a 245K 152.1 -> 149.1; one chat the same; the iGPUs with XMX not timed); bit-identical. Not in a pass that checks drafts |
| `ARC_GDN_NORM_EPI=1` | off (2026-12-07) | one token: a DeltaNet layer's gated norm and int8 quantization (`gated_norm_quant`) run at the end of `gdn_recur` instead of a launch of their own: the last of a superblock's 4 work-groups to finish does them (one launch a layer fewer); any model with DeltaNet, Qwen4's precise mode included; not on splits, drafts, batches or H8's rows; bit-identical. The laptop: flat (launches a token 27B 837 -> 789, 35B-A3B 632 -> 602, Qwen4 892 -> 862); B-series to measure | 16 |
| `ARC_X16_TM` / `_GRF` / `_CG` | 32 / 256 / 1 | its tiles and register file | 9 |
| `ARC_GEMV_GRF=256` / `128` | 128; 256 on the 140T / 130T since 2026-12-12 (Qwen4 fast +2.8 %, #127), and for the fused two-pass GEMV at 4+ rows a sub-group on 8-lane GPUs (2026-12-07) | the single-token GEMV's register file. On Alchemist and Xe-LPG the fused two-pass forms (Qwen4's precise mode, Gemma 4) spilled with 128 (Q5_K 36 scratch messages a thread, ocloc 26.24); with 256 none. `=128` keeps 128 for those too; bit-identical | 16 |
| `ARC_ROPE_TAB=0` / `1` | on on Alchemist and the B-series since 2026-12-12 (an A770's 27B tg128 +2.6 %, a Pro B60's Qwen4 precise +1.1 %; the other cards not measured), off on the iGPUs | the Qwen models' rotary angles from one launch a pass, not in every attention layer (`attn_prep`); not for batched conversations or image rows; 2 MB at a chunk of 8,192; bit-identical | - |
| `ARC_DFL_Q4=0` / `1` | on for Spark-X2.6 on every GPU since 2026-12-25 (with the drafter a B580 +3 to +5 %, an A770 +1 to +5 %; the other cards not measured), off for other models' GGUF drafters | a GGUF drafter's float matrices (`--dflash`: Spark-X2.6's DSpark file is BF16) loaded as Q4_0 rows, not Q8_0, as the safetensors drafters' are: 18 bytes read where Q8_0 has 34, about 47 % less GPU memory for them; the drafts can change, the answers not | - |
| `ARC_KV_BLK=1` | off, not measured yet | prompt chunks of the models on `attn_prep` (Qwen3.5 / 3.6, Muse Glimmer, Nanbeige4.3, Spark-X; not with `ARC_KV_V4R`, nor the float attention): K and V go to the int8 cache a 16-key block at a time, whole cache lines through 4-8 KB of local memory a work-group, where each token's sub-group scattered its words and bytes over the block's lines; no extra VRAM; meant to be bit-identical (`test_fa` compares every byte) | - |
| `ARC_GV_IQ3S=1` | off | single-token IQ3_S weights through `gemv_v` (straight into registers) instead of `gemv`'s local window; bit-identical; the 125H 6 % slower (27B step 210 -> 223 ms), a B60 to measure (2026-11-08) **A B60 (manoreken2, 2026-11-14): generation 23.0 -> 16.3 tok/s, slower: stays off.** | 16 |
| `ARC_MOE_GR_GU` / `ARC_MOE_GR_DN` | 1 / 4 | rows per sub-group of the experts' gate / up and down GEMVs for one token (`bench\decode_try.ps1` rows for MoE models) | 16 |
| `ARC_INK_Q16_XMX=1` / `=0` | Inkling 2 Mini's NVFP4 experts in prompt chunks on XMX: four DPAS a 64-value step, each on one half of a 32-value block with the other half's weights zero, as every 16 values have their own scale (`gemm` QTYPE 9; `gemm_x8` on 8 lanes, opt-in). At 128 registers (`ARC_MOE_GRF=256`: 256). Checked against DP4a at start, bit for bit; another result keeps DP4a. 1 on the B-series since 2026-12-27 (a B580's 4K prompt about +5-7 %), on the 140V / 130V and B390 by their architecture; 0 elsewhere |
| `ARC_INK_MIX_BATCH=1` / `=0` | Inkling 2's block mixing in prompt chunks (`ink_mix_batch`): up to 15 sums behind one barrier in place of 10 barriers a sum, the same additions in the same order, bit for bit. 1 on Alchemist since 2026-12-27 (an A770 150 -> 90 ms of a 4K prompt) and on the 140T / 130T by architecture; 0 elsewhere (a B580 99 -> 105 ms) |
| `ARC_MOE_GEMM_Q8=1` / `=2` / `=0` | 1 on the B-series since 2026-12-18 for the one-pass MoE models (Qwen3.5 / 3.6, Qwen4's and Flash Next's fast mode; a Pro B70, Qwen4 Q8_0 fast pp4096 1,644 -> 1,903 tok/s, +15.8 %, #122), off elsewhere, in the precise modes, for Inkling 2, DeepSeek-V4.1 and Gemma 4 | long prompts of MoE files with Q8_0, Q4_0, IQ4_NL or Q5_0 experts: every layer through `moe_rg` or decode + GEMM, where one such layer kept the whole model on the per-tile kernels. `=1`: Q8_0 layers through `moe_rg` at every chunk size; `=2`: through decode + GEMM. ~78 MB more GPU memory with a 35B. The 125H, 4-layer test files, pp4096: +55-60 % with `=1`. KL-checked, not bit-identical to off. Not for Inkling (its own `ARC_INK_MOE_GEMM`) or several GPUs in a tensor split | [before-after.md](before-after.md) |
| `ARC_MOE_LEAN=0` / `1` / `2` | 1 on the B-series since 2026-12-18 (a Pro B70, Qwen4 fast pp4096 3,863 -> 4,163 tok/s, +7.7 %, #122; a B580's kit 1.13-1.54x a matrix, #123) and on Xe3-LPG (the B390) since 2026-12-20, at 128 registers in every pass there (n005's kit, #126: below), off elsewhere; since 2026-12-18 (later) not for the per-32 experts' form (Inkling's IQ4_NL / Q5_0 / NVFP4 files: a B70 +0.8 / +1.9 % without it, ~0 on another B70 and a B60), which only the switch set by hand takes. `=2` says at the start where its 2D form runs; since 2026-12-19 the down takes the 2D form (c + b) by default on the B-series where the lean tile is on (a B70's kit 0.794 -> 0.771 ms, #122) | the lean expert tile on 16-lane XMX: a slot's 64 bytes in one read and the sum times its scale in f32, the same bits as the tile before; a start check compares it and keeps the old tile on a difference. `=2` (opt-in): also the down projection's 8 slots in one 2D block read with the f32 scale (a B580's kit 1.21x / 1.57x per 32 / 16), its own start check | – |
| `ARC_MOE_TILE_AHEAD=0` / `1` | on the B-series for the per-16 layout's gate / up since 2026-12-19 (a B70's kit: gate 0.817 -> 0.761, up 1.103 -> 1.057 ms; the per-32 gate and the per-16 down slower, #122); on Xe3-LPG for every lean tile since 2026-12-20 (the B390's kit, n005, #126, today's tile -> a + b ahead, both at 128 registers: gate per 32 2.65 -> 1.83, down per 32 3.63 -> 2.78, gate per 16 3.73 -> 2.18, up situ per 16 4.70 -> 2.66 ms); off elsewhere; `=1` every lean tile | the lean expert tile reads the next step's activation rows before this step's DPAS, the same bits (with `ARC_MOE_LEAN`'s forms a and a + b, not its 2D form) | – |
| `ARC_MOE_W8_INLINE=0` / `1` | 0 on every kind | decode + GEMM's expert tile decoding its own weights into local memory, no `decode_w8` pass: 1 the column group's whole K at once (2026-12-19; a Pro B70 slower at every width, #122). Bit for bit with `decode_w8` + the tile (`gemm_check --stage experts` compares them on the card, on a standard MoE model such as Qwen3.6; with `ARC_MOE_RG_MAX=0 ARC_MOE_GEMM_MIN=16` where the card's 1,408-token chunk takes moe_rg). Its slab form (`=2`, 2026-12-21) was deleted the same day (the 140V -13 %, #128); `=2` now takes `=1`. `--prof` prints the tiles per expert |
| `ARC_MOE_FOUR_SEQ=1` / `0` | on for Alchemist (an A770, Qwen4 UD-IQ2_XXS fast, a 4K prompt +10 %) and the 140T / 130T (by architecture, not measured) since 2026-12-26, off elsewhere (a Core Ultra 5 245K's iGPU: the experts 1-2.5 % slower) | decode + GEMM's DP4a expert tile for the types with four scales a 64 values (IQ2_S, IQ2_XS): each part of 16 values summed and scaled before the next, so 16 tokens fit the registers side by side instead of 8. Bit for bit | – |
| `ARC_MOE_W8_CACHE_GB=auto` / `N` | off on every kind | keeps decoded copies of the prompt chunks' experts in GPU memory that the model, the context and the expert cache leave free: `auto` all of it but 1.5 GiB (discrete cards), `N` at most N GiB. For cards where every expert fits the GPU; an iGPU takes `N` only, out of the RAM (a 140T with 64 GB, `24`: Qwen4's 4K prompt +12 %, the first one after the start slower, #127); not for experts with a residual (the default and precise modes' one-scale form). Bit for bit (WitcherWanderer, #305) |
| `ARC_MOE_XUNPACK=0` / `1`, `ARC_MOE_XUNPACK_NT=1`..`8` | 0 on every kind; NT 4 | the same expert tile decoding its weights into registers instead of local memory (2026-12-21): each lane decodes its column's superblock once for NT 16-slot tiles of the expert, then their sums run over it in turn; no local copy, no barrier, no K limit. =1 turns the decoding tile on too. Bit for bit with `decode_w8` + the tile (`gemm_check --stage experts` has a row for it, "into registers"). Its gain is capped at `decode_w8`'s share of a prompt (`--prof`: about 8 % on a Pro B50, 13-15 % on a B70); NT trades decodes for registers (256 a thread). 16-lane XMX and the DP4a form; the 8-lane XMX tile (`gemm_x8.cl`, the 140T and Alchemist) has no such form yet. Only where the tile runs on XMX (emulated XMX too, for the checks); on DP4a the plain tile, said once (2026-12-22: every DP4a reading a loss, the Arc 140T's Qwen4 4K prompt 664 tok/s against 595 / 209 / 544 / 473 at XUNPACK_NT 1 / 2 / 4 / 8, #127). A B580 (#123, Qwen4 IQ3_S fast 4K): -5.9 / -7.8 / -15.8 / -14.3 % at NT 1 / 2 / 4 / 8, `decode_w8` 225.7 -> 11.1 ms but the tiles 339 -> 674-863 ms |
| `ARC_MOE_ONE=0` / `1` / `16` / `32` / `64` | 1 in Qwen4's fast mode on a B580 and a B60 since 2026-12-24, in its precise modes there and on Alchemist since the same day (every Alchemist card with DPAS since 2026-12-26); on the iGPUs with XMX since 2026-12-26, in the modes the cards of the same lanes take it; on Xe-LPG without XMX (DP4a) in every mode since 2026-12-27; off elsewhere | the experts of prompt chunks (XMX of 16 or 8 lanes, else DP4a) with one weight scale a column and one activation scale a token (`moe_one.cl`, its weights from `decode_w8_one`): the sums stay in the DPAS accumulators; 16 slots × that many columns a sub-group (1 = 64). Precise mode runs both passes in one tile. Not bit for bit: KL-checked. Extra VRAM: one more copy of a chunk's expert inputs, ~16 MiB at 4K, twice that in precise mode, and `ARC_MOE_ONE_RES`'s 32 MiB |
| `ARC_MOE_ONE_RES=0` / `1` / `2` / `3` | 3 in the precise modes, 0 in the fast mode (with `ARC_MOE_ONE`) | the matrices whose rounding to one scale is kept in a second plane of 4 bits a value and added in the same tile: 1 the gate and up, 2 the down, 3 all, 0 none. Without it the experts are faster and less accurate |
| `ARC_MOE_ONE_T8=0` / `1` | 1 on Alchemist and the iGPUs with 8-lane XMX since 2026-12-28; 0 elsewhere, not timed there | with `ARC_MOE_ONE`: a tile of 8 slots or fewer skips the products of its empty second 8 rows; bit for bit |
| `ARC_MOE_XGROUP=0`..`8` | 0 on every kind | decode + GEMM's expert tile after `decode_w8` reading each superblock's decoded words and header into registers once for N 16-slot tiles of the expert, not once a tile (2026-12-21): a work-group per column group and expert, `ARC_MOE_W8I_WY` sub-groups (8). At a 4,096-row chunk an expert has ~8 tiles, so its weights are read up to N times less. Bit for bit with the tile (`gemm_check --stage experts`: its row "the tile groups over decode_w8's words"). 256 registers; not with the decoding tile (`ARC_MOE_W8_INLINE` / `ARC_MOE_XUNPACK` win), situ, the lean tile (`ARC_MOE_LEAN`, on by default on the B-series: it wins, one line), or the 8-lane XMX tile. Only where the tile runs on XMX (emulated XMX too, for the checks); on DP4a the plain tile, said once (2026-12-22: every DP4a reading a loss, the Arc 140T's Qwen4 4K prompt 664 tok/s against 595 / 209 / 544 / 473 at XUNPACK_NT 1 / 2 / 4 / 8, #127). Two B70s (#131, `ARC_MOE_LEAN=0`): -11.9 / -15.5 / -31.9 % at N 2 / 4 / 8; a B580 (#123): -12.6 / -15.2 / -18.3 % at N 2 / 4 / 8, the lean tile alone +4.2 % |
| `ARC_MOE_ROUTE_EPI=1` / `0` | on Alchemist since 2026-12-24 (an A770: the Qwen3.6 35B 68.7 -> 72.7 tok/s, Qwen4 56.0 -> 57.9); off on every other kind until measured | one token of a MoE model with a shared expert (Qwen3.5 / 3.6, Qwen4) or of Inkling 2, on one GPU: the routing (`moe_route`) runs in the last step of the launch that writes the router's logits, done by the sub-group that finishes last (one launch a MoE layer fewer); bit for bit |
| `ARC_MOE_ROUTE_ROWS=0` | on, every kind | the expert routing of a check's 2-8 rows (drafting, batched slots) in one launch, `moe_route_rows`, instead of `moe_route`, `moe_scan` and `moe_scatter`; bit for bit; =0 the three launches |
| `ARC_ATTN_DS_ROWS=0` | on, every kind | the decode attention of a check's rows that split their keys alike in one launch, a work-group a row, instead of a launch a row (`attn_dsplit`, `attn_decode`, `attn_combine`); bit for bit; =0 a launch a row |
| `ARC_MOE_RL_GU_S=N` / `ARC_MOE_RL_DN_S=N` | 2 on Alchemist and the B-series since 2026-12-25 (Qwen4 UD-IQ2_XXS with DFlash2, with 4-slot tiles: an A770 +3.9 % on code, +4.6 % on a long prompt; a B580 +3.8 % on a long prompt, +4.4 % on prose); 1 on every other kind until measured | a check's 2-8 rows: the expert gate / up's and down's work-groups take N row groups in turn (1-8), so each stages its decode tables once for all of them; bit for bit. Those kinds' two-pass tiles of 5-8 rows also hold 4 slots instead of 8 (`ARC_MOE_TM_SMALL=8`: as before) |
| `ARC_DFL_ONE=0` | on, every kind | DFlash2's own products in one int8 pass where the model runs two (Qwen4's precise modes); only the drafts can change, the model checks each one in its own passes; =0 the model's passes |
| `ARC_DFL_P=P` | 0.5 for Qwen4 on Alchemist and the B-series since 2026-12-25; 0.3 otherwise | DFlash2 stops drafting where the probability of its path falls below P: higher drafts fewer tokens and checks fewer rows; the text is the same at any value |
| `ARC_DFL_TOPK=0` | on, every kind but a tensor split | DFlash2's candidates found on the GPU instead of whole logits rows read back and searched on the CPU; =0 the whole rows |
| `ARC_MOE_GU_SWQ=1` / `0` | off on every kind | one token of a MoE model with a shared expert (Qwen4, Qwen3.6): the shared expert's SiLU and int8 quantization (`swiglu_quant`) run in the routed experts' gate / up launch (`moe_gateup_q -DGU_SWQ`, one more row of work-groups), one launch less per MoE layer (2026-12-22). The same function (`ops.cl` `swiglu_sb`), so the logits bit for bit; its output goes past the FFN input in the activation buffers, no new memory. Only on the per-tile route (ExpertSmall) without the H8 float copy, not Gemma 4, Inkling 2 or DeepSeek-V4.1 | – |
| `ARC_QSA_SLM=1` / `0` | off on every kind | Qwen4 / Flash Next: `qsa_select`, the sparse attention's top-k of a row's block scores, copies the scores into local memory once and runs its four radix passes, the equal count and the mask from there, not from global memory each pass (2026-12-21). One work-group of 256 a row, as before; the same mask and list bit for bit. Sized per 2,048 blocks of the row; where that does not fit in the GPU's local memory beside 2 KB, today's kernel. At 16K one token's `qsa_select` took 56 us a layer on a B70 (5 % of a token) and it grows with depth |
| `ARC_QSA_PAR=0` / `1` / `N` | from 32,768 blocks on the B-series and the iGPUs with 16-lane XMX (140V / 130V, B390 / B370) since 2026-12-28, off elsewhere | NemoChonk, Qwen4 / Flash Next and the QSA 27B: `qsa_select`, the sparse attention's top-k of a row's block scores, over many work-groups (`qsa_par_hist`, `qsa_par_mask`) in a pass of 1-8 tokens whose rows see at least 32,768 blocks (`=0`: never; `=1`: that limit on any kind; `=N`: N blocks), where no list of seen tiles is written; `qsa_select` has one work-group a row, so one Xe core reads every score several times. Seven short launches instead of one; the same mask bit for bit. NemoChonk after 135K tokens (a block a token) on four B50s and a B60, layer split: a plain token 46.6 -> 38.0 ms; at 4K and 9K no gain, after 18,785 tokens a drafted pass slightly slower (45.4 -> 45.8 ms), after 34,820 both faster (a plain token 36.8 -> 36.1), so the limit |
| `ARC_H8_DENSE=0` / `1` / `2` | on for Inkling 2 and Qwen4's fast mode on the B-series since 2026-12-18 (a Pro B70: Inkling 2 pp4096 / 16K +3.9 / +3.5 %, Qwen4 fast +5.4 / +5.6 %, #122); for Inkling 2 on Alchemist since 2026-12-18 (later) (an A770, GSQ IQ3_S +10.3 %, #125) and Qwen4's fast mode on Alchemist since 2026-12-23 (#125); for Inkling 2 on the 140T since 2026-12-19 (pp4096 323 -> 337.7 tok/s, +4.4 %, generation unchanged, #127); for Qwen3.6 35B-A3B on the B-series and Alchemist since 2026-12-26 (UD-IQ4_XS pp4096: an A770 2,540 -> 2,839-2,919 tok/s, a B580 4,428 -> 4,733), in its fast and balanced modes, not in precise (98 % the same top token asked, 97.4-97.6 % read); off elsewhere (`=1` for Qwen4 fast on the 140T to try; `=2` the DPAS emulated, tests) | the larger dense prompt products in H8 on the XMX wide tile: H8's rounding, so other logits (Qwen4 fast KL 0.0148 -> 0.0182 over all positions, inside its ~0.05; Inkling 2 inside 0.015; Qwen3.6 35B-A3B at most 0.0108 against f32). Not the precise mode, a split model or resident weights | – |
| `ARC_H8_W2=0` / `1` / `2` | 2 in Qwen4's precise modes on a B580 and a B60 since 2026-12-24, and every Alchemist card with DPAS since 2026-12-26 (`ARC_H8_DENSE` is then on there too), there in Flash Next's too since 2026-12-31 (`ARC_FN_QWEN4`), off elsewhere | with `ARC_H8_DENSE=1` in Qwen4's precise modes: the rotated weights in two int8 planes, the value and its rounding's residual, so the larger dense prompt GEMMs run as three products (activations x weights, the activations' residual x weights, activations x the weights' residual). `=2`: the three in one launch (`gemm_xw.cl -DXW_W2`), C written once, the same sums as `=1` and C to the last bit (checked at the first use), on 16-lane XMX; on 8 lanes (Alchemist, the 140T) `gemm_xw8.cl -DXW_W2` through local memory, where the activations' residual takes steps of 1/254 of their scale, so that both residuals' products share one sum. The three launches elsewhere | 16 |
| `ARC_XDEEP_MIN=N` | 2,048; Inkling 2 on Alchemist since 2026-12-18 (later): off (an A770, real text, 82 % of the experts streamed: first prompt +9.5 %, warm +6.0 %, generation +2.4 %, #125) | the tokens a prompt chunk needs before the expert cache reads every missing expert of the next layer at once (the deep prefetch); `1000000` turns it off. Other kinds not measured without it | – |
| `ARC_XPF_CPU=N` | 0 (off) | experimental (a later form hung once in a prompt, 2026-12-31, cause not known); discrete cards: a prompt chunk's experts read ahead are written into the card's memory by N CPU threads (1 to 4), not by its copy engine. Beside the copy engine an A770's kernels take 4-13 times as long (Qwen4 UD-IQ4_XS, 4K: ~1,060 of 2,270 ms), wherever in the layer the copy lies: started 8, 16 or 24 ms later the prompt took 2,248-2,271 ms. The driver decides whether the CPU writes; where it does not (a card whose memory the CPU sees only in part), the copy engine stays, and the log says so. Records that come from the SSD stay on the copy engine (written by the CPU the first prompt after a load fell from 1,235 to 1,000 tok/s: it read and wrote in turn). Not in complement mode. The same bits. An A770 in an x4 slot, Qwen4 UD-IQ4_XS: 4K prompts +57 %, 15,000 tokens +30 % (balanced) and +38 % (fast); 1 thread is enough. Not timed at x16 or on Windows | [before-after.md](before-after.md) |
| `ARC_XPF_NEXT=0` / `1` | 1 on Alchemist, the B-series and the iGPUs with XMX (by architecture) since 2026-12-31, 0 elsewhere | MoE models whose layers do not all have experts (Nemotron-H): a prompt chunk reads the experts of the next layer that has some ahead, while the layers between run; at 0 nothing is read ahead there. An A770 (x4 slot), Nemotron Cascade 3 IQ4_XS, 4K: first prompt 610-615 -> 775 tok/s, warm 800-802 -> 808-810; a B580 (x8 slot): 836-849 -> 1,519-1,534 and 1,355 -> 1,735, NemoChonk UD-IQ2_XXS 293-298 -> 307-312 and 385 -> 397; the same bits. Not timed on iGPUs |
| `ARC_MOE_TM`, `ARC_MOE_TM_SMALL`, `ARC_MOE_RG_MIN` / `_MAX`, `ARC_MOE_GEMM_MIN`, `ARC_MOE_GR_DN_S` | 16, by tokens (2 / 4 / 8), 320 / 1,280 (2,048 on Xe-LPG), 1,152, 4 (8 on Xe-LPG's one-pass form since 2026-12-19, bit for bit) | the MoE kernels' choices: tokens per expert tile, the tiles of 2-8 token steps, the chunk sizes that take `moe_rg` (the int8 GEMM on the raw expert rows) and decode + GEMM, the shared expert's down GEMV rows | – |
| `ARC_GEMV_MT_GRF=256` | 128 on GPUs with 16-lane XMX (discrete cards, Lunar / Panther Lake) | the 2-8 token GEMV's register file (MTP, DFlash2, batches) | 9 |
| `ARC_GVROWS=1/2/4` | by matrix size; 2 on Alchemist for one token of a dense model since 2026-12-12 (two A770s' 27B +1.1 / +1.2 %, #125); 1 on Alchemist without ARC_BATCH since 2026-11-19 (an A770's 27B: gemm_down 395.7 -> 321.2 ms over 32 tokens; in the model unbatched +4.8 %, batched -0.6 %; issue #45) | rows per sub-group of the codebook GEMV (gemv_v's types); bit-identical | 16 |
| `ARC_GEMV_MT_ROWS=1..8` (a test) | the rule (by matrix size); at least 2 on Xe-LPG since 2026-12-19 (not Q6_K; the laptop's Qwen4 `--mtp` +1.6 % fast, +3.9 % precise, bit for bit) | the 2-8-row GEMVs' (`gemv_mt`, since 2026-12-31 `gemv_mt_v` too; verification passes, several chats) rows a sub-group, in place of the rules by type and by threads; not the fused two-pass form nor one token. With `ARC_PROF_GVTYPE=1` a profile names each such product's type, rows, rows a sub-group and register file | – |
| `ARC_GEMV_PF=1` | on on discrete cards with 16-lane XMX for MoE models (since 2026-11-12: B60 35B 79.93 -> 88.91 tok/s) and for dense models with `ARC_GEMV_DB=0` (dense models took it 2026-11-08 to 11-15: B60 27B 22.33 -> 23.08); off on iGPUs and 8-lane GPUs; `=0` / `=1` force it | the single-token GEMV issues all its rows' reads of a step first (bit-identical; the laptop iGPU, forced: 8 % slower, 5.23 -> 4.82 tok/s on the 27B; a B60, 2026-11-06, best of 2: 27B 22.39 -> 23.11, 35B 84.08 -> 83.88) | 9 |
| `ARC_GEMV_DB=1` / `0` | on on discrete cards with 16-lane XMX for dense models since 2026-11-15 (a Pro B70's 27B 31.9 -> 32.3 tok/s, logits identical, issue #27) and on Alchemist for dense models since 2026-12-13 (an A770's 9B +3.0 %, #125), off elsewhere; setting `ARC_GEMV_PF` (or `ARC_GV_PROBE`) turns the default off | the single-token GEMV's window reads one window ahead (`decode.cl -DGEMV_DB`), in place of the prefetch; bit-identical | 9 |
| `ARC_GEMV_WAVE=0` / `1`, `ARC_GEMV_WAVE_MT=0` | (Alchemist, 2026-11-18: all three GEMV switches slower on an A770, which keeps them off: the 27B 12.77 tok/s default, `WAVE=1` 8.57, `PF=1` 7.53, `DB=1` 7.75, `WAVE=1 PF=1` 10.73; hansong80, issue #35, release .05) on on discrete cards with 16-lane XMX since 2026-11-16, off on iGPUs and 8-lane GPUs | the GEMVs' rows per sub-group from the GPU's thread count (one token: 4 or 1; 2-8 tokens: 3-5, whichever fills the last round best), not by type. A Pro B70's 27B generation 32.3 -> 35.2 tok/s, MTP with 4 drafts 66.0 -> 70.6 (joshdev-de, issue #27); bit-identical. `_MT=0`: only the 2-8 token part off; `ARC_GVROWS` turns it off | 9 |
| `ARC_GEMV_ROUND=2` / `1` / `0` | 2 on the B-series and, by architecture, on Lunar and Panther Lake, since 2026-12-31 (timed on a B580 and a Pro B70); 0 on Alchemist and the 140T until one is timed, and on Xe-LPG (`GpuDefaults::gemv_round`) | one token's GEMVs: a matrix of more rows than the GPU has hardware threads T, up to 4T, takes the fewest rows a sub-group that need one round of the threads (`gemm::one_round_rows`), where the choice by type or height leaves a round part-filled; `2`: the output head at 4 rows too. Never Q8_0, whose rows are the longest: more of them a sub-group were 5 to 9 % slower on a B580 (`gemm::round_rule_rows`). Bit-identical. `ARC_GVROWS`, `ARC_GEMV_ROWS`, `ARC_GEMV_WAVE` and `ARC_GV_REGS=2` / `4` win over it. A B580 (T = 1,280): Nanbeige4.3 3B Q6_K 47.4 -> 50.7 tok/s, Qwen3.5 9B 59.0 -> 60.4, Qwen3.6 35B 81.4 -> 82.0, Qwen4 61.4 -> 61.6. A Pro B70 (T = 2,048, hibagus, #122): 68.4 -> 73.2, 83.0 -> 83.5, 139.4 -> 140.1, 98.3 -> 98.6 | – |
| `ARC_GEMV_Q6_FIRST=1` / `0` | 1 on the B-series (timed on a B580) and, by architecture, on Lunar and Panther Lake, since 2026-12-31; 0 on the other kinds, where `1` does nothing: the form spills on 32-byte registers (`GpuDefaults::gemv_q6_first`) | one token's Q6_K matrices and output head at 2 to 4 rows a sub-group (`decode.cl -DGV_Q6F`): the step's weights of all rows are read before the first of them is used, where the compiled loop waited for each row's reads in turn; at 2 and 4 rows two lanes also share the low bits, 1,152 bytes asked for a pair of rows instead of 2,176. Not split-K, the fused two-pass form, 1 row, or 2 to 8 tokens. Bit-identical. A B580: Nanbeige4.3 3B Q6_K 50.6 -> 58.0 tok/s, Qwen3.5 9B UD-Q4_K_XL 60.2 -> 63.7 | – |
| `ARC_GEMV_SPLITK=1` (`=2` logs each shape) | off (2026-11-24, hibagus #91) | a single-token GEMV with few rows for the GPU: S sub-groups share a row group, each every S-th step, their sums in a fixed order; G rows and S chosen so the most sub-groups fit one round of the threads, the default rows where none fits. One Max 1550 stack: the 27B +2.7 %; a Pro B70 level. Another order of sums (KL as main, the text the same); `ARC_GEMV_SPLITK_FORCE=S` a test | 9 |
| `ARC_GV_PROBE=1` / `2` | off | a measurement, the output is wrong: `gemv` reads the weights without decoding them (1) or decodes without streaming (2); compare `--prof-gen`'s GEMV rows | 9 |
| `ARC_GDN_CHUNK=1` / `2` / `3` | off (`gdn_recur`; `3` measured on a Pro B70 2026-11-15: `gdn_chunk_x` 295 ms against 244, the 4K prompt -3 %, issue #27) | the DeltaNet of prompt passes (32+ tokens) in chunks of 32 (QUEUE F33.1, 2026-11-09): `1` `gdn_chunk` (vector, 4 work-items per state row, any GPU), `2` its 16-float local reads, `3` on XMX: `gdn_chunk_x` (16-lane DPAS) or `gdn_chunk_x8` (8 lanes, the 140T), checked at start against `gdn_chunk`. Not bit-identical: KL (`bench\f33_sweep.ps1`) | 9 |
| `ARC_GDN_AHEAD=0` / `1` / tokens | **on** (2,048) on the B-series for Qwen3.5 / 3.6 / 3.8 and Qwen4; off for Flash Next (not KL-checked) and elsewhere | the DeltaNet of prompt passes of 256+ tokens with its small products made ahead (`gdn_ahead.cl`: `gdn_kq`, `gdn_abt`, `gdn_state`), in pieces of 2,048 tokens (`1`, the default) or the given multiple of 32, 16-lane XMX only, checked at start against `gdn_chunk`; no extra VRAM. Not bit-identical: KL. A Pro B60, one layer of 8,192 tokens without a model (`bench/pp_kit`, #121): `gdn_recur` 9.31 ms, pieces of 2,048 6.98, 1,024 7.08, one piece 7.35; in the engine, Qwen4 fast, A B B A: pp4096 2,425 -> 2,529 tok/s (+4.3 %), pp16384 2,191 -> 2,225 (+1.6 %, noisy) | 9 |
| `ARC_GDN_FAST=0`..`7` | 0 on every kind | `ARC_GDN_AHEAD`'s three kernels staged in local memory, a sum: `1` `gdn_state` (and 4 state rows a sub-group), `2` `gdn_kq`, `4` `gdn_abt` (the key heads' products made once for the value heads that share them). Bit for bit. A Pro B70, Qwen4 UD-IQ4_XS, `7`: the three kernels 83.1 -> 46.3 ms at 4K, the prompt +4.1 % fast, +2.4 % precise (WitcherWanderer, #306) | – |
| `ARC_GDN_XEMU=1` / `8` / `16` | off | with `ARC_GDN_CHUNK=3` or (as `16`) `ARC_GDN_AHEAD`: DPAS emulated on any GPU, in its own / the 8- / 16-lane form (tests) | 9 |
| `ARC_GDN_L1PF=D` | 2 on discrete cards, 0 on iGPUs | `gdn_recur` prefetches token t+D's q / k / v into L1 (`cl_intel_subgroup_buffer_prefetch`; ignored where the driver lacks it). joshdev-de's B70, the 27B IQ3_S 4K prompt: `gdn_recur` 293 -> 263 ms, 2,216 -> 2,247 tok/s; 2 / 4 the same, 8-32 slower. chumbleyjl's B70, the 27B UD-Q5_K_XL: `=8` the lowest `gdn_recur` (253 -> 228 ms), the prompt within noise (issue #27, 2026-11-15). Bit-identical. `=0` or `=1`: off (the kernel already loads one token ahead) | — |
| `ARC_GDN_PF=2` | off | `gdn_recur` holds 2 tokens' operands in registers. A B70: 293 -> 305 ms, slower; spills at 4 (16 lanes) and at 2 on 8-lane iGPUs. Bit-identical. While it is on (2 or more), `ARC_GDN_L1PF` does nothing: the PF loop has no L1 prefetch | — |
| `ARC_GDN_FUSE2=1` | off | `gdn_recur` sweeps the state once a token: token t's update with t + 1's first sum, 8 chains in flight instead of 4 (2026-11-22, for the A770, where 768 threads of it run on 512 EUs). Bit-identical. Slower on the laptop's 125H (throughput-bound there); not with `ARC_GDN_PF`  Measured slower on an A770 (skipzx-lab, #45: gdn_recur 338 -> 392 ms, the 27B 4K -1.9 %): kept off | — |
| `ARC_GEMM_SPLIT=N` | H8 GEMMs: 34 on the B-series, 17 on iGPUs and in the Arc 140T preset (Alchemist since 2026-11-18: an A770's 27B 4K prompt 1,150 -> 1,223 tok/s, KL 0.0011 against 34, issue #36); the W8 / f16 GEMMs 17 | superblocks per split-K piece of a matrix with K > 8,192 (the 27B's FFN down: 2 pieces at 34, 4 at 17, 1 at 0). A B70's 27B 4K prompt: 34 +3.1-3.2 % (`gemm_down` 253 -> 214 ms), 0 +2 %; KL against the plain path 0.00145 / 0.00152 / 0.00155, max 0.039 / 0.052 / 0.090 (17 / 34 / 0; issue #27, 2026-11-15). Not bit-identical | — |
| `ARC_ATTN_FX=0` / `1` / `2` | on on discrete cards (16-lane XMX) since 2026-11-15 and on 16-lane iGPUs where XMX passed its checks since 2026-11-17 (a B390's 27B 4K prompt attention 377 -> 160 ms, issue #1); off on the 140T, Alchemist and the 125H | `attn_fx` (PR #29): the plain causal prompt attention as flash attention on XMX, 8 query tokens a sub-group so every int8 DPAS has 8 rows, 32-key spans read from the int8 cache with an L1 prefetch, 32 sub-groups a work-group. Sliding windows, images, Flash Next's sparse masks and Gemma keep `attn_q8`. A Pro B70's 27B: attention 2.6-2.8x faster, prompt +4 % at 4K, +17 % at 16K, +51 % at 64K; KL 0.00152 -> 0.00146. Checked at start against `attn_q8` (else `attn_q8`). `0` `attn_q8`, `1` forced, `2` without the check (timing tests only); `ARC_ATTN_FX_WG=NT,NH` (an alias of `ARC_ATTN_PLAN=nt=NT,nh=NH` since 2026-12-05), `ARC_ATTN_FX_PF=0`, `ARC_ATTN_FX_PFD=1`-`4` (the prefetch N spans ahead), `ARC_ATTN_FX_GRF=128` (the default register file; both since 2026-11-23 for the Max 1550's sweep, the same results), `ARC_ATTN_FX_QRE=1` (2026-12-04, off by default on every kind until a Windows B60 / B70 A B B A: the query read again each span instead of held, 32 registers fewer, the same results; the Windows drivers spill the default form 2.2-2.5 KB a thread, this one not; the kind's entry `fx_qre`, `zero/gemm/kind_defaults.h`), `ARC_ATTN_FX_DEFS` for tests | 9 |
| `ARC_ATTN_X8=1` / `2` | off (opt-in since 2026-11-20). **Measured slower on both 8-lane GPUs, dead:** the A770 1.4-1.6x slower; PascalSoftwares' Arc 140T (#5, .20) the 27B 4K prompt 395 -> 382 tok/s (-3 %). **Removed on 2026-11-23** (attn_x8.cl and ARC_ATTN_X8 / _WG / _PSH / _LAZY): 8-lane GPUs keep attn_q8 | `attn_x8` (`zero/kernels/attn_x8.cl`, QUEUE A6 / T4): `attn_fx` for 8-lane XMX (the A770 / A750, the Arc 140T), whose prompts otherwise run `attn_q8` on DP4a. The scores computed transposed (keys as the DPAS rows, a token a lane: K read in full cache lines, the softmax in-lane), P turned to the A layout by one 8 x 8 transpose a span; heads of more than 128 dims over two sub-groups that add their integer partial scores through SLM. The same start-up check against `attn_q8`. `=2`: the DPAS emulated by DP4a on any GPU with 8-lane sub-groups (tests: the 125H). `ARC_ATTN_X8_WG=NT,NH` (default: all q heads of a KV head, 16 sub-groups); `ARC_ATTN_FX=0` turns it off too; `ARC_ATTN_FX_DEFS=-DX8_QH` holds q in registers (spills on dg2). `ARC_ATTN_X8_PSH=1` (2026-11-22, opt-in): the softmax made once a head of 256 dims, not by both of its sub-groups (P shared through SLM, one barrier a span), bit for bit (`ARC_ATTN_FX_DEFS` reached the build only from that day) . `ARC_ATTN_X8_LAZY=1` (opt-in, parked): one rounding fewer in the P . V update where no maximum moved, KL 0.00059 (max 0.0157) on the 27B | 9 |
| `ARC_ATTN_XMX=0` | on on discrete cards with 16-lane XMX since 2026-11-10 (B60, 64K prompts: 4B +11.7 %, 9B +8.4 %, 27B +2.1 %, 35B +10.2 %) and on 16-lane iGPUs where XMX passed its checks since 2026-11-16 (a B390 at 65K: 4B 950 -> 1,079, 35B 795 -> 904 tok/s, issue #31); off on 8-lane GPUs and the 125H; `=1` forces it | the prompt attention's integer dot products (`attn_q8`) as int8 DPAS, bit-identical, checked at start bit for bit (QUEUE F33.2, 2026-11-09; 16-lane DPAS, Qwen); `ARC_ATTN_XEMU=1`: emulated (tests) | 9 |
| `ARC_GEMV_SMALL_WG=1` | off (on on discrete cards 2026-11-10 to 11-12: a B60's 27B no gain, 23.71 without against 23.72 tok/s, gemm_ab 13.35 -> 12.72 ms; its 35B 80.35 without against 55.85 tok/s, package 18acafc); `=1` forces it | the single-token GEMV of a matrix with at most 512 sub-groups (DeltaNet's alpha / beta, 96 rows; MoE routers) in work-groups of 4 sub-groups instead of 16, spread over more Xe cores; bit-identical |10 |
| `ARC_WIDE_ROWS=0` | on (every GPU) since 2026-11-10 | the 1-8 token row kernels that quantize for the next GEMV (`swiglu_quant` on the Qwen and MoE paths, `rmsnorm_quant`, `gated_norm_quant`, `attn_gate_quant`) in one work-group per row, as before; by default their superblocks spread over many work-groups; bit-identical |10 |
| `ARC_STREAMS_QZ=1` / `0` | on for the B-series and the iGPUs with 16-lane XMX since 2026-12-30, off elsewhere | NemoChonk's DeltaNet layers, whose files hold `attn_q`, `attn_k`, `attn_v` and `attn_gate` apart: all four as one stack where they have one quantized type (UD-Q4_K_XL: Q8_0), so a token runs one product (`gemm_qkvz`) for four. Bit for bit, no more memory. Files that mix types there (UD-IQ2_XXS) are as before. Four Pro B50s and a B60: 25.8 -> 26.9 tok/s (#356) |
| `ARC_STREAM_WIDE=0` / `1` | 0 on the B-series and the iGPUs with 16-lane XMX (140V / 130V, B390 / B370) since 2026-12-27, 1 elsewhere | NemoChonk's `stream_read` in a 1-8 token pass. 0: one work-group of 256 a row, each lane 1/256 of the sum, as a prompt's rows run. 1: each superblock a work-group of its own that sums the whole row of all three streams. Four B50s and a B60, layer split: a plain token 35.0-35.3 -> 33.5 ms. Not bit for bit (the sum's order) | – |
| `ARC_ATTN_DEC_GRF=128`, `ARC_ATTN_DEC_SG=N`, `ARC_ATTN_DEC_SMAX=N`, `ARC_QWEN_DSPLIT=0` / `1`, `ARC_QWEN_DSPLIT_FROM=N` | 256 registers, 512, 256, by model (the 35B: on; **on discrete Alchemist cards the other Qwen models from position 16,384 on, since 2026-11-23**), 16,384 (-1: never) | experiments with the generation attention (flash-decoding): its register file, the sub-groups the key split aims for, the most keys per split (attn_decode / attn_split only: `attn_dsplit` keeps its own 256, `ARC_QWEN_DS_S`), `attn_dsplit` for Qwen models (4 q heads a sub-group, the dimensions over 4 sub-groups). skipzx-lab's A770, the 27B at 92K: attention 369.8 / 373.6 -> 307.9 ms, generation 14.64-14.88 -> 15.12 tok/s; KL against the default path at 16K / 32K / 64K max 0.0045, top token 98.8 % (#45) | – |
| `ARC_ATTN_PLAN="route,key=value,..."` | not set: each GPU kind's attention defaults (the rows above; `zero/gemm/kind_defaults.h` `KindAttn`) | the Qwen models' attention plan by hand (2026-12-05, `zero/gemm/attn_plan.h`), for sweeps (`gpu_sweep`'s phase A, section 16). Route for prompt chunks: `q8` (`attn_q8` on DP4a), `q8x` (`attn_q8` on XMX), `fx` (`attn_fx`), `ps` (`attn_ps`), `auto`. Keys: `hs`, `tpw` (`attn_q8`'s q heads a sub-group, tokens a work-group; `hs` also the decode kernels'); `buf` (`attn_q8`'s tile in 1 or 2 local-memory buffers, bit-identical; 2 with `k4` on Xe-LPG since 2026-12-28, 1 elsewhere); `k4` (`attn_q8` on DP4a: K's tile read as uint4, 0 / 1, bit-identical; 4 q heads a sub-group or more; on by default for Meteor Lake only); `pns`, `phg`, `ptt`, `ptpw`, `from` (`attn_ps`); `nt`, `nh`, `pf`, `pfd`, `grf`, `qre` (`attn_fx`); `qfx` (Qwen4 / Flash Next's fast mode: 1 the sparse prompt attention through `attn_fxq`, `attn_fx` with QSA's mask, on 16-lane XMX, with `nt`, `nh`, `pf`, `grf`; 0 `attn_q8`; changes the logits (KL); 1 is the default for Qwen4 on the B-series since 2026-12-16, elsewhere and for Flash Next 0); `gq`, `vb`, `u1` (`attn_fa`: q heads a sub-group; value rows as sub-group block reads, 0 / 1, bit-identical, on by default for Meteor Lake, the 140T and the B390; its loops one row at a time, 0 / 1, bit-identical, on by default above 6 q heads a sub-group (on Alchemist above 2), where two rows at a time spill; on Alchemist `gq` at most 4, a larger value lowered to 4 with a note: above 4 it spills either way); `dsg`, `dsmax`, `dgrf`, `kw8`, `ds`, `dslen`, `dsfrom` (up to 8 rows); `qsl` (Qwen4 / Flash Next QSA's decode split for up to 8 rows: 1, the default since 2026-12-09, over each row's seen tiles toward `dsg` sub-groups; 0 the earlier split, equal shares of every key; 2 the list checked against the mask every decode step, slow, a test); `qsh` (a tensor split's shards: their own target of sub-groups in flight for that split in place of `dsg`, 0 the default; a shard has 1 / N of the heads, so `dsg` alone gives it N times one GPU's splits, each with fewer keys; one GPU never reads it; opt-in, 2026-12-10). A key wins over the older switch; a value the kernels cannot take is left out and the log says so: `attn_q8`'s and `attn_ps`'s work-groups take at most 512 work-items (their 256-register file), and a hand-set value past the driver's limit for the built kernel goes back to the default before its first launch. `ARC_QWEN_PS`, `ARC_ATTN_FX_WG` and `ARC_ATTN_FA_GQ` are its aliases (a one-line note when set). `ARC_GEMM_PLAN=1` prints a `gemm-layer plan: attention` line per route taken. Gemma 4 does not read it. Inkling 2 reads three keys for its prompt attention (`ink_attn_pp`, 2026-12-15), bit-identical at every value: `gq`, the q heads of a KV head in a sub-group (1 or 3; 3 by default on Meteor Lake, Alchemist and the B-series, 1 elsewhere), `rows`, the consecutive prompt rows in it (1 to 4, default 1), all of which then share each K / V load, and `grf` (128 / 256); and a fourth that changes the order of the sums (KL): `tile`, 16 keys a tile (0 off; 1 on, the default on Meteor Lake and Alchemist; 2 also fetches V ahead, on the B-series and the Xe2 / Xe3 iGPUs; 3, the default on the B-series since 2026-12-18 (a Pro B60 +25 / +46 % at 4K / 16K, a B580 +8 / +19 %, #121, #123), by hand on other GPUs with 16-lane XMX: f16 DPAS, `ink_attn_x`, checked against 2 at the first prompt chunk; on 8-lane XMX (Alchemist, the Arc 140T) by hand too since 2026-12-18: `ink_attn_x8`, the keys and values in local memory, 10 groups of 8 rows a work-group, checked against 1 there, and `ARC_ATTN_XEMU=8` emulates it on a GPU without XMX (tests); one row a sub-group; 0 elsewhere, and where `rows` is above 1). `fx` changes the logits (KL). On the laptop, `ps` (the 27B), `hs` / `tpw` (the 35B) and `q8x` (emulated, the 4B) gave the same logits bit for bit as the defaults (2026-12-05); the decode split's keys may change the last bits | – |
| `ARC_XALL=0` | on on discrete cards since 2026-11-09, on iGPUs too since 2026-12-03 (the laptop: the 35B and Inkling 2 Mini all cached, +2-3 %, host waits 41 -> 1 and 49 -> 1 a token, bit for bit); `=1` forces it | MoE models, one token, and since 2026-12-12 passes of 2-8 rows (checking drafts, batched slots): with every expert in the GPU's cache, the layers skip reading their experts' ids on the host (the same tokens; a B60's 35B 78.77 -> 88.05 tok/s, host waits 43 -> 3 a token) | 9 |
| `ARC_XTIER_COMP=0` | on wherever there is a RAM tier (discrete cards; iGPUs have none) since 2026-12-04, where the tier alone cannot hold every expert; `=0` the old tier | MoE models whose experts fit in neither the GPU's cache nor the RAM tier: the tier holds the experts the cache does not (an expert the cache drops copied into it, one the cache takes leaving it, the oldest evicted when full) instead of the ones read first; `ARC_XRAM_FILL=1` is ignored with it. Answers the same bit for bit. B580 12 GB, the 35B Q3_K_M, 35 requests: SSD 815 -> 215 GB, generation median 23.5 -> 41.0 tok/s; B580, Inkling 2 Mini Q4_K_M: generation 6.19 -> 12.23 tok/s, SSD 62.3 -> 20.7 GB; Pro B70, Inkling Q4_K: SSD 196.5 -> 132.3 GB (#133) | 9 |
| `ARC_XTIER_SCAN=0` | on with `ARC_XTIER_COMP` since 2026-12-09 | prompt chunks with the tier full: the demotion is dropped instead of evicting the record demoted longest ago (a chunk touches nearly every expert in layer order, so oldest-first evicted what the next chunk needed, #123); generation still evicts oldest first. `bench/xtrace_sim --tier`, Qwen3.6 35B, 15K-token prompt + 256 tokens, 22 % cache + 63 % tier: SSD reads 17,398 -> 10,242 (prompt 16,300 -> 8,988, generation's second half 338 -> 298). Bit for bit. `=0` the old rule. A B580 owner to measure | – |
| `ARC_XTIER_KEEP=0` | on with `ARC_XTIER_COMP` since 2026-12-24 | prompts: an expert copied from the RAM tier to the GPU keeps its record while the tier has room, so the next layers' experts take its slot without copying it back out first (the same bytes: weights do not change). `=0`: it leaves the tier at once, as generation's do. Bit for bit | [before-after.md](before-after.md) |
| `ARC_XTIER_FILL=0` | on for every kind (since 2026-12-24; opt-in from 2026-12-18) | with `ARC_XTIER_COMP`: the experts the GPU's cache does not hold are read into the RAM tier while the model loads, instead of by the first requests; a tier that holds every expert is filled by the server while no request runs; stops where less than 4 GiB of RAM would stay free. `=0`: the tier starts empty. Bit for bit; a longer load (B580: 6.65 GB in 4.3 s) | [before-after.md](before-after.md) |
| `ARC_XHOST=1` / `2` / `0` | `=2` on discrete cards whose RAM tier holds every expert the GPU's cache does not (since 2026-12-21; the load says so, `=0` turns it off), but Alchemist under Windows (since 2026-12-22: jinjnjn's A770 lost the GPU at the start of a second `--bench-batch 8` process in a row with `=2`, twice; Linux on the same card no hang, #125); off elsewhere (no RAM tier, a tier short of them so that some experts come from the SSD, iGPUs); `=1` opt-in (since 2026-12-13) | `=1`: MoE models on a discrete card whose experts do not all fit in the GPU's cache but all fit in the RAM tier: a one-token step no longer reads each layer's routing back and waits; an expert not on the card is read by the GPU from its pinned RAM-tier record over PCIe, and the experts a token used move onto the card between tokens. **Pins the whole expert file in host memory for as long as the model is loaded:** set `ARC_XRAM_GB` to at least its size (Inkling 2 Mini GSQ-RCO IQ3_S 9.6 GiB, Qwen3.6 35B-A3B UD-IQ4_XS 14.7 GiB; the load prints `expert file N GiB`), with `ARC_XTIER_COMP=0 ARC_XRAM_FILL=1`. A tier smaller than the file leaves `=1` without effect. `=2` (#237, lact-lab): MoE models whose experts overflow the GPU's cache into the RAM tier at its default (`ARC_XTIER_COMP`): the first time a one-token step needs an expert held in the tier, the GPU reads it in place over PCIe instead of copying it onto the card (and pushing another expert out); the second time, it is copied onto the card as before. Needs no larger `ARC_XRAM_GB`. Bit for bit. Two A770s (Windows, PCIe 4.0 x16 + 3.0 x4): Qwen4 35B-A3B with a 6 GiB cache +1.8 % at 1 conversation, +10 % at 8 (34 % fewer copies off the card); Flash Next over 2 GPUs -3.9 % at 1 conversation from a cold start, +7 % at 4, +39 % at 8. A Pro B70 (PCIe 4.0 x4) with Qwen4 Q8_0 fast and 60 % of its experts cached +34 % at 1 conversation, no change with 83 % cached (#122); two B60s at x8 / x8 and a B580 (tiers holding every expert) no clear change (#121, #123); two B60s on a x4 chipset link with a tier 1.6 GiB short, the rest read from the SSD: -5 % at 1 conversation, +2.9 % at 4 and +6.6 % at 8 (#121), hence the default only where the tier holds them all. `=1`: an A770 Inkling 72 % cached tg256 34.1 -> 38.7 tok/s; a B60 flat | [before-after.md](before-after.md) |
| `ARC_BATCH=n` / `0` | 64 on Alchemist: on Windows since 2026-11-18, under Linux since 2026-11-21 (an A750: the 4B 46.0 -> 66.3 tok/s, #72); 64 on the Arc 140T / 130T since 2026-12-09, Windows and Linux (measured on Linux only: Qwen4 UD-Q4_K_XL tg64 14.13 / 14.67 -> 21.17 / 21.18 tok/s, A B B A, pp512 +7 %; the GPU idle 13-15 ms a token unbatched; #127); off elsewhere | kernels recorded in lists of up to n, each list submitted at once: the same commands in the same order, bit-identical. Two A770s on Windows, the 27B's generation 12.67 -> 21.58 and 14.33 -> 22.66 tok/s, a step 78.6 -> 46.1 and 69.4 -> 43.8 ms; the 35B-A3B 24.87 -> 42.00 tok/s (23.3 ms a step, the same logits), its 4K prompt 2,496 -> 2,547 tok/s (+2.0 %, four rounds) (`replay_probe`: 33-44 us a kernel appended alone, 2.5 recorded; hansong80, TheUniKian, issue #45). A B60: no gain (table in section 2) | 9 |
| `ARC_LAUNCH_STATS=1` | off | kernel launches and host time per token; the host's waits and segments per token by cause | 9 |
| `ARC_TP_*` | | the multi-GPU sums and split (`ARC_TP_SUM`, `ARC_TP_RS_MIN`, `ARC_TP_P2P`, `ARC_TP_PIPE`, `ARC_TP_DEVSYNC` (opt-in since 2026-11-24, #90; `ARC_TP_EVSUM` removed, #89), `ARC_TP_OVERLAP`, `ARC_TP_LM`, `ARC_TP_RG_GU`, `ARC_TP_TIMEOUT`, `ARC_TP_ATT_QSPLIT`, `ARC_TP_SIM`) | [multi-gpu.md](multi-gpu.md) |

The tools: `bench\gpu_sweep.ps1` / `.sh` (every prompt, generation, tile and drafting setting one at a time, the best
combination, per-kernel profiles), `bin\mgpu_probe.exe` and
`bin\event_probe.exe` (several GPUs), `bin\replay_probe.exe` (kernel launches), `bin\membw_probe.exe` (memory read
bandwidth of the CPU, the GPU and both), `bin\clinfo.exe` (what the driver
offers), `bin\gpu_bench.exe` (the matrix engines' int8 / f16 / bf16, the vector engines and memory measured against
the GPU's figures on paper; the launcher's More > Benchmark this GPU; a page in `%USERPROFILE%\.inferzero\bench\gpu`
that compares every result file there).

## 4. What made prompts fast

Prompt processing (time to first token) is compute-bound; on this iGPU llama.cpp's backends were the bottleneck. The
yardstick through most of the work was the 27B's 11,240-token code prompt: 116 s in the first working version, ~89 s
after the steps below (llama.cpp: 590 s Vulkan, 504 s SYCL).

| Change | Effect |
|---|---|
| **int8 DP4a GEMM** (activations int8 with a scale per 32, weights int8) instead of fp16 | ~6–9 TOPS vs ~1.5 TOPS effective in llama.cpp's backends; prompts 2.1–4.9x faster than llama.cpp Vulkan / SYCL (table below); per-32 activation scales instead of coarser ones: KL 0.0014 -> 0.00008 |
| **Just-in-time weight decoding** of every GGUF type into one int8 "W8" layout | one tuned GEMM serves all IQ / K quant types, and a 27B only has to fit in its compressed form |
| Requantizing types with block minimums (Q4_K, Q5_K, Q2_K) to signed int8 | Q4_K GEMM 6.1 -> 8.8 TOPS (Qwen3.5 4B pp2048 662 -> ~900 tok/s); the exact "scales + mins" kernel ran 2.4 TOPS, 3x slower, and was not more accurate end to end (perplexity 5.4759 -> 5.4779) |
| Work-groups sharing weight tiles across 8 token tiles | 4.1 -> 6.7 TOPS |
| Split-K for long reductions (K > 8192) so the activation slab stays in cache | 7.3 -> 8.8 TOPS |
| Chunk rows padded to 128 | avoids a 40 % slow path on the last prompt chunk |
| **Layer-major prefill** (all chunks of the prompt through a layer before the next; segments of 16K tokens bound the residual buffer) | each matrix decoded once per segment instead of once per chunk: W8 decoding 6.9 -> 2.2 s (27B, 11K tokens) |
| W8 decoding: each superblock vector-loaded into registers (the per-32-block kernel read global memory byte by byte) | 27B 11K prompt, IQ3_S / IQ3_XXS / IQ4_XS decoding 5.8 -> 2.2 s, bit-identical |
| Decoded weights kept resident when the context still fits (>= min(128K, trained)) instead of a fixed budget | Qwen3.5 9B: 83-token prompt 1.05 -> 0.27 s to the first token |
| Fused SwiGLU in the up-projection GEMM epilogue; vectorized DeltaNet conv | swiglu 2.5 -> 1.3 s, conv 2.0 -> 1.0 s (27B, 11K) |
| int8 attention end to end (int8 K/V cache in 16-key blocks, DP4a scores, int8 P·V with P per 16-key tile, heads split over sub-groups, log2 softmax with lazy rescaling) | attention 33 -> 5.1 s (27B, 11K tokens) |
| Gemma 4: an int8 scale per 64 dims for q/K/V instead of per row | KL on code 0.23 -> 0.018 (a few large V dims swamped the row scale); costs Gemma's attention 1.5–1.8x |
| Gemma head-512 prompt attention: K/V scales read from L1 instead of local memory (32 KB of tiles + scales allowed one work-group per Xe-core) | 1,127 -> 649 ms per layer (11K tokens) |
| Splitting head dims over sub-groups where registers spilled (`attn_ps`, Gemma head 512) | 1.25–1.4x (12B global layers); E4B 13,921-token prompt 23.5 -> 21.8 s |
| Qwen prompt attention: 4 q heads per sub-group where the GQA ratio allows | 21,590-token prompt: 35B 9.4 -> 8.4 s, 9B 8.2 -> 7.0 s of attention |
| **Large register file (`-cl-intel-256-GRF-per-thread`) on kernels that spilled** | Qwen prompt attention, last 4K-token chunk at 64K depth: 1,276 -> 926 ms per layer; Gemma E4B prompts 733 -> 827 tok/s after removing the last big spills |
| Attention P·V: per-head divisions done once (lane r for head r) and the DP4a accumulating in place (`dot_acc_sat`, heads interleaved), found by reading the assembly with ocloc | same values; last 4K chunk at 64K depth: 4B/9B/35B shape 937 -> 775 ms per layer (spill 576 -> 0 B), 27B 1515 -> 1335 ms |
| GEMM loop with 16 tokens' dot products side by side in the source (section 8) | bit-identical, GEMM +3–7 %; 27B prompt 2K 110 -> 130, 16K 103 -> 125 tok/s |
| Gated DeltaNet recurrence with a whole 128-float state column per SIMD8 lane | 424 -> 145 ms (4B, 2.6K tokens) |
| **MoE prompts through the int8 GEMM**: per group of 64 experts the raw rows decoded to W8, then one GEMM over that group's slot tiles (chunks >= 1152 tokens) | Qwen3.6 35B 2048-token prompt 476 -> 642 tok/s |
| W8 decoding of whole expert rows staged in local memory with coalesced loads (`decode_w8_sl`) | IQ3_XXS 1038 -> 518 ms, IQ4_XS 433 -> 303 ms per 2048-token chunk; Q8_0 through its vector block decoder 211 -> 72 ms |
| **moe_rg**: the MoE GEMM on raw expert rows, each lane decoding its row's superblocks in registers (320–1279-token chunks) | equals decode + GEMM bit for bit, without the decode pass; 35B 384–1152-token prompts +3–14 %, and its logits no longer depend on the chunk size |
| 4096-token chunks for streamed MoE (the experts a chunk misses are read once per chunk) | 35B 8K prompt 620 -> 750 tok/s. Later (18 Oct): 8192 for the 35B, 2048 for Flash Next; 35B at ctx 262K, chunk 2048 / 4096 / 8192: cache 83 / 81 / 77 %, 32K prompt 485 / 533 / 604 tok/s, 128K 284 / 306 / 324, generation at 128K 13.0 / 12.8 / 12.6 |
| **Deep expert prefetch on the copy engine** (prompts >= 2048 tokens): while the GPU runs layer L, a thread reads every missing expert of L+1 from the SSD and a second command list on the copy engine copies them; layer L+1's kernels wait on an event | bit-identical (56 regression runs); Flash Next prompt 4096 tokens 107 -> 166 tok/s, 9000 116.9 -> 144.5, 32K 131.7 -> 162.6 (GPU idle on SSD reads 62.4 -> 5.8 s); 35B 32K at ctx 131K 488.6 -> 557 |
| The same kernels through Level Zero instead of OpenCL | bit-identical, 35B time to first token 6.45 -> 4.07 s, generation 16.9 -> 18.3 tok/s, model load 4.3 -> 2.3 s (4B) |
| Flash Next prompt mixer (gated mean) with vector loads instead of one value per lane per load | 45 -> 3.7 ms per 2048-row chunk; 8K prompt 98 -> 127 tok/s (with moe_rg for its down projection: 165) |
| Flash Next QSA block scores for 8 query rows per work-group (`qsa_score_rt`: each pooled key block read once for 8 rows instead of once per row) | bit-identical; qsa_score 13.8 -> 2.4 s on a 32K prompt, pp32768 131-146 -> 153-154 tok/s, 125K prompt 78.6 -> 123.4 tok/s (16 rows: slower) |
| Vision encoders on the GPU in f16 weights / f32 activations, attention with one query row per lane, 4-key tiles (8 for head 72 since 24 Oct, section 13), native_exp | 1008-token image 1118 -> 588 ms; 4096 tokens 36.1 -> 15.3 s for the whole encoder (llama.cpp Vulkan 71 s); 72-dim heads with interleaved sub-group block reads 6.0 -> 1.6 s |

Prompt speed, tokens/s (10 October, OpenCL engine, same laptop; llama.cpp b11527 official builds, flash attention,
best micro-batch per model):

| Model | inferzero pp2048 | llama.cpp Vulkan | llama.cpp SYCL |
|---|---|---|---|
| Qwen3.5 4B | 911 | 242 | 337 |
| Qwen3.5 9B | 402 | 151 | 189 |
| Qwen3.8 27B | 113 | 23 | 25 |
| Gemma 4 12B | 240 | 96 | — |

Long prompts widened the gap: the 27B's 33,937-token prompt took 5.5 minutes against 40 minutes on Vulkan, and
generation at 34K context ran 3.70 tok/s against 2.06 (Vulkan) and 1.09 (SYCL), thanks to int8 attention.

Where the ceiling is: the GEMM alone measures 8.3–8.6 TOPS (per-32 scales), 9.7 without loads and 11.0 without loads
or the scale epilogue, against 13.2 for the bare DP4a; in a long prompt it runs ~6.8–7.7 TOPS (heat, per-16-scale
types, the kernels in between). The 27B's 11K prompt never reached the original under-a-minute goal: the GEMMs alone
take ~70 s, and 60 s would need more than 90 % of the DP4a peak. The 35B MoE prompt GEMM is ALU-bound too (4K chunk
930 -> 675 ms with no loads at all).

## 5. What made generation fast

Generation is memory-bound: the goal is reading the weights at close to 75 GB/s, then reading them fewer times.

| Change | Effect |
|---|---|
| GEMVs straight on the raw GGUF blocks (no decode pass), block reads, codebooks in local memory | 11–49 -> 57–77 GB/s |
| Raw blocks regrouped once at load for aligned vector loads (Q8_0 / Q4_0 scales first; IQ2/IQ3 scale moved last) | Q8_0 GEMV 37 -> 77 GB/s, IQ2_XXS 27 -> 60, IQ3_XXS 41 -> 62, IQ3_S 61 -> 66; 27B 36 % -> 72 % of the bandwidth over the whole project |
| IQ4_XS: lanes vector-load their own bytes (no local-memory window, no barriers); 16-entry table pre-shifted per byte, so a packed word is four lookups ORed | ablations showed decoding cost as much as reading; E4B attention q 44 -> 67 GB/s, output head 48 -> 69, Q6_K output heads 66-67 -> 72; E4B 17 -> 21 tok/s |
| Allocating the output head before all other weights | a late allocation read at half speed (Gemma 12B head: 21–28 ms in the engine vs 13–14 ms alone) |
| Fusing small per-token kernels (residual + norms + quantization; Gemma's gate + up + GELU + quantization in one GEMV), together with the IQ4_XS GEMVs above | E4B GPU time 56.5 -> 46.6 ms per token |
| Gemma 12B: RoPE angles once per pass from a table (attn_prep 3.4 -> 1.9 ms per token), one sub-group per 256-value block in swiglu_quant (2.4 -> 1.2 ms), with the head-first allocation and the soft-capping on the GPU | GPU time per token 139–144 -> 123 ms |
| Stacking small matrices of one input into one GEMV (views, nothing stored twice): router + shared-expert gate/up; DeltaNet qkv + z (+ alpha / beta) | each launch has a fixed cost: 35B 17.4–18.5 -> 18.2–18.8 tok/s, then 19.2 -> 19.8 |
| Gemma's logit soft-capping in the output GEMV's epilogue; the server sampler's top-k from tokens within 40 temperatures of the best logit (one pass, same distribution) | no host loop over 262K logits per token (whose OpenMP threads kept spinning between tokens) |
| Flash-decoding (keys split over work-groups), splitting head dims across sub-groups, single-buffered K/V tiles (twice the work-groups per Xe-core), a branch-free split combine (26 -> 5 µs) | Gemma head 512 at 14K: 0.74 -> 0.31 ms per layer (13.9K, global layers: 10.7 -> 3.7 ms per token); Qwen3.6 35B at 64K: 1.16 -> 0.94 ms |
| DeltaNet recurrence state moved as vload16 / vstore16 (16 x 32-byte messages in flight instead of 32 x 16-byte in two rounds), the first token's operands requested before the state | bit-identical; 35B gdn_recur 316 -> 226–254 ms per 96 tokens (-20–28 % at T = 1) |
| **Speculative decoding with the model's own MTP head** (Qwen) or Gemma's assistant drafter, verified in one pass; output unchanged | Qwen3.6 35B 19.9 -> 31.5 tok/s (code, 3 drafts), Qwen3.8 27B 5.1 -> 9.1, Gemma E4B 21.6 -> 39.6, 12B 9.8 -> 21.1 (16 October) |
| Rollback of rejected drafts by replaying the recurrence over the accepted tokens (one state copy, not one per draft) | 1–7 drafts with identical output, no 150 MB copies per step |
| Verification GEMVs loading each token's activations where used (instead of holding 4–8 tokens in registers) | 27B with 5 drafts 3.8 -> 9.2 tok/s (the register version spilled up to 9 KB per thread) |
| **Token-outer multi-token GEMVs**: each token's activations loaded once for all of a sub-group's rows, no per-token branches, one DP4a chain per row, built for exactly T tokens with 256 registers | bit-identical; 8 rows: 27B IQ3_XXS gate 23.4 -> 42.9 GB/s, IQ3_S down 22.6 -> 38.9; an 8-row 27B pass 487 -> ~350 ms; 27B DFlash2 code 11.5 -> 16.2 tok/s, MTP code 8.9 -> 12.7; more drafts then paid off (default 27B 3 -> 7: 12.6 -> 15.2; 35B 3 -> 5: 34.2 -> 37.7) |
| **GEMV rows per sub-group chosen by K and token count**: 4 rows for codebook types and long rows at 2–5 tokens, one row for Q6_K, the old rule at 6–8 tokens; Gemma's 262K-row head 2 rows instead of 4 | 27B, 3 tokens: gate IQ3_XXS 57.8 -> 64.7 GB/s, down Q4_K 57.5 -> 70.6 (27B Indonesian with MTP 6.95 -> 7.2 tok/s); Gemma 12B head ~27 -> ~22 ms per token (noisy) |
| **DFlash2 block drafter** (8 rows per draft pass, 7 drafts verified at once; switches to the MTP block when its drafts are rejected) | first version: 27B Python code 4.85 -> 11.5 tok/s (89 % of drafts taken), 35B code 15.7 -> 44.4 (98 % taken); after the changes below 27B 18.1, 35B 49.8; Indonesian prose ~MTP (the drafters are weak outside English / code) |
| DFlash2 drafter weights in Q4_0 instead of Q8_0 | drafter layers ~45 % less time (27B: 539 -> 296 ms per answer), 0.84 GiB less memory, drafts accepted as often |
| **Host work out of the speculative loop**: the selector's top-16 in one pass instead of `nth_element` over the 248K vocabulary (~2 ms per draft position); draft confidence with a vectorized float exp (blocks summed in double) instead of one double exp per vocabulary entry (2–3 ms per draft) | the GPU waited for the CPU: 35B code 48.4 -> 52.7 and 49.4 -> 53.3 tok/s (+8–9 %), MTP 37.5 -> 39.1; 27B 16.9 -> 18.3 |
| DFlash2 + MTP hybrid backs off its DFlash2 probes on dense models (every 8 -> up to 32 steps) | DFlash2's 8-row pass costs more than an MTP pass: 27B Indonesian 6.2 -> 6.5 tok/s; MoE models keep probing every 8 steps |
| **One token's cached experts computed while its missing ones are read from the SSD** (the reads never evict experts of the running layer) | bit-identical; Flash Next (22 % cached, 84.5 % hits) 6.6 -> 7.3 tok/s |
| Flash Next: expert-cache pools grouped by record size, the dense weights' W8 copy freed for the cache (16 -> 22 %, hits 80 -> 86 %), MoE single-token kernels reworked, single-token mixers fused with their K split over 8 slices (hc_down1 255 -> 76 µs) | generation 4.28 -> 6.85 tok/s (25.1 -> 17.4 ms per token in the reworked parts), then 7.3 with the overlap above |

Per-token share of the bandwidth reached: Qwen3.5 4B 79 %, 9B 86 %, Gemma E4B 81 %, 12B 82 %, Qwen3.8 27B 72 %.
The 27B's remaining gap is decoding cost: its IQ3_S / IQ3_XXS / IQ2 weights read at 51–55 GB/s-equivalent while
IQ4_XS / Q4_K reach ±62 in the same profile; codebook types need more arithmetic per byte than this GPU hides. The
MoE expert kernels read small scattered blocks: the 35B's gate/up IQ3_XXS runs 51 GB/s alone, ±35 in the model.

## 6. Fitting big models and long contexts

| Change | Effect |
|---|---|
| **MoE expert streaming from the SSD** (Level Zero): only the experts in use stay in a GPU cache (LRU, the next layer's misses read on a thread while the GPU works) | Qwen3.6 35B-A3B at the full 262K context together with images and MTP (the all-resident engine fit ~40K; with images 4K), server with images ~17.5 GB instead of ~34 GB, Windows keeps 14 GB of RAM; MTP 22.2 tok/s at 262K (cache 79 %, hits 97.6 %) |
| Expert file written once from the GGUF: one GPU-ready, 4 KB-aligned record per expert, read with unbuffered I/O | writing 15 GB through the Windows file cache (with the GGUF pages still resident) left 3.9 GB of RAM free and stalled the laptop; unbuffered writes and releasing the GGUF pages per layer fixed it |
| Plain global LRU for the expert cache (from recorded routes and `zero/cache_sim.py`, now `bench/cache_sim.cpp`) | pinning popular experts was worse; hits 99.8 % at 88 % cached, 98 % at 70 %, 95 % at 50 %, 87 % at 30 % (35B) |
| Cache contents saved at exit (`.lru`) and loaded at start | 10.6 GB in ~6 s; first prompt 3.4 -> 0.6–1.1 s. Since 2026-12-25 runz's measuring modes read the list and do not write it |
| Expert cache with one pool of the largest record size when a model mixes more than two record sizes (Qwen3.8 Flash Next: 512 experts, 5 type mixes) | separate pools each needed a whole layer and ran out of GPU memory; one pool runs it with a 7.9 GiB cache (12 % of a 56 GB expert file) |
| Prompt chunks of 4,096 with the experts of a chunk streamed through a separate buffer | a long prompt does not sweep the cache that generation uses. Later (18 Oct): chunks of 8,192 for the 35B (32K prompt 533 -> 604 tok/s, cache 81 -> 77 % at ctx 262K) and 2,048 for Flash Next |
| Out of GPU memory at launch: the expert cache gives back 1 GiB and retries | the GPU share is shared with every program (24 simulated failures, results identical) |
| Q8_0 kept only in its raw form for MoE / just-in-time models (decoded per chunk) | 35B UD-Q3_K_S GPU 16.47 -> 15.04 GiB, load 62 -> 28 s, context 61,440 -> 208,896 tokens; prompts ~4 % slower |
| MoE buffers aliased over buffers only used in the attention / DeltaNet half of a layer | 167 MB: 35B context 86K -> 102K |
| 1024-token instead of 4096-token prompt chunks (27B) | frees 1.1 GiB: context 90,112 -> 118,784, 11K prompts ~4 % slower |
| Buffers sized from what each model really uses (the Qwen KV scale buffer was sized per 64 dims, Qwen uses one per row) | 1,632 bytes per token less |
| **Automatic context** from a dry load that only adds up the GPU allocations (seconds, nothing uploaded), counting image / audio encoders | the budget changes with the driver setting and other apps; computing it per start avoids out-of-memory crashes and paging; Qwen3.5 9B with its vision encoder reserved 217,088 -> 143,360 tokens |
| Prefix cache (system prompt state on disk per project), session cache (whole conversations to disk), a snapshot at the start of the last assistant turn | a new message in a long Pi session: 5.2 s instead of 16.8 s (9B); a new session reuses the system prompt in ~5 s instead of ~40 s (27B) |
| Automatic context for streamed MoE: reserve 128K tokens of context, then size the expert cache (was 32K) | 35B UD-IQ4_XS 32,768 -> 131,072 tokens at 81 % of the experts cached, short answers as fast as at 64K; Flash Next 131K at -2..6 % (context sweep 18 Oct) |

## 7. Tried and not kept

| Idea | Result |
|---|---|
| Dense prompt GEMM decoding the raw rows itself (no `decode_w8` pass), DP4a, 2026-11-08 | bit-identical but not faster: 27B 512 tokens 106-110 vs 110 tok/s; the GEMM is bound by the vector units and so is the decoding (codebook lookups), so fusing them saves nothing |
| fp16 P·V accumulation in attention | no speed-up, worse error |
| 7-bit P (signed DP4a) instead of 8-bit P (unsigned x signed) | same speed, 1.8x the error |
| SIMD8 W8 GEMM (its DP4a microbenchmark peaks at 13.7 TOPS vs 13.2 for SIMD16) | 28 % slower: 27B ffn_gate 7.90 -> 5.69 TOPS, ffn_down 6.62 -> 4.74 (re-measured 16 Oct). The ALUs are 8 lanes wide, so SIMD16 loses almost nothing in pure arithmetic, while the GEMM is limited by the loads, lane broadcasts and scale math around the DP4a, which SIMD8 needs twice as many instructions for. A peak microbenchmark measures the part that is not the bottleneck |
| 32 tokens per sub-group in the GEMM, also with 256 registers (no spill), or two column groups per work-group | 2.6 TOPS at first; 2.4 vs 8.1 TOPS with 256 registers (27B ffn_gate, 16 Oct); CG=2 within 1 %: the slowdown was never the spill, larger tiles leave too few threads in flight |
| Software-pipelined GEMM loop; 24-bit multiplies in the scale step | 7.0 TOPS (it loses the unrolled superblock); no change |
| GEMM work-groups spanning several 16-column groups (activation sharing in L1); removing lane broadcasts or the scale epilogue | no gain once the row grouping was tuned; < 3 % |
| H8 (2026-11-03, QUEUE 31.12): weights and activations Hadamard-rotated, int8 with one scale per 256 values, so the GEMM has no per-16 / per-32 rescaling | correct (27B KL 0.0010 against the default, perplexity +0.24 %) but the GEMMs took the same time (25.5 vs 25.7 s of a 4K prompt): the row above, again; the rotations then cost 6.7 s (136 -> 111 tok/s). The ablation's 9.7 -> 11.0 TOPS without the epilogue was measured without loads, which is not the GEMM that runs. Kept off (`ARC_H8=1`) for the B60, whose DPAS may gain |
| Vulkan instead of Level Zero (2026-11-05, measured, not built: `bench/vk_probe.cpp` against `membw_probe` / `replay_probe`, driver 101.9150) | the API changes only two things. Read bandwidth: the same, 74.1 GB/s through Vulkan against the 72-75 GB/s Level Zero reaches. Launch cost: 700 small dependent kernels 1.07 against 1.50 us each (4,096 floats), 2.27 against 2.82 (65,536); replayed 0.97 against 1.55. That is ~0.3-0.5 ms per token of 700-930 kernels: under 1 % of the 4B's 56-ms token, less on larger models. llama.cpp's Vulkan backend on the same file (Qwen3.5 4B, b11835): pp512 254 against 855 tok/s here, tg128 15.0 against 16.9. The speed is in the kernels, not in the API; porting every kernel to GLSL was not worth it |
| Fewer kernels per token (fusing norms / quantization into their neighbours), gate + up stacked for Qwen3.5 (2026-11-05, Qwen3.5 4B Q4_K_XL, 19 tok/s, 52 ms a token, ~426 kernels) | not started: measured first. 426-852 empty kernels added to every token cost nothing (median 50.6-52.7 ms either way), so launches and the in-order waits between kernels are not where time goes; fusing would save only the small kernels' own work (rmsnorm_quant, swiglu_quant, gated_norm_quant: ~1.7 ms a token, 3 %). Gate and up as one stacked GEMV: 1-2 ms a token slower. In `gemv_bench` the Q4_K / Q5_K / Q6_K GEMVs reach 72-77 GB/s alone (gate 71.6, up 75.3, z 74.7, down 76.3), while the profile shows them at 48-60 inside the model; GROWS / `GEMV_PF` variants add 3-4 % alone (< 1 % of a token). Later the same day the gap turned out not to exist: every GEMV of the model (2.95 GB, the engine's GROWS / `gemv_v` choice, back to back on Level Zero with no other kernel) took 43.7 ms, against 45 ms for the same GEMVs in `--prof-gen` measured right after (51 ms a token). The 48-60 GB/s profile had been taken while other programs were busy, and the 72-77 GB/s figures were each kernel's best moment. On this laptop, other programs' memory traffic is what moves the GEMVs: one CPU thread copying 64 MB buffers slowed the whole stream from 67.5 to 55 GB/s (three runs out of three), while 1-4 CPU threads doing arithmetic only changed nothing. Neither the size of the data read (0.45 to 3.2 GB: 65-69 GB/s) nor allocating the weights with 64 KB / 2 MB alignment or in 1 GB blocks changed the speed. What is left: the stream reaches 67 GB/s against the 72-75 GB/s peak of the bandwidth probes, and the other kernels take ~5.5 ms a token |
| Expert cache by use instead of recency: segmented LRU (experts used again protected) or fewest-uses victims (2026-11-05, every route of 7 prompts recorded with `ARC_XTRACE` and replayed with the cache's own slots, `bench/xtrace_sim.py`, now `bench/xtrace_sim.cpp`) | not built: Flash Next (19 % cached) at most -2.8 % generation misses, fewest-uses +0.5 to +19 %; Qwen3.6 35B (98.4 % hits) -1.1 to +1.1 %. Belady (future known) -52 % / -76 %: a token's experts are not a set of regulars, so only predicting the next ones could pay. Built and timed by lact-lab on an A770 (#169, 2026-12-12, `slru:0.7`, 256 tokens): at the automatic cache size +0.8 % (Tiel-Coder 35B) and +0.1 % (Qwen4) generation, with a RAM tier at most +2.3 % (a 3 GB cache), without one up to +5.4 %; 4-9 % fewer misses moved `ensure` by under 1 % with the tier. Not taken (the bar: 3 % at a cache size people use) |
| Flash Next prompt gate / up (IQ2_S experts, 16-token tiles): through moe_rg, or with the tile's activations staged in local memory for the work-group's 16 rows (2026-11-05, 4K prompt, alternated) | moe_rg 6.3 -> 8.6 s; local memory 6.2 -> 9.6 s (bit-identical): two work-group barriers per step cost more than 16 sub-groups reading the same activations from the cache |
| SLM staging of q/k for the DeltaNet recurrence | 4x slower (local memory bandwidth) |
| Several tokens per sub-group in the DeltaNet conv | 3x slower (too few sub-groups in flight) |
| A T = 1 DeltaNet recurrence with 4 lanes per state column and 128 registers | bit-identical but slower (35B 248–341 vs 226–254 ms per 96 tokens) |
| Chunked DeltaNet; f16 DeltaNet state | DeltaNet is only 4–9 % of a prompt; f16 saves ~1.5 % at the risk of growing error |
| 256-entry byte-pair table for IQ4_XS; register shuffles with a variable lane index | slower (local-memory bank conflicts, 66 -> 55 GB/s); shuffles halved the speed |
| Q4_K / Q5_K through the vector-load GEMV (`gemv_v`); Q8_0 through it | slower: every lane reloads the shared 16-byte header and their decoding is cheap (Qwen 4B gate 72.3 -> 59.8 GB/s); Q8_0 also slower than the local-memory window GEMV |
| Split-K GEMV for small matrices | 10–15 % faster on 512-row matrices, slower on large ones: no gain overall |
| Per-type GEMV rows / kernels tuned on single repeated matrices; GEMV row-grouping sweeps (1–8) for E4B's 256-row matrices | no gain in the model |
| MoE down projection + combine fused for single tokens | 212 vs 211 ms |
| gemv_glu (fused gate + up + activation) for the 27B | only 24 of 64 layers have matching types, ~0.3 % |
| 256 registers for kernels with small spills (DeltaNet conv 1 KB, MoE gate/up 2 KB) | spill gone, not faster: fewer threads in flight cost as much |
| 32-key tiles in prompt attention | the extra live state spills (2–3 KB): 14–20 % slower for Qwen. Again on 2026-12-28 with one and two tile buffers, 640 / 736 bytes of spill: 203-221 ms against 187-189 (Qwen3.5 4B, 4K prompt) |
| Splitting head dims for Qwen prompt attention (head 256, `attn_ps`) | bit-identical but slower: 1.0–1.6 vs 1.9–2.2 T MAC/s at first (splitting the dims doubles the per-row softmax and P packing work); once 256 registers were used, slower at every shape (926 vs 1,117 ms) |
| `attn_ps` again, through `ARC_ATTN_PLAN` (2026-12-05) | at 8 q heads a kv head (the 35B, 16K prompt) every form was 11-25 % slower, its attention 1.7-2.8x longer; at 6 (the 27B) 4-6 % slower (section 16, phase A) |
| Double-buffered K/V tiles, 8 or 32 tokens per work-group in prompt attention | within 4 % (35B shape at 32K). Later kept on Xe-LPG for heads of up to 256 dims: 4 % less attention time on Qwen3.5 4B (2026-12-28, docs/before-after.md) |
| The head-dim-split decode attention (`attn_dsplit`) for Qwen verification rows (10 Oct) | up to 2x faster for 2-row passes, but rows no longer bit-identical to single-token decoding; later kept for the 35B only, with fixed key splits and a per-row P bound |
| LSC prefetch of the next K/V tiles in decode attention (`prefetch()`, 1–4 tiles ahead) | 37 % slower (27B, 32K: 1.12 -> 1.53 ms per layer): the extra messages compete with the real loads |
| Smaller or larger key splits for decode attention (64–512 keys per sub-group, to fill the last wave) | within 3 % at every shape (27B, 4B, 35B at 32K); the wave-count estimate from the assembly did not hold |
| IQ2/IQ3 GEMV: sign byte computed (`i | parity(i) << 7`) instead of read from a local-memory table, and the sign mask without the 32-bit multiply | gemv_v (the kernel the engine uses for these types) equal or slower: IQ2_XS 63 -> 60 GB/s; only the unused plain gemv got faster. Fewer instructions again did not mean faster |
| More than 3 MTP drafts per step, before the token-outer GEMVs | not faster (27B 3 / 5 / 7: 8.3 / 8.2 / 8.2 tok/s): each draft runs the MTP block with the full output head; a third Gemma draft per pass: +1.5 % |
| A draft head over a fixed vocabulary prefix (`ARC_DRAFT_VOCAB`) | 27B with 7 MTP drafts, first 131,072 ids: code 15.1 -> 16.3 tok/s but Indonesian 6.9 -> 5.8 (its words lie beyond id 131,072); 65,536 slower for both |
| Other MTP confidence cut-offs (`--mtp-min-p`) | 27B, 0.3 / 0.5 / 0.7 / 0.85: code 14.6 / 15.3 / 14.0 / 13.9, Indonesian 6.6 / 6.9 / 6.8 / 6.6 tok/s: 0.5 stays |
| Loading the DFlash2 drafter before the main weights | 27B: its lm_head back from 21 to 10 ms per pass, but other weights slowed and the wall-clock speed was no better (6.1–6.3 vs 6.6 tok/s) |
| Running the next expert group's decode to W8 beside the current group's MoE GEMM, on the second compute engine (Level Zero queue group 1) | a 1 GiB stream kernel and a DP4a kernel: 109 ms one after the other, 89 ms on two engines; the MoE prompt GEMM itself is ALU-bound, so at most ~7 % back for the cross-engine synchronization |
| Prefetching the next layer's experts from a routing guess (its router on this layer's FFN input) | Flash Next, 16 % cache: 37 % of the guesses used, 48 % of the misses caught, SSD reads +55 %, no faster (the SSD is the limit, and wrong guesses take its time). Later: prefetching did pay off for prompts (deep prefetch, 18 Oct, section 2): no guess but every missing expert of the next layer, copied by a second command list on the copy engine, with an event the kernels wait on; the cache never picks a victim among the current layer's or the next layer's experts, and prefetched experts go to the back of the LRU |
| A per-layer LRU for the expert cache (against the cyclic layer order of decoding) | a recorded Flash Next trace: 80 % hits vs 82 % for the global LRU (Belady's optimum: 90 %) |
| Reading a token's few missing expert records in 512 KB pieces, so that more reads are in flight | ssd_bench: one 2.2 MB record 0.88 ms alone, ~0.53 ms as four concurrent pieces; Flash Next generation equal (7.19 vs 7.19 tok/s), SSD time slightly up |
| Layer-major prompt segments of 32K instead of 16K for narrow models (experts decoded once per segment) | 35B, 40K prompt: 530 -> 521 tok/s (the larger residual buffer costs expert-cache room) |
| moe_rg outside its 320–1279-token range | 192 / 256 tokens 268 / 359 vs 324 / 369 tok/s with the per-tile kernels; 1536 / 2048 / 4096 tokens 565 / 571 / 583 vs 595 / 657 / 795 with decode + GEMM (rows decoded once per 16-token tile); 32-slot tiles spill and are slower still (2048: 523); consecutive tiles of one column group in consecutive work-groups: 512 tokens 2 % faster, 2048 tokens 25 % slower |
| moe_rg for Flash Next's gate / up as well (its down projection uses it) | per type at 2048-token chunks: IQ3_XXS 1240 -> 969 ms, IQ3_S 718 -> 570, but IQ2_S 1411 -> 2289; KL to the CPU reference 0.0191 -> 0.0231 (max 0.27 -> 0.49) on the 337-token text |
| Local-memory bank conflicts in the Flash Next mixers (activations read as x[16 l + j]) | transposed: hc_up1 / hc_down1 only 2–3 % faster (kept, bit-identical) |
| Dense weights carved from 512 MB device allocations (an arena), 2 MiB alignment, or trimming the working set at load, against the runs where every dense-weight kernel is ~2x slower | arena: 35B DFlash2 hybrid 22.7 -> 23.2 tok/s and steadier, but 27B prompts 2–5 % slower; alignment and trimming: no visible change |
| Q8_0 GEMV reading the GEMM's interleaved layout (one copy instead of decoding per chunk) | not worth it once Q8_0 decoding per 2048-token chunk fell to 72 ms (~2 % of a prompt) |
| Requantizing Q6_K's per-16 scales to per-32 for the GEMM | per-16 matrices cost only ~4 % more |
| f16 (half2) GEMM or larger key tiles in the vision encoder; int8 vision weights and activations (one pass) | no faster, error 0.8–2.4 %; spills; 10–23 % off the f32 reference with one int8 pass (Later: two int8 passes do fit the Gemma 4 26B encoder, and 8-key tiles help at head 72 once the K / V reads are block reads: section 11) |
| Opting out of Windows power throttling (EcoQoS) | no measurable effect |
| MXFP4 `moe_down_q` at 2-8 rows: every row's reads of a step issued before the first decode, and the next step's prefetched (catduckgnaf, a Pro B60 and four Pro B50s, NemoChonk, 2026-12-31, #295) | bit-identical, level or slightly slower: 22.90 -> 23.15 ms a pass at 6 rows, 20.90 -> 21.00 at 2. Of a launch's 39.7 us at 2 rows about 17 do not depend on the rows and come with the reads (three points, reads-only and arithmetic-only forms); what they are is open |
| IQ4_XS / IQ4_NL value lookup by sub-group shuffle (the 16 values in registers) instead of local-memory tables | one matrix in bench/gemv_bench: 69.5 -> 75.8 GB/s, bit-identical, memory instructions 196 -> 38 in moe_down_q; in the model slower: 27B 4.95 -> 3.5 tok/s plain, MTP code 14.5 -> 12.7, 35B and Flash Next 2-5 % slower. Not kept |
| IQ2 / IQ3_XXS sign table computed (`i | parity(i) << 7`) instead of read from local memory | bit-identical, 16 fewer memory instructions per GEMV (ocloc); in the model 27B 5.03 -> 4.65 tok/s (-7 %), Flash Next 6.8 -> 7.2 (+5 %), 35B within noise. Not kept |
| IQ2 / IQ3 sign mask (`apply_signs4`) without the emulated 32-bit multiply: `s4 * 0x4081 \| s4 << 21` instead of `s4 * 0x204081` (17 Oct, from a `mach` scan of all cached driver binaries) | bit-identical; ocloc: mach -30 to -90 % and 1-9 % fewer instructions in every IQ2/IQ3 GEMV, MoE and decode_w8_sb kernel; in the model 27B 4.6 -> 4.2 tok/s plain (-8 %), MTP -2 % (Indonesian) / +1.5 % (code). Not kept: the third time fewer ALU instructions made these decode loops slower |
| Flash Next mixers `hc_up1` / `hc_down1` with compile-time shapes and every weight loaded at entry, before the barrier (27 Oct, from the ocloc audit: the run-time loop bounds left ~12-20 waited loads in a row, 37-48 GB/s) | no spill at one row; per token hc_up1 9.2 -> 9.6 ms, hc_down1 7.0 -> 7.8 ms; at 2 rows hc_up1 spilled (9.7 -> 16.6 ms). Not kept: loads that look serialized in the assembly were not the limit; the fourth "the asm says it waits" fix that did not pay |
| MoE down projection for 2-8 slots token-outer (27 Oct, from the ocloc audit: each slot's activations loaded once per row, 104 loads where 24 are distinct): the GROWS rows' blocks decoded first, each slot loaded once for all of them | bit-identical by construction; 35B moe_down 2 slots 7.8-8.1 -> 9.2 ms, 5 slots 16.6-17.9 -> 19.3 ms per step. Not kept: the repeated loads were L1 hits; holding 4 rows' decoded blocks costs more. Unlike the 27B verification GEMV, where token-outer doubled the bandwidth (its reloads went to memory) |
| Larger GPU pages / Level Zero virtual memory | the driver already uses 2 MiB pages; mapping physical memory is refused |
| Weight upload (`upload_padded`) reading each tensor from the mapped GGUF in 128 MB windows, in order, the next window prefetched (`PrefetchVirtualMemory` / `madvise`); either copied into one staging buffer first or only prefetched (2026-11-19, after the same idea made the expert-file build 102 -> 73 s) | bit-identical (`--dump-logits`, Qwen3.5 4B and the 27B) but not faster: load times from C: with a warm file cache, three shuffled rounds, median: 27B 13.2 s as before, 19.2 s staged, 14.8 s prefetch only; 4B 4.46 / 5.02 / 4.32 s. The threads' static slices already read the mapping close to in order, so there is nothing to gain; the staging copy only adds a pass. Unlike the expert build, whose batches read ~96 scattered experts at once. A cold load was not measured |
| A faster one-token DeltaNet recurrence (`gdn_recur`), measured first with `bench/gdn_bench.cpp` (2026-12-06): the engine's kernel over 30 distinct 2 MB states against two copies of the same bytes (its own access, vload16 / vstore16 a row; block streaming) | nothing to gain: back to back, gdn_recur and both copies run at the read + write ceiling, ~64-69 GB/s on the 125H, so a token's ~1.5-2 % in gdn_recur is its state's traffic. With a wait after each kernel the timestamps end before the writes have drained, and the kernel looked faster than memory allows: measure read + write kernels back to back (`GDN_BUSY=1`). Earlier bit-identical forms were slower (the 4-lane T = 1 row above; `ARC_GDN_SPLIT`, removed 2026-11-23). Only a smaller state (16 bits) could pay, opt-in and with a KL run at 32K+ |
| QSA's block scores with 16 query rows a work-group instead of 8 (`ARC_QSA_RT=16`, 2026-12-16): half the reads of the pooled keys | the same scores, slower on a Pro B60 (#121, `pp_kit attn`, 256 rows, no spills): 0.22-0.24 ms against 0.09-0.15 at 4K, 0.43 against 0.32 at 16K; 8 stays the default |
| The state step of `gdn_ahead.cl` with 16 state rows a sub-group instead of 8 (2026-12-16, timed in `bench/pp_kit` only, removed): each K and Q operand read feeds two DPAS, so a head reads them in 8 sub-groups, not 16 | right but slower on a Pro B60 (#121, one layer of 8,192 tokens, no spills): 9.30 ms against 6.97 in pieces of 2,048 tokens, 9.16 / 7.33 in one piece, 9.26 / 7.06 in pieces of 1,024; the state step alone 6.7 ms against 4.5-4.9. Likely half the sub-groups cost more than half the reads saved (not shown) |
| Prompt attention (`attn_q8`) with P · V summed in integers across tiles, the plan key `pvi` (2026-12-06, branch `phase2/attn-pvi`, kept as a record): each row's output held as int sums with one float unit, the softmax's rescale on the unit, P quantized against the unit, the DP4a adding straight into the sums (a tile past the unit's range shifts them right, and every 1,024 tiles they shift by one for int32 room) | 35B at 32K on the 125H, A B B A: attention 14.94 -> 14.61 s (-2.2 %), pp unchanged, and the driver spills `attn_q8` 320 bytes (ocloc 26.40 on mtl-h: 704 with k4, 1,216 in Qwen4's QSA form; 0 on bmg). Holding the int sums next to the float ones costs 64 more values a lane (two tiles sharing one P scale spilled 4,000 bytes and ran 15.7 -> 25.9 s), and the int form alone still spilled 384 with every rescale removed. The per-tile P scale is what costs the convert + FMA a value a tile: a fixed scale across tiles rounds the keys of tiles far below the row's max toward 0 while their weight stays in the float sum (a bias on diffuse heads at long context), and a power-of-two shift per tile is one shift + add a value, the same count. Not worth a KL run |
| Qwen4 / Flash Next precise mode's prompt attention (`attn_fa -DFA_QSA`) in half on GPUs without XMX (2026-12-08, `-DFA_HALF`, not kept): each 16-dim slice of the scores and each 16-key block of P · V summed in half (K / V as stored, q and P rounded to f16), added into f32 sums, so no f16 -> f32 conversion of K / V. P · V one q head at a time (with both heads' half sums live, mtl-h spilled 24 scratch messages) | 125H, Qwen4 35B UD-IQ4_XS precise pp4096, A B B A: 160.1 / 157.6 / 147.0 / 163.7 tok/s, attention 2,812 -> 3,480 ms (+24 %). KL against f32 over 480 positions: prose 0.00232 -> 0.00403 (98.3 %), code 0.00121 -> 0.00355 with the same top token at 97.4 %, under the 98 % rule; the half sums cost more than the f16 roundings alone (q and P rounded, f32 sums: code 0.00130 / 100 %). The row on fp16 P · V above, again. On XMX cards the same roundings with f32 sums stay within the rules (`attn_fx16`, `ARC_QSA_FX16`: code 0.00127 / 100 %); its speed is for the B-series to measure |
| DeltaNet's recurrence (`gdn_recur`) with the decays multiplied up in one running factor and the state scaled back at the end (2026-12-28) | no faster alone: 2.03-2.18 ms against 2.01-2.21 for 1,024 tokens on the 125H (means 2.09 / 2.08); its error against f64 grows from 5e-7 to 2.1e-6 at slow decays, and small decays force the state to be written back (409 times in 2,048 tokens at a decay of 0.05) |
| Prompt attention on XMX (`attn_fx`, 128-dim heads) with two query heads or 16 rows a sub-group (2026-12-28, compiled only, ocloc 26.40, bmg-g21) | not timed: 2,304 / 1,984 bytes of spill, today's form none; 32 rows cannot fit, their output alone fills the 256 registers |
| Qwen4's mixer norm reading each row once, not twice (`ARC_HC_CNORM_ONE=1`, branch test/card-forms, not on main; 2026-12-28) | Arc 140T, UD-Q4_K_XL, a 4K prompt (#127): the kernel 415 -> 396 ms fast, 458 -> 440 balanced, the prompt 879.5 -> 883.6 and 573.7 -> 574.8 tok/s, inside its spread. Two Pro B70s, UD-IQ4_XS, `--bench-pp 4096` (#122): the kernel 61.7 / 61.6 -> 57.6 / 57.5 ms fast, 61.2 / 61.0 -> 57.2 / 57.2 balanced, the prompt inside its spread. Not to be run on either again. A gain in its own kernel both times: a default only once its KL is measured in the three modes |
| Inkling 2's generation attention with one softmax step for the keys that are loaded together (`ARC_INK_ATTN_DEC_BLOCK=1`, the same branch; 2026-12-28) | Arc 140T, Inkling 2 Mini UD-Q4_K_XL, ~10.6K tokens (#127): the kernel 860 / 858 -> 855 / 857 ms, generation 3.96 / 3.97 -> 3.77 / 3.87 tok/s: no gain. Fewer instructions (898 -> 839 on bmg-g21) did not mean faster. Two Pro B70s, UD-Q4_K_XL, a 3,998-token text (#122): 188.6 / 188.6 -> 189.6 / 189.6 ms, 55.7 / 55.5 -> 55.5 / 55.4 tok/s. Dropped |
| The chunked DeltaNet recurrence switched on on an Arc 140T (`ARC_GDN_AHEAD=1`; 2026-12-28) | It needs 16-lane XMX and falls back to `gdn_recur` there, so a pair on a 140T measures the same code twice (#127) |
| `moe_gateup` for 6 tokens with the activations loaded before the weights are decoded, or the token ids read once before the K loop (2026-12-31) | NemoChonk UD-Q4_K_XL (a fine-tune), fast, split experts, one Pro B60 + four Pro B50, driver 26.44, off on on off, bit for bit (catduckgnaf, #283): 28.22 / 28.70 / 28.74 / 28.22 us a launch and 28.19 / 28.59 / 28.46 / 28.19: no gain. For 2 tokens the loops do both already |
| `moe_down` with a step's loads before the decode and the next step's started ahead (`ARC_MOE_DN_AHEAD`, never on main; 2026-12-31) | The same cards and model (#283): 6 tokens 22.9 / 22.8 / 23.5 / 22.9 ms a pass, 2 tokens 20.9 / 21.2 / 20.8 / 20.9: level |
| `gemm_router` for 3 and more tokens: one read of the weights for all rows (`TT=T`), or two tokens a sub-group (2026-12-31) | The same cards (#283): 1.8 to 2.2 times slower, and slower. The step from 0.78 ms a pass at 2 tokens to 1.25 at 3 is the B50s': 3 MiB of router weights stay usable for two tokens and are read again for the third |
| Q6_K's order of reads (`ARC_GEMV_Q6_FIRST`: every row's weights asked for before the first is used) for the other weight types at one token (2026-12-31, on paper: the source and the code compiled for a B580, ocloc 26.40; nothing timed) | not built. Q4_K, Q5_K and IQ3_S run in `gemv`, whose block reads fetch each byte once, so there is no double load to save, and the order is there already: a window ahead on dense models (`GEMV_DB`), all rows first on MoE models (`ARC_GEMV_PF=1`). In `gemv_v` they would load twice: 768 bytes asked for a pair of Q4_K blocks' 576. IQ3_XXS and IQ2_XXS (`gemv_v`, 2 rows): the compiler already starts both rows' reads together. IQ4_XS is open at 3 and 4 rows only: nothing is loaded twice there, but each row's reads are waited for in turn |
| `hc_up1` parallel coalesced `hc_q0` across idle sub-groups 1..30 (2026-12-31, 2x A770, Qwen4 UD-IQ4_XS, #295) | bit-identical, 0 spill, no gain: `pp_kit hc` 11.3 -> 11.3 us (Q6S, 1 row); `--prof-gen` `hc_up1` fast 87.43 -> 93.95 ms (+7.5 %), balanced 95.45 -> 95.28 ms (-0.2 %); `tg128` fast 71.28 -> 70.86 (-0.6 %), balanced 62.14 -> 62.29 (+0.2 %) |
| `hc_up1` split raw load / `hc_q6` unpack with `c+1` stream prefetch, `#pragma unroll 1` (2026-12-31, #295) | bit-identical, 0 spill, no gain: `pp_kit hc` 11.3 -> 11.3 us (Q6S, 1 row); `--prof-gen` `hc_up1` fast 87.76 -> 90.26 ms (+2.9 %), balanced 95.30 -> 111.64 ms (+17.1 %); `tg128` fast 69.17 -> 69.17 (0.0 %), balanced 60.80 -> 60.97 (+0.3 %) |

## 8. Compiler flags that this driver honors (tested 16 Oct, driver 32.0.101.9033)

Options go to clBuildProgram (the same binaries then run through Level Zero). The driver rejects unknown options
with a build error, so "accepted" means recognized. Tested on a kernel that spills 1.7 KB at the default:

| Option | Accepted | Effect seen |
|---|---|---|
| `-cl-intel-256-GRF-per-thread` / `-ze-opt-large-register-file` | yes | spill 1728 -> 0 B; 4 threads per EU instead of 7 |
| `-cl-intel-reqd-eu-thread-count=4` | yes | same as 256 GRF (spill 0); 5, 6, 7, 8 behave like the default: Xe-LPG has only two register modes, no middle ground |
| `-cl-intel-128-GRF-per-thread`, `-cl-intel-num-thread-per-eu N` | yes | the default |
| `-cl-intel-enable-auto-large-GRF-mode` | yes | no change: the heuristic kept 128 GRF on a spilling kernel; choose per kernel yourself |
| `-cl-intel-no-prera-scheduling`, `-cl-uniform-work-group-size`, `-cl-no-subgroup-ifp`, `-cl-fast-relaxed-math` | yes | no change in spill; speed effect must be measured per kernel (`-cl-fast-relaxed-math` changes results) |
| `-cl-intel-greater-than-4GB-buffer-required` | yes | slightly different code (spill 1728 -> 1664 B) |
| `-igc_opts '...'` | yes | passes internal IGC flags; the dump flags (`ShaderDumpEnable`) do nothing on the release driver |
| `-cl-intel-fail-on-spill`, `-cl-intel-no-spill`, `-cl-intel-exp-register-file-size=N` | **rejected** | internal-only options |
| `IGC_*` environment variables | ignored | no shader dumps on the release driver |

Sub-group size is fixed in the source with `__attribute__((intel_reqd_sub_group_size(16)))`. To read the generated
assembly you need Intel's offline compiler `ocloc` (not shipped with the driver). Practical rule: keep 128 GRF where a
kernel does not spill (more threads hide memory latency); use 256 GRF per kernel where it spills and measure, since a
small spill can cost less than losing 3 of 7 threads per EU.

**Level Zero:** the OpenCL option `-cl-intel-256-GRF-per-thread` does not survive into a Level Zero module made from
the native binary; the module has to ask for it itself (`-ze-opt-large-register-file` in `zeModuleCreate`). Without
that, decode attention at head size 256 spilled 4 KB per thread and took 3.6 instead of 1.9 ms per layer at 64K.

**Reading the assembly** (`tools/kernel_isa.ps1`: Intel's `ocloc` compiles for Meteor Lake and disassembles; the
driver's own binaries in inferzero's kernel cache can be disassembled the same way, and they differ from ocloc's newer
compiler). The prompt GEMM's hot loop (W8 per-32 scales, 256 GRF) is 1,957 instructions per superblock, 52 % DP4a;
136 `mach` + extra `mul` come from `sc * acc`, an int32 multiply this GPU emulates. Removing it (a 16-bit scale, or
the multiply done in float, both bit-identical) cut the loop to 1,751 instructions — and made the GEMM **3x slower**
(8.2 -> 2.5-2.8 TOPS): the driver's scheduler then interleaved only 2 independent DP4a chains instead of ~5, so each
DP4a waited on the one before it (`{I@2}` instead of `{I@5}` dependencies). Instruction count is not the metric;
the number of independent chains in flight is. Any GEMM change has to be measured, not counted.
Why the scheduler did it: for this large unrolled loop it kept the **source order** (one token at a time: one
activation load, its 16 DP4a, its scale math), so only 2 chains and 1-3 loads were in flight. Writing the interleave
into the source fixes it: load the activation words of 16 tokens first, then run their dot products side by side
(32 chains), then each token's scale math. With the 16-bit scale multiply this gives 1,742 instructions, ~900 of
1,024 DP4a without a dependency wait, no spill, and is bit-identical: 27B GEMM 8.05 -> 8.30 TOPS (gate), 6.62 -> 7.0
(down), 27B prompt 124 -> 127 tok/s; 35B unchanged (its prompt is not GEMM-bound). Rule: if the compiler keeps
source order, the source order must already be the schedule you want. The same study gave the token-outer
verification GEMVs (rows' dot chains written interleaved, no per-token branches) and the DeltaNet state loads as
vload16 (fewer, larger messages in flight), both in section 5.

**The compiler's arithmetic is part of the result.** The kernels build with `-cl-mad-enable`, so the compiler may
contract a multiply and an add into one fused operation, and its choices depend on the surrounding code. In Flash
Next's hc_up1, making the lanes past the zero padding return 0 early was the fastest version (731 ms per 96 tokens)
but changed the compiled arithmetic and with it the results; keeping the same arithmetic on every lane and only
predicating the loads gave 905 -> 843 ms, bit-identical. Check bit identity after adding a branch, even one that
"cannot" change a value.

## 9. What the card studies showed

The studies behind the defaults of section 2, shortened to what still holds. Each change's own numbers are in
[before-after.md](before-after.md); the full studies are in the git history of `docs/xe2-tuning.md` (removed
2026-12-29).

### Prompts on XMX

- **The vector work between DPAS was the first limit, not the DPAS.** An int8 GEMM with a scale per 16 or 32 values
  starts every DPAS from zero and scales its 8 results on the vector unit. On a Pro B60 it was about 10 % faster than
  DP4a. H8 (weights and activations rotated, one scale per column and per token) leaves one multiply at the end of the
  row: the same card's GEMMs then ran 1.58 times as fast.
- **H8 pays only if its rotations are cheap:** in registers instead of through local memory, and in the kernels that
  already touch the data (the decode, the norm). On GPUs without XMX the DP4a GEMMs gain only 1-4 % from it, but it
  lowers the KL of some models (the 4B).
- **Rotate the activations from f32, not from their int8 form:** the 27B's KL 0.00151 -> 0.00113. Random signs before the
  rotation gained nothing on our models.
- **H8 in two passes (`ARC_H8_Q2=1`)** brings the KL back to the plain path's (0.00061 against 0.00112) at about twice
  the GEMMs' time.
- **The tile:** 32 tokens x 64 columns is the largest that builds without spills at 256 registers with 16 lanes; 32 x 128
  and 64 x 64 spill and are 2.5 to 4.6 times slower. The B60's die (B60, B580, B50) is faster at 64 x 32.
- **2D block loads with a prefetch** helped the B-series (a B60's 27B 4K prompt 608 -> 763 tok/s) and slowed the B390
  and Lunar Lake.
- **On 8 lanes (Arc 140T, Alchemist) the reads are the limit.** The packed 32 x 32 loop had fewer instructions and loads
  per DPAS than 32 x 16 and was slower on the 140T. The A770 gained from local-memory tiles, addresses set once before
  the loop, and the split DPAS (`dpasw`); 256-byte local reads, 32 x 48 tiles and global-memory weights lost.
- **f16 DPAS for the prompt GEMMs lost** on the 140T (42-75 tok/s against 173-182 on DP4a). It stays as `ARC_X16`.
- **A B70's defaults are not a B60's.** Tell the dies apart by device ID, not by core count: a Pro B65 has the B60's
  160 EUs on the B70's die.
- **Decode costs the same at any prompt length,** so it dominates short prompts. Weights kept decoded in free memory
  (`ARC_W8_PARTIAL_GB`) take it away.

### Generation

- **Codebook formats are bound by their decoding, not by memory.** Instructions a byte in the hot loop against what the
  card can issue: an A770 about 1.1 at a realistic rate, a B70 about 0.83.

  | Format | Instructions a byte, A770 | Pro B70 |
  |---|---|---|
  | IQ1_M | 2.36 | 2.44-2.71 |
  | IQ2 types | 0.96-1.13 | 0.83-1.21 |
  | IQ3_S (`gemv`) | 0.89-1.00 | 1.00-1.12 |
  | IQ3_XXS | 0.76-0.92 | 0.76-0.89 |
  | IQ4_XS | 0.68-0.80 | 0.63-0.72 |
  | Q4_K | 0.42-0.56 | 0.49-0.64 |
  | Q8_0 | 0.14-0.26 | 0.18-0.23 |

  (Counted offline on 2026-12-07 with `tools\kernel_isa.ps1 -Loops`, before the sign-mask form.) The K-quants and Q8_0
  have room: there the loads in flight decide.
- **What cut the decoding:** 16-bit operands for products that fit (Xe-HPG and Xe-LPG have no 32 x 32 multiply), sign
  masks from a table (`ARC_GV_SGNMASK`), the window read as words on 16 lanes (`ARC_GV_WORDS`). **What did not:** a
  sub-group shuffle with a different index per lane, which Xe2 compiles into a loop with branches.
- **Rows per sub-group from the thread count.** A matrix's sub-groups should fill whole rounds of the GPU's threads
  (`ARC_GEMV_WAVE`: a B70's 27B 32.3 -> 35.2 tok/s). At 1,280 threads or fewer the rule by weight type is faster.
- **Small kernels need enough sub-groups.** One work-group per row leaves most Xe-cores idle (`ARC_WIDE_ROWS`).
- **256 registers cost generation on an A770** (22.93 -> 21.33 tok/s): with half the threads, fewer short kernels
  overlap. Prompt kernels are long enough for that not to matter.
- **Fewer launches beat cheaper launches.** Recorded command lists help where a launch is dear (Alchemist, the 140T:
  `ARC_BATCH`). Replaying a whole step was neutral or slower than the immediate list on every card measured, so it was
  removed. Host waits inside a token cost the most: `ARC_XALL` took a B60's 35B from 43 waits a token to 3, 78.8 -> 88.1
  tok/s.
- **Vector f16 needs 32-lane sub-groups on Xe2** for its full rate; with 16 lanes it runs at the f32 rate.

### DeltaNet, attention and the NPU

- The DeltaNet in chunks, on vectors or on XMX, was slower than the token-by-token `gdn_recur` (a B60's 27B prompt
  918 against 1,087 tok/s).
- Integer attention sums on DPAS equal DP4a bit for bit, and were faster on the B-series and the B390.
- **A 4-bit KV cache** (simulated, 2026-10-18): K is the sensitive half, K and V together cost 1.3 to 2.5 times the KL
  of V alone. A scale per 32 or 64 values beats one per key. The error did not grow from 8K to 32K tokens, and int8
  for the first 128 and the newest 4,096 keys took most of it away.
- The NPU does not add to a GPU with XMX: it turns H8 off, and no share makes that up (B390: 193-330 against 613-628
  tok/s).

### Measured and not kept, so nobody times it twice

The Qwen3.8 27B IQ3_S unless named; tok/s, the default against the form. Forms that lost on the laptop are in section 7,
those with a row of their own in sections 2 and 3.

| Form | Card | Default -> form | Why, where known |
|---|---|---|---|
| `ARC_GEMV_GRF=256` | Pro B60 | 23.72 -> 21.53; the 35B 79.93 -> 78.80 | half the threads |
| `ARC_GVROWS=1` / `2` / `4` | Pro B60 | 23.72 -> 20.41 / 23.09 / 22.60 | |
| `ARC_GEMV_GU=1` | Pro B60 | 23.72 -> 22.79 | |
| `ARC_GEMV_SMALL_WG=1` | Pro B60, the 35B | 80.35 -> 55.85 | not known; no gain on the 27B |
| `ARC_BATCH=16` / `32` / `128` | Pro B60 | 23.72 -> 21.25 / 22.67 / 22.02; the 35B 78.77 -> 49-51 | a MoE layer's waits keep the lists short |
| `ARC_MOE_GR_GU` / `_DN` | Pro B60, the 35B | 78.77 -> 77.95-78.33 | (kept for Qwen4 and Flash Next) |
| `ARC_IQ3S_TILE=1` | Pro B70 / B65 | 35.24 -> 32.7 / 22.0 -> 20.7 | fewer instructions, but smaller block reads |
| `ARC_GV_IQ3S=1` | Pro B60 | 23.0 -> 16.3 | each lane reads its own blocks; before the rows by thread count |
| K split inside a GEMV's work-group | Pro B70 | about 2 % of the GPU time at best | 3-12 % slower on the larger matrices; other sums |
| `ARC_GEMM_TM=32` / `ARC_GEMM_GRF=256` with H8, 4K | Pro B60 | 918 -> 750 / 783 | before the wide tile |
| Tiles 32 x 96 / 32 x 32 / 32 x 128 / 64 x 64, 8K | Pro B70 | 2,727 -> 2,534 / 2,511 / 1,084 / 589 | the last two spill |
| `ARC_GEMM_WGY=2` / `4`, `ARC_GEMM_RG=2` / `8`, 8K | Pro B70 | 2,727 -> 2,356 / 2,630, 2,698 / 2,704 | |
| `--chunk 8192`, 16K | Pro B60 | 1,359 -> 1,368 | within noise |
| `ARC_H8_NORM=1`, 4K | Pro B60 | 1,522 -> 1,509 | (a B70 gained: 2,890 -> 2,972) |
| `ARC_GEMM_XW_LOCK=1`, 4K | Arc 140T | 405.0 -> 387.2 | a B70: no gain |
| `ARC_GEMM_XW_PF=3`, `_PFD=2` / `ARC_GEMM_XW_WGX=4`, 4K | Arc B390 | 623-637 -> 564 / 596-613 | |
| `gemm_x8`, 2K; with `ARC_X8_W=1` | Arc 140T | DP4a 172-183 -> 108-114; 107 | twice the vector work a multiply; too few threads |
| DP4a GEMM at 128 registers | 125H | 120 -> 19 | spills in every layout |
| 256-byte local reads / 128-value stages | A770 | -9.6 % / -4.3 % | |
| The tile walked as a snake | A770 | +0.3 to +0.6 % | within the drift; removed |
| `ARC_TP_ATT_QSPLIT=1`, 16K | four Pro B60s | the prompt 3,442-3,535 -> 4,287-4,292; generation 101.6 -> 13.0 in that one run | one slow first step, not explained (the median step was 8.1 ms): time it again before calling it a loss |
| `gdn_chunk` on vectors, 4K | 125H, the 4B | `gdn_recur` 252-272 ms -> 2,409 ms | its local-memory reads |
| `--act256` | 125H, the 35B | KL against the default up to 0.026 | the greedy text changed at the 4th token |
| 16-bit multiply casts in IQ3_S | Xe2 (counted) | 849 -> 888 instructions | only moves added; a gain on 8-lane GPUs |

## 10. Mistakes worth avoiding

**Memory access**

- **Never let each lane load its own scattered scalars.** Flash Next's gated-mean mixer read each lane's 16 values
  one by one: every load instruction touched 16 cache lines. Vector loads made it 45 -> 3.7 ms per 2048-row chunk
  (12x). The same pattern made the W8 decoder that read global memory byte by byte 2.7x slower than the
  vector-loading one, and a vector block decoder slower than the superblock one for codebook types (each lane its own
  superblock: 16 cache lines per load instruction).
- **An identical test is not proof of a memory-ordering hazard's absence.** Reading back values a work-item just
  wrote passed every test but can return stale cache lines; keep such values in registers. Likewise a non-blocking
  upload of a prompt chunk could read the host buffer after the next chunk overwrote it (only with >= 3 chunks in one
  call, only in `run.exe`).
- **Level Zero kernels use raw pointers.** A read past an allocation that OpenCL clamped harmlessly is a GPU page
  fault ("device lost") under Level Zero: give buffers that block reads may overrun some slack (+64 KB per expert
  cache piece). Kernels that reach memory not passed as an argument (expert addresses from a table) need
  `zeKernelSetIndirectAccess`, or the driver may leave that memory paged out (only ~9.9 of 15.5 GiB were resident;
  random crashes in about half of the server test sequences). Set it only on those kernels: on every kernel it made
  the driver touch every allocation per launch, and the 27B got slower.
- **A prefetch's evictions must respect every layer still in use.** In the first deep prefetch a small expert pool
  was shared by three consecutive layers, and the next chunk's victim walk could evict that chunk's own hits: rows
  2048 and later came out wrong, and the first visible error was one layer later than the cause. A dump of the
  logits per layer and per chunk found it; the debugging guesses (stale cache lines, overreads, event reuse) were
  each ruled out first and none was the cause.
- **Release what you allocate.** The engine never freed its GPU buffers, so the dry load that sizes the context
  stayed resident and made the real load page.

**Measurement**

- **Check what the compiler actually received.** I once concluded that Level Zero ignores the 256-register flag;
  my own environment switch had come out empty, so the flag was never passed. Print each kernel's build options and
  spill size (`ARC_ZE_KPROPS=1`) before blaming a driver.
- **Run-to-run variance is 10–30 %, so A/B tests must alternate and repeat.** About one 35B run in five ran 14–16
  instead of 21–23 tok/s with identical work and 100 % expert hits: every dense-weight kernel (output head, qkv, z,
  ssm_out, q, o, drafter) was ~2x slower while the expert kernels (1 GB pool chunks) kept full speed, and those runs
  also loaded slowest. The suspect is where the weight buffers land in physical memory; nothing tried removed it. A
  server started while Windows was still releasing the previous one's memory ran at half speed for its whole life
  (35B + MTP 11.9 vs 26.5 tok/s, identical logs): wait a few seconds between runs. A 32K-context E4B run once read
  10.8 instead of 17.9 tok/s, seven repeats 18.5–19.0. Treat a single slow or fast run as noise until it repeats.
- **Do not measure next to another GPU process.** A CPU reference running alongside, a second server, or an idle
  loaded server (an E4B load took 13–43 s instead of 2 s) all distorted numbers. `runz.exe` warns when it sees one.
- **The first run after a kernel source change includes JIT compiles.** A 27B generation right after a 32K prompt
  took 18.4 s for its first step (a dozen decode-attention variants compiled), then 238 ms per step; after an
  update, the 27B with DFlash2 needed 37 s for a 27-token prompt and then ran 1–3 tok/s while kernels compiled; a
  first image took ~60 s instead of ~3 s. Report the median step (runz prints it), warm up before timing, and in a
  server compile ahead: inferzero now runs a short prompt, a token and a verification pass of every draft count once
  per model, options and kernel sources, with a marker in the kernel cache so later starts skip it (8 s once for the
  27B, 18 s for the 35B). A persistent kernel binary cache removes the stalls after the first use.
- **The first request after a load also pays first-touch costs** for the weights (27B: 27.5 s for a 15-token request
  that takes 2.8 s warm).
- **A profile changes what it measures and hides what is not a kernel.** With an event on every launch the 27B ran
  4.29 instead of 4.8 tok/s, and per-kernel GPU times show nothing of the host: the speculative loop's
  `nth_element` and scalar double exp cost 8–9 % while the GPU waited, and compiles or a driver pause look like a
  slow GPU. Compare the wall time per step with the summed GPU time (27B: 233 vs 223 ms, so ~4 % gaps) before
  optimizing kernels.
- **Benchmarks of one kernel can mislead.** Small-matrix benchmarks lie about GB/s (kernel launch time dominates;
  measure on matrices that stream from memory); a GEMV row choice that won in the bench was 2 % slower in the model;
  a peak DP4a microbenchmark favoured SIMD8, which was 28 % slower in the GEMM. Confirm every win end to end.
- **Other programs' memory traffic moves every bandwidth number.** The iGPU shares the memory with the CPU: one CPU
  thread copying memory cut the 4B's GEMVs from 67.5 to 55 GB/s, while CPU arithmetic changed nothing. A profile
  taken at a busy moment (48-60 GB/s) looked like "the GEMVs are slower inside the model", which they were not
  (2026-11-05, section 7). Compare two things back to back, alternated, rather than against an older number.
- **Estimates from one component can be wrong in either direction.** Level Zero was first dismissed because the gaps
  between kernels were only 1.6–2 %; run end to end it was clearly faster (35B time to first token 6.45 -> 4.07 s).
- **Measure the noise floor before judging an accuracy change.** For the MoE models even f16 against int8 K/V
  gives KL 0.011 (35B; 27B: 0.0006): a small change in attention can pick other experts. A 4-bit V cache
  (KL 0.0095-0.016) is about one more such step, not a 15x regression.
- **Rarely used paths break silently.** `--attn-f32` had no QSA masks and gave Flash Next a perplexity of 42.6;
  it was only found by using it as a baseline. Refuse a combination you do not test.
- **DFlash2 needs the expert cache it competes with.** On the 35B at 262K (cache 71 %) its 8-row verification
  brought nothing for code (36.5 vs 36.6 tok/s MTP only) and cost Indonesian 19.2 vs 23.4.
- **Logit differences at ~0.0003 KL are noise** from int8 rounding flips (±15–30 % run to run); judge accuracy over
  many positions and prompts. Changing only the 27B's score rounding moved its KL 0.000355 -> 0.000414.
- **Fusing two kernels can change the rounding: `-cl-mad-enable` makes one fma across the old boundary**
  (2026-11-24, Inkling 2's I2 step 1). Kernel A ended in `o = t * s` and stored o; kernel B read it and added
  `x + o`. In one kernel the compiler fused the multiply and the add into `fma(t, s, x)`, one rounding instead of two,
  and the tiny model's 23rd generated token changed. The fix: the add reads the stored value back through a
  `volatile` pointer, so it gets the rounded o as kernel B did. **Rule: every fusion whose first half ends in a
  multiply and whose second half adds to it needs that guard (or a KL check, if it may round differently).** A
  plain `#pragma OPENCL FP_CONTRACT OFF` is not enough with `-cl-mad-enable`.

- **A profile's bandwidth share can mislead about fused kernels** (2026-12-09, the B60's hc_up1). The fused
  `hc_up1 -DHC_UPQ`, which quantizes its own output in the last work-group of each superblock, showed 54 % of the
  bandwidth against 68 % for `hc_up1` plus a separate `quant`. The ISA (ocloc 26.40 bmg-g21) shows where the difference
  goes: a barrier with a global fence, a GPU-scope release fence (`fence.ugm.none.gpu`) and an atomic in every
  work-group, then a second barrier. That is ~7.7 us a launch of round trips, not bytes. Its `volatile` reads were not
  the cost: without them the ISA is identical. `--prof-gen` serializes the kernels, so it shows the fences but hides the
  separate form's extra launch. Plain steps show both, and on Andr010's B60 they were a wash (18.19 / 18.31 ms
  fused, 18.49 / 17.92 separate). **Rule: compare a fusion by plain steps, A B B A, not by its row in the profile.**
  (2026-12-13: four owners' runs settled it, the separate form +7 % on a B60 and a B70, +3.6 % on B50s; the fused one is
  removed.)
- **An indirect launch lost a Pro B70** (2026-12-13, `bench/tile_probe`, #122): a kernel wrote the group count, a
  barrier, then `zeCommandListAppendLaunchKernelIndirect`. It ran on the laptop; on the B70 the first one never
  finished. The cause is not known (a count read before the write reached memory would fit). **Rule: no indirect
  launches in the engine or in a tool for owners.** Launching for the most there can be costs nothing there.

**Process**

- **References have bugs too.** The CPU reference decoded only 512 of 640 values of a Q8_0 row and produced NaN in
  a silu built with `/fp:fast` (x / inf); per-block residual dumps from both sides found both.
- **Test scripts must stop their servers even when they fail.** A failed overnight script left a ~14 GB server
  running and the laptop hung by morning.
- **A kernel that takes over another's quantization must write everything that one writes, in every mode.** In a
  two-pass model's precise mode (Qwen4) every `ops` kernel is built with `-DQ2_AQ`, so `quant_rows` also writes the
  rounding residual's int8 rows, scales and sums. `hc_up1` quantizing its own output (2026-12-19) first wrote only the
  values: fast mode matched bit for bit, precise mode did not. Check both modes, and read the kernel's build options
  as the engine passes them, not as the source shows them.

## 11. Correctness discipline that kept this sane

- An independent f32 CPU reference for every architecture (`tools/ref_forward`), compared by KL over all prompt
  positions (`run --kl-decode` for the generation path), and greedy output compared with llama.cpp; tokenizer and
  chat templates checked against llama-tokenize and the GGUF's Jinja templates.
- Every kernel change either bit-identical to the previous one (checked by dumping logits with `run --dump-logits`,
  and per matrix with `bench/gemv_bench GB_CMP`) or measured against the reference; Level Zero and OpenCL engines
  produce bit-identical logits on every model. When results may change, the bar was: mean KL <= baseline and
  < 1e-3, top-1 agreement >= baseline - 0.1 point, perplexity up < 0.1 %, greedy equal except at near-ties.
- Speculative decoding only accepted when the answer is identical to plain decoding, which requires verification
  rows bit-identical to single-token decoding: a 35B verification kernel that split the keys differently drifted
  after ~40 tokens of a 2K prompt, and only on long prompts.
- MoE results depend on how a prompt is chunked (per-tile kernels, decode + GEMM and single-token paths sum in
  different orders): compare engines with the same chunk sizes, and prefer kernels whose results do not depend on it
  (moe_rg equals decode + GEMM bit for bit).
- Locate an accuracy problem by simulating each rounding in the f32 reference: it pinned Gemma's drift on the
  per-row V scale (median KL 0.0071 -> 0.0017 in simulation with per-64 scales), showed that a vision encoder needs
  f32 activations, and that Gemma 4 is ~7x and Flash Next even more sensitive to int8 activations than Qwen3.5
  (Flash Next 337-token text: engine KL 0.15, reference with int8 activations 0.13).
- A single-position or 20-position KL is not a metric: one near-tied position swung a Gemma test between 0.009 and
  0.043 across builds whose intermediate values differed by at most 1e-6. Raw-text perplexity did not rank engines
  on Gemma either (130 / 120 / 113 / 111 across four engines).
- Per-kernel tests on real model tensors against the CPU dequantization (`bench/gemv_bench`, `bench/attn_dec_bench`).
- Run the same conversation alone and interleaved with another one in a second slot, and compare every logit bit for
  bit (`runz --slots-check`): a buffer read before it is written shows up as a difference, because the leftover memory
  differs. That is how the MTP block was found reading KV rows that DFlash2 steps never wrote (its drafts after those
  steps changed with what the slot held before; the output was still right, the drafts were verified).

## 12. Serving an agent (Pi) on this laptop

- Put recurrent-state snapshots where the client's next request diverges: Pi drops an aborted reply, so the resume
  point moved to the start of the assistant header (next message 21.5 -> 5.0 s); Qwen's template drops earlier
  reasoning once the user writes again, so a third snapshot at the start of the last assistant turn (5.2 instead of
  16.8 s on the 9B).
- Cancel within one layer when the client hangs up (the socket polled after every layer and token): the GPU was busy
  73 s after Esc on a 7K-token prompt, now ~1 s, with the block in progress rolled back exactly.
- Constrain tool calls to the tool's schema while they are written: Gemma E4B under stress, 2/10 -> 9/10 well-formed
  calls; a call that is already well formed is sampled exactly as before (1–2 of ~1,100 tokens corrected).
- Stream tool-call arguments as they are generated (a 2,368-token `write` showed nothing for 6 minutes), and never
  split a UTF-8 character across stream pieces or JSON strings.

## 13. Later lessons

### 22-23 October 2026

- **Accuracy has a budget too, and it can be split.** Gemma 4 was ~7x more sensitive to int8 rounding than Qwen.
  Two int8 passes per matmul input (the value, then its rounding residual) plus float attention took the 26B from
  KL 0.0985 to 0.0042 at about the same generation speed (single tokens read the weights once for both passes);
  E4B needed only the float attention (0.00075) and keeps one pass, 1.5x faster prompts. Decide per model against
  a stated limit (here KL < 0.015) instead of one rule for all.
- **Find what costs the KL before fixing it.** The f32 CPU reference can round each part the way the engine does
  (`REF_Q`, `REF_Q2`, `REF_ATTQ`, `REF_WQ8` in `tools/ref_forward`). On Flash Next the sources did not add up: the
  BF16 hyper-connection weights stored as Q8_0 cost 0.035 alone, the matmul inputs 0.037 alone, both together still
  ~0.035. A model whose error saturates like that only gets below the limit when every part is precise.
- **Attention is a bandwidth problem before it is a compute problem.** Gemma's float attention at head size 512
  ran at ~12 % of the f32 peak because every query row read all K / V rows again. Splitting each head over 8
  sub-groups (4 output values per lane) and giving a work-group as many query rows as fit 64 output floats per lane
  (each K / V row read once for all of them) gave the 26B +17 %, the E4B +27 % and the 12B +40 % on 14K prompts, bit
  for bit; for the head-256 sliding layers the same kernel with 4 rows beat the 32-row tile kernel (4.2 -> 2.3 s). 16
  sub-groups or more rows than the register budget allows were slower every time: measure the register budget, not
  the theory.
- **A kernel's first use costs seconds per process even from the kernel cache.** The server warmed up with one
  token, so the first long prompt paid the large-chunk kernels (35B: 8.6 s instead of 3.5 s); a 512-token warm-up
  prompt at start moved that out of the first request.
- **Bigger prompt chunks are not free with streamed experts.** A larger chunk needs larger buffers, which come out
  of the expert cache: on Flash Next chunk 8192 made the prompt 15 % faster and generation 12 % slower.
- **Fusing two passes into one kernel can lose to register pressure.** Both passes of the MoE GEMM in one launch
  (weights decoded once) were bit-identical but spilled 2.5 KB and gained 1 %.
- **Newer Intel GPUs drop 8-lane sub-groups.** Xe2 / Xe3 (Lunar Lake, Battlemage, Panther Lake) refuse kernels with
  `intel_reqd_sub_group_size(8)` ("required subgroup size 8 ... unsupported"); read
  `CL_DEVICE_SUB_GROUP_SIZES_INTEL` at start and build such kernels with 16 lanes there. Their 64-byte registers
  hold at 16 lanes what Xe-LPG's 32-byte registers hold at 8. They also have XMX: DPAS on int8 gives the same exact
  integer sums as DP4a, so an XMX GEMM can be checked bit for bit against the DP4a one at start; `ocloc` compiles
  for those targets on a machine without them (`-device ptl`, `bmg`, `lnl`).
- **A web UI talking to the engine needs little server help.** Web search and page reading are two plain HTTP
  endpoints (WinHTTP; every host and redirect resolved and checked for private addresses first); the tool loop, the
  voice conversation (loudness-based end-of-speech, sentence-by-sentence speech synthesis, barge-in) and searches
  that run in the background while the model talks all live in the page.

### 24 October 2026

- (30 October) **A program-wide define overrides the one a caller passes.** The engine appends its two-pass offsets
  (`-DQ2_AQ ...`) to every build of `ops.cl` in two-pass mode; an encoder that built `vit_quant_pad` with its own
  offsets got the engine's, so the residual landed inside its first pass: a few tokens 50-90 % off, different on
  every run (which kernel finished first). Ask the build log (`ARC_ZE_KPROPS` prints the options) before trusting
  that your `-D` is the one in effect, and treat "wrong on a few rows, different each run" as two writers on one
  buffer, not as precision.
- (30 October) **Requantizing Q8_0 weights to Q8_0 is exact.** Qwen3-ASR's encoder ships Q8_0; turning it into f16
  for an f16 GEMM rounds it (0.059 % off the f32 encoder), while the int8 two-pass GEMM on the same 32-value blocks
  reproduces them bit for bit (0.037 %, and 34 % faster). For a quantized file, the int8 path can be the more
  accurate one.

(Flint, the model behind two of these lessons, is no longer supported since 25 October; the lessons stand.)

- **In a mixture of experts with a sigmoid router, the KL comes from expert choices that are near ties.** Flint's
  KL against the f32 reference was 0.029; rounding the V rows to f16 alone (simulated in the reference) moved the
  model as far as the whole engine, because one near-tie expert choice flipped. f32 V rows plus a router on the
  file's BF16 rows with f32 inputs (and two int8 passes elsewhere) gave 0.0043. Simulate each rounding in the f32
  reference first: it names the part that decides the error before any kernel is written.
- **A macro default defined earlier in a big kernel file silently wins.** `#ifndef HD / #define HD 64` near the
  vision attention was dead code because an unrelated `#define HD 256` came first in the same file: the E2B / E4B
  encoder read 256-dim rows of 64-dim heads (wrong answers, register spills, 51.5 s instead of 3.1 s per image).
  Pass every size a kernel depends on from the host, always.
- **An attribute line belongs directly above its kernel.** `intel_reqd_sub_group_size(16)` lines that had a new
  kernel inserted between them and their kernel moved to the newcomer; the old kernel still worked only because the
  compiler happened to pick 16 lanes. A self-audit found two of them (the 26B router GEMV and every encoder GEMM).
- **Lower precision is not faster when the kernel is already at the f32 limit.** An int8 vision attention (DP4a
  scores, 1,536 -> 1,122 instructions in ocloc) was accurate enough but slower, 5.4 -> 6.1-6.7 s; skipping P·V
  entirely did not change the time either. What helped instead was fewer memory messages: K / V rows in one 8-wide
  block read (2 messages per row instead of 9) and, at head size 72, tiles of 8 keys (attention 5.43 -> 3.81 s).
- **Read the GPU assembly before tuning.** `ocloc` disassembly showed Flint's attention prep kernel at 8,855
  instructions for work worth 481 and spills in the two-pass expert kernels; removing them was worth more than any
  launch-size sweep.
- **An external USB drive can hand the engine wrong weights without an error.** During a test run the drive reset
  (System log: disk 153, UASPStor 129) and Windows' file cache kept pages that had come in wrong: the 27B produced
  garbage in three processes in a row, and a buffered SHA-256 of the file gave a wrong hash twice, while an unbuffered
  read matched the original. Reconnecting the drive cleared it. When a model on removable storage misbehaves, check
  the disk events and hash with an unbuffered read before suspecting the kernels.

### 25-30 November 2026

**Measuring speed:**
- **Count each kernel's bytes, then its GB/s against the card's peak.** A kernel's milliseconds alone can't say whether
  it's slow. Its share of the measured bandwidth can. On the 125H the 4B's large GEMVs read at 87-93 %. Inkling 2's
  decode attention reads at 5 % while taking 26 % of a step, so its time isn't bytes but occupancy: 24 work-groups,
  uncoalesced per-lane dots, and each query head of a group re-reading the same KV rows. (`--prof` / `--prof-gen`,
  docs/gemm-inventory.md G.)
- **Fewer launches alone gain little.** Gate and up in one GEMV launch was −3 % on the 125H's 27B and −4 % on a B60, and
  command-list batching gained nothing on the B60. The ~7 µs idle a launch on the 125H is an average over a model's
  token, not what removing one launch saves. Fusion pays by removing passes over memory (a norm and its quantization,
  an epilogue), not by the count.
- **Heat dominates the small models on the laptop.** The 4B ran ~18 % faster when it went first on a cool machine than
  in every later run. A speed change is judged on before / after pairs after a heat soak, never against one table
  (gemm-inventory.md E).
- **An MoE token's host waits come from the expert cache, not the routing.** Routing already runs on the GPU. The
  waits are the cache reading which experts a layer uses, to find the misses. With every expert cached,
  `ARC_XALL` skips them (a B60's 35B: 43 → 3 waits a token, +12 %).

**Accuracy:**
- **A "bit-identical" claim can break silently later.** Gemma 4's `add_norm_quant` was "identical to the two separate
  kernels" when written, and isn't now. `tools/gemm_check` compares each fused form with its unfused chain at random
  sizes and runs each twice, so such a drift shows. Same trap as section 10's fma: `-cl-mad-enable` across a fused
  boundary.
- **H8's rotation costs more where a row's mean over K is large:** one scale a row must cover the coefficient the mean
  goes into. Real rows are centred, except the DeltaNet output projections (`ssm_out`, ~3x the others), the first
  place to check if H8's KL moves.
- **Converting one 4-bit format to another rounds twice.** NVFP4 (a scale per 16) can't go to a 32-block format
  exactly. Its fast path is a kernel that reads it as it is.

**Memory and failsafes:**
- **On Windows every GPU counts all of the process's mapped RAM.** A split model's RAM tier must fit one GPU's share of
  the budget, less what every GPU maps outside it (staging, the sums' buffers). An estimate made before the other GPUs
  allocate reads "0 in use", so the size also needs a guard while it fills, under a lock across the shards' threads.
- **A watchdog must count kernel builds as progress.** The first pass after an update compiles every kernel on every
  GPU between two sums, and a 120 s "no progress" limit took that for a hang.
- **Two kernel caches:** ours (`.inferzero\kernels`, keyed by source, options, GPU, driver and compiler) and the
  driver's own
  (`~/.cache/neo_compiler_cache` on Linux). A "cold" test must clear both.
- **A decode into a buffer that doesn't exist hung the GPU for minutes, with no error.** Every kernel that writes a
  buffer the host sized checks the size before it launches.
- **Linux's `xe` driver resets a hung engine by itself,** and the card works afterwards. Windows didn't, in our tests.
  An iGPU that drives the screen is a different case again (section 14).
- **Weights or KV in host memory cost the same per byte, each token.** KV there costs only once a conversation grows
  past the GPU's part, while weights cost on every token.

**Test tools that tell the truth:**
- **A check that checked nothing must fail:**
  - a run that skipped every model (NOTHING CHECKED);
  - a prompt that ended on a finished sentence, so the model stopped after a few tokens (SHORT);
  - a baseline row that disappeared (GONE);
  - a fused form that never ran (its "= base" proves nothing).
- **Windows PowerShell 5.1's traps, each found the hard way:**
  - a filtered list of one pair unrolls into its two strings;
  - ConvertFrom-Json sends a whole array down a pipeline as one object;
  - variable names ignore case (`$long` is `$Long`);
  - a second `-match` resets `$Matches`;
  - `$ErrorActionPreference = "Stop"` ends the script at a child's first stderr line.
- **A test stand-in must print what the real program prints.** A mock that printed a line serverz never prints let a
  broken regex pass.
- **Hiding names in a public file:** match case-insensitively, hide from a path's start to the end of the line (folder
  names hold spaces), and include 8.3 short paths and the console's code page.

## 14. A hung kernel on the iGPU that drives the screen (23 November 2026)

- **A test kernel whose barriers sat in role branches hung the laptop's GPU, and the screen went black.** The X8_SLM
  R3 attention form ran its producer and its consumers in loops of their own, each with its barriers. OpenCL leaves
  that undefined, and at a one-span prompt (20 tokens) the counts differed, so one sub-group waited at a barrier the
  others never reached. Windows did not reset the GPU. More GPU runs went onto the hung GPU, and the 125H's iGPU
  also drives the display: the user had to force a shutdown, twice that day.
- **What to do instead:** every barrier in the same control flow for all work-items (one loop, the role work inside
  it, the barriers outside the branches); the smallest cases (N < 32, 32, 33) first, one process at a time, under a
  watchdog; and after one hang, no GPU work at all until a restart.
- **The failsafe that came of it** ([gpu-failsafe.md](gpu-failsafe.md)): `ARC_GPU_WAIT_S`, a wait limit that names
  the last kernel and ends the process (code 3); a hang marker that refuses GPU work until the computer restarts;
  `bench/gpu_guard.ps1` / `.sh`, which every GPU test on the laptop runs through.

## 15. The benchmark's prompt uses few experts (17 December 2026)

**`runz --bench-pp N` without a text feeds made-up tokens** (1000 + i x 7919 mod 50000). A mixture-of-experts model
sends them to far fewer experts than real text. Recorded with the f32 reference on the CPU, then counted and replayed
through the expert cache's rules:

| | Inkling 2 Mini, made-up 4K | code 8K | prose 8K | Qwen4, made-up 4K | code 8K |
|---|---|---|---|---|---|
| experts a 2,048-token chunk uses in a layer | 56 % | 94 % | 92 % | 58 % | 89 % |
| routes that go to the busiest quarter of them | 95 % | 68 % | 74 % | 95 % | 74 % |
| tokens an expert gets in that chunk, median | 28 | 79 | 63 | 13 | 35 |
| missing experts a pass then uses, 55 % cached | 29-34 % | 90-92 % | 82-91 % | 61 % | 96 % |

This rests on one text of each kind a model, no prose for Qwen4, and a replay. No card has timed it yet.

- **Measure expert-cache settings on a text**, never on the made-up tokens: `--bench-pp N --text-file F`. They made
  fetching a whole layer's experts ahead (`ARC_XDEEP_MIN`) look wasteful, as under a third of Inkling's copies were
  used. On real text 80-92 % are, in every pass. A rule that turned it off below a share of 40 % was designed and then
  dropped: on both texts it would never have acted, except in a pass right after a made-up prompt.
- **The made-up tokens also understate the copies.** Inkling with 79 % of its experts cached, the cache warm and no
  fetching ahead: about 600 copies for 4K made-up tokens, about 3,100 for 8K of code and 3,000 for 8K of prose.
- **Tile sizes hold.** On real text tiles of 16 compute 1-3 % more slots than on the made-up tokens, tiles of 64
  3-10 % more.
- **Work done once an expert grows.** Decode + GEMM decodes 1.4-1.7 times as many experts' weights a chunk, so the chunk
  size from which it beats `moe_rg` is larger than the made-up tokens said: 2,048 rows on the laptop, not 1,280
  (2026-12-17, docs/before-after.md). Other GPU kinds are not measured on a text yet.
- Dense models have no routes, so this does not touch their figures.

## 16. How to sweep a GPU (2026-11-21): `bench\gpu_sweep.ps1`, phase X with `xw_peak --all`

One command measures every switch on any Intel GPU. It can be stopped and run again: it goes on where it stopped.

```powershell
.\bench\gpu_sweep.ps1 -Model C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
```

- **Phases** `GPXDTKM` by default (`-Phases` picks some): G generation, P the prompt, each with H (logits
  against the defaults) and C (the best combination); A the attention at depth, below, only when asked (`-Phases A`,
  or `-Phases GPAXDTKM` with the others: it adds 16K / 32K prompts to the sweep's time); X the 8-lane XMX GEMM, below;
  D drafting; T the XMX tile per GEMM; K where the time goes; M a MoE model's switches (`-MoeModel`).
- **Contexts** (`-Contexts`, default `512,4096,32768,max`): the prompt lengths that C and X measure, short, medium,
  long and the longest that runs (262144, else 131072, else 65536). Prompts over 4K run once. `-Contexts 512,4096`
  is the short version (and `-Quick`'s default).
- **Going on after a stop**: each finished run is saved in `%USERPROFILE%\.inferzero\gpu-sweep` (one folder per
  model, device and build of runz) and comes back as it was when the sweep runs again. The folder is removed when the
  sweep ends; `-Fresh` starts again.
- **Warm-ups**: every new set of switches first runs a 512-token prompt that is not timed (new kernels build
  there). Inside xw_peak, every timing follows an untimed launch.
- **Other programs**: the sweep waits up to 30 minutes for any runz / serverz / xw_peak already running.

**Phase A** (2026-12-05; the Qwen models: the attention of long prompts and of generation at that depth):

```powershell
.\bench\gpu_sweep.ps1 -Model C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf -MoeModel C:\hf\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -Phases A
```

1. A short run with `ARC_GEMM_PLAN=1` reads the model's attention plan: its q heads a kv head, the prompt's route
   (`attn_q8`, `attn_fx` or `attn_fa`) and values, the decode split's values.
2. From it, the candidate `ARC_ATTN_PLAN` values, only those the kernels take:
   - `attn_q8` (DP4a GPUs, Alchemist, the 140T): `hs`, `tpw`, and `attn_ps` (`ps,pns=,phg=,ptt=,ptpw=`);
   - `attn_fx` (16-lane XMX): `nt` / `nh`, `pfd`, `pf`, `grf`, `qre`, `attn_ps`, and the routes `q8x` / `q8`;
   - `attn_fa` (Qwen4 / Flash Next's precise mode): `gq`;
   - the decode split, everywhere but the precise mode: `dsg`, `dsmax`, `dgrf`, `kw8`, `ds`, `dslen`.
   `-AttnAll` takes the whole grid; `-AttnPlans "hs=2;ps,pns=2,phg=3,ptt=2,ptpw=16"` a list of your own (plans
   separated by `;`).
3. Each candidate at each context (`-AttnContexts`, default `4096,16384,32768`) in one run, `runz --bench-pp N --n
   256 --prof` with two prompt passes: the first one's tok/s, the second (profiled) one's attention kernels in ms,
   then 256 tokens generated at that depth (tg256). The plan goes through the environment whole, with its commas.
4. The logits: the same prompt's ids through `--tokens-file`, `--n 8 --dump-logits`. That is the prompt's last
   position and 8 tokens generated at that depth (where the decode split's keys act), hashed. "same": the candidate
   may win on speed alone. "differs": it needs a KL check first (`attn_fx` against `attn_q8` changes the numbers by
   design).
5. A model whose precise mode runs `attn_fa` (Qwen4, Flash Next) is swept again in its fast mode
   (`ARC_FN_PRECISE=0`).
6. The tables per context, the defaults first and last (drift), then the best plan for the prompt and for tg256, and
   the faster plans that need a KL check. `-AttnAbba` runs each candidate as defaults, it, it, defaults, for noisy GPUs
   (iGPUs).

It prints the expected time once the defaults are measured: each candidate costs about two runs of the defaults.

**The attention kit (`-Phases A -AttnKit`, sh `--phases A --attn-kit`).** A short list per GPU kind instead of the
grid, measured where the attention's share of the prompt is large. Run it with the dense model, the MoE model or both:

```powershell
powershell -ExecutionPolicy Bypass -File bench\gpu_sweep.ps1 -Model <Qwen3.8 27B> -MoeModel <35B-A3B or Qwen4> -Phases A -AttnKit
```

```bash
bash bench/gpu_sweep.sh --model <Qwen3.8 27B> --moe-model <35B-A3B or Qwen4> --phases A --attn-kit
```

The GPU kind comes from runz's start line (its PCI id, read by the rules of `zero/gemm/kind.h`). The candidates:

| GPU kind | the prompt's route | candidates |
|---|---|---|
| B-series (B580, B60, B70), Lunar Lake (140V), Panther Lake (B390) | `attn_fx` | `pfd=2`, `pfd=3`, `qre=1`, `grf=128`, `pf=0`, `nt=32,nh=1`, `nt=8,nh=4` (8 q heads a kv head), `q8x` (other logits by design: a KL check first) |
| Alchemist (A770, A750) | `attn_q8` | `k4=1` (4 q heads a sub-group or more), `hs` (each divisor), `tpw=8`, the two `attn_ps` forms of 512 work-items with the most rows a sub-group |
| Data Center GPU Max | `attn_fx` | `grf=256`, `pfd=2`, `pfd=3`, `qre=1`, `nt=32,nh=1` |
| any of the above, Qwen4's precise mode | `attn_fa` | the `gq` values dividing 8 but the default (default 4: 1, 2, 8; default 2: 1, 4; a B-series card on Linux, default 8: 1, 2, 4) |
| any of the above, Qwen4's fast mode | `attn_q8` | `k4=1` (4 q heads a sub-group or more), `hs`, `tpw` |
| Arrow Lake (the 140T) | `attn_q8` | `k4=1`; the shares and the GDN epi |
| Meteor Lake | | none: the shares and the GDN epi only (`k4` is its default) |

`k4=1`: `attn_q8` on DP4a reads K's tile from SLM as one uint4 a lane (16 reads a tile instead of 64), the same sums in
the same order, so the logits must not change. Only with 4 q heads a sub-group or more (with 3, the 27B's, the form
spilled 416 bytes on the laptop). On by default for Meteor Lake since 2026-12-06 (the 35B at 32K:
attention 15.6 -> 14.9 s); the SLM's banks differ by family, so each kind measures it before it becomes its default.

`gq=8` on the B-series, Linux only (since 2026-12-07): `attn_fa` (Qwen4 / Flash Next's precise mode, the prompt
and one-token steps) takes 8 q heads a sub-group instead of 4, the same logits. Linux owners at 32K: a B580 +3.4 % twice
(attention -22 %), two B60s +6.7 % and +7.4 %, a B70 attention -14 / -17 %. Windows keeps 4: on a Windows B580 the
attention took 34 % longer at `gq=8`. The two OSes' drivers build the kernel differently. Windows changes only
when a Windows card measures it faster. `ARC_ATTN_PLAN=gq=4` gives a Linux card the old value. Since 2026-12-08
the kernel at 8 q heads runs its key and value loops one row at a time (`u1`): with two rows it spilled 169-198
scratch messages a thread (ocloc 26.40, bmg-g21 / bmg-g31 / lnl-m / ptl-h), with one none, the same logits. The gains
above were measured with the spills; `ARC_ATTN_PLAN=u1=0` gives the spilling form for an A B B A.

A value equal to the default is left out, and so are the decode split's keys.

The steps:
1. Each candidate's logits once at 4K (the prompt's last position and 8 tokens, hashed).
2. At 16K, each candidate as defaults, it, it, defaults (the prompt only: `--bench-pp 16384 --n 16 --prof`, two
   passes, the first timed). It "wins" when both pairs' gains beat the drift between the two default runs, and at
   least 0.5 %.
3. At 32K the same, only for the winners.
4. Per model, the attention kernels' share of the profiled prompt pass at 16K and 32K, from the defaults' runs (two
   default runs where no candidate runs there).
5. Per DeltaNet model, `ARC_GDN_CONV_EPI=1` as defaults, it, it, defaults: tg128 after a 4K prompt, and its 4K logits,
  which must be the same. It runs in the fast mode for Qwen4: the precise mode keeps the separate `gdn_conv`. Then
   `ARC_GDN_NORM_EPI=1` the same way.
6. The decode part, on Qwen4 / Flash Next's precise mode (`attn_fa` at one token a step). Its candidates:
   - `fz=1`, `2`, `4`, `8`, `16` but the default: how many sub-groups a work-group holds, over the (head group, split)
     pairs. The default is 16 (the old fixed size; 1 on Xe-LPG, the 125H, and on Alchemist since 2026-12-11), set per
     GPU kind in `zero/gemm/kind_defaults.h`. The default is for passes of 1-8 rows: a prompt chunk stays at 16 unless
     `fz` is set by hand (2026-12-13). The logits must stay the same: each sub-group does the same work in any group.
   - `fcomb` / `fgate` once the build has them: each flipped, then both.

   Each candidate's 4K logits, then tg128 after a 512 and a 4K prompt, as defaults, it, it, defaults, with `--prof-gen`
   for the attention kernels' ms (`attention`, `attn_combine`, `attn_gate_quant`). 32K only for those whose both 4K
   pairs beat the drift. Each row also prints the candidate's decode plan line (`T 1 -> attn_fa`), so a key the
   build left out shows. `-AttnDec` (sh `--attn-dec`) runs this part alone, on `-MoeModel`'s precise mode:

   ```powershell
   powershell -ExecutionPolicy Bypass -File bench\gpu_sweep.ps1 -MoeModel <Qwen4 or Flash Next> -Phases A -AttnDec
   ```

   ```bash
   bash bench/gpu_sweep.sh --moe-model <Qwen4 or Flash Next> --phases A --attn-dec
   ```
7. The MoE layer's one-token part (`docs/plan-b60-generation.md` step 2), on `-MoeModel` in each of its modes (Qwen4 /
   Flash Next: the precise mode and `ARC_FN_PRECISE=0`). Its candidates are the keys of `ARC_MOE_PLAN`
   (`zero/gemm/moe_plan.h`), each flipped from the GPU kind's default, then all of them flipped together where there
   are several. Today one key:
   - `qin`: one token's `moe_down_q` quantizes the slot's f32 input itself (moe_quant's steps, both planes in the
     precise mode), so the `moe_quant` launch goes: one launch fewer a MoE layer, bit for bit.

   Each candidate's 4K logits (they must be the same), then tg128 after a 512 and a 4K prompt (`-Quick`: 512 only), as
   defaults, it, it, defaults, with `--prof-gen` and `ARC_LAUNCH_STATS=1`: tok/s, the MoE kernels' ms and the launches a
   token. Each row prints the candidate's `MoE plan:` lines; a key asked for that a layer form does not take says so
   there (e.g. `qin 1 (not on padded expert rows)`). `-MoeDec` (sh `--moe-dec`) runs this part alone, or with
   `-AttnDec`:

   ```powershell
   powershell -ExecutionPolicy Bypass -File bench\gpu_sweep.ps1 -MoeModel <a MoE model> -Phases A -MoeDec
   ```

   ```bash
   bash bench/gpu_sweep.sh --moe-model <a MoE model> --phases A --moe-dec
   ```

Every run has `--must-fit`. A context that does not fit the GPU is skipped with a line, and the kit goes on. It prints
the expected time once the models are probed, and goes on where it stopped when run again. The estimate comes from
the probe's own numbers: the load, the 512-token prompt's speed, and the generation speed.

On the laptop (Meteor Lake, 2026-12-05), the 27B and the 35B-A3B took 50 minutes:

| model | attention's share of the prompt at 16K | at 32K | `ARC_GDN_CONV_EPI=1`, tg128 after 4K |
|---|---|---|---|
| Qwen3.8 27B | 7.5 % (9.7 of 130 s) | 13.8 % (39.4 of 286 s) | -2.3 % (drift 2.5 %), same logits |
| Qwen3.6 35B-A3B | 16.1 % (3.8 of 23.8 s) | 27.1 % (15.6 of 57.7 s) | -2.5 % (drift 2.4 %), same logits |

**Measured on Xe-LPG, 2026-12-05: the defaults kept** (the laptop, Core Ultra 5 125H).

How it was measured:
- the attention plan's prompt keys only, the prompt only (`--bench-pp 16384 --n 16 --prof`, two passes);
- each candidate as defaults, it, it, defaults (pair 1 = A1 / B1, pair 2 = B2 / A2), the drift being the two default
  runs' difference;
- the attention's time from the profile's `attention` row;
- the logits hashed at 4K: every candidate that ran gave the same logits as the defaults.

`tpw=32` (1,024 work-items) was left out by the driver's limit on both models; the plan now leaves it out itself.

The 27B (6 q heads a kv head; `attn_q8` hs 3, tpw 16). Attention is 7.5-7.8 % of a 16K prompt (9.6-9.9 s of 127 s)
and 1.9 % of a 4K one. The 4K pairs were noise (one form read +4.1 % with slower attention), so only 16K counts:

| candidate | pair 1 | pair 2 | drift | attention (s) |
|---|---|---|---|---|
| `tpw=8` | -1.6 % | -2.7 % | 1.0 % | 9.6 -> 11.1 |
| `ps,pns=2,phg=3,ptt=2,ptpw=16` | -4.1 % | -5.6 % | 0.9 % | 9.7 -> 15.8 |
| `ps,pns=2,phg=6,ptt=1,ptpw=16` | -3.8 % | -5.1 % | 0.7 % | 9.8 -> 15.3 |

At 4K, `hs=6` and the two `ps,pns=4` forms were 2.1-3.2 % slower and did not go on to 16K.

The 35B-A3B (8 q heads a kv head; `attn_q8` hs 4, tpw 16). Attention is 18.3-18.5 % of a 16K prompt (3.8 s of
20.7 s):

| candidate | pair 1 | pair 2 | drift | attention (s) |
|---|---|---|---|---|
| `hs=1` | -25.3 % | -26.3 % | 1.0 % | 3.8 -> 11.1 |
| `hs=2` | -3.1 % | -4.9 % | 2.3 % | 3.8 -> 5.0 |
| `hs=8` | -35.1 % | -34.3 % | 0.0 % | 3.8 -> 14.8 |
| `tpw=8` | -0.3 % | -0.8 % | 0.2 % | 3.8 -> 3.9 |
| `ps,pns=2,phg=1,ptt=4,ptpw=8` | -11.5 % | -11.8 % | 0.2 % | 3.8 -> 6.6 |
| `ps,pns=2,phg=2,ptt=2,ptpw=8` | -11.0 % | -11.6 % | 0.3 % | 3.8 -> 6.5 |
| `ps,pns=2,phg=2,ptt=4,ptpw=16` | -20.2 % | -20.2 % | 0.1 % | 3.8 -> 9.0 |
| `ps,pns=2,phg=4,ptt=1,ptpw=8` | -17.0 % | -17.1 % | 0.1 % | 3.8 -> 8.1 |
| `ps,pns=2,phg=4,ptt=2,ptpw=16` | -16.8 % | -16.7 % | 0.2 % | 3.8 -> 8.0 |
| `ps,pns=2,phg=8,ptt=1,ptpw=16` | -15.7 % | -15.6 % | 0.0 % | 3.8 -> 7.6 |
| `ps,pns=4,phg=2,ptt=4,ptpw=8` | -25.0 % | -25.1 % | 0.0 % | 3.8 -> 10.7 |
| `ps,pns=4,phg=4,ptt=2,ptpw=8` | -22.4 % | -22.7 % | 0.1 % | 3.8 -> 9.8 |
| `ps,pns=4,phg=8,ptt=1,ptpw=8` | -21.3 % | -21.7 % | 0.1 % | 3.8 -> 9.4 |

No candidate beat the drift, so there was no 32K or 64K run. A faster attention on Xe-LPG needs a new kernel form,
not these values.

**The generation's attention at depth, on the laptop (2026-12-06, main 28693463).** `--bench-pp N --n 64
--prof-gen`, the share of the profiled generation's GPU time, the speed against the laptop's measured 73-74 GB/s:

| model (its decode kernel) | depth | attention | its speed | `attn_combine` | step |
|---|---|---|---|---|---|
| Qwen3.6 35B-A3B (`attn_dsplit`, 8 q heads a kv head) | 16K | 5.6 % | 64.7 GB/s, 87 % | 0.6 % | 48.2 ms |
| | 32K | 9.5 % | 72.1 GB/s, 98 % | 1.0 % | 51.8 ms |
| Qwen3.8 27B (`attn_decode` a row at a time, 6 q heads) | 16K | 5.2 % | 55.0 GB/s, 75 % | 0.3 % | 199.9 ms |
| | 32K | 8.3 % | 61.5 GB/s, 83 % | 0.6 % | 223.0 ms |

At 32K the 35B's decode attention already reads at the GPU's bandwidth and the 27B's has about 17 % room (~1.4 % of
a token), so a 32-lane form of the decode kernels (for Xe3's iGPUs) waits for a B390's profile at depth: a later
kit carries a `--prof-gen` at 32K. (The 32-lane form of the prompt's `attn_q8`, branch `phase2/attn-s32`, is kept
as a record and not merged: the B390's prompt attention is `attn_fx` on XMX, the 32-lane DP4a loop was even with
the 16-lane one per key in ocloc 26.40's count, and it spilled on 32-byte-register GPUs.)

**Phase X** (A-series and the Arc 140T: 8-lane XMX; other GPUs skip it):

1. `bin\xw_peak.exe --all` builds every form of the prompt GEMM `gemm_xw8` with both operands packed, about 600:
   - without local memory: TM 16 / 32 / 64 x NC 1 / 2 / 4 x WGX 1 / 2 / 4 x DB 0 / 1 / 2 x EPI2 0 / 1;
   - with local memory: TM x NC x 2 / 4 / 8 sub-groups each way x 1 / 2 / 4 chunks a stage x EPI2, where it fits
     in 64 KB.
2. Stage 0 drops the forms that spill registers or do not build. Stage 1 times every survivor quickly on the 27B's
   GEMM shapes (gate, up + SwiGLU, down, qkv, z, ssm_out) at each chunk size of the contexts (512 and 4096).
3. Stage 2 times the best 10 again and checks each one bit for bit against the plain kernel. Stage 3 tries the best 3
   with `ARC_GEMM_RG` 1 / 2 / 8 and, without local memory, the prefetch.
4. Each winner is written as the engine's switches, for example `ARC_GEMM_XW_BIG=1 ARC_GEMM_XW_SLM_TILE=32x64
   ARC_GEMM_XW_SLM_WG=2,4 ARC_GEMM_XW_SLM_CPS=1 ARC_GEMM_RG=4`.
5. The model then runs with each winner at every context, the defaults first and last (drift). Each winner's logits
   are compared with the defaults'. The last lines give the best per context, with the same logits.

`-XwArgs "..."` passes more options to xw_peak (`bin\xw_peak.exe --help`): `--family slm` (only local memory), `--tm
32`, `--top 20`, or `--limit 40` for a quick look. xw_peak alone:

```powershell
.\bin\xw_peak.exe --all --ms 512,4096 --env-out winners.txt
```

**The engine's switches for the forms** (all opt-in, unset nothing changes):

- `ARC_GEMM_XW_SLM_TILE=TMxCOLS` takes any of 16 / 32 / 64 each.
- A shape that needs more than 64 KB of local memory is refused with a log line, and the default tile is used.
- `ARC_GEMM_XW_DB=1` turns the double buffer on for every tile, as xw_peak measures it (before: only 32-token tiles).

Checked on the laptop with the A770 preset emulated: 16x32 4x4, 32x64 2x4, 16x16 4x4 with 2 chunks a stage and the
default, each byte-identical to the default logits (1,024 tokens).

**Time** (estimates, not measured on a card yet): xw_peak --all is mostly its ~600 kernel builds, likely under an
hour the first time. Phase X in the model adds ~1-2 hours with 32K and the max context.

## 17. Each kernel's forms at its real launch: `runz --kernel-kit` (2026-12-19)

**Since 2026-12-20, integrated GPUs only:** on discrete cards it hung the GPU (B-series, #123) and refuses there until
the fix is checked on a card. The cause: the prompt's W8 tile was offered with 2 column groups for every product, also
where the product's 16-column groups are odd in number (N 272), which the kernel does not allow: its last work-groups
read and wrote past the buffers. Now only the forms the kernel's rule allows, each named on stderr before its launch.
`ARC_KIT_DISCRETE=1` runs it on a card anyway, for that check.

```powershell
bin\runz.exe MODEL.gguf --text-file docs\architecture.md --kernel-kit
```

One prompt chunk (up to 4,096 tokens) and one generated token of the real model on real text (a MoE model's experts
route as in use). At the first launch of each kind (a kernel build, its grid and its group), before the engine's own
launch, the buffers it may write are copied aside; the engine's build then runs 5 times from that copy, and so does
each other form this GPU kind builds: the other register file (not 256 on Xe-LP), the 8-lane
expert tile's split DPAS on discrete 8-lane cards, the 16-lane expert tile's `TILE_AHEAD` on its form a, and for a
prompt chunk's W8 GEMM (`gemm_qkv`, `hc_down`, ...) DP4a and 8-lane XMX at 16 / 32 tokens a sub-group and 1 / 2 column
groups, each with its own grid. The copy is put back before every run and at the end, so the engine's launch goes on
as if nothing ran (the logits stay the same bit for bit). Attention kernels are timed without other forms for now.

One line a kind: its launches x its median time = its time a pass and share; each form's time, against the default,
and its output against the default's, every written buffer: "same bits" (the fastest marked) or "needs KL" with the
share of words that differ. Then the pass's total, the total with each kind's fastest same-bits form, and the fold
candidates (a launch that takes what the one before wrote: the pair, how often, the bytes passed). A written buffer
over 512 MiB is not replayed (said so); a replay that does not finish within `ARC_GPU_WAIT_S` ends the kit with a line
naming the form: report it, do not run it again. One GPU only. The laptop's 125H, Qwen4 fast: 63 kinds a chunk, the
fastest same-bits forms -6.4 % of a 4K chunk; Inkling 2 -1.5 %.

### A model too large for the card: `runz --first-layers N` (2026-12-31)

- It loads the real file's first N layers, then the final norm and the head: the same weights, kernels and routing in
  those layers, and with few enough of them every expert on the GPU, so no copy hides a kernel's time.
- With `--bench-pp` the steps take the text's own next tokens. The model's own answer means nothing here, and it would
  change which experts are used. Give a text longer than the prompt by `--n` tokens (twice that with `--prof-gen`).
- N: the expert slots the full model prints, divided by the experts a layer has. Check for 0 misses in the output.
- Never a speed to publish, and a form that wins here is timed on the whole model too, where a miss changes which
  kernels run. One GPU, no drafter, not DeepSeek-V4.1 or Inkling 2. `serverz` does not have it.

## 18. Switches for tests, debugging and tuning (not user options)

These are read by the engine but are not in the options catalog (`scripts/options.tsv`, [options.md](options.md)).
Each is off or at its default unless set. The audit of 2026-11-23 found them documented only in before-after, or
nowhere.

A new opt-in that puts another kernel in a kernel's place gets a profile row of its own name and a start-up line
saying it is on (2026-11-23: `ARC_GDN_SPLIT`'s kernel was profiled as `gdn_recur` and said nothing at start-up, so a
user's log could not show whether it ran).

| Switch | What it does |
|---|---|
| `ARC_COPY_DRAFT=1` | copy drafting without `--copy-draft`: drafts copied from an earlier place in the context where the last tokens appear (`zero/engine_drafters.h`) |
| `ARC_COPY_NGRAM=n` / `ARC_COPY_MIN=m` | copy drafting's match length: the last n tokens (default 8) down to m (default 4) |
| `ARC_QSA_ALWAYS=1` | QSA's sparse attention even where every row sees all its blocks (a test of the sparse path) |
| `ARC_DBG_PLE=file` | Flash Next: the last row's key, value, streams and gated values written to a file, to compare with `tools/ref_forward REF_DBG_PLE` |
| `ARC_WDDM_BUDGET_TEST=A,B` | a test, an integrated GPU on Windows: the budget taken as A GiB before the expert cache is allocated and as B once it is filled, so the cache's give-back runs with RAM to spare |
| `ARC_TEST_DRIVER=x.y.z.w` | the driver-version warning checked as if the driver were that one (a test of the warning) |
| `ARC_HW_THREADS=N` | a developer-only setting on any GPU: `zrt::hw_threads()` reports N GPU threads (EUs x threads per EU), e.g. 1,024 for an A380 on an A750, to the defaults and launch grids that depend on it. It changes no EU, clock, memory or work the GPU runs, so its times are not another card's. Unset, or not a positive integer (a warning line): the GPU's own count. One line says the override |
| `ARC_DS_LM=n` | DeepSeek-V4.1: the layer-major segment's length (0: the default) |
| `ARC_HCF_NB=1/2/4` | Flash Next's f32 HC GEMM: output columns a work-item; bit-identical at any value |
| `ARC_XSPLIT_TAB=0/1/2` | MoE: the split-layer expert table's host wait (1, the default on every GPU since 2026-11-21; 2 only that wait; 0 as before) |
| `ARC_XFENCE=0` | MoE on discrete cards: the wait for experts copied while kernels run is a plain barrier, as before 2026-12-31. Default 1: a memory-ranges barrier over the slots written, one range a piece of the cache, which also drops their old bytes from the GPU's caches (`tests/test_copy_fence.cpp`, `tests/test_fence_room.cpp`) |
| `ARC_XLIST_SYNC=1` | MoE: the expert hit / miss lists, and the split layer's expert table (since 2026-12-03), written with a blocking write (a test) |
| `ARC_XCPU_KCOPY=1` | `ARC_XCPU`: the CPU's expert rows copied into the GPU's sum by a kernel reading host memory, not an appended copy (no cut a miss; opt-in until a B60 / B70 hashes it bit for bit against `=0`) |
| `ARC_GEMV_DEEP=2..16` | the one-token GEMV with D read windows in flight, in place of `ARC_GEMV_DB` / `_PF`; bit-identical |
| `ARC_GV_DEEP=2..16` | `gemv_v` of IQ3_XXS (a 27B's gate) reads D blocks ahead in a ring of registers; bit-identical |
| `ARC_GEMV_WIDE=1/2` | the one-token `gemv` of plain IQ3_S reads a row's two steps in three wide block reads, every row's at once (2: the next two steps' too), in place of `ARC_GEMV_DB` / `_PF`; bit-identical |
| `ARC_GV_SGNPOP=1` | the GEMVs' sign table computed, not read (IQ2_XXS / IQ2_XS / IQ3_XXS); bit-identical. On for Alchemist's dense models under Linux since 2026-12-25, with `ARC_GEMV_ROWS=2` (`gemv`'s rows a sub-group, one token): an A770's 27B 24.7 -> 25.3 tok/s; `=0` turns either off |
| `ARC_GV_WORDS=1` | plain IQ3_S's one-token `gemv` decodes its superblock from the window as 32-bit words, not bytes (16-lane GPUs only: B-series, Lunar / Panther Lake; 16c); bit-identical |
| `ARC_GV_SGNMASK=1` | `gemv_v` / `gemv_mt_v` of IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S, and `gemv` of plain IQ3_S, take their sign masks from a local table, not multiplies (every GPU; 10-35 % shorter loops, 16c); bit-identical |
| `ARC_MT_STACK=1` / `=0` | a 2-8 row pass's stacked rows (router with the shared gate / up, qkv / z / gates) in one `gemv_mt` launch; on by default on Alchemist (two A770s: +2.3-5.5 % with MTP on the 35B MoE models, #228) and the B-series since 2026-12-22 (two Pro B70s +2.6 % / +1 % with MTP on Qwen4, #122); bit-identical |
| `ARC_GDN_SPEC_FUSE=1` / `=0` | a verification pass's GDN gates fused, its conv history saved in the update (no copies back, fewer launches); on by default on Alchemist and the 140T since 2026-12-20 (A770s: generation with MTP +15-31 %, #223; a 140T +6.3 %, #127); bit-identical |
| `ARC_HC_UPN=0` / `ARC_HC_RINV=0` | Qwen4 / Flash Next's one-token mixers: turn off one of the two forms on by default since 2026-12-07 (every stream's row loaded before the reductions; the next mixer's 1 / rms computed in the combine). Bit-identical either way; measured together with a third form, removed since, faster on the laptop's Xe-LPG (+3.6 % tokens a second), a B580 (the mixers' time -23 %, #123) and a B390 (14.7 -> 20.3 tok/s, #126) |
| `ARC_HC_UP_RT=1` / `=2` | Qwen4 / Flash Next's verification passes (2-8 rows, MTP / DFlash2): hc_up1 in one token's forms, `=1` every stream's dots before the reductions (`-DHC_UPN`), `=2` also the shape as build constants (`-DHC_SHAPE`); bit for bit. Opt-in on every GPU kind (2026-12-18): the laptop's Core Ultra 5 125H 18-20 % slower in hc_up1 (its forms spill at 128 registers and run at 256), the B-series to measure | 0 (`gemm::GpuDefaults::hc_up_rt`) |
| `ARC_HC_FLAT=1` / `=0` | Qwen4 / Flash Next's one-token mixers (`hc_down1`, and `hc_up1` for one row) built with the model's shape as constants: every loop unrolled, each step's reads together; bit-identical. On by default with `ARC_HC_CFUSE`; `=0` turns it off and the fused combine with it, which needs it (since 2026-12-21; before, `=0` did nothing while `ARC_HC_CFUSE` was on, #128) |
| `ARC_HC_DOWN_WAVE=0` / `=1` | Qwen4 / Flash Next's one-token `hc_down1` without its last work-group a slice: the group's 16 rows (Qwen4: the 4 inject rows and padding) go one each to the first sub-group of the other 16 groups, 2,048 sub-groups a launch instead of 2,176, a Pro B70's 2,048 hardware threads; bit-identical. On by default on the B-series above 1,280 hardware threads since 2026-12-13 (a B70 +1.1 %, #122); opt-in elsewhere. Needs `ARC_HC_FLAT` / `ARC_HC_CFUSE` (the default) |
| `ARC_HC_DOWN_AHEAD=1` / `0` | Qwen4 / Flash Next's `hc_down1` (one token and a verification pass's rows, the fixed shape, Q8 / Q8S weights) with each sub-group's weights read into registers before the streams' norm and the slice's activations, instead of after their two barriers (`-DHC_WAHEAD`). Bit for bit. Off on every kind (2026-12-21): the laptop's 125H measured it 13 % slower (321 -> 363 ms with MTP, no spill); no spill on bmg-g21 either. For the B70 / B60: `--prof-gen`'s `hc_down1` line, 0 against 1, A B B A |
| `ARC_GEMV_PAIR64=1` / `0` | one-token `gemv` of Q4_K / Q5_K, 4 superblocks/step, 64 values/lane (`-DGEMV_PAIR64`, rows >= 1,024; Q5_K >= 4 rows/sg). Replaces kind's read-ahead; not `gemv_v`, `-DQ2F`, split-K; `gemv_gu` is left out where it runs. Not bit for bit with it off. Since 2026-12-27 2-8 rows (`gemv_mt`, `-DMT_PAIR64`: 1-2 rows/sg, 256 registers) take it wherever one token does, each row's bits as alone. Off on Alchemist and the 140T / 130T since 2026-12-27 (3-4 rows 4-5 % slower with it on an A770); it was the default there from 4 rows/sg between two releases (`gemm::GpuDefaults::gemv_pair64`, 2026-12-25, #125; A770 9B +2.8-3.0 %, Qwen4 fast +1.3-3.4 %, 27B +0.2 %, Gemma 4 E4B +0.3 %; not dense models under Linux, whose 2 rows/sg are faster; `=0` off, `=1` on), and the default at any rows/sg on Xe-LPG iGPUs since 2026-12-26 (a Core Ultra 5 245K: 9B +24 %, 4B +11 %; a 165U +11-16 % at `ARC_GEMV_ROWS=4`, #296); opt-in elsewhere |
| `ARC_MOE_TILE_TWO=1` | a two-pass model's prompt experts (Qwen4's precise modes): both passes, the activations and their residual, in one launch that reads the weights once (`-DTILE_TWO`, 256 registers); chunks through decode + GEMM on the lean XMX tile. Not bit for bit. Off on every kind (2026-12-24): a Pro B50 +7.4 % at 4K (#301), a B580 +4.6 %; the other kinds to measure |
| `ARC_MOE_COMBINE=1` / `0` | the sum of a token's experts (`moe_combine`): 128 registers and four values a work-item in prompt chunks, one read of a token's rows a sub-group. Bit for bit. Off on every kind (`gemm::GpuDefaults::moe_combine`, 2026-12-25): a Pro B60's `moe_combine` -20 %, generation +0.2-1.5 %, a Pro B50 -10 to -12 %, +0.6-1.0 % (#313); the other kinds to measure: `--bench-pp 4096 --n 128 --prof`, 0 against 1, A B B A |
| `ARC_W8_FAST=1` / `2` / `3` / `0` | the prompt GEMMs' W8 decode: `1` Q4_K / Q5_K / Q2_K with the scale header first and the rows staged in local memory (`-DW8_SL_RQ`), `2` no decode of an expert that no token of the chunk chose (`-DW8_TSTART`; in the one-scale decode too since 2026-12-27), `3` both. Bit for bit. `3` on the B-series and Alchemist since 2026-12-25 (`gemm::GpuDefaults::w8_fast`): a Pro B70 +2.6-4.5 % at 2K-4K in Qwen4's fast mode (#304), an A770 +1.2-3.4 % (#125), a B580 +1.5 % (#302); `0` elsewhere, the other kinds to measure: `--bench-pp`, 0 against 3, A B B A |
| `ARC_MTP_VOCAB_TIER=1` / `N` | with `ARC_MTP_VOCAB` (MTP on one GPU or `--split layer`): a slot whose text uses tokens outside ASCII and the reduced head drafts from the full head for 32 (`N`) rounds; two such tokens close together turn it on. The text is the same either way. Off by default (#281, 2026-12-24): two A770s +1.5 % to +59 % on Japanese, English the same |
| `ARC_HC_DEC=1` / `2` / `3` / `0` | Qwen4's one-token mixers and a verification pass's rows in faster forms: `1` `hc_down1` with a whole stream a work-group and 2 barriers instead of 6 (`-DHC_KS4`; replaces `ARC_HC_DOWN_WAVE` and `ARC_HC_DOWN_AHEAD` where taken), `2` `hc_up1` with its first weights read before the barrier and each weight read once for all rows (`-DHC_UP_OPT`), `3` both. Q8 / Q8S mixer weights (`2`: Q4_K rows too, one token, since 2026-12-27), 4 streams, a low rank of 256. Bit for bit. `3` on the B-series since 2026-12-25 (`gemm::GpuDefaults::hc_dec`; generation +0.6-3.5 % on a B70, B60, B50 and B580, #299, #302), `2` on Alchemist (an A770 +0.2-0.9 %, #125; `1` spills there and loses 2 %), `0` elsewhere; the other kinds to measure: `--prof-gen`, 0 against 3, A B B A |
| `ARC_HC_DOWN_XT4=1` / `0` | `hc_down1` (`HC_KS=8`: Q8_0, Q8S, BF16, F32) with 4-float SLM reads (`HC_XT4_IDX`) and a 2-barrier one-row RMS (`-DHC_XT4`, bit for bit, 0 spill on dg2-g10/arl-h/mtl/bmg-g21/bmg-g31, #295). Default on for Alchemist (measured) and Arc 140T / 130T (by architecture, not timed); off without XMX until timed on a 245K |
| `ARC_HC_CFUSE=0` | Qwen4 / Flash Next: turn off the form on by default since 2026-12-08, one row's combine after the attention block done inside the FFN mixer (one launch fewer a layer; implies `ARC_HC_FLAT`, which goes off with it unless `ARC_HC_FLAT=1`). Bit-identical either way; faster on a B60 (tg128 52.54 -> 53.21 tok/s, #121) and the laptop's Xe-LPG (+5 %) |
| `ARC_HC_LFUSE=0` | Qwen4 / Flash Next: turn off the form on by default since 2026-12-09, one row's combine after the FFN block done inside the next layer's attention mixer (the same `-DHC_CMB` kernels; one launch fewer a layer, 852 -> 814 a token for Qwen4; not the last layer, nor the one before the PLE layer). Bit-identical either way; the laptop's Xe-LPG +6 % tok/s (A B B A). The other kinds' owners to measure (`--prof-gen` A B B A), their numbers decide its default per kind . Since 2026-12-24 also in prompts of several chunks: a chunk's FFN combine inside its next layer's `hc_cnorm`, its rows kept in residual buffers idle during the prompt (no VRAM; `HcChunks`, `zero/engine_flashnext.h`); `ARC_HC_LFUSE=1` only outside those|
| `ARC_LAST_STOP=0` | every model but Inkling 2: turn off the stop of the last layer in prompt chunks that more of the prompt follows. By default that layer ends there once its K / V, recurrent states and QSA rows are written, as nothing reads its output (no attention, FFN or experts; `TailStop`, `zero/engine.h`). Off by itself with a drafter and where every position's logits are read. To compare: the results are meant to be the same bit for bit |
| `ARC_GPU_MEM_GB=N` | the fit checks (`--ctx auto`, the `--ctx` check, the expert cache's share) count at most N GiB, as on a smaller card. On an integrated GPU they count at most the RAM less max(4 GiB, 1/8 of it) in any case (since 2026-12-04, #127). On Linux they also count at most the RAM available at load less max(2 GiB, 1/16 of the RAM), read once per load, in steps of 0.5 GiB (`src/igpu_share.h`). A line at load says so when either binds. N lowers that further, never raises it |
| `ARC_WDDM_BUDGET=0` | a discrete card on Windows: the fit checks and the automatic expert cache count the card's memory, as before 2026-12-07, not what Windows lets the process keep on it. By default (a model on one GPU; the budget of the GPU's own adapter, matched by its LUID, or of the only Intel card when the driver gives no LUID) they count at most the WDDM budget, read once at load, and the automatic expert cache at most the budget less what the process keeps on the card just before the cache is allocated (#125: a card that drives the displays had its output head placed in system memory). The `memory limit` line shows the budget. An integrated GPU on Windows (since 2026-12-27): the automatic expert cache is held to the budget too, read before the cache is allocated and again once it is filled; the GPU share itself and a cache size given by hand are not |
| `ARC_SYSMAN_VRAM=0` | a discrete card on Linux: use the card's reported memory instead of capping plans to Sysman's cross-process free VRAM. The escape hatch is for a driver that reports an incorrect free-memory number |
| `ARC_IGPU_RAM_CHECK=0` | an integrated GPU on Linux: the expert cache is sized as planned at load, without the check against the RAM available when it is allocated. By default (since 2026-12-07, #127) the cache takes at most the RAM available then, less max(4 GiB, 1/8 of the RAM) kept for the system, less what is still to come beside it and the part of the model's buffers the RAM has not given yet. This applies however the cache is sized (`--expert-cache-gb`, `--expert-cache-pct`, `ARC_XCACHE_GB`, automatic). A line says when it shrinks the cache, and a load where not even one layer's experts fit stops with the figures. Independently, the GPU's share counts at most the RAM available at load less the same floor (max(2 GiB, 1/16) before), and `ARC_GPU_MEM_GB` can only lower it. Windows is unchanged |
| `ARC_LOG_ROLL_KB=n` | the server log's roll within a run at n KB instead of 256 MB (a test, [logging.md](logging.md)) |
| `ARC_TIGHT_SMALL=0` | a small spill to RAM kept as weights in RAM, not traded for 512-token chunks (the tight plan, 2026-11-23) |
| `ARC_HOST_CPU_THREADS=N` | the threads of the CPU's matrix loop for weights in host memory (unset: the CPU's physical cores since 2026-11-23; 0: OpenMP's default) |
| `ARC_HOST_CPU_NATIVE=1` | the CPU's IQ3_S matrices in host memory kept as the file's own blocks and decoded in its dot loop (0.43 bytes a weight), not an int8 copy (1.125); KL-checked; other types keep the copy |
| `ARC_GEMM_XW_DPASW=0` / `1` | the big tile's (8 lanes, DG2) DPAS as the split form over fused EU pairs (`dpasw`, cl_intel_subgroup_split_matrix_multiply_accumulate): sub-groups 2k / 2k + 1 (the same tokens, other columns) each read half of the token operand, so A's local reads halve (26.40, dg2-g10: 24 local reads for 32 DPAS against 32, no spill, the same instructions). **On by default on discrete 8-lane cards (Alchemist) since 2026-11-23** (skipzx-lab's A770, the 27B 4K: +3.6 %, #45); 0 turns it off. Bit for bit, checked at start (the pairing is the driver's); a check that fails drops only it |
| `ARC_GEMM_XW_LSC=N` | the big tile's loads built with the compiler's load cache policy N (1-7, `-igc_opts 'LscLoadCacheControlOverride=N'`), A and B alike; bit for bit |
| `ARC_ATTN_DEC_KW8=1` | the one-token attention (attn_decode) reads a 16-key tile's K in 8-word block reads, not 1-word ones (the Qwen shapes with one scale a row); bit for bit |
| `ARC_XPLACE=0` / `2` / `3` | the placement check (discrete cards, 2026-11-23, #45 / #93): each 1 GiB piece of the expert cache read once after the fill, and the 256 largest of the model's own buffers of 16 MB or more (weights, KV, DeltaNet state); one under 64 GB/s is reported as in system memory, with a smaller `--expert-cache-gb` or a shorter `--ctx`; since 2026-12-28 (#283) the cache is read before the fill too, and where its size was automatic such pieces are given back at load, each GPU of a split for itself, with a line that names the smaller size; 0 skips it all, 2 prints every piece's rate (also on an iGPU, tests: the laptop's 35B 67-77 GB/s a piece) and each buffer's with where it was made (`engine_alloc.h:164`, the MoE W8 area), 3 also runs both checks again after `--bench-pp`'s prompt runs (since 2026-12-04, #123: a buffer moved to system memory after the load shows only then) and at the end of every `runz` run, after the generation (since 2026-12-16, #125), each time with Windows' memory budget and use beside what they were after the load |
| `ARC_GPU_WAIT_S=s` / `ARC_WAIT_STATS=1` / `ARC_GPU_FAULT_TEST=hang\|lost\|stuck\|noroom` / `ARC_IGNORE_HANG=1` | the GPU failsafe's wait limit, longest-wait report, fault test and marker override ([gpu-failsafe.md](gpu-failsafe.md)) |

## 19. How the speed developed

Milestones only. Every change with its numbers: [before-after.md](before-after.md); today's speed per model and card: its
["Where it stands"](before-after.md#where-it-stands) and the results page.

| When (2026) | What changed most |
|---|---|
| before 10 October | the first engine, on OpenCL: int8 DP4a prompt GEMMs, int8 attention and KV cache; the 27B's 11K prompt 116 -> 89 s on the laptop |
| 14-16 October | Level Zero in place of OpenCL, MoE experts streamed from the SSD |
| 16-18 October | drafting (MTP and DFlash2; the 27B on code 4.9 -> 18.1 tok/s), experts read ahead of the layer that needs them |
| 19-24 October | several conversations at once, accuracy limits, image encoders on the GPU |
| 1-17 November | the first discrete cards: 128 registers, 2D loads, H8, wide XMX tiles, prefetch; a Pro B60's 27B 4K prompt 450 -> 1,522 tok/s |
| 18-30 November | Alchemist and the Arc 140T: recorded lists, local-memory tiles, split DPAS; weights and experts on the CPU |
| 1-11 December | the shared GEMM layer, Inkling 2, Qwen4's mixers and experts on every kind of GPU |
| 12-28 December | experts and attention on XMX everywhere, drafting on split models, the three modes |

The laptop's 1 October to 24 October tables, the comparison with llama.cpp of 10 October and the dated speed log were in
`docs/review.md` and `docs/speed-progress.md` until 2026-12-29 (git history).
