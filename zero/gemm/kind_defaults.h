// The shared GEMM layer's per-kind entries (Phase 2's second part, docs/design-qwen4.md section 2 item 1): what each
// GPU kind's dense GEMM and GEMV parameters are when no switch is set, and since item 3 its MoE experts' (the expert
// strategy, zero/gemm/strategies/expert.h). Before, each default was an expression of the
// GPU's traits in zero/gemm/switches.h (integrated or not, 8-lane sub-groups or not, a Max, the thread count); now the
// kind (zero/gemm/kind.h) names its entry, and the facts that still vary inside one kind are inputs:
//  - dpas: the driver offers DPAS (ClRt::xmx). The kind is the hardware; whether XMX is usable is a filter, not a kind;
//  - threads: the GPU's thread count (a Pro B60 / B65 1,280, a B70 2,048, both Xe2HPG);
//  - moe: a mixture-of-experts model (the one-token GEMV's reads ahead were measured apart for it).
// A switch set by hand still wins, as before (the engine's helpers read it first). A plain header without the runtime,
// so tests/test_gemm_params.cpp checks every kind against the expressions it replaces on any PC.
// The entries give today's values for the real hardware of each kind. Two cases where the traits and the kind differ
// change with it: ARC_NO_SG8=1 (a test switch: the 16-lane kernels on an 8-lane GPU) no longer gives an Alchemist card
// the B-series' GEMV rules and register file, and DG1 (Xe-LP, discrete, no DPAS) had none of them anyway.
#pragma once
#include "kind.h"

namespace gemm {

// A kind's attention defaults (the attention strategy, zero/gemm/attn_plan.h; moved from zero/gemm/switches.h,
// engine_setup.h and engine.h attn_decode_rows, 2026-12-05, today's values):
//  - fx, q8x: attn_fx and attn_q8 on XMX by default, on the kinds with 16-lane XMX (Lunar Lake, Panther Lake, the
//    B-series, a Max; an iGPU only where XMX passed its start-up checks). Before, the default was "a discrete card, or
//    an iGPU with 16-lane XMX"; the 8-lane kinds never took either (ARC_NO_SG8=1, a test switch, no longer gives an
//    Alchemist card these defaults: ARC_ATTN_PLAN=fx / q8x still does);
//  - fa_gq / fa_gq_nodpas: attn_fa's q heads a sub-group at most, with and without DPAS offered: 2 on Xe-LPG without
//    DPAS (Meteor Lake, Arrow Lake: at 4 the driver spilled Flash Next's precise forms 3.3-3.5 KB, 2026-12-02), else 4;
//    since 2026-12-08 2 on every kind with 32-byte registers, DPAS or not (the 140T, Alchemist) and 1 on Xe-LP (DG1):
//    ocloc 26.40 at 256 registers, plain / FA_QSA / FA_QSA_SPLIT, arl-h GQ 4 131 / 132 / 166 scratch messages, dg2-g10
//    125 / 128 / 161, GQ 2 0; dg1 GQ 2 71 / 78 / 124, GQ 1 0 (tof06's 140T, #127: 2,592 / 2,432 bytes at GQ 4)
//    fa_gq_linux: on Linux, where set (> 0), in place of fa_gq: 8 on the B-series (2026-12-07; Qwen4's precise mode at
//    32K, the logits unchanged: B580 +3.4 % twice, attention -22 %; B60s +6.7 / +7.4 %; B70 attention -14 / -17 %).
//    Windows keeps 4: a Windows B580 measured attention +34 % at gq 8 (docs/tuning.md)
//  - fx_sgs / fx_nh: attn_fx's sub-groups a work-group at most and its q heads a sub-group where they divide the GQA
//    ratio (32 x 2 heads: a B70's 27B 16K prompt, attention 707 ms against 965 at 4 x 6); fx_grf128: its default
//    register file (a Max since 2026-11-24, hibagus #48: the 262K prompt 428 -> 529 tok/s); fx_pfd: the L1 prefetch's
//    distance in spans; fx_qre: the query read again each span (off everywhere until a Windows B60 / B70 A B B A);
//  - ps_*: attn_ps's dim groups, q heads and tokens a sub-group, tokens a work-group, its start; pns 0: never;
//  - dec_sg / dec_smax: up to 8 rows' key split: the sub-groups it aims for and the longest split;
//  - ds_hpg / ds_len / ds_from: attn_dsplit from this many q heads a kv head (the 35B's 8: 64K 1.16 -> 0.94 ms a
//    layer), its keys a split, and below that from position ds_from on discrete cards of the kind (Alchemist 16,384:
//    skipzx-lab's A770 27B at 92K, attention 369.8 / 373.6 -> 307.9 ms, #45; DG1 kept it too, as before), -1 never
//  - q8_k4: attn_q8 on DP4a with K's SLM tile read as uint4 (the plan's k4, bit-identical; Qwen routes only, 4 q heads
//    a sub-group or more: with 3 the form spilled 416 bytes on the laptop): on for
//    Xe-LPG (Meteor Lake, the 35B at 32K: attention 15.6 -> 14.9 s, prompt +1.5 %, 2026-12-06), off elsewhere until a
//    card measures it (the SLM's banks differ by family)
//  - q8_buf2: the K4 form's tile in two SLM buffers in turns (-DDOUBLE_BUF, the plan's buf, bit for bit): one barrier
//    a tile, not two, for 16 KB of SLM a work-group, not 8 (256 dims): on for Xe-LPG since 2026-12-28 (Meteor Lake,
//    Qwen3.5 4B pp16384: attention 2,957 -> 2,844 ms), off elsewhere until a card measures it
//  - fa_vb: attn_fa reads a value row as two sub-group block reads and writes its output the same way (-DFA_VB, the
//    plan's vb, bit for bit; not in the QSA decode's key split): on for Xe-LPG (Meteor Lake, Qwen4 precise pp4096 A B B A:
//    attention 2,581 -> 1,889 ms, -27 %; 271.8 -> 287.2 tok/s, 2026-12-08) the 140T (with HC_W8 and MOE_Q2_GEMM below, #127)
//    and the B390 (#126, pp16384 +7 %); the B-series since 2026-12-09 (cbetti's B580, #123 comment 7522452694, release
//    .08.05, Linux, Qwen4 precise pp16384, vb 0 / 1 / 1 / 0: attention 4,859.86 / 3,555.52 / 3,550.08 / 4,856.00 ms,
//    -27 %), off elsewhere until a card measures it
struct KindAttn {
  bool fx, q8x;
  int fa_gq, fa_gq_nodpas;
  int fx_sgs, fx_nh;
  bool fx_grf128;
  int fx_pfd;
  bool fx_qre;
  int ps_pns, ps_phg, ps_ptt, ps_tpw, ps_from;
  int dec_sg, dec_smax;
  int ds_hpg, ds_len, ds_from;
  bool q8_k4;
  int fa_gq_linux = 0;
  bool fa_vb = false;
  // (attn_fa's sub-groups a work-group along its rows x splits, 1 / 2 / 4 / 8 / 16: the plan's fz, 2026-12-11. 16 on
  //  every kind until a card measures less (Xe-LPG and Alchemist 1, below): its sub-groups share nothing, so any
  //  value gives the same words)
  int fa_fz = 16;
  // (attn_fa's decode split combined inside attn_fa by its last split to finish, no attn_combine launch: the plan's
  //  fcomb, 2026-12-11. Off on every kind until a card measures it faster)
  bool fa_fcomb = false;
  // (attn_fa's output gated and quantized inside attn_fa, no attn_gate_quant launch: the plan's fgate, 2026-12-11.
  //  Off on every kind until a card measures it faster)
  bool fa_fgate = false;
  // (a prompt chunk, more than 8 rows, that ends past this many keys takes fa_fz too; 0: every chunk at 16. The plan's
  //  fa_fz_from, 2026-12-13)
  int fa_fz_from = 0;
  // (Inkling's ink_attn_pp: the q heads of a KV head in a sub-group, the plan's gq, 2026-12-14. 1 until a card measures
  //  more faster; Xe-LPG, Alchemist and the B-series 3, below)
  int ink_pp_gq = 1;
  // (Inkling's prompt attention with 16 keys a tile, ink_attn_pt, the plan's tile, 2026-12-15: 0 off, 1 on, 2 with V
  //  fetched ahead, 3 on 16-lane XMX (ink_attn_x). KL-checked, not bit for bit. 0 until a card measures it; Xe-LPG and
  //  Alchemist 1, the B-series 3)
  int ink_pp_tile = 0;
  // (the fast mode's sparse prompt attention through attn_fxq, the plan's qfx, 2026-12-16, KL-checked, not bit for bit:
  //  Qwen4 only, Flash Next's KL was not run. Off until a card of the kind has timed it; the B-series on, below)
  bool qfx = false;
  bool q8_buf2 = false;  // (above, beside q8_k4)
};
// (Alchemist, no 16-lane XMX: attn_q8 on DP4a, attn_dsplit from 16,384 (a discrete card), attn_fa at 1 sub-group a
//  work-group (fz 1) since 2026-12-11: hansong80's A770, #125, A B B A, Qwen4 35B precise tg128 +2.4 % after 512 and
//  +2.6 % after 4K (attention -30 %); bit for bit. Its prompt chunks past 8,192 keys too since 2026-12-13
//  (fa_fz_from): jinjnjn's A770 on Linux, #125, 8K flat, 16K +3.0 %, 32K +6.7 % (attention -17.6 %).
//  Inkling's prompt attention with 3 q heads a sub-group since 2026-12-15 (ink_pp_gq): skipzx-lab's A770, #125,
//  ink_attn 1,087 -> 878 ms in a 4K prompt, 9,640 -> 7,347 in a 16K one; bit for bit. And 16 keys a tile the same day
//  (ink_pp_tile, KL-checked): the same card, the prompt +11.1 % at 4K, +21.4 % at 16K. Tile 3 (ink_attn_x8, on
//  8-lane XMX) since 2026-12-22, by hand from 2026-12-18: skipzx-lab's A770, #125 c7852926991, A B B A with a warm-up,
//  Inkling 2 Mini UD-IQ4_XS, the warm 4K prompt 1,150.9 -> 1,209.2 tok/s (+5.1 %), 16K 1,000.0 -> 1,071.9 (+7.2 %),
//  generation +1.8 / +2.3 %; KL-checked, not bit for bit (the laptop, emulated as on 8 lanes: docs/before-after.md
//  2026-12-18))
inline constexpr KindAttn kAttnXeHPG{false, false, 2, 2, 32, 2, false, 1, false, 0, 0, 0,
                                     0, 0, 512, 256, 8, 256, 16384, false, 0, false, 1, false, false, 8192, 3, 3};
// (Xe-LP, an iGPU or DG1: Alchemist's values with attn_fa at 1 q head a sub-group and fz 16)
inline constexpr KindAttn kAttnXeLP{false, false, 1, 1, 32, 2, false, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, 16384, false};
// (Meteor Lake, the 125H: attn_fa at 1 sub-group a work-group (fz 1) since 2026-12-11, the laptop A B B A: Qwen4 35B
//  precise tg128 +2.7 % after 32K (attention -28 %), ~+2 % after 4K, ~0 after 512; bit for bit. Not the 140T.
//  Prompt chunks that end past 4,096 keys too since 2026-12-13: precise, attention at fz 16 / 1 in a 4K prompt 1.93 /
//  2.24 s, 8K 9.8 / 8.8, 16K 35.8 / 26.5, 32K 101 / 69.
//  Inkling's prompt attention with its 3 q heads a KV head in a sub-group since 2026-12-15 (ink_pp_gq): pp4096,
//  ink_attn 4,264 / 4,092 / 4,143 / 4,262 ms at 1 / 3 / 3 / 1; bit for bit. And 16 keys a tile the same day
//  (ink_pp_tile, KL-checked): pp4096 +10.8 %, ink_attn 4,123 -> 2,474 ms)
inline constexpr KindAttn kAttnXeLPG{false, false, 2, 2, 32, 2, false, 1, false, 0, 0, 0,
                                     0, 0, 512, 256, 8, 256, -1, true, 0, true, 1, false, false, 4096, 3, 1,
                                     false, true};
// (Arrow Lake H, the Arc 140T: Xe-LPG's values without k4, which no 140T has measured; vb since 2026-12-08, #127.
//  Since 2026-12-26, by architecture (kinds_xmx8 below): Inkling's prompt attention as on Alchemist, 3 q heads a
//  sub-group and tile 3 on 8-lane XMX. fz stays 16: a 140T measured attn_fa, today's kernel, slower at 1, 1,894 ->
//  2,253 ms, #127)
inline constexpr KindAttn kAttnXeLPGPlus{false, false, 2, 2, 32, 2, false, 1, false, 0, 0, 0,
                                         0, 0, 512, 256, 8, 256, -1, false, 0, true, 16, false, false, 0, 3, 3};
// (Xe3-LPG, the B390: the 16-lane XMX values with vb since 2026-12-08: gee456, #126, Qwen4 pp16384 A B B A on .11,
//  vb=0 409 / 390 -> vb=1 434 / 423 tok/s, about +7 %. Lunar Lake the same since 2026-12-26, and both, by architecture
//  (kinds_xmx16 below), the B-series' vb, Inkling's 3 q heads a sub-group and tile 3, and the fast mode's attn_fxq.
//  Not its 8 q heads a sub-group on Linux: a 140V measured gq 8 0.7 % slower than 4, #128)
inline constexpr KindAttn kAttnXmx16{true, true, 4, 4, 32, 2, false, 1, false, 0, 0, 0,
                                     0, 0, 512, 256, 8, 256, -1, false, 0, true, 16, false, false, 0, 3, 3, true};
// (the B-series: the iGPUs' 16-lane XMX values, attn_fa's 8 q heads a sub-group on Linux.
//  Inkling's prompt attention with 3 q heads a sub-group since 2026-12-15: skipzx-lab's Pro B60, #121, ink_attn
//  2,380 -> 1,296 ms in a 4K prompt, 18,563 -> 10,097 in a 16K one; bit for bit. And 16 keys a tile, V fetched
//  ahead, the same day (ink_pp_tile, KL-checked), the same card: tile 1 +19.7 % at 4K and +29.3 % at 16K; tile 2
//  against it -0.3 % and +1.0 %, taken for the long prompts. On XMX (tile 3) since 2026-12-18, KL-checked: Linux,
//  4K / 16K, a Pro B60 +25 / +46 % (#121), a B580 with 68 % of the experts cached +8 / +19 % (#123), against tile 2.
//  The fast mode's sparse attention through attn_fxq since 2026-12-16 (qfx): Qwen4's prompt at 4K / 16K +2.1 / +6.3 %
//  on a Pro B60 (#121), +2.5 / +5.3 % on a Pro B70 (#122))
inline constexpr KindAttn kAttnXe2HPG{true, true, 4, 4, 32, 2, false, 1, false, 0, 0, 0,
                                      0, 0, 512, 256, 8, 256, -1, false, 8, true, 16, false, false, 0, 3, 3, true};
inline constexpr KindAttn kAttnXeHPC{true, true, 4, 4, 32, 2, true, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, -1, false};

// The MoE expert tiles on XMX (gemm.cl -DMOE_TILES) that are faster at 128 registers on this kind though they spill
// there, so neither zero/gemm/layer.h xmx_fits128 nor the rebuild on spill (zero/clrt.h grf128_measured) puts them at
// 256. 2026-12-16, pp4096, ARC_MOE_GRF 128 against the default:
//  - QTYPE 8 (the per-32 types, Inkling 2 alone), gate / up and down: a Pro B70 on Windows, IQ4_NL, 1,290.5 -> 2,050.2
//    tok/s, gate / up 1,302 -> 539 ms, down 643.6 -> 239.5 ms, spilling 4,544 bytes a thread (#122). A Pro B60 on Linux
//    does not spill it, and its down took 293 ms at 256 and 305 ms at 128 (0.4 % of the prompt): 128 for both;
//  - QTYPE 100 (a scale per 16: IQ1_S, IQ2_S, IQ2_XS, ...), gate / up alone, every model: that B60, Inkling 2 GSQ-RCO
//    IQ3_S, 8 of whose 24 layers are of these types: 866 -> 763 ms, 1,316.8 -> 1,359.2 tok/s, spilling 896 / 1,152
//    bytes; a Pro B60, the 35B UD-IQ3_XXS, IQ2_S in all 40: 386.9 -> 291.7 ms, 3,133.5 -> 3,381.5 tok/s, spilling 896
//    (#121). No file timed had a down of this layout
inline bool moe_tiles_spill_ok(Kind k, int qtype, bool gu, bool inkling) {
  return k == Kind::Xe2HPG && ((qtype == 8 && inkling) || (qtype == 100 && gu));
}
// (the lean expert tile's register file, ARC_MOE_LEAN, 2026-12-18: 128 for the down projection and Inkling's up
//  pass (situ), 256 for the gate and a plain up, both layouts. A B580, Windows, `pp_kit moe` (CNBFTSDE, #123): gate
//  per 32 0.914 ms at 256 / 1.184 at 128, down per 32 1.217 / 1.181, gate per 16 1.204 / 1.241, up situ per 16 1.960 /
//  1.559, down per 16 1.551 / 1.271 (spilling 896 B a thread at 128 and still faster). Measured on that chip alone (the
//  B60's); the other kinds take the same rule until theirs is timed. ARC_MOE_GRF decides on any GPU.
//  Xe3-LPG (the B390) at 128 in every pass since 2026-12-20: n005's `pp_kit moe` (#126), form a + b ahead, 128 the
//  fastest same-bits line of every section, 256 slower)
inline bool moe_lean_grf128(Kind k, bool gu, bool situ) { return k == Kind::Xe3LPG || !gu || situ; }

// A kind's one-token MoE layer keys (zero/gemm/moe_plan.h, ARC_MOE_PLAN; plan-b60-generation step 2, 2026-12-11)
struct KindMoe {
  // (step 2a: moe_down_q quantizes the slots' h itself, both passes, no moe_quant launch; bit for bit)
  bool qin = false;
  // (step 2d: one token's GU_RL / DN_RL chosen by the GPU's thread count, gemm::wave_rl; bit for bit. Off on every
  //  kind until a kind's sweep, gpu_sweep -MoeDec, measures it faster)
  bool wave = false;
  // (the prompt's decoding expert tile, ARC_MOE_PLAN=slab=1: off on every kind until an owner's A B B A measures it
  //  faster. Its shape from pp_kit slab on a B580 (2026-12-22, 256 registers, the decoding tile against decode_w8 +
  //  the tile, the same bits): gate / up -12 / -13 % at 128 tokens an expert and -19 / -21 % at 256 with 16
  //  sub-groups, down -18 / -21 % at 128 with 4; +22 % (slower) at 64 tokens, hence the floor of 96)
  bool slab = false;
  int slab_gu = 16, slab_dn = 4, slab_min = 96;
  // (one token's expert routing in the router's launch, ARC_MOE_ROUTE_EPI, zero/gemm/strategies/gemv.h MRouteEpi; bit
  //  for bit)
  bool route = false;
};
// (Xe-LPG, the 125H: qin on in both modes since 2026-12-11, gpu_sweep -MoeDec on the laptop's Qwen4 35B-A3B: precise
//  tg +0.9 % / +1.4 % after 512 / 4K past its drift, the fast mode even; the MoE kernels 2-4 % shorter, 40 launches
//  fewer a token; bit for bit. Not the 140T (Xe-LPG+): its owner's -MoeDec first)
inline constexpr KindMoe kMoeXeLPG{true};
// (Alchemist: both on since 2026-12-24, an A770 LE under Linux's xe driver, 256 tokens, there and back, the same text:
//  the Qwen3.6 35B UD-IQ4_XS 68.7 -> 72.7 tok/s with the routing, 74.5 with qin too; Qwen4 UD-IQ4_XS precise 56.0 ->
//  57.9 -> 59.4)
// (the 140T / 130T too since 2026-12-26, by architecture; qin alone a 140T measured level, 18.60 against 18.53 tok/s,
//  #127)
inline constexpr KindMoe kMoeXeHPG{.qin = true, .route = true};

// (New fields go last: kind_entry's rows below are positional, and a field put in the middle shifts every value
//  after it in the rows that set it. A default for one or two kinds can go in defaults_for instead, by Kind)
struct KindEntry {
  Kind kind;
  bool discrete;  // a card (its own memory): the GEMV rules were measured on cards only
  bool lanes16;   // 16-lane sub-groups only, 64-byte registers: 128 registers hold the XMX GEMM (no spill), and the
                  // GEMV rules of the 16-lane cards apply
  int t1_by_type; // the one-token GEMV's rows by type, not by the thread count: 0 never, N at or below N threads
                  // unless ARC_GEMV_WAVE is set (the B60's die and the B65), -1 always (a Max: one row, ARC_GVROWS=1)
  // the W8 tile's defaults (gemm.cl / gemm_x8.cl): tokens a tile, 16-column groups a work-group, superblocks a split-K
  // piece, rows swept together, token tiles a work-group at most. The same on every kind today; the 140T preset's
  // forms (32 tokens, 2 column groups) are its own, where p140_take takes a GEMM
  int tile_tm, tile_cg, tile_split_sb, tile_rgroup, tile_wgy_max;
  // the experts' defaults (zero/gemm/strategies/expert.h; moved from engine_moe.h and zero/gemm/switches.h,
  // 2026-12-05): the per-tile kernels' rows a sub-group, gate / up and one token's down projection; moe_gemm's 16-column
  // groups a work-group; moe_gemm's tiles in 128 registers where DPAS is offered (else 256).
  //  - a Data Center GPU Max: 4 / 8 rows and CG 4, hibagus's one-stack Max 1550 sweeps (issue #48, 2026-11-20, main
  //    03c310a, the same logits as the defaults'): the 35B-A3B's generation ARC_MOE_GR_GU=4 + ARC_MOE_GR_DN=8 81.6 ->
  //    88.0 tok/s, its 4K prompt ARC_MOE_GRF=256 + ARC_MOE_CG=4 4,665 -> 5,138;
  //  - B-series, 128 registers since 2026-11-16: a Pro B70's 35B 8K prompt 5,377 / 5,338 -> 5,612 tok/s, +4.4-5.1 %
  //    (joshdev-de, issue #27, release 2026.11.16.12); the same source, another register file. iGPUs keep 256 (the 128
  //    build spilled there), Alchemist and the 140T too (32-byte registers), a Max 256 as measured above
  int moe_gr_gu, moe_gr_dn, moe_cg;
  bool moe_grf128;
  KindAttn attn;  // the attention's defaults (KindAttn above)
  // moe_rg for Q4_K / Q5_K experts too, with their mins (ARC_MOE_RG_KQ; zero/gemm/strategies/expert.h moe_rg_kq_on), the
  // default since 2026-12-08 on Xe-LPG (the laptop's 125H: Qwen4 precise pp4096 +23 %, A B B A) and Alchemist (an A770,
  // #125, 2026-12-07: 592.8 / 592.9 -> 771.7 / 763.4 tok/s, +29.5 %, one pair; an A B B A asked: if it disagrees, off
  // again); KL-checked, not bit for bit (docs/before-after.md 2026-12-08). Since 2026-12-08 also on the B-series (a B60,
  // #121, Linux, Qwen4 UD-IQ4_XS precise: 4K 805 tok/s with KQ, 841 + XMX, 912 + XMX + FOLD, 16K 706 / 733 / 786, A B B
  // A; a B580, #123: the experts' kernels at 4K 5,767 -> 2,964 ms) and Xe3-LPG (a B390, #126, Windows: 276 -> 460 tok/s,
  // +66 %, the experts 9,648 -> 3,696 ms, one order). Since 2026-12-09 also on Lunar Lake (Xe2-LPG; a1ex4's 140V, #128,
  // Windows, 2026.12.07.22, Qwen4 UD-IQ4_XS precise pp4096 --prof: 147.0 -> 279.0 tok/s (+90 %), the experts' kernels
  // 19,414 -> 5,792 ms; with HC_W8 below 304.2 (2.1x); runs in one order, measured on 2026-12-08 and missed then).
  // And on the 140T since 2026-12-09 (tof06, #127 comment 7523858697, release .08.14, Linux, Qwen4 UD-IQ4_XS precise
  // pp4096 A B B A: 203.4 / 202.8 -> 320.9 / 317.1 and 320.8 / 316.4 -> 204.3 / 204.4 tok/s, +57 %; moe_gateup 7,002 ->
  // 1,729 ms, moe_down 4,542 -> 2,050 ms). The owner's driver (26.05) printed a 224-byte spill in moe_rg -DQT=23; ocloc
  // 26.40 arl-h builds that form with -DXCACHE clean at 256 (the resident form without -DRG_IMUL: 30 scratch messages,
  // as before this change). The other kinds until their owners measure it
  bool moe_rg_kq = false;
  // moe_rg's tile slots a half-pass: 16 (whole) on every kind; 8 (decode_moe.cl -DRG_TH=8, ARC_MOE_RG_TH=8; bit for bit)
  // takes the tile in two halves, half the sums live, the weights decoded twice. On the 32-byte-register kinds the whole
  // tile's sums spill with ocloc 26.40 (256 registers, RG_TP 4: arl-h up to 28 scratch messages, dg2-g10 up to 92, mtl-h
  // up to 94; with halves 0 but mtl-h Q4_1, 10 -> 189), but the laptop's 125H, whose driver builds it without a spill,
  // took 205 / 215 -> 168 / 176 tok/s with halves (Qwen4 UD-IQ4_XS pp4096, A B B A, 2026-12-08): 8 here once a 140T
  // measures it faster (the A770 did not: GpuDefaults::moe_rg_whole). Not Xe-LP: tgllp spills with both forms
  int moe_rg_th = 16;
  // moe_rg on XMX (ARC_MOE_RG_XMX, expert_x.h; bit for bit, checked at each type's first use) and a
  // two-pass model's passes in one launch (ARC_MOE_RG_FOLD, zero/gemm/strategies/expert.h; bit for bit): on the B-series
  // since 2026-12-08 (the B60's numbers above: + XMX +4.5 % / +3.8 %, + FOLD a further +8.4 % / +7.2 % at 4K / 16K, both
  // IQ4_XS and Q4_K on XMX). The switch, 0 or 1, still wins. The default takes XMX only where moe_rg runs anyway (a
  // two-pass model's chunks, chunks under 1,152 tokens, down projections): moe_rg in place of decode + GEMM stays
  // ARC_MOE_RG_XMX=1's (a Pro B70's 35B was slower so, 2026-11-17). On Xe3-LPG too since 2026-12-16 (a B390, #126,
  // Windows, Qwen4 UD-IQ4_XS precise pp4096, five settings there and back: 514 -> 589 tok/s with XMX, 616 with the fold
  // too, +20 %). Off elsewhere until a card measures them
  bool moe_rg_xmx = false, moe_rg_fold = false;
  // the HC mixers as int8 GEMMs in two passes (ARC_HC_W8, zero/engine_flashnext.h; KL-checked: Qwen4 precise 0.0038
  // prose / 0.0017 code against f32): on the B-series and Xe3-LPG since 2026-12-08 (a B580, #123: the mixers' kernels at
  // 4K 900 -> 231 ms; a B390, #126: 276 -> 289 tok/s, one order). On Xe-LPG too since the same day: the laptop's 125H,
  // Qwen4 UD-IQ4_XS pp4096 A B B A, fast +7.6 %, precise +10 %; dramaDM's 125H (#129) precise 183.27 -> 199.38 tok/s,
  // the mixers 4,053 -> 620 / 542 ms. On the 140T too since 2026-12-08, with MOE_Q2_GEMM and the attention's vb (tof06,
  // #127, Qwen4 precise pp4096 A B B A on .10, the three together: 177.2 / 178.9 -> 196.9 / 197.7 tok/s, +10.9 %).
  // On Lunar Lake too since 2026-12-09 (a1ex4's 140V, #128, the run above: pp4096 147.0 -> 154.9 tok/s alone (+5.6 %),
  // hc_gemm_f32 2,336 -> 125 ms; with RG_KQ 279.0 -> 304.2). And on Alchemist since 2026-12-10 (an A770, #125, driver
  // 9175, Qwen4 35B-A3B UD-IQ4_XS precise pp4096 A B B A: 809.8 / 809.9 -> 846.9 / 848.4 tok/s, +4.7 %, the mixers
  // 654 -> 432 ms; with MOE_Q2_GEMM below 959.1 / 961.6, +18.7 %, 0 spills). Off elsewhere until measured
  bool hc_w8 = false;
  // moe_rg's XMX form on 16 lanes in tiles of 32 / 64 slots (decode_moe.cl -DRG_TM, ARC_MOE_RG_TM; bit for bit, each
  // slot's steps the 16-slot tile's): each weight row decoded once for 32 / 64 slots, not once per 16. 0 scratch
  // messages, ocloc 26.40, bmg-g21 / bmg-g31 / lnl-m / ptl-h, every XMX expert type and the fold. 16 on every kind until
  // a card measures it (item 7 step 1, 2026-12-08). (Last: the rows above are positional; a field put before hc_w8 took
  // its value, the tile 1 and hc_w8 off, caught by the laptop's first-use check)
  int moe_rg_tm = 16;
  // the one-token MoE layer's plan keys (zero/gemm/moe_plan.h, plan-b60-generation step 2): off on every kind (but
  // Xe-LPG, kMoeXeLPG, and Alchemist, kMoeXeHPG) until the kind's sweep (bench/gpu_sweep
  // -MoeDec) measures one faster. Last, as moe_rg_tm's note asks
  KindMoe moe{};
  // the HC mixers' up projection and gated mean in one launch (ARC_HC_UPMIX, zero/gemm/strategies/mixer.h; bit for
  // bit): on Xe-LPG since 2026-12-15 (the laptop's 125H, Qwen4 UD-IQ4_XS fast pp4096 A B B A 436.8 / 464.7 / 470.3 /
  // 439.0 tok/s, +6.8 %), on the 140T, Alchemist, the B-series and Xe3-LPG with hc_cnorm; Lunar Lake alone since
  // 2026-12-22 (#128, pp4096 off / on, bit for bit: officesneak222's 130V fast 570 -> 622, precise 218 -> 221; a1ex4's
  // 140V fast 542 -> 566, precise 274 -> 277; hc_cnorm with it was slower than it alone on the 130V); off until a card
  // measures it
  bool hc_upmix = false;
  // the combine before a prompt chunk's HC mixer inside its norm, and xn not stored where hc_upmix runs (ARC_HC_CNORM,
  // zero/engine_flashnext.h, which takes this default for Qwen4 only; bit for bit): on Xe-LPG since 2026-12-15 (the
  // laptop's 125H, Qwen4 UD-IQ4_XS pp4096 A B B A, fast 466.6 / 534.5 / 534.0 / 484.9 tok/s, +12 %, precise +3.9 %);
  // on the 140T, Alchemist and the B-series since 2026-12-15 too, with hc_upmix: a 140T (#127) pp4096 fast +14.6 %,
  // precise +6.1 %; pp4096 / pp16384: an A770 (#125) fast +4.1 / +4.6 %, precise +2.1 / +1.9 %; a B580 (#123) fast
  // +10.8 / +12.3 %, precise +6.2 / +6.0 %, a Pro B60 (#121) fast +9.7 / +8.4 %, precise 4K +2.9 %;
  // on Xe3-LPG since 2026-12-16: a B390 (#126) pp4096 fast +25 %, precise +7 %;
  // off until a card of the kind measures it
  bool hc_cnorm = false;
  // the DeltaNet of a prompt chunk with its small products made ahead, in pieces of so many tokens (ARC_GDN_AHEAD,
  // zero/gemm/switches.h gdna_run; KL-checked, not bit for bit; not Flash Next, whose KL was not run): on the
  // B-series since 2026-12-16 (a Pro B60, #121, Qwen4 fast, A B B A: pp4096 2,425 -> 2,529 tok/s, +4.3 %, pp16384
  // +1.6 %, noisy); 0: gdn_recur, until a card of the kind measures it
  int gdn_ahead = 0;
  // (the image and audio encoders' f16 products on XMX, vit_x.cl, where DPAS is offered: zero/gemm/strategies/f16.h,
  //  ARC_VIT_XMX; for Qwen's image encoders but Flash Next's (F16In::kind_xmx). The B-series since 2026-12-18:
  //  a Pro B60 with Qwen4, 1,064 image tokens, 727 -> 420 ms, with the attention 260, KL 0.00008 over 262 tokens, #121;
  //  a B580's products 626 -> 360 ms (#123). The 140T and Alchemist since 2026-12-22, on 8 lanes: a 140T, Qwen4
  //  with its BF16 projector, 2,016 image tokens, the encoder 5,359.7 -> 3,900.5 ms (-27 %; pengsolaris, #127); an
  //  A770, the Qwen3.6 35B, 1,980 image tokens, 1,427.0 -> 1,218.7 ms (-15 %; skipzx-lab, #125); the first 32 tokens
  //  the same on both. The form's KL: the laptop's emulation, 262 tokens against f32, 0.00319 against 0.00347
  //  without it)
  bool vit_xmx = false;
  // (their attention on XMX, vit_x.cl vit_attn_x: zero/gemm/strategies/vit_attn.h, ARC_VIT_ATTN_XMX;
  //  VitAttnIn::kind_xmx, as above. The B-series since 2026-12-18: with the products a B60 727 -> 260 ms (#121),
  //  a B580 640 -> 226 (#123), KL at most 0.0007; slower on 8 lanes, the 140T and the A770)
  bool vit_attn_xmx = false;
  // (the lean expert tile on 16-lane XMX, zero/gemm/strategies/expert.h moe_lean_form, ARC_MOE_LEAN; the same bits as
  //  today's tile, the start check its guard. The B-series since 2026-12-18: a Pro B70, Qwen4 fast pp4096 3,863 ->
  //  4,163 tok/s (+7.7 %, #122); a B580's kit 1.13-1.54x a matrix (#123))
  bool moe_lean = false;
  // (the larger dense prompt products of Inkling 2 and of Qwen4's fast mode in H8 on the XMX wide tile,
  //  zero/gemm/switches.h h8p_mode, ARC_H8_DENSE; H8's rounding, KL-checked. The B-series since 2026-12-18: a Pro
  //  B70, Inkling 2 pp4096 / 16K +3.9 / +3.5 %, Qwen4 fast +5.4 / +5.6 % (#122); Alchemist since 2026-12-23, set in
  //  defaults_for (#125, an A770, Qwen4 UD-IQ4_XS fast pp4096, f32-ref KL checked); Qwen3.6 35B-A3B on both since
  //  2026-12-26 (UD-IQ4_XS pp4096: an A770 +12 to +15 %, a B580 +7 %))
  bool h8_dense = false;
  // (one-pass MoE models with Q8_0 experts through moe_rg, expert.h moe_gemm_q8, ARC_MOE_GEMM_Q8's value. The
  //  B-series since 2026-12-18: a Pro B70, Qwen4 Q8_0 fast pp4096 1,644 -> 1,903 tok/s (+15.8 %, #122))
  int moe_gemm_q8 = 0;
  // (the lean tile's Q8_0 form (8: Inkling's per-32 experts, IQ4_NL and the like), moe_lean_form; ARC_MOE_LEAN set by
  //  hand takes it anyway. Off on every kind since 2026-12-18: Pro B70s on 2026.12.18.05, Inkling UD-IQ4_XS with
  //  ARC_MOE_LEAN=0 +0.8 % / +1.9 % (WitcherWanderer, #122), ~0 on another B70 and a B60 (#122, #121); its layouts
  //  100 / 101 keep the lean tile: Inkling GSQ IQ3_S on a B60 +5.5 % / +5.3 % with it (#121))
  bool moe_lean_q8 = false;
};

// (one row a kind, in Kind's order)
inline const KindEntry& kind_entry(Kind k) {
  static const KindEntry e[(int)Kind::Count] = {
      {Kind::XeLP, false, false, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXeLP},
      {Kind::XeLPG, false, false, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXeLPG, true, 16, false, false, true, 16,
       kMoeXeLPG, true, true},
      {Kind::XeLPGPlus, false, false, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXeLPGPlus, true, 16, false, false, true,
       16, kMoeXeHPG, true, true, 0, true},
      // (Lunar and Panther Lake: by architecture since 2026-12-26, kinds_xmx16)
      {Kind::Xe2LPG, false, true, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXmx16, true, 16, true, true, true, 16, {},
       true, true, 0, true, true, true, true, 1},
      {Kind::Xe3LPG, false, true, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXmx16, true, 16, true, true, true, 16, {},
       true, true, 0, true, true, true, true, 1},
      {Kind::XeHPG, true, false, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXeHPG, true, 16, false, false, true, 16,
       kMoeXeHPG, true, true, 0, true},
      {Kind::Xe2HPG, true, true, 1280, 16, 1, 17, 4, 8, 1, 4, 1, true, kAttnXe2HPG, true, 16, true, true, true, 16, {},
       true, true, 2048, true, true, true, true, 1},
      {Kind::XeHPC, true, true, -1, 16, 1, 17, 4, 8, 4, 8, 4, false, kAttnXeHPC},
  };
  const int i = (int)k;
  return e[i < 0 || i >= (int)Kind::Count ? 0 : i];
}

// The mode of one of an encoder's XMX forms: 0 off, 1 on, 2 its DPAS emulated (tests, any GPU). env: the form's switch
// (-1 unset); forced: a caller's choice over it (vision_testz --compare; -1 none); kind: the GPU kind's default, taken
// by an encoder it was measured with (enc); xmx: DPAS offered
inline int encoder_xmx_mode(int env, int forced, bool kind, bool enc, bool xmx) {
  if (forced == 0) return 0;
  if (env == 2) return 2;
  return (forced > 0 || (env < 0 ? kind && enc : env != 0)) && xmx ? 1 : 0;
}

// One token's GEMV: the rows a sub-group for a matrix of N rows on a GPU of t hardware threads, given the choice by
// type or height (rows). Where that choice fills every round of the threads, or N is not in (t, 4t], it stays; else the
// fewest rows with which all sub-groups run at once (ARC_GEMV_ROUND, strategies/gemv.h gemv_round_rows)
inline int one_round_rows(int N, int rows, int t) {
  if (t <= 0 || rows <= 0 || N <= t || N > 4 * t || (N + rows - 1) / rows % t == 0) return rows;
  return (N + t - 1) / t;
}
// The same for a weight of the model: mode 0 the choice as it is, 1 the rule, 2 the output head (N > 65,536: many
// rounds, so not the rule's) at 4 rows too. Never Q8_0, the head included: its rows are the longest a weight has, and
// more of them a sub-group cost more than the part-filled round. On a B580: the 9B's ssm_out (4,096 rows) +9 % at 4
// rows, the 35B's and Qwen4's Q8_0 matrices of 2,048 rows +5 to +7 % at 2, Spark-X2.6's Q8_0 head level
inline int round_rule_rows(int mode, bool q8_0, bool head, int N, int rows, int t) {
  if (mode <= 0 || q8_0) return rows;
  if (head) return mode >= 2 && N > 65536 ? 4 : rows;
  return one_round_rows(N, rows, t);
}

// One GPU's defaults: its kind's entry with the facts that vary inside a kind
struct GpuDefaults {
  bool gemv_rules = false;  // the 16-lane cards' GEMV rules (discrete, 16 lanes, DPAS offered)
  int gemv_pf = 0;          // the one-token GEMV's reads ahead: 0 none, 1 -DGEMV_DB (dense), 2 -DGEMV_PF (MoE)
  bool gemv_wave = false;   // the GEMVs' rows by the GPU's thread count (ARC_GEMV_WAVE): 2-8 rows, and ...
  int t1_by_type = 0;       // ... one token unless this says otherwise (KindEntry::t1_by_type, resolved: 0 / 1 / -1)
  bool grf128 = false;      // the GEMMs' and 2-8 rows' GEMVs' default register file (128) where the xe2_ switches are on
  int tile_tm = 16, tile_cg = 1, tile_split_sb = 17, tile_rgroup = 4, tile_wgy_max = 8;
  int moe_gr_gu = 1, moe_gr_dn = 4, moe_cg = 1;  // the experts' (KindEntry's)
  int moe_rl_gu = 1, moe_rl_dn = 1;  // one token's row groups a sub-group (ARC_MOE_RL_GU / _DN; 1 on every kind until measured)
  // 2-8 rows' (a verification pass's) row groups a sub-group (ARC_MOE_RL_GU_S / _DN_S), and the slots of a two-pass
  // tile of 5-8 rows (ARC_MOE_TM_SMALL); set in defaults_for
  int moe_rl_gu_rows = 1, moe_rl_dn_rows = 1, moe_tm_rows = 8;
  double dfl_min_p = 0.3;  // Qwen4: the path probability below which DFlash2 stops drafting (ARC_DFL_P)
  // 2-8 rows' (a verification pass's) down rows a sub-group, one pass and two (-DQ2F), as ARC_MOE_GR_DN_S
  int moe_gr_dn_rows = 4, moe_gr_dn_rows_q2f = 4;
  // the HC models' (Qwen4, Flash Next) one-token experts, where they differ from the above (0: as above): the down
  // projection's row groups (both modes), gate / up's rows a sub-group in two passes (the precise mode) and its row
  // groups in one (the fast mode). Set for the B-series in defaults_for; ARC_MOE_* still win
  int moe_hc_rl_dn = 0, moe_hc_gr_gu_2p = 0, moe_hc_rl_gu_1p = 0;
  int moe_hc_rl_gu_2p = 0, moe_hc_gr_dn_2p = 0;  // two passes: gate / up's row groups, the down's rows a sub-group
  bool moe_hc_rl_gu_any = false;  // moe_hc_rl_gu_1p for every expert type, not only the codebook ones (by threads)
  int gemv_v_rows = 0;      // dense models, one token: gemv_v's rows a sub-group, as ARC_GVROWS (0: by type)
  // one token's Q8_0 and IQ4_NL products through gemv_v, as ARC_GV_REGS=1, and IQ4_NL's rows a sub-group there where
  // gemv takes 4 (gemv.h gv_regs)
  bool gv_regs = false;
  int gv_regs_nl = 4;
  int gemv_rows = 0;        // dense models, one token: gemv's (not gemv_v's), as ARC_GEMV_ROWS (0: by the rows)
  bool gv_sgnpop = false;   // the codebook types' sign table computed, not read, as ARC_GV_SGNPOP=1
  bool xw_gu48 = false;     // the FFN's gate / up big tile at 4 x 8 sub-groups, as ARC_GEMM_XW_SLM_WG_GU=4,8
  int kv8r = 0;             // Qwen4's balanced mode: the int8 cache's rows rotated, one scale a row, as ARC_KV_V8R
  int gemv_round = 0;       // one token's rows a sub-group: one round of the threads a matrix (ARC_GEMV_ROUND)
  bool gemv_q6_first = false;  // one token's Q6_K: every row's reads before the first is used (ARC_GEMV_Q6_FIRST)
  int gemv_mt_rows = 0;     // 2-8 rows: gemv_mt's (not gemv_mt_v's) rows a sub-group at least (0: by the rule)
  // the MTP drafts' output head rows, the most common tokens (ARC_MTP_VOCAB's default; 0: the full head; the text
  // is the same either way, drafts only): 65536 on the B-series since 2026-12-19 (a B70, #122, Qwen4 UD-Q4_K_XL fast
  // --mtp, warm, A B C C B A: a 53-token code prompt 139.9 -> 153.1-153.7 tok/s, +9.6 %, drafting 4.4 -> 2.1 ms a
  // pass, acceptance 72.3 -> 70.0 %; a 16,951-token one 121.0 -> 132.0, +9 %; 32768 about as fast, 65536 keeps
  // more drafts in prose and other languages); 0 elsewhere until measured (set in defaults_for)
  int mtp_vocab = 0;
  bool gemv_grf256 = false;  // the one-token GEMV in 256 registers, as ARC_GEMV_GRF=256
  bool rope_tab = false;     // the Qwen attention's rotary angles from one table a pass, as ARC_ROPE_TAB=1
  bool hc_down_wave = false;  // the HC models' one-token hc_down1 without its last work-group, as ARC_HC_DOWN_WAVE=1
  // the HC mixers' Q6_K rows as their own 6-bit steps, 224 bytes a superblock against 320 (ARC_HC_Q6S; set in
  // defaults_for)
  bool hc_q6s = false;
  // ... and its row's weights read before the norm and the activations (-DHC_WAHEAD, ARC_HC_DOWN_AHEAD=1; bit for bit):
  // off until a card measures it (the laptop's 125H, Qwen4 generation with MTP: hc_down1 321 -> 363 ms, 2026-12-21)
  bool hc_down_ahead = false;
  int hc_up_rt = 0;  // the HC models' 2-8-row hc_up1: 1 every stream's dots first, 2 also the shape, as ARC_HC_UP_RT
  int ink_gemv_pf = 0;       // gemv_pf for Inkling 2
  int ink_dec_kb = 4;        // Inkling's ink_attn_dec: keys loaded at a time, as ARC_INK_ATTN_DEC_KB
  bool ink_o_conv = false;   // Inkling's attention-output conv in ink_o's GEMV epilogue (-DINK_CONV), as ARC_INK_O_CONV
  // Inkling's controller tile for prompt chunks (ink_ctrl_fused_t): rows and outputs a work-item, -DICT_RT / -DICT_RE,
  // as ARC_INK_CTRL_TILE=RTxRE; every value the same output bit for bit. 8 x 2 until a card measures another (Xe-LPG,
  // Alchemist and the B-series below)
  int ink_ctrl_rt = 8, ink_ctrl_re = 2;
  // Inkling's f32 products (the router, the sinks), as ARC_INK_F32SG: 0 a work-item an output, 1 a sub-group an output,
  // 2 prompt chunks through the shared layer's f32 strategy. Each another sum order: KL-checked
  int ink_f32sg = 1;
  bool ink_f32_ahead = false;  // ... a sub-group an output: its row read ahead and in blocks, as ARC_INK_F32_AHEAD=1
  // Inkling's norms and state mixing with 2 to 5 barriers and nothing read back, as ARC_INK_SUMS; bit for bit
  bool ink_sums = false;
  // Inkling's NVFP4 experts in prompt chunks (a scale per 16 values, gemm.cl / gemm_x8.cl QTYPE 9) on XMX, as
  // ARC_INK_Q16_XMX; bit for bit, checked at start
  bool ink_q16_xmx = false;
  // Inkling's block mixing in prompt chunks with its sums behind shared barriers (ink_mix_batch), as ARC_INK_MIX_BATCH;
  // bit for bit
  bool ink_mix_batch = false;
  // Inkling's small prompt steps with a sub-group a row, as ARC_INK_SG: 1 the row clips and the K / V store, 2 the
  // controllers' gates, 3 both; bit for bit. 0 until a card of the kind measures it (below)
  int ink_sg = 0;
  bool moe_grf128 = false;  // moe_gemm's tiles in 128 registers: the entry's, where DPAS is offered
  // the W8 tile's layouts with mins (gemm.cl QTYPE 102 / 103) at their former tokens a step (TP 16 / 8): the kinds with
  // 64-byte registers (the entry's lanes16), where those forms never spilled (ocloc 26.40, bmg-g21 / bmg-g31 / lnl-m /
  // ptl-h), so the smaller TP that removes the 32-byte-register kinds' spill (2026-12-07) would only be an unmeasured
  // speed change there; gemm.cl -DW8M_TP_KEEP. At 256 registers only: the discrete cards' 128 spilled with it
  // (gemm_kernel, 2026-12-08)
  bool w8min_tp_keep = false;
  bool moe_rg_kq = false;  // (KindEntry::moe_rg_kq)
  int moe_rg_th = 16;      // (KindEntry::moe_rg_th)
  bool moe_rg_whole = false;  // (the DP4a tile kept whole though the driver spills it, expert.h moe_rg_whole)
  int moe_rg_tm = 16;      // (KindEntry::moe_rg_tm)
  bool moe_rg_xmx = false, moe_rg_fold = false, hc_w8 = false, hc_upmix = false, hc_cnorm = false;  // (KindEntry's)
  // hc_norm_quant's second loop (hc_cnorm / hc_norm, a prompt chunk's mixer norms) with a lane's 16 values read and
  // written as one vector each (-DHN_VEC, ARC_HC_CNORM_VEC; bit for bit): on Xe-LPG since 2026-12-19 (the laptop's
  // 125H, Qwen4 UD-IQ4_XS, a 4,466-token prompt, fast, old vec vec old 482.9 / 534.5 / 536.3 / 503.4 tok/s, +8.6 %;
  // hc_cnorm 402.7 -> 256.0 ms, precise 388.9 -> 265.9 ms); on the B-series since 2026-12-22 (skipzx-lab's Pro B60,
  // Qwen4 GSQ-RCO Q2_K_XL fast, an 8,036-token prompt: hc_cnorm 174.9 -> 89.6 ms, time to first token -4.3 %, #121);
  // on Alchemist since 2026-12-23 (lact-lab, #280: an A770, Qwen4 UD-IQ4_XS, with hc_upmix_tm 8, pp4096 fast +2.9 %,
  // precise +2.2 %, bit for bit); off elsewhere
  bool hc_cnorm_vec = false;  // (set in defaults_for)
  // H8's prompt GEMM on DP4a (gemm.cl QTYPE 111, 16 tokens, one column group; ARC_H8_SUMS): every token's one sum runs
  // over the whole of K (-DH8R_RUN) and its activations are read two 64-value chunks at once (-DH8R_RD2). Bit for bit.
  // Xe-LPG since 2026-12-27: a Core Ultra 5 125H, Qwen3.5 4B, pp4096 992 -> 1,039 tok/s (the sums alone 1,004);
  // one sum a token, not two, since 2026-12-28: 1,031 -> 1,098
  bool h8_sums = false;  // (set in defaults_for)
  // A kernel compiled without the other kernels of its files (src/kernel_trim.h), as ARC_KERNEL_TRIM: a quicker first
  // start, the same calculation. The compiler may give a kernel other registers then. On for every kind since
  // 2026-12-29: a B580, an A770 and a 245K gave the same bits, spills and launches (docs/before-after.md)
  bool kernel_trim = true;
  // Qwen4's fast mode: the mixers' down projection of prompt chunks in one int8 pass with scales per 32 values
  // (ARC_HC_W8_ONE, engine_flashnext.h; KL-checked): on Alchemist since 2026-12-25, every XeHPG card with DPAS
  // since 2026-12-26, Xe-LPG without XMX since 2026-12-27 (set in defaults_for)
  bool hc_w8_one = false;
  int gdn_rows = 8;  // (gdn_state's state rows a sub-group, 8 or 4, ARC_GDN_ROWS; set in defaults_for)
  // ARC_GDN_FAST (bitmask, opt-in, off on every kind): fast SLM-staged forms of gdn_ahead.cl's three kernels (bit 1:
  // gdn_state cooperative SLM + kh-adjacent head order + 4 rows/SG; bit 2: gdn_kq coalesced SLM; bit 4: gdn_abt paired
  // multi-SG work-group sharing K K^T and Q K^T). Bit for bit identical to ARC_GDN_FAST=0.
  int gdn_fast = 0;
  // ... and the streams' values kept in local memory between its two loops, read once (-DHN_SLM, ARC_HC_CNORM_SLM; with
  // the vector form; HC x E floats a work-group, 40 KiB at most; bit for bit): off until a card measures it (the
  // laptop's 125H: slower, hc_cnorm 402.7 -> 637.5 ms, the prompt 487.8 against the old form's 493.2 tok/s)
  bool hc_cnorm_slm = false;
  // ... and its first loop's sums, every stream's values read in one loop before the HC reductions instead of a
  // stream's reads after the last stream's reduction (-DHN_HC, ARC_HC_CNORM_ILP; bit for bit; set in defaults_for). Off
  // where it is not measured, and on the laptop's 125H (at ~95 % of its bandwidth there: hc_cnorm 422 -> 429-440 ms)
  bool hc_cnorm_ilp = false;
  int gdn_ahead = 0;       // (KindEntry::gdn_ahead)
  // a prompt chunk's DeltaNet gates in a launch of their own (gdn_gates) before gdn_recur, not in it (bit for bit): in
  // the recurrence they cost each head's sweep an exp and a log a token. A box's A770 and 245K iGPU, 2026-12-25, pp4096
  bool gdn_gates_apart = false;
  // a batched pass's DeltaNet short convs in one launch and its recurrences in another, not two launches a chat
  // (ARC_GDN_SLOTS; set in defaults_for)
  bool gdn_slots = false;
  // the DeltaNet and attention outputs rotated by the kernels that make them (ARC_H8_OUT, engine_h8.h; bit for bit)
  bool h8_out = false;
  bool vit_xmx = false, vit_attn_xmx = false;  // (KindEntry's)
  // the prompt chunk's f32 products (Qwen4's precise router, its PLE block) on XMX in BF16 halves (ARC_F32_XMX,
  // strategies/f32.h; KL-checked, not bit for bit): on the B-series since 2026-12-24 (a B580, Qwen4 UD-IQ4_XS in its
  // default mode, pp4096 1,527 -> 1,581 tok/s, +3.5 %). Alchemist stays off: an A770 at best 1,021 against 1,021
  bool f32_xmx = false;  // (set in defaults_for)
  // Qwen4's fast mode: the experts of prompt chunks with one scale a column and a token (ARC_MOE_ONE, expert.h;
  // KL-checked, not bit for bit): on a B580 and a B60 since 2026-12-24, and a Pro B50 since 2026-12-25
  // Xe-LPG without XMX (DP4a) since 2026-12-27
  bool moe_one_fast = false;
  // Qwen4's precise mode: the same experts with their two residuals, and the larger dense products in H8 with the
  // weights in two int8 planes, three products in one launch (ARC_MOE_ONE, ARC_H8_DENSE, ARC_H8_W2=2 by default there;
  // KL-checked, not bit for bit): on a B580, a B60 and an A770 since 2026-12-24, a Pro B50 since 2026-12-25,
  // and every XeHPG card with DPAS since 2026-12-26
  bool precise_one = false;
  // Flash Next's balanced and precise modes with Qwen4's forms (ARC_FN_QWEN4, engine_slots.h q4_forms: here hc_cnorm
  // and precise_one's dense products; KL-checked, not bit for bit): on Alchemist with DPAS since 2026-12-31 (two A770s,
  // IQ3_S, lact-lab, #308: precise +1.2 % over a 3,584-token prompt, balanced mixed). The other kinds not timed
  bool fn_qwen4 = false;
  // ... the experts' part of it alone (ARC_MOE_ONE in the two-pass modes): where precise_one is on, and on Xe-LPG
  bool moe_one_precise = false;
  // ... a tile of 8 slots or fewer without the products of its empty second 8 rows (ARC_MOE_ONE_T8; bit for bit)
  bool moe_one_t8 = false;
  bool moe_lean = false, h8_dense = false, moe_lean_q8 = false;  // (KindEntry's)
  bool moe_w8_inline = false;  // moe_gemm's tiles decode their own weights, as ARC_MOE_W8_INLINE=1 (every kind off)
  bool moe_xunpack = false;    // ... into registers, as ARC_MOE_XUNPACK=1 (every kind off)
  bool moe_four_seq = false;   // the DP4a expert tile of the four-scale types 16 tokens at a time (ARC_MOE_FOUR_SEQ)
  int moe_xgroup = 0;          // moe_gemm's tile reading decode_w8's words once for this many tiles (every kind 0)
  // (ARC_H8_DENSE's default for Inkling 2 alone, zero/gemm/switches.h h8p_env: where h8_dense is on (the B-series,
  //  and Alchemist since 2026-12-23 for Qwen4 fast too), plus the 140T since 2026-12-19: Inkling 2 pp4096 323 ->
  //  337.7 tok/s, +4.4 %, generation unchanged (pengsolaris, #127); Alchemist Inkling 2 GSQ IQ3_S +10.3 % (#125))
  bool h8_dense_ink = false;
  // (Inkling 2's streamed experts without the deep prefetch of a prompt chunk's experts, zero/xcache.h prefetch, as
  //  ARC_XDEEP_MIN=1000000: Alchemist since 2026-12-18, an A770 on real text (82 % of the experts streamed): first
  //  prompt +9.5 %, warm +6.0 %, generation +2.4 % (skipzx-lab, #125). Not measured on other kinds)
  bool xdeep_off_ink = false;
  // (a prompt chunk reads the next layer that has experts ahead, not only the next layer, ARC_XPF_NEXT: Nemotron-H,
  //  whose layers do not all have experts. Alchemist and the B-series since 2026-12-31: Nemotron Cascade 3 IQ4_XS, 4K:
  //  an A770's first prompt +26 %, warm +1 %; a B580's +81 % and +28 %; the same bits. The iGPUs with XMX by
  //  architecture, not timed; not measured on Xe-LPG)
  bool xpf_next = false;
  // (the H8 / XMX prompt GEMMs' token rows swept together per weight slice, ARC_GEMM_RG, 0: 4; and the 8-lane big
  //  XMX tile's work-groups at 4 x 4 sub-groups for every GEMM, the gate / up too (h8_wide.h xw_big_make;
  //  ARC_GEMM_XW_SLM_WG):
  //  Alchemist 8 and 4 x 4 since 2026-12-22, in place of 4 and 4 x 8. lact-lab's A770 on Windows, the 27B GSQ IQ3_S,
  //  A B C D D C B A, pp4096 1,974.2 -> 2,056.3 tok/s (+4.2 %), 8K +4.1 %, 16K +3.8 %, 32K +0.5 %, the logits bit for
  //  bit (#125 c7675608818); hansong80's A770 (Windows) +3.7 % at 4K, +7.0 % at 32K with the same logits; skipzx-lab's
  //  A770 (Linux) +0.9 % / +0.7 %. The 140T preset keeps its own (p140_big))
  int prompt_rg = 0;
  bool xw_wg44 = false;
  // (the XMX + H8 preset's chunks of 512+ tokens with the Q8_0-type weights in H8 too (a GGUF's Q8_0 and Q6_K, which
  //  decode to Q8_0), not only the W8 types: ARC_140T_Q8, zero/gemm/switches.h p140_q8_take; as ARC_H8=1 runs them
  //  from 512 tokens. Alchemist since 2026-12-22; see there)
  bool p140_q8 = false;
  // (ARC_XHOST=2 never chosen by the load on Alchemist under Windows, zero/engine_stream.h fit_tier_to_complement:
  //  jinjnjn's A770 on Windows 11 lost the GPU at the start of the second --bench-batch 8 process in a row with
  //  ARC_XHOST=2, twice, a full restart between; Linux on the same card 0 hangs (#125, 2026-12-22). =2 by hand still
  //  runs it)
  bool xhost_auto_off = false;
  int moe_gemm_q8 = 0;                          // (KindEntry's)
  bool vit_attn_grf128 = true;  // (vit_attn_x in 128 registers at 16 lanes and heads of 64: defaults_for)
  // a two-pass model's long chunks' gate / up through decode + GEMM (expert.h q2gemm): Xe-LPG and
  // the 140T since 2026-12-08 (#127, with hc_w8 and vb: +10.9 % precise pp4096), Alchemist since 2026-12-10 (an A770,
  // #125, pp4096 A B B A: +12.6 %; with hc_w8 +18.7 %), the B-series since 2026-12-16 (a B580, #123: +2.8 %)
  bool moe_q2_gemm = false;
  int moe_rg_max = 1280;     // prompt chunks of fewer rows: moe_rg, from here decode + GEMM (expert.h, ARC_MOE_RG_MAX)
  // ... and their down projection (expert.h q2dn, ARC_MOE_Q2_DOWN's bits): 1 the Q4_K / Q5_K down with its mins, 2 the
  // types without mins (IQ2_XS, IQ2_S, ...) on the plain tile, 3 both; 0 every down on moe_rg
  int moe_q2_down = 0;

  // decode_w8_sb (decode.cl) with its superblock loops unrolled (-DW8_UNROLL; ARC_W8SB_UNROLL=0 / 1): on the kinds with
  // 64-byte registers (lanes16), where the rolled loops read the superblock's copy at run-time offsets and it went to
  // private memory, ocloc 26.40 bmg-g21 / bmg-g31 / lnl-m / ptl-h: Q6_K 22, IQ4_XS 18, Q4_K with mins 34, requantized
  // Q4_K 82, Q2_K 62 scratch messages, at 128 or 256 alike; unrolled 0 (Q3_K, Q5_K, IQ types, Q4_1, XCACHE included),
  // but requantized Q4_K / Q2_K 15-22 at 128 on bmg / lnl-m, 0 at 256 (ptl-h 0 at 128, 2-19 at 256): w8sb_q4k256 builds
  // those forms at 256. The 32-byte-register kinds keep the rolled loops
  // (unrolled, mtl-h / dg2-g10 spill 14-16 in requantized Q4_K, rolled 0). 2026-12-08
  bool w8sb_unroll = false, w8sb_q4k256 = false;
  // prompt chunks (over 8 rows) at 256 registers, as the GEMMs around them; ARC_PROMPT_GRF=128 / 256: neither / both
  // on any kind. Bit for bit, 2026-12-11.
  // w8dec_grf256: the W8 decode (decode_w8_sb / _sl / _vb) of every type: Alchemist and the 140T. An A770 (#125, the
  // 27B IQ3_S pp4096): 52.4 -> 15.9 ms; Qwen4 fast 551 -> 475 ms. A 140T (#127): the 27B 160.9 -> 92.0 ms, Qwen4 fast
  // 1,317 -> 941 ms.
  // chunk_grf256: gated_norm_quant, conv_state_update and hc_gate_mean_quant: Alchemist. The first two are in the
  // owner's list that took the 27B's pp4096 1,831 -> 1,940 tok/s, their own part not measured; the third took Qwen4's
  // hc_mix 78.7 -> 68.7 ms precise, 74.6 -> 62.6 fast (#125)
  bool w8dec_grf256 = false, chunk_grf256 = false;
  // decode_w8_sl's rows of an expert a work-group (16 / 32 / 64), as ARC_W8_ROWS; bit for bit
  int w8_sl_rows = 16;
  // ARC_W8_FAST=0..3 (set in defaults_for): bit 1 header-first coalesced SLM decode_w8_sl for
  // requantized Q4_K / Q5_K / Q2_K (no wv[8][8], 0 spills at 128 GRF); bit 2 skip empty MoE experts via mtstart;
  // bit 3 both. Bit for bit with the default decode_w8.
  int w8_fast = 0;
  // ARC_MOE_W8_CACHE_GB=auto|<GB> (opt-in, off by default on every kind): keeps decoded W8 expert groups resident in
  // free GPU memory after the model, context and expert cache are allocated (prioritizing requantized types like
  // Q4_K/Q5_K/Q2_K, then others). Lazy-filled on first use; bit for bit with just-in-time decode_w8.
  bool moe_w8_cache = false;
  // ARC_MOE_COMBINE=1 / 0 (opt-in, off by default on every kind): barrier-free 128-GRF vectorized moe_combine
  // (vload4 / vstore4 with sub-group broadcast of inv / sgate; bit for bit with scalar moe_combine).
  bool moe_combine = false;

  // the per-tile expert kernels' (moe_gateup_q / moe_down_q) smaller forms at 256 registers where they spill at 128:
  // the 140T and Alchemist (32-byte registers; their owners' driver 26.40 spills these forms, an A770's logs #125). Not
  // Xe-LPG: the laptop's 125H (Windows driver 9175) took Qwen4 fast pp512 at 128-token chunks 203.6 / 207.7 -> 196.7 /
  // 195.2 tok/s with them (A B B A, 2026-12-08); ARC_MOE_SMALL_GRF=256 there to try. Not Xe-LP (no 256 mode). Which
  // forms: zero/gemm/strategies/expert.h, 2026-12-08
  // (the 140T since 2026-12-09: only the prompt chunks' tiles, moe_small256_chunks. Its forms of 1-8 tokens (-DGU_TWO,
  //  generation and MTP) at 128: ocloc 26.40 arl-h, IQ4_XS / Q4_K / Q5_K / Q6_K / IQ4_NL / IQ3_S / Q8_0, TM 1-8, with
  //  and without -DXCACHE / -DASCT, 1 and 4 down rows: 0 scratch messages, every one; without -DGU_TWO (a chunk's
  //  tiles) the K-quants' TM 4 / 8 and every TM 8 down tile spill 5-174. tof06's 140T (#127, comments 7512632045 /
  //  7513720836, release .05, Linux, Qwen4 fast, --chunk 128, default / 128 / 128 / default): tg16 13.24 / 17.26 /
  //  16.61 / 14.76 tok/s, --mtp --n 256 16.12 / 17.98 / 17.55 / 16.50; pp within noise. Bit for bit)
  bool moe_small256 = false;
  bool moe_small256_chunks = false;

  // precise mode's one-token expert tile (moe_gateup_q / moe_down_q -DQ2F -DTM=1) at 128 registers for the types that
  // spill nothing there (expert.h q2f_t1_fits128), instead of 256: Xe-LPG and the 140T. The laptop's 125H, Qwen4 35B
  // UD-IQ4_XS: IQ4_XS gate / up 448 / 443 -> 407 / 406 ms over 64 tokens (half the threads at 256; every 256 form
  // tried was slower, docs/kernel-limits.md). The 140T follows the 125H until its owner measures it (#127). ARC_MOE_Q2F_GRF=256 / fit: as
  // before / the 128 form on any kind. 2026-12-09
  // (Lunar Lake (Xe2-LPG) too since 2026-12-09: a 140V's -Grf sweep (#128, driver 26.40, Qwen4 UD-IQ3_S precise,
  //  A B B A): generation's moe_down 221.5 -> 181.9 ms and moe_gateup 298.2 -> 277.3 ms over 64 tokens)
  // (Alchemist too since 2026-12-10: an A770, #125, Qwen4 35B-A3B UD-IQ4_XS precise --bench-pp 512 --n 128 --prof-gen
  //  A B B A: tg128 34.64 / 35.44 -> 36.72 / 36.15 tok/s (+4.0 % mean, +2.8 % against the warm A2), moe_gateup
  //  251.5 -> 225.5 / 222.7 ms (-10.9 %), bit-identical SHA256, 0 spills; gpu_sweep -Grf: moe_gateup_q -12.1 % at 128)
  bool q2f_fit = false;
  // moe_rg (a prompt chunk's experts, DP4a) at 128 registers instead of 256: Lunar Lake (Xe2-LPG). Every form fits 128
  // there with the same code (ocloc 26.40 lnl-m, IQ3_S / IQ2_S / IQ4_XS / IQ4_NL / Q4_K / Q5_K / Q6_K / Q8_0, with and
  // without -DRG_IMUL and -DXCACHE: 0 scratch messages at both), so 256 only halved the threads a core. A 140V (#128, Qwen4
  // UD-IQ3_S precise pp4096, A B B A with the -Grf sweep's list): moe_gateup 6,661 / 6,652 -> 5,133 / 5,086 ms and
  // moe_down 4,095 / 4,118 -> 3,047 / 3,026 ms, pp4096 195.5 -> 221.6 tok/s (+13 %). Bit for bit: the register file
  // only. Not the XMX form, the folded passes or Inkling's up pass (not checked at 128). ARC_MOE_RG_GRF=256 / 128: 256
  // as before / 128 on any kind
  bool moe_rg_grf128 = false;
  // the per-tile expert kernels' prompt tiles (moe_gateup_q / moe_down_q, TM 4-16) at 128 registers for the types
  // checked there: Lunar Lake (expert.h plan_experts tile_fit has the scan and a1ex4's numbers). Bit for bit
  bool moe_tiles128 = false;
  // the 2-8 row GEMV gemv_mt (not gemv_mt_v) at 256 registers from rows x tokens of this many on (0: never): the
  // B-series, 15 (2026-12-09). catduckgnaf's B50 (#154, the kit's MTP set, 27B IQ3_S): gemv_mt -DQT=10 -DGROWS=5 at
  // TB 3-7 spilled 960-2,304 bytes a thread at 128, QT=12 960-1,600, and .09's rebuild then built each twice. Ocloc
  // 26.40 bmg-g21: 0 scratch messages at 256 for every one; at 128 none below rows x tokens 15, and from 15 on all but
  // four forms spill (QT 10 / 12 / 13 / 14 / 20, rows 1-5, tokens 2-8)
  int gemv_mt_grf256_from = 0;
  // the same for gemv_mt_v (one pass; the fused two-pass form keeps 128, measured faster for MTP on a B60): the
  // B-series, 20 (2026-12-10). Ocloc 26.40 bmg-g21 gives it 0 scratch messages at 128, but manoreken2's B60 (#121,
  // .10.01, Windows, the 27B GSQ IQ3_S --mtp --spill-scan) printed 22 forms spilling 128-1,920 bytes a thread, all
  // -DGROWS=5 at TB 4-8 (QT 16-29), and catduckgnaf's B50 (#154) QT 16-22 at TB 5-7: from rows x tokens 20 on
  int gemv_mt_v_grf256_from = 0;
  // hc_upmix's tokens a sub-group where ARC_HC_UPMIX names none (0: 32 on XMX, 8 on Xe-LP, else 16; defaults_for).
  // Alchemist: 8 since 2026-12-23 (lact-lab, #280: 128 registers, no spills, bit for bit)
  int hc_upmix_tm = 0;
  // hc_upmix on 8-lane int8 DPAS (-DHX_XMX8, ARC_HC_UPMIX_X8; set in defaults_for)
  bool hc_upmix_x8 = false;
  bool hc_upmix_seq = false;  // hc_upmix's products added one by one with one int8 pass, as ARC_HC_UPMIX_SEQ=1
  bool norm_one = false;      // a 1-8 row pass's norms read ahead and folded, as ARC_NORM_ONE=1
  bool h8_rows = true;        // the int8 and float rows written where nothing reads them too, as ARC_H8_ROWS=1
  // hc_upmix's activation rows in 2D block reads on 16-lane XMX (-DHX_2D, ARC_HC_UPMIX_2D; set in defaults_for)
  bool hc_upmix_2d = false;
  // a prompt chunk's hc_down, both int8 passes in one launch (hc_x.cl hc_down2, ARC_HC_DOWN2; set in defaults_for)
  bool hc_down2 = false;
  // one token's expert gate / up with its superblock loop unrolled (decode_moe.cl -DMOE_NSB, ARC_MOE_T1_AHEAD; set
  // in defaults_for)
  bool moe_t1_ahead = false;
  // QSA's block selection with run counts and a scan for its bins (ops_flashnext.cl qsa_select -DQSA_SCAN,
  // ARC_QSA_SCAN; set in defaults_for)
  bool qsa_scan = true;
  bool qsa_slm = false;  // qsa_select's scores in local memory, as ARC_QSA_SLM=1 (every kind off until measured)
  // hc_up1 quantizes a token's mixed row itself (ops_flashnext.cl -DHC_UPQ, ARC_HC_UP1_QUANT; set in defaults_for)
  bool hc_up1_quant = false;
  // the GPU's kernel lists unordered, launch groups side by side (zero/clrt.h zrt::unordered, ARC_ZE_UNORDERED; read
  // by the runtime from ze_unordered_default when the GPU opens, before any engine; set in defaults_for)
  bool ze_unordered = false;
  // the XMX expert tile's activation rows a step ahead (gemm.cl -DTILE_AHEAD, ARC_MOE_TILE_AHEAD; set in defaults_for)
  bool moe_tile_ahead = false;
  // a prompt chunk's hc_down on the DP4a tile at 128 registers (ARC_HC_DOWN_GRF=128 / 256; set in defaults_for)
  bool hc_down_grf128 = false;
  // one token's expert matrices unrolled and on the vector decoders, as moe_t1_ahead, for the Q4_K ones alone: gate /
  // up when both are Q4_K, down when it is (ARC_MOE_T1_AHEAD unset; set in defaults_for)
  bool moe_t1_ahead_q4k = false;
  // the XMX expert tile's rows a step ahead, as moe_tile_ahead, on the gate / up of the per-16 W8 layout (100) alone
  // (ARC_MOE_TILE_AHEAD unset; set in defaults_for)
  bool moe_tile_ahead_gu16 = false;
  // a prompt chunk's expert down on the lean tile's 2D form, c + b, as ARC_MOE_LEAN=2, where the lean tile is on and
  // the GPU has 2D block reads (ARC_MOE_LEAN unset; set in defaults_for)
  bool moe_lean_dn2d = false;
  // a 2-8 row pass's stacked matrices in one gemv_mt launch (-DMT_SPLIT, ARC_MT_STACK; set in defaults_for)
  bool mt_stack = false;
  // the experts' activation scales transposed first (asc_transpose) in passes of 2-8 rows too, not only in prompt
  // chunks (ARC_MOE_ASCT=0 / 1: every pass; set in defaults_for)
  bool moe_asct_small = true;
  // separate DeltaNet q / k / v / gate tensors of one quantized type stacked into L.qz (ARC_STREAMS_QZ; set below)
  bool streams_qz = false;
  // NemoChonk's stream_read of a 1-8 token pass in one work-group a row (ARC_STREAM_WIDE=0 / 1; set in defaults_for)
  bool stream_row_wg = false;
  // qsa_select over many work-groups in a 1-8 token pass that sees at least this many blocks (0: never; ARC_QSA_PAR;
  // set in defaults_for)
  int qsa_par_from = 0;
  // the W8 tile's tokens for the products of f32 activations (ACT32), where not tile_tm (0: tile_tm; set in
  // defaults_for; ARC_GEMM_TM decides over it)
  int tile_tm_act32 = 0;

  // a verification pass's GDN gates fused, its conv history saved in the update (ARC_GDN_SPEC_FUSE; set in
  // defaults_for)
  bool gdn_spec_fuse = false;

  // a 2-4 row two-pass verification's gemv_mt fused (-DQ2F, ARC_GEMV_MT_Q2F; set in defaults_for)
  bool gemv_mt_q2f = false;

  // single-token and verification HC mixers' fast forms (ARC_HC_DEC=0..3: bit 1 stream-per-WG hc_down1 (-DHC_KS4),
  // bit 2 fast hc_up1 (-DHC_UP_OPT); bit for bit; set in defaults_for)
  int hc_dec = 0;

  // one token's and a verification pass's hc_down1 (HC_KS=8) with 4-float SLM reads and a 2-barrier
  // one-row RMS (-DHC_XT4, ARC_HC_DOWN_XT4; bit for bit; set in defaults_for)
  bool hc_down_xt4 = false;

  // the one-token gemv of Q4_K / Q5_K with 64 values a lane (-DGEMV_PAIR64, ARC_GEMV_PAIR64):
  // 0 off, 1 on (Q5_K from 4 rows a sub-group), >= 2 minimum rows a sub-group for Q4_K and Q5_K
  int gemv_pair64 = 0;
};
// The W8 tile's tokens for a chunk of Mp, no switch set: tile_tm_act32 for f32 activations where the chunk is a whole
// number of such tiles, else tile_tm; tile_tm too for a build at 128 registers, which 32 tokens overflow (hc_down on
// the 140T: 2,720 bytes a thread spilled, none at 16)
inline int tile_tokens(const GpuDefaults& d, int Mp, bool act32, bool g128) {
  return act32 && !g128 && d.tile_tm_act32 > 0 && Mp % d.tile_tm_act32 == 0 ? d.tile_tm_act32 : d.tile_tm;
}
// (2026-12-22, Alchemist: lact-lab's A770 (Windows, #125), ARC_ZE_UNORDERED=1 against the default, A B B A, the same
//  logits, ARC_ZE_GROUP_CHECK clean: Qwen4 IQ2_XXS fast tg +5.3 %, the 27B +5.9 %, the 9B +1.6 %. The other kinds as
//  before until measured)
inline bool ze_unordered_default(Kind k) { return k == Kind::XeHPG; }
// A GPU's ARC_BATCH default (zrt::batch_default_kind, zero/clrt.h, where each case's measurements are): 64 on any GPU
// Linux runs with i915, whatever its kind (the cost is that driver's call for each kernel sent, not the GPU's; the
// user, 2026-12-23); else 64 on the Arc 140T / 130T and on Alchemist (and a discrete GPU with 8-lane sub-groups not
// known by its ID), 0 elsewhere
inline int batch_default(Kind k, bool integrated, bool sg8, Kmd kmd) {
  if (kmd == Kmd::I915) return 64;
  if (k == Kind::XeLPGPlus) return 64;
  return sg8 && !integrated ? 64 : 0;
}
// The kinds that share a card's cores: the forms measured on Alchemist (8-lane XMX) or on the B-series (16 lanes) are
// on by default on the iGPUs with the same XMX since 2026-12-26, without a timing there (the user: "make them active on
// iGPU that has XMX according to their architecture"). The numbers in defaults_for are the cards'. An owner's older
// "slower" there does not keep a form off (the user, the same day: those timings came before H8 wide and DPAS / DPASW):
// the 140T's hc_down2 was timed on DP4a (hc_down +32 %, #127), a 130V's hc_cnorm with hc_upmix before today's forms
// (600 against 622 tok/s, #128). Off there all the same:
//  - what an owner timed slower with the very kernel of today: attn_fa at fz 1 on the 140T (#127); on a B390 gdn_ahead
//    (17.5-18.5 against 10.4-11 ms a layer, #126; off on Lunar Lake too, not timed there);
//  - what fills a card's threads (an A770 has 4,096, a 140T 1,024, a B390 fewer than a B60): gemv_v_rows and
//    gemv_rows 2, hc_down_wave, the GEMVs' rows by thread count;
//  - what is about a card's own memory or its link: the GEMVs' reads ahead (gemv_pf, ink_gemv_pf), attn_dsplit from
//    16,384, Inkling's deep prefetch, ARC_XHOST; and Alchemist's unordered kernel lists, a way to run and not a form
inline bool kinds_xmx8(Kind k) { return k == Kind::XeHPG || k == Kind::XeLPGPlus; }
inline bool kinds_xmx16(Kind k) { return k == Kind::Xe2HPG || k == Kind::Xe2LPG || k == Kind::Xe3LPG; }
inline GpuDefaults defaults_for(Kind k, bool dpas, int threads, bool moe) {
  const KindEntry& e = kind_entry(k);
  const bool x8 = kinds_xmx8(k), x16 = kinds_xmx16(k), xmx_igpu = (x8 || x16) && !e.discrete;
  GpuDefaults d;
  d.gemv_rules = e.discrete && e.lanes16 && dpas;
  // (Alchemist's dense models too, 2026-12-13, though the 8-lane cards have no GEMV rules: an A770 (lact-lab, #125),
  //  ARC_GEMV_DB=1 against the default, tg128, the same logits: the 9B +3.0 %, the 27B GSQ IQ3_S +0.3-1.1 %. The
  //  prefetch (2) is slower there, 5.8 % on the 27B. MoE models too on Alchemist since 2026-12-27 (bit-identical:
  //  A770, #125, Qwen4 fast and balanced and Tiel-Coder-35B-A3B --mtp).
  //  The fused two-pass form and tiled IQ3_S rows spill with it (ocloc 26.40) and were part of what was measured)
  d.gemv_pf = d.gemv_rules ? (moe ? 2 : 1) : k == Kind::XeHPG ? 1 : 0;
  d.gemv_wave = d.gemv_rules;
  // (1: by type unless ARC_GEMV_WAVE is set, on the cards with the GEMV rules; -1: by type always, DPAS or not, the
  //  wave forced or not, as xehpc_on was)
  d.t1_by_type = e.t1_by_type < 0 ? -1
                 : d.gemv_rules && e.t1_by_type > 0 && threads > 0 && threads <= e.t1_by_type ? 1 : 0;
  d.grf128 = e.lanes16;
  d.tile_tm = e.tile_tm, d.tile_cg = e.tile_cg, d.tile_split_sb = e.tile_split_sb, d.tile_rgroup = e.tile_rgroup;
  d.tile_wgy_max = e.tile_wgy_max;
  d.moe_gr_gu = e.moe_gr_gu, d.moe_gr_dn = e.moe_gr_dn, d.moe_cg = e.moe_cg;
  d.moe_grf128 = e.moe_grf128 && dpas;
  d.w8min_tp_keep = e.lanes16;
  d.moe_rg_kq = e.moe_rg_kq;
  d.moe_rg_th = e.moe_rg_th;
  d.moe_rg_tm = e.moe_rg_tm;
  d.moe_rg_xmx = e.moe_rg_xmx, d.moe_rg_fold = e.moe_rg_fold, d.hc_w8 = e.hc_w8, d.hc_upmix = e.hc_upmix;
  d.hc_upmix_tm = x8 ? 8 : 0;
  d.hc_cnorm = e.hc_cnorm;
  d.hc_cnorm_vec = k == Kind::XeLPG || x8 || x16;
  d.h8_sums = k == Kind::XeLPG;
  d.gdn_ahead = e.gdn_ahead;
  // (the iGPUs with XMX by architecture: the 140T / 130T as the A770; Lunar and Panther Lake as a B580 without
  //  gdn_ahead, 2026-12-26: Qwen3.5 4B +6 %, Qwen4 fast +2.5 %. Not on the B-series, which makes the gates ahead)
  d.gdn_gates_apart = k == Kind::XeLPG || x8 || k == Kind::Xe2LPG || k == Kind::Xe3LPG;
  // (2026-12-28, bit for bit, Qwen3.5 4B with 8 chats, ms a step: an A770 32.5 -> 29.5, a B580 23.8 -> 22.3, a 245K
  //  152.1 -> 149.1. The iGPUs with XMX by architecture)
  d.gdn_slots = k == Kind::XeLPG || x8 || x16;
  d.h8_out = (x8 || x16) && dpas;
  d.vit_xmx = e.vit_xmx, d.vit_attn_xmx = e.vit_attn_xmx;
  d.f32_xmx = x16;
  // (2026-12-24: at the 1,280 threads of the B580 and B60; 2026-12-25: also at the 1,024 threads of a Pro B50,
  //  Qwen4 UD-IQ2_XXS chunk 4,096 A B B A: fast pp4096 2,055 -> 2,323 (+13 %), precise 933 -> 1,552 (+66 %,
  //  KL 0.01476 on code vs 0.01482, -1.13 GiB VRAM), generation level; B570, B65 and B70 stay by the switch)
  // (Lunar and Panther Lake at any count: the rule keeps larger cards out until they are timed, and these are smaller)
  const bool one_x16 = dpas && (k == Kind::Xe2HPG ? threads == 1024 || threads == 1280 : x16);
  d.moe_one_fast = one_x16 || k == Kind::XeLPG;
  // (8 lanes with DPAS, whatever the thread count: timed on an A770 and an A750, #321; the 140T / 130T by architecture)
  d.precise_one = one_x16 || (x8 && dpas);
  d.moe_one_precise = d.precise_one || k == Kind::XeLPG;
  d.fn_qwen4 = k == Kind::XeHPG && dpas;
  // (2026-12-28, an A770, Qwen4 balanced pp4096: UD-IQ4_XS +0.8 %, UD-IQ2_XXS +1.4 %; the 140T / 130T by architecture)
  d.moe_one_t8 = x8 && dpas;
  // (2026-12-25, Qwen4 UD-IQ4_XS fast, a 4,096-token chunk's GPU time 2,351 -> 2,241 ms on an A770, the KL level)
  // (Xe-LPG, on DP4a: a Core Ultra 5 245K's iGPU, 2026-12-26, Qwen4 fast pp4096 433 / 435 -> 441 / 453 tok/s)
  d.hc_w8_one = (x8 && dpas) || k == Kind::XeLPG;
  d.moe_lean = e.moe_lean && dpas;
  d.h8_dense = (e.h8_dense || x8) && dpas;
  d.moe_gemm_q8 = dpas ? e.moe_gemm_q8 : 0;
  d.moe_lean_q8 = e.moe_lean_q8 && dpas;
  d.h8_dense_ink = d.h8_dense;
  d.xdeep_off_ink = k == Kind::XeHPG;
  d.xpf_next = x8 || x16;
  d.prompt_rg = k == Kind::XeHPG ? 8 : 0;
  d.xw_wg44 = k == Kind::XeHPG;
  d.p140_q8 = x8;
#ifdef _WIN32
  d.xhost_auto_off = k == Kind::XeHPG;
#endif
  // (the encoders' XMX attention, heads of 64, pp_kit vit, 2026-12-16, ms at 4,096 / 8,192 patches in 128 and in 256
  //  registers: a B580 (#123) 1.57 / 5.64 and 2.14 / 8.21, a Pro B60 (#121) 1.87 / 6.41 and 2.38 / 9.35, a Pro B50
  //  (1,024 threads, #124) 6.02 / 26.24 and 5.53 / 18.09. So 256 below 1,152 threads. A B70 (#122, packed as
  //  the engine runs it) 0.926 / 4.519 and 1.682 / 8.909. The B570 (1,152) is not measured: 128, as a B580 with fewer
  //  cores, where a B50 has half its memory bandwidth or less; a count not known keeps 128)
  //  (Lunar and Panther Lake: 256, as a B50: fewer threads and less bandwidth than it)
  d.vit_attn_grf128 = !(k == Kind::Xe2HPG && threads > 0 && threads < 1152) && !(x16 && xmx_igpu);
  // (Xe-LPG, 2026-12-08: the laptop's 125H, Qwen4 UD-IQ4_XS precise mode pp4096 A B B A 238.4 -> 279.2 tok/s, its
  //  IQ4_XS gate / up 4,913 -> 1,808 ms plus 676 ms of decode_w8, KL against f32 as moe_rg's; the 140T too, #127.
  //  Alchemist since 2026-12-10: an A770, #125, driver 9175, Qwen4 35B-A3B UD-IQ4_XS precise pp4096 A B B A
  //  810.4 / 809.3 -> 912.7 / 911.8 tok/s (+12.6 %), moe_gateup 1,569 -> 733 ms plus decode_w8 18.5 -> 317 ms,
  //  bit-identical SHA256 on a 1,998-token prompt; with HC_W8 959.1 / 961.6 tok/s (+18.7 %), 0 spills.
  //  The B-series since 2026-12-16: a B580, #123, Qwen4 GSQ-RCO IQ3_S precise, A B B A, equal logits: pp4096 1,331 ->
  //  1,368 tok/s, pp16384 1,248 -> 1,281; the down stays on moe_rg's XMX form. The other kinds unmeasured)
  // (2026-12-17, the laptop's 125H on real code, in turns: moe_rg's speed over decode + GEMM's, Qwen3.6 35B / Qwen4
  //  fast: 1,024 rows +27 / +32 %, 1,536 +10 / +16 %, 2,048 0 / +3 %, 4,096 -19 / -7 %. 1,280 came from made-up tokens,
  //  whose rows use fewer experts, so fewer were decoded. The same results bit for bit but for Q2_K / Q4_K /
  //  Q5_K parts, which the GEMM requantizes and moe_rg reads as they are. Not measured on other kinds)
  if (k == Kind::XeLPG) d.moe_rg_max = 2048;
  // (the DP4a tile whole although the driver spills it, 2026-12-25: the box's 245K iGPU, Linux 26.44, spills 224 bytes
  //  a thread in IQ4_XS's form; whole against halves, A B B A, bit for bit: Qwen3.6 35B UD-IQ4_XS pp512 296 -> 329,
  //  pp1024 326 -> 370 tok/s; Qwen4 UD-IQ4_XS precise int8 pp512 113 -> 138, pp1024 119 -> 149, fast pp1024 225 -> 277.
  //  The laptop's driver spills nothing there and runs the tile whole already)
  // (Alchemist, the box's A770, Linux xe 26.44, 640 bytes a thread, whole against halves: Qwen3.6 35B UD-IQ4_XS fast
  //  pp512 1,347 / 1,450 -> 1,502 / 1,576, pp1024 1,752 -> 1,944 tok/s, Qwen4 UD-IQ4_XS fast pp1024 882-899 ->
  //  995-1,012, pp2048 and pp4096 equal; the XMX form 8 lanes wide is slower than both)
  if (k == Kind::XeLPG || x8) d.moe_rg_whole = true;
  // (Xe-LPG, 2026-12-19: the laptop's 125H, Qwen4 UD-IQ4_XS fast, --mtp, the code prompt, 256 tokens, the 2-8 rows'
  //  down 8 rows a sub-group instead of 4, in the order 4 8 2 8 2 4: Q4_K moe_down 850 / 720 / 1,052 / 723 / 1,051 /
  //  852 ms, 28.90 / 29.59 / 28.12 / 29.40 / 27.84 / 28.79 tok/s, the same logits. Not the precise mode's two-pass
  //  form: 4 8 8 4 there, moe_down 998 / 1,112 / 1,108 / 1,002 ms, 21.56 / 21.50 / 21.75 / 21.90 tok/s. The other kinds
  //  unmeasured: 4)
  if (k == Kind::XeLPG) d.moe_gr_dn_rows = 8;
  // (Lunar Lake since 2026-12-20: a1ex4's 140V, #128, release 2026.12.20.01, Qwen4 UD-IQ4_XS precise pp4096, plain
  //  X Y Y X plain: 290.8 -> 333.6 tok/s (+14.7 %), moe_gateup 4,331 ms on DP4a -> 1,898 on XMX. Bit for bit:
  //  the laptop, a 2,596-token prompt at chunk 4,096, the logits equal with and without it, on DP4a and on the XMX
  //  kernels with DP4a for DPAS, ARC_XMX_TRY=2)
  d.moe_q2_gemm = k == Kind::XeLPG || x8 || x16;
  // (the down types without mins on the expert tile, ARC_MOE_Q2_DOWN=2: the B-series and Alchemist since 2026-12-23,
  //  the box's B580 and A770, Qwen4 UD-IQ2_XXS precise pp4096 A B B A: +7.6 % / +11.4 %. KL on the B580 0.0080 /
  //  0.0062 against 0.0070 / 0.0066 (prose / code), the same top token 98.0 % pooled against 97.9 %; the A770's
  //  prose 0.0083 against 0.0086: the sums' order only, the operands are moe_rg's. The B60 / B70 extrapolated from
  //  the B580. A Q4_K / Q5_K down stays on moe_rg: =1's form is not a default)
  if (x8 || x16) d.moe_q2_down = 2;
  d.gemv_mt_grf256_from = k == Kind::Xe2HPG ? 15 : 0;
  d.gemv_mt_v_grf256_from = k == Kind::Xe2HPG ? 20 : 0;
  // (the B-series, 2026-12-10, #121: three B60s agree; metalchef1's A B B A of the combination, Qwen4 UD-IQ4_XS
  //  precise, generation +1.6 %. Precise: ARC_MOE_GR_GU=4 + ARC_MOE_RL_DN=4; fast: ARC_MOE_RL_GU=4 + ARC_MOE_RL_DN=4,
  //  not GR_GU=4, whose one-pass form spilled at 128 registers there. One token only (GR_GU's switch also sets the
  //  prompt tiles' rows; this default does not). Bit for bit on the laptop (docs/before-after.md 2026-12-10). From
  //  1,280 threads up only, since 2026-12-13: a Pro B50 (1,024) lost 3.3 % of precise generation (catduckgnaf, #124).
  //  The B570 (1,152) falls on that side too, not measured; a count not known keeps 4.
  //  The fast gate / up by thread count since 2026-12-12: with R 4 a token's launch is 1,024 sub-groups, 0.8 of a
  //  B60's 1,280 threads and 0.5 of a B70's 2,048. Qwen4 UD-Q4_K_XL, moe_gateup over 128 tokens, R 4 against R 1: a
  //  B60 177.7 / 201.6 ms (skipzx-lab, #122), a B70 238 / 168 ms, and 174 / 163 on UD-IQ4_XS (WitcherWanderer, #122).
  //  So R 4 for every type up to 1,280 threads; above, only for the codebook types, as before: unmeasured there)
  if (k == Kind::Xe2HPG) {
    const int precise_rows = threads <= 0 || threads >= 1280 ? 4 : 0;
    d.moe_hc_rl_dn = precise_rows, d.moe_hc_gr_gu_2p = precise_rows, d.moe_hc_rl_gu_1p = 4;
    d.moe_hc_rl_gu_any = threads > 0 && threads <= 1280;
    // (the precise mode at 1,280 threads, since 2026-12-23: gate / up in 2 groups of its 4 rows, the down 8 rows a
    //  sub-group. The box's B580, Qwen4, 256 tokens: UD-IQ4_XS 69.6 -> 70.5 tok/s, UD-IQ2_XXS 73.6 -> 74.7, bit for
    //  bit; the fast mode lost 0.6-0.7 % and keeps its forms. A B60 has the thread count, not measured. A B70 (2,048)
    //  keeps its own: half as many sub-groups fill less of it)
    if (threads == 1280) d.moe_hc_rl_gu_2p = 2, d.moe_hc_gr_dn_2p = 8;
    // (1,024 threads, since 2026-12-24, #262: the precise mode's gate / up 8 rows a sub-group, the down 2 groups of
    //  its rows in both modes. A Pro B50, Qwen4, 256 tokens, precise: UD-IQ2_XXS 53.9 -> 55.5 tok/s, UD-IQ4_XS 46.8 ->
    //  47.5; fast +0.5 / +0.8 %, bit for bit. The fast mode's gate / up keeps its form: 8 rows lost 11 % there)
    if (threads == 1024) d.moe_hc_gr_gu_2p = 8, d.moe_hc_rl_dn = 2;
  }
  // (Lunar and Panther Lake: the B50's rows, whose larger groups leave the fewest sub-groups to fill the threads; the
  //  fast mode's gate / up 4 groups for every type, as on every B-series card of 1,280 threads or fewer)
  if (x16 && xmx_igpu)
    d.moe_hc_gr_gu_2p = 8, d.moe_hc_rl_dn = 2, d.moe_hc_rl_gu_1p = 4, d.moe_hc_rl_gu_any = true;
  // (Alchemist, 2026-12-12, the 27B GSQ IQ3_S tg128, A B B A, #125: 22.80 -> 23.06 tok/s (lact-lab, Windows), 22.52 ->
  //  22.80 (skipzx-lab, Linux), kernels batched as by default. Dense models only: hansong80's
  //  Qwen4 the same either way)
  d.gemv_v_rows = k == Kind::XeHPG ? 2 : 0;
#ifndef _WIN32
  // (Alchemist under Linux, 2026-12-25, an A770, the 27B GSQ IQ3_S, there and back, the same logits: tg128 24.77, 24.63
  //  tok/s -> gemv_rows 2 alone 24.77, 24.86, gv_sgnpop alone 25.01, 25.02, both 25.34, 25.29; pp4096 1,926 -> 1,939
  //  with xw_gu48. Dense models only, checked where each is read, as gemv_v_rows is (gemm_defaults() does not know the
  //  model); Windows not measured)
  if (k == Kind::XeHPG) d.gemv_rows = 2, d.xw_gu48 = true;
  if (x8) d.gv_sgnpop = true;
#endif
  // (2026-12-26, KL-checked: Qwen4's balanced mode with one scale a row, q, K and V rotated, in place of four, so its
  //  prompt attention runs on XMX (attn_fxq). Our B580 and A770, docs/before-after.md; the iGPUs with XMX by
  //  architecture. Without XMX the four stay: nothing there to gain)
  d.kv8r = x8 || x16 ? 3 : 0;
  // (Xe-LPG, 2026-12-19: the laptop's 125H, Qwen4 UD-IQ4_XS fast, --mtp, the code prompt, 256 tokens, gemv_mt at 2 rows
  //  a sub-group at least (ARC_GEMV_MT_ROWS, in the order rule 2 4 2 4 rule): gemm_z (Q5_K, 4,096 rows) 4.69 / 3.45 /
  //  4.25 / 3.44 / 4.30 / 4.68 ms a pass, the shared expert's gate / up / down (Q8_0) 6-9 % faster, 29.27 / 29.44 /
  //  26.76 / 29.80 / 26.98 / 29.03 tok/s; the same logits, one token's too. The other kinds unmeasured: the rule)
  d.gemv_mt_rows = k == Kind::XeLPG ? 2 : 0;
  // (the MTP drafts from the output head's 65,536 most common rows, 2026-12-19: a Pro B70 +9-10 % (#122); the laptop's
  //  125H, Qwen4 UD-IQ4_XS fast, --mtp, 256 tokens, unset 65536 65536 unset: code 31.30 / 37.75 / 37.78 / 33.08 tok/s,
  //  story 19.23 / 22.09 / 22.21 / 20.40; the same text in every run. Lunar Lake since 2026-12-22: a1ex4's 140V, Qwen4
  //  UD-IQ4_XS fast, --mtp, 256 tokens, code 42.3 -> 48.0 tok/s, chat 26.7 -> 30.2, tool call 33.4 -> 40.7, the same
  //  drafts accepted (#128). The 140T / 130T and the B390 / B370 since 2026-12-26 (the user), with drafting about
  //  110 MB (the 35B models; Qwen3.5 9B 210): a 140T +12.6 % in fast mode, +6.7 % in the default one (pengsolaris,
  //  #127), the B390 not measured. Alchemist (2x A770, Windows driver 32.0.101.9261, 2026-12-27): Tiel-Coder-35B-A3B
  //  MTP code 112.1 -> 128.8 tok/s (+14.9 %), story 83.6 -> 92.7 (+10.9 %), Qwen3.8-27B MTP code 47.5 -> 51.1 (+7.7 %),
  //  identical tokens. The other kinds unmeasured: the full head)
  d.mtp_vocab = k == Kind::XeLPG || x8 || x16 ? 65536 : 0;
  // (gdn_state's state rows a sub-group, ARC_GDN_ROWS: 4 doubles its sub-groups, the same bits; 8 on every kind until a
  //  card times 4, 2026-12-19: a B70 ran gdn_state at 25 % of its bandwidth on a 4K prompt, 512 sub-groups, #122)
  d.gdn_rows = 8;
  // (the 140T / 130T, 2026-12-12, A B B A, #127: Qwen4 fast UD-Q4_K_XL 18.38 -> 18.90 tok/s (pengsolaris, Linux),
  //  UD-IQ4_XS about +9.7 % and the 27B GSQ IQ3_S about +5 % (tof06, Windows). Slower on the B-series and a Max)
  d.gemv_grf256 = k == Kind::XeLPGPlus;
  // (Alchemist and the B-series, 2026-12-12, tg128, the switch off / on: an A770's 27B 22.60 / 22.55 -> 23.16 / 23.17
  //  tok/s (lact-lab, #125), a Pro B60's Qwen4 precise 65.57 -> 66.30 (MaineTim, #121). The other B-series cards are
  //  not measured. Off on the iGPUs without XMX: no change on the laptop's 125H)
  d.rope_tab = x8 || x16;
  // (the B-series above 1,280 hardware threads, 2026-12-13: hc_down1 as 2,048 sub-groups a launch instead of 2,176, a
  //  Pro B70's 2,048 threads. Its Qwen4 UD-Q4_K_XL, fast, plain: 100.42 / 100.47 -> 101.35-101.54 tok/s
  //  (WitcherWanderer, #122). Not measured on another kind)
  d.hc_down_wave = k == Kind::Xe2HPG && threads > 1280;
  // (Inkling 2 on Alchemist, 2026-12-12, skipzx-lab's A770, GSQ-RCO IQ3_S, each alternated twice, bit for bit. The
  //  GEMV's window ahead, though the 8-lane cards have no GEMV rules: tg128 after 512 40.00 / 40.09 -> 41.39 / 41.37
  //  tok/s; ARC_GEMV_PF=1 40.36, ARC_GEMV_DEEP=4 / 8 39.17 / 38.09, which spill at 128 registers there. 3 keys at a
  //  time instead of 4: ink_attn_dec after 512 263 -> 231 ms over 128 tokens; 6 spills 1,216 bytes)
  d.ink_gemv_pf = k == Kind::XeHPG ? 1 : d.gemv_pf;
  d.ink_dec_kb = x8 ? 3 : 4;
  // (the attention output's conv in ink_o's epilogue, 2026-12-14, skipzx-lab, the same values bit for bit; tg128,
  //  without / with / with / without: an A770 44.22 / 44.64 / 44.47 / 44.27 tok/s; a Pro B60 54.27 / 54.21 / 54.22 /
  //  54.28, so not on Battlemage. Not measured on another kind)
  d.ink_o_conv = x8;
  // (Inkling's prompt, 2026-12-15, pp4096, skipzx-lab's A770 (#125) and Pro B60 (#121) and the laptop's 125H. The f32
  //  strategy: +3.0 / +2.7 / +4 %, KL-checked. The controller tile's time against 8 x 2: 8 x 3 -10.3 / -15.5 / -10 %,
  //  6 x 4 -5.4 / -19.8 / -9 %, bit for bit. Not measured on another kind)
  if (k == Kind::XeLPG || x8 || x16) {
    d.ink_f32sg = 2;
    d.ink_ctrl_rt = x16 ? 6 : 8, d.ink_ctrl_re = x16 ? 4 : 3;
  }

  // (Inkling's one-token router and sinks with their row read ahead, 2026-12-27, bit for bit. A B580, UD-IQ4_XS, 128
  //  tokens, off / on / on / off: ink_router 44.7 / 27.3 / 27.3 / 44.7 ms, ink_sink 43.0 / 17.9 / 17.9 / 42.8, the
  //  median step 18.2 / 17.9 / 17.8 / 18.3. Every 16-lane XMX kind takes it by architecture. Off on Alchemist: an
  //  A770's ink_router 188 -> 198 ms, ink_sink 85 -> 93; not measured on the kinds without XMX)
  d.ink_f32_ahead = x16;
  // (Inkling's norms and state mixing with fewer barriers, 2026-12-28, bit for bit. UD-IQ4_XS, 128 tokens after 2,048,
  //  in turns: an A770 39.9-40.0 -> 41.6-41.7 tok/s, a B580 45.3 -> 47.2, a 245K's iGPU 11.44 -> 11.56. The iGPUs
  //  with XMX take it by architecture)
  d.ink_sums = k == Kind::XeLPG || x8 || x16;

  // (Inkling's small prompt steps, 2026-12-16, the laptop's 125H, a 2,048-token prompt, 0 / 3 / 3 / 0 / 0 / 3: the
  //  controllers 617-641 -> 152-156 ms, the rows 137-183 -> 65-74 ms, the prompt 245-276 -> 290-300 tok/s)
  // (the B-series and Alchemist the same day, pp4096 A B B A, equal logits: a B70, #122, 2,051 -> 2,163 tok/s, the rows
  //  87 -> 19 ms, the controllers 106 -> 62 ms; an A770, #125, 1,293 -> 1,336 tok/s)
  d.ink_sg = k == Kind::XeLPG || x8 || x16 ? 3 : 0;

  d.w8sb_unroll = e.lanes16;
  d.w8sb_q4k256 = e.lanes16 && k != Kind::Xe3LPG;
  d.w8dec_grf256 = k == Kind::XeHPG || k == Kind::XeLPGPlus;
  // (2026-12-27: the box's A770, Qwen4 UD-IQ2_XXS fast pp4096, 16 / 32 / 64 / 64 / 32 / 16 rows: decode_w8 137.0 /
  //  127.2 / 124.8 / 124.9 / 127.1 / 137.2 ms, the experts' tiles the same. The 140T / 130T by architecture. The other
  //  kinds not measured)
  d.w8_sl_rows = x8 ? 64 : 16;
  d.chunk_grf256 = k == Kind::XeHPG;

  // (2026-12-26, bit for bit: an A770, Qwen4 UD-IQ2_XXS fast, a 4K prompt: moe_gateup 297 -> 234 ms, moe_down
  //  200 -> 113; the 140T / 130T by architecture, not measured. Not on the iGPUs without XMX: a 245K's was 1 and
  //  2.5 % slower with it)
  d.moe_four_seq = x8;
  d.moe_small256 = k == Kind::XeHPG;
  d.moe_small256_chunks = k == Kind::XeLPGPlus;
  d.q2f_fit = k == Kind::XeLPG || k == Kind::XeLPGPlus || k == Kind::Xe2LPG || k == Kind::XeHPG;
  d.moe_rg_grf128 = k == Kind::Xe2LPG;
  d.moe_tiles128 = k == Kind::Xe2LPG;
  // (2026-12-23, #284, bit for bit: hc_upmix on 8-lane int8 DPAS, 128 registers, 0 spill on A770 driver 9261.
  //  On Alchemist with DPAS: Qwen4 UD-IQ4_XS pp4096 fast +1.09 % solo (+5.80 % with hc_down2), precise +0.28 % solo
  //  (+2.81 % with hc_down2), hc_upmix 122 -> 93 ms fast / 117 -> 104 ms precise)
  d.hc_upmix_x8 = x8 && dpas;
  // (2026-12-28, our A770, Qwen4 UD-IQ4_XS, 4K prompts in turns, the same logits: Fast 1,859-1,861 -> 1,867-1,870
  //  tok/s and hc_upmix's 512-byte spill gone; with two passes, Balanced, 1,394-1,397 -> 1,376-1,378, so not there)
  d.hc_upmix_seq = x8 && dpas;
  // (2026-12-28, the median token, the same logits. An A770: Muse Glimmer 40.2 -> 40.0 ms, the 27B GSQ IQ3_S 39.4 ->
  //  39.2; Qwen3.5 9B on a B580 17.0 -> 16.9, on a 245K's iGPU 80.8 -> 80.5. Without the unread rows a 4K prompt of the
  //  27B +0.6-0.9 %, of the 9B on the B580 +0.6 %. The iGPUs with XMX by architecture)
  d.norm_one = k == Kind::XeLPG || x8 || x16;
  // (2026-12-28, bit for bit, tok/s: Qwen3.6 35B an A770 62.9 -> 65.8, a B580 70.7 -> 71.8, a 245K 22.7 -> 23.8;
  //  Nemotron i1-IQ4_XS 29.6 -> 31.0, 42.7 -> 44.6, 17.8 -> 20.9. The kernel alone, ms a matrix, gemv -> gemv_v
  //  at 4 / 2 rows: the 35B's qkv, Q8_0, an A770 0.056 -> 0.052 / 0.047, a B580 0.045 -> 0.045 / 0.044, a 245K
  //  0.233 -> 0.210 / 0.202; Nemotron's ssm_in, IQ4_NL, 0.081 -> 0.050 / 0.052, 0.066 -> 0.055 / 0.049,
  //  0.440 -> 0.268 / 0.275. The iGPUs with XMX by architecture)
  d.gv_regs = k == Kind::XeLPG || x8 || x16;
  d.gv_regs_nl = x16 ? 2 : 4;
  // (2026-12-31, bit for bit, a B580: Nanbeige4.3 Q6_K 47.4 -> 50.7 tok/s, Qwen3.5 9B 59.0 -> 60.4;
  //  docs/before-after.md. A Pro B70 (#122): 68.4 -> 73.2, 83.0 -> 83.5. The other B-series cards, Lunar and Panther
  //  Lake by architecture. Alchemist, and the 140T with it, wait for an A770's run)
  d.gemv_round = (k == Kind::Xe2HPG ? threads > 0 : x16) ? 2 : 0;
  // (2026-12-31, bit for bit, a B580: Nanbeige4.3 Q6_K 50.6 -> 58.0 tok/s, Qwen3.5 9B 60.2 -> 63.7. The other B-series
  //  cards, Lunar and Panther Lake by architecture: 64-byte registers. On the 32-byte ones the form spills)
  d.gemv_q6_first = x16;
  d.h8_rows = !d.norm_one;
  // (2026-12-23, #284's approach on 16 lanes, bit for bit: a B580's Qwen4 pp4096, UD-IQ2_XXS / UD-IQ4_XS: hc_upmix fast
  //  127.7 -> 70.5 / 114.3 -> 67.0 ms, precise 101.7 -> 70.1 / 97.2 -> 67.8 ms. The B-series; Lunar Lake
  //  and Panther Lake by architecture)
  d.hc_upmix_2d = x16 && dpas;
  // (2026-12-27, bit for bit: Inkling 2 Mini's NVFP4 expert tiles on XMX. A B580's 4K prompt: docs/before-after.md;
  //  Lunar Lake and Panther Lake by architecture)
  d.ink_q16_xmx = x16 && dpas;
  // (2026-12-27, bit for bit: an A770's Inkling 4K prompt, ink_mix 150 -> 90 ms; a B580 99 -> 105, off there. The 140T
  //  by architecture)
  d.ink_mix_batch = x8;
  // (Qwen4's one-token mixers in their faster forms since 2026-12-25. The B-series, generation: a B70 +2.0-2.7 %
  //  (#299), a B60 +2.5-3.5 % and a B50 +0.6-1.8 % (#302), a B580 +1.8-2.2 % on Windows (#302) and Linux. Alchemist
  //  with hc_up1's form alone: an A770 +0.2-0.9 %; hc_down1's spills there, -2.1 to -2.9 % (#125). The prompt's mixer
  //  norm in one loop: a B60 +1.2 %, a B580 +0.4-0.9 %, a B50 +0.4 % (#302), a B70 +0.2-0.5 % (#122))
  if (x16 && dpas) d.hc_dec = 3, d.hc_cnorm_ilp = true;
  if (x8) d.hc_dec = 2;
  // (2027-01-01, #295, bit for bit: hc_down1 with 4-float SLM reads and a 2-barrier one-row RMS, -DHC_XT4, 0 spill
  //  on dg2-g10 driver 9261 and ocloc 2026.2. Alchemist: pp_kit hc q8s -4.6 % at 1 row, -6.7 % at 2, -19.3 % at 4,
  //  -38.9 % at 8; Flash Next --mtp and Qwen4 in docs/before-after.md. Arc 140T / 130T on by architecture: not timed.
  //  iGPUs without XMX off until timed on a Core Ultra 5 245K)
  d.hc_down_xt4 = x8;
  // (the W8 decode with its header first and none for experts without tokens, since 2026-12-25, bit for bit. 4K
  //  prompts: an A770 Qwen4 fast +1.2-2.1 % and Tiel-Coder +3.4 % (#125), a B70 +2.6-4.4 % (#304), a B580 +1.5 %
  //  (#302); level where the one-scale experts leave it nothing to do)
  if (x8 || x16) d.w8_fast = 3;
  // (2026-12-19, bit for bit: hc_down's two passes in one launch. A B70's 4K prompt ran hc_down as 160 launches of
  //  0.22 ms, 35 % of its bandwidth and 23 % of XMX (#122). Off on every other kind until measured; the 140T measured
  //  it slower: hc_down 10.0 -> 6.0 GB/s, +32 % time on its DP4a (pengsolaris, #127, 2026-12-19).
  //  Alchemist since 2026-12-23 (#284): 8-lane DPAS sequential pass 0 -> 1, 0 spill at 256 GRF, bit for bit; A770
  //  Qwen4 UD-IQ4_XS pp4096 fast +4.04 %, precise +2.15 %, hc_down 252 -> 173 ms)
  d.hc_down2 = x8 && dpas;
  // (2026-12-19, bit for bit: one token's expert gate / up with its K loop unrolled, the loads ahead. A B70 ran it
  //  at 52 % of its bandwidth, 1.31 ms of a 10.8 ms token after 16K (#122). On on Xe-LPG: the laptop's 125H gate /
  //  up -4.0 %, down -6.3 % a launch, generation +1.0 %; the other kinds until measured)
  d.moe_t1_ahead = k == Kind::XeLPG;
  // (2026-12-25, bit for bit: a verification pass's expert work-groups take two row groups in turn, their decode
  //  tables staged once, in tiles of 4 slots. An A770's Qwen4 UD-IQ2_XXS precise with DFlash2: a check 35.8 -> 34.8 ms
  //  on code, 44.9 -> 43.2 on a long prompt, prose level. A B580: 34.2 -> 32.7 ms on a long prompt, 21.5 -> 20.5 on
  //  prose; the other kinds until measured)
  if (x8 || x16) d.moe_rl_gu_rows = d.moe_rl_dn_rows = 2, d.moe_tm_rows = 4;
  // (2026-12-25, the text the same: DFlash2 on Qwen4 stops at a path probability of 0.5, not 0.3, so fewer rows that
  //  the check rejects. UD-IQ2_XXS precise, tok/s on code / prose / a long prompt: an A770 98.4 -> 101.8 / 61.2 ->
  //  62.0 / 111.4 -> 109.7, a B580 109.0 -> 117.3 / 79.6 -> 81.8 / 115.1 -> 118.5; the other kinds until measured)
  if (x8 || x16) d.dfl_min_p = 0.5;
  // (2026-12-19, bit for bit: qsa_select's histograms counted in runs and its bins found by a scan. A B70 spent
  //  0.56 ms of a 10.8 ms token in it after a 16K prompt, one work-group a layer (#122); the laptop's 125H at
  //  29K: 68.3 -> 30.7 ms / 64 tokens, generation +1.7 %. On every kind: the same mask, one work-group anywhere)
  d.qsa_scan = true;
  // (2026-12-19, bit for bit: hc_up1 writes a token's int8 rows itself, one launch fewer a mixer (81 a Qwen4 token).
  //  A B70 spent 17.6 us a mixer in 3 launches, a near-empty kernel ~3.8 us there (#122). On on Xe-LPG: the laptop's
  //  125H hc_up1 + quant -6.4 %, generation +1.8 %. On on the B-series: a B70's hc_up1 + quant 87.6 -> 73.1 ms,
  //  tg after 16K +1.1 % (WitcherWanderer, #122, .04); the other kinds until measured)
  //  Alchemist since 2026-12-22: lact-lab's A770, generation +1.7 % (Windows, #125)
  d.hc_up1_quant = k == Kind::XeLPG || x8 || x16;
  // (2026-12-24, bit for bit: the mixers' Q6_K rows in 224 bytes a superblock, not 320. An A770: hc_up1 11.8 ->
  //  9.7-9.8 us, generation +0.7 % fast / +1.0 % in the default mode, the prompt -0.1 %, 60 MiB back to the expert
  //  cache. A 245K's Xe-LPG: hc_up1 36.8 -> 38.6 us, so off there; the other kinds until measured)
  d.hc_q6s = x8;
  d.ze_unordered = ze_unordered_default(k);
  // (2026-12-19, bit for bit: the lean expert tile reads the next step's activation rows before this step's DPAS. A
  //  B70's gate tile ran at 16.7 % of XMX in the kit, each DPAS pair waiting on rows read ~25 instructions earlier
  //  (ocloc 26.40). Off until the kit's line is measured. On on Xe3-LPG since 2026-12-20, with the lean tile at 128
  //  registers: the B390's `pp_kit moe` (n005, Linux, #126), ms a launch, today's tile at 128 -> a + b ahead at 128:
  //  gate per 32 2.65 -> 1.83, down per 32 3.63 -> 2.78, gate per 16 3.73 -> 2.18, up situ per 16 4.70 -> 2.66; the
  //  engine's prompt time for n005 to measure)
  d.moe_tile_ahead = k == Kind::Xe3LPG;
  // (2026-12-19, bit for bit: hc_down at 128 registers, twice the threads, the other products at 256. On on the 140T:
  //  Qwen4 fast pp4096 622 / 637 -> 653.6 / 653.5 tok/s, +2.7 % (pengsolaris, #127); the other kinds until measured)
  d.hc_down_grf128 = k == Kind::XeLPGPlus;
  // (2026-12-19, bit for bit: moe_t1_ahead for the Q4_K expert matrices alone. On on the B-series: a B70's UD-Q4_K_XL
  //  Q4_K gate / up 93.7 -> 74.9 ms (-20 %), but its Q5_K down 33.4 -> 35.1 ms (+5 %) and Q5_K gate / up flat
  //  (WitcherWanderer, #122, .04). Xe-LPG keeps every type, moe_t1_ahead: the laptop gained on both)
  d.moe_t1_ahead_q4k = x16;
  // (2026-12-19, bit for bit: the lean tile's rows a step ahead on the per-16 gate / up alone. On on the B-series:
  //  pp_kit moe on a B70, per-16 gate 0.817 -> 0.761 ms, up 1.103 -> 1.057; the per-32 gate 0.624 -> 0.666 and the
  //  per-16 down 0.850 -> 0.943 lost (WitcherWanderer, #122, .04))
  d.moe_tile_ahead_gu16 = k == Kind::Xe2HPG || k == Kind::Xe2LPG;  // (Xe3-LPG: every tile, moe_tile_ahead)
  // (2026-12-19, bit for bit: the down's lean tile with 2D block reads, c + b. On on the B-series: pp_kit moe on a B70,
  //  0.771 against a + b's 0.794 ms and 0.824 against 0.850 in its two sections (WitcherWanderer, #122, .04))
  // (the B390 since 2026-12-26: n005's kit, #126, the per-16 down that takes the lean tile 3.02 -> 2.95 ms; the per-32
  //  one, which does not by default, 2.78 -> 2.95)
  d.moe_lean_dn2d = x16;
  // (bit for bit: two A770s +2.3-5.5 % with MTP on the 35B MoE models, #228; on the B-series since 2026-12-22, two
  //  Pro B70s with Qwen4 --mtp, 256 tokens, off / on / on / off: 172.6 / 177.6 / 177.7 / 173.8 tok/s (Chief-Parrott)
  //  and 167.0 / 168.9 / 169.3 / 167.8 (WitcherWanderer), the same text and drafts, #122)
  d.mt_stack = x8 || x16;
  // (2026-12-30, bit for bit: no asc_transpose launch in passes of 2-8 rows; prompt chunks keep it. A Pro B60,
  //  NemoChonk UD-IQ2_XXS, 2-8 chats, on / off / off / on: moe_gateup -0.7 to -1.5 %, #357. The iGPUs with 16-lane
  //  XMX by architecture; the other kinds not measured)
  d.moe_asct_small = !x16;
  // (2026-12-30, bit for bit, no memory: NemoChonk UD-Q4_K_XL, all four Q8_0, four Pro B50s and a B60, layer split, off
  //  / on / on / off: 25.61 / 26.84 / 26.89 / 25.99 tok/s, #356. The iGPUs with 16-lane XMX by architecture; the other
  //  kinds not measured)
  d.streams_qz = x16;
  // (2026-12-27, not bit for bit, the sum's order is a prompt row's: NemoChonk on four B50s and a B60, layer split, a
  //  plain token 35.0-35.3 -> 33.5 ms on prose, 35.7-35.9 -> 34.0-34.3 on code; KL to f32 at most 0.0025 on three
  //  texts, before 0.0024. The iGPUs with 16-lane XMX by architecture; the other kinds until measured)
  d.stream_row_wg = x16;
  // (2026-12-28, bit for bit: NemoChonk, a block a token, on four B50s and a B60, layer split, off / on. After 18,785
  //  tokens a plain token 36.2 -> 35.9 ms but a drafted pass 45.4 -> 45.8; after 34,820 36.8 -> 36.1 and 46.7 -> 45.6;
  //  after 134,787 46.6 -> 38.0 and 57.1 -> 52.4. So from 32,768. The iGPUs with 16-lane XMX by architecture; the
  //  other kinds until measured)
  d.qsa_par_from = x16 ? 32768 : 0;
  // (2026-12-20, bit for bit: 32-token tiles for the DP4a products of f32 activations. On on the 140T: its kernel kit
  //  (pengsolaris, #127, Qwen4 UD-Q4_K_XL, chunk 4096, Linux), against 16 tokens: gemm_qkv -7.6 %, gemm_q -7.0 %,
  //  gemm_z -9.9 %, gemm_ssm_out -10.0 %, gemm_o -11.7 %, gemm_v -8.9 %, qsa_ix -3.5 %, ~180 ms of a 12,917 ms pass.
  //  The small products are mixed with no shape to tell them apart (gemm_up_sh -12.4 % and gemm_gate_sh +10.1 % have
  //  the same shape, gemm_v and gemm_k +7.2 % too), together about even: all take it. hc_up (not ACT32, +9 %) and
  //  hc_down (its own 128-register form) keep 16. The 140T preset's forms (Qwen dense) keep theirs; the other kinds
  //  until measured)
  d.tile_tm_act32 = k == Kind::XeLPGPlus ? 32 : 0;

  // (2026-12-20, bit for bit: a verification pass's GDN gates fused, no copies back. Alchemist: lact-lab's A770s
  //  (#223, Windows, ARC_BATCH=64), generation with MTP +15 to +31 % (Qwen3.5 9B code 77.3 -> 91.7 tok/s, the 27B
  //  42.1 -> 48.4, two A770s Qwen4 35B fast 64.8 -> 80.3), the same logits on eight setups (one GPU, both splits).
  //  On the 140T too: pengsolaris (#127, Linux, Qwen4 UD-Q4_K_XL precise, --mtp --n 128, A B B A) 19.03 -> 20.22
  //  tok/s, +6.3 %, the same output. The other kinds until their owners' runs (#121, #125, #131))
  d.gdn_spec_fuse = k == Kind::XeHPG || k == Kind::XeLPGPlus;

  // (two A770s: +5.5-6.6 % Qwen4 precise MTP, 0 spills, #241; Xe-LPG without XMX: a Core Ultra 5 245K's iGPU, Qwen4
  //  UD-IQ2_XXS and UD-IQ4_XS with MTP +9 to +11 %, the same text, 2026-12-26)
  d.gemv_mt_q2f = x8 || k == Kind::XeLPG;

  // (2026-12-26: Xe-LPG at any row count, as measured on a Core Ultra 5 245K's iGPU, A B B A: generation of the 9B
  //  +24 %, the 4B +11 %; KL as before; the 27B, two rows a sub-group, not slower)
  // (Alchemist and the 140T: off since 2026-12-27. One token gained up to 3 % there (#125), but 2-8 rows must round as
  //  one row does, and with this step 3-4 of them, a check of drafts or several chats, are 4-5 % slower on an A770)
  d.gemv_pair64 = k == Kind::XeLPG ? 1 : 0;
  return d;
}

}  // namespace gemm
