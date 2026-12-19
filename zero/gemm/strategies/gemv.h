// A part of class Engine (zero/engine.h), included inside the class body by zero/gemm/layer.h: the GEMV strategies of
// the shared GEMM layer (docs/design-shared-gemm.md 3.3 `gemv`, `gemv_mt`; docs/design-qwen4.md section 2 item 2).
// Everything that decides and runs a dense matrix's GEMV is here, in this order:
//  - the switches and per-GPU-kind rules the plan reads (the register file, the reads ahead, rows by the GPU's thread
//    count, the small work-groups, the sign table), moved from zero/xe2/engine_xe2.h, each read once;
//  - the rows per sub-group by weight type (gemv_v_ok, gemv_v_rows, gemv1_rows) and split-K (gemv_splitk);
//  - gate and up in one launch (gemv_gu, ARC_GEMV_GU);
//  - the planner's two GEMV picks (plan_gemv: one token; plan_gemv_mt: 2-8 rows), which store their values in
//    gemm::GemvParams / GemvMtParams;
//  - the route functions that only read the plan (mm_gemv, mm_gemv_mt).
// Moved unchanged from zero/engine.h, zero/gemm/layer.h and zero/xe2/engine_xe2.h (2026-12-05): the same kernels,
// options and launches, bit for bit; the names lost their xe2_ prefix (they serve every GPU kind).
// ARC_GEMV_GRF=256: the single-token GEMV with the large register file; =128: the fused two-pass GEMV's 256 on 8-lane
// GPUs off too (plan_gemv)
// (2026-11-08: the GEMV switches act wherever they are set, not only with xe2_ on: the 140T keeps DP4a for prompts,
//  so xe2_ is off there, and its owner's generation runs had them silently ignored. Unset, nothing changes)
std::string gemv_grf_opt() const {
  static const std::string g = grf_env("ARC_GEMV_GRF");
  return g;
}
// (whether it is on: the switch where set, else the kind's, GpuDefaults::gemv_grf256: the 140T / 130T)
bool gemv_grf256() const {
  static const bool set = getenv("ARC_GEMV_GRF") != nullptr, on = !gemv_grf_opt().empty();
  return set ? on : gemm_defaults().gemv_grf256;
}
// ARC_GEMV_PF=1: the single-token GEMV (gemv, codebook / K types) issues every row's reads of a step before decoding
// the first (GROWS x more loads in flight: a B60's GEMV reached ~55 % of its bandwidth; QUEUE F31.4). Bit-identical
// On by default on discrete cards since 2026-11-08 for dense models: a Pro B60's 27B 22.39 -> 23.11 and 22.33 ->
// 23.08 tok/s in two runs (issue #4); 2026-11-09, package 2c132a9: 27B 23.21 with it, 22.45 without. Not for MoE
// models from 2026-11-09 to 11-12: the same run's 35B 78.77 with it, 85.15 without (+8 %; 2026-11-06 it was 84.08 /
// 83.88). MoE models too again since 2026-11-12: on package fffaf1a (the small work-groups off again, the code of
// today) the 35B 88.91 with it, 79.93 without (+11 %; the 27B 23.72 with, 22.46 without), issue #4.
// iGPUs keep it off (the 125H 8 % slower, a 140T 1-2 %). ARC_GEMV_PF=0 / 1
// ARC_GEMV_DB=1 (2026-11-15): gemv's window reads one window ahead instead (decode.cl -DGEMV_DB), in place of the
// prefetch; bit-identical. Not with ARC_GV_PROBE. On by default where the prefetch was (discrete cards) since
// 2026-11-15: a Pro B70's 27B 31.88 / 31.90 / 31.84 -> 32.25 / 32.32 / 32.32 tok/s in three alternated rounds (+1.4 %;
// median step 31.2 -> 30.8 ms), logits identical (joshdev-de, issue #27, 6466672). Dense models only: the MoE models' gains of the prefetch (the 35B +11 % on a B60) are not measured with it. ARC_GEMV_DB=0: the prefetch
// (decided once per engine: it is on every GEMV's path, and its getenv calls take the C runtime's lock, which a
//  split model's shard threads share; issue #4, 2026-11-21)
// ARC_GEMV_DEEP=D (2..16, 2026-11-22, opt-in): D windows in flight instead of GEMV_DB's one (decode.cl -DGEMV_DEEP),
// in place of DB and PF, on any GPU; bit-identical. With ARC_GV_PROBE=1 too (the reads' ceiling a D gives). The Pro
// B65's GEMVs read ~220 bytes a sub-group in flight, gpu_bench's read kernel 2 KB (issue #47)
mutable int gemv_pf_kind_ = -1;  // 0 none, 1 -DGEMV_DB, 2 -DGEMV_PF, 3 -DGEMV_DEEP=D
// (the kind's build option; the shared layer's plan carries the kind, gemm::GemvParams::pf)
static const std::string& gemv_pf_def(int kind) {
  static const int deep = getenv("ARC_GEMV_DEEP") ? atoi(getenv("ARC_GEMV_DEEP")) : 0;
  static const std::string defs[4] = {std::string(), std::string(" -DGEMV_DB"), std::string(" -DGEMV_PF"),
                                      " -DGEMV_DEEP=" + std::to_string(std::clamp(deep, 2, 16))};
  return defs[kind < 0 || kind > 3 ? 0 : kind];
}
const std::string& gemv_pf_opt() const { return gemv_pf_def(gemv_pf_kind()); }
int gemv_pf_kind() const {
  static const int deep = getenv("ARC_GEMV_DEEP") ? atoi(getenv("ARC_GEMV_DEEP")) : 0;
  static const bool probe2 = getenv("ARC_GV_PROBE") && atoi(getenv("ARC_GV_PROBE")) == 2;
  if (gemv_pf_kind_ < 0 && deep >= 2 && !probe2) gemv_pf_kind_ = 3;
  if (gemv_pf_kind_ < 0) {
    // (the kind's default: 1 the window ahead (dense), 2 the prefetch (MoE) on the cards with the GEMV rules, else 0;
    //  zero/gemm/kind_defaults.h)
    const auto kd = gemm::defaults_for(gemm_kind(), cl_.xmx, (int)zrt::hw_threads(), hp.n_expert > 0);
    const int def = hp.inkling ? kd.ink_gemv_pf : kd.gemv_pf;
    static const int dbe = getenv("ARC_GEMV_DB") ? (atoi(getenv("ARC_GEMV_DB")) != 0 ? 1 : 0) : -1;
    static const bool probe = getenv("ARC_GV_PROBE") != nullptr, pf_set = getenv("ARC_GEMV_PF") != nullptr;
    const bool db = !probe && (dbe < 0 ? (def == 1 && !pf_set) : dbe == 1);
    static const int pf = getenv("ARC_GEMV_PF") ? (atoi(getenv("ARC_GEMV_PF")) != 0 ? 1 : 0) : -1;
    const bool on = pf < 0 ? def != 0 : pf == 1;
    gemv_pf_kind_ = db ? 1 : on ? 2 : 0;
  }
  return gemv_pf_kind_;
}
// ARC_GV_SGNPOP=1 (2026-11-22, opt-in): the GEMVs' sign table computed, not read (decode.cl -DGV_SGNPOP: the 7-bit
// index with its parity as bit 7, as ksigns_iq2xs holds it), for the codebook types (IQ2_XXS / IQ2_XS / IQ3_XXS);
// bit-identical. A B60's IQ3_XXS gate in bench/gemv_bench: 0.122 -> 0.113 ms a matrix at best (issue #57)
static const std::string& gv_sgn_def() {
  static const std::string s = getenv("ARC_GV_SGNPOP") && atoi(getenv("ARC_GV_SGNPOP")) != 0 ? " -DGV_SGNPOP" : "";
  return s;
}
// ARC_GV_WORDS=1 (2026-12-07, opt-in): plain IQ3_S's decode reads its superblock as 32-bit words, not bytes
// (decode.cl -DGV_WORDS); bit-identical. GPUs with 16-lane sub-groups only (Xe2 / Xe3: gemv's hot loop 250 -> 224
// instructions at 1 row, 900 -> 790 at 4 with ocloc 26.24; it costs on the 8-lane GPUs, so it is not passed there)
std::string gv_words_def(const GpuWeight& w) const {
  static const bool on = getenv("ARC_GV_WORDS") && atoi(getenv("ARC_GV_WORDS")) != 0;
  return on && !cl_.sg8 && w.type == GGML_IQ3_S && !w.iq3t ? " -DGV_WORDS" : "";
}
// ARC_GV_SGNMASK=1 (2026-12-07, opt-in): gemv_v / gemv_mt_v of the codebook types with signs (IQ2_XXS / IQ2_XS / IQ2_S /
// IQ3_XXS / IQ3_S) take each 32-block's byte masks from a table in local memory (decode.cl -DSGN_MASKS: 128 or 256
// entries of two words, built with the codebook) instead of making them with multiplies; the same masks, so
// bit-identical. ocloc 26.24, hot loops: bmg-g31 IQ3_XXS 178 -> 134 instructions at 1 row, 602 -> 424 at 4, IQ2_XXS
// 559 -> 379, IQ3_S 189 -> 170; dg2-g10 and mtl IQ3_XXS 179 -> 146, IQ3_S 221 -> 179. Costs 1-2 KB more local memory
// a work-group. Also gemv (the window path) for plain IQ3_S (2026-12-07: decode32's IQ3_S signs from a 256 x 2 table,
// decode.cl IQ3S_SIGNS; bmg-g31 -DGEMV_DB 240 -> 207 at 1 row, 860 -> 725 at 4, dg2-g10 220 / 788 -> 196 / 669); not
// tiled IQ3_S (ARC_IQ3S_TILE), whose decode keeps its multiplies
std::string gv_mask_def(const GpuWeight& w, bool vk) const {
  static const bool on = getenv("ARC_GV_SGNMASK") && atoi(getenv("ARC_GV_SGNMASK")) != 0;
  const bool t = w.type == GGML_IQ2_XXS || w.type == GGML_IQ2_XS || w.type == GGML_IQ2_S || w.type == GGML_IQ3_XXS ||
                 w.type == GGML_IQ3_S;
  const bool window = !vk && w.type == GGML_IQ3_S && !w.iq3t;
  return on && ((vk && t) || window) ? " -DSGN_MASKS" : "";
}
// ARC_GV_DEEP=D (2..16, 2026-12-07, opt-in): gemv_v of IQ3_XXS (a 27B's gate) reads D blocks ahead in a ring of
// registers instead of reading each block just before its decode (decode.cl -DGV_DEEP); bit-identical. For the B60's
// one-token GEMVs (#121): gemv_v has no reads ahead at all, so its gate kept ~200 bytes a sub-group in flight. Not the
// fused two-pass GEMV (its form spilled even with 256 registers on mtl-h / dg2-g10 at 16). 256 registers where the
// 128 form spills (plan_gemv)
static int gv_deep(const GpuWeight& w, bool vk) {  // (the ring's depth for this weight's gemv_v, 0 none)
  static const int d = getenv("ARC_GV_DEEP") ? atoi(getenv("ARC_GV_DEEP")) : 0;
  return d >= 2 && vk && w.type == GGML_IQ3_XXS ? std::min(d, 16) : 0;
}
std::string gv_deep_def(const GpuWeight& w, bool vk) const {
  const int d = gv_deep(w, vk);
  return d ? " -DGV_DEEP=" + std::to_string(d) : std::string();
}
// ARC_GEMV_WIDE=1 / 2 (2026-12-07, opt-in): gemv of plain IQ3_S (a 27B's up / down) reads a row's two steps in three
// wide block reads, every row's at once (=2: the next two steps' too), in place of the window ahead (ARC_GEMV_DB) or
// the prefetch (decode.cl -DGEMV_WIDE); bit-identical. Not tiled IQ3_S, the probes, split-K or the fused two-pass
// GEMV (its =2 spilled 95 scratch messages on bmg-g21 at 128). 256 registers where the 128 form spills (plan_gemv).
// 0 where it is off
int gemv_wide(const GpuWeight& w) const {
  static const int e = getenv("ARC_GEMV_WIDE") ? atoi(getenv("ARC_GEMV_WIDE")) : 0;
  static const bool probe = getenv("ARC_GV_PROBE") != nullptr;
  return e >= 1 && e <= 2 && !probe && w.type == GGML_IQ3_S && !w.iq3t ? e : 0;
}
// ARC_GEMV_WAVE (2026-11-15): the single-token GEMV's rows per sub-group (gemv and gemv_v) by the GPU's thread
// count T (EUs x threads per EU: a Pro B70 2,048, a B60 1,280) instead of by type: a matrix of T < N <= 4T rows takes
// 4 rows a sub-group (its N / 4 sub-groups in one round of the GPU's threads), N > 4T one row (many rounds, so the
// last, part-filled one costs little); N <= T and the output heads (N > 65,536) as before. The rule by type gave a
// 27B's 5,120-row matrices (down, ssm_out, o) 2 rows on gemv and on IQ4_XS (2,560 sub-groups: 1.25 rounds on a B70,
// the second a quarter full) and its 17,408-row gate / up 4 on gemv's types and the codebook types (2.1 rounds).
// A Pro B70 (joshdev-de, issue #27), 27B IQ3_S generation 32.3 -> 35.2 tok/s, Q4_K_M 26.0 -> 27.8. Bit-identical: a
// row's sums do not depend on which sub-group computes it. Discrete cards only (iGPUs unchanged); with several GPUs
// the count of the first one asked. ARC_GEMV_WAVE=0: off; =1: on on any GPU. ARC_GVROWS (one count for gemv_v's
// types, a test) turns it off
mutable int gemv_threads_ = -1;
int gemv_threads() const {  // (the GPU's thread count where ARC_GEMV_WAVE is on, else 0)
  if (gemv_threads_ < 0) {
    static const int e = getenv("ARC_GEMV_WAVE") ? (atoi(getenv("ARC_GEMV_WAVE")) != 0 ? 1 : 0) : -1;
    const bool on = e < 0 ? gemm_defaults().gemv_wave : e == 1;  // (the kind's entry: the cards with the GEMV rules)
    gemv_threads_ = on ? (int)zrt::hw_threads() : 0;
  }
  return gemv_threads_;
}
int gemv_rows_by_threads(const GpuWeight& w, int rows) const {
  static const bool fixed = getenv("ARC_GVROWS") != nullptr;
  static const bool wave_set = getenv("ARC_GEMV_WAVE") != nullptr;
  // (a Max: one row, as ARC_GVROWS=1, see xehpc_on; 1,280 threads or fewer: by type, see xe2_t1280. Both from the
  //  kind's entry, t1_by_type: -1 a Max, 1 a B-series card of 1,280 threads or fewer)
  const int tb = gemm_defaults().t1_by_type;
  const int t = fixed || tb < 0 || (!wave_set && tb > 0) ? 0 : gemv_threads();
  if (t <= 0 || w.N <= t || w.N > 65536) return rows;
  return w.N <= 4 * t ? 4 : 1;
}
// ARC_GEMV_WAVE for 2-8 tokens (gemv_mt / gemv_mt_v: MTP verification, 2026-11-15): rows per sub-group 3, 4 or 5,
// whichever fills the last round of the GPU's T threads best (sub-groups ceil(N / rows), filled share = sub-groups /
// (rounds x T)); where 4 rows take one round or less (N <= 4T), 4 up to 5 tokens and 3 from 6 (8 tokens' sums need
// more registers a row). 27B on a Pro B70 (T = 2,048): qkv 10,240 rows 5 (2,048 sub-groups, one full round; 2 or 4
// gave 1.25 / 2.5), q 12,288 rows 3 (4,096: two full rounds), gate / up 17,408 rows 3 (5,803: 2.83 rounds, against
// 2.1 at 4 and 1.7 at 5), 5,120 / 6,144 rows 4 or 3; the rule by type gave 2 or 4. Measured per matrix height in the
// GPU profile with every height at one count (3, 5 and 8 tokens): 6 rows and more were slower everywhere (registers).
// MTP with 4 drafts 58.9 -> 61.7 tok/s (code prompt, 200 tokens). Bit-identical (a row's sums do not depend on its
// sub-group). Not for N <= T (k / v, 1,024 rows: 3-5 rows were much slower there), the heads, Q6_K (1 row, untested)
// or the fused two-pass GEMV (twice the tokens' registers, untested). ARC_GEMV_WAVE_MT=0: off (the single-token
// part stays); ARC_GEMV_WAVE=0 turns off both
int gemv_mt_rows_by_threads(const GpuWeight& w, int ntok, int rows, bool fused) const {
  static const bool off = getenv("ARC_GEMV_WAVE_MT") && atoi(getenv("ARC_GEMV_WAVE_MT")) == 0;
  const int t = off ? 0 : gemv_threads();
  if (t <= 0 || fused || w.type == GGML_Q6_K || w.N <= t || w.N > 65536) return rows;
  if ((w.N + 3) / 4 <= t) return ntok >= 6 ? 3 : 4;
  int best = rows;
  double bf = -1;
  for (int r = 3; r <= 5; ++r) {
    const long sg = (w.N + r - 1) / r, rounds = (sg + t - 1) / t;
    const double f = (double)sg / ((double)rounds * t);
    if (f > bf + 1e-9) bf = f, best = r;
  }
  return best;
}
// ARC_GEMV_SMALL_WG: the single-token GEMV (gemv) of a matrix with few rows, at most 512 sub-groups (DeltaNet's
// alpha / beta projection, 96 rows; MoE routers, 256-512 rows), in work-groups of 4 sub-groups instead of 16, so
// they spread over more Xe cores: a Pro B60's 27B ran gemm_ab's 96 rows in 6 work-groups at 60 GB/s, 14 % of its
// bandwidth (issue #4, 2026-11-09). Each row's sums are the same: bit-identical. On by default on discrete cards from 2026-11-10;
// off again since 2026-11-12 (issue #4, package 18acafc, a Pro B60, best of 2): the 27B gained nothing (23.52 on,
// 23.57 off; 23.72 / 23.71 on 97d225b), and the 35B lost 30 % (55.85 on, 80.35 off; with ARC_GEMV_PF=1 79.12, so
// only the plain gemv's 64-item work-groups were slow there). iGPUs: 256 as always. ARC_GEMV_SMALL_WG=1 forces it
size_t gemv_wg(size_t subgroups) const {
  static const bool on = getenv("ARC_GEMV_SMALL_WG") && atoi(getenv("ARC_GEMV_SMALL_WG")) != 0;
  return on && subgroups <= 512 ? 64 : 256;
}
// the 2-8 token GEMV (gemv_mt / gemv_mt_v: MTP and DFlash2 verification, batched slots) with the default register
// file (128) on discrete cards: a Pro B60's 27B MTP went 43.3 -> 47.1 tok/s (issue #4, 2026-11-02); ARC_GEMV_MT_GRF=256
// as before. The iGPUs keep 256 (the 125H forced to 128: 27B MTP 11.78 -> 9.57 tok/s, 2026-11-03)
std::string gemv_mt_grf_opt() const {
  return gemv_mt_grf256() ? std::string("-cl-intel-256-GRF-per-thread ") : std::string();
}
// (the same as a flag: the shared layer's plan, gemm::GemvMtParams::grf256, with no string a call. Per engine, not
//  once: a split's GPUs may differ)
bool gemv_mt_grf256() const {
  static const std::string e = getenv("ARC_GEMV_MT_GRF") ? getenv("ARC_GEMV_MT_GRF") : "";
  if (e == "128") return false;  // (asked for: any GPU, for its owner's sweep)
  return !(gemm_grf128() && e != "256");
}

// gemv_v / gemv_mt_v (zero/kernels/decode.cl: weights loaded straight into registers, bit-identical to gemv): for IQ4_XS,
// whose codebook decoding made gemv compute-bound, and Q6_K output heads; other types are as fast or faster in gemv.
static bool gemv_v_ok(const GpuWeight& w) {
  // (measured per type with bench/gemv_bench on the regrouped GPU forms; IQ3_S stays faster in gemv)
  return (w.type == GGML_IQ4_XS || w.type == GGML_Q4_0 || w.type == GGML_IQ3_XXS || w.type == GGML_IQ2_XXS ||
                  w.type == GGML_IQ2_XS || w.type == GGML_IQ2_S || w.type == GGML_IQ1_M || w.type == GGML_IQ1_S || w.type == GGML_Q6_K);
  // (Q6_K: every matrix, not only output heads: 27B MTP block FFN 63-67 -> 71-77 GB/s, attn_output 0.41 -> 0.34 ms,
  //  eh_proj 0.78 -> 0.61 ms; tiny matrices equal; 16 Oct)
}
int gemv_v_rows(const GpuWeight& w) const {
  // (tuning; 1-8 rows a sub-group. Audit 2026-11-12 #8: a negative value or one above the matrix's rows gave a grid
  //  of 0 and a launch skipped without a word, the output left as it was: such values are ignored, with a note)
  static const int force_env = [] {
    const int v = getenv("ARC_GVROWS") ? atoi(getenv("ARC_GVROWS")) : 0;
    if (v < 0 || v > 8) zlog::eprintf("inferzero: ARC_GVROWS=%d ignored (1-8)\n", v);
    return v >= 1 && v <= 8 ? v : 0;
  }();
  // (a Data Center GPU Max: one row, as ARC_GVROWS=1; see xehpc_on in zero/xe2/engine_xe2.h)
  static const bool gv_set = getenv("ARC_GVROWS") != nullptr;  // (once: this runs at every GEMV launch)
  const int force = force_env ? force_env : !gv_set && xehpc_on() ? 1 : 0;
  // (a per-type rule tuned on single matrices repeated in bench/gemv_bench, e.g. IQ4_XS one row, IQ3_XXS four,
  // was no faster in the model, where each matrix streams once: 4.68 / 4.67 / 4.79 vs 4.68 / 4.51 / 4.65 tok/s)
  if (force && force <= w.N) return force;
  // codebook types (IQ1 / IQ2 / IQ3_XXS) 4 rows where the others take 2: 27B (mostly these types in the FFN) 181.8 ->
  // 179.2 ms a token, every one of 4 alternated runs (2026-11-04; bench/gemv_bench IQ2_XS gate 62.9 -> 69.1 GB/s);
  // bit-identical (a row's sums are the same, only which sub-group computes it changes). ARC_GV4=0: 2 as before
  static const bool gv4 = !getenv("ARC_GV4") || atoi(getenv("ARC_GV4")) != 0;
  if (gv4 && (w.N > 4096 || w.K >= 8192) && w.type != GGML_IQ4_XS && w.type != GGML_Q6_K && w.type != GGML_Q4_0) return 4;
  return (w.N > 4096 || w.K >= 8192) ? 2 : 1;
}

// One token's GEMV of w: gemv_v (vk) or gemv, and its rows per sub-group (matmul1 and gemv_gu alike).
// (ARC_GV_IQ3S=1, zero/xe2: IQ3_S through gemv_v too, its weights straight into registers instead of gemv's local
//  window with two barriers a step; bit-identical. Slower on the 125H's iGPU (bench/gemv_bench), unmeasured on a
//  B60, whose 27B GEMV reads ~55 % of its bandwidth)
// (Qwen3-ASR's Q8_0 matrices, 2026-10-28: 1 / 2 / 4 / 8 rows for the stacked gate + up (12,288 rows), qkv
//  (4,096), o / down (2,048) and the head all within 1 % in the model: the rule kept)
int gemv1_rows(const GpuWeight& w, bool& vk) const {
  static const bool gv_iq3s = getenv("ARC_GV_IQ3S") && atoi(getenv("ARC_GV_IQ3S")) != 0;
  vk = gemv_v_ok(w) || (gv_iq3s && w.type == GGML_IQ3_S && !w.iq3t);  // (tiled IQ3_S: gemv only, IQ3T)
  // (Q4_K / Q5_K through gemv_v, the weights straight into registers, 2026-11-26; bit-identical to gemv: gemv_bench
  //  GB_CMP, the 4B's and 9B's logits over 128 steps. One token only: gemv_mt keeps them. Models in two-pass mode
  //  (q2mm_: Qwen3 dense, Gemma 4) stay on gemv: Q5_K's -DQ2F form spills on Meteor Lake with ocloc 26.40.
  //  By default only where it measured faster: tall Q5_K matrices (N >= 8,192 and N >= 2K: the 4B's / 9B's gate / up,
  //  the 9B's q) at 2 rows a sub-group, on an iGPU without XMX (the 125H, Xe-LPG). The 9B's Q5_K gate / up 16-18 %
  //  faster; Q4_K (gate / up equal or 2-5 % slower, down / qkv 2-4 % slower) and Q5_K z / down stay on gemv.
  //  ARC_GV_K4=0: off; =1, a test: every Q4_K / Q5_K matrix, gemv_v's own rows (every GPU))
  static const int gv_k4 = getenv("ARC_GV_K4") ? atoi(getenv("ARC_GV_K4")) : -1;
  bool k4_rule = false;
  if (!q2mm_ && &w != &lm_head_ && (w.type == GGML_Q4_K || w.type == GGML_Q5_K)) {
    if (gv_k4 == 1) vk = true;
    else if (gv_k4 < 0 && w.type == GGML_Q5_K && w.N >= 8192 && w.N >= 2 * w.K && zrt::integrated() && !cl_.xmx)
      vk = k4_rule = true;
  }
  // (ARC_GV_SMALL, a test for small Xe-LPG iGPUs, 2026-11-27: jac2424's 64-EU Arrow Lake-S, #97, Linux 26.40. There
  //  ARC_GEMV_ROWS=4 gave tg64 10.10 -> 11.47 (+13.6 %; =1 -13 %), and the tall Q5_K through gemv_v read 38-41 GB/s
  //  against 25-28 for Q4_K through gemv at the same shape. On the laptop's 112 EUs both lost, so: only on Xe-LPG
  //  without XMX with at most 640 hardware threads (zrt::hw_threads; ARC_GV_SMALL_ANY=1, a test: any iGPU).
  //  =1: gemv's matrices of up to 65,536 rows at 4 rows a sub-group; =2: that, and every Q4_K / Q5_K matrix through
  //  gemv_v (not in two-pass mode or the head). A row / kernel choice: bit-identical. Off by default until measured)
  static const int gv_small_env = getenv("ARC_GV_SMALL") ? atoi(getenv("ARC_GV_SMALL")) : 0;
  static const bool gv_small_any = getenv("ARC_GV_SMALL_ANY") && atoi(getenv("ARC_GV_SMALL_ANY")) != 0;
  const int gv_small = gv_small_env > 0 && zrt::integrated() && !cl_.xmx &&
                               (gv_small_any || (zrt::xe_lpg() && zrt::hw_threads() > 0 && zrt::hw_threads() <= 640))
                           ? gv_small_env : 0;
  if (gv_small >= 2 && gv_k4 != 0 && !q2mm_ && &w != &lm_head_ && (w.type == GGML_Q4_K || w.type == GGML_Q5_K))
    vk = true, k4_rule = false;  // (an explicit ARC_GV_K4=0 wins: no gemv_v for these types)
  // (discrete cards: rows by the GPU's thread count, zero/xe2/engine_xe2.h gemv_rows_by_threads)
  // (Alchemist, a discrete card with 8-lane sub-groups: gemv_v's types one row a sub-group, as ARC_GVROWS=1. An A770,
  //  the 27B's --prof-gen over 32 tokens: gemm_down 395.7 -> 321.2 ms, gate / up 284.4 / 280.5 -> 273.0 / 272.7, qkv
  //  109.7 -> 104.4; 2 rows slower, 4 slower still (TheUniKian, issue #45, 2026-11-19). Bit-identical: a row's sums do
  //  not depend on its sub-group (the laptop's 8-lane path, the 27B's logits equal). ARC_GVROWS=N sets it)
  //  Only where the kernels are not batched (ARC_BATCH off; Alchemist is batched by default on Windows and, since 2026-11-21, Linux): with ARC_BATCH=64, the default on
  //  Windows, the step is not bound by the kernels' time and the gain is gone (hansong80's A770, two rounds: unbatched
  //  12.62 -> 13.20 tok/s, +4.8 %; batched 21.40 -> 21.19, -0.6 %; issue #45)
  static const bool gvrows_env = getenv("ARC_GVROWS") != nullptr;
  if (vk && !gvrows_env && cl_.sg8 && cl_.xmx && !zrt::integrated() && zrt::batch_max() == 0) return 1;
  // (the dense models' rows of the kind, GpuDefaults::gemv_v_rows: Alchemist 2. One token only; gemv_mt_v keeps
  //  gemv_v_rows' rule, its verification passes were not measured with it)
  if (const int kr = gemm_defaults().gemv_v_rows; vk && !k4_rule && !gvrows_env && !hp.moe && kr > 0 && kr <= w.N)
    return kr;
  // (ARC_GEMV_ROWS=n, a test: n rows per sub-group for gemv's single-token GEMVs of up to 65,536 rows, the rules
  //  above and below off for them; bit-identical, a row's sums do not depend on its sub-group)
  static const int force_rows = getenv("ARC_GEMV_ROWS") ? atoi(getenv("ARC_GEMV_ROWS")) : 0;
  if (force_rows > 0 && !vk && w.N <= 65536) return force_rows;
  if (gv_small >= 1 && !vk && w.N <= 65536) return 4;  // (ARC_GV_SMALL above: gemv at 4 rows a sub-group)
  if (k4_rule && !gvrows_env) return 2;  // (the tall Q5_K rule above: 2 rows, as measured; ARC_GVROWS sets it)
  return gemv_rows_by_threads(w, vk ? gemv_v_rows(w) : w.N <= 4096 ? 1 : w.N <= 8192 ? 2 : w.N <= 65536 ? 4 : 2);
}

// One token: the FFN's gate and up GEMVs in one launch (decode.cl -DGU2, QUEUE 33.5): rows [0, F) of gate and
// [0, F) of up at C + F, each row computed by the kernel, grows and register file of its own launch, bit for bit;
// one launch of 2F rows instead of two of F (a B60's 27B: 4,096 FFN launches of ~135 us per 32 steps). Off by
// default until measured: ARC_GEMV_GU=1. false: not taken (two launches as before)
bool gemv_gu(const GpuWeight& g, const GpuWeight& u, int Mp, cl_mem C,
             const std::source_location plan_loc = std::source_location::current()) {
  const PlanScope plan_scope(this, &g, plan_loc);  // (ARC_GEMM_PLAN=1: the gate's weight stands for both)
  static const bool on = getenv("ARC_GEMV_GU") && atoi(getenv("ARC_GEMV_GU")) != 0;
  if (!on || cur_T_ != 1 || q2mm_ || !g.raw || !u.raw || g.type != u.type || g.N != u.N || g.K != u.K ||
      &g == &lm_head_ || &u == &lm_head_)
    return false;
  if (g.iq3t != u.iq3t) return false;  // (one kernel for both: one layout, ARC_IQ3S_TILE)
  if (g.host || u.host) return false;  // (host memory: matmul1's pieces, #99; one launch of both would read it all)
  if (!g.guk) {
    bool vk = false;
    const int grows = gemv1_rows(g, vk);  // (matmul1's kernel and rows for one of the matrices)
    g.gurows = grows;
    g.guvk = vk;
    if (g.N % grows) return false;  // (the up rows must start a sub-group of their own: never kernel'd)
    const std::string grf = gemv_grf256() ? "-cl-intel-256-GRF-per-thread " : "";
    g.guk = kernel("decode", grf + "-DQT=" + std::to_string(g.type) + " -DGROWS=" + std::to_string(grows) +
                                 head_defs(false) + (vk ? std::string() : gemv_pf_opt()) + " -DGU2" + iq3t_def(g) +
                                 gv_words_def(g) + gv_mask_def(g, vk) + gv_sgn_def(),
                   vk ? "gemv_v" : "gemv");
  }
  const int grows = g.gurows;
  const bool vk = g.guvk;
  int N = g.N, K = g.K, M = Mp, c_off = 0, a = 0;
  rd_bytes += raw_bytes(g) + raw_bytes(u);
  cl_kernel k = g.guk;
  set_args(k, 0, g.raw, N, K, tabs_, aq_, asc_, absum_, M, C, c_off, a, u.raw);
  const size_t sgs = (size_t)N / grows, l1 = vk ? 256 : gemv_wg(sgs);  // (the work-group of one matrix's launch)
  size_t g1 = (2 * sgs * 16 + l1 - 1) / l1 * l1;
  launch_bytes(gemv_bytes(raw_bytes(g) + raw_bytes(u), K, 2ull * N, 1, a));  // (both matrices, one input, 2N outputs)
  run("gemm_gate_up", k, 1, &g1, &l1);
  return true;
}
// three one-token GEMVs of the same type and shape, each with its own int8 input and output, in one launch (decode.cl
// -DG3; 2026-12-14, Inkling 2's three controllers' ctrl_down: Q8_0, 64 rows, 4 work-groups a launch on an A770). Each
// matrix's plan is its own launch's (plan_gemv) and the kernel its options plus -DG3: every row's sums bit for bit.
// false (nothing launched) where it does not apply: not one token, the two-pass activations, host memory, the output
// head, split-K, tiled IQ3_S, the DeltaNet conv's epilogue, or the three planned differently
bool gemv_g3(const char* name, const GpuWeight* const w[3], cl_mem const aq[3], cl_mem const asc[3],
             cl_mem const absum[3], cl_mem const C[3], int Mp,
             const std::source_location plan_loc = std::source_location::current()) {
  if (cur_T_ != 1 || q2mm_ || q2_fuse_ || gdn_epi_.armed) return false;
  for (int i = 0; i < 3; ++i) {
    const GpuWeight& x = *w[i];
    if (!x.raw || x.host || x.iq3t || &x == &lm_head_ || x.type != w[0]->type || x.N != w[0]->N || x.K != w[0]->K)
      return false;
    if (i && x.raw == w[0]->raw) return false;
  }
  const PlanScope plan_scope(this, w[0], plan_loc);  // (ARC_GEMM_PLAN=1: the first weight stands for the three)
  gemm::GemvParams g[3];
  for (int i = 0; i < 3; ++i) plan_gemv(*w[i], g[i]);
  for (int i = 0; i < 3; ++i)
    if (g[i].split != 1 || g[i].fused || g[i].head || g[i].gdn_conv || g[i].ink_conv || g[i].vk != g[0].vk ||
        g[i].srows != g[0].srows || g[i].grf256 != g[0].grf256 || g[i].pf != g[0].pf)
      return false;
  const int grows = g[0].srows, N = w[0]->N, K = w[0]->K, M = Mp;
  if (N % grows) return false;  // (the second and third matrices' rows start sub-groups of their own)
  if (!w[0]->g3k) w[0]->g3k = kernel("decode", gemv1_defs(*w[0], g[0]) + " -DG3", g[0].vk ? "gemv_v" : "gemv");
  cl_kernel k = w[0]->g3k;
  int c_off = 0, a = 0;
  set_args(k, 0, w[0]->raw, N, K, tabs_, aq[0], asc[0], absum[0], M, C[0], c_off, a, w[1]->raw, w[2]->raw, aq[1],
           asc[1], absum[1], aq[2], asc[2], absum[2], C[1], C[2]);
  // (one matrix's launch's work-group: gemv_v stages its tables with the first 64 items of a work-group, 256)
  const size_t sgs = (size_t)N / grows, l1 = g[0].vk ? 256 : gemv_wg(sgs);
  size_t g1 = (3 * sgs * 16 + l1 - 1) / l1 * l1;
  const uint64_t rb = raw_bytes(*w[0]) + raw_bytes(*w[1]) + raw_bytes(*w[2]);
  rd_bytes += rb;
  launch_bytes(3 * gemv_bytes(rb / 3, K, N, 1, a));
  if (zrt::launch_stats) {  // (the activation-bytes budget, as matmul1 counts each of the three)
    gemm::Plan p;
    p.route = gemm::Route::Gemv, p.gemv = g[0];
    gemm::act_bytes_n.fetch_add(3 * gemm::act_bytes(p, (uint64_t)K, (uint64_t)N, 1, (uint64_t)M, a),
                                std::memory_order_relaxed);
  }
  run(name, k, 1, &g1, &l1);
  return true;
}
// ARC_GEMV_SPLITK=1 (2026-11-18, PVC; off by default): gemv's rows per sub-group G and split S (decode.cl -DSPLITK:
// S sub-groups share a row group, each taking every S-th step of its rows; their sums added in a fixed order, so
// deterministic, but not bit-identical to the unsplit kernel). One sub-group walks its G rows' steps one after the
// other, which sets the GEMV's floor once a launch has few rows (a GPU's share of a split model, a long-row down
// projection), and a launch of just over one round of the GPU's T threads pays a second round. So: of G in {1, 2, 4}
// and S in {1, 2, 4, 8} (S at most the row's steps), the most sub-groups N / G x S that fit in one round of T; ties
// to the larger S, then the larger G. Where nothing fits (N > 4T) the default rows stay. Checked against every (G, S) with
// bench/gemv_bench (GB_TYPE, GB_N, GB_K) on a PVC stack for the matrices of a mixed-type 27B at the shares of 1, 2
// and 4 GPUs. gemv and gemv_v, one token, dense models (not MoE), not the output head, the fused two-pass GEMV or
// the probes; ARC_GEMV_ROWS overrides it
bool gemv_splitk(const GpuWeight& w, int& grows, int& split) const {
  static const bool on = getenv("ARC_GEMV_SPLITK") && atoi(getenv("ARC_GEMV_SPLITK")) != 0;
  const int t = on && !getenv("ARC_GEMV_ROWS") ? (int)zrt::hw_threads() : 0;
  if (t <= 0 || w.N > 65536 || hp.n_expert > 0) return false;  // (MoE models: no gain measured, their dense parts small)
  const int steps = (w.K / 256 + 1) / 2;
  long best = -1;
  int bg = 1, bs = 1;
  for (int s = 1; s <= 8 && s <= steps; s *= 2)
    for (int g = 1; g <= 4; g *= 2) {
      const long sg = (long)(w.N + g - 1) / g * s;
      if (sg > t) continue;
      if (sg > best || (sg == best && (s > bs || (s == bs && g > bg)))) best = sg, bg = g, bs = s;
    }
  // (more rows than one round (N > 4T): the default rows kept (gemv_rows_by_threads' 2 / 4). It forced G 1, S 1 here, so
  //  every large GEMV lost its tuned rows with the switch on: the Researcher's review of #91; 2 x 2 was faster in
  //  gemv_bench and lost in the model)
  // (ARC_GEMV_SPLITK_FORCE=S, a test: every eligible GEMV split S ways at one row a sub-group, whatever the rule says:
  //  the split kernel's numbers on a GPU where the rule never splits, the laptop's, where every N > 4T)
  static const int force = getenv("ARC_GEMV_SPLITK_FORCE") ? atoi(getenv("ARC_GEMV_SPLITK_FORCE")) : 0;
  if (force > 1 && force <= 8 && (force & (force - 1)) == 0 && force <= steps) best = 1, bg = 1, bs = force;
  if (best < 0) return false;
  grows = bg;
  split = bs;
  static const bool log = atoi(getenv("ARC_GEMV_SPLITK")) == 2;  // (=2: each shape's choice once in the log)
  static std::mutex mu;
  static std::set<std::pair<int, int>> seen;
  if (log) {
    std::lock_guard<std::mutex> lk(mu);
    if (seen.insert({w.N, w.K}).second)
      zlog::eprintf("inferzero: ARC_GEMV_SPLITK: %d x %d (type %d): %d rows a sub-group, split %d\n", w.N, w.K,
                    (int)w.type, bg, bs);
  }
  return true;
}

// The DeltaNet conv in the stacked qkvz GEMV's epilogue (ARC_GDN_CONV_EPI=1, Phase 2 item 5; decode.cl -DGDN_CONV):
// layer_gdn arms it around its gemm_qkvz call with the layer's buffers, plan_gemv takes it where the plain form runs,
// mm_gemv launches it and sets ran, and layer_gdn then skips its gdn_conv launch. gdn_cnt_: a counter a group of 128
// channels, back at 0 after every launch (the epilogue's last sub-group of a group resets it)
struct GdnConvEpi {
  bool armed = false, ran = false;
  cl_mem state = nullptr, cw = nullptr, out = nullptr;
  int C = 0, nqk = 0;
  float eps = 0.0f;
};
GdnConvEpi gdn_epi_;
// Inkling 2's conv of the attention output in its one-token GEMV's epilogue (2026-12-14, decode.cl -DINK_CONV): the
// engine arms it around ink_o with ink_conv1's buffers, plan_gemv takes it where the plain form runs, mm_gemv launches
// it and sets ran, and the engine then skips ink_conv1. Each row's conv is its own channel's: no counter
struct InkConvEpi {
  bool armed = false, ran = false;
  cl_mem cw = nullptr, state = nullptr, out = nullptr, add = nullptr;
  int NC = 0, C_rows = 0;
  float scale = 0.0f;
};
InkConvEpi ink_epi_;
cl_mem gdn_cnt_ = nullptr;
int gdn_cnt_n_ = 0;
static bool gdn_conv_epi_on() {
  static const bool on = getenv("ARC_GDN_CONV_EPI") && atoi(getenv("ARC_GDN_CONV_EPI")) != 0;
  return on;
}
// One token's GEMV: the rows per sub-group by type and height (gemv1_rows), split-K where ARC_GEMV_SPLITK takes the
// matrix, the reads ahead and the register file. Chosen at the weight's first use and kept on it (per form: plain and
// the two-pass -DQ2F), as mm_gemv did
void plan_gemv(const GpuWeight& w, gemm::GemvParams& g) const {
  g.fused = q2_fuse_;
  // (the output head: its logit softcap and argmax in the GEMV's epilogue, no split-K or probe; the route reads it here)
  g.head = &w == &lm_head_;
  const int fz = g.fused ? 1 : 0;
  if (!w.g1k[fz]) {
    bool vk = false;
    w.g1rows = gemv1_rows(w, vk);
    w.g1vk = vk;
    // (ARC_GEMV_SPLITK: S sub-groups share a row group of G rows; not the fused two-pass GEMV, tiled IQ3_S, the output
    //  head, the probes (ARC_GV_PROBE, mm_gemv) or ARC_GEMV_DEEP's ring, whose prefetch assumes the unsplit order)
    static const int gv_probe = getenv("ARC_GV_PROBE") ? atoi(getenv("ARC_GV_PROBE")) : 0;
    const bool probe = gv_probe && !vk && !g.head;
    int grows = w.g1rows, split = 1;
    if (!fz && !w.iq3t && !probe && !g.head && gemv_pf_kind() != 3 && !(!vk && gemv_wide(w)) &&
        !gemv_splitk(w, grows, split))
      grows = w.g1rows, split = 1;
    if (!fz) w.g1srows = grows, w.g1split = split;
  }
  g.vk = w.g1vk;
  g.rows = w.g1rows;
  g.srows = fz ? w.g1rows : w.g1srows;
  g.split = fz ? 1 : w.g1split;
  // (the DeltaNet conv in the epilogue where layer_gdn armed it: one launch writing the final rows (no split-K; the
  //  two-pass activations not at all: their fused -DQ2F form with the conv spilled 896 bytes a thread on Qwen4's
  //  IQ4_XS, 2026-12-05), not the head or host pieces, and a sub-group's rows within one group of 128. mm_gemv checks
  //  the work-group's rows at the launch)
  g.gdn_conv = gdn_epi_.armed && !q2mm_ && !g.head && g.split == 1 && 128 % g.srows == 0 && !w.host;
  // (Inkling's conv likewise: the plain form only, the rows written once by the launch)
  g.ink_conv = ink_epi_.armed && !q2mm_ && !g.fused && !g.head && g.split == 1 && !w.host;
  // (both read once: no string copied or switch read a call; before, they were read only when the kernel was built)
  const bool grf256 = gemv_grf256();
  // (the fused two-pass GEMV (-DQ2F) at 4 or more rows a sub-group on 8-lane GPUs (Xe-HPG, Xe-LPG): 256 registers.
  //  With 128 its two sets of sums and activations spill there (ocloc 26.24, dg2-g10 and mtl alike, scratch messages
  //  a thread: gemv Q5_K 36, Q3_K 35, Q6_K 23, Q2_K 12, Q4_K / Q8_0 6; gemv_v Q5_K / Q6_K 28; Qwen4's precise qkvz
  //  is Q5_K); with 256 none, and Q5_K's hot loop 716 -> 689 instructions. 16-lane GPUs' registers are twice as wide:
  //  no spill, unchanged. The codebook types and 1 row do not spill. A register file: bit-identical. ARC_GEMV_GRF=128
  //  keeps 128 (2026-12-07, the 99 % row's step 3))
  // (and at 2 rows the types that spill there, ocloc 26.40 2026-12-09, scratch messages at 128: gemv Q5_K mtl-h 25,
  //  arl-h / dg2-g10 3 (pengsolaris's 140T printed 64 bytes a thread, #127); Q4_K mtl-h 20; gemv_v Q6_K mtl-h 2.
  //  None at 256, nor at 128 for Q8_0, Q2_K, Q3_K, Q6_K's gemv and the codebook types' gemv_v)
  static const bool grf128 = getenv("ARC_GEMV_GRF") && std::string(getenv("ARC_GEMV_GRF")) == "128";
  const bool two_spills = g.srows == 2 && (g.vk ? w.type == GGML_Q6_K : (w.type == GGML_Q4_K || w.type == GGML_Q5_K));
  g.grf256 = grf256 || (g.fused && cl_.sg8 && (g.srows >= 4 || two_spills) && !grf128);
  // (ARC_GV_DEEP / ARC_GEMV_WIDE: 256 registers where their 128 form spills. ocloc 26.40, scratch messages at 128 with
  //  4 rows: the kinds with 32-byte registers (mtl-h / dg2-g10) GV_DEEP=4 25 / 0, =8 105 / 80, GEMV_WIDE=1 139 / 125;
  //  the 64-byte ones (bmg-g21 / bmg-g31 / lnl-m / ptl-h) none up to GV_DEEP=8 and GEMV_WIDE=2, GV_DEEP=16 23. At 256
  //  none on any of them, but GEMV_WIDE=2 at 4 rows on Xe-LPG / Xe-LPG+, mm_gemv)
  if (!grf128) {
    const bool r64 = gemm_defaults().grf128;  // (the kind's 64-byte registers, its entry's lanes16)
    const int dp = g.fused ? 0 : gv_deep(w, g.vk);
    if ((dp && (!r64 || dp > 8)) || (!g.fused && !g.vk && gemv_wide(w) && !r64)) g.grf256 = true;
  }
  g.pf = g.vk ? 0 : gemv_pf_kind();  // (gemv_v reads its own way: no reads-ahead option; cached per engine)
}
// 2-8 rows: gemv_mt_v for the codebook types, IQ3_S and Qwen3-ASR's two-pass Q8_0; the rows per sub-group by type, row
// length and token count, then by the GPU's thread count on discrete cards (gemv_mt_rows_by_threads).
// 27B, 8 rows (bench/gemv_bench): IQ3_XXS gate 23.4 -> 42.9 GB/s with 4 rows per sub-group, IQ3_S down (now gemv_mt_v)
// 22.6 -> 38.9 with 2; Q6_K one row (it spills with more)
// ARC_GEMV_MT_Q2F=1 (opt-in): fuse both passes in gemv_mt (-DQ2F) for non-codebook two-pass weights.
static bool gemv_mt_q2f_on() {
  static const bool v = getenv("ARC_GEMV_MT_Q2F") && atoi(getenv("ARC_GEMV_MT_Q2F")) != 0;
  return v;
}
void plan_gemv_mt(const GpuWeight& w, int acc, gemm::GemvMtParams& m) const {
  // (Qwen3-ASR's Q8_0 in two-pass mode, 2-4 rows (batched parts): gemv_mt_v, both passes over one read of the weights
  //  (gemv_mt takes -DQ2F with opt-in ARC_GEMV_MT_Q2F=1). Tiled IQ3_S, ARC_IQ3S_TILE: gemv_mt with the IQ3T decode;
  //  gemv_mt_v reads one superblock a lane)
  m.vk = gemv_v_ok(w) || (w.type == GGML_IQ3_S && !w.iq3t) || (hp.qwen3 && w.type == GGML_Q8_0 && q2_fuse_ && acc <= 1);
  int gr = m.vk ? gemv_v_rows(w) : w.N <= 4096 ? 1 : w.N <= 8192 ? 2 : 4;
  // Below 6 tokens (MTP verification of prose: 2-3 rows) 4 rows per sub-group for the codebook types and for long rows
  // (K >= 8192, the FFN down projection), Q4_K / IQ4_XS short rows 2: 27B, bench/gemv_bench, 3 tokens: gate IQ3_XXS
  // 57.8 -> 64.7 GB/s, down Q4_K 57.5 -> 70.6; Indonesian prose with MTP 6.95 -> 7.2 tok/s. With 6-8 tokens the earlier
  // rule stays: there 4 for the down projection and 2 for gate / up were faster only in bench/gemv_bench (code with 7
  // drafts or DFlash2 2 % slower in the model). Bit-identical either way.
  {
    const bool cb = m.vk && w.type != GGML_IQ4_XS;
    if (w.type == GGML_Q6_K) gr = 1;
    else if (cur_T_ < 6 && (m.vk || w.type == GGML_Q4_K)) gr = w.K >= 8192 || cb ? 4 : 2;
    else gr = w.type == GGML_IQ3_S ? 2 : m.vk ? (w.N >= 8192 ? 4 : 2) : std::min(gr, 2);
    // (the kind's floor for gemv_mt's rows, GpuDefaults::gemv_mt_rows: Xe-LPG 2, so the short rows of N <= 4,096
    //  take 2 instead of 1; not Q6_K (its 1 row as measured) nor gemv_mt_v)
    if (const int kr = gemm_defaults().gemv_mt_rows; !m.vk && w.type != GGML_Q6_K && kr > gr) gr = kr;
  }
  // (ARC_GEMV_MT_ROWS=1..8, a test: gemv_mt's rows a sub-group, the rule above off; not gemv_mt_v (vk) or its fused
  //  form, nor one token. -1 or unset: the rule. Bit for bit, a row's sums do not depend on its sub-group)
  {
    static const int mt_rows = getenv("ARC_GEMV_MT_ROWS") ? std::clamp(atoi(getenv("ARC_GEMV_MT_ROWS")), -1, 8) : -1;
    if (mt_rows >= 1 && !m.vk) gr = mt_rows;
  }
  // (two-pass mode, 2-4 tokens: gemv_mt_v (and gemv_mt with ARC_GEMV_MT_Q2F=1) with residuals as TB further slots)
  m.fused = q2_fuse_ && (m.vk || (!w.iq3t && gemv_mt_q2f_on())) && acc <= 1;
  m.rows = gemv_mt_rows_by_threads(w, cur_T_, gr, m.fused);
  if (!m.vk && m.fused) {
    // (keep rows * tb <= 16 across T = 2..4, including ARC_GEMV_MT_ROWS overrides; B-series promotes >= 15 to 256 GRF)
    m.rows = std::min(m.rows, 16 / (2 * cur_T_));
    static std::atomic<bool> q2f_said{false};
    if (!q2f_said.exchange(true, std::memory_order_relaxed))
      LOG_INF("inferzero: ARC_GEMV_MT_Q2F=1: fused two-pass gemv_mt active\n");
  }
  m.tb = m.fused ? 2 * cur_T_ : cur_T_;
  // (the fused form at rows x slots >= 32 spills with the B-series' 128, ocloc 26.24 bmg-g31: 4 rows and 4 tokens 14-50
  //  scratch messages a thread, 2 rows and 8 tokens 21-55; 16 or fewer none. Kept at 128 until a B60 / B70 MTP A B with
  //  ARC_GEMV_MT_GRF=256 decides: 128 measured faster for MTP there (2026-12-07, docs/spills.md))
  m.grf256 = gemv_mt_grf256();
  // (the kind's gemv_mt_grf256_from / gemv_mt_v_grf256_from: the forms that spill at 128 built at 256 at once, not
  //  twice through the rebuild; ARC_GEMV_MT_GRF=128 keeps 128 for an owner's A B)
  {
    static const char* e = getenv("ARC_GEMV_MT_GRF");
    const int from = m.vk ? (m.fused ? 0 : gemm_defaults().gemv_mt_v_grf256_from) : gemm_defaults().gemv_mt_grf256_from;
    if (from > 0 && m.rows * m.tb >= from && !(e && std::string(e) == "128")) m.grf256 = true;
  }
  m.head = &w == &lm_head_;  // (its softcap in the epilogue, head_defs)
  m.stack = mt_stack_default();
}

// the one-token kernel's options for w and its plan g (mm_gemv; gemv_g3 adds -DG3 to the same: the same arithmetic)
std::string gemv1_defs(const GpuWeight& w, const gemm::GemvParams& g) {
  const int fz = g.fused ? 1 : 0;
  const bool vk = g.vk;
  const int grows = g.srows, split = g.split;
  // (ARC_GV_PROBE=1 / 2: a measurement, not for use, the output is wrong. 1: gemv reads the weights and skips the
  //  decode (bandwidth of the access pattern); 2: it decodes the row's first superblocks again and again, no
  //  streaming (the decode's own speed). Compare the `gemm_gate / up / down` rows of --prof-gen. Every type on the
  //  gemv path, not the output head; gemv_v's types (IQ3_XXS, IQ4_XS, IQ2, Q6_K) run as usual. Probe 1's
  //  stand-in reads (stride 8 words across lanes) cost local-memory bank conflicts of their own: an upper bound)
  static const int gv_probe = getenv("ARC_GV_PROBE") ? atoi(getenv("ARC_GV_PROBE")) : 0;
  const std::string probe_def = gv_probe && !vk && !g.head ? " -DGV_PROBE=" + std::to_string(gv_probe) : std::string();
  const std::string split_def = split > 1 ? " -DSPLITK=" + std::to_string(split) : std::string();
  // (the output head's argmax in its own launch, -DHEAD_AMAX: engine_compact.h head_argmax)
  if (g.head && !fz) am_head_ = split == 1 && amax_wanted();
  const std::string am_def = g.head && !fz && am_head_ ? " -DHEAD_AMAX=" + std::to_string(amax_vocab()) : std::string();
  // (ARC_GEMV_WIDE: in place of the reads-ahead option. Its =2 at more than 2 rows on Xe-LPG / Xe-LPG+ is built as =1:
  //  that form spills there even with 256 registers, ocloc 26.40 mtl-h 37 scratch messages, arl-h 33)
  int wide = !vk && split == 1 && !fz ? gemv_wide(w) : 0;
  if (wide == 2 && grows > 2 && (gemm_kind() == gemm::Kind::XeLPG || gemm_kind() == gemm::Kind::XeLPGPlus)) wide = 1;
  const std::string defs = std::string(g.grf256 ? "-cl-intel-256-GRF-per-thread " : "") + "-DQT=" +
                           std::to_string(w.type) + " -DGROWS=" + std::to_string(grows) + head_defs(g.head) + am_def +
                           probe_def + split_def + (g.fused ? " -DQ2F" + q2_defs_ : std::string()) +
                           (wide ? " -DGEMV_WIDE=" + std::to_string(wide) : gemv_pf_def(g.pf)) + iq3t_def(w) +
                           gv_words_def(w) + gv_mask_def(w, vk) + gv_sgn_def() + (fz ? std::string() : gv_deep_def(w, vk));
  return defs;
}
// the one-token GEMV (gemv / gemv_v; a matrix in host memory the CPU does not take: the GEMV in pieces)
// (g: the plan's values, plan_gemv above: rows per sub-group (gemv1_rows: enough sub-groups for small
//  N, very tall matrices such as an lm_head of short rows do better with more again), split-K, the reads ahead)
void mm_gemv(const char* name, const GpuWeight& w, const gemm::GemvParams& g, int Mp, cl_mem C, int c_off, int acc,
             bool act32) {
  (void)act32;
  int a = acc;
  const GemmRouteScope rs(*this, gemm::Route::Gemv);
  const int fz = g.fused ? 1 : 0;
  const bool vk = g.vk;
  const int grows = g.srows, split = g.split;
  if (!w.g1k[fz] || (g.gdn_conv && !w.g1kc) || (g.ink_conv && !w.g1ki)) {
    const std::string defs = gemv1_defs(w, g);
    if (!w.g1k[fz]) w.g1k[fz] = kernel("decode", defs, vk ? "gemv_v" : "gemv");
    // (the same kernel with the DeltaNet conv in its epilogue: gdn_epi_, decode.cl -DGDN_CONV)
    if (g.gdn_conv && !w.g1kc) w.g1kc = kernel("decode", defs + " -DGDN_CONV", vk ? "gemv_v" : "gemv");
    // (with Inkling's conv in its epilogue: ink_epi_, decode.cl -DINK_CONV)
    if (g.ink_conv && !w.g1ki) w.g1ki = kernel("decode", defs + " -DINK_CONV", vk ? "gemv_v" : "gemv");
  }
  int N = w.N, K = w.K, M = Mp;
  rd_bytes += raw_bytes(w);
  if (q2_fuse_ && a > 1) throw std::logic_error(std::string("fused two-pass GEMV with an epilogue: ") + name);
  const bool iconv = g.ink_conv && c_off == 0 && a == 0 && N == ink_epi_.C_rows;
  cl_kernel k = g.gdn_conv ? w.g1kc : iconv ? w.g1ki : w.g1k[fz];
  q2_fused_ = q2_fuse_;
  // (a matrix in host memory, plan_tight: the GEMV in pieces of whole rows, each reading at most ARC_HOST_GEMV_MB
  //  (default 4) of host memory, so no launch reads over PCIe for long. #99, an Arc A380's 4B at a 131K context,
  //  0.43 GiB of the weights in host memory: a GPU hang at the first generated token, the last launch gemv_v. Each
  //  piece is the same kernel on a view of its rows, so every row's sum is the one of the whole launch, bit for bit.
  //  Not the fused two-pass GEMV (its stores), a split-K launch or gemv_gu's gate + up (it leaves host weights to
  //  this path); ARC_HOST_GEMV_MB=0: one launch as before.
  //  Discrete cards only: an iGPU's host memory is its own DRAM, no PCIe, and the pieces cost launches there (the
  //  laptop's 4B with 1.2 GiB forced into host memory, ARC_HOST_WEIGHTS_GB: 53.1 -> 56.7 ms a token, logits equal).
  //  Decided for this engine's GPU at each launch, not once a process: a layer split over an iGPU and a card, or a
  //  second model on another GPU, kept the first GPU's choice (the Researcher's review)
  const double host_mb = host_gemv_mb();
  const size_t row_bytes = (size_t)(K / 256) * raw_padded_sb_bytes(w.type);
  if (w.host && !fz && split == 1 && host_mb > 0 && row_bytes > 0 && (double)row_bytes * N > host_mb * 1048576.0) {
    int rp = (int)std::max(1.0, host_mb * 1048576.0 / (double)row_bytes);
    rp = std::max(grows, rp / grows * grows);  // (whole row groups: each piece starts a sub-group's rows)
    for (int r0 = 0; r0 < N; r0 += rp) {
      int n = std::min(rp, N - r0), co = c_off + r0;
      set_args(k, 0, from(w.raw, (size_t)r0 * row_bytes), n, K, tabs_, aq_, asc_, absum_, M, C, co, a);
      if (g.head && !fz) amax_args(k);  // (the pieces' rows by c_off: one slot over all of them)
      const size_t sgp = (size_t)(n + grows - 1) / grows, lp = vk ? 256 : gemv_wg(sgp);
      size_t gp = (sgp * 16 + lp - 1) / lp * lp;
      launch_bytes(gemv_bytes((uint64_t)row_bytes * n, K, n, 1, a));
      run(name, k, 1, &gp, &lp);
    }
    if (g.head && !fz) amax_done();
    return;
  }
  // (gemv_v stages its tables with the first 64 items of a work-group: it keeps 256)
  const size_t sgs = (size_t)(N + grows - 1) / grows * split, l1 = vk || split > 1 ? 256 : gemv_wg(sgs);  // (S sub-groups of a row group in one work-group)
  size_t g1 = (sgs * 16 + l1 - 1) / l1 * l1;
  // (the conv in the epilogue needs a work-group's rows to be whole groups of 128 or to divide 128, decode.cl GDN_EPI;
  //  else the plain kernel, and layer_gdn runs the separate gdn_conv)
  const int wg_rows = (int)(l1 / 16) * grows;
  const bool gconv = g.gdn_conv && (wg_rows % 128 == 0 || 128 % wg_rows == 0);
  if (g.gdn_conv && !gconv) k = w.g1k[fz];
  set_args(k, 0, w.raw, N, K, tabs_, aq_, asc_, absum_, M, C, c_off, a);
  if (g.head && !fz) amax_args(k);
  uint64_t conv_bytes = 0;
  if (gconv) {  // (after gemv's 11 arguments: no -DGU2 or -DHEAD_AMAX with it, decode.cl GDN_ARG)
    const GdnConvEpi& e = gdn_epi_;
    set_args(k, 11, e.state, e.cw, e.C, e.nqk, e.eps, e.out, gdn_cnt_);
    gdn_epi_.ran = true;
    gdn_epi_.armed = false;  // (one launch takes it: a later pass of the same call never runs the conv again)
    // (--prof's bytes: gdn_conv's own, the history read and written, the taps, the qkv row read and the conv row written)
    conv_bytes = (uint64_t)e.C * (3 * 4 * 2 + 16 + 4 + 4);
  }
  if (iconv) {  // (after gemv's 11 arguments: decode.cl INK_ARG)
    const InkConvEpi& e = ink_epi_;
    set_args(k, 11, e.cw, e.state, e.out, e.NC, e.scale, e.add);
    ink_epi_.ran = true;
    ink_epi_.armed = false;
    conv_bytes = (uint64_t)N * (4 * (2 * e.NC - 1) + 4 + 8);  // (--prof's bytes: taps, state, output, the add)
  }
  // (ARC_PROF_GVTYPE=1, profiling: each one-token GEMV's row of --prof-gen split by weight type, "gemm_gate Q4_K")
  static const bool by_type = getenv("ARC_PROF_GVTYPE") && atoi(getenv("ARC_PROF_GVTYPE")) != 0;
  // (the two-pass GEMV, -DQ2F: the same weights once, both passes' activations and outputs)
  launch_bytes(gemv_bytes(raw_bytes(w), K, N, fz ? 2 : 1, a) + conv_bytes);
  if (by_type && profile) {
    const std::string nm = std::string(name) + " " + ggml_type_name(w.type);
    run(nm.c_str(), k, 1, &g1, &l1);
  } else {
    run(name, k, 1, &g1, &l1);
  }
  if (g.head && !fz) amax_done();
  return;
}
// ARC_MT_STACK (-1: GpuDefaults::mt_stack, 0: off, 1: on): a T = 2..8 verification pass's stacked projections in one
// gemv_mt launch (decode.cl -DMT_SPLIT): router + shared-expert gate / up (zero/engine_moe.h) and qkv + z (+ ab)
// (zero/engine_qwen.h) in one launch; padded rows between products unstored. Same sums and stores: bit for bit.
bool mt_stack_default() const {
  static const int env = getenv("ARC_MT_STACK") ? (atoi(getenv("ARC_MT_STACK")) != 0 ? 1 : 0) : -1;
  return env >= 0 ? env == 1 : gemm_defaults().mt_stack;
}
bool plan_mt_stack(const GpuWeight& w, int Mp) const {
  if (cur_T_ <= 1 || cur_T_ > 8 || outch_ >= 0 || !w.raw) return false;
  const gemm::Plan p = plan_dense(w, Mp, 0, true);
  return p.route == gemm::Route::GemvMt && p.mt.stack;
}
// (arms mt_split_ around one linear call: mm_gemv_mt marks it used, or the destructor throws std::logic_error)
struct MtSplitScope {
  Engine& e;
  MtSplitScope(Engine& e, const gemm::MtSplit& s) : e(e) { e.mt_split_ = s; }
  ~MtSplitScope() noexcept(false) {
    const bool missed = e.mt_split_.s1 > 0 && !e.mt_split_.used;
    e.mt_split_ = {};
    if (missed && !std::uncaught_exceptions())
      throw std::logic_error("MtSplitScope: linear call did not take mm_gemv_mt");
  }
};
// the 2-8 row GEMV (gemv_mt / gemv_mt_v: each weight read once for every row)
// small batch (e.g. speculative verification): read each weight once for all tokens; token-outer kernels (each
// token's activations loaded once for all of a sub-group's rows, no per-token branches), built for exactly T tokens.
// m: the plan's values (plan_gemv_mt, zero/gemm/layer.h, which holds the rules and their measurements)
void mm_gemv_mt(const char* name, const GpuWeight& w, const gemm::GemvMtParams& m, int Mp, cl_mem C, int ldc, int c_off,
                int acc) {
  int a = acc;
  const GemmRouteScope rs(*this, gemm::Route::GemvMt);
  const bool vk = m.vk, fuse = m.fused;
  const int gr = m.rows;
  const bool sp = mt_split_.s1 > 0;  // (ARC_MT_STACK: MtSplitScope armed around the linear call)
  cl_kernel k = kernel("decode", std::string(m.grf256 ? "-cl-intel-256-GRF-per-thread " : "") + "-DQT=" +
                                     std::to_string(w.type) + " -DGROWS=" + std::to_string(gr) + " -DTB=" +
                                     std::to_string(m.tb) + head_defs(m.head) +
                                     (fuse ? " -DQ2F" + q2_defs_ : std::string()) + iq3t_def(w) + gv_mask_def(w, vk) +
                                     gv_sgn_def() + (sp ? " -DMT_SPLIT" : ""),
                       vk ? "gemv_mt_v" : "gemv_mt");
  q2_fused_ = fuse;
  int N = w.N, K = w.K, M = Mp, T = cur_T_;
  rd_bytes += raw_bytes(w);
  set_args(k, 0, w.raw, N, K, tabs_, aq_, asc_, absum_, M, T, C, ldc, c_off, a);
  if (sp) {  // (decode.cl MT_SPLIT_ARG: the stacked rows' other two destinations and their row bounds)
    mt_split_.used = true;
    set_args(k, 13, mt_split_.C1, mt_split_.ldc1, mt_split_.C2, mt_split_.ldc2, mt_split_.n1, mt_split_.s1,
             mt_split_.s2);
  }
  size_t g1 = ((size_t)(N + gr - 1) / gr * 16 + 255) / 256 * 256, l1 = 256;
  launch_bytes(gemv_bytes(raw_bytes(w), K, N, fuse ? 2 * T : T, a));
  run(name, k, 1, &g1, &l1);
  return;
}
