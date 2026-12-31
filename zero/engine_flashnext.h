// Qwen3.8 Flash Next: hyper-connection mixers and the PLE n-gram embeddings.
// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from: not a
// header of its own. Split out of engine.h unchanged on 2026-10-23 (QUEUE F26.3).

  // ---------------------------------------------------------------- Flash Next hyper-connections and PLE
  // (ARC_HC_RINV: the last hc_combine_rms's tag (2 il + block), rows and residual buffer; -1: none since)
  int hc_rinv_tag_ = -1, hc_rinv_T_ = 0;
  cl_mem hc_rinv_x_ = nullptr;
  // The mixer of rows r0 .. r0 + T - 1 of the residual streams x_: per-stream norm, low-rank down (+ inject logits,
  // into hc_lo_), silu(lo / hc_n), up to the stream gates, then the gated mean over the streams = the block input
  // (f32 in hco_, quantized in aq_ / asc_ / absum_ with Mp rows). want: the tag of the combine just before it, whose
  // streams' 1 / rms (ARC_HC_RINV) it may read instead of summing them (-1: none)
  // ARC_HC_FLAT=1 (2026-12-07, opt-in): the single-token and verification mixers (hc_down1 / hc_up1) built with their
  // shape as constants (-DHC_SHAPE), every loop unrolled and hc_up1's gate operands loaded before its dots; bit for
  // bit. ARC_HC_CFUSE=1 (implies it): the combine after the attention block done inside the FFN mixer of one row
  // (-DHC_CMB, hc_cfuse_ok), one launch fewer a layer; bit for bit. For the B60 (#121), whose mixers take 33-45 us a
  // launch for ~2.3 MB: few work-groups for its 20 Xe-cores, each a chain of memory latencies.
  // 2026-12-08: ARC_HC_CFUSE on by default on every GPU kind (=0 off, and FLAT with it unless ARC_HC_FLAT=1):
  // B60 tg128 52.54 -> 53.21 tok/s (+1.3 %; FLAT alone +0.8 %), the laptop +5 %, bit for bit
  bool hc_shape_ok() const {
    const int E = hp.n_embd, HC = hp.hc_n;
    return E % 256 == 0 && (HC * E / 8) % 256 == 0 && HC <= 8;
  }
  // (ARC_HC_FLAT=0 wins over ARC_HC_CFUSE: the flat layout off and the fused combine with it, which needs the
  //  layout's build constants (-DHC_CMB requires -DHC_SHAPE); unset, on where the fused combine is; a 140V owner's
  //  report, #128, 2026-12-21)
  static int hc_flat_env() {
    static const int v = getenv("ARC_HC_FLAT") ? (atoi(getenv("ARC_HC_FLAT")) != 0 ? 1 : 0) : -1;
    return v;
  }
  bool hc_flat_on() const {
    const int env = hc_flat_env();
    return (env >= 0 ? env == 1 : hc_cfuse_on()) && hc_shape_ok() && !hc_flat_failed_;
  }
  // (a single-token or verification mixer with the shape as constants that failed to build: the B60's driver on
  //  Qwen4 UD-IQ4_XS, 3 rows, "IGC: Internal Compiler Error" (#270). The flat layout off from then on, for every
  //  mixer: the forms without the shape, the same sums)
  bool hc_flat_failed_ = false;
  static bool hc_cfuse_on() {
    static const bool on = !getenv("ARC_HC_CFUSE") || atoi(getenv("ARC_HC_CFUSE")) != 0;
    return on;
  }
  // (whether hc_mix may take the combine before it: one row, the fused path's shape, and nothing reading the streams
  //  between (the debug rows off))
  bool hc_cfuse_ok(int T) const {
    return hc_cfuse_on() && hc_flat_env() != 0 && !hc_flat_failed_ && T == 1 && hc_shape_ok() &&
           hp.hce() <= 10240 && hc_lr_pad() <= 1024;
  }
  // ARC_HC_CNORM=1 / 0, else the kind's on Qwen4 (gemm::GpuDefaults::hc_cnorm; on Flash Next where it takes Qwen4's
  // forms, q4_forms; the fused norm has no check at run time; 2026-12-15): a prompt chunk's combine done inside the
  // next mixer's norm (hc_norm_quant -DHN_ADD). Where hc_upmix runs, xn is not stored: hc_upmix computes it from the
  // streams and their 1 / rms (-DHN_RINV, -DHX_RES), and without the two-pass layout the norm writes the rows' rounding
  // residual too (-DHN_RES). The 1 / rms and those rows lie in hc_gate_, which hc_upmix leaves free. Bit for bit.
  // By default only in the mixers whose hc_upmix reads the streams (hc_mix): a fused norm that stores xn too was slower
  // than the two launches (a B580's precise mode, #123: 280 against 243 ms at 4K); =1 everywhere
  static int hc_cnorm_env() {
    static const int env = getenv("ARC_HC_CNORM") ? (atoi(getenv("ARC_HC_CNORM")) != 0 ? 1 : 0) : -1;
    return env;
  }
  bool hc_cnorm_ok(int T) const {
    const int env = hc_cnorm_env();
    return (env >= 0 ? env == 1 : q4_forms() && gemm_defaults().hc_cnorm) && T > 8 && hp.hc_n <= 16;
  }
  // ARC_HC_CNORM_VEC=1 / 0, else the kind's (gemm::GpuDefaults::hc_cnorm_vec): the norm's vector form, -DHN_VEC
  static int hc_cnorm_vec_env() {
    static const int env = getenv("ARC_HC_CNORM_VEC") ? (atoi(getenv("ARC_HC_CNORM_VEC")) != 0 ? 1 : 0) : -1;
    return env;
  }
  bool hc_cnorm_vec() const { return hc_cnorm_vec_env() >= 0 ? hc_cnorm_vec_env() == 1 : gemm_defaults().hc_cnorm_vec; }
  // ARC_HC_CNORM_ILP=1 / 0, else the kind's (gemm::GpuDefaults::hc_cnorm_ilp): the norm's sums of all streams read in
  // one loop, -DHN_HC
  static int hc_cnorm_ilp_env() {
    static const int env = getenv("ARC_HC_CNORM_ILP") ? (atoi(getenv("ARC_HC_CNORM_ILP")) != 0 ? 1 : 0) : -1;
    return env;
  }
  bool hc_cnorm_ilp() const {
    return hc_cnorm_ilp_env() >= 0 ? hc_cnorm_ilp_env() == 1 : gemm_defaults().hc_cnorm_ilp;
  }
  // ARC_HC_CNORM_SLM=1 / 0, else the kind's (gemm::GpuDefaults::hc_cnorm_slm): the streams read once, -DHN_SLM, with
  // the vector form; where HC x E floats fit in 40 KiB
  static int hc_cnorm_slm_env() {
    static const int env = getenv("ARC_HC_CNORM_SLM") ? (atoi(getenv("ARC_HC_CNORM_SLM")) != 0 ? 1 : 0) : -1;
    return env;
  }
  bool hc_cnorm_slm() const {
    const bool on = hc_cnorm_slm_env() >= 0 ? hc_cnorm_slm_env() == 1 : gemm_defaults().hc_cnorm_slm;
    return on && hp.hc_n * hp.n_embd <= 10240;
  }
  bool hc_ctake_ok(int T) const { return hc_cfuse_ok(T) || hc_cnorm_ok(T); }
  // ARC_HC_LFUSE (2026-12-09, default on, =0 off): a layer's FFN combine left to the next layer's attention mixer
  // (run_layer): hc_pend_ld_ its row stride (-1: none), hc_pend_il_ its layer. hc_lfuse_seq_ is false for a chunk of
  // the layer-major prompt loop that has no rows of its own (HcChunks): other chunks' layers run between a layer and
  // the next one of the same rows
  int hc_pend_ld_ = -1, hc_pend_il_ = -1;
  bool hc_lfuse_seq_ = true;
  // The layer-major prompt loop's chunks each with a block output (hco_) and mixer output (hc_lo_) of their own, so
  // that ARC_HC_LFUSE holds there too (2026-12-24): a chunk's FFN combine waits for its next layer while the other
  // chunks' layers run, and is done inside that mixer's norm (hc_cnorm) instead of hc_combine + hc_norm.
  // Bit for bit. No memory of its own: the rows lie in the residual buffers that idle during the loop, the engine's own
  // x_ and the segment's views past its last chunk, three chunks' in each. The last chunk keeps the engine's buffers
  // where every other one has rows of its own; a chunk without any combines at once, as before. ARC_HC_LFUSE=0: off,
  // ARC_HC_LFUSE=1: only outside this loop
  struct HcChunks {
    struct Rows { cl_mem out, lo; int ld = -1, il = -1; };
    Engine& e;
    const cl_mem out0, lo0;
    std::vector<Rows> rows;
    size_t cur = 0;
    // (free_x: the engine's own x_; nch: the segment's chunks)
    HcChunks(Engine& en, cl_mem free_x, int nch, bool on) : e(en), out0(en.hco_), lo0(en.hc_lo_) {
      e.hc_lfuse_seq_ = nch <= 1;
      if (!on || nch <= 1 || hc_lfuse_env() < 2 || !e.hp.hc || e.tp_on() || !e.hc_cnorm_ok(e.max_chunk)) return;
      const size_t a = 4096, M = e.max_chunk, ob = (M * e.hp.n_embd * 4 + a - 1) / a * a,
                   lb = (e.hc_lo_->size + a - 1) / a * a;
      std::vector<cl_mem> room{free_x};
      for (size_t v = nch; v < e.x_views_.size(); ++v) room.push_back(e.x_views_[v]);
      for (cl_mem r : room)
        for (size_t o = 0; o + ob + lb <= r->size && (int)rows.size() < nch - 1; o += ob + lb)
          rows.push_back({e.from(r, o), e.from(r, o + ob)});
      const bool all = (int)rows.size() == nch - 1;
      rows.resize(nch, {nullptr, nullptr});
      if (all) rows.back() = {out0, lo0};
    }
    // (chunk c's rows in place for its part of a layer)
    void enter(size_t c) {
      if (rows.empty()) return;
      rows[cur].ld = e.hc_pend_ld_, rows[cur].il = e.hc_pend_il_;
      const Rows& r = rows[cur = c];
      e.hc_pend_ld_ = r.ld, e.hc_pend_il_ = r.il;
      e.hc_lfuse_seq_ = r.out != nullptr;
      e.hco_ = r.out ? r.out : out0, e.hc_lo_ = r.lo ? r.lo : lo0;
    }
    void end() { e.hco_ = out0, e.hc_lo_ = lo0, e.hc_lfuse_seq_ = true, e.hc_pend_ld_ = -1, rows.clear(); }
    ~HcChunks() { end(); }
  };
  static int hc_lfuse_env() {
    static const int v = getenv("ARC_HC_LFUSE") ? atoi(getenv("ARC_HC_LFUSE")) : 2;
    return v;
  }
  bool hc_lfuse_ok(const Layer& L, int T) const {
    return hc_lfuse_env() != 0 && hc_lfuse_seq_ && hc_ctake_ok(T) && &L != &layers_.back() &&
           L.il + 1 != hp.ple_layer && (&L + 1)->il == L.il + 1;
  }
  std::string hc_shape_defs(int N) const {
    if (!hc_flat_on()) return std::string();
    return " -DHC_SHAPE -DHC_SE=" + std::to_string(hp.n_embd) + " -DHC_SHC=" + std::to_string(hp.hc_n) +
           " -DHC_SN=" + std::to_string(N) + " -DHC_SKP=" + std::to_string(hc_lr_pad()) +
           " -DHC_SLR=" + std::to_string(hp.hc_lr);
  }
  // ARC_HC_DOWN_WAVE=1 / 0, else the kind's (gemm::GpuDefaults::hc_down_wave): one token's hc_down1
  // without its last work-group a slice, whose 16 rows (Qwen4: 4 inject rows and 12 of padding) go to the other groups
  // (-DHC_TAIL, bit for bit): 2,048 sub-groups instead of 2,176, a B70's 2,048 hardware threads. Needs 16 other groups
  // ARC_HC_UP_RT=0 / 1 / 2, -1 or unset: the kind's (gemm::GpuDefaults::hc_up_rt, 0 on every kind until measured;
  // 2026-12-18): the 2-8 rows of a verification pass's hc_up1 in one token's forms. 1: every stream's dots before the
  // reductions (-DHC_UPN), 2: that and the shape as build constants (-DHC_SHAPE). Both were left to one token because
  // they spilled on the laptop's driver with rows (60 scratch messages at 8 rows with HC_UPN; 1,056-4,224 bytes a
  // thread with HC_SHAPE); a spill decides nothing by itself (docs/spills.md), the time does. The same sums in the same
  // order: bit for bit. A 4-row pass's hc_up1 on the laptop read 30 GB/s against one token's 47
  int hc_up_rt(int T) const {
    static const int env = getenv("ARC_HC_UP_RT") ? std::clamp(atoi(getenv("ARC_HC_UP_RT")), -1, 2) : -1;
    return T > 1 && T <= 8 ? (env >= 0 ? env : gemm_defaults().hc_up_rt) : 0;
  }
  bool hc_tail_ok(int T, int N) const {
    static const int env = getenv("ARC_HC_DOWN_WAVE") ? (atoi(getenv("ARC_HC_DOWN_WAVE")) != 0 ? 1 : 0) : -1;
    return (env >= 0 ? env == 1 : gemm_defaults().hc_down_wave) && T == 1 && hc_flat_on() && N % 16 == 0 && N >= 272;
  }
  // ARC_HC_W8 (1 on, 0 off, -1 the kind's), and whether a chunk's mixer takes its int8 GEMMs (see hc_mix)
  static int hc_w8_env() {
    static const int env = getenv("ARC_HC_W8") ? (atoi(getenv("ARC_HC_W8")) != 0 ? 1 : 0) : -1;
    return env;
  }
  bool hc_w8_ok(const GpuWeight& down, const GpuWeight& up) const {
    const bool can = hc_bf16() && down.type == GGML_Q8_0 &&
                     (up.type == kHcQ8S || up.type == kHcQ6S || up.type == kHcQ4S || up.type == GGML_Q8_0) &&
                     hp.hce() % 256 == 0 && hc_lr_pad() % 256 == 0;
    const bool on = hc_w8_env() >= 0 ? hc_w8_env() == 1 : gemm_defaults().hc_w8;
    // (the Arc 140T / 130T with ARC_HC_EXACT=1: Q4_K's own steps never reach hc_gemm_f32, #127; loaded only where the
    //  int8 GEMMs can take them, hc_int8_pair)
    const bool refused = up.type == kHcQ4S && hc_f32_rows_refused();
    static std::atomic<bool> said{false};
    if (can && refused && !on && !said.exchange(true))
      zlog::eprintf("inferzero: ARC_HC_W8=0 not taken on this GPU (Arc 140T / 130T) with ARC_HC_EXACT=1: the int8 "
                    "GEMMs, as hc_gemm_f32 lost the GPU there (#127)\n");
    return hcrows::int8_route(can, on, refused);
  }
  // cmb_ld >= 0: the combine before this mixer (hc_combine(cmb_ld, T)) is still to do; done inside the mixer where it
  // can be (ARC_HC_CFUSE), else first, as hc_combine
  // hc_up1 quantizes a token's mixed row itself (-DHC_UPQ): ARC_HC_UP1_QUANT=0 / 1, else GpuDefaults::hc_up1_quant
  bool hc_up1_quant() const {
    static const int e = getenv("ARC_HC_UP1_QUANT") ? atoi(getenv("ARC_HC_UP1_QUANT")) : -1;
    return e >= 0 ? e != 0 : gemm_defaults().hc_up1_quant;
  }
  // ARC_HC_DEC=0..3, else GpuDefaults::hc_dec: bit 1 stream-per-WG hc_down1 (-DHC_KS4, bit for bit with HC_KS=8),
  // bit 2 fast hc_up1 (-DHC_UP_OPT, bit for bit: stream-0 prefetch, idle-thread coalesced combine, single xs read,
  // 16-lane parallel UPQ, weight-once multi-row); 3 both
  int hc_dec_mode() const {
    static const char* s = getenv("ARC_HC_DEC");
    static const int e = [] {
      if (!s) return -1;
      const int v = atoi(s);
      if (v >= 0 && v <= 3) return v;
      zlog::eprintf("inferzero: ARC_HC_DEC=%s not supported (0..3): the default\n", s);
      return -1;
    }();
    return e >= 0 ? e : gemm_defaults().hc_dec;
  }
  // ARC_HC_DOWN_XT4=1 / 0, else GpuDefaults::hc_down_xt4: hc_down1 (HC_KS=8) with 4-float SLM reads
  // and a 2-barrier one-row RMS (-DHC_XT4, bit for bit; #295)
  static int hc_down_xt4_env() {
    static const int e = getenv("ARC_HC_DOWN_XT4") ? (atoi(getenv("ARC_HC_DOWN_XT4")) != 0 ? 1 : 0) : -1;
    return e;
  }
  // ARC_HC_W8_ONE=1 / 0, else the kind's gemm::GpuDefaults::hc_w8_one (fast mode only, KL-checked; #125, #307): a
  // prompt chunk's int8 down projection (ARC_HC_W8) in one pass with activation scales per 32 values, not two per 256
  bool hc_w8_one() const {
    static const int e = getenv("ARC_HC_W8_ONE") ? (atoi(getenv("ARC_HC_W8_ONE")) != 0 ? 1 : 0) : -1;
    return !fn_precise() && !q2mm_ && (e >= 0 ? e != 0 : hp.qwen4 && gemm_defaults().hc_w8_one);
  }
  void hc_mix(cl_mem normw, const GpuWeight& down, const GpuWeight& up, int T, int Mp, int act32, int r0, int want = -1,
              int cmb_ld = -1) {
    const int E = hp.n_embd, HC = hp.hc_n, W = hp.hce(), LD = down.N, LR = hp.hc_lr, KP = hc_lr_pad();
    float eps = hp.eps;
    const bool w8 = hc_w8_ok(down, up);
    // (the up projection and the mean in one launch, ARC_HC_UPMIX: zero/gemm/strategies/mixer.h. res: from the streams,
    //  ARC_HC_CNORM, until that form's first-use check says no)
    HcUpmixPlan ux;
    const bool one_dn = w8 && hc_w8_one();
    if (w8 && T > 8) {
      ux = plan_hc_upmix(up, KP, Mp);
      ux.res = ux.tm && hc_cnorm_ok(T) && r0 == 0 && hc_upmix_state_[hc_upmix_key(up, ux, true)] >= 0;
    }
    const bool take = hc_cfuse_ok(T) || (hc_cnorm_ok(T) && (ux.res || hc_cnorm_env() == 1));
    if (cmb_ld >= 0 && !(take && r0 == 0)) {
      hc_combine(cmb_ld, T, want);
      cmb_ld = -1;
    }
    const bool cmb = cmb_ld >= 0;
    const bool rinv_pre = !cmb && want >= 0 && hc_rinv_tag_ == want && hc_rinv_T_ == T && hc_rinv_x_ == x_ && r0 == 0;
    hc_rinv_tag_ = -1;  // (used once at most)
    // single tokens and up to 8 rows (a verification pass: each row computed exactly as a single token, -DHC_RT): two
    // fused kernels with f32 activations (norm + down + inject, then silu + up + gated mean) and the block input's
    // quantization; prompt chunks below: int8 GEMMs
    if (T <= 8 && W <= 10240 && KP <= 1024) {
      if (!hc_rinv_) hc_rinv_ = buf(64 * 4);
      int rr = r0, e = E, hc = HC, n = down.N, lr = LR, kp = KP;
      const std::string rt = T > 1 ? "-DHC_RT=" + std::to_string(T) : std::string();
      const std::string shp = hc_shape_defs(n), cmbd = cmb ? " -DHC_CMB" : "";
      if (cmb && !hc_cw_) hc_cw_ = buf(64 * 4);
      const bool tail = hc_tail_ok(T, n);
      // (ARC_HC_DOWN_AHEAD=1 / 0, else the kind's, gemm::GpuDefaults::hc_down_ahead: the row's weights read before
      //  the norm and the activations, -DHC_WAHEAD; the fixed shape, Q8 / Q8S weights)
      static const int wa_env = getenv("ARC_HC_DOWN_AHEAD") ? (atoi(getenv("ARC_HC_DOWN_AHEAD")) != 0 ? 1 : 0) : -1;
      const bool wahead = (wa_env >= 0 ? wa_env == 1 : gemm_defaults().hc_down_ahead) && !shp.empty() &&
                          down.type != GGML_F32 && down.type != GGML_BF16 && down.type != kHcQ6S;
      // (ARC_HC_UPN, 2026-12-07: hc_up1 with every stream's row loaded before the reductions, -DHC_UPN; bit for bit.
      //  Single tokens only: with 8 rows and Q8S its HC x 8 sums spill on mtl / dg2-g10 (60 scratch messages, ocloc
      //  26.24); the verification passes keep the other form, the same sums. On by default since 2026-12-07 with
      //  ARC_HC_RINV (faster on the laptop's Xe-LPG, a B580 and a B390, see hc_combine); =0 off)
      static const bool upn_env = !getenv("ARC_HC_UPN") || atoi(getenv("ARC_HC_UPN")) != 0;
      const int urt = hc_up_rt(T);  // (ARC_HC_UP_RT: the rows' forms, above)
      const std::string upn =
          upn_env && HC <= 8 && (T == 1 || urt >= 1) ? " -DHC_UPN=" + std::to_string(HC) : std::string();
      // (hc_up1 with the shape for one row only: built so for 3-8 rows it spilled on the laptop's driver, 1,056-4,224
      //  bytes a thread, F32 and Q8S alike; hc_down1 did not at any row count)
      // (ARC_HC_UP1_QUANT, one token: hc_up1 quantizes the mixed row itself, -DHC_UPQ, quant_rows' launch saved; the
      //  same int8 rows, scales and sums. Per-32 scales only (one token's), and not with H8's float copy)
      const bool upq = T == 1 && act32 == 1 && h8f_defs_.empty() && E % 32 == 0 && hc_up1_quant();
      // (a verification pass's hc_up1 without the shape: its local array sized to KP anyway, -DHC_SKPC; bit for bit)
      const int dec = hc_dec_mode();
      const bool q_dn = down.type == GGML_Q8_0 || down.type == kHcQ8S;
      const bool q_up = up.type == GGML_Q8_0 || up.type == kHcQ8S || up.type == kHcQ6S;
      // (-DHC_KS4: 1 full stream/WG (grid y = HC = 4), SLM T * E * 4 <= 32 KiB so every GPU fits >= 2 WGs/core)
      const bool ks4 = (dec & 1) != 0 && !shp.empty() && q_dn && HC == 4 && E % 512 == 0 && T * E * 4 <= 32768;
      // (-DHC_UP_OPT: fast Q8/Q8S/Q6S hc_up1 for KP == LR == 256, both 1-token and 2..8-row verification;
      //  Q4S rows since 2026-12-27: one token that is quantized there, bit for bit)
      const bool one_q = T == 1 && upq && HC == 4 && n <= 384;
      const bool up_opt = (dec & 2) != 0 && !shp.empty() && KP == 256 && LR == 256 &&
                          (up.type == kHcQ4S ? one_q : q_up && (T > 1 || !upq || one_q));
      const bool tail_on = tail && !ks4;
      const bool wahead_on = wahead && !ks4;
      const int xt4_e = hc_down_xt4_env();
      const bool xt4_want = xt4_e >= 0 ? xt4_e == 1 : gemm_defaults().hc_down_xt4;
      const bool xt4_type = down.type != kHcQ6S && down.type != kHcQ4S;
      const bool xt4 = xt4_want && !shp.empty() && xt4_type && !tail_on && !wahead_on && !ks4;
      if (dec > 0 || xt4_want) {
        static std::once_flag dec_once;
        std::call_once(dec_once, [&] {
          if (ks4 || xt4 || up_opt)
            zlog::eprintf("inferzero: HC mixers' fast decode forms (ARC_HC_DEC=%d%s):%s%s%s\n", dec,
                          xt4 ? ", ARC_HC_DOWN_XT4=1" : "", ks4 ? " hc_down1 (-DHC_KS4)" : "",
                          xt4 ? " hc_down1 (-DHC_XT4)" : "", up_opt ? " hc_up1 (-DHC_UP_OPT)" : "");
          else if (dec > 0)
            zlog::eprintf("inferzero: ARC_HC_DEC=%d%s not taken for this shape/type (E=%d HC=%d LR=%d KP=%d T=%d)\n",
                          dec, xt4_want ? " / ARC_HC_DOWN_XT4=1" : "", E, HC, LR, KP, T);
        });
      }
      if (xt4_e == 1 && !xt4) {
        static std::once_flag xt4_skip;
        std::call_once(xt4_skip, [&] {
          zlog::eprintf("inferzero: ARC_HC_DOWN_XT4=1 left out (%s)\n",
                        ks4 ? "-DHC_KS4 is on"
                            : wahead_on ? "-DHC_WAHEAD is on"
                                        : tail_on ? "-DHC_TAIL is on"
                                                  : shp.empty() ? "requires -DHC_SHAPE"
                                                                : "requires Q8/Q8S/BF16/F32");
        });
      }
      const bool ushp = T == 1 || urt == 2 || up_opt;
      const std::string skpc = !ushp ? " -DHC_SKPC=" + std::to_string((KP + 255) / 256 * 256) : std::string();
      const std::string udefs = rt + hc_weight_defs(up) + (up_opt ? std::string() : upn) + (ushp ? shp : skpc) + cmbd +
                                (upq ? " -DHC_UPQ" : "") + (up_opt ? " -DHC_UP_OPT" : "");
      const std::string d1 = rt + hc_weight_defs(down) + (rinv_pre ? " -DHC_RINV" : "") + shp + cmbd +
                             (tail_on ? " -DHC_TAIL=" + std::to_string(n - 16) : std::string()) +
                             (wahead_on ? " -DHC_WAHEAD" : "") + (ks4 ? " -DHC_KS4" : "") +
                             (xt4 ? " -DHC_XT4" : "");
      cl_kernel k1 = shp.empty() ? kernel("ops", d1, "hc_down1") : kernel_soft("ops", d1, "hc_down1");
      cl_kernel k2 = shp.empty() || !k1 ? nullptr : kernel_soft("ops", udefs, "hc_up1");
      if (!shp.empty() && (!k1 || !k2)) {  // (the forms without the shape, this mixer again: nothing launched yet)
        hc_flat_failed_ = true;
        LOG_WRN("inferzero: a mixer with its shape as build constants failed to build (%s, %d rows): the forms "
                "without it from now on, the same results (ARC_HC_FLAT=0 does so from the start)\n",
                k1 ? "hc_up1" : "hc_down1", T);
        hc_mix(normw, down, up, T, Mp, act32, r0, -1, cmb_ld);
        return;
      }
      set_args(k1, 0, x_, rr, normw, e, hc, eps, down.raw, n, hc_xn_, hc_rinv_);
      if (cmb) {  // (the combine's operands, after hc_down1's 10 arguments: hc_combine's but its ld, one row)
        int off = hp.hc_lr;
        set_args(k1, 10, hco_, hc_lo_, off, hc_cw_);
      }
      size_t g1[2] = {(size_t)256 * ((n + 15) / 16 - (tail_on ? 1 : 0)), ks4 ? (size_t)HC : 8}, l1[2] = {256, 1};
      // (each launch's bytes for --prof-gen's rate, every array counted once: the weights, the residual rows and the
      //  norm's weights read, the partial sums written / read, the mixed rows and the block input's int8 rows written;
      //  with the combine inside, the block output read too and the streams written by hc_up1)
      const uint64_t res_b = (uint64_t)4 * W * T, nw_b = (uint64_t)4 * W, part_b = (uint64_t)4 * 8 * n * T;
      launch_bytes(raw_bytes(down) + res_b + nw_b + part_b + (cmb ? (uint64_t)4 * E : 0));
      run("hc_down1", k1, 2, g1, l1);
      if (!k2) k2 = kernel("ops", udefs, "hc_up1");
      set_args(k2, 0, x_, rr, normw, hc_rinv_, hc_xn_, n, hc_lo_, lr, kp, e, hc, up.raw, hco_);
      if (cmb) set_args(k2, 13, hc_cw_);  // (the streams' combine weights, hc_down1 wrote them)
      if (upq) {
        int mp = Mp;
        set_args(k2, cmb ? 14 : 13, aq_, asc_, absum_, mp);
      }
      size_t g2 = upq ? (size_t)512 * (E / 32) : (size_t)256 * ((E + 15) / 16), l2 = upq ? 512 : 256;
      const uint64_t q_b = upq ? (uint64_t)Mp * (E + E / 32 * 4 + E / 16 * 2) : 0;  // (the int8 rows, scales, sums)
      launch_bytes(raw_bytes(up) + part_b + res_b + nw_b + (uint64_t)4 * E * T + (cmb ? res_b : 0) + q_b);
      run("hc_up1", k2, 1, &g2, &l2);
      rd_bytes += raw_bytes(down) + raw_bytes(up);
      // (a launch of its own: inside hc_up1 the last work-group to finish quantized a superblock, with fences and a
      //  counter, slower on every kind measured: a B60 7 %, a B70 7.2 %, 3 B50s 3.6 %, the laptop 1.7 %; removed
      //  2026-12-13, docs/before-after.md)
      if (upq) h8_last_K_ = -1;  // (new rows in aq_, as quant_rows notes)
      else quant_rows(hco_, E, Mp, T, act32);
      return;
    }
    // (ARC_HC_W8=1, 2026-12-08, opt-in: where the mixers take f32 (Qwen4's both modes, hc_bf16()) and their rows are
    //  exact int8 (ARC_HC_Q8EXACT's Q8_0 down / Q8S or Q8_0 up), both projections as int8 GEMMs with two passes: the
    //  rows' int8 values, then their rounding residual quantized again, added; per-256 activation scales (the model's
    //  other GEMMs may take per 32). A two-pass model (q2mm_, Qwen4's) stores the residual with the values (Q2_AQ) and
    //  its GEMMs take both passes; otherwise the residual is quantized and run as a second, accumulating pass.
    //  KL against f32, Qwen4 UD-IQ4_XS, 480 tokens: precise 0.0038 prose / 0.0017 code (f32 mixers 0.0023 / 0.0012; a
    //  4-pass emulation, the rounding's floor, 0.0039 / 0.0013); one pass, emulated, 0.017 / 0.020: too coarse)
    //  ARC_HC_W8=0 / 1, else the kind's default: gemm::KindEntry::hc_w8, on the B-series and Xe3-LPG since 2026-12-08;
    //  the line below only where the switch asks for it)
    if (hc_w8_env() == 1 && !w8) {
      static bool why_logged = false;
      if (!why_logged) {
        why_logged = true;
        zlog::eprintf("ARC_HC_W8: not taken (f32 rows' mode %d, down type %d, up type %u, HC x E %d, K of up %d)\n",
                      (int)hc_bf16(), (int)down.type, (unsigned)up.type, HC * E, KP);
      }
    }
    const int npass = q2mm_ ? 1 : 2;  // (a two-pass model: each call takes both)
    const int a32m = w8 ? one_dn : act32;  // (the down projection's activation scales: per 256 in two passes)
    int* ux_state = nullptr;
    cl_kernel kx = nullptr;
    if (w8) {
      ux_state = &hc_upmix_state_[hc_upmix_key(up, ux, ux.res)];
      kx = ux.tm && *ux_state >= 0 ? hc_upmix_kernel(up, ux) : nullptr;
      if (ux.tm && !kx && (ux.xmx8 || ux.rows2d)) {  // (that form does not build: the one without it)
        (ux.xmx8 ? hc_upmix_x8_failed_ : hc_upmix_2d_failed_) = true;
        ux = plan_hc_upmix(up, KP, Mp);
        ux.res = ux.tm && hc_cnorm_ok(T) && r0 == 0 && hc_upmix_state_[hc_upmix_key(up, ux, true)] >= 0;
        ux_state = &hc_upmix_state_[hc_upmix_key(up, ux, ux.res)];
        kx = ux.tm && *ux_state >= 0 ? hc_upmix_kernel(up, ux) : nullptr;
      }
      if (ux.tm && !kx) *ux_state = -1;
    }
    std::optional<zrt::LaunchReal> real_;  // (the first use's check, for real under runz --spill-dry: zero/clrt.h)
    if (kx && !*ux_state) real_.emplace();
    const bool xres = kx && ux.res, nres = xres && !q2mm_ && !one_dn;  // (nres: the norm makes the residual's rows too)
    // (hc_gate_'s parts: the residual's rows, scales and sums, then the 1 / rms)
    const size_t gq = (size_t)max_chunk * W, gs = gq + (size_t)max_chunk * (W / 256) * 4,
                 gr = gs + (size_t)max_chunk * (W / 16) * 2;
    {
      const bool noxn = xres && *ux_state > 0;
      const std::string defs = std::string(cmb ? " -DHN_ADD" : "") + (xres ? " -DHN_RINV" : "") +
                               (noxn ? " -DHN_NOXN" : "") + (nres ? " -DHN_RES" : "") +
                               (hc_cnorm_vec() || hc_cnorm_slm() ? " -DHN_VEC" : "") +
                               (hc_cnorm_slm() ? " -DHN_SLM=" + std::to_string(HC * E) : std::string()) +
                               (hc_cnorm_ilp() ? " -DHN_HC=" + std::to_string(HC) : std::string());
      cl_kernel k = kernel("ops", defs, "hc_norm_quant");
      int rr = r0, e = E, hc = HC, mm = Mp, tt = T, a32 = a32m, off = LR, a = 13;
      set_args(k, 0, x_, rr, normw, e, hc, mm, tt, eps, hc_xn_, aq_, asc_, absum_, a32);
      if (cmb) set_args(k, a, hco_, hc_lo_, cmb_ld, off), a += 4;
      if (xres) set_args(k, a, from(hc_gate_, gr)), a += 1;
      if (nres) set_args(k, a, hc_gate_, from(hc_gate_, gq), from(hc_gate_, gs));
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      // (--prof's bytes, a valid row's: the streams read; with the combine its operand read and the streams written;
      //  xn unless noxn; the int8 rows with their scales and sums, twice in the two-pass layout, again with nres; w
      //  once)
      const uint64_t hce = (uint64_t)HC * E, qrow = hce + hce / (a32m ? 32 : 256) * 4 + hce / 16 * 2;
      const uint64_t row = hce * 4 + (cmb ? (uint64_t)E * 4 + hce * 4 : 0) + (noxn ? 0 : hce * 4) +
                           qrow * (q2mm_ ? 2 : 1) * (nres ? 2 : 1);
      launch_bytes(row * T + hce * 4);
      run(cmb ? "hc_cnorm" : "hc_norm", k, 2, gws, lws);
    }
    // (ARC_HC_F32=1: the prompt chunk's mixers with f32 activations as single tokens have them, hc_gemm_f32; Flash Next
    //  is sensitive there: the f32 reference with int8 mixer inputs drifts by KL 0.06 on its own)
    // (1: both projections, 2: the down projection only, 3: the up projection only)
    // (4, the default since 20 Oct: the up projection's input as two int8 passes, the values then their rounding
    //  residual, accumulated: KL 0.0647 -> 0.0483 against the f32 reference, prompts 5-7 % slower; 0: one int8 pass)
    // (BF16 mixer rows: always the f32 GEMMs, mode 1)
    // (the environment's mode read once; precise mode, a variant's option, asked every time)
    static const int env_mode = [] {
      const int m = getenv("ARC_HC_F32") ? atoi(getenv("ARC_HC_F32")) : 4;
      if (m < 0 || m > 4) zlog::eprintf("ARC_HC_F32=%d: not 0..4, the int8 mixers\n", m);
      return m < 0 || m > 4 ? 0 : m;
    }();
    const int f32_mode = hc_bf16() ? 1 : env_mode;
    static bool hc_logged = false;
    if (!hc_logged && !w8) {  // (ARC_HC_W8 taken: its own line below)
      hc_logged = true;
      static const char* names[] = {"int8", "f32 down + up", "f32 down", "f32 up", "two-pass int8 up"};
      zlog::eprintf("HC mixers of prompt chunks: %s (ARC_HC_F32=%d)\n", f32_mode >= 0 && f32_mode <= 4 ? names[f32_mode] : "int8", f32_mode);
    }
    const bool f32_down = f32_mode == 1 || f32_mode == 2, f32_up = f32_mode == 1 || f32_mode == 3;
    // (the f32 strategy, zero/gemm/strategies/f32.h: hc_gemm_f32's tiles at any rows)
    auto gemm_f32 = [&](cl_mem in, int ld_in, int K, int lo_in, const GpuWeight& w, int N, cl_mem C, int ldc) {
      gemm::F32In a;
      a.in = in, a.ld_in = ld_in, a.K = K, a.lo_in = lo_in, a.w = w.raw, a.wtype = (int)w.type, a.N = N, a.C = C;
      a.ldc = ldc, a.T = T, a.Mp = Mp, a.tiles_from = 0;
      linear_f32("hc_gemm_f32", a);
    };
    // (hco_ = the mean over the streams of xn * sigmoid(gate), and its int8 rows; fused: hco_ holds it, the rows only)
    auto gate_mean = [&](bool fused) {
      cl_kernel k = kernel("ops", chunk_grf(T) + (fused ? "-DHC_MEAN" : ""), "hc_gate_mean_quant");
      int e = E, hc = HC, mm = Mp, tt = T, a32 = act32;
      set_args(k, 0, hc_xn_, hc_gate_, e, hc, mm, tt, hco_, aq_, asc_, absum_, a32);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      run("hc_mix", k, 2, gws, lws);
    };
    if (w8) {
      static bool w8_logged = false;
      if (!w8_logged) {
        w8_logged = true;
        zlog::eprintf("HC mixers of prompt chunks: int8, two passes, per-256 scales%s (ARC_HC_W8=1)\n",
                      one_dn ? "; the down projection in one, per-32 (ARC_HC_W8_ONE)" : "");
      }
      const int K1 = HC * E;
      auto down_two = [&] {  // (the tile GEMM's launches, one a pass)
        for (int pass = 0; pass < (one_dn ? 1 : npass); ++pass) {
          struct Rows {  // (the norm made the residual's rows: this pass reads them)
            Engine& e;
            cl_mem a, s, b;
            ~Rows() { e.aq_ = a, e.asc_ = s, e.absum_ = b; }
          } rows{*this, aq_, asc_, absum_};
          if (pass && nres) {
            aq_ = hc_gate_, asc_ = from(hc_gate_, gq), absum_ = from(hc_gate_, gs);
          } else if (pass) {  // (the residual of hc_norm_quant's rows, quantized the same way)
            cl_kernel k = kernel("ops", "", "hc_xn_quant_res");
            int kk = K1, mm = Mp, tt = T, a32 = 0;
            set_args(k, 0, hc_xn_, kk, mm, tt, aq_, asc_, absum_, a32);
            size_t gws[2] = {(size_t)16 * K1 / 256, (size_t)Mp}, lws[2] = {16, 1};
            run("hc_norm", k, 2, gws, lws);
          }
          linear("hc_down", down, Mp, hc_lo_, LD, 0, pass, one_dn);
        }
      };
      // (ARC_HC_DOWN2: both passes in one launch, where the norm made the residual's rows or q2mm_ laid out both;
      //  under q2mm_ && !q2_off_, npass is 1 because linear() runs both passes internally)
      const bool q2 = q2mm_ && !q2_off_;
      const int dform = nres || q2 ? hc_down2_form(down, Mp) : 0;
      int* dstate = dform ? &hc_down2_state_[dform] : nullptr;
      cl_kernel kd = dform && *dstate >= 0 ? hc_down2_kernel(dform) : nullptr;
      if (dform && !kd) *dstate = -1;
      if (kd) {
        std::optional<zrt::LaunchReal> dreal;  // (the first use's check, for real under runz --spill-dry)
        if (!*dstate) dreal.emplace();
        const cl_mem a1 = q2 ? from(aq_, q2_aq_) : hc_gate_;
        const cl_mem s1 = q2 ? from(asc_, q2_sc_) : from(hc_gate_, gq);
        hc_down2(kd, dform, down, Mp, aq_, asc_, a1, s1, hc_lo_, LD);
        if (!*dstate) hc_down2_first_use(dform, Mp, hc_lo_, LD, down_two);
      } else {
        down_two();
      }
      // (one pass of the up projection's int8 rows: the values, or with pass 1 their rounding residual)
      auto lo_quant = [&](int pass, cl_mem aq, cl_mem asc, cl_mem absum) {
        cl_kernel k = kernel("ops", "", pass ? "hc_lo_quant_res" : "hc_lo_quant");
        int lr = LR, ld = LD, kp = KP, hc = HC, mm = Mp, tt = T, a32 = 0;
        set_args(k, 0, hc_lo_, lr, ld, kp, hc, mm, tt, aq, asc, absum, a32);
        size_t gws[2] = {(size_t)16 * KP / 256, (size_t)Mp}, lws[2] = {16, 1};
        run("hc_lo", k, 2, gws, lws);
      };
      auto up_mean = [&] {  // (the separate launches: each pass's up GEMM, then the gated mean)
        for (int pass = 0; pass < npass; ++pass) {
          lo_quant(pass, aq_, asc_, absum_);
          if (up.type == GGML_Q8_0) {
            linear("hc_up", up, Mp, hc_gate_, W, 0, pass, false);
          } else {
            cl_kernel kq = kernel("ops", up.type == kHcQ6S ? "-DHCF_ROWS=16 -DHC_Q6S" : "-DHCF_ROWS=16",
                                  up.type == kHcQ4S ? "hc_gemm_q4s" : "hc_gemm_q8s");
            int kk = KP, nn = W, lc = W, mm2 = Mp, ac = pass;
            set_args(kq, 0, aq_, asc_, kk, up.raw, nn, hc_gate_, lc, mm2, ac);
            size_t g2[2] = {(size_t)256 * ((W + 255) / 256), (size_t)(Mp + 15) / 16}, l2[2] = {256, 1};
            run("hc_up", kq, 2, g2, l2);
          }
        }
        gate_mean(false);
      };
      if (!kx) return up_mean();
      // (hc_upmix takes the two passes' rows at once: where the model has no two-pass layout, the residual's go behind
      //  the values', KP bytes a token in buffers of K = HC x E)
      const size_t M = max_chunk;
      const cl_mem a1 = from(aq_, q2mm_ ? q2_aq_ : M * KP), s1 = from(asc_, q2mm_ ? q2_sc_ : M * 4);
      lo_quant(0, aq_, asc_, absum_);
      if (!q2mm_) lo_quant(1, a1, s1, from(absum_, M * 32));
      hc_upmix(kx, up, ux, Mp, aq_, asc_, a1, s1, normw, xres ? from(hc_gate_, gr) : nullptr);
      gate_mean(true);
      if (!*ux_state) hc_upmix_first_use(hc_upmix_key(up, ux, ux.res), Mp, act32, up_mean);
      return;
    } else if (f32_down) {
      gemm_f32(hc_xn_, HC * E, HC * E, 0, down, LD, hc_lo_, LD);
    } else
      linear("hc_down", down, Mp, hc_lo_, LD, 0, 0, act32);
    if (f32_up) {
      gemm_f32(hc_lo_, LD, KP, 1, up, W, hc_gate_, W);
    } else {
      {
        cl_kernel k = kernel("ops", "", "hc_lo_quant");
        int lr = LR, ld = LD, kp = KP, hc = HC, mm = Mp, tt = T, a32 = act32;
        set_args(k, 0, hc_lo_, lr, ld, kp, hc, mm, tt, aq_, asc_, absum_, a32);
        size_t gws[2] = {(size_t)16 * KP / 256, (size_t)Mp}, lws[2] = {16, 1};
        run("hc_lo", k, 2, gws, lws);
      }
      linear("hc_up", up, Mp, hc_gate_, W, 0, 0, act32);
      if (f32_mode == 4 && !q2mm_) {  // (two-pass matmuls: hc_lo_quant stored the residual already)
        cl_kernel k = kernel("ops", "", "hc_lo_quant_res");
        int lr = LR, ld = LD, kp = KP, hc = HC, mm = Mp, tt = T, a32 = act32;
        set_args(k, 0, hc_lo_, lr, ld, kp, hc, mm, tt, aq_, asc_, absum_, a32);
        size_t gws[2] = {(size_t)16 * KP / 256, (size_t)Mp}, lws[2] = {16, 1};
        run("hc_lo", k, 2, gws, lws);
        linear("hc_up", up, Mp, hc_gate_, W, 0, 1, act32);
      }
    }
    gate_mean(false);
  }
  // The input rows of the models with streams: rows 0 .. T - 1 of x_host_ (n_embd floats each) into x_ as hc_n copies
  // a row, the rows T .. Mp - 1 zero. A prompt chunk uploads the rows once and hc_streams copies them on the GPU
  // (hco_ holds them: the first mixer writes it only after this), where the host filled, copied and uploaded all the
  // streams: 134 MB for 4,096 rows of Qwen4. Up to 8 rows are laid out on the host, no launch.
  void write_streams(int T, int Mp) {
    const int E = hp.n_embd, HC = hp.hc_n;
    const size_t W = (size_t)hp.hce();
    if (T > 8 && hco_ && E % 16 == 0) {
      // (blocking: x_host_ is refilled by the next chunk; in order, so hco_'s readers of before are done)
      const size_t bytes = (size_t)T * E * 4;
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, hco_, CL_TRUE, 0, bytes, x_host_.data(), 0, nullptr, nullptr));
      cl_kernel k = kernel("ops", "", "hc_streams");
      set_args(k, 0, hco_, x_, E, HC, T);
      size_t gws[2] = {16, (size_t)Mp}, lws[2] = {16, 1};
      launch_bytes((uint64_t)T * E * 4 + (uint64_t)Mp * W * 4);
      run("hc_streams", k, 2, gws, lws);
      return;
    }
    // (in place, from the last row back: a row's streams start at or after the end of the rows before it)
    float* const h = x_host_.data();
    for (int t = T - 1; t >= 0; --t)
      for (int c = HC - 1; c >= 0; --c) memmove(h + t * W + (size_t)c * E, h + (size_t)t * E, (size_t)E * 4);
    std::fill(h + T * W, h + Mp * W, 0.0f);
    // (Flash Next's one-token step: from staging, no round trip (design-step-waits.md step 2). Not DeepSeek-V4.1's
    //  yet: its ds_prepare writes wait anyway, and it is not on the laptop to check bit for bit)
    if (T == 1 && !hp.ds41)
      write_nowait(nw_x_, x_, 0, h, Mp * W * 4);
    else
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, x_, CL_TRUE, 0, Mp * W * 4, h, 0, nullptr, nullptr));
  }

  // x_ streams += 2 sigmoid(inject / hc_n) * block output (hco_), inject = columns hc_lr.. of hc_lo_ (row stride ld)
  // tag: 2 il + block, for the mixer after it (ARC_HC_RINV); -1 none
  void hc_combine(int ld, int T, int tag = -1) {
    int l = ld, off = hp.hc_lr, e = hp.n_embd, hc = hp.hc_n;
    // (ARC_HC_RINV, 2026-12-07: up to 8 rows, the next mixer's streams' 1 / rms computed here, hc_combine_rms, as
    //  hc_down1's prologue computes them: bit for bit; the next hc_mix that names this tag uses them, -DHC_RINV.
    //  On by default since 2026-12-07, measured with ARC_HC_UPN and a third form since removed: the same tokens,
    //  faster on three kinds: the laptop's Xe-LPG +3.6 % tok/s (Qwen4 precise, off / on / on / off); a B580 the mixer kernels' time
    //  -23 % (#123); a B390 with slow RAM 14.7 -> 20.3 tok/s (#126). =0 turns each off)
    static const bool rinv_env = !getenv("ARC_HC_RINV") || atoi(getenv("ARC_HC_RINV")) != 0;
    hc_rinv_tag_ = -1;
    if (rinv_env && tag >= 0 && T <= 8 && hc * T <= 64 && hp.hce() <= 10240 && hc_lr_pad() <= 1024) {
      if (!hc_rinv_) hc_rinv_ = buf(64 * 4);
      // (the width as hc_down1 has it: a build constant where its shape is one, hc_shape_defs)
      const std::string cre = hc_flat_on() ? "-DHC_CRE=" + std::to_string(e) : std::string();
      cl_kernel k = kernel("ops", cre, "hc_combine_rms");
      float eps = hp.eps;
      set_args(k, 0, x_, hco_, hc_lo_, l, off, e, hc, eps, hc_rinv_);
      size_t gws[3] = {256, (size_t)hc, (size_t)T}, lws[3] = {256, 1, 1};
      launch_bytes((uint64_t)4 * hp.hce() * T * 2 + (uint64_t)4 * e * T);
      run("hc_combine_rms", k, 3, gws, lws);
      hc_rinv_tag_ = tag;
      hc_rinv_T_ = T;
      hc_rinv_x_ = x_;
      return;
    }
    cl_kernel k = kernel("ops", "", "hc_combine");
    set_args(k, 0, x_, hco_, hc_lo_, l, off, e, hc);
    size_t gws[2] = {(size_t)hp.hce(), (size_t)T};
    run("hc_combine", k, 2, gws, nullptr);
  }
  // the token ids before the current position, from the PLE layer's state (restored with snapshots / sessions)
  void ple_sync() {
    if (!has_ple()) return;
    int32_t v[2] = {0, 0};
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, layers_[ple_local()].conv_state, CL_TRUE, ple_tok_off(), 8, v, 0, nullptr,
                                 nullptr));
    ple_prev_[0] = v[0] - 1;  // (stored + 1: a reset state of zeros reads as "no token")
    ple_prev_[1] = v[1] - 1;
    ple_known_ = true;
  }
  // forward()'s refresh of the token ids before pos: the read only when the host's pair may be stale (ple_known_).
  // ARC_PLE_CHECK=1 (a test): the read every time, compared with the host's pair; a difference ends the run
  void ple_refresh() {
    if (!has_ple()) return;
    static const bool check = getenv("ARC_PLE_CHECK") && atoi(getenv("ARC_PLE_CHECK")) != 0;
    if (!ple_known_) return ple_sync();
    if (!check) return;
    const int was[2] = {ple_prev_[0], ple_prev_[1]};
    ple_sync();
    if (was[0] != ple_prev_[0] || was[1] != ple_prev_[1]) {
      LOG_ERR("ARC_PLE_CHECK: the host's PLE token ids (%d, %d) differ from the GPU's (%d, %d) at position %d\n", was[0],
              was[1], ple_prev_[0], ple_prev_[1], pos);
      std::exit(9);
    }
  }
  void ple_embed_tokens(const int* tokens, int T, const float* const* med = nullptr) {
    if (!has_ple()) return;
    if (!med) med = media_rows(tokens, T);
    if (med) {  // (an image's rows: <|image_pad|> in the n-gram hash, as forward_embd)
      std::vector<int> ids(tokens, tokens + T);
      for (int t = 0; t < T; ++t)
        if (med[t]) ids[t] = hp.ple_img >= 0 ? hp.ple_img : (int)hp.ple_eos;
      ple_embed(ids.data(), T);
    } else {
      ple_embed(tokens, T);
    }
  }
  // n-gram rows of the chunk's tokens (host hash, rows read from the table in the GGUF) into ple_emb_; advances the
  // token history (host and the PLE layer's state). llama.cpp qwen4exp: predecessors that are missing (sequence
  // start) or an EOS cut the window; everything at or before the cut reads as EOS. An image's rows (forward_embd)
  // are <|image_pad|> here, ple.image_token_id, as the model's own input ids have them.
  void ple_embed(const int* tokens, int T) {
    if (!has_ple()) return;
    const int pl = ple_local();
    const auto h0 = hclk::now();
    // (and the longest one-token read, hst_ple_max1_ms_: is a slow generation step a cold row of the table? #122)
    struct Acc {
      double& t;
      double& mx;
      bool one;
      hclk::time_point a;
      ~Acc() {
        const double d = hms(a);
        t += d;
        if (one) mx = std::max(mx, d);
      }
    } acc{hst_ple_ms_, hst_ple_max1_ms_, T == 1, h0};
    if (!batch_.empty()) {  // a batched pass: each sequence's rows after its slot's token ids, into its slot's state
      for (const BatchSeq& q : batch_) {
        SlotHost& h = slot_host_[q.slot];
        ple_rows(tokens + q.row, q.n, h.ple_prev[0], h.ple_prev[1], q.row);
      }
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, ple_emb_, CL_TRUE, 0, (size_t)T * hp.n_embd * 4, ple_host_.data(), 0,
                                    nullptr, nullptr));
      for (const BatchSeq& q : batch_) {
        SlotHost& h = slot_host_[q.slot];
        const int* tk = tokens + q.row;
        h.ple_prev[1] = q.n >= 2 ? tk[q.n - 2] : h.ple_prev[0];
        h.ple_prev[0] = tk[q.n - 1];
        const int32_t v[2] = {h.ple_prev[0] + 1, h.ple_prev[1] + 1};
        point_to(q.slot);
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, layers_[pl].conv_state, CL_TRUE, ple_tok_off(), 8, v, 0, nullptr,
                                      nullptr));
      }
      ple_known_ = false;  // (the slots' pairs went to their records, not to ple_prev_; the next forward reads)
      return;
    }
    ple_rows(tokens, T, ple_prev_[0], ple_prev_[1], 0);
    // (a one-token step: both writes from staging of their own, no round trip; design-step-waits.md step 2)
    if (T == 1)
      write_nowait(nw_ple_emb_, ple_emb_, 0, ple_host_.data(), (size_t)T * hp.n_embd * 4);
    else
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, ple_emb_, CL_TRUE, 0, (size_t)T * hp.n_embd * 4, ple_host_.data(), 0, nullptr, nullptr));
    ple_prev_[1] = T >= 2 ? tokens[T - 2] : ple_prev_[0];
    ple_prev_[0] = tokens[T - 1];
    const int32_t v[2] = {ple_prev_[0] + 1, ple_prev_[1] + 1};
    if (T == 1)
      write_nowait(nw_ple_st_, layers_[pl].conv_state, ple_tok_off(), v, 8);
    else
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, layers_[pl].conv_state, CL_TRUE, ple_tok_off(), 8, v, 0, nullptr,
                                    nullptr));
    ple_known_ = true;  // (the pair just queued is the host's: in order before any later read)
  }
  // the table's rows for tokens[0 .. T) after the token ids p0 (just before) and p1, (ple_ng - 1) * ple_per a token
  std::vector<const uint8_t*> ple_addr(const int* tokens, int T, int p0, int p1) const {
    const int ng = hp.ple_ng, per = hp.ple_per;
    const int64_t eos = hp.ple_eos;
    const size_t prb = ple_table_->nbytes / ple_table_->dims[1], nh = (size_t)(ng - 1) * per;
    std::vector<const uint8_t*> a((size_t)T * nh);
    for (int t = 0; t < T; ++t) {
      int64_t ctxv[8];
      ctxv[0] = tokens[t];
      bool cut = false;
      for (int sft = 1; sft < ng; ++sft) {
        const int j = t - sft;
        const int64_t tk = cut ? -1 : j >= 0 ? tokens[j] : j == -1 ? p0 : j == -2 ? p1 : -1;
        cut = cut || tk < 0 || tk == eos;
        ctxv[sft] = cut ? eos : tk;
      }
      for (int n = 2; n <= ng; ++n) {
        uint64_t mixed = (uint64_t)ctxv[0] * (uint64_t)hp.ple_mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctxv[j] * (uint64_t)hp.ple_mult[j];
        for (int g = 0; g < per; ++g) {
          const int h = (n - 2) * per + g;
          const uint64_t row = mixed % (uint64_t)hp.ple_voc[h] + (uint64_t)hp.ple_off[h];
          a[(size_t)t * nh + h] = ple_table_->data + row * prb;
        }
      }
    }
    return a;
  }
  // those rows into ple_host_ rows r0 .. (asked for in one list first: prefetch_rows, 2026-12-13)
  void ple_rows(const int* tokens, int T, int p0, int p1, int r0) {
    const int nh = (hp.ple_ng - 1) * hp.ple_per, dim = hp.ple_dim, E = hp.n_embd;
    const std::vector<const uint8_t*> a = ple_addr(tokens, T, p0, p1);
    plat::prefetch_rows(a, ple_table_->nbytes / ple_table_->dims[1]);
#pragma omp parallel for if (T > 16)
    for (int t = 0; t < T; ++t)
      for (int h = 0; h < nh; ++h)
        dequant_row(ple_table_->type, a[(size_t)t * nh + h], dim, &ple_host_[(size_t)(r0 + t) * E + (size_t)h * dim]);
  }
  // The rows of the prompt's next T tokens (two tokens of the prompt before them) read in on a thread while the GPU
  // works on the tokens before: forward's next chunk or segment then finds them in memory
  std::future<void> ple_ahead_;
  // ARC_PLE_WARM (2026-12-19, #122): the table read once, in order, into the page cache on a thread after the load.
  // Its rows are 16 random reads a token over the whole table (Qwen4: 11.5 GB, IQ4_NL), so new text reads cold
  // rows from the SSD at every step unless all of it is cached: the laptop's 125H, a token's 16 rows prefetched
  // 0.55 ms cold against 3 us cached; a B70's --mtp run 1,566 ms of rows against 16 ms with the same text again.
  // Read in order it takes ~5 s on the laptop (2.27 GB/s). Auto (unset): only where the RAM free after the load,
  // less what is planned to grow (the RAM tier's part not filled yet, the prompt checkpoints), holds the table and
  // 4 GiB more; =1 always, =0 never. The cost: one read of the table a load and standby memory (the page cache,
  // which Windows / Linux take back under pressure), nothing committed. At background I/O priority; the engine's
  // destructor stops it between 64 MB ranges (a model switch, unload or exit waits one range at most). One shard
  // of a split warms the file; a table not mapped from the file is left alone
  std::thread ple_warm_;
  std::atomic<bool> ple_warm_stop_{false};
  std::atomic<uint64_t> ple_warm_at_{0};  // (the table's bytes read so far, for ple_warm_wait's line)
  static int ple_warm_env() {
    static const int v = getenv("ARC_PLE_WARM") ? (atoi(getenv("ARC_PLE_WARM")) != 0 ? 1 : 0) : -1;
    return v;
  }
  void ple_warm_start() {
    if (!has_ple() || !ple_table_ || ple_warm_env() == 0 || ple_warm_.joinable()) return;
    if (tp_on() && opt.tp_rank != 0) return;
    const uint8_t* p = ple_table_->data;
    const uint64_t nb = ple_table_->nbytes;
    if (!p || !nb || !f_.maps(p, nb)) return;
    const uint64_t N = tp_on() ? (uint64_t)std::max(1, opt.tp_size) : 1;
    const uint64_t cap = xc_ ? xc_->st.ram_cap() : 0, used = xc_ ? xc_->st.ram_bytes() : 0;
    // (and ARC_XRAM_PLAIN's own, ordinary memory, which the pages the GPU driver keeps do not serve)
    const uint64_t plain = xc_ ? xc_->st.plain.room() * N : 0;
    const uint64_t tier_left = plat::ram_gpu_takes((cap > used ? cap - used : 0) * N) + plain, ckpt = ckpt_cap_ * N;
    const uint64_t avail = plat::ram_available(), plan = tier_left + ckpt, need = nb + (4ull << 30);
    if (ple_warm_env() < 0 && (avail < plan || avail - plan < need)) {
      constexpr double G = 1073741824.0;
      zlog::eprintf("inferzero: PLE table not warmed: %.1f GiB of RAM free after the load less %.1f planned (the RAM "
                    "tier's part not filled yet %.1f, prompt checkpoints %.1f), %.1f needed (the table and 4 for the "
                    "system); its rows are read from the SSD as they are needed (ARC_PLE_WARM=1 warms it anyway)\n",
                    avail / G, plan / G, tier_left / G, ckpt / G, need / G);
      return;
    }
    ple_warm_stop_ = false, ple_warm_at_ = 0;
    try {
      ple_warm_ = std::thread([this, p, nb] {
        plat::io_background_this_thread();
        const auto t0 = hclk::now();
        constexpr uint64_t step = 64ull << 20, pg = 4096;
        for (uint64_t o = 0; o < nb; o += step) {
          if (ple_warm_stop_.load(std::memory_order_relaxed)) {  // (the engine closes: unload, model switch, exit)
            zlog::eprintf("inferzero: PLE table warm-up stopped as the model closed: %.1f of %.1f GB in %.1f s\n",
                          o / 1e9, nb / 1e9, hms(t0) / 1e3);
            return;
          }
          const uint64_t n = std::min(step, nb - o);
          plat::prefetch_mapped(p + o, n);
          // (a byte a page: Linux's MADV_WILLNEED only starts the reads; a page that cannot be read ends the pass)
          for (uint64_t q = o; q < o + n; q += pg) {
            uint8_t b;
            if (!plat::guarded_copy(&b, p + q, 1)) {
              zlog::eprintf("inferzero: PLE table warm-up stopped: a page of the file could not be read\n");
              return;
            }
          }
          ple_warm_at_.store(o + n, std::memory_order_relaxed);
        }
        zlog::eprintf("inferzero: PLE table warmed: %.1f GB in %.1f s (ARC_PLE_WARM)\n", nb / 1e9, hms(t0) / 1e3);
      });
    } catch (const std::system_error&) {  // (no thread to be had: the rows are read as they are needed)
    }
  }
  void ple_warm_join() {
    ple_warm_stop_ = true;
    if (ple_warm_.joinable()) ple_warm_.join();
  }
  // (runz --bench-pp, 2026-12-22: the warm-up waited for, not stopped, before the timed runs. Running, its reads of
  //  the table from the SSD overlapped them and a token's own cold rows queued behind them: the box's B580, Qwen4
  //  UD-IQ2_XXS precise tg128, one step 387 ms against a 15 ms median, 54.3 tok/s against 64.2 in the run before.
  //  Linux's idle I/O class does not hold it back on NVMe, whose scheduler has none. The server keeps it in the
  //  background. Returns the ms waited, 0 with no warm-up running. Said before the wait since 2026-12-27: on a box
  //  whose SSD other programs kept busy it lasted minutes, and three killed runs were taken for a hung GPU)
 public:
  double ple_warm_wait() {
    if (!ple_warm_.joinable()) return 0;
    const auto t0 = hclk::now();
    if (const uint64_t at = ple_warm_at_.load(std::memory_order_relaxed); at < ple_table_->nbytes)
      zlog::eprintf("inferzero: waiting for the PLE table's warm-up before timing: %.1f of %.1f GB read from the SSD "
                    "(ARC_PLE_WARM=0 skips it)\n",
                    at / 1e9, ple_table_->nbytes / 1e9);
    ple_warm_.join();
    return hms(t0);
  }

 private:
  void ple_read_ahead(const int* tokens, int T) {
    if (!has_ple() || T <= 0) return;
    try {
      ple_ahead_ = std::async(std::launch::async, [this, tk = std::vector<int>(tokens - 2, tokens + T), T] {
        plat::prefetch_rows(ple_addr(tk.data() + 2, T, tk[1], tk[0]), ple_table_->nbytes / ple_table_->dims[1]);
      });
    } catch (const std::system_error&) {  // (no thread to be had: the rows are read when they are needed)
    }
  }
  // the PLE block on the residual streams (before the layer's first mixer): gates from the key / query match, then
  // the dilated causal conv over the normed gated values (history in the layer's state)
  void ple_block(Layer& L, int T, int Mp) {
    const int E = hp.n_embd, W = hp.hce(), a32 = act32_for(false);
    if (L.ple_key.type == GGML_BF16 || L.ple_key.type == GGML_F32) {
      // (precise mode: the file's rows on f32 inputs, engine_load.h load_exact; 83 tokens of markdown, the block's
      //  value 0.45 % and its key 0.15 % off the two-pass reference with Q8_0 rows)
      // (the f32 strategy, zero/gemm/strategies/f32.h: up to 8 rows gemv_bf16, one read of the rows for all;
      //  hc_gemm_f32's tiles from 9 rows)
      auto f32 = [&](const GpuWeight& w, int N, cl_mem out) {
        gemm::F32In a;
        a.in = ple_emb_, a.ld_in = E, a.K = E, a.w = w.raw, a.wtype = (int)w.type, a.N = N, a.C = out, a.ldc = N;
        a.T = T, a.Mp = Mp, a.tiles_from = 9;
        linear_f32("ple_gemv", a);
      };
      f32(L.ple_key, W, hc_gate_);
      f32(L.ple_value, E, hco_);
    } else {
      quant_rows(ple_emb_, E, Mp, T, a32);
      linear("ple_key", L.ple_key, Mp, hc_gate_, W, 0, 0, a32);
      linear("ple_value", L.ple_value, Mp, hco_, E, 0, 0, a32);
    }
    float eps = hp.eps;
    // (debug, ARC_DBG_PLE below: the last row's key, read before ple_gate writes the norms over it)
    static const char* dbg_ple = getenv("ARC_DBG_PLE");
    std::vector<float> dbg_key;
    if (dbg_ple) {
      dbg_key.resize((size_t)W);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, hc_gate_, CL_TRUE, (size_t)(T - 1) * W * 4, (size_t)W * 4, dbg_key.data(),
                                   0, nullptr, nullptr));
    }
    {
      // (the normed gated values, T x W floats, written over the key in hc_gate_ (M x W): a work-group's row and stream
      //  reads its key before writing that stream's norms, and nothing reads the key after. In big_ before 2026-12-22,
      //  which is narrower than W on a split model's GPUs (its widest product per GPU, 2,560 floats a row on 4 GPUs):
      //  a 4,096-row chunk wrote ~88 MiB past it, the page fault of #131)
      cl_kernel k = kernel("ops", "", "ple_gate");
      int e = E, hc = hp.hc_n;
      set_args(k, 0, hc_gate_, hco_, x_, L.ple_nk, L.ple_nq, L.ple_nc, e, hc, eps, hc_xn_, hc_gate_);
      size_t gws[2] = {256, (size_t)T}, lws[2] = {256, 1};
      run("ple", k, 2, gws, lws);
    }
    // (debug, ARC_DBG_PLE=file: the last row's key, value, streams, gated values and their norms, then the streams
    //  after the block; tools/ref_forward REF_DBG_PLE writes the same)
    auto dbg_rd = [&](FILE* f, cl_mem b, int ld, int n) {
      std::vector<float> v((size_t)n);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, b, CL_TRUE, (size_t)(T - 1) * ld * 4, (size_t)n * 4, v.data(), 0, nullptr, nullptr));
      fwrite(v.data(), 4, v.size(), f);
    };
    FILE* fdbg = dbg_ple ? fopen(dbg_ple, "ab") : nullptr;  // (appended: one record a pass)
    if (fdbg) {
      fwrite(dbg_key.data(), 4, dbg_key.size(), fdbg);
      dbg_rd(fdbg, hco_, E, E);
      dbg_rd(fdbg, x_, W, W);
      dbg_rd(fdbg, hc_xn_, W, W);
      dbg_rd(fdbg, hc_gate_, W, W);
    }
    // (the conv over each sequence's rows and its history; a batched pass: per sequence, in its slot's state)
    auto seq = [&](int r0, int Tq) {
      const size_t off = (size_t)r0 * W * 4;
      {
        cl_kernel k = kernel("ops", "", "ple_conv_add");
        int w = W, nt = hp.ple_taps, dil = hp.ple_ng, hist = ple_hist();
        set_args(k, 0, from(x_, off), from(hc_xn_, off), from(hc_gate_, off), ple_hist_, L.ple_cw, w, nt, dil, hist);
        size_t gws[2] = {(size_t)W, (size_t)Tq};
        run("ple", k, 2, gws, nullptr);
      }
      {
        cl_kernel k = kernel("ops", "", "ple_hist_update");
        int w = W, tt = Tq, hist = ple_hist();
        set_args(k, 0, ple_hist_, from(hc_gate_, off), w, tt, hist);
        size_t g1 = W;
        run("ple", k, 1, &g1, nullptr);
      }
    };
    if (batch_.empty()) seq(0, T);
    else
      for (const BatchSeq& q : batch_) {
        point_to(q.slot);
        seq(q.row, q.n);
      }
    if (fdbg) {
      dbg_rd(fdbg, x_, W, W);
      fclose(fdbg);
    }
    if (spec_)
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hc_gate_, ple_sv_, 0, 0, (size_t)T * W * 4, 0, nullptr, nullptr));
  }
  // before a verification pass: the PLE / QSA state and the token ids before it (see hc_rollback)
  void hc_spec_save(int tok) {
    // (a layer-split stage without the PLE layer saves its QSA tails alone into qsa_bak_; token ids live on PLE stage)
    if (!has_ple()) {
      if (stage_qsa_count() > 0 && qsa_bak_) qsa_spec_save();
      return;
    }
    spec_prev_[0] = ple_prev_[0];
    spec_prev_[1] = ple_prev_[1];
    spec_tok_ = tok;
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, layers_[ple_local()].conv_state, hc_bak_, ple_hist_off(), 0,
                                 conv_bytes() - ple_hist_off(), 0, nullptr, nullptr));
  }
  // after a verification pass with rejected drafts (pos still after the whole pass): the PLE history, the token ids and
  // every QSA layer's tail as after the pass's first `rows` tokens (the state before the pass, then the same kernels
  // over those rows of the pass)
  void hc_rollback(int rows) {
    // (as hc_spec_save: a stage without the PLE layer rolls its QSA tails back alone)
    if (!has_ple()) {
      if (stage_qsa_count() > 0 && qsa_bak_) qsa_rollback(rows);
      return;
    }
    const int p0 = pos - 1 - (int)last_drafts_.size(), pl = ple_local();
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hc_bak_, layers_[pl].conv_state, 0, ple_hist_off(),
                                 conv_bytes() - ple_hist_off(), 0, nullptr, nullptr));
    {
      cl_kernel k = kernel("ops", "", "ple_hist_update");
      int w = hp.hce(), tt = rows, hist = ple_hist();
      set_args(k, 0, ple_hist_, ple_sv_, w, tt, hist);
      size_t g1 = w;
      run("ple", k, 1, &g1, nullptr);
    }
    qsa_tails_from_pass(p0, rows);  // (engine_qwen.h: the build options and arguments qsa_seq's tail kernel takes)
    auto tk = [&](int i) { return i == 0 ? spec_tok_ : last_drafts_[i - 1]; };
    ple_prev_[0] = tk(rows - 1);
    ple_prev_[1] = rows >= 2 ? tk(rows - 2) : spec_prev_[0];
    const int32_t v[2] = {ple_prev_[0] + 1, ple_prev_[1] + 1};
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, layers_[pl].conv_state, CL_TRUE, ple_tok_off(), 8, v, 0, nullptr,
                                  nullptr));
    ple_known_ = true;  // (the pair rolled back is the host's own)
  }
  // the mean of the residual streams of rows 0 .. T into hco_ (the DFlash2 features of Flash Next)
  void hc_mean(int T) {
    cl_kernel k = kernel("ops", "", "hc_mean");
    int e = hp.n_embd, hc = hp.hc_n;
    set_args(k, 0, x_, e, hc, hco_);
    size_t gws[2] = {(size_t)hp.n_embd, (size_t)T};
    run("hc_mean", k, 2, gws, nullptr);
  }
