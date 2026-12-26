// Qwen layers: Gated DeltaNet, Flash Next QSA, full attention, dense FFN.
// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from: not a
// header of its own. Split out of engine.h unchanged on 2026-10-23 (QUEUE F26.3).

  // (ARC_GDN_SPEC_FUSE, 2026-12-17: a verification pass's GDN layers with fewer launches, bit-identical — the gates
  //  fused in gdn_recur as a plain token's (-DFUSE_GATES), the qkv / ab GEMVs writing straight into the rows
  //  verify_done replays from (no copies back) and conv_state_update saving the old history as it writes the new one;
  //  verify_done replays from what the pass saved, ops.cl -DCONV_SRC. Unset: the kind's default
  //  (gemm::GpuDefaults::gdn_spec_fuse, Alchemist and the 140T since 2026-12-20); =0 off, =1 on)
  bool gdn_spec_fuse_on() const {
    static const int env = getenv("ARC_GDN_SPEC_FUSE") ? (atoi(getenv("ARC_GDN_SPEC_FUSE")) != 0 ? 1 : 0) : -1;
    return env >= 0 ? env == 1 : gemm_defaults().gdn_spec_fuse;
  }
  // (ARC_ZE_UNORDERED=1 launch groups, #135: the products of one layer input, normed and quantized before them, run
  //  side by side in a zrt::LaunchGroup when each is a single GEMV launch (one_gemv: one token, or 2-8 rows with the
  //  one-pass activations) of a weight a group may hold (group_w: not in host memory, no ARC_OUTCH column), and each
  //  writes its own buffer or its own columns of one (big_). One sequence (not a batched pass), one GPU (grouping();
  //  not a split's shards, the second PR); without ARC_ZE_UNORDERED nothing changes. The declared inputs: the quantized
  //  rows, their table, and hco_, the f32 products' input on Flash Next / Qwen4)
  bool dense_group_ok(int T, std::initializer_list<const GpuWeight*> ws) const {
    if (T > 8 || T != cur_T_ || !batch_.empty() || tp_on() || !one_gemv(T)) return false;
    for (const GpuWeight* w : ws)
      if (!group_w(*w)) return false;
    return true;
  }
  void dense_group(std::optional<zrt::LaunchGroup>& lg) {
    lg.emplace(std::initializer_list<cl_mem>{aq_, asc_, absum_, tabs_, hco_});
  }
  // (ARC_ZE_GROUP_CHECK's H8 case, a test: ARC_ZE_GROUP_H8_TEST=1 with the check on groups a prompt chunk's q / k / v,
  //  whose H8 GEMMs rotate their input lazily at the first of them (h8_act; ARC_H8_NORM=0, else the norm rotates it
  //  before), so the check must stop the run: an H8Share's rotation has to finish before a group starts
  //  (tests/test_group_check.sh). No group without the check)
  static bool group_h8_test() {
    static const bool on =
        zrt::group_check() && getenv("ARC_ZE_GROUP_H8_TEST") && atoi(getenv("ARC_ZE_GROUP_H8_TEST")) != 0;
    return on;
  }
  // (the layer whose QSA indexer rows layer_attn made with q / k / v, in their launch group, null none: qsa_prepare
  //  skips the indexer only for that layer. Cleared at the start of every layer_attn and by qsa_prepare, so a layer
  //  that skips qsa_prepare cannot leave it for the next one, #230 review)
  const Layer* qsa_ix_for_ = nullptr;
  void gdn_ab_input(Layer& L, int Mp, int act32, cl_mem out = nullptr) {
    if (!L.ab_f32) return gdn_ab(L, Mp, act32, out);
    // (the f32 strategy's gemv_bf16 at any rows, zero/gemm/strategies/f32.h; f32 rows: fn_ab32)
    gemm::F32In a;
    a.in = hco_, a.ld_in = hp.n_embd, a.K = hp.n_embd, a.w = L.ab_f32, a.wtype = (int)GGML_F32, a.N = hp.gdn_nab();
    a.C = out ? out : gb_, a.ldc = a.N, a.T = cur_T_, a.Mp = Mp, a.tiles_from = INT_MAX;
    linear_f32("gemm_ab", a);
  }
  void layer_gdn(Layer& L, int T, int Mp) {
    const int E = hp.n_embd, C = hp.conv_dim(), nv = hp.ssm_nv, nk = hp.ssm_nk, Di = hp.ssm_d_inner, nab = hp.gdn_nab();
    const bool one = hp.gdn_steps == 1;  // (one update a token, Qwen's: the fused and chunked forms below are its)
    float eps = hp.eps, eps_l2 = hp.gdn_l2_eps >= 0.0f ? hp.gdn_l2_eps : hp.eps;
    const int a_in = act32_for(false);
    // (ARC_GDN_SPEC_FUSE=1, opt-in: the pass's GEMVs write straight into the rows verify_done replays from, so the
    //  copies in seq below are gone; direct_ab needs the stacked qz's ab rows, or no split, whose pack reads pad
    //  rows a saved buffer must not hold)
    const bool spec_fuse = one && spec_ && gdn_spec_fuse_on();
    const bool direct_qkv = spec_fuse && batch_.empty() && L.qkvin && L.xin && T > 1 && T <= 1 + kMaxDrafts;
    const bool direct_ab = direct_qkv && L.abin && (!tp_on() || L.qz_ab);
    // (one token with the stacked weights: one GEMV, the outputs are views of qz_out_)
    cl_mem bigc = direct_qkv ? L.qkvin : big_, zc = z_, gbc = direct_ab ? L.abin : gb_;
    bool conv_done = false;  // (the conv ran in the qkv GEMV's epilogue: no gdn_conv launch below)
    // (ARC_GDN_CONV_EPI=1, Phase 2 item 5: gdn_conv -DCONV_UPD in the epilogue of the one-token GEMV whose first C rows
    //  are the qkv channels, the stacked gemm_qkvz or gemm_qkv, decode.cl -DGDN_CONV; the cases where gdn_conv
    //  -DCONV_UPD runs below (fused gates, not a verification or batched pass), one GPU, the one-pass activations.
    //  plan_gemv decides whether the GEMV's form takes it; run says whether it ran)
    auto qkv_gemv = [&](const char* name, const GpuWeight& w, cl_mem out, int ldc) {
      const bool arm = outch_ < 0 && cur_T_ == 1 && gdn_conv_epi_on() && gdn_fuse_ && !spec_ && batch_.empty() &&
                       !tp_on() && C % 128 == 0;
      if (arm) {
        if (!gdn_cnt_ || gdn_cnt_n_ < C / 128) {
          const std::vector<int> z((size_t)C / 128, 0);
          gdn_cnt_ = buf(z.size() * sizeof(int), z.data());
          gdn_cnt_n_ = C / 128;
        }
        gdn_epi_ = {true, false, L.conv_state, L.conv_w, conv_out_, C, nk, eps};
      }
      linear(name, w, Mp, out, ldc, 0, false, a_in);
      conv_done = gdn_epi_.ran;
      gdn_epi_ = {};
      // (the switch on, a token step that kept the separate gdn_conv: said once, with why)
      if (gdn_conv_epi_on() && cur_T_ == 1 && !spec_ && !conv_done) {
        static std::once_flag said;
        const char* why = tp_on()           ? "a split model (each shard's channels: not yet)"
                          : !gdn_fuse_      ? "ARC_GDN_FUSE=0"
                          : !batch_.empty() ? nullptr  // (a batched step: its slots' states, every time; not said)
                          : C % 128         ? "channels not in groups of 128"
                          : "the GEMV's form (split-K, the two-pass activations in two launches, rows a sub-group or "
                            "work-group that do not fit groups of 128, or a matrix in host memory)";
        if (why) std::call_once(said, [&] { zlog::eprintf("inferzero: ARC_GDN_CONV_EPI: the separate gdn_conv kept: %s\n", why); });
      }
    };
    if (L.wq.N) {
      // (q, k, v and the gate matrices of their own, each with its type: the conv's row [q | k | v], see ops.cl
      //  GDN_STEPS; the input rows made by the caller, Hparams::streams)
      const int cq = nk * hp.ssm_d_state, ck = cq * hp.gdn_steps;
      H8Share sh(this);
      linear("gemm_q", L.wq, Mp, bigc, C, 0, false, a_in);
      linear("gemm_k", L.wk, Mp, bigc, C, cq, false, a_in);
      linear("gemm_v", L.wv, Mp, bigc, C, cq + ck, false, a_in);
      linear("gemm_z", L.z, Mp, zc, Di, 0, false, a_in);
      gdn_ab_input(L, Mp, a_in, gbc);
    } else if (cur_T_ == 1 && L.qz.raw) {
      if (!hp.hc) rmsnorm_quant(x_, 0, L.attn_norm, E, Mp, T, a_in);
      std::optional<zrt::LaunchGroup> lg;  // (#135: the stacked qkvz and the ab gates, dense_group_ok)
      if (!L.qz_ab && dense_group_ok(T, {&L.qz, &L.ab})) dense_group(lg);
      qkv_gemv("gemm_qkvz", L.qz, qz_out_, 0);
      bigc = qz_out_;
      zc = qz_z_;
      if (L.qz_ab) gbc = qz_ab_;
      else gdn_ab_input(L, Mp, a_in);
    } else {
      bool npu = false;
      std::optional<zrt::LaunchGroup> lg;  // (#135: qkv, z and the ab gates, dense_group_ok; after the norm)
      bool qz_mt = false;  // (ARC_MT_STACK: the stacked qkvz launch ran, z (and ab with qz_ab) already written)
      {
        H8Share sh(this);  // (one rotation of the input for both, engine_h8.h; with ARC_H8_NORM made by the norm)
        if (!hp.hc) rmsnorm_h8(x_, 0, L.attn_norm, E, Mp, T, a_in, L.qkv);
        npu = npu_qkv_start(L, T, Mp);  // (ARC_NPU=1: the NPU's share of attn_qkv, zero/npu/engine_npu.h)
        if (!npu && !tp_on() && plan_mt_stack(L.qz, Mp)) {
          // (ARC_MT_STACK=1, opt-in: qkv + z (+ ab) in one gemv_mt launch, decode.cl -DMT_SPLIT, each product's
          //  rows into bigc / zc / gbc as the separate launches below wrote them; bit-identical; no launch group)
          {
            const MtSplitScope ms(*this, {zc, Di, gbc, 2 * nv, C, C, C + Di});
            linear("gemm_qkvz", L.qz, Mp, bigc, C, 0, false, a_in);
          }
          qz_mt = true;
        } else {
          if (!npu && dense_group_ok(T, {&L.qkv, &L.z, &L.ab})) dense_group(lg);
          if (!npu) qkv_gemv("gemm_qkv", L.qkv, bigc, C);
          linear("gemm_z", L.z, Mp, zc, Di, 0, false, a_in);
        }
      }
      if (!(qz_mt && L.qz_ab)) gdn_ab_input(L, Mp, a_in, gbc);
      lg.reset();
      if (npu) npu_qkv_finish(L, Mp);
    }
    // (ARC_GDN_SPEC_FUSE=1: the gates fused in a verification pass too — gdn_recur makes them from the raw ab rows
    //  the pass saves, so gdn_gates never runs; with the switch off a pass keeps the separate launch, its replay
    //  needs the processed gates)
    const bool fuse_gates = gdn_fuse_ && (!spec_ || spec_fuse);
    const bool fuse = gdn_fuse_ && !spec_;  // (gates in gdn_recur, the conv history in gdn_conv for one token)
    const int a_out = act32_for(true);
    // (ARC_GDN_NORM_EPI=1, Phase 2 item 3 step 3: gated_norm_quant in gdn_recur's epilogue, -DGNORM_EPI, one generated
    //  token: one launch fewer a DeltaNet layer. Where gated_norm_quant would run as itself, with its options (-DH8F,
    //  -DGATE_SIGMOID): not H8's rows (gated_norm_h8r), not a split model, a batched or verification pass)
    const bool h8out = !hp.streams() && h8_out_ok(L.ssm_out, Di, Mp, T);
    const bool norm_epi = one && gdn_norm_epi_on() && fuse && T == 1 && cur_T_ == 1 && batch_.empty() && !tp_on() &&
                          !h8out &&
                          Di == nv * 128 && Di % 256 == 0 && wide_rows(T);  // (row 0 only, as its wide launch)
    bool norm_done = false;
    if (!fuse_gates) {
      int n = T * nab;
      set_args(k_gdn_gates_, 0, gbc, L.dt_bias, L.ssm_a, nv, n);
      size_t g1 = ((size_t)n + 255) / 256 * 256, l1 = 256;
      run("gdn_gates", k_gdn_gates_, 1, &g1, &l1);
    }
    // (a batched pass: per sequence, on its rows of the buffers and its slot's states)
    auto seq = [&](int r0, int Tq) {
      cl_mem bq = from(bigc, (size_t)r0 * C * 4), cq = direct_qkv ? L.xin : from(conv_out_, (size_t)r0 * C * 4),
             gq = from(gbc, (size_t)r0 * nab * 4), oq = from(o_, (size_t)r0 * Di * 4);
      if (!conv_done) {
        const bool upd1 = fuse && Tq == 1;
        const cl_kernel kc = upd1 ? k_gdn_conv1_ : k_gdn_conv_;
        set_args(kc, 0, bq, L.conv_state, L.conv_w, C, nk, Tq, eps_l2, cq);
        size_t gws[2] = {(size_t)C / 128 * 16, (size_t)(Tq + conv_ct_ - 1) / conv_ct_}, lws[2] = {64, 1};
        tp_conv_lws(C, lws[0]);  // (multi-GPU: a shard's channel groups, zero/mgpu/engine_tp_shard.h)
        while (gws[0] % lws[0]) lws[0] /= 2;  // (channel groups in no multiple of 4)
        run("gdn_conv", kc, 2, gws, lws);
        size_t g1 = ((size_t)C + 255) / 256 * 256, l1 = 256;  // (conv_state_update checks c < C)
        if (spec_) {  // (verification pass: what verify_done() needs to replay the accepted tokens)
          // (ARC_GDN_SPEC_FUSE=1: no copies back — the GEMV above wrote the qkv rows straight into L.qkvin, the
          //  conv its rows into L.xin, and the history update below saves the old rows in L.conv_pre as it goes)
          if (!spec_fuse)
            CL_CHECK(clEnqueueCopyBuffer(cl_.queue, L.conv_state, L.conv_pre, 0, 0, (size_t)3 * C * 4, 0, nullptr,
                                         nullptr));
          if (!direct_qkv) {
            CL_CHECK(clEnqueueCopyBuffer(cl_.queue, bq, L.qkvin, 0, 0, (size_t)Tq * C * 4, 0, nullptr, nullptr));
            CL_CHECK(clEnqueueCopyBuffer(cl_.queue, cq, L.xin, 0, 0, (size_t)Tq * C * 4, 0, nullptr, nullptr));
          }
          if (!direct_ab)
            CL_CHECK(clEnqueueCopyBuffer(cl_.queue, gq, L.abin, 0, 0, (size_t)Tq * nab * 4, 0, nullptr, nullptr));
        }
        if (!upd1) {
          // (ARC_GDN_SPEC_FUSE=1: the update saves the 3 history rows in L.conv_pre as it writes the new ones,
          //  so the copy above is gone and verify_done rebuilds from there, ops.cl -DCONV_SRC)
          if (spec_fuse && !k_conv_upd_save_) k_conv_upd_save_ = kernel("ops", "-DCONV_SAVE", "conv_state_update");
          cl_kernel ku = spec_fuse ? k_conv_upd_save_ : T > 8 ? k_conv_upd_c_ : k_conv_upd_;
          set_args(ku, 0, bq, L.conv_state, C, Tq);
          if (spec_fuse) set_args(ku, 4, L.conv_pre);
          run("conv_state_update", ku, 1, &g1, &l1);
        }
      }
      // (ARC_GDN_AHEAD: in pieces, their small products made ahead in big_, whose rows the conv and its history have
      //  read. Not a batched pass: big_ holds the other sequences' rows)
      if (one && gdna_ && fuse && batch_.empty() && Tq >= kGdnAheadMin) {
        gdna_run(cq, C, gq, nk, nv, L.S, Tq, oq, L.dt_bias, L.ssm_a, big_, gdn_ahead());
        return;
      }
      // (mode 3 without XMX, or its check failed: gdn_recur, not gdn_chunk, which the 125H runs 10-14x slower)
      if (one && gdn_chunk_on() && !spec_ && Tq >= kGdnChunkMin && (gdn_chunk_mode() != 3 || gdnx_)) {
        // (ARC_GDN_CHUNK=1, QUEUE F33.1: the chunked rule, 4 work-items per state row; a prompt only, a verification
        //  pass keeps gdn_recur, whose S_next / replay it was made with)
        // (3: on XMX, gdn_chunk_x (16-lane DPAS, Xe2 / Xe3) or gdn_chunk_x8 (8 lanes, the Arc 140T), else gdn_recur;
        //  ARC_GDN_XEMU: DPAS emulated, on any GPU: tests. gdnx_: checked at start, zero/xe2/engine_xe2.h)
        const bool xmx = gdnx_;
        const std::string defs = std::string("-cl-intel-256-GRF-per-thread") + (gdn_chunk_mode() == 2 ? " -DGDN_VEC" : "") +
                                 (fuse ? " -DFUSE_GATES" : "");
        cl_kernel k = xmx ? kernel("gdnx", gdnx_defs(fuse), gdnx_name()) : kernel("ops", defs, "gdn_chunk");
        set_args(k, 0, cq, C, gq, nk, nv, L.S, Tq, oq, L.S);
        if (fuse) set_args(k, 9, L.dt_bias, L.ssm_a);
        size_t g1 = xmx ? (size_t)nv * gdnx_wg() : (size_t)nv * 2 * 256, l1 = xmx ? gdnx_wg() : 256;
        launch_bytes(gdn_bytes(L.S, Tq, C, nv, Di));
        run(xmx ? gdnx_name() : "gdn_chunk", k, 1, &g1, &l1);
      } else {
        // (a T = 1 kernel with 4 lanes per state column and 128 GRF, bit-identical, was slower: 35B 248-341 vs 226-254
        //  ms per 96 tokens; removed 2026-10-22)
        // (ARC_GDN_SPLIT=2 / 4, 2 / 4 work-items a state column, bit for bit gdn_recur, was slower on the A770 it was
        //  made for: 27B 4K 1,712 -> 1,426 / 1,183 tok/s, gdn_recur 344 -> 861 / 1,455 ms, the shuffles costing more than
        //  the threads bought; skipzx-lab, #45; removed 2026-11-23)
        const bool epi = norm_epi && Tq == 1;
        if (epi && !k_gdn_recur_n_) {
          // (k_gnorm_'s options: engine_load.h)
          k_gdn_recur_n_ = kernel("ops", gdn_recur_defs_ + " -DFUSE_GATES -DGNORM_EPI" +
                                             (hp.hc ? std::string(" -DGATE_SIGMOID") : h8f_defs_), "gdn_recur");
          const std::vector<int> z((size_t)Di / 256, 0);
          gnorm_cnt_ = buf(z.size() * sizeof(int), z.data());
        }
        cl_kernel k = epi ? k_gdn_recur_n_ : fuse_gates ? k_gdn_recur_g_ : k_gdn_recur_;
        set_args(k, 0, cq, C, gq, nk, nv, L.S, Tq, oq, spec_ ? L.S_next : L.S);
        if (fuse_gates) set_args(k, 9, L.dt_bias, L.ssm_a);
        if (epi) {
          int mp = Mp, a32 = a_out;
          set_args(k, 11, zc, L.ssm_norm, eps, mp, aq_, asc_, absum_, a32, gnorm_cnt_);
          norm_done = true;
        }
        size_t g1 = (size_t)nv * hp.gdn_vd(), l1 = 64;  // (64: -DGNORM_EPI's 4 work-groups a superblock)
        launch_bytes(gdn_bytes(L.S, Tq, C, nv, Di));
        run("gdn_recur", k, 1, &g1, &l1);
      }
    };
    if (batch_.empty()) seq(0, T);
    else
      for (const BatchSeq& q : batch_) {
        point_to(q.slot);
        seq(q.row, q.n);
      }
    if (h8out) {  // (ARC_H8_OUT: the norm rotates its rows for ssm_out, engine_h8.h)
      H8Share sh(this);
      cl_kernel k = h8_out_kernel("gated_norm_h8r", Di, Mp, L.ssm_out.role);
      set_args(k, 0, o_, zc, L.ssm_norm, Di, Mp, T, eps, aq_, asc_, absum_, a_out, h8_aq_, h8_asc_);
      h8_out_run("gated_norm_h8r", k, Di, Mp);
      tp_out("gemm_ssm_out", L.ssm_out, Mp, a_out);
      return;
    }
    if (!norm_done) {
      cl_kernel kn = T > 8 ? k_gnorm_c_ : k_gnorm_;
      set_args(kn, 0, o_, zc, L.ssm_norm, Di, Mp, T, eps, aq_, asc_, absum_, a_out);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      if (wide_rows(T)) run_rows_wide("gated_norm_quant", kn, Di, T);
      else run("gated_norm_quant", kn, 2, gws, lws);
    }
    if (hp.streams()) tp_out_hc("gemm_ssm_out", L.ssm_out, Mp, a_out);  // (Flash Next: the block output, into hco_)
    else tp_out("gemm_ssm_out", L.ssm_out, Mp, a_out);
  }

  // ---- Flash Next QSA. The indexer rows of the pass (one GEMM over the block input), the pooled keys of the blocks it
  // completes, the tail state, the queries; when some row sees more blocks than it may select, its scores and mask.
  // Returns whether the attention must use the masks (else it is dense, as while every block is selected).
  bool qsa_prepare(Layer& L, int T, int Mp, int a_in) {
    if (hp.qsa_off) return false;  // (Flash Next with full attention: dense, see engine_setup.h)
    const int ldx = (1 + hp.qsa_heads) * hp.qsa_dim;
    if (qsa_ix_for_ != &L) qsa_ix_rows(L, T, Mp, a_in);
    qsa_ix_for_ = nullptr;
    if (spec_) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, qsa_ixo_, L.ixsv, 0, 0, (size_t)T * ldx * 4, 0, nullptr, nullptr));
    return qsa_seq(L, 0, T, pos, rope_shift, use_rpos_);
  }
  // the indexer's rows of a pass, [key | query a head]: one product over the block input. With LayerNorms
  // (Hparams::qsa_ln) the query matrix reads the input normed by itself, quantized over aq_, which the caller's own
  // products have read by then; and each head's weight a row, in f32
  void qsa_ix_rows(Layer& L, int T, int Mp, int a_in) {
    const int ldx = (1 + hp.qsa_heads) * hp.qsa_dim;
    linear("qsa_ix", L.ix, Mp, qsa_ixo_, ldx, 0, 0, a_in);
    if (!hp.qsa_ln) return;
    gemm::F32In a;
    a.in = hco_, a.ld_in = hp.n_embd, a.K = hp.n_embd, a.w = L.ix_w, a.wtype = (int)GGML_F32, a.N = hp.qsa_heads;
    a.C = qsa_hw_, a.ldc = a.N, a.T = T, a.Mp = Mp, a.tiles_from = INT_MAX;
    linear_f32("qsa_ix", a);
    cl_kernel k = kernel("ops", "", "layernorm_quant");
    int E = hp.n_embd;
    float eps = hp.qsa_eps;
    set_args(k, 0, hco_, L.ix_qn, L.ix_qb, E, Mp, T, eps, aq_, asc_, absum_, a_in);
    size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
    run("qsa", k, 2, gws, lws);
    h8_last_K_ = -1;
    linear("qsa_ix", L.ixq, Mp, qsa_ixo_, ldx, hp.qsa_dim, 0, a_in);
  }
  // the build options of the QSA kernels for layer L (the QSA 27B: -DQSA_PRE, -DQSA_OWN; see qsa_seq), and the
  // pre-norm weight they read (Flash Next: a stand-in, never read)
  std::string qsa_defs(const Layer& L) const {
    return "-DQR=" + std::to_string(L.qr) + " -DQH=" + std::to_string(hp.qsa_heads) + (L.ix_kp ? " -DQSA_PRE" : "") +
           (hp.qsa_own ? " -DQSA_OWN" : "") + (hp.qsa_ln ? " -DQSA_LN" : "");
  }
  // qsa_select's bins counted in runs and found by a scan (-DQSA_SCAN, the same mask): ARC_QSA_SCAN=0 / 1, else
  // the kind's GpuDefaults::qsa_scan
  bool qsa_scan() const {
    static const int e = getenv("ARC_QSA_SCAN") ? atoi(getenv("ARC_QSA_SCAN")) : -1;
    return e >= 0 ? e != 0 : gemm_defaults().qsa_scan;
  }
  // qsa_select's scores in local memory (-DQSA_SLMN): ARC_QSA_SLM=0 / 1, else the kind's GpuDefaults::qsa_slm
  // (off on every kind until measured). The words: the row's blocks rounded up to 2,048, so a few builds cover a
  // context; 0 where they would not fit in the GPU's local memory beside the kernel's own 2 KB (today's kernel then)
  int qsa_slm_words(int nv) const {
    static const int e = getenv("ARC_QSA_SLM") ? atoi(getenv("ARC_QSA_SLM")) : -1;
    if (!(e >= 0 ? e != 0 : gemm_defaults().qsa_slm) || !plan_dev_) return 0;
    static const uint32_t slm = zrt::slm_bytes(plan_dev_->dev);
    const int n = (std::max(nv, 1) + 2047) / 2048 * 2048;
    return (uint64_t)n * 4 + 2048 <= slm ? n : 0;
  }
  cl_mem qsa_kp(const Layer& L) const { return L.ix_kp ? L.ix_kp : L.ix_kb ? L.ix_kb : L.ix_kn; }
  // every QSA layer's tail as after the verification pass's first `rows` rows at position p0: from the tail before the
  // pass (restored by the caller) and the pass's own indexer rows (L.ixsv), the kernel the pass ran. Flash Next's
  // hc_rollback and the QSA 27B's qsa_rollback
  void qsa_tails_from_pass(int p0, int rows) {
    if (hp.qsa_off) return;  // (full attention: no tails kept)
    for (auto& L : layers_) {
      if (!L.qtail || L.qr == 1) continue;  // (a key a block: no incomplete block)
      cl_kernel k = kernel("ops", qsa_defs(L), "qsa_tail");
      int ld = L.ix.N, pp = p0, tt = rows, rs = rope_shift, ur = 0;  // (a verification pass: text rows)
      float eps = hp.eps;
      set_args(k, 0, L.ixsv, ld, pp, tt, L.qtail, qsa_kp(L), eps, rs, qsc_, ur);
      size_t g1 = hp.qsa_dim, l1 = g1;
      run("qsa", k, 1, &g1, &l1);
    }
  }
  // QSA 27B and non-PLE Flash Next / Qwen4 stages with drafting (verify / verify_done): the tails before a
  // verification pass, put back with the accepted rows' keys when drafts are rejected (the PLE stage does it in
  // hc_spec_save / hc_rollback). qsa_bak_ is a slot role: a slot's pass may be settled after other slots ran
  void qsa_spec_save() {
    const int qh = qsa_host();
    if (qh >= 0)
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, layers_[qh].conv_state, qsa_bak_, qsa_tail_off(0), 0,
                                   conv_bytes() - qsa_tail_off(0), 0, nullptr, nullptr));
    else if (qsa_tail_buf_)
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, qsa_tail_buf_, qsa_bak_, 0, 0, qsa_tail_buf_->size, 0, nullptr, nullptr));
  }
  void qsa_rollback(int rows) {
    const int p0 = pos - 1 - (int)last_drafts_.size(), qh = qsa_host();
    if (qh >= 0)
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, qsa_bak_, layers_[qh].conv_state, 0, qsa_tail_off(0),
                                   conv_bytes() - qsa_tail_off(0), 0, nullptr, nullptr));
    else if (qsa_tail_buf_)
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, qsa_bak_, qsa_tail_buf_, 0, 0, qsa_tail_buf_->size, 0, nullptr, nullptr));
    qsa_tails_from_pass(p0, rows);
  }
  // the QSA work of one sequence: indexer rows r0 .. r0 + T - 1 of qsa_ixo_ at positions pos0 .. (its pooled keys and
  // tail in the bound / pointed-to slot's state; queries, scores and masks from row 0 of their buffers)
  // rs, ur: the rows' rotary positions as attn_prep takes them, cache position + rs, or with ur each row's own (t, h,
  // w) from rpos_ (an image's rows; not in batched passes). The indexer's queries and pooled keys are rotated at them,
  // as llama.cpp rotates them (2026-12-04, fix/qsa-mrope: before, at the cache position, wrong past an image)
  bool qsa_listed_ = false;  // (the last qsa_seq wrote the seen tiles' list, qsa_tl_, for its rows)
  bool qsa_seq(Layer& L, int r0x, int T, int pos0, int rs, int ur) {
    qsa_listed_ = false;
    if (hp.qsa_off) return false;
    const int QR = L.qr, D = hp.qsa_dim, H = hp.qsa_heads, ldx = (1 + H) * D, ntop = hp.qsa_topk / QR;
    const std::string defs = qsa_defs(L);  // (the QSA 27B: -DQSA_PRE, each raw key RMS-normed with its pre_weight as it is
    //  pooled or kept in the tail; -DQSA_OWN, a query's own block selected besides its top blocks. Flash Next: neither)
    const cl_mem kp = qsa_kp(L);
    const cl_mem ixo = from(qsa_ixo_, (size_t)r0x * ldx * 4);
    float eps = hp.qsa_ln ? hp.qsa_eps : hp.eps, ts = hp.n_rot ? std::pow(hp.rope_base, -2.0f / hp.n_rot) : 0.0f;
    int p0 = pos0, ld = ldx, nr = hp.n_rot;
    const cl_mem hw = hp.qsa_ln ? from(qsa_hw_, (size_t)r0x * H * 4) : nullptr;  // (-DQSA_LN: the heads' weights)
    const cl_mem rp = ur && rpos_ ? rpos_ : qsc_;  // (a stand-in when unused, as attn_prep's)
    if (!rpos_) ur = 0;
    struct alignas(16) Int4 { int x, y, z, w; } sect = {hp.rope_sect[0], hp.rope_sect[1], hp.rope_sect[2], hp.rope_sect[3]};
    const int b0 = pos0 / QR, b1 = (pos0 + T) / QR;
    if (b1 > b0) {
      cl_kernel k = kernel("ops", defs, "qsa_pool");
      int bb = b0;
      set_args(k, 0, ixo, ld, p0, L.qtail, L.ix_kn, bb, eps, ts, nr, L.pk, kp, rs, rp, ur, sect);
      size_t g1 = (size_t)16 * (b1 - b0), l1 = 16;
      run("qsa", k, 1, &g1, &l1);
    }
    static const bool qsa_always = getenv("ARC_QSA_ALWAYS") != nullptr;  // (read once: every QSA layer)
    const bool dense = b1 <= ntop && !qsa_always;  // every row sees at most ntop blocks
    // (sparse, without the 27B's QSA_PRE: the tail and the indexer queries in one launch, qsa_tq, the same values; the
    //  plan's qsl=0 keeps the two launches. Step 2 of the decode attention, 2026-12-09)
    const bool tq = !dense && !L.ix_kp && QR > 1 && attn_plan().qsl;
    if (!tq && QR > 1) {  // (a key a block: no tail)
      cl_kernel k = kernel("ops", defs, "qsa_tail");
      int tt = T;
      set_args(k, 0, ixo, ld, p0, tt, L.qtail, kp, eps, rs, rp, ur);
      size_t g1 = D, l1 = D;
      run("qsa", k, 1, &g1, &l1);
    }
    if (dense) return false;
    if (tq) {
      cl_kernel k = kernel("ops", defs, "qsa_tq");
      int tt = T;
      set_args(k, 0, ixo, ld, p0, L.ix_qn, eps, ts, nr, qsa_qx_, rs, rp, ur, sect, tt, L.qtail);
      size_t gws[2] = {(size_t)16 * (H + 1), (size_t)T}, lws[2] = {16, 1};
      run("qsa", k, 2, gws, lws);
    } else {
      cl_kernel k = kernel("ops", defs, "qsa_q");
      set_args(k, 0, ixo, ld, p0, L.ix_qn, eps, ts, nr, qsa_qx_, rs, rp, ur, sect);
      size_t gws[2] = {(size_t)16 * H, (size_t)T}, lws[2] = {16, 1};
      run("qsa", k, 2, gws, lws);
    }
    int lds = b1, qmw = qsa_mask_words(ctx), nt = ntop;
    for (int r0 = 0; r0 < T; r0 += 256) {
      const int R = std::min(256, T - r0);
      int rr = r0;
      // (ARC_QSA_RT: query rows per qsa_score_rt work-group, each block's keys read once for them; 1 = qsa_score,
      //  one row per work-group. Flash Next 32K prompt: qsa_score 13.8 -> 2.4 s, 131-146 -> 153-154 tok/s, the same
      //  logits)
      static const int qrt_env = getenv("ARC_QSA_RT") ? std::max(1, atoi(getenv("ARC_QSA_RT"))) : 8;
      // (its local q block, qrt x heads x 128 floats, within 32 KB: Xe-LPG has 64 KB of local memory in all)
      const int qrt = std::min(qrt_env, std::max(1, 32768 / (H * hp.qsa_dim * 4)));
      if (qrt > 1) {
        cl_kernel k = kernel("ops", defs + " -DQRT=" + std::to_string(qrt), "qsa_score_rt");
        int RR = R;
        set_args(k, 0, qsa_qx_, L.pk, rr, p0, RR, qsa_sc_, lds);
        if (hw) set_args(k, 7, hw);
        size_t gws[2] = {(size_t)(lds + 63) / 64 * 64, (size_t)(R + qrt - 1) / qrt}, lws[2] = {64, 1};
        run("qsa_score", k, 2, gws, lws);
      } else {
        cl_kernel k = kernel("ops", defs, "qsa_score");
        set_args(k, 0, qsa_qx_, L.pk, rr, p0, qsa_sc_, lds);
        if (hw) set_args(k, 6, hw);
        size_t gws[2] = {(size_t)(lds + 63) / 64 * 64, (size_t)R}, lws[2] = {64, 1};
        run("qsa_score", k, 2, gws, lws);
      }
      {
        // (up to 8 rows: the seen tiles' list too, for the decode split, where its words a thread fit, QSA_LW)
        qsa_listed_ = T <= 8 && qsa_tl_ && attn_plan().qsl && (qmw + 255) / 256 <= 8 && QR <= 16 && 16 % QR == 0;
        // (the scores in local memory, sized for the last row's blocks: QSA_SLMN, qsa_slm_words)
        const int slmn = qsa_slm_words((p0 + rr + R) / QR);
        const std::string sdefs = defs + (qsa_listed_ ? " -DQSA_LIST" : "") + (qsa_scan() ? " -DQSA_SCAN" : "") +
                                  (slmn ? " -DQSA_SLMN=" + std::to_string(slmn) : std::string());
        cl_kernel k = kernel("ops", sdefs, "qsa_select");
        set_args(k, 0, qsa_sc_, lds, rr, p0, nt, qsa_mask_, qmw);
        if (qsa_listed_) {
          int tls = qsa_tls(ctx);
          set_args(k, 7, qsa_tl_, tls);
        }
        size_t gws[2] = {256, (size_t)R}, lws[2] = {256, 1};
        run("qsa_select", k, 2, gws, lws);
      }
      static const int dbg_qsa = getenv("ARC_DBG_QSA") ? atoi(getenv("ARC_DBG_QSA")) : -1;
      if (L.il == dbg_qsa && T > 1 && r0 + R == T) {  // (debug: scores and mask of the last row)
        std::vector<float> sc(lds);
        std::vector<uint32_t> mk(qmw);
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, qsa_sc_, CL_TRUE, (size_t)(R - 1) * lds * 4, (size_t)lds * 4, sc.data(), 0, nullptr, nullptr));
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, qsa_mask_, CL_TRUE, (size_t)(T - 1) * qmw * 4, (size_t)qmw * 4, mk.data(), 0, nullptr, nullptr));
        FILE* f = fopen("qsa_dbg_gpu.bin", "wb");
        fwrite(sc.data(), 4, lds, f);
        for (int b = 0; b < lds; ++b) { const float v = (float)((mk[b / 32] >> (b % 32)) & 1); fwrite(&v, 4, 1, f); }
        fclose(f);
      }
    }
    return true;
  }
  // attn_q8 with the QSA masks of blocks of QR keys (ARC_KV_V4R: both of QSA's int8 kernels read V)
  std::string qsa_att_opt(int QR) const { return " -DQSA -DQR=" + std::to_string(QR) + v4r_opt(); }
  cl_kernel qsa_q8_kernel(int QR) {
    return attn_q8_kernel([&](int tpw) {
      return "-cl-intel-256-GRF-per-thread -DHPG=" + std::to_string(hp.n_head / hp.n_head_kv) + " -DHS=" +
             std::to_string(attn_hs()) + " -DTPW=" + std::to_string(tpw) + sb_opt(256) + qsa_att_opt(QR);
    });
  }
  // attention with the QSA masks: attn_q8 for prompt chunks (or kfx, attnfxq_kernel's), attn_decode row by row (key
  // splits as attn_decode_rows)
  void qsa_attention(Layer& L, int T, int pos0, cl_kernel kfx = nullptr) {
    const int nh = hp.n_head, nkv = hp.n_head_kv, hd = hp.head_dim, hpg = nh / nkv, QR = L.qr;
    const std::string q = qsa_att_opt(QR);
    int qmw = qsa_mask_words(ctx);
    if (T > dec_rows_max() && kfx) {
      set_args(kfx, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, ctx, nh, pos0, T, o_, qsa_mask_, qmw);
      size_t gws[2], lws[2];
      attnfx_grid(T, nkv, gws, lws);
      launch_bytes(attn_bytes(nkv, hd, pos0 + T, T, nh, 0), attn_ops(nh, hd, pos0, T, hp.qsa_topk), true);
      run("attention", kfx, 2, gws, lws);
      return;
    }
    if (T > dec_rows_max()) {
      cl_kernel k = qsa_q8_kernel(QR);
      int p0 = pos0, cx = ctx, nn = nh, TT = T, win = 0, nlo = -1, nhi = -1;
      set_args(k, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cx, nn, p0, TT, o_, win, nlo, nhi, qsa_mask_, qmw);
      const int tpw = attn_tpw(), lsz = attn_lsz();  // (the attention plan's: zero/gemm/attn_plan.h)
      size_t gws[2] = {(size_t)(T + tpw - 1) / tpw * lsz, (size_t)nkv}, lws[2] = {(size_t)lsz, 1};
      // (--prof: the masks keep each row's top qsa_topk keys)
      launch_bytes(attn_bytes(nkv, hd, pos0 + T, T, nh, 0), attn_ops(nh, hd, pos0, T, hp.qsa_topk));
      run("attention", k, 2, gws, lws);
      return;
    }
    // (2026-12-10: with ARC_KV_V4R one q head a sub-group. Its QSA form at 2 (-DQSA -DV4R -DQLIST, the 35B's 8 q heads
    //  a kv head) spilled 384 bytes a thread with the laptop's driver (32.0.101.9175, runz --spill-scan), at 1 none.
    //  The key splits stay those of the usual heads a sub-group (nsp_s), so every partial sum and its combination are
    //  the same: bit for bit. Qwen4 35B fast mode, 8K prompt, tg64 18.03 -> 18.24 tok/s)
    const int hs = kv_v4r() ? 1 : attn_hs_for(hpg), nsp = hpg / hs, nsp_s = hpg / attn_hs_for(hpg);
    // (the plan's qsl: the split over the row's seen tiles, qsa_tl_, toward dec_sg sub-groups, at most apart_'s 512
    //  splits; 0: the earlier key ranges, 32-256 keys a split toward 512 sub-groups. With KV8's f16 ring splits
    //  wsplit .. ns - 1 cover [wstart, pos] in f16 (1 split, or 1..4 32-key splits with ARC_KV8_FAST=1) while the
    //  listed splits cover the int8 tiles below wstart: without QLIST, QSA's ~80 % sink / tail keys left most
    //  256-key splits empty on Qwen4 balanced)
    const bool qlist = qsa_listed_;
    const bool kv8f = kv8_fast_on();
    cl_kernel kd = kernel("ops", "-cl-intel-256-GRF-per-thread -DHD=" + std::to_string(hd) +
                                     " -DHPG=" + std::to_string(hpg) + " -DHS=" + std::to_string(hs) + " -DTPW=1" +
                                     sb_opt(hd) + q + (qlist ? " -DQLIST" : "") + kv8_ring_opt() +
                                     (kv8f ? " -DKV8_FAST" : ""), "attn_decode");
    int nn = nh, cp = ctx, w = 0;
    if (qlist && attn_plan().qsl == 2) qsa_list_check(L, T, pos0);
    const int cap_ns = apart_splits() / 4;
    struct Split {
      int S, ns_q, ns_w, wsplit, wstart;
      bool same_base(const Split& o) const {
        return S == o.S && ns_q == o.ns_q && wsplit == o.wsplit && wstart == o.wstart;
      }
    };
    auto split_of = [&](int p) {  // (how the row at position p divides its keys)
      int S = 256;
      while (S > 32 && (p / S + 1) * nkv * nsp_s < 512) S /= 2;
      int ns_q = p / S + 1, ns_w = 0, wsplit = -1, wstart = 0;
      if (kv8_ring() > 0) {
        const int W = kv8_win(), SW = 256;
        int old_end = p + 1 > W ? ((p + 1 - W + SW - 1) / SW) * SW : 0;
        const int rv = (kv8_ring_from_ + SW - 1) / SW * SW;
        if (rv > old_end) old_end = rv;
        wstart = old_end;
        const int w0 = wstart & ~15;
        ns_w = kv8f ? (p >= w0 ? (p - w0) / 32 + 1 : 1) : 1;
        if (qlist) {
          ns_q = 0;
          if (wstart > 0) {
            const int lim = std::min(p + 1, wstart);
            const int tiles = std::min((lim + 15) / 16, hp.qsa_topk / std::max(1, L.qr) + 2), gs = nkv * nsp_s;
            ns_q = std::clamp((qsa_dec_sg() + gs - 1) / gs, 1, std::max(1, std::min(cap_ns - ns_w, tiles / 2)));
          }
          wsplit = ns_q;
        } else if (kv8f) {
          S = SW;
          ns_q = wstart > 0 ? (wstart + S - 1) / S : 0;
          while (ns_q + ns_w > cap_ns) {
            S *= 2;
            ns_q = (wstart + S - 1) / S;
          }
          wsplit = ns_q;
        } else {
          S = SW;
          ns_q = old_end / SW;
          wsplit = ns_q;
        }
      } else if (qlist) {
        const int tiles = std::min(p / 16 + 1, hp.qsa_topk / std::max(1, L.qr) + 2), gs = nkv * nsp_s;  // (as attn_fa's)
        // (2 tiles a split at least)
        ns_q = std::clamp((qsa_dec_sg() + gs - 1) / gs, 1, std::max(1, std::min(512, tiles / 2)));
      }
      return Split{S, ns_q, ns_w, wsplit, wstart};
    };
    for (int t = 0, rows = 1; t < T; t += rows) {  // (rows that divide them alike: one launch, engine.h attn_rows_on)
      const int p = pos0 + t;
      Split sp = split_of(p);
      int ns_w = sp.ns_w;
      for (rows = 1; attn_rows_on() && t + rows < T; ++rows) {
        const Split nxt = split_of(p + rows);
        const int nw = std::max(ns_w, nxt.ns_w);
        if (!nxt.same_base(sp) || (kv8f && sp.ns_q + nw > cap_ns) ||
            (rows + 1) * (sp.ns_q + nw) > apart_splits())
          break;
        ns_w = nw;
      }
      int S = sp.S, ns = sp.ns_q + ns_w, wsplit = sp.wsplit, wstart = sp.wstart, kstart = 0, pp = p, row = t;
      set_args(kd, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cp, nn, pp, apart_, row, w, kstart, S, qsa_mask_, qmw);
      if (qlist) {
        int tls = qsa_tls(ctx), nsq_arg = kv8_ring() > 0 ? std::max(1, wsplit) : ns;
        set_args(kd, 16, qsa_tl_, tls, nsq_arg);
      }
      if (kv8_ring() > 0) set_args(kd, qlist ? 19 : 16, qrope_, L.kc, L.vc, kv8_ring(), wsplit, wstart);
      size_t gws[3] = {(size_t)ns * 16, (size_t)(nkv * nsp), (size_t)rows}, lws[3] = {16, (size_t)nsp, 1};
      launch_bytes(attn_bytes(nkv, hd, p + rows, rows, nh, ns), attn_ops(nh, hd, p, rows, hp.qsa_topk));
      v4w_arg(kd, L);
      run("attention", kd, rows > 1 ? 3 : 2, gws, lws);
      attn_combine_rows(ns, nn, hd, row, rows);
    }
  }

  // Qwen3 dense's (qwen3 / qwen3vl): NEOX RoPE over the whole 128-dim head, V as projected, q scaled by 1/sqrt(d);
  // Nemotron-H's the same without positions and norms
  FloatAttnLayer qwen3_attn() const {
    FloatAttnLayer d;
    d.a = {hp.n_head, hp.n_head_kv, hp.head_dim, ctx, 0, kf16_};
    d.v_mode = 2;
    d.plain = hp.attn_plain;
    d.rope_base = d.plain ? 0.0f : hp.rope_base;
    d.q_scale = 1.0f / std::sqrt((float)hp.head_dim);
    return d;
  }
  // An attention layer in float (Gemma 4, Qwen3 dense): the input's norm, q, k and v into big_'s rows [q | k | v], the
  // attention (zero/gemm/strategies/attn_float.h), its output product; no output gate
  void layer_float_attn(Layer& L, int T, int Mp) {
    const FloatAttnLayer d = hp.gemma ? gemma_attn(L) : qwen3_attn();
    const int E = hp.n_embd, nq = d.a.nh * d.a.hd, nk = d.a.nkv * d.a.hd, ldq = nq + 2 * nk;
    const int a_in = act32_for(false);
    const bool ready = attn_in_ready_;  // (the layer before made this input with its residual add: post_norm_add)
    attn_in_ready_ = false;
    if (d.writes_kv && !L.wk.N) {  // (q, k, v stacked: one matmul, see load_attn)
      if (!ready) rmsnorm_quant(x_, 0, L.attn_norm, E, Mp, T, a_in);
      linear("gemm_qkv", L.wq, Mp, big_, ldq, 0, false, a_in);
    } else {
      H8Share sh(this);  // (one rotation of the input for the three, engine_h8.h; with ARC_H8_NORM made by the norm)
      if (!ready) rmsnorm_h8(x_, 0, L.attn_norm, E, Mp, T, a_in, L.wq);
      std::optional<zrt::LaunchGroup> lg;  // (#135: q, k and v, their columns of big_'s rows, dense_group_ok)
      if (d.writes_kv && d.v_mode && dense_group_ok(T, {&L.wq, &L.wk, &L.wv})) dense_group(lg);
      linear("gemm_q", L.wq, Mp, big_, ldq, 0, false, a_in);
      if (d.writes_kv) linear("gemm_k", L.wk, Mp, big_, ldq, nq, false, a_in);
      if (d.writes_kv && d.v_mode) linear("gemm_v", L.wv, Mp, big_, ldq, nq + nk, false, a_in);
    }
    float_attention(L, d, T);
    const int a_out = act32_for(true), fused = 1, gelu = 0;  // (o_'s rows quantized as they are)
    set_args(k_swiglu_, 0, o_, nq, Mp, T, aq_, asc_, absum_, a_out, fused, gelu);
    run_rows_quant("attn_gate_quant", nq, T, Mp);
    h8_last_K_ = -1;  // (new rows in aq_: an H8Share scope's rotation is no longer theirs)
    block_out("gemm_o", L.wo, Mp, a_out, L.attn_out_norm, T, L.post_norm, &ffn_in_ready_);
  }

  // precise QSA's prompt attention in f16 on XMX (kernels/attn_fx16.cl, 2026-12-08, opt-in while the B-series measure
  // it): ARC_QSA_FX16=1 on GPUs with 16-lane XMX, =2 with the DPAS emulated on any GPU (the laptop's check, slow);
  // ARC_QSA_FX16_WG="NT,NH" token groups of 8 x q heads a work-group (default 4 x 1). Chunks of more than 8 tokens only,
  // heads of 256 dims only (the kernel's HD; attn_fa's too). Checked once per device and form at first use against
  // attn_fa -DFA_QSA on random data (qsa_fx16_check); more than 2e-2 of the output range apart, or not built: attn_fa
  cl_kernel qsa_fx16_kernel(int& nt, int& nhw) {
    static const int mode = getenv("ARC_QSA_FX16") ? atoi(getenv("ARC_QSA_FX16")) : 0;
    if (mode != 1 && mode != 2) return nullptr;
    if (mode == 1 && (!cl_.xmx || cl_.sg8)) return nullptr;
    if (hp.head_dim != 256 || hp.n_head % hp.n_head_kv) return nullptr;
    const int hpg = hp.n_head / hp.n_head_kv;
    nt = 4, nhw = 1;
    if (const char* w = getenv("ARC_QSA_FX16_WG")) sscanf(w, "%d,%d", &nt, &nhw);
    if (nt < 1 || nhw < 1 || hpg % nhw || nt * nhw > 32) nt = 4, nhw = 1;
    // (its q rows in local memory, 4 KB a sub-group: a shape past the GPU's goes back to 4 x 1, and to attn_fa where
    //  even that does not fit; 2026-12-23, the shape was not checked)
    if (const long slm = plan_dev_ ? (long)zrt::slm_bytes(plan_dev_->dev) : 0) {
      if (gemm::attn_fx16_slm(256, nt, nhw) > slm) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
          zlog::eprintf("inferzero: ARC_QSA_FX16_WG=%d,%d left out: its local memory %ld bytes is past the GPU's %ld\n",
                        nt, nhw, gemm::attn_fx16_slm(256, nt, nhw), slm);
        nt = 4, nhw = 1;
      }
      if (gemm::attn_fx16_slm(256, nt, nhw) > slm) return nullptr;
    }
    const std::string defs = "-cl-intel-256-GRF-per-thread -DHD=256 -DHPG=" + std::to_string(hpg) + " -DNT=" +
                             std::to_string(nt) + " -DNH=" + std::to_string(nhw) + (mode == 2 ? " -DATTN_XMX_EMU" : "");
    static std::mutex mu;
    static std::map<std::string, bool> known;
    const std::string key = cl_.device_id + "|" + defs;
    {
      std::lock_guard<std::mutex> g(mu);
      auto it = known.find(key);
      if (it == known.end()) {
        const double d = qsa_fx16_check(defs, nt, nhw);
        it = known.emplace(key, d >= 0).first;
        if (d >= 0)
          zlog::eprintf("inferzero: precise mode's prompt attention in f16 on XMX (attn_fx16%s, %d x 8 tokens x %d heads a "
                        "work-group; against attn_fa: max difference %.1e of the output range)\n",
                        mode == 2 ? ", DPAS emulated: tests" : "", nt, nhw, d);
      }
      if (!it->second) return nullptr;
    }
    return kernel("attnfx16", defs, "attn_fx16");
  }
  // attn_fx16 against attn_fa -DFA_QSA on random data: one KV head and its q heads, three cases over a cache whose rows
  // past the chunk hold large values (rows this pass did not write): 45 tokens at 27 with a mask of 16-key blocks (a
  // partial 8-row group, earlier keys, unselected blocks), 70 tokens at 0 without a mask, 37 tokens at 40 with 32-key
  // blocks. Returns the largest difference over the largest output value, or -1 (more than 2e-2: f16's q and P
  // roundings give ~1e-3)
  double qsa_fx16_check(const std::string& defs, int nt, int nhw) {
    zrt::LaunchReal real_;  // (run for real under runz --spill-dry)
    const int hpg = hp.n_head / hp.n_head_kv, nh = hpg, hd = 256;
    const double tol = 2e-2;
    uint32_t seed = 9157;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return (float)(seed >> 8) / 16777216.0f; };  // [0, 1)
    std::vector<cl_mem> bufs;
    auto mk = [&](const void* p, size_t bytes) { cl_mem m = buf(bytes, p); bufs.push_back(m); return m; };
    struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    double worst = 0;
    try {
      const struct { int M, p0, cap, qr; } cases[3] = {{45, 27, 80, 16}, {70, 0, 80, 0}, {37, 40, 96, 32}};
      for (const auto& c : cases) {
        const int qmw = c.qr ? 1 : 0, qr = c.qr ? c.qr : 1;
        std::vector<float> q((size_t)c.M * nh * hd), out((size_t)c.M * nh * hd, 0.0f);
        for (auto& v : q) v = (rnd() * 2 - 1) * 0.25f;
        std::vector<uint16_t> kc((size_t)c.cap * hd), vc((size_t)c.cap * hd);
        for (int t = 0; t < c.cap; ++t)
          for (int d = 0; d < hd; ++d) {
            const bool written = t < c.p0 + c.M;
            kc[(size_t)t * hd + d] = f32_to_fp16(written ? rnd() * 2 - 1 : 30000.0f);
            vc[(size_t)t * hd + d] = f32_to_fp16(written ? rnd() * 2 - 1 : -30000.0f);
          }
        std::vector<uint32_t> mask((size_t)c.M * 1);
        for (int m = 0; m < c.M; ++m) mask[m] = m % 5 == 0 ? 0u : (uint32_t)(rnd() * 64.0f) | (m % 3 == 0 ? 1u : 0u);
        const cl_mem bq = mk(q.data(), q.size() * 4), bk = mk(kc.data(), kc.size() * 2), bv = mk(vc.data(), vc.size() * 2),
                     bm = mk(mask.data(), mask.size() * 4);
        std::vector<float> res[2];
        for (int x = 0; x < 2; ++x) {
          const cl_mem bo = mk(out.data(), out.size() * 4);
          int cx = c.cap, nn = nh, nkv = 1, p0 = c.p0, mm = c.M, w = qmw, r = qr;
          if (x == 0) {
            const int gq = fa_gq();
            cl_kernel k = kernel("ops", "-cl-intel-256-GRF-per-thread -DGQ=" + std::to_string(gq) + " -DFA_QSA" + fa_vb_def() + fa_u1_def() + attn_fa_defs(), "attn_fa");
            set_args(k, 0, bq, bk, bv, cx, nn, nkv, p0, mm, bo, bm, w, r);
            size_t gws[3] = {16, (size_t)(nh / gq), (size_t)((c.M + 15) / 16 * 16)}, lws[3] = {16, 1, 16};
            run("qsa_fx16_check", k, 3, gws, lws);
          } else {
            cl_kernel k = kernel("attnfx16", defs, "attn_fx16");
            set_args(k, 0, bq, bk, bv, cx, nn, p0, mm, bo, bm, w, r);
            const int tq = 8 * nt, lsz = 16 * nt * nhw;
            size_t gws[2] = {(size_t)(c.M + tq - 1) / tq * lsz, (size_t)(hpg / nhw)}, lws[2] = {(size_t)lsz, 1};
            run("qsa_fx16_check", k, 2, gws, lws);
          }
          res[x].resize(out.size());
          CL_CHECK(clEnqueueReadBuffer(cl_.queue, bo, CL_TRUE, 0, res[x].size() * 4, res[x].data(), 0, nullptr, nullptr));
        }
        double mref = 0, mdiff = 0;
        for (size_t i = 0; i < out.size(); ++i) {
          mref = std::max(mref, (double)std::fabs(res[0][i]));
          const double d = std::fabs((double)res[0][i] - res[1][i]);
          mdiff = std::isfinite(d) ? std::max(mdiff, d) : 1e30;
        }
        worst = std::max(worst, mref > 0 ? mdiff / mref : 1e30);
      }
      if (worst > tol) {
        zlog::eprintf("inferzero: attn_fx16 differs from attn_fa by %.2e of the output range (more than %.0e): attn_fa "
                      "(please report)\n", worst, tol);
        worst = -1;
      }
    } catch (const zrt::GpuWaitError&) {
      for (cl_mem& m : bufs) free_buf(m);
      throw;
    } catch (const std::exception& e) {
      zlog::eprintf("inferzero: attn_fx16 does not build here (%s): attn_fa\n", e.what());
      worst = -1;
    }
    for (cl_mem& m : bufs) free_buf(m);
    return worst;
  }
  // (the plan's qsl=2, a test: each listed row's tiles against the tiles the mask lets attn_fa see, read back on the
  //  host: a key k <= pos is seen if it lies in the incomplete tail (k >= nv x qr) or its block's mask bit is set. A
  //  difference is said with its layer, row and position; a summary line every 1,000 rows)
  void qsa_list_check(const Layer& L, int T, int pos0) {
    const int qmw = qsa_mask_words(ctx), tls = qsa_tls(ctx), qr = std::max(1, L.qr);
    std::vector<uint32_t> mk((size_t)T * qmw);
    std::vector<int32_t> tl((size_t)T * tls);
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, qsa_mask_, CL_TRUE, 0, mk.size() * 4, mk.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, qsa_tl_, CL_TRUE, 0, tl.size() * 4, tl.data(), 0, nullptr, nullptr));
    static long rows = 0, bad = 0;
    for (int m = 0; m < T; ++m) {
      const int pos = pos0 + m, nv = (pos + 1) / qr;
      std::vector<int> want;
      for (int t = 0; t <= pos / 16; ++t) {
        bool seen = false;
        for (int k = t * 16; k < t * 16 + 16 && k <= pos && !seen; ++k)
          seen = k >= nv * qr || ((mk[(size_t)m * qmw + (k / qr) / 32] >> ((k / qr) & 31)) & 1u);
        if (seen) want.push_back(t);
      }
      const int32_t* got = tl.data() + (size_t)m * tls;
      bool same = got[0] == (int)want.size();
      for (size_t i = 0; same && i < want.size(); ++i) same = got[1 + i] == want[i];
      ++rows;
      if (!same && ++bad <= 20)
        zlog::eprintf("inferzero: qsl check: layer %d row %d position %d: the list has %d tiles, the mask %zu%s\n", L.il,
                      m, pos, got[0], want.size(), got[0] == (int)want.size() ? " (other tiles)" : "");
    }
    if (rows % 1000 < (long)T) zlog::eprintf("inferzero: qsl check: %ld rows, %ld differ\n", rows, bad);
  }
  // (a_out >= 0, the plan's fgate (feat/attn-dec3 1c), up to 8 rows: attn_fa also gates and quantizes its output as
  //  attn_gate_quant would, rows Mp, act32 a_out; true when it did, so layer_attn skips attn_gate_quant)
  bool qsa_float_attention(Layer& L, int T, int pos0, bool sparse, int Mp = 0, int a_out = -1) {
    if (T > 8) {
      int nt = 0, nhw = 0;
      if (cl_kernel k = qsa_fx16_kernel(nt, nhw)) {
        int cap = ctx, nh = hp.n_head, pp = pos0, tt = T;
        int qmw = sparse ? qsa_mask_words(ctx) : 0, qr = std::max(1, L.qr);
        set_args(k, 0, qrope_, L.kc, L.vc, cap, nh, pp, tt, o_, qsa_mask_, qmw, qr);
        const int hpg = hp.n_head / hp.n_head_kv, tq = 8 * nt, lsz = 16 * nt * nhw;
        size_t gws[2] = {(size_t)(T + tq - 1) / tq * lsz, (size_t)hp.n_head_kv * (hpg / nhw)}, lws[2] = {(size_t)lsz, 1};
        // (--prof: f16 products on XMX; the sparse masks keep each row's top qsa_topk keys)
        launch_flops(attn_f_bytes(hp.n_head_kv, hp.head_dim, pos0 + T, T, nh), attn_ops(nh, hp.head_dim, pos0, T, sparse ? hp.qsa_topk : 0), true);
        run("attention", k, 2, gws, lws);
        return false;
      }
    }
    const bool split = T <= 8 && pos0 + T > 128;
    // (the plan's qsl: the split over the row's seen tiles where qsa_select listed them (sparse rows), toward dec_sg
    //  sub-groups, at most fa_part_'s 512 splits a row over the 8 rows' room (8 x 64); else the earlier split, equal
    //  shares of every tile, 8 tiles a split up to 64)
    //  Step 2 (2026-12-09): the dense rows too (QSA dense below 2,048 keys, or off): every tile, toward the same
    //  target; and at least 2 tiles a split, as the combine's cost grows with the splits (precise 4K: 22 -> 37 ms / 64
    //  tokens on the 125H at one tile a split)
    const bool qlist = split && sparse && qsa_listed_;
    const int gq = fa_gq(), hgs = hp.n_head / gq;
    int ns = split ? std::min(64, ((pos0 + T + 15) / 16 + 7) / 8) : 1;
    if (split && attn_plan().qsl) {
      const int all = (pos0 + T + 15) / 16;
      const int tiles = qlist ? std::min(all, hp.qsa_topk / std::max(1, L.qr) + 2) : all;  // (seen tiles at most: a selected block each, the tail)
      ns = std::clamp((qsa_dec_sg() + hgs - 1) / hgs, 1, std::max(1, std::min(512 / T, tiles / 2)));
    }
    // (the plan's fcomb, feat/attn-dec3 1b: the split's parts combined inside attn_fa by the last split of each row
    //  and head group, counted in fa_cnt_ (zeroed when made, each count set back to 0 by that split), no combine launch)
    const bool fcomb = split && attn_plan().fa_fcomb;
    const std::string defs = "-cl-intel-256-GRF-per-thread -DGQ=" + std::to_string(gq) + " -DFA_QSA" +
                             (split ? std::string(" -DFA_QSA_SPLIT") : fa_vb_def()) + (qlist ? " -DFA_QLIST" : "") +
                             fa_u1_def() + attn_fa_defs();
    const bool fgate = a_out >= 0 && T <= 8 && (!split || fcomb);
    cl_kernel k = kernel("ops", defs + (fcomb ? " -DFA_FCOMB" : "") + (fgate ? " -DFA_FGATE" + h8f_defs_ : std::string()), "attn_fa");
    int cap = ctx, nh = hp.n_head, nkv = hp.n_head_kv, pp = pos0, tt = T;
    int qmw = sparse ? qsa_mask_words(ctx) : 0, qr = std::max(1, L.qr);
    set_args(k, 0, qrope_, L.kc, L.vc, cap, nh, nkv, pp, tt, o_, qsa_mask_, qmw, qr);
    if (split) set_args(k, 12, ns, fa_part_);
    if (qlist) {
      int tls = qsa_tls(ctx);
      set_args(k, 14, qsa_tl_, tls);
      if (attn_plan().qsl == 2) qsa_list_check(L, T, pos0);
    }
    if (fcomb) {
      if (!fa_cnt_) {  // (a count per row (8 at most) and head group (nh at most), all 0)
        std::vector<int> z((size_t)8 * std::max(hp.n_head, mtp_g_nh_), 0);
        fa_cnt_ = buf(z.size() * sizeof(int), z.data());
      }
      set_args(k, qlist ? 16 : 14, fa_cnt_);
    }
    if (fgate) {  // (attn_gate_quant's arguments after the others)
      int ldq = nh * hp.head_dim * 2 + 2 * nkv * hp.head_dim, K = nh * hp.head_dim, M = Mp, a32 = a_out;
      set_args(k, 12 + (split ? 2 : 0) + (qlist ? 2 : 0) + (fcomb ? 1 : 0), big_, ldq, K, M, aq_, asc_, absum_, a32);
    }
    // (the plan's fz, feat/attn-dec3 1a: sub-groups a work-group along rows x splits; the spare ones return at once.
    //  The kind's default is for passes of 1-8 rows and, on Xe-LPG, prompt chunks that end past 4,096 keys; the other
    //  chunks take fa_fz_pp, 16 unless fz is set by hand: docs/before-after.md 2026-12-13)
    const int fz = attn_plan().fa_fz_of(T, pos0 + T);
    size_t gws[3] = {16, (size_t)(nh / fa_gq()), (size_t)((T * ns + fz - 1) / fz * fz)}, lws[3] = {16, 1, (size_t)fz};
    launch_flops(attn_f_bytes(nkv, hp.head_dim, pos0 + T, T, nh), attn_ops(nh, hp.head_dim, pos0, T, sparse ? hp.qsa_topk : 0));
    run("attention", k, 3, gws, lws);
    if (split && !fcomb) {
      cl_kernel combine = kernel("ops", defs + (attn_plan().qsl ? " -DFA_COMB_LDS" : ""), "qsa_fa_combine");  // (step 2)
      set_args(combine, 0, fa_part_, nh, ns, o_);
      size_t global[3] = {256, (size_t)nh, (size_t)T}, local[3] = {256, 1, 1};
      run("attn_combine", combine, 3, global, local);
    }
    return fgate;
  }
  // ARC_ROPE_TAB: the rotary angles of rows rp .. rp + T - 1 (zero/kernels/ops_attn.cl rope_table_q), once a pass: they
  // depend on the positions alone, so a table that already holds these rows stays good for every layer and slot
  cl_mem qrope_table(int rp, int T, float theta_scale) {
    if (qrt_pos_ == rp && T <= qrt_T_) return qrope_tab_;
    set_args(k_rope_tab_q_, 0, qrope_tab_, hp.n_rot / 2, rp, theta_scale);
    size_t gws[2] = {(size_t)hp.n_rot / 2, (size_t)T};
    run("rope_table", k_rope_tab_q_, 2, gws, nullptr);
    qrt_pos_ = rp;
    qrt_T_ = T;
    return qrope_tab_;
  }
  void layer_attn(Layer& L, int T, int Mp) {
    qsa_ix_for_ = nullptr;  // (no indexer rows carried in from another layer, qsa_prepare)
    if (float_attn_model() || hp.gemma) return layer_float_attn(L, T, Mp);
    // (the attention plan's sized prep, AttnPrep::Sized: attn_prep built at the model's head size, zero/engine_load.h;
    //  a layer's window, ring and RoPE from Layer::att: lwin keys a query sees (0: all), K / V in lcap rows (a ring,
    //  att_cap, or the context's), n_rot 0 without RoPE. Every model but Muse Glimmer: 0, ctx and its n_rot, as before)
    const bool sized = attn_plan().prep == gemm::AttnPrep::Sized;
    const int lwin = L.att.window, lcap = att_cap(L.att, ctx), lrot = L.att.rope ? hp.n_rot : 0;
    // (the keys a chunk's rows read in all: from the first row's window on)
    const auto keys = [&](int p0, int T) { return lwin ? std::min(p0 + T, lwin + T - 1) : p0 + T; };
    const int E = hp.n_embd, nh = hp.n_head, nkv = hp.n_head_kv, hd = hp.head_dim;
    const int ldq = nh * hd * 2 + 2 * nkv * hd;
    const int a_in = act32_for(false);
    // (without q / k norms, attn_prep -DPREP_PLAIN: the weights a stand-in, never read)
    const cl_mem qnw = hp.attn_plain ? qsc_ : L.q_norm, knw = hp.attn_plain ? qsc_ : L.k_norm;
    if (!L.wk.N) {  // (q, k, v stacked: float weights, see load_attn; a gate of its own after them)
      if (!hp.streams()) rmsnorm_quant(x_, 0, L.attn_norm, E, Mp, T, a_in);
      linear("gemm_qkv", L.wq, Mp, big_, ldq, 0, false, a_in);
      if (hp.attn_gate_sep) linear("gemm_attn_gate", L.wg, Mp, big_, ldq, (nh + 2 * nkv) * hd, false, a_in);
    } else {
      H8Share sh(this);  // (one rotation of the input for the three, engine_h8.h; with ARC_H8_NORM made by the norm)
      if (!hp.streams()) rmsnorm_h8(x_, 0, L.attn_norm, E, Mp, T, a_in, L.wq);
      // (#135: q, k and v, their columns of big_'s rows, in one launch group (dense_group_ok), and with them Flash Next
      //  / Qwen4's QSA indexer, which reads the same rows: made here, qsa_prepare then skips it. The indexer moves only
      //  with ARC_ZE_UNORDERED=1, so the launch order without it is as before)
      // (q | gate interleaved per head in the file's q, or q alone with the gate a matrix of its own, Layer::wg, after
      //  k and v, Hparams::attn_gate_sep: the row [q | k | v | gate], each product with its own type)
      // (no gate at all, Hparams::attn_plain: q alone too)
      const int qn = hp.attn_gate_sep || hp.attn_plain ? nh * hd : nh * hd * 2;
      // (no group with a separate gate (Muse Glimmer): #135's groups cover the Qwen / Qwen4 / Flash Next layers only)
      std::optional<zrt::LaunchGroup> lg;
      if (!hp.attn_gate_sep && !hp.attn_plain &&
          (dense_group_ok(T, {&L.wq, &L.wk, &L.wv}) || (T > 8 && group_h8_test())))
        dense_group(lg);
      linear("gemm_q", L.wq, Mp, big_, ldq, 0, false, a_in);
      linear("gemm_k", L.wk, Mp, big_, ldq, qn, false, a_in);
      linear("gemm_v", L.wv, Mp, big_, ldq, qn + nkv * hd, false, a_in);
      if (hp.attn_gate_sep) linear("gemm_attn_gate", L.wg, Mp, big_, ldq, qn + 2 * nkv * hd, false, a_in);
      if (lg && T <= 8 && zrt::unordered() && batch_.empty() && L.qr > 0 && !hp.qsa_off && group_w(L.ix)) {
        linear("qsa_ix", L.ix, Mp, qsa_ixo_, (1 + hp.qsa_heads) * hp.qsa_dim, 0, 0, a_in);
        qsa_ix_for_ = &L;
      }
    }
    if (!batch_.empty()) {  // a batched pass: each sequence's rows with its slot's caches and position (T <= 8)
      // (attn_prep computes its own angles here, ARC_ROPE_TAB or not: the table holds one run of positions)
      const cl_mem qi0 = qi_, qsc0 = qsc_, o0 = o_;
      if (L.qr > 0 && !hp.qsa_off) qsa_ix_rows(L, T, Mp, a_in);
      for (const BatchSeq& q : batch_) {
        point_to(q.slot);
        float eps = hp.eps, kq_scale = 1.0f / std::sqrt((float)hd);
        float theta_scale = hp.n_rot ? std::pow(hp.rope_base, -2.0f / hp.n_rot) : 0.0f;
        int p0 = q.pos, nr = lrot, cx = lcap, f32a = hp.streams() && !opt.attn_int8 ? 1 : 0, rs = q.rs, ur = 0,
            Tq = q.n;
        struct alignas(16) Int4 { int x, y, z, w; } sect = {hp.rope_sect[0], hp.rope_sect[1], hp.rope_sect[2], hp.rope_sect[3]};
        qi_ = from(qi0, (size_t)q.row * nh * hd);
        qsc_ = from(qsc0, (size_t)q.row * nh * 4);
        o_ = from(o0, (size_t)q.row * nh * hd * 4);
        set_args(k_attn_prep_, 0, from(big_, (size_t)q.row * ldq * 4), ldq, nh, nkv, qnw, knw, Tq, p0, eps,
                 theta_scale, nr, kq_scale, qrope_, L.kc, L.vc, cx, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, f32a, rs, qsc_, ur, sect);
        size_t gws[2] = {(size_t)(nh + nkv) * 16, (size_t)Tq}, lws[2] = {16, 1};
        v4w_arg(k_attn_prep_, L);
        run("attn_prep", k_attn_prep_, 2, gws, lws);
        const bool sparse = L.qr > 0 && qsa_seq(L, q.row, Tq, q.pos, q.rs, 0);
        if (!opt.attn_int8 && L.qr > 0) qsa_float_attention(L, Tq, q.pos, sparse);
        else if (sparse) qsa_attention(L, Tq, q.pos);  // (Flash Next: its blocks)
        else attn_decode_rows("attention", L, lcap, nkv, nh / nkv, hd, q.pos, Tq, lwin);
      }
      qi_ = qi0;
      qsc_ = qsc0;
      o_ = o0;
    } else {
      float eps = hp.eps, kq_scale = 1.0f / std::sqrt((float)hd);
      float theta_scale = hp.n_rot ? std::pow(hp.rope_base, -2.0f / hp.n_rot) : 0.0f;
      int p0 = pos, nr = lrot, cx = lcap, f32a = opt.attn_int8 ? 0 : 1, rs = rope_shift, ur = use_rpos_;
      struct alignas(16) Int4 { int x, y, z, w; } sect = {hp.rope_sect[0], hp.rope_sect[1], hp.rope_sect[2], hp.rope_sect[3]};
      const bool tab = k_attn_prep_t_ && !ur;  // (ARC_ROPE_TAB: the angles' table in rpos's place)
      cl_kernel kp = tab ? k_attn_prep_t_ : k_attn_prep_;
      const cl_mem rp = tab ? qrope_table(p0 + rs, T, theta_scale) : rpos_ ? rpos_ : qsc_;
      set_args(kp, 0, big_, ldq, nh, nkv, qnw, knw, T, p0, eps, theta_scale, nr, kq_scale, qrope_, L.kc, L.vc,
               cx, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, f32a, rs, rp, ur, sect);
      size_t gws[2] = {(size_t)(nh + nkv) * 16, (size_t)T}, lws[2] = {16, 1};
      v4w_arg(kp, L);
      run("attn_prep", kp, 2, gws, lws);
      if (L.att.ring) att_wrote(pos + T);  // (a ring's slots taken: engine_rings.h; a batch's, at its commit)
    }
    const bool qsa = batch_.empty() && L.qr > 0 && qsa_prepare(L, T, Mp, a_in);
    // (the route and its values: the attention plan, zero/gemm/strategies/attn.h; the same order as before: the float
    //  attention, the sparse masks, up to 8 rows, attn_ps past its start, attn_fx where built, attn_q8)
    gemm::AttnRoute ar = batch_.empty() ? attn_route(qsa, T, pos) : gemm::AttnRoute::Dec;
    const gemm::AttnPlan& ap = attn_plan();
    // (attn_fx / attn_fxq read one scale a row: Qwen4 KV8's four scale blocks keep to attn_q8 / attn_ps / attn_decode)
    if (kv8_sb(hd) > 1 && ar == gemm::AttnRoute::Fx) ar = gemm::AttnRoute::Q8;
    // (a split's MTP layer, its whole head counts: k_attn_fx_ / k_attn_q8_ hold the shard's; attn_q8 built for its
    //  own instead, zero/gemm/strategies/attn.h attn_hpg_differs, #131)
    if (attn_hpg_differs() && (ar == gemm::AttnRoute::Fx || ar == gemm::AttnRoute::Q8x)) ar = gemm::AttnRoute::Q8;
    // (attn_ps whose work-group the built kernel cannot take: its keys go off, and the chunk takes the next route)
    cl_kernel kps = ar == gemm::AttnRoute::Ps ? attn_ps_kernel(hd) : nullptr;
    if (ar == gemm::AttnRoute::Ps && !kps) ar = attn_route(qsa, T, pos);
    bool gated = false;  // (the attention gated and quantized its output itself: the plan's fgate)
    if (!batch_.empty()) {
      // (done above, per sequence)
    } else if (ar == gemm::AttnRoute::Fa && L.qr > 0) {
      attn_note(ar, T, qsa ? "float, sparse masks" : "float");
      // (the plan's fgate: only where attn_gate_quant would run below, not the H8 output's attn_gate_h8r, not V4R)
      const bool fg = ap.fa_fgate && !hp.attn_plain && v4r_opt().empty() &&
                      (hp.streams() || !h8_out_ok(L.wo, nh * hd, Mp, T));
      gated = qsa_float_attention(L, T, pos, qsa, Mp, fg ? act32_for(true) : -1);
    } else if (qsa) {
      cl_kernel kfx = T > 8 && kv8_sb(hd) == 1 ? attnfxq_kernel(L.qr) : nullptr;
      attn_note(kfx ? gemm::AttnRoute::Fxq : ar, T, "sparse masks");
      qsa_attention(L, T, pos, kfx);
    } else if (ar == gemm::AttnRoute::Dec) {
      // flash-decoding, token by token (single tokens and speculative verification): split the keys over many
      // sub-groups, then merge
      attn_note(ar, T, "up to 8 rows");
      attn_decode_rows("attention", L, lcap, nkv, nh / nkv, hd, pos, T, lwin);
    } else if (ar == gemm::AttnRoute::Ps) {
      // long prompts: head dims split over sub-groups (attn_ps; one scale per row: bit-identical to attn_q8)
      attn_note(ar, T, "past its start");
      const int lsz = attn_ps_lsz();
      cl_kernel kp = kps;
      int p0 = pos, cx = lcap, nn = nh, TT = T, w = lwin;
      set_args(kp, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cx, nn, p0, TT, o_, w);
      size_t gws[2] = {(size_t)(T + ap.ps_tpw - 1) / ap.ps_tpw * lsz, (size_t)nkv}, lws[2] = {(size_t)lsz, 1};
      // (--prof: every position to the chunk's end)
      launch_bytes(attn_bytes(nkv, hd, keys(pos, T), T, nh, 0), attn_ops(nh, hd, pos, T, lwin));
      run("attention", kp, 2, gws, lws);
    } else if (ar == gemm::AttnRoute::Fx) {
      // (plain causal prompts as flash attention on XMX: zero/xe2/engine_xe2.h)
      attn_note(ar, T, "built and checked");
      int p0 = pos, cx = lcap;
      int win = 0, nlo = -1, nhi = -1;  // (attn_fx has no window: the plan keeps it off a model with one)
      set_args(k_attn_fx_, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cx, nh, p0, T, o_, win, nlo, nhi);
      size_t gws[2], lws[2];
      attnfx_grid(T, nkv, gws, lws);
      launch_bytes(attn_bytes(nkv, hd, pos + T, T, nh, 0), attn_ops(nh, hd, pos, T, 0), true);
      run("attention", k_attn_fx_, 2, gws, lws);
    } else if (ar == gemm::AttnRoute::Q8 || ar == gemm::AttnRoute::Q8x) {
      attn_note(ar, T, ar == gemm::AttnRoute::Q8x ? "on XMX, checked" : "DP4a");
      int p0 = pos, cx = lcap;
      int win = lwin, nlo = -1, nhi = -1;
      const bool own = attn_hpg_differs() && k_attn_q8_mtp_;  // (k_attn_q8_mtp_ is null only in a dry load)
      const int tpw = own ? attn_q8_mtp_tpw_ : attn_tpw(), lsz = 16 * attn_nsp() * tpw;
      cl_kernel kq8 = own ? k_attn_q8_mtp_ : k_attn_q8_;
      set_args(kq8, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cx, nh, p0, T, o_, win, nlo, nhi);
      size_t gws[2] = {(size_t)(T + tpw - 1) / tpw * lsz, (size_t)nkv}, lws[2] = {(size_t)lsz, 1};
      launch_bytes(attn_bytes(nkv, hd, keys(pos, T), T, nh, 0), attn_ops(nh, hd, pos, T, lwin),
                   ar == gemm::AttnRoute::Q8x);
      run("attention", kq8, 2, gws, lws);
    } else {
      attn_note(ar, T, "float");
      int p0 = pos, cx = ctx;
      set_args(k_attn_, 0, qrope_, L.kc, L.vc, cx, nh, nkv, p0, T, o_);
      size_t gws[3] = {16, (size_t)(nh / ap.fa_gq), (size_t)Mp}, lws[3] = {16, 1, 16};
      launch_flops(attn_f_bytes(nkv, hd, pos + T, T, nh), attn_ops(nh, hd, pos, T, 0));
      run("attention", k_attn_, 3, gws, lws);
    }
    const int a_out = act32_for(true);
    // (ARC_H8_OUT: the gate rotates its rows for wo, engine_h8.h; 256-dim heads, not the sized prep's)
    if (!hp.streams() && !sized && h8_out_ok(L.wo, nh * hd, Mp, T)) {
      H8Share sh(this);
      int K = nh * hd;
      cl_kernel k = h8_out_kernel("attn_gate_h8r", K, Mp, L.wo.role, v4r_opt());  // (ARC_KV_V4R: V's rotation undone)
      set_args(k, 0, o_, big_, ldq, K, Mp, T, aq_, asc_, absum_, a_out, h8_aq_, h8_asc_);
      h8_out_run("attn_gate_h8r", k, K, Mp);
      block_out("gemm_o", L.wo, Mp, a_out, L.attn_out_norm, T);
      return;
    }
    if (!gated) {  // (attn_fa -DFA_FGATE did it: the plan's fgate)
      int K = nh * hd;
      // (a gate of its own: its columns after k and v, attn_gate_quant -DGATE_SEP)
      const cl_mem gsrc = hp.attn_gate_sep ? from(big_, (size_t)(nh * hd + 2 * nkv * hd) * 4) : big_;
      set_args(k_attn_gate_, 0, o_, gsrc, ldq, K, Mp, T, aq_, asc_, absum_, a_out);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      if (wide_rows(T)) run_rows_wide("attn_gate_quant", k_attn_gate_, K, T);
      else run("attn_gate_quant", k_attn_gate_, 2, gws, lws);
    }
    if (hp.streams()) tp_out_hc("gemm_o", L.wo, Mp, a_out);
    else block_out("gemm_o", L.wo, Mp, a_out, L.attn_out_norm, T);
  }

  // An attention or FFN output into the residual stream: x_ += act * W^T (tp_out). With the output norms
  // (Hparams::post_norms, Muse Glimmer, Gemma 4) the product goes to big_ first, a split's sum whole there, then
  // post_norm_add
  void block_out(const char* name, const GpuWeight& wt, int Mp, int act32, cl_mem w, int T, cl_mem next = nullptr,
                 bool* ready = nullptr) {
    if (!hp.post_norms) return tp_out(name, wt, Mp, act32);
    tp_out_to(name, wt, Mp, act32, big_, false);
    post_norm_add(w, T, Mp, 1.0f, next, ready);
  }
  // x_ = (x_ + rmsnorm(big_) * w) * s at post_eps, T rows (block_out, and a split's shard without attention heads).
  // Gemma 4, up to 8 rows: the next block's input (x_ normed with next, quantized) from the same launch, *ready set.
  // (Gemma's kernels stay add_rmsnorm / add_norm_quant: the same sum in post_norm_add's sub-group size gives other
  //  last bits, and the 26B's KL moves with those: #125)
  void post_norm_add(cl_mem w, int T, int Mp = 0, float s = 1.0f, cl_mem next = nullptr, bool* ready = nullptr) {
    if (hp.gemma) {
      if (T > 8 || !next) return add_rmsnorm(w, T, s);
      add_norm_quant(w, T, Mp, s, next, true, act32_for(false));
      *ready = true;
      return;
    }
    if (!k_post_norm_) k_post_norm_ = kernel("ops", "", "post_norm_add");
    int E = hp.n_embd;
    float eps = hp.post_eps;
    set_args(k_post_norm_, 0, x_, big_, w, E, eps);
    size_t gws[2] = {256, (size_t)T}, lws[2] = {256, 1};
    run("post_norm_add", k_post_norm_, 2, gws, lws);
  }
  // the next layer's attention norm (the last layer: none; a layer split's cut: the next stage's first, pp_enter)
  cl_mem next_attn_norm(const Layer& L) const {
    const size_t i = (size_t)(L.il + 1 - pp_lo());
    return i < layers_.size() ? layers_[i].attn_norm : pp_next_norm_;
  }
  // The FFN's product into the residual stream, with what a model has between the two
  void ffn_out(Layer& L, int T, int Mp) {
    if (hp.moe) gemma_experts(L, T, Mp);  // (the only experts beside a dense FFN: run_layer)
    if (hp.n_ple) return gemma_ple_out(L, T, Mp);
    post_norm_add(L.ffn_out_norm, T, Mp, L.out_scale, next_attn_norm(L), &attn_in_ready_);
  }

  void layer_ffn(Layer& L, int T, int Mp) {
    // (ARC_NPU=1: a share of gate / up on the NPU, zero/npu/engine_npu.h; its output added as tp_out's, so not with
    //  the output norms)
    if (!hp.post_norms && npu_ffn(L, T, Mp)) return;
    const int E = hp.n_embd, F = hp.n_ff;
    const int a_in = act32_for(false);
    // prompt chunks: the up GEMM applies silu(gate) * up in its epilogue (no split-K for K = n_embd <= 8192)
    // (two passes, ARC_OUTCH's column, or gelu: no fused epilogue)
    const int fused = cur_T_ > 8 && E <= 8192 && !q2mm_ && !h8_q2() && outch_ < 0 && L.up.N && !hp.geglu ? 1 : 0;
    if (!fused && !ffn_in_ready_) rmsnorm_quant(x_, 0, L.post_norm, E, Mp, T, a_in);
    ffn_in_ready_ = false;  // (the attention's residual add made it: post_norm_add)
    if (npu_gemma_ffn(L, T, Mp, a_in)) return ffn_out(L, T, Mp);  // (--npu: Gemma's matmuls shared with the NPU)
    if (!L.up.N) {  // (gate and up stacked, rows [gate | up] as below: one matmul; Qwen3 dense, see load_weights)
      linear("gemm_gateup", L.gate, Mp, big_, 2 * F, 0, 0, a_in);
    } else if (fused) {
      H8Share sh(this);  // (one rotation of the input for both, engine_h8.h; with ARC_H8_NORM made by the norm)
      rmsnorm_h8(x_, 0, L.post_norm, E, Mp, T, a_in, L.gate);
      // (ARC_GEMM_XW_GU=1: both in one gemm_xw launch, the same values; zero/xe2/engine_xw.h)
      if (!linear_gu(L.gate, L.up, Mp, big_, F, a_in, true)) {
        linear("gemm_gate", L.gate, Mp, big_, F, 0, 0, a_in);
        linear("gemm_up", L.up, Mp, big_, F, 0, 2, a_in);
      }
    } else if (linear_gu(L.gate, L.up, Mp, big_, 2 * F, a_in, false)) {  // (one token, ARC_GEMV_GU=1: both in one launch, the same rows)
    } else {
      H8Share sh(this);
      std::optional<zrt::LaunchGroup> lg;  // (#135: gate and up, their columns of big_'s rows, dense_group_ok)
      if (dense_group_ok(T, {&L.gate, &L.up})) dense_group(lg);
      linear("gemm_gate", L.gate, Mp, big_, 2 * F, 0, 0, a_in);
      linear("gemm_up", L.up, Mp, big_, 2 * F, F, 0, a_in);
    }
    const int a_dn = act32_for(false);
    // (the down GEMM's rotation reads big_ itself, engine_h8.h h8_takes: not with the output norms, whose product goes
    //  there)
    if (fused && L.down.K == F && !hp.post_norms && h8_swi_ok(L.down, Mp)) {
      H8Src src(this, big_);
      tp_out("gemm_down", L.down, Mp, a_dn);
      return;
    }
    {
      int gelu = hp.geglu ? 1 : 0;
      set_args(k_swiglu_, 0, big_, F, Mp, T, aq_, asc_, absum_, a_dn, fused, gelu);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      if (wide_rows(T)) run_rows_wide("swiglu_quant", k_swiglu_, F, T);
      else run("swiglu_quant", k_swiglu_, 2, gws, lws);
    }
    if (!hp.post_norms) return tp_out("gemm_down", L.down, Mp, a_dn);
    tp_out_to("gemm_down", L.down, Mp, a_dn, big_, false);
    ffn_out(L, T, Mp);
  }
