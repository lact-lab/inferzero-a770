// Qwen layers: Gated DeltaNet, Flash Next QSA, full attention, dense FFN.
// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from: not a
// header of its own. Split out of engine.h unchanged on 2026-10-23 (QUEUE F26.3).

  void gdn_ab_input(Layer& L, int Mp, int act32) {
    if (!L.ab_f32) return gdn_ab(L, Mp, act32);
    // (the f32 strategy's gemv_bf16 at any rows, zero/gemm/strategies/f32.h; f32 rows: fn_ab32)
    gemm::F32In a;
    a.in = hco_, a.ld_in = hp.n_embd, a.K = hp.n_embd, a.w = L.ab_f32, a.wtype = (int)GGML_F32, a.N = 2 * hp.ssm_nv;
    a.C = gb_, a.ldc = a.N, a.T = cur_T_, a.Mp = Mp, a.tiles_from = INT_MAX;
    linear_f32("gemm_ab", a);
  }
  void layer_gdn(Layer& L, int T, int Mp) {
    const int E = hp.n_embd, C = hp.conv_dim(), nv = hp.ssm_nv, nk = hp.ssm_nk, Di = hp.ssm_d_inner;
    float eps = hp.eps;
    const int a_in = act32_for(false);
    // (one token with the stacked weights: one GEMV, the outputs are views of qz_out_)
    cl_mem bigc = big_, zc = z_, gbc = gb_;
    bool conv_done = false;  // (the conv ran in the qkv GEMV's epilogue: no gdn_conv launch below)
    // (ARC_GDN_CONV_EPI=1, Phase 2 item 5: gdn_conv -DCONV_UPD in the epilogue of the one-token GEMV whose first C rows
    //  are the qkv channels, the stacked gemm_qkvz or gemm_qkv, decode.cl -DGDN_CONV; the cases where gdn_conv
    //  -DCONV_UPD runs below (fused gates, not a verification or batched pass), one GPU, the one-pass activations.
    //  plan_gemv decides whether the GEMV's form takes it; run says whether it ran)
    auto qkv_gemv = [&](const char* name, const GpuWeight& w, cl_mem out, int ldc) {
      const bool arm = cur_T_ == 1 && gdn_conv_epi_on() && gdn_fuse_ && !spec_ && batch_.empty() && !tp_on() &&
                       C % 128 == 0;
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
    if (cur_T_ == 1 && L.qz.raw) {
      if (!hp.hc) rmsnorm_quant(x_, 0, L.attn_norm, E, Mp, T, a_in);
      qkv_gemv("gemm_qkvz", L.qz, qz_out_, 0);
      bigc = qz_out_;
      zc = qz_z_;
      if (L.qz_ab) gbc = qz_ab_;
      else gdn_ab_input(L, Mp, a_in);
    } else {
      bool npu = false;
      {
        H8Share sh(this);  // (one rotation of the input for both, engine_h8.h; with ARC_H8_NORM made by the norm)
        if (!hp.hc) rmsnorm_h8(x_, 0, L.attn_norm, E, Mp, T, a_in, L.qkv);
        npu = npu_qkv_start(L, T, Mp);  // (ARC_NPU=1: the NPU's share of attn_qkv, zero/npu/engine_npu.h)
        if (!npu) qkv_gemv("gemm_qkv", L.qkv, big_, C);
        linear("gemm_z", L.z, Mp, z_, Di, 0, false, a_in);
      }
      gdn_ab_input(L, Mp, a_in);
      if (npu) npu_qkv_finish(L, Mp);
    }
    const bool fuse = gdn_fuse_ && !spec_;  // (gates in gdn_recur, the conv history in gdn_conv for one token)
    const int a_out = act32_for(true);
    // (ARC_GDN_NORM_EPI=1, Phase 2 item 3 step 3: gated_norm_quant in gdn_recur's epilogue, -DGNORM_EPI, one generated
    //  token: one launch fewer a DeltaNet layer. Where gated_norm_quant would run as itself, with its options (-DH8F,
    //  -DGATE_SIGMOID): not H8's rows (gated_norm_h8r), not a split model, a batched or verification pass)
    const bool h8out = !hp.hc && h8_out_ok(L.ssm_out, Di, Mp, T);
    const bool norm_epi = gdn_norm_epi_on() && fuse && T == 1 && cur_T_ == 1 && batch_.empty() && !tp_on() && !h8out &&
                          Di == nv * 128 && Di % 256 == 0 && wide_rows(T);  // (row 0 only, as its wide launch)
    bool norm_done = false;
    if (!fuse) {
      int n = T * 2 * nv;
      set_args(k_gdn_gates_, 0, gbc, L.dt_bias, L.ssm_a, nv, n);
      size_t g1 = ((size_t)n + 255) / 256 * 256, l1 = 256;
      run("gdn_gates", k_gdn_gates_, 1, &g1, &l1);
    }
    // (a batched pass: per sequence, on its rows of the buffers and its slot's states)
    auto seq = [&](int r0, int Tq) {
      cl_mem bq = from(bigc, (size_t)r0 * C * 4), cq = from(conv_out_, (size_t)r0 * C * 4),
             gq = from(gbc, (size_t)r0 * 2 * nv * 4), oq = from(o_, (size_t)r0 * Di * 4);
      if (!conv_done) {
        const bool upd1 = fuse && Tq == 1;
        const cl_kernel kc = upd1 ? k_gdn_conv1_ : k_gdn_conv_;
        set_args(kc, 0, bq, L.conv_state, L.conv_w, C, nk, Tq, eps, cq);
        size_t gws[2] = {(size_t)C / 128 * 16, (size_t)(Tq + conv_ct_ - 1) / conv_ct_}, lws[2] = {64, 1};
        tp_conv_lws(C, lws[0]);  // (multi-GPU: a shard's channel groups, zero/mgpu/engine_tp_shard.h)
        run("gdn_conv", kc, 2, gws, lws);
        size_t g1 = ((size_t)C + 255) / 256 * 256, l1 = 256;  // (conv_state_update checks c < C)
        if (spec_) {  // (verification pass: what verify_done() needs to replay the accepted tokens)
          CL_CHECK(clEnqueueCopyBuffer(cl_.queue, L.conv_state, L.conv_pre, 0, 0, (size_t)3 * C * 4, 0, nullptr, nullptr));
          CL_CHECK(clEnqueueCopyBuffer(cl_.queue, bq, L.qkvin, 0, 0, (size_t)Tq * C * 4, 0, nullptr, nullptr));
          CL_CHECK(clEnqueueCopyBuffer(cl_.queue, cq, L.xin, 0, 0, (size_t)Tq * C * 4, 0, nullptr, nullptr));
          CL_CHECK(clEnqueueCopyBuffer(cl_.queue, gq, L.abin, 0, 0, (size_t)Tq * 2 * nv * 4, 0, nullptr, nullptr));
        }
        if (!upd1) {
          cl_kernel ku = T > 8 ? k_conv_upd_c_ : k_conv_upd_;
          set_args(ku, 0, bq, L.conv_state, C, Tq);
          run("conv_state_update", ku, 1, &g1, &l1);
        }
      }
      // (mode 3 without XMX, or its check failed: gdn_recur, not gdn_chunk, which the 125H runs 10-14x slower)
      if (gdn_chunk_on() && !spec_ && Tq >= kGdnChunkMin && (gdn_chunk_mode() != 3 || gdnx_)) {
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
        cl_kernel k = epi ? k_gdn_recur_n_ : fuse ? k_gdn_recur_g_ : k_gdn_recur_;
        set_args(k, 0, cq, C, gq, nk, nv, L.S, Tq, oq, spec_ ? L.S_next : L.S);
        if (fuse) set_args(k, 9, L.dt_bias, L.ssm_a);
        if (epi) {
          int mp = Mp, a32 = a_out;
          set_args(k, 11, zc, L.ssm_norm, eps, mp, aq_, asc_, absum_, a32, gnorm_cnt_);
          norm_done = true;
        }
        size_t g1 = (size_t)nv * 128, l1 = 64;  // (64: -DGNORM_EPI's 4 work-groups a superblock)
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
    if (hp.hc) tp_out_hc("gemm_ssm_out", L.ssm_out, Mp, a_out);  // (Flash Next: the block output, into hco_)
    else tp_out("gemm_ssm_out", L.ssm_out, Mp, a_out);
  }

  // ---- Flash Next QSA. The indexer rows of the pass (one GEMM over the block input), the pooled keys of the blocks it
  // completes, the tail state, the queries; when some row sees more blocks than it may select, its scores and mask.
  // Returns whether the attention must use the masks (else it is dense, as while every block is selected).
  bool qsa_prepare(Layer& L, int T, int Mp, int a_in) {
    if (hp.qsa_off) return false;  // (Flash Next with full attention: dense, see engine_setup.h)
    const int ldx = (1 + hp.qsa_heads) * hp.qsa_dim;
    linear("qsa_ix", L.ix, Mp, qsa_ixo_, ldx, 0, 0, a_in);
    if (spec_) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, qsa_ixo_, L.ixsv, 0, 0, (size_t)T * ldx * 4, 0, nullptr, nullptr));
    return qsa_seq(L, 0, T, pos, rope_shift, use_rpos_);
  }
  // the build options of the QSA kernels for layer L (the QSA 27B: -DQSA_PRE, -DQSA_OWN; see qsa_seq), and the
  // pre-norm weight they read (Flash Next: a stand-in, never read)
  std::string qsa_defs(const Layer& L) const {
    return "-DQR=" + std::to_string(L.qr) + " -DQH=" + std::to_string(hp.qsa_heads) + (L.ix_kp ? " -DQSA_PRE" : "") +
           (hp.qsa_own ? " -DQSA_OWN" : "");
  }
  cl_mem qsa_kp(const Layer& L) const { return L.ix_kp ? L.ix_kp : L.ix_kn; }
  // every QSA layer's tail as after the verification pass's first `rows` rows at position p0: from the tail before the
  // pass (restored by the caller) and the pass's own indexer rows (L.ixsv), the kernel the pass ran. Flash Next's
  // hc_rollback and the QSA 27B's qsa_rollback
  void qsa_tails_from_pass(int p0, int rows) {
    if (hp.qsa_off) return;  // (full attention: no tails kept)
    for (auto& L : layers_) {
      if (!L.qtail) continue;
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
    float eps = hp.eps, ts = std::pow(hp.rope_base, -2.0f / hp.n_rot);
    int p0 = pos0, ld = ldx, nr = hp.n_rot;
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
    const bool tq = !dense && !L.ix_kp && attn_plan().qsl;
    if (!tq) {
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
        size_t gws[2] = {(size_t)(lds + 63) / 64 * 64, (size_t)(R + qrt - 1) / qrt}, lws[2] = {64, 1};
        run("qsa_score", k, 2, gws, lws);
      } else {
        cl_kernel k = kernel("ops", defs, "qsa_score");
        set_args(k, 0, qsa_qx_, L.pk, rr, p0, qsa_sc_, lds);
        size_t gws[2] = {(size_t)(lds + 63) / 64 * 64, (size_t)R}, lws[2] = {64, 1};
        run("qsa_score", k, 2, gws, lws);
      }
      {
        // (up to 8 rows: the seen tiles' list too, for the decode split, where its words a thread fit, QSA_LW)
        qsa_listed_ = T <= 8 && qsa_tl_ && attn_plan().qsl && (qmw + 255) / 256 <= 8 && QR <= 16 && 16 % QR == 0;
        cl_kernel k = kernel("ops", defs + (qsa_listed_ ? " -DQSA_LIST" : ""), "qsa_select");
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
  // attention with the QSA masks: attn_q8 for prompt chunks, attn_decode row by row (key splits as attn_decode_rows)
  void qsa_attention(Layer& L, int T, int pos0) {
    const int nh = hp.n_head, nkv = hp.n_head_kv, hd = hp.head_dim, hpg = nh / nkv, QR = L.qr;
    const std::string q = " -DQSA -DQR=" + std::to_string(QR) + v4r_opt();  // (ARC_KV_V4R: both kernels read V)
    int qmw = qsa_mask_words(ctx);
    if (T > 8) {
      cl_kernel k = attn_q8_kernel([&](int tpw) {
        return "-cl-intel-256-GRF-per-thread -DHPG=" + std::to_string(hpg) + " -DHS=" + std::to_string(attn_hs()) +
               " -DTPW=" + std::to_string(tpw) + sb_opt(256) + q;
      });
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
    //  splits; 0: the earlier key ranges, 32-256 keys a split toward 512 sub-groups)
    const bool qlist = qsa_listed_;
    cl_kernel kd = kernel("ops", "-cl-intel-256-GRF-per-thread -DHD=" + std::to_string(hd) + " -DHPG=" + std::to_string(hpg) +
                                     " -DHS=" + std::to_string(hs) + " -DTPW=1" + sb_opt(hd) + q + (qlist ? " -DQLIST" : ""),
                          "attn_decode");
    int nn = nh, hdd = hd, cp = ctx, w = 0;
    if (qlist && attn_plan().qsl == 2) qsa_list_check(L, T, pos0);
    for (int t = 0; t < T; ++t) {
      const int p = pos0 + t;
      int S = 256;
      while (S > 32 && (p / S + 1) * nkv * nsp_s < 512) S /= 2;
      int kstart = 0, ns = p / S + 1, pp = p, row = t, prow = 0;
      if (qlist) {
        const int tiles = std::min(p / 16 + 1, hp.qsa_topk / std::max(1, L.qr) + 2), gs = nkv * nsp_s;  // (as attn_fa's)
        ns = std::clamp((qsa_dec_sg() + gs - 1) / gs, 1, std::max(1, std::min(512, tiles / 2)));  // (2 tiles a split at least)
      }
      set_args(kd, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cp, nn, pp, apart_, row, w, kstart, S, qsa_mask_, qmw);
      if (qlist) {
        int tls = qsa_tls(ctx);
        set_args(kd, 16, qsa_tl_, tls, ns);
      }
      size_t gws[2] = {(size_t)ns * 16, (size_t)(nkv * nsp)}, lws[2] = {16, (size_t)nsp};
      launch_bytes(attn_bytes(nkv, hd, p + 1, 1, nh, ns), attn_ops(nh, hd, p, 1, hp.qsa_topk));
      v4w_arg(kd, L);
      run("attention", kd, 2, gws, lws);
      set_args(k_attn_comb_, 0, apart_, ns, nn, o_, row, hdd, prow);
      size_t g1 = (size_t)nn * hd, l1 = 64;
      launch_bytes(attn_comb_bytes(hd, nn, ns));
      run("attn_combine", k_attn_comb_, 1, &g1, &l1);
    }
  }

  // Qwen3 dense attention (qwen3 / qwen3vl), in float: q / k RMS norms, NEOX RoPE over the whole 128-dim head, the f32
  // query and the f16 K (kf16_; else f32) / f16 V rows through Gemma 4's attn_prep_g (V as projected, has_v = 2; q scaled by 1/sqrt(d);
  // no int8 copy), then attn_fa_gh for prompt chunks and the split attn_fa_g for up to 8 rows; no output gate.
  void layer_qwen3_attn(Layer& L, int T, int Mp) {
    const int E = hp.n_embd, nh = hp.n_head, nkv = hp.n_head_kv, hd = hp.head_dim, hpg = nh / nkv;
    const int ldq = (nh + 2 * nkv) * hd;
    const int a_in = act32_for(false);
    if (!L.wk.N) {  // (q, k, v stacked: one matmul, see load_attn)
      rmsnorm_quant(x_, 0, L.attn_norm, E, Mp, T, a_in);
      linear("gemm_qkv", L.wq, Mp, big_, ldq, 0, false, a_in);
    } else {
      H8Share sh(this);  // (one rotation of the input for the three, engine_h8.h; with ARC_H8_NORM made by the norm)
      rmsnorm_h8(x_, 0, L.attn_norm, E, Mp, T, a_in, L.wq);
      linear("gemm_q", L.wq, Mp, big_, ldq, 0, false, a_in);
      linear("gemm_k", L.wk, Mp, big_, ldq, nh * hd, false, a_in);
      linear("gemm_v", L.wv, Mp, big_, ldq, (nh + nkv) * hd, false, a_in);
    }
    const std::string kdef = kf16_ ? " -DK_F16" : "";  // (f16 K rows, see kf16_)
    cl_kernel kp = kernel("ops", "-cl-intel-256-GRF-per-thread -DHD=" + std::to_string(hd) + sb_opt(hd) + " -DRT_TABLE" + kdef,
                          "attn_prep_g");
    // rows r0 .. r0 + Tq of the pass at position p0 (a batched pass: per sequence, in its slot)
    auto prep = [&](int r0, int Tq, int p0) {
      float eps = hp.eps, base = hp.rope_base, qscale = 1.0f / std::sqrt((float)hd);
      int pp = p0, hv = 2, uff = 0, cap = ctx, nn = nh, nk = nkv, ld = ldq, TT = Tq, f16 = 3;  // (float rows only)
      const int saved = pos;
      pos = p0;  // (rope_table: the rows of this sequence)
      cl_mem rt = rope_table(1, hd, base, nullptr, Tq);
      pos = saved;
      set_args(kp, 0, from(big_, (size_t)r0 * ldq * 4), ld, nn, nk, hv, L.q_norm, L.k_norm, TT, pp, eps, base, L.q_norm,
               uff, qscale, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cap, rt);
      set_args(kp, 22, f16, from(qf_, (size_t)r0 * nh * hd * 4), L.kc, L.vc);
      size_t gws[2] = {(size_t)(nh + nkv) * 16, (size_t)Tq}, lws[2] = {16, 1};
      run("attn_prep", kp, 2, gws, lws);
    };
    // float attention of rows r0 .. r0 + n at position p0 (as layer_gemma_attn's fa_g, full causal)
    auto fa = [&](int r0, int n, int p0) {
      int cp = ctx, nn = nh, nk = nkv, pp = p0, MM = n, w = 0, nlo = -1, nhi = -1;
      if (n <= 8) {  // (flash-decoding: the keys in splits, then combined)
        const int gq = gq_div(hpg, 4);
        const std::string fd = "-cl-intel-256-GRF-per-thread -DFA_G -DFA_SPLIT -DHD=" + std::to_string(hd) + " -DGQ=" + std::to_string(gq) + kdef;
        cl_kernel k = kernel("ops", fd, "attn_fa_g");
        const int nb = (p0 + n - 1) / 16 + 1;
        int ns = std::min(64, (nb + 7) / 8);
        if (!fa_part_) fa_part_ = buf((size_t)8 * hp.n_head * 64 * (hp.head_dim + 2) * 4);
        set_args(k, 0, from(qf_, (size_t)r0 * nh * hd * 4), L.kc, L.vc, cp, nn, nk, pp, MM, from(o_, (size_t)r0 * nh * hd * 4),
                 w, nlo, nhi, ns, fa_part_);
        size_t gws[3] = {16, (size_t)(nh / gq), (size_t)n * ns}, lws[3] = {16, 1, 1};
        launch_flops(attn_f_bytes(nkv, hd, p0 + n, n, nh), attn_ops(nh, hd, p0, n, 0));
        run("attention", k, 3, gws, lws);
        cl_kernel kc2 = kernel("ops", fd, "attn_fa_gc");
        set_args(kc2, 0, fa_part_, nn, pp, MM, from(o_, (size_t)r0 * nh * hd * 4), w, nlo, nhi);
        size_t g2[3] = {(size_t)hd, (size_t)nh, (size_t)n};
        run("attention", kc2, 3, g2, nullptr);
        return;
      }
      // (attn_fa_gh: each key row read once for the q heads of its kv head; 2 sub-groups of 4 dims per lane, up to 4
      //  query rows per work-group, 2 key blocks per step, as layer_gemma_attn picks them for head 128)
      const int fs = 2, gr = std::clamp(64 / (hpg * (hd / fs / 16)), 1, 4), kb = hpg * gr <= 8 ? 2 : 1;
      cl_kernel k = kernel("ops", "-cl-intel-256-GRF-per-thread -DFA_GH" + kdef + " -DHD=" + std::to_string(hd) + " -DHPG=" +
                                      std::to_string(hpg) + " -DFS=" + std::to_string(fs) + " -DGR=" + std::to_string(gr) +
                                      " -DKB=" + std::to_string(kb), "attn_fa_gh");
      set_args(k, 0, from(qf_, (size_t)r0 * nh * hd * 4), L.kc, L.vc, cp, nn, nk, pp, MM, from(o_, (size_t)r0 * nh * hd * 4),
               w, nlo, nhi);
      size_t gws[3] = {(size_t)16 * fs, (size_t)nkv, (size_t)(n + gr - 1) / gr}, lws[3] = {(size_t)16 * fs, 1, 1};
      launch_flops(attn_f_bytes(nkv, hd, p0 + n, n, nh), attn_ops(nh, hd, p0, n, 0));
      run("attention", k, 3, gws, lws);
    };
    if (!batch_.empty()) {  // a batched pass: each sequence's rows with its slot's caches and position (T <= 8)
      for (const BatchSeq& q : batch_) {
        point_to(q.slot);
        prep(q.row, q.n, q.pos);
        fa(q.row, q.n, q.pos);
      }
      rt_pos_[1] = -1;  // (the table holds the last sequence's rows)
    } else {
      prep(0, T, pos);
      fa(0, T, pos);
    }
    const int a_out = act32_for(true);
    quant_rows(o_, nh * hd, Mp, T, a_out);
    linear("gemm_o", L.wo, Mp, x_, E, 0, 1, a_out);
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
        std::vector<int> z((size_t)8 * hp.n_head, 0);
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
    if (hp.qwen3) return layer_qwen3_attn(L, T, Mp);
    const int E = hp.n_embd, nh = hp.n_head, nkv = hp.n_head_kv, hd = hp.head_dim;
    const int ldq = nh * hd * 2 + 2 * nkv * hd;
    const int a_in = act32_for(false);
    if (!L.wk.N) {  // (q, k, v stacked: float weights, see load_attn)
      if (!hp.hc) rmsnorm_quant(x_, 0, L.attn_norm, E, Mp, T, a_in);
      linear("gemm_qkv", L.wq, Mp, big_, ldq, 0, false, a_in);
    } else {
      H8Share sh(this);  // (one rotation of the input for the three, engine_h8.h; with ARC_H8_NORM made by the norm)
      if (!hp.hc) rmsnorm_h8(x_, 0, L.attn_norm, E, Mp, T, a_in, L.wq);
      linear("gemm_q", L.wq, Mp, big_, ldq, 0, false, a_in);
      linear("gemm_k", L.wk, Mp, big_, ldq, nh * hd * 2, false, a_in);
      linear("gemm_v", L.wv, Mp, big_, ldq, nh * hd * 2 + nkv * hd, false, a_in);
    }
    if (!batch_.empty()) {  // a batched pass: each sequence's rows with its slot's caches and position (T <= 8)
      // (attn_prep computes its own angles here, ARC_ROPE_TAB or not: the table holds one run of positions)
      const cl_mem qi0 = qi_, qsc0 = qsc_, o0 = o_;
      if (L.qr > 0 && !hp.qsa_off) linear("qsa_ix", L.ix, Mp, qsa_ixo_, (1 + hp.qsa_heads) * hp.qsa_dim, 0, 0, a_in);
      for (const BatchSeq& q : batch_) {
        point_to(q.slot);
        float eps = hp.eps, theta_scale = std::pow(hp.rope_base, -2.0f / hp.n_rot), kq_scale = 1.0f / std::sqrt((float)hd);
        int p0 = q.pos, nr = hp.n_rot, cx = ctx, f32a = hp.hc && !opt.attn_int8 ? 1 : 0, rs = q.rs, ur = 0, Tq = q.n;
        struct alignas(16) Int4 { int x, y, z, w; } sect = {hp.rope_sect[0], hp.rope_sect[1], hp.rope_sect[2], hp.rope_sect[3]};
        qi_ = from(qi0, (size_t)q.row * nh * hd);
        qsc_ = from(qsc0, (size_t)q.row * nh * 4);
        o_ = from(o0, (size_t)q.row * nh * hd * 4);
        set_args(k_attn_prep_, 0, from(big_, (size_t)q.row * ldq * 4), ldq, nh, nkv, L.q_norm, L.k_norm, Tq, p0, eps,
                 theta_scale, nr, kq_scale, qrope_, L.kc, L.vc, cx, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, f32a, rs, qsc_, ur, sect);
        size_t gws[2] = {(size_t)(nh + nkv) * 16, (size_t)Tq}, lws[2] = {16, 1};
        v4w_arg(k_attn_prep_, L);
        run("attn_prep", k_attn_prep_, 2, gws, lws);
        const bool sparse = L.qr > 0 && qsa_seq(L, q.row, Tq, q.pos, q.rs, 0);
        if (!opt.attn_int8 && L.qr > 0) qsa_float_attention(L, Tq, q.pos, sparse);
        else if (sparse) qsa_attention(L, Tq, q.pos);  // (Flash Next: its blocks)
        else attn_decode_rows("attention", L, ctx, nkv, nh / nkv, hd, q.pos, Tq, 0);
      }
      qi_ = qi0;
      qsc_ = qsc0;
      o_ = o0;
    } else {
      float eps = hp.eps, theta_scale = std::pow(hp.rope_base, -2.0f / hp.n_rot), kq_scale = 1.0f / std::sqrt((float)hd);
      int p0 = pos, nr = hp.n_rot, cx = ctx, f32a = opt.attn_int8 ? 0 : 1, rs = rope_shift, ur = use_rpos_;
      struct alignas(16) Int4 { int x, y, z, w; } sect = {hp.rope_sect[0], hp.rope_sect[1], hp.rope_sect[2], hp.rope_sect[3]};
      const bool tab = k_attn_prep_t_ && !ur;  // (ARC_ROPE_TAB: the angles' table in rpos's place)
      cl_kernel kp = tab ? k_attn_prep_t_ : k_attn_prep_;
      const cl_mem rp = tab ? qrope_table(p0 + rs, T, theta_scale) : rpos_ ? rpos_ : qsc_;
      set_args(kp, 0, big_, ldq, nh, nkv, L.q_norm, L.k_norm, T, p0, eps, theta_scale, nr, kq_scale, qrope_, L.kc, L.vc,
               cx, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, f32a, rs, rp, ur, sect);
      size_t gws[2] = {(size_t)(nh + nkv) * 16, (size_t)T}, lws[2] = {16, 1};
      v4w_arg(kp, L);
      run("attn_prep", kp, 2, gws, lws);
    }
    const bool qsa = batch_.empty() && L.qr > 0 && qsa_prepare(L, T, Mp, a_in);
    // (the route and its values: the attention plan, zero/gemm/strategies/attn.h; the same order as before: the float
    //  attention, the sparse masks, up to 8 rows, attn_ps past its start, attn_fx where built, attn_q8)
    gemm::AttnRoute ar = batch_.empty() ? attn_route(qsa, T, pos) : gemm::AttnRoute::Dec;
    const gemm::AttnPlan& ap = attn_plan();
    // (attn_ps whose work-group the built kernel cannot take: its keys go off, and the chunk takes the next route)
    cl_kernel kps = ar == gemm::AttnRoute::Ps ? attn_ps_kernel(hd) : nullptr;
    if (ar == gemm::AttnRoute::Ps && !kps) ar = attn_route(qsa, T, pos);
    bool gated = false;  // (the attention gated and quantized its output itself: the plan's fgate)
    if (!batch_.empty()) {
      // (done above, per sequence)
    } else if (ar == gemm::AttnRoute::Fa && L.qr > 0) {
      attn_note(ar, T, qsa ? "float, sparse masks" : "float");
      // (the plan's fgate: only where attn_gate_quant would run below, not the H8 output's attn_gate_h8r, not V4R)
      const bool fg = ap.fa_fgate && v4r_opt().empty() && (hp.hc || !h8_out_ok(L.wo, nh * hd, Mp, T));
      gated = qsa_float_attention(L, T, pos, qsa, Mp, fg ? act32_for(true) : -1);
    } else if (qsa) {
      attn_note(ar, T, "sparse masks");
      qsa_attention(L, T, pos);
    } else if (ar == gemm::AttnRoute::Dec) {
      // flash-decoding, token by token (single tokens and speculative verification): split the keys over many
      // sub-groups, then merge
      attn_note(ar, T, "up to 8 rows");
      attn_decode_rows("attention", L, ctx, nkv, nh / nkv, hd, pos, T, 0);
    } else if (ar == gemm::AttnRoute::Ps) {
      // long prompts: head dims split over sub-groups (attn_ps; one scale per row: bit-identical to attn_q8)
      attn_note(ar, T, "past its start");
      const int lsz = attn_ps_lsz();
      cl_kernel kp = kps;
      int p0 = pos, cx = ctx, nn = nh, TT = T, w = 0;
      set_args(kp, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cx, nn, p0, TT, o_, w);
      size_t gws[2] = {(size_t)(T + ap.ps_tpw - 1) / ap.ps_tpw * lsz, (size_t)nkv}, lws[2] = {(size_t)lsz, 1};
      launch_bytes(attn_bytes(nkv, hd, pos + T, T, nh, 0), attn_ops(nh, hd, pos, T, 0));  // (--prof: every position to the chunk's end)
      run("attention", kp, 2, gws, lws);
    } else if (ar == gemm::AttnRoute::Fx) {
      // (plain causal prompts as flash attention on XMX: zero/xe2/engine_xe2.h)
      attn_note(ar, T, "built and checked");
      int p0 = pos, cx = ctx;
      int win = 0, nlo = -1, nhi = -1;
      set_args(k_attn_fx_, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cx, nh, p0, T, o_, win, nlo, nhi);
      size_t gws[2], lws[2];
      attnfx_grid(T, nkv, gws, lws);
      launch_bytes(attn_bytes(nkv, hd, pos + T, T, nh, 0), attn_ops(nh, hd, pos, T, 0), true);
      run("attention", k_attn_fx_, 2, gws, lws);
    } else if (ar == gemm::AttnRoute::Q8 || ar == gemm::AttnRoute::Q8x) {
      attn_note(ar, T, ar == gemm::AttnRoute::Q8x ? "on XMX, checked" : "DP4a");
      int p0 = pos, cx = ctx;
      int win = 0, nlo = -1, nhi = -1;
      set_args(k_attn_q8_, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cx, nh, p0, T, o_, win, nlo, nhi);
      const int tpw = attn_tpw(), lsz = attn_lsz();
      size_t gws[2] = {(size_t)(T + tpw - 1) / tpw * lsz, (size_t)nkv}, lws[2] = {(size_t)lsz, 1};
      launch_bytes(attn_bytes(nkv, hd, pos + T, T, nh, 0), attn_ops(nh, hd, pos, T, 0), ar == gemm::AttnRoute::Q8x);
      run("attention", k_attn_q8_, 2, gws, lws);
    } else {
      attn_note(ar, T, "float");
      int p0 = pos, cx = ctx;
      set_args(k_attn_, 0, qrope_, L.kc, L.vc, cx, nh, nkv, p0, T, o_);
      size_t gws[3] = {16, (size_t)(nh / ap.fa_gq), (size_t)Mp}, lws[3] = {16, 1, 16};
      launch_flops(attn_f_bytes(nkv, hd, pos + T, T, nh), attn_ops(nh, hd, pos, T, 0));
      run("attention", k_attn_, 3, gws, lws);
    }
    const int a_out = act32_for(true);
    if (!hp.hc && h8_out_ok(L.wo, nh * hd, Mp, T)) {  // (ARC_H8_OUT: the gate rotates its rows for wo, engine_h8.h)
      H8Share sh(this);
      int K = nh * hd;
      cl_kernel k = h8_out_kernel("attn_gate_h8r", K, Mp, L.wo.role, v4r_opt());  // (ARC_KV_V4R: V's rotation undone)
      set_args(k, 0, o_, big_, ldq, K, Mp, T, aq_, asc_, absum_, a_out, h8_aq_, h8_asc_);
      h8_out_run("attn_gate_h8r", k, K, Mp);
      tp_out("gemm_o", L.wo, Mp, a_out);
      return;
    }
    if (!gated) {  // (attn_fa -DFA_FGATE did it: the plan's fgate)
      int K = nh * hd;
      set_args(k_attn_gate_, 0, o_, big_, ldq, K, Mp, T, aq_, asc_, absum_, a_out);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      if (wide_rows(T)) run_rows_wide("attn_gate_quant", k_attn_gate_, K, T);
      else run("attn_gate_quant", k_attn_gate_, 2, gws, lws);
    }
    if (hp.hc) tp_out_hc("gemm_o", L.wo, Mp, a_out);
    else tp_out("gemm_o", L.wo, Mp, a_out);
  }

  void layer_ffn(Layer& L, int T, int Mp) {
    if (npu_ffn(L, T, Mp)) return;  // (ARC_NPU=1: a share of gate / up on the NPU, zero/npu/engine_npu.h)
    const int E = hp.n_embd, F = hp.n_ff;
    const int a_in = act32_for(false);
    // prompt chunks: the up GEMM applies silu(gate) * up in its epilogue (no split-K for K = n_embd <= 8192)
    const int fused = cur_T_ > 8 && E <= 8192 && !q2mm_ && !h8_q2() && L.up.N ? 1 : 0;  // (two passes: no fused epilogue)
    if (!fused) rmsnorm_quant(x_, 0, L.post_norm, E, Mp, T, a_in);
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
      linear("gemm_gate", L.gate, Mp, big_, 2 * F, 0, 0, a_in);
      linear("gemm_up", L.up, Mp, big_, 2 * F, F, 0, a_in);
    }
    const int a_dn = act32_for(false);
    if (fused && L.down.K == F && h8_swi_ok(L.down, Mp)) {  // (the down GEMM's rotation reads big_ itself, engine_h8.h h8_takes)
      H8Src src(this, big_);
      tp_out("gemm_down", L.down, Mp, a_dn);
      return;
    }
    {
      int gelu = 0;
      set_args(k_swiglu_, 0, big_, F, Mp, T, aq_, asc_, absum_, a_dn, fused, gelu);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      if (wide_rows(T)) run_rows_wide("swiglu_quant", k_swiglu_, F, T);
      else run("swiglu_quant", k_swiglu_, 2, gws, lws);
    }
    tp_out("gemm_down", L.down, Mp, a_dn);
  }
