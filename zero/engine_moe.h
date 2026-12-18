// Mixture-of-experts FFN (qwen35moe, Flash Next, Gemma 4 26B): routing, per-tile kernels, moe_rg, decode + GEMM.
// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from: not a
// header of its own. Split out of engine.h unchanged on 2026-10-23 (QUEUE F26.3).

  // Mixture-of-experts FFN (qwen35moe): x += sigmoid(g . h) * shared(h) + sum_k w_k * expert_k(h), h = norm(x), over
  // the top n_expert_used experts of the router softmax (weights renormalized over the selection). The (token,
  // expert) pairs are grouped by expert into slots; tiles of up to `tm` slots of one expert are the GEMM rows.
  void layer_moe(Layer& L, int T, int Mp) {
    zrt::note_layer = L.il;
    zrt::note_T = T;
    const int E = hp.n_embd, F = hp.n_ff_exp, Fs = hp.n_ff_shexp, NR = hp.router_rows(), NU = hp.n_expert_used;
    const int Fp = hp.n_ff_exp_pad;  // (the experts' h rows and down input width: Flash Next 640 padded to 768)
    const bool g4 = hp.gemma;  // (Gemma 4: no shared expert; the router's input norm of its own, scaled experts)
    // (Inkling 2, I1.7 step 4: ink_layer has quantized the MoE input into aq_ / asc_ and computed the f32 router into
    //  ink_rl_ (stride NE); no shared expert; the combine goes into ink_mo_. engine_inkling.h)
    const bool ink = hp.inkling;
    if (ink) {
    } else if (g4) {  // (the router in f32: its input normed into gmoe_, free until the experts' sum)
      {
        float eps = hp.eps;
        int r0 = 0, EE = E, MM = Mp, TT = T, wh = 1, a32 = 1;
        set_args(k_rmsnorm_, 0, x_, r0, L.rnorm, EE, MM, TT, eps, aq_, asc_, absum_, gmoe_, wh, a32);
        size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
        run("rmsnorm_quant", k_rmsnorm_, 2, gws, lws);
      }
      linear_f32("gemm_router", [&] {
        // (prompt chunks: 4 rows x 4 tokens per sub-group, gemv_bf16 -DW_F32; single tokens as before)
        static const bool g4_rt = !getenv("ARC_G4_RTILE") || atoi(getenv("ARC_G4_RTILE")) != 0;
        int K = E, N = NR, ld = NR;  // (all the padded rows: the logit past the experts stays 0, not stale)
        if (g4_rt && T > 8) {
          cl_kernel k = kernel("ops", "-DW_F32 -DRT=4 -DTT=4", "gemv_bf16");
          int nt = T;
          set_args(k, 0, gmoe_, K, L.router_f32, N, nt, rl_, ld);
          size_t gws[2] = {(size_t)16 * ((NR + 3) / 4), (size_t)(T + 3) / 4}, lws[2] = {16, 1};
          run("gemm_router", k, 2, gws, lws);
        } else {
          cl_kernel k = kernel("ops", "", "gemv_f32");
          set_args(k, 0, gmoe_, K, L.router_f32, N, rl_, ld);
          size_t gws[2] = {(size_t)16 * NR, (size_t)T}, lws[2] = {16, 1};
          run("gemm_router", k, 2, gws, lws);
        }
      });
      rmsnorm_quant(x_, 0, L.ffn_norm2, E, Mp, T, 1);
    } else if (L.router_bf16) {  // (Flash Next's precise mode: the router in f32 on the mixer's f32 block input, hco_)
      // (prompt chunks: 4 rows x 4 tokens per sub-group, 4K prompt 744 -> 229 ms; single tokens one row each, enough
      //  sub-groups to keep the reads going: 4 rows gave only 68 of them)
      // (the f32 strategy's gemv_bf16 at any rows, zero/gemm/strategies/f32.h)
      gemm::F32In a;
      a.in = hco_, a.ld_in = E, a.K = E, a.w = L.router_bf16, a.wtype = L.router_w32 ? (int)GGML_F32 : (int)GGML_BF16;
      a.N = NR, a.C = rl_, a.ldc = NR, a.T = T, a.Mp = Mp, a.tiles_from = INT_MAX;
      linear_f32("gemm_router", a);
    } else if (!hp.hc && !hp.ds41) {  // (DeepSeek-V4.1: ds_collapse wrote the input, f32 in hco_ and int8 in aq_)
      rmsnorm_quant(x_, 0, L.post_norm, E, Mp, T, 1);
    }
    // router + shared expert gate/up (prompt chunks fuse silu(gate) * up into the up GEMM); one token: one GEMV
    // over the stacked rows when the layer has them (router logits at rgu_out_[0], gate / up in rgu_gu_)
    // (two passes: no fused epilogue; DeepSeek-V4.1: none either, its SwiGLU is clamped in swiglu_quant)
    const int fused = cur_T_ > 8 && !q2mm_ && !h8_q2() && !hp.ds41 ? 1 : 0;  // (ARC_H8_Q2: two passes, no fused epilogue)
    cl_mem rl = ink ? ink_rl_ : rl_, gu = big_;
    const int ldl = ink ? hp.n_expert : NR;  // (the router rows' stride: Inkling's f32 logits have no gate column)
    if (g4 || ink) {
      // (done above; Inkling: by ink_layer)
    } else if (tp_sh_split_ && Fs == 0) {
      if (!L.router_bf16) linear("gemm_router", L.router, Mp, rl_, NR, 0, 0, true);
    } else if (T == 1 && L.rgu.raw) {
      linear("gemm_router_sh", L.rgu, Mp, rgu_out_, 0, 0, 0, true);
      rl = L.router_bf16 ? rl_ : rgu_out_;
      gu = rgu_gu_;
    } else if (fused) {
      if (!L.router_bf16) linear("gemm_router", L.router, Mp, rl_, NR, 0, 0, true);
      linear("gemm_gate_sh", L.gate_sh, Mp, big_, Fs, 0, 0, true);
      linear("gemm_up_sh", L.up_sh, Mp, big_, Fs, 0, 2, true);
    } else {
      if (!L.router_bf16) linear("gemm_router", L.router, Mp, rl_, NR, 0, 0, true);
      linear("gemm_gate_sh", L.gate_sh, Mp, big_, 2 * Fs, 0, 0, true);
      linear("gemm_up_sh", L.up_sh, Mp, big_, 2 * Fs, Fs, 0, true);
    }
    if (gc_rl_) gc_route_set(rl, T, ldl);  // (tools/gemm_check.cpp: routings of its own, zero/gemm_check.h; null otherwise)
    // (ARC_XPREDICT: the next layer's router on this layer's input, engine_stream.h xpredict_*. The queue is in
    //  order, so the routing read below waits for it wherever it sits before that read: ~25 us a layer on the laptop)
    if (T == 1) xpredict_launch(L, Mp);
    // routing, then the slots grouped by expert and their tiles
    // (the experts' plan, zero/gemm/strategies/expert.h: the routes of gate / up and down, their tiles, rows and
    //  kernels' options, by today's rules (moved from here unchanged, 2026-12-05); the routes below only read it)
    const gemm::Plan ep = plan_experts(L, T);
    const gemm::ExpertParams& ex = ep.ex;
    // (a launch over `ne` of the token's NU experts, the expert cache's split below: fewer than NU take the plain row
    //  forms, ExpertParams::gu_rows_part; the whole layer keeps the plan's)
    gemm::ExpertParams ex_part = ex;
    ex_part.gu_rows = ex.gu_rows_part, ex_part.gu_rl = ex.gu_rl_part, ex_part.dn_rl = ex.dn_rl_part;
    auto ex_for = [&](int ne) -> const gemm::ExpertParams& { return ne < NU || xs_warm_ ? ex_part : ex; };
    const bool q2f = ex.q2f, q2g = ex.q2g;
    const int tm = ex.tm, n = ex.n;
    const std::string defs = "-cl-intel-256-GRF-per-thread -DNE=" + std::to_string(hp.n_expert) +
                             " -DNU=" + std::to_string(NU) + " -DTM=" + std::to_string(tm) +
                             (Fp != F ? " -DFV=" + std::to_string(F) : std::string()) + (g4 ? " -DESCALE" : "") +
                             (hp.ds41 ? " -DROUTE_DS -DRSCALE=" + flt_def(ds_.wscale) : std::string()) +
                             (ink ? ink_route_defs() : std::string());
    if (T == 1 && !q2g) {  // one token: its NU experts are the tiles
      cl_kernel k = kernel("moe", defs, "moe_route1");
      set_args(k, 0, rl, sgate_, mtiles_, stok_, swt_, minv_);
      if (g4) set_args(k, 6, L.escale);
      if (hp.ds41) set_args(k, 6, dsl_[L.il].ebias);
      if (ink) set_args(k, 6, ink_esc_dn(L.il), ink_ebias(L.il));  // (-DESCALE then -DROUTE_SIG's bias)
      size_t g1 = 16, l1 = 16;
      run("moe_route", k, 1, &g1, &l1);
      if (tp_moe()) tp_moe_tiles1();  // (multi-GPU: this GPU's experts' tiles only, zero/mgpu/engine_tp_shard.h)
    } else {
      {
        cl_kernel k = kernel("moe", defs, "moe_route");
        set_args(k, 0, ink ? ink_rl_ : rl_, ldl, T, mids_, mwts_, sgate_, mcount_);
        if (g4) set_args(k, 7, L.escale);
        if (hp.ds41) set_args(k, 7, dsl_[L.il].ebias);
        if (ink) set_args(k, 7, ink_esc_dn(L.il), ink_ebias(L.il));
        size_t gws[2] = {16, (size_t)T}, lws[2] = {16, 1};
        run("moe_route", k, 2, gws, lws);
      }
      if (tp_moe()) tp_moe_mask();  // (multi-GPU: the other GPUs' experts get no slots)
      {
        // (ARC_MOE_RG_TM: moe_rg's XMX form's tiles of 32 / 64 slots too, in the same launch; expert.h moe_rg)
        const bool tm2 = ex.rg_tm != 16;
        cl_kernel k = kernel("moe", defs + (tm2 ? " -DTM2=" + std::to_string(ex.rg_tm) : std::string()), "moe_scan");
        set_args(k, 0, mcount_, moffs_, mcursor_, mtiles_, mtstart_);
        if (tm2) set_args(k, 5, mtiles2_, mtstart2_);
        size_t g1 = hp.n_expert, l1 = hp.n_expert;
        run("moe_scan", k, 1, &g1, &l1);
      }
      if (tp_moe()) {
        tp_moe_scatter(n);
      } else {
        cl_kernel k = kernel("moe", defs, "moe_scatter");
        set_args(k, 0, mids_, mwts_, n, mcursor_, stok_, swt_, minv_);
        size_t g1 = ((size_t)n + 255) / 256 * 256, l1 = 256;
        run("moe_scatter", k, 1, &g1, &l1);
      }
    }
    // (--prof only: each expert's slots in this chunk, from moe_scan's offsets (it clears the counts), for the expert
    //  kernels' bytes and operations (prof_x, expert.h). One read a layer in profiled runs; nothing else reads it.
    //  Not on a split model, whose masked experts' slots the last offset would count)
    prof_cnt_.clear();
    if (profile && !(T == 1 && !q2g) && !tp_moe()) {
      std::vector<int> off(hp.n_expert);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, moffs_, CL_TRUE, 0, off.size() * 4, off.data(), 0, nullptr, nullptr));
      prof_cnt_.resize(hp.n_expert);
      for (int e = 0; e < hp.n_expert; ++e) prof_cnt_[e] = (e + 1 < hp.n_expert ? off[e + 1] : n) - off[e];
    }
    // (ARC_DUMP_ROUTES=file: append the experts every token chose in this layer, for expert-cache studies:
    //  int32 layer, int32 tokens, then tokens x NU int32 expert ids)
    static FILE* routes = getenv("ARC_DUMP_ROUTES") ? fopen(getenv("ARC_DUMP_ROUTES"), "ab") : nullptr;
    if (routes) {
      std::vector<int> ids((size_t)T * NU);
      if (T == 1) {
        std::vector<int> tl(1 + 3 * NU);
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl.size() * 4, tl.data(), 0, nullptr, nullptr));
        for (int k = 0; k < NU; ++k) ids[k] = tl[1 + 3 * k];
      } else {
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mids_, CL_TRUE, 0, ids.size() * 4, ids.data(), 0, nullptr, nullptr));
      }
      const int hdr[2] = {L.il, T};
      fwrite(hdr, 4, 2, routes);
      fwrite(ids.data(), 4, ids.size(), routes);
      fflush(routes);
    }
    // (ARC_CHECK_ROUTES=1, a debug check, 2026-12-04: every layer's routing read back on the host, each expert id
    //  in [0, n_expert) and each weight finite, and before the gate / up kernels each routed expert's cache address
    //  set; a bad one stops the run here with the layer and the token, not as a GPU fault in the expert kernels.
    //  One wait per check; the results unchanged)
    static const bool check_routes = getenv("ARC_CHECK_ROUTES") && atoi(getenv("ARC_CHECK_ROUTES")) != 0;
    std::vector<int> chk_ids;
    if (check_routes && !tp_moe()) {
      std::vector<float> w((size_t)T * NU);
      chk_ids.resize((size_t)T * NU);
      if (T == 1 && !q2g) {
        std::vector<int> tl(1 + 3 * NU);
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl.size() * 4, tl.data(), 0, nullptr, nullptr));
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, swt_, CL_TRUE, 0, w.size() * 4, w.data(), 0, nullptr, nullptr));
        if (tl[0] != NU) throw std::runtime_error("ARC_CHECK_ROUTES: layer " + std::to_string(L.il) + ": " +
                                                  std::to_string(tl[0]) + " tiles, not " + std::to_string(NU));
        for (int k = 0; k < NU; ++k) chk_ids[k] = tl[1 + 3 * k];
      } else {
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mids_, CL_TRUE, 0, chk_ids.size() * 4, chk_ids.data(), 0, nullptr, nullptr));
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mwts_, CL_TRUE, 0, w.size() * 4, w.data(), 0, nullptr, nullptr));
      }
      for (size_t j = 0; j < chk_ids.size(); ++j)
        if (chk_ids[j] < 0 || chk_ids[j] >= hp.n_expert || !std::isfinite(w[j]))
          throw std::runtime_error("ARC_CHECK_ROUTES: layer " + std::to_string(L.il) + ", token " +
                                   std::to_string(j / NU) + " of " + std::to_string(T) + " at position " +
                                   std::to_string(pos) + ": expert id " + std::to_string(chk_ids[j]) + ", weight " +
                                   std::to_string(w[j]));
    }
    if (hp.moe_std && T == 1) {  // (weight bytes read: the token's NU experts, gate + up + down)
      // (multi-GPU: this GPU's share of them on average, its part of the experts)
      const double share = tp_moe() ? (double)(tpe_.second - tpe_.first) / hp.n_expert : 1.0;
      for (int i = 0; i < 3; ++i)
        rd_bytes += (uint64_t)(share * NU * (i == 2 ? E : F) * ((i == 2 ? F : E) / 256) * gguf_sb_bytes(L.ex_type[i]));
    }
    // the per-tile kernels' expert table: the layer's row in host memory, or its copy on the GPU for the missed experts
    // of a split token (ARC_XSPLIT_TAB below)
    cl_mem xtab_l = xc_ ? xc_->xtab[L.il] : nullptr;
    auto quant_h = [&] {
      if (ex.dn_qin) return;  // (one token: moe_down_q quantizes h itself, -DDN_QIN, zero/gemm/strategies/expert.h)
      // (ex.q2dn: the per-16 sums too, msum_, the residual's slots_ x Fp / 16 shorts on, for the down's min term)
      cl_kernel k = kernel("moe", defs + (q2_ && q2mm_ ? " -DQ2M=" + std::to_string(q2m_hq_) + " -DQ2MS=" + std::to_string(q2m_sc_ / 4)
                                             : std::string()) +
                                      (ex.q2dn ? " -DMSUM=" + std::to_string((size_t)slots_ * (Fp / 16)) : std::string()),
                       "moe_quant");
      int FF = Fp;
      set_args(k, 0, mh_, FF, slots_, mhq_, mhsc_);
      if (ex.q2dn) set_args(k, 5, msum_);
      size_t gws[2] = {(size_t)16 * Fp / 256, (size_t)n}, lws[2] = {16, 1};
      run("moe_quant", k, 2, gws, lws);
    };
    // One token whose experts are partly not cached: the cached ones' gate / up and down run while stream_layer reads
    // the others from the SSD, then the others' (the same kernels on per-slot rows: bit-identical). The victims of
    // the reads are never experts of this layer, so the running kernels' experts stay put. Flash Next (22 % cached,
    // 84.5 % hits): 6.6 -> 7.3 tok/s. ARC_XSPLIT=0: all after the reads (the default on Alchemist since 2026-12-10).
    const bool xsplit = xe2_xsplit();  // (its default per GPU kind: zero/xe2/engine_xe2.h, off on Alchemist)
    cl_mem tiles = mtiles_;
    std::vector<int> tl1;
    // (a batched step of 2 Flash Next slots split the same way: the same tok/s, 2026-10-27: not kept)
    // (multi-GPU: off. With experts missing, a split model's logits changed from run to run with it (35B over 2 GPUs,
    //  ARC_TP_SIM, 2 GiB caches: up to 1.1 apart from step 7 on), never without it or with ARC_XVERIFY's syncs; the
    //  cause is not found yet, QUEUE F30)
    // (ARC_XALL=1: with every expert in the cache, XCache::all_in, checked at each token's first MoE layer, a token's
    //  layers neither read their experts' ids nor call ensure(): ~40 host waits a 35B token fewer, the same kernels
    //  reading the same addresses. On by default on every GPU since 2026-12-03 (discrete cards only before):
    //  xe2_xall, zero/xe2/engine_xe2.h; not multi-GPU)
    // (2026-12-12: passes of 2-8 rows too, a verification pass or batched slots: 40 reads a pass on a 35B before.
    //  8 rows is ensure()'s own line between generation and a prompt's chunk, whose prefetch and LRU order need it.
    //  They share xall_prev_il_ with the one-row passes, and that holds: every pass runs its MoE layers in rising
    //  order from the model's first, so its first index is never above the last one seen and all_in() is asked again,
    //  whichever slots or rows it has. Only the MTP block's pass starts higher (il = n_layer), and right after a main
    //  pass it keeps that pass's answer: once every expert is cached, only shrink() takes one out, and it clears
    //  all_in_ok. Nothing later in the layer reads the ids on the host: stream_ids_ is stream_layer's own, and the
    //  split's and ARC_XPREDICT's timers run for one row only)
    const bool xall = xe2_xall();
    // (a pinned layer, the MTP head from a file of its own: every expert resident, its table row fixed, no ensure())
    bool skip_x = xc_ && xc_->pinned(L.il);
    if (!skip_x && xall && xc_ && T <= 8 && !ex.use_gemm && !ex.use_gemm_gu && hp.moe_std && !tp_moe()) {
      // (a token's first MoE layer: the layer index going down, or for Inkling a new forward, since its loop runs
      //  layers 6-17 three times a token; I1.7 step 2)
      if (hp.inkling ? ink_seq_ != ink_seq_xall_ : L.il <= xall_prev_il_) {
        if (xc_->xhost()) xhost_token_start();
        xc_->all_in();
      }
      xall_prev_il_ = L.il;
      ink_seq_xall_ = ink_seq_;
      skip_x = xc_->all_in_ok;
      if (skip_x) xc_->skip_layer(L.il, T * NU);  // (each row's experts: which rows share one is not read)
      if (skip_x && T == 1 && xc_->xhost()) xhost_record(L.il, NU);
    }
    std::vector<std::pair<int, int>> xmiss;  // (ARC_XCPU: the misses (expert, slot) the CPU computes, zero/cpu/engine_xcpu.h)
    bool hits_early = false;  // (the split's hits queued right after the routing read, below)
    gap_on_ = false;  // (set by the split path's read below; not left over from a layer that threw)
    if (skip_x) {
    // (2026-12-10, #123 / #165: the branch also without the split where ARC_XCPU takes the layer: its read, the CPU's
    //  misses and the GPU's experts in one list, one launch for gate / up and one for down, as ARC_XSPLIT=0 runs them.
    //  The split (the hits' kernels first) only with xsplit; XCPU no longer needs it, so a GPU kind can turn the split
    //  off and keep the CPU's experts)
    } else if (xc_ && T == 1 && !ex.use_gemm && hp.moe_std && (xsplit || xcpu_layer_ok(L)) && !q2g &&
               (!tp_moe() || xsplit_tp())) {
      tl1.resize(1 + 3 * (size_t)NU);
      const bool xcpu = xcpu_layer_ok(L);
      const auto tr = hclk::now();
      if (xcpu)  // (with the CPU's inputs, one wait: zero/cpu/engine_xcpu.h)
        xcpu_read_tiles(Mp, tl1, q2f && xcpu_q2());  // (two-pass mode: the residual's too, audit 2026-11-20 A2)
      else {
        const zrt::Why why("MoE routing read");  // (ARC_LAUNCH_STATS: its wait by cause)
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl1.size() * 4, tl1.data(), 0, nullptr, nullptr));
      }
      // (the read waited for the queue: from here the GPU has no kernel queued until this layer's first expert kernel,
      //  gap_end below; the split path's reads and gaps in expert_stats, engine_stream.h)
      gap_t0_ = hclk::now();
      gap_on_ = true;
      split_read_ms_ += std::chrono::duration<double, std::milli>(gap_t0_ - tr).count();
      ++split_reads_;
      xpredict_after_read(L, tl1);  // (ARC_XPREDICT: its stats, and the next layer's prediction for its read-ahead)
      xt_hit_h_.assign(1, 0);
      xt_miss_h_.assign(1, 0);
      if (xcpu) {  // (the background fills of this layer from earlier tokens: cached from here on, xcache.h fill_commit_at)
        const auto tf = std::chrono::steady_clock::now();
        // (a layer at or below the last one: the next token; Inkling: a new forward, I1.7 step 2)
        if (hp.inkling ? ink_seq_ != ink_seq_xcpu_ : L.il <= xcpu_prev_il_) ++xcpu_tok_;
        xcpu_prev_il_ = L.il;
        ink_seq_xcpu_ = ink_seq_;
        xc_->fill_commit_at(L.il, xcpu_tok_);
        xcpu_fill_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf).count();
      }
      for (int t = 0; t < tl1[0] && t < NU; ++t) {
        const int e = tl1[1 + 3 * t];
        const bool hit = xc_->cached(L.il, e);
        // (ARC_XCPU: a miss whose record is in the RAM tier goes to the CPU; one that is not is read and copied as
        //  before, which puts it in the tier for the next time)
        if (xcpu && !hit && (xc_->st.ram_src(L.il, e) || xcpu_gguf_test(L))) {
          xmiss.emplace_back(e, tl1[2 + 3 * t]);
          continue;
        }
        auto& v = hit ? xt_hit_h_ : xt_miss_h_;
        v.insert(v.end(), tl1.begin() + 1 + 3 * t, tl1.begin() + 4 + 3 * t);
        ++v[0];
      }
      if (!xsplit && !xmiss.empty() && xt_hit_h_[0] > 0) {
        // (without the split: every GPU expert in one list, one launch after ensure; the hits first, then the misses,
        //  so ensure sees them in the split's order: the same cache state after it, the same experts on the CPU later)
        std::vector<int> all(xt_hit_h_);
        all.insert(all.end(), xt_miss_h_.begin() + 1, xt_miss_h_.end());
        all[0] += xt_miss_h_[0];
        xt_miss_h_.swap(all);
        xt_hit_h_.assign(1, 0);
      }
      const int nh = xt_hit_h_[0], ng = xt_miss_h_[0];
      // (2026-11-22, #57: the two lists through host memory of their own, copied without a wait. Each blocking write
      //  waited twice (clrt.h's shared bounce buffer), four host waits a split layer: with ARC_XCPU=1 on a B60, ~2 s of
      //  128 tokens. Safe without one: the routing read above has just waited for the queue, so no earlier copy can
      //  still read this memory, and the next write to it comes after the next layer's read. The same lists, the same
      //  results bit for bit; ARC_XLIST_SYNC=1: the blocking writes as before)
      auto write_lists = [&] {
        const size_t nb = (1 + 3 * (size_t)NU) * 4;
        if (!xt_hit_) {
          xt_hit_ = buf(nb);
          xt_miss_ = buf(nb);
        }
        static const bool list_sync = getenv("ARC_XLIST_SYNC") && atoi(getenv("ARC_XLIST_SYNC")) != 0;
        if (list_sync) {
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, xt_hit_, CL_TRUE, 0, xt_hit_h_.size() * 4, xt_hit_h_.data(), 0,
                                        nullptr, nullptr));
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, xt_miss_, CL_TRUE, 0, xt_miss_h_.size() * 4, xt_miss_h_.data(), 0,
                                        nullptr, nullptr));
          return;
        }
        // (host memory the copies read from after this returns: two halves used in turn, so a second write before the
        //  queue has drained (no caller does one today: each comes after the routing read's wait) still leaves the
        //  first copy's bytes alone. zrt::imm() flushes a recorded batch first (ARC_BATCH), so the copies stay in order
        //  with the kernels that read xt_hit_ / xt_miss_. Freed with the engine's host memory, host_ptrs_)
        if (!xt_lists_h_) {
          xt_lists_h_ = (uint8_t*)zrt::host_alloc(4 * nb);
          host_ptrs_.push_back(xt_lists_h_);
        }
        uint8_t* const h = xt_lists_h_ + (xt_lists_half_ ^= 1) * 2 * nb;
        memcpy(h, xt_hit_h_.data(), xt_hit_h_.size() * 4);
        memcpy(h + nb, xt_miss_h_.data(), xt_miss_h_.size() * 4);
        ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xt_hit_->ptr, h, xt_hit_h_.size() * 4, nullptr, 0, nullptr));
        ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xt_miss_->ptr, h + nb, xt_miss_h_.size() * 4, nullptr, 0,
                                               nullptr));
      };
      // (2026-12-10, #123: with ARC_XCPU the hits first also when the CPU takes every miss (ng 0). Before, such a
      //  layer queued its hits only after ensure, the misses' table and the checks: Andr010's B580 had the GPU idle
      //  8.86 ms a token after XCPU's routing reads, 1.93 without. The same kernels on the same rows: bit for bit)
      if (nh > 0 && (ng > 0 || !xmiss.empty())) {
        write_lists();
        gap_end(0);  // (the hits' kernels before the misses' reads, or the CPU's)
        experts("moe_gateup", ep, gemm::Route::ExpertSmall, [&] { mm_expert_small_gu(L, ex_for(nh), T, Mp, xt_hit_, xtab_l); });
        quant_h();
        experts("moe_down", ep, gemm::Route::ExpertSmall, [&] { mm_expert_small_dn(L, ex_for(nh), T, xt_hit_, xtab_l); });
        // (flush any recorded batch so the hits' kernels start executing on the GPU while ensure() reads/copies misses)
        if (XCache::copy_overlap_on()) zrt::flush(zrt::D());
        tiles = xt_miss_;
        hits_early = true;
      } else if (!xmiss.empty() && ng > 0) {  // (the GPU's experts: the copied misses alone, or all of them unsplit)
        write_lists();
        tiles = xt_miss_;
      }
    }
    // (decode + GEMM decodes every expert of a group: the layer's experts all resident first)
    // (ARC_XCPU: the GPU's experts, hits and the misses not in the RAM tier, through ensure; the CPU's are not copied)
    // (none left for the launches below when the hits went first and the CPU takes every miss)
    const bool xgpu = xmiss.empty() || (hits_early ? xt_miss_h_[0] : xt_hit_h_[0] + xt_miss_h_[0]) > 0;
    if (!xmiss.empty()) {
      std::vector<int> ids;
      for (const auto* v : {&xt_hit_h_, &xt_miss_h_})
        for (int t = 0; t < (*v)[0]; ++t) ids.push_back((*v)[1 + 3 * t]);
      if (!ids.empty()) xc_->ensure(L.il, ids.data(), ids.size(), false, false);
    } else if (xc_ && !skip_x) {
      stream_layer(L, T, ex.use_gemm_gu, tl1.empty() ? nullptr : tl1.data());
    }
    // ---- (2026-11-19, issue #56) a split token's missed experts read their table from the GPU. Their entries are
    //      written by the host in ensure() just after the cached experts' kernels read that same row of host memory;
    //      on an A770 the missed experts' kernels then read wrong addresses (the 35B's text corrupted, logits changing
    //      from run to run, ARC_XSPLIT=0 right; skipzx-lab). Here the finished row is copied into a GPU buffer,
    //      which the missed experts' kernels read instead: the same addresses, the same results bit for bit; one
    //      host wait more a split layer. ARC_XSPLIT_TAB=1: this; 2: only that wait (the row in host memory, a test);
    //      0: as before. Default 1 on every GPU since 2026-11-21: first only on Alchemist, but a Panther Lake B390 under
    //      Linux showed the same race (issue #74: Flash Next with a cold cache, KL against f32 0.88 mean / 10.3 max,
    //      10 of 13 top tokens; with 1: 0.0075 / 0.026, 13 of 13, as ARC_XSPLIT=0). Nothing in it is Alchemist's: the
    //      read is the same on every GPU. (Also no longer computed from the first engine's GPU for all of a split)
    if (tiles == xt_miss_ && xt_miss_ && xgpu) {  // (no GPU misses left: no kernel reads the table)
      static const int xs_tab = getenv("ARC_XSPLIT_TAB") ? atoi(getenv("ARC_XSPLIT_TAB")) : 1;
      if (xs_tab == 1) {
        const size_t nb = (size_t)hp.n_expert * 8;
        if (!xt_tab_) xt_tab_ = buf(nb);
        // (design-step-waits step 1, 2026-12-03: the row copied into pinned host staging, a slot per layer, and an
        //  appended copy from it, as write_lists does, instead of the blocking write's two waits. A slot is written
        //  again only at its layer's next split, after that layer's routing read has waited for the queue, so the
        //  copy has run by then; zrt::imm() keeps it in order with the kernels around it. The same bytes: bit for bit.
        //  ARC_XLIST_SYNC=1: the blocking write as before)
        static const bool tab_sync = getenv("ARC_XLIST_SYNC") && atoi(getenv("ARC_XLIST_SYNC")) != 0;
        const uint64_t* row = xc_->xaddr + (size_t)L.il * hp.n_expert;
        if (tab_sync || L.il < 0 || L.il >= xc_->NL) {
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, xt_tab_, CL_TRUE, 0, nb, row, 0, nullptr, nullptr));
        } else {
          if (!xt_tab_h_) {
            xt_tab_h_ = (uint8_t*)zrt::host_alloc((size_t)xc_->NL * nb);
            host_ptrs_.push_back(xt_tab_h_);
          }
          uint8_t* const h = xt_tab_h_ + (size_t)L.il * nb;
          memcpy(h, row, nb);
          zrt::gpu_writes.fetch_add(1, std::memory_order_relaxed);  // (as clEnqueueWriteBuffer counts it)
          const zrt::WhyDefault why_("write");
          try {
            ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xt_tab_->ptr, h, nb, nullptr, 0, nullptr));
          } catch (...) {  // (the queue drained before the error goes on: no copy left reading the slot)
            try { zrt::sync(); } catch (...) {}
            throw;
          }
        }
        xtab_l = xt_tab_;
      } else if (xs_tab == 2) {
        zrt::sync();
      }
    }
    // (ARC_CHECK_ROUTES: each routed expert resident and its table entry its own slot's address; a pinned layer's row
    //  is fixed, and a miss the CPU computes (ARC_XCPU) has no GPU copy)
    if (!chk_ids.empty() && xc_ && L.il >= 0 && L.il < xc_->NL && !xc_->pinned(L.il)) {
      zrt::sync();
      const size_t r0 = (size_t)L.il * hp.n_expert;
      for (size_t j = 0; j < chk_ids.size(); ++j) {
        const int e = chk_ids[j];
        bool cpu = false;
        for (const auto& m : xmiss) cpu = cpu || m.first == e;
        const int s = xc_->where[r0 + e];
        const void* rm = s < 0 && xc_->xhost_hyb() ? xc_->st.ram_src(L.il, e) : nullptr;
        const uint64_t want = s >= 0 ? (uint64_t)xc_->pools[xc_->pool_of[L.il]].addr[s] : (uint64_t)rm;
        if (!cpu && ((s < 0 && !rm) || xc_->xaddr[r0 + e] != want))
          throw std::runtime_error("ARC_CHECK_ROUTES: layer " + std::to_string(L.il) + ", token " +
                                   std::to_string(j / NU) + " at position " + std::to_string(pos) + ": expert " +
                                   std::to_string(e) + (s < 0 && !rm ? " not resident" : " with a stale table entry") +
                                   " before its kernels");
      }
    }
    // (a split layer's first expert kernel: all hits (1), or misses read first, on the GPU or the CPU (2))
    if (gap_on_) gap_end(xt_miss_h_[0] == 0 && xmiss.empty() ? 1 : 2);
    // (the experts the launches below cover: the split's misses or hits alone, else the whole layer)
    const gemm::ExpertParams& exs = ex_for(tiles == xt_miss_ ? xt_miss_h_[0] : tiles == xt_hit_ ? xt_hit_h_[0] : NU);
    // (the experts' gate / up and down through the shared layer, on the plan's routes: zero/gemm/strategies/expert.h)
    experts("moe_gateup", ep, ex.gu, [&] {
      if (ex.gu == gemm::Route::ExpertRg) {
        moe_rg(L, 0, Mp, ex);
      } else if (ex.gu == gemm::Route::ExpertGemm) {
        moe_gemm(L, 0, Mp, ex);
      } else if (ex.gu == gemm::Route::ExpertSmall) {
        if (xgpu) mm_expert_small_gu(L, exs, T, Mp, tiles, xtab_l);  // (ARC_XCPU: none when the CPU takes all of the layer's experts)
      } else {
        mm_expert_tile_gu(L, ex, Mp, defs);
      }
    });
    if (xgpu) quant_h();
    // shared expert down: its quantized input replaces the FFN input in aq_ (the expert GEMM above has read it)
    if (!g4 && !ink && Fs > 0) {  // (Inkling: no shared expert; empty shared-expert shards skip the whole path)
      int a32 = 1, gelu = 0;
      set_args(k_swiglu_, 0, gu, Fs, Mp, T, aq_, asc_, absum_, a32, fused, gelu);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      if (wide_rows(T)) run_rows_wide("swiglu_quant", k_swiglu_, Fs, T);
      else run("swiglu_quant", k_swiglu_, 2, gws, lws);
      linear("gemm_down_sh", L.down_sh, Mp, msh_, E, 0, 0, true);
    }
    experts("moe_down", ep, ex.dn, [&] {
      if (ex.dn == gemm::Route::ExpertRg) {
        moe_rg(L, 2, Mp, ex);
      } else if (ex.dn == gemm::Route::ExpertGemm) {
        moe_gemm(L, 2, Mp, ex);
      } else if (ex.dn == gemm::Route::ExpertSmall) {
        if (xgpu) mm_expert_small_dn(L, exs, T, tiles, xtab_l);
      } else {
        mm_expert_tile_dn(L, ex, defs);
      }
    });
    // (ARC_XCPU_Q2=0: one pass on the CPU; the CPU's slots copied into my_ ahead of moe_combine)
    if (!xmiss.empty()) experts("moe_cpu", gemm::Route::ExpertCpu, [&] { xcpu_run(L, xmiss, Mp, q2f && xcpu_q2()); });
    if (tp_moe()) {
      tp_moe_combine(T);  // (this GPU's experts + the shared expert on GPU 0, summed over the GPUs)
    } else if (ink && ink_defer_combine_) {
      // (Inkling, one token, I2 step 1: ink_layer sums my_ with its FFN conv and residual in one launch, ink_moe_out)
    } else {
      cl_kernel k = kernel("moe", defs, "moe_combine");
      // (Flash Next, DeepSeek-V4.1: the block output alone, combined into the streams after)
      // (the output read as zero by the kernel itself (z), not zeroed by a launch before it: a launch less a MoE layer,
      //  bit for bit (2026-12-03; a zero_k each layer before, design-step-waits.md step 1). Gemma 4 waits for its
      //  rebuild on the shared layer)
      const int z = ink ? 3 : (hp.hc || hp.ds41) ? 1 : 0;
      if (g4) fill(gmoe_, (size_t)T * E * 4);    // (Gemma 4: the experts' sum alone; msh_ stays zero)
      // (Inkling: the experts' sum alone into ink_mo_; it is also the shared expert's input, read as 0 (z bit 2) times
      //  the zero gate, so no stale buffer enters the sum)
      set_args(k, 0, ink ? ink_mo_ : g4 ? gmoe_ : hp.hc || hp.ds41 ? hco_ : x_, ink ? ink_mo_ : msh_, sgate_, my_, minv_, E, z);
      size_t gws[2] = {((size_t)E + 255) / 256 * 256, (size_t)T}, lws[2] = {256, 1};  // (moe_combine checks c < N)
      run("moe_combine", k, 2, gws, lws);
    }
    if (!xmiss.empty()) {  // (the CPU's experts into the cache in the background, for the next tokens)
      const auto tf = std::chrono::steady_clock::now();
      std::vector<int> ids;
      for (auto& m : xmiss) ids.push_back(m.first);
      xc_->fill(L.il, ids.data(), ids.size(), xcpu_tok_);
      xcpu_fill_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf).count();
    }
    // (debug, ARC_DBG_MOE=layer: that layer's shared-expert output, its gate and the FFN output of the last row)
    static const int dbg_moe = getenv("ARC_DBG_MOE") ? atoi(getenv("ARC_DBG_MOE")) : -1;
    if (L.il == dbg_moe && hp.hc && T > 1) {
      std::vector<float> a(E), b(E), g(1);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, msh_, CL_TRUE, (size_t)(T - 1) * E * 4, E * 4, a.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, sgate_, CL_TRUE, (size_t)(T - 1) * 4, 4, g.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, hco_, CL_TRUE, (size_t)(T - 1) * E * 4, E * 4, b.data(), 0, nullptr, nullptr));
      FILE* f = fopen("moe_dbg_gpu.bin", "wb");
      fwrite(a.data(), 4, E, f); fwrite(g.data(), 4, 1, f); fwrite(b.data(), 4, E, f);
      fclose(f);
    }
  }

  // ARC_XSPLIT_TP=1 (2026-11-19, a test): the split above on a split model too. It was turned off there for logits that
  // changed from run to run (QUEUE F30), much like issue #56's on an A770, whose cause was the missed experts reading
  // their table row in host memory just after the hits' kernels read it (ARC_XSPLIT_TAB); this tests whether the
  // table's GPU copy settles F30 as well, before the split comes back for split models
  static bool xsplit_tp() {
    static const bool on = getenv("ARC_XSPLIT_TP") && atoi(getenv("ARC_XSPLIT_TP")) != 0;
    return on;
  }
