// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from (the
// class is the same text), not a header of its own: the kernels the forward passes use (build_kernels) and the Qwen weights (load_weights).

  // the kernel folder this process reads, as an absolute path, once a process; a warning when the program's own
  // zero\kernels (bin\..\zero\kernels, as in the packages and the build) is another folder: a runz built in one
  // checkout but started from another runs the other checkout's kernels (2026-12-07)
  static void note_kernel_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    try {
      std::error_code ec;
      const fs::path abs = fs::weakly_canonical(fs::absolute(fs::path(dir)), ec);
      LOG_INF("inferzero: kernels from %s\n", abs.string().c_str());
      fs::path exe;
#ifdef _WIN32
      std::vector<wchar_t> b(32768);
      const DWORD n = GetModuleFileNameW(nullptr, b.data(), (DWORD)b.size());
      if (n > 0 && n < b.size()) exe = fs::path(std::wstring(b.data(), n));
#else
      exe = fs::read_symlink("/proc/self/exe", ec);
#endif
      if (exe.empty()) return;
      for (const fs::path& own : {exe.parent_path().parent_path() / "zero" / "kernels", exe.parent_path() / "zero" / "kernels"}) {
        if (!fs::is_directory(own, ec)) continue;
        if (!fs::equivalent(own, abs, ec))
          LOG_WRN("inferzero: these kernels are not the ones next to this program (%s): the program and its kernels may "
                  "come from different checkouts\n", own.string().c_str());
        return;
      }
    } catch (const std::exception&) {  // (a path the narrow string cannot hold: no line)
    }
  }

  void build_kernels() {
    const std::string dir = opt.kernel_dir;
    {
      static std::once_flag once;
      std::call_once(once, [&] { note_kernel_dir(dir); });
    }
    gemm_src_ = read_file(dir + "/gemm.cl");
    ops_.load(dir, KernelParts::kOps);
    dec_.load(dir, KernelParts::kDecode);
    if (hp.moe) moe_src_ = read_file(dir + "/moe.cl");
    if (bare_) {  // (no language model: the others are built as they are used)
      if (gemm_src_.empty() || ops_.all().empty() || dec_.all().empty())
        throw std::runtime_error("kernel files not found in " + dir);
      const auto tabs = build_iq_tables();
      if (!tabs_) tabs_ = buf(tabs.size() * 4, tabs.data());
      return;
    }
    auto p = [&](const char* n) { return kernel("ops", "", n); };
    // (h8f_defs_: H8's float copy of the activations, zero/engine_h8.h; empty otherwise)
    // (Xe-LPG with the float copy: 256 registers. ocloc 26.40 mtl spills its -DH8F form, one register written to
    //  scratch and read back (2 scratch messages; 0 without H8F, 0 with 256 registers); the same arithmetic, 2026-11-26)
    const bool rq256 = !h8f_defs_.empty() && zrt::integrated() && zrt::xe_lpg() && !cl_.xmx;
    if (outch_ < 0) outch_find();  // (ARC_OUTCH=1, zero/engine_outch.h)
    const std::string oc = outch_ < 0 ? std::string() : " -DOUTCH=" + std::to_string(outch_);
    k_rmsnorm_ = kernel("ops", (rq256 ? std::string("-cl-intel-256-GRF-per-thread ") : std::string()) + h8f_defs_ + oc,
                        "rmsnorm_quant");
    if (hp.inkling) {  // (Inkling 2: its own kernels, built as used, zero/engine_inkling.h; quant_rows' k_swiglu_)
      k_swiglu_ = kernel("ops", h8f_defs_, "swiglu_quant");
      auto tabs = build_iq_tables();
      if (!tabs_) tabs_ = buf(tabs.size() * 4, tabs.data());
      return;
    }
    if (hp.ds41) {  // (DeepSeek-V4.1: its shared expert's SwiGLU clamped; none of the Qwen attention / DeltaNet kernels)
      k_swiglu_ = kernel("ops", h8f_defs_ + ds_swi_defs(), "swiglu_quant");
      auto tabs = build_iq_tables();
      if (!tabs_) tabs_ = buf(tabs.size() * 4, tabs.data());  // (once: a second build_kernels, H8 off, reuses it)
      return;
    }
    k_swiglu_ = kernel("ops", h8f_defs_, "swiglu_quant");
    if (getenv("ARC_CT")) conv_ct_ = std::max(1, atoi(getenv("ARC_CT")));
    {
      const char* g = getenv("ARC_CONV_GRF");
      const bool big = g != nullptr && std::string(g) == "256";
      // (the DeltaNet's shape where it is not Qwen's, ops.cl GDN_STEPS: one place for all its kernels)
      if (hp.gdn_steps > 1)
        gdn_defs_ = " -DGDN_STEPS=" + std::to_string(hp.gdn_steps) + " -DGDN_VD=" + std::to_string(hp.gdn_vd()) +
                    (hp.gdn_decay_min < 0.0f ? " -DGDN_DMIN=" + flt_def(hp.gdn_decay_min) : std::string());
      const std::string co = (big ? std::string("-cl-intel-256-GRF-per-thread ") : std::string()) + "-DCT=" +
                             std::to_string(conv_ct_) + gdn_defs_;
      k_gdn_conv_ = kernel("ops", co, "gdn_conv");
      k_gdn_conv1_ = kernel("ops", co + " -DCONV_UPD", "gdn_conv");
    }
    k_conv_upd_ = p("conv_state_update");
    const std::string gn = hp.hc ? "-DGATE_SIGMOID"
                                 : h8f_defs_ + gdn_defs_ + (hp.gdn_gate_first ? " -DGNORM_GATE_FIRST" : "");
    k_gnorm_ = kernel("ops", gn, "gated_norm_quant");
    // (a prompt chunk's own, over 8 rows, chunk_grf: the same two kernels where it asks for no other register file)
    k_conv_upd_c_ = kernel("ops", chunk_grf(9), "conv_state_update");
    k_gnorm_c_ = kernel("ops", chunk_grf(9) + gn, "gated_norm_quant");
    // (ARC_MT_STACK / ARC_GDN_SPEC_FUSE, both bit for bit, on by default on Alchemist (the kind's entry) and opt-in
    //  elsewhere: said once on a real load, with where it came from)
    static std::atomic<bool> mt_stack_said{false};
    if (!opt.dry && mt_stack_default() && !mt_stack_said.exchange(true))
      LOG_INF("inferzero: ARC_MT_STACK=1: 2-8 row stacked projections fused in one gemv_mt launch\n");
    static std::atomic<bool> gdn_spec_said{false};
    if (!opt.dry && gdn_spec_fuse_on() && !gdn_spec_said.exchange(true))
      LOG_INF("inferzero: %s: verification GDN gates fused, conv history saved in update\n",
              getenv("ARC_GDN_SPEC_FUSE") ? "ARC_GDN_SPEC_FUSE=1"
                                          : "ARC_GDN_SPEC_FUSE on by default on this GPU kind (=0: off)");
    // (ARC_KV_V4R: V stored rotated in 4 bits by attn_prep, rotated back by the gate; every V reader built with it too:
    //  att below, attn_ps_kernel, attn_decode_rows, qsa_attention, attnfx_defs, the H8 gate in layer_attn)
    if (kv_v4r()) {
      static std::atomic<bool> said{false};
      if (!said.exchange(true))
        zlog::eprintf("inferzero: ARC_KV_V4R: the KV cache's V rotated per head and stored in 4 bits (%zu bytes a position "
                      "and kv head instead of %zu)\n", kv_pos_bytes(), 2 * (size_t)hp.head_dim + 8);
    }
    if (!opt.dry && kv8_fast_env() == 1) {
      static std::atomic<bool> kv8f_said{false};
      if (!kv8f_said.exchange(true)) {
        if (kv8_fast_on())
          LOG_INF("inferzero: ARC_KV8_FAST=1: QSA decode KV8 f16 ring in 32-key coalesced splits\n");
        else
          LOG_INF("inferzero: ARC_KV8_FAST=1 left out (%s)\n",
                  hp.n_qsa == 0 || hp.qsa_off ? "no sparse QSA attention"
                  : !kv8_precise_on()         ? "KV8 balanced cache is off"
                                              : "multiple conversation slots disable the KV8 f16 ring");
      }
    }
    // (the attention plan's sized prep, zero/gemm/attn_plan.h AttnPrep::Sized: attn_prep at the model's head size,
    //  -DPREP_HD, with its rotary form, -DROPE_NORM, and -DPREP_RING where layers keep K / V in a ring; Muse
    //  Glimmer's. Its routes keep int8 K / V: the float attention (attn_fa) is for 256-dim heads without a window)
    const bool sized = attn_plan().prep == gemm::AttnPrep::Sized;
    if (sized && !opt.attn_int8)
      throw std::runtime_error("the float attention is for 256-dim heads without a window; this model's attention is "
                               "int8 only");
    const bool ring = std::any_of(hp.attn_layers.begin(), hp.attn_layers.end(),
                                  [](const gemm::AttnLayer& a) { return a.ring; });
    if (ring && kv_v4r())  // (attn_prep: V4R's window copy follows the position, not a ring)
      throw std::runtime_error("ARC_KV_V4R: not built for a model whose layers keep K / V in a ring");
    // (a gate of its own, -DGATE_SEP: q's rows without it, and attn_gate_quant reads it after k and v)
    const std::string gate_sep = sized && hp.attn_gate_sep ? " -DGATE_SEP" : "";
    const std::string prep_defs = sized ? " -DPREP_HD=" + std::to_string(hp.head_dim) +
                                              (hp.rope_norm ? " -DROPE_NORM" : "") + (ring ? " -DPREP_RING" : "") +
                                              (hp.attn_plain ? " -DPREP_PLAIN" : "") +
                                              gate_sep
                                        : hp.attn_plain ? " -DPREP_PLAIN" : "";
    k_attn_prep_ = kernel("ops", sb_opt(256) + kv8_ring_opt() + v4r_opt() + prep_defs, "attn_prep");
    // (ARC_ROPE_TAB=1 / 0, else the kind's, gemm::GpuDefaults::rope_tab: the rotary angles from one table a pass,
    //  qrope_table, in place of every layer's own cos / sin / pow; bit-identical. Not for a batched pass's rows or an
    //  image's, which have their own positions. Only where n_rot is a multiple of 32 up to 256: attn_prep -DROPE_TAB
    //  reads a lane's 16 pairs as one run of the table's row, which must not wrap past n_rot / 2 as the old path's e
    //  % half_rot does; a file with another rope.dimension_count keeps the old path. Every Qwen file known has 64)
    static const int rope_env = getenv("ARC_ROPE_TAB") ? (atoi(getenv("ARC_ROPE_TAB")) != 0 ? 1 : 0) : -1;
    const bool rope_tab = rope_env >= 0 ? rope_env == 1 : gemm_defaults().rope_tab;
    if (rope_tab && !sized && hp.n_rot % 32 == 0 && hp.n_rot > 0 && hp.n_rot <= 256) {
      k_attn_prep_t_ = kernel("ops", sb_opt(256) + kv8_ring_opt() + v4r_opt() + " -DROPE_TAB", "attn_prep");
      k_rope_tab_q_ = p("rope_table_q");
      qrope_tab_ = buf((size_t)max_chunk * hp.n_rot * 4);  // (n_rot 64: 256 bytes a row, 2 MB at a chunk of 8,192)
    }
    // (the sized prep's heads: the gate read at their size, -DGATE_HD)
    k_attn_gate_ = kernel("ops", h8f_defs_ + v4r_opt() + (hp.attn_plain ? " -DNO_GATE" : "") +
                                     (sized ? " -DGATE_HD=" + std::to_string(hp.head_dim) : "") +
                                     gate_sep, "attn_gate_quant");
    k_gdn_gates_ = kernel("ops", gdn_defs_, "gdn_gates");
    const std::string big = "-cl-intel-256-GRF-per-thread -DGQ=" + std::to_string(gq());
    k_attn_ = kernel("ops", "-cl-intel-256-GRF-per-thread -DGQ=" + std::to_string(fa_gq()) + fa_vb_def() + fa_u1_def() + attn_fa_defs(), "attn_fa");
    // (ARC_GDN_PF=2..8, opt-in: gdn_recur keeps that many tokens' operands in flight, bit-identical; kernels/ops.cl)
    const int gdn_pf = getenv("ARC_GDN_PF") ? std::clamp(atoi(getenv("ARC_GDN_PF")), 1, 8) : 1;
    // (ARC_GDN_L1PF=D: token t+D's operands prefetched into L1, bit-identical; 2 by default on discrete cards, off on
    //  iGPUs: zero/xe2/engine_xe2.h xe2_gdn_l1pf; only where the driver has cl_intel_subgroup_buffer_prefetch)
    const int gdn_l1 = xe2_gdn_l1pf();
    // (ARC_GDN_FUSE2=1, opt-in: token t's second pass and t + 1's first in one sweep, bit-identical; not with ARC_GDN_PF)
    static const bool gdn_f2 = getenv("ARC_GDN_FUSE2") && atoi(getenv("ARC_GDN_FUSE2")) != 0;
    // (those three are forms of the one-update loop)
    const std::string gpf = hp.gdn_steps > 1 ? gdn_defs_ :
                            (gdn_pf > 1 ? " -DGDN_PF=" + std::to_string(gdn_pf) : std::string()) +
                            (gdn_l1 > 1 ? " -DGDN_L1PF=" + std::to_string(gdn_l1) : std::string()) +
                            (gdn_f2 && gdn_pf <= 1 ? " -DGDN_FUSE2" : "");
    gdn_recur_defs_ = big + gpf;  // (ARC_GDN_NORM_EPI's form adds to these, engine_qwen.h)
    k_gdn_recur_ = kernel("ops", big + gpf, "gdn_recur");
    k_gdn_recur_g_ = kernel("ops", big + gpf + " -DFUSE_GATES", "gdn_recur");
    auto att = [&](int tpw) { return attn_q8_opts(tpw); };
    // (a hand-set tpw past the driver's limit for the built kernel goes back to the default here: zero/gemm/strategies/attn.h)
    k_attn_q8_ = attn_q8_kernel(att);
    attn_built_hpg_ = hp.n_head / hp.n_head_kv;
    attn_q8_defs_ = att(attn_tpw());  // (attnx_init builds the XMX form with the same options: zero/xe2/engine_xe2.h)
    k_attn_comb_ = kernel("ops", "", "attn_combine");
    k_mtp_concat_ = kernel("ops", "", "mtp_concat");
    auto tabs = build_iq_tables();
    // (once: build_kernels runs again when H8 turns off after its checks (engine.h), and a second buffer leaked the
    //  first until the engine ended; the tables are the same; self audit 2026-11-19)
    if (!tabs_) tabs_ = buf(tabs.size() * 4, tabs.data());
  }

  // (ARC_DUMP_BUFS=MB, logging only, 2026-12-02: each buffer of at least MB megabytes on stderr with its number, size
  //  and the line that made it (a lambda's line for the buffers made through one: alloc_inkling's f, in its order), for
  //  the memory plan's per-chunk lists: two runs at different --chunk give each buffer's bytes a chunk token)
  cl_mem buf(size_t bytes, const void* host = nullptr, const std::source_location at = std::source_location::current()) {
    static const double dump_mb = getenv("ARC_DUMP_BUFS") ? atof(getenv("ARC_DUMP_BUFS")) : -1.0;
    static int dump_n = 0;
    if (dump_mb >= 0 && bytes >= dump_mb * 1048576.0) {
      const char* f = at.file_name();
      for (const char* p = f; *p; ++p) if (*p == '/' || *p == '\\') f = p + 1;
      zlog::eprintf("buf #%d %.3f MB %s:%u\n", dump_n++, bytes / 1048576.0, f, (unsigned)at.line());
    }
    gpu_bytes += bytes;
    if (opt.dry) return nullptr;
    try {
      mems_.push_back(cl_.buffer(CL_MEM_READ_WRITE, bytes, host));
    } catch (...) {  // (no memory, zrt::oom_throws: not counted)
      gpu_bytes -= bytes;
      throw;
    }
    if (mems_.back()) mems_.back()->site_file = at.file_name(), mems_.back()->site_line = (unsigned)at.line();
    return mems_.back();
  }
  // releases a buffer of buf() before the engine ends (an encoder growing its buffers; its from() views go with it)
  void free_buf(cl_mem& m) {
    if (!m) return;
    // (its views made by from() go with it: a later buffer at the same address must not find them)
    for (auto v = views_.begin(); v != views_.end();) {
      if (v->first.first != m) { ++v; continue; }
      auto vi = std::find(mems_.begin(), mems_.end(), v->second);
      if (vi != mems_.end()) mems_.erase(vi);
      clReleaseMemObject(v->second);
      v = views_.erase(v);
    }
    // (and the CPU's copy of a matrix in host memory, zero/cpu/engine_hostcpu.h: a later buffer at the same address
    //  took it for its own before 2026-12-03, gemm_check's cases freeing and making weights one after another)
    host_mat_.erase(m);
    host_raw_.erase(m);
    auto it = std::find(mems_.begin(), mems_.end(), m);
    if (it != mems_.end()) mems_.erase(it);
    gpu_bytes -= std::min<size_t>(gpu_bytes, m->size);
    clReleaseMemObject(m);
    m = nullptr;
  }
  // Raw GGUF rows uploaded with each superblock zero-padded to a multiple of 8 bytes (zero/kernels/decode.cl BBP),
  // written in parallel straight into a host-visible buffer (zero-copy on an integrated GPU).
  // Zero bytes after the last superblock: gemv reads two superblocks per step (rounded up to 64-byte block reads),
  // so with an odd superblock count its last row reads up to one superblock + 63 bytes past the data (lanes whose
  // block is past the row contribute 0 x those bytes, which must be finite: zeros). 1024 covers every type.
  static constexpr size_t kRawSlack = 1024;
  // ARC_IQ3S_TILE=1 (2026-11-17, opt-in): a dense IQ3_S matrix's rows in pairs of superblocks repacked as planes (each
  // pair's 224 bytes: qs, signs, qh, scales + d; zero/kernels/decode.cl decode32's IQ3T branch), which the one-token
  // GEMV reads straight into registers (bench\gemv_iq3p.ps1: the laptop's 27B IQ3_S matrices 66-68 -> 70-77 GB/s).
  // The same bytes, so the same results. Only where every row has an even number of superblocks (tile_ok: K a
  // multiple of 512), so a pair never crosses a row; never the experts, whose kernels keep the plain layout.
  static bool iq3t_env() {
    static const bool on = getenv("ARC_IQ3S_TILE") && atoi(getenv("ARC_IQ3S_TILE")) != 0;
    return on;
  }
  // (one pair of padded IQ3_S superblocks, in place: superblock h's 32-block b is lane L = 8 h + b)
  static void iq3s_tile_pair(uint8_t* pr) {
    uint8_t in[224], o[224] = {};
    memcpy(in, pr, 224);
    for (int L = 0; L < 16; ++L) {
      const uint8_t* p = in + (L / 8) * 112;
      const int ib = L % 8;
      memcpy(o + 4 * L, p + 8 * ib, 4);
      memcpy(o + 64 + 4 * L, p + 8 * ib + 4, 4);
      memcpy(o + 128 + 4 * L, p + 72 + 4 * ib, 4);
      o[192 + L] = p[64 + ib];
    }
    for (int h = 0; h < 2; ++h) {
      memcpy(o + 208 + 4 * h, in + h * 112 + 104, 4);
      memcpy(o + 216 + 2 * h, in + h * 112 + 108, 2);
    }
    memcpy(pr, o, 224);
  }
  // (the last upload_padded put its rows in host memory, plan_tight: each caller copies it into its GpuWeight::host,
  //  so every matrix in host memory, stacks and heads included, gets matmul1's split; #99, the Researcher's review:
  //  the DeltaNet qkv + z stack qz, the first matrix of layer 0, never set it before)
  bool up_host_ = false;
  // (the matrix upload_padded is about to store, for the name of one gemm_check's load leaves out (opt.no_weights):
  //  set by load_w and the other loaders that know it, taken and cleared by upload_padded)
  std::string up_name_;
  // Rows the CPU makes for an upload (requantized, stacked, padded). A load on paper (opt.dry: --ctx auto, the model
  // list) needs only their number of bytes, and converted whole models for it, several times a model (issue #217):
  // there `make` does not run and data() is null, which upload_padded, make_weight and buf do not read.
  struct HostRows {
    std::vector<uint8_t> v;
    size_t n = 0;
    const uint8_t* data() const { return v.empty() ? nullptr : v.data(); }
    size_t size() const { return n; }
  };
  template <class F> HostRows host_rows(size_t bytes, F make) const {
    HostRows h;
    if (!opt.dry) h.v = make();
    h.n = opt.dry ? bytes : h.v.size();
    return h;
  }
  // (opt.no_weights' matrices left out only while the model's own load_weights runs: gemm_check's matrices of its own
  //  are made with make_weight later and uploaded as any; Engine::init sets and clears it)
  bool leave_out_ = false;
  cl_mem upload_padded(uint32_t type, const uint8_t* data, size_t nbytes, bool tile_ok = false, bool* tiled = nullptr) {
    const size_t bb = gguf_sb_bytes(type), bp = raw_padded_sb_bytes(type), nsb = nbytes / bb;
    const bool tile = tile_ok && type == GGML_IQ3_S && bp == 112 && nsb % 2 == 0 && iq3t_env();
    if (tiled) *tiled = tile;
    const size_t total = nsb * bp + kRawSlack;
    std::string name;
    name.swap(up_name_);
    if (leave_out_) {  // (gemm_check's load of the model: not uploaded, not in host memory; its uses stop with its name)
      up_host_ = false;
      left_out_bytes += total;
      return zrt::absent_buffer(total, name);
    }
    // (in host memory while plan_tight's share of the weights lasts: the first matrices loaded; the same bytes and
    //  kernels, so the logits are bit-identical)
    const bool host = host_left_ >= total;
    if (host) {
      host_left_ -= total;
      host_bytes_ += total;
    }
    up_host_ = host;  // (read by every caller that fills a GpuWeight: its host flag, matmul1's split for #99)
    if (opt.dry) {
      if (!host) gpu_bytes += total;
      return nullptr;
    }
    loadp::add((double)nbytes);
    cl_int err;
    cl_mem m;
    uint8_t* dst;
    if (host) {
      void* p = zrt::host_alloc(total);
      host_ptrs_.push_back(p);
      m = zrt::wrap(p, total);
      mems_.push_back(m);
      dst = (uint8_t*)p;
    } else {
      m = clCreateBuffer(cl_.ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, total, nullptr, &err);
      CL_CHECK(err);
      mems_.push_back(m);
      gpu_bytes += total;
      dst = (uint8_t*)clEnqueueMapBuffer(cl_.queue, m, CL_TRUE, CL_MAP_WRITE, 0, total, 0, nullptr, nullptr, &err);
      CL_CHECK(err);
    }
    const int64_t chunks = (int64_t)((nsb + 4095) / 4096);
#pragma omp parallel for schedule(static)
    for (int64_t ch = 0; ch < chunks; ++ch) {
      const size_t s0 = (size_t)ch * 4096, s1 = std::min(nsb, s0 + 4096);
      if (bb == bp && !gpu_regrouped(type)) {
        memcpy(dst + s0 * bp, data + s0 * bb, (s1 - s0) * bb);
      } else {
        for (size_t i = s0; i < s1; ++i) gpu_raw_sb(type, data + i * bb, dst + i * bp);
      }
      // (chunks of 4096 superblocks: the pairs stay inside one)
      if (tile)
        for (size_t i = s0; i + 1 < s1; i += 2) iq3s_tile_pair(dst + i * bp);
    }
    memset(dst + nsb * bp, 0, kRawSlack);
    if (!host) CL_CHECK(clEnqueueUnmapMemObject(cl_.queue, m, dst, 0, nullptr, nullptr));
    else host_src_note(m, type, data, nbytes, nsb);  // (ARC_HOST_CPU: the CPU's GEMV of it, zero/cpu/engine_hostcpu.h)
    return m;
  }

  // (why: the cause ARC_LAUNCH_STATS counts its wait under, "fill" when none, zrt::Why)
  void fill(cl_mem b, size_t bytes, const char* why = nullptr) {
    if (!b) return;  // (a dry load)
    const zrt::WhyDefault why_(why);
    const uint32_t zero = 0;
    CL_CHECK(clEnqueueFillBuffer(cl_.queue, b, &zero, 4, 0, bytes, 0, nullptr, nullptr));
  }
  // Inside a step: the same zeros / the same copy as fill() / clEnqueueCopyBuffer, by a kernel, so the immediate list
  // is not cut and the host does not wait (docs/design-step-waits.md step 1; bit for bit). Whole 32-bit words in a
  // buffer's bounds; anything else (none today) through fill() / the copy, which refuse what is out of bounds
  cl_kernel k_zfill_ = nullptr, k_wcopy_ = nullptr;
  void zero_k(cl_mem b, size_t bytes, const char* why = nullptr) {
    if (!b || !bytes) return;  // (a dry load; nothing to zero)
    if (bytes % 4 || bytes > b->size || !b->absent.empty()) return fill(b, bytes, why);
    if (!k_zfill_) k_zfill_ = kernel("ops", "", "zfill_w");
    const cl_ulong off = 0, n = bytes / 4;
    set_args(k_zfill_, 0, b, off, n);
    size_t gws[1] = {(size_t)(n + 255) / 256 * 256}, lws[1] = {256};
    run("zfill", k_zfill_, 1, gws, lws);
  }
  void copy_k(cl_mem src, size_t src_off, cl_mem dst, size_t dst_off, size_t bytes) {
    if (!bytes) return;
    if (!src || !dst || (src_off | dst_off | bytes) % 4 || src_off + bytes > src->size || dst_off + bytes > dst->size ||
        !src->absent.empty() || !dst->absent.empty() ||
        (src == dst && src_off < dst_off + bytes && dst_off < src_off + bytes)) {  // (overlap: the copy's own refusal)
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, src, dst, src_off, dst_off, bytes, 0, nullptr, nullptr));
      return;
    }
    if (!k_wcopy_) k_wcopy_ = kernel("ops", "", "wcopy_w");
    const cl_ulong so = src_off / 4, doff = dst_off / 4, n = bytes / 4;
    set_args(k_wcopy_, 0, src, so, dst, doff, n);
    size_t gws[1] = {(size_t)(n + 255) / 256 * 256}, lws[1] = {256};
    run("wcopy", k_wcopy_, 1, gws, lws);
  }
  // The same from host memory the GPU can read (zrt::host_alloc's USM): the kernel reads it when it runs, as the
  // appended copy did, so the host must not change it before then either (ARC_XCPU's rows: the next layer's routing
  // read waits first). A raw pointer as the argument: clSetKernelArg passes what is not one of the GPU's buffers as is
  // Only host USM (zeMemAllocHost: zrt::host_alloc) is read so: anything else (malloc / new, a GPU's or shared
  // allocation, a range past its allocation's end) is refused, the appended copy as before, with one warning; a raw
  // pointer the GPU cannot read would be a device-lost (the Researcher, 2026-12-03); zrt::host_usm, checked on the
  // driver by runz --host-usm-check
  void copy_from_host_k(const void* src, cl_mem dst, size_t dst_off, size_t bytes) {
    if (!bytes) return;
    const bool usm = zrt::host_usm(src, bytes);
    if (!usm) {
      static std::atomic<bool> said{false};
      if (!said.exchange(true)) LOG_WRN("inferzero: a copy kernel's source is not host USM: the appended copy instead\n");
    }
    if (!usm || ((uintptr_t)src | dst_off | bytes) % 4 || dst_off + bytes > dst->size || !dst->absent.empty()) {  // (none today)
      ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), dst->ptr + dst_off, src, bytes, nullptr, 0, nullptr));
      return;
    }
    if (!k_wcopy_) k_wcopy_ = kernel("ops", "", "wcopy_w");
    const cl_ulong so = 0, doff = dst_off / 4, n = bytes / 4;
    set_args(k_wcopy_, 0, src, so, dst, doff, n);
    size_t gws[1] = {(size_t)(n + 255) / 256 * 256}, lws[1] = {256};
    run("wcopy", k_wcopy_, 1, gws, lws);
  }
  // A one-token step's first writes without a round trip (docs/design-step-waits.md step 2): the bytes copied into
  // pinned host staging of the call site's own and an appended copy queued from it, as write_lists does, instead of
  // clEnqueueWriteBuffer's two waits. The staging is used again only once a host sync of this GPU's list has finished
  // since its copy was queued (Dev::sync_gen moved on: the copy has run; a step's logits read is one), else the write
  // is the blocking one of before; so a step that ended by an exception before its read costs one blocking write
  // later, never a staging overwritten under a queued copy. The same bytes arrive in the same order: bit for bit
  struct NwStage {
    uint8_t* p = nullptr;
    size_t cap = 0;
    uint64_t gen = 0;
    bool used = false;
  };
  NwStage nw_x_, nw_ple_tok_, nw_ple_emb_, nw_ple_st_;
  void write_nowait(NwStage& st, cl_mem dst, size_t off, const void* src, size_t bytes) {
    zrt::Dev& d = zrt::D();
    if (!bytes) return;
    if ((st.used && d.sync_gen.load(std::memory_order_relaxed) == st.gen) || !dst || off + bytes > dst->size ||
        !dst->absent.empty()) {  // (not yet safe to reuse, or what the blocking write refuses: as before)
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dst, CL_TRUE, off, bytes, src, 0, nullptr, nullptr));
      return;
    }
    if (bytes > st.cap) {  // (once a site, at its first size: the old one, if any, freed with host_ptrs_)
      st.p = (uint8_t*)zrt::host_alloc(bytes);
      host_ptrs_.push_back(st.p);
      st.cap = bytes;
    }
    memcpy(st.p, src, bytes);
    zrt::gpu_writes.fetch_add(1, std::memory_order_relaxed);  // (as clEnqueueWriteBuffer counts it, engine_hostcpu.h)
    {
      const zrt::WhyDefault why_("write");
      ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), dst->ptr + off, st.p, bytes, nullptr, 0, nullptr));
    }
    st.used = true;
    st.gen = d.sync_gen.load(std::memory_order_relaxed);
  }

  // Uploads a matrix: raw rows always, plus its prompt-processing form when resident.
  // (view: the raw rows already on the GPU, a sub-buffer of a stacked upload)
  // ARC_W8_PARTIAL_GB=x (B60 prefill plan 13.6, opt-in until a discrete card measures it): when the weights are
  // decoded just in time (raw + W8 above --budget), the layer matrices loaded first, up to x GB of decoded W8, keep
  // that copy resident, so a prompt chunk decodes only the rest. The same values as decoded just in time (one decoder),
  // so the logits are the same bit for bit. Not with a split model or MoE (their own plans); the head stays raw.
  // ARC_W8_PARTIAL_GB=auto (2026-11-15, opt-in until a discrete card measures it): the same, sized by what is left once
  // the model, its buffers and its context are on the GPU (w8_part_auto, after alloc_buffers): a Pro B70's 27B kept
  // 13.3 GiB of its 32 GB busy at a 4K context, and 16 GB of resident W8 took its 4K prompt 2,217 -> 2,358 tok/s
  // (joshdev-de, issue #27). A dry load (--ctx auto's sizing) takes none, so the context is what it was.
  double w8_part_left_ = -1, w8_part_bytes_ = 0;
  double dev_bytes0_ = 0;  // (this GPU's device allocations when the engine began: other engines', w8_part_auto)
  int w8_part_n_ = 0;
  // (on by default on discrete cards since 2026-11-15: a Pro B70's 27B 4K prompt 2,490 -> 2,694 tok/s at runz's
  //  4K context, 15.7 GiB resident, and 2,477 -> 2,578 at the server's 262K, 7.4 GiB; h8_decode 159 -> 64 / 116 ms;
  //  logits bit-identical, the same --ctx auto context (joshdev-de, issue #27, e431da2). ARC_W8_PARTIAL_GB=0: off;
  //  a number: that many GB, as before; iGPUs: off unless a number is given)
  static bool w8_part_auto_env() {
    static const bool v = !getenv("ARC_W8_PARTIAL_GB") || std::string(getenv("ARC_W8_PARTIAL_GB")) == "auto";
    return v;
  }
  bool w8_part_take(int role, size_t bytes) {
    if (w8_part_left_ < 0) {
      const char* e = getenv("ARC_W8_PARTIAL_GB");
      w8_part_left_ = e && !w8_part_auto_env() && !tp_on() && !hp.moe ? std::max(0.0, atof(e)) * 1073741824.0 : 0.0;
    }
    if (role >= kRoles - 1 || (double)bytes > w8_part_left_) return false;
    w8_part_left_ -= (double)bytes;
    w8_part_bytes_ += (double)bytes;
    ++w8_part_n_;
    return true;
  }
  // ARC_W8_PARTIAL_GB=auto: the layer matrices decoded just in time get a resident W8 copy, in load order, while the
  // GPU share less driver_slack(), what is allocated, the server's state snapshots, the room kept for encoders and
  // 0.5 GiB more leaves room. The copy is made by the same decode_w8 as the just-in-time one: bit-identical.
  // Discrete cards only: on an iGPU the GPU's memory is the RAM Windows runs in, and a large resident copy costs more
  // than it saves (a Core Ultra 9 285H, Arc 140T, 64 GB: the 27B kept 26.2 GiB resident, 39.5 GiB in all, and its 4K
  // prompt fell from 340-357 to 176 tok/s; PascalSoftwares, issue #5, 2026-11-15). A number still works there.
  void w8_part_auto() {
    // (p140_: the 140T preset takes only weights decoded just in time, p140_take; on a discrete A-series card, where it is
    //  the default, they stay so, as measured on the 140T)
    // (w8_budget_gb <= 0: an engine that asked for no resident W8, as the server's Qwen3-ASR (server_whisper_asr.h),
    //  loaded next to the chat model, whose memory gpu_bytes here does not see; runz --budget 0 likewise. Audit
    //  2026-11-16)
    if (!w8_part_auto_env() || opt.dry || opt.no_weights || w8_resident || tp_on() || hp.moe || p140_ || opt.w8_budget_gb <= 0) return;
    const double GiB = 1073741824.0;
    // (an iGPU with 16-lane XMX and a GPU share of 64 GiB or more, 2026-11-17. Panther Lake's B390 with 128 GB of RAM
    //  (a 114.5 GiB share), the 27B's 4K prompt 540-552 -> 583-592 tok/s with 16 GB resident (gee456, issue #1). The
    //  140T's 64 GB machine (a ~32 GiB share) stays out, as do iGPUs without XMX)
    const bool big_igpu = zrt::integrated() && cl_.xmx && !cl_.sg8 && xmx_ && (double)device_mem() >= 64.0 * GiB;
    if (zrt::integrated() && !big_igpu) {
      if (getenv("ARC_W8_PARTIAL_GB"))  // (asked for: say why not; the default is quiet)
        zlog::eprintf("inferzero: ARC_W8_PARTIAL_GB=auto is for discrete cards: on this iGPU the weights stay just in time "
                      "(a number of GB, e.g. ARC_W8_PARTIAL_GB=4, still keeps that much resident)\n");
      return;
    }
    // (the server keeps 3 state snapshots (kSnaps, tools/server.cpp), snapshot_bytes() counts 2: the third, allocated
    //  at the first chat, is counted here too, not in snapshot_bytes(), which the --ctx auto plans and the expert cache
    //  use as before. Audit 2026-11-16: ~150 MiB of the 27B's 0.5 GiB margin)
    // (what this engine really holds on the GPU: the larger of its own count and the device allocations made on this
    //  GPU since it began (zrt device_bytes: buffers made outside buf() too; not those of an engine loaded before it, a
    //  Whisper engine, which stream_reserve keeps room for already). A B60's 27B at a 262K context lost the card at
    //  depth with the room computed from gpu_bytes alone, #117; where the two agree nothing changes)
    // (plan_dev_, the GPU the constructor read dev_bytes0_ from: the same device whatever thread runs this; review)
    const double mine = (double)plan_dev_->device_bytes.load() - dev_bytes0_, used = std::max((double)gpu_bytes, mine);
    if (mine > (double)gpu_bytes + 64.0 * 1048576)  // (said once a load: what the engine's own count misses)
      zlog::eprintf("inferzero: resident W8: %.2f GiB allocated on the GPU, %.2f GiB in the engine's count: the room "
                    "is taken from the first\n", mine / GiB, (double)gpu_bytes / GiB);
    double room = (double)device_mem() - driver_slack() - used - 0.5 * GiB -
                  (double)snapshot_bytes() * 1.5 * std::max(opt.slots, 1) - (double)opt.stream_reserve;
    // (no ceiling of its own on a big iGPU since 2026-12-03: it was 16 GiB, the one size measured (gee456's B390, issue
    //  #1), not a limit found; the room left after the context is the limit as on a discrete card, the user: "the
    //  resident can be set as big as memory allow", and the start line says how much it took (engine.h))
    const double room0 = room;
    for (Layer& L : layers_)
      for (GpuWeight* w : {&L.qkv, &L.z, &L.ssm_out, &L.ab, &L.wq, &L.wk, &L.wv, &L.wo, &L.gate, &L.up, &L.down}) {
        if (!w->raw || w->wq || w->type == GGML_Q8_0 || !is_w8_type(w->type) || w->role >= kRoles - 1) continue;
        const size_t qb = w8_bytes_q(w->N, w->K), hb = w8_bytes_h(w->N, w->K);
        if ((double)(qb + hb) > room) continue;
        w->wq = buf(qb);
        w->wh = buf(hb);
        decode_w8(*w, w->wq, w->wh);
        h8_res_rot_.erase(w);  // (a fresh, unrotated copy: H8 rotates it at its first use, engine_h8.h)
        room -= (double)(qb + hb);
        w8_part_bytes_ += (double)(qb + hb);
        ++w8_part_n_;
      }
    if (w8_part_n_ == 0)
      zlog::eprintf("inferzero: ARC_W8_PARTIAL_GB=auto: no room for resident W8 (%.2f GiB left after the context)\n", room0 / GiB);
  }
  GpuWeight make_weight(uint32_t type, const uint8_t* data, size_t nbytes, int N, int K, int role = kRoles - 1,
                        const cl_mem* view = nullptr) {
    // (QUEUE Q2, 2026-11-21 to 2026-11-23: Q4_1, Q5_0 and Q8_1 were decoded here on the CPU and stored as Q8_0, 1.7x
    //  Q4_1's bytes; #88's B580 ran out of memory partly from that copy. Since 2026-11-23 they run on the GPU in their
    //  own form, decode.cl decode32)
    GpuWeight w;
    w.role = role;
    w.type = type;
    w.N = N;
    w.K = K;
    if (view) up_name_.clear();  // (a view uploads nothing: no name left over for the next upload)
    w.raw = view ? *view : upload_padded(type, data, nbytes, K % 512 == 0, &w.iq3t);  // (a view: its stack's flag, set there)
    w.host = !view && up_host_;  // (a view: its stack's, set by the caller as iq3t is)
    // Q8_0 (per-32 float scales) is fastest in its own repacked kernel; everything else goes through W8. The
    // repacked copy is kept only with resident weights of a dense model; otherwise (MoE: ~1.5 GB of Q8_0 matrices
    // stored twice, or just-in-time models) prompt chunks decode the raw rows into the same form (decode_w8, PER32).
    // (gemm_check's load without the matrices: no repacked or decoded copy either; the stage buffers sized as for a
    //  just-in-time model)
    const bool absent = leave_out_;
    if (type == GGML_Q8_0 && (!w8_resident || hp.moe || absent)) {
      w.gemm_qtype = (int)type;
      stage_need_q_[w.role] = std::max(stage_need_q_[w.role], w8_bytes_q(N, K));
      stage_need_h_[w.role] = std::max(stage_need_h_[w.role], w8_bytes_h(N, K));
      return w;
    }
    if (type == GGML_Q8_0) {
      const RepackedWords words = repacked_words(type, N, K);
      RepackedWeight r;
      if (!opt.dry) repack_rows(type, data, K, 0, N, r);
      w.wq = buf(words.q * 4, r.wq.data());
      w.wh = buf(words.h * 4, r.wh.data());
      w.gemm_qtype = (int)type;
      return w;
    }
    if (!is_w8_type(type)) throw std::runtime_error(std::string("unsupported weight type ") + ggml_type_name(type));
    // per-32-scale types (Q4_0, IQ4_NL, Q2_0) decode into the native Q8_0 GEMM form (per-32 f32 scales; there is no
    // such W8 variant)
    w.gemm_qtype = w8_variant(type) == 4 ? (int)GGML_Q8_0 : 100 + w8_variant(type);
    if (w8_requant(type) && w8_mins_on()) {  // (the values, scales and mins as the file has them: variant 102 / 103)
      w.w8_mins = true;
      w.gemm_qtype = 100 + w8_variant_mins(type);
    }
    if (per32_min_type(type) && w8_mins_on()) w.gemm_qtype = kGemmQ8M;  // (kernel() builds their decode -DPMIN)
    const size_t qb = w8_bytes_q(N, K), hb = w8_bytes_h(N, K);
    if (!absent && (w8_resident || w8_part_take(role, qb + hb))) {
      w.wq = buf(qb);
      w.wh = buf(hb);
      if (!opt.dry) decode_w8(w, w.wq, w.wh);
      if (p140_res_) {  // (the long chunks' just-in-time decode: zero/xe2/engine_xe2.h)
        stage_need_q_[w.role] = std::max(stage_need_q_[w.role], qb);
        stage_need_h_[w.role] = std::max(stage_need_h_[w.role], hb);
      }
    } else {
      stage_need_q_[w.role] = std::max(stage_need_q_[w.role], qb);
      stage_need_h_[w.role] = std::max(stage_need_h_[w.role], hb);
    }
    return w;
  }
  // (11-16, 2026-11-21, QUEUE K1: the shared expert, the router, a / b and the indexer had the last slot together, so in a layer-major
  //  prompt they took it from each other and were decoded again for every chunk: Flash Next, 4 chunks of 512, 1,124
  //  decode_w8 launches for 398 in one chunk. Their own slots: once per segment. Not H8's roles, engine_h8.h)
  static int weight_role(const std::string& name) {
    static const char* roles[] = {"attn_qkv.", "attn_gate.", "ssm_out.", "attn_q.", "attn_k.", "attn_v.",
                                  "attn_output.", "ffn_gate.", "ffn_up.", "ffn_down.", "nextn.eh_proj.",
                                  "ffn_gate_shexp.", "ffn_up_shexp.", "ffn_down_shexp.", "ffn_gate_inp.", "ssm_alpha.",
                                  "indexer."};
    static_assert(sizeof(roles) / sizeof(roles[0]) < kRoles, "the last role is the shared slot");
    for (int r = 0; r < (int)(sizeof(roles) / sizeof(roles[0])); ++r)
      if (name.find(roles[r]) != std::string::npos) return r;
    return kRoles - 1;
  }
  // a matrix the loaders read as rows: two dimensions or more, sizes an int holds, bytes present (a damaged or hostile
  // GGUF: an error here, not a read past the tensor or at address 0)
  static const GgufTensor& mat(const GgufTensor& t) {
    if (t.dims.size() < 2 || t.dims[0] == 0 || t.dims[1] == 0 || t.dims[0] > (uint64_t)INT32_MAX ||
        t.dims[1] > (uint64_t)INT32_MAX || t.dims[0] * t.dims[1] > (uint64_t)INT32_MAX || (!t.data && t.nbytes))
      throw std::runtime_error("unexpected tensor shape: " + t.name);
    return t;
  }
  // (a tensor's bytes as make_weight stores it on the GPU, for the memory plans: Q4_1, Q5_0 and Q8_1 become Q8_0, 34
  //  bytes per 32 values, 1.7x Q4_1's 20. The plans counted the file's bytes: xtronema's B580 (#88), a 27B with Q4_1
  //  tensors, was planned with too few weights in host memory, overfilled the card, and the driver's eviction to
  //  system RAM ran a 15.4 GiB PC out of memory. Other types: the file's bytes, as before)
  static double stored_bytes(const GgufTensor& t) {
    // (since 2026-11-23 every quantized type is stored in its own bytes: Q4_1 / Q5_0 / Q8_1 no longer become Q8_0.
    //  Kept as the plans' one place for a type whose stored form differs from the file's)
    return (double)t.nbytes;
  }
  // (one log line per type that has no GPU kernel and is requantized at load; the float types say nothing, as before;
  //  none is left since 2026-11-23)
  static void note_requant(uint32_t) {}
  GpuWeight load_w(const std::string& name) {
    const GgufTensor& t = mat(T(name));
    const int K = (int)t.dims[0], N = (int)t.dims[1];
    if (hp.n_embd_file && (K % 256 || padded_rows(N) != N)) return load_w_pad(name, padded_rows(N));
    up_name_ = name;
    if (float_type(t.type)) {
      note_requant(t.type);
      // (in row blocks: the same bytes as the whole matrix at once, without N x K floats in RAM)
      const HostRows q8 = host_rows(matrix_bytes(GGML_Q8_0, N, K), [&] {
        return requant_rows_q8_0(t.type, t.data, t.nbytes / (size_t)N, N, K);
      });
      return make_weight(GGML_Q8_0, q8.data(), q8.size(), N, K, weight_role(name));
    }
    return make_weight(t.type, t.data, t.nbytes, N, K, weight_role(name));
  }
  // DeltaNet input projections (qkv, z = attn_gate, ab = alpha + beta). When qkv and z have the same quantized type
  // they are uploaded as one stack of rows (with ab, already Q8_0, when they are Q8_0 too): a single token runs one GEMV
  // over all of them (Layer::qz); the matrices are views of it, stored once.
  // ("float": requantized to Q8_0 at load. The float types, and since 2026-11-21 the ones with no GPU kernel, Q5_0
  //  and Q8_1, decoded on the CPU: QUEUE Q2. Since 2026-11-23 Q4_1, Q5_0 and Q8_1 run on the GPU itself, decode.cl
  //  decode32, #88)
  static bool float_type(uint32_t t) {
    return t == GGML_F32 || t == GGML_F16 || t == GGML_BF16;
  }
  // a float matrix as the Q8_0 rows load_w would make of it (kept in `keep`), so that it can be stacked with others
  const GgufTensor& as_q8(const GgufTensor& t, GgufTensor& out, HostRows& keep) {
    mat(t);
    note_requant(t.type);
    const int N = (int)t.dims[1], K = (int)t.dims[0];
    keep = host_rows(matrix_bytes(GGML_Q8_0, N, K), [&] {
      return requant_rows_q8_0(t.type, t.data, t.nbytes / (size_t)N, N, K);
    });
    out = t;
    out.type = GGML_Q8_0;
    out.data = keep.data();
    out.nbytes = keep.size();
    return out;
  }
  void load_gdn_in(Layer& L, const std::string& p) {
    if (hp.streams() && fn_ab32() && !tp_on()) {
      const GgufTensor &alpha = T(p + "ssm_alpha.weight"), &beta = T(p + "ssm_beta.weight");
      const int E = hp.n_embd, N = hp.ssm_nv, R = hp.gdn_steps;  // (a beta an update)
      if (alpha.nelements() != (uint64_t)N * E || beta.nelements() != (uint64_t)R * N * E)
        throw std::runtime_error("unexpected DeltaNet gate projection shape");
      const size_t nv = (size_t)N * E;
      std::vector<float> values(opt.dry ? 0 : (1 + R) * nv);
      if (!opt.dry) {
        dequant_row(alpha.type, alpha.data, N * E, values.data());
        dequant_row(beta.type, beta.data, R * N * E, values.data() + nv);
      }
      L.ab_f32 = buf((1 + R) * nv * sizeof(float), values.data());
    }
    if (!f_.find(p + "attn_qkv.weight")) {  // (q, k and v matrices of their own, NemoChonk: layer_gdn's rows)
      const int E = hp.n_embd, cq = hp.ssm_nk * hp.ssm_d_state, R = hp.gdn_steps;
      const struct { GpuWeight& w; const char* name; int N; } in[] = {
          {L.wq, "attn_q.weight", cq}, {L.wk, "attn_k.weight", R * cq}, {L.wv, "attn_v.weight", R * hp.ssm_d_inner},
          {L.z, "attn_gate.weight", hp.ssm_d_inner}};
      for (const auto& i : in) {
        i.w = load_w(p + i.name);
        expect(i.w, i.N, E, p + i.name);
      }
      if (!L.ab_f32) L.ab = load_q8_concat(p + "ssm_alpha.weight", p + "ssm_beta.weight");
      return;
    }
    GgufTensor q8q, q8z;
    HostRows kq, kz;
    const GgufTensor *pq = &T(p + "attn_qkv.weight"), *pz = &T(p + "attn_gate.weight");
    // (float qkv / z (a BF16 GGUF: Xiaomi-OCR-0): the same Q8_0 rows load_w makes, stacked as quantized ones are)
    if (float_type(pq->type) && float_type(pz->type) && !getenv("ARC_NO_QZ_FLT")) {
      pq = &as_q8(*pq, q8q, kq);
      pz = &as_q8(*pz, q8z, kz);
    }
    const GgufTensor &tq = *pq, &tz = *pz;
    const int E = hp.n_embd, C = (int)tq.dims[1], Di = (int)tz.dims[1], nab = 2 * hp.ssm_nv;
    const bool quant = tq.type != GGML_F32 && tq.type != GGML_F16 && tq.type != GGML_BF16;
    if (!quant || tq.type != tz.type || tq.dims[0] != E || tz.dims[0] != E || E % 256 || C % 64 || Di % 64 ||
        C != hp.conv_dim() || Di != hp.ssm_d_inner) {
      L.qkv = load_w(p + "attn_qkv.weight");
      L.z = load_w(p + "attn_gate.weight");
      L.ab = load_q8_concat(p + "ssm_alpha.weight", p + "ssm_beta.weight");
      return;
    }
    const uint32_t type = tq.type;
    HostRows ab;
    {
      const GgufTensor &ta = T(p + "ssm_alpha.weight"), &tb = T(p + "ssm_beta.weight");
      if (mat(ta).nelements() < (uint64_t)nab / 2 * E || mat(tb).nelements() < (uint64_t)nab / 2 * E)
        throw std::runtime_error("unexpected tensor shape: " + ta.name);
      ab = host_rows(matrix_bytes(GGML_Q8_0, tp_rows(nab), E), [&] {
        std::vector<float> v((size_t)tp_rows(nab) * E, 0.0f);  // (a split model: padded rows of zeros, see gdn_ab)
        dequant_row(ta.type, ta.data, (int64_t)nab / 2 * E, v.data());
        dequant_row(tb.type, tb.data, (int64_t)nab / 2 * E, v.data() + (size_t)nab / 2 * E);
        return quantize_rows_q8_0(v.data(), tp_rows(nab), E);
      });
    }
    L.qz_ab = !(hp.hc && fn_ab32() && !tp_on()) && type == GGML_Q8_0 && nab % 16 == 0 && !getenv("ARC_NO_QZAB16");
    const size_t cat_n = tq.nbytes + tz.nbytes + (L.qz_ab ? ab.size() : 0);
    const HostRows cat = host_rows(cat_n, [&] {
      std::vector<uint8_t> c(cat_n);
      memcpy(c.data(), tq.data, tq.nbytes);
      memcpy(c.data() + tq.nbytes, tz.data, tz.nbytes);
      if (L.qz_ab) memcpy(c.data() + tq.nbytes + tz.nbytes, ab.data(), ab.size());
      return c;
    });
    L.qz.type = type;
    L.qz.N = C + Di + (L.qz_ab ? nab : 0);
    L.qz.K = E;
    L.qz.role = kRoles - 1;
    up_name_ = p + "attn_qkv.weight + attn_gate.weight";
    L.qz.raw = upload_padded(type, cat.data(), cat.size(), E % 512 == 0, &L.qz.iq3t);
    L.qz.host = up_host_;
    has_qz_ = true;
    const size_t sbr = (size_t)E / 256 * raw_padded_sb_bytes(type);
    auto view = [&](int row0, int N) -> cl_mem {
      if (!L.qz.raw) return nullptr;  // (dry load; a stack gemm_check's load left out gives views left out, clrt.h)
      cl_buffer_region reg{(size_t)row0 * sbr, (size_t)N * sbr + kRawSlack};  // (the slack upload_padded leaves: the
                                                                               //  GEMV reads up to BBP + 63 past a row)
      cl_int err;
      cl_mem m = clCreateSubBuffer(L.qz.raw, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
      CL_CHECK(err);
      mems_.push_back(m);
      return m;
    };
    const cl_mem vq = view(0, C), vz = view(C, Di);
    L.qkv = make_weight(type, tq.data, tq.nbytes, C, E, weight_role(p + "attn_qkv.weight"), &vq);
    L.z = make_weight(type, tz.data, tz.nbytes, Di, E, weight_role(p + "attn_gate.weight"), &vz);
    L.qkv.iq3t = L.z.iq3t = L.qz.iq3t;  // (views of the stack: its layout; rows start at whole pairs)
    L.qkv.host = L.z.host = L.qz.host;  // (and its memory)
    if (L.qz_ab) {
      const cl_mem va = view(C + Di, nab);
      L.ab = make_weight(GGML_Q8_0, ab.data(), ab.size(), nab, E, weight_role(p + "ssm_alpha.weight"), &va);  // (nab % 64 == 0: not padded)
      L.ab.host = L.qz.host;  // (a view of the stack: its memory)
    } else {
      L.ab = make_weight(GGML_Q8_0, ab.data(), ab.size(), tp_rows(nab), E, weight_role(p + "ssm_alpha.weight"));
    }
  }
  // Two matrices with the same K stacked by rows, requantized to Q8_0 (the tiny DeltaNet gate projections).
  // Matrices of one quantized type and row length as one stack of rows, their GGUF blocks copied as they are (the
  // values unchanged; a row's result does not depend on the others): one GEMV / GEMM instead of one per matrix.
  // BF16 / F16 / F32 matrices (Qwen3-ASR's BF16 file) are requantized to Q8_0 row by row, as a single one is.
  GpuWeight load_w_stack(std::initializer_list<std::string> names) {
    const GgufTensor& t0 = T(*names.begin());
    const bool flt = float_type(t0.type);
    if (flt) note_requant(t0.type);
    const int K = (int)t0.dims[0];
    size_t cat_n = 0;
    int N = 0;
    for (const std::string& n : names) {
      const GgufTensor& t = T(n);
      if (t.type != t0.type || t.dims[0] != t0.dims[0])
        throw std::runtime_error("load_w_stack: matrices of different shapes or types: " + n);
      cat_n += flt ? matrix_bytes(GGML_Q8_0, (int)t.dims[1], K) : (size_t)t.nbytes;
      N += (int)t.dims[1];
    }
    const HostRows cat = host_rows(cat_n, [&] {
      std::vector<uint8_t> c;
      c.reserve(cat_n);
      for (const std::string& n : names) {
        const GgufTensor& t = T(n);
        if (flt) {
          const auto q = requant_rows_q8_0(t.type, t.data, t.nbytes / (size_t)t.dims[1], (int)t.dims[1], K);
          c.insert(c.end(), q.begin(), q.end());
        } else {
          c.insert(c.end(), t.data, t.data + t.nbytes);
        }
      }
      return c;
    });
    up_name_.clear();
    for (const std::string& n : names) up_name_ += (up_name_.empty() ? "" : " + ") + n;
    if (flt) return make_weight(GGML_Q8_0, cat.data(), cat.size(), N, K, weight_role(*names.begin()));
    return make_weight(t0.type, cat.data(), cat.size(), N, K, weight_role(*names.begin()));
  }
  GpuWeight load_q8_concat(const std::string& a, const std::string& b) {
    const GgufTensor &ta = mat(T(a)), &tb = mat(T(b));
    if (tb.dims[0] != ta.dims[0]) throw std::runtime_error("unexpected tensor shape: " + b);
    const int K = (int)ta.dims[0], Na = (int)ta.dims[1], Nb = (int)tb.dims[1], Np = tp_rows(Na + Nb);
    const HostRows q8 = host_rows(matrix_bytes(GGML_Q8_0, Np, K), [&] {
      std::vector<float> v((size_t)Np * K, 0.0f);  // (a split model: rows of zeros up to the GEMM's 16, see gdn_ab)
      dequant_row(ta.type, ta.data, Na * K, v.data());
      dequant_row(tb.type, tb.data, Nb * K, v.data() + (size_t)Na * K);
      return quantize_rows_q8_0(v.data(), Np, K);
    });
    up_name_ = a + " + " + b;
    return make_weight(GGML_Q8_0, q8.data(), q8.size(), Np, K, weight_role(a));
  }
  // a weight matrix of the size the model's dimensions give (N rows, rows of K; -1: any): one wider than the buffer
  // its product writes, or longer rows than the activations hold, would go past them on the GPU (a broken or
  // mismatched GGUF); refused when it is loaded
  static void expect(const GpuWeight& w, int N, int K, const std::string& name) {
    if ((N >= 0 && w.N != N) || (K >= 0 && w.K != K && w.K != padded_k(K)))
      throw std::runtime_error("unexpected tensor shape: " + name + " is " + std::to_string(w.N) + " x " + std::to_string(w.K) +
                               ", the model's dimensions give " + std::to_string(N) + " x " + std::to_string(K));
  }
  // a vector of n values (a norm's weights; the kernels read n of them)
  cl_mem load_vec(const std::string& name, int n) {
    if (T(name).nelements() != (uint64_t)n)  // (this shard's part on a split, by its rules: zero/mgpu/tp_rules.h)
      throw std::runtime_error("unexpected tensor shape: " + name + " (" + std::to_string(n) + " values expected)");
    return load_f32(name);
  }
  cl_mem load_f32(const std::string& name, float scale = 1.0f) {  // (scale: each value times it, load_head's)
    const GgufTensor& t = T(name);
    if ((!t.data && t.nbytes) || t.nelements() > (uint64_t)INT32_MAX) throw std::runtime_error("unexpected tensor shape: " + name);
    const size_t n = (size_t)t.nelements();
    std::vector<float> v(opt.dry ? 0 : n);
    if (!opt.dry) dequant_row(t.type, t.data, (int)n, v.data());
    if (scale != 1.0f)
      for (float& x : v) x *= scale;
    return buf(n * 4, v.data());
  }
  // A matrix with its rows padded to Np rows of zeros and, for a type of small blocks (32 / 64: Q8_0, IQ4_NL, Q2_0)
  // whose K is not whole superblocks, its columns to padded_k(K) (zero blocks): Flash Next's 640-wide shared expert as 768 (the extra outputs are 0).
  GpuWeight load_w_pad(const std::string& name, int Np) {
    const GgufTensor& t = mat(T(name));
    const int K = (int)t.dims[0], N = (int)t.dims[1];
    // (more rows than the model's dimension: the padded copy below has room for Np rows only)
    if (N > Np) throw std::runtime_error("unexpected tensor shape: " + name + " has " + std::to_string(N) + " rows, the model " + std::to_string(Np));
    if (K % 256 == 0 && N == Np) return load_w(name);
    if (float_type(t.type)) {  // (as load_w: requantized to Q8_0, padded
      const int Kp = padded_k(K);                                            //  with zeros to Np rows of Kp values)
      const HostRows q8 = host_rows(matrix_bytes(GGML_Q8_0, Np, Kp), [&] {
        std::vector<float> v((size_t)Np * Kp, 0.0f);
        std::vector<float> row(K);
        for (int r = 0; r < N; ++r) {
          dequant_row(t.type, t.data + (size_t)r * (t.nbytes / N), K, row.data());
          std::copy(row.begin(), row.end(), v.begin() + (size_t)r * Kp);
        }
        return quantize_rows_q8_0(v.data(), Np, Kp);
      });
      up_name_ = name;
      return make_weight(GGML_Q8_0, q8.data(), q8.size(), Np, Kp, weight_role(name));
    }
    int blk = 0, bytes = 0;
    ggml_block_info(t.type, blk, bytes);
    if (K % 256 && (blk >= 256 || K % blk)) throw std::runtime_error("unsupported row length: " + name);
    const int Kp = padded_k(K);
    const size_t prb = (size_t)Kp / blk * bytes;
    const HostRows v = host_rows((size_t)Np * prb, [&] {
      std::vector<uint8_t> p((size_t)Np * prb, 0);
      if (K % 256) pad_small_block_rows(t.type, t.data, N, K, p.data());
      else memcpy(p.data(), t.data, (size_t)N * prb);
      return p;
    });
    up_name_ = name;
    return make_weight(t.type, v.data(), v.size(), Np, Kp, weight_role(name));
  }
  // Flash Next mixer: the low-rank down rows [hc_lr][HCE] and the inject rows [hc_n][HCE] stacked (padded to 16 rows)
  // as one Q8_0 matrix: the GEMM gives both from the same normed input.
  GpuWeight load_hc_down(const std::string& down, const std::string& inject) {
    const int K = hp.hce(), LR = hp.hc_lr, NI = inject.empty() ? 0 : hp.hc_n, N = (LR + NI + 15) / 16 * 16;
    const GgufTensor& td = f_.get(down);
    if ((int)td.dims[0] != K || (int)td.dims[1] != LR) throw std::runtime_error("unexpected tensor shape: " + down);
    const GgufTensor* ti = NI ? &f_.get(inject) : nullptr;
    if (ti && ((int)ti->dims[0] != K || (int)ti->dims[1] != NI))
      throw std::runtime_error("unexpected tensor shape: " + inject);
    return hc_mixer_weight({&td, ti}, N, K);
  }
  // Flash Next's precise mode, ARC_FN_PRECISE=1 (QUEUE 2, 2026-10-24; 363 tokens of README text against the f32
  // reference, KL prompt / decode): the mixer rows as the file's BF16 values, exact (hc_down1 / hc_up1 / hc_gemm_f32
  // -DHC_BF16, f32 inputs in prompts too: with Q8_0 rows every block's residual was ~0.5 % off), the router and shared
  // gate rows BF16 too (gemv_bf16), every matmul input on two int8 passes, the experts included: 0.0143 / 0.0147 ->
  // 0.0117 / 0.0096, 4K prompt 180 -> 87 tok/s, generation 6.1 -> 5.4. The BF16 rows alone, on one pass: 0.0137 / 0.0154
  // at 139 tok/s (the int8 inputs dominate). What is left is mostly the int8 attention (q / K / V per row: simulated
  // in the f32 reference, +0.11 % at layer 3 as in the engine; per-32 scales +0.06 %): float attention with the QSA
  // masks is the next step.
  // (Flash Next's default since 2026-11-22, the user's choice once its PLE block and Q4_K prompt rows were made exact:
  //  KL on 480 tokens of markdown 0.0415 (the fast mode) -> 0.0033, prose 0.0109 -> 0.0073, at about 60 % of the fast
  //  mode's prompt speed. ARC_FN_PRECISE=0 / --mode fast)
  // The modes, ARC_FN_PRECISE (the user, 2026-12-22: "make faster precise as default"): 0 the fast mode; 1 precise
  // with the f16 K/V cache (Qwen4's default until 2026-12-22; --mode precise); 2 precise with the int8 K/V
  // cache, four 64-dim scale blocks a row and a f16 window of the last 128 tokens (the faster precise mode of #233;
  // --mode balanced). The same on Qwen4 and Flash Next (since 2026-12-24; before, 2 ran as 1 on Flash Next).
  // Unset, or "on": the model's own, 2 on Qwen4, 1 on Flash Next, whose KL with the int8 cache has
  // not been measured (2 with ARC_FN_QWEN4=1). ARC_KV8_PRECISE, the switch of before, where ARC_FN_PRECISE is unset:
  // =1 as 2, =0 as 1 (a line at load)
  // (fn_mode_env: the switches' value, in engine_slots.h with the other public ones the server reads)
  // (Nemotron-H has the precise mode only: one int8 pass gave KL 0.0405 on 480 tokens of code, 92.2 % the same top
  //  token, with its attention in float already; the two passes 0.00045 and 100 %. IQ4_XS, 2026-12-24)
  // (the table: zero/gemm/modes.h, a model's kind and mode -> its form; every other model has one form so far, mode 2)
  gemm::ModeKind mode_kind() const { return gemm::mode_kind({hp.hc, hp.qwen4, hp.hc_lin, hp.one_mixer}); }
  // the mode asked for: 0 / 1 / 2, or -1 for the model's own
  int mode_asked() const {
    const int m = opt.fn_precise >= 0 ? opt.fn_precise : fn_mode_env();  // (EngineOptions::fn_precise: a variant's)
    return m == kFnPreciseOwn ? -1 : m;
  }
  gemm::ModeForm mode_form() const {
    const int m = mode_asked();
    return gemm::mode_form(mode_kind(), m >= 0 ? m : gemm::mode_default(mode_kind(), fn_qwen4_env()));
  }
  bool fn_precise() const { return mode_form().two_pass; }
  // (each of precise mode's parts alone, for measuring which one carries the default mode's error (the plan's F1,
  //  2026-11-18). The HC mixers' rows as the file has them (BF16) are the default since 2026-11-19 (the user's
  //  choice): the default mode's KL against f32 0.0153 / 0.0283 / 0.0105 -> 0.0046 / 0.0083 / 0.0091 (160 code tokens,
  //  token by token, 3,584 of prose), at -16 % prompt and -6 % generation on the laptop (0.73 GiB more read a token,
  //  out of the expert cache). ARC_FN_HCBF16=0: the Q8_0 rows of before. ARC_FN_AB32=1 DeltaNet's alpha / beta in f32)
  bool hc_bf16() const { return fn_precise() || hc_bf16_env(); }
  // (precise mode, 2026-11-22: prompt chunks' Q2_K / Q4_K / Q5_K matrices decoded with their mins (gemm.cl 102 / 103),
  //  not requantized to signed int8 (~1/16 of a quantization step off): the values the token-by-token GEMVs use, so a
  //  prompt row is computed as a generated one. ARC_W8_MINS=0: requantized, as before)
  // (ARC_W8_MINS=1, a test, 2026-11-26: the same for every model. The Qwen3.5 4B UD-Q4_K_XL's prompt path, 480 tokens
  //  of USAGE.md against f32: KL 0.0122 with a max of 5.39 at one position, a markdown table's next row, where the
  //  token-by-token path gives 0.17 and H8 0.023)
  bool w8_mins_on() const {
    static const int env = getenv("ARC_W8_MINS") ? atoi(getenv("ARC_W8_MINS")) : -1;
    return env == 1 || (fn_precise() && env != 0);
  }
  // whether this load has a Q4_1 / Q5_1 weight in that form, the model's or its GGUF drafter's: only then the start
  // builds and checks its XMX tile (xmx_check; without the check these types run on DP4a)
  bool w8_mins_held() const {
    if (!w8_mins_on()) return false;
    auto in = [](const GgufFile& f) {
      for (const GgufTensor& t : f.tensors)
        if (per32_min_type(t.type)) return true;
      return false;
    };
    if (in(f_)) return true;
    if (opt.dflash.size() < 5 || opt.dflash.compare(opt.dflash.size() - 5, 5, ".gguf") != 0) return false;
    try {
      return in(GgufFile(opt.dflash));
    } catch (const std::exception&) {
      return false;  // (load_dflash says what is wrong with the file)
    }
  }
  // ARC_FN_KV16=1 (a test, 2026-11-21, the user for manoreken2's stray words, #4): only precise mode's attention part,
  // the K / V cache in f16 and the scores in f32, the default mode otherwise (one pass, the default experts and H8):
  // whether the int8 keys carry the cross-language words
  bool fn_kv16() const {
    static const bool env = getenv("ARC_FN_KV16") && atoi(getenv("ARC_FN_KV16")) != 0;
    return env;
  }
  bool fn_ab32() const {
    static const bool env = getenv("ARC_FN_AB32") && atoi(getenv("ARC_FN_AB32")) != 0;
    return fn_precise() || env;
  }
  // Q8 and F32 GGUF rows need not be exactly representable as BF16 after dequantization.
  // Preserve them in F32 (the mixers' Q8_0 rows: hc_mixer_weight below); BF16 source values retain the compact path.
  // (exact16: BF16 holds every value, hcrows::bf16_exact; values(): the rows as f32, not run by a load on paper)
  template <class V> GpuWeight hc_exact_weight(V values, int N, int K, bool exact16) {
    if (exact16) return bf16_weight(values, N, K);
    const size_t bytes = (size_t)N * K * sizeof(float);
    GpuWeight w;
    w.type = GGML_F32;
    w.N = N;
    w.K = K;
    w.raw = buf(bytes + kRawSlack, nullptr);
    if (w.raw)  // (null: a load on paper)
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, w.raw, CL_TRUE, 0, bytes, values().data(), 0, nullptr, nullptr));
    return w;
  }
  // The mixers' rows when hc_bf16() asks for the file's values (both of Qwen4's modes, Flash Next's default): BF16 rows
  // as BF16; rows the engine's Q8_0 form holds exactly as Q8_0 (2026-12-07): a Q8_0 file's own blocks (2026-12-11:
  // requantized before, which gives a searched scale back as another one, so the GSQ-RCO Qwen4 files' 160 mixers fell
  // back to f32), checked here value by value. Q8_0 is a quarter of f32's bytes and the
  // default form of hc_down1 / hc_up1 / hc_gemm_f32, still on f32 inputs (f32_mode follows hc_bf16(), not the rows'
  // type). hc_gemm_f32 multiplies each value as d x q, the f32 form's products (prompt logits unchanged); hc_down1 /
  // hc_up1 sum a lane's 16 q x x and then multiply by d, another rounding (decode KL 0.0039 -> 0.0013, precise mode,
  // all of it rounding order: docs/before-after.md 2026-12-07). Qwen4 had them as
  // f32, ~8.5 MB a mixer, 81 a token: 33-35 % of its generation's GPU time on the laptop. Else f32 as before.
  // ARC_HC_Q8EXACT=0: f32 as before.
  // Q6_K rows (Qwen4's up projections) as -DHC_Q8S (ops_flashnext.cl): each 16 values' scale d x sc as f32, the values
  // q - 32 as int8; s x q is the file's value exactly, checked value by value (zero/hc_rows.h). Its kernels
  // take each product as (s x q) x x, the f32 rows' sums bit for bit at 320 bytes a superblock against 1,024
  // (2026-12-07; ARC_HC_Q8EXACT=0: f32 as before)
  // (a whole matrix falls back to f32 if one value does not come back: the load's log line says how many did)
  int hc_rows_n_[6] = {};  // (the mixer matrices loaded as Q8_0 / Q8S / BF16 / f32 / Q4S / Q8_0 not exact)
  int ple_file_n_ = 0;  // (precise mode's PLE matrices loaded as the file's weights, not f32 rows: load_exact)
  // (the Arc 140T / 130T: no f32 mixer rows at all, hc_q8exact below. A matrix neither Q8 form holds exactly, such as
  //  Qwen4 UD files' Q5_K MTP block (blk.40.hc_*, nextn.hc_head_*: 6 matrices), loads as Q8_0 requantized there: with
  //  f32 rows, --mtp brought hc_gemm_f32 -DHC_F32 back into the prompt (the MTP block's mixers over the chunk's rows)
  //  and pengsolaris's 140T lost the GPU in it, fast mode, --bench-pp 4096 --mtp (#127, 2026-12-10). The MTP block's
  //  mixers shape the drafts only: the verified tokens are the same. A file whose main layers' mixers are neither
  //  Q8_0 nor Q6_K (nor BF16) would be requantized too: Qwen4's mixers through Q5_0 rounding, emulated on the laptop,
  //  KL against f32 0.093 / 0.116 (precise / fast) as f32 rows and 0.107 / 0.097 requantized, against the file's
  //  0.0056 / 0.029: such a file loses far more to its own rounding than to this)
  bool hc_f32_rows_refused() const { return gemm_kind() == gemm::Kind::XeLPGPlus; }
  // The exact Q8 rows: ARC_HC_Q8EXACT's, except on the Arc 140T / 130T, where the f32 rows are refused (#127,
  // 2026-12-08): Qwen4 35B-A3B with ARC_HC_Q8EXACT=0 lost the GPU in hc_gemm_f32 twice on a 140T (Linux, driver
  // 26.44.40734), at layer 33 of a 4,096-token chunk and at layer 1 of a later 512-token chunk, while the Q8 rows run
  // clean; the same kernel's f32 form runs on the laptop's 125H and compiles without spills for arl-h (ocloc 26.40).
  // The Q8 rows give the f32 rows' sums bit for bit in hc_gemm_f32, so only the switch's test of f32 rows is lost
  bool hc_q8exact() const {
    if (hc_q8exact_env()) return true;
    if (gemm_kind() != gemm::Kind::XeLPGPlus) return false;
    static bool said = false;
    if (!said) {
      said = true;
      zlog::eprintf("inferzero: ARC_HC_Q8EXACT=0 not taken on this GPU (Arc 140T / 130T): its f32 mixer rows lost the "
                    "GPU in hc_gemm_f32 (#127); the exact Q8 rows, the same sums\n");
    }
    return true;
  }
  // (src: the file's tensors whose rows give v, one below the other, each row padded with zeros to K)
  static std::vector<uint8_t> hc_q8_rows(const std::vector<float>& v, int N, int K,
                                         const std::vector<const GgufTensor*>& src) {
    std::vector<uint8_t> q8((size_t)N * (K / 32) * 34, 0);
    int n0 = 0;
    for (const GgufTensor* t : src) {
      if (!t) continue;
      const int n = (int)t->dims[1], kt = (int)t->dims[0];
      if (t->type != GGML_Q8_0 || kt > K || n0 + n > N) return quantize_rows_q8_0(v.data(), N, K);
      copy_rows_q8_0(t->data, n, kt, K, n0, q8);
      n0 += n;
    }
    return q8;
  }
  // src's rows one below the other as f32, each padded with zeros to K, zero rows up to N
  static std::vector<float> hc_rows_f32(const hcrows::Src& src, int N, int K) {
    std::vector<float> v((size_t)N * K, 0.0f);
    size_t n0 = 0;
    for (const GgufTensor* t : src) {
      if (!t) continue;
      const size_t n = (size_t)t->dims[1], kt = (size_t)t->dims[0];
      std::vector<float> rows(n * kt);
      dequant_row(t->type, t->data, (int)rows.size(), rows.data());
      for (size_t i = 0; i < n; ++i) memcpy(&v[(n0 + i) * K], &rows[i * kt], kt * 4);
      n0 += n;
    }
    return v;
  }
  // ARC_HC_Q6S=1 / 0, else the kind's (gemm::GpuDefaults::hc_q6s): the Q6_K mixer rows kept as 6-bit steps, 224 bytes a
  // superblock, not as int8 with f32 scales, 320 (2026-12-24): the same values, the same sums bit for bit
  bool hc_q6s() const {
    static const int env = getenv("ARC_HC_Q6S") ? (atoi(getenv("ARC_HC_Q6S")) != 0 ? 1 : 0) : -1;
    return env >= 0 ? env == 1 : gemm_defaults().hc_q6s;
  }
  GpuWeight hc_mixer_weight(const hcrows::Src& src, int N, int K) {
    const auto values = [&] { return hc_rows_f32(src, N, K); };
    const auto q8_weight = [&] {
      const HostRows q8 = host_rows(matrix_bytes(GGML_Q8_0, N, K), [&] { return hc_q8_rows(values(), N, K, src); });
      return make_weight(GGML_Q8_0, q8.data(), q8.size(), N, K);
    };
    if (!hc_bf16()) return q8_weight();  // (Flash Next's Q8_0 rows of before, ARC_FN_HCBF16=0)
    const bool q8ok = hc_q8exact();
    const hcrows::Form form = hcrows::form(src, N, K, q8ok);
    // (the 140T: requantized, above; Q4S too there, whose prompt rows hc_gemm_f32 takes, the form that lost it)
    const bool requant = (form == hcrows::Form::F32 || form == hcrows::Form::Q4S) && q8ok && hc_f32_rows_refused();
    ++hc_rows_n_[requant ? 5 : (int)form];
    if (requant || form == hcrows::Form::Q8) return q8_weight();
    const bool q4 = form == hcrows::Form::Q4S;
    if (form != hcrows::Form::Q8S && !q4) return hc_exact_weight(values, N, K, form == hcrows::Form::BF16);
    GpuWeight w;
    w.type = q4 ? kHcQ4S : hc_q6s() ? kHcQ6S : kHcQ8S;
    w.N = N;
    w.K = K;
    const size_t bytes = (size_t)N * (K / 256) * raw_sb_bytes(w.type);
    w.raw = buf(bytes + kRawSlack, nullptr);
    if (!w.raw) return w;  // (a load on paper)
    std::vector<uint8_t> rows;
    if (w.type == kHcQ6S) hcrows::q6s_rows(*src[0], rows);
    else hcrows::exact_rows(*src[0], &rows);
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, w.raw, CL_TRUE, 0, bytes, rows.data(), 0, nullptr, nullptr));
    return w;
  }
  static std::string hc_weight_defs(const GpuWeight& w) { return hc_wdefs((int)w.type); }
  static std::string hc_wdefs(int type) {
    return type == GGML_F32    ? " -DHC_F32"
           : type == GGML_BF16 ? " -DHC_BF16"
           : type == (int)kHcQ8S ? " -DHC_Q8S"
           : type == (int)kHcQ6S ? " -DHC_Q6S"
           : type == (int)kHcQ4S ? " -DHC_Q4S"
                                 : "";
  }
  // rows of f32 values that came from BF16 (exact) stored back as BF16, for the -DHC_BF16 kernels
  template <class V> GpuWeight bf16_weight(V values, int N, int K) {
    const size_t bytes = (size_t)N * K * 2;
    GpuWeight w;
    w.type = GGML_BF16;
    w.N = N;
    w.K = K;
    w.raw = buf(bytes + kRawSlack, nullptr);
    if (!w.raw) return w;  // (a load on paper)
    const std::vector<float> v = values();
    std::vector<uint16_t> bf(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
      uint32_t u;
      memcpy(&u, &v[i], 4);
      bf[i] = (uint16_t)(u >> 16);
    }
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, w.raw, CL_TRUE, 0, bytes, bf.data(), 0, nullptr, nullptr));
    return w;
  }
  // a matrix [N][K] as the file's values, exact (BF16 rows as BF16, else f32), for hc_gemm_f32: Flash Next's PLE key
  // and value in precise mode (2026-11-22: as Q8_0 rows the value was 0.45 % off the reference, the key 0.15 %)
  GpuWeight load_exact(const std::string& name) {
    const GgufTensor& t = f_.get(name);
    const int K = (int)t.dims[0], N = (int)t.dims[1];
    if (K % 256) throw std::runtime_error("exact rows need K a multiple of 256: " + name);
    return hc_exact_weight([&] { return hc_rows_f32({&t}, N, K); }, N, K, hcrows::bf16_exact(t));
  }
  // (precise mode's PLE pair on the Arc 140T / 130T, hc_f32_rows_refused: a matrix whose values BF16 does not hold
  //  exactly would be f32 rows, which the PLE block runs in hc_gemm_f32 -DHC_F32 from 9 rows, the form that lost that
  //  GPU (#127). There both load as the file's own weights instead (load_w: the fast mode's PLE path; ple_block picks
  //  its path from the key's type, so the pair goes together); a BF16-exact pair stays BF16 rows)
  bool ple_exact_ok(const std::string& key, const std::string& value) {
    if (!hc_f32_rows_refused()) return true;
    for (const std::string* n : {&key, &value}) {
      if (!hcrows::bf16_exact(f_.get(*n))) {
        ple_file_n_ = 2;
        return false;
      }
    }
    return true;
  }
  int hc_lr_pad() const { return padded_k(hp.hc_lr); }
  // Flash Next mixer up projection [HCE][hc_lr], its K padded with zeros to a multiple of 256
  GpuWeight load_hc_up(const std::string& name) {
    const GgufTensor& t = f_.get(name);
    const int K = hp.hc_lr, N = hp.hce(), KP = hc_lr_pad();
    if ((int)t.dims[0] != K || (int)t.dims[1] != N) throw std::runtime_error("unexpected tensor shape: " + name);
    return hc_mixer_weight({&t}, N, KP);
  }

  // Qwen3.8 Flash Next's MTP head in a file of its own (QUEUE F34, GitHub #7): --mtp-model FILE, else an mtp-*.gguf next
  // to the model of the same architecture whose blocks are this model's plus its nextn block (llama.cpp's form: the
  // base model's head, e.g. mtp-Qwen3.8-Flash-Next-Q4_0.gguf). Its blk.N.* tensors join f_'s list, so the loaders read
  // them as the model's own; its output / token_embd are not taken (the model's are used: drafts are verified anyway).
  // Runs before load_hparams (no pointer into f_'s tensor list is kept yet). Without --mtp: nothing.
  void adopt_mtp_file() {
    // (runs before load_hparams(), where hp.n_layer is still 0, so pp_last() cannot be used here;
    //  PpEngine::stage_options() clears mtp_block on earlier stages)
    if (opt.pp_size > 1 && !opt.mtp_block) return;
    const std::string a = f_.get_str("general.architecture");
    // (--draft dflash without a DFlash2 folder still drafts with the block, as init() decides after this)
    // (qwen35: a fine-tune shipped without its nextn block takes its base model's, e.g. the Qwen3.8 27B
    //  GGUF's block: --mtp-model <base model .gguf>; drafts are verified, so the output stays the model's own)
    if ((a != "qwen4exp" && a != "qwen35") || !opt.mtp || (!opt.mtp_block && !opt.dflash.empty())) return;
    // (a model with a block of its own keeps it, but for a head named with --mtp-model (2026-12-04, Qwen4 step 0
    //  part 2: unsloth's mtp-Qwen4-35B-A3B-Q8_0.gguf, the same block in Q8_0 where the model file has it in Q5_K):
    //  that head's blk.N.* then take the place of the file's own (mtp_own_), and nothing next to the model is looked
    //  for. Its experts are pinned on the GPU as a head of its own, and the expert file is one of its own
    //  (ExpertStore::fp_extra): the model's file stays as the default run writes it)
    const bool own = f_.get_int(a + ".nextn_predict_layers", 0) > 0;
    if (own && (a != "qwen4exp" || opt.mtp_model.empty())) return;
    const int64_t nb = f_.get_int(a + ".block_count", 0) - (own ? 1 : 0);  // (the model's own blocks)
    if (nb <= 0) return;
    const std::string mp = "blk." + std::to_string(nb) + ".";
    auto fits = [&](const std::string& p) {
      try {
        auto g = std::make_unique<GgufFile>(p);
        if (g->get_str("general.architecture") != a || g->get_int(a + ".block_count", 0) != nb + 1 ||
            g->get_int(a + ".nextn_predict_layers", 0) != 1 ||
            g->get_int(a + ".embedding_length", -1) != f_.get_int(a + ".embedding_length", -2) ||
            g->get_int(a + ".expert_count", -1) != f_.get_int(a + ".expert_count", -1) ||  // (dense: both absent)
            !g->find(mp + "nextn.eh_proj.weight"))
          return false;
        // (and the same heads, head sizes and vocabulary: a head from another model of the same width would load
        //  and draft nothing useful, or index past this model's embedding; 2026-11-21, with PR #68)
        for (const char* k : {".attention.head_count", ".attention.head_count_kv", ".attention.key_length",
                              ".attention.value_length", ".feed_forward_length"})
          if (g->get_int(a + k, -1) != f_.get_int(a + k, -1)) return false;
        const GgufTensor* te = g->find("token_embd.weight");
        const GgufTensor* tm = f_.find("token_embd.weight");
        if (te && tm && te->dims != tm->dims) return false;
        mtp_file_ = std::move(g);
        return true;
      } catch (const std::exception&) {
        return false;
      }
    };
    const bool given = !opt.mtp_model.empty() && fits(opt.mtp_model);
    if (!opt.mtp_model.empty() && !given) {
      const std::string why = "--mtp-model " + opt.mtp_model + ": not an MTP head of this model (" + a + ", " +
                              std::to_string(nb) + " blocks + 1)";
      if (!opt.mtp_model_soft) throw std::runtime_error(why);
      zlog::eprintf("inferzero: %s; %s\n", why.c_str(),
                    own ? "the model's own MTP block is used" : "an mtp-*.gguf next to the model is taken instead, if any");
      if (own) return;
    }
    if (!given && !own) {
      namespace fs = std::filesystem;
      std::error_code ec;
      const fs::path dir = fs::path(path_).parent_path();
      for (const auto& e : fs::directory_iterator(dir.empty() ? fs::path(".") : dir, ec)) {
        const std::string n = e.path().filename().string();
        if (n.rfind("mtp-", 0) == 0 && e.path().extension() == ".gguf" && fits(e.path().string())) break;
      }
    }
    if (!mtp_file_) return;
    const int n = f_.adopt(*mtp_file_, mp, own);
    mtp_ext_ = true;
    mtp_own_ = own;
    zlog::eprintf("inferzero: MTP head %s (%d tensors%s)\n", mtp_file_->path.c_str(), n,
                  own ? ", in place of the model's own block" : "");
  }

  // whether the file has an MTP (nextn) block that this engine runs. Not Nemotron-H's and NemoChonk's: their layers are
  // not the gated attention and FFN that the MTP code loads, so such a file loads without its block
  bool has_nextn() const {
    return !hp.one_mixer && !hp.hc_lin && f_.find("blk." + std::to_string(hp.n_layer) + ".nextn.eh_proj.weight");
  }

  void load_weights() {
    // The output head first: the GPU reads a large buffer allocated late in the load (after gigabytes of other
    // weights) at about half the speed (Gemma 4 12B's 826 MB head: 14 ms per token first, 21-28 ms last).
    // (a layer split's stage, opt.pp_begin / pp_end: its layers only, in layers_ from 0 with each layer's own il; the
    //  head and the MTP block on the last stage only; Qwen's dense, standard MoE and Flash Next / Qwen4 models (each
    //  stage its own expert cache for its layers, open_experts), Inkling 2 (2026-12-18: its stage's layers, its
    //  visits in segments, engine_inkling.h) and Gemma 4 (its rings by stage, pp_enter), not DeepSeek yet)
    const int lb = std::max(0, opt.pp_begin), le = opt.pp_end < 0 ? hp.n_layer : std::min(opt.pp_end, hp.n_layer);
    if ((lb > 0 || le < hp.n_layer) && (hp.ds41 || (hp.moe && !hp.moe_std && !hp.inkling && !hp.gemma) || lb >= le))
      throw std::runtime_error("--split layer: every model but DeepSeek-V4.1 (and GSQ MoE files), and a range of "
                               "layers that is not empty");
    // (Gemma 4 drafts with its own drafter (--mtp-model), never DFlash2: --dflash returned unread before 2026-11-27,
    //  since load_weights_gemma4 returns before load_dflash. Refused, as DeepSeek-V4.1 and Inkling 2 refuse it. The
    //  server's automatic search skips Gemma, so only a drafter given by hand reaches here)
    if (hp.gemma && !opt.dflash.empty())
      throw std::runtime_error("--dflash: Gemma 4 does not take a DFlash2 drafter (its own drafter: --mtp with "
                               "--mtp-model, or the drafter next to the model)");
    if (pp_last()) load_head();
    if (hp.hc && has_ple()) load_ple_table();
    if (hp.gemma) return load_weights_gemma4();
    if (hp.ds41) return load_weights_ds41();
    if (hp.inkling) return load_weights_inkling();
    layers_.resize(le - lb);
    for (int il = lb; il < le; ++il) {
      Layer& L = layers_[il - lb];
      L.il = il;
      L.att = attn_layer(il);  // (its window, ring and RoPE: layer_attn's)
      L.ffn = il < (int)hp.ffn_kind.size() ? hp.ffn_kind[il] : 0;
      const std::string p = "blk." + std::to_string(il) + ".";
      if (hp.hc) {
        for (int b = 0; b < 2; ++b) {
          const std::string hp_ = p + (b ? "hc_ffn" : "hc_attn");
          L.hc_norm[b] = load_f32(hp_ + "_norm.weight");
          L.hc_down[b] = load_hc_down(hp_ + "_down.weight", hp_ + "_inject.weight");
          L.hc_up[b] = load_hc_up(hp_ + "_up.weight");
        }
        if (il == hp.ple_layer) {
          // (precise mode: the file's BF16 rows, exact, for hc_gemm_f32 on f32 inputs; else Q8_0 for the int8 GEMMs)
          const bool exact = fn_precise() && ple_exact_ok(p + "ple_key.weight", p + "ple_value.weight");  // (140T)
          L.ple_key = exact ? load_exact(p + "ple_key.weight") : load_w(p + "ple_key.weight");
          L.ple_value = exact ? load_exact(p + "ple_value.weight") : load_w(p + "ple_value.weight");
          L.ple_nk = load_f32(p + "ple_norm_key.weight");
          L.ple_nq = load_f32(p + "ple_norm_query.weight");
          L.ple_nc = load_f32(p + "ple_norm_conv.weight");
          L.ple_cw = load_f32(p + "ple_conv1d.weight");
          if (L.ple_key.N != hp.hce() || L.ple_key.K != hp.n_embd || L.ple_value.N != hp.n_embd)
            throw std::runtime_error("unexpected PLE block shape");
        }
      } else if (hp.one_mixer) {
        L.attn_norm = load_norm_pad(p + "attn_norm.weight");  // (zero/engine_nemotron.h)
      } else if (hp.hc_lin) {
        load_streams(L, p);  // (zero/engine_streams.h)
      } else {
        L.attn_norm = load_vec(p + "attn_norm.weight", hp.n_embd);
        // (the FFN's input norm: Qwen3.5's post_attention_norm; ffn_norm where post_attention_norm is a norm of the
        //  attention's output, Hparams::post_norms, loaded with post_ffw_norm into Layer::attn_out_norm / ffn_out_norm)
        const bool ffn_norm = hp.qwen3 || hp.post_norms;
        L.post_norm = load_vec(p + (ffn_norm ? "ffn_norm.weight" : "post_attention_norm.weight"), hp.n_embd);
        if (hp.post_norms) {
          L.attn_out_norm = load_vec(p + "post_attention_norm.weight", hp.n_embd);
          L.ffn_out_norm = load_vec(p + "post_ffw_norm.weight", hp.n_embd);
        }
      }
      if (hp.recurrent(il) && hp.mamba2) {
        load_mamba(L, p);
      } else if (hp.recurrent(il)) {
        load_gdn_in(L, p);
        const std::string so = p + (L.wq.N ? "attn_output.weight" : "ssm_out.weight");
        L.ssm_out = load_w(so);
        expect(L.ssm_out, hp.n_embd, -1, so);
        L.dt_bias = load_f32(p + "ssm_dt.bias");
        L.ssm_a = load_f32(p + (L.wq.N ? "ssm_a.weight" : "ssm_a"));
        L.conv_w = load_f32(p + "ssm_conv1d.weight");
        L.ssm_norm = load_f32(p + "ssm_norm.weight");
        L.conv_state = buf(conv_bytes());
        L.S = buf(state_bytes());
        if ((opt.mtp || copy_on()) && !hp.gemma) {
          const size_t g0 = gpu_bytes, rows = 1 + kMaxDrafts;
          L.S_next = buf(state_bytes());
          L.conv_pre = buf(conv_bytes());
          L.xin = buf(rows * hp.conv_dim() * 4);
          L.qkvin = buf(rows * hp.conv_dim() * 4);
          L.abin = buf(rows * hp.gdn_nab() * 4);
          const size_t rb = gpu_bytes - g0;
          mem_mtp_ += rb;  // (the state of a verification pass, for rejected drafts)
          mem_mtp_rb_ += rb;
        }
      } else if (hp.attends(il) && !tp_att_idle_) {
        load_attn(L, p);
      }
      // (ARC_TP_ATT_KVSPLIT: a shard past the kv-heads (tp_att_idle_) skips the attention, tp_attn_idle, so it loads
      //  neither the layer's attention weights nor its KV cache; ctx_bytes counts none, and the expert cache and
      //  --ctx auto get the room. hp.n_head_kv stays 1 there, so no kernel changes. The KV walkers (kv_layers,
      //  zero_context, the slots' roles) skip the layers without buffers, as every shard still takes part. #202)
      if (hp.moe_layer(il)) {
        if (hp.one_mixer) load_moe_plain(L, p);
        else if (hp.n_embd_exp > 0) load_moe_latent(L, p);  // (zero/engine_streams.h)
        else load_moe(L, p);
      } else if (hp.ffn_relu2) {  // (no gate matrix; or no FFN at all)
        if (L.ffn) {
          L.up = load_w(p + "ffn_up.weight");
          L.down = load_w(p + "ffn_down.weight");
          expect(L.up, hp.n_ff, hp.n_embd, p + "ffn_up.weight");
          expect(L.down, hp.n_embd, hp.n_ff, p + "ffn_down.weight");
        }
      } else if ((hp.qwen3 || (float_type(f_.get(p + "ffn_gate.weight").type) && !getenv("ARC_NO_GU_FLT"))) &&
                 f_.get(p + "ffn_gate.weight").type == f_.get(p + "ffn_up.weight").type) {
        L.gate = load_w_stack({p + "ffn_gate.weight", p + "ffn_up.weight"});  // (rows [gate | up], L.up empty: layer_ffn)
        L.down = load_w(p + "ffn_down.weight");
        expect(L.gate, 2 * hp.n_ff, hp.n_embd, p + "ffn_gate.weight + ffn_up.weight");
      } else {
        L.gate = load_w(p + "ffn_gate.weight");
        L.up = load_w(p + "ffn_up.weight");
        L.down = load_w(p + "ffn_down.weight");
        expect(L.gate, hp.n_ff, hp.n_embd, p + "ffn_gate.weight");
        expect(L.up, hp.n_ff, hp.n_embd, p + "ffn_up.weight");
      }
      if (!hp.moe && !hp.ffn_relu2) expect(L.down, hp.n_embd, hp.n_ff, p + "ffn_down.weight");
      clFinish(cl_.queue);
    }
    // MTP (nextn) block: eh_proj + one gated-attention layer + FFN, sharing the output head
    const std::string mp = "blk." + std::to_string(hp.n_layer) + ".";
    const size_t g_mtp = gpu_bytes;
    struct MtpBytes { Engine& e; size_t g0; ~MtpBytes() { e.mem_mtp_ += e.gpu_bytes - g0; } } mtp_bytes{*this, g_mtp};
    bool mtp_here = opt.mtp && opt.mtp_block && pp_last() && has_nextn();
    if (mtp_here && opt.tp_size > 1) mtp_here = mtp_split_place(mp);  // (a split: GPU 0 only, if it fits)
    if (mtp_here && opt.tp_size > 1 && !opt.dry && !hp.gemma) {  // (its attention for its whole head counts, #131)
      MtpDims mtp_dims(*this);
      if (attn_hpg_differs()) {
        try {
          k_attn_q8_mtp_ = attn_own_q8(attn_q8_mtp_tpw_);
        } catch (const std::exception& e) {
          LOG_WRN("inferzero: the MTP layer's attention kernel for its %d q heads a KV head did not build (%s): the "
                  "split runs without MTP (copy drafting still works)\n", hp.n_head / hp.n_head_kv, e.what());
          mtp_here = false;  // (as mtp_split_place's refusal: zero/mgpu/engine_tp_shard.h)
          opt.mtp = false;
          mtp_g_nh_ = mtp_g_nkv_ = mtp_g_ff_ = 0;
        }
      }
    }
    if (mtp_here) {
      MtpDims mtp_dims(*this);
      has_mtp = mtp_block_ = true;
      mtp_.il = hp.n_layer;
      if (hp.hc) {  // (Flash Next, QUEUE F34: a layer as its others, with the mixers; no PLE)
        for (int b = 0; b < 2; ++b) {
          const std::string hp_ = mp + (b ? "hc_ffn" : "hc_attn");
          mtp_.hc_norm[b] = load_f32(hp_ + "_norm.weight");
          mtp_.hc_down[b] = load_hc_down(hp_ + "_down.weight", hp_ + "_inject.weight");
          mtp_.hc_up[b] = load_hc_up(hp_ + "_up.weight");
        }
      } else {
        mtp_.attn_norm = load_f32(mp + "attn_norm.weight");
        mtp_.post_norm = load_f32(mp + "post_attention_norm.weight");
      }
      load_attn(mtp_, mp);
      if (hp.moe) {
        const uint64_t sb0 = stream_bytes_;
        load_moe(mtp_, mp);
        if ((mtp_ext_ || mtp_pin_) && stream_) {  // (not in the model's expert file: all of them on the GPU)
          stream_bytes_ = sb0;
          if (!opt.dry) pin_mtp_experts(mtp_);
          else gpu_bytes += pin_bytes(mtp_.il);
        }
      } else {
        mtp_.gate = load_w(mp + "ffn_gate.weight");
        mtp_.up = load_w(mp + "ffn_up.weight");
        mtp_.down = load_w(mp + "ffn_down.weight");
      }
      eh_proj_ = load_w(mp + "nextn.eh_proj.weight");
      enorm_ = load_f32(mp + "nextn.enorm.weight");
      hnorm_ = load_f32(mp + "nextn.hnorm.weight");  // (Flash Next: one row of weights per stream, [hc][E])
      if (hp.hc) {
        mtp_hc_norm_ = load_f32(mp + "nextn.hc_head_norm.weight");
        mtp_hc_down_ = load_hc_down(mp + "nextn.hc_head_down.weight", "");
        mtp_hc_up_ = load_hc_up(mp + "nextn.hc_head_up.weight");
      } else {
        shnorm_ = load_f32(mp + "nextn.shared_head_norm.weight");
      }
      clFinish(cl_.queue);
    }
    bind_qsa_tails();
    // DFlash2 (with or without the MTP block: with both, mtp_draft picks one per step; Flash Next: the features are the
    // means of the residual streams, the PLE / QSA state rolled back in verify_done)
    // (a drafter that cannot be read (a tensor or key missing, a shape, the GPU's memory): one line, and the model runs
    //  without it, its buffers released; it stopped the load before 2026-12-21)
    if (!opt.dflash.empty()) {
      const size_t m0 = mems_.size();
      // (the GPU's memory too: an allocation that fails throws here, it ended the process on one GPU before 2026-12-24)
      const zrt::OomThrows oom;
      try {
        load_dflash(opt.dflash);
      } catch (const std::exception& e) {
        LOG_WRN("--dflash: %s; the model runs without the drafter\n", e.what());
        dfl_drop(m0);
      }
    }
    // (--mtp with a DFlash2 drafter, an auto-found one too, on a file without the MTP block: the drafter drafts alone.
    //  The start-up line said "DFlash2 and the MTP block" and the stats showed 0 MTP steps; cjm801, #81, 2026-11-23)
    if (opt.mtp && !opt.dflash.empty() && opt.mtp_block && pp_last() && !mtp_block_ && !opt.dry)
      LOG_INF("--mtp: %s, so the DFlash2 drafter is used instead of MTP (--no-dflash: plain decoding)\n",
              f_.find(mp + "nextn.eh_proj.weight") ? "MTP is not supported for this model"
                                                   : "this model file has no MTP block");
    // (--mtp on a file without the MTP block and no drafter: said, not plain decoding in silence. Unsloth's
    //  Qwen3.6-35B-A3B-UD-Q4_K_M.gguf has none: a B390 owner saw --mtp run at plain speed with no MTP line, issue #75)
    // (a split: the block is on GPU 0 only, so the other shards say nothing; the file decides: it says it when it has no block)
    if (opt.mtp && opt.mtp_block && pp_last() && !has_mtp && !opt.dry && !opt.copy_draft &&
        !(opt.tp_size > 1 && has_nextn())) {
      static std::once_flag said;
      std::call_once(said, [&] {
        if (f_.find(mp + "nextn.eh_proj.weight")) {  // (has_nextn: a block this engine does not run)
          LOG_WRN("--mtp: MTP is not supported for this model (%s), its MTP block is not loaded: plain decoding\n",
                  hp.arch.c_str());
          return;
        }
        LOG_WRN("--mtp: this model file has no MTP block (no blk.N.nextn tensors) and no drafter: plain decoding. A "
                "GGUF with the block drafts (for Qwen, an \"-MTP-GGUF\" repository's file), or --mtp-model a head\n");
      });
    }
  }

  // MoE FFN: the router and the shared-expert gate requantized together to Q8_0 (one GEMM gives both), the shared
  // expert's Q8_0 matrices, and the routed experts' 2-bit codes and bf16 scales as they are in the file.
