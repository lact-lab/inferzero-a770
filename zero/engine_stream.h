// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from (the
// class is the same text), not a header of its own: expert streaming (mixture-of-experts weights read from the SSD into an expert cache).

  // ---------------------------------------------------------------- inferzero expert streaming
  // The RAM tier's room on Windows (PR #100, 2026-11-28): zero/xram_plan.h's pure functions (tested on the host,
  // tests/test_xram_plan.cpp), fed what this engine knows it maps outside the tiers: every GPU's expert staging (made by
  // each GPU's xc_->init, so N times this one's on a split, whichever GPUs have made theirs yet) and a split's sum
  // buffers (max_chunk is set after this: the option's chunk, or the largest any plan picks for a streamed model, 8,192
  // (Inkling 2 on a card with 30 GiB or more), and --min-chunk's if larger, so the estimate errs high; the Researcher's
  // review of c85d0d9: a card's own 8,192 has bigger sum buffers than a default of 4,096 counted).
  // manoreken2's 4 Pro B60s, DeepSeek-V4.1-Flash Q8_K_XL: staging 2,295 MiB a GPU; budget 818 / 4 = 204.5, less 10.2
  // (the sums at 8,192 rows) and a margin of 10.2 (5 %): 184.1 in all, 46.0 a GPU, under the 47 that ran (48 failed); the old "in use, read on
  // GPU 0" was 0.0 there and gave 49.1
  bool pp_shared_ctx() const { return opt.pp_size > 1 && !zrt::D().zctx; }
  // (#219 Part A: this stage's GPU has a context of its own (ARC_PP_XRAM=1, ClRt::isolate_devices), so the host
  //  memory its engine pins counts against Windows' non-local budget once, not once a GPU of the shared context:
  //  the tier's room below and its runtime guard read one GPU's budget with the sum of what every GPU maps)
  bool pp_iso_ctx() const { return opt.pp_size > 1 && zrt::D().zctx_iso; }
  // (x: the cache whose staging counts, the load's when not given; the plan calculator's own, plan_expert_cache)
  uint64_t xram_known_mapped(const XCache* x = nullptr) const {
    if (!x) x = xc_.get();
    const uint64_t chunk = (uint64_t)std::max(opt.chunk > 0 ? opt.chunk : 8192, opt.min_chunk);
    if ((pp_shared_ctx() || pp_iso_ctx()) && !tp_on())
      return (uint64_t)opt.pp_size * ((x ? x->stage_bytes : 0) + (64ull << 20));
    return xram::known_mapped(opt.tp_size, tp_on(), x ? x->stage_bytes : 0, chunk, (uint64_t)hp.n_embd);
  }
  // the layers whose experts go in the expert file (their tensors' prefix, "" for the others)
  std::vector<std::string> expert_prefixes() const {
    std::vector<std::string> pre(hp.n_layer + 1);
    for (int il = 0; il <= hp.n_layer; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      // (an MTP head from a file of its own is not in the model's expert file: its experts are pinned, pin_mtp_experts)
      if (il == hp.n_layer && (mtp_ext_ || mtp_pin_)) continue;
      if (f_.find(p + "ffn_gate_exps.weight") || f_.find(p + "ffn_gate_up_exps.weight")) pre[il] = p;
    }
    return pre;
  }
  // (a layer split's stage: the cache for its own layers' experts, and the MTP block's on the last stage; empty: all)
  // (no drafter: the MTP block is not loaded, so its experts take no cache slots. Before, its record stayed in the
  //  pool plan: Qwen4 (layers 0-23 1.02 MB, 24-39 1.15 MB, MTP 40 1.77 MB) at a 0.84 GiB cache paid a 1.77 MB
  //  pool for the 16 1.15 MB layers (2.38 GiB padding over all experts), and at 2.08 GiB a 256-slot pool of its own)
  std::vector<char> expert_keep() const {
    std::vector<char> keep;
    if (opt.pp_size > 1) {
      const int lb = std::max(0, opt.pp_begin), le = opt.pp_end < 0 ? hp.n_layer : std::min(opt.pp_end, hp.n_layer);
      keep.assign(hp.n_layer + 1, 0);
      for (int il = lb; il < le; ++il) keep[il] = 1;
      keep[hp.n_layer] = pp_last();
    }
    if (!opt.mtp) {
      if (keep.empty()) keep.assign(hp.n_layer + 1, 1);
      keep[hp.n_layer] = 0;
    }
    return keep;
  }
  // (staging records per half: ARC_XSTAGE, default 64 = 8 verification tokens x 8 experts)
  static int xstage_records() { return getenv("ARC_XSTAGE") ? atoi(getenv("ARC_XSTAGE")) : 64; }
  // The RAM tier's size for the experts of x (its expert file's size, this GPU's share of the experts), the line's note
  // in ram_note; sets tier_auto_. open_experts and the plan calculator (plan_expert_cache) take the same size
  uint64_t xram_size(XCache& x, std::string& ram_note) {
    const double ram_gb = opt.expert_ram_gb >= 0 ? opt.expert_ram_gb : getenv("ARC_XRAM_GB") ? atof(getenv("ARC_XRAM_GB")) : -1.0;
    // (the prompt checkpoints' host RAM, opt.ckpt_gb: this GPU's part, left free by the tier below)
    const uint64_t ckpt_rsv = ckpt_reserve();
    uint64_t ram = 0;
    bool tp_sized = false;  // (a split model's automatic size, from its parts below: Windows' cap already applied)
    if (ram_gb > 0 && zrt::integrated()) {
      // (an iGPU never takes the tier, a hand-set size included, 2026-11-27: its GPU memory is that RAM, so pinned
      //  copies of experts it already holds only take RAM from it. A test build that let the laptop's 125H take
      //  ARC_XRAM_GB=64 (14.7 GiB pinned beside 17.4 GiB of GPU buffers on 32 GB) hung the GPU in moe_quant)
      if (!tp_on() || opt.tp_rank == 0)  // (a split model: GPU 0 says it for all)
        zlog::eprintf("inferzero: --expert-ram-gb / ARC_XRAM_GB ignored: an integrated GPU's memory is the RAM already\n");
    } else if (ram_gb > 0) {
      ram = (uint64_t)(ram_gb * 1073741824.0);
      // (a size the user set, more than the RAM free at load less 2 GiB: capped to it, with a line, 2026-12-08.
      //  StealthDrifter's B580 (#133, 32 GB): --expert-ram-gb 7.5 with 6.9 GiB free paged Windows out as the tier
      //  filled (now 4.9); their 8.5 with 11.0 free, the run that stopped their SSD reads, stays as it is (9.0). The
      //  automatic size keeps its own margins. A split model: that over its GPUs. A layer split's stage share is the
      //  engine's own (expert_ram_auto), sized from its budget)
      if (!opt.expert_ram_auto) {
        const int N = tp_on() ? std::max(1, opt.tp_size) : std::max(1, opt.pp_size);
        // (less the prompt checkpoints' RAM, every GPU's part: opt.ckpt_gb)
        const uint64_t avail = plat::ram_available(), floor = (2ull << 30) + ckpt_rsv * (uint64_t)N;
        const uint64_t cap = (avail > floor ? avail - floor : 0) / N;
        if (avail > 0 && ram > cap) {
          if ((!tp_on() || opt.tp_rank == 0) && (opt.pp_size <= 1 || opt.pp_begin <= 0))
            zlog::eprintf("inferzero: --expert-ram-gb / ARC_XRAM_GB %.1f GiB%s asked, %.1f GiB used: the RAM free at "
                          "load (%.1f GiB) less 2 GiB for the system; close programs to free RAM for the asked size "
                          "(#133)\n",
                          ram_gb, N > 1 ? " a GPU" : "", cap / 1073741824.0, avail / 1073741824.0);
          ram = cap;
        }
      }
    } else if (ram_gb < 0 && !zrt::integrated() && tp_on()) {
      // (a split model, sized from its parts since 2026-11-26 (manoreken2's PR #100; the user: "ARC_XRAM_GB= needs to
      //  be filled with the size of experts", "automatic sizing"). 4 Pro B60s, 1 TB of RAM, Windows, DeepSeek-V4.1-Flash
      //  Q8_K_XL (268.95 GiB of experts), --gpus 4 --split tensor: the old caps (32 GiB a GPU, 128 in all) gave an 8K
      //  prompt 63.5 tok/s, ARC_XRAM_GB=47 142.3. Their search: 47 GiB a GPU runs, 48 fails (a hang or out of memory),
      //  each failure at 205.45 GiB of RAM the GPU maps, with Windows' non-local budget at ~818 GiB: 818 / 4 = 204.5. The
      //  pinned host memory of the one context the shards share counts against the budget once per GPU, so all the
      //  shards together get about budget / N, and each GPU that / N.
      //  - each GPU's target: its own share of the experts (file bytes x its experts / n_expert, as xcache.h's fill_tier
      //    counts it), not the whole file;
      //  - Windows: what the context maps in all stays under budget / N, so the tier for all the GPUs is budget / N less
      //    what is mapped already and an 8 GiB margin (pinned staging and buffers made later count too), and each GPU
      //    that / N (the Researcher's review of 77d6ab8: the use comes off after the division; before it, ~50 GiB a GPU
      //    there, 213 against the 204.5 ceiling). On that machine: 204.5 - ~13 - 8 = ~183 in all, ~45.9 a GPU, under the
      //    47 that ran. No fixed 32 / 128 caps there any more;
      //  - Linux: no such budget is known: half the RAM free beyond 16 GiB over the GPUs, at most each GPU's share, and the
      //    old caps (32 GiB a GPU, 128 in all) kept until a Linux run measures the limit (without them 1 TB over 4 GPUs
      //    pins ~268 GiB, never run there; the only measured big-tier failure, on Windows, hung the machine).
      //  Earlier: manoreken2's sweep (issue #4, release .10), ARC_XRAM_GB 0 / 8 / 16 / 32 a GPU, 512-token prompt 14.4 /
      //  14.5 / 15.9 / 23.9 tok/s; 48 and 64 a GPU stopped after loading (release .16). ARC_XRAM_GB / --expert-ram-gb N:
      //  N GiB a GPU, capped below to the room the automatic size has (an iGPU ignores it))
      const int N = std::max(1, opt.tp_size);
      const uint64_t share = hp.n_expert > 0 ? (uint64_t)((double)x.st.file_bytes * x.nloc() / hp.n_expert)
                                             : x.st.file_bytes;
      uint64_t nb = 0, nu = 0;
      if (zrt::video_budget(nb, nu, true)) {
        // (less what the split maps outside the tiers, not only what is in use as GPU 0 reads it: there GPUs 1-3 had not
        //  made their staging yet (manoreken2's logs, "in use 0.0" read before them), and the auto size 49.1 a GPU ran
        //  out of memory or hung where 47 ran; PR #100, 2026-11-28. zero/xram_plan.h room)
        const xram::Room rm = xram::room(nb, nu, xram_known_mapped(&x), N, true);
        ram = std::min<uint64_t>(share, rm.per_gpu);
        char b[360];
        snprintf(b, sizeof b, " (this GPU's share of the experts %.1f GiB; Windows lets the GPUs map %.1f GiB of RAM, / %d "
                              "GPUs as each counts the shared memory: %.1f, less %.1f mapped outside the tiers (%.1f in use) "
                              "and %.1f: %.1f in all, %.1f a GPU; #100)",
                 share / 1073741824.0, nb / 1073741824.0, N, rm.top / 1073741824.0, rm.used / 1073741824.0, nu / 1073741824.0,
                 rm.margin / 1073741824.0, rm.total / 1073741824.0, rm.per_gpu / 1073741824.0);
        ram_note = b;
        tp_sized = true;
      } else {
        const uint64_t keep = 16ull << 30, avail = plat::ram_available();
        const uint64_t cap = std::min<uint64_t>(32ull << 30, (128ull << 30) / N);  // (until Linux's limit is measured)
        ram = avail > keep ? std::min<uint64_t>(std::min(share, cap), (avail - keep) / 2 / N) : 0;
        char b[200];
        snprintf(b, sizeof b, " (this GPU's share of the experts %.1f GiB; half the free RAM beyond 16 GiB over %d GPUs: "
                              "%.1f a GPU; at most %.0f a GPU on Linux for now)", share / 1073741824.0, N,
                 (avail > keep ? (avail - keep) / 2 / N : 0) / 1073741824.0, cap / 1073741824.0);
        ram_note = b;
      }
    } else if (ram_gb < 0 && !zrt::integrated()) {
      // (the free RAM less 16 GiB, or where more: half the free RAM, leaving at least 4 GiB, since 2026-11-22. A
      //  32 GB machine got no tier: StealthDrifter's B580 (#80), the 35B Q3_K_M with 14.09 GB of experts and 6.31 GiB
      //  of them cached, 174 GB from the SSD in 150 s; --expert-ram-gb 7-8: 92 -> 97-98 % of the experts found, an
      //  uncached prompt 94-681 -> 1,358-1,532 tok/s. A machine with more free RAM keeps what it had)
      const uint64_t keep = 16ull << 30, avail = plat::ram_available(), low = 4ull << 30;
      const uint64_t r_big = avail > keep ? avail - keep : 0, r_half = avail > low ? std::min(avail / 2, avail - low) : 0;
      ram = std::max(r_big, r_half) / std::max(1, opt.tp_size);
    }
    // (an automatic size leaves the prompt checkpoints' RAM free (a hand-set one: its cap above), so the tier and they
    //  together stay within the room the size was taken from)
    if ((ram_gb < 0 || opt.expert_ram_auto) && ckpt_rsv > 0) ram = ram > ckpt_rsv ? ram - ckpt_rsv : 0;
    ram = std::min(ram, x.st.file_bytes);
    tier_auto_ = ram_gb < 0 || opt.expert_ram_auto;  // (fit_tier_to_complement shrinks only the engine's own size)
    // (Windows, a discrete card: pinned host memory it copies from counts against what Windows lets the GPU map of
    //  RAM (WDDM's non-local budget, ~half the RAM), on top of what the engine maps already; a tier past it fails the
    //  copies' residency. LukaszBrzyszkiewicz's B70 (#82, 96 GB RAM, Flash Next): a 52.1 GiB tier against a 47.9 GiB
    //  budget, out of memory at the first prompt's copy. The automatic size is capped at the budget less the current
    //  use and 4 GiB; a size given by hand past it is capped to it too, with a line saying so (2026-11-27). Linux
    //  has no such budget)
    // (a split model: the room divided by N twice, as its automatic size above (each GPU counts the shared pinned
    //  memory, #100), so a hand-set size past it warns at the size that failed there, 48 GiB a GPU; one GPU: once)
    if (!zrt::integrated() && ram > 0 && !tp_sized) {
      uint64_t nb = 0, nu = 0;
      const bool pp_shared = pp_shared_ctx();
      // (#219 Part A, isolated contexts: the budget below is the smallest a card has and the use what every GPU maps
      //  (zrt::video_budget_nonlocal_sum), one GPU's budget the split's tiers share undivided, not budget / N)
      const bool pp_iso = pp_iso_ctx() && !tp_on();
      const bool shared_split = tp_on() || pp_shared;
      const int N_split = tp_on() ? std::max(1, opt.tp_size) : (pp_shared ? opt.pp_size : 1);
      // (a budget read as 0: not known, no cap from it)
      // (a split model: GPU 0 says the hand-set cap for all)
      const bool say = (!tp_on() || opt.tp_rank == 0) && (opt.pp_size <= 1 || opt.pp_begin <= 0);
      const double asked = ram_gb > 0 ? ram_gb : ram / 1073741824.0;  // (the size given, before the file's size clipped it)
      const bool has_budget = pp_iso ? (zrt::video_budget_nonlocal_sum(nb, nu) && nb > 0)
                                     : (zrt::video_budget(nb, nu, true) && nb > 0);
      if (has_budget) {
        // (one GPU: the budget less what is mapped and the margin; a split: budget / N less what the split maps and the
        //  margin, / N; zero/xram_plan.h room, as the automatic size above. An isolated-context layer split: one
        //  GPU's budget, the sum of what they all map against it)
        const xram::Room rm = pp_iso ? xram::room(nb, nu, xram_known_mapped(&x), 1, false)
                                     : xram::room(nb, nu, xram_known_mapped(&x), N_split, shared_split);
        // (an isolated split's room is all the stages' together, the sum they map against one budget; a hand-set size
        //  is each stage's share of it)
        const uint64_t room = pp_iso ? (opt.expert_ram_auto ? rm.total : rm.total / (uint64_t)std::max(1, opt.pp_size))
                                     : (pp_shared && opt.expert_ram_auto ? rm.total : rm.per_gpu);
        char b[200];
        // (an automatic size: the engine's own, or a layer split's stage share (opt.expert_ram_auto); a size the user
        //  set is capped in the branch after this one, with its own line. A stage's share was taken for a hand-set one: no cap, and a warning naming
        //  options never given, issue #82's failure on a split; the audit of 2026-11-23)
        const bool auto_size = ram_gb < 0 || opt.expert_ram_auto;
        if (ram > room && auto_size) {
          ram = room;
          snprintf(b, sizeof b, " (capped by what Windows lets the GPU map of RAM: %.1f GiB, %.1f in use)", nb / 1073741824.0,
                   nu / 1073741824.0);
          ram_note = b;
        } else if (ram > room) {
          // (a hand-set size past the room is capped to it since 2026-11-27, not only warned about: manoreken2's serverz
          //  with ARC_XBUF and a hand-set ARC_XRAM_GB hung the GPUs or ran out of memory; his own sweep found 47 GiB a
          //  GPU runs and 48 hangs, the room's edge. The user: the tier as big as possible, safely. Below the room the
          //  hand-set size is used as before)
          if (say)
            zlog::eprintf("inferzero: --expert-ram-gb / ARC_XRAM_GB %.1f GiB a GPU asked, %.1f GiB used: Windows lets the "
                          "GPUs map no more (%.1f GiB, %.1f in use; #82)\n", asked, room / 1073741824.0,
                          nb / 1073741824.0, nu / 1073741824.0);
          ram = room;
        }
      } else if ((shared_split || pp_iso) && ram_gb > 0 && !opt.expert_ram_auto) {
        // (Linux, a split model: no budget is known, so a hand-set size keeps the automatic size's caps, 32 GiB a GPU
        //  and 128 in all, until a Linux run measures the limit; the only measured big-tier failure, on Windows, hung
        //  the machine)
        const int N_cap = pp_iso ? std::max(1, opt.pp_size) : N_split;
        const uint64_t cap = std::min<uint64_t>(32ull << 30, (128ull << 30) / (uint64_t)N_cap);
        if (ram > cap) {
          if (say)
            zlog::eprintf("inferzero: --expert-ram-gb / ARC_XRAM_GB %.1f GiB a GPU asked, %.1f GiB used: the cap while the "
                          "GPUs' map budget is unknown (32 GiB a GPU, 128 in all)\n", asked, cap / 1073741824.0);
          ram = cap;
        }
      }
    }
    return ram;
  }
  // (this GPU's share of the expert file's bytes; the tier as the complement: only where it cannot hold that share)
  uint64_t xtier_share(const XCache& x) const {
    return hp.n_expert > 0 ? (uint64_t)((double)x.st.file_bytes * x.nloc() / hp.n_expert) : x.st.file_bytes;
  }
  static bool xtier_complement_env() {
    static const bool on = !getenv("ARC_XTIER_COMP") || atoi(getenv("ARC_XTIER_COMP")) != 0;
    return on;
  }
  bool xtier_complement(const XCache& x, uint64_t ram) const { return xtier_complement_env() && ram < xtier_share(x); }
  void open_experts() {
    xc_ = std::make_unique<XCache>();
    const std::vector<std::string> pre = expert_prefixes();
    // (the expert types the kernels take, checked before the expert file is written: a BF16 Flash Next wrote its
    //  257.7 GB expert file first, then stopped at its first float matrix (manoreken2, issue #4, 2026-11-17))
    if (hp.moe_std)
      for (const std::string& p : pre) {
        if (p.empty()) continue;
        for (const char* n : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_up_exps.weight"}) {
          const GgufTensor* t = f_.find(p + n);
          // (Inkling 2: its BF16 experts written as Q8_0 records, ExpertStore::float_to_q8, docs/inkling2.md I1.7)
          if (t && !is_w8_type(t->type) && !(hp.inkling && ExpertStore::is_float_type(t->type)))
            throw std::runtime_error("unsupported expert tensor " + t->name + " (" + ggml_type_name(t->type) +
                                     "): the experts run in a quantized type only (Q8_0 is close to the unquantized model)");
        }
      }
    xc_->st.float_to_q8 = hp.inkling;
    // (Qwen4 with --mtp-model: its own block's layer left out above, so an expert file of its own, ExpertStore::fp_extra)
    if (mtp_own_) xc_->st.fp_extra = "the MTP head of " + std::filesystem::path(mtp_file_->path).filename().string();
    xc_->st.open_or_build(f_, path_, pre, hp.n_expert);
    const std::vector<char> keep = expert_keep();
    xc_->init(hp.n_layer + 1, hp.n_expert, xstage_records(), keep.empty() ? nullptr : &keep);
    if (tp_moe()) xc_->set_range((int)tpe_.first, (int)tpe_.second);  // (multi-GPU: this GPU's experts only)
    // (the deep prefetch of a prompt chunk's experts off for Inkling 2 where the kind's default says so,
    //  gemm::GpuDefaults::xdeep_off_ink; ARC_XDEEP_MIN still sets the threshold)
    if (hp.inkling && gemm_defaults().xdeep_off_ink) xc_->deep_min = INT_MAX;
    if (xc_->st.built)
      zlog::eprintf("inferzero: expert file written in %.1f s\n", xc_->st.build_ms / 1000);
    // (--expert-ram-gb when given, else ARC_XRAM_GB, else automatic: the option wins since 2026-11-22, as --npu and
    //  --precise do over their variables; the variable overrode it before, the repair list A3)
    std::string ram_note;
    const uint64_t ram = xram_size(*xc_, ram_note);
    if (ram >= (1ull << 30)) {
      // (pinned host memory of the context: every GPU of a split model copies from it)
      // The runtime guard (PR #100, 2026-11-28): before each 1 GiB piece, the RAM the GPU maps now (Windows' non-local
      // usage, the memory line's "RAM the GPU maps") against budget / N less min(4 GiB, a tenth): a piece past it is
      // refused and the tier stays the size it reached, one line saying so. The tier fills during the run, so a size
      // set too big (by the estimate above, or by hand) costs speed, not a crash: manoreken2's 4 B60s ran out of memory
      // or hung at 204.5-205.5 GiB mapped with the tier at 49.1 GiB a GPU. Linux: no budget known, no guard
      const int Ng = tp_on() ? std::max(1, opt.tp_size) : (pp_shared_ctx() ? opt.pp_size : 1);
      auto pinned = std::make_shared<std::atomic<uint64_t>>(0);
      // (a split: each GPU's tier stops on its own, its line names it)
      const int rank = tp_on() ? opt.tp_rank : (opt.pp_size > 1 ? zrt::D().index : -1);
      // (#219 Part A: an isolated-context split reads what every GPU maps against the smallest budget a card has, so
      //  the guard holds whatever the driver counts, with no startup probe; the shared-context guard below as before)
      const bool pp_iso = pp_iso_ctx() && !tp_on();
      // (the decision itself: zero/xram_plan.h may_take, tested on the host, tests/test_xram_plan.cpp)
      xc_->st.ram_alloc = [zc = xc_->zc, Ng, rank, pp_iso, pinned,
                           said = std::make_shared<std::atomic<bool>>(false)](size_t n) -> char* {
        // (the check and the allocation one step for the whole process: a split's GPUs fill their tiers on threads of
        //  their own, and N pieces passing the same check together are N GiB, the guard's whole margin on 4 GPUs; the
        //  Researcher's review of c85d0d9; one mutex for the process, xram::take_mutex; a 1 GiB host allocation now and
        //  then need not run in parallel)
        // (zero/xram_plan.h guarded_alloc: the read, the decision, the allocation and the count under its mutex)
        auto alloc = [&](uint64_t m) -> void* {
          ze_host_mem_alloc_desc_t hd{ZE_STYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
          void* q = nullptr;
          if (zeMemAllocHost(zc, &hd, m, 4096, &q) != 0) return nullptr;
          *pinned += m;
          return q;
        };
        bool stop = false;
        uint64_t nb = 0, nu = 0;
        void* p = pp_iso ? xram::guarded_alloc(
                              [](uint64_t& b, uint64_t& u) { return zrt::video_budget_nonlocal_sum(b, u); }, alloc, 1,
                              false, n, &stop, &nb, &nu)
                         : xram::guarded_alloc([](uint64_t& b, uint64_t& u) { return zrt::video_budget(b, u, true); },
                                               alloc, Ng, Ng > 1, n, &stop, &nb, &nu);
        if (stop && !said->exchange(true)) {
          if (pp_iso)
            // (the smallest budget over the cards, the use what they all map together)
            zlog::eprintf("inferzero: the RAM tier of GPU %d stopped at %.1f GiB: Windows lets the GPUs map %.1f GiB "
                          "of RAM, %.1f in use across all GPUs (a piece more would pass it less %.1f)\n",
                          rank, pinned->load() / 1073741824.0, nb / 1073741824.0, nu / 1073741824.0,
                          xram::guard_margin(nb) / 1073741824.0);
          else
            zlog::eprintf("inferzero: the RAM tier%s stopped at %.1f GiB: Windows lets the GPU%s map %.1f GiB "
                          "of RAM%s, %.1f in use (a piece more would pass it less %.1f)\n",
                          rank >= 0 ? (" of GPU " + std::to_string(rank)).c_str() : "",
                          pinned->load() / 1073741824.0, Ng > 1 ? "s" : "", nb / 1073741824.0,
                          Ng > 1 ? (" (/ " + std::to_string(Ng) + ")").c_str() : "",
                          nu / 1073741824.0, xram::guard_margin(nb / (uint64_t)Ng) / 1073741824.0);
        }
        return (char*)p;
      };
      xc_->st.ram_free = [zc = xc_->zc](char* p) { zrt::mem_free(zc, p); };
      xc_->st.set_ram(ram);
      // (ARC_XTIER_COMP, issue #133: the tier holds what the GPU's cache does not, ExpertStore::complement. The default
      //  wherever there is a tier (discrete cards; iGPUs have none) since 2026-12-04: three owners' runs read 60-97 %
      //  less from the SSD (CHANGELOG); =0 the old tier. Only where the tier alone cannot hold this GPU's share of the
      //  experts: where it can, the cache's fill at load puts every expert in it already, xcache.h warm)
      const uint64_t share = xtier_share(*xc_);
      xc_->st.set_complement(xtier_complement(*xc_, ram));
      if (XCache::xhost_env() && xc_->st.complement())
        zlog::eprintf("inferzero: warning: ARC_XHOST=1 ignored: it needs a RAM tier that holds every expert, "
                      "ARC_XRAM_GB=%d or more here, with ARC_XTIER_COMP=0 ARC_XRAM_FILL=1\n", (int)(share >> 30) + 1);
      zlog::eprintf("inferzero: experts read from the SSD are also kept in RAM, up to %.1f GiB%s%s\n", ram / 1073741824.0,
                    ram_note.c_str(),
                    xc_->st.complement() ? " (the experts the GPU's cache does not hold; ARC_XTIER_COMP=0: the ones read first)"
                                         : "");
    }
  }
  // The tier in complement mode against what it is for, once the GPU's cache is sized (2026-12-08, #133): the experts
  // the cache does not hold, in the bytes they take in the tier (a slot each where the sizes share one,
  // ExpertStore::tier_bytes: their own bytes would leave it ~4-5 % short on a mixed file), and room to pack them
  // (gaps between records of several sizes; records copied in but not yet published, or freed but not yet given back:
  // StealthDrifter's B580 showed ~0.4 GB waiting on a 6.85 GiB complement), xram::pack_room. An automatic size above
  // that is lowered to it: RAM the tier would never use stays the system's; one below it grows towards it
  // (xram::grow). A size the user set is kept.
  // Where the tier is short of it, one line says by how much: those experts are read from the SSD. A tier that holds
  // every expert (not complement mode: the cache's fill at load puts them all in) is left as it is
  bool tier_auto_ = false;  // (the tier's size is the engine's own, not --expert-ram-gb / ARC_XRAM_GB)
 public:
  // (a layer split's stage loop, zero/mgpu/engine_pp.h: whether this engine streams experts, and the RAM tier it kept)
  bool has_expert_stream() const { return xc_ != nullptr; }
  uint64_t ram_tier_cap_bytes() const { return xc_ ? xc_->st.ram_capacity() : 0; }
 private:
  void fit_tier_to_complement(XCache& x) {
    ExpertStore& st = x.st;
    x.xh_auto_ = false;  // (ARC_XHOST unset: =2 only where the tier is found to hold every expert the cache lacks)
    if (!st.ram_cap()) return;
    const double GiB = 1073741824.0;
    const bool say = !tp_on() || opt.tp_rank == 0;  // (a split model: GPU 0 speaks for all, its own figures)
    // (a layer split's stage, its automatic tier (#219): where every pool has slots for all of its layers' experts,
    //  the tier is lowered to none so its offer stays free for the stages after it, engine_pp.h's carry-forward. If
    //  the cache shrinks later for an encoder or on OOM, dropped experts read from the SSD instead of a 1 GiB tier;
    //  giving the RAM to the next stage is still the better trade)
    if (opt.pp_size > 1 && tier_auto_) {
      bool all_fit = true;
      for (size_t p = 0; p < x.pools.size(); ++p) {
        int64_t want = 0;
        for (size_t l = 0; l < x.lrec.size() && l < x.pool_of.size(); ++l)
          if (x.pool_of[l] == (int)p && x.lrec[l]) want += x.nloc();
        if (x.pools[p].n < want) { all_fit = false; break; }
      }
      if (all_fit) {
        if (say)
          zlog::eprintf("inferzero: the RAM tier lowered from %.1f to 0.0 GiB: the GPU's cache holds all of its "
                        "experts\n", st.ram_cap() / GiB);
        st.set_ram(0);
        return;
      }
    }
    if (!st.complement()) return;
    const uint64_t all = x.all_bytes(), cached = x.cache_real_bytes();
    uint64_t comp = all > cached ? all - cached : 0;
    if (st.slot()) {  // (the experts left out, at the mean record, each in a slot)
      uint64_t n = 0;
      for (uint64_t r : x.lrec) n += r ? (uint64_t)x.nloc() : 0;
      if (n && all) comp = (uint64_t)((double)comp / ((double)all / n) * st.slot());
    }
    const uint64_t need = comp + xram::pack_room(comp);
    // (an automatic size short of that grows towards it, 2026-12-17: it starts from half the free RAM before the
    //  cache's size is known. StealthDrifter's B580 (#133), 12.5 GB free: 6.1 GiB, 7.05 GB read from the SSD a
    //  request; 8.0 set by hand: 0.22 GB. One GPU: a split's GPUs share the RAM, their sizes come from its own plan)
    if (tier_auto_ && !tp_on() && opt.pp_size <= 1 && st.ram_cap() < need) {
      uint64_t nb = 0, nu = 0;
      const bool win = zrt::video_budget(nb, nu, true) && nb > 0;
      // (1 byte: Windows has no room left; 0 would be "not known")
      const uint64_t room =
          win ? std::max<uint64_t>(1, xram::room(nb, nu, xram_known_mapped(&x), 1, false).per_gpu) : 0;
      const uint64_t was = st.ram_cap();
      // (4 GiB left free, as the other automatic sizes: the server keeps a prompt in RAM only above 2 GiB free)
      const uint64_t to = xram::grow(was, need, plat::ram_available(), (4ull << 30) + ckpt_reserve(), room);
      if (to > was) {
        st.set_ram(to);
        zlog::eprintf("inferzero: the RAM tier raised from %.1f to %.1f GiB, towards the experts the GPU's cache does "
                      "not hold (%.1f GiB), leaving the system at least 4 GiB\n", was / GiB, to / GiB, comp / GiB);
      }
    }
    if (tier_auto_ && st.ram_cap() > need) {
      if (say)
        zlog::eprintf("inferzero: the RAM tier lowered from %.1f to %.1f GiB%s: the experts the GPU's cache does not hold "
                      "(%.1f GiB) and room to pack them\n", st.ram_cap() / GiB, need / GiB, tp_on() ? " a GPU" : "",
                      comp / GiB);
      st.set_ram(need);
    } else if (st.ram_cap() < need && say) {
      zlog::eprintf("inferzero: the RAM tier (%.1f GiB%s) is %.1f GiB short of the experts the GPU's cache does not hold "
                    "(%.1f GiB) and room to pack them: the rest are read from the SSD\n", st.ram_cap() / GiB,
                    tp_on() ? " a GPU" : "", (need - st.ram_cap()) / GiB, comp / GiB);
    }
    x.xh_auto_ = !zrt::integrated() && st.ram_cap() >= need && !gemm_defaults().xhost_auto_off;
  }
  // ARC_XBUF not set (2026-11-27, the user: "only when needed then, like in manoreken2's DeepSeek"): the expert file is
  // read through the OS file cache when the GPU's expert cache and the RAM tier cannot hold every expert, and the RAM
  // free after the tier and an 8 GiB margin is at least 16 GiB (room for a useful part of the rest). There a miss of
  // both costs a file-cache hit, not an SSD read: DeepSeek-V4.1-Flash on 4 Pro B60s (manoreken2, PR #100), an 8K
  // prompt 64 -> 96 tok/s, generation -3 %. Where they hold every expert it gains nothing and holds the records twice
  // (hansong80's 2 x A770 with the 35B, A B B A: the same speed once warm), so it stays off. A split model: each GPU
  // decides for its own experts against its own cache and tier (the same shares: the decision of the sums), the free
  // RAM less every GPU's tier; one line for all. ARC_XBUF=1 / 0: on / off whatever the rule says
  void xbuf_auto() {
    const double GiB = 1073741824.0;
    ExpertStore& st = xc_->st;
    const int forced = ExpertStore::xbuf_forced();
    const int N = tp_on() ? std::max(1, opt.tp_size) : 1;
    // (held: the experts the cache holds, its padding left out (issue #133), and the tier)
    const uint64_t all = xc_->all_bytes(), held = xc_->cache_real_bytes() + st.ram_cap();
    const double free_ram = (double)plat::ram_available(), after = free_ram - (double)st.ram_cap() * N - 8.0 * GiB;
    // (the rule on discrete cards only, as the tier: an iGPU's cache is that RAM already, and the rule untested there;
    //  ARC_XBUF=1 still forces it. The Researcher's review)
    const bool on = forced >= 0 ? forced == 1 : !zrt::integrated() && all > held && after >= 16.0 * GiB;
    if (on) st.reopen_buffered();
    // (one line a load: the engine of GPU 0 of a split model and the first stage of a layer split says it, so a second
    //  model loaded in the same process (serverz's model menu) says its own; the Researcher's review of 697b21c)
    if ((tp_on() && opt.tp_rank != 0) || (opt.pp_size > 1 && opt.pp_begin > 0)) return;
    const char* how = on ? "reads through the OS file cache" : "reads unbuffered";
    if (forced >= 0)
      zlog::eprintf("inferzero: expert file %s (ARC_XBUF=%d)\n", how, forced);
    else
      zlog::eprintf("inferzero: expert file %.1f GiB, GPU cache + RAM tier %.1f GiB, free RAM %.1f GiB: %s (ARC_XBUF=%d: %s)\n",
                    all * (double)N / GiB, held * (double)N / GiB, free_ram / GiB, how, on ? 0 : 1, on ? "off" : "on");
  }
  // A Linux iGPU's expert cache within the RAM available when it is allocated (2026-12-07, #127). The share counts the
  // RAM available at load (igpu_share); this reads it again with the model's buffers allocated, so RAM that other
  // programs took since, or that the driver still keeps from a run before, shrinks the cache instead of leaving the
  // system short while it fills. tof06's 140T lost the GPU twice with the cache filling the share. Every way the
  // cache is sized (--expert-cache-gb / -pct, ARC_XCACHE_GB, automatic) is held to it, and a load where not even one
  // layer's experts fit stops with the figures. Linux iGPUs only (Windows' share is pageable and stays as it was);
  // ARC_IGPU_RAM_CHECK=0 turns it off.
  // (say: false for a size only asked about, expert_cache_share: no line, no refusal)
  uint64_t igpu_cache_ram_check(uint64_t want, [[maybe_unused]] bool say, [[maybe_unused]] const XCache& x) {
#ifdef _WIN32
    return want;
#else
    static const bool on = !getenv("ARC_IGPU_RAM_CHECK") || atoi(getenv("ARC_IGPU_RAM_CHECK")) != 0;
    if (!on || !zrt::integrated() || (opt.dry && !opt.plan) || tp_on() || opt.pp_size > 1) return want;
    const double GiB = 1073741824.0;
    const uint64_t ram = plat::ram_total(), at_load = ram_at_load(), now = plat::ram_available();
    // (what comes beside the cache: its staging, the 0.1 GiB of kernels and host side, the server's snapshots, the
    //  caller's encoder room, as the automatic plan counts them)
    const uint64_t beside = x.stage_bytes + (uint64_t)(0.1 * GiB) + snapshot_bytes() * std::max(opt.slots, 1) +
                            opt.stream_reserve;
    const uint64_t room = igpu::cache_room(ram, at_load, now, gpu_bytes, beside);
    if (room == 0 || want <= room) return want;
    if (!say) return room;
    const uint64_t least = x.min_bytes();
    if (room < least) {
      char s[600];
      snprintf(s, sizeof s,
               "not enough RAM for the expert cache on this integrated GPU: %.2f GiB of RAM available now (%.2f at load), "
               "%.2f GiB kept for the system, the model's buffers %.2f GiB; the cache needs at least %.2f GiB. Close other "
               "programs, or run echo 2 | sudo tee /proc/sys/vm/drop_caches if a run before kept its memory, or lower "
               "--ctx (ARC_IGPU_RAM_CHECK=0 skips this check)",
               now / GiB, at_load / GiB, igpu::avail_floor(ram) / GiB, gpu_bytes / GiB, least / GiB);
      throw std::runtime_error(s);
    }
    zlog::eprintf("inferzero: expert cache %.2f -> %.2f GiB: %.2f GiB of RAM available now (%.2f at load), less %.2f GiB "
                  "kept for the system (ARC_IGPU_RAM_CHECK=0: as planned)\n", want / GiB, room / GiB, now / GiB,
                  at_load / GiB, igpu::avail_floor(ram) / GiB);
    return room;
#endif
  }
  // the share of the experts the cache, sized now, has slots for (asked before the segments' buffer: engine_prompt.h)
  double expert_cache_share(const XCache& x) {
    const size_t room = xroom_;
    const double share = x.share_of(std::max(expert_cache_want(false, x), x.min_bytes()));
    xroom_ = room;
    return share;
  }
  // the expert staging takes the GPU's own memory: an iGPU, whose host USM is its memory; a discrete card's is system
  // RAM (expert_cache_want). ARC_XSTAGE_VRAM=1 counts it on a discrete card too, as before 2026-12-15 (#131)
  static bool xstage_vram_env() {
    static const bool on = getenv("ARC_XSTAGE_VRAM") && atoi(getenv("ARC_XSTAGE_VRAM")) != 0;
    return on;
  }
  bool stage_on_card() const { return zrt::integrated() || xstage_vram_env(); }
  // what the automatic cache size leaves beside the cache on the GPU: the staging where it is on the card, and 0.1 GiB
  // for kernels and the host side (expert_cache_want; a dry load's floor, expert_floor_bytes)
  uint64_t expert_beside_bytes(const XCache& x) const {
    return (stage_on_card() ? x.stage_bytes : 0) + (uint64_t)(0.1 * 1073741824.0);
  }
  // the expert cache's bytes with what is allocated now (say: its lines on stderr)
  uint64_t expert_cache_want(bool say, const XCache& x) {
    const double GiB = 1073741824.0;
    const uint64_t all = x.all_bytes();
    uint64_t want;
    // (--expert-cache-gb, then --expert-cache-pct, then ARC_XCACHE_GB, then automatic: the options win since
    //  2026-11-22; ARC_XCACHE_GB overrode both before, the repair list A3)
    const char* env_gb = getenv("ARC_XCACHE_GB");
    if (opt.expert_cache_gb > 0) {
      want = (uint64_t)(opt.expert_cache_gb * GiB);
    } else if (opt.expert_cache_pct > 0) {
      want = (uint64_t)(all * std::min(opt.expert_cache_pct, 100.0) / 100);
    } else if (env_gb) {
      want = (uint64_t)(atof(env_gb) * GiB);
    } else {
      // the whole process (weights, buffers, transient area, cache) within the GPU share Windows gives the iGPU, less
      // driver_slack() for the driver: the share is the user's setting, the rest of the RAM what they leave to Windows
      // (the user's rule since 2026-10-22; before: also RAM - a 14 GB Windows reserve, which held a 20.4 GiB share to
      // 17.7). (With 1.13 GiB left a kernel launch once failed with out of device memory, 35B at 262K.)
      // (device_mem(): this engine's GPU (a layer split's stage, not the thread's default) and ARC_GPU_MEM_GB, as the fit
      //  checks; zrt::D().global_mem ignored the cap, the audit of 2026-11-23)
      const uint64_t share = device_mem(), slack = (uint64_t)driver_slack();
      uint64_t limit = share > slack ? share - slack : 0;
      // (ARC_TP_SIM: every shard or layer-split stage on GPU 0, each with its part of the memory)
      if (getenv("ARC_TP_SIM") && atoi(getenv("ARC_TP_SIM")) != 0) {
        if (tp_on()) limit /= opt.tp_size;
        else if (opt.pp_size > 1) limit /= opt.pp_size;
      }
      // (+ kernels and host side, the server's state snapshots, and what the caller keeps for its encoders)
      // (a split model: also the sum buffers its first pass allocates, tp_part_ f32, the f16 rows and the add buffer,
      //  ~max_chunk x n_embd x 10 bytes; a dry load counted them (engine.h), a real one did not, and the cache took
      //  their room: DeepSeek-V4.1 over 4 B60s, 262K, the cache planned to 0.01 GiB of the limit, the engine's memory
      //  then 20.48 -> 20.53 GiB on the first prompt and a launch out of device memory, issue #4, 2026-11-14)
      const uint64_t tp_sums = tp_on() ? (uint64_t)max_chunk * (uint64_t)hp.n_embd * 10 : 0;
      // (the expert staging is host USM (xcache.h init: zrt::host_alloc, zeMemAllocHost): the GPU's own memory only
      //  on an iGPU. On a discrete card it is system RAM, which the RAM tier's plan counts (xram_known_mapped) and
      //  the card's room does not: until 2026-12-15 it was taken from the cache here too, from October's iGPU-only
      //  engine. The 122B IQ2_XXS over 4 B50s: 1,224 MiB of staging a card, 4.8 GiB of expert cache in all
      //  (catduckgnaf, #131). ARC_XSTAGE_VRAM=1: counted on the card as before)
      const uint64_t beside = expert_beside_bytes(x);
      const uint64_t used = gpu_bytes + beside + snapshot_bytes() * std::max(opt.slots, 1) + opt.stream_reserve +
                            tp_sums;
      want = limit > used ? limit - used : 0;
      xroom_ = beside;  // (the room left beside the cache: the server's memory line)
      // (a discrete card on Windows, 2026-12-07, #125: the cache at most what the WDDM budget leaves now, after what this
      //  process keeps on the card (the model's buffers, the driver's own; the engine's count if larger: a buffer not
      //  yet written may not be resident yet), what is still to come beside the cache, and the driver's slack. Read here,
      //  with the model's buffers allocated: device_mem's budget of the load's start knows the budget, not the use)
      std::string wnote;
      uint64_t wb = 0, wu = 0;
      if (wddm_room(wb, wu)) {
        const uint64_t need = std::max<uint64_t>(wu, gpu_bytes) + (used - gpu_bytes) + slack;
        const uint64_t room = wb > need ? wb - need : 0;
        char s[400];
        snprintf(s, sizeof s, "; Windows budget %.2f GiB, in use %.2f GiB (\"%s\"): the cache at most %.2f GiB", wb / GiB,
                 wu / GiB, wddm_name_.c_str(), room / GiB);
        wnote = s;
        want = std::min(want, room);
      }
      if (say)
        zlog::eprintf("inferzero: memory limit %.2f GiB (GPU share %.2f - %.1f for the driver), model + buffers %.2f GiB%s\n",
                limit / GiB, share / GiB, driver_slack() / GiB, used / GiB, wnote.c_str());
    }
    want = std::min(want, all);  // (a layer split's stage: all_bytes() counts its own layers' experts, open_experts)
    return igpu_cache_ram_check(want, say, x);
  }
  // the segments' buffer, where the cache without it holds few enough of the experts (the load's cache, or the plan's)
  void lm_late_step(const XCache& x) {
    if (lm_late()) {
      lm_share_ = expert_cache_share(x);
      by_chunk_ = lm_off_ = lm_share_ > kLayersShare;
      const size_t g0 = gpu_bytes;
      if (!lm_off_) alloc_lm_stream();
      mem_bufs_ += gpu_bytes - g0;
    }
  }
  // The plan calculator's expert cache (opt.plan, a dry load: serverz --plan-for). The load's own steps on a cache that
  // is only planned: the expert file's layout from the GGUF (ExpertStore::layout, no file read), the record sizes and
  // the first pools (XCache::plan, nothing allocated), the RAM tier's size (xram_size), the segments' buffer
  // (lm_late_step), the cache's size (expert_cache_want) and its pools (xpools::choose, as set_cache).
 public:  // (read by serverz --plan-for, tools/server_plan.h)
  struct PlanReport {
    bool experts = false;     // (streamed experts: the fields below are set)
    uint64_t before = 0;      // (the GPU bytes the load takes before the cache)
    uint64_t cache = 0, all = 0, stage = 0, ram_tier = 0;
    std::string ram_note;
    bool complement = false, tier_scan = true;  // (the tier's mode: ExpertStore::complement, XCache::tier_scan)
    std::vector<uint64_t> lrec;
    int nloc = 0;
    xpools::Plan pools;
  } plan_;
 private:
  // an expert cache's layout, record sizes and first pools, nothing read or allocated (the plan calculator's cache,
  // and the floor a dry load counts, expert_floor_bytes)
  void plan_cache_layout(XCache& x) {
    x.st.n_expert = hp.n_expert;
    x.st.float_to_q8 = hp.inkling;
    x.st.layout(f_, expert_prefixes());
    const std::vector<char> keep = expert_keep();
    x.plan(hp.n_layer + 1, hp.n_expert, xstage_records(), keep.empty() ? nullptr : &keep);
    if (tp_moe()) x.set_range((int)tpe_.first, (int)tpe_.second);
  }
  // the least the load's expert cache takes whatever room is left, one layer's experts in each pool (XCache::min_bytes,
  // size_expert_cache), with what the load keeps beside it (expert_beside_bytes): at the floor the cache cannot give
  // that room back, so it comes on top (0.02-0.10 GiB past the card in the 2026-12-20 plans without it)
  uint64_t expert_floor_bytes() {
    XCache x;
    plan_cache_layout(x);
    return x.min_bytes() + expert_beside_bytes(x);
  }
  void plan_expert_cache() {
    XCache x;
    plan_cache_layout(x);
    const uint64_t ram = xram_size(x, plan_.ram_note);
    if (ram >= (1ull << 30)) {  // (as open_experts: the tier's table only, no RAM taken: its records come as it fills)
      x.st.set_ram(ram);
      x.st.set_complement(xtier_complement(x, ram));
    }
    lm_late_step(x);
    plan_.before = gpu_bytes;
    const uint64_t want = std::max<uint64_t>(expert_cache_want(false, x), x.min_bytes());
    // (set_cache's pools and cache_bytes, without their memory: more than two record sizes take the plan's pools)
    plan_.pools = xpools::choose(x.lrec, x.nloc(), want);
    if (xpools::sizes(x.lrec).size() > 2) x.use(plan_.pools);
    plan_.cache = 0;
    for (size_t p = 0; p < x.pools.size(); ++p) {
      x.pools[p].n = plan_.pools.n[p];
      plan_.cache += (uint64_t)x.pools[p].n * x.pools[p].rec;
    }
    x.cache_bytes = plan_.cache;
    fit_tier_to_complement(x);  // (reads the pools' slots: cache_real_bytes)
    plan_.ram_tier = x.st.ram_cap();
    plan_.complement = x.st.complement(), plan_.tier_scan = XCache::tier_scan();
    plan_.all = x.all_bytes(), plan_.stage = x.stage_bytes, plan_.lrec = x.lrec, plan_.nloc = x.nloc();
    plan_.experts = true;
  }
  void size_expert_cache() {
    const double GiB = 1073741824.0;
    const uint64_t all = xc_->all_bytes();
    uint64_t want = expert_cache_want(true, *xc_);
    // at least one layer's worth of slots per pool (the experts of a few verification tokens must fit)
    want = std::max<uint64_t>(want, xc_->min_bytes());
    xc_->set_cache(want);
    gpu_bytes += xc_->cache_bytes;
    // (out of device memory shrinks this cache: XCache::shrink_this_gpu; a split model's shards are on GPUs of
    //  their own, each cache registered with its shard's GPU)
    // (a one-GPU engine's cache registered for its GPU too: a split model left after a fault keeps its entries, and
    //  GPU 0's hook found that dead shard's cache before active(); audit 2026-11-14)
    if (!tp_on()) XCache::active() = xc_.get();
    XCache::on_gpu(&zrt::D(), xc_.get());
    XCache::install_hook();
    // fill the cache before the first request: the experts the last run had cached (or the first of every layer)
    // (multi-GPU: one state per GPU of the split, for its experts)
    xc_->state_path = xc_->st.path.substr(0, xc_->st.path.size() - 8) +
                      (tp_moe() ? ".gpu" + std::to_string(opt.tp_rank) + "of" + std::to_string(opt.tp_size) : std::string()) +
                      (opt.pp_size > 1 ? ".layers" + std::to_string(std::max(0, opt.pp_begin)) + "-" + std::to_string(opt.pp_end) : std::string()) +
                      ".lru";
    fit_tier_to_complement(*xc_);
    if (XCache::xhost_mode() < 0 && xc_->xhost_hyb() && (!tp_on() || opt.tp_rank == 0))
      zlog::eprintf("inferzero: experts in the RAM tier read in place on their first use (ARC_XHOST=2): the tier holds "
                    "every expert the GPU's cache does not; ARC_XHOST=0 turns it off\n");
    if (XCache::xhost_mode() == 2 && (!tp_on() || opt.tp_rank == 0)) {
      if (xc_->xhost_hyb())
        zlog::eprintf("inferzero: ARC_XHOST=2: hybrid RAM-tier zero-copy reads active in complement mode\n");
      else if (!xc_->st.ram_capacity())
        zlog::eprintf("inferzero: warning: ARC_XHOST=2 ignored: no RAM tier available\n");
      else
        zlog::eprintf("inferzero: warning: ARC_XHOST=2 ignored: complement mode is off "
                      "(use ARC_XHOST=1 when the RAM tier holds every expert)\n");
    }
    xbuf_auto();  // (the expert file through the OS file cache where the cache and the tier cannot hold every expert)
    if (!getenv("ARC_XWARM") || atoi(getenv("ARC_XWARM")) != 0) {
      // (each GPU of a split checks the free RAM for itself, so the others' next 1 GiB pieces are left free too)
      const uint64_t gpus = tp_on() ? std::max(1, opt.tp_size) : 1;
      xc_->tier_floor = (4ull << 30) + ckpt_reserve() * gpus + ((gpus - 1) << 30);
      xc_->warm();
      zlog::eprintf("inferzero: cache filled from the SSD: %.2f GB in %.1f s\n", xc_->warm_bytes / 1e9, xc_->warm_ms / 1000);
    }
    zrt::print_memory();
    // (where the staging counts: a discrete card's in host memory, beside the cache; ARC_XSTAGE_VRAM=1 on the card's)
    const char* stage_at = zrt::integrated()  ? ""
                           : xstage_vram_env() ? " counted on the GPU (ARC_XSTAGE_VRAM=1)"
                                               : " in host memory";
    zlog::eprintf("inferzero: expert cache %.2f GiB (%.0f %% of %.2f GiB experts, %d slots), staging %.0f MiB%s, "
                  "file %s\n",
            xc_->cache_bytes / GiB, 100.0 * xc_->cache_bytes / all, all / GiB, xc_->slots(), xc_->stage_bytes / 1048576.0,
            stage_at, xc_->st.path.c_str());
    note_load_memory();
    xcache_placement_check();
  }
  // (2026-11-23, #45: a discrete card nearly full of buffers can get part of a large allocation placed in system memory
  //  by the driver without an error. hansong80's A770 under Windows, the 35B with 14.6 GiB of buffers on 16 GB:
  //  generation alternated run to run, 43.7 against 23.2 tok/s, "weights read" 106 against 56 GB/s, the same load
  //  lines. Each 1 GiB piece of the expert cache is read here once, 64 MB of it, timed: the card's own memory reads
  //  186 GB/s or more (the A380 and up), PCIe ~20-30, so a piece under 64 GB/s is in system memory, and the run says
  //  how much, and what keeps it on the card. Discrete cards only, ~1 ms a GiB; ARC_XPLACE=0 skips it, =2 prints each
  //  piece's rate)
  static int xplace_mode() {
    static const int mode = getenv("ARC_XPLACE") ? atoi(getenv("ARC_XPLACE")) : 1;
    return mode;
  }
  // (a rate that means system memory: on a discrete card under 64 GB/s (its own memory reads 186 or more); on an iGPU
  //  (ARC_XPLACE=2, tests: all its memory is RAM, ~60-120 GB/s) under half the fastest one seen)
  static bool placement_slow(double gbs, double top) {
    return zrt::integrated() ? gbs < 0.5 * top : gbs < 64;
  }
  // (one device allocation's read rate, GB/s: up to 64 MB of it from ptr, the best of two timed reads after a warm-up;
  //  0 for one too small to time, under 16 MB)
  double placement_rate(cl_kernel k, cl_mem o, void* ptr, size_t size) {
    const size_t bytes = std::min<size_t>(size, (size_t)64 << 20) / 2048 * 2048;
    if (bytes < ((size_t)16 << 20)) return 0;  // (a small one: the launch's own cost would hide the rate)
    const size_t groups = std::max<size_t>(64, (size_t)std::max<uint32_t>(zrt::hw_threads(), 1024) * 4 / 16);
    int n = (int)(bytes / 4);
    double best = 1e30;
    for (int r = 0; r < 3; ++r) {
      set_args(k, 0, ptr, o, n);
      size_t gws[1] = {groups * 256}, lws[1] = {256};
      clFinish(cl_.queue);
      const auto t0 = std::chrono::steady_clock::now();
      run("xcache_place", k, 1, gws, lws);
      clFinish(cl_.queue);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (r > 0) best = std::min(best, ms);  // (the first: warm-up)
    }
    return bytes / 1e6 / best;
  }
  // (2026-11-23, #93: lact-lab's two A770s under Windows, the 35B at 4K 193 tok/s with gdn_recur 2,375 ms against
  //  ~200 on skipzx-lab's: not only the expert cache in system memory, the model's own buffers too. The same read for
  //  the engine's allocations of 64 MB or more (weights, the KV cache, the DeltaNet state, the work buffers), after
  //  everything is allocated. Discrete cards; ARC_XPLACE=0 skips it, =2 prints each one (also on an iGPU: tests))
  void buffers_placement_check() {
    const int mode = xplace_mode();
    // (not with gemm_check's load without the matrices: they are what it would time, and they have no memory)
    if (mode == 0 || (zrt::integrated() && mode < 2) || opt.dry || opt.no_weights) return;
    cl_kernel k = cl_.kernel(rd_prog(), "rd_block");
    struct Rel { cl_kernel k; ~Rel() { clReleaseKernel(k); } } rel{k};
    cl_mem o = buf(64);
    struct FreeO { Engine& e; cl_mem o; ~FreeO() { e.free_buf(o); } } free_o{*this, o};
    const double GiB = 1073741824.0;
    double slow = 0, all = 0, slow_min = 1e30, fast_min = 1e30;
    int nslow = 0, n = 0;
    // (the largest 256 of 16 MB or more: a dense model's weights are a buffer each, most of them tens of MB)
    std::vector<cl_mem> big;
    for (cl_mem m : mems_)
      if (m && m->owner && m->size >= ((size_t)16 << 20) && m != o) big.push_back(m);  // (not sub-buffers: their parent is read)
    std::sort(big.begin(), big.end(), [](cl_mem a, cl_mem b) { return a->size > b->size; });
    if (big.size() > 256) big.resize(256);
    std::vector<std::pair<cl_mem, double>> rates;
    double top = 0;
    for (cl_mem m : big) {
      const double gbs = placement_rate(k, o, m->ptr, m->size);
      if (gbs > 0) rates.emplace_back(m, gbs), top = std::max(top, gbs);
    }
    for (const auto& [m, gbs] : rates) {
      ++n, all += m->size;
      if (placement_slow(gbs, top)) slow += m->size, ++nslow, slow_min = std::min(slow_min, gbs);
      else fast_min = std::min(fast_min, gbs);
      if (mode >= 2) {
        const char* f = m->site_file ? m->site_file : "";
        for (const char* p = f; *p; ++p) if (*p == '/' || *p == '\\') f = p + 1;
        char at[96] = "a weight's or the model loader's";  // (not made by buf())
        if (*f) snprintf(at, sizeof at, "%s:%u", f, m->site_line);
        zlog::eprintf("inferzero: ARC_XPLACE: buffer of %.3f GiB (%s): %.0f GB/s%s\n", m->size / GiB, at, gbs,
                      placement_slow(gbs, top) ? "  <- system memory" : "");
      }
    }
    if (slow > 0)
      zlog::eprintf("inferzero: warning: %d of the model's %d large buffers (%.2f of %.2f GiB) are in system memory (read at "
                    "%.0f GB/s, the card's own memory at %.0f): every pass reads them over PCIe and the run is slow. A "
                    "shorter --ctx (or a smaller --expert-cache-gb on a MoE model) leaves the driver room for them (#93)\n",
                    nslow, n, slow / GiB, all / GiB, slow_min, fast_min < 1e29 ? fast_min : 0.0);
  }
  void xcache_placement_check() {
    const int mode = xplace_mode();
    if (mode == 0 || (zrt::integrated() && mode < 2) || opt.dry || !xc_) return;  // (=2 on an iGPU too: tests)
    cl_kernel k = cl_.kernel(rd_prog(), "rd_block");
    struct Rel { cl_kernel k; ~Rel() { clReleaseKernel(k); } } rel{k};
    cl_mem o = buf(64);
    struct FreeO { Engine& e; cl_mem o; ~FreeO() { e.free_buf(o); } } free_o{*this, o};
    const double GiB = 1073741824.0;
    double slow_bytes = 0, all_bytes = 0, slow_min = 1e30, fast_min = 1e30, top = 0;
    struct Piece { size_t pool, c, bytes; double gbs; };
    std::vector<Piece> pieces;
    for (size_t pi = 0; pi < xc_->pools.size(); ++pi) {
      auto& P = xc_->pools[pi];
      const int per = (int)std::max<uint64_t>(1, (1ull << 30) / P.rec);
      for (size_t c = 0; c < P.chunks.size(); ++c) {
        const int kslots = std::min(per, P.n - (int)c * per);
        const size_t piece = (size_t)kslots * P.rec;
        const double gbs = placement_rate(k, o, P.chunks[c], piece);
        if (gbs > 0) pieces.push_back({pi, c, piece, gbs}), top = std::max(top, gbs);
      }
    }
    // (the MTP block's experts where they are pinned, pin_mtp_experts: a buffer of their own, in neither the pools nor
    //  mems_, so no check read it before 2026-12-12)
    const double mtp_gbs = mtp_xbuf_ ? placement_rate(k, o, mtp_xbuf_, mtp_xbytes_) : 0;
    top = std::max(top, mtp_gbs);
    const char* mtp_from = mtp_ext_ ? "the MTP head's own file" : "the model file";
    if (mode >= 2 && mtp_block_ && mtp_xbuf_)
      zlog::eprintf("inferzero: ARC_XPLACE: the MTP block (from %s): its experts in a buffer of their own (%.2f GiB): "
                    "%.0f GB/s%s\n", mtp_from, mtp_xbytes_ / GiB, mtp_gbs,
                    mtp_gbs > 0 && placement_slow(mtp_gbs, top) ? "  <- system memory" : "");
    else if (mode >= 2 && mtp_block_)
      zlog::eprintf("inferzero: ARC_XPLACE: the MTP block (from %s): its experts in the pools below\n", mtp_from);
    if (mtp_gbs > 0 && placement_slow(mtp_gbs, top))
      zlog::eprintf("inferzero: warning: the MTP block's experts (%.2f GiB, from %s) are in system memory (read at "
                    "%.0f GB/s, the card's own memory at %.0f): every draft reads them over PCIe. A shorter --ctx or a "
                    "smaller --expert-cache-gb leaves the driver room for them\n", mtp_xbytes_ / GiB, mtp_from, mtp_gbs,
                    top);
    for (const Piece& q : pieces) {
      all_bytes += q.bytes;
      if (placement_slow(q.gbs, top)) slow_bytes += q.bytes, slow_min = std::min(slow_min, q.gbs);
      else fast_min = std::min(fast_min, q.gbs);
      if (mode >= 2)
        zlog::eprintf("inferzero: ARC_XPLACE: pool %zu piece %zu (%.2f GiB): %.0f GB/s\n", q.pool, q.c, q.bytes / GiB, q.gbs);
    }
    if (slow_bytes > 0)
      zlog::eprintf("inferzero: warning: %.2f of the expert cache's %.2f GiB are in system memory (read at %.0f GB/s, the "
                    "card's own memory at %.0f): their experts are read over PCIe and generation slows. A smaller cache keeps "
                    "it on the card: --expert-cache-gb %.1f (#45)\n",
                    slow_bytes / GiB, all_bytes / GiB, slow_min, fast_min < 1e29 ? fast_min : 0.0,
                    std::max(0.5, (xc_->cache_bytes - slow_bytes) / GiB - 0.5));
  }
  // After the routing of layer L: read the chosen experts and make them resident (see zero/xcache.h).
  // (tl1: one token's tiles when the caller has read them already)
  // (host time of streamed MoE, printed by expert_stats: the routing read (waits for the GPU), ensure (expert reads
  //  and copies while the GPU waits), and Flash Next's PLE rows)
  double hst_sync_ms_ = 0, hst_ensure_ms_ = 0, hst_ple_ms_ = 0, hst_ple_max1_ms_ = 0;
  // (the same for one-token steps alone, plain decoding, and how many layers waited: per token and per wait,
  //  2026-11-17, for Flash Next's generation on a B70, ~25 ms a step outside its kernels)
  double gen_sync_ms_ = 0, gen_ensure_ms_ = 0;
  uint64_t gen_waits_ = 0;
  int seg_n_ = 0;  // tokens of the layer-major segment being processed (0: none)
  std::vector<int> stream_ids_;  // (stream_layer's expert ids)
  // (ARC_XHOST, zero/xcache.h: each one-token layer's expert list copied to the host without a wait, xh_tiles_, its
  //  layer in xh_il_; read at the next token's start, when the GPU has finished the token: the used experts kept
  //  cached, the ones read from the tier moved into slots in the background)
  static constexpr int kXhVisits = 256;
  int* xh_host_ = nullptr;
  cl_mem xh_tiles_ = nullptr;
  int xh_stride_ = 0;
  std::vector<int> xh_il_;
  uint64_t xh_sync_gen_ = 0;
  void xhost_record(int il, int NU) {
    if ((int)xh_il_.size() >= kXhVisits) return;
    if (!xh_tiles_) {
      xh_stride_ = 1 + 3 * NU;
      xh_host_ = (int*)zrt::host_alloc((size_t)kXhVisits * xh_stride_ * 4);
      host_ptrs_.push_back(xh_host_);  // (both freed by release_all)
      xh_tiles_ = zrt::wrap(xh_host_, (size_t)kXhVisits * xh_stride_ * 4);
      mems_.push_back(xh_tiles_);
    }
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, mtiles_, xh_tiles_, 0, xh_il_.size() * xh_stride_ * 4, xh_stride_ * 4, 0,
                                 nullptr, nullptr));
    xh_sync_gen_ = zrt::D().sync_gen.load(std::memory_order_relaxed);
    xh_il_.push_back(il);
  }
  void xhost_token_start() {
    if (!xh_il_.empty()) {
      // (skip redundant host sync when a sync already completed after the last xhost_record copy, e.g. logits read;
      //  same Dev::sync_gen guard as Engine::write_nowait)
      if (zrt::D().sync_gen.load(std::memory_order_relaxed) == xh_sync_gen_) zrt::sync();
      std::vector<int> ids;
      for (size_t v = 0; v < xh_il_.size(); ++v) {
        const int* tl = xh_host_ + v * xh_stride_;
        ids.clear();
        for (int t = 0; t < tl[0] && 1 + 3 * t < xh_stride_; ++t) ids.push_back(tl[1 + 3 * t]);
        xc_->xhost_note(xh_il_[v], ids.data(), ids.size());
      }
      xh_il_.clear();
    }
    xc_->fill_commit();  // (the moves that finished: their experts read from slots from here)
  }
  int xall_prev_il_ = 1 << 30;   // (ARC_XALL: the last MoE layer of one token; a lower one starts the next token)
  using hclk = std::chrono::steady_clock;
  static double hms(hclk::time_point a) { return std::chrono::duration<double, std::milli>(hclk::now() - a).count(); }
  // (2026-12-05, GPU-side routing step 3a: a one-token split layer's routing read (engine_moe.h), and the host's time
  //  from its return to the layer's first expert kernel, when the GPU has no kernel queued. By the layer's experts:
  //  0 hits and misses (the hits' kernels go first), 1 all hits, 2 misses read first (the SSD, the RAM tier or the
  //  CPU's share in it). What a hit / miss split on the GPU would remove: kinds 0 and 1)
  double split_read_ms_ = 0, gap_ms_[3] = {0, 0, 0};
  uint64_t split_reads_ = 0, gap_n_[3] = {0, 0, 0};
  hclk::time_point gap_t0_;
  bool gap_on_ = false;
  void gap_end(int kind) {
    gap_ms_[kind] += hms(gap_t0_);
    ++gap_n_[kind];
    gap_on_ = false;
  }
  // ---- ARC_XPREDICT (2026-12-07, item 1 of the queue: streamed MoE misses read ahead). A one-token layer l runs
  //      layer l+1's router on its own MoE input (the stacked router's Q8_0 rows on the int8 input through linear(),
  //      or the router's f32 rows on the f32 block input where the router is f32: Qwen4 / Flash Next precise), read
  //      with layer l's routing read (the queue is idle then: no wait of its own).
  //   =stats: a diagnostic. Layer l+1's split path compares the prediction's top 8 / 16 with the experts it chose:
  //      the misses it would have caught, the reads it would have wasted, per layer (expert_stats). Any standard
  //      router family (not Gemma 4, Inkling, DeepSeek-V4.1, multi-GPU); how a family joins the read-ahead's list.
  //   =1: the read-ahead, for the families whose stats passed (>= 50 % of the misses caught, <= ~1 wasted read a
  //      caught one): qwen35moe (the 35B-A3B at 4 GB, the laptop: 69 % caught, 0.63 wasted a caught one). Qwen4 /
  //      qwen4exp did not (47-49 % at 2.1-2.7 wasted): refused with a note. After ensure(l), the top 8 of layer
  //      l+1 not cached are read on the prefetch thread into staging (XCache::read_ahead): staging only, nothing
  //      evicted, a record copied by ensure(l+1) only when the routing chose its expert. The routing is computed
  //      and used as before: bit for bit. Engaged while the last 8 tokens missed >= ARC_XPREDICT_MIN experts a
  //      token on average (4: ~4 x 0.67 ms x 69 % caught against ~1 ms of prediction GEMVs a token on the
  //      laptop); not engaged, no prediction GEMV is launched.
  cl_mem xpred_[2] = {nullptr, nullptr};
  int xpred_l_[2] = {-1, -1};
  std::vector<int> xp_ord_[2];  // (a fetched prediction's top 16, most likely first)
  int xp_ord_l_[2] = {-1, -1};
  uint64_t xp_layers_ = 0, xp_used_ = 0, xp_in8_ = 0, xp_in16_ = 0, xp_miss_ = 0, xp_miss8_ = 0, xp_miss16_ = 0;
  // (0 off, 1 the read-ahead (its families only, xpredict_fam), 2 the stats alone)
  static int xpredict_mode() {
    static const int m = [] {
      const char* v = getenv("ARC_XPREDICT");
      if (!v) return 0;
      if (!strcmp(v, "stats")) return 2;
      return atoi(v) != 0 ? 1 : 0;
    }();
    return m;
  }
  // (the read-ahead's families: those whose ARC_XPREDICT=stats run passed)
  bool xpredict_fam() const { return hp.arch == "qwen35moe" && !hp.hc && !hp.qwen4; }
  // (=1 on another family is refused, said once: off, nothing launched or read, bit for bit and as fast as =0; the
  //  stats only with ARC_XPREDICT=stats. Until 2026-12-07 a refused =1 ran the stats: tg -2.6 to -4 % on the
  //  B60 / B580's Qwen4, its blocking reads of the prediction)
  bool xpredict_ok() const {
    const int m = xpredict_mode();
    if (!m || !xc_ || !hp.moe_std || hp.gemma || hp.inkling || hp.ds41 || tp_moe()) return false;
    if (m == 1 && !xpredict_fam()) {
      static bool said = false;
      if (!said) {
        said = true;
        zlog::eprintf("inferzero: ARC_XPREDICT=1: off for this model (%s): its prediction's stats have not passed "
                      "(Qwen4 / qwen4exp: 47-49 %% of the misses caught at 2.1-2.7 wasted reads a caught one); "
                      "ARC_XPREDICT=stats prints them\n", hp.arch.c_str());
      }
      return false;
    }
    return true;
  }
  bool xpredict_reads() const { return xpredict_mode() == 1 && xpredict_ok(); }
  // (engaged: the last 8 tokens' misses a token, read at each token's first MoE layer)
  int xp_prev_il_ = 1 << 30;
  uint64_t xp_tok_m0_ = 0;
  int xp_win_[8] = {0}, xp_win_n_ = 0;
  bool xp_engaged_ = true;
  uint64_t xp_tok_on_ = 0, xp_tok_off_ = 0;
  void xpredict_token(const Layer& L) {
    if (L.il > xp_prev_il_) { xp_prev_il_ = L.il; return; }
    xp_prev_il_ = L.il;
    const uint64_t m = xc_->misses;
    if (xp_tok_m0_ || m) {
      xp_win_[xp_win_n_++ % 8] = (int)(m - xp_tok_m0_);
      const int n = std::min(xp_win_n_, 8);
      int s = 0;
      for (int i = 0; i < n; ++i) s += xp_win_[i];
      static const double mn = getenv("ARC_XPREDICT_MIN") ? atof(getenv("ARC_XPREDICT_MIN")) : 4.0;
      xp_engaged_ = s >= mn * n;
    }
    xp_tok_m0_ = m;
    ++(xp_engaged_ ? xp_tok_on_ : xp_tok_off_);
  }
  void xpredict_launch(const Layer& L, int Mp) {
    if (!xpredict_ok()) return;
    const bool reads = xpredict_reads();
    if (reads) {
      xpredict_token(L);
      if (!xp_engaged_) return;
    }
    // (layers_ holds this engine's layers from 0, each with its model layer il: under --split layer a stage's
    //  [pp_begin, pp_end). The next layer is predicted only if this stage holds it: a stage's last layer predicts
    //  nothing, the next stage's cache being another engine's)
    const int nx = L.il + 1, ni = layers_.empty() ? -1 : nx - layers_.front().il;
    if (ni < 0 || ni >= (int)layers_.size() || layers_[ni].il != nx) return;
    const Layer& N = layers_[ni];
    const int NR = hp.router_rows(), h = nx % 2;
    if (!xpred_[h]) xpred_[h] = buf((size_t)NR * 4);
    if (N.router_bf16) {
      gemm::F32In a;
      a.in = hco_, a.ld_in = hp.n_embd, a.K = hp.n_embd, a.w = N.router_bf16;
      a.wtype = N.router_w32 ? (int)GGML_F32 : (int)GGML_BF16;
      a.N = NR, a.C = xpred_[h], a.ldc = NR, a.T = 1, a.Mp = Mp, a.tiles_from = INT_MAX;
      linear_f32("xpredict", a);
    } else if (N.router.raw) {
      linear("xpredict", N.router, Mp, xpred_[h], NR, 0, 0, true);
    } else {
      return;
    }
    xpred_l_[h] = nx;
  }
  // (the prediction for layer `lay`, read once: its top 16 in xp_ord_; false: none launched for it)
  bool xpredict_fetch(int lay) {
    const int h = ((lay % 2) + 2) % 2;
    if (xp_ord_l_[h] == lay) return true;
    if (xpred_l_[h] != lay) return false;
    xpred_l_[h] = -1;
    const int NE = hp.n_expert;
    std::vector<float> lg((size_t)hp.router_rows());
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, xpred_[h], CL_TRUE, 0, lg.size() * 4, lg.data(), 0, nullptr, nullptr));
    std::vector<int> ord(NE);
    for (int e = 0; e < NE; ++e) ord[e] = e;
    const int k16 = std::min(16, NE);
    std::partial_sort(ord.begin(), ord.begin() + k16, ord.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    ord.resize(k16);
    xp_ord_[h] = std::move(ord);
    xp_ord_l_[h] = lay;
    return true;
  }
  // After layer l's routing read (split path): the stats of l's prediction, then l+1's prediction fetched for the
  // read-ahead that stream_layer starts after ensure(l)
  int xp_ra_l_ = -1;  // (the layer whose read-ahead list xp_ord_ holds for stream_layer)
  void xpredict_after_read(const Layer& L, const std::vector<int>& tl1) {
    if (!xpredict_ok()) return;
    xpredict_check(L, tl1);
    xp_ra_l_ = xpredict_reads() && xpredict_fetch(L.il + 1) ? L.il + 1 : -1;
  }
  void xpredict_read_ahead(const Layer& L) {
    if (xp_ra_l_ != L.il + 1 || xp_ra_l_ < 0) return;
    const int h = xp_ra_l_ % 2;
    std::vector<int> es(xp_ord_[h].begin(), xp_ord_[h].begin() + std::min<size_t>(8, xp_ord_[h].size()));
    xc_->read_ahead(xp_ra_l_, es);
    xp_ra_l_ = -1;
  }
  void xpredict_check(const Layer& L, const std::vector<int>& tl1) {
    if (!xpredict_fetch(L.il)) return;
    const int h = L.il % 2;
    xp_ord_l_[h] = -1;  // (used once)
    const int NE = hp.n_expert, NU = hp.n_expert_used;
    const std::vector<int>& ord = xp_ord_[h];
    const int k16 = (int)ord.size();
    std::vector<uint8_t> rank(NE, 0);  // (1: in the top 8, 2: in the top 16 only)
    for (int i = 0; i < k16; ++i) rank[ord[i]] = i < 8 ? 1 : 2;
    ++xp_layers_;
    if ((int)xp_l_.size() <= L.il) xp_l_.resize(L.il + 1);  // (by model layer: a --split layer stage's start past 0)
    XpLayer& pl = xp_l_[L.il];
    ++pl.n;
    std::vector<uint8_t> chosen(NE, 0);
    for (int t = 0; t < tl1[0] && t < NU; ++t) {
      const int e = tl1[1 + 3 * t];
      if (e < 0 || e >= NE) continue;
      chosen[e] = 1;
      const bool miss = !xc_->cached(L.il, e);
      ++xp_used_;
      xp_in8_ += rank[e] == 1, xp_in16_ += rank[e] != 0;
      if (miss) ++xp_miss_, xp_miss8_ += rank[e] == 1, xp_miss16_ += rank[e] != 0;
      if (miss) ++pl.miss, pl.c8 += rank[e] == 1, pl.c16 += rank[e] != 0;
    }
    // (the reads a read-ahead would issue: the predicted experts not cached; wasted when the routing did not choose
    //  them. Bytes: the layer's record size)
    const uint64_t rec = xc_->st.layers[L.il].rec;
    for (int i = 0; i < k16; ++i) {
      const int e = ord[i];
      if (xc_->cached(L.il, e)) continue;
      const bool top8 = i < 8;
      if (chosen[e]) continue;
      if (top8) ++pl.w8, xp_wb8_ += rec;
      ++pl.w16, xp_wb16_ += rec;
    }
  }
  struct XpLayer { uint64_t n = 0, miss = 0, c8 = 0, c16 = 0, w8 = 0, w16 = 0; };
  std::vector<XpLayer> xp_l_;
  uint64_t xp_wb8_ = 0, xp_wb16_ = 0;
  std::string xpredict_stats() const {
    if (!xp_layers_) return "";
    char b[300];
    std::string ra;
    if (xc_ && xc_->ra_issued) {  // (ARC_XPREDICT=1: the read-ahead itself)
      const XCache& x = *xc_;
      const uint64_t used = x.ra_used, rd = x.ra_read, by = x.ra_bytes.load();
      snprintf(b, sizeof b,
               "\nARC_XPREDICT read-ahead: %llu records asked, %llu read (%.2f GB), %llu used by ensure (misses caught), "
               "%llu wasted; ensure waited %.0f ms for it to stop; engaged %llu tokens, off %llu",
               (unsigned long long)x.ra_issued, (unsigned long long)rd, by / 1e9, (unsigned long long)used,
               (unsigned long long)(rd > used ? rd - used : 0), x.ra_wait_ms, (unsigned long long)xp_tok_on_,
               (unsigned long long)xp_tok_off_);
      ra = b;
    }
    snprintf(b, sizeof b,
             "\nARC_XPREDICT: %llu layers; the chosen experts in the prediction's top 8 %.1f %%, top 16 %.1f %%; the "
             "misses %llu, caught by the top 8 %.1f %%, top 16 %.1f %%",
             (unsigned long long)xp_layers_, 100.0 * xp_in8_ / std::max<uint64_t>(1, xp_used_),
             100.0 * xp_in16_ / std::max<uint64_t>(1, xp_used_), (unsigned long long)xp_miss_,
             100.0 * xp_miss8_ / std::max<uint64_t>(1, xp_miss_), 100.0 * xp_miss16_ / std::max<uint64_t>(1, xp_miss_));
    std::string s = ra + b;
    uint64_t w8 = 0, w16 = 0, c8 = 0, c16 = 0;
    for (const auto& p : xp_l_) w8 += p.w8, w16 += p.w16, c8 += p.c8, c16 += p.c16;
    snprintf(b, sizeof b,
             "\nARC_XPREDICT reads: top 8 %llu caught / %llu wasted (%.2f GB wasted), top 16 %llu caught / %llu wasted "
             "(%.2f GB wasted)\nARC_XPREDICT per layer: layer steps misses caught8 wasted8 caught16 wasted16",
             (unsigned long long)c8, (unsigned long long)w8, xp_wb8_ / 1e9, (unsigned long long)c16,
             (unsigned long long)w16, xp_wb16_ / 1e9);
    s += b;
    for (size_t l = 0; l < xp_l_.size(); ++l) {
      const XpLayer& p = xp_l_[l];
      if (!p.n) continue;
      snprintf(b, sizeof b, "\nARC_XPREDICT layer %zu %llu %llu %llu %llu %llu %llu", l, (unsigned long long)p.n,
               (unsigned long long)p.miss, (unsigned long long)p.c8, (unsigned long long)p.w8, (unsigned long long)p.c16,
               (unsigned long long)p.w16);
      s += b;
    }
    return s;
  }
  void stream_layer(Layer& L, int T, bool gemm, const int* tl1 = nullptr) {
    const int NU = hp.n_expert_used;
    const auto h0 = hclk::now();
    std::vector<int>& ids = stream_ids_;  // (per engine: a split model's shards run this on threads of their own)
    ids.resize((size_t)T * NU);
    if (T == 1) {
      std::vector<int> tl(1 + 3 * NU);
      if (tl1)
        std::copy(tl1, tl1 + tl.size(), tl.begin());
      else
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl.size() * 4, tl.data(), 0, nullptr, nullptr));
      // (NU tiles; fewer on a split model's GPU, its experts' only)
      ids.resize((size_t)std::clamp(tl[0], 0, NU));
      for (size_t k = 0; k < ids.size(); ++k) ids[k] = tl[1 + 3 * k];
    } else {
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, mids_, CL_TRUE, 0, ids.size() * 4, ids.data(), 0, nullptr, nullptr));
    }
    const auto h1 = hclk::now();
    const double sync_ms = std::chrono::duration<double, std::milli>(h1 - h0).count();
    hst_sync_ms_ += sync_ms;
    // (Inkling: whether this layer runs again in this forward, a later loop pass: its experts kept at the list's front)
    //  (cleared on every way out, an ensure() that throws included: the Researcher's review of 4546f5d)
    struct KeepFront { bool& f; ~KeepFront() { f = false; } } keep_guard{xc_->keep_front};
    xc_->keep_front = hp.inkling && std::find(ink_order_.begin() + std::min(ink_pos_, ink_order_.size()), ink_order_.end(), L.il) !=
                                        ink_order_.end();
    xc_->ensure(L.il, ids.data(), ids.size(), T > 8, gemm);
    if (T == 1) xpredict_read_ahead(L);  // (ARC_XPREDICT=1: the next layer's likely misses, read while the GPU runs)
    const double ens_ms = hms(h1);
    hst_ensure_ms_ += ens_ms;
    if (T == 1) gen_sync_ms_ += sync_ms, gen_ensure_ms_ += ens_ms, ++gen_waits_;
    static const bool xcheck = getenv("ARC_XCHECK") != nullptr;  // (debug: every tile's expert address is in a pool)
    if (xcheck) {
      const int max_t = T * NU + hp.n_expert + 1;
      std::vector<int> tl(1 + 3 * (size_t)max_t);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl.size() * 4, tl.data(), 0, nullptr, nullptr));
      const uint64_t* xa = xc_->xaddr + (size_t)L.il * hp.n_expert;
      auto valid = [&](int e, uint64_t a) {
        if (e >= 0 && e < hp.n_expert && xc_->xh_busy((size_t)L.il * hp.n_expert + e)) {
          const void* rm = xc_->st.ram_src(L.il, e);
          if (rm && a == (uint64_t)rm) return true;
        }
        for (auto& P : xc_->pools)
          for (size_t c = 0; c < P.chunks.size(); ++c) {
            const uint64_t b = (uint64_t)P.chunks[c];
            if (a >= b && a < b + (1ull << 30) + P.rec) return true;
          }
        return false;
      };
      if (tl[0] < 0 || tl[0] > max_t) zlog::eprintf("XCHECK layer %d T %d: tile count %d\n", L.il, T, tl[0]);
      for (int t = 0; t < std::min(tl[0], max_t); ++t) {
        const int e = tl[1 + 3 * t];
        if (e < 0 || e >= hp.n_expert || !valid(e, xa[e])) {
          zlog::eprintf("XCHECK layer %d T %d tile %d/%d: expert %d address %llx not in the cache\n", L.il, T, t, tl[0], e,
                  e >= 0 && e < hp.n_expert ? (unsigned long long)xa[e] : 0ull);
          fflush(stderr);
          _Exit(3);
        }
      }
      if (gemm)
        for (int e = 0; e < hp.n_expert; ++e)
          if (!valid(e, xa[e])) {
            zlog::eprintf("XCHECK layer %d gemm: expert %d address invalid\n", L.il, e);
            _Exit(3);
          }
    }
    // prompt chunks use nearly every expert (128 tokens: ~98 %): read the next layer's missing ones while the GPU
    // works on this one (not across the chunk's end: the next chunk's layer 0 has this layer's parity at times)
    static const int pf_min = getenv("ARC_XPF_MIN") ? atoi(getenv("ARC_XPF_MIN")) : 128;
    // (Inkling: the layer that runs next, which after a loop pass's last layer is the loop's first; -1 after the last
    //  layer. I1.7 step 2, engine_inkling.h ink_forward. Other models: the next index, as before)
    const int next = hp.inkling ? ink_next_il_ : L.il + 1;
    // (the tokens that go through the next layer before the layer after it: a layer-major segment's, else the chunk's)
    if (T >= pf_min && next >= 0 && (next < hp.n_layer || (next == hp.n_layer && mtp_block_)))
      xc_->prefetch(next, seg_n_ ? seg_n_ : T);
  }
 public:
  // (ARC_XPLACE=3, issue #123: the same two checks again after the prompt runs, every buffer's rate printed: a buffer
  //  the driver moved to system memory after the load shows here and not at load. menaechus' B580, Inkling 2 Mini with
  //  ARC_GEMM_SHARED=1: decode_w8 / moe_gateup / moe_down 9-40x slower at pp512 with the same kernels and launches, no
  //  warning at load)
  // (2026-12-16, #125: runz asks again after the generation, and the budget and use Windows gives are printed beside
  //  the load's: an A770 whose load was fine read its experts slowly within the same run. Read before the checks,
  //  whose own reads can bring a buffer back to the card)
  void placement_recheck(const char* when) {
    if (xplace_mode() < 3) return;
    const PlacementMemory m = placement_memory(), &m0 = place_mem0_;
    const double GiB = 1073741824.0;
    if (m.ok && m0.ok)
      zlog::eprintf("inferzero: ARC_XPLACE=3: GPU memory %s (after the load -> now): Windows budget %.2f -> %.2f GiB, "
                    "in use %.2f -> %.2f GiB; RAM the GPU maps %.2f -> %.2f GiB; allocated by the engine %.2f -> %.2f "
                    "GiB%s\n", when, m0.budget / GiB, m.budget / GiB, m0.use / GiB, m.use / GiB, m0.mapped / GiB,
                    m.mapped / GiB, m0.engine / GiB, m.engine / GiB,
                    m.budget < m.use ? "  <- over the budget"
                    : m.budget + (1ull << 29) < m0.budget ? "  <- a lower budget" : "");
    else
      zlog::eprintf("inferzero: ARC_XPLACE=3: GPU memory %s: no Windows budget for this GPU\n", when);
    zlog::eprintf("inferzero: ARC_XPLACE=3: the buffers' read rates %s\n", when);
    buffers_placement_check();
    xcache_placement_check();
  }
  // what Windows says of this GPU's memory: its budget and this process's use of it, the RAM the GPU maps for it, and
  // what the engine allocated (ARC_XPLACE=3). ok false: no WDDM budget (Linux, an adapter not found)
  struct PlacementMemory {
    bool ok = false;
    uint64_t budget = 0, use = 0, mapped = 0, engine = 0;
  };
  PlacementMemory place_mem0_;  // (after the load, note_load_memory)
  // what placement_recheck compares with, taken before the load's first placement check: its reads of one buffer each
  // leave the others out of Windows' count until the next pass (the laptop: 18.26 GiB in use before them, 2.47 after)
  void note_load_memory() {
    if (xplace_mode() >= 3 && !opt.dry && !place_mem0_.ok) place_mem0_ = placement_memory();
  }
  PlacementMemory placement_memory() const {
    PlacementMemory m;
    std::string name;
    uint64_t mapped_budget = 0;
    m.ok = zrt::video_budget_this(m.budget, m.use, name);
    if (m.ok) zrt::video_budget_this(mapped_budget, m.mapped, name, true);
    m.engine = zrt::D().device_bytes;
    return m;
  }
  // expert cache statistics (empty without streaming)
  std::string expert_stats() const {  // (+ host times, see stream_layer)
    if (!xc_) return "";
    const XCache& x = *xc_;
    char b[512];
    // (the rate only when reads were timed: the cache's fill at load counts its bytes but not into read_ms, and a
    //  B390 printed "19.59 GB in 0 ms (19587399680000.00 GB/s)", issue #75)
    char rate[48] = "";
    if (x.read_ms >= 1.0) snprintf(rate, sizeof rate, " (%.2f GB/s)", x.st.bytes_read / 1e6 / x.read_ms);
    snprintf(b, sizeof b,
             "experts: generation %llu hits / %llu misses (%.1f %% hit) | prompt %llu cached, %llu read (%llu prefetched) | "
             "SSD %.2f GB in %.0f ms%s",
             (unsigned long long)x.hits, (unsigned long long)x.misses, 100.0 * x.hits / std::max<uint64_t>(1, x.hits + x.misses),
             (unsigned long long)x.p_hits, (unsigned long long)x.p_reads, (unsigned long long)x.pf_reads,
             x.st.bytes_read / 1e9, x.read_ms, rate);
    std::string r = b;
    if (x.st.ram_bytes()) {
      char m[256];
      snprintf(m, sizeof m, " | RAM tier %.2f GB, %llu records from it", x.st.ram_bytes() / 1e9, (unsigned long long)x.st.ram_hits.load());
      r += m;
      if (x.st.complement()) {  // (ARC_XTIER_COMP: experts the cache dropped copied in, records reused, none left)
        snprintf(m, sizeof m, " (complement: %llu demoted, %llu reused, %llu evicted, %llu not kept: tier full, %llu on prompts)",
                 (unsigned long long)x.st.comp_demoted.load(), (unsigned long long)x.st.comp_reused.load(),
                 (unsigned long long)x.st.comp_evicted.load(), (unsigned long long)x.st.comp_lost.load(),
                 (unsigned long long)x.st.comp_scan.load());
        r += m;
        // (issue #133: room of the tier the complement does not get: bytes allocated but holding no expert (and how
        //  many records of each size they hold now), the most bytes at once in records waiting to be published or given
        //  back (ensure's chain until its copies ran, a deep prefetch's or a fill's demotions until they settle), and
        //  experts held by both the cache and the tier)
        uint64_t idle = 0, big = 0;
        size_t nr = 0, twice = 0;
        x.st.comp_idle(idle, nr, big);
        uint64_t pad = 0;  // (slots: the bytes the tier's records leave unused in theirs)
        for (size_t k = 0; k < x.where.size(); ++k) {
          const bool in = x.st.ram_src((int)(k / x.NE), (int)(k % x.NE)) != nullptr;
          twice += x.where[k] >= 0 && in;
          if (in && x.st.slot()) pad += x.st.slot() - x.lrec[k / x.NE];
        }
        char w[200];
        snprintf(w, sizeof w, "\nRAM tier room: free %.2f GB in %zu ranges (the largest %.2f MB), holding", idle / 1e9, nr, big / 1e6);
        r += w;
        for (uint64_t s : xpools::sizes(x.lrec)) {
          snprintf(w, sizeof w, " %llu x %.2f MB", (unsigned long long)x.st.comp_fits(s), s / 1e6);
          r += w;
        }
        snprintf(w, sizeof w, "; waiting at most %.2f GB (records freed, not given back yet: at most %.2f GB); %zu experts "
                 "in both the cache and the tier", x.st.comp_wait_peak.load() / 1e9, x.st.comp_wait_free_peak.load() / 1e9,
                 twice);
        r += w;
        if (x.st.slot()) {
          snprintf(w, sizeof w, "; slots of %.2f MB, %.2f GB of them padding", x.st.slot() / 1e6, pad / 1e9);
          r += w;
        }
      }
    }
    char h[200];
    snprintf(h, sizeof h, "\nhost: routing reads %.0f ms (waiting for the GPU), ensure %.0f ms, PLE rows %.0f ms%s",
             hst_sync_ms_, hst_ensure_ms_, hst_ple_ms_,
             has_ple() ? (" (one token at most " + std::to_string((int)(hst_ple_max1_ms_ + 0.5)) + " ms)").c_str()
                       : "");
    std::string out = r + h + xpredict_stats();
    if (const std::string xh = x.xhist_line(); !xh.empty()) out += "\n" + xh;  // (ARC_XHIST, zero/xcache.h)
    if (xcpu_n_) {  // (ARC_XCPU, zero/cpu/engine_xcpu.h)
      char c[260];
      snprintf(c, sizeof c, "\nCPU experts (ARC_XCPU): %llu computed (%llu from RAM), %.0f ms (%.3f ms an expert, %d threads); cache fills %llu (%llu dropped); host: input reads %.0f ms, fills %.0f ms",
               (unsigned long long)xcpu_n_, (unsigned long long)xcpu_ram_, xcpu_ms_, xcpu_ms_ / xcpu_n_, xcpu_threads(), (unsigned long long)x.fills_done,
               (unsigned long long)x.fills_dropped, xcpu_rd_ms_, xcpu_fill_ms_);
      out += c;
    }
    if (gen_waits_) {  // (one-token steps alone: plain decoding)
      char g[224];
      snprintf(g, sizeof g, "\nhost, one-token steps: %llu layer waits, routing reads %.0f ms (%.3f ms a wait), ensure %.0f ms (%.3f ms a wait)",
               (unsigned long long)gen_waits_, gen_sync_ms_, gen_sync_ms_ / gen_waits_, gen_ensure_ms_, gen_ensure_ms_ / gen_waits_);
      out += g;
    }
    if (split_reads_) {  // (step 3a: a split layer's read, then the host until its first expert kernel)
      char s[320];
      snprintf(s, sizeof s,
               "\nhost, split layers: %llu routing reads %.0f ms (%.3f ms a read); then to the first expert kernel: "
               "hits and misses %llu, %.0f ms (%.3f); all hits %llu, %.0f ms (%.3f); misses read first %llu, %.0f ms (%.3f)",
               (unsigned long long)split_reads_, split_read_ms_, split_read_ms_ / split_reads_,
               (unsigned long long)gap_n_[0], gap_ms_[0], gap_ms_[0] / std::max<uint64_t>(1, gap_n_[0]),
               (unsigned long long)gap_n_[1], gap_ms_[1], gap_ms_[1] / std::max<uint64_t>(1, gap_n_[1]),
               (unsigned long long)gap_n_[2], gap_ms_[2], gap_ms_[2] / std::max<uint64_t>(1, gap_n_[2]));
      out += s;
    }
    return out;
  }
 private:
  // part offsets of an expert record (gate, up, down)
  int xoff(const Layer& L, int i) const {
    const auto& li = xc_->st.layers[L.il];
    return i == 0 ? 0 : i == 1 ? (int)li.part[0] : (int)(li.part[0] + li.part[1]);
  }
  // decode_w8 of experts [e0, e0 + G) of matrix i from their records (moe_gemm)
  void decode_w8_x(const Layer& L, int i, int e0, int G, int N, int K, const char* extra = "") {  // (extra: -DW8_NV16)
    const uint32_t type = L.ex_type[i];
    const int nsb = K / 256;
    if (N % 16) throw std::runtime_error("decode_w8_x: N = " + std::to_string(N) + " is not a multiple of 16");
    const bool sl = !w8_requant(type) && nsb <= 16 && N % 16 == 0 &&
                    16 * nsb * raw_padded_sb_bytes(type) <= 32768 && type != GGML_IQ1_M && type != GGML_IQ1_S;
    cl_mem tab = xc_->xtab[L.il];
    int NN = G * N, xo = xoff(L, i);
    if (sl) {
      cl_kernel k = kernel("decode", w8dec_grf() + "-DXCACHE -DQT=" + std::to_string(type) + " -DSL_NSB=" +
                                         std::to_string(nsb) + extra, "decode_w8_sl");
      set_args(k, 0, tab, NN, K, tabs_, moe_wq_, moe_wh_, tab, e0, N, xo);
      size_t g1 = (size_t)NN * nsb, l1 = (size_t)16 * nsb;
      run("decode_w8", k, 1, &g1, &l1);
      return;
    }
    size_t lx = 256;
    while (NN % lx) lx /= 2;
    cl_kernel k = kernel("decode", w8sb_grf(type, std::string(extra).find("W8_MINS") != std::string::npos) + "-DXCACHE -DQT=" +
                                         std::to_string(type) + extra + w8sb_defs(), "decode_w8_sb");
    set_args(k, 0, tab, NN, K, tabs_, moe_wq_, moe_wh_, tab, e0, N, xo);
    size_t gws[2] = {(size_t)NN, (size_t)nsb}, lws[2] = {lx, 1};
    run("decode_w8", k, 2, gws, lws);
  }

  void load_moe(Layer& L, const std::string& p) {
    const int E = hp.n_embd, NR = hp.router_rows();
    const size_t nv = (size_t)NR * E;
    std::vector<float> v(opt.dry ? 0 : nv, 0.0f);
    const GgufTensor& r = f_.get(p + "ffn_gate_inp.weight");
    // (DeepSeek-V4.1: no shared-expert gate, its row stays zero; moe.cl ROUTE_DS sets the gate to 1)
    const GgufTensor* sg = hp.ds41 ? f_.find(p + "ffn_gate_inp_shexp.weight") : &f_.get(p + "ffn_gate_inp_shexp.weight");
    if (r.nelements() != (uint64_t)hp.n_expert * E || (sg && sg->nelements() != (uint64_t)E))
      throw std::runtime_error("unexpected MoE router shape");
    if (!opt.dry) dequant_row(r.type, r.data, hp.n_expert * E, v.data());
    if (sg && !opt.dry) dequant_row(sg->type, sg->data, E, v.data() + (size_t)hp.n_expert * E);
    const HostRows q8 = host_rows(matrix_bytes(GGML_Q8_0, NR, E), [&] { return quantize_rows_q8_0(v.data(), NR, E); });
    // (Flash Next's precise mode: the router and shared-expert gate rows as BF16, as the file has them (exact, half
    //  the bytes of f32), read with f32 inputs: near-tie expert choices stay as the f32 reference makes them)
    // (DeepSeek-V4.1 always: its router is BF16 in the file and computed in f32 by the reference)
    // (ARC_FN_RT32=1, a test of 2026-11-22: only this part of precise mode, the router and shared gate in f32 on BF16
    //  rows, the default mode otherwise: whether the int8 router's near-tie choices carry Flash Next's KL on markdown)
    static const bool rt32 = getenv("ARC_FN_RT32") && atoi(getenv("ARC_FN_RT32")) != 0;
    // (Qwen4-35B-A3B: an F32 router (and shared gate) in the file, kept as f32 rows: cut to BF16 they would no longer
    //  be the file's values, and the reference's near-tie expert choices come from those)
    if (hp.hc && (fn_precise() || rt32) && r.type == GGML_F32) {
      L.router_bf16 = buf(nv * sizeof(float), v.data());
      L.router_w32 = true;
    } else if ((hp.hc && (fn_precise() || rt32)) || hp.ds41) {  // (BF16 as in the file: v holds exactly those values)
      std::vector<uint16_t> bf(v.size());
      for (size_t i = 0; i < v.size(); ++i) {
        uint32_t u;
        memcpy(&u, &v[i], 4);
        bf[i] = (uint16_t)(u >> 16);
      }
      L.router_bf16 = buf(nv * 2, bf.data());
    }
    const int Fs = hp.n_ff_shexp, NRP = rgu_rows();
    if (tp_sh_split_ && Fs == 0) {
      L.router = make_weight(GGML_Q8_0, q8.data(), q8.size(), NR, E, weight_role(p + "ffn_gate_inp.weight"));
    } else {
      const GgufTensor& tg = T(p + "ffn_gate_shexp.weight");
      const GgufTensor& tu = T(p + "ffn_up_shexp.weight");
      if (tg.type == GGML_Q8_0 && tu.type == GGML_Q8_0 && E % 256 == 0 && tg.nelements() == (uint64_t)Fs * E &&
          tu.nelements() == (uint64_t)Fs * E && !(w8_resident && !hp.moe)) {
        // router + shared-expert gate + up rows in one Q8_0 buffer: single tokens run one GEMV over all of them
        // (Layer::rgu); the three matrices are sub-buffers of it (stored once; their offsets are 512-byte aligned)
        const size_t rowb = (size_t)E / 32 * 34, sbr = (size_t)E / 256 * raw_padded_sb_bytes(GGML_Q8_0);
        const HostRows cat = host_rows((size_t)(NRP + 2 * Fs) * rowb, [&] {
          std::vector<uint8_t> c((size_t)(NRP + 2 * Fs) * rowb, 0);
          memcpy(c.data(), q8.data(), q8.size());
          memcpy(c.data() + (size_t)NRP * rowb, tg.data, tg.nbytes);
          memcpy(c.data() + (size_t)(NRP + Fs) * rowb, tu.data, tu.nbytes);
          return c;
        });
        L.rgu.type = GGML_Q8_0;
        L.rgu.N = NRP + 2 * Fs;
        L.rgu.K = E;
        L.rgu.role = kRoles - 1;
        L.rgu.raw = upload_padded(GGML_Q8_0, cat.data(), cat.size());
        L.rgu.host = up_host_;
        has_rgu_ = true;
        auto view = [&](int row0, int N, int role, bool stage = true) {
          GpuWeight w;
          w.type = GGML_Q8_0;
          w.gemm_qtype = (int)GGML_Q8_0;  // (prompt chunks: decoded just in time, as make_weight does for MoE models)
          w.N = N;
          w.K = E;
          w.role = role;  // (a slot each: kept decoded through a layer-major segment, weight_role)
          w.host = L.rgu.host;  // (a view of the stack: its memory)
          if (stage) {
            stage_need_q_[w.role] = std::max(stage_need_q_[w.role], w8_bytes_q(N, E));
            stage_need_h_[w.role] = std::max(stage_need_h_[w.role], w8_bytes_h(N, E));
          }
          if (L.rgu.raw) {  // (+kRawSlack: the GEMV's block reads run past a row's end, up to BBP + 63 bytes for an odd
                            //  superblock count, as upload_padded allows)
            cl_buffer_region reg{(size_t)row0 * sbr, (size_t)N * sbr + kRawSlack};
            // (the 512-byte alignment the comment above promises, checked: table B finding 2, 2026-12-02; the views'
            //  block reads assume it, and zrt's sub-buffers check only the bounds)
            if (reg.origin % 512)
              throw std::runtime_error("layer " + std::to_string(L.il) + ": the router / shared-expert view at row " +
                                       std::to_string(row0) + " starts at byte " + std::to_string(reg.origin) +
                                       ", not 512-byte aligned");
            cl_int err;
            w.raw = clCreateSubBuffer(L.rgu.raw, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
            CL_CHECK(err);
            mems_.push_back(w.raw);
          }
          return w;
        };
        L.router = view(0, NR, weight_role(p + "ffn_gate_inp.weight"));
        L.gate_sh = view(NRP, Fs, weight_role(p + "ffn_gate_shexp.weight"));
        L.up_sh = view(NRP + Fs, Fs, weight_role(p + "ffn_up_shexp.weight"));
        // (ARC_MT_STACK=1: the shared expert's gate | up stacked for BF16-router layers; zero stage/weight bytes)
        if (L.router_bf16) L.gu_sh = view(NRP, 2 * Fs, kRoles - 1, false);
      } else {
        L.router = make_weight(GGML_Q8_0, q8.data(), q8.size(), NR, E, weight_role(p + "ffn_gate_inp.weight"));
        L.gate_sh = load_w_pad(p + "ffn_gate_shexp.weight", Fs);
        L.up_sh = load_w_pad(p + "ffn_up_shexp.weight", Fs);
      }
      L.down_sh = load_w_pad(p + "ffn_down_shexp.weight", E);
      if (L.gate_sh.N != Fs || L.down_sh.K != Fs) throw std::runtime_error("unexpected shared expert shape");
    }
    const char* names[3] = {"gate", "up", "down"};
    const uint64_t per_expert = (uint64_t)hp.n_ff_exp * E;  // weights of one expert matrix
    if (hp.moe_std) {
      for (int i = 0; i < 3; ++i) {
        const GgufTensor& t = f_.get(p + "ffn_" + names[i] + "_exps.weight");
        const uint64_t K = t.dims.empty() ? 0 : t.dims[0];  // (the shape tested below before anything else of it)
        if (t.dims.size() != 3 || t.dims[2] != (uint64_t)hp.n_expert || t.nelements() != per_expert * hp.n_expert ||
            K != (i == 2 ? (uint64_t)hp.n_ff_exp : (uint64_t)E) ||
            // (every 32-value block type: rows padded with zero blocks as for Gemma 4 26B's (pad_small_block_rows, the
            //  expert file and pin_mtp_experts alike). Flash Next's MTP head files have Q4_0 or Q8_0 experts; Q8_0 was
            //  refused here, "unexpected expert tensor blk.48.ffn_down_exps.weight" (gee456, issue #31, 2026-11-17))
            (K % 256 && !is_per32_type(t.type)))
          throw std::runtime_error("unexpected expert tensor " + t.name);
        if (!is_w8_type(t.type))
          throw std::runtime_error("unsupported expert tensor " + t.name + " (" + ggml_type_name(t.type) + ")");
        if (K % 256 && !stream_) throw std::runtime_error("this model runs with expert streaming only");
        if (!stream_) L.ex_q[i] = upload_padded(t.type, t.data, t.nbytes);
        else stream_bytes_ += t.dims[1] * t.dims[2] * (padded_k((int)K) / 256) * raw_padded_sb_bytes(t.type);
        L.ex_type[i] = t.type;
      }
      if (L.ex_type[0] != L.ex_type[1]) throw std::runtime_error("MoE: gate and up experts of different types");
      return;
    }
    for (int i = 0; i < 3; ++i) {
      const GgufTensor& q = f_.get(p + "ffn_" + names[i] + "_exps.weight");
      const GgufTensor& s = f_.get(p + "ffn_" + names[i] + "_exps.scale");
      if (q.type != GGML_I32 || s.type != GGML_BF16 || q.nbytes != per_expert / 4 * hp.n_expert ||
          s.nbytes != per_expert / 64 * hp.n_expert)
        throw std::runtime_error("unexpected expert tensor " + q.name);
      L.ex_q[i] = buf(q.nbytes, q.data);
      L.ex_s[i] = buf(s.nbytes, s.data);
    }
  }

  // The MTP head's experts (a file of its own, mtp_ext_; QUEUE F34) in one device buffer, each in the expert file's
  // record form (rows padded to whole superblocks, gpu_raw_sb, gate | up | down, 4 KB records: ExpertStore::build),
  // its table row fixed in the expert cache (XCache::pin). Q4_0 head: 512 x ~2.9 MB = ~1.5 GiB, counted in gpu_bytes
  // before the cache is sized, so the cache gives the room.
  // (the record layout of layer il's experts, as ExpertStore::open_or_build lays out a layer)
  ExpertStore::LayerInfo pin_layout(int il, ExpertStore::Src m[3]) const {
    const std::string p = "blk." + std::to_string(il) + ".";
    ExpertStore::LayerInfo li;
    uint64_t sum = 0;
    for (int i = 0; i < 3; ++i) {
      m[i] = ExpertStore::src(f_, p, i);
      li.type[i] = m[i].t->type;
      li.part[i] = m[i].rows * (uint64_t)(padded_k((int)m[i].t->dims[0]) / 256) * raw_padded_sb_bytes(m[i].t->type);
      sum += li.part[i];
    }
    li.rec = (sum + ExpertStore::kAlign - 1) / ExpertStore::kAlign * ExpertStore::kAlign;
    return li;
  }
  size_t pin_bytes(int il) const {  // (a dry load counts them too: --ctx auto)
    ExpertStore::Src m[3];
    return (size_t)hp.n_expert * pin_layout(il, m).rec + 65536;
  }
  void pin_mtp_experts(Layer& L) {
    ExpertStore::Src m[3];
    const ExpertStore::LayerInfo li = pin_layout(L.il, m);
    if ((int)xc_->st.layers.size() <= L.il) xc_->st.layers.resize(L.il + 1);
    xc_->st.layers[L.il] = li;  // (xoff reads the parts' offsets from here; lrec stays 0: the layer is in no pool)
    const int NE = hp.n_expert;
    const size_t bytes = (size_t)NE * li.rec + 65536;  // (+64 KB: the kernels' block reads past a record's end)
    char* base = (char*)zrt::device_alloc(bytes);
    mtp_xbuf_ = base;
    mtp_xbytes_ = bytes;
    gpu_bytes += bytes;
    const int G = 32;  // (experts per batch, built in parallel into pinned host memory, then copied)
    char* host = (char*)zrt::host_alloc((size_t)G * li.rec);
    struct Free { void* p; ~Free() { zrt::mem_free(zrt::C(), p); } } free_host{host};
    for (int e0 = 0; e0 < NE; e0 += G) {
      const int ne = std::min(G, NE - e0);
      memset(host, 0, (size_t)ne * li.rec);
#pragma omp parallel for
      for (int j = 0; j < ne; ++j) {
        uint8_t* dst = (uint8_t*)host + (size_t)j * li.rec;
        for (int i = 0; i < 3; ++i) {
          const GgufTensor& t = *m[i].t;
          const uint32_t ty = li.type[i];
          const size_t sbb = gguf_sb_bytes(ty), bp = raw_padded_sb_bytes(ty), nsb = li.part[i] / bp;
          const int K = (int)t.dims[0], rows = (int)m[i].rows;
          const size_t row1 = (size_t)(e0 + j) * m[i].per + m[i].row0;
          const uint8_t* src;
          std::vector<uint8_t> padded;
          if (K % 256) {
            int blk = 0, bb = 0;
            ggml_block_info(ty, blk, bb);
            padded.resize(nsb * sbb);
            pad_small_block_rows(ty, t.data + row1 * (K / blk) * bb, rows, K, padded.data());
            src = padded.data();
          } else {
            src = t.data + row1 * (K / 256) * sbb;
          }
          for (size_t s = 0; s < nsb; ++s) gpu_raw_sb(ty, src + s * sbb, dst + s * bp);
          dst += li.part[i];
        }
      }
      ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), base + (size_t)e0 * li.rec, host, (size_t)ne * li.rec, nullptr, 0,
                                             nullptr));
      zrt::sync();
    }
    xc_->pin(L.il, base, li.rec);
    zlog::eprintf("inferzero: MTP head experts on the GPU: %.2f GiB (%s)\n", bytes / 1073741824.0,
            ggml_type_name(li.type[0]));
  }

  // Gemma 4 26B-A4B experts of layer L (see layer_gemma_ffn): router rows padded to router_rows() (zeros past the
  // experts), the norms and scales, the experts (streamed: the expert file; else gate / up taken apart from
  // ffn_gate_up_exps, the down rows padded to whole superblocks)
  void load_moe_gemma(Layer& L, const std::string& p) {
    const int E = hp.n_embd, NR = hp.router_rows(), NE = hp.n_expert, F = hp.n_ff_exp;
    const GgufTensor& r = f_.get(p + "ffn_gate_inp.weight");
    if (r.nelements() != (uint64_t)NE * E) throw std::runtime_error("unexpected Gemma 4 router shape");
    // (f32 rows, read by gemv_f32 with f32 inputs; router_rows() of them, zeros past the experts)
    std::vector<float> v((size_t)NR * E, 0.0f);
    dequant_row(r.type, r.data, NE * E, v.data());
    L.router_f32 = buf(v.size() * 4, v.data());
    L.router.N = NR;
    L.router.K = E;
    {
      const GgufTensor& t = f_.get(p + "ffn_gate_inp.scale");
      if (t.nelements() != (uint64_t)E) throw std::runtime_error("unexpected tensor shape: " + p + "ffn_gate_inp.scale");
      std::vector<float> w(E);
      dequant_row(t.type, t.data, E, w.data());
      for (float& x : w) x /= std::sqrt((float)E);  // (llama.cpp gemma4: rms_norm(x) / sqrt(n_embd) * scale)
      L.rnorm = buf((size_t)E * 4, w.data());
    }
    {
      const GgufTensor& t = f_.get(p + "ffn_down_exps.scale");
      if (t.nelements() != (uint64_t)NE) throw std::runtime_error("unexpected tensor shape: " + p + "ffn_down_exps.scale");
      std::vector<float> w(NE);
      dequant_row(t.type, t.data, NE, w.data());
      L.escale = buf((size_t)NE * 4, w.data());
    }
    L.post_ffw1 = load_f32(p + "post_ffw_norm_1.weight");
    L.ffn_norm2 = load_f32(p + "pre_ffw_norm_2.weight");
    L.post_ffw2 = load_f32(p + "post_ffw_norm_2.weight");
    for (int i = 0; i < 3; ++i) {
      const ExpertStore::Src m = ExpertStore::src(f_, p, i);
      const GgufTensor& t = *m.t;
      const int K = (int)t.dims[0];
      if (t.dims.size() != 3 || t.dims[2] != (uint64_t)NE || m.rows != (uint64_t)(i == 2 ? E : F) || K != (i == 2 ? F : E) ||
          !is_w8_type(t.type))
        throw std::runtime_error("unexpected Gemma 4 expert tensor " + t.name);
      L.ex_type[i] = t.type;
      const size_t rows = (size_t)NE * m.rows, prow = (size_t)padded_k(K) / 256 * gguf_sb_bytes(t.type);
      if (stream_) {
        stream_bytes_ += rows * (padded_k(K) / 256) * raw_padded_sb_bytes(t.type);
        continue;
      }
      if (opt.dry) {
        gpu_bytes += rows * (padded_k(K) / 256) * raw_padded_sb_bytes(t.type) + kRawSlack;
        continue;
      }
      int blk = 0, bytes = 0;
      ggml_block_info(t.type, blk, bytes);
      const size_t rb = (size_t)K / blk * bytes;  // (GGUF row bytes)
      std::vector<uint8_t> all(rows * prow);
      for (int e = 0; e < NE; ++e) {
        const uint8_t* src = t.data + ((size_t)e * m.per + m.row0) * rb;
        uint8_t* dst = all.data() + (size_t)e * m.rows * prow;
        if (K % 256) pad_small_block_rows(t.type, src, (int)m.rows, K, dst);
        else memcpy(dst, src, m.rows * rb);
      }
      L.ex_q[i] = upload_padded(t.type, all.data(), all.size());
    }
    if (L.ex_type[0] != L.ex_type[1]) throw std::runtime_error("MoE: gate and up experts of different types");
  }

  void load_attn(Layer& L, const std::string& p) {
    {
      // (Qwen3 dense: q, k, v as one stack, its output rows [q | k | v] as layer_qwen3_attn lays them out; L.wk / L.wv
      //  stay empty. Qwen3-ASR, one token at 2048 of context: q + k + v 0.166 -> 0.139 ms a layer, gate + up (load_weights)
      //  0.437 -> 0.414; generation 23.8 -> 25.1 tok/s, the 2:34 recording's 507 tokens 19.97 -> 19.56 s (mean of 3); logits
      //  bit-identical)
      // (also float ones of the gated attention (a BF16 GGUF: Xiaomi-OCR-0): rows [q + gate | k | v] as layer_attn reads
      //  them, one GEMV for the three)
      const bool stack = (hp.qwen3 || (float_type(f_.get(p + "attn_q.weight").type) && !getenv("ARC_NO_QKV_FLT"))) &&
                         f_.get(p + "attn_q.weight").type == f_.get(p + "attn_k.weight").type &&
                         f_.get(p + "attn_q.weight").type == f_.get(p + "attn_v.weight").type;
      {
        if (stack) {
          L.wq = load_w_stack({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"});
        } else {
          L.wq = load_w(p + "attn_q.weight");
          L.wk = load_w(p + "attn_k.weight");
          L.wv = load_w(p + "attn_v.weight");
        }
        L.wo = load_w(p + "attn_output.weight");
        expect(L.wo, hp.n_embd, -1, p + "attn_output.weight");
        if (hp.attn_gate_sep) {  // (the output gate a matrix of its own, after q | k | v in layer_attn's rows)
          L.wg = load_w(p + "attn_gate.weight");
          expect(L.wg, hp.n_head * hp.head_dim, hp.n_embd, p + "attn_gate.weight");
        }
        expect(L.wq, -1, hp.n_embd, p + "attn_q.weight");
        if (!stack) {
          expect(L.wk, -1, hp.n_embd, p + "attn_k.weight");
          expect(L.wv, -1, hp.n_embd, p + "attn_v.weight");
        }
        L.q_norm = load_f32(p + "attn_q_norm.weight");
        L.k_norm = load_f32(p + "attn_k_norm.weight");
        if (hp.qwen3) {  // (float attention: f32 K / f16 V rows [kv head][ctx][hd], no int8 copy; see q2_init)
          const size_t kvb = (size_t)hp.n_head_kv * ctx * hp.head_dim;
          L.nkv = hp.n_head_kv;
          L.hd = hp.head_dim;
          L.cap = ctx;
          L.i8 = false;
          L.kq = buf(64);
          L.vq = buf(64);
          L.ksc = buf(64);
          L.vsc = buf(64);
          L.kc = buf(kvb * kc_bytes());
          L.vc = buf(kvb * 2);
          fill(L.kc, kvb * kc_bytes());
          fill(L.vc, kvb * 2);
          return;
        }
        // (a layer's rows: the context's, or its ring's, att_cap: Muse Glimmer's sliding layers)
        const size_t cap = (size_t)att_cap(L.att, ctx), kvb = (size_t)hp.n_head_kv * cap * hp.head_dim * 2;
        // int8 attention: K/V int8 in 16-key blocks + scales (Qwen: SB = 1, Qwen4 KV8: 4; sb_opt);
        // f32 attention: f16 K/V rows
        const size_t kvi = opt.attn_int8 ? kvb : 64;
        const size_t scb = opt.attn_int8 ? (size_t)hp.n_head_kv * cap * kv8_sb(hp.head_dim) * 4 : 64;
        const size_t ringb = (size_t)hp.n_head_kv * (size_t)kv8_ring() * hp.head_dim * 2;
        const size_t kcb = opt.attn_int8 ? (ringb ? ringb : 64) : kvb;
        L.kc = buf(kcb);
        L.vc = buf(kcb);
        // (ARC_KV_V4R: V in 4 bits, half of K's bytes; zeros are its empty nibbles, read with a zero scale)
        const size_t vqb = kv_v4r() ? kvi / 4 : kvi / 2;
        L.kq = buf(kvi / 2);
        L.vq = buf(vqb);
        L.ksc = buf(scb);
        L.vsc = buf(scb);
        for (cl_mem m : {L.kc, L.vc}) fill(m, kcb);
        fill(L.kq, kvi / 2);
        fill(L.vq, vqb);
        for (cl_mem m : {L.ksc, L.vsc}) fill(m, scb);
        if (kv_v4w()) {  // (ARC_KV_V4R_WIN: the recent keys' int8 V; zeros are empty tags)
          L.vwin = buf(v4w_bytes());
          fill(L.vwin, v4w_bytes());
        }
      }
    }
    if ((hp.hc || hp.qsa_own) && L.il < (int)hp.qsa_ratio.size() && hp.qsa_ratio[L.il] > 0) {
      L.qr = hp.qsa_ratio[L.il];
      L.ix = load_q8_concat(p + "indexer.k_proj.weight", p + "indexer.q_proj.weight");
      L.ix_kn = load_f32(p + "indexer.k_norm.weight");
      L.ix_qn = load_f32(p + "indexer.q_norm.weight");
      if (hp.qsa_own) {
        if (!f_.find(p + "indexer.k_norm.pre_weight")) throw std::runtime_error("QSA indexer: no indexer.k_norm.pre_weight");
        L.ix_kp = load_f32(p + "indexer.k_norm.pre_weight");
      }
      if (L.ix.N != (1 + hp.qsa_heads) * hp.qsa_dim) throw std::runtime_error("unexpected QSA indexer shape");
      L.pk = buf((size_t)qsa_blocks(ctx) * hp.qsa_dim * 4 + 64);
      L.ixsv = buf((size_t)(1 + kMaxDrafts) * L.ix.N * 4);
      L.qsa_i = qsa_n_++;
      // (its tail page: the QR - 1 raw keys, then 16 bytes, the incomplete block's first member's rotary positions less
      //  its cache position: ops_flashnext.cl QSA_TAIL_POS, fix/qsa-mrope; both inside the 4 KB page qsa_tail_off gives)
      const size_t tail_bytes = (size_t)(L.qr - 1) * hp.qsa_dim * 4 + 16;
      if (tail_bytes > 4096) throw std::runtime_error("QSA: a compress ratio of " + std::to_string(L.qr) + " does not fit its tail page");
    }
  }
  // Binds every loaded QSA layer's tail sub-buffer after all recurrent layers in this stage have allocated conv_state
  // (a stage starting at an attention layer allocates conv_state later; one with no recurrent layer uses qsa_tail_buf_)
  void bind_qsa_tails() {
    if (qsa_n_ == 0) return;
    const int qh = qsa_host();
    if (qh < 0 && !qsa_tail_buf_) {
      const size_t sz = (size_t)qsa_n_ * 4096;
      qsa_tail_buf_ = buf(sz);
      if (!opt.dry) fill(qsa_tail_buf_, sz);
    }
    if (opt.dry) return;
    cl_mem parent = qh >= 0 ? layers_[qh].conv_state : qsa_tail_buf_;
    const size_t base = qh >= 0 ? qsa_tail_off(0) : 0;
    auto bind_one = [&](Layer& L) {
      if (L.qsa_i < 0 || L.qtail) return;
      const size_t tail_bytes = (size_t)(L.qr - 1) * hp.qsa_dim * 4 + 16;
      cl_buffer_region r{base + (size_t)L.qsa_i * 4096, tail_bytes};
      cl_int err;
      L.qtail = clCreateSubBuffer(parent, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &r, &err);
      CL_CHECK(err);
      mems_.push_back(L.qtail);
    };
    for (auto& L : layers_) bind_one(L);
    if (mtp_block_) bind_one(mtp_);
  }

