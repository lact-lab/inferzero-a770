// Loading a model: engine options, tokenizer, encoders, the Server around them.
// Included by tools/server.cpp only, at the place it was cut from (after class Server); not a header of its
// own. Split out of tools/server.cpp unchanged on 2026-10-24 (QUEUE item 11).

// ---------------------------------------------------------------- loading a model
// the files next to a model ("-m model.gguf" without a folder: the current one; an unreadable folder: none)
static std::vector<std::filesystem::directory_entry> model_dir_files(const std::string& model) {
  std::filesystem::path dir = std::filesystem::path(model).parent_path();
  if (dir.empty()) dir = ".";
  std::vector<std::filesystem::directory_entry> out;
  std::error_code ec;
  for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) out.push_back(*it);
  return out;
}
// the model's own projector next to it, or "" (and the log says when the folder has others: --mmproj takes one)
static std::string own_mmproj(const std::string& model) {
  const auto own = model_mmprojs(std::filesystem::path(model));
  if (!own.empty()) return own[0].string();
  int others = 0;
  for (const auto& de : model_dir_files(model))
    others += de.path().extension() == ".gguf" && lower_ascii(de.path().filename().string()).find("mmproj") != std::string::npos;
  if (others)
    zlog::eprintf("vision: %d projector file(s) next to the model, none named after it (a folder of several models): "
                    "--mmproj FILE uses one\n", others);
  return "";
}
struct ServeOpts {
  EngineOptions eo;
  bool ctx_auto = false;
  bool warm_prompt = true;  // (the server's start: also a long warm-up prompt; a switch for a request skips it)
  std::string webui, mmproj, sess_dir;
  int think_budget = -1;
  bool preserve_thinking = false;
  double sess_gb = 0.0;
  bool prefix_cache = true;
  double prefix_gb = 8.0;  // all models' saved system prompts together (0 = no limit)
  int img_min = 0, img_max = 0;  // image tokens per image (0 = the encoder's default)
  bool budget_given = false;     // --budget: no automatic choice of resident weights
  bool dflash_auto = true;       // inferzero, with MTP: a DFlash2 drafter found for the model drafts too (--no-dflash: not)
  size_t whisper_bytes = 0;      // GPU memory of the Whisper engine loaded before the model (--whisper): kept free
  Json whisper_props;            // its /props entry
  // --asr-slots: Qwen3-ASR parts decoded together (1-4; each slot past the first ~0.55 GiB of GPU memory, faster only
  // for clips of more than 4 minutes: the 14-minute file 129 -> 80 s with 4; 1 by default since 2026-10-30)
  int asr_slots = 1;
  // --gpus N: the model split over N GPUs (zero/mgpu): the server drives shard 0, its calls mirrored on the others.
  // Text only for now: the tensor split takes Qwen3.5 / 3.6 / 3.8, Flash Next and DeepSeek-V4.1, the layer split
  // Qwen's dense and standard MoE models; no MTP / DFlash2, images, saved prompts or sessions on either (the GPU and
  // host snapshots do run; the kernels' warm-up runs on every GPU since 2026-11-27, #102)
  int gpus = 1;
  // --split layer (zero/mgpu/engine_pp.h): the GPUs as stages over ranges of the layers instead (--split tensor, the
  // default: each layer's matrices split); --tensor-split a,b,...: GPU g's share of the layers (GPU 0: the last ones)
  bool split_layer = false;
  std::vector<double> shares;
};
// the engine a Loaded refers to: its own, or shard 0 of its TpEngine (which owns and frees it)
struct EngineHold {
  bool own = true;
  void operator()(Engine* e) const {
    if (own) delete e;
  }
};
// a split model: deleted, unless a GPU fault left a thread running on it (TpEngine::faulted: then left for good)
struct TpHold {
  void operator()(TpEngine* t) const {
    if (t && t->faulted()) {
      t->disarm(true);
      zlog::eprintf("multi-GPU: the split model's memory is left after a GPU fault: restart the server to free it\n");
      return;
    }
    delete t;
  }
};
struct Loaded {  // destroyed in reverse order: the server before the tokenizer and engine it refers to
  std::unique_ptr<TpEngine, TpHold> tp;  // (--gpus: the split model, freed after everything that uses its shard 0)
  std::unique_ptr<PpEngine> pp;  // (--split layer: the stages, freed after everything that uses the last one)
  std::unique_ptr<Engine, EngineHold> eng;
  std::unique_ptr<Tokenizer> tok;
  std::unique_ptr<Server> srv;
  std::string alias, path;
};
// general.architecture from a GGUF's header, without parsing the rest: every key read until that one (converters
// write general.* first, but nothing requires it), each other value skipped by its size, a string array (the
// vocabulary) string by string. "" when not found, not a GGUF, or the header is damaged: a key count over 65,536, a
// key or a string over 1 MiB, a nested array, or a read past the file's end (audit 2026-11-28).
static std::string gguf_arch_peek(const std::string& path) {
  FILE* f = plat::fopen_path(std::filesystem::path(path), "rb");  // (the narrow name, as GgufFile opens it)
  if (!f) return "";
  struct Close { FILE* f; ~Close() { fclose(f); } } close{f};
  auto rd = [&](void* p, size_t n) { return fread(p, 1, n, f) == n; };
  auto skip = [&](uint64_t n) { return n <= (1ull << 40) && plat::fseek64(f, (int64_t)n, SEEK_CUR) == 0; };
  char magic[4];
  uint32_t ver = 0;
  uint64_t nt = 0, nkv = 0;
  if (!rd(magic, 4) || memcmp(magic, "GGUF", 4) || !rd(&ver, 4) || !rd(&nt, 8) || !rd(&nkv, 8)) return "";
  if (nkv > 65536) return "";
  const uint64_t kMaxStr = 1ull << 20;
  auto len = [&](uint64_t& n) { return rd(&n, 8) && n <= kMaxStr; };
  static const int sizes[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};  // (by GGUF value type; 8 string, 9 array)
  for (uint64_t i = 0; i < nkv; ++i) {
    uint64_t n = 0;
    std::string key;
    uint32_t t = 0;
    if (!len(n)) return "";
    key.resize((size_t)n);
    if ((n && !rd(&key[0], (size_t)n)) || !rd(&t, 4) || t > 12) return "";
    if (t == 8) {
      if (!len(n)) return "";
      if (key == "general.architecture") {
        std::string val((size_t)n, '\0');
        return n == 0 || rd(&val[0], (size_t)n) ? val : "";
      }
      if (!skip(n)) return "";
    } else if (t == 9) {
      uint32_t et = 0;
      uint64_t cnt = 0;
      if (!rd(&et, 4) || !rd(&cnt, 8) || et > 12 || et == 9) return "";  // (nested arrays: never written; stop)
      if (et == 8) {
        for (uint64_t j = 0; j < cnt; ++j)
          if (!len(n) || !skip(n)) return "";
      } else if (cnt > (1ull << 40) / sizes[et] || !skip(cnt * sizes[et])) {
        return "";
      }
    } else if (!skip(sizes[t])) {
      return "";  // (a seek past the end succeeds: the next read fails, and ends the search there)
    }
  }
  return "";
}

static std::unique_ptr<Loaded> load_model(const std::string& model, const std::string& alias, ServeOpts so) {
  auto L = std::make_unique<Loaded>();
  L->alias = alias;
  L->path = model;
  zlog::eprintf("inferzero-server: loading %s\n", model.c_str());
  // (an iGPU's share on Linux counts the RAM available now, the model before this one unloaded: the catalog's plans
  //  (--ctx auto) and the engine's count the same figure in this load. #127)
  Engine::note_ram_available();
  const ServeOpts so_given = so;  // (failsafe: a split that cannot load loads on one GPU with these)
  // (a layer split keeps MTP since 2026-12-10, T030: its last stage drafts, every stage verifies and rolls its own
  //  state back. The tensor split keeps copy drafting only)
  if (so.gpus > 1) {
    // (said, not dropped silently: --mmproj was accepted with --gpus 2 and /props said vision: false with no line
    //  why; catduckgnaf, issue #59)
    if (!so.mmproj.empty() && so.mmproj != "-")
      LOG_WRN("--gpus %d: images are not read with a split model yet; %s is not loaded (text only)\n", so.gpus,
              so.mmproj.c_str());
    if (so.eo.mtp && !so.split_layer)
      LOG_INF("--gpus %d: MTP is off for a tensor split for now; a layer split (--split layer) keeps it\n", so.gpus);
    if (!so.eo.dflash.empty())
      LOG_INF("--gpus %d: DFlash2 is off for a split model for now\n", so.gpus);
    if (so.eo.copy_draft || (getenv("ARC_COPY_DRAFT") && atoi(getenv("ARC_COPY_DRAFT")) != 0))
      LOG_INF("--gpus %d: copy drafting on; verification and rollback run on every shard\n", so.gpus);
    if (!so.split_layer && !so.shares.empty())
      LOG_WRN("--tensor-split is for --split layer (each GPU's share of the layers); the tensor split ignores it\n");
    if (!so.split_layer) so.eo.mtp = false;
    so.eo.dflash.clear();
    so.dflash_auto = false;
    so.mmproj = "-";
    so.prefix_cache = false;
    so.sess_gb = 0;
  }
  EngineOptions eo = so.eo;
  eo.state_snaps = 3;  // (kSnaps, server.cpp: the memory a model that nearly fills a discrete card keeps for them)
  eo.ckpt_gb = prompt_ckpt_gb();  // (the prompt checkpoints' host RAM, planned at load: server_chat.h)
  // (--mtp-model: the head or drafter of one model; the engine decides whether it fits (its own test, Qwen heads and
  //  Gemma drafters alike) and, for another model after a switch, says so and loads that one as without it)
  eo.mtp_model_soft = true;
  bool dfl_auto = false;
  // (not for the models whose engine refuses DFlash2: Gemma 4 (its own drafter), DeepSeek-V4.1, Inkling 2. A drafter
  //  of matching sizes found for one would fail its load; 2026-11-27)
  const std::string arch = gguf_arch_peek(model);
  const bool dfl_none = arch == "gemma4" || arch == "deepseek41" || arch == "inkling2" || arch == "inkling2_loop";
  if (eo.mtp && eo.dflash.empty() && so.dflash_auto && !dfl_none) {  // (before --ctx auto: the drafter takes GPU memory)
    eo.dflash = find_dflash(model);
    dfl_auto = !eo.dflash.empty();
    if (!eo.dflash.empty()) zlog::eprintf("DFlash2 drafter found: %s (--no-dflash: MTP block only)\n", eo.dflash.c_str());
  }
  if (eo.mtp && !eo.mtp_block && eo.dflash.empty()) {
    zlog::eprintf("--draft dflash: no DFlash2 drafter for this model, the MTP block drafts\n");
    eo.mtp_block = true;
  }
  if (eo.mtp && !eo.dflash.empty())
    zlog::eprintf("drafting: %s\n", eo.mtp_block ? "DFlash2 and the MTP block (where the file has one), picked per step"
                                                 : "DFlash2 only (no MTP block)");
  // Gemma 4 with an image projector: an image's tokens attend to each other both ways, so one image is one forward
  // step; the steps must hold the largest image (resident E4B weights otherwise step through prompts in 512s)
  if (so.mmproj != "-") {
    bool gemma = false, proj = false;
    try {  // (E2B / E4B, with per-layer embeddings, process images causally in any steps)
      const GgufFile g(model);
      gemma = g.get_str("general.architecture", "") == "gemma4" && g.get_int("gemma4.embedding_length_per_layer_input", 0) == 0;
    } catch (const std::exception&) {
    }
    if (gemma && so.mmproj.empty()) proj = !model_mmprojs(model).empty();
    if (gemma && (proj || !so.mmproj.empty())) eo.min_chunk = std::max(so.img_max, 2048);
  }
  AutoCtx used_ctx;  // (--ctx auto's count, for the log's memory line)
  std::vector<double> pp_host_gb;  // (--split layer, --ctx auto: each stage's weights in host memory from its probe)
  bool have_ctx = false;
  if (so.ctx_auto) {
    const size_t enc = encoder_reserve(model, so.mmproj, so.img_max) + so.whisper_bytes;
    if (enc) zlog::eprintf("--ctx auto: %.2f GiB kept for the image / audio encoders%s\n", enc / 1073741824.0, so.whisper_bytes ? " and speech to text" : "");
    // (a split model, --gpus N: the probe is shard 0 of N, the largest (it takes the extra unit of a count that does
    //  not divide, the shared expert, ...): its weights, buffers and its share of the KV against GPU 0's memory. Before,
    //  it sized the whole model on one GPU, where a model bigger than one GPU got the 4096 floor. A model that cannot be
    //  split: the one-GPU probe, as the load then falls back to one GPU)
    // (--split layer: every stage probed on its GPU with its layers; the context is the smallest that every stage
    //  fits, resident only when every stage's weights are, each stage's host-memory weights its own)
    auto probe_pp = [&](EngineOptions o) {
      PpEngine::open(so.gpus);
      const std::vector<int> c = PpEngine::cut(model, so.gpus, so.shares);
      zrt::Dev* const saved = zrt::cur;
      struct Back { zrt::Dev* s; ~Back() { zrt::cur = s; } } back{saved};
      AutoCtx m;
      double min_budget = -1;
      pp_host_gb.assign(so.gpus, -1.0);
      for (int r = 0; r < so.gpus; ++r) {
        zrt::cur = zrt::devs[PpEngine::gpu_of(r, so.gpus)];
        const AutoCtx s = auto_ctx(model, PpEngine::stage_options(o, c, r), so.budget_given, r + 1 == so.gpus ? enc : 0);
        zlog::eprintf("--ctx auto: stage %d (GPU %d, layers %d-%d): %d tokens\n", r, PpEngine::gpu_of(r, so.gpus), c[r],
                      c[r + 1] - 1, s.ctx);
        if (s.host_gb > 0) pp_host_gb[r] = s.host_gb;
        if (s.budget_gb >= 0) min_budget = min_budget < 0 ? s.budget_gb : std::min(min_budget, s.budget_gb);
        if (r == 0 || s.ctx < m.ctx) {
          const bool res = r == 0 ? s.resident : m.resident && s.resident;
          m = s;
          m.resident = res;
        } else {
          m.resident = m.resident && s.resident;
        }
      }
      m.host_gb = 0;  // (each stage's own: pp_host_gb)
      // (the W8 budget and the forced tight plan are one stage's, and the load gives them to every stage: the smallest
      //  budget of the stages (a stage planned just in time keeps every stage from going resident past its plan), the
      //  tight plan never (each stage's host weights are its own, pp_host_gb). Item 3 C's self review, 2026-12-02)
      m.budget_gb = min_budget;
      m.tight = false;
      return m;
    };
    auto probe = [&](EngineOptions o) {
      if (so.gpus > 1 && so.split_layer) {
        try {
          return probe_pp(o);
        } catch (const std::exception& e) {
          LOG_WRN("--ctx auto: the layer split over %d GPUs could not be sized (%s): sized as on one GPU\n", so.gpus, e.what());
          pp_host_gb.clear();
        }
      } else if (so.gpus > 1) {
        EngineOptions s = o;
        s.tp_size = so.gpus, s.tp_rank = 0;
        try {
          return auto_ctx(model, s, so.budget_given, enc);
        } catch (const std::exception& e) {
          LOG_WRN("--ctx auto: the split over %d GPUs could not be sized (%s): sized as on one GPU\n", so.gpus, e.what());
        }
      }
      return auto_ctx(model, o, so.budget_given, enc);
    };
    AutoCtx a = probe(eo);
    // (--mtp on a card it leaves little context: a smaller prompt chunk before a smaller context, server_catalog.h;
    //  with the drafter first: it is dropped only when even the smaller chunk leaves it under kDflashMinCtx. Before
    //  2026-11-22 it was dropped first, so a 16 GB card lost it where 2,048 or 1,024 would have kept it; repair list B4)
    if (dfl_auto && eo.mtp_block && a.ctx < kDflashMinCtx) {
      EngineOptions e2 = eo;
      const AutoCtx t = mtp_trade_chunk(e2, a, probe, false);
      if (t.ctx >= kDflashMinCtx) {
        zlog::eprintf("--ctx auto: with the DFlash2 drafter, prompt chunks of %d tokens for %d tokens of context\n", e2.chunk, t.ctx);
        eo = e2, a = t;
      } else {  // (a drafter that leaves little context even so: the MTP block only)
        zlog::eprintf("DFlash2 drafter not used: it would leave %d tokens of context (--dflash DIR: use it anyway)\n", t.ctx);
        eo.dflash.clear();
        a = probe(eo);
      }
    }
    a = mtp_trade_chunk(eo, a, probe, true);
    // (a MoE model's 8,192-token chunk where it costs nothing, server_catalog.h; one GPU only, as the model list counts
    //  it: a split's sizing is its own, the repair list B5)
    if (so.gpus <= 1) a = moe_grow_chunk(model, eo, a, probe, true);
    // (a split model whose shard does not fit either: the floor, as before; the split's own load checks each GPU and
    //  falls back to one GPU, where the refusal below then speaks)
    if (a.ctx <= 0 && so.gpus > 1) a.ctx = 4096;
    if (a.ctx <= 0) {  // (refused here, before any GPU memory is taken: a switch goes back to the model before it)
      char b[400];
#ifdef _WIN32
      const char* giver = "Windows gives the GPU";
#else
      const char* giver = "the driver gives the GPU";  // (#99: the line said Windows on Linux too)
#endif
      snprintf(b, sizeof b, "it does not fit in the GPU memory%s: it needs %.1f GiB without any context, %.1f GiB are kept "
                            "for the encoders and speech to text, and %s %.1f GiB now. Unloading speech "
                            "to text (Settings, GPU memory) or a smaller model leaves it room",
               enc ? " next to the image / audio encoders and speech to text" : "",
               (a.weights + a.mtp + a.buffers) / 1073741824.0, enc / 1073741824.0, giver, a.dev / 1073741824.0);
      throw std::runtime_error(b);
    }
    eo.ctx = a.ctx;
    used_ctx = a, have_ctx = true;
    // (the chosen probe's own W8 budget, AutoCtx::budget_gb: a plan that fell back to the weights just in time loads
    //  them so; with the default budget the load kept them resident, past what the plan counted. Item 3 C, 2026-12-02)
    if (!so.budget_given) eo.w8_budget_gb = a.budget_gb >= 0 ? a.budget_gb : a.resident ? 1e9 : eo.w8_budget_gb;
    // (the weights the probe put in host memory: the load puts the same, not fewer when RAM got scarcer since, so the
    //  context chosen still fits on the GPU)
    // (the image / audio encoders' reserve pushing weights to host memory: said with the amount, and that --mmproj -
    //  frees the room. The reserve itself is kept (the user, 2026-12-03: images always work; text is slower where the
    //  model barely fits). The amount: the chosen form's probe again without the encoders' part, one more dry load,
    //  only where the probe put weights in host memory. One GPU only: a split's stages are sized each on its own)
    const size_t img = enc - so.whisper_bytes;
    if (a.host_gb > 0 && img > 0 && eo.host_weights_gb < 0 && so.gpus <= 1) {
      try {
        int trained = 32768;
        {
          const GgufFile g(model);
          trained = (int)g.get_int(g.get_str("general.architecture") + ".context_length", 32768);
        }
        EngineOptions e2 = eo;
        e2.tight = eo.tight || a.tight;
        e2.ctx = std::min(16384, trained);  // (as auto_ctx's probe)
        e2.dry = true;
        e2.stream_reserve = std::max(e2.stream_reserve, (size_t)so.whisper_bytes);
        Engine p(model, e2);
        const double without = (double)p.host_weight_bytes() / 1073741824.0, more = a.host_gb - without;
        if (more > 0.005)
          zlog::eprintf("--ctx auto: the encoders' %.2f GiB put %.2f GiB more of the weights in host memory (%.2f GiB in "
                        "all; text is slower for it). --mmproj - (no images or audio) leaves them on the GPU\n",
                        img / 1073741824.0, more, a.host_gb);
      } catch (const std::exception& e) {
        LOG_DBG("--ctx auto: the weights without the encoders' reserve not sized (%s)\n", e.what());
      }
    }
    if (a.host_gb > 0 && eo.host_weights_gb < 0) eo.host_weights_gb = a.host_gb;
    if (a.tight) eo.tight = true;  // (the tight plan the probe forced: its chunks and rings, item 3 C)
  } else if (so.gpus <= 1 && !so.budget_given && eo.ctx > 0) {
    // (a --ctx given on a dense model, one GPU: the fastest form of the weights that holds it (auto_ctx's asked), not
    //  the default budget's form whatever the context: a resident copy that left the context no room paged, and the
    //  memory tiers (just in time, host weights) went unused. A MoE model keeps its own tiers (the expert cache shrinks
    //  for the context, the RAM tier and the SSD hold the rest). Item 3 C, the user, 2026-12-02)
    bool moe = false;
    try {
      const GgufFile g(model);
      moe = g.get_int(g.get_str("general.architecture", "") + ".expert_count", 0) > 0;
    } catch (const std::exception&) {
    }
    if (!moe) {
      const size_t enc = encoder_reserve(model, so.mmproj, so.img_max) + so.whisper_bytes;
      const AutoCtx a = auto_ctx(model, eo, false, enc, eo.ctx);
      if (a.budget_gb >= 0) eo.w8_budget_gb = a.budget_gb;
      if (a.host_gb > 0 && eo.host_weights_gb < 0) eo.host_weights_gb = a.host_gb;
      if (a.tight) eo.tight = true;
    }
  }
  eo.stream_reserve = encoder_reserve(model, so.mmproj, so.img_max) + so.whisper_bytes;  // (streamed experts' cache)
  if (so.gpus > 1) {
    // (failsafe: a model that cannot be split (Gemma 4 for transcripts) or a split that fails to load
    //  (memory, the GPUs' layouts) loads on one GPU instead, with every feature, rather than failing the server)
    try {
      if (so.split_layer) L->pp.reset(new PpEngine(model, eo, so.gpus, so.shares, pp_host_gb));
      else L->tp.reset(new TpEngine(model, eo, so.gpus));
    } catch (const std::exception& e) {
      zlog::eprintf("multi-GPU: %s; loading %s on one GPU instead\n", e.what(), alias.c_str());
      ServeOpts one = so_given;
      one.gpus = 1;
      one.split_layer = false;
      return load_model(model, alias, one);
    }
    if (L->pp) {  // (the last stage, on GPU 0, is the server's engine: zero/mgpu/engine_pp.h)
      L->pp->serve();
      L->eng = std::unique_ptr<Engine, EngineHold>(&L->pp->last(), EngineHold{false});
    } else {
      L->tp->serve();
      L->eng = std::unique_ptr<Engine, EngineHold>(&L->tp->shard(0), EngineHold{false});
    }
  } else {
    L->eng = std::unique_ptr<Engine, EngineHold>(new Engine(model, eo));
  }
  Engine& eng = *L->eng;
  L->tok = std::make_unique<Tokenizer>(eng.gguf());
  zlog::eprintf("loaded in %.1f s | %d layers | ctx %d%s | chunk %d | GPU %.2f GiB%s | weights %s\n", eng.load_ms / 1000,
          eng.hp.n_layer, eng.ctx, eng.slot_count() > 1 ? (" in each of " + std::to_string(eng.slot_count()) + " slots").c_str() : "",
          eng.max_chunk, eng.gpu_bytes / 1073741824.0, L->pp ? (" on GPU 0, the last of " + std::to_string(so.gpus) + " stages").c_str() : so.gpus > 1 ? (" on each of " + std::to_string(so.gpus) + " GPUs").c_str() : "",
          eng.w8_resident ? "W8 resident" : "W8 just-in-time");
  // (the resident decoded copy said with its size and how to cap it: --ctx auto keeps it whenever memory allows, so a
  //  big-memory PC can give it many GiB; the user's rule of 2026-12-02, "user must be aware of this", item 3 C)
  if (const double w8b = eng.w8_resident_bytes(); w8b > 0 && !so.budget_given)
    LOG_INF("W8 resident for faster prompts: %.2f GiB of %s hold the decoded weights, beside the model's %.2f GiB (a "
            "speed choice, not a leak); --budget 0 frees it, prompts then decode the weights each time\n",
            w8b / 1073741824.0, zrt::integrated() ? "system RAM (the GPU's share)" : "GPU memory",
            gguf_bytes(model) / 1073741824.0);
  // (a context given with --ctx, not auto: the same check as runz's, Engine::fits_share, which counts drafting's
  //  memory as plain's. Before 2026-11-21 the server checked nothing here, and a --ctx past the card's share paged
  //  without a word: a 16 GB A770's 27B at 92K with --mtp, 11 tok/s, issue #45. It warns; the context stays the one
  //  asked for)
  if (!so.ctx_auto && so.gpus <= 1 && !eng.fits_share()) {
    const double GiB = 1073741824.0;
    const int fit = eng.max_fitting_ctx();
    LOG_WRN("does not fit: %.2f GiB of GPU memory for a context of %d%s%s, over the %.2f GiB share less %.1f for the "
            "driver; expect paging and far lower speeds (%s)\n",
            eng.gpu_bytes / GiB, eng.ctx, eo.mtp ? " with drafting" : "",
            eng.host_weight_bytes() ? (", " + std::to_string((int)(eng.host_weight_bytes() / 1048576)) + " MiB of the weights in host memory too").c_str() : "",
            eng.device_mem() / GiB, Engine::driver_slack() / GiB,
            fit > 0 ? ("--ctx " + std::to_string(fit) + " (every weight on the GPU) or --ctx auto fits").c_str()
                    : "no context fits: a smaller model, or --ctx auto");
  }
  // (a layer split with --ctx given: the same check per stage, each on its own GPU (zrt::cur: device_mem reads the
  //  thread's GPU). It said nothing before, and a --ctx past a stage's card paged there unseen; QUEUE's layer-split
  //  memory row, 2026-11-23. The stage's weights in RAM, if any, are said with it)
  if (!so.ctx_auto && L->pp) {
    const double GiB = 1073741824.0;
    // (restored by a scope guard, as PpEngine's Back: a throw in the checks or the strings must not leave the server's
    //  thread on the last stage's GPU; the Researcher's review of 78ad6ba)
    struct Back { zrt::Dev* s; ~Back() { zrt::cur = s; } } back{zrt::cur};
    const int n = L->pp->stages();
    for (int r = 0; r < n; ++r) {
      zrt::cur = zrt::devs[PpEngine::gpu_of(r, n)];
      Engine& se = L->pp->stage(r);
      if (se.fits_share()) continue;
      const int fit = se.max_fitting_ctx();
      LOG_WRN("does not fit on GPU %d (the stage of layers %d-%d): %.2f GiB of its %.2f GiB share less %.1f for the driver "
              "for a context of %d%s; expect paging there (%s)\n",
              PpEngine::gpu_of(r, n), std::max(0, se.opt.pp_begin), (se.opt.pp_end < 0 ? se.hp.n_layer : se.opt.pp_end) - 1,
              se.gpu_bytes / GiB, se.device_mem() / GiB, Engine::driver_slack() / GiB, se.ctx,
              se.host_weight_bytes() ? (", " + std::to_string((int)(se.host_weight_bytes() / 1048576)) + " MiB of its weights in host memory").c_str() : "",
              fit > 0 ? ("this stage fits --ctx " + std::to_string(fit) + "; --ctx auto takes the smallest over the stages").c_str()
                      : "no context fits this stage: --tensor-split for fewer of its layers, or --ctx auto");
    }
  }
  // (a tensor split with --ctx given: each GPU's part, TpEngine::fit_warnings. It said nothing before: four B60s on a
  //  1 TB box ran every --ctx given, the parts past a card paged to RAM, #131, 2026-12-10)
  if (!so.ctx_auto && L->tp)
    for (const std::string& w : L->tp->fit_warnings()) LOG_WRN("%s\n", w.c_str());
  try {  // (the log's model and memory lines, docs/logging.md; /metrics' model_info: never a reason the load fails)
    const auto& h = eng.hp;
    // (general.file_type as llama.cpp names it: the main quant; a mixed file such as UD-Q4_K_XL says its base)
    static const std::map<int, const char*> kFt = {
        {0, "F32"}, {1, "F16"}, {2, "Q4_0"}, {3, "Q4_1"}, {7, "Q8_0"}, {8, "Q5_0"}, {9, "Q5_1"}, {10, "Q2_K"},
        {11, "Q3_K_S"}, {12, "Q3_K_M"}, {13, "Q3_K_L"}, {14, "Q4_K_S"}, {15, "Q4_K_M"}, {16, "Q5_K_S"}, {17, "Q5_K_M"},
        {18, "Q6_K"}, {19, "IQ2_XXS"}, {20, "IQ2_XS"}, {21, "Q2_K_S"}, {22, "IQ3_XS"}, {23, "IQ3_XXS"}, {24, "IQ1_S"},
        {25, "IQ4_NL"}, {26, "IQ3_S"}, {27, "IQ3_M"}, {28, "IQ2_S"}, {29, "IQ2_M"}, {30, "IQ4_XS"}, {31, "IQ1_M"},
        {32, "BF16"}, {36, "TQ1_0"}, {37, "TQ2_0"}};
    std::string ftype = "unknown";
    try {
      const int ft = (int)eng.gguf().get_int("general.file_type", -1);
      const auto it = kFt.find(ft);
      ftype = it != kFt.end() ? it->second : ft >= 0 ? "type " + std::to_string(ft) : "unknown";
    } catch (const std::exception&) {}
    zlog::eprintf("model: %s, %d layers, embedding %d, heads %d / kv %d, head %d, ffn %d, vocab %d, trained ctx %lld%s, "
                  "file %.2f GiB, %s\n", h.arch.c_str(), h.n_layer, h.n_embd, h.n_head, h.n_head_kv, h.head_dim,
                  h.n_ff, h.n_vocab, (long long)eng.gguf().get_int(h.arch + ".context_length", 0),
                  h.n_expert ? (", experts " + std::to_string(h.n_expert) + " (" + std::to_string(h.n_expert_used) + " used)").c_str() : "",
                  gguf_bytes(model) / 1073741824.0, ftype.c_str());
    // (only when the count is known: an old ctx-auto.txt row has no parts; "left" only for one slot on one GPU: with
    //  --slots the context is one slot's, with --gpus the count is one GPU's (the split's own load checks each))
    if (have_ctx && used_ctx.dev > 0 && used_ctx.weights > 0) {
      const double g = 1073741824.0;
      const bool one = eng.slot_count() <= 1 && so.gpus <= 1;
      // (the resident W8 of ARC_W8_PARTIAL_GB, made after the context in the room it left: a term of its own, taken
      //  from "left"; joshdev-de, issue #27: the line said 7.33 GiB left with 7.43 GiB of it in use)
      const double w8p = eng.w8_partial_bytes();
      // (one slot on one GPU: the loaded engine's own parts, not the dry plan's. The plan sized its buffers at the
      //  default chunk while the load took another (mtp_trade_chunk: a B60's 27B at 262K, chunk 1024, ~1.2 GiB less),
      //  and the resident W8 above was sized from what was really allocated: the line mixed the two and said "left
      //  -0.53" where 0.65 GiB were free by the engine's count (skipzx, #117). Its weights hold the resident W8 copy
      //  (made before mem_load_ is taken): a term of its own here)
      Engine::MemParts mp{used_ctx.weights, used_ctx.mtp, used_ctx.buffers, used_ctx.context};
      if (one) {
        mp = eng.mem_parts(eng.ctx);
        mp.weights = std::max(0.0, mp.weights - w8p);
      }
      // (the expert cache's staging and margin, sized to the rest of the share: a term of its own, taken from "left",
      //  which said 0.78 on Inkling 2 Mini for it and read as 0.70 GiB planned too high; item 3 C, 2026-12-02)
      const double xr = one ? (double)eng.expert_room_bytes() : 0.0;
      const double left = used_ctx.dev - used_ctx.keep - used_ctx.snap - used_ctx.reserve - mp.weights - mp.mtp -
                          mp.buffers - mp.context - w8p - xr;
      char tail[128] = "", xs[48] = "";
      if (xr > 0) snprintf(xs, sizeof xs, " + expert staging %.2f", xr / g);
      if (one && w8p > 0) snprintf(tail, sizeof tail, " + resident W8 %.2f%s + left %.2f", w8p / g, xs, left / g);
      else if (one) snprintf(tail, sizeof tail, "%s + left %.2f", xs, left / g);
      LOG_INF("memory (--ctx auto): device %.2f GiB = kept free %.2f + snapshots %.2f + encoders / speech %.2f + "
              "weights %.2f + MTP / drafter %.2f + buffers %.2f + context %.2f%s (%.1f MiB per 1K tokens)%s\n",
              used_ctx.dev / g, used_ctx.keep / g, used_ctx.snap / g, used_ctx.reserve / g, mp.weights / g,
              mp.mtp / g, mp.buffers / g, mp.context / g, one ? "" : " (one slot, one GPU)",
              used_ctx.per_1k / 1048576.0, tail);
    }
    zmet::loaded(alias, h.arch, eng.ctx, so.gpus, (double)eng.gpu_bytes);
  } catch (const std::exception& e) {
    LOG_WRN("model information incomplete: %s\n", e.what());
  }
  bool warmed = false;  // (the kernels compiled now, first start after an update: the audio encoder's too, below)
  {  // compile kernels before serving (all of the generation's after an update)
    // (a split model too since 2026-11-27: the calls below are mirrored on every shard / stage, each building its own
    //  GPU's kernels (the shards at once, the stages in turn). Before, only one GPU warmed up: zchef2k's first request
    //  on 2 x A770, --split layer, took ~15 s, its kernels compiling; #102. The split's own marker: its shape, every
    //  stage's layers and GPU, and the sums' kernels (tp.cl), so a one-GPU run's marker does not stand for it)
    std::string split_key;
    if (L->tp) {
      std::ifstream f(eng.opt.kernel_dir + "/tp.cl", std::ios::binary);
      const std::string tp_src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      split_key = "|tp" + std::to_string(so.gpus) + "|" + std::to_string(ClRt::fnv1a(tp_src));
    } else if (L->pp) {
      split_key = "|pp" + std::to_string(L->pp->stages());
      for (int r = 0; r < L->pp->stages(); ++r) {
        const Engine& se = L->pp->stage(r);
        split_key += "|" + std::to_string(se.opt.pp_begin) + "-" + std::to_string(se.opt.pp_end) + "@" + se.gpu_id();
      }
    }
    const auto tw = std::chrono::steady_clock::now();
    loadp::busy("warming up the kernels (first start after an update: up to a minute)");
    // (a tokenizer that gives no token for "Hi": no warm-up, the kernels compile on the first request. #102, a tiny
    //  test model whose vocabulary encoded it to nothing, and [0] read past the end)
    const std::vector<int> hi = L->tok->encode("Hi", false);
    if (hi.empty()) LOG_WRN("warm-up skipped: the tokenizer gives no token for \"Hi\"\n");
    if (!hi.empty() && (warmed = eng.warm_up_once(hi[0], so.warm_prompt, split_key)))
      zlog::eprintf("kernels warmed up for this model in %.1f s (once after an update)%s\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count(),
              L->tp || L->pp ? (", on " + std::to_string(so.gpus) + " GPUs").c_str() : "");
    // (Inkling 2's DSpark drafter: its first draft in a process costs ~150-200 ms, every start, the kernel cache
    //  warm or not (zero/engine_dspark.h, docs/inkling2.md): paid here, not by the first answer. runz keeps it)
    if (eng.dsp_on() && eng.ctx > 16 && !hi.empty()) {
      const int t = hi[0];
      eng.forward(&t, 1);
      const std::vector<int> d = eng.mtp_draft(t, eng.opt.mtp_drafts);
      if (!d.empty()) {
        eng.verify(t, d);
        eng.verify_done(0);
      }
      eng.reset();
    }
  }
  // (ARC_GEMM_PLAN=1: the routes the warm-up took, since a stopped server runs no destructor; zero/gemm_plan.h. A split
  //  model: shard 0's / the last stage's)
  eng.plan_summary("after the warm-up");
  if (const char* f = getenv("ARC_FAIL_PASS")) eng.fail_after = atol(f);  // (tests: a pass that throws, see Engine)
  L->srv = std::make_unique<Server>(eng, *L->tok, alias, so.webui);
  Server& srv = *L->srv;
  srv.model_bytes_ = gguf_bytes(model);
  srv.whisper_props_ = so.whisper_props;
  srv.speech_reserve_ = so.whisper_bytes;
  // (a split that fell back to one GPU says 1; a layer split says its GPUs too: it said 1 before 2026-12-03)
  srv.gpus_ = (L->tp || L->pp) ? so.gpus : 1;
  srv.split_ = L->tp ? "tensor" : L->pp ? "layer" : "";
  std::string mmproj = so.mmproj;
  if (!eng.hp.gemma && mmproj != "-") {
    // Qwen vision (dense and MoE): --mmproj, or the model's own mmproj-*.gguf next to it (model_mmprojs) with a
    // Qwen3-VL projector inferzero runs
    if (mmproj.empty()) mmproj = own_mmproj(model);
    if (!mmproj.empty()) {
      try {
        auto v = std::make_unique<VisionQwen3VL>(mmproj, eng);
        if (v->n_out != eng.hp.n_embd)  // (a projector of another model size)
          throw std::runtime_error("the projector outputs " + std::to_string(v->n_out) + " values per token, the model takes " +
                                   std::to_string(eng.hp.n_embd));
        if (so.img_min > 0) v->min_tokens = so.img_min;
        if (so.img_max > 0) v->max_tokens = so.img_max;
        v->min_tokens = std::min(v->min_tokens, v->max_tokens);
        zlog::eprintf("vision: %s (Qwen3-VL, %d layers, %d..%d tokens per image, encoded on the GPU)\n", mmproj.c_str(),
                v->n_layer, v->min_tokens, v->max_tokens);
        srv.set_qvision(std::move(v));
      } catch (const std::exception& e) {
        zlog::eprintf("vision disabled: %s\n", e.what());
      }
    }
  }
  if (eng.hp.gemma && mmproj != "-") {
    // vision: --mmproj, or the model's own mmproj-*.gguf next to it (model_mmprojs)
    if (mmproj.empty()) mmproj = own_mmproj(model);
    if (!mmproj.empty()) {
      try {
        std::unique_ptr<GemmaImageEncoder> v;
        std::string what;
        if (GgufFile(mmproj).get_str("clip.vision.projector_type", "") == "gemma4v") {
          auto g = std::make_unique<VisionGemma4V>(mmproj, eng);
          what = std::to_string(g->n_layer) + "-layer ViT, 48-pixel tokens, encoded on the GPU";
          v = std::move(g);
        } else {
          auto g = std::make_unique<VisionGemma4>(mmproj);
          what = std::to_string(g->patch) + "-pixel patches";
          v = std::move(g);
        }
        if (v->out_dim() != eng.hp.n_embd)  // (a projector of another model size; checked before its lazy load)
          throw std::runtime_error("the projector outputs " + std::to_string(v->out_dim()) + " values per token, the model takes " +
                                   std::to_string(eng.hp.n_embd));
        if (so.img_min > 0) v->min_tokens = so.img_min;
        if (so.img_max > 0) v->max_tokens = so.img_max;
        v->min_tokens = std::min(v->min_tokens, v->max_tokens);
        zlog::eprintf("vision: %s (%s, %d..%d tokens per image)\n", mmproj.c_str(), what.c_str(), v->min_tokens, v->max_tokens);
        srv.set_vision(std::move(v));
      } catch (const std::exception& e) {
        zlog::eprintf("vision disabled: %s\n", e.what());
      }
      try {
        auto width_ok = [&](const GemmaAudioEncoder& a) {  // (a projector of another model size)
          if (a.out_dim() != eng.hp.n_embd)
            throw std::runtime_error("the projector outputs " + std::to_string(a.out_dim()) + " values per token, the model takes " +
                                     std::to_string(eng.hp.n_embd));
        };
        if (GgufFile(mmproj).get_str("clip.audio.projector_type", "") == "gemma4a") {
          auto a = std::make_unique<AudioGemma4A>(mmproj, eng);
          width_ok(*a);
          zlog::eprintf("audio: %d-layer conformer on the GPU (25 tokens per second of audio)\n", a->n_layer);
          if (warmed) {
            // (first start after an update: one second of silence through the encoder, so that its kernels compile now
            //  and not in a first meeting or voice message (E4B: 89 s of audio encoded in 21.6 s, then 0.5 s for 29 s);
            //  its weights load then too, into the GPU memory kept for it)
            const auto tw = std::chrono::steady_clock::now();
            loadp::busy("warming up the audio encoder (first start after an update)");
            try {  // (a warm-up that fails leaves audio on: the first clip compiles the kernels then, as before)
              int n = 0;
              a->encode(std::vector<float>(16000, 0.0f), n);
              zlog::eprintf("audio encoder warmed up in %.1f s\n",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count());
            } catch (const std::exception& e) {
              zlog::eprintf("audio encoder warm-up skipped: %s\n", e.what());
            }
          }
          srv.set_audio(std::move(a));
        } else {
          auto a = std::make_unique<AudioGemma4>(mmproj);
          width_ok(*a);
          zlog::eprintf("audio: %d-sample frames at %d Hz (%.0f tokens per second of audio)\n", a->frame, a->rate, (double)a->rate / a->frame);
          srv.set_audio(std::move(a));
        }
      } catch (const std::exception& e) {
        zlog::eprintf("audio disabled: %s\n", e.what());
      }
    }
  }
  srv.default_think_budget_ = so.think_budget;
  srv.default_preserve_ = so.preserve_thinking || srv.q4_;  // (Qwen4's template keeps the reasoning by default)
  if (srv.q4_)  // (offered as experimental since 2026-12-04: tools/server_catalog.h)
    LOG_WRN("Qwen4-35B-A3B is experimental: it runs on today's Flash Next path (speed untuned; a faster version comes with the shared GEMM layer). Please report problems on GitHub\n");
  if (so.preserve_thinking && !srv.can_preserve_)
    zlog::eprintf("--preserve-thinking: this model's chat template has no such option (Qwen3.6 has it; Qwen3.8 always keeps the reasoning)\n");
  // (saved states only load into the same layout: no MTP block (-std) and DFlash2 without the MTP block (-df) each
  // keep their own folders next to the plain one; auto and -nodf share one: DFlash2 saves no state of its own, its
  // context rings start empty after a load — give it a suffix once that changes)
  std::string layout;
  if (!eo.mtp) layout += "-std";
  if (eo.mtp && !eo.dflash.empty() && !eo.mtp_block) layout += "-nomtp";
  if (L->eng->hp.gemma) layout += "-q2";  // (Gemma 4: two-pass states; the one-pass ones of before 2026-10-22 stay unused)
  // (the engine's own attention mode, not eo's: precise Flash Next and every AR4 model turn int8 attention off in the
  //  engine, whose states then cannot be saved; with eo's the caches opened, saved nothing, and deleted the files the
  //  same model had saved in its fast mode as unreadable. Audit 2026-11-14)
  const bool saveable = eo.attn_int8 && L->eng->opt.attn_int8;
  if (eo.attn_int8 && !saveable && (so.prefix_cache || so.sess_gb > 0))
    zlog::eprintf("inferzero: the system-prompt cache and saved conversations are off for this model (precise mode: float attention)\n");
  if (so.prefix_cache && saveable) {  // %USERPROFILE%\.inferzero\prefix\<model>-<size>[<layout>]
    std::error_code ec;
    const std::filesystem::path mp(model);
    srv.open_prefix_cache(app_dir() + ARC_DATA "prefix/" + mp.stem().string() + "-" +
                          std::to_string(std::filesystem::file_size(mp, ec)) + layout, so.prefix_gb);
  }
  if (so.sess_gb > 0 && saveable) {
    // saved conversations of this model file: %USERPROFILE%\.inferzero\sessions\<model>-<size>
    std::error_code ec;
    const std::filesystem::path mp(model);
    std::string dir = so.sess_dir;
    if (dir.empty()) dir = app_dir() + ARC_DATA "sessions";
    srv.open_sessions(dir + "/" + mp.stem().string() + "-" + std::to_string(std::filesystem::file_size(mp, ec)) + layout,
                      so.sess_gb);
  }
  zlog::eprintf("serving %s as \"%s\"\n", model.c_str(), alias.c_str());
  return L;
}
