// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from (the
// class is the same text), not a header of its own: setup: the model's hyperparameters per architecture, the weight plan, kernel builds (kernel()).

  // ---------------------------------------------------------------- setup
  // ARC_QSA_TOPK=N (tests: fewer keys a query, sparse sooner): taken only as a positive multiple of the block size,
  // else said and the file's top_k kept (atoi of a typo gave 0: a query saw only its own block)
  // The attention of a model with a QSA indexer, per model since 2026-11-21 (the user: "Actually I like full
  // attention" for the QSA 27B; "set QSA as the default for QFN, meanwhile add full attention as option"): ARC_QSA=1
  // forces sparse, ARC_QSA=0 forces full, unset is each model's own default (the QSA 27B full, Flash Next sparse, its
  // trained form). ARC_QSA_DENSE=1 (release .21.19's switch) is ARC_QSA=0 and wins. -1 unset, 0 full, 1 sparse
  static int qsa_env_var() {
    static const int v = getenv("ARC_QSA_DENSE") && atoi(getenv("ARC_QSA_DENSE")) != 0 ? 0
                         : getenv("ARC_QSA")                                         ? (atoi(getenv("ARC_QSA")) != 0 ? 1 : 0)
                                                                                     : -1;
    return v;
  }
  // (this engine's: EngineOptions::qsa when a model-list variant set it, else the environment's)
  int qsa_env() const { return opt.qsa >= -1 ? std::min(opt.qsa, 1) : qsa_env_var(); }
  static void qsa_say(const char* s) {
    static std::once_flag said;
    std::call_once(said, [s] { zlog::eprintf("inferzero: %s\n", s); });
  }
  void qsa_topk_env() {
    const char* e = getenv("ARC_QSA_TOPK");
    if (!e) return;
    const int fi = hp.full_attn_interval;
    const int r = fi >= 1 && fi <= (int)hp.qsa_ratio.size() ? hp.qsa_ratio[fi - 1] : 0;
    char* end = nullptr;
    const long v = strtol(e, &end, 10);
    if (end == e || *end || v <= 0 || v > (1L << 24) || (r > 0 && v % r)) {
      zlog::eprintf("inferzero: ARC_QSA_TOPK=%s ignored (a positive multiple of the block size %d): top %d keys\n", e, r,
                    hp.qsa_topk);
      return;
    }
    hp.qsa_topk = (int)v;
  }
  void load_hparams() {
    const std::string a = f_.get_str("general.architecture");
    hp.arch = a;
    if (a == "gemma4") return load_hparams_gemma4();
    if (a == "qwen3" || a == "qwen3vl") return load_hparams_qwen3();
    if (a == "deepseek41") return load_hparams_ds41();
    if (a == "inkling2" || a == "inkling2_loop") return load_hparams_inkling();  // (zero/engine_inkling.h)
    if (a == "muse-glimmer") return load_hparams_glimmer();  // (zero/engine_glimmer.h)
    if (a == "nemochonk") return load_hparams_nemochonk();  // (zero/engine_nemochonk.h)
    if (a == "nemotron_h_moe") return load_hparams_nemotron();  // (zero/engine_nemotron.h)
    if (a != "qwen35" && a != "qwen35moe" && a != "qwen4exp") throw std::runtime_error("unsupported architecture: " + a);
    hp.moe = a == "qwen35moe" || a == "qwen4exp";
    hp.hc = a == "qwen4exp";
    auto I = [&](const std::string& k, int64_t def = -1) {
      int64_t v = f_.get_int(a + "." + k, def);
      if (v < 0) throw std::runtime_error("missing hparam " + k);
      return (int)v;
    };
    {
      const int blocks = I("block_count"), nextn = (int)f_.get_int(a + ".nextn_predict_layers", 0);
      if (blocks <= 0 || blocks > 4096 || nextn < 0 || nextn >= blocks)
        throw std::runtime_error("invalid block_count / nextn_predict_layers in the GGUF");
      hp.n_layer = blocks - nextn;
    }
    hp.n_embd = I("embedding_length");
    if (hp.n_embd <= 0) throw std::runtime_error("invalid embedding_length in the GGUF");
    hp.n_ff = hp.moe ? 0 : I("feed_forward_length");
    if (hp.moe) {
      hp.n_expert = I("expert_count");
      hp.n_expert_used = I("expert_used_count");
      hp.n_ff_exp = I("expert_feed_forward_length");
      hp.n_ff_shexp = I("expert_shared_feed_forward_length");
      // experts: GSQ 2-bit (tools/convert_gsq.cpp, zero/kernels/moe.cl) or standard GGUF types (decode.cl moe_*_q)
      // (the key is inferzero.expert_format; a file converted before 2026-11-10 is refused when opened, src/gguf.h)
      hp.moe_std = f_.get_str("inferzero.expert_format", "") != "gsq2-v1";
      hp.n_ff_exp_pad = padded_k(hp.n_ff_exp);
      // (Flash Next: FFN widths of 640, its down projections padded to 768 and its shared expert to 768 rows)
      if (hp.hc) hp.n_ff_shexp = padded_k(hp.n_ff_shexp);
      // (16..256 experts: a pruned Qwen3.6 MoE (e.g. 184 experts) routes with masked lanes, kernels/moe.cl NEV;
      //  Flash Next 512; the scan's work-group is NE wide)
      // (Flash Next 16..512 since 2026-11-23: a pruned one routes as the pruned Qwen MoE does (NEV, masked lanes,
      //  moe_group_ a divisor of NE), the scan's work-group as wide as the 512 it runs today at most. ISTA-DASLab's
      //  Qwen3.8-Flash-Next-GSQ-RCO-Coder IQ1_M (expert-pruning) was refused, gee456, #1: a regression of b8824ac,
      //  whose rule took Flash Next at 512 only, where the check before it took 256 too)
      const bool ne_ok = hp.hc ? hp.n_expert >= 16 && hp.n_expert <= 512 : hp.n_expert >= 16 && hp.n_expert <= 256;
      if (!ne_ok || hp.n_expert_used < 1 || hp.n_expert_used > std::min(16, hp.n_expert) ||
          (hp.n_ff_exp % 256 && !hp.hc) || hp.n_ff_shexp % 256 || (hp.hc && !hp.moe_std))
        throw std::runtime_error("unsupported MoE dimensions: " + std::to_string(hp.n_expert) + " experts (" +
                                 (hp.hc ? "Flash Next: 16..512" : "16..256") + "), " + std::to_string(hp.n_expert_used) +
                                 " used (1..16), expert FFN " + std::to_string(hp.n_ff_exp) +
                                 (hp.hc ? " (any)" : " (a multiple of 256)") + ", shared FFN " +
                                 std::to_string(hp.n_ff_shexp) + " (a multiple of 256), " +
                                 (hp.moe_std ? "standard GGUF experts" : "GSQ 2-bit experts"));
    }
    if (hp.hc) {
      hp.qwen4 = hp.n_layer == 40 && hp.n_embd == 2048;
      hp.hc_n = I("hyper_connection.count");
      hp.hc_lr = I("hyper_connection.low_rank");
      if (const auto* pl = f_.get_ints(a + ".ple.layers"))
        if (!pl->empty()) hp.ple_layer = (int)(*pl)[0];
      if (hp.ple_layer >= 0) {
        hp.ple_dim = I("embedding_length_per_layer_input");
        hp.ple_ng = I("ple.ngram_size");
        hp.ple_per = I("ple.heads_per_ngram");
        hp.ple_taps = I("ple.conv_kernel");
        hp.ple_eos = f_.get_int(a + ".ple.eos_token_id", -1);
        hp.ple_img = (int)f_.get_int(a + ".ple.image_token_id", -1);
        for (auto [key, v] : {std::pair{"ple.layer_multipliers", &hp.ple_mult}, std::pair{"ple.head_offsets", &hp.ple_off},
                              std::pair{"ple.head_vocab_sizes", &hp.ple_voc}})
          if (const auto* x = f_.get_ints(a + "." + key)) v->assign(x->begin(), x->end());
        const int nph = (hp.ple_ng - 1) * hp.ple_per;
        if ((int)hp.ple_mult.size() < hp.ple_ng || (int)hp.ple_off.size() < nph || (int)hp.ple_voc.size() < nph ||
            nph * hp.ple_dim != I("embedding_length") || hp.ple_taps != 4 || (hp.ple_taps - 1) * hp.ple_ng > 16)
          throw std::runtime_error("unsupported PLE n-gram block");
      }
      hp.full_attn_interval = I("full_attention_interval", 4);
      if (const auto* cr = f_.get_ints(a + ".attention.compress_ratios")) {
        const int nl = I("block_count");
        hp.qsa_ratio.assign(nl, 0);
        for (int il = 0; il < nl && il < (int)cr->size(); ++il)
          if (f_.find("blk." + std::to_string(il) + ".indexer.k_proj.weight")) hp.qsa_ratio[il] = (int)(*cr)[il];
        for (int r : hp.qsa_ratio) hp.n_qsa += r > 0;
        // (Flash Next: sparse by default, its trained form; ARC_QSA=0, opt-in since 2026-11-21: full attention. Its QSA
        //  layers then keep their indexer loaded and take the dense branch, qsa_float_attention's and the int8
        //  attention's, as while every block is selected; the indexer GEMM, the pooled keys and the tails are skipped)
        if (hp.n_qsa && qsa_env() == 0) {
          hp.qsa_off = true;
          qsa_say(hp.qwen4 ? "Qwen4 with full attention (ARC_QSA=0; unset: its trained sparse attention)"
                           : "Flash Next with full attention (ARC_QSA=0; unset: its trained sparse attention)");
        } else if (hp.n_qsa) {
          qsa_say(hp.qwen4 ? "Qwen4 with its trained sparse attention (QSA; ARC_QSA=0: full attention)"
                           : "Flash Next with its trained sparse attention (QSA; ARC_QSA=0: full attention)");
        }
        if (hp.n_qsa) {
          hp.qsa_heads = I("attention.indexer.head_count");
          hp.qsa_dim = I("attention.indexer.key_length");
          hp.qsa_topk = I("attention.indexer.top_k");
          qsa_topk_env();  // (tests: fewer keys, sparse sooner)
          // (the interval indexes the ratios: checked here, before the model's other dimensions are)
          if (hp.full_attn_interval < 1 || hp.full_attn_interval > (int)hp.qsa_ratio.size())
            throw std::runtime_error("invalid full_attention_interval in the GGUF");
          for (int r : hp.qsa_ratio)
            if (r > 0 && (r < 2 || r > 8 || hp.qsa_topk <= 0 || hp.qsa_topk % r || r != hp.qsa_ratio[hp.full_attn_interval - 1]))
              throw std::runtime_error("unsupported QSA block size");
          if (hp.qsa_dim != 128 || hp.qsa_heads < 1 || hp.qsa_heads > 16 || hp.ple_layer < 0)
            throw std::runtime_error("unsupported QSA indexer");
          // Only precise mode enables the new float QSA path. Keep the historical
          // normal-mode --attn-f32 rejection until that configuration is validated.
          if (!opt.attn_int8 && !fn_precise() && !fn_kv16())
            throw std::runtime_error("f32 QSA attention requires Flash Next precise mode (or ARC_FN_KV16=1, a test)");
        }
      }
    }
    // A dense Qwen3.5 / 3.8 with a trained QSA indexer on its full-attention layers (QUEUE LC2; the QSA 27B GGUFs,
    // Unsloth's tensors plus 80 F32 indexer tensors, the idea from an MIT engine): the same indexer as Flash Next's
    // with two differences, from that engine's graph: each raw key is RMS-normed with indexer.k_norm.pre_weight before
    // it is pooled, and a query always sees its own block (complete or not) besides its top blocks. The tail keys live
    // in the first DeltaNet layer's recurrent state (Flash Next's in its PLE layer's), so snapshots, slots and saved
    // conversations carry them. Opt-in since 2026-11-21 (the user: "Actually I like full attention"): the file is read
    // with full attention, as a dense model, unless ARC_QSA=1 (ARC_QSA_DENSE=1, the switch of release .21.19, still
    // means full attention and wins). Int8 attention only (--attn-f32: dense, said); not on a layer split
    if (!hp.hc && !hp.moe && a == "qwen35")
      if (const auto* cr = f_.get_ints(a + ".attention.compress_ratios")) {
        const int nl = I("block_count");
        hp.qsa_ratio.assign(nl, 0);
        for (int il = 0; il < nl && il < (int)cr->size(); ++il)
          if (f_.find("blk." + std::to_string(il) + ".indexer.k_proj.weight")) hp.qsa_ratio[il] = (int)(*cr)[il];
        for (int r : hp.qsa_ratio) hp.n_qsa += r > 0;
        const bool want = qsa_env() == 1;  // (the QSA 27B: full attention unless ARC_QSA=1)
        if (hp.n_qsa && !want) {
          qsa_say("QSA indexer present, not used (full attention; ARC_QSA=1: sparse)");
          hp.qsa_ratio.assign(nl, 0);
          hp.n_qsa = 0;
        }
        const bool split = opt.pp_begin > 0 || (opt.pp_end >= 0 && opt.pp_end < nl);
        if (hp.n_qsa && (!opt.attn_int8 || split)) {
          zlog::eprintf("inferzero: QSA indexer not used %s: the model read as dense\n",
                        split ? "on a layer split" : "with --attn-f32");
          hp.qsa_ratio.assign(nl, 0);
          hp.n_qsa = 0;
        }
        if (hp.n_qsa) {
          hp.full_attn_interval = I("full_attention_interval", 4);
          hp.qsa_heads = I("attention.indexer.head_count");
          hp.qsa_dim = I("attention.indexer.key_length");
          hp.qsa_topk = I("attention.indexer.top_k");
          qsa_topk_env();  // (tests: fewer keys, sparse sooner)
          if (hp.full_attn_interval < 1 || hp.full_attn_interval > (int)hp.qsa_ratio.size())
            throw std::runtime_error("invalid full_attention_interval in the GGUF");
          for (int r : hp.qsa_ratio)
            if (r > 0 && (r < 2 || r > 8 || hp.qsa_topk <= 0 || hp.qsa_topk % r || r != hp.qsa_ratio[hp.full_attn_interval - 1]))
              throw std::runtime_error("unsupported QSA block size");
          if (hp.qsa_dim != 128 || hp.qsa_heads < 1 || hp.qsa_heads > 16)
            throw std::runtime_error("unsupported QSA indexer");
          hp.qsa_own = true;
          zlog::eprintf("inferzero: QSA on %d full-attention layers (blocks of %d, top %d keys, ARC_QSA=1; unset: full attention)\n",
                        hp.n_qsa, hp.qsa_ratio[hp.full_attn_interval - 1], hp.qsa_topk);
        }
      }
    hp.n_head = I("attention.head_count");
    hp.n_head_kv = I("attention.head_count_kv");
    hp.head_dim = I("attention.key_length");
    hp.n_rot = I("rope.dimension_count");
    hp.ssm_d_state = I("ssm.state_size");
    hp.ssm_nk = I("ssm.group_count");
    hp.ssm_nv = I("ssm.time_step_rank");
    hp.ssm_d_inner = I("ssm.inner_size");
    hp.conv_k = I("ssm.conv_kernel");
    hp.full_attn_interval = I("full_attention_interval", 4);
    hp.eps = (float)f_.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-6);
    hp.rope_base = (float)f_.get_float(a + ".rope.freq_base", 1e7);
    if (const auto* rs = f_.get_ints(a + ".rope.dimension_sections"))
      for (int i = 0; i < 4 && i < (int)rs->size(); ++i) hp.rope_sect[i] = (int)(*rs)[i];
    if (hp.rope_sect[0] + hp.rope_sect[1] + hp.rope_sect[2] + hp.rope_sect[3] == 0) hp.rope_sect[0] = hp.n_rot / 2;
    tok_embd_ = &f_.get("token_embd.weight");
    // (a broken or hostile file: divisors and shapes checked before anything uses them)
    if (tok_embd_->dims.size() < 2 || tok_embd_->dims[1] <= 0 || hp.n_head <= 0 || hp.n_head_kv <= 0 ||
        hp.full_attn_interval <= 0 || hp.n_layer <= 0)
      throw std::runtime_error("invalid model dimensions in the GGUF");
    if (tok_embd_->dims[0] != (uint64_t)hp.n_embd)  // (embed() reads n_embd values a row: a narrower table is read past)
      throw std::runtime_error("token_embd.weight is not n_embd wide in the GGUF");
    hp.n_vocab = (int)tok_embd_->dims[1];
    // (n_rot exactly 64: attn_prep pairs RoPE elements across lanes 16 apart, right for 64 only)
    if (hp.head_dim != 256 || hp.ssm_d_state != 128 || hp.conv_k != 4 || hp.n_rot != 64 || hp.n_embd % 256 ||
        hp.n_ff % 256 || hp.ssm_d_inner % 256 || hp.n_head % hp.n_head_kv)
      throw std::runtime_error("unsupported Qwen3.5 dimensions");
    // (attn_q8 / attn_split copy each key tile in 2048 / lsz words per work-item, lsz = 16 x sub-groups x rows: a q
    //  head count per kv head that is not a power of two times attn_hs (5, 7, 10, ...) left words of the tile unloaded)
    if (const int nsp = attn_nsp(); nsp & (nsp - 1))
      throw std::runtime_error("unsupported Qwen3.5 attention: " + std::to_string(hp.n_head / hp.n_head_kv) + " q heads per kv head");
    // (hc_down1 / hc_up1: hc_n divides the 8 K slices and fits hc_rinv_'s 8 rows x 8. The inject logits may lie past
    //  the padded low rank since 2026-12-04, Qwen4's 256 + 4: hc_up1 writes all N of them)
    // (hc_n x n_embd at most 10240: kernels/ops_flashnext.cl HCK, the size of hc_down1's local rows; a larger shape
    //  would write past them, audit 2026-11-14. Each of its 8 K slices (hc_n x n_embd / 8 values) whole superblocks
    //  inside one stream: Flash Next 10240 (slices of 1,280), Qwen4 8192 (1,024))
    if (hp.hc && (hp.hc_n < 1 || 8 % hp.hc_n || hp.hc_n * hp.n_embd > 10240 || (hp.hc_n * hp.n_embd) % 2048 ||
                  hp.n_embd % (hp.hc_n * hp.n_embd / 8) || hp.hc_lr <= 0 || hp.hc_lr + hp.hc_n > 512 ||
                  (hp.ple_layer >= 0 && !hp.recurrent(hp.ple_layer))))
      throw std::runtime_error("unsupported hyper-connection shape");
  }

  // Qwen3 dense. qwen3vl (Qwen3-VL / Qwen3-ASR) has M-RoPE sections, but its text and audio rows take one position
  // for all three components, which is plain NEOX RoPE over the head: no image rows go to this path.
  void load_hparams_qwen3() {
    const std::string a = hp.arch;
    auto I = [&](const std::string& k, int64_t def = -1) {
      int64_t v = f_.get_int(a + "." + k, def);
      if (v < 0) throw std::runtime_error("missing hparam " + k);
      return (int)v;
    };
    hp.qwen3 = true;
    kf16_ = !(getenv("ARC_Q3_KF32") && atoi(getenv("ARC_Q3_KF32")) != 0);
    hp.n_layer = I("block_count");
    if (hp.n_layer <= 0 || hp.n_layer > 4096) throw std::runtime_error("invalid block_count in the GGUF");
    hp.n_embd = I("embedding_length");
    hp.n_ff = I("feed_forward_length");
    hp.n_head = I("attention.head_count");
    hp.n_head_kv = I("attention.head_count_kv");
    hp.head_dim = I("attention.key_length");
    hp.n_rot = I("rope.dimension_count", hp.head_dim);
    hp.full_attn_interval = 1;  // (recurrent() is false for every layer)
    hp.eps = (float)f_.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-6);
    hp.rope_base = (float)f_.get_float(a + ".rope.freq_base", 1e6);
    tok_embd_ = &f_.get("token_embd.weight");
    if (tok_embd_->dims.size() < 2 || tok_embd_->dims[1] <= 0 || hp.n_head <= 0 || hp.n_head_kv <= 0)
      throw std::runtime_error("invalid model dimensions in the GGUF");
    if (tok_embd_->dims[0] != (uint64_t)hp.n_embd)  // (embed() reads n_embd values a row: a narrower table is read past)
      throw std::runtime_error("token_embd.weight is not n_embd wide in the GGUF");
    hp.n_vocab = (int)tok_embd_->dims[1];
    if (hp.head_dim != 128 || hp.n_rot != hp.head_dim || I("attention.value_length", 128) != 128 || hp.n_embd % 256 ||
        hp.n_ff % 256 || hp.n_head % hp.n_head_kv || (hp.n_head * hp.head_dim) % 256 ||
        f_.get_int(a + ".n_deepstack_layers", 0) > 0)
      throw std::runtime_error("unsupported Qwen3 dimensions");
    if (!opt.attn_int8) throw std::runtime_error("f32 attention (--attn-f32) does not support Qwen3 dense models");
  }

  void load_hparams_gemma4() {
    const std::string a = "gemma4";
    auto I = [&](const std::string& k, int64_t def = -1) {
      int64_t v = f_.get_int(a + "." + k, def);
      if (v < 0) throw std::runtime_error("missing hparam " + k);
      return (int)v;
    };
    hp.gemma = true;
    hp.swa_rings = true;
    hp.post_norms = true;  // (at the file's eps)
    hp.geglu = true;
    // the float attention's K rows in f16 instead of f32 (as Qwen3 dense has them; ARC_G4_KF16=0: f32 as before
    // 2026-11-11): half the K memory, so more context. The same speed on the laptop (its prompt attention is bound by
    // instructions, not bytes); KL against f32 as before: 20 tokens 12B 0.00000, E4B 0.00395 (0.00389), 26B 0.01013
    // (0.01014); after an 8,839-token prompt the 12B's next 33 tokens KL 0.00007 against f32 K, every top token equal
    kf16_ = !(getenv("ARC_G4_KF16") && atoi(getenv("ARC_G4_KF16")) == 0);
    hp.n_layer = I("block_count");
    if (hp.n_layer <= 0 || hp.n_layer > 4096) throw std::runtime_error("invalid block_count in the GGUF");
    hp.n_embd = I("embedding_length");
    hp.n_ff = I("feed_forward_length");
    hp.n_head = I("attention.head_count");
    hp.hd_full = I("attention.key_length");
    hp.hd_swa = I("attention.key_length_swa", hp.hd_full);
    hp.head_dim = std::max(hp.hd_full, hp.hd_swa);
    hp.n_swa = I("attention.sliding_window", 0);
    hp.post_eps = hp.eps = (float)f_.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-6);
    hp.rope_base = (float)f_.get_float(a + ".rope.freq_base", 1e6);
    hp.rope_base_swa = (float)f_.get_float(a + ".rope.freq_base_swa", 1e4);
    hp.softcap = (float)f_.get_float(a + ".final_logit_softcapping", 0.0);
    hp.n_ple = (int)f_.get_int(a + ".embedding_length_per_layer_input", 0);
    hp.n_layer_kv = hp.n_layer - (int)f_.get_int(a + ".attention.shared_kv_layers", 0);
    if (hp.n_ple != 0 && hp.n_ple != 256) throw std::runtime_error("unsupported Gemma 4 per-layer embedding size");
    if (hp.n_layer_kv < 2) throw std::runtime_error("unsupported Gemma 4 KV sharing");
    if (hp.n_layer <= 0) throw std::runtime_error("invalid Gemma 4 shape in the GGUF");
    hp.swa.assign(hp.n_layer, 0);
    hp.kv_heads.assign(hp.n_layer, 0);
    const auto* pat = f_.get_ints(a + ".attention.sliding_window_pattern");
    const auto* kvh = f_.get_ints(a + ".attention.head_count_kv");
    for (int il = 0; il < hp.n_layer; ++il) {
      hp.swa[il] = pat && il < (int)pat->size() ? (int)(*pat)[il] : 0;
      hp.kv_heads[il] = kvh && il < (int)kvh->size() ? (int)(*kvh)[il] : I("attention.head_count_kv");
    }
    hp.n_head_kv = *std::max_element(hp.kv_heads.begin(), hp.kv_heads.end());
    if (hp.n_embd <= 0 || hp.n_head <= 0 || hp.n_head_kv <= 0 || hp.n_layer_kv > hp.n_layer)
      throw std::runtime_error("invalid Gemma 4 shape in the GGUF");
    tok_embd_ = &f_.get("token_embd.weight");
    if (tok_embd_->dims.size() < 2 || tok_embd_->dims[1] <= 0) throw std::runtime_error("invalid Gemma 4 shape in the GGUF");
    if (tok_embd_->dims[0] != (uint64_t)hp.n_embd)  // (embed() reads n_embd values a row: a narrower table is read past)
      throw std::runtime_error("token_embd.weight is not n_embd wide in the GGUF");
    hp.n_vocab = (int)tok_embd_->dims[1];
    for (int il = 0; il < hp.n_layer; ++il) {
      const int hd = hp.swa[il] ? hp.hd_swa : hp.hd_full;
      if ((hd != 256 && hd != 512) || hp.kv_heads[il] <= 0 || hp.n_head <= 0 || hp.n_head % hp.kv_heads[il])
        throw std::runtime_error("unsupported Gemma 4 attention shape");
    }
    // (26B-A4B: the dense FFN is 2112 wide; its gate / up get zero rows and its down rows zero columns up to whole
    //  superblocks, 2304: the extra values are gelu(0) * 0 = 0, the results the same)
    hp.n_ff = padded_k(hp.n_ff);
    if (hp.n_embd % 256) throw std::runtime_error("unsupported Gemma 4 dimensions");
    // Gemma 4 26B-A4B: every layer has the dense FFN and routed experts next to it (expert gate and up in one tensor,
    // GELU, a router of its own input norm, a scale per expert)
    hp.n_expert = (int)f_.get_int(a + ".expert_count", 0);
    if (hp.n_expert > 0) {
      hp.moe = hp.moe_std = true;
      hp.n_expert_used = I("expert_used_count");
      hp.n_ff_exp = I("expert_feed_forward_length");
      hp.n_ff_exp_pad = padded_k(hp.n_ff_exp);
      hp.n_ff_shexp = 0;
      if (hp.n_expert % 16 || hp.n_expert_used < 1 || hp.n_expert_used > std::min(16, hp.n_expert) || hp.n_ff_exp % 32 || hp.n_ple)
        throw std::runtime_error("unsupported Gemma 4 expert shape");
    }
  }

  // q heads per attention sub-group: the largest of 4,3,2,1 dividing the GQA ratio.
  // int8 attention tiling: each sub-group handles hs of the q heads sharing a kv head (nsp = hpg / hs sub-groups
  // per token, a power of two), and a work-group covers tpw tokens with 512 work-items.
  // Qwen prompt attention (attn_q8, 256-dim heads): 4 q heads per sub-group where the GQA ratio allows, despite a few
  // spilled registers: 16384-token prompt (bench/attn_bench), 8 q heads per kv head (Qwen3.6 35B) 544 -> 479 ms per
  // layer, 4 per kv head (Qwen3.5 9B) 531 -> 468 ms; 6 per kv head (27B) stays at 3 (6 per sub-group spills: slower)
  // (the Qwen models' values are the attention plan's since 2026-12-05: zero/gemm/attn_plan.h, ARC_ATTN_PLAN's hs /
  //  tpw keys; Gemma 4 keeps the rule of 3, 2, 1 here. The plan's default for Qwen is the 4 above)
  int attn_hs() const {
    const int hpg = hp.n_head / hp.n_head_kv;
    if (hp.gemma) return attn_hs_for(hpg);
    const int hs = attn_plan().hs;
    // (the precise KV8 cache's SB=4 path spills attn_q8 at HS=4 even at 256 registers (1,408-1,664 B a thread on the
    //  A750); two q heads a sub-group has no spill and keeps the 512 work-item group with tpw 32 / nsp. Flash Next has
    //  12 q heads a kv head: two a sub-group make 6 sub-groups, not a power of two (check_dims), so three)
    if (kv8_sb(hp.head_dim) <= 1 || hs <= 2) return hs;
    return gemm::attn_pow2(hpg / 2) && hpg % 2 == 0 ? 2 : attn_hs_for(hpg);
  }
  static int attn_hs_for(int hpg) { return gemm::attn_hs_for(hpg); }
  int attn_nsp() const { return hp.n_head / hp.n_head_kv / attn_hs(); }
  // (Qwen prompt attention with the head dims split over sub-groups, attn_ps, for chunks ending past `from`: the plan's
  //  ps_* values since 2026-12-05, off by default (pns 0); ARC_ATTN_PLAN=ps,pns=,phg=,ptt=,ptpw=[,from=], or its alias
  //  ARC_QWEN_PS="pns,phg,ptt,tpw[,from]" (bench/attn_bench ATT_PS / ATT_TPW for the search))
  // (tokens a work-group: 32 / nsp by default, 512 work-items; the plan's tpw key for Qwen)
  int attn_tpw() const {
    return hp.gemma || (kv8_sb(hp.head_dim) > 1 && attn_plan().hs > 2) ? 32 / attn_nsp() : attn_plan().tpw;
  }
  // int8 attention scale blocks per row: Gemma 4 and the precise KV8 cache one per 64 dims, other Qwen caches one a row
  std::string sb_opt(int hd) const { return " -DSB=" + std::to_string(kv8_sb(hd)); }
  std::string kv8_ring_opt() const { return kv8_ring() > 0 ? " -DKV8_RING=" + std::to_string(kv8_ring()) : ""; }
  // ARC_KV8_FAST=1 (opt-in, KL-checked; 0 / unset: off): QSA's decode attention splits the KV8 f16 ring window
  // [wstart, pos] into 1..4 parallel 32-key (2-tile) splits (-DKV8_FAST in attn_decode) with register-cached q
  // and coalesced 16-lane K / V loads, instead of one 128-key gather split
  static int kv8_fast_env() {
    static const char* s = getenv("ARC_KV8_FAST");
    if (!s || !*s) return -1;
    char* end = nullptr;
    const long v = strtol(s, &end, 10);
    if (end == s || *end || (v != 0 && v != 1)) {
      static std::atomic<bool> bad{false};
      if (!bad.exchange(true)) LOG_WRN("inferzero: ARC_KV8_FAST=%s not supported (0 or 1): off\n", s);
      return -1;
    }
    return (int)v;
  }
  bool kv8_fast_on() const { return kv8_fast_env() == 1 && kv8_ring() > 0 && hp.n_qsa > 0 && !hp.qsa_off; }
  // ARC_KV_V4R=1 (opt-in, KL-checked): the int8 cache's V rotated per head (a fixed sign per dim, then Walsh-Hadamard)
  // and stored in 4 bits, half its bytes (kernels/ops_attn.cl -DV4R): K / V 520 -> 392 bytes a position and kv head.
  // Only where V is the int8 cache of the Qwen attention with one scale a row and 256-dim heads: Qwen3.5 / 3.6 / 3.8
  // and Qwen4's / Flash Next's fast mode (not the precise mode's int8 cache, four scale blocks a row); not Qwen3
  // dense, Gemma 4, DeepSeek-V4.1 or Inkling 2, whose caches are their own. Every program builds the same choice (the
  // switch read once, the rest from the model), the shards of a split model included. With it unset every build option
  // and buffer is as before
  bool kv_v4r() const {
    static const bool on = getenv("ARC_KV_V4R") && atoi(getenv("ARC_KV_V4R")) != 0;
    return on && opt.attn_int8 && !hp.gemma && !hp.swa_rings && !hp.qwen3 && !hp.ds41 && !hp.inkling &&
           hp.head_dim == 256 && kv8_sb(hp.head_dim) == 1;
  }
  std::string v4r_opt() const { return kv_v4r() ? " -DV4R" + v4w_opt() : ""; }
  // ARC_KV_V4R_WIN=N (opt-in, with ARC_KV_V4R=1; N keys, rounded up to whole 64-key steps): the last N keys of the
  // cache also kept as int8 V (rotated as the 4-bit copy, one scale a row), read in place of their 4-bit blocks by the
  // decode attention (attn_decode, attn_dsplit, attn_split, QSA's attn_decode); older keys stay 4-bit. A ring of
  // kv_v4w() 16-key blocks a kv head in a buffer of its own a layer (Layer::vwin, ops_attn.cl V4W), each block tagged
  // with the cache block it holds; a reader takes the int8 copy only where the tag matches, so a reader that does not
  // know the window, a restored state (its tags cleared) or a rewind reads the 4-bit blocks, which are always written.
  // Not saved with a state: the saved layout is the 4-bit one (state_flags' bit 128)
  int kv_v4w() const {
    static const int keys = getenv("ARC_KV_V4R_WIN") ? std::max(0, atoi(getenv("ARC_KV_V4R_WIN"))) : 0;
    return kv_v4r() && keys > 0 ? (keys + 63) / 64 * 4 : 0;
  }
  std::string v4w_opt() const { return kv_v4w() ? " -DV4W=" + std::to_string(kv_v4w()) : ""; }
  // bytes of a layer's window (kernels/ops_attn.cl V4W_CH a kv head: the int8 blocks, their scales, the tags)
  size_t v4w_bytes() const { return (size_t)hp.n_head_kv * kv_v4w() * (hp.head_dim * 16 + 68); }
  // the window as the last argument of attn_prep and the decode attention kernels built with v4r_opt (V4W_ARG)
  void v4w_arg(cl_kernel k, const Layer& L) const {
    if (kv_v4w()) set_last_arg(k, L.vwin);
  }

  int gq() const { return gq_div(hp.n_head / hp.n_head_kv, 4); }
  // (ARC_ATTN_FA_DEFS: further -D options for attn_fa's test forms, -DFA_U1 (kernels/ops_attn.cl, docs/spills.md);
  //  read each call, as attnfx_defs does)
  static std::string attn_fa_defs() {
    const char* e = getenv("ARC_ATTN_FA_DEFS");
    return e ? std::string(" ") + e : std::string();
  }
  // (attn_fa's q heads per sub-group: the largest that divides the kv head's, up to a cap per GPU kind (4; 2 on Xe-LPG
  //  iGPUs without DPAS: the kind's entry, zero/gemm/kind_defaults.h KindAttn) or ARC_ATTN_PLAN's gq= (its alias
  //  ARC_ATTN_FA_GQ=n); each head's arithmetic unchanged, so the same results bit for bit. The attention plan's since
  //  2026-12-05, zero/gemm/attn_plan.h)
  int fa_gq() const { return attn_plan().fa_gq; }
  // (attn_fa's value rows as sub-group block reads, the plan's vb: -DFA_VB, every build but the QSA decode's key split)
  std::string fa_vb_def() const { return attn_plan().fa_vb ? " -DFA_VB" : ""; }
  // (its loops one row at a time, the plan's u1: -DFA_U1, every build)
  std::string fa_u1_def() const { return attn_plan().fa_u1 ? " -DFA_U1" : ""; }
  // (QSA's list split, both modes: its target of sub-groups in flight; a tensor shard's own with the plan's qsh)
  int qsa_dec_sg() const { return opt.tp_size > 1 && attn_plan().qsh > 0 ? attn_plan().qsh : attn_plan().dec_sg; }
  // the largest number of q heads <= cap that divides hpg: a sub-group of the attention kernels holds GQ consecutive
  // q heads and reads the kv head of the first (hpg 5 with GQ 4 gave heads 5-7 kv head 0)
  static int gq_div(int hpg, int cap) {
    for (int g = std::min(hpg, cap); g > 1; --g)
      if (hpg % g == 0) return g;
    return 1;
  }

  // The memory a model-wide choice counts: this GPU's, or on a tensor split the smallest of its GPUs'. Every shard must
  // choose the same weight layout (engine_tp.h refuses the split otherwise), and unlike cards hold different amounts:
  // a B60 and four B50s, the 35B's 18.3 GiB of experts within the B60's 24 GB and over a B50's 16 (#200)
  uint64_t split_min_mem() const {
    uint64_t m = zrt::D().global_mem;
    if (tp_on() && (int)zrt::devs.size() >= opt.tp_size)
      for (int r = 0; r < opt.tp_size; ++r)
        if (zrt::devs[r]->global_mem) m = std::min<uint64_t>(m, zrt::devs[r]->global_mem);
    return m;
  }

  // Decides whether decoded W8 weights stay resident.
  void plan_weights() {
    if (hp.moe) {  // Q8_0 matrices (repacked at load) and 2-bit experts: nothing is decoded just in time
      w8_resident = true;
      // streamed experts that cannot all be cached (more than the GPU memory share; Qwen3.8 Flash Next: 52 GB): the
      // dense weights' W8 copies (~3 GB) go to the expert cache instead, decoded just in time per prompt segment
      uint64_t ex = 0;
      for (auto& t : f_.tensors)
        if (t.name.find("_exps.weight") != std::string::npos) ex += t.nbytes;
      static const char* wr = getenv("ARC_W8_RESIDENT");  // (=1: an A/B test, the copies resident always)
      // (=0, opt-in, #186: the dense matrices' copies decoded just in time, their room for the expert cache; the
      //  server's prompt still in chunks with its checkpoints, w8_jit_chunked. Only where it was measured: standard
      //  MoE models with streamed experts on one GPU, the experts smaller than its memory. Elsewhere as without it)
      // (ARC_H8_DENSE too, Inkling 2 included: H8 reads weights decoded just in time, engine_xe2.h h8p_gpu)
      const bool h8d = !wr && h8p_gpu();
      if ((wr && atoi(wr) == 0) || h8d) {
        const bool one_gpu = !tp_on() && opt.pp_size <= 1;
        if (hp.moe_std && opt.stream_experts && one_gpu && zrt::D().global_mem && !hp.gemma && !hp.ds41 &&
            (h8d || !hp.inkling) && ex <= zrt::D().global_mem) {
          w8_resident = false;
          w8_jit_chunked = true;
          return;
        }
        static std::once_flag said;
        if (!h8d) std::call_once(said, [] {  // (h8d: h8p_wanted says it)
          LOG_WRN("ARC_W8_RESIDENT=0: off here (only MoE models with streamed experts on one GPU whose experts fit its "
                  "memory, not Gemma / DeepSeek-V4.1 / Inkling 2)\n");
        });
      }
      static const bool keep = wr && atoi(wr) != 0;
      const uint64_t mem = split_min_mem();
      if (hp.moe_std && opt.stream_experts && !keep && mem && ex > mem) w8_resident = false;
      return;
    }
    size_t raw = 0, w8 = 0;
    double raw_s = 0, w8_s = 0;  // (a split model: this shard's part, tp_weight_share in zero/mgpu/engine_tp_shard.h)
    for (auto& t : f_.tensors) {
      int il = -1;
      if (t.dims.size() != 2 || sscanf(t.name.c_str(), "blk.%d.", &il) != 1 || il >= hp.n_layer) continue;
      raw += (size_t)stored_bytes(t);  // (Q4_1 / Q5_0 / Q8_1 at their Q8_0 size on the card, #88)
      w8 += (size_t)t.dims[0] * t.dims[1] * 41 / 40;
      if (tp_on()) {
        const double sh = tp_weight_share(t.name);
        raw_s += stored_bytes(t) * sh;
        w8_s += (double)((size_t)t.dims[0] * t.dims[1] * 41 / 40) * sh;
      }
    }
    // (ARC_TP_SIM: every shard on the one GPU, so the budget is theirs together, as device_mem is divided there)
    const double budget =
        opt.w8_budget_gb / (tp_on() && getenv("ARC_TP_SIM") && atoi(getenv("ARC_TP_SIM")) != 0 ? opt.tp_size : 1);
    const double res_need = tp_on() ? raw_s + w8_s : (double)(raw + w8);
    w8_plan_bytes_ = tp_on() ? w8_s : (double)w8;  // (the decoded copy's size, said by the server when it is kept)
    w8_resident = res_need / 1073741824.0 <= budget;
    // (2026-11-25, issue #99: an Arc A380, 5.6 GiB, and the 4B: its file + W8 copy, 7.3 GiB, were within the 9 GB
    //  budget, so the weights stayed resident on a card that cannot hold them, --ctx auto found no context, and the load
    //  failed. The copy is now also checked against the GPU's memory less the driver's part (as the fit checks count
    //  it): where it does not fit, the weights are decoded just in time (the file's copy only), unless --budget asked.
    //  Where it fits, nothing changes. runz, serverz and --ctx auto's probes alike)
    if (w8_resident && !opt.w8_budget_set) {
      double room = (double)device_mem() - driver_slack();
      if (tp_on() && getenv("ARC_TP_SIM") && atoi(getenv("ARC_TP_SIM")) != 0) room /= opt.tp_size;  // (every shard on one GPU)
      if (device_mem() > 0 && res_need > room) {
        w8_resident = false;
        if (!opt.dry)
          LOG_INF("inferzero: the weights are decoded just in time: the file and its decoded copy need %.2f GiB, the GPU "
                  "has %.2f GiB less %.1f for the driver (--budget N keeps them resident anyway)\n",
                  res_need / 1073741824.0, device_mem() / 1073741824.0, driver_slack() / 1073741824.0);
      }
    }
    // (discrete cards with 8-lane XMX, the Alchemist A-series: the Arc 140T preset, which decodes the weights just in
    //  time, rather than resident weights on DP4a, unless --budget was given. An A770's 4B 4K prompt 3,600 -> 4,821
    //  tok/s with 3.98 GiB of buffers against 7.40, generation the same (hansong80, issue #35, release .02); the
    //  laptop's 4B, the preset emulated against resident DP4a: KL 0.0039 over 2 x 4,096 tokens)
    // (ARC_140T_RES=1: both, resident for the short chunks, just in time for the long ones; zero/xe2/engine_xe2.h)
    static const bool res = getenv("ARC_140T_RES") && atoi(getenv("ARC_140T_RES")) != 0;
    if (res && w8_resident && !tp_on() && !zrt::integrated() && p140_off_resident()) {
      p140_res_ = true;
      return;
    }
    // (#99: ARC_140T_RES=1 asked, but the resident copy does not fit this GPU (above): the preset just in time alone)
    if (res && !w8_resident && !tp_on() && !zrt::integrated() && !opt.dry)
      LOG_INF("inferzero: ARC_140T_RES=1: the resident copy does not fit this GPU, the XMX + H8 preset decodes just in "
              "time only\n");
    if (w8_resident && !opt.w8_budget_set && !tp_on() && !zrt::integrated() && p140_off_resident()) {
      w8_resident = false;
      if (!opt.dry)
        zlog::eprintf("inferzero: the decoded weights are not kept resident: the XMX + H8 preset is faster on this "
                      "card (--budget %.0f keeps them)\n", opt.w8_budget_gb);
    }
  }

  // ops.cl's gdn_conv_tok block, from its begin line to its end line: the DeltaNet conv's code, put in front of
  // decode.cl for the one-token GEMV with the conv in its epilogue (-DGDN_CONV)
  const std::string& gdn_conv_src() {
    if (gdn_conv_src_.empty()) {
      const std::string& o = ops_.for_kernel("gdn_conv");
      const size_t a = o.find("// ---- gdn_conv_tok begin"), b = o.find("// ---- gdn_conv_tok end");
      if (a == std::string::npos || b == std::string::npos || b < a)
        throw std::runtime_error("ops.cl: the gdn_conv_tok block's begin / end lines were not found");
      gdn_conv_src_ = o.substr(a, b - a);
    }
    return gdn_conv_src_;
  }
  std::string gdn_conv_src_;
  // (moe_gateup_q -DGU_SWQ, ARC_MOE_GU_SWQ: ops.cl's swq block, silu / gelu_tanh / quant_store16 / swiglu_sb, in front
  //  of decode.cl, so the shared expert's quantization is swiglu_quant's own code)
  const std::string& swq_src() {
    if (swq_src_.empty()) {
      const std::string& o = ops_.for_kernel("swiglu_quant");
      const size_t a = o.find("// ---- swq begin"), b = o.find("// ---- swq end");
      if (a == std::string::npos || b == std::string::npos || b < a)
        throw std::runtime_error("ops.cl: the swq block's begin / end lines were not found");
      swq_src_ = o.substr(a, b - a);
    }
    return swq_src_;
  }
  std::string swq_src_;
  // (-DMROUTE, ARC_MOE_ROUTE_EPI: moe.cl's mroute block, moe_route1's body and its epilogue, in front of the router's
  //  kernel, so the routing is moe_route1's own code)
  const std::string& mroute_src() {
    if (mroute_src_.empty()) {
      const size_t a = moe_src_.find("// ---- mroute begin"), b = moe_src_.find("// ---- mroute end");
      if (a == std::string::npos || b == std::string::npos || b < a)
        throw std::runtime_error("moe.cl: the mroute block's begin / end lines were not found");
      mroute_src_ = moe_src_.substr(a, b - a);
    }
    return mroute_src_;
  }
  std::string mroute_src_;
  // a build that may fail, null then: the caller takes another form (a compiler error on one form, #270)
  cl_kernel kernel_soft(const std::string& which, const std::string& defs, const char* name) {
    struct Soft {
      bool& f;
      bool was;
      ~Soft() { f = was; }
    } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    try {
      return kernel(which, defs, name);
    } catch (const std::exception&) {
      return nullptr;
    }
  }
  // (Q4_1 / Q5_1 with their mins where w8_mins_on: every kernel that decodes them, whatever its route, is built with
  //  -DPMIN here, so none can be left on the requantized values)
  std::string pmin_defs(const std::string& defs) const {
    const std::string d = defs + " ";
    const bool t = d.find("-DQT=3 ") != std::string::npos || d.find("-DQT=7 ") != std::string::npos;
    return t && w8_mins_on() ? defs + " -DPMIN" : defs;
  }
  cl_kernel kernel(const std::string& which, const std::string& defs0, const char* name) {
    const std::string defs = pmin_defs(defs0);
    const std::string key = which + defs + "|" + name;
    auto it = kcache_.find(key);
    if (it != kcache_.end()) return it->second;
    if (which == "asr" && asr_src_.empty()) {  // (the Qwen3-ASR encoder's kernels, zero/kernels/asr.cl: read when first used)
      asr_src_ = read_file(opt.kernel_dir + "/asr.cl");
      if (asr_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/asr.cl");
    }
    if (which == "wh" && wh_src_.empty()) {  // (Whisper's own kernels, zero/whisper_engine.h)
      wh_src_ = read_file(opt.kernel_dir + "/whisper.cl");
      if (wh_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/whisper.cl");
    }
    if (which == "x16" && x16_src_.empty()) {  // (the f16 XMX prompt GEMM of discrete GPUs, zero/xe2/engine_xe2.h)
      x16_src_ = read_file(opt.kernel_dir + "/gemm_x16.cl");
      if (x16_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/gemm_x16.cl");
    }
    if (which == "xw" && xw_src_.empty()) {  // (the H8R GEMM on XMX with wider tiles, zero/xe2/engine_xw.h)
      xw_src_ = read_file(opt.kernel_dir + "/gemm_xw.cl");
      if (xw_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/gemm_xw.cl");
    }
    if (which == "xw8" && xw8_src_.empty()) {  // (its 8-lane form, the 140T: zero/xe2/engine_xw.h)
      xw8_src_ = read_file(opt.kernel_dir + "/gemm_xw8.cl");
      if (xw8_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/gemm_xw8.cl");
    }
    if (which == "mxw8" && mxw8_src_.empty()) {  // (the MoE expert tiles on 8-lane XMX, wide: ARC_MOE_XW8, expert.h)
      mxw8_src_ = read_file(opt.kernel_dir + "/moe_xw8.cl");
      if (mxw8_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/moe_xw8.cl");
    }
    if (which == "one" && one_src_.empty()) {  // (the experts with one scale a column and token: ARC_MOE_ONE, expert.h)
      one_src_ = read_file(opt.kernel_dir + "/moe_one.cl");
      if (one_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/moe_one.cl");
    }
    if (which == "x8" && x8_src_.empty()) {  // (the XMX prompt GEMM of GPUs with 8-lane sub-groups, gemm_kernel)
      x8_src_ = read_file(opt.kernel_dir + "/gemm_x8.cl");
      if (x8_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/gemm_x8.cl");
    }
    if (which == "h8" && h8_src_.empty()) {  // (the H8 rotations, zero/engine_h8.h)
      h8_src_ = read_file(opt.kernel_dir + "/h8.cl");
      if (h8_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/h8.cl");
    }
    // (the shared tile functions, kernels/gemm/tile.h.cl, in front of the XMX files that use them: gdn_x.cl, attn_fx.cl,
    //  attn_x.cl. The ops parts hold it as a part of their own, KernelParts::kOps; its include guard keeps attnx's
    //  second copy, the ops parts behind attn_x.cl, out)
    auto tile_src = [&]() {
      const std::string t = read_file(opt.kernel_dir + "/gemm/tile.h.cl");
      if (t.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/gemm/tile.h.cl");
      return t + "\n";
    };
    if (which == "gdnx" && gdnx_src_.empty()) {  // (the chunked DeltaNet on XMX, zero/xe2/engine_xe2.h)
      gdnx_src_ = read_file(opt.kernel_dir + "/gdn_x.cl");
      if (gdnx_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/gdn_x.cl");
      gdnx_src_ = tile_src() + gdnx_src_;
    }
    if (which == "gdna" && gdna_src_.empty()) {  // (the DeltaNet with its products made ahead, zero/xe2/engine_xe2.h)
      gdna_src_ = read_file(opt.kernel_dir + "/gdn_ahead.cl");
      if (gdna_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/gdn_ahead.cl");
      gdna_src_ = tile_src() + gdna_src_;
    }
    if (which == "hcx" && hcx_src_.empty()) {  // (the HC mixers' up and mean in one launch, gemm/strategies/mixer.h)
      hcx_src_ = read_file(opt.kernel_dir + "/hc_x.cl");
      if (hcx_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/hc_x.cl");
      hcx_src_ = tile_src() + hcx_src_;
    }
    if (which == "f32x" && f32x_src_.empty()) {  // (the f32 products of a prompt chunk on XMX, gemm/strategies/f32.h)
      f32x_src_ = read_file(opt.kernel_dir + "/f32_x.cl");
      if (f32x_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/f32_x.cl");
    }
    if (which == "vitx" && vitx_src_.empty()) {  // (the encoders' f16 product on XMX, gemm/strategies/f16.h)
      vitx_src_ = read_file(opt.kernel_dir + "/vit_x.cl");
      if (vitx_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/vit_x.cl");
      vitx_src_ = tile_src() + vitx_src_;
    }
    if (which == "attnfx" && attnfx_src_.empty()) {  // (the prompt attention as flash attention on XMX, engine_xe2.h)
      attnfx_src_ = read_file(opt.kernel_dir + "/attn_fx.cl");
      if (attnfx_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/attn_fx.cl");
      attnfx_src_ = tile_src() + attnfx_src_;
    }
    if (which == "attnfxq" && attnfxq_src_.empty()) {  // (the same with QSA's masks, engine_xe2.h attnfxq_kernel)
      attnfxq_src_ = read_file(opt.kernel_dir + "/attn_fxq.cl");
      if (attnfxq_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/attn_fxq.cl");
      attnfxq_src_ = tile_src() + attnfxq_src_;
    }
    if (which == "attnfx16" && attnfx16_src_.empty()) {  // (precise QSA's prompt attention in f16 on XMX, engine_qwen.h)
      attnfx16_src_ = read_file(opt.kernel_dir + "/attn_fx16.cl");
      if (attnfx16_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/attn_fx16.cl");
      attnfx16_src_ = tile_src() + attnfx16_src_;
    }
    if (which == "inkx" && inkx_src_.empty()) {  // (Inkling 2's prompt attention on XMX, xe2/engine_ink_x.h)
      inkx_src_ = read_file(opt.kernel_dir + "/ink_attn_x.cl");
      if (inkx_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/ink_attn_x.cl");
      inkx_src_ = tile_src() + inkx_src_;
    }
    if (which == "inkx8" && inkx8_src_.empty()) {  // (the same on 8-lane XMX, xe2/engine_ink_x.h)
      inkx8_src_ = read_file(opt.kernel_dir + "/ink_attn_x8.cl");
      if (inkx8_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/ink_attn_x8.cl");
      inkx8_src_ = tile_src() + inkx8_src_;
    }
    if (which == "attnx" && attnx_src_.empty()) {  // (attn_q8 on XMX: attn_x.cl in front of the ops parts, engine_xe2.h)
      const std::string ax = read_file(opt.kernel_dir + "/attn_x.cl");
      if (ax.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/attn_x.cl");
      attnx_src_ = tile_src() + ax + "\n" + ops_.for_kernel("attn_q8");
    }
    if (which == "gemmw8i" && gemmw8i_src_.empty())  // (the expert tile that decodes its weights, gemm.cl -DW8_INLINE)
      gemmw8i_src_ = dec_.for_kernel("decode_w8_sb") + "\n" + gemm_src_;
    const std::string& src = which == "gemm" ? gemm_src_ : which == "decode" ? dec_.for_kernel(name) : which == "moe" ? moe_src_
                             : which == "gemmw8i" ? gemmw8i_src_
                             : which == "asr" ? asr_src_ : which == "wh" ? wh_src_
                             : which == "x16" ? x16_src_ : which == "h8" ? h8_src_ : which == "x8" ? x8_src_
                             : which == "gdnx" ? gdnx_src_ : which == "attnx" ? attnx_src_
                             : which == "attnfx" ? attnfx_src_ : which == "attnfxq" ? attnfxq_src_
                             : which == "attnfx16" ? attnfx16_src_ : which == "vitx" ? vitx_src_
                             : which == "inkx" ? inkx_src_ : which == "inkx8" ? inkx8_src_
                             : which == "xw" ? xw_src_ : which == "xw8" ? xw8_src_
                             : which == "mxw8" ? mxw8_src_ : which == "one" ? one_src_
                             : which == "gdna" ? gdna_src_ : which == "hcx" ? hcx_src_
                             : which == "f32x" ? f32x_src_
                             : ops_.for_kernel(name);
    // (the H8 rotation, kernels/rot.cl, in front of the kernels that use it: h8.cl's, decode.cl's h8r_decode and
    //  ops.cl's rmsnorm_h8r)
    const bool rot = which == "h8" || defs.find("-DH8RDEC") != std::string::npos || defs.find("-DH8NORM") != std::string::npos;
    if (rot && rot_src_.empty()) {
      rot_src_ = read_file(opt.kernel_dir + "/rot.cl");
      if (rot_src_.empty()) throw std::runtime_error("kernel file not found: " + opt.kernel_dir + "/rot.cl");
    }
    // (the one-token GEMV with the DeltaNet conv in its epilogue, decode.cl -DGDN_CONV: ops.cl's gdn_conv_tok block in
    //  front, so the conv is gdn_conv's own code, one copy for both)
    const bool gconv = which == "decode" && defs.find("-DGDN_CONV") != std::string::npos;
    // (-DGU_SWQ: the swq block in front, with the ops kernels' two-pass offsets, as swiglu_quant is built)
    const bool gswq = which == "decode" && defs.find("-DGU_SWQ") != std::string::npos;
    const bool mrt = defs.find("-DMROUTE") != std::string::npos;  // (the routing in the router's launch, moe.cl)
    const bool q2_in = which == "ops" || which == "attnx" || (gswq && defs.find("-DQ2_AQ=") == std::string::npos);
    const std::string q2d = q2_in ? q2_defs_ : std::string();
    // (ARC_MOE_XEMU: the expert tiles' XMX form with the DPAS emulated, gemm.cl -DTILE_EMU: the shared tile functions
    //  in front, as bench/pp_kit_moe.h builds it; its own cache key, defs holding -DTILE_EMU)
    const bool temu = (which == "gemm" || which == "gemmw8i") && defs.find("-DTILE_EMU") != std::string::npos;
    auto p = cl_.build(rot     ? rot_src_ + "\n" + src
                       : gconv ? gdn_conv_src() + "\n" + src
                       : gswq  ? swq_src() + "\n" + src
                       : mrt   ? mroute_src() + "\n" + src
                       : temu  ? tile_src() + src
                               : src,
                       "-cl-std=CL3.0 -cl-mad-enable " + defs + q2d +
                            (cl_.sg8 ? "" : " -DNO_SG8"));
    progs_.push_back(p);
    cl_kernel k = cl_.kernel(p, name);
    if (zrt::kit) kit_meta_[k] = {which, defs, name};  // (runz --kernel-kit: its other forms built from these)
    return kcache_[key] = k;
  }
  // (experiments: ARC_GEMM_DEFS adds build options, ARC_GEMM_TM sets the tokens per sub-group)
  static const std::string& gemm_extra() {
    // (inside a lambda: MSVC 19.51 leaves a static std::string empty when it is copy-initialized from a ?: whose
    //  result is a temporary std::string, so this switch did nothing on Windows until 2026-12-07)
    static const std::string e = [] {
      const char* d = getenv("ARC_GEMM_DEFS");
      return d ? std::string(" ") + d : std::string();
    }();
    return e;
  }
  static int gemm_tm() {  // (16 or 32: gemm.cl keeps TM / 16 activation vectors per lane)
    static const int tm = [] {
      const int t = getenv("ARC_GEMM_TM") ? atoi(getenv("ARC_GEMM_TM")) : 16;
      if (t == 16 || t == 32) return t;
      zlog::eprintf("inferzero: ARC_GEMM_TM=%d not supported (16 or 32): 16\n", t);
      return 16;
    }();
    return tm;
  }
  static const char* xmx_defs() {
    static const int t = getenv("ARC_XMX_TRY") ? atoi(getenv("ARC_XMX_TRY")) : 0;
    return t == 2 ? " -DTP=8" : t == 3 ? " -DTP=8 -DDBG_NOBCAST" : " -DXMX -DTP=8";
  }
  // The 140T preset's XMX form (gemm_x8.cl, 32 tokens, 2 column groups): its register file per layout, 1 = 128, 0 =
  // 256. 128 only for H8R (111), the layout its 2026-11-08 sweep measured at 128 (docs/xe2-tuning.md: the other
  // layouts spilled there at 32 tokens). ocloc 26.40 arl-h / dg2-g10, 2026-12-09, scratch messages at 128 / 256: 111
  // 0 / 0; 110 297 / 0; 100-103 133-677 / 0, with or without -DACT32, the same or fewer instructions at 256 (a 140T's
  // driver 26.44 printed the same forms spilling 1,568-9,984 bytes a thread: tof06, #127). Bit for bit either way
  static int p140_g128(int qtype) { return qtype == 111 ? 1 : 0; }
  // (xe2_gemm_grf / moe_grf / cg: zero/xe2/engine_xe2.h, the defaults on GPUs without XMX)
  // tm: tokens per sub-group (0: gemm_tm()); g128: 1 the default register file, 0 256 registers, -1 xe2_gemm_grf()
  // (the 140T preset, zero/xe2/engine_xe2.h p140_, picks both per GEMM)
  cl_kernel gemm_kernel(int qtype, bool act32, int xmx = -1, int cg = 1, int tm = 0, int g128 = -1,
                        const char* more = "") {  // (more: options in front of the kernel's own)
    if (qtype == kGemmQ8M && xmx < 0 && !q8m_xmx_ok_) xmx = 0;  // (its XMX form not checked, or it differed)
    const int tmv = tm ? tm : gemm_tm();
    std::string grf = g128 < 0 ? xe2_gemm_grf() : g128 ? std::string() : std::string("-cl-intel-256-GRF-per-thread ");
    // (the 16-lane XMX form at the default 128 where it spills there: 256, xmx_fits128 in zero/gemm/layer.h.
    //  ARC_GEMM_GRF=128 asked for keeps 128; an ARC_GRF entry for gemm still decides over both, zero/clrt.h)
    {
      static const bool ask128 = getenv("ARC_GEMM_GRF") && std::string(getenv("ARC_GEMM_GRF")) == "128";
      if (g128 < 0 && grf.empty() && !ask128 && !cl_.sg8 && (xmx < 0 ? xmx_ : xmx != 0) && !xmx_fits128(qtype, act32))
        grf = "-cl-intel-256-GRF-per-thread ";
    }
    // (a GPU with 8-lane sub-groups, Arrow Lake H: its DPAS needs a kernel of its own, for the W8 and H8 layouts; the
    //  native types stay on DP4a there. ARC_XMX_TRY=2 / 3: the same kernel with DP4a for DPAS, right and wrong)
    if (cl_.sg8) {
      if ((xmx < 0 ? xmx_ : xmx != 0) && qtype >= 100) {
        static const int t = getenv("ARC_XMX_TRY") ? atoi(getenv("ARC_XMX_TRY")) : 0;
        return kernel("x8", grf + "-DQTYPE=" + std::to_string(qtype) + (act32 ? " -DACT32" : "") +
                                (tmv != 16 ? " -DTM=" + std::to_string(tmv) : std::string()) + xe2_cg_defs(cg) +
                                x8_defs() + (t == 2 ? " -DX8_EMU" : t == 3 ? " -DX8_EMU -DDBG_NOBCAST" : ""),
                      "gemm_x8");
      }
      xmx = 0;
    }
    // (the layouts with mins at their former tokens a step on the 64-byte-register kinds: gemm::GpuDefaults::w8min_tp_keep.
    //  Only with 256 registers, where those forms were checked: at 128, the discrete cards' default (gemm_grf128),
    //  103, 102 -DACT32 and 103 -DACT32 spilled with it, ocloc 26.40 bmg-g21 / bmg-g31 / lnl-m 29-73 scratch messages
    //  (MaineTim's B60, #121: 1,024 / 1,920 / 2,176 bytes a thread), and 0 without it; 2026-12-08)
    const bool tp_keep = (qtype == 102 || qtype == 103) && gemm_defaults().w8min_tp_keep && !grf.empty();
    // (101 without -DACT32 on DP4a at 16 tokens, on the GPUs with 32-byte registers (8-lane sub-groups: Xe-LPG, the 140T,
    //  Alchemist): 8 tokens a step instead of gemm.cl's 16. At TP 16 it spills 15 scratch messages at 256 registers,
    //  ocloc 26.40 mtl-h / arl-h / dg2-g10 (a 140T's driver 26.44: 288 bytes a thread, tof06, #127), at TP 8 none, with
    //  the same instructions (1,793 / 1,792). Each token's sums keep their terms and order: bit for bit. The laptop's
    //  driver (32.0.101.9175) does not spill it at 16, and TP 8 is faster there too: the 27B --act256 (101 without
    //  -DACT32) pp4096 A B B A (TP 16 / 8 / 8 / 16) 111.5 / 137.6 / 127.0 / 109.4 tok/s, gate + up + down 23.7 / 17.8 /
    //  19.8 / 23.9 s. 2026-12-09)
    const bool tp8 = cl_.sg8 && qtype == 101 && !act32 && tmv == 16 && !(xmx < 0 ? xmx_ : xmx != 0);
    return kernel("gemm", grf + more + "-DQTYPE=" + std::to_string(qtype) + (act32 ? " -DACT32" : "") +
                              (tmv != 16 ? " -DTM=" + std::to_string(tmv) : std::string()) +
                              (tp8 ? " -DTP=8" : "") +
                              (tp_keep ? " -DW8M_TP_KEEP" : "") + xe2_cg_defs(cg) + gemm_extra() +
                              ((xmx < 0 ? xmx_ : xmx != 0) ? xmx_defs() + xe2_x2d() + xe2_wpf() : std::string()),
                  "gemm");
  }
  // whether gemm_kernel(qtype, ..., xmx) runs its products on XMX (--prof's int8 share, launch_bytes): logging only
  bool gemm_on_xmx(int qtype, int xmx = -1) const {
    return (xmx < 0 ? xmx_ && (qtype != kGemmQ8M || q8m_xmx_ok_) : xmx != 0) && (!cl_.sg8 || qtype >= 100);
  }
  // XMX for the prompt GEMMs (gemm.cl -DXMX): taken only when the GPU offers 16-lane DPAS (ClRt::xmx) and the XMX
  // kernels give the DP4a kernels' results bit for bit on random data: every weight layout with and without per-32
  // activation scales, as the engine launches them (store; split-K pieces accumulating; the fused SwiGLU; several
  // work-group shapes and row groups) and the mixture-of-experts tile kernel (two experts, partial tiles, a row map
  // and routing weights). A GPU or driver that differs, or a kernel that does not build, keeps DP4a. Written without
  // an XMX GPU at hand (this laptop's Xe-LPG has none): the check is what guards it on the GPUs that have one.
  // (ARC_XMX_TRY=1: the check on any GPU; =2: a DP4a variant in the XMX slot, which must pass; =3: a wrong one, which
  //  must fail)
  bool xmx_ = false;
  // ARC_MOE_X8=1 (2026-11-23, opt-in until an A770 measures it): the MoE expert GEMMs of prompt chunks on 8-lane XMX
  // (gemm_x8.cl -DMOE_TILES) instead of gemm.cl's DP4a tile kernel, on GPUs with 8-lane DPAS where XMX is on (Alchemist;
  // the 140T in its preset). An A770's 35B spent 52-57 % of its prompt in the DP4a expert GEMMs and decode_w8 (#45).
  // Checked at start against the DP4a tile kernel bit for bit (xmx_check: two experts, partial tiles, a row map, the
  // routing weights, the fused SwiGLU, two work-group shapes); a difference keeps DP4a for the tiles only
  static bool moe_x8_env() {
    static const bool on = getenv("ARC_MOE_X8") && atoi(getenv("ARC_MOE_X8")) != 0;
    return on;
  }
  bool moe_x8_ok_ = true;
  bool q8m_held_ = false;    // (this load has such weights: w8_mins_held, set before xmx_check)
  bool q8m_xmx_ok_ = false;  // (Q4_1 / Q5_1 with their mins, gemm.cl QTYPE 7: its XMX tile passed xmx_check)
  // ARC_MOE_XW8=1 (2026-12-08, opt-in until an A770 / a 140T measures it, #125 / #127): the MoE expert tiles on 8-lane
  // XMX with a wider tile (zero/kernels/moe_xw8.cl: a 16-slot tile x 32 columns a sub-group for per-32 scales, x 16 for
  // per-16, against gemm_x8's x 8), for the W8 layouts 100 / 101. Takes precedence over ARC_MOE_X8. Checked at start
  // against the DP4a tile kernel bit for bit (xmx_check); a difference keeps the tiles off it (moe_xw8_ok_)
  // (its value: 1 or 32 the widest spill-free form (32 columns for 101, 16 for 100); 16 the 16-column form for both,
  //  for the owners' A B; NC 4, 64 columns, spills 653 bytes and is not built)
  static int moe_xw8_cols() {
    static const int v = getenv("ARC_MOE_XW8") ? atoi(getenv("ARC_MOE_XW8")) : 0;
    return v;
  }
  static bool moe_xw8_env() { return moe_xw8_cols() != 0; }
  // (ARC_MOE_XW8_TEST=2 / 3: engine.h's experts-alone path on an 8-lane iGPU without XMX, DPAS emulated right / wrong)
  static int moe_xw8_test() {
    static const int v = getenv("ARC_MOE_XW8_TEST") ? atoi(getenv("ARC_MOE_XW8_TEST")) : 0;
    return v == 2 || v == 3 ? v : 0;
  }
  bool moe_xw8_ok_ = true;
  bool moe_xw8_solo_ = false;  // (its tiles on XMX by themselves, XMX off for the rest: an 8-lane iGPU, engine.h)
  // (16 lanes: the native Q8_0 form's MoE tile (QTYPE 8) passed xmx_check on XMX. False until it has: those tiles
  //  stay on DP4a then. ARC_XMX_FORCE skips the speed check alone, never this one; engine_moe.h)
  bool moe_q8_xmx_ok_ = false;
  // (Inkling 2's up pass, the tiles with situ for SwiGLU (-DMOE_SITU), passed xmx_check on XMX. False until it has:
  //  those launches alone stay on DP4a, zero/gemm/strategies/expert.h moe_gemm)
  bool moe_situ_xmx_ok_ = false;
  // (ARC_MOE_LEAN's tiles: the start check passed them on this GPU, zero/gemm/strategies/expert.h moe_lean_form)
  bool moe_lean_ok_ = false;
  bool moe_lean_situ_ok_ = false;  // (the same for Inkling's up pass, its situ tiles: their own check)
  bool moe_lean_q8_ok_ = false;    // (the Q8_0 form's (8) lean tile, form a: checked where its XMX tile passed)
  bool moe_lean_2d_ok_ = false;    // (ARC_MOE_LEAN=2: the down's form c (+ b), 2D block reads: its own check)
  // ARC_MOE_DPASW=1 (2026-11-24, opt-in): the split DPAS (dpasw, a fused EU pair) in the 8-lane expert kernels, gemm_x8's
  // tiles (-DX8_DPASW) and moe_rg's 8-lane form (-DRG_DPASW): a work-group's two sub-groups share the token operand, each
  // reading half. Discrete 8-lane cards only (Alchemist; the big tile's ARC_GEMM_XW_DPASW gained 3.6 % on an A770, #45).
  // Covered by the same checks as the plain forms (xmx_check's tiles, moe_rg's first use), bit for bit against DP4a
  bool moe_dpasw_on() const {
    static const bool on = getenv("ARC_MOE_DPASW") && atoi(getenv("ARC_MOE_DPASW")) != 0;
    return on && cl_.sg8 && cl_.xmx && !zrt::integrated();
  }
  bool xmx_slow_ = false;  // (the check failed on speed, the results being right: no retry without 2D loads)
  // mode 0: the plain XMX kernels and the MoE tiles; mode 1: the H8 kernels this engine runs (its column groups) and the
  // 140T preset's, checked apart and kept per kind by the caller (zero/engine.h): a failing H8 kernel then turns H8
  // off, not XMX (self audit 2026-11-08)
  // what a prompt GEMM of this weight layout runs on (gemm_kernel's rule with xmx = -1), for the encoders' log lines
  // (E0, 2026-11-21): XMX where it passed its check, on 8-lane GPUs only for the W8 layouts (>= 100)
  const char* gemm_path_name(int qtype) const { return xmx_ && (!cl_.sg8 || qtype >= 100) ? "XMX" : "DP4a"; }
  // W3 (2026-11-21, QUEUE "a warning when the Intel driver is too old"): a start-up self-check of the GPU's matrix
  // kernels against the CPU, for a bad driver whose version looks fine. A Q8_0 matrix of 64 x 1,024 random values and
  // 4 x gemm_tm() tokens through the DP4a prompt GEMM, against the CPU's sums of the same int8 values in double; the
  // XMX kernels are compared with this one bit for bit by xmx_check. A relative error past 1e-3 or a value that is not
  // finite gives the same warning as an old driver (the log, the web UI and the launchers, through driver_warning),
  // never a refusal to start. Once per process, a few ms; ARC_SELF_CHECK=0 skips it, =2 warns as if it had failed
  // (once per engine, not per process: a split over unlike GPUs, or a driver per device, checks each one; the
  //  Researcher's review. A model loaded again checks again, a few ms)
  bool self_checked_ = false;
  void gemm_self_check() {
    zrt::LaunchReal real_;  // (run for real under runz --spill-dry: zero/clrt.h)
    if (self_checked_) return;
    self_checked_ = true;
    [this] {
      if (getenv("ARC_SELF_CHECK") && atoi(getenv("ARC_SELF_CHECK")) == 0) return;
      const int M = 4 * gemm_tm(), N = 64, K = 1024, nsb = K / 256;
      uint32_t seed = 2026112;
      auto rndf = [&](float lo, float span) {
        seed = seed * 1664525u + 1013904223u;
        return lo + (float)(seed % 100000) * (span / 100000.0f);
      };
      std::vector<float> w((size_t)N * K), x((size_t)M * K);
      for (auto& v : w) v = rndf(-1.0f, 2.0f);
      for (auto& v : x) v = rndf(-2.0f, 4.0f);
      const std::vector<uint8_t> q = quantize_rows_q8_0(w.data(), N, K);
      RepackedWeight rw;
      repack_rows(GGML_Q8_0, q.data(), K, 0, N, rw);
      std::vector<int8_t> aq((size_t)M * K);
      std::vector<float> asc((size_t)(K / 32) * M);
      std::vector<uint16_t> ab((size_t)(K / 16) * M);
      quantize_act_cpu(x.data(), M, K, aq.data(), asc.data(), ab.data(), true);
      // the CPU's result: the weights as stored, times the activations as quantized, in double
      std::vector<float> wf((size_t)N * K);
      const size_t rb = (size_t)nsb * gguf_sb_bytes(GGML_Q8_0);
      for (int n = 0; n < N; ++n) dequant_row(GGML_Q8_0, q.data() + (size_t)n * rb, K, wf.data() + (size_t)n * K);
      std::vector<double> ref((size_t)M * N);
      double refmax = 0;
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
          double s = 0;
          for (int k = 0; k < K; ++k)
            s += (double)wf[(size_t)n * K + k] * ((double)aq[(size_t)m * K + k] * asc[(size_t)(k / 32) * M + m]);
          ref[(size_t)m * N + n] = s;
          refmax = std::max(refmax, std::fabs(s));
        }
      std::vector<float> got((size_t)M * N, 0.0f);
      cl_mem bq = nullptr, bh = nullptr, ba = nullptr, bs = nullptr, bb = nullptr, bc = nullptr;
      struct FreeAll {
        Engine* e;
        std::vector<cl_mem*> v;
        ~FreeAll() { for (cl_mem* m : v) e->free_buf(*m); }
      } free_all{this, {&bq, &bh, &ba, &bs, &bb, &bc}};
      try {
        bq = buf(rw.wq.size() * 4, rw.wq.data());
        bh = buf(rw.wh.size() * 4, rw.wh.data());
        ba = buf(aq.size(), aq.data());
        bs = buf(asc.size() * 4, asc.data());
        bb = buf(ab.size() * 2, ab.data());
        bc = buf(got.size() * 4);
        cl_kernel k = gemm_kernel(GGML_Q8_0, true, 0, 1);
        int MM = M, NN = N, KK = K, ldc = N, coff = 0, acc = 0, rg = 1, s0 = 0, s1 = nsb;
        set_args(k, 0, bq, bh, ba, bs, bb, bc, MM, NN, KK, ldc, coff, acc, rg, s0, s1);
        size_t gws[2] = {(size_t)N * (M / gemm_tm()), 1}, lws[2] = {16, 1};
        run("self_check", k, 2, gws, lws);
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, bc, CL_TRUE, 0, got.size() * 4, got.data(), 0, nullptr, nullptr));
      } catch (const std::exception& e) {
        LOG_WRN("inferzero: the GPU self-check could not run (%s): not checked\n", e.what());
        return;
      }
      double err = 0;
      bool finite = true;
      for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) { finite = false; break; }
        err = std::max(err, std::fabs((double)got[i] - ref[i]));
      }
      double rel = err / std::max(1e-9, refmax);
      const double measured = rel;
      const bool test = getenv("ARC_SELF_CHECK") && atoi(getenv("ARC_SELF_CHECK")) == 2;  // (=2: a test of the warning)
      if (test) rel = 1.0;
      if (finite && rel <= 1e-3) return;
      char d[160];
      if (test) snprintf(d, sizeof d, "a test: ARC_SELF_CHECK=2; measured %.2g", measured);
      else snprintf(d, sizeof d, finite ? "a relative error of %.2g" : "values that are not numbers", rel);
      LOG_WRN("inferzero: the GPU's matrix kernels gave wrong results in the start-up check (%s against the CPU): "
              "answers will be wrong. Install Intel's current Arc / Core Ultra graphics driver\n", d);
      std::lock_guard<std::mutex> g(ClRt::driver_warning_mu());
      std::string& w8 = ClRt::driver_warning();
      if (!w8.empty()) w8 += " ";
      w8 += std::string("The GPU's matrix kernels gave wrong results in a start-up check (") + d +
            " against the CPU): answers will be wrong. Install Intel's current Arc / Core Ultra graphics driver.";
    }();
  }
  // The GPU's part of a start, after build_kernels: its DP4a GEMM checked against the CPU, its XMX kernels against
  // DP4a, and the forms that follow from what passed (init(), and init_bare() for an engine without a language model)
  void init_xmx() {
    if (!opt.dry) gemm_self_check();  // (W3: the DP4a GEMM against the CPU, a bad driver; zero/engine_setup.h)
    const bool xmx_force = getenv("ARC_XMX_FORCE") && atoi(getenv("ARC_XMX_FORCE")) != 0;
    const bool sg8_igpu = cl_.sg8 && zrt::integrated();
    if (!opt.dry && cl_.xmx && sg8_igpu && !xmx_force && !p140_ && !getenv("ARC_XMX_TRY")) {
      if (first_for_device("xmx_off8"))
        zlog::eprintf("inferzero: XMX off on this 8-lane GPU (slower than DP4a on a 140T); ARC_XMX_FORCE=1 to try it\n");
    }
    if (!opt.dry && ((cl_.xmx && (!sg8_igpu || xmx_force || p140_)) || getenv("ARC_XMX_TRY"))) {  // (ARC_XMX_TRY=1: the check on any GPU, tests)
      // (the switches of zero/xe2/engine_xe2.h, before the check so it covers them: every GPU that offers XMX, discrete
      // or integrated; a GPU without it, as the 125H, never comes here)
      xe2_ = true;
      // (once per kind of GPU (cl_.device_id: its name and driver) in a process: a tensor split's GPUs are all one
      //  device (ClRt::open_devices), and 4 B60s loaded in 8.7-14.9 s with each shard checking again. Once per
      //  process before the audit of 2026-11-23 (the Researcher): a layer split of unlike cards (a B60 + an A770, #57)
      //  gave the second card the first one's results, the A770 the B60's 2D block loads, its own XMX kernels unchecked)
      // (and the expert tiles' own results, 2026-12-14: only the engine that ran the check had them, so the next one in
      //  the process (a model loaded again, a split's second shard) kept the defaults: the Q8_0 form's tiles on DP4a
      //  where XMX had passed, and the opt-in 8-lane tiles on XMX where they had failed)
      struct XmxKnown {
        int xmx = -1, x2d = 0, slow = 0;
        bool q8 = false, situ = false, x8 = true, xw8 = true, q8m = false;
      };
      static std::mutex xmx_mu;
      static std::map<std::string, XmxKnown> xmx_by_dev;
      XmxKnown got;
      q8m_held_ = w8_mins_held();
      {
        std::lock_guard<std::mutex> g(xmx_mu);
        // (keyed by the 140T preset too, 2026-12-02, table B finding 1: xmx_check skips its speed check when p140_ is on,
        //  so on a 140T the first model of a server decided XMX for every later model, with or without the speed check)
        // (and by whether the MoE tiles were checked, xmx_check_moe: a dense model's result does not vouch for them)
        XmxKnown& kn = xmx_by_dev[cl_.device_id + (p140_ ? "|p140" : "") + (xmx_check_moe() ? "|moe" : "") +
                                   (hp.inkling ? "|situ" : "") +  // (Inkling's own tile form)
                                   (q8m_held_ ? "|mins" : "")];  // (the Q4_1 / Q5_1 form, QTYPE 7)
        if (kn.xmx < 0) {
          int& xmx_known = kn.xmx;
          int& x2d_known = kn.x2d;
          int& slow_known = kn.slow;
          // (zero/xe2/engine_xe2.h: the check with the 2D block loads first, where they are wanted; a build that fails
          //  or differs leaves them out and checks again, so XMX itself is not lost to them)
          x2d_ = x2d_wanted();
          xmx_known = xmx_check() ? 1 : 0;
          if (x2d_ && !xmx_known && !xmx_slow_) {
            zlog::eprintf("inferzero: 2D block loads (ARC_GEMM_2D) do not build or differ: not used\n");
            x2d_ = false;
            xmx_known = xmx_check() ? 1 : 0;
          }
          x2d_known = x2d_ && xmx_known ? 1 : 0;
          slow_known = xmx_slow_ ? 1 : 0;
          kn.q8 = moe_q8_xmx_ok_, kn.situ = moe_situ_xmx_ok_, kn.x8 = moe_x8_ok_, kn.xw8 = moe_xw8_ok_;
          kn.q8m = q8m_xmx_ok_;
          if (xmx_known) zlog::eprintf("inferzero: XMX on for the prompt GEMMs (results checked against DP4a)%s\n",
                                 x2d_known ? ", with 2D block loads" : "");
        }
        got = kn;
      }
      xmx_ = got.xmx == 1;
      x2d_ = got.x2d == 1;
      moe_q8_xmx_ok_ = got.q8, moe_situ_xmx_ok_ = got.situ, moe_x8_ok_ = got.x8, moe_xw8_ok_ = got.xw8;
      q8m_xmx_ok_ = got.q8m;
      // (the XMX expert switches are skipped when XMX is off here: said, not silent (#45, skipzx-lab's A770, where the
      //  speed check picks DP4a for the 35B and ARC_MOE_X8 / ARC_MOE_RG_XMX did nothing without a word). Untested here)
      if (!xmx_ && !opt.dry && hp.n_expert > 0 && first_for_device("moe_xmx_unused")) {
        const bool x8 = cl_.sg8 && moe_x8_env(), xw8 = cl_.sg8 && moe_xw8_env();
        // (ARC_MOE_RG_XEMU: moe_rg's XMX form emulated and used whatever xmx_ is, so not this line's case. ARC_XMX_FORCE
        //  skips only the speed check: its hint only where that check chose DP4a. The Researcher's review of 1920822)
        const bool rg = getenv("ARC_MOE_RG_XMX") && atoi(getenv("ARC_MOE_RG_XMX")) != 0 && !rgx_emu();
        if (x8 || xw8 || rg) {
          std::string names;
          for (const auto& n : {std::make_pair(x8, "ARC_MOE_X8"), std::make_pair(xw8, "ARC_MOE_XW8"),
                                std::make_pair(rg, "ARC_MOE_RG_XMX")})
            if (n.first) names += std::string(names.empty() ? "" : " and ") + n.second;
          zlog::eprintf("inferzero: %s set but not used: XMX is off on this GPU (%s)\n", names.c_str(),
                        got.slow ? "the start-up speed check chose DP4a; ARC_XMX_FORCE=1 forces XMX, which also puts the "
                                   "dense prompt GEMMs on it, where the check found it slower"
                                 : "its kernels do not build or differ from DP4a");
        }
      }
      // (XMX slower than DP4a in the speed check of an iGPU: the GPU's own defaults, as on one without XMX)
      if (got.slow) xe2_ = false;
    }
    // (ARC_MOE_XW8=1 on an 8-lane iGPU whose XMX stays off (a 140T without ARC_XMX_FORCE or its preset; p140_wanted
    //  leaves MoE models out): moe_xw8's tiles checked alone (xmx_check mode 2) and used by themselves, the dense
    //  GEMMs on DP4a as before. Once per kind of GPU in a process. The Researcher's review of 365ef767)
    // (ARC_MOE_XW8_TEST=2 / 3, a test on an 8-lane iGPU without XMX (the 125H): this path with the DPAS emulated, right
    //  / wrong, as ARC_XMX_TRY=2 / 3 are for the rest, which they would turn on)
    moe_xw8_solo_ = false;
    if (!opt.dry && (cl_.xmx || moe_xw8_test() != 0) && sg8_igpu && !xmx_ && moe_xw8_env() && hp.n_expert > 0) {
      static std::mutex solo_mu;
      static std::map<std::string, bool> solo_by_dev;
      std::lock_guard<std::mutex> g(solo_mu);
      auto it = solo_by_dev.find(cl_.device_id);
      if (it == solo_by_dev.end()) it = solo_by_dev.emplace(cl_.device_id, (xmx_check(2), moe_xw8_ok_)).first;
      moe_xw8_ok_ = it->second;
      moe_xw8_solo_ = it->second;
    }
    // (the H8 kernels this engine runs, checked against DP4a apart from the rest of XMX and kept per kind of check, not
    //  once per process: a server that loads the 35B (no H8) and then the 27B (H8 + 4 column groups) checks those then;
    //  a failing H8 kernel turns H8 off, not XMX. Self audit 2026-11-08)
    if (!opt.dry && xmx_ && h8_) {
      static std::mutex h8_mu;
      static std::map<std::string, bool> h8_known;
      // (with the GPU's kind: a 140T and an A770, or a B70 and a B60, in one process share no check; audit 2026-11-23)
      const std::string key = cl_.device_id + "|" + std::to_string(h8_qtype()) + "|cg" + std::to_string(h8_cg_for(64)) + (p140_ ? "|140t" : "") +
                              (h8_env() ? "|env" : "") + (x2d_ ? "|2d" : "");
      std::lock_guard<std::mutex> g(h8_mu);
      auto it = h8_known.find(key);
      if (it == h8_known.end()) it = h8_known.emplace(key, xmx_check(1)).first;
      if (!it->second) {
        zlog::eprintf("inferzero: the H8 XMX kernels differ from DP4a or do not build: H8 off, XMX kept (please report)\n");
        p140_ = false;
        h8_auto_ = false;
        h8_ = false;
      }
    }
    // (not in a dry run: there XMX is never checked (xmx_ stays false), and --ctx auto's plan must still count H8's
    //  buffers the real load will have; audit 2026-11-17, the B390 / Lunar Lake default made it matter on shared memory)
    if (p140_ && !xmx_ && !opt.dry) {  // (its kernels did not build or differ: the plain DP4a path, and H8 only if asked for)
      p140_ = false;
      if (!h8_env()) h8_ = false;
    }
    if (h8_auto_ && !xmx_ && !opt.dry) {  // (the discrete default needs XMX: H8 on DP4a is not what was measured)
      h8_auto_ = false;
      if (!h8_env()) h8_ = false;
    }
    // (H8 turned off by a check above after build_kernels: its float copy (h8f_off_, the -DH8F of the four quantization
    //  kernels) is not read by anything any more. Dropped, and the kernels built again without it, before
    //  alloc_buffers sizes aq_: ~0.35 GB of the 27B back, and one float write a value less. The int8 rows the GEMMs
    //  read are the same. Audit 2026-11-18)
    if (!h8_ && h8f_off_) {
      h8f_off_ = 0;
      h8f_defs_.clear();
      if (!opt.dry) build_kernels();
    }
    if (p140_ && first_for_device("p140")) {
      const bool res = p140_res_;
      zlog::eprintf("inferzero: XMX + H8 preset (Arc 140T, A-series): for prompt chunks of %d+ tokens, %s DP4a below "
                    "(ARC_140T=0: off)\n",
                    p140_min(res), res ? "resident" : "just-in-time");
    }
    if (!opt.dry) x16_init();  // (the f16 XMX prompt GEMM: zero/xe2/engine_xe2.h)
    if (!opt.dry) xw_init();   // (the H8R GEMM with wider XMX tiles: the 140T preset and discrete cards' H8 (h8_auto_), or ARC_GEMM_XW=1: zero/xe2/engine_xw.h)
    if (!opt.dry) h8p_init();  // (ARC_H8_DENSE, after the tile's check: the same file)
    if (!opt.dry && hp.ssm_nv > 0) gdnx_init();  // (the chunked DeltaNet on XMX, ARC_GDN_CHUNK=3: the same file)
    if (!opt.dry && hp.ssm_nv > 0) gdna_init();  // (its products made ahead, ARC_GDN_AHEAD: the same file)
    if (!opt.dry && k_attn_q8_) attnx_init();      // (the prompt attention on XMX, ARC_ATTN_XMX=1: the same file)
    if (!opt.dry && k_attn_q8_) attnfx_init();     // (the prompt attention as flash attention on XMX, ARC_ATTN_FX=1: the same file)
  }
  // (the check's MoE tile cases (100 / 101 / 8 "moe"), only for a model with experts: a dense model never launches
  //  those kernels, yet built them at start-up, QTYPE 8's tile among them, which spills on a B580 (cbetti's log,
  //  2026-12-09). engine.h keys the cached result by it, so a MoE model after a dense one in a server checks them)
  bool xmx_check_moe() const { return hp.moe || hp.n_expert > 0; }
  bool xmx_check(int mode = 0) {
    zrt::LaunchReal real_;  // (run for real under runz --spill-dry: zero/clrt.h)
    // (M: 4 tiles of tm tokens, so every work-group shape below covers at least one; 64 with the default tm 16)
    // (N: 4 column groups, so ARC_GEMM_CG up to 4 is checked too)
    const int M = 4 * gemm_tm(), N = 64, K = 1024, nsb = K / 256, ng = 2 * N / 16;  // (weights for 2 * N rows: two experts)
    uint32_t seed = 12345;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    auto rndf = [&](float lo, float span) { return lo + (float)(rnd() % 10000) * (span / 10000.0f); };
    std::vector<uint32_t> wq((size_t)ng * nsb * 4 * 16 * 16), wh((size_t)ng * nsb * 10 * 16);
    for (auto& v : wq) v = rnd();
    for (auto& v : wh) {  // (floats in [0.001, 0.011): headers and scales of every layout read sensible values)
      const float f = rndf(0.001f, 0.01f);
      memcpy(&v, &f, 4);
    }
    std::vector<int8_t> aq((size_t)M * K);
    for (auto& v : aq) v = (int8_t)(rnd() >> 24);
    std::vector<float> asc((size_t)(K / 32) * M), c0((size_t)M * N);
    for (auto& v : asc) v = rndf(0.01f, 0.01f);
    for (auto& v : c0) v = rndf(-2.0f, 4.0f);  // (C before an accumulating launch: the gate of the SwiGLU)
    std::vector<uint16_t> ab((size_t)(K / 16) * M);
    for (auto& v : ab) v = (uint16_t)(int16_t)((int)(rnd() % 4001) - 2000);
    // MoE tiles: tiles[0] = count, then (expert, first slot, rows); expert 0: slots 0-15, 16-20; expert 1: 21-36, 37-39
    const std::vector<int> tiles{4, 0, 0, 16, 0, 16, 5, 1, 21, 16, 1, 37, 3}, tstart{0, 2, 4};
    std::vector<int> rowmap(M);
    std::vector<float> rowscale(M);
    for (auto& v : rowmap) v = (int)(rnd() % M);
    for (auto& v : rowscale) v = rndf(0.05f, 0.9f);
    cl_mem bq = buf(wq.size() * 4, wq.data()), bh = buf(wh.size() * 4, wh.data()), ba = buf(aq.size(), aq.data()),
           bs = buf(asc.size() * 4, asc.data()), bb = buf(ab.size() * 2, ab.data()), bc = buf((size_t)M * N * 4),
           bt = buf(tiles.size() * 4, tiles.data()), bts = buf(tstart.size() * 4, tstart.data()),
           bm = buf(rowmap.size() * 4, rowmap.data()), bw = buf(rowscale.size() * 4, rowscale.data());
    cl_mem be = nullptr;  // (Inkling's gate-up scales, an expert each)
    cl_mem q8 = nullptr, h8 = nullptr, a8 = nullptr, s8 = nullptr, b8 = nullptr, c8 = nullptr;  // (the speed check's)
    // (every buffer of the check freed on every way out, a throw too: audit 2026-11-18, they stayed for the process)
    struct FreeAll {
      Engine* e;
      std::vector<cl_mem*> v;
      ~FreeAll() { for (cl_mem* m : v) e->free_buf(*m); }
    } free_all{this, {&bq, &bh, &ba, &bs, &bb, &bc, &bt, &bts, &bm, &bw, &be, &q8, &h8, &a8, &s8, &b8, &c8}};
    std::string bad;
    // one case: C from c0, then launch(kernel) with the DP4a and the XMX kernel; their C must be equal bit for bit
    // (and the DP4a result finite and not all zero, or the comparison proves nothing)
    auto check = [&](const std::string& name, const std::function<cl_kernel(int)>& make,
                     const std::function<void(cl_kernel)>& launch) {
      std::vector<float> out[2];
      for (int x = 0; x < 2; ++x) {
        cl_kernel k = make(x);
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, bc, CL_TRUE, 0, c0.size() * 4, c0.data(), 0, nullptr, nullptr));
        launch(k);
        out[x].resize(c0.size());
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, bc, CL_TRUE, 0, out[x].size() * 4, out[x].data(), 0, nullptr, nullptr));
      }
      bool sane = false;
      for (size_t i = 0; i < out[0].size(); ++i) {
        if (!std::isfinite(out[0][i])) { sane = false; break; }
        sane = sane || out[0][i] != c0[i];
      }
      if (!sane || memcmp(out[0].data(), out[1].data(), out[0].size() * 4)) bad += " " + name;
    };
    struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    try {
      for (int q : {101, 100, 103, 102, 8, 12, 13, 14, 110, 111})  // (110, 111: H8, zero/engine_h8.h, never per-32 activations)
        for (int a32 = q >= 110 ? 0 : 1; a32 >= 0; --a32) {
          // (only when asked for: an H8 kernel that fails its check must not take XMX away from everything else)
          if (mode == 2) continue;  // (mode 2: moe_xw8's tiles alone, below)
          if (mode == 0 ? q >= 110 : (q < 110 || !(h8_ && (!p140_ || h8_env()) && q == h8_qtype()))) continue;  // (H8: mode 1 only)
          if (cl_.sg8 && q < 100) continue;  // (the native types stay on DP4a on 8-lane GPUs: nothing to compare)
          const std::string nm = std::to_string(q) + (a32 ? "/act32" : "");
          const int cg = q >= 110 ? h8_cg_for(N) : tile_cg_for(N);  // (H8: its default column groups, 4 on discrete cards)
          auto make = [&](int x) { return gemm_kernel(q, a32 != 0, x, cg); };
          // (wgy rows of tm tokens per work-group, rg row groups; split: superblocks per piece, 0 = one piece)
          auto dense = [&](int acc, int wgy, int rg, int split) {
            return [&, acc, wgy, rg, split](cl_kernel k) {
              int MM = M, NN = N, KK = K, ldc = N, coff = 0, rgg = rg;
              const int pieces = split ? (nsb + split - 1) / split : 1;
              size_t gws[2] = {(size_t)N * (M / gemm_tm() / wgy), (size_t)wgy}, lws[2] = {16 * (size_t)cg, (size_t)wgy};
              for (int sp = 0; sp < pieces; ++sp) {
                int s0 = nsb * sp / pieces, s1 = nsb * (sp + 1) / pieces, ac = sp == 0 ? acc : 1;
                set_args(k, 0, bq, bh, ba, bs, bb, bc, MM, NN, KK, ldc, coff, ac, rgg, s0, s1);
                run("xmx_check", k, 2, gws, lws);
              }
            };
          };
          check(nm + "/store", make, dense(0, 2, 4, 0));
          check(nm + "/split", make, dense(0, 4, 1, 1));
          check(nm + "/add", make, dense(1, 1, 2, 2));
          check(nm + "/swiglu", make, dense(2, 2, 4, 0));
        }
      // (Q4_1 / Q5_1 with their mins, QTYPE 7, on 16 lanes: random codes 0..31 and f16 scales and mins of their own; a
      //  difference or a failed build keeps DP4a for these types alone, q8m_xmx_ok_)
      if (!cl_.sg8 && mode == 0 && q8m_held_) {
        const std::string bad0 = bad;
        try {
          std::vector<uint32_t> w7(wq.size()), h7((size_t)ng * nsb * 8 * 16);
          for (auto& v : w7) v = rnd() & 0x1F1F1F1Fu;
          for (auto& v : h7) v = (0x1C00u + (rnd() >> 8) % 0x400u) | ((0x9C00u + (rnd() >> 8) % 0x400u) << 16);
          q8 = buf(w7.size() * 4, w7.data()), h8 = buf(h7.size() * 4, h7.data());
          for (int a32 = 1; a32 >= 0; --a32)
            for (int acc = 0; acc < 3; ++acc)
              check("7" + std::string(a32 ? "/act32" : "") + "/acc" + std::to_string(acc),
                    [&](int x) { return gemm_kernel(kGemmQ8M, a32 != 0, x, tile_cg_for(N)); }, [&](cl_kernel k) {
                      int MM = M, NN = N, KK = K, ldc = N, coff = 0, ac = acc, rg = 2, s0 = 0, s1 = nsb;
                      set_args(k, 0, q8, h8, ba, bs, bb, bc, MM, NN, KK, ldc, coff, ac, rg, s0, s1);
                      size_t gws[2] = {(size_t)N * (M / gemm_tm() / 2), 2}, lws[2] = {16 * (size_t)tile_cg_for(N), 2};
                      run("xmx_check", k, 2, gws, lws);
                    });
        } catch (const std::exception& e) {
          bad += std::string(" 7 does not build (") + e.what() + ")";
        }
        free_buf(q8), free_buf(h8);
        q8m_xmx_ok_ = bad == bad0;
        if (!q8m_xmx_ok_)
          LOG_WRN("inferzero: the Q4_1 / Q5_1 prompt GEMM on XMX differs from DP4a (%s ): DP4a for these types\n",
                  bad.substr(bad0.size()).c_str());
        bad = bad0;
      }
      // (8-lane GPUs: only with ARC_MOE_X8=1, gemm_x8's tiles; their failure keeps DP4a for the tiles alone, moe_x8_ok_)
      const std::string bad_before_moe = bad;
      try {
      for (int q : {100, 101})  // (the tile kernel has no layouts with mins)
        for (int acc : {0, 2}) {
          if ((cl_.sg8 && !moe_x8_env()) || mode != 0 || !xmx_check_moe()) continue;  // (DP4a on 8-lane GPUs: moe_gemm_kernel)
          auto make = [&](int x) { return moe_gemm_kernel(q, x, false, acc != 0); };  // (acc 0: the down's build)
          check(std::to_string(q) + "/moe" + (acc ? "/swiglu" : ""), make, [&](cl_kernel k) {
            int MM = M, NN = N, KK = K, ldc = N, ac = acc, e0 = 0, e1 = 2, um = acc ? 1 : 0, us = acc ? 0 : 1;
            set_args(k, 0, bq, bh, ba, bs, bb, bc, MM, NN, KK, ldc, ac, bt, bts, e0, e1, bm, um, bw, us);
            size_t gws[2] = {(size_t)N, 3}, lws[2] = {16, 1};  // (3 tile groups for 4 tiles: one loops)
            run("xmx_check", k, 2, gws, lws);
          });
          // (ARC_MOE_CG / ARC_MOE_WY shapes: 2 column groups x 2 tiles per work-group, one tile left to loop)
          check(std::to_string(q) + "/moe2x2" + (acc ? "/swiglu" : ""), make, [&](cl_kernel k) {
            int MM = M, NN = N, KK = K, ldc = N, ac = acc, e0 = 0, e1 = 2, um = acc ? 1 : 0, us = acc ? 0 : 1;
            set_args(k, 0, bq, bh, ba, bs, bb, bc, MM, NN, KK, ldc, ac, bt, bts, e0, e1, bm, um, bw, us);
            size_t gws[2] = {(size_t)N, 2}, lws[2] = {32, 2};
            run("xmx_check", k, 2, gws, lws);
          });
        }
      } catch (const std::exception& e) {
        if (!cl_.sg8) throw;  // (16 lanes: as before, the outer handler keeps DP4a for everything)
        bad += std::string(" moe-x8 does not build (") + e.what() + ")";
      }
      // (16 lanes: the native Q8_0 form's tile (QTYPE 8), which ARC_INK_MOE_GEMM gives the per-32 expert types (Q8_0,
      //  Q5_0, IQ4_NL, and NVFP4 with ARC_NVFP4_FOLD=1), checked as 100 / 101 are. A difference or a build failure keeps
      //  DP4a for those tiles alone (moe_q8_xmx_ok_) and XMX for the rest. 2026-12-02, the Researcher: it ran on XMX
      //  unchecked. 8 lanes: the native types never reach XMX (engine_moe.h), nothing to compare)
      if (!cl_.sg8 && mode == 0 && xmx_check_moe()) {
        const std::string bad_before_q8 = bad;
        try {
          for (int acc : {0, 2}) {
            auto make = [&](int x) { return moe_gemm_kernel(GGML_Q8_0, x); };
            check(std::string("8/moe") + (acc ? "/swiglu" : ""), make, [&](cl_kernel k) {
              int MM = M, NN = N, KK = K, ldc = N, ac = acc, e0 = 0, e1 = 2, um = acc ? 1 : 0, us = acc ? 0 : 1;
              set_args(k, 0, bq, bh, ba, bs, bb, bc, MM, NN, KK, ldc, ac, bt, bts, e0, e1, bm, um, bw, us);
              size_t gws[2] = {(size_t)N, 3}, lws[2] = {16, 1};  // (3 tile groups for 4 tiles: one loops)
              run("xmx_check", k, 2, gws, lws);
            });
          }
        } catch (const std::exception& e) {
          bad += std::string(" 8/moe does not build (") + e.what() + ")";
        }
        // (ARC_XMX_Q8_TEST=1: a test of this fallback, as ARC_SELF_CHECK=2 is of the self check's warning: the cases
        //  counted as differing; ARC_XMX_TRY=3's wrong stand-in does not reach the tile kernels)
        if (getenv("ARC_XMX_Q8_TEST") && atoi(getenv("ARC_XMX_Q8_TEST")) == 1) bad += " (a test: ARC_XMX_Q8_TEST=1)";
        moe_q8_xmx_ok_ = bad == bad_before_q8;
        if (moe_q8_xmx_ok_)
          LOG_DBG("inferzero: the native Q8_0 form's MoE tiles on XMX: the same results as DP4a bit for bit\n");
        else
          zlog::eprintf("inferzero: the MoE expert tiles of the native Q8_0 form (ARC_INK_MOE_GEMM's per-32 types) DIFFER "
                        "on XMX from DP4a (%s ): DP4a kept for them, XMX for the rest (please report)\n",
                        bad.substr(bad_before_q8.size()).c_str());
        bad = bad_before_q8;
      }
      // (Inkling 2's up pass: the same tiles with situ after the expert's gate-up scale (-DMOE_SITU), which the cases
      //  above do not build; 2026-12-14. A difference or a build failure keeps DP4a for that pass alone,
      //  moe_situ_xmx_ok_. The layouts as above: 100 / 101, and 8 on 16 lanes)
      if (hp.inkling && mode == 0 && xmx_check_moe() && (!cl_.sg8 || moe_x8_env())) {
        const std::string bad_before_situ = bad;
        try {
          const float esc[2] = {0.75f, 1.5f};
          be = buf(sizeof esc, esc);
          for (int q : {100, 101, (int)GGML_Q8_0}) {
            if (cl_.sg8 && q < 100) continue;
            auto make = [&](int x) { return moe_gemm_kernel(q, x, true); };
            check(std::to_string(q) + "/moe/situ", make, [&](cl_kernel k) {
              int MM = M, NN = N, KK = K, ldc = N, ac = 2, e0 = 0, e1 = 2, um = 1, us = 0;
              set_args(k, 0, bq, bh, ba, bs, bb, bc, MM, NN, KK, ldc, ac, bt, bts, e0, e1, bm, um, bw, us);
              set_last_arg(k, be);
              size_t gws[2] = {(size_t)N, 3}, lws[2] = {16, 1};  // (3 tile groups for 4 tiles: one loops)
              run("xmx_check", k, 2, gws, lws);
            });
          }
        } catch (const std::exception& e) {
          bad += std::string(" moe/situ does not build (") + e.what() + ")";
        }
        // (ARC_XMX_Q8_TEST=2: a test of this fallback, as =1 is of the Q8_0 form's)
        if (getenv("ARC_XMX_Q8_TEST") && atoi(getenv("ARC_XMX_Q8_TEST")) == 2) bad += " (a test: ARC_XMX_Q8_TEST=2)";
        moe_situ_xmx_ok_ = bad == bad_before_situ;
        if (moe_situ_xmx_ok_)
          LOG_INF("inferzero: Inkling's MoE tiles with situ on XMX: the same results as DP4a bit for bit\n");
        else
          zlog::eprintf("inferzero: Inkling's MoE expert tiles with situ DIFFER on XMX from DP4a (%s ): DP4a kept for "
                        "them, XMX for the rest (please report)\n", bad.substr(bad_before_situ.size()).c_str());
        bad = bad_before_situ;
      }
      // (ARC_MOE_LEAN (the B-series by default, moe_lean_env), 16 lanes: the lean tiles, a (-DTILE_RD64) and a + b
      //  (with -DTILE_FSC), for both layouts, the down's and gate / up's builds, and Inkling's situ. A difference or a
      //  build failure keeps today's tile for every expert GEMM and XMX for the rest, moe_lean_ok_. b is exact in
      //  layout 100 while a 16-value sum times its scale stays within 2^24: the check's random values keep 6 standard
      //  deviations below that)
      if (mode == 0) moe_lean_ok_ = moe_lean_situ_ok_ = moe_lean_q8_ok_ = moe_lean_2d_ok_ = false;
      if (moe_lean_env() && !cl_.sg8 && !xmx_emulated() && mode == 0 && xmx_check_moe() && bad == bad_before_moe) {
        const std::string bad_before_lean = bad;
        bool situ_checked = false;
        // (the Q8_0 form (8), Inkling's per-32 experts: form a alone, where its XMX tile passed above and the form is
        //  wanted, moe_lean_q8_wanted)
        const bool q8_checked = moe_q8_xmx_ok_ && moe_lean_q8_wanted();
        // (ARC_MOE_LEAN=2: the down's 2D form, c and c + b, its rows in slot order (use_map 0), where the GPU has 2D
        //  block reads)
        const bool d2_checked = moe_lean_dn2d() && cl_.block2d;  // (or the kind's default, moe_lean_dn2d)
        try {
          for (int q : {100, 101, (int)GGML_Q8_0})
            for (int lean : {1, 3})
              for (int acc : {0, 2}) {
                if (q == (int)GGML_Q8_0 && (lean != 1 || !q8_checked)) continue;
                auto make = [&](int x) { return moe_gemm_kernel(q, x, false, acc != 0, x ? lean : 0); };
                check(std::to_string(q) + "/moe/lean" + std::to_string(lean) + (acc ? "/swiglu" : ""), make,
                      [&](cl_kernel k) {
                        int MM = M, NN = N, KK = K, ldc = N, ac = acc, e0 = 0, e1 = 2, um = acc ? 1 : 0,
                            us = acc ? 0 : 1;
                        set_args(k, 0, bq, bh, ba, bs, bb, bc, MM, NN, KK, ldc, ac, bt, bts, e0, e1, bm, um, bw, us);
                        size_t gws[2] = {(size_t)N, 2}, lws[2] = {32, 2};  // (2 column groups x 2 tiles, one loops)
                        run("xmx_check", k, 2, gws, lws);
                      });
              }
          if (d2_checked)
            for (int q : {100, 101})
              for (int lean : {4, 6}) {
                auto make = [&](int x) { return moe_gemm_kernel(q, x, false, false, x ? lean : 0); };
                check(std::to_string(q) + "/moe/lean" + std::to_string(lean), make, [&](cl_kernel k) {
                  int MM = M, NN = N, KK = K, ldc = N, ac = 0, e0 = 0, e1 = 2, um = 0, us = 1;
                  set_args(k, 0, bq, bh, ba, bs, bb, bc, MM, NN, KK, ldc, ac, bt, bts, e0, e1, bm, um, bw, us);
                  size_t gws[2] = {(size_t)N, 2}, lws[2] = {32, 2};  // (as the down's cases above)
                  run("xmx_check", k, 2, gws, lws);
                });
              }
          // (Inkling's up pass with situ, where its own tiles passed above: the lean form of the same; its own flag,
          //  so a skipped check keeps today's situ tiles)
          situ_checked = hp.inkling && moe_situ_xmx_ok_ && be;
          if (situ_checked)
            for (int q : {100, 101, (int)GGML_Q8_0})
              for (int lean : {1, 3}) {
                if (q == (int)GGML_Q8_0 && (lean != 1 || !q8_checked)) continue;
                auto make = [&](int x) { return moe_gemm_kernel(q, x, true, false, x ? lean : 0); };
                check(std::to_string(q) + "/moe/situ/lean" + std::to_string(lean), make, [&](cl_kernel k) {
                  int MM = M, NN = N, KK = K, ldc = N, ac = 2, e0 = 0, e1 = 2, um = 1, us = 0;
                  set_args(k, 0, bq, bh, ba, bs, bb, bc, MM, NN, KK, ldc, ac, bt, bts, e0, e1, bm, um, bw, us);
                  set_last_arg(k, be);
                  size_t gws[2] = {(size_t)N, 3}, lws[2] = {16, 1};  // (3 tile groups for 4 tiles: one loops)
                  run("xmx_check", k, 2, gws, lws);
                });
              }
        } catch (const std::exception& e) {
          bad += std::string(" moe/lean does not build (") + e.what() + ")";
        }
        moe_lean_ok_ = bad == bad_before_lean;
        moe_lean_situ_ok_ = moe_lean_ok_ && situ_checked;
        moe_lean_q8_ok_ = moe_lean_ok_ && q8_checked;
        moe_lean_2d_ok_ = moe_lean_ok_ && d2_checked;
        if (moe_lean_ok_)
          LOG_INF("inferzero: the lean MoE expert tiles on XMX: the same results as today's bit for bit "
                  "(ARC_MOE_LEAN=0 off)\n");
        // (ARC_MOE_LEAN=2 said where it takes effect or why not: the owners on #121 / #122 asked, 2026-12-18. A 2D form
        //  that fails its check turns every lean tile off, the line below)
        if (moe_lean_ok_ && moe_lean_dn2d())
          zlog::eprintf("inferzero: %s: %s\n", moe_lean_level() == 2 ? "ARC_MOE_LEAN=2" : "the lean tile's 2D down",
                        moe_lean_2d_ok_
                            ? "the down projections' lean tile with 2D block reads (form c, the same results bit for "
                              "bit) in one-pass expert layers"
                            : "this GPU has no 2D block reads: the lean tile without them");
        if (!moe_lean_ok_)
          zlog::eprintf("inferzero: ARC_MOE_LEAN: the lean MoE expert tiles DIFFER on XMX (%s ): today's tiles kept "
                        "(please report)\n", bad.substr(bad_before_lean.size()).c_str());
        bad = bad_before_lean;
      }
      if (cl_.sg8 && moe_x8_env() && mode == 0) {
        moe_x8_ok_ = bad == bad_before_moe;
        zlog::eprintf("inferzero: the MoE expert GEMMs on 8-lane XMX (gemm_x8 tiles, ARC_MOE_X8=1%s): %s\n",
                      moe_dpasw_on() ? ", the split DPAS: ARC_MOE_DPASW=1" : "",
                      moe_x8_ok_ ? "the same results as DP4a bit for bit"
                                 : ("DIFFER from DP4a (" + bad.substr(bad_before_moe.size()) + " ): DP4a kept for them (please report)").c_str());
        bad = bad_before_moe;  // (the dense kernels keep XMX)
      }
      // (ARC_MOE_XW8: moe_xw8's tiles against the DP4a tile kernel, in the shape the engine launches (N 64: two column
      //  groups a sub-group for 101, two column sub-groups a work-group) and with one column sub-group, a tile left to
      //  loop in each; a difference or a build failure keeps them off, moe_xw8_ok_, and XMX for the rest)
      // (mode 2, the experts alone: an 8-lane iGPU whose dense GEMMs stay on DP4a (XMX off there, engine.h), the
      //  Researcher's review of 365ef767: ARC_MOE_XW8=1 alone is enough on a 140T)
      if (cl_.sg8 && moe_xw8_env() && (mode == 0 || mode == 2)) {
        const std::string bad_before_xw8 = bad;
        try {
          for (int q : {100, 101})
            for (int acc : {0, 2})
              for (int one : {0, 1}) {
                int nc = 0, wgx = 0, which = 0;
                if (!moe_xw8_shape(q, N, nc, wgx, 1)) continue;
                if (one) wgx = 1;
                auto make = [&](int x) { which = x; return x ? moe_xw8_kernel(q, nc, wgx) : moe_gemm_kernel(q, 0); };
                check(std::to_string(q) + "/xw8-" + std::to_string(16 * nc) + "x" + std::to_string(wgx) + (acc ? "/swiglu" : ""),
                      make, [&](cl_kernel k) {
                        int MM = M, NN = N, KK = K, ldc = N, ac = acc, e0 = 0, e1 = 2, um = acc ? 1 : 0, us = acc ? 0 : 1;
                        set_args(k, 0, bq, bh, ba, bs, bb, bc, MM, NN, KK, ldc, ac, bt, bts, e0, e1, bm, um, bw, us);
                        size_t gws[2] = {(size_t)N, one ? 2u : 3u}, lws[2] = {16, one ? 2u : 1u};
                        if (which) gws[0] = (size_t)N / (16 * nc) * 8, lws[0] = 8 * (size_t)wgx;
                        run("xmx_check", k, 2, gws, lws);
                      });
              }
        } catch (const std::exception& e) {
          bad += std::string(" moe-xw8 does not build (") + e.what() + ")";
        }
        moe_xw8_ok_ = bad == bad_before_xw8;
        zlog::eprintf("inferzero: the MoE expert GEMMs on 8-lane XMX, wide tiles (moe_xw8, ARC_MOE_XW8=1%s): %s\n",
                      mode == 2 ? "; alone, the dense GEMMs stay on DP4a" : "",
                      moe_xw8_ok_ ? "the same results as DP4a bit for bit"
                                  : ("DIFFER from DP4a (" + bad.substr(bad_before_xw8.size()) + " ): not used (please report)").c_str());
        bad = bad_before_xw8;  // (the dense kernels keep XMX)
      }
      // (the Arc 140T preset, zero/xe2/engine_xe2.h p140_: its own kernels, XMX at 32 tokens, 2 column groups and its
      //  register file (p140_g128), against the DP4a default (16 tokens, 256 registers) bit for bit: the W8 layouts with and without
      //  per-32 activation scales and H8R, stored, in two split-K pieces and with the fused SwiGLU)
      if (mode == 1 && p140_ && bad.empty()) {
        const int wgy = 2;
        for (int q : {101, 100, 103, 102, 111})
          for (int a32 = q >= 110 ? 0 : 1; a32 >= 0; --a32)
            for (int mode2 = 0; mode2 < 3; ++mode2) {  // (store; split-K: a second piece accumulating; the fused SwiGLU)
              const int acc = mode2 == 2 ? 2 : 0, pieces = mode2 == 1 ? 2 : 1;
              std::vector<float> out[2];
              for (int x = 0; x < 2; ++x) {
                const int tmx = x ? 32 : 16, cgx = x ? 2 : 1;
                cl_kernel k = x ? gemm_kernel(q, a32 != 0, 1, 2, 32, p140_g128(q)) : gemm_kernel(q, a32 != 0, 0, 1, 16, 0);
                CL_CHECK(clEnqueueWriteBuffer(cl_.queue, bc, CL_TRUE, 0, c0.size() * 4, c0.data(), 0, nullptr, nullptr));
                size_t gws[2] = {(size_t)N * (M / tmx / wgy), (size_t)wgy}, lws[2] = {16 * (size_t)cgx, (size_t)wgy};
                for (int sp = 0; sp < pieces; ++sp) {
                  int MM = M, NN = N, KK = K, ldc = N, coff = 0, ac = sp == 0 ? acc : 1, rg = 4, s0 = nsb * sp / pieces,
                      s1 = nsb * (sp + 1) / pieces;
                  set_args(k, 0, bq, bh, ba, bs, bb, bc, MM, NN, KK, ldc, coff, ac, rg, s0, s1);
                  run("xmx_check", k, 2, gws, lws);
                }
                out[x].resize(c0.size());
                CL_CHECK(clEnqueueReadBuffer(cl_.queue, bc, CL_TRUE, 0, out[x].size() * 4, out[x].data(), 0, nullptr, nullptr));
              }
              bool sane = false;
              for (size_t i = 0; i < out[0].size(); ++i) {
                if (!std::isfinite(out[0][i])) { sane = false; break; }
                sane = sane || out[0][i] != c0[i];
              }
              if (!sane || memcmp(out[0].data(), out[1].data(), out[0].size() * 4))
                bad += " 140T/" + std::to_string(q) + (a32 ? "/act32" : "") + (mode2 == 1 ? "/split" : mode2 == 2 ? "/swiglu" : "");
            }
      }
      // (a GPU with 8-lane sub-groups, Arrow Lake H, comes here only with ARC_XMX_FORCE=1 (zero/engine.h). The speed
      //  check that stood here timed a 64 x 64 x 1024 GEMM: on a 140T it found XMX 17 % faster while the 27B's real
      //  GEMMs were 1.6x slower, so it was removed, 2026-11-07)
      // iGPUs with XMX (Lunar / Panther Lake): their memory is shared and slower than a discrete card's, so XMX may not
      // pay there either. A GEMM of a model's size (512 tokens x 17408 x 5120, the 27B's gate: 89 MB of weights, past
      // the caches), as the engine launches it (2D loads too where on), after a warm-up, the best of 6 each in two
      // passes; XMX only if 3 % faster.
      // ARC_XMX_FORCE=1: no check; ARC_XMX_SPEED=1: the check also under ARC_XMX_TRY (tests) and on discrete cards
      const bool spd_env = getenv("ARC_XMX_SPEED") && atoi(getenv("ARC_XMX_SPEED")) != 0;
      const bool force = getenv("ARC_XMX_FORCE") && atoi(getenv("ARC_XMX_FORCE")) != 0;
      // (also discrete cards with 8-lane DPAS, the Alchemist A-series: gemm_x8 lost 1.6x on a 140T and is unmeasured there)
      if (mode == 0 && bad.empty() && !force && !p140_ && (spd_env || ((zrt::integrated() || cl_.sg8) && !getenv("ARC_XMX_TRY")))) {
        const int SM = 512, SN = 17408, SK = 5120, sng = SN / 16, snsb = SK / 256;
        std::vector<uint32_t> sw((size_t)sng * snsb * 4 * 16 * 16), sh((size_t)sng * snsb * 10 * 16);
        for (auto& v : sw) v = rnd();
        for (auto& v : sh) {
          const float f = rndf(0.001f, 0.01f);
          memcpy(&v, &f, 4);
        }
        std::vector<int8_t> sa((size_t)SM * SK);
        for (auto& v : sa) v = (int8_t)(rnd() >> 24);
        std::vector<float> ss((size_t)(SK / 32) * SM);
        for (auto& v : ss) v = rndf(0.01f, 0.01f);
        q8 = buf(sw.size() * 4, sw.data()), h8 = buf(sh.size() * 4, sh.data()), a8 = buf(sa.size(), sa.data()),
        s8 = buf(ss.size() * 4, ss.data()), b8 = buf((size_t)(SK / 16) * SM * 2), c8 = buf((size_t)SM * SN * 4);
        // (DP4a as it would run without XMX: the GPU's own defaults, not the discrete cards' switches (xe2_), which
        //  are dropped too if XMX loses: zero/engine.h)
        const int wgy = 8;
        int cgs[2];
        cl_kernel kk[2];
        {
          const bool sv = xe2_, sx = x2d_;
          xe2_ = false, x2d_ = false;
          cgs[0] = tile_cg_for(SN);
          kk[0] = gemm_kernel(101, true, 0, cgs[0]);
          xe2_ = sv, x2d_ = sx;
        }
        cgs[1] = tile_cg_for(SN);
        kk[1] = gemm_kernel(101, true, 1, cgs[1]);
        int MM = SM, NN = SN, KK = SK, ldc = SN, coff = 0, ac = 0, rg = 4, s0 = 0, s1 = snsb;
        float back = 0;
        auto launch = [&](int x) {  // one GEMM, waited for; its time in ms
          size_t gws[2] = {(size_t)SN * (SM / gemm_tm() / wgy), (size_t)wgy};
          size_t lws[2] = {16 * (size_t)cgs[x], (size_t)wgy};
          set_args(kk[x], 0, q8, h8, a8, s8, b8, c8, MM, NN, KK, ldc, coff, ac, rg, s0, s1);
          const auto t0 = std::chrono::steady_clock::now();
          run("xmx_check", kk[x], 2, gws, lws);
          CL_CHECK(clEnqueueReadBuffer(cl_.queue, c8, CL_TRUE, 0, 4, &back, 0, nullptr, nullptr));
          return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        // (a GPU that has not clocked up yet timed both slow, and the choice could fall to DP4a for the process:
        //  a1ex4's 140V, #128, 3 of 89 starts DP4a 16.8-18.8 ms against XMX 17.6-23.7, where a warm GPU times DP4a
        //  11.4-12.3 and XMX 5.4-7.5; that run's prompt -15 %, 2026-12-20. So the kernels first run untimed for
        //  150 ms or more (2 launches each at least), then two passes of 3 rounds each, both kernels in turns; each
        //  kernel's best of the two passes decides, and both passes are logged)
        const auto w0 = std::chrono::steady_clock::now();
        auto warm_ms = [&] {
          return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
        };
        for (int w = 0; w < 2 || warm_ms() < 150.0; ++w)
          for (int x = 0; x < 2; ++x) launch(x);
        double pass[2][2] = {{1e30, 1e30}, {1e30, 1e30}};
        for (int p = 0; p < 2; ++p)
          for (int r = 0; r < 3; ++r)
            for (int x = 0; x < 2; ++x) pass[p][x] = std::min(pass[p][x], launch(x));
        const double best[2] = {std::min(pass[0][0], pass[1][0]), std::min(pass[0][1], pass[1][1])};
        for (cl_mem* m : {&q8, &h8, &a8, &s8, &b8, &c8}) free_buf(*m);
        const bool faster = best[1] < 0.97 * best[0];
        // (which kernel was timed: gemm.cl's / gemm_x8's W8 GEMM; the 140T / Alchemist preset's gemm_xw8 skips this
        //  check, so a model in the preset is not judged by it: issue #71's log, 2026-11-21)
        zlog::eprintf("inferzero: XMX speed check (a 512 x 17408 x 5120 GEMM, %s against DP4a, after a warm-up, the "
                      "best of two passes): DP4a %.1f / %.1f ms, XMX %.1f / %.1f ms: %s\n",
                      cl_.sg8 ? "gemm_x8" : "gemm.cl -DXMX", pass[0][0], pass[1][0], pass[0][1], pass[1][1],
                      faster ? "XMX" : "DP4a");
        if (!faster) {
          xmx_slow_ = true;
          return false;
        }
      }
    } catch (const zrt::GpuWaitError&) {
      throw;  // (a split model's GPU that hangs: not a verdict on XMX, which is kept for the process)
    } catch (const std::exception& e) {
      zlog::eprintf("inferzero: XMX kernels do not build here (%s): DP4a\n", e.what());
      return false;
    }
    if (!bad.empty()) zlog::eprintf("inferzero: %s results differ from DP4a (%s ): %s (please report)\n", mode ? "H8 XMX" : "XMX", bad.c_str(), mode ? "H8 off" : "DP4a");
    return bad.empty();
  }

