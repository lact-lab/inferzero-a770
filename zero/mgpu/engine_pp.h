// One model over several GPUs by layers (--split layer; QUEUE "a layer split beside the tensor split", L1 + L2;
// docs/tiered-placement.md P2). Each GPU is a stage: an Engine over a range of the layers (EngineOptions pp_begin /
// pp_end), with those layers' weights, KV caches and DeltaNet states only; the first stage embeds, the last has the
// norm, the head and the MTP block. A token's rows go through the stages in turn: stage r's rows are copied to stage
// r + 1 (through host memory: the first form, L2's GPU-to-GPU copies later). The stages run the same kernels on the
// same rows in the same order as one GPU does, so the logits are the same bit for bit (ARC_TP_SIM=1: every stage on GPU
// 0, the check).
// Where the stages are: the last one (the head, the logits) on GPU 0, the others on GPUs 1, 2, ... in layer order, so
// the server, which drives one Engine on its threads' default device (GPU 0), drives the last stage (serve()); its
// calls run on the earlier stages first through the mirror (zero/mgpu/tp_mirror.h, pp_mirror_start / finish below).
// --tensor-split a,b,...: GPU g's share of the layers (GPU 0's is the last layers').
// What it is for: a model that a card cannot hold alone without paging, cards of different kinds, and links too slow
// for the tensor split's sums per layer. What it is not: faster for one request than one card that holds the model,
// since a token visits every stage in turn (the tensor split is the fast form on well-linked matching cards).
// MTP placement on pp_last() (GPU 0) and per-stage rollback state are supported; the shared drafting loop
// integration waits on the multi-GPU drafter tidy-up (#161, #185). Not yet (QUEUE): saved prompts and sessions in
// the server, the prompts pipelined over the stages (L3), two requests in flight (L4).
#pragma once
#include <memory>
#include <string>
#include <vector>

class PpEngine {
 public:
  // the GPU of stage r of n: the last stage on GPU 0, the others on 1, 2, ...
  static int gpu_of(int r, int n) { return (r + 1) % n; }
  // auto VRAM shares (in GiB) per GPU via Level Zero Sysman (zesMemoryGetState, cross-process free VRAM) when
  // --tensor-split is omitted and GPUs are opened (not ARC_TP_SIM); returns empty (equal shares fallback) where
  // Sysman is unavailable on any GPU
  static std::vector<double> auto_shares(int n) {
    if (sim() || (int)zrt::devs.size() < n) return {};
    std::vector<double> s(n, 1.0);
    for (int g = 0; g < n; ++g) {
      uint64_t free_b = 0, total_b = 0;
      if (!ze_sysman_mem(zrt::devs[g]->dev, free_b, total_b)) return {};
      s[g] = std::max(0.1, (double)free_b / 1073741824.0);
    }
    return s;
  }
  // pure layer-cut helper over NL layers and n stages; shares by GPU (empty: equal)
  static std::vector<int> cut_layers(int NL, int n, const std::vector<double>& shares) {
    if (n < 2 || n > 64) throw std::runtime_error("--split layer: 2 to 64 GPUs");
    if (NL < n) throw std::runtime_error("--split layer: " + std::to_string(NL) + " layers for " + std::to_string(n) + " GPUs");
    std::vector<double> s = shares;
    if (s.empty()) s.assign(n, 1.0);
    double sum = 0;
    for (double x : s) sum += std::max(0.0, x);
    // (a typo is said, not quietly made equal shares; no share > 0: no cut. The two said apart: 3 shares for 2 GPUs
    //  read "at least one above 0", MaineTim, issue #44)
    if ((int)s.size() != n)
      throw std::runtime_error("--tensor-split: " + std::to_string(s.size()) + " shares for " + std::to_string(n) +
                               " GPUs: give one a GPU");
    if (!(sum > 0)) throw std::runtime_error("--tensor-split: at least one share above 0");
    std::vector<int> c(n + 1, 0);
    double acc = 0;
    for (int r = 0; r < n; ++r) {  // (each stage at least one layer)
      acc += std::max(0.0, s[gpu_of(r, n)]);
      c[r + 1] = r + 1 == n ? NL : std::clamp((int)(NL * acc / sum + 0.5), c[r] + 1, NL - (n - 1 - r));
    }
    return c;
  }
  // the layers' cut over n stages: stage r has the layers [cut[r], cut[r + 1]); shares by GPU (empty: auto VRAM shares)
  static std::vector<int> cut(const std::string& path, int n, const std::vector<double>& shares) {
    if (n < 2 || n > 64) throw std::runtime_error("--split layer: 2 to 64 GPUs");
    int NL = 0;
    {
      GgufFile g(path);
      const std::string a = g.get_str("general.architecture");
      NL = (int)g.get_int(a + ".block_count", 0) - (int)g.get_int(a + ".nextn_predict_layers", 0);  // (not the MTP layer)
    }
    return cut_layers(NL, n, shares.empty() ? auto_shares(n) : shares);
  }
  // a stage's options: its layers, the MTP block only on the last, the NPU off (its table is by the global layer
  // number, sized by layers_: a stage not from layer 0 would read past it)
  static EngineOptions stage_options(const EngineOptions& o, const std::vector<int>& c, int r, bool mtp_on = true) {
    EngineOptions so = o;
    so.pp_begin = c[r];
    so.pp_end = c[r + 1];
    so.pp_size = (int)c.size() - 1;
    // (every stage keeps so.mtp when mtp_on: its recurrent layers and non-PLE QSA stages hold verification rollback
    //  state for rejected drafts. The MTP block, external head and reduced draft head load on pp_last() only)
    so.mtp = o.mtp && mtp_on;
    if (r + 1 < so.pp_size) {
      so.mtp_block = false;
      so.mtp_model.clear();
      so.mtp_vocab = 0;
    }
    so.dflash.clear();
    if (!o.dflash.empty()) {
      static std::once_flag said;
      std::call_once(said, [] {
        zlog::eprintf("inferzero: DFlash2 is not used on a split model yet: the MTP block (a layer split) or plain "
                      "decoding\n");
      });
    }
    so.npu = 0;
    // (the image encoder and speech to text run on GPU 0, the last stage's: --ctx auto's probes count them there only)
    if (r + 2 < (int)c.size()) so.stream_reserve = 0;
    return so;
  }
  static bool sim() { return getenv("ARC_TP_SIM") && atoi(getenv("ARC_TP_SIM")) != 0; }
  // ARC_PP_ASYM=1 (opt-in): keep slow-link GPUs 100% expert-resident when a MoE overflows total VRAM,
  // concentrating overflow layers and automatic RAM tier onto fast-link GPUs.
  static bool asym_on() {
    static const bool on = getenv("ARC_PP_ASYM") && atoi(getenv("ARC_PP_ASYM")) != 0;
    return on;
  }
  // Asymmetric layer cut: keep slow-link stages (link < 50% of fastest) within vram_cap when total_exp > total_cap.
  static std::vector<int> asym_cut_layers(const std::vector<uint64_t>& layer_exp, int n,
                                          const std::vector<double>& vram_cap,
                                          const std::vector<double>& link_gbps) {
    const int NL = (int)layer_exp.size();
    if (n < 2 || NL < n || (int)vram_cap.size() != n || (int)link_gbps.size() != n) return {};
    uint64_t total_exp = 0;
    for (uint64_t b : layer_exp) total_exp += b;
    double total_cap = 0.0, best_bw = 0.0;
    for (int g = 0; g < n; ++g) {
      total_cap += std::max(0.0, vram_cap[(size_t)g]);
      best_bw = std::max(best_bw, link_gbps[(size_t)g]);
    }
    if (total_exp == 0 || (double)total_exp <= total_cap || !(best_bw > 0.0)) return {};
    std::vector<bool> is_slow(n, false);
    int slow_cnt = 0, fast_cnt = 0;
    for (int g = 0; g < n; ++g) {
      is_slow[(size_t)g] = link_gbps[(size_t)g] > 0.0 && link_gbps[(size_t)g] < best_bw * 0.5;
      if (is_slow[(size_t)g]) ++slow_cnt;
      else ++fast_cnt;
    }
    if (slow_cnt == 0 || fast_cnt == 0) return {};
    std::vector<int> cnt(n, 1);
    int rem = NL - n;
    int cur = 0;
    for (int r = 0; r < n; ++r) {
      const int g = gpu_of(r, n);
      if (is_slow[(size_t)g]) {
        uint64_t sum = (cur < NL) ? layer_exp[(size_t)cur] : 0;
        while (rem > 0 && cur + cnt[(size_t)r] < NL &&
               (double)(sum + layer_exp[(size_t)(cur + cnt[(size_t)r])]) <= vram_cap[(size_t)g]) {
          sum += layer_exp[(size_t)(cur + cnt[(size_t)r])];
          ++cnt[(size_t)r];
          --rem;
        }
      }
      cur += cnt[(size_t)r];
    }
    if (rem > 0) {
      double fast_cap = 0.0;
      int last_fast = -1;
      for (int r = 0; r < n; ++r) {
        const int g = gpu_of(r, n);
        if (!is_slow[(size_t)g]) {
          fast_cap += std::max(1.0, vram_cap[(size_t)g]);
          last_fast = r;
        }
      }
      int left = rem;
      for (int r = 0; r < n; ++r) {
        const int g = gpu_of(r, n);
        if (is_slow[(size_t)g]) continue;
        const int add = (r == last_fast) ? left
                                         : std::min(left, (int)(rem * std::max(1.0, vram_cap[(size_t)g]) / fast_cap));
        cnt[(size_t)r] += add;
        left -= add;
      }
    }
    std::vector<int> c(n + 1, 0);
    for (int r = 0; r < n; ++r) c[(size_t)(r + 1)] = c[(size_t)r] + cnt[(size_t)r];
    return c;
  }
  // Normalized overflow expert bytes per stage for automatic RAM tier allocation.
  static std::vector<double> asym_ram_shares(const std::vector<uint64_t>& layer_exp, const std::vector<int>& c,
                                             int n, const std::vector<double>& vram_cap) {
    if ((int)c.size() != n + 1 || (int)vram_cap.size() != n) return {};
    std::vector<double> ov(n, 0.0);
    double sum = 0.0;
    for (int r = 0; r < n; ++r) {
      uint64_t st_exp = 0;
      for (int l = c[(size_t)r]; l < c[(size_t)(r + 1)] && l < (int)layer_exp.size(); ++l)
        st_exp += layer_exp[(size_t)l];
      ov[(size_t)r] = std::max(0.0, (double)st_exp - std::max(0.0, vram_cap[(size_t)gpu_of(r, n)]));
      sum += ov[(size_t)r];
    }
    if (!(sum > 0.0)) return {};
    for (double& x : ov) x /= sum;
    return ov;
  }
  static void inspect_moe_layers(const std::string& path, int& nl, std::vector<uint64_t>& layer_exp,
                                 uint64_t& total_other) {
    GgufFile f(path);
    const std::string a = f.get_str("general.architecture");
    nl = (int)f.get_int(a + ".block_count", 0) - (int)f.get_int(a + ".nextn_predict_layers", 0);
    layer_exp.assign(std::max(0, nl), 0);
    total_other = 0;
    for (const auto& t : f.tensors) {
      if (t.name == "per_layer_token_embd.weight" || t.name == "token_embd.weight") continue;
      if (t.name.compare(0, 4, "blk.") == 0) {
        const int l = atoi(t.name.c_str() + 4);
        if (l >= nl) continue;
        if (l >= 0 && t.name.find("_exps.weight") != std::string::npos) {
          layer_exp[(size_t)l] += t.nbytes;
          continue;
        }
      }
      total_other += t.nbytes;
    }
  }
  // the GPUs opened (the runtime started first): before stage engines or their memory probes
  static void open(int n) {
    ClRt rt;
    if (!rt.init()) throw std::runtime_error("cannot start Level Zero");
    std::string err;
    if (ClRt::open_devices(n, sim(), err, true) != n) throw std::runtime_error("--gpus " + std::to_string(n) + ": " + err);
  }

  // host_gb: stage r's weights in host memory (EngineOptions::host_weights_gb; the server's --ctx auto probes; empty or
  // < 0: the options')
  PpEngine(const std::string& path, EngineOptions o, int n, const std::vector<double>& shares = {},
           const std::vector<double>& host_gb = {}) {
    n_ = n;
    open(n);
    const std::vector<double> auto_s = shares.empty() && !sim() ? auto_shares(n) : std::vector<double>{};
    const bool is_auto = !auto_s.empty();
    std::vector<int> c;
    std::vector<uint64_t> asym_lexp;
    std::vector<double> asym_vcap;
    bool used_asym = false;
    if (asym_on() && shares.empty() && !sim() && !ClRt::gpu_link_gbps().empty()) {
      const double GiB = 1073741824.0;
      int nl_m = 0;
      uint64_t total_other = 0;
      inspect_moe_layers(path, nl_m, asym_lexp, total_other);
      asym_vcap.assign(n, 0.0);
      static const double env_xc_gb = getenv("ARC_XCACHE_GB") ? atof(getenv("ARC_XCACHE_GB")) : 0.0;
      const double fixed_xc = o.expert_cache_gb > 0 ? o.expert_cache_gb : (env_xc_gb > 0.0 ? env_xc_gb : 0.0);
      for (int g = 0; g < n; ++g) {
        if (fixed_xc > 0.0) {
          asym_vcap[(size_t)g] = fixed_xc * GiB;
        } else if (is_auto) {
          asym_vcap[(size_t)g] = std::max(0.0, (auto_s[(size_t)g] - 0.5) * GiB - (double)total_other / n - 2.5 * GiB);
        }
      }
      c = asym_cut_layers(asym_lexp, n, asym_vcap, ClRt::gpu_link_gbps());
      used_asym = !c.empty();
    }
    if (!used_asym) c = cut(path, n, is_auto ? auto_s : shares);
    zlog::eprintf("inferzero: %d GPUs by layers%s:", n, sim() ? " (ARC_TP_SIM: all on GPU 0)" : "");
    for (int r = 0; r < n; ++r) zlog::eprintf(" GPU %d layers %d-%d", gpu_of(r, n), c[r], c[r + 1] - 1);
    if (used_asym) {
      zlog::eprintf(" (ARC_PP_ASYM=1: link-aware");
      for (int g = 0; g < n; ++g) zlog::eprintf("%s%.1f", g ? "/" : " ", ClRt::gpu_link_gbps()[(size_t)g]);
      zlog::eprintf(" GB/s)");
    } else if (is_auto) {
      zlog::eprintf(" (auto VRAM");
      for (int g = 0; g < n; ++g) zlog::eprintf("%s%.1f", g ? "/" : " ", auto_s[g]);
      zlog::eprintf(" GiB)");
    }
    zlog::eprintf("\n");
    zrt::Dev* const saved = zrt::cur;
    struct Back { zrt::Dev* s; ~Back() { zrt::cur = s; } } back{saved};
    // (a MoE model's RAM tier, one budget for all the stages, measured once before any of them pins memory: the free
    //  RAM beyond 16 GiB halved, as a tensor split's, at most 32 GiB a stage and 128 GiB in all, shared by each stage's
    //  share of the layers. Each stage took the one-GPU rule before, the free RAM less 16 GiB, and the stages are
    //  built one after another, so the first could pin nearly all of it (QUEUE row: a layer split's memory plan, B.2).
    //  ARC_XRAM_GB or --expert-ram still give each stage that much; a dense model has no tier)
    std::vector<double> ram_gb(n, -1.0);
    if (o.expert_ram_gb < 0 && !getenv("ARC_XRAM_GB") && !zrt::integrated()) {
      const double GiB = 1073741824.0, keep = 16 * GiB, avail = (double)plat::ram_available();
      double total = avail > keep ? std::min((avail - keep) / 2, 128 * GiB) : 0.0;
      // (Windows: what it lets the GPUs map of RAM (the non-local budget, less what is in use and 4 GiB), measured once
      //  here for all the stages, not by each against the whole: together they could pass it; the audit of 2026-11-23)
      // (and divided by the GPUs, since 2026-11-26: the stages' engines pin their tiers in the one context of the
      //  driver, which every GPU counts against the budget in full, as a tensor split's shards do (manoreken2's PR #100:
      //  the failures at 205.45 GiB mapped against an ~818 GiB budget over 4 GPUs, engine_stream.h). In return no fixed
      //  128 / 32 GiB caps there: the stages share budget / n less what is mapped and 8 GiB (the use off after the
      //  division, as engine_stream.h's; the Researcher's review of 77d6ab8) by their layers, each at most its experts.
      //  Linux, no budget known: as before)
      uint64_t nb = 0, nu = 0;
      bool win = false;
      if (zrt::video_budget(nb, nu, true)) {
        const double top = (double)nb / n, used = (double)nu + (double)(8ull << 30), room = top > used ? top - used : 0.0;
        total = std::min(avail > keep ? (avail - keep) / 2 : 0.0, room);
        win = true;
      }
      const int nl = std::max(1, c[n] - c[0]);
      const std::vector<double> rsh = used_asym ? asym_ram_shares(asym_lexp, c, n, asym_vcap) : std::vector<double>{};
      for (int r = 0; r < n; ++r) {
        const double share = !rsh.empty() ? rsh[(size_t)r] : (double)(c[r + 1] - c[r]) / nl;
        const double part = total * share;
        ram_gb[r] = (win ? part : std::min(32 * GiB, part)) / GiB;
      }
    }
    // (each stage's fit, said before any of them loads: a dry probe per stage on its own GPU, with the exact plan the
    //  load gives it (its host weights, the RAM tier), so a GPU that cannot hold its layers is refused here with ways
    //  out, not paged into a TDR at the first prompt (issue #163). With --mtp, probe with MTP first: if MTP or its
    //  per-stage rollback state pushes a GPU over its share while plain fits, warn and fall back to plain decoding)
    const double GiB = 1073741824.0;
    auto make_probe_opts = [&](int r, bool mtp_on) {
      EngineOptions dp = stage_options(o, c, r, mtp_on);
      if (r < (int)host_gb.size() && host_gb[r] >= 0 && dp.host_weights_gb < 0) dp.host_weights_gb = host_gb[r];
      if (ram_gb[r] >= 0) dp.expert_ram_gb = ram_gb[r], dp.expert_ram_auto = true;
      dp.dry = true;
      return dp;
    };
    auto stage_fits = [&](const Engine& probe) {
      if (!sim()) return probe.fits_share();
      const double slack = probe.host_weight_bytes() > 0 ? 0.0 : (double)Engine::driver_slack();
      return (double)probe.gpu_bytes <= (double)probe.device_mem() / n - slack;
    };
    auto throw_unfit = [&](int r, const Engine& probe) {
      const int fit = probe.max_fitting_ctx();
      std::string host;
      if (probe.host_weight_bytes() > 0)
        host = " plus " + std::to_string(probe.host_weight_bytes() >> 20) + " MiB of weights in host memory";
      char b[512];
      snprintf(b, sizeof b, "does not fit on GPU %d (stage %d, layers %d-%d): %.2f GiB for a context of %d%s, "
                            "over the %.2f GiB share less %.1f for the driver; %s--tensor-split moves the cut, "
                            "or fewer GPUs (--gpus 1)",
               gpu_of(r, n), r, c[r], c[r + 1] - 1, probe.gpu_bytes / GiB, probe.ctx, host.c_str(),
               probe.device_mem() / GiB, Engine::driver_slack() / GiB,
               (fit > 0 ? "--ctx " + std::to_string(fit) + " fits; " : "no context fits; ").c_str());
      throw std::runtime_error(b);
    };
    bool mtp_want = o.mtp;
    bool mtp_probed = false;
    if (!o.dry && o.mtp) {
      struct ProbeInfo {
        bool fits = true, placed = false;
        size_t gpu = 0, rb = 0, mem = 0;
        double mtp = 0, kv = 0, slack = 0;
      };
      std::vector<ProbeInfo> info(n);
      int fail_r = -1;
      for (int r = 0; r < n; ++r) {
        zrt::cur = zrt::devs[gpu_of(r, n)];
        Engine probe(path, make_probe_opts(r, true));
        ProbeInfo& pi = info[r];
        pi.fits = stage_fits(probe);
        pi.placed = probe.mtp_placed();
        pi.gpu = probe.gpu_bytes;
        pi.rb = probe.mtp_rollback_bytes();
        pi.mem = probe.device_mem();
        pi.slack = probe.host_weight_bytes() > 0 ? 0 : Engine::driver_slack();
        pi.mtp = probe.mem_parts(probe.ctx).mtp;
        pi.kv = (double)probe.mtp_kv_bytes(probe.ctx);
        if (!pi.fits && fail_r < 0) fail_r = r;
      }
      if (!info.back().placed) {
        mtp_want = false;
        if (!o.copy_draft)
          LOG_WRN("--mtp with --gpus %d --split layer: no MTP block found (or not supported for this model): "
                  "plain decoding\n", n);
      } else if (fail_r >= 0) {
        zrt::cur = zrt::devs[gpu_of(fail_r, n)];
        Engine plain(path, make_probe_opts(fail_r, false));
        if (stage_fits(plain) || (!sim() && !is_auto && plain.max_fitting_ctx() > 0)) {
          const double lim = ((double)info[fail_r].mem / (sim() ? n : 1) - (double)info[fail_r].slack) / GiB;
          LOG_WRN("--mtp with --gpus %d --split layer: MTP does not fit on GPU %d (stage %d, layers %d-%d: %.2f GiB "
                  "with MTP vs %.2f GiB plain, limit %.2f GiB): MTP is off for this run\n",
                  n, gpu_of(fail_r, n), fail_r, c[fail_r], c[fail_r + 1] - 1, info[fail_r].gpu / GiB,
                  plain.gpu_bytes / GiB, lim);
          mtp_want = false;
        } else if (!sim() && (is_auto || plain.max_fitting_ctx() == 0)) {
          throw_unfit(fail_r, plain);
        }
      } else {
        mtp_probed = true;
      }
      static const bool trace = getenv("ARC_MTP_TRACE") && atoi(getenv("ARC_MTP_TRACE")) != 0;
      if (trace) {
        for (int r = 0; r < n; ++r) {
          const ProbeInfo& pi = info[r];
          if (r + 1 < n) {
            zlog::eprintf("MTP_PLACEMENT stage=%d gpu=%d bytes=0 rollback=%zu fit=%d "
                          "(not loaded here: the MTP layer is on GPU 0)\n",
                          r, gpu_of(r, n), pi.rb, pi.fits ? 1 : 0);
          } else {
            const double mtp_blk = std::max(0.0, pi.mtp - (double)pi.rb);
            const double mtp_b = pi.mtp + pi.kv;
            const double base = (double)pi.gpu - mtp_b;
            const double left = std::max(0.0, (double)pi.mem / (sim() ? n : 1) - (double)pi.slack - base);
            zlog::eprintf("MTP_PLACEMENT stage=%d gpu=0 bytes=%.0f (mtp=%.0f, kv=%.0f, rollback=%zu) left=%.0f "
                          "fit=%d\n",
                          r, mtp_b, mtp_blk, pi.kv, pi.rb, left, pi.fits ? 1 : 0);
          }
        }
      }
    }
    if (!o.dry && !sim() && !mtp_probed) {
      for (int r = 0; r < n; ++r) {
        zrt::cur = zrt::devs[gpu_of(r, n)];
        Engine probe(path, make_probe_opts(r, mtp_want));
        if (!probe.fits_share() && (is_auto || probe.max_fitting_ctx() == 0)) throw_unfit(r, probe);
      }
    }
    try {
      for (int r = 0; r < n; ++r) {
        zrt::cur = zrt::devs[gpu_of(r, n)];
        EngineOptions so = stage_options(o, c, r, mtp_want);
        if (r < (int)host_gb.size() && host_gb[r] >= 0 && so.host_weights_gb < 0) so.host_weights_gb = host_gb[r];
        if (ram_gb[r] >= 0) so.expert_ram_gb = ram_gb[r], so.expert_ram_auto = true;  // (0: no tier; automatic, not hand-set)
        stages_.push_back(std::make_unique<Engine>(path, so));
      }
    } catch (...) {
      // (a stage that failed to load: the ones built freed each on its own GPU, as ~PpEngine does, before Back puts
      //  GPU 0 back. Freed after it, through GPU 0's context, a GPU of another driver's memory; audit 2026-11-23 M6)
      for (int r = (int)stages_.size() - 1; r >= 0; --r) {
        zrt::cur = zrt::devs[gpu_of(r, n)];
        stages_[r].reset();
      }
      stages_.clear();
      throw;
    }
    rows_.resize(n);
    mtp_on_ = stages_.back()->mtp_placed();
    if (!o.dry && o.mtp) {
      zlog::eprintf("inferzero: MTP drafting on the split: %s\n",
                    mtp_on_ ? "on (the MTP layer is on GPU 0)" : "off (plain decoding)");
      if (mtp_on_) {
        zlog::eprintf("inferzero: MTP rollback state by stage:");
        for (int r = 0; r < n; ++r)
          zlog::eprintf("%s GPU %d (stage %d) %.1f MiB", r ? "," : "", gpu_of(r, n), r,
                        stages_[r]->mtp_rollback_bytes() / 1048576.0);
        zlog::eprintf("\n");
      }
    }
  }
  ~PpEngine() {  // (each stage freed on its own GPU)
    zrt::Dev* const saved = zrt::cur;
    for (int r = stages() - 1; r >= 0; --r) {
      zrt::cur = zrt::devs[gpu_of(r, stages())];
      stages_[r].reset();
    }
    zrt::cur = saved;
  }
  int stages() const { return (int)stages_.size(); }
  Engine& stage(int r) { return *stages_[r]; }
  Engine& last() { return *stages_.back(); }
  // the tokens through every stage; the last stage's logits (as Engine::forward). runz's path; the server's goes
  // through the mirror
  const std::vector<float>& forward(const int* tokens, int n) {
    // (the last stage's mirror, when serve() gave it one: this loop runs every stage itself, so the last stage's
    //  call must not run the earlier ones a second time)
    PpEngine* const front = stages_.back()->pp_front_;
    stages_.back()->pp_front_ = nullptr;
    struct FrontBack { Engine& e; PpEngine* f; ~FrontBack() { e.pp_front_ = f; } } front_back{*stages_.back(), front};
    zrt::Dev* const saved = zrt::cur;
    struct Back { zrt::Dev* s; ~Back() { zrt::cur = s; } } back{saved};
    const int S = stages();
    // (a stage that throws, a context overflow or a GPU fault, leaves the earlier stages a call ahead: all of them
    //  are reset, so the next call does not mix positions)
    try {
      for (int r = 0; r < S; ++r) {
        zrt::cur = zrt::devs[gpu_of(r, S)];
        Engine& e = *stages_[r];
        e.pp_in_ = r ? rows_[r - 1].data() : nullptr;
        e.pp_out_ = r + 1 < S ? &rows_[r] : nullptr;
        const std::vector<float>& l = e.forward(tokens, n);
        if (r + 1 == S) return l;
      }
    } catch (...) {
      try { reset(); } catch (const std::exception& ex_) { LOG_WRN("inferzero: resetting the layer split after a failed pass failed: %s\n", ex_.what()); } catch (...) { LOG_WRN("inferzero: resetting the layer split after a failed pass failed\n"); }
      throw;
    }
    static const std::vector<float> none;
    return none;
  }
  void reset() {
    // (as forward above: with the last stage driven through the mirror, this loop must not be mirrored a second time)
    PpEngine* const front = stages_.back()->pp_front_;
    stages_.back()->pp_front_ = nullptr;
    struct FrontBack { Engine& e; PpEngine* f; ~FrontBack() { e.pp_front_ = f; } } front_back{*stages_.back(), front};
    zrt::Dev* const saved = zrt::cur;
    for (int r = 0; r < stages(); ++r) {
      zrt::cur = zrt::devs[gpu_of(r, stages())];
      stages_[r]->reset();
    }
    zrt::cur = saved;
  }
  size_t gpu_bytes(int r) const { return stages_[r]->gpu_bytes; }
  // A stage whose GPU cannot hold its layers (Engine::fits_share, as one GPU's and a tensor split's shards are
  // checked): one line each, empty when every stage fits. Each stage on its own GPU: its device_mem is that GPU's
  // (under the auto VRAM shares its free VRAM, not the card's whole memory)
  std::vector<std::string> fit_warnings() {
    std::vector<std::string> out;
    struct Back {  // (device_mem reads the thread's GPU: restored even if a string throws)
      zrt::Dev* s;
      ~Back() { zrt::cur = s; }
    } back{zrt::cur};
    const double GiB = 1073741824.0;
    for (int r = 0; r < n_; ++r) {
      zrt::cur = zrt::devs[gpu_of(r, n_)];
      const Engine& e = *stages_[r];
      if (e.fits_share()) continue;
      const int fit = e.max_fitting_ctx();
      char b[512];
      snprintf(b, sizeof b, "does not fit on GPU %d (stage %d, layers %d-%d): %.2f GiB of its %.2f GiB share less "
                            "%.1f for the driver for a context of %d; expect paging there and far lower speeds (%s)",
               gpu_of(r, n_), r, e.pp_lo(), e.pp_hi() - 1, e.gpu_bytes / GiB, (double)e.device_mem() / GiB,
               Engine::driver_slack() / GiB, e.ctx,
               (fit > 0 ? "this GPU fits --ctx " + std::to_string(fit) : "no context fits this GPU").c_str());
      out.push_back(b);
    }
    return out;
  }
  // serverz --split layer: the last stage becomes the server's engine (on GPU 0), its state-changing calls run on
  // the earlier stages first (zero/mgpu/tp_mirror.h); call before the first request
  void serve() { stages_.back()->pp_front_ = this; }
  // a stage that failed after an earlier one had run the call: the stages are out of step until the model is
  // loaded again (/health says so, as a broken tensor split)
  bool broken() const { return broken_; }
  bool mtp_drafting() const { return mtp_on_; }

 private:
  friend void pp_mirror_start(Engine& last, const std::function<void(Engine&)>& f);
  friend void pp_mirror_finish(Engine& last, bool threw);
  int n_ = 1;  // (the split's stage count as given: fit_warnings reads it)
  std::vector<std::unique_ptr<Engine>> stages_;
  std::vector<std::vector<float>> rows_;  // (stage r's output rows, the next stage's input)
  bool broken_ = false;
  bool mtp_on_ = false;
  std::function<bool()> cancel_saved_;  // (the last stage's cancel, off during a mirrored call)
};

// The mirror's layer-split half (TpMirror::start / finish, zero/mgpu/engine_tp.h): the call on stages 0 .. S-2 in
// turn on this thread, each on its GPU with the rows of the one before, then the last stage's own call reads the
// rows of the stage before it. A cancel stops between the server's calls only (a call is at most a chunk of the
// prompt): one stopped inside a call would leave the earlier stages ahead. A stage failing before any other ran the
// call leaves all in step (a context overflow, a bad slot: the first stage says it); after one did, the split is
// broken until it is loaded again.
inline void pp_mirror_start(Engine& last, const std::function<void(Engine&)>& f) {
  PpEngine& p = *last.pp_front_;
  if (p.broken_) throw std::runtime_error("a GPU's stage failed earlier: restart (or load the model again)");
  const int S = p.stages();
  zrt::Dev* const saved = zrt::cur;
  struct Back { zrt::Dev* s; ~Back() { zrt::cur = s; } } back{saved};
  for (int r = 0; r + 1 < S; ++r) {
    zrt::cur = zrt::devs[PpEngine::gpu_of(r, S)];
    Engine& s = *p.stages_[r];
    s.rope_shift = last.rope_shift;  // (the fields the server sets on its engine before a call)
    s.prompt_more = last.prompt_more;
    s.profile = last.profile;
    s.cancel = nullptr;
    s.pp_in_ = r ? p.rows_[r - 1].data() : nullptr;
    s.pp_out_ = &p.rows_[r];
    try {
      f(s);
    } catch (const std::exception& e) {
      if (r > 0) {
        p.broken_ = true;
        zlog::eprintf("multi-GPU: GPU %d (layers from %d): %s\n", PpEngine::gpu_of(r, S), s.opt.pp_begin, e.what());
      }
      throw;
    } catch (...) {
      if (r > 0) p.broken_ = true;
      throw;
    }
  }
  last.pp_in_ = p.rows_[S - 2].data();
  last.pp_out_ = nullptr;
  p.cancel_saved_ = std::move(last.cancel);
  last.cancel = nullptr;
}
inline void pp_mirror_finish(Engine& last, bool threw) {
  PpEngine& p = *last.pp_front_;
  last.cancel = std::move(p.cancel_saved_);
  p.cancel_saved_ = nullptr;
  if (threw) {
    p.broken_ = true;  // (the earlier stages ran the whole call)
    zlog::eprintf("multi-GPU: the last stage (GPU 0) failed after the others ran the call: restart the server\n");
  }
}
