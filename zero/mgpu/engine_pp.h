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
// MTP drafting (#161): the MTP block sits on pp_last() (GPU 0), which drafts alone; verify() and verify_done()
// mirror across every stage so each stage rolls back its own recurrent / QSA / PLE state. Not yet (QUEUE): saved
// prompts and sessions in the server, the prompts pipelined over the stages (L3), two requests in flight (L4).
// Inkling 2 (2026-12-18): a token visits its loop core's layers (6-17 of Inkling 2 Mini) three times, so its visits
// run in segments, each on the GPU that holds its layers (sched_): a stage may run several segments of one call, and
// between two segments goes the state the next visits read (Engine::ink_pp_width a token). Cuts at the core's ends
// (6 / 18) keep one hand-off a cut; the automatic shares move a cut inside the core to the nearer end, and a cut left
// inside it (given shares, or 4 GPUs) says the hand-offs it costs.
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
  // a model's loop core: the layers [start, end) a token visits `passes` times (Inkling 2's inkling2_loop); none:
  // start = end
  struct Loop {
    int start = 0, end = 0, passes = 1;
  };
  static Loop loop_of(GgufFile& g) {
    const std::string a = g.get_str("general.architecture");
    Loop l;
    if (a != "inkling2_loop") return l;
    l.start = (int)g.get_int(a + ".loop.start", 0), l.end = (int)g.get_int(a + ".loop.end", 0);
    l.passes = (int)g.get_int(a + ".loop.count", 1);
    if (l.start >= l.end || l.passes < 2) l = Loop{};
    return l;
  }
  // a cut inside the loop core moved to its nearer end (the later one on a tie: the last stage, GPU 0, keeps the
  // fewer layers beside the head) where that leaves each stage a layer; pure, as cut_layers
  static void cut_at_core_ends(std::vector<int>& c, const Loop& l) {
    for (size_t i = 1; i + 1 < c.size(); ++i) {
      if (c[i] <= l.start || c[i] >= l.end) continue;
      const bool later = l.end - c[i] <= c[i] - l.start;
      for (int x : {later ? l.end : l.start, later ? l.start : l.end})
        if (x > c[i - 1] && x < c[i + 1]) {
          c[i] = x;
          break;
        }
    }
  }
  // the layers' cut over n stages: stage r has the layers [cut[r], cut[r + 1]); shares by GPU (empty: auto VRAM
  // shares); core_ends: a loop core's cuts moved to its ends (the automatic shares: no shares given)
  static std::vector<int> cut(const std::string& path, int n, const std::vector<double>& shares, bool core_ends) {
    if (n < 2 || n > 64) throw std::runtime_error("--split layer: 2 to 64 GPUs");
    int NL = 0;
    Loop l;
    {
      GgufFile g(path);
      const std::string a = g.get_str("general.architecture");
      NL = (int)g.get_int(a + ".block_count", 0) - (int)g.get_int(a + ".nextn_predict_layers", 0);  // (not the MTP layer)
      l = loop_of(g);
    }
    std::vector<int> c = cut_layers(NL, n, shares.empty() ? auto_shares(n) : shares);
    if (core_ends && l.start < l.end) cut_at_core_ends(c, l);
    return c;
  }
  static std::vector<int> cut(const std::string& path, int n, const std::vector<double>& shares) {
    return cut(path, n, shares, shares.empty());
  }
  // a call's visits on one stage: the segment [lo, hi) of the token's visits (hi INT_MAX: to the end); every model
  // but Inkling 2: one a stage, all of its layers
  struct Seg {
    int r = 0, lo = 0, hi = INT_MAX;
    bool first = true, final = true;  // (the stage's first / last segment of a call)
  };
  // the segments of a call in order, the cut c over the layers and the loop core l
  static std::vector<Seg> schedule(const std::vector<int>& c, const Loop& l) {
    const int S = (int)c.size() - 1;
    std::vector<Seg> v;
    if (l.start >= l.end) {
      for (int r = 0; r < S; ++r) v.push_back({r, 0, INT_MAX, true, true});
      return v;
    }
    const std::vector<int> order = Engine::ink_visits(c.back(), l.start, l.end, l.passes);
    auto owner = [&](int il) {
      int r = 0;
      while (r + 1 < S && il >= c[r + 1]) ++r;
      return r;
    };
    for (int u = 0; u < (int)order.size(); ++u) {
      const int r = owner(order[u]);
      if (v.empty() || v.back().r != r) {
        if (!v.empty()) v.back().hi = u;
        v.push_back({r, u, INT_MAX, true, true});
      }
    }
    for (size_t k = 0; k < v.size(); ++k)
      for (size_t j = 0; j < v.size(); ++j)
        if (v[j].r == v[k].r) {
          if (j < k) v[k].first = false;
          if (j > k) v[k].final = false;
        }
    return v;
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
  // (ARC_PP_XRAM=1, issue #219 Part A, read once: every stage's GPU a context of its own, so Windows counts the RAM
  //  its experts pin once, not once a GPU of the one shared context; opt-in, off by default)
  static bool xram_iso_on() {
    static const bool on = getenv("ARC_PP_XRAM") && atoi(getenv("ARC_PP_XRAM")) != 0;
    return on;
  }
  // the GPUs opened (the runtime started first): before stage engines or their memory probes
  static void open(int n) {
    ClRt rt;
    if (!rt.init()) throw std::runtime_error("cannot start Level Zero");
    std::string err;
    if (ClRt::open_devices(n, sim(), err, true) != n) throw std::runtime_error("--gpus " + std::to_string(n) + ": " + err);
    if (!sim() && !zrt::integrated() && xram_iso_on()) ClRt::isolate_devices(n);
  }

  // host_gb: stage r's weights in host memory (EngineOptions::host_weights_gb; the server's --ctx auto probes; empty or
  // < 0: the options')
  PpEngine(const std::string& path, EngineOptions o, int n, const std::vector<double>& shares = {},
           const std::vector<double>& host_gb = {}) {
    n_ = n;
    open(n);
    const std::vector<double> auto_s = shares.empty() && !sim() ? auto_shares(n) : std::vector<double>{};
    const bool is_auto = !auto_s.empty();
    const std::vector<int> c = cut(path, n, is_auto ? auto_s : shares, shares.empty());
    zlog::eprintf("inferzero: %d GPUs by layers%s:", n, sim() ? " (ARC_TP_SIM: all on GPU 0)" : "");
    for (int r = 0; r < n; ++r) zlog::eprintf(" GPU %d layers %d-%d", gpu_of(r, n), c[r], c[r + 1] - 1);
    if (is_auto) {
      zlog::eprintf(" (auto VRAM");
      for (int g = 0; g < n; ++g) zlog::eprintf("%s%.1f", g ? "/" : " ", auto_s[g]);
      zlog::eprintf(" GiB)");
    }
    zlog::eprintf("\n");
    {
      GgufFile g(path);
      const Loop l = loop_of(g);
      sched_ = schedule(c, l);
      if ((int)sched_.size() > n)
        zlog::eprintf("inferzero: a cut inside the loop core (layers %d-%d, visited %d times a token) passes the "
                      "stream between GPUs %d times a token instead of %d; cuts at layers %d / %d (3 GPUs) avoid "
                      "that\n", l.start, l.end - 1, l.passes, (int)sched_.size() - 1, n - 1, l.start, l.end);
    }
    zrt::Dev* const saved = zrt::cur;
    struct Back { zrt::Dev* s; ~Back() { zrt::cur = s; } } back{saved};
    // (a MoE model's RAM tier, one budget for all the stages, measured once before any of them pins memory: the free
    //  RAM beyond 16 GiB halved, as a tensor split's, offered by each remaining stage's dry-probe complement need so
    //  a later stage that fits its card does not strand RAM while an earlier stage spills to SSD (carry-forward kept,
    //  falling back to layer share when no deficit is probed; #219). Each stage took the one-GPU rule before, the free
    //  RAM less 16 GiB, and the stages are built one after another, so the first could pin nearly all of it (QUEUE
    //  row: a layer split's memory plan, B.2). ARC_XRAM_GB or --expert-ram still give each stage that much; a dense
    //  model has no tier)
    std::vector<double> ram_gb(n, -1.0);
    const bool auto_xram = o.expert_ram_gb < 0 && !getenv("ARC_XRAM_GB") && !zrt::integrated();
    // (#219 Part A: open() above gave every GPU a context of its own when ARC_PP_XRAM=1 asked for it; a GPU it could
    //  not (no zeContextCreateEx in the loader, a GPU of another driver, anything already made on one) keeps the
    //  shared context, said here, and the tier the / N rule below)
    bool use_xram_iso = !sim() && !zrt::integrated() && xram_iso_on();
    if (use_xram_iso)
      for (int r = 0; r < n; ++r)
        if (!zrt::devs[gpu_of(r, n)]->zctx_iso) use_xram_iso = false;
    if (xram_iso_on() && !use_xram_iso) {
      zlog::eprintf("inferzero: ARC_PP_XRAM=1 ignored: %s\n",
                    sim() ? "ARC_TP_SIM=1" : zrt::integrated() ? "integrated GPU" : "cannot isolate 1-GPU contexts");
    } else if (use_xram_iso) {
      zlog::eprintf("inferzero: ARC_PP_XRAM=1: isolated 1-GPU contexts%s\n",
                    auto_xram ? "" : " (using --expert-ram-gb / ARC_XRAM_GB)");
    }
    uint64_t xram_total_b = 0, xram_rem_b = 0, xram_stage_cap = 0;
    if (auto_xram) {
      const double GiB = 1073741824.0;
      const uint64_t keep = 16ull << 30, avail = plat::ram_available();
      const uint64_t avail_half = avail > keep ? (avail - keep) / 2 : 0;
      // (Windows: what it lets the GPUs map of RAM (the non-local budget), measured once here for all the stages,
      //  not by each against the whole: together they could pass it; the audit of 2026-11-23. And divided by the
      //  GPUs, since 2026-11-26: the stages' engines pin their tiers in the one context of the driver, which every
      //  GPU counts against the budget in full, as a tensor split's shards do (manoreken2's PR #100: the failures at
      //  205.45 GiB mapped against an ~818 GiB budget over 4 GPUs, engine_stream.h). In return no fixed 128 / 32 GiB
      //  caps there: zero/xram_plan.h room, budget / n less what is in use and a margin of max(8 GiB, 5 %). Linux, no
      //  budget known: the caps below, 32 GiB a stage and 128 in all, until a Linux run measures the limit)
      uint64_t nb = 0, nu = 0;
      if (use_xram_iso) {
        // (#219 Part A: the stages' engines pin host memory in their GPU's own context, so Windows counts it once
        //  against that GPU's non-local budget, not once a GPU of the shared context: the smallest budget a card
        //  has, with the sum of what every GPU maps against it (video_budget_nonlocal_sum), is the whole tier
        //  budget, no / n. Beside it the physical ceiling: the free RAM less 512 MiB a GPU of staging and the
        //  stages' host weights (extra_keep; the checkpoints stay open_experts' ckpt_cap, once, not here). Linux, no
        //  budget known: the old caps, 32 GiB a stage and 128 in all)
        uint64_t extra_keep = (uint64_t)n * (512ull << 20);  // (every GPU's staging and its pinned buffers)
        for (int r = 0; r < n; ++r) {
          const double hg = (r < (int)host_gb.size() && host_gb[r] >= 0) ? host_gb[r] : o.host_weights_gb;
          if (hg > 0) extra_keep += (uint64_t)(hg * GiB);  // (this stage's weights in host memory)
        }
        const uint64_t avail_cap = xram::avail_tier_cap(avail, extra_keep);
        if (zrt::video_budget_nonlocal_sum(nb, nu) && nb > 0) {
          const uint64_t room = xram::room(nb, nu, (uint64_t)n * (512ull << 20), 1, false).total;
          xram_total_b = std::min(avail_cap, room);
          xram_stage_cap = 0;
        } else {
          xram_total_b = std::min<uint64_t>(avail_cap, 128ull << 30);
          xram_stage_cap = 32ull << 30;
        }
      } else if (zrt::video_budget(nb, nu, true) && nb > 0) {
        const uint64_t room = xram::room(nb, nu, 0, n, true).total;
        xram_total_b = std::min(avail_half, room);
        xram_stage_cap = 0;
      } else {
        xram_total_b = std::min<uint64_t>(avail_half, 128ull << 30);
        xram_stage_cap = 32ull << 30;
      }
      xram_rem_b = xram_total_b;
      // (the dry probes take these shares of the whole budget: the load below hands each stage what is still free)
      const int nl = std::max(1, c[n] - c[0]);
      for (int r = 0; r < n; ++r)
        ram_gb[r] = (double)xram::pp_stage_offer(xram_total_b, c[r + 1] - c[r], nl, xram_stage_cap) / GiB;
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
    std::vector<uint64_t> stage_need(n, 0);
    bool need_probed = false;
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
        if (auto_xram) stage_need[r] = probe.dry_ram_tier_need_bytes();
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
        if (!sim() && !stage_fits(plain) && (is_auto || plain.max_fitting_ctx() == 0)) {
          throw_unfit(fail_r, plain);
        } else {
          const double lim = ((double)info[fail_r].mem / (sim() ? n : 1) - (double)info[fail_r].slack) / GiB;
          LOG_WRN("--mtp with --gpus %d --split layer: MTP does not fit on GPU %d (stage %d, layers %d-%d: %.2f GiB "
                  "with MTP vs %.2f GiB plain, limit %.2f GiB): MTP is off for this run\n",
                  n, gpu_of(fail_r, n), fail_r, c[fail_r], c[fail_r + 1] - 1, info[fail_r].gpu / GiB,
                  plain.gpu_bytes / GiB, lim);
          mtp_want = false;
        }
      } else {
        mtp_probed = true;
        need_probed = true;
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
    if (!o.dry && !mtp_probed && (!sim() || auto_xram)) {
      for (int r = 0; r < n; ++r) {
        zrt::cur = zrt::devs[gpu_of(r, n)];
        Engine probe(path, make_probe_opts(r, mtp_want));
        if (!sim() && !probe.fits_share() && (is_auto || probe.max_fitting_ctx() == 0)) throw_unfit(r, probe);
        if (auto_xram) stage_need[r] = probe.dry_ram_tier_need_bytes();
      }
      need_probed = true;
    }
    bool any_streamed = false;
    try {
      for (int r = 0; r < n; ++r) {
        zrt::cur = zrt::devs[gpu_of(r, n)];
        EngineOptions so = stage_options(o, c, r, mtp_want);
        if (r < (int)host_gb.size() && host_gb[r] >= 0 && so.host_weights_gb < 0) so.host_weights_gb = host_gb[r];
        if (auto_xram) {
          // (this stage's offer from the budget still free, weighted by each remaining stage's dry-probe complement
          //  need so a later stage with spare VRAM does not strand RAM while an earlier one spills to SSD; 0: no tier)
          const uint64_t offer = need_probed
              ? xram::pp_stage_offer_by_need(xram_rem_b, stage_need.data() + r, n - r, c[r + 1] - c[r], c[n] - c[r],
                                             xram_stage_cap)
              : xram::pp_stage_offer(xram_rem_b, c[r + 1] - c[r], c[n] - c[r], xram_stage_cap);
          so.expert_ram_gb = (double)offer / GiB;
          so.expert_ram_auto = true;
        } else if (ram_gb[r] >= 0) {
          so.expert_ram_gb = ram_gb[r], so.expert_ram_auto = true;  // (0: no tier; automatic, not hand-set)
        }
        stages_.push_back(std::make_unique<Engine>(path, so));
        if (auto_xram && stages_.back()->has_expert_stream()) {
          any_streamed = true;
          // (open_experts() reserves ckpt_cap() from the same automatic RAM budget, so keep it out of rem)
          const uint64_t used = stages_.back()->ram_tier_cap_bytes() + stages_.back()->ckpt_cap();
          xram_rem_b = xram::pp_stage_remaining(xram_rem_b, used);
        }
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
    if (auto_xram && any_streamed) {
      zlog::eprintf("inferzero: RAM tier by stage (%.1f GiB budget):", xram_total_b / GiB);
      for (int r = 0; r < n; ++r)
        zlog::eprintf("%s GPU %d (stage %d) %.1f GiB", r ? "," : "", gpu_of(r, n), r,
                      stages_[r]->ram_tier_cap_bytes() / GiB);
      zlog::eprintf("\n");
    }
    rows_.resize(sched_.size());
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
      const int K = (int)sched_.size();
      for (int k = 0; k < K; ++k) {
        zrt::cur = zrt::devs[gpu_of(sched_[k].r, S)];
        Engine& e = seg_on(k);
        const std::vector<float>& l = e.forward(tokens, n);
        if (k + 1 == K) return l;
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
  friend void pp_mirror_start(Engine& last, const std::function<void(Engine&)>& f, bool rows);
  friend void pp_mirror_finish(Engine& last, bool threw);
  int n_ = 1;  // (the split's stage count as given: fit_warnings reads it)
  std::vector<std::unique_ptr<Engine>> stages_;
  std::vector<Seg> sched_;  // (a call's segments in order: one a stage, but Inkling 2's)
  std::vector<std::vector<float>> rows_;  // (segment k's output rows, segment k + 1's input)
  // segment k's stage, its visits and rows set for the call
  Engine& seg_on(int k) {
    const Seg& g = sched_[k];
    Engine& e = *stages_[g.r];
    e.pp_seg_lo_ = g.lo, e.pp_seg_hi_ = g.hi, e.pp_seg_first_ = g.first, e.pp_seg_final_ = g.final;
    e.pp_in_ = k ? rows_[k - 1].data() : nullptr;
    e.pp_out_ = k + 1 < (int)sched_.size() ? &rows_[k] : nullptr;
    return e;
  }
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
// rows: a call that passes rows on (forward, forward_embd, verify, forward_batch), run by the schedule's segments
// (Inkling 2: a stage may run several); every other call once a stage
inline void pp_mirror_start(Engine& last, const std::function<void(Engine&)>& f, bool rows) {
  PpEngine& p = *last.pp_front_;
  if (p.broken_) throw std::runtime_error("a GPU's stage failed earlier: restart (or load the model again)");
  const int S = p.stages(), K = rows ? (int)p.sched_.size() : S;
  zrt::Dev* const saved = zrt::cur;
  struct Back { zrt::Dev* s; ~Back() { zrt::cur = s; } } back{saved};
  // (the last stage's cancel off first: it may run an earlier segment too, Inkling's cut inside the loop core)
  p.cancel_saved_ = std::move(last.cancel);
  last.cancel = nullptr;
  struct CancelBack {  // (back on a throw here; pp_mirror_finish puts it back otherwise)
    PpEngine& p;
    Engine& e;
    bool done = false;
    ~CancelBack() { if (!done) e.cancel = std::move(p.cancel_saved_), p.cancel_saved_ = nullptr; }
  } cancel_back{p, last};
  for (int k = 0; k + 1 < K; ++k) {
    const int r = rows ? p.sched_[k].r : k;
    zrt::cur = zrt::devs[PpEngine::gpu_of(r, S)];
    Engine& s = rows ? p.seg_on(k) : *p.stages_[r];
    s.rope_shift = last.rope_shift;  // (the fields the server sets on its engine before a call)
    s.prompt_more = last.prompt_more;
    s.profile = last.profile;
    s.cancel = nullptr;
    try {
      f(s);
    } catch (const std::exception& e) {
      if (k > 0) {  // (a segment before ran the call)
        p.broken_ = true;
        zlog::eprintf("multi-GPU: GPU %d (layers from %d): %s\n", PpEngine::gpu_of(r, S), s.opt.pp_begin, e.what());
      }
      throw;
    } catch (...) {
      if (k > 0) p.broken_ = true;
      throw;
    }
  }
  if (rows) p.seg_on(K - 1);  // (the last segment: the last stage's, its rows from the one before)
  cancel_back.done = true;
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
