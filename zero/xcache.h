// inferzero: the routed experts stay on the SSD (expert_store.h); the GPU keeps an LRU cache of them.
//
// Each MoE layer has a table xaddr[NE] (host USM, read by the expert kernels built with -DXCACHE): the address of
// every routed expert's record in the cache. After a layer's routing the engine reads the chosen expert ids and calls
// ensure(): a cached expert is a hit (moved to the front of its pool's LRU list); a missing one takes the slot at the
// back of the list, is read from the SSD into a host staging area and copied into the slot by the GPU.
//   - generation and MTP verification (few tokens): the new expert goes to the front of the list (plain LRU).
//   - prompt chunks (many tokens, nearly every expert of the layer): the new experts go to the back of the list, so
//     the next layer's misses reuse those slots first and a prompt does not sweep the cache (the back of the list
//     works as the prompt's transient area). While a thread reads the next layer's missing experts into the other
//     staging half (prefetch), the GPU works on this layer.
// The command list is in order and ensure() runs after a blocking read of the routing ids, so the GPU has finished
// everything before this layer; a slot reused within the layer is written by a copy queued after the kernels that
// read its previous expert.
#pragma once
#include <algorithm>
#include <atomic>
#include <list>
#include <map>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

// ---- pools: the layers grouped by record size (pure host logic; tests/test_xcache_pools.cpp, no GPU)
// A pool's record is the largest record of its layers (a smaller record leaves the rest of its slot unused), and every
// pool holds at least one layer's experts (a prompt chunk uses all of them). With one or two record sizes every size
// has its own pool and the cache is split by the pools' share of the expert bytes (as before). With more (Qwen3.8
// Flash Next: 7 type mixes, Qwen3.6 35B: 4) one pool per size needs more memory than a small cache has, and one pool of
// the largest record wastes a fifth of it in padding: choose() tries every grouping of the sorted sizes into runs
// (2^(sizes-1)) whose pools fit the cache with one layer each, gives each the same fraction of its layers' experts,
// and keeps the one with the most slots (ties: fewer bytes, then fewer pools). One pool of the largest record is the
// fallback when nothing else fits.
namespace xpools {
struct Plan {
  std::vector<uint64_t> rec;  // pool -> record bytes
  std::vector<int> layers;    // pool -> MoE layers in it
  std::vector<int> pool_of;   // layer -> pool (-1: not a MoE layer)
  std::vector<int> n;         // pool -> slots
  uint64_t bytes = 0;         // sum of n * rec
  int slots = 0;
};
inline std::vector<uint64_t> sizes(const std::vector<uint64_t>& lrec) {  // distinct record sizes, ascending
  std::vector<uint64_t> d;
  for (uint64_t r : lrec) if (r) d.push_back(r);
  std::sort(d.begin(), d.end());
  d.erase(std::unique(d.begin(), d.end()), d.end());
  return d;
}
inline uint64_t real_bytes(const std::vector<uint64_t>& lrec, int NE) {  // every expert in a record of its own size
  uint64_t s = 0;
  for (uint64_t r : lrec) s += r * NE;
  return s;
}
// A layer goes to the pool of the smallest bound >= its record (bounds: ascending record sizes, the last = the
// largest); pools in the order of their first layer.
inline Plan group(const std::vector<uint64_t>& lrec, const std::vector<uint64_t>& bounds) {
  Plan P;
  P.pool_of.assign(lrec.size(), -1);
  std::vector<int> pb(bounds.size(), -1);
  for (size_t l = 0; l < lrec.size(); ++l) {
    if (!lrec[l]) continue;
    const size_t b = std::lower_bound(bounds.begin(), bounds.end(), lrec[l]) - bounds.begin();
    if (pb[b] < 0) { pb[b] = (int)P.rec.size(); P.rec.push_back(bounds[b]); P.layers.push_back(0); }
    P.pool_of[l] = pb[b];
    ++P.layers[pb[b]];
  }
  P.n.assign(P.rec.size(), 0);
  return P;
}
inline void tally(Plan& P) {
  P.bytes = 0;
  P.slots = 0;
  for (size_t g = 0; g < P.rec.size(); ++g) P.bytes += (uint64_t)P.n[g] * P.rec[g], P.slots += P.n[g];
}
// (one or two sizes) `bytes` split by the pools' share of the expert bytes, at least a layer per pool
inline void size_shares(Plan& P, int NE, uint64_t bytes) {
  uint64_t all = 0;
  for (size_t g = 0; g < P.rec.size(); ++g) all += P.rec[g] * NE * P.layers[g];
  bytes = std::min(bytes, all);
  for (size_t g = 0; g < P.rec.size(); ++g) {
    const uint64_t mine = P.rec[g] * NE * P.layers[g];
    P.n[g] = std::min((int)(mine / P.rec[g]), std::max(NE, (int)((double)bytes * mine / all / P.rec[g])));
  }
  tally(P);
}
// (more sizes) the same fraction of every pool's experts (at least a layer, at most all), the most that fits in
// `bytes`; the bytes left over as whole slots to the pools of the smallest records
inline void size_even(Plan& P, int NE, uint64_t bytes) {
  const size_t G = P.rec.size();
  auto fill = [&](double f) {
    uint64_t s = 0;
    for (size_t g = 0; g < G; ++g) {
      const int cap = NE * P.layers[g];
      P.n[g] = std::max(NE, std::min(cap, (int)(f * cap)));
      s += (uint64_t)P.n[g] * P.rec[g];
    }
    return s;
  };
  double lo = 0, hi = 1;
  if (fill(1.0) <= bytes) lo = 1;
  else for (int it = 0; it < 60; ++it) { const double m = (lo + hi) / 2; (fill(m) <= bytes ? lo : hi) = m; }
  uint64_t used = fill(lo);
  std::vector<int> order(G);
  for (size_t g = 0; g < G; ++g) order[g] = (int)g;
  std::sort(order.begin(), order.end(), [&](int a, int b) { return P.rec[a] < P.rec[b]; });
  for (int g : order) {
    if (used >= bytes) break;
    const uint64_t k = std::min<uint64_t>((uint64_t)NE * P.layers[g] - P.n[g], (bytes - used) / P.rec[g]);
    P.n[g] += (int)k;
    used += k * P.rec[g];
  }
  tally(P);
}
// Least bytes a cache takes: a layer for every pool of the exact grouping (<= 2 sizes), else for one pool of the
// largest record.
inline uint64_t min_bytes(const std::vector<uint64_t>& lrec, int NE) {
  const auto d = sizes(lrec);
  uint64_t s = 0;
  if (d.size() <= 2) for (uint64_t r : d) s += r * NE;
  else if (!d.empty()) s = d.back() * NE;
  return s;
}
inline Plan choose(const std::vector<uint64_t>& lrec, int NE, uint64_t bytes) {
  const auto d = sizes(lrec);
  if (d.size() <= 2) {
    Plan P = group(lrec, d);
    size_shares(P, NE, bytes);
    return P;
  }
  // (bit i of a mask: a run ends after size i; mask 0: one pool, always kept as the fallback)
  const int nm = d.size() > 20 ? 1 : 1 << (d.size() - 1);
  Plan best;
  for (int mask = 0; mask < nm; ++mask) {
    std::vector<uint64_t> bounds;
    for (size_t i = 0; i + 1 < d.size(); ++i) if (mask >> i & 1) bounds.push_back(d[i]);
    bounds.push_back(d.back());
    uint64_t need = 0;
    for (uint64_t b : bounds) need += b * NE;
    if (mask && need > bytes) continue;
    Plan P = group(lrec, bounds);
    size_even(P, NE, bytes);
    if (best.rec.empty() || P.slots > best.slots ||
        (P.slots == best.slots && (P.bytes < best.bytes || (P.bytes == best.bytes && P.rec.size() < best.rec.size()))))
      best = std::move(P);
  }
  return best;
}
}  // namespace xpools

// Where a prompt's expert goes in the LRU list. A prompt walks the layers in turn, so an expert it brings into the
// cache goes to the back: at the front it would push out the next layers' experts each time (see XCache::ensure). Chunk
// by chunk its first use is its last of the sweep. A layer-major prompt (Engine::forward_layer_major) uses the layer
// again for each further chunk of its segment: there it stays at the back until the segment ends (2026-12-11; before,
// the second chunk's hit took it to the front, and a segment read again most of what the one before had read).
// A segment has a number of its own, never used again, so nothing is to be undone when an error or a cancel ends it.
struct SegmentOrder {
  uint32_t now = 0, last = 0;  // (the running segment, 0: none; the last number given)
  std::vector<uint32_t> in;    // key -> the segment that brought it into the cache last (0: none did)
  void begin() { now = ++last; }
  void end() { now = 0; }
  void enter(size_t key) { in[key] = now; }
  // a cached expert used: to the back? (fresh: read ahead for this use, XCache::fresh_; keep_front: XCache's)
  bool back(size_t key, bool prompt, bool fresh, bool keep_front) const {
    return prompt && !keep_front && (fresh || (now != 0 && in[key] == now));
  }
};

// Whether the background fills in flight (XCache::fill) are committed before a layer takes its slots (issue #214).
// Their slots are out of the LRU list until then, and only one-token steps commit them: a pool of one layer's experts
// then had no slot left for a prompt that used nearly all of them, and no retry could free one. A prompt always commits
// them, so their experts count as cached too. Fewer rows only where the rest of the pool cannot hold their experts:
// otherwise the commit by token and layer (fill_commit_at) keeps the CPU's share the same run to run.
// pending: batches in flight; held: this pool's slots in them; wanted: the call's experts, at most
inline bool commit_fills_first(bool prompt, size_t pending, int held, int slots, size_t wanted) {
  return pending > 0 && (prompt || (held > 0 && (size_t)(slots - held) < wanted));
}

#ifndef XCACHE_POOLS_ONLY
#include "expert_store.h"
#include <system_error>
#include <thread>

struct XCache {
  // (the context of the GPU it was made for, the stage's own on a layer split over two drivers: Dev::zctx in
  //  zero/clrt.h; what it allocates there, it frees there)
  ze_context_handle_t zc = zrt::C();
  ExpertStore st;
  int NE = 0, NL = 0;
  // the experts this cache holds: [lo_, hi_) (multi-GPU MoE: a shard's own, zero/mgpu/engine_tp_shard.h; all
  // otherwise). Ids stay global; ensure skips the others.
  int lo_ = 0, hi_ = 0;
  int nloc() const { return hi_ - lo_; }
  bool mine(int e) const { return e >= lo_ && e < hi_; }
  void set_range(int a, int b) { lo_ = a, hi_ = b; }
  struct Pool {
    uint64_t rec = 0;          // record bytes of the layers using this pool
    int n = 0, used = 0;       // slots, slots ever filled
    std::vector<char*> addr;   // slot -> device address
    std::vector<int> key, prev, next;  // slot -> layer * NE + expert; LRU list (head = most recent)
    int head = -1, tail = -1;
    std::vector<void*> chunks;
  };
  std::vector<Pool> pools;
  std::vector<int> pool_of;   // layer -> pool (-1: not a MoE layer)
  std::vector<int> where;     // layer * NE + expert -> slot, -1 when not cached
  uint64_t* xaddr = nullptr;  // [NL][NE] (host USM)
  std::vector<cl_mem> xtab;   // per layer: its xaddr row as a kernel argument
  // staging: two halves of S records (host USM); layer l reads into half l % 2, the prefetch of the next layer into
  // the other one. stage_e[h][i]: the expert in record i (stage_layer[h]: of which layer; prefetched records)
  int S = 64;
  char* stage[2] = {};
  uint64_t stage_rec = 0;
  std::vector<int> stage_e[2];
  // (where each prefetched record is for its copy: its staging record, or its place in the RAM tier, see ExpertStore)
  std::vector<const void*> stage_src[2];
  int stage_layer[2] = {-1, -1};
  bool stage_ra[2] = {false, false};  // (the half was staged by read_ahead, not prefetch: its records count in ra_used)
  char* verify_buf_[2] = {};  // (ARC_XVERIFY: one record from the GPU, one from the file; stage_rec bytes each)
  uint64_t cache_bytes = 0, stage_bytes = 0;
  // statistics (generation / verification lookups; prompt lookups separately)
  uint64_t hits = 0, misses = 0, p_hits = 0, p_reads = 0, pf_reads = 0, rounds = 0;
  std::vector<uint8_t> fresh_;  // key -> read by a deep prefetch, not used since (see ensure)
  SegmentOrder seg;             // (the engine begins and ends a layer-major prompt's segments)
  double read_ms = 0, wait_ms = 0;

  // Gives the cache's GPU and host memory back (the server switches models in one process: a 35B cache of 8.5 GiB
  // left behind made the next model run out of memory and lose the device).
  ~XCache() {
    try { join(); } catch (const std::exception&) {}  // (a failed prefetch: its experts are dropped, nothing to report)
    try { save_state(); } catch (const std::exception&) {}  // (a destructor must not throw: no state saved then)
    if (trace_) { fclose(trace_); trace_ = nullptr; }
    // (the hook stays installed: with no cache left it finds none and returns false, as no hook did)
    if (active() == this) active() = nullptr;
    on_gpu_drop(this);
    // (a split model's GPU that does not finish: GpuWaitError from a destructor ended the process; its memory is left
    //  instead, as a stuck shard's. Audit 2026-11-14)
    try {
      // (self audit 2026-11-20 A5: the background fills' copy list waited for, then it and its events destroyed: one
      //  list and 512 events were left behind at every model switch)
      for (const Fill& F : fills_) zrt::event_wait(F.done);  // (guarded: a split model's abort ends it, then return)
      fills_.clear();
      wait_ens(0);
      wait_ens(1);
      if (tc_live_) { zrt::event_wait(tc_ev_); tc_live_ = false; }
      zrt::sync();
    } catch (const std::exception&) {
      return;
    }
    if (fill_list_) { zeCommandListDestroy(fill_list_); fill_list_ = nullptr; }
    for (ze_event_handle_t e : fill_ev_) zeEventDestroy(e);
    fill_ev_.clear();
    if (fill_pool_) { zeEventPoolDestroy(fill_pool_); fill_pool_ = nullptr; }
    if (tc_ev_) { zeEventDestroy(tc_ev_); tc_ev_ = nullptr; }  // (complement mode's event: the wait above passed it)
    if (tc_pool_) { zeEventPoolDestroy(tc_pool_); tc_pool_ = nullptr; }
    for (ze_event_handle_t& e : ens_ev_) if (e) { zeEventDestroy(e); e = nullptr; }
    if (ens_pool_) { zeEventPoolDestroy(ens_pool_); ens_pool_ = nullptr; }
    comp_reset();
    for (Pool& P : pools) {
      const int per = (int)std::max<uint64_t>(1, (1ull << 30) / std::max<uint64_t>(1, P.rec));
      for (size_t c = 0; c < P.chunks.size(); ++c) {
        const int k = std::min(per, P.n - (int)c * per);
        zrt::mem_free(zc, P.chunks[c]);
        zrt::D().device_bytes -= (size_t)std::max(0, k) * P.rec + 65536;
      }
      P.chunks.clear();
    }
    for (cl_mem m : xtab) clReleaseMemObject(m);
    xtab.clear();
    for (char*& s : stage)
      if (s) { zrt::mem_free(zc, s); s = nullptr; }
    for (char*& s : verify_buf_)
      if (s) { zrt::mem_free(zc, s); s = nullptr; }
    if (xaddr) { zrt::mem_free(zc, xaddr); xaddr = nullptr; }
  }
  static XCache*& active() { static XCache* a = nullptr; return a; }
  // A split model's caches, one per GPU (its shard's Dev): out of device memory on a GPU shrinks that GPU's cache,
  // as active() does for one GPU. Before 2026-11-14 a split had no hook: DeepSeek-V4.1 over 4 B60s at 262K, its
  // first prompt, a launch out of device memory at layer 27 ended the server (issue #4) where one GPU shrinks and
  // retries.
  static std::mutex& gpus_mu() { static std::mutex m; return m; }
  static std::vector<std::pair<const zrt::Dev*, XCache*>>& gpus() {
    static std::vector<std::pair<const zrt::Dev*, XCache*>> v;
    return v;
  }
  static void on_gpu(const zrt::Dev* d, XCache* x) {
    std::lock_guard<std::mutex> g(gpus_mu());
    for (auto& e : gpus())
      if (e.first == d) { e.second = x; return; }
    gpus().push_back({d, x});
  }
  static void on_gpu_drop(XCache* x) {
    std::lock_guard<std::mutex> g(gpus_mu());
    for (auto& e : gpus())
      if (e.second == x) e.second = nullptr;
  }
  // The one zrt::oom_hook, installed once (std::call_once: a split's shards load on threads of their own, together
  // with ARC_TP_PARALLEL_LOAD=1) and never cleared: called on the thread whose launch or allocation failed, it shrinks
  // the cache registered for that thread's GPU (zrt::D(), a split's shard), else the one-GPU engine's (active()).
  // (Before 2026-11-14 the one-GPU engine set and cleared the hook itself, and a cache destroyed later than another
  // engine's registration could clear the hook under it; DeepSeek's review of release 2026.11.14.11.)
  static bool shrink_this_gpu() {
    XCache* x = nullptr;
    {
      std::lock_guard<std::mutex> g(gpus_mu());
      for (auto& e : gpus())
        if (e.first == &zrt::D()) x = e.second;
    }
    if (!x) x = active();
    return x && x->shrink();
  }
  static void install_hook() {
    static std::once_flag once;
    std::call_once(once, [] { zrt::oom_hook = [] { return shrink_this_gpu(); }; });
  }
  // the layer of the last ensure() and the experts it set: kernels of that layer may still be launched
  int last_l = -1;
  std::vector<uint8_t> last_seen;
  uint64_t shrunk_bytes = 0;

  // Gives the last piece (<= 1 GiB) of the largest pool back to the driver: its experts leave the cache, except the
  // ones the current layer uses, which move into the least recently used slots elsewhere. Every pool keeps at
  // least one layer's worth of slots. Returns false when nothing can go.
  // Every expert of every layer in a slot (a GPU that holds them all: the 35B-A3B on a 24 GB card)? Then a token needs
  // no expert ids on the host: the kernels read their experts' addresses from xaddr, which this sets for all of
  // them, as ensure() does for its hits, and there is nothing to read or to move. all_in_ok stays set until shrink()
  // takes slots away (a launch that ran out of memory), so the engine checks it at each layer, not only at the token's
  // start. The layers that skip ensure() leave the LRU order as it was; with every expert cached it is never used.
  bool all_in_ok = false;
  static int xhost_mode() {
    static const int v = getenv("ARC_XHOST") ? atoi(getenv("ARC_XHOST")) : 0;
    return v;
  }
  static bool xhost_env() { return xhost_mode() == 1; }
  // (never in complement mode, 2026-12-18: the tier is then smaller than the experts, its records come and go with the
  //  cache, and one the load read in at its own size was given back at the slot's (ExpertStore::tier_bytes), over its
  //  neighbour. The load says so, zero/engine_stream.h)
  bool xhost() const { return xhost_env() && !comp(); }
  // (ARC_XHOST=2: hybrid zero-copy in complement mode; 1st RAM-tier hit reads over PCIe, 2nd promotes to VRAM)
  bool xhost_hyb() const { return xhost_mode() == 2 && comp() && st.ram_capacity() > 0; }
  std::vector<uint8_t> ram_seen_;
  // (ARC_XHOST: layer l's experts ids[0..n) used by the token before, its routing read without a wait: the cached
  //  ones to the LRU front, the others copied into slots in the background (fill: from the tier, every expert there))
  void xhost_note(int l, const int* ids, size_t n) {
    if (pool_of.empty() || l < 0 || l >= NL || pool_of[l] < 0) return;
    Pool& P = pools[pool_of[l]];
    std::vector<int> miss;
    for (size_t i = 0; i < n; ++i) {
      const int e = ids[i];
      if (e < lo_ || e >= hi_) continue;
      const int s = where[(size_t)l * NE + e];
      if (s >= 0) unlink(P, s), push_front(P, s);
      else miss.push_back(e);
    }
    if (!miss.empty()) fill(l, miss.data(), miss.size());
  }
  bool all_in() {
    all_in_ok = false;
    // (a prefetch still writing slots: the usual path. Once joined, no barrier is owed for its copies, a cancelled
    //  prompt's included: its thread ends only after list_wait(), and a failed one's experts left `where`)
    if (pf_.joinable() || NL <= 0) return false;
    // (ARC_XHOST=1: an expert not in a slot but in the RAM tier (pinned host memory) counts too: its xaddr points at
    //  the tier's record and the kernels read it over PCIe, the same bytes. Set again at each token's first MoE
    //  layer, so a record ensure() gave back between tokens is never read)
    const bool host = xhost();
    for (int l = 0; l < NL; ++l) {
      if (pool_of[l] < 0) continue;
      for (int e = lo_; e < hi_; ++e)
        if (where[(size_t)l * NE + e] < 0 && !(host && st.ram_src(l, e))) return false;
    }
    for (int l = 0; l < NL; ++l) {
      if (pool_of[l] < 0) continue;
      const Pool& P = pools[pool_of[l]];
      for (int e = lo_; e < hi_; ++e) {
        const int s = where[(size_t)l * NE + e];
        xaddr[(size_t)l * NE + e] = s >= 0 ? (uint64_t)P.addr[s] : (uint64_t)st.ram_src(l, e);
      }
    }
    all_in_ok = true;
    return true;
  }
  // layer l runs without ensure() (all_in_ok): its experts are the ones shrink() keeps if a launch of its kernels
  // runs out of memory, as ensure() would have left them (all of them: which ones the token chose is not read).
  // used: the rows' experts, each row's counted, where ensure() counts one that several rows share once: the hit rate
  // is 100 % either way, but the count of hits is higher, so the stats' "experts:" line cannot be compared between
  // ARC_XALL=0 and 1, nor with logs from before 2026-12-12, for drafted or batched passes
  void skip_layer(int l, int used) {
    last_l = l;
    if (last_seen.size() != (size_t)NE || last_seen[0] != 2) last_seen.assign(NE, 2);  // (2: all, set by this)
    hits += used;
  }
  bool in_shrink_ = false;  // (shrink's own copies out of memory: imm() -> flush -> the hook -> not again)
  bool shrink() {
    const zrt::WhyDefault why_("expert cache: shrink");  // (ARC_LAUNCH_STATS: its waits and cuts by cause)
    if (in_shrink_) return false;
    struct Guard { bool& b; explicit Guard(bool& x) : b(x) { b = true; } ~Guard() { b = false; } } guard(in_shrink_);
    // (called from a kernel launch that ran out of memory: a failed prefetch's experts are dropped by join(), its
    // error is not thrown from here; the layer's ensure() reads them again and reports a lasting read error itself)
    all_in_ok = false;
    try { join(); } catch (const std::exception&) {}
    // (self audit 2026-11-20 A3: background fills finished and committed first: one still copying into the piece
    //  freed below wrote freed memory, and its commit later set a slot past the shortened arrays)
    fill_drain();
    wait_ens(0);
    wait_ens(1);
    zrt::sync();
    settle_imm();  // (complement mode: the demotions out of the slots given back below have run; nothing waits now)
    Pool* P = nullptr;
    for (auto& Q : pools) {
      const int per = (int)std::max<uint64_t>(1, (1ull << 30) / Q.rec);
      const int s0 = (int)(Q.chunks.size() - 1) * per;
      if (Q.chunks.size() >= 2 && s0 >= nloc() && (!P || Q.n * Q.rec > P->n * P->rec)) P = &Q;
    }
    if (!P) return false;
    const int per = (int)std::max<uint64_t>(1, (1ull << 30) / P->rec);
    const int s0 = (int)(P->chunks.size() - 1) * per;
    char* base = (char*)P->chunks.back();
    const uint64_t bytes = (uint64_t)(P->n - s0) * P->rec + 65536;
    std::vector<int> rescue;
    for (int s = s0; s < P->n; ++s) {
      const int k = P->key[s];
      // (a slot a failed prefetch freed keeps its place in the list: out of it too, before the arrays shrink)
      if (k < 0) {
        if (P->head == s || P->prev[s] >= 0) unlink(*P, s);
        continue;
      }
      unlink(*P, s);
      where[k] = -1;
      P->key[s] = -1;
      if (k / NE == last_l && last_seen.size() == (size_t)NE && last_seen[k % NE]) rescue.push_back(s), rescue.push_back(k);
    }
    for (size_t i = 0; i < rescue.size(); i += 2) {
      const int from = rescue[i], k = rescue[i + 1];
      int t = P->tail;  // (a slot outside the piece that the current layer does not use)
      while (t >= 0 && P->key[t] >= 0 && P->key[t] / NE == last_l && last_seen[P->key[t] % NE]) t = P->prev[t];
      if (t < 0) return false;
      unlink(*P, t);
      if (P->key[t] >= 0) where[P->key[t]] = -1;
      P->key[t] = k;
      where[k] = t;
      push_front(*P, t);
      ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), P->addr[t], P->addr[from], P->rec, nullptr, 0, nullptr));
      xaddr[k] = (uint64_t)P->addr[t];
    }
    zrt::sync();
    P->n = s0;
    P->used = std::min(P->used, s0);
    P->addr.resize(s0);
    P->key.resize(s0);
    P->prev.resize(s0);
    P->next.resize(s0);
    P->chunks.pop_back();
    zrt::mem_free(zc, base);
    zrt::D().device_bytes -= bytes;
    cache_bytes -= bytes - 65536;
    shrunk_bytes += bytes;
    // table entries into the freed piece: to a valid slot (as set_cache leaves them)
    const Pool* big = &pools[0];
    for (auto& Q : pools) if (Q.rec > big->rec) big = &Q;
    const uint64_t lo = (uint64_t)base, hi = lo + bytes;
    for (size_t i = 0; i < (size_t)(NL + 1) * NE; ++i)
      if (xaddr[i] >= lo && xaddr[i] < hi) xaddr[i] = (uint64_t)big->addr[0];
    LOG_ERR("inferzero: the GPU ran out of memory (other programs use the shared GPU memory too): expert "
                    "cache reduced by %.2f GiB to %.2f GiB\n", bytes / 1073741824.0, cache_bytes / 1073741824.0);
    return true;
  }

  // The tables and the staging area; the cache itself comes with set_cache once the rest of the model is loaded.
  // (keep: a layer split's stage, the layers whose experts it runs; the others get no record, so the pools, the warm
  //  fill, min_bytes and all_bytes count only its own. The expert file stays the whole model's, one file for all the
  //  stages)
  void init(int n_layers, int n_expert, int stage_records, const std::vector<char>* keep = nullptr) {
    comp_reset();  // (set up once per XCache today, engine_stream.h; a second init must not keep the old tier's list)
    NL = n_layers;
    NE = n_expert;
    lo_ = 0, hi_ = n_expert;
    S = std::max(16, stage_records);
    pool_of.assign(NL, -1);
    where.assign((size_t)NL * NE, -1);
    fresh_.assign((size_t)NL * NE, 0);
    ram_seen_.assign((size_t)NL * NE, 0);
    seg.in.assign((size_t)NL * NE, 0);
    // (+ one row: an expert id of NE, which the routing kernel leaves when a row's logits are NaN, reads the next
    // row's entry; every entry always holds a valid address, see set_cache)
    xaddr = (uint64_t*)zrt::host_alloc((size_t)(NL + 1) * NE * 8);
    memset(xaddr, 0, (size_t)(NL + 1) * NE * 8);
    for (int l = 0; l < NL; ++l) xtab.push_back(zrt::wrap(xaddr + (size_t)l * NE, (size_t)NE * 8));
    lrec.assign(NL, 0);
    for (int l = 0; l < NL; ++l) {
      lrec[l] = l < (int)st.layers.size() && (!keep || (l < (int)keep->size() && (*keep)[l])) ? st.layers[l].rec : 0;
      stage_rec = std::max(stage_rec, lrec[l]);
    }
    // The pools until set_cache picks the grouping for the cache size (xpools::choose): one per record size with one
    // or two sizes (final), else one pool of the largest record (min_bytes: the least that always fits).
    const auto d = xpools::sizes(lrec);
    use(xpools::group(lrec, d.size() <= 2 ? d : std::vector<uint64_t>(1, stage_rec)));
    stage_bytes = 2 * stage_rec * S;
    for (int h = 0; h < 2; ++h) {
      stage[h] = (char*)zrt::host_alloc(stage_rec * S);
      stage_e[h].clear();
    }
  }
  std::vector<uint64_t> lrec;  // layer -> its record bytes (0: not a MoE layer)
  void use(const xpools::Plan& G) {  // (pools without slots yet)
    pools.assign(G.rec.size(), Pool{});
    for (size_t p = 0; p < pools.size(); ++p) pools[p].rec = G.rec[p];
    pool_of = G.pool_of;
  }
  // every expert of every layer, each in a record of its own size: the cache that holds them all (set_cache then
  // keeps one pool per size)
  uint64_t all_bytes() const { return xpools::real_bytes(lrec, nloc()); }
  // the expert bytes the cache's slots hold, without the padding of a pool's smaller records: each pool's slots at
  // the mean record of its layers (cache_bytes counts the slots; with one or two record sizes the two are equal).
  // The RAM tier's complement is all_bytes() less this (issue #133, xbuf_auto's "GPU cache + RAM tier")
  uint64_t cache_real_bytes() const {
    uint64_t s = 0;
    for (size_t p = 0; p < pools.size(); ++p) {
      uint64_t sum = 0;
      int k = 0;
      for (size_t l = 0; l < lrec.size() && l < pool_of.size(); ++l)
        if (pool_of[l] == (int)p && lrec[l]) sum += lrec[l], ++k;
      s += k ? (uint64_t)((double)pools[p].n * sum / k) : (uint64_t)pools[p].n * pools[p].rec;
    }
    return std::min(s, cache_bytes);
  }
  // Least bytes set_cache takes: every pool holds at least one layer's experts (a prompt chunk uses all of them).
  uint64_t min_bytes() const {
    uint64_t s = 0;
    for (auto& P : pools) s += P.rec * nloc();
    return s;
  }
  // The pools for `bytes` (xpools::choose: with one or two record sizes the pools of init split by their share of the
  // experts; with more the grouping with the most slots), allocated as device USM in pieces of <= 1 GiB.
  void set_cache(uint64_t bytes) {
    const xpools::Plan G = xpools::choose(lrec, nloc(), bytes);
    if (xpools::sizes(lrec).size() > 2) {
      use(G);
      const double GiB = 1073741824.0;
      uint64_t pad = 0;
      for (int l = 0; l < NL; ++l) if (lrec[l]) pad += (G.rec[G.pool_of[l]] - lrec[l]) * nloc();
      zlog::eprintf("inferzero: %zu expert record sizes in %zu pools (records", xpools::sizes(lrec).size(), G.rec.size());
      for (size_t p = 0; p < G.rec.size(); ++p) zlog::eprintf(" %.2f MB x %d layers", G.rec[p] / 1e6, G.layers[p]);
      zlog::eprintf("), padding %.2f GiB of %.2f GiB experts\n", pad / GiB, all_bytes() / GiB);
    }
    cache_bytes = 0;
    for (size_t p = 0; p < pools.size(); ++p) {
      Pool& P = pools[p];
      P.n = G.n[p];
      const int per = (int)std::max<uint64_t>(1, (1ull << 30) / P.rec);
      for (int s0 = 0; s0 < P.n; s0 += per) {
        const int k = std::min(per, P.n - s0);
        // (+64 KB: the expert kernels' block reads run a little past the end of an expert's last row, as inferzero's
        // upload_padded allows with 256 bytes; a record that is an exact multiple of 4 KB (35B: 1409024 bytes) has no
        // padding, so the last slot of a piece read past the allocation: "device lost" now and then)
        char* b = (char*)zrt::device_alloc((size_t)k * P.rec + 65536);
        P.chunks.push_back(b);
        for (int j = 0; j < k; ++j) P.addr.push_back(b + (size_t)j * P.rec);
      }
      P.key.assign(P.n, -1);
      P.prev.assign(P.n, -1);
      P.next.assign(P.n, -1);
      cache_bytes += (uint64_t)P.n * P.rec;
    }
    // every table entry points at a slot of the largest record size until ensure() sets it: an expert id the
    // kernels read without the host having seen it (out of range after NaN logits) reads valid memory, as the
    // OpenCL buffers of the former OpenCL engine did, instead of faulting
    const Pool* big = &pools[0];
    for (auto& P : pools) if (P.rec > big->rec) big = &P;
    for (size_t i = 0; i < (size_t)(NL + 1) * NE; ++i) xaddr[i] = (uint64_t)big->addr[0];
    for (const Pin& p : pins_) set_pin_row(p);  // (pinned layers keep their own records)
  }
  // A layer whose experts all sit in one device buffer of their own, `rec` bytes each from `base` (Qwen3.8 Flash Next's
  // MTP head from a file of its own, which the expert file lacks: QUEUE F34). It is in no pool: ensure() is never called
  // for it, prefetch skips it, its table row is fixed.
  struct Pin { int l; char* base; uint64_t rec; };
  std::vector<Pin> pins_;
  bool pinned(int l) const {
    for (const Pin& p : pins_) if (p.l == l) return true;
    return false;
  }
  void set_pin_row(const Pin& p) {
    for (int e = 0; e < NE; ++e) xaddr[(size_t)p.l * NE + e] = (uint64_t)(p.base + (size_t)e * p.rec);
  }
  void pin(int l, char* base, uint64_t rec) {
    if (l < 0 || l >= NL) throw std::runtime_error("expert cache: no table row for pinned layer " + std::to_string(l));
    pins_.push_back({l, base, rec});
    set_pin_row(pins_.back());
  }
  // the share of this GPU's experts that pools of `bytes` would have slots for (1: every expert)
  double share_of(uint64_t bytes) const {
    const xpools::Plan G = xpools::choose(lrec, nloc(), bytes);
    int64_t have = 0, all = 0;
    for (size_t p = 0; p < G.n.size(); ++p) {
      const int64_t want = (int64_t)G.layers[p] * nloc();
      have += std::min<int64_t>(G.n[p], want);
      all += want;
    }
    return all > 0 ? (double)have / (double)all : 1.0;
  }
  int slots() const { int n = 0; for (auto& P : pools) n += P.n; return n; }

  // (a slot not in the list is left alone: before issue #134 its prev of -1 set the head to its next (-1), and its next
  //  of -1 the tail, so the whole list was lost; counted, relink reports it)
  static inline std::atomic<int> unlink_out_{0};
  static void unlink(Pool& P, int s) {
    if (P.prev[s] < 0 && P.head != s) { ++unlink_out_; return; }
    if (P.prev[s] >= 0) P.next[P.prev[s]] = P.next[s]; else P.head = P.next[s];
    if (P.next[s] >= 0) P.prev[P.next[s]] = P.prev[s]; else P.tail = P.prev[s];
    P.prev[s] = P.next[s] = -1;
  }
  static void push_front(Pool& P, int s) {
    P.prev[s] = -1;
    P.next[s] = P.head;
    if (P.head >= 0) P.prev[P.head] = s;
    P.head = s;
    if (P.tail < 0) P.tail = s;
  }
  static void push_back(Pool& P, int s) {
    P.next[s] = -1;
    P.prev[s] = P.tail;
    if (P.tail >= 0) P.next[P.tail] = s;
    P.tail = s;
    if (P.head < 0) P.head = s;
  }
  // (issue #134) the pool's used slots that are in no list, except `skip[0..ns)` (ensure's slots taken so far) and
  // pending fills' (out of the list until their commit), put back at its end; the list rebuilt if it was broken (a
  // walk from the head that does not end at the tail within P.n steps). Returns how many came back; one line a cache.
  int relink(Pool& P, const int* skip, size_t ns) {
    std::vector<uint8_t> in(P.n, 0);
    std::vector<int> ord;  // (the list from its head, up to where it breaks)
    bool broken = false;
    for (int t = P.head; t >= 0; t = P.next[t]) {
      if (t >= P.n || in[t]) { broken = true; break; }
      in[t] = 1, ord.push_back(t);
    }
    broken = broken || (ord.empty() ? P.tail >= 0 : ord.back() != P.tail);
    if (broken) {  // (that order kept; the rest goes to the end below)
      P.head = P.tail = -1;
      for (int t : ord) P.prev[t] = P.next[t] = -1, push_back(P, t);
    }
    for (size_t i = 0; i < ns; ++i) if (skip[i] >= 0 && skip[i] < P.n) in[skip[i]] = 1;
    for (const Fill& F : fills_)
      for (auto [key, s] : F.ent) if (&pools[pool_of[key / NE]] == &P && s < P.n) in[s] = 1;
    int back = 0;
    for (int t = 0; t < P.used; ++t)
      if (!in[t]) P.prev[t] = P.next[t] = -1, push_back(P, t), ++back;
    if ((back || broken) && !relink_said_) {
      relink_said_ = true;
      zlog::eprintf("inferzero: expert cache: %d slots were out of the list (%s; unlink of a slot not in it %d times); put back "
                    "(issue #134, please report this line)\n", back, broken ? "the list broken" : "the list whole",
                    unlink_out_.load());
    }
    return back + (broken ? 1 : 0);
  }
  bool relink_said_ = false;

  // ---- the cache's contents across runs: the keys of every pool in LRU order (most recent first), saved now and
  // then (state_path); a new process loads the same experts before its first request (warm). Without a saved state the
  // slots are filled with the first experts of every layer of the pool.
  std::string state_path;
  std::chrono::steady_clock::time_point saved_at = std::chrono::steady_clock::now();
  uint64_t warm_bytes = 0;
  double warm_ms = 0;
  int fill_copies_ = 0;  // (ARC_XFILL_OOM_TEST's count)
  void save_state() {
    if (state_path.empty()) return;
    FILE* f = fopen((state_path + ".tmp").c_str(), "wb");
    if (!f) return;
    const int hdr[3] = {NL, NE, (int)pools.size()};
    bool ok = fwrite(hdr, 4, 3, f) == 3;
    try {  // (an allocation that throws: the file closed and dropped first)
      for (auto& P : pools) {
        std::vector<int> keys;
        for (int s = P.head; s >= 0; s = P.next[s]) keys.push_back(P.key[s]);
        const int n = (int)keys.size();
        ok = ok && fwrite(&n, 4, 1, f) == 1 && fwrite(keys.data(), 4, keys.size(), f) == keys.size();
      }
    } catch (...) {
      fclose(f);
      std::error_code e;
      std::filesystem::remove(state_path + ".tmp", e);
      throw;
    }
    ok = fclose(f) == 0 && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(state_path + ".tmp", state_path, ec);  // (a short write keeps the old state)
    else std::filesystem::remove(state_path + ".tmp", ec);
    saved_at = std::chrono::steady_clock::now();
  }
  void warm() {
    const zrt::WhyDefault why_("expert cache: warm");  // (ARC_LAUNCH_STATS: its waits and cuts by cause)
    const auto t0 = std::chrono::steady_clock::now();
    // (the saved pools' key lists, any number of them: the grouping follows the cache size, so it may differ from
    // the saving run's; pool p takes the saved list p's keys first, then the other lists', each key into its pool)
    std::vector<std::vector<int>> want;
    if (FILE* f = state_path.empty() ? nullptr : fopen(state_path.c_str(), "rb")) {
      int hdr[3] = {};
      if (fread(hdr, 4, 3, f) == 3 && hdr[0] == NL && hdr[1] == NE && hdr[2] > 0 && hdr[2] <= 64) want.resize(hdr[2]);
      for (auto& w : want) {
        int n = 0;
        if (fread(&n, 4, 1, f) != 1 || n < 0 || n > NL * NE) break;
        w.resize(n);
        if (fread(w.data(), 4, n, f) != (size_t)n) { w.clear(); break; }
      }
      fclose(f);
    }
    double fill = 0;  // (the progress bar's whole: every slot filled)
    for (const Pool& P : pools) fill += (double)P.n * P.rec;
    const char* what = "filling the expert cache from the SSD";
    loadp::step(what, 0, fill);
    for (size_t p = 0; p < pools.size(); ++p) {
      Pool& P = pools[p];
      std::vector<uint8_t> have((size_t)NL * NE, 0);
      std::vector<int> keep;
      for (size_t q0 = 0; q0 < want.size(); ++q0) {
        const size_t q = q0 == 0 ? std::min(p, want.size() - 1) : q0 <= std::min(p, want.size() - 1) ? q0 - 1 : q0;
        for (int k : want[q])  // (saved keys that belong to this pool)
          if (k >= 0 && k < NL * NE && mine(k % NE) && pool_of[k / NE] == (int)p && !have[k] && (int)keep.size() < P.n) keep.push_back(k), have[k] = 1;
      }
      for (int e = lo_; e < hi_ && (int)keep.size() < P.n; ++e)  // then the first experts of every layer
        for (int l = 0; l < NL && (int)keep.size() < P.n; ++l)
          if (pool_of[l] == (int)p && !have[(size_t)l * NE + e]) keep.push_back(l * NE + e), have[(size_t)l * NE + e] = 1;
      // slots in LRU order (keep[0] = most recent), records read in file order
      std::vector<int> order(keep.size());
      for (size_t i = 0; i < keep.size(); ++i) order[i] = (int)i;
      std::sort(order.begin(), order.end(), [&](int a, int b) { return keep[a] < keep[b]; });
      for (size_t i = 0; i < keep.size(); ++i) {
        const int s = P.used++;
        P.key[s] = keep[i];
        where[keep[i]] = s;
        push_back(P, s);
      }
      for (size_t b0 = 0; b0 < order.size(); b0 += S) {
        const int h = (int)((b0 / S) % 2);
        if (b0 >= 2 * (size_t)S) zrt::sync();  // (the half's previous records are copied out)
        std::vector<ExpertStore::Req> reqs;
        for (size_t j = b0; j < std::min(order.size(), b0 + S); ++j) {
          const int k = keep[order[j]];
          reqs.push_back({k / NE, k % NE, stage[h] + (j - b0) * stage_rec});
        }
        // (these records go to the GPU's cache only, not into the RAM tier too, by default where the tier and the
        //  cache together cannot hold every expert (2026-11-21, issue #47): a B65 32 GB, Flash Next IQ3_S (52 GB of
        //  experts), a 26.4 GiB tier, serverz, three 3.4K-token prompts: 22.83 / 22.01 / 20.62 -> 27.0 / 13.0 / 11.5 s,
        //  the SSD 26-28 -> 13 GB a later request; with the fill in the tier, much of the tier held copies of what the
        //  cache had. ARC_XRAM_FILL=1: into the tier as before, =0: never)
        static const int fill_env = getenv("ARC_XRAM_FILL") ? (atoi(getenv("ARC_XRAM_FILL")) != 0 ? 1 : 0) : -1;
        // (against this GPU's share of the experts: a split model's cache and tier hold only its own [lo_, hi_);
        //  the Researcher's review, 2026-11-21)
        const uint64_t share = NE > 0 ? (uint64_t)((double)st.file_bytes * nloc() / NE) : st.file_bytes;
        // (and only where the tier alone holds the share, 2026-11-22: tier + cache >= share copied the cache's experts
        //  into the tier too, which then had no room for the ones the cache lacks: StealthDrifter's B580, #80, the
        //  35B's 14.09 GB of experts, a 6.31 GiB cache and an 8 GiB tier, 4-5 GB of SSD reads a reply on)
        // (the complement, ARC_XTIER_COMP, the default since 2026-12-04: never, ARC_XRAM_FILL=1 included: the tier
        //  holds only what the cache drops; the load prints that it is ignored)
        const bool fill_tier = comp() ? false : fill_env >= 0 ? fill_env == 1 : st.ram_capacity() >= share;
        if (comp() && fill_env == 1 && b0 == 0)
          zlog::eprintf("inferzero: ARC_XRAM_FILL=1 ignored unless ARC_XTIER_COMP=0: the RAM tier holds only the experts "
                        "the GPU's cache drops\n");
        st.read(reqs, 0, false, fill_tier);
        for (size_t j = b0; j < std::min(order.size(), b0 + S); ++j) {
          // (2026-12-02, issue #118: catduckgnaf's 3 x Pro B50, Flash Next --gpus 3, GPU 2 out of memory at this copy at
          //  14.01 of 15.13 GiB, the cache sized to leave the 0.5 GiB driver margin: memory the engine does not count.
          //  Out of memory here gives back the cache's last piece (shrink(), as a launch that runs out does: one line
          //  says so) and goes on; a slot given back is skipped, its expert stays uncached. Slot = keep index: the pool
          //  was empty, P.used counted from 0)
          const int s = order[j];
          ze_result_t r = ZE_RESULT_SUCCESS;
          for (;;) {
            if (s >= P.n) break;  // (its piece given back)
            // A pinned source holds the layer's record, not its pool's padded slot.
            // (ARC_XFILL_OOM_TEST=N, a test: each cache's Nth copy here reports out of device memory once, as the B50's
            //  did; the laptop's shared memory never refuses one)
            static const int oom_test = getenv("ARC_XFILL_OOM_TEST") ? atoi(getenv("ARC_XFILL_OOM_TEST")) : 0;
            if (oom_test > 0 && ++fill_copies_ == oom_test)
              r = 0x70000003u;
            else
              r = zeCommandListAppendMemoryCopy(zrt::imm(), P.addr[s], reqs[j - b0].src, st.layers[reqs[j - b0].layer].rec,
                                                nullptr, 0, nullptr);
            if (r != 0x70000002u && r != 0x70000003u) break;  // (out of host / device memory: shrink and retry)
            if (!shrink()) break;
          }
          if (s < P.n) ZE_CHECK(r);
        }
        warm_bytes += reqs.size() * P.rec;
        loadp::step(what, (double)warm_bytes, fill);
      }
      zrt::sync();
    }
    // (ARC_XHOST=1: the experts no slot took, read into the RAM tier too, so all_in() finds every expert in a slot or
    //  the tier and a token needs no routing reads)
    if (xhost() && st.ram_capacity() > 0) {
      std::vector<ExpertStore::Req> miss;
      for (int l = 0; l < NL; ++l)
        if (pool_of[l] >= 0)
          for (int e = lo_; e < hi_; ++e)
            if (where[(size_t)l * NE + e] < 0 && !st.ram_src(l, e)) miss.push_back({l, e, nullptr});
      for (size_t b0 = 0; b0 < miss.size(); b0 += S) {
        std::vector<ExpertStore::Req> part(miss.begin() + b0, miss.begin() + std::min(miss.size(), b0 + S));
        for (size_t j = 0; j < part.size(); ++j) part[j].dst = stage[0] + j * stage_rec;
        st.read(part, 0, false, true);
      }
    }
    loadp::step(what, fill, fill);
    warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (tier_fill_on() && comp() && st.ram_capacity() > 0) warm_tier(want);
  }
  // ARC_XTIER_FILL=1 (2026-12-18, #133; off until an owner measures it): complement mode's tier filled at load with the
  // experts no slot took. Without it the tier starts empty and gets only what the cache drops, so the first requests
  // read those experts from the SSD, one miss at a time.
  // want: the saved state's lists (the last run's cached experts, the most recent first): its experts without a slot
  // now come first, then the first of every layer. Published with the first of them last, so tier_evict takes it last.
  // tier_floor: the RAM left free, read again before each batch that needs a new piece of pinned memory
  static bool tier_fill_on() {
    static const bool on = getenv("ARC_XTIER_FILL") && atoi(getenv("ARC_XTIER_FILL")) != 0;
    return on;
  }
  uint64_t tier_floor = 4ull << 30;
  void warm_tier(const std::vector<std::vector<int>>& want) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> have((size_t)NL * NE, 0);
    std::vector<int> keys;
    auto add = [&](int k) {
      if (k < 0 || k >= NL * NE || have[k] || !mine(k % NE) || pool_of[k / NE] < 0) return;
      if (where[k] >= 0 || st.ram_src(k / NE, k % NE)) return;
      keys.push_back(k), have[k] = 1;
    };
    for (size_t i = 0, more = 1; more; ++i) {  // (the lists side by side: each is a pool's own order)
      more = 0;
      for (const auto& w : want)
        if (i < w.size()) add(w[i]), more = 1;
    }
    for (int e = lo_; e < hi_; ++e)
      for (int l = 0; l < NL; ++l) add(l * NE + e);
    if (keys.empty()) return;
    const char* what = "filling the RAM tier from the SSD";
    double all = 0, done = 0;
    for (int k : keys) all += (double)st.layers[k / NE].rec;
    all = std::min(all, (double)st.ram_capacity());
    loadp::step(what, 0, all);
    std::vector<std::pair<int, char*>> got;
    const ExpertStore::TierFill F = st.comp_fill(
        keys, (size_t)S,
        [&](std::vector<ExpertStore::Req>& reqs) {
          st.read(reqs, 0, false, false);
          for (const auto& r : reqs) done += (double)st.layers[r.layer].rec;
          loadp::step(what, std::min(done, all), all);
        },
        [&](uint64_t piece) { return piece == 0 || plat::ram_available() >= tier_floor + piece; }, got);
    for (size_t i = got.size(); i-- > 0;) tier_publish(got[i].first / NE, got[i].first % NE, got[i].second);
    loadp::step(what, all, all);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    zlog::eprintf("inferzero: RAM tier filled from the SSD: %.2f GB in %.1f s, %zu of the %zu experts the GPU's cache "
                  "does not hold%s (ARC_XTIER_FILL=1)\n", F.bytes / 1e9, s, got.size(), keys.size(),
                  F.no_room   ? "; stopped to leave the system's RAM free"
                  : F.refused ? "; stopped because no more pinned memory could be allocated"
                  : F.full    ? "; the tier is full"
                              : "");
  }

  // ---- background fills (ARC_XCPU, zero/cpu/engine_xcpu.h): one token's misses computed by the CPU still enter the
  // cache, copied from the RAM tier on a copy list of their own while the compute list runs on, so no kernel waits
  // for them. A batch waits on the compute list's event at the point it was queued (no kernel queued before still
  // reads a victim slot), then signals its own; its slots stay out of the LRU list and its experts uncached (the CPU
  // takes them) until fill_commit sees that event, and the compute list waits on it before the next kernels (the
  // device-scope wait has the compute side see the copied memory, as for copy_event).
  // (layer, tok: where it was queued, for fill_commit_at)
  struct Demo { int l, e; char* rec; };  // (complement mode: expert e of layer l copied into tier record rec)
  // (dem, src: complement mode, the demotions of its slots' old experts and each entry's tier record, settled at commit)
  struct Fill {
    std::vector<std::pair<int, int>> ent;
    ze_event_handle_t start = nullptr, done = nullptr;
    int layer = -1;
    uint64_t tok = 0;
    std::vector<Demo> dem;
    std::vector<const void*> src;
  };
  std::deque<Fill> fills_;
  std::vector<uint8_t> fill_pend_;  // key -> in a batch not committed yet
  ze_command_list_handle_t fill_list_ = nullptr;
  ze_event_pool_handle_t fill_pool_ = nullptr;  // (A5: kept to be destroyed with its events)
  std::vector<ze_event_handle_t> fill_ev_;
  size_t fill_ev_next_ = 0;
  uint64_t fills_done = 0, fills_dropped = 0;
  static constexpr size_t kFillEvents = 512, kFillMax = 128;  // (events in the ring; batches in flight at most)
  ze_event_handle_t fill_event() {
    if (fill_ev_.empty()) {
      ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, (uint32_t)kFillEvents};
      ZE_CHECK(zeEventPoolCreate(zc, &pd, 1, &zrt::D().dev, &fill_pool_));
      fill_ev_.resize(kFillEvents);
      for (uint32_t k = 0; k < kFillEvents; ++k) {
        ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, k, 0x4 /* signal: host scope */, 0x2 /* wait: device scope */};
        ZE_CHECK(zeEventCreate(fill_pool_, &ed, &fill_ev_[k]));
      }
    }
    // (reused 256 batches later at the soonest, 2 events a batch and at most kFillMax in flight: long passed)
    ze_event_handle_t e = fill_ev_[fill_ev_next_++ % kFillEvents];
    ZE_CHECK(zeEventHostReset(e));
    return e;
  }
  // layer l's experts ids[0..n): those in the RAM tier copied into victim slots in the background
  void fill(int l, const int* ids, size_t n, uint64_t tok = 0) {
    const zrt::WhyDefault why_("expert cache: fill");  // (ARC_LAUNCH_STATS: its waits and cuts by cause)
    if (pool_of.empty() || pool_of[l] < 0 || fills_.size() >= kFillMax) return;
    // (self audit 2026-11-20 A4: not while a deep prefetch runs on its thread: the least recent slot taken below could
    //  be one it is writing. A fill is only a head start for later tokens; the miss is computed by the CPU either way)
    if (pf_.joinable()) return;
    if (fill_pend_.empty()) fill_pend_.assign((size_t)NL * NE, 0);
    Pool& P = pools[pool_of[l]];
    Fill F;
    F.layer = l, F.tok = tok;
    std::vector<std::pair<char*, const void*>> cp;
    std::vector<int> vk;  // (complement mode: per entry, the expert its slot held, or -1)
    for (size_t i = 0; i < n; ++i) {
      const int e = ids[i];
      const size_t key = (size_t)l * NE + e;
      if (!mine(e) || where[key] >= 0 || fill_pend_[key]) continue;
      const void* src = st.ram_src(l, e);
      if (!src) continue;
      int s, old = -1;
      if (P.used < P.n) {
        s = P.used++;
      } else {  // (the least recent slot not holding this layer's experts: this layer's hits are queued)
        s = P.tail;
        while (s >= 0 && P.key[s] >= 0 && P.key[s] / NE == l) s = P.prev[s];
        if (s < 0) break;
        unlink(P, s);
        if (P.key[s] >= 0) old = P.key[s], where[P.key[s]] = -1, fresh_[P.key[s]] = 0;
        // (ARC_XHOST: kernels queued from here read the old expert from its tier record, not the slot being written)
        if (old >= 0 && xhost())
          if (const void* r = st.ram_src(old / NE, old % NE)) xaddr[old] = (uint64_t)r;
      }
      P.key[s] = -1;
      fill_pend_[key] = 1;
      F.ent.push_back({(int)key, s});
      F.src.push_back(src);
      vk.push_back(old);
      cp.push_back({P.addr[s], src});
    }
    if (F.ent.empty()) return;
    try {
      if (!fill_list_) {
        const char* kind = "";
        int ord = 0, idx = 0;
        fill_list_ = zrt::new_copy_list(&kind, &ord, &idx);
      }
      F.start = fill_event();
      F.done = fill_event();
      ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), F.start, 0, nullptr));  // (signalled where the compute list is now)
      ZE_CHECK(zeCommandListAppendBarrier(fill_list_, nullptr, 1, &F.start));
      const uint64_t rec = st.layers[l].rec;
      // (complement mode: the slots' old experts into the tier first, on this list, after the compute list's point
      //  (F.start: no kernel still reads them) and before the copies below overwrite them; in the tier at commit)
      if (comp())
        for (size_t j = 0; j < cp.size(); ++j)
          if (vk[j] >= 0) demote(vk[j], cp[j].first, fill_list_, F.dem);
      for (auto& [dst, src] : cp) ZE_CHECK(zeCommandListAppendMemoryCopy(fill_list_, dst, src, rec, nullptr, 0, nullptr));
      ZE_CHECK(zeCommandListAppendBarrier(fill_list_, F.done, 0, nullptr));
    } catch (...) {
      // (self audit 2026-11-20 A6: the batch never queued whole: its slots back as free (at the list's tail) and its
      //  experts no longer pending, as if fill() had not run; the error goes on)
      for (auto [key, s] : F.ent) {
        fill_pend_[key] = 0;
        P.key[s] = -1;
        push_back(P, s);
      }
      throw;
    }
    fills_.push_back(std::move(F));
    if (comp()) note_wait();
  }
  // every batch in flight finished and committed (shrink, the destructor: no copy may still write a slot then)
  void fill_drain() {
    const zrt::WhyDefault why_("expert cache: fill");  // (ARC_LAUNCH_STATS: its waits and cuts by cause)
    for (const Fill& F : fills_) zrt::event_wait(F.done);  // (guarded, as fill_commit_at)
    fill_commit();
  }
  // the pool's slots that batches in flight hold
  int fill_held(const Pool& P) const {
    int held = 0;
    for (const Fill& F : fills_)
      if (&pools[pool_of[F.layer]] == &P) held += (int)F.ent.size();
    return held;
  }
  // the finished batches' experts entered as cached (most recent), the compute list waiting on their events first
  void fill_commit() {
    while (!fills_.empty() && zeEventHostSynchronize(fills_.front().done, 0) == ZE_RESULT_SUCCESS)  // (timeout 0: a query)
      commit_front();
  }
  // At layer l of token tok, the batches queued at layers <= l of earlier tokens, waited for (ARC_XCPU, 2026-11-21:
  // results the same run to run). Committing whatever had finished (fill_commit, a query) made which experts the CPU
  // takes depend on the copies' timing, so a temp-0 output could differ between runs; now a token's split depends only
  // on the tokens before it. The batches are queued in (token, layer) order, each one at least a token old when its
  // layer comes again: the wait is for copies that have nearly always finished
  void fill_commit_at(int l, uint64_t tok) {
    const zrt::WhyDefault why_("expert cache: fill commit");  // (ARC_LAUNCH_STATS: its waits and cuts by cause)
    ens_l_ = l;  // (ARC_XCPU: the layer that starts; its CPU experts read their tier records, which tier_evict leaves)
    while (!fills_.empty() && fills_.front().tok < tok && fills_.front().layer <= l) {
      zrt::event_wait(fills_.front().done);  // (guarded: a split model's abort ends it, the Researcher's review)
      commit_front();
    }
  }
  void commit_front() {
    const zrt::WhyDefault why_("expert cache: fill commit");  // (ARC_LAUNCH_STATS: its waits and cuts by cause)
    {
      Fill& F = fills_.front();
      ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), nullptr, 1, &F.done));
      // (complement mode, the batch's copies done: its demotions enter the tier, and the experts it copied leave it,
      //  their records free: the cache holds them now, whether through this batch or ensure)
      for (const Demo& d : F.dem) tier_publish(d.l, d.e, d.rec);
      // (not while a prefetch may still copy out of the record: a running deep prefetch's thread, or a plain
      //  prefetch's sources kept for its layer's ensure(); a record given back there could take a demotion first)
      if (comp())
        for (size_t j = 0; j < F.ent.size(); ++j) {
          const int key = F.ent[j].first, l = key / NE, e = key % NE;
          if (pf_.joinable()) break;
          const int h = l % 2;
          if (stage_layer[h] == l && std::find(stage_e[h].begin(), stage_e[h].end(), e) != stage_e[h].end()) continue;
          if (st.ram_src(l, e) == F.src[j])
            if (char* r = st.unhook(l, e)) st.give_back(st.layers[l].rec, r), ++st.comp_reused;
        }
      for (auto [key, s] : F.ent) {
        Pool& P = pools[pool_of[key / NE]];
        fill_pend_[key] = 0;
        if (where[key] >= 0) {  // (cached meanwhile by ensure, a prompt's miss: this slot goes back free)
          P.key[s] = -1;
          push_back(P, s);
          ++fills_dropped;
          continue;
        }
        P.key[s] = key;
        where[key] = s;
        push_front(P, s);
        xaddr[key] = (uint64_t)P.addr[s];
        ++fills_done;
      }
      fills_.pop_front();
    }
  }

  // ---- the RAM tier as this cache's complement (ExpertStore::complement, ARC_XTIER_COMP, issue #133; the default
  // wherever there is a tier since 2026-12-04, =0 the old tier). Each list
  // that overwrites a slot first copies the expert it held into a tier record (demote; a copy within the machine, no
  // SSD read), and an expert taken from the tier leaves it, its record free. A record is reused only where nothing can
  // still read it: on the compute list (ensure), whose copies run in order, at once; elsewhere once the host has
  // waited for that list (settle_imm, join, commit_front), each at a fixed point, so the tier's contents follow the
  // calls only, never the GPU's timing. Not for a record ARC_XCPU's fill may still read (fill_pend_)
  std::vector<Demo> tc_dem_;                             // (ensure's demotions, in the tier after tc_ev_)
  std::vector<std::pair<uint64_t, char*>> tc_free_;      // (records ensure's copies read last, free after tc_ev_)
  ze_event_pool_handle_t tc_pool_ = nullptr;
  ze_event_handle_t tc_ev_ = nullptr;
  bool tc_live_ = false;                                 // (tc_ev_ appended, not waited for yet)
  // 1-token ensure() copy-engine sync (per staging half h = l % 2): signalled on zrt::copy_list() once a layer's
  // demotions and miss copies finish, waited on by zrt::imm() (device scope: cache invalidation) before the missed
  // experts' kernels run, and by wait_ens(h) before stage[h] is reused or freed.
  ze_event_pool_handle_t ens_pool_ = nullptr;
  ze_event_handle_t ens_ev_[2] = {nullptr, nullptr};
  bool ens_ev_live_[2] = {false, false};
  void wait_ens(int h) {
    if (h < 0 || h > 1 || !ens_ev_live_[h]) return;
    if (zeEventHostSynchronize(ens_ev_[h], 0) != ZE_RESULT_SUCCESS) zrt::event_wait(ens_ev_[h]);
    ens_ev_live_[h] = false;
  }
  ze_event_handle_t ensure_event(int h) {
    if (!ens_pool_) {
      ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, 2};
      ZE_CHECK(zeEventPoolCreate(zc, &pd, 1, &zrt::D().dev, &ens_pool_));
      for (uint32_t k = 0; k < 2; ++k) {
        ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, k, 0x4 /* signal: host scope */, 0x2 /* wait: device scope */};
        ZE_CHECK(zeEventCreate(ens_pool_, &ed, &ens_ev_[k]));
      }
    }
    return ens_ev_[h & 1];
  }
  std::vector<Demo> pf_dem_;                             // (a deep prefetch's demotions, in the tier at join())
  // (issue #133: the bytes of tier records waiting now, published or given back later; their peak for the end line.
  //  Since 2026-12-08 also the peak of the freed ones alone: a demotion's record holds its expert while its copy runs,
  //  room the complement uses; a record freed and not yet given back holds none. StealthDrifter's B580 showed 0.39 GB
  //  waiting at most, both kinds together)
  void note_wait() {
    uint64_t b = 0, fr = 0;
    for (const Demo& d : tc_dem_) b += st.tier_bytes(st.layers[d.l].rec);
    for (const Demo& d : pf_dem_) b += st.tier_bytes(st.layers[d.l].rec);
    for (const auto& f : tc_free_) fr += st.tier_bytes(f.first);
    for (const Fill& F : fills_)
      for (const Demo& d : F.dem) b += st.tier_bytes(st.layers[d.l].rec);
    b += fr;
    uint64_t p = st.comp_wait_peak.load();
    while (b > p && !st.comp_wait_peak.compare_exchange_weak(p, b)) {}
    p = st.comp_wait_free_peak.load();
    while (fr > p && !st.comp_wait_free_peak.compare_exchange_weak(p, fr)) {}
  }
  std::vector<std::pair<int, const void*>> pf_hits_;     // (its experts copied from the tier: left it at join())
  bool comp() const { return st.complement(); }
  bool fill_busy(size_t key) const { return !fill_pend_.empty() && fill_pend_[key]; }
  // the complement's own state dropped (the destructor, after its sync; init): nothing waits on tc_ev_ after, and
  // tier_evict meets no entry of an old tier. The records listed go with the store, which frees every record it made
  void comp_reset() {
    tc_live_ = false;
    tc_dem_.clear(), tc_free_.clear(), pf_dem_.clear(), pf_hits_.clear(), tq_.clear();
    ram_seen_.assign(ram_seen_.size(), 0);
  }
  // ensure's demotions and freed records settled: the host waits for the compute list to pass them (it has, nearly
  // always: they were queued before the layers that came since), then they enter the tier / become free
  void settle_imm() {
    if (!tc_live_) return;
    if (zeEventHostSynchronize(tc_ev_, 0) != ZE_RESULT_SUCCESS) zrt::event_wait(tc_ev_);  // (guarded, as fill_commit_at)
    tc_live_ = false;
    for (const Demo& d : tc_dem_) tier_publish(d.l, d.e, d.rec);
    for (auto& [rec, p] : tc_free_) st.give_back(rec, p);
    tc_dem_.clear(), tc_free_.clear();
  }
  // the deep prefetch's thread has finished every copy (join): its demotions enter the tier, and the experts it
  // copied from the tier leave it, their records free
  void settle_pf(bool ok) {
    if (ok) {
      for (const Demo& d : pf_dem_) tier_publish(d.l, d.e, d.rec);
      for (auto& [key, src] : pf_hits_) {
        const int l = key / NE, e = key % NE;
        if (fill_busy((size_t)key) || st.ram_src(l, e) != src) continue;
        if (char* r = st.unhook(l, e)) st.give_back(st.layers[l].rec, r), ++st.comp_reused;
      }
    }
    // (a failed prefetch: its copies may not have run; the records are left unused rather than risk a late write)
    pf_dem_.clear(), pf_hits_.clear();
  }
  // (complement mode: the tier full, a demotion takes the record of the expert demoted longest ago: an exclusive
  //  two-level LRU. Without it a full tier kept what it had, and with the cache and the tier short of every expert the
  //  SSD read the rest again and again (bench/xtrace_sim --tier: the 35B, a 22 % cache and a 50 % tier, 3,287 SSD
  //  reads in the trace's second half, 418 with it). tq_: the published records, oldest first; an entry whose key no
  //  longer has that record (taken by the cache, or evicted) is dropped when met. Never taken: a record something may
  //  still read: a pending fill's source (fill_busy), a plain prefetch's staged expert, a running deep prefetch's layer
  //  (its thread reads the tier), the layer ensure() serves now (ARC_XCPU's CPU reads its records) and the one before)
  std::list<std::pair<int, char*>> tq_;
  int ens_l_ = -1;  // (the layer of the latest ensure())
  std::atomic<bool> prompt_now_{false};  // (the latest ensure() served a prompt chunk: demote's scan rule, below)
  static bool tier_scan() {
    static const bool on = !getenv("ARC_XTIER_SCAN") || atoi(getenv("ARC_XTIER_SCAN")) != 0;
    return on;
  }
  void tier_publish(int l, int e, char* rec) {
    if (!st.publish(l, e, rec)) return;
    const size_t key = (size_t)l * NE + e;
    if (key < ram_seen_.size()) ram_seen_[key] = 0;
    tq_.push_back({(int)key, rec});
    if (tq_.size() > 2 * (size_t)NL * NE)  // (stale entries swept now and then: the list stays near the tier's size)
      for (auto it = tq_.begin(); it != tq_.end();)
        it = st.ram_src(it->first / NE, it->first % NE) == it->second ? std::next(it) : tq_.erase(it);
  }
  // (first the oldest of the same size (the same slot, where the sizes share one: any record, ExpertStore::tier_bytes),
  //  its record taken whole, as before; none of that size to take (a file with
  //  records of several sizes, issue #133, 2026-12-08): the oldest of any size, each record freed into the free space
  //  around it (ExpertStore::give_back, zero/tier_free.h) until a range holds rec, at most 64)
  char* tier_evict(uint64_t rec) {
    for (int pass = 0; pass < 2; ++pass) {
      int scanned = 0, freed = 0;
      for (auto it = tq_.begin(); it != tq_.end() && scanned < 4096 && freed < 64;) {
        const int key = it->first, l = key / NE, e = key % NE;
        if (st.ram_src(l, e) != it->second) { it = tq_.erase(it); continue; }
        ++scanned;
        const int h = l % 2;
        const bool staged = stage_layer[h] == l && std::find(stage_e[h].begin(), stage_e[h].end(), e) != stage_e[h].end();
        if ((pass == 0 && st.tier_bytes(st.layers[l].rec) != st.tier_bytes(rec)) || l == ens_l_ || l == last_l || (pf_.joinable() && l == pf_layer_) ||
            fill_busy((size_t)key) || staged) {
          ++it;
          continue;
        }
        it = tq_.erase(it);
        if (char* r = st.unhook(l, e)) {
          ++st.comp_evicted;
          if (pass == 0) return r;
          st.give_back(st.layers[l].rec, r);
          ++freed;
          if (char* d = st.comp_new(rec)) return d;
        }
      }
    }
    return nullptr;
  }
  // a record for a demotion of expert key off slot address src, copied on list `cl`: pushed to `out`; false: none
  bool demote(int key, const void* src, ze_command_list_handle_t cl, std::vector<Demo>& out,
              std::map<uint64_t, std::vector<char*>>* chain = nullptr) {
    const int l = key / NE, e = key % NE;
    if (st.ram_src(l, e)) return false;  // (in the tier already)
    const uint64_t rec = st.layers[l].rec;
    char* d = nullptr;
    if (chain) {
      auto it = chain->find(st.tier_bytes(rec));  // (keyed by the bytes in the tier: a slot fits any record)
      if (it != chain->end() && !it->second.empty()) d = it->second.back(), it->second.pop_back();
    }
    if (!d) d = st.comp_new(rec);
    // (a prompt chunk with the tier full: the demotion is dropped, no older record evicted for it (#123, 2026-12-09).
    //  A chunk sweeps the layers in order and touches nearly every expert, so evicting the record demoted longest ago
    //  took exactly what the next chunk needed: a B580 Qwen3.6 35B read ~7x the shortfall a pass. bench/xtrace_sim
    //  --tier, the laptop's trace of the 35B (15K-token prompt in chunks of 2,048, 256 tokens), a 22 % cache and a 63 %
    //  tier: SSD reads 17,398 -> 10,242, the prompt's 16,300 -> 8,988, the generation's second half 338 -> 298.
    //  Generation keeps evicting oldest first. ARC_XTIER_SCAN=0: evict on prompts too, as before)
    if (!d && prompt_now_.load(std::memory_order_relaxed) && tier_scan()) { ++st.comp_scan; return false; }
    if (!d) d = tier_evict(rec);
    if (!d) { ++st.comp_lost; return false; }
    ZE_CHECK(zeCommandListAppendMemoryCopy(cl, d, src, rec, nullptr, 0, nullptr));
    out.push_back({l, e, d});
    ++st.comp_demoted;
    return true;
  }

  // ---- prefetch: up to S experts of layer X not in the cache, into stage[X % 2], on a thread
  std::thread pf_;
  std::vector<ExpertStore::Req> pf_reqs_;
  int pf_half_ = 0;  // (the staging half of the plain prefetch on the thread)
  double pf_ms_ = 0;
  int pf_layer_ = -1;  // the layer a deep prefetch is filling (-1: none)
  std::string pf_err_;  // a prefetch's error (the read failed): join() drops what it read and throws it
  int pf_wait_[2] = {-1, -1};  // per staging half: the layer whose copies the main list still has to wait for
  void join() {
    if (!pf_.joinable()) return;
    const auto t0 = std::chrono::steady_clock::now();
    ra_stop_.store(true, std::memory_order_relaxed);  // (a read-ahead ends after its record in flight, read_ahead)
    pf_.join();
    const double w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    wait_ms += w;
    read_ms += pf_ms_;
    if (ra_h_ >= 0) {  // (the read-ahead's records, read: staged for the next ensure() of its layer)
      ra_wait_ms += w;
      ra_read += ra_e_.size();
      stage_e[ra_h_] = std::move(ra_e_);
      stage_src[ra_h_] = std::move(ra_src_);
      ra_e_.clear(), ra_src_.clear();
      ra_h_ = -1;
    }
    const int X = pf_layer_;
    pf_layer_ = -1;
    settle_pf(pf_err_.empty());  // (complement mode: the thread's copies are done, list_wait)
    if (!pf_err_.empty()) {
      const std::string e = std::move(pf_err_);
      pf_err_.clear();
      drop_prefetch(X);
      throw std::runtime_error(e);
    }
  }
  // after a failed prefetch: a deep one's slots of layer X hold no valid records (they become free slots); a plain
  // one's staging holds none either
  void drop_prefetch(int X) {
    if (X >= 0 && pool_of[X] >= 0) {
      Pool& P = pools[pool_of[X]];
      for (int s = 0; s < P.used; ++s)
        if (P.key[s] >= 0 && P.key[s] / NE == X && fresh_[P.key[s]]) where[P.key[s]] = -1, fresh_[P.key[s]] = 0, P.key[s] = -1;
    }
    if (X < 0) stage_layer[0] = stage_layer[1] = -1;
  }
  // Deep prefetch (prompts; ARC_XCOPY=0: off): EVERY missing expert of layer X gets its slot now and is read on a
  // thread through stage[X % 2] in rounds of S / 2 records, each round copied into the slots on a second command list
  // (zrt::copy_list, the copy engine) while the GPU runs the current layer's kernels; ensure(X) waits for it, then
  // every expert of X is a hit. Safe without locks: the thread only reads the file and appends copies, the slots and
  // the LRU lists are set here on the caller's thread; the victims never hold an expert of the current layer (its
  // kernels are the only ones that can still run: ensure() of the current layer came after a blocking read of its
  // routing) or of X; ensure() of the current layer's next chunks while it runs skips X's slots and its own hits when
  // it needs victims (else it waits for the prefetch). The slots go to the back of the list (as the prompt's misses,
  // see ensure), and the half X % 2 is not the current layer's.
  // Flash Next (23 % of its experts cached), prompt in 2048-token chunks: 4096 tokens 107 -> 166 tok/s, 9000 tokens
  // 116.9 -> 144.5 tok/s, logits bit for bit the same.
  static bool deep_on() {
    static const bool d = !(getenv("ARC_XCOPY") && atoi(getenv("ARC_XCOPY")) == 0);
    return d;
  }
  // (1-token ensure() copy-engine overlap: discrete GPUs with a dedicated copy engine only;
  //  ARC_XCOPY=0, iGPUs, and GPUs without a copy engine keep the immediate-list path unchanged)
  static bool copy_overlap_on() {
    return deep_on() && !zrt::integrated() && zrt::has_copy_engine();
  }
  void prefetch_deep(int X) {
    const zrt::WhyDefault why_("expert cache: prefetch");  // (ARC_LAUNCH_STATS: its waits and cuts by cause)
    if (pf_.joinable()) {
      if (pf_layer_ == X) return;  // (layer-major prompts: started for an earlier chunk)
      join();
    }
    if (X < 0 || X >= NL || pool_of[X] < 0) return;
    // (complement mode: the earlier ensure()'s demotions into the tier first, so the thread's reads below find the same
    //  records every run: else one of X's experts evicted there entered the tier, or not, by the time the thread read)
    settle_imm();
    fill_drain();  // (a prompt's, as in ensure(): X's pending experts are cached, their slots back in the list)
    Pool& P = pools[pool_of[X]];
    const int cur = last_l;
    // (with the current layer in the same pool, X keeps to P.n - NE slots: the current layer's next chunks need up
    // to NE of their own, else they wait for this prefetch and take its experts back out)
    int room = P.n;
    if (cur >= 0 && pool_of[cur] == pool_of[X]) {
      room = P.n - nloc();
      for (int e = lo_; e < hi_; ++e) room -= where[(size_t)X * NE + e] >= 0;
    }
    std::vector<std::pair<int, char*>> todo;  // (expert, slot address)
    std::vector<std::pair<int, char*>> victims;  // (complement mode: the experts these slots held, demoted below)
    for (int e = lo_; e < hi_ && (int)todo.size() < room; ++e) {
      const size_t key = (size_t)X * NE + e;
      if (where[key] >= 0) continue;
      int sl;
      if (P.used < P.n) {
        sl = P.used++;
      } else {
        sl = P.tail;
        while (sl >= 0 && P.key[sl] >= 0 && (P.key[sl] / NE == cur || P.key[sl] / NE == X)) sl = P.prev[sl];
        if (sl < 0) break;  // (no slot outside the two layers: the rest is read by ensure)
        unlink(P, sl);
        if (P.key[sl] >= 0) {
          if (comp()) victims.push_back({P.key[sl], P.addr[sl]});
          where[P.key[sl]] = -1, fresh_[P.key[sl]] = 0;
        }
      }
      P.key[sl] = (int)key;
      where[key] = sl;
      push_back(P, sl);  // (as the prompt's misses in ensure: see there)
      xaddr[key] = (uint64_t)P.addr[sl];
      fresh_[key] = 1;
      seg.enter(key);
      todo.push_back({e, P.addr[sl]});
    }
    if (todo.empty()) return;
    pf_reads += todo.size();
    const int h = X % 2;
    wait_ens(0);
    wait_ens(1);
    stage_layer[h] = -1;
    pf_layer_ = X;
    ze_command_list_handle_t cc = zrt::copy_list();
    // (the event of this half: reused two layers later, when the main list has passed its wait; see ensure)
    ze_event_handle_t ev = zrt::copy_event(h);
    ze_event_handle_t pev[2] = {zrt::copy_event(2), zrt::copy_event(3)};
    ZE_CHECK(zeEventHostReset(ev));
    pf_wait_[h] = X;
    if (!comp()) {  // (their RAM tier records taken here, in order: the thread takes none, ExpertStore::reserve)
      std::vector<int> es;
      for (const auto& t : todo) es.push_back(t.first);
      st.reserve(X, es);
    }
    // (the layer's record, not the pool's padded slot: a source in the RAM tier holds only the record)
    const uint64_t rec = st.layers[X].rec;
    try {
    // (complement mode: the SSD's reads stay out of the tier; the experts these slots held go into it, copied out on
    //  the copy engine's list before the thread's copies overwrite the slots (in order on that list); in the tier at
    //  join(), when the thread has waited for the list. Inside the try: a failed copy or record signals the event)
    if (comp()) {
      for (auto& [k, a] : victims) demote(k, a, cc, pf_dem_);
      note_wait();
    }
    pf_hits_.clear();
    pf_ = std::thread([this, todo = std::move(todo), h, cc, rec, X, ev, pev, dev = &zrt::D(), guarded = zrt::tp_guarded,
                       comp_hits = comp()] {
      // (its GPU and that GPU's wait limits, as the thread that started it: a split model's copy engine that hangs
      //  ends this wait with an error instead of holding join() for good; one GPU waits as before, without a limit)
      zrt::cur = dev;
      zrt::tp_guarded = guarded;
      const auto t0 = std::chrono::steady_clock::now();
      std::vector<ExpertStore::Req> reqs;
      try {
      // rounds of S / 2 records through the two parts of the half, alternately: a round is read while the copy
      // engine copies the previous one out of the other part (events 2 / 3: that part's copies are done)
      const size_t R = std::max(1, S / 2);
      for (size_t b0 = 0, r = 0; b0 < todo.size(); b0 += R, ++r) {
        const int p = (int)(r & 1);
        ze_event_handle_t pe = pev[p];
        if (r >= 2) zrt::event_wait(pe);
        ZE_CHECK(zeEventHostReset(pe));
        char* base = stage[h] + (size_t)p * R * stage_rec;
        const size_t b1 = std::min(todo.size(), b0 + R);
        reqs.clear();
        for (size_t j = b0; j < b1; ++j) reqs.push_back({X, todo[j].first, base + (j - b0) * stage_rec});
        st.read(reqs, 1, false, false);  // (no new tier records on this thread: reserved above)
        for (size_t j = b0; j < b1; ++j) {
          ZE_CHECK(zeCommandListAppendMemoryCopy(cc, todo[j].second, reqs[j - b0].src, rec, nullptr, 0, nullptr));
          // (complement mode: copied from the tier, so it leaves the tier at join(), once this list has run)
          if (comp_hits && reqs[j - b0].src != reqs[j - b0].dst) pf_hits_.push_back({X * NE + todo[j].first, reqs[j - b0].src});
        }
        ZE_CHECK(zeCommandListAppendBarrier(cc, pe, 0, nullptr));
      }
      ZE_CHECK(zeCommandListAppendBarrier(cc, ev, 0, nullptr));  // (signalled once every copy above is done)
      zrt::list_wait(cc);
      } catch (const std::exception& e) {  // (the main list must not wait for the event forever; join() throws)
        pf_err_ = std::string("expert prefetch: ") + e.what();
        try { zrt::list_wait(cc); } catch (const std::exception&) {}  // (a GPU that hangs: its copies may still run)
        zeEventHostSignal(ev);
      }
      pf_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    });
    } catch (const std::exception&) {  // (no thread: nothing waits for the event; ensure() reads X itself)
      zeEventHostSignal(ev);
      pf_wait_[h] = -1;
      pf_layer_ = -1;
      drop_prefetch(X);
      settle_pf(false);  // (complement mode: its demotions not waited for, their records left unused)
    }
  }
  // (the staging half of X is free: the copies out of it were queued before the sync of the current layer)
  // tokens: how many go through X before the layer after it. A deep prefetch reads every missing expert of X, so it
  // waits for enough of them (ARC_XDEEP_MIN, else deep_min, the engine's choice: 2048 but where a GPU kind's default
  // turns it off) that nearly all get used: 808 tokens (8080 routes over 512 experts) left about a quarter of the
  // experts it read unused.
  int deep_min = 2048;
  void prefetch(int X, int tokens) {
    static const int env = getenv("ARC_XDEEP_MIN") ? atoi(getenv("ARC_XDEEP_MIN")) : -1;
    if (deep_on() && last_l >= 0 && tokens >= (env >= 0 ? env : deep_min)) { prefetch_deep(X); return; }
    join();
    if (X < 0 || X >= NL || pool_of[X] < 0) return;
    const int h = X % 2;
    if (stage_layer[h] == X) return;  // (layer-major prompts: already prefetched for an earlier chunk)
    wait_ens(h);
    stage_layer[h] = X;
    stage_ra[h] = false;
    stage_e[h].clear();
    stage_src[h].clear();
    pf_half_ = h;
    pf_reqs_.clear();
    for (int e = lo_; e < hi_ && (int)stage_e[h].size() < S; ++e) {
      if (where[(size_t)X * NE + e] >= 0) continue;
      pf_reqs_.push_back({X, e, stage[h] + stage_e[h].size() * stage_rec});
      stage_e[h].push_back(e);
    }
    if (pf_reqs_.empty()) return;
    pf_reads += pf_reqs_.size();
    if (!comp()) st.reserve(X, stage_e[h]);  // (their RAM tier records taken here, in order: the thread takes none)
    start_read();
  }
  // the reads of pf_reqs_ on the prefetch thread (an error goes to join(), not std::terminate); no thread: none
  void start_read() {
    try {
      pf_ = std::thread([this] {
        const auto t0 = std::chrono::steady_clock::now();
        try {
          st.read(pf_reqs_, 0, false, false);  // (the tier records reserved by prefetch(), none taken here)
          for (const auto& r : pf_reqs_) stage_src[pf_half_].push_back(r.src);
        } catch (const std::exception& e) {
          pf_err_ = std::string("expert prefetch: ") + e.what();
        }
        pf_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      });
    } catch (const std::exception&) {  // (no thread: std::system_error, or std::bad_alloc)
      drop_prefetch(-1);
    }
  }
  // ---- one token's read-ahead (ARC_XPREDICT=1, engine_stream.h xpredict_*, 2026-12-07): the experts `es` of layer X
  //      that a prediction ranks first (most likely first), not cached, read on the prefetch thread into stage[X % 2]
  //      as prefetch() does: staging only. No slot is taken and nothing is evicted; ensure(X) copies a staged record
  //      only when the routing chose its expert (its `pre` list), and drops the rest. The routing is not read or
  //      changed. A batch of records at a time (ARC_XPREDICT_BATCH, 2): join() (ensure's first step) stops it
  //      after the batch in flight, so the real misses' reads wait at most for that batch (ra_wait_ms). A tier hit is copied into staging (to_dst), so
  //      no tier record is read after the thread; SSD reads do not enter the tier (keep false), so a wrong guess
  //      leaves the tier as it was. A failed read ends the read-ahead without an error: ensure() reads the expert
  //      itself and reports a lasting failure. Called after ensure() of the layer before X, whose copies out of
  //      stage[X % 2] (two layers back) were queued before that layer's routing read waited for the queue.
  std::atomic<bool> ra_stop_{false};
  int ra_h_ = -1;                       // (the staging half a running read-ahead fills; -1: none)
  std::vector<int> ra_e_;               // (its experts read so far, in stage order: moved to stage_e at join)
  std::vector<const void*> ra_src_;     // (their records)
  uint64_t ra_issued = 0, ra_read = 0;  // (records asked for, read)
  std::atomic<uint64_t> ra_bytes{0};    // (their bytes, by the thread)
  uint64_t ra_used = 0;                 // (records ensure() took from it: the misses it caught)
  double ra_wait_ms = 0;                // (ensure's waits for a read-ahead to stop)
  void read_ahead(int X, const std::vector<int>& es) {
    join();
    if (X < 0 || X >= NL || pool_of[X] < 0) return;
    const int h = X % 2;
    wait_ens(h);
    stage_e[h].clear();
    stage_src[h].clear();
    pf_reqs_.clear();
    for (int e : es) {
      if (e < lo_ || e >= hi_ || where[(size_t)X * NE + e] >= 0 || (int)pf_reqs_.size() >= S) continue;
      pf_reqs_.push_back({X, e, stage[h] + pf_reqs_.size() * stage_rec});
    }
    if (pf_reqs_.empty()) { stage_layer[h] = -1; return; }
    stage_layer[h] = X;
    stage_ra[h] = true;
    ra_issued += pf_reqs_.size();
    ra_h_ = h;
    ra_e_.clear(), ra_src_.clear();
    ra_stop_.store(false, std::memory_order_relaxed);
    const uint64_t rec = st.layers[X].rec;
    try {
      // (ARC_XPREDICT_BATCH=n records read together, in parallel at the SSD's queue depth as ensure() reads its
      //  misses; the stop is checked between batches. 2 by default: the 35B at 4 GB, cold, gained +5.1 % with 1,
      //  +10.1 % with 2, +9.6 % with 4, +8.0 % with 8; 2 wasted the fewest reads of the three (2026-12-07))
      static const size_t batch = getenv("ARC_XPREDICT_BATCH") ? std::max(1, atoi(getenv("ARC_XPREDICT_BATCH"))) : 2;
      pf_ = std::thread([this, rec] {
        const auto t0 = std::chrono::steady_clock::now();
        try {
          for (size_t i = 0; i < pf_reqs_.size() && !ra_stop_.load(std::memory_order_relaxed); i += batch) {
            std::vector<ExpertStore::Req> part(pf_reqs_.begin() + i, pf_reqs_.begin() + std::min(pf_reqs_.size(), i + batch));
            st.read(part, 0, true, false);
            for (const auto& r : part) {
              ra_e_.push_back(r.expert);
              ra_src_.push_back(r.src);
              ra_bytes += rec;
            }
          }
        } catch (const std::exception&) {  // (speculative: what was read is kept, the rest ensure() reads itself)
        }
        pf_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      });
    } catch (const std::exception&) {  // (no thread: nothing staged)
      ra_h_ = -1;
      stage_layer[h] = -1;
    }
  }

  // Makes the experts `ids` (any order, repeats allowed) of layer l readable by the kernels; prompt = a prompt chunk.
  // dummy_rest: also point the layer's other experts at valid memory (the prompt GEMM decodes whole expert groups).
  // expert e of layer l is in the cache: its record's address goes to xaddr (where a prompt chunk's GEMM may have left
  // a dummy one) and it stays there through the next ensure() of this layer, which takes the hits first
  bool cached(int l, int e) {
    if (e < 0 || e >= NE) return false;
    const int s = where[(size_t)l * NE + e];
    if (s < 0) return false;
    xaddr[(size_t)l * NE + e] = (uint64_t)pools[pool_of[l]].addr[s];
    return true;
  }
  // ARC_XTRACE=file (diagnostics): every ensure() call appended to the file, for replaying cache policies offline
  // (bench/xtrace_sim.cpp). Per process run: a header (magic, NL, NE, pools; per pool its slots and its keys in LRU
  // order, most recent first; then the layer -> pool map), then per call: layer, prompt flag, n, the n expert ids.
  FILE* trace_ = nullptr;
  bool trace_tried_ = false;
  void trace_ensure(int l, const int* ids, size_t n, bool prompt) {
    if (!trace_tried_) {
      trace_tried_ = true;
      const char* p = getenv("ARC_XTRACE");
      if (!p || !*p) return;
      // (a split model's shards: a file each, "<file>.1" ...; one file interleaved their headers and records)
      static std::atomic<int> nth{0};
      const int k = nth++;
      trace_ = fopen(k ? (std::string(p) + "." + std::to_string(k)).c_str() : p, "ab");
      if (!trace_) return;
      const int hdr[4] = {0x58545231, NL, NE, (int)pools.size()};
      fwrite(hdr, 4, 4, trace_);
      for (auto& P : pools) {
        std::vector<int> keys;
        for (int s = P.head; s >= 0; s = P.next[s]) keys.push_back(P.key[s]);
        const int h2[2] = {P.n, (int)keys.size()};
        fwrite(h2, 4, 2, trace_);
        fwrite(keys.data(), 4, keys.size(), trace_);
      }
      fwrite(pool_of.data(), 4, pool_of.size(), trace_);
    }
    if (!trace_) return;
    const int r[3] = {l, prompt ? 1 : 0, (int)n};
    fwrite(r, 4, 3, trace_);
    fwrite(ids, 4, n, trace_);
  }
  // ARC_XHIST=1 (diagnostics, 2026-11-21, QUEUE "a CPU share of the thinly routed missing experts"): for each prompt
  // chunk's layer, the experts that were not in the cache when it began (read on demand, or by the deep prefetch for
  // it: fresh_), counted by how many of the chunk's tokens route to them, with their bytes. Printed with
  // expert_stats. Reads only what ensure() reads; changes nothing
  static constexpr int kXhB = 9;  // (buckets: 1, 2, 3-4, 5-8, 9-16, 17-32, 33-64, 65-128, 129+ tokens)
  uint64_t xhist_n[kXhB] = {}, xhist_bytes[kXhB] = {};
  static bool xhist_on() {
    static const bool on = getenv("ARC_XHIST") && atoi(getenv("ARC_XHIST")) != 0;
    return on;
  }
  void xhist_add(int l, const int* ids, size_t n) {
    static thread_local std::vector<int> cnt;
    cnt.assign(NE, 0);
    for (size_t i = 0; i < n; ++i)
      if (ids[i] >= 0 && ids[i] < NE && mine(ids[i])) ++cnt[ids[i]];
    for (int e = 0; e < NE; ++e) {
      if (!cnt[e]) continue;
      const size_t key = (size_t)l * NE + e;
      if (where[key] >= 0 && !fresh_[key]) continue;  // (in the cache before this chunk's layer)
      int b = 0;
      for (int c = cnt[e] - 1; c > 0 && b < kXhB - 1; c >>= 1) ++b;
      ++xhist_n[b];
      xhist_bytes[b] += lrec[l];
    }
  }
  std::string xhist_line() const {
    if (!xhist_on()) return "";
    static const char* lab[kXhB] = {"1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", "65-128", "129+"};
    std::string r = "prompt misses by tokens an expert (ARC_XHIST):";
    char b[64];
    for (int i = 0; i < kXhB; ++i) {
      snprintf(b, sizeof b, " %s: %llu (%.2f GB)%s", lab[i], (unsigned long long)xhist_n[i], xhist_bytes[i] / 1e9,
               i + 1 < kXhB ? " |" : "");
      r += b;
    }
    return r;
  }
  // (keep_front, set by the engine before an ensure(): this layer runs again later in the same forward, so a prompt's
  //  experts of it go to the front of the list like generation's, not to the back. Inkling's loop runs layers 6-17
  //  three times a chunk; at the back, the later layers of a pass took them before the next pass came back to them.
  //  I1.7 step 2; false for every other model, so their order is as before)
  bool keep_front = false;
  void ensure(int l, const int* ids, size_t n, bool prompt, bool dummy_rest) {
    const zrt::WhyDefault why_("expert cache: ensure");  // (ARC_LAUNCH_STATS: its waits and cuts by cause)
    trace_ensure(l, ids, n, prompt);
    ens_l_ = l;  // (complement mode: tier_evict leaves this layer's records alone)
    prompt_now_.store(prompt, std::memory_order_relaxed);
    // (a deep prefetch of another layer keeps running, unless it uses this layer's staging half)
    if (pf_layer_ < 0 || pf_layer_ == l || pf_layer_ % 2 == l % 2) join();
    const int busy = pf_.joinable() ? pf_layer_ : -1;
    if (pf_wait_[l % 2] == l) {  // (this layer's experts came through the copy list: the kernels wait for its event)
      ze_event_handle_t ev = zrt::copy_event(l % 2);
      ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), nullptr, 1, &ev));
      pf_wait_[l % 2] = -1;
    }
    Pool& P = pools[pool_of[l]];
    // (before the experts are looked up: one committed later would be read into a second slot)
    if (commit_fills_first(prompt, fills_.size(), fill_held(P), P.n, std::min(n, (size_t)nloc()))) fill_drain();
    uint64_t* xa = xaddr + (size_t)l * NE;
    const int h = l % 2;
    static thread_local std::vector<uint8_t> seen;
    static thread_local std::vector<int> miss;
    seen.assign(NE, 0);
    miss.clear();
    if (prompt && xhist_on()) xhist_add(l, ids, n);
    // hits first, to the front (the victims below skip this call's experts anyway); a prompt's experts that a deep
    // prefetch read stay at the back, as its misses go there: a prompt walks the layers in turn, and an LRU list that
    // takes every new expert to the front then loses the next layers' experts each time (Qwen3.6 35B, 97 % cached:
    // 7637 records read for a 9000-token prompt instead of 846). The same for what a layer-major segment brought in,
    // until it ends: SegmentOrder
    const bool xh_hyb = !prompt && !dummy_rest && xhost_hyb();
    if (xh_hyb) settle_imm();
    for (size_t i = 0; i < n; ++i) {
      const int e = ids[i];
      if (!mine(e) || seen[e]) continue;
      seen[e] = 1;
      const int s = where[(size_t)l * NE + e];
      if (s < 0) {
        if (xh_hyb) {
          const size_t key = (size_t)l * NE + e;
          if (!fill_busy(key)) {
            if (const void* rm = st.ram_src(l, e)) {
              if (!ram_seen_[key]) {
                ram_seen_[key] = 1;
                ++misses;
                ++st.ram_hits;
                xa[e] = (uint64_t)rm;
                continue;
              }
              ram_seen_[key] = 0;
            }
          }
        }
        miss.push_back(e);
        continue;
      }
      if (prompt) ++p_hits; else ++hits;
      uint8_t& fr = fresh_[(size_t)l * NE + e];
      unlink(P, s);
      if (seg.back((size_t)l * NE + e, prompt, fr != 0, keep_front)) push_back(P, s); else push_front(P, s);
      fr = 0;
      xa[e] = (uint64_t)P.addr[s];
    }
    if (prompt) p_reads += miss.size(); else misses += miss.size();
    // (complement mode: the earlier calls' demotions and freed records settled first, at this fixed point; the slots'
    //  old experts (vkey: slot, key), demoted just before their slots are written; the records this call's copies
    //  take from the tier, reused for its later demotions (in order on this list) and free after tc_ev_)
    const bool cm = comp() && !miss.empty();
    if (cm) settle_imm();
    // (1-token misses: copy on zrt::copy_list() so PCIe DMA overlaps with ARC_XSPLIT hits on the compute engine;
    //  ARC_XCOPY=0, iGPUs, and GPUs without a copy engine keep all copies on zrt::imm().
    //  Why the copy list needs no wait on the compute list before it writes a victim slot: both callers of a 1-token
    //  or verify ensure() (engine_moe.h, engine_stream.h stream_layer) read the routing first, a blocking read that
    //  flushes and syncs the compute list (clEnqueueReadBuffer: zrt::sync). Queued on it from there: only this layer's
    //  hits (the split path), and a victim is never one of this layer's experts (skip below). Earlier layers, recorded
    //  batches and a verify pass's rows have all run.
    //  Why the tier records it reads stay intact until it ran: the host never writes a published record. Outside
    //  complement mode the tier only grows (read() with keep takes a new record, ram_take, and none is ever freed);
    //  in complement mode the SSD's reads stay out of it (into stage[h], wait_ens) and records are written only by
    //  demotions, GPU copies. A record copied here is unhooked (queue_copy) and given back only after tc_ev_, on
    //  copy_cl after the copies; one kept for a pending fill can be taken later, but its demotion is queued on
    //  copy_cl (in order), zrt::imm() or the fill list (after F.start on zrt::imm()), both behind the barrier on ev
    //  below)
    const bool use_copy = !prompt && !miss.empty() && copy_overlap_on();
    if (use_copy && pf_.joinable()) join();  // (copy_list() is single-threaded: no deep prefetch thread running)
    if (!miss.empty()) wait_ens(h);          // (ensure any prior copy out of stage[h] finished before reusing it)
    ze_command_list_handle_t copy_cl = use_copy ? zrt::copy_list() : nullptr;
    auto cl_copy = [&]() -> ze_command_list_handle_t { return use_copy ? copy_cl : zrt::imm(); };
    std::vector<std::pair<int, int>> vkey;
    std::map<uint64_t, std::vector<char*>> chain;
    // slots for the misses: never-used ones, then from the back of the list
    std::vector<int> slot(miss.size());
    size_t taken = 0;    // (slots taken for the misses so far)
    bool keyed = false;  // (the misses are entered as cached)
    size_t i0 = 0;
    std::vector<int> pre(NE, -1);  // expert -> staging record (prefetched)
    try {
    for (size_t i = 0; i < miss.size(); ++i) {
      int s;
      if (P.used < P.n) {
        s = P.used++;
      } else {
        // (skipping the experts being filled walks toward the front of the list, where this call's hits are: those
        // stay too; with neither left the deep prefetch is waited for and its experts can go)
        auto skip = [&](int t, int b) {
          return t >= 0 && P.key[t] >= 0 &&
                 ((b >= 0 && P.key[t] / NE == b) || (P.key[t] / NE == l && seen[P.key[t] % NE]));
        };
        s = P.tail;
        while (skip(s, busy)) s = P.prev[s];
        if (s < 0) {
          join();
          s = P.tail;
          while (skip(s, -1)) s = P.prev[s];
          // (issue #134: never seen on the laptop. P.n >= the layer's experts, so a victim always exists unless slots
          //  fell out of the list: those not in it, not taken by this call and not a pending fill's, go back to its
          //  end, and a line says how many; then the walk again)
          if (s < 0 && relink(P, slot.data(), taken)) {
            s = P.tail;
            while (skip(s, -1)) s = P.prev[s];
          }
          if (s < 0) {
            int inl = 0, mine_l = 0;
            for (int t = P.head; t >= 0 && inl <= P.n; t = P.next[t]) ++inl;
            for (int t = 0; t < P.used; ++t) mine_l += P.key[t] >= 0 && P.key[t] / NE == l && seen[P.key[t] % NE];
            throw std::runtime_error("expert cache: no free slot for layer " + std::to_string(l) + " (pool " +
                                     std::to_string(pool_of[l]) + ": " + std::to_string(P.n) + " slots, " +
                                     std::to_string(P.used) + " used, " + std::to_string(inl) + " in the list, " +
                                     std::to_string(mine_l) + " this layer's in use, " + std::to_string(taken) +
                                     " taken now, " + std::to_string(miss.size()) + " misses, " +
                                     std::to_string(fills_.size()) + " fills pending)");
          }
        }
        unlink(P, s);
        if (P.key[s] >= 0) {
          if (cm) vkey.push_back({s, P.key[s]});
          where[P.key[s]] = -1, fresh_[P.key[s]] = 0;
        }
      }
      slot[i] = s;
      taken = i + 1;
    }
    for (size_t i = 0; i < miss.size(); ++i) {
      const int e = miss[i], s = slot[i];
      const size_t key = (size_t)l * NE + e;
      P.key[s] = (int)key;
      where[key] = s;
      seg.enter(key);
      if (prompt && !keep_front) push_back(P, s); else push_front(P, s);
      xa[e] = (uint64_t)P.addr[s];
    }
    keyed = true;
    // records: the prefetched ones are in stage[h] already; the rest are read in rounds of up to S records (a round
    // after the first waits for the GPU to finish copying the previous one out of the staging half)
    if (stage_layer[h] == l)
      for (size_t r = 0; r < stage_e[h].size(); ++r) pre[stage_e[h][r]] = (int)r;
    bool first = true;
    while (i0 < miss.size()) {
      std::vector<ExpertStore::Req> reqs;
      struct Copy { int rec, slot, req; };  // (staging record, slot, its request this round or -1: prefetched)
      std::vector<Copy> copies;
      std::vector<uint8_t> used_rec(S, 0);
      if (first) {
        for (size_t i = 0; i < miss.size(); ++i)
          if (pre[miss[i]] >= 0) used_rec[pre[miss[i]]] = 1, ra_used += stage_ra[h];  // (a read-ahead's half only)
      } else {
        if (use_copy) zrt::list_wait(copy_cl);
        else zrt::sync();
        ++rounds;
      }
      int next_free = 0;
      size_t i = i0;
      for (; i < miss.size(); ++i) {
        const int e = miss[i];
        if (first && pre[e] >= 0) {
          copies.push_back({pre[e], slot[i], -1});
          continue;
        }
        while (next_free < S && used_rec[next_free]) ++next_free;
        if (next_free >= S) break;
        used_rec[next_free] = 1;
        copies.push_back({next_free, slot[i], (int)reqs.size()});
        reqs.push_back({l, e, stage[h] + (size_t)next_free * stage_rec});
      }
      // (the prefetched records past the round's end: still copied in this round)
      if (first)
        for (size_t j = i; j < miss.size(); ++j)
          if (pre[miss[j]] >= 0) copies.push_back({pre[miss[j]], slot[j], -1}), pre[miss[j]] = -2;
      auto demote_slot = [&](int sl) {
        if (!cm) return;
        for (auto& v : vkey)
          if (v.first == sl && v.second >= 0) {
            demote(v.second, P.addr[sl], cl_copy(), tc_dem_, &chain);
            v.second = -1;
          }
      };
      auto queue_copy = [&](const Copy& c, const void* src) {
        demote_slot(c.slot);
        ZE_CHECK(zeCommandListAppendMemoryCopy(cl_copy(), P.addr[c.slot], src, st.layers[l].rec, nullptr, 0, nullptr));
        if (cm) {  // (copied from the tier: the expert leaves it, its record free for this call's next demotions)
          const int e = P.key[c.slot] % NE;
          if (!fill_busy((size_t)l * NE + e) && src == st.ram_src(l, e))
            if (char* r = st.unhook(l, e)) chain[st.tier_bytes(st.layers[l].rec)].push_back(r), ++st.comp_reused;
        }
      };
      if (use_copy) {
        // (start prefetched, RAM-tier H2D copies and all D2H demotions on copy_cl BEFORE blocking on SSD reads, so
        //  Copy Engine DMA overlaps with both the GPU's hits kernels and CPU SSD I/O)
        std::vector<ExpertStore::Req> ssd_reqs;
        std::vector<size_t> ssd_idx;
        for (size_t k = 0; k < copies.size(); ++k) {
          const Copy& c = copies[k];
          if (c.req < 0) {
            const void* src = (size_t)c.rec < stage_src[h].size() ? stage_src[h][c.rec] : stage[h] + (size_t)c.rec * stage_rec;
            queue_copy(c, src);
          } else if (const void* rm = st.ram_src(l, reqs[c.req].expert)) {
            ++st.ram_hits;
            queue_copy(c, rm);
          } else {
            ssd_idx.push_back(k);
            ssd_reqs.push_back(reqs[c.req]);
          }
        }
        if (cm && !ssd_reqs.empty())
          for (size_t k : ssd_idx) demote_slot(copies[k].slot);
        if (!ssd_reqs.empty()) {
          const auto t0 = std::chrono::steady_clock::now();
          st.read(ssd_reqs, 0, false, !comp());
          read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          for (size_t j = 0; j < ssd_idx.size(); ++j) queue_copy(copies[ssd_idx[j]], ssd_reqs[j].src);
        }
      } else {
        if (!reqs.empty()) {
          const auto t0 = std::chrono::steady_clock::now();
          st.read(reqs, 0, false, !comp());  // (complement mode: the SSD's reads stay out of the tier)
          read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        for (auto& c : copies) {
          const void* src = c.req >= 0 ? reqs[c.req].src
                            : (size_t)c.rec < stage_src[h].size() ? stage_src[h][c.rec] : stage[h] + (size_t)c.rec * stage_rec;
          queue_copy(c, src);
        }
      }
      // next round: the misses not done yet (skipping prefetched ones copied above)
      i0 = i;
      while (i0 < miss.size() && pre[miss[i0]] == -2) ++i0;
      if (first) {
        // compact: misses after i0 that were prefetched are done; drop them from the remaining list
        std::vector<int> m2, s2;
        for (size_t j = i0; j < miss.size(); ++j)
          if (pre[miss[j]] != -2) m2.push_back(miss[j]), s2.push_back(slot[j]);
        miss.assign(m2.begin(), m2.end());
        slot.assign(s2.begin(), s2.end());
        i0 = 0;
      }
      first = false;
    }
    } catch (...) {
      // (the copies queued on copy_cl may still read the staging half and the slots: waited for before the cleanup. A
      //  hang or lost device in that wait is not swallowed: it is the error that goes on, the original one dropped, so
      //  the run stops as a device error, PR #165 review)
      std::exception_ptr wait_err;
      if (use_copy) {
        try { zrt::list_wait(copy_cl); } catch (...) { wait_err = std::current_exception(); }
      }
      // (a failed read, sync or copy: the misses whose copies are not queued yet leave the cache, as drop_prefetch
      // does, else they would stay cached with whatever their slots held; their xaddr entries keep pointing at
      // valid slots. Slots taken but not entered yet go back to the list, free)
      if (!keyed) {
        for (size_t j = 0; j < taken; ++j) P.key[slot[j]] = -1, push_back(P, slot[j]);
      } else {
        for (size_t j = i0; j < miss.size(); ++j) {
          if (pre[miss[j]] == -2) continue;  // (copied in the first round)
          const size_t key = (size_t)l * NE + miss[j];
          where[key] = -1, fresh_[key] = 0, P.key[slot[j]] = -1;
        }
      }
      stage_layer[h] = -1;
      // (complement mode: this call's demotions and freed records are left unused, as their copies may not have run)
      tc_dem_.clear(), tc_free_.clear();
      if (wait_err) std::rethrow_exception(wait_err);
      throw;
    }
    stage_layer[h] = -1;  // (its records are queued for copying; the half is free after the next sync / wait_ens)
    if (cm) {
      for (auto& [rec, v] : chain)
        for (char* p : v) tc_free_.push_back({rec, p});
      note_wait();
      if (!tc_dem_.empty() || !tc_free_.empty()) {
        if (!tc_pool_) {
          ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, 1};
          ZE_CHECK(zeEventPoolCreate(zc, &pd, 1, &zrt::D().dev, &tc_pool_));
          ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, 0, 0x4 /* signal: host scope */, 0x2 /* wait: device scope */};
          ZE_CHECK(zeEventCreate(tc_pool_, &ed, &tc_ev_));
        }
        ZE_CHECK(zeEventHostReset(tc_ev_));
        ZE_CHECK(zeCommandListAppendBarrier(cl_copy(), tc_ev_, 0, nullptr));  // (signalled once the copies above ran)
        tc_live_ = true;
      }
    }
    if (use_copy) {
      ze_event_handle_t ev = ensure_event(h);
      ZE_CHECK(zeEventHostReset(ev));
      ZE_CHECK(zeCommandListAppendBarrier(copy_cl, ev, 0, nullptr));
      ens_ev_live_[h] = true;
      ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), nullptr, 1, &ev));
    }
    if (dummy_rest) {
      const uint64_t any = (uint64_t)P.addr[0];
      for (int e = 0; e < NE; ++e) if (!seen[e]) xa[e] = any;
    }
    static const bool verify = getenv("ARC_XVERIFY") != nullptr;  // (debug: every used slot against the file)
    if (verify) {
      zrt::sync();
      // (this cache's buffers: a process-wide static one of the first model's record size was too small for a larger
      // model loaded after it)
      for (char*& v : verify_buf_) if (!v) v = (char*)zrt::host_alloc(stage_rec);
      char* a = verify_buf_[0];
      char* b = verify_buf_[1];
      int bad = 0, first_bad = -1;
      for (int e = 0; e < NE; ++e) {
        if (!seen[e]) continue;
        ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), a, (void*)xa[e], lrec[l], nullptr, 0, nullptr));
        zrt::sync();
        std::vector<ExpertStore::Req> one{{l, e, b}};
        st.read(one, 0, true, !comp());  // (complement mode: the SSD's read stays out of the tier)
        if (memcmp(a, b, lrec[l])) { ++bad; if (first_bad < 0) first_bad = e; }
      }
      if (bad) zlog::eprintf("XVERIFY layer %d (%s): %d slots differ from the file (first expert %d)\n", l,
                       prompt ? "prompt" : "generation", bad, first_bad);
    }
    last_l = l;
    last_seen = seen;
    if (std::chrono::steady_clock::now() - saved_at > std::chrono::seconds(60)) save_state();
  }
};
#endif  // XCACHE_POOLS_ONLY
