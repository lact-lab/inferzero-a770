// The RAM tier's room and its runtime guard (zero/xram_plan.h), host only: the numbers of the machines whose tier failed.
// Build: .\build.ps1 tests\test_xram_plan.cpp   Run: .\bin\test_xram_plan.exe   (prints ALL OK)
#include "../zero/xram_plan.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static const double GiB = 1073741824.0;
static uint64_t gib(double g) { return (uint64_t)(g * GiB); }

int main() {
  using namespace xram;
  // manoreken2 (PR #100): 4 Pro B60s, Windows' non-local budget 818.15 GiB, staging 2,295 MiB a GPU, DeepSeek-V4.1's
  // n_embd 4096; the chunk as engine_stream.h counts it, the largest a plan picks (8,192: its sums 1 GiB, erring high;
  // his own is 1,024); "in use" read on GPU 0 as 0.0 before GPUs 1-3 made their staging
  const uint64_t budget = gib(818.15), staging = 2295ull << 20;
  const uint64_t known = known_mapped(4, true, staging, 8192, 4096);
  CHECK(known > gib(10.1) && known < gib(10.3));  // (4 x (2.24 + 0.0625) + 1.0)
  CHECK(known_mapped(4, true, staging, 1024, 4096) < known);  // (his own chunk: smaller sums)
  const Room r = room(budget, 0, known, 4, true);
  printf("4 B60s: top %.2f, mapped %.2f, margin %.2f, %.2f in all, %.2f a GPU\n", r.top / GiB, r.used / GiB, r.margin / GiB,
         r.total / GiB, r.per_gpu / GiB);
  CHECK(r.per_gpu >= gib(45.5) && r.per_gpu <= gib(46.6));  // (46.2: under the 47 that ran, the 48 that failed)
  CHECK(r.margin >= gib(10.0) && r.margin <= gib(10.4));    // (5 % of 204.5)
  // the old estimate, "in use" alone and 8 GiB: 49.1 a GPU (the size that failed)
  {
    const uint64_t top = budget / 4, old = (top - 0 - gib(8)) / 4;
    CHECK(old > gib(49.0) && old < gib(49.3));
    CHECK(r.per_gpu < old);
  }
  // in use read later, above the known buffers: it counts instead (the larger of the two)
  CHECK(room(budget, gib(20), known, 4, true).used == gib(20));
  CHECK(room(budget, gib(20), known, 4, true).per_gpu < r.per_gpu);
  // a hand-set 48 a GPU is over the room (engine_stream.h caps it to per_gpu, with its line)
  CHECK(gib(48) > r.per_gpu);
  CHECK(gib(47) > r.per_gpu);  // (and 47, which ran: the estimate keeps a margin below it)

  // the guard: the tiers fill during the run. All 4 GPUs at the size: the mapped total (tiers + outside) under top
  {
    const uint64_t top = budget / 4, piece = gib(1);
    uint64_t in_use = known;
    int pieces = 0;
    while (may_take(budget, in_use, 4, true, piece) && pieces < 1000) in_use += piece, ++pieces;
    printf("guard: %d pieces of 1 GiB taken, mapped %.2f of %.2f (stops %.2f short)\n", pieces, in_use / GiB, top / GiB,
           (top - in_use) / GiB);
    CHECK(in_use <= top - guard_margin(top));
    CHECK(in_use + piece + guard_margin(top) > top);  // (stopped at the first piece that would pass it)
    CHECK(guard_margin(top) == gib(4));               // (min(4, 20.45))
    // the failures were at 204.45-205.45 mapped: the guard never lets the mapped RAM reach 204.5
    CHECK(in_use < gib(204.45));
  }
  // a budget that runs out mid-fill: something else maps 150 GiB more during the run; the next piece is refused
  CHECK(may_take(budget, gib(150), 4, true, gib(1)));
  CHECK(!may_take(budget, gib(200), 4, true, gib(1)));
  CHECK(!may_take(budget, gib(204.5), 4, true, gib(1)));
  // one GPU (LukaszBrzyszkiewicz's B70, #82: a budget of 47.9 GiB, a 52.1 GiB tier ran out of memory at the first copy)
  {
    const uint64_t b = gib(47.9), k = known_mapped(1, false, 244ull << 20, 4096, 2048);
    CHECK(k < gib(0.4));  // (no sums on one GPU)
    const Room r1 = room(b, gib(2), k, 1, false);
    printf("one B70: %.2f a GPU (margin %.2f)\n", r1.per_gpu / GiB, r1.margin / GiB);
    CHECK(r1.margin == gib(4));  // (max(4, 1.2))
    CHECK(r1.per_gpu < gib(52.1) && r1.per_gpu > gib(41) && r1.per_gpu < gib(42));  // (47.9 - 2 - 4)
    uint64_t in_use = gib(2);
    while (may_take(b, in_use, 1, false, gib(1))) in_use += gib(1);
    CHECK(in_use <= b - guard_margin(b) && in_use + gib(1) + guard_margin(b) > b);
  }
  // an unknown budget (Linux, or the query failed): no stop, and no room from it
  CHECK(may_take(0, gib(500), 4, true, gib(1)));
  CHECK(room(0, 0, known, 4, true).per_gpu == 0);
  // nothing left: room 0, never an underflow
  CHECK(room(gib(16), gib(30), 0, 4, true).per_gpu == 0);
  CHECK(room(gib(3), 0, 0, 1, false).per_gpu == 0);  // (under the margin's 4 GiB)
  CHECK(room(gib(5), 0, 0, 1, false).per_gpu == gib(1));
  // the chunk the sums are counted at: a B70's plan may pick 8,192 rows where the option and the old default said
  // 4,096; the larger count errs high (engine_stream.h passes the largest a plan picks)
  CHECK(known_mapped(2, true, staging, 8192, 5120) > known_mapped(2, true, staging, 4096, 5120));
  CHECK(known_mapped(2, true, staging, 8192, 5120) - known_mapped(2, true, staging, 4096, 5120) ==
        2ull * 2 * 4096 * 5120 * 4);  // (2 x N x the extra rows x n_embd floats)
  // many GPUs' threads taking at the edge at once (guarded_alloc): the mapped total never passes the guard's line.
  // The usage the read sees is what the allocations so far added (the tiers' pinned memory as Windows counts it), with
  // the room for as many pieces as one thread alone would take (computed below); 16 threads try 40 pieces each.
  // Without the one mutex, up to 16 could pass a check together (the review's case: 4 GPUs x 1 GiB, the margin's
  // whole 4 GiB)
  {
    const uint64_t b = gib(4 * 10.5), piece = gib(1);  // (top 10.5 a GPU, 1 in use, the guard's margin a tenth: 1.05)
    std::atomic<uint64_t> used{gib(1)};
    std::atomic<int> taken{0}, stops{0};
    auto read = [&](uint64_t& bb, uint64_t& u) { bb = b, u = used.load(); return true; };
    auto alloc = [&](uint64_t n) -> void* {
      // (a host allocation takes time: the window between the check and the count, where an unlocked guard lets other
      //  threads pass the same check; with the window, a build without the lock takes 16+ pieces here)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      used += n;
      return (void*)1;
    };
    std::atomic<int> ready{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < 16; ++t)
      ts.emplace_back([&] {
        ++ready;
        while (ready.load() < 16) std::this_thread::yield();  // (all at the edge together)
        for (int i = 0; i < 40; ++i) {
          bool st = false;
          if (guarded_alloc(read, alloc, 4, true, piece, &st)) ++taken;
          else if (st) ++stops;
        }
      });
    for (auto& t : ts) t.join();
    const uint64_t top = b / 4;
    printf("16 threads at the edge: %d pieces taken, %d refused, mapped %.2f of %.2f (the line %.2f)\n", taken.load(),
           stops.load(), used.load() / GiB, top / GiB, (top - guard_margin(top)) / GiB);
    int alone = 0;  // (what one thread alone takes from the same start: the concurrent ones must take no more)
    for (uint64_t u = gib(1); may_take(b, u, 4, true, piece); u += piece) ++alone;
    CHECK(alone == 8);  // (1 + 8 = 9 <= 10.5 - 1.05)
    CHECK(taken.load() == alone);
    CHECK(used.load() + guard_margin(top) <= top);
    CHECK(stops.load() == 16 * 40 - alone);
  }
  // an unknown budget through guarded_alloc: every piece taken, none refused
  {
    bool st = false;
    int n = 0;
    for (int i = 0; i < 3; ++i)
      if (guarded_alloc([](uint64_t&, uint64_t&) { return false; }, [](uint64_t) -> void* { return (void*)1; }, 4, true,
                        gib(1), &st))
        ++n;
    CHECK(n == 3 && !st);
  }
  // a split's margin grows with the budget past 160 GiB a GPU set (5 %), its floor 8 GiB
  CHECK(margin(gib(100), true) == gib(8));
  CHECK(margin(gib(400), true) == gib(20));
  // 2x A770 on 64 GB RAM (--split layer on shared zrt::ctx): 47.18 GiB budget, 348 MiB staging per stage
  {
    const uint64_t b = gib(47.18), k = 2ull * ((348ull << 20) + (64ull << 20));
    const Room r2 = room(b, 0, k, 2, true);
    CHECK(r2.per_gpu < gib(8.0));
    CHECK(r2.total >= gib(14.5) && r2.total <= gib(15.6));
    CHECK(!may_take(b, gib(21.0), 2, true, gib(1)));
  }
  // 3 GPUs on 96 GiB budget (--split layer on shared zrt::ctx): 348 MiB staging per stage
  {
    const uint64_t b = gib(96.0), k = 3ull * ((348ull << 20) + (64ull << 20));
    const Room r3 = room(b, 0, k, 3, true);
    CHECK(r3.total >= gib(22.5) && r3.total <= gib(23.0));
    CHECK(r3.per_gpu >= gib(7.5) && r3.per_gpu < gib(8.0));
    CHECK(may_take(b, gib(27.0), 3, true, gib(1)));
    CHECK(!may_take(b, gib(28.0), 3, true, gib(1)));
  }
  // StealthDrifter's B580 (#133): 12.5 GB free, 6.1 GiB taken at first, 6.85 GiB of experts outside the GPU's cache
  {
    const uint64_t comp = gib(6.85), need = comp + pack_room(comp), avail = (uint64_t)12.5e9;
    CHECK(need > gib(7.3) && need < gib(7.4));                              // (0.39 GB of it was used: room for it)
    CHECK(grow(gib(6.1), need, avail, gib(4), gib(11)) == need);            // (all of it: 11.6 GiB free less 4)
    CHECK(grow(gib(6.1), need, gib(11), gib(4), gib(11)) == gib(7));        // (the 4 GiB floor)
    CHECK(grow(gib(6.1), need, gib(9), gib(4), gib(11)) == gib(6.1));       // (5 GiB above it: never smaller)
    CHECK(grow(gib(6.1), need, avail, gib(4), gib(6.5)) == gib(6.5));       // (Windows' room)
    CHECK(grow(gib(6.1), need, avail, gib(4), 1) == gib(6.1));              // (no room left there: as it was)
    CHECK(grow(gib(6.1), need, avail, gib(4), 0) == need);                  // (no such budget: Linux)
    CHECK(grow(gib(6.1), need, gib(1), gib(4), 0) == gib(6.1));             // (RAM taken since: never smaller)
    CHECK(pack_room(gib(1)) == gib(0.5) && pack_room(gib(64)) == gib(4));
  }
  // a layer split's automatic RAM tier by stage (#219): the offer from the budget still free, weighted by this
  // stage's layers over the layers left, and what a stage that kept less than its offer leaves for the stages
  // after it (zero/xram_plan.h pp_stage_offer / pp_stage_remaining, engine_pp.h's loop)
  // 2x A770 (the 47.18 GiB budget above): 15.6 GiB for all the stages, 12 layers on GPU 0 and 36 on GPU 1. Stage
  // 0's offer is its share (3.9 GiB); its cache holds all of its experts, so it keeps no tier and stage 1 is
  // offered the whole budget
  {
    const uint64_t o0 = pp_stage_offer(gib(15.6), 12, 48, 0);
    CHECK(o0 >= gib(3.89) && o0 <= gib(3.91));
    const uint64_t rem0 = pp_stage_remaining(gib(15.6), 0);
    CHECK(rem0 == gib(15.6));
    CHECK(pp_stage_offer(rem0, 36, 36, 0) == gib(15.6));
  }
  // the same 2 GPUs, 24 layers each: stage 0's offer is 7.8 GiB, of which it keeps 2.5 GiB (its experts need less),
  // so stage 1 is offered the rest in full
  {
    const uint64_t o0 = pp_stage_offer(gib(15.6), 24, 48, 0);
    CHECK(o0 >= gib(7.79) && o0 <= gib(7.81));
    const uint64_t rem0 = pp_stage_remaining(gib(15.6), gib(2.5));
    CHECK(rem0 >= gib(13.09) && rem0 <= gib(13.11));
    CHECK(pp_stage_offer(rem0, 24, 24, 0) == rem0);
  }
  // the prompt checkpoints' reserve counts as kept too (engine_pp.h: the tier plus ckpt_cap()), 1.0 GiB of them on
  // the 15.6 GiB budget and on a tight 2.0 GiB one: the stages together never take more than the budget
  {
    const uint64_t rem0 = pp_stage_remaining(gib(15.6), gib(2.5) + gib(1.0));
    CHECK(rem0 >= gib(12.09) && rem0 <= gib(12.11));
    CHECK(gib(2.5) + gib(1.0) + pp_stage_offer(rem0, 24, 24, 0) <= gib(15.6));
    const uint64_t t0 = pp_stage_offer(gib(2.0), 24, 48, 0);
    CHECK(t0 >= gib(0.99) && t0 <= gib(1.01));
    CHECK(pp_stage_remaining(gib(2.0), t0 + gib(1.0)) == 0);  // (stage 0 kept it all)
    CHECK(pp_stage_offer(0, 24, 24, 0) == 0);                 // (stage 1: nothing left to take)
  }
  // 3 GPUs, 16 layers each, 24 GiB: stage 0 keeps none of its 8 GiB offer, so stage 1 is offered half of what is
  // left (12 GiB); it keeps 9 GiB, and stage 2 gets the remaining 15 GiB in full
  {
    const uint64_t o0 = pp_stage_offer(gib(24), 16, 48, 0);
    CHECK(o0 >= gib(7.99) && o0 <= gib(8.01));
    const uint64_t o1 = pp_stage_offer(pp_stage_remaining(gib(24), 0), 16, 32, 0);
    CHECK(o1 >= gib(11.99) && o1 <= gib(12.01));
    CHECK(pp_stage_offer(pp_stage_remaining(gib(24), gib(9)), 16, 16, 0) == gib(15));
  }
  // Linux, no budget known (engine_pp.h): 92 GiB for all the stages, 3 GPUs x 16 layers, a stage at most 32 GiB
  // until its limit is measured. Stage 0 keeps none, and stages 1 and 2 are capped at 32 GiB although their shares
  // of 92 and of the 60 left would be more
  {
    const uint64_t cap = gib(32);
    const uint64_t o0 = pp_stage_offer(gib(92), 16, 48, cap);
    CHECK(o0 >= gib(30.6) && o0 <= gib(30.8));  // (stage 0's share, under the cap)
    CHECK(pp_stage_offer(gib(92), 16, 32, cap) == cap);  // (stage 1: its share would be 46 GiB)
    CHECK(pp_stage_offer(pp_stage_remaining(gib(92), cap), 16, 16, cap) == cap);  // (stage 2: 60 left, still 32)
  }
  // the guards: no offer from an empty budget, a stage without layers, or none left after it; a keep past the
  // budget never underflows
  CHECK(pp_stage_offer(0, 12, 36, 0) == 0);
  CHECK(pp_stage_offer(gib(15.6), 0, 36, 0) == 0);
  CHECK(pp_stage_offer(gib(15.6), 12, 0, 0) == 0);
  CHECK(pp_stage_remaining(gib(2), gib(5)) == 0);
  // (#219 Part A) the physical RAM ceiling of the one host budget an isolated-context layer split shares
  // (xram::avail_tier_cap, engine_pp.h): the free RAM beyond 16 GiB and the extra kept out of it (every GPU's
  // staging, the stages' host weights), or half the free RAM leaving 4 GiB and that on smaller machines
  CHECK(avail_tier_cap(gib(50), gib(1)) == gib(33));  // (64 GB: 50 free, the 16 GiB rule)
  CHECK(avail_tier_cap(gib(24), gib(1)) == gib(12));  // (32 GB: half of 24 free beats 24 less 17)
  CHECK(avail_tier_cap(gib(10), gib(1)) == gib(5));   // (16 GB: half of 10 free, leaving 4 and the 1)
  CHECK(avail_tier_cap(gib(4), gib(1)) == 0);         // (low RAM: the floor and the keep leave nothing)
  // the isolated 1x WDDM room (2x A770 on 64 GB RAM, every GPU its own context): one GPU's budget undivided, both
  // stages' staging (0.8 GiB) counted against it, and one GPU's margin (4 GiB, not the split's 8)
  {
    const Room ri = room(gib(47.18), 0, gib(0.8), 1, false);
    CHECK(ri.total >= gib(42.3) && ri.total <= gib(42.45));  // (47.18 - 0.8 - 4)
    CHECK(ri.margin == gib(4));
    CHECK(ri.per_gpu == ri.total);  // (no second division)
  }
  // a driver that counts a piece against every GPU's budget (the shared context's 2x on 2 GPUs) needs no startup
  // probe, as agreed in #219: the runtime guard reads the live non-local sum and stops the tier below the budget
  // whatever the driver counts (2x a piece here, pieces of 1 GiB against the 47.18 GiB budget)
  {
    const uint64_t b = gib(47.18), piece = gib(1);
    uint64_t used = 0;
    int taken = 0;
    auto read = [&](uint64_t& bb, uint64_t& u) { bb = b, u = used; return true; };
    auto alloc = [&](uint64_t m) -> void* { used += 2 * m; ++taken; return (void*)1; };  // (counted 2x)
    bool st = false;
    for (int i = 0; i < 100; ++i)
      if (!guarded_alloc(read, alloc, 1, false, piece, &st)) break;
    CHECK(st);                                       // (the guard refused the next piece)
    CHECK(taken == 22);                              // (2x a piece: 22 pieces map 44 of the 47.18)
    CHECK(used == gib(44) && used < b);               // (stopped before the sum reached the budget)
  }
  // deficit-weighted layer-split RAM tier offers (pp_stage_offer_by_need): stage r is offered from rem weighted by
  // each remaining stage's dry-probe complement need (capped per stage), falling back to layer share when all 0
  // Flash-Next 0.20,0.80 (38/10 layers), 39.9 GiB budget, needs {35.7, 2.5} GiB: stage 0 gets ~37.29 GiB (covers
  // 35.7 without SSD spill), leaving 4.2 GiB for stage 1 (covers 2.5; 0 GiB wasted vs old 5.8 GiB)
  {
    const uint64_t needs[2] = {gib(35.7), gib(2.5)};
    const uint64_t o0 = pp_stage_offer_by_need(gib(39.9), needs, 2, 38, 48, 0);
    CHECK(o0 >= gib(37.2) && o0 <= gib(37.4));
    CHECK(o0 >= needs[0]);
    const uint64_t rem0 = pp_stage_remaining(gib(39.9), needs[0]);
    const uint64_t o1 = pp_stage_offer_by_need(rem0, needs + 1, 1, 10, 10, 0);
    CHECK(o1 == rem0 && o1 >= needs[1]);
  }
  // tight shared-context budget (15.6 GiB), same needs {35.7, 2.5}: ~14.58 / ~1.02, all 15.6 GiB offered
  {
    const uint64_t needs[2] = {gib(35.7), gib(2.5)};
    const uint64_t o0 = pp_stage_offer_by_need(gib(15.6), needs, 2, 38, 48, 0);
    CHECK(o0 >= gib(14.5) && o0 <= gib(14.65));
    const uint64_t rem0 = pp_stage_remaining(gib(15.6), o0);
    const uint64_t o1 = pp_stage_offer_by_need(rem0, needs + 1, 1, 10, 10, 0);
    CHECK(o0 + o1 == gib(15.6));
  }
  // 1 GiB minimum tier floor preserved for needy tail (engine_stream.h drops < 1 GiB to 0):
  // tight 15.6 GiB with {36.2, 2.3} clamps stage 0 to 14.6 so stage 1 keeps 1.0 GiB; live 36.8 GiB gives ~34.6 / ~2.2
  {
    const uint64_t needs[2] = {gib(36.2), gib(2.3)};
    const uint64_t t0 = pp_stage_offer_by_need(gib(15.6), needs, 2, 38, 48, 0);
    CHECK(t0 == gib(14.6));
    const uint64_t t1 = pp_stage_offer_by_need(pp_stage_remaining(gib(15.6), t0), needs + 1, 1, 10, 10, 0);
    CHECK(t1 == gib(1.0) && t0 + t1 == gib(15.6));

    const uint64_t l0 = pp_stage_offer_by_need(gib(36.8), needs, 2, 38, 48, 0);
    CHECK(l0 >= gib(34.5) && l0 <= gib(34.7));
    const uint64_t l1 = pp_stage_offer_by_need(pp_stage_remaining(gib(36.8), l0), needs + 1, 1, 10, 10, 0);
    CHECK(l1 >= gib(1.9) && l0 + l1 == gib(36.8));
  }
  // reverse asymmetric (a3: stage 0 fits in VRAM, stage 1 needs 37.6 GiB): 0 / 39.9 GiB
  {
    const uint64_t needs[2] = {0, gib(37.6)};
    CHECK(pp_stage_offer_by_need(gib(39.9), needs, 2, 10, 48, 0) == 0);
    CHECK(pp_stage_offer_by_need(gib(39.9), needs + 1, 1, 38, 38, 0) == gib(39.9));
  }
  // both fit in VRAM (needs {0, 0}): falls back to layer-weighted offer (7.8 GiB for 24/48 of 15.6 GiB)
  {
    const uint64_t needs[2] = {0, 0};
    const uint64_t o0 = pp_stage_offer_by_need(gib(15.6), needs, 2, 24, 48, 0);
    CHECK(o0 == pp_stage_offer(gib(15.6), 24, 48, 0));
    CHECK(o0 >= gib(7.79) && o0 <= gib(7.81));
  }
  // 3 GPUs mixed zero/nonzero: tight (20 GiB, {20, 0, 10} -> 13.33 / 0 / 6.67) and ample (36 GiB, {25, 5, 5})
  {
    const uint64_t nt[3] = {gib(20), 0, gib(10)};
    const uint64_t t0 = pp_stage_offer_by_need(gib(20), nt, 3, 16, 48, 0);
    CHECK(t0 >= gib(13.3) && t0 <= gib(13.4));
    const uint64_t rem1 = pp_stage_remaining(gib(20), t0);
    CHECK(pp_stage_offer_by_need(rem1, nt + 1, 2, 16, 32, 0) == 0);
    const uint64_t t2 = pp_stage_offer_by_need(rem1, nt + 2, 1, 16, 16, 0);
    CHECK(t0 + t2 == gib(20));

    const uint64_t na[3] = {gib(25), gib(5), gib(5)};
    const uint64_t a0 = pp_stage_offer_by_need(gib(36), na, 3, 16, 48, 0);
    CHECK(a0 >= gib(25.6) && a0 <= gib(25.8));
    const uint64_t ar0 = pp_stage_remaining(gib(36), na[0]);
    const uint64_t a1 = pp_stage_offer_by_need(ar0, na + 1, 2, 16, 32, 0);
    CHECK(a1 >= gib(5.49) && a1 <= gib(5.51));
    const uint64_t ar1 = pp_stage_remaining(ar0, na[1]);
    CHECK(pp_stage_offer_by_need(ar1, na + 2, 1, 16, 16, 0) == gib(6));
  }
  // Linux per-stage cap (32 GiB): capped eff weights and per-stage offer ceiling
  {
    const uint64_t cap = gib(32);
    const uint64_t n1[2] = {gib(20), gib(40)};  // eff {20, 32}, sum 52
    const uint64_t o0 = pp_stage_offer_by_need(gib(50), n1, 2, 24, 48, cap);
    CHECK(o0 >= gib(19.2) && o0 <= gib(19.3));
    const uint64_t o1 = pp_stage_offer_by_need(pp_stage_remaining(gib(50), o0), n1 + 1, 1, 24, 24, cap);
    CHECK(o0 + o1 == gib(50));

    const uint64_t n2[2] = {gib(40), gib(20)};  // eff {32, 20}, sum 52
    const uint64_t p0 = pp_stage_offer_by_need(gib(50), n2, 2, 24, 48, cap);
    CHECK(p0 >= gib(30.7) && p0 <= gib(30.85));
    const uint64_t p1 = pp_stage_offer_by_need(pp_stage_remaining(gib(50), p0), n2 + 1, 1, 24, 24, cap);
    CHECK(p0 + p1 == gib(50));

    const uint64_t q0 = pp_stage_offer_by_need(gib(60), n2, 2, 24, 48, cap);
    CHECK(q0 == cap);
    const uint64_t q1 = pp_stage_offer_by_need(pp_stage_remaining(gib(60), q0), n2 + 1, 1, 24, 24, cap);
    CHECK(q1 == gib(28));
  }
  // guards: empty budget, no remaining stages, null needs fallback, single nonzero stage capped
  {
    const uint64_t nz[2] = {gib(10), 0};
    CHECK(pp_stage_offer_by_need(0, nz, 2, 24, 48, 0) == 0);
    CHECK(pp_stage_offer_by_need(gib(10), nz, 0, 24, 48, 0) == 0);
    CHECK(pp_stage_offer_by_need(gib(15.6), nullptr, 2, 24, 48, 0) == pp_stage_offer(gib(15.6), 24, 48, 0));
    CHECK(pp_stage_offer_by_need(gib(40), nz, 2, 24, 48, 0) == gib(40));
    CHECK(pp_stage_offer_by_need(gib(40), nz, 2, 24, 48, gib(32)) == gib(32));
  }
  if (fails) { printf("%d FAILED\n", fails); return 1; }
  printf("ALL OK\n");
  return 0;
}
