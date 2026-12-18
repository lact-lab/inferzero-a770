// The RAM tier's free space in complement mode (zero/tier_free.h, issue #133), host only: ranges merged within a
// piece and never across one, the best fit, choices that follow the calls and not the pieces' addresses, and a
// two-size workload where the free lists per size (before) left records idle while a demotion of the other size
// found no room. Since 2026-12-08 also: the no-sliver rule (two record sizes or more), one record size giving the
// same records as before call for call, and the owner's two record sizes in a model of the engine's complement
// (case 8), against the other layouts considered. Since 2026-12-18 a record taken at its own size (case 9).
// Build: .\build.ps1 tests\test_tier_free.cpp   Run: .\bin\test_tier_free.exe   (prints ALL OK)
#include "../zero/expert_store.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <list>
#include <map>
#include <random>
#include <vector>

static int fails = 0, cases = 0;
#define CHECK(c) do { ++cases; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static const uint64_t KB4 = 4096;
static char* fake(uint64_t off) { return reinterpret_cast<char*>((uintptr_t(1) << 44) + off); }  // (never read)

// the tier as ExpertStore runs it in complement mode (comp_new / give_back, ram_bump with the piece's end put back
// as free space): pieces of `piece` bytes from fake addresses, alloc_left of them before an allocation fails (the cap
// lowered to the bytes cut then). slot > 0: every record takes `slot` bytes (fixed slots at the larger size)
struct Tier {
  uint64_t cap, piece, used = 0, left = 0, slot = 0;
  int alloc_left, pieces = 0;
  char* next = nullptr;
  TierFree f;
  Tier(uint64_t c, uint64_t pc, int al) : cap(c), piece(pc), alloc_left(al) {}
  char* take(uint64_t rec) {
    if (slot) rec = slot;
    if (char* p = f.take(rec)) return p;
    if (used + rec > cap) return nullptr;
    if (left < rec) {
      char* p = alloc_left-- > 0 ? fake((uint64_t)pieces * piece * 2) : nullptr;
      if (!p) { cap = used; return nullptr; }
      if (left) f.put(next, left), used += left;
      f.add_piece(p, piece);
      ++pieces;
      next = p, left = piece;
    }
    char* r = next;
    next += rec, left -= rec, used += rec;
    return r;
  }
  void put(char* p, uint64_t rec) { f.put(p, slot ? slot : rec); }
};

// the complement as xcache.h keeps it: N experts the GPU's cache does not hold; each step the cache takes one back
// (its record given back) and drops another, demoted into the tier: a record from the free space, else the oldest of
// its size evicted and its record taken, else the oldest of any size freed one by one until a record fits (at most
// 64), else lost (tier_evict)
struct Engine {
  Tier t;
  struct Rec { int id; char* p; uint64_t n; };
  std::list<Rec> lru;  // (oldest first)
  std::vector<std::list<Rec>::iterator> at;
  int lost = 0, evicted = 0;
  Engine(Tier tt, int E) : t(tt), at(E, lru.end()) {}
  void demote(int id, uint64_t n) {
    char* p = t.take(n);
    if (!p)
      for (auto it = lru.begin(); it != lru.end(); ++it)
        if (it->n == n) { p = it->p, at[it->id] = lru.end(), lru.erase(it), ++evicted; break; }
    for (int k = 0; !p && k < 64 && !lru.empty(); ++k) {
      Rec r = lru.front();
      lru.pop_front(), at[r.id] = lru.end(), ++evicted;
      t.put(r.p, r.n);
      p = t.take(n);
    }
    if (!p) { ++lost; return; }
    lru.push_back({id, p, n});
    at[id] = std::prev(lru.end());
  }
  void take_back(int id) {
    if (at[id] == lru.end()) return;
    t.put(at[id]->p, at[id]->n);
    lru.erase(at[id]);
    at[id] = lru.end();
  }
  uint64_t held() const {
    uint64_t b = 0;
    for (const Rec& r : lru) b += r.n;
    return b;
  }
};

int main() {
  std::vector<char> buf(64 << 20);
  char* b = buf.data();
  // 1. merging: three records freed out of order become one range
  {
    TierFree f;
    f.add_piece(b, 32 << 20);
    f.put(b + 2 * KB4, KB4);
    f.put(b, KB4);
    CHECK(f.ranges() == 2);
    f.put(b + KB4, KB4);
    CHECK(f.ranges() == 1 && f.bytes() == 3 * KB4 && f.largest() == 3 * KB4);
    CHECK(f.take(3 * KB4) == b && f.bytes() == 0 && f.ranges() == 0);
  }
  // 2. never across pieces: two pieces next to each other in memory, the end of one and the start of the other free
  {
    TierFree f;
    f.add_piece(b, 16 << 20);
    f.add_piece(b + (16 << 20), 16 << 20);
    f.put(b + (16 << 20) - KB4, KB4);
    f.put(b + (16 << 20), KB4);
    CHECK(f.ranges() == 2 && f.largest() == KB4);
    CHECK(f.take(2 * KB4) == nullptr);
  }
  // 3. the best fit: the smallest range that holds the record, the rest of it left free
  {
    TierFree f;
    f.add_piece(b, 32 << 20);
    f.put(b, 5 * KB4);
    f.put(b + 10 * KB4, 3 * KB4);
    f.put(b + 20 * KB4, 8 * KB4);
    CHECK(f.fits(3 * KB4) == 1 + 1 + 2 && f.fits(6 * KB4) == 1 && f.fits(9 * KB4) == 0);
    CHECK(f.take(3 * KB4) == b + 10 * KB4);
    CHECK(f.take(4 * KB4) == b);
    CHECK(f.ranges() == 2 && f.bytes() == 9 * KB4);
    CHECK(f.take(KB4) == b + 4 * KB4);
    CHECK(f.take(9 * KB4) == nullptr && f.take(8 * KB4) == b + 20 * KB4);
  }
  // 4. among equal ranges, the first by (piece, offset), the pieces in the order they were added: the same choices
  //    whatever the pieces' addresses (two runs whose pinned pieces came back in the other order)
  {
    auto run = [&](char* p0, char* p1) {
      TierFree f;
      f.add_piece(p0, 8 << 20);
      f.add_piece(p1, 8 << 20);
      f.put(p1 + KB4, 2 * KB4);
      f.put(p0 + 4 * KB4, 2 * KB4);
      f.put(p1 + 8 * KB4, 2 * KB4);
      std::vector<std::pair<int, uint64_t>> got;  // (piece, offset)
      for (int i = 0; i < 3; ++i) {
        char* p = f.take(2 * KB4);
        got.push_back(p >= p0 && p < p0 + (8 << 20) ? std::make_pair(0, (uint64_t)(p - p0)) : std::make_pair(1, (uint64_t)(p - p1)));
      }
      return got;
    };
    CHECK(run(b, b + (16 << 20)) == run(b + (16 << 20), b));
    CHECK(run(b, b + (16 << 20))[0] == std::make_pair(0, 4 * KB4));
  }
  // 5. two record sizes, the cache's mix of them shifting (a K-quant file: layers whose down projection is a larger
  //    type). The complement: N experts; each event the cache takes one back from the tier and drops another, demoted
  //    into the tier (the size of the layers the prompt is on: A's share moves from 90 % to 10 % and back). The tier
  //    holds N records of the average size and 9 % more (StealthDrifter's 7.5 GiB over 6.85). Before: a free record
  //    went back to a list of its size only. After: TierFree. A demotion without room loses that expert (the engine
  //    evicts one for it; here the complement is one short until a later demotion finds room)
  {
    const uint64_t A = 360 * KB4, B = 400 * KB4;
    const int N = 1800;
    const uint64_t cap = (uint64_t)(N * (A + B) / 2 * 1.09) / KB4 * KB4;
    std::mt19937 rng(133);
    std::vector<char> tier(cap);
    char* t = tier.data();
    struct Tier {
      bool merged = false;
      char* base = nullptr;
      uint64_t cap = 0, used = 0;
      std::map<uint64_t, std::vector<char*>> lists;
      TierFree f;
      int lost = 0;
      std::vector<std::pair<char*, uint64_t>> held;
      void demote(uint64_t n) {
        char* p = nullptr;
        if (merged) p = f.take(n);
        else if (!lists[n].empty()) p = lists[n].back(), lists[n].pop_back();
        if (!p && used + n <= cap) p = base + used, used += n;
        if (p) held.push_back({p, n}); else ++lost;
      }
      void take_back(uint32_t pick) {
        const size_t i = pick % held.size();
        if (merged) f.put(held[i].first, held[i].second); else lists[held[i].second].push_back(held[i].first);
        held[i] = held.back(), held.pop_back();
      }
    };
    Tier before, after;
    before.base = after.base = t, before.cap = after.cap = cap, after.merged = true;
    after.f.add_piece(t, cap);
    const int steps = 400000;
    for (int step = 0; step < steps; ++step) {
      const double pa = 0.5 + 0.4 * std::cos(step / 40000.0 * 3.14159265);
      const uint32_t pick = rng();
      const uint64_t n = (rng() % 1000) / 1000.0 < pa ? A : B;
      for (Tier* T : {&before, &after}) {
        if ((int)T->held.size() >= N) T->take_back(pick);
        T->demote(n);
      }
    }
    printf("two sizes, %d demotions into a tier of %d records + 9 %%: lost, free lists per size %d, merged free space %d\n",
           steps, N, before.lost, after.lost);
    CHECK(before.lost > steps / 100);
    CHECK(after.lost * 10 < before.lost);
  }
  // 6. one record size: set_sizes(R, R) leaves the rule off, and the tier gives the same record as before for every
  //    call (or none where before gave none), with free space of pieces' ends, gives back in random order and an
  //    allocation that fails midway
  {
    const uint64_t P = 256 * KB4;
    for (int al : {100, 5}) {
      const uint64_t R = 37 * KB4, cap = 9 * P + 3 * R;
      Tier b(cap, P, al), a(cap, P, al);
      a.f.set_sizes(R, R);
      std::mt19937 rng(11);
      std::vector<char*> held;
      bool same = true;
      for (int k = 0; k < 20000; ++k) {
        if (!held.empty() && rng() % 3 == 0) {
          const size_t i = rng() % held.size();
          b.put(held[i], R), a.put(held[i], R);
          held[i] = held.back(), held.pop_back();
        }
        char* pb = b.take(R);
        char* pa = a.take(R);
        if (pb != pa || b.used != a.used) same = false;
        if (pb) held.push_back(pb);
      }
      CHECK(same);
    }
  }
  // 7. the no-sliver rule (two sizes, 3 and 4 x 4 KB): a range whose rest would be 1-2 x 4 KB is passed over for one
  //    that leaves none or at least 3; none such: the plain best fit
  {
    TierFree f;
    f.set_sizes(3 * KB4, 4 * KB4);
    f.add_piece(b, 32 << 20);
    f.put(b, 4 * KB4);
    f.put(b + 10 * KB4, 5 * KB4);
    f.put(b + 20 * KB4, 7 * KB4);
    CHECK(f.take(3 * KB4) == b + 20 * KB4);  // (4 and 5 would leave 1 and 2)
    CHECK(f.take(4 * KB4) == b);  // (two ranges of 4 now: the first by offset)
    CHECK(f.take(4 * KB4) == b + 23 * KB4);  // (7's rest)
    CHECK(f.take(3 * KB4) == b + 10 * KB4 && f.bytes() == 2 * KB4);  // (only 5 left: the plain best fit)
  }
  // 8. the owner's case (StealthDrifter's B580, the 35B Q3_K_M, #133): records of 1.38 and 1.51 MB, 1 GiB pieces, a
  //    complement of 6.85 GiB (5,086 experts). His end lines (release .06), "RAM tier room: free":
  //      --expert-ram-gb 7.5: 0.39 GB in 1,157 ranges, the largest 1.38 MB, and ~0.39 GB more waiting
  //      --expert-ram-gb 8.5: 1.10 GB in 1,437 ranges
  //    The cache's drops: (a) both sizes at a steady 50 / 50; (b) the mix moving between 90 / 10 and 10 / 90. Columns:
  //    the merged ranges (TierFree of before), the no-sliver rule (now where sizes differ by more than an eighth),
  //    fixed slots at the larger size (his other idea; now where they differ by at most an eighth, as here:
  //    ExpertStore::set_complement). The slabs, one size a piece, tried 2026-12-08: 0.28 / 2.13 GB idle at 7.5,
  //    58,376 evicted on the moving mix, dropped. Idle: bytes counted as the tier's but holding no expert, the mean over the second half. The model
  //    leaves out the records waiting between a demotion's copy and its publishing, so at 7.5 GiB it evicts none at
  //    50 / 50 where his tier evicted all session: his free 0.39 GB in 1,157 ranges against the model's ~0.18 GB in
  //    ~800 sits about 2 x off in bytes, 1.4 x in ranges (his mix is not 50 / 50, and its waiting records split ranges)
  {
    const uint64_t G = 1ull << 30, A = 337 * KB4, B = 369 * KB4;
    const int N = (int)(6.85 * G / ((A + B) / 2));
    const char* name[3] = {"merged ranges", "no slivers", "fixed slots"};
    for (const double gib : {7.5, 8.5})
      for (int drift = 0; drift < 2; ++drift) {
        const uint64_t cap = (uint64_t)(gib * G);
        const int E = 3 * N;
        std::vector<Engine> en;
        for (int k = 0; k < 3; ++k) en.emplace_back(Tier(cap, G, 1000), E);
        en[1].t.f.set_sizes(A, B);
        en[2].t.slot = B;
        std::mt19937 rng(133);
        std::vector<int> c, out;  // (the complement; the experts in the cache)
        std::vector<uint64_t> size(E);
        for (int i = 0; i < E; ++i) size[i] = i % 2 ? B : A;
        for (int i = 0; i < E; ++i) (i < 2 * N ? c : out).push_back(i);
        std::shuffle(c.begin(), c.end(), rng);
        while ((int)c.size() > N) out.push_back(c.back()), c.pop_back();
        for (int id : c)
          for (Engine& e : en) e.demote(id, size[id]);
        const int steps = 300000;
        uint64_t idle[3] = {0, 0, 0};
        for (int step = 0; step < steps; ++step) {
          const double pa = drift ? 0.5 + 0.4 * std::cos(step / 30000.0 * 3.14159265) : 0.5;
          const size_t ib = rng() % c.size();
          const int back = c[ib];
          const bool want_a = (rng() % 1000) / 1000.0 < pa;
          size_t io = rng() % out.size();
          for (int k = 0; k < 64 && (size[out[io]] == A) != want_a; ++k) io = rng() % out.size();
          const int drop = out[io];
          c[ib] = drop, out[io] = back;
          for (Engine& e : en) e.take_back(back), e.demote(drop, size[drop]);
          if (step >= steps / 2)
            for (int k = 0; k < 3; ++k) idle[k] += en[k].t.used - en[k].held();
        }
        printf("%.1f GiB tier, %s mix, %d events:\n", gib, drift ? "moving" : "steady", steps);
        for (int k = 0; k < 3; ++k)
          printf("  %-13s idle %.2f GB (mean), at the end free %.2f GB in %zu ranges, the largest %.2f MB; %d evicted, %d lost\n",
                 name[k], idle[k] / (steps / 2.0) / 1e9, en[k].t.f.bytes() / 1e9, en[k].t.f.ranges(),
                 en[k].t.f.largest() / 1e6, en[k].evicted, en[k].lost);
        if (!drift) CHECK(idle[1] < idle[0]);
        CHECK(idle[1] <= idle[0] + idle[0] / 10);
      }
  }
  // 9. a record taken at its own size and given back at the slot's (2026-12-18, ARC_XHOST=1 in complement mode: the
  //    load read experts into the tier through ram_take): the free range covers the start of the next record, which
  //    the next demotion then gets. So no record comes from ram_take in complement mode: reserve() takes none
  {
    const uint64_t A = 337 * KB4, B = 369 * KB4;
    Tier own(64 * B, 64 * B, 1);
    char* first = own.take(A);
    char* second = own.take(A);
    own.f.put(first, B);  // (the fault: freed at the slot's size)
    char* demoted = own.take(B);
    CHECK(demoted == first && demoted + B > second);  // (it would be written over the second record)

    for (const bool comp : {false, true}) {
      ExpertStore st;
      st.n_expert = 4;
      st.layers.resize(2);
      st.layers[0].rec = A, st.layers[1].rec = B;
      int pieces = 0;
      st.ram_alloc = [&](size_t n) { return fake((uint64_t)pieces++ * n * 2); };
      st.ram_free = [](char*) {};
      st.set_ram(8 * B);
      st.set_complement(comp);
      st.reserve(0, {0, 1});
      CHECK(st.ram_bytes() == (comp ? 0 : 2 * A));
      if (!comp) continue;
      char* p = st.comp_new(A);
      char* q = st.comp_new(A);
      CHECK(p && q && (p + B <= q || q + B <= p));  // (a slot each)
      st.give_back(A, p);
      CHECK(st.comp_new(B) == p);
    }
  }
  // 10. the fill at load (2026-12-18, ARC_XTIER_FILL): records of their own in keys' order, read in file order; it
  //     stops when the tier is full, when room() says no, and leaves no record taken behind a failed read
  {
    const uint64_t A = 337 * KB4, B = 369 * KB4;
    auto run = [&](uint64_t cap, int batches, int bad) {  // (batches: room() says yes so often; bad: that read throws)
      ExpertStore st;
      st.n_expert = 8;
      st.layers.resize(2);
      st.layers[0].rec = A, st.layers[1].rec = B;
      int pieces = 0, reads = 0, asked = 0;
      st.ram_alloc = [&](size_t n) { return fake((uint64_t)pieces++ * n * 2); };
      st.ram_free = [](char*) {};
      st.set_ram(cap);
      st.set_complement(true);
      const std::vector<int> keys = {9, 3, 0, 15, 8, 1, 2, 10};  // (3, 0, 1, 2: layer 0)
      std::vector<std::pair<int, char*>> got;
      bool threw = false;
      ExpertStore::TierFill F;
      try {
        F = st.comp_fill(keys, 3, [&](std::vector<ExpertStore::Req>& r) {
          for (size_t i = 1; i < r.size(); ++i)
            CHECK(r[i - 1].layer * 8 + r[i - 1].expert < r[i].layer * 8 + r[i].expert);
          if (reads++ == bad) throw std::runtime_error("read");
        }, [&](uint64_t piece) {
          CHECK((piece > 0) == (pieces == 0));  // (one 1 GiB piece holds them all)
          return asked++ < batches;
        }, got);
      } catch (const std::exception&) { threw = true; }
      CHECK(threw == (bad >= 0));
      uint64_t bytes = 0;
      for (size_t i = 0; i < got.size(); ++i) {
        CHECK(got[i].first == keys[i]);
        bytes += st.layers[keys[i] / 8].rec;
        for (size_t j = 0; j < i; ++j) CHECK(got[i].second + B <= got[j].second || got[j].second + B <= got[i].second);
      }
      if (!threw) CHECK(F.bytes == bytes && !F.refused);
      // (what the records taken leave of the tier is free: a failed batch's came back)
      size_t left = 0;
      while (st.comp_new(B)) ++left;
      CHECK(left == cap / B - got.size());
      CHECK(threw || F.full == (got.size() == cap / B && got.size() < keys.size()));
      CHECK(threw || F.no_room == (batches < 3 && !F.full));
      return got.size();
    };
    {  // (the second piece refused: full, and said to be refused)
      ExpertStore st;
      st.n_expert = 8;
      st.layers.resize(1);
      st.layers[0].rec = 400ull << 20;
      int pieces = 0;
      st.ram_alloc = [&](size_t) { return pieces++ ? nullptr : fake(0); };
      st.ram_free = [](char*) {};
      st.set_ram(8ull << 30);
      st.set_complement(true);
      std::vector<std::pair<int, char*>> got;
      const auto F = st.comp_fill({0, 1, 2, 3}, 4, [](std::vector<ExpertStore::Req>&) {},
                                  [](uint64_t) { return true; }, got);
      CHECK(got.size() == 2 && F.full && F.refused && !F.no_room);
    }
    CHECK(run(20 * B, 99, -1) == 8);
    CHECK(run(5 * B, 99, -1) == 5);
    CHECK(run(20 * B, 1, -1) == 3);
    CHECK(run(20 * B, 0, -1) == 0);
    CHECK(run(20 * B, 99, 1) == 3);
  }
  // 11. zero-copy hold in complement mode (ARC_XHOST=2): records kept published in the RAM tier while read directly
  //     by the GPU never overlap with subsequent comp_new/give_back operations, and free cleanly when unhooked later
  {
    const uint64_t A = 337 * KB4, B = 369 * KB4;
    ExpertStore st;
    st.n_expert = 8;
    st.layers.resize(2);
    st.layers[0].rec = A, st.layers[1].rec = B;
    int pieces = 0;
    st.ram_alloc = [&](size_t n) { return fake((uint64_t)pieces++ * n * 2); };
    st.ram_free = [](char*) {};
    st.set_ram(8 * B);
    st.set_complement(true);
    std::vector<std::pair<int, char*>> got;
    st.comp_fill({0, 8, 1, 9}, 4, [](std::vector<ExpertStore::Req>&) {}, [](uint64_t) { return true; }, got);
    for (const auto& kv : got) CHECK(st.publish(kv.first / 8, kv.first % 8, kv.second));
    const void* hold0 = st.ram_src(0, 0);
    const void* hold1 = st.ram_src(1, 0);
    CHECK(hold0 && hold1);
    char* c2 = st.comp_new(B);
    char* c3 = st.comp_new(A);
    CHECK(c2 && c3 && st.publish(1, 2, c2) && st.publish(0, 2, c3));
    if (char* u = st.unhook(0, 1)) st.give_back(A, u);
    char* c4 = st.comp_new(B);
    CHECK(c4 && st.publish(1, 3, c4));
    auto no_overlap = [&](const void* a, uint64_t sa, const void* bb, uint64_t sb) {
      const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)bb;
      return pa + sa <= pb || pb + sb <= pa;
    };
    const uint64_t tA = st.tier_bytes(A), tB = st.tier_bytes(B);
    CHECK(no_overlap(hold0, tA, c2, tB) && no_overlap(hold0, tA, c3, tA) && no_overlap(hold0, tA, c4, tB));
    CHECK(no_overlap(hold1, tB, c2, tB) && no_overlap(hold1, tB, c3, tA) && no_overlap(hold1, tB, c4, tB));
    CHECK(st.ram_src(0, 0) == hold0 && st.ram_src(1, 0) == hold1);
    if (char* u = st.unhook(0, 0)) st.give_back(A, u);
    if (char* u = st.unhook(1, 0)) st.give_back(B, u);
    if (char* u = st.unhook(1, 1)) st.give_back(B, u);
    if (char* u = st.unhook(1, 2)) st.give_back(B, u);
    if (char* u = st.unhook(0, 2)) st.give_back(A, u);
    if (char* u = st.unhook(1, 3)) st.give_back(B, u);
    size_t freed = 0;
    while (st.comp_new(B)) ++freed;
    CHECK(freed == 8);
  }
  printf("%d cases, %d failed\n", cases, fails);
  if (fails == 0) printf("ALL OK\n");
  return fails ? 1 : 0;
}
