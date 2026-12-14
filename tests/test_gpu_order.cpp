// A split's GPU order from the measured host links (src/gpu_order.h, issue #113), host only: the ranking (ties keep
// the driver's order, a clearly slower link moves back), the order's parsing, and the cache file (its key, a second
// set of GPUs kept, a changed driver measured again), written in a temporary folder.
// Build: .\build.ps1 tests\test_gpu_order.cpp   Run: .\bin\test_gpu_order.exe   (prints ALL OK)
#include "../src/gpu_order.h"
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
  using gpuorder::Gpu;
  using V = std::vector<int>;
  // three B50s, the driver's first in a PCIe 3.0 x4 slot (the reporter's, #107 / #113): GB/s as the engine logged them
  const std::vector<Gpu> b50{{"0000:1a:00.0/e212", 2.8, 2.9}, {"0000:3d:00.0/e212", 5.6, 6.0}, {"0000:41:00.0/e212", 5.6, 6.0}};
  CHECK(gpuorder::rank(b50) == (V{1, 2, 0}));
  // equal links (within 15 %): the driver's order
  CHECK(gpuorder::rank({{"a", 12.0, 11.8}, {"b", 12.4, 12.1}}) == (V{0, 1}));
  CHECK(gpuorder::rank({{"a", 10.5, 10.5}, {"b", 12.0, 12.0}, {"c", 11.0, 11.5}}) == (V{0, 1, 2}));
  // a link's slower direction counts: fast to host, slow from it, ranks by the slow one
  CHECK(gpuorder::rank({{"a", 3.0, 12.0}, {"b", 11.0, 11.0}}) == (V{1, 0}));
  // the slow card in the middle goes last, the others keep their order
  CHECK(gpuorder::rank({{"a", 12, 12}, {"b", 3, 3}, {"c", 12, 12}, {"d", 11.5, 12}}) == (V{0, 2, 3, 1}));
  // one GPU, none
  CHECK(gpuorder::rank({{"a", 5, 5}}) == (V{0}));
  CHECK(gpuorder::rank({}).empty());
  // parse: each of 0..n-1 once
  V o;
  CHECK(gpuorder::parse("1,2,0", 3, o) && o == (V{1, 2, 0}));
  CHECK(!gpuorder::parse("1,2", 3, o));
  CHECK(!gpuorder::parse("1,1,0", 3, o));
  CHECK(!gpuorder::parse("0,1,3", 3, o));
  CHECK(!gpuorder::parse("0,x,1", 3, o));
  CHECK(!gpuorder::parse("", 1, o));
  // the cache
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("iz_gpu_order_test_" + std::to_string((unsigned)std::rand()));
  fs::create_directories(dir);
  const std::string file = (dir / "gpu_order.txt").string();
  const std::string k = gpuorder::key("26.40.40196.15", b50);
  CHECK(k == "26.40.40196.15;0000:1a:00.0/e212,0000:3d:00.0/e212,0000:41:00.0/e212");
  CHECK(!gpuorder::load(file, k, 3, o));  // (no file yet)
  CHECK(gpuorder::save(file, k, V{1, 2, 0}, "GPU 0 2.8, GPU 1 5.6, GPU 2 5.6 GB/s"));
  CHECK(gpuorder::load(file, k, 3, o) && o == (V{1, 2, 0}));
  CHECK(!gpuorder::load(file, k, 2, o));  // (an order of 3 is not one of 2)
  // another set of GPUs (two of them, ZE_AFFINITY_MASK): its own line, the first kept
  const std::string k2 = gpuorder::key("26.40.40196.15", {b50[1], b50[2]});
  CHECK(gpuorder::save(file, k2, V{0, 1}, "two"));
  CHECK(gpuorder::load(file, k2, 2, o) && o == (V{0, 1}));
  CHECK(gpuorder::load(file, k, 3, o) && o == (V{1, 2, 0}));
  // a new driver: not found (measured again); saving it replaces nothing else
  const std::string k3 = gpuorder::key("26.41.0", b50);
  CHECK(!gpuorder::load(file, k3, 3, o));
  // the same key saved again: replaced, one line for it
  CHECK(gpuorder::save(file, k, V{2, 1, 0}, "again"));
  CHECK(gpuorder::load(file, k, 3, o) && o == (V{2, 1, 0}));
  {
    std::ifstream f(file);
    std::string line;
    int lines = 0;
    while (std::getline(f, line)) ++lines;
    CHECK(lines == 2);
  }
  // a key that is a prefix of another's is not taken for it
  CHECK(!gpuorder::load(file, "26.40.40196.15;0000:1a:00.0/e212", 1, o));
  // note loading & host-link bandwidth parsing
  std::string note;
  const std::string k4 = gpuorder::key("26.42.0", {b50[0], b50[1]});
  const std::string n2 = "GPU 0 0000:1a:00.0/56a0: host -> 1.8, -> host 2.1 GB/s; "
                         "GPU 1 0000:3d:00.0/56a0: host -> 16.5, -> host 16.1 GB/s";
  CHECK(gpuorder::save(file, k4, V{1, 0}, n2));
  CHECK(gpuorder::load(file, k4, 2, o, &note) && o == (V{1, 0}) && note == n2);
  const auto bw2 = gpuorder::parse_note_gbps(note, 2);
  CHECK(bw2.size() == 2 && bw2[0] > 1.79 && bw2[0] < 1.81 && bw2[1] > 16.09 && bw2[1] < 16.11);
  CHECK(gpuorder::parse_note_gbps(note, 3).empty());
  CHECK(gpuorder::parse_note_gbps("GPU 0 x: bad", 1).empty());
  std::error_code ec;
  fs::remove_all(dir, ec);
  if (fails) { printf("%d failed\n", fails); return 1; }
  printf("ALL OK\n");
  return 0;
}
