// The GPU order from alike cards' measured host links (issue #113), where the user chose none: the ranking and its
// cache, host only. A one-GPU run takes the first of it (#162).
// GPU 0 of a split takes the largest shares (the shared expert, the head) and the server's threads work on it, so it
// should be the best-linked card. zero/clrt.h (ClRt::link_order) times each GPU's copies to and from host memory before
// GPU 0 is chosen, ranks them here, and keeps the order in the data folder (gpu_order.txt), keyed by the driver and the
// GPUs, so later starts reuse it; a new driver or other GPUs measure again. ARC_GPU_ORDER set by hand overrides it.
// The test: tests/test_gpu_order.cpp.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace gpuorder {

// one GPU of the split: an id (its PCI address and device ID) and its timed links, GB/s
struct Gpu {
  std::string id;
  double h2d = 0, d2h = 0;
  double gbps() const { return std::min(h2d, d2h); }  // (a link is as good as its slower direction)
};

// The order: again and again, of the GPUs left, the first in the driver's order whose link is within `tie` of the
// best left. Links within 15 % of each other are a tie (run-to-run noise on one card is a few %), so equal cards keep
// the driver's order and only a clearly slower link (an x4 slot next to x8 ones) moves back.
inline std::vector<int> rank(const std::vector<Gpu>& g, double tie = 0.15) {
  std::vector<int> left(g.size()), out;
  std::iota(left.begin(), left.end(), 0);
  while (!left.empty()) {
    double best = 0;
    for (int i : left) best = std::max(best, g[(size_t)i].gbps());
    auto it = std::find_if(left.begin(), left.end(), [&](int i) { return g[(size_t)i].gbps() >= best * (1 - tie); });
    out.push_back(*it);
    left.erase(it);
  }
  return out;
}

// the cache key: the driver's version and the GPUs in the driver's order
inline std::string key(const std::string& driver, const std::vector<Gpu>& g) {
  std::string k = driver + ";";
  for (size_t i = 0; i < g.size(); ++i) k += (i ? "," : "") + g[i].id;
  return k;
}

inline std::string join(const std::vector<int>& o) {
  std::string s;
  for (size_t i = 0; i < o.size(); ++i) s += (i ? "," : "") + std::to_string(o[i]);
  return s;
}

// "1,2,0" to an order of n GPUs: false unless it names each of 0..n-1 once
inline bool parse(const std::string& s, size_t n, std::vector<int>& o) {
  o.clear();
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty() || part.find_first_not_of("0123456789") != std::string::npos) return false;
    o.push_back(atoi(part.c_str()));
  }
  if (o.size() != n) return false;
  std::vector<int> t = o;
  std::sort(t.begin(), t.end());
  for (size_t i = 0; i < n; ++i)
    if (t[i] != (int)i) return false;
  return true;
}

// The cache file: a line per set of GPUs, "key<TAB>order<TAB>note" (the note: the links as measured, for people).
// load: the order kept for this key, if it is one of n GPUs (optional note_out receives the 3rd column)
inline bool load(const std::filesystem::path& file, const std::string& k, size_t n, std::vector<int>& o,
                 std::string* note_out = nullptr) {
  std::ifstream f(file);
  std::string line;
  while (std::getline(f, line)) {
    const size_t t1 = line.find('\t');
    if (t1 == std::string::npos || line.compare(0, t1, k) != 0 || t1 != k.size()) continue;
    const size_t t2 = line.find('\t', t1 + 1);
    if (!parse(line.substr(t1 + 1, t2 == std::string::npos ? std::string::npos : t2 - t1 - 1), n, o)) return false;
    if (note_out) *note_out = t2 != std::string::npos ? line.substr(t2 + 1) : std::string();
    return true;
  }
  return false;
}

// Parse "GPU 0 <id>: host -> <h2d>, -> host <d2h> GB/s; ..." into min(h2d, d2h) per driver GPU 0..n-1.
inline std::vector<double> parse_note_gbps(const std::string& note, size_t n) {
  if (n == 0 || note.empty()) return {};
  std::vector<double> out(n, 0.0);
  for (size_t k = 0; k < n; ++k) {
    const std::string tag = "GPU " + std::to_string(k) + " ";
    size_t pos = note.rfind(tag, 0) == 0 ? 0 : note.find("; " + tag);
    if (pos == std::string::npos) return {};
    const size_t end = note.find("; ", pos + 2);
    const std::string seg = note.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
    const size_t p_h2d = seg.find("host -> ");
    const size_t p_d2h = seg.find("-> host ");
    if (p_h2d == std::string::npos || p_d2h == std::string::npos) return {};
    const double h2d = strtod(seg.c_str() + p_h2d + 8, nullptr);
    const double d2h = strtod(seg.c_str() + p_d2h + 8, nullptr);
    const double bw = std::min(h2d, d2h);
    if (!(bw > 0.0)) return {};
    out[k] = bw;
  }
  return out;
}

// save: this key's line replaced (other keys' lines kept), written to a temporary file and renamed over the old one
inline bool save(const std::filesystem::path& file, const std::string& k, const std::vector<int>& o,
                 const std::string& note) {
  std::vector<std::string> keep;
  {
    std::ifstream f(file);
    std::string line;
    while (std::getline(f, line)) {
      const size_t t1 = line.find('\t');
      if (t1 != std::string::npos && !(t1 == k.size() && line.compare(0, t1, k) == 0)) keep.push_back(line);
    }
  }
  keep.push_back(k + "\t" + join(o) + "\t" + note);
  std::filesystem::path tmp = file;
  tmp += ".tmp";
  {
    std::ofstream f(tmp, std::ios::trunc);
    if (!f) return false;
    for (const std::string& l : keep) f << l << "\n";
    if (!f) return false;
  }
  std::error_code ec;
  std::filesystem::rename(tmp, file, ec);
  if (ec) std::filesystem::remove(tmp, ec);
  return !ec;
}

}  // namespace gpuorder
