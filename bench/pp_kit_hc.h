// bench/pp_kit.cpp's hc part: a token's HC mixers (Qwen4 / Flash Next: hc_down1 then hc_up1, the engine's kernels
// from zero/kernels/ops_flashnext.cl) for one token and for the 2-8 rows of a drafter's verification pass, in the
// forms the engine builds, each named by the switch that takes it. For each form and row count:
//   (a) an empty kernel with the form's grid and work-group size: the launch's floor
//   (b) a plain read of the same weight bytes: what the GPU reads in a launch of that size
//   (c) the form without its dot products (-DHC_BENCH_NODOT): the norms, the staging, the gates and the stores
//   (d) the form itself
// in microseconds a call (GPU time, events) and the weights' GB/s, over PK_HC_LAYERS weight copies back to back, so
// that each call's weights come from memory as in a token. Every form of a row count is checked bit for bit against
// the first. Synthetic data, no model. A part of that file.
// usage: pp_kit hc [--rows 1,2,4,8]   env: PK_HC_W (q8s, the default: Qwen4's rows; q8; bf16), PK_HC_LAYERS (80),
//        PK_HC_FAST=1 (the fast mode's build: without the precise mode's two-pass offsets, which only -DHC_UPQ uses),
//        PK_ITERS (12), PK_HC_FORMS (the forms to run and their order, by place: "0,7,7,0")
#pragma once
#include <map>
#include <sstream>

static bool hc_part(ClRt& cl, const std::vector<int>& rows_in) {
  const int E = 2048, HC = 4, LR = 256, N = 272, KP = 256, W = HC * E, KS = 8;  // (Qwen4 35B-A3B's mixers)
  const int NL = env("PK_HC_LAYERS", 80), iters = env("PK_ITERS", 12), M = 16;  // (M: the int8 rows' count, Mp)
  const std::string wname = getenv("PK_HC_W") ? getenv("PK_HC_W") : "q8s";
  const int wf = wname == "q8" ? 0 : wname == "bf16" ? 2 : 1;
  if (wname != "q8" && wname != "q8s" && wname != "bf16") {
    printf("hc: PK_HC_W=%s: q8, q8s or bf16\n", wname.c_str());
    return false;
  }
  std::vector<int> rows;
  for (int r : rows_in)
    if (r >= 1 && r <= 8) rows.push_back(r);
  if (rows.empty()) {
    printf("hc: --rows takes 1 to 8\n");
    return false;
  }
  cl_uint cus = 0;
  clGetDeviceInfo(cl.device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, nullptr);
  const size_t sbb = wf == 0 ? 272 : wf == 1 ? 320 : 512;  // (bytes a superblock of 256 values)
  const size_t bd = (size_t)N * (W / 256) * sbb, bu = (size_t)W * (KP / 256) * sbb;
  printf("\nhc: Qwen4 35B-A3B's mixers (E %d, %d streams, low rank %d, %d down rows), %s rows; %u compute units;\n"
         "    %d weight copies, the median of %d passes, us a call (GPU time). hc_down1 reads %.2f MB, hc_up1 %.2f "
         "MB\n",
         E, HC, LR, N, wname.c_str(), cus, NL, iters, bd / 1e6, bu / 1e6);

  // the weights: down [N][W] and up [W][KP] in the engine's raw forms (the rows past the low rank zero, as the file's)
  std::mt19937 rng(23);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  auto weights = [&](int nrows, int K, int kv) {
    std::vector<uint8_t> b((size_t)nrows * (K / 256) * sbb, 0);
    for (int r = 0; r < nrows; ++r)
      for (int sb = 0; sb < K / 256; ++sb) {
        uint8_t* p = &b[((size_t)r * (K / 256) + sb) * sbb];
        for (int j = 0; j < 256; ++j) {
          const bool on = sb * 256 + j < kv && r < (nrows == N ? LR + HC : nrows);
          const int8_t q = !on ? 0 : wf == 1 ? (int8_t)((int)(rng() % 64) - 32) : (int8_t)((int)(rng() % 255) - 127);
          if (wf == 0) {
            if (j < 8) {
              const uint16_t h = (uint16_t)(0x1800 + rng() % 0x400);  // (half 0.002 .. 0.004)
              memcpy(p + 2 * j, &h, 2);
            }
            p[16 + j] = (uint8_t)q;
          } else if (wf == 1) {
            if (j < 16) {
              // (as Q6_K's: a half times the sub-block's int8)
              const float s = (float)(1024 + r % 1024) / 8388608.0f * (float)((int)(rng() % 127) + 1);
              memcpy(p + 4 * j, &s, 4);
            }
            p[64 + j] = (uint8_t)q;
          } else {
            const float f = on ? 0.03f * nd(rng) : 0.0f;
            uint32_t u;
            memcpy(&u, &f, 4);
            const uint16_t h = (uint16_t)(u >> 16);
            memcpy(p + 2 * j, &h, 2);
          }
        }
      }
    return b;
  };
  const std::vector<uint8_t> wd = weights(N, W, W), wu = weights(W, KP, LR);
  std::vector<uint8_t> wu6;  // (wu's values as -DHC_Q6S rows, 224 bytes a superblock)
  if (wf == 1) {
    wu6.assign((size_t)W * (KP / 256) * 224, 0);
    for (size_t sb = 0; sb < (size_t)W * (KP / 256); ++sb) {
      const uint8_t* p = &wu[sb * sbb];
      uint8_t* o = &wu6[sb * 224];
      const float d = (float)(1024 + sb / (KP / 256) % 1024) / 8388608.0f;
      memcpy(o, &d, 4);
      for (int g = 0; g < 16; ++g) {
        float s;
        memcpy(&s, p + 4 * g, 4);
        o[16 + g] = (uint8_t)(int8_t)std::lround(s / d);
        uint32_t w[3] = {0, 0, 0};
        for (int i = 0; i < 16; ++i) {
          const uint32_t q = (uint32_t)((int)(int8_t)p[64 + 16 * g + i] + 32);
          const int h = i / 4, j = i % 4;
          w[h / 2] |= (q & 15) << (8 * j + 4 * (h % 2)), w[2] |= (q >> 4) << (8 * j + 2 * h);
        }
        memcpy(o + 32 + 12 * g, w, 12);
      }
    }
  }
  std::vector<cl_mem> dW, uW, u6W;
  for (int l = 0; l < NL; ++l) {
    if (wf == 1) {
      u6W.push_back(cl.buffer(CL_MEM_READ_ONLY, wu6.size() + 4096, nullptr));
      CL_CHECK(clEnqueueWriteBuffer(cl.queue, u6W[l], CL_TRUE, 0, wu6.size(), wu6.data(), 0, nullptr, nullptr));
    }
    dW.push_back(cl.buffer(CL_MEM_READ_ONLY, wd.size() + 4096, nullptr));
    uW.push_back(cl.buffer(CL_MEM_READ_ONLY, wu.size() + 4096, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(cl.queue, dW[l], CL_TRUE, 0, wd.size(), wd.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(cl.queue, uW[l], CL_TRUE, 0, wu.size(), wu.data(), 0, nullptr, nullptr));
  }
  // the activations: 8 rows of streams, the norm's weights, the block output and the previous mixer's inject logits
  std::vector<float> res((size_t)8 * W), nw(W), out((size_t)8 * E), lo((size_t)8 * N), rinv(64, 0.0f);
  for (auto& v : res) v = nd(rng);
  for (auto& v : nw) v = 1.0f + 0.1f * nd(rng);
  for (auto& v : out) v = 0.5f * nd(rng);
  for (auto& v : lo) v = nd(rng);
  for (int r = 0; r < 8; ++r)  // (the streams' 1 / rms, as hc_combine_rms gives them to -DHC_RINV)
    for (int c = 0; c < HC; ++c) {
      double ss = 0;
      for (int i = 0; i < E; ++i) ss += (double)res[(size_t)r * W + c * E + i] * res[(size_t)r * W + c * E + i];
      rinv[r * HC + c] = (float)(1.0 / std::sqrt(ss / E + 1e-6));
    }
  cl_mem dres = cl.buffer(CL_MEM_READ_WRITE, res.size() * 4, res.data());
  cl_mem dnw = cl.buffer(CL_MEM_READ_ONLY, nw.size() * 4, nw.data());
  cl_mem dmix = cl.buffer(CL_MEM_READ_WRITE, out.size() * 4, out.data());
  cl_mem dlo = cl.buffer(CL_MEM_READ_WRITE, lo.size() * 4, lo.data());
  cl_mem drinv = cl.buffer(CL_MEM_READ_WRITE, 64 * 4, rinv.data());
  cl_mem dpart = cl.buffer(CL_MEM_READ_WRITE, (size_t)8 * KS * N * 4), dcw = cl.buffer(CL_MEM_READ_WRITE, 64 * 4);
  cl_mem daq = cl.buffer(CL_MEM_READ_WRITE, (size_t)2 * M * E);
  cl_mem dasc = cl.buffer(CL_MEM_READ_WRITE, (size_t)2 * M * E / 8);
  cl_mem dab = cl.buffer(CL_MEM_READ_WRITE, (size_t)2 * M * E / 8), dsink = cl.buffer(CL_MEM_READ_WRITE, 64);
  auto fresh = [&] {  // (the state a check starts from: hc_up1 writes the streams (-DHC_CMB), the mixed row and lo)
    CL_CHECK(clEnqueueWriteBuffer(cl.queue, dres, CL_TRUE, 0, res.size() * 4, res.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(cl.queue, dmix, CL_TRUE, 0, out.size() * 4, out.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(cl.queue, dlo, CL_TRUE, 0, lo.size() * 4, lo.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(cl.queue, drinv, CL_TRUE, 0, 64 * 4, rinv.data(), 0, nullptr, nullptr));
  };

  // the engine's kernels, built as zero/engine_flashnext.h hc_mix builds them, and the two reference kernels
  const auto part = [](const char* f) { return read_file(std::string("zero/kernels/") + f) + "\n"; };
  const std::string ops = part("ops.cl") + part("gemm/tile.h.cl") + part("ops_attn.cl") + part("ops_attn_g.cl") +
                          part("ops_vit.cl") + part("ops_flashnext.cl");
  // (the precise mode, Qwen4's default: the ops parts built with the two passes' offsets into the int8 rows, as
  //  engine.h q2_defs_ gives them, here for M rows of E; hc_up1 -DHC_UPQ then writes the residual rows too)
  const bool fast = env("PK_HC_FAST", 0) != 0;
  const std::string q2 = fast ? std::string()
                              : " -DQ2_AQ=" + std::to_string(M * E) + " -DQ2_SC=" + std::to_string(M * E / 32) +
                                    " -DQ2_AB=" + std::to_string(M * E / 16);
  const std::string base = std::string("-cl-std=CL3.0 -cl-mad-enable -DPP_KIT") + sg_defs(cl) + q2;
  std::map<std::string, cl_program> progs;
  auto kern = [&](const std::string& defs, const char* name) {
    cl_program& p = progs[defs];
    if (!p) p = cl.build(ops, base + defs);
    return cl.kernel(p, name);
  };
  const char* ref_src =
      "__attribute__((intel_reqd_sub_group_size(16)))\n"
      "__kernel void pk_empty(__global uint* out) { if (get_global_id(0) == 0xFFFFFFFFu) out[0] = 0; }\n"
      "__attribute__((intel_reqd_sub_group_size(16)))\n"
      "__kernel void pk_read(__global const uint4* p, uint n, __global uint* out) {\n"
      "  uint4 a = (uint4)0;\n"
      "  for (uint i = get_global_id(0); i < n; i += get_global_size(0)) a ^= p[i];\n"
      "  if ((a.x ^ a.y ^ a.z ^ a.w) == 0x9E3779B9u) out[0] = 1;\n"
      "}\n";
  cl_program rp = cl.build(ref_src, "-cl-std=CL3.0");
  cl_kernel kempty = cl.kernel(rp, "pk_empty"), kread = cl.kernel(rp, "pk_read");

  const std::string wdef = wf == 0 ? "" : wf == 1 ? " -DHC_Q8S" : " -DHC_BF16";
  const std::string shp = " -DHC_SHAPE -DHC_SE=" + std::to_string(E) + " -DHC_SHC=" + std::to_string(HC) +
                          " -DHC_SN=" + std::to_string(N) + " -DHC_SKP=" + std::to_string(KP) +
                          " -DHC_SLR=" + std::to_string(LR);
  const std::string upn = " -DHC_UPN=" + std::to_string(HC), tail = " -DHC_TAIL=" + std::to_string(N - 16);
  // a form: the switch that takes it, and its two kernels' options at r rows ("" for a row count it does not apply to)
  struct Form {
    const char* name;
    int kind;  // 0 the defaults off, 1 DOWN_WAVE, 2 UP1_QUANT, 3 both, 4 DOWN_AHEAD, 5 UP_RT=1, 6 UP_RT=2
  };
  const Form forms[] = {{"the engine with every kind's defaults off", 0},
                        {"ARC_HC_DOWN_WAVE=1 (on by default on the B-series above 1,280 threads)", 1},
                        {"ARC_HC_UP1_QUANT=1 (on by default on Xe-LPG and the B-series)", 2},
                        {"both (the B-series above 1,280 threads)", 3},
                        {"ARC_HC_DOWN_AHEAD=1", 4},
                        {"ARC_HC_UP_RT=1", 5},
                        {"ARC_HC_UP_RT=2", 6},
                        {"ARC_HC_Q6S=1", 7},
                        {"ARC_HC_Q6S=1 with ARC_HC_UP1_QUANT=1", 8},
                        {"ARC_HC_DOWN_XT4=1 (on by default on Alchemist and the 140T)", 9}};
  const char* only = getenv("PK_HC_FORMS");  // (the forms to time, their places in the list above: "0,7,7,0")
  struct Defs {
    bool on = false, cmb = false, tl = false, upq = false, q6 = false;
    std::string dn, up;
  };
  auto defs_of = [&](int kind, int r) {
    Defs d;
    const bool one = r == 1;
    if (((kind >= 1 && kind <= 3) || kind == 7 || kind == 8) && !one) return d;
    if ((kind == 7 || kind == 8) && wf != 1) return d;
    if (((kind == 5 || kind == 6) && one) || (kind == 4 && wf == 2)) return d;
    d.on = true;
    const std::string rt = one ? std::string() : " -DHC_RT=" + std::to_string(r);
    if (one) {  // (one token: the combine inside the mixer (ARC_HC_CFUSE, on), the shape, every stream's dots first)
      d.cmb = true, d.tl = kind == 1 || kind == 3, d.upq = kind == 2 || kind == 3 || kind == 8;
      d.dn = wdef + shp + " -DHC_CMB" + (d.tl ? tail : std::string());
      d.up = wdef + upn + shp + " -DHC_CMB" + (d.upq ? " -DHC_UPQ" : "");
    } else {  // (a verification pass: the streams' norms from hc_combine_rms (ARC_HC_RINV, on), the up's plain form)
      d.dn = rt + wdef + " -DHC_RINV" + shp;
      const std::string skpc = " -DHC_SKPC=" + std::to_string((KP + 255) / 256 * 256);  // (as the engine pads it)
      d.up = rt + wdef + (kind >= 5 && kind <= 8 ? upn : std::string()) + (kind == 6 ? shp : skpc);
    }
    if (kind == 4) d.dn += " -DHC_WAHEAD";
    if (kind == 9) d.dn += " -DHC_XT4";
    if (kind == 7 || kind == 8) {
      d.q6 = true;
      d.up = " -DHC_Q6S" + d.up.substr(wdef.size());
    }
    return d;
  };
  struct Ks {
    cl_kernel dn, up;
  };
  auto launch = [&](const Defs& d, const Ks& k, int l, cl_event* e1, cl_event* e2) {
    int r0 = 0, e = E, hc = HC, n = N, lr = LR, kp = KP, off = LR, mm = M;
    float eps = 1e-6f;
    set_args(k.dn, 0, dres, r0, dnw, e, hc, eps, dW[l], n, dpart, drinv);
    if (d.cmb) set_args(k.dn, 10, dmix, dlo, off, dcw);
    size_t g1[2] = {(size_t)256 * ((N + 15) / 16 - (d.tl ? 1 : 0)), (size_t)KS}, l1[2] = {256, 1};
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k.dn, 2, nullptr, g1, l1, 0, nullptr, e1));
    set_args(k.up, 0, dres, r0, dnw, drinv, dpart, n, dlo, lr, kp, e, hc, d.q6 ? u6W[l] : uW[l], dmix);
    if (d.cmb) set_args(k.up, 13, dcw);
    if (d.upq) set_args(k.up, d.cmb ? 14 : 13, daq, dasc, dab, mm);
    size_t g2 = d.upq ? (size_t)512 * (E / 32) : (size_t)256 * ((E + 15) / 16), l2 = d.upq ? 512 : 256;
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k.up, 1, nullptr, &g2, &l2, 0, nullptr, e2));
  };
  // the median over the passes of the mean call: fn(l, e1, e2) enqueues one call of each of two kernels
  auto timed = [&](const std::function<void(int, cl_event*, cl_event*)>& fn, double& t1, double& t2) {
    std::vector<double> a1, a2;
    for (int it = 0; it < iters + 1; ++it) {
      std::vector<cl_event> e1(NL), e2(NL);
      for (int l = 0; l < NL; ++l) fn(l, &e1[l], &e2[l]);
      CL_CHECK(clFinish(cl.queue));
      double s1 = 0, s2 = 0;
      for (int l = 0; l < NL; ++l) {
        s1 += ClRt::event_ms(e1[l]), s2 += ClRt::event_ms(e2[l]);
        clReleaseEvent(e1[l]), clReleaseEvent(e2[l]);
      }
      if (it) a1.push_back(s1 / NL * 1e3), a2.push_back(s2 / NL * 1e3);  // (the first pass: warm-up)
    }
    t1 = median(a1), t2 = median(a2);
  };
  auto grab = [&](cl_mem b, size_t bytes) {
    std::vector<uint8_t> v(bytes);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, b, CL_TRUE, 0, bytes, v.data(), 0, nullptr, nullptr));
    return v;
  };
  // (b), per row count the same: the weights of each copy read by a plain kernel, 4 loads of 16 bytes a lane (the
  //  grid sized to the bytes: a fixed grid of many groups a compute unit left most lanes idle, 25 GB/s on Xe-LPG)
  double rd = 0, ru = 0;
  {
    const cl_uint n1 = (cl_uint)(bd / 16), n2 = (cl_uint)(bu / 16);
    const size_t l = 256, g1 = (n1 / 4 + l - 1) / l * l, g2 = (n2 / 4 + l - 1) / l * l;
    timed([&](int li, cl_event* e1, cl_event* e2) {
            set_args(kread, 0, dW[li], n1, dsink);
            CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kread, 1, nullptr, &g1, &l, 0, nullptr, e1));
            set_args(kread, 0, uW[li], n2, dsink);
            CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kread, 1, nullptr, &g2, &l, 0, nullptr, e2));
          }, rd, ru);
  }
  auto gbs = [](size_t b, double us) { return us > 0 ? b / us / 1e3 : 0.0; };
  bool ok = true;
  // each row count's first form's outputs, for the others' check
  std::map<int, std::vector<std::vector<uint8_t>>> ref;
  std::vector<Form> run_forms(std::begin(forms), std::end(forms));
  if (only) {
    run_forms.clear();
    std::stringstream ss(only);
    for (std::string x; std::getline(ss, x, ',');) {
      const int i = atoi(x.c_str());
      if (i >= 0 && i < (int)std::size(forms)) run_forms.push_back(forms[i]);
    }
  }
  for (const Form& f : run_forms) {
    std::vector<int> rs;
    for (int r : rows)
      if (defs_of(f.kind, r).on) rs.push_back(r);
    if (rs.empty()) continue;
    printf("\n%s\n  rows | (a) empty dn / up | (b) read dn / up (GB/s)    | (c) no dots dn / up | (d) hc_down1 (GB/s)"
           "  | hc_up1 (GB/s)      | both    | check\n", f.name);
    std::vector<std::string> notes;
    for (int r : rs) {
      const Defs d = defs_of(f.kind, r);
      const Ks k{kern(d.dn, "hc_down1"), kern(d.up, "hc_up1")};
      const Ks z{kern(d.dn + " -DHC_BENCH_NODOT", "hc_down1"), kern(d.up + " -DHC_BENCH_NODOT", "hc_up1")};
      // the check: one call from the fresh state, the outputs against the row count's first form
      fresh();
      launch(d, k, 0, nullptr, nullptr);
      CL_CHECK(clFinish(cl.queue));
      std::vector<std::vector<uint8_t>> o = {grab(dmix, (size_t)r * E * 4), grab(dlo, (size_t)r * N * 4),
                                             grab(dres, (size_t)r * W * 4)};
      std::string chk;
      auto it = ref.find(r);
      if (it == ref.end()) {
        ref[r] = o, chk = "(the reference)";
      } else {
        const char* nm[3] = {"mixed", "lo", "streams"};
        for (int j = 0; j < 3; ++j)
          if (o[j] != it->second[j]) chk += std::string(chk.empty() ? "DIFFERENT:" : "") + " " + nm[j];
        if (chk.empty()) chk = "bit for bit";
        else ok = false;
      }
      {  // (the outputs' hash: the same kit against two kernel files' builds, bit for bit across them)
        uint64_t hh = 1469598103934665603ull;
        for (const auto& v : o)
          for (uint8_t x : v) hh = (hh ^ x) * 1099511628211ull;
        char hs[24];
        snprintf(hs, sizeof hs, " %012llX", (unsigned long long)(hh & 0xFFFFFFFFFFFFull));
        chk += hs;
      }
      double ea = 0, eb = 0, za = 0, zb = 0, ta = 0, tb = 0;
      {
        const size_t g1[2] = {(size_t)256 * ((N + 15) / 16 - (d.tl ? 1 : 0)), (size_t)KS}, l1[2] = {256, 1};
        const size_t g2 = d.upq ? (size_t)512 * (E / 32) : (size_t)256 * ((E + 15) / 16), l2 = d.upq ? 512 : 256;
        set_args(kempty, 0, dsink);
        timed([&](int, cl_event* e1, cl_event* e2) {
                CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kempty, 2, nullptr, g1, l1, 0, nullptr, e1));
                CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kempty, 1, nullptr, &g2, &l2, 0, nullptr, e2));
              }, ea, eb);
      }
      timed([&](int l, cl_event* e1, cl_event* e2) { launch(d, z, l, e1, e2); }, za, zb);
      timed([&](int l, cl_event* e1, cl_event* e2) { launch(d, k, l, e1, e2); }, ta, tb);
      printf("  %4d | %7.1f / %7.1f | %6.1f (%4.0f) / %6.1f (%4.0f) | %8.1f / %7.1f | %7.1f us (%5.1f) |"
             " %6.1f us (%5.1f) | %6.1f | %s\n",
             r, ea, eb, rd, gbs(bd, rd), ru, gbs(bu, ru), za, zb, ta, gbs(bd, ta), tb,
             gbs(d.q6 ? bu / 320 * 224 : bu, tb), ta + tb,
             chk.c_str());
      std::ostringstream n;
      n << "  rows " << r << ": hc_down1" << (d.dn.empty() ? " (none)" : d.dn) << " | hc_up1"
        << (d.up.empty() ? " (none)" : d.up) << " | spill " << cl.spill_bytes(k.dn) << " / " << cl.spill_bytes(k.up);
      notes.push_back(n.str());
    }
    printf("  the options (beside -cl-std=CL3.0 -cl-mad-enable%s%s), and the bytes each kernel spills:\n",
           sg_defs(cl).c_str(), fast ? "" : " and the two-pass offsets");
    for (const std::string& s : notes) printf("%s\n", s.c_str());
  }
  printf("\nhc: %s\n", ok ? "every form bit for bit with its row count's first" : "A FORM DIFFERS, see above");
  return ok;
}
