// Part of the non-GEMM kernels (zero/kernels/ops*.cl, KernelParts in zero/clrt.h): built after the parts before
// it, whose definitions it uses. Qwen3.8 Flash Next: hyper-connections, the PLE n-gram table, QSA sparse attention, and the fused
// single-token mixers (hc_down1 / hc_up1).

// v = the rounding residual of quant_store16's int8 values (v - q * amax / 127, the same values and scale)
inline void quant_res16(float* v, int act32) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmax(amax, fabs(v[i]));
  if (act32) amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  else amax = sub_group_reduce_max(amax);
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f, d = amax / 127.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = fma(-(float)convert_int_rte(v[i] * inv), d, v[i]);
}

// ---- Qwen3.8 Flash Next (qwen4exp) hyper-connections (docs/flash-next-spec.md). The residual of a token is HC
// streams of E floats ([M][HC*E], stream c at c*E); E is a multiple of 256, so every superblock of a row lies in
// one stream.

// xn = per-stream RMS norm of res times w ([HC][E]), stored as f32 and quantized for the low-rank down projection
// (K = HC*E); source rows r0 + m. grid (256, M), local (256, 1); rows >= M_valid store zeros.
// The options of a prompt chunk's fused form (ARC_HC_CNORM, engine_flashnext.h), each with its arguments at the end:
//  -DHN_ADD: the combine just before this mixer (hc_combine: res += 2 sigmoid(inject / HC) * out) done here: the sums
//    read the streams' new values, the second loop (after the sums' barrier, each work-item its own values) stores
//    them;
//  -DHN_RINV: the streams' 1 / rms stored, [HC][M], zero for rows >= M_valid; -DHN_NOXN: xn not stored (hc_upmix
//    -DHX_RES computes it from res, w and these);
//  -DHN_RES: the int8 rows' rounding residual quantized into rows of its own, as hc_xn_quant_res does from xn.
#ifdef HN_ADD
#define HN_X(j) (xr[j] + wc[(j) / E] * out[(size_t)m * E + (j) % E])
#else
#define HN_X(j) xr[j]
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_norm_quant(__global float* res, int r0, __global const float* w, int E, int HC, int M,
                            int M_valid, float eps, __global float* xn, __global char* aq, __global float* asc,
                            __global ushort* absum, int act32
#ifdef HN_ADD
                            , __global const float* out, __global const float* inject, int ld, int off
#endif
#ifdef HN_RINV
                            , __global float* rinv
#endif
#ifdef HN_RES
                            , __global char* rq, __global float* rqs, __global ushort* rqb
#endif
                            ) {
  const int m = get_group_id(1), HCE = HC * E, lane = get_sub_group_local_id(), sg = get_sub_group_id();
  const bool valid = m < M_valid;
  __global float* xr = res + (size_t)(r0 + m) * HCE;
  __local float rs[16];
#ifdef HN_SLM
  // (-DHN_SLM=<HC x E>, ARC_HC_CNORM_SLM, with -DHN_VEC: the streams' values the sums' loop reads (with -DHN_ADD after
  //  the combine) kept in local memory for the norm's loop, which then reads neither the streams nor the combine's
  //  operand again; the sums as before, the same values: the same bits; HC x E floats a work-group)
#ifndef HN_VEC
#error "HN_SLM takes HN_VEC"
#endif
  __local float xs[HN_SLM];
#endif
#ifdef HN_ADD
  __local float wc[16];
  if (valid && get_local_id(0) < HC)
    wc[get_local_id(0)] = 2.0f / (1.0f + exp(-inject[(size_t)m * ld + off + get_local_id(0)] / (float)HC));
  barrier(CLK_LOCAL_MEM_FENCE);
#endif
#ifdef HN_HC
  // (-DHN_HC=<HC>: every stream's values read in one loop, a position's HC streams side by side, instead of a stream's
  //  reads waiting for the last stream's reduction; each stream's sum over its positions in the same order, then the
  //  same reductions: the same bits)
  float ssv[HN_HC];
#pragma unroll
  for (int c = 0; c < HN_HC; ++c) ssv[c] = 0.0f;
  if (valid)
    for (int i = get_local_id(0); i < E; i += get_local_size(0)) {
#pragma unroll
      for (int c = 0; c < HN_HC; ++c) {
        const float x = HN_X(c * E + i);
#ifdef HN_SLM
        xs[c * E + i] = x;
#endif
        ssv[c] += x * x;
      }
    }
#pragma unroll
  for (int c = 0; c < HN_HC; ++c) {
    const float ss = work_group_reduce_add(ssv[c]);
#else
  for (int c = 0; c < HC; ++c) {
    float ss = 0.0f;
    if (valid)
      for (int i = get_local_id(0); i < E; i += get_local_size(0)) {
        const float x = HN_X(c * E + i);
#ifdef HN_SLM
        xs[c * E + i] = x;
#endif
        ss += x * x;
      }
    ss = work_group_reduce_add(ss);
#endif
    if (get_local_id(0) == 0) rs[c] = rsqrt(ss / E + eps);
#ifdef HN_RINV
    if (get_local_id(0) == 0) rinv[(size_t)c * M + m] = valid ? rsqrt(ss / E + eps) : 0.0f;
#endif
  }
  // (-DHN_ADD: the loop below stores streams the one above read. A local fence is enough in practice: the
  //  sums' reduction, done by here, needs those reads finished. With CLK_GLOBAL_MEM_FENCE added: the same logits, but
  //  -4 % on the laptop, Qwen4 fast pp4096 542 -> 519 tok/s, the two in turns, 2026-12-15)
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = sg; s < HCE / 256; s += get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane, c = (s * 256) / E;
    const float r = rs[c];
    float v[16];
#ifdef HN_VEC
    // (-DHN_VEC, ARC_HC_CNORM_VEC: the lane's 16 values read and written as one 64-byte vector each (the streams, the
    //  combine's operand, w), the scalar loop's per-element loads and stores below otherwise; the same operations on
    //  the same values, element by element: the same bits)
#ifdef HN_SLM
    const float16 xv = valid ? vload16(0, xs + base) : (float16)0.0f;
#ifdef HN_ADD
    if (valid) vstore16(xv, 0, xr + base);
#endif
#else
    float16 xv = valid ? vload16(0, xr + base) : (float16)0.0f;
#ifdef HN_ADD
    if (valid) {
      xv = xv + wc[c] * vload16(0, out + (size_t)m * E + base % E);
      vstore16(xv, 0, xr + base);
    }
#endif
#endif
    const float16 vv = valid ? xv * r * vload16(0, w + base) : (float16)0.0f;
    vstore16(vv, 0, v);
#else
#pragma unroll
    for (int i = 0; i < 16; ++i) {
#ifdef HN_ADD
      const float x = valid ? HN_X(base + i) : 0.0f;
      if (valid) xr[base + i] = x;
#else
      const float x = valid ? xr[base + i] : 0.0f;
#endif
      v[i] = valid ? x * r * w[base + i] : 0.0f;
    }
#endif
#ifndef HN_NOXN
#ifdef HN_VEC
    vstore16(vload16(0, v), 0, xn + (size_t)m * HCE + base);
#else
#pragma unroll
    for (int i = 0; i < 16; ++i) xn[(size_t)m * HCE + base + i] = v[i];
#endif
#endif
    quant_store16(v, s, m, M, HCE, aq, asc, absum, act32);
#ifdef HN_RES
    quant_res16(v, act32);
    quant_store16(v, s, m, M, HCE, rq, rqs, rqb, act32);
#endif
  }
}

// A router in f32: f32 input rows x [T][K] against BF16 weight rows (Flash Next's precise mode) (the file's own, exact in f32), RT rows x TT tokens
// per sub-group so that each weight and input load serves several products (one row x one token per sub-group re-reads
// the weights for every token: 744 ms of a 4K prompt). grid (16 * N / RT, ceil(T / TT)), local (16, 1)
// -DW_F32: f32 weight rows (a router that is F32 in its file: Qwen4's)
#ifdef W_F32
#define GW_T float
#else
#define GW_T ushort
#endif
#ifndef RT
#define RT 4
#endif
#ifndef TT
#define TT 4
#endif
// (-DMROUTE, one row and one token a sub-group: the routing after the logits, moe.cl's mroute block in front)
#ifndef MROUTE
#define MR_ARG
#define MR_EPI(lg, r0, rows)
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_bf16(__global const float* x, int K, __global const GW_T* w, int N, int T, __global float* out,
                        int ldo MR_ARG) {
  const int n0 = get_global_id(0) / 16 * RT, t0 = get_global_id(1) * TT, lane = get_sub_group_local_id();
  float acc[RT][TT];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[r][t] = 0.0f;
  for (int i = lane; i < K / 4; i += 16) {
    float4 a[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) a[t] = t0 + t < T ? vload4(i, x + (size_t)(t0 + t) * K) : (float4)0.0f;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
#ifdef W_F32
      const float4 b = vload4(i, w + (size_t)min(n0 + r, N - 1) * K);
#else
      const ushort4 u = vload4(i, w + (size_t)min(n0 + r, N - 1) * K);
      const float4 b = (float4)(as_float((uint)u.x << 16), as_float((uint)u.y << 16), as_float((uint)u.z << 16),
                                as_float((uint)u.w << 16));
#endif
#pragma unroll
      for (int t = 0; t < TT; ++t) acc[r][t] += a[t].x * b.x + a[t].y * b.y + a[t].z * b.z + a[t].w * b.w;
    }
  }
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int t = 0; t < TT; ++t) {
      const float s = sub_group_reduce_add(acc[r][t]);
      if (lane == 0 && n0 + r < N && t0 + t < T) out[(size_t)(t0 + t) * ldo + n0 + r] = s;
    }
  MR_EPI(out, n0, RT)
}

// silu(lo / HC) of the low-rank activations ([M][LR], row stride LD), padded with zeros to KP (a multiple of 256) and quantized
// for the up projection. grid (16 * KP / 256, M), local (16, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_lo_quant(__global const float* lo, int LR, int LD, int KP, int HC, int M, int M_valid, __global char* aq,
                          __global float* asc, __global ushort* absum, int act32) {
  const int m = get_global_id(1), s = get_group_id(0), lane = get_sub_group_local_id();
  const float inv_hc = 1.0f / (float)HC;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int k = s * 256 + 16 * lane + i;
    v[i] = m < M_valid && k < LR ? silu(lo[(size_t)m * LD + k] * inv_hc) : 0.0f;
  }
  quant_store16(v, s, m, M, KP, aq, asc, absum, act32);
}

// The rounding residual of hc_lo_quant (same values and scales: v - q * amax / 127), quantized for a second up pass
// that accumulates (ARC_HC_F32=4: two-pass int8 up input). grid (16 * KP / 256, M), local (16, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_lo_quant_res(__global const float* lo, int LR, int LD, int KP, int HC, int M, int M_valid,
                              __global char* aq, __global float* asc, __global ushort* absum, int act32) {
  const int m = get_global_id(1), s = get_group_id(0), lane = get_sub_group_local_id();
  const float inv_hc = 1.0f / (float)HC;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int k = s * 256 + 16 * lane + i;
    v[i] = m < M_valid && k < LR ? silu(lo[(size_t)m * LD + k] * inv_hc) : 0.0f;
  }
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmax(amax, fabs(v[i]));
  if (act32) amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  else amax = sub_group_reduce_max(amax);
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f, d = amax / 127.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] -= (float)convert_int_rte(v[i] * inv) * d;
  quant_store16(v, s, m, M, KP, aq, asc, absum, act32);
}

// ARC_HC_W8 (2026-12-08): the down projection's second pass, the rounding residual of hc_norm_quant's int8 rows (the
// same values from xn and the same scales, v - q * amax / 127) quantized again. grid (16 * K / 256, M), local (16, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_xn_quant_res(__global const float* xn, int K, int M, int M_valid, __global char* aq,
                              __global float* asc, __global ushort* absum, int act32) {
  const int m = get_global_id(1), s = get_group_id(0), lane = get_sub_group_local_id();
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = m < M_valid ? xn[(size_t)m * K + s * 256 + 16 * lane + i] : 0.0f;
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmax(amax, fabs(v[i]));
  if (act32) amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  else amax = sub_group_reduce_max(amax);
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f, d = amax / 127.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] -= (float)convert_int_rte(v[i] * inv) * d;
  quant_store16(v, s, m, M, K, aq, asc, absum, act32);
}

#ifdef HC_Q6S  // (the Q6S rows, 224 bytes a superblock: described at HC_SBB below)
// (values 4 h .. 4 h + 3 of a sub-block's three words as signed bytes, Q8S's word h: the two planes put together, then
//  32 taken off each byte with no borrow between them)
inline uint hc_q6(const uint* w, int h) {
  const uint b = ((w[h / 2] >> (4 * (h % 2))) & 0x0F0F0F0Fu) | (((w[2] >> (2 * h)) & 0x03030303u) << 4);
  return ((b | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}
#endif
// ARC_HC_W8 (2026-12-08): C[m][n] (+)= W[n] . x[m] for the mixers' Q8S rows (Qwen4's up projections: per 16 values an f32
// scale, the values int8; engine_load.h hc_q8s_rows) against int8 activation rows with one scale per 256 (aq / asc, as
// quant_store16 writes them without act32). Each 16 values' int32 DP4a sum times its weight scale, summed in order,
// times the activation scale, summed over the superblocks; acc: added to C (the residual's second pass).
// HCF_ROWS rows a work-group (16), one column a work-item. grid (256 * ceil(N / 256), ceil(M / HCF_ROWS)), local (256)
#ifndef HCF_ROWS
#define HCF_ROWS 16
#endif
__kernel void hc_gemm_q8s(__global const char* aq, __global const float* asc, int K, __global const uchar* wq, int N,
                          __global float* C, int ldc, int M, int acc) {
  __local int xs[HCF_ROWS * 64];
  __local float xsc[HCF_ROWS];
  const int li = get_local_id(0), ls = get_local_size(0), n = get_global_id(0), m0 = get_group_id(1) * HCF_ROWS,
            nsb = K / 256;
  float out[HCF_ROWS];
#pragma unroll
  for (int t = 0; t < HCF_ROWS; ++t) out[t] = 0.0f;
#ifdef Q2_AQ
  const int npass = 2;  // (a two-pass model: the residual's rows Q2_AQ bytes / Q2_SC floats further on)
#else
  const int npass = 1;
#endif
  for (int it = 0; it < nsb * npass; ++it) {
    const int sb = it / npass, ps = it % npass;
    __global const char* a = aq;
    __global const float* as = asc;
#ifdef Q2_AQ
    if (ps) a += Q2_AQ, as += Q2_SC;
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = li; i < HCF_ROWS * 64; i += ls) {
      const int t = i / 64, m = m0 + t;
      xs[i] = m < M ? ((__global const int*)(a + (size_t)m * K + sb * 256))[i % 64] : 0;
    }
    if (li < HCF_ROWS) xsc[li] = m0 + li < M ? as[(size_t)sb * M + m0 + li] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (n < N) {
#ifdef HC_Q6S
      __global const uchar* p = wq + ((size_t)n * nsb + sb) * 224;
      const float16 s = *(__global const float*)p * convert_float16(vload16(0, (__global const char*)p + 16));
      __global const uint* q = (__global const uint*)(p + 32);
#else
      __global const uchar* p = wq + ((size_t)n * nsb + sb) * 320;
      const float16 s = vload16(0, (__global const float*)p);
      __global const int* q = (__global const int*)(p + 64);
#endif
      const float sg[16] = {s.s0, s.s1, s.s2, s.s3, s.s4, s.s5, s.s6, s.s7, s.s8, s.s9, s.sa, s.sb, s.sc, s.sd, s.se, s.sf};
      for (int g = 0; g < 16; ++g) {
#ifdef HC_Q6S
        const uint3 q3 = vload3(g, q);
        const uint w3[3] = {q3.x, q3.y, q3.z};
        const int4 w = as_int4((uint4)(hc_q6(w3, 0), hc_q6(w3, 1), hc_q6(w3, 2), hc_q6(w3, 3)));
#else
        const int4 w = vload4(g, q);
#endif
#pragma unroll
        for (int t = 0; t < HCF_ROWS; ++t) {
          int d = dot_4x8packed_ss_int(xs[t * 64 + 4 * g], w.x);
          d = dot_4x8packed_ss_int(xs[t * 64 + 4 * g + 1], w.y) + d;
          d = dot_4x8packed_ss_int(xs[t * 64 + 4 * g + 2], w.z) + d;
          d = dot_4x8packed_ss_int(xs[t * 64 + 4 * g + 3], w.w) + d;
          out[t] = fma(sg[g] * (float)d, xsc[t], out[t]);
        }
      }
    }
  }
  if (n < N)
#pragma unroll
    for (int t = 0; t < HCF_ROWS; ++t) {
      const int m = m0 + t;
      if (m < M) C[(size_t)m * ldc + n] = acc ? C[(size_t)m * ldc + n] + out[t] : out[t];
    }
}

// ARC_HC_W8 for the mixers' Q4S rows (2026-12-22, #125: Q4_K up projections; zero/hc_rows.h q4s_sb): hc_gemm_q8s's
// work, with per 32 values a scale s and a min m: s x (the int32 DP4a sum of q x a) - m x (the sum of the activations'
// int8 values a), times the activation scale. The 4-bit steps spread to bytes in the registers; the activations' sums
// made once a work-group in local memory. Same grid, rows and arguments as hc_gemm_q8s
__kernel void hc_gemm_q4s(__global const char* aq, __global const float* asc, int K, __global const uchar* wq, int N,
                          __global float* C, int ldc, int M, int acc) {
  __local int xs[HCF_ROWS * 64];
  __local int xsum[HCF_ROWS * 8];
  __local float xsc[HCF_ROWS];
  const int li = get_local_id(0), ls = get_local_size(0), n = get_global_id(0), m0 = get_group_id(1) * HCF_ROWS,
            nsb = K / 256;
  float out[HCF_ROWS];
#pragma unroll
  for (int t = 0; t < HCF_ROWS; ++t) out[t] = 0.0f;
#ifdef Q2_AQ
  const int npass = 2;  // (a two-pass model: the residual's rows Q2_AQ bytes / Q2_SC floats further on)
#else
  const int npass = 1;
#endif
  for (int it = 0; it < nsb * npass; ++it) {
    const int sb = it / npass, ps = it % npass;
    __global const char* a = aq;
    __global const float* as = asc;
#ifdef Q2_AQ
    if (ps) a += Q2_AQ, as += Q2_SC;
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = li; i < HCF_ROWS * 64; i += ls) {
      const int t = i / 64, m = m0 + t;
      xs[i] = m < M ? ((__global const int*)(a + (size_t)m * K + sb * 256))[i % 64] : 0;
    }
    if (li < HCF_ROWS) xsc[li] = m0 + li < M ? as[(size_t)sb * M + m0 + li] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = li; i < HCF_ROWS * 8; i += ls) {  // (row t's sum over the 32 values of group g, i = 8 t + g)
      int s = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) s = dot_4x8packed_ss_int(xs[i * 8 + j], 0x01010101) + s;
      xsum[i] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (n < N) {
      __global const uchar* p = wq + ((size_t)n * nsb + sb) * 192;
      const float8 s8 = vload8(0, (__global const float*)p), m8 = vload8(1, (__global const float*)p);
      const float sg[8] = {s8.s0, s8.s1, s8.s2, s8.s3, s8.s4, s8.s5, s8.s6, s8.s7};
      const float mg[8] = {m8.s0, m8.s1, m8.s2, m8.s3, m8.s4, m8.s5, m8.s6, m8.s7};
      __global const uint* q = (__global const uint*)(p + 64);
      for (int g = 0; g < 8; ++g) {
        const uint4 w4 = vload4(g, q);  // (the group's 32 steps, two to a byte)
        const uint ww[4] = {w4.x, w4.y, w4.z, w4.w};
        int wb[8];  // (the steps as bytes in order: a 16-bit half's four steps spread to four bytes)
#pragma unroll
        for (int h = 0; h < 8; ++h) {
          uint t = (ww[h / 2] >> (16 * (h % 2))) & 0xFFFFu;
          t = (t | (t << 8)) & 0x00FF00FFu;
          wb[h] = (int)((t | (t << 4)) & 0x0F0F0F0Fu);
        }
#pragma unroll
        for (int t = 0; t < HCF_ROWS; ++t) {
          int d = 0;
#pragma unroll
          for (int h = 0; h < 8; ++h) d = dot_4x8packed_ss_int(xs[t * 64 + 8 * g + h], wb[h]) + d;
          out[t] = fma(sg[g] * (float)d - mg[g] * (float)xsum[t * 8 + g], xsc[t], out[t]);
        }
      }
    }
  }
  if (n < N)
#pragma unroll
    for (int t = 0; t < HCF_ROWS; ++t) {
      const int m = m0 + t;
      if (m < M) C[(size_t)m * ldc + n] = acc ? C[(size_t)m * ldc + n] + out[t] : out[t];
    }
}

// The block input: mixed = mean over the streams of xn * sigmoid(gate) ([M][E], f32 and quantized for the block's
// projections, K = E). grid (256, M), local (256, 1).
// -DHC_MEAN: mixed holds the mean already (hc_x.cl hc_upmix), only its int8 rows are made, from the sum over the
// streams (mean * HC, exact: HC a power of two) times 1 / HC as below, and the same mean is stored again: the
// compiler folds that product or the int8 value's into the two-pass residual's subtraction (quant_store16), and which
// one depends on the product's other uses. Without the store, the 16-lane GPUs' compiler (ocloc 26.40) folded the
// mean's here and the int8 value's in the full form: residuals a last bit apart (a B580's difference in
// precise mode, gone with the store: #123, 2026-12-15)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_gate_mean_quant(__global const float* xn, __global const float* gate, int E, int HC, int M,
                                 int M_valid, __global float* mixed, __global char* aq, __global float* asc,
                                 __global ushort* absum, int act32) {
  const int m = get_group_id(1), HCE = HC * E, lane = get_sub_group_local_id(), sg = get_sub_group_id();
  const bool valid = m < M_valid;
  const float inv_hc = 1.0f / (float)HC;
  for (int s = sg; s < E / 256; s += get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane;
    // (each lane's 16 values with one vector load per stream: read value by value, a load instruction touched 16
    //  cache lines for 4 bytes each; Flash Next, 2048-row chunk: 45 -> 3.7 ms, bit-identical)
    float16 acc = (float16)0.0f;
#ifdef HC_MEAN
    if (valid) acc = vload16(0, mixed + (size_t)m * E + base) * (float)HC;
#else
    if (valid)
      for (int c = 0; c < HC; ++c) {
        const size_t j = (size_t)m * HCE + c * E + base;
        acc += vload16(0, xn + j) / (1.0f + exp(-vload16(0, gate + j)));
      }
#endif
    float v[16];
    vstore16(acc * inv_hc, 0, v);
    vstore16(acc * inv_hc, 0, mixed + (size_t)m * E + base);
    quant_store16(v, s, m, M, E, aq, asc, absum, act32);
  }
}

// The mixers of a prompt chunk with f32 activations (ARC_HC_F32; single tokens always take f32: hc_down1 / hc_up1):
// C[m][n] = W[n] . x_m for the Q8 superblock rows of hc_down / hc_up (272 bytes per 256 values: 8 f16 scales, one
// per 32 values, then the 256 int8 values in order; q8sb_dot reads them through the HC_XT order of its inputs). A lane per output column n, a
// work-group 256 columns x HCF_TM rows: the rows' 256 inputs of a superblock go through local memory once per
// work-group. lo_in: the inputs are silu(lo / HC) of the low-rank values (k < LR of rows of stride ld_in, zero up to
// K), else x rows of stride ld_in. grid (256 * ceil(N / 256), ceil(M / HCF_TM)), local (256, 1).
#ifndef HCF_TM
// -DHC_Q8S (2026-12-07, Qwen4's up projections, Q6_K in its file): 320 bytes a superblock, 16 f32 scales (one per 16
// values: the Q6_K sub-block's d x sc) then the 256 int8 values (q - 32) in order. s x q is the file's value exactly,
// so with each product taken as (s x q) x x the sums are the f32 rows' bit for bit, at 0.31 of their bytes. The Q8_0
// form otherwise: 8 f16 scales (one per 32 values), then the values, 272 bytes
// -DHC_Q4S (2026-12-22, #125: Q4_K up projections): 192 bytes a superblock, 8 f32 scales s and 8 f32 mins m (one
// each per 32 values: Q4_K's d x sc, dmin x m) then the 256 values' 4-bit steps q in order, value 2 i in byte i's low
// half. s x q - m is the file's value exactly (zero/hc_rows.h q4s_sb), so the products (s x q - m) x x give the f32
// rows' sums bit for bit, at 0.19 of their bytes. Only the up projection's kernels take it (hc_up1, hc_gemm_f32)
#ifdef HC_Q8S
#define HC_SBB 320
#define HC_SBQ 64
#define HC_SBD(p, l) (((__global const float*)(p))[l])
#elif defined(HC_Q6S)
#define HC_SBB 224
#define HC_SBQ 32
#define HC_SBD(p, l) (*(__global const float*)(p) * (float)((__global const char*)(p))[16 + (l)])
#elif defined(HC_Q4S)
#define HC_SBB 192
#define HC_SBQ 64
#define HC_SBD(p, l) (((__global const float*)(p))[(l) / 2])
#else
#define HC_SBB 272
#define HC_SBQ 16
#define HC_SBD(p, l) vload_half((l) / 2, (__global const half*)(p))
#endif
// -DHC_Q6S (ARC_HC_Q6S, 2026-12-24): the same Q6_K values in 224 bytes a superblock: its scale d as f32, 12 bytes of
// padding, its 16 sub-block scales sc as int8 (one per 16 values), then the values' 6-bit steps, 12 bytes a sub-block
// in two planes, value i = 4 h + j: its low 4 bits in word h / 2 at 8 j + 4 (h % 2), its high 2 in word 2 at
// 8 j + 2 h, so that four values become four bytes at once (hc_q6). d x sc is exact (11 and 7 bits), so s x q is
// Q8S's bit for bit; every kernel that takes Q8S rows takes these
// -DHC_BF16 (Flash Next): the mixer rows as the file's BF16 values, exact, in their natural order (256 per
// superblock, lane l the 16 values 16 l ..): the same lane / input pairing as q8sb_dot, no scale
inline float bf16_at(uint w, int odd) { return as_float(odd ? (w & 0xFFFF0000u) : (w << 16)); }
inline float bf16sb_dot(__global const ushort* p, __local const float* x) {
  const int lane = get_sub_group_local_id();
  const uint8 q = vload8(lane, (__global const uint*)p);
  const uint w[8] = {q.s0, q.s1, q.s2, q.s3, q.s4, q.s5, q.s6, q.s7};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += bf16_at(w[j / 2], j % 2) * x[16 * j + lane];
  return acc;
}
inline float bf16sb_dot_v(__global const ushort* p, __local const float* x, int nv) {
  const int lane = get_sub_group_local_id();
  const uint8 q = 16 * lane < nv ? vload8(lane, (__global const uint*)p) : (uint8)0;
  const uint w[8] = {q.s0, q.s1, q.s2, q.s3, q.s4, q.s5, q.s6, q.s7};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += bf16_at(w[j / 2], j % 2) * x[16 * j + lane];
  return acc;
}

inline float f32sb_dot(__global const float* p, __local const float* x, int nv) {
  const int lane = get_sub_group_local_id();
  const float16 q = 16 * lane < nv ? vload16(lane, p) : (float16)0.0f;
  const float w[16] = {q.s0, q.s1, q.s2, q.s3, q.s4, q.s5, q.s6, q.s7,
                       q.s8, q.s9, q.sa, q.sb, q.sc, q.sd, q.se, q.sf};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += w[j] * x[16 * j + lane];
  return acc;
}

#define HCF_TM 16
#endif
#ifndef HCF_ROWS  // (rows a work-group: a host define, -DHCF_ROWS (engine_flashnext.h); each output summed by one
#define HCF_ROWS HCF_TM  //  work-item in the same order at any value, so bit-identical)
#endif
// (HCF_NB, 2026-11-22: output columns a work-item, a host define. Each input value is read from local memory once into
//  a register for all of them: with one column, every multiply-add waited on a local read, and the BF16 rows' f32
//  GEMMs took 37 % of Flash Next's prompt on the laptop (5,974 ms against the int8 mixers' 953, 2K tokens; a B70 11 %
//  slower with them, #73). Each output is still one work-item's sum over k in the same order: bit-identical at any
//  HCF_NB. The work-group's size need not be 256: the fill loop strides by it)
#ifndef HCF_NB
#define HCF_NB 1
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_gemm_f32(__global const float* x, int ld_in, int K, int lo_in, int LR, int HC,
                          __global const uchar* wq, int N, __global float* C, int ldc, int M) {
  __local float xs[HCF_ROWS * 256];
  const int li = get_local_id(0), ls = get_local_size(0), n0 = get_global_id(0) * HCF_NB,
            m0 = get_group_id(1) * HCF_ROWS, nsb = K / 256;
  const float inv_hc = 1.0f / (float)HC;
  float acc[HCF_NB][HCF_ROWS];
#pragma unroll
  for (int c = 0; c < HCF_NB; ++c)
#pragma unroll
    for (int t = 0; t < HCF_ROWS; ++t) acc[c][t] = 0.0f;
  for (int sb = 0; sb < nsb; ++sb) {
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = li; i < HCF_ROWS * 256; i += ls) {
      const int t = i / 256, k = sb * 256 + i % 256, m = m0 + t;
      float v = 0.0f;
      if (m < M) {
        if (lo_in) v = k < LR ? silu(x[(size_t)m * ld_in + k] * inv_hc) : 0.0f;
        else v = x[(size_t)m * ld_in + k];
      }
      xs[i] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (n0 < N) {
      // (a column past N reads row N - 1 again and is never stored)
#if defined(HC_F32)
      __global const float* p[HCF_NB];
#elif defined(HC_BF16)
      __global const uint* p[HCF_NB];
#else
      __global const uchar* p[HCF_NB];
#endif
#pragma unroll
      for (int c = 0; c < HCF_NB; ++c) {
        const int n = min(n0 + c, N - 1);
#if defined(HC_F32)
        p[c] = (__global const float*)wq + ((size_t)n * nsb + sb) * 256;
#elif defined(HC_BF16)
        p[c] = (__global const uint*)((__global const ushort*)wq + ((size_t)n * nsb + sb) * 256);
#else
        p[c] = wq + ((size_t)n * nsb + sb) * HC_SBB;
#endif
      }
      for (int l = 0; l < 16; ++l) {
        if (lo_in && sb * 256 + 16 * l >= LR) break;  // (the up projection's zero padding past LR)
#if defined(HC_F32)
        float wf[HCF_NB][16];
#pragma unroll
        for (int c = 0; c < HCF_NB; ++c) {
          const float16 q = vload16(l, p[c]);
          wf[c][0] = q.s0, wf[c][1] = q.s1, wf[c][2] = q.s2, wf[c][3] = q.s3, wf[c][4] = q.s4, wf[c][5] = q.s5;
          wf[c][6] = q.s6, wf[c][7] = q.s7, wf[c][8] = q.s8, wf[c][9] = q.s9, wf[c][10] = q.sa, wf[c][11] = q.sb;
          wf[c][12] = q.sc, wf[c][13] = q.sd, wf[c][14] = q.se, wf[c][15] = q.sf;
        }
#elif defined(HC_BF16)
        uint w8[HCF_NB][8];
#pragma unroll
        for (int c = 0; c < HCF_NB; ++c) {
          const uint8 q = vload8(l, p[c]);
          w8[c][0] = q.s0, w8[c][1] = q.s1, w8[c][2] = q.s2, w8[c][3] = q.s3;
          w8[c][4] = q.s4, w8[c][5] = q.s5, w8[c][6] = q.s6, w8[c][7] = q.s7;
        }
#elif defined(HC_Q4S)
        float d[HCF_NB], mn[HCF_NB];
        uint w2[HCF_NB][2];
#pragma unroll
        for (int c = 0; c < HCF_NB; ++c) {
          d[c] = HC_SBD(p[c], l), mn[c] = ((__global const float*)p[c])[8 + l / 2];
          const uint2 q = vload2(0, (__global const uint*)(p[c] + HC_SBQ + 8 * l));
          w2[c][0] = q.x, w2[c][1] = q.y;
        }
#elif defined(HC_Q6S)
        float d[HCF_NB];
        uint w4[HCF_NB][4];
#pragma unroll
        for (int c = 0; c < HCF_NB; ++c) {
          d[c] = HC_SBD(p[c], l);
          const uint3 q = vload3(0, (__global const uint*)(p[c] + HC_SBQ + 12 * l));
          const uint w3[3] = {q.x, q.y, q.z};
#pragma unroll
          for (int h = 0; h < 4; ++h) w4[c][h] = hc_q6(w3, h);
        }
#else
        float d[HCF_NB];
        uint w4[HCF_NB][4];
#pragma unroll
        for (int c = 0; c < HCF_NB; ++c) {
          d[c] = HC_SBD(p[c], l);
          const uint4 q = vload4(0, (__global const uint*)(p[c] + HC_SBQ + 16 * l));
          w4[c][0] = q.x, w4[c][1] = q.y, w4[c][2] = q.z, w4[c][3] = q.w;
        }
#endif
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int k = 16 * l + j;
          float xv[HCF_ROWS];
#pragma unroll
          for (int t = 0; t < HCF_ROWS; ++t) xv[t] = xs[t * 256 + k];
#pragma unroll
          for (int c = 0; c < HCF_NB; ++c) {
#if defined(HC_F32)
            const float w = wf[c][j];
#elif defined(HC_BF16)
            const float w = bf16_at(w8[c][j / 2], j % 2);
#elif defined(HC_Q4S)
            const float w = d[c] * (float)((w2[c][j / 8] >> (4 * (j % 8))) & 0xF) - mn[c];
#else
            const float w = d[c] * (float)(char)((w4[c][j / 4] >> (8 * (j % 4))) & 0xFF);
#endif
#pragma unroll
            for (int t = 0; t < HCF_ROWS; ++t) acc[c][t] += w * xv[t];
          }
        }
      }
    }
  }
#pragma unroll
  for (int c = 0; c < HCF_NB; ++c)
    if (n0 + c < N)
#pragma unroll
      for (int t = 0; t < HCF_ROWS; ++t)
        if (m0 + t < M) C[(size_t)(m0 + t) * ldc + n0 + c] = acc[c][t];
}

// res[m][c] += 2 sigmoid(inject[m][c] / HC) * out[m] for rows < M_valid (inject logits: column off of rows of stride
// ld). grid (HC * E, M_valid).
__kernel void hc_combine(__global float* res, __global const float* out, __global const float* inject, int ld,
                         int off, int E, int HC) {
  const int j = get_global_id(0), m = get_global_id(1), c = j / E, i = j % E;
  const float w = 2.0f / (1.0f + exp(-inject[(size_t)m * ld + off + c] / (float)HC));
  res[(size_t)m * HC * E + j] += w * out[(size_t)m * E + i];
}
// hc_combine and the next mixer's per-stream 1 / rms in one (ARC_HC_RINV, 2026-12-07): work-group (c, m) adds stream
// c of row m as hc_combine does, and sums the squares of the new values as hc_down1's prologue sums them (the same
// sub-group size, thread stride, order and work-group reduction: the same rinv bit for bit), so hc_down1 -DHC_RINV
// reads rinv instead of 136 work-groups each summing a stream again. grid (256, HC, M_valid), local (256, 1, 1).
// -DHC_CRE=E: the width a build constant, as hc_down1 has it with HC_SHAPE: the compiler divides by a constant with
// other rounding than by an argument. The same for Qwen4's 2,048, a power of two, not for Flash Next's 2,560, whose
// batched rows differed from one token's (runz --slots-check, 2026-12-24)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_combine_rms(__global float* res, __global const float* out, __global const float* inject, int ld,
                             int off, int E_, int HC, float eps, __global float* rinv) {
#ifdef HC_CRE
  const int E = HC_CRE;
#else
  const int E = E_;
#endif
  const int li = get_local_id(0), ls = get_local_size(0), c = get_group_id(1), m = get_group_id(2);
  const float w = 2.0f / (1.0f + exp(-inject[(size_t)m * ld + off + c] / (float)HC));
  __global float* xr = res + (size_t)m * HC * E;
  float ss = 0.0f;
  for (int i = li; i < E; i += ls) {
    xr[c * E + i] += w * out[(size_t)m * E + i];
    const float v = xr[c * E + i];
    ss += v * v;
  }
  ss = work_group_reduce_add(ss);
  if (li == 0) rinv[m * HC + c] = rsqrt(ss / E + eps);
}

// The input rows of a prompt chunk: row m of src (E floats, a multiple of 16) as HC copies in x, rows from T on zero.
// One sub-group a row. grid (16, Mp), local (16, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_streams(__global const float* src, __global float* x, int E, int HC, int T) {
  const int m = get_global_id(1);
  __global const uint* s = (__global const uint*)src + (size_t)m * E;
  __global uint* d = (__global uint*)x + (size_t)m * HC * E;
  int i = 0;
  for (; i + 128 <= E; i += 128) {
    const uint8 v = m < T ? intel_sub_group_block_read8(s + i) : (uint8)(0u);
    for (int c = 0; c < HC; ++c) intel_sub_group_block_write8(d + c * E + i, v);
  }
  for (; i < E; i += 16) {
    const uint v = m < T ? intel_sub_group_block_read(s + i) : 0u;
    for (int c = 0; c < HC; ++c) intel_sub_group_block_write(d + c * E + i, v);
  }
}

// per-32 activation scales [K/32][M] -> [M][K/32] (the per-tile expert gate / up kernel, -DASCT, reads a token's
// scales side by side). grid (K/32 rounded up to 16, M).
__kernel void asc_transpose(__global const float* asc, int M, int KB, __global float* asct) {
  const int b = get_global_id(0), m = get_global_id(1);
  if (b < KB) asct[(size_t)m * KB + b] = asc[(size_t)b * M + m];
}

// the mean of the HC streams per row (Flash Next's DFlash2 features). grid (E, M_valid).
__kernel void hc_mean(__global const float* res, int E, int HC, __global float* out) {
  const int i = get_global_id(0), m = get_global_id(1);
  float s = 0.0f;
  for (int c = 0; c < HC; ++c) s += res[((size_t)m * HC + c) * E + i];
  out[(size_t)m * E + i] = s / (float)HC;
}

// ---- Flash Next PLE (n-gram embedding block of one layer; docs/flash-next-spec.md, llama.cpp qwen4exp)
// Per row m < M_valid and stream c: s = <rmsnorm(key_c) * wk_c, rmsnorm(res_c) * wq_c> / sqrt(E), gate =
// sigmoid(sign(s) * sqrt(max(|s|, 1e-6))), gated_c = value * gate, nrm_c = rmsnorm(gated_c) * wc_c.
// key [M][HC*E], value [M][E], res [M][HC*E]; gated, nrm [M][HC*E]. grid (256, M_valid), local (256, 1).
__kernel void ple_gate(__global const float* key, __global const float* value, __global const float* res,
                       __global const float* wk, __global const float* wq, __global const float* wc, int E, int HC,
                       float eps, __global float* gated, __global float* nrm) {
  const int m = get_group_id(1), HCE = HC * E, li = get_local_id(0), ls = get_local_size(0);
  __global const float* kr = key + (size_t)m * HCE;
  __global const float* qr = res + (size_t)m * HCE;
  __global const float* vr = value + (size_t)m * E;
  for (int c = 0; c < HC; ++c) {
    float kk = 0.0f, qq = 0.0f, kq = 0.0f;
    for (int i = li; i < E; i += ls) {
      const float a = kr[c * E + i], b = qr[c * E + i];
      kk += a * a;
      qq += b * b;
      kq += a * wk[c * E + i] * b * wq[c * E + i];
    }
    kk = work_group_reduce_add(kk);
    qq = work_group_reduce_add(qq);
    kq = work_group_reduce_add(kq);
    const float s = kq * rsqrt(kk / E + eps) * rsqrt(qq / E + eps) / sqrt((float)E);
    const float g = 1.0f / (1.0f + exp(-(s < 0.0f ? -1.0f : s > 0.0f ? 1.0f : 0.0f) * sqrt(fmax(fabs(s), 1e-6f))));
    float gg = 0.0f;
    for (int i = li; i < E; i += ls) {
      const float v = vr[i] * g;
      gated[(size_t)m * HCE + c * E + i] = v;
      gg += v * v;
    }
    gg = work_group_reduce_add(gg);
    const float r = rsqrt(gg / E + eps);
    for (int i = li; i < E; i += ls) nrm[(size_t)m * HCE + c * E + i] = vr[i] * g * r * wc[c * E + i];
  }
}

// res[m][ch] += gated[m][ch] + silu(sum_k w[ch][k] * nrm(m - (NTAP-1-k) * DIL)[ch]) for rows < T: a depthwise causal
// conv over the rows of this chunk and, before them, the history hist [HIST][HCE] (the last HIST rows of earlier
// positions, oldest first; zeros at the start of a sequence). grid (HCE, T).
__kernel void ple_conv_add(__global float* res, __global const float* gated, __global const float* nrm,
                           __global const float* hist, __global const float* w, int HCE, int NTAP, int DIL, int HIST) {
  const int ch = get_global_id(0), m = get_global_id(1);
  float acc = 0.0f;
  for (int k = 0; k < NTAP; ++k) {
    const int t = m - (NTAP - 1 - k) * DIL;
    const float v = t >= 0 ? nrm[(size_t)t * HCE + ch] : t + HIST >= 0 ? hist[(size_t)(t + HIST) * HCE + ch] : 0.0f;
    acc += w[(size_t)ch * NTAP + k] * v;
  }
  res[(size_t)m * HCE + ch] += gated[(size_t)m * HCE + ch] + acc / (1.0f + exp(-acc));
}

// hist = the last HIST rows of [hist; nrm[0..T)], in place (each work-item owns one channel). grid (HCE).
__kernel void ple_hist_update(__global float* hist, __global const float* nrm, int HCE, int T, int HIST) {
  const int ch = get_global_id(0);
  float h[16];
  for (int j = 0; j < HIST; ++j) {
    const int t = T - HIST + j;  // row of the combined sequence relative to the chunk start
    h[j] = t >= 0 ? nrm[(size_t)t * HCE + ch] : hist[(size_t)(t + HIST) * HCE + ch];
  }
  for (int j = 0; j < HIST; ++j) hist[(size_t)j * HCE + ch] = h[j];
}

// ---- Flash Next QSA (sparse attention, llama.cpp qwen4exp build_qsa_sel; docs/flash-next-spec.md). The indexer keys
// of blocks of QR consecutive positions are pooled (mean of the raw keys, RMS norm, RoPE at the block's first
// position); a query scores every complete block it can see (sum over the indexer heads of relu(q . k) / sqrt(dim))
// and attends to the keys of its top blocks and of its incomplete tail block. Indexer rows ixo [M][ldx]: raw key
// (QD floats) at column 0, the QH query heads after it. A lane holds dims lane + 16 j (QD = 128): RoPE pairs (i, i +
// n_rot / 2) are then in one lane.
#ifndef QD
#define QD 128
#endif
#ifndef QR  // (block size and indexer heads: the engine passes the model's)
#define QR 4
#endif
#ifndef QH
#define QH 4
#endif
#define QJ (QD / 16)
// p: the rotary positions (t, h, w); a text row's three are equal. Pair i takes h when i % 3 == 1 and i < 3 sect.y,
// w when i % 3 == 2 and i < 3 sect.z, else t: the interleaved M-RoPE of attn_prep (ops_attn.cl) and llama.cpp's
// IMROPE, which rotates the indexer's queries and pooled keys as it rotates attention's (2026-12-04, fix/qsa-mrope)
inline void qsa_norm_rope(float* v, __global const float* w, float eps, int3 p, float theta_scale, int n_rot, int4 sect) {
  const int lane = get_sub_group_local_id(), sn_all = sect.x + sect.y + sect.z + sect.w;
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < QJ; ++j) ss += v[j] * v[j];
  const float r = rsqrt(sub_group_reduce_add(ss) / QD + eps);
#pragma unroll
  for (int j = 0; j < QJ; ++j) v[j] *= r * w[lane + 16 * j];
  const int jh = n_rot / 32;  // (pairs (i, i + n_rot / 2): lane values j, j + jh; n_rot a multiple of 32)
#pragma unroll
  for (int j = 0; j < QJ; ++j)
    if (j < jh) {
      const int fi = lane + 16 * j, sector = sn_all > 0 ? fi % sn_all : 0;
      const int pc = (sector % 3 == 1 && sector < 3 * sect.y) ? p.y : (sector % 3 == 2 && sector < 3 * sect.z) ? p.z : p.x;
      const float theta = (float)pc * pow(theta_scale, (float)fi);
      const float c = cos(theta), sn = sin(theta), a = v[j], b = v[j + jh];
      v[j] = a * c - b * sn;
      v[j + jh] = a * sn + b * c;
    }
}
// the rotary positions of the chunk's row r (cache position pos0 + r): its own (t, h, w) with use_rpos (image rows),
// else the cache position plus rope_shift (text, after images shifted), as attn_prep takes them
inline int3 qsa_row_pos(int pos0, int r, int rope_shift, __global const int* rpos, int use_rpos) {
  if (use_rpos) return (int3)(rpos[3 * r], rpos[3 * r + 1], rpos[3 * r + 2]);
  const int p = pos0 + r + rope_shift;
  return (int3)(p, p, p);
}
// The tail state's page also keeps, after the QR - 1 keys, the rotary positions of the incomplete block's first member
// less its cache position (3 ints; 0 0 0 for text without a shift, so a state saved before they were kept reads right):
// a block whose first member came in an earlier pass is pooled at that member's positions.
#define QSA_TAIL_POS(tail) ((__global int*)((tail) + (QR - 1) * QD))
// y = layernorm(x) * w + b, quantized for the next product (Hparams::qsa_ln: the indexer's query input). As
// rmsnorm_quant's grid: (256, M), local (256, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void layernorm_quant(__global const float* x, __global const float* w, __global const float* b, int K, int M,
                              int M_valid, float eps, __global char* aq, __global float* asc, __global ushort* absum,
                              int act32) {
  const int m = get_group_id(1), lane = get_sub_group_local_id();
  const bool valid = m < M_valid;
  __global const float* xr = x + (size_t)m * K;
  float mu = 0.0f, va = 0.0f;
  if (valid)
    for (int i = get_local_id(0); i < K; i += get_local_size(0)) mu += xr[i];
  mu = work_group_reduce_add(mu) / K;
  if (valid)
    for (int i = get_local_id(0); i < K; i += get_local_size(0)) va += (xr[i] - mu) * (xr[i] - mu);
  const float r = rsqrt(work_group_reduce_add(va) / K + eps);
  for (int s = get_sub_group_id(); s < K / 256; s += get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane;
    float16 y = 0.0f;
    if (valid) y = (vload16(0, xr + base) - mu) * r * vload16(0, w + base) + vload16(0, b + base);
    const float v[16] = {y.s0, y.s1, y.s2, y.s3, y.s4, y.s5, y.s6, y.s7,
                         y.s8, y.s9, y.sa, y.sb, y.sc, y.sd, y.se, y.sf};
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
  }
}
// pooled keys of the blocks b0 .. b0 + get_num_groups(0) - 1 (complete within positions < pos0 + T); positions
// before pos0 come from the tail state (positions pos0 / QR * QR .. pos0 - 1). Each rotated at its first member's
// positions (llama.cpp's new_pool_pos). grid (16 * blocks), local (16).
__attribute__((intel_reqd_sub_group_size(16)))
// (-DQSA_PRE, the QSA 27B: each raw key of the chunk RMS-normed with kp, indexer.k_norm.pre_weight, before it is
//  summed; the tail's keys were normed when qsa_tail kept them)
__kernel void qsa_pool(__global const float* ixo, int ldx, int pos0, __global const float* tail, __global const float* kn,
                       int b0, float eps, float theta_scale, int n_rot, __global float* pk, __global const float* kp,
                       int rope_shift, __global const int* rpos, int use_rpos, int4 sect) {
  const int b = b0 + get_group_id(0), lane = get_sub_group_local_id(), t0 = pos0 / QR * QR;
  float v[QJ];
#pragma unroll
  for (int j = 0; j < QJ; ++j) v[j] = 0.0f;
  for (int i = 0; i < QR; ++i) {
    const int p = b * QR + i;
#ifdef QSA_PRE
    if (p >= pos0) {
      float m[QJ], ss = 0.0f;
#pragma unroll
      for (int j = 0; j < QJ; ++j) {
        m[j] = ixo[(size_t)(p - pos0) * ldx + lane + 16 * j];
        ss += m[j] * m[j];
      }
      const float r = rsqrt(sub_group_reduce_add(ss) / QD + eps);
#pragma unroll
      for (int j = 0; j < QJ; ++j) v[j] += m[j] * r * kp[lane + 16 * j];
      continue;
    }
#endif
#pragma unroll
    for (int j = 0; j < QJ; ++j) v[j] += p >= pos0 ? ixo[(size_t)(p - pos0) * ldx + lane + 16 * j] : tail[(p - t0) * QD + lane + 16 * j];
  }
#pragma unroll
  for (int j = 0; j < QJ; ++j) v[j] *= 1.0f / QR;
  const int pf = b * QR;  // (the first member)
  __global const int* td = QSA_TAIL_POS((__global float*)tail);
  const int3 rp = pf >= pos0 ? qsa_row_pos(pos0, pf - pos0, rope_shift, rpos, use_rpos) : (int3)(pf + td[0], pf + td[1], pf + td[2]);
#ifdef QSA_LN  // (NemoChonk, Hparams::qsa_ln: a LayerNorm, its bias in kp; no positions)
  {
    float mu = 0.0f, va = 0.0f;
#pragma unroll
    for (int j = 0; j < QJ; ++j) mu += v[j];
    mu = sub_group_reduce_add(mu) / QD;
#pragma unroll
    for (int j = 0; j < QJ; ++j) va += (v[j] - mu) * (v[j] - mu);
    const float r = rsqrt(sub_group_reduce_add(va) / QD + eps);
#pragma unroll
    for (int j = 0; j < QJ; ++j) v[j] = (v[j] - mu) * r * kn[lane + 16 * j] + kp[lane + 16 * j];
  }
#else
  qsa_norm_rope(v, kn, eps, rp, theta_scale, n_rot, sect);
#endif
#pragma unroll
  for (int j = 0; j < QJ; ++j) pk[(size_t)b * QD + lane + 16 * j] = v[j];
}
// the tail state after the chunk: raw keys of positions (pos0 + T) / QR * QR .. pos0 + T - 1. grid (QD), one group.
// (-DQSA_PRE: a key taken from the chunk RMS-normed with kp first, as qsa_pool norms it; the branch is the same for
//  every work-item of the group, so the reduction is reached by all)
// The first member's positions (QSA_TAIL_POS) are written when it is in this chunk; one that came earlier keeps them.
__kernel void qsa_tail(__global const float* ixo, int ldx, int pos0, int T, __global float* tail, __global const float* kp,
                       float eps, int rope_shift, __global const int* rpos, int use_rpos) {
  const int d = get_global_id(0), t0 = pos0 / QR * QR, n0 = (pos0 + T) / QR * QR;
  if (d == 0 && n0 >= pos0 && n0 < pos0 + T) {  // (qsa_pool read the old ones in an earlier launch)
    const int3 rp = qsa_row_pos(pos0, n0 - pos0, rope_shift, rpos, use_rpos);
    __global int* td = QSA_TAIL_POS(tail);
    td[0] = rp.x - n0;
    td[1] = rp.y - n0;
    td[2] = rp.z - n0;
  }
  float h[QR];
  for (int i = 0; i < QR - 1; ++i) {
    const int p = n0 + i;
#ifdef QSA_PRE
    if (p < pos0 + T && p >= pos0) {
      const float x = ixo[(size_t)(p - pos0) * ldx + d];
      h[i] = x * rsqrt(work_group_reduce_add(x * x) / QD + eps) * kp[d];
      continue;
    }
#endif
    h[i] = p >= pos0 + T ? 0.0f : p >= pos0 ? ixo[(size_t)(p - pos0) * ldx + d] : tail[(p - t0) * QD + d];
  }
  for (int i = 0; i < QR - 1; ++i) tail[i * QD + d] = h[i];
}
// indexer queries: RMS norm + RoPE per head. grid (16 * QH, T), local (16, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_q(__global const float* ixo, int ldx, int pos0, __global const float* qn, float eps, float theta_scale,
                    int n_rot, __global float* qx, int rope_shift, __global const int* rpos, int use_rpos, int4 sect) {
  const int m = get_global_id(1), hh = get_group_id(0), lane = get_sub_group_local_id();
  float v[QJ];
#pragma unroll
  for (int j = 0; j < QJ; ++j) v[j] = ixo[(size_t)m * ldx + QD + hh * QD + lane + 16 * j];
#ifndef QSA_LN  // (there the input rows were normed, layernorm_quant)
  qsa_norm_rope(v, qn, eps, qsa_row_pos(pos0, m, rope_shift, rpos, use_rpos), theta_scale, n_rot, sect);
#endif
#pragma unroll
  for (int j = 0; j < QJ; ++j) qx[((size_t)m * QH + hh) * QD + lane + 16 * j] = v[j];
}
#ifndef QSA_PRE
// qsa_q and qsa_tail in one launch (step 2 of the decode attention, 2026-12-09): groups 0 .. QH - 1 of each row as
// qsa_q; group QH of row 0 keeps the tail as qsa_tail (copies only without -DQSA_PRE: the same values), a lane's dims
// d = lane + 16 j. The other rows' group QH returns. grid (16 * (QH + 1), T), local (16, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_tq(__global const float* ixo, int ldx, int pos0, __global const float* qn, float eps, float theta_scale,
                     int n_rot, __global float* qx, int rope_shift, __global const int* rpos, int use_rpos, int4 sect,
                     int T, __global float* tail) {
  const int m = get_global_id(1), hh = get_group_id(0), lane = get_sub_group_local_id();
  if (hh == QH) {
    if (m != 0) return;
    const int t0 = pos0 / QR * QR, n0 = (pos0 + T) / QR * QR;
    if (lane == 0 && n0 >= pos0 && n0 < pos0 + T) {  // (qsa_pool read the old ones in an earlier launch)
      const int3 rp = qsa_row_pos(pos0, n0 - pos0, rope_shift, rpos, use_rpos);
      __global int* td = QSA_TAIL_POS(tail);
      td[0] = rp.x - n0;
      td[1] = rp.y - n0;
      td[2] = rp.z - n0;
    }
    float h[QR][QJ];
    for (int i = 0; i < QR - 1; ++i) {
      const int p = n0 + i;
#pragma unroll
      for (int j = 0; j < QJ; ++j) {
        const int d = lane + 16 * j;
        h[i][j] = p >= pos0 + T ? 0.0f : p >= pos0 ? ixo[(size_t)(p - pos0) * ldx + d] : tail[(p - t0) * QD + d];
      }
    }
    for (int i = 0; i < QR - 1; ++i)
#pragma unroll
      for (int j = 0; j < QJ; ++j) tail[i * QD + lane + 16 * j] = h[i][j];
    return;
  }
  float v[QJ];
#pragma unroll
  for (int j = 0; j < QJ; ++j) v[j] = ixo[(size_t)m * ldx + QD + hh * QD + lane + 16 * j];
  qsa_norm_rope(v, qn, eps, qsa_row_pos(pos0, m, rope_shift, rpos, use_rpos), theta_scale, n_rot, sect);
#pragma unroll
  for (int j = 0; j < QJ; ++j) qx[((size_t)m * QH + hh) * QD + lane + 16 * j] = v[j];
}
#endif
// scores of rows r0 .. r0 + R - 1 against the blocks they see (else -1). grid (blocks rounded to 64, R), local (64, 1).
// -DQSA_LN: each head's part times the row's weight of the head (hw [T][QH]), no scale: a score of either sign
#ifdef QSA_LN
#define QSA_HW , __global const float* hw
#define QSA_PART(d, m, hh) (fmax((d), 0.0f) * hw[(size_t)(m) * QH + (hh)])
#define QSA_SCALE 1.0f
#else
#define QSA_HW
#define QSA_PART(d, m, hh) fmax((d), 0.0f)
#define QSA_SCALE rsqrt((float)QD)
#endif
__kernel void qsa_score(__global const float* qx, __global const float* pk, int r0, int pos0, __global float* sc,
                        int lds QSA_HW) {
  const int b = get_global_id(0), i = get_global_id(1), m = r0 + i, nv = (pos0 + m + 1) / QR;
  __local float q[QH * QD];
  for (int k = get_local_id(0); k < QH * QD; k += get_local_size(0)) q[k] = qx[(size_t)m * QH * QD + k];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (b >= lds) return;
  float s = -1.0f;
  if (b < nv) {
    __global const float4* kp = (__global const float4*)(pk + (size_t)b * QD);
    s = 0.0f;
    for (int hh = 0; hh < QH; ++hh) {
      float d = 0.0f;
      for (int k = 0; k < QD / 4; ++k) {
        const float4 kv = kp[k];
        d += q[hh * QD + 4 * k] * kv.x + q[hh * QD + 4 * k + 1] * kv.y + q[hh * QD + 4 * k + 2] * kv.z + q[hh * QD + 4 * k + 3] * kv.w;
      }
      s += QSA_PART(d, m, hh);
    }
    s *= QSA_SCALE;
  }
  sc[(size_t)i * lds + b] = s;
}
// qsa_score for QRT rows at a time: each block's keys are read once for the QRT rows (qsa_score reads them once per
// row: the whole pooled key array per row, ~64 GB per layer of a 32K prompt). Per row and head the same sum in the
// same order (k ascending, then the heads), so the scores are the same. grid (blocks rounded to 64, ceil(R / QRT)),
// local (64, 1).
#ifndef QRT
#define QRT 8
#endif
__kernel void qsa_score_rt(__global const float* qx, __global const float* pk, int r0, int pos0, int R,
                           __global float* sc, int lds QSA_HW) {
  const int b = get_global_id(0), i0 = get_global_id(1) * QRT;
  __local float q[QRT * QH * QD];
  for (int k = get_local_id(0); k < QRT * QH * QD; k += get_local_size(0)) {
    const int r = k / (QH * QD);
    q[k] = i0 + r < R ? qx[(size_t)(r0 + i0 + r) * QH * QD + k % (QH * QD)] : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (b >= lds) return;
  float d[QRT][QH];
#pragma unroll
  for (int r = 0; r < QRT; ++r)
#pragma unroll
    for (int hh = 0; hh < QH; ++hh) d[r][hh] = 0.0f;
  __global const float4* kp = (__global const float4*)(pk + (size_t)b * QD);
  for (int k = 0; k < QD / 4; ++k) {
    const float4 kv = kp[k];
#pragma unroll
    for (int r = 0; r < QRT; ++r)
#pragma unroll
      for (int hh = 0; hh < QH; ++hh) {
        __local const float* qq = q + (r * QH + hh) * QD + 4 * k;
        d[r][hh] += qq[0] * kv.x + qq[1] * kv.y + qq[2] * kv.z + qq[3] * kv.w;
      }
  }
#pragma unroll
  for (int r = 0; r < QRT; ++r) {
    const int i = i0 + r, nv = (pos0 + r0 + i + 1) / QR;
    if (i >= R) break;
    float s = -1.0f;
    if (b < nv) {
      s = 0.0f;
#pragma unroll
      for (int hh = 0; hh < QH; ++hh) s += QSA_PART(d[r][hh], r0 + i, hh);
      s *= QSA_SCALE;
    }
    sc[(size_t)i * lds + b] = s;
  }
}
// the mask of row r0 + i: its top `ntop` visible blocks (ties: the lower blocks), all of them when it sees no more.
// Exact selection by a radix select on the score bits (scores >= 0, so their bits sort as the values). mask
// [M][qmw] words, bit b = block b. grid (256, R), local (256, 1).
// -DQSA_LIST (up to 8 rows, the attention plan's qsl, 2026-12-09): also the row's tiles of 16 keys that hold a key
// the attention sees, in order, for attn_fa -DFA_QLIST's split: tl[row * tls] the count, then the tile indices. The
// complete blocks' tiles from the mask bits this work-group writes, then every tile of the incomplete tail (always
// seen; a tile across the last complete block's end counts as the tail's). The mask is written as before
#ifndef QSA_LW
#define QSA_LW 8  // (a thread's mask words at most: 256 x 8 x 32 blocks)
#endif
// -DQSA_SLMN=n (ARC_QSA_SLM, 2026-12-21): the row's scores copied into local memory once (n words, n >= nv, the host's
// rule), and every pass below (the four radix passes, the equal count, the mask) reads them there instead of from
// global memory each time. The same values in the same order: the same mask and list, bit for bit. The work-group of
// 256 (an explicit local size, as before)
// -DQSA_LN: scores of either sign, their bits mapped so that they sort as the values (-0 as 0)
#ifdef QSA_LN
inline uint qsa_key(uint u) { return u == 0x80000000u || u == 0u ? 0x80000000u : (u >> 31) ? ~u : u | 0x80000000u; }
#else
#define qsa_key(u) (u)
#endif
#ifdef QSA_SLMN
#define QSA_SU(b) qsa_key(ss[b])
#else
#define QSA_SU(b) qsa_key(su[b])
#endif
__kernel void qsa_select(__global const float* sc, int lds, int r0, int pos0, int ntop, __global uint* mask, int qmw
#ifdef QSA_LIST
                         , __global int* tl, int tls
#endif
                         ) {
  const int i = get_group_id(1), m = r0 + i, lid = get_local_id(0), nv = (pos0 + m + 1) / QR;
  __global const uint* su = (__global const uint*)(sc + (size_t)i * lds);
  __local uint hist[256];
  __local uint sel[2];  // prefix, rank left
  uint prefix = 0, pmask = 0, k = (uint)ntop;
  const bool all = nv <= ntop;
#ifdef QSA_SLMN
  __local uint ss[QSA_SLMN];
  if (!all) {
    for (int b = lid; b < nv; b += 256) ss[b] = su[b];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#endif
  if (!all)
    for (int shift = 24; shift >= 0; shift -= 8) {
      hist[lid] = 0;
      barrier(CLK_LOCAL_MEM_FENCE);
#ifdef QSA_SCAN
      // (-DQSA_SCAN, ARC_QSA_SCAN: a thread's equal bins counted in a register and added once per run: the scores'
      //  top byte (sign and exponent) falls in one or two bins, so the first pass's 256 threads all hit one counter.
      //  The bin then found by a scan over the 256 bins, a thread each from the top, not one thread's walk. The same
      //  counts and the same bin and rank: the same mask, bit for bit)
      uint rb = 256, rn = 0;
      for (int b = lid; b < nv; b += 256) {
        const uint u = QSA_SU(b);
        if ((u & pmask) != prefix) continue;
        const uint bin = (u >> shift) & 255;
        if (bin != rb) {
          if (rn) atomic_add(&hist[rb], rn);
          rb = bin, rn = 0;
        }
        ++rn;
      }
      if (rn) atomic_add(&hist[rb], rn);
      barrier(CLK_LOCAL_MEM_FENCE);
      {
        // (thread t: bin 255 - t; the walk's bin is the first from the top whose sum with the bins above reaches k,
        //  else bin 0: the thread where the bins above stay below k and its own reaches it, or the last)
        const uint c = hist[255 - lid], incl = work_group_scan_inclusive_add(c), excl = incl - c;
        if (excl < k && (incl >= k || lid == 255)) {
          sel[0] = prefix | ((uint)(255 - lid) << shift);
          sel[1] = k - excl;
        }
      }
#else
      for (int b = lid; b < nv; b += 256) {
        const uint u = QSA_SU(b);
        if ((u & pmask) == prefix) atomic_inc(&hist[(u >> shift) & 255]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (lid == 0) {
        uint cum = 0;
        int bin = 255;
        for (; bin > 0; --bin) {
          if (cum + hist[bin] >= k) break;
          cum += hist[bin];
        }
        sel[0] = prefix | ((uint)bin << shift);
        sel[1] = k - cum;
      }
#endif
      barrier(CLK_LOCAL_MEM_FENCE);
      prefix = sel[0];
      k = sel[1];
      pmask |= 255u << shift;
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  // prefix = the ntop-th largest score; k = how many of the scores equal to it are taken (the lowest blocks)
  const int nw = (nv + 31) / 32, per = (nw + 255) / 256, w0 = lid * per, w1 = min(nw, w0 + per);
  uint eq = 0;
  if (!all)
    for (int b = w0 * 32; b < min(nv, w1 * 32); ++b) eq += QSA_SU(b) == prefix;
  uint before = work_group_scan_exclusive_add(eq);
#ifdef QSA_LIST
  // (each word's seen tiles as a bit mask, QSA_TPW tiles of QSA_BPT blocks a word, built as the word is: counted by
  //  popcount, written by ctz. Step 2, 2026-12-09: step 1 scanned each tile's blocks twice, and qsa_select took
  //  46 -> 59 ms / 64 tokens on the 125H at 4K with the list; the same list)
#define QSA_BPT (16 / QR)
#define QSA_TPW (32 / QSA_BPT)
  uint tmk[QSA_LW];
  const int pos = pos0 + m, tb = (nv * QR + (nv * QR > pos ? 15 : 0)) / 16;  // (the tail's first tile, see below)
  int cnt = 0;
  for (int jw = 0; jw < w1 - w0; ++jw) {  // (w1 - w0 <= QSA_LW: the host's rule)
    const int w = w0 + jw;
#else
  for (int w = w0; w < w1; ++w) {
#endif
    uint bits = 0;
    for (int j = 0; j < 32; ++j) {
      const int b = w * 32 + j;
      if (b >= nv) break;
      bool take = all;
      if (!all) {
        const uint u = QSA_SU(b);
        take = u > prefix;
        if (u == prefix) { take = before < k; ++before; }
      }
#ifdef QSA_OWN
      // (the QSA 27B: the query's own block too, when it is complete (its last position is the query); an
      //  incomplete one is the tail block, always seen)
      take = take || b == (pos0 + m) / QR;
#endif
      bits |= (take ? 1u : 0u) << j;
    }
    mask[(size_t)m * qmw + w] = bits;
#ifdef QSA_LIST
    {
      // (a word holds 32 blocks, 32 x QR keys, a multiple of 16: a tile never crosses two threads' words. Bits past
      //  nv are 0, so a tile's blocks past the last whole block add nothing)
      uint t = 0;
#pragma unroll
      for (int q = 0; q < QSA_TPW; ++q) t |= ((bits >> (q * QSA_BPT)) & ((1u << QSA_BPT) - 1u)) != 0u ? 1u << q : 0u;
      // (tiles from tb on: the tail's, each holding a key past the last whole block, listed below. Where the row's
      //  keys end on a block boundary (nv x QR = pos + 1) there is no such key: the last tile's blocks are all in the
      //  mask, so it is listed only if one of them is selected; the qsl check found it listed always, 2026-12-09)
      const int tw = w * QSA_TPW;
      if (tb <= tw) t = 0;
      else if (tb - tw < QSA_TPW) t &= (1u << (tb - tw)) - 1u;
      tmk[jw] = t;
      cnt += popcount(t);
    }
#endif
  }
#ifdef QSA_LIST
  {
    int at = work_group_scan_exclusive_add(cnt);
    const int total = work_group_reduce_add(cnt), ntail = pos / 16 + 1 - tb;
    __global int* row = tl + (size_t)m * tls;
    for (int jw = 0; jw < w1 - w0; ++jw) {
      uint t = tmk[jw];
      const int tw = (w0 + jw) * QSA_TPW;
      while (t) {
        row[1 + at++] = tw + (int)ctz(t);
        t &= t - 1u;
      }
    }
    for (int j = lid; j < ntail; j += 256) row[1 + total + j] = tb + j;
    if (lid == 0) row[0] = total + ntail;
  }
#endif
}


// qsa_select over many work-groups (ARC_QSA_PAR), for a 1-8 token pass that sees many blocks: qsa_select has one
// work-group a row, so one Xe core reads every score five times. Here each work-group takes gb blocks of the row.
// qsa_par_hist, pass 0-3: the same radix passes, each group's counts added to the row's bins of that pass (hs
// [R][5][256], zeroed by pass -1); a pass finds the prefix of the passes before it from their bins, as qsa_select's
// scan does. Pass 4: each group's count of scores equal to the ntop-th largest. qsa_par_mask: the mask, each group's
// rank among the equal scores from the groups before it. The same mask bit for bit. Every row sees more than ntop
// blocks (the host's rule). grid (groups x 256, R), local (256, 1); at most 256 groups
inline uint qsa_par_prefix(__global const uint* h, int passes, uint ntop, __local uint* sel, uint* rank) {
  const int lid = get_local_id(0);
  uint prefix = 0, k = ntop;
  for (int p = 0; p < passes; ++p) {
    const uint c = h[p * 256 + 255 - lid], incl = work_group_scan_inclusive_add(c), excl = incl - c;
    if (excl < k && (incl >= k || lid == 255)) {
      sel[0] = prefix | ((uint)(255 - lid) << (24 - 8 * p));
      sel[1] = k - excl;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    prefix = sel[0];
    k = sel[1];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  *rank = k;
  return prefix;
}
__kernel void qsa_par_hist(__global const float* sc, int lds, int r0, int pos0, int ntop, __global uint* hs, int gb,
                           int pass) {
  const int i = get_group_id(1), g = get_group_id(0), lid = get_local_id(0), nv = (pos0 + r0 + i + 1) / QR;
  const int b0 = g * gb, b1 = min(nv, b0 + gb);
  __global const uint* su = (__global const uint*)(sc + (size_t)i * lds);
  __global uint* h = hs + (size_t)i * 5 * 256;
  __local uint hist[256];
  __local uint sel[2];
  uint k;
  if (pass < 0) {
    h[g * 256 + lid] = 0;
    return;
  }
  const uint prefix = qsa_par_prefix(h, pass, (uint)ntop, sel, &k);
  if (pass == 4) {
    uint eq = 0;
    for (int b = b0 + lid; b < b1; b += 256) eq += qsa_key(su[b]) == prefix;
    eq = work_group_reduce_add(eq);
    if (lid == 0) h[4 * 256 + g] = eq;
    return;
  }
  const int shift = 24 - 8 * pass;
  const uint pmask = pass ? 0xffffffffu << (shift + 8) : 0u;
  hist[lid] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  uint rb = 256, rn = 0;
  for (int b = b0 + lid; b < b1; b += 256) {
    const uint u = qsa_key(su[b]);
    if ((u & pmask) != prefix) continue;
    const uint bin = (u >> shift) & 255;
    if (bin != rb) {
      if (rn) atomic_add(&hist[rb], rn);
      rb = bin, rn = 0;
    }
    ++rn;
  }
  if (rn) atomic_add(&hist[rb], rn);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (hist[lid]) atomic_add((volatile __global uint*)&h[pass * 256 + lid], hist[lid]);
}
#define QSA_PAR_W 64  // (a group's mask words at most: gb <= 2,048)
__kernel void qsa_par_mask(__global const float* sc, int lds, int r0, int pos0, int ntop, __global const uint* hs,
                           int gb, __global uint* mask, int qmw) {
  const int i = get_group_id(1), g = get_group_id(0), lid = get_local_id(0), m = r0 + i, nv = (pos0 + m + 1) / QR;
  const int g0 = g * gb, per = gb / 256, b0 = g0 + lid * per, b1 = min(nv, b0 + per);
  __global const uint* su = (__global const uint*)(sc + (size_t)i * lds);
  __global const uint* h = hs + (size_t)i * 5 * 256;
  __local uint sel[2];
  __local uint wd[QSA_PAR_W];
  uint k;
  const uint prefix = qsa_par_prefix(h, 4, (uint)ntop, sel, &k);
  const uint ahead = work_group_reduce_add(lid < g ? h[4 * 256 + lid] : 0u);
  if (lid < QSA_PAR_W) wd[lid] = 0;
  uint eq = 0;
  for (int b = b0; b < b1; ++b) eq += qsa_key(su[b]) == prefix;
  uint before = ahead + work_group_scan_exclusive_add(eq);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int b = b0; b < b1; ++b) {
    const uint u = qsa_key(su[b]);
    bool take = u > prefix;
    if (u == prefix) { take = before < k; ++before; }
#ifdef QSA_OWN
    take = take || b == (pos0 + m) / QR;
#endif
    if (take) atomic_or(&wd[(b - g0) / 32], 1u << (b & 31));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < gb / 32 && g0 + lid * 32 < nv) mask[(size_t)m * qmw + g0 / 32 + lid] = wd[lid];
}


// ---- Flash Next mixers of a single-token pass, fused, with f32 activations (the prompt path quantizes them for the
// int8 GEMMs). Weights in the Q8_0 GPU raw form: superblocks of 8 f16 scales + 256 int8 (272 bytes). HCK = HC * E.
#ifndef HCK
#define HCK 10240
#endif
// The activations in local memory are stored per superblock transposed, element 16 l + j at 16 j + l (HC_XT), so that
// the lanes' reads of one step are consecutive: read as x[16 l + j] all 16 lanes hit the same bank (hc_up1 100 us).
#define HC_XT(k) (((k) & ~255) | (((k) & 15) << 4) | (((k) >> 4) & 15))
// dot of 256 weights (one superblock at p) with x[0..256) (HC_XT layout): lane l takes elements 16 l .. 16 l + 15
// (block l / 2)
inline float q8sb_dot(__global const uchar* p, __local const float* x) {
  const int lane = get_sub_group_local_id();
  const float d = vload_half(lane / 2, (__global const half*)p);
  const uint4 q = vload4(0, (__global const uint*)(p + 16 + 16 * lane));
  const uint w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += (float)(char)((w[j / 4] >> (8 * (j % 4))) & 0xFF) * x[16 * j + lane];
  return d * acc;
}
// q8sb_dot for a superblock holding nv < 256 values (the rest zero padding): lanes past them load nothing (the up
// projection's 320 values in 512; hc_up1 905 -> 843 ms per 96 Flash Next tokens, bit-identical; returning 0 for
// those lanes instead was 731 ms but changed the compiled arithmetic and with it the results)
inline float q8sb_dot_v(__global const uchar* p, __local const float* x, int nv) {
  const int lane = get_sub_group_local_id();
  const bool on = 16 * lane < nv;  // (the same arithmetic for every lane, only the loads predicated)
  const float d = on ? vload_half(lane / 2, (__global const half*)p) : 0.0f;
  const uint4 q = on ? vload4(0, (__global const uint*)(p + 16 + 16 * lane)) : (uint4)0;
  const uint w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += (float)(char)((w[j / 4] >> (8 * (j % 4))) & 0xFF) * x[16 * j + lane];
  return d * acc;
}
// -DHC_Q8S's superblock (HC_SBB above): lane l's scale and its 16 values, each product (s x q) x x in the f32 form's
// order (f32sb_dot), so bit for bit the f32 rows' sum; nv as q8sb_dot_v (nv >= 256: every lane)
inline float q8ssb_dot_v(__global const uchar* p, __local const float* x, int nv) {
  const int lane = get_sub_group_local_id();
  const bool on = 16 * lane < nv;
  const float s = on ? ((__global const float*)p)[lane] : 0.0f;
  const uint4 q = on ? vload4(0, (__global const uint*)(p + 64 + 16 * lane)) : (uint4)0;
  const uint w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += (s * (float)(char)((w[j / 4] >> (8 * (j % 4))) & 0xFF)) * x[16 * j + lane];
  return acc;
}
#ifdef HC_Q6S
// -DHC_Q6S's superblock (above): q8ssb_dot_v's products and order from the packed steps
inline float q6ssb_dot_v(__global const uchar* p, __local const float* x, int nv) {
  const int lane = get_sub_group_local_id();
  const bool on = 16 * lane < nv;
  const float d = *(__global const float*)p;
  const float s = on ? d * (float)((__global const char*)p)[16 + lane] : 0.0f;
  const uint3 q = on ? vload3(0, (__global const uint*)(p + 32 + 12 * lane)) : (uint3)0;
  const uint p3[3] = {q.x, q.y, q.z}, w[4] = {hc_q6(p3, 0), hc_q6(p3, 1), hc_q6(p3, 2), hc_q6(p3, 3)};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += (s * (float)(char)((w[j / 4] >> (8 * (j % 4))) & 0xFF)) * x[16 * j + lane];
  return acc;
}
#endif
// -DHC_Q4S's superblock (HC_SBB above): lane l's scale, min and its 16 values (the 32-value group l / 2), each product
// (s x q - m) x x in the f32 form's order (f32sb_dot), so bit for bit the f32 rows' sum; nv as q8sb_dot_v
inline float q4ssb_dot_v(__global const uchar* p, __local const float* x, int nv) {
  const int lane = get_sub_group_local_id();
  const bool on = 16 * lane < nv;
  const float s = on ? ((__global const float*)p)[lane / 2] : 0.0f;
  const float m = on ? ((__global const float*)p)[8 + lane / 2] : 0.0f;
  const uint2 q = on ? vload2(0, (__global const uint*)(p + 64 + 8 * lane)) : (uint2)0;
  const uint w[2] = {q.x, q.y};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += (s * (float)((w[j / 8] >> (4 * (j % 8))) & 0xF) - m) * x[16 * j + lane];
  return acc;
}
// (-DHC_WAHEAD: q8sb_dot / q8ssb_dot_v on a superblock's words already in registers: the same operations in the same
//  order)
inline float q8sb_dot_r(float d, uint4 q, __local const float* x) {
  const int lane = get_sub_group_local_id();
  const uint w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += (float)(char)((w[j / 4] >> (8 * (j % 4))) & 0xFF) * x[16 * j + lane];
  return d * acc;
}
inline float q8ssb_dot_r(float s, uint4 q, __local const float* x) {
  const int lane = get_sub_group_local_id();
  const uint w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += (s * (float)(char)((w[j / 4] >> (8 * (j % 4))) & 0xFF)) * x[16 * j + lane];
  return acc;
}
#ifdef HC_XT4
// (-DHC_XT4: [sb][g][lane][u] SLM layout so each lane loads 4 contiguous floats with load.slm.d32x4)
#define HC_XT4_IDX(k) (((k) & ~255) | (((k) & 12) << 4) | (((k) & 240) >> 2) | ((k) & 3))
inline float q8sb_dot_x4(__global const uchar* p, __local const float* x) {
  const int lane = get_sub_group_local_id();
  const float d = vload_half(lane / 2, (__global const half*)p);
  const uint4 q = vload4(0, (__global const uint*)(p + 16 + 16 * lane));
  const float4 x0 = vload4(lane, x + 0), x1 = vload4(lane, x + 64);
  const float4 x2 = vload4(lane, x + 128), x3 = vload4(lane, x + 192);
  const char4 c0 = as_char4(q.x), c1 = as_char4(q.y), c2 = as_char4(q.z), c3 = as_char4(q.w);
  float acc = 0.0f;
  acc = fma((float)c0.x, x0.x, acc); acc = fma((float)c0.y, x0.y, acc);
  acc = fma((float)c0.z, x0.z, acc); acc = fma((float)c0.w, x0.w, acc);
  acc = fma((float)c1.x, x1.x, acc); acc = fma((float)c1.y, x1.y, acc);
  acc = fma((float)c1.z, x1.z, acc); acc = fma((float)c1.w, x1.w, acc);
  acc = fma((float)c2.x, x2.x, acc); acc = fma((float)c2.y, x2.y, acc);
  acc = fma((float)c2.z, x2.z, acc); acc = fma((float)c2.w, x2.w, acc);
  acc = fma((float)c3.x, x3.x, acc); acc = fma((float)c3.y, x3.y, acc);
  acc = fma((float)c3.z, x3.z, acc); acc = fma((float)c3.w, x3.w, acc);
  return d * acc;
}
inline float q8ssb_dot_x4(__global const uchar* p, __local const float* x) {
  const int lane = get_sub_group_local_id();
  const float s = ((__global const float*)p)[lane];
  const uint4 q = vload4(0, (__global const uint*)(p + 64 + 16 * lane));
  const float4 x0 = vload4(lane, x + 0), x1 = vload4(lane, x + 64);
  const float4 x2 = vload4(lane, x + 128), x3 = vload4(lane, x + 192);
  const char4 c0 = as_char4(q.x), c1 = as_char4(q.y), c2 = as_char4(q.z), c3 = as_char4(q.w);
  float acc = 0.0f;
  acc = fma(s * (float)c0.x, x0.x, acc); acc = fma(s * (float)c0.y, x0.y, acc);
  acc = fma(s * (float)c0.z, x0.z, acc); acc = fma(s * (float)c0.w, x0.w, acc);
  acc = fma(s * (float)c1.x, x1.x, acc); acc = fma(s * (float)c1.y, x1.y, acc);
  acc = fma(s * (float)c1.z, x1.z, acc); acc = fma(s * (float)c1.w, x1.w, acc);
  acc = fma(s * (float)c2.x, x2.x, acc); acc = fma(s * (float)c2.y, x2.y, acc);
  acc = fma(s * (float)c2.z, x2.z, acc); acc = fma(s * (float)c2.w, x2.w, acc);
  acc = fma(s * (float)c3.x, x3.x, acc); acc = fma(s * (float)c3.y, x3.y, acc);
  acc = fma(s * (float)c3.z, x3.z, acc); acc = fma(s * (float)c3.w, x3.w, acc);
  return acc;
}
inline float bf16sb_dot_x4(__global const ushort* p, __local const float* x) {
  const int lane = get_sub_group_local_id();
  const uint8 q = vload8(lane, (__global const uint*)p);
  const float4 x0 = vload4(lane, x + 0), x1 = vload4(lane, x + 64);
  const float4 x2 = vload4(lane, x + 128), x3 = vload4(lane, x + 192);
  float acc = 0.0f;
  acc = fma(bf16_at(q.s0, 0), x0.x, acc); acc = fma(bf16_at(q.s0, 1), x0.y, acc);
  acc = fma(bf16_at(q.s1, 0), x0.z, acc); acc = fma(bf16_at(q.s1, 1), x0.w, acc);
  acc = fma(bf16_at(q.s2, 0), x1.x, acc); acc = fma(bf16_at(q.s2, 1), x1.y, acc);
  acc = fma(bf16_at(q.s3, 0), x1.z, acc); acc = fma(bf16_at(q.s3, 1), x1.w, acc);
  acc = fma(bf16_at(q.s4, 0), x2.x, acc); acc = fma(bf16_at(q.s4, 1), x2.y, acc);
  acc = fma(bf16_at(q.s5, 0), x2.z, acc); acc = fma(bf16_at(q.s5, 1), x2.w, acc);
  acc = fma(bf16_at(q.s6, 0), x3.x, acc); acc = fma(bf16_at(q.s6, 1), x3.y, acc);
  acc = fma(bf16_at(q.s7, 0), x3.z, acc); acc = fma(bf16_at(q.s7, 1), x3.w, acc);
  return acc;
}
inline float f32sb_dot_x4(__global const float* p, __local const float* x) {
  const int lane = get_sub_group_local_id();
  const float4 w0 = vload4(4 * lane + 0, p), x0 = vload4(lane, x + 0);
  const float4 w1 = vload4(4 * lane + 1, p), x1 = vload4(lane, x + 64);
  const float4 w2 = vload4(4 * lane + 2, p), x2 = vload4(lane, x + 128);
  const float4 w3 = vload4(4 * lane + 3, p), x3 = vload4(lane, x + 192);
  float acc = 0.0f;
  acc = fma(w0.x, x0.x, acc); acc = fma(w0.y, x0.y, acc);
  acc = fma(w0.z, x0.z, acc); acc = fma(w0.w, x0.w, acc);
  acc = fma(w1.x, x1.x, acc); acc = fma(w1.y, x1.y, acc);
  acc = fma(w1.z, x1.z, acc); acc = fma(w1.w, x1.w, acc);
  acc = fma(w2.x, x2.x, acc); acc = fma(w2.y, x2.y, acc);
  acc = fma(w2.z, x2.z, acc); acc = fma(w2.w, x2.w, acc);
  acc = fma(w3.x, x3.x, acc); acc = fma(w3.y, x3.y, acc);
  acc = fma(w3.z, x3.z, acc); acc = fma(w3.w, x3.w, acc);
  return acc;
}
#endif
// (-DHC_KS4 / -DHC_UP_OPT: as_char4 byte unpack, exact same products and sum order as q8sb_dot_r / q8ssb_dot_r)
inline float q8sb_dot_c4_slm(float d, uint4 q, __local const float* x) {
  const int lane = get_sub_group_local_id();
  const char4 c0 = as_char4(q.x), c1 = as_char4(q.y), c2 = as_char4(q.z), c3 = as_char4(q.w);
  float acc = 0.0f;
  acc = fma((float)c0.x, x[16 * 0 + lane], acc);  acc = fma((float)c0.y, x[16 * 1 + lane], acc);
  acc = fma((float)c0.z, x[16 * 2 + lane], acc);  acc = fma((float)c0.w, x[16 * 3 + lane], acc);
  acc = fma((float)c1.x, x[16 * 4 + lane], acc);  acc = fma((float)c1.y, x[16 * 5 + lane], acc);
  acc = fma((float)c1.z, x[16 * 6 + lane], acc);  acc = fma((float)c1.w, x[16 * 7 + lane], acc);
  acc = fma((float)c2.x, x[16 * 8 + lane], acc);  acc = fma((float)c2.y, x[16 * 9 + lane], acc);
  acc = fma((float)c2.z, x[16 * 10 + lane], acc); acc = fma((float)c2.w, x[16 * 11 + lane], acc);
  acc = fma((float)c3.x, x[16 * 12 + lane], acc); acc = fma((float)c3.y, x[16 * 13 + lane], acc);
  acc = fma((float)c3.z, x[16 * 14 + lane], acc); acc = fma((float)c3.w, x[16 * 15 + lane], acc);
  return d * acc;
}
inline float q8sb_dot_c4_reg(float d, uint4 q, const float* xv) {
  const char4 c0 = as_char4(q.x), c1 = as_char4(q.y), c2 = as_char4(q.z), c3 = as_char4(q.w);
  float acc = 0.0f;
  acc = fma((float)c0.x, xv[0], acc);  acc = fma((float)c0.y, xv[1], acc);
  acc = fma((float)c0.z, xv[2], acc);  acc = fma((float)c0.w, xv[3], acc);
  acc = fma((float)c1.x, xv[4], acc);  acc = fma((float)c1.y, xv[5], acc);
  acc = fma((float)c1.z, xv[6], acc);  acc = fma((float)c1.w, xv[7], acc);
  acc = fma((float)c2.x, xv[8], acc);  acc = fma((float)c2.y, xv[9], acc);
  acc = fma((float)c2.z, xv[10], acc); acc = fma((float)c2.w, xv[11], acc);
  acc = fma((float)c3.x, xv[12], acc); acc = fma((float)c3.y, xv[13], acc);
  acc = fma((float)c3.z, xv[14], acc); acc = fma((float)c3.w, xv[15], acc);
  return d * acc;
}
inline float q8ssb_dot_c4_slm(float s, uint4 q, __local const float* x) {
  const int lane = get_sub_group_local_id();
  const char4 c0 = as_char4(q.x), c1 = as_char4(q.y), c2 = as_char4(q.z), c3 = as_char4(q.w);
  float acc = 0.0f;
  acc = fma(s * (float)c0.x, x[16 * 0 + lane], acc);  acc = fma(s * (float)c0.y, x[16 * 1 + lane], acc);
  acc = fma(s * (float)c0.z, x[16 * 2 + lane], acc);  acc = fma(s * (float)c0.w, x[16 * 3 + lane], acc);
  acc = fma(s * (float)c1.x, x[16 * 4 + lane], acc);  acc = fma(s * (float)c1.y, x[16 * 5 + lane], acc);
  acc = fma(s * (float)c1.z, x[16 * 6 + lane], acc);  acc = fma(s * (float)c1.w, x[16 * 7 + lane], acc);
  acc = fma(s * (float)c2.x, x[16 * 8 + lane], acc);  acc = fma(s * (float)c2.y, x[16 * 9 + lane], acc);
  acc = fma(s * (float)c2.z, x[16 * 10 + lane], acc); acc = fma(s * (float)c2.w, x[16 * 11 + lane], acc);
  acc = fma(s * (float)c3.x, x[16 * 12 + lane], acc); acc = fma(s * (float)c3.y, x[16 * 13 + lane], acc);
  acc = fma(s * (float)c3.z, x[16 * 14 + lane], acc); acc = fma(s * (float)c3.w, x[16 * 15 + lane], acc);
  return acc;
}
inline float q8ssb_dot_c4_reg(float s, uint4 q, const float* xv) {
  const char4 c0 = as_char4(q.x), c1 = as_char4(q.y), c2 = as_char4(q.z), c3 = as_char4(q.w);
  float acc = 0.0f;
  acc = fma(s * (float)c0.x, xv[0], acc);  acc = fma(s * (float)c0.y, xv[1], acc);
  acc = fma(s * (float)c0.z, xv[2], acc);  acc = fma(s * (float)c0.w, xv[3], acc);
  acc = fma(s * (float)c1.x, xv[4], acc);  acc = fma(s * (float)c1.y, xv[5], acc);
  acc = fma(s * (float)c1.z, xv[6], acc);  acc = fma(s * (float)c1.w, xv[7], acc);
  acc = fma(s * (float)c2.x, xv[8], acc);  acc = fma(s * (float)c2.y, xv[9], acc);
  acc = fma(s * (float)c2.z, xv[10], acc); acc = fma(s * (float)c2.w, xv[11], acc);
  acc = fma(s * (float)c3.x, xv[12], acc); acc = fma(s * (float)c3.y, xv[13], acc);
  acc = fma(s * (float)c3.z, xv[14], acc); acc = fma(s * (float)c3.w, xv[15], acc);
  return acc;
}
// (Q4S, -DHC_UP_OPT: q4ssb_dot_v's products and order, the lane's scale and min in sm and its 16 steps in q)
inline float q4ssb_dot_c4_reg(float2 sm, uint2 q, const float* xv) {
  const uint w[2] = {q.x, q.y};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc = fma(sm.x * (float)((w[j / 8] >> (4 * (j % 8))) & 0xF) - sm.y, xv[j], acc);
  return acc;
}
// Partial sums of lo[n] = W_down[n] . xn over K slice ks (HCK / KS values; n < N: the low-rank and the inject rows),
// xn = per-stream RMS norm of res row r0 times w; part [KS][N]; the streams' 1 / rms to rinv. grid (256 * ceil(N / 16),
// KS), local (256, 1): a sub-group per (row, slice), so enough threads run (one row per sub-group over all of K: 21
// work-groups, 3x slower than the int8 GEMV path).
#ifndef HC_KS
#define HC_KS 8
#endif
// -DHC_BENCH_NODOT (bench/pp_kit's hc part only, 2026-12-22): the mixers without their weights' dot products, every
// superblock loop's trip count 0, so what is left is the launch, the norms, the staging, the gates and the stores. The
// engine never builds it (no -DPP_KIT)
#ifdef HC_BENCH_NODOT
#ifndef PP_KIT
#error "HC_BENCH_NODOT: bench/pp_kit only"
#endif
#define HC_DSB(n) 0
#else
#define HC_DSB(n) (n)
#endif
#ifndef HC_RT
#define HC_RT 1  // rows (single tokens: 1; the 2-8 rows of a verification pass, each computed as a single token is)
#endif
// The staged activations' local arrays, a row each (2026-12-22): sized to the shape where the build knows it, else to
// the largest model's (HCK / HC_KS, 1,024). At 8 rows the largest sizes took 40 KB (hc_down1) / 32 KB (hc_up1) a
// work-group, so on the laptop's Xe-LPG (64 KB a Xe-core) 1 / 2 groups ran where one token runs 7: 8 rows 4.8x one
// token's time (`pp_kit hc`). Qwen4's at 8 rows: 32 / 8 KB. hc_up1's verification builds have no HC_SHAPE (it spilled
// there), so they pass the low rank's padded width alone, -DHC_SKPC (KP rounded up to 256; verification rows only).
// Every index stays below the shape's size (HC_XT keeps an element in its superblock): the same values, bit for bit
#ifdef HC_SHAPE
#define HC_DXS (HC_SHC * HC_SE / HC_KS)
#define HC_UXS HC_SKP
#elif defined(HC_SKPC)
#if HC_RT == 1
#error "HC_SKPC: a verification pass's rows only (one token builds hc_up1 with HC_SHAPE)"
#endif
#define HC_DXS (HCK / HC_KS)
#define HC_UXS HC_SKPC
#else
#define HC_DXS (HCK / HC_KS)
#define HC_UXS 1024
#endif
// -DHC_SHAPE (ARC_HC_FLAT=1, 2026-12-07, opt-in): the mixer's shape as build constants (HC_SE = E, HC_SHC = HC,
// HC_SN = N, and for hc_up1 HC_SKP = KP, HC_SLR = LR; work-groups of 256), so every loop's trip count is known and
// unrolled: a work-item's loads of a step go out together instead of one loop step's at a time. hc_down1 had 8 + 4 + 4
// such steps (the stream's RMS, the slice's activations, the slice's superblocks), each a memory latency on a GPU
// whose many Xe-cores get few work-groups each (136 a launch: a B60's hc_down1 32.7 us for 2.4 MB). The same values
// in the same order: bit for bit. The host passes the same values as the arguments and checks E % 256 == 0
#ifdef HC_SHAPE
#define HC_UNROLL _Pragma("unroll")
#else
#define HC_UNROLL
#endif
// -DHC_CMB (ARC_HC_CFUSE=1, 2026-12-07, opt-in; one row): the combine just before this mixer (hc_combine: res[c E + i]
// += wc out[i], wc = 2 sigmoid(inject[off + c] / HC)) done inside it instead of in a launch of its own. hc_down1
// computes the combined values where it reads the streams (its RMS and its slice), the same expression as
// hc_combine's, and stores the streams' wc in cw; it writes no stream (other work-groups still read the old values).
// hc_up1 reads each (c, i) it gates once, combines it the same way and writes it back: a value has one reader there.
// out is the block output (hco_, which hc_up1 overwrites with the mixed row after its own reads). Bit for bit
#ifdef HC_CMB
#if HC_RT != 1 || defined(HC_RINV) || !defined(HC_SHAPE)
#error "HC_CMB: one row, with HC_SHAPE (hc_up1 keeps the streams' values in registers), not with HC_RINV"
#endif
#define HC_CMB_ARG , __global const float* out, __global const float* inject, int off, __global float* cw
#else
#define HC_CMB_ARG
#endif
// -DHC_TAIL=n0 (ARC_HC_DOWN_WAVE, 2026-12-12; one row, with HC_SHAPE): the rows n0 .. n0 + 15 (the last 16: Qwen4's
// 4 inject rows and their padding, n0 = 256) by sub-group 0 of work-groups 0 .. 15, after its own row, instead of by a
// 17th group a slice: 2,048 sub-groups a launch, not 2,176. Each row's sum is the same: bit for bit
#if defined(HC_TAIL) && (HC_RT != 1 || !defined(HC_SHAPE))
#error "HC_TAIL: one row, with HC_SHAPE"
#endif
// -DHC_WAHEAD (ARC_HC_DOWN_AHEAD, 2026-12-21; with HC_SHAPE, the Q8 / Q8S weights): the sub-group's row's weights of
// the slice read into registers first, before the streams' RMS and the slice's activations (two barriers), instead of
// after them: their latency under the activations' instead of after it. The same values, the same dots in the same
// order: bit for bit. A tail row (HC_TAIL's second) reads its own as before. The laptop's 125H 13 % slower (no
// spill); no spill on bmg-g21 at 128 or 256 registers either (ocloc 26.40)
#if defined(HC_WAHEAD) && (!defined(HC_SHAPE) || defined(HC_F32) || defined(HC_BF16) || defined(HC_Q6S))
#error "HC_WAHEAD: with HC_SHAPE, Q8 / Q8S weights"
#endif
// -DHC_KS4 (ARC_HC_DEC bit 1; with HC_SHAPE, Q8 / Q8S weights, HC == 4, E % 512 == 0): one full stream per work-group
// (grid y = HC instead of HC_KS = 8), 2-step sub-group RMS reduction (2 barriers instead of 6), res values cached in
// registers from the RMS loop, and 4+4 pipelined weight loads. Each sub-group writes both halves' partial sums into
// part[2*c] and part[2*c+1], bit for bit with HC_KS = 8.
#ifdef HC_KS4
#if !defined(HC_SHAPE) || defined(HC_F32) || defined(HC_BF16) || defined(HC_Q4S) || defined(HC_TAIL) || \
    defined(HC_WAHEAD) || HC_SHC != 4 || (HC_SE % 512) != 0
#error "HC_KS4: requires HC_SHAPE, Q8/Q8S weights, HC==4, E%512==0, without HC_TAIL or HC_WAHEAD"
#endif
#endif
// -DHC_XT4 (ARC_HC_DOWN_XT4, GpuDefaults::hc_down_xt4; with HC_SHAPE, without HC_Q6S, HC_Q4S, HC_TAIL, HC_WAHEAD
// or HC_KS4): the slice's activations in local memory as [sb][g][lane][u] (HC_XT4_IDX, 16 load.slm.d32x4 reads a
// superblock instead of 64 scalar reads), and for one row (!HC_RINV, HC_SHC * 2 == HC_KS, HC_SE % 512 == 0) a
// 2-barrier sub-group RMS reduction with the half-slice in registers; the same j = 0..15 FMA and t = 0..7 sum order:
// bit for bit (#295).
#ifdef HC_XT4
#if !defined(HC_SHAPE) || defined(HC_Q6S) || defined(HC_Q4S) || defined(HC_TAIL) || defined(HC_WAHEAD) || \
    defined(HC_KS4)
#error "HC_XT4: requires HC_SHAPE (Q8/Q8S/BF16/F32), without HC_TAIL, HC_WAHEAD or HC_KS4"
#endif
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_down1(__global const float* res, int r0, __global const float* w, int E, int HC, float eps,
                       __global const uchar* wd, int N, __global float* part, __global float* rinv HC_CMB_ARG) {
#ifdef HC_KS4
  E = HC_SE, HC = HC_SHC, N = HC_SN;
#define HC_HSB (HC_SE / 512)
#define HC_ET (HC_SE / 256)
  __local float xs[HC_RT][HC_SE];
  __local float lred[16];
  const int li = get_local_id(0), c = get_group_id(1);
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
  const int n = get_group_id(0) * 16 + sg;
  const int nsb = HC * E / 256, s0 = c * HC_ET;
  float wda[HC_HSB];
  uint4 wqa[HC_HSB];
  HC_UNROLL
  for (int sb = 0; sb < HC_HSB; ++sb) {
    wda[sb] = 0.0f;
    wqa[sb] = (uint4)0;
    if (n < N && sb < HC_DSB(HC_HSB)) {
#ifdef HC_Q8S
      __global const uchar* p = wd + ((size_t)n * nsb + s0 + sb) * 320;
      wda[sb] = ((__global const float*)p)[lane];
      wqa[sb] = vload4(0, (__global const uint*)(p + 64 + 16 * lane));
#else
      __global const uchar* p = wd + ((size_t)n * nsb + s0 + sb) * 272;
      wda[sb] = vload_half(lane / 2, (__global const half*)p);
      wqa[sb] = vload4(0, (__global const uint*)(p + 16 + 16 * lane));
#endif
    }
  }
#ifdef HC_CMB
  const float wc = 2.0f / (1.0f + exp(-inject[off + c] / (float)HC));
#endif
  for (int r = 0; r < HC_RT; ++r) {
    __global const float* xr = res + (size_t)(r0 + r) * HC * E + c * E;
#ifdef HC_RINV
    const float rr = rinv[r * HC + c];
    HC_UNROLL
    for (int t = 0; t < HC_ET; ++t) {
      const int i = li + 256 * t;
      xs[r][HC_XT(i)] = xr[i] * rr * w[c * E + i];
    }
#else
    float xv[HC_ET];
    float ss = 0.0f;
    HC_UNROLL
    for (int t = 0; t < HC_ET; ++t) {
      const int i = li + 256 * t;
#ifdef HC_CMB
      const float v = xr[i] + wc * out[i];
#else
      const float v = xr[i];
#endif
      xv[t] = v;
      ss += v * v;
    }
    const float sgs = sub_group_reduce_add(ss);
    if (lane == 0) lred[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rr = rsqrt(sub_group_reduce_add(lred[lane]) / E + eps);
#if HC_RT > 1
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
    HC_UNROLL
    for (int t = 0; t < HC_ET; ++t) {
      const int i = li + 256 * t;
      xs[r][HC_XT(i)] = xv[t] * rr * w[c * E + i];
    }
    if (get_group_id(0) == 0 && li == 0) {
      rinv[r * HC + c] = rr;
#ifdef HC_CMB
      cw[c] = wc;
#endif
    }
#endif
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (n >= N) return;
  float wdb[HC_HSB];
  uint4 wqb[HC_HSB];
  HC_UNROLL
  for (int sb = 0; sb < HC_HSB; ++sb) {
    wdb[sb] = 0.0f;
    wqb[sb] = (uint4)0;
    if (sb < HC_DSB(HC_HSB)) {
#ifdef HC_Q8S
      __global const uchar* p = wd + ((size_t)n * nsb + s0 + HC_HSB + sb) * 320;
      wdb[sb] = ((__global const float*)p)[lane];
      wqb[sb] = vload4(0, (__global const uint*)(p + 64 + 16 * lane));
#else
      __global const uchar* p = wd + ((size_t)n * nsb + s0 + HC_HSB + sb) * 272;
      wdb[sb] = vload_half(lane / 2, (__global const half*)p);
      wqb[sb] = vload4(0, (__global const uint*)(p + 16 + 16 * lane));
#endif
    }
  }
  float acc0[HC_RT], acc1[HC_RT];
#pragma unroll
  for (int r = 0; r < HC_RT; ++r) acc0[r] = acc1[r] = 0.0f;
  HC_UNROLL
  for (int sb = 0; sb < HC_DSB(HC_HSB); ++sb)
#pragma unroll
    for (int r = 0; r < HC_RT; ++r)
#ifdef HC_Q8S
      acc0[r] += q8ssb_dot_c4_slm(wda[sb], wqa[sb], xs[r] + sb * 256);
#else
      acc0[r] += q8sb_dot_c4_slm(wda[sb], wqa[sb], xs[r] + sb * 256);
#endif
#pragma unroll
  for (int r = 0; r < HC_RT; ++r) {
    const float a0 = sub_group_reduce_add(acc0[r]);
    if (lane == 0) part[((size_t)r * HC_KS + 2 * c) * N + n] = a0;
  }
  HC_UNROLL
  for (int sb = 0; sb < HC_DSB(HC_HSB); ++sb)
#pragma unroll
    for (int r = 0; r < HC_RT; ++r)
#ifdef HC_Q8S
      acc1[r] += q8ssb_dot_c4_slm(wdb[sb], wqb[sb], xs[r] + (HC_HSB + sb) * 256);
#else
      acc1[r] += q8sb_dot_c4_slm(wdb[sb], wqb[sb], xs[r] + (HC_HSB + sb) * 256);
#endif
#pragma unroll
  for (int r = 0; r < HC_RT; ++r) {
    const float a1 = sub_group_reduce_add(acc1[r]);
    if (lane == 0) part[((size_t)r * HC_KS + 2 * c + 1) * N + n] = a1;
  }
#undef HC_HSB
#undef HC_ET
#else
#ifdef HC_SHAPE
  E = HC_SE, HC = HC_SHC, N = HC_SN;
  const int ls = 256;
#else
  const int ls = get_local_size(0);
#endif
#ifdef HC_XT4
#define HC_DXT(k) HC_XT4_IDX(k)
#else
#define HC_DXT(k) HC_XT(k)
#endif
  __local float xs[HC_RT][HC_DXS];
  const int li = get_local_id(0), ks = get_group_id(1), SL = HC * E / HC_KS;
  const int k0 = ks * SL, c = k0 / E;  // (a slice lies in one stream: E is a multiple of SL)
#ifdef HC_WAHEAD
#define HC_WNSB (HC_SHC * HC_SE / HC_KS / 256)  // (the slice's superblocks, a build constant)
  float wda[HC_WNSB];
  uint4 wqa[HC_WNSB];
  {
    const int na = get_group_id(0) * 16 + get_sub_group_id(), lane = get_sub_group_local_id();
    HC_UNROLL
    for (int sb = 0; sb < HC_WNSB; ++sb) {
      wda[sb] = 0.0f, wqa[sb] = (uint4)0;
      if (na < N && sb < HC_DSB(HC_WNSB)) {
#ifdef HC_Q8S
        __global const uchar* p = wd + ((size_t)na * (HC * E / 256) + k0 / 256 + sb) * 320;
        wda[sb] = ((__global const float*)p)[lane];
        wqa[sb] = vload4(0, (__global const uint*)(p + 64 + 16 * lane));
#else
        __global const uchar* p = wd + ((size_t)na * (HC * E / 256) + k0 / 256 + sb) * 272;
        wda[sb] = vload_half(lane / 2, (__global const half*)p);
        wqa[sb] = vload4(0, (__global const uint*)(p + 16 + 16 * lane));
#endif
      }
    }
  }
#endif
#ifdef HC_CMB
  const float wc = 2.0f / (1.0f + exp(-inject[off + c] / (float)HC));
#define HC_XV(xr, j) ((xr)[j] + wc * out[(j) - c * E])  // (stream c's value j after the combine)
#else
#define HC_XV(xr, j) ((xr)[j])
#endif
#if defined(HC_XT4) && !defined(HC_RINV) && HC_RT == 1 && HC_SHC * 2 == HC_KS && (HC_SE % 512) == 0
  __local float lred[16];
  {
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int half_sel = (k0 - c * E) / SL;
    __global const float* xr = res + (size_t)r0 * HC * E;
    float xv_sl[HC_SHC * HC_SE / HC_KS / 256];
    float ss = 0.0f;
    if (half_sel == 0) {
      HC_UNROLL
      for (int t = 0; t < E / 256; ++t) {
        const int i = li + 256 * t;
        const float v = HC_XV(xr, c * E + i);
        if (t < SL / 256) xv_sl[t] = v;
        ss += v * v;
      }
    } else {
      HC_UNROLL
      for (int t = 0; t < E / 256; ++t) {
        const int i = li + 256 * t;
        const float v = HC_XV(xr, c * E + i);
        if (t >= SL / 256) xv_sl[t - SL / 256] = v;
        ss += v * v;
      }
    }
    const float sgs = sub_group_reduce_add(ss);
    if (lane == 0) lred[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rr = rsqrt(sub_group_reduce_add(lred[lane]) / E + eps);
    HC_UNROLL
    for (int t = 0; t < SL / 256; ++t) {
      const int i = li + 256 * t;
      xs[0][HC_DXT(i)] = xv_sl[t] * rr * w[k0 + i];
    }
    if (get_group_id(0) == 0 && li == 0 && (k0 % E) == 0) {
      rinv[c] = rr;
#ifdef HC_CMB
      cw[c] = wc;
#endif
    }
  }
#else
  __local float rs[HC_RT];
  for (int r = 0; r < HC_RT; ++r) {
#ifdef HC_RINV  // (hc_combine_rms computed them: the same values)
    if (li == 0) rs[r] = rinv[r * HC + c];
#else
    __global const float* xr = res + (size_t)(r0 + r) * HC * E;
    float ss = 0.0f;
#ifdef HC_SHAPE
    HC_UNROLL
    for (int t = 0; t < E / 256; ++t) {
      const int i = li + 256 * t;
#else
    for (int i = li; i < E; i += ls) {
#endif
      const float v = HC_XV(xr, c * E + i);
      ss += v * v;
    }
    ss = work_group_reduce_add(ss);
    if (li == 0) rs[r] = rsqrt(ss / E + eps);
#endif
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = 0; r < HC_RT; ++r) {
    __global const float* xr = res + (size_t)(r0 + r) * HC * E;
    const float rr = rs[r];
#ifdef HC_SHAPE
    HC_UNROLL
    for (int t = 0; t < SL / 256; ++t) {
      const int i = li + 256 * t;
      xs[r][HC_DXT(i)] = HC_XV(xr, k0 + i) * rr * w[k0 + i];
    }
#else
    for (int i = li; i < SL; i += ls) xs[r][HC_DXT(i)] = HC_XV(xr, k0 + i) * rr * w[k0 + i];
#endif
#ifndef HC_RINV
    if (get_group_id(0) == 0 && li == 0 && (k0 % E) == 0) {
      rinv[r * HC + c] = rr;
#ifdef HC_CMB
      cw[c] = wc;
#endif
    }
#endif
  }
#endif
#undef HC_XV
  barrier(CLK_LOCAL_MEM_FENCE);
  const int nsb = HC * E / 256, s0 = k0 / 256;
#ifdef HC_TAIL
  const int nrow = get_sub_group_id() == 0 && get_group_id(0) < 16 ? 2 : 1;  // (uniform over the sub-group)
  for (int t = 0; t < nrow; ++t) {
  const int n = t ? HC_TAIL + (int)get_group_id(0) : (int)(get_group_id(0) * 16 + get_sub_group_id());
#else
  {
  const int n = get_group_id(0) * 16 + get_sub_group_id();
#endif
  if (n >= N) return;
  float acc[HC_RT];
#pragma unroll
  for (int r = 0; r < HC_RT; ++r) acc[r] = 0.0f;
#ifdef HC_WAHEAD
  if (n == get_group_id(0) * 16 + get_sub_group_id()) {  // (the row read ahead; uniform over the sub-group)
    HC_UNROLL
    for (int sb = 0; sb < HC_DSB(HC_WNSB); ++sb)
#pragma unroll
      for (int r = 0; r < HC_RT; ++r)
#ifdef HC_Q8S
        acc[r] += q8ssb_dot_r(wda[sb], wqa[sb], xs[r] + sb * 256);
#else
        acc[r] += q8sb_dot_r(wda[sb], wqa[sb], xs[r] + sb * 256);
#endif
  } else {
#endif
#if defined(HC_TAIL) && !defined(NO_SG8)
  // (32-byte registers, the kinds with 8-lane sub-groups: all four superblocks' loads at once spilled 64 bytes a thread
  //  in the second row's loop on the laptop's driver 9175, the Q8 forms; two at a time, none)
  __attribute__((opencl_unroll_hint(2)))
#else
  HC_UNROLL
#endif
  for (int sb = 0; sb < HC_DSB(SL / 256); ++sb)
#pragma unroll
    for (int r = 0; r < HC_RT; ++r)
#if defined(HC_F32)
#ifdef HC_XT4
      acc[r] += f32sb_dot_x4((__global const float*)wd + ((size_t)n * nsb + s0 + sb) * 256, xs[r] + sb * 256);
#else
      acc[r] += f32sb_dot((__global const float*)wd + ((size_t)n * nsb + s0 + sb) * 256, xs[r] + sb * 256, 256);
#endif
#elif defined(HC_BF16)
#ifdef HC_XT4
      acc[r] += bf16sb_dot_x4((__global const ushort*)wd + ((size_t)n * nsb + s0 + sb) * 256, xs[r] + sb * 256);
#else
      acc[r] += bf16sb_dot((__global const ushort*)wd + ((size_t)n * nsb + s0 + sb) * 256, xs[r] + sb * 256);
#endif
#elif defined(HC_Q8S)
#ifdef HC_XT4
      acc[r] += q8ssb_dot_x4(wd + ((size_t)n * nsb + s0 + sb) * 320, xs[r] + sb * 256);
#else
      acc[r] += q8ssb_dot_v(wd + ((size_t)n * nsb + s0 + sb) * 320, xs[r] + sb * 256, 256);
#endif
#elif defined(HC_Q6S)
      acc[r] += q6ssb_dot_v(wd + ((size_t)n * nsb + s0 + sb) * 224, xs[r] + sb * 256, 256);
#else
#ifdef HC_XT4
      acc[r] += q8sb_dot_x4(wd + ((size_t)n * nsb + s0 + sb) * 272, xs[r] + sb * 256);
#else
      acc[r] += q8sb_dot(wd + ((size_t)n * nsb + s0 + sb) * 272, xs[r] + sb * 256);
#endif
#endif
#ifdef HC_WAHEAD
  }
#undef HC_WNSB
#endif
#pragma unroll
  for (int r = 0; r < HC_RT; ++r) {
    const float a = sub_group_reduce_add(acc[r]);
    if (get_sub_group_local_id() == 0) part[((size_t)r * HC_KS + ks) * N + n] = a;
  }
  }  // (the sub-group's rows)
#undef HC_DXT
#endif
}
#ifdef HC_UPQ
// (hc_up1 -DHC_UPQ: lane pair j's 16 values of a 32-value block at i0 of the token's row, rounded as quant_store16
//  does per 32 (act32): the same amax, 127 / amax, rounding, sum, packing and addresses; res what the int8 values
//  miss, as its Q2_AQ residual. Lanes 0 and 1 store)
inline void hc_q16(const float* v, float* res, int j, int i0, int M, __global char* aq, __global float* asc,
                   __global ushort* absum) {
  float amax = 0.0f;
#pragma unroll
  for (int k = 0; k < 16; ++k) amax = fmax(amax, fabs(v[k]));
  amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  int sum = 0;
  uint pk[4] = {0, 0, 0, 0};
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int q = convert_int_rte(v[k] * inv);
    sum += q;
    pk[k / 4] |= (uint)(q & 0xFF) << (8 * (k % 4));
    res[k] = v[k] - (float)q * (amax / 127.0f);
  }
  if (get_sub_group_local_id() < 2) {
    vstore4((uint4)(pk[0], pk[1], pk[2], pk[3]), 0, (__global uint*)(aq + i0 + 16 * j));
    absum[(size_t)(i0 / 16 + j) * M] = (ushort)(short)sum;
    if (j == 0) asc[(size_t)(i0 / 32) * M] = amax / 127.0f;
  }
}
// (rows 1 to M - 1 of the block at i0 as zeros, as swiglu_quant writes the rows past the token)
inline void hc_q0(int i0, int M, int E, __global char* aq, __global float* asc, __global ushort* absum) {
  for (int mm = 1 + get_sub_group_local_id(); mm < M; mm += 16) {
    vstore8((uint8)0, 0, (__global uint*)(aq + (size_t)mm * E + i0));
    absum[(size_t)(i0 / 16) * M + mm] = 0;
    absum[(size_t)(i0 / 16 + 1) * M + mm] = 0;
    asc[(size_t)(i0 / 32) * M + mm] = 0.0f;
  }
}
#endif
// mixed[i] = mean over the streams c of xn_c[i] * sigmoid(W_up[c E + i] . silu(lo / HC)), lo = the sum of the partial
// sums (LR values, the rest of the KP-wide input zero). grid (256 * ceil(E / 16)), local (256): a sub-group per i.
#ifdef HC_CMB
#define HC_RES_T __global float*  // (hc_up1 writes the combined streams back)
#else
#define HC_RES_T __global const float*
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_up1(HC_RES_T res, int r0, __global const float* w, __global const float* rinv,
                     __global const float* part, int N, __global float* lo, int LR, int KP, int E, int HC,
                     __global const uchar* wu, __global float* mixed
#ifdef HC_CMB
                     , __global const float* cw
#endif
#ifdef HC_UPQ
                     , __global char* aq, __global float* asc, __global ushort* absum, int M
#endif
                     ) {
// (-DHC_UPQ, ARC_HC_UP1_QUANT, one token: work-groups of 512, 32 sub-groups, so that a work-group holds whole 32-value
//  blocks of the mixed row and quantizes them itself, quant_rows' launch saved; HC_LS the staging loop's stride)
#ifdef HC_UPQ
#define HC_LS 512
#define HC_SGS 32
#else
#define HC_LS 256
#define HC_SGS 16
#endif
#ifdef HC_UP_OPT
#if !defined(HC_SHAPE) || defined(HC_F32) || defined(HC_BF16) || HC_SKP != 256 || HC_SLR != 256 || \
    (defined(HC_Q4S) && (HC_RT != 1 || !defined(HC_UPQ)))
#error "HC_UP_OPT: requires HC_SHAPE, Q8/Q8S/Q6S weights (one token quantized here: Q4S too), KP==256, LR==256"
#endif
  E = HC_SE, HC = HC_SHC, N = HC_SN, KP = HC_SKP, LR = HC_SLR;
  const int li = get_local_id(0), lane = get_sub_group_local_id(), sg = get_sub_group_id();
#define HC_UP_ST float  // (a row's scale, its values: the lane's part)
#define HC_UP_QT uint4
#ifdef HC_Q4S
#undef HC_UP_ST
#undef HC_UP_QT
#define HC_UP_ST float2
#define HC_UP_QT uint2
#define HC_UP_SBB 192
#define HC_UP_LD(p, s, q)                                                                                \
  do {                                                                                                   \
    (s) = (float2)(((__global const float*)(p))[lane / 2], ((__global const float*)(p))[8 + lane / 2]);  \
    (q) = vload2(0, (__global const uint*)((p) + 64 + 8 * lane));                                        \
  } while (0)
#define HC_UP_DR(s, q, xv) q4ssb_dot_c4_reg((s), (q), (xv))
#elif defined(HC_Q8S)
#define HC_UP_SBB 320
#define HC_UP_LD(p, s, q)                                                                                \
  do {                                                                                                   \
    (s) = ((__global const float*)(p))[lane];                                                            \
    (q) = vload4(0, (__global const uint*)((p) + 64 + 16 * lane));                                       \
  } while (0)
#define HC_UP_DR(s, q, xv) q8ssb_dot_c4_reg((s), (q), (xv))
#define HC_UP_DS(s, q, xs) q8ssb_dot_c4_slm((s), (q), (xs))
#elif defined(HC_Q6S)
#define HC_UP_SBB 224
#define HC_UP_LD(p, s, q)                                                                                \
  do {                                                                                                   \
    __global const uchar* _p = (p);                                                                      \
    const float _d = *(__global const float*)_p;                                                         \
    (s) = _d * (float)((__global const char*)_p)[16 + lane];                                             \
    const uint3 _q3 = vload3(0, (__global const uint*)(_p + 32 + 12 * lane));                            \
    const uint _p3[3] = {_q3.x, _q3.y, _q3.z};                                                           \
    (q) = (uint4)(hc_q6(_p3, 0), hc_q6(_p3, 1), hc_q6(_p3, 2), hc_q6(_p3, 3));                           \
  } while (0)
#define HC_UP_DR(s, q, xv) q8ssb_dot_c4_reg((s), (q), (xv))
#define HC_UP_DS(s, q, xs) q8ssb_dot_c4_slm((s), (q), (xs))
#else
#define HC_UP_SBB 272
#define HC_UP_LD(p, s, q)                                                                                \
  do {                                                                                                   \
    (s) = vload_half(lane / 2, (__global const half*)(p));                                               \
    (q) = vload4(0, (__global const uint*)((p) + 16 + 16 * lane));                                       \
  } while (0)
#define HC_UP_DR(s, q, xv) q8sb_dot_c4_reg((s), (q), (xv))
#define HC_UP_DS(s, q, xs) q8sb_dot_c4_slm((s), (q), (xs))
#endif
#if HC_RT == 1 && defined(HC_UPQ) && HC_SHC == 4 && HC_SN <= 384
  // One-token fused quantization form (512 threads = 32 sub-groups): prefetch stream 0 upfront, use idle threads
  // 384..511 for coalesced res/w/mixed combine into lmul[4][32], read xs once into xv[16], keep c=1..3 rolled
  // (#pragma unroll 1) to stay in 128 GRF, and run coalesced mixed store + 16-lane parallel quantization in sg 0.
  __local float xs[256];
  __local float lmul[4][32];
  __local float qv[32];
  // (the host: E a multiple of 32, so every sub-group of a group has a row and writes its qv)
  const int i0_wg = get_group_id(0) * 32, i = i0_wg + sg;
  HC_UP_ST s0 = (HC_UP_ST)(0);
  HC_UP_QT q0 = (HC_UP_QT)(0);
  if (i < E && HC_DSB(1) > 0) HC_UP_LD(wu + (size_t)i * HC_UP_SBB, s0, q0);
  if (li < max(KP, N)) {
    const int k = li;
    float v = 0.0f;
    if (k < N)
      for (int q = 0; q < HC_KS; ++q) v += part[(size_t)q * N + k];
    if (get_group_id(0) == 0 && k < N) lo[k] = v;
    if (k < KP) {
      v = k < LR ? v / (float)HC : 0.0f;
      xs[HC_XT(k)] = v / (1.0f + exp(-v));
    }
  }
  if (li >= 384) {
    const int idx = li - 384, c = idx >> 5, j = idx & 31, col = i0_wg + j;
    if (col < E) {
      const int n = c * E + col;
#ifdef HC_CMB
      const float gx = res[(size_t)r0 * HC * E + n] + cw[c] * mixed[col];
      res[(size_t)r0 * HC * E + n] = gx;
#else
      const float gx = res[(size_t)r0 * HC * E + n];
#endif
      lmul[c][j] = gx * rinv[c] * w[n];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (i < E) {
    float xv[16];
    HC_UNROLL
    for (int j = 0; j < 16; ++j) xv[j] = xs[16 * j + lane];
    float m = 0.0f;
    if (HC_DSB(1) > 0) {
      const float g0 = sub_group_reduce_add(HC_UP_DR(s0, q0, xv));
      m += lmul[0][sg] / (1.0f + exp(-g0));
#pragma unroll 1
      for (int c = 1; c < 4; ++c) {
        HC_UP_ST sc;
        HC_UP_QT qc;
        HC_UP_LD(wu + (size_t)(c * E + i) * HC_UP_SBB, sc, qc);
        const float g = sub_group_reduce_add(HC_UP_DR(sc, qc, xv));
        m += lmul[c][sg] / (1.0f + exp(-g));
      }
    } else {
      HC_UNROLL
      for (int c = 0; c < 4; ++c) m += lmul[c][sg] * 0.5f;
    }
    if (lane == 0) qv[sg] = m / (float)HC;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0 && i0_wg < E) {
    const float v0 = qv[lane], v1 = qv[16 + lane];
    mixed[i0_wg + lane] = v0;
    mixed[i0_wg + 16 + lane] = v1;
    const float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f, d = amax / 127.0f;
    const int qi0 = convert_int_rte(v0 * inv), qi1 = convert_int_rte(v1 * inv);
    const int sum0 = sub_group_reduce_add(qi0), sum1 = sub_group_reduce_add(qi1);
    aq[i0_wg + lane] = (char)qi0;
    aq[i0_wg + 16 + lane] = (char)qi1;
    if (lane == 0) {
      absum[(size_t)(i0_wg / 16) * M] = (ushort)(short)sum0;
      absum[(size_t)(i0_wg / 16 + 1) * M] = (ushort)(short)sum1;
      asc[(size_t)(i0_wg / 32) * M] = d;
    }
    hc_q0(i0_wg, M, E, aq, asc, absum);
#ifdef Q2_AQ
    const float r0v = v0 - (float)qi0 * d, r1v = v1 - (float)qi1 * d;
    const float ramax = sub_group_reduce_max(fmax(fabs(r0v), fabs(r1v)));
    const float rinv2 = ramax > 0.0f ? 127.0f / ramax : 0.0f, rd = ramax / 127.0f;
    const int rq0 = convert_int_rte(r0v * rinv2), rq1 = convert_int_rte(r1v * rinv2);
    const int rsum0 = sub_group_reduce_add(rq0), rsum1 = sub_group_reduce_add(rq1);
    aq[Q2_AQ + i0_wg + lane] = (char)rq0;
    aq[Q2_AQ + i0_wg + 16 + lane] = (char)rq1;
    if (lane == 0) {
      absum[Q2_AB + (size_t)(i0_wg / 16) * M] = (ushort)(short)rsum0;
      absum[Q2_AB + (size_t)(i0_wg / 16 + 1) * M] = (ushort)(short)rsum1;
      asc[Q2_SC + (size_t)(i0_wg / 32) * M] = rd;
    }
    hc_q0(i0_wg, M, E, aq + Q2_AQ, asc + Q2_SC, absum + Q2_AB);
#endif
  }
#else
#ifdef HC_UPQ
#error "HC_UP_OPT: HC_UPQ requires HC_RT==1, HC_SHC==4, HC_SN<=384"
#endif
  // Multi-row verification (HC_RT 2..8) or non-UPQ one-token form: stream 0 prefetched before barrier, double-buffered
  // across streams, each stream's weight loaded ONCE for all HC_RT rows (instead of HC_RT times).
  __local float xs[HC_RT][256];
  const int i = get_group_id(0) * HC_SGS + sg;
  float s_cur = 0.0f;
  uint4 q_cur = (uint4)0;
  if (i < E && HC_DSB(1) > 0) HC_UP_LD(wu + (size_t)i * HC_UP_SBB, s_cur, q_cur);
  for (int r = 0; r < HC_RT; ++r)
    HC_UNROLL
    for (int t = 0; t < (max(KP, N) + HC_LS - 1) / HC_LS; ++t) {
      const int k = li + HC_LS * t;
      if (k >= max(KP, N)) break;
      float v = 0.0f;
      if (k < N)
        for (int q = 0; q < HC_KS; ++q) v += part[((size_t)r * HC_KS + q) * N + k];
      if (get_group_id(0) == 0 && k < N) lo[(size_t)r * N + k] = v;
      if (k < KP) {
        v = k < LR ? v / (float)HC : 0.0f;
        xs[r][HC_XT(k)] = v / (1.0f + exp(-v));
      }
    }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (i >= E) return;
#ifdef HC_CMB
  const float ocm = mixed[i];
#endif
  float m[HC_RT];
#pragma unroll
  for (int r = 0; r < HC_RT; ++r) m[r] = 0.0f;
#if HC_RT > 4 || (defined(HC_Q6S) && HC_RT > 1)
#pragma unroll 1
#else
  HC_UNROLL
#endif
  for (int c = 0; c < HC_SHC; ++c) {
    float s_nxt = 0.0f;
    uint4 q_nxt = (uint4)0;
    if (c + 1 < HC_SHC && HC_DSB(1) > 0) HC_UP_LD(wu + (size_t)((c + 1) * E + i) * HC_UP_SBB, s_nxt, q_nxt);
    const float gw = w[c * E + i];
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) {
#ifdef HC_CMB
      const float gxv = res[(size_t)(r0 + r) * HC * E + c * E + i] + cw[c] * ocm;
      if (lane == 0) res[(size_t)(r0 + r) * HC * E + c * E + i] = gxv;
#else
      const float gxv = res[(size_t)(r0 + r) * HC * E + c * E + i];
#endif
      const float g = HC_DSB(1) > 0 ? sub_group_reduce_add(HC_UP_DS(s_cur, q_cur, xs[r])) : 0.0f;
      m[r] += gxv * rinv[r * HC + c] * gw / (1.0f + exp(-g));
    }
    s_cur = s_nxt;
    q_cur = q_nxt;
  }
  if (lane == 0)
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) mixed[(size_t)r * E + i] = m[r] / (float)HC;
#endif
#undef HC_UP_SBB
#undef HC_UP_LD
#undef HC_UP_DR
#undef HC_UP_DS
#else
#ifdef HC_SHAPE
  E = HC_SE, HC = HC_SHC, N = HC_SN, KP = HC_SKP, LR = HC_SLR;
#endif
  __local float xs[HC_RT][HC_UXS];
  const int li = get_local_id(0);
  // (k up to N too: Qwen4's inject logits, rows 256..259, lie past its padded low rank KP = 256; Flash Next's N 336 is
  //  within its KP 512, so its loop is the same as before)
  for (int r = 0; r < HC_RT; ++r)
#ifdef HC_SHAPE
    HC_UNROLL
    for (int t = 0; t < (max(KP, N) + HC_LS - 1) / HC_LS; ++t) {
      const int k = li + HC_LS * t;
      if (k >= max(KP, N)) break;
#else
    for (int k = li; k < max(KP, N); k += get_local_size(0)) {
#endif
      float v = 0.0f;
      if (k < N)
        for (int q = 0; q < HC_KS; ++q) v += part[((size_t)r * HC_KS + q) * N + k];
      if (get_group_id(0) == 0 && k < N) lo[(size_t)r * N + k] = v;  // (the inject logits for hc_combine)
      if (k < KP) {
        v = k < LR ? v / (float)HC : 0.0f;
        xs[r][HC_XT(k)] = v / (1.0f + exp(-v));
      }
    }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int i = get_group_id(0) * HC_SGS + get_sub_group_id(), nsb = KP / 256;
  if (i >= E) return;
  float m[HC_RT];
#pragma unroll
  for (int r = 0; r < HC_RT; ++r) m[r] = 0.0f;
  // (one superblock's dot of stream row n with xs[r], by the weights' type)
#if defined(HC_F32)
#define HC_UP_DOT(n, sb, r) f32sb_dot((__global const float*)wu + ((size_t)(n) * nsb + (sb)) * 256, xs[r] + (sb) * 256, LR - (sb) * 256)
#elif defined(HC_BF16)
#define HC_UP_DOT(n, sb, r) bf16sb_dot_v((__global const ushort*)wu + ((size_t)(n) * nsb + (sb)) * 256, xs[r] + (sb) * 256, LR - (sb) * 256)
#elif defined(HC_Q8S)
#define HC_UP_DOT(n, sb, r) q8ssb_dot_v(wu + ((size_t)(n) * nsb + (sb)) * 320, xs[r] + (sb) * 256, LR - (sb) * 256)
#elif defined(HC_Q6S)
#define HC_UP_DOT(n, sb, r) q6ssb_dot_v(wu + ((size_t)(n) * nsb + (sb)) * 224, xs[r] + (sb) * 256, LR - (sb) * 256)
#elif defined(HC_Q4S)
#define HC_UP_DOT(n, sb, r) q4ssb_dot_v(wu + ((size_t)(n) * nsb + (sb)) * 192, xs[r] + (sb) * 256, LR - (sb) * 256)
#else
#define HC_UP_DOT(n, sb, r) q8sb_dot_v(wu + ((size_t)(n) * nsb + (sb)) * 272, xs[r] + (sb) * 256, LR - (sb) * 256)
#endif
  // (the gate's operands: the stream value (combined first with -DHC_CMB, and written back), its 1 / rms and the norm
  //  weight. -DHC_SHAPE loads them for every stream before the dots, so their loads overlap the weights'; the same
  //  values either way)
#ifdef HC_CMB
  const float ocm = mixed[i];  // (the block output, read before this sub-group writes its mixed value there)
#define HC_GX(n, c, r) (res[(size_t)(r0 + (r)) * HC * E + (n)] + cw[c] * ocm)
#else
#define HC_GX(n, c, r) (res[(size_t)(r0 + (r)) * HC * E + (n)])
#endif
  // (one row only: with the 2-8 rows of a verification pass these HC x rows values, the streams' loop unrolled with
  //  them, spilled on mtl: 320 bytes a thread at 4 rows, 3,936 at 8; and the rest of the shape still spilled there,
  //  so the host builds hc_up1 with -DHC_SHAPE for one row only)
#if defined(HC_SHAPE) && HC_RT == 1
#define HC_GPRE 1
#define HC_UNROLL1 HC_UNROLL
#else
#define HC_UNROLL1
#endif
#ifdef HC_GPRE
  float gx[HC_SHC][HC_RT], gr[HC_SHC][HC_RT], gw[HC_SHC];
  HC_UNROLL
  for (int c = 0; c < HC_SHC; ++c) {
    gw[c] = w[c * E + i];
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) gx[c][r] = HC_GX(c * E + i, c, r), gr[c][r] = rinv[r * HC + c];
  }
#define HC_GATE(n, c, r, g) (gx[c][r] * gr[c][r] * gw[c] / (1.0f + exp(-(g))))
#else
#define HC_GATE(n, c, r, g) (HC_GX(n, c, r) * rinv[(r) * HC + (c)] * w[n] / (1.0f + exp(-(g))))
#endif
#ifdef HC_CMB
  if (get_sub_group_local_id() == 0) {  // (the combined streams: this sub-group is their one reader and writer)
    HC_UNROLL
    for (int c = 0; c < HC_SHC; ++c) res[(size_t)r0 * HC * E + c * E + i] = gx[c][0];
  }
#endif
#ifdef HC_UPN
  // -DHC_UPN=HC (2026-12-07): every stream's dot first, then the reductions and gates in the same order: the loads of
  // all HC rows in flight at once instead of one row per reduction (the same sums: bit for bit)
  float acc_c[HC_UPN][HC_RT];
#pragma unroll
  for (int c = 0; c < HC_UPN; ++c) {
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) acc_c[c][r] = 0.0f;
    for (int sb = 0; sb < HC_DSB(nsb); ++sb)
#pragma unroll
      for (int r = 0; r < HC_RT; ++r) acc_c[c][r] += HC_UP_DOT(c * E + i, sb, r);
  }
#pragma unroll
  for (int c = 0; c < HC_UPN; ++c) {
    const int n = c * E + i;
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) {
      const float g = sub_group_reduce_add(acc_c[c][r]);
      m[r] += HC_GATE(n, c, r, g);
    }
  }
#else
  HC_UNROLL1
  for (int c = 0; c < HC; ++c) {
    const int n = c * E + i;
    float acc[HC_RT];
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) acc[r] = 0.0f;
    HC_UNROLL1
    for (int sb = 0; sb < HC_DSB(nsb); ++sb)
#pragma unroll
      for (int r = 0; r < HC_RT; ++r) acc[r] += HC_UP_DOT(n, sb, r);
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) {
      const float g = sub_group_reduce_add(acc[r]);
      m[r] += HC_GATE(n, c, r, g);
    }
  }
#endif
#undef HC_UP_DOT
#undef HC_GATE
#undef HC_GX
#undef HC_UNROLL1
#ifdef HC_GPRE
#undef HC_GPRE
#endif
  if (get_sub_group_local_id() == 0)
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) mixed[(size_t)r * E + i] = m[r] / (float)HC;
#ifdef HC_UPQ
  // (the work-group's 32 mixed values quantized as quant_rows' swiglu_quant (quant_store16, per 32) does them: the
  //  same amax, the same 127 / amax, the same rounding, sums and layout, so the same int8 rows bit for bit, and with
  //  -DQ2_AQ (the two-pass models' precise mode) its residual rows too; rows 1 to M - 1 written as zeros, as it
  //  writes the rows past the token. The host: one row, E a multiple of 32, no H8F)
  __local float qv[32];
  if (get_sub_group_local_id() == 0) qv[get_sub_group_id()] = m[0] / (float)HC;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_sub_group_id() == 0) {
    const int j = get_sub_group_local_id() & 1, i0 = get_group_id(0) * 32;
    float v[16], res[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) v[k] = qv[16 * j + k];
    hc_q16(v, res, j, i0, M, aq, asc, absum);
    hc_q0(i0, M, E, aq, asc, absum);
#ifdef Q2_AQ
    float r2[16];
    hc_q16(res, r2, j, i0, M, aq + Q2_AQ, asc + Q2_SC, absum + Q2_AB);
    hc_q0(i0, M, E, aq + Q2_AQ, asc + Q2_SC, absum + Q2_AB);
#endif
  }
#endif
#endif
#undef HC_LS
#undef HC_SGS
}
