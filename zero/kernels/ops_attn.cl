// Part of the non-GEMM kernels (zero/kernels/ops*.cl, KernelParts in zero/clrt.h): built after the parts before
// it, whose definitions it uses. Qwen3.5 / 3.6 / 3.8 attention in int8: prep (RoPE, int8 q / K / V), the prompt kernels (attn_fa, attn_q8,
// attn_ps) and the decode / verification ones (attn_split, attn_decode, attn_dsplit, attn_combine), MTP helpers.

#ifdef V4R
// ARC_KV_V4R (opt-in; the engine builds attn_prep, the V readers and the gate with -DV4R, zero/engine_setup.h
// kv_v4r): V is rotated per head before it is stored in 4 bits (tile.h.cl V4R_UNPACK), R = H D / 16 over the 256
// dims (D a fixed +-1 per dim, H the unnormalized Walsh-Hadamard matrix, orthonormal after the / 16). The rotation
// spreads a row's few large dims over all of them, so one scale a row loses less in 4 bits. P . V then runs on rotated
// values, linear in V, so the output o = R (P . V); attn_gate_quant / attn_gate_h8r apply R^-1 = D H / 16 once per
// head before the gate. Both work on 16 values per lane, lane holding dims 16 lane + i: the 4 bits of i in
// registers, the 4 bits of the lane by shuffles (rot.cl's scheme, its own copy here since rot.cl is built only for H8).
// Qwen's int8 attention only: one scale a row (SB 1) and 256-dim heads (checked again after HD's default below).
#if SB != 1
#error "V4R: one scale block a row (SB 1) only"
#endif

// the fixed signs: bit i of v4r_dneg[lane] set = dim 16 lane + i takes -1 (the top bit of an integer hash of the dim,
// x = d * 0x9E3779B1, x ^= x >> 15, x *= 0x85EBCA77; 112 of the 256 dims). A table, one load a lane, rather than the
// hash per value: the hash's 16 products a lane in attn_prep spilled on the 8-lane kinds (ocloc 26.40, mtl-h)
__constant ushort v4r_dneg[16] = {0xA324, 0xFE9B, 0xD91A, 0x004E, 0xC090, 0x20F2, 0x7F83, 0x1528,
                                  0x385F, 0x3620, 0xAB93, 0xCF38, 0x9544, 0x6208, 0x6255, 0x8DE8};
// value i of a lane whose mask is neg (v4r_dneg[lane]) with its dim's sign; i a constant after unrolling
inline float v4r_sign(float v, uint neg, int i) { return as_float(as_uint(v) ^ ((neg << (31 - i)) & 0x80000000u)); }
// the unnormalized Walsh-Hadamard transform of a head's 256 values over the sub-group (H symmetric: also its inverse
// up to the factor 256). Two loops of constant bounds each, so v[] stays in registers
inline void v4r_wht(float* v) {
#pragma unroll
  for (uint h = 1; h < 16; h <<= 1)
#pragma unroll
    for (uint j = 0; j < 16; ++j)
      if ((j & h) == 0) {
        const float a = v[j], c = v[j + h];
        v[j] = a + c;
        v[j + h] = a - c;
      }
  const uint l = get_sub_group_local_id();
#pragma unroll
  for (uint h = 1; h < 16; h <<= 1)
#pragma unroll
    for (uint j = 0; j < 16; ++j) {
      const float o = intel_sub_group_shuffle_xor(v[j], h);
      v[j] = (l & h) ? (o - v[j]) : (v[j] + o);  // (the lane without bit h keeps a + b, the one with it a - b)
    }
}
#endif

#if defined(V4W) && defined(V4R)
// -DV4W=B (ARC_KV_V4R_WIN, engine_setup.h kv_v4w): the recent keys' V also as int8, in a ring of B 16-key blocks a kv
// head (the window buffer vwin, a kernel's last argument). A kv head's chunk: B blocks of int8 V in the int8 cache's
// block layout ([dim 256][key 16] bytes, rotated as the 4-bit copy), their scales [block][key] (a row's largest |v| /
// 127), then a tag a block: the cache block it holds + 1 (0: none; buffers start zeroed). attn_prep writes it for the
// last B blocks of what it writes, a block it begins (the block's keys before it are then in the window too) or one
// the window already holds; a reader takes a block's int8 copy where its tag matches, else the 4-bit block as before
#if V4W % 4 != 0
#error "V4W: whole 64-key steps (a chunk's tags aligned)"
#endif
#if defined(SB) && SB != 1
#error "V4W: one scale a row (SB 1, the Qwen models' V4R)"
#endif
#define V4W_ARG , __global uchar* vwin
#define V4W_CH ((size_t)V4W * (256 * 16 + 68))
#define V4W_DATA(g_) (vwin + (size_t)(g_) * V4W_CH)
#define V4W_SC(g_) ((__global float*)(vwin + (size_t)(g_) * V4W_CH + V4W * 4096))
#define V4W_TAG(g_) ((__global int*)(vwin + (size_t)(g_) * V4W_CH + V4W * (4096 + 64)))
#define V4W_ON 1
#else
#define V4W_ARG
#endif

// RoPE angles for attn_prep -DROPE_TAB (the engine's ARC_ROPE_TAB): a pass's rows pos0 .. pos0 + M - 1, once for all
// its layers. rt[m] = the n_half cosines, then the n_half sines of theta = pos * theta_scale^i, the expressions
// attn_prep computes without the table, so its results are bit for bit the same. Not Gemma's rope_table
// (ops_attn_g.cl): that one computes base^(-2i/hd), as attn_prep_g does, which rounds differently, and stores each
// cosine next to its sine. grid (n_half, M)
__kernel void rope_table_q(__global float* rt, int n_half, int pos0, float theta_scale) {
  const int fi = get_global_id(0), m = get_global_id(1);
  const float theta = (float)(pos0 + m) * pow(theta_scale, (float)fi);
  __global float* row = rt + (size_t)m * 2 * n_half;
  row[fi] = cos(theta);
  row[n_half + fi] = sin(theta);
}

// Full-attention prep: per-head RMSNorm of q and k, NeoX RoPE on the first n_rot dims, q scaled by kq_scale.
// qkv row: [q|gate interleaved per head (nh*512) | k (nkv*256) | v (nkv*256)], row stride ldq.
// Writes q to qout [M][nh][256] and k, v (f16) to the cache [nkv][ctx][256] at pos0 + m. Also writes int8 copies of
// q (qi [M][nh][256], scale qsc [M][nh]) and k (kq [nkv][ctx][256], scale ksc [nkv][ctx]) for attn_q8.
// One sub-group per (head slot, token): slots [0, nh) are q heads, [nh, nh+nkv) k/v heads.
// -DROPE_TAB: the angles from rope_table_q, its buffer in rpos's place (text rows only: no use_rpos)
// The sized forms (the attention plan's AttnPrep::Sized, zero/gemm/attn_plan.h, 2026-12-19; Muse Glimmer):
// -DPREP_HD=n: heads of n dims, a multiple of 64 (n / 16 values a lane; 256 when not given), the row q | gate
// interleaved per head (nh * 2n) then k and v (nkv * n each); q to qout [M][nh][n], the caches' rows n wide.
// -DROPE_NORM: RoPE on consecutive pairs (2i, 2i + 1), both in a lane, pair i at theta = (pos + rope_shift) *
// theta_scale^i over the first n_rot dims (LLAMA_ROPE_TYPE_NORM); n_rot 0: none, a layer without RoPE. The text
// rows' positions only (no use_rpos); NeoX's halves are for 256-dim heads.
// -DPREP_RING: K / V at slot pos % ctx, a ring of ctx positions (a layer with a window)
// -DGATE_SEP: the output gate is a matrix of its own (Muse Glimmer: its quant type differs from q's in the files), so
// the row is q (nh * n) | k | v, the gate after them, read by attn_gate_quant -DGATE_SEP
#ifndef PREP_HD
#define PREP_HD 256
#endif
#define PREP_VPL (PREP_HD / 16)
// -DPREP_PLAIN: no norms on q and k (their weights unread) and no gate in the row, q (nh * n) | k | v (NemoChonk,
// Hparams::attn_plain; attn_gate_quant -DNO_GATE then only quantizes)
#if defined(GATE_SEP) || defined(PREP_PLAIN)
#define PREP_QS PREP_HD
#else
#define PREP_QS (2 * PREP_HD)  // (q's stride a head: q | gate interleaved)
#endif
// (guards for forms not built or checked yet, not limits of the design: NeoX at other head sizes, Qwen3 dense's 128
//  when it moves onto this prep, is its partner lane and a test_fa case away)
#if PREP_HD % 64 != 0
#error "attn_prep: PREP_HD is a multiple of 64"
#endif
#if PREP_HD != 256 && !defined(ROPE_NORM)
#error "attn_prep: NeoX RoPE at heads of other than 256 dims is not built yet (only a guard: -DROPE_NORM is)"
#endif
#if PREP_HD != 256 && defined(V4R)
#error "attn_prep: V4R is for 256-dim heads"
#endif
#if defined(ROPE_NORM) && defined(ROPE_TAB)
#error "attn_prep: -DROPE_NORM computes its angles itself"
#endif
#if defined(PREP_RING) && defined(V4R)
#error "attn_prep: V4R's window copy follows the position, not a ring"
#endif
#ifdef ROPE_TAB
#define PREP_RPOS __global const float* rt
#else
#define PREP_RPOS __global const int* rpos
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_prep(__global const float* qkv, int ldq, int nh, int nkv, __global const float* qn,
                        __global const float* kn, int M_valid, int pos0, float eps, float theta_scale, int n_rot,
                        float kq_scale, __global float* qout, __global half* kc, __global half* vc, int ctx,
                        __global char* qi, __global float* qsc, __global uint* kq, __global float* ksc,
                        __global uchar* vq, __global float* vsc, int f32_attn, int rope_shift,
                        PREP_RPOS, int use_rpos, int4 sect V4W_ARG) {
  const int m = get_global_id(1), hs = get_global_id(0) / SG, lane = get_sub_group_local_id();
  if (m >= M_valid) return;
  const bool isq = hs < nh;
  __global const float* row = qkv + (size_t)m * ldq;
  __global const float* src = isq ? row + hs * PREP_QS : row + nh * PREP_QS + (hs - nh) * PREP_HD;
  __global const float* nw = isq ? qn : kn;
  float v[PREP_VPL];
#ifdef PREP_PLAIN
#pragma unroll
  for (int i = 0; i < PREP_VPL; ++i) v[i] = src[PREP_VPL * lane + i];
#else
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < PREP_VPL; ++i) {
    v[i] = src[PREP_VPL * lane + i];
    ss += v[i] * v[i];
  }
  ss = sub_group_reduce_add(ss);
  const float r = rsqrt(ss / (float)PREP_HD + eps);
#pragma unroll
  for (int i = 0; i < PREP_VPL; ++i) v[i] *= r * nw[PREP_VPL * lane + i];
#endif

#ifdef ROPE_NORM
  // (pair i = (PREP_VPL * lane + j) / 2: dims 2i and 2i + 1, both in this lane)
  const int pos = pos0 + m, rp_text = pos + rope_shift;
#pragma unroll
  for (int j = 0; j < PREP_VPL; j += 2) {
    const int e = PREP_VPL * lane + j;
    if (e < n_rot) {
      const float theta = (float)rp_text * pow(theta_scale, (float)(e / 2));
      const float c = cos(theta), sn = sin(theta), a = v[j], b = v[j + 1];
      v[j] = a * c - b * sn;
      v[j + 1] = a * sn + b * c;
    }
  }
#else
  // RoPE (n_rot = 64): pairs (e, e + n_rot/2) live in lanes l and l ^ 2 for l < 4. The rotary position is the cache
  // position plus rope_shift (text after images, whose tokens advance the rotary position by max(grid w, h) only);
  // with use_rpos the rows carry their own (t, h, w) positions (image tokens, Qwen3-VL interleaved M-RoPE: pair fi
  // takes h when fi % 3 == 1 and fi < 3 * sect.y, w when fi % 3 == 2 and fi < 3 * sect.z, else t)
  const int pos = pos0 + m, half_rot = n_rot / 2, rp_text = pos + rope_shift;
#ifdef ROPE_TAB
  // (this lane's 16 pairs, neighbours in the table's row, read 4 at a time below: all 16 at once spilled on the 8-lane
  //  kinds and Meteor Lake, ocloc 26.40)
  __global const float* tr = rt + (size_t)m * n_rot + 16 * lane % half_rot;
  float ct[4], st[4];
#endif
  // (each partner value shuffled in its own step, by every lane, rather than all 16 first: one live copy instead of
  //  16. v[i] changes only in step i, after its shuffle, so the values are the same. With pv[16] the kernel spilled
  //  224 bytes a thread with -DSB=1 on the Core Ultra 5 125H (driver 32.0.101.9175) and 544 on an A750, as the
  //  drivers report it)
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float pvi = intel_sub_group_shuffle_xor(v[i], 2);
    if (16 * lane < n_rot) {
      const int e = 16 * lane + i;
#ifdef ROPE_TAB
      if (i % 4 == 0) vstore4(vload4(i / 4, tr), 0, ct), vstore4(vload4(i / 4, tr + half_rot), 0, st);
      const float c = ct[i % 4], sn = st[i % 4];
#else
      const int fi = e % half_rot;
      int rp = rp_text;
      if (use_rpos) {
        const int sector = fi % (sect.x + sect.y + sect.z + sect.w);
        const int comp = (sector % 3 == 1 && sector < 3 * sect.y) ? 1 : (sector % 3 == 2 && sector < 3 * sect.z) ? 2 : 0;
        rp = rpos[3 * m + comp];
      }
      const float theta = (float)rp * pow(theta_scale, (float)fi);
      const float c = cos(theta), sn = sin(theta);
#endif
      v[i] = e < half_rot ? v[i] * c - pvi * sn : v[i] * c + pvi * sn;
    }
  }
#endif  // ROPE_NORM
  if (isq)
#pragma unroll
    for (int i = 0; i < PREP_VPL; ++i) v[i] *= kq_scale;
  const int kvh = hs - nh;
  __global const float* vs = row + nh * PREP_QS + nkv * PREP_HD + kvh * PREP_HD + PREP_VPL * lane;
#ifdef PREP_RING
  const int slot = pos % ctx;  // (a ring of ctx positions)
#else
  const int slot = pos;
#endif
#ifdef KV8_RING
  // (f16 K/V ring of KV8_RING tokens for decode attention; f32 q rows for up to 16 decode rows, DFlash2's verification
  // (dec_rows_max); a chunk longer than the ring keeps its last KV8_RING tokens, whose positions then map to distinct
  // ring slots)
  if (isq) {
    if (M_valid <= 16)
#pragma unroll
      for (int i = 0; i < PREP_VPL; ++i) qout[((size_t)m * nh + hs) * PREP_HD + PREP_VPL * lane + i] = v[i];
  } else if (M_valid <= KV8_RING || m >= M_valid - KV8_RING) {
    const int rslot = pos % KV8_RING;
    __global half* kd = kc + ((size_t)kvh * KV8_RING + rslot) * PREP_HD + PREP_VPL * lane;
    __global half* vd = vc + ((size_t)kvh * KV8_RING + rslot) * PREP_HD + PREP_VPL * lane;
#pragma unroll
    for (int i = 0; i < PREP_VPL; ++i) { vstore_half(v[i], i, kd); vstore_half(vs[i], i, vd); }
  }
#endif
  if (f32_attn) {  // f32 q and f16 K/V rows for attn_fa
    if (isq) {
#pragma unroll
      for (int i = 0; i < PREP_VPL; ++i) qout[((size_t)m * nh + hs) * PREP_HD + PREP_VPL * lane + i] = v[i];
    } else {
      __global half* kd = kc + ((size_t)kvh * ctx + slot) * PREP_HD + PREP_VPL * lane;
      __global half* vd = vc + ((size_t)kvh * ctx + slot) * PREP_HD + PREP_VPL * lane;
#pragma unroll
      for (int i = 0; i < PREP_VPL; ++i) { vstore_half(v[i], i, kd); vstore_half(vs[i], i, vd); }
    }
    return;
  }
  // int8 copy of the row (absmax scale per 64-dim block = 4 lanes)
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < PREP_VPL; ++i) amax = fmax(amax, fabs(v[i]));
#pragma unroll
  for (int o = 1; o < 16 / SB; o <<= 1) amax = fmax(amax, intel_sub_group_shuffle_xor(amax, o));  // scale block
  float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  uint pk[PREP_VPL / 4] = {0};
#pragma unroll
  for (int i = 0; i < PREP_VPL; ++i) pk[i / 4] |= (uint)(convert_int_rte(v[i] * inv) & 0xFF) << (8 * (i % 4));
  if (isq) {
#if PREP_VPL == 16
    vstore4((uint4)(pk[0], pk[1], pk[2], pk[3]), 0, (__global uint*)(qi + ((size_t)m * nh + hs) * 256 + 16 * lane));
#else
    __global uint* qd = (__global uint*)(qi + ((size_t)m * nh + hs) * PREP_HD + PREP_VPL * lane);
#pragma unroll
    for (int c = 0; c < PREP_VPL / 4; ++c) qd[c] = pk[c];
#endif
    if (lane % (16 / SB) == 0) qsc[((size_t)m * nh + hs) * SB + lane / (16 / SB)] = amax / 127.0f;
    return;
  }
  // K and V of this position go to 16-key blocks: K as [word HD / 4][key 16] uints, V as [dim HD][key 16] bytes
  const size_t blk = (size_t)kvh * (ctx / 16) + slot / 16;
  const int kk = slot % 16;
#pragma unroll
  for (int c = 0; c < PREP_VPL / 4; ++c) kq[(blk * (PREP_HD / 4) + (PREP_VPL / 4) * lane + c) * 16 + kk] = pk[c];
#ifdef V4R
  // (-DV4R: V rotated, R = H D / 16, then 4 bits a value: q = round(v / s) in -7..7 with s = the row's largest |v| / 7,
  //  stored as n = q + 8 in the key's nibble of its dim's uint2 (tile.h.cl V4R_UNPACK). The tokens of a 16-key block
  //  share those words and are written by other sub-groups, maybe at the same time: each clears its nibble and sets it
  //  with atomics on the 32-bit word)
  float vv[16], vmax = 0.0f;
  {
    const uint neg = v4r_dneg[lane];
#pragma unroll
    for (int i = 0; i < 16; ++i) vv[i] = v4r_sign(vs[i], neg, i);
  }
  v4r_wht(vv);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    vv[i] *= 0.0625f;
    vmax = fmax(vmax, fabs(vv[i]));
  }
#pragma unroll
  for (int o = 1; o < 16; o <<= 1) vmax = fmax(vmax, intel_sub_group_shuffle_xor(vmax, o));
#ifdef V4W_ON
  {  // (the window's int8 copy of this row, V4W above: the same rotated values, 127 steps a side)
    const int cb = pos / 16, ws = cb % V4W;
    __global int* tag = V4W_TAG(kvh) + ws;
    // (a block before the last V4W of this launch is not written: a later block of the launch takes its place)
    if (cb > (pos0 + M_valid - 1) / 16 - V4W && (cb * 16 >= pos0 || *tag == cb + 1)) {
      const float inv127 = vmax > 0.0f ? 127.0f / vmax : 0.0f;
      __global uchar* wd = V4W_DATA(kvh) + (size_t)ws * 4096 + 256 * lane + kk;
#pragma unroll
      for (int i = 0; i < 16; ++i) wd[16 * i] = (uchar)convert_int_rte(vv[i] * inv127);
      if (lane == 0) {
        V4W_SC(kvh)[ws * 16 + kk] = vmax / 127.0f;
        if (cb * 16 >= pos0) *tag = cb + 1;  // (every key of a block begun here writes the same tag)
      }
    }
  }
#endif
  const float inv7 = vmax > 0.0f ? 7.0f / vmax : 0.0f;
  // (dim d's uint2 at word 2 (blk * 256 + d): key kk in byte kk % 8, word (kk % 8) / 4 of the two, its high nibble for
  //  kk >= 8)
  // (the 16 codes packed into two words first, so the float values are dead before the atomics; then one atomic pair a
  //  dim in a loop that is not unrolled. Unrolled, ocloc 26.40 spilled attn_prep on arl-h and dg2-g10, 2 scratch
  //  messages each)
  uint nlo = 0, nhi = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const uint n = (uint)(clamp(convert_int_rte(vv[i] * inv7), -7, 7) + 8);
    if (i < 8) nlo |= n << (4 * i);
    else nhi |= n << (4 * (i - 8));
  }
  volatile __global uint* vw = (volatile __global uint*)vq + (blk * 256 + 16 * lane) * 2 + ((kk & 7) >> 2);
  const uint vsh = 8 * (kk & 3) + 4 * (kk >> 3);
#pragma unroll 1
  for (int i = 0; i < 16; ++i) {
    const uint n = ((i < 8 ? nlo : nhi) >> (4 * (i & 7))) & 0xFu;
    atomic_and(vw + 2 * i, ~(0xFu << vsh));
    atomic_or(vw + 2 * i, n << vsh);
  }
  if (lane == 0) {  // (one scale block a row: the guard below keeps V4R to SB 1)
    ksc[blk * 16 + kk] = amax / 127.0f;
    vsc[blk * 16 + kk] = vmax / 7.0f;
  }
#else
  float vv[PREP_VPL], vmax = 0.0f;
#pragma unroll
  for (int i = 0; i < PREP_VPL; ++i) vv[i] = vs[i];
#pragma unroll
  for (int i = 0; i < PREP_VPL; ++i) vmax = fmax(vmax, fabs(vv[i]));
#pragma unroll
  for (int o = 1; o < 16 / SB; o <<= 1) vmax = fmax(vmax, intel_sub_group_shuffle_xor(vmax, o));
  inv = vmax > 0.0f ? 127.0f / vmax : 0.0f;
#pragma unroll
  for (int i = 0; i < PREP_VPL; ++i)
    vq[(blk * PREP_HD + PREP_VPL * lane + i) * 16 + kk] = (uchar)convert_int_rte(vv[i] * inv);
  if (lane % (16 / SB) == 0) {  // scales [block][scale block][key]
    ksc[(blk * SB + lane / (16 / SB)) * 16 + kk] = amax / 127.0f;
    vsc[(blk * SB + lane / (16 / SB)) * 16 + kk] = vmax / 127.0f;
  }
#endif  // V4R
}

// Flash-style causal attention. One sub-group per (group of GQ q heads sharing a kv head, token m).
// Keys go in blocks of 16: scores with lane = key (q broadcast from lanes), then P*V with lane = 16 head dims.
// Work-group = 16 consecutive tokens of one head group, so their K/V streams hit in L1.
// K/V rows beyond pos must be finite (the cache is zero-initialized); ctx must be a multiple of 16.
// GQ (q heads per sub-group) must divide nh/nkv. grid (16, nh/GQ, M).
// (-DFA_U1, a test form through ARC_ATTN_FA_DEFS: the score and P.V loops one step at a time instead of two, so one
//  key / value row of 16 floats per lane is live instead of two; the same fma chains in the same order. GQ 4 spills
//  2,592 B per thread under Linux on the A750, 140T and ARL-S (#117): with 32-byte registers its 64 output floats
//  per lane take half the file. The owners' spill scans and timings decide a default)
#ifndef GQ
#define GQ 4
#endif
// (-DFA_HP=2, 2026-12-10, the rebuild on spill's narrower form (zero/clrt.h narrow_form): the sub-group's GQ heads in
//  FA_HP passes of GQL = GQ / FA_HP, each pass reading the tiles' keys and values again; the grid, each head's sums
//  and their order unchanged, so bit for bit. cbetti's B580 (#123, Linux, compute runtime 26.05) spilled the Linux
//  B-series' GQ 8 QSA forms 3,392 / 4,288 bytes a thread at 256 even with FA_U1; the laptop driver's compiler for
//  bmg-g21 (32.0.101.9175) 192 / 207 scratch messages, GQ 4 0, ocloc 26.40 0 at GQ 8)
#ifdef FA_HP
#define GQL (GQ / FA_HP)
#else
#define FA_HP 1
#define GQL GQ
#endif
#ifdef FA_FGATE
// (-DFA_FGATE, the attention plan's fgate, feat/attn-dec3 1c, 2026-12-11: attn_gate_quant's work for one row's GQ heads
//  from the head group's sub-group that ends them (each sub-group without the split, the last split with FA_FCOMB):
//  the output read back in attn_gate_quant's layout (lane l: dims 16 l .. 16 l + 15), the gate from the q | gate
//  projection, quant_store16 on the head's superblock (K = nh * 256: superblock h is head h); the same arithmetic in
//  the same order, so the same int8 rows. The row of m == 0 also writes the zero rows from M_valid to M, as
//  attn_gate_quant does for the rows past the tokens. Not with V4R (its rotation) or the H8 output (the engine's choice))
#ifdef V4R
#error "FA_FGATE: not with V4R"
#endif
#if defined(FA_QSA_SPLIT) && !defined(FA_FCOMB)
#error "FA_FGATE: with FA_QSA_SPLIT only with FA_FCOMB"
#endif
inline void fa_gate_heads(__global const float* out, int m, int M_valid, int h0, int nh, __global const float* gqkv, int ldq,
                          int Kq, int Mq, __global char* aq, __global float* asc, __global ushort* absum, int act32) {
  const int lane = get_sub_group_local_id(), d = 16 * lane;
  sub_group_barrier(CLK_GLOBAL_MEM_FENCE);  // (the heads' rows written by every lane before any lane reads them back)
  for (int r = 0; r < GQ; ++r) {
    const int h = h0 + r, base = h * 256 + d;
    const float16 ga = vload16(0, gqkv + (size_t)m * ldq + h * 512 + 256 + d), aa = vload16(0, out + (size_t)m * Kq + base);
    const float gv[16] = {ga.s0, ga.s1, ga.s2, ga.s3, ga.s4, ga.s5, ga.s6, ga.s7, ga.s8, ga.s9, ga.sa, ga.sb, ga.sc, ga.sd, ga.se, ga.sf};
    const float av[16] = {aa.s0, aa.s1, aa.s2, aa.s3, aa.s4, aa.s5, aa.s6, aa.s7, aa.s8, aa.s9, aa.sa, aa.sb, aa.sc, aa.sd, aa.se, aa.sf};
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = av[i] / (1.0f + exp(-gv[i]));
    quant_store16(v, h, m, Mq, Kq, aq, asc, absum, act32);
    if (m == 0) {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
      for (int mm = M_valid; mm < Mq; ++mm) quant_store16(v, h, mm, Mq, Kq, aq, asc, absum, act32);
    }
  }
}
#endif
#define BC16(x, i) intel_sub_group_shuffle((x), (i))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_fa(__global const float* q, __global const half* kc, __global const half* vc, int ctx, int nh,
                      int nkv, int pos0, int M_valid, __global float* out
#ifdef FA_QSA
                      , __global const uint* qmask, int qmw, int qr
#endif
#ifdef FA_QSA_SPLIT
                      , int nsplits, __global float* parts
#endif
#ifdef FA_QLIST
                      , __global const int* tl, int tls
#endif
#ifdef FA_FCOMB
                      , __global volatile int* fcnt
#endif
#ifdef FA_FGATE
                      , __global const float* gqkv, int ldq, int Kq, int Mq, __global char* aq, __global float* asc,
                      __global ushort* absum, int act32
#endif
                      ) {
  const int lane = get_sub_group_local_id();
  const int hg = get_global_id(1);
#ifdef FA_QSA_SPLIT
  const int m = get_global_id(2) / nsplits, split = get_global_id(2) % nsplits;
#else
  const int m = get_global_id(2);
#endif
  if (m >= M_valid) return;
  const int pos = pos0 + m, g = (hg * GQ) / (nh / nkv);
#if FA_HP > 1
#pragma unroll 1
  for (int hp = 0; hp < FA_HP; ++hp) {  // (-DFA_HP=2: the sub-group's GQ heads in passes of GQL, above)
#else
  { const int hp = 0;
#endif
  __global const float* qp = q + ((size_t)m * nh + hg * GQ + hp * GQL) * 256;
  __global const half* kb = kc + (size_t)g * ctx * 256;
  __global const half* vb = vc + (size_t)g * ctx * 256;
  float16 o[GQL];
  float mx[GQL], lp[GQL];
#pragma unroll
  for (int r = 0; r < GQL; ++r) { o[r] = 0.0f; mx[r] = -INFINITY; lp[r] = 0.0f; }

  const int nblk = pos / 16 + 1;
#ifdef FA_QLIST
  // (-DFA_QLIST, with FA_QSA_SPLIT, 2026-12-09: the split takes equal shares of the row's list of seen tiles, qsa_select
  //  -DQSA_LIST, instead of equal shares of every tile, most of them unseen past QSA's 2,048 keys; each tile as before)
  __global const int* trow = tl + (size_t)m * tls;
  const int ntl = trow[0], chunk = (ntl + nsplits - 1) / nsplits;
  const int i0 = split * chunk, i1 = min(ntl, i0 + chunk);
  for (int ii = i0; ii < i1; ++ii) {
    const int b = trow[1 + ii];
#else
#ifdef FA_QSA_SPLIT
  const int chunk = (nblk + nsplits - 1) / nsplits;
  const int b0 = split * chunk, b1 = min(nblk, b0 + chunk);
#else
  const int b0 = 0, b1 = nblk;
#endif
  for (int b = b0; b < b1; ++b) {
#endif
    const int t0 = b * 16;
#ifdef FA_QSA
    const int key = t0 + lane;
    bool selected = key <= pos;
    if (qmw && key < (pos + 1) / qr * qr)
      selected = selected && ((qmask[(size_t)m * qmw + (key / qr) / 32] >> ((key / qr) & 31)) & 1u);
    if (!sub_group_any(selected)) continue;  // Do not read K/V for an entirely excluded tile.
#endif
    float s[GQL];
#pragma unroll
    for (int r = 0; r < GQL; ++r) s[r] = 0.0f;
    __global const half* krow = kb + (size_t)(t0 + lane) * 256;
#ifdef FA_U1
#pragma unroll 1
#else
#pragma unroll 2
#endif
    for (int c = 0; c < 16; ++c) {
      const float16 kv = vload_half16(0, krow + 16 * c);
#pragma unroll
      for (int r = 0; r < GQL; ++r) {
        const float qc = as_float(intel_sub_group_block_read((__global const uint*)(qp + r * 256 + 16 * c)));
        float a = s[r];
        a = fma(BC16(qc, 0), kv.s0, a);  a = fma(BC16(qc, 1), kv.s1, a);
        a = fma(BC16(qc, 2), kv.s2, a);  a = fma(BC16(qc, 3), kv.s3, a);
        a = fma(BC16(qc, 4), kv.s4, a);  a = fma(BC16(qc, 5), kv.s5, a);
        a = fma(BC16(qc, 6), kv.s6, a);  a = fma(BC16(qc, 7), kv.s7, a);
        a = fma(BC16(qc, 8), kv.s8, a);  a = fma(BC16(qc, 9), kv.s9, a);
        a = fma(BC16(qc, 10), kv.sa, a); a = fma(BC16(qc, 11), kv.sb, a);
        a = fma(BC16(qc, 12), kv.sc, a); a = fma(BC16(qc, 13), kv.sd, a);
        a = fma(BC16(qc, 14), kv.se, a); a = fma(BC16(qc, 15), kv.sf, a);
        s[r] = a;
      }
    }
    bool valid = t0 + lane <= pos;
#ifdef FA_QSA
    valid = selected;
#endif
#pragma unroll
    for (int r = 0; r < GQL; ++r) {
      const float sv = valid ? s[r] : -INFINITY;
      const float mn = fmax(mx[r], sub_group_reduce_max(sv));
#ifdef FA_QSA
      // A selected-block mask may exclude an entire leading tile. Keep its empty accumulator finite.
      const float corr = isfinite(mn) ? exp(mx[r] - mn) : 1.0f;
#else
      const float corr = exp(mx[r] - mn);
#endif
      const float p = valid ? exp(sv - mn) : 0.0f;
      lp[r] = lp[r] * corr + p;
      o[r] *= corr;
      mx[r] = mn;
      s[r] = p;
    }
#ifdef FA_U1
#pragma unroll 1
#else
#pragma unroll 2
#endif
    for (int j = 0; j < 16; ++j) {
#ifdef FA_VB
      // (-DFA_VB: the value row as two sub-group block reads, one load at one address each, where vload_half16 at
      //  16 * lane is a gather with an address a lane; element i of a lane is dim 16 * i + lane (not 16 * lane + i),
      //  each dim's sum as before: bit for bit. Not with FA_QSA_SPLIT, whose parts keep the 16 * lane layout)
      __global const ushort* vr = (__global const ushort*)(vb + (size_t)(t0 + j) * 256);
      const float16 vv = (float16)(convert_float8(as_half8(intel_sub_group_block_read_us8(vr))),
                                   convert_float8(as_half8(intel_sub_group_block_read_us8(vr + 128))));
#else
      const float16 vv = vload_half16(0, vb + (size_t)(t0 + j) * 256 + 16 * lane);
#endif
#pragma unroll
      for (int r = 0; r < GQL; ++r) o[r] = fma((float16)sub_group_broadcast(s[r], j), vv, o[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < GQL; ++r) {
    const float L = sub_group_reduce_add(lp[r]);
#ifdef FA_QSA_SPLIT
#ifdef FA_VB
#error "FA_VB: not with FA_QSA_SPLIT"
#endif
    const size_t at = (((size_t)m * nh + hg * GQ + hp * GQL + r) * nsplits + split) * 258;
    vstore16(o[r], 0, parts + at + 16 * lane);
    if (lane == 0) { parts[at + 256] = mx[r]; parts[at + 257] = L; }
#else
    // (a row that saw no key, QSA: 0, not 0 / 0; audit 2026-11-18)
#ifdef FA_VB
    const float16 ov = L > 0.0f ? o[r] / L : (float16)(0.0f);
    __global uint* orow = (__global uint*)(out + ((size_t)m * nh + hg * GQ + hp * GQL + r) * 256);
    intel_sub_group_block_write8(orow, as_uint8(ov.lo));
    intel_sub_group_block_write8(orow + 128, as_uint8(ov.hi));
#else
    vstore16(L > 0.0f ? o[r] / L : (float16)(0.0f), 0, out + ((size_t)m * nh + hg * GQ + hp * GQL + r) * 256 + 16 * lane);
#endif
#endif
  }
  }  // (FA_HP: the next pass's heads)
#ifdef FA_FCOMB
  // (-DFA_FCOMB, the attention plan's fcomb, feat/attn-dec3 1b, 2026-12-11: qsa_fa_combine's work done here by the
  //  last of the row's nsplits sub-groups of this head group to finish, in place of a second launch. Each sub-group
  //  writes its parts, then a device-scope release and one count; the one that reads nsplits - 1 takes an acquire and
  //  combines the GQ heads from the parts as qsa_fa_combine does (the maximum over the non-empty splits, then the
  //  numerator and denominator over the splits in order, then one division a dim: the same sums in the same order),
  //  and sets the count back to 0 for the next launch. No sub-group waits on another. The counts start at 0 when the
  //  engine makes them (zero/engine_qwen.h).
  //  On the memory model: only lane 0 counts, so its release covers the other lanes' writes of the parts only
  //  through the sub_group_barrier with CLK_GLOBAL_MEM_FENCE after every lane's own release fence; and the other
  //  lanes of the last sub-group read the parts after an acquire that is tied to lane 0's atomic only through
  //  sub_group_broadcast. OpenCL's model does not state either link for sub-groups; on Intel's GPUs a sub-group runs
  //  as one hardware thread (its lanes are SIMD channels, its fences and atomics issued once for all of them), so
  //  both hold in practice, and the bit checks agree. Elsewhere this pattern would need a count per lane.
#ifndef FA_QSA_SPLIT
#error "FA_FCOMB: only with FA_QSA_SPLIT"
#endif
  {
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
    sub_group_barrier(CLK_GLOBAL_MEM_FENCE);  // (the parts of every lane written before lane 0 counts)
    __global volatile int* cnt = fcnt + (size_t)m * (nh / GQ) + hg;
    int last = 0;
    if (lane == 0) last = atomic_inc(cnt) == nsplits - 1;
    if (!sub_group_broadcast(last, 0)) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
    __global volatile const float* pv = (__global volatile const float*)parts;
    for (int r = 0; r < GQ; ++r) {
      const size_t base = ((size_t)m * nh + hg * GQ + r) * nsplits * 258;
      float maximum = -INFINITY;
      for (int s = 0; s < nsplits; ++s)
        if (pv[base + (size_t)s * 258 + 257] > 0.0f) maximum = fmax(maximum, pv[base + (size_t)s * 258 + 256]);
      float numerator[16], denominator = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) numerator[i] = 0.0f;
      for (int s = 0; s < nsplits; ++s) {
        const size_t at = base + (size_t)s * 258;
        const float L = pv[at + 257];
        if (L <= 0.0f) continue;
        const float scale = exp(pv[at + 256] - maximum);
#pragma unroll
        for (int i = 0; i < 16; ++i) numerator[i] += pv[at + 16 * lane + i] * scale;
        denominator += L * scale;
      }
      __global float* orow = out + ((size_t)m * nh + hg * GQ + r) * 256 + 16 * lane;
#pragma unroll
      for (int i = 0; i < 16; ++i) orow[i] = denominator > 0.0f ? numerator[i] / denominator : 0.0f;  // (no key: 0)
    }
    if (lane == 0) *cnt = 0;
#ifdef FA_FGATE
    fa_gate_heads(out, m, M_valid, hg * GQ, nh, gqkv, ldq, Kq, Mq, aq, asc, absum, act32);
#endif
  }
#endif
#if defined(FA_FGATE) && !defined(FA_QSA_SPLIT)
  fa_gate_heads(out, m, M_valid, hg * GQ, nh, gqkv, ldq, Kq, Mq, aq, asc, absum, act32);
#endif
}

#ifdef FA_QSA_SPLIT
// Stable merge of the unnormalized numerators and denominators from disjoint key ranges.
// -DFA_COMB_LDS (the attention plan's qsl, step 2 of the decode attention, 2026-12-09): each split's max, sum and
// scale read and computed once, by the work-item s % 256, into local memory, instead of by each of the 256 work-items
// in both loops (a B60 at 32K with step 1's splits: 17 -> 62 ms / 64 tokens). The same sums in the same order: the
// maximum is order-free, then the numerator and denominator over the splits in order, empty splits left out.
// Work-group (256, 1, 1), at most 512 splits (the host's cap).
__kernel void qsa_fa_combine(__global const float* parts, int nh, int nsplits, __global float* out) {
  const int d = get_global_id(0), h = get_global_id(1), m = get_global_id(2);
  const size_t base = ((size_t)m * nh + h) * nsplits * 258;
#ifdef FA_COMB_LDS
  __local float sl[512], ss[512];
  float mx = -INFINITY;
  for (int s = d; s < nsplits; s += 256) {
    const float L = parts[base + (size_t)s * 258 + 257];
    sl[s] = L;
    if (L > 0.0f) mx = fmax(mx, parts[base + (size_t)s * 258 + 256]);
  }
  const float maximum = work_group_reduce_max(mx);
  for (int s = d; s < nsplits; s += 256)
    ss[s] = sl[s] > 0.0f ? exp(parts[base + (size_t)s * 258 + 256] - maximum) : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  float numerator = 0.0f, denominator = 0.0f;
  for (int s = 0; s < nsplits; ++s) {
    const float L = sl[s];
    if (L <= 0.0f) continue;
    const float scale = ss[s];
    numerator += parts[base + (size_t)s * 258 + d] * scale;
    denominator += L * scale;
  }
  out[((size_t)m * nh + h) * 256 + d] = denominator > 0.0f ? numerator / denominator : 0.0f;  // (no key: 0)
#else
  float maximum = -INFINITY;
  for (int s = 0; s < nsplits; ++s)
    if (parts[base + (size_t)s * 258 + 257] > 0.0f) maximum = fmax(maximum, parts[base + (size_t)s * 258 + 256]);
  float numerator = 0.0f, denominator = 0.0f;
  for (int s = 0; s < nsplits; ++s) {
    const size_t at = base + (size_t)s * 258;
    const float L = parts[at + 257];
    if (L <= 0.0f) continue;
    const float scale = exp(parts[at + 256] - maximum);
    numerator += parts[at + d] * scale;
    denominator += L * scale;
  }
  out[((size_t)m * nh + h) * 256 + d] = denominator > 0.0f ? numerator / denominator : 0.0f;  // (no key: 0)
#endif
}
#endif

// y = attn_out * sigmoid(gate), gate from the q|gate interleaved projection; quantized (K = nh*256).
// GATE_ATT: a sub-group's 16 attention values a lane (one head; lane = dims d + i, d = 16 lane) from the float16 aa.
// With -DV4R the output is rotated as V was stored (attn_prep): R^-1 = D H / 16 brings it back, once a head and row,
// before the gate (every route's o_ ends here: attn_q8 / ps / fx, the decode kernels through attn_combine, QSA)
#ifdef V4R
#define GATE_ATT(av, aa, d)                                                             \
  float av[16] = {aa.s0, aa.s1, aa.s2, aa.s3, aa.s4, aa.s5, aa.s6, aa.s7, aa.s8, aa.s9, aa.sa, aa.sb, aa.sc, aa.sd, aa.se, aa.sf}; \
  v4r_wht(av);                                                                          \
  const uint neg_ = v4r_dneg[(d) / 16];                                                 \
  _Pragma("unroll") for (int i_ = 0; i_ < 16; ++i_) av[i_] = v4r_sign(av[i_] * 0.0625f, neg_, i_);
#else
#define GATE_ATT(av, aa, d)                                                             \
  const float av[16] = {aa.s0, aa.s1, aa.s2, aa.s3, aa.s4, aa.s5, aa.s6, aa.s7, aa.s8, aa.s9, aa.sa, aa.sb, aa.sc, aa.sd, aa.se, aa.sf};
#endif
// -DGATE_HD=n: heads of n dims (the attention plan's sized prep, Muse Glimmer's 128; 256 when not given): head h's
// gate at h * 2n + n in its q | gate row; a superblock of 256 may then span several heads. -DGATE_SEP: the gate a
// matrix of its own, qkv pointing at its first column (row stride ldq): head h's gate at h * n
#ifndef GATE_HD
#define GATE_HD 256
#endif
#ifdef GATE_SEP
#define GATE_ROW(p_, h_, d_) ((p_) + (h_) * GATE_HD + (d_))
#else
#define GATE_ROW(p_, h_, d_) ((p_) + (h_) * (2 * GATE_HD) + GATE_HD + (d_))  // (added to the pointer term by term)
#endif
#if defined(V4R) && GATE_HD != 256
#error "V4R: 256-dim heads only"
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_gate_quant(__global const float* att, __global const float* qkv, int ldq, int K, int M,
                              int M_valid, __global char* aq, __global float* asc, __global ushort* absum, int act32) {
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  const int lane = get_sub_group_local_id();
  // (superblocks over every sub-group of the grid: grid (256, M) is one work-group per row as before; a 1-8 token
  //  pass may launch several along dim 0 (zero/engine.h wide_rows), the same arithmetic per superblock)
  for (int s = get_group_id(0) * get_num_sub_groups() + get_sub_group_id(); s < K / 256;
       s += get_num_groups(0) * get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane, h = base / GATE_HD, d = base % GATE_HD;
    float v[16];
#ifdef NO_GATE  // (Hparams::attn_plain: the attention's rows as they are)
    if (valid) {
      const float16 aa = vload16(0, att + (size_t)m * K + base);
      GATE_ATT(av, aa, d)
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = av[i];
    } else
#else
    if (valid) {  // (the row flag tested once, vector loads; the same arithmetic)
      const float16 ga = vload16(0, GATE_ROW(qkv + (size_t)m * ldq, h, d)),
                    aa = vload16(0, att + (size_t)m * K + base);
      const float gv[16] = {ga.s0, ga.s1, ga.s2, ga.s3, ga.s4, ga.s5, ga.s6, ga.s7, ga.s8, ga.s9, ga.sa, ga.sb, ga.sc, ga.sd, ga.se, ga.sf};
      GATE_ATT(av, aa, d)
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = av[i] / (1.0f + exp(-gv[i]));
    } else
#endif
    {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
  }
}
#ifdef H8NORM
// ---- attn_gate_quant and h8.cl's h8r_act in one kernel (ARC_H8_OUT=1), as ops.cl gated_norm_h8r: the values and
// int8 rows unchanged, the row rotated in local memory (h8n_rotate). grid (256, M), local (256, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_gate_h8r(__global const float* att, __global const float* qkv, int ldq, int K, int M, int M_valid,
                            __global char* aq, __global float* asc, __global ushort* absum, int act32,
                            __global uint* restrict aqh, __global float* restrict asch) {
  __local float rowv[H8N_K];
  __local float red[16];
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  const int lane = get_sub_group_local_id();
  for (int s = get_sub_group_id(); s < K / 256; s += get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane, h = base / 256, d = base % 256;
    float v[16];
    if (valid) {  // (attn_gate_quant's arithmetic, unchanged)
      const float16 ga = vload16(0, qkv + (size_t)m * ldq + h * 512 + 256 + d), aa = vload16(0, att + (size_t)m * K + base);
      const float gv[16] = {ga.s0, ga.s1, ga.s2, ga.s3, ga.s4, ga.s5, ga.s6, ga.s7, ga.s8, ga.s9, ga.sa, ga.sb, ga.sc, ga.sd, ga.se, ga.sf};
      GATE_ATT(av, aa, d)
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = av[i] / (1.0f + exp(-gv[i]));
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
#pragma unroll
    for (int i = 0; i < 16; ++i) rowv[base + i] = v[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  h8n_rotate(rowv, red, K, m, aqh, asch);
}
#endif  // H8NORM

// Causal attention, int8 throughout. Scores S = (q8 . k8) * qscale * kscale via DP4a, f32 online softmax, and
// P*V via DP4a as well: per 16-key tile, P * vscale (per key) is quantized to 8 bits with one scale per q row and
// dotted with the int8 V bytes (SageAttention-style block quantization of P). K and V live in 16-key blocks
// (K: [HD/4 words][16 keys] uints, V: [HD dims][16 keys] bytes; written by attn_prep*), so a tile is two
// contiguous copies of 4*HD uints into SLM shared by the whole work-group.
// HD = head dim (256 or 512). Optional sliding window `win` (a query at p sees keys p-win+1..p; 0 = unlimited)
// and cache capacity `cap` (positions; key position k lives in slot k % cap, so cap < context = ring buffer).
// Work-group = TPW consecutive tokens x NSP sub-groups; each sub-group handles HS of the HPG q heads that share
// the kv head, over all HD dims (lane l owns dims 16*i + l). grid (ceil(M/TPW) * 16*NSP*TPW, nkv),
// local (16*NSP*TPW, 1). Cache entries never written must be finite (zero-initialized).
#ifndef HPG
#define HPG 4
#endif
#ifndef HS
#define HS (HPG / 2)
#endif
#define NSP (HPG / HS)
#ifndef TPW
#define TPW 8
#endif
#ifndef HD
#define HD 256
#endif
// K/V tiles in SLM: a single buffer (two barriers per tile) leaves room for twice the work-groups per Xe-core of a
// double buffer (one barrier per tile, -DDOUBLE_BUF): HD=512 decode 1.5x faster, prefill the same or faster.
#ifdef DOUBLE_BUF
#define TILE_BUFS 2
#else
#define TILE_BUFS 1
#endif
#define KW (HD / 4)      // int8x4 words per key row
#define KC (HD / 64)     // q words per lane
#define DPL (HD / 16)    // output dims per lane
#define BLK_U (4 * HD)   // uints per 16-key block of K (and of V)
#ifdef V4R
#if HD != 256
#error "V4R: 256-dim heads only"
#endif
// (-DV4R: V's block in the cache is BLK_U / 2 packed words (8 bytes a dim, tile.h.cl V4R_UNPACK). The SLM tiles keep
//  the int8 layout: a work-item fetches V4R_NLV(lsz) packed words of a block, packed word p = dim p / 2's word p % 2
//  (x or y), and puts its two unpacked words at their int8 places, words p % 2 and p % 2 + 2 of dim p / 2's uint4, so
//  everything that reads the tile (PV_TILE, attn_x.cl's PV_TILE_X, attn_ps) is unchanged)
#define V4R_VW (BLK_U / 2)
#define V4R_NLV(lsz_) ((V4R_VW + (lsz_) - 1) / (lsz_))
#define V4R_VIN(lsz_, p_) (V4R_VW % (lsz_) == 0 || (p_) < V4R_VW)  // (a work-group past half a block: the rest idle)
// V words j < V4R_NLV(lsz) of this work-item from vg_ (its block's first word + lid) into rk_[k0_ + j]
#define V4R_FETCH(rk_, k0_, vg_, lsz_)                                                  \
  _Pragma("unroll") for (int j_ = 0; j_ < V4R_NLV(lsz_); ++j_)                          \
    (rk_)[(k0_) + j_] = V4R_VIN(lsz_, lid + j_ * (lsz_)) ? (vg_)[j_ * (lsz_)] : 0u;
// and from rk_ into the tile tb_'s V half, unpacked
#define V4R_PUT(tb_, rk_, k0_, lsz_)                                                    \
  _Pragma("unroll") for (int j_ = 0; j_ < V4R_NLV(lsz_); ++j_) {                        \
    const int p_ = lid + j_ * (lsz_);                                                   \
    if (V4R_VIN(lsz_, p_)) {                                                            \
      const uint w_ = (rk_)[(k0_) + j_];                                                \
      (tb_)[BLK_U + 4 * (p_ >> 1) + (p_ & 1)] = V4R_L(w_);                              \
      (tb_)[BLK_U + 4 * (p_ >> 1) + (p_ & 1) + 2] = V4R_H(w_);                          \
    }                                                                                   \
  }
#endif
// (a V block's dim from global memory as the int8 uint4: attn_decode's PV_TILE redefines it for -DV4R's packed one)
#define PV_LOAD(vt, ix) (vt)[ix]

// (P's packing, its quantization, the online softmax's step and exp2: the shared tile functions, kernels/gemm/tile.h.cl,
//  the ops part in front of this one)
// Scales: q [row][head][SB], K and V [cache block][SB][16 keys], SB scale blocks per row (-DSB): 1 = one per row
// (Qwen), KC = one per 64-dim block (Gemma 4, whose V rows have a few large dims that a per-row scale would let
// swamp the rest). The GEMM-like loops always go over the KC 64-dim chunks of a row.
// Scores of a 16-key tile for HS q heads (lane = key): int8 DP4a sums scaled by q and K scales -> sacc.
// KW_EXPR reads K word w of chunk c for this lane's key; sob = scale index of (tile, block 0, this lane).
#if SB == 1 && HS >= 4
#define QK_TILE(KW_EXPR, sob)                                                           \
  {                                                                                     \
    int acc[HS];                                                                        \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) acc[r] = 0;                          \
    _Pragma("unroll") for (int c = 0; c < KC; ++c)                                      \
      _Pragma("unroll") for (int w = 0; w < 16; ++w) {                                  \
        const uint kw = KW_EXPR;                                                        \
        _Pragma("unroll") for (int r = 0; r < HS; ++r)                                  \
          acc[r] += dot_4x8packed_ss_int(intel_sub_group_shuffle(qw[r][c], w), kw);     \
      }                                                                                 \
    const float ks = ksc[sob];                                                          \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) sacc[r] = (float)acc[r] * qs[r][0] * ks; \
  }
#elif SB == 1
// (HS <= 3: two integer sums per head, even and odd words, added before the conversion: exact, so the same scores,
//  with twice the independent DP4a chains; 27B (HS 3) 11.6K prompt attention 5.09-5.14 -> 4.61-4.72 s. HS 4 (35B):
//  no faster, one chain per head kept)
#define QK_TILE(KW_EXPR, sob)                                                           \
  {                                                                                     \
    int acc[HS], acc1[HS];                                                              \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) acc[r] = acc1[r] = 0;                \
    _Pragma("unroll") for (int c = 0; c < KC; ++c)                                      \
      _Pragma("unroll") for (int w = 0; w < 16; w += 2) {                               \
        {                                                                               \
          const uint kw = KW_EXPR;                                                      \
          _Pragma("unroll") for (int r = 0; r < HS; ++r)                                \
            acc[r] += dot_4x8packed_ss_int(intel_sub_group_shuffle(qw[r][c], w), kw);   \
        }                                                                               \
        {                                                                               \
          const int w0_ = w;                                                            \
          const int w = w0_ + 1;                                                        \
          const uint kw = KW_EXPR;                                                      \
          _Pragma("unroll") for (int r = 0; r < HS; ++r)                                \
            acc1[r] += dot_4x8packed_ss_int(intel_sub_group_shuffle(qw[r][c], w), kw);  \
        }                                                                               \
      }                                                                                 \
    const float ks = ksc[sob];                                                          \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) sacc[r] = (float)(acc[r] + acc1[r]) * qs[r][0] * ks; \
  }
#else
#define QK_TILE(KW_EXPR, sob)                                                           \
  _Pragma("unroll") for (int r = 0; r < HS; ++r) sacc[r] = 0.0f;                        \
  _Pragma("unroll") for (int c = 0; c < KC; ++c) {                                      \
    int acc[HS];                                                                        \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) acc[r] = 0;                          \
    _Pragma("unroll") for (int w = 0; w < 16; ++w) {                                    \
      const uint kw = KW_EXPR;                                                          \
      _Pragma("unroll") for (int r = 0; r < HS; ++r)                                    \
        acc[r] += dot_4x8packed_ss_int(intel_sub_group_shuffle(qw[r][c], w), kw);       \
    }                                                                                   \
    const float ks = ksc[(sob) + c * 16];                                               \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) sacc[r] = fma((float)acc[r], qs[r][c] * ks, sacc[r]); \
  }
#endif
// (-DQ8_K4, SB 1: the same sums from K's tile laid out [word / 4][key][word % 4], one uint4 read a lane for 4 words;
//  K4 points at the tile's uint4s plus the lane. One integer sum a head from 4 heads (as QK_TILE), the odd words in a
//  second below 4 (as QK_TILE): exact, so the same scores)
#if SB == 1
#if HS >= 4
#define QK_K4_ODD acc
#else
#define QK_K4_ODD acc1
#endif
#define QK_TILE_K4(K4, sob)                                                             \
  {                                                                                     \
    int acc[HS], acc1[HS];                                                              \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) acc[r] = acc1[r] = 0;                \
    _Pragma("unroll") for (int c = 0; c < KC; ++c)                                      \
      _Pragma("unroll") for (int wq = 0; wq < 4; ++wq) {                                \
        const uint4 kv = (K4)[(c * 4 + wq) * 16];                                       \
        _Pragma("unroll") for (int r = 0; r < HS; ++r)                                  \
          acc[r] += dot_4x8packed_ss_int(intel_sub_group_shuffle(qw[r][c], 4 * wq), kv.x); \
        _Pragma("unroll") for (int r = 0; r < HS; ++r)                                  \
          QK_K4_ODD[r] += dot_4x8packed_ss_int(intel_sub_group_shuffle(qw[r][c], 4 * wq + 1), kv.y); \
        _Pragma("unroll") for (int r = 0; r < HS; ++r)                                  \
          acc[r] += dot_4x8packed_ss_int(intel_sub_group_shuffle(qw[r][c], 4 * wq + 2), kv.z); \
        _Pragma("unroll") for (int r = 0; r < HS; ++r)                                  \
          QK_K4_ODD[r] += dot_4x8packed_ss_int(intel_sub_group_shuffle(qw[r][c], 4 * wq + 3), kv.w); \
      }                                                                                 \
    const float ks = ksc[sob];                                                          \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) sacc[r] = (float)(acc[r] + acc1[r]) * qs[r][0] * ks; \
  }
#endif

// Online-softmax step for q head r over a 16-key tile (lane = key): tile.h.cl's TILE_SM_STEP on head r's state.
#define SOFTMAX_TILE(r, sv, valid) TILE_SM_STEP(mx[r], lp[r], o[r], DPL, pk[r], pb[r], sv, valid)

// P is quantized to 0..255 (unsigned x signed DP4a) or, with -DP7, to 0..127 (signed DP4a): tile.h.cl's TILE_PQMAX,
// TILE_PDOT, TILE_PDOT_ACC.
// o[r][i] += P . V[dim 16*i + lane] for the HS heads; vt points at the tile's V block ([HD dims][4 words]).
// P * vscale(key, block) is quantized to 8 bits against the bound pb * max vscale of the tile and dotted with the
// int8 V bytes (SageAttention-style block quantization of P); with SB = KC once per 64-dim block (dims 16*i..,
// i in 4c..4c+3).
// The HS divisions run once (lane r for head r; the bounds are equal in every lane), and the dot products
// accumulate inside the DP4a with the heads interleaved (|sum| <= 16*255*128: never saturates). Same values;
// 4B prompt attention at 64K 936 -> 777 ms per layer, spill 576 -> 0 bytes (16 Oct).
// (the scale is read in every lane, then selected: its slot is always inside the cache, and a read under `valid` was
//  a branch around the load; the same values)
// (255 / the bound by native_divide: the reciprocal and product the division compiles to for a normal bound, without
//  its cases for huge, denormal or equal operands (~17 instructions a tile); a bound under 2^-100 packs a zero P,
//  whose keys added below 2^-80 of the row's sum before. 35B and the 12 golden hashes bit for bit. ocloc 26.40 on
//  mtl-h, arl-h, dg2-g10, bmg-g21 and ptl-h: the division's path for a bound in 2^-100..2^73 other than 255 is the
//  same math.inv and multiply by 255 on each)
#define PV_PACK(c, valid, sob)                                                          \
  const float vs_ = vsc[(sob) + (c) * 16];                                              \
  const float vs = (valid) ? vs_ : 0.0f, vmt = sub_group_reduce_max(vs);                \
  uint4 pw[HS];                                                                         \
  float ps[HS];                                                                         \
  {                                                                                     \
    float pmv = 0.0f;                                                                   \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) pmv = lane == r ? pb[r] * vmt : pmv; \
    const float invv = pmv > 0x1p-100f ? native_divide(TILE_PQMAX, pmv) : 0.0f;         \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) {                                    \
      pw[r] = tile_pack_p(convert_int_rte(pk[r] * vs * sub_group_broadcast(invv, r)));  \
      ps[r] = sub_group_broadcast(pmv, r) * (1.0f / TILE_PQMAX);                        \
    }                                                                                   \
  }
#define PV_DIM(vt, i)                                                                   \
  {                                                                                     \
    const uint4 v = PV_LOAD(vt, 16 * (i) + lane);                                       \
    int a[HS];                                                                          \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) a[r] = TILE_PDOT(pw[r].x, v.x);      \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) a[r] = TILE_PDOT_ACC(pw[r].y, v.y, a[r]); \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) a[r] = TILE_PDOT_ACC(pw[r].z, v.z, a[r]); \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) a[r] = TILE_PDOT_ACC(pw[r].w, v.w, a[r]); \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) o[r][i] = fma((float)a[r], ps[r], o[r][i]);\
  }
#if SB == 1
#define PV_TILE(vt, sob, valid)                                                         \
  {                                                                                     \
    PV_PACK(0, valid, sob)                                                              \
    _Pragma("unroll") for (int i = 0; i < DPL; ++i) PV_DIM(vt, i)                       \
  }
#else
#define PV_TILE(vt, sob, valid)                                                         \
  _Pragma("unroll") for (int c = 0; c < KC; ++c) {                                      \
    PV_PACK(c, valid, sob)                                                              \
    _Pragma("unroll") for (int ii = 0; ii < 4; ++ii) PV_DIM(vt, 4 * c + ii)             \
  }
#endif

// (attn_q8 is compiled only where its work-group divides the K / V tile; elsewhere it is left out of the program. The
//  ops parts build each kernel with the parts before it (zero/clrt.h KernelParts), so a later part's kernel, the
//  vision encoder's vit_attn_rows with Qwen3-VL's 72-dim heads, compiled this one with HD 72 and the default
//  work-group (16 x 2 x 8 = 256 items against 576 tile words): the #error that stood here failed that build and ended
//  the server at the first image on a B70 (issue #70). The engine builds attn_q8 itself only with sizes that fit; a
//  wrong one now fails as a kernel that is not in the program, still at once)
//  (the macros the later kernels use too, QSA_ARGS / QSA_KEEP and NL, stay defined either way)
#ifdef QSA  // Flash Next sparse attention: a query sees the keys of its selected blocks and of its tail block
#define QSA_ARGS , __global const uint* qmask, int qmw
// (block size QR; mask row `row`: bit b of word b / 32 = block b)
#define QSA_KEEP(row, qpos, key) ((key) >= ((qpos) + 1) / QR * QR || ((qmask[(size_t)(row) * qmw + ((key) / QR) / 32] >> (((key) / QR) & 31)) & 1u))
#else
#define QSA_ARGS
#endif
#define NL (2 * BLK_U / (16 * NSP * TPW))  // (tile words a work-item fetches: whole where ATTN_Q8_FITS)
// -DQ8_K4 (the attention plan's k4, Qwen routes only): K's half of the SLM tile stored as [word / 4][key][word % 4],
// so a lane reads its key's 4 words as one uint4 (16 SLM reads a tile instead of 64); the same sums in the same order,
// bit for bit. Meteor Lake, the 35B at 32K: attention 15.6 -> 14.9 s (2026-12-06). Not on XMX (its QK reads the
// tile as it lands)
#if defined(Q8_K4) && !defined(ATTN_XMX) && SB == 1
#define Q8_K4_ON 1
#endif
#if (2 * BLK_U) % (16 * NSP * TPW) == 0
#define ATTN_Q8_FITS 1
#endif
#ifdef ATTN_Q8_FITS
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_q8(__global const char* qi, __global const float* qsc, __global const uint* kq,
                      __global const float* ksc, __global const uint4* vq, __global const float* vsc, int cap,
                      int nh, int pos0, int M_valid, __global float* out, int win, int nc_lo, int nc_hi QSA_ARGS) {
  // double-buffered tile: [K BLK_U uints | V BLK_U uints]; the next tile is fetched into registers while the current
  // one is processed. The per-key scales are read by every sub-group straight from the cache (L1): keeping them out
  // of SLM leaves an HD=512 tile pair at exactly 32 KB, so two work-groups fit an Xe-core's 64 KB.
  __local uint tile[TILE_BUFS][2 * BLK_U];
  const int lid = get_local_id(0), sg = lid / 16, lane = lid % 16, lsz = 16 * NSP * TPW;
  const int tl = sg / NSP, hh = sg % NSP, g = get_group_id(1);
  const int m = get_group_id(0) * TPW + tl;
  const bool active = m < M_valid;
  const int pos = pos0 + m, h0 = g * HPG + hh * HS;
  const int first = pos0 + (int)get_group_id(0) * TPW;
  const int last = pos0 + min(M_valid - 1, (int)get_group_id(0) * TPW + TPW - 1);
  const int lo = win > 0 ? pos - win + 1 : 0;  // first key this query sees
  // queries inside a non-causal span [nc_lo, nc_hi] (an image) also see the later keys of that span
  const int hi = (pos >= nc_lo && pos <= nc_hi) ? nc_hi : pos;

  uint qw[HS][KC];
  float qs[HS][SB];
#pragma unroll
  for (int r = 0; r < HS; ++r) {
    __global const uint* qp = (__global const uint*)(qi + ((size_t)(active ? m : 0) * nh + h0 + r) * HD);
#pragma unroll
    for (int c = 0; c < KC; ++c) qw[r][c] = active ? qp[c * 16 + lane] : 0u;
#pragma unroll
    for (int c = 0; c < SB; ++c) qs[r][c] = active ? qsc[((size_t)m * nh + h0 + r) * SB + c] * M_LOG2E_F : 0.0f;
  }
#ifdef ATTN_XMX  // (the integer sums on XMX, bit-identical: zero/kernels/attn_x.cl, placed in front of this source)
  QK_PREP_X
#endif
  float o[HS][DPL], mx[HS], lp[HS];
  float pk[HS], pb[HS], sacc[HS];
#pragma unroll
  for (int r = 0; r < HS; ++r) {
    mx[r] = -INFINITY;
    lp[r] = 0.0f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) o[r][i] = 0.0f;
  }

  const int nbc = cap / 16;                       // blocks in the cache
  const size_t blk0 = (size_t)g * nbc;
  const int last_hi = (nc_hi >= 0 && first <= nc_hi && last >= nc_lo) ? max(last, nc_hi) : last;
  const int b_first = win > 0 ? max(0, first - win + 1) / 16 : 0, b_last = last_hi / 16;
  // (the K / V words and the scales from this kv head's first block, this item's word and this lane's key: a tile's
  //  reads then add a 32-bit offset, bc * BLK_U or bc * SB * 16, to a pointer set once; the same addresses)
  __global const uint* kqg = kq + blk0 * BLK_U + lid;
#ifdef V4R  // (V's blocks half as long: their own stride)
  __global const uint* vqg = (__global const uint*)vq + blk0 * V4R_VW + lid;
#define Q8_NR (NL / 2 + V4R_NLV(16 * NSP * TPW))
#else
  __global const uint* vqg = (__global const uint*)vq + blk0 * BLK_U + lid;
#define Q8_NR NL
#endif
  ksc += blk0 * SB * 16 + lane;
  vsc += blk0 * SB * 16 + lane;
  uint rk[Q8_NR];
  // (bc = b % nbc, carried by the loop: two integer divisions a tile less, ~70 instructions on Xe-LPG; the same blocks)
  int bc = b_first % nbc;
  {
    const int nb = bc * BLK_U;
#ifdef V4R
#pragma unroll
    for (int j = 0; j < NL / 2; ++j) rk[j] = kqg[nb + j * lsz];
    V4R_FETCH(rk, NL / 2, vqg + bc * V4R_VW, 16 * NSP * TPW)
#else
#pragma unroll
    for (int j = 0; j < NL; ++j) rk[j] = j < NL / 2 ? kqg[nb + j * lsz] : vqg[nb + (j - NL / 2) * lsz];
#endif
  }
  for (int b = b_first; b <= b_last; ++b, bc = bc + 1 == nbc ? 0 : bc + 1) {
    const int t0 = b * 16;
    __local uint* tb = tile[b % TILE_BUFS];
    if (TILE_BUFS == 1 && b > b_first) barrier(CLK_LOCAL_MEM_FENCE);  // everyone is done with the previous tile
#ifdef V4R
#pragma unroll
    for (int j = 0; j < NL / 2; ++j) {
      const int ix = lid + j * lsz;
#ifdef Q8_K4_ON
      tb[(((ix >> 4) >> 2) * 16 + (ix & 15)) * 4 + ((ix >> 4) & 3)] = rk[j];
#else
      tb[ix] = rk[j];
#endif
    }
    V4R_PUT(tb, rk, NL / 2, 16 * NSP * TPW)
#elif defined(Q8_K4_ON)  // (K's half stored [word / 4][key][word % 4]: the QK loop reads its key's 4 words as one uint4)
#pragma unroll
    for (int j = 0; j < NL; ++j) {
      const int ix = lid + j * lsz;
      if (j < NL / 2) tb[(((ix >> 4) >> 2) * 16 + (ix & 15)) * 4 + ((ix >> 4) & 3)] = rk[j];
      else tb[ix] = rk[j];
    }
#else
#pragma unroll
    for (int j = 0; j < NL; ++j) tb[lid + j * lsz] = rk[j];
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    if (b < b_last) {
      const int bs = bc + 1 == nbc ? 0 : bc + 1;
      const int nb = bs * BLK_U;
#ifdef V4R
#pragma unroll
      for (int j = 0; j < NL / 2; ++j) rk[j] = kqg[nb + j * lsz];
      V4R_FETCH(rk, NL / 2, vqg + bs * V4R_VW, 16 * NSP * TPW)
#else
#pragma unroll
      for (int j = 0; j < NL; ++j) rk[j] = j < NL / 2 ? kqg[nb + j * lsz] : vqg[nb + (j - NL / 2) * lsz];
#endif
    }
    if (!active || t0 > hi || t0 + 15 < lo) continue;
    __local const uint* Kt = tb;
    __local const uint4* Vt = (__local const uint4*)(tb + BLK_U);
    const int sob = bc * SB * 16;  // this tile's scales (ksc / vsc start at the kv head's first block and this lane)
    const int key = t0 + lane;
#ifdef QSA
    const bool valid = key <= hi && key >= lo && QSA_KEEP(m, pos, key);
    if (sub_group_all(!valid)) continue;  // (no key of the tile selected: nothing to add)
#else
    const bool valid = key <= hi && key >= lo;
#endif
#ifndef ABL_NOQK  // ablations (timing experiments only: wrong results)
#if defined(ATTN_XMX)
    QK_TILE_X(Kt[(c * 16 + w) * 16 + lane], sob)
#elif defined(Q8_K4_ON)
    __local const uint4* K4 = (__local const uint4*)Kt + lane;
    QK_TILE_K4(K4, sob)
#elif HS == 4  // one address op per K load instead of two: 4 heads per sub-group spill 608 -> 0 bytes (3 heads: slower)
    __local const uint* KL = Kt + lane;
    QK_TILE(KL[(c * 16 + w) * 16], sob)
#else
    QK_TILE(Kt[(c * 16 + w) * 16 + lane], sob)
#endif
#else
#pragma unroll
    for (int r = 0; r < HS; ++r) sacc[r] = (float)(lane & 3) - (float)r + as_float(Kt[lane]) * 1e-30f;
#endif
#ifndef ABL_NOSM
#pragma unroll
    for (int r = 0; r < HS; ++r) {
      const float sv = valid ? sacc[r] : -INFINITY;
      SOFTMAX_TILE(r, sv, valid)
    }
#else
#pragma unroll
    for (int r = 0; r < HS; ++r) { pk[r] = valid ? sacc[r] * 0.01f + 0.5f : 0.0f; pb[r] = 1.0f; lp[r] += pk[r]; }
#endif
#ifndef ABL_NOPV
#ifdef ATTN_XMX
    PV_TILE_X(Vt, sob, valid)
#else
    PV_TILE(Vt, sob, valid)
#endif
#else
#pragma unroll
    for (int r = 0; r < HS; ++r) o[r][0] += pk[r] * as_float(Vt[lane].x) * 1e-30f;
#endif
  }
#undef Q8_NR
  if (active) {
#pragma unroll
    for (int r = 0; r < HS; ++r) {
      // (a QSA row whose selected blocks hold none of its keys skips every tile: 0, not 0 * inf; audit 2026-11-18)
      const float lsum = sub_group_reduce_add(lp[r]), inv = lsum > 0.0f ? 1.0f / lsum : 0.0f;
      __global float* dst = out + ((size_t)m * nh + h0 + r) * HD + lane;
#pragma unroll
      for (int i = 0; i < DPL; ++i) dst[16 * i] = o[r][i] * inv;
    }
  }
}
#endif  // ATTN_Q8_FITS

// Prefill attention for long prompts with the head dims split over sub-groups. As attn_q8, a work-group covers TPW
// consecutive tokens of one kv head and shares every 16-key K/V tile through SLM; but a sub-group owns PTT tokens x
// PHG q heads (PRH rows) and only PDS = HD/PNS of the dims. It reads only its slice of each tile and holds q and the
// output of its dims only, so more rows fit in its registers and every byte read from SLM serves PRH rows (attn_q8:
// HS rows, SLM-bandwidth bound at long context; at HD 512 even HS = 2 spills). The partial scores of a row's PNS dim
// groups are summed through SLM (exact int sums with one scale per row: then the scores, the softmax and the output
// are bit-identical to attn_q8); every dim group runs the same online softmax and accumulates P*V for its dims.
// Full causal attention or a window (no non-causal spans). grid (ceil(M/TPW) * PLSZ, nkv), local (PLSZ, 1).
#ifdef PNS
#define PDS (HD / PNS)
#define PCS (PDS / 64)               // 64-dim chunks of a dim group
#define PNHG (HPG / PHG)             // head groups
#define PRH (PTT * PHG)              // (token, head) rows of a sub-group
#define PNRG (PNHG * (TPW / PTT))    // row groups of a work-group
#define PLSZ (16 * PNRG * PNS)       // work-items
#define PNL (2 * BLK_U / PLSZ)       // tile words fetched per work-item
#if (2 * BLK_U) % PLSZ
#error "attn_ps: the work-group must divide the K / V tile (2 * BLK_U words)"
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_ps(__global const char* qi, __global const float* qsc, __global const uint* kq,
                      __global const float* ksc, __global const uint4* vq, __global const float* vsc, int cap,
                      int nh, int pos0, int M_valid, __global float* out, int win) {
  __local uint tile[2 * BLK_U];
  __local uint sp[PNRG][PNS][PRH][16];  // partial scores (int sums with SB = 1, else float bits)
  const int lid = get_local_id(0), sg = lid / 16, lane = lid % 16;
  const int dj = sg % PNS, rg = sg / PNS, hgi = rg % PNHG, tg = rg / PNHG, g = get_group_id(1);
  const int mb = (int)get_group_id(0) * TPW, h0 = g * HPG + hgi * PHG;
  // tokens of this sub-group: q rows mb + tg*PTT + t, positions pos0 + that, keys [tlo, thi]
  int tlo[PTT], thi[PTT];
  bool tact[PTT];
  int any_lo = INT_MAX, any_hi = -1;
#pragma unroll
  for (int t = 0; t < PTT; ++t) {
    const int m = mb + tg * PTT + t, pos = pos0 + m;
    tact[t] = m < M_valid;
    tlo[t] = win > 0 ? pos - win + 1 : 0;
    thi[t] = pos;
    if (tact[t]) {
      any_lo = min(any_lo, tlo[t]);
      any_hi = max(any_hi, thi[t]);
    }
  }
  uint qw[PRH][PCS];
  float qs[PRH][PCS];
#pragma unroll
  for (int x = 0; x < PRH; ++x) {
    const int t = x / PHG, r = x % PHG, m = tact[t] ? mb + tg * PTT + t : 0;
    __global const uint* qp = (__global const uint*)(qi + ((size_t)m * nh + h0 + r) * HD);
#pragma unroll
    for (int cc = 0; cc < PCS; ++cc) {
      const int c = dj * PCS + cc;
      qw[x][cc] = tact[t] ? qp[c * 16 + lane] : 0u;
      qs[x][cc] = tact[t] ? qsc[((size_t)m * nh + h0 + r) * SB + (SB == 1 ? 0 : c)] * M_LOG2E_F : 0.0f;
    }
  }
  float o[PRH][4 * PCS], mx[PRH], lp[PRH], pk[PRH], pb[PRH];
#pragma unroll
  for (int x = 0; x < PRH; ++x) {
    mx[x] = -INFINITY;
    lp[x] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4 * PCS; ++i) o[x][i] = 0.0f;
  }

  const int nbc = cap / 16;
  const size_t blk0 = (size_t)g * nbc;
  const int first = pos0 + mb, last = pos0 + min(M_valid - 1, mb + TPW - 1);
  const int b_first = win > 0 ? max(0, first - win + 1) / 16 : 0, b_last = last / 16;
  __global const uint* vqu = (__global const uint*)vq;
#ifdef V4R  // (V's blocks packed, half as long: tile fetches as attn_q8's)
  uint rk[PNL / 2 + V4R_NLV(PLSZ)];
  {
    const size_t bb = blk0 + b_first % nbc, nb = bb * BLK_U;
#pragma unroll
    for (int j = 0; j < PNL / 2; ++j) rk[j] = kq[nb + lid + j * PLSZ];
    V4R_FETCH(rk, PNL / 2, vqu + bb * V4R_VW + lid, PLSZ)
  }
#else
  uint rk[PNL];
  {
    const size_t nb = (blk0 + b_first % nbc) * BLK_U;
#pragma unroll
    for (int j = 0; j < PNL; ++j) rk[j] = j < PNL / 2 ? kq[nb + lid + j * PLSZ] : vqu[nb + lid + (j - PNL / 2) * PLSZ];
  }
#endif
  __local const uint4* Vt = (__local const uint4*)(tile + BLK_U);
  for (int b = b_first; b <= b_last; ++b) {
    const int t0 = b * 16;
    if (b > b_first) barrier(CLK_LOCAL_MEM_FENCE);  // everyone is done with the previous tile and partial scores
#ifdef V4R
#pragma unroll
    for (int j = 0; j < PNL / 2; ++j) tile[lid + j * PLSZ] = rk[j];
    V4R_PUT(tile, rk, PNL / 2, PLSZ)
#else
#pragma unroll
    for (int j = 0; j < PNL; ++j) tile[lid + j * PLSZ] = rk[j];
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    if (b < b_last) {
#ifdef V4R
      const size_t bb = blk0 + (b + 1) % nbc, nb = bb * BLK_U;
#pragma unroll
      for (int j = 0; j < PNL / 2; ++j) rk[j] = kq[nb + lid + j * PLSZ];
      V4R_FETCH(rk, PNL / 2, vqu + bb * V4R_VW + lid, PLSZ)
#else
      const size_t nb = (blk0 + (b + 1) % nbc) * BLK_U;
#pragma unroll
      for (int j = 0; j < PNL; ++j) rk[j] = j < PNL / 2 ? kq[nb + lid + j * PLSZ] : vqu[nb + lid + (j - PNL / 2) * PLSZ];
#endif
    }
    // the same for every dim group of a row group: they write and read the partial scores together
    const bool work = any_hi >= t0 && any_lo <= t0 + 15;
    const size_t sob = (blk0 + (size_t)(b % nbc)) * SB * 16 + lane;  // this tile's scales
    const int key = t0 + lane;
    if (work) {
#if SB == 1
      int ia[PRH];
#pragma unroll
      for (int x = 0; x < PRH; ++x) ia[x] = 0;
#pragma unroll
      for (int cc = 0; cc < PCS; ++cc)
#pragma unroll
        for (int w = 0; w < 16; ++w) {
          const uint kw = tile[((dj * PCS + cc) * 16 + w) * 16 + lane];
#pragma unroll
          for (int x = 0; x < PRH; ++x) ia[x] += dot_4x8packed_ss_int(intel_sub_group_shuffle(qw[x][cc], w), kw);
        }
#pragma unroll
      for (int x = 0; x < PRH; ++x) sp[rg][dj][x][lane] = (uint)ia[x];
#else
      float fa[PRH];
#pragma unroll
      for (int x = 0; x < PRH; ++x) fa[x] = 0.0f;
#pragma unroll
      for (int cc = 0; cc < PCS; ++cc) {
        const int c = dj * PCS + cc;
        int acc[PRH];
#pragma unroll
        for (int x = 0; x < PRH; ++x) acc[x] = 0;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
          const uint kw = tile[(c * 16 + w) * 16 + lane];
#pragma unroll
          for (int x = 0; x < PRH; ++x) acc[x] += dot_4x8packed_ss_int(intel_sub_group_shuffle(qw[x][cc], w), kw);
        }
        const float ks = ksc[sob + c * 16];
#pragma unroll
        for (int x = 0; x < PRH; ++x) fa[x] = fma((float)acc[x], qs[x][cc] * ks, fa[x]);
      }
#pragma unroll
      for (int x = 0; x < PRH; ++x) sp[rg][dj][x][lane] = as_uint(fa[x]);
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!work) continue;
    // full scores and the online softmax of every row that sees a key of this tile (the others get P = 0)
#pragma unroll
    for (int x = 0; x < PRH; ++x) {
      const int t = x / PHG;
      pk[x] = 0.0f;
      pb[x] = 0.0f;
      if (tact[t] && t0 <= thi[t] && t0 + 15 >= tlo[t]) {
        const bool valid = key <= thi[t] && key >= tlo[t];
#if SB == 1
        int s = 0;
#pragma unroll
        for (int j = 0; j < PNS; ++j) s += (int)sp[rg][j][x][lane];
        const float sc = (float)s * qs[x][0] * ksc[sob];
#else
        float sc = 0.0f;
#pragma unroll
        for (int j = 0; j < PNS; ++j) sc += as_float(sp[rg][j][x][lane]);
#endif
        const float sv = valid ? sc : -INFINITY;
        TILE_SM_STEP(mx[x], lp[x], o[x], 4 * PCS, pk[x], pb[x], sv, valid)
      }
    }
    // P * V for this sub-group's dims; P quantized against each token's bound as in PV_PACK
    uint4 pw[PRH];
    float pq[PRH];
#pragma unroll
    for (int cc = 0; cc < PCS; ++cc) {
      const int c = dj * PCS + cc;
      if (SB > 1 || cc == 0) {
        const float vsv = vsc[sob + (SB == 1 ? 0 : c * 16)];
        float vst[PTT], vmt[PTT];
#pragma unroll
        for (int t = 0; t < PTT; ++t) {
          vst[t] = key <= thi[t] && key >= tlo[t] ? vsv : 0.0f;
          vmt[t] = sub_group_reduce_max(vst[t]);
        }
#pragma unroll
        for (int x = 0; x < PRH; ++x) {
          const int t = x / PHG;
          const float pm = pb[x] * vmt[t];
          pw[x] = tile_p_quant(pk[x], vst[t], pm);
          pq[x] = pm * (1.0f / TILE_PQMAX);
        }
      }
#pragma unroll
      for (int ii = 0; ii < 4; ++ii) {
        const uint4 v = Vt[16 * (4 * c + ii) + lane];
#pragma unroll
        for (int x = 0; x < PRH; ++x) o[x][4 * cc + ii] = fma((float)tile_pv4(pw[x], v), pq[x], o[x][4 * cc + ii]);
      }
    }
  }
#pragma unroll
  for (int x = 0; x < PRH; ++x) {
    const int t = x / PHG, r = x % PHG;
    if (tact[t]) {
      const float inv = 1.0f / sub_group_reduce_add(lp[x]);
      __global float* dst = out + ((size_t)(mb + tg * PTT + t) * nh + h0 + r) * HD + lane;
#pragma unroll
      for (int cc = 0; cc < PCS; ++cc)
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) dst[16 * (4 * (dj * PCS + cc) + ii)] = o[x][4 * cc + ii] * inv;
    }
  }
}
#endif

// Flash-decoding for a few query rows (single tokens, speculative verification) with the tile scheme of attn_q8
// (q rows qrow0 + m of qi):
// a work-group covers one key split of one kv head for all M_valid (<= TPW) rows x NSP head slices, so each K/V
// tile is read from memory once into SLM and used by every q head of every row. Row m (position pos0 + m) sees
// keys [max(lo(m), split start), min(pos0 + m, split end)]. Partial results (max, sum, unnormalized o) go to
// part[((m * nsplit + split) * nh + h) * (HD + 2)]; attn_combine merges each row's splits.
// grid (nsplit * 16*NSP*TPW, nkv), local (16*NSP*TPW, 1). kstart and slen: multiples of 16.
// (as attn_q8, only where its work-group divides the tile: NL whole, or part of each tile would not be loaded; self
//  audit 2026-11-21, the #error that had kept such builds out was dropped for issue #70)
#ifdef ATTN_Q8_FITS
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_split(__global const char* qi, __global const float* qsc, __global const uint* kq,
                         __global const float* ksc, __global const uint4* vq, __global const float* vsc, int cap,
                         int nh, int pos0, int M_valid, __global float* part, int win, int kstart, int slen, int nsplit,
                         int qrow0 V4W_ARG) {
  __local uint tile[TILE_BUFS][2 * BLK_U];
  const int lid = get_local_id(0), sg = lid / 16, lane = lid % 16, lsz = 16 * NSP * TPW;
  const int m = sg / NSP, hh = sg % NSP, g = get_group_id(1), split = get_group_id(0);
  const bool active = m < M_valid;
  const int pos = pos0 + m, h0 = g * HPG + hh * HS;
  const int s0 = kstart + split * slen, s1 = s0 + slen - 1;  // this split's keys
  const int lo = max(s0, win > 0 ? pos - win + 1 : 0), hi = min(s1, pos);

  uint qw[HS][KC];
  float qs[HS][SB];
#pragma unroll
  for (int r = 0; r < HS; ++r) {
    __global const uint* qp = (__global const uint*)(qi + ((size_t)(qrow0 + (active ? m : 0)) * nh + h0 + r) * HD);
#pragma unroll
    for (int c = 0; c < KC; ++c) qw[r][c] = active ? qp[c * 16 + lane] : 0u;
#pragma unroll
    for (int c = 0; c < SB; ++c) qs[r][c] = active ? qsc[((size_t)(qrow0 + m) * nh + h0 + r) * SB + c] * M_LOG2E_F : 0.0f;
  }
  float o[HS][DPL], mx[HS], lp[HS];
  float pk[HS], pb[HS], sacc[HS];
#pragma unroll
  for (int r = 0; r < HS; ++r) {
    mx[r] = -INFINITY;
    lp[r] = 0.0f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) o[r][i] = 0.0f;
  }
  const int nbc = cap / 16;
  const size_t blk0 = (size_t)g * nbc;
  const int lo_all = max(s0, win > 0 ? pos0 - win + 1 : 0), hi_all = min(s1, pos0 + M_valid - 1);
  const int b_first = max(lo_all, 0) / 16, b_last = hi_all / 16;
  __global const uint* vqu = (__global const uint*)vq;
#ifdef V4R  // (V's blocks packed, half as long: tile fetches as attn_q8's)
  uint rk[NL / 2 + V4R_NLV(16 * NSP * TPW)];
  if (b_first <= b_last) {
    const size_t bb = blk0 + b_first % nbc, nb = bb * BLK_U;
#pragma unroll
    for (int j = 0; j < NL / 2; ++j) rk[j] = kq[nb + lid + j * lsz];
    V4R_FETCH(rk, NL / 2, vqu + bb * V4R_VW + lid, 16 * NSP * TPW)
  }
#else
  uint rk[NL];
  if (b_first <= b_last) {
    const size_t nb = (blk0 + b_first % nbc) * BLK_U;
#pragma unroll
    for (int j = 0; j < NL; ++j) rk[j] = j < NL / 2 ? kq[nb + lid + j * lsz] : vqu[nb + lid + (j - NL / 2) * lsz];
  }
#endif
  for (int b = b_first; b <= b_last; ++b) {
    const int t0 = b * 16;
    __local uint* tb = tile[b % TILE_BUFS];
    if (TILE_BUFS == 1 && b > b_first) barrier(CLK_LOCAL_MEM_FENCE);  // everyone is done with the previous tile
#ifdef V4R
#pragma unroll
    for (int j = 0; j < NL / 2; ++j) tb[lid + j * lsz] = rk[j];
#ifdef V4W_ON  // (a block the window holds: the tile's V half from its int8 copy instead, V4W above; one choice for
               //  the work-group, the same tile layout for PV_TILE)
    const int ws = b % V4W;
    const bool inw = V4W_TAG(g)[ws] == b + 1;
    if (inw) {
      __global const uint* wsrc = (__global const uint*)(V4W_DATA(g) + (size_t)ws * 4096);
      for (int j = lid; j < BLK_U; j += lsz) tb[BLK_U + j] = wsrc[j];
    } else
#endif
    {
      V4R_PUT(tb, rk, NL / 2, 16 * NSP * TPW)
    }
#else
#pragma unroll
    for (int j = 0; j < NL; ++j) tb[lid + j * lsz] = rk[j];
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    if (b < b_last) {
      const int bs = (b + 1) % nbc;
      const size_t nb = (blk0 + bs) * BLK_U;
#ifdef V4R
#pragma unroll
      for (int j = 0; j < NL / 2; ++j) rk[j] = kq[nb + lid + j * lsz];
      V4R_FETCH(rk, NL / 2, vqu + (blk0 + bs) * V4R_VW + lid, 16 * NSP * TPW)
#else
#pragma unroll
      for (int j = 0; j < NL; ++j) rk[j] = j < NL / 2 ? kq[nb + lid + j * lsz] : vqu[nb + lid + (j - NL / 2) * lsz];
#endif
    }
    if (!active || t0 > hi || t0 + 15 < lo) continue;
    __local const uint* Kt = tb;
    __local const uint4* Vt = (__local const uint4*)(tb + BLK_U);
    const size_t sob = ((size_t)g * nbc + (size_t)(b % nbc)) * SB * 16 + lane;  // this tile's scales
    const int key = t0 + lane;
    const bool valid = key <= hi && key >= lo;
    QK_TILE(Kt[(c * 16 + w) * 16 + lane], sob)
#pragma unroll
    for (int r = 0; r < HS; ++r) {
      const float sv = valid ? sacc[r] : -INFINITY;
      SOFTMAX_TILE(r, sv, valid)
    }
#ifdef V4W_ON  // (the window's block: its scales, the tile holds its int8 copy)
    {
      __global const float* vsc_ = inw ? V4W_SC(g) : vsc;
      const size_t vso = inw ? (size_t)ws * 16 + lane : sob;
      __global const float* vsc = vsc_;  // (PV_PACK reads vsc[sob])
      PV_TILE(Vt, vso, valid)
    }
#else
    PV_TILE(Vt, sob, valid)
#endif
  }
  if (active) {
#pragma unroll
    for (int r = 0; r < HS; ++r) {
      __global float* dst = part + (((size_t)m * nsplit + split) * nh + h0 + r) * (HD + 2);
      const float L = sub_group_reduce_add(lp[r]);
      if (lane == 0) { dst[0] = mx[r]; dst[1] = L; }
#pragma unroll
      for (int i = 0; i < DPL; ++i) dst[2 + 16 * i + lane] = o[r][i];
    }
  }
}
#endif  // ATTN_Q8_FITS

// Single-token attention split over the key range (flash-decoding): one sub-group per (key split, kv head,
// head slice) computes, for HS q heads, the max score, softmax denominator and unnormalized P*V over its keys
// [kstart + split*slen, min(pos+1, kstart + (split+1)*slen)), restricted to the window, with the same int8 math
// as attn_q8. attn_combine merges the splits. grid (16 * nsplit, nkv * NSP), local (16, NSP): the head slices of a
// split share its K/V reads through L1.
// part: [nsplit][nh][HD + 2] = (max, sum, o[HD]). slen: multiple of 16; kstart: multiple of slen at or below the
// window start.
// -DDEC_KW8 (2026-11-23, ARC_ATTN_DEC_KW8=1, opt-in; the A770's decode attention at 92K, #45: ~15 ms of a ~71 ms token
// at ~50 % of the bandwidth): a 16-key tile's K read as two 8-word block reads a 64-dim chunk, not sixteen 1-word
// ones (the users' ocloc 26.40, dg2-g10, the 27B's form: 64 loads of 64 bytes a tile for K, 16 for V). The same
// words to the same DP4a in the same order, the two chains as QK_TILE's SB 1 form: bit for bit. Only there (SB 1,
// HS <= 3: the Qwen 27B / 9B / 4B shapes); elsewhere QK_TILE as before
#if defined(DEC_KW8) && SB == 1 && HS < 4
#define QK_TILE_DEC(KBASE, sob)                                                         \
  {                                                                                     \
    int acc[HS], acc1[HS];                                                              \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) acc[r] = acc1[r] = 0;                \
    _Pragma("unroll") for (int c = 0; c < KC; ++c) {                                    \
      const uint8 ka_ = intel_sub_group_block_read8((KBASE) + c * 256);                 \
      const uint8 kb_ = intel_sub_group_block_read8((KBASE) + c * 256 + 128);           \
      const uint kt_[16] = {ka_.s0, ka_.s1, ka_.s2, ka_.s3, ka_.s4, ka_.s5, ka_.s6, ka_.s7,   \
                            kb_.s0, kb_.s1, kb_.s2, kb_.s3, kb_.s4, kb_.s5, kb_.s6, kb_.s7};  \
      _Pragma("unroll") for (int w = 0; w < 16; w += 2) {                               \
        _Pragma("unroll") for (int r = 0; r < HS; ++r)                                  \
          acc[r] += dot_4x8packed_ss_int(intel_sub_group_shuffle(qw[r][c], w), kt_[w]); \
        _Pragma("unroll") for (int r = 0; r < HS; ++r)                                  \
          acc1[r] += dot_4x8packed_ss_int(intel_sub_group_shuffle(qw[r][c], w + 1), kt_[w + 1]); \
      }                                                                                 \
    }                                                                                   \
    const float ks = ksc[sob];                                                          \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) sacc[r] = (float)(acc[r] + acc1[r]) * qs[r][0] * ks; \
  }
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_decode(__global const char* qi, __global const float* qsc, __global const uint* kq,
                          __global const float* ksc, __global const uint4* vq, __global const float* vsc, int cap,
                          int nh, int pos, __global float* part, int qrow, int win, int kstart, int slen QSA_ARGS
#ifdef QLIST
                          , __global const int* tl, int tls, int nsplit
#endif
#ifdef KV8_RING
                          , __global const float* q32, __global const half* kc, __global const half* vc,
                          int ring, int wsplit, int wstart
#endif
                          V4W_ARG) {
  // (a third grid dimension: that many rows from pos / qrow on, each as its own launch; as attn_dsplit's)
  pos += (int)get_group_id(2), qrow += (int)get_group_id(2);
  part += get_group_id(2) * get_num_groups(0) * nh * (HD + 2);
  const int lane = get_sub_group_local_id(), split = get_global_id(0) / SG;
  const int g = get_global_id(1) / NSP, h0 = g * HPG + (get_global_id(1) % NSP) * HS;
  const int lo = win > 0 ? max(0, pos - win + 1) : 0;
  float o[HS][DPL], mx[HS], lp[HS];
  float pk[HS], pb[HS], sacc[HS];
#pragma unroll
  for (int r = 0; r < HS; ++r) {
    mx[r] = -INFINITY;
    lp[r] = 0.0f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) o[r][i] = 0.0f;
  }
  const int nbc = cap / 16;
  const size_t blk0 = (size_t)g * nbc;
#if defined(KV8_RING) && defined(KV8_FAST)
  if (wsplit >= 0 && split >= wsplit) {
    // (-DKV8_FAST, ARC_KV8_FAST=1, opt-in #317 Part 2: splits [wstart, pos] into 32-key (2-tile) splits, caches q
    //  in registers once, skips empty tiles / unselected keys uniformly, and loads K / V coalesced across 16 lanes)
    const int ws = split - wsplit;
    const int wk0 = (wstart & ~15) + ws * 32, wk1 = min(pos, wk0 + 31);
    if (wk0 <= wk1) {
      float qf[HS][DPL];
#pragma unroll
      for (int r = 0; r < HS; ++r) {
        __global const float* qr = q32 + ((size_t)qrow * nh + h0 + r) * HD;
#pragma unroll
        for (int i = 0; i < DPL; ++i) qf[r][i] = qr[16 * i + lane];
      }
      __global const half* kb = kc + (size_t)g * ring * HD;
      __global const half* vb = vc + (size_t)g * ring * HD;
      for (int t0 = wk0; t0 <= wk1; t0 += 16) {
        const int key = t0 + lane;
        bool selected = key <= pos && key >= wstart;
#ifdef QSA
        if (selected) selected = QSA_KEEP(qrow, pos, key);
#endif
        if (sub_group_all(!selected)) continue;
        float s[HS];
#pragma unroll
        for (int r = 0; r < HS; ++r) s[r] = 0.0f;
        for (int j = 0; j < 16; ++j) {
          if (!sub_group_broadcast((int)selected, j)) continue;
          __global const half* kr = kb + (size_t)((t0 + j) % ring) * HD;
#pragma unroll
          for (int r = 0; r < HS; ++r) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < DPL; ++i) acc = fma(qf[r][i], (float)kr[16 * i + lane], acc);
            const float sj = sub_group_reduce_add(acc) * M_LOG2E_F;
            if (lane == j) s[r] = sj;
          }
        }
#pragma unroll
        for (int r = 0; r < HS; ++r) {
          const float sv = selected ? s[r] : -INFINITY;
          TILE_SM_STEP(mx[r], lp[r], o[r], DPL, pk[r], pb[r], sv, selected)
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          if (!sub_group_broadcast((int)selected, j)) continue;
          const int vj = (t0 + j) % ring;
          __global const half* vr = vb + (size_t)vj * HD;
#pragma unroll
          for (int r = 0; r < HS; ++r) {
            const float pj = sub_group_broadcast(pk[r], j);
#pragma unroll
            for (int i = 0; i < DPL; ++i) o[r][i] = fma(pj, (float)vr[16 * i + lane], o[r][i]);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < HS; ++r) {
      __global float* dst = part + ((size_t)split * nh + h0 + r) * (HD + 2);
      const float L = sub_group_reduce_add(lp[r]);
      if (lane == 0) { dst[0] = mx[r]; dst[1] = L; }
#pragma unroll
      for (int i = 0; i < DPL; ++i) dst[2 + 16 * i + lane] = o[r][i];
    }
    return;
  }
#elif defined(KV8_RING)
  if (wsplit >= 0 && split == wsplit) {
    __global const half* kb = kc + (size_t)g * ring * HD;
    __global const half* vb = vc + (size_t)g * ring * HD;
    for (int t0 = wstart & ~15; t0 <= pos; t0 += 16) {
      const int key = t0 + lane;
      bool selected = key <= pos && key >= wstart;
#ifdef QSA
      if (selected) selected = QSA_KEEP(qrow, pos, key);
#endif
      float s[HS];
#pragma unroll
      for (int r = 0; r < HS; ++r) s[r] = 0.0f;
      const int kslot = key % ring;
      __global const half* kr = kb + (size_t)kslot * HD;
#pragma unroll
      for (int r = 0; r < HS; ++r) {
        __global const float* qr = q32 + ((size_t)qrow * nh + h0 + r) * HD;
        float acc = 0.0f;
        for (int d = 0; d < HD; ++d) acc = fma(qr[d], (float)kr[d], acc);
        s[r] = acc * M_LOG2E_F;
      }
#pragma unroll
      for (int r = 0; r < HS; ++r) {
        const float sv = selected ? s[r] : -INFINITY;
        TILE_SM_STEP(mx[r], lp[r], o[r], DPL, pk[r], pb[r], sv, selected)
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int keyj = t0 + j;
        bool validj = keyj <= pos && keyj >= wstart;
#ifdef QSA
        if (validj) validj = QSA_KEEP(qrow, pos, keyj);
#endif
        if (!validj) continue;
        const int vj = keyj % ring;
        __global const half* vr = vb + (size_t)vj * HD;
#pragma unroll
        for (int r = 0; r < HS; ++r) {
          const float pj = sub_group_broadcast(pk[r], j);
#pragma unroll
          for (int i = 0; i < DPL; ++i) o[r][i] = fma(pj, (float)vr[16 * i + lane], o[r][i]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < HS; ++r) {
      __global float* dst = part + ((size_t)split * nh + h0 + r) * (HD + 2);
      const float L = sub_group_reduce_add(lp[r]);
      if (lane == 0) { dst[0] = mx[r]; dst[1] = L; }
#pragma unroll
      for (int i = 0; i < DPL; ++i) dst[2 + 16 * i + lane] = o[r][i];
    }
    return;
  }
#endif
#ifdef QLIST
  // (-DQLIST with QSA, 2026-12-09, the plan's qsl: the split takes equal shares of the row's seen tiles, qsa_select
  //  -DQSA_LIST, not a key range; kstart / slen unused. With KV8_RING the ring split owns keys >= wstart)
#ifdef KV8_RING
  const int k1 = wsplit >= 0 ? min(pos + 1, wstart) : pos + 1;
#else
  const int k1 = pos + 1;
#endif
  __global const int* trow = tl + (size_t)qrow * tls;
  const int ntl = trow[0], chunk = (ntl + nsplit - 1) / nsplit, i0 = split * chunk, i1 = min(ntl, i0 + chunk);
#else
#ifdef KV8_RING
  const int klim = wsplit >= 0 ? min(pos + 1, wstart) : pos + 1;
#else
  const int klim = pos + 1;
#endif
  const int k0 = max(kstart + split * slen, lo & ~15), k1 = min(klim, kstart + (split + 1) * slen);
#endif
  uint qw[HS][KC];
  float qs[HS][SB];
#pragma unroll
  for (int r = 0; r < HS; ++r) {
    __global const uint* qp = (__global const uint*)(qi + ((size_t)qrow * nh + h0 + r) * HD);
#pragma unroll
    for (int c = 0; c < KC; ++c) qw[r][c] = qp[c * 16 + lane];
#pragma unroll
    for (int c = 0; c < SB; ++c) qs[r][c] = qsc[((size_t)qrow * nh + h0 + r) * SB + c] * M_LOG2E_F;
  }
#ifdef QLIST
  for (int ii = i0; ii < i1; ++ii) {
    const int t0 = trow[1 + ii] * 16;
#ifdef KV8_RING
    if (wsplit >= 0 && t0 >= wstart) break;  // (qsa_select lists tiles in ascending order)
#endif
#else
  for (int t0 = k0; t0 < k1; t0 += 16) {
#endif
    const int bs = (t0 / 16) % nbc;
    const size_t b = blk0 + bs, sob = b * SB * 16 + lane;
    const int key = t0 + lane;
#ifdef QSA
    const bool valid = key < k1 && key >= lo && QSA_KEEP(qrow, pos, key);
    if (sub_group_all(!valid)) continue;  // (no key of the tile selected: its K/V are not read)
#else
    const bool valid = key < k1 && key >= lo;
#endif
#if defined(DEC_KW8) && SB == 1 && HS < 4
    QK_TILE_DEC(kq + b * KW * 16, sob)
#else
    QK_TILE(intel_sub_group_block_read(kq + (b * KW + c * 16 + w) * 16), sob)
#endif
#pragma unroll
    for (int r = 0; r < HS; ++r) {
      const float sv = valid ? sacc[r] : -INFINITY;
      SOFTMAX_TILE(r, sv, valid)
    }
#ifdef V4R  // (the packed block, a uint2 a dim, unpacked where PV_TILE loads it)
    __global const uint2* vt = (__global const uint2*)vq + b * HD;
#ifdef V4W_ON  // (a block the window holds: its int8 copy and scales, V4W above; the sub-group's choice is one. One
               //  PV_TILE with the choice in each load, half the code of two; at 3 q heads a sub-group it still
               //  spills, so the engine builds this form with 2, attn_decode_rows in zero/engine.h)
    const int ws = (t0 / 16) % V4W;
    const bool inw = V4W_TAG(g)[ws] == t0 / 16 + 1;
    __global const uint4* wt = (__global const uint4*)V4W_DATA(g) + (size_t)ws * HD;
    __global const float* vsc_w = inw ? (__global const float*)V4W_SC(g) : vsc;
    const int sob_w = inw ? ws * 16 + lane : sob;
    {
      __global const float* vsc = vsc_w;  // (PV_PACK reads vsc[sob])
#undef PV_LOAD
#define PV_LOAD(vt, ix) (inw ? wt[ix] : V4R_UNPACK((vt)[ix]))
      PV_TILE(vt, sob_w, valid)
#undef PV_LOAD
#define PV_LOAD(vt, ix) (vt)[ix]
    }
#else
#undef PV_LOAD
#define PV_LOAD(vt, ix) V4R_UNPACK((vt)[ix])
    PV_TILE(vt, sob, valid)
#undef PV_LOAD
#define PV_LOAD(vt, ix) (vt)[ix]
#endif
#else
    __global const uint4* vt = vq + b * HD;
    PV_TILE(vt, sob, valid)
#endif
  }
#pragma unroll
  for (int r = 0; r < HS; ++r) {
    __global float* dst = part + ((size_t)split * nh + h0 + r) * (HD + 2);
    const float L = sub_group_reduce_add(lp[r]);
    if (lane == 0) { dst[0] = mx[r]; dst[1] = L; }
#pragma unroll
    for (int i = 0; i < DPL; ++i) dst[2 + 16 * i + lane] = o[r][i];
  }
}

// Flash-decoding of up to TR query rows (single tokens, speculative verification) with the head dims split over the
// sub-groups of a work-group: a work-group covers one key split of one kv head; sub-group (head group hg, dim group
// dj) owns HG q heads of every row and the DS = HD/NSUB dims [dj*DS, (dj+1)*DS). Per 16-key tile each sub-group
// reads only its dims of K and V (every byte of the cache is read once for all rows and heads), computes partial
// scores, and the NSUB partials of a (row, head) are summed through SLM; the online softmax then runs in every dim
// group of the head group (same values, same order: identical results), and each sub-group accumulates P*V for its
// dims. Row m (position pos0 + m, q row qrow0 + m) sees keys [max(lo(m), split start), min(pos0 + m, split end)].
// Same int8 math as attn_decode. Partials go to part[((m * nsplit + split) * nh + h) * (HD + 2)] for attn_combine.
// Built with -DHG, -DNSUB (DS a multiple of 64) and -DTR. grid (nsplit * 16*NHG*NSUB, nkv), local (16*NHG*NSUB, 1).
// kstart and slen: multiples of 16.
#ifdef NSUB
#define DS (HD / NSUB)
#define CPS (DS / 64)
#define NHG (HPG / HG)
#ifndef TR
#define TR 1
#endif
#define RH (TR * HG)  // (row, head) pairs of a sub-group
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_dsplit(__global const char* qi, __global const float* qsc, __global const uint* kq,
                          __global const float* ksc, __global const uint4* vq, __global const float* vsc, int cap,
                          int nh, int pos0, int M_valid, __global float* part, int win, int kstart, int slen,
                          int nsplit, int qrow0
#ifdef KV8_RING
                          , __global const float* q32, __global const half* kc, __global const half* vc,
                          int ring, int wsplit, int wstart
#endif
                          V4W_ARG) {
  // (a third grid dimension: that many rows from pos0 / qrow0 on in one launch, a work-group a row, each as its own
  //  launch did: its position, q row and partials; the caller groups rows of the same splits. 2 dimensions: row 0)
  pos0 += (int)get_group_id(2), qrow0 += (int)get_group_id(2);
  part += get_group_id(2) * (size_t)nsplit * nh * (HD + 2);
  __local float sp[2][NHG][NSUB][RH][SG];
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id(), hgi = sg / NSUB, dj = sg % NSUB;
  const int g = get_group_id(1), split = get_group_id(0), h0 = g * HPG + hgi * HG;
  const int s0 = kstart + split * slen, s1 = s0 + slen - 1;  // this split's keys
  const int lo_all = max(s0, win > 0 ? pos0 - win + 1 : 0), hi_all = min(s1, pos0 + M_valid - 1);
  uint qw[RH][CPS];
  float qs[RH][CPS];
#pragma unroll
  for (int x = 0; x < RH; ++x) {
    const int m = min(x / HG, M_valid - 1), r = x % HG;
    __global const uint* qp = (__global const uint*)(qi + ((size_t)(qrow0 + m) * nh + h0 + r) * HD);
#pragma unroll
    for (int cc = 0; cc < CPS; ++cc) {
      const int c = dj * CPS + cc;
      qw[x][cc] = qp[c * 16 + lane];
      qs[x][cc] = qsc[((size_t)(qrow0 + m) * nh + h0 + r) * SB + (SB == 1 ? 0 : c)] * M_LOG2E_F;
    }
  }
  float o[RH][4 * CPS], mx[RH], lp[RH], pk[RH], pb[RH];
#pragma unroll
  for (int x = 0; x < RH; ++x) {
    mx[x] = -INFINITY;
    lp[x] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4 * CPS; ++i) o[x][i] = 0.0f;
  }
  const int nbc = cap / 16;
  const size_t blk0 = (size_t)g * nbc;
#ifdef KV8_RING
  if (wsplit >= 0 && split == wsplit) {
    __global const half* kb = kc + (size_t)g * ring * HD;
    __global const half* vb = vc + (size_t)g * ring * HD;
    int itw = 0;
    for (int t0 = wstart & ~15; t0 <= pos0 + M_valid - 1; t0 += 16, ++itw) {
      const int key = t0 + lane;
      float ps_[RH];
#pragma unroll
      for (int x = 0; x < RH; ++x) ps_[x] = 0.0f;
#pragma unroll
      for (int x = 0; x < RH; ++x) {
        const int m = min(x / HG, M_valid - 1), r = x % HG;
        const int kslot = key % ring;
        __global const half* kr = kb + (size_t)kslot * HD + dj * DS;
        __global const float* qr = q32 + ((size_t)(qrow0 + m) * nh + h0 + r) * HD + dj * DS;
#pragma unroll
        for (int d = 0; d < DS; ++d) ps_[x] = fma(qr[d], (float)kr[d], ps_[x]);
        ps_[x] *= M_LOG2E_F;
      }
      __local float* spb = &sp[itw & 1][hgi][0][0][0];
#pragma unroll
      for (int x = 0; x < RH; ++x) spb[(dj * RH + x) * SG + lane] = ps_[x];
      barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
      for (int x = 0; x < RH; ++x) {
        const int m = x / HG, pos = pos0 + m;
        pk[x] = 0.0f;
        pb[x] = 0.0f;
        if (m < M_valid && t0 <= pos && t0 + 15 >= wstart) {
          const bool valid = key <= pos && key >= wstart;
          float sv = 0.0f;
#pragma unroll
          for (int j = 0; j < NSUB; ++j) sv += spb[(j * RH + x) * SG + lane];
          sv = valid ? sv : -INFINITY;
          TILE_SM_STEP(mx[x], lp[x], o[x], 4 * CPS, pk[x], pb[x], sv, valid);
        }
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int keyj = t0 + j;
        if (keyj > pos0 + M_valid - 1 || keyj < wstart) continue;
        const int vj = keyj % ring;
        __global const half* vr = vb + (size_t)vj * HD;
#pragma unroll
        for (int x = 0; x < RH; ++x) {
          const float pj = sub_group_broadcast(pk[x], j);
#pragma unroll
          for (int cc = 0; cc < CPS; ++cc)
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
              const int dim = 64 * (dj * CPS + cc) + 16 * ii + lane;
              o[x][4 * cc + ii] = fma(pj, (float)vr[dim], o[x][4 * cc + ii]);
            }
        }
      }
    }
#pragma unroll
    for (int x = 0; x < RH; ++x) {
      const int m = x / HG, r = x % HG;
      const float L = sub_group_reduce_add(lp[x]);
      if (m < M_valid) {
        __global float* dst = part + (((size_t)m * nsplit + split) * nh + h0 + r) * (HD + 2);
        if (dj == 0 && lane == 0) { dst[0] = mx[x]; dst[1] = L; }
#pragma unroll
        for (int cc = 0; cc < CPS; ++cc)
#pragma unroll
          for (int ii = 0; ii < 4; ++ii)
            dst[2 + 64 * (dj * CPS + cc) + 16 * ii + lane] = o[x][4 * cc + ii];
      }
    }
    return;
  }
#endif
  int it = 0;
  for (int t0 = lo_all & ~15; t0 <= hi_all; t0 += 16, ++it) {
    const size_t b = blk0 + (t0 / 16) % nbc, sob = b * SB * 16 + lane;
    const int key = t0 + lane;
    // partial scores of this sub-group's dims
    float ps_[RH];
#pragma unroll
    for (int x = 0; x < RH; ++x) ps_[x] = 0.0f;
#pragma unroll
    for (int cc = 0; cc < CPS; ++cc) {
      const int c = dj * CPS + cc;
      int acc[RH];
#pragma unroll
      for (int x = 0; x < RH; ++x) acc[x] = 0;
#pragma unroll
      for (int w = 0; w < 16; ++w) {
        const uint kw = intel_sub_group_block_read(kq + (b * KW + c * 16 + w) * 16);
#pragma unroll
        for (int x = 0; x < RH; ++x) acc[x] += dot_4x8packed_ss_int(intel_sub_group_shuffle(qw[x][cc], w), kw);
      }
      const float ks = ksc[sob + (SB == 1 ? 0 : c * 16)];
#pragma unroll
      for (int x = 0; x < RH; ++x) ps_[x] = fma((float)acc[x], qs[x][cc] * ks, ps_[x]);
    }
    __local float* spb = &sp[it & 1][hgi][0][0][0];
#pragma unroll
    for (int x = 0; x < RH; ++x) spb[(dj * RH + x) * SG + lane] = ps_[x];
    barrier(CLK_LOCAL_MEM_FENCE);
    // full scores and the online softmax of every (row, head) of the head group; a row with no key of this tile
    // (beyond its position, or before its window) is left as it is
#pragma unroll
    for (int x = 0; x < RH; ++x) {
      const int m = x / HG, pos = pos0 + m, lo = max(s0, win > 0 ? pos - win + 1 : 0), hi = min(s1, pos);
      pk[x] = 0.0f;
      pb[x] = 0.0f;
      if (m < M_valid && t0 <= hi && t0 + 15 >= lo) {
        const bool valid = key <= hi && key >= lo;
        float sv = 0.0f;
#pragma unroll
        for (int j = 0; j < NSUB; ++j) sv += spb[(j * RH + x) * SG + lane];
        sv = valid ? sv : -INFINITY;
        TILE_SM_STEP(mx[x], lp[x], o[x], 4 * CPS, pk[x], pb[x], sv, valid)
      }
    }
    // P * V for this sub-group's dims (P re-quantized per 64-dim block with SB > 1, as PV_PACK); keys outside every
    // row's range have pk = 0
#ifdef V4R  // (the packed block, a uint2 a dim, unpacked as it is loaded)
    __global const uint2* vt = (__global const uint2*)vq + b * HD;
#ifdef V4W_ON  // (a block the window holds: its int8 copy and scales, V4W above; the same choice for the work-group)
    const int ws = (t0 / 16) % V4W;
    const bool inw = V4W_TAG(g)[ws] == t0 / 16 + 1;
    __global const uint4* wt = (__global const uint4*)V4W_DATA(g) + (size_t)ws * HD;
    __global const float* wsc = V4W_SC(g) + ws * 16 + lane;
#define DS_VLD(ix) (inw ? wt[ix] : V4R_UNPACK(vt[ix]))
#define DS_VSC(c) (inw ? wsc[0] : vsc[sob])
#else
#define DS_VLD(ix) V4R_UNPACK(vt[ix])
#endif
#else
    __global const uint4* vt = vq + b * HD;
#define DS_VLD(ix) vt[ix]
#endif
#ifndef DS_VSC
#define DS_VSC(c) vsc[sob + (SB == 1 ? 0 : (c) * 16)]
#endif
#define DS_REPACK (SB > 1)
    uint4 pw[RH];
    float pq[RH];
#pragma unroll
    for (int cc = 0; cc < CPS; ++cc) {
      const int c = dj * CPS + cc;
      if (DS_REPACK || cc == 0) {
#ifdef ROWVMT
        // (-DROWVMT, Qwen: the bound of each row covers only the keys that row sees, so a row of a verification pass
        //  gets exactly the values of decoding its token alone: speculative decoding stays bit-identical)
        const float vraw = DS_VSC(c);
#pragma unroll
        for (int x = 0; x < RH; ++x) {
          const int m = x / HG, pos = pos0 + m, lo = max(s0, win > 0 ? pos - win + 1 : 0), hi = min(s1, pos);
          const float vs = m < M_valid && key >= lo && key <= hi ? vraw : 0.0f, vmt = sub_group_reduce_max(vs);
          const float pm = pb[x] * vmt;
          pw[x] = tile_p_quant(pk[x], vs, pm);
          pq[x] = pm * (1.0f / TILE_PQMAX);
        }
#else
        const bool used = key >= lo_all && key <= hi_all;  // the bound covers only keys some row sees
        const float vs = used ? DS_VSC(c) : 0.0f, vmt = sub_group_reduce_max(vs);
#pragma unroll
        for (int x = 0; x < RH; ++x) {
          const float pm = pb[x] * vmt;
          pw[x] = tile_p_quant(pk[x], vs, pm);
          pq[x] = pm * (1.0f / TILE_PQMAX);
        }
#endif
      }
#pragma unroll
      for (int ii = 0; ii < 4; ++ii) {
        const uint4 v = DS_VLD(64 * c + 16 * ii + lane);
#pragma unroll
        for (int x = 0; x < RH; ++x) o[x][4 * cc + ii] = fma((float)tile_pv4(pw[x], v), pq[x], o[x][4 * cc + ii]);
      }
    }
  }
#undef DS_VSC
#undef DS_REPACK
#undef DS_VLD
#pragma unroll
  for (int x = 0; x < RH; ++x) {
    const int m = x / HG, r = x % HG;
    const float L = sub_group_reduce_add(lp[x]);
    if (m < M_valid) {
      __global float* dst = part + (((size_t)m * nsplit + split) * nh + h0 + r) * (HD + 2);
      if (dj == 0 && lane == 0) { dst[0] = mx[x]; dst[1] = L; }
#pragma unroll
      for (int cc = 0; cc < CPS; ++cc)
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) dst[2 + 64 * (dj * CPS + cc) + 16 * ii + lane] = o[x][4 * cc + ii];
    }
  }
}
#endif

// Merges the per-split partial results of attn_decode / attn_split (partials row prow) into output row orow.
// One work-item per (q head, output dim); grid (nh * hd), local 64 (hd: multiple of 64). The lanes of a sub-group
// take the split maxima and weights 16 at a time, then every lane sums its dim over the splits with the weights
// broadcast (independent loads, no data-dependent branches). Splits with no valid key (max = -inf) weigh 0.
// A second grid dimension: that many rows from prow / orow on.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_combine(__global const float* part, int nsplit, int nh, __global float* out, int orow, int hd,
                           int prow) {
  prow += (int)get_global_id(1), orow += (int)get_global_id(1);
  const int h = get_global_id(0) / hd, d = get_global_id(0) % hd, lane = get_sub_group_local_id();
  __global const float* p = part + ((size_t)prow * nsplit * nh + h) * (hd + 2);
  const size_t stride = (size_t)nh * (hd + 2);
  float M = -INFINITY;
  for (int s = lane; s < nsplit; s += SG) M = fmax(M, p[s * stride]);
  M = sub_group_reduce_max(M);
  float L = 0.0f, acc = 0.0f;
  for (int s0 = 0; s0 < nsplit; s0 += SG) {
    const int s = s0 + lane;
    const float m = s < nsplit ? p[s * stride] : -INFINITY;
    const float w = m == -INFINITY ? 0.0f : exp2(m - M);
    L = fma(s < nsplit ? p[s * stride + 1] : 0.0f, w, L);
    const int n = min(SG, nsplit - s0);
    __global const float* q = p + s0 * stride + 2 + d;
    if (n == SG) {
#pragma unroll
      for (int j = 0; j < SG; ++j) acc = fma(q[j * stride], sub_group_broadcast(w, j), acc);
    } else {
      for (int j = 0; j < n; ++j) acc = fma(q[j * stride], sub_group_broadcast(w, j), acc);
    }
  }
  const float Ls = sub_group_reduce_add(L);
  out[((size_t)orow * nh + h) * hd + d] = Ls > 0.0f ? acc / Ls : 0.0f;  // (every split empty, QSA: 0, audit 2026-11-18)
}

// MTP (nextn) block input: out[m] = [rmsnorm(e[m]) * ew | rmsnorm(h[m]) * hw] (f32, 2E wide). grid (256, n).
__kernel void mtp_concat(__global const float* e, __global const float* h, __global const float* ew,
                         __global const float* hw, int E, float eps, __global float* out) {
  const int m = get_group_id(1), l = get_local_id(0);
  __global const float* er = e + (size_t)m * E;
  __global const float* hr = h + (size_t)m * E;
  float se = 0.0f, sh = 0.0f;
  for (int i = l; i < E; i += get_local_size(0)) { se += er[i] * er[i]; sh += hr[i] * hr[i]; }
  se = work_group_reduce_add(se);
  sh = work_group_reduce_add(sh);
  const float re = rsqrt(se / E + eps), rh = rsqrt(sh / E + eps);
  __global float* o = out + (size_t)m * 2 * E;
  for (int i = l; i < E; i += get_local_size(0)) {
    o[i] = er[i] * re * ew[i];
    o[E + i] = hr[i] * rh * hw[i];
  }
}

// Qwen3.8 Flash Next's MTP head (llama.cpp qwen4exp graph_mtp): per row r and residual stream s, out row r * hc + s =
// [rmsnorm(e[r]) * ew | rmsnorm(h[r][s]) * hw[s]] (f32, 2E wide); h rows are the hc streams side by side (hc * E), hw
// one row of weights per stream. eh_proj then maps each out row to stream s of the MTP layer's residual row r.
// grid (256, n * hc).
__kernel void mtp_concat_hc(__global const float* e, __global const float* h, __global const float* ew,
                            __global const float* hw, int E, int hc, float eps, __global float* out) {
  const int m = get_group_id(1), l = get_local_id(0), r = m / hc, s = m % hc;
  __global const float* er = e + (size_t)r * E;
  __global const float* hr = h + (size_t)m * E;  // (row r's stream s: (r * hc + s) * E)
  __global const float* ws = hw + (size_t)s * E;
  float se = 0.0f, sh = 0.0f;
  for (int i = l; i < E; i += get_local_size(0)) { se += er[i] * er[i]; sh += hr[i] * hr[i]; }
  se = work_group_reduce_add(se);
  sh = work_group_reduce_add(sh);
  const float re = rsqrt(se / E + eps), rh = rsqrt(sh / E + eps);
  __global float* o = out + (size_t)m * 2 * E;
  for (int i = l; i < E; i += get_local_size(0)) {
    o[i] = er[i] * re * ew[i];
    o[E + i] = hr[i] * rh * ws[i];
  }
}

