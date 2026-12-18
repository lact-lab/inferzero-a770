// inferzero: the engine on the Level Zero runtime (zero/clrt.h); it began as a copy of the OpenCL engine's src/engine.h (removed 2026-10-20).
// inferzero engine: Qwen3.5 / Qwen3.6 / Qwen3.8 dense (hybrid Gated DeltaNet + gated attention, GGUF arch
// "qwen35"), their mixture-of-experts variant ("qwen35moe", GSQ 2-bit experts from tools/convert_gsq.py) and
// Gemma 4 on Intel Xe-LPG integrated GPUs via OpenCL.
//
// Weights: the raw GGUF blocks of every matrix live on the GPU (used by the single-token GEMV path). For prompt
// processing each matrix is multiplied in the int8 "W8" form: decoded once at load when it fits the memory
// budget, otherwise decoded just in time before each GEMM (zero/kernels/decode.cl). Q8_0 uses its own repacked form.
#pragma once
#include "clrt.h"
#include "xcache.h"
#include "npu/npu_rt.h"  // (the NPU experiment, ARC_NPU=1: zero/npu/engine_npu.h)
#include "../src/gguf.h"
#include "../src/quants.h"
#include "../src/ctx_row.h"       // (the weights a tight plan puts in host memory: plan_tight)
#include "../src/encoder_room.h"  // (an encoder's bytes against the free memory: Engine::encoder_room)
#include "../src/igpu_share.h"  // (an integrated GPU's share of the RAM, the arithmetic: Engine::igpu_share)
#include "../src/sysman_vram.h"  // (cross-process free VRAM ceiling on Linux discrete cards)
#include "cpu/cpu_experts.h"  // (CPU dot products for expert rows in their GGUF blocks, ARC_XCPU: zero/cpu/engine_xcpu.h)
#include "gemm/expert_types.h"
#include "gemm/catalog.h"  // (the shared GEMM layer's types and per-GPU-kind catalogs, zero/gemm/: Phase 1)
#include "hc_rows.h"  // (the HC mixer rows' form on the GPU: engine_load.h hc_mixer_weight)
#include "mgpu/tp_rules.h"  // (the tensor split's rules by block kind: Engine::T, zero/mgpu/engine_tp_shard.h)
#include "xram_plan.h"  // (the RAM tier's room and its runtime guard, pure functions: engine_stream.h, tests/test_xram_plan.cpp)
#include "../src/json.h"
#include "../src/load_progress.h"
#include "../src/logits_scan.h"  // (a logits row's first maximum, its sum of exponentials, its k largest: the drafters)
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>  // (INT_MAX in the parts below: GCC 16's libstdc++ no longer brings it in through other headers, issue #27)
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <optional>  // (Engine::InkRowsIn in a loop, engine_inkling.h)
#include <set>
#include <source_location>  // (Engine::run's caller for ARC_GEMM_PLAN=1, zero/gemm_plan.h)
#include <cstdlib>
#include <cstring>
#ifndef _WIN32
extern char** environ;  // (the ARC_* switches in the warm-up marker: Engine::warm_key_extra)
#endif
#include <mutex>

// (GpuWeight::type of the HC mixers' -DHC_Q8S rows, not a GGUF type: 16 f32 scales + 256 int8 a superblock, 320
//  bytes; only hc_down1 / hc_up1 / hc_gemm_f32 read them, hc_rows.h q8s_rows)
static constexpr uint32_t kHcQ8S = 1000;

struct GpuWeight {
  uint32_t type = 0;  // GGUF type of the raw rows (BF16/F16/F32 matrices are requantized to Q8_0)
  int N = 0, K = 0;
  cl_mem raw = nullptr;               // raw GGUF rows
  bool iq3t = false;                  // (IQ3_S rows in pairs of planes, ARC_IQ3S_TILE: its kernels built -DIQ3T)
  bool w8_mins = false;               // (Q2_K / Q4_K / Q5_K decoded with their mins, not requantized: Flash Next's precise mode)
  bool host = false;                  // (raw rows in host memory, plan_tight: matmul1's one-token GEMV in row pieces, #99)
  cl_mem wq = nullptr, wh = nullptr;  // resident GEMM form (W8, or repacked Q8_0); null = decode just in time
  int gemm_qtype = 0;                 // zero/kernels/gemm.cl QTYPE
  int role = 0;                       // just-in-time W8 staging slot (one per matrix role within a layer)
  // (matmul1's one-token GEMV, chosen at its first launch and kept: a launch builds no kernel key, ~6 strings, and
  //  looks nothing up, ~330 times a token; a split model's shard threads shared the heap's lock for them on Windows,
  //  issue #4, 2026-11-21. g1k[q2_fuse_]; guk: gemv_gu's gate + up kernel, on the gate's weight. The same kernels)
  mutable cl_kernel g1k[2] = {nullptr, nullptr}, guk = nullptr;
  mutable cl_kernel g1ki = nullptr;  // (g1k[0] with Inkling's conv in its epilogue, -DINK_CONV: the attention output)
  mutable cl_kernel g1kc = nullptr;  // (g1k[0] with the DeltaNet conv in its epilogue, -DGDN_CONV: the stacked qkvz)
  mutable cl_kernel g3k = nullptr;   // (gemv_g3's kernel, on the first of its three weights: g1k[0] with -DG3)
  mutable int g1rows = 0, gurows = 0;
  mutable int g1srows = 0, g1split = 1;  // (g1k[0]'s rows per sub-group and ARC_GEMV_SPLITK's sub-groups per row group)
  mutable bool g1vk = false, guvk = false;
  cl_mem outch = nullptr;  // (ARC_OUTCH=1: the column of the residual's outlier channel, zero/engine_outch.h)
};

struct Hparams {
  std::string arch = "qwen35";
  bool gemma = false;  // Gemma 4: sliding-window + global attention layers, GeGLU, sandwich norms
  bool qwen3 = false;  // Qwen3 dense (qwen3 / qwen3vl, Qwen3-ASR's text model): full attention in every layer, no
                       // output gate, 128-dim heads with RoPE over all dims, SwiGLU FFN
  bool ds41 = false;  // DeepSeek-V4.1-Flash (deepseek41): zero/engine_ds41.h
  bool inkling = false;  // Inkling 2 (inkling2 / inkling2_loop): zero/engine_inkling.h
  bool swa_rings = false;  // sliding-window layers in ring caches (Gemma 4): no recurrent state, a cached
                          // prefix is reused by rewind() while the rings still hold it, per-layer KV geometry (kv_layers)
  int n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0, n_vocab = 0;
  int ssm_d_state = 0, ssm_nk = 0, ssm_nv = 0, ssm_d_inner = 0, conv_k = 0, full_attn_interval = 4;
  float eps = 1e-6f, rope_base = 1e7f;
  int rope_sect[4] = {0, 0, 0, 0};  // M-RoPE sections (Qwen3.5 / 3.6 / 3.8 with vision: 11, 11, 10, 0)
  // Gemma 4 (head_dim above = the largest head size, for buffer sizing)
  int n_swa = 0, hd_swa = 0, hd_full = 0;
  int n_ple = 0, n_layer_kv = 0;  // per-layer embedding size (E2B/E4B), layers that own a KV cache
  float rope_base_swa = 1e4f, softcap = 0.0f;
  std::vector<int> swa, kv_heads;  // per layer
  // mixture of experts (qwen35moe): routed experts (2-bit, zero/kernels/moe.cl) + a sigmoid-gated shared expert
  bool moe = false, moe_std = false;  // moe_std: standard GGUF expert tensors (not GSQ)
  int n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
  int n_ff_exp_pad = 0;  // expert FFN width as the down projection reads it (Flash Next: 640 padded to 768)
  int router_rows() const { return (n_expert + 1 + 15) / 16 * 16; }  // router + shared-expert gate, padded
  // Qwen3.8 Flash Next (qwen4exp): hyper-connections (hc_n residual streams of n_embd, low rank hc_lr) and the PLE
  // n-gram embedding block at layer ple_layer (docs/flash-next-spec.md)
  bool hc = false;
  // Qwen4-35B-A3B (qwen4exp too, Flash Next's blocks at the 35B-A3B's shapes; docs/design-qwen4.md): known by its
  // shapes, 40 layers of 2048 (a fine-tune keeps them; its name may change). The family's code is Flash Next's (hc);
  // this flag names it and picks its own defaults where they differ
  bool qwen4 = false;
  int hc_n = 1, hc_lr = 0, ple_layer = -1, ple_dim = 0, ple_ng = 0, ple_per = 0, ple_taps = 0;
  int64_t ple_eos = -1;
  int ple_img = -1;  // (ple.image_token_id, <|image_pad|>: the id of an image's rows in the n-gram hash)
  std::vector<int64_t> ple_mult, ple_off, ple_voc;
  // QSA sparse attention (Flash Next): block size per layer (0: dense), indexer heads / key size, keys selected
  std::vector<int> qsa_ratio;
  int qsa_heads = 0, qsa_dim = 0, qsa_topk = 0, n_qsa = 0;
  // (a dense Qwen with a QSA indexer, the QSA 27B: raw keys normed with k_norm.pre_weight, a query sees its own block)
  bool qsa_own = false;
  // (Flash Next with full attention, the default: its QSA layers take the dense branch, the indexer's work skipped)
  bool qsa_off = false;
  int hce() const { return hc_n * n_embd; }  // residual floats per token
  int conv_dim() const { return 2 * ssm_nk * ssm_d_state + ssm_d_inner; }
  bool recurrent(int il) const { return !gemma && (il + 1) % full_attn_interval != 0; }
};

struct EngineOptions {
  // (QUEUE row 15 step 2, 2026-11-22: what a model-list variant sets per engine, so one server holds a model and a
  //  variant of it one after the other. Their defaults leave the environment's switch to decide, as before)
  int qsa = -2;        // ARC_QSA: -1 the model's own attention, 0 full, 1 sparse; -2: ARC_QSA / ARC_QSA_DENSE
  int mtp_vocab = -1;  // ARC_MTP_VOCAB: the drafts' head rows (0: the full head); -1: ARC_MTP_VOCAB
  int h8_q2 = -1;      // ARC_H8_Q2: 0 / 1; -1: ARC_H8_Q2
  int fn_precise = -1;  // Flash Next's precise mode: 0 (the fast mode) / 1; -1: ARC_FN_PRECISE, unset: on (--fast: 0)
  int ctx = 8192;
  int chunk = 0;              // prompt tokens per forward step; 0 = auto
  int min_chunk = 0;          // at least this many (Gemma 4 images: one non-causal block of up to the image limit)
  double w8_budget_gb = 9.0;  // keep decoded W8 weights resident if raw + W8 fit in this budget
  bool w8_budget_set = false;  // (--budget given: the Alchemist cards' preset then does not override it, plan_weights)
  bool act32_all = true;      // per-32 activation scales for every GEMM (false: only for the sensitive inputs)
  bool attn_int8 = true;      // int8 (DP4a) attention scores; false = f32 scores
  bool mtp = false;           // load the MTP (nextn) block for speculative decoding (mtp_draft / verify)
  int mtp_drafts = 0;         // drafts per step (1..7; later ones chained on the MTP block's own output); 0 = auto:
                              // 3 for wide dense Qwen models (27B: code 7.8 -> 9.5 tok/s, text +2.5 %), else 2
  float mtp_min_p = 0.5f;     // draft a second token only if the MTP block gives the first this probability
  // copy drafting (QUEUE R1, 2026-11-21, opt-in): with mtp, a step whose last tokens appeared earlier in the context
  // drafts the tokens that followed them there instead of asking the drafter (mtp_draft's hist); verified as any drafts,
  // so the output stays the same. ARC_COPY_DRAFT=1 sets it too
  bool copy_draft = false;
  std::string mtp_model;      // Gemma 4: assistant drafter GGUF (empty: an mtp-*.gguf next to the model, if any)
  // (a mtp_model that is not this model's head or drafter: false (runz) an error, true (the server, which may switch to
  //  another model) a line saying so, and the head or drafter next to the model as without it. Audit 2026-11-17)
  bool mtp_model_soft = false;
  std::string dspark;         // Inkling 2's DSpark drafter (dspark-*.gguf, zero/engine_dspark.h): set, it drafts (greedy)
  std::string dflash;         // DFlash2 block drafter (a z-lab DFlash2 folder or its model.safetensors): with mtp, it
                              // drafts instead of the MTP block (Qwen3.8 27B)
  bool mtp_block = true;      // with dflash: false = the MTP block is not loaded, DFlash2 drafts every step (--draft
                              // dflash); true = both, picked per step by how many DFlash2 drafts were taken
  std::string kernel_dir = "zero/kernels";  // (inferzero: its own copy, with the -DXCACHE kernels)
  bool dry = false;  // only add up the GPU memory a load takes (no allocations, uploads or kernels): --ctx auto
  // gemm_check's load (tools/gemm_check.cpp): the model's matrices are not uploaded, the rest as any load (buffers,
  // kernels, the memory plan's choices). Its checks run on matrices of their own, so a 16 GB card's room is not taken
  // by 11 GiB of the 27B (#117). A matrix left out is a buffer with no memory behind it: any kernel, copy or view
  // that reaches one stops with its name (zrt::absent_buffer). A model with experts loads as before (Engine::init):
  // its expert checks run its own layers (router, shared expert), and its room is the expert cache's 1 GiB
  bool no_weights = false;
  // inferzero expert streaming (standard-type MoE GGUFs): routed experts read from the SSD into an LRU cache on
  // the GPU. Cache size: expert_cache_gb when > 0, else expert_cache_pct (0..100) of all experts when > 0, else
  // automatic: what is left after the rest of the model within the GPU's memory share less driver_slack().
  bool stream_experts = true;
  // an engine beside the chat model (the server's Qwen3-ASR): leaves the GPU's ARC_BATCH default alone
  bool side = false;
  double expert_cache_gb = 0, expert_cache_pct = 0;
  // RAM tier between the expert cache and the SSD (zero/expert_store.h set_ram), GiB: < 0 automatic (a GPU with
  // memory of its own: the free RAM less 16 GiB, shared by a split model's GPUs; an iGPU: none), 0 none
  double expert_ram_gb = -1;
  // (expert_ram_gb set by a layer split's PpEngine from its one budget for all the stages, not by the user: capped
  //  as an automatic size is, and never warned of as a hand-set one; zero/engine_stream.h, the audit of 2026-11-23)
  bool expert_ram_auto = false;
  size_t stream_reserve = 0;  // bytes the automatic cache size leaves for GPU memory allocated later (image encoders)
  int state_snaps = 0;  // recurrent-state snapshots the caller keeps per slot (serverz 3, runz none): plan_tight's room
  // host RAM the caller keeps for prompt checkpoints, GiB, all slots and GPUs together (serverz: ARC_PROMPT_CKPT_GB,
  // runz none). A model with recurrent layers plans it: the automatic RAM tier leaves it free, and ckpt_cap() is it
  // capped at load to the RAM left (zero/engine_slots.h)
  double ckpt_gb = 0;
  // Long prompts of a model with streamed experts in the server (zero/engine_prompt.h): -1 not the server (runz and the
  // tools give the whole prompt in one call: layer by layer), 0 chunk by chunk, 1 layer by layer, 2 by the
  // share of the experts the cache holds, with one conversation slot (the server's default; its ARC_PROMPT_LAYERS=0/1)
  int prompt_layers = -1;
  int slots = 1;  // conversations held at once (server --slots): each further one its own KV caches and states
  // the NPU next to the GPU for prompt chunks (zero/npu/engine_npu.h, --npu): 0 off, 1 on where it pays off (the Qwen3.8
  // 27B), 2 forced on every Qwen model; -1: the ARC_NPU environment variable (unset: off)
  int npu = -1;
  // tensor parallel (zero/engine_tp.h, --gpus): this engine is shard tp_rank of a model split over tp_size GPUs
  int tp_rank = 0, tp_size = 1;
  // a layer split (zero/mgpu/engine_pp.h, --split layer): this engine is a stage holding the layers [pp_begin, pp_end)
  // only; the first stage embeds, the last has the norm, the head and the MTP block; -1: every layer (no split)
  int pp_begin = 0, pp_end = -1;
  int pp_size = 1;  // (the split's stage count: under ARC_TP_SIM a stage's memory checks take GPU 0's divided by it)
  // weights in host memory (iGPU: the same DRAM, read at ~91 % of device memory's speed, not counted in the GPU share),
  // GiB: < 0 automatic (a dense model whose weights fill more than 85 % of the share: Gemma 4 31B), 0 none
  double host_weights_gb = -1;
  // the tight plan (plan_tight: weights in host memory, smaller chunks) even where the weights are under its line: the
  // server's --ctx auto sets it when no context fits without it. The 27B on a 13-15 GiB iGPU share was under the 85 %
  // line yet left no context, so it was refused there while it loaded at 12.5 and 15.5 (item 3 C, 2026-12-02)
  bool tight = false;
  uint64_t sysman_cap_override = 0;  // (0: query in init_sysman_cap; UINT64_MAX: off/none; else snapshotted cap)
};

class VisionQwen3VL;
class VisionInkling2;
struct TpComm;
class TpEngine;
#include "mgpu/tp_mirror.h"  // (serverz --gpus: shard 0's calls run on every shard)

class Engine {
  friend class Encoder;  // (the image and audio encoders: they use the engine's context, kernels and products)
  friend class VisionQwen3VL;
  friend class VisionInkling2;
  friend class VisionGemma4V;
  friend class AudioGemma4A;
  friend class AudioQwen3A;
  friend struct TpMirror;

 public:
  int mtp_global_argmax(float local_max, int local_id, bool reduced);
  const std::vector<float>& spec_rows_host() const { return spec_logits_host_; }  // (verify()'s rows, n_logits() each)
  bool last_draft_copied() const { return copy_used_; }
  bool mtp_split_on_ = false;  // (a split: GPU 0 holds the MTP layer, set on every shard after the load)
  void mtp_row_exchange(bool publish);  // (zero/mgpu/engine_tp.h: GPU 0's MTP row to every shard)
  void tp_bcast0(float* v, int n);  // (zero/mgpu/engine_tp.h: DSpark's split draft step, GPU 0's floats to all)
  void tp_allgather(const float* mine, int n, float* all);  // (every shard's floats to all)
  bool mtp_stop_agree(float local_max, double local_den);  // (the same stop / continue on every shard)
  Hparams hp;
  EngineOptions opt;
  int ctx = 0, max_chunk = 0, pos = 0;
  // rotary position = cache position + rope_shift for text (Qwen M-RoPE: an image of gw x gh merged tokens advances
  // the rotary position by max(gw, gh) instead of gw * gh); kept by the caller with the conversation
  int rope_shift = 0;
  bool profile = false, w8_resident = false, has_mtp = false;
  // the encoders' XMX forms set by a caller between runs (vision_testz --compare), over ARC_VIT_XMX (bit 0) and
  // ARC_VIT_ATTN_XMX (bit 1); -1: as the switches say. vit_forms_here: the ones this GPU can run
  int vit_forms = -1;
  int vit_forms_here() {
    const int was = std::exchange(vit_forms, 3), can = (vit_xmx_mode() ? 1 : 0) | (vit_attn_xmx_mode() ? 2 : 0);
    vit_forms = was;
    return can;
  }
  // w8_jit_chunked: ARC_W8_RESIDENT=0 on a streamed MoE model (zero/engine_setup.h plan_weights): the dense
  // matrices' W8 copies are decoded just in time and the expert cache takes their room, but the prompt runs as with
  // resident weights: in chunks of max_chunk with its checkpoints (tools/server_chat.h feed_tokens and the checkpoint
  // gate). That holds on the server's token path, which sends each piece as a chunk of at most max_chunk rows; a
  // caller that hands forward() more rows than max_chunk (runz) still goes layer by layer, as with no switch
  bool w8_jit_chunked = false;
  // keep_rows: forward() takes a prompt in chunks of max_chunk only, never in the 8-token passes of just-in-time
  // weights, so logits_at() can read every row of the call (runz's checks of every position: --kl-ref with every
  // position's reference, --perplexity). x_rows_: the rows of x_ the last forward() left, the ones logits_at reads.
  // (2026-11-10: Gemma 4 12B's --kl-ref read rows 0..19 of a 20-token prompt that had gone in passes of 8, 8 and 4:
  //  KL 10.75 at every position, while its own next token was right)
  bool keep_rows = false;
  int x_rows_ = 0;
  // weight bytes the GEMVs read (token generation; bin/runz.exe reports GB/s against read_gbs())
  uint64_t rd_bytes = 0;
  // this GPU's read bandwidth in GB/s: the best of 5 streams of a 1 GiB buffer where it fits, else 256 MB (block
  // reads, 4 of 512 bytes in flight per sub-group, the sub-groups side by side; this laptop's iGPU ~75, a discrete
  // card several times that), so runz's "% of" fits the machine it runs on. (Before 2026-11-18: one 512-byte read at
  // a time per sub-group over a 64 KB strip of a 256 MB buffer: an Arc A770 measured 273-293 GB/s against 560 on paper
  // and gpu_bench's 406, issue #35, so its GEMVs' share looked twice what it was)
  // (the read kernels' program, built once: read_gbs and the expert cache's placement check, engine_stream.h)
  cl_program rd_prog_ = nullptr;
  cl_program rd_prog() {
    if (rd_prog_) return rd_prog_;
    static const char* src = R"CLC(
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void rd_block(__global const uint* x, __global uint* out, int n) {
  const size_t sg = get_global_id(0) / 16, nsg = get_global_size(0) / 16;
  uint8 a = (uint8)(0), b = (uint8)(0), c = (uint8)(0), d = (uint8)(0);
  for (size_t i = sg * 512; i + 512 <= (size_t)n; i += nsg * 512) {
    __global const uint* p = x + i;
    a ^= intel_sub_group_block_read8(p);
    b ^= intel_sub_group_block_read8(p + 128);
    c ^= intel_sub_group_block_read8(p + 256);
    d ^= intel_sub_group_block_read8(p + 384);
  }
  a ^= b ^ c ^ d;
  if ((a.s0 ^ a.s1 ^ a.s2 ^ a.s3 ^ a.s4 ^ a.s5 ^ a.s6 ^ a.s7) == 0x12345678u) out[0] = 1;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void rd_strip(__global const uint* p, __global uint* out, int per_item) {  // (each sub-group its own 64 KB)
  __global const uint* q = p + get_global_id(0) / 16 * (size_t)per_item * 16;
  uint acc = 0;
  for (int i = 0; i < per_item; i += 8) {
    const uint8 v = intel_sub_group_block_read8(q + (size_t)i * 16);
    acc ^= v.s0 ^ v.s1 ^ v.s2 ^ v.s3 ^ v.s4 ^ v.s5 ^ v.s6 ^ v.s7;
  }
  if (acc == 0x12345678u) out[0] = acc;
})CLC";
    rd_prog_ = cl_.build(src, "-cl-std=CL3.0");
    progs_.push_back(rd_prog_);
    return rd_prog_;
  }
  double read_gbs() {
    cl_program p = rd_prog();
    // (both patterns, the faster counts: the laptop's iGPU reads 72-73 GB/s with the strips and 58-60 with the
    //  interleaved reads; a discrete card's memory may want the other)
    cl_kernel k = cl_.kernel(p, "rd_block"), ks = cl_.kernel(p, "rd_strip");
    // (1 GiB where the GPU has room for it: at 560 GB/s a 256 MB read is ~0.5 ms, near a Windows launch's own cost)
    size_t bytes = zrt::D().global_mem >= (8ull << 30) ? (size_t)1 << 30 : (size_t)256 << 20;
    // (by the room the model leaves, 2026-11-22: a nearly full card's 1 GiB buffer was placed in system memory without
    //  an error and timed PCIe's speed, "1326 % of this GPU's measured 14 GB/s" on a B580 with the 35B (#80; 450 GB/s
    //  with the 9B). Room for it and 512 MB besides, else 256 MB, else no figure)
    const uint64_t room = zrt::D().global_mem > gpu_bytes ? zrt::D().global_mem - gpu_bytes : 0, margin = 512ull << 20;
    if (room < bytes + margin) bytes = (size_t)256 << 20;
    if (room < bytes + margin) throw std::runtime_error("read_gbs: no room for its buffer next to the model");
    // (an allocation that fails throws here instead of ending the process: a GPU share nearly full of a model left
    //  runz exiting instead of printing without the "% of" figure; its caller catches it. Audit 2026-11-12)
    cl_mem b = nullptr, o = nullptr;
    {
      const bool was = zrt::oom_throws;
      zrt::oom_throws = true;
      try {
        try {
          b = buf(bytes);
        } catch (...) {  // (no room for 1 GiB next to the model: 256 MB, as before)
          if (bytes == ((size_t)256 << 20)) throw;
          gpu_bytes -= bytes;
          bytes = (size_t)256 << 20;
          b = buf(bytes);
        }
        o = buf(64);
      } catch (...) {
        zrt::oom_throws = was;
        clReleaseKernel(k);  // (before its module goes, in release_all, as below)
        clReleaseKernel(ks);
        if (b) {
          free_buf(b);
          gpu_bytes -= 64;  // (buf counted o before it failed)
        } else {
          gpu_bytes -= bytes;
        }
        throw;
      }
      zrt::oom_throws = was;
    }
    double best = 1e30;
    // (4 sub-groups per hardware thread slot, so every slot has work; at least 64 work-groups)
    const size_t groups = std::max<size_t>(64, (size_t)std::max<uint32_t>(zrt::hw_threads(), 1024) * 4 / 16);
    int n = (int)(bytes / 4), per_item = 1024;  // (the strips: 1024 uints a lane, 64 KB a sub-group)
    for (int way = 0; way < 2; ++way) {
      cl_kernel kk = way == 0 ? k : ks;
      for (int r = 0; r < 6; ++r) {
        if (way == 0) set_args(kk, 0, b, o, n);
        else set_args(kk, 0, b, o, per_item);
        size_t gws[1] = {way == 0 ? groups * 256 : bytes / 4 / per_item}, lws[1] = {256};
        clFinish(cl_.queue);
        const auto t0 = std::chrono::steady_clock::now();
        run("read_gbs", kk, 1, gws, lws);
        clFinish(cl_.queue);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r > 0) best = std::min(best, ms);  // (the first: warm-up)
      }
    }
    free_buf(b);
    free_buf(o);
    clReleaseKernel(k);  // (before its module goes, in release_all)
    clReleaseKernel(ks);
    // (a discrete card's own memory reads 186 GB/s or more (the A380 and up): a figure below 64 is a buffer the driver
    //  put in system memory without saying so, PCIe's speed timed. The room check above does not catch every case:
    //  hansong80's A770 under Windows with the 35B's 14.6 GiB of buffers read "12 GB/s", the probe 404, #45. No figure)
    const double gbs = bytes / 1e6 / best;
    if (!zrt::integrated() && gbs < 64)
      throw std::runtime_error("read_gbs: the buffer was placed in system memory (" + std::to_string((int)gbs) + " GB/s)");
    return gbs;
  }
  // this GPU's int8 peak in TOPS (--prof's share for a GEMM): {DP4a on the vector engines, XMX (0 where there is none)},
  // measured once per device and driver with bench/gpu_bench.cpp's probes (one instruction's chains repeated, every
  // thread slot filled) and kept in the data folder's int8_peak.txt ("device|driver<TAB>dp4a<TAB>xmx" a line), so a
  // later run reads it instead. A probe that does not build or run: 0 (no share printed). Logging only.
  // (audit 2026-11-30 #2: a line is used only when it parses whole, the newest of its key wins, and a new measurement
  //  rewrites the file with that key's old lines left out, in one write renamed into place, so a killed process or
  //  two at once leave no cut or mixed line and the file does not grow. Not kept: a 0 XMX figure where the driver
  //  offers XMX, and a probe taken while other GPU processes ran (peaks_keep, runz's warn_gpu_neighbours))
  static inline bool peaks_keep = true;
  // one cache line "device|driver<TAB>dp4a<TAB>xmx": true and its key and figures when it parses whole
  static bool int8_line(const std::string& line, std::string& key, std::pair<double, double>& v) {
    const size_t t1 = line.find('\t'), t2 = t1 == std::string::npos ? t1 : line.find('\t', t1 + 1);
    if (t1 == 0 || t2 == std::string::npos || line.find('\t', t2 + 1) != std::string::npos) return false;
    char* end = nullptr;
    const std::string a = line.substr(t1 + 1, t2 - t1 - 1), b = line.substr(t2 + 1);
    if (a.empty() || b.empty()) return false;
    v.first = strtod(a.c_str(), &end);
    if (*end) return false;
    v.second = strtod(b.c_str(), &end);
    if (*end || !(v.first > 0) || !(v.second >= 0) || v.first > 1e4 || v.second > 1e5) return false;
    key = line.substr(0, t1);
    return true;
  }
  std::pair<double, double> int8_tops() {
    static std::mutex mu;
    std::lock_guard<std::mutex> g(mu);
    static std::map<std::string, std::pair<double, double>> known;
    if (auto it = known.find(cl_.device_id); it != known.end()) return it->second;
    const std::filesystem::path path = app_dir() / "int8_peak.txt";
    std::vector<std::string> others;  // (the file's whole lines of other keys, kept as they are on a rewrite)
    {
      std::ifstream f(path);
      std::string line, key;
      std::pair<double, double> v, mine{0, 0};
      bool have = false;
      while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!int8_line(line, key, v)) continue;  // (a cut or foreign line: dropped on the next rewrite)
        if (key != cl_.device_id) { others.push_back(line); continue; }
        mine = v, have = true;  // (the newest wins)
      }
      // (an XMX figure of 0 where the driver offers XMX, from a run with ARC_NO_XMX=1 or a probe that failed, is
      //  measured again rather than used)
      if (have && (mine.second > 0 || !cl_.xmx)) return known[cl_.device_id] = mine;
    }
    static const char* src = R"CLC(
#if defined(K_I8_16)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void probe(__global const int* x, int iters, __global int* out) {
  const int l = get_sub_group_local_id();
  const short8 a = as_short8(vload4(0, x + 4 * l));
  const int8 b = vload8(0, x + 64 + 8 * l);
  int8 c[8];
  for (int i = 0; i < 8; ++i) c[i] = (int8)(i);
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = intel_sub_group_i8_i8_matrix_mad_k32(a, b, c[i]);
  }
  int s = 0;
  for (int i = 0; i < 8; ++i) s += c[i].s0 ^ c[i].s1 ^ c[i].s2 ^ c[i].s3 ^ c[i].s4 ^ c[i].s5 ^ c[i].s6 ^ c[i].s7;
  if (s == 0x7f3e9a15) out[get_global_id(0)] = s;
}
#elif defined(K_I8_8)
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void probe(__global const int* x, int iters, __global int* out) {
  const int l = get_sub_group_local_id();
  const int8 a = vload8(0, x + 8 * l), b = vload8(0, x + 64 + 8 * l);
  int8 c[8];
  for (int i = 0; i < 8; ++i) c[i] = (int8)(i);
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = intel_sub_group_i8_i8_matrix_mad_k32(a, b, c[i]);
  }
  int s = 0;
  for (int i = 0; i < 8; ++i) s += c[i].s0 ^ c[i].s1 ^ c[i].s2 ^ c[i].s3 ^ c[i].s4 ^ c[i].s5 ^ c[i].s6 ^ c[i].s7;
  if (s == 0x7f3e9a15) out[get_global_id(0)] = s;
}
#else
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void probe(__global const int* x, int iters, __global int* out) {
  const int l = get_sub_group_local_id();
  const int a = x[l], b = x[64 + l];
  int c[16];
  for (int i = 0; i < 16; ++i) c[i] = i;
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < 16; ++i) c[i] = dot_acc_sat_4x8packed_ss_int(a + i, b, c[i]);
  }
  int s = 0;
  for (int i = 0; i < 16; ++i) s ^= c[i];
  if (s == 0x7f3e9a15) out[get_global_id(0)] = s;
}
#endif
)CLC";
    // (gpu_bench's grid: 4 sub-groups a work-group, two work-groups per hardware thread slot, at least 256)
    const size_t groups = std::max<size_t>(256, (size_t)zrt::hw_threads() * 2);
    const int iters = 2048;
    std::vector<int> host(256);
    for (int i = 0; i < 256; ++i) host[i] = (int)((0x01020304u * (uint32_t)(i + 1)) ^ 0x5a5a5a5au) & 0x3f3f3f3f;
    cl_mem bx = nullptr, bo = nullptr;
    const bool was = zrt::oom_throws;
    zrt::oom_throws = true;
    try {
      bx = buf(host.size() * 4);
      bo = buf(groups * 64 * 4);
    } catch (...) {
      zrt::oom_throws = was;
      if (bx) free_buf(bx);
      return {0, 0};  // (no room: not measured, not kept)
    }
    zrt::oom_throws = was;
    clEnqueueWriteBuffer(cl_.queue, bx, CL_TRUE, 0, host.size() * 4, host.data(), 0, nullptr, nullptr);
    // one probe's TOPS: groups x 4 sub-groups, each step `chains` instructions of ops_per_step operations
    auto probe = [&](const std::string& def, int lanes, int chains, double ops_per_step) -> double {
      const bool soft = cl_.soft_fail;
      cl_.soft_fail = true;
      double tops = 0;
      cl_program p = nullptr;
      cl_kernel k = nullptr;
      try {
        p = cl_.build(src, "-cl-std=CL3.0" + def);
        k = cl_.kernel(p, "probe");
        double best = 1e30;
        for (int r = 0; r < 6; ++r) {
          set_args(k, 0, bx, iters, bo);
          size_t gws[1] = {groups * 4 * lanes}, lws[1] = {(size_t)(4 * lanes)};
          clFinish(cl_.queue);
          const auto t0 = std::chrono::steady_clock::now();
          run("int8_peak", k, 1, gws, lws);
          clFinish(cl_.queue);
          const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          if (r > 0) best = std::min(best, s);  // (the first: warm-up)
        }
        tops = (double)groups * 4 * ops_per_step * chains * iters / best / 1e12;
      } catch (const std::exception&) {
        tops = 0;
      }
      cl_.soft_fail = soft;
      if (k) clReleaseKernel(k);
      if (p) progs_.push_back(p);  // (released with the others, release_all)
      return tops;
    };
    const int L = cl_.sg8 ? 8 : 16;  // (DPAS: 8 lanes on Alchemist and the 140T, 16 on Xe2 / Xe3)
    const double dp4a = probe("", 16, 16, 2.0 * 4 * 16);
    const double xmx = cl_.xmx ? probe(L == 8 ? " -DK_I8_8" : " -DK_I8_16", L, 8, 2.0 * 8 * L * 32) : 0;
    free_buf(bx);
    free_buf(bo);
    const std::pair<double, double> v{dp4a, xmx};
    known[cl_.device_id] = v;
    if (dp4a > 0 && (xmx > 0 || !cl_.xmx) && peaks_keep) {  // (kept only when measured whole on an idle GPU)
      char nums[64];
      snprintf(nums, sizeof nums, "\t%.3f\t%.3f\n", dp4a, xmx);
      std::string all;
      for (const std::string& l : others) all += l + "\n";
      all += cl_.device_id + nums;
      const std::filesystem::path tmp = kcache_tmp(path);
      std::error_code ec;
      bool ok = false;
      {
        std::ofstream o(tmp, std::ios::binary);
        o.write(all.data(), (std::streamsize)all.size());  // (one write: no line of another process in between)
        o.close();
        ok = !o.fail();
      }
      if (ok) std::filesystem::rename(tmp, path, ec);
      if (!ok || ec) std::filesystem::remove(tmp, ec);  // (not kept: measured again next time)
    }
    return v;
  }
  // this GPU's f32 peak in TFLOPS (--prof's share for the float kernels: attention, the HC / f32 GEMMs), measured once
  // per device in a process: chains of f32 multiply-adds, 2 operations each, every thread slot filled, as int8_tops'
  // DP4a probe. 0 when it does not build or run (no share printed). Logging only
  double f32_tflops() {
    static std::mutex mu;
    std::lock_guard<std::mutex> g(mu);
    static std::map<std::string, double> known;
    if (auto it = known.find(cl_.device_id); it != known.end()) return it->second;
    static const char* src = R"CLC(
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void probe(__global const float* x, int iters, __global float* out) {
  const int l = get_sub_group_local_id();
  const float a = x[l], b = x[16 + l];
  float c[16];
  for (int i = 0; i < 16; ++i) c[i] = (float)i * 0.001f;
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < 16; ++i) c[i] = fma(a, c[i], b);
  }
  float s = 0;
  for (int i = 0; i < 16; ++i) s += c[i];
  if (s == 1234.5f) out[get_global_id(0)] = s;
}
)CLC";
    const size_t groups = std::max<size_t>(256, (size_t)zrt::hw_threads() * 2);
    const int iters = 2048;
    std::vector<float> host(32);
    for (int i = 0; i < 32; ++i) host[i] = i < 16 ? 0.999f : 0.0001f * (float)(i - 15);
    cl_mem bx = nullptr, bo = nullptr;
    const bool was = zrt::oom_throws;
    zrt::oom_throws = true;
    try {
      bx = buf(host.size() * 4);
      bo = buf(groups * 64 * 4);
    } catch (...) {
      zrt::oom_throws = was;
      if (bx) free_buf(bx);
      return 0;
    }
    zrt::oom_throws = was;
    clEnqueueWriteBuffer(cl_.queue, bx, CL_TRUE, 0, host.size() * 4, host.data(), 0, nullptr, nullptr);
    const bool soft = cl_.soft_fail;
    cl_.soft_fail = true;
    double tf = 0;
    cl_program p = nullptr;
    cl_kernel k = nullptr;
    try {
      p = cl_.build(src, "-cl-std=CL3.0");
      k = cl_.kernel(p, "probe");
      double best = 1e30;
      for (int r = 0; r < 6; ++r) {
        set_args(k, 0, bx, iters, bo);
        size_t gws[1] = {groups * 64}, lws[1] = {64};
        clFinish(cl_.queue);
        const auto t0 = std::chrono::steady_clock::now();
        run("f32_peak", k, 1, gws, lws);
        clFinish(cl_.queue);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (r > 0) best = std::min(best, s);  // (the first: warm-up)
      }
      tf = (double)groups * 64 * 16 * 2.0 * iters / best / 1e12;
    } catch (const std::exception&) {
      tf = 0;
    }
    cl_.soft_fail = soft;
    if (k) clReleaseKernel(k);
    if (p) progs_.push_back(p);
    free_buf(bx);
    free_buf(bo);
    return known[cl_.device_id] = tf;
  }
  static uint64_t raw_bytes(const GpuWeight& w) {
    return (uint64_t)w.N * (w.K / 256) * (w.type == kHcQ8S ? 320 : gguf_sb_bytes(w.type));
  }
  std::map<std::string, double> prof_ms;
  std::map<std::string, int> prof_n;
  // (--prof / --prof-gen: the kernels each row's launches ran, by their build names: runz prints them with ARC_GRF set,
  //  so bench/gpu_sweep -Grf can write a per-kernel ARC_GRF list from the rows; profiling only)
  std::map<std::string, std::set<std::string>> prof_kn;
  // (--prof / --prof-gen: per kernel name the bytes its launches read and wrote, and their integer operations, summed
  //  over the launches whose code knows them (launch_bytes); prof_nb: how many of its launches did. A kernel none of
  //  whose launches knows them is "-" in the table: its bytes are not guessed)
  // (prof_ops: the int8 operations that ran on DP4a; prof_ops_x: on XMX. Each share is against its own engine's peak,
  //  so a kernel name whose launches took either (the 140T preset's GEMMs that pt does not take) is measured right)
  // (2026-12-08, docs/kernel-limits.md: prof_ops_f, the float operations on the vector engines (f32 / f16 multiply-adds
  //  counted as 2), against the f32 peak; prof_ops_h, f16 products on XMX, against half the XMX int8 peak)
  std::map<std::string, double> prof_bytes, prof_ops, prof_ops_x, prof_ops_f, prof_ops_h;
  std::map<std::string, int> prof_nb;
  // the next launch's bytes read + written and its int8 operations (2 x M x N x K for a GEMM; 0 for others) and whether
  // they run on XMX, set by the code that knows its shapes just before run(), which takes them for the profile and
  // ARC_GEMM_PLAN's line and clears them. Logging only: no launch depends on them
  // (lb_kind_: 0 int8 (DP4a, or XMX with lb_xmx_), 1 float on the vector engines, 2 f16 on XMX; launch_flops)
  uint64_t lb_bytes_ = 0, lb_ops_ = 0;
  bool lb_xmx_ = false;
  uint8_t lb_kind_ = 0;
  void launch_bytes(uint64_t bytes, uint64_t ops = 0, bool xmx = false) {
    lb_bytes_ = bytes, lb_ops_ = ops, lb_xmx_ = xmx, lb_kind_ = 0;
  }
  // (a float launch's bytes and floating-point operations: on the vector engines, or f16 products on XMX (f16_xmx))
  void launch_flops(uint64_t bytes, uint64_t flops, bool f16_xmx = false) {
    lb_bytes_ = bytes, lb_ops_ = flops, lb_xmx_ = f16_xmx, lb_kind_ = f16_xmx ? 2 : 1;
  }
  // (--prof-gen of a drafted generation: each launch also under the part of the step it belongs to, so a kernel the
  //  drafter and the verification pass share can be told apart; prof_ms and the others above keep their names and sums.
  //  kDraft: mtp_draft and every pass of the MTP block (its rows of accepted drafts, its upkeep in a plain step))
  enum ProfPart : uint8_t { kPlain, kDraft, kVerify, kSettle, kProfParts };
  struct PartStat { double ms = 0, bytes = 0; int n = 0, nb = 0; };  // (nb: the launches whose bytes are known)
  std::map<std::string, std::array<PartStat, kProfParts>> prof_parts;
  uint8_t prof_part_ = kPlain;
  struct PartScope {
    uint8_t &p, was;
    PartScope(Engine& e, ProfPart q) : p(e.prof_part_), was(e.prof_part_) { p = q; }
    ~PartScope() { p = was; }
    PartScope(const PartScope&) = delete;
    PartScope& operator=(const PartScope&) = delete;
  };
  // (--prof / --prof-gen: the experts' launches also by weight type and matrix, "IQ4_NL up": a model mixes types whose
  //  forms run at very different rates, which a kernel's one row hides. Set just before run(), as launch_bytes)
  std::string lb_tag_;
  std::map<std::string, PartStat> prof_tags;      // ("moe_gateup | IQ4_NL up")
  std::map<std::string, double> prof_tag_ops;     // (its int8 operations)
  std::map<std::string, bool> prof_tag_x;         // (on XMX)
  void launch_tag(uint32_t type, const char* part) {
    if (profile) lb_tag_ = std::string(ggml_type_name(type)) + " " + part;
  }
  // (--prof only: the current MoE chunk's slots per expert, engine_moe.h; empty when not profiling or not known)
  std::vector<int> prof_cnt_;
  void prof_clear() {
    prof_ms.clear(), prof_n.clear(), prof_bytes.clear(), prof_ops.clear(), prof_ops_x.clear(), prof_nb.clear();
    prof_ops_f.clear(), prof_ops_h.clear(), prof_parts.clear();
    prof_tags.clear(), prof_tag_ops.clear(), prof_tag_x.clear();
  }
  // (runz's --prof on a tensor split: a shard's pending events into prof_ms, on its own GPU (zrt::cur set by the caller);
  //  the shards' passes do not collect them themselves)
  void collect_profile_pub() { collect_profile(); }
  size_t gpu_bytes = 0;
  size_t left_out_bytes = 0;  // (the model's matrices EngineOptions::no_weights left out, engine_load.h: gemm_check's load line)
  double load_ms = 0;

  Engine(const std::string& path, const EngineOptions& o) : opt(o), f_(path), path_(path) {
    plan_dev_ = &zrt::D();  // (this engine's GPU: the caller set zrt::cur to it; ARC_GEMM_PLAN's memory line)
    dev_bytes0_ = (double)plan_dev_->device_bytes.load();  // (what other engines on this GPU hold: w8_part_auto)
    // (the RAM available before this engine's own allocations, for an iGPU's share on Linux: runz and the tools; the
    //  server notes it before each model's load, its catalog's plans included, and that figure is kept)
    if (ram_at_load() == 0) note_ram_available();
    // (a constructor that throws runs no destructor: what init() made on the GPU so far is freed here, or a failed
    //  model switch in the server would keep it until the process ends)
    try {
      init(o);
    } catch (...) {
      try {
        release_all();
      } catch (...) {  // (a split model's GPU wait that gave up while freeing: the first error is the one to report)
      }
      throw;
    }
    plan_fwd_ = true;  // (ARC_GEMM_PLAN=1: the launches from here on are passes', the ones before the load's)
    if (!opt.dry) plan_ckpt_cap();  // (the prompt checkpoints' RAM, once the load's own is taken: engine_slots.h)
  }

  // Frees everything on the GPU (the server switches models in one process).
  ~Engine() {
    if (ple_ahead_.valid()) ple_ahead_.wait();  // (it reads the model's mapping)
    plan_summary();  // (ARC_GEMM_PLAN=1: the model's routes and fused forms, zero/gemm_plan.h)
    release_all();
  }
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

 private:
  void release_all() {
    if (zrt::D().cl) clFinish(cl_.queue);  // (init may have failed before the runtime existed: nothing to wait for)
    // (a split model's pipelined sums, ARC_TP_PIPE: copies still queued after a failure read tp_h_ and host memory;
    //  they drain once the compute list has: every wait of that list comes after its signal)
    if (zrt::D().cl_tp) zrt::list_wait(zrt::D().cl_tp);
    tpo_free();  // (ARC_TP_OVERLAP's sum thread and its lists, when it ran)
    if (npu_runs_) zlog::eprintf("ARC_NPU: %d NPU runs, %.0f ms waited for the NPU after the GPU's share\n", npu_runs_, npu_wait_ms_);
    npu_teardown();  // (ARC_NPU=1 only)
    for (auto& [m, p] : orig_ptrs_) m->ptr = p;  // (slots: each buffer object frees its own memory)
    for (auto& kv : kcache_) clReleaseKernel(kv.second);
    for (cl_kernel k : {k_tp_add_, k_tp_pack_, k_tp_moe_mask_, k_tp_moe_scatter_, k_tp_moe_tiles1_, k_tp_moe_combine_,
                        k_tp_half_, k_tp_rs_sum_, k_tp_rs_add_, k_tp_rs_add_r_})
      if (k) clReleaseKernel(k);
    k_tp_add_ = k_tp_pack_ = k_tp_moe_mask_ = k_tp_moe_scatter_ = k_tp_moe_tiles1_ = k_tp_moe_combine_ = nullptr;
    k_tp_half_ = k_tp_rs_sum_ = k_tp_rs_add_ = k_tp_rs_add_r_ = nullptr;
    for (cl_program p : progs_) clReleaseProgram(p);
    for (auto it = mems_.rbegin(); it != mems_.rend(); ++it)  // sub-buffers (created later) before their parents
      if (*it) clReleaseMemObject(*it);
    // (weights in host memory, plan_tight; the expert lists' and the CPU experts' host buffers: in this GPU's context)
    for (void* p : host_ptrs_) zrt::mem_free(zrt::C(), p);
    host_ptrs_.clear();
    xt_lists_h_ = xt_tab_h_ = nullptr;
    xh_host_ = nullptr, xh_tiles_ = nullptr, xh_il_.clear();  // (ARC_XHOST's lists, engine_stream.h)
    xcpu_in_ = nullptr;
    xcpu_y_ = nullptr;
    for (NwStage* s : {&nw_x_, &nw_ple_tok_, &nw_ple_emb_, &nw_ple_st_}) *s = NwStage{};  // (their staging: host_ptrs_)
    k_zfill_ = k_wcopy_ = nullptr;  // (released with kcache_ above)
    if (mtp_xbuf_) {  // (the MTP head's pinned experts; the expert cache's table row went with xc_ or goes after)
      zrt::mem_free(zrt::C(), mtp_xbuf_);
      zrt::D().device_bytes -= mtp_xbytes_;
      mtp_xbuf_ = nullptr;
    }
    if (cl_.queue) clReleaseCommandQueue(cl_.queue);
    if (cl_.ctx) clReleaseContext(cl_.ctx);
    dfl_close();  // (the DFlash2 drafter's mapped safetensors file)
    kcache_.clear();
    progs_.clear();
    mems_.clear();
    orig_ptrs_.clear();
  }
  // (2026-12-14, #194: Alchemist with the xe kernel driver runs a MoE model's kernels unbatched, ARC_BATCH 0. A770s on
  //  xe gained at 0 on MoE models (Qwen4 GSQ-RCO Q2_K_XL 52.1 -> 61.1 tok/s, Qwen3.6 35B-A3B 70.0 -> 82.5, Inkling 2
  //  Mini +2 %; no list size from 8 to 256 reached 0) and lost a little on the dense 27B (22.9 -> 22.6), which keeps
  //  64; i915 cards lost at 0 and keep 64. Set on every load, both ways (a server switches models), for this engine's
  //  own GPU; not by an engine beside the chat model (opt.side). ARC_BATCH set by hand still wins (batch_max))
  void batch_for_model() {
    if (opt.side) return;
    zrt::Dev& d = zrt::D();
    if (d.batch_gpu < 0) d.batch_gpu = d.batch_def;
    if (d.batch_gpu <= 0 || gemm_kind() != gemm::Kind::XeHPG || !zrt::kmd_xe(d.dev)) return;
    const bool moe = hp.moe || hp.n_expert > 0;
    d.batch_def = moe ? 0 : d.batch_gpu;
    zrt::sync_cl_order(d);
    if (zrt::batch_env() >= 0 || d.batch_said == d.batch_def) return;
    d.batch_said = d.batch_def;
    zlog::eprintf("inferzero: Alchemist on xe, a %s model: kernels %s (ARC_BATCH=%s to change it)\n",
                  moe ? "MoE" : "dense",
                  moe ? "appended one by one" : ("recorded in lists of up to " + std::to_string(d.batch_gpu)).c_str(),
                  moe ? "64" : "0");
  }
  void init(const EngineOptions& o) {
    npu_preinit();  // (ARC_NPU=1 only)
    if (!cl_.init(true)) throw std::runtime_error("OpenCL init failed");
    init_sysman_cap();
    ctx = (o.ctx + 15) / 16 * 16;
    adopt_mtp_file();  // (Flash Next's MTP head in a file of its own: before anything keeps a pointer into f_)
    load_hparams();
    batch_for_model();
    if (opt.no_weights && (hp.moe || hp.n_expert > 0)) opt.no_weights = false;  // (gemm_check's expert checks read the layers' own router and shared expert)
    // Flash Next precision includes attention: per-row int8 Q/K/V can amplify small errors through routing.
    if (hp.hc && (fn_precise() || fn_kv16())) opt.attn_int8 = false;
    // (Flash Next only: a qwen35 head borrowed from the base model, PR #68, has no QSA)
    // (mtp_own_: the model's own metadata already gave layer n_layer its ratio, load_hparams)
    if (mtp_ext_ && !mtp_own_ && mtp_file_->get_str("general.architecture") == "qwen4exp") {  // (its layer, il = n_layer: full attention, QSA with the file's compress ratio)
      hp.qsa_ratio.resize(hp.n_layer + 1, 0);
      const auto* cr = mtp_file_->get_ints("qwen4exp.attention.compress_ratios");
      if (cr && (int)cr->size() > hp.n_layer && f_.find("blk." + std::to_string(hp.n_layer) + ".indexer.k_proj.weight")) {
        const int r = (int)(*cr)[hp.n_layer];
        if (r > 0 && hp.n_qsa && r != hp.qsa_ratio[hp.full_attn_interval - 1])
          throw std::runtime_error("MTP head: its QSA block size differs from the model's");
        hp.qsa_ratio[hp.n_layer] = r;
        hp.n_qsa += r > 0;
      }
    }
    if (opt.tp_size > 1) tp_setup();  // (this shard's heads and columns: engine_tp_shard.h)
    // (MoE, Qwen3.6 35B: 1 and 2 drafts equally fast, 20.2 vs 20.3 tok/s; 1 keeps one DeltaNet state copy less)
    // (measured on inferzero, server answers at temperature 0, 2026-10-16: 35B 1 -> 3 drafts 23.9 -> 26.1 tok/s,
    //  4B 2 -> 3 22.9 -> 24.8; 9B 2 and 3 alike (15.8 / 15.6); 27B 3 = 5 = 7; Gemma's drafter unchanged at 2)
    if (!opt.dflash.empty()) opt.mtp = true;
    // (earlier layer-split stages keep mtp_block = false with no drafter so only pp_last() loads the MTP block)
    if (!opt.mtp_block && opt.dflash.empty() && pp_last()) {  // (no drafter to draft instead)
      if (opt.mtp) zlog::eprintf("inferzero: --draft dflash without a DFlash2 drafter: the MTP block drafts\n");
      opt.mtp_block = true;
    }
    if (!opt.dspark.empty() && !hp.inkling)  // (the DSpark drafter is Inkling 2's: loaded only there)
      LOG_WRN("--dspark: this model is not Inkling 2; the drafter is not loaded\n");
    if (opt.mtp_drafts <= 0) opt.mtp_drafts = !opt.dspark.empty() && hp.inkling ? dsp_drafts_default() : !opt.dflash.empty() ? 7 : xe2_mtp_drafts(mtp_block_drafts());
    auto t0 = std::chrono::steady_clock::now();
    plan_weights();
    stream_ = hp.moe_std && opt.stream_experts && !getenv("ARC_ZERO_NO_STREAM");
    if (f_.has("inferzero.package") && !stream_)  // (a package keeps its experts only in the expert file)
      throw std::runtime_error("this is an inferzero package: it runs with expert streaming only (no --no-stream)");
    if (stream_ && !opt.dry) {
      open_experts();
      xcpu_report();  // (#146: the MoE layers ARC_XCPU cannot take, named once)
    }
    // (streamed experts: 8192-token chunks, each chunk reads a layer's missing experts once and decodes them once;
    // Qwen3.6 35B at ctx 262K, chunk 2048 / 4096 / 8192: expert cache 83 / 81 / 77 %, 32K prompt 485 / 533 / 604
    // tok/s, 128K prompt 284 / 306 / 324, generation at 128K 13.0 / 12.8 / 12.6 tok/s)
    // (Flash Next: 2048, its residual is 4 streams wide)
    // (Gemma 4's two-pass mode: 2048 for streamed experts too. Its float K / V rings of the sliding layers hold the
    //  window + a chunk + 4096 rows, 4.1 GB at 8192 on the 26B, which left the expert cache at 39 %. 26B, ctx 16K,
    //  chunk 8192 / 4096 / 2048: expert cache 39 / 64 / 77 %, 4K prompt 216 / 184 / 217 tok/s, generation after a
    //  14K prompt 9.9 / 12.3 / 13.0 tok/s)
    plan_tight();  // (a dense model that nearly fills the GPU share: weights in host memory, smaller chunks and rings)
    // (DeepSeek-V4.1: 1024, its queries are 64 x 512 floats a row)
    // (resident weights: 512 on iGPUs, where it was tuned; 4096 on discrete cards of 12 GB or more since 2026-11-18,
    //  as the weights decoded just in time have: no decode per chunk, so a longer chunk only means fewer passes over
    //  them. An Arc A770's 4B 4K prompt 3,211-3,219 -> 3,594-3,598 tok/s (hansong80, issue #35); the laptop's 4B over
    //  2 x 4,096 tokens: the same perplexity, KL 0.00000 against chunk 512; +0.6 GiB of buffers, hence the 12 GB. A "12 GB" card
    //  reports ~11.3 GiB (a B580: 11.33), so the line is 11 GiB; it was 12 GiB until the self audit of 2026-11-19, which
    //  left the 12 GB cards at 512)
    const bool res_long = !zrt::integrated() && zrt::D().global_mem >= (11ull << 30);
    // (2026-11-20, the user: "i want to chunk size to keep it at 4096 so no bigger chunk size": 4096 the streamed MoE
    //  models' chunk and the ceiling. Flash Next 2048 -> 4096 where the GPU has 15 GiB or more: a Pro B70's 4K / 16K
    //  prompt 1,150 / 1,110 -> 1,257 / 1,216 tok/s (+9 %), its expert cache 23.35 -> 22.53 GiB (joshdev-de, issue #27);
    //  the laptop's 4K 156 -> 164, generation after 5.3 -> 5.8; KL against f32 on 3,584 tokens the same at both (default
    //  0.00894, precise 0.00583). The other streamed MoE models 8192 -> 4096 (the laptop's 35B at 32K: 604 -> 533 tok/s in
    //  QUEUE 19.4's sweep, its cache 77 -> 81 %). Gemma 4 keeps 2048 (its 4096 measured slower above))
    // (discrete cards from 20 GiB since 2026-11-20, the user: "keep the faster one". An A770 16 GB (skipzx-lab, #57,
    //  Linux, 150 W): 4096 against 2048 the prompt only +3-6 % (16K 517 -> 535 tok/s) but generation after it 15.1 / 15.2
    //  -> 13.3 / 12.8 tok/s at 16K / 32K (-12-16 %), its expert cache 16 -> 14 %; a B60 24 GB: prompt +10 %, generation
    //  -2 %. So 16 GB cards (A770, Pro B50, the B580's 12) keep 2048; iGPUs keep the 15 GiB line, as measured on the
    //  laptop above)
    // (a split model keeps 4096 on any card, since 2026-11-20: hansong80's two A770s 16 GB (#45, .20.03), Flash Next
    //  IQ3_S at 2048 / 4096, prompt 465.9 / 466.3 -> 527.0 / 528.3 tok/s (+13 %), generation 12.17 / 12.76 -> 13.13 /
    //  13.43 (+5 %): a chunk's sums go through the split, 192 at 2048 against 96 at 4096, so the smaller chunk pays them
    //  twice; one card has none, and 2048 wins there. The user's "keep the faster one")
    const bool fn_4k = o.tp_size > 1 || zrt::D().global_mem >= (zrt::integrated() ? (15ull << 30) : (20ull << 30));
    // (the user, 2026-11-20: "Yes, 4096 for all", then "gemma4 2048 then": a MoE model with every expert on the GPU
    //  (the 35B-A3B on a B60 / B70) 2048 -> 4096 too, Gemma 4 2048 either way)
    max_chunk = o.chunk > 0 ? o.chunk : hp.ds41 ? 1024 : hp.inkling ? ink_chunk_default() : stream_ ? (hp.gemma ? 2048 : hp.hc ? (fn_4k ? 4096 : 2048) : 4096) : hp.moe ? (hp.gemma ? 2048 : 4096) : tight_ ? (small_plan_ ? small_chunk_ : 1024) : (w8_resident && !res_long ? 512 : 4096);
    max_chunk = (std::max(max_chunk, o.min_chunk) + 127) / 128 * 128;
    q2_init();
    // (also in a dry run, --ctx auto's memory plan: H8's buffers and the float copy in aq_ are counted then; self audit
    //  2026-11-08, ~0.35 GB on the 27B)
    p140_ = p140_wanted();  // (the Arc 140T preset, zero/xe2/engine_xe2.h: it needs H8)
    if (!p140_ && p140_off_resident() && !opt.dry)  // (why it is off where it would apply: issue #35, an A770's 4B)
      zlog::eprintf("inferzero: XMX + H8 preset off: the decoded weights fit and stay resident (--budget %.0f GB); "
                    "--budget 0 decodes them just in time and turns it on\n", opt.w8_budget_gb);
    h8_auto_ = !p140_ && h8_auto_wanted();  // (H8 by default on discrete cards: zero/xe2/engine_xe2.h)
    // (replay, the generation steps from recorded mutable command lists, was removed on 2026-12-05 (the user): neutral
    //  or slower than the immediate list on every card measured. A user's ARC_REPLAY gets one line, not silence;
    //  ARC_REPLAY_PROBE, named in the 2026.12.05.03 notes, points to ARC_LAUNCH_STATS, which keeps its measurement)
    if (getenv("ARC_REPLAY")) {
      static std::once_flag said;
      std::call_once(said, [] {
        zlog::eprintf("inferzero: ARC_REPLAY: replay was removed on 2026-12-05 (it measured slower than the immediate "
                      "list); ignored\n");
      });
    }
    if (getenv("ARC_REPLAY_PROBE")) {
      static std::once_flag said;
      std::call_once(said, [] {
        zlog::eprintf("inferzero: ARC_REPLAY_PROBE: replay was removed on 2026-12-05; ignored (ARC_LAUNCH_STATS=1 "
                      "gives its GPU idle time after host waits)\n");
      });
    }
    h8_dp4a_ = !p140_ && !h8_auto_ && h8_dp4a_wanted();  // (every prompt chunk on iGPUs without XMX: engine_xe2.h)
    h8p_ = !p140_ && !h8_auto_ && h8p_wanted();  // (ARC_H8_DENSE, some products of a MoE model: engine_xe2.h)
    h8_init();  // (H8 prompt GEMMs, ARC_H8=1: zero/engine_h8.h; after q2_init, before alloc_buffers)
    p140_ = p140_ && h8_;
    h8p_ = h8p_ && h8_;
    if (!opt.dry) build_kernels();
    // (8-lane GPUs, Arrow Lake H / Arc 140T: XMX only with ARC_XMX_FORCE=1. A 140T, issue #5, 2026-11-07: gemm_x8 right
    //  bit for bit on real DPAS, but the 27B's 2K prompt 114-120 tok/s against 180 on DP4a, GEMMs 1.6x slower, while
    //  the start-time speed check on its small shape had picked XMX. Off, the GPU runs as with ARC_NO_XMX)
    //  (discrete cards with 8-lane DPAS, the Alchemist A-series: XMX checked, then timed on a model-sized GEMM in
    //  xmx_check as an iGPU is; no one has measured gemm_x8 on one. Self audit 2026-11-08: the gate had caught them too)
    if (!opt.dry) gemm_self_check();  // (W3: the DP4a GEMM against the CPU, a bad driver; zero/engine_setup.h)
    const bool xmx_force = getenv("ARC_XMX_FORCE") && atoi(getenv("ARC_XMX_FORCE")) != 0;
    const bool sg8_igpu = cl_.sg8 && zrt::integrated();
    if (!opt.dry && cl_.xmx && sg8_igpu && !xmx_force && !p140_ && !getenv("ARC_XMX_TRY")) {
      if (first_for_device("xmx_off8"))
        zlog::eprintf("inferzero: XMX off on this 8-lane GPU (slower than DP4a on a 140T); ARC_XMX_FORCE=1 to try it\n");
    }
    if (!opt.dry && ((cl_.xmx && (!sg8_igpu || xmx_force || p140_)) || getenv("ARC_XMX_TRY"))) {  // (ARC_XMX_TRY=1: the check on any GPU, tests)
      // (the switches of zero/xe2/engine_xe2.h, before the check so it covers them: every GPU that offers XMX, discrete
      // or integrated; a GPU without it, as the 125H, never comes here)
      xe2_ = true;
      // (once per kind of GPU (cl_.device_id: its name and driver) in a process: a tensor split's GPUs are all one
      //  device (ClRt::open_devices), and 4 B60s loaded in 8.7-14.9 s with each shard checking again. Once per
      //  process before the audit of 2026-11-23 (the Researcher): a layer split of unlike cards (a B60 + an A770, #57)
      //  gave the second card the first one's results, the A770 the B60's 2D block loads, its own XMX kernels unchecked)
      // (and the expert tiles' own results, 2026-12-14: only the engine that ran the check had them, so the next one in
      //  the process (a model loaded again, a split's second shard) kept the defaults: the Q8_0 form's tiles on DP4a
      //  where XMX had passed, and the opt-in 8-lane tiles on XMX where they had failed)
      struct XmxKnown { int xmx = -1, x2d = 0, slow = 0; bool q8 = false, situ = false, x8 = true, xw8 = true; };
      static std::mutex xmx_mu;
      static std::map<std::string, XmxKnown> xmx_by_dev;
      XmxKnown got;
      {
        std::lock_guard<std::mutex> g(xmx_mu);
        // (keyed by the 140T preset too, 2026-12-02, table B finding 1: xmx_check skips its speed check when p140_ is on,
        //  so on a 140T the first model of a server decided XMX for every later model, with or without the speed check)
        // (and by whether the MoE tiles were checked, xmx_check_moe: a dense model's result does not vouch for them)
        XmxKnown& kn = xmx_by_dev[cl_.device_id + (p140_ ? "|p140" : "") + (xmx_check_moe() ? "|moe" : "") +
                                   (hp.inkling ? "|situ" : "")];  // (Inkling's own tile form)
        if (kn.xmx < 0) {
          int& xmx_known = kn.xmx;
          int& x2d_known = kn.x2d;
          int& slow_known = kn.slow;
          // (zero/xe2/engine_xe2.h: the check with the 2D block loads first, where they are wanted; a build that fails
          //  or differs leaves them out and checks again, so XMX itself is not lost to them)
          x2d_ = x2d_wanted();
          xmx_known = xmx_check() ? 1 : 0;
          if (x2d_ && !xmx_known && !xmx_slow_) {
            zlog::eprintf("inferzero: 2D block loads (ARC_GEMM_2D) do not build or differ: not used\n");
            x2d_ = false;
            xmx_known = xmx_check() ? 1 : 0;
          }
          x2d_known = x2d_ && xmx_known ? 1 : 0;
          slow_known = xmx_slow_ ? 1 : 0;
          kn.q8 = moe_q8_xmx_ok_, kn.situ = moe_situ_xmx_ok_, kn.x8 = moe_x8_ok_, kn.xw8 = moe_xw8_ok_;
          if (xmx_known) zlog::eprintf("inferzero: XMX on for the prompt GEMMs (results checked against DP4a)%s\n",
                                 x2d_known ? ", with 2D block loads" : "");
        }
        got = kn;
      }
      xmx_ = got.xmx == 1;
      x2d_ = got.x2d == 1;
      moe_q8_xmx_ok_ = got.q8, moe_situ_xmx_ok_ = got.situ, moe_x8_ok_ = got.x8, moe_xw8_ok_ = got.xw8;
      // (the XMX expert switches are skipped when XMX is off here: said, not silent (#45, skipzx-lab's A770, where the
      //  speed check picks DP4a for the 35B and ARC_MOE_X8 / ARC_MOE_RG_XMX did nothing without a word). Untested here)
      if (!xmx_ && !opt.dry && hp.n_expert > 0 && first_for_device("moe_xmx_unused")) {
        const bool x8 = cl_.sg8 && moe_x8_env(), xw8 = cl_.sg8 && moe_xw8_env();
        // (ARC_MOE_RG_XEMU: moe_rg's XMX form emulated and used whatever xmx_ is, so not this line's case. ARC_XMX_FORCE
        //  skips only the speed check: its hint only where that check chose DP4a. The Researcher's review of 1920822)
        const bool rg = getenv("ARC_MOE_RG_XMX") && atoi(getenv("ARC_MOE_RG_XMX")) != 0 && !rgx_emu();
        if (x8 || xw8 || rg) {
          std::string names;
          for (const auto& n : {std::make_pair(x8, "ARC_MOE_X8"), std::make_pair(xw8, "ARC_MOE_XW8"),
                                std::make_pair(rg, "ARC_MOE_RG_XMX")})
            if (n.first) names += std::string(names.empty() ? "" : " and ") + n.second;
          zlog::eprintf("inferzero: %s set but not used: XMX is off on this GPU (%s)\n", names.c_str(),
                        got.slow ? "the start-up speed check chose DP4a; ARC_XMX_FORCE=1 forces XMX, which also puts the "
                                   "dense prompt GEMMs on it, where the check found it slower"
                                 : "its kernels do not build or differ from DP4a");
        }
      }
      // (XMX slower than DP4a in the speed check of an iGPU: the GPU's own defaults, as on one without XMX)
      if (got.slow) xe2_ = false;
    }
    // (ARC_MOE_XW8=1 on an 8-lane iGPU whose XMX stays off (a 140T without ARC_XMX_FORCE or its preset; p140_wanted
    //  leaves MoE models out): moe_xw8's tiles checked alone (xmx_check mode 2) and used by themselves, the dense
    //  GEMMs on DP4a as before. Once per kind of GPU in a process. The Researcher's review of 365ef767)
    // (ARC_MOE_XW8_TEST=2 / 3, a test on an 8-lane iGPU without XMX (the 125H): this path with the DPAS emulated, right
    //  / wrong, as ARC_XMX_TRY=2 / 3 are for the rest, which they would turn on)
    moe_xw8_solo_ = false;
    if (!opt.dry && (cl_.xmx || moe_xw8_test() != 0) && sg8_igpu && !xmx_ && moe_xw8_env() && hp.n_expert > 0) {
      static std::mutex solo_mu;
      static std::map<std::string, bool> solo_by_dev;
      std::lock_guard<std::mutex> g(solo_mu);
      auto it = solo_by_dev.find(cl_.device_id);
      if (it == solo_by_dev.end()) it = solo_by_dev.emplace(cl_.device_id, (xmx_check(2), moe_xw8_ok_)).first;
      moe_xw8_ok_ = it->second;
      moe_xw8_solo_ = it->second;
    }
    // (the H8 kernels this engine runs, checked against DP4a apart from the rest of XMX and kept per kind of check, not
    //  once per process: a server that loads the 35B (no H8) and then the 27B (H8 + 4 column groups) checks those then;
    //  a failing H8 kernel turns H8 off, not XMX. Self audit 2026-11-08)
    if (!opt.dry && xmx_ && h8_) {
      static std::mutex h8_mu;
      static std::map<std::string, bool> h8_known;
      // (with the GPU's kind: a 140T and an A770, or a B70 and a B60, in one process share no check; audit 2026-11-23)
      const std::string key = cl_.device_id + "|" + std::to_string(h8_qtype()) + "|cg" + std::to_string(h8_cg_for(64)) + (p140_ ? "|140t" : "") +
                              (h8_env() ? "|env" : "") + (x2d_ ? "|2d" : "");
      std::lock_guard<std::mutex> g(h8_mu);
      auto it = h8_known.find(key);
      if (it == h8_known.end()) it = h8_known.emplace(key, xmx_check(1)).first;
      if (!it->second) {
        zlog::eprintf("inferzero: the H8 XMX kernels differ from DP4a or do not build: H8 off, XMX kept (please report)\n");
        p140_ = false;
        h8_auto_ = false;
        h8_ = false;
      }
    }
    // (not in a dry run: there XMX is never checked (xmx_ stays false), and --ctx auto's plan must still count H8's
    //  buffers the real load will have; audit 2026-11-17, the B390 / Lunar Lake default made it matter on shared memory)
    if (p140_ && !xmx_ && !opt.dry) {  // (its kernels did not build or differ: the plain DP4a path, and H8 only if asked for)
      p140_ = false;
      if (!h8_env()) h8_ = false;
    }
    if (h8_auto_ && !xmx_ && !opt.dry) {  // (the discrete default needs XMX: H8 on DP4a is not what was measured)
      h8_auto_ = false;
      if (!h8_env()) h8_ = false;
    }
    // (H8 turned off by a check above after build_kernels: its float copy (h8f_off_, the -DH8F of the four quantization
    //  kernels) is not read by anything any more. Dropped, and the kernels built again without it, before
    //  alloc_buffers sizes aq_: ~0.35 GB of the 27B back, and one float write a value less. The int8 rows the GEMMs
    //  read are the same. Audit 2026-11-18)
    if (!h8_ && h8f_off_) {
      h8f_off_ = 0;
      h8f_defs_.clear();
      if (!opt.dry) build_kernels();
    }
    if (p140_ && first_for_device("p140")) {
      const bool res = p140_res_;
      zlog::eprintf("inferzero: XMX + H8 preset (Arc 140T, A-series): for prompt chunks of %d+ tokens, %s DP4a below "
                    "(ARC_140T=0: off)\n",
                    p140_min(res), res ? "resident" : "just-in-time");
    }
    if (!opt.dry) x16_init();  // (the f16 XMX prompt GEMM: zero/xe2/engine_xe2.h)
    if (!opt.dry) xw_init();   // (the H8R GEMM with wider XMX tiles: the 140T preset and discrete cards' H8 (h8_auto_), or ARC_GEMM_XW=1: zero/xe2/engine_xw.h)
    if (!opt.dry) h8p_init();  // (ARC_H8_DENSE, after the tile's check: the same file)
    if (!opt.dry && hp.ssm_nv > 0) gdnx_init();  // (the chunked DeltaNet on XMX, ARC_GDN_CHUNK=3: the same file)
    if (!opt.dry && hp.ssm_nv > 0) gdna_init();  // (its products made ahead, ARC_GDN_AHEAD: the same file)
    if (!opt.dry && k_attn_q8_) attnx_init();      // (the prompt attention on XMX, ARC_ATTN_XMX=1: the same file)
    if (!opt.dry && k_attn_q8_) attnfx_init();     // (the prompt attention as flash attention on XMX, ARC_ATTN_FX=1: the same file)
    {  // (the scripts' progress bar: the bytes of the tensors uploaded here, not the experts streamed from the SSD)
      // (kept on the host and read row by row: the token embedding when the model has its own output head, Gemma 4
      //  E2B / E4B's per-layer embeddings; E4B's bar stalled at ~60 % and jumped with them counted)
      const bool tied = !f_.find("output.weight");
      double total = 0;
      for (const GgufTensor& t : f_.tensors)
        if (!(stream_ && t.name.find("_exps.") != std::string::npos) && !(t.name == "token_embd.weight" && !tied) &&
            t.name != "per_layer_token_embd.weight")
          total += (double)t.nbytes;
      if (!opt.dry) loadp::begin(total);
      leave_out_ = opt.no_weights && !opt.dry;  // (the model's own matrices only: engine_load.h upload_padded)
      load_weights();
      leave_out_ = false;
      if (hc_rows_n_[0] + hc_rows_n_[1] + hc_rows_n_[2] + hc_rows_n_[3] + hc_rows_n_[4] && !opt.dry)
        LOG_INF("inferzero: HC mixer matrices: %d as Q8_0, %d as Q8 with Q6_K's scales, %d as BF16, %d as f32 "
                "(the Q8 forms by default; ARC_HC_Q8EXACT=0 would load f32)\n", hc_rows_n_[0], hc_rows_n_[1],
                hc_rows_n_[2], hc_rows_n_[3]);
      if (hc_rows_n_[4] && !opt.dry)
        LOG_INF("inferzero: %d HC mixer matrices requantized to Q8_0 (the Arc 140T / 130T refuses f32 mixer rows: "
                "they lost the GPU in hc_gemm_f32, #127)\n", hc_rows_n_[4]);
      if (ple_file_n_ && !opt.dry)
        LOG_INF("inferzero: %d PLE matrices as the file's own weights, not precise mode's f32 rows (the Arc 140T / "
                "130T: f32 rows lost the GPU in hc_gemm_f32, #127)\n", ple_file_n_);
      tp_loaded();  // (a split model: the host copies of its cut tensors freed)
      if (host_bytes_ && !opt.dry)
        zlog::eprintf("inferzero: %.2f GiB of the weights in host memory (outside the GPU share); prompt chunks of %d, "
                        "sliding-window rings of %d rows; their one-token GEMVs %s\n", host_bytes_ / 1073741824.0, max_chunk,
                std::min(ctx, (hp.n_swa + max_chunk + swa_margin() + 255) / 256 * 256), host_gemv_note().c_str());
      if (!opt.dry) loadp::step(loadp::st().what, total, total);
    }
    {
      const size_t g0 = gpu_bytes;
      alloc_buffers();
      mem_bufs_ = gpu_bytes - g0;
    }
    outch_init();  // (ARC_OUTCH=1: the matrices' columns, zero/engine_outch.h)
    kv_drift_check();  // (a tight model: plan_tight's KV estimate against what was allocated, engine_sessions.h)
    h8_e2e_check();  // (one H8 prompt GEMM replayed end to end on random rows, engine_h8.h)
    npu_setup();  // (ARC_NPU=1 only)
    if (opt.slots > 1 && hp.inkling) {  // (its 48 cache slots and conv states are not among a slot's state buffers)
      LOG_WRN("Inkling 2: --slots %d is not supported yet; one conversation slot\n", opt.slots);
      opt.slots = 1;
    }
    if (opt.slots > 1) add_slots(opt.slots);  // (before the expert cache takes what is left)
    w8_part_auto();  // (ARC_W8_PARTIAL_GB=auto: resident W8 in the room the context left, engine_load.h)
    if (xc_) {
      if (lm_late()) {  // (the segments' buffer, where the cache without it holds few enough of the experts)
        lm_share_ = expert_cache_share();
        by_chunk_ = lm_off_ = lm_share_ > kLayersShare;
        const size_t g0 = gpu_bytes;
        if (!lm_off_) alloc_lm_stream();
        mem_bufs_ += gpu_bytes - g0;
      }
      size_expert_cache();
    }
    note_load_memory();
    buffers_placement_check();  // (the model's own large buffers in system memory? #93, engine_stream.h)
    // (--ctx auto: room for an expert cache of 90 % of the experts, as far as what the weights and buffers leave
    //  allows with 128K tokens of context (32K until 18 Oct), or at least 3/4 of it. The context took the memory
    //  before (35B: 254K tokens and a 60 % cache: generation 33 / 19 instead of 43 / 23 tok/s, with pauses for the
    //  SSD); Flash Next, whose experts are 3x the GPU share, was left at the minimum context of 4096. Context sweep
    //  18 Oct (docs/speed-progress.md): 35B UD-IQ4_XS at 131K keeps 81 % of the experts and answers as fast as at
    //  64K; Flash Next loses 2-6 % from 32K to 131K.)
    if (stream_ && opt.dry) {
      // (ARC_TP_SIM: every shard or stage on this one GPU. =0 is off, as everywhere: until 2026-12-11 it counted here)
      const bool sim = getenv("ARC_TP_SIM") && atoi(getenv("ARC_TP_SIM")) != 0;
      const int parts = !sim ? 1 : tp_on() ? opt.tp_size : opt.pp_size > 1 ? opt.pp_size : 1;
      const double left = (double)device_mem() / parts - driver_slack() -
                          (double)gpu_bytes + (double)ctx_bytes(ctx) -
                          (double)snapshot_bytes() - (double)opt.stream_reserve;
      // (--slots N: 128K of context in all, each slot 128K / N; the floor of 3/4 only as far as it leaves every slot
      //  32K: with a plain floor Gemma 4 26B-A4B kept 8,192 tokens per slot, its sliding-window rings ~1.4 GB each.
      //  One slot: as before)
      const int ns = std::max(opt.slots, 1), per = (131072 / ns + 4095) / 4096 * 4096;
      auto ctx_all = [&](int c) { return (double)ctx_bytes(c) + (double)(ns - 1) * (double)slot_bytes(c); };
      // (Gemma 4 26B-A4B: a floor of 0.6, 128K instead of 49K: generation at 36K of depth 11.4 tok/s with 89 % of the
      //  experts cached (49K), 10.5 with 70 % (131K), 8.8 with 39 % (262K); the user ran 131K by hand. 2026-10-23)
      const double fl = hp.gemma ? 0.6 : 0.75;
      const double room = std::max(left - ctx_all(per), std::min(fl * left, left - ctx_all(kSlotCtxFloor)));
      // (a shard of a split MoE caches its own experts only, tpe_: stream_bytes_ counts every expert)
      const double mine = tp_on() && hp.n_expert > 0 && tpe_.second > tpe_.first
                              ? (double)(tpe_.second - tpe_.first) / hp.n_expert : 1.0;
      // (a layer split's stage, 2026-11-22, the user: "auto ctx should calculate largest ctx that can fit, user can
      //  override, there is where host ram as second tier acts": only the cache's floor, one layer's experts, so
      //  --ctx auto gives the largest context with everything on the GPUs; the load's cache then takes what is left,
      //  and the rest of the experts stream from the RAM tier. One GPU keeps the rule above)
      if (opt.pp_size > 1)
        gpu_bytes += (size_t)((double)stream_bytes_ / std::max<size_t>(1, layers_.size()));
      else
        gpu_bytes += (size_t)std::max(0.0, std::min(0.9 * mine * (double)stream_bytes_, room));
    }
    // (a dry shard: the split's sum buffers that the first pass allocates, tp_part_ f32, the f16 rows and the add
    //  buffer, about max_chunk x n_embd x 10 bytes; counted so --ctx auto leaves them room, review 2026-11-12)
    if (opt.dry && tp_on()) gpu_bytes += (size_t)max_chunk * (size_t)hp.n_embd * 10;
    mem_load_ = gpu_bytes;
    // (a layer split's stage: what its GPU holds, one line, so the trade a large context made is seen: the context,
    //  the expert cache's share of this stage's experts, the RAM tier and the weights kept in host memory)
    if (opt.pp_size > 1 && !opt.dry) {
      const double GiB = 1073741824.0;
      std::string x;
      if (xc_) {
        const double mine = (double)xc_->all_bytes();  // (this stage's experts, open_experts)
        char b[200];
        snprintf(b, sizeof b, ", expert cache %.2f GiB (%.0f %% of its experts), RAM tier %.1f GiB", xc_->cache_bytes / GiB,
                 mine > 0 ? 100.0 * std::min(1.0, xc_->cache_bytes / mine) : 0.0, xc_->st.ram_capacity() / GiB);
        x = b;
      }
      zlog::eprintf("inferzero: stage of layers %d-%d: %.2f GiB on its GPU, context %d tokens (%.2f GiB)%s%s\n",
                    std::max(0, opt.pp_begin), (opt.pp_end < 0 ? hp.n_layer : opt.pp_end) - 1, gpu_bytes / GiB, ctx,
                    ctx_bytes(ctx) / GiB, x.c_str(),
                    host_weight_bytes() ? (", " + std::to_string(host_weight_bytes() >> 20) + " MiB of weights in host memory").c_str() : "");
    }
    // the GGUF pages read while loading leave the working set (standby: Windows reuses them when it needs RAM)
    plat::trim_working_set();
    clFinish(cl_.queue);
    load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // (said with where it lives and why, as the server's line for a fully resident copy: a large copy on an iGPU is
    //  the system's RAM, never silent, the user, 2026-12-02: "user must be aware of this")
    if (w8_part_n_ > 0)
      zlog::eprintf("inferzero: W8 resident for faster prompts: %d layer matrices keep their decoded copy, %.2f GiB of %s "
                    "(a speed choice, not a leak; ARC_W8_PARTIAL_GB=0 frees it); the rest are decoded just in time\n",
                    w8_part_n_, w8_part_bytes_ / 1073741824.0,
                    zrt::integrated() ? "system RAM (the GPU's share)" : "GPU memory");
    reset();
  }

 public:
  // Clears the KV cache and recurrent states.
  void reset() {
    TP_MIRROR(reset(), TpMirror::kNone, 0);
    pos = 0;
    ple_known_ = false;  // (the PLE state zeroed below: read back at the next forward)
    ds_hist_.clear();
    if (hp.inkling) ink_reset();  // (the slots' conv states)
    written_hi_ = 0;
    swa_lo_ = 0;
    pend_toks_.clear();
    last_drafts_.clear();  // (a verification pass never settled, a batch that threw: nothing left of them)
    vrows_ = dfl_used_ = spec_ = false;
    batch_.clear();
    ckpts_.clear();  // (the prompt checkpoints: their KV cache rows are gone)
    dfl_cap_lo_ = dfl_cap_base_ = dfl_cap_end_ = 0;
    nc_lo_ = nc_hi_ = -1;
    if (hlast_) fill(hlast_, mtp_hw() * 4);
    for (auto& L : layers_)
      if (hp.recurrent(L.il)) {
        fill(L.conv_state, conv_bytes());
        fill(L.S, (size_t)hp.ssm_nv * hp.ssm_d_state * hp.ssm_d_state * 4);
      }
    if (qsa_tail_buf_) fill(qsa_tail_buf_, qsa_tail_buf_->size);
    clFinish(cl_.queue);
  }
  // runz --spill-scan's depth pass (a pass from a position the cache never reached): every context buffer of the bound
  // slot filled with zeros first, its whole size: the KV caches and their scales (every layer's, the MTP block's,
  // DFlash2's rings, the DSpark drafter's), QSA's pooled keys, Inkling's slots, DeepSeek-V4.1's compressed and indexer
  // caches, its pending rows and windows. Zero keys and values keep every softmax finite, so the layers after the
  // attention, a router among them, see ordinary numbers, not what the allocation held (the Researcher: a NaN top-k
  // could hand the expert gather an index out of range). Recurrent states as reset() leaves them
  void zero_context() {
    std::set<cl_mem> seen;
    auto z = [&](cl_mem m) {
      if (m && seen.insert(m).second) fill(m, m->size / 4 * 4);  // (fill's pattern is 4 bytes)
    };
    auto zl = [&](Layer& L) {
      for (cl_mem m : {L.kq, L.vq, L.ksc, L.vsc, L.kc, L.vc, L.pk, L.vwin}) z(m);
    };
    for (Layer& L : layers_) zl(L);
    if (mtp_block_) zl(mtp_);
    for (auto& D : dfl_l_) { z(D.rk); z(D.rv); }
    for (auto& S : inks_) { z(S.kc); z(S.vc); }
    for (auto& S : dsl_) { z(S.cc); z(S.ic); z(S.pend); z(S.ring); }
    for (auto& L : dsp_l_) { z(L.kc); z(L.vc); }
    clFinish(cl_.queue);
  }

  // Feeds tokens at the current position; returns the logits for the last token.
  // ---- a layer split's stage (opt.pp_begin / pp_end, zero/mgpu/engine_pp.h): a stage after the first takes each
  // chunk's rows from pp_in_ (the stage before's, row t of the call at t * hce floats) instead of the embedding, and a
  // stage before the last writes its rows to pp_out_ instead of running the head (forward then returns no logits).
  // The rows past T to Mp are zero, as embed() leaves them: a row's sums never read another row's
  int pp_base_ = 0;  // (forward_layer_major's segment: its first row of the call)
  int pp_lo() const { return std::max(0, opt.pp_begin); }
  int pp_hi() const { return opt.pp_end < 0 ? hp.n_layer : std::min(opt.pp_end, hp.n_layer); }
  bool pp_first() const { return opt.pp_begin <= 0; }
  bool pp_last() const { return opt.pp_end < 0 || opt.pp_end >= hp.n_layer; }
  int ple_local() const { return hp.ple_layer >= pp_lo() && hp.ple_layer < pp_hi() ? hp.ple_layer - pp_lo() : -1; }
  bool has_ple() const { return ple_local() >= 0; }
  int stage_qsa_count() const {
    if (!hp.n_qsa) return 0;
    int n = 0;
    for (int il = pp_lo(); il < pp_hi(); ++il)
      if (il < (int)hp.qsa_ratio.size() && hp.qsa_ratio[il] > 0) ++n;
    if (mtp_block_ && pp_last() && hp.n_layer < (int)hp.qsa_ratio.size() && hp.qsa_ratio[hp.n_layer] > 0) ++n;
    return n;
  }
  const float* pp_in_ = nullptr;
  std::vector<float>* pp_out_ = nullptr;
  // (Inkling 2, whose token visits its loop core's layers several times: a call runs the segment of visits
  //  [pp_seg_lo_, pp_seg_hi_), set by PpEngine's schedule; a stage may get several segments of one forward, the first
  //  and the last said by pp_seg_first_ / pp_seg_final_. Every other model: one call a stage, its whole range)
  int pp_seg_lo_ = 0, pp_seg_hi_ = INT_MAX;
  bool pp_seg_first_ = true, pp_seg_final_ = true;
  bool pp_emb() const { return pp_first() && pp_seg_lo_ <= 0; }  // (this call embeds the tokens)
  bool pp_end() const { return pp_last() && pp_seg_hi_ == INT_MAX; }  // (this call has the head)
  // floats a token of this call's output rows to the next call (the residual's; Inkling's hand-off)
  size_t pp_w_out() const { return hp.inkling ? (size_t)ink_pp_width(pp_seg_hi_) : (size_t)hp.hce(); }
  void pp_load(int t0, int T, int Mp, cl_mem dst) {
    cur_T_ = T;
    attn_in_ready_ = ffn_in_ready_ = false;
    if (hp.inkling) {  // (ink_forward reads the hand-off itself, these rows of it)
      ink_pp_t0_ = t0;
      return;
    }
    const size_t W = hp.hce();
    std::fill(x_host_.begin(), x_host_.begin() + (size_t)Mp * W, 0.0f);
    std::copy(pp_in_ + (size_t)t0 * W, pp_in_ + (size_t)(t0 + T) * W, x_host_.begin());
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dst, CL_TRUE, 0, (size_t)Mp * W * 4, x_host_.data(), 0, nullptr, nullptr));
  }
  void pp_save(int t0, int T, cl_mem src) {
    if (hp.inkling) return ink_pp_io(pp_seg_hi_, t0, T, false);  // (the hand-off after this segment)
    const size_t W = hp.hce();
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, src, CL_TRUE, 0, (size_t)T * W * 4, pp_out_->data() + (size_t)t0 * W, 0, nullptr,
                                 nullptr));
  }
  // (set before a forward() by a caller that feeds a prompt in pieces, for that call: the prompt's tokens right after
  //  the call's n in the same array, whose n-gram rows it may read in ahead; a hint, nothing else reads them)
  int prompt_more = 0;
  const std::vector<float>& forward(const int* tokens, int n) {
    deferred_ = false;  // (engine_compact.h: this call's head, if deferred, sets it again)
    TP_MIRROR_ROWS(forward(tokens, n), TpMirror::kLogits, 0);
    const int more = std::exchange(prompt_more, 0);  // (after the mirror: a layer split's earlier stages copy it there)
    if (!pp_end()) pp_out_->assign((size_t)n * pp_w_out(), 0.0f);  // (a stage before the last: its rows, not logits)
    if (pos + n > ctx) throw std::runtime_error("context overflow");
    // (an Inkling stage's segment before its last of this forward: the next one starts at the same position)
    struct SegPos { Engine& e; int p0; ~SegPos() { if (!e.pp_seg_final_) e.pos = p0; } } seg_pos{*this, pos};
    if (has_mtp) flush_mtp_pending();
    if (has_ple()) ple_refresh();  // (read back only when the host's pair may be stale, ple_known_)
    struct DflCommit { Engine& e; int p0; ~DflCommit() { if (e.dfl_) e.dfl_commit_prompt(p0); } } dfl_commit{*this, pos};
    if (dfl_) dfl_window(pos, n);
    struct CkDone { std::vector<int>& w; ~CkDone() { w.clear(); } } ck_done{ck_want_};  // (ckpt_inside: this call only)
    if (lm_prompts() && !x_views_.empty() && n > max_chunk && !hp.n_ple && !hp.inkling && (!hp.ds41 || ds_lm_on())) {
      // layer-major in segments of up to lm_seg_ tokens (each matrix is decoded once per segment)
      prog_total_ = n;
      for (int s0 = 0; s0 < n; s0 += lm_seg_) {
        prog_base_ = s0;
        pp_base_ = s0;  // (a layer split's stage: this segment's first row of pp_in_ / pp_out_)
        const auto& l =
            forward_layer_major(tokens + s0, std::min(lm_seg_, n - s0), std::max(0, n - s0 - lm_seg_) + more);
        if (s0 + lm_seg_ >= n) {
          prog_base_ = prog_total_ = pp_base_ = 0;
          return l;
        }
      }
    }
    // (not for w8_jit_chunked, ARC_W8_RESIDENT=0: its prompt runs in chunks like resident weights, and a chunk's
    //  keep_block plus the per-layer check would cost what the layer-major pass cost there)
    const bool by_layer = cancel && !w8_resident && !w8_jit_chunked;  // a chunk takes seconds: stop after any layer
    struct NoRpos { int& u; ~NoRpos() { u = 0; } } no_rpos{use_rpos_};  // (set_media's positions: this call only)
    // just-in-time weights: a chunk decodes every matrix first (27B: ~2 s whatever its size), a pass of up to 8 rows
    // reads them directly (~0.35 s), so short prompts (a tool result's tail, a short message) go in passes of 8:
    // up to 40 tokens (27B, 10 tokens: 2.0 -> 0.65 s; 40: 2.1 -> 1.7 s; 49: 2.15 -> 2.5 s), up to 32 with two-pass
    // matmuls, whose passes cost more (Gemma 4 12B, ~11 / 22 / 27 tokens 1.1 / 1.2 / 1.25 -> 0.6 / 0.85 / 1.1 s;
    // ~40: 1.25 -> 1.4)
    const int few = q2mm_ ? 32 : 40;
    const int step = !keep_rows && !w8_resident && !stream_ && n <= few && max_chunk >= 64 ? 8 : max_chunk;
    // (progress inside a chunk, from the layers the GPU has finished: zrt::mark_add. A 4,096-token chunk is ~22 s on a
    //  125H; not for a short one, nor a layer split's stage, whose layers are not the prompt's share done. A mark
    //  submits the list being recorded (ARC_BATCH), so there one every 8 layers; short is under 1,024 tokens on a
    //  discrete GPU, well under a second, and under 256 on an integrated one, where a dense model's 512 take seconds)
    const size_t mark_every = zrt::batching(zrt::D()) ? 8 : 1;
    const int mark_min = zrt::integrated() ? 256 : 1024;
    struct ProgFn {
      zrt::Dev& d;
      ProgFn(zrt::Dev& d_, Engine& e, int n) : d(d_) {
        if (e.progress) zrt::marks_for(d, [&e, n](int64_t v) { if (e.progress) e.progress((int)v, n); });
      }
      ~ProgFn() { zrt::marks_for(d, nullptr); }  // (marks left by an exception: the next sync passes them, unreported)
    } prog_fn{zrt::D(), *this, n};
    for (int c0 = 0; c0 < n; c0 += step) {
      if (c0 > 0 && cancelled()) throw Cancelled();  // between chunks the state is complete
      const int T = std::min(step, n - c0);
      // pad to a multiple of 128 tokens so GEMM work-groups always get 8 token tiles (rows beyond T are zero)
      const int Mp = T >= 128 ? std::min((T + 127) / 128 * 128, max_chunk) : (T + 15) / 16 * 16;
      if (by_layer) keep_block();
      ring_guard(T);  // (Gemma: a snapshot's rings' window copied before this chunk overwrites it)
      if (pp_emb()) embed(tokens + c0, T, Mp);
      else {
        pp_load(c0, T, Mp, x_);  // (a layer split's later stage: the stage before's rows)
        if (has_ple()) ple_embed_tokens(tokens + c0, T);
      }
      if (T >= 128) ple_read_ahead(tokens + c0 + T, std::min(step, n - c0 - T + more));
      media_pos(tokens + c0, T);
      const bool marks = progress && T >= mark_min && pp_first() && pp_last();
      for (auto& L : layers_) {
        run_layer(L, T, Mp);
        const size_t ln = (size_t)(&L - layers_.data()) + 1;
        if (marks && (ln % mark_every == 0 || ln == layers_.size()))
          zrt::mark_add(c0 + (int64_t)((double)T * ln / layers_.size()));
        if (by_layer && &L != &layers_.back() && cancelled()) cancel_block(pos);
      }
      pos += T;
      x_rows_ = T;
      if (!pp_end()) {  // (an earlier stage: its rows to the next one, no head)
        pp_save(c0, T, x_);
        if (profile) collect_profile();
        continue;
      }
      if (mtp_block_) mtp_prefill(tokens + c0, T, Mp, pos - T);
      if (c0 + T >= n) head(T);
      if (profile) collect_profile();
    }
    if (!pp_end()) {
      static const std::vector<float> none;
      collect_profile();
      return none;
    }
    if (!skip_logits_read())  // (engine_compact.h: the caller compacts the row on the GPU instead)
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)n_logits() * 4, logits_host_.data(), 0,
                                   nullptr, nullptr));
    collect_profile();
    return host_rows(logits_host_);
  }

  // Prompt processing with just-in-time weights: every chunk goes through a layer before the next layer starts,
  // so each matrix is decoded once per prompt instead of once per chunk. The residual stream of all chunks lives
  // in x_all_ (x_ points at the current chunk's view).
  // more: the prompt's tokens after these n
  const std::vector<float>& forward_layer_major(const int* tokens, int n, int more = 0) {
    // (the server may load without the segment's buffer, lm_stream_alloc: such a call writes nothing)
    if (x_views_.empty() || n > lm_seg_)
      throw std::runtime_error("forward_layer_major: " + std::to_string(n) + " tokens, the segment's buffer holds " +
                               std::to_string(x_views_.empty() ? 0 : lm_seg_));
    deferred_ = false;
    ring_guard(n);  // (each layer writes the whole span: see forward)
    const int pos0 = pos, nch = (n + max_chunk - 1) / max_chunk;
    // (the experts' deep prefetch, see stream_layer, and their order in the cache, xcache.h SegmentOrder)
    struct SegN {
      Engine& e;
      ~SegN() {
        e.seg_n_ = 0;
        if (e.xc_) e.xc_->seg.end();
      }
    } seg_n{*this};
    seg_n_ = n;
    if (xc_) xc_->seg.begin();
    cl_mem x_saved = x_;
    // (any exception, not only a cancel: x_ is the engine's own buffer again, not a chunk's view)
    struct XBack { cl_mem& p; cl_mem s; ~XBack() { p = s; } } x_back{x_, x_saved};
    auto chunk_T = [&](int c) { return std::min(max_chunk, n - c * max_chunk); };
    auto chunk_Mp = [&](int c) {
      const int T = chunk_T(c);
      return T >= 128 ? std::min((T + 127) / 128 * 128, max_chunk) : (T + 15) / 16 * 16;
    };
    if (cancel) {
      if (cancelled()) throw Cancelled();  // (between segments)
      keep_block();
    }
    cl_mem ple_saved = ple_emb_;
    struct PleBack { cl_mem& p; cl_mem s; ~PleBack() { p = s; } } ple_back{ple_emb_, ple_saved};
    // (DeepSeek-V4.1, ARC_DS_LM: each chunk's own RoPE tables, Engram rows, mixes and selections, zero/engine_ds41.h;
    //  on any exception the buffers of before again)
    struct DsBack { Engine& e; ~DsBack() { e.ds_use_chunk(0); } } ds_back{*this};
    for (int c = 0; c < nch; ++c) {
      x_ = x_views_[c];
      if (!ple_views_.empty()) ple_emb_ = ple_views_[c];
      if (hp.ds41) {  // (ds_prepare's tables are of the chunk's positions)
        ds_use_chunk(c);
        pos = pos0 + c * max_chunk;
      }
      if (pp_first()) embed(tokens + (size_t)c * max_chunk, chunk_T(c), chunk_Mp(c));
      else {
        pp_load(pp_base_ + c * max_chunk, chunk_T(c), chunk_Mp(c), x_views_[c]);  // (a layer split's later stage)
        if (has_ple()) ple_embed_tokens(tokens + (size_t)c * max_chunk, chunk_T(c));
      }
    }
    ple_read_ahead(tokens + n, std::min(lm_seg_, more));
    // (set_media's rotary positions: the segment's rows written once, each chunk reads its part; every write syncs)
    struct NoRpos { int& u; cl_mem& p; cl_mem s; ~NoRpos() { u = 0; p = s; } } no_rpos{use_rpos_, rpos_, rpos_};
    const bool mpos = media_rpos_ && tokens >= media_base_ && tokens + n <= media_base_ + media_n_;
    cl_mem rp_seg = nullptr;
    if (mpos) {
      if (!rpos_all_) rpos_all_ = buf((size_t)std::max(lm_seg_, max_chunk) * 3 * 4);
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, rpos_all_, CL_TRUE, 0, (size_t)n * 3 * 4,
                                    media_rpos_->data() + (size_t)(tokens - media_base_) * 3, 0, nullptr, nullptr));
      rp_seg = rpos_all_;
    }
    // (a split model with ARC_TP_OVERLAP: its sums on a thread of their own; nothing otherwise, zero/mgpu/engine_tp.h)
    TpoPass tpo_pass{*this, nch};
    // (ARC_HC_LFUSE: no combine left to the next layer here, where the other chunks' rows run between)
    struct NoLfuse { bool& s; int& p; ~NoLfuse() { s = true; p = -1; } } no_lfuse{hc_lfuse_seq_, hc_pend_ld_};
    hc_lfuse_seq_ = nch <= 1;
    CkptGather ck(*this, pos0, n);  // (the prompt checkpoints inside this segment, zero/engine_prompt.h)
    for (size_t li = 0; li < layers_.size(); ++li) {
      Layer& L = layers_[li];
      for (int c = 0; c < nch; ++c) {
        x_ = x_views_[c];
        if (!ple_views_.empty()) ple_emb_ = ple_views_[c];
        cur_T_ = chunk_T(c);
        pos = pos0 + c * max_chunk;
        if (hp.ds41) ds_use_chunk(c);
        if (rp_seg) {
          rpos_ = from(rp_seg, (size_t)c * max_chunk * 3 * 4);
          use_rpos_ = 1;
        }
        tpo_chunk(c);
        run_layer(L, cur_T_, chunk_Mp(c));
        ck.after_layer(L, c);
      }
      ck.layer_done();
      if (progress) {
        const int total = prog_total_ ? prog_total_ : n;
        progress(prog_base_ + (int)((double)n * (li + 1) / layers_.size()), total);
      }
      if (profile) collect_profile();
      if (cancel && li + 1 < layers_.size()) {
        tpo_join();  // (a split model's cancel check meets at a barrier: no sum may run then)
        if (cancelled()) {
          x_ = x_saved;
          cancel_block(pos0);
        }
      }
    }
    tpo_end();
    pos = pos0 + n;
    if (!pp_last()) {  // (a layer split's earlier stage: every chunk's rows to the next stage, no head)
      for (int c = 0; c < nch; ++c) pp_save(pp_base_ + c * max_chunk, chunk_T(c), x_views_[c]);
      x_ = x_views_[nch - 1];
      cur_T_ = chunk_T(nch - 1);
      x_rows_ = cur_T_;
      static const std::vector<float> none;
      return none;
    }
    for (int c = 0; c < nch; ++c) {
      x_ = x_views_[c];
      if (mtp_block_) mtp_prefill(tokens + (size_t)c * max_chunk, chunk_T(c), chunk_Mp(c), pos0 + c * max_chunk);
      ck.after_mtp(c);
    }
    ck.finish(tokens, pos0);
    x_ = x_views_[nch - 1];
    cur_T_ = chunk_T(nch - 1);
    x_rows_ = cur_T_;
    if (hp.ds41) ds_lm_end(nch - 1, chunk_Mp(nch - 1));  // (the head reads the last chunk's FFN mix)
    head(cur_T_);
    // leave the last chunk in x_ as the chunk-by-chunk path does (logits_at() reads its rows)
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, x_, x_saved, 0, 0, (size_t)chunk_Mp(nch - 1) * hp.hce() * 4, 0, nullptr,
                                 nullptr));
    x_ = x_saved;
    if (!skip_logits_read())
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)n_logits() * 4, logits_host_.data(), 0,
                                   nullptr, nullptr));
    collect_profile();
    return host_rows(logits_host_);
  }

  // Image rows inside a token prompt (causal Qwen M-RoPE images): while set, forward() over tokens in
  // base[0 .. n) takes row i from rows[i] when that is set (n_embd floats, as forward_embd takes them; the token id
  // there is a placeholder; Flash Next: <|image_pad|> in its n-gram hash) and gives every row its rotary position
  // rpos[3 i .. 3 i + 2] (t, h, w; a text row's three are its cache position + rope_shift). Text and images then go
  // through the layers in one pass: a streamed MoE model reads its experts once, not once per piece of the prompt.
  // Not with per-layer embeddings (Gemma E2B / E4B), an MTP block or a DFlash2 drafter (media_inline_ok).
  bool media_inline_ok() const { return !hp.n_ple && !mtp_block_ && !dfl_ && !hp.ds41; }
  void set_media(const int* base, size_t n, const std::vector<const float*>* rows, const std::vector<int>* rpos) {
    TP_MIRROR(set_media(base, n, rows, rpos), TpMirror::kNone, 0);
    media_base_ = base;
    media_n_ = n;
    media_ = rows;
    media_rpos_ = rpos;
  }
  void clear_media() { set_media(nullptr, 0, nullptr, nullptr); }

  // Feeds n rows of precomputed input embeddings (an image) at the current position as one chunk; with
  // non_causal the rows attend to each other in both directions in the sliding-window layers. Returns the logits
  // after the last row when `logits` is set.
  // With rpos (3 ints per row: t, h, w) the rows get those rotary positions (Qwen M-RoPE image tokens).
  const std::vector<float>& forward_embd(const float* embd, int n, bool non_causal, bool logits,
                                         const int* rpos = nullptr) {
    deferred_ = false;
    TP_MIRROR_ROWS(forward_embd(embd, n, non_causal, logits, rpos), logits ? TpMirror::kLogits : TpMirror::kNone, 0);
    if (n <= 0 || n > max_chunk) throw std::runtime_error("forward_embd: 1..max_chunk rows");
    if (hp.ds41) throw std::runtime_error("DeepSeek-V4.1: image / audio rows are not supported yet");
    if (!pp_end()) pp_out_->assign((size_t)n * pp_w_out(), 0.0f);  // (a layer split's earlier stage, as forward)
    if (rpos) {
      if (!rpos_) rpos_ = buf((size_t)max_chunk * 3 * 4);
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, rpos_, CL_TRUE, 0, (size_t)n * 3 * 4, rpos, 0, nullptr, nullptr));
      use_rpos_ = 1;
    }
    struct NoRpos { int& u; ~NoRpos() { u = 0; } } no_rpos{use_rpos_};
    if (pos + n > ctx) throw std::runtime_error("context overflow");
    // (as forward)
    struct SegPos { Engine& e; int p0; ~SegPos() { if (!e.pp_seg_final_) e.pos = p0; } } seg_pos{*this, pos};
    const int Mp = n >= 128 ? std::min((n + 127) / 128 * 128, max_chunk) : (n + 15) / 16 * 16;
    cur_T_ = n;
    if (!pp_emb()) {  // (a layer split's later stage: the stage before's rows, the PLE layer's ids when it is here)
      pp_load(0, n, Mp, x_);
      if (has_ple()) ple_embed(std::vector<int>(n, hp.ple_img >= 0 ? hp.ple_img : (int)hp.ple_eos).data(), n);
    } else if (hp.hc) {
      // Flash Next: each row as hc_n copies, its residual streams (as embed lays out a token's), and the PLE n-gram
      // rows of <|image_pad|> (ple.image_token_id) for its id; a row of n_embd laid out as one stream put four image
      // rows into one row's streams, and the PLE block read the last text chunk's rows
      const int W = hp.hce(), E = hp.n_embd;
      attn_in_ready_ = ffn_in_ready_ = false;  // (as embed)
      std::fill(x_host_.begin(), x_host_.begin() + (size_t)Mp * W, 0.0f);
      for (int t = 0; t < n; ++t)
        for (int c = 0; c < hp.hc_n; ++c)
          std::copy(embd + (size_t)t * E, embd + (size_t)(t + 1) * E, x_host_.begin() + (size_t)t * W + (size_t)c * E);
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, x_, CL_TRUE, 0, (size_t)Mp * W * 4, x_host_.data(), 0, nullptr, nullptr));
      if (has_ple()) {
        const std::vector<int> ids(n, hp.ple_img >= 0 ? hp.ple_img : (int)hp.ple_eos);
        ple_embed(ids.data(), n);
      }
    } else {
      if (hp.inkling) raw_rows_.assign(n, 1);
      std::fill(x_host_.begin(), x_host_.begin() + (size_t)Mp * hp.n_embd, 0.0f);
      std::copy(embd, embd + (size_t)n * hp.n_embd, x_host_.begin());
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, x_, CL_TRUE, 0, (size_t)Mp * hp.n_embd * 4, x_host_.data(), 0, nullptr,
                                    nullptr));
    }
    if (hp.n_ple) {
      // E2B / E4B: every embedding row takes the per-layer token embedding of token 0 (padding), combined as usual
      // with the projection of the row itself (llama.cpp models/gemma4.cpp, TAG_GEMMA4_IMG_PADDING)
      const size_t np = (size_t)hp.n_ple * hp.n_layer;
      std::vector<float> pad(np);
      dequant_row(ple_tok_embd_->type, ple_tok_embd_->data, (int)np, pad.data());
      const float sc = std::sqrt((float)hp.n_ple);
      for (size_t t = 0; t < (size_t)n; ++t)
        for (size_t i = 0; i < np; ++i) ple_host_[t * np + i] = pad[i] * sc;
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, ple_tok_, CL_TRUE, 0, (size_t)n * np * 4, ple_host_.data(), 0, nullptr,
                                    nullptr));
      ple_inputs(n, Mp);
    }
    if (non_causal) { nc_lo_ = pos; nc_hi_ = pos + n - 1; }
    ring_guard(n);
    {
      struct Causal { int& lo; int& hi; ~Causal() { lo = hi = -1; } } causal{nc_lo_, nc_hi_};  // (also on a throw)
      for (auto& L : layers_) run_layer(L, n, Mp);
    }
    pos += n;
    if (!pp_end()) pp_save(0, n, x_);
    if (logits && pp_end()) {
      head(n);
      if (!skip_logits_read())
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)n_logits() * 4, logits_host_.data(), 0,
                                     nullptr, nullptr));
    }
    collect_profile();
    return host_rows(logits_host_);
  }

  // Optional progress callback for long prompts: (tokens-equivalent done, total); a layer at a time, in forward()'s
  // chunks once the GPU has finished it. Called on forward()'s thread, inside its waits: no engine call from it.
  std::function<void(int, int)> progress;
  // Optional cancellation of prompt processing (the server: its client went away), polled between chunks and, with
  // just-in-time weights (where a block of the prompt takes seconds to minutes), after every layer. forward() then
  // throws Cancelled with the engine at the start of the block it was in: complete blocks stay processed. The
  // DeltaNet states come back from a host copy taken at the block start (27B: 157 MB, ~20 ms per block); Gemma moves
  // back while its sliding-window rings allow it (blocks up to max_chunk + 4096 tokens), else it is reset. `pos`
  // tells where it stands. Not for generation (the copy would cost every token).
  std::function<bool()> cancel;
  struct Cancelled {};

  // What else picks the kernels a warm-up builds, for its marker (warm_up_once): every ARC_* switch, sorted (many
  // choose kernel variants: ARC_GEMV_WAVE_MT=0 builds other GEMVs, which a run after the default one's warm-up then
  // compiled in its generation, a Pro B70's first Flash Next verification pass 543 ms against 128; issue #54), and the
  // MTP head or drafter file (another head, other weight types: other kernels).
  std::string warm_key_extra() const {
#ifdef _WIN32
    char** const env = _environ;
#else
    char** const env = environ;
#endif
    std::vector<std::string> arc;
    for (char** e = env; e && *e; ++e)
      if (std::strncmp(*e, "ARC_", 4) == 0) arc.emplace_back(*e);
    std::sort(arc.begin(), arc.end());
    std::string s = "|head=" + (mtp_file_ ? mtp_file_->path : opt.mtp_model);
    for (const auto& kv : arc) s += "|" + kv;
    return s;
  }

  const GgufFile& gguf() const { return f_; }
  double tp_weight_share_for(const std::string& name, int rank) const { return tp_weight_share(name, rank); }
  const std::string& gpu_id() const { return cl_.device_id; }  // (this engine's GPU kind: name and driver)
  // Runs the generation kernels once so that a first request does not wait for their just-in-time compilation: a
  // short prompt and a token, then with MTP / DFlash2 drafts and a verification pass of every row count (DFlash2 and
  // the MTP block each); leaves the engine reset. Only when this model, these options and these kernel sources have
  // not been warmed before (a marker in the kernel cache): after an update the first requests took seconds per new
  // kernel (27B with DFlash2: a 27-token prompt 37 s, then 1-3 tok/s), later starts skip it. Returns true when it ran.
  // A split model (serverz --gpus, 2026-11-27): called on shard 0 / the last stage, its forward and reset calls are
  // mirrored on every GPU (zero/mgpu/tp_mirror.h), so each shard or stage builds its own kernels; split_key names the
  // split (its shape, every stage's GPU, the sums' kernels) so a one-GPU run's marker does not stand for it. Empty
  // on one GPU: the marker as before
  // (force: runz --spill-scan, every pass whatever the marker says, and no marker written)
  bool warm_up_once(int tok, bool prompt = true, const std::string& split_key = std::string(), bool force = false) {
    const std::filesystem::path& dir = cl_.cache_dir;
    // (which parts run is in the key: "p" the server's, "q" past a QSA model's trained key count. Until 2026-12-12 it
    //  was not, and a runz --mtp run's marker made the server skip the parts only it warms; #122)
    const bool qsa = hp.n_qsa > 0 && !hp.qsa_off && hp.qsa_topk + 32 < ctx;
    auto marker_of = [&](bool server) {
      const std::string key = gemm_src_ + "\x01" + ops_.all() + "\x01" + dec_.all() + "\x01" + moe_src_ + "\x01" +
                              f_.path + warm_key_extra() + split_key + "|" + std::to_string(opt.mtp) + "|" +
                              opt.dflash + (opt.mtp_block ? "" : "|nomtp") + "|" +
                              std::to_string(opt.mtp_drafts) + "|" + std::to_string(max_chunk) + "|" +
                              cl_.device_id + "|w5" + (server ? "p" : "") + (server && qsa ? "q" : "") +
                              (copy_on() && !has_mtp ? "|copy" : "") +
                              (batch_ok() ? "|s" + std::to_string(slot_count()) : std::string());
      char hex[17];
      snprintf(hex, sizeof hex, "%016llx", (unsigned long long)ClRt::fnv1a(key));
      return dir / (std::string("warm-") + hex);
    };
    const std::filesystem::path marker = dir.empty() || force ? std::filesystem::path() : marker_of(prompt);
    // (the server's warm-up holds all of runz's)
    const bool warmed = !marker.empty() && (std::filesystem::exists(marker) ||
                                            (!prompt && std::filesystem::exists(marker_of(true))));
    // (every start (prompt = true): a prompt long enough for the large-chunk kernels (moe_rg from 320 rows), then a token: their first
    //  use in a process cost seconds even from the kernel cache; 35B with drafters, a first 1,749-token request 8.6 s
    //  (203 tok/s), the next ones 3.5 s)
    const int nwarm = std::max(1, std::min({prompt ? 512 : 32, max_chunk, ctx - 12}));
    // (--slots > 1: the server's batched step, one token in each of 2 .. slots slots (forward_batch), whose forms the
    //  passes over one slot's rows below do not build: zchef2k's 2 x A770 (--split layer, --slots 4) built one more
    //  kernel in its first 2-stream step, 43.4 tok/s in all against ~70 once built; issue #151, 2026-12-10. Every
    //  start, as the prompt below: a first use costs even from the kernel cache. Each slot a token first (a batched
    //  step continues a conversation), all of them reset after)
    auto warm_batch = [&] {
      if (!batch_ok()) return;
      const int nb = std::min({slot_count(), batch_rows(), 8}), s0 = slot_;
      if (nb < 2 || nb + 2 >= ctx) return;
      std::vector<int> sl, tk;
      for (int s = 0; s < nb; ++s) {
        bind(s);
        reset();
        forward(&tok, 1);
        sl.push_back(s);
        tk.push_back(tok);
      }
      bind(s0);
      for (int b = 2; b <= nb; ++b)
        forward_batch(std::vector<int>(sl.begin(), sl.begin() + b), std::vector<int>(tk.begin(), tk.begin() + b));
      for (int s = 0; s < nb; ++s) {
        bind(s);
        reset();
      }
      bind(s0);
    };
    // (a chunk under moe_rg's 320 rows and over 8: the per-tile expert forms of a long prompt's last chunk (TM 16) and
    //  the shared expert's and router's chunk forms, which neither the 512-row prompt nor the 2-8 row passes build: a
    //  4,300-token prompt's 204-token tail built 7 of them; issue #151, 2026-12-10)
    const int nmid = 64;
    auto warm_mid = [&] {
      if (prompt && nmid < max_chunk && pos + nmid + 12 < ctx) {
        std::vector<int> w(nmid, tok);
        forward(w.data(), nmid);
      }
    };
    // (the expert cache: a token whose layer has both cached and missed experts runs them in two launches with the
    //  kind's plain row forms (layer_moe ex_for, #123), which a whole layer's launch does not build. One token with
    //  every layer on those forms (the same results) builds them here, every start as the prompt above)
    auto warm_split = [&] {
      if (!xc_ || pos + 2 >= ctx) return;
      struct Off { bool& f; ~Off() { f = false; } } off{xs_warm_};
      xs_warm_ = true;
      forward(&tok, 1);
    };
    // (Gemma 4's drafter too, through the same calls, its code unchanged: an E4B first request after an update
    //  generated at 3.7 tok/s, its drafter and verification kernels compiling, the next ones at 26)
    // (every start, since 2026-12-12: a kernel's first use in a process loads it, also from the cache. A Pro B70's 256
    //  tokens with --mtp: 119.4-120.3 tok/s, 129.3 in the run that had just warmed up; #122)
    auto warm_drafts = [&] {
      if (has_mtp) {
        for (int round = 0; round < (dfl_ ? 2 : 1); ++round) {
          for (int k = 1; k <= max_drafts() && pos + k + 2 < ctx; ++k) {
            dfl_ema_ = round == 0 ? 4.0 : 0.0;  // (round 0 with DFlash2: its drafts; round 1: the MTP block's)
            dfl_wait_ = 0;
            dfl_gap_ = 1 << 16;
            mtp_draft(tok, k);
            verify(tok, std::vector<int>(k, tok));
            verify_done(k);  // (every draft accepted: the next draft pass runs the MTP block over k + 1 rows)
          }
        }
        // (the MTP block over 2 .. max_drafts + 1 rows: its rows of the accepted drafts and the next token. With
        //  verify_done(0) here it only ever ran on 1 row, and a head in a file of its own (Flash Next's Q8_0
        //  mtp-*.gguf, its own experts) compiled its 2-8 row kernels in the first real generation: a Pro B70, 11
        //  kernels, drafting 18 s of a 20 s, 96-token answer (4.8 tok/s, 52.8 once built); issue #27, 2026-11-19)
        if (pos + 2 < ctx) mtp_draft(tok, 1);
      } else if (copy_on() && !hp.gemma) {
        // (copy drafting without a drafter (--copy-draft alone, #127): its verification passes of 2 .. max_drafts + 1
        //  rows, built here and not in the first answer: the laptop's 4B, a first code edit 4.5 tok/s, 19.1 once built)
        for (int k = 1; k <= max_drafts() && pos + k + 2 < ctx; ++k) {
          verify(tok, std::vector<int>(k, tok));
          verify_done(k);
        }
      }
      dfl_ema_ = 4.0;
      dfl_wait_ = 0;
      dfl_gap_ = 8;
      dfl_probe_ = false;
    };
    // (the server: the head's own argmax with its self-check, and the kernels that compact the logits for its sampler)
    auto warm_compact = [&] {
      if (!prompt || !compact_ok() || pos + 2 >= ctx) return;
      struct Off { bool& f; ~Off() { f = false; } } off{defer_logits};
      defer_logits = true;
      forward(&tok, 1);
      int t = 0;
      head_argmax(t);
      std::vector<CompactRow> rows;
      if (compact_pending()) compact_logits(1, 64.0f, 2, {tok}, rows);
    };
    if (warmed) {
      std::vector<int> w(nwarm, tok);
      forward(w.data(), nwarm);
      warm_mid();
      forward(&tok, 1);
      warm_split();
      warm_drafts();
      warm_compact();
      reset();
      warm_batch();
      dsp_stats_reset();
      return false;
    }
    std::vector<int> t(std::max(nwarm, 8), tok);  // (the 2-8 row passes below read up to 8: a context under 20 made nwarm < 8)
    forward(t.data(), (int)t.size());
    warm_mid();
    // (2 .. 8 rows: the multi-token GEMVs (TB = 2 / 4 / 7 / 8) of every weight type, which short prompts and the
    //  server's batched steps of several slots run. Without them a Pro B70's serverz, 27B, after an update: a first
    //  22-token request 35 s for 128 tokens (70 kernels compiled) against 3.9 s, the first round of 4 at once 19 s
    //  (26 more) against 8.6; issue #54)
    for (int n = 2; n <= 8 && pos + n + 1 < ctx; ++n) forward(t.data(), n);
    forward(&tok, 1);
    warm_split();
    warm_drafts();
    warm_compact();
    reset();
    // (QSA models, after an update only: past the trained key count the attention turns sparse, and its 1-8 row steps
    //  use the seen tiles' list (QSA_LIST, QLIST): a prompt to qsa_topk + 16 positions, then 1 .. 8 rows there. The
    //  first long conversation built 4 such forms in its first tokens; the laptop's Qwen4 35B, ~6 s once; #151)
    if (prompt && qsa) {
      std::vector<int> w(std::min(max_chunk, hp.qsa_topk + 16), tok);
      while (pos < hp.qsa_topk + 16) forward(w.data(), std::min((int)w.size(), hp.qsa_topk + 16 - pos));
      for (int n = 1; n <= 8 && pos + n + 1 < ctx; ++n) forward(w.data(), n);
      reset();
    }
    warm_batch();
    dsp_stats_reset();  // (DSpark: runz's counts are the run's, not the warm-up's drafts)
    if (!marker.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(dir, ec);
      if (FILE* f = plat::fopen_path(marker, "wb")) fclose(f);
    }
    return true;
  }

  // Moves back to position P to reuse a cached prefix (models without recurrent state: swa_rings): possible
  // while the sliding-window rings still hold the n_swa positions before P. Qwen3.5 uses snapshot()/restore().
  bool rewind(int P) {
    TP_MIRROR(rewind(P), TpMirror::kNone, 0);
    if (!hp.swa_rings || P < 0 || P > pos) return false;
    if (written_hi_ - 1 - swa_cap_ >= P - hp.n_swa) return false;  // those slots were overwritten since
    if (swa_lo_ > 0 && P - hp.n_swa < swa_lo_) return false;  // a loaded conversation keeps K/V from there
    pos = P;
    return true;
  }

  // Logits predicting the token after row `row` of the last processed chunk (for perplexity evaluation).
  const std::vector<float>& logits_at(int row) {
    if (row < 0 || row >= x_rows_)  // (a row the last pass did not leave: another chunk's, or nothing)
      throw std::runtime_error("logits_at: row " + std::to_string(row) + " is not one of the " + std::to_string(x_rows_) +
                               " the last pass left (keep_rows: the prompt in one chunk)");
    head_rows(row, 1, out_norm_, nullptr);
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)n_logits() * 4, logits_host_.data(), 0,
                                 nullptr, nullptr));
    return logits_host_;
  }
  // Recurrent-state snapshots for prefix reuse: the attention KV cache is position-indexed, so restoring
  // the DeltaNet states (and the position) is enough to resume from an earlier point of the sequence.
  void snapshot(int slot) {
    TP_MIRROR(snapshot(slot), TpMirror::kNone, 0);
    if (slot >= (int)snaps_.size()) snaps_.resize(slot + 1);
    if (hp.inkling) return ink_snapshot(snaps_[slot]);  // (zero/engine_inkling.h)
    Snap& s = snaps_[slot];
    // (DeepSeek-V4.1: its compressed rows are position-indexed like a KV cache; the window rings, the pending
    //  compressor rows and the Engram history are copied, ~10 MB on the real model)
    if (hp.ds41) {
      ds_save(s.ds, s.dsh);
      s.pos = pos;
      return;
    }
    const size_t sb = (size_t)hp.ssm_nv * hp.ssm_d_state * hp.ssm_d_state * 4, cb = conv_bytes();
    if (s.S.empty())
      for (auto& L : layers_)
        if (hp.recurrent(L.il)) { s.S.push_back(buf(sb)); s.conv.push_back(buf(cb)); }
    size_t k = 0;
    for (auto& L : layers_)
      if (hp.recurrent(L.il)) {
        CL_CHECK(clEnqueueCopyBuffer(cl_.queue, L.S, s.S[k], 0, 0, sb, 0, nullptr, nullptr));
        CL_CHECK(clEnqueueCopyBuffer(cl_.queue, L.conv_state, s.conv[k], 0, 0, cb, 0, nullptr, nullptr));
        ++k;
      }
    if (qsa_tail_buf_) {
      if (!s.qtail) s.qtail = buf(qsa_tail_buf_->size);
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, qsa_tail_buf_, s.qtail, 0, 0, qsa_tail_buf_->size, 0, nullptr, nullptr));
    }
    if (has_mtp) {
      if (!s.h) s.h = buf(mtp_hw() * 4);
      flush_mtp_pending();
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hlast_, s.h, 0, 0, mtp_hw() * 4, 0, nullptr, nullptr));
    }
    s.pos = pos;
    // Gemma (ring caches): the sliding-window rings' last n_swa positions, in host memory. The global layers' caches
    // keep every position, so with these the cache goes back here after the rings moved on: rewind() reaches only
    // ~4K positions back, and a turn after a long answer or a long tool result (Gemma's template drops the earlier
    // reasoning, so the next request diverges at the turn start) processed the whole conversation again, 42 s for 22K
    // tokens on E4B (2026-10-31)
    // The copy is taken only when the rings are about to overwrite those positions (ring_guard, before every pass):
    // most turns never get that far, and a copy costs (12B: 472 MB and 233 ms; E4B 31 MB, 14 ms). Not for slot 1, the
    // prompt's end (the next request diverges at the model's turn start, slot 0, or within the ~4K rewind reaches).
    s.ring.clear();
    s.ring_ok = false;
    s.ring_want = hp.swa_rings && slot != 1 && pos > 0 && pos >= rewind_floor();
  }
  // Gemma: before a pass writes positions [pos, pos + T) of the bound slot: a snapshot whose rings' window those
  // writes would overwrite gets its copy now (still intact, else none)
  void ring_guard(int T) {
    if (!hp.swa_rings) return;
    for (Snap& s : snaps_) {
      if (s.pos < 0 || !s.ring_want || s.ring_ok) continue;
      if (pos + T - 1 - swa_cap_ < s.pos - hp.n_swa) continue;  // (not reached yet)
      s.ring_want = false;
      if (written_hi_ - 1 - swa_cap_ >= s.pos - hp.n_swa || (swa_lo_ > 0 && s.pos - hp.n_swa < swa_lo_)) continue;  // (gone)
      const auto segs = ring_segs(s.pos);
      s.ring.resize(segs.size());
      for (size_t i = 0; i < segs.size(); ++i) {
        s.ring[i].resize(segs[i].n);
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, segs[i].b, CL_FALSE, segs[i].off, segs[i].n, s.ring[i].data(), 0, nullptr, nullptr));
      }
      clFinish(cl_.queue);
      s.ring_ok = true;
    }
  }
  int ring_cap() const { return swa_cap_; }  // (Gemma: the sliding-window rings' positions)
  int ds_window() const { return hp.ds41 ? ds_.W : 0; }  // (DeepSeek-V4.1: its window ring's rows)
  int snapshot_pos(int slot) const { return slot < (int)snaps_.size() ? snaps_[slot].pos : -1; }
  // a snapshot restore() can use (Gemma: with its rings' copy; one of a loaded conversation has none)
  bool snapshot_usable(int slot) const {
    return snapshot_pos(slot) >= 0 && (!hp.swa_rings || snaps_[slot].ring_ok || snaps_[slot].ring_want);
  }
  size_t snapshot_host_bytes(int slot) const {  // (Gemma: the rings' copy in host memory)
    size_t n = 0;
    if (slot < (int)snaps_.size())
      for (const auto& v : snaps_[slot].ring) n += v.size();
    return n;
  }
  void drop_snapshot(int slot) {
    TP_MIRROR(drop_snapshot(slot), TpMirror::kNone, 0);
    if (slot < (int)snaps_.size()) {
      snaps_[slot].pos = -1;
      if (hp.inkling) snaps_[slot].ring = {};  // (Inkling 2: its window's host copy, ~168 MB, freed with it)
    }
  }
  bool restore(int slot) {
    TP_MIRROR(restore(slot), TpMirror::kNone, 0);
    if (hp.inkling) return snapshot_pos(slot) >= 0 && ink_restore(snaps_[slot]);
    if (snapshot_pos(slot) < 0) return false;
    Snap& s = snaps_[slot];
    if (hp.ds41) {  // (see snapshot())
      ds_load(s.ds, s.dsh);
      pos = s.pos;
      return true;
    }
    if (hp.swa_rings && !s.ring_ok) {  // (no copy taken yet: the rings still hold its window, or it cannot be used)
      if (!s.ring_want || !rewind(s.pos)) return false;
      last_drafts_.clear();
    } else if (hp.swa_rings) {  // (the rings' copy back to their slots, the position there: see snapshot())
      const auto segs = ring_segs(s.pos);
      if (segs.size() != s.ring.size()) return false;
      for (size_t i = 0; i < segs.size(); ++i)  // (every size first: nothing written when one does not match)
        if (segs[i].n != s.ring[i].size()) return false;
      for (size_t i = 0; i < segs.size(); ++i)
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, segs[i].b, CL_FALSE, segs[i].off, segs[i].n, s.ring[i].data(), 0, nullptr, nullptr));
      clFinish(cl_.queue);
      written_hi_ = s.pos;  // (the ring slots past it hold a later conversation's positions now: never rewound into)
      // the rings hold only [pos - n_swa, pos) of this conversation now: the slots below it still hold the abandoned
      // one, so no rewind, snapshot or save may reach below it (rewind() checked written_hi_ alone, which let a later
      // rewind to just before pos read those stale keys; audit 2026-10-31)
      swa_lo_ = std::max(swa_lo_, std::max(0, s.pos - hp.n_swa) / 16 * 16);
      last_drafts_.clear();
    }
    const size_t sb = (size_t)hp.ssm_nv * hp.ssm_d_state * hp.ssm_d_state * 4, cb = conv_bytes();
    size_t k = 0;
    for (auto& L : layers_)
      if (hp.recurrent(L.il)) {
        CL_CHECK(clEnqueueCopyBuffer(cl_.queue, s.S[k], L.S, 0, 0, sb, 0, nullptr, nullptr));
        CL_CHECK(clEnqueueCopyBuffer(cl_.queue, s.conv[k], L.conv_state, 0, 0, cb, 0, nullptr, nullptr));
        ++k;
      }
    if (qsa_tail_buf_ && s.qtail)
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, s.qtail, qsa_tail_buf_, 0, 0, qsa_tail_buf_->size, 0, nullptr, nullptr));
    if (has_mtp) {
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, s.h, hlast_, 0, 0, mtp_hw() * 4, 0, nullptr, nullptr));
      pend_toks_.clear();
    }
    pos = s.pos;
    // (Flash Next: the token ids before pos from the restored PLE state, as restore_host does; verify() embeds without
    //  forward()'s ple_sync. The read follows the copy above on the same in-order queue)
    if (has_ple()) ple_sync();
    return true;
  }

#include "engine_slots.h"  // (sizing the context)
#include "engine_sessions.h"  // (saved conversations)
#include "engine_prompt.h"    // (long prompts layer by layer in the server)
#include "engine_setup.h"  // (setup)
#include "engine_load.h"  // (the kernels the forward passes use)
#include "engine_stream.h"  // (expert streaming)
#include "engine_load_gemma.h"  // (the Gemma 4 weights)
#include "engine_alloc.h"  // (the activation buffers and the memory plan)
  bool nv16_said_ = false;  // (the NVFP4 per-16 line said: engine_moe.h)
  bool ink_attn_pp_said_ = false;  // (the ARC_INK_ATTN_PP line said: engine_inkling.h)
  bool ink_gemm_said_ = false;  // (the ARC_INK_MOE_GEMM line said: engine_moe.h)
  uint64_t ink_gemm_layer_said_ = 0;  // (ARC_INK_MOE_GEMM: the layers whose choice was said, a bit each)
  bool gu2_said_ = false;   // (the ARC_MOE_GU2 line said: engine_moe.h)
  bool ink_down_rg_said_ = false;  // (ARC_INK_DOWN_RG's line said: zero/gemm/strategies/expert.h)
  bool ink_down_tile_said_ = false;  // (ARC_INK_DOWN_TILE's line said: engine_moe.h)
  // ARC_MOE_GU_MC rounded down to a power of two in 1..16 (it must divide the tile's slots, TM)
  static int gu_mc_pow2(int v) {
    int p = 1;
    while (p * 2 <= std::min(v, 16)) p *= 2;
    return p;
  }
  // true the first time for this tag on this kind of GPU (cl_.device_id) in the process: a line about the GPU, said
  // once for each GPU of a layer split of unlike cards, not only for the first (audit 2026-11-23)
  bool first_for_device(const char* tag) const {
    static std::mutex mu;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> g(mu);
    return seen.insert(std::string(tag) + "|" + cl_.device_id).second;
  }
  // ---------------------------------------------------------------- dispatch helpers
  // (loc: the launch's own line, for ARC_GEMM_PLAN=1's log, zero/gemm_plan.h; nothing a launch does depends on it)
  void run(const char* name, cl_kernel k, int dims, const size_t* gws, const size_t* lws,
           const std::source_location loc = std::source_location::current()) {
    cl_event e = nullptr;
    CL_CHECK(clEnqueueNDRangeKernel(cl_.queue, k, dims, nullptr, gws, lws, 0, nullptr, profile ? &e : nullptr));
    if (profile) {
      events_.push_back({prof_group_ >= 0 ? std::string(name) + "@" + std::to_string(prof_group_) : std::string(name), e,
                         lb_bytes_, lb_ops_, lb_xmx_, lb_kind_, prof_part_, std::move(lb_tag_)});
      lb_tag_.clear();
      prof_kn[events_.back().n].insert(k->name);
    }
    if (plan_on()) {  // (after the launch: the group size clrt chose is set)
      plan_note(name, k, dims, gws, lws, loc);
      if (gemm_shared()) gemm_note_outside(name, k);  // (the layer's check mode: a product outside it, zero/gemm/layer.h)
    }
    if (gc_log_) gc_note(k);  // (tools/gemm_check.cpp: the kernels a check launched, zero/gemm_check.h)
    // (the hang marker's bytes=: this launch's, 0 when unknown, so a later launch never shows an earlier one's;
    //  one relaxed store, src/gpu_fail.h)
    gpufail::last_bytes.store(lb_bytes_, std::memory_order_relaxed);
    lb_bytes_ = lb_ops_ = 0;  // (this launch's: the next one's are set by its own code, or unknown)
    lb_xmx_ = false, lb_kind_ = 0;
  }
#include "gemm_plan.h"  // (ARC_GEMM_PLAN=1: the log of each launch's kernel and options)
#include "gemm/layer.h"  // (the shared GEMM layer's calls: linear, gemm_run; ARC_GEMM_SHARED, Phase 1)
  void collect_profile() {
    if (!profile) return;
    clFinish(cl_.queue);
    for (auto& ev : events_) {
      const double ms = ClRt::event_ms(ev.e);
      prof_ms[ev.n] += ms;
      prof_n[ev.n]++;
      PartStat& ps = prof_parts[ev.n][ev.part];
      ps.ms += ms, ps.n++;
      if (ev.bytes) ps.bytes += (double)ev.bytes, ps.nb++;
      if (!ev.tag.empty()) {
        const std::string t = ev.n + " | " + ev.tag;
        PartStat& g = prof_tags[t];
        g.ms += ms, g.n++;
        if (ev.bytes) g.bytes += (double)ev.bytes, g.nb++, prof_tag_ops[t] += (double)ev.ops, prof_tag_x[t] |= ev.xmx;
      }
      if (ev.bytes) {
        prof_bytes[ev.n] += (double)ev.bytes, prof_nb[ev.n]++;
        (ev.kind == 1 ? prof_ops_f : ev.kind == 2 ? prof_ops_h : ev.xmx ? prof_ops_x : prof_ops)[ev.n] += (double)ev.ops;
      }
      clReleaseEvent(ev.e);
    }
    events_.clear();
  }

  void decode_w8(const GpuWeight& w, cl_mem dq, cl_mem dh) { decode_w8(w.raw, w.type, w.N, w.K, dq, dh, w.iq3t, w.w8_mins); }
  // (iq3t: the rows tiled, ARC_IQ3S_TILE; the experts (engine_moe.h) never are)
  // (mins: a Q2_K / Q4_K / Q5_K matrix as its own values, scales and mins, gemm.cl's variants 102 / 103, kernels/decode.cl
  //  -DW8_MINS)
  void decode_w8(cl_mem raw, uint32_t type, int N, int K, cl_mem dq, cl_mem dh, bool iq3t = false, bool mins = false) {
    // (the W8 layout is in groups of 16 rows: a partial last group would write past w8_bytes_q / w8_bytes_h)
    if (N % 16) throw std::runtime_error("decode_w8: N = " + std::to_string(N) + " is not a multiple of 16");
    // (no buffer to decode into, or too small for it: an error, not a launch. A matrix decoded just in time for a role
    //  with no stage buffer (a role the load sized none for) wrote through a null pointer and hung the GPU for minutes
    //  (tools/gemm_check.cpp on the 35B-A3B, 2026-11-28); no model reaches it today)
    // (the header: 8 words a group and superblock for the per-32 types (decode.cl HSTR), 10 for the rest, the mins form
    //  (W8_MINS: d, dmin, the scales, the mins) included: w8_bytes_h's size; the Researcher's review of 7f87999)
    const size_t need_h = is_per32_type(type) && !mins ? w8_bytes_h(N, K) / 10 * 8 : w8_bytes_h(N, K);
    if (!dq || !dh || dq->size < w8_bytes_q(N, K) || dh->size < need_h)
      throw std::runtime_error("decode_w8: no buffers of " + std::to_string(w8_bytes_q(N, K)) + " + " + std::to_string(need_h) +
                               " bytes to decode " + std::to_string(N) + " x " + std::to_string(K) + " into");
    // big-codebook types decode faster per superblock with the codebook in local memory; the rest per 32-block
    // one work-item per (row, superblock): the superblock is vector-loaded into registers and the codebook staged in
    // local memory (27B, 11K prompt: IQ3_S / IQ4_XS / IQ3_XXS 5.8 -> 2.2 s than a per-32-block kernel)
    static const bool by_type = getenv("ARC_PROF_W8TYPE") != nullptr;  // (profiling: decode time per weight type)
    const std::string nm = by_type ? std::string("decode_w8_") + ggml_type_name(type) : std::string("decode_w8");
    // Q8_0 / Q4_0 with their vector block decoder (vblock, decode_w8_vb): 3x faster than decode_w8_sb. (For the
    // codebook types it was slower: each lane loads its own superblock, 16 cache lines per load instruction.)
    size_t lx = 256;
    while (N % lx) lx /= 2;
    const bool vb = lx >= 64 && (type == GGML_Q8_0 || type == GGML_Q4_0);
    // whole rows of up to 16 superblocks, staged in local memory with coalesced loads (decode_w8_sl): types without
    // mins (Qwen3.6 35B prompt experts, 2048-token chunk: IQ3_XXS 1038 -> 518 ms, IQ4_XS 433 -> 303 ms)
    const int nsb = K / 256;
    // (--prof's bytes: the raw rows read, the W8 form written, its header 8 or 10 words a row and superblock)
    const uint64_t dec_bytes = (uint64_t)N * nsb * (raw_padded_sb_bytes(type) + 256 + (is_per32_type(type) && !mins ? 32 : 40));
    const bool sl = !w8_requant(type) && nsb <= 16 && N % 16 == 0 &&
                    16 * nsb * raw_padded_sb_bytes(type) <= 32768 && type != GGML_IQ1_M && type != GGML_IQ1_S;
    if (sl) {
      cl_kernel k = kernel("decode", w8dec_grf() + "-DQT=" + std::to_string(type) + " -DSL_NSB=" + std::to_string(nsb) +
                                         (iq3t ? " -DIQ3T" : ""), "decode_w8_sl");
      set_args(k, 0, raw, N, K, tabs_, dq, dh);
      size_t g1 = (size_t)N * nsb, l1 = (size_t)16 * nsb;
      launch_bytes(dec_bytes);
      run(nm.c_str(), k, 1, &g1, &l1);
      return;
    }
    cl_kernel k = kernel("decode", (vb ? w8dec_grf() : w8sb_grf(type, mins)) + "-DQT=" + std::to_string(type) +
                         (iq3t ? " -DIQ3T" : "") + (mins ? " -DW8_MINS" : "") + (vb ? std::string() : w8sb_defs()),
                         vb ? "decode_w8_vb" : "decode_w8_sb");
    set_args(k, 0, raw, N, K, tabs_, dq, dh);
    size_t gws[2] = {(size_t)N, (size_t)K / 256}, lws[2] = {lx, 1};
    launch_bytes(dec_bytes);
    run(nm.c_str(), k, 2, gws, lws);
  }

  // prompt kernels at 256 registers (gemm::GpuDefaults::w8dec_grf256, chunk_grf256; ARC_PROMPT_GRF=128 / 256): the W8
  // decode's option, and that of the kernels both prompt chunks and single tokens run, whose 1-8 rows stay at 128
  static std::string prompt_grf(bool by_kind) {
    static const int e = getenv("ARC_PROMPT_GRF") ? atoi(getenv("ARC_PROMPT_GRF")) : 0;
    return e == 256 || (e != 128 && by_kind) ? "-cl-intel-256-GRF-per-thread " : "";
  }
  std::string w8dec_grf() const { return prompt_grf(gemm_defaults().w8dec_grf256); }
  std::string chunk_grf(int T) const { return T > 8 ? prompt_grf(gemm_defaults().chunk_grf256) : std::string(); }
  // decode_w8_sb's loops unrolled (gemm::GpuDefaults::w8sb_unroll; ARC_W8SB_UNROLL=0 / 1) and its register file:
  // w8dec_grf's, and 256 for requantized Q4_K / Q2_K where w8sb_q4k256 says so (zero/gemm/kind_defaults.h, the
  // scratch counts)
  static int w8sb_unroll_env() {
    static const int e = getenv("ARC_W8SB_UNROLL") ? (atoi(getenv("ARC_W8SB_UNROLL")) != 0 ? 1 : 0) : -1;
    return e;
  }
  bool w8sb_unroll() const { return w8sb_unroll_env() >= 0 ? w8sb_unroll_env() == 1 : gemm_defaults().w8sb_unroll; }
  std::string w8sb_defs() const { return w8sb_unroll() ? " -DW8_UNROLL" : ""; }
  std::string w8sb_grf(uint32_t type, bool mins) const {
    return w8sb_unroll() && (type == GGML_Q4_K || type == GGML_Q2_K) && !mins && gemm_defaults().w8sb_q4k256
               ? "-cl-intel-256-GRF-per-thread " : w8dec_grf();
  }

  // Gemma's final logit soft-capping happens in the output head's GEMV (heads only ever see <= 8 rows).
  // (head: the product is the output head, the plan's GemvParams / GemvMtParams::head)
  std::string head_defs(bool head) const {
    if (!head || hp.softcap <= 0.0f || q2_nocap_) return "";
    char b[48];
    snprintf(b, sizeof b, " -DSOFTCAP=%.9ef", hp.softcap);
    return b;
  }
  // (the define of a weight's kernels for its raw layout: tiled IQ3_S rows, ARC_IQ3S_TILE, engine_load.h upload_padded)
  static std::string iq3t_def(const GpuWeight& w) { return w.iq3t ? " -DIQ3T" : ""; }
  // (A/B: an env var set to 256 builds that kernel with the large register file; same results, other speed)
  static std::string grf_env(const char* var) {
    const char* e = getenv(var);
    return e && std::string(e) == "256" ? std::string("-cl-intel-256-GRF-per-thread ") : std::string();
  }
  // C[:, c_off : c_off+N] (+)= act * W^T for the current chunk. A single token uses the raw-row GEMV.
  // acc: 0 = store, 1 = accumulate into C, 2 = C = silu(C) * result (fused SwiGLU, GEMM path only)
  // ---- two int8 passes (Gemma 4, always; QUEUE F21.4): every activation row is stored twice by quant_store16,
  // the int8 values and, at fixed offsets in the same buffers, their rounding residual in int8; a matrix product
  // runs on both and adds them (the f32 reference simulating this: Gemma 4 26B KL 0.0985 -> 0.0053 together with
  // two-pass attention). The offsets come from alloc_buffers' sizes (max_chunk rows of the widest input).
  bool q2_ = false;
  bool frows_ = false;  // (the float K / V rows (f16 K, f16 V) and f32 queries of attn_fa_g: Gemma 4's two-pass mode)
  // (the K rows in f16 (ops.cl -DK_F16): Qwen3 dense (ARC_Q3_KF32=1: f32) and Gemma 4 since 2026-11-11 (ARC_G4_KF16=0: f32))
  bool kf16_ = false;
  size_t kc_bytes() const { return kf16_ ? 2 : 4; }
  // (two-pass matmul inputs: Gemma 4's mode, and Flash Next's dense matmuls with ARC_FN_Q2=1, an F21.13 experiment:
  //  363-token KL against f32 0.0483 -> 0.0384, 4K prompt 191 -> 160 tok/s; its experts stay one pass)
  bool q2mm_ = false;
  // (Gemma 4 E2B / E4B prompts: the global layers' attention on the int8 K / V copy, attn_ps, instead of the float
  //  attention; f32 reference simulation, 480 tokens: KL 0.00081 -> 0.00145 with q / K / V / P rounded as attn_ps
  //  does; 13,921-token prompt: attn_global 11.8 s of 29.7 s GPU. Generation stays float. ARC_G4_ATT8=0: off)
  bool g4_att8_ = false;
  cl_mem qf_ = nullptr, mh2_ = nullptr;
  cl_mem msum_ = nullptr;  // (two-pass mode: the down input.s per-16 sums, int16 [F / 16][S], the residual.s after; moe_quant -DMSUM)
  size_t q2m_hq_ = 0, q2m_sc_ = 0;  // (the experts' down input: residual offsets in mhq_ / mhsc_, bytes)
  bool q2_off_ = false;
  bool q2_nocap_ = false;  // (the output head's two passes run without their softcap epilogue)
  cl_mem fa_part_ = nullptr;  // (attn_fa_g -DFA_SPLIT partials: 8 rows x heads x 64 splits x (head dim + 2) floats)
  cl_mem fa_cnt_ = nullptr;   // (attn_fa -DFA_FCOMB: the splits finished per row and head group, back to 0 after each)
  bool q2_fuse_ = false, q2_fused_ = false;  // (matmul -> matmul1: run the fused two-pass GEMV; it ran)
  size_t q2_aq_ = 0, q2_sc_ = 0, q2_ab_ = 0;  // bytes
  std::string q2_defs_;
  void q2_init() {
    q2_ = hp.gemma;  // (Gemma 4's only mode since 2026-10-22: KL < 0.01 against f32, the one-pass mode removed)
    if (hp.hc && fn_precise()) q2_ = true;  // (Flash Next's precise mode: two passes, the experts too)
    // (Qwen3 dense: float attention as well, the int8 one is far off: f32 reference, 72-token prompt, q / K / V rounded
    //  to int8 per row KL 0.159, per 32 values 0.123; f16 K / V 0.0066 with the int8 matmul inputs)
    frows_ = (q2_ && hp.gemma) || hp.qwen3;
    // (Gemma 4 E2B / E4B (per-layer embeddings): one int8 pass for the matmuls, the float attention kept; the
    //  user's limit is KL 0.015 and the one-pass E4B measured 0.0010 with int8 attention as well (2026-10-23).
    //  ARC_G4_Q2MM=1: two passes there too, as before)
    // (ARC_G4_ONE=1: one pass on any Gemma 4, to measure its KL)
    const bool g4_one = hp.gemma && ((hp.n_ple > 0 && !(getenv("ARC_G4_Q2MM") && atoi(getenv("ARC_G4_Q2MM")) != 0)) ||
                                     (getenv("ARC_G4_ONE") && atoi(getenv("ARC_G4_ONE")) != 0));
    // (Qwen3 dense, Qwen3-ASR: two passes too. 72-token prompt against f32: one pass KL 0.0064 prompt / 0.0093 decode,
    //  two passes < 0.00001; 2048-token prompt 1376 -> 901 tok/s, generation 24.5 -> 22.2 tok/s. ARC_Q3_Q2=0: one pass)
    const bool q3_one = getenv("ARC_Q3_Q2") && atoi(getenv("ARC_Q3_Q2")) == 0;
    q2mm_ = (q2_ && !g4_one) || (hp.hc && getenv("ARC_FN_Q2") && atoi(getenv("ARC_FN_Q2")) > 0) || (hp.qwen3 && !q3_one);
    g4_att8_ = q2_ && hp.gemma && hp.n_ple > 0 && !(getenv("ARC_G4_ATT8") && atoi(getenv("ARC_G4_ATT8")) == 0);
    if (!q2mm_) return;
    const size_t M = max_chunk;
    const int maxK = aq_max_k();
    q2_aq_ = M * maxK;
    q2_sc_ = M * (maxK / 32) * 4;
    q2_ab_ = M * (maxK / 16) * 2;
    q2_defs_ = " -DQ2_AQ=" + std::to_string(q2_aq_) + " -DQ2_SC=" + std::to_string(q2_sc_ / 4) + " -DQ2_AB=" +
               std::to_string(q2_ab_ / 2);

  }
  // the longest row written into aq_ (the shared expert's input, and the MTP head's 2 * n_embd, count too)
  int aq_max_k() const {
    return std::max({hp.n_embd, 2 * hp.n_embd, std::max(hp.n_ff, mtp_g_ff_), hp.ssm_d_inner, std::max(hp.n_head, mtp_g_nh_) * hp.head_dim, hp.hce(), hp.n_ff_exp_pad, hp.n_ff_shexp});
  }
  void matmul(const char* name, const GpuWeight& w, int Mp, cl_mem C, int ldc, int c_off, int acc, bool act32,
              const std::source_location plan_loc = std::source_location::current()) {
    const PlanScope plan_scope(this, &w, plan_loc);  // (ARC_GEMM_PLAN=1: this weight's type and memory, and its caller)
    // (the output head with a logit softcap: the cap applies to the sum of both passes, not to each; the head GEMVs
    //  cap in their epilogue, so both run without it and softcap_rows caps the sum)
    const bool cap = q2mm_ && !q2_off_ && &w == &lm_head_ && hp.softcap > 0.0f;
    q2_nocap_ = cap;
    // (one token: the GEMV runs both passes over one read of the weights, -DQ2F; it says so in q2_fused_)
    q2_fuse_ = q2mm_ && !q2_off_ && cur_T_ <= 4;  // (2-4 tokens: gemv_mt_v only, see matmul1)
    q2_fused_ = false;
    matmul1(name, w, Mp, C, ldc, c_off, acc, act32);
    q2_fuse_ = false;
    if (!q2mm_ || q2_off_) return;
    if (acc > 1) throw std::logic_error(std::string("two-pass activations with a fused epilogue: ") + name);
    if (!q2_fused_) {
      const cl_mem a = aq_, s = asc_, b = absum_;
      aq_ = from(a, q2_aq_);
      asc_ = from(s, q2_sc_);
      absum_ = from(b, q2_ab_);
      matmul1(name, w, Mp, C, ldc, c_off, 1, act32);
      aq_ = a;
      asc_ = s;
      absum_ = b;
    }
    if (cap) {
      q2_nocap_ = false;
      if (cur_T_ > 8) throw std::logic_error("two-pass output head over more than 8 rows (no softcap there)");
      cl_kernel k = kernel("ops", "", "softcap_rows");
      int ld = cur_T_ == 1 ? 0 : ldc, off = c_off, N = w.N;
      float cp = hp.softcap;
      set_args(k, 0, C, ld, off, N, cp);
      size_t gws[2] = {((size_t)N + 255) / 256 * 256, (size_t)cur_T_};
      run(name, k, 2, gws, nullptr);
    }
  }
  // A matrix in host memory (plan_tight): the one-token GEMV's piece size in MB, 0 = one launch (matmul1, #99).
  // ARC_HOST_GEMV_MB read once; the default for this engine's GPU at each call (4 on a discrete card, 0 on an iGPU)
  double host_gemv_mb() const {
    static const double env = getenv("ARC_HOST_GEMV_MB") ? std::max(0.0, atof(getenv("ARC_HOST_GEMV_MB"))) : -1.0;
    return env >= 0 ? env : zrt::integrated() ? 0.0 : 4.0;
  }
  std::string host_gemv_note() const {
    const double mb = host_gemv_mb();
    if (mb <= 0) return "in one launch";
    char b[64];
    snprintf(b, sizeof b, "in pieces of at most %.4g MB (ARC_HOST_GEMV_MB)", mb);
    return b;
  }
  // One pass of a dense matrix: the planner's pick (plan_dense, zero/gemm/layer.h: today's tests, in today's order) run
  // by its route's function, with the shared layer off and on alike. Each route function sets its GemmRouteScope: the
  // layer's route and its spill record, nothing with the layer off
  void matmul1(const char* name, const GpuWeight& w, int Mp, cl_mem C, int ldc, int c_off, int acc, bool act32) {
    gemm::Plan p = plan_dense(w, Mp, acc, act32);
    gemm_check_plan(gemm::OpKind::Dense, p, name, &w);  // (the layer on: its catalog entry, ARC_GEMM_PLAN's line)
    if (zrt::launch_stats)  // (the activation-bytes budget from the plan's values, gemm_op.h act_bytes; runz prints it)
      gemm::act_bytes_n.fetch_add(gemm::act_bytes(p, (uint64_t)w.K, (uint64_t)w.N, (uint64_t)cur_T_, (uint64_t)Mp, acc),
                                  std::memory_order_relaxed);
    switch (p.route) {
      case gemm::Route::HostCpuGemv:
        if (mm_host_cpu(name, w, Mp, C, c_off, acc)) return;
        plan_gemv(w, p.gemv);  // (not reached: host_cpu_gemv takes what host_cpu_takes said; the GPU's GEMV if not)
        return mm_gemv(name, w, p.gemv, Mp, C, c_off, acc, act32);
      case gemm::Route::Gemv: return mm_gemv(name, w, p.gemv, Mp, C, c_off, acc, act32);
      case gemm::Route::GemvMt: return mm_gemv_mt(name, w, p.mt, Mp, C, ldc, c_off, acc);
      default: break;
    }
    // (the GEMM kernels write C a sub-group's 16 floats at a time with block writes, which need 16-byte aligned
    //  addresses: a row stride or column offset that is not a multiple of 4 floats would write wrong places without
    //  an error. Every model's shapes are multiples of 16 today; this keeps a new one from breaking it silently)
    if (ldc % 4 || c_off % 4)
      throw std::runtime_error(std::string("gemm ") + name + ": row stride " + std::to_string(ldc) + " / column offset " +
                               std::to_string(c_off) + " not a multiple of 4 floats (16-byte block writes)");
    if (p.route == gemm::Route::H8) {  // (ARC_H8=1, zero/engine_h8.h; h8_takes, the same test as layer_ffn's)
      const GemmRouteScope rs(*this, gemm::Route::H8);
      return h8_matmul(name, w, Mp, C, ldc, c_off, acc, act32);
    }
    mm_tile(name, w, p.tile, Mp, C, ldc, c_off, acc, act32);
  }
  // the CPU's share of one token: a matrix in host memory computed by the CPU (ARC_HOST_CPU=1, zero/cpu/engine_hostcpu.h)
  bool mm_host_cpu(const char* name, const GpuWeight& w, int Mp, cl_mem C, int c_off, int acc) {
    const GemmRouteScope rs(*this, gemm::Route::HostCpuGemv);  // (builds and launches no kernel)
    if (!host_cpu_gemv(w, Mp, C, c_off, acc)) return false;
    rd_bytes += raw_bytes(w);
    if (profile) {  // (the CPU's time in the profile, a row of its own: "gemm_up (CPU)")
      const std::string n = std::string(name) + " (CPU)";
      prof_ms[n] += hcpu_last_ms_;
      prof_n[n]++;
    }
    return true;
  }
  // (--prof's bytes, zero/engine.h launch_bytes: the bytes a launch reads and writes at least once, its weight's
  //  form as that kernel reads it, the activations' int8 rows and their per-32 scales, the output's floats (read too
  //  when added to, a > 0). A GEMM's tiles may read a weight more than once through the caches: the figure is the
  //  traffic it must have, so its GB/s is the least the kernel moved)
  static uint64_t gemv_bytes(uint64_t weight, uint64_t K, uint64_t N, uint64_t T, int acc) {
    return weight + T * (K + K / 32 * 4) + T * N * 4 * (acc ? 2 : 1);
  }
  // (a GEMM piece over Kp values of its rows: the int8 weight values, hdr bytes of scales per row and superblock, the
  //  int8 activations with their per-32 scales, the output)
  static uint64_t gemm_bytes(uint64_t Kp, uint64_t N, uint64_t M, uint64_t hdr, int acc) {
    return N * Kp + N * (Kp / 256) * hdr + M * (Kp + Kp / 32 * 4) + M * N * 4 * (acc ? 2 : 1);
  }
  // (the W8 form's header bytes per row and superblock, decode.cl HSTR: 8 words for the per-32 Q8_0 form, 10 else)
  static uint64_t w8_hdr_bytes(int gemm_qtype) { return gemm_qtype == (int)GGML_Q8_0 ? 32 : 40; }
  // (--prof's bytes of int8 attention: a position's K and V in one kv head, hd int8 values each and their f32 scales,
  //  one a row (Qwen, SB = 1) or hd / 64 (Gemma 4's rings, sb_opt). A launch reads each kv head's positions in its
  //  range at least once, its rows' int8 queries and scales, and writes its output: the split partials (o and the two
  //  softmax terms a split, head and row) or o_'s floats)
  //  (ARC_KV_V4R: V in 4 bits, hd / 2 bytes)
  uint64_t kv_pos_bytes(int hd) const {
    if (kv_v4r() && hd == 256) return (uint64_t)hd + hd / 2 + 8;
    return 2ull * ((uint64_t)hd + 4ull * (hp.swa_rings ? hd / 64 : 1));
  }
  // (--prof's operations of attention, 2026-12-08: the (row, key) pairs of rows p0 .. p0 + T - 1, each seeing keys
  //  0 .. its position, at most keep of them (the sparse masks' top keys; 0: all), and per pair and query head 2 x hd
  //  for Q K and 2 x hd for P V)
  static uint64_t attn_pairs(int p0, int T, int keep) {
    uint64_t s = 0;
    for (int t = 0; t < T; ++t) {
      const uint64_t seen = (uint64_t)p0 + t + 1;
      s += keep > 0 ? std::min<uint64_t>(seen, (uint64_t)keep) : seen;
    }
    return s;
  }
  static uint64_t attn_ops(int nq, int hd, int p0, int T, int keep) { return 4ull * hd * nq * attn_pairs(p0, T, keep); }
  // (float attention's bytes: each kv head's positions' K (kc_bytes a value) and f16 V once, the f32 query rows read
  //  and the output rows written)
  uint64_t attn_f_bytes(int nkv, int hd, int npos, int rows, int nq) const {
    return (uint64_t)nkv * std::max(0, npos) * hd * (kc_bytes() + 2) + 2ull * rows * nq * hd * 4;
  }
  uint64_t attn_bytes(int nkv, int hd, int npos, int rows, int nq, int splits) const {
    const uint64_t out = splits > 0 ? (uint64_t)rows * splits * nq * (hd + 2) * 4 : (uint64_t)rows * nq * hd * 4;
    return (uint64_t)nkv * std::max(0, npos) * kv_pos_bytes(hd) + (uint64_t)rows * nq * (hd + 4) + out;
  }
  // (DeltaNet's recurrence (gdn_recur, gdn_chunk): the state read and written once (its buffer), each row's conv output
  //  (C floats: q, k, v) and gates (2 x nv) read, its Di floats written)
  static uint64_t gdn_bytes(cl_mem S, int T, int C, int nv, int Di) {
    return 2ull * (S ? S->size : 0) + (uint64_t)T * ((uint64_t)C + 2ull * nv + Di) * 4;
  }
  // (attn_combine: a row's split partials read, its output row written)
  static uint64_t attn_comb_bytes(int hd, int nq, int splits) {
    return (uint64_t)splits * nq * (hd + 2) * 4 + (uint64_t)nq * hd * 4;
  }

  // Activation layout for a GEMM input: per-32 scales for sensitive inputs, the single-token GEMV, or on request.
  int act32_for(bool sensitive) const { return (cur_T_ <= 8 || sensitive || opt.act32_all) ? 1 : 0; }

  void rmsnorm_quant(cl_mem x, int row_off, cl_mem w, int K, int Mp, int T, int act32,
                     const std::source_location plan_loc = std::source_location::current()) {
    const PlanFrom plan_from(this, plan_loc);  // (ARC_GEMM_PLAN=1: the model file's line, zero/gemm_plan.h)
    h8_pre_live_ = false;  // (aq_ gets new rows: rmsnorm_h8's rotation is no longer theirs; audit 2026-11-14 I3)
    float eps = hp.eps;
    int wh = 0;
    set_args(k_rmsnorm_, 0, x, row_off, w, K, Mp, T, eps, aq_, asc_, absum_, big_, wh, act32);
    size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
    if (wide_rows(T)) {  // (a work-group per 16 superblocks, each summing the row itself; the valid rows only)
      gws[0] = 256 * (size_t)((K / 256 + 15) / 16);
      gws[1] = (size_t)T;
    }
    // (--prof's bytes: the valid rows' floats and the norm weight read; the int8 rows, their scales (per 32 or 256)
    //  and per-16 sums written, and H8R's float copy where the engine keeps one, H8F)
    launch_bytes((uint64_t)T * K * 4 + (uint64_t)K * 4 +
                 (uint64_t)T * (K + K / (act32 ? 32 : 256) * 4 + K / 16 * 2 + (h8f_off_ ? (uint64_t)K * 4 : 0)));
    run("rmsnorm_quant", k_rmsnorm_, 2, gws, lws);
  }

  // ---------------------------------------------------------------- forward pieces
  void embed(const int* tokens, int T, int Mp) {
    cur_T_ = T;
    attn_in_ready_ = ffn_in_ready_ = false;
    const size_t row_bytes = tok_embd_->nbytes / hp.n_vocab;
    if (hp.hc || hp.ds41) {  // Flash Next, DeepSeek-V4.1: hc_n copies of the embedding per row
      const int W = hp.hce(), E = hp.n_embd;
      std::fill(x_host_.begin(), x_host_.begin() + (size_t)Mp * W, 0.0f);
#pragma omp parallel for if (T > 64)
      for (int t = 0; t < T; ++t) {
        if (tokens[t] < 0 || tokens[t] >= hp.n_vocab) continue;
        float* r = &x_host_[(size_t)t * W];
        dequant_row(tok_embd_->type, tok_embd_->data + (size_t)tokens[t] * row_bytes, E, r);
        for (int c = 1; c < hp.hc_n; ++c) memcpy(r + (size_t)c * E, r, (size_t)E * 4);
      }
      const float* const* med = media_rows(tokens, T);
      if (med)
        for (int t = 0; t < T; ++t)
          if (med[t])
            for (int c = 0; c < hp.hc_n; ++c) std::copy(med[t], med[t] + E, &x_host_[(size_t)t * W + (size_t)c * E]);
      // (Flash Next's one-token step: from staging, no round trip, as below (design-step-waits.md step 2). Not
      //  DeepSeek-V4.1's yet: its ds_prepare writes wait anyway, and it is not on the laptop to check bit for bit)
      if (T == 1 && !hp.ds41)
        write_nowait(nw_x_, x_, 0, x_host_.data(), (size_t)Mp * W * 4);
      else
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, x_, CL_TRUE, 0, (size_t)Mp * W * 4, x_host_.data(), 0, nullptr, nullptr));
      if (hp.ds41) ds_prepare(tokens, T);
      if (has_ple()) ple_embed_tokens(tokens, T, med);
      return;
    }
    std::fill(x_host_.begin(), x_host_.begin() + (size_t)Mp * hp.n_embd, 0.0f);
    const float* const* med = media_rows(tokens, T);
    raw_rows_.clear();
    if (med && hp.inkling)
      for (int t = 0; t < T; ++t) raw_rows_.push_back(med[t] != nullptr);
#pragma omp parallel for if (T > 64)
    for (int t = 0; t < T; ++t) {
      if (med && med[t]) {  // (an image's row as given, as forward_embd copies it)
        std::copy(med[t], med[t] + hp.n_embd, &x_host_[(size_t)t * hp.n_embd]);
        continue;
      }
      if (tokens[t] < 0 || tokens[t] >= hp.n_vocab) continue;
      dequant_row(tok_embd_->type, tok_embd_->data + (size_t)tokens[t] * row_bytes, hp.n_embd,
                  &x_host_[(size_t)t * hp.n_embd]);
      if (hp.gemma) {  // Gemma scales the embeddings by sqrt(n_embd)
        const float sc = std::sqrt((float)hp.n_embd);
        for (int i = 0; i < hp.n_embd; ++i) x_host_[(size_t)t * hp.n_embd + i] *= sc;
      }
      if (hp.n_ple) {  // per-layer token embeddings, scaled by sqrt(n_ple)
        const size_t np = (size_t)hp.n_ple * hp.n_layer, rb = ple_tok_embd_->nbytes / hp.n_vocab;
        float* dst = &ple_host_[(size_t)t * np];
        dequant_row(ple_tok_embd_->type, ple_tok_embd_->data + (size_t)tokens[t] * rb, (int)np, dst);
        const float sc = std::sqrt((float)hp.n_ple);
        for (size_t i = 0; i < np; ++i) dst[i] *= sc;
      }
    }
    // blocking: x_host_ is refilled by the next chunk while this write may still be queued behind earlier work. A
    // one-token step: from staging of its own, no round trip (write_nowait, design-step-waits.md step 2)
    if (T == 1) {
      write_nowait(nw_x_, x_, 0, x_host_.data(), (size_t)Mp * hp.n_embd * 4);
    } else {
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, x_, CL_TRUE, 0, (size_t)Mp * hp.n_embd * 4, x_host_.data(), 0, nullptr,
                                    nullptr));
    }
    if (hp.n_ple) {
      if (T == 1)
        write_nowait(nw_ple_tok_, ple_tok_, 0, ple_host_.data(), (size_t)T * hp.n_ple * hp.n_layer * 4);
      else
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, ple_tok_, CL_TRUE, 0, (size_t)T * hp.n_ple * hp.n_layer * 4,
                                      ple_host_.data(), 0, nullptr, nullptr));
      ple_inputs(T, Mp);
    }
  }

  int prof_group_ = -1;  // ARC_PROF_LAYERS=n: profile names carry the layer group (il / n)
  void run_layer(Layer& L, int T, int Mp) {
    static const int pg = getenv("ARC_PROF_LAYERS") ? atoi(getenv("ARC_PROF_LAYERS")) : 0;
    prof_group_ = pg > 0 ? L.il / pg : -1;
    // (the hang marker's layer= and rows=, #114: two stores a layer, src/gpu_fail.h. Kept after the layer: the launches
    //  are asynchronous and a hang shows at a later wait, so the marker names the last layer queued, as kernel= names
    //  the last kernel queued)
    gpufail::last_layer.store(L.il, std::memory_order_relaxed);
    gpufail::last_rows.store(T, std::memory_order_relaxed);
    struct Reset { int& g; ~Reset() { g = -1; } } reset{prof_group_};
    if (hp.gemma) {  // (ARC_DUMP_ROWS after each half as below: before 2026-12-03 this branch returned first, #125)
      layer_gemma_attn(L, T, Mp);
      if (dbg_rows) dbg_row(T - 1);
      layer_gemma_ffn(L, T, Mp);
      if (dbg_rows) dbg_row(T - 1);
      return;
    }
    if (hp.ds41) return ds_layer(L, T, Mp);
    if (hp.inkling) {  // (Inkling 2: the whole looped graph on the first layer, zero/engine_inkling.h)
      if (&L == &layers_.front()) ink_forward(T, Mp);
      return;
    }
    if (hp.hc) {  // Flash Next: each block reads the mixed streams and adds its output to every stream
      // (ARC_HC_RINV: each combine tagged 2 il + block; a mixer takes the streams' 1 / rms from the combine just before
      //  it, the tag it names: the previous layer's FFN combine, none before the first layer or the PLE layer's block)
      if (L.il == hp.ple_layer) ple_block(L, T, Mp);
      // (ARC_HC_LFUSE: the previous layer's FFN combine, left to this mixer (below); a pending one for another layer
      //  belongs to rows a cancel discarded: dropped)
      const int cmb0 = hc_pend_ld_ >= 0 && hc_pend_il_ + 1 == L.il ? hc_pend_ld_ : -1;
      hc_pend_ld_ = -1;
      hc_mix(L.hc_norm[0], L.hc_down[0], L.hc_up[0], T, Mp, act32_for(false), 0,
             L.il == hp.ple_layer ? -1 : 2 * L.il - 1, cmb0);
      if (dfl_) dfl_capture(L.il - 1, T, Mp, true);  // (quantized again for fc: the same rows, aq_ unchanged)
      if (hp.recurrent(L.il)) layer_gdn(L, T, Mp);
      else layer_attn(L, T, Mp);
      // (ARC_HC_CFUSE: one row's combine done inside the FFN mixer right after it, hc_mix's cmb_ld; not with the debug
      //  rows, which read the streams between. A prompt chunk's inside the mixer's norm: ARC_HC_CNORM)
      const bool cfuse = hc_ctake_ok(T) && !dbg_rows;
      if (!cfuse) hc_combine(L.hc_down[0].N, T, 2 * L.il);
      if (dbg_rows) dbg_row(T - 1);
      hc_mix(L.hc_norm[1], L.hc_down[1], L.hc_up[1], T, Mp, 1, 0, 2 * L.il, cfuse ? L.hc_down[0].N : -1);
      static const int dbg_mix = getenv("ARC_DBG_MOE") ? atoi(getenv("ARC_DBG_MOE")) : -1;
      if (L.il == dbg_mix && T > 1) {  // (debug: the FFN mixer's output and inject logits of the last row)
        const int E = hp.n_embd, LD = L.hc_down[1].N;
        std::vector<float> a(E), b(LD);
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, hco_, CL_TRUE, (size_t)(T - 1) * E * 4, E * 4, a.data(), 0, nullptr, nullptr));
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, hc_lo_, CL_TRUE, (size_t)(T - 1) * LD * 4, LD * 4, b.data(), 0, nullptr, nullptr));
        FILE* f = fopen("mix_dbg_gpu.bin", "wb");
        fwrite(a.data(), 4, E, f); fwrite(b.data() + hp.hc_lr, 4, hp.hc_n, f); fwrite(b.data(), 4, hp.hc_lr, f);
        fclose(f);
      }
      layer_moe(L, T, Mp);
      // (ARC_HC_LFUSE, 2026-12-09: one row's FFN combine done inside the next layer's attention mixer, as ARC_HC_CFUSE
      //  does the attention combine inside the FFN mixer: one launch fewer a layer, bit for bit. Only where the next
      //  run_layer is the next layer on the same row: not the last layer (the head, a layer split's stage end and the
      //  MTP head read the streams), not before the PLE layer (its block reads them first), not with the debug rows
      //  or DFlash2's capture, not in the chunked prompt loop (forward_chunks: another chunk's layer comes between))
      if (hc_lfuse_ok(L, T) && !dbg_rows && !dfl_) {
        hc_pend_ld_ = L.hc_down[1].N;
        hc_pend_il_ = L.il;
        return;
      }
      hc_combine(L.hc_down[1].N, T, 2 * L.il + 1);
      if (dbg_rows) dbg_row(T - 1);
      if (dfl_) dfl_capture(L.il, T, Mp);
      return;
    }
    if (hp.recurrent(L.il)) layer_gdn(L, T, Mp);
    else if (tp_att_idle_) tp_attn_idle();  // (ARC_TP_ATT_KVSPLIT: no attention here, nor its weights or KV cache)
    else layer_attn(L, T, Mp);
    if (dbg_rows) dbg_row(T - 1);
    if (hp.moe) layer_moe(L, T, Mp);
    else layer_ffn(L, T, Mp);
    if (dbg_rows) dbg_row(T - 1);
    if (dfl_) dfl_capture(L.il, T, Mp);
  }
  // (debug: the residual stream's row r after each half of every layer, to compare two decode paths)
 public:
  bool dbg_rows = false;
  std::vector<std::vector<float>> dbg_;
 private:
  void dbg_row(int r) {
    std::vector<float> v(hp.hce());
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, x_, CL_TRUE, (size_t)r * hp.hce() * 4, v.size() * 4, v.data(), 0, nullptr,
                                 nullptr));
    dbg_.push_back(std::move(v));
  }

#include "engine_gemma.h"  // (Gemma 4 layers)

  // x_ = (x_ + rmsnorm(big_) * w) * s over the first T rows, then the next GEMV input from the new x_ (rmsnorm * w2,
  // or plain with norm2 = false) into aq_ / asc_ / absum_
  void add_norm_quant(cl_mem w, int T, int Mp, float s, cl_mem w2, bool norm2, int act32,
                      const std::source_location plan_loc = std::source_location::current()) {
    const PlanFrom plan_from(this, plan_loc);  // (ARC_GEMM_PLAN=1: the model file's line)
    // (registers for the row's superblocks of each sub-group only: ANQ_MAX 4 spilled 3.7 KB per thread)
    if (!k_add_nq_) k_add_nq_ = kernel("ops", "-DANQ_MAX=" + std::to_string((hp.n_embd / 256 + 15) / 16), "add_norm_quant");
    int E = hp.n_embd, nrm = norm2 ? 1 : 0, MM = Mp, a32 = act32;
    float eps = hp.eps, sc = s;
    set_args(k_add_nq_, 0, x_, big_, w, E, eps, sc, w2, nrm, MM, aq_, asc_, absum_, a32);
    size_t gws[2] = {256, (size_t)T}, lws[2] = {256, 1};
    run("add_rmsnorm", k_add_nq_, 2, gws, lws);
  }
  // A 1-8 token pass's row kernels that quantize for the next GEMV (swiglu_quant on the Qwen and MoE paths,
  // rmsnorm_quant, gated_norm_quant, attn_gate_quant): their superblocks over many work-groups, the valid rows only
  // (the GEMVs read only those), instead of one work-group per padded row, where one Xe core did a whole row: a Pro
  // B60's 27B spent 15 us on each of 64 swiglu_quant a token and 7 us on each of 129 rmsnorm_quant (issue #4,
  // 2026-11-09). The same arithmetic per superblock: bit-identical. ARC_WIDE_ROWS=0: as before 2026-11-10
  bool wide_rows(int T) const {
    static const bool on = !getenv("ARC_WIDE_ROWS") || atoi(getenv("ARC_WIDE_ROWS")) != 0;
    return on && T <= 8 && cur_T_ <= 8;
  }
  // a row kernel of K columns (arguments set) with one sub-group per superblock of the T valid rows
  void run_rows_wide(const char* name, cl_kernel k, int K, int T,
                     const std::source_location loc = std::source_location::current()) {
    size_t gws[2] = {(size_t)16 * (K / 256), (size_t)T}, lws[2] = {16, 1};
    run(name, k, 2, gws, lws, loc);
  }
  // launches k_swiglu_ (arguments set) over K columns: a work-group per padded row for prompt chunks, one sub-group
  // per superblock of the T valid rows for single-token passes (the GEMVs read only those rows)
  void run_rows_quant(const char* name, int K, int T, int Mp) {
    if (T <= 8) {
      size_t gws[2] = {(size_t)16 * (K / 256), (size_t)T}, lws[2] = {16, 1};
      run(name, k_swiglu_, 2, gws, lws);
    } else {
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      run(name, k_swiglu_, 2, gws, lws);
    }
  }
  // RoPE table of the current rows (pos .. pos + T - 1) for the sliding (0) or global (1) layers, computed once per
  // pass (T <= 8) or per chunk
  cl_mem rope_table(int type, int hd, float base, cl_mem ff, int T) {
    if (rt_pos_[type] == pos && rt_T_[type] == T) return rope_tab_[type];
    if (!k_rope_tab_) k_rope_tab_ = kernel("ops", "", "rope_table");
    int h = hd, p0 = pos, uff = ff ? 1 : 0;
    float b = base;
    set_args(k_rope_tab_, 0, rope_tab_[type], h, p0, b, ff ? ff : rope_tab_[type], uff);
    size_t gws[2] = {(size_t)hd / 2, (size_t)T};
    run("attn_prep", k_rope_tab_, 2, gws, nullptr);
    rt_pos_[type] = pos;
    rt_T_[type] = T;
    return rope_tab_[type];
  }

  // quantizes rows of an f32 matrix (K columns) for a GEMM / GEMV input, without normalization
  void quant_rows(cl_mem src, int K, int Mp, int T, int act32) {
    int KK = K, MM = Mp, TT = T, a32 = act32, fused = 1, gelu = 0;
    set_args(k_swiglu_, 0, src, KK, MM, TT, aq_, asc_, absum_, a32, fused, gelu);
    size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
    run("quant", k_swiglu_, 2, gws, lws);
    h8_last_K_ = -1;  // (new rows in aq_: an H8Share scope's rotation is no longer theirs)
  }

  // Gemma 4 E2B/E4B: per-layer inputs of the current chunk = combination of a per-layer token embedding and a
  // projection of the (scaled) token embedding. ple_tok_ was uploaded by embed().
  void ple_inputs(int T, int Mp) {
    const int E = hp.n_embd, NP = hp.n_ple * hp.n_layer, a32 = act32_for(false);
    quant_rows(x_, E, Mp, T, a32);
    linear("gemm_ple_model", ple_model_proj_, Mp, ple_, NP, 0, 0, a32);
    if (!k_ple_comb_) k_ple_comb_ = kernel("ops", "", "ple_combine");
    int nl = hp.n_layer, TT = T;
    float pre = 1.0f / std::sqrt((float)E), eps = hp.eps, post = 1.0f / std::sqrt(2.0f);
    set_args(k_ple_comb_, 0, ple_, ple_tok_, ple_proj_norm_, nl, TT, pre, eps, post);
    size_t gws[2] = {(size_t)16 * hp.n_layer, (size_t)T}, lws[2] = {16, 1};
    run("ple", k_ple_comb_, 2, gws, lws);
  }

  // x_ = (x_ + rmsnorm(big_) * w) * s over the first T rows (Gemma sandwich norm + residual + layer scale)
  void add_rmsnorm(cl_mem w, int T, float s, const std::source_location plan_loc = std::source_location::current()) {
    const PlanFrom plan_from(this, plan_loc);  // (ARC_GEMM_PLAN=1: the model file's line)
    if (!k_add_norm_) k_add_norm_ = kernel("ops", "", "add_rmsnorm");
    int E = hp.n_embd;
    float eps = hp.eps, sc = s;
    set_args(k_add_norm_, 0, x_, big_, w, E, eps, sc);
    size_t gws[2] = {256, (size_t)T}, lws[2] = {256, 1};
    run("add_rmsnorm", k_add_norm_, 2, gws, lws);
  }

  // Flash-decoding of query rows 0..T-1 (positions pos0..pos0+T-1, keys up to each row's position, from
  // pos - win + 1 with a window) of one layer into o_. Keys are split so that at least ~512 sub-groups run. When a
  // work-group of 128+ items can cover the q heads of up to 4 rows (attn_split), each K/V tile goes through SLM once
  // for all of them; otherwise (few q heads per kv head) rows go one by one through attn_decode, whose head slices
  // share the reads through L1.
  void attn_decode_rows(const char* name, Layer& L, int cap, int nkv, int hpg, int hd, int pos0, int T, int win,
                        int n_q_heads = 0) {
    // the Gemma 4 assistant drafter's layers (n_q_heads given) keep the original kernels and split choices
    const bool drafter = n_q_heads != 0;
    // heads per sub-group: one at HD 512 (registers); else as the prompt kernels. (Gemma 4's own layers run their
    // float attention in layer_gemma_attn; only its assistant drafter comes here)
    const int hs = hd >= 512 ? 1 : attn_hs_for(hpg), nsp = hpg / hs;
    // (the split's values are the attention plan's since 2026-12-05, zero/gemm/attn_plan.h: the GPU kind's entry, or
    //  ARC_ATTN_PLAN's keys dsg / dsmax / dgrf / kw8 / ds / dslen / dsfrom, or the switches below; the Gemma 4 assistant
    //  drafter's layers read the same values, as they read the switches before)
    // (experiments: ARC_ATTN_DEC_GRF=128 builds the decode attention kernels with the default register file, twice
    //  the threads per EU; ARC_ATTN_DEC_SG sets the sub-groups the key split aims for, default 512, at most 512: apart_
    //  holds that many splits a row, audit 2026-11-18; ARC_ATTN_DEC_SMAX the keys a split at most, default 256)
    const gemm::AttnPlan& ap = attn_plan();
    const std::string dec_grf = ap.dec_grf128 ? std::string() : std::string("-cl-intel-256-GRF-per-thread ");
    const int dec_sg = ap.dec_sg, dec_smax = ap.dec_smax;
    // (ARC_ATTN_DEC_KW8=1, 2026-11-23, opt-in: attn_decode's K tile in 8-word block reads, ops_attn.cl -DDEC_KW8, bit
    //  for bit; the Qwen shapes with one scale a row and up to 3 q heads a sub-group)
    const bool dec_kw8 = ap.dec_kw8;
    auto opts = [&](int tpw, int hs_ = 0) {
      return dec_grf + (dec_kw8 ? "-DDEC_KW8 " : "") + "-DHD=" + std::to_string(hd) + " -DHPG=" + std::to_string(hpg) +
             " -DHS=" + std::to_string(hs_ ? hs_ : hs) + " -DTPW=" + std::to_string(tpw) + sb_opt(hd) +
             (drafter ? std::string() : v4r_opt());  // (ARC_KV_V4R: the model's own cache only)
    };
    // split length: the longest (fewest partials to combine, up to smax) that still gives `target` sub-groups
    auto pick_split = [&](int lo, int plast, int sg_per_split, int smax, int target, int& S, int& kstart, int& ns) {
      S = smax;
      while (S > 32 && ((plast - lo / S * S) / S + 1) * nkv * sg_per_split < target) S /= 2;
      kstart = lo / S * S;
      ns = (plast - kstart) / S + 1;
    };
    int nn = n_q_heads ? n_q_heads : hp.n_head, hdd = hd, cp = cap, w = win;
    for (int r0 = 0; r0 < T;) {
      const int left = T - r0;
      // Qwen3.6 35B (8 q heads per kv head, 256-dim heads, one scale per row): attn_dsplit, 4 q heads per sub-group
      // and the dims split over 4 sub-groups, one row per launch as attn_decode before: bench/attn_dec_bench at 64K
      // 1.16 -> 0.94 ms per layer. The keys split in fixed pieces of 256 from position 0 and each row's P bound covers
      // only its own keys (-DROWVMT), so a verification row gets exactly the values of decoding its token alone.
      // 4B / 9B (4 per kv head, +7 %) and 27B (6, +4 %) keep attn_decode / attn_split, which read the K/V of up to 4
      // verification rows once. ARC_QWEN_DSPLIT=0: never, =1: every Qwen model (2 heads per sub-group, 2 rows).
      const int qwen_ds = ap.ds;  // (ARC_QWEN_DSPLIT, the plan's ds: -1 the rules)
      // (2026-11-23: on discrete Alchemist cards also the 4B / 9B / 27B from ARC_QWEN_DSPLIT_FROM positions on, 16,384
      //  by default (-1: never), in the =1 form. skipzx-lab's A770, the 27B at 92K: attention 369.8 / 373.6 -> 307.9 ms,
      //  generation 14.64-14.88 -> 15.12 tok/s; KL against the default path at 16K / 32K / 64K, 256 positions each: max
      //  0.0045, top token 98.8 %, #45. A row decides by its own position, and a group of rows never straddles it.
      //  The kind's entry since 2026-12-05 (ds_from: Alchemist's, and DG1's as before; -1 elsewhere)
      const int ds_from_env = ap.ds_from;
      const bool alch_ds = qwen_ds < 0 && hpg < ap.ds_hpg && ds_from_env >= 0;
      if (!drafter && !hp.gemma && hd == 256 && hpg % 2 == 0 &&
          (qwen_ds == 1 || (qwen_ds < 0 && hpg >= ap.ds_hpg) || (alch_ds && pos0 + r0 >= ds_from_env))) {
        const int hg = hpg % 4 == 0 && qwen_ds != 1 ? 4 : 2, n = hg == 4 ? 1 : std::min(left, 2), tr = n, nsub = 4;
        const int sgs = hpg / hg * nsub, lsz = 16 * sgs;
        const int lo = win ? std::max(0, pos0 + r0 - win + 1) : 0, plast = pos0 + r0 + n - 1;
        const int qs_len = ap.ds_len;  // (ARC_QWEN_DS_S, at least 256: apart_ holds ctx / 256 + 1 splits)  // (experiment)
        const int S = qs_len, kstart = lo / S * S, ns = (plast - kstart) / S + 1;
        int p0 = pos0 + r0, nv = n, q0 = r0, SS = S, ks = kstart, nss = ns;
        cl_kernel k = kernel("ops", opts(1) + " -DHG=" + std::to_string(hg) + " -DNSUB=" + std::to_string(nsub) +
                                        " -DTR=" + std::to_string(tr) + " -DROWVMT", "attn_dsplit");
        set_args(k, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cp, nn, p0, nv, apart_, w, ks, SS, nss, q0);
        size_t gws[2] = {(size_t)ns * lsz, (size_t)nkv}, lws[2] = {(size_t)lsz, 1};
        launch_bytes(attn_bytes(nkv, hd, plast - lo + 1, n, nn, ns), attn_ops(nn, hd, pos0 + r0, n, win));
        v4w_arg(k, L);
        run(name, k, 2, gws, lws);
        for (int m = 0; m < n; ++m) {
          int orow = r0 + m, prow = m;
          set_args(k_attn_comb_, 0, apart_, nss, nn, o_, orow, hdd, prow);
          size_t g1 = (size_t)nn * hd, l1 = 64;
          launch_bytes(attn_comb_bytes(hd, nn, ns));
          run("attn_combine", k_attn_comb_, 1, &g1, &l1);
        }
        r0 += n;
        continue;
      }
      int tpw = 1;
      // (A single token takes attn_decode when 16 * nsp < 128, and attn_split over several rows splits the keys
      // differently (its split length follows the rows' sub-groups), so MTP / DFlash2 output drifted from plain
      // decoding once the context needs more than one split: Qwen3.6 35B after ~40 tokens of a 2K prompt, Qwen3.8
      // 27B from the first verified token after 1,097 (logits 1.39 apart). Verification rows of every Qwen model now
      // go through attn_decode one by one, as single tokens do.)
      if (16 * nsp >= 128 || drafter)
        while (tpw < T - r0 && tpw < 4 && 16 * nsp * tpw * 2 <= 512) tpw *= 2;  // apart_ holds 4 rows of partials
      int n = std::min(tpw, T - r0);
      // (the rows below ARC_QWEN_DSPLIT_FROM stop at it: the ones past it take attn_dsplit, as when decoded alone)
      if (!drafter && !hp.gemma && hd == 256 && hpg % 2 == 0 && alch_ds && pos0 + r0 + n > ds_from_env)
        n = std::max(1, ds_from_env - (pos0 + r0));
      if (16 * nsp * tpw >= 128) {
        const int lsz = 16 * nsp * tpw, plast = pos0 + r0 + n - 1, lo = win ? std::max(0, pos0 + r0 - win + 1) : 0;
        int S, kstart, ns, p0 = pos0 + r0, nv = n, q0 = r0;
        pick_split(lo, plast, lsz / 16, dec_smax, dec_sg, S, kstart, ns);
        cl_kernel k = kernel("ops", opts(tpw), "attn_split");
        set_args(k, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cp, nn, p0, nv, apart_, w, kstart, S, ns, q0);
        size_t gws[2] = {(size_t)ns * lsz, (size_t)nkv}, lws[2] = {(size_t)lsz, 1};
        launch_bytes(attn_bytes(nkv, hd, plast - lo + 1, n, nn, ns), attn_ops(nn, hd, pos0 + r0, n, win));
        if (!drafter) v4w_arg(k, L);
        run(name, k, 2, gws, lws);
        for (int m = 0; m < n; ++m) {
          int orow = r0 + m, prow = m;
          set_args(k_attn_comb_, 0, apart_, ns, nn, o_, orow, hdd, prow);
          size_t g1 = (size_t)nn * hd, l1 = 64;
          launch_bytes(attn_comb_bytes(hd, nn, ns));
          run("attn_combine", k_attn_comb_, 1, &g1, &l1);
        }
      } else {
        // (ARC_KV_V4R_WIN's form at 3 q heads a sub-group spilled: the laptop's driver (32.0.101.9175) 5,664 bytes a
        //  thread at HPG 6, the 27B. With the window it takes 2 heads a sub-group there (1 where 2 does not divide
        //  hpg): 0 scratch, each head's sums as before. 2026-12-10)
        const int hs_d = !drafter && kv_v4w() && hs > 2 ? (hpg % 2 == 0 ? 2 : 1) : hs, nsp_d = hpg / hs_d;
        cl_kernel kd = kernel("ops", opts(1, hs_d), "attn_decode");
        for (int t = r0; t < r0 + n; ++t) {
          const int p = pos0 + t, lo = win ? std::max(0, p - win + 1) : 0;
          int S, kstart, ns, pp = p, row = t, prow = 0;
          const int nsp = nsp_d;  // (the launch's sub-groups a kv head, for this form)
          pick_split(lo, p, nsp, dec_smax, dec_sg, S, kstart, ns);
          set_args(kd, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cp, nn, pp, apart_, row, w, kstart, S);
          size_t gws[2] = {(size_t)ns * 16, (size_t)(nkv * nsp)}, lws[2] = {16, (size_t)nsp};
          launch_bytes(attn_bytes(nkv, hd, p - lo + 1, 1, nn, ns), attn_ops(nn, hd, p, 1, win));
          if (!drafter) v4w_arg(kd, L);
          run(name, kd, 2, gws, lws);
          set_args(k_attn_comb_, 0, apart_, ns, nn, o_, row, hdd, prow);
          size_t g1 = (size_t)nn * hd, l1 = 64;
          launch_bytes(attn_comb_bytes(hd, nn, ns));
          run("attn_combine", k_attn_comb_, 1, &g1, &l1);
        }
      }
      r0 += n;
    }
  }

#include "engine_flashnext.h"  // (Qwen3.8 Flash Next)
#include "engine_ds41.h"  // (DeepSeek-V4.1-Flash)
#include "engine_inkling.h"  // (Inkling 2, docs/inkling2.md)
#include "engine_dspark.h"  // (its DSpark drafter, I2 step 6)

#include "engine_qwen.h"  // (Qwen layers)
#include "mgpu/engine_tp_shard.h"  // (multi-GPU, zero/mgpu/: this engine as one shard of a model split over GPUs)
#include "xe2/engine_xe2.h"  // (tuning switches for GPUs with XMX, zero/xe2/; off on the iGPUs)
#include "engine_outch.h"  // (the residual's outlier channel kept exact, ARC_OUTCH=1, opt-in)
#include "engine_h8.h"  // (H8 prompt GEMMs, QUEUE 31.12: Hadamard-rotated int8, ARC_H8=1)
#include "cpu/engine_hostcpu.h"  // (the weights in host memory computed by the CPU for one token, ARC_HOST_CPU=1)
#include "cpu/engine_xcpu.h"  // (one token's expert-cache misses computed by the CPU, ARC_XCPU)
#include "xe2/engine_xw.h"  // (the H8R GEMM on XMX with wider tiles, QUEUE 33.4: by default with h8_auto_ / the 140T preset; ARC_GEMM_XW)

#include "npu/engine_npu.h"  // (the NPU experiment: a share of the Qwen FFN's gate / up on the NPU, ARC_NPU=1)

#include "xe2/engine_moe_xw.h"  // (the expert GEMMs on XMX from the raw rows, ARC_MOE_RG_XMX: the plan's X1)
#include "xe2/engine_ink_x.h"  // (Inkling 2's prompt attention on XMX, ARC_ATTN_PLAN=tile=3)
#include "engine_moe.h"  // (Mixture-of-experts FFN (qwen35moe, Flash Next, Gemma 4 26B))

  // Final norm of rows [r0, r0 + n) of x_ (per-32 layout, as the GEMVs expect; the f32 rows are also written to
  // `hout` when given), then the lm_head: logits_ row i belongs to x_ row r0 + i.
  // (hw: another head than lm_head_, the drafts' reduced one (ARC_MTP_VOCAB, engine_drafters.h); its N logits a row)
  void head_rows(int r0, int n, cl_mem normw, cl_mem hout, const GpuWeight* hw = nullptr) {
    const GpuWeight& H = hw ? *hw : lm_head_;
    const int nl = hw ? hw->N : n_logits();
    const int saved = cur_T_;
    cur_T_ = n;
    if (hp.ds41) {  // DeepSeek-V4.1: the streams collapsed with the last FFN site's pre, then the output norm
      ds_collapse(ds_mixF_, 0, normw, r0, n, 16);
      linear(hw ? "lm_head_draft" : "lm_head", H, 16, logits_, nl, 0, 0, true);
      cur_T_ = saved;
      return;
    }
    if (hp.hc) {  // Flash Next: the final mixer of the streams is the output norm
      // (the MTP head reads the rows' residual streams before the mixer, hc * E floats each: QUEUE F34)
      if (hout && mtp_block_) {
        const size_t W4 = (size_t)hp.hce() * 4;
        CL_CHECK(clEnqueueCopyBuffer(cl_.queue, x_, hout, (size_t)r0 * W4, 0, (size_t)n * W4, 0, nullptr, nullptr));
      }
      hc_mix(out_hc_norm_, out_hc_down_, out_hc_up_, n, 16, 1, r0, 2 * hp.n_layer - 1);  // (after the last FFN combine)
      linear(hw ? "lm_head_draft" : "lm_head", H, 16, logits_, nl, 0, 0, true);
      cur_T_ = saved;
      return;
    }
    float eps = hp.eps;
    int E = hp.n_embd, M = 16, nn = n, wh = hout ? 1 : 0, a32 = 1;
    set_args(k_rmsnorm_, 0, x_, r0, normw, E, M, nn, eps, aq_, asc_, absum_, hout ? hout : big_, wh, a32);
    size_t gws[2] = {256, (size_t)n}, lws[2] = {256, 1};
    // (--prof's bytes, as rmsnorm_quant's: the rows and the norm weight read, the int8 rows, per-32 scales and per-16
    //  sums written, and the f32 rows to hout when asked)
    launch_bytes((uint64_t)n * E * 4 + (uint64_t)E * 4 + (uint64_t)n * (E + E / 32 * 4 + E / 16 * 2 + (hout ? (uint64_t)E * 4 : 0)));
    run("rmsnorm_quant", k_rmsnorm_, 2, gws, lws);
    linear(hw ? "lm_head_draft" : "lm_head", H, 16, logits_, nl, 0, 0, true);
    if (hp.inkling) ink_mask_logits(n, nl);  // (the head's rows past the vocabulary)
    cur_T_ = saved;
  }
  void head(int T) { head_rows(T - 1, 1, out_norm_, has_mtp ? hlast_ : nullptr); }

#include "engine_drafters.h"  // (Speculative decoding)
#include "mgpu/engine_tp_draft.h"  // (tensor split's MTP draft step, moved from engine_drafters.h)
#include "gemm_check.h"  // (tools/gemm_check.cpp: today's GEMM forms against CPU references at random sizes)
#include "engine_compact.h"  // (a generated token's logits compacted on the GPU: docs/design-step-waits.md step 5)

 private:
};

#include "mgpu/engine_tp.h"  // (multi-GPU: TpEngine)
#include "mgpu/engine_pp.h"  // (multi-GPU by layers: PpEngine, --split layer)
