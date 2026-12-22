// inferzero: the subset of the OpenCL API the engine uses (it began as an OpenCL engine), implemented on Level Zero, so that
// zero/engine.h (begun as a copy of the OpenCL engine's src/engine.h) runs unchanged on top of it. Buffers are device USM allocations (a sub-buffer is
// a pointer into its parent), commands go to one in-order immediate command list (the same order as the former OpenCL engine's in-order
// OpenCL queue, hence the same results), and kernels are the native binaries of the OpenCL compiler: built through
// OpenCL.dll (loaded under other names) and the kernel cache (%USERPROFILE%\.inferzero\kernels) is the one the OpenCL engine used.
#pragma once
#include "../src/app_dir.h"
#include "../src/kcache.h"
#include "../src/gpu_order.h"
#include "ze_min.h"
#include "../src/dep_steps.h"  // (ARC_LAUNCH_STATS=2: the steps that wait for each other)
#include "io_beat.h"  // (g_kernel_builds: a program build counted as a split model's sign of life, ClRt::build)
#include "../src/load_progress.h"  // (kernel_compiled: the warm-up's count)
#include "gemm/kind.h"  // (gemm::kind_of: ARC_GRF=256 ignored on Xe-LP, zrt::grf_xe_lp)
#include "gemm/kind_defaults.h"  // (gemm::ze_unordered_default: a GPU's kernel lists, zrt::unordered)
#ifdef _WIN32
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi.lib")
#endif
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <source_location>
#include <stdexcept>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_uint cl_bool;
typedef cl_ulong cl_bitfield;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_map_flags;
typedef cl_ulong cl_queue_properties;
typedef cl_uint cl_device_info;
typedef cl_uint cl_profiling_info;
typedef cl_uint cl_buffer_create_type;

namespace zrt { struct Dev; }
struct ZMem {
  char* ptr;
  size_t size;
  bool owner;
  zrt::Dev* d = nullptr;  // (the GPU it was made on: freed there)
  // (a model matrix not uploaded, gemm_check's load without the weights (EngineOptions::no_weights): its name, no
  //  memory behind it (ptr null). A kernel argument, a copy, a read, a write, a fill, a map or a sub-buffer of it stops
  //  with this name instead of reaching address 0 on the GPU; zrt::absent_buffer)
  std::string absent;
  // (runz --spill-dry: a buffer whose read during a dry pass is expected, the logits the scan does not look at; any
  //  other read then reads what no kernel wrote and says so, zrt::dry_read_note)
  bool dry_read_ok = false;
  // (where Engine::buf made it, file:line: ARC_XPLACE=2 / 3 name a buffer by it, issue #123)
  const char* site_file = nullptr;
  unsigned site_line = 0;
  size_t guard = 0;  // (ARC_ZE_GUARD: the guard zone's bytes after size, zrt::guard_check)
};
struct ZKernel {
  ze_kernel_handle_t k;
  std::string name;
  std::string opts;  // (its program's build options: ARC_GEMM_PLAN=1's log, zero/gemm_plan.h)
  uint32_t gx = 0, gy = 0, gz = 0;  // group size last set
  // the value each argument was last given (as passed to Level Zero: a buffer as its device pointer then, which the
  // engine's slots repoint): the same value again is not set again (a launch keeps the arguments it was appended with)
  // (gen: zrt::mem_gen when it was set. Level Zero takes a buffer argument's allocation when it is set, not only its
  //  address: after a free, a new buffer at the same address must be set again, see zrt::mem_free)
  struct Arg { uint8_t sz = 0; bool set = false; uint32_t gen = 0; unsigned char v[16]; };
  std::vector<Arg> args;
  // (ARC_GRF's per-kernel override, a test: k is the kernel built at grf_ovr registers, alt the same kernel as its
  //  program was built, given every argument too. A launch asking more work-items than k takes (grf_max) swaps them
  //  for good: the override refused for that kernel, said once. zrt::grf_spec)
  ze_kernel_handle_t alt = nullptr;
  int grf_ovr = 0;
  uint32_t grf_max = 0;
  // (ARC_GRF=all=...: no alt made ahead; grf_own is the program built at all='s register file, whose own build is made
  //  only when a launch is refused, and grf_args every argument set so far (the last value each), set on that build
  //  then. A local-memory argument (no value) is kept as its size)
  struct ZProg* grf_own = nullptr;
  struct GrfArg { bool set = false, local = false; size_t sz = 0; std::vector<unsigned char> v; };
  std::vector<GrfArg> grf_args;
  // (the rebuild on spill, zrt::spill_rebuild_on: k is the kernel built again at 256 registers because its 128 build
  //  spilled with this driver, alt that 128 build; the same failsafe as ARC_GRF's (grf_ovr 256, grf_max), said as such)
  bool spill_rb = false;
  dep::Args dep;                    // (ARC_LAUNCH_STATS=2: its buffers and the ones it writes,
  std::vector<uint64_t> dep_bytes;  //  and the bytes of the buffer each argument has now)
  // (runz --kernel-kit, zero/kernel_kit.h: each argument's last value as Level Zero was given it, a buffer as its
  //  device pointer, local memory as its size alone; kept only while zrt::kit is on)
  struct KitArg { size_t sz = 0; bool local = false; std::vector<unsigned char> v; };
  std::vector<KitArg> kit_args;
  std::vector<ZMem*> guard_args;  // (ARC_ZE_GUARD: each buffer argument's buffer, zrt::guard_check)
};
// indirect: built with -DXCACHE (see kernel()); bin_bytes: the native binary's size (bench/xw_peak --all: the code a
// variant compiles to, a measure of its instructions). src / grf_alt: ARC_GRF's per-kernel list only (the source kept to
// build the program again at the other register file, and those builds)
struct ZProg {
  ze_module_handle_t m;
  bool indirect = false;
  std::string opts;
  size_t bin_bytes = 0;
  std::string src;
  ZProg* grf_alt[2] = {nullptr, nullptr};  // (at 128, at 256)
  // (ARC_GRF=all=...: the options the engine asked for, when all= changed their register file, and the builder that
  //  makes that build later, zrt::grf_refuse)
  std::string own_opts;
  void* grf_rt = nullptr;
  ZProg* (*grf_rebuild)(void* rt, ZProg* p) = nullptr;
  // (the rebuild on spill: the source of a program built at 128, kept to build it again at 256 if one of its kernels
  //  spills; one copy per distinct source, shared by its programs, ClRt::src_keep)
  std::shared_ptr<const std::string> src_keep;
  std::map<std::string, dep::Args> dep;  // (ARC_LAUNCH_STATS=2: its kernels' buffers, from the binary)
  ZProg* narrow = nullptr;  // (its narrower form's build, zrt::narrow_form, made by ClRt::spill_rebuild)
};
typedef ZMem* cl_mem;
typedef ZKernel* cl_kernel;
typedef ZProg* cl_program;
typedef struct _z_queue* cl_command_queue;
typedef struct _z_context* cl_context;
typedef struct _z_device* cl_device_id;
typedef struct _z_platform* cl_platform_id;
typedef struct _z_event* cl_event;

#define CL_SUCCESS 0
#define CL_TRUE 1
#define CL_FALSE 0
#define CL_DEVICE_GLOBAL_MEM_SIZE 0x101F
#define CL_MEM_READ_WRITE (1 << 0)
#define CL_MEM_WRITE_ONLY (1 << 1)
#define CL_MEM_READ_ONLY (1 << 2)
#define CL_MEM_USE_HOST_PTR (1 << 3)
#define CL_MEM_ALLOC_HOST_PTR (1 << 4)
#define CL_MEM_COPY_HOST_PTR (1 << 5)
#define CL_MAP_READ (1 << 0)
#define CL_MAP_WRITE (1 << 1)
#define CL_BUFFER_CREATE_TYPE_REGION 0x1220
#define CL_PROFILING_COMMAND_START 0x1282
#define CL_PROFILING_COMMAND_END 0x1283
struct cl_buffer_region { size_t origin, size; };

// (an OpenCL-style call of the shim that failed: the same way out as ZE_CHECK's ze_fail, its error line through the log,
//  the failure hook (the GPU and RAM numbers, the marker) and gpufail's exit code, not a bare _Exit(1): table B finding
//  5, 2026-12-02, a CL error was neither a hang nor a lost device to the launchers. _Exit: exit() runs destructors
//  under running threads)
[[noreturn]] inline void cl_fail(int e, const char* file, int line, const char* expr) {
  char d[512];
  snprintf(d, sizeof d, "inferzero error %d at %s:%d: %s", e, file, line, expr);
  LOG_ERR("%s\n", d);
  if (ze_fail_hook) ze_fail_hook();
  fflush(stderr);
  _Exit(gpufail::Other);
}
#define CL_CHECK(expr)                                                \
  do {                                                                \
    cl_int _e = (expr);                                               \
    if (_e != CL_SUCCESS) cl_fail(_e, __FILE__, __LINE__, #expr);    \
  } while (0)

// ---- the runtime state: one context for every GPU of the driver; per GPU (Dev) its device, one in-order immediate
// command list, its buffers. A thread works on zrt::D(): the device its zrt::cur names, device 0 when it set none (the
// server's threads, Whisper / Qwen3-ASR, the expert prefetch); a multi-GPU shard's thread sets its own (engine_tp.h).
namespace zrt {
struct Mapping;
struct Dev {
  ze_device_handle_t dev = nullptr;
  ze_command_list_handle_t cl = nullptr;
  int q_ord = 0, q_idx = 0;  // (cl's queue group and queue: ARC_TP_SIM spreads its shards over the GPU's queues)
  std::unordered_set<ZMem*> mems;
  uint64_t global_mem = 0;
  // device USM allocated by the engine (atomic: the expert prefetch thread and a split model's shards allocate and free
  // on a Dev while another thread counts or prints it, the gemm-plan memory line among them; audit 2026-11-28)
  std::atomic<uint64_t> device_bytes{0};
  char* stage = nullptr;      // host USM bounce buffer for reads / writes
  size_t stage_n = 0;
  // (held from staging() until the bounce buffer's copy is over: the Dev is the GPU's, not a thread's, and another
  //  thread on it (the server's speech model, the expert prefetch) could grow or fill the buffer meanwhile)
  std::mutex stage_mu;
  ze_command_list_handle_t cl_copy = nullptr;  // (see copy_list)
  const char* cl_copy_kind = "";
  ze_event_handle_t copy_ev[4] = {};  // (see copy_event)
  // (integrated() / xehpc() / hw_threads(), read once: they were a zeDeviceGetProperties each call, ~660 a token per
  //  shard on the GEMV path, and a split model's shard threads called them together: 4 B60s' 27B step 18.4 -> 48.8 ms,
  //  issue #4, 2026-11-21)
  int integ = -1, xehpc_dev = -1, copy_grp = -2;  // (copy_grp: its copy-only queue group, -1 none, -2 not read yet)
  int64_t hw_thr = -1, pci_id = -1;
  char pci[24] = "";  // (its PCI address, ze_pci_address: the hang marker's pci=, read at open; "" when not known)
  // (ARC_LAUNCH_STATS: kernels appended since the immediate list's last cut, zrt::cut_note; atomic: the expert cache's
  //  prefetch thread waits on this GPU too)
  std::atomic<uint32_t> ls_k{0};
  // (host syncs of `cl` that finished: everything appended before one has run. Engine::write_nowait uses its staging
  //  again only once this has moved on since its copy; design-step-waits.md step 2)
  std::atomic<uint64_t> sync_gen{0};
  // (the hang marker's queued= lines, src/gpu_fail.h queued_lines: the kernels appended to cl since its last host sync
  //  that finished, qk_n of them, the newest kQueued in qk. Written by the launching thread, read only after a fault;
  //  host bookkeeping only, the GPU's work unchanged)
  gpufail::Queued qk[gpufail::kQueued] = {};
  std::atomic<uint32_t> qk_n{0};
  ze_command_list_handle_t cl_tp = nullptr;  // (see tp_copy_list)
  ze_event_handle_t tp_ev[32] = {};          // (see tp_event)
  std::vector<ze_event_handle_t> ev_free;  // (see ev_get)
  size_t ev_total = 0;                     // (total events created in ev_pools, for idle checks)
  // (a long prompt's progress: an event after each layer, passed in order by the sync() that waits anyway: mark_add)
  std::vector<ze_event_handle_t> mark_ev;
  std::vector<int64_t> mark_v;
  uint64_t mark_w = 0, mark_r = 0;       // (marks queued; marks passed)
  uint64_t mark_from = 0;                // (the first mark that is mark_fn's, see marks_for)
  std::function<void(int64_t)> mark_fn;  // (called with a mark's value once the GPU has passed it: inside sync(), so it
                                         //  must not throw nor use the engine; may be empty)
  double ev_ns_per_tick = 0;
  uint64_t ev_mask = ~0ull;
  std::vector<Mapping>* maps = nullptr;  // (see clEnqueueMapBuffer)
  int index = 0;
  // (a split model's GPUs, zero/mgpu/engine_tp.h: sync() gives up after this long, or once *abort is set because
  //  another GPU failed, instead of waiting forever for a GPU that hangs; one GPU: no limit, as always)
  // (atomic: TpEngine sets and restores them while a thread it gave up on may still be waiting in sync())
  std::atomic<uint64_t> sync_timeout_ns{UINT64_MAX};
  std::atomic<const std::atomic<bool>*> abort{nullptr};
  std::atomic<std::atomic<bool>*> fault{nullptr};  // (set when a wait gave up on its GPU: the split model is not trusted again)
  // (a second Dev of the same GPU with lists of its own, a split model's sum thread (ARC_TP_OVERLAP, zero/mgpu/
  //  engine_tp.h): its waits take the limit, abort and fault of this GPU's own Dev, which TpEngine sets and disarms)
  Dev* guard = nullptr;
  Dev& g() { return guard ? *guard : *this; }
  // (ARC_BATCH, see zrt::batch_max: the regular lists kernels are recorded into, each appended to `cl` when full and
  //  signalling `done` when it has run; `rec` the one being recorded, rec_n kernels in it, rec_cap its size)
  struct RecList { ze_command_list_handle_t l = nullptr; ze_event_handle_t done = nullptr; bool used = false; };
  std::vector<RecList> rec_pool;
  int rec_next = 0, rec_cur = 0, rec_n = 0, rec_cap = 0;
  ze_command_list_handle_t rec = nullptr;
  bool cl_unordered = false;  // (true only when d.cl was created without the in-order flag, i.e. ARC_BATCH=0)
  // (this GPU's own ARC_BATCH default, from its own kind: tiered placement P0, 2026-11-20; -1 until known)
  int batch_def = -1;
  // (its kernel lists unordered by its kind's default, gemm::ze_unordered_default: 1 / 0, -1 not read yet; set when
  //  it opens, before its lists are made. ARC_ZE_UNORDERED wins, zrt::unordered. Each GPU of a split its own kind's:
  //  the order is a property of each GPU's own lists, and launch groups are single-GPU only, zrt::grouping)
  int unord = -1;
  int batch_gpu = -1;  // (batch_def as the GPU's kind set it, before a model's choice: Engine::init, #194)
  int batch_said = -1;  // (the model's choice last logged: one line a change, not one per engine init)
  // (a GPU of another Level Zero driver than GPU 0's, a layer split's stage (#57: a B60 and an A770 on two drivers):
  //  that driver's context, which its memory, modules, lists and events are made in; null: the shared ctx)
  ze_context_handle_t zctx = nullptr;
  ze_driver_handle_t zdrv = nullptr;  // (that driver; null: zrt::driver's, as GPU 0)
  bool zctx_iso = false;  // (1-device context via zeContextCreateEx for --split layer: 1x WDDM non-local mapping)
  // (batch_append_for's answer for this GPU, looked up once: batching() asks it at every launch)
  mutable std::atomic<void*> batch_app{nullptr};
  mutable std::atomic<int> batch_app_known{0};
};
// a wait that gave up (Dev::sync_timeout_ns / abort): the split model's shards are out of step afterwards
struct GpuWaitError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// the launch this thread is appending (src/crash_log.h prints it when the process crashes inside the driver's
// append: its kernel, sizes and arguments, and which 8-byte arguments lie in no live buffer of this GPU). A split
// model's GPU has a thread of its own, so this is also the last kernel launched on that GPU: its hang message and
// marker name it (2026-12-22, #131: the shared gpufail::last_kernel can be another GPU's)
inline thread_local const ZKernel* last_k = nullptr;
inline const char* last_k_name() { return last_k ? last_k->name.c_str() : nullptr; }
// runz --spill-scan (docs/spills.md): every distinct kernel and build options this process creates, with the driver's
// private and spill bytes (zeKernelGetProperties) and the phase that created it: 0 the load (its start checks and
// self-checks included), 1 a forward pass. Off unless runz sets spill_scan_on; one null test a kernel made otherwise
struct SpillScanRow {
  std::string name, opts;
  uint32_t priv = 0, spill = 0;
  int phase = 0;
};
inline std::atomic<bool> spill_scan_on{false};
inline std::atomic<int> spill_scan_phase{0};
// The rebuild on spill (ARC_SPILL_REBUILD, on by default; =0 off): a kernel built at 128 registers that the driver
// says spills (zeKernelGetProperties' spillMemSize) is built again at 256 and that build is used, once a kernel and
// options. Which forms spill depends on the driver's compiler (the 140T's moe_down_q Q6_K spilled 96 bytes with 26.05
// and none with 26.40), so a table made with one compiler cannot cover every user's: the driver's own count decides.
// The register file changes no arithmetic: bit for bit. Not on Xe-LP (no 256-register mode), not under runz
// --spill-scan (it reports the forms as the engine asks them), not for a kernel ARC_GRF decides (all=, or its name),
// and not for one whose family's switch asks for 128 (grf128_asked)
inline bool spill_rebuild_on() {
  static const bool on = !getenv("ARC_SPILL_REBUILD") || atoi(getenv("ARC_SPILL_REBUILD")) != 0;
  return on && !spill_scan_on.load(std::memory_order_relaxed);
}
// (ARC_SPILL_REBUILD=2, a test: every kernel taken as spilling and every rebuild or narrower form used where it builds,
//  so a GPU whose driver spills none of them still runs those builds; the logits must equal =0's bit for bit)
inline bool spill_rebuild_test() {
  static const bool t = getenv("ARC_SPILL_REBUILD") && atoi(getenv("ARC_SPILL_REBUILD")) == 2;
  return t;
}
// (a build option as a whole token of opts, or a token starting with t)
inline bool opt_has(const std::string& o, const std::string& t) {
  for (size_t p = o.find(t); p != std::string::npos; p = o.find(t, p + 1))
    if ((p == 0 || o[p - 1] == ' ') && (p + t.size() == o.size() || o[p + t.size()] == ' ')) return true;
  return false;
}
inline bool opt_prefix(const std::string& o, const std::string& t) {
  for (size_t p = o.find(t); p != std::string::npos; p = o.find(t, p + 1))
    if (p == 0 || o[p - 1] == ' ') return true;
  return false;
}
// Whether kernel `name`, built with o at 128 registers, is of a family whose switch asks for 128 by hand: such a kernel
// stays at 128 where it spills, for its owner's A / B (a Pro B50's 27B with ARC_GEMM_GRF=128 ran four gemm forms at 256
// all the same, catduckgnaf, #124). Only the 256 step is left out: the narrower forms keep the register file, and the
// spill is said as for any kernel
inline bool grf128_asked(const std::string& name, const std::string& o) {
  static const auto is128 = [](const char* var) {
    const char* e = getenv(var);
    return e != nullptr && (std::string(e) == "128" || std::string(e) == "-128");  // (-128: ARC_H8_GRF's, on any GPU)
  };
  static const bool gemm = is128("ARC_GEMM_GRF"), moe = is128("ARC_MOE_GRF"), gemv = is128("ARC_GEMV_GRF"),
                    gemv_mt = is128("ARC_GEMV_MT_GRF"), h8 = is128("ARC_H8_GRF"), xw = is128("ARC_GEMM_XW_GRF"),
                    x16 = is128("ARC_X16_GRF"), fx = is128("ARC_ATTN_FX_GRF"), dec = is128("ARC_ATTN_DEC_GRF"),
                    rg = is128("ARC_MOE_RG_GRF");
  if (opt_has(o, "-DKEEP_GRF128")) return true;  // (asked for this one product: ARC_HC_DOWN_GRF=128)
  if (name == "gemm" || name == "gemm_x8") return opt_has(o, "-DMOE_TILES") ? moe : gemm;
  if (name == "gemv" || name == "gemv_v") return gemv;
  if (name == "gemv_mt" || name == "gemv_mt_v") return gemv_mt;
  if (name == "gemm_xw" || name == "gemm_xw8") return xw;
  if (name == "gemm_x16") return x16;
  if (name == "attn_fx" || name == "attn_fxq") return fx;
  if (name == "attn_decode" || name == "attn_split" || name == "attn_dsplit") return dec;
  if (name == "moe_rg") return rg;
  return h8 && opt_prefix(o, "-DHB=");  // (h8_grf's kernels: h8.cl's, the rotated decode and norms)
}
// The forms measured faster at 128 registers though they spill there: built at 128, they stay (the MoE expert tiles of
// layouts 8 and 100 on XMX: gemm::moe_tiles_spill_ok's cards, zero/gemm/kind_defaults.h, and any asked for at 128)
inline bool grf128_measured(const std::string& name, const std::string& o) {
  return name == "gemm" && opt_has(o, "-DMOE_TILES") && opt_has(o, "-DXMX") &&
         (opt_has(o, "-DQTYPE=8") || opt_has(o, "-DQTYPE=100"));
}
// The rebuild on spill's second step, the narrower forms: a kernel that still spills with this driver at the register
// file it ends with (256, or 128 where 256 was no better or does not exist) is built once more with a few defines that
// keep fewer values live and change no sum's terms or order (bit for bit), and that build is used if it spills less.
// Not by default, because a driver that does not spill the usual form can be slower with the narrower one. One entry
// a form, each checked with ocloc 26.40 (no spill, the same instructions) and on the laptop (the same logits):
//  - gemm, the W8 layout 101 (IQ3-class weights) on DP4a at 16 tokens: -DTP=8, 8 tokens a step instead of 16 (gemm.cl
//    TP). ocloc 26.40 mtl-h / arl-h / dg2-g10 at 256: 15 scratch messages -> 0, 1,793 / 1,792 instructions; a 140T's
//    driver 26.44 spilled it 288 bytes a thread (tof06, #127). The laptop's driver (32.0.101.9175) does not spill it,
//    and there TP 8 was faster anyway: the 27B --act256 pp4096 A B B A 111.5 / 137.6 / 127.0 / 109.4 tok/s (2026-12-09)
//  - moe_rg, the DP4a form's 16-slot tile in two halves of 8 (-DRG_TH=8, decode_moe.cl; ARC_MOE_RG_TH=8's form: half
//    the sums live, the weights decoded twice, each slot's steps in the same order). zchef2k's A770 (#125, Linux,
//    compute runtime 26.05 / IGC 2.28.4) spilled the whole tile at 256 registers: Q4_K (-DQT=12 -DXCACHE) 896 bytes a
//    thread, Q5_K (-DQT=13) 288. ocloc 26.40 dg2-g10 builds both forms of QT 12 / 13 / 21 / 23 with -DXCACHE at 256
//    without a spill, so only a driver whose compiler spills the whole tile takes it. Not the XMX form (-DRG_XMX, its
//    8-lane -DRG_SG8, its 32 / 64-slot tiles), nor a form that sets RG_TH already (2026-12-10)
//  - attn_fa at 8 q heads a sub-group (the Linux B-series' default): its heads in two passes of 4 (-DFA_HP=2,
//    ops_attn.cl; the same grid, each head's sums in the same order). cbetti's B580 (#123, Linux, compute runtime
//    26.05) spilled the QSA forms 3,392 / 4,288 bytes a thread at 256 with FA_U1; the laptop driver's compiler for
//    bmg-g21 192 / 207 scratch messages -> 0 with it; ocloc 26.40 builds GQ 8 without a spill (2026-12-10)
//  - gemm's H8R layout (QTYPE 111, the H8 prompt GEMMs' default) on DP4a at 8 tokens a step instead of 16 (-DTP=8).
//    lact-lab's A770 (#125, Windows, 2026.12.11.02) printed it spilling 256 bytes a thread at 256 registers on every
//    27B prompt; ocloc 26.40 dg2-g10 / mtl-h build TP 16 and TP 8 at 256 without a spill (2,832 / 2,777
//    instructions). A token's dot product is one integer sum over K at either, so the results are the same bit for
//    bit. Not the XMX form, nor one with TM or TP set (2026-12-12)
// The defines to add to kernel `name` built with o, or nullptr; an empty name: any kernel (build() keeps the source)
inline const char* narrow_form(const std::string& name, const std::string& o) {
  if ((name.empty() || name == "gemm") && (opt_has(o, "-DQTYPE=101") || opt_has(o, "-DQTYPE=111")) &&
      !opt_has(o, "-DACT32") && !opt_prefix(o, "-DTP=") && !opt_prefix(o, "-DTM=") && !opt_has(o, "-DXMX") &&
      !opt_has(o, "-DMOE_TILES"))
    return "-DTP=8";
  if ((name.empty() || name == "moe_rg") && opt_has(o, "-DMOE_RG") && !opt_prefix(o, "-DRG_TH=") &&
      !opt_prefix(o, "-DRG_TM=") && !opt_has(o, "-DRG_XMX") && !opt_has(o, "-DRG_SG8"))
    return "-DRG_TH=8";
  if ((name.empty() || name == "attn_fa") && opt_has(o, "-DGQ=8") && !opt_prefix(o, "-DFA_HP="))
    return "-DFA_HP=2";
  return nullptr;
}
// (runz --spill-scan --spill-dry: the passes' kernels are made, which records their forms, but not run: a form's spill
//  bytes are the build's, not the run's. Set after the load, whose self-checks need their results. Every launch's sizes
//  are still checked; a null event is what clWaitForEvents / clReleaseEvent already take)
inline std::atomic<bool> launch_dry{false};
// (a self-check runs for real under --spill-dry: the checks that run at their path's first use, inside a forward
//  (xw_check, x16_check, attnx_check, the MoE XMX first use, ...), compare what their kernels wrote; dry, nothing is
//  written, so the check passes or fails by what the buffers held, and a failed check drops its path for the process:
//  the scan would record other forms than a real run. At the top of every self-check that launches; the Researcher's
//  review of fix/kit-fast, 2026-12-03)
//  (launch_dry is one flag for the process: right while the spill scan runs on one GPU, one thread. Not for a split
//  model's shard threads: if runz --gpus ever reaches the scan, the flag and this guard become per device)
struct LaunchReal {
  bool was;
  LaunchReal() : was(launch_dry.exchange(false)) {}
  ~LaunchReal() { launch_dry = was; }
  LaunchReal(const LaunchReal&) = delete;
  LaunchReal& operator=(const LaunchReal&) = delete;
};
// (a read while launch_dry is set reads what no kernel wrote, but for a buffer marked dry_read_ok (the logits): one
//  line, dry_read_note at the read and map calls, so a self-check added without LaunchReal shows)
inline std::atomic<int> dry_reads{0};
inline std::mutex spill_scan_mu;
inline std::vector<SpillScanRow> spill_scan_rows;
inline void spill_scan_note(const char* name, const std::string& opts, uint32_t priv, uint32_t spill) {
  std::lock_guard<std::mutex> g(spill_scan_mu);
  for (const SpillScanRow& r : spill_scan_rows)
    if (r.name == name && r.opts == opts) return;  // (a split model's shards, or a second engine: the form once)
  spill_scan_rows.push_back({name, opts, priv, spill, spill_scan_phase.load(std::memory_order_relaxed)});
}
// The shared GEMM layer's spill record (zero/gemm/layer.h, Phase 1): while the layer runs a product with
// ARC_GEMM_SHARED=1 it names the thread's GPU kind and route here; a kernel created meanwhile is recorded once a form
// (kind, route, kernel, build options, GPU) with the driver's spill and private bytes, and with ARC_GEMM_PLAN=1 said
// as one "gemm-layer: form" line (bench/contrib_kit's step A keeps them). Check-only: nothing is chosen by it yet
struct GemmFormRow {
  std::string kind, route, name, opts, device;
  uint32_t priv = 0, spill = 0;
};
inline thread_local const char* gemm_form_kind = nullptr;
inline thread_local const char* gemm_form_route = nullptr;
inline std::mutex gemm_forms_mu;
inline std::vector<GemmFormRow> gemm_forms;
inline void gemm_form_note(const char* name, const std::string& opts, const std::string& device, uint32_t priv,
                           uint32_t spill) {
  std::lock_guard<std::mutex> g(gemm_forms_mu);
  for (const GemmFormRow& r : gemm_forms)
    if (r.route == gemm_form_route && r.name == name && r.opts == opts && r.device == device) return;
  gemm_forms.push_back({gemm_form_kind ? gemm_form_kind : "?", gemm_form_route, name, opts, device, priv, spill});
  static const bool say = getenv("ARC_GEMM_PLAN") && atoi(getenv("ARC_GEMM_PLAN")) != 0;
  if (say)
    LOG_INF("gemm-layer: form %s | %s | %s | spill %u | private %u | %s | %s\n", gemm_forms.back().kind.c_str(),
            gemm_form_route, name, spill, priv, device.c_str(), opts.c_str());
}
inline ze_context_handle_t ctx = nullptr;
inline ze_driver_handle_t driver = nullptr;
inline Dev dev0;
inline std::vector<Dev*> devs{&dev0};  // devs[i]: GPU i (open_devices)
inline thread_local Dev* cur = nullptr;
// (a thread doing a split model's work: its shard thread, or the server's thread inside a mirrored call. Only its
//  waits take the GPU's limit and abort: Whisper / Qwen3-ASR on GPU 0 wait as always, and their long waits never
//  mark the split model faulty)
inline thread_local bool tp_guarded = false;
// (a split model's shard being made: an allocation that fails throws instead of ending the process, so the server
//  can load the model on one GPU instead. ARC_TP_OOM=r (tests): the first allocation of 256 MB or more on shard r fails)
inline thread_local bool oom_throws = false;
inline thread_local bool oom_test = false;
inline Dev& D() { return cur ? *cur : dev0; }
// the context of a GPU's memory, modules, lists and events: its driver's (Dev::zctx), else the one shared ctx
inline ze_context_handle_t ctx_of(const Dev& d) { return d.zctx ? d.zctx : ctx; }
inline ze_context_handle_t C() { return ctx_of(D()); }
// Every free of Level Zero memory the engine makes goes through mem_free, which counts it: clSetKernelArg's cache
// takes an argument as unchanged only within the same count. Level Zero keeps the allocation a buffer argument was
// set with, so a buffer freed and another made at the same address (the allocator reuses them) left a kernel whose
// cached argument still named the freed allocation: the next launch read it inside zeCommandListAppendLaunchKernel
// and the process ended, 0xC0000005 in ze_intel_gpu64.dll (2026-11-04, and three times on 2026-11-10 at the start of a
// meeting's transcription: Qwen3-ASR's encoder grows its buffers after the server's 1-s warm-up clip)
inline std::atomic<uint32_t> mem_gen{1};
// (ARC_LAUNCH_STATS=1, since 2026-12-05 (ARC_REPLAY_PROBE's before replay was removed): the host's time from a wait's
//  end (the GPU idle) to the next kernel it gives the GPU, printed at exit. The GPU is idle for that long after each of
//  a step's waits (the MoE routing reads of a streamed model: about 40 a step))
inline bool launch_stats_on();
inline thread_local bool idle_pending = false;
inline thread_local std::chrono::steady_clock::time_point idle_t0{};
inline std::atomic<uint64_t> idle_ns{0}, idle_n{0};
inline void idle_from_wait() {
  if (!launch_stats_on()) return;
  static std::once_flag f;
  std::call_once(f, [] {
    std::atexit([] {
      const uint64_t n = idle_n.load(), ns = idle_ns.load();
      zlog::eprintf("inferzero: ARC_LAUNCH_STATS: %llu host waits followed by work (the prompt's too); from a wait's end "
                    "to the GPU's next work %.1f us a wait, %.1f ms in all\n", (unsigned long long)n,
                    n ? (double)ns / 1000.0 / (double)n : 0.0, (double)ns / 1e6);
    });
  });
  idle_t0 = std::chrono::steady_clock::now();
  idle_pending = true;
}
inline void idle_to_work() {
  if (!idle_pending) return;
  idle_pending = false;
  idle_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - idle_t0).count();
  ++idle_n;
}
// (the caller's file and line and the size: named in ARC_REPLAY_WHY's lines until replay was removed, 2026-12-05;
//  kept in the signature so clReleaseMemObject's callers stay as they are)
inline ze_result_t mem_free_n(ze_context_handle_t c, void* p, const std::source_location&, size_t) {
  // (counted before the free: after it, another thread could get the same address and set it on a kernel before the
  //  count moved; a review, 2026-11-17. Counting early is harmless: at worst an argument is set again)
  mem_gen.fetch_add(1, std::memory_order_relaxed);
  return zeMemFree(c, p);
}
inline ze_result_t mem_free(ze_context_handle_t c, void* p, const std::source_location at = std::source_location::current()) {
  return mem_free_n(c, p, at, 0);
}
// Called when the GPU runs out of memory (the share is shared with every other program: a browser or the desktop
// taking more makes a launch or allocation fail): frees some memory (the engine shrinks its expert cache) and returns
// true, or false when it cannot; the failed call is then retried.
inline bool (*oom_hook)() = nullptr;

// ---- ARC_BATCH=n (off by default): kernels recorded into regular in-order command lists of up to n kernels, each
// appended to the immediate list when full (zeCommandListImmediateAppendCommandListsExp, Level Zero 1.9), instead of
// each kernel appended there on its own. Same commands in the same order on the same list: the same results. What
// changes is how the GPU gets them: on a Pro B60 (bench/replay_probe.cpp, 2026-11-06) 700 small kernels took 2.56 us
// each appended one by one against 0.66 replayed from a recorded list, ~3 ms of a 27B token. The lists start at 4
// kernels after every wait (an idle GPU gets work soon) and double up to n. Anything else that goes to the
// immediate list (copies, fills, barriers, waits) first appends the list being recorded (imm(), sync()). Kernels
// that signal an event (profiling, ARC_ZE_WATCH) and ARC_ZE_SYNC_EACH go to the immediate list as before.
// (the default without ARC_BATCH, set when GPU 0 is known (Ctx::init): 64 on Alchemist (a discrete GPU with 8-lane
//  sub-groups) on Windows and, since 2026-11-21, Linux; 0 elsewhere. Two A770s on Windows, the 27B's generation 12.67 -> 21.58 and 14.33 -> 22.66
//  tok/s, the logits the same (hansong80, TheUniKian, issue #45, 2026-11-18): a kernel appended on its own cost
//  33-44 us there (replay_probe), against 2.5 recorded. ARC_BATCH=0 turns it off)
// (per GPU since 2026-11-20, tiered placement P0: each Dev's batch_def, set from that GPU's own kind when it opens
//  (batch_default_for), so a split over unlike GPUs gives each its own; ARC_BATCH applies to every GPU. One GPU, or a
//  split of one kind, runs exactly as before)
inline int batch_env() {
  static const int n = getenv("ARC_BATCH") ? std::max(0, std::min(4096, atoi(getenv("ARC_BATCH")))) : -1;
  return n;
}
// ARC_ZE_UNORDERED=1 / 0 (2026-12-14, #125; the GPU's kind's default since 2026-12-22, Dev::unord: Alchemist on, the
// other kinds off): when ARC_BATCH is off, the immediate list (d.cl) is made
// without the in-order flag and every command gets a barrier in front of it; when ARC_BATCH is on, d.cl stays
// in-order (avoiding WDDM immediate-list barrier cost) and the recorded lists are unordered with barriers between
// commands and a trailing barrier in flush(). Only inside a LaunchGroup (below) do launches after the first omit it
inline int unordered_env() {
  static const int e = [] {
    const int v = getenv("ARC_ZE_UNORDERED") ? (atoi(getenv("ARC_ZE_UNORDERED")) != 0 ? 1 : 0) : -1;
    if (v == 1) zlog::eprintf("inferzero: ARC_ZE_UNORDERED=1: unordered kernel lists, launch groups side by side\n");
    return v;
  }();
  return e;
}
inline bool unordered(const Dev& d) { return unordered_env() >= 0 ? unordered_env() == 1 : d.unord == 1; }
inline Dev& D();
inline bool unordered() { return unordered(D()); }
// d's Dev::unord from its kind, once, when it opens (before its lists); one line a process when a default turns it on
inline void unord_for(Dev& d, gemm::Kind k) {
  if (d.unord >= 0) return;
  d.unord = gemm::ze_unordered_default(k) ? 1 : 0;
  static std::atomic<bool> said{false};
  if (d.unord == 1 && unordered_env() < 0 && !said.exchange(true))
    zlog::eprintf("inferzero: %s: unordered kernel lists, launch groups side by side (ARC_ZE_UNORDERED=0: in order)\n",
                  gemm::kind_name(k));
}
inline int batch_max(const Dev& d) {
  return batch_env() >= 0 ? batch_env() : std::max(0, d.batch_def);
}
inline int batch_max();
// a GPU's default: 64 on a discrete GPU with 8-lane sub-groups (Alchemist) under Windows, 0 elsewhere
// (Linux too since 2026-11-21: an A750 with the i915 driver, the 4B's generation 46.0 -> 66.6 tok/s, with MTP 68.4 ->
//  88.5 with GU / DB as well (hakangit, issue #72); an A770 with the xe driver neither gains nor loses (128: -0.5 %
//  against a 1.7 % drift; skipzx-lab, #45). The same commands in the same order: the same results)
// (the Arc 140T / 130T (Arrow Lake H, Xe-LPG+) too since 2026-12-09: pengsolaris's 140T on Linux (xe, 26.05), Qwen4
//  UD-Q4_K_XL, --bench-pp 512 --n 64 --prof-gen, A B B A: tg64 14.13 / 21.17 / 21.18 / 14.67 tok/s, the GPU idle 13-15
//  ms of a 68-71 ms token at 0 and never at 64; pp512 409.0 -> 438 (#127). Measured on Linux only; Windows takes it
//  as Alchemist does. Not Meteor Lake's Xe-LPG: the laptop's 125H (Windows), the same A B B A, tg64 17.18 -> 16.23
//  tok/s, its GPU idle under 0.1 ms a token unbatched)
// whether Linux runs this GPU with the xe kernel driver (/sys/bus/pci/devices/<address>/driver); false on Windows, with
// i915, or when the address is not known
inline bool kmd_xe(ze_device_handle_t dev) {
#ifdef _WIN32
  (void)dev;
  return false;
#else
  char a[32];
  ze_pci_address(dev, a, sizeof a);
  if (!a[0]) return false;
  std::error_code ec;
  const auto t = std::filesystem::read_symlink(std::string("/sys/bus/pci/devices/") + a + "/driver", ec);
  return !ec && t.filename() == "xe";
#endif
}
inline int batch_default_kind(uint32_t id, bool integrated, bool sg8) {
  const gemm::Kind k = gemm::kind_of(id, integrated, false, sg8);
  if (k == gemm::Kind::XeLPGPlus) return 64;
  return sg8 && !integrated ? 64 : 0;  // (Alchemist, and a discrete GPU with 8-lane sub-groups not known by its ID)
}
// A GPU's kind from its handle, for choices a split model makes over all its GPUs (TpEngine::choose_sums). Its ID
// decides Ponte Vecchio (kind_of's own range); a discrete ID not known falls back on the sub-group sizes, as there.
inline gemm::Kind kind_for(ze_device_handle_t dev) {
  ze_device_properties_t p{};
  p.stype = ZE_STYPE_DEVICE_PROPERTIES;
  ze_device_compute_properties_t cp{};
  cp.stype = ZE_STYPE_DEVICE_COMPUTE_PROPERTIES;
  if (zeDeviceGetProperties(dev, &p) != 0 || zeDeviceGetComputeProperties(dev, &cp) != 0) return gemm::Kind::Xe2HPG;
  bool sg8 = false;
  for (uint32_t i = 0; i < cp.numSubGroupSizes && i < ZE_SUBGROUPSIZE_COUNT; ++i) sg8 = sg8 || cp.subGroupSizes[i] == 8;
  return gemm::kind_of(p.deviceId, (p.flags & 1u) != 0, false, sg8);  // (flags bit 0: integrated)
}
// The local memory one work-group may take on a GPU (its maxSharedLocalMemory), 0 when the driver does not say
inline uint32_t slm_bytes(ze_device_handle_t dev) {
  ze_device_compute_properties_t cp{};
  cp.stype = ZE_STYPE_DEVICE_COMPUTE_PROPERTIES;
  return zeDeviceGetComputeProperties(dev, &cp) != 0 ? 0u : cp.maxSharedLocalMemory;
}
inline int batch_default_for(ze_device_handle_t dev) {
  ze_device_properties_t p{};
  p.stype = ZE_STYPE_DEVICE_PROPERTIES;
  ze_device_compute_properties_t cp{};
  cp.stype = ZE_STYPE_DEVICE_COMPUTE_PROPERTIES;
  if (zeDeviceGetProperties(dev, &p) != 0 || zeDeviceGetComputeProperties(dev, &cp) != 0) return 0;
  bool sg8 = false;
  for (uint32_t i = 0; i < cp.numSubGroupSizes && i < ZE_SUBGROUPSIZE_COUNT; ++i) sg8 = sg8 || cp.subGroupSizes[i] == 8;
  if (getenv("ARC_NO_SG8") && atoi(getenv("ARC_NO_SG8")) != 0) sg8 = false;
  return batch_default_kind(p.deviceId, (p.flags & 1u) != 0, sg8);  // (flags bit 0: integrated)
}
struct BatchFns {
  struct ListDesc { ze_structure_type_t stype; const void* pNext; uint32_t ordinal, flags; };
  ze_result_t(__stdcall* create)(ze_context_handle_t, ze_device_handle_t, const ListDesc*, ze_command_list_handle_t*) = nullptr;
  ze_result_t(__stdcall* close)(ze_command_list_handle_t) = nullptr;
  ze_result_t(__stdcall* reset)(ze_command_list_handle_t) = nullptr;
  ze_result_t(__stdcall* append)(ze_command_list_handle_t, uint32_t, ze_command_list_handle_t*, ze_event_handle_t, uint32_t,
                                 ze_event_handle_t*) = nullptr;
  bool ok = false;
  bool loader_append = false;  // (append is the loader's export, for every driver)
};
// (say: the first ARC_BATCH caller prints the line; batch_append_for's calls (say false) print none, so with ARC_BATCH
//  off no "lists of up to 0" line appears: the Researcher's review of ede9772, 6)
inline BatchFns& batch_fns(bool say = true) {
  static std::once_flag said;
  static BatchFns f = [] {
    BatchFns b;
    void* zl = plat::dl_loaded("ze_loader.dll", "libze_loader.so.1");
    if (!zl || !driver) return b;
    b.create = (decltype(b.create))plat::dl_sym(zl, "zeCommandListCreate");
    b.close = (decltype(b.close))plat::dl_sym(zl, "zeCommandListClose");
    b.reset = (decltype(b.reset))plat::dl_sym(zl, "zeCommandListReset");
    // (the loader's own export dispatches by the list's driver; without it, the driver's address: GPU 0's here, another
    //  driver's in batch_append_for, audit 2026-11-23)
    b.append = (decltype(b.append))plat::dl_sym(zl, "zeCommandListImmediateAppendCommandListsExp");
    b.loader_append = b.append != nullptr;
    if (!b.append) {
      typedef ze_result_t(__stdcall * PFN_ext)(ze_driver_handle_t, const char*, void**);
      auto ext = (PFN_ext)plat::dl_sym(zl, "zeDriverGetExtensionFunctionAddress");
      void* p = nullptr;
      if (ext && ext(driver, "zeCommandListImmediateAppendCommandListsExp", &p) == 0) b.append = (decltype(b.append))p;
    }
    b.ok = b.create && b.close && b.reset && b.append;
    return b;
  }();
  if (say)
    std::call_once(said, [] {
      zlog::eprintf(f.ok ? "inferzero: ARC_BATCH=%d: kernels recorded in lists of up to %d\n"
                         : "inferzero: ARC_BATCH=%d: this driver cannot append lists to an immediate list; off\n",
                    batch_max(), batch_max());
    });
  return f;
}
inline int batch_max() { return batch_max(D()); }
// append for d's driver: the loader's export, or GPU 0's driver's address, or (a GPU of another driver, Linux with
// unlike cards) that driver's own, looked up once per driver; null when it has none
using BatchAppend = decltype(BatchFns::append);
inline BatchAppend batch_append_for(const Dev& d) {
  BatchFns& b = batch_fns(false);  // (the line: batching() says it)
  if (!b.ok) return nullptr;
  if (b.loader_append || !d.zdrv || d.zdrv == driver) return b.append;
  if (d.batch_app_known.load(std::memory_order_acquire)) return (BatchAppend)d.batch_app.load(std::memory_order_relaxed);
  static std::mutex mu;
  static std::vector<std::pair<ze_driver_handle_t, BatchAppend>> by_drv;
  std::lock_guard<std::mutex> g(mu);
  auto keep = [&d](BatchAppend f) {
    d.batch_app.store((void*)f, std::memory_order_relaxed);
    d.batch_app_known.store(1, std::memory_order_release);
    return f;
  };
  for (auto& [dh, f] : by_drv)
    if (dh == d.zdrv) return keep(f);
  BatchAppend f = nullptr;
  typedef ze_result_t(__stdcall * PFN_ext)(ze_driver_handle_t, const char*, void**);
  void* zl = plat::dl_loaded("ze_loader.dll", "libze_loader.so.1");
  auto ext = zl ? (PFN_ext)plat::dl_sym(zl, "zeDriverGetExtensionFunctionAddress") : nullptr;
  void* p = nullptr;
  if (ext && ext(d.zdrv, "zeCommandListImmediateAppendCommandListsExp", &p) == 0) f = (BatchAppend)p;
  if (!f) zlog::eprintf("inferzero: GPU %d's driver cannot append lists to an immediate list: ARC_BATCH off there\n", d.index);
  by_drv.push_back({d.zdrv, f});
  return keep(f);
}
inline bool batching(const Dev& d) { return batch_max(d) > 0 && (batch_fns(), batch_append_for(d) != nullptr); }
inline bool batching() { return batching(D()); }
inline bool unordered();
inline bool grouping();
inline thread_local bool grp_first = false;
// the list being recorded appended to d's immediate list (no-op when none)
inline void flush(Dev& d) {
  if (!d.rec) return;
  ze_command_list_handle_t l = d.rec;
  d.rec = nullptr;  // (before anything that could wait: an oom_hook that synchronizes comes back here)
  d.rec_n = 0;
  d.rec_cap = std::min(d.rec_cap * 2, batch_max(d));
  if (unordered(d)) {
    if (&d == &D() && grouping()) grp_first = true;
    ZE_CHECK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr));
  }
  ZE_CHECK(batch_fns().close(l));
  Dev::RecList& r = d.rec_pool[d.rec_cur];
  const BatchAppend app = batch_append_for(d);  // (non-null: batching(d) let the recording start)
  const auto submit = [&] {
    const gpufail::DriverCall in;
    // (if sync_cl_order kept an unordered d.cl until next load, keep recorded-list order against prior d.cl work)
    if (d.cl_unordered) {
      const ze_result_t b = zeCommandListAppendBarrier(d.cl, nullptr, 0, nullptr);
      if (b != ZE_RESULT_SUCCESS) return b;
    }
    return app(d.cl, 1, &l, r.done, 0, nullptr);
  };
  ze_result_t e = submit();
  // (out of device memory; the hook frees on the calling thread's GPU, zrt::D(): only when d is that GPU, as
  //  clReleaseMemObject can flush another GPU's list, whose shard thread may be using its cache)
  for (int i = 0; e == (ze_result_t)0x70000003 && i < 8 && &d == &D() && oom_hook && oom_hook(); ++i)
    e = submit();
  ZE_CHECK(e);
  r.used = true;
}
// ARC_LAUNCH_STATS=1: the host's waits and the immediate list's cuts, by cause (docs/design-step-waits.md, step 0).
// A cut: a command that is not a kernel (imm()) or a host wait after at least one kernel; the kernels between two cuts
// are one segment (what replay, removed 2026-12-05, recorded as one list). The cause: the Why in scope on this thread (the
// cl* calls below name theirs: read, write, fill, copy, map, finish; the engine names its own around them), "other"
// when none. Counted only with ARC_LAUNCH_STATS: nothing changes otherwise, not even a clock read
inline bool launch_stats_on();
inline thread_local const char* why_cur = nullptr;
// (the thread-local is not touched without the switch: on = false, nothing else)
struct Why {
  bool on;
  const char* was = nullptr;
  explicit Why(const char* w) : on(launch_stats_on()) {
    if (on) was = why_cur, why_cur = w;
  }
  ~Why() { if (on) why_cur = was; }
  Why(const Why&) = delete;
  Why& operator=(const Why&) = delete;
};
// (an inner Why that is only a default: the outer one, the engine's, wins)
struct WhyDefault {
  bool on;
  const char* was = nullptr;
  explicit WhyDefault(const char* w) : on(launch_stats_on()) {
    if (on && (was = why_cur) == nullptr) why_cur = w;
  }
  ~WhyDefault() { if (on) why_cur = was; }
  WhyDefault(const WhyDefault&) = delete;
  WhyDefault& operator=(const WhyDefault&) = delete;
};
struct WhyRow {
  std::atomic<const char*> name{nullptr};
  std::atomic<uint64_t> waits{0}, wait_ns{0}, cuts{0};
};
inline constexpr int why_max = 32;
inline WhyRow why_rows[why_max];  // (in the order first seen; the last row takes any past it)
inline WhyRow& why_row(const char* w) {
  if (!w) w = "other";
  for (WhyRow& r : why_rows) {
    const char* n = r.name.load(std::memory_order_acquire);
    if (!n) {
      const char* e = nullptr;
      if (r.name.compare_exchange_strong(e, w)) return r;
      n = e;  // (another thread took the row first)
    }
    if (n == w || !strcmp(n, w)) return r;
  }
  return why_rows[why_max - 1];
}
// the immediate list is cut here: the kernels since the last cut end a segment
inline bool dep_on();
inline bool guard_on();
inline thread_local dep::Steps dep_steps;  // (this thread's launches, ARC_LAUNCH_STATS=2)
inline void cut_note(Dev& d) {
  if (!launch_stats_on() || !d.ls_k.exchange(0, std::memory_order_relaxed)) return;
  why_row(why_cur).cuts.fetch_add(1, std::memory_order_relaxed);
}
// one host wait, timed from here to the end of the scope
struct WaitNote {
  bool on;
  std::chrono::steady_clock::time_point t0;
  // (its cut noted by the caller first)
  WaitNote() : on(launch_stats_on()) {
    if (on) t0 = std::chrono::steady_clock::now();
  }
  ~WaitNote() {
    if (!on) return;
    WhyRow& r = why_row(why_cur);
    r.waits.fetch_add(1, std::memory_order_relaxed);
    r.wait_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                        std::memory_order_relaxed);
  }
  WaitNote(const WaitNote&) = delete;
  WaitNote& operator=(const WaitNote&) = delete;
};
struct WhySnap {
  std::string name;
  uint64_t waits, wait_ns, cuts;
};
inline std::vector<WhySnap> why_snap() {
  std::vector<WhySnap> v;
  for (WhyRow& r : why_rows)
    if (const char* n = r.name.load(std::memory_order_acquire))
      v.push_back({n, r.waits.load(), r.wait_ns.load(), r.cuts.load()});
  return v;
}
// A launch group (2026-12-14, #125): launches that only read inputs finished before the group and write buffers of
// their own, named so by the caller (nothing works the dependencies out). With ARC_ZE_UNORDERED=1 the group's first
// launch gets its barrier and the others none, so they run side by side (in both immediate and recorded lists);
// otherwise nothing changes. A command that is not a kernel inside a group (imm()) keeps its barrier, and the launch
// after it gets one too. Groups are kept to one GPU: with several (a split model's shard threads append to
// their own lists from other threads) every launch keeps its barrier. Measured on Inkling 2 Mini's one-token
// attention inputs: A770 45.91 -> 47.35 tok/s, Pro B60 55.40 -> 57.36 (ARC_BATCH=0 both sides; #125)
//
// ARC_ZE_GROUP_CHECK=1, a test mode (with or without ARC_ZE_UNORDERED): each launch of a group is recorded as the
// byte ranges its buffer arguments touch, by address (a view and its buffer overlap where their bytes do), and a
// range that overlaps an earlier launch's in the group stops the run unless both only read. A buffer argument is
// taken as a write of the whole buffer unless the code that set the launch said which bytes it reads or writes,
// group_note (the GEMVs: the weight read, the output rows written, by offset and row stride): so launches that write
// disjoint parts of one buffer (gate and up in big_) may share a group, and a launch whose offsets the check cannot see
// counts as touching all of it. The group's declared inputs are read by its launches: a write into one stops the run,
// and their bytes are read at the group's start and end and must not change. Each stop names the kernels, the layer
// and its rows. Only a wrong group can fail it; slow (a GPU wait and a copy of every input at each group's ends)
inline bool group_check() {
  static const bool c = getenv("ARC_ZE_GROUP_CHECK") && atoi(getenv("ARC_ZE_GROUP_CHECK")) != 0;
  return c;
}
struct GroupUse {
  uint64_t lo, hi;  // (device addresses, [lo, hi))
  bool write;
};
struct GroupCheck {
  struct Used {
    GroupUse u;
    std::string k;  // (the kernel)
    int arg;
  };
  std::vector<ZMem*> in;                // (the declared inputs)
  std::vector<std::vector<char>> snap;  // (their bytes at the start)
  std::vector<Used> used;               // (the earlier launches' ranges)
};
inline thread_local int grp_depth = 0;
inline thread_local GroupCheck* grp_chk = nullptr;
inline bool grouping() { return grp_depth > 0 && devs.size() <= 1; }
// (group_note's ranges for the next launch, by the argument's address)
inline thread_local std::vector<std::pair<uint64_t, GroupUse>> grp_notes;
// For ARC_ZE_GROUP_CHECK: the next launch reads (write false) or writes the bytes [off, off + bytes) of m, and with
// count > 1 the same at off + stride, off + 2 * stride, ... (rows of a matrix). Nothing outside a checked group
inline void group_note(cl_mem m, size_t off, size_t bytes, bool write, size_t stride = 0, int count = 1) {
  if (!grp_chk || !grouping() || !m) return;
  const uint64_t p = (uint64_t)(uintptr_t)((ZMem*)m)->ptr;
  for (int i = 0; i < count; ++i) {
    const uint64_t lo = p + off + (uint64_t)i * stride;
    grp_notes.push_back({p, {lo, lo + bytes, write}});
  }
}
inline void order_barrier(Dev& d, bool kernel) {
  if (!kernel && &d == &D() && grouping()) grp_first = true;
  if (!d.cl_unordered) return;
  if (kernel && grouping() && !grp_first) return;
  grp_first = grouping() && !kernel;  // (after a command that is not a kernel, the group's next launch waits too)
  ZE_CHECK(zeCommandListAppendBarrier(d.cl, nullptr, 0, nullptr));
}
inline void group_snap(GroupCheck& c);    // (after clEnqueueReadBuffer: the inputs' bytes)
inline void group_verify(GroupCheck& c);  // (the same at the end; stops the run when one changed)
struct LaunchGroup {
  GroupCheck chk;
  bool checking = false;
  int uncaught = 0;
  explicit LaunchGroup(std::initializer_list<cl_mem> in = {}) {
    if (grp_depth == 0) {
      if (group_check() && devs.size() <= 1) {
        for (cl_mem m : in)
          if (m) chk.in.push_back((ZMem*)m);
        group_snap(chk);  // (before committing TLS state: a throw here leaves grp_depth == 0)
        uncaught = std::uncaught_exceptions();
        grp_chk = &chk, checking = true;
      }
      grp_first = true;
    }
    ++grp_depth;
  }
  ~LaunchGroup() noexcept(false) {
    // (outside ARC_ZE_GROUP_CHECK=1, checking is always false so this destructor never throws)
    const bool verify = checking && std::uncaught_exceptions() == uncaught;
    if (checking) grp_chk = nullptr, grp_notes.clear();
    if (--grp_depth == 0) grp_first = false;
    if (verify) group_verify(chk);
  }
  LaunchGroup(const LaunchGroup&) = delete;
  LaunchGroup& operator=(const LaunchGroup&) = delete;
};
// d's immediate list, for a command that is not a kernel: what was recorded goes first (waits: only to wait on it)
inline ze_command_list_handle_t imm(Dev& d, bool waits = false) {
  if (dep_on()) waits ? dep_steps.wait() : dep_steps.command();
  cut_note(d);
  flush(d);
  order_barrier(d, false);
  return d.cl;
}
// (the same for a kernel: no cut)
inline ze_command_list_handle_t imm_k(Dev& d) { flush(d); order_barrier(d, true); return d.cl; }
inline ze_command_list_handle_t imm() { return imm(D()); }
// the list to record d's next kernel into: a free one of the pool (64 lists; one whose earlier recording has not run
// yet is waited for, which only happens when the GPU is 64 lists behind)
inline void sync();
template <class W>
inline void wait_plain(const Dev& d, W w, const char* what);
inline ze_command_list_handle_t rec_list(Dev& d) {
  if (d.rec) return d.rec;
  const int kPool = 64;
  if (d.rec_pool.empty()) {
    uint32_t ng = 0, ord = 0;
    ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(d.dev, &ng, nullptr));
    std::vector<ze_command_queue_group_properties_t> gp(ng);
    for (auto& g : gp) g.stype = ZE_STYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(d.dev, &ng, gp.data()));
    for (uint32_t i = 0; i < ng; ++i)
      if (gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) { ord = i; break; }  // (the immediate list's group)
    ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, (uint32_t)kPool};
    ze_event_pool_handle_t pool = nullptr;
    ZE_CHECK(zeEventPoolCreate(ctx_of(d), &pd, 1, &d.dev, &pool));
    d.rec_pool.resize(kPool);
    for (int i = 0; i < kPool; ++i) {
      BatchFns::ListDesc ld{0xfu /* ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC */, nullptr, ord,
                            unordered(d) ? 0u : 8u /* in order */};
      ZE_CHECK(batch_fns().create(ctx_of(d), d.dev, &ld, &d.rec_pool[i].l));
      ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, (uint32_t)i, 0x4 /* signal: host scope */, 0};
      ZE_CHECK(zeEventCreate(pool, &ed, &d.rec_pool[i].done));
    }
  }
  d.rec_cur = d.rec_next;
  d.rec_next = (d.rec_next + 1) % kPool;
  Dev::RecList& r = d.rec_pool[d.rec_cur];
  if (r.used) {
    // (a split model's shard: through sync(), whose wait has the time limit and the abort of the other GPUs; it waits
    //  for the whole list, which holds this one's earlier recording. d is D() here: the only caller passes it)
    if (tp_guarded) sync();
    else wait_plain(d, [&r](uint64_t t) { return zeEventHostSynchronize(r.done, t); }, "a recorded list");
    ZE_CHECK(zeEventHostReset(r.done));
    ZE_CHECK(batch_fns().reset(r.l));
    r.used = false;
  }
  if (d.rec_cap < 4) d.rec_cap = std::min(4, batch_max(d));
  d.rec = r.l;
  return r.l;
}

// (the driver's UINT64_MAX wait does not spin a core: measured 2026-11-04, QUEUE 31.11 (1); polling with sleeps
//  instead gained nothing)
inline std::atomic<uint64_t> sync_n{0};  // (host waits, counted with ARC_LAUNCH_STATS)
inline bool launch_stats_on();
// The failsafe's wait limit (docs/gpu-failsafe.md 2): ARC_GPU_WAIT_S seconds for one wait of a GPU's work, past which
// the process ends with the hang marker and code 3 (src/gpu_fail.h). Unset or 0: no limit, one wait as before. Off by
// default until the longest real waits are measured on the iGPU (ARC_WAIT_STATS=1 prints them); bench/gpu_guard.ps1
// sets it for test runs. (A split model's shards keep TpEngine's own limit, below.)
inline uint64_t wait_limit_ns() {
  static const uint64_t v = [] {
    const char* e = getenv("ARC_GPU_WAIT_S");
    double s = e ? atof(e) : 0.0;
    // (at least 5 s: below about 1 s healthy waits would be taken for hangs; any value with ARC_GPU_FAULT_TEST)
    if (s > 0 && s < 5 && !getenv("ARC_GPU_FAULT_TEST")) {
      LOG_WRN("inferzero: ARC_GPU_WAIT_S=%s is below 5 s: 5 s used\n", e);
      s = 5;
    }
    return s > 0 ? (uint64_t)std::max(1.0, s * 1e9) : UINT64_MAX;
  }();
  return v;
}
// ARC_WAIT_STATS=1: the longest single wait of the run, printed at the end (to choose the limit's default)
inline std::atomic<uint64_t> wait_max_ns{0};
inline bool wait_stats_on() {
  static const bool on = [] {
    const char* e = getenv("ARC_WAIT_STATS");
    if (!e || atoi(e) == 0) return false;
    std::atexit([] { zlog::eprintf("inferzero: the longest single GPU wait: %.3f s\n", wait_max_ns.load() / 1e9); });
    return true;
  }();
  return on;
}
// One wait of a GPU's work (w(timeout) is the Level Zero wait), with the limit above; what: for the hang message
template <class W>
inline void wait_plain(const Dev& d, W w, const char* what) {
  if (const int t = gpufail::fault_test()) {  // (ARC_GPU_FAULT_TEST: the first wait as if it had failed)
    static std::atomic<bool> done{false};
    if (!done.exchange(true)) {
      (void)w(UINT64_MAX);
      gpufail::gpu_fatal((gpufail::Kind)t, std::string("a test (ARC_GPU_FAULT_TEST) at GPU ") + std::to_string(d.index) + "'s first wait");
    }
  }
  const uint64_t lim = wait_limit_ns();
  const bool st = wait_stats_on();
  const auto t0 = st ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const ze_result_t r = w(lim);
  if (r == ZE_RESULT_NOT_READY && lim != UINT64_MAX)
    gpufail::gpu_fatal(gpufail::Hang, "GPU " + std::to_string(d.index) + ": " + what + " did not finish within " +
                                          std::to_string(lim / 1000000000ull) + " s (ARC_GPU_WAIT_S)");
  if (r != ZE_RESULT_SUCCESS) ze_fail(r, __FILE__, __LINE__, what);
  idle_from_wait();  // (ARC_LAUNCH_STATS: the GPU idle from here to the next work)
  if (st) {
    const uint64_t ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    uint64_t m = wait_max_ns.load();
    while (ns > m && !wait_max_ns.compare_exchange_weak(m, ns)) {}
  }
}
// How far the GPU is in the work queued, for a long prompt's progress (Engine::forward): an event is signalled on the
// immediate list where mark_add(v) stands, and the next sync() first waits for each of them in order, calling
// Dev::mark_fn(v), then for the rest as before. No wait is added (that sync() waited for all of it), nothing polls.
// Not on a split model's thread (its waits have their own limit and abort, sync() below)
inline void mark_add(int64_t v) {
  if (tp_guarded) return;
  Dev& d = D();
  const uint32_t kMarks = 256;
  if (d.mark_ev.empty()) {
    ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, kMarks};
    ze_event_pool_handle_t pool = nullptr;
    ZE_CHECK(zeEventPoolCreate(ctx_of(d), &pd, 1, &d.dev, &pool));
    std::vector<ze_event_handle_t> ev(kMarks);
    for (uint32_t i = 0; i < kMarks; ++i) {
      ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, i, 0, 0};
      ZE_CHECK(zeEventCreate(pool, &ed, &ev[i]));
    }
    d.mark_v.assign(kMarks, 0);
    d.mark_ev = std::move(ev);
  }
  if (d.mark_w - d.mark_r >= kMarks) return;  // (the GPU is that far behind: this one left out)
  const size_t i = (size_t)(d.mark_w % kMarks);
  d.mark_v[i] = v;
  ZE_CHECK(zeCommandListAppendBarrier(imm_k(d), d.mark_ev[i], 0, nullptr));
  ++d.mark_w;
}
// the marks, then the rest of the list, within one timeout in all (a Level Zero wait for wait_plain: one limit for the
// whole, as the sync without marks, so a hang is found as soon. The time inside mark_fn, which may write to a slow
// client, counts too: the GPU runs on meanwhile, and a wait of 0 for work that is done succeeds, so only a GPU still
// busy past the limit fails)
inline ze_result_t marks_and_list(Dev& d, uint64_t timeout) {
  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();
  auto left = [&]() -> uint64_t {
    if (timeout == UINT64_MAX) return UINT64_MAX;
    const uint64_t ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - t0).count();
    return ns < timeout ? timeout - ns : 0;
  };
  while (d.mark_r != d.mark_w) {
    const size_t i = (size_t)(d.mark_r % d.mark_ev.size());
    if (const ze_result_t r = zeEventHostSynchronize(d.mark_ev[i], left()); r != ZE_RESULT_SUCCESS) return r;
    if (const ze_result_t r = zeEventHostReset(d.mark_ev[i]); r != ZE_RESULT_SUCCESS) return r;
    const bool mine = d.mark_r++ >= d.mark_from;  // (not a mark of a pass that an exception ended)
    if (mine && d.mark_fn) d.mark_fn(d.mark_v[i]);
  }
  return zeCommandListHostSynchronize(d.cl, left());
}
// from here on the marks queued are fn's (null: nobody's); those before it, not passed yet, report to nobody
inline void marks_for(Dev& d, std::function<void(int64_t)> fn) {
  d.mark_from = d.mark_w;
  d.mark_fn = std::move(fn);
}
inline void sync() {
  Dev& d = D();
  if (launch_stats_on()) ++sync_n;
  if (dep_on()) dep_steps.wait();
  cut_note(d);
  if (d.rec) {
    flush(d);
    d.rec_cap = 0;  // (the GPU will be idle: the next lists start small again)
  }
  const WaitNote wn;
  Dev& gd = d.g();
  if (!tp_guarded || (gd.sync_timeout_ns.load() == UINT64_MAX && !gd.abort.load())) {
    wait_plain(d, [&d](uint64_t t) { return marks_and_list(d, t); }, "the work it was given");  // (a prompt's progress)
    d.sync_gen.fetch_add(1, std::memory_order_relaxed), d.qk_n.store(0, std::memory_order_relaxed);
    return;
  }
  auto t0 = std::chrono::steady_clock::now();  // (in pieces of 100 ms: see Dev::sync_timeout_ns)
  unsigned long long beat = io_beat();
  for (;;) {  // (the limit and abort read again each piece: TpEngine::disarm can call a wait off)
    const ze_result_t r = zeCommandListHostSynchronize(d.cl, 100000000ull);
    if (r == ZE_RESULT_SUCCESS) {
      d.sync_gen.fetch_add(1, std::memory_order_relaxed), d.qk_n.store(0, std::memory_order_relaxed);
      return;
    }
    if (r != ZE_RESULT_NOT_READY) ZE_CHECK(r);
    if (io_alive(beat)) t0 = std::chrono::steady_clock::now();  // (a shard compiling or reading: slow, not hung)
    const std::atomic<bool>* ab = gd.abort.load();
    if (ab && ab->load(std::memory_order_relaxed))
      throw GpuWaitError("GPU " + std::to_string(d.index) + ": wait left, another GPU failed");
    const uint64_t lim = gd.sync_timeout_ns.load();
    if ((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count() > lim) {
      if (std::atomic<bool>* f = gd.fault.load()) f->store(true);
      // (a split model's GPU past its limit: the hang marker too, so no later start piles onto it, though TpEngine goes
      //  on with the failover; audit 2026-11-23 M5)
      gpufail::write_marker(gpufail::Hang, last_k_name() ? last_k_name() : gpufail::last_kernel.load(), "split=1");
      throw GpuWaitError("GPU " + std::to_string(d.index) + ": its work did not finish within " +
                         std::to_string(lim / 1000000000ull) + " s (the GPU hangs?; the last kernel launched on it: " +
                         (last_k_name() ? last_k_name() : "none") + ")");
    }
  }
}
inline bool want_cl_unordered(const Dev& d) {
  return unordered(d) && !(batch_max(d) > 0 && batch_append_for(d) != nullptr);
}
// keep d.cl's in-order / unordered flag in step with ARC_ZE_UNORDERED and batching (#125 / #194: e.g. Linux xe
// switching an Alchemist card's batch_def between 0 for MoE and 64 for dense, or a driver without list append).
// Called on load paths: it never throws there. Where the list cannot be remade safely (a recorded list open, inside a
// LaunchGroup, progress marks or kernel events pending), a wait for the GPU's work fails, or the new list cannot be
// made, the current list and its order stay (the order every command already keeps with it: in-order, or a barrier
// in front of each command) and one warning says so. Only ARC_ZE_GROUP_CHECK=1 stops the run on the first cases
inline void sync_cl_order(Dev& d) {
  if (!d.cl) return;
  const bool want = want_cl_unordered(d);
  if (d.cl_unordered == want) return;
  const char* why = d.rec ? "open recorded command list"
                    : grp_depth > 0 ? "inside a LaunchGroup"
                    : d.mark_w != d.mark_r ? "pending progress marks"
                    : d.ev_free.size() != d.ev_total ? "pending kernel events"
                    : nullptr;
  if (why && group_check())
    throw std::logic_error(std::string("sync_cl_order: ") + why + " on GPU " + std::to_string(d.index));
  auto keep = [&d](const char* reason) {
    static std::atomic<bool> said{false};
    if (!said.exchange(true, std::memory_order_relaxed))
      LOG_WRN("inferzero: GPU %d: keeping immediate list %s until next load (%s)\n", d.index,
              d.cl_unordered ? "unordered" : "in-order", reason);
  };
  if (why) return keep(why);
  if (group_check()) {
    for (const auto& r : d.rec_pool)
      if (r.used && zeEventHostSynchronize(r.done, 0) != ZE_RESULT_SUCCESS)
        throw std::logic_error("sync_cl_order: in-flight recorded command list on GPU " + std::to_string(d.index));
    if (zeCommandListHostSynchronize(d.cl, 0) != ZE_RESULT_SUCCESS)
      throw std::logic_error("sync_cl_order: in-flight work on immediate list of GPU " + std::to_string(d.index));
  } else {
    // (the GPU's work finished first, with sync()'s limit; a wait that fails (a hang, a lost device) is the next
    //  sync's to report, with the list as it was)
    try {
      if (&d == &D()) {
        sync();
      } else {
        wait_plain(d, [&d](uint64_t t) { return zeCommandListHostSynchronize(d.cl, t); }, "remaking the immediate list");
        d.sync_gen.fetch_add(1, std::memory_order_relaxed), d.qk_n.store(0, std::memory_order_relaxed);
      }
    } catch (const std::exception&) {
      return keep("its work did not finish");
    }
  }
  // (the new list made before the old one goes: if it cannot be made, the old one stays)
  ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, (uint32_t)d.q_ord, (uint32_t)d.q_idx,
                             want ? 0u : 2u /* in order */, 2 /* asynchronous */, 0};
  ze_command_list_handle_t nl = nullptr;
  if (zeCommandListCreateImmediate(ctx_of(d), d.dev, &qd, &nl) != ZE_RESULT_SUCCESS || !nl)
    return keep("the new list could not be made");
  zeCommandListDestroy(d.cl);  // (idle: its work finished above; a failure here leaks one list, nothing more)
  d.cl = nl;
  d.cl_unordered = want;
}
// The same wait for an event or another list of this thread's GPU (a split model's pipelined sums, engine_tp.h):
// with sync()'s limit and abort on a split model's thread, without them elsewhere
template <class W>
inline void wait_guarded(W w) {
  Dev& d = D();
  cut_note(d);
  const WaitNote wn;
  Dev& gd = d.g();
  if (!tp_guarded || (gd.sync_timeout_ns.load() == UINT64_MAX && !gd.abort.load())) {
    wait_plain(d, w, "a list or event it was given");
    return;
  }
  auto t0 = std::chrono::steady_clock::now();
  unsigned long long beat = io_beat();
  for (;;) {
    const ze_result_t r = w(100000000ull);
    if (r == ZE_RESULT_SUCCESS) return;
    if (r != ZE_RESULT_NOT_READY) ZE_CHECK(r);
    if (io_alive(beat)) t0 = std::chrono::steady_clock::now();  // (as sync(): slow, not hung)
    const std::atomic<bool>* ab = gd.abort.load();
    if (ab && ab->load(std::memory_order_relaxed))
      throw GpuWaitError("GPU " + std::to_string(d.index) + ": wait left, another GPU failed");
    const uint64_t lim = gd.sync_timeout_ns.load();
    if ((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count() > lim) {
      if (std::atomic<bool>* f = gd.fault.load()) f->store(true);
      // (a split model's GPU past its limit: the hang marker too, so no later start piles onto it, though TpEngine goes
      //  on with the failover; audit 2026-11-23 M5)
      gpufail::write_marker(gpufail::Hang, last_k_name() ? last_k_name() : gpufail::last_kernel.load(), "split=1");
      throw GpuWaitError("GPU " + std::to_string(d.index) + ": its copies did not finish within " +
                         std::to_string(lim / 1000000000ull) + " s (the GPU hangs?; the last kernel launched on it: " +
                         (last_k_name() ? last_k_name() : "none") + ")");
    }
  }
}
inline void event_wait(ze_event_handle_t e) {
  const WhyDefault why("event wait");
  wait_guarded([e](uint64_t t) { return zeEventHostSynchronize(e, t); });
}
inline void list_wait(ze_command_list_handle_t l) {
  const WhyDefault why("list wait");
  wait_guarded([l](uint64_t t) { return zeCommandListHostSynchronize(l, t); });
}
// A second immediate command list for copies that run while `cl` executes kernels (the expert cache's prompt
// prefetch, xcache.h): on a copy engine when the device has one, else on another queue of the compute group.
inline ze_command_list_handle_t new_copy_list(const char** kind, int* ord_out, int* idx_out);
// this thread's GPU's copy-only queue group (copy flag, no compute flag), -1: none; read once per Dev
inline int copy_group() {
  Dev& d = D();
  if (d.copy_grp == -2) {
    uint32_t ng = 0;
    ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(d.dev, &ng, nullptr));
    std::vector<ze_command_queue_group_properties_t> gp(ng);
    for (auto& g : gp) g.stype = ZE_STYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(d.dev, &ng, gp.data()));
    d.copy_grp = -1;
    for (uint32_t i = 0; i < ng && d.copy_grp < 0; ++i)
      if ((gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
          !(gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE))
        d.copy_grp = (int)i;
  }
  return d.copy_grp;
}
inline ze_command_list_handle_t copy_list() {
  if (D().cl_copy) return D().cl_copy;
  int ord = 0, idx = 0;
  D().cl_copy = new_copy_list(&D().cl_copy_kind, &ord, &idx);
  zlog::eprintf("inferzero: expert copies on a %s (queue group %d, queue %d)\n", D().cl_copy_kind, ord, idx);
  return D().cl_copy;
}
// A split model's pipelined sums (zero/mgpu/engine_tp.h, ARC_TP_PIPE): a copy list of their own next to `cl`, on the
// same kind of queue as copy_list (not that list: the expert prefetch appends to it from its own thread, and Level
// Zero allows one thread per list)
inline ze_command_list_handle_t tp_copy_list() {
  if (D().cl_tp) return D().cl_tp;
  const char* kind = "";
  int ord = 0, idx = 0;
  D().cl_tp = new_copy_list(&kind, &ord, &idx);
  zlog::eprintf("inferzero: GPU %d: the split model's sums copy on a %s (queue group %d, queue %d)\n", D().index, kind,
          ord, idx);
  return D().cl_tp;
}
// its events (host visible; signalled with host scope, waited with device scope, as copy_event's)
inline ze_event_handle_t tp_event(int i) {
  if (!D().tp_ev[0]) {
    ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, 32};
    ze_event_pool_handle_t pool = nullptr;
    ZE_CHECK(zeEventPoolCreate(C(), &pd, 1, &D().dev, &pool));
    for (uint32_t k = 0; k < 32; ++k) {
      ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, k, 0x4 /* signal: host scope */, 0x2 /* wait: device scope */};
      ZE_CHECK(zeEventCreate(pool, &ed, &D().tp_ev[k]));
    }
  }
  return D().tp_ev[i & 31];
}
inline ze_command_list_handle_t new_copy_list(const char** kind, int* ord_out, int* idx_out) {
  uint32_t ng = 0;
  ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(D().dev, &ng, nullptr));
  std::vector<ze_command_queue_group_properties_t> gp(ng);
  for (auto& g : gp) g.stype = ZE_STYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
  ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(D().dev, &ng, gp.data()));
  int ord = copy_group(), idx = 0;  // a copy-only group
  if (ord >= 0) *kind = "copy engine";
  for (uint32_t i = 0; i < ng && ord < 0; ++i)  // else the compute group, its second queue when it has one
    if (gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)
      ord = (int)i, idx = gp[i].numQueues > 1 ? 1 : 0, *kind = idx ? "second compute queue" : "compute queue";
  if (ord < 0) ord = 0;
  ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, (uint32_t)ord, (uint32_t)idx, 2 /* in order */,
                             2 /* asynchronous */, 0};
  ze_command_list_handle_t l = nullptr;
  ZE_CHECK(zeCommandListCreateImmediate(C(), D().dev, &qd, &l));
  *ord_out = ord;
  *idx_out = idx;
  return l;
}
// Events the copy list signals after a batch of copies: 0 and 1 (used alternately) the main list waits on before
// kernels read the copied memory (the wait, device scope, has the compute side invalidate its caches, which a host
// synchronization alone does not promise); 2 and 3 the copy thread waits on before it reuses a part of its staging.
inline ze_event_handle_t copy_event(int i) {
  if (!D().copy_ev[0]) {
    ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, 4};
    ze_event_pool_handle_t pool = nullptr;
    ZE_CHECK(zeEventPoolCreate(C(), &pd, 1, &D().dev, &pool));
    for (uint32_t k = 0; k < 4; ++k) {
      ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, k, 0x4 /* signal: host scope */, 0x2 /* wait: device scope */};
      ZE_CHECK(zeEventCreate(pool, &ed, &D().copy_ev[k]));
    }
  }
  return D().copy_ev[i & 3];
}
// The plan calculator's GPU (serverz --plan-for, tools/server_plan.h): a GPU kind (its PCI device ID, integrated or
// not, its sub-groups and extensions) and its memory, which the memory plans read in place of this GPU's: integrated(),
// xehpc(), pci_device_id() (the engine's kind and its defaults, gemm/layer.h), ClRt::init's sg8 / xmx / block2d, the
// WDDM budget, and the device's global_mem, which the plan sets for its dry loads (device_mem() and every rule that
// reads it). Set only by --plan-for, around dry loads, after the GPU is open: nothing is allocated, launched or built
// then (a dry load builds no kernels; kind_for, a split's choice over its GPUs, reads the devices' own properties)
struct PlanAs {
  bool on = false;
  uint32_t pci_id = 0;
  bool integrated = false;
  bool sg8 = false, xmx = false, block2d = false;  // (the kind's sub-groups and extensions, as ClRt::init reads them)
  uint64_t mem = 0;  // (bytes: the memory the driver gives; the plan sets the device's global_mem to it too)
  uint64_t map = 0;  // (bytes: the RAM Windows lets the card map, its non-local budget; 0: not planned)
  std::string name;
};
inline PlanAs plan_as;
// this thread's GPU shares the system RAM (an iGPU: ZE_DEVICE_PROPERTY_FLAG_INTEGRATED)
inline bool integrated() {
  if (plan_as.on) return plan_as.integrated;
  Dev& d = D();
  if (d.integ < 0) {
    ze_device_properties_t dp{};
    dp.stype = ZE_STYPE_DEVICE_PROPERTIES;
    d.integ = zeDeviceGetProperties(d.dev, &dp) == 0 && (dp.flags & 1u) ? 1 : 0;
  }
  return d.integ == 1;
}
// this thread's GPU has a dedicated copy-only command queue group: the group new_copy_list puts copy_list() on (one
// source for both, so the 1-token copy overlap, xcache.h copy_overlap_on, is never on with the list on a compute queue)
inline bool has_copy_engine() { return copy_group() >= 0; }
// this thread's GPU is a Data Center GPU Max (Ponte Vecchio, Xe-HPC: device IDs 0x0BD0-0x0BDB, the Max 1550 0x0BD5;
// or its name), 2026-11-21: the defaults hibagus's sweeps measured there (zero/xe2/engine_xe2.h xehpc_on)
inline bool xehpc() {
  if (plan_as.on) return plan_as.pci_id >= 0x0BD0 && plan_as.pci_id <= 0x0BDB;
  Dev& d = D();
  if (d.xehpc_dev < 0) {
    ze_device_properties_t dp{};
    dp.stype = ZE_STYPE_DEVICE_PROPERTIES;
    d.xehpc_dev = zeDeviceGetProperties(d.dev, &dp) == 0 &&
                          ((dp.deviceId >= 0x0BD0 && dp.deviceId <= 0x0BDB) || strstr(dp.name, "Data Center GPU Max") != nullptr)
                      ? 1 : 0;
  }
  return d.xehpc_dev == 1;
}
// this thread's GPU's PCI device ID (Level Zero's deviceId: a Pro B60 0xE211, a Pro B65 0xE222, a Pro B70 0xE223); 0 if
// not known
inline uint32_t pci_device_id() {
  if (plan_as.on) return plan_as.pci_id;
  Dev& d = D();
  if (d.pci_id < 0) {
    ze_device_properties_t dp{};
    dp.stype = ZE_STYPE_DEVICE_PROPERTIES;
    d.pci_id = zeDeviceGetProperties(d.dev, &dp) != 0 ? 0 : (int64_t)dp.deviceId;
  }
  return (uint32_t)d.pci_id;
}
// this thread's GPU is Battlemage's BMG-G21 die (0xE200-0xE21F: the B580 0xE20B, B570 0xE20C, Pro B60 0xE211, Pro B50
// 0xE212, ...), not BMG-G31 (0xE220-0xE22F: the Pro B65 0xE222, B70 0xE223), whatever its core count
inline bool bmg_g21() {
  const uint32_t id = pci_device_id();
  return id >= 0xE200 && id <= 0xE21F;
}
// this thread's GPU is Panther Lake's integrated Xe3 (the Arc B390 / B370: 0xB080-0xB0BF), not Lunar Lake's Xe2
// (the 140V, 0x64xx)
inline bool panther_lake() {
  const uint32_t id = pci_device_id();
  return id >= 0xB080 && id <= 0xB0BF;
}
// this thread's GPU is an Xe-LPG iGPU (0x7D00-0x7DFF: Meteor Lake, e.g. the Core Ultra 5 125H's 0x7D55, and Arrow
// Lake), not Xe-LP (Tiger / Alder / Raptor Lake's Iris Xe and UHD, DG1), whose compiler spills kernels Xe-LPG keeps in
// registers (no 256-register mode there: ocloc 26.40 tgllp, h8r_act at HB=1024, 350 scratch messages, 2026-11-26)
inline bool xe_lpg() {
  const uint32_t id = pci_device_id();
  return id >= 0x7D00 && id <= 0x7DFF;
}
// ARC_GRF (a test, 2026-12-09; the register-file sweep, bench/gpu_sweep -Grf): every kernel's register file by hand,
// over the family switches (ARC_MOE_GRF, ARC_MOE_SMALL_GRF, ARC_MOE_Q2F_GRF, the kinds' defaults):
//   ARC_GRF=all=128 | all=256              every program built at that register file
//   ARC_GRF=attn_q8=256,moe_gateup_q=128   those kernels (by name) only; with all=... in the same list, the names win
// One start-up line says the overrides. Failsafes: Xe-LP has no 256-register mode, so =256 is ignored there (said);
// a kernel whose launch asks more work-items than its override's build takes goes back to its program's own build
// (said, ZKernel::alt); the spill warning (ClRt::kernel) still names any form that spills.
struct GrfSpec {
  int all = 0;                                   // 0: none, else 128 / 256
  std::unordered_map<std::string, int> by_name;  // kernel name -> 128 / 256
};
inline const GrfSpec& grf_spec() {
  static const GrfSpec s = [] {
    GrfSpec g;
    const char* e = getenv("ARC_GRF");
    if (!e || !*e) return g;
    std::string said;
    std::stringstream ss(e);
    std::string item;
    while (std::getline(ss, item, ',')) {
      while (!item.empty() && item.front() == ' ') item.erase(item.begin());
      while (!item.empty() && item.back() == ' ') item.pop_back();
      if (item.empty()) continue;
      const size_t eq = item.find('=');
      const std::string key = eq == std::string::npos ? "" : item.substr(0, eq);
      const int v = eq == std::string::npos ? 0 : atoi(item.c_str() + eq + 1);
      if (key.empty() || (v != 128 && v != 256)) {
        zlog::eprintf("inferzero: ARC_GRF: \"%s\" ignored (name=128 / name=256, or all=128 / all=256)\n", item.c_str());
        continue;
      }
      if (key == "all") g.all = v;
      else g.by_name[key] = v;
      said += (said.empty() ? "" : ", ") + key + "=" + std::to_string(v);
    }
    if (!said.empty())
      zlog::eprintf("inferzero: ARC_GRF (a test): register files by hand, over the family switches: %s%s\n", said.c_str(),
                    g.all && !g.by_name.empty() ? " (the named kernels over all=)" : "");
    return g;
  }();
  return s;
}
inline constexpr const char* kGrfOpt = "-cl-intel-256-GRF-per-thread";
inline int grf_of(const std::string& opts) { return opts.find(kGrfOpt) != std::string::npos ? 256 : 128; }
// opts at the register file `want` (128: the 256 option taken out; 256: put in front, as the engine's kGrf256 is)
inline std::string grf_set(std::string opts, int want) {
  for (size_t at; (at = opts.find(kGrfOpt)) != std::string::npos;) {
    size_t n = strlen(kGrfOpt);
    if (at + n < opts.size() && opts[at + n] == ' ') ++n;
    opts.erase(at, n);
  }
  return want == 256 ? std::string(kGrfOpt) + " " + opts : opts;
}
// this thread's GPU is Xe-LP (no 256-register mode): ARC_GRF's 256 not taken there
inline bool grf_xe_lp() {
  Dev& d = D();
  return gemm::kind_of(pci_device_id(), d.integ == 1, false, false) == gemm::Kind::XeLP;
}
inline bool grf_256_ok() {
  if (!grf_xe_lp()) return true;
  static std::atomic<bool> said{false};
  if (!said.exchange(true))
    zlog::eprintf("inferzero: ARC_GRF: 256 ignored on this GPU (Xe-LP has no 256-register mode)\n");
  return false;
}
// this thread's GPU's hardware threads (EUs x threads per EU: a Pro B70 2,048, a B60 1,280); 0 if not known
inline uint32_t hw_threads() {
  Dev& d = D();
  if (d.hw_thr < 0) {
    ze_device_properties_t dp{};
    dp.stype = ZE_STYPE_DEVICE_PROPERTIES;
    d.hw_thr = zeDeviceGetProperties(d.dev, &dp) != 0
                   ? 0 : (int64_t)dp.numSlices * dp.numSubslicesPerSlice * dp.numEUsPerSubslice * dp.numThreadsPerEU;
  }
  return (uint32_t)d.hw_thr;
}
// kernel timestamps for profiling (engine.profile: clEnqueueNDRangeKernel asked for an event): events come from pools
// of 4096 host-visible timestamp events and go back to a free list on clReleaseEvent
inline ze_event_handle_t ev_get() {
  if (D().ev_free.empty()) {
    if (D().ev_ns_per_tick == 0) {
      ze_device_properties_t dp{};
      dp.stype = ZE_STYPE_DEVICE_PROPERTIES;  // (this stype: timerResolution in ns per tick)
      ZE_CHECK(zeDeviceGetProperties(D().dev, &dp));
      D().ev_ns_per_tick = dp.timerResolution ? (double)dp.timerResolution : 1.0;
      if (dp.kernelTimestampValidBits && dp.kernelTimestampValidBits < 64) D().ev_mask = (1ull << dp.kernelTimestampValidBits) - 1;
    }
    const uint32_t n = 4096;
    ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 | 0x4 /* host visible, kernel timestamps */, n};
    ze_event_pool_handle_t pool;
    ZE_CHECK(zeEventPoolCreate(C(), &pd, 1, &D().dev, &pool));
    for (uint32_t i = 0; i < n; ++i) {
      ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, i, 0x4 /* host scope */, 0};
      ze_event_handle_t e;
      ZE_CHECK(zeEventCreate(pool, &ed, &e));
      D().ev_free.push_back(e);
    }
    D().ev_total += n;
  }
  ze_event_handle_t e = D().ev_free.back();
  D().ev_free.pop_back();
  return e;
}
inline void* host_alloc(size_t n) {
  ze_host_mem_alloc_desc_t hd{ZE_STYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
  void* p = nullptr;
  if (oom_throws) {
    if (zeMemAllocHost(C(), &hd, n, 4096, &p) != ZE_RESULT_SUCCESS)
      throw std::runtime_error("host allocation of " + std::to_string(n >> 20) + " MB failed");
    return p;
  }
  ZE_CHECK(zeMemAllocHost(C(), &hd, n, 4096, &p));
  return p;
}
// [p, p + bytes) inside one host USM allocation of this GPU's context (zeMemAllocHost: host_alloc), which its kernels
// can read through a raw pointer (Engine::copy_from_host_k). Anything else is false: malloc / new, a GPU's or shared
// allocation, a range past its allocation's end, or a loader without the two calls (ze_min.h, optional).
// runz --host-usm-check checks it on the driver (the Researcher's review of ze_min.h's type value, 2026-12-03)
inline bool host_usm(const void* p, size_t bytes) {
  if (!zeMemGetAllocProperties || !zeMemGetAddressRange) return false;
  ze_memory_allocation_properties_t pr{};
  pr.stype = ZE_STYPE_MEMORY_ALLOCATION_PROPERTIES;
  if (zeMemGetAllocProperties(C(), p, &pr, nullptr) != ZE_RESULT_SUCCESS || pr.type != ZE_MEMORY_TYPE_HOST_) return false;
  void* base = nullptr;
  size_t size = 0;
  if (zeMemGetAddressRange(C(), p, &base, &size) != ZE_RESULT_SUCCESS || !base) return false;
  return (const uint8_t*)p >= (const uint8_t*)base && (const uint8_t*)p + bytes <= (const uint8_t*)base + size;
}
// (the caller holds D().stage_mu until its copy through the buffer is over)
inline char* staging(size_t n) {
  if (n > D().stage_n) {
    // (the new one first, through host_alloc: a split model's shard short of memory throws (oom_throws) and leaves
    //  the old buffer in place)
    const size_t sz = std::max(n, (size_t)1 << 22);
    char* p = (char*)host_alloc(sz);
    // (not through mem_free: the bounce buffer of reads and writes is never a kernel argument, so its free leaves no
    //  cached argument naming it and need not move mem_gen; 2026-12-05, #124: its free through mem_free, when the
    //  step's first read past 4 MiB grew it, set every cached argument again)
    if (D().stage) { sync(); zeMemFree(C(), D().stage); }
    D().stage = p;
    D().stage_n = sz;
  }
  return D().stage;
}
inline void* device_alloc(size_t n) {
  ze_device_mem_alloc_desc_t dd{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
  void* p = nullptr;
  ze_result_t r = ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
  if (oom_test && n >= (256u << 20)) oom_test = false;
  else r = zeMemAllocDevice(C(), &dd, std::max<size_t>(n, 64), 4096, D().dev, &p);
  for (int i = 0; r != ZE_RESULT_SUCCESS && i < 8 && oom_hook && oom_hook(); ++i)
    r = zeMemAllocDevice(C(), &dd, std::max<size_t>(n, 64), 4096, D().dev, &p);
  if (r != ZE_RESULT_SUCCESS) {
    char msg[160];
    snprintf(msg, sizeof msg, "device allocation of %.1f MB failed on GPU %d (0x%x; %.2f GiB allocated)", n / 1e6,
             D().index, r, D().device_bytes / 1073741824.0);
    if (oom_throws) throw std::runtime_error(msg);
    // (the end of the process: an error line, and the GPU and RAM numbers that say why, docs/logging.md)
    LOG_ERR("inferzero: %s%s%s\n", msg, ze_result_text(r),
            r == 0x70000002u || r == 0x70000003u ? ": close other programs that use the GPU, or take a smaller context or model" : "");
    if (ze_fail_hook) ze_fail_hook();
    fflush(stderr);
    _Exit(1);
  }
  D().device_bytes += n;
  return p;
}
// What Windows lets this process keep resident on the GPU now (WDDM budget, DXGI) and what it uses: the GPU share is
// an upper bound, the budget shrinks when the system is short of memory. Returns false without the numbers.
// non_local: the shared (system-memory) segment instead, what Windows lets the GPU map of host memory: pinned host
// memory a discrete card copies from counts against it (the RAM tier of MoE experts, engine_stream.h; issue #82)
inline bool video_budget(uint64_t& budget, uint64_t& usage, bool non_local = false) {
#ifndef _WIN32
  (void)budget, (void)usage, (void)non_local;
  return false;  // (no WDDM budget on Linux: Level Zero Sysman later, docs/linux-port.md)
#else
  // (the plan calculator's card, not this machine's adapters: a split planned on the laptop read its iGPU's figure)
  if (plan_as.on) {
    if (plan_as.integrated || (non_local && !plan_as.map)) return false;
    budget = non_local ? plan_as.map : plan_as.mem;
    usage = non_local ? 0 : D().device_bytes.load();
    return true;
  }
  IDXGIFactory4* f = nullptr;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&f))) return false;
  bool ok = false;
  // (the Intel adapter of this thread's GPU: on a discrete card the one with the most memory of its own, on an iGPU
  //  the one with the least. The first Intel adapter, as before 2026-11-23, was the iGPU on a desktop with one and a
  //  B70: "Windows budget 47.13 GiB" on a 32 GB card, issue #82)
  const bool want_dedicated = !integrated();
  uint64_t best = 0;
  bool have = false;
  // (audit 2026-11-12 #5: any failure ends the walk; before, an error other than NOT_FOUND ran the body with the
  //  adapter the last pass had released)
  for (UINT i = 0;; ++i) {
    IDXGIAdapter1* a1 = nullptr;
    if (f->EnumAdapters1(i, &a1) != S_OK || !a1) break;
    DXGI_ADAPTER_DESC1 d{};
    IDXGIAdapter3* a3 = nullptr;
    if (SUCCEEDED(a1->GetDesc1(&d)) && d.VendorId == 0x8086 && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
        SUCCEEDED(a1->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3))) {
      const uint64_t ded = (uint64_t)d.DedicatedVideoMemory;
      const bool better = !have || (want_dedicated ? ded > best : ded < best);
      DXGI_QUERY_VIDEO_MEMORY_INFO m{};
      if (better && SUCCEEDED(a3->QueryVideoMemoryInfo(0, non_local ? DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL : DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &m))) {
        budget = m.Budget;
        usage = m.CurrentUsage;
        best = ded, have = true, ok = true;
      }
      a3->Release();
    }
    a1->Release();
  }
  f->Release();
  return ok;
#endif
}
// The non-local (shared-segment) WDDM budget over every Intel card, and what they have in use: min_budget the
// smallest budget a card has (an isolated 1-GPU context's layer split works under it, every card's own on alike
// cards) and sum_usage what they all map together (each card's staging and tier; #219 Part A, engine_stream.h).
// Windows only; false on Linux. cards_out, when not null, gets the cards that answered with a budget.
inline bool video_budget_nonlocal_sum(uint64_t& min_budget, uint64_t& sum_usage, int* cards_out = nullptr) {
  min_budget = 0;
  sum_usage = 0;
#ifndef _WIN32
  (void)cards_out;
  return false;  // (no WDDM budget on Linux)
#else
  IDXGIFactory4* f = nullptr;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&f))) return false;
  int cards = 0;
  for (UINT i = 0;; ++i) {
    IDXGIAdapter1* a1 = nullptr;
    if (f->EnumAdapters1(i, &a1) != S_OK || !a1) break;
    DXGI_ADAPTER_DESC1 d{};
    IDXGIAdapter3* a3 = nullptr;
    if (SUCCEEDED(a1->GetDesc1(&d)) && d.VendorId == 0x8086 && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
        (uint64_t)d.DedicatedVideoMemory >= (1ull << 30) &&
        SUCCEEDED(a1->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3))) {
      DXGI_QUERY_VIDEO_MEMORY_INFO m{};
      if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &m)) && m.Budget > 0) {
        min_budget = cards == 0 ? m.Budget : std::min(min_budget, m.Budget);
        sum_usage += m.CurrentUsage;
        ++cards;
      }
      a3->Release();
    }
    a1->Release();
  }
  f->Release();
  if (cards_out) *cards_out = cards;
  return cards > 0 && min_budget > 0;
#endif
}
// The WDDM budget and use (the card's own memory) of this thread's GPU for certain, and the adapter's name: the adapter
// whose LUID is the device's (Level Zero's ZE_extension_device_luid, DXGI_ADAPTER_DESC1::AdapterLuid), so a machine with
// two cards reads the one the engine runs on (#125: hansong80 and lact-lab run two A770s, one per run). Without the
// device's LUID (a driver without the extension): the one Intel adapter with 1 GiB or more of memory of its own, if
// there is only one (an iGPU's dedicated memory is a small carve-out); false otherwise, and on Linux
// (2026-12-07, fix/xcache-budget, the Researcher's review)
// non_local: the RAM the GPU maps instead, where WDDM moves a card's buffers to
inline bool video_budget_this(uint64_t& budget, uint64_t& usage, std::string& name, bool non_local = false) {
  name.clear();
  // (the plan calculator's card: its memory the budget, the engine's count the use (nothing allocated: 0); the RAM it
  //  maps as --plan-for planned it, plan_as.map)
  if (plan_as.on) {
#ifdef _WIN32
    if (plan_as.integrated || (non_local && !plan_as.map)) return false;
    budget = non_local ? plan_as.map : plan_as.mem, usage = non_local ? 0 : D().device_bytes.load();
    name = plan_as.name + " (planned)";
    return true;
#else
    (void)budget, (void)usage, (void)non_local;
    return false;
#endif
  }
#ifndef _WIN32
  (void)budget, (void)usage, (void)non_local;
  return false;
#else
  uint8_t luid[8] = {};
  bool have_luid = false;
  {
    ze_device_luid_ext_properties_t lp{};
    lp.stype = ZE_STYPE_DEVICE_LUID_EXT_PROPERTIES;
    ze_device_properties_t dp{};
    dp.stype = ZE_STYPE_DEVICE_PROPERTIES;
    dp.pNext = &lp;
    if (zeDeviceGetProperties(D().dev, &dp) == 0) {
      memcpy(luid, lp.luid, 8);
      for (uint8_t b : luid) have_luid = have_luid || b != 0;
    }
  }
  IDXGIFactory4* f = nullptr;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&f))) return false;
  int matched = 0, cards = 0;
  for (UINT i = 0;; ++i) {
    IDXGIAdapter1* a1 = nullptr;
    if (f->EnumAdapters1(i, &a1) != S_OK || !a1) break;
    DXGI_ADAPTER_DESC1 d{};
    IDXGIAdapter3* a3 = nullptr;
    if (SUCCEEDED(a1->GetDesc1(&d)) && d.VendorId == 0x8086 && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
      uint8_t al[8];
      memcpy(al, &d.AdapterLuid.LowPart, 4);
      memcpy(al + 4, &d.AdapterLuid.HighPart, 4);
      const bool card = (uint64_t)d.DedicatedVideoMemory >= (1ull << 30);
      cards += card;
      // (by LUID; without one, every card is a candidate and the count decides below)
      const bool pick = have_luid ? memcmp(al, luid, 8) == 0 : card;
      DXGI_QUERY_VIDEO_MEMORY_INFO m{};
      if (pick && SUCCEEDED(a1->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3))) {
        const auto seg = non_local ? DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL : DXGI_MEMORY_SEGMENT_GROUP_LOCAL;
        if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, seg, &m))) {
          budget = m.Budget;
          usage = m.CurrentUsage;
          char s[256] = "";
          WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, s, (int)sizeof s, nullptr, nullptr);
          name = s;
          ++matched;
        }
        a3->Release();
      }
    }
    a1->Release();
  }
  f->Release();
  return have_luid ? matched == 1 : matched == 1 && cards == 1;
#endif
}
inline int note_layer = -1, note_T = -1;  // (diagnostics: the layer and rows the engine is working on)
inline void print_memory(int lvl = zlog::INF) {
  if (note_layer >= 0) zlog::log(lvl, "  (layer %d, %d rows)\n", note_layer, note_T);
  uint64_t b = 0, u = 0;
  const uint64_t avail = plat::ram_available();
  if (video_budget(b, u))
    zlog::log(lvl, "  GPU memory: Windows budget %.2f GiB, in use %.2f GiB (allocated by the engine %.2f GiB); RAM free %.2f GiB\n",
            b / 1073741824.0, u / 1073741824.0, D().device_bytes / 1073741824.0, avail / 1073741824.0);
  uint64_t nb = 0, nu = 0;  // (the shared segment: RAM the GPU maps, pinned host memory included; issue #82)
  // (#219 Part A: this GPU's context is its own, so the line says its budget and use and, when the cards answer,
  //  what they all map together; without the sum it is the one line as before)
  std::string nl_name;  // (video_budget_this's adapter name, not printed here)
  uint64_t sb = 0, su = 0;  // (every card's budget and use, video_budget_nonlocal_sum)
  if (!integrated() && D().zctx_iso && video_budget_this(nb, nu, nl_name, true)) {
    if (video_budget_nonlocal_sum(sb, su))
      zlog::log(lvl, "  RAM the GPU maps: Windows budget %.2f GiB, in use %.2f GiB (all GPUs %.2f GiB)\n",
                nb / 1073741824.0, nu / 1073741824.0, su / 1073741824.0);
    else
      zlog::log(lvl, "  RAM the GPU maps: Windows budget %.2f GiB, in use %.2f GiB\n", nb / 1073741824.0,
                nu / 1073741824.0);
  } else if (!integrated() && video_budget(nb, nu, true))  // (an iGPU's memory is all local: 0 there)
    zlog::log(lvl, "  RAM the GPU maps: Windows budget %.2f GiB, in use %.2f GiB\n", nb / 1073741824.0, nu / 1073741824.0);
#ifndef _WIN32
  else
    zlog::log(lvl, "  GPU memory: allocated by the engine %.2f GiB; RAM free %.2f GiB\n", D().device_bytes / 1073741824.0,
              avail / 1073741824.0);
#endif
}
// memory the engine allocated itself (host USM, device pools) as a buffer kernels can take as an argument
inline ZMem* wrap(void* p, size_t n) {
  ZMem* m = new ZMem{(char*)p, n, false, &D()};
  D().mems.insert(m);
  return m;
}
struct Mapping { ZMem* m; size_t off, n; void* host; cl_map_flags flags; };  // (flags: a read-only map is not written back)
inline std::vector<Mapping>& maps() {
  if (!D().maps) D().maps = new std::vector<Mapping>;
  return *D().maps;
}

// OpenCL.dll, only to compile kernels (its native binaries load into Level Zero)
namespace rcl {
typedef cl_int(__stdcall* GetPlatformIDs)(cl_uint, void**, cl_uint*);
typedef cl_int(__stdcall* GetDeviceIDs)(void*, cl_ulong, cl_uint, void**, cl_uint*);
typedef cl_int(__stdcall* GetDeviceInfo)(void*, cl_uint, size_t, void*, size_t*);
typedef void*(__stdcall* CreateContext)(const intptr_t*, cl_uint, void* const*, void*, void*, cl_int*);
typedef void*(__stdcall* CreateProgramWithSource)(void*, cl_uint, const char**, const size_t*, cl_int*);
typedef cl_int(__stdcall* BuildProgram)(void*, cl_uint, void* const*, const char*, void*, void*);
typedef cl_int(__stdcall* GetProgramBuildInfo)(void*, void*, cl_uint, size_t, void*, size_t*);
typedef cl_int(__stdcall* GetProgramInfo)(void*, cl_uint, size_t, void*, size_t*);
typedef cl_int(__stdcall* ReleaseProgram)(void*);
typedef cl_int(__stdcall* GetPlatformInfo)(void*, cl_uint, size_t, void*, size_t*);
inline GetPlatformInfo getPlatformInfo;
inline GetPlatformIDs getPlatformIDs;
inline GetDeviceIDs getDeviceIDs;
inline GetDeviceInfo getDeviceInfo;
inline CreateContext createContext;
inline CreateProgramWithSource createProgramWithSource;
inline BuildProgram buildProgram;
inline GetProgramBuildInfo getProgramBuildInfo;
inline GetProgramInfo getProgramInfo;
inline ReleaseProgram releaseProgram;
inline void *device = nullptr, *context = nullptr;
// The compiler's device: the GPU the kernels run on. Its native binaries load only into a Level Zero device of the
// same kind, and the engine reads its features (8-lane sub-groups, DPAS, 2D loads) from it. Before 2026-11-14 it was
// the first GPU of the first platform with one, so a Linux machine with Mesa's rusticl listed first, a Windows one with
// Microsoft's OpenCLOn12 listed first (a B70 on issue #12 has it), or an Intel iGPU listed before an Arc card could
// compile for the wrong one (issue #11, a clinfo of 2 B60s with rusticl next to Intel's platform). Now: Intel's
// platforms before others (those of Mesa, Microsoft and PoCL last), and on them the GPU with Level Zero GPU 0's PCI
// device id (want_id, cl_intel_device_attribute_query) or else its name (want_name); with no match, the first GPU as
// before. On a machine with one Intel GPU and only Intel's platform, the same device as before.
inline std::string platform_name(void* p) {
  char s[256] = {};
  if (!getPlatformInfo || getPlatformInfo(p, 0x0902 /* CL_PLATFORM_NAME */, sizeof(s) - 1, s, nullptr) != 0) return "";
  return s;
}
inline bool foreign_platform(const std::string& name) {  // (OpenCL on other stacks: not Intel's compiler)
  std::string n = name;
  for (char& c : n) c = (char)tolower((unsigned char)c);
  for (const char* f : {"rusticl", "openclon12", "clover", "portable computing language", "pocl"})
    if (n.find(f) != std::string::npos) return true;
  return false;
}
inline bool load(const char* want_name = nullptr, uint32_t want_id = 0) {
  if (context) return true;  // (a second engine in the process: the same compiler context, no second DLL reference)
  void* h = plat::dl_open("OpenCL.dll", "libOpenCL.so.1");
  if (!h) return false;
#define RCL(var, name) var = (decltype(var))plat::dl_sym(h, name); if (!var) { plat::dl_close(h); return false; }
  RCL(getPlatformIDs, "clGetPlatformIDs") RCL(getDeviceIDs, "clGetDeviceIDs") RCL(getDeviceInfo, "clGetDeviceInfo")
  RCL(createContext, "clCreateContext") RCL(createProgramWithSource, "clCreateProgramWithSource")
  RCL(buildProgram, "clBuildProgram") RCL(getProgramBuildInfo, "clGetProgramBuildInfo")
  RCL(getProgramInfo, "clGetProgramInfo") RCL(releaseProgram, "clReleaseProgram")
#undef RCL
  getPlatformInfo = (GetPlatformInfo)plat::dl_sym(h, "clGetPlatformInfo");  // (only to rank the platforms)
  auto fail = [&] {  // (no compiler context: the DLL let go, a later call starts over)
    device = context = nullptr;
    plat::dl_close(h);
    return false;
  };
  cl_uint np = 0;
  if (getPlatformIDs(0, nullptr, &np) != 0 || !np) return fail();
  std::vector<void*> plats(np);
  getPlatformIDs(np, plats.data(), nullptr);
  // (the platforms in their order, others' stacks after Intel's and the rest)
  std::vector<void*> order;
  for (int pass = 0; pass < 2; ++pass)
    for (void* p : plats)
      if (foreign_platform(platform_name(p)) == (pass == 1)) order.push_back(p);
  // (the first GPU in that order, an Intel one (vendor 0x8086) before others: the choice when none matches Level Zero's;
  //  a hybrid laptop's NVIDIA or AMD GPU only when there is no Intel one at all, as before; review of 2026-11-14)
  void* first = nullptr;
  void* first_any = nullptr;
  void* match = nullptr;
  for (void* p : order) {
    cl_uint nd = 0;
    if (getDeviceIDs(p, 1u << 2, 0, nullptr, &nd) != 0 || !nd) continue;
    std::vector<void*> ds(nd);
    if (getDeviceIDs(p, 1u << 2, nd, ds.data(), nullptr) != 0) continue;
    if (!first_any) first_any = ds[0];
    if (!first)
      for (void* d : ds) {
        cl_uint vendor = 0;
        if (getDeviceInfo(d, 0x1001 /* CL_DEVICE_VENDOR_ID */, sizeof vendor, &vendor, nullptr) == 0 && vendor == 0x8086) {
          first = d;
          break;
        }
      }
    if (!want_id && !(want_name && *want_name)) {
      if (first) break;  // (no hints: the first Intel GPU, else keep looking for one)
      continue;
    }
    for (void* d : ds) {
      cl_uint id = 0;
      char name[256] = {};
      const bool id_ok = want_id && getDeviceInfo(d, 0x4251 /* CL_DEVICE_ID_INTEL */, sizeof id, &id, nullptr) == 0 && id == want_id;
      const bool name_ok = want_name && *want_name && getDeviceInfo(d, 0x102B /* CL_DEVICE_NAME */, sizeof(name) - 1, name, nullptr) == 0 &&
                           std::string(name) == want_name;
      if (id_ok || (name_ok && !match)) match = d;
      if (id_ok) break;
    }
    if (match) break;
  }
  device = match ? match : first ? first : first_any;
  if (!device) return fail();
  cl_int err = 0;
  context = createContext(nullptr, 1, &device, nullptr, nullptr, &err);
  if (err != 0 || !context) return fail();
  {  // (which OpenCL platform compiles the kernels, and which were there: a Mesa rusticl or PoCL mix-up shows at
     //  once in the log; 2026-11-23, a B580 under CachyOS with rusticl next to Intel's lost its GPU)
    void* pl = nullptr;
    char dname[256] = {}, dver[128] = {};
    getDeviceInfo(device, 0x1031 /* CL_DEVICE_PLATFORM */, sizeof pl, &pl, nullptr);
    getDeviceInfo(device, 0x102B /* CL_DEVICE_NAME */, sizeof(dname) - 1, dname, nullptr);
    getDeviceInfo(device, 0x102D /* CL_DRIVER_VERSION */, sizeof(dver) - 1, dver, nullptr);
    // (the PCI device id after the driver: Meteor Lake's, Arrow Lake H's and the 140T's iGPUs share one OpenCL name,
    //  tests/test_launch_budget.ps1 keys its rows by both; audit 2026-11-30 #3)
    cl_uint pci = 0;
    if (getDeviceInfo(device, 0x4251 /* CL_DEVICE_ID_INTEL */, sizeof pci, &pci, nullptr) == 0 && pci)
      snprintf(dver + strlen(dver), sizeof dver - strlen(dver), ", PCI id 0x%04x", (unsigned)pci);
    const std::string pn = pl ? platform_name(pl) : std::string();
    std::string all;
    for (void* p : plats) all += (all.empty() ? "" : ", ") + platform_name(p);
    if (foreign_platform(pn))
      LOG_WRN("inferzero: the kernels compile on OpenCL platform \"%s\" (%s, driver %s), not Intel's: install Intel's "
              "compute runtime (platforms: %s)\n", pn.c_str(), dname, dver, all.c_str());
    else
      zlog::eprintf("inferzero: kernels compiled by OpenCL platform \"%s\" (%s, driver %s); platforms: %s\n", pn.c_str(),
                    dname, dver, all.c_str());
  }
  return true;
}
// The compiler's device and context for another Level Zero GPU (P0, 2026-11-22: a layer split over unlike cards, each
// stage's kernels compiled for its own GPU): the OpenCL GPU whose CL_DEVICE_ID_INTEL is want_id (else whose name is
// want_name), with a context of its own, made once and kept for the process. GPU 0's: `device` / `context` above.
// False when no such OpenCL device is found (the caller keeps GPU 0's)
struct DevCtx {
  uint32_t id;
  void* dev;
  void* ctx;
};
inline bool device_for(const char* want_name, uint32_t want_id, void*& d, void*& c) {
  static std::mutex mu;
  static std::vector<DevCtx> known;
  std::lock_guard<std::mutex> g(mu);
  for (const DevCtx& k : known)
    if (k.id == want_id) { d = k.dev, c = k.ctx; return true; }
  if (!context) return false;
  cl_uint np = 0;
  if (getPlatformIDs(0, nullptr, &np) != 0 || !np) return false;
  std::vector<void*> plats(np);
  getPlatformIDs(np, plats.data(), nullptr);
  void* match = nullptr;
  for (void* p : plats) {
    if (foreign_platform(platform_name(p))) continue;
    cl_uint nd = 0;
    if (getDeviceIDs(p, 1u << 2, 0, nullptr, &nd) != 0 || !nd) continue;
    std::vector<void*> ds(nd);
    if (getDeviceIDs(p, 1u << 2, nd, ds.data(), nullptr) != 0) continue;
    for (void* x : ds) {
      cl_uint id = 0;
      char name[256] = {};
      const bool id_ok = want_id && getDeviceInfo(x, 0x4251 /* CL_DEVICE_ID_INTEL */, sizeof id, &id, nullptr) == 0 && id == want_id;
      const bool name_ok = want_name && *want_name &&
                           getDeviceInfo(x, 0x102B /* CL_DEVICE_NAME */, sizeof(name) - 1, name, nullptr) == 0 &&
                           std::string(name) == want_name;
      if (id_ok || (name_ok && !match)) match = x;
      if (id_ok) break;
    }
    if (match) break;
  }
  if (!match) return false;
  if (match == device) {
    d = device, c = context;
  } else {
    cl_int err = 0;
    void* ctx = createContext(nullptr, 1, &match, nullptr, nullptr, &err);
    if (err != 0 || !ctx) return false;
    d = match, c = ctx;
  }
  known.push_back({want_id, d, c});
  return true;
}
}  // namespace rcl
}  // namespace zrt

// ---- the OpenCL calls of the engine
inline cl_int clFinish(cl_command_queue) { const zrt::WhyDefault why("finish"); zrt::sync(); return CL_SUCCESS; }
inline cl_int clFlush(cl_command_queue) { return CL_SUCCESS; }
namespace zrt {
// (counts the enqueued commands that can write a GPU buffer: a kernel, a write, a copy, a fill, an unmap; the host CPU
//  path reuses its copy of the activations while it has not moved, zero/cpu/engine_hostcpu.h)
inline std::atomic<uint64_t> gpu_writes{0};
}  // namespace zrt
inline cl_int clEnqueueCopyBuffer(cl_command_queue, cl_mem src, cl_mem dst, size_t so, size_t doff, size_t n, cl_uint,
                                  const cl_event*, cl_event* ev) {
  zrt::gpu_writes.fetch_add(1, std::memory_order_relaxed);  // (a GPU buffer may change: the host CPU path's input copy is stale, engine_hostcpu.h)
  if (ev) *ev = nullptr;
  if (!n) return CL_SUCCESS;
  if (!src->absent.empty() || !dst->absent.empty()) {  // (a matrix gemm_check's load left out: no memory to copy)
    zlog::eprintf("inferzero: copy of %s, which this load did not upload (no_weights; refused)\n",
                  (!src->absent.empty() ? src : dst)->absent.c_str());
    return -30;
  }
  if (so + n > src->size || doff + n > dst->size) {  // (refused as OpenCL does, not copied over what follows)
    zlog::eprintf("inferzero: copy of %zu bytes past a buffer's end (source %zu + %zu of %zu, destination %zu + %zu of %zu; refused)\n",
            n, so, n, src->size, doff, n, dst->size);
    return -30;
  }
  // (ARC_BATCH: record into the active list so mid-step copies such as xhost_record do not cut the batch into
  //  per-layer segments on Windows WDDM; falls back to imm() if recording fails or debug modes are on)
  static const bool no_sync_each = !(getenv("ARC_ZE_SYNC_EACH") && atoi(getenv("ARC_ZE_SYNC_EACH")) != 0);
  static const bool no_fake_oom = !getenv("ARC_FAKE_OOM");
  static const bool no_watch = !(getenv("ARC_ZE_WATCH") && atol(getenv("ARC_ZE_WATCH")) > 0);
  if (no_sync_each && no_fake_oom && no_watch && !ev && !zrt::guard_on() && !zrt::dep_on() && !zrt::grouping()) {
    zrt::Dev& d = zrt::D();
    const bool same_dev = (!src->d || src->d == &d) && (!dst->d || dst->d == &d);
    if (same_dev && zrt::batching(d)) {
      const bool u = zrt::unordered(d);
      if (u && d.rec && d.rec_n >= d.rec_cap) zrt::flush(d);
      ze_command_list_handle_t rl = zrt::rec_list(d);
      bool ok = true;
      if (u && d.rec_n > 0) ok = zeCommandListAppendBarrier(rl, nullptr, 0, nullptr) == ZE_RESULT_SUCCESS;
      if (ok && zeCommandListAppendMemoryCopy(rl, dst->ptr + doff, src->ptr + so, n, nullptr, 0, nullptr) ==
                    ZE_RESULT_SUCCESS) {
        ++d.rec_n;
        if (d.rec_n >= d.rec_cap) zrt::flush(d);
        return CL_SUCCESS;
      }
    }
  }
  const zrt::WhyDefault why("copy");
  ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), dst->ptr + doff, src->ptr + so, n, nullptr, 0, nullptr));
  return CL_SUCCESS;
}
inline bool out_of_bounds(const char* what, cl_mem b, size_t off, size_t n) {
  if (b && !b->absent.empty()) {  // (a matrix gemm_check's load left out: no memory to touch)
    zlog::eprintf("inferzero: %s of %s, which this load did not upload (no_weights; refused)\n", what, b->absent.c_str());
    return true;
  }
  if (b && off + n <= b->size) return false;
  zlog::eprintf("inferzero: %s of %zu bytes at offset %zu past the end of a %zu-byte buffer (refused)\n", what, n,
          off, b ? b->size : (size_t)0);
  return true;
}
namespace zrt {
inline void dry_read_note(const char* what, cl_mem b, size_t n) {
  if (!launch_dry.load(std::memory_order_relaxed) || (b && b->dry_read_ok)) return;
  if (dry_reads.fetch_add(1) == 0)
    zlog::eprintf("inferzero: --spill-dry: a %s of %zu bytes read what no kernel wrote (a self-check without "
                  "zrt::LaunchReal, or a host read of results in the step: its forms may differ from a real run's)\n",
                  what, n);
}
}  // namespace zrt
inline cl_int clEnqueueReadBuffer(cl_command_queue, cl_mem b, cl_bool, size_t off, size_t n, void* host, cl_uint,
                                  const cl_event*, cl_event* ev) {
  zrt::dry_read_note("read", b, n);
  if (ev) *ev = nullptr;
  if (out_of_bounds("read", b, off, n)) return -30;
  const zrt::WhyDefault why("read");
  const std::lock_guard<std::mutex> lk(zrt::D().stage_mu);
  char* s = zrt::staging(n);
  ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), s, b->ptr + off, n, nullptr, 0, nullptr));
  zrt::sync();
  memcpy(host, s, n);
  return CL_SUCCESS;
}
namespace zrt {
inline void group_snap(GroupCheck& c) {
  c.snap.resize(c.in.size());
  for (size_t i = 0; i < c.in.size(); ++i) {
    c.snap[i].resize(c.in[i]->size);
    clEnqueueReadBuffer(nullptr, (cl_mem)c.in[i], 1, 0, c.in[i]->size, c.snap[i].data(), 0, nullptr, nullptr);
  }
}
inline void group_verify(GroupCheck& c) {
  std::vector<char> now;
  for (size_t i = 0; i < c.in.size(); ++i) {
    now.resize(c.in[i]->size);
    clEnqueueReadBuffer(nullptr, (cl_mem)c.in[i], 1, 0, c.in[i]->size, now.data(), 0, nullptr, nullptr);
    if (memcmp(now.data(), c.snap[i].data(), now.size()) != 0) {
      std::string ks;
      for (auto& o : c.used)
        if (ks.find(o.k) == std::string::npos) ks += (ks.empty() ? "" : ", ") + o.k;
      LOG_ERR("ARC_ZE_GROUP_CHECK: a launch group's declared input %zu of %zu changed inside the group; "
              "its launches: %s\n",
              i + 1, c.in.size(), ks.c_str());
      std::abort();  // (a destructor: no throw; a test mode)
    }
  }
}
// a launch inside a checked group: the byte ranges of its buffer arguments (group_note's where the caller gave them,
// else the whole buffer as written) must not overlap an earlier launch's in the group unless both read, nor write
// into a declared input
inline void group_launch(const ZKernel* k) {
  GroupCheck& c = *grp_chk;
  auto in_input = [&](uint64_t lo, uint64_t hi) {
    for (ZMem* m : c.in) {
      const uint64_t a = (uint64_t)(uintptr_t)m->ptr;
      if (lo < a + m->size && a < hi) return true;
    }
    return false;
  };
  auto where = [&](int arg) {
    return " (argument " + std::to_string(arg) + "; layer " + std::to_string(note_layer) + ", " +
           std::to_string(note_T) + " rows)";
  };
  std::vector<GroupCheck::Used> mine;
  for (size_t i = 0; i < k->args.size(); ++i) {
    const ZKernel::Arg& a = k->args[i];
    if (!a.set || a.sz != sizeof(void*)) continue;
    uint64_t p = 0;
    memcpy(&p, a.v, sizeof p);
    if (!p) continue;
    bool noted = false;
    for (auto& n : grp_notes)
      if (n.first == p) mine.push_back({n.second, k->name, (int)i}), noted = true;
    if (noted) continue;
    bool input = false;  // (an argument at a declared input's start or inside it: a read)
    for (ZMem* m : c.in) {
      const uint64_t b = (uint64_t)(uintptr_t)m->ptr;
      input |= p >= b && p < b + m->size;
    }
    if (input) continue;
    size_t bytes = 1;  // (the largest buffer at this address: a view at a buffer's start is smaller than it)
    for (ZMem* m : D().mems)
      if ((uint64_t)(uintptr_t)m->ptr == p) bytes = std::max(bytes, m->size);
    mine.push_back({{p, p + bytes, true}, k->name, (int)i});
  }
  grp_notes.clear();
  for (const GroupCheck::Used& u : mine) {
    if (u.u.write && in_input(u.u.lo, u.u.hi))
      throw std::runtime_error("ARC_ZE_GROUP_CHECK: " + k->name + " writes into one of its launch group's declared "
                               "inputs" + where(u.arg));
    for (const GroupCheck::Used& o : c.used)
      if (u.u.lo < o.u.hi && o.u.lo < u.u.hi && (u.u.write || o.u.write))
        throw std::runtime_error("ARC_ZE_GROUP_CHECK: " + k->name + " and " + o.k + ", in one launch group, touch the "
                                 "same bytes and one of them writes them (" + std::to_string(u.u.hi - u.u.lo) +
                                 " and " + std::to_string(o.u.hi - o.u.lo) + " bytes at offset " +
                                 std::to_string(u.u.lo > o.u.lo ? u.u.lo - o.u.lo : 0) + ")" + where(u.arg));
  }
  c.used.insert(c.used.end(), mine.begin(), mine.end());
}
}  // namespace zrt
inline cl_int clEnqueueWriteBuffer(cl_command_queue, cl_mem b, cl_bool, size_t off, size_t n, const void* host, cl_uint,
                                   const cl_event*, cl_event* ev) {
  zrt::gpu_writes.fetch_add(1, std::memory_order_relaxed);  // (a GPU buffer may change: the host CPU path's input copy is stale, engine_hostcpu.h)
  if (ev) *ev = nullptr;
  if (out_of_bounds("write", b, off, n)) return -30;
  const zrt::WhyDefault why("write");
  const std::lock_guard<std::mutex> lk(zrt::D().stage_mu);
  char* s = zrt::staging(n);
  zrt::sync();  // (the bounce buffer may still be read by an earlier copy)
  memcpy(s, host, n);
  ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), b->ptr + off, s, n, nullptr, 0, nullptr));
  zrt::sync();
  return CL_SUCCESS;
}
inline cl_int clEnqueueFillBuffer(cl_command_queue, cl_mem b, const void* pattern, size_t ps, size_t off, size_t n,
                                  cl_uint, const cl_event*, cl_event* ev) {
  zrt::gpu_writes.fetch_add(1, std::memory_order_relaxed);  // (a GPU buffer may change: the host CPU path's input copy is stale, engine_hostcpu.h)
  if (ev) *ev = nullptr;
  if (out_of_bounds("fill", b, off, n)) return -30;
  const zrt::WhyDefault why("fill");
  ZE_CHECK(zeCommandListAppendMemoryFill(zrt::imm(), b->ptr + off, pattern, ps, n, nullptr, 0, nullptr));
  zrt::sync();  // (the pattern is the caller's)
  return CL_SUCCESS;
}
inline void* clEnqueueMapBuffer(cl_command_queue, cl_mem b, cl_bool, cl_map_flags flags, size_t off, size_t n, cl_uint,
                                const cl_event*, cl_event* ev, cl_int* err) {
  if (ev) *ev = nullptr;
  // (bounds and a null buffer refused as the read / write / fill calls refuse them: audit 2026-11-14 L1)
  if (out_of_bounds("map", b, off, n)) {
    if (err) *err = -30;
    return nullptr;
  }
  void* h = zrt::host_alloc(n);
  const zrt::WhyDefault why("map");
  if (flags & CL_MAP_READ) {
    zrt::dry_read_note("map", b, n);
    ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), h, b->ptr + off, n, nullptr, 0, nullptr));
    zrt::sync();
  }
  zrt::maps().push_back({b, off, n, h, flags});
  if (err) *err = CL_SUCCESS;
  return h;
}
inline cl_int clEnqueueUnmapMemObject(cl_command_queue, cl_mem b, void* p, cl_uint, const cl_event*, cl_event* ev) {
  zrt::gpu_writes.fetch_add(1, std::memory_order_relaxed);  // (a GPU buffer may change: the host CPU path's input copy is stale, engine_hostcpu.h)
  if (ev) *ev = nullptr;
  for (size_t i = 0; i < zrt::maps().size(); ++i)
    if (zrt::maps()[i].host == p && zrt::maps()[i].m == b) {
      // (written back only for a map that may have been written, as OpenCL does: audit 2026-11-14 L2; the one caller,
      //  engine_load.h, maps for writing)
      if (zrt::maps()[i].flags & (CL_MAP_WRITE | (1 << 2) /* CL_MAP_WRITE_INVALIDATE_REGION */)) {
        const zrt::WhyDefault why("map");
        ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), b->ptr + zrt::maps()[i].off, p, zrt::maps()[i].n, nullptr, 0, nullptr));
        zrt::sync();
      }
      zrt::mem_free(zrt::C(), p);
      zrt::maps().erase(zrt::maps().begin() + i);
      return CL_SUCCESS;
    }
  return -30;  // (not a live map of b: nothing of ours to free)
}
namespace zrt {
// ARC_ZE_GUARD=1 (a test mode, 2026-12-22, #131): every buffer made with a 64 KiB guard zone after its end, filled with
// 0xA5; after each kernel (immediate lists: run with ARC_BATCH=0) the host waits and reads the guard zones of the
// buffers it was given, and a changed byte names the kernel, the argument, the buffer's size and where Engine::buf
// made it: a write past a buffer's end, which a GPU with nothing mapped there faults on. Slow; writes only
inline bool guard_on() {
  static const bool g = getenv("ARC_ZE_GUARD") && atoi(getenv("ARC_ZE_GUARD")) != 0;
  return g;
}
constexpr size_t kGuard = 65536;
inline void guard_fill(ZMem* m) {
  const unsigned char a5 = 0xA5;
  ZE_CHECK(zeCommandListAppendMemoryFill(imm(), m->ptr + m->size, &a5, 1, m->guard, nullptr, 0, nullptr));
  sync();
}
inline void guard_check(const ZKernel* k) {
  const std::string& kname = k->name;
  std::vector<unsigned char> h(kGuard);
  for (ZMem* m : k->guard_args) {
    if (!m || !m->guard || !D().mems.count(m)) continue;
    {
      const std::lock_guard<std::mutex> lk(D().stage_mu);
      char* st = staging(m->guard);
      sync();
      ZE_CHECK(zeCommandListAppendMemoryCopy(imm(), st, m->ptr + m->size, m->guard, nullptr, 0, nullptr));
      sync();
      memcpy(h.data(), st, m->guard);
    }
    size_t first = m->guard, last = 0, n = 0;
    for (size_t i = 0; i < m->guard; ++i)
      if (h[i] != 0xA5) first = std::min(first, i), last = i, ++n;
    if (!n) continue;
    zlog::eprintf("inferzero: ARC_ZE_GUARD: %s wrote past a buffer of %zu bytes (made at %s:%u): %zu bytes changed, "
                  "from %zu to %zu past its end\n", kname.c_str(), m->size, m->site_file ? m->site_file : "?",
                  m->site_line, n, first, last);
    guard_fill(m);
  }
}
}  // namespace zrt
inline cl_mem clCreateBuffer(cl_context, cl_mem_flags flags, size_t n, void* host, cl_int* err) {
  const size_t g = zrt::guard_on() ? zrt::kGuard : 0;
  ZMem* m = new ZMem{(char*)zrt::device_alloc(n + g), n, true, &zrt::D()};
  m->guard = g;
  if (g) zrt::guard_fill(m);
  zrt::D().mems.insert(m);
  if ((flags & CL_MEM_COPY_HOST_PTR) && host) clEnqueueWriteBuffer(nullptr, m, CL_TRUE, 0, n, host, 0, nullptr, nullptr);
  if (err) *err = CL_SUCCESS;
  return m;
}
inline cl_mem clCreateSubBuffer(cl_mem parent, cl_mem_flags, cl_buffer_create_type, const void* region, cl_int* err) {
  const cl_buffer_region* r = (const cl_buffer_region*)region;
  if (r->origin + r->size > parent->size) {
    if (err) *err = -13;
    return nullptr;
  }
  ZMem* m = new ZMem{parent->absent.empty() ? parent->ptr + r->origin : nullptr, r->size, false, &zrt::D()};
  m->absent = parent->absent;  // (a view of a matrix gemm_check's load left out: left out too, by the same name)
  zrt::D().mems.insert(m);
  if (err) *err = CL_SUCCESS;
  return m;
}
namespace zrt {
// a model matrix of n bytes that is not uploaded (EngineOptions::no_weights, gemm_check): a registered buffer with no
// memory behind it, so that every use of it stops with its name (ZMem::absent) instead of reaching address 0
inline cl_mem absent_buffer(size_t n, const std::string& name) {
  ZMem* m = new ZMem{nullptr, n, false, &D()};
  m->absent = name.empty() ? std::string("a model matrix") : name;
  D().mems.insert(m);
  return m;
}
}  // namespace zrt
inline cl_int clReleaseMemObject(cl_mem m, const std::source_location at = std::source_location::current()) {
  if (!m) return CL_SUCCESS;
  zrt::Dev& d = m->d ? *m->d : zrt::D();
  if (m->owner) {
    // (its result ignored as before: a split model frees its shards after a fault, engine_tp.h. With ARC_GPU_WAIT_S
    //  set, a free that waits past it is a hang too: audit 2026-11-23)
    const uint64_t lim = zrt::wait_limit_ns();
    if (zeCommandListHostSynchronize(zrt::imm(d, true), lim) == ZE_RESULT_NOT_READY && lim != UINT64_MAX)
      gpufail::gpu_fatal(gpufail::Hang, "GPU " + std::to_string(d.index) + ": the work before a buffer's free did not finish within " +
                                            std::to_string(lim / 1000000000ull) + " s (ARC_GPU_WAIT_S)");
    zrt::mem_free_n(zrt::ctx_of(d), m->ptr, at, m->size);  // (named by clReleaseMemObject's caller)
    d.device_bytes -= m->size;
  }
  d.mems.erase(m);
  delete m;
  return CL_SUCCESS;
}
// ARC_LAUNCH_STATS=1 (diagnostics, runz prints them per generated token): kernel launches, and the host time spent
// setting their arguments and appending them (the CPU's share of a step, against the GPU's)
namespace zrt {
inline const bool launch_stats = (getenv("ARC_LAUNCH_STATS") && atoi(getenv("ARC_LAUNCH_STATS")) != 0);
inline bool launch_stats_on() { return launch_stats; }
// (=2: the dependent steps counted too, src/dep_steps.h. Apart, as it costs host time, which =1 measures)
inline const bool dep_stats = launch_stats && std::atoi(getenv("ARC_LAUNCH_STATS")) >= 2;
inline bool dep_on() { return dep_stats; }
// (runz --kernel-kit, zero/kernel_kit.h: set before the engine loads; every kernel's arguments kept (ZKernel::kit_args)
//  and the arguments each build writes read from its binary, as for ARC_LAUNCH_STATS=2. Off: nothing changes)
inline bool kit = false;
inline void dep_launch(const ZKernel* k) {
  static thread_local std::vector<dep::Use> uses;
  uses.clear();
  for (size_t i = 0; i < k->args.size() && i < 64; ++i) {
    if (!(k->dep.global >> i & 1) || !k->args[i].set || k->args[i].sz != sizeof(uint64_t)) continue;
    uint64_t p = 0;
    memcpy(&p, k->args[i].v, sizeof p);
    const uint64_t n = i < k->dep_bytes.size() ? std::max<uint64_t>(k->dep_bytes[i], 1) : 1;
    if (p) uses.push_back({p, n, (k->dep.written >> i & 1) != 0});
  }
  if (uses.empty()) dep_steps.command();  // (nothing known of its buffers: a step of its own)
  else dep_steps.launch(uses);
}
inline std::atomic<uint64_t> launch_n{0}, launch_ns{0}, setarg_ns{0};
struct LaunchTimer {
  std::atomic<uint64_t>& acc;
  std::chrono::steady_clock::time_point t0 = launch_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  ~LaunchTimer() {
    if (launch_stats) acc += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  }
};

// ARC_ZE_WATCH=ms (diagnostics: which kernel runs long or loses the device; slow, every launch waited for alone).
// Each launch signals an event of its own and is waited for on that event, not on the shared command list, so the
// time and an error belong to it and not to another engine's work. A launch over `ms` is printed with its global /
// local sizes and arguments ("slow kernel"); one still running after 1.5 s is printed while it runs (a TDR is coming:
// Windows resets the GPU at 2 s); an error prints the last 64 launches (name, sizes, arguments, time) and ends the
// process as before. The arguments are the values given to Level Zero (a buffer as its device address).
inline const long watch_ms = getenv("ARC_ZE_WATCH") ? atol(getenv("ARC_ZE_WATCH")) : 0;
struct WatchEntry {
  uint64_t seq = 0;
  std::string name;
  uint32_t gs[3]{}, ls[3]{};
  std::vector<ZKernel::Arg> args;
  double ms = -1;  // (-1: not finished)
};
inline std::mutex watch_mu;
inline WatchEntry watch_ring[64];
inline uint64_t watch_seq = 0;
inline std::string watch_args(const std::vector<ZKernel::Arg>& args) {
  std::string s;
  char b[48];
  for (size_t i = 0; i < args.size(); ++i) {
    const ZKernel::Arg& a = args[i];
    if (!a.set) snprintf(b, sizeof b, "%s?", i ? " " : "");
    else if (a.sz == 4) {
      int32_t v;
      memcpy(&v, a.v, 4);
      snprintf(b, sizeof b, "%s%d", i ? " " : "", v);
    } else if (a.sz == 8) {
      uint64_t v;
      memcpy(&v, a.v, 8);
      snprintf(b, sizeof b, "%s0x%llx", i ? " " : "", (unsigned long long)v);
    } else {
      snprintf(b, sizeof b, "%s(%u bytes)", i ? " " : "", (unsigned)a.sz);
    }
    s += b;
  }
  return s;
}
inline void watch_print(const WatchEntry& e, const char* what, int lvl = zlog::INF) {
  zlog::log(lvl, "%s #%llu %s: %s ms, global %u x %u x %u, local %u x %u x %u, args %s\n", what, (unsigned long long)e.seq,
          e.name.c_str(), e.ms < 0 ? "not finished" : std::to_string((long long)std::llround(e.ms)).c_str(), e.gs[0], e.gs[1],
          e.gs[2], e.ls[0], e.ls[1], e.ls[2], watch_args(e.args).c_str());
}
// (called by clEnqueueNDRangeKernel once the launch is appended; keep: the caller asked for the event, else it goes
//  back to the pool)
inline void watch_wait(ZKernel* k, ze_event_handle_t ev, bool keep, const uint32_t gs[3], const uint32_t ls[3]) {
  // (this launch's own copy for its prints: the ring's slot is shared, another thread's launches can reuse it while
  //  this one waits; the time goes back into the slot only while it still holds this launch)
  WatchEntry e;
  e.name = k->name;
  for (int d = 0; d < 3; ++d) e.gs[d] = gs[d], e.ls[d] = ls[d];
  e.args = k->args;
  {
    std::lock_guard<std::mutex> g(watch_mu);
    e.seq = ++watch_seq;
    watch_ring[e.seq % 64] = e;
  }
  const auto t0 = std::chrono::steady_clock::now();
  bool warned = false;
  for (;;) {
    const ze_result_t r = zeEventHostSynchronize(ev, 50000000ull);  // (50 ms a piece)
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (r == ZE_RESULT_SUCCESS) {
      e.ms = ms;
      {
        std::lock_guard<std::mutex> g(watch_mu);
        if (watch_ring[e.seq % 64].seq == e.seq) watch_ring[e.seq % 64].ms = ms;
      }
      if (ms > (double)watch_ms) watch_print(e, "slow kernel");
      break;
    }
    if (r != ZE_RESULT_NOT_READY) {
      LOG_ERR("Level Zero error 0x%x%s waiting for kernel #%llu %s after %.0f ms; the last launches, oldest first:\n", r,
              ze_result_text(r), (unsigned long long)e.seq, k->name.c_str(), ms);
      std::lock_guard<std::mutex> g(watch_mu);
      for (uint64_t s = watch_seq > 63 ? watch_seq - 63 : 1; s <= watch_seq; ++s) watch_print(watch_ring[s % 64], "  launch", zlog::ERR);
      if (r != 0x70000001u && ze_fail_hook) ze_fail_hook();  // (a lost device: nothing more asked of the GPU)
      gpufail::ze_exit(r, "waiting for kernel " + k->name);
    }
    if (ms * 1e6 > (double)wait_limit_ns()) {  // (ARC_GPU_WAIT_S: a hang)
      std::lock_guard<std::mutex> g(watch_mu);
      for (uint64_t s = watch_seq > 63 ? watch_seq - 63 : 1; s <= watch_seq; ++s) watch_print(watch_ring[s % 64], "  launch", zlog::ERR);
      gpufail::gpu_fatal(gpufail::Hang, "kernel " + k->name + " did not finish within " +
                                            std::to_string(wait_limit_ns() / 1000000000ull) + " s (ARC_GPU_WAIT_S)");
    }
    if (!warned && ms > 1500) {
      warned = true;
      watch_print(e, "kernel still running after 1.5 s (a GPU timeout is near)");
      fflush(stderr);
    }
  }
  if (!keep) {
    zeEventHostReset(ev);
    D().ev_free.push_back(ev);
  }
}
// ARC_GRF's override of k refused: a launch asks `asked` work-items, more than its override's build takes. k runs its
// program's own build from now on (ZKernel::alt, which was given every argument too); said once a kernel name.
// With all=, that build is made here, the first time a launch of the program's kernels is refused, and given the
// arguments set so far (ZKernel::grf_args); not made where every launch fits, so it costs nothing there
inline void grf_refuse(ZKernel* k, uint32_t asked) {
  if (!k->alt && k->grf_own) {
    ZProg* own = k->grf_own;
    static std::mutex bmu;
    std::lock_guard<std::mutex> g(bmu);
    ZProg*& a = own->grf_alt[grf_of(own->own_opts) == 256 ? 1 : 0];
    if (!a) a = own->grf_rebuild(own->grf_rt, own);
    ze_kernel_desc_t kd{ZE_STYPE_KERNEL_DESC, nullptr, 0, k->name.c_str()};
    if (!a || zeKernelCreate(a->m, &kd, &k->alt) != ZE_RESULT_SUCCESS) {
      k->alt = nullptr;
      k->grf_own = nullptr;  // (nothing to fall back on: the launch goes on as it would have, said by its own check)
      LOG_WRN("inferzero: ARC_GRF: %s: its own build could not be made; the override stays\n", k->name.c_str());
      return;
    }
    if (own->indirect) zeKernelSetIndirectAccess(k->alt, 7);
    for (size_t i = 0; i < k->grf_args.size(); ++i) {
      const ZKernel::GrfArg& ga = k->grf_args[i];
      if (ga.set) zeKernelSetArgumentValue(k->alt, (uint32_t)i, ga.sz, ga.local ? nullptr : ga.v.data());
    }
    k->grf_args.clear();
    k->grf_args.shrink_to_fit();
    k->grf_own = nullptr;
    k->opts = own->own_opts;
  }
  std::swap(k->k, k->alt);
  k->gx = k->gy = k->gz = 0;
  const int ovr = k->grf_ovr;
  k->grf_ovr = -ovr;
  static std::mutex mu;
  static std::set<std::string> said;
  std::lock_guard<std::mutex> g(mu);
  if (!said.insert(k->name).second) return;
  if (k->spill_rb)  // (the rebuild on spill, ClRt::spill_rebuild: back to the 128 build, which spills)
    LOG_WRN("inferzero: kernel %s: a launch asks %u work-items, its 256-register rebuild (made because its 128 build "
            "spills with this driver) takes at most %u; back to the 128 build\n", k->name.c_str(), asked, k->grf_max);
  else
    LOG_WRN("inferzero: ARC_GRF: %s=%d refused: a launch asks %u work-items, its build at %d registers takes at most %u; "
            "the kernel keeps its own register file\n", k->name.c_str(), ovr, asked, ovr, k->grf_max);
}
}  // namespace zrt
// a buffer argument (a registered cl_mem) becomes its USM pointer; anything else is passed as given
inline cl_int clSetKernelArg(cl_kernel k, cl_uint i, size_t sz, const void* v) {
  zrt::LaunchTimer lt{zrt::setarg_ns};
  void* p = nullptr;
  if (sz == sizeof(void*) && v) {
    ZMem* m = *(ZMem* const*)v;
    if (m && zrt::D().mems.count(m)) {
      if (!m->absent.empty())  // (a matrix gemm_check's load left out: the case stops here, named, not on the GPU)
        throw std::runtime_error("kernel " + k->name + " reads " + m->absent + ", which this load did not upload (gemm_check's "
                                 "load without the model's matrices, EngineOptions::no_weights)");
      p = m->ptr;
      v = &p;
      if (zrt::guard_on()) {  // (the buffer that owns these bytes: a part's parent)
        ZMem* o = m;
        if (!m->owner)
          for (ZMem* q : zrt::D().mems)
            if (q->owner && q->ptr && m->ptr >= q->ptr && m->ptr < q->ptr + q->size) o = q;
        if (k->guard_args.size() <= i) k->guard_args.resize(i + 1);
        k->guard_args[i] = o;
      }
      if (zrt::dep_stats) {  // (before the cache below: a buffer and a part at its start have one address)
        if (k->dep_bytes.size() <= i) k->dep_bytes.resize(i + 1);
        k->dep_bytes[i] = m->size;
      }
    }
  }
  if (zrt::kit && i < 64) {  // (runz --kernel-kit: kept for its replays, before the cache below returns)
    if (k->kit_args.size() <= i) k->kit_args.resize(i + 1);
    ZKernel::KitArg& ka = k->kit_args[i];
    ka.sz = sz, ka.local = v == nullptr;
    if (v) ka.v.assign((const unsigned char*)v, (const unsigned char*)v + sz);
    else ka.v.clear();
  }
  // (ARC_ARG_CACHE=0: every argument set at every launch, as before. Not the cause of 2026-11-04's lost devices: the
  //  server lost it with the cache off too, at a GPU timeout (TDR, LiveKernelEvent 141))
  static const bool cache = !(getenv("ARC_ARG_CACHE") && atoi(getenv("ARC_ARG_CACHE")) == 0);
  ZKernel::Arg* a = nullptr;
  const uint32_t gen = zrt::mem_gen.load(std::memory_order_relaxed);  // (read before the set: a free meanwhile counts)
  // (the values are kept with the cache on, and with ARC_ZE_WATCH for its launch ring, where they are only recorded)
  // (local memory, v null: set each time)
  const bool keep = cache || zrt::watch_ms > 0 || zrt::group_check() || zrt::dep_stats;
  if (keep && v && sz <= sizeof(ZKernel::Arg::v) && i < 64) {
    if (k->args.size() <= i) k->args.resize(i + 1);
    a = &k->args[i];
    if (cache && a->set && a->sz == sz && a->gen == gen && memcmp(a->v, v, sz) == 0) return CL_SUCCESS;
  }
  if (zeKernelSetArgumentValue(k->k, i, sz, v) != ZE_RESULT_SUCCESS) {
    if (a) a->set = false;
    return -51;
  }
  if (k->alt) zeKernelSetArgumentValue(k->alt, i, sz, v);  // (ARC_GRF: the other build kept ready, zrt::grf_refuse)
  else if (k->grf_own) {  // (ARC_GRF=all=: kept for the own build, made only if a launch is refused)
    if (k->grf_args.size() <= i) k->grf_args.resize(i + 1);
    ZKernel::GrfArg& ga = k->grf_args[i];
    ga.set = true;
    ga.local = v == nullptr;
    ga.sz = sz;
    if (v) ga.v.assign((const unsigned char*)v, (const unsigned char*)v + sz);
    else ga.v.clear();
  }
  if (a) {
    a->sz = (uint8_t)sz;
    a->gen = gen;
    memcpy(a->v, v, sz);
    a->set = true;
  }
  return CL_SUCCESS;
}
namespace zrt {
inline thread_local uint32_t last_gs[3]{}, last_ls[3]{};
inline void print_last_launch() {
  if (!last_k) return;
  fprintf(stderr, "  the launch this thread was appending: %s, global %u x %u x %u, local %u x %u x %u\n   arguments: %s\n",
          last_k->name.c_str(), last_gs[0], last_gs[1], last_gs[2], last_ls[0], last_ls[1], last_ls[2],
          watch_args(last_k->args).c_str());
  for (size_t i = 0; i < last_k->args.size(); ++i) {
    const ZKernel::Arg& a = last_k->args[i];
    if (!a.set || a.sz != 8) continue;
    uint64_t v;
    memcpy(&v, a.v, 8);
    if (!v) continue;
    bool in = false;
    for (const ZMem* m : D().mems)
      if (v >= (uint64_t)m->ptr && v < (uint64_t)m->ptr + m->size) { in = true; break; }
    if (!in) fprintf(stderr, "   argument %zu (0x%llx) lies in no live buffer of this GPU\n", i, (unsigned long long)v);
    if (a.gen != mem_gen.load(std::memory_order_relaxed))
      fprintf(stderr, "   argument %zu was set before a later free (set again at the next launch)\n", i);
  }
  fflush(stderr);
}
}  // namespace zrt
// Whether a built kernel takes a work-group of x work-items (one dimension): the driver's own answer, as the launch
// would get it (zeKernelSetGroupSize; kept as the kernel's group size when it is taken). limit: the most the driver
// reports for it (its sub-groups at most times their size; 0 if not reported). For a plan's hand-set values, before
// the first launch: the 27B's attn_q8 with ARC_ATTN_PLAN=tpw=32 (1,024 work-items, the 256-register file) was refused
// at the launch, and runz ended (exit 5; 2026-12-05)
inline bool kernel_group_fits(cl_kernel k, uint32_t x, uint32_t* limit = nullptr) {
  if (limit) *limit = 0;
  if (k->gx == x && k->gy == 1 && k->gz == 1) return true;
  if (k->grf_ovr > 0 && (k->alt || k->grf_own) && k->grf_max && x > k->grf_max) zrt::grf_refuse(k, x);  // (ARC_GRF)
  if (zeKernelSetGroupSize(k->k, x, 1, 1) == ZE_RESULT_SUCCESS) {
    k->gx = x, k->gy = 1, k->gz = 1;
    return true;
  }
  if (limit) {  // (the reported limit, for the message only)
    ze_kernel_properties_t kp{};
    kp.stype = ZE_STYPE_KERNEL_PROPERTIES;
    if (zeKernelGetProperties(k->k, &kp) == ZE_RESULT_SUCCESS)
      *limit = kp.maxNumSubgroups * (kp.requiredSubgroupSize ? kp.requiredSubgroupSize : kp.maxSubgroupSize);
  }
  return false;
}
inline cl_int clEnqueueNDRangeKernel(cl_command_queue, cl_kernel k, cl_uint dim, const size_t*, const size_t* g,
                                     const size_t* l, cl_uint, const cl_event*, cl_event* ev) {
  zrt::gpu_writes.fetch_add(1, std::memory_order_relaxed);  // (a GPU buffer may change: the host CPU path's input copy is stale, engine_hostcpu.h)
  zrt::LaunchTimer lt{zrt::launch_ns};
  if (zrt::launch_stats) ++zrt::launch_n;
  if (ev) *ev = nullptr;
  uint32_t ls[3] = {1, 1, 1}, gs[3] = {1, 1, 1};
  for (cl_uint d = 0; d < dim; ++d) {
    if (g[d] == 0) return CL_SUCCESS;  // (nothing to run: no launch, rather than a zero-size one the driver may refuse)
    if (g[d] > UINT32_MAX) {           // (a size past 32 bits would run a truncated grid)
      zlog::eprintf("inferzero: %s: global size %zu past 32 bits (refused)\n", k->name.c_str(), g[d]);
      return -63;  // (CL_INVALID_GLOBAL_WORK_SIZE)
    }
    gs[d] = (uint32_t)g[d];
  }
  if (l) {
    for (cl_uint d = 0; d < dim; ++d) ls[d] = (uint32_t)l[d];
  } else {
    ZE_CHECK(zeKernelSuggestGroupSize(k->k, gs[0], gs[1], gs[2], &ls[0], &ls[1], &ls[2]));
    // (Level Zero runs whole work-groups only: a group size that does not divide the global size would start
    //  work-items past it, and most kernels have no bounds checks of their own; take the largest divisor not above
    //  the suggestion)
    for (int d = 0; d < 3; ++d)
      while (ls[d] > 1 && gs[d] % ls[d]) --ls[d];
  }
  if (k->grf_ovr > 0 && (k->alt || k->grf_own) && k->grf_max && ls[0] * ls[1] * ls[2] > k->grf_max)  // (ARC_GRF: a group too big for it)
    zrt::grf_refuse(k, ls[0] * ls[1] * ls[2]);
  if (ls[0] != k->gx || ls[1] != k->gy || ls[2] != k->gz) {
    ZE_CHECK(zeKernelSetGroupSize(k->k, ls[0], ls[1], ls[2]));
    k->gx = ls[0], k->gy = ls[1], k->gz = ls[2];
  }
  ze_group_count_t gc{(gs[0] + ls[0] - 1) / ls[0], (gs[1] + ls[1] - 1) / ls[1], (gs[2] + ls[2] - 1) / ls[2]};
  if (gs[0] % ls[0] || gs[1] % ls[1] || gs[2] % ls[2]) {
    // OpenCL would run a smaller last work-group; here the last group runs whole and its extra work-items would
    // read and write past the data. A launch like that is a bug in the caller (round the global size and give the
    // kernel a bounds check), so it fails loudly instead of corrupting memory.
    zlog::eprintf("inferzero: %s: global size %u x %u x %u is not a multiple of the work-group %u x %u x %u\n",
            k->name.c_str(), gs[0], gs[1], gs[2], ls[0], ls[1], ls[2]);
    return -54;  // (CL_INVALID_WORK_GROUP_SIZE)
  }
  if (zrt::launch_dry.load(std::memory_order_relaxed)) return CL_SUCCESS;  // (runz --spill-dry: made, not run)
  if (zrt::launch_stats) zrt::D().ls_k.fetch_add(1, std::memory_order_relaxed);  // (a segment has a kernel: the next cut ends it)
  zrt::last_k = k;
  if (zrt::dep_stats) zrt::dep_launch(k);
  gpufail::last_kernel.store(k->name.c_str(), std::memory_order_relaxed);  // (the failsafe's messages)
  {  // (the hang marker's queued= lines: Dev::qk)
    zrt::Dev& qd = zrt::D();
    gpufail::queued_note(qd.qk[qd.qk_n.fetch_add(1, std::memory_order_relaxed) % gpufail::kQueued], k->name);
  }
  for (int d = 0; d < 3; ++d) zrt::last_gs[d] = gs[d], zrt::last_ls[d] = ls[d];
  if (zrt::grp_chk && zrt::grouping()) zrt::group_launch(k);  // (ARC_ZE_GROUP_CHECK)
  ze_event_handle_t sig = ev || zrt::watch_ms > 0 ? zrt::ev_get() : nullptr;
  if (ev) *ev = (cl_event)sig;
  // (ARC_BATCH: recorded, see zrt::batch_max; a kernel with an event, ARC_ZE_SYNC_EACH or ARC_FAKE_OOM: as before)
  // (the switches once; whether this GPU batches, per GPU: tiered placement P0)
  static const bool batch_ok = !(getenv("ARC_ZE_SYNC_EACH") && atoi(getenv("ARC_ZE_SYNC_EACH")) != 0) && !getenv("ARC_FAKE_OOM");
  if (batch_ok && !sig && zrt::batching(zrt::D())) {
    zrt::Dev& d = zrt::D();
    const bool u = zrt::unordered(d);
    const bool par = u && zrt::grouping() && !zrt::grp_first;
    if (u && d.rec && d.rec_n >= d.rec_cap && !par) zrt::flush(d);
    ze_command_list_handle_t rl = zrt::rec_list(d);
    bool ok = true;
    if (u && d.rec_n > 0 && !par)
      ok = zeCommandListAppendBarrier(rl, nullptr, 0, nullptr) == ZE_RESULT_SUCCESS;
    if (ok && zeCommandListAppendLaunchKernel(rl, k->k, &gc, nullptr, 0, nullptr) == ZE_RESULT_SUCCESS) {
      if (u && zrt::grouping()) zrt::grp_first = false;
      ++d.rec_n;
      // (never split a LaunchGroup mid-group at rec_cap: the largest group is 4 launches (q/k/v + QSA indexer,
      //  T <= 8), so a list grows past rec_cap by at most 3; regular lists have no fixed cap and flush after the group)
      if (!u && d.rec_n >= d.rec_cap) zrt::flush(d);
      else if (u && d.rec_n >= d.rec_cap && !zrt::grouping()) zrt::flush(d);
      return CL_SUCCESS;
    }
    // (a recording that failed: what the list holds goes now, and this kernel through the immediate list below)
  }
  const auto launch = [&] {
    const gpufail::DriverCall in;  // (a recorded launch, above, is the host's work only: its list is watched in flush)
    gpufail::stuck_test();
    return zeCommandListAppendLaunchKernel(zrt::imm_k(zrt::D()), k->k, &gc, sig, 0, nullptr);
  };
  ze_result_t r = launch();
  zrt::idle_to_work();  // (ARC_LAUNCH_STATS: the first kernel after a wait)
  static const long fake_oom = getenv("ARC_FAKE_OOM") ? atol(getenv("ARC_FAKE_OOM")) : 0;  // (test: launch N "fails")
  static std::atomic<long> launches{0};  // (several threads launch: a split shard's main list and its sum thread)
  const long nth = fake_oom ? ++launches : 0;
  if (fake_oom && nth % fake_oom == 0 && r == ZE_RESULT_SUCCESS) {
    zrt::sync();  // (the kernel was appended: let it finish, then report the failure as if it had not been)
    zlog::eprintf("(test: launch %ld of %s reported as out of device memory)\n", nth, k->name.c_str());
    if (zrt::oom_hook && zrt::oom_hook()) return CL_SUCCESS;
  }
  for (int i = 0; r == (ze_result_t)0x70000003 && i < 8 && zrt::oom_hook && zrt::oom_hook(); ++i)  // (out of device memory)
    r = launch();
  if (r != ZE_RESULT_SUCCESS) {
    LOG_ERR("Level Zero error 0x%x%s launching %s (global %u x %u x %u, local %u x %u x %u)\n", r, ze_result_text(r), k->name.c_str(),
            gs[0], gs[1], gs[2], ls[0], ls[1], ls[2]);
    if (r != 0x70000001u && ze_fail_hook) ze_fail_hook();
    gpufail::ze_exit(r, "launching " + k->name);
  }
  if (zrt::watch_ms > 0) {  // (ARC_ZE_WATCH: this launch waited for alone, timed, kept in the ring; see zrt::watch_wait)
    zrt::watch_wait(k, sig, ev != nullptr, gs, ls);
    return CL_SUCCESS;
  }
  static const bool sync_each = (getenv("ARC_ZE_SYNC_EACH") && atoi(getenv("ARC_ZE_SYNC_EACH")) != 0);  // (debug: which kernel loses the device)
  if (zrt::guard_on()) {
    zrt::sync();
    zrt::guard_check(k);
  }
  if (sync_each) {
    const uint64_t lim = zrt::wait_limit_ns();
    const ze_result_t s = zeCommandListHostSynchronize(zrt::D().cl, lim);
    if (s == ZE_RESULT_NOT_READY && lim != UINT64_MAX)
      gpufail::gpu_fatal(gpufail::Hang, "kernel " + k->name + " did not finish within " + std::to_string(lim / 1000000000ull) +
                                            " s (ARC_GPU_WAIT_S)");
    if (s != ZE_RESULT_SUCCESS) {
      LOG_ERR("Level Zero error 0x%x%s running %s (global %u x %u x %u, local %u x %u x %u)\n", s, ze_result_text(s), k->name.c_str(),
              gs[0], gs[1], gs[2], ls[0], ls[1], ls[2]);
      if (s != 0x70000001u && ze_fail_hook) ze_fail_hook();
      gpufail::ze_exit(s, "running " + k->name);
    }
  }
  return CL_SUCCESS;
}
inline cl_int clGetDeviceInfo(cl_device_id, cl_device_info p, size_t sz, void* v, size_t* ret) {
  if (p == CL_DEVICE_GLOBAL_MEM_SIZE && sz >= 8) { *(cl_ulong*)v = zrt::D().global_mem; if (ret) *ret = 8; return CL_SUCCESS; }
  return -30;
}
inline cl_int clWaitForEvents(cl_uint, const cl_event*) { const zrt::WhyDefault why("finish"); zrt::sync(); return CL_SUCCESS; }
inline cl_int clGetEventProfilingInfo(cl_event, cl_profiling_info, size_t sz, void* v, size_t*) {
  if (v && sz >= 8) *(cl_ulong*)v = 0;
  return CL_SUCCESS;
}
inline cl_int clReleaseEvent(cl_event e) {  // (only kernel events are real: back to the free list)
  if (e) { ZE_CHECK(zeEventHostReset((ze_event_handle_t)e)); zrt::D().ev_free.push_back((ze_event_handle_t)e); }
  return CL_SUCCESS;
}
inline cl_int clReleaseKernel(cl_kernel k) {
  if (!k) return CL_SUCCESS;
  if (zrt::last_k == k) zrt::last_k = nullptr;  // (the crash log must not read a kernel that is gone)
  {
    const char* nm = k->name.c_str();
    gpufail::last_kernel.compare_exchange_strong(nm, nullptr);  // (nor the failsafe's message)
  }
  zeKernelDestroy(k->k);
  if (k->alt) zeKernelDestroy(k->alt);
  delete k;
  return CL_SUCCESS;
}
inline cl_int clReleaseProgram(cl_program p) {
  if (p) {
    for (ZProg* a : p->grf_alt) clReleaseProgram(a);  // (ARC_GRF's builds of it)
    clReleaseProgram(p->narrow);
    zeModuleDestroy(p->m);
    delete p;
  }
  return CL_SUCCESS;
}
inline cl_int clReleaseCommandQueue(cl_command_queue) { return CL_SUCCESS; }
inline cl_int clReleaseContext(cl_context) { return CL_SUCCESS; }

struct ClRt {
  std::string device_id;
  std::filesystem::path cache_dir;
  bool sg8 = true;  // (sub-groups of 8 lanes: Xe-LPG yes; Xe2 / Xe3 (Lunar Lake, Battlemage, Panther Lake) only 16 / 32)
  bool soft_fail = false;  // (a failed compile, module or kernel creation throws instead of ending the process: XMX check)
  // (the rebuild on spill: each distinct source of a 128-register program, kept once, zrt::spill_rebuild_on)
  std::mutex src_mu;
  std::unordered_map<uint64_t, std::shared_ptr<const std::string>> src_kept;
  std::shared_ptr<const std::string> src_keep(const std::string& src) {
    std::lock_guard<std::mutex> g(src_mu);
    std::shared_ptr<const std::string>& s = src_kept[fnv1a(src)];
    if (!s || *s != src) {
      if (s) return std::make_shared<const std::string>(src);  // (a hash collision: its own copy)
      s = std::make_shared<const std::string>(src);
    }
    return s;
  }
  bool xmx = false;  // (the driver offers DPAS: Xe2 / Xe3, Arrow Lake H; the engine still checks it, Engine::xmx_check)
  bool block2d = false;  // (cl_intel_subgroup_2d_block_io: 2D block loads, Xe2 / Xe3; zero/xe2/engine_xe2.h ARC_GEMM_2D)
  bool i64max = false;  // (cl_khr_int64_base_atomics and _extended_atomics: the output head's own argmax, engine_compact.h)
  // the old-driver warning in words, empty when none (serverz's /props "driver_warning": the web UI's banner, the
  // launchers' line); copy it under its lock
  static std::string& driver_warning() { static std::string s; return s; }
  static std::mutex& driver_warning_mu() { static std::mutex m; return m; }
  static std::string driver_warning_text() {
    std::lock_guard<std::mutex> g(driver_warning_mu());
    return driver_warning();
  }
  static uint64_t fnv1a(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
  }
  // (non-null placeholders: the engine passes them back to the calls above)
  cl_platform_id platform = (cl_platform_id)1;
  cl_device_id device = (cl_device_id)1;
  cl_context ctx = (cl_context)1;
  cl_command_queue queue = (cl_command_queue)1;
  // (the compiler's device and context of this engine's GPU, set in init: GPU 0's unless a layer split's stage runs on
  //  a GPU of another kind, zrt::rcl::device_for)
  void* cldev = nullptr;
  void* clctx = nullptr;

  bool init(bool = true) {
    // (Level Zero first, since 2026-11-14: its GPU 0 decides which OpenCL device compiles the kernels, rcl::load)
    if (!zrt::ctx && !ze_start()) return false;
    ze_device_properties_t p0{};
    p0.stype = ZE_STYPE_DEVICE_PROPERTIES;
    const bool have0 = zeDeviceGetProperties(zrt::dev0.dev, &p0) == ZE_RESULT_SUCCESS;
    if (!zrt::rcl::load(have0 ? p0.name : nullptr, have0 ? p0.deviceId : 0)) { LOG_ERR("cannot load OpenCL.dll (needed to compile kernels): is the Intel graphics driver installed?\n"); return false; }
    // (this engine's GPU, zrt::D(): GPU 0's compiler, or, on another GPU of a layer split over unlike cards, that
    //  GPU's own (P0, 2026-11-22), so its capabilities are read and its kernels built for it. One GPU, or GPUs of one
    //  kind: GPU 0's, as before)
    cldev = zrt::rcl::device, clctx = zrt::rcl::context;
    if (zrt::D().dev != zrt::dev0.dev) {
      ze_device_properties_t pd{};
      pd.stype = ZE_STYPE_DEVICE_PROPERTIES;
      if (zeDeviceGetProperties(zrt::D().dev, &pd) == ZE_RESULT_SUCCESS && (!have0 || pd.deviceId != p0.deviceId) &&
          !zrt::rcl::device_for(pd.name, pd.deviceId, cldev, clctx))
        LOG_WRN("inferzero: no OpenCL device for GPU %d (%s): its kernels are built for GPU 0's kind\n", zrt::D().index, pd.name);
    }
    char name[256] = {}, drv[256] = {};
    zrt::rcl::getDeviceInfo(cldev, 0x102B, sizeof(name) - 1, name, nullptr);  // CL_DEVICE_NAME
    zrt::rcl::getDeviceInfo(cldev, 0x102D, sizeof(drv) - 1, drv, nullptr);   // CL_DRIVER_VERSION
    device_id = std::string(name) + "|" + drv;  // (the same key as the OpenCL engine's kernel cache)
#ifdef _WIN32
    {  // (2026-11-20: a Windows Update put a February 2024 Intel driver, 31.0.101.5328, in place of 32.0.101.9150 on
       //  the laptop; on it Flash Next's logits were wrong (KL 1.5-5 against f32, 0.0022 on 32.0.101.9175) and a run
       //  ended in a device lost. Said once: the 32.0.101 drivers are the ones measured)
      // (the oldest driver measured right: docs/install.md's 32.0.101.9033)
      static std::atomic<bool> said_drv{false};
      unsigned v[4] = {0, 0, 0, 0};
      // (ARC_TEST_DRIVER=x.y.z.w: checked as if the driver were that one, a test of this warning)
      const char* dv = getenv("ARC_TEST_DRIVER") ? getenv("ARC_TEST_DRIVER") : drv;
      const bool parsed = sscanf(dv, "%u.%u.%u.%u", &v[0], &v[1], &v[2], &v[3]) == 4;
      // (the oldest measured right on any card: manoreken2's B60s on 32.0.101.8976 (issue #3), a1ex4's 140V on 8991 (#60);
      //  docs/install.md's 9033 was the iGPUs' minimum and warned those. Self audit 2026-11-20, F1)
      const unsigned ok[4] = {32, 0, 101, 8976};
      bool older = false;
      for (int i = 0; parsed && i < 4; ++i)
        if (v[i] != ok[i]) { older = v[i] < ok[i]; break; }
      if (older && !said_drv.exchange(true)) {
        LOG_WRN("inferzero: the Intel graphics driver is %s, older than 32.0.101.8976, the oldest measured right: "
                "answers may be wrong (Windows Update can install an old driver over a newer one). Install Intel's "
                "current Arc / Core Ultra graphics driver\n", dv);
        // (W2, 2026-11-20: also for the web UI and the launchers, through serverz's /props "driver_warning")
        std::lock_guard<std::mutex> g(driver_warning_mu());
        driver_warning() = std::string("The Intel graphics driver is ") + dv +
                           ", older than 32.0.101.8976, the oldest measured right: answers may be wrong. Windows Update "
                           "can install an old driver over a newer one. Install Intel's current Arc / Core Ultra "
                           "graphics driver.";
      }
    }
#endif
    {  // CL_DEVICE_SUB_GROUP_SIZES_INTEL; ARC_NO_SG8=1 takes the 16-lane kernels anyway (tests)
      size_t sz[8] = {}, ret = 0;
      if (zrt::rcl::getDeviceInfo(cldev, 0x4108, sizeof sz, sz, &ret) == 0 && ret >= sizeof(size_t)) {
        sg8 = false;
        for (size_t i = 0; i < ret / sizeof(size_t) && i < 8; ++i) sg8 = sg8 || sz[i] == 8;
      }
      if (getenv("ARC_NO_SG8") && atoi(getenv("ARC_NO_SG8")) != 0) sg8 = false;
      // (once per process, naming the GPU: the query is the OpenCL device's, GPU 0's, at every runtime start, so a
      //  split model printed the same line once per GPU and once more (Reddit 2026-11-12); a split model's GPUs are all
      //  of GPU 0's kind, engine_tp.h refuses others)
      static std::atomic<bool> said{false};
      if (!sg8 && !said.exchange(true))
        zlog::eprintf("inferzero: GPU 0 (%s): no 8-lane sub-groups, so the 16-lane kernels\n", name);
      // (Alchemist: kernels in recorded lists by default, zrt::batch_max; GPU 0's from the same rule as the others',
      //  batch_default_for, on Windows and Linux. Until 2026-11-21 (release .21.06) this line was Windows-only, so
      //  .21.05's Linux default reached only a split model's other GPUs: one A750 stayed unbatched, hakangit, #72)
      // (only from GPU 0's own engine: a layer split's stage on another kind reads its own sg8 here)
      if (zrt::dev0.batch_def < 0 && zrt::D().dev == zrt::dev0.dev) {
        zrt::dev0.batch_def = have0 ? zrt::batch_default_kind(p0.deviceId, (p0.flags & 1u) != 0, sg8) : 0;
        zrt::sync_cl_order(zrt::dev0);
      }
    }
    {  // CL_DEVICE_EXTENSIONS: DPAS from OpenCL C (Engine::xmx_check decides whether it is used); ARC_NO_XMX=1: off
      std::string ext(16384, '\0');
      size_t ret = 0;
      if (zrt::rcl::getDeviceInfo(cldev, 0x1030, ext.size() - 1, ext.data(), &ret) == 0) {
        xmx = ext.find("cl_intel_subgroup_matrix_multiply_accumulate") != std::string::npos;
        block2d = ext.find("cl_intel_subgroup_2d_block_io") != std::string::npos;
        i64max = ext.find("cl_khr_int64_base_atomics") != std::string::npos &&
                 ext.find("cl_khr_int64_extended_atomics") != std::string::npos;
      }
      if (zrt::plan_as.on)  // (the plan calculator's GPU kind, zrt::PlanAs: its sub-groups and extensions)
        sg8 = zrt::plan_as.sg8, xmx = zrt::plan_as.xmx, block2d = zrt::plan_as.block2d;
      if (getenv("ARC_NO_XMX") && atoi(getenv("ARC_NO_XMX")) != 0) xmx = false;
    }
    if (!getenv("ARC_NO_KCACHE")) {  // (a folder per driver, swept once per process: src/kcache.h)
      cache_dir = kcache_dir(app_dir() / "kernels", drv);
      kcache_sweep(app_dir() / "kernels", cache_dir);
    }
    return true;
  }
  // The Level Zero runtime, once per process (init, before the OpenCL compiler is chosen): a second engine (the
  // server switching models, after the first one freed its memory) keeps it: the context, its command lists and
  // events, the staging buffer (all of zrt:: belongs to that context)
  // ARC_GPU_ORDER=a,b,...: the driver's GPUs taken in this order (their numbers in the driver's own list, from 0),
  // e.g. 1,2,0 on three cards whose first sits in a PCIe x4 slot. GPU 0 takes the largest shares of a split model,
  // the shared expert and the head, and the server's threads work on it: the best-linked card should be GPU 0 and
  // the slow one last. GPUs not named follow in the driver's order. One number picks a one-GPU run's card. Not set: the
  // order from the measured host links on alike discrete cards (link_order), else the driver's.
  static std::vector<int>& gpu_order() {
    static std::vector<int> ord = [] {
      std::vector<int> o;
      if (const char* e = getenv("ARC_GPU_ORDER")) {
        std::stringstream ss(e);
        std::string part;
        while (std::getline(ss, part, ','))
          if (!part.empty()) o.push_back(atoi(part.c_str()));
      }
      return o;
    }();
    return ord;
  }
  // The GPUs the program will split a model over (--gpus N; 1: one GPU), set by runz and the server from their
  // arguments before the first engine starts, for link_order
  static int& split_gpus() {
    static int n = 1;
    return n;
  }
  // Whether this run wants Level Zero Sysman (ZES_ENABLE_SYSMAN): only a layer split's auto VRAM shares read it (the
  // cross-process free VRAM through zesMemoryGetState, issue #163), so runz and the server ask for it there alone;
  // a user's own ZES_ENABLE_SYSMAN is never touched
  static bool& use_sysman() {
    static bool on = false;
    return on;
  }
  // the env var before the process's first zeInit (Sysman cannot be turned on after it): ze_start's, or the server's
  // earlier NPU zeInit(0)
  static void enable_sysman() {
    if (use_sysman() && !getenv("ZES_ENABLE_SYSMAN")) plat::set_env("ZES_ENABLE_SYSMAN", "1");
  }
  // The GPU order where the user chose none, from the GPUs' host links (issue #113, #162; the ranking and its cache:
  // src/gpu_order.h). The user's choice of cards comes first: with ARC_GPU_ORDER set nothing is timed, and
  // ZE_AFFINITY_MASK's cards are the only ones seen. A split's first n GPUs are ordered, never others chosen; a one-GPU
  // run takes the best-linked of all. A link within 15 % of the best is a tie in the driver's order. Only for alike
  // discrete cards (one device ID, none integrated): on unlike cards GPU 0's kind decides the kernels, so the driver's
  // order stays. Kept in gpu_order.txt in the data folder, keyed by the driver's version and the GPUs' PCI addresses
  // and device IDs: a later start reads it, a new driver or other GPUs time again. Each GPU's copies to and from host
  // memory are timed alone (16 MiB, the best of 3), in a context of their own made and freed here, before GPU 0 is
  // chosen (the engine's "links:" line comes after the model is loaded). Any failure: the driver's order
  static void link_order(ze_driver_handle_t drv, const std::vector<ze_device_handle_t>& all) {
    const size_t n = split_gpus() > 1 ? std::min(all.size(), (size_t)split_gpus()) : all.size();
    if (n < 2 || !gpu_order().empty() || !gpufail::pending_probe.empty()) return;
    std::vector<gpuorder::Gpu> g(n);
    uint32_t id0 = 0;
    for (size_t k = 0; k < n; ++k) {
      ze_device_properties_t p{};
      p.stype = ZE_STYPE_DEVICE_PROPERTIES;
      if (zeDeviceGetProperties(all[k], &p) != ZE_RESULT_SUCCESS || p.type != 1 || (p.flags & 1u)) return;
      if (k == 0) id0 = p.deviceId;
      else if (p.deviceId != id0) return;  // (unlike cards: the driver's order)
      char a[24], id[48];
      ze_pci_address(all[k], a, sizeof a);
      if (!a[0]) return;  // (no PCI address: nothing to key the cache on)
      snprintf(id, sizeof id, "%s/%04x", a, p.deviceId);
      g[k].id = id;
    }
    char ver[32] = "?";
    if (zeDriverGetProperties) {
      ze_driver_properties_t dp{};
      dp.stype = ZE_STYPE_DRIVER_PROPERTIES;
      if (zeDriverGetProperties(drv, &dp) == ZE_RESULT_SUCCESS) snprintf(ver, sizeof ver, "%u", dp.driverVersion);
    }
    const std::filesystem::path file = app_dir() / "gpu_order.txt";
    const std::string key = gpuorder::key(ver, g);
    std::vector<int> o;
    if (gpuorder::load(file, key, n, o)) {
      const std::string file_text = plat::path_utf8(file);
      zlog::eprintf("inferzero: GPU order %s, from the host links timed before (%s)\n", gpuorder::join(o).c_str(),
                    file_text.c_str());
    } else {
      if (!time_host_links(drv, all, g)) { LOG_WRN("inferzero: the GPUs' host links could not be timed: the driver's order\n"); return; }
      o = gpuorder::rank(g);
      std::string note;
      char b[96];
      for (size_t k = 0; k < n; ++k) {
        snprintf(b, sizeof b, "%sGPU %zu %s: host -> %.1f, -> host %.1f GB/s", k ? "; " : "", k, g[k].id.c_str(), g[k].h2d, g[k].d2h);
        note += b;
      }
      zlog::eprintf("inferzero: GPU order %s, from the host links (%s)\n", gpuorder::join(o).c_str(), note.c_str());
      if (!gpuorder::save(file, key, o, note))
        LOG_WRN("inferzero: cannot write %s: the links are timed again next start\n", plat::path_utf8(file).c_str());
    }
    bool same = true;  // (the driver's own order: nothing to change)
    for (size_t k = 0; k < o.size(); ++k) same = same && o[k] == (int)k;
    if (same) return;
    gpu_order() = o;
    if (split_gpus() <= 1)
      zlog::eprintf("inferzero: one GPU: the driver's GPU %d (%s), the best-linked of %zu alike cards. ARC_GPU_ORDER=N "
                    "picks another (0: the driver's first); cards timed while busy: delete gpu_order.txt\n",
                    o[0], g[(size_t)o[0]].id.c_str(), n);
  }
  // each of g's GPUs (all[0..g.size()-1]) timed alone: 16 MiB to it and back from host memory, the best of 3 each way
  static bool time_host_links(ze_driver_handle_t drv, const std::vector<ze_device_handle_t>& all, std::vector<gpuorder::Gpu>& g) {
    const size_t bytes = (size_t)16 << 20;
    ze_context_handle_t c = nullptr;
    ze_context_desc_t cd{ZE_STYPE_CONTEXT_DESC, nullptr, 0};
    if (zeContextCreate(drv, &cd, &c) != ZE_RESULT_SUCCESS) return false;
    void* hm = nullptr;
    ze_host_mem_alloc_desc_t hd{ZE_STYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
    bool ok = zeMemAllocHost(c, &hd, bytes, 64, &hm) == ZE_RESULT_SUCCESS;
    if (ok) memset(hm, 0, bytes);
    for (size_t k = 0; k < g.size() && ok; ++k) {
      // (one GPU at a time: allocations on several at once ended in the driver's abort on 3 and 4 B60s, issue #4)
      ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, 0, 0, 2 /* in order */, 2 /* asynchronous */, 0};
      ze_command_list_handle_t l = nullptr;
      void* dm = nullptr;
      ze_device_mem_alloc_desc_t dd{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
      ok = zeCommandListCreateImmediate(c, all[k], &qd, &l) == ZE_RESULT_SUCCESS &&
           zeMemAllocDevice(c, &dd, bytes, 64, all[k], &dm) == ZE_RESULT_SUCCESS;
      auto timed = [&](void* dst, const void* src) {  // (GB/s, the best of 3 after one untimed; 0: failed)
        double best = 0;
        for (int r = 0; r < 4 && ok; ++r) {
          const auto t0 = std::chrono::steady_clock::now();
          ok = zeCommandListAppendMemoryCopy(l, dst, src, bytes, nullptr, 0, nullptr) == ZE_RESULT_SUCCESS &&
               zeCommandListHostSynchronize(l, 10ull * 1000000000ull) == ZE_RESULT_SUCCESS;
          const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          if (ok && r > 0 && s > 0) best = std::max(best, bytes / s / 1e9);
        }
        return best;
      };
      if (ok) g[k].h2d = timed(dm, hm);
      if (ok) g[k].d2h = timed(hm, dm);
      ok = ok && g[k].h2d > 0 && g[k].d2h > 0;
      if (dm) zeMemFree(c, dm);
      if (l) zeCommandListDestroy(l);
    }
    if (hm) zeMemFree(c, hm);
    zeContextDestroy(c);
    return ok;
  }
  static bool ze_start() {
    if (zrt::ctx) return true;
    gpufail::check_marker();  // (a GPU hang since this computer started: no GPU work, code 3; src/gpu_fail.h)
    // (a marker left to the probe, #114: every GPU call from here to the probe's end is watched, the runtime's start
    //  on the card that hung included: a call that blocks there ends the process with code 3, as the marker would have)
    if (!gpufail::pending_probe.empty()) probe_watchdog(true);
    if (!ze_load()) { zlog::eprintf("cannot load ze_loader.dll (Level Zero)\n"); return false; }
    enable_sysman();  // (Sysman on before zeInit, only where it is wanted: enable_sysman)
    ZE_CHECK(zeInit(1));
    // the first driver whose device is a GPU (zeInit(1) lists GPU drivers only; after a zeInit(0) of the NPU
    // experiment, ARC_NPU=1, the NPU's driver is listed too and could come first)
    uint32_t nd = 0;
    ZE_CHECK(zeDriverGet(&nd, nullptr));
    std::vector<ze_driver_handle_t> drvs(nd);
    ZE_CHECK(zeDriverGet(&nd, drvs.data()));
    ze_driver_handle_t drvh = nullptr;
    for (ze_driver_handle_t d : drvs) {
      uint32_t n = 0;
      if (zeDeviceGet(d, &n, nullptr) != 0 || !n) continue;
      std::vector<ze_device_handle_t> all_x(n);
      if (zeDeviceGet(d, &n, all_x.data()) != 0 || !n) continue;
      // (ARC_GPU_ORDER not set: alike cards ordered by their host links, issue #113)
      link_order(d, all_x);
      // (the driver's first GPU, or ARC_GPU_ORDER's / the links' first)
      const std::vector<int>& ord = gpu_order();
      ze_device_handle_t x = !ord.empty() && ord[0] >= 0 && ord[0] < (int)n ? all_x[(size_t)ord[0]] : all_x[0];
      ze_device_properties_t p{};
      p.stype = ZE_STYPE_DEVICE_PROPERTIES;
      if (zeDeviceGetProperties(x, &p) == 0 && p.type == 1) {
        drvh = d;
        zrt::dev0.dev = x;
        snprintf(gpufail::gpu_name, sizeof gpufail::gpu_name, "%s", p.name);  // (for the hang marker)
        break;
      }
    }
    if (!drvh) { LOG_ERR("no Level Zero GPU driver: is the Intel graphics driver installed (Arc or Core Ultra graphics)?\n"); return false; }
    uint32_t nm = 1;
    ze_device_memory_properties_t mp{};
    mp.stype = ZE_STYPE_DEVICE_MEMORY_PROPERTIES;
    ZE_CHECK(zeDeviceGetMemoryProperties(zrt::dev0.dev, &nm, &mp));
    zrt::dev0.global_mem = mp.totalSize;
    ze_context_desc_t cd{ZE_STYPE_CONTEXT_DESC, nullptr, 0};
    ZE_CHECK(zeContextCreate(drvh, &cd, &zrt::ctx));  // (every GPU of the driver: host memory they all reach)
    zrt::driver = drvh;
    ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, 0, 0, 2 /* in order */, 2 /* asynchronous */, 0};
    ZE_CHECK(zeCommandListCreateImmediate(zrt::ctx, zrt::dev0.dev, &qd, &zrt::dev0.cl));
    // (its lists' order by its kind; sync_cl_order makes cl so at the first engine)
    zrt::unord_for(zrt::dev0, zrt::kind_for(zrt::dev0.dev));
    ze_fail_hook = [] { zrt::print_memory(zlog::ERR); };  // (after a fatal error: E lines, kept at -lv 0)
    ze_pci_address(zrt::dev0.dev, zrt::dev0.pci, sizeof zrt::dev0.pci);
    (void)zrt::integrated();  // (GPU 0's kind read now: the marker's integrated= then needs no GPU call)
    gpufail::launch_detail = &marker_detail;
    // (a marker check_marker left to a probe, #114: tested on its card now, before any other GPU work)
    if (!gpufail::pending_probe.empty()) {
      const char* why = "did not run correctly";
      const bool ok = hang_probe(gpufail::pending_probe["pci"], why);
      gpufail::probe_done(ok, why);  // (false: the start refused, the process ends here)
      probe_watchdog(false);
    }
    return true;
  }
  // The probe's watchdog (#114): on (true) at the start of ze_start when a marker is left to the probe, off (false)
  // once the probe cleared it. Still on after 30 s: the process ends with code 3 and the marker stays (a Level Zero
  // call on the card that hung blocked: its start, or the probe's fill, copy or wait)
  static void probe_watchdog(bool on) {
    static std::atomic<bool> done{false};
    if (!on) { done.store(true); return; }
    std::thread([] {
      for (int i = 0; i < 300 && !done.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (!done.load()) {
        LOG_ERR("inferzero: the GPU named by the hang marker did not answer in 30 s (its start or its test): restart "
                "the computer before using the GPU again\n");
        fflush(stderr);
        _Exit(gpufail::Hang);
      }
    }).detach();
  }
  // the hang marker's lines about the last launch of this thread and its GPU (gpufail::launch_detail): kept values
  // only, no GPU call (it runs after a fault)
  static std::string marker_detail() {
    char b[256];
    const zrt::Dev& d = zrt::D();
    snprintf(b, sizeof b, "grid=%ux%ux%u\nlocal=%ux%ux%u\npci=%s\nintegrated=%s", zrt::last_gs[0], zrt::last_gs[1],
             zrt::last_gs[2], zrt::last_ls[0], zrt::last_ls[1], zrt::last_ls[2], d.pci, d.integ < 0 ? "?" : d.integ ? "1" : "0");
    return std::string(b) + "\n" + gpufail::queued_lines(d.qk, d.qk_n.load(std::memory_order_relaxed));
  }
  // (#114: the probe of a discrete card under Linux whose marker check_marker left to it, src/gpu_fail.h probe_allowed)
  // The GPU whose PCI address is pci, on any Level Zero driver: in a context of its own, a 1 MiB buffer filled with one
  // pattern, its first 4 KiB with another (the driver's fill kernels on the compute engine), copied back to host memory
  // and compared, the whole waited for at most 10 s. The caller's watchdog (probe_watchdog, 30 s from ze_start's
  // start) ends the process with code 3 if a call itself blocks. True when every word came back right; else false and
  // why. Nothing is freed after a failure (the driver's cleanup of a stuck GPU can hang): the caller exits
  static bool hang_probe(const std::string& pci, const char*& why) {
    why = "did not run correctly";
    ze_driver_handle_t drv = nullptr;
    ze_device_handle_t dev = nullptr;
    uint32_t nd = 0;
    if (zeDriverGet(&nd, nullptr) != ZE_RESULT_SUCCESS || !nd) { why = "found no Level Zero driver"; return false; }
    std::vector<ze_driver_handle_t> drvs(nd);
    if (zeDriverGet(&nd, drvs.data()) != ZE_RESULT_SUCCESS) { why = "found no Level Zero driver"; return false; }
    for (ze_driver_handle_t dh : drvs) {
      uint32_t c = 0;
      if (zeDeviceGet(dh, &c, nullptr) != ZE_RESULT_SUCCESS || !c) continue;
      std::vector<ze_device_handle_t> all(c);
      if (zeDeviceGet(dh, &c, all.data()) != ZE_RESULT_SUCCESS) continue;
      for (ze_device_handle_t x : all) {
        char a[24];
        ze_pci_address(x, a, sizeof a);
        if (pci == a) { drv = dh, dev = x; break; }
      }
      if (dev) break;
    }
    if (!dev) { why = "could not be run: no GPU at that PCI address now"; return false; }
    ze_context_handle_t c = nullptr;
    ze_context_desc_t cd{ZE_STYPE_CONTEXT_DESC, nullptr, 0};
    if (zeContextCreate(drv, &cd, &c) != ZE_RESULT_SUCCESS) return false;
    ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, 0, 0, 2 /* in order */, 2 /* asynchronous */, 0};
    ze_command_list_handle_t l = nullptr;
    if (zeCommandListCreateImmediate(c, dev, &qd, &l) != ZE_RESULT_SUCCESS) return false;
    const size_t n = (size_t)1 << 20, head = 4096;
    void* dm = nullptr;
    void* hm = nullptr;
    ze_device_mem_alloc_desc_t dd{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    ze_host_mem_alloc_desc_t hd{ZE_STYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
    if (zeMemAllocDevice(c, &dd, n, 64, dev, &dm) != ZE_RESULT_SUCCESS || zeMemAllocHost(c, &hd, n, 64, &hm) != ZE_RESULT_SUCCESS)
      return false;
    memset(hm, 0, n);
    const uint32_t p1 = 0x5a17c3e1u, p2 = 0x0badf00du;
    if (zeCommandListAppendMemoryFill(l, dm, &p1, 4, n, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
        zeCommandListAppendMemoryFill(l, dm, &p2, 4, head, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
        zeCommandListAppendMemoryCopy(l, hm, dm, n, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS)
      return false;
    if (zeCommandListHostSynchronize(l, 10ull * 1000000000ull) != ZE_RESULT_SUCCESS) { why = "did not finish in 10 s"; return false; }
    const uint32_t* w = (const uint32_t*)hm;
    for (size_t i = 0; i < n / 4; ++i)
      if (w[i] != (i < head / 4 ? p2 : p1)) { why = "gave wrong values"; return false; }
    zeMemFree(c, dm);
    zeMemFree(c, hm);
    zeCommandListDestroy(l);
    zeContextDestroy(c);
    return true;
  }
  // GPUs 1..n-1 of the driver next to device 0 (after init), each with its own command list: zrt::devs. sim: n
  // "GPUs" that are all device 0, each with its own list (multi-GPU tests on one GPU, ARC_TP_SIM). Returns the
  // number open, or 0 and why in err (fewer GPUs than asked, others of another kind).
  // (mixed: GPUs of other kinds too, after GPU 0's kind, discrete before integrated: a layer split, whose stages are
  //  engines of their own, each compiling for its GPU (ClRt::init, rcl::device_for; P0, 2026-11-22). A tensor split's
  //  shards share GPU 0's kernels, so it keeps one kind)
  static int open_devices(int n, bool sim, std::string& err, bool mixed = false) {
    if (!zrt::ctx || !zrt::driver) { err = "the runtime is not started"; return 0; }
    if ((int)zrt::devs.size() >= n) return n;
    std::vector<ze_device_handle_t> gpus;
    std::vector<ze_driver_handle_t> gpu_drv;  // (each GPU's driver; empty under ARC_TP_SIM)
    if (sim) {
      gpus.assign(n, zrt::dev0.dev);
    } else {
      // (mixed: the GPUs of every Level Zero driver, GPU 0's driver first. One driver per GPU kind is how Linux's
      //  compute runtime can list a B60 and an A770 (skipzx-lab, #57: driver 0 the B60, driver 1 the A770), and a
      //  context belongs to one driver: a GPU of another driver gets that driver's own context below (Dev::zctx).
      //  A tensor split stays on GPU 0's driver: its shards share one context's memory and events)
      std::vector<ze_driver_handle_t> drvs{zrt::driver};
      if (mixed) {
        uint32_t nd = 0;
        if (zeDriverGet(&nd, nullptr) == 0 && nd > 1) {
          std::vector<ze_driver_handle_t> all_d(nd);
          if (zeDriverGet(&nd, all_d.data()) == 0)
            for (ze_driver_handle_t dh : all_d)
              if (dh != zrt::driver) drvs.push_back(dh);
        }
      }
      gpus.push_back(zrt::dev0.dev);
      gpu_drv.push_back(zrt::driver);
      ze_device_properties_t p0{};
      p0.stype = ZE_STYPE_DEVICE_PROPERTIES;
      ZE_CHECK(zeDeviceGetProperties(zrt::dev0.dev, &p0));
      int other = 0;  // (GPUs of another kind: the kernels are compiled for GPU 0's, a module of them would not load)
      std::vector<std::pair<ze_device_handle_t, ze_driver_handle_t>> same_other, others[2];  // (discrete, integrated)
      for (ze_driver_handle_t dh : drvs) {
        uint32_t c = 0;
        if (zeDeviceGet(dh, &c, nullptr) != 0 || !c) continue;
        std::vector<ze_device_handle_t> all(c);
        if (zeDeviceGet(dh, &c, all.data()) != 0) continue;
        for (ze_device_handle_t x : all) {
          ze_device_properties_t p{};
          p.stype = ZE_STYPE_DEVICE_PROPERTIES;
          if (x == zrt::dev0.dev || zeDeviceGetProperties(x, &p) != 0 || p.type != 1) continue;
          if (p.deviceId == p0.deviceId && dh == zrt::driver) {
            gpus.push_back(x);
            gpu_drv.push_back(dh);
          } else if (p.deviceId == p0.deviceId) {
            same_other.push_back({x, dh});
          } else {
            ++other;
            others[(p.flags & 1u) ? 1 : 0].push_back({x, dh});
          }
        }
      }
      if (mixed)
        for (auto* o : {&same_other, &others[0], &others[1]})
          for (auto& g : *o) gpus.push_back(g.first), gpu_drv.push_back(g.second);
      // (ARC_GPU_ORDER: GPU 0 is its first, chosen at the start; the others in its order, then the rest)
      if (const std::vector<int>& ord = gpu_order(); !ord.empty()) {
        uint32_t c = 0;
        std::vector<ze_device_handle_t> all;
        if (zeDeviceGet(zrt::driver, &c, nullptr) == 0 && c) {
          all.resize(c);
          if (zeDeviceGet(zrt::driver, &c, all.data()) != 0) all.clear();
        }
        std::vector<ze_device_handle_t> g2;
        std::vector<ze_driver_handle_t> d2;
        auto take = [&](ze_device_handle_t x) {
          for (size_t k = 0; k < gpus.size(); ++k)
            if (gpus[k] == x && std::find(g2.begin(), g2.end(), x) == g2.end()) {
              g2.push_back(x);
              d2.push_back(gpu_drv[k]);
            }
        };
        take(zrt::dev0.dev);
        for (int k : ord)
          if (k >= 0 && k < (int)all.size()) take(all[(size_t)k]);
        for (size_t k = 0, e = gpus.size(); k < e; ++k) take(gpus[k]);
        gpus.swap(g2);
        gpu_drv.swap(d2);
      }
      if ((int)gpus.size() < n) {
        err = std::to_string(n) + " GPUs asked for, " + (mixed ? "the drivers have " : "the driver has ") +
              std::to_string(gpus.size()) + (mixed ? "" : " of GPU 0's kind") +
              (other && !mixed ? " (and " + std::to_string(other) + " of another kind: --split layer can use them)" : "");
        return 0;
      }
    }
    // (ARC_TP_SIM: the shards on the GPU's compute queues in turn, group 0 queue 0 first as device 0's own list, so a
    //  shard's list waiting on another's event (ARC_TP_EVSUM) does not hold up the queue that event needs; real GPUs
    //  each have their own. Fewer queues than shards: they share, as before, and the event sums stay off under SIM)
    std::vector<std::pair<int, int>> qs;
    if (sim) {
      uint32_t ng = 0;
      ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(zrt::dev0.dev, &ng, nullptr));
      std::vector<ze_command_queue_group_properties_t> gp(ng);
      for (auto& g : gp) g.stype = ZE_STYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
      ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(zrt::dev0.dev, &ng, gp.data()));
      for (uint32_t g = 0; g < ng; ++g)
        if (gp[g].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)
          for (uint32_t q = 0; q < gp[g].numQueues; ++q) qs.push_back({(int)g, (int)q});
    }
    for (int i = (int)zrt::devs.size(); i < n; ++i) {
      zrt::Dev* d = new zrt::Dev{};  // (kept until the process ends, as device 0's state: a later engine reuses it)
      d->dev = gpus[i];
      d->index = i;
      if (!sim && i < (int)gpu_drv.size() && gpu_drv[i] != zrt::driver) {
        // (a GPU of another driver: that driver's context, one per driver, kept for the process as zrt::ctx is)
        d->zdrv = gpu_drv[i];
        static std::vector<std::pair<ze_driver_handle_t, ze_context_handle_t>> drv_ctx;
        for (auto& f : drv_ctx)
          if (f.first == gpu_drv[i]) d->zctx = f.second;
        if (!d->zctx) {
          ze_context_desc_t cd{ZE_STYPE_CONTEXT_DESC, nullptr, 0};
          ZE_CHECK(zeContextCreate(gpu_drv[i], &cd, &d->zctx));
          drv_ctx.push_back({gpu_drv[i], d->zctx});
        }
        zlog::eprintf("inferzero: GPU %d is on another Level Zero driver than GPU 0: its own context\n", i);
      }
      uint32_t nm = 1;
      ze_device_memory_properties_t mp{};
      mp.stype = ZE_STYPE_DEVICE_MEMORY_PROPERTIES;
      ZE_CHECK(zeDeviceGetMemoryProperties(d->dev, &nm, &mp));
      d->global_mem = mp.totalSize;
      // (its PCI address and kind for the hang marker, read now: after a fault no GPU call is made)
      ze_pci_address(d->dev, d->pci, sizeof d->pci);
      {
        ze_device_properties_t dp{};
        dp.stype = ZE_STYPE_DEVICE_PROPERTIES;
        if (d->integ < 0) d->integ = zeDeviceGetProperties(d->dev, &dp) == 0 && (dp.flags & 1u) ? 1 : 0;
      }
      // (its own ARC_BATCH default, P0; a simulated shard is GPU 0 again: GPU 0's)
      d->batch_def = sim ? std::max(0, zrt::dev0.batch_gpu >= 0 ? zrt::dev0.batch_gpu : zrt::dev0.batch_def)
                         : zrt::batch_default_for(d->dev);
      if (sim) d->unord = zrt::dev0.unord;  // (its lists' order: GPU 0's again, or its own kind's)
      else zrt::unord_for(*d, zrt::kind_for(d->dev));
      // (a GPU of another driver: ARC_BATCH's list append only where the loader exports it, as batch_fns otherwise
      //  takes its address from GPU 0's driver, which another driver's lists must not be given. Not on zctx alone:
      //  an isolated 1-GPU context (#219 Part A) is this driver's own, the append of GPU 0's driver is right there)
      if (d->zdrv && d->zdrv != zrt::driver) {
        void* zl = plat::dl_loaded("ze_loader.dll", "libze_loader.so.1");
        if (!zl || !plat::dl_sym(zl, "zeCommandListImmediateAppendCommandListsExp")) d->batch_def = 0;
      }
      if (sim && i < (int)qs.size()) d->q_ord = qs[i].first, d->q_idx = qs[i].second;
      d->cl_unordered = zrt::want_cl_unordered(*d);
      ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, (uint32_t)d->q_ord, (uint32_t)d->q_idx,
                                 d->cl_unordered ? 0u : 2u /* in order */, 2 /* asynchronous */, 0};
      ZE_CHECK(zeCommandListCreateImmediate(zrt::ctx_of(*d), d->dev, &qd, &d->cl));
      if (sim) zlog::eprintf("inferzero: ARC_TP_SIM: shard %d on queue group %d, queue %d\n", i, d->q_ord, d->q_idx);
      zrt::devs.push_back(d);
    }
    return n;
  }

  // (ARC_PP_XRAM=1, issue #219 Part A: one 1-device context a GPU, zeContextCreateEx, so the host memory a stage's
  //  engine pins counts against Windows' non-local budget once, not once a GPU of the one shared context (PR #100's
  //  / N). Two phases, so a GPU that cannot be isolated leaves every Dev as it was: first the contexts are made into
  //  ctxs, and a Dev with anything but its command list on it (a GPU of another driver with its own context, buffers,
  //  events) fails them all; then each Dev takes its context and its list is remade in it. Call once, after
  //  open_devices, before any engine is built on the GPUs; a Dev isolated already is left alone)
  static bool isolate_devices(int n) {
    if (!zrt::driver || !zeContextCreateEx || (int)zrt::devs.size() < n) return false;
    std::vector<ze_context_handle_t> ctxs((size_t)n, nullptr);
    auto drop_all = [&ctxs] {
      for (ze_context_handle_t c : ctxs)
        if (c) zeContextDestroy(c);
    };
    for (int i = 0; i < n; ++i) {
      zrt::Dev* const d = zrt::devs[i];
      if (d->zctx_iso) continue;  // (isolated already: a second call keeps it)
      if (d->zctx || !d->mems.empty() || !d->rec_pool.empty() || d->cl_copy || d->cl_tp || d->stage || d->copy_ev[0] ||
          d->tp_ev[0] || !d->ev_free.empty()) {
        drop_all();
        return false;
      }
      ze_context_desc_t cd{ZE_STYPE_CONTEXT_DESC, nullptr, 0};
      ze_driver_handle_t const drv = d->zdrv ? d->zdrv : zrt::driver;
      ze_device_handle_t dev = d->dev;
      if (zeContextCreateEx(drv, &cd, 1, &dev, &ctxs[i]) != ZE_RESULT_SUCCESS || !ctxs[i]) {
        drop_all();
        return false;
      }
    }
    for (int i = 0; i < n; ++i) {
      if (!ctxs[i]) continue;
      zrt::Dev* const d = zrt::devs[i];
      if (d->cl) zeCommandListDestroy(d->cl);
      d->cl = nullptr;
      d->zctx = ctxs[i];
      d->zctx_iso = true;
      d->cl_unordered = zrt::want_cl_unordered(*d);
      ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, (uint32_t)d->q_ord, (uint32_t)d->q_idx,
                                 d->cl_unordered ? 0u : 2u /* in order */, 2 /* asynchronous */, 0};
      ZE_CHECK(zeCommandListCreateImmediate(zrt::ctx_of(*d), d->dev, &qd, &d->cl));
    }
    return true;
  }

  // The native binary for (source, options): from the shared kernel cache, else compiled by OpenCL and saved there.
  // grf_raw: opts' register file as given (ARC_GRF's per-kernel builds, kernel()); else ARC_GRF's all= applies.
  // soft_in: a failure throws (as soft_fail), for the rebuild on spill, whose failure keeps the build it had
  // the kernels a program's source defines, for a failed build's line (the first 8, then how many more)
  static std::string kernel_names(const std::string& src) {
    std::string out;
    int n = 0;
    for (size_t at = src.find("__kernel"); at != std::string::npos; at = src.find("__kernel", at + 8)) {
      const size_t open = src.find('(', at);
      if (open == std::string::npos) break;
      size_t e = open;
      while (e > at && (src[e - 1] == ' ' || src[e - 1] == '\n')) --e;
      size_t b = e;
      while (b > at && (isalnum((unsigned char)src[b - 1]) || src[b - 1] == '_')) --b;
      if (n++ < 8) out += (out.empty() ? "" : ", ") + src.substr(b, e - b);
    }
    if (n > 8) out += " and " + std::to_string(n - 8) + " more";
    return out.empty() ? "(none found)" : out;
  }
  cl_program build(const std::string& src, const std::string& opts_in, bool grf_raw = false, bool soft_in = false) {
    const bool soft = soft_in || soft_fail;
    const zrt::GrfSpec& grf = zrt::grf_spec();
    const std::string opts = !grf_raw && grf.all && zrt::grf_of(opts_in) != grf.all && (grf.all == 128 || zrt::grf_256_ok())
                                 ? zrt::grf_set(opts_in, grf.all) : opts_in;
    // (a sign of life for a split model's waits, as an expert read is: its start and its end counted (zero/io_beat.h),
    //  so a shard compiling a program, the first pass after an update, is slow, not hung. 4 Pro B60s' first runz after
    //  an update gave up at the first chunk, "no sum completed for 120 s", while the shards compiled; PR #100)
    struct Beat {
      Beat() { g_kernel_builds.fetch_add(1, std::memory_order_relaxed), g_kernel_builds_live.fetch_add(1); }
      ~Beat() { g_kernel_builds_live.fetch_sub(1), g_kernel_builds.fetch_add(1, std::memory_order_relaxed); }
    } beat;
    std::filesystem::path path;
    std::vector<uint8_t> bin;
    if (!cache_dir.empty()) {
      char hex[17];
      snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)fnv1a(src + "\x01" + opts + "\x01" + device_id));
      path = cache_dir / (std::string(hex) + ".bin");
      // (ARC_KLIST=1: which cached binary holds which options, for reading its assembly: ocloc disasm)
      static const bool klist = getenv("ARC_KLIST") && atoi(getenv("ARC_KLIST")) != 0;
      if (klist) zlog::eprintf("kernel binary %s.bin: %s\n", hex, opts.c_str());
      std::ifstream f(path, std::ios::binary);
      if (f) bin.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
      if (!bin.empty()) kcache_touch(path);  // (its last use, for the sweep's trim)
    }
    bool cached = !bin.empty();
  compile:
    if (bin.empty()) {
      cl_int err = 0;
      const char* s = src.c_str();
      const size_t sn = src.size();
      void* prog = zrt::rcl::createProgramWithSource(clctx, 1, &s, &sn, &err);
      err = zrt::rcl::buildProgram(prog, 1, &cldev, opts.c_str(), nullptr, nullptr);
      if (err != 0) {
        size_t ln = 0;
        zrt::rcl::getProgramBuildInfo(prog, cldev, 0x1183, 0, nullptr, &ln);
        std::string log(ln, 0);
        zrt::rcl::getProgramBuildInfo(prog, cldev, 0x1183, ln, log.data(), nullptr);
        zrt::rcl::releaseProgram(prog);
        if (soft) throw std::runtime_error("kernel build failed: " + log.substr(0, 200));
        // (which build failed: its options and the program's kernels, so a compiler crash can be built alone with
        //  ocloc; until 2026-12-18 only the build log and clrt.h's line, #229)
        zlog::eprintf("build log:\n%s\n", log.c_str());
        zlog::eprintf("inferzero: the kernel build that failed: options \"%s\", kernels %s (source %zu bytes, "
                      "%016llx)\n",
                      opts.c_str(), kernel_names(src).c_str(), src.size(), (unsigned long long)fnv1a(src));
        CL_CHECK(err);
      }
      size_t bn = 0;
      zrt::rcl::getProgramInfo(prog, 0x1165, sizeof(bn), &bn, nullptr);
      try {
        bin.resize(bn);
      } catch (...) {
        zrt::rcl::releaseProgram(prog);
        throw;
      }
      uint8_t* bp = bin.data();
      zrt::rcl::getProgramInfo(prog, 0x1166, sizeof(bp), &bp, nullptr);
      zrt::rcl::releaseProgram(prog);
      loadp::kernel_compiled();  // (the server's warm-up counts them in its progress line, src/load_progress.h)
      if (!path.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cache_dir, ec);
        const std::filesystem::path tmp = kcache_tmp(path);
        bool ok = false;
        {
          std::ofstream o(tmp, std::ios::binary);
          o.write((const char*)bin.data(), (std::streamsize)bin.size());
          o.close();
          ok = !o.fail();
        }
        if (ok) std::filesystem::rename(tmp, path, ec);  // (a short write (disk full) is never installed)
        else std::filesystem::remove(tmp, ec);
      }
    }
    // The OpenCL build option -cl-intel-256-GRF-per-thread does not survive into a Level Zero module made from the
    // native binary: the kernels ran with the default register file and spilled (attn_decode at HD 256: 4 KB per
    // thread, 1.9 -> 3.6 ms per layer at 64K context). The module asks for the large register file itself.
    const bool big_grf = opts.find("-cl-intel-256-GRF-per-thread") != std::string::npos;
    ze_module_desc_t md{ZE_STYPE_MODULE_DESC, nullptr, 1 /* native */, bin.size(), bin.data(),
                        big_grf ? "-ze-opt-large-register-file" : "", nullptr};
    ZProg* p = new ZProg{};
    p->bin_bytes = bin.size();
    if (zrt::dep_stats || zrt::kit) p->dep = dep::read_args({(const char*)bin.data(), bin.size()});
    p->indirect = opts.find("-DXCACHE") != std::string::npos;
    p->opts = opts;
    if (!grf.by_name.empty()) p->src = src;  // (ARC_GRF's per-kernel list: built again at the other register file)
    if (opts != opts_in) {  // (ARC_GRF=all= changed the register file: the engine's own build made if a launch is refused)
      p->src = src;
      p->own_opts = opts_in;
      p->grf_rt = this;
      p->grf_rebuild = [](void* rt, ZProg* q) -> ZProg* { return ((ClRt*)rt)->build(q->src, q->own_opts, true); };
    }
    // (the rebuild on spill: the source kept for a 128-register program and for one with a narrower form; ARC_GRF=all=
    //  decides the register file alone)
    if (zrt::spill_rebuild_on() && !grf.all && p->src.empty() &&
        ((zrt::grf_of(opts) == 128 && !zrt::grf_xe_lp()) || zrt::narrow_form("", opts)))
      p->src_keep = src_keep(src);
    ze_module_build_log_handle_t log = nullptr;
    const ze_result_t r = zeModuleCreate(zrt::C(), zrt::D().dev, &md, &p->m, &log);
    if (r != ZE_RESULT_SUCCESS && cached) {  // a damaged cache file: compiled again from the source
      if (log) zeModuleBuildLogDestroy(log);
      delete p;
      std::error_code ec;
      std::filesystem::remove(path, ec);
      bin.clear();
      cached = false;
      goto compile;
    }
    if (r != ZE_RESULT_SUCCESS) {
      size_t ln = 0;
      zeModuleBuildLogGetString(log, &ln, nullptr);
      std::string s(ln, 0);
      zeModuleBuildLogGetString(log, &ln, s.data());
      if (log) zeModuleBuildLogDestroy(log);  // (before the throw: it was left behind on a soft failure)
      delete p;
      if (soft) throw std::runtime_error("zeModuleCreate failed: " + s.substr(0, 200));
      zlog::eprintf("zeModuleCreate failed 0x%x: %s\n", r, s.c_str());
      fflush(stderr);
      _Exit(1);
    }
    if (log) zeModuleBuildLogDestroy(log);
    return p;
  }
  // The rebuild on spill (zrt::spill_rebuild_on): k, just made from prog at 128 registers, spills with this driver: its
  // program built again at 256 (once a program, from the source it kept; the kernel cache holds that build under its
  // own options, so a cached 128 build is still checked here every run), and k made from it, with the 128 build kept
  // as k->alt for a launch the 256 build cannot take (ARC_GRF's failsafe, zrt::grf_refuse). Kept only if the 256 build
  // spills less. Then, where it still spills, its narrower form if it has one (zrt::narrow_form): built once a program,
  // used if it spills less, at the register file the kernel ended with. Said once a kernel and options
  void spill_rebuild(ZKernel* k, ZProg* prog) {
    if (!prog->src_keep && prog->src.empty()) return;  // (no source kept: the rule off, or nothing to do: build())
    // (ARC_GRF decides this one: its name, or all=)
    if (k->grf_ovr || k->grf_own || zrt::grf_spec().all || !zrt::spill_rebuild_on()) return;
    const std::string& src = prog->src.empty() ? *prog->src_keep : prog->src;
    const auto props = [](ze_kernel_handle_t h, ze_kernel_properties_t& p) {
      p = ze_kernel_properties_t{};
      p.stype = ZE_STYPE_KERNEL_PROPERTIES;
      return zeKernelGetProperties(h, &p) == ZE_RESULT_SUCCESS;
    };
    const auto make = [&](ZProg* q, ze_kernel_handle_t& nk, ze_kernel_properties_t& np) {
      ze_kernel_desc_t kd{ZE_STYPE_KERNEL_DESC, nullptr, 0, k->name.c_str()};
      nk = nullptr;
      if (zeKernelCreate(q->m, &kd, &nk) != ZE_RESULT_SUCCESS) return false;
      if (!props(nk, np)) { zeKernelDestroy(nk); return false; }
      return true;
    };
    static std::mutex mu, smu;
    static std::set<std::string> said;
    const auto say_once = [&](const std::string& key) {
      std::lock_guard<std::mutex> g(smu);
      return said.insert(key + "|" + device_id).second;
    };
    ze_kernel_properties_t kp{};
    const bool test = zrt::spill_rebuild_test();
    if (!props(k->k, kp) || (!kp.spillMemSize && !test)) return;
    uint32_t sp = kp.spillMemSize ? kp.spillMemSize : 1;  // (the test mode's 1 for a kernel that does not spill)
    // (a build is kept if it spills less; in the test mode if it spills no more)
    const auto better = [&](uint32_t s) { return test ? s <= kp.spillMemSize : s < sp; };
    ZProg* cur = prog;
    // 1. at 128 registers: the build at 256
    if (zrt::grf_of(prog->opts) == 128 && !zrt::grf_xe_lp() && !zrt::grf128_asked(k->name, prog->opts) &&
        !zrt::grf128_measured(k->name, prog->opts)) {
      ZProg* a = nullptr;
      {
        std::lock_guard<std::mutex> g(mu);
        ZProg*& a256 = prog->grf_alt[1];
        if (!a256) {
          try {
            a256 = build(src, zrt::grf_set(prog->opts, 256), true, true);
          } catch (const std::exception& e) {
            LOG_WRN("inferzero: kernel %s spills %u bytes per thread at 128 registers; its build at 256 failed (%s), "
                    "kept at 128\n", k->name.c_str(), kp.spillMemSize, e.what());
          }
        }
        a = a256;
      }
      ze_kernel_handle_t nk = nullptr;
      ze_kernel_properties_t np{};
      if (a && make(a, nk, np)) {
        if (!better(np.spillMemSize)) {
          zeKernelDestroy(nk);  // (no better at 256: the 128 build stays)
        } else {
          if (a->indirect) zeKernelSetIndirectAccess(nk, 7);
          k->alt = k->k;
          k->k = nk;
          k->grf_ovr = 256;
          k->grf_max = np.maxNumSubgroups * (np.requiredSubgroupSize ? np.requiredSubgroupSize : np.maxSubgroupSize);
          k->spill_rb = true;
          k->opts = a->opts;
          if (say_once(k->name + "|" + prog->opts))
            LOG_INF("inferzero: kernel %s spills %u bytes per thread at 128 registers with this driver: rebuilt at 256 "
                    "(%u there; build options: %s)\n", k->name.c_str(), sp, np.spillMemSize, prog->opts.c_str());
          sp = np.spillMemSize ? np.spillMemSize : test ? 1 : 0;
          cur = a;
        }
      }
    }
    // 2. still spilling: the narrower form, at the register file the kernel ended with
    const char* nd = zrt::narrow_form(k->name, cur->opts);
    if (!sp || !nd) return;
    ZProg* n = nullptr;
    {
      std::lock_guard<std::mutex> g(mu);
      if (!cur->narrow) {
        try {
          cur->narrow = build(src, cur->opts + " " + nd, true, true);
        } catch (const std::exception& e) {
          LOG_WRN("inferzero: kernel %s spills %u bytes per thread; its narrower form (%s) failed to build (%s)\n",
                  k->name.c_str(), sp, nd, e.what());
        }
      }
      n = cur->narrow;
    }
    ze_kernel_handle_t nk = nullptr;
    ze_kernel_properties_t np{};
    if (!n || !make(n, nk, np)) return;
    if (!better(np.spillMemSize)) {
      zeKernelDestroy(nk);  // (no better: the kernel stays, and its spill is said below as before)
      return;
    }
    if (n->indirect) zeKernelSetIndirectAccess(nk, 7);
    zeKernelDestroy(k->k);  // (the build it replaces; k->alt, a 128 build kept for ARC_GRF's failsafe, stays)
    k->k = nk;
    if (k->spill_rb)
      k->grf_max = np.maxNumSubgroups * (np.requiredSubgroupSize ? np.requiredSubgroupSize : np.maxSubgroupSize);
    k->opts = n->opts;
    if (say_once(k->name + "|" + cur->opts + "|narrow"))
      LOG_INF("inferzero: kernel %s spills %u bytes per thread with this driver: its narrower form %s used (%u there, "
              "the same results; build options: %s)\n", k->name.c_str(), sp, nd, np.spillMemSize, cur->opts.c_str());
  }
  cl_kernel kernel(cl_program prog0, const char* name) {
    // (ARC_GRF's per-kernel list: this kernel from its program built again at the register file named, and the
    //  program's own build kept as k->alt, zrt::grf_spec)
    cl_program prog = prog0;
    int grf_want = 0;
    if (!prog0->src.empty()) {
      const auto& bn = zrt::grf_spec().by_name;
      const auto it = bn.find(name);
      if (it != bn.end() && it->second != zrt::grf_of(prog0->opts) && (it->second == 128 || zrt::grf_256_ok())) {
        static std::mutex mu;
        std::lock_guard<std::mutex> g(mu);
        ZProg*& a = prog0->grf_alt[it->second == 256 ? 1 : 0];
        if (!a) a = build(prog0->src, zrt::grf_set(prog0->opts, it->second), true);
        prog = a;
        grf_want = it->second;
      }
    }
    ZKernel* k = new ZKernel{};
    k->name = name;
    k->opts = prog->opts;
    if (const auto it = prog->dep.find(name); it != prog->dep.end()) k->dep = it->second;
    ze_kernel_desc_t kd{ZE_STYPE_KERNEL_DESC, nullptr, 0, name};
    const ze_result_t r = zeKernelCreate(prog->m, &kd, &k->k);
    if (r != ZE_RESULT_SUCCESS) {
      delete k;
      if (soft_fail) throw std::runtime_error(std::string("zeKernelCreate failed: ") + name);
      zlog::eprintf("zeKernelCreate(%s) failed 0x%x\n", name, r);
      exit(1);
    }
    if (grf_want) {
      if (zeKernelCreate(prog0->m, &kd, &k->alt) != ZE_RESULT_SUCCESS) k->alt = nullptr;
      if (k->alt && prog0->indirect) zeKernelSetIndirectAccess(k->alt, 7);
      ze_kernel_properties_t kp{};
      kp.stype = ZE_STYPE_KERNEL_PROPERTIES;
      if (zeKernelGetProperties(k->k, &kp) == ZE_RESULT_SUCCESS)
        k->grf_max = kp.maxNumSubgroups * (kp.requiredSubgroupSize ? kp.requiredSubgroupSize : kp.maxSubgroupSize);
      k->grf_ovr = grf_want;
    } else if (!prog->own_opts.empty()) {  // (ARC_GRF=all=: the same failsafe, its own build made only if needed)
      ze_kernel_properties_t kp{};
      kp.stype = ZE_STYPE_KERNEL_PROPERTIES;
      if (zeKernelGetProperties(k->k, &kp) == ZE_RESULT_SUCCESS)
        k->grf_max = kp.maxNumSubgroups * (kp.requiredSubgroupSize ? kp.requiredSubgroupSize : kp.maxSubgroupSize);
      k->grf_ovr = zrt::grf_of(prog->opts);
      k->grf_own = prog;
    }
    // The expert kernels (-DXCACHE) reach memory that is not one of their arguments (each expert's address comes from
    // a table): with indirect access the driver keeps every allocation resident for them; without it an expert in a
    // piece of the cache that Windows had paged out was a page fault ("device lost" now and then, in the server).
    // Only for them: on every kernel it made the driver touch every allocation per launch (27B: slower).
    if (prog->indirect) zeKernelSetIndirectAccess(k->k, 7 /* device | host | shared */);
    spill_rebuild(k, prog);
    // (ARC_ZE_KPROPS=1: every kernel's private and spill memory. Since 2026-11-24 a spill is said by default, one warning
    //  a kernel and build options, so every contributor's log shows one without being asked (the user: "make sure no
    //  register spills"; the laptop builds nothing now, so the users' own compilers are the check); ARC_ZE_KPROPS=0
    //  turns that off too. One zeKernelGetProperties a kernel made, at its creation)
    static const int kprops = getenv("ARC_ZE_KPROPS") ? (atoi(getenv("ARC_ZE_KPROPS")) != 0 ? 1 : 0) : -1;
    const bool scan = zrt::spill_scan_on.load(std::memory_order_relaxed);
    if (kprops != 0 || scan || zrt::gemm_form_route) {  // (gemm_form_route: the shared layer's record, above)
      ze_kernel_properties_t kp{};
      kp.stype = ZE_STYPE_KERNEL_PROPERTIES;
      if (zeKernelGetProperties(k->k, &kp) == ZE_RESULT_SUCCESS) {
        if (scan) zrt::spill_scan_note(name, prog->opts, kp.privateMemSize, kp.spillMemSize);
        if (zrt::gemm_form_route) zrt::gemm_form_note(name, prog->opts, device_id, kp.privateMemSize, kp.spillMemSize);
        if (kprops == 0) {
          // (runz --spill-scan with ARC_ZE_KPROPS=0: recorded, not said)
        } else if (kprops == 1 && (kp.privateMemSize || kp.spillMemSize))
          zlog::eprintf("kernel %s: private %u bytes, spill %u bytes per work-item/thread [%s]\n", name, kp.privateMemSize,
                        kp.spillMemSize, prog->opts.c_str());
        else if (kp.spillMemSize) {
          static std::mutex mu;
          static std::set<std::string> said;
          std::lock_guard<std::mutex> g(mu);
          // (once per kernel, options and GPU kind (device_id: its name and driver), table B finding 4, 2026-12-02: a layer
          //  split of unlike cards reports the same kernel spilling on the second kind too)
          if (said.insert(std::string(name) + "|" + prog->opts + "|" + device_id).second)
            // (information, not a fault: a form that spills can be the fastest one, docs/spills.md "The rule")
            LOG_INF("inferzero: kernel %s spills %u bytes per thread to memory (build options: %s): for information, "
                    "nothing to do\n", name, kp.spillMemSize, prog->opts.c_str());
        }
      }
    }
    return k;
  }
  size_t spill_bytes(cl_kernel) { return 0; }
  cl_mem buffer(cl_mem_flags flags, size_t bytes, const void* host = nullptr) {
    cl_int err;
    cl_mem m = clCreateBuffer(ctx, flags | (host ? CL_MEM_COPY_HOST_PTR : 0), bytes, (void*)host, &err);
    CL_CHECK(err);
    return m;
  }
  static double event_ms(cl_event e) {  // (kernel time from the Level Zero timestamps; call after clFinish)
    if (!e) return 0.0;
    ze_kernel_timestamp_result_t ts{};
    if (zeEventQueryKernelTimestamp((ze_event_handle_t)e, &ts) != ZE_RESULT_SUCCESS) return 0.0;
    const uint64_t t = (ts.context.kernelEnd - ts.context.kernelStart) & zrt::D().ev_mask;
    return t * zrt::D().ev_ns_per_tick * 1e-6;
  }
};

inline std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { zlog::eprintf("cannot open %s\n", path.c_str()); exit(1); }
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// A kernel program kept in parts, files in a fixed order, that were one file once (ops.cl 3,516 lines, decode.cl
// 2,047). A kernel of part k builds from parts 0..k: the text before it is what it was in the one file, so its code is
// too, and a norm's or a GEMV's build no longer compiles the attention, encoder, Flash Next or MoE kernels after it.
// (gemm/tile.h.cl, the shared tile functions, 2026-12-05: a part with no kernels, in front of the attention's)
struct KernelParts {
  static constexpr std::initializer_list<const char*> kOps = {"ops.cl", "gemm/tile.h.cl", "ops_attn.cl",
                                                              "ops_attn_g.cl", "ops_vit.cl", "ops_flashnext.cl",
                                                              "ops_dflash.cl", "ops_gdn.cl", "ops_ds41.cl",
                                                              "ink_conv.h.cl", "ops_inkling.cl"};
  static constexpr std::initializer_list<const char*> kDecode = {"ink_conv.h.cl", "decode.cl", "decode_moe.cl"};
  std::vector<std::string> prefix;              // prefix[k]: parts 0..k
  std::unordered_map<std::string, int> part_of;  // kernel name -> its part
  void load(const std::string& dir, std::initializer_list<const char*> parts) {
    std::string s;
    prefix.clear();
    part_of.clear();
    for (const char* f : parts) {
      const std::string t = read_file(dir + "/" + f);
      for (size_t i = t.find("__kernel void "); i != std::string::npos; i = t.find("__kernel void ", i + 1)) {
        size_t a = i + 14, b = a;
        while (b < t.size() && (isalnum((unsigned char)t[b]) || t[b] == '_')) ++b;
        part_of.emplace(t.substr(a, b - a), (int)prefix.size());
      }
      prefix.push_back(s += t);
    }
  }
  const std::string& all() const { return prefix.back(); }
  const std::string& for_kernel(const char* name) const {
    const auto it = part_of.find(name);
    return it == part_of.end() ? all() : prefix[it->second];  // (an unknown name: the whole set, its build error)
  }
};

namespace zrt {
// (runz --kernel-kit, zero/kernel_kit.h) the buffer holding a device address and the address's offset in it: the
// largest that starts there, else the largest it falls inside (a sub-buffer is a pointer into its parent, so a parent
// is a superset); null for an address outside the engine's buffers
inline ZMem* kit_mem(uintptr_t p, size_t* off) {
  ZMem *exact = nullptr, *inside = nullptr;
  for (ZMem* m : D().mems) {
    const uintptr_t a = (uintptr_t)m->ptr;
    if (!m->ptr || p < a || p >= a + m->size) continue;
    ZMem*& b = a == p ? exact : inside;
    if (!b || m->size > b->size) b = m;
  }
  ZMem* m = exact ? exact : inside;
  if (m) *off = (size_t)(p - (uintptr_t)m->ptr);
  return m;
}
// kernel `to` given the arguments `a` (another build's, as ZKernel::kit_args kept them); its own argument cache
// emptied, so the engine's next set of each argument is made. False when an argument was never set
inline bool kit_set_args(cl_kernel to, const std::vector<ZKernel::KitArg>& a) {
  to->args.clear();
  for (size_t i = 0; i < a.size(); ++i) {
    if (!a[i].sz) return false;
    const void* v = a[i].local ? nullptr : a[i].v.data();
    if (zeKernelSetArgumentValue(to->k, (uint32_t)i, a[i].sz, v) != ZE_RESULT_SUCCESS) return false;
    if (to->alt) zeKernelSetArgumentValue(to->alt, (uint32_t)i, a[i].sz, v);
  }
  return true;
}
}  // namespace zrt
template <typename T> inline void set_args(cl_kernel k, cl_uint i, const T& v) { CL_CHECK(clSetKernelArg(k, i, sizeof(T), &v)); }
template <typename T, typename... R> inline void set_args(cl_kernel k, cl_uint i, const T& v, const R&... rest) {
  set_args(k, i, v);
  set_args(k, i + 1, rest...);
}
// the kernel's last argument, at the index its compiled signature has (Level Zero's numKernelArgs): for an argument a
// build option appends, such as Inkling's -DMOE_SITU table, whose index hand counts got wrong (117c938, the
// Researcher's review: moe_gateup_q's at 13 / 16 for 11 / 14). Throws on a kernel without arguments
template <typename T> inline void set_last_arg(cl_kernel k, const T& v) {
  ze_kernel_properties_t kp{};
  kp.stype = ZE_STYPE_KERNEL_PROPERTIES;
  ZE_CHECK(zeKernelGetProperties(k->k, &kp));
  if (kp.numKernelArgs == 0) throw std::runtime_error("set_last_arg: a kernel without arguments");
  set_args(k, kp.numKernelArgs - 1, v);
}
