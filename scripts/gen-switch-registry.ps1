# The switch registry's first step (docs/design-shared-gemm.md 6.0a point 2; the plan's section 6): one row for every
# ARC_* switch any program reads (src/arc_switches.h, scripts\gen-switch-list.ps1), with its kind and its fate, in
# scripts/switches.tsv. Run from the repository root:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gen-switch-registry.ps1          write the file
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gen-switch-registry.ps1 -Check   exit 1 when the file
#     is not what this script writes now (a switch added or gone), or a switch has no kind (tests\test_switch_registry.ps1)
# Columns:
#   switch   the name
#   kind     what it touches, by the family rules below (the glossary's groups: prompt GEMMs, the wide-tile XMX GEMM,
#            generation GEMVs, H8, attention, DeltaNet, experts, the expert cache, memory, multi-GPU, drafting, the
#            encoders, a model's own path, the NPU, the host CPU, the server, the kernels' build, logs and profiles,
#            tests, the failsafe); a switch no rule matches is **none** and fails -Check: add a rule
#   steers   yes when it picks a GEMM, GEMV, expert or attention form (the shared layer's catalog takes those over)
#   lists    where it is listed today: user (scripts/options.tsv), best (scripts/best-setups.tsv), sweep
#            (bench/gpu_sweep.ps1 / .sh), kind (docs/xe2-tuning.md's defaults per GPU kind), docs (another doc or the
#            CHANGELOG), or none (named only in the code)
#   fate     what the migration does with it:
#            - "stays: a user option": in options.tsv; the launcher's rows come from the registry later (plan step 1)
#            - "stays: the failsafe", "stays hidden: test / log / profile": not a setting a user tunes
#            - "catalog + tuner": a form choice with a measured default per GPU kind; it becomes catalog entries and a
#              tuner setting, the switch an alias for a release, then retired with its routes.md row
#            - "decide in Phase 1": a form choice in no list; kept as a catalog entry, or retired with its route
#            - "registry row": an engine setting outside the GEMM layer (memory, splits, drafting, a model's path),
#              kept, with its row filled in step 0 of the plan (values, applies, exactness, effect per GPU kind)
#            - "decide: named nowhere": in no list and in no doc; checked before Phase 1 ends (keep or retire)
# Windows PowerShell 5.1 and PowerShell 7.
param([string]$Out = "scripts\switches.tsv", [switch]$Check)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$utf8 = New-Object Text.UTF8Encoding $false
$names = @(Select-String -Path src\arc_switches.h -Pattern '"(ARC_\w+)"' -Encoding UTF8 | ForEach-Object { $_.Matches[0].Groups[1].Value })

# where each name is listed today
function Get-Names([string[]]$files) {
  $h = @{}
  foreach ($f in $files) {
    if (-not (Test-Path $f)) { continue }
    foreach ($m in [regex]::Matches([IO.File]::ReadAllText((Resolve-Path $f).Path), 'ARC_[A-Z0-9_]+')) { $h[$m.Value] = $true }
  }
  return $h
}
# (user: the name column of options.tsv's kind=env rows only; a note or a conflicts column naming another switch made
#  that one a "user option": ARC_TP_OVERLAP from tp_p2p's "not with ARC_TP_OVERLAP", the review of 502ad96)
$opts = @(Import-Csv scripts\options.tsv -Delimiter "`t" -Encoding UTF8)
$user = @{}
foreach ($o in $opts) { if ($o.kind -eq "env" -and $o.name -match '^ARC_[A-Z0-9_]+$') { $user[$o.name] = $true } }
# (best: best-setups.tsv's settings name option ids (Opt=<id>, through options.tsv's id -> name) and the launcher's
#  own fields (Npu=on is the launcher's -Npu, serverz --npu, whose env twin is ARC_NPU); Gpus / NoMtp set no ARC_)
$optName = @{}
foreach ($o in $opts) { if ($o.kind -eq "env") { $optName[$o.id] = $o.name } }
$fieldEnv = @{ Npu = "ARC_NPU" }
$best = @{}
foreach ($b in @(Import-Csv scripts\best-setups.tsv -Delimiter "`t" -Encoding UTF8)) {
  foreach ($t in ($b.settings -split '[;, ]+' | Where-Object { $_ })) {
    $k, $v = $t -split '=', 2
    if ($k -eq "Opt" -and $optName.ContainsKey($v)) { $best[$optName[$v]] = $true }
    elseif ($fieldEnv.ContainsKey($k)) { $best[$fieldEnv[$k]] = $true }
  }
}
$sweep = Get-Names @("bench\gpu_sweep.ps1", "bench\gpu_sweep.sh")
$kindL = Get-Names @("docs\xe2-tuning.md")
# (userdoc: what users read or run to set a switch: the usage page, the launchers, the install and log pages; a switch
#  named there is never "hidden" or "retire" (-Check fails on one), or Phase 1 would drop a switch users set)
$userdoc = Get-Names @("USAGE.md", "README.md", "zero-launcher.sh", "scripts\zero-server.ps1",
                       "scripts\launcher-downloads.ps1", "docs\logging.md", "docs\install.md")
# (test: the tests' and benches' own runs, which move with a switch too)
$testL = Get-Names (@("tests\gemm_golden.ps1", "bench\f33_sweep.ps1") + @(Get-ChildItem bench -Include kl_options.*, contrib_kit.* -Recurse | ForEach-Object { $_.FullName }))
$docs = Get-Names (@(Get-ChildItem docs -Filter *.md | ForEach-Object { $_.FullName }) + @("CHANGELOG.md", "CONTRIBUTING.md"))

# kind rules, the first that matches: (name regex without ARC_, kind, steers)
$rules = @(
  @('^(GPU_WAIT_S|GPU_FAULT_TEST|IGNORE_HANG|WAIT_STATS|ZE_WATCH|ZE_SYNC_EACH|TP_HANG|TP_TIMEOUT|XBUILD_STALL_S)$', 'the failsafe', 'no'),
  @('^(SELFTEST_|SELF_CHECK|TEST_DRIVER|FAKE_OOM|FAIL_PASS|XBUILD_TEST_|XBUILD_STALL_TEST|TP_SIM|TP_LINKS_SIM|TP_OOM|SPEECH_OOM|DSP_ORACLE|DSP_CHECK|DSP_CMP|EXPERTS_CHECK|PACK_CHECK|XCHECK|XVERIFY|XBUILD_VERIFY|GV_PROBE|GEMM_XW_DIAG|H8_E2E|ATTN_XEMU|GDN_XEMU|MOE_RG_XEMU|XMX_Q8_TEST|MOE_XW8_TEST|XFILL_OOM_TEST|PLE_CHECK|CHECK_ROUTES)', 'tests', 'no'),
  @('^ZE_GROUP_CHECK$', 'tests', 'no'),
  @('^MOE_XEMU$', 'tests', 'no'),  # (the B-series' expert tiles, DPAS emulated: gemm/strategies/expert.h)
  @('^(VIS_LM|VIS_EMB|VIS_STATE|VIS_TEXT|VIS_CTX|AUDIO_)', 'tests', 'no'),  # (the test tools' own: vision_testz, the audio harness)
  @('^(DBG_|DEBUG_|DUMP_|INK_DUMP|DSP_DUMP|PROF|LAUNCH_STATS|GEMM_PLAN|XTRACE|XHIST|LOG_|BENCH_RUNS|KL_|KLIST|GC_)', 'logs, profiles and the KL tools', 'no'),
  @('^PP_MARKS$', 'logs, profiles and the KL tools', 'no'),
  @('^(ARG_CACHE)', 'command submission', 'no'),  # (the launches' argument cache, not a form)
  @('^(140T|GEMM_XW|X8_W|XMX_|NO_XMX|NO_SG8)', 'the wide-tile XMX GEMM and the GPU kind', 'yes'),
  @('^(X16)', 'the f16 GEMM', 'yes'),
  @('^(H8)', 'H8 (rotated int8 prompt GEMMs)', 'yes'),
  @('^PROMPT_GRF$', 'the prompt GEMMs', 'yes'),
  @('^OUTCH$', 'the prompt GEMMs', 'no'),  # (the residual's outlier channel kept exact around every product)
  @('^(GEMM_|IQ3S_TILE|RG_IMUL|W8_MINS|W8SB_|W8_RESIDENT|W8_PARTIAL_GB|WIDE_ROWS)', 'the prompt GEMMs', 'yes'),
  @('^(TIGHT_SMALL|NO_GU_FLT|NO_QKV_FLT|NO_QZ_FLT|NO_QZAB16|GPREP_GRF|CT$)', 'the prompt GEMMs', 'yes'),
  @('^(GEMV|GV|HEAD_Q|MT_STACK)', 'the generation GEMVs and the head', 'yes'),
  @('^(ATTN_|FA_|QWEN_DSPLIT|QWEN_DS_S|QWEN_PS|KV_V4R|ROPE_TAB)', 'attention', 'yes'),
  @('^(GDN_|CONV_GRF)', 'DeltaNet', 'yes'),
  @('^(MOE_|TP_RG_GU|G4_RG_GU|G4_RTILE|NVFP4_FOLD)', 'the experts', 'yes'),
  @('^XHOST', 'the expert cache and its file', 'no'),
  @('^(XCACHE_GB|XRAM_|XBUF|XBUILD_|XCOPY|XPF_MIN|XPLACE|XSTAGE|XTMP_DAYS|XWARM|XLIST_SYNC|ZERO_NO_STREAM|XSPLIT|XALL|XCPU|XDEEP_MIN|XTIER_|XPREDICT)', 'the expert cache and its file', 'no'),
  @('^(TP_|PP_|GPU_ORDER)', 'multi-GPU', 'no'),
  @('^(DIST_KEEP)', 'packaging and setup', 'no'),
  @('^(COPY_|DFL_|DSP_|MTP_|SELFTEST_DRAFT)', 'drafting', 'no'),
  @('^(NPU)', 'the NPU', 'yes'),
  @('^(HOST_CPU|HOST_GEMV)', 'the host CPU', 'yes'),
  @('^(WH_GEMV|WH_Q2|WH_ARSG|WH_RB|WH_FT)', 'the encoders (vision, audio, speech)', 'yes'),
  @('^(VIT_F32|VIT_Q2|VIT_XMX|VIT_ATTN_XMX|ASR_Q2)', 'the encoders (vision, audio, speech)', 'yes'),
  @('^(ASR_|WH_|VIT_|VIS_|MEDIA_)', 'the encoders (vision, audio, speech)', 'no'),
  @('^(FN_|HC_|HCF_|QSA)', 'a model''s own path: Flash Next', 'yes'),
  @('^(G4_)', 'a model''s own path: Gemma 4', 'yes'),
  @('^(DS_)', 'a model''s own path: DeepSeek-V4.1', 'yes'),
  @('^(INK_)', 'a model''s own path: Inkling 2', 'yes'),
  @('^(Q3_)', 'a model''s own path: Qwen3', 'yes'),
  @('^(GPU_MEM_GB|HOST_KEEP_GB|HOST_WEIGHTS_GB|DRIVER_RESERVE_GB|FIT_PARTS|SLOT_BYTES|PROMPT_WARM|WDDM_BUDGET|IGPU_RAM_CHECK)', 'memory and the memory plan', 'no'),
  @('^SYSMAN_VRAM$', 'memory and the memory plan', 'no'),
  @('^PLE_WARM$', 'memory and the memory plan', 'no'),  # (the PLE table into the page cache)
  @('^(BATCH|NO_BATCH|ECOQOS|REPLAY|LOGITS_FULL|ZE_UNORDERED)', 'command submission', 'no'),
  @('^(NO_KCACHE|KCACHE_GB|VCVARS|ZE_KPROPS|GRF$|SPILL_REBUILD$)', 'the kernels'' build and cache', 'no'),  # (GRF: the register-file sweep's test)  # (KCACHE_GB: the kernel cache on disk)
  @('^(DATA_DIR|MODEL_DIRS|JSON_PREFIX|JSON_FREE|JSON_FIRST|TOOL_CONSTRAINT)', 'the server and its files', 'no'),
  @('^(TOOL_PREFIX|HF_RATE|PROMPT_CKPT_GB|PROMPT_LAYERS)', 'the server and its files', 'no')  # (HF_RATE: downloads)
)
# fates no rule gives, from the review of 502ad96 (a fresh reader against the code, 2026-12-01): name without ARC_ ->
# fate. A rerun keeps them; a name here that no program reads any more fails -Check (remove its line)
$hid = "stays hidden: test / log / profile"
$reg = "registry row"
$cat = "catalog + tuner"
$ret = "retire"
$useropt = "stays: a user option"
$diag = "stays: a documented diagnostic"
$overrides = @{
  # (the test tools' and the tests' own; logs)
  AUDIO_PREP = $hid; AUDIO_REPLY = $hid; AUDIO_WAV = $hid; VIS_LM_FORCE = $hid; VIS_EMB = $hid
  VIS_STATE = $hid; VIS_TEXT = $hid; VIS_CTX = $hid
  # (developer tools and diagnostics users are told about (docs/install.md's tools, docs/logging.md): kept as they are,
  #  not settings a user tunes and not dropped)
  AUDIO_EMB = $diag; VIS_LM = $diag; KLIST = $diag; PROF = $diag; WAIT_STATS = $diag
  PROMPT_WARM = $hid; TP_DEVSYNC_WRAP = $hid; GEMM_XW_LANES = $hid; GEMM_XW_TRY = $hid; GEMM_DEFS = $hid
  GDN_FUSE = $hid; INK_FUSE = $hid  # (golden's fusion-off rows)
  GEMV_MT_ROWS = $hid  # (a sweep of the 2-8-row gemv_mt's rows, 2026-12-19)
  FN_KV16 = $hid; QSA_TOPK = $hid; XSPLIT_TP = $hid; XLIST_SYNC = $hid; LOGITS_FULL = $hid; QSA_ALWAYS = $hid
  XMX_TRY = $hid; X16_TRY = $hid; XMX_SPEED = $hid; TP_F16_LIMIT = $hid; GPU_FAULT_TEST = $hid
  FIT_PARTS = $hid; SLOT_BYTES = $hid; MEDIA_PASSES = $hid
  PROMPT_CKPT_GB = $useropt  # (the prompt checkpoints' host RAM, docs/server.md)
  PROMPT_LAYERS = $useropt  # (long prompts layer by layer in the server, docs/server.md)
  XCPU_GGUF = $hid  # (the CPU experts' end-to-end check on an iGPU, which has no RAM tier)
  REPLAY = $hid; REPLAY_PROBE = $hid  # (replay removed 2026-12-05: read only to say once that they are ignored)
  DIST_KEEP = "stays hidden: packaging"
  GRF = $hid  # (the register-file sweep's test: all=128 / all=256, or a kernel's name=128 / 256; never a default)
  # (the failsafes, ZE_KPROPS the spill gate's source, docs/spills.md)
  SELF_CHECK = "stays: the failsafe"; H8_E2E = "stays: the failsafe"; PACK_CHECK = "stays: the failsafe"
  JSON_FREE = "stays: the failsafe"
  JSON_FIRST = "stays: the failsafe"
  EXPERTS_CHECK = "stays: the failsafe"; XBUILD_VERIFY = "stays: the failsafe"; ZE_KPROPS = "stays: the failsafe"
  CHECK_ROUTES = "stays: the failsafe"  # (a debug check of the experts' routing and cache table, docs/gpu-failsafe.md)
  # (engine settings outside the GEMM layer)
  DFL_GAPMAX = $reg; ECOQOS = $reg; VIT_F32 = $reg; WH_Q2 = $reg; XPF_MIN = $reg; XWARM = $reg; DS_KV32 = $reg
  G4_KF16 = $reg; Q3_KF32 = $reg  # (memory: server_catalog.h's estimate key reads them)
  G4_ATT8 = $reg; G4_ONE = $reg; G4_Q2MM = $reg; Q3_Q2 = $reg  # (an accuracy mode; engine_sessions.h's estimate reads them)
  FN_AB32 = $reg; FN_HCBF16 = $reg; HC_Q8EXACT = $reg; FN_RT32 = $reg; HC_F32 = $reg; HEAD_Q = $reg; HEAD_Q4 = $reg; ASR_Q2 = $reg
  VIT_Q2 = $reg; W8_MINS = $reg; INK_RESIDENT = $reg; NPU_DOWN = $reg; NPU_MIN = $reg; NPU_QKV = $reg; NPU_SHARE = $reg
  XCPU_THREADS = $reg; XDEEP_MIN = $reg; XSPLIT = $reg; XALL = $reg; ARG_CACHE = $reg; TP_OVERLAP = $reg
  W8_PARTIAL_GB = $reg; W8_RESIDENT = $reg; TIGHT_SMALL = $reg; HOST_CPU_THREADS = $reg; HOST_CPU_NATIVE = $reg; DS_LM = $reg
  TP_WEIGHTS = $reg; PP_XRAM = $reg  # (#219 Part A: a layer split's isolated 1-GPU contexts, opt-in, Windows' 1x count)
  # (aliases of a user flag)
  ZERO_NO_STREAM = "alias of a user option (--no-stream)"; COPY_DRAFT = "alias of a user option (--copy-draft)"
  # (form choices: catalog entries and a tuner setting)
  DS_ATTN_HPW = $cat; QSA_RT = $cat; FA_ROWS = $cat; FA_GQ = $cat; FA_KB = $cat; FA_SPLIT = $cat; WH_ARSG = $cat
  WH_FT = $cat; WH_RB = $cat; '140T_MIN' = $cat; GEMM_XW_GRF = $cat; X16_GRF = $cat; GEMM_XW_K128 = $cat
  GEMM_XW_SLM = $cat; GEMV_ROWS = $cat; GV_K4 = $cat; GV_SMALL = $cat; GV_SMALL_ANY = $cat; GV4 = $cat
  HOST_GEMV_MB = $cat; G4_RG_GU = $cat; G4_RTILE = $cat; MOE_ASCT = $cat; MOE_RG_MAX = $cat; MOE_RG_NY = $cat
  MOE_G = $cat; FA_FS = $cat; FA_GR = $cat; FA_HL = $cat; FA_QB = $cat; HCF_ROWS = $cat
  GPREP_GRF = "catalog GRF setting, the switch retired"
  # (retired with their old kernels or as aliases)
  CT = $ret; WH_GEMV = $ret; FA_GH = $ret
  DS_ATTN_GH = $ret; DS_ATTN1 = $ret; DS_IX1 = $ret; DS_MIX1 = $ret; CONV_GRF = $ret; RG_IMUL = $ret; NVFP4_FOLD = $ret
  NO_GU_FLT = $ret; NO_QKV_FLT = $ret; NO_QZ_FLT = $ret; NO_QZAB16 = $ret; FN_Q2 = $ret
  INK_STACK = "retire (after the pilot)"
  QSA_DENSE = "retire (an alias of ARC_QSA=0)"; TP_LM = "retire (an alias of ARC_TP_OVERLAP)"
  # (what users set: never hidden or retired)
  NPU = $useropt; LOG_DIR = $useropt; LOG_LEVEL = $useropt; DATA_DIR = $useropt; MODEL_DIRS = $useropt; HF_RATE = $useropt
  DRIVER_RESERVE_GB = $useropt; HOST_KEEP_GB = $useropt; XRAM_GB = $useropt; NO_BATCH = $useropt
  TOOL_CONSTRAINT = $useropt; TOOL_PREFIX = $useropt; VCVARS = $useropt; GPU_ORDER = $useropt
  TP_DEVSYNC = "stays: a user option (docs/multi-gpu.md describes it)"
  SYSMAN_VRAM = "stays: a Linux discrete-GPU escape hatch when a driver's Sysman free-VRAM number is wrong"
}
# (item 7's opt-in forms: each branch's own switches, decided with its check, bit for bit or KL against f32)
$item7 = "decide in item 7: an opt-in form, kept or deleted with its check"
foreach ($k in @("MOE_GU2", "MOE_GU_MC")) { $overrides[$k] = $item7 }  # (fix/moe-gateup-q-spill-r)
# (fix/moe-gateup-q-spill-r: ARC_MOE_GRF=256 reaches the down projection's prompt tiles too, not gate / up alone)
$overrides["MOE_GRF"] = "catalog + tuner (since 2026-12-01 also the down projection's prompt tiles, TM 8 / 16)"
foreach ($k in @("INK_DOWN_TILE")) { $overrides[$k] = $item7 }  # (fix/igpu-moe-down-tile-r)
$overrides["VIT_XMX"] = "B-series on (Qwen images, 2026-12-18); others to measure (KindEntry::vit_xmx)"
$overrides["VIT_ATTN_XMX"] = "B-series on (Qwen images, 2026-12-18); others to measure (KindEntry::vit_attn_xmx)"
$overrides["VIT_XMX_LANES"] = $hid  # (ARC_VIT_XMX=2's lanes, tests)
$overrides["INK_SG"] =
  "3 on Meteor Lake / Arrow Lake without XMX, the B-series and Alchemist (2026-12-16), else opt-in (bit for bit)"
$overrides["INK_DOWN_RG"] = "opt-in (16-lane XMX): a B70 and a B60 to measure, then the default where it wins"
foreach ($k in @("INK_MOE_GEMM", "INK_MOE_GEMM_MIN")) { $overrides[$k] = $item7 }  # (fix/ink-moe-gemm-r)
foreach ($k in @("INK_ATTN_DEC", "INK_ATTN_DEC_CK", "INK_ATTN_DEC_PP")) { $overrides[$k] = $item7 }  # (fix/ink-attn-dec-r)
foreach ($k in @("INK_ATTN_DEC_KB", "INK_ATTN_DEC_SG")) { $overrides[$k] = $item7 }  # (fix/ink-kv-heads, fix/ink-attn-sg32)
foreach ($k in @("INK_CHUNK_AUTO")) { $overrides[$k] = $item7 }  # (fix/ink-igpu-bigchunk)
# (the tests' own switches: a fallback's or a fill's out-of-memory forced, fix/xmx-check-q8, fix/xcache-fill-oom)
foreach ($k in @("XMX_Q8_TEST", "XFILL_OOM_TEST", "MOE_XW8_TEST")) { $overrides[$k] = $hid }
$overrides["INK_ATTN_OWN"] = $hid  # (fix/ink-buf-alias: the attention rows in buffers of their own again, an A/B)
# (feat/gdn-ahead: the DeltaNet's small products made ahead, the B-series' default, opt-in elsewhere)
$overrides["GDN_AHEAD"] = ("on by default on the B-series for Qwen3.5 / 3.6 / 3.8 and Qwen4, whose KL was checked; " +
  "not for Flash Next, not KL-checked (a Pro B60, #121, Qwen4 fast: pp4096 +4.3 %, pp16384 +1.6 %); 0 off; " +
  "opt-in elsewhere (16-lane XMX); not bit for bit")
# (phase2/gdn-conv: the DeltaNet conv in the qkvz GEMV's epilogue, opt-in until measured per GPU kind)
$overrides["GDN_CONV_EPI"] = "opt-in everywhere: slower on Xe-LPG (2026-12-05); the B-series to measure (bit for bit)"
# (phase2/gdn-norm: gated_norm_quant in one token's gdn_recur, opt-in until measured per GPU kind)
$overrides["GDN_NORM_EPI"] = "opt-in everywhere: flat on Xe-LPG (2026-12-07); the B-series to measure (bit for bit)"
# (feat/moe-rg-kq: Q4_K / Q5_K experts through moe_rg, with their mins; KL-checked, opt-in until measured)
$overrides["MOE_RG_KQ"] = "the default on Xe-LPG, Alchemist, the B-series and Xe3-LPG since 2026-12-08, Lunar Lake and the 140T since 2026-12-09 (KL-checked; a 140T +57 %, the laptop +23 %, a B390 +66 %, a 140V +90 % precise pp4096), =0 off; opt-in elsewhere until measured"
# (feat/rgx-kq: a two-pass model's moe_rg passes in one launch; bit for bit, opt-in: slower on Xe-LPG's DP4a)
$overrides["MOE_RG_FOLD"] = (
  "the default on the B-series since 2026-12-08 (bit for bit; a B60 +8 % precise pp4096 on top of XMX) and the " +
  "B390 since 2026-12-16 (+5 %), =0 off; opt-in elsewhere (the laptop's DP4a 2x slower in gate / up)")
$overrides["MOE_RG_TH"] = "opt-in (=8; bit for bit; removes the 32-byte-register kinds' spills with ocloc 26.40, but the laptop 18 % slower): the 140T / A770 owners to measure, then the default where it wins"
$overrides["MTP_AUTO"] = "stays: the server's drafting guard, on by default since 2026-12-10 (a slot drafts only while drafting is faster than plain decoding, measured per slot); =0 drafts at every step, as before"
# (fix/rgx-tiles, item 7 step 1: moe_rg's XMX form in tiles of 32 / 64 slots; bit for bit, opt-in until measured)
$overrides["MOE_RG_TM"] = "opt-in (=32 / =64; 16-lane XMX, bit for bit, 0 scratch messages with ocloc 26.40): the B60 / B70 / B580 / B390 to measure, then the default where it wins"
$overrides["W8SB_UNROLL"] = "the default on the 16-lane kinds since 2026-12-08 (bit for bit; removes decode_w8_sb's private-memory spill there), =0 off; =1 elsewhere to try (the 32-byte-register kinds spill with it in requantized Q4_K)"
$overrides["ROPE_TAB"] = ("the default on Alchemist and the B-series since 2026-12-12 (bit for bit; an A770's 27B " +
  "+2.6 %, a Pro B60's Qwen4 +1.1 %), =0 off; =1 elsewhere to try")
$overrides["PROMPT_GRF"] = ("the default (256) on Alchemist and the 140T since 2026-12-11 (bit for bit, prompts " +
  "only; an A770's W8 decode 52.4 -> 15.9 ms in a 27B 4K prompt, a 140T's 160.9 -> 92.0), =128 off; =256 " +
  "elsewhere to try")

$overrides["MOE_SMALL_GRF"] = "the default (256) on Alchemist since 2026-12-08 and on the 140T's prompt-chunk tiles (its 1-8 token forms at 128 since 2026-12-09: tof06 tg16 +26 %) (bit for bit; removes the per-tile expert forms' spills with driver 26.40), =128 off; =256 elsewhere to try (the laptop's 125H 4 % slower at 128-token chunks)"
$overrides["MOE_Q2F_GRF"] = "the default (fit: 128 for the types that spill nothing there) on Xe-LPG and the 140T since 2026-12-09 (bit for bit; the laptop's IQ4_XS gate / up -9 %), on Lunar Lake too since 2026-12-09 (a 140V's moe_down -18 %), on Alchemist too since 2026-12-10 (an A770's moe_gateup -11 %, #125), =256 off; =fit elsewhere to try (the 140T to confirm in an A B B A)"
$overrides["MOE_RG_GRF"] = "the default (128, the DP4a form) on Lunar Lake since 2026-12-09 (bit for bit; 0 scratch messages at 128, ocloc 26.40 lnl-m; a 140V +13 % precise pp4096), =256 off; =128 elsewhere to try"
$overrides["MOE_Q2_DOWN"] = "opt-in (KL-checked: 0.0057 / 0.0033 prose / code against moe_rg's 0.0035 / 0.0018; the laptop +1.7 % pp4096 inside its drift): the Xe-LPG / 140T owners to measure, then the default where it wins"
# (feat/qsa-fx16: precise QSA's prompt attention in f16 on XMX, kernels/attn_fx16.cl; KL-checked, opt-in until measured)
$overrides["QSA_FX16"] = "opt-in (16-lane XMX; =2 emulated, the laptop's check; KL-checked): the B60 / B70 to measure, then the default where it wins"
$overrides["QSA_FX16_WG"] = "stays with ARC_QSA_FX16: its work-group (token groups of 8 x q heads), for the owners' sweep"
# (feat/hc-w8: Flash Next's prompt mixers as two-pass int8 GEMMs; KL-checked, opt-in until measured)
$overrides["HC_W8"] = "the default on the B-series, Xe3-LPG, Xe-LPG and the 140T since 2026-12-08, Lunar Lake since 2026-12-09, Alchemist since 2026-12-10 (DP4a, KL-checked; a 140V +5.6 % precise pp4096; an A770 +4.7 %, +18.7 % with MOE_Q2_GEMM, #125; a B580's mixers 4x faster, two 125Hs +9-10 % precise pp4096, a 140T +10.9 % with MOE_Q2_GEMM and vb), =0 off; opt-in elsewhere"
$overrides["MOE_Q2_GEMM"] = "on for Xe-LPG and the 140T, Alchemist since 2026-12-10 (an A770 +12.6 %, #125), " +
  "the B-series since 2026-12-16 (a B580 +2.8 %, #123), precise pp4096: Qwen4 precise mode's long chunks' gate / up " +
  "through decode + GEMM, two passes on one decode; K-quant gate / up and every down stay on moe_rg; =0 off, " +
  "=1 on other kinds"
$overrides["MOE_RG_XMX"] = (
  "the default on the B-series since 2026-12-08 and the B390 since 2026-12-16 where moe_rg runs anyway (bit " +
  "for bit; precise pp4096: a B60 +4.5 %, a B390 +15 %), =0 off; in place of decode + GEMM only with =1 (a B70 " +
  "slower so, 2026-11-17)")
$overrides["HC_UPN"] = ("the default since 2026-12-07 with HC_RINV (bit for bit, single tokens; Xe-LPG, " +
  "a B580 and a B390 faster); =0 off")
$overrides["HC_UP_RT"] = ("opt-in everywhere (bit for bit): a verification pass's 2-8-row hc_up1 in one " +
  "token's forms, =1 HC_UPN, =2 also HC_SHAPE; the owners to measure, then the default where it wins")
$overrides["HC_RINV"] = ("the default since 2026-12-07 with HC_UPN (bit for bit; Xe-LPG, a B580 and a " +
  "B390 faster); =0 off")
# (feat/b60-hc: the mixers' shape as constants and the attention combine inside the FFN mixer, opt-in until a B60 measures)
$overrides["HC_UPMIX"] = "the default on Xe-LPG, the 140T, Alchemist and the B-series since 2026-12-15, on Xe3-LPG " +
  "since 2026-12-16 (bit for bit; the laptop +6.8 % fast pp4096, with ARC_HC_CNORM a B390 +25 %, " +
  "a 140T +14.6 %, a B580 +10.8 %, an A770 +4.1 %), =0 off; " +
  "=1 elsewhere to try, then the default where it wins"
$overrides["HC_CNORM"] = "the default for Qwen4 on Xe-LPG, the 140T, Alchemist and the B-series since 2026-12-15, " +
  "on Xe3-LPG since 2026-12-16, where hc_upmix reads the streams (bit for bit; the laptop +12 % fast " +
  "pp4096, +3.9 % precise), =0 off; " +
  "=1 elsewhere to try, then the default where it wins"
$overrides["HC_FLAT"] = "opt-in everywhere (bit for bit): the B60 to measure (hc_down1 / hc_up1 per launch), then the default where it wins"
$overrides["HC_CFUSE"] = "the default since 2026-12-08 (bit for bit, single tokens; a B60 +1.3 %, Xe-LPG +5 %); =0 off"
$overrides["HC_LFUSE"] = "the default since 2026-12-09 (bit for bit, single tokens: the FFN combine inside the next layer's mixer, one launch fewer a layer); =0 off; the owners' --prof-gen A B B A decide per kind"
$overrides["HC_DOWN_WAVE"] = ("the default on the B-series above 1,280 threads since 2026-12-13 (bit for bit, " +
  "single tokens; a B70 +1.1 %), =0 off; =1 elsewhere to try")
$overrides["SPILL_REBUILD"] = "the default since 2026-12-09 (bit for bit: a kernel built at 128 registers that the driver says spills is built again at 256 and that build used, one log line; a kernel that still spills, or was built at 256, then takes its narrower form where zrt::narrow_form lists one, gemm QTYPE 101 -DTP=8 first; not on Xe-LP for the 256 step, under --spill-scan, or where ARC_GRF decides); =0 off; =2 a test: every kernel taken as spilling and both steps used where they build, the logits equal to =0's"
# (phase2/gv-words: plain IQ3_S's GEMV decode reading words, 16-lane GPUs only, opt-in until a B70 / B60 measures it)
$overrides["GV_WORDS"] = "opt-in (16-lane GPUs only, bit for bit): the B70 / B60 / B390 to measure (bench\gemv_probe.ps1's words row)"
# (phase2/gv-sgnmask: the codebook types' sign masks from a local table in gemv_v / gemv_mt_v, opt-in until measured)
$overrides["HC_CNORM_VEC"] = "on on Xe-LPG (the laptop's 125H, Qwen4 4K prompt fast +8.6 %, bit for bit), opt-in " +
  "on the other kinds: the B70 / B60 to measure hc_cnorm, then the default where it wins"
$overrides["HC_CNORM_SLM"] = "opt-in everywhere (bit for bit, with HC_CNORM_VEC; slower on the laptop): the " +
  "B70 / B60 to measure hc_cnorm, then the default where it wins"
$overrides["HC_UPMIX_AHEAD"] = "opt-in everywhere (bit for bit, hc_upmix's stream rows read before its products): " +
  "the B70 / B60 to measure, then the default where it wins"
$overrides["HC_DOWN2"] = "opt-in everywhere (bit for bit, hc_down's two int8 passes in one launch; =2 its XMX form " +
  "emulated, tests): the B70 / B60 to measure, then the default where it wins; the 140T measured it slower (hc_down " +
  "+32 % time, #127): off there"
$overrides["GDN_ROWS"] = "opt-in everywhere (bit for bit, 4 rows a sub-group): the B70 / B60 to measure at 4K / 16K, " +
  "then the default where it wins"
$overrides["MOE_T1_AHEAD"] = "the default on Xe-LPG since 2026-12-19 (bit for bit: one token's expert gate / up " +
  "loop unrolled, Q4_K / Q5_K experts on the vector decoders; the laptop +1.0 % tg); on the B-series for the Q4_K " +
  "matrices alone (a B70's Q4_K gate / up -20 %, its Q5_K down +5 %, #122); =0 off, =1 every type; the A770 to measure"
$overrides["QSA_SCAN"] = "the default on every kind since 2026-12-19 (bit for bit: qsa_select's bins counted in " +
  "runs and found by a scan; the laptop's qsa_select -55 % at 29K, generation +1.7 %); =0 off"
$overrides["HC_UP1_QUANT"] = "the default on Xe-LPG and the B-series since 2026-12-19 (bit for bit: hc_up1 writes a " +
  "token's int8 rows itself, one launch fewer a mixer; the laptop +1.8 % tg, a B70 +1.1 % after 16K, #122), =0 off; " +
  "=1 elsewhere to try (the A770 to measure)"
$overrides["MOE_TILE_AHEAD"] = "the default on the B-series for the per-16 layout's gate / up since 2026-12-19 (bit " +
  "for bit: the lean XMX expert tile reads the next step's activation rows before its DPAS; a B70's kit -5 / -4 %, " +
  "the per-32 gate and the down slower, #122); =1 every lean tile, =0 off"
$overrides["GV_SGNMASK"] = "opt-in everywhere (bit for bit): the A770 / B70 / B60 to measure, then the default where it wins"
$overrides["PLE_WARM"] = "auto (2026-12-19): the PLE table read into the page cache after load where the RAM " +
  "free less the planned growth holds it (bit for bit); =1 always, =0 never"
$overrides["MOE_W8_INLINE"] = "opt-in everywhere (bit for bit, kit C): slower on the laptop and on a B70 at every " +
  "width (+5 / +7 / +29 %, #122); the A770 to measure"
$overrides["MOE_SEG"] = "opt-in everywhere (bit for bit: a layer-major segment's experts' gate / up decoded once " +
  "for its chunks, Qwen4 with every expert on the GPU, ~90 MiB a kept 4K chunk): the B70 to measure at 8K / 16K, " +
  "then the default where it wins and the room allows (not taken with a partial expert cache)"
$overrides["MOE_W8I_WY"] = $hid
# (feat/b60-gemv-forms: the B60's one-token GEMV forms, opt-in until its gemv_probe --shapes table and an A B decide)
# (2026-12-15: the residual's outlier channel kept exact, zero/engine_outch.h; accuracy only, at a cost)
$overrides["OUTCH"] = "opt-in (accuracy only, at a cost; the 27B's KL): the owners' coding task tests decide"
$overrides["GV_DEEP"] = "opt-in everywhere (bit for bit): the B60 to measure (gemv_probe's gvdeep rows), then the default where it wins"
$overrides["GEMV_WIDE"] = "opt-in everywhere (bit for bit): the B60 to measure (gemv_probe's wide rows), then the default where it wins"
$overrides["MT_STACK"] = ("the default on Alchemist since 2026-12-19 (bit for bit: two A770s +2.3-5.5 % with MTP " +
  "on the 35B MoE models, #228); other kinds to measure before default")
# (T035: opt-in two-pass verification activation fusion in gemv_mt, -DQ2F; off by default)
$overrides["GEMV_MT_Q2F"] = ("opt-in everywhere (bit for bit: two-pass verification activations fused in one " +
  "gemv_mt launch; two A770s +5.5-6.6 % Qwen4 precise MTP, 0 spills): other kinds to measure before default")
# (feat/gdn-spec-fuse: a MTP verification pass's GDN gates fused with the conv history saved in the update;
#  bit for bit, opt-in until the owners measure)
$overrides["GDN_SPEC_FUSE"] = ("opt-in everywhere (bit for bit): measured on A770, " +
  "other kinds to measure before default")
# (phase2/attn-plan: the attention plan by hand, zero/gemm/attn_plan.h; the three switches it replaces are its aliases
#  for a release, each with a one-line note, then retired)
$overrides["ATTN_PLAN"] = "catalog + tuner: the attention plan by hand (route,key=value; zero/gemm/attn_plan.h)"
# (feat/kv-v4r: the int8 cache's V rotated per head and stored in 4 bits, opt-in until KL-checked and measured)
$overrides["KV_V4R"] = "opt-in (KL-checked: the int8 cache's V rotated per head and stored in 4 bits): the laptop's KL and A B B A at depth, then the owners"
# (2026-12-10: with ARC_KV_V4R, the last N keys' V also kept as int8 for the decode attention)
$overrides["KV_V4R_WIN"] = "opt-in (KL-checked: with ARC_KV_V4R, the last N keys' V as int8 for the decode attention; the laptop's V4R KL back to the int8 cache's, tg flat at 8K / 32K): the owners' runs at depth, then a default with ARC_KV_V4R"
$overrides["QWEN_PS"] = "alias of ARC_ATTN_PLAN's ps keys (a one-line note); retire after a release"
$overrides["ATTN_FX_WG"] = "alias of ARC_ATTN_PLAN's nt= / nh= (a one-line note); retire after a release"
$overrides["ATTN_FA_GQ"] = "alias of ARC_ATTN_PLAN's gq= (a one-line note); retire after a release"
$overrides["MOE_DN_QIN"] = "alias of ARC_MOE_PLAN's qin= (a one-line note); retire after a release"
# (Phase 1's gate: the model files' products through the shared layer, bit for bit either way; deleted at Phase 4)
$overrides["GEMM_SHARED"] = "retire at Phase 4 (the shared layer's gate, design 6.0a point 2)"
foreach ($k in @("INK_ATTN_PP", "INK_ATTN_PP_TT")) { $overrides[$k] = $item7 }  # (fix/ink-attn-pp-r)
foreach ($k in @("INK_ATTN_PP", "INK_ATTN_PP_TT")) { $overrides[$k] = $item7 }  # (fix/ink-attn-pp-r)
# (Inkling's prompt forms, each kind's default since 2026-12-15)
$overrides["INK_CTRL_TILE"] = "catalog: the kind's (ink_ctrl_rt / ink_ctrl_re); the switch for sweeps"
$overrides["INK_F32SG"] = "catalog: the kind's (ink_f32sg); retire with ink_mm_f32_sg's prompt form"
# (design-step-waits step 1: ARC_XCPU's rows by the copy kernel, opt-in until a B60 / B70's hashes; the Researcher)
$overrides["XCPU_KCOPY"] = "decide after the owners' check: the default once a B60 / B70 hashes it equal to =0"
# (issue #133: the RAM tier as the GPU cache's complement, the default since 2026-12-04; =0 the old tier)
$overrides["XHOST"] = "opt-in everywhere (bit for bit): an A770 +13 % tg at 72 % cached, a B60 flat; " +
  "more owners to measure, then a default where it wins"
$overrides["XTIER_COMP"] = "the default since 2026-12-04 (three owners: the SSD's reads 815 -> 215, 62.3 -> 20.7, 196.5 -> 132.3 GB); =0 the old tier"
$overrides["XTIER_SCAN"] = "the default since 2026-12-09 with XTIER_COMP (#123: a full tier evicts nothing on prompt chunks; bench/xtrace_sim -41 % SSD reads at 85 % cache + tier); =0 evicts on prompts too: a B580 owner's run to confirm"
# (phase2/xmiss: the streamed MoE read-ahead in one-token steps, opt-in, qwen35moe only; =stats the diagnostic)
$overrides["XPREDICT"] = "opt-in everywhere (qwen35moe only, an allow-list; =stats any standard-router MoE): a B580 / B60 with the RAM tier full to measure"
$overrides["XPREDICT_MIN"] = "stays with ARC_XPREDICT: its engage threshold (misses a token over the last 8 tokens)"
$overrides["XPREDICT_BATCH"] = "stays with ARC_XPREDICT: records a read-ahead batch (2)"
$overrides["INK_O_CONV"] = "the default on Alchemist since 2026-12-15 (bit for bit, single tokens; an A770 +0.7 %), " +
  "=0 off; =1 elsewhere to try (a Pro B60 flat)"
$overrides["ZE_UNORDERED"] = "opt-in everywhere (bit for bit; Inkling 2 tg128 +5.0 % on an A770, +3.5 % on a " +
  "Pro B60; ARC_BATCH off with it): the default once more models have launch groups"
$rows = New-Object System.Collections.ArrayList
$none = 0
$guard = @()  # (a switch users set whose fate would drop it)
$stale = @($overrides.Keys | Where-Object { $names -notcontains "ARC_$_" } | Sort-Object)
foreach ($n in ($names | Sort-Object)) {
  $s = $n.Substring(4)
  $hit = $null
  foreach ($r in $rules) { if ($s -match $r[0]) { $hit = $r; break } }
  $kind = $(if ($hit) { $hit[1] } else { "**none**" })
  $steers = $(if ($hit) { $hit[2] } else { "-" })
  if (-not $hit) { $none++ }
  $lists = @()
  if ($user.ContainsKey($n)) { $lists += "user" }
  if ($best.ContainsKey($n)) { $lists += "best" }
  if ($sweep.ContainsKey($n)) { $lists += "sweep" }
  if ($kindL.ContainsKey($n)) { $lists += "kind" }
  if ($userdoc.ContainsKey($n)) { $lists += "userdoc" }
  if ($testL.ContainsKey($n)) { $lists += "test" }
  if (-not $lists.Count -and $docs.ContainsKey($n)) { $lists += "docs" }
  $ls = $(if ($lists.Count) { $lists -join "," } else { "none" })
  $fate = $(
    if ($overrides.ContainsKey($s)) { $overrides[$s] }
    elseif ($kind -eq "the failsafe") { "stays: the failsafe" }
    elseif ($kind -eq "tests" -or $kind -like "logs*") { $hid }
    elseif ($user.ContainsKey($n)) { $useropt }
    elseif ($steers -eq "yes" -and ($sweep.ContainsKey($n) -or $kindL.ContainsKey($n) -or $best.ContainsKey($n))) { $cat }
    elseif ($steers -eq "yes" -and $ls -ne "none") { "decide in Phase 1" }
    elseif ($ls -eq "test") { $hid }  # (named only by the tests' and benches' own runs)
    elseif ($ls -ne "none") { $reg }
    else { "decide: named nowhere" })
  # (the guard: a switch in options.tsv, best-setups or a page users read is never dropped)
  if (($user.ContainsKey($n) -or $best.ContainsKey($n) -or $userdoc.ContainsKey($n)) -and $fate -match '^(stays hidden|retire)') { $guard += "$n ($fate)" }
  [void]$rows.Add("$n`t$kind`t$steers`t$ls`t$fate")
}
$text = "# scripts/switches.tsv: every ARC_* switch with its kind and fate (written by scripts\gen-switch-registry.ps1; do not`n" +
        "# edit, run it again; its header says what each column means). The registry's first step (design 6.0a point 2).`n" +
        "switch`tkind`tsteers`tlists`tfate`n" + (($rows | ForEach-Object { $_ }) -join "`n") + "`n"
foreach ($g in $guard) { Write-Host "gen-switch-registry: users set ${g}: give it a kept fate (an override)" }
foreach ($x in $stale) { Write-Host "gen-switch-registry: override ARC_$x names a switch no program reads: remove it" }
if ($Check) {
  $cur = $(if (Test-Path $Out) { [IO.File]::ReadAllText((Resolve-Path $Out).Path) } else { "" })
  if ($none) { Write-Host "gen-switch-registry: $none switch(es) with no kind: add a rule" }
  if ($cur -ne $text) { Write-Host "gen-switch-registry: $Out is not current: run scripts\gen-switch-registry.ps1"; exit 1 }
  if ($none -or $guard.Count -or $stale.Count) { exit 1 }
  Write-Host "gen-switch-registry: $Out is current ($($rows.Count) switches)"
  exit 0
}
[IO.File]::WriteAllText((Join-Path $root $Out), $text, $utf8)
$fates = $rows | ForEach-Object { ($_ -split "`t")[4] } | Group-Object | Sort-Object Count -Descending | ForEach-Object { "$($_.Count) $($_.Name)" }
Write-Host "gen-switch-registry: $($rows.Count) switches, $none with no kind; $($fates -join '; ')"
