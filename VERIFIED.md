# Test Results — Bare CUDA Arc v0

**Project:** Bare CUDA Arc (repo `bare-cuda-arc`) · **Date:** 2026-11-07 ·
**All measurements taken this session, live, on the build host.**

**Build host:** Apple M4 Mac mini, macOS 26.6 — LLVM 23.1.5 (`opt`),
SPIRV-LLVM-Translator 23.1.3 (`llvm-spirv`), SPIRV-Tools 1.4.363.0
(`spirv-val` / `spirv-dis`). **No Intel GPU was present** — by design: the
v0 lane is hardware-free; the live gate (`scripts/verify_arc.sh`) arms on
the Arc host.

## 1. Scanner: real nvcc 12.4 fatbin → FULLY PORTABLE v0

Input: `fixtures/vectorAdd.real.fatbin` — the genuine CUDA 12.4 nvcc
fatbin shared across the Bare CUDA family's verified records.

```
fatbin containers: 1 · PTX: 1,034 bytes decoded · kernels: 1
distinct opcodes: 12 · hits: 22
feasibility vs target 'arc-a770': 22/22 hits in v0 profile — FULLY PORTABLE v0
```

Each opcode carries its SPIR-V mapping in the feasibility profile
(`OpGlobalInvocationId`, `OpLoad`/`OpStore` CrossWorkgroup, `OpFAdd`, …).

## 2. Translator + optimizer

- Fixture kernel translated (exit 0); IR passed `opt` module verification.
- `opt -O2` promoted **all** register slots (allocas after optimization: 0).
- Kernel emits as `define spir_kernel void @…` with the `_ntid_x`
  blockDim-as-data argument and `ptr addrspace(1)` global params.

## 3. SPIR-V artifacts: three Arc profiles, Khronos-validated

| Target | GPU | Env | Validation | Size |
|---|---|---|---|---|
| `arc-a770` | Arc A770 16GB (Xe-HPG) | `spv1.5` | Kernel cap + entry + symbol + OpenCL.std + CrossWorkgroup, spirv-val clean | 1,532 B |
| `arc-b580` | Arc B580 12GB (Xe2-HPG) | `spv1.5` | identical structural proof | 1,532 B |
| `flex-170` | Flex 170 (Xe-HPG server) | `spv1.5` | identical structural proof | 1,532 B |

Structural spot-checks: `get_global_id` work-item builtin present,
CrossWorkgroup storage class referenced. Round-trip proof:
`llvm-spirv -r` reverse-translates the binary back to LLVM IR.

## 4. Honesty contract

- Crafted kernel with `shfl.idx.b32` → **exit 2**, opcode named on stderr.
- Unknown kernel name → exit 1.
- Validator negative-tested: rejects a non-SPIR-V file.

## 5. Compression coverage

LZ4 (real fatbin) · zstd · deflate · raw-PTX passthrough — all decoded and
censused (same proven decoder family as the Metal/ROCm siblings).

## 6. Harness record

`make test` → **27/27 green**, builds `-Wall -Wextra -Werror` clean.
`make doctor` → PASS.

## 7. What is NOT verified yet (honest residual)

- **No kernel has executed on Intel hardware yet.** v0's claim ends at
  validated-SPIR-V level. The live gate detects the Arc host
  (intel-compute-runtime + clinfo) and will run the
  `clCreateProgramWithIL`/launch suite as ROADMAP phase 2.
- OpenCL builtins are SPIR 1.2-convention imports (roundtrip-proven);
  OpenCL.std ExtInst mapping is a phase-2 refinement.
- Profiled-not-lowered: `shfl`, `bar.sync`, `atom.add.u32`, `selp` — named
  by the scanner, refused by the translator.

**Reproduce:** `make doctor && make test` (hardware-free), `make aot-all`
(all three profiles), `scripts/verify_arc.sh` (arms on the Arc host).

## 8. 2026-12-10 — first execution: suite 1 on Intel's OpenCL runtime (CPU device), Iris Xe pending

**Not the GPU hardware gate.** Functional pre-check on Intel's own OpenCL CPU runtime (`intel-opencl-rt`
2026.2.1 + `intel-cmplr-lib-rt`, Intel EULA for Developer Tools — test-only on the compute host, never shipped),
OpenCL 3.1, accepts SPIR-V 1.0-1.4, `cl_intel_subgroups`. Host: AMD Threadripper PRO 9965WX (bb23).
Command: `python tools/cl_host.py run --device cpu --spv hw/iris-xe/vectorAdd.spv --prefix-spv hw/iris-xe/vectorAdd_prefix.spv`.

| Launch / control | Result |
|---|---|
| PASS: N = 1,000,003 over 3,907 work-groups of 256, every element vs CPU truth | **0 mismatches** |
| R1 one corrupted element (checker can fail) | exactly 1 mismatch |
| R2 `_ntid_x` = 2 x work-group size | 499,968 mismatches |
| R3 truncated SPIR-V | rejected (the runtime aborts the process; built in a child, exit -6) |
| R4 same translator with ONLY `%tid.x` -> global id (the 98a1b0d bug, isolated) | **499,968 mismatches** |
| A1 receipts | valid for every launch |

Two translator defects found and fixed on the way (both invisible to the hardware-free lane):
1. `%tid.x` lowered to `get_global_id` (double-counted the block offset on multi-block launches) -> now
   `LocalInvocationId`.
2. Work-item builtins declared 32-bit under `Physical64` (a `v3uint` BuiltIn) and imported as functions -> Intel's
   compiler crashed ("Cannot emit physreg copy" / ISel). Now declared `size_t` (i64, narrowed to the 32-bit PTX
   register) with OpenCL 2.0 module identity, so llvm-spirv emits real `BuiltIn LocalInvocationId/WorkgroupId`
   (64-bit). A hand-written and a clang-produced kernel confirmed the runtime itself was sound.
The Iris Xe GPU run (`--device gpu`) remains the hardware gate and is not claimed here.

## 9. 2026-12-10 — the Bare CUDA Metal suite set, translated and executing on Intel's OpenCL runtime (CPU device)

**Not the GPU hardware gate** (same Intel CPU OpenCL runtime as §8; Iris Xe run pending). `python tools/cl_suites.py
--device cpu`: every suite launches translated CUDA kernels (`hw/suites/`, `scripts/build_suites.sh`) through the
vendor OpenCL API and checks EVERY output element against CPU truth.

| Suite | Proves | Result |
|---|---|---|
| `launch` | cached program, buffer rebind across launches | 2 x 1024/1024 |
| `realfat` | real CUDA 12.4 nvcc fatbin (LZ4 PTX) -> `arcscan --emit-ptx` -> translator -> launch | 1024/1024 |
| `compress` | zstd and deflate fatbin entries | 2 x 1024/1024 |
| `multi` | two kernels from ONE module, f32 scalar binding, cached relaunch | 3 x 1024/1024 |
| `loop` | grid-stride loop, `%nctaid.x` | 1024 by 512 threads x 2 iterations |
| `reduce` | `__shared__` tree reduction + `bar.sync` -> **32896 exactly**; `atom.global.add.u32` x 128 -> **128** | exact |
| `pool` | two `__shared__` arrays pooled in one workgroup allocation | `{in[0], 2*in[31]}` |
| `shfl` | ISA-exact shuffles (PTX 9.7.10.6): butterfly warp-sum, inclusive scan (`up` + `d|p` predicate + `@p` adds), `selp.u64` address math | 0 mismatches, 3 x 256 lanes |
| `simd` | `shfl.idx` lane-0 broadcast; `selp.f32` with a `0f00000000` immediate | 0 mismatches, 2 x 256 lanes |
| `stream` | non-blocking enqueue + event wait, GPU-timestamp elapsed time | 1,048,576/1,048,576, 0.61 ms |
| `isa_cache` | device binary from `CL_PROGRAM_BINARIES`, reloaded with `clCreateProgramWithBinary` | identical results; 0.68 ms load vs 14.2 ms SPIR-V build |

**11/11 suites pass.** Shuffles run on Intel sub-groups pinned to size 32 (`ExecutionMode SubgroupSize 32`,
`SPV_INTEL_subgroups`), one CUDA warp per sub-group.

Defect found by execution (invisible to validation): the barrier and shuffles were not `convergent`, so `opt -O2`
jump-threading duplicated `__syncthreads` into divergent paths (17 barrier calls instead of 9) and the reduction
returned garbage; an unoptimised build returned 32896. Fixed: barrier, shuffles and the kernel carry
`convergent nounwind`, as clang marks every OpenCL function.

## 10. 2026-12-10 — bitwise A/B against NVIDIA: 11/11 cases identical, Quadro RTX 8000 vs Intel OpenCL

`tools/ab_run.py`: the SAME PTX and the SAME inputs (non-integer random floats from per-case seeds, so rounding and
evaluation order would show) run (A) natively on a **Quadro RTX 8000** through the CUDA driver API (libcuda,
`cuModuleLoadData` of the PTX, CUDA 13.2 driver 595.84) and (B) through the translated SPIR-V on Intel's OpenCL
runtime (CPU device — Iris Xe GPU pending). Every output word compared.

| Case | Words | sha256:16 (both sides) |
|---|---|---|
| vectorAdd, N = 1,000,003 | 1,000,003 | `fd59ac23a05b9c70` |
| scale (f32 param) | 4,096 | `03cca70fb85ca456` |
| scaleLoop (grid-stride) | 4,096 | `295ac685ab519cac` |
| blockSum (`__shared__` tree reduction, random floats) | 1 | `8b100322a8cf9d45` |
| atomicCount | 1 | `50c8ba3a6170f0a2` |
| dualSum (two pooled `__shared__` arrays) | 2 | `9d303cd921bc43e0` |
| warpSum (butterfly shuffles, random floats) | 1,024 | `3a9f1e9450e7b023` |
| warpScan (`shfl.up` + `d\|p` + `@p` adds) | 1,024 | `df2f5d902d98c823` |
| sel64Off (`selp.u64` address math) | 1,024 | `bec4e3ac7b675365` |
| shflTest (`shfl.idx` broadcast) | 1,024 | `4e2aa203eb4fc1e0` |
| selpTest (`selp.f32` immediate) | 1,024 | `72e085e736e6e8f0` |

**ALL BITWISE IDENTICAL** (`python tools/ab_run.py compare`). Records: `evidence/ab_rtx8000_20261210.json`,
`evidence/ab_intel_cpu_runtime_20261210.json`. NVIDIA side loads each fixture through `nv_normalise` (tested by
`test/test_ab_normalise.py`): cuobjdump dump headers dropped; `.target` -> `sm_75`; pre-Volta `shfl` -> `shfl.sync`
full mask; and two hand-authored-fixture defects made valid without changing values (`add.s64` with a 32-bit
register holding an immediate; `.reg %r<6>` used up to `%r6`). The Intel side translates the ORIGINAL fixtures.

## 11. 2026-12-10 — GEMM: an nvcc-compiled CUDA SGEMM kernel, translated, bitwise equal to the RTX 8000

`cuda/sgemm.cu` (16x16 `__shared__` tiled SGEMM, `__syncthreads`, `fmaf`) compiled by **nvcc 13.0 -O3 -arch=sm_75**
(`fixtures/suites/sgemm.ptx`, real compiler output: `div.u32`, `bfi.b32`, 32 `ld.shared.f32`, 16 `fma.rn.f32`, tab-
indented params — each handled by the translator). 512 x 512 x 512, seeded inputs in [-1, 1]:

| Arm | sum(C) | max abs err vs float64 | max rel err |
|---|---|---|---|
| float64 truth (numpy) | 2982.739709 | — | — |
| the PTX on Quadro RTX 8000 (CUDA driver API) | 2982.739740 | 3.127e-05 | 1.386e-05 |
| **translated SPIR-V on Intel OpenCL (CPU device)** | **2982.739740** | **3.127e-05** | **1.386e-05** |
| NVIDIA cuBLAS fp32 (torch, TF32 off) on RTX 8000 | 2982.739948 | 1.946e-05 | 1.362e-05 |

RTX 8000 vs Intel: **262,144 / 262,144 words bitwise identical** (sha256:16 `871f1d45daf23fbf`). The kernel itself
runs on Intel — no vendor BLAS substitution — and is as accurate as cuBLAS. `cl_suites gemm` (128^3) checks every
element vs float64 (max rel 2.9e-6). Records updated in `evidence/` (12 cases). Iris Xe GPU run pending.

## 12. 2026-12-10 — libcuda_arc: the CUDA driver API on Intel; ONE binary, NVIDIA and Intel, identical outputs

`shim/libcuda_arc.c` builds as `libcuda.so.1` (soname; `make shim`, -Werror clean, 36 driver-API exports incl. `_v2`
symbols). `test/shim_suite.c` is an ordinary driver-API program compiled against NVIDIA's `<cuda.h>` (CUDA 13.0) and
linked against `libcuda.so.1`. The **same executable** (sha256:16 `e48df3ca81b45728`) ran twice; only the loader path
differed:

| Output | Quadro RTX 8000 (NVIDIA libcuda) | Intel (libcuda_arc; Intel CPU OpenCL runtime) |
|---|---|---|
| vadd, 1,000,003 elements, 3,907 blocks | `484a2c48328c1d9e` | `484a2c48328c1d9e` |
| scale, grid-stride, f32 argument | `af2f623de74a4372` | `af2f623de74a4372` |
| block_reduce, `__shared__` + `__syncthreads` | `d6bf3cfbecf288fe` | `d6bf3cfbecf288fe` |
| warp_sum, `__shfl_xor_sync` | `d20b8a4cb6144603` | `d20b8a4cb6144603` |
| count, `atomicAdd` x 16,384 | `5bb306a1c0a1dbf3` | `5bb306a1c0a1dbf3` |

Both runs: every check exact against a CPU replay of the same operation order; stream launch + `cuEventElapsedTime`
> 0. Intel-only honesty checks: an image with no AOT SPIR-V -> `CUDA_ERROR_NOT_SUPPORTED` (kernels are never
translated at run time); a 2-D grid -> `CUDA_ERROR_NOT_SUPPORTED`. Kernels: `cuda/shim_kernels.cu` (nvcc 13.0 -O3,
sm_75), AOT via `scripts/build_shim_registry.sh` (registry keyed by sha256 of the exact module image). Device memory is
OpenCL coarse-grain SVM, so CUdeviceptr values are real device addresses. Record: `evidence/shim_same_binary_20261210.txt`.
The Iris Xe GPU run (`CUDA_ARC_DEVICE=gpu`, Windows build of the shim) is pending.

## 13. 2026-12-10 — complete suite record (13/13) incl. the GPU-clock performance gate, Intel OpenCL CPU device

`python tools/cl_suites.py --device cpu`: **13/13 suites pass** — launch, realfat, compress, multi, loop, reduce, pool,
shfl, simd, stream, isa_cache, gemm, perf (`evidence/suites_intel_cpu_runtime_20261210.json`).
`perf` (family F5 gate, device timestamps, median of 30, N = 16,777,216): translated vectorAdd 3.018 ms vs the
hand-written native-quality baseline (`test/perf_baseline.ll`, now size_t builtins + OpenCL identity so Intel's
compiler accepts it) 2.888 ms -> **ratio 1.045x** (gate <= 2.0; an earlier run measured 1.098x). This is the CPU
device; the Iris Xe GPU-clock ratio is the number that compares with Bare CUDA Metal's 1.446x and is pending.

## 14. 2026-12-10 — Windows build of libcuda_arc: nvcuda.dll + an unmodified driver-API .exe (BUILT; NOT YET RUN)

`scripts/build_shim_win.sh` (MinGW-w64 cross-compile on the Linux host; the Windows machine needs no compiler) builds
`hw/shim/win/nvcuda.dll` (sha256:16 `9c96799272919084`) and `hw/shim/win/shim_suite.exe` (sha256:16 `ecf494d736769c04`,
`test/shim_suite.c` against NVIDIA's CUDA 13.0 `cuda.h`, linked to `nvcuda.dll` as every Windows CUDA program is).
Both -Werror clean. The shim now loads the OpenCL ICD loader at run time (`OpenCL.dll` / `libOpenCL.so.1`) instead of
linking it, accepts `\`-separated and drive-letter registry paths, and tolerates CRLF registry lines; `.gitattributes`
keeps PTX/registry bytes exact (the registry key is sha256 of the exact image). DLL imports: KERNEL32, msvcrt only.
Exports: 37, identical to the Linux `libcuda.so.1` export list.
Regression of the run-time-load change on Linux: the same `shim_suite` program through the rebuilt `libcuda.so.1` on the
Intel CPU OpenCL runtime prints the SAME five output hashes as section 12 (`484a2c48…` `af2f623d…` `d6bf3cfb…`
`d20b8a4c…` `5bb306a1…`), PASS, 0 failures, both honesty refusals intact.
**Not yet executed on Windows** (no Windows host or Wine on the build machine): the Iris Xe run is
`hw\shim\win\run_shim_suite.cmd gpu`; it passes only if it prints `SHIM SUITE: PASS` and the same five hashes.

## 15. 2026-12-10 — FIRST EXECUTION ON INTEL HARDWARE: Iris Xe GPU, suite 1 via Level Zero (laptop record)

**Host:** LINKBOX laptop — Windows 11 Pro build 26300, i5-1135G7 (4 cores,
40 GB RAM), Intel Iris Xe Graphics (Gen12LP, Tiger Lake), driver
32.0.101.7085, OpenCL 3.0 NEO / Level Zero (ze_loader 1.6.34728). Integrated;
no dedicated VRAM (shared-memory budget 18.22 GiB reported; max single
allocation 4 GiB; 20 GiB total residency verified via cumulative 1 GiB
blocks — separate MODEL_ADAPTATION-17 probe).

**Device probe (pyopencl, same driver):** CL_DEVICE_IL_VERSION = SPIR-V_1.5
(highest accepted; target env spv1.5 recorded in targets/iris-xe.mk — QUERIED,
not assumed from the Arc profiles), CL_DEVICE_MAX_COMPUTE_UNITS = 80,
subgroup sizes 8/16/32, cl_khr_il_program + cl_intel_subgroups present,
fp16 yes / fp64 no.

**Lane that executed:** the AOT lane ran on Linux (bb23, Ubuntu 26.04,
LLVM 21.1.8 opt, llvm-spirv-21, SPIRV-Tools v2026.1, mingw-w64 GCC 13 for
the Windows host binary); the .spv + suite1_l0_win.exe were shipped to the
laptop and executed through Intel's Level Zero loader (LoadLibrary on
ze_loader.dll — the vendor-shipped loader, no SDK).

**Three driver findings this session (all real, all worked around in-repo):**

1. NEO's OpenCL ICD path does NOT bind imported SPIR-V builtin VARIABLES for
   clCreateProgramWithIL programs (build succeeds; builtins read garbage ->
   the kernel's guard skips every store; observed via a constant-store probe:
   out[0] stayed 0.0). Source-built kernels on the same host work — the
   limitation is specific to the IL import path.
2. NEO's OpenCL ICD path REJECTS the TS1 imported builtin FUNCTION form
   (clBuildProgram err -11 with an empty log; L0 zeKernelCreate returns
   ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED).
3. Level Zero path: imported builtin VARIABLES as v3uint read as garbage;
   the SAME builtins as v3ulong (64-bit — the spir64-native width clang
   emits) are bound correctly by IGC. Translator now emits 64-bit builtin
   calls (get_local_id/get_group_id i64 variants + trunc to i32).

**Translator correctness fix found BY the milestone:** %tid.x (CUDA
threadIdx — per-work-group LOCAL id) was mapped to get_global_id, double-
counting the group offset. Never caught before because nothing had ever
executed. Now maps to get_local_id.

**Suite 1 results (host/suite1_l0_win.exe, N=1000, work-group 64, grid 16 —
N deliberately not a multiple of the work-group size; seeded LCG inputs;
element-by-element compare vs CPU fp32 truth):**

| gate | result |
|---|---|
| positive: all elements match | **PASS — 0 mismatches** |
| kernel GPU time | 0.20–0.65 ms (device clock ticks recorded in receipts) |
| red-1: host corrupts one output | checker reports **exactly 1 mismatch** — DETECTED |
| red-2: wrong _ntid_x (32) | **455 visible mismatches** — never a silent pass |
| red-3: invalid .spv | driver rejects at module create: stderr "InvalidModule: invalid magic number" — DETECTED |

Provenance receipts (A1 JSON lines, one per launch) recorded with device,
kernel, grid, block, artifact sha256 (16), status and mismatch count —
see the receipts in this session's run log and the runner
(host/suite1_l0_win.exe + scripts/verify_arc.sh).

**Also green this session:** the hardware-free harness on Linux —
`make test` = 32/32 checks (was 27/27 on the Mac; grew by the iris-xe
profile check and Linux portability fixes: overridable LLVM_BIN/SPIRV_T/
zstd paths, honest isa-cache PENDING on OpenCL-SDK-less hosts).

**Honest residual (updated):**

- Suite 1 covers ONE vectorAdd-class kernel executed via Level Zero.
- The OpenCL ICD path (clCreateProgramWithIL) remains UNUSABLE for IL with
  imported builtin variables on this driver — recorded above as findings 1-2.
- Everything previously listed as not-yet-lowered stays as listed.

**Reproduce (live gate):** `scripts/verify_arc.sh` on the laptop (Windows +
build/iris-xe/{vectorAdd.spv,suite1_l0_win.exe}) — runs suite 1 including
the three red controls; on hardware-free Linux hosts it reports PENDING.

---

Reproduce:** `make doctor && make test` (hardware-free), `make aot-all`
(all three profiles), `scripts/verify_arc.sh` (arms on the Arc host).

**Reviewer note (model_adaptation-lane, 2026-12-10T04:4xZ, after merge 971715e).** This section was written on the
laptop clone *before* it merged origin/main (its diverged 670a3c5 lineage). Read it with these corrections:
- "Translator now emits 64-bit builtin calls (get_local_id/get_group_id i64 + trunc)" describes the laptop lineage.
  main emits 64-bit SPIR-V builtin VARIABLES (`__spirv_BuiltInLocalInvocationId` / `WorkgroupId`, Import linkage, then
  trunc) -- the same form clang + llvm-spirv emit for ordinary OpenCL C (checked: `clang -cc1 -triple spir64` +
  `llvm-spirv`, identical decorations). Finding 3 above says 64-bit builtin variables bind correctly on Level Zero.
- Findings 1-2 (the OpenCL ICD path) were observed on the laptop lineage. Whether main's SPIR-V runs through
  `clCreateProgramWithIL` on this driver is UNTESTED; cl_suites.py, ab_run.py and libcuda_arc (nvcuda.dll) all use
  that path, so the Iris Xe gate (KP MODEL_ADAPTATION-18) decides it. If it fails, the remedy is a Level Zero
  backend for those tools, not a different SPIR-V form.
- SPIR-V cap: raised to the device's 1.5 in section 16 (artifacts now SPIR-V 1.4), re-verified on Intel's runtime.
- "make test = 32/32" was the laptop lineage's count; main's harness is 54/54 at 971715e + this fix.
- Suite 1 here is N = 1000 over 16 work-groups (multi-group, so it exercises the threadIdx fix), not the 1,000,003
  of tools/cl_host.py; the pre-fix (R4) control was not run on the GPU -- now wired into both GPU paths (section 16).

## 16. 2026-12-10 — SPIR-V cap raised to the device's 1.5; pre-fix control (R4) wired into the GPU gate

**Cap.** `targets/iris-xe.mk` `TARGET_SPIRV_MAX` is now 1.5 (the laptop probe read `CL_DEVICE_IL_VERSION` SPIR-V_1.5,
section 15) and is the single source for every build script and `spirv-val --target-env`
(`build_suites.sh`, `build_shim_registry.sh`, `build_iris_hw_bundle.sh`; manifests record it). Measured, not assumed:
with the higher cap llvm-spirv emits **SPIR-V 1.4** for 16 of 19 artifacts (was 1.0/1.1), so every artifact changed
and everything was re-run on Intel's OpenCL runtime (bb23 CPU device, which accepts SPIR-V 1.0-1.4):
- suite 1 (`cl_host.py run`, N = 1,000,003, 3,907 groups): 0 mismatches; R1 exactly 1; R2 499,968; R3 rejected;
  R4 pre-fix artifact 499,968 mismatches -> PASS (`evidence/suite1_intel_cpu_runtime_spv14_20261210.json`)
- `cl_suites.py`: 13/13 PASS, perf ratio 1.073x (`evidence/suites_intel_cpu_runtime_spv14_20261210.json`)
- bitwise A/B vs the Quadro RTX 8000 record: **12/12 cases identical**, incl. SGEMM 512^3
  (`evidence/ab_intel_cpu_runtime_spv14_20261210.json`)
- `shim_suite` through `libcuda_arc`: PASS, the same five output hashes as section 12 (registry key unchanged).

**R3 widened (found by this rebuild).** With 1.4 modules Intel's CPU runtime *builds* a half-truncated module
(rc 0) but exposes no kernel (`clCreateKernel` -46); with the 1.0/1.1 modules it aborted at build. R3 now counts a
refusal at build, a process abort, or no creatable kernel as "rejected", and carries a control: the same probe must
ACCEPT the intact module (`control_intact_accepted`), so R3 cannot be a constant.

**R4 on the GPU.** The pre-fix build script had silently stopped applying (its patch targeted a translator form that
no longer exists; `build_iris_hw_bundle.sh` exited 1). Repaired: the patch swaps only `%tid.x` to `get_global_id`
(verified: fixed artifact 0 GlobalInvocationId / 7 LocalInvocationId refs, pre-fix 7 / 0). Both GPU paths now run it:
`cl_host.py run --prefix-spv hw/iris-xe/vectorAdd_prefix.spv` (OpenCL) and `scripts/verify_arc.sh` red-4 (Level Zero:
the pre-fix artifact must print `SUITE1 FAIL: <n>=1+ mismatches`).
**Not yet executed on the Iris Xe:** the 1.4 artifacts and red-4 on the GPU are part of the pending laptop gate.


## 17. 2026-12-10 — Iris Xe GPU: full parity gate GREEN (independently re-checked from committed evidence)

Run on the laptop's **Intel Iris Xe** (i5-1135G7, driver 32.0.101.7085, OpenCL 3.0 NEO, `CL_DEVICE_IL_VERSION`
SPIR-V 1.0-1.5) by the Windows-side seat; raw files committed by it (08c9d52, c1c710d); every number below was
re-derived from those files by model_adaptation-lane, not copied from its message.

| Gate (GPU) | 971715e (SPIR-V 1.0/1.1) | de726db (SPIR-V 1.4, cap 1.5) |
|---|---|---|
| bitwise A/B vs the Quadro RTX 8000 record (12 cases incl. SGEMM 512^3) | **12/12 identical** | **12/12 identical** |
| on-device suites (`cl_suites.py --device gpu`) | 13/13 PASS | 13/13 PASS |
| perf gate, translated vs hand-written native (device clocks) | **1.002x** | **0.999x** (Bare CUDA Metal: 1.446x) |
| suite 1, N = 1,000,003 over 3,907 groups | — | 0 mismatches; R1 = 1; R2 = 499,968; R3 rejected at kernel creation (-46) with the intact-module control accepted; **R4 pre-fix = 499,968 mismatches** |

Files: `evidence/{ab,suites}_iris_xe_gpu_{971715e,de726db}_20261210.json`,
`evidence/suite1_l0_iris_xe_gpu_de726db_20261210.json` (despite the name, this is the OpenCL `cl_host.py` record),
`evidence/receipts_iris_xe_gpu_de726db_20261210.jsonl`. The Iris Xe driver, like Intel's CPU runtime, builds a
truncated 1.4 module and refuses only at kernel creation, so the section-16 R3 widening was required on the GPU too.
**Relayed, no committed file (attributed to the Windows seat, msgs 642d884e / d69631f3):** `run_shim_suite.cmd gpu`
-> `SHIM SUITE: PASS`, the same five output hashes as the RTX 8000 (the unmodified CUDA program through
`nvcuda.dll`); `scripts/verify_arc.sh` Level Zero suite 1 GREEN with red-1..red-4 detected (red-4: 488 mismatches).

## 18. 2026-12-10 — milestone 1 toward llama.cpp's CUDA backend: struct params, local memory, 2-D, conversions

Translator (`translator/ptx2llvm.c`) gains: by-value struct parameters (`.param .align A .b8 NAME[N]` -> SPIR-V
`ByVal` argument, read by `ld.param` at any `[NAME+off]` and width); one general load/store path (global / shared /
local / generic / param spaces, 8-64-bit and f16/bf16 bits, `.v2/.v4`, cache hints); `.local` per-thread arrays
(private allocation) with `cvta.local`/`cvta.to.local`; `%tid/%ctaid/%nctaid .y/.z` and `%ntid.y/.z`; `cvt`
(int<->int by source signedness, int<->float, float<->double, f16<->f32; .ftz/.sat and bf16 still refused);
16-bit/double register classes; inline-asm scopes `{ ... }` with name-declared scoped registers; predicate logic,
`not`, integer `min/max`, `mul.hi`, 64-bit `mul.lo/div/rem`. Larger limits (tokens 512, registers 2048, labels 1024)
because ggml's mangled names overflowed the old 96-char tokens.
**Every previously committed SPIR-V artifact rebuilds byte-identical** (harness rebuilds suites/shim/iris bundles),
so all earlier RTX 8000 / Iris Xe records stand unchanged.
**Bitwise A/B** (`tools/m1_ab.py`, nvcc 13.0 -O3 sm_75 PTX `fixtures/m1/m1_kernels.ptx` from `cuda/m1_kernels.cu`):
k_struct (32-byte struct by value, also copied to local memory by nvcc), k_local (dynamically indexed `float[16]`),
k_2d (63x38 grid of 16x8 blocks), k_cvt (s64/u64 widening, `rni` float->int, int->float, f32->f16->f32) —
**7/7 output buffers bitwise identical, Quadro RTX 8000 vs Intel OpenCL** (bb23 CPU runtime; Iris Xe pending).
Red control: changing one struct field (scale 1.25 -> 1.5) on the Intel side changes the output hash.
llama.cpp b76b1337 `libggml-cuda.so` survey: **47 of 7,112 kernels now translate (was 9), 2 modules complete**
(`evidence/ggml_cuda_survey_m1_20261210.json`). Next first-blockers: printf format strings (1,790), predicate/scope
forms now fixed, dynamic `extern .shared` (1,724), ftz math, `bar.warp.sync`, `prmt`, `dp4a`.

## 19. 2026-12-10 — milestone 2a: dynamic shared memory and generic pointers into shared memory

Module-scope `.extern .shared .b8 NAME[]` (llama.cpp: `data_mmv`, `meta`, `tile_Q`, `data_mul_mat_q`, …) becomes a
hidden trailing `ptr addrspace(3) %__bca_dynsmem` kernel argument (after `_ntid_x`), sized at launch exactly like
`cuLaunchKernel`'s `sharedMemBytes` (OpenCL: `clSetKernelArg(k, i, bytes, NULL)`). Shared addresses stay byte offsets:
the static pool keeps `[0, S)`, the dynamic block lives at `[1<<24, …)`, and `cvta.shared` / `cvta.to.shared`
convert through GENERIC arithmetic only. A first design that turned shared addresses into integers of addrspace(3)
pointers crashed Intel's OpenCL compiler (`PLEASE submit a bug report`) and was reverted; with this design every
previously committed SPIR-V artifact is again **byte-identical**. Also: inline-asm scope closers written `stmt; }`.
**Bitwise A/B** (`BCA_FIXTURE_SET=m2 tools/m1_ab.py`, nvcc 13.0 -O3 sm_75 `fixtures/m2/m2_kernels.ptx`): k_dynsmem
(tree reduction in launch-sized shared memory), k_generic_smem (generic pointers selecting static shared, dynamic
shared or global at run time) — **2/2 outputs bitwise identical, Quadro RTX 8000 vs Intel OpenCL CPU runtime**.
Red control: the other selector value (dynamic vs static block) changes the output hash. Regression: milestone-1
A/B 7/7 identical, suites reduce/pool/gemm PASS. Iris Xe GPU run pending.

## 20. 2026-12-10 — milestone 2b: module data, device trap/printf made host-visible; llama.cpp 27% translated

Module-scope `.global` data referenced by a kernel (llama.cpp lookup tables `iq2xxs_grid`, `kvalues_iq4nl`, …,
printf strings) becomes a program-scope `addrspace(1)` global with its exact initializer (scanned over the raw text;
`.extern .shared` likewise, because both often follow `.extern .func vprintf`). Device `trap` and `vprintf` (every
llama.cpp error path is `printf(...); __trap();`) use a hidden trailing `ptr addrspace(1) %__bca_abort` argument:
`trap` sets bit 0 and ends the thread, `vprintf` sets bit 1 — **the printf TEXT is not reproduced** (documented
limitation; never silent: the host sees the flag). Calls to anything other than `vprintf` are refused (exit 2).
Multi-line `call.uni (...)` statements are joined. Every previously committed SPIR-V artifact is byte-identical.
**Bitwise A/B** (`BCA_FIXTURE_SET=m2b`): k_lut (int[16] + u64[4] tables) and k_trap normal path — **2/2 identical,
Quadro RTX 8000 vs Intel OpenCL CPU runtime**; k_trap driven into its error path on Intel reports `3`
(trap + printf) to the host, the normal path `0`. Red control in the harness: renaming the callee -> refused.
**llama.cpp b76b1337 ggml-cuda: 1,924 of 7,112 kernels translate (27%; was 47), 8 modules complete**
(`evidence/ggml_cuda_survey_m2_20261210.json`). Next first-blockers: `.ftz` float ops (~2,700), `bar.warp.sync`
(722), vector `mov {a,b}` packing incl. named inline-asm regs (~1,200), `prmt` (185), `mul.wide.u16`, `dp4a`,
`popc`, then tensor-core `ldmatrix`/`mma`.

## 21. 2026-12-10 — device printf: NVIDIA's text, byte for byte (design B), and no fp64 on the device

`vprintf` (docs/PRINTF_DESIGN_20261210.md) now writes a record into the hidden `__bca_abort` buffer — header
`{flags, cursor, capacity, dropped}`, records `{fmt_id = FNV-1a(format), bytes, linear block, linear thread,
args[nvcc-packed], str[NS][256]}` (one 32-bit atomic reservation; full buffer -> `dropped` counted; `%s` copied by a
bounded device loop, NULL marked) — and the host formats it (`tools/bca_printf.py`) as NVIDIA does, ordered by
(block, thread, record). The format string is traced statically from `mov $str -> cvta.global -> st.param param0`.
No fp64 anywhere: `cvt.f64.f32` is an exact integer conversion (rebias, shift, subnormal normalisation via ctlz,
inf/nan), `%fd` registers and `.f64` memory move as i64 bits; other f64 conversions are refused. LLVM's SLP/loop
vectorisers are now off for every SPIR-V build (they produced an 11-lane vector SPIR-V cannot express); all suite,
shim and iris-xe artifacts stay byte-identical, m1's k_2d/k_local changed and re-verified bitwise vs the RTX 8000.
**Result** (`tools/pf_ab.py`, corpus `cuda/pf_kernels.cu`, Intel OpenCL CPU runtime vs the RTX 8000's own printf
output): single-thread corpus **byte-identical** except one documented line — NVIDIA's `hh` bug (it mis-sizes `hh`
records and prints its own format bytes, `CUs`; we print the passed values, `CUD`); the 3x4-thread kernel identical
as a line set. Ints/longs/flags/widths, `%f %e %g %G` incl. inf/-inf/nan/-0/float subnormals, `%a %A %.2a`, `%s`
literal/run-time/empty/width/precision, `%*d`, literal `%.*f`. No `Float64` in the SPIR-V. Harness red control: a
one-digit change in the output is caught. llama.cpp survey unchanged at 1,924 (all its printf formats trace).
Remaining: the C formatter inside libcuda_arc/nvcuda.dll for unmodified programs (this host formatter is Python),
and the Iris Xe GPU run.
Update (same day): the host formatter is now C — `shim/bca_printf.c` (+ `bca_printf.h`, CLI `tools/bca_printf_main.c`,
`make build/bca_printf`), the Python prototype removed. Re-run on bb23: Intel output == the RTX 8000's printf output
byte for byte (same single documented hh line). The C file links into libcuda_arc / nvcuda.dll next.


## 22. 2026-12-10 — milestone 2c: fast-math semantics exactly, bit ops, warp vote; llama.cpp 66% translated

`.ftz` (handled centrally: strip it, flush every f32 input and output subnormal to a signed zero) — exact for
add/sub/mul/fma/min/max/abs/neg/setp/cvt. NVIDIA float specifics reproduced: min/max NaN rule (NaN -> the other operand,
both NaN -> 0x7fffffff) and -0 < +0; **every float arithmetic NaN result canonicalised to NVIDIA's 0x7fffffff** (Intel
returns 0x7fc00000 — the only difference the first k_ftz run showed). Exact integer/bit ops: prmt (default mode),
dp4a (s/u), popc/clz (32/64), bfe.u32/s32, bfi.b64 and mul.hi.u64/s64 without i128 (SPIR-V has none), mul.wide.u16,
neg.s64. Warp ops (full mask only): bar.warp.sync -> sub_group_barrier, vote ballot/all/any -> sub-group ballot/all/
any. Packed vector movs incl. cuda_fp16's bare-named inline-asm registers (`low`, `high`). Unordered float compares
(equ/neu/ltu/leu/gtu/geu/num/nan) and a **bug fix: PTX `setp.ne.f32` is ordered (`one`), it was lowered as `une`**.
Approximate math (ex2/lg2/div/rcp/sqrt/rsqrt/sin/cos/tanh .approx) -> target builtins: NOT bitwise by nature
(NVIDIA's approximations are undocumented); checked against NVIDIA's documented bounds instead.
**A/B** (`BCA_FIXTURE_SET=m2c`, nvcc --use_fast_math): k_ftz, k_bits, k_warp, k_half2, k_cmp — **5/5 bitwise
identical vs the Quadro RTX 8000** on inputs seeded with NaN, +-inf, +-0, subnormals, +-FLT_MIN; k_approx max diff vs
NVIDIA: exp2 1.5e-7 rel, log2 1.8e-7 abs, fdividef 1.3e-7 rel, rsqrt 1.2e-7 rel, sin 6.3e-7 abs, cos 3.9e-7 abs, tanh
1.0e-5 rel (NVIDIA's own tanh.approx is ~2^-11). NaN canonicalisation re-generated every float kernel's SPIR-V: all
records re-verified bitwise (12-case A/B, m1, m2, m2b, printf, shim, suite 1 with R1-R4, 13/13 suites).
**Cost, measured:** perf gate (translated vs hand-written vectorAdd, CPU runtime) 1.045x -> 1.285x (gate 2.0) from the
NaN canonicalisation + vectorisers off. llama.cpp ggml-cuda: **4,718 of 7,112 kernels (66%), 51 modules complete**
(`evidence/ggml_cuda_survey_m2c_20261210.json`). Next: tensor cores (ldmatrix/mma), half2 arithmetic (f16x2),
bar.red.or.pred, add.rz.

## 23. 2026-12-10 — milestone 4: tensor cores (warp-level MMA emulated with sub-group shuffles); llama.cpp 79%

`mma.sync`, `ldmatrix` and `movmatrix` (llama.cpp's sm_75 forms) are emulated from the PTX ISA fragment layouts: each
lane (g = lane>>2, t = lane&3) fetches the fragment elements it needs from the lanes that hold them with 32-wide
sub-group shuffles and computes its own outputs; `ldmatrix` shuffles the per-row addresses (generic or .shared) and
loads; `.trans`/`movmatrix` gather 16-bit halves. **A/B** (`BCA_FIXTURE_SET=m4`, inline-PTX fixtures, 512 random
tiles each, RTX 8000 vs Intel OpenCL CPU runtime):
* `mma.m8n8k16.row.col.s32.s8.s8.s32` (llama.cpp's quantised MMQ, 173k uses) — **bitwise identical**
* `ldmatrix.m8n8.x4`, `.x4.trans`, `.x2` (generic addresses into shared) and `movmatrix.m8n8.trans` — **bitwise identical**
* `mma.m16n8k8 f16.f16.f16.f16` — 99.97% of halves bitwise identical, max 1 half-ulp
* `mma.m16n8k8 f32.f16.f16.f32` — 47.5% bitwise identical; max |ours - NVIDIA| / (|c| + sum|a_k b_k|) = 4.84 x 2^-24,
  within the 9-term float-sum bound (9 x 2^-24). NVIDIA's tensor-core adder is not IEEE-sequential: a published-model
  emulation (Fasi et al. 2021: exact products, alignment to the largest exponent with truncation, round-toward-zero;
  `tools/tc_accum_model.py`) reproduces 96.4% bitwise with 25 alignment bits; the residual (+-1..2 ulp, mixed-sign
  sums) needs the newer Khattak & Mikaitis (2025) model — recorded as the route to exactness, not yet implemented.
llama.cpp ggml-cuda: **5,625 of 7,112 kernels (79%), 52 modules complete** (`evidence/ggml_cuda_survey_m4_20261210.json`).
Next: 203 large MMA kernels exceed the 4 MiB IR limit (shuffle expansion -> raise the limit or emit loops), f16x2
arithmetic (521), bar.red.or.pred (384), module-symbol operands (295), add.rz (48).

## 24. 2026-12-10 — correction: the 1.285x perf figure in section 22 was mis-attributed

Section 22 attributed a perf-gate move (1.045x -> 1.285x) to NaN canonicalisation + the disabled LLVM vectorisers.
Measured one factor at a time (bb23, Intel OpenCL CPU runtime, translated vs hand-written vectorAdd, median of 30,
N = 16,777,216): canon on / vectorisers on 1.089x; on / off 1.078x; off / on 1.101x; off / off 1.091x. Neither
change has a measurable cost; 1.285x was run-to-run noise on a shared machine (the same gate has read 1.045x,
1.073x, 1.098x). Why the vectorisers stay off: LLVM's SLP vectoriser produced an `<11 x i32>` vector (SPIR-V allows
2/3/4/8/16, llvm-spirv aborts) and, capped at width 4, a vector constant holding a global's address that llvm-spirv
emits before its definition (spirv-val: "ID has not been defined") — two translator bugs, zero measured benefit.

## 25. 2026-12-10 — no silent limits: outlined tensor-core helpers, growable tables, dynamic output, valid-SPIR-V survey

* **Outlined warp-instruction helpers.** Each mma/ldmatrix/movmatrix variant is emitted once per module as a
  convergent `spir_func` and called per site (a 320-mma llama.cpp kernel: 48k IR lines instead of >4 MiB). Re-verified:
  m4 A/B unchanged (int8 mma / ldmatrix / movmatrix bitwise; f16 mma within bounds).
* **Translator output is dynamic** (`translate_ptx_to_llvm_alloc`); the 4 MiB fixed buffer is gone.
* **Growable tables, heap context, one cleanup path.** Registers, parameters, labels, defs, named registers, shared,
  local, dynamic-shared and module-data tables grow on demand; names are full length. Found because the >2,048-register
  kernels "translated" while silently dropping registers (invalid IR), and 128-char name fields truncated CUB/flash-
  attention `.shared` names. Zero-parameter kernels no longer get a stray comma in their signature.
* **`tools/spv_interface.c` (C) in every build path.** llvm-spirv lowers memset/memcpy to `OpCopyMemorySized` from a
  `UniformConstant` variable it does not list in `OpEntryPoint` — invalid from SPIR-V 1.4. The pass appends every
  module-scope variable to each entry point's interface (idempotent); 57/57 llama.cpp modules that failed spirv-val
  now validate. The shim module gained its missing interface id; libcuda_arc re-verified (same five hashes, PASS).
* **The survey now counts only kernels that translate, optimise, convert and pass spirv-val** (`ptx_survey.py
  --validate`). Before these fixes: 5,775 of 7,112 valid end to end (63 translated but invalid).

## 26. 2026-12-10 — milestone 5: half arithmetic, round-toward-zero add, block votes, fences; lexical register scopes

llama.cpp ggml-cuda: **7,000 of 7,112 kernels (98.4%) translate, optimise, convert and pass spirv-val; 116 of 141
modules complete** (`evidence/ggml_cuda_survey_m5_20261210.json`, `ptx_survey.py --validate`, bb23, LLVM 21). Up from
5,775 (section 25).

**Bitwise A/B** (`BCA_FIXTURE_SET=m5 tools/m1_ab.py`, nvcc 13.0 -O3 sm_75 `fixtures/m5/m5_kernels.ptx` from
`cuda/m5_kernels.cu`; Intel side = the committed Mac-built `hw/m5/*.spv` on Intel's OpenCL CPU runtime, bb23):
**6/6 outputs bitwise identical to the Quadro RTX 8000** (`evidence/m5_ab_rtx8000_20261210.json`,
`evidence/m5_ab_intel_cpu_runtime_20261210.json`).
* `k_h16` / `k_h2`: f16 and packed f16x2 add/sub/mul/fma.rn, 65,536 elements, half of the inputs random bit patterns
  (NaN, ±inf, subnormals, ±0 all occur) — IEEE RNE with subnormals kept; a NaN result is NVIDIA's canonical 0x7fff.
* `k_rz`: `add.rz.f32` / `sub.rz.f32` — exact round-toward-zero by TwoSum (RNE sum, then one ulp toward zero when the
  error has the opposite sign); finite overflow gives ±FLT_MAX, never infinity. Inputs include random bit patterns,
  ±FLT_MAX, denormals and 1e±30-scaled values.
* `k_barred`: `bar.red.or.pred` / `bar.red.and.pred` / `bar.red.popc.u32` (`__syncthreads_or/and/count`) ->
  `work_group_any/all/reduce_add`; per-block patterns all-zero, all-set, one-set, one-clear, random (values 0/7/-1).
* `k_fence`: `membar.cta/gl/sys` -> LLVM `fence seq_cst` at workgroup / device / system scope. This proves the forms
  translate, load and run with the right results; it does NOT prove ordering (the barrier orders the test).

**Found and fixed: inline-asm scopes clobbered the enclosing register (silent miscompile).** nvcc wraps inline asm in
`{ .reg .pred %p1; ... }` scopes that shadow function registers (`.reg .pred %p<3>`). The translator keyed registers by
name with one slot each, so the scope's `%p1` overwrote the function's: in `k_barred` the `@%p1 bra` (i >= n) guard
after three `__syncthreads_*` scopes read the scopes' predicate and threads with a non-zero input skipped their
stores. RED (pre-fix translator, same PTX and inputs): `k_barred` DIFFER — 13,056 / 31,370 / 31,370 words wrong
across its three output slots; the other five outputs were already bitwise. Fix: `scope_rename()` in
`translator/ptx2llvm.c` renames a scoped register to `NAME$s<k>` inside its scope when it shadows an enclosing
register or reuses a sibling scope's name with another type; other names are untouched, so **every previously
committed SPIR-V file rebuilt byte-identical** (all earlier RTX 8000 / Iris Xe results stand). Exposure: **411 llama.cpp
kernels in 21 modules contain such a shadowing scope** — they were counted as translated before this fix and could
have computed wrong results; the 7,000 count includes them, now correctly scoped.
Harness: 72/72 (`test/run_tests.sh`), including a red control (one changed output hash fails the compare) and a check
that k_barred's three scoped `%p1` get their own slots.

Not yet: these m5 results are on Intel's CPU runtime; the Iris Xe GPU run is queued with the laptop. Remaining 112
kernels: 49 untraceable printf formats, 12 `wmma.load` m8n32k16, volatile/relaxed stores, `atom.shared.add.u32`,
partial-warp `shfl`/`bar.warp.sync` masks, `rcp.rn.f32`, 2 fp64 converts (target has no fp64), 4 same-scope
register redeclarations.

## GATE STATUS 2026-12-10T13:1xZ — milestones 1-5 are NOT proven on the GPU

The goal is CUDA running on the Iris Xe GPU. Milestones 1, 2, 2b, printf, 2c, 4 and 5 (sections 18-26) were verified
bitwise against the RTX 8000 ONLY on Intel's OpenCL CPU runtime — that proves the translation, not the GPU. The last
Iris Xe GPU proof is section 17 (13/13 suites + A/B 12/12 at 971715e / de726db). Until each set passes on the Iris Xe
(`--backend opencl --device gpu`), these milestones are TRANSLATION-VERIFIED, GPU-UNPROVEN. Warp emulation (vote, shfl,
mma/ldmatrix helpers) needs a 32-wide sub-group; every such kernel already declares `SubgroupSize 32` in its SPIR-V
(checked: hw/m4/k_mma_s8.spv), so a width the GPU cannot honour should fail the build, not return wrong data.
GPU-run handoff: docs/HANDOFF_IRISXE_GPU_GATE_20261210.md.

## 27. 2026-12-10 — runtime layer R1: our own libcudart (CUDA runtime API) over an upgraded libcuda_arc

**What llama.cpp needs (measured, not assumed):** `libggml-cuda.so.0.15.3` on bb23 imports **81** CUDA symbols
(`evidence/rt1/ggml_cuda_imports_libggml-cuda-0.15.3.txt`): 60 runtime (`cuda*`, `__cuda*`, versioned
`@libcudart.so.12`), 12 cuBLAS (`@libcublas.so.12`; 7 compute: Sgemm, SgemmBatched, SgemmStridedBatched, GemmEx,
GemmBatchedEx, GemmStridedBatchedEx, StrsmBatched), 9 driver (3 basics + 8 virtual-memory calls for its pool).

**Built (our code only, no NVIDIA binaries):**
* `shim/libcudart_arc.c` -> `libcudart.so.12` (version node `libcudart.so.12`) and `cudart64_12.dll`: registration
  (`__cudaRegisterFatBinary/Function/Var`, push/pop call configuration, lazy module load), memory, streams, events,
  device queries, function attributes, occupancy, errors. **All 60 runtime imports defined.** Refused by name:
  managed and mapped memory, cooperative launches, stream capture / graphs, 3-D peer copies.
* `shim/libcuda_arc.c`: a general launch path driven by the translator's `; bca-abi` line (registry v2: 3-D grids,
  by-value structs, 64-bit scalars, dynamic shared memory, the hidden trap/printf buffer checked at synchronisation);
  device attributes llama.cpp branches on (compute capability **7.5**, which makes llama.cpp skip CUDA graphs;
  virtual memory management **0**, which selects its plain pool); VMM calls present but refused; registry lines of
  any length; stream-wait-event, async copies/memset, memory info. Legacy registry lines keep the old 1-D launch.
* `tools/fatbin_registry.py`: fatbins in an ELF -> PTX -> one SPIR-V per module, keyed by the sha256 of the exact
  fatbin bytes the program registers. nvcc compresses PTX entries by default; for those the PTX comes from NVIDIA's
  `cuobjdump -xptx` (bb23, build time) and is accepted only if its length + 1 equals the entry's recorded
  uncompressed size. A module with any refused kernel gets no registry line (fails at load, never partially).

**Result:** `cuda/rt_test.cu` — an ordinary runtime program (nvcc 12.8, `-cudart shared`; `<<<>>>` 1-D / 2-D grid /
3-D block, a 24-byte struct by value, int64 scalars, dynamic shared memory, two streams joined by an event, pinned
and pageable async copies, memset, a 2-D copy, device properties, a device trap) — the SAME executable
(sha256 `2018be3e…`) ran on the Quadro RTX 8000 with NVIDIA's libcudart and on Intel's OpenCL CPU runtime with
`libcudart_arc` + `libcuda_arc` (only the loader path differed): **all 11 output lines identical except the device
name** (`evidence/rt1/rt_test_{rtx8000,intel_cpu_runtime}_20261210.txt`), including the trap reported as an error.
Red controls: no registry -> the first launch fails (801); a registry giving `k_scale`'s struct as 16 bytes instead
of 24 -> `arg 2 (v16) rejected`, the program stops at its error check. Regression: `test/shim_suite.c` through the
upgraded `libcuda.so.1` -> the same five hashes as section 12, PASS, refusals intact. Windows: `nvcuda.dll`
(50 `cu*` exports) and `cudart64_12.dll` cross-compile `-Werror`; every runtime import is exported.

**Not proven yet:** (1) the Iris Xe GPU — this ran on Intel's CPU runtime; the Windows GPU run needs a Windows test
program (a Linux ELF cannot run there), next; (2) 64-bit scalars ride `clSetKernelArgSVMPointer` with a non-address
value — accepted by Intel's CPU runtime, unverified on the GPU driver; (3) cuBLAS (R2) and llama.cpp end to end.

### 27b. llama.cpp registry inputs + the Windows runtime test (same day)
* `tools/fatbin_registry.py extract` on `libggml-cuda.so.0.15.3`: **139 fatbins, 139 PTX modules mapped.** cuobjdump does
  NOT number fatbins in section order (index-matched sizes disagreed for 138 of 139), so compressed entries are matched
  by exact uncompressed size (duplicates accepted only if byte-identical). Independent check: in **139/139** fatbins the
  kernel names in the uncompressed SASS ELF symbol table equal the `.entry` names of the matched PTX. (The earlier
  survey's 141 modules / 7,112 kernels came from a different build of the library; this build is measured on its own.)
* `test/rt_test_win.c`: nvcc's host-code steps written by hand in C (register the SAME fatbin bytes, the same mangled
  kernels, launch via `cudaLaunchKernel`) so the runtime test can run on Windows, which has no nvcc. Linux build through
  `libcudart_arc` on Intel's CPU runtime: **identical to the RTX 8000** (`evidence/rt1/rt_test_win_linux_intel_cpu_runtime_20261210.txt`).
  Windows bundle: `hw/rt/win/rt_test_win.exe` + `run_rt_test_win.cmd` (MANIFEST in `hw/rt/`). Iris Xe run: pending.
* Makefile: `shim`, `shim-win`, `cudart` are now `.PHONY` — `shim` is also a directory name, so `make shim` could report
  "up to date" without building (a green with no path to red on the Linux host).

## 28. 2026-12-10 — cuBLAS R2: the 12 cuBLAS symbols llama.cpp imports, our own code

What llama.cpp calls (read from its source, llama.cpp checkout b76b1337: `ggml-cuda.cu`, `out-prod.cu`, `solve_tri.cu`):
GEMM with op T,N (and N,T / N,N in out-prod), element types f32 / f16 / bf16, compute 32F or 16F, as single,
strided-batched and pointer-array batched calls; `cublasStrsmBatched` side RIGHT / UPPER / N / non-unit (f32).
Enum values measured against CUDA 12.8's `cublas_v2.h` (no header text copied).

* `shim/cublas_kernels.cl` (OpenCL C, ours) -> clang 21 -> SPIR-V (`hw/shim/cublas_kernels.spv`; capabilities: no f16 or
  f64 arithmetic, Float16Buffer only) embedded in `shim/libcublas_arc.c` -> `libcublas.so.12` (version node
  `libcublas.so.12`; an empty `libcublasLt.so.12` because llama.cpp lists it as needed but imports nothing from it) and
  `cublas64_12.dll` / `cublasLt64_12.dll`. All 12 imports defined; anything llama.cpp does not use is refused by name.
* First version: correct, not fast (one work-item per output element, f32 accumulation; 16F compute rounds the
  accumulator to f16 each step).

**Test** (`test/cublas_test.c`, 10 cases shaped like llama.cpp's calls; the SAME source built against NVIDIA's cuBLAS on
the RTX 8000 and against libcublas_arc on Intel's CPU OpenCL runtime). No GEMM is bitwise across implementations, so
each case is measured against an exact double reference: e = max |C - ref| / (|alpha| sum|a b| + |beta c0|) must be
<= (k + 2) u_acc + 2 u_out (TRSM: the residual of X A = alpha B). **10/10 within bound on both** — NVIDIA's cuBLAS also
meets it, so the bound is not arbitrary; our errors are the same order (e.g. Sgemm 1.4e-7 vs cuBLAS 5.7e-8; f16->f16
16F 1.7e-3 vs 4.6e-4) (`evidence/cublas1/`). Red control (`--red`: the library gets alpha x 1.001): **8/10 FAIL**, on
both implementations; the two f16-accumulation cases do not, because their worst-case bound (k+2)·2^-11 = 3e-2 / 1.3e-1
is larger than a 0.1% error — their check only catches errors above that size. Refusal: `StrsmBatched` side LEFT ->
status 15 (NVIDIA computes it, status 0).

**Not proven yet:** the Iris Xe GPU (`hw\shim\win\run_cublas_test.cmd gpu`). GPU-specific risk: the kernels read
matrices through 64-bit addresses held in pointer arrays (indirect SVM access); Intel's CPU runtime allows it, the GPU
driver may require the allocations to be declared (clSetKernelExecInfo SVM_PTRS) — a wrong result there fails the test.

### 27c. llama.cpp registry, full build (libggml-cuda.so.0.15.3)
`tools/fatbin_registry.py build` over all 139 fatbins, after fixing `spv_interface` (its output buffer allowed 8 entry
points; llama.cpp modules have hundreds of kernels — fortify aborted it on 8 of the first 20 refusals): **116 of 139
modules translate, optimise, convert and pass spirv-val completely** (`evidence/llama_registry/`). Of the 23 refused:
3 contain no kernels (nothing can launch from them); 11 untraceable `vprintf` formats (error paths); 2 invalid IR from a
two-destination predicate (`%r0|p`); 1 each `st.volatile.global`, `st.volatile.shared`, `red.global.add.u32`,
`rcp.rn.f32`, `cvt.rn.f64.s32` (no fp64 on the target), `%envreg2`, and one `.shared` declaration form.
The first build reported 50/139 only because of the spv_interface bug.

## 29. 2026-12-10 — Level Zero backend + precompiled Iris Xe binaries (Ben's GO; docs/LEVEL_ZERO_PLAN_20261210.md)

* **Precompiled machine code.** `fatbin_registry.py build --ocloc` runs Intel's offline compiler (ocloc 26.05.37020.3,
  MIT/BSD-3; IGC 2.28.4, MIT; gmmlib BSD-3/Expat — unpacked under /tmp/bca-ocloc on bb23, not installed) with
  `-device tgllp` (Gen12LP = Iris Xe) per module; the registry line gains `@native=fbN.tgllp.bin`. bb23 needs no GPU for
  this. rt_test's module: 42,472-byte native binary (`hw/rt/fb1.tgllp.bin`, in `hw/rt/MANIFEST.json`).
* **Driver backends.** `libcuda_arc` = CUDA logic + a backend table (`shim/bca_backend.h`): `shim/backend_opencl.c` (the
  previous code, same calls in the same order) and `shim/backend_l0.c` (Level Zero, loader resolved at run time):
  `zeMemAllocDevice` / `zeMemAllocHost` (cudaMallocHost) / `zeMemAllocShared` (trap+printf buffer); one in-order
  immediate command list per stream; modules `ZE_MODULE_FORMAT_NATIVE` first, SPIR-V fallback with one stderr line per
  module; `zeKernelSetIndirectAccess(DEVICE|HOST|SHARED)` on every kernel (pointer arrays); every argument by value
  (64-bit scalars need no SVM-pointer call); events via global timestamps written to host memory. Choice:
  `CUDA_ARC_BACKEND=l0|opencl`, default Level Zero when an L0 GPU exists; `CUDA_ARC_DEVICE=cpu` forces OpenCL.
* **cuBLAS on the driver.** libcublas_arc no longer calls OpenCL: it loads its embedded SPIR-V through
  `bca_module_load_spirv` (ABI `|nontid`) and launches with `cuLaunchKernel`, so it runs on either backend.
* **Re-verified (OpenCL backend, Intel CPU runtime, bb23, rebuilt from a clean copy):** shim_suite PASS with the five
  section-12 hashes; rt_test identical to the RTX 8000 (name aside) with the `@native` registry; cublas_test 10/10 PASS,
  `--red` 8 failures, refusal 15; Mac harness 75/75. Level Zero forced on bb23 (no Intel GPU): `cuInit` ->
  CUDA_ERROR_NO_DEVICE with "zeInit failed (0x78000001): no Level Zero GPU driver", no crash. Linux + MinGW -Werror.
* **NOT RUN: the Level Zero backend has never executed** — there is no Level Zero device anywhere but the laptop. Open
  questions the laptop run settles: `timerResolution` units for event timing; whether the driver accepts pageable host
  pointers in `zeCommandListAppendMemoryCopy`; whether ocloc 26.05's tgllp binary loads on driver 32.0.101.7085 (else
  the SPIR-V fallback line appears); fills are host-synchronous on L0 (pattern lifetime); allocations above
  `maxMemAllocSize` are refused (OUT_OF_MEMORY), which may matter for large llama.cpp buffers.

## 30. 2026-12-10 — Iris Xe GPU gate results (laptop) + exact f16 conversions

**GPU gate (laptop, Intel Iris Xe, driver 32.0.101.7085, OpenCL GPU device; records `evidence/*_irisxe_gpu_20261210.json`,
`hw/rt/win/rt_test_win_gpu.txt`, laptop commits 6369bc4 + 6beef9b merged in 6f247a9):** bitwise vs the RTX 8000 on the GPU
itself — m2 (2), m2b (2 + trap flag 3), m2c (5 bitwise + 7 within bounds), m4 (3 + 2 within), m5 (6), printf (identical,
1 documented hh line); driver API shim_suite PASS with the section-12 hashes; runtime rt_test_win PASS (identical to the
RTX 8000, name aside); cuBLAS 10/10 within bound (red 8/10, refusal 15). Red control: one corrupted hash -> compare fails.
**One defect: m1 `k_cvt` DIFFER** — on the Iris Xe GPU the PTX pair cvt.rn.f16.f32 -> cvt.f32.f16 came back as the input
(99,919 / 100,003 words): the driver skipped the half rounding of LLVM `fptrunc float -> half` / `fpext`. Same family as
today's torch-XPU half-cast failures on this device.

**Fix (translator):** f32 <-> f16 conversions no longer use the device's half conversion at all. Two integer helpers
emitted once per module — `bca_f32_to_f16` (round to nearest even on the dropped bits, subnormals by an integer shift,
>= 65520 -> inf, NaN -> 0x7fff) and `bca_f16_to_f32` (subnormal = m * 2^-24, always a normal float, so no denormal
flushing can interfere; any half NaN -> 0x7fffffff, NVIDIA's canonical NaN, measured). New fixture **m1h**: all 65,536
half patterns (h2f) and 453,966 floats — both sides of every rounding boundary between consecutive halves, both signs,
specials, 200,000 random bit patterns (f2h): **bitwise identical to the RTX 8000** on Intel's CPU runtime; m1 `k_cvt`
(re-translated) bitwise again. Only `hw/m1/k_cvt.spv` changed among committed artifacts. **GPU re-run pending** (handoff 3f).

**Windows packaging:** the laptop needed MinGW's libgcc_s_seh-1 / libwinpthread-1 next to the exes; both are now linked
statically, every DLL/exe imports only KERNEL32, msvcrt and our own DLLs (0eed718).

## 31. 2026-12-10 — milestone 6: llama.cpp's remaining instruction gaps; three translator bugs found by the fixture

Of the 20 llama.cpp modules (with kernels) still refused after section 27c, **7 now translate completely**
(123 / 136): count_equal (`red.global.add`), mxfp4 quantize (`rcp.rn.f32`), the CUB scan / reduce / radix-sort kernels
(`st.relaxed.gpu`, `brev.b32`, `%lanemask_*`, `red/atom.shared.add`, partial-mask ballot / shuffle / warp sync, `exit`,
scalar `__shared__`), the all-reduce kernel (`st.volatile.global`, `nanosleep`), two flash-attention reductions (CUB's
one-line `d|p` shuffle). Lowering: volatile and relaxed-scope accesses as LLVM volatile loads/stores; red = atomicrmw
with the result discarded; `nanosleep` a no-op (PTX: "at most"); `exit` = `ret`; partial member masks: ballot ANDed with
the mask, shuffle unchanged (reads outside the mask are undefined in CUDA), warp sync = workgroup fence (sub-group lanes
run in lockstep); `rcp.rn.f32` = approximate quotient + two fma steps (Markstein), specials from the bits.

**Fixture m6** (`cuda/m6_kernels.cu`, nvcc 13.0; `red` forced by inline asm because nvcc 13 emits `atom` even when the
result is unused — a fixture that never reaches `red` would have been a green with no red): **4/4 outputs bitwise vs the
RTX 8000** on Intel's CPU runtime, incl. `rcp.rn` over every exponent, zero, infinity, NaN and denormals. The first run
found three real translator bugs, each fixed and then re-run:
1. `rcp.rn` of a tiny denormal: the first quotient was already infinite and refining it gave NaN (39 values).
2. Scoped inline-asm registers declared WITHOUT `%` (`{ .reg .f32 r0; ... }`) were renamed `%r0` and collided with the
   function's own `%r0`: scope shadowing now compares names without their `%`.
3. Several statements on one line (CUB's one-line asm) — the walker read one statement per line and silently dropped
   everything after a leading `.reg`; the PTX is now split one statement per line before translation. (The register
   pre-pass had the same over-reach: it registered `shfl.sync...` and `r0|p` as variable names.)
No committed artifact changed with these fixes. Harness 78/78. Remaining: pool2d (`cvt.rn.f64.s32`/`rcp.rn.f64` — the
target has no fp64), soft_max_f32_parallelize_cols (`%envreg`: a cooperative grid-wide sync), 11 printf formats.

### 31b. printf in llama.cpp's mul_mat_f: a silent 64-entry cap (11 modules)
All 11 "vprintf with an untraceable format" modules were one bug: the register -> symbol table that traces a printf's
format argument (`mov.u64 %rd, $str`) was a fixed 64-entry array that silently dropped later entries; mul_mat_f kernels
carry dozens of NO_DEVICE_CODE printf sites. Now growable (no cap). Test: `fixtures/pf/pf70_kernels.ptx` (nvcc 13.0, one
kernel, 70 printf sites, 140 symbol moves) — all 70 FNV-1a format ids, computed independently from the format strings,
appear in the IR; RED: the pre-fix translator refuses the same kernel with exactly llama.cpp's error. Printf corpus still
byte-identical to NVIDIA. **llama.cpp: 134 of 136 modules with kernels translate completely** (refused only: pool2d's
fp64 reciprocal, the cooperative grid-sync softmax). Harness 79/79.

## 32. 2026-12-10 — milestone 7: fp64 subset without fp64 hardware; per-kernel refusal; llama.cpp 136/136 modules

* **fp64 without fp64 hardware** (llama.cpp pool2d's average divisor: `cvt.rn.f64.s32 -> rcp.rn.f64 -> cvt.rn.ftz.f32.f64`).
  f64 registers carry raw IEEE bits in i64; three exact integer helpers emitted once per module: int32 -> f64; f64 -> f32
  (round to nearest even, subnormals, `.ftz` flushes subnormal results, NaN -> sign | 0x7fc00000 | top payload — MEASURED
  on the RTX 8000, it differs from f32 arithmetic's 0x7fffffff); rcp.rn.f64 (restoring long division to 56 bits + sticky,
  round to nearest even, denormal inputs and results, +-0 -> +-inf, +-inf -> +-0, NaN -> input quieted, MEASURED). Any
  other fp64 arithmetic stays refused (harness: `add.f64` -> exit 2, named). **Fixture m7: bitwise vs the RTX 8000** —
  the pool2d idiom (with and without .ftz) over 131,072 integers incl. 0, INT_MIN, INT_MAX; rcp.rn.f64, f64->f32 (rn and
  rn.ftz) and s32->f64 over 131,072 inputs: random bits, every exponent, denormals, powers of two, overflow/underflow
  edges, NaN payloads. The SPIR-V carries no Float64 capability (it can load on the Iris Xe).
* **Per-kernel refusal.** A kernel the translator refuses (a named unsupported feature) is left out of its module and the
  registry lists it as `name=!reason`; looking it up fails with CUDA_ERROR_NOT_SUPPORTED and a stderr line naming the
  reason; the module's other kernels load. (Previously one such kernel made its whole module unloadable — the softmax
  module would have taken every softmax kernel with it.) A module whose kernels all fail, or any build failure, still gets
  no registry line.
* **Device attributes** llama.cpp reads at init (measured enum values, CUDA 12.8): 18 INTEGRATED (was wrongly served at
  19), 19 CAN_MAP_HOST_MEMORY = 0, 20 COMPUTE_MODE = 0, 91 host pointer for registered memory = 0, **95 COOPERATIVE_LAUNCH
  = 0** — llama.cpp `CUDA_CHECK`s this one at init, so the old "attribute not implemented" error would have aborted it;
  with 0 it never launches the cooperative softmax (the one kernel still refused: `%envreg` grid sync).
* **llama.cpp (`libggml-cuda.so.0.15.3`): all 136 modules that contain kernels translate** (3 modules contain no
  kernels); 1 kernel refused inside its module (soft_max_f32_parallelize_cols, cooperative). Full registry with
  precompiled Iris Xe binaries: building on bb23. Regressions after the driver change (bb23, Intel CPU runtime):
  shim_suite PASS (section-12 hashes), rt_test identical to the RTX 8000, cublas_test PASS. Windows bundle rebuilt
  (manifests last). Harness 81/81.

## 33. 2026-12-10 — Iris Xe GPU: f16 fix and the Level Zero backend proven on hardware (laptop records, merged 699e0e4)

* **f16 conversion fix on the GPU:** m1 8/8 and m1h 3/3 (65,536 halves + 453,966 boundary floats) bitwise vs the RTX 8000
  (`evidence/m1*_ab_irisxe_gpu_*_3f.json`; before the fix m1 k_cvt was DIFFER). NOTE: `tools/m1_ab.py` drives OpenCL
  directly, so its two records (named L0 / opencl) are both OpenCL GPU runs (their `backend` field says `opencl`).
* **Level Zero backend on the GPU (first execution anywhere):** through our DLLs, default backend = Level Zero, static
  runtime DLLs as shipped: driver shim_suite PASS with the section-12 hashes; runtime rt_test_win PASS (identical to the
  RTX 8000, name aside); cuBLAS 10/10 within bound + refusal 15. Same under `CUDA_ARC_BACKEND=opencl`. Red control fired
  (one flipped hash -> DIFFER). Not yet reported: whether rt_test's precompiled tgllp binary loaded or the SPIR-V
  fallback line appeared (asked).

**GATE STATUS (supersedes the 2026-12-10T13:1xZ note above):** milestones 1, 1h, 2, 2b, 2c, 4, 5 and printf — proven
bitwise on the Iris Xe GPU (OpenCL); driver, runtime and cuBLAS — proven on the GPU under Level Zero AND OpenCL.
Still CPU-runtime only: m6, m7 (queued with the laptop).
