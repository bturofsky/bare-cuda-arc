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
## FIRST EXECUTION ON INTEL HARDWARE G�� Iris Xe (2026-12-10)

**Host:** LINKBOX laptop G�� Windows 11 Pro build 26300, i5-1135G7 (4 cores,
40 GB RAM), Intel Iris Xe Graphics (Gen12LP, Tiger Lake), driver
32.0.101.7085, OpenCL 3.0 NEO / Level Zero (ze_loader 1.6.34728). Integrated;
no dedicated VRAM (shared-memory budget 18.22 GiB reported; max single
allocation 4 GiB; 20 GiB total residency verified via cumulative 1 GiB
blocks G�� separate MODEL_ADAPTATION-17 probe).

**Device probe (pyopencl, same driver):** CL_DEVICE_IL_VERSION = SPIR-V_1.5
(highest accepted; target env spv1.5 recorded in targets/iris-xe.mk G�� QUERIED,
not assumed from the Arc profiles), CL_DEVICE_MAX_COMPUTE_UNITS = 80,
subgroup sizes 8/16/32, cl_khr_il_program + cl_intel_subgroups present,
fp16 yes / fp64 no.

**Lane that executed:** the AOT lane ran on Linux (bb23, Ubuntu 26.04,
LLVM 21.1.8 opt, llvm-spirv-21, SPIRV-Tools v2026.1, mingw-w64 GCC 13 for
the Windows host binary); the .spv + suite1_l0_win.exe were shipped to the
laptop and executed through Intel's Level Zero loader (LoadLibrary on
ze_loader.dll G�� the vendor-shipped loader, no SDK).

**Three driver findings this session (all real, all worked around in-repo):**

1. NEO's OpenCL ICD path does NOT bind imported SPIR-V builtin VARIABLES for
   clCreateProgramWithIL programs (build succeeds; builtins read garbage ->
   the kernel's guard skips every store; observed via a constant-store probe:
   out[0] stayed 0.0). Source-built kernels on the same host work G�� the
   limitation is specific to the IL import path.
2. NEO's OpenCL ICD path REJECTS the TS1 imported builtin FUNCTION form
   (clBuildProgram err -11 with an empty log; L0 zeKernelCreate returns
   ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED).
3. Level Zero path: imported builtin VARIABLES as v3uint read as garbage;
   the SAME builtins as v3ulong (64-bit G�� the spir64-native width clang
   emits) are bound correctly by IGC. Translator now emits 64-bit builtin
   calls (get_local_id/get_group_id i64 variants + trunc to i32).

**Translator correctness fix found BY the milestone:** %tid.x (CUDA
threadIdx G�� per-work-group LOCAL id) was mapped to get_global_id, double-
counting the group offset. Never caught before because nothing had ever
executed. Now maps to get_local_id.

**Suite 1 results (host/suite1_l0_win.exe, N=1000, work-group 64, grid 16 G��
N deliberately not a multiple of the work-group size; seeded LCG inputs;
element-by-element compare vs CPU fp32 truth):**

| gate | result |
|---|---|
| positive: all elements match | **PASS G�� 0 mismatches** |
| kernel GPU time | 0.20G��0.65 ms (device clock ticks recorded in receipts) |
| red-1: host corrupts one output | checker reports **exactly 1 mismatch** G�� DETECTED |
| red-2: wrong _ntid_x (32) | **455 visible mismatches** G�� never a silent pass |
| red-3: invalid .spv | driver rejects at module create: stderr "InvalidModule: invalid magic number" G�� DETECTED |

Provenance receipts (A1 JSON lines, one per launch) recorded with device,
kernel, grid, block, artifact sha256 (16), status and mismatch count G��
see the receipts in this session's run log and the runner
(host/suite1_l0_win.exe + scripts/verify_arc.sh).

**Also green this session:** the hardware-free harness on Linux G��
`make test` = 32/32 checks (was 27/27 on the Mac; grew by the iris-xe
profile check and Linux portability fixes: overridable LLVM_BIN/SPIRV_T/
zstd paths, honest isa-cache PENDING on OpenCL-SDK-less hosts).

**Honest residual (updated):**

- Suite 1 covers ONE vectorAdd-class kernel executed via Level Zero.
- The OpenCL ICD path (clCreateProgramWithIL) remains UNUSABLE for IL with
  imported builtin variables on this driver G�� recorded above as findings 1-2.
- Everything previously listed as not-yet-lowered stays as listed.

**Reproduce (live gate):** `scripts/verify_arc.sh` on the laptop (Windows +
build/iris-xe/{vectorAdd.spv,suite1_l0_win.exe}) G�� runs suite 1 including
the three red controls; on hardware-free Linux hosts it reports PENDING.

---

Reproduce:** `make doctor && make test` (hardware-free), `make aot-all`
(all three profiles), `scripts/verify_arc.sh` (arms on the Arc host).

## 8. 2026-12-10 G�� first execution: suite 1 on Intel's OpenCL runtime (CPU device), Iris Xe pending

**Not the GPU hardware gate.** Functional pre-check on Intel's own OpenCL CPU runtime (`intel-opencl-rt`
2026.2.1 + `intel-cmplr-lib-rt`, Intel EULA for Developer Tools G�� test-only on the compute host, never shipped),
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

## 9. 2026-12-10 G�� the Bare CUDA Metal suite set, translated and executing on Intel's OpenCL runtime (CPU device)

**Not the GPU hardware gate** (same Intel CPU OpenCL runtime as -�8; Iris Xe run pending). `python tools/cl_suites.py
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

## 10. 2026-12-10 G�� bitwise A/B against NVIDIA: 11/11 cases identical, Quadro RTX 8000 vs Intel OpenCL

`tools/ab_run.py`: the SAME PTX and the SAME inputs (non-integer random floats from per-case seeds, so rounding and
evaluation order would show) run (A) natively on a **Quadro RTX 8000** through the CUDA driver API (libcuda,
`cuModuleLoadData` of the PTX, CUDA 13.2 driver 595.84) and (B) through the translated SPIR-V on Intel's OpenCL
runtime (CPU device G�� Iris Xe GPU pending). Every output word compared.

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

## 11. 2026-12-10 G�� GEMM: an nvcc-compiled CUDA SGEMM kernel, translated, bitwise equal to the RTX 8000

`cuda/sgemm.cu` (16x16 `__shared__` tiled SGEMM, `__syncthreads`, `fmaf`) compiled by **nvcc 13.0 -O3 -arch=sm_75**
(`fixtures/suites/sgemm.ptx`, real compiler output: `div.u32`, `bfi.b32`, 32 `ld.shared.f32`, 16 `fma.rn.f32`, tab-
indented params G�� each handled by the translator). 512 x 512 x 512, seeded inputs in [-1, 1]:

| Arm | sum(C) | max abs err vs float64 | max rel err |
|---|---|---|---|
| float64 truth (numpy) | 2982.739709 | G�� | G�� |
| the PTX on Quadro RTX 8000 (CUDA driver API) | 2982.739740 | 3.127e-05 | 1.386e-05 |
| **translated SPIR-V on Intel OpenCL (CPU device)** | **2982.739740** | **3.127e-05** | **1.386e-05** |
| NVIDIA cuBLAS fp32 (torch, TF32 off) on RTX 8000 | 2982.739948 | 1.946e-05 | 1.362e-05 |

RTX 8000 vs Intel: **262,144 / 262,144 words bitwise identical** (sha256:16 `871f1d45daf23fbf`). The kernel itself
runs on Intel G�� no vendor BLAS substitution G�� and is as accurate as cuBLAS. `cl_suites gemm` (128^3) checks every
element vs float64 (max rel 2.9e-6). Records updated in `evidence/` (12 cases). Iris Xe GPU run pending.

## 12. 2026-12-10 G�� libcuda_arc: the CUDA driver API on Intel; ONE binary, NVIDIA and Intel, identical outputs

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

## 13. 2026-12-10 G�� complete suite record (13/13) incl. the GPU-clock performance gate, Intel OpenCL CPU device

`python tools/cl_suites.py --device cpu`: **13/13 suites pass** G�� launch, realfat, compress, multi, loop, reduce, pool,
shfl, simd, stream, isa_cache, gemm, perf (`evidence/suites_intel_cpu_runtime_20261210.json`).
`perf` (family F5 gate, device timestamps, median of 30, N = 16,777,216): translated vectorAdd 3.018 ms vs the
hand-written native-quality baseline (`test/perf_baseline.ll`, now size_t builtins + OpenCL identity so Intel's
compiler accepts it) 2.888 ms -> **ratio 1.045x** (gate <= 2.0; an earlier run measured 1.098x). This is the CPU
device; the Iris Xe GPU-clock ratio is the number that compares with Bare CUDA Metal's 1.446x and is pending.
