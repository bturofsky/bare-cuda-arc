# Roadmap — Bare CUDA Arc

Each phase ships with a green structured gate (`make test`) and updates
VERIFIED.md with live measurements.

## Phase 1 (shipped, v0): the hardware-free SPIR-V lane

- [x] Portability scanner over real nvcc 12.4 fatbins with SPIR-V feasibility
      profiles — verdict FULLY PORTABLE v0 on the family fixture
- [x] PTX → LLVM IR translator (spir64, OpenCL kernel conventions), honesty
      hard-fails
- [x] Full LLVM optimization + `llvm-spirv` to validated SPIR-V binaries for
      three Arc profiles (A770 / B580 / Flex 170)
- [x] Khronos validator gate (spirv-val per target env + structural checks),
      negative-tested
- [x] Target pull-down, `make doctor`, 27-check harness, `-Werror` builds

## Phase 2 (next): the hardware gate on the Arc host

### 2026-12-10 — first live Intel host: Iris Xe (Gen12LP), suite 1 staged
- [x] Translator fix: `%tid.x` -> `get_local_id(0)` (was `get_global_id`, which double-counted the block offset
      on every multi-block launch; single-block fixtures hid it). Same fix in bare-cuda-adreno.
- [x] `targets/iris-xe.mk` (SPIR-V capped at 1.2 until the live probe reads CL_DEVICE_IL_VERSION).
- [x] `tools/cl_host.py`: stdlib + ctypes against the vendor OpenCL ICD (no installs): device probe, suite 1
      (N = 1,000,003 over 3,907 work-groups, every element vs CPU truth), red controls R1 corrupted element,
      R2 wrong `_ntid_x`, R3 truncated SPIR-V, R4 pre-fix artifact must fail; per-launch A1 receipts.
- [x] `hw/iris-xe/` bundle (`scripts/build_iris_hw_bundle.sh`, sha256 manifest).
- [ ] Run on the Iris Xe laptop; record the probe + result in VERIFIED.md (not claimed until it runs).
- [ ] Then, following Bare CUDA Metal's ladder: bar.sync + shared-memory reductions, warp shuffles (sub-groups),
      atomics, then cuBLAS GEMM mapped to oneMKL, each element-verified and compared against the RTX 8000.

Trigger: a Linux host with intel-compute-runtime + clinfo + Level Zero.

- [x] **program-binary ISA cache (shipped — family F4/A2):**
      `tools/isa_cache.c` compiles the fixture kernel through the vendor
      driver, captures the DRIVER-COMPILED binary via
      `CL_PROGRAM_BINARIES`, caches it, and reload-verifies with
      `clCreateProgramWithBinary` — warm launches never compile IR (the
      sanctioned thin path; proven live, honest PENDING without a device)
- [ ] host-load: `clCreateProgramWithIL(build/arc-a770/vectorAdd.spv)` +
      launch, element-verified vs CPU truth (the v1 acceptance suite)
- [ ] Xe core census: grid-stride + local-memory reduction across EUs
- [ ] zero-copy: `CL_MEM_ALLOC_HOST_PTR` path vs device copy, timed on GPU
      clocks (the family measurement discipline)
- [ ] Battlemage cross-check: same suites on the B580 profile

## Phase 3: the deeper census (scanner-ordered)

- [ ] subgroup shuffles: `shfl.*` → `OpGroupNonUniformShuffle*`
- [ ] barriers + shared memory: `bar.sync`/`ld.local` → `OpControlBarrier` +
      Workgroup storage
- [ ] atomics: `atom.add.u32` → `OpAtomicIAdd`
- [ ] multi-kernel modules + typed parameter binding (the Metal sibling's
      v2.3 pattern)
- [ ] Level Zero multi-device lane (Flex 170 class)

## Phase 4: the family bridge

Shared acceptance harness across Bare CUDA Metal / ROCm / Arc / Adreno —
one CUDA workload spec, four native backends, one verification record.

## A6 (roadmap): the source lane

Unmodified CUDA C++ / OpenCL C source compilation: `clang -x cl --target=spir64`
(the LLVM SPIR-V path needs only the OpenCL headers, not a full vendor SDK)
-> SPIR-V -> our existing validator + harness. Host-gated (A1 hardware
first); staged here honestly rather than faked.
Progress 2026-12-10 (milestone 1, VERIFIED.md section 18): 9 -> 47 kernels translate; struct params + local memory +
2-D + conversions verified bitwise vs the RTX 8000 on Intel's runtime. Next: printf/trap as a host-visible abort
(not silent), dynamic `extern .shared`, ftz math, warp-level ops (`bar.warp.sync`, `prmt`, `dp4a`), then re-survey.
Progress 2026-12-10 (milestone 2, VERIFIED.md sections 19-20): 47 -> 1,924 of 7,112 kernels (27%), 8 modules complete;
dynamic + generic shared memory, module lookup tables, trap/printf as a host-visible abort, all bitwise vs the
RTX 8000. Next (2c): exact .ftz float semantics (flush subnormal inputs/outputs), bar.warp.sync, vector mov packing
(half2 {lo,hi}, named inline-asm regs), prmt, mul.wide.u16, dp4a, popc; then tensor cores (ldmatrix/mma).
Progress 2026-12-10 (milestones 2c-5, VERIFIED.md sections 21-26): 1,924 -> 7,000 of 7,112 kernels (98.4%), 116 of 141
modules complete, every kernel counted only if it passes spirv-val. Exact ftz/NaN/min/max, bit ops, warp vote, tensor
cores (mma/ldmatrix/movmatrix), half arithmetic, round-toward-zero add, block votes, fences; inline-asm register
scopes fixed (411 kernels had been silently mis-scoped). Next: the last 112 (printf format tracing, wmma.load
m8n32k16, volatile/relaxed stores, shared atomics, partial-warp masks, rcp.rn), the Iris Xe GPU run of m1-m5, then
the CUDA runtime API surface (cudaMalloc/Memcpy/streams) and cuBLAS GEMM for an end-to-end llama.cpp launch.
