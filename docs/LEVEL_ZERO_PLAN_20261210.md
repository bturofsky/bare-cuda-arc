# Plan — Level Zero backend + precompiled Iris Xe binaries (Ben's GO, 2026-12-10)

Goal: the most direct path Intel hardware allows —
`CUDA program -> our CUDA libraries -> Level Zero -> precompiled Iris Xe machine code -> GPU`,
with the only translation done once, at build time.

## Facts this plan rests on (measured 2026-12-10)
* Level Zero already ran our SPIR-V on the Iris Xe (VERIFIED section 15; `host/suite1_l0_win.c`, Intel's MIT `host/ze_api.h`).
* bb23 has the Level Zero headers + loader, but NO Intel GPU: Level Zero has no CPU device, so **every Level Zero run
  happens on the laptop**. The OpenCL backend stays, as the verification backend on Intel's CPU runtime (bb23) — it is
  the only way to check a build before it reaches the GPU. On the GPU, Level Zero is the path.
* Intel's offline compiler works on bb23 without a GPU: `ocloc 26.05.37020.3` (Ubuntu `intel-ocloc`, MIT/BSD-3;
  IGC `libigc2` 2.28.4, MIT; `libigdgmm12`, BSD-3/Expat — unpacked to /tmp/bca-ocloc, not installed) compiled the rt_test
  module `-device tgllp` (Gen12LP = Iris Xe) to a 42,472-byte native binary.
* Level Zero removes two GPU risks by design: kernel arguments are plain values (64-bit scalars need no SVM-pointer
  call) and `zeKernelSetIndirectAccess` declares memory reached through pointer arrays (cuBLAS / llama.cpp batches).

## Steps
1. **Precompiled binaries (build time).** `tools/fatbin_registry.py build --ocloc` emits `fbN.tgllp.bin` beside
   `fbN.spv`; registry v3 lines carry both. At load: native binary first (`ZE_MODULE_FORMAT_NATIVE`); if the driver
   rejects it (IGC version skew), the SPIR-V is loaded instead and that is REPORTED per module, never silent.
2. **Driver backend split.** `libcuda_arc` gets a backend table (memory, copies, modules, kernels, launch, streams,
   events); `CUDA_ARC_BACKEND=l0|opencl`, default Level Zero when a Level Zero GPU is present. Level Zero mapping:
   device memory `zeMemAllocDevice`, pinned host `zeMemAllocHost`, one in-order immediate command list per stream,
   events from an event pool (record / wait / elapsed via kernel timestamps), dynamic shared memory as a local-size
   argument, the trap/printf buffer as a shared allocation read at synchronisation.
3. **cuBLAS on the driver.** libcublas_arc loads its kernels through a driver hook and launches with `cuLaunchKernel`
   (ABI without the hidden `_ntid_x`), so it runs on either backend unchanged.
4. **GPU gate (laptop).** shim_suite, rt_test_win, cublas_test and the m1-m5 / printf A/B sets, on Level Zero, with the
   module source (native / SPIR-V fallback) recorded for each; red controls as before. Then the same on OpenCL-GPU for
   comparison, and timing: native-binary load vs SPIR-V load.

Each step ends with a test a different seat can run; steps 2-3 are verified on bb23 through the OpenCL backend (CPU)
for regressions and only proven for Level Zero by step 4.
