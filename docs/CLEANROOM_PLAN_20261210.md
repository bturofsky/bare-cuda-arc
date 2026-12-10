# Plan — llama.cpp's CUDA code without NVIDIA's compiler, headers or libraries (2026-12-10)

## Why
NVIDIA CUDA Toolkit EULA (v13.5, "Last updated: January 26, 2026", read 2026-12-10 at docs.nvidia.com/cuda/eula):
* §1.2 item 8: you "may not reverse engineer, decompile or disassemble any portion of the output generated using SDK
  elements for the purpose of translating such output artifacts to target a non-NVIDIA platform".
* §2.1: "The SDK is licensed for you to develop applications only for use in systems with NVIDIA GPUs."

Today's pipeline translates nvcc's PTX (output generated using SDK elements) to run on Intel: squarely the §1.2(8)
case. Not legal advice; the decision is Ben's. This plan removes NVIDIA's SDK from the path that produces the code we
translate and ship, so the question no longer arises for llama.cpp.

## What already does NOT need NVIDIA
* Runtime layer (libcudart_arc / libcuda_arc / the coming libcublas_arc): our own code; NVIDIA's runtime libraries are
  not used on Intel (that would hit §2.1 directly). Struct layouts were measured with offsetof (no header text copied).
* Translator, SPIR-V pipeline, harness: our code + LLVM / Khronos tools.

## What still does
| Piece | Today | Clean replacement |
|---|---|---|
| Device compiler | nvcc -> PTX | clang (LLVM 21, Apache-2.0 w/ LLVM exception) `-x cuda --cuda-device-only -nocudainc -nocudalib` -> PTX |
| CUDA headers (`cuda_runtime.h`, `cuda_fp16.h`, `cuda_bf16.h`, ...) | NVIDIA's | ours: clang's builtin CUDA headers + a small `bca_cuda/` header set written from the public API docs (types, intrinsics, half/bf16 as clang `_Float16`/`__bf16`) |
| Device math (`expf`, `tanhf`, `erff`, ...) | NVIDIA libdevice (bitcode in the SDK) | LLVM libc built for nvptx64 (`libmgpu`), or our own lowering in the translator for the few functions llama.cpp uses |
| Host compiler for the .cu host side | nvcc -> g++ | clang (CUDA host compilation emits the same `__cudaRegisterFatBinary/__cudaPushCallConfiguration` calls our runtime implements) |
| Fatbin packaging | nvcc's (compressed) | clang's own offload packaging; registry keys follow the bytes clang embeds |
| cuobjdump (PTX extraction) | NVIDIA tool | not needed: clang gives the PTX directly |

## Measured today (spike, bb23, clang 21.1.8; `fixtures/cleanroom/`)
* clang compiles CUDA kernels with **no NVIDIA headers and no libdevice** (`-nocudainc -nocudalib --cuda-path=<empty>`)
  using only clang's builtin CUDA headers + `bca_cuda_min.h` (8 lines).
* `k_reduce` (dynamic shared memory, barriers): clang PTX -> our translator -> opt -> llvm-spirv -> **spirv-val OK**.
* Dialect gaps found (bounded translator work): (1) `.param .u64 .ptr .align 1 NAME` qualifiers — **fixed** (nvcc output
  unaffected, harness 74/74); (2) clang takes the address of a by-value struct param (`mov.b64 %rd, k_scale_param_2`)
  where nvcc reads it with `ld.param [NAME+off]` — open; (3) `expf` -> "no libcall available for fexp" without a math
  library — needs the libdevice replacement above.

## Steps (each ends with a test a different seat can run)
1. Translator: clang PTX dialect — byval param address-taking + survey of clang-built PTX for further gaps.
   Test: the m1-m5 fixtures rebuilt with clang, A/B against the RTX 8000 running the SAME clang PTX (bitwise).
2. Math library: build LLVM libc for nvptx64 on bb23 (or lower the functions llama.cpp uses), link as bitcode.
   Test: k_approx-style ULP checks vs the RTX 8000 running the same clang PTX.
3. Headers: `bca_cuda/` — the subset ggml-cuda includes (measured by preprocessing ggml-cuda with clang -M first).
   Test: every ggml-cuda .cu compiles device-side with `-nocudainc -nocudalib`.
4. llama.cpp build with clang as the CUDA compiler (CMake supports `CMAKE_CUDA_COMPILER=clang++`), host + device,
   linked to our libcudart_arc / libcublas_arc. Test: the same model, same prompt, same seed — token-by-token output and
   perplexity vs the nvcc build on the RTX 8000 (bounded difference, reported as MEASURED).
5. Retire the nvcc/cuobjdump path for llama.cpp; keep nvcc only where a CUDA program arrives prebuilt (record the EULA
   question for that case as Ben's decision).

## Alternative considered
Compile llama.cpp's HIP/CUDA sources straight to SPIR-V with clang's offload support (the chipStar approach), skipping
PTX entirely. Cleaner still, but it bypasses the translator and its bitwise-vs-RTX-8000 method; kept as a fallback if
the clang-PTX dialect work in step 1 turns out large.
