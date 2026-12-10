// Milestone-6 fixtures: the instructions llama.cpp's last modules needed (CUB scans/sorts, all-reduce, count_equal,
// mxfp4 quantize, flash-attention reductions). Bitwise vs the RTX 8000 (tools/m1_ab.py, BCA_FIXTURE_SET=m6).
#include <cuda_fp16.h>

__device__ unsigned g_sink;

// volatile + relaxed stores/loads, red.global.add (atomicAdd with the result unused), scalar __shared__,
// shared atomics (atom/red.shared.add), nanosleep, exit on a predicated path
extern "C" __global__ void k_mem(unsigned *out, unsigned *acc, const unsigned *in, int n) {
  __shared__ unsigned s_count;                       // scalar shared variable
  __shared__ volatile unsigned s_v[256];
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  if (t == 0) s_count = 0;
  __syncthreads();
  unsigned v = i < n ? in[i] : 0;
  s_v[t] = v * 3u;                                   // st.volatile.shared
  asm volatile("red.shared.add.u32 [%0], %1;" ::"r"((unsigned)__cvta_generic_to_shared(&s_count)), "r"(v & 7u));  // red.shared.add
  __nanosleep(10);
  __syncthreads();
  unsigned old = atomicAdd(&s_count, 0u);            // atom.shared.add (result used): the block total, deterministic
  if (i >= n) asm volatile("exit;");                 // exit = ret
  unsigned w = s_v[(t + 1) & 255];                   // ld.volatile.shared
  asm volatile("st.relaxed.gpu.u32 [%0], %1;" ::"l"(out + 2 * i), "r"(w));
  unsigned r;
  asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(r) : "l"(out + 2 * i));
  out[2 * i + 1] = r ^ (old << 8);
  asm volatile("red.global.add.u32 [%0], %1;" ::"l"(acc + (i & 15)), "r"(v));      // red.global.add.u32 (CUDA 12.8 form)
}

// rcp.rn.f32, brev.b32, lane masks
extern "C" __global__ void k_bits(unsigned *out, const float *x, const unsigned *u, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float r = __frcp_rn(x[i]);
  unsigned eq, lt, le, gt, ge;
  asm("mov.u32 %0, %%lanemask_eq;" : "=r"(eq)); asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt));
  asm("mov.u32 %0, %%lanemask_le;" : "=r"(le)); asm("mov.u32 %0, %%lanemask_gt;" : "=r"(gt));
  asm("mov.u32 %0, %%lanemask_ge;" : "=r"(ge));
  out[8 * i + 0] = __float_as_uint(r); out[8 * i + 1] = __brev(u[i]);
  out[8 * i + 2] = eq; out[8 * i + 3] = lt; out[8 * i + 4] = le; out[8 * i + 5] = gt; out[8 * i + 6] = ge;
  out[8 * i + 7] = __brev(u[i] ^ 0x80000001u);
}

// partial-mask warp ops (the mask = all lanes that take this path) and CUB's one-line `d|p` shuffle idiom
extern "C" __global__ void k_warp(unsigned *out, const float *x, const int *sel, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = i < n ? x[i] : 0.f;
  int lane = threadIdx.x & 31;
  unsigned mask = 0x0000ffffu;                       // low half of the warp
  unsigned b = 0xdeadbeefu; float s = -1.f;
  if (lane < 16) {
    b = __ballot_sync(mask, sel[i] > 0);            // vote.sync.ballot.b32 with a partial mask
    s = __shfl_sync(mask, v, (lane + 3) & 15);      // shfl with a partial mask
    __syncwarp(mask);                                // bar.warp.sync with a partial mask
  }
  float r0;                                          // CUB WarpReduceShfl::ReduceStep, verbatim form
  asm volatile("{ .reg .f32 r0; .reg .pred p; shfl.sync.down.b32 r0|p, %1, %2, %3, %4; @p add.f32 r0, r0, %1; mov.f32 %0, r0;}"
               : "=f"(r0) : "f"(v), "r"(1), "r"(31), "r"(0xffffffff));
  if (i < n) { out[4 * i] = b; out[4 * i + 1] = __float_as_uint(s); out[4 * i + 2] = __float_as_uint(r0); out[4 * i + 3] = lane; }
}
