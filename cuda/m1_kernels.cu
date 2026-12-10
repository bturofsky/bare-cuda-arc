// Milestone-1 fixtures (llama.cpp CUDA backend prerequisites): by-value struct parameters, per-thread local arrays,
// 2-D grids/blocks, and integer/float/half conversions. Compiled by nvcc (sm_75) to PTX; the SAME PTX runs on the
// RTX 8000 and, translated, on Intel. Outputs are compared bitwise (tools/m1_ab.py).
#include <cuda_fp16.h>

struct S { unsigned a, b, c; float scale; int idx[4]; };   // 28 bytes, align 4: passed by value (.param .b8 [28])

extern "C" __global__ void k_struct(float *out, const float *in, S s, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] * s.scale + (float)(s.idx[i & 3]) + (float)((s.a * (unsigned)i + s.b) % s.c);
}

// a dynamically indexed per-thread array: nvcc places it in local memory (__local_depot)
extern "C" __global__ void k_local(float *out, const float *in, const int *sel, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float arr[16];
  for (int j = 0; j < 16; j++) arr[j] = in[(i * 16 + j) % n] * (float)(j + 1);
  out[i] = arr[sel[i] & 15] - arr[(sel[i] >> 4) & 15];
}

extern "C" __global__ void k_2d(unsigned *out, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < w && y < h) out[y * w + x] = (unsigned)(x * 100000 + y * 10) + threadIdx.y + 3u * blockDim.y + 7u * gridDim.y;
}

extern "C" __global__ void k_cvt(float *of, int *oi, long long *ol, unsigned short *oh, const float *in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = in[i];
  long long L = (long long)i * -7919LL;               // cvt.s64.s32 + mul.lo.s64
  ol[i] = L + (long long)(unsigned)i;                 // cvt.u64.u32
  oi[i] = __float2int_rn(v) + (int)(L >> 40);         // cvt.rni.s32.f32, shr.s64
  __half hv = __float2half_rn(v);                     // cvt.rn.f16.f32
  oh[i] = __half_as_ushort(hv);
  of[i] = __half2float(hv) + (float)i;                // cvt.f32.f16, cvt.rn.f32.s32
}
