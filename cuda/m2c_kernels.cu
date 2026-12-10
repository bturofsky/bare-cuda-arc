// Milestone-2c fixtures (nvcc --ftz=true): exact .ftz float semantics, NVIDIA min/max, byte/bit ops, warp vote/sync,
// packed half2 moves — all bitwise vs the RTX 8000; plus approximate intrinsics (checked in ULPs, not bitwise).
#include <cuda_fp16.h>

extern "C" __global__ void k_ftz(float *out, const float *a, const float *b, const float *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i], y = b[i], z = c[i];
  float r = fmaf(x, y, z) + x * y - z;
  r += fmaxf(x, y) - fminf(y, z) + fabsf(x) - (-y);
  out[4 * i] = r; out[4 * i + 1] = fmaxf(x, y); out[4 * i + 2] = fminf(x, z); out[4 * i + 3] = x * y;
}

extern "C" __global__ void k_bits(unsigned *out, const unsigned *a, const unsigned *b, const unsigned *s, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned x = a[i], y = b[i], sel = s[i], bf;
  asm("bfe.u32 %0, %1, %2, %3;" : "=r"(bf) : "r"(x), "r"(sel & 31), "r"((sel >> 5) & 31));
  int sbf;
  asm("bfe.s32 %0, %1, %2, %3;" : "=r"(sbf) : "r"(x), "r"((sel >> 10) & 31), "r"((sel >> 15) & 31));
  unsigned short u1 = (unsigned short)x, u2 = (unsigned short)y;
  unsigned long long w = ((unsigned long long)x << 32) | y;
  out[8 * i + 0] = __byte_perm(x, y, sel);
  out[8 * i + 1] = (unsigned)__dp4a((int)x, (int)y, (int)sel);
  out[8 * i + 2] = __popc(x) + __popcll(w) * 64;
  out[8 * i + 3] = __clz(x) | (__clzll(w) << 8);
  out[8 * i + 4] = (unsigned)(__umul64hi(w, w ^ 0x9e3779b97f4a7c15ULL) >> 13);
  out[8 * i + 5] = bf;
  out[8 * i + 6] = (unsigned)sbf;
  out[8 * i + 7] = (unsigned)u1 * (unsigned)u2;
}

extern "C" __global__ void k_warp(unsigned *out, const int *v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int x = i < n ? v[i] : 0;
  __syncwarp();
  unsigned bal = __ballot_sync(0xffffffffu, x > 0);
  int all = __all_sync(0xffffffffu, x != 0), any = __any_sync(0xffffffffu, x > 1000);
  if (i < n) out[i] = bal ^ ((unsigned)all << 31) ^ ((unsigned)any << 30);
}

extern "C" __global__ void k_half2(unsigned *out, const unsigned short *h, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  __half a = __ushort_as_half(h[2 * i]), b = __ushort_as_half(h[2 * i + 1]);
  __half2 p = __halves2half2(a, b);
  __half lo = __low2half(p), hi = __high2half(p);
  __half2 q = __halves2half2(hi, lo);
  unsigned bits = *reinterpret_cast<unsigned *>(&q);
  out[i] = bits ^ (unsigned)__half_as_ushort(lo);
}

extern "C" __global__ void k_approx(float *out, const float *a, const float *b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i], y = b[i];
  out[7 * i + 0] = exp2f(x);
  out[7 * i + 1] = __log2f(fabsf(y) + 1e-3f);
  out[7 * i + 2] = __fdividef(x, y);
  out[7 * i + 3] = rsqrtf(fabsf(y) + 1e-3f);
  out[7 * i + 4] = __sinf(x);
  out[7 * i + 5] = __cosf(x);
  out[7 * i + 6] = tanhf(x);
}

// every float compare form, ordered and unordered, fed NaN / inf / +-0 (PTX ne is ORDERED; !(x<y) is setp.geu)
extern "C" __global__ void k_cmp(unsigned *out, const float *a, const float *b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i], y = b[i];
  unsigned r = (unsigned)(x == y) | (unsigned)(x != y) << 1 | (unsigned)(x < y) << 2 | (unsigned)(x <= y) << 3 |
               (unsigned)(x > y) << 4 | (unsigned)(x >= y) << 5 | (unsigned)!(x < y) << 6 | (unsigned)!(x >= y) << 7 |
               (unsigned)!(x > y) << 8 | (unsigned)!(x <= y) << 9 | (unsigned)isnan(x) << 10 | (unsigned)(!isnan(x) && !isnan(y)) << 11;
  out[i] = r;
}
