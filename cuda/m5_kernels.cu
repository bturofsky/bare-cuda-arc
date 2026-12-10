// Milestone-5 fixtures (nvcc default, no --ftz): half arithmetic (f16 and packed f16x2 add/sub/mul/fma, IEEE RNE,
// subnormals kept, canonical NaN), round-toward-zero float add/sub, block-wide predicate reductions (bar.red), and
// memory fences. Outputs are raw bits, compared bitwise against the RTX 8000 (tools/m1_ab.py, BCA_FIXTURE_SET=m5).
#include <cuda_fp16.h>

extern "C" __global__ void k_h16(unsigned short *out, const __half *a, const __half *b, const __half *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  __half x = a[i], y = b[i], z = c[i];
  out[4 * i + 0] = __half_as_ushort(__hadd(x, y));
  out[4 * i + 1] = __half_as_ushort(__hsub(x, y));
  out[4 * i + 2] = __half_as_ushort(__hmul(x, y));
  out[4 * i + 3] = __half_as_ushort(__hfma(x, y, z));
}

extern "C" __global__ void k_h2(unsigned *out, const __half2 *a, const __half2 *b, const __half2 *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  __half2 x = a[i], y = b[i], z = c[i];
  __half2 r[4] = {__hadd2(x, y), __hsub2(x, y), __hmul2(x, y), __hfma2(x, y, z)};
  for (int k = 0; k < 4; k++) out[4 * i + k] = *reinterpret_cast<unsigned *>(&r[k]);
}

extern "C" __global__ void k_rz(float *out, const float *a, const float *b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[2 * i + 0] = __fadd_rz(a[i], b[i]);
  out[2 * i + 1] = __fsub_rz(a[i], b[i]);
}

extern "C" __global__ void k_barred(int *out, const int *in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int p = i < n ? in[i] : 0;
  int o = __syncthreads_or(p), a = __syncthreads_and(p), cnt = __syncthreads_count(p);
  if (i < n) { out[3 * i + 0] = o; out[3 * i + 1] = a; out[3 * i + 2] = cnt; }
}

// Fences: single-block producer/consumer through shared and global memory. The result is deterministic either way
// (the barrier orders it); this proves the fence forms translate, load and run, not that they order anything.
extern "C" __global__ void k_fence(int *out, int *scratch, const int *in, int n) {
  __shared__ int s[256];
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  int v = i < n ? in[i] : 0;
  s[t] = v * 3;
  __threadfence_block();
  scratch[i] = v ^ 0x5a5a;
  __threadfence();
  __threadfence_system();
  __syncthreads();
  if (i < n) out[i] = s[(t + 1) & 255] + scratch[blockIdx.x * blockDim.x + ((t + 7) & 255)];
}
