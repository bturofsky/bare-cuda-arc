#include "bca_cuda_min.h"
typedef long long int64_t;
struct Shape { int64_t ne0, ne1; float scale; int pad; };
extern "C" __global__ void k_scale(float *y, const float *x, Shape s, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i] * s.scale + (float)((i % s.ne0) * s.ne1);
}
extern "C" __global__ void k_reduce(float *out, const float *in, int n) {
  extern __shared__ float buf[];
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  buf[t] = i < n ? in[i] : 0.0f;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) buf[t] += buf[t + s]; __syncthreads(); }
  if (t == 0) out[blockIdx.x] = buf[0];
}
extern "C" __global__ void k_exp(float *y, const float *x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = bca_expf(x[i]);
}
