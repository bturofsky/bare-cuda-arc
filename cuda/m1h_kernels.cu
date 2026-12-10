// f16 <-> f32 conversion fixtures: every half pattern (h2f) and every rounding boundary between consecutive halves
// (f2h), bitwise vs the RTX 8000. Found necessary by the Iris Xe gate: the driver's half conversion skipped rounding.
#include <cuda_fp16.h>
extern "C" __global__ void k_h2f(float *out, const unsigned short *in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __half2float(__ushort_as_half(in[i]));
}
extern "C" __global__ void k_f2h(unsigned short *out, const float *in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __half_as_ushort(__float2half_rn(in[i]));
}
