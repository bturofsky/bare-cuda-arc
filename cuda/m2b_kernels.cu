// Milestone-2b fixtures: module-scope device data (a lookup table, like llama.cpp's iq2xxs_grid / kvalues_iq4nl) and
// the device error path llama.cpp uses everywhere (printf then __trap()).
#include <cstdio>

__device__ int lut[16] = {7, -3, 11, 0, 255, -128, 42, 9, 1 << 20, -1, 5, 6, 100000, -99999, 3, 2};
__device__ unsigned long long lut64[4] = {0x0123456789abcdefULL, 0xfedcba9876543210ULL, 1ULL, 0x8000000000000000ULL};

extern "C" __global__ void k_lut(long long *out, const int *idx, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (long long)lut[idx[i] & 15] * 3 + (long long)(lut64[(idx[i] >> 4) & 3] >> 7);
}

extern "C" __global__ void k_trap(float *out, const float *in, int n, int mode) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (mode != 0) {                       // the error path: never taken in the A/B launch (mode 0)
    printf("k_trap: bad mode %d at %d\n", mode, i);
    __trap();
  }
  if (i < n) out[i] = in[i] * 2.0f + 1.0f;
}
