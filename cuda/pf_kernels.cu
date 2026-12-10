// Device printf corpus: the RTX 8000's own printf output is the reference; Bare CUDA Arc must reproduce it byte for
// byte (single-thread kernel exactly; multi-thread kernel as a sorted line set, CUDA leaves thread order unspecified).
#include <cstdio>
#include <cmath>

__device__ const char names[3][8] = {"alpha", "beta", "gamma"};

extern "C" __global__ void k_printf(const float *f, const int *iv, int which) {
  if (blockIdx.x || threadIdx.x) return;
  int a = iv[0], b = iv[1];
  unsigned u = (unsigned)iv[2];
  long long L = (long long)iv[3] * 1000003LL;
  unsigned long long U = 0xfedcba9876543210ULL ^ (unsigned long long)(unsigned)iv[4];
  printf("ints: %d %i %u %x %X %o|%5d|%-5d|%05d|%+d|% d\n", a, b, u, u, u, u, a, a, a, a, a);
  printf("longs: %lld %llu %llx %ld %lu\n", L, U, U, (long)L, (unsigned long)U);
  printf("short/char: %hd %hhd %hu %c%c%c\n", (short)a, (char)b, (unsigned short)u, 'C', 'U', 'D');
  printf("floats: %f %.3f %10.2f %-10.1f| %e %.2E %g %G\n", f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
  printf("specials: %f %f %f %e %g %f\n", f[8], f[9], f[10], f[11], f[12], f[13]);
  printf("hexfloat: %a %A %.2a\n", f[0], f[4], f[1]);
  printf("strings: [%s] [%10s] [%-6s] [%.3s] [%s]\n", "literal", names[which % 3], names[(which + 1) % 3], names[2], "");
  printf("star: [%*d] [%.*f] %%done\n", 7, a, 2, f[1]);
  printf("no args at all\n");
}

extern "C" __global__ void k_printf_mt(const int *iv) {
  printf("block %d thread %d value %d\n", (int)blockIdx.x, (int)threadIdx.x, iv[blockIdx.x * blockDim.x + threadIdx.x]);
}
