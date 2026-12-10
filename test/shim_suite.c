/*
 * shim_suite.c — an ordinary CUDA driver-API program (built against NVIDIA's <cuda.h>, linked against libcuda).
 * The SAME binary runs on NVIDIA (real libcuda.so.1) and on Intel (Bare CUDA Arc's libcuda_arc as libcuda.so.1,
 * selected only by the loader path). Every result is checked against a CPU computation of the SAME operations in the
 * SAME order (so the expectation is exact), and FNV-1a-64 hashes of every output are printed for cross-vendor
 * comparison.   usage: shim_suite <module.ptx>
 */
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char *s_; cuGetErrorName(r_, &s_); \
  printf("FAIL %s -> %s\n", #x, s_); exit(2); } } while (0)
#define EXPECT(c, msg) do { if (c) printf("  ok   %s\n", msg); else { printf("  FAIL %s\n", msg); fails++; } } while (0)

static uint64_t fnv(const void *p, size_t n) {
  const unsigned char *b = p; uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
  return h;
}
static uint32_t lcg = 20261210u;
static float rnd(void) { lcg = lcg * 1664525u + 1013904223u; return (float)((lcg >> 8) & 0xffff) / 655.36f - 50.0f + (float)(lcg & 0xff) * 0.0001f; }

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s module.ptx\n", argv[0]); return 2; }
  FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 2; }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  char *ptx = calloc(1, (size_t)n + 1);
  if (fread(ptx, 1, (size_t)n, f) != (size_t)n) return 2;
  fclose(f);

  CUdevice dev; CUcontext ctx; char name[256];
  CK(cuInit(0)); CK(cuDeviceGet(&dev, 0)); CK(cuDeviceGetName(name, sizeof name, dev));
  CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  printf("device: %s\n", name);
  CUmodule mod; CK(cuModuleLoadData(&mod, ptx));
  CUfunction kvadd, kscale, kred, kwarp, kcount;
  CK(cuModuleGetFunction(&kvadd, mod, "vadd")); CK(cuModuleGetFunction(&kscale, mod, "scale"));
  CK(cuModuleGetFunction(&kred, mod, "block_reduce")); CK(cuModuleGetFunction(&kwarp, mod, "warp_sum"));
  CK(cuModuleGetFunction(&kcount, mod, "count"));
  uint64_t H[5];

  /* 1. vadd, N = 1,000,003 (many blocks, ragged tail) */
  {
    int N = 1000003; size_t B = (size_t)N * 4;
    float *a = malloc(B), *b = malloc(B), *c = malloc(B);
    for (int i = 0; i < N; i++) { a[i] = rnd(); b[i] = rnd(); }
    CUdeviceptr da, db, dc; CK(cuMemAlloc(&da, B)); CK(cuMemAlloc(&db, B)); CK(cuMemAlloc(&dc, B));
    CK(cuMemcpyHtoD(da, a, B)); CK(cuMemcpyHtoD(db, b, B)); CK(cuMemsetD32(dc, 0, (size_t)N));
    void *p[] = {&da, &db, &dc, &N};
    CK(cuLaunchKernel(kvadd, (unsigned)((N + 255) / 256), 1, 1, 256, 1, 1, 0, 0, p, 0)); CK(cuCtxSynchronize());
    CK(cuMemcpyDtoH(c, dc, B));
    int bad = 0; for (int i = 0; i < N; i++) if (c[i] != a[i] + b[i]) bad++;
    EXPECT(bad == 0, "vadd 1,000,003 elements over 3,907 blocks: exact");
    H[0] = fnv(c, B);
    /* events + a second launch on a created stream */
    CUevent e0, e1; CUstream st; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0)); CK(cuStreamCreate(&st, 0));
    CK(cuEventRecord(e0, st));
    CK(cuLaunchKernel(kvadd, (unsigned)((N + 255) / 256), 1, 1, 256, 1, 1, 0, st, p, 0));
    CK(cuEventRecord(e1, st)); CK(cuStreamSynchronize(st)); CK(cuEventSynchronize(e1));
    float ms = 0; CK(cuEventElapsedTime(&ms, e0, e1));
    EXPECT(ms > 0.0f, "stream launch + event timing: elapsed > 0");
    printf("       vadd on stream: %.3f ms (events)\n", ms);
    CK(cuEventDestroy(e0)); CK(cuEventDestroy(e1)); CK(cuStreamDestroy(st));
    CK(cuMemFree(da)); CK(cuMemFree(db)); CK(cuMemFree(dc)); free(a); free(b); free(c);
  }
  /* 2. scale: grid-stride loop with gridDim, f32 scalar argument */
  {
    int N = 1 << 20; size_t B = (size_t)N * 4; float s = 1.0009765625f;
    float *x = malloc(B), *y = malloc(B);
    for (int i = 0; i < N; i++) x[i] = rnd();
    CUdeviceptr dx; CK(cuMemAlloc(&dx, B)); CK(cuMemcpyHtoD(dx, x, B));
    void *p[] = {&dx, &s, &N};
    CK(cuLaunchKernel(kscale, 64, 1, 1, 256, 1, 1, 0, 0, p, 0)); CK(cuCtxSynchronize());
    CK(cuMemcpyDtoH(y, dx, B));
    int bad = 0; for (int i = 0; i < N; i++) if (y[i] != x[i] * s) bad++;
    EXPECT(bad == 0, "scale 1,048,576 by 16,384 threads x 64 iterations (grid-stride, f32 arg): exact");
    H[1] = fnv(y, B); CK(cuMemFree(dx)); free(x); free(y);
  }
  /* 3. block_reduce: __shared__ tree + __syncthreads, CPU replays the same tree order */
  {
    int N = 65536, G = N / 256; size_t B = (size_t)N * 4;
    float *x = malloc(B), out[256], want[256];
    for (int i = 0; i < N; i++) x[i] = rnd();
    for (int g = 0; g < G; g++) {
      float s[256]; memcpy(s, x + g * 256, sizeof s);
      for (int k = 128; k > 0; k >>= 1) for (int t = 0; t < k; t++) s[t] += s[t + k];
      want[g] = s[0];
    }
    CUdeviceptr dx, dout; CK(cuMemAlloc(&dx, B)); CK(cuMemAlloc(&dout, sizeof out)); CK(cuMemcpyHtoD(dx, x, B));
    void *p[] = {&dx, &dout, &N};
    CK(cuLaunchKernel(kred, (unsigned)G, 1, 1, 256, 1, 1, 0, 0, p, 0)); CK(cuCtxSynchronize());
    CK(cuMemcpyDtoH(out, dout, sizeof out));
    int bad = 0; for (int g = 0; g < G; g++) if (out[g] != want[g]) bad++;
    EXPECT(bad == 0, "block_reduce 256 blocks: __shared__ tree == CPU replay of the same order, bitwise");
    H[2] = fnv(out, sizeof out); CK(cuMemFree(dx)); CK(cuMemFree(dout)); free(x);
  }
  /* 4. warp_sum: __shfl_xor_sync butterfly, CPU replays the butterfly */
  {
    int N = 4096; size_t B = (size_t)N * 4;
    float *x = malloc(B), *y = malloc(B), *w = malloc(B);
    for (int i = 0; i < N; i++) x[i] = rnd();
    for (int base = 0; base < N; base += 32) {
      float v[32]; memcpy(v, x + base, sizeof v);
      for (int o = 16; o > 0; o >>= 1) { float t[32]; for (int l = 0; l < 32; l++) t[l] = v[l] + v[l ^ o]; memcpy(v, t, sizeof v); }
      memcpy(w + base, v, sizeof v);
    }
    CUdeviceptr dx, dy; CK(cuMemAlloc(&dx, B)); CK(cuMemAlloc(&dy, B)); CK(cuMemcpyHtoD(dx, x, B));
    void *p[] = {&dx, &dy, &N};
    CK(cuLaunchKernel(kwarp, (unsigned)(N / 256), 1, 1, 256, 1, 1, 0, 0, p, 0)); CK(cuCtxSynchronize());
    CK(cuMemcpyDtoH(y, dy, B));
    int bad = 0; for (int i = 0; i < N; i++) if (y[i] != w[i]) bad++;
    EXPECT(bad == 0, "warp_sum __shfl_xor_sync butterfly over 128 warps == CPU replay, bitwise");
    H[3] = fnv(y, B); CK(cuMemFree(dx)); CK(cuMemFree(dy)); free(x); free(y); free(w);
  }
  /* 5. count: atomicAdd from 16,384 threads */
  {
    unsigned c = 0; CUdeviceptr dc; CK(cuMemAlloc(&dc, 4)); CK(cuMemsetD32(dc, 0, 1));
    void *p[] = {&dc};
    CK(cuLaunchKernel(kcount, 64, 1, 1, 256, 1, 1, 0, 0, p, 0)); CK(cuCtxSynchronize());
    CK(cuMemcpyDtoH(&c, dc, 4));
    EXPECT(c == 16384u, "atomicAdd from 16,384 threads == 16384");
    H[4] = fnv(&c, 4); CK(cuMemFree(dc));
  }
  /* honesty: a module the shim has no AOT artifact for must be refused (NVIDIA would JIT it — skip there) */
  if (strstr(name, "Bare CUDA Arc")) {
    ptx[n - 1] = ptx[n - 1] == '\n' ? ' ' : '\n';                               /* one byte changed -> new image */
    CUmodule m2; CUresult r = cuModuleLoadData(&m2, ptx);
    EXPECT(r == CUDA_ERROR_NOT_SUPPORTED, "module without AOT SPIR-V -> CUDA_ERROR_NOT_SUPPORTED (no run-time translation)");
    CUfunction kf; void *pp[] = {0};
    EXPECT(cuLaunchKernel(kcount, 1, 2, 1, 32, 1, 1, 0, 0, pp, 0) == CUDA_ERROR_NOT_SUPPORTED, "2-D grid -> CUDA_ERROR_NOT_SUPPORTED");
    (void)kf;
  }
  CK(cuModuleUnload(mod)); CK(cuDevicePrimaryCtxRelease(dev));
  printf("HASHES vadd=%016llx scale=%016llx reduce=%016llx warp=%016llx count=%016llx\n",
         (unsigned long long)H[0], (unsigned long long)H[1], (unsigned long long)H[2], (unsigned long long)H[3], (unsigned long long)H[4]);
  printf("SHIM SUITE: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
