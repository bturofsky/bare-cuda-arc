/*
 * rt_test_win — the runtime-layer test (cuda/rt_test.cu) for Windows, where there is no nvcc to rebuild it.
 *
 * Does exactly what nvcc's generated host code does, in C: registers the SAME fatbin bytes nvcc embedded in rt_test
 * (fixtures/rt/rt_test_fb1.fatbin, sha256 2b668525…, so the same registry line + SPIR-V), registers the same kernels
 * by their mangled names, and launches them through cudaLaunchKernel with the same arguments. Same checks, same
 * order, same FNV checksums: its output must equal the RTX 8000 lines of evidence/rt1/rt_test_rtx8000_20261210.txt
 * (device name aside). Linked against cudart64_12.dll (Windows) or libcudart.so.12 (Linux), like any CUDA program.
 * Build: cc -O2 test/rt_test_win.c build/rt_test_fb1.c -o rt_test_win -lcudart   (build/rt_test_fb1.c from
 * scripts/build_rt_test_win.sh: the fatbin as a byte array).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int cudaError_t;
typedef struct { unsigned x, y, z; } dim3;
typedef void *cudaStream_t;
typedef void *cudaEvent_t;
extern const unsigned char rt_test_fb1[];   /* 8-byte aligned, as nvcc places .nv_fatbin */

void **__cudaRegisterFatBinary(void *);
void __cudaRegisterFatBinaryEnd(void **);
void __cudaRegisterFunction(void **, const char *, char *, const char *, int, void *, void *, void *, void *, int *);
cudaError_t cudaLaunchKernel(const void *, dim3, dim3, void **, size_t, cudaStream_t);
cudaError_t cudaGetDeviceCount(int *);
cudaError_t cudaGetDeviceProperties_v2(void *, int);
cudaError_t cudaMalloc(void **, size_t);
cudaError_t cudaMallocHost(void **, size_t);
cudaError_t cudaMemcpy(void *, const void *, size_t, int);
cudaError_t cudaMemcpyAsync(void *, const void *, size_t, int, cudaStream_t);
cudaError_t cudaMemcpy2DAsync(void *, size_t, const void *, size_t, size_t, size_t, int, cudaStream_t);
cudaError_t cudaMemset(void *, int, size_t);
cudaError_t cudaMemsetAsync(void *, int, size_t, cudaStream_t);
cudaError_t cudaMemGetInfo(size_t *, size_t *);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *, unsigned);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *, unsigned);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t);
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaGetLastError(void);
const char *cudaGetErrorString(cudaError_t);

/* host-side stub addresses: nvcc uses the address of each kernel's host stub as its handle; any unique address works */
static char k_scale, k_grid2d, k_reduce, k_add, k_trap;
typedef struct { int64_t ne0, ne1; float scale; int pad; } Shape;   /* 24 bytes, as the PTX .param .b8 [24] */

static uint64_t fnv(const void *p, size_t n) {
  const unsigned char *b = p; uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
  return h;
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != 0) { printf("FAIL %s: %s (%d)\n", #x, cudaGetErrorString(e_), (int)e_); return 1; } } while (0)
static dim3 d3(unsigned x, unsigned y, unsigned z) { dim3 d = {x, y, z}; return d; }

int main(void) {
  struct { int magic, version; const void *data; void *unused; } wrapper = {0x466243b1, 1, rt_test_fb1, NULL};
  void **h = __cudaRegisterFatBinary(&wrapper);
  __cudaRegisterFunction(h, &k_scale, "_Z7k_scalePfPKf5Shapel", "_Z7k_scalePfPKf5Shapel", -1, 0, 0, 0, 0, 0);
  __cudaRegisterFunction(h, &k_grid2d, "_Z8k_grid2dPii", "_Z8k_grid2dPii", -1, 0, 0, 0, 0, 0);
  __cudaRegisterFunction(h, &k_reduce, "_Z8k_reducePfPKfi", "_Z8k_reducePfPKfi", -1, 0, 0, 0, 0, 0);
  __cudaRegisterFunction(h, &k_add, "_Z5k_addPfPKfi", "_Z5k_addPfPKfi", -1, 0, 0, 0, 0, 0);
  __cudaRegisterFunction(h, &k_trap, "_Z6k_trapPii", "_Z6k_trapPii", -1, 0, 0, 0, 0, 0);
  __cudaRegisterFatBinaryEnd(h);

  int nd = 0; CK(cudaGetDeviceCount(&nd)); printf("devices %d\n", nd);
  static unsigned char prop[1032];
  CK(cudaGetDeviceProperties_v2(prop, 0));
  int warp, major, minor, mtpb; size_t smem;
  memcpy(&warp, prop + 308, 4); memcpy(&major, prop + 360, 4); memcpy(&minor, prop + 364, 4);
  memcpy(&mtpb, prop + 320, 4); memcpy(&smem, prop + 296, 8);
  printf("device-name %s\n", (char *)prop);
  printf("props warp=%d cc=%d.%d threadsPerBlock>=256:%d smem>=32K:%d\n", warp, major, minor, mtpb >= 256, smem >= 32768);

  const int64_t n = 1 << 20;
  float *hx = malloc(n * 4), *hy = malloc(n * 4);
  for (int64_t i = 0; i < n; i++) hx[i] = (float)((i * 2654435761u) % 1000) * 0.001f - 0.5f;
  float *dx, *dy; CK(cudaMalloc((void **)&dx, n * 4)); CK(cudaMalloc((void **)&dy, n * 4));
  CK(cudaMemcpy(dx, hx, n * 4, 1));
  Shape s = {1000, 3, 1.5f, 0};
  int64_t nn = n;
  { void *a[] = {&dy, &dx, &s, &nn}; CK(cudaLaunchKernel(&k_scale, d3((unsigned)((n + 255) / 256), 1, 1), d3(256, 1, 1), a, 0, 0)); }
  CK(cudaGetLastError());
  CK(cudaMemcpy(hy, dy, n * 4, 2));
  printf("scale %016llx\n", (unsigned long long)fnv(hy, n * 4));

  enum { W = 64, H = 48 }; int *dg, hg[W * H], w = W;
  CK(cudaMalloc((void **)&dg, sizeof hg)); CK(cudaMemset(dg, 0xff, sizeof hg));
  { void *a[] = {&dg, &w}; CK(cudaLaunchKernel(&k_grid2d, d3(W / 16, H / 8, 1), d3(16, 8, 1), a, 0, 0)); }
  CK(cudaMemcpy(hg, dg, sizeof hg, 2));
  printf("grid2d %016llx\n", (unsigned long long)fnv(hg, sizeof hg));

  float *dr; int nb = (int)(n / 256), ni = (int)n; CK(cudaMalloc((void **)&dr, nb * 4));
  { void *a[] = {&dr, &dx, &ni}; CK(cudaLaunchKernel(&k_reduce, d3(nb, 1, 1), d3(256, 1, 1), a, 256 * sizeof(float), 0)); }
  float *hr = malloc(nb * 4);
  CK(cudaMemcpy(hr, dr, nb * 4, 2));
  printf("reduce %016llx\n", (unsigned long long)fnv(hr, nb * 4));

  cudaStream_t s1, s2; CK(cudaStreamCreateWithFlags(&s1, 1)); CK(cudaStreamCreateWithFlags(&s2, 1));
  cudaEvent_t ev; CK(cudaEventCreateWithFlags(&ev, 2));
  float *pin; CK(cudaMallocHost((void **)&pin, n * 4));
  for (int64_t i = 0; i < n; i++) pin[i] = (float)(i % 17);
  float *da; CK(cudaMalloc((void **)&da, n * 4));
  CK(cudaMemcpyAsync(da, pin, n * 4, 1, s1));
  CK(cudaEventRecord(ev, s1));
  CK(cudaStreamWaitEvent(s2, ev, 0));
  { void *a[] = {&dy, &da, &ni}; CK(cudaLaunchKernel(&k_add, d3((unsigned)(n / 256), 1, 1), d3(256, 1, 1), a, 0, s2)); }
  CK(cudaMemsetAsync(dr, 0, nb * 4, s1));
  CK(cudaMemcpyAsync(hy, dy, n * 4, 2, s2));
  CK(cudaStreamSynchronize(s2)); CK(cudaStreamSynchronize(s1));
  printf("streams %016llx\n", (unsigned long long)fnv(hy, n * 4));

  int win[40 * 16];
  CK(cudaMemcpy2DAsync(win, 40 * 4, dg + 3 * W + 5, W * 4, 40 * 4, 16, 2, s1));
  CK(cudaStreamSynchronize(s1));
  printf("copy2d %016llx\n", (unsigned long long)fnv(win, sizeof win));

  size_t fr = 0, tot = 0; CK(cudaMemGetInfo(&fr, &tot)); printf("meminfo ok:%d\n", fr > 0 && tot >= fr);

  int *dt, zero = 0, one = 1; CK(cudaMalloc((void **)&dt, 256 * 4));
  { void *a[] = {&dt, &zero}; CK(cudaLaunchKernel(&k_trap, d3(1, 1, 1), d3(256, 1, 1), a, 0, 0)); }
  CK(cudaDeviceSynchronize()); printf("trap-off ok\n");
  { void *a[] = {&dt, &one}; CK(cudaLaunchKernel(&k_trap, d3(1, 1, 1), d3(256, 1, 1), a, 0, 0)); }
  cudaError_t te = cudaDeviceSynchronize();
  printf("trap-on error:%d\n", te != 0);
  return 0;
}
