// Runtime-layer test (R1): an ordinary CUDA runtime program, built once by nvcc (-cudart shared), run UNCHANGED on the
// RTX 8000 (NVIDIA's libcudart) and on Intel (libcudart_arc + libcuda_arc). Prints one checksum line per check; the
// two outputs must be identical except the device-name line. Exercises what llama.cpp's ggml-cuda relies on:
// <<<>>> launches (1-D, 2-D grid, 3-D block), a by-value struct, int64 scalars, dynamic shared memory, pinned and
// pageable async copies on two streams joined by an event, memset, 2-D copies, device properties, and a device trap.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

struct Shape { int64_t ne0, ne1; float scale; int pad; };

__global__ void k_scale(float *y, const float *x, Shape s, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i] * s.scale + (float)((i % s.ne0) * s.ne1);
}
__global__ void k_grid2d(int *o, int w) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  o[y * w + x] = x * 1000 + y + threadIdx.z * 7;
}
__global__ void k_reduce(float *out, const float *in, int n) {
  extern __shared__ float buf[];
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  buf[t] = i < n ? in[i] : 0.0f;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) buf[t] += buf[t + s]; __syncthreads(); }
  if (t == 0) out[blockIdx.x] = buf[0];
}
__global__ void k_add(float *y, const float *a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += a[i];
}
__global__ void k_trap(int *o, int bad) {
  if (bad && threadIdx.x == 0 && blockIdx.x == 0) __trap();
  o[threadIdx.x] = threadIdx.x;
}

static uint64_t fnv(const void *p, size_t n) {
  const unsigned char *b = (const unsigned char *)p; uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
  return h;
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAIL %s: %s (%d)\n", #x, cudaGetErrorString(e_), (int)e_); return 1; } } while (0)

int main() {
  int nd = 0; CK(cudaGetDeviceCount(&nd)); printf("devices %d\n", nd);
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("device-name %s\n", p.name);
  printf("props warp=%d cc=%d.%d threadsPerBlock>=256:%d smem>=32K:%d\n", p.warpSize, p.major, p.minor,
         p.maxThreadsPerBlock >= 256, p.sharedMemPerBlock >= 32768);

  const int64_t n = 1 << 20;
  float *hx = (float *)malloc(n * 4), *hy = (float *)malloc(n * 4);           // pageable host memory
  for (int64_t i = 0; i < n; i++) hx[i] = (float)((i * 2654435761u) % 1000) * 0.001f - 0.5f;
  float *dx, *dy; CK(cudaMalloc(&dx, n * 4)); CK(cudaMalloc(&dy, n * 4));
  CK(cudaMemcpy(dx, hx, n * 4, cudaMemcpyHostToDevice));
  Shape s = {1000, 3, 1.5f, 0};
  k_scale<<<(unsigned)((n + 255) / 256), 256>>>(dy, dx, s, n);
  CK(cudaGetLastError());
  CK(cudaMemcpy(hy, dy, n * 4, cudaMemcpyDeviceToHost));
  printf("scale %016llx\n", (unsigned long long)fnv(hy, n * 4));

  const int W = 64, H = 48; int *dg, hg[W * H];
  CK(cudaMalloc(&dg, sizeof hg)); CK(cudaMemset(dg, 0xff, sizeof hg));
  k_grid2d<<<dim3(W / 16, H / 8), dim3(16, 8, 1)>>>(dg, W);
  CK(cudaMemcpy(hg, dg, sizeof hg, cudaMemcpyDeviceToHost));
  printf("grid2d %016llx\n", (unsigned long long)fnv(hg, sizeof hg));

  float *dr; const int nb = (int)(n / 256); CK(cudaMalloc(&dr, nb * 4));
  k_reduce<<<nb, 256, 256 * sizeof(float)>>>(dr, dx, (int)n);
  float *hr = (float *)malloc(nb * 4);
  CK(cudaMemcpy(hr, dr, nb * 4, cudaMemcpyDeviceToHost));
  printf("reduce %016llx\n", (unsigned long long)fnv(hr, nb * 4));

  // two streams, pinned + pageable async copies, joined by an event
  cudaStream_t s1, s2; CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
  cudaEvent_t ev; CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  float *pin; CK(cudaMallocHost((void **)&pin, n * 4));
  for (int64_t i = 0; i < n; i++) pin[i] = (float)(i % 17);
  float *da; CK(cudaMalloc(&da, n * 4));
  CK(cudaMemcpyAsync(da, pin, n * 4, cudaMemcpyHostToDevice, s1));
  CK(cudaEventRecord(ev, s1));
  CK(cudaStreamWaitEvent(s2, ev, 0));
  k_add<<<(unsigned)(n / 256), 256, 0, s2>>>(dy, da, (int)n);
  CK(cudaMemsetAsync(dr, 0, nb * 4, s1));
  CK(cudaMemcpyAsync(hy, dy, n * 4, cudaMemcpyDeviceToHost, s2));   // pageable destination
  CK(cudaStreamSynchronize(s2)); CK(cudaStreamSynchronize(s1));
  printf("streams %016llx\n", (unsigned long long)fnv(hy, n * 4));

  // 2-D copy: a 40 x 16 window of the grid2d result into a packed host buffer
  int win[40 * 16];
  CK(cudaMemcpy2DAsync(win, 40 * 4, dg + 3 * W + 5, W * 4, 40 * 4, 16, cudaMemcpyDeviceToHost, s1));
  CK(cudaStreamSynchronize(s1));
  printf("copy2d %016llx\n", (unsigned long long)fnv(win, sizeof win));

  size_t fr = 0, tot = 0; CK(cudaMemGetInfo(&fr, &tot)); printf("meminfo ok:%d\n", fr > 0 && tot >= fr);

  int *dt; CK(cudaMalloc(&dt, 256 * 4));
  k_trap<<<1, 256>>>(dt, 0); CK(cudaDeviceSynchronize()); printf("trap-off ok\n");
  k_trap<<<1, 256>>>(dt, 1);
  cudaError_t te = cudaDeviceSynchronize();
  printf("trap-on error:%d\n", te != cudaSuccess);   // NVIDIA: 719 (sticky; the context is unusable afterwards)
  return 0;
}
