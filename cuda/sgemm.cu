// Bare CUDA Arc GEMM fixture: classic 16x16 shared-memory tiled SGEMM, C = A * B, row-major N x N.
// 1-D launch (the translator lowers .x builtins): blockIdx.x enumerates the (N/16)^2 output tiles,
// threadIdx.x in [0,256) is (ty, tx). N must be a multiple of 16.
#define T 16
extern "C" __global__ void sgemm(const float *A, const float *B, float *C, int N) {
  __shared__ float As[T][T];
  __shared__ float Bs[T][T];
  int tiles = N / T;
  int bx = blockIdx.x % tiles, by = blockIdx.x / tiles;
  int tx = threadIdx.x % T, ty = threadIdx.x / T;
  int row = by * T + ty, col = bx * T + tx;
  float acc = 0.0f;
  for (int k0 = 0; k0 < N; k0 += T) {
    As[ty][tx] = A[row * N + k0 + tx];
    Bs[ty][tx] = B[(k0 + ty) * N + col];
    __syncthreads();
    for (int k = 0; k < T; ++k) acc = fmaf(As[ty][k], Bs[k][tx], acc);
    __syncthreads();
  }
  C[row * N + col] = acc;
}
