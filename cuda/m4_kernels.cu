// Milestone-4 fixtures: warp-level tensor-core instructions in exactly llama.cpp's forms (inline PTX, sm_75), one warp
// per block, a fresh random tile per block. Fragments are loaded per the PTX ISA layouts (g = lane>>2, t = lane&3).
#include <cuda_fp16.h>

// D(8x8 s32) = A(8x16 s8, row) * B(16x8 s8, col) + C   — exact
extern "C" __global__ void k_mma_s8(int *d, const int *a, const int *bt, const int *cc) {
  int lane = threadIdx.x, g = lane >> 2, t = lane & 3, blk = blockIdx.x;
  const int *A = a + blk * 32, *B = bt + blk * 32, *C = cc + blk * 64;     // A: 8 rows x 4 ints; Bt: 8 cols x 4 ints
  int ra = A[g * 4 + t], rb = B[g * 4 + t], c0 = C[g * 8 + 2 * t], c1 = C[g * 8 + 2 * t + 1], d0, d1;
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};"
               : "=r"(d0), "=r"(d1) : "r"(ra), "r"(rb), "r"(c0), "r"(c1));
  d[blk * 64 + g * 8 + 2 * t] = d0; d[blk * 64 + g * 8 + 2 * t + 1] = d1;
}

// D(16x8 f32) = A(16x8 f16, row) * B(8x8 f16, col) + C
extern "C" __global__ void k_mma_f32(float *d, const unsigned *a, const unsigned *bt, const float *cc) {
  int lane = threadIdx.x, g = lane >> 2, t = lane & 3, blk = blockIdx.x;
  const unsigned *A = a + blk * 64, *B = bt + blk * 32; const float *C = cc + blk * 128;   // A: 16 rows x 4 half2
  unsigned a0 = A[g * 4 + t], a1 = A[(g + 8) * 4 + t], b0 = B[g * 4 + t];
  float c0 = C[g * 8 + 2 * t], c1 = C[g * 8 + 2 * t + 1], c2 = C[(g + 8) * 8 + 2 * t], c3 = C[(g + 8) * 8 + 2 * t + 1], d0, d1, d2, d3;
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
               : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
  float *D = d + blk * 128;
  D[g * 8 + 2 * t] = d0; D[g * 8 + 2 * t + 1] = d1; D[(g + 8) * 8 + 2 * t] = d2; D[(g + 8) * 8 + 2 * t + 1] = d3;
}

// D(16x8 f16) = A * B + C with f16 accumulators
extern "C" __global__ void k_mma_f16(unsigned *d, const unsigned *a, const unsigned *bt, const unsigned *cc) {
  int lane = threadIdx.x, g = lane >> 2, t = lane & 3, blk = blockIdx.x;
  const unsigned *A = a + blk * 64, *B = bt + blk * 32, *C = cc + blk * 64;
  unsigned a0 = A[g * 4 + t], a1 = A[(g + 8) * 4 + t], b0 = B[g * 4 + t], c0 = C[g * 4 + t], c1 = C[(g + 8) * 4 + t], d0, d1;
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};"
               : "=r"(d0), "=r"(d1) : "r"(a0), "r"(a1), "r"(b0), "r"(c0), "r"(c1));
  d[blk * 64 + g * 4 + t] = d0; d[blk * 64 + (g + 8) * 4 + t] = d1;
}

// ldmatrix x4 / x4.trans / x2 from shared memory through GENERIC addresses (ggml's form); pure data movement — exact
extern "C" __global__ void k_ldm(unsigned *out, const unsigned short *src) {
  __shared__ unsigned short tile[4][8][16];                    // 4 matrices, 8 rows, row stride 16 halves (padded)
  int lane = threadIdx.x, blk = blockIdx.x;
  for (int k = lane; k < 4 * 8 * 8; k += 32) tile[k / 64][(k / 8) % 8][k % 8] = src[blk * 256 + k];
  __syncwarp();
  const unsigned short *row = &tile[lane / 8][lane % 8][0];    // lane 8j+r supplies matrix j, row r
  unsigned r0, r1, r2, r3, t0, t1, t2, t3, x0, x1;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(row));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.b16 {%0,%1,%2,%3}, [%4];" : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3) : "l"(row));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0,%1}, [%2];" : "=r"(x0), "=r"(x1) : "l"(row));
  unsigned *o = out + blk * 320 + lane * 10;
  o[0] = r0; o[1] = r1; o[2] = r2; o[3] = r3; o[4] = t0; o[5] = t1; o[6] = t2; o[7] = t3; o[8] = x0; o[9] = x1;
}

// movmatrix.trans of a fragment — exact
extern "C" __global__ void k_movm(unsigned *out, const unsigned *in) {
  int lane = threadIdx.x, blk = blockIdx.x;
  unsigned v = in[blk * 32 + lane], r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(v));
  out[blk * 32 + lane] = r;
}
