/* libcublas_arc device code (OpenCL C, our own; compiled by clang -> SPIR-V and embedded in the library).
 * Column-major, cuBLAS conventions. Element types: 0 = f32, 2 = f16, 14 = bf16 (cudaDataType values).
 * Pointers arrive as 64-bit addresses (SVM), so the same kernel serves strided and pointer-array batches.
 * First version: correctness over speed (one work-item per output element, f32 accumulation; acc16 = 1 rounds the
 * accumulator to f16 after every step, as CUBLAS_COMPUTE_16F accumulates in half). */

static float ld_elem(ulong base, int ty, long idx) {
  if (ty == 0) return ((global const float *)base)[idx];
  if (ty == 2) return vload_half(idx, (global const half *)base);
  return as_float(((uint)((global const ushort *)base)[idx]) << 16);                 /* bf16: top half of an f32 */
}
static void st_elem(ulong base, int ty, long idx, float v) {
  if (ty == 0) { ((global float *)base)[idx] = v; return; }
  if (ty == 2) { vstore_half_rte(v, idx, (global half *)base); return; }
  uint u = as_uint(v);                                                                 /* bf16: round to nearest even */
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu)) { ((global ushort *)base)[idx] = (ushort)((u >> 16) | 0x40); return; }
  u += 0x7fffu + ((u >> 16) & 1u);
  ((global ushort *)base)[idx] = (ushort)(u >> 16);
}
static float round_half(float x) { ushort h; vstore_half_rte(x, 0, (half *)&h); return vload_half(0, (const half *)&h); }   /* f32 -> nearest f16 -> f32 */

/* C[z] = alpha * op(A[z]) * op(B[z]) + beta * C[z];  op: 0 = N, 1 = T.  Batch z = get_global_id(2).
   Matrix bases: aptrs/bptrs/cptrs (pointer arrays) when non-zero, else a + z*sa etc. */
kernel void gemm(int ta, int tb, int m, int n, int k, float alpha, float beta,
                 ulong a, int aty, int lda, long sa, ulong b, int bty, int ldb, long sb,
                 ulong c, int cty, int ldc, long sc, ulong aptrs, ulong bptrs, ulong cptrs, int acc16) {
  int i = get_global_id(0), j = get_global_id(1), z = get_global_id(2);
  if (i >= m || j >= n) return;
  ulong A = aptrs ? ((global const ulong *)aptrs)[z] : a + (ulong)(z * sa) * (aty == 0 ? 4 : 2);
  ulong B = bptrs ? ((global const ulong *)bptrs)[z] : b + (ulong)(z * sb) * (bty == 0 ? 4 : 2);
  ulong C = cptrs ? ((global const ulong *)cptrs)[z] : c + (ulong)(z * sc) * (cty == 0 ? 4 : 2);
  float acc = 0.0f;
  for (int l = 0; l < k; l++) {
    float x = ld_elem(A, aty, ta ? (long)l + (long)i * lda : (long)i + (long)l * lda);
    float y = ld_elem(B, bty, tb ? (long)j + (long)l * ldb : (long)l + (long)j * ldb);
    acc = fma(x, y, acc);
    if (acc16) acc = round_half(acc);
  }
  long ci = (long)i + (long)j * ldc;
  float r = alpha * acc;
  if (beta != 0.0f) r = fma(beta, ld_elem(C, cty, ci), r);                             /* beta == 0: C is not read */
  st_elem(C, cty, ci, r);
}

/* X * A = alpha * B  (side RIGHT, A upper, op N, non-unit), B (m x n) overwritten by X; A (n x n). One work-item per
   row i of batch z; columns solved left to right: x_ij = (alpha b_ij - sum_{l<j} x_il A_lj) / A_jj  (f32). */
kernel void trsm_runn(int m, int n, float alpha, ulong aptrs, int lda, ulong bptrs, int ldb) {
  int i = get_global_id(0), z = get_global_id(1);
  if (i >= m) return;
  global const float *A = (global const float *)((global const ulong *)aptrs)[z];
  global float *B = (global float *)((global const ulong *)bptrs)[z];
  for (int j = 0; j < n; j++) {
    float s = alpha * B[i + (long)j * ldb];
    for (int l = 0; l < j; l++) s = fma(-B[i + (long)l * ldb], A[l + (long)j * lda], s);
    B[i + (long)j * ldb] = s / A[j + (long)j * lda];
  }
}
