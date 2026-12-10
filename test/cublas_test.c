/*
 * cublas_test — the cuBLAS calls llama.cpp makes, checked against an exact (double) reference on the host.
 * The SAME program runs on the RTX 8000 through NVIDIA's cuBLAS (to show the bound is one cuBLAS itself meets) and on
 * Intel through libcublas_arc. GEMMs are not bitwise-reproducible across implementations, so each case reports
 *   e = max_ij |C_ij - ref_ij| / (|alpha| sum_l |a_il b_lj| + |beta c0_ij|)     (TRSM: the residual of X*A = alpha*B)
 * and passes when e <= bound = (k + 2) * u_acc + 2 * u_out  (u = unit roundoff of the accumulator / output type).
 * Build: cc -O2 test/cublas_test.c -o cublas_test -lcublas -lcudart -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int cudaError_t;
cudaError_t cudaMalloc(void **, size_t);
cudaError_t cudaMemcpy(void *, const void *, size_t, int);
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaFree(void *);
typedef void *cublasHandle_t;
int cublasCreate_v2(cublasHandle_t *);
int cublasSgemm_v2(cublasHandle_t, int, int, int, int, int, const float *, const float *, int, const float *, int, const float *, float *, int);
int cublasSgemmStridedBatched(cublasHandle_t, int, int, int, int, int, const float *, const float *, int, long long, const float *, int, long long, const float *, float *, int, long long, int);
int cublasSgemmBatched(cublasHandle_t, int, int, int, int, int, const float *, const float *const *, int, const float *const *, int, const float *, float *const *, int, int);
int cublasGemmEx(cublasHandle_t, int, int, int, int, int, const void *, const void *, int, int, const void *, int, int, const void *, void *, int, int, int, int);
int cublasGemmStridedBatchedEx(cublasHandle_t, int, int, int, int, int, const void *, const void *, int, int, long long, const void *, int, int, long long, const void *, void *, int, int, long long, int, int, int);
int cublasGemmBatchedEx(cublasHandle_t, int, int, int, int, int, const void *, const void *const *, int, int, const void *const *, int, int, const void *, void *const *, int, int, int, int, int);
int cublasStrsmBatched(cublasHandle_t, int, int, int, int, int, int, const float *, const float *const *, int, float *const *, int, int);

enum { F32 = 0, F16 = 2, BF16 = 14, C32F = 68, C16F = 64, OPN = 0, OPT = 1 };
static uint32_t rng = 12345;
static float red = 1.0f;   /* --red: the library gets alpha * 1.001, the reference does not -> every case must FAIL */
static float urand(void) { rng = rng * 1664525u + 1013904223u; return (float)((rng >> 8) & 0xffff) / 32768.0f - 1.0f; }  /* exact in f16/bf16/f32 */

static uint16_t f2h(float f) {                                          /* float -> IEEE half, round to nearest even */
  uint32_t u; memcpy(&u, &f, 4);
  uint32_t s = (u >> 16) & 0x8000; int e = (int)((u >> 23) & 0xff) - 112; uint32_t m = u & 0x7fffff;
  if (((u >> 23) & 0xff) == 0xff) return (uint16_t)(s | 0x7c00 | (m ? 0x200 : 0));
  if (e >= 31) return (uint16_t)(s | 0x7c00);
  if (e <= 0) {
    if (e < -10) return (uint16_t)s;
    m |= 0x800000; int sh = 14 - e; uint32_t r = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
    if (rem > half || (rem == half && (r & 1))) r++;
    return (uint16_t)(s | r);
  }
  uint32_t r = (uint32_t)(e << 10) | (m >> 13), rem = m & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) r++;
  return (uint16_t)(s | r);
}
static float h2f(uint16_t h) {
  uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
  if (e == 0) { if (!m) u = s; else { e = 113; while (!(m & 0x400)) { m <<= 1; e--; } u = s | (e << 23) | ((m & 0x3ff) << 13); } }
  else if (e == 31) u = s | 0x7f800000u | (m << 13);
  else u = s | ((e + 112) << 23) | (m << 13);
  float f; memcpy(&f, &u, 4); return f;
}
static size_t tsz(int t) { return t == F32 ? 4 : 2; }
static void put(void *p, int t, size_t i, float v) {
  if (t == F32) ((float *)p)[i] = v;
  else if (t == F16) ((uint16_t *)p)[i] = f2h(v);
  else { uint32_t u; memcpy(&u, &v, 4); ((uint16_t *)p)[i] = (uint16_t)(u >> 16); }   /* inputs are exact in bf16 */
}
static float get(const void *p, int t, size_t i) {
  if (t == F32) return ((const float *)p)[i];
  if (t == F16) return h2f(((const uint16_t *)p)[i]);
  uint32_t u = (uint32_t)((const uint16_t *)p)[i] << 16; float f; memcpy(&f, &u, 4); return f;
}
static void *dev(const void *h, size_t n) { void *d; cudaMalloc(&d, n); cudaMemcpy(d, h, n, 1); return d; }
static double u_of(int t) { return t == F32 ? ldexp(1, -24) : t == F16 ? ldexp(1, -11) : ldexp(1, -8); }

/* one GEMM case: batch matrices laid out with strides; mode 0 = Sgemm*, 1 = GemmEx*; layout 0 single, 1 strided, 2 ptr array */
static int run_case(cublasHandle_t h, const char *name, int mode, int layout, int ta, int tb, int m, int n, int k,
                    int at, int bt, int ct, int compute, float alpha, float beta, int batch) {
  int lda = ta ? k : m, ldb = tb ? n : k, ldc = m;
  size_t sa = (size_t)lda * (ta ? m : k), sb = (size_t)ldb * (tb ? k : n), sc = (size_t)ldc * n;
  void *A = malloc(sa * batch * tsz(at)), *B = malloc(sb * batch * tsz(bt)), *C = malloc(sc * batch * tsz(ct)), *C0 = malloc(sc * batch * tsz(ct));
  for (size_t i = 0; i < sa * batch; i++) put(A, at, i, urand());
  for (size_t i = 0; i < sb * batch; i++) put(B, bt, i, urand());
  for (size_t i = 0; i < sc * batch; i++) put(C0, ct, i, urand());
  void *dA = dev(A, sa * batch * tsz(at)), *dB = dev(B, sb * batch * tsz(bt)), *dC = dev(C0, sc * batch * tsz(ct));
  float alpha_lib = alpha * red;
  uint16_t ah = f2h(alpha_lib), bh = f2h(beta);
  const void *pa = compute == C16F ? (const void *)&ah : (const void *)&alpha_lib, *pb = compute == C16F ? (const void *)&bh : (const void *)&beta;
  int st;
  if (layout == 2) {
    const void **pA = malloc(sizeof(void *) * batch), **pB = malloc(sizeof(void *) * batch); void **pC = malloc(sizeof(void *) * batch);
    for (int z = 0; z < batch; z++) { pA[z] = (char *)dA + z * sa * tsz(at); pB[z] = (char *)dB + z * sb * tsz(bt); pC[z] = (char *)dC + z * sc * tsz(ct); }
    void *dpA = dev(pA, sizeof(void *) * batch), *dpB = dev(pB, sizeof(void *) * batch), *dpC = dev(pC, sizeof(void *) * batch);
    st = mode == 0 ? cublasSgemmBatched(h, ta, tb, m, n, k, &alpha_lib, dpA, lda, dpB, ldb, &beta, dpC, ldc, batch)
                   : cublasGemmBatchedEx(h, ta, tb, m, n, k, pa, dpA, at, lda, dpB, bt, ldb, pb, dpC, ct, ldc, batch, compute, -1);
  } else if (layout == 1) {
    st = mode == 0 ? cublasSgemmStridedBatched(h, ta, tb, m, n, k, &alpha_lib, dA, lda, sa, dB, ldb, sb, &beta, dC, ldc, sc, batch)
                   : cublasGemmStridedBatchedEx(h, ta, tb, m, n, k, pa, dA, at, lda, sa, dB, bt, ldb, sb, pb, dC, ct, ldc, sc, batch, compute, -1);
  } else {
    st = mode == 0 ? cublasSgemm_v2(h, ta, tb, m, n, k, &alpha_lib, dA, lda, dB, ldb, &beta, dC, ldc)
                   : cublasGemmEx(h, ta, tb, m, n, k, pa, dA, at, lda, dB, bt, ldb, pb, dC, ct, ldc, compute, -1);
  }
  cudaDeviceSynchronize();
  cudaMemcpy(C, dC, sc * batch * tsz(ct), 2);
  double e = 0;
  for (int z = 0; z < batch; z++)
    for (int j = 0; j < n; j++)
      for (int i = 0; i < m; i++) {
        double r = 0, d = 0;
        for (int l = 0; l < k; l++) {
          double x = get(A, at, z * sa + (ta ? (size_t)l + (size_t)i * lda : (size_t)i + (size_t)l * lda));
          double y = get(B, bt, z * sb + (tb ? (size_t)j + (size_t)l * ldb : (size_t)l + (size_t)j * ldb));
          r += x * y; d += fabs(x * y);
        }
        double c0 = get(C0, ct, z * sc + i + (size_t)j * ldc);
        double ref = alpha * r + beta * c0, den = fabs(alpha) * d + fabs(beta * c0) + 1e-30;
        double v = fabs(get(C, ct, z * sc + i + (size_t)j * ldc) - ref) / den;
        if (v > e || v != v) e = v != v ? INFINITY : v;
      }
  double bound = (k + 2) * u_of(compute == C16F ? F16 : F32) + 2 * u_of(ct);
  printf("case %-26s status=%d e=%.3e bound=%.3e %s\n", name, st, e, bound, st == 0 && e <= bound ? "ok" : "FAIL");
  return st == 0 && e <= bound ? 0 : 1;
}

static int run_trsm(cublasHandle_t h, int m, int n, int batch) {
  int lda = n, ldb = m; float alpha = 0.75f, alpha_lib = alpha * red;
  float *A = calloc((size_t)lda * n * batch, 4), *B = malloc((size_t)ldb * n * batch * 4), *X = malloc((size_t)ldb * n * batch * 4);
  for (int z = 0; z < batch; z++)
    for (int j = 0; j < n; j++) for (int l = 0; l <= j; l++) A[z * lda * n + l + j * lda] = l == j ? 2.0f + fabsf(urand()) : 0.25f * urand();
  for (int i = 0; i < ldb * n * batch; i++) B[i] = urand();
  float *dA = dev(A, (size_t)lda * n * batch * 4), *dB = dev(B, (size_t)ldb * n * batch * 4);
  const float **pA = malloc(sizeof(void *) * batch); float **pB = malloc(sizeof(void *) * batch);
  for (int z = 0; z < batch; z++) { pA[z] = dA + z * lda * n; pB[z] = dB + z * ldb * n; }
  void *dpA = dev(pA, sizeof(void *) * batch), *dpB = dev(pB, sizeof(void *) * batch);
  int st = cublasStrsmBatched(h, 1, 1, 0, 0, m, n, &alpha_lib, dpA, lda, dpB, ldb, batch);
  cudaDeviceSynchronize();
  cudaMemcpy(X, dB, (size_t)ldb * n * batch * 4, 2);
  double e = 0;
  for (int z = 0; z < batch; z++)
    for (int i = 0; i < m; i++)
      for (int j = 0; j < n; j++) {
        double r = 0, d = 0;
        for (int l = 0; l <= j; l++) { double t = (double)X[z * ldb * n + i + l * ldb] * A[z * lda * n + l + j * lda]; r += t; d += fabs(t); }
        double rhs = alpha * (double)B[z * ldb * n + i + j * ldb];
        double v = fabs(r - rhs) / (d + fabs(rhs) + 1e-30);
        if (v > e || v != v) e = v != v ? INFINITY : v;
      }
  double bound = (n + 2) * ldexp(1, -24) * 2;
  printf("case %-26s status=%d e=%.3e bound=%.3e %s\n", "StrsmBatched R/U/N/NU", st, e, bound, st == 0 && e <= bound ? "ok" : "FAIL");
  return st == 0 && e <= bound ? 0 : 1;
}

int main(int argc, char **argv) {
  if (argc > 1 && !strcmp(argv[1], "--red")) red = 1.001f;
  cublasHandle_t h;
  if (cublasCreate_v2(&h)) { printf("FAIL cublasCreate\n"); return 1; }
  int f = 0;
  f += run_case(h, "Sgemm T,N", 0, 0, OPT, OPN, 67, 33, 129, F32, F32, F32, C32F, 1.0f, 0.0f, 1);
  f += run_case(h, "Sgemm N,T beta", 0, 0, OPN, OPT, 40, 21, 77, F32, F32, F32, C32F, 0.5f, 0.75f, 1);
  f += run_case(h, "GemmEx f16->f32 c32F", 1, 0, OPT, OPN, 64, 48, 256, F16, F16, F32, C32F, 1.0f, 0.0f, 1);
  f += run_case(h, "GemmEx f16->f16 c16F", 1, 0, OPT, OPN, 64, 48, 256, F16, F16, F16, C16F, 1.0f, 0.0f, 1);
  f += run_case(h, "GemmEx bf16->f32 c32F", 1, 0, OPT, OPN, 50, 30, 200, BF16, BF16, F32, C32F, 1.0f, 0.0f, 1);
  f += run_case(h, "StridedBatchedEx f16->f32", 1, 1, OPT, OPN, 32, 24, 96, F16, F16, F32, C32F, 1.0f, 0.0f, 5);
  f += run_case(h, "BatchedEx f16->f16 c16F", 1, 2, OPT, OPN, 32, 16, 64, F16, F16, F16, C16F, 1.0f, 0.0f, 4);
  f += run_case(h, "SgemmStridedBatched", 0, 1, OPT, OPN, 31, 17, 45, F32, F32, F32, C32F, 1.0f, 0.25f, 3);
  f += run_case(h, "SgemmBatched", 0, 2, OPN, OPN, 29, 19, 41, F32, F32, F32, C32F, 2.0f, 0.0f, 3);
  f += run_trsm(h, 19, 23, 3);
  {  /* a combination llama.cpp never uses: NVIDIA computes it; libcublas_arc must refuse it by name (status 15) */
    float one = 1.0f; void *d; cudaMalloc(&d, 64);
    printf("refusal StrsmBatched LEFT: status=%d\n", cublasStrsmBatched(h, 0, 1, 0, 0, 2, 2, &one, d, 2, d, 2, 1));
  }
  printf("CUBLAS TEST: %s (%d failures)\n", f ? "FAIL" : "PASS", f);
  return f != 0;
}
