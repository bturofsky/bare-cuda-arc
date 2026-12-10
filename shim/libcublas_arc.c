/*
 * libcublas_arc — the cuBLAS subset llama.cpp's ggml-cuda imports (measured: 12 symbols), our own code. Built as
 * libcublas.so.12 (version node libcublas.so.12) and cublas64_12.dll.
 *
 * Device code: shim/cublas_kernels.cl (OpenCL C, ours) -> clang -> SPIR-V, embedded at build time (build/cublas_spv.c),
 * run on the device/queues that libcuda_arc owns (bca_cl_* hooks). Matrices are column-major (cuBLAS conventions).
 * Supported, by measurement of llama.cpp's calls: GEMM with op N/T, element types f32 / f16 / bf16 for A, B, C,
 * compute 32F (incl. the FAST_* variants, computed in f32) and 16F (accumulator rounded to f16 each step, alpha/beta
 * given as f16); single, strided-batched and pointer-array batched; TRSM batched for side RIGHT / UPPER / N / non-unit
 * (f32). Host pointer mode only. Everything else is refused by name (CUBLAS_STATUS_NOT_SUPPORTED), never guessed.
 * First version: correct, not fast (one work-item per output element).
 */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#define EXPORT __declspec(dllexport)
static void *lib_open(const char *n) { return (void *)LoadLibraryA(n); }
static void *lib_sym(void *h, const char *n) { return (void *)GetProcAddress((HMODULE)h, n); }
#define OPENCL_LIB "OpenCL.dll"
#else
#include <dlfcn.h>
#define EXPORT __attribute__((visibility("default")))
static void *lib_open(const char *n) { return dlopen(n, RTLD_NOW | RTLD_LOCAL); }
static void *lib_sym(void *h, const char *n) { return dlsym(h, n); }
#define OPENCL_LIB "libOpenCL.so.1"
#endif

typedef int cublasStatus_t;
enum { ST_OK = 0, ST_NOT_INIT = 1, ST_ALLOC = 3, ST_INVALID = 7, ST_EXEC = 13, ST_NOT_SUPPORTED = 15 };
enum { T_F32 = 0, T_F16 = 2, T_BF16 = 14 };
enum { C_16F = 64, C_16F_PED = 65, C_32F = 68, C_32F_PED = 69, C_32F_F16 = 74, C_32F_BF16 = 75, C_32F_TF32 = 77 };

/* libcuda_arc / libcudart_arc */
void *bca_cl_context(void);
void *bca_cl_device(void);
void *bca_cl_queue(void *stream);
int cudaGetDeviceCount(int *);

extern const unsigned char cublas_spv[];
extern const size_t cublas_spv_len;

#define CL_FUNCS(X) X(clCreateProgramWithIL) X(clBuildProgram) X(clGetProgramBuildInfo) X(clCreateKernel) \
  X(clSetKernelArg) X(clEnqueueNDRangeKernel)
#define DECL_FN(f) static __typeof__(&f) p_##f;
CL_FUNCS(DECL_FN)

static struct { int ready; cl_kernel gemm, trsm; } K;
static cublasStatus_t init(void) {
  if (K.ready) return ST_OK;
  int nd = 0;
  if (cudaGetDeviceCount(&nd) || nd < 1) return ST_NOT_INIT;
  void *h = lib_open(OPENCL_LIB);
  if (!h) return ST_NOT_INIT;
#define LOAD_FN(f) p_##f = (__typeof__(p_##f))lib_sym(h, #f); if (!p_##f) return ST_NOT_INIT;
  CL_FUNCS(LOAD_FN)
  cl_int err;
  cl_device_id dev = bca_cl_device();
  cl_program p = p_clCreateProgramWithIL(bca_cl_context(), cublas_spv, cublas_spv_len, &err);
  if (err != CL_SUCCESS) return ST_NOT_INIT;
  if (p_clBuildProgram(p, 1, &dev, "", NULL, NULL) != CL_SUCCESS) {
    char log[2048] = "";
    p_clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
    fprintf(stderr, "libcublas_arc: kernel build failed: %.400s\n", log);
    return ST_NOT_INIT;
  }
  K.gemm = p_clCreateKernel(p, "gemm", &err); if (err != CL_SUCCESS) return ST_NOT_INIT;
  K.trsm = p_clCreateKernel(p, "trsm_runn", &err); if (err != CL_SUCCESS) return ST_NOT_INIT;
  K.ready = 1;
  return ST_OK;
}

struct cublasContext { void *stream; int math_mode; };
typedef struct cublasContext *cublasHandle_t;

static cublasStatus_t refuse(const char *what) { fprintf(stderr, "libcublas_arc: not supported: %s\n", what); return ST_NOT_SUPPORTED; }

EXPORT cublasStatus_t cublasCreate_v2(cublasHandle_t *h) {
  cublasStatus_t s = init();
  if (s) return s;
  *h = calloc(1, sizeof **h);
  return *h ? ST_OK : ST_ALLOC;
}
EXPORT cublasStatus_t cublasDestroy_v2(cublasHandle_t h) { free(h); return ST_OK; }
EXPORT cublasStatus_t cublasSetStream_v2(cublasHandle_t h, void *s) { if (!h) return ST_NOT_INIT; h->stream = s; return ST_OK; }
EXPORT cublasStatus_t cublasSetMathMode(cublasHandle_t h, int mode) { if (!h) return ST_NOT_INIT; h->math_mode = mode; return ST_OK; }
EXPORT const char *cublasGetStatusString(cublasStatus_t s) {
  switch (s) {
    case ST_OK: return "CUBLAS_STATUS_SUCCESS";
    case ST_NOT_INIT: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case ST_ALLOC: return "CUBLAS_STATUS_ALLOC_FAILED";
    case ST_INVALID: return "CUBLAS_STATUS_INVALID_VALUE";
    case ST_EXEC: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case ST_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED (Bare CUDA Arc subset)";
    default: return "CUBLAS_STATUS_UNKNOWN";
  }
}

static float h2f(uint16_t h) {                                                    /* IEEE half -> float, exact */
  uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
  if (e == 0) {
    if (!m) u = s;
    else { e = 113; while (!(m & 0x400)) { m <<= 1; e--; } u = s | (e << 23) | ((m & 0x3ff) << 13); }
  } else if (e == 31) u = s | 0x7f800000u | (m << 13);
  else u = s | ((e + 112) << 23) | (m << 13);
  float f; memcpy(&f, &u, 4); return f;
}

#define SET(i, v) do { if (p_clSetKernelArg(k, (i), sizeof(v), &(v)) != CL_SUCCESS) return ST_EXEC; } while (0)
static cublasStatus_t gemm(cublasHandle_t h, int ta, int tb, int m, int n, int k_, float alpha, float beta,
                           const void *a, int aty, int lda, long long sa, const void *b, int bty, int ldb, long long sb,
                           void *c, int cty, int ldc, long long sc, const void *aptrs, const void *bptrs, const void *cptrs,
                           int batch, int acc16) {
  if (!h || !K.ready) return ST_NOT_INIT;
  if (ta < 0 || ta > 1 || tb < 0 || tb > 1) return refuse("conjugate-transpose op (CUBLAS_OP_C) / unknown op");
  if (m < 0 || n < 0 || k_ < 0 || batch < 0) return ST_INVALID;
  if (lda < (ta ? (k_ > 1 ? k_ : 1) : (m > 1 ? m : 1)) || ldb < (tb ? (n > 1 ? n : 1) : (k_ > 1 ? k_ : 1)) || ldc < (m > 1 ? m : 1)) return ST_INVALID;
  if (!m || !n || !batch) return ST_OK;
  cl_kernel k = K.gemm;
  cl_ulong A = (uintptr_t)a, B = (uintptr_t)b, C = (uintptr_t)c, AP = (uintptr_t)aptrs, BP = (uintptr_t)bptrs, CP = (uintptr_t)cptrs;
  cl_long SA = sa, SB = sb, SC = sc;
  SET(0, ta); SET(1, tb); SET(2, m); SET(3, n); SET(4, k_); SET(5, alpha); SET(6, beta);
  SET(7, A); SET(8, aty); SET(9, lda); SET(10, SA); SET(11, B); SET(12, bty); SET(13, ldb); SET(14, SB);
  SET(15, C); SET(16, cty); SET(17, ldc); SET(18, SC); SET(19, AP); SET(20, BP); SET(21, CP); SET(22, acc16);
  size_t lsz[3] = {16, 16, 1}, gsz[3] = {((size_t)m + 15) / 16 * 16, ((size_t)n + 15) / 16 * 16, (size_t)batch};
  return p_clEnqueueNDRangeKernel(bca_cl_queue(h->stream), k, 3, NULL, gsz, lsz, 0, NULL, NULL) == CL_SUCCESS ? ST_OK : ST_EXEC;
}

static int ok_type(int t) { return t == T_F32 || t == T_F16 || t == T_BF16; }
/* compute type -> (accumulate in f16?, scalars given as f16?); -1 = refused */
static int compute_mode(int ct) {
  if (ct == C_32F || ct == C_32F_PED || ct == C_32F_F16 || ct == C_32F_BF16 || ct == C_32F_TF32) return 0;
  if (ct == C_16F || ct == C_16F_PED) return 1;
  return -1;
}
static cublasStatus_t scalars(int acc16, const void *alpha, const void *beta, float *al, float *be) {
  if (!alpha || !beta) return ST_INVALID;
  if (acc16) { uint16_t x, y; memcpy(&x, alpha, 2); memcpy(&y, beta, 2); *al = h2f(x); *be = h2f(y); }
  else { memcpy(al, alpha, 4); memcpy(be, beta, 4); }
  return ST_OK;
}

EXPORT cublasStatus_t cublasSgemm_v2(cublasHandle_t h, int ta, int tb, int m, int n, int k, const float *alpha,
                                     const float *A, int lda, const float *B, int ldb, const float *beta, float *C, int ldc) {
  if (!alpha || !beta) return ST_INVALID;
  return gemm(h, ta, tb, m, n, k, *alpha, *beta, A, T_F32, lda, 0, B, T_F32, ldb, 0, C, T_F32, ldc, 0, NULL, NULL, NULL, 1, 0);
}
EXPORT cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t h, int ta, int tb, int m, int n, int k, const float *alpha,
                                                const float *A, int lda, long long sa, const float *B, int ldb, long long sb,
                                                const float *beta, float *C, int ldc, long long sc, int batch) {
  if (!alpha || !beta) return ST_INVALID;
  return gemm(h, ta, tb, m, n, k, *alpha, *beta, A, T_F32, lda, sa, B, T_F32, ldb, sb, C, T_F32, ldc, sc, NULL, NULL, NULL, batch, 0);
}
EXPORT cublasStatus_t cublasSgemmBatched(cublasHandle_t h, int ta, int tb, int m, int n, int k, const float *alpha,
                                         const float *const A[], int lda, const float *const B[], int ldb,
                                         const float *beta, float *const C[], int ldc, int batch) {
  if (!alpha || !beta || !A || !B || !C) return ST_INVALID;
  return gemm(h, ta, tb, m, n, k, *alpha, *beta, NULL, T_F32, lda, 0, NULL, T_F32, ldb, 0, NULL, T_F32, ldc, 0, A, B, C, batch, 0);
}
static cublasStatus_t gemm_ex(cublasHandle_t h, int ta, int tb, int m, int n, int k, const void *alpha,
                              const void *A, int at, int lda, long long sa, const void *B, int bt, int ldb, long long sb,
                              const void *beta, void *C, int ct, int ldc, long long sc, const void *AP, const void *BP,
                              const void *CP, int batch, int compute) {
  if (!ok_type(at) || !ok_type(bt) || !ok_type(ct)) return refuse("GEMM element type other than f32/f16/bf16");
  int acc16 = compute_mode(compute);
  if (acc16 < 0) return refuse("GEMM compute type other than 32F* / 16F");
  float al, be;
  cublasStatus_t s = scalars(acc16, alpha, beta, &al, &be);
  if (s) return s;
  return gemm(h, ta, tb, m, n, k, al, be, A, at, lda, sa, B, bt, ldb, sb, C, ct, ldc, sc, AP, BP, CP, batch, acc16);
}
EXPORT cublasStatus_t cublasGemmEx(cublasHandle_t h, int ta, int tb, int m, int n, int k, const void *alpha,
                                   const void *A, int at, int lda, const void *B, int bt, int ldb, const void *beta,
                                   void *C, int ct, int ldc, int compute, int algo) {
  (void)algo;
  return gemm_ex(h, ta, tb, m, n, k, alpha, A, at, lda, 0, B, bt, ldb, 0, beta, C, ct, ldc, 0, NULL, NULL, NULL, 1, compute);
}
EXPORT cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t h, int ta, int tb, int m, int n, int k, const void *alpha,
                                                 const void *A, int at, int lda, long long sa, const void *B, int bt, int ldb,
                                                 long long sb, const void *beta, void *C, int ct, int ldc, long long sc,
                                                 int batch, int compute, int algo) {
  (void)algo;
  return gemm_ex(h, ta, tb, m, n, k, alpha, A, at, lda, sa, B, bt, ldb, sb, beta, C, ct, ldc, sc, NULL, NULL, NULL, batch, compute);
}
EXPORT cublasStatus_t cublasGemmBatchedEx(cublasHandle_t h, int ta, int tb, int m, int n, int k, const void *alpha,
                                          const void *const A[], int at, int lda, const void *const B[], int bt, int ldb,
                                          const void *beta, void *const C[], int ct, int ldc, int batch, int compute, int algo) {
  (void)algo;
  if (!A || !B || !C) return ST_INVALID;
  return gemm_ex(h, ta, tb, m, n, k, alpha, NULL, at, lda, 0, NULL, bt, ldb, 0, beta, NULL, ct, ldc, 0, A, B, C, batch, compute);
}

EXPORT cublasStatus_t cublasStrsmBatched(cublasHandle_t h, int side, int uplo, int trans, int diag, int m, int n,
                                         const float *alpha, const float *const A[], int lda, float *const B[], int ldb, int batch) {
  if (!h || !K.ready) return ST_NOT_INIT;
  if (side != 1 || uplo != 1 || trans != 0 || diag != 0) return refuse("TRSM other than side RIGHT / UPPER / op N / non-unit");
  if (!alpha || !A || !B || m < 0 || n < 0 || batch < 0 || lda < (n > 1 ? n : 1) || ldb < (m > 1 ? m : 1)) return ST_INVALID;
  if (!m || !n || !batch) return ST_OK;
  cl_kernel k = K.trsm;
  float al = *alpha; cl_ulong AP = (uintptr_t)A, BP = (uintptr_t)B;
  SET(0, m); SET(1, n); SET(2, al); SET(3, AP); SET(4, lda); SET(5, BP); SET(6, ldb);
  size_t gsz[2] = {((size_t)m + 63) / 64 * 64, (size_t)batch}, lsz[2] = {64, 1};
  return p_clEnqueueNDRangeKernel(bca_cl_queue(h->stream), k, 2, NULL, gsz, lsz, 0, NULL, NULL) == CL_SUCCESS ? ST_OK : ST_EXEC;
}
