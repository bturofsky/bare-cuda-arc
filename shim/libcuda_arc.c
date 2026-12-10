/*
 * libcuda_arc — the CUDA driver API on Intel GPUs (Bare CUDA Arc).
 *
 * Built as libcuda.so.1 (Linux soname) and as nvcuda.dll (Windows, MinGW cross-compile), so an UNMODIFIED CUDA
 * driver-API program runs on an Intel device by putting this library first on the loader path (Linux) or next to the
 * .exe (Windows: the application directory is searched before System32); the same binary still runs on NVIDIA.
 *
 * Bare contract:
 *   - Kernels are NEVER translated at run time. cuModuleLoadData hashes the module image (sha256 of the PTX text, or
 *     of the whole fatbin) and loads the SPIR-V that was compiled ahead of time for it (scripts/build_shim_registry.sh,
 *     registry file named by $CUDA_ARC_REGISTRY). An image with no AOT artifact -> CUDA_ERROR_NOT_SUPPORTED.
 *     Registry v3 lines may add `@native=FILE` (a precompiled device binary, path relative to the registry like the
 *     .spv): the Level Zero backend loads it first and falls back to the SPIR-V, reporting the fallback per module.
 *   - Device memory: CUdeviceptr values are real device addresses (OpenCL coarse-grain SVM / Level Zero USM device
 *     allocations), so CUDA-style pointer arithmetic (d + offset) is valid, exactly as the translated kernels expect.
 *   - Only what is implemented is claimed: 2-D/3-D grids, dynamic shared memory, unknown attributes -> NOT_SUPPORTED.
 * This file is the CUDA logic; the vendor API sits behind a backend table (bca_backend.h):
 *   backend_opencl.c (Intel OpenCL) and backend_l0.c (Level Zero).
 * Backend choice: $CUDA_ARC_BACKEND = l0 | opencl; default Level Zero when a Level Zero GPU exists, else OpenCL.
 * Device choice: $CUDA_ARC_DEVICE = gpu (default) | cpu (Intel's CPU OpenCL runtime, functional pre-check; forces the
 * OpenCL backend, Level Zero has no CPU device).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bca_backend.h"
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;

/* ---- sha256 (FIPS 180-4) ------------------------------------------------------------------------------------- */
static const uint32_t K256[64] = {
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
  0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
  0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
  0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
  0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
  0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
  0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
  0xc67178f2};
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha256_block(uint32_t h[8], const unsigned char *p) {
  uint32_t w[64];
  for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
  for (int i = 0; i < 64; i++) {
    uint32_t t1 = hh + (ROR(e, 6) ^ ROR(e, 11) ^ ROR(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i];
    uint32_t t2 = (ROR(a, 2) ^ ROR(a, 13) ^ ROR(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
    hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}
static void sha256_hex(const void *data, size_t len, char out[65]) {
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  const unsigned char *p = data;
  size_t i = 0;
  for (; i + 64 <= len; i += 64) sha256_block(h, p + i);
  unsigned char tail[128] = {0};
  size_t r = len - i;
  memcpy(tail, p + i, r);
  tail[r] = 0x80;
  size_t tl = (r + 9 <= 64) ? 64 : 128;
  uint64_t bits = (uint64_t)len * 8;
  for (int k = 0; k < 8; k++) tail[tl - 1 - k] = (unsigned char)(bits >> (8 * k));
  sha256_block(h, tail);
  if (tl == 128) sha256_block(h, tail + 64);
  for (int k = 0; k < 8; k++) sprintf(out + 8 * k, "%08x", h[k]);
}

/* ---- state ---------------------------------------------------------------------------------------------------- */
static const bca_backend *B;                                                    /* chosen at cuInit */
struct CUctx_st { int dummy; };
struct CUstream_st { void *q; };
struct CUevent_st { void *e; };
/* kinds: legacy registry argkinds (p/i/f, 4-byte scalars, 1-D launches only). abi: translator `bca-abi` launch ABI
   (registry v2): q = 64-bit (pointer or integer), v<N>a<A> = N raw bytes by value, s<N> = N-byte scalar; hidden ntid,
   dyn (__local block of the launch's sharedMemBytes), abort (device trap/printf buffer, checked at synchronisation);
   nontid = no hidden _ntid_x parameter (plain OpenCL C kernels, e.g. libcublas_arc's). */
struct CUfunc_st { void *k; char kinds[32]; int nargs; int v2; int psize[256]; char pkind[256]; int dyn, abort_, nontid; char name[192]; };
/* CUDA_ARC_TRACE=1: one stderr line per module load (before and after) and per kernel launch, flushed, so the last line
   before a crash inside the vendor runtime names the module / kernel that caused it */
static int trace_on(void) { static int t = -1; if (t < 0) { const char *e = getenv("CUDA_ARC_TRACE"); t = e && *e && *e != '0'; } return t; }
/* lazy (registry `@perkernel`): spv is a DIRECTORY of k<i>.spv (+ k<i>.<dev>.bin); a kernel is built on its first lookup and
   cached in kp[i] — a module of thousands of kernels no longer compiles all of them on first use */
struct CUmod_st { void *p; char spv[1600]; char *sigs; int native; int lazy; char natdev[32]; void **kp; int nkp; };

static struct {
  int inited;
  void *q;                                                                      /* null-stream queue */
  struct CUctx_st ctxobj;
  CUcontext current;
  char registry[1024];
  void *streams[1024]; int nstreams;
  size_t allocated;
  struct { void *p; size_t n; } *allocs; int nallocs, callocs;
} G;
static CUresult abort_check(void);
static void alloc_note(void *p, size_t n) {
  if (G.nallocs == G.callocs) { G.callocs = G.callocs ? 2 * G.callocs : 256; G.allocs = realloc(G.allocs, sizeof *G.allocs * (size_t)G.callocs); if (!G.allocs) abort(); }
  G.allocs[G.nallocs].p = p; G.allocs[G.nallocs].n = n; G.nallocs++;
}
static size_t alloc_forget(void *p) {
  for (int i = 0; i < G.nallocs; i++) if (G.allocs[i].p == p) { size_t n = G.allocs[i].n; G.allocs[i] = G.allocs[--G.nallocs]; return n; }
  return 0;
}

static CUresult init_backend(void) {
  if (G.inited) return CUDA_SUCCESS;
  const char *want = getenv("CUDA_ARC_DEVICE"), *be = getenv("CUDA_ARC_BACKEND");
  int cpu = want && !strcmp(want, "cpu");
  CUresult rc;
  if (be && *be && strcmp(be, "l0") && strcmp(be, "opencl")) {
    fprintf(stderr, "libcuda_arc: CUDA_ARC_BACKEND=%s is not a backend (l0 | opencl)\n", be);
    return CUDA_ERROR_NO_DEVICE;
  }
  if (be && !strcmp(be, "l0") && cpu)
    fprintf(stderr, "libcuda_arc: CUDA_ARC_DEVICE=cpu forces the OpenCL backend (Level Zero has no CPU device)\n");
  if (cpu || (be && !strcmp(be, "opencl"))) { B = &bca_backend_opencl; rc = B->init(cpu, 0); }
  else if (be && !strcmp(be, "l0")) { B = &bca_backend_l0; rc = B->init(0, 0); }
  else {                                                                        /* default: Level Zero GPU if present */
    B = &bca_backend_l0; rc = B->init(0, 1);
    if (rc != CUDA_SUCCESS) { B = &bca_backend_opencl; rc = B->init(0, 0); }
  }
  if (rc != CUDA_SUCCESS) return rc;
  G.q = B->null_queue();
  const char *reg = getenv("CUDA_ARC_REGISTRY");
  snprintf(G.registry, sizeof G.registry, "%s", reg ? reg : "registry.txt");
  G.inited = 1;
  return CUDA_SUCCESS;
}

/* CUDA's special stream handles are constants, not objects: 0 = default, 0x1 = CU_STREAM_LEGACY (cudaStreamLegacy),
   0x2 = CU_STREAM_PER_THREAD (cudaStreamPerThread, used by llama.cpp for weight uploads). All map to the default queue
   (one host thread drives a context here, so per-thread == legacy ordering). Dereferencing 0x2 was a segfault. */
#define SPECIAL_STREAM(s) ((uintptr_t)(s) <= 2)
static void *qof(CUstream s) { return SPECIAL_STREAM(s) ? G.q : s->q; }
static void finish_all(void) { B->finish(G.q); for (int i = 0; i < G.nstreams; i++) B->finish(G.streams[i]); }

/* ---- init / device -------------------------------------------------------------------------------------------- */
EXPORT CUresult cuInit(unsigned flags) { (void)flags; return init_backend(); }
EXPORT CUresult cuDriverGetVersion(int *v) { if (!v) return CUDA_ERROR_INVALID_VALUE; *v = 12040; return CUDA_SUCCESS; }
EXPORT CUresult cuDeviceGetCount(int *n) { if (!G.inited) return CUDA_ERROR_NOT_INITIALIZED; *n = 1; return CUDA_SUCCESS; }
EXPORT CUresult cuDeviceGet(CUdevice *d, int ord) {
  if (!G.inited) return CUDA_ERROR_NOT_INITIALIZED;
  if (ord != 0) return CUDA_ERROR_INVALID_DEVICE;
  *d = 0; return CUDA_SUCCESS;
}
EXPORT CUresult cuDeviceGetName(char *name, int len, CUdevice d) {
  if (!G.inited) return CUDA_ERROR_NOT_INITIALIZED;
  (void)d;
  bca_devinfo di; B->devinfo(&di);
  snprintf(name, (size_t)len, "%s (Bare CUDA Arc)", di.name);
  return CUDA_SUCCESS;
}
EXPORT CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice d) {
  (void)d;
  if (!G.inited) return CUDA_ERROR_NOT_INITIALIZED;
  bca_devinfo di; B->devinfo(&di);
  *bytes = (size_t)di.global_mem; return CUDA_SUCCESS;
}
EXPORT CUresult cuDeviceGetAttribute(int *v, int attrib, CUdevice d) {
  (void)d;
  if (!G.inited) return CUDA_ERROR_NOT_INITIALIZED;
  bca_devinfo di; B->devinfo(&di);
  switch (attrib) {
    case 1: *v = (int)di.max_wg; return CUDA_SUCCESS;                           /* MAX_THREADS_PER_BLOCK */
    case 10: *v = 32; return CUDA_SUCCESS;                                       /* WARP_SIZE */
    case 16: *v = (int)di.cus; return CUDA_SUCCESS;                              /* MULTIPROCESSOR_COUNT */
    case 2: case 3: *v = (int)di.wi[attrib - 2]; return CUDA_SUCCESS;            /* MAX_BLOCK_DIM_X/Y */
    case 4: *v = 64; return CUDA_SUCCESS;                                        /* MAX_BLOCK_DIM_Z (CUDA's limit) */
    case 5: *v = 2147483647; return CUDA_SUCCESS;                                /* MAX_GRID_DIM_X */
    case 6: case 7: *v = 65535; return CUDA_SUCCESS;                             /* MAX_GRID_DIM_Y/Z */
    case 8: case 97: case 81: *v = (int)di.local_mem; return CUDA_SUCCESS;       /* shared per block / opt-in / per MP */
    case 9: *v = (int)di.const_buf; return CUDA_SUCCESS;                         /* TOTAL_CONSTANT_MEMORY */
    case 12: case 82: *v = 65536; return CUDA_SUCCESS;                          /* registers per block / per MP */
    case 13: *v = (int)di.clock_mhz * 1000; return CUDA_SUCCESS;                 /* kHz */
    case 18: *v = di.unified ? 1 : 0; return CUDA_SUCCESS;                       /* INTEGRATED (measured: cudaDevAttrIntegrated = 18) */
    case 19: case 83: case 89: case 91: *v = 0; return CUDA_SUCCESS;            /* map host memory / managed / concurrent managed /
                                                                                    host pointer for registered memory: not offered */
    case 20: *v = 0; return CUDA_SUCCESS;                                        /* COMPUTE_MODE: default */
    case 95: *v = 0; return CUDA_SUCCESS;                                        /* COOPERATIVE_LAUNCH: no (llama.cpp CUDA_CHECKs this at
                                                                                    init and then uses its non-cooperative paths) */
    case 31: *v = 1; return CUDA_SUCCESS;                                        /* CONCURRENT_KERNELS (in-order queues per stream) */
    case 33: case 34: case 50: *v = 0; return CUDA_SUCCESS;                      /* PCI bus / device / domain */
    case 39: *v = (int)di.max_wg * 2; return CUDA_SUCCESS;                       /* threads per MP */
    case 75: *v = 7; return CUDA_SUCCESS;                                        /* COMPUTE_CAPABILITY_MAJOR: the sm_75 PTX we translate */
    case 76: *v = 5; return CUDA_SUCCESS;                                        /* COMPUTE_CAPABILITY_MINOR */
    case 102: *v = 0; return CUDA_SUCCESS;                                       /* VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: no (cuMem* VMM refused) */
    default:
      fprintf(stderr, "libcuda_arc: device attribute %d not implemented\n", attrib);
      return CUDA_ERROR_NOT_SUPPORTED;
  }
}

/* ---- contexts ------------------------------------------------------------------------------------------------- */
EXPORT CUresult cuCtxCreate_v2(CUcontext *c, unsigned flags, CUdevice d) {
  (void)flags; (void)d;
  if (!G.inited) return CUDA_ERROR_NOT_INITIALIZED;
  G.current = &G.ctxobj; *c = G.current; return CUDA_SUCCESS;
}
EXPORT CUresult cuCtxDestroy_v2(CUcontext c) { (void)c; B->finish(G.q); G.current = NULL; return CUDA_SUCCESS; }
EXPORT CUresult cuDevicePrimaryCtxRetain(CUcontext *c, CUdevice d) { return cuCtxCreate_v2(c, 0, d); }
EXPORT CUresult cuDevicePrimaryCtxRelease_v2(CUdevice d) { (void)d; return CUDA_SUCCESS; }
EXPORT CUresult cuCtxSetCurrent(CUcontext c) { G.current = c; return CUDA_SUCCESS; }
EXPORT CUresult cuCtxGetCurrent(CUcontext *c) { *c = G.current; return CUDA_SUCCESS; }
EXPORT CUresult cuCtxSynchronize(void) {
  if (B->finish(G.q) != 0) return CUDA_ERROR_LAUNCH_FAILED;
  for (int i = 0; i < G.nstreams; i++) if (B->finish(G.streams[i]) != 0) return CUDA_ERROR_LAUNCH_FAILED;
  return abort_check();
}

/* ---- memory (CUdeviceptr is a real device address) ------------------------------------------------------------ */
EXPORT CUresult cuMemAlloc_v2(CUdeviceptr *p, size_t bytes) {
  if (!G.inited) return CUDA_ERROR_NOT_INITIALIZED;
  void *m = B->mem_alloc(bytes ? bytes : 4);
  if (m) { G.allocated += bytes; alloc_note(m, bytes); }
  if (!m) return CUDA_ERROR_OUT_OF_MEMORY;
  *p = (CUdeviceptr)(uintptr_t)m; return CUDA_SUCCESS;
}
EXPORT CUresult cuMemFree_v2(CUdeviceptr p) {
  if (!p) return CUDA_SUCCESS;
  finish_all();                                                                 /* CUDA: free waits for prior work */
  G.allocated -= alloc_forget((void *)(uintptr_t)p);
  B->mem_free((void *)(uintptr_t)p); return CUDA_SUCCESS;
}
EXPORT CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t n) {
  return B->copy(G.q, 1, (void *)(uintptr_t)dst, src, n) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t n) {
  return B->copy(G.q, 1, dst, (void *)(uintptr_t)src, n) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemcpyDtoD_v2(CUdeviceptr dst, CUdeviceptr src, size_t n) {
  return B->copy(G.q, 1, (void *)(uintptr_t)dst, (void *)(uintptr_t)src, n) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemsetD32_v2(CUdeviceptr dst, unsigned v, size_t n) {
  return B->fill(G.q, (void *)(uintptr_t)dst, &v, 4, n * 4) == 0 && B->finish(G.q) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemsetD8_v2(CUdeviceptr dst, unsigned char v, size_t n) {
  return B->fill(G.q, (void *)(uintptr_t)dst, &v, 1, n) == 0 && B->finish(G.q) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

/* ---- small helpers -------------------------------------------------------------------------------------------- */
static int read_line(FILE *f, char **buf) {                                     /* whole line, any length; 0 at EOF */
  size_t cap = 0, n = 0; int ch;
  free(*buf); *buf = NULL;
  while ((ch = fgetc(f)) != EOF) {
    if (n + 2 > cap) { cap = cap ? 2 * cap : 4096; char *nb = realloc(*buf, cap); if (!nb) abort(); *buf = nb; }
    (*buf)[n++] = (char)ch;
    if (ch == '\n') break;
  }
  if (!n) return 0;
  (*buf)[n] = 0; return 1;
}
static const char *strstr_n(const char *s, const char *e, const char *w) {
  size_t wl = strlen(w);
  for (; s + wl <= e; s++) if (!memcmp(s, w, wl)) return s;
  return NULL;
}
static void clReleaseKernel_(struct CUfunc_st *f) { free(f); }
static unsigned char *read_file(const char *path, size_t *n) {                 /* NULL: missing / unreadable */
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
  unsigned char *b = len >= 0 ? malloc(len ? (size_t)len : 1) : NULL;
  if (!b || fread(b, 1, (size_t)len, f) != (size_t)len) { fclose(f); free(b); return NULL; }
  fclose(f);
  *n = (size_t)len;
  return b;
}
/* registry-relative path: a relative `s` is resolved against the registry file's directory */
static void reg_path(char *out, size_t cap, const char *s) {
  const char *slash = strrchr(G.registry, '/');
  const char *bslash = strrchr(G.registry, '\\');                               /* Windows paths */
  if (bslash && (!slash || bslash > slash)) slash = bslash;
  int absolute = s[0] == '/' || s[0] == '\\' || (s[0] && s[1] == ':');
  if (!absolute && slash) snprintf(out, cap, "%.*s%c%s", (int)(slash - G.registry), G.registry, *slash, s);
  else snprintf(out, cap, "%s", s);
}

/* ---- abort buffers: a launch of a kernel with device trap/printf gets a hidden buffer {flags, cursor, capacity,
   dropped} + printf records; it is checked when the host synchronises (CUDA reports a trap at the next sync too) -- */
#define ABORT_CAP 65536
static struct { void **buf; int n, cap; int sticky; } AB;
static CUresult abort_check(void) {
  if (!AB.n) return AB.sticky ? CUDA_ERROR_LAUNCH_FAILED : CUDA_SUCCESS;
  finish_all();
  for (int i = 0; i < AB.n; i++) {
    uint32_t h[4] = {0};
    B->copy(G.q, 1, h, AB.buf[i], sizeof h);
    if (h[0] & 1) { fprintf(stderr, "libcuda_arc: device trap (__trap / assert) in a kernel launch\n"); AB.sticky = 1; }
    if (h[0] & 2) fprintf(stderr, "libcuda_arc: device printf reached (%u bytes of records; text decoding needs the "
                          "module PTX, not wired into the runtime yet)\n", h[1]);
    B->abort_free(AB.buf[i]);
  }
  AB.n = 0;
  return AB.sticky ? CUDA_ERROR_LAUNCH_FAILED : CUDA_SUCCESS;
}

/* ---- modules: AOT registry lookup, never run-time translation ------------------------------------------------ */
static size_t image_len(const void *image) {
  const unsigned char *b = image;
  if (b[0] == 0x50 && b[1] == 0xed && b[2] == 0x55 && b[3] == 0xba) {           /* fatbin magic 0xBA55ED50 */
    uint16_t hdr; uint64_t fat;
    memcpy(&hdr, b + 6, 2); memcpy(&fat, b + 8, 8);
    return (size_t)hdr + (size_t)fat;
  }
  return strlen((const char *)image);                                          /* PTX text */
}

/* one module from SPIR-V (+ optional native device binary); takes ownership of sigs (" name=sig ..." form) */
static CUresult module_create(const void *il, size_t n, const void *nat, size_t nn, const char *label, char *sigs,
                              CUmodule *m) {
  void *p = NULL; int native = 0;
  if (trace_on()) { fprintf(stderr, "libcuda_arc: trace: loading module %s (%zu B SPIR-V%s)\n", label ? label : "?", n, nat ? ", native" : ""); fflush(stderr); }
  CUresult rc = B->module_load(il, n, nat, nn, label, &p, &native);
  if (trace_on()) { fprintf(stderr, "libcuda_arc: trace: module %s -> %d (%s)\n", label ? label : "?", rc, native ? "native" : "spirv"); fflush(stderr); }
  if (rc != CUDA_SUCCESS) { free(sigs); return rc; }
  struct CUmod_st *mod = calloc(1, sizeof *mod);
  if (!mod) abort();
  mod->p = p;
  mod->native = native;
  snprintf(mod->spv, sizeof mod->spv, "%s", label);
  mod->sigs = sigs;
  *m = mod;
  return CUDA_SUCCESS;
}

EXPORT CUresult cuModuleLoadData(CUmodule *m, const void *image) {
  if (!G.inited) return CUDA_ERROR_NOT_INITIALIZED;
  if (!image || !m) return CUDA_ERROR_INVALID_VALUE;
  char sha[65];
  sha256_hex(image, image_len(image), sha);
  FILE *f = fopen(G.registry, "r");
  if (!f) { fprintf(stderr, "libcuda_arc: no AOT registry at %s\n", G.registry); return CUDA_ERROR_NOT_SUPPORTED; }
  char *line = NULL, spv[1600] = "", nat[1600] = "", *sigs = NULL;
  int found = 0, lazy = 0;
  while (read_line(f, &line)) {
    char h[80], s[512];
    int off = 0;
    if (sscanf(line, "%79s %511s %n", h, s, &off) >= 2 && !strcmp(h, sha)) {
      found = 1;
      reg_path(spv, sizeof spv, s);                                             /* spv path relative to the registry */
      char t[512]; int toff = 0;                                                /* registry v3: `@native=FILE` token */
      if (sscanf(line + off, "%511s %n", t, &toff) >= 1 && !strncmp(t, "@native=", 8)) reg_path(nat, sizeof nat, t + 8);
      if (strstr(line + off, "@perkernel")) lazy = 1;                           /* registry v4: per-kernel SPIR-V directory */
      size_t sl = strlen(line + off);
      sigs = malloc(sl + 2); sigs[0] = ' '; memcpy(sigs + 1, line + off, sl + 1);
      break;
    }
  }
  free(line);
  fclose(f);
  if (!found) {
    fprintf(stderr, "libcuda_arc: module %.16s has no AOT SPIR-V (no run-time translation by design)\n", sha);
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  if (lazy) {                                                                    /* nothing built until a kernel is looked up */
    struct CUmod_st *mod = calloc(1, sizeof *mod);
    if (!mod) abort();
    mod->lazy = 1; mod->sigs = sigs;
    snprintf(mod->spv, sizeof mod->spv, "%s", spv);
    const char *nt = strstr(sigs, " @native=");                                 /* per-kernel natives: `@native=<dev>` */
    if (nt) { nt += 9; size_t k = 0; while (nt[k] && nt[k] != ' ' && nt[k] != '\n' && k < sizeof mod->natdev - 1) { mod->natdev[k] = nt[k]; k++; } }
    if (trace_on()) { fprintf(stderr, "libcuda_arc: trace: lazy module %s registered\n", spv); fflush(stderr); }
    *m = mod;
    return CUDA_SUCCESS;
  }
  size_t n = 0, nn = 0;
  unsigned char *il = NULL, *nb = NULL;
  FILE *sf = fopen(spv, "rb");
  if (!sf) { free(sigs); return CUDA_ERROR_NOT_FOUND; }
  fclose(sf);
  if (!(il = read_file(spv, &n))) { free(sigs); return CUDA_ERROR_INVALID_IMAGE; }
  if (B->wants_native && nat[0] && !(nb = read_file(nat, &nn)))
    fprintf(stderr, "libcuda_arc: module %s: native binary %s unreadable\n", spv, nat);
  CUresult rc = module_create(il, n, nb, nb ? nn : 0, spv, sigs, m);
  free(il); free(nb);
  return rc;
}
EXPORT CUresult cuModuleLoadDataEx(CUmodule *m, const void *image, unsigned n, void *opts, void **vals) {
  (void)n; (void)opts; (void)vals; return cuModuleLoadData(m, image);
}
EXPORT CUresult cuModuleUnload(CUmodule m) {
  if (m) {
    if (m->p) B->module_unload(m->p);
    for (int i = 0; i < m->nkp; i++) if (m->kp[i]) B->module_unload(m->kp[i]);
    free(m->kp); free(m->sigs); free(m);
  }
  return CUDA_SUCCESS;
}
EXPORT CUresult cuModuleGetFunction(CUfunction *fn, CUmodule m, const char *name) {
  if (!m || !fn || !name) return CUDA_ERROR_INVALID_VALUE;
  char key[1024];
  snprintf(key, sizeof key, " %s=", name);
  const char *s = strstr(m->sigs, key);
  if (!s) return CUDA_ERROR_NOT_FOUND;
  s += strlen(key);
  if (*s == '!') {                         /* registry: this kernel was refused at build time (`name=!reason`): loud here */
    const char *e = s + 1; while (*e && *e != ' ' && *e != '\n') e++;
    fprintf(stderr, "libcuda_arc: kernel %s was refused at build time (%.*s); it cannot run\n", name, (int)(e - s - 1), s + 1);
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  void *prog = m->p;
  if (m->lazy) {
    /* the kernel's index = how many kernel tokens (`name=abi`, not `@...`) precede its own token in the line */
    const char *tok0 = s - strlen(key) + 1;            /* start of this kernel's `name=` token */
    int idx = -1, count = 0;
    for (const char *q = m->sigs; *q; ) {
      while (*q == ' ' || *q == '\n') q++;
      if (!*q) break;
      const char *e2 = q; while (*e2 && *e2 != ' ' && *e2 != '\n') e2++;
      if (q == tok0) { idx = count; break; }
      if (*q != '@' && memchr(q, '=', (size_t)(e2 - q))) count++;
      q = e2;
    }
    if (idx < 0) return CUDA_ERROR_NOT_FOUND;
    if (idx >= m->nkp) {
      int nc = idx + 1;
      void **nk = realloc(m->kp, sizeof *nk * (size_t)nc); if (!nk) abort();
      for (int i = m->nkp; i < nc; i++) nk[i] = NULL;
      m->kp = nk; m->nkp = nc;
    }
    if (!m->kp[idx]) {
      char kspv[1800], knat[1800]; size_t kn = 0, knn = 0;
      snprintf(kspv, sizeof kspv, "%s/k%d.spv", m->spv, idx);
      snprintf(knat, sizeof knat, "%s/k%d.%s.bin", m->spv, idx, m->natdev);
      unsigned char *il = read_file(kspv, &kn), *nb = NULL;
      if (!il) { fprintf(stderr, "libcuda_arc: kernel %s: %s unreadable\n", name, kspv); return CUDA_ERROR_NOT_FOUND; }
      if (B->wants_native && m->natdev[0]) nb = read_file(knat, &knn);
      int native = 0; void *p = NULL;
      if (trace_on()) { fprintf(stderr, "libcuda_arc: trace: building kernel %s (%s, %zu B)\n", name, kspv, kn); fflush(stderr); }
      CUresult rc = B->module_load(il, kn, nb, nb ? knn : 0, kspv, &p, &native);
      free(il); free(nb);
      if (rc != CUDA_SUCCESS) return rc;
      m->kp[idx] = p;
    }
    prog = m->kp[idx];
  }
  void *k = B->kernel_create(prog, name);
  if (!k) return CUDA_ERROR_NOT_FOUND;
  struct CUfunc_st *f = calloc(1, sizeof *f);
  f->k = k;
  snprintf(f->name, sizeof f->name, "%s", name);
  const char *e = s;
  while (*e && *e != ' ' && *e != '\n' && *e != '\r') e++;
  if (memchr(s, '|', (size_t)(e - s))) {                                      /* registry v2: translator launch ABI */
    f->v2 = 1;
    if (*s == '-') s++;                                                         /* no parameters */
    while (s < e && *s != '|') {
      if (f->nargs >= 256) { clReleaseKernel_(f); return CUDA_ERROR_NOT_SUPPORTED; }
      char kd = *s++; int sz = 8;
      if (kd == 'v' || kd == 's') { sz = (int)strtol(s, (char **)&s, 10); if (*s == 'a') { s++; strtol(s, (char **)&s, 10); } }
      f->pkind[f->nargs] = kd; f->psize[f->nargs] = sz; f->nargs++;
      if (*s == ',') s++;
    }
    if (s < e && *s == '|') s++;
    f->dyn = !!strstr_n(s, e, "dyn"); f->abort_ = !!strstr_n(s, e, "abort"); f->nontid = !!strstr_n(s, e, "nontid");
  } else {
    while (s < e && f->nargs < 31) f->kinds[f->nargs++] = *s++;
  }
  *fn = f;
  return CUDA_SUCCESS;
}

/* ---- launch ----------------------------------------------------------------------------------------------------- */
static CUresult launch_v2(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                          unsigned shmem, CUstream st, void **params, void **extra) {
  if (extra) return CUDA_ERROR_NOT_SUPPORTED;                                   /* CU_LAUNCH_PARAM_BUFFER_* packing */
  if (trace_on()) { fprintf(stderr, "libcuda_arc: trace: launch %s grid %ux%ux%u block %ux%ux%u shmem %u\n", f->name, gx, gy, gz, bx, by, bz, shmem); fflush(stderr); }
  if (!gx || !gy || !gz || !bx || !by || !bz) return CUDA_ERROR_INVALID_VALUE;
  if (shmem && !f->dyn) return CUDA_ERROR_INVALID_VALUE;                         /* no extern __shared__ to size */
  unsigned i = 0;
  for (; i < (unsigned)f->nargs; i++) {
    int rc;
    if (!params || !params[i]) return CUDA_ERROR_INVALID_VALUE;
    if (f->pkind[i] == 'q') {
      /* 64-bit parameter declared as a global pointer: a device address or a plain integer (e.g. int64_t ne00) */
      void *v; memcpy(&v, params[i], 8);
      rc = B->arg_ptr(f->k, i, v);
    } else rc = B->arg(f->k, i, (size_t)f->psize[i], params[i]);               /* scalar / struct by value: raw bytes */
    if (rc != 0) { fprintf(stderr, "libcuda_arc: arg %u (%c%d) rejected: %d\n", i, f->pkind[i], f->psize[i], rc); return CUDA_ERROR_INVALID_VALUE; }
  }
  uint32_t ntid = bx;
  if (!f->nontid && B->arg(f->k, i++, 4, &ntid) != 0) return CUDA_ERROR_INVALID_VALUE;
  if (f->dyn && B->arg(f->k, i++, shmem ? shmem : 16, NULL) != 0) return CUDA_ERROR_INVALID_VALUE;
  void *ab = NULL;
  if (f->abort_) {
    ab = B->abort_alloc(16 + ABORT_CAP);
    if (!ab) return CUDA_ERROR_OUT_OF_MEMORY;
    uint32_t h[4] = {0, 0, ABORT_CAP, 0};
    if (B->fill(qof(st), ab, &h[0], 4, 16 + ABORT_CAP) != 0 ||
        B->copy(qof(st), 0, (char *)ab + 8, &h[2], 4) != 0 ||
        B->arg_ptr(f->k, i++, ab) != 0) { B->abort_free(ab); return CUDA_ERROR_INVALID_VALUE; }
    B->finish(qof(st));                                                         /* the header write reads a stack value */
    if (AB.n == AB.cap) { AB.cap = AB.cap ? 2 * AB.cap : 64; AB.buf = realloc(AB.buf, sizeof *AB.buf * (size_t)AB.cap); if (!AB.buf) abort(); }
    AB.buf[AB.n++] = ab;
  }
  const unsigned grid[3] = {gx, gy, gz}, block[3] = {bx, by, bz};
  int rc = B->launch(qof(st), f->k, 3, grid, block);
  if (rc != 0) { fprintf(stderr, "libcuda_arc: enqueue failed: %d\n", rc); return CUDA_ERROR_LAUNCH_FAILED; }
  return CUDA_SUCCESS;
}

EXPORT CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                               unsigned bz, unsigned shmem, CUstream st, void **params, void **extra) {
  if (!f) return CUDA_ERROR_INVALID_VALUE;
  if (f->v2) return launch_v2(f, gx, gy, gz, bx, by, bz, shmem, st, params, extra);
  if (gy != 1 || gz != 1 || by != 1 || bz != 1 || shmem != 0 || extra) return CUDA_ERROR_NOT_SUPPORTED;
  for (int i = 0; i < f->nargs; i++) {
    int rc;
    if (f->kinds[i] == 'p') rc = B->arg_ptr(f->k, (unsigned)i, (void *)(uintptr_t)*(CUdeviceptr *)params[i]);
    else rc = B->arg(f->k, (unsigned)i, 4, params[i]);                         /* 'i' int32 / 'f' float */
    if (rc != 0) return CUDA_ERROR_INVALID_VALUE;
  }
  uint32_t ntid = bx;                                                           /* blockDim-as-data (family ABI) */
  if (B->arg(f->k, (unsigned)f->nargs, 4, &ntid) != 0) return CUDA_ERROR_INVALID_VALUE;
  const unsigned grid[3] = {gx, 1, 1}, block[3] = {bx, 1, 1};
  return B->launch(qof(st), f->k, 1, grid, block) == 0 ? CUDA_SUCCESS : CUDA_ERROR_LAUNCH_FAILED;
}

/* ---- streams / events ------------------------------------------------------------------------------------------ */
EXPORT CUresult cuStreamCreate(CUstream *s, unsigned flags) {
  (void)flags; int err = 0;
  struct CUstream_st *st = calloc(1, sizeof *st);
  st->q = B->queue_create(&err);
  if (err != 0) { free(st); return CUDA_ERROR_UNKNOWN; }
  if (G.nstreams < 1024) G.streams[G.nstreams++] = st->q;
  *s = st; return CUDA_SUCCESS;
}
EXPORT CUresult cuStreamDestroy_v2(CUstream s) {
  if (!SPECIAL_STREAM(s)) {
    B->finish(s->q);
    for (int i = 0; i < G.nstreams; i++) if (G.streams[i] == s->q) { G.streams[i] = G.streams[--G.nstreams]; break; }
    B->queue_destroy(s->q); free(s);
  }
  return CUDA_SUCCESS;
}
EXPORT CUresult cuStreamSynchronize(CUstream s) {
  if (B->finish(qof(s)) != 0) return CUDA_ERROR_LAUNCH_FAILED;
  return abort_check();
}
EXPORT CUresult cuStreamWaitEvent(CUstream s, CUevent e, unsigned flags) {
  (void)flags;
  if (!e || !e->e) return CUDA_SUCCESS;                                          /* never-recorded event: no wait */
  return B->queue_wait_event(qof(s), e->e) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuEventCreate(CUevent *e, unsigned flags) { (void)flags; *e = calloc(1, sizeof(struct CUevent_st)); return CUDA_SUCCESS; }
EXPORT CUresult cuEventDestroy_v2(CUevent e) { if (e) { if (e->e) B->event_release(e->e); free(e); } return CUDA_SUCCESS; }
EXPORT CUresult cuEventRecord(CUevent e, CUstream s) {
  if (e->e) { B->event_release(e->e); e->e = NULL; }
  return B->event_record(qof(s), &e->e) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuEventSynchronize(CUevent e) {
  if (!e->e) return CUDA_SUCCESS;
  if (B->event_wait(e->e) != 0) return CUDA_ERROR_INVALID_VALUE;
  return abort_check();
}
EXPORT CUresult cuEventElapsedTime(float *ms, CUevent a, CUevent b) {
  if (!a->e || !b->e || B->event_elapsed(a->e, b->e, ms) != 0) return CUDA_ERROR_NOT_READY;
  return CUDA_SUCCESS;
}
/* CUDA 13's <cuda.h> maps cuEventElapsedTime to the _v2 symbol */
EXPORT CUresult cuEventElapsedTime_v2(float *ms, CUevent a, CUevent b) { return cuEventElapsedTime(ms, a, b); }

/* ---- errors ------------------------------------------------------------------------------------------------- */
static const char *ename(CUresult r) {
  switch (r) {
    case CUDA_SUCCESS: return "CUDA_SUCCESS";
    case CUDA_ERROR_INVALID_VALUE: return "CUDA_ERROR_INVALID_VALUE";
    case CUDA_ERROR_OUT_OF_MEMORY: return "CUDA_ERROR_OUT_OF_MEMORY";
    case CUDA_ERROR_NOT_INITIALIZED: return "CUDA_ERROR_NOT_INITIALIZED";
    case CUDA_ERROR_NO_DEVICE: return "CUDA_ERROR_NO_DEVICE";
    case CUDA_ERROR_INVALID_IMAGE: return "CUDA_ERROR_INVALID_IMAGE";
    case CUDA_ERROR_NOT_FOUND: return "CUDA_ERROR_NOT_FOUND";
    case CUDA_ERROR_LAUNCH_FAILED: return "CUDA_ERROR_LAUNCH_FAILED";
    case CUDA_ERROR_NOT_SUPPORTED: return "CUDA_ERROR_NOT_SUPPORTED";
    default: return "CUDA_ERROR_UNKNOWN";
  }
}
EXPORT CUresult cuGetErrorName(CUresult r, const char **s) { *s = ename(r); return CUDA_SUCCESS; }
EXPORT CUresult cuGetErrorString(CUresult r, const char **s) { *s = ename(r); return CUDA_SUCCESS; }

/* ---- virtual memory management: not offered (device attribute 102 reports 0, so callers use plain allocation) --- */
EXPORT CUresult cuMemCreate(void *h, size_t sz, const void *prop, unsigned long long fl) { (void)h; (void)sz; (void)prop; (void)fl; return CUDA_ERROR_NOT_SUPPORTED; }
EXPORT CUresult cuMemRelease(unsigned long long h) { (void)h; return CUDA_ERROR_NOT_SUPPORTED; }
EXPORT CUresult cuMemAddressReserve(CUdeviceptr *p, size_t sz, size_t al, CUdeviceptr a, unsigned long long fl) { (void)p; (void)sz; (void)al; (void)a; (void)fl; return CUDA_ERROR_NOT_SUPPORTED; }
EXPORT CUresult cuMemAddressFree(CUdeviceptr p, size_t sz) { (void)p; (void)sz; return CUDA_ERROR_NOT_SUPPORTED; }
EXPORT CUresult cuMemMap(CUdeviceptr p, size_t sz, size_t off, unsigned long long h, unsigned long long fl) { (void)p; (void)sz; (void)off; (void)h; (void)fl; return CUDA_ERROR_NOT_SUPPORTED; }
EXPORT CUresult cuMemUnmap(CUdeviceptr p, size_t sz) { (void)p; (void)sz; return CUDA_ERROR_NOT_SUPPORTED; }
EXPORT CUresult cuMemSetAccess(CUdeviceptr p, size_t sz, const void *d, size_t n) { (void)p; (void)sz; (void)d; (void)n; return CUDA_ERROR_NOT_SUPPORTED; }
EXPORT CUresult cuMemGetAllocationGranularity(size_t *g, const void *prop, int opt) { (void)g; (void)prop; (void)opt; return CUDA_ERROR_NOT_SUPPORTED; }

/* ---- generic + async memory (both backends accept device and host pointers on either side) ---------------------- */
EXPORT CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) {
  if (!n) return CUDA_SUCCESS;
  return B->copy(qof(s), 0, (void *)(uintptr_t)dst, (const void *)(uintptr_t)src, n) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t n) {
  if (!n) return CUDA_SUCCESS;
  return B->copy(G.q, 1, (void *)(uintptr_t)dst, (const void *)(uintptr_t)src, n) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemsetD8Async(CUdeviceptr dst, unsigned char v, size_t n, CUstream s) {
  if (!n) return CUDA_SUCCESS;
  return B->fill(qof(s), (void *)(uintptr_t)dst, &v, 1, n) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemGetInfo_v2(size_t *free_b, size_t *total) {
  if (!G.inited) return CUDA_ERROR_NOT_INITIALIZED;
  bca_devinfo di; B->devinfo(&di);
  size_t m = (size_t)di.global_mem;
  *total = m; *free_b = m > G.allocated ? m - G.allocated : 0;
  return CUDA_SUCCESS;
}

/* ---- private hooks for libcudart_arc / libcublas_arc (same process, one device state) ----------------------- */
EXPORT void *bca_cl_context(void) { return B && B->cl_context ? B->cl_context() : NULL; }   /* OpenCL backend only */
EXPORT void *bca_cl_device(void) { return B && B->cl_device ? B->cl_device() : NULL; }
EXPORT void *bca_cl_queue(CUstream s) { return B == &bca_backend_opencl ? qof(s) : NULL; }
EXPORT int bca_is_device_ptr(const void *p) {                                     /* inside any live cuMemAlloc block */
  uintptr_t a = (uintptr_t)p;
  for (int i = 0; i < G.nallocs; i++) if (a >= (uintptr_t)G.allocs[i].p && a < (uintptr_t)G.allocs[i].p + G.allocs[i].n) return 1;
  return 0;
}
/* pinned host memory for cudaMallocHost: 1 = allocated by the backend (Level Zero zeMemAllocHost), 0 = the backend
   offers none (OpenCL: the runtime keeps page-aligned host memory), -1 = out of memory */
EXPORT int bca_host_alloc(void **p, size_t n) {
  if (!G.inited || !B->host_alloc) return 0;
  void *m = B->host_alloc(n ? n : 1);
  if (!m) return -1;
  *p = m; return 1;
}
EXPORT void bca_host_free(void *p) { if (G.inited && B->host_free) { finish_all(); B->host_free(p); } }
/* a module from SPIR-V embedded in a library (libcublas_arc), with its kernel signatures in registry v2 form
   ("name=kinds|hidden name=..."; `|nontid` for plain OpenCL C kernels); launched through cuLaunchKernel */
EXPORT CUresult bca_module_load_spirv(const void *spv, size_t n, const char *sigs, CUmodule *out) {
  if (!G.inited) return CUDA_ERROR_NOT_INITIALIZED;
  if (!spv || !n || !sigs || !out) return CUDA_ERROR_INVALID_VALUE;
  size_t sl = strlen(sigs);
  char *s = malloc(sl + 2);
  if (!s) return CUDA_ERROR_OUT_OF_MEMORY;
  s[0] = ' '; memcpy(s + 1, sigs, sl + 1);
  return module_create(spv, n, NULL, 0, "(embedded SPIR-V)", s, out);
}
/* which image a module was loaded from: "native" (registry @native binary, Level Zero), "spirv" */
EXPORT const char *bca_module_format(CUmodule m) { return !m ? NULL : m->native ? "native" : "spirv"; }
EXPORT const char *bca_backend_name(void) { return B ? B->name : NULL; }
