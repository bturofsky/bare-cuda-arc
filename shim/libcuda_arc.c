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
 *   - Device memory is OpenCL coarse-grain SVM: CUdeviceptr values are real device addresses, so CUDA-style pointer
 *     arithmetic (d + offset) is valid, exactly as the translated kernels expect.
 *   - Only what is implemented is claimed: 2-D/3-D grids, dynamic shared memory, unknown attributes -> NOT_SUPPORTED.
 * Device choice: $CUDA_ARC_DEVICE = gpu (default) | cpu (Intel's CPU OpenCL runtime, functional pre-check).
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
#define OPENCL_LIB "OpenCL.dll"
static void *lib_open(const char *n) { return (void *)LoadLibraryA(n); }
static void *lib_sym(void *h, const char *n) { return (void *)GetProcAddress((HMODULE)h, n); }
#else
#include <dlfcn.h>
#define EXPORT __attribute__((visibility("default")))
#define OPENCL_LIB "libOpenCL.so.1"
static void *lib_open(const char *n) { return dlopen(n, RTLD_NOW | RTLD_LOCAL); }
static void *lib_sym(void *h, const char *n) { return dlsym(h, n); }
#endif

/* OpenCL is loaded at run time (OpenCL.dll / libOpenCL.so.1, the vendor ICD loader): no link-time dependency, so the
   same source builds as nvcuda.dll (MinGW cross-compile) and libcuda.so.1. */
#define CL_FUNCS(X) X(clGetPlatformIDs) X(clGetDeviceIDs) X(clGetDeviceInfo) X(clCreateContext) \
  X(clCreateCommandQueueWithProperties) X(clSVMAlloc) X(clSVMFree) X(clEnqueueSVMMemcpy) X(clEnqueueSVMMemFill) \
  X(clCreateProgramWithIL) X(clBuildProgram) X(clGetProgramBuildInfo) X(clReleaseProgram) X(clCreateKernel) \
  X(clSetKernelArgSVMPointer) X(clSetKernelArg) X(clEnqueueNDRangeKernel) X(clFinish) X(clReleaseCommandQueue) \
  X(clEnqueueMarkerWithWaitList) X(clWaitForEvents) X(clGetEventProfilingInfo) X(clReleaseEvent) \
  X(clEnqueueBarrierWithWaitList) X(clRetainEvent) X(clGetEventInfo) X(clFlush) X(clGetKernelWorkGroupInfo)
#define DECL_FN(f) static __typeof__(&f) p_##f;
CL_FUNCS(DECL_FN)
#define clGetPlatformIDs p_clGetPlatformIDs
#define clGetDeviceIDs p_clGetDeviceIDs
#define clGetDeviceInfo p_clGetDeviceInfo
#define clCreateContext p_clCreateContext
#define clCreateCommandQueueWithProperties p_clCreateCommandQueueWithProperties
#define clSVMAlloc p_clSVMAlloc
#define clSVMFree p_clSVMFree
#define clEnqueueSVMMemcpy p_clEnqueueSVMMemcpy
#define clEnqueueSVMMemFill p_clEnqueueSVMMemFill
#define clCreateProgramWithIL p_clCreateProgramWithIL
#define clBuildProgram p_clBuildProgram
#define clGetProgramBuildInfo p_clGetProgramBuildInfo
#define clReleaseProgram p_clReleaseProgram
#define clCreateKernel p_clCreateKernel
#define clSetKernelArgSVMPointer p_clSetKernelArgSVMPointer
#define clSetKernelArg p_clSetKernelArg
#define clEnqueueNDRangeKernel p_clEnqueueNDRangeKernel
#define clFinish p_clFinish
#define clReleaseCommandQueue p_clReleaseCommandQueue
#define clEnqueueMarkerWithWaitList p_clEnqueueMarkerWithWaitList
#define clWaitForEvents p_clWaitForEvents
#define clGetEventProfilingInfo p_clGetEventProfilingInfo
#define clReleaseEvent p_clReleaseEvent
#define clEnqueueBarrierWithWaitList p_clEnqueueBarrierWithWaitList
#define clRetainEvent p_clRetainEvent
#define clGetEventInfo p_clGetEventInfo
#define clFlush p_clFlush
#define clGetKernelWorkGroupInfo p_clGetKernelWorkGroupInfo

static int load_opencl(void) {
  static int done = 0, ok = 0;
  if (done) return ok;
  done = 1;
  void *h = lib_open(OPENCL_LIB);
  if (!h) { fprintf(stderr, "libcuda_arc: cannot load %s\n", OPENCL_LIB); return 0; }
  ok = 1;
#define LOAD_FN(f) p_##f = (__typeof__(p_##f))lib_sym(h, #f); if (!p_##f) { fprintf(stderr, "libcuda_arc: %s missing in %s\n", #f, OPENCL_LIB); ok = 0; }
  CL_FUNCS(LOAD_FN)
  return ok;
}

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;

enum {
  CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_OUT_OF_MEMORY = 2, CUDA_ERROR_NOT_INITIALIZED = 3,
  CUDA_ERROR_NO_DEVICE = 100, CUDA_ERROR_INVALID_DEVICE = 101, CUDA_ERROR_INVALID_IMAGE = 200,
  CUDA_ERROR_INVALID_CONTEXT = 201, CUDA_ERROR_NOT_FOUND = 500, CUDA_ERROR_NOT_READY = 600,
  CUDA_ERROR_LAUNCH_FAILED = 719, CUDA_ERROR_NOT_SUPPORTED = 801, CUDA_ERROR_UNKNOWN = 999
};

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
struct CUctx_st { int dummy; };
struct CUstream_st { cl_command_queue q; };
struct CUevent_st { cl_event e; };
/* kinds: legacy registry argkinds (p/i/f, 4-byte scalars, 1-D launches only). abi: translator `bca-abi` launch ABI
   (registry v2): q = 64-bit (pointer or integer), v<N>a<A> = N raw bytes by value, s<N> = N-byte scalar; hidden ntid,
   dyn (__local block of the launch's sharedMemBytes), abort (device trap/printf buffer, checked at synchronisation). */
struct CUfunc_st { cl_kernel k; char kinds[32]; int nargs; int v2; int psize[256]; char pkind[256]; int dyn, abort_; };
struct CUmod_st { cl_program p; char spv[1600]; char *sigs; };

static struct {
  int inited;
  cl_platform_id plat;
  cl_device_id dev;
  cl_context ctx;
  cl_command_queue q;
  struct CUctx_st ctxobj;
  CUcontext current;
  char registry[1024];
  cl_command_queue streams[1024]; int nstreams;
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

static CUresult init_cl(void) {
  if (G.inited) return CUDA_SUCCESS;
  if (!load_opencl()) return CUDA_ERROR_NO_DEVICE;
  const char *want = getenv("CUDA_ARC_DEVICE");
  cl_device_type ty = (want && !strcmp(want, "cpu")) ? CL_DEVICE_TYPE_CPU : CL_DEVICE_TYPE_GPU;
  cl_uint np = 0;
  if (clGetPlatformIDs(0, NULL, &np) != CL_SUCCESS || np == 0) return CUDA_ERROR_NO_DEVICE;
  cl_platform_id plats[16];
  if (np > 16) np = 16;
  clGetPlatformIDs(np, plats, NULL);
  for (cl_uint i = 0; i < np && !G.dev; i++) {
    cl_device_id d; cl_uint nd = 0;
    if (clGetDeviceIDs(plats[i], ty, 1, &d, &nd) != CL_SUCCESS || nd == 0) continue;
    char vendor[256] = "";
    clGetDeviceInfo(d, CL_DEVICE_VENDOR, sizeof vendor, vendor, NULL);
    if (strstr(vendor, "Intel")) { G.plat = plats[i]; G.dev = d; }
  }
  if (!G.dev) return CUDA_ERROR_NO_DEVICE;
  cl_int err;
  G.ctx = clCreateContext(NULL, 1, &G.dev, NULL, NULL, &err);
  if (err != CL_SUCCESS) return CUDA_ERROR_UNKNOWN;
  cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
  G.q = clCreateCommandQueueWithProperties(G.ctx, G.dev, props, &err);
  if (err != CL_SUCCESS) return CUDA_ERROR_UNKNOWN;
  const char *reg = getenv("CUDA_ARC_REGISTRY");
  snprintf(G.registry, sizeof G.registry, "%s", reg ? reg : "registry.txt");
  G.inited = 1;
  return CUDA_SUCCESS;
}

static cl_command_queue qof(CUstream s) { return s ? s->q : G.q; }

/* ---- init / device -------------------------------------------------------------------------------------------- */
EXPORT CUresult cuInit(unsigned flags) { (void)flags; return init_cl(); }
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
  char n[256] = "";
  clGetDeviceInfo(G.dev, CL_DEVICE_NAME, sizeof n, n, NULL);
  snprintf(name, (size_t)len, "%s (Bare CUDA Arc)", n);
  return CUDA_SUCCESS;
}
EXPORT CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice d) {
  (void)d; cl_ulong m = 0;
  clGetDeviceInfo(G.dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof m, &m, NULL);
  *bytes = (size_t)m; return CUDA_SUCCESS;
}
EXPORT CUresult cuDeviceGetAttribute(int *v, int attrib, CUdevice d) {
  (void)d;
  cl_uint cu = 0; size_t wg = 0;
  switch (attrib) {
    case 1: clGetDeviceInfo(G.dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof wg, &wg, NULL); *v = (int)wg; return CUDA_SUCCESS; /* MAX_THREADS_PER_BLOCK */
    case 10: *v = 32; return CUDA_SUCCESS;                                                                               /* WARP_SIZE */
    case 16: clGetDeviceInfo(G.dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, NULL); *v = (int)cu; return CUDA_SUCCESS; /* MULTIPROCESSOR_COUNT */
    case 2: case 3: { size_t d[3] = {0}; clGetDeviceInfo(G.dev, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof d, d, NULL); *v = (int)d[attrib - 2]; return CUDA_SUCCESS; }
    case 4: *v = 64; return CUDA_SUCCESS;                                        /* MAX_BLOCK_DIM_Z (CUDA's limit) */
    case 5: *v = 2147483647; return CUDA_SUCCESS;                                /* MAX_GRID_DIM_X */
    case 6: case 7: *v = 65535; return CUDA_SUCCESS;                             /* MAX_GRID_DIM_Y/Z */
    case 8: case 97: case 81: { cl_ulong l = 0; clGetDeviceInfo(G.dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof l, &l, NULL); *v = (int)l; return CUDA_SUCCESS; } /* shared per block / opt-in / per MP */
    case 9: { cl_ulong l = 0; clGetDeviceInfo(G.dev, CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE, sizeof l, &l, NULL); *v = (int)l; return CUDA_SUCCESS; }
    case 12: case 82: *v = 65536; return CUDA_SUCCESS;                          /* registers per block / per MP */
    case 13: { cl_uint mhz = 0; clGetDeviceInfo(G.dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof mhz, &mhz, NULL); *v = (int)mhz * 1000; return CUDA_SUCCESS; } /* kHz */
    case 19: { cl_bool u = 0; clGetDeviceInfo(G.dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof u, &u, NULL); *v = u ? 1 : 0; return CUDA_SUCCESS; } /* INTEGRATED */
    case 20: case 83: case 89: *v = 0; return CUDA_SUCCESS;                      /* map host memory / managed / concurrent managed: not offered */
    case 31: *v = 1; return CUDA_SUCCESS;                                        /* CONCURRENT_KERNELS (in-order queues per stream) */
    case 33: case 34: case 50: *v = 0; return CUDA_SUCCESS;                      /* PCI bus / device / domain */
    case 39: { size_t w = 0; clGetDeviceInfo(G.dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof w, &w, NULL); *v = (int)w * 2; return CUDA_SUCCESS; } /* threads per MP */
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
EXPORT CUresult cuCtxDestroy_v2(CUcontext c) { (void)c; clFinish(G.q); G.current = NULL; return CUDA_SUCCESS; }
EXPORT CUresult cuDevicePrimaryCtxRetain(CUcontext *c, CUdevice d) { return cuCtxCreate_v2(c, 0, d); }
EXPORT CUresult cuDevicePrimaryCtxRelease_v2(CUdevice d) { (void)d; return CUDA_SUCCESS; }
EXPORT CUresult cuCtxSetCurrent(CUcontext c) { G.current = c; return CUDA_SUCCESS; }
EXPORT CUresult cuCtxGetCurrent(CUcontext *c) { *c = G.current; return CUDA_SUCCESS; }
EXPORT CUresult cuCtxSynchronize(void) {
  if (clFinish(G.q) != CL_SUCCESS) return CUDA_ERROR_LAUNCH_FAILED;
  for (int i = 0; i < G.nstreams; i++) if (clFinish(G.streams[i]) != CL_SUCCESS) return CUDA_ERROR_LAUNCH_FAILED;
  return abort_check();
}

/* ---- memory (coarse-grain SVM: CUdeviceptr is a real device address) ----------------------------------------- */
EXPORT CUresult cuMemAlloc_v2(CUdeviceptr *p, size_t bytes) {
  if (!G.inited) return CUDA_ERROR_NOT_INITIALIZED;
  void *m = clSVMAlloc(G.ctx, CL_MEM_READ_WRITE, bytes ? bytes : 4, 0);
  if (m) { G.allocated += bytes; alloc_note(m, bytes); }
  if (!m) return CUDA_ERROR_OUT_OF_MEMORY;
  *p = (CUdeviceptr)(uintptr_t)m; return CUDA_SUCCESS;
}
EXPORT CUresult cuMemFree_v2(CUdeviceptr p) {
  if (!p) return CUDA_SUCCESS;
  clFinish(G.q);
  for (int i = 0; i < G.nstreams; i++) clFinish(G.streams[i]);                 /* CUDA: free waits for prior work */
  G.allocated -= alloc_forget((void *)(uintptr_t)p);
  clSVMFree(G.ctx, (void *)(uintptr_t)p); return CUDA_SUCCESS;
}
EXPORT CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t n) {
  return clEnqueueSVMMemcpy(G.q, CL_TRUE, (void *)(uintptr_t)dst, src, n, 0, NULL, NULL) == CL_SUCCESS ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t n) {
  return clEnqueueSVMMemcpy(G.q, CL_TRUE, dst, (void *)(uintptr_t)src, n, 0, NULL, NULL) == CL_SUCCESS ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemcpyDtoD_v2(CUdeviceptr dst, CUdeviceptr src, size_t n) {
  return clEnqueueSVMMemcpy(G.q, CL_TRUE, (void *)(uintptr_t)dst, (void *)(uintptr_t)src, n, 0, NULL, NULL) == CL_SUCCESS ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemsetD32_v2(CUdeviceptr dst, unsigned v, size_t n) {
  return clEnqueueSVMMemFill(G.q, (void *)(uintptr_t)dst, &v, 4, n * 4, 0, NULL, NULL) == CL_SUCCESS && clFinish(G.q) == CL_SUCCESS
             ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemsetD8_v2(CUdeviceptr dst, unsigned char v, size_t n) {
  return clEnqueueSVMMemFill(G.q, (void *)(uintptr_t)dst, &v, 1, n, 0, NULL, NULL) == CL_SUCCESS && clFinish(G.q) == CL_SUCCESS
             ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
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

/* ---- abort buffers: a launch of a kernel with device trap/printf gets a hidden buffer {flags, cursor, capacity,
   dropped} + printf records; it is checked when the host synchronises (CUDA reports a trap at the next sync too) -- */
#define ABORT_CAP 65536
static struct { void **buf; int n, cap; int sticky; } AB;
static CUresult abort_check(void) {
  if (!AB.n) return AB.sticky ? CUDA_ERROR_LAUNCH_FAILED : CUDA_SUCCESS;
  clFinish(G.q);
  for (int i = 0; i < G.nstreams; i++) clFinish(G.streams[i]);
  for (int i = 0; i < AB.n; i++) {
    uint32_t h[4] = {0};
    clEnqueueSVMMemcpy(G.q, CL_TRUE, h, AB.buf[i], sizeof h, 0, NULL, NULL);
    if (h[0] & 1) { fprintf(stderr, "libcuda_arc: device trap (__trap / assert) in a kernel launch\n"); AB.sticky = 1; }
    if (h[0] & 2) fprintf(stderr, "libcuda_arc: device printf reached (%u bytes of records; text decoding needs the "
                          "module PTX, not wired into the runtime yet)\n", h[1]);
    clSVMFree(G.ctx, AB.buf[i]);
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

EXPORT CUresult cuModuleLoadData(CUmodule *m, const void *image) {
  if (!G.inited) return CUDA_ERROR_NOT_INITIALIZED;
  if (!image || !m) return CUDA_ERROR_INVALID_VALUE;
  char sha[65];
  sha256_hex(image, image_len(image), sha);
  FILE *f = fopen(G.registry, "r");
  if (!f) { fprintf(stderr, "libcuda_arc: no AOT registry at %s\n", G.registry); return CUDA_ERROR_NOT_SUPPORTED; }
  char *line = NULL, spv[1600] = "", *sigs = NULL;
  int found = 0;
  while (read_line(f, &line)) {
    char h[80], s[512];
    int off = 0;
    if (sscanf(line, "%79s %511s %n", h, s, &off) >= 2 && !strcmp(h, sha)) {
      found = 1;
      /* spv path relative to the registry's directory */
      const char *slash = strrchr(G.registry, '/');
      const char *bslash = strrchr(G.registry, '\\');                       /* Windows paths */
      if (bslash && (!slash || bslash > slash)) slash = bslash;
      int absolute = s[0] == '/' || s[0] == '\\' || (s[0] && s[1] == ':');
      if (!absolute && slash) snprintf(spv, sizeof spv, "%.*s%c%s", (int)(slash - G.registry), G.registry, *slash, s);
      else snprintf(spv, sizeof spv, "%s", s);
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
  FILE *sf = fopen(spv, "rb");
  if (!sf) { free(sigs); return CUDA_ERROR_NOT_FOUND; }
  fseek(sf, 0, SEEK_END); long n = ftell(sf); fseek(sf, 0, SEEK_SET);
  unsigned char *il = malloc((size_t)n);
  if (fread(il, 1, (size_t)n, sf) != (size_t)n) { fclose(sf); free(il); free(sigs); return CUDA_ERROR_INVALID_IMAGE; }
  fclose(sf);
  cl_int err;
  cl_program p = clCreateProgramWithIL(G.ctx, il, (size_t)n, &err);
  free(il);
  if (err != CL_SUCCESS) { free(sigs); return CUDA_ERROR_INVALID_IMAGE; }
  if (clBuildProgram(p, 1, &G.dev, "", NULL, NULL) != CL_SUCCESS) {
    char log[4096] = "";
    clGetProgramBuildInfo(p, G.dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
    fprintf(stderr, "libcuda_arc: build failed: %.400s\n", log);
    clReleaseProgram(p); free(sigs);
    return CUDA_ERROR_INVALID_IMAGE;
  }
  struct CUmod_st *mod = calloc(1, sizeof *mod);
  mod->p = p;
  snprintf(mod->spv, sizeof mod->spv, "%s", spv);
  mod->sigs = sigs;
  *m = mod;
  return CUDA_SUCCESS;
}
EXPORT CUresult cuModuleLoadDataEx(CUmodule *m, const void *image, unsigned n, void *opts, void **vals) {
  (void)n; (void)opts; (void)vals; return cuModuleLoadData(m, image);
}
EXPORT CUresult cuModuleUnload(CUmodule m) { if (m) { clReleaseProgram(m->p); free(m->sigs); free(m); } return CUDA_SUCCESS; }
EXPORT CUresult cuModuleGetFunction(CUfunction *fn, CUmodule m, const char *name) {
  if (!m || !fn || !name) return CUDA_ERROR_INVALID_VALUE;
  char key[1024];
  snprintf(key, sizeof key, " %s=", name);
  const char *s = strstr(m->sigs, key);
  if (!s) return CUDA_ERROR_NOT_FOUND;
  s += strlen(key);
  cl_int err;
  cl_kernel k = clCreateKernel(m->p, name, &err);
  if (err != CL_SUCCESS) return CUDA_ERROR_NOT_FOUND;
  struct CUfunc_st *f = calloc(1, sizeof *f);
  f->k = k;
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
    f->dyn = !!strstr_n(s, e, "dyn"); f->abort_ = !!strstr_n(s, e, "abort");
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
  if (!gx || !gy || !gz || !bx || !by || !bz) return CUDA_ERROR_INVALID_VALUE;
  if (shmem && !f->dyn) return CUDA_ERROR_INVALID_VALUE;                         /* no extern __shared__ to size */
  cl_uint i = 0;
  for (; i < (cl_uint)f->nargs; i++) {
    cl_int rc;
    if (!params || !params[i]) return CUDA_ERROR_INVALID_VALUE;
    if (f->pkind[i] == 'q') {
      /* 64-bit parameter declared as a global pointer: a device address or a plain integer (e.g. int64_t ne00) */
      void *v; memcpy(&v, params[i], 8);
      rc = clSetKernelArgSVMPointer(f->k, i, v);
    } else rc = clSetKernelArg(f->k, i, (size_t)f->psize[i], params[i]);       /* scalar / struct by value: raw bytes */
    if (rc != CL_SUCCESS) { fprintf(stderr, "libcuda_arc: arg %u (%c%d) rejected: %d\n", i, f->pkind[i], f->psize[i], rc); return CUDA_ERROR_INVALID_VALUE; }
  }
  cl_uint ntid = bx;
  if (clSetKernelArg(f->k, i++, 4, &ntid) != CL_SUCCESS) return CUDA_ERROR_INVALID_VALUE;
  if (f->dyn && clSetKernelArg(f->k, i++, shmem ? shmem : 16, NULL) != CL_SUCCESS) return CUDA_ERROR_INVALID_VALUE;
  void *ab = NULL;
  if (f->abort_) {
    ab = clSVMAlloc(G.ctx, CL_MEM_READ_WRITE, 16 + ABORT_CAP, 0);
    if (!ab) return CUDA_ERROR_OUT_OF_MEMORY;
    uint32_t h[4] = {0, 0, ABORT_CAP, 0};
    if (clEnqueueSVMMemFill(qof(st), ab, &h[0], 4, 16 + ABORT_CAP, 0, NULL, NULL) != CL_SUCCESS ||
        clEnqueueSVMMemcpy(qof(st), CL_FALSE, (char *)ab + 8, &h[2], 4, 0, NULL, NULL) != CL_SUCCESS ||
        clSetKernelArgSVMPointer(f->k, i++, ab) != CL_SUCCESS) { clSVMFree(G.ctx, ab); return CUDA_ERROR_INVALID_VALUE; }
    clFinish(qof(st));                                                            /* the header write reads a stack value */
    if (AB.n == AB.cap) { AB.cap = AB.cap ? 2 * AB.cap : 64; AB.buf = realloc(AB.buf, sizeof *AB.buf * (size_t)AB.cap); if (!AB.buf) abort(); }
    AB.buf[AB.n++] = ab;
  }
  size_t gsz[3] = {(size_t)gx * bx, (size_t)gy * by, (size_t)gz * bz}, lsz[3] = {bx, by, bz};
  cl_int rc = clEnqueueNDRangeKernel(qof(st), f->k, 3, NULL, gsz, lsz, 0, NULL, NULL);
  if (rc != CL_SUCCESS) { fprintf(stderr, "libcuda_arc: enqueue failed: %d\n", rc); return CUDA_ERROR_LAUNCH_FAILED; }
  return CUDA_SUCCESS;
}

EXPORT CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                               unsigned bz, unsigned shmem, CUstream st, void **params, void **extra) {
  if (!f) return CUDA_ERROR_INVALID_VALUE;
  if (f->v2) return launch_v2(f, gx, gy, gz, bx, by, bz, shmem, st, params, extra);
  if (gy != 1 || gz != 1 || by != 1 || bz != 1 || shmem != 0 || extra) return CUDA_ERROR_NOT_SUPPORTED;
  for (int i = 0; i < f->nargs; i++) {
    cl_int rc;
    if (f->kinds[i] == 'p') rc = clSetKernelArgSVMPointer(f->k, (cl_uint)i, (void *)(uintptr_t)*(CUdeviceptr *)params[i]);
    else rc = clSetKernelArg(f->k, (cl_uint)i, 4, params[i]);                  /* 'i' int32 / 'f' float */
    if (rc != CL_SUCCESS) return CUDA_ERROR_INVALID_VALUE;
  }
  cl_uint ntid = bx;                                                            /* blockDim-as-data (family ABI) */
  if (clSetKernelArg(f->k, (cl_uint)f->nargs, 4, &ntid) != CL_SUCCESS) return CUDA_ERROR_INVALID_VALUE;
  size_t gsz = (size_t)gx * bx, lsz = bx;
  return clEnqueueNDRangeKernel(qof(st), f->k, 1, NULL, &gsz, &lsz, 0, NULL, NULL) == CL_SUCCESS
             ? CUDA_SUCCESS : CUDA_ERROR_LAUNCH_FAILED;
}

/* ---- streams / events ------------------------------------------------------------------------------------------ */
EXPORT CUresult cuStreamCreate(CUstream *s, unsigned flags) {
  (void)flags; cl_int err;
  cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
  struct CUstream_st *st = calloc(1, sizeof *st);
  st->q = clCreateCommandQueueWithProperties(G.ctx, G.dev, props, &err);
  if (err != CL_SUCCESS) { free(st); return CUDA_ERROR_UNKNOWN; }
  if (G.nstreams < 1024) G.streams[G.nstreams++] = st->q;
  *s = st; return CUDA_SUCCESS;
}
EXPORT CUresult cuStreamDestroy_v2(CUstream s) {
  if (s) {
    clFinish(s->q);
    for (int i = 0; i < G.nstreams; i++) if (G.streams[i] == s->q) { G.streams[i] = G.streams[--G.nstreams]; break; }
    clReleaseCommandQueue(s->q); free(s);
  }
  return CUDA_SUCCESS;
}
EXPORT CUresult cuStreamSynchronize(CUstream s) {
  if (clFinish(qof(s)) != CL_SUCCESS) return CUDA_ERROR_LAUNCH_FAILED;
  return abort_check();
}
EXPORT CUresult cuStreamWaitEvent(CUstream s, CUevent e, unsigned flags) {
  (void)flags;
  if (!e || !e->e) return CUDA_SUCCESS;                                          /* never-recorded event: no wait */
  return clEnqueueBarrierWithWaitList(qof(s), 1, &e->e, NULL) == CL_SUCCESS ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuEventCreate(CUevent *e, unsigned flags) { (void)flags; *e = calloc(1, sizeof(struct CUevent_st)); return CUDA_SUCCESS; }
EXPORT CUresult cuEventDestroy_v2(CUevent e) { if (e) { if (e->e) clReleaseEvent(e->e); free(e); } return CUDA_SUCCESS; }
EXPORT CUresult cuEventRecord(CUevent e, CUstream s) {
  if (e->e) { clReleaseEvent(e->e); e->e = NULL; }
  return clEnqueueMarkerWithWaitList(qof(s), 0, NULL, &e->e) == CL_SUCCESS ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuEventSynchronize(CUevent e) {
  if (!e->e) return CUDA_SUCCESS;
  if (clWaitForEvents(1, &e->e) != CL_SUCCESS) return CUDA_ERROR_INVALID_VALUE;
  return abort_check();
}
EXPORT CUresult cuEventElapsedTime(float *ms, CUevent a, CUevent b) {
  cl_ulong ta = 0, tb = 0;
  if (clGetEventProfilingInfo(a->e, CL_PROFILING_COMMAND_END, sizeof ta, &ta, NULL) != CL_SUCCESS ||
      clGetEventProfilingInfo(b->e, CL_PROFILING_COMMAND_END, sizeof tb, &tb, NULL) != CL_SUCCESS)
    return CUDA_ERROR_NOT_READY;
  *ms = (float)((double)(tb - ta) / 1e6); return CUDA_SUCCESS;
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

/* ---- generic + async memory (SVM memcpy accepts device and host pointers on either side) ------------------------ */
EXPORT CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) {
  if (!n) return CUDA_SUCCESS;
  return clEnqueueSVMMemcpy(qof(s), CL_FALSE, (void *)(uintptr_t)dst, (const void *)(uintptr_t)src, n, 0, NULL, NULL) == CL_SUCCESS
             ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t n) {
  if (!n) return CUDA_SUCCESS;
  return clEnqueueSVMMemcpy(G.q, CL_TRUE, (void *)(uintptr_t)dst, (const void *)(uintptr_t)src, n, 0, NULL, NULL) == CL_SUCCESS
             ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemsetD8Async(CUdeviceptr dst, unsigned char v, size_t n, CUstream s) {
  if (!n) return CUDA_SUCCESS;
  return clEnqueueSVMMemFill(qof(s), (void *)(uintptr_t)dst, &v, 1, n, 0, NULL, NULL) == CL_SUCCESS ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemGetInfo_v2(size_t *free_b, size_t *total) {
  cl_ulong m = 0;
  clGetDeviceInfo(G.dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof m, &m, NULL);
  *total = (size_t)m; *free_b = (size_t)m > G.allocated ? (size_t)m - G.allocated : 0;
  return CUDA_SUCCESS;
}

/* ---- private hooks for libcudart_arc / libcublas_arc (same process, one device state) ----------------------- */
EXPORT void *bca_cl_context(void) { return G.ctx; }
EXPORT void *bca_cl_device(void) { return G.dev; }
EXPORT void *bca_cl_queue(CUstream s) { return qof(s); }
EXPORT int bca_is_device_ptr(const void *p) {                                     /* inside any live cuMemAlloc block */
  uintptr_t a = (uintptr_t)p;
  for (int i = 0; i < G.nallocs; i++) if (a >= (uintptr_t)G.allocs[i].p && a < (uintptr_t)G.allocs[i].p + G.allocs[i].n) return 1;
  return 0;
}
