/*
 * libcudart_arc — the CUDA runtime API on Intel GPUs (Bare CUDA Arc), built as libcudart.so.12.
 *
 * Built as libcudart.so.12 (Linux) and cudart64_12.dll (Windows, MinGW). Our own implementation (no NVIDIA code): a thin layer over libcuda_arc (libcuda.so.1), which holds the one device
 * state. Scope = what llama.cpp's ggml-cuda imports (measured: 60 runtime symbols), with every refusal explicit:
 *   - registration: __cudaRegisterFatBinary/Function/Var + push/pop call configuration (the code nvcc generates for
 *     <<<...>>>); a module loads lazily at its first launch, through the AOT SPIR-V registry ($CUDA_ARC_REGISTRY).
 *   - memory: device = libcuda_arc device memory (OpenCL SVM / Level Zero USM); pinned host = Level Zero host USM
 *     (bca_host_alloc) or, on OpenCL, page-aligned host memory; async copies from pageable host memory
 *     complete before returning (CUDA's own rule for pageable memory), pinned / device ones are queued.
 *   - streams: one in-order queue each (OpenCL queue / Level Zero immediate command list); events = markers;
 *     stream-wait-event = barrier on the event.
 *   - REFUSED, by name: managed memory, mapped host memory, cooperative launches (no grid-wide sync), stream capture
 *     and graphs (llama.cpp disables graphs below compute capability 8.0, and we report 7.5), 3-D peer copies.
 * Struct layouts (cudaDeviceProp 1032 B, cudaLaunchConfig_t 56 B, cudaFuncAttributes 144 B) and enum values were
 * MEASURED with offsetof against the CUDA 12.8 headers llama.cpp was built with (docs/RUNTIME_LAYOUT_cuda12.8.txt).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <malloc.h>
#define EXPORT __declspec(dllexport)
static void *host_alloc(size_t n) { return _aligned_malloc(n ? n : 1, 4096); }
static void host_free(void *p) { _aligned_free(p); }
#else
#define EXPORT __attribute__((visibility("default")))
static void *host_alloc(size_t n) { void *m = NULL; return posix_memalign(&m, 4096, n ? n : 1) ? NULL : m; }
static void host_free(void *p) { free(p); }
#endif

typedef int cudaError_t;
typedef struct { unsigned x, y, z; } dim3;
typedef struct CUstream_st *cudaStream_t;
typedef struct CUevent_st *cudaEvent_t;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef unsigned long long CUdeviceptr;

enum {
  cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorMemoryAllocation = 2, cudaErrorInitializationError = 3,
  cudaErrorInvalidDeviceFunction = 98, cudaErrorNoDevice = 100, cudaErrorInvalidDevice = 101,
  cudaErrorNoKernelImageForDevice = 209, cudaErrorPeerAccessUnsupported = 217, cudaErrorInvalidResourceHandle = 400,
  cudaErrorNotReady = 600, cudaErrorLaunchFailure = 719, cudaErrorNotPermitted = 800, cudaErrorNotSupported = 801,
  cudaErrorStreamCaptureUnsupported = 900, cudaErrorUnknown = 999
};

/* libcuda_arc (driver) */
int cuInit(unsigned);
int cuDevicePrimaryCtxRetain(void **, int);
int cuCtxSetCurrent(void *);
int cuDeviceGetAttribute(int *, int, int);
int cuDeviceGetName(char *, int, int);
int cuDeviceTotalMem_v2(size_t *, int);
int cuMemAlloc_v2(CUdeviceptr *, size_t);
int cuMemFree_v2(CUdeviceptr);
int cuMemcpy(CUdeviceptr, CUdeviceptr, size_t);
int cuMemcpyAsync(CUdeviceptr, CUdeviceptr, size_t, cudaStream_t);
int cuMemsetD8_v2(CUdeviceptr, unsigned char, size_t);
int cuMemsetD8Async(CUdeviceptr, unsigned char, size_t, cudaStream_t);
int cuMemGetInfo_v2(size_t *, size_t *);
int cuModuleLoadData(CUmodule *, const void *);
int cuModuleGetFunction(CUfunction *, CUmodule, const char *);
int cuLaunchKernel(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, cudaStream_t, void **, void **);
int cuStreamCreate(cudaStream_t *, unsigned);
int cuStreamDestroy_v2(cudaStream_t);
int cuStreamSynchronize(cudaStream_t);
int cuStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned);
int cuCtxSynchronize(void);
int cuEventCreate(cudaEvent_t *, unsigned);
int cuEventDestroy_v2(cudaEvent_t);
int cuEventRecord(cudaEvent_t, cudaStream_t);
int cuEventSynchronize(cudaEvent_t);
int bca_is_device_ptr(const void *);
int bca_host_alloc(void **, size_t);                                            /* pinned host memory owned by the backend */
void bca_host_free(void *);

static _Thread_local cudaError_t last_error = cudaSuccess;
static cudaError_t ret(cudaError_t e) { if (e != cudaSuccess) last_error = e; return e; }
/* driver -> runtime error codes (the shared values are equal; the rest map by meaning) */
static cudaError_t from_cu(int r) {
  switch (r) {
    case 0: return cudaSuccess;
    case 1: return cudaErrorInvalidValue;
    case 2: return cudaErrorMemoryAllocation;
    case 3: return cudaErrorInitializationError;
    case 100: return cudaErrorNoDevice;
    case 101: return cudaErrorInvalidDevice;
    case 200: case 500: return cudaErrorNoKernelImageForDevice;                 /* no AOT SPIR-V / kernel not in module */
    case 600: return cudaErrorNotReady;
    case 719: return cudaErrorLaunchFailure;
    case 801: return cudaErrorNotSupported;
    default: return cudaErrorUnknown;
  }
}
#define CU(x) do { int r_ = (x); if (r_) return ret(from_cu(r_)); } while (0)

static int inited;
static cudaError_t init(void) {
  if (inited) return cudaSuccess;
  void *ctx;
  int r = cuInit(0);
  if (!r) r = cuDevicePrimaryCtxRetain(&ctx, 0);
  if (!r) r = cuCtxSetCurrent(ctx);
  if (r) return ret(r == 100 ? cudaErrorNoDevice : cudaErrorInitializationError);
  inited = 1;
  return cudaSuccess;
}
#define INIT() do { cudaError_t e_ = init(); if (e_) return e_; } while (0)

/* ---- registration (what nvcc's host stubs call) ------------------------------------------------------------ */
typedef struct { int magic, version; const void *data; void *filename_or_fatbins; } fatbin_wrapper;
typedef struct { const void *fatbin; CUmodule mod; int tried; } module_rec;
typedef struct { const void *host; module_rec *m; char *name; CUfunction f; } func_rec;
static func_rec *funcs; static int nfuncs, cfuncs;

EXPORT void **__cudaRegisterFatBinary(void *wrapper) {
  module_rec *m = calloc(1, sizeof *m);
  if (!m) abort();
  fatbin_wrapper *w = wrapper;
  m->fatbin = w ? w->data : NULL;
  return (void **)m;
}
EXPORT void __cudaRegisterFatBinaryEnd(void **h) { (void)h; }
EXPORT void __cudaUnregisterFatBinary(void **h) { (void)h; }                     /* modules live until process exit */
EXPORT void __cudaRegisterFunction(void **h, const char *hostFun, char *deviceFun, const char *deviceName, int tl,
                                   void *tid, void *bid, void *bDim, void *gDim, int *wSize) {
  (void)deviceFun; (void)tl; (void)tid; (void)bid; (void)bDim; (void)gDim; (void)wSize;
  if (nfuncs == cfuncs) { cfuncs = cfuncs ? 2 * cfuncs : 1024; funcs = realloc(funcs, sizeof *funcs * (size_t)cfuncs); if (!funcs) abort(); }
  size_t l = strlen(deviceName) + 1;
  char *nm = malloc(l); if (!nm) abort(); memcpy(nm, deviceName, l);
  funcs[nfuncs].host = hostFun; funcs[nfuncs].m = (module_rec *)h; funcs[nfuncs].name = nm; funcs[nfuncs].f = NULL; nfuncs++;
}
/* __device__ / __constant__ variables: their initial values are part of the translated module; host access to them
   (cudaMemcpyToSymbol) is not offered and not imported by llama.cpp. */
EXPORT void __cudaRegisterVar(void **h, char *hostVar, char *devAddr, const char *devName, int ext, size_t size, int constant, int global) {
  (void)h; (void)hostVar; (void)devAddr; (void)devName; (void)ext; (void)size; (void)constant; (void)global;
}

static cudaError_t lookup(const void *host, CUfunction *out) {
  for (int i = 0; i < nfuncs; i++) {
    if (funcs[i].host != host) continue;
    if (funcs[i].f) { *out = funcs[i].f; return cudaSuccess; }
    module_rec *m = funcs[i].m;
    if (!m->mod) {
      if (m->tried) return ret(cudaErrorNoKernelImageForDevice);
      m->tried = 1;
      CU(cuModuleLoadData(&m->mod, m->fatbin));
    }
    CU(cuModuleGetFunction(&funcs[i].f, m->mod, funcs[i].name));
    *out = funcs[i].f;
    return cudaSuccess;
  }
  return ret(cudaErrorInvalidDeviceFunction);
}

/* <<<grid, block, shmem, stream>>>: nvcc pushes the configuration, the stub pops it and calls cudaLaunchKernel */
static _Thread_local struct { dim3 g, b; size_t sh; void *st; } cfg_stack[16];
static _Thread_local int cfg_n;
EXPORT unsigned __cudaPushCallConfiguration(dim3 g, dim3 b, size_t sh, void *st) {
  if (cfg_n == 16) return 1;
  cfg_stack[cfg_n].g = g; cfg_stack[cfg_n].b = b; cfg_stack[cfg_n].sh = sh; cfg_stack[cfg_n].st = st; cfg_n++;
  return 0;
}
EXPORT cudaError_t __cudaPopCallConfiguration(dim3 *g, dim3 *b, size_t *sh, void *st) {
  if (!cfg_n) return cudaErrorInvalidValue;
  cfg_n--;
  *g = cfg_stack[cfg_n].g; *b = cfg_stack[cfg_n].b; *sh = cfg_stack[cfg_n].sh; *(void **)st = cfg_stack[cfg_n].st;
  return cudaSuccess;
}
EXPORT cudaError_t cudaLaunchKernel(const void *func, dim3 g, dim3 b, void **args, size_t sh, cudaStream_t s) {
  INIT();
  CUfunction f;
  cudaError_t e = lookup(func, &f);
  if (e) return e;
  CU(cuLaunchKernel(f, g.x, g.y, g.z, b.x, b.y, b.z, (unsigned)sh, s, args, NULL));
  return cudaSuccess;
}
typedef struct { dim3 gridDim, blockDim; size_t dynamicSmemBytes; cudaStream_t stream; struct { int id; int pad; char val[56]; } *attrs; unsigned numAttrs; } cudaLaunchConfig_t;
EXPORT cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t *c, const void *func, void **args) {
  for (unsigned i = 0; i < c->numAttrs; i++) {
    int id = c->attrs[i].id; int v; memcpy(&v, c->attrs[i].val, 4);
    if (id == 2 && v) return ret(cudaErrorNotSupported);                       /* cudaLaunchAttributeCooperative */
  }
  return cudaLaunchKernel(func, c->gridDim, c->blockDim, args, c->dynamicSmemBytes, c->stream);
}
EXPORT cudaError_t cudaLaunchCooperativeKernel(const void *f, dim3 g, dim3 b, void **a, size_t sh, cudaStream_t s) {
  (void)f; (void)g; (void)b; (void)a; (void)sh; (void)s;
  return ret(cudaErrorNotSupported);                                            /* grid-wide sync is not emulated */
}

/* ---- memory ------------------------------------------------------------------------------------------------- */
static struct { void *p; size_t n; int drv; } *pinned; static int npinned, cpinned;   /* drv: from bca_host_alloc */
static int is_pinned(const void *p) {
  uintptr_t a = (uintptr_t)p;
  for (int i = 0; i < npinned; i++) if (a >= (uintptr_t)pinned[i].p && a < (uintptr_t)pinned[i].p + pinned[i].n) return 1;
  return 0;
}
EXPORT cudaError_t cudaMalloc(void **p, size_t n) { INIT(); CUdeviceptr d = 0; CU(cuMemAlloc_v2(&d, n)); *p = (void *)(uintptr_t)d; return cudaSuccess; }
EXPORT cudaError_t cudaFree(void *p) { INIT(); CU(cuMemFree_v2((CUdeviceptr)(uintptr_t)p)); return cudaSuccess; }
EXPORT cudaError_t cudaMallocHost(void **p, size_t n) {
  INIT();
  void *m = NULL;
  int drv = bca_host_alloc(&m, n);                                              /* Level Zero: zeMemAllocHost */
  if (drv < 0) return ret(cudaErrorMemoryAllocation);
  if (!drv) m = host_alloc(n);                                                  /* OpenCL: page-aligned host memory */
  if (!m) return ret(cudaErrorMemoryAllocation);
  if (npinned == cpinned) { cpinned = cpinned ? 2 * cpinned : 64; pinned = realloc(pinned, sizeof *pinned * (size_t)cpinned); if (!pinned) abort(); }
  pinned[npinned].p = m; pinned[npinned].n = n; pinned[npinned].drv = drv; npinned++;
  *p = m; return cudaSuccess;
}
EXPORT cudaError_t cudaHostAlloc(void **p, size_t n, unsigned flags) {
  if (flags & 2) return ret(cudaErrorNotSupported);                             /* cudaHostAllocMapped */
  return cudaMallocHost(p, n);
}
EXPORT cudaError_t cudaFreeHost(void *p) {
  for (int i = 0; i < npinned; i++)
    if (pinned[i].p == p) { int drv = pinned[i].drv; pinned[i] = pinned[--npinned]; if (drv) bca_host_free(p); else host_free(p); return cudaSuccess; }
  return ret(cudaErrorInvalidValue);
}
EXPORT cudaError_t cudaHostRegister(void *p, size_t n, unsigned flags) { (void)p; (void)n; (void)flags; return cudaSuccess; }
EXPORT cudaError_t cudaHostUnregister(void *p) { (void)p; return cudaSuccess; }
EXPORT cudaError_t cudaHostGetDevicePointer(void **d, void *h, unsigned flags) { (void)d; (void)h; (void)flags; return ret(cudaErrorNotSupported); }
EXPORT cudaError_t cudaMallocManaged(void **p, size_t n, unsigned flags) { (void)p; (void)n; (void)flags; return ret(cudaErrorNotSupported); }
EXPORT cudaError_t cudaMemGetInfo(size_t *fr, size_t *tot) { INIT(); CU(cuMemGetInfo_v2(fr, tot)); return cudaSuccess; }

EXPORT cudaError_t cudaMemcpy(void *dst, const void *src, size_t n, int kind) {
  (void)kind; INIT();                                                           /* SVM: any mix of host/device pointers */
  CU(cuMemcpy((CUdeviceptr)(uintptr_t)dst, (CUdeviceptr)(uintptr_t)src, n));
  return cudaSuccess;
}
/* pageable host memory on either side -> complete before returning (CUDA semantics for pageable memory) */
static int must_block(const void *dst, const void *src) {
  return (!bca_is_device_ptr(dst) && !is_pinned(dst)) || (!bca_is_device_ptr(src) && !is_pinned(src));
}
EXPORT cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t n, int kind, cudaStream_t s) {
  (void)kind; INIT();
  CU(cuMemcpyAsync((CUdeviceptr)(uintptr_t)dst, (CUdeviceptr)(uintptr_t)src, n, s));
  if (must_block(dst, src)) CU(cuStreamSynchronize(s));
  return cudaSuccess;
}
EXPORT cudaError_t cudaMemcpy2DAsync(void *dst, size_t dp, const void *src, size_t sp, size_t w, size_t h, int kind, cudaStream_t s) {
  (void)kind; INIT();
  if (w > dp || w > sp) return ret(cudaErrorInvalidValue);
  if (dp == w && sp == w) CU(cuMemcpyAsync((CUdeviceptr)(uintptr_t)dst, (CUdeviceptr)(uintptr_t)src, w * h, s));
  else for (size_t r = 0; r < h; r++)
    CU(cuMemcpyAsync((CUdeviceptr)((uintptr_t)dst + r * dp), (CUdeviceptr)((uintptr_t)src + r * sp), w, s));
  if (must_block(dst, src)) CU(cuStreamSynchronize(s));
  return cudaSuccess;
}
EXPORT cudaError_t cudaMemcpyPeerAsync(void *dst, int dd, const void *src, int sd, size_t n, cudaStream_t s) {
  if (dd || sd) return ret(cudaErrorInvalidDevice);                             /* one device */
  return cudaMemcpyAsync(dst, src, n, 3, s);
}
EXPORT cudaError_t cudaMemcpy3DPeerAsync(const void *p, cudaStream_t s) { (void)p; (void)s; return ret(cudaErrorNotSupported); }
EXPORT cudaError_t cudaMemset(void *p, int v, size_t n) { INIT(); CU(cuMemsetD8_v2((CUdeviceptr)(uintptr_t)p, (unsigned char)v, n)); return cudaSuccess; }
EXPORT cudaError_t cudaMemsetAsync(void *p, int v, size_t n, cudaStream_t s) { INIT(); CU(cuMemsetD8Async((CUdeviceptr)(uintptr_t)p, (unsigned char)v, n, s)); return cudaSuccess; }

/* ---- streams / events ------------------------------------------------------------------------------------------ */
EXPORT cudaError_t cudaStreamCreateWithFlags(cudaStream_t *s, unsigned fl) { INIT(); CU(cuStreamCreate(s, fl)); return cudaSuccess; }
EXPORT cudaError_t cudaStreamDestroy(cudaStream_t s) { CU(cuStreamDestroy_v2(s)); return cudaSuccess; }
EXPORT cudaError_t cudaStreamSynchronize(cudaStream_t s) { INIT(); CU(cuStreamSynchronize(s)); return cudaSuccess; }
EXPORT cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned fl) { INIT(); CU(cuStreamWaitEvent(s, e, fl)); return cudaSuccess; }
EXPORT cudaError_t cudaStreamIsCapturing(cudaStream_t s, int *status) { (void)s; *status = 0; return cudaSuccess; }  /* cudaStreamCaptureStatusNone */
EXPORT cudaError_t cudaStreamBeginCapture(cudaStream_t s, int mode) { (void)s; (void)mode; return ret(cudaErrorStreamCaptureUnsupported); }
EXPORT cudaError_t cudaStreamEndCapture(cudaStream_t s, void **g) { (void)s; (void)g; return ret(cudaErrorStreamCaptureUnsupported); }
EXPORT cudaError_t cudaGraphInstantiate(void **ge, void *g, unsigned long long fl) { (void)ge; (void)g; (void)fl; return ret(cudaErrorNotSupported); }
EXPORT cudaError_t cudaGraphLaunch(void *ge, cudaStream_t s) { (void)ge; (void)s; return ret(cudaErrorNotSupported); }
EXPORT cudaError_t cudaGraphExecUpdate(void *ge, void *g, void *info) { (void)ge; (void)g; (void)info; return ret(cudaErrorNotSupported); }
EXPORT cudaError_t cudaGraphDestroy(void *g) { (void)g; return ret(cudaErrorNotSupported); }
EXPORT cudaError_t cudaGraphExecDestroy(void *ge) { (void)ge; return ret(cudaErrorNotSupported); }
EXPORT cudaError_t cudaEventCreateWithFlags(cudaEvent_t *e, unsigned fl) { INIT(); CU(cuEventCreate(e, fl)); return cudaSuccess; }
EXPORT cudaError_t cudaEventDestroy(cudaEvent_t e) { CU(cuEventDestroy_v2(e)); return cudaSuccess; }
EXPORT cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) { INIT(); CU(cuEventRecord(e, s)); return cudaSuccess; }
EXPORT cudaError_t cudaEventSynchronize(cudaEvent_t e) { INIT(); CU(cuEventSynchronize(e)); return cudaSuccess; }

/* ---- device ---------------------------------------------------------------------------------------------------- */
EXPORT cudaError_t cudaGetDeviceCount(int *n) { cudaError_t e = init(); if (e) { *n = 0; return e; } *n = 1; return cudaSuccess; }
EXPORT cudaError_t cudaSetDevice(int d) { INIT(); return d == 0 ? cudaSuccess : ret(cudaErrorInvalidDevice); }
EXPORT cudaError_t cudaGetDevice(int *d) { INIT(); *d = 0; return cudaSuccess; }
EXPORT cudaError_t cudaSetDeviceFlags(unsigned fl) { (void)fl; return cudaSuccess; }
EXPORT cudaError_t cudaDeviceSynchronize(void) { INIT(); CU(cuCtxSynchronize()); return cudaSuccess; }
EXPORT cudaError_t cudaDeviceCanAccessPeer(int *can, int d, int p) { (void)d; (void)p; *can = 0; return cudaSuccess; }
EXPORT cudaError_t cudaDeviceEnablePeerAccess(int p, unsigned fl) { (void)p; (void)fl; return ret(cudaErrorPeerAccessUnsupported); }
EXPORT cudaError_t cudaDeviceGetPCIBusId(char *s, int len, int d) { if (d) return ret(cudaErrorInvalidDevice); snprintf(s, (size_t)len, "0000:00:02.0"); return cudaSuccess; }
EXPORT cudaError_t cudaDeviceGetAttribute(int *v, int attr, int d) { INIT(); if (d) return ret(cudaErrorInvalidDevice); CU(cuDeviceGetAttribute(v, attr, 0)); return cudaSuccess; }

static int attr_or(int a, int dflt) { int v; return cuDeviceGetAttribute(&v, a, 0) ? dflt : v; }
#define PUT(off, type, val) do { type v_ = (type)(val); memcpy(p + (off), &v_, sizeof v_); } while (0)
EXPORT cudaError_t cudaGetDeviceProperties_v2(void *prop, int d) {
  INIT();
  if (d) return ret(cudaErrorInvalidDevice);
  unsigned char *p = prop;
  memset(p, 0, 1032);                                                          /* sizeof(cudaDeviceProp), CUDA 12.8 */
  cuDeviceGetName((char *)p, 256, 0);                                           /* name @0 [256] */
  size_t tot = 0; cuDeviceTotalMem_v2(&tot, 0);
  PUT(288, size_t, tot);                                                        /* totalGlobalMem */
  PUT(296, size_t, attr_or(8, 0));                                              /* sharedMemPerBlock */
  PUT(304, int, 65536);                                                         /* regsPerBlock */
  PUT(308, int, 32);                                                            /* warpSize */
  PUT(312, size_t, (size_t)1 << 31);                                            /* memPitch */
  PUT(320, int, attr_or(1, 256));                                               /* maxThreadsPerBlock */
  PUT(324, int, attr_or(2, 256)); PUT(328, int, attr_or(3, 256)); PUT(332, int, 64);   /* maxThreadsDim */
  PUT(336, int, 2147483647); PUT(340, int, 65535); PUT(344, int, 65535);       /* maxGridSize */
  PUT(348, int, attr_or(13, 0));                                                /* clockRate (kHz) */
  PUT(352, size_t, attr_or(9, 65536));                                          /* totalConstMem */
  PUT(360, int, 7); PUT(364, int, 5);                                           /* major.minor = 7.5 (sm_75 PTX) */
  PUT(368, size_t, 512);                                                        /* textureAlignment */
  PUT(388, int, attr_or(16, 1));                                                /* multiProcessorCount */
  PUT(396, int, attr_or(18, 0));                                                /* integrated (attribute 18) */
  PUT(576, int, 1);                                                             /* concurrentKernels */
  PUT(624, int, attr_or(39, 1024));                                             /* maxThreadsPerMultiProcessor */
  PUT(640, size_t, attr_or(81, 0));                                             /* sharedMemPerMultiprocessor */
  PUT(648, int, 65536);                                                         /* regsPerMultiprocessor */
  PUT(696, size_t, attr_or(97, 0));                                             /* sharedMemPerBlockOptin */
  PUT(604, int, 1);                                                             /* unifiedAddressing (SVM) */
  return cudaSuccess;
}

/* ---- functions ------------------------------------------------------------------------------------------------- */
EXPORT cudaError_t cudaFuncGetAttributes(void *attr, const void *func) {
  INIT();
  CUfunction f;
  cudaError_t e = lookup(func, &f);
  if (e) return e;
  unsigned char *p = attr;
  memset(p, 0, 144);                                                           /* sizeof(cudaFuncAttributes) */
  PUT(24, int, attr_or(1, 256));                                                /* maxThreadsPerBlock */
  PUT(28, int, 32);                                                             /* numRegs (not reported by OpenCL) */
  PUT(44, int, attr_or(97, 0));                                                 /* maxDynamicSharedSizeBytes */
  return cudaSuccess;
}
EXPORT cudaError_t cudaFuncSetAttribute(const void *func, int attr, int value) {
  (void)func; INIT();
  if (attr == 8 && value > attr_or(97, 0)) return ret(cudaErrorInvalidValue);  /* MaxDynamicSharedMemorySize beyond __local */
  return cudaSuccess;
}
EXPORT cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int *n, const void *func, int bs, size_t dsm, unsigned fl) {
  (void)func; (void)fl; INIT();
  if (bs <= 0) return ret(cudaErrorInvalidValue);
  int byT = attr_or(39, 1024) / bs, smem = attr_or(81, 65536);
  int byS = dsm ? (int)((size_t)smem / dsm) : byT;
  *n = byT < byS ? byT : byS;
  if (*n < 1) *n = 1;
  return cudaSuccess;
}

/* ---- errors ---------------------------------------------------------------------------------------------------- */
EXPORT cudaError_t cudaGetLastError(void) { cudaError_t e = last_error; last_error = cudaSuccess; return e; }
EXPORT cudaError_t cudaPeekAtLastError(void) { return last_error; }
EXPORT const char *cudaGetErrorString(cudaError_t e) {
  switch (e) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInitializationError: return "initialization error";
    case cudaErrorInvalidDeviceFunction: return "invalid device function";
    case cudaErrorNoDevice: return "no CUDA-capable device is detected (Bare CUDA Arc: no Intel OpenCL device)";
    case cudaErrorInvalidDevice: return "invalid device ordinal";
    case cudaErrorNoKernelImageForDevice: return "no kernel image is available for execution on the device (no AOT SPIR-V for this module)";
    case cudaErrorPeerAccessUnsupported: return "peer access is not supported between these two devices";
    case cudaErrorNotReady: return "device not ready";
    case cudaErrorLaunchFailure: return "unspecified launch failure (device trap)";
    case cudaErrorNotSupported: return "operation not supported (Bare CUDA Arc)";
    case cudaErrorStreamCaptureUnsupported: return "operation not permitted when stream is capturing (capture not supported)";
    default: return "unknown error";
  }
}
