/*
 * bca_backend.h — the device backend table under libcuda_arc (Bare CUDA Arc).
 *
 * libcuda_arc.c holds the CUDA logic (registry, ABI parsing, launch rules, abort buffers, error codes); everything that
 * touches a vendor API goes through one of these tables:
 *   - backend_opencl.c: Intel OpenCL (coarse-grain SVM). The verification backend (Intel's CPU runtime on bb23).
 *   - backend_l0.c:     Level Zero (USM device memory, one in-order immediate command list per stream).
 * Opaque handles: a "queue" is a cl_command_queue / ze_command_list_handle_t, a "module" a cl_program / l0 module record,
 * a "kernel" a cl_kernel / ze_kernel_handle_t, an "event" a cl_event / l0 event record. Integer returns are the backend's
 * own status code (0 = success) unless the comment says CUresult.
 */
#ifndef BCA_BACKEND_H
#define BCA_BACKEND_H
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
static inline void *bca_lib_open(const char *n) { return (void *)LoadLibraryA(n); }
static inline void *bca_lib_sym(void *h, const char *n) { return (void *)GetProcAddress((HMODULE)h, n); }
#else
#include <dlfcn.h>
static inline void *bca_lib_open(const char *n) { return dlopen(n, RTLD_NOW | RTLD_LOCAL); }
static inline void *bca_lib_sym(void *h, const char *n) { return dlsym(h, n); }
#endif

enum {
  CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_OUT_OF_MEMORY = 2, CUDA_ERROR_NOT_INITIALIZED = 3,
  CUDA_ERROR_NO_DEVICE = 100, CUDA_ERROR_INVALID_DEVICE = 101, CUDA_ERROR_INVALID_IMAGE = 200,
  CUDA_ERROR_INVALID_CONTEXT = 201, CUDA_ERROR_NOT_FOUND = 500, CUDA_ERROR_NOT_READY = 600,
  CUDA_ERROR_LAUNCH_FAILED = 719, CUDA_ERROR_NOT_SUPPORTED = 801, CUDA_ERROR_UNKNOWN = 999
};

/* device facts the CUDA attribute policy is computed from (libcuda_arc.c decides what CUDA sees) */
typedef struct {
  char name[256];
  uint64_t global_mem;     /* bytes */
  size_t max_wg;           /* max work-items per group */
  uint32_t cus;            /* compute units (EUs on Intel GPUs, as OpenCL reports them) */
  size_t wi[3];            /* max group size per dimension */
  uint64_t local_mem;      /* shared local memory per group, bytes */
  uint64_t const_buf;      /* max constant buffer, bytes */
  uint32_t clock_mhz;
  int unified;             /* integrated / host-unified memory */
} bca_devinfo;

typedef struct bca_backend {
  const char *name;                                            /* "opencl" | "level-zero" */
  int wants_native;                                            /* loads registry `@native=FILE` binaries */
  int (*init)(int want_cpu, int quiet);                        /* CUresult; quiet = probing for the default choice */
  void (*devinfo)(bca_devinfo *);
  void *(*null_queue)(void);
  /* memory */
  void *(*mem_alloc)(size_t);                                  /* device memory: a real device address */
  void (*mem_free)(void *);
  void *(*abort_alloc)(size_t);                                /* trap/printf buffer (host-readable at sync) */
  void (*abort_free)(void *);
  void *(*host_alloc)(size_t);                                 /* pinned host memory; NULL member = not offered */
  void (*host_free)(void *);
  int (*copy)(void *q, int blocking, void *dst, const void *src, size_t n);
  int (*fill)(void *q, void *dst, const void *pattern, size_t psize, size_t n);   /* pattern may be a stack value */
  /* queues */
  void *(*queue_create)(int *err);
  void (*queue_destroy)(void *q);
  int (*finish)(void *q);
  /* modules / kernels */
  int (*module_load)(const void *spv, size_t spv_n, const void *native, size_t native_n, const char *label,
                     void **mod, int *loaded_native);          /* CUresult */
  void (*module_unload)(void *mod);
  void *(*kernel_create)(void *mod, const char *name);         /* NULL = not found */
  int (*arg_ptr)(void *k, unsigned i, void *v);                /* 64-bit pointer-or-integer parameter */
  int (*arg)(void *k, unsigned i, size_t size, const void *v); /* raw bytes; v == NULL: local memory of `size` */
  int (*launch)(void *q, void *k, unsigned dims, const unsigned grid[3], const unsigned block[3]);
  /* events */
  int (*event_record)(void *q, void **ev);
  void (*event_release)(void *ev);
  int (*event_wait)(void *ev);
  int (*queue_wait_event)(void *q, void *ev);
  int (*event_elapsed)(void *a, void *b, float *ms);           /* 0 = ok; else not ready / no timing */
  /* OpenCL-only handles for the legacy bca_cl_* hooks (NULL on other backends) */
  void *(*cl_context)(void);
  void *(*cl_device)(void);
} bca_backend;

extern const bca_backend bca_backend_opencl;
extern const bca_backend bca_backend_l0;

#endif
