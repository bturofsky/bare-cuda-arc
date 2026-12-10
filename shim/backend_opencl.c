/*
 * backend_opencl.c — libcuda_arc's OpenCL backend (Bare CUDA Arc): the code that was inline in libcuda_arc.c, moved
 * behind the backend table with the same OpenCL calls in the same order. Device memory is coarse-grain SVM, so
 * CUdeviceptr values are real device addresses; one in-order profiling queue per CUDA stream (+ the null stream);
 * events are markers. This is the verification backend: Intel's CPU OpenCL runtime runs it on a machine without an
 * Intel GPU ($CUDA_ARC_DEVICE=cpu).
 */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bca_backend.h"

#ifdef _WIN32
#define OPENCL_LIB "OpenCL.dll"
#else
#define OPENCL_LIB "libOpenCL.so.1"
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

static int load_opencl(void) {
  static int done = 0, ok = 0;
  if (done) return ok;
  done = 1;
  void *h = bca_lib_open(OPENCL_LIB);
  if (!h) { fprintf(stderr, "libcuda_arc: cannot load %s\n", OPENCL_LIB); return 0; }
  ok = 1;
#define LOAD_FN(f) p_##f = (__typeof__(p_##f))bca_lib_sym(h, #f); if (!p_##f) { fprintf(stderr, "libcuda_arc: %s missing in %s\n", #f, OPENCL_LIB); ok = 0; }
  CL_FUNCS(LOAD_FN)
  return ok;
}

static struct { cl_platform_id plat; cl_device_id dev; cl_context ctx; cl_command_queue q; } O;

static int ocl_init(int want_cpu, int quiet) {
  (void)quiet;
  if (!load_opencl()) return CUDA_ERROR_NO_DEVICE;
  cl_device_type ty = want_cpu ? CL_DEVICE_TYPE_CPU : CL_DEVICE_TYPE_GPU;
  cl_uint np = 0;
  if (p_clGetPlatformIDs(0, NULL, &np) != CL_SUCCESS || np == 0) return CUDA_ERROR_NO_DEVICE;
  cl_platform_id plats[16];
  if (np > 16) np = 16;
  p_clGetPlatformIDs(np, plats, NULL);
  for (cl_uint i = 0; i < np && !O.dev; i++) {
    cl_device_id d; cl_uint nd = 0;
    if (p_clGetDeviceIDs(plats[i], ty, 1, &d, &nd) != CL_SUCCESS || nd == 0) continue;
    char vendor[256] = "";
    p_clGetDeviceInfo(d, CL_DEVICE_VENDOR, sizeof vendor, vendor, NULL);
    if (strstr(vendor, "Intel")) { O.plat = plats[i]; O.dev = d; }
  }
  if (!O.dev) return CUDA_ERROR_NO_DEVICE;
  cl_int err;
  O.ctx = p_clCreateContext(NULL, 1, &O.dev, NULL, NULL, &err);
  if (err != CL_SUCCESS) return CUDA_ERROR_UNKNOWN;
  cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
  O.q = p_clCreateCommandQueueWithProperties(O.ctx, O.dev, props, &err);
  if (err != CL_SUCCESS) return CUDA_ERROR_UNKNOWN;
  return CUDA_SUCCESS;
}

static void ocl_devinfo(bca_devinfo *d) {
  memset(d, 0, sizeof *d);
  cl_ulong m = 0, l = 0, c = 0; size_t wg = 0; cl_uint cu = 0, mhz = 0; cl_bool u = 0;
  p_clGetDeviceInfo(O.dev, CL_DEVICE_NAME, sizeof d->name, d->name, NULL);
  p_clGetDeviceInfo(O.dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof m, &m, NULL); d->global_mem = m;
  p_clGetDeviceInfo(O.dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof wg, &wg, NULL); d->max_wg = wg;
  p_clGetDeviceInfo(O.dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, NULL); d->cus = cu;
  p_clGetDeviceInfo(O.dev, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof d->wi, d->wi, NULL);
  p_clGetDeviceInfo(O.dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof l, &l, NULL); d->local_mem = l;
  p_clGetDeviceInfo(O.dev, CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE, sizeof c, &c, NULL); d->const_buf = c;
  p_clGetDeviceInfo(O.dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof mhz, &mhz, NULL); d->clock_mhz = mhz;
  p_clGetDeviceInfo(O.dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof u, &u, NULL); d->unified = u ? 1 : 0;
}

static void *ocl_null_queue(void) { return O.q; }
static void *ocl_mem_alloc(size_t n) { return p_clSVMAlloc(O.ctx, CL_MEM_READ_WRITE, n, 0); }
static void ocl_mem_free(void *p) { p_clSVMFree(O.ctx, p); }
static int ocl_copy(void *q, int blocking, void *dst, const void *src, size_t n) {
  return p_clEnqueueSVMMemcpy((cl_command_queue)q, blocking ? CL_TRUE : CL_FALSE, dst, src, n, 0, NULL, NULL);
}
static int ocl_fill(void *q, void *dst, const void *pattern, size_t psize, size_t n) {
  return p_clEnqueueSVMMemFill((cl_command_queue)q, dst, pattern, psize, n, 0, NULL, NULL);
}
static void *ocl_queue_create(int *err) {
  cl_int e;
  cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
  cl_command_queue q = p_clCreateCommandQueueWithProperties(O.ctx, O.dev, props, &e);
  *err = e;
  return q;
}
static void ocl_queue_destroy(void *q) { p_clReleaseCommandQueue((cl_command_queue)q); }
static int ocl_finish(void *q) { return p_clFinish((cl_command_queue)q); }

static int ocl_module_load(const void *spv, size_t spv_n, const void *native, size_t native_n, const char *label,
                           void **mod, int *loaded_native) {
  (void)native; (void)native_n; (void)label;
  *loaded_native = 0;
  cl_int err;
  cl_program p = p_clCreateProgramWithIL(O.ctx, spv, spv_n, &err);
  if (err != CL_SUCCESS) return CUDA_ERROR_INVALID_IMAGE;
  if (p_clBuildProgram(p, 1, &O.dev, "", NULL, NULL) != CL_SUCCESS) {
    char log[4096] = "";
    p_clGetProgramBuildInfo(p, O.dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
    fprintf(stderr, "libcuda_arc: build failed: %.400s\n", log);
    p_clReleaseProgram(p);
    return CUDA_ERROR_INVALID_IMAGE;
  }
  *mod = p;
  return CUDA_SUCCESS;
}
static void ocl_module_unload(void *mod) { p_clReleaseProgram((cl_program)mod); }
static void *ocl_kernel_create(void *mod, const char *name) {
  cl_int err;
  cl_kernel k = p_clCreateKernel((cl_program)mod, name, &err);
  return err == CL_SUCCESS ? k : NULL;
}
static int ocl_arg_ptr(void *k, unsigned i, void *v) { return p_clSetKernelArgSVMPointer((cl_kernel)k, i, v); }
static int ocl_arg(void *k, unsigned i, size_t size, const void *v) { return p_clSetKernelArg((cl_kernel)k, i, size, v); }
static int ocl_launch(void *q, void *k, unsigned dims, const unsigned grid[3], const unsigned block[3]) {
  size_t gsz[3], lsz[3];
  for (unsigned d = 0; d < 3; d++) { gsz[d] = (size_t)grid[d] * block[d]; lsz[d] = block[d]; }
  return p_clEnqueueNDRangeKernel((cl_command_queue)q, (cl_kernel)k, dims, NULL, gsz, lsz, 0, NULL, NULL);
}
static int ocl_event_record(void *q, void **ev) {
  cl_event e = NULL;
  int rc = p_clEnqueueMarkerWithWaitList((cl_command_queue)q, 0, NULL, &e);
  *ev = rc == CL_SUCCESS ? e : NULL;
  return rc;
}
static void ocl_event_release(void *ev) { p_clReleaseEvent((cl_event)ev); }
static int ocl_event_wait(void *ev) { cl_event e = ev; return p_clWaitForEvents(1, &e); }
static int ocl_queue_wait_event(void *q, void *ev) { cl_event e = ev; return p_clEnqueueBarrierWithWaitList((cl_command_queue)q, 1, &e, NULL); }
static int ocl_event_elapsed(void *a, void *b, float *ms) {
  cl_ulong ta = 0, tb = 0;
  if (p_clGetEventProfilingInfo((cl_event)a, CL_PROFILING_COMMAND_END, sizeof ta, &ta, NULL) != CL_SUCCESS ||
      p_clGetEventProfilingInfo((cl_event)b, CL_PROFILING_COMMAND_END, sizeof tb, &tb, NULL) != CL_SUCCESS)
    return 1;
  *ms = (float)((double)(tb - ta) / 1e6);
  return 0;
}
static void *ocl_cl_context(void) { return O.ctx; }
static void *ocl_cl_device(void) { return O.dev; }

const bca_backend bca_backend_opencl = {
  .name = "opencl", .wants_native = 0,
  .init = ocl_init, .devinfo = ocl_devinfo, .null_queue = ocl_null_queue,
  .mem_alloc = ocl_mem_alloc, .mem_free = ocl_mem_free, .abort_alloc = ocl_mem_alloc, .abort_free = ocl_mem_free,
  .host_alloc = NULL, .host_free = NULL,                       /* cudaMallocHost stays page-aligned host memory */
  .copy = ocl_copy, .fill = ocl_fill,
  .queue_create = ocl_queue_create, .queue_destroy = ocl_queue_destroy, .finish = ocl_finish,
  .module_load = ocl_module_load, .module_unload = ocl_module_unload, .kernel_create = ocl_kernel_create,
  .arg_ptr = ocl_arg_ptr, .arg = ocl_arg, .launch = ocl_launch,
  .event_record = ocl_event_record, .event_release = ocl_event_release, .event_wait = ocl_event_wait,
  .queue_wait_event = ocl_queue_wait_event, .event_elapsed = ocl_event_elapsed,
  .cl_context = ocl_cl_context, .cl_device = ocl_cl_device,
};
