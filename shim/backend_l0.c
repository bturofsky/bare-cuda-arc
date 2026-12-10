/*
 * backend_l0.c — libcuda_arc's Level Zero backend (Bare CUDA Arc).
 *
 * ze_loader.dll / libze_loader.so.1 is loaded at run time and every ze* entry point is resolved by name (the same
 * approach as host/suite1_l0_win.c): no link-time dependency, header = Intel's MIT host/ze_api.h.
 * Mapping (docs/LEVEL_ZERO_PLAN_20261210.md step 2):
 *   - device memory zeMemAllocDevice (USM: real device addresses, pointer arithmetic valid); pinned host memory
 *     zeMemAllocHost (cudaMallocHost through bca_host_alloc); the trap/printf buffer zeMemAllocShared.
 *   - one in-order IMMEDIATE command list per CUDA stream (+ one for the null stream); copies / fills appended to it,
 *     blocking ones host-synchronize the list.
 *   - modules: ZE_MODULE_FORMAT_NATIVE from the registry's @native binary first, else ZE_MODULE_FORMAT_IL_SPIRV;
 *     a module that ends up on SPIR-V prints one stderr line saying why (never silent).
 *   - kernels: zeKernelSetIndirectAccess(DEVICE|HOST|SHARED) on every kernel (pointer arrays: cuBLAS batches, ggml);
 *     every argument by value through zeKernelSetArgumentValue (local memory = size + NULL value).
 *   - events: host-visible event pools; record = append a global-timestamp write that signals the event (the timestamp
 *     gives cuEventElapsedTime); stream-wait-event = append wait; synchronize = zeEventHostSynchronize.
 */
#define ZE_APIEXPORT                                   /* prototypes only: nothing here is exported or imported */
#include "../host/ze_api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bca_backend.h"

#ifdef _WIN32
#define ZE_LIB "ze_loader.dll"
#else
#define ZE_LIB "libze_loader.so.1"
#endif

#define ZE_FUNCS(X) X(zeInit) X(zeDriverGet) X(zeDeviceGet) X(zeDeviceGetProperties) X(zeDeviceGetComputeProperties) \
  X(zeDeviceGetMemoryProperties) X(zeDeviceGetCommandQueueGroupProperties) X(zeContextCreate) \
  X(zeCommandListCreateImmediate) X(zeCommandListDestroy) X(zeCommandListHostSynchronize) \
  X(zeCommandListAppendMemoryCopy) X(zeCommandListAppendMemoryFill) X(zeCommandListAppendLaunchKernel) \
  X(zeCommandListAppendWaitOnEvents) X(zeCommandListAppendWriteGlobalTimestamp) X(zeMemAllocDevice) X(zeMemAllocHost) \
  X(zeMemAllocShared) X(zeMemFree) X(zeModuleCreate) X(zeModuleDestroy) X(zeModuleBuildLogGetString) \
  X(zeModuleBuildLogDestroy) X(zeKernelCreate) X(zeKernelSetIndirectAccess) X(zeKernelSetArgumentValue) \
  X(zeKernelSetGroupSize) X(zeEventPoolCreate) X(zeEventCreate) X(zeEventDestroy) X(zeEventHostSynchronize) \
  X(zeEventQueryStatus)
#define DECL_FN(f) static __typeof__(&f) p_##f;
ZE_FUNCS(DECL_FN)

static int load_l0(int quiet) {
  static int done = 0, ok = 0;
  if (done) return ok;
  void *h = bca_lib_open(ZE_LIB);
  if (!h) { if (!quiet) fprintf(stderr, "libcuda_arc: Level Zero backend: cannot load %s\n", ZE_LIB); return 0; }
  done = 1; ok = 1;
#define LOAD_FN(f) p_##f = (__typeof__(p_##f))bca_lib_sym(h, #f); if (!p_##f) { fprintf(stderr, "libcuda_arc: %s missing in %s\n", #f, ZE_LIB); ok = 0; }
  ZE_FUNCS(LOAD_FN)
  return ok;
}

#define EV_PER_POOL 256
typedef struct { ze_event_pool_handle_t pool; uint64_t *ts; } l0pool;           /* ts: one host-USM slot per event */
typedef struct { ze_event_handle_t h; int pool, slot; } l0event;
static struct {
  ze_driver_handle_t drv; ze_device_handle_t dev; ze_context_handle_t ctx; uint32_t ordinal;
  ze_device_properties_t props; ze_device_compute_properties_t cprops; uint64_t mem_total;
  ze_command_list_handle_t null_list;
  ze_command_list_handle_t *lists; int nlists, clists;                         /* every live list (null + streams) */
  l0pool *pools; int npools;
  int *free_slots; int nfree, cfree;                                            /* pool * EV_PER_POOL + slot */
  l0event **retired; int nretired, cretired;                                    /* released, maybe still referenced */
} Z;

static void grow(void **p, int *cap, int need, size_t elem) {
  if (need <= *cap) return;
  int c = *cap ? *cap : 16;
  while (c < need) c *= 2;
  void *n = realloc(*p, (size_t)c * elem);
  if (!n) abort();
  *p = n; *cap = c;
}

static ze_command_list_handle_t list_create(ze_result_t *rc) {
  ze_command_queue_desc_t qd; memset(&qd, 0, sizeof qd);
  qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  qd.ordinal = Z.ordinal;
  qd.index = 0;
  qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  ze_command_list_handle_t l = NULL;
  *rc = p_zeCommandListCreateImmediate(Z.ctx, Z.dev, &qd, &l);
  if (*rc != ZE_RESULT_SUCCESS) return NULL;
  grow((void **)&Z.lists, &Z.clists, Z.nlists + 1, sizeof *Z.lists);
  Z.lists[Z.nlists++] = l;
  return l;
}
static int sync_list(ze_command_list_handle_t l) { return (int)p_zeCommandListHostSynchronize(l, UINT64_MAX); }
static void sync_all(void) { for (int i = 0; i < Z.nlists; i++) sync_list(Z.lists[i]); }

static int l0_init(int want_cpu, int quiet) {
  if (want_cpu) return CUDA_ERROR_NO_DEVICE;                                    /* Level Zero has no CPU device */
  if (!load_l0(quiet)) return CUDA_ERROR_NO_DEVICE;
  ze_result_t rc = p_zeInit(ZE_INIT_FLAG_GPU_ONLY);
  if (rc != ZE_RESULT_SUCCESS) {
    if (!quiet) fprintf(stderr, "libcuda_arc: Level Zero backend: zeInit failed (0x%x): no Level Zero GPU driver\n", (unsigned)rc);
    return CUDA_ERROR_NO_DEVICE;
  }
  uint32_t nd = 0;
  if (p_zeDriverGet(&nd, NULL) != ZE_RESULT_SUCCESS || nd == 0) {
    if (!quiet) fprintf(stderr, "libcuda_arc: Level Zero backend: no Level Zero driver\n");
    return CUDA_ERROR_NO_DEVICE;
  }
  ze_driver_handle_t drvs[16];
  if (nd > 16) nd = 16;
  p_zeDriverGet(&nd, drvs);
  for (uint32_t i = 0; i < nd && !Z.dev; i++) {                                 /* first Intel GPU, as the OpenCL backend */
    uint32_t nv = 0;
    if (p_zeDeviceGet(drvs[i], &nv, NULL) != ZE_RESULT_SUCCESS || nv == 0) continue;
    ze_device_handle_t devs[16];
    if (nv > 16) nv = 16;
    p_zeDeviceGet(drvs[i], &nv, devs);
    for (uint32_t j = 0; j < nv && !Z.dev; j++) {
      ze_device_properties_t p; memset(&p, 0, sizeof p);
      p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
      if (p_zeDeviceGetProperties(devs[j], &p) != ZE_RESULT_SUCCESS) continue;
      if (p.type == ZE_DEVICE_TYPE_GPU && p.vendorId == 0x8086) { Z.drv = drvs[i]; Z.dev = devs[j]; Z.props = p; }
    }
  }
  if (!Z.dev) {
    if (!quiet) fprintf(stderr, "libcuda_arc: Level Zero backend: no Intel Level Zero GPU device\n");
    return CUDA_ERROR_NO_DEVICE;
  }
  memset(&Z.cprops, 0, sizeof Z.cprops);
  Z.cprops.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
  p_zeDeviceGetComputeProperties(Z.dev, &Z.cprops);
  uint32_t nm = 0;
  if (p_zeDeviceGetMemoryProperties(Z.dev, &nm, NULL) == ZE_RESULT_SUCCESS && nm) {
    ze_device_memory_properties_t mp[8];
    if (nm > 8) nm = 8;
    for (uint32_t i = 0; i < nm; i++) { memset(&mp[i], 0, sizeof mp[i]); mp[i].stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES; }
    if (p_zeDeviceGetMemoryProperties(Z.dev, &nm, mp) == ZE_RESULT_SUCCESS)
      for (uint32_t i = 0; i < nm; i++) Z.mem_total += mp[i].totalSize;
  }
  uint32_t ng = 0;                                                              /* the compute command-queue group */
  Z.ordinal = 0;
  if (p_zeDeviceGetCommandQueueGroupProperties(Z.dev, &ng, NULL) == ZE_RESULT_SUCCESS && ng) {
    ze_command_queue_group_properties_t gp[16];
    if (ng > 16) ng = 16;
    for (uint32_t i = 0; i < ng; i++) { memset(&gp[i], 0, sizeof gp[i]); gp[i].stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES; }
    if (p_zeDeviceGetCommandQueueGroupProperties(Z.dev, &ng, gp) == ZE_RESULT_SUCCESS)
      for (uint32_t i = 0; i < ng; i++) if (gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) { Z.ordinal = i; break; }
  }
  ze_context_desc_t cd; memset(&cd, 0, sizeof cd);
  cd.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
  if ((rc = p_zeContextCreate(Z.drv, &cd, &Z.ctx)) != ZE_RESULT_SUCCESS) {
    if (!quiet) fprintf(stderr, "libcuda_arc: Level Zero backend: zeContextCreate failed (0x%x)\n", (unsigned)rc);
    Z.dev = NULL; return CUDA_ERROR_UNKNOWN;
  }
  if (!(Z.null_list = list_create(&rc))) {
    if (!quiet) fprintf(stderr, "libcuda_arc: Level Zero backend: zeCommandListCreateImmediate failed (0x%x)\n", (unsigned)rc);
    Z.dev = NULL; return CUDA_ERROR_UNKNOWN;
  }
  return CUDA_SUCCESS;
}

static void l0_devinfo(bca_devinfo *d) {
  memset(d, 0, sizeof *d);
  snprintf(d->name, sizeof d->name, "%s", Z.props.name);
  d->global_mem = Z.mem_total;
  d->max_wg = Z.cprops.maxTotalGroupSize;
  d->cus = Z.props.numSlices * Z.props.numSubslicesPerSlice * Z.props.numEUsPerSubslice;  /* EUs, as Intel OpenCL counts */
  d->wi[0] = Z.cprops.maxGroupSizeX; d->wi[1] = Z.cprops.maxGroupSizeY; d->wi[2] = Z.cprops.maxGroupSizeZ;
  d->local_mem = Z.cprops.maxSharedLocalMemory;
  d->const_buf = 65536;                                 /* Level Zero has no constant-buffer limit query: CUDA's 64 KiB */
  d->clock_mhz = Z.props.coreClockRate;
  d->unified = (Z.props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) ? 1 : 0;
}

static void *l0_null_queue(void) { return Z.null_list; }
static void *l0_mem_alloc(size_t n) {
  ze_device_mem_alloc_desc_t dd; memset(&dd, 0, sizeof dd);
  dd.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  void *p = NULL;
  return p_zeMemAllocDevice(Z.ctx, &dd, n, 256, Z.dev, &p) == ZE_RESULT_SUCCESS ? p : NULL;
}
static void l0_mem_free(void *p) { p_zeMemFree(Z.ctx, p); }
static void *l0_shared_alloc(size_t n) {
  ze_device_mem_alloc_desc_t dd; memset(&dd, 0, sizeof dd);
  dd.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  ze_host_mem_alloc_desc_t hd; memset(&hd, 0, sizeof hd);
  hd.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
  void *p = NULL;
  return p_zeMemAllocShared(Z.ctx, &dd, &hd, n, 64, Z.dev, &p) == ZE_RESULT_SUCCESS ? p : NULL;
}
static void *l0_host_alloc(size_t n) {
  ze_host_mem_alloc_desc_t hd; memset(&hd, 0, sizeof hd);
  hd.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
  void *p = NULL;
  return p_zeMemAllocHost(Z.ctx, &hd, n, 4096, &p) == ZE_RESULT_SUCCESS ? p : NULL;
}
static int l0_copy(void *q, int blocking, void *dst, const void *src, size_t n) {
  ze_command_list_handle_t l = q;
  int rc = (int)p_zeCommandListAppendMemoryCopy(l, dst, src, n, NULL, 0, NULL);
  if (rc == 0 && blocking) rc = sync_list(l);
  return rc;
}
/* the pattern may live on the caller's stack and the spec does not say the driver copies it at append time
   (ze_api.h zeCommandListAppendMemoryFill), so a fill completes before returning */
static int l0_fill(void *q, void *dst, const void *pattern, size_t psize, size_t n) {
  ze_command_list_handle_t l = q;
  int rc = (int)p_zeCommandListAppendMemoryFill(l, dst, pattern, psize, n, NULL, 0, NULL);
  return rc == 0 ? sync_list(l) : rc;
}
static void *l0_queue_create(int *err) {
  ze_result_t rc;
  ze_command_list_handle_t l = list_create(&rc);
  *err = (int)rc;
  return l;
}
static void l0_queue_destroy(void *q) {
  for (int i = 0; i < Z.nlists; i++) if (Z.lists[i] == q) { Z.lists[i] = Z.lists[--Z.nlists]; break; }
  p_zeCommandListDestroy((ze_command_list_handle_t)q);
}
static int l0_finish(void *q) { return sync_list((ze_command_list_handle_t)q); }

static int module_try(ze_module_format_t fmt, const void *img, size_t n, ze_module_handle_t *m, char *log, size_t cap) {
  ze_module_desc_t md; memset(&md, 0, sizeof md);
  md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
  md.format = fmt;
  md.inputSize = n;
  md.pInputModule = img;
  md.pBuildFlags = "";
  ze_module_build_log_handle_t bl = NULL;
  ze_result_t rc = p_zeModuleCreate(Z.ctx, Z.dev, &md, m, &bl);
  log[0] = 0;
  if (bl) {
    if (rc != ZE_RESULT_SUCCESS) { size_t got = cap; if (p_zeModuleBuildLogGetString(bl, &got, log) != ZE_RESULT_SUCCESS) log[0] = 0; log[cap - 1] = 0; }
    p_zeModuleBuildLogDestroy(bl);
  }
  return (int)rc;
}
static int l0_module_load(const void *spv, size_t spv_n, const void *native, size_t native_n, const char *label,
                          void **mod, int *loaded_native) {
  ze_module_handle_t m = NULL;
  char log[4096];
  *loaded_native = 0;
  if (native && native_n) {
    int rc = module_try(ZE_MODULE_FORMAT_NATIVE, native, native_n, &m, log, sizeof log);
    if (rc == 0) { *loaded_native = 1; *mod = m; return CUDA_SUCCESS; }
    fprintf(stderr, "libcuda_arc: module %s: native binary rejected by the driver (0x%x), loading the SPIR-V\n", label, (unsigned)rc);
    m = NULL;
  } else fprintf(stderr, "libcuda_arc: module %s: no native binary, loading the SPIR-V\n", label);
  int rc = module_try(ZE_MODULE_FORMAT_IL_SPIRV, spv, spv_n, &m, log, sizeof log);
  if (rc != 0) {
    fprintf(stderr, "libcuda_arc: build failed (0x%x): %.400s\n", (unsigned)rc, log);
    return CUDA_ERROR_INVALID_IMAGE;
  }
  *mod = m;
  return CUDA_SUCCESS;
}
static void l0_module_unload(void *mod) { p_zeModuleDestroy((ze_module_handle_t)mod); }
static void *l0_kernel_create(void *mod, const char *name) {
  ze_kernel_desc_t kd; memset(&kd, 0, sizeof kd);
  kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
  kd.pKernelName = name;
  ze_kernel_handle_t k = NULL;
  if (p_zeKernelCreate((ze_module_handle_t)mod, &kd, &k) != ZE_RESULT_SUCCESS) return NULL;
  ze_result_t rc = p_zeKernelSetIndirectAccess(k, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
                                                      ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED);
  if (rc != ZE_RESULT_SUCCESS) {
    fprintf(stderr, "libcuda_arc: kernel %s: zeKernelSetIndirectAccess failed (0x%x)\n", name, (unsigned)rc);
    return NULL;                                        /* the kernel handle stays with its module */
  }
  return k;
}
static int l0_arg_ptr(void *k, unsigned i, void *v) { return (int)p_zeKernelSetArgumentValue((ze_kernel_handle_t)k, i, 8, &v); }
static int l0_arg(void *k, unsigned i, size_t size, const void *v) { return (int)p_zeKernelSetArgumentValue((ze_kernel_handle_t)k, i, size, v); }
static int l0_launch(void *q, void *k, unsigned dims, const unsigned grid[3], const unsigned block[3]) {
  (void)dims;                                           /* unused dimensions are 1 */
  int rc = (int)p_zeKernelSetGroupSize((ze_kernel_handle_t)k, block[0], block[1], block[2]);
  if (rc != 0) return rc;
  ze_group_count_t gc = {grid[0], grid[1], grid[2]};
  return (int)p_zeCommandListAppendLaunchKernel((ze_command_list_handle_t)q, (ze_kernel_handle_t)k, &gc, NULL, 0, NULL);
}

/* ---- events: slots in host-visible pools; a released event is recycled only after every list has drained ---- */
static void recycle_retired(void) {
  sync_all();
  for (int i = 0; i < Z.nretired; i++) {
    l0event *e = Z.retired[i];
    p_zeEventDestroy(e->h);
    grow((void **)&Z.free_slots, &Z.cfree, Z.nfree + 1, sizeof *Z.free_slots);
    Z.free_slots[Z.nfree++] = e->pool * EV_PER_POOL + e->slot;
    free(e);
  }
  Z.nretired = 0;
}
static int new_pool(void) {
  ze_event_pool_desc_t pd; memset(&pd, 0, sizeof pd);
  pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
  pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
  pd.count = EV_PER_POOL;
  ze_event_pool_handle_t pool = NULL;
  int rc = (int)p_zeEventPoolCreate(Z.ctx, &pd, 1, &Z.dev, &pool);
  if (rc != 0) return rc;
  ze_host_mem_alloc_desc_t hd; memset(&hd, 0, sizeof hd);
  hd.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
  void *ts = NULL;
  if ((rc = (int)p_zeMemAllocHost(Z.ctx, &hd, EV_PER_POOL * sizeof(uint64_t), 64, &ts)) != 0) return rc;
  Z.pools = realloc(Z.pools, sizeof *Z.pools * (size_t)(Z.npools + 1));
  if (!Z.pools) abort();
  Z.pools[Z.npools].pool = pool; Z.pools[Z.npools].ts = ts;
  grow((void **)&Z.free_slots, &Z.cfree, Z.nfree + EV_PER_POOL, sizeof *Z.free_slots);
  for (int s = EV_PER_POOL - 1; s >= 0; s--) Z.free_slots[Z.nfree++] = Z.npools * EV_PER_POOL + s;
  Z.npools++;
  return 0;
}
static int l0_event_record(void *q, void **ev) {
  *ev = NULL;
  int rc;
  if (!Z.nfree && Z.nretired) recycle_retired();
  if (!Z.nfree && (rc = new_pool()) != 0) return rc;
  int id = Z.free_slots[--Z.nfree];
  l0event *e = calloc(1, sizeof *e);
  if (!e) abort();
  e->pool = id / EV_PER_POOL; e->slot = id % EV_PER_POOL;
  ze_event_desc_t ed; memset(&ed, 0, sizeof ed);
  ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
  ed.index = (uint32_t)e->slot;
  ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
  ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
  if ((rc = (int)p_zeEventCreate(Z.pools[e->pool].pool, &ed, &e->h)) != 0) { Z.free_slots[Z.nfree++] = id; free(e); return rc; }
  rc = (int)p_zeCommandListAppendWriteGlobalTimestamp((ze_command_list_handle_t)q, &Z.pools[e->pool].ts[e->slot], e->h, 0, NULL);
  if (rc != 0) { p_zeEventDestroy(e->h); Z.free_slots[Z.nfree++] = id; free(e); return rc; }
  *ev = e;
  return 0;
}
static void l0_event_release(void *ev) {
  grow((void **)&Z.retired, &Z.cretired, Z.nretired + 1, sizeof *Z.retired);
  Z.retired[Z.nretired++] = ev;
  if (Z.nretired >= EV_PER_POOL) recycle_retired();
}
static int l0_event_wait(void *ev) { return (int)p_zeEventHostSynchronize(((l0event *)ev)->h, UINT64_MAX); }
static int l0_queue_wait_event(void *q, void *ev) {
  ze_event_handle_t h = ((l0event *)ev)->h;
  return (int)p_zeCommandListAppendWaitOnEvents((ze_command_list_handle_t)q, 1, &h);
}
static int l0_event_elapsed(void *a, void *b, float *ms) {
  l0event *ea = a, *eb = b;
  if (p_zeEventQueryStatus(ea->h) != ZE_RESULT_SUCCESS || p_zeEventQueryStatus(eb->h) != ZE_RESULT_SUCCESS) return 1;
  uint64_t ta = Z.pools[ea->pool].ts[ea->slot], tb = Z.pools[eb->pool].ts[eb->slot];
  uint32_t bits = Z.props.timestampValidBits;
  uint64_t mask = bits && bits < 64 ? (((uint64_t)1 << bits) - 1) : ~(uint64_t)0;
  /* ze_device_properties_t.timerResolution: nanoseconds per tick (stype ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES) */
  double ns = (double)((tb - ta) & mask) * (double)Z.props.timerResolution;
  *ms = (float)(ns / 1e6);
  return 0;
}

const bca_backend bca_backend_l0 = {
  .name = "level-zero", .wants_native = 1,
  .init = l0_init, .devinfo = l0_devinfo, .null_queue = l0_null_queue,
  .mem_alloc = l0_mem_alloc, .mem_free = l0_mem_free, .abort_alloc = l0_shared_alloc, .abort_free = l0_mem_free,
  .host_alloc = l0_host_alloc, .host_free = l0_mem_free,
  .copy = l0_copy, .fill = l0_fill,
  .queue_create = l0_queue_create, .queue_destroy = l0_queue_destroy, .finish = l0_finish,
  .module_load = l0_module_load, .module_unload = l0_module_unload, .kernel_create = l0_kernel_create,
  .arg_ptr = l0_arg_ptr, .arg = l0_arg, .launch = l0_launch,
  .event_record = l0_event_record, .event_release = l0_event_release, .event_wait = l0_event_wait,
  .queue_wait_event = l0_queue_wait_event, .event_elapsed = l0_event_elapsed,
  .cl_context = NULL, .cl_device = NULL,
};
