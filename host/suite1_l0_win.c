/*
 * suite1_l0_win.c — Bare CUDA Arc phase 2, suite 1 on Windows via Level Zero
 * (the vendor-official low-level interface; NEO's OpenCL ICD path does not
 * resolve imported SPIR-V builtin variables for clCreateProgramWithIL
 * programs on driver 32.0.101.7085, but the L0 path compiles the same
 * SPIR-V through IGC with TS1 imported builtin FUNCTIONS).
 *
 * Built on the Linux AOT lane with x86_64-w64-mingw32-gcc; resolves the
 * ze* entry points with LoadLibraryA("ze_loader.dll") — the loader ships
 * with the Intel graphics driver. No SDK is needed on the laptop; the only
 * fetched artifact is the Khronos/oneAPI ze_api.h header (MIT, oneAPI
 * Level Zero spec), recorded here.
 *
 * Same milestone contract as suite1_win.c (MODEL_ADAPTATION-18 B4/B5).
 */
#define __USE_MINGW_ANSI_STDIO 1
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "ze_api.h"

static void die(const char *msg, ze_result_t err) {
  fprintf(stderr, "FATAL: %s (err=0x%x)\n", msg, err);
  exit(2);
}

/* the header does not define per-function typedefs; declare manually */
typedef ze_result_t (ZE_APICALL *pfn_zeInit_t)(ze_init_flags_t);
typedef ze_result_t (ZE_APICALL *pfn_zeDriverGet_t)(uint32_t *, ze_driver_handle_t *);
typedef ze_result_t (ZE_APICALL *pfn_zeDeviceGet_t)(ze_driver_handle_t, uint32_t *, ze_device_handle_t *);
typedef ze_result_t (ZE_APICALL *pfn_zeDeviceGetProperties_t)(ze_device_handle_t, ze_device_properties_t *);
typedef ze_result_t (ZE_APICALL *pfn_zeContextCreate_t)(ze_driver_handle_t, const ze_context_desc_t *, ze_context_handle_t *);
typedef ze_result_t (ZE_APICALL *pfn_zeCommandListCreateImmediate_t)(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t *, ze_command_list_handle_t *);
typedef ze_result_t (ZE_APICALL *pfn_zeMemAllocDevice_t)(ze_context_handle_t, const ze_device_mem_alloc_desc_t *, size_t, size_t, ze_device_handle_t, void **);
typedef ze_result_t (ZE_APICALL *pfn_zeModuleCreate_t)(ze_context_handle_t, ze_device_handle_t, const ze_module_desc_t *, ze_module_handle_t *, ze_module_build_log_handle_t *);
typedef ze_result_t (ZE_APICALL *pfn_zeModuleBuildLogGetString_t)(ze_module_build_log_handle_t, size_t *, char *);
typedef ze_result_t (ZE_APICALL *pfn_zeKernelCreate_t)(ze_module_handle_t, const ze_kernel_desc_t *, ze_kernel_handle_t *);
typedef ze_result_t (ZE_APICALL *pfn_zeKernelSetArgumentValue_t)(ze_kernel_handle_t, uint32_t, size_t, const void *);
typedef ze_result_t (ZE_APICALL *pfn_zeKernelSetGroupSize_t)(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t);
typedef ze_result_t (ZE_APICALL *pfn_zeCommandListAppendLaunchKernel_t)(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t *, ze_event_handle_t, uint32_t, ze_event_handle_t *);
typedef ze_result_t (ZE_APICALL *pfn_zeCommandListAppendMemoryCopy_t)(ze_command_list_handle_t, void *, const void *, size_t, ze_event_handle_t, uint32_t, ze_event_handle_t *);
typedef ze_result_t (ZE_APICALL *pfn_zeCommandListHostSynchronize_t)(ze_command_list_handle_t, uint64_t);
typedef ze_result_t (ZE_APICALL *pfn_zeEventPoolCreate_t)(ze_context_handle_t, const ze_event_pool_desc_t *, uint32_t, const ze_device_handle_t *, ze_event_pool_handle_t *);
typedef ze_result_t (ZE_APICALL *pfn_zeEventCreate_t)(ze_event_pool_handle_t, const ze_event_desc_t *, ze_event_handle_t *);
typedef ze_result_t (ZE_APICALL *pfn_zeEventQueryKernelTimestamp_t)(ze_event_handle_t, ze_kernel_timestamp_result_t *);

#define GET(name) { \
  void *p = (void *)GetProcAddress(hZE, #name); \
  if (!p) die("GetProcAddress(" #name ") failed", 0); \
  *(void **)(&name) = p; \
}

/* ---- SHA-256 (provenance; self-contained) ---- */
static uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static void sha256_compress(uint32_t h[8], const uint8_t chunk[64]) {
  static const uint32_t K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
  uint32_t w[64];
  for (int i = 0; i < 16; i++)
    w[i] = ((uint32_t)chunk[i*4] << 24) | ((uint32_t)chunk[i*4+1] << 16) |
           ((uint32_t)chunk[i*4+2] << 8) | (uint32_t)chunk[i*4+3];
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = ror(w[i-15], 7) ^ ror(w[i-15], 18) ^ (w[i-15] >> 3);
    uint32_t s1 = ror(w[i-2], 17) ^ ror(w[i-2], 19) ^ (w[i-2] >> 10);
    w[i] = w[i-16] + s0 + w[i-7] + s1;
  }
  uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
  for (int i = 0; i < 64; i++) {
    uint32_t S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
    uint32_t ch = (e & f) ^ (~e & g);
    uint32_t t1 = hh + S1 + ch + K[i] + w[i];
    uint32_t S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2 = S0 + maj;
    hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
}
static void sha256_hex(const uint8_t *data, size_t len, char hex_out[65]) {
  uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  size_t i = 0;
  for (; i + 64 <= len; i += 64) sha256_compress(h, data + i);
  uint8_t tail[128] = {0};
  size_t rem = len - i;
  memcpy(tail, data + i, rem);
  tail[rem] = 0x80;
  size_t tlen = (rem + 1 + 8 <= 64) ? 64 : 128;
  uint64_t bits = (uint64_t)len * 8;
  for (int b = 0; b < 8; b++) tail[tlen - 1 - b] = (uint8_t)(bits >> (8 * b));
  sha256_compress(h, tail);
  if (tlen == 128) sha256_compress(h, tail + 64);
  for (i = 0; i < 8; i++) sprintf(hex_out + i * 8, "%08x", h[i]);
  hex_out[64] = 0;
}

int main(int argc, char **argv) {
  setvbuf(stdout, NULL, _IONBF, 0);
  setvbuf(stderr, NULL, _IONBF, 0);
  if (argc < 2) { fprintf(stderr, "usage: suite1_l0_win.exe <prog.spv> [--red-corrupt|--red-wrong-ntid|--red-badspv]\n"); return 2; }
  const char *spv_path = argv[1];
  const char *mode = (argc >= 3) ? argv[2] : "pass";

  HMODULE hZE = LoadLibraryA("ze_loader.dll");
  if (!hZE) die("LoadLibraryA(ze_loader.dll) failed", 0);

  pfn_zeInit_t zeInit;
  GET(zeInit);
  pfn_zeDriverGet_t zeDriverGet; GET(zeDriverGet);
  pfn_zeDeviceGet_t zeDeviceGet; GET(zeDeviceGet);
  pfn_zeDeviceGetProperties_t zeDeviceGetProperties; GET(zeDeviceGetProperties);
  pfn_zeContextCreate_t zeContextCreate; GET(zeContextCreate);
  pfn_zeCommandListCreateImmediate_t zeCommandListCreateImmediate; GET(zeCommandListCreateImmediate);
  pfn_zeMemAllocDevice_t zeMemAllocDevice; GET(zeMemAllocDevice);
  pfn_zeModuleCreate_t zeModuleCreate; GET(zeModuleCreate);
  pfn_zeModuleBuildLogGetString_t zeModuleBuildLogGetString; GET(zeModuleBuildLogGetString);
  pfn_zeKernelCreate_t zeKernelCreate; GET(zeKernelCreate);
  pfn_zeKernelSetArgumentValue_t zeKernelSetArgumentValue; GET(zeKernelSetArgumentValue);
  pfn_zeKernelSetGroupSize_t zeKernelSetGroupSize; GET(zeKernelSetGroupSize);
  pfn_zeCommandListAppendLaunchKernel_t zeCommandListAppendLaunchKernel; GET(zeCommandListAppendLaunchKernel);
  pfn_zeCommandListAppendMemoryCopy_t zeCommandListAppendMemoryCopy; GET(zeCommandListAppendMemoryCopy);
  pfn_zeCommandListHostSynchronize_t zeCommandListHostSynchronize; GET(zeCommandListHostSynchronize);
  pfn_zeEventPoolCreate_t zeEventPoolCreate; GET(zeEventPoolCreate);
  pfn_zeEventCreate_t zeEventCreate; GET(zeEventCreate);
  pfn_zeEventQueryKernelTimestamp_t zeEventQueryKernelTimestamp; GET(zeEventQueryKernelTimestamp);

  ze_result_t err = zeInit(0);
  if (err) die("zeInit", err);

  ze_driver_handle_t drv = NULL;
  uint32_t nd = 0;
  err = zeDriverGet(&nd, NULL);
  if (err || !nd) die("zeDriverGet(count)", err);
  err = zeDriverGet(&nd, &drv);
  if (err) die("zeDriverGet", err);
  ze_device_handle_t dev = NULL;
  nd = 0;
  err = zeDeviceGet(drv, &nd, NULL);
  if (err || !nd) die("zeDeviceGet(count)", err);
  err = zeDeviceGet(drv, &nd, &dev);
  if (err) die("zeDeviceGet", err);
  ze_device_properties_t dp;
  memset(&dp, 0, sizeof(dp));
  dp.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  zeDeviceGetProperties(dev, &dp);
  printf("device: %.100s\n", dp.name);

  ze_context_desc_t cdesc; memset(&cdesc, 0, sizeof(cdesc));
  cdesc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
  ze_context_handle_t hctx = NULL;
  err = zeContextCreate(drv, &cdesc, &hctx);
  if (err) die("zeContextCreate", err);

  ze_command_queue_desc_t qdesc; memset(&qdesc, 0, sizeof(qdesc));
  qdesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  qdesc.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
  qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  qdesc.index = 0;
  ze_command_list_handle_t cmd = NULL;
  err = zeCommandListCreateImmediate(hctx, dev, &qdesc, &cmd);
  if (err) die("zeCommandListCreateImmediate", err);

  /* ---- load artifact + hash (provenance) ---- */
  FILE *fp = fopen(spv_path, "rb");
  if (!fp) { fprintf(stderr, "FATAL: cannot open %s\n", spv_path); return 2; }
  fseek(fp, 0, SEEK_END); long spv_len = ftell(fp); fseek(fp, 0, SEEK_SET);
  uint8_t *spv = malloc((size_t)spv_len);
  if (!spv || fread(spv, 1, (size_t)spv_len, fp) != (size_t)spv_len) die("fread spv", 0);
  fclose(fp);
  char sha[65]; sha256_hex(spv, (size_t)spv_len, sha);

  const char *kernel = "_Z9vectorAddPKfS0_Pfi";
  const int N = 1000;                 /* 1000 %% 64 != 0 — tail tested */
  const uint32_t WG = 64;
  const uint32_t GROUPS = ((N + WG - 1) / WG);   /* 16 */

  /* ---- red control 3: invalid IL must fail at module create ---- */
  if (!strcmp(mode, "--red-badspv")) {
    ze_module_handle_t m = NULL;
    ze_module_desc_t md; memset(&md, 0, sizeof(md));
    md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    md.format = ZE_MODULE_FORMAT_IL_SPIRV;
    md.pInputModule = (const uint8_t *)"this is not SPIR-V";
    md.inputSize = 17;
    md.pBuildFlags = "";
    ze_module_build_log_handle_t blog = NULL;
    ze_result_t merr = zeModuleCreate(hctx, dev, &md, &m, &blog);
    if (m == NULL && merr != 0) {
      printf("{\"red_control\":3,\"status\":\"DETECTED\",\"stage\":\"zeModuleCreate\",\"err\":%d}\n", merr);
      return 0;
    }
    printf("RED-3 UNDETECTED: invalid IL created a module?! UNACCEPTABLE\n");
    return 1;
  }

  ze_module_desc_t mdesc; memset(&mdesc, 0, sizeof(mdesc));
  mdesc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
  mdesc.format = ZE_MODULE_FORMAT_IL_SPIRV;
  mdesc.pInputModule = spv;
  mdesc.inputSize = (size_t)spv_len;
  mdesc.pBuildFlags = "";
  ze_module_build_log_handle_t blog = NULL;
  ze_module_handle_t hmod = NULL;
  err = zeModuleCreate(hctx, dev, &mdesc, &hmod, &blog);
  if (err) {
    char lg[4096] = ""; size_t got = 0;
    if (blog) zeModuleBuildLogGetString(blog, &got, lg);
    fprintf(stderr, "FATAL: zeModuleCreate err=0x%x log=%.600s\n", err, lg);
    return 2;
  }
  ze_kernel_desc_t kdesc; memset(&kdesc, 0, sizeof(kdesc));
  kdesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
  kdesc.pKernelName = kernel;
  kdesc.flags = 0;
  ze_kernel_handle_t hker = NULL;
  err = zeKernelCreate(hmod, &kdesc, &hker);
  if (err) die("zeKernelCreate", err);

  /* ---- USM device buffers ---- */
  static float a[1000], b[1000], truth[1000], out[1000];
  uint32_t rng = 20261210u;
  for (int i = 0; i < N; i++) {
    rng = rng * 1664525u + 1013904223u;
    a[i] = (float)((int)((rng >> 8) % 2001) - 1000) / 8.0f;
    rng = rng * 1664525u + 1013904223u;
    b[i] = (float)((int)((rng >> 8) % 2001) - 1000) / 8.0f;
    truth[i] = a[i] + b[i];
  }
  ze_device_mem_alloc_desc_t adesc; memset(&adesc, 0, sizeof(adesc));
  adesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  float *da = NULL, *db = NULL, *dc = NULL;
  err = zeMemAllocDevice(hctx, &adesc, sizeof(a), 64, dev, (void **)&da);
  if (err) die("alloc da", err);
  err = zeMemAllocDevice(hctx, &adesc, sizeof(b), 64, dev, (void **)&db);
  if (err) die("alloc db", err);
  err = zeMemAllocDevice(hctx, &adesc, sizeof(float) * N, 64, dev, (void **)&dc);
  if (err) die("alloc dc", err);

  err = zeCommandListAppendMemoryCopy(cmd, da, a, sizeof(a), NULL, 0, NULL);
  if (err) die("copy a", err);
  err = zeCommandListAppendMemoryCopy(cmd, db, b, sizeof(b), NULL, 0, NULL);
  if (err) die("copy b", err);

  /* kernel args: pointers passed by reference to their VALUE */
  err = zeKernelSetArgumentValue(hker, 0, sizeof(void *), &da);
  if (err) die("arg 0", err);
  err = zeKernelSetArgumentValue(hker, 1, sizeof(void *), &db);
  if (err) die("arg 1", err);
  err = zeKernelSetArgumentValue(hker, 2, sizeof(void *), &dc);
  if (err) die("arg 2", err);
  {
    uint32_t n_arg = (uint32_t)N;
    err = zeKernelSetArgumentValue(hker, 3, sizeof(uint32_t), &n_arg);
    if (err) die("arg 3", err);
  }
  int ntid = !strcmp(mode, "--red-wrong-ntid") ? 32 : (int)WG;
  err = zeKernelSetArgumentValue(hker, 4, sizeof(int), &ntid);
  if (err) die("arg 4", err);
  err = zeKernelSetGroupSize(hker, WG, 1, 1);
  if (err) die("SetGroupSize", err);

  /* event pool for kernel timestamps */
  ze_event_pool_desc_t epd; memset(&epd, 0, sizeof(epd));
  epd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
  epd.flags = ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;
  epd.count = 1;
  ze_event_pool_handle_t epool = NULL;
  err = zeEventPoolCreate(hctx, &epd, 1, &dev, &epool);
  if (err) die("EventPool", err);
  ze_event_desc_t edesc; memset(&edesc, 0, sizeof(edesc));
  edesc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
  edesc.index = 0;
  edesc.signal = ZE_EVENT_SCOPE_FLAG_DEVICE;
  edesc.wait = ZE_EVENT_SCOPE_FLAG_DEVICE;
  ze_event_handle_t ev = NULL;
  err = zeEventCreate(epool, &edesc, &ev);
  if (err) die("EventCreate", err);

  ze_group_count_t gd;
  gd.groupCountX = GROUPS; gd.groupCountY = 1; gd.groupCountZ = 1;
  err = zeCommandListAppendLaunchKernel(cmd, hker, &gd, ev, 0, NULL);
  if (err) die("AppendLaunchKernel", err);
  err = zeCommandListAppendMemoryCopy(cmd, out, dc, sizeof(float) * N, NULL, 0, NULL);
  if (err) die("copy out", err);
  err = zeCommandListHostSynchronize(cmd, UINT64_MAX);
  if (err) die("HostSynchronize", err);

  ze_kernel_timestamp_result_t ts;
  memset(&ts, 0, sizeof(ts));
  zeEventQueryKernelTimestamp(ev, &ts);

  /* ---- element-by-element compare vs CPU truth ---- */
  if (!strcmp(mode, "--red-corrupt")) out[573] += 3.25f; /* exactly one */
  int mismatches = 0, first = -1;
  for (int i = 0; i < N; i++)
    if (out[i] != truth[i]) { mismatches++; if (first < 0) first = i; }

  printf("{\"device\":\"%.100s\",\"kernel\":\"%s\",\"grid\":%lu,\"block\":%d,"
         "\"gpu_start_ns\":%llu,\"gpu_end_ns\":%llu,"
         "\"status\":\"%s\",\"artifact_sha256_16\":\"%.16s\",\"N\":%d,\"mismatches\":%d}\n",
         dp.name, kernel, (unsigned long)GROUPS, ntid,
         (unsigned long long)ts.global.kernelStart,
         (unsigned long long)ts.global.kernelEnd, mode, sha, N, mismatches);

  int rc;
  if (!strcmp(mode, "pass")) {
    if (mismatches == 0) { printf("SUITE1 PASS: all %d elements match CPU truth\n", N); rc = 0; }
    else { printf("SUITE1 FAIL: %d mismatches (first at %d: got %.6f want %.6f)\n", mismatches, first, out[first], truth[first]); rc = 1; }
  } else if (!strcmp(mode, "--red-corrupt")) {
    if (mismatches == 1) { printf("RED-1 DETECTED: checker reported exactly 1 mismatch (can fail)\n"); rc = 0; }
    else { printf("RED-1 UNDETECTED: mismatches=%d (want exactly 1)\n", mismatches); rc = 1; }
  } else if (!strcmp(mode, "--red-wrong-ntid")) {
    if (mismatches > 0) { printf("RED-2 DETECTED: wrong _ntid_x produced %d visible mismatches\n", mismatches); rc = 0; }
    else { printf("RED-2 UNDETECTED: wrong _ntid_x produced a silent pass — UNACCEPTABLE\n"); rc = 1; }
  } else rc = 2;
  return rc;
}
