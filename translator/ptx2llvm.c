/*
 * ptx2llvm.c — Bare CUDA ROCm translator core (v0).
 *
 * Lowers the vectorAdd-class PTX subset (the opcode census the scanner
 * verified against real CUDA 12.4 fatbins) to textual LLVM IR for the
 * AMDGPU back-end.
 *
 * Design (correct by construction, optimized by LLVM — never hand-folded):
 *   - every PTX virtual register gets an alloca slot in the entry block,
 *     typed by its PTX class:
 *       %rdN (.b64/.u64/.s64) -> i64    (PTX addresses are integers)
 *       %rN  (.b32/.u32/.s32) -> i32
 *       %fN  (.f32)           -> float
 *       %pN  (.pred)          -> i1
 *     so arbitrary control flow needs no phi nodes; `opt -O2` (mem2reg
 *     et al.) promotes the slots before `llc` codegen.
 *   - every intermediate value is an SSA temp referenced by integer id —
 *     no shared name buffers, no aliasing.
 *
 * Lowering contract (documented, honest):
 *   - kernel params arrive as `ptr addrspace(1)` (OpenCL global → SPIR-V
 *     CrossWorkgroup; address math stays integer i64, PTX-faithful)
 *   - %tid.x  -> get_local_id(0)  (CUDA threadIdx.x = position WITHIN the block;
 *                get_global_id would already include group*local_size and,
 *                combined with %ctaid.x * %ntid.x, double-count the block
 *                offset for every block after the first — fixed 2026-12-10)
 *   - %ctaid.x-> get_group_id(0)
 *   - %ntid.x -> implicit trailing kernel argument `_ntid_x` (the Bare CUDA
 *     family pattern: hardware lane count travels as data, so the dispatch
 *     width may differ from the CUDA-visible blockDim)
 *   - any opcode outside the supported set hard-fails with the opcode
 *     NAMED in err and return 2 — never a wrong translation.
 */
#include <ctype.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* growable tables (no silent caps): grow arr to hold index n */
#define GROW(arr, n, cap) do { if ((n) >= (cap)) { int nc_ = (cap) ? 2 * (cap) : 64; while (nc_ <= (n)) nc_ *= 2; \
    void *np_ = realloc((arr), sizeof *(arr) * (size_t)nc_); if (!np_) abort(); \
    memset((char *)np_ + sizeof *(arr) * (size_t)(cap), 0, sizeof *(arr) * (size_t)(nc_ - (cap))); (arr) = np_; (cap) = nc_; } } while (0)
#define LINE_MAX 4096
#define TOKLEN 512   /* ggml mangled param names exceed 96 chars */
#define NAMELEN 512
#define DYN_SHARED_BASE (1 << 24)   /* offset of the dynamic shared block in the shared offset space */

/* ---- growable output buffer ---------------------------------------------- */
typedef struct { char *buf; size_t len, cap; } sbuf;

static void sb_put(sbuf *b, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  int need = vsnprintf(NULL, 0, fmt, ap);
  va_end(ap);
  if (need < 0) return;
  if (b->len + (size_t)need + 1 > b->cap) {
    size_t nc = b->cap ? b->cap * 2 : 8192;
    while (nc < b->len + (size_t)need + 1) nc *= 2;
    char *nb = realloc(b->buf, nc);
    if (!nb) return;
    b->buf = nb;
    b->cap = nc;
  }
  va_start(ap, fmt);
  b->len += (size_t)vsnprintf(b->buf + b->len, b->cap - b->len, fmt, ap);
  va_end(ap);
}

/* ---- translator context ---------------------------------------------------- */
typedef struct {
  sbuf out;
  int tmp; /* SSA temp counter */
  char fail[16384];  /* > LINE_MAX*2: any %s of a token or line fits (GCC13 -Werror format-truncation) */

  /* is_ptr: .u64/.s64/.b64 (an i64 the kernel may use as an address); byval: .param .align A .b8 NAME[N]
     (a struct passed by value: ptr byval, read with ld.param [NAME+off]); else a scalar of LLVM type lty */
  struct { char name[NAMELEN]; int is_ptr; char ptype; int byval, size, align; const char *lty; } *params; int cparams;
  int nparams;

  struct { char name[32]; const char *ty; } *regs; int cregs;
  int nregs;

  char (*labels)[64]; int clabels;
  int nlabels;

  /* __shared__ variables, pooled into one workgroup allocation (byte offsets) */
  struct { char name[NAMELEN]; int offset, size; } *shared; int cshared;
  int nshared, shared_bytes;
  /* dynamic shared memory: module-scope `.extern .shared .b8 NAME[]` (all alias one launch-sized block) */
  char (*dyn)[NAMELEN]; int ndyn, cdyn, uses_dyn;
  /* module-scope .global data referenced by this kernel (lookup tables, strings): program-scope globals */
  struct { char name[NAMELEN]; } *gdata; int ngdata, cgdata;
  sbuf gdefs;                     /* their LLVM definitions, emitted in the module header */
  /* device trap / vprintf: hidden `ptr addrspace(1) %__bca_abort` (bit 0 trap, bit 1 printf reached) */
  int uses_abort, after_vprintf;
  /* device printf: register -> module symbol it holds (format-string tracking); the pending call's state */
  struct { char reg[64]; char sym[NAMELEN]; } *regsym; int nregsym, cregsym;   /* register -> symbol it holds (grows) */
  char pf_fmt[128]; int pf_args, uses_printf;
  int ftz;                        /* current statement is .ftz: flush f32 subnormal inputs/outputs to signed 0 */
  sbuf helpers;                   /* outlined warp-instruction helpers (one definition per variant per module) */
  unsigned tc_defined;            /* bitmask: which helpers are already defined */
  unsigned uses_intr;             /* intrinsic / builtin declarations needed (bitmask) */
  const char *ptx;

  /* .local per-thread arrays (__local_depotN): one private alloca each; their addresses are carried as i64 */
  struct { char name[NAMELEN]; int size, align; } *locals; int clocals;
  int nlocals;

  /* scoped registers declared by name (inline-asm blocks: { .reg .b16 %temp; ... }): typed by their declaration */
  struct { char name[32]; const char *ty; } *named; int cnamed;
  int nnamed;

  int uses_subgroups, uses_barrier, uses_fma, uses_h16cvt, uses_f64h;

  /* destination census: how often each register is written, and its immediate if written once by mov <imm> */
  struct { char name[32]; int writes; int has_imm; long long imm; } *defs; int cdefs;
  int ndefs;
} ctx;

/* ---- register classification ------------------------------------------------
   longest-prefix wins: %rd -> i64, %r -> i32, %f -> float, %p -> i1 */
static const char *reg_slot_type(const char *reg) {
  if (reg[0] != '%') return NULL;
  if (!strcmp(reg, "%SP") || !strcmp(reg, "%SPL")) return "i64";           /* nvcc's local-stack registers */
  if (reg[1] == 'r') {
    if (reg[2] == 'd' && isdigit((unsigned char)reg[3])) return "i64";
    if (reg[2] == 's' && isdigit((unsigned char)reg[3])) return "i16";
    if (isdigit((unsigned char)reg[2])) return "i32";
    return NULL;
  }
  if (reg[1] == 'f') {
    if (reg[2] == 'd' && isdigit((unsigned char)reg[3])) return "i64";   /* doubles as bits: no Float64 capability */
    if (isdigit((unsigned char)reg[2])) return "float";
    return NULL;
  }
  if (reg[1] == 'p' && isdigit((unsigned char)reg[2])) return "i1";
  return NULL;
}

/* .reg declaration type -> slot type */
static const char *reg_decl_type(const char *s) {
  if (!strcmp(s, ".pred")) return "i1";
  if (!strcmp(s, ".b16") || !strcmp(s, ".u16") || !strcmp(s, ".s16") || !strcmp(s, ".f16") || !strcmp(s, ".bf16")) return "i16";
  if (!strcmp(s, ".b32") || !strcmp(s, ".u32") || !strcmp(s, ".s32") || !strcmp(s, ".f16x2") || !strcmp(s, ".bf16x2")) return "i32";
  if (!strcmp(s, ".f32")) return "float";
  if (!strcmp(s, ".b64") || !strcmp(s, ".u64") || !strcmp(s, ".s64")) return "i64";
  if (!strcmp(s, ".f64")) return "double";
  return NULL;
}

/* bit width of an LLVM scalar type: ints positive, floats negative */
static int tybits(const char *t) {
  if (!strcmp(t, "i1")) return 1;
  if (!strcmp(t, "i8")) return 8;
  if (!strcmp(t, "i16")) return 16;
  if (!strcmp(t, "i32")) return 32;
  if (!strcmp(t, "i64")) return 64;
  if (!strcmp(t, "float")) return -32;
  if (!strcmp(t, "double")) return -64;
  return 0;
}

static int slot_load(ctx *c, const char *reg, const char *ty) {
  int t = c->tmp++;
  sb_put(&c->out, "  %%t%d = load %s, ptr %%slot.%s\n", t, ty, reg + 1);
  return t;
}
static void slot_store(ctx *c, const char *reg, const char *ty, int v) {
  sb_put(&c->out, "  store %s %%t%d, ptr %%slot.%s\n", ty, v, reg + 1);
}

/* ensure a slot exists for reg (lazy registration; inventory pre-pass also
   registers, this catches anything the pre-pass missed) */
static const char *slot_type_of(ctx *c, const char *reg) {
  const char *ty = NULL;
  for (int i = 0; i < c->nnamed; i++) if (!strcmp(c->named[i].name, reg)) ty = c->named[i].ty;
  if (!ty) ty = reg_slot_type(reg);
  if (!ty) return NULL;
  for (int i = 0; i < c->nregs; i++)
    if (strcmp(c->regs[i].name, reg) == 0) return ty;
  {
    GROW(c->regs, c->nregs, c->cregs);
    snprintf(c->regs[c->nregs].name, 32, "%.31s", reg);
    c->regs[c->nregs].ty = ty;
    c->nregs++;
  }
  return ty;
}

static void debracket(char *s) {
  size_t l = strlen(s);
  if (l >= 2 && s[0] == '[' && s[l - 1] == ']') { s[l - 1] = 0; memmove(s, s + 1, l); }
}

/* find kernel param by exact suffix name match */
static int param_index(ctx *c, const char *bracketed) {
  char nm[NAMELEN];
  snprintf(nm, sizeof nm, "%s", bracketed);
  debracket(nm);
  for (int i = 0; i < c->nparams; i++)
    if (strcmp(nm, c->params[i].name) == 0) return i;
  return -1;
}

/* ---- label collection -------------------------------------------------------- */
static int is_label_line(const char *s) {
  return s[0] == '$' && strchr(s, ':') != NULL;
}

static void label_name(const char *line, char *out, size_t cap) {
  const char *s = line + 1; /* strip '$' */
  const char *colon = strchr(s, ':');
  size_t n = colon ? (size_t)(colon - s) : strlen(s);
  if (n >= cap) n = cap - 1;
  memcpy(out, s, n);
  out[n] = 0;
}

/* ---- operand helpers ------------------------------------------------------------
   Every operand is materialised into an SSA temp of the requested LLVM type:
   registers load their slot (with width conversion where PTX allows it), integer
   immediates (decimal, negative, 0x-hex), float immediates (0fXXXXXXXX bit
   patterns), and __shared__ symbols (their byte offset in the pooled
   workgroup allocation). Anything else is a hard-fail. */
static int shared_offset(ctx *c, const char *name) {
  for (int i = 0; i < c->nshared; i++)
    if (!strcmp(c->shared[i].name, name)) return c->shared[i].offset;
  return -1;
}

static int is_int_imm(const char *o) {
  const char *p = o;
  if (*p == '-') p++;
  if (!*p) return 0;
  if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) { p += 2; if (!*p) return 0; while (isxdigit((unsigned char)*p)) p++; }
  else while (isdigit((unsigned char)*p)) p++;
  if (*p == 'U' || *p == 'u') p++;
  return *p == 0;
}

static long long imm_value(const char *o) {
  return strtoll(o, NULL, 0);
}

static int get_val_core(ctx *c, const char *o, const char *want) {
  if (o[0] == '%') {
    if (!strncmp(o, "%tid.", 5) || !strncmp(o, "%ctaid.", 7) || !strncmp(o, "%ntid.", 6) || !strncmp(o, "%nctaid.", 8) ||
        !strcmp(o, "%laneid") || !strncmp(o, "%lanemask_", 10)) {
      snprintf(c->fail, sizeof(c->fail), "special register %s used as a direct operand", o); return -1;
    }
    const char *ty = slot_type_of(c, o);
    if (!ty) { snprintf(c->fail, sizeof(c->fail), "unsupported register class: %s", o); return -1; }
    int v = slot_load(c, o, ty);
    if (!strcmp(ty, want)) return v;
    int a = tybits(ty), b = tybits(want);
    int r = c->tmp++;
    if (a > 1 && b > 1)   /* int widths: i32->i64 sign-extends (address arithmetic, as before); others zero-extend */
      sb_put(&c->out, b > a ? "  %%t%d = %s %s %%t%d to %s\n" : "  %%t%d = %.0strunc %s %%t%d to %s\n", r,
             b > a ? (a == 32 && b == 64 ? "sext" : "zext") : "", ty, v, want);
    else if (a != 0 && a == -b && a != 1)  /* same-width int <-> float: bits */
      sb_put(&c->out, "  %%t%d = bitcast %s %%t%d to %s\n", r, ty, v, want);
    else { snprintf(c->fail, sizeof(c->fail), "operand %s is %s, needed %s", o, ty, want); return -1; }
    return r;
  }
  if (!strncmp(o, "0f", 2) && strlen(o) == 10) {
    unsigned long bits = strtoul(o + 2, NULL, 16);
    int r = c->tmp++;
    if (!strcmp(want, "float")) sb_put(&c->out, "  %%t%d = bitcast i32 %lu to float\n", r, bits);
    else if (!strcmp(want, "i32")) sb_put(&c->out, "  %%t%d = add i32 0, %lu\n", r, bits);
    else { snprintf(c->fail, sizeof(c->fail), "float immediate %s used as %s", o, want); return -1; }
    return r;
  }
  if (is_int_imm(o)) {
    int r = c->tmp++;
    if (!strcmp(want, "float")) { snprintf(c->fail, sizeof(c->fail), "integer immediate %s used as f32", o); return -1; }
    sb_put(&c->out, "  %%t%d = add %s 0, %lld\n", r, want, imm_value(o));
    return r;
  }
  for (int i = 0; i < c->nlocals; i++)
    if (!strcmp(c->locals[i].name, o)) {
      int r = c->tmp++;
      sb_put(&c->out, "  %%t%d = ptrtoint ptr %%loc.%s to i64\n", r, o);
      if (!strcmp(want, "i64")) return r;
      if (!strcmp(want, "i32")) { int r2 = c->tmp++; sb_put(&c->out, "  %%t%d = trunc i64 %%t%d to i32\n", r2, r); return r2; }
      snprintf(c->fail, sizeof(c->fail), "local symbol %s used as %s", o, want); return -1;
    }
  for (int i = 0; i < c->ngdata; i++)
    if (!strcmp(c->gdata[i].name, o)) {
      if (!strcmp(want, "float")) { snprintf(c->fail, sizeof(c->fail), "global symbol %s used as f32", o); return -1; }
      int r = c->tmp++;
      sb_put(&c->out, "  %%t%d = ptrtoint ptr addrspace(1) @\"%s\" to %s\n", r, o, want);
      return r;
    }
  for (int i = 0; i < c->ndyn; i++)
    if (!strcmp(c->dyn[i], o)) {
      if (!strcmp(want, "float")) { snprintf(c->fail, sizeof(c->fail), "shared symbol %s used as f32", o); return -1; }
      int r = c->tmp++;
      sb_put(&c->out, "  %%t%d = add %s 0, %d\n", r, want, DYN_SHARED_BASE);
      return r;
    }
  int off = shared_offset(c, o);
  if (off >= 0) {
    int r = c->tmp++;
    if (!strcmp(want, "float")) { snprintf(c->fail, sizeof(c->fail), "shared symbol %s used as f32", o); return -1; }
    sb_put(&c->out, "  %%t%d = add %s 0, %d\n", r, want, off);
    return r;
  }
  snprintf(c->fail, sizeof(c->fail), "unsupported operand: %s", o);
  return -1;
}

static int put_val_core(ctx *c, const char *dst, const char *have, int v) {
  const char *ty = slot_type_of(c, dst);
  if (!ty) { snprintf(c->fail, sizeof(c->fail), "unsupported destination register: %s", dst); return -1; }
  if (!strcmp(ty, have)) { slot_store(c, dst, ty, v); return 0; }
  int a = tybits(have), b = tybits(ty);
  int r = c->tmp++;
  if (a > 1 && b > 1)
    sb_put(&c->out, b > a ? "  %%t%d = zext %s %%t%d to %s\n" : "  %%t%d = trunc %s %%t%d to %s\n", r, have, v, ty);
  else if (a != 0 && a == -b && a != 1)
    sb_put(&c->out, "  %%t%d = bitcast %s %%t%d to %s\n", r, have, v, ty);
  else { snprintf(c->fail, sizeof(c->fail), "cannot store %s into %s register %s", have, ty, dst); return -1; }
  slot_store(c, dst, ty, r);
  return 0;
}

/* f32 flush-to-zero exactly as NVIDIA's .ftz: a subnormal becomes a zero of the same sign */
static int ftz_flush(ctx *c, int v) {
  int t0 = c->tmp; c->tmp += 6;
  sb_put(&c->out, "  %%t%d = bitcast float %%t%d to i32\n  %%t%d = and i32 %%t%d, 2139095040\n  %%t%d = icmp eq i32 %%t%d, 0\n"
         "  %%t%d = and i32 %%t%d, -2147483648\n  %%t%d = select i1 %%t%d, i32 %%t%d, i32 %%t%d\n  %%t%d = bitcast i32 %%t%d to float\n",
         t0, v, t0 + 1, t0, t0 + 2, t0 + 1, t0 + 3, t0, t0 + 4, t0 + 2, t0 + 3, t0, t0 + 5, t0 + 4);
  return t0 + 5;
}
/* NVIDIA float arithmetic returns its canonical NaN 0x7fffffff (Intel's default quiet NaN is 0x7fc00000) */
static int nan_canon(ctx *c, int v) {
  int u = c->tmp++, k = c->tmp++, r = c->tmp++;
  sb_put(&c->out, "  %%t%d = fcmp uno float %%t%d, %%t%d\n  %%t%d = bitcast i32 2147483647 to float\n"
         "  %%t%d = select i1 %%t%d, float %%t%d, float %%t%d\n", u, v, v, k, r, u, k, v);
  return r;
}
static int get_val(ctx *c, const char *o, const char *want) {
  int v = get_val_core(c, o, want);
  if (v >= 0 && c->ftz && !strcmp(want, "float")) v = ftz_flush(c, v);
  return v;
}
static int put_val(ctx *c, const char *dst, const char *have, int v) {
  if (c->ftz && !strcmp(have, "float")) v = ftz_flush(c, v);
  return put_val_core(c, dst, have, v);
}

/* type suffix of an opcode (.s32/.u32/.b32 -> i32, .s64/.u64/.b64 -> i64, .f32 -> float) */
static const char *op_type(const char *op) {
  const char *d = strrchr(op, '.');
  if (!d) return NULL;
  if (!strcmp(d, ".s32") || !strcmp(d, ".u32") || !strcmp(d, ".b32")) return "i32";
  if (!strcmp(d, ".s64") || !strcmp(d, ".u64") || !strcmp(d, ".b64")) return "i64";
  if (!strcmp(d, ".f32")) return "float";
  if (!strcmp(d, ".s16") || !strcmp(d, ".u16") || !strcmp(d, ".b16")) return "i16";
  if (!strcmp(d, ".s8") || !strcmp(d, ".u8") || !strcmp(d, ".b8")) return "i8";
  if (!strcmp(d, ".f64")) return "double";
  if (!strcmp(d, ".pred")) return "i1";
  return NULL;
}

/* memory element type of a ld/st type suffix (f16/bf16 move as their 16 bits) */
static const char *mem_type(const char *s) {
  if (!strcmp(s, "b8") || !strcmp(s, "u8") || !strcmp(s, "s8")) return "i8";
  if (!strcmp(s, "b16") || !strcmp(s, "u16") || !strcmp(s, "s16") || !strcmp(s, "f16") || !strcmp(s, "bf16")) return "i16";
  if (!strcmp(s, "b32") || !strcmp(s, "u32") || !strcmp(s, "s32") || !strcmp(s, "f16x2") || !strcmp(s, "bf16x2")) return "i32";
  if (!strcmp(s, "f32")) return "float";
  if (!strcmp(s, "b64") || !strcmp(s, "u64") || !strcmp(s, "s64")) return "i64";
  if (!strcmp(s, "f64")) return "i64";          /* moved as bits (targets without fp64, e.g. Iris Xe) */
  return NULL;
}

/* [%reg], [%reg+imm], [sym], [sym+imm] -> base operand + byte offset */
static int split_addr(const char *bracketed, char *base, size_t cap, long long *off) {
  char tmp[TOKLEN];
  snprintf(tmp, sizeof tmp, "%s", bracketed);
  debracket(tmp);
  *off = 0;
  char *plus = strchr(tmp, '+');
  if (plus) {
    *plus = 0;
    if (!is_int_imm(plus + 1)) return -1;
    *off = imm_value(plus + 1);
  }
  snprintf(base, cap, "%s", tmp);
  return 0;
}

/* pointer to a global address operand: i64 flat address + offset -> ptr addrspace(1) */
static int global_ptr(ctx *c, const char *bracketed) {
  char base[TOKLEN]; long long off;
  if (split_addr(bracketed, base, sizeof base, &off)) { snprintf(c->fail, sizeof(c->fail), "unsupported address %s", bracketed); return -1; }
  int a = get_val(c, base, "i64");
  if (a < 0) return -1;
  if (off) { int b = c->tmp++; sb_put(&c->out, "  %%t%d = add i64 %%t%d, %lld\n", b, a, off); a = b; }
  int p = c->tmp++;
  sb_put(&c->out, "  %%t%d = inttoptr i64 %%t%d to ptr addrspace(1)\n", p, a);
  return p;
}

/* pointer into the pooled __shared__ allocation: i32 byte offset -> ptr addrspace(3) */
/* i32 shared offset -> ptr addrspace(3): static pool below DYN_SHARED_BASE, the dynamic block at/above it */
static int shared_gep(ctx *c, int a) {
  int p = c->tmp++;
  if (!c->uses_dyn) {
    sb_put(&c->out, "  %%t%d = getelementptr i8, ptr addrspace(3) @__bca_shared, i32 %%t%d\n", p, a);
    return p;
  }
  int d = c->tmp++, q = c->tmp++;
  sb_put(&c->out, "  %%t%d = sub i32 %%t%d, %d\n", d, a, DYN_SHARED_BASE);
  sb_put(&c->out, "  %%t%d = getelementptr i8, ptr addrspace(3) %%__bca_dynsmem, i32 %%t%d\n", q, d);
  if (!c->nshared) return q;
  int s = c->tmp++, k = c->tmp++;
  sb_put(&c->out, "  %%t%d = getelementptr i8, ptr addrspace(3) @__bca_shared, i32 %%t%d\n", s, a);
  sb_put(&c->out, "  %%t%d = icmp uge i32 %%t%d, %d\n", k, a, DYN_SHARED_BASE);
  sb_put(&c->out, "  %%t%d = select i1 %%t%d, ptr addrspace(3) %%t%d, ptr addrspace(3) %%t%d\n", p, k, q, s);
  return p;
}

static int shared_ptr(ctx *c, const char *bracketed) {
  char base[TOKLEN]; long long off;
  if (split_addr(bracketed, base, sizeof base, &off)) { snprintf(c->fail, sizeof(c->fail), "unsupported address %s", bracketed); return -1; }
  if (c->nshared == 0 && !c->uses_dyn) { snprintf(c->fail, sizeof(c->fail), "ld/st.shared with no .shared declaration"); return -1; }
  int a = get_val(c, base, "i32");
  if (a < 0) return -1;
  if (off) { int b = c->tmp++; sb_put(&c->out, "  %%t%d = add i32 %%t%d, %lld\n", b, a, off); a = b; }
  return shared_gep(c, a);
}

static int special_reg(ctx *c, const char *src) {
  /* dimension suffix .x/.y/.z -> OpenCL dimension 0/1/2. %ntid.x stays the explicit trailing argument
     (blockDim-as-data, load-bearing for R2); %ntid.y/.z read the launch's own local size. */
  int dim = 0;
  const char *dot = strrchr(src, '.');
  if (dot && (!strcmp(dot, ".y") || !strcmp(dot, ".z"))) {
    dim = dot[1] == 'y' ? 1 : 2;
    char base[16]; snprintf(base, sizeof base, "%.*s", (int)(dot - src), src);
    const char *f2 = !strcmp(base, "%tid") ? "_Z12get_local_idj" : !strcmp(base, "%ctaid") ? "_Z12get_group_idj"
                   : !strcmp(base, "%nctaid") ? "_Z14get_num_groupsj" : !strcmp(base, "%ntid") ? "_Z14get_local_sizej" : NULL;
    if (!f2) return -2;
    int v = c->tmp++;
    sb_put(&c->out, "  %%t%d.w = call spir_func i64 @%s(i32 %d)\n", v, f2, dim);
    sb_put(&c->out, "  %%t%d = trunc i64 %%t%d.w to i32\n", v, v);
    return v;
  }
  const char *fn = !strcmp(src, "%tid.x") ? "_Z12get_local_idj" : !strcmp(src, "%ctaid.x") ? "_Z12get_group_idj"
                 : !strcmp(src, "%nctaid.x") ? "_Z14get_num_groupsj" : NULL;
  if (fn) {
    /* size_t (i64) on spir64: a 32-bit declaration yields a v3uint BuiltIn under Physical64, which
     * Intel's compiler rejects/crashes on. Call at i64, then narrow to the 32-bit PTX register. */
    int v = c->tmp++;
    sb_put(&c->out, "  %%t%d.w = call spir_func i64 @%s(i32 0)\n", v, fn);
    sb_put(&c->out, "  %%t%d = trunc i64 %%t%d.w to i32\n", v, v);
    return v;
  }
  if (!strcmp(src, "%ntid.x")) { int v = c->tmp++; sb_put(&c->out, "  %%t%d = add i32 0, %%_ntid_x\n", v); return v; }
  if (!strcmp(src, "%laneid")) {
    int v = c->tmp++; c->uses_subgroups = 1;
    sb_put(&c->out, "  %%t%d = call spir_func i32 @_Z22get_sub_group_local_idv()\n", v);
    return v;
  }
  /* lane masks (warp = the 32-wide sub-group): eq = 1<<lane, lt = eq-1, le = (eq<<1)-1, gt = ~le, ge = ~lt */
  if (!strncmp(src, "%lanemask_", 10)) {
    const char *k = src + 10;
    if (strcmp(k, "eq") && strcmp(k, "lt") && strcmp(k, "le") && strcmp(k, "gt") && strcmp(k, "ge")) return -2;
    int l = c->tmp++, e = c->tmp++, r = c->tmp++; c->uses_subgroups = 1;
    sb_put(&c->out, "  %%t%d = call spir_func i32 @_Z22get_sub_group_local_idv()\n  %%t%d = shl i32 1, %%t%d\n", l, e, l);
    if (!strcmp(k, "eq")) sb_put(&c->out, "  %%t%d = add i32 %%t%d, 0\n", r, e);
    else if (!strcmp(k, "lt")) sb_put(&c->out, "  %%t%d = sub i32 %%t%d, 1\n", r, e);
    else if (!strcmp(k, "ge")) { int t = c->tmp++; sb_put(&c->out, "  %%t%d = sub i32 %%t%d, 1\n  %%t%d = xor i32 %%t%d, -1\n", t, e, r, t); }
    else { int t = c->tmp++, u = c->tmp++;                              /* le / gt (lane 31: shl by 1 wraps to 0 -> -1) */
      sb_put(&c->out, "  %%t%d = shl i32 %%t%d, 1\n  %%t%d = sub i32 %%t%d, 1\n", t, e, u, t);
      if (!strcmp(k, "le")) sb_put(&c->out, "  %%t%d = add i32 %%t%d, 0\n", r, u);
      else sb_put(&c->out, "  %%t%d = xor i32 %%t%d, -1\n", r, u); }
    return r;
  }
  return -2; /* not a special register */
}

static int reg_is_full_mask(ctx *c, const char *reg) {
  for (int i = 0; i < c->ndefs; i++)
    if (!strcmp(c->defs[i].name, reg))
      return c->defs[i].writes == 1 && c->defs[i].has_imm &&
             ((c->defs[i].imm & 0xffffffffLL) == 0xffffffffLL);
  return 0;
}


/* ---- device printf support -------------------------------------------------------------------------------- */
static void regsym_set(ctx *c, const char *reg, const char *sym) {
  int k = -1;
  for (int i = 0; i < c->nregsym; i++) if (!strcmp(c->regsym[i].reg, reg)) k = i;
  /* no cap: a fixed 64-entry table silently dropped later entries, so printf formats in kernels with many printf
     sites (llama.cpp mul_mat_f: dozens of NO_DEVICE_CODE paths) became "untraceable" */
  if (k < 0) { GROW(c->regsym, c->nregsym, c->cregsym); k = c->nregsym++; snprintf(c->regsym[k].reg, 64, "%.63s", reg); }
  snprintf(c->regsym[k].sym, NAMELEN, "%.*s", NAMELEN - 1, sym ? sym : "");
}
static const char *regsym_get(ctx *c, const char *reg) {
  for (int i = 0; i < c->nregsym; i++) if (!strcmp(c->regsym[i].reg, reg)) return c->regsym[i].sym[0] ? c->regsym[i].sym : NULL;
  return NULL;
}
/* bytes of a module `.global .b8 NAME[N] = {...}` (up to the first NUL); -1 if not found */
static int global_bytes(const char *ptx, const char *name, unsigned char *out, int cap) {
  size_t nl = strlen(name);
  for (const char *g = ptx; (g = strstr(g, "\n.global ")) != NULL; g++) {
    const char *semi = strchr(g + 1, ';'); if (!semi) return -1;
    const char *b8 = strstr(g + 1, ".b8 ");
    if (!b8 || b8 > semi) continue;
    const char *np = b8 + 4; while (*np == ' ' || *np == '\t') np++;
    if (strncmp(np, name, nl) || np[nl] != '[') continue;
    const char *eq = strchr(np, '='); int n = 0;
    if (!eq || eq > semi) return 0;
    for (const char *v = eq + 1; v < semi && n < cap;) {
      while (v < semi && !(isdigit((unsigned char)*v) || *v == '-')) v++;
      if (v >= semi) break;
      long x = strtol(v, (char **)&v, 0);
      if (x == 0) break;
      out[n++] = (unsigned char)x;
    }
    return n;
  }
  return -1;
}
static unsigned fnv1a(const unsigned char *b, int n) {
  unsigned h = 0x811C9DC5u;
  for (int i = 0; i < n; i++) h = (h ^ b[i]) * 0x01000193u;
  return h;
}
/* nvcc's vprintf packing for a format: total bytes (A) and the offsets of %s slots */
static int printf_layout(const unsigned char *f, int n, int *soff, int *ns) {
  int off = 0; *ns = 0;
#define SLOT(sz) do { off = (off + (sz) - 1) / (sz) * (sz); off += (sz); } while (0)
  for (int i = 0; i < n; i++) {
    if (f[i] != '%') continue;
    int j = i + 1;
    while (j < n && strchr("-+ #0", f[j])) j++;
    int wstar = 0, pstar = 0;
    if (j < n && f[j] == '*') { wstar = 1; j++; } else while (j < n && isdigit(f[j])) j++;
    if (j < n && f[j] == '.') { j++; if (j < n && f[j] == '*') { pstar = 1; j++; } else while (j < n && isdigit(f[j])) j++; }
    int big = 0;
    if (j + 1 < n && ((f[j] == 'h' && f[j + 1] == 'h') || (f[j] == 'l' && f[j + 1] == 'l'))) { big = f[j] == 'l'; j += 2; }
    else if (j < n && strchr("hlzjtL", f[j])) { big = f[j] != 'h'; j++; }
    if (j >= n) break;
    char cv = (char)f[j];
    if (cv == '%') { i = j; continue; }
    if (!strchr("diouxXcsfFeEgGaAp", cv)) return -1;
    int flt = strchr("fFeEgGaA", cv) != NULL;
    if (wstar) SLOT(4);
    if (pstar) SLOT(4);
    if (cv == 's' && !pstar) { off = (off + 7) / 8 * 8; if (*ns < 32) soff[(*ns)++] = off; off += 8; }
    else if (flt || cv == 's' || cv == 'p' || big) SLOT(8);
    else SLOT(4);
    i = j;
  }
#undef SLOT
  return off;
}


/* ---- tensor-core emulation helpers -------------------------------------------------------------------------- */
static int tc_lane(ctx *c) {
  int v = c->tmp++; c->uses_subgroups = 1;
  sb_put(&c->out, "  %%t%d = call spir_func i32 @_Z22get_sub_group_local_idv()\n", v);
  return v;
}
static int tc_shfl(ctx *c, int val, int lane) {          /* i32 value from sub-group lane `lane` (an i32 temp) */
  int r = c->tmp++; c->uses_subgroups = 1;
  sb_put(&c->out, "  %%t%d = call spir_func i32 @_Z23intel_sub_group_shuffleij(i32 %%t%d, i32 %%t%d) #0\n", r, val, lane);
  return r;
}
static int tc_op(ctx *c, const char *op, int a, int b) {
  int r = c->tmp++; sb_put(&c->out, "  %%t%d = %s i32 %%t%d, %%t%d\n", r, op, a, b); return r;
}
static int tc_opi(ctx *c, const char *op, int a, int k) {
  int r = c->tmp++; sb_put(&c->out, "  %%t%d = %s i32 %%t%d, %d\n", r, op, a, k); return r;
}
/* exact f16 <-> f32 conversions in integer arithmetic (see the cvt lowering) */
static const char H16CVT_IR[] =
  "define internal spir_func float @bca_f16_to_f32(i16 %h) {\n"
  "entry:\n"
  "  %x = zext i16 %h to i32\n  %s0 = and i32 %x, 32768\n  %s = shl i32 %s0, 16\n"
  "  %e0 = lshr i32 %x, 10\n  %e = and i32 %e0, 31\n  %m = and i32 %x, 1023\n"
  "  %en = add i32 %e, 112\n  %enl = shl i32 %en, 23\n  %ml = shl i32 %m, 13\n  %nrm = or i32 %enl, %ml\n"
  "  %inf = or i32 %ml, 2139095040\n"
  "  %mf = uitofp i32 %m to float\n  %sub = fmul float %mf, 0x3E70000000000000\n  %subb = bitcast float %sub to i32\n"
  "  %isz = icmp eq i32 %e, 0\n  %isi = icmp eq i32 %e, 31\n"
  "  %a1 = select i1 %isi, i32 %inf, i32 %nrm\n  %a2 = select i1 %isz, i32 %subb, i32 %a1\n"
  "  %r0 = or i32 %a2, %s\n  %mnz = icmp ne i32 %m, 0\n  %isnan = and i1 %isi, %mnz\n"
  "  %r = select i1 %isnan, i32 2147483647, i32 %r0\n"            /* any half NaN -> NVIDIA's canonical 0x7fffffff */
  "  %f = bitcast i32 %r to float\n  ret float %f\n}\n"
  "define internal spir_func i16 @bca_f32_to_f16(float %f) {\n"
  "entry:\n"
  "  %u = bitcast float %f to i32\n  %s0 = lshr i32 %u, 16\n  %s = and i32 %s0, 32768\n  %a = and i32 %u, 2147483647\n"
  /* normal half range: rebias, round to nearest even on the 13 dropped bits */
  "  %b0 = sub i32 %a, 939524096\n  %base = lshr i32 %b0, 13\n  %rem = and i32 %a, 8191\n"
  "  %gt = icmp ugt i32 %rem, 4096\n  %eq = icmp eq i32 %rem, 4096\n  %o0 = and i32 %base, 1\n  %od = icmp ne i32 %o0, 0\n"
  "  %ti = and i1 %eq, %od\n  %up = or i1 %gt, %ti\n  %upi = zext i1 %up to i32\n  %nrm = add i32 %base, %upi\n"
  /* subnormal half: mantissa with the implicit bit, shifted right by 126 - e (14..24; clamped to 31 below 2^-25) */
  "  %e = lshr i32 %a, 23\n  %mm0 = and i32 %a, 8388607\n  %mm = or i32 %mm0, 8388608\n  %sh0 = sub i32 126, %e\n"
  "  %big = icmp ugt i32 %sh0, 31\n  %sh = select i1 %big, i32 31, i32 %sh0\n"
  "  %q = lshr i32 %mm, %sh\n  %one = shl i32 1, %sh\n  %msk = sub i32 %one, 1\n  %r2 = and i32 %mm, %msk\n  %hf = lshr i32 %one, 1\n"
  "  %sg = icmp ugt i32 %r2, %hf\n  %se = icmp eq i32 %r2, %hf\n  %q0 = and i32 %q, 1\n  %qo = icmp ne i32 %q0, 0\n"
  "  %st = and i1 %se, %qo\n  %su = or i1 %sg, %st\n  %sui = zext i1 %su to i32\n  %sub = add i32 %q, %sui\n"
  "  %isn = icmp ugt i32 %a, 2139095040\n  %ovf = icmp uge i32 %a, 1199566848\n  %isnorm = icmp uge i32 %a, 947912704\n"
  "  %v1 = select i1 %isnorm, i32 %nrm, i32 %sub\n  %v2 = select i1 %ovf, i32 31744, i32 %v1\n  %v3 = or i32 %v2, %s\n"
  "  %v4 = select i1 %isn, i32 32767, i32 %v3\n  %r = trunc i32 %v4 to i16\n  ret i16 %r\n}\n";
/* exact fp64 subset WITHOUT fp64 hardware (Iris Xe has none): f64 registers carry raw IEEE bits in i64. int32 -> f64,
   f64 -> f32 (RNE; NaN -> sign | 0x7fc00000 | top payload bits, measured), rcp.rn.f64 (NaN: input quieted, sign+payload kept, measured; restoring long division to 56 bits + sticky, RNE, denormal inputs
   and results, +-0 -> +-inf, +-inf -> +-0). llama.cpp pool2d: cvt.rn.f64.s32 -> rcp.rn.f64 -> cvt.rn.ftz.f32.f64. */
static const char F64_IR[] =
  "define internal spir_func i64 @bca_s32_to_f64(i32 %x) {\n"
  "entry:\n"
  "  %neg = icmp slt i32 %x, 0\n"
  "  %nx = sub i32 0, %x\n"
  "  %a32 = select i1 %neg, i32 %nx, i32 %x\n"
  "  %a = zext i32 %a32 to i64\n"
  "  %lz = call i64 @llvm.ctlz.i64(i64 %a, i1 false)\n"
  "  %m0 = shl i64 %a, %lz\n"
  "  %m1 = lshr i64 %m0, 11\n"
  "  %m = and i64 %m1, 4503599627370495\n"
  "  %e = sub i64 1086, %lz\n"
  "  %el = shl i64 %e, 52\n"
  "  %v0 = or i64 %el, %m\n"
  "  %sg = select i1 %neg, i64 -9223372036854775808, i64 0\n"
  "  %v1 = or i64 %v0, %sg\n"
  "  %z = icmp eq i32 %x, 0\n"
  "  %r = select i1 %z, i64 0, i64 %v1\n"
  "  ret i64 %r\n"
  "}\n"
  "define internal spir_func i32 @bca_f64_to_f32(i64 %u) {\n"
  "entry:\n"
  "  %s0 = lshr i64 %u, 32\n"
  "  %s1 = trunc i64 %s0 to i32\n"
  "  %s = and i32 %s1, -2147483648\n"
  "  %e0 = lshr i64 %u, 52\n"
  "  %e = and i64 %e0, 2047\n"
  "  %m = and i64 %u, 4503599627370495\n"
  "  %isnan0 = icmp eq i64 %e, 2047\n"
  "  %mnz = icmp ne i64 %m, 0\n"
  "  %isnan = and i1 %isnan0, %mnz\n"
  "  %isinf = and i1 %isnan0, true\n"
  "  %E = sub i64 %e, 896\n"
  "  %norm = icmp sge i64 %E, 1\n"
  "  %El = shl i64 %E, 23\n"
  "  %mh = lshr i64 %m, 29\n"
  "  %b0 = or i64 %El, %mh\n"
  "  %rem = and i64 %m, 536870911\n"
  "  %gt = icmp ugt i64 %rem, 268435456\n"
  "  %eq = icmp eq i64 %rem, 268435456\n"
  "  %o0 = and i64 %b0, 1\n"
  "  %od = icmp ne i64 %o0, 0\n"
  "  %ti = and i1 %eq, %od\n"
  "  %up = or i1 %gt, %ti\n"
  "  %upi = zext i1 %up to i64\n"
  "  %nr = add i64 %b0, %upi\n"
  "  %big = icmp uge i64 %nr, 2139095040\n"
  "  %nr2 = select i1 %big, i64 2139095040, i64 %nr\n"
  "  %M = or i64 %m, 4503599627370496\n"
  "  %sh0 = sub i64 30, %E\n"
  "  %shbig = icmp ugt i64 %sh0, 63\n"
  "  %sh = select i1 %shbig, i64 63, i64 %sh0\n"
  "  %q = lshr i64 %M, %sh\n"
  "  %one = shl i64 1, %sh\n"
  "  %msk = sub i64 %one, 1\n"
  "  %r2 = and i64 %M, %msk\n"
  "  %hf = lshr i64 %one, 1\n"
  "  %sg = icmp ugt i64 %r2, %hf\n"
  "  %se = icmp eq i64 %r2, %hf\n"
  "  %q0 = and i64 %q, 1\n"
  "  %qo = icmp ne i64 %q0, 0\n"
  "  %st = and i1 %se, %qo\n"
  "  %su = or i1 %sg, %st\n"
  "  %sui = zext i1 %su to i64\n"
  "  %sb0 = add i64 %q, %sui\n"
  "  %sb = select i1 %shbig, i64 0, i64 %sb0\n"
  "  %ez = icmp eq i64 %e, 0\n"
  "  %sb2 = select i1 %ez, i64 0, i64 %sb\n"
  "  %v0 = select i1 %norm, i64 %nr2, i64 %sb2\n"
  "  %v1 = select i1 %isinf, i64 2139095040, i64 %v0\n"
  "  %v = trunc i64 %v1 to i32\n"
  "  %vs = or i32 %v, %s\n"
  "  %nq0 = trunc i64 %mh to i32\n"
  "  %nq1 = or i32 %nq0, 2143289344\n"
  "  %nq = or i32 %nq1, %s\n"
  "  %r = select i1 %isnan, i32 %nq, i32 %vs\n"
  "  ret i32 %r\n"
  "}\n"
  "define internal spir_func i64 @bca_rcp_f64(i64 %u) {\n"
  "entry:\n"
  "  %sg = and i64 %u, -9223372036854775808\n"
  "  %e0 = lshr i64 %u, 52\n"
  "  %e = and i64 %e0, 2047\n"
  "  %m = and i64 %u, 4503599627370495\n"
  "  %ismax = icmp eq i64 %e, 2047\n"
  "  %mnz = icmp ne i64 %m, 0\n"
  "  %isnan = and i1 %ismax, %mnz\n"
  "  %mz = icmp eq i64 %m, 0\n"
  "  %isinf = and i1 %ismax, %mz\n"
  "  %ez = icmp eq i64 %e, 0\n"
  "  %iszero = and i1 %ez, %mz\n"
  "  %lz = call i64 @llvm.ctlz.i64(i64 %m, i1 false)\n"
  "  %k = sub i64 %lz, 11\n"
  "  %md = shl i64 %m, %k\n"
  "  %Mn = or i64 %m, 4503599627370496\n"
  "  %M = select i1 %ez, i64 %md, i64 %Mn\n"
  "  %E2n = sub i64 %e, 1023\n"
  "  %E2d = sub i64 -1022, %k\n"
  "  %E2 = select i1 %ez, i64 %E2d, i64 %E2n\n"
  "  %pow2 = icmp eq i64 %M, 4503599627370496\n"
  "  br label %loop\n"
  "loop:\n"
  "  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]\n"
  "  %R = phi i64 [ 4503599627370496, %entry ], [ %R2, %loop ]\n"
  "  %Q = phi i64 [ 0, %entry ], [ %Q2, %loop ]\n"
  "  %Rs = shl i64 %R, 1\n"
  "  %ge = icmp uge i64 %Rs, %M\n"
  "  %Rm = sub i64 %Rs, %M\n"
  "  %R2 = select i1 %ge, i64 %Rm, i64 %Rs\n"
  "  %bit = zext i1 %ge to i64\n"
  "  %Qs = shl i64 %Q, 1\n"
  "  %Q2 = or i64 %Qs, %bit\n"
  "  %i1 = add i64 %i, 1\n"
  "  %done = icmp eq i64 %i1, 56\n"
  "  br i1 %done, label %fin, label %loop\n"
  "fin:\n"
  "  %sticky = icmp ne i64 %R2, 0\n"
  "  %be = sub i64 1022, %E2\n"
  "  %bepos = icmp sgt i64 %be, 0\n"
  "  %mq = lshr i64 %Q2, 3\n"
  "  %g = and i64 %Q2, 4\n"
  "  %gb = icmp ne i64 %g, 0\n"
  "  %lo = and i64 %Q2, 3\n"
  "  %lonz = icmp ne i64 %lo, 0\n"
  "  %l0 = and i64 %mq, 1\n"
  "  %lodd = icmp ne i64 %l0, 0\n"
  "  %rs = or i1 %lonz, %sticky\n"
  "  %rso = or i1 %rs, %lodd\n"
  "  %up = and i1 %gb, %rso\n"
  "  %upi = zext i1 %up to i64\n"
  "  %mr = add i64 %mq, %upi\n"
  "  %carry = icmp eq i64 %mr, 9007199254740992\n"
  "  %mr2 = select i1 %carry, i64 4503599627370496, i64 %mr\n"
  "  %be2 = select i1 %carry, i64 1, i64 0\n"
  "  %bef = add i64 %be, %be2\n"
  "  %mfrac = and i64 %mr2, 4503599627370495\n"
  "  %bel = shl i64 %bef, 52\n"
  "  %nrm = or i64 %bel, %mfrac\n"
  "  %ovf = icmp sge i64 %bef, 2047\n"
  "  %nrm2 = select i1 %ovf, i64 9218868437227405312, i64 %nrm\n"
  "  %dsh0 = sub i64 4, %be\n"
  "  %dbig = icmp ugt i64 %dsh0, 63\n"
  "  %dsh = select i1 %dbig, i64 63, i64 %dsh0\n"
  "  %dq = lshr i64 %Q2, %dsh\n"
  "  %done1 = shl i64 1, %dsh\n"
  "  %dmsk = sub i64 %done1, 1\n"
  "  %drem = and i64 %Q2, %dmsk\n"
  "  %dhf = lshr i64 %done1, 1\n"
  "  %dgt = icmp ugt i64 %drem, %dhf\n"
  "  %deq = icmp eq i64 %drem, %dhf\n"
  "  %dexact = xor i1 %sticky, true\n"
  "  %deq2 = and i1 %deq, %dexact\n"
  "  %deqs = and i1 %deq, %sticky\n"
  "  %dq0 = and i64 %dq, 1\n"
  "  %dqo = icmp ne i64 %dq0, 0\n"
  "  %dti = and i1 %deq2, %dqo\n"
  "  %dup0 = or i1 %dgt, %deqs\n"
  "  %dup = or i1 %dup0, %dti\n"
  "  %dupi = zext i1 %dup to i64\n"
  "  %dsub0 = add i64 %dq, %dupi\n"
  "  %dsub = select i1 %dbig, i64 0, i64 %dsub0\n"
  "  %v0 = select i1 %bepos, i64 %nrm2, i64 %dsub\n"
  "  %pbe = sub i64 1023, %E2\n"
  "  %ppos = icmp sgt i64 %pbe, 0\n"
  "  %povf = icmp sge i64 %pbe, 2047\n"
  "  %pnrm0 = shl i64 %pbe, 52\n"
  "  %pnrm = select i1 %povf, i64 9218868437227405312, i64 %pnrm0\n"
  "  %psh = add i64 %pbe, 51\n"
  "  %pneg = icmp slt i64 %psh, 0\n"
  "  %psh2 = select i1 %pneg, i64 0, i64 %psh\n"
  "  %psub0 = shl i64 1, %psh2\n"
  "  %psub = select i1 %pneg, i64 0, i64 %psub0\n"
  "  %pv = select i1 %ppos, i64 %pnrm, i64 %psub\n"
  "  %v1 = select i1 %pow2, i64 %pv, i64 %v0\n"
  "  %v2 = or i64 %v1, %sg\n"
  "  %zr = or i64 %sg, 9218868437227405312\n"
  "  %v3 = select i1 %iszero, i64 %zr, i64 %v2\n"
  "  %v4 = select i1 %isinf, i64 %sg, i64 %v3\n"
  "  %qn = or i64 %u, 2251799813685248\n"
  "  %v5 = select i1 %isnan, i64 %qn, i64 %v4\n"
  "  ret i64 %v5\n"
  "}\n"
  "\n"
  ;
/* half (low/high 16 bits of an i32) -> float */
static int tc_h2f(ctx *c, int v32, int hi) {
  int s = hi ? tc_opi(c, "lshr", v32, 16) : v32;
  int t16 = c->tmp++, h = c->tmp++, f = c->tmp++;
  sb_put(&c->out, "  %%t%d = trunc i32 %%t%d to i16\n  %%t%d = bitcast i16 %%t%d to half\n  %%t%d = fpext half %%t%d to float\n",
         t16, s, h, t16, f, h);
  return f;
}
static int tc_f2h16(ctx *c, int f) {                     /* float -> half bits (zext to i32) */
  int h = c->tmp++, b = c->tmp++, z = c->tmp++;
  sb_put(&c->out, "  %%t%d = fptrunc float %%t%d to half\n  %%t%d = bitcast half %%t%d to i16\n  %%t%d = zext i16 %%t%d to i32\n",
         h, f, b, h, z, b);
  return z;
}
/* operand groups of a vector instruction: "{a, b}, {c}, [addr]" -> groups of register names */
static int tc_groups(char tok[][TOKLEN], int ntok, char g[6][8][TOKLEN], int *cnt, char *addr) {
  int ng = -1, open = 0;
  addr[0] = 0;
  for (int k = 1; k < ntok; k++) {
    char *s = tok[k];
    if (strchr(s, '[')) { snprintf(addr, TOKLEN, "%s", s); continue; }
    if (*s == '{') { if (ng >= 5) return -1; ng++; cnt[ng] = 0; open = 1; while (*s == '{') s++; }
    else if (!open) { if (ng >= 5) return -1; ng++; cnt[ng] = 0; }
    char v[TOKLEN]; snprintf(v, sizeof v, "%s", s);
    char *e = strchr(v, '}'); if (e) { *e = 0; open = 0; }
    if (v[0] && cnt[ng] < 8) snprintf(g[ng][cnt[ng]++], TOKLEN, "%s", v);
  }
  return ng + 1;
}


/* ---- outlined tensor-core helpers -------------------------------------------------------------------------- */
enum { TC_MMA_S8 = 0, TC_MMA_F32 = 1, TC_MMA_F16 = 2, TC_MOVM = 3, TC_LDM_BASE = 4 };   /* LDM: 4 + {x1,x2,x4} + 3*trans */
static int tc_define(ctx *c, int kind) {
  if (c->tc_defined & (1u << kind)) return 0;
  c->tc_defined |= 1u << kind;
  sbuf body = c->out; c->out = c->helpers;                       /* emit into the helper buffer */
  int lane, gid, tig;
#define ARG(name, ty) ({ int _v = c->tmp++; sb_put(&c->out, "  %%t%d = %s %s %%" name ", %s\n", _v, \
    !strcmp(ty, "float") ? "fadd" : "add", ty, !strcmp(ty, "float") ? "0.0" : "0"); _v; })
  if (kind == TC_MMA_S8) {
    sb_put(&c->out, "define internal spir_func <2 x i32> @__bca_tc%d(i32 %%A, i32 %%B, i32 %%C0, i32 %%C1) #0 {\nentry:\n", kind);
    int A = ARG("A", "i32"), B = ARG("B", "i32"), Cc[2] = { ARG("C0", "i32"), ARG("C1", "i32") };
    lane = tc_lane(c); gid = tc_opi(c, "lshr", lane, 2); tig = tc_opi(c, "and", lane, 3);
    int d[2];
    for (int i = 0; i < 2; i++) {
      int acc = Cc[i], n = tc_opi(c, "add", tc_opi(c, "shl", tig, 1), i);
      for (int p = 0; p < 4; p++) {
        int a = tc_shfl(c, A, tc_opi(c, "add", tc_opi(c, "shl", gid, 2), p));
        int b = tc_shfl(c, B, tc_opi(c, "add", tc_opi(c, "shl", n, 2), p));
        for (int q = 0; q < 4; q++) {
          int ab = tc_opi(c, "ashr", tc_opi(c, "shl", a, 24 - 8 * q), 24), bb = tc_opi(c, "ashr", tc_opi(c, "shl", b, 24 - 8 * q), 24);
          acc = tc_op(c, "add", acc, tc_op(c, "mul", ab, bb));
        }
      }
      d[i] = acc;
    }
    int v0 = c->tmp++, v1 = c->tmp++;
    sb_put(&c->out, "  %%t%d = insertelement <2 x i32> undef, i32 %%t%d, i32 0\n  %%t%d = insertelement <2 x i32> %%t%d, i32 %%t%d, i32 1\n"
           "  ret <2 x i32> %%t%d\n}\n\n", v0, d[0], v1, v0, d[1], v1);
  } else if (kind == TC_MMA_F32 || kind == TC_MMA_F16) {
    int f16 = kind == TC_MMA_F16;
    if (f16) sb_put(&c->out, "define internal spir_func <2 x i32> @__bca_tc%d(i32 %%A0, i32 %%A1, i32 %%B0, i32 %%C0, i32 %%C1) #0 {\nentry:\n", kind);
    else sb_put(&c->out, "define internal spir_func <4 x float> @__bca_tc%d(i32 %%A0, i32 %%A1, i32 %%B0, float %%C0, float %%C1, float %%C2, float %%C3) #0 {\nentry:\n", kind);
    int A0 = ARG("A0", "i32"), A1 = ARG("A1", "i32"), B0 = ARG("B0", "i32"), accs[4];
    if (f16) { int c0 = ARG("C0", "i32"), c1 = ARG("C1", "i32");
      accs[0] = tc_h2f(c, c0, 0); accs[1] = tc_h2f(c, c0, 1); accs[2] = tc_h2f(c, c1, 0); accs[3] = tc_h2f(c, c1, 1); }
    else { accs[0] = ARG("C0", "float"); accs[1] = ARG("C1", "float"); accs[2] = ARG("C2", "float"); accs[3] = ARG("C3", "float"); }
    lane = tc_lane(c); gid = tc_opi(c, "lshr", lane, 2); tig = tc_opi(c, "and", lane, 3);
    for (int p = 0; p < 4; p++) {
      int src = tc_opi(c, "add", tc_opi(c, "shl", gid, 2), p);
      int a0 = tc_shfl(c, A0, src), a1 = tc_shfl(c, A1, src);
      for (int e = 0; e < 4; e++) {
        int n = tc_opi(c, "add", tc_opi(c, "shl", tig, 1), e % 2);
        int b = tc_shfl(c, B0, tc_opi(c, "add", tc_opi(c, "shl", n, 2), p));
        int ar = e < 2 ? a0 : a1;
        for (int q = 0; q < 2; q++) {
          int x = tc_h2f(c, ar, q), y = tc_h2f(c, b, q), m = c->tmp++, s2 = c->tmp++;
          sb_put(&c->out, "  %%t%d = fmul float %%t%d, %%t%d\n  %%t%d = fadd float %%t%d, %%t%d\n", m, x, y, s2, accs[e], m);
          accs[e] = s2;
        }
      }
    }
    if (f16) {
      int w[2];
      for (int r = 0; r < 2; r++) { int lo = tc_f2h16(c, accs[2 * r]), hi = tc_f2h16(c, accs[2 * r + 1]); w[r] = tc_op(c, "or", lo, tc_opi(c, "shl", hi, 16)); }
      int v0 = c->tmp++, v1 = c->tmp++;
      sb_put(&c->out, "  %%t%d = insertelement <2 x i32> undef, i32 %%t%d, i32 0\n  %%t%d = insertelement <2 x i32> %%t%d, i32 %%t%d, i32 1\n"
             "  ret <2 x i32> %%t%d\n}\n\n", v0, w[0], v1, v0, w[1], v1);
    } else {
      int v = c->tmp++; sb_put(&c->out, "  %%t%d = insertelement <4 x float> undef, float %%t%d, i32 0\n", v, accs[0]);
      for (int k = 1; k < 4; k++) { int v2 = c->tmp++; sb_put(&c->out, "  %%t%d = insertelement <4 x float> %%t%d, float %%t%d, i32 %d\n", v2, v, accs[k], k); v = v2; }
      sb_put(&c->out, "  ret <4 x float> %%t%d\n}\n\n", v);
    }
  } else if (kind == TC_MOVM) {
    sb_put(&c->out, "define internal spir_func i32 @__bca_tc%d(i32 %%M) #0 {\nentry:\n", kind);
    int M = ARG("M", "i32");
    lane = tc_lane(c); gid = tc_opi(c, "lshr", lane, 2); tig = tc_opi(c, "and", lane, 3);
    int parts[2], gh = tc_opi(c, "lshr", gid, 1), gl = tc_opi(c, "and", gid, 1), sh = tc_opi(c, "shl", gl, 4);
    for (int q = 0; q < 2; q++) {
      int R = tc_opi(c, "add", tc_opi(c, "shl", tig, 1), q);
      int v = tc_shfl(c, M, tc_op(c, "add", tc_opi(c, "shl", R, 2), gh));
      parts[q] = tc_opi(c, "and", tc_op(c, "lshr", v, sh), 65535);
    }
    sb_put(&c->out, "  ret i32 %%t%d\n}\n\n", tc_op(c, "or", parts[0], tc_opi(c, "shl", parts[1], 16)));
  } else {
    int idx = kind - TC_LDM_BASE, trans = idx >= 3, nm = (idx % 3) == 2 ? 4 : (idx % 3) == 1 ? 2 : 1;
    const char *rty = nm == 4 ? "<4 x i32>" : nm == 2 ? "<2 x i32>" : "i32";
    sb_put(&c->out, "define internal spir_func %s @__bca_tc%d(i64 %%P) #0 {\nentry:\n", rty, kind);
    int ad = ARG("P", "i64");
    lane = tc_lane(c); gid = tc_opi(c, "lshr", lane, 2); tig = tc_opi(c, "and", lane, 3);
    int lo = c->tmp++, his = c->tmp++, hi = c->tmp++;
    sb_put(&c->out, "  %%t%d = trunc i64 %%t%d to i32\n  %%t%d = lshr i64 %%t%d, 32\n  %%t%d = trunc i64 %%t%d to i32\n", lo, ad, his, ad, hi, his);
    int vals[4];
    for (int j = 0; j < nm; j++) {
      int nparts = trans ? 2 : 1, parts[2];
      for (int q = 0; q < nparts; q++) {
        int src = trans ? tc_opi(c, "add", tc_opi(c, "add", tc_opi(c, "shl", tig, 1), q), 8 * j) : tc_opi(c, "add", gid, 8 * j);
        int L = tc_shfl(c, lo, src), H = tc_shfl(c, hi, src);
        int l64 = c->tmp++, h64 = c->tmp++, sh2 = c->tmp++, a64 = c->tmp++, o64 = c->tmp++, bo = c->tmp++, fa = c->tmp++, pp = c->tmp++, v = c->tmp++;
        sb_put(&c->out, "  %%t%d = zext i32 %%t%d to i64\n  %%t%d = zext i32 %%t%d to i64\n  %%t%d = shl i64 %%t%d, 32\n"
               "  %%t%d = or i64 %%t%d, %%t%d\n  %%t%d = zext i32 %%t%d to i64\n  %%t%d = shl i64 %%t%d, %d\n  %%t%d = add i64 %%t%d, %%t%d\n"
               "  %%t%d = inttoptr i64 %%t%d to ptr addrspace(4)\n",
               l64, L, h64, H, sh2, h64, a64, sh2, l64, o64, trans ? gid : tig, bo, o64, trans ? 1 : 2, fa, a64, bo, pp, fa);
        if (trans) { int z = c->tmp++;
          sb_put(&c->out, "  %%t%d = load i16, ptr addrspace(4) %%t%d, align 2\n  %%t%d = zext i16 %%t%d to i32\n", v, pp, z, v); parts[q] = z; }
        else { sb_put(&c->out, "  %%t%d = load i32, ptr addrspace(4) %%t%d, align 4\n", v, pp); parts[q] = v; }
      }
      vals[j] = trans ? tc_op(c, "or", parts[0], tc_opi(c, "shl", parts[1], 16)) : parts[0];
    }
    if (nm == 1) sb_put(&c->out, "  ret i32 %%t%d\n}\n\n", vals[0]);
    else {
      int v = c->tmp++; sb_put(&c->out, "  %%t%d = insertelement %s undef, i32 %%t%d, i32 0\n", v, rty, vals[0]);
      for (int k = 1; k < nm; k++) { int v2 = c->tmp++; sb_put(&c->out, "  %%t%d = insertelement %s %%t%d, i32 %%t%d, i32 %d\n", v2, rty, v, vals[k], k); v = v2; }
      sb_put(&c->out, "  ret %s %%t%d\n}\n\n", rty, v);
    }
  }
#undef ARG
  c->helpers = c->out; c->out = body;                            /* back to the kernel body */
  return 0;
}

/* ---- statement executor ---------------------------------------------------------
   ops[0] is the opcode; ops[1..] are its operands (comma/space split).
   returns 0 ok, 1 terminator emitted, 2 hard-fail (c->fail set). */
static int exec_stmt_core(ctx *c, char tok[][TOKLEN], int ntok) {
  const char *op = tok[0];
  const char *o1 = ntok > 1 ? tok[1] : "";
  const char *o2 = ntok > 2 ? tok[2] : "";
  const char *o3 = ntok > 3 ? tok[3] : "";
  const char *o4 = ntok > 4 ? tok[4] : "";
#define CK(x) do { if ((x) < 0) return 2; } while (0)

  /* ---- parameter loads ----------------------------------------------------- */
  if (!strncmp(op, "ld.param.", 9) && o2[0] == '[') {
    char base[TOKLEN]; long long poff = 0;
    if (split_addr(o2, base, sizeof base, &poff)) { snprintf(c->fail, sizeof(c->fail), "ld.param from %s", o2); return 2; }
    int pi = -1;
    for (int i = 0; i < c->nparams; i++) if (!strcmp(base, c->params[i].name)) pi = i;
    if (pi < 0 && c->after_vprintf) {          /* vprintf's return value: printf output is not reproduced -> 0 */
      const char *ty0 = op_type(op);
      if (!ty0) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
      int z = c->tmp++; sb_put(&c->out, "  %%t%d = add %s 0, 0\n", z, ty0);
      CK(put_val(c, o1, ty0, z));
      return 0;
    }
    if (pi < 0) { snprintf(c->fail, sizeof(c->fail), "ld.param from %s", o2); return 2; }
    const char *sfx = strrchr(op, '.') + 1;
    const char *mt = mem_type(sfx);
    if (!mt || strstr(op, ".v")) goto generic_mem;                   /* vectors: the generic memory path */
    if (c->params[pi].byval) {
      int g = c->tmp++, v = c->tmp++;
      int al = tybits(mt) < 0 ? -tybits(mt) / 8 : tybits(mt) / 8; if (al < 1) al = 1;
      sb_put(&c->out, "  %%t%d = getelementptr i8, ptr %%%s, i64 %lld\n", g, c->params[pi].name, poff);
      sb_put(&c->out, "  %%t%d = load %s, ptr %%t%d, align %d\n", v, mt, g, al);
      const char *dt = slot_type_of(c, o1);
      if (dt && tybits(mt) > 1 && tybits(dt) > tybits(mt) && sfx[0] == 's') {   /* ld.param.s8/.s16 into a wider reg */
        int w = c->tmp++; sb_put(&c->out, "  %%t%d = sext %s %%t%d to %s\n", w, mt, v, dt); v = w; mt = dt;
      }
      CK(put_val(c, o1, mt, v));
      return 0;
    }
    if (poff) { snprintf(c->fail, sizeof(c->fail), "ld.param offset %lld into scalar param %s", poff, base); return 2; }
    if (!c->params[pi].is_ptr && strcmp(c->params[pi].lty, "float") && strcmp(c->params[pi].lty, "i32")) {
      int v = c->tmp++;
      if (tybits(c->params[pi].lty) < 0) sb_put(&c->out, "  %%t%d = fadd %s %%%s, 0.0\n", v, c->params[pi].lty, c->params[pi].name);
      else sb_put(&c->out, "  %%t%d = add %s %%%s, 0\n", v, c->params[pi].lty, c->params[pi].name);
      CK(put_val(c, o1, c->params[pi].lty, v));
      return 0;
    }
    char bare[TOKLEN]; snprintf(bare, sizeof bare, "[%.500s]", base);
    o2 = bare;
    pi = param_index(c, o2);
    const char *ty = op_type(op);
    if (!ty) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
    int v = c->tmp++;
    if (c->params[pi].is_ptr) {
      if (strcmp(ty, "i64")) { snprintf(c->fail, sizeof(c->fail), "pointer param %s loaded as %s", o2, ty); return 2; }
      sb_put(&c->out, "  %%t%d = ptrtoint ptr addrspace(1) %%%s to i64\n", v, c->params[pi].name);
    } else if (c->params[pi].ptype == 'f') {
      if (strcmp(ty, "float")) { snprintf(c->fail, sizeof(c->fail), "param type mismatch %s", o2); return 2; }
      sb_put(&c->out, "  %%t%d = fadd float %%%s, 0.0\n", v, c->params[pi].name);
    } else {
      if (strcmp(ty, "i32")) { snprintf(c->fail, sizeof(c->fail), "param type mismatch %s", o2); return 2; }
      sb_put(&c->out, "  %%t%d = add i32 %%%s, 0\n", v, c->params[pi].name);
    }
    CK(put_val(c, o1, ty, v));
    return 0;
  }

  /* ---- packed vector moves: mov.bW d, {a, b[, ...]}  /  mov.bW {a, b[, ...]}, s ------------------------- */
  if (!strncmp(op, "mov.b", 5) && ntok >= 4 && (strchr(o1, '{') || strchr(o2, '{'))) {
    const char *ty = op_type(op);
    if (!ty) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
    int W = tybits(ty), unpack = strchr(o1, '{') != NULL;
    char el[4][TOKLEN]; int ne = 0;
    for (int k = unpack ? 1 : 2; k < (unpack ? ntok - 1 : ntok) && ne < 4; k++) {
      char *s = tok[k]; while (*s == '{') s++;
      snprintf(el[ne], TOKLEN, "%s", s); char *e = strchr(el[ne], '}'); if (e) *e = 0;
      if (el[ne][0]) ne++;
    }
    if (ne != 2 && ne != 4) { snprintf(c->fail, sizeof(c->fail), "vector mov with %d elements", ne); return 2; }
    int ew = W / ne; char ety[8]; snprintf(ety, sizeof ety, "i%d", ew);
    if (unpack) {
      int s = get_val(c, tok[ntok - 1], ty); CK(s);
      for (int k = 0; k < ne; k++) {
        if (!strcmp(el[k], "_")) continue;
        int sh = c->tmp++, tr = c->tmp++;
        sb_put(&c->out, "  %%t%d = lshr %s %%t%d, %d\n  %%t%d = trunc %s %%t%d to %s\n", sh, ty, s, k * ew, tr, ty, sh, ety);
        CK(put_val(c, el[k], ety, tr));
      }
    } else {
      int acc = c->tmp++; sb_put(&c->out, "  %%t%d = add %s 0, 0\n", acc, ty);
      for (int k = 0; k < ne; k++) {
        int v = get_val(c, el[k], ety); CK(v);
        int z = c->tmp++, sh = c->tmp++, o = c->tmp++;
        sb_put(&c->out, "  %%t%d = zext %s %%t%d to %s\n  %%t%d = shl %s %%t%d, %d\n  %%t%d = or %s %%t%d, %%t%d\n",
               z, ety, v, ty, sh, ty, z, k * ew, o, ty, acc, sh);
        acc = o;
      }
      CK(put_val(c, o1, ty, acc));
    }
    return 0;
  }

  /* ---- moves --------------------------------------------------------------- */
  if (!strncmp(op, "mov.", 4)) {
    const char *ty = op_type(op);
    if (!ty) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
    int v = special_reg(c, o2);
    if (v == -2) v = get_val(c, o2, ty); else if (strcmp(ty, "i32")) { snprintf(c->fail, sizeof(c->fail), "special register into %s", op); return 2; }
    CK(v);
    CK(put_val(c, o1, ty, v));
    {
      const char *sym = NULL;
      for (int i = 0; i < c->ngdata; i++) if (!strcmp(c->gdata[i].name, o2)) sym = o2;
      regsym_set(c, o1, sym);
    }
    return 0;
  }

  /* ---- integer arithmetic ---------------------------------------------------- */
  if (!strcmp(op, "mad.lo.s32") || !strcmp(op, "mad.lo.u32")) {
    int a = get_val(c, o2, "i32"); CK(a);
    int b = get_val(c, o3, "i32"); CK(b);
    int m = c->tmp++; sb_put(&c->out, "  %%t%d = mul i32 %%t%d, %%t%d\n", m, a, b);
    int cc = get_val(c, o4, "i32"); CK(cc);
    int r = c->tmp++; sb_put(&c->out, "  %%t%d = add i32 %%t%d, %%t%d\n", r, m, cc);
    CK(put_val(c, o1, "i32", r));
    return 0;
  }
  if (!strcmp(op, "mul.wide.s32") || !strcmp(op, "mul.wide.u32")) {
    const char *ext = op[9] == 's' ? "sext" : "zext";
    int a = get_val(c, o2, "i32"); CK(a);
    int b = get_val(c, o3, "i32"); CK(b);
    int wa = c->tmp++; sb_put(&c->out, "  %%t%d = %s i32 %%t%d to i64\n", wa, ext, a);
    int wb = c->tmp++; sb_put(&c->out, "  %%t%d = %s i32 %%t%d to i64\n", wb, ext, b);
    int r = c->tmp++; sb_put(&c->out, "  %%t%d = mul i64 %%t%d, %%t%d\n", r, wa, wb);
    CK(put_val(c, o1, "i64", r));
    return 0;
  }
  {
    static const struct { const char *ptx, *llvm; } bin[] = {
      { "add.s32", "add" }, { "add.u32", "add" }, { "sub.s32", "sub" }, { "sub.u32", "sub" },
      { "mul.lo.s32", "mul" }, { "mul.lo.u32", "mul" },
      { "add.s64", "add" }, { "add.u64", "add" }, { "sub.s64", "sub" }, { "sub.u64", "sub" },
      { "and.b32", "and" }, { "or.b32", "or" }, { "xor.b32", "xor" },
      { "shl.b32", "shl" }, { "shr.u32", "lshr" }, { "shr.b32", "lshr" }, { "shr.s32", "ashr" },
      { "and.b64", "and" }, { "or.b64", "or" }, { "shl.b64", "shl" }, { "shr.u64", "lshr" },
      { "div.u32", "udiv" }, { "div.s32", "sdiv" }, { "rem.u32", "urem" }, { "rem.s32", "srem" },
      { "add.f32", "fadd" }, { "sub.f32", "fsub" }, { "mul.f32", "fmul" },
      { "add.rn.f32", "fadd" }, { "sub.rn.f32", "fsub" }, { "mul.rn.f32", "fmul" },
      { "mul.lo.s64", "mul" }, { "mul.lo.u64", "mul" }, { "xor.b64", "xor" }, { "shr.s64", "ashr" },
      { "and.b16", "and" }, { "or.b16", "or" }, { "xor.b16", "xor" }, { "add.s16", "add" }, { "add.u16", "add" },
      { "div.u64", "udiv" }, { "div.s64", "sdiv" }, { "rem.u64", "urem" }, { "rem.s64", "srem" },
      { "and.pred", "and" }, { "or.pred", "or" }, { "xor.pred", "xor" }, { "and.b64", "and" },
      { "shl.b16", "shl" }, { "shr.u16", "lshr" }, { "shr.s16", "ashr" }, { "shr.b16", "lshr" }, { "sub.s16", "sub" },
    };
    for (size_t i = 0; i < sizeof bin / sizeof bin[0]; i++) {
      if (strcmp(op, bin[i].ptx)) continue;
      const char *ty = op_type(op);
      int a = get_val(c, o2, ty); CK(a);
      int b = get_val(c, o3, ty); CK(b);
      int r = c->tmp++;
      sb_put(&c->out, "  %%t%d = %s %s %%t%d, %%t%d\n", r, bin[i].llvm, ty, a, b);
      if (!strcmp(ty, "float")) r = nan_canon(c, r);
      CK(put_val(c, o1, ty, r));
      return 0;
    }
  }
  if (!strcmp(op, "bfi.b32")) {
    /* bfi.b32 d, a, b, pos, len: insert a[len-1:0] into b at pos (pos/len use their low 8 bits) */
    if (ntok < 6) { snprintf(c->fail, sizeof(c->fail), "bfi.b32 operand count"); return 2; }
    int a = get_val(c, o2, "i32"); CK(a);
    int b = get_val(c, o3, "i32"); CK(b);
    int ps = get_val(c, o4, "i32"); CK(ps);
    int ln = get_val(c, tok[5], "i32"); CK(ln);
    int t = c->tmp;
    sb_put(&c->out, "  %%t%d = and i32 %%t%d, 255\n", t, ps);
    sb_put(&c->out, "  %%t%d = and i32 %%t%d, 255\n", t + 1, ln);
    sb_put(&c->out, "  %%t%d = zext i32 %%t%d to i64\n", t + 2, t);
    sb_put(&c->out, "  %%t%d = zext i32 %%t%d to i64\n", t + 3, t + 1);
    sb_put(&c->out, "  %%t%d = shl i64 1, %%t%d\n", t + 4, t + 3);
    sb_put(&c->out, "  %%t%d = sub i64 %%t%d, 1\n", t + 5, t + 4);                    /* (1<<len)-1 */
    sb_put(&c->out, "  %%t%d = shl i64 %%t%d, %%t%d\n", t + 6, t + 5, t + 2);         /* mask << pos */
    sb_put(&c->out, "  %%t%d = trunc i64 %%t%d to i32\n", t + 7, t + 6);              /* mask */
    sb_put(&c->out, "  %%t%d = zext i32 %%t%d to i64\n", t + 8, a);
    sb_put(&c->out, "  %%t%d = shl i64 %%t%d, %%t%d\n", t + 9, t + 8, t + 2);
    sb_put(&c->out, "  %%t%d = trunc i64 %%t%d to i32\n", t + 10, t + 9);             /* a << pos */
    sb_put(&c->out, "  %%t%d = and i32 %%t%d, %%t%d\n", t + 11, t + 10, t + 7);
    sb_put(&c->out, "  %%t%d = xor i32 %%t%d, -1\n", t + 12, t + 7);
    sb_put(&c->out, "  %%t%d = and i32 %%t%d, %%t%d\n", t + 13, b, t + 12);
    sb_put(&c->out, "  %%t%d = or i32 %%t%d, %%t%d\n", t + 14, t + 13, t + 11);
    c->tmp = t + 15;
    CK(put_val(c, o1, "i32", t + 14));
    return 0;
  }
  if (!strcmp(op, "bfi.b64")) {
    /* bfi.b64 d, a, b, pos, len (pos/len low 8 bits): SPIR-V has no i128, so clamp shifts and select edge cases */
    if (ntok < 6) { snprintf(c->fail, sizeof(c->fail), "bfi.b64 operand count"); return 2; }
    int a = get_val(c, o2, "i64"); CK(a);
    int b = get_val(c, o3, "i64"); CK(b);
    int ps = get_val(c, o4, "i32"); CK(ps);
    int ln = get_val(c, tok[5], "i32"); CK(ln);
    int t0 = c->tmp; c->tmp += 20;
    sb_put(&c->out, "  %%t%d = and i32 %%t%d, 255\n  %%t%d = and i32 %%t%d, 255\n  %%t%d = zext i32 %%t%d to i64\n"
           "  %%t%d = zext i32 %%t%d to i64\n", t0, ps, t0 + 1, ln, t0 + 2, t0, t0 + 3, t0 + 1);
    /* mask = len >= 64 ? ~0 : (1 << len) - 1 ; shift amounts clamped to 63 before use */
    sb_put(&c->out, "  %%t%d = icmp uge i64 %%t%d, 64\n  %%t%d = select i1 %%t%d, i64 0, i64 %%t%d\n  %%t%d = shl i64 1, %%t%d\n"
           "  %%t%d = sub i64 %%t%d, 1\n  %%t%d = select i1 %%t%d, i64 -1, i64 %%t%d\n",
           t0 + 4, t0 + 3, t0 + 5, t0 + 4, t0 + 3, t0 + 6, t0 + 5, t0 + 7, t0 + 6, t0 + 8, t0 + 4, t0 + 7);
    sb_put(&c->out, "  %%t%d = icmp uge i64 %%t%d, 64\n  %%t%d = select i1 %%t%d, i64 0, i64 %%t%d\n"
           "  %%t%d = shl i64 %%t%d, %%t%d\n  %%t%d = select i1 %%t%d, i64 0, i64 %%t%d\n"
           "  %%t%d = and i64 %%t%d, %%t%d\n  %%t%d = shl i64 %%t%d, %%t%d\n  %%t%d = select i1 %%t%d, i64 0, i64 %%t%d\n",
           t0 + 9, t0 + 2, t0 + 10, t0 + 9, t0 + 2, t0 + 11, t0 + 8, t0 + 10, t0 + 12, t0 + 9, t0 + 11,
           t0 + 13, a, t0 + 8, t0 + 14, t0 + 13, t0 + 10, t0 + 15, t0 + 9, t0 + 14);
    sb_put(&c->out, "  %%t%d = xor i64 %%t%d, -1\n  %%t%d = and i64 %%t%d, %%t%d\n  %%t%d = or i64 %%t%d, %%t%d\n",
           t0 + 16, t0 + 12, t0 + 17, b, t0 + 16, t0 + 18, t0 + 17, t0 + 15);
    CK(put_val(c, o1, "i64", t0 + 18));
    return 0;
  }
  if (!strcmp(op, "fma.rn.f32") || !strcmp(op, "mad.f32") || !strcmp(op, "mad.rn.f32")) {
    int a = get_val(c, o2, "float"); CK(a);
    int b = get_val(c, o3, "float"); CK(b);
    int cc = get_val(c, o4, "float"); CK(cc);
    int r = c->tmp++; c->uses_fma = 1;
    sb_put(&c->out, "  %%t%d = call float @llvm.fma.f32(float %%t%d, float %%t%d, float %%t%d)\n", r, a, b, cc);
    r = nan_canon(c, r);
    CK(put_val(c, o1, "float", r));
    return 0;
  }

  /* ---- conversions: cvt[.rnd][.ftz?][.sat?].dtype.stype ------------------------------------------- */
  if (!strncmp(op, "cvt.", 4)) {
    char opc[TOKLEN]; snprintf(opc, sizeof opc, "%.500s", op);
    char *parts[8]; int np = 0;
    for (char *s = strtok(opc, "."); s && np < 8; s = strtok(NULL, ".")) parts[np++] = s;
    if (np < 3) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
    const char *ds = parts[np - 2], *ss = parts[np - 1], *rnd = NULL;
    for (int k = 1; k < np - 2; k++) {
      if (!strcmp(parts[k], "rn") || !strcmp(parts[k], "rz") || !strcmp(parts[k], "rm") || !strcmp(parts[k], "rp") ||
          !strcmp(parts[k], "rni") || !strcmp(parts[k], "rzi") || !strcmp(parts[k], "rmi") || !strcmp(parts[k], "rpi")) rnd = parts[k];
      else { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }   /* .ftz/.sat: not yet */
    }
    if (!strcmp(ds, "f64") && !strcmp(ss, "s32") && (!rnd || !strcmp(rnd, "rn"))) {   /* int32 -> f64, exact */
      int x = get_val(c, o2, "i32"); CK(x);
      int r = c->tmp++; c->uses_f64h = 1; c->uses_intr |= 1u << 9;
      sb_put(&c->out, "  %%t%d = call spir_func i64 @bca_s32_to_f64(i32 %%t%d)\n", r, x);
      CK(put_val(c, o1, "i64", r));
      return 0;
    }
    if (!strcmp(ds, "f32") && !strcmp(ss, "f64") && (!rnd || !strcmp(rnd, "rn"))) {   /* f64 -> f32 (RNE; .ftz flushes) */
      int x = get_val(c, o2, "i64"); CK(x);
      int r = c->tmp++; c->uses_f64h = 1; c->uses_intr |= 1u << 9;
      sb_put(&c->out, "  %%t%d = call spir_func i32 @bca_f64_to_f32(i64 %%t%d)\n", r, x);
      if (c->ftz) {                                          /* subnormal result -> sign-preserving zero */
        int e = c->tmp++, z = c->tmp++, sg = c->tmp++, f = c->tmp++;
        sb_put(&c->out, "  %%t%d = and i32 %%t%d, 2139095040\n  %%t%d = icmp eq i32 %%t%d, 0\n  %%t%d = and i32 %%t%d, -2147483648\n"
               "  %%t%d = select i1 %%t%d, i32 %%t%d, i32 %%t%d\n", e, r, z, e, sg, r, f, z, sg, r);
        r = f;
      }
      int fl = c->tmp++; sb_put(&c->out, "  %%t%d = bitcast i32 %%t%d to float\n", fl, r);
      CK(put_val(c, o1, "float", fl));
      return 0;
    }
    if (!strcmp(ds, "f64") || !strcmp(ss, "f64")) {
      if (strcmp(ds, "f64") || strcmp(ss, "f32") || rnd) {
        snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s (fp64 arithmetic; target has no fp64)", op); return 2;
      }
      /* exact f32 -> f64 widening in integer bits: rebias exponent, shift mantissa; subnormals normalised; inf/nan */
      int x = get_val(c, o2, "i32"); CK(x);
      int t0 = c->tmp; c->tmp += 30; c->uses_fma |= 4;
      sb_put(&c->out, "  %%t%d = lshr i32 %%t%d, 31\n  %%t%d = lshr i32 %%t%d, 23\n  %%t%d = and i32 %%t%d, 255\n"
             "  %%t%d = and i32 %%t%d, 8388607\n", t0, x, t0 + 1, x, t0 + 2, t0 + 1, t0 + 3, x);
      sb_put(&c->out, "  %%t%d = call i32 @llvm.ctlz.i32(i32 %%t%d, i1 false)\n  %%t%d = sub i32 %%t%d, 8\n"
             "  %%t%d = shl i32 %%t%d, %%t%d\n  %%t%d = and i32 %%t%d, 8388607\n  %%t%d = sub i32 905, %%t%d\n",
             t0 + 4, t0 + 3, t0 + 5, t0 + 4, t0 + 6, t0 + 3, t0 + 5, t0 + 7, t0 + 6, t0 + 8, t0 + 4);
      sb_put(&c->out, "  %%t%d = add i32 %%t%d, 896\n  %%t%d = icmp eq i32 %%t%d, 255\n  %%t%d = icmp eq i32 %%t%d, 0\n"
             "  %%t%d = icmp eq i32 %%t%d, 0\n", t0 + 9, t0 + 2, t0 + 10, t0 + 2, t0 + 11, t0 + 2, t0 + 12, t0 + 3);
      /* exponent: e==255 -> 2047; e==0 -> (m==0 ? 0 : 905-lz); else e+896.  mantissa: e==0&&m!=0 -> normalised */
      sb_put(&c->out, "  %%t%d = select i1 %%t%d, i32 0, i32 %%t%d\n  %%t%d = select i1 %%t%d, i32 %%t%d, i32 %%t%d\n"
             "  %%t%d = select i1 %%t%d, i32 2047, i32 %%t%d\n",
             t0 + 13, t0 + 12, t0 + 8, t0 + 14, t0 + 11, t0 + 13, t0 + 9, t0 + 15, t0 + 10, t0 + 14);
      sb_put(&c->out, "  %%t%d = select i1 %%t%d, i32 %%t%d, i32 %%t%d\n", t0 + 16, t0 + 11, t0 + 7, t0 + 3);
      sb_put(&c->out, "  %%t%d = zext i32 %%t%d to i64\n  %%t%d = shl i64 %%t%d, 63\n  %%t%d = zext i32 %%t%d to i64\n"
             "  %%t%d = shl i64 %%t%d, 52\n  %%t%d = zext i32 %%t%d to i64\n  %%t%d = shl i64 %%t%d, 29\n",
             t0 + 17, t0, t0 + 18, t0 + 17, t0 + 19, t0 + 15, t0 + 20, t0 + 19, t0 + 21, t0 + 16, t0 + 22, t0 + 21);
      sb_put(&c->out, "  %%t%d = or i64 %%t%d, %%t%d\n  %%t%d = or i64 %%t%d, %%t%d\n",
             t0 + 23, t0 + 18, t0 + 20, t0 + 24, t0 + 23, t0 + 22);
      CK(put_val(c, o1, "i64", t0 + 24));
      return 0;
    }
    int dflt = ds[0] == 'f', sflt = ss[0] == 'f';
    const char *dt = !strcmp(ds, "f16") ? "half" : mem_type(ds), *st = !strcmp(ss, "f16") ? "half" : mem_type(ss);
    if (!dt || !st || !strcmp(ds, "bf16") || !strcmp(ss, "bf16")) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
    int v = get_val(c, o2, !strcmp(st, "half") ? "i16" : st); CK(v);
    /* f32 <-> f16 never use the device's half conversion: an Iris Xe GPU driver returned fpext(fptrunc(x)) == x
       (rounding skipped; Iris Xe gate, m1 k_cvt). Exact integer helpers instead (round-to-nearest-even, subnormals,
       +-inf, NaN -> NVIDIA's canonical 0x7fff), identical on every device. */
    if (!strcmp(st, "float") && !strcmp(dt, "half") && (!rnd || !strcmp(rnd, "rn"))) {
      int r = c->tmp++; c->uses_h16cvt = 1;
      sb_put(&c->out, "  %%t%d = call spir_func i16 @bca_f32_to_f16(float %%t%d)\n", r, v);
      CK(put_val(c, o1, "i16", r));
      return 0;
    }
    if (!strcmp(st, "half") && !strcmp(dt, "float")) {
      int r = c->tmp++; c->uses_h16cvt = 1;
      sb_put(&c->out, "  %%t%d = call spir_func float @bca_f16_to_f32(i16 %%t%d)\n", r, v);
      CK(put_val(c, o1, "float", r));
      return 0;
    }
    if (!strcmp(st, "half")) { int h = c->tmp++; sb_put(&c->out, "  %%t%d = bitcast i16 %%t%d to half\n", h, v); v = h; }
    int r = c->tmp++;
    if (!dflt && !sflt) {                                    /* int -> int: extension follows the SOURCE signedness */
      int a = tybits(st), b = tybits(dt);
      if (a == b) sb_put(&c->out, "  %%t%d = add %s %%t%d, 0\n", r, dt, v);
      else if (b > a) sb_put(&c->out, "  %%t%d = %s %s %%t%d to %s\n", r, ss[0] == 's' ? "sext" : "zext", st, v, dt);
      else sb_put(&c->out, "  %%t%d = trunc %s %%t%d to %s\n", r, st, v, dt);
    } else if (dflt && !sflt) {                              /* int -> float (round-to-nearest only) */
      if (rnd && strcmp(rnd, "rn")) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
      sb_put(&c->out, "  %%t%d = %s %s %%t%d to %s\n", r, ss[0] == 's' ? "sitofp" : "uitofp", st, v, dt);
    } else if (!dflt && sflt) {                              /* float -> int: rzi truncates; rni/rmi/rpi round first */
      int x = v;
      if (rnd && strcmp(rnd, "rzi")) {
        const char *fn = !strcmp(rnd, "rni") ? "rint" : !strcmp(rnd, "rmi") ? "floor" : !strcmp(rnd, "rpi") ? "ceil" : NULL;
        if (!fn) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
        x = c->tmp++;
        const char *sfx2 = !strcmp(st, "float") ? "f32" : !strcmp(st, "double") ? "f64" : "f16";
        sb_put(&c->out, "  %%t%d = call %s @llvm.%s.%s(%s %%t%d)\n", x, st, fn, sfx2, st, v);
        c->uses_fma |= 2;   /* bit 1: emit rounding-intrinsic declarations */
      }
      sb_put(&c->out, "  %%t%d = %s %s %%t%d to %s\n", r, ds[0] == 's' ? "fptosi" : "fptoui", st, x, dt);
    } else {                                                 /* float -> float */
      int a = -tybits(!strcmp(st, "half") ? "i16" : st), b = -tybits(!strcmp(dt, "half") ? "i16" : dt);
      if (!strcmp(st, "half")) a = 16;
      if (!strcmp(dt, "half")) b = 16;
      if (a == b) sb_put(&c->out, "  %%t%d = fadd %s %%t%d, 0.0\n", r, dt, v);
      else if (b > a) sb_put(&c->out, "  %%t%d = fpext %s %%t%d to %s\n", r, st, v, dt);
      else {
        if (rnd && strcmp(rnd, "rn")) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
        sb_put(&c->out, "  %%t%d = fptrunc %s %%t%d to %s\n", r, st, v, dt);
      }
    }
    if (!strcmp(dt, "half")) { int h = c->tmp++; sb_put(&c->out, "  %%t%d = bitcast half %%t%d to i16\n", h, r); r = h; dt = "i16"; }
    CK(put_val(c, o1, dt, r));
    return 0;
  }
  if (!strcmp(op, "not.pred") || !strcmp(op, "not.b16") || !strcmp(op, "not.b32") || !strcmp(op, "not.b64")) {
    const char *ty = op_type(op);
    int a = get_val(c, o2, ty); CK(a);
    int r = c->tmp++;
    sb_put(&c->out, "  %%t%d = xor %s %%t%d, -1\n", r, ty, a);
    CK(put_val(c, o1, ty, r));
    return 0;
  }
  if ((!strncmp(op, "min.", 4) || !strncmp(op, "max.", 4)) && (op[4] == 's' || op[4] == 'u') && op_type(op)) {
    const char *ty = op_type(op);
    int a = get_val(c, o2, ty); CK(a);
    int b = get_val(c, o3, ty); CK(b);
    int k = c->tmp++, r = c->tmp++;
    sb_put(&c->out, "  %%t%d = icmp %s%s %s %%t%d, %%t%d\n", k, op[4] == 's' ? "s" : "u", op[1] == 'i' ? "lt" : "gt", ty, a, b);
    sb_put(&c->out, "  %%t%d = select i1 %%t%d, %s %%t%d, %s %%t%d\n", r, k, ty, a, ty, b);
    CK(put_val(c, o1, ty, r));
    return 0;
  }
  if (!strcmp(op, "mul.hi.s32") || !strcmp(op, "mul.hi.u32")) {
    const char *ext = op[7] == 's' ? "sext" : "zext";
    int a = get_val(c, o2, "i32"); CK(a);
    int b = get_val(c, o3, "i32"); CK(b);
    int t0 = c->tmp; c->tmp += 5;
    sb_put(&c->out, "  %%t%d = %s i32 %%t%d to i64\n  %%t%d = %s i32 %%t%d to i64\n", t0, ext, a, t0 + 1, ext, b);
    sb_put(&c->out, "  %%t%d = mul i64 %%t%d, %%t%d\n  %%t%d = %s i64 %%t%d, 32\n  %%t%d = trunc i64 %%t%d to i32\n",
           t0 + 2, t0, t0 + 1, t0 + 3, op[7] == 's' ? "ashr" : "lshr", t0 + 2, t0 + 4, t0 + 3);
    CK(put_val(c, o1, "i32", t0 + 4));
    return 0;
  }

  /* ---- milestone 2c: float min/max (NVIDIA: NaN -> the other operand, both NaN -> 0x7fffffff, -0 < +0) ---------- */
  if ((!strcmp(op, "min.f32") || !strcmp(op, "max.f32"))) {
    int mx = op[1] == 'a';
    int a = get_val(c, o2, "float"); CK(a);
    int b = get_val(c, o3, "float"); CK(b);
    int t0 = c->tmp; c->tmp += 14;
    sb_put(&c->out, "  %%t%d = fcmp %s float %%t%d, %%t%d\n  %%t%d = select i1 %%t%d, float %%t%d, float %%t%d\n",
           t0, mx ? "ogt" : "olt", a, b, t0 + 1, t0, a, b);
    sb_put(&c->out, "  %%t%d = bitcast float %%t%d to i32\n  %%t%d = bitcast float %%t%d to i32\n  %%t%d = %s i32 %%t%d, %%t%d\n"
           "  %%t%d = bitcast i32 %%t%d to float\n  %%t%d = fcmp oeq float %%t%d, %%t%d\n  %%t%d = select i1 %%t%d, float %%t%d, float %%t%d\n",
           t0 + 2, a, t0 + 3, b, t0 + 4, mx ? "and" : "or", t0 + 2, t0 + 3, t0 + 5, t0 + 4, t0 + 6, a, b, t0 + 7, t0 + 6, t0 + 5, t0 + 1);
    sb_put(&c->out, "  %%t%d = fcmp uno float %%t%d, %%t%d\n  %%t%d = fcmp uno float %%t%d, %%t%d\n"
           "  %%t%d = select i1 %%t%d, float %%t%d, float %%t%d\n  %%t%d = select i1 %%t%d, float %%t%d, float %%t%d\n"
           "  %%t%d = and i1 %%t%d, %%t%d\n  %%t%d = bitcast i32 2147483647 to float\n  %%t%d = select i1 %%t%d, float %%t%d, float %%t%d\n",
           t0 + 8, a, a, t0 + 9, b, b, t0 + 10, t0 + 8, b, t0 + 7, t0 + 11, t0 + 9, a, t0 + 10, t0 + 12, t0 + 8, t0 + 9,
           t0 + 13, t0 + 14, t0 + 12, t0 + 13, t0 + 11);
    c->tmp = t0 + 15;
    CK(put_val(c, o1, "float", t0 + 14));
    return 0;
  }
  if (!strcmp(op, "abs.f32") || !strcmp(op, "neg.f32")) {
    int a = get_val(c, o2, "float"); CK(a);
    int b = c->tmp++, r = c->tmp++, f = c->tmp++;
    sb_put(&c->out, "  %%t%d = bitcast float %%t%d to i32\n  %%t%d = %s i32 %%t%d, %s\n  %%t%d = bitcast i32 %%t%d to float\n",
           b, a, r, op[0] == 'a' ? "and" : "xor", b, op[0] == 'a' ? "2147483647" : "-2147483648", f, r);
    CK(put_val(c, o1, "float", f));
    return 0;
  }
  if (!strcmp(op, "neg.s32") || !strcmp(op, "neg.s64")) {
    const char *ty = op_type(op);
    int a = get_val(c, o2, ty); CK(a);
    int r = c->tmp++; sb_put(&c->out, "  %%t%d = sub %s 0, %%t%d\n", r, ty, a);
    CK(put_val(c, o1, ty, r));
    return 0;
  }
  /* approximate math (NVIDIA's MUFU approximations are undocumented): lowered to the target's builtins; checked
     against NVIDIA's documented error bounds, NOT bitwise */
  {
    static const struct { const char *ptx, *call; int bit; } ap[] = {
      { "ex2.approx.f32", "@llvm.exp2.f32", 1 }, { "lg2.approx.f32", "@llvm.log2.f32", 2 }, { "sqrt.approx.f32", "@llvm.sqrt.f32", 4 },
      { "sin.approx.f32", "@llvm.sin.f32", 8 }, { "cos.approx.f32", "@llvm.cos.f32", 16 }, { "tanh.approx.f32", "spir_func @_Z4tanhf", 32 },
      { "rsqrt.approx.f32", "spir_func @_Z5rsqrtf", 64 }, { "ex2.approx.ftz.f32", "@llvm.exp2.f32", 1 },
    };
    for (size_t i = 0; i < sizeof ap / sizeof ap[0]; i++) {
      if (strcmp(op, ap[i].ptx)) continue;
      int a = get_val(c, o2, "float"); CK(a);
      int r = c->tmp++; c->uses_intr |= ap[i].bit;
      const char *sp = strchr(ap[i].call, ' ');
      sb_put(&c->out, "  %%t%d = call %sfloat %s(float %%t%d)\n", r, sp ? "spir_func " : "", sp ? sp + 1 : ap[i].call, a);
      r = nan_canon(c, r);
      CK(put_val(c, o1, "float", r));
      return 0;
    }
  }
  if (!strcmp(op, "rcp.rn.f64")) {                    /* exact, in integer code (see F64_IR) */
    int x = get_val(c, o2, "i64"); CK(x);
    int r = c->tmp++; c->uses_f64h = 1; c->uses_intr |= 1u << 9;
    sb_put(&c->out, "  %%t%d = call spir_func i64 @bca_rcp_f64(i64 %%t%d)\n", r, x);
    CK(put_val(c, o1, "i64", r));
    return 0;
  }
  if (!strcmp(op, "rcp.rn.f32")) {
    int x = get_val(c, o2, "float"); CK(x);
    int t0 = c->tmp; c->tmp += 16; c->uses_fma |= 1;
    sb_put(&c->out,
           "  %%t%d = fdiv float 1.0, %%t%d\n  %%t%d = fneg float %%t%d\n"
           "  %%t%d = call float @llvm.fma.f32(float %%t%d, float %%t%d, float 1.0)\n"
           "  %%t%d = call float @llvm.fma.f32(float %%t%d, float %%t%d, float %%t%d)\n"
           "  %%t%d = call float @llvm.fma.f32(float %%t%d, float %%t%d, float 1.0)\n"
           "  %%t%d = call float @llvm.fma.f32(float %%t%d, float %%t%d, float %%t%d)\n",
           t0, x, t0 + 1, x, t0 + 2, t0 + 1, t0, t0 + 3, t0 + 2, t0, t0, t0 + 4, t0 + 1, t0 + 3, t0 + 5, t0 + 4, t0 + 3, t0 + 3);
    /* specials from the bits: |x| == 0 -> copysign(inf), |x| == inf -> copysign(0); otherwise the refined value */
    sb_put(&c->out,
           "  %%t%d = bitcast float %%t%d to i32\n  %%t%d = and i32 %%t%d, 2147483647\n  %%t%d = and i32 %%t%d, -2147483648\n"
           "  %%t%d = icmp eq i32 %%t%d, 0\n  %%t%d = icmp eq i32 %%t%d, 2139095040\n"
           "  %%t%d = or i32 %%t%d, 2139095040\n  %%t%d = bitcast float %%t%d to i32\n"
           "  %%t%d = select i1 %%t%d, i32 %%t%d, i32 %%t%d\n  %%t%d = select i1 %%t%d, i32 %%t%d, i32 %%t%d\n"
           "  %%t%d = bitcast i32 %%t%d to float\n",
           t0 + 6, x, t0 + 7, t0 + 6, t0 + 8, t0 + 6, t0 + 9, t0 + 7, t0 + 10, t0 + 7, t0 + 11, t0 + 8, t0 + 12, t0 + 5,
           t0 + 13, t0 + 10, t0 + 8, t0 + 12, t0 + 14, t0 + 9, t0 + 11, t0 + 13, t0 + 15, t0 + 14);
    /* the first quotient already infinite (1/x overflows: x a tiny denormal): it is the result; refining it gives NaN */
    int yb = c->tmp++, ya = c->tmp++, yi = c->tmp++, ys = c->tmp++;
    sb_put(&c->out, "  %%t%d = bitcast float %%t%d to i32\n  %%t%d = and i32 %%t%d, 2147483647\n"
           "  %%t%d = icmp eq i32 %%t%d, 2139095040\n  %%t%d = select i1 %%t%d, float %%t%d, float %%t%d\n",
           yb, t0, ya, yb, yi, ya, ys, yi, t0, t0 + 15);
    int r = nan_canon(c, ys);
    CK(put_val(c, o1, "float", r));
    return 0;
  }
  if (!strcmp(op, "rcp.approx.f32") || !strcmp(op, "div.approx.f32") || !strcmp(op, "div.full.f32")) {
    int a, b;
    if (op[0] == 'r') { a = c->tmp++; sb_put(&c->out, "  %%t%d = bitcast i32 1065353216 to float\n", a); b = get_val(c, o2, "float"); CK(b); }
    else { a = get_val(c, o2, "float"); CK(a); b = get_val(c, o3, "float"); CK(b); }
    int r = c->tmp++; sb_put(&c->out, "  %%t%d = fdiv float %%t%d, %%t%d\n", r, a, b);
    r = nan_canon(c, r);
    CK(put_val(c, o1, "float", r));
    return 0;
  }
  /* ---- byte / bit ops ------------------------------------------------------------------------------------ */
  if (!strcmp(op, "prmt.b32")) {        /* default mode: 4 selector nibbles pick bytes of {b:a}; bit 3 = sign-replicate */
    int a = get_val(c, o2, "i32"); CK(a);
    int b = get_val(c, o3, "i32"); CK(b);
    int s = get_val(c, o4, "i32"); CK(s);
    int za = c->tmp++, zb = c->tmp++, sb = c->tmp++, cat = c->tmp++, acc = c->tmp++;
    sb_put(&c->out, "  %%t%d = zext i32 %%t%d to i64\n  %%t%d = zext i32 %%t%d to i64\n  %%t%d = shl i64 %%t%d, 32\n"
           "  %%t%d = or i64 %%t%d, %%t%d\n  %%t%d = add i32 0, 0\n", za, a, zb, b, sb, zb, cat, sb, za, acc);
    for (int k = 0; k < 4; k++) {
      int n = c->tmp; c->tmp += 12;
      sb_put(&c->out, "  %%t%d = lshr i32 %%t%d, %d\n  %%t%d = and i32 %%t%d, 15\n  %%t%d = and i32 %%t%d, 7\n"
             "  %%t%d = shl i32 %%t%d, 3\n  %%t%d = zext i32 %%t%d to i64\n  %%t%d = lshr i64 %%t%d, %%t%d\n"
             "  %%t%d = trunc i64 %%t%d to i32\n  %%t%d = and i32 %%t%d, 255\n",
             n, s, 4 * k, n + 1, n, n + 2, n + 1, n + 3, n + 2, n + 4, n + 3, n + 5, cat, n + 4, n + 6, n + 5, n + 7, n + 6);
      sb_put(&c->out, "  %%t%d = and i32 %%t%d, 8\n  %%t%d = icmp ne i32 %%t%d, 0\n"
             "  %%t%d = ashr i32 %%t%d, 31\n", n + 8, n + 1, n + 9, n + 8, n + 10, n + 6);   /* sign of the chosen byte */
      int sx = c->tmp++, sel = c->tmp++, sh = c->tmp++, o = c->tmp++, sext8 = c->tmp++;
      sb_put(&c->out, "  %%t%d = shl i32 %%t%d, 24\n  %%t%d = ashr i32 %%t%d, 31\n", sext8, n + 7, sx, sext8);
      sb_put(&c->out, "  %%t%d = and i32 %%t%d, 255\n  %%t%d = select i1 %%t%d, i32 %%t%d, i32 %%t%d\n"
             "  %%t%d = shl i32 %%t%d, %d\n  %%t%d = or i32 %%t%d, %%t%d\n",
             n + 11, sx, sel, n + 9, n + 11, n + 7, sh, sel, 8 * k, o, acc, sh);
      acc = o;
    }
    CK(put_val(c, o1, "i32", acc));
    return 0;
  }
  if (!strncmp(op, "dp4a.", 5)) {       /* dp4a.{s32,u32}.{s32,u32} d, a, b, c: c + sum(a.byte[i] * b.byte[i]) */
    int as = op[5] == 's', bs = op[9] == 's';
    int a = get_val(c, o2, "i32"); CK(a);
    int b = get_val(c, o3, "i32"); CK(b);
    int acc = get_val(c, o4, "i32"); CK(acc);
    for (int k = 0; k < 4; k++) {
      int t0 = c->tmp; c->tmp += 7;
      sb_put(&c->out, "  %%t%d = shl i32 %%t%d, %d\n  %%t%d = %s i32 %%t%d, 24\n  %%t%d = shl i32 %%t%d, %d\n"
             "  %%t%d = %s i32 %%t%d, 24\n  %%t%d = mul i32 %%t%d, %%t%d\n  %%t%d = add i32 %%t%d, %%t%d\n",
             t0, a, 24 - 8 * k, t0 + 1, as ? "ashr" : "lshr", t0, t0 + 2, b, 24 - 8 * k, t0 + 3, bs ? "ashr" : "lshr", t0 + 2,
             t0 + 4, t0 + 1, t0 + 3, t0 + 5, acc, t0 + 4);
      acc = t0 + 5;
    }
    CK(put_val(c, o1, "i32", acc));
    return 0;
  }
  if (!strcmp(op, "popc.b32") || !strcmp(op, "popc.b64") || !strcmp(op, "clz.b32") || !strcmp(op, "clz.b64")) {
    const char *ty = op_type(op); int pc = op[0] == 'p';
    int a = get_val(c, o2, ty); CK(a);
    int r = c->tmp++; c->uses_intr |= pc ? (!strcmp(ty, "i32") ? 128 : 256) : (!strcmp(ty, "i32") ? 0 : 512);
    if (!pc && !strcmp(ty, "i32")) c->uses_fma |= 4;
    if (pc) sb_put(&c->out, "  %%t%d = call %s @llvm.ctpop.%s(%s %%t%d)\n", r, ty, ty, ty, a);
    else sb_put(&c->out, "  %%t%d = call %s @llvm.ctlz.%s(%s %%t%d, i1 false)\n", r, ty, ty, ty, a);
    if (!strcmp(ty, "i64")) { int r2 = c->tmp++; sb_put(&c->out, "  %%t%d = trunc i64 %%t%d to i32\n", r2, r); r = r2; }
    CK(put_val(c, o1, "i32", r));
    return 0;
  }
  if (!strcmp(op, "bfe.u32") || !strcmp(op, "bfe.s32")) {   /* PTX bfe: pos/len low 8 bits; signed: msb clamps to 31 */
    int sg = op[4] == 's';
    int a = get_val(c, o2, "i32"); CK(a);
    int ps = get_val(c, o3, "i32"); CK(ps);
    int ln = get_val(c, o4, "i32"); CK(ln);
    int t0 = c->tmp; c->tmp += 20;
    sb_put(&c->out, "  %%t%d = and i32 %%t%d, 255\n  %%t%d = and i32 %%t%d, 255\n  %%t%d = %s i32 %%t%d to i64\n"
           "  %%t%d = zext i32 %%t%d to i64\n  %%t%d = zext i32 %%t%d to i64\n",
           t0, ps, t0 + 1, ln, t0 + 2, sg ? "sext" : "zext", a, t0 + 3, t0, t0 + 4, t0 + 1);
    sb_put(&c->out, "  %%t%d = icmp ugt i64 %%t%d, 63\n  %%t%d = select i1 %%t%d, i64 63, i64 %%t%d\n  %%t%d = %s i64 %%t%d, %%t%d\n",
           t0 + 5, t0 + 3, t0 + 6, t0 + 5, t0 + 3, t0 + 7, sg ? "ashr" : "lshr", t0 + 2, t0 + 6);
    sb_put(&c->out, "  %%t%d = shl i64 1, %%t%d\n  %%t%d = sub i64 %%t%d, 1\n  %%t%d = and i64 %%t%d, %%t%d\n",
           t0 + 8, t0 + 4, t0 + 9, t0 + 8, t0 + 10, t0 + 7, t0 + 9);
    int res = t0 + 10;
    if (sg) {     /* sign bit: a[min(pos+len-1, 31)] */
      sb_put(&c->out, "  %%t%d = add i64 %%t%d, %%t%d\n  %%t%d = sub i64 %%t%d, 1\n  %%t%d = icmp ugt i64 %%t%d, 31\n"
             "  %%t%d = select i1 %%t%d, i64 31, i64 %%t%d\n  %%t%d = lshr i64 %%t%d, %%t%d\n  %%t%d = and i64 %%t%d, 1\n"
             "  %%t%d = icmp ne i64 %%t%d, 0\n  %%t%d = xor i64 %%t%d, -1\n  %%t%d = or i64 %%t%d, %%t%d\n"
             "  %%t%d = select i1 %%t%d, i64 %%t%d, i64 %%t%d\n",
             t0 + 11, t0 + 3, t0 + 4, t0 + 12, t0 + 11, t0 + 13, t0 + 12, t0 + 14, t0 + 13, t0 + 12, t0 + 15, t0 + 2, t0 + 14,
             t0 + 16, t0 + 15, t0 + 17, t0 + 16, t0 + 18, t0 + 9, t0 + 19, t0 + 10, t0 + 18, t0 + 19 + 1, t0 + 17, t0 + 19, t0 + 10);
      c->tmp = t0 + 21; res = t0 + 20;
    }
    int tr = c->tmp++, z = c->tmp++, fin = c->tmp++;
    sb_put(&c->out, "  %%t%d = trunc i64 %%t%d to i32\n  %%t%d = icmp eq i32 %%t%d, 0\n  %%t%d = select i1 %%t%d, i32 0, i32 %%t%d\n",
           tr, res, z, t0 + 1, fin, z, tr);
    CK(put_val(c, o1, "i32", fin));
    return 0;
  }
  if (!strcmp(op, "mul.wide.u16") || !strcmp(op, "mul.wide.s16")) {
    const char *ext = op[9] == 's' ? "sext" : "zext";
    int a = get_val(c, o2, "i16"); CK(a);
    int b = get_val(c, o3, "i16"); CK(b);
    int wa = c->tmp++, wb = c->tmp++, r = c->tmp++;
    sb_put(&c->out, "  %%t%d = %s i16 %%t%d to i32\n  %%t%d = %s i16 %%t%d to i32\n  %%t%d = mul i32 %%t%d, %%t%d\n", wa, ext, a, wb, ext, b, r, wa, wb);
    CK(put_val(c, o1, "i32", r));
    return 0;
  }
  if (!strcmp(op, "mul.hi.u64") || !strcmp(op, "mul.hi.s64")) {
    /* high 64 bits of a 64x64 product from 32-bit halves (SPIR-V has no i128); signed: subtract the sign terms */
    int sg = op[7] == 's';
    int a = get_val(c, o2, "i64"); CK(a);
    int b = get_val(c, o3, "i64"); CK(b);
    int t0 = c->tmp; c->tmp += 24;
    sb_put(&c->out, "  %%t%d = and i64 %%t%d, 4294967295\n  %%t%d = lshr i64 %%t%d, 32\n  %%t%d = and i64 %%t%d, 4294967295\n"
           "  %%t%d = lshr i64 %%t%d, 32\n", t0, a, t0 + 1, a, t0 + 2, b, t0 + 3, b);
    sb_put(&c->out, "  %%t%d = mul i64 %%t%d, %%t%d\n  %%t%d = mul i64 %%t%d, %%t%d\n  %%t%d = mul i64 %%t%d, %%t%d\n"
           "  %%t%d = mul i64 %%t%d, %%t%d\n", t0 + 4, t0, t0 + 2, t0 + 5, t0, t0 + 3, t0 + 6, t0 + 1, t0 + 2, t0 + 7, t0 + 1, t0 + 3);
    sb_put(&c->out, "  %%t%d = lshr i64 %%t%d, 32\n  %%t%d = and i64 %%t%d, 4294967295\n  %%t%d = and i64 %%t%d, 4294967295\n"
           "  %%t%d = add i64 %%t%d, %%t%d\n  %%t%d = add i64 %%t%d, %%t%d\n  %%t%d = lshr i64 %%t%d, 32\n",
           t0 + 8, t0 + 4, t0 + 9, t0 + 5, t0 + 10, t0 + 6, t0 + 11, t0 + 8, t0 + 9, t0 + 12, t0 + 11, t0 + 10, t0 + 13, t0 + 12);
    sb_put(&c->out, "  %%t%d = lshr i64 %%t%d, 32\n  %%t%d = lshr i64 %%t%d, 32\n  %%t%d = add i64 %%t%d, %%t%d\n"
           "  %%t%d = add i64 %%t%d, %%t%d\n  %%t%d = add i64 %%t%d, %%t%d\n",
           t0 + 14, t0 + 5, t0 + 15, t0 + 6, t0 + 16, t0 + 7, t0 + 14, t0 + 17, t0 + 16, t0 + 15, t0 + 18, t0 + 17, t0 + 13);
    int res = t0 + 18;
    if (sg) {
      sb_put(&c->out, "  %%t%d = icmp slt i64 %%t%d, 0\n  %%t%d = select i1 %%t%d, i64 %%t%d, i64 0\n"
             "  %%t%d = icmp slt i64 %%t%d, 0\n  %%t%d = select i1 %%t%d, i64 %%t%d, i64 0\n"
             "  %%t%d = sub i64 %%t%d, %%t%d\n  %%t%d = sub i64 %%t%d, %%t%d\n",
             t0 + 19, a, t0 + 20, t0 + 19, b, t0 + 21, b, t0 + 22, t0 + 21, a, t0 + 23, t0 + 18, t0 + 20, t0 + 24, t0 + 23, t0 + 22);
      c->tmp = t0 + 25; res = t0 + 24;
    }
    CK(put_val(c, o1, "i64", res));
    return 0;
  }
  /* ---- warp-level: full mask only (one CUDA warp = one 32-wide sub-group) -------------------------------------- */
  if (!strcmp(op, "bar.warp.sync")) {
    if (!(is_int_imm(o1) && (imm_value(o1) & 0xffffffffLL) == 0xffffffffLL) && !reg_is_full_mask(c, o1)) {
      /* partial mask: the lanes of one sub-group are the SIMD lanes of one hardware thread (lockstep), so only memory
         visibility among them is needed — a workgroup-scope fence; an execution barrier could wait on lanes outside the
         mask that never arrive */
      sb_put(&c->out, "  fence syncscope(\"workgroup\") acq_rel\n");
      return 0;
    }
    c->uses_subgroups = 1; c->uses_intr |= 1024;
    sb_put(&c->out, "  call spir_func void @_Z17sub_group_barrierj(i32 1) #0\n");
    return 0;
  }
  if (!strcmp(op, "vote.ballot.sync.b32") || !strcmp(op, "vote.sync.ballot.b32") || !strcmp(op, "vote.sync.all.pred") ||
      !strcmp(op, "vote.sync.any.pred") || !strcmp(op, "vote.all.sync.pred") || !strcmp(op, "vote.any.sync.pred")) {
    const char *mk = o4[0] ? o4 : o3;
    int partial = !(is_int_imm(mk) && (imm_value(mk) & 0xffffffffLL) == 0xffffffffLL) && !reg_is_full_mask(c, mk);
    /* ballot with a partial member mask: the ballot of the active lanes ANDed with the mask (lanes outside the mask
       never contribute a bit); all/any with a partial mask stay refused */
    if (partial && !strstr(op, "ballot")) {
      snprintf(c->fail, sizeof(c->fail), "%s with a partial mask %s unsupported", op, mk); return 2;
    }
    int neg = o2[0] == '!';
    int p = get_val(c, neg ? o2 + 1 : o2, "i1"); CK(p);
    if (neg) { int q = c->tmp++; sb_put(&c->out, "  %%t%d = xor i1 %%t%d, true\n", q, p); p = q; }
    int pi = c->tmp++; sb_put(&c->out, "  %%t%d = zext i1 %%t%d to i32\n", pi, p);
    c->uses_subgroups = 1;
    if (strstr(op, "ballot")) {
      c->uses_intr |= 2048;
      int v = c->tmp++, r = c->tmp++;
      sb_put(&c->out, "  %%t%d = call spir_func <4 x i32> @_Z16sub_group_balloti(i32 %%t%d) #0\n  %%t%d = extractelement <4 x i32> %%t%d, i32 0\n", v, pi, r, v);
      if (partial) { int m = get_val(c, mk, "i32"); CK(m); int a = c->tmp++; sb_put(&c->out, "  %%t%d = and i32 %%t%d, %%t%d\n", a, r, m); r = a; }
      CK(put_val(c, o1, "i32", r));
    } else {
      int all = strstr(op, "all") != NULL;
      c->uses_intr |= all ? 4096 : 8192;
      int v = c->tmp++, r = c->tmp++;
      sb_put(&c->out, "  %%t%d = call spir_func i32 @_Z13sub_group_%s(i32 %%t%d) #0\n  %%t%d = icmp ne i32 %%t%d, 0\n", v, all ? "alli" : "anyi", pi, r, v);
      CK(put_val(c, o1, "i1", r));
    }
    return 0;
  }

  /* ---- warp-level tensor-core instructions --------------------------------------------------------------------
     Emulated from the PTX ISA fragment layouts with 32-wide sub-group shuffles. Each variant is emitted ONCE per
     module as a convergent helper function (tc_define) and called per site: a 320-mma kernel stays small, and the
     device compiler decides inlining. */
  if (!strncmp(op, "mma.sync.aligned.", 17) || !strncmp(op, "ldmatrix.sync.aligned.", 22) ||
      !strncmp(op, "movmatrix.sync.aligned.", 23)) {
    char g[6][8][TOKLEN]; int cnt[6] = { 0 }; char addr[TOKLEN];
    int ng = tc_groups(tok, ntok, g, cnt, addr);
    int kind = -1, nin = 0, nout = 0; const char *rty = NULL, *ety = "i32";
    if (!strcmp(op, "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32")) {
      if (ng != 4 || cnt[0] != 2 || cnt[1] != 1 || cnt[2] != 1 || cnt[3] != 2) { snprintf(c->fail, sizeof(c->fail), "mma m8n8k16 operands"); return 2; }
      kind = TC_MMA_S8; nin = 4; nout = 2; rty = "<2 x i32>";
    } else if (!strcmp(op, "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32")) {
      if (ng != 4 || cnt[0] != 4 || cnt[1] != 2 || cnt[2] != 1 || cnt[3] != 4) { snprintf(c->fail, sizeof(c->fail), "mma m16n8k8 operands"); return 2; }
      kind = TC_MMA_F32; nin = 7; nout = 4; rty = "<4 x float>"; ety = "float";
    } else if (!strcmp(op, "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16")) {
      if (ng != 4 || cnt[0] != 2 || cnt[1] != 2 || cnt[2] != 1 || cnt[3] != 2) { snprintf(c->fail, sizeof(c->fail), "mma m16n8k8 operands"); return 2; }
      kind = TC_MMA_F16; nin = 5; nout = 2; rty = "<2 x i32>";
    } else if (!strncmp(op, "ldmatrix.sync.aligned.m8n8.", 27) && strstr(op, ".b16") && !strstr(op, ".shared")) {
      int nm = strstr(op, ".x4") ? 4 : strstr(op, ".x2") ? 2 : 1, tr = strstr(op, ".trans") != NULL;
      if (ng != 1 || cnt[0] != nm || !addr[0]) { snprintf(c->fail, sizeof(c->fail), "ldmatrix operands"); return 2; }
      kind = TC_LDM_BASE + (nm == 4 ? 2 : nm == 2 ? 1 : 0) + 3 * tr; nin = 1; nout = nm;
      rty = nm == 4 ? "<4 x i32>" : nm == 2 ? "<2 x i32>" : "i32";
    } else if (!strcmp(op, "movmatrix.sync.aligned.m8n8.trans.b16")) {
      if (ng != 2 || cnt[0] != 1 || cnt[1] != 1) { snprintf(c->fail, sizeof(c->fail), "movmatrix operands"); return 2; }
      kind = TC_MOVM; nin = 1; nout = 1; rty = "i32";
    } else { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
    /* operands in helper order */
    int in[8]; char sig[256] = "";
    if (kind == TC_MMA_S8) { in[0] = get_val(c, g[1][0], "i32"); in[1] = get_val(c, g[2][0], "i32");
      in[2] = get_val(c, g[3][0], "i32"); in[3] = get_val(c, g[3][1], "i32"); }
    else if (kind == TC_MMA_F32) { in[0] = get_val(c, g[1][0], "i32"); in[1] = get_val(c, g[1][1], "i32"); in[2] = get_val(c, g[2][0], "i32");
      for (int k = 0; k < 4; k++) in[3 + k] = get_val(c, g[3][k], "float"); }
    else if (kind == TC_MMA_F16) { in[0] = get_val(c, g[1][0], "i32"); in[1] = get_val(c, g[1][1], "i32"); in[2] = get_val(c, g[2][0], "i32");
      in[3] = get_val(c, g[3][0], "i32"); in[4] = get_val(c, g[3][1], "i32"); }
    else if (kind == TC_MOVM) in[0] = get_val(c, g[1][0], "i32");
    else {
      char base[TOKLEN]; long long off;
      if (split_addr(addr, base, sizeof base, &off)) { snprintf(c->fail, sizeof(c->fail), "ldmatrix address %s", addr); return 2; }
      in[0] = get_val(c, base, "i64");
      if (in[0] >= 0 && off) { int t2 = c->tmp++; sb_put(&c->out, "  %%t%d = add i64 %%t%d, %lld\n", t2, in[0], off); in[0] = t2; }
    }
    for (int k = 0; k < nin; k++) CK(in[k]);
    if (tc_define(c, kind) < 0) return 2;
    int r = c->tmp++;
    sb_put(&c->out, "  %%t%d = call spir_func %s @__bca_tc%d(", r, rty, kind);
    for (int k = 0; k < nin; k++) {
      const char *aty = (kind >= TC_LDM_BASE && kind < TC_LDM_BASE + 6) ? "i64" : (kind == TC_MMA_F32 && k >= 3 ? "float" : "i32");
      sb_put(&c->out, "%s%s %%t%d", k ? ", " : "", aty, in[k]);
    }
    sb_put(&c->out, ") #0\n");
    (void)sig;
    for (int k = 0; k < nout; k++) {
      int v = r;
      if (nout > 1) { v = c->tmp++; sb_put(&c->out, "  %%t%d = extractelement %s %%t%d, i32 %d\n", v, rty, r, k); }
      CK(put_val(c, g[0][k], ety, v));
    }
    return 0;
  }

  /* ---- half precision: f16 (one half in a 16-bit reg) / f16x2 (two halves in a 32-bit reg); IEEE half, RNE;
     a NaN result is NVIDIA's canonical half NaN 0x7fff ------------------------------------------------------------ */
  {
    const char *hop = !strncmp(op, "add.", 4) ? "fadd" : !strncmp(op, "sub.", 4) ? "fsub" : !strncmp(op, "mul.", 4) ? "fmul"
                    : !strncmp(op, "fma.rn.", 7) ? "fma" : NULL;
    int x2 = strstr(op, ".f16x2") != NULL, x1 = !x2 && strlen(op) > 4 && !strcmp(op + strlen(op) - 4, ".f16");
    if (hop && (x1 || x2) && !strstr(op, ".ftz") && !strstr(op, ".sat") && !strstr(op, ".rz") && !strstr(op, ".rm") && !strstr(op, ".rp")) {
      int nin = !strcmp(hop, "fma") ? 3 : 2, lanes = x2 ? 2 : 1;
      const char *rt = x2 ? "i32" : "i16";
      int src[3];
      for (int k = 0; k < nin; k++) { src[k] = get_val(c, tok[2 + k], rt); CK(src[k]); }
      int acc = -1;
      for (int l = 0; l < lanes; l++) {
        int hv[3];
        for (int k = 0; k < nin; k++) {
          int s16 = src[k];
          if (x2) { int sh = c->tmp++, tr = c->tmp++;
            sb_put(&c->out, "  %%t%d = lshr i32 %%t%d, %d\n  %%t%d = trunc i32 %%t%d to i16\n", sh, src[k], 16 * l, tr, sh); s16 = tr; }
          hv[k] = c->tmp++; sb_put(&c->out, "  %%t%d = bitcast i16 %%t%d to half\n", hv[k], s16);
        }
        int r = c->tmp++;
        if (nin == 3) { c->uses_intr |= 1u << 14;
          sb_put(&c->out, "  %%t%d = call half @llvm.fma.f16(half %%t%d, half %%t%d, half %%t%d)\n", r, hv[0], hv[1], hv[2]); }
        else sb_put(&c->out, "  %%t%d = %s half %%t%d, %%t%d\n", r, hop, hv[0], hv[1]);
        int u = c->tmp++, b = c->tmp++, cn = c->tmp++;
        sb_put(&c->out, "  %%t%d = fcmp uno half %%t%d, %%t%d\n  %%t%d = bitcast half %%t%d to i16\n"
               "  %%t%d = select i1 %%t%d, i16 32767, i16 %%t%d\n", u, r, r, b, r, cn, u, b);
        if (!x2) { acc = cn; break; }
        int z = c->tmp++, sh = c->tmp++;
        sb_put(&c->out, "  %%t%d = zext i16 %%t%d to i32\n  %%t%d = shl i32 %%t%d, %d\n", z, cn, sh, z, 16 * l);
        if (acc < 0) acc = sh; else { int o = c->tmp++; sb_put(&c->out, "  %%t%d = or i32 %%t%d, %%t%d\n", o, acc, sh); acc = o; }
      }
      CK(put_val(c, o1, rt, acc));
      return 0;
    }
  }
  /* ---- add.rz.f32 (.ftz handled centrally): exact round-toward-zero via TwoSum; RNE overflow -> +-FLT_MAX ---------- */
  if (!strcmp(op, "add.rz.f32") || !strcmp(op, "sub.rz.f32")) {
    int a = get_val(c, o2, "float"); CK(a);
    int b = get_val(c, o3, "float"); CK(b);
    if (op[0] == 's') { int nb = c->tmp++; sb_put(&c->out, "  %%t%d = fneg float %%t%d\n", nb, b); b = nb; }
    int t0 = c->tmp; c->tmp += 22;
    /* s = a + b (RNE); bv = s - a; err = (a - (s - bv)) + (b - bv)  — exact: a + b = s + err */
    sb_put(&c->out, "  %%t%d = fadd float %%t%d, %%t%d\n  %%t%d = fsub float %%t%d, %%t%d\n  %%t%d = fsub float %%t%d, %%t%d\n"
           "  %%t%d = fsub float %%t%d, %%t%d\n  %%t%d = fsub float %%t%d, %%t%d\n  %%t%d = fadd float %%t%d, %%t%d\n",
           t0, a, b, t0 + 1, t0, a, t0 + 2, t0, t0 + 1, t0 + 3, a, t0 + 2, t0 + 4, b, t0 + 1, t0 + 5, t0 + 3, t0 + 4);
    /* RNE rounded away from zero iff err != 0 and sign(err) != sign(s): step s one ulp toward zero (bits - 1) */
    sb_put(&c->out, "  %%t%d = bitcast float %%t%d to i32\n  %%t%d = bitcast float %%t%d to i32\n  %%t%d = xor i32 %%t%d, %%t%d\n"
           "  %%t%d = icmp slt i32 %%t%d, 0\n  %%t%d = fcmp one float %%t%d, 0.0\n  %%t%d = and i1 %%t%d, %%t%d\n"
           "  %%t%d = sub i32 %%t%d, 1\n  %%t%d = select i1 %%t%d, i32 %%t%d, i32 %%t%d\n",
           t0 + 6, t0, t0 + 7, t0 + 5, t0 + 8, t0 + 6, t0 + 7, t0 + 9, t0 + 8, t0 + 10, t0 + 5, t0 + 11, t0 + 9, t0 + 10,
           t0 + 12, t0 + 6, t0 + 13, t0 + 11, t0 + 12, t0 + 6);
    /* overflow: a, b finite and s = +-inf -> +-FLT_MAX (round toward zero never reaches infinity) */
    sb_put(&c->out, "  %%t%d = and i32 %%t%d, 2147483647\n  %%t%d = icmp eq i32 %%t%d, 2139095040\n"
           "  %%t%d = call float @llvm.fabs.f32(float %%t%d)\n  %%t%d = call float @llvm.fabs.f32(float %%t%d)\n"
           "  %%t%d = fcmp olt float %%t%d, 0x7FF0000000000000\n  %%t%d = fcmp olt float %%t%d, 0x7FF0000000000000\n"
           "  %%t%d = and i1 %%t%d, %%t%d\n  %%t%d = and i1 %%t%d, %%t%d\n",
           t0 + 14, t0 + 6, t0 + 15, t0 + 14, t0 + 16, a, t0 + 17, b, t0 + 18, t0 + 16, t0 + 19, t0 + 17, t0 + 20, t0 + 18, t0 + 19,
           t0 + 21, t0 + 15, t0 + 20);
    int sg = c->tmp++, mx = c->tmp++, rb = c->tmp++, rf = c->tmp++;
    sb_put(&c->out, "  %%t%d = and i32 %%t%d, -2147483648\n  %%t%d = or i32 %%t%d, 2139095039\n"
           "  %%t%d = select i1 %%t%d, i32 %%t%d, i32 %%t%d\n  %%t%d = bitcast i32 %%t%d to float\n",
           sg, t0 + 6, mx, sg, rb, t0 + 21, mx, t0 + 13, rf, rb);
    c->uses_intr |= 1u << 15;
    rf = nan_canon(c, rf);
    CK(put_val(c, o1, "float", rf));
    return 0;
  }
  /* ---- block-wide predicate reductions: bar.red.{or,and}.pred d, barrier, {!}p  (all threads of the block) -------- */
  if (!strcmp(op, "bar.red.or.pred") || !strcmp(op, "bar.red.and.pred") || !strcmp(op, "bar.red.popc.u32")) {
    if (ntok != 4 || !is_int_imm(o2) || imm_value(o2) != 0) {
      snprintf(c->fail, sizeof(c->fail), "%s with a thread count or barrier %s unsupported", op, o2); return 2;
    }
    int neg = o3[0] == '!';
    int pv = get_val(c, neg ? o3 + 1 : o3, "i1"); CK(pv);
    if (neg) { int q = c->tmp++; sb_put(&c->out, "  %%t%d = xor i1 %%t%d, true\n", q, pv); pv = q; }
    int pi = c->tmp++, r = c->tmp++;
    sb_put(&c->out, "  %%t%d = zext i1 %%t%d to i32\n", pi, pv);
    c->uses_barrier = 1;
    if (op[8] == 'p') {        /* popc: number of threads with the predicate set */
      c->uses_intr |= 1u << 16;
      sb_put(&c->out, "  %%t%d = call spir_func i32 @_Z21work_group_reduce_addj(i32 %%t%d) #0\n", r, pi);
      CK(put_val(c, o1, "i32", r));
    } else {
      int all = op[8] == 'a';
      c->uses_intr |= all ? 1u << 17 : 1u << 18;
      int b = c->tmp++;
      sb_put(&c->out, "  %%t%d = call spir_func i32 @_Z14work_group_%si(i32 %%t%d) #0\n  %%t%d = icmp ne i32 %%t%d, 0\n",
             r, all ? "all" : "any", pi, b, r);
      CK(put_val(c, o1, "i1", b));
    }
    return 0;
  }
  /* ---- memory fences ---------------------------------------------------------------------------------------- */
  if (!strcmp(op, "membar.cta") || !strcmp(op, "membar.gl") || !strcmp(op, "membar.sys") ||
      !strcmp(op, "fence.sc.cta") || !strcmp(op, "fence.sc.gpu") || !strcmp(op, "fence.sc.sys")) {
    const char *sc = strstr(op, "cta") ? "syncscope(\"workgroup\") " : (strstr(op, "gl") || strstr(op, "gpu")) ? "syncscope(\"device\") " : "";
    sb_put(&c->out, "  fence %sseq_cst\n", sc);
    return 0;
  }

  /* ---- predicates and selects ---------------------------------------------------- */
  if (!strncmp(op, "setp.", 5)) {
    const char *ty = op_type(op);
    int is_f = ty && !strcmp(ty, "float");
    int is_u = strstr(op, ".u32") || strstr(op, ".u64");
    const char *cmp = NULL;
    /* PTX float compares: eq/ne/lt/le/gt/ge are ORDERED (false if either is NaN — so ne is "one", not "une");
       the u-suffixed forms are unordered; num/nan test orderedness */
    if (is_f && strstr(op, ".equ.")) cmp = "ueq";
    else if (is_f && strstr(op, ".neu.")) cmp = "une";
    else if (is_f && strstr(op, ".ltu.")) cmp = "ult";
    else if (is_f && strstr(op, ".leu.")) cmp = "ule";
    else if (is_f && strstr(op, ".gtu.")) cmp = "ugt";
    else if (is_f && strstr(op, ".geu.")) cmp = "uge";
    else if (is_f && strstr(op, ".num.")) cmp = "ord";
    else if (is_f && strstr(op, ".nan.")) cmp = "uno";
    else if (strstr(op, ".eq.")) cmp = is_f ? "oeq" : "eq";
    else if (strstr(op, ".ne.")) cmp = is_f ? "one" : "ne";
    else if (strstr(op, ".lt.")) cmp = is_f ? "olt" : is_u ? "ult" : "slt";
    else if (strstr(op, ".le.")) cmp = is_f ? "ole" : is_u ? "ule" : "sle";
    else if (strstr(op, ".gt.")) cmp = is_f ? "ogt" : is_u ? "ugt" : "sgt";
    else if (strstr(op, ".ge.")) cmp = is_f ? "oge" : is_u ? "uge" : "sge";
    if (!ty || !cmp) { snprintf(c->fail, sizeof(c->fail), "unsupported setp: %s", op); return 2; }
    int a = get_val(c, o2, ty); CK(a);
    int b = get_val(c, o3, ty); CK(b);
    int r = c->tmp++;
    sb_put(&c->out, "  %%t%d = %s %s %s %%t%d, %%t%d\n", r, is_f ? "fcmp" : "icmp", cmp, ty, a, b);
    CK(put_val(c, o1, "i1", r));
    return 0;
  }
  if (!strncmp(op, "selp.", 5)) {
    const char *ty = op_type(op);
    if (!ty) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
    int a = get_val(c, o2, ty); CK(a);
    int b = get_val(c, o3, ty); CK(b);
    int p = get_val(c, o4, "i1"); CK(p);
    int r = c->tmp++;
    sb_put(&c->out, "  %%t%d = select i1 %%t%d, %s %%t%d, %s %%t%d\n", r, p, ty, a, ty, b);
    CK(put_val(c, o1, ty, r));
    return 0;
  }

  /* ---- memory -------------------------------------------------------------------- */
  if ((!strncmp(op, "ld.", 3) || !strncmp(op, "st.", 3)) && (strncmp(op, "ld.param.", 9) != 0 || strstr(op, ".v2") || strstr(op, ".v4")))
    goto generic_mem;
  if (0) {
  generic_mem:;
    /* ld/st[.space][.cache-hints][.vN].type  {d0,..}|d, [addr]   |   st... [addr], {v0,..}|v
       spaces: global -> addrspace(1); shared -> pooled workgroup alloca (addrspace 3); local -> private (0);
       generic (none) -> addrspace(4); param -> a by-value struct argument. */
    char opc[TOKLEN]; snprintf(opc, sizeof opc, "%.500s", op);
    char *parts[12]; int np = 0;
    for (char *s = strtok(opc, "."); s && np < 12; s = strtok(NULL, ".")) parts[np++] = s;
    int is_ld = !strcmp(parts[0], "ld");
    const char *space = "generic"; int vec = 1; const char *mt = NULL; int sgn = 0;
    for (int k = 1; k < np; k++) {
      const char *q = parts[k];
      if (!strcmp(q, "global") || !strcmp(q, "shared") || !strcmp(q, "local") || !strcmp(q, "param")) space = q;
      else if (!strcmp(q, "nc") || !strcmp(q, "ca") || !strcmp(q, "cg") || !strcmp(q, "cs") || !strcmp(q, "lu") ||
               !strcmp(q, "cv") || !strcmp(q, "wb") || !strcmp(q, "wt")) continue;      /* cache hints: no semantic effect */
      else if (!strcmp(q, "v2") || !strcmp(q, "v4")) vec = q[1] - '0';
      else if (k == np - 1 && mem_type(q)) { mt = mem_type(q); sgn = q[0] == 's'; }
      else { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
    }
    if (!mt) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
    /* operands: the address is the token with '['; values are the others (braces stripped) */
    char vals[4][TOKLEN]; int nv = 0; const char *addr = NULL;
    for (int k = 1; k < ntok; k++) {
      if (strchr(tok[k], '[')) { addr = tok[k]; continue; }
      if (nv < 4) {
        char *s = tok[k]; while (*s == '{') s++;
        snprintf(vals[nv], TOKLEN, "%s", s);
        char *e = strchr(vals[nv], '}'); if (e) *e = 0;
        if (vals[nv][0]) nv++;
      }
    }
    if (!addr || nv != vec) { snprintf(c->fail, sizeof(c->fail), "memory operands of %s", op); return 2; }
    int es = tybits(mt) < 0 ? -tybits(mt) / 8 : tybits(mt) / 8;
    int p; const char *pty;
    if (!strcmp(space, "shared")) { p = shared_ptr(c, addr); CK(p); pty = "ptr addrspace(3)"; }
    else if (!strcmp(space, "param")) {
      char base[TOKLEN]; long long poff = 0; int pi = -1;
      if (split_addr(addr, base, sizeof base, &poff)) { snprintf(c->fail, sizeof(c->fail), "ld.param from %s", addr); return 2; }
      for (int k = 0; k < c->nparams; k++) if (!strcmp(base, c->params[k].name)) pi = k;
      if (pi < 0 && !is_ld) {          /* a call's argument slot: only vprintf calls are accepted (enforced at the call) */
        if (!strcmp(base, "param0")) { const char *s0 = regsym_get(c, vals[0]); snprintf(c->pf_fmt, sizeof c->pf_fmt, "%.*s", (int)sizeof c->pf_fmt - 1, s0 ? s0 : ""); }
        else if (!strcmp(base, "param1")) { c->pf_args = get_val(c, vals[0], "i64"); CK(c->pf_args); }
        return 0;
      }
      if (pi < 0 || !c->params[pi].byval || !is_ld) { snprintf(c->fail, sizeof(c->fail), "%s from %s", op, addr); return 2; }
      p = c->tmp++; pty = "ptr";
      sb_put(&c->out, "  %%t%d = getelementptr i8, ptr %%%s, i64 %lld\n", p, c->params[pi].name, poff);
    } else {
      char base[TOKLEN]; long long off;
      if (split_addr(addr, base, sizeof base, &off)) { snprintf(c->fail, sizeof(c->fail), "unsupported address %s", addr); return 2; }
      int a = get_val(c, base, "i64"); CK(a);
      if (off) { int b = c->tmp++; sb_put(&c->out, "  %%t%d = add i64 %%t%d, %lld\n", b, a, off); a = b; }
      pty = !strcmp(space, "global") ? "ptr addrspace(1)" : !strcmp(space, "local") ? "ptr" : "ptr addrspace(4)";
      p = c->tmp++;
      sb_put(&c->out, "  %%t%d = inttoptr i64 %%t%d to %s\n", p, a, pty);
    }
    for (int k = 0; k < vec; k++) {
      int pk = p;
      if (k) { pk = c->tmp++; sb_put(&c->out, "  %%t%d = getelementptr i8, %s %%t%d, i64 %d\n", pk, pty, p, k * es); }
      if (is_ld) {
        int v = c->tmp++;
        sb_put(&c->out, "  %%t%d = load %s, %s %%t%d, align %d\n", v, mt, pty, pk, es);
        const char *dt = slot_type_of(c, vals[k]);
        if (dt && tybits(mt) > 1 && tybits(dt) > tybits(mt) && sgn) {
          int w = c->tmp++; sb_put(&c->out, "  %%t%d = sext %s %%t%d to %s\n", w, mt, v, dt); v = w;
          CK(put_val(c, vals[k], dt, v));
        } else CK(put_val(c, vals[k], mt, v));
      } else {
        int v = get_val(c, vals[k], mt); CK(v);
        sb_put(&c->out, "  store %s %%t%d, %s %%t%d, align %d\n", mt, v, pty, pk, es);
      }
    }
    return 0;
  }
  if (!strcmp(op, "nanosleep.u32")) return 0;
  if (!strcmp(op, "brev.b32")) {
    int v = get_val(c, o2, "i32"); CK(v);
    static const unsigned mk[5] = {0x55555555u, 0x33333333u, 0x0f0f0f0fu, 0x00ff00ffu, 0x0000ffffu};
    for (int k = 0; k < 5; k++) {          /* v = ((v >> s) & m) | ((v & m) << s), s = 1, 2, 4, 8, 16 */
      int sh = 1 << k, a = c->tmp++, b = c->tmp++, d = c->tmp++, e = c->tmp++, f = c->tmp++;
      sb_put(&c->out, "  %%t%d = lshr i32 %%t%d, %d\n  %%t%d = and i32 %%t%d, %d\n  %%t%d = and i32 %%t%d, %d\n"
             "  %%t%d = shl i32 %%t%d, %d\n  %%t%d = or i32 %%t%d, %%t%d\n",
             a, v, sh, b, a, (int)mk[k], d, v, (int)mk[k], e, d, sh, f, b, e);
      v = f;
    }
    CK(put_val(c, o1, "i32", v));
    return 0;
  }      /* PTX: suspends for AT MOST the given time; a no-op is valid */
  /* shared-memory atomic add (atom returns the old value; red discards it): workgroup scope, relaxed */
  if (!strncmp(op, "atom.shared.add.", 16) || !strncmp(op, "red.shared.add.", 15)) {
    int red = op[0] == 'r';
    const char *ty = op_type(op);
    if (!ty || (strcmp(ty, "i32") && strcmp(ty, "float"))) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
    int p = shared_ptr(c, red ? o1 : o2); CK(p);
    int v = get_val(c, red ? o2 : o3, ty); CK(v);
    int r = c->tmp++;
    sb_put(&c->out, "  %%t%d = atomicrmw %s ptr addrspace(3) %%t%d, %s %%t%d syncscope(\"workgroup\") monotonic, align 4\n",
           r, strcmp(ty, "float") ? "add" : "fadd", p, ty, v);
    if (!red) CK(put_val(c, o1, ty, r));
    return 0;
  }
  if (!strcmp(op, "red.global.add.u32") || !strcmp(op, "red.global.add.s32") || !strcmp(op, "red.global.add.f32")) {
    const char *ty = op_type(op);                      /* red = reduction without a result: atomicrmw, value discarded */
    int p = global_ptr(c, o1); CK(p);
    int v = get_val(c, o2, ty); CK(v);
    int r = c->tmp++;
    sb_put(&c->out, "  %%t%d = atomicrmw %s ptr addrspace(1) %%t%d, %s %%t%d syncscope(\"device\") monotonic, align 4\n",
           r, strcmp(ty, "float") ? "add" : "fadd", p, ty, v);
    return 0;
  }
  if (!strcmp(op, "atom.global.add.u32") || !strcmp(op, "atom.global.add.s32") || !strcmp(op, "atom.global.add.f32")) {
    const char *ty = op_type(op);
    int p = global_ptr(c, o2); CK(p);
    int v = get_val(c, o3, ty); CK(v);
    int r = c->tmp++;
    /* CUDA atomicAdd: relaxed, device scope (returns the old value) */
    sb_put(&c->out, "  %%t%d = atomicrmw %s ptr addrspace(1) %%t%d, %s %%t%d syncscope(\"device\") monotonic, align 4\n",
           r, strcmp(ty, "float") ? "add" : "fadd", p, ty, v);
    CK(put_val(c, o1, ty, r));
    return 0;
  }
  if (!strcmp(op, "bar.sync") || !strcmp(op, "barrier.sync") || !strcmp(op, "bar.sync.aligned")) {
    if (o1[0] && strcmp(o1, "0")) { snprintf(c->fail, sizeof(c->fail), "named barrier %s unsupported", o1); return 2; }
    if (ntok > 2) { snprintf(c->fail, sizeof(c->fail), "bar.sync with a thread count unsupported"); return 2; }
    /* __syncthreads orders shared AND global memory within the block: CLK_LOCAL | CLK_GLOBAL */
    sb_put(&c->out, "  call spir_func void @_Z7barrierj(i32 3) #0\n");   /* #0 = convergent: never duplicated into divergent paths */
    c->uses_barrier = 1;
    return 0;
  }

  /* ---- warp shuffles: PTX ISA 9.7.10.6, ISA-exact ----------------------------------
     lane = laneid; bval = b[4:0]; cval = c[4:0]; segmask = c[12:8]
     maxLane = (lane & segmask) | (cval & ~segmask); minLane = lane & segmask
     up: j = lane - bval, p = j >= maxLane | down: j = lane + bval, p = j <= maxLane
     bfly: j = lane ^ bval, p = j <= maxLane | idx: j = minLane | (bval & ~segmask), p = j <= maxLane
     if (!p) j = lane; d = a[j]; optional dest predicate = p.
     Lowered to an Intel sub-group shuffle with the sub-group size REQUIRED to be 32 (one CUDA warp). */
  if (!strncmp(op, "shfl.", 5)) {
    const char *mode = strstr(op, ".up.") ? "up" : strstr(op, ".down.") ? "down"
                     : strstr(op, ".bfly.") ? "bfly" : strstr(op, ".idx.") ? "idx" : NULL;
    if (!mode || !strstr(op, ".b32")) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
    /* a partial member mask only names the participating lanes; reading a lane outside it is undefined in CUDA, so a
       full sub-group shuffle gives every participating lane the exact CUDA value (the mask needs no code) */
    if (ntok < 5 || ntok > 6) { snprintf(c->fail, sizeof(c->fail), "shfl operand count %d", ntok - 1); return 2; }
    char dst[TOKLEN], pdst[TOKLEN] = "";
    snprintf(dst, sizeof dst, "%s", o1);
    char *bar = strchr(dst, '|');
    if (bar) { *bar = 0; snprintf(pdst, sizeof pdst, "%s", bar + 1); }
    const char *dty = slot_type_of(c, dst);
    if (!dty || (strcmp(dty, "float") && strcmp(dty, "i32"))) { snprintf(c->fail, sizeof(c->fail), "shfl destination %s", dst); return 2; }
    c->uses_subgroups = 1;
    int a = get_val(c, o2, dty); CK(a);
    int b = get_val(c, o3, "i32"); CK(b);
    int cv = get_val(c, o4, "i32"); CK(cv);
    int t = c->tmp;
    sb_put(&c->out, "  %%t%d = call spir_func i32 @_Z22get_sub_group_local_idv()\n", t);       /* lane */
    sb_put(&c->out, "  %%t%d = and i32 %%t%d, 31\n", t + 1, b);                                     /* bval */
    sb_put(&c->out, "  %%t%d = and i32 %%t%d, 31\n", t + 2, cv);                                    /* cval */
    sb_put(&c->out, "  %%t%d = lshr i32 %%t%d, 8\n", t + 3, cv);
    sb_put(&c->out, "  %%t%d = and i32 %%t%d, 31\n", t + 4, t + 3);                                 /* segmask */
    sb_put(&c->out, "  %%t%d = and i32 %%t%d, %%t%d\n", t + 5, t, t + 4);                          /* minLane */
    sb_put(&c->out, "  %%t%d = xor i32 %%t%d, -1\n", t + 6, t + 4);                                 /* ~segmask */
    sb_put(&c->out, "  %%t%d = and i32 %%t%d, %%t%d\n", t + 7, t + 2, t + 6);
    sb_put(&c->out, "  %%t%d = or i32 %%t%d, %%t%d\n", t + 8, t + 5, t + 7);                       /* maxLane */
    if (!strcmp(mode, "up"))   { sb_put(&c->out, "  %%t%d = sub i32 %%t%d, %%t%d\n", t + 9, t, t + 1);
                                 sb_put(&c->out, "  %%t%d = icmp sge i32 %%t%d, %%t%d\n", t + 10, t + 9, t + 8); }
    if (!strcmp(mode, "down")) { sb_put(&c->out, "  %%t%d = add i32 %%t%d, %%t%d\n", t + 9, t, t + 1);
                                 sb_put(&c->out, "  %%t%d = icmp sle i32 %%t%d, %%t%d\n", t + 10, t + 9, t + 8); }
    if (!strcmp(mode, "bfly")) { sb_put(&c->out, "  %%t%d = xor i32 %%t%d, %%t%d\n", t + 9, t, t + 1);
                                 sb_put(&c->out, "  %%t%d = icmp sle i32 %%t%d, %%t%d\n", t + 10, t + 9, t + 8); }
    if (!strcmp(mode, "idx"))  { sb_put(&c->out, "  %%t%d = and i32 %%t%d, %%t%d\n", t + 11, t + 1, t + 6);
                                 sb_put(&c->out, "  %%t%d = or i32 %%t%d, %%t%d\n", t + 9, t + 5, t + 11);
                                 sb_put(&c->out, "  %%t%d = icmp sle i32 %%t%d, %%t%d\n", t + 10, t + 9, t + 8); }
    sb_put(&c->out, "  %%t%d = select i1 %%t%d, i32 %%t%d, i32 %%t%d\n", t + 12, t + 10, t + 9, t); /* j */
    if (!strcmp(dty, "float"))
      sb_put(&c->out, "  %%t%d = call spir_func float @_Z23intel_sub_group_shufflefj(float %%t%d, i32 %%t%d) #0\n", t + 13, a, t + 12);
    else
      sb_put(&c->out, "  %%t%d = call spir_func i32 @_Z23intel_sub_group_shuffleij(i32 %%t%d, i32 %%t%d) #0\n", t + 13, a, t + 12);
    c->tmp = t + 14;
    CK(put_val(c, dst, dty, t + 13));
    if (pdst[0]) CK(put_val(c, pdst, "i1", t + 10));
    return 0;
  }

  /* ---- address space conversion (flat: identity) --------------------------------- */
  if (!strcmp(op, "cvta.local.u64") || !strcmp(op, "cvta.to.local.u64")) {
    /* private address (i64 of a ptr) <-> generic address (i64 of a ptr addrspace(4)) */
    int to_generic = !strcmp(op, "cvta.local.u64");
    int v = get_val(c, o2, "i64"); CK(v);
    int a = c->tmp++, b = c->tmp++, r = c->tmp++;
    sb_put(&c->out, "  %%t%d = inttoptr i64 %%t%d to %s\n", a, v, to_generic ? "ptr" : "ptr addrspace(4)");
    sb_put(&c->out, "  %%t%d = addrspacecast %s %%t%d to %s\n", b, to_generic ? "ptr" : "ptr addrspace(4)", a,
           to_generic ? "ptr addrspace(4)" : "ptr");
    sb_put(&c->out, "  %%t%d = ptrtoint %s %%t%d to i64\n", r, to_generic ? "ptr addrspace(4)" : "ptr", b);
    CK(put_val(c, o1, "i64", r));
    return 0;
  }
  if (!strcmp(op, "cvta.shared.u64")) {             /* shared offset -> generic address */
    if (c->nshared == 0 && !c->uses_dyn) { snprintf(c->fail, sizeof(c->fail), "cvta.shared with no shared memory"); return 2; }
    int v = get_val(c, o2, "i32"); CK(v);
    int p = shared_gep(c, v); CK(p);
    int g = c->tmp++, r = c->tmp++;
    sb_put(&c->out, "  %%t%d = addrspacecast ptr addrspace(3) %%t%d to ptr addrspace(4)\n", g, p);
    sb_put(&c->out, "  %%t%d = ptrtoint ptr addrspace(4) %%t%d to i64\n", r, g);
    CK(put_val(c, o1, "i64", r));
    return 0;
  }
  if (!strcmp(op, "cvta.to.shared.u64")) {          /* generic address -> shared offset (generic arithmetic) */
    if (c->nshared == 0 && !c->uses_dyn) { snprintf(c->fail, sizeof(c->fail), "cvta.to.shared with no shared memory"); return 2; }
    int v = get_val(c, o2, "i64"); CK(v);
    int r = c->tmp++;
    if (c->nshared) {
      int b = c->tmp++, bi = c->tmp++;
      sb_put(&c->out, "  %%t%d = addrspacecast ptr addrspace(3) @__bca_shared to ptr addrspace(4)\n", b);
      sb_put(&c->out, "  %%t%d = ptrtoint ptr addrspace(4) %%t%d to i64\n", bi, b);
      sb_put(&c->out, "  %%t%d = sub i64 %%t%d, %%t%d\n", r, v, bi);
    }
    if (c->uses_dyn) {
      int b = c->tmp++, bi = c->tmp++, d = c->tmp++, dd = c->tmp++;
      sb_put(&c->out, "  %%t%d = addrspacecast ptr addrspace(3) %%__bca_dynsmem to ptr addrspace(4)\n", b);
      sb_put(&c->out, "  %%t%d = ptrtoint ptr addrspace(4) %%t%d to i64\n", bi, b);
      sb_put(&c->out, "  %%t%d = sub i64 %%t%d, %%t%d\n", d, v, bi);
      sb_put(&c->out, "  %%t%d = add i64 %%t%d, %d\n", dd, d, DYN_SHARED_BASE);
      if (c->nshared) {     /* inside the static pool -> its offset, else the dynamic block's */
        int k = c->tmp++, s2 = c->tmp++;
        sb_put(&c->out, "  %%t%d = icmp ult i64 %%t%d, %d\n", k, r, c->shared_bytes);
        sb_put(&c->out, "  %%t%d = select i1 %%t%d, i64 %%t%d, i64 %%t%d\n", s2, k, r, dd);
        r = s2;
      } else r = dd;
    }
    CK(put_val(c, o1, "i64", r));
    return 0;
  }
  if (!strcmp(op, "cvta.global.u64")) {     /* SVM: a global address is its own generic address */
    int v = get_val(c, o2, "i64"); CK(v);
    CK(put_val(c, o1, "i64", v));
    regsym_set(c, o1, regsym_get(c, o2));
    return 0;
  }
  if (!strcmp(op, "cvta.to.global.u64")) {
    int v = get_val(c, o2, "i64"); CK(v);
    CK(put_val(c, o1, "i64", v));
    return 0;
  }

  /* ---- control flow ---------------------------------------------------------------- */
  if (!strcmp(op, "bra") || !strcmp(op, "bra.uni")) {
    sb_put(&c->out, "  br label %%%s\n", o1[0] == '$' ? o1 + 1 : o1);
    return 1; /* terminated */
  }
  if (!strcmp(op, "ret") || !strcmp(op, "exit")) {           /* exit ends the thread: in a kernel, the same as ret */
    sb_put(&c->out, "  ret void\n");
    return 1;
  }
  if (!strcmp(op, "trap")) {          /* CUDA __trap(): the launch fails. Here: flag bit 0 for the host, end the thread */
    int r = c->tmp++;
    sb_put(&c->out, "  %%t%d = atomicrmw or ptr addrspace(1) %%__bca_abort, i32 1 syncscope(\"device\") monotonic, align 4\n", r);
    sb_put(&c->out, "  ret void\n");
    return 1;
  }
  if (!strncmp(op, "call", 4)) {
    const char *callee = NULL;
    for (int k = 1; k < ntok; k++) if (tok[k][0] != '(' && tok[k][0] != ')') { callee = tok[k]; break; }
    if (!callee || strcmp(callee, "vprintf")) {
      snprintf(c->fail, sizeof(c->fail), "call to %s unsupported (only vprintf)", callee ? callee : "?"); return 2;
    }
    /* device printf: bit 1 in the flags + one record {fmt_id, bytes, block, thread, args[A], str[NS][256]} in the
       hidden buffer (header {flags, cursor, capacity, dropped}); the host formats it as NVIDIA does (tools/bca_printf.py) */
    int r = c->tmp++;
    sb_put(&c->out, "  %%t%d = atomicrmw or ptr addrspace(1) %%__bca_abort, i32 2 syncscope(\"device\") monotonic, align 4\n", r);
    c->after_vprintf = 1;
    unsigned char fb[4096]; int fn = c->pf_fmt[0] ? global_bytes(c->ptx, c->pf_fmt, fb, sizeof fb) : -1;
    int soff[32], ns = 0, A = fn >= 0 ? printf_layout(fb, fn, soff, &ns) : -1;
    if (fn < 0 || A < 0 || c->pf_args < 0) {
      snprintf(c->fail, sizeof(c->fail), "vprintf with an untraceable format/arguments (format %s)", c->pf_fmt[0] ? c->pf_fmt : "?"); return 2;
    }
    unsigned fid = fnv1a(fb, fn);
    int A4 = (A + 3) / 4 * 4, REC = (16 + A4 + 256 * ns + 7) / 8 * 8;
    int L = c->tmp; c->tmp += 4;                        /* label ids: ok, drop, done, string loops */
    int b = c->tmp++, cp = c->tmp++, off = c->tmp++, kp = c->tmp++, cap = c->tmp++, e = c->tmp++, ok = c->tmp++;
    sb_put(&c->out, "  %%t%d = ptrtoint ptr addrspace(1) %%__bca_abort to i64\n", b);
    sb_put(&c->out, "  %%t%d = getelementptr i8, ptr addrspace(1) %%__bca_abort, i64 4\n", cp);
    sb_put(&c->out, "  %%t%d = atomicrmw add ptr addrspace(1) %%t%d, i32 %d syncscope(\"device\") monotonic, align 4\n", off, cp, REC);
    sb_put(&c->out, "  %%t%d = getelementptr i8, ptr addrspace(1) %%__bca_abort, i64 8\n", kp);
    sb_put(&c->out, "  %%t%d = load i32, ptr addrspace(1) %%t%d, align 4\n", cap, kp);
    sb_put(&c->out, "  %%t%d = add i32 %%t%d, %d\n  %%t%d = icmp ule i32 %%t%d, %%t%d\n", e, off, REC, ok, e, cap);
    sb_put(&c->out, "  br i1 %%t%d, label %%pfok%d, label %%pfdrop%d\npfdrop%d:\n", ok, L, L, L);
    { int dp = c->tmp++, dr = c->tmp++;
      sb_put(&c->out, "  %%t%d = getelementptr i8, ptr addrspace(1) %%__bca_abort, i64 12\n", dp);
      sb_put(&c->out, "  %%t%d = atomicrmw add ptr addrspace(1) %%t%d, i32 %d syncscope(\"device\") monotonic, align 4\n", dr, dp, REC);
      sb_put(&c->out, "  br label %%pfdone%d\npfok%d:\n", L, L); }
    /* record base (global) and the linear block / thread ids */
    int oz = c->tmp++, rb = c->tmp++;
    sb_put(&c->out, "  %%t%d = zext i32 %%t%d to i64\n  %%t%d = add i64 %%t%d, 16\n", oz, off, rb, oz);
    int rbb = c->tmp++; sb_put(&c->out, "  %%t%d = add i64 %%t%d, %%t%d\n", rbb, rb, b); rb = rbb;
    int ids[12];
    static const char *fns[4] = { "_Z12get_group_idj", "_Z14get_num_groupsj", "_Z12get_local_idj", "_Z14get_local_sizej" };
    for (int k = 0; k < 12; k++) {
      ids[k] = c->tmp++;
      sb_put(&c->out, "  %%t%d.w = call spir_func i64 @%s(i32 %d)\n  %%t%d = trunc i64 %%t%d.w to i32\n", ids[k], fns[k / 3], k % 3, ids[k], ids[k]);
    }
    int lin[2];
    for (int w = 0; w < 2; w++) {            /* x + nx*(y + ny*z) */
      int I0 = ids[6 * w], I1 = ids[6 * w + 1], I2 = ids[6 * w + 2], N0 = ids[6 * w + 3], N1 = ids[6 * w + 4];
      int a1 = c->tmp++, a2 = c->tmp++, a3 = c->tmp++, a4 = c->tmp++;
      sb_put(&c->out, "  %%t%d = mul i32 %%t%d, %%t%d\n  %%t%d = add i32 %%t%d, %%t%d\n  %%t%d = mul i32 %%t%d, %%t%d\n"
             "  %%t%d = add i32 %%t%d, %%t%d\n", a1, N1, I2, a2, I1, a1, a3, N0, a2, a4, I0, a3);
      lin[w] = a4;
    }
    /* ids[] order: group 0..2, num_groups 0..2, local 0..2, local_size 0..2 -> rearrange for the formula above */
    (void)0;
    { int hv[4], cst[2]; cst[0] = c->tmp++; cst[1] = c->tmp++;
      sb_put(&c->out, "  %%t%d = add i32 0, %u\n  %%t%d = add i32 0, %d\n", cst[0], fid, cst[1], REC);
      hv[0] = cst[0]; hv[1] = cst[1]; hv[2] = lin[0]; hv[3] = lin[1];
      for (int k = 0; k < 4; k++) {
        int a = c->tmp++, p = c->tmp++;
        sb_put(&c->out, "  %%t%d = add i64 %%t%d, %d\n  %%t%d = inttoptr i64 %%t%d to ptr addrspace(1)\n"
               "  store volatile i32 %%t%d, ptr addrspace(1) %%t%d, align 4\n", a, rb, 4 * k, p, a, hv[k], p);
      } }
    for (int k = 0; k < A4 / 4; k++) {     /* the packed CUDA arguments, word by word (generic -> global) */
      int sa = c->tmp++, sp = c->tmp++, v = c->tmp++, da = c->tmp++, dp = c->tmp++;
      sb_put(&c->out, "  %%t%d = add i64 %%t%d, %d\n  %%t%d = inttoptr i64 %%t%d to ptr addrspace(4)\n"
             "  %%t%d = load volatile i32, ptr addrspace(4) %%t%d, align 4\n  %%t%d = add i64 %%t%d, %d\n"
             "  %%t%d = inttoptr i64 %%t%d to ptr addrspace(1)\n  store volatile i32 %%t%d, ptr addrspace(1) %%t%d, align 4\n",
             sa, c->pf_args, 4 * k, sp, sa, v, sp, da, rb, 16 + 4 * k, dp, da, v, dp);
      /* volatile: keeps the SLP vectoriser from fusing the word copies into e.g. <11 x i32>, which llvm-spirv rejects */
    }
    for (int s = 0; s < ns; s++) {         /* %s: bounded copy (255 + NUL); NULL -> {0, 1} marker */
      int pa = c->tmp++, pp = c->tmp++, ptr = c->tmp++, isn = c->tmp++, sl = c->tmp++;
      int Ls = c->tmp; c->tmp += 4;
      sb_put(&c->out, "  %%t%d = add i64 %%t%d, %d\n  %%t%d = inttoptr i64 %%t%d to ptr addrspace(4)\n"
             "  %%t%d = load i64, ptr addrspace(4) %%t%d, align 8\n  %%t%d = icmp eq i64 %%t%d, 0\n  %%t%d = add i64 %%t%d, %d\n",
             pa, c->pf_args, soff[s], pp, pa, ptr, pp, isn, ptr, sl, rb, 16 + A4 + 256 * s);
      sb_put(&c->out, "  br i1 %%t%d, label %%pfnul%d, label %%pfcpy%d\npfnul%d:\n", isn, Ls, Ls, Ls);
      { int q0 = c->tmp++, q1 = c->tmp++, q2 = c->tmp++;
        sb_put(&c->out, "  %%t%d = inttoptr i64 %%t%d to ptr addrspace(1)\n  store i8 0, ptr addrspace(1) %%t%d, align 1\n"
               "  %%t%d = add i64 %%t%d, 1\n  %%t%d = inttoptr i64 %%t%d to ptr addrspace(1)\n  store i8 1, ptr addrspace(1) %%t%d, align 1\n"
               "  br label %%pfsend%d\npfcpy%d:\n  store i32 0, ptr %%pf.i, align 4\n  br label %%pfloop%d\npfloop%d:\n",
               q0, sl, q0, q1, sl, q2, q1, q2, Ls, Ls, Ls, Ls); }
      { int i = c->tmp++, iz = c->tmp++, ga = c->tmp++, gp = c->tmp++, ch = c->tmp++, da = c->tmp++, dp = c->tmp++, i1 = c->tmp++,
            nz = c->tmp++, lt = c->tmp++, cont = c->tmp++;
        sb_put(&c->out, "  %%t%d = load i32, ptr %%pf.i, align 4\n  %%t%d = zext i32 %%t%d to i64\n  %%t%d = add i64 %%t%d, %%t%d\n"
               "  %%t%d = inttoptr i64 %%t%d to ptr addrspace(4)\n  %%t%d = load i8, ptr addrspace(4) %%t%d, align 1\n"
               "  %%t%d = add i64 %%t%d, %%t%d\n  %%t%d = inttoptr i64 %%t%d to ptr addrspace(1)\n  store i8 %%t%d, ptr addrspace(1) %%t%d, align 1\n",
               i, iz, i, ga, ptr, iz, gp, ga, ch, gp, da, sl, iz, dp, da, ch, dp);
        sb_put(&c->out, "  %%t%d = add i32 %%t%d, 1\n  store i32 %%t%d, ptr %%pf.i, align 4\n  %%t%d = icmp ne i8 %%t%d, 0\n"
               "  %%t%d = icmp ult i32 %%t%d, 255\n  %%t%d = and i1 %%t%d, %%t%d\n  br i1 %%t%d, label %%pfloop%d, label %%pfend%d\npfend%d:\n",
               i1, i, i1, nz, ch, lt, i1, cont, nz, lt, cont, Ls, Ls, Ls); }
      { int ta = c->tmp++, tp = c->tmp++;
        sb_put(&c->out, "  %%t%d = add i64 %%t%d, 255\n  %%t%d = inttoptr i64 %%t%d to ptr addrspace(1)\n  store i8 0, ptr addrspace(1) %%t%d, align 1\n"
               "  br label %%pfsend%d\npfsend%d:\n", ta, sl, tp, ta, tp, Ls, Ls); }
    }
    sb_put(&c->out, "  br label %%pfdone%d\npfdone%d:\n", L, L);
    c->pf_fmt[0] = 0; c->pf_args = -1;
    return 0;
  }

  snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op);
  return 2;
#undef CK
}

static int exec_stmt(ctx *c, char tok[][TOKLEN], int ntok) {
  /* bare-named scoped registers (cuda_fp16 inline asm: `.reg .f16 low,high; mov.b32 {low,high}, %1;`) are
     registered as %name: rewrite matching operand tokens, keeping their braces */
  for (int k = 1; k < ntok; k++) {
    char *s = tok[k]; int lb = 0; while (s[lb] == '{') lb++;
    char core[TOKLEN]; snprintf(core, sizeof core, "%s", s + lb);
    size_t cl = strlen(core); char tail[8] = ""; size_t tl = 0;
    while (cl && (core[cl - 1] == '}' || core[cl - 1] == ';')) { if (tl < 7) { memmove(tail + 1, tail, tl + 1); tail[0] = core[cl - 1]; tl++; } core[--cl] = 0; }
    if (!cl || core[0] == '%' || core[0] == '[' || isdigit((unsigned char)core[0]) || core[0] == '-') continue;
    char *bar = strchr(core, '|');
    if (bar) {                                     /* shfl `r0|p`: rewrite each half (`%r0|%p`) */
      *bar = 0;
      char part[2][TOKLEN]; const char *src[2] = {core, bar + 1};
      for (int h = 0; h < 2; h++) {
        snprintf(part[h], TOKLEN, "%.300s", src[h]);
        for (int i = 0; i < c->nnamed; i++)
          if (src[h][0] != '%' && c->named[i].name[0] == '%' && !strcmp(c->named[i].name + 1, src[h])) {
            snprintf(part[h], TOKLEN, "%%%.300s", src[h]); break;
          }
      }
      char nt[TOKLEN]; snprintf(nt, sizeof nt, "%.*s%.240s|%.240s%.7s", lb, s, part[0], part[1], tail);
      snprintf(tok[k], TOKLEN, "%s", nt);
      continue;
    }
    for (int i = 0; i < c->nnamed; i++)
      if (c->named[i].name[0] == '%' && !strcmp(c->named[i].name + 1, core)) {
        char nt[TOKLEN]; snprintf(nt, sizeof nt, "%.*s%%%.300s%.7s", lb, s, core, tail);
        snprintf(tok[k], TOKLEN, "%s", nt); break;
      }
  }
  char *f = strstr(tok[0], ".ftz");
  c->ftz = 0;
  if (f && strstr(tok[0], "f32")) { memmove(f, f + 4, strlen(f + 4) + 1); c->ftz = 1; }
  /* ld.volatile / st.volatile (CUB warp-synchronous scans, cross-block flags): the plain form, every emitted memory
     access marked volatile so LLVM can neither cache, merge nor drop it */
  char *vq = (!strncmp(tok[0], "ld.", 3) || !strncmp(tok[0], "st.", 3)) ? strstr(tok[0], ".volatile") : NULL;
  if (vq) memmove(vq, vq + 9, strlen(vq + 9) + 1);
  /* ld/st.relaxed.{cta,gpu,sys}: aligned 32/64-bit accesses are single transactions on the device; kept as volatile
     accesses (ordering comes from the fences CUB places around them, which are translated) */
  if (!vq && (!strncmp(tok[0], "ld.", 3) || !strncmp(tok[0], "st.", 3))) {
    static const char *rel[] = {".relaxed.gpu", ".relaxed.sys", ".relaxed.cta"};
    for (int ri = 0; ri < 3 && !vq; ri++) {
      char *rq = strstr(tok[0], rel[ri]);
      if (rq) { memmove(rq, rq + 12, strlen(rq + 12) + 1); vq = rq; }
    }
  }
  size_t start = c->out.len;
  int r = exec_stmt_core(c, tok, ntok);
  c->ftz = 0;
  if (vq && r == 0) {
    sbuf vb = {0};
    const char *q = c->out.buf + start;
    while (*q) {
      if (!strncmp(q, " = load ", 8) && strncmp(q + 8, "volatile", 8)) { sb_put(&vb, " = load volatile "); q += 8; continue; }
      if (!strncmp(q, "  store ", 8) && strncmp(q + 8, "volatile", 8)) { sb_put(&vb, "  store volatile "); q += 8; continue; }
      sb_put(&vb, "%c", *q++);
    }
    c->out.len = start; c->out.buf[start] = 0;
    if (vb.buf) { sb_put(&c->out, "%s", vb.buf); free(vb.buf); }
  }
  return r;
}

/* ---- the translator entry -------------------------------------------------------- */
static int translate_body(ctx *cp, const char *ptx, size_t ptx_len, const char *kernel_name, char *out, size_t out_cap,
                          char **out_alloc, size_t *out_len, char *err, size_t err_cap) {
#define c (*cp)
  (void)ptx_len;
  c.fail[0] = 0;

  /* locate the requested .entry */
  char entry_pat[192];
  snprintf(entry_pat, sizeof entry_pat, ".entry %s(", kernel_name);
  const char *entry = strstr(ptx, entry_pat);
  if (!entry) { snprintf(err, err_cap, "kernel %s not found in PTX", kernel_name); return -1; }
  const char *brace = strchr(entry, '{');
  if (!brace) { snprintf(err, err_cap, "entry %s has no body", kernel_name); return -1; }
  /* body ends at the MATCHING brace (files may hold several kernels) */
  const char *end = NULL;
  {
    int depth = 0;
    for (const char *q = brace; *q; q++) {
      if (*q == '{') depth++;
      else if (*q == '}' && --depth == 0) { end = q; break; }
    }
    if (!end) { snprintf(err, err_cap, "entry %s body is not closed", kernel_name); return -1; }
  }

  /* parse the parameter list: lines between '(' and ')' of the signature */
  const char *paren = strchr(entry, '(');
  const char *sig_end = paren ? strchr(paren, ')') : NULL;
  if (!paren || !sig_end) { snprintf(err, err_cap, "entry %s has no signature", kernel_name); return -1; }
  for (const char *p = paren + 1; p < sig_end;) {
    const char *nl = strchr(p, '\n');
    if (!nl || nl > sig_end) nl = sig_end;
    size_t len = (size_t)(nl - p);
    while (p < nl && (*p == ' ' || *p == '\t')) { p++; len--; }   /* nvcc indents with tabs */
    if (len > 0 && len < LINE_MAX && strncmp(p, ".param", 6) == 0) {
      char line[LINE_MAX];
      memcpy(line, p, len); line[len] = 0;
      /* clang's PTX dialect qualifies pointer params: `.param .u64 .ptr [.global] .align N NAME` — the qualifiers only
         describe what the pointer points at; drop them (nvcc never emits them, so its PTX parses as before) */
      {
        static const char *qual[] = {" .ptr", " .global", " .const", " .local", " .shared"};
        for (size_t qi = 0; qi < sizeof qual / sizeof *qual; qi++)
          for (char *q; (q = strstr(line, qual[qi])) && (q[strlen(qual[qi])] == ' ' || q[strlen(qual[qi])] == '\t');)
            memmove(q, q + strlen(qual[qi]), strlen(q + strlen(qual[qi])) + 1);
        char ty0[64]; int al0 = 0, used = 0;
        if (sscanf(line, ".param %63s .align %d %n", ty0, &al0, &used) == 2 && used > 0 && strcmp(ty0, ".align") != 0) {
          char rest[LINE_MAX]; snprintf(rest, sizeof rest, "%s", line + used);
          snprintf(line, sizeof line, ".param %.63s %.3900s", ty0, rest);
        }
      }
      char t2[LINE_MAX], t3[LINE_MAX];
      int al = 0, nb = 0;
      char bn[LINE_MAX];
      GROW(c.params, c.nparams, c.cparams);
      if (sscanf(line, ".param .align %d .b8 %511[^[][%d]", &al, bn, &nb) == 3 && al > 0 && nb > 0) {
        c.params[c.nparams].byval = 1; c.params[c.nparams].size = nb; c.params[c.nparams].align = al;
        c.params[c.nparams].ptype = 'S'; c.params[c.nparams].lty = "ptr";
        snprintf(c.params[c.nparams].name, NAMELEN, "%.500s", bn);
        c.nparams++;
      } else if (sscanf(line, ".param %63s %511s", t2, t3) == 2) {
        size_t tl = strlen(t3);
        while (tl && (t3[tl - 1] == ',' || t3[tl - 1] == ';')) t3[--tl] = 0;
        const char *sty = mem_type(t2 + 1);
        if (!sty) { snprintf(err, err_cap, "ptx2llvm: honesty hard-fail: unsupported parameter: %s", line); return 2; }
        c.params[c.nparams].ptype = t2[1];
        c.params[c.nparams].is_ptr = !strcmp(sty, "i64");
        c.params[c.nparams].lty = sty;
        snprintf(c.params[c.nparams].name, NAMELEN, "%.500s", t3);
        c.nparams++;
      }
    }
    if (nl >= sig_end) break;
    p = nl + 1;
  }

  /* module-scope .global data (lookup tables like iq2xxs_grid, kvalues_iq4nl; printf strings): scanned over the raw
     text because tables span very long lines. Only symbols referenced (whole word) by this kernel are defined. */
  for (const char *g = ptx; (g = strstr(g, "\n.global ")) != NULL; g++) {
    const char *gl = g + 1, *semi = strchr(gl, ';');
    if (!semi) break;
    int al = 1, w = 0; char nm[NAMELEN] = ""; long cnt = -1;
    const char *a2 = strstr(gl, ".align ");
    if (a2 && a2 < semi) al = atoi(a2 + 7);
    const char *bt = NULL;
    for (const char *x = gl; x < semi; x++)
      if (x[0] == '.' && (x[1] == 'b' || x[1] == 'u' || x[1] == 's' || x[1] == 'f') && isdigit((unsigned char)x[2])) { bt = x; break; }
    if (!bt) continue;
    w = atoi(bt + 2);
    const char *np = bt + 2; while (isdigit((unsigned char)*np)) np++; while (*np == ' ' || *np == '\t') np++;
    size_t nl3 = 0; while (np + nl3 < semi && (isalnum((unsigned char)np[nl3]) || np[nl3] == '_' || np[nl3] == '$')) nl3++;
    if (!nl3 || nl3 >= sizeof nm) continue;
    memcpy(nm, np, nl3); nm[nl3] = 0;
    const char *after = np + nl3;
    if (*after == '[') cnt = atol(after + 1);
    int used = 0;
    for (const char *f = brace; (f = strstr(f, nm)) && f < end; f++) {
      char b0 = f[-1], a0 = f[nl3];
      if (!(isalnum((unsigned char)a0) || a0 == '_' || a0 == '$') && !(isalnum((unsigned char)b0) || b0 == '_' || b0 == '$')) { used = 1; break; }
    }
    if (!used) continue;
    if ((w != 8 && w != 16 && w != 32 && w != 64) || (cnt == 0)) {
      snprintf(err, err_cap, "ptx2llvm: honesty hard-fail: unsupported .global form for %s", nm); return 2;
    }
    long n = cnt < 0 ? 1 : cnt;
    GROW(c.gdata, c.ngdata, c.cgdata);
    snprintf(c.gdata[c.ngdata].name, NAMELEN, "%s", nm);
    c.ngdata++;
    const char *eq = strchr(after, '=');
    if (!eq || eq > semi) {
      sb_put(&c.gdefs, "@\"%s\" = internal addrspace(1) global [%ld x i%d] zeroinitializer, align %d\n", nm, n, w, al);
      continue;
    }
    sb_put(&c.gdefs, "@\"%s\" = internal addrspace(1) global [%ld x i%d] [", nm, n, w);
    const char *v = eq + 1; long k = 0;
    while (v < semi && k < n) {
      while (v < semi && (*v == ' ' || *v == '\t' || *v == '\n' || *v == '{' || *v == ',' || *v == '}')) v++;
      if (v >= semi) break;
      long long val;
      if (v[0] == '0' && (v[1] == 'f' || v[1] == 'd') && isxdigit((unsigned char)v[2])) val = (long long)strtoull(v + 2, (char **)&v, 16);
      else if (isdigit((unsigned char)*v) || *v == '-') val = strtoll(v, (char **)&v, 0);
      else { snprintf(err, err_cap, "ptx2llvm: honesty hard-fail: unsupported .global initializer in %s", nm); return 2; }
      if (w < 64) val &= (1LL << w) - 1;
      sb_put(&c.gdefs, "%si%d %lld", k ? ", " : "", w, val);
      k++;
    }
    for (; k < n; k++) sb_put(&c.gdefs, "%si%d 0", k ? ", " : "", w);   /* PTX: unlisted elements are zero */
    sb_put(&c.gdefs, "], align %d\n", al);
  }
  /* dynamic shared memory: `.extern .shared .align A .b8 NAME[];` anywhere at module scope (often AFTER
     `.extern .func vprintf`, so a scan bounded by the first .func would miss it) */
  for (const char *g = ptx; (g = strstr(g, "\n.extern .shared ")) != NULL; g++) {
    const char *tl0 = g + 1, *semi = strchr(tl0, ';');
    if (!semi) break;
    const char *b8 = strstr(tl0, ".b8"), *lb = strchr(tl0, '[');
    if (!b8 || !lb || b8 > semi || lb > semi || lb[1] != ']') {
      snprintf(err, err_cap, "ptx2llvm: honesty hard-fail: unsupported .extern .shared form near: %.80s", tl0); return 2;
    }
    const char *nm = b8 + 3; while (*nm == ' ' || *nm == '\t') nm++;
    GROW(c.dyn, c.ndyn, c.cdyn);
    snprintf(c.dyn[c.ndyn], NAMELEN, "%.*s", (int)(lb - nm) < NAMELEN - 1 ? (int)(lb - nm) : NAMELEN - 1, nm);
    size_t dl = strlen(c.dyn[c.ndyn]);
    for (const char *f = brace; (f = strstr(f, c.dyn[c.ndyn])) && f < end; f++) {
      char before = f[-1], after = f[dl];
      if (!(isalnum((unsigned char)after) || after == '_' || after == '$') &&
          !(isalnum((unsigned char)before) || before == '_' || before == '$')) { c.uses_dyn = 1; break; }
    }
    c.ndyn++;
  }
  for (const char *f = brace; (f = strstr(f, "trap;")) && f < end; f++) { c.uses_abort = 1; break; }
  for (const char *f = brace; (f = strstr(f, "vprintf")) && f < end; f++) { c.uses_abort = 1; c.uses_printf = 1; break; }
  c.ptx = ptx; c.pf_args = -1;

  /* __shared__ inventory: ".shared .align A .b8 NAME[SIZE];" in the body or at module scope */
  {
    const char *scopes[2][2] = { { ptx, NULL }, { brace, end } };
    const char *first_fn = strstr(ptx, ".entry");
    const char *f2 = strstr(ptx, ".func");
    if (f2 && (!first_fn || f2 < first_fn)) first_fn = f2;
    scopes[0][1] = first_fn ? first_fn : ptx;
    for (int sc = 0; sc < 2; sc++) {
      for (const char *q = scopes[sc][0]; q && q < scopes[sc][1];) {
        const char *nl = strchr(q, '\n');
        if (!nl || nl > scopes[sc][1]) nl = scopes[sc][1];
        size_t len = (size_t)(nl - q);
        if (len > 0 && len < LINE_MAX) {
          char line[LINE_MAX];
          memcpy(line, q, len); line[len] = 0;
          char *t = line;
          while (*t == ' ' || *t == '\t') t++;
          if (sc == 1 && !strncmp(t, ".local", 6)) {
            int lal = 0, lsz = 0; char lnm[NAMELEN];
            if (sscanf(t, ".local .align %d .b8 %511[^[][%d]", &lal, lnm, &lsz) != 3 || lal <= 0 || lsz <= 0) {
              snprintf(err, err_cap, "ptx2llvm: honesty hard-fail: unsupported .local form: %s", t); return 2;
            }
            GROW(c.locals, c.nlocals, c.clocals);
            snprintf(c.locals[c.nlocals].name, NAMELEN, "%s", lnm);
            c.locals[c.nlocals].size = lsz; c.locals[c.nlocals].align = lal;
            c.nlocals++;
          }
          if (!strncmp(t, ".shared", 7)) {
            int align = 4, size = 0;
            char name[NAMELEN] = "";
            const char *al = strstr(t, ".align");
            if (al) align = atoi(al + 6);
            const char *lb = strrchr(t, '[');
            const char *b8 = strstr(t, ".b8");
            if (!b8 || !lb) {                         /* scalar: .shared [.align A] .TYPE NAME; -> b8[sizeof TYPE] */
              char ty[16] = "", nm2[NAMELEN] = ""; int al2 = 0, k2 = 0;
              if (sscanf(t, ".shared .align %d .%15s %511[^; \t]", &al2, ty, nm2) == 3 || sscanf(t, ".shared .%15s %511[^; \t]", ty, nm2) == 2) {
                k2 = (ty[1] == '8') ? 1 : !strcmp(ty + 1, "16") ? 2 : !strcmp(ty + 1, "32") ? 4 : !strcmp(ty + 1, "64") ? 8 : 0;
              }
              if (!k2 || !nm2[0] || strchr(nm2, '[')) { snprintf(err, err_cap, "ptx2llvm: honesty hard-fail: unsupported .shared form: %s", t); return 2; }
              GROW(c.shared, c.nshared, c.cshared);
              c.shared_bytes = (c.shared_bytes + (al2 ? al2 : k2) - 1) / (al2 ? al2 : k2) * (al2 ? al2 : k2);
              snprintf(c.shared[c.nshared].name, NAMELEN, "%s", nm2);
              c.shared[c.nshared].offset = c.shared_bytes; c.shared[c.nshared].size = k2;
              c.shared_bytes += k2; c.nshared++;
              goto shared_next;
            }
            const char *nm = b8 + 3;
            while (*nm == ' ') nm++;
            size_t nl2 = (size_t)(lb - nm);
            if (nl2 >= sizeof name) nl2 = sizeof name - 1;
            memcpy(name, nm, nl2); name[nl2] = 0;
            size = atoi(lb + 1);
            if (size <= 0 || align <= 0) {
              snprintf(err, err_cap, "ptx2llvm: honesty hard-fail: .shared %s", name); return 2;
            }
            int off = (c.shared_bytes + align - 1) / align * align;
            GROW(c.shared, c.nshared, c.cshared);
            snprintf(c.shared[c.nshared].name, NAMELEN, "%s", name);
            c.shared[c.nshared].offset = off;
            c.shared[c.nshared].size = size;
            c.nshared++;
            c.shared_bytes = off + size;
          }
          shared_next:;
        }
        if (nl >= scopes[sc][1]) break;
        q = nl + 1;
      }
    }
  }

  /* register inventory pre-pass: every %-register token in every statement
     gets an entry-block alloca slot (opcode-agnostic — st.global has its
     value operand in second position, predicated lines their predicate
     mid-line, so a per-token scan is the robust collector) */
  for (const char *q = brace; q < end;) {
    const char *nl = strchr(q, '\n');
    if (!nl || nl > end) nl = end;
    size_t len = (size_t)(nl - q);
    if (len > 0 && len < LINE_MAX) {
      char line[LINE_MAX];
      memcpy(line, q, len); line[len] = 0;
      char *s0 = line;
      while (*s0 == ' ' || *s0 == '\t') s0++;
      if (*s0 == '{') { s0++; while (*s0 == ' ' || *s0 == '\t') s0++; }   /* inline-asm scope opener */
      if (!strncmp(s0, ".reg", 4) && !strchr(s0, '<')) {                   /* .reg .TYPE %a, %b;  (scoped, by name) */
        /* one line may hold several `.reg` declarations AND statements (inline asm on one line:
           `{ .reg .f32 r0; .reg .pred p; shfl.sync.down.b32 r0|p, ...; @p add.f32 r0, r0, %f14; }`): each `;`-segment
           is parsed on its own; names come only from `.reg` segments; the first statement segment onward goes to the
           ordinary register pass below */
        char *seg = s0, *rest = NULL;
        while (seg && *seg) {
          char *semi = strchr(seg, ';');
          if (semi) *semi = 0;
          char *d = seg; while (*d == ' ' || *d == '\t' || *d == '{') d++;
          if (strncmp(d, ".reg", 4) != 0) { if (semi) *semi = ';'; rest = seg; break; }
          char rt[32] = ""; int consumed = 0;
          if (sscanf(d, ".reg %31s %n", rt, &consumed) == 1 && reg_decl_type(rt)) {
            for (char *r0 = strtok(d + consumed, " \t,}"); r0; r0 = strtok(NULL, " \t,}")) {
              char rb[40]; const char *r = r0;
              if (r0[0] != '%') { if (!isalpha((unsigned char)r0[0]) && r0[0] != '_') continue; snprintf(rb, sizeof rb, "%%%.30s", r0); r = rb; }
              int k = -1;
              for (int i = 0; i < c.nnamed; i++) if (!strcmp(c.named[i].name, r)) k = i;
              if (k >= 0 && strcmp(c.named[k].ty, reg_decl_type(rt))) {
                snprintf(err, err_cap, "ptx2llvm: honesty hard-fail: scoped register %s redeclared as %s", r, rt); return 2;
              }
              if (k < 0) {
                GROW(c.named, c.nnamed, c.cnamed);
                snprintf(c.named[c.nnamed].name, 32, "%.31s", r); c.named[c.nnamed].ty = reg_decl_type(rt); c.nnamed++;
              }
              slot_type_of(&c, r);
            }
          }
          seg = semi ? semi + 1 : NULL;
        }
        if (!rest) { q = nl + 1; continue; }
        s0 = rest;                                         /* statements on the same line: ordinary pass */
        while (*s0 == ' ' || *s0 == '\t') s0++;
      }
      if (*s0 == '.') { q = nl + 1; continue; } /* directives (.reg decls etc.) */
      char *t = strtok(s0, " \t,|");                         /* `|`: shfl d|p names two registers */
      while (t) {
        while (*t == '{') t++;                                    /* vector operands {%a, %b} and inline-asm scopes */
        size_t tl = strlen(t);
        while (tl && (t[tl - 1] == ';' || t[tl - 1] == '}')) t[--tl] = 0;
        if (t[0] == '%' && !strpbrk(t, "<>[]{}")) {
          char *bar = strchr(t, '|');            /* shfl d|p: two destinations */
          if (bar) { *bar = 0; slot_type_of(&c, t); if (bar[1] == '%') slot_type_of(&c, bar + 1); }
          else slot_type_of(&c, t);
        }
        t = strtok(NULL, " \t,|");
      }
    }
    if (nl >= end) break;
    q = nl + 1;
  }

  /* destination census (for constant-mask resolution): first operand of every statement is its destination */
  for (const char *q = brace; q < end;) {
    const char *nl = strchr(q, '\n');
    if (!nl || nl > end) nl = end;
    size_t len = (size_t)(nl - q);
    if (len > 0 && len < LINE_MAX) {
      char line[LINE_MAX];
      memcpy(line, q, len); line[len] = 0;
      char *s0 = line;
      while (*s0 == ' ' || *s0 == '\t') s0++;
      if (*s0 == '@') { while (*s0 && *s0 != ' ' && *s0 != '\t') s0++; while (*s0 == ' ' || *s0 == '\t') s0++; }
      if (*s0 && *s0 != '.' && *s0 != '$' && *s0 != '/' && *s0 != '}' && *s0 != '{') {
        char opw[64] = "", d[TOKLEN] = "", src[TOKLEN] = "";
        if (sscanf(s0, "%63s %95[^,;], %95[^,;]", opw, d, src) >= 2 && d[0] == '%' &&
            strncmp(opw, "st.", 3) && strncmp(opw, "bar", 3) && strncmp(opw, "bra", 3)) {
          char *bar = strchr(d, '|'); if (bar) *bar = 0;
          int k = -1;
          for (int i = 0; i < c.ndefs; i++) if (!strcmp(c.defs[i].name, d)) { k = i; break; }
          if (k < 0) { GROW(c.defs, c.ndefs, c.cdefs); k = c.ndefs++; snprintf(c.defs[k].name, 32, "%.31s", d); }
          if (k >= 0) {
            c.defs[k].writes++;
            char *sv = src; while (*sv == ' ') sv++;
            if (!strncmp(opw, "mov.", 4) && is_int_imm(sv)) { c.defs[k].has_imm = 1; c.defs[k].imm = imm_value(sv); }
            else c.defs[k].has_imm = 0;
          }
        }
      }
    }
    if (nl >= end) break;
    q = nl + 1;
  }

  /* label inventory */
  for (const char *q = brace; q < end;) {
    const char *nl = strchr(q, '\n');
    if (!nl || nl > end) nl = end;
    size_t len = (size_t)(nl - q);
    if (len > 0 && len < LINE_MAX) {
      char line[LINE_MAX];
      memcpy(line, q, len); line[len] = 0;
      char *s = line;
      while (*s == ' ' || *s == '\t') s++;
      if (is_label_line(s)) { GROW(c.labels, c.nlabels, c.clabels); label_name(s, c.labels[c.nlabels++], 64); }
    }
    if (nl >= end) break;
    q = nl + 1;
  }

  /* ---- the kernel body is generated first; the module header (declarations of exactly the builtins
     used, the pooled __shared__ allocation) is assembled after the walk ---- */
  /* launch ABI for the host runtime (libcuda_arc / libcudart_arc), as an IR comment so it never reaches the SPIR-V:
     `; bca-abi KERNEL P1,P2,...|ntid[,dyn][,abort]` with Pk = q (64-bit .u64/.s64/.b64, declared as a global pointer:
     address or integer), v<SIZE>a<ALIGN> (struct by value, raw bytes), s<BYTES> (scalar); then the hidden arguments
     in order: _ntid_x (u32 blockDim.x), the dynamic-shared __local block, the abort/printf buffer. */
  sb_put(&c.out, "; bca-abi %s ", kernel_name);
  for (int i = 0; i < c.nparams; i++) {
    const char *lt = c.params[i].lty ? c.params[i].lty : "";
    int sz = !strcmp(lt, "i8") ? 1 : (!strcmp(lt, "i16") || !strcmp(lt, "half")) ? 2 : (!strcmp(lt, "double") || !strcmp(lt, "i64")) ? 8 : 4;
    if (c.params[i].byval) sb_put(&c.out, "%sv%da%d", i ? "," : "", c.params[i].size, c.params[i].align);
    else if (c.params[i].is_ptr) sb_put(&c.out, "%sq", i ? "," : "");
    else sb_put(&c.out, "%ss%d", i ? "," : "", sz);
  }
  sb_put(&c.out, "%s|ntid%s%s\n", c.nparams ? "" : "-", c.uses_dyn ? ",dyn" : "", c.uses_abort ? ",abort" : "");
  sb_put(&c.out, "define spir_kernel void @%s(", kernel_name);
  for (int i = 0; i < c.nparams; i++) {
    if (c.params[i].byval) {
      sb_put(&c.out, "%sptr byval(<{ [%d x i8] }>) align %d %%%s", i ? ", " : "", c.params[i].size, c.params[i].align,
             c.params[i].name);
      continue;
    }
    const char *lt = c.params[i].is_ptr ? "ptr addrspace(1)" : c.params[i].lty;
    sb_put(&c.out, "%s%s %%%s", i ? ", " : "", lt, c.params[i].name);
  }
  sb_put(&c.out, "%si32 %%_ntid_x%s%s)%s {\n", c.nparams ? ", " : "", c.uses_dyn ? ", ptr addrspace(3) %__bca_dynsmem" : "",
         c.uses_abort ? ", ptr addrspace(1) %__bca_abort" : "", "@@KMD@@");
  sb_put(&c.out, "entry:\n");
  for (int i = 0; i < c.nregs; i++)
    sb_put(&c.out, "  %%slot.%s = alloca %s, align 8\n", c.regs[i].name + 1, c.regs[i].ty);
  for (int i = 0; i < c.nlocals; i++)
    sb_put(&c.out, "  %%loc.%s = alloca [%d x i8], align %d\n", c.locals[i].name, c.locals[i].size, c.locals[i].align);
  if (c.uses_printf) sb_put(&c.out, "  %%pf.i = alloca i32, align 4\n");

  /* ---- statement walk ---- */
  int terminated = 0;
  int rc = 0;
  for (const char *q = brace + 1; q < end;) {
    const char *nl = strchr(q, '\n');
    if (!nl || nl > end) nl = end;
    size_t len = (size_t)(nl - q);
    if (nl >= end && len == 0) break;
    char line[LINE_MAX];
    if (len > 0 && len < LINE_MAX) {
      memcpy(line, q, len); line[len] = 0;
      {                                     /* call.uni (retval0),\n vprintf,\n (\n param0,\n param1\n ); -> one line */
        char *c0 = line; while (*c0 == ' ' || *c0 == '\t') c0++;
        if (!strncmp(c0, "call", 4) && !strchr(c0, ';')) {
          const char *qq = nl + 1;
          while (qq < end) {
            const char *nl2 = strchr(qq, '\n'); if (!nl2 || nl2 > end) nl2 = end;
            size_t cur = strlen(line), add = (size_t)(nl2 - qq);
            if (cur + add + 2 < sizeof line) { line[cur] = ' '; memcpy(line + cur + 1, qq, add); line[cur + 1 + add] = 0; }
            nl = nl2;
            if (memchr(qq, ';', add)) break;
            qq = nl2 + 1;
          }
        }
      }
      char *s = line;
      while (*s == ' ' || *s == '\t') s++;
      if (*s == '{') { s++; while (*s == ' ' || *s == '\t') s++; }        /* inline-asm scope: { stmt; } */
      {
        size_t sl0 = strlen(s);
        while (sl0 && (s[sl0 - 1] == ' ' || s[sl0 - 1] == '\t' || s[sl0 - 1] == '\r')) s[--sl0] = 0;
        if (sl0 > 1 && s[sl0 - 1] == '}') {                                   /* "stmt; }" or "stmt;}" */
          s[--sl0] = 0;
          while (sl0 && (s[sl0 - 1] == ' ' || s[sl0 - 1] == '\t')) s[--sl0] = 0;
        }
      }
      if (*s == 0 || *s == '/' || *s == '.' || *s == '}') { q = nl + 1; continue; }

      if (is_label_line(s)) {
        char lab[64];
        label_name(s, lab, sizeof lab);
        if (!terminated) sb_put(&c.out, "  br label %%%s\n", lab);
        sb_put(&c.out, "%s:\n", lab);
        terminated = 0;
        q = nl + 1;
        continue;
      }

      /* predicated statement: @%p / @!%p <stmt>. Branch -> conditional br; anything else is
         guarded: br i1 p, %pexecN, %pskipN */
      int pred_reg = 0, pred_neg = 0, pexec = -1;
      char pred[TOKLEN] = "";
      if (*s == '@') {
        char *sp = s + 1;
        if (*sp == '!') { pred_neg = 1; sp++; }
        char *w = pred;
        while (*sp && *sp != ' ' && *sp != '\t' && (size_t)(w - pred) < sizeof pred - 1) *w++ = *sp++;
        *w = 0;
        while (*sp == ' ' || *sp == '\t') sp++;
        if (pred[0] != '%' && *sp) {                         /* bare scoped predicate (inline asm `.reg .pred p;`) */
          for (int i = 0; i < c.nnamed; i++)
            if (c.named[i].name[0] == '%' && !strcmp(c.named[i].name + 1, pred)) {
              char t2[TOKLEN]; snprintf(t2, sizeof t2, "%%%.500s", pred); snprintf(pred, sizeof pred, "%s", t2); break;
            }
        }
        if (pred[0] != '%' || !*sp) { snprintf(c.fail, sizeof(c.fail), "bad predicated stmt: %s", s); rc = 2; break; }
        pred_reg = 1;
        s = sp;
        if (!strncmp(s, "bra", 3) && (s[3] == ' ' || s[3] == '\t' || !strncmp(s + 3, ".uni", 4))) {
          char lab[96];
          char *lp = s + 3;
          if (!strncmp(lp, ".uni", 4)) lp += 4;
          while (*lp == ' ' || *lp == '\t') lp++;
          snprintf(lab, sizeof lab, "%s", lp);
          size_t ll = strlen(lab);
          while (ll && (lab[ll - 1] == ';' || lab[ll - 1] == ' ')) lab[--ll] = 0;
          if (lab[0] == '$') memmove(lab, lab + 1, ll);
          int pv = slot_load(&c, pred, "i1");
          int fall = c.tmp++;
          if (pred_neg) sb_put(&c.out, "  br i1 %%t%d, label %%fall%d, label %%%s\n", pv, fall, lab);
          else sb_put(&c.out, "  br i1 %%t%d, label %%%s, label %%fall%d\n", pv, lab, fall);
          sb_put(&c.out, "fall%d:\n", fall);
          terminated = 0;
          q = nl + 1;
          continue;
        }
        int pv = slot_load(&c, pred, "i1");
        pexec = c.tmp++;
        if (pred_neg) sb_put(&c.out, "  br i1 %%t%d, label %%pskip%d, label %%pexec%d\n", pv, pexec, pexec);
        else sb_put(&c.out, "  br i1 %%t%d, label %%pexec%d, label %%pskip%d\n", pv, pexec, pexec);
        sb_put(&c.out, "pexec%d:\n", pexec);
      }
      (void)pred_reg;

      /* strip ';' and tokenize */
      size_t sl = strlen(s);
      if (sl && s[sl - 1] == ';') s[sl - 1] = 0;
      char tok[16][TOKLEN];
      int ntok = 0;
      char *t = strtok(s, " \t,");
      while (t && ntok < 16) { snprintf(tok[ntok++], TOKLEN, "%s", t); t = strtok(NULL, " \t,"); }
      if (ntok == 0) { q = nl + 1; continue; }

      int trc = exec_stmt(&c, tok, ntok);
      if (trc == 2) { rc = 2; break; }
      terminated = (trc == 1);
      if (pexec >= 0) {
        if (!terminated) sb_put(&c.out, "  br label %%pskip%d\n", pexec);
        sb_put(&c.out, "pskip%d:\n", pexec);
        terminated = 0;
      }
    }
    if (nl >= end) break;
    q = nl + 1;
  }

  if (!terminated && !rc) sb_put(&c.out, "  ret void\n");
  sb_put(&c.out, "}\n");

  /* ---- module header, assembled now that the body's needs are known ---- */
  sbuf hdr = { 0 };
  sb_put(&hdr, "; Generated by Bare CUDA Arc ptx2llvm — kernel %s\n", kernel_name);
  sb_put(&hdr, "target triple = \"spir64-unknown-unknown\"\n\n");
  sb_put(&hdr, "declare spir_func i64 @_Z12get_local_idj(i32)\n");
  sb_put(&hdr, "declare spir_func i64 @_Z12get_group_idj(i32)\n");
  sb_put(&hdr, "declare spir_func i64 @_Z14get_num_groupsj(i32)\n");
  sb_put(&hdr, "declare spir_func i64 @_Z14get_local_sizej(i32)\n");
  if (c.uses_barrier) sb_put(&hdr, "declare spir_func void @_Z7barrierj(i32) #0\n");
  if (c.uses_fma & 1) sb_put(&hdr, "declare float @llvm.fma.f32(float, float, float)\n");
  if (c.uses_fma & 4) sb_put(&hdr, "declare i32 @llvm.ctlz.i32(i32, i1)\n");
  {
    static const char *decl[] = { "declare float @llvm.exp2.f32(float)", "declare float @llvm.log2.f32(float)",
      "declare float @llvm.sqrt.f32(float)", "declare float @llvm.sin.f32(float)", "declare float @llvm.cos.f32(float)",
      "declare spir_func float @_Z4tanhf(float)", "declare spir_func float @_Z5rsqrtf(float)", "declare i32 @llvm.ctpop.i32(i32)",
      "declare i64 @llvm.ctpop.i64(i64)", "declare i64 @llvm.ctlz.i64(i64, i1)", "declare spir_func void @_Z17sub_group_barrierj(i32) #0",
      "declare spir_func <4 x i32> @_Z16sub_group_balloti(i32) #0", "declare spir_func i32 @_Z13sub_group_alli(i32) #0",
      "declare spir_func i32 @_Z13sub_group_anyi(i32) #0", "declare half @llvm.fma.f16(half, half, half)",
      "declare float @llvm.fabs.f32(float)", "declare spir_func i32 @_Z21work_group_reduce_addj(i32) #0",
      "declare spir_func i32 @_Z14work_group_alli(i32) #0", "declare spir_func i32 @_Z14work_group_anyi(i32) #0" };
    for (int i = 0; i < 19; i++) if (c.uses_intr & (1u << i)) sb_put(&hdr, "%s\n", decl[i]);
  }
  if (c.uses_fma & 2) {
    static const char *fns[] = { "rint", "floor", "ceil" };
    for (int i = 0; i < 3; i++)
      sb_put(&hdr, "declare float @llvm.%s.f32(float)\ndeclare double @llvm.%s.f64(double)\ndeclare half @llvm.%s.f16(half)\n",
             fns[i], fns[i], fns[i]);
  }
  if (c.uses_subgroups) {
    sb_put(&hdr, "declare spir_func i32 @_Z22get_sub_group_local_idv()\n");
    sb_put(&hdr, "declare spir_func float @_Z23intel_sub_group_shufflefj(float, i32) #0\n");
    sb_put(&hdr, "declare spir_func i32 @_Z23intel_sub_group_shuffleij(i32, i32) #0\n");
  }
  if (c.nshared)
    sb_put(&hdr, "@__bca_shared = internal addrspace(3) global [%d x i8] undef, align 16\n", c.shared_bytes);
  if (c.gdefs.buf) { sb_put(&hdr, "%s", c.gdefs.buf); free(c.gdefs.buf); c.gdefs.buf = NULL; }
  if (c.helpers.buf) { sb_put(&hdr, "%s", c.helpers.buf); free(c.helpers.buf); c.helpers.buf = NULL; }
  if (c.uses_h16cvt) sb_put(&hdr, "%s", H16CVT_IR);
  if (c.uses_f64h) sb_put(&hdr, "%s", F64_IR);
  sb_put(&hdr, "\n");
  /* splice: header + body (with the kernel metadata attachment filled in) */
  {
    /* the kernel itself is convergent (as clang marks every OpenCL function) */
    const char *kmd = c.uses_subgroups ? " #0 !intel_reqd_sub_group_size !901" : " #0";
    char *mark = c.out.buf ? strstr(c.out.buf, "@@KMD@@") : NULL;
    if (mark) {
      *mark = 0;
      sb_put(&hdr, "%s%s%s", c.out.buf, kmd, mark + 7);
    }
  }
  /* OpenCL C 2.0 module identity: llvm-spirv lowers the get_*_id calls to SPIR-V BuiltIn variables
   * only when the module declares itself OpenCL. Shuffles need one CUDA warp per sub-group: 32. */
  sb_put(&hdr, "\n!opencl.ocl.version = !{!900}\n!opencl.spir.version = !{!900}\n!900 = !{i32 2, i32 0}\n");
  if (c.uses_subgroups) sb_put(&hdr, "!901 = !{i32 32}\n");
  /* barrier / sub-group shuffles / the kernel: convergent, so no optimisation duplicates them into divergent
     control flow (jump threading did exactly that to blockSum's __syncthreads before this attribute) */
  sb_put(&hdr, "attributes #0 = { convergent nounwind }\n");
  free(c.out.buf);
  c.out = hdr;

  if (rc == 2 || c.fail[0]) {
    snprintf(err, err_cap, "%s", c.fail);
    free(c.out.buf);
    return 2;
  }
  if (out_alloc) { *out_alloc = c.out.buf; if (out_len) *out_len = c.out.len; return 0; }   /* caller frees */
  if (c.out.len >= out_cap - 1) {
    snprintf(err, err_cap, "IR exceeds %zu bytes (use translate_ptx_to_llvm_alloc)", out_cap);
    free(c.out.buf);
    return -1;
  }
  memcpy(out, c.out.buf, c.out.len + 1);
  free(c.out.buf);
  return 0;
}

#undef c

/* ---- lexical scoping of inline-asm registers ---------------------------------------------------------------------
   nvcc wraps inline asm (cuda_fp16, __syncthreads_or/and/count, ...) in `{ .reg ...; ... }` scopes whose registers may
   SHADOW a function register (`.reg .pred %p<3>;` outside, `{ .reg .pred %p1; ... }` inside) or reuse a sibling
   scope's name with another type. The translator keys registers by name (one slot each), so a shadowing scope
   silently clobbered the enclosing register: found by the m5 bar.red fixture, where `@%p1 bra` after three
   `{ .reg .pred %p1; setp...; bar.red...; }` scopes read the scopes' %p1 instead of the function's (i >= n) guard.
   This pass rewrites the PTX so each shadowing or type-conflicting scoped name is unique: `%p1` -> `%p1$s<k>` inside
   scope k only (nvcc never emits `$` in register names). Names that neither shadow nor conflict are left untouched,
   so artifacts with harmless scopes rebuild byte-identical. Brace depth is tracked per character: vector operands
   `{%a,%b}` open and close on one line and declare nothing, so they are harmless pseudo-scopes. */
typedef struct { char *orig, *rn, *ty; int depth; } sc_decl;
typedef struct { char *prefix; long count; } sc_range;   /* function-level `%p<3>` = %p0..%p2 */

static char *sc_dup(const char *x) { size_t n = strlen(x) + 1; char *r = malloc(n); if (!r) abort(); return memcpy(r, x, n); }
static int sc_ident(int ch) { return isalnum(ch) || ch == '_' || ch == '$'; }

static int sc_visible(sc_decl *d, int nd, sc_range *rg, int nr, const char *nm, int below) {
  /* names compare WITHOUT their '%': a bare inline-asm register `r0` is renamed `%r0` later and would collide with
     the function's `%r0` (CUB WarpReduceShfl: `{ .reg .f32 r0; ... }` inside a function with `.reg .b32 %r<N>`) */
  const char *n0 = nm[0] == '%' ? nm + 1 : nm;
  for (int i = 0; i < nd; i++) {
    const char *o0 = d[i].orig[0] == '%' ? d[i].orig + 1 : d[i].orig;
    if (d[i].depth < below && !strcmp(o0, n0)) return 1;
  }
  for (int i = 0; i < nr; i++) {
    const char *pf = rg[i].prefix[0] == '%' ? rg[i].prefix + 1 : rg[i].prefix;
    size_t pl = strlen(pf);
    nm = n0;
    if (strncmp(nm, pf, pl) || !nm[pl]) continue;
    const char *q = nm + pl; int digits = 1;
    for (const char *z = q; *z; z++) if (!isdigit((unsigned char)*z)) digits = 0;
    if (digits && strtol(q, NULL, 10) < rg[i].count) return 1;
  }
  return 0;
}

static char *scope_rename(const char *ptx, size_t len, size_t *out_len) {
  sbuf o = {0};
  sc_decl *d = NULL; int nd = 0, cd = 0;
  sc_range *rg = NULL; int nr = 0, cr = 0;
  sc_decl *seen = NULL; int ns = 0, cs = 0;   /* first type each scoped name had in this function */
  int depth = 0, serial = 0;
  for (size_t i = 0; i < len;) {
    char ch = ptx[i];
    if (ch == '/' && i + 1 < len && ptx[i + 1] == '/') {          /* comment: copy to end of line */
      size_t j = i; while (j < len && ptx[j] != '\n') j++;
      sb_put(&o, "%.*s", (int)(j - i), ptx + i); i = j; continue;
    }
    if (ch == '{') { depth++; sb_put(&o, "{"); i++; continue; }
    if (ch == '}') {
      while (nd && d[nd - 1].depth >= depth) { nd--; free(d[nd].orig); free(d[nd].rn); free(d[nd].ty); }
      if (--depth <= 0) {
        depth = 0;
        for (int k = 0; k < nr; k++) free(rg[k].prefix);
        for (int k = 0; k < ns; k++) { free(seen[k].orig); free(seen[k].ty); }
        nr = ns = 0;
      }
      sb_put(&o, "}"); i++; continue;
    }
    /* a `.reg` declaration inside a body: `.reg .TYPE a, b<4>, %c;` */
    if (depth >= 1 && ch == '.' && !strncmp(ptx + i, ".reg", 4) && i + 4 < len && isspace((unsigned char)ptx[i + 4]) &&
        (i == 0 || !sc_ident((unsigned char)ptx[i - 1]))) {
      size_t j = i + 4; while (j < len && isspace((unsigned char)ptx[j])) j++;
      size_t t0 = j; while (j < len && !isspace((unsigned char)ptx[j]) && ptx[j] != ';') j++;
      char ty[32]; snprintf(ty, sizeof ty, "%.*s", (int)(j - t0), ptx + t0);
      sb_put(&o, "%.*s", (int)(j - i), ptx + i);
      while (j < len && ptx[j] != ';' && ptx[j] != '\n') {
        if (!(ptx[j] == '%' || sc_ident((unsigned char)ptx[j]))) { sb_put(&o, "%c", ptx[j]); j++; continue; }
        size_t n0 = j; j++;
        while (j < len && sc_ident((unsigned char)ptx[j])) j++;
        char nm[NAMELEN]; snprintf(nm, sizeof nm, "%.*s", (int)(j - n0), ptx + n0);
        if (j < len && ptx[j] == '<') {                              /* range declaration */
          size_t k = j + 1; long cnt = strtol(ptx + k, NULL, 10);
          while (k < len && ptx[k] != '>') k++;
          if (k < len) k++;
          GROW(rg, nr, cr); rg[nr].prefix = sc_dup(nm); rg[nr].count = cnt; nr++;
          sb_put(&o, "%s%.*s", nm, (int)(k - j), ptx + j); j = k; continue;
        }
        int conflict = 0;
        if (depth >= 2) {
          int s = -1;
          for (int k = 0; k < ns; k++) if (!strcmp(seen[k].orig, nm)) s = k;
          conflict = sc_visible(d, nd, rg, nr, nm, depth) || (s >= 0 && strcmp(seen[s].ty, ty));
          if (s < 0) { GROW(seen, ns, cs); seen[ns].orig = sc_dup(nm); seen[ns].ty = sc_dup(ty); ns++; }
        }
        char rn[NAMELEN + 16];
        if (conflict) snprintf(rn, sizeof rn, "%s$s%d", nm, ++serial); else snprintf(rn, sizeof rn, "%s", nm);
        GROW(d, nd, cd); d[nd].orig = sc_dup(nm); d[nd].rn = sc_dup(rn); d[nd].ty = sc_dup(ty); d[nd].depth = depth; nd++;
        sb_put(&o, "%s", rn);
      }
      i = j; continue;
    }
    /* an identifier use: substitute the innermost declaration's name if it was renamed */
    if ((ch == '%' || sc_ident((unsigned char)ch)) && (i == 0 || !(sc_ident((unsigned char)ptx[i - 1]) || ptx[i - 1] == '.' ||
                                                                ptx[i - 1] == '%'))) {
      size_t j = i + 1; while (j < len && sc_ident((unsigned char)ptx[j])) j++;
      const char *rep = NULL;
      if (nd && j - i < NAMELEN) {
        char nm[NAMELEN]; snprintf(nm, sizeof nm, "%.*s", (int)(j - i), ptx + i);
        for (int k = nd - 1; k >= 0; k--) if (!strcmp(d[k].orig, nm)) { if (strcmp(d[k].rn, d[k].orig)) rep = d[k].rn; break; }
      }
      if (rep) sb_put(&o, "%s", rep); else sb_put(&o, "%.*s", (int)(j - i), ptx + i);
      i = j; continue;
    }
    sb_put(&o, "%c", ch); i++;
  }
  for (int k = 0; k < nd; k++) { free(d[k].orig); free(d[k].rn); free(d[k].ty); }
  for (int k = 0; k < nr; k++) free(rg[k].prefix);
  for (int k = 0; k < ns; k++) { free(seen[k].orig); free(seen[k].ty); }
  free(d); free(rg); free(seen);
  if (!o.buf) { o.buf = calloc(1, 1); }
  *out_len = o.len;
  return o.buf;
}

/* one statement per line: inline asm often packs several onto one line (CUB WarpReduceShfl:
   `{ .reg .f32 r0; .reg .pred p; shfl.sync.down.b32 r0|p, ...; @p add.f32 r0, r0, %f; mov.f32 %f2, r0;}`) and the
   statement walker reads one statement per line — the statements after a leading `.reg` were silently skipped.
   Splits after every ';' that is followed by more text on the same line; braces stay with their statements. */
static char *split_statements(const char *ptx, size_t len, size_t *out_len) {
  sbuf o = {0};
  size_t i = 0;
  while (i < len) {
    size_t e = i; while (e < len && ptx[e] != '\n') e++;
    const char *l = ptx + i; size_t ll = e - i;
    size_t k = 0; while (k < ll && (l[k] == ' ' || l[k] == '\t')) k++;
    int comment = k + 1 < ll && l[k] == '/' && l[k + 1] == '/';
    size_t from = 0;
    if (!comment)
      for (size_t j = 0; j < ll; j++) {
        if (l[j] != ';') continue;
        size_t r = j + 1; while (r < ll && (l[r] == ' ' || l[r] == '\t')) r++;
        if (r < ll && l[r] != '}' && !(r + 1 < ll && l[r] == '/' && l[r + 1] == '/')) {
          sb_put(&o, "%.*s\n", (int)(j + 1 - from), l + from);
          from = r;
        }
      }
    sb_put(&o, "%.*s\n", (int)(ll - from), l + from);
    i = e + 1;
  }
  if (!o.buf) o.buf = calloc(1, 1);
  *out_len = o.len;
  return o.buf;
}

static int translate_core(const char *ptx, size_t ptx_len, const char *kernel_name, char *out, size_t out_cap,
                          char **out_alloc, size_t *out_len, char *err, size_t err_cap) {
  ctx *cp = calloc(1, sizeof *cp);
  if (!cp) { snprintf(err, err_cap, "out of memory"); return -1; }
  size_t slen = 0, plen = 0;
  char *split = split_statements(ptx, ptx_len, &plen);
  char *scoped = split ? scope_rename(split, plen, &slen) : NULL;
  free(split);
  if (!scoped || slen == 0) { free(scoped); free(cp); snprintf(err, err_cap, "out of memory (scope pass)"); return -1; }
  int rc = translate_body(cp, scoped, slen, kernel_name, out, out_cap, out_alloc, out_len, err, err_cap);
  free(scoped);
  free(cp->params); free(cp->regs); free(cp->defs); free(cp->labels); free(cp->named);
  free(cp->shared); free(cp->locals); free(cp->dyn); free(cp->gdata); free(cp->regsym);
  free(cp->gdefs.buf); free(cp->helpers.buf);
  free(cp);
  return rc;
}

/* the IR in a malloc'd buffer of whatever size it needs (no fixed cap); caller frees *out */
int translate_ptx_to_llvm_alloc(const char *ptx, size_t ptx_len, const char *kernel_name, char **out, size_t *out_len,
                                char *err, size_t err_cap) {
  return translate_core(ptx, ptx_len, kernel_name, NULL, 0, out, out_len, err, err_cap);
}
int translate_ptx_to_llvm(const char *ptx, size_t ptx_len, const char *kernel_name, char *out, size_t out_cap,
                          char *err, size_t err_cap) {
  return translate_core(ptx, ptx_len, kernel_name, out, out_cap, NULL, NULL, err, err_cap);
}
