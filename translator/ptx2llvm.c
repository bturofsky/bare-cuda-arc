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

#define MAX_PARAMS 16
#define MAX_LABELS 64
#define MAX_REGS 128
#define LINE_MAX 512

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
  char fail[1024];

  struct { char name[128]; int is_ptr; char ptype; } params[MAX_PARAMS];
  int nparams;

  struct { char name[16]; const char *ty; } regs[MAX_REGS];
  int nregs;

  char labels[MAX_LABELS][64];
  int nlabels;

  /* __shared__ variables, pooled into one workgroup allocation (byte offsets) */
  struct { char name[128]; int offset, size; } shared[16];
  int nshared, shared_bytes;

  int uses_subgroups, uses_barrier, uses_fma;

  /* destination census: how often each register is written, and its immediate if written once by mov <imm> */
  struct { char name[16]; int writes; int has_imm; long long imm; } defs[MAX_REGS];
  int ndefs;
} ctx;

/* ---- register classification ------------------------------------------------
   longest-prefix wins: %rd -> i64, %r -> i32, %f -> float, %p -> i1 */
static const char *reg_slot_type(const char *reg) {
  if (reg[0] != '%') return NULL;
  if (reg[1] == 'r') return reg[2] == 'd' ? "i64" : "i32";
  if (reg[1] == 'f') return "float";
  if (reg[1] == 'p') return "i1";
  return NULL;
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
  const char *ty = reg_slot_type(reg);
  if (!ty) return NULL;
  for (int i = 0; i < c->nregs; i++)
    if (strcmp(c->regs[i].name, reg) == 0) return ty;
  if (c->nregs < MAX_REGS) {
    snprintf(c->regs[c->nregs].name, 16, "%s", reg);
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
  char nm[128];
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

static int get_val(ctx *c, const char *o, const char *want) {
  if (o[0] == '%') {
    if (!strcmp(o, "%tid.x") || !strcmp(o, "%ctaid.x") || !strcmp(o, "%ntid.x") || !strcmp(o, "%nctaid.x") ||
        !strcmp(o, "%laneid")) {
      snprintf(c->fail, sizeof(c->fail), "special register %s used as a direct operand", o); return -1;
    }
    const char *ty = slot_type_of(c, o);
    if (!ty) { snprintf(c->fail, sizeof(c->fail), "unsupported register class: %s", o); return -1; }
    int v = slot_load(c, o, ty);
    if (!strcmp(ty, want)) return v;
    int r = c->tmp++;
    if (!strcmp(ty, "i32") && !strcmp(want, "i64")) sb_put(&c->out, "  %%t%d = sext i32 %%t%d to i64\n", r, v);
    else if (!strcmp(ty, "i64") && !strcmp(want, "i32")) sb_put(&c->out, "  %%t%d = trunc i64 %%t%d to i32\n", r, v);
    else if (!strcmp(ty, "i32") && !strcmp(want, "float")) sb_put(&c->out, "  %%t%d = bitcast i32 %%t%d to float\n", r, v);
    else if (!strcmp(ty, "float") && !strcmp(want, "i32")) sb_put(&c->out, "  %%t%d = bitcast float %%t%d to i32\n", r, v);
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

static int put_val(ctx *c, const char *dst, const char *have, int v) {
  const char *ty = slot_type_of(c, dst);
  if (!ty) { snprintf(c->fail, sizeof(c->fail), "unsupported destination register: %s", dst); return -1; }
  if (!strcmp(ty, have)) { slot_store(c, dst, ty, v); return 0; }
  int r = c->tmp++;
  if (!strcmp(have, "i32") && !strcmp(ty, "i64")) sb_put(&c->out, "  %%t%d = zext i32 %%t%d to i64\n", r, v);
  else if (!strcmp(have, "i64") && !strcmp(ty, "i32")) sb_put(&c->out, "  %%t%d = trunc i64 %%t%d to i32\n", r, v);
  else if (!strcmp(have, "i32") && !strcmp(ty, "float")) sb_put(&c->out, "  %%t%d = bitcast i32 %%t%d to float\n", r, v);
  else if (!strcmp(have, "float") && !strcmp(ty, "i32")) sb_put(&c->out, "  %%t%d = bitcast float %%t%d to i32\n", r, v);
  else { snprintf(c->fail, sizeof(c->fail), "cannot store %s into %s register %s", have, ty, dst); return -1; }
  slot_store(c, dst, ty, r);
  return 0;
}

/* type suffix of an opcode (.s32/.u32/.b32 -> i32, .s64/.u64/.b64 -> i64, .f32 -> float) */
static const char *op_type(const char *op) {
  const char *d = strrchr(op, '.');
  if (!d) return NULL;
  if (!strcmp(d, ".s32") || !strcmp(d, ".u32") || !strcmp(d, ".b32")) return "i32";
  if (!strcmp(d, ".s64") || !strcmp(d, ".u64") || !strcmp(d, ".b64")) return "i64";
  if (!strcmp(d, ".f32")) return "float";
  return NULL;
}

/* [%reg], [%reg+imm], [sym], [sym+imm] -> base operand + byte offset */
static int split_addr(const char *bracketed, char *base, size_t cap, long long *off) {
  char tmp[96];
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
  char base[96]; long long off;
  if (split_addr(bracketed, base, sizeof base, &off)) { snprintf(c->fail, sizeof(c->fail), "unsupported address %s", bracketed); return -1; }
  int a = get_val(c, base, "i64");
  if (a < 0) return -1;
  if (off) { int b = c->tmp++; sb_put(&c->out, "  %%t%d = add i64 %%t%d, %lld\n", b, a, off); a = b; }
  int p = c->tmp++;
  sb_put(&c->out, "  %%t%d = inttoptr i64 %%t%d to ptr addrspace(1)\n", p, a);
  return p;
}

/* pointer into the pooled __shared__ allocation: i32 byte offset -> ptr addrspace(3) */
static int shared_ptr(ctx *c, const char *bracketed) {
  char base[96]; long long off;
  if (split_addr(bracketed, base, sizeof base, &off)) { snprintf(c->fail, sizeof(c->fail), "unsupported address %s", bracketed); return -1; }
  if (c->nshared == 0) { snprintf(c->fail, sizeof(c->fail), "ld/st.shared with no .shared declaration"); return -1; }
  int a = get_val(c, base, "i32");
  if (a < 0) return -1;
  if (off) { int b = c->tmp++; sb_put(&c->out, "  %%t%d = add i32 %%t%d, %lld\n", b, a, off); a = b; }
  int p = c->tmp++;
  sb_put(&c->out, "  %%t%d = getelementptr i8, ptr addrspace(3) @__bca_shared, i32 %%t%d\n", p, a);
  return p;
}

static int special_reg(ctx *c, const char *src) {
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
  return -2; /* not a special register */
}

static int reg_is_full_mask(ctx *c, const char *reg) {
  for (int i = 0; i < c->ndefs; i++)
    if (!strcmp(c->defs[i].name, reg))
      return c->defs[i].writes == 1 && c->defs[i].has_imm &&
             ((c->defs[i].imm & 0xffffffffLL) == 0xffffffffLL);
  return 0;
}

/* ---- statement executor ---------------------------------------------------------
   ops[0] is the opcode; ops[1..] are its operands (comma/space split).
   returns 0 ok, 1 terminator emitted, 2 hard-fail (c->fail set). */
static int exec_stmt(ctx *c, char tok[][96], int ntok) {
  const char *op = tok[0];
  const char *o1 = ntok > 1 ? tok[1] : "";
  const char *o2 = ntok > 2 ? tok[2] : "";
  const char *o3 = ntok > 3 ? tok[3] : "";
  const char *o4 = ntok > 4 ? tok[4] : "";
#define CK(x) do { if ((x) < 0) return 2; } while (0)

  /* ---- parameter loads ----------------------------------------------------- */
  if (!strncmp(op, "ld.param.", 9)) {
    int pi = param_index(c, o2);
    if (pi < 0) { snprintf(c->fail, sizeof(c->fail), "ld.param from %s", o2); return 2; }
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

  /* ---- moves --------------------------------------------------------------- */
  if (!strncmp(op, "mov.", 4)) {
    const char *ty = op_type(op);
    if (!ty) { snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op); return 2; }
    int v = special_reg(c, o2);
    if (v == -2) v = get_val(c, o2, ty); else if (strcmp(ty, "i32")) { snprintf(c->fail, sizeof(c->fail), "special register into %s", op); return 2; }
    CK(v);
    CK(put_val(c, o1, ty, v));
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
    };
    for (size_t i = 0; i < sizeof bin / sizeof bin[0]; i++) {
      if (strcmp(op, bin[i].ptx)) continue;
      const char *ty = op_type(op);
      int a = get_val(c, o2, ty); CK(a);
      int b = get_val(c, o3, ty); CK(b);
      int r = c->tmp++;
      sb_put(&c->out, "  %%t%d = %s %s %%t%d, %%t%d\n", r, bin[i].llvm, ty, a, b);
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
  if (!strcmp(op, "fma.rn.f32") || !strcmp(op, "mad.f32") || !strcmp(op, "mad.rn.f32")) {
    int a = get_val(c, o2, "float"); CK(a);
    int b = get_val(c, o3, "float"); CK(b);
    int cc = get_val(c, o4, "float"); CK(cc);
    int r = c->tmp++; c->uses_fma = 1;
    sb_put(&c->out, "  %%t%d = call float @llvm.fma.f32(float %%t%d, float %%t%d, float %%t%d)\n", r, a, b, cc);
    CK(put_val(c, o1, "float", r));
    return 0;
  }

  /* ---- predicates and selects ---------------------------------------------------- */
  if (!strncmp(op, "setp.", 5)) {
    const char *ty = op_type(op);
    int is_f = ty && !strcmp(ty, "float");
    int is_u = strstr(op, ".u32") || strstr(op, ".u64");
    const char *cmp = NULL;
    if (strstr(op, ".eq.")) cmp = is_f ? "oeq" : "eq";
    else if (strstr(op, ".ne.")) cmp = is_f ? "une" : "ne";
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
  if (!strcmp(op, "ld.global.f32") || !strcmp(op, "ld.global.u32") || !strcmp(op, "ld.global.s32")) {
    const char *ty = op_type(op);
    int p = global_ptr(c, o2); CK(p);
    int v = c->tmp++;
    sb_put(&c->out, "  %%t%d = load %s, ptr addrspace(1) %%t%d, align 4\n", v, ty, p);
    CK(put_val(c, o1, ty, v));
    return 0;
  }
  if (!strcmp(op, "st.global.f32") || !strcmp(op, "st.global.u32") || !strcmp(op, "st.global.s32")) {
    const char *ty = op_type(op);
    int p = global_ptr(c, o1); CK(p);
    int v = get_val(c, o2, ty); CK(v);
    sb_put(&c->out, "  store %s %%t%d, ptr addrspace(1) %%t%d, align 4\n", ty, v, p);
    return 0;
  }
  if (!strcmp(op, "ld.shared.f32") || !strcmp(op, "ld.shared.u32") || !strcmp(op, "ld.shared.s32")) {
    const char *ty = op_type(op);
    int p = shared_ptr(c, o2); CK(p);
    int v = c->tmp++;
    sb_put(&c->out, "  %%t%d = load %s, ptr addrspace(3) %%t%d, align 4\n", v, ty, p);
    CK(put_val(c, o1, ty, v));
    return 0;
  }
  if (!strcmp(op, "st.shared.f32") || !strcmp(op, "st.shared.u32") || !strcmp(op, "st.shared.s32")) {
    const char *ty = op_type(op);
    int p = shared_ptr(c, o1); CK(p);
    int v = get_val(c, o2, ty); CK(v);
    sb_put(&c->out, "  store %s %%t%d, ptr addrspace(3) %%t%d, align 4\n", ty, v, p);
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
    if (ntok == 6 && strcmp(tok[5], "-1") && strcmp(tok[5], "0xffffffff") && strcmp(tok[5], "0xFFFFFFFF") &&
        !(tok[5][0] == '%' && reg_is_full_mask(c, tok[5]))) {
      snprintf(c->fail, sizeof(c->fail), "shfl membermask %s (partial warps unsupported)", tok[5]); return 2;
    }
    if (ntok < 5 || ntok > 6) { snprintf(c->fail, sizeof(c->fail), "shfl operand count %d", ntok - 1); return 2; }
    char dst[96], pdst[96] = "";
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
  if (!strcmp(op, "ret")) {
    sb_put(&c->out, "  ret void\n");
    return 1;
  }

  snprintf(c->fail, sizeof(c->fail), "unsupported PTX opcode: %s", op);
  return 2;
#undef CK
}

/* ---- the translator entry -------------------------------------------------------- */
int translate_ptx_to_llvm(const char *ptx, size_t ptx_len, const char *kernel_name,
                          char *out, size_t out_cap, char *err, size_t err_cap) {
  (void)ptx_len;
  ctx c;
  memset(&c, 0, sizeof c);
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
  for (const char *p = paren + 1; p < sig_end && c.nparams < MAX_PARAMS;) {
    const char *nl = strchr(p, '\n');
    if (!nl || nl > sig_end) nl = sig_end;
    size_t len = (size_t)(nl - p);
    while (p < nl && (*p == ' ' || *p == '\t')) { p++; len--; }   /* nvcc indents with tabs */
    if (len > 0 && len < LINE_MAX && strncmp(p, ".param", 6) == 0) {
      char line[LINE_MAX];
      memcpy(line, p, len); line[len] = 0;
      char t2[LINE_MAX], t3[LINE_MAX];
      if (sscanf(line, ".param %63s %127s", t2, t3) == 2) {
        size_t tl = strlen(t3);
        while (tl && (t3[tl - 1] == ',' || t3[tl - 1] == ';')) t3[--tl] = 0;
        c.params[c.nparams].ptype = t2[1];
        c.params[c.nparams].is_ptr = (t2[1] == 'u' && t2[2] == '6');
        snprintf(c.params[c.nparams].name, 128, "%s", t3);
        c.nparams++;
      }
    }
    if (nl >= sig_end) break;
    p = nl + 1;
  }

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
          if (!strncmp(t, ".shared", 7)) {
            int align = 4, size = 0;
            char name[128] = "";
            const char *al = strstr(t, ".align");
            if (al) align = atoi(al + 6);
            const char *lb = strrchr(t, '[');
            const char *b8 = strstr(t, ".b8");
            if (!b8 || !lb) { snprintf(err, err_cap, "ptx2llvm: honesty hard-fail: unsupported .shared form: %s", t); return 2; }
            const char *nm = b8 + 3;
            while (*nm == ' ') nm++;
            size_t nl2 = (size_t)(lb - nm);
            if (nl2 >= sizeof name) nl2 = sizeof name - 1;
            memcpy(name, nm, nl2); name[nl2] = 0;
            size = atoi(lb + 1);
            if (c.nshared >= 16 || size <= 0 || align <= 0) {
              snprintf(err, err_cap, "ptx2llvm: honesty hard-fail: .shared %s", name); return 2;
            }
            int off = (c.shared_bytes + align - 1) / align * align;
            snprintf(c.shared[c.nshared].name, 128, "%s", name);
            c.shared[c.nshared].offset = off;
            c.shared[c.nshared].size = size;
            c.nshared++;
            c.shared_bytes = off + size;
          }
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
      if (*s0 == '.') { q = nl + 1; continue; } /* directives (.reg decls etc.) */
      char *t = strtok(s0, " \t,");
      while (t) {
        size_t tl = strlen(t);
        if (tl && t[tl - 1] == ';') t[tl - 1] = 0;
        if (t[0] == '%' && !strpbrk(t, "<>[]")) {
          char *bar = strchr(t, '|');            /* shfl d|p: two destinations */
          if (bar) { *bar = 0; slot_type_of(&c, t); if (bar[1] == '%') slot_type_of(&c, bar + 1); }
          else slot_type_of(&c, t);
        }
        t = strtok(NULL, " \t,");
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
        char opw[64] = "", d[96] = "", src[96] = "";
        if (sscanf(s0, "%63s %95[^,;], %95[^,;]", opw, d, src) >= 2 && d[0] == '%' &&
            strncmp(opw, "st.", 3) && strncmp(opw, "bar", 3) && strncmp(opw, "bra", 3)) {
          char *bar = strchr(d, '|'); if (bar) *bar = 0;
          int k = -1;
          for (int i = 0; i < c.ndefs; i++) if (!strcmp(c.defs[i].name, d)) { k = i; break; }
          if (k < 0 && c.ndefs < MAX_REGS) { k = c.ndefs++; snprintf(c.defs[k].name, 16, "%s", d); }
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
  for (const char *q = brace; q < end && c.nlabels < MAX_LABELS;) {
    const char *nl = strchr(q, '\n');
    if (!nl || nl > end) nl = end;
    size_t len = (size_t)(nl - q);
    if (len > 0 && len < LINE_MAX) {
      char line[LINE_MAX];
      memcpy(line, q, len); line[len] = 0;
      char *s = line;
      while (*s == ' ' || *s == '\t') s++;
      if (is_label_line(s)) label_name(s, c.labels[c.nlabels++], 64);
    }
    if (nl >= end) break;
    q = nl + 1;
  }

  /* ---- the kernel body is generated first; the module header (declarations of exactly the builtins
     used, the pooled __shared__ allocation) is assembled after the walk ---- */
  sb_put(&c.out, "define spir_kernel void @%s(", kernel_name);
  for (int i = 0; i < c.nparams; i++) {
    const char *lt = c.params[i].is_ptr ? "ptr addrspace(1)" : (c.params[i].ptype == 'f' ? "float" : "i32");
    sb_put(&c.out, "%s%s %%%s", i ? ", " : "", lt, c.params[i].name);
  }
  sb_put(&c.out, ", i32 %%_ntid_x)%s {\n", "@@KMD@@");
  sb_put(&c.out, "entry:\n");
  for (int i = 0; i < c.nregs; i++)
    sb_put(&c.out, "  %%slot.%s = alloca %s, align 8\n", c.regs[i].name + 1, c.regs[i].ty);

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
      char *s = line;
      while (*s == ' ' || *s == '\t') s++;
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
      char pred[96] = "";
      if (*s == '@') {
        char *sp = s + 1;
        if (*sp == '!') { pred_neg = 1; sp++; }
        char *w = pred;
        while (*sp && *sp != ' ' && *sp != '\t' && (size_t)(w - pred) < sizeof pred - 1) *w++ = *sp++;
        *w = 0;
        while (*sp == ' ' || *sp == '\t') sp++;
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
      char tok[8][96];
      int ntok = 0;
      char *t = strtok(s, " \t,");
      while (t && ntok < 8) { snprintf(tok[ntok++], 96, "%s", t); t = strtok(NULL, " \t,"); }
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
  if (c.uses_barrier) sb_put(&hdr, "declare spir_func void @_Z7barrierj(i32) #0\n");
  if (c.uses_fma) sb_put(&hdr, "declare float @llvm.fma.f32(float, float, float)\n");
  if (c.uses_subgroups) {
    sb_put(&hdr, "declare spir_func i32 @_Z22get_sub_group_local_idv()\n");
    sb_put(&hdr, "declare spir_func float @_Z23intel_sub_group_shufflefj(float, i32) #0\n");
    sb_put(&hdr, "declare spir_func i32 @_Z23intel_sub_group_shuffleij(i32, i32) #0\n");
  }
  if (c.nshared)
    sb_put(&hdr, "@__bca_shared = internal addrspace(3) global [%d x i8] undef, align 16\n", c.shared_bytes);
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
  if (c.out.len >= out_cap - 1) {
    snprintf(err, err_cap, "IR exceeds %zu bytes", out_cap);
    free(c.out.buf);
    return -1;
  }
  memcpy(out, c.out.buf, c.out.len + 1);
  free(c.out.buf);
  return 0;
}
