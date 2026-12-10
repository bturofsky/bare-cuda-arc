/*
 * bca_printf.c — host side of Bare CUDA Arc device printf (C; linked into libcuda_arc / nvcuda.dll and the CLI).
 *
 * Decodes the hidden device buffer written by translated `vprintf` calls and formats every record exactly as
 * NVIDIA's CUDA printf does (reference: the RTX 8000's own output, docs/PRINTF_DESIGN_20261210.md):
 *   buffer  = {u32 flags; u32 cursor; u32 capacity; u32 dropped} then records
 *   record  = {u32 fmt_id; u32 bytes; u32 block_linear; u32 thread_linear; u8 args[A]; u8 str[NS][256]}
 *   fmt_id  = FNV-1a 32 of the format bytes (up to the first NUL); formats come from the module's PTX
 *             (`.global .b8 NAME[N] = {...}` arrays)
 *   args    = nvcc's packing: d/i/u/o/x/X/c (+h/hh) 4 bytes; l/ll/z/j/t ints, f/e/g/a (float widened to double),
 *             s, p 8 bytes; each aligned to its size; `*` width 4 bytes
 *   str[k]  = k-th %s copied by the device, NUL-terminated; {0, 1} marks a NULL pointer
 * Output is ordered by (block, thread, record offset). NVIDIA-specific behaviour reproduced: `%.*` precision is
 * printed literally (unsupported by CUDA). NOT reproduced (documented): NVIDIA's `hh` record mis-sizing bug — we
 * print the values actually passed.
 * Formatting of each conversion uses the C library's snprintf with one correctly typed value; on Linux (glibc) this
 * is byte-identical to NVIDIA's Linux output. Windows builds must use a C99-conformant formatter (MinGW:
 * __USE_MINGW_ANSI_STDIO), never the MSVC CRT.
 */
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bca_printf.h"

typedef struct { uint32_t id; const unsigned char *s; int n; } fmt_t;

static uint32_t fnv1a(const unsigned char *b, int n) {
  uint32_t h = 0x811C9DC5u;
  for (int i = 0; i < n; i++) h = (h ^ b[i]) * 0x01000193u;
  return h;
}

/* collect every `.global [.align A] .b8 NAME[N] = {...};` byte array of the PTX as candidate formats */
static int format_table(const char *ptx, size_t plen, fmt_t **out, unsigned char **pool) {
  int cap = 64, n = 0; size_t pcap = 4096, pn = 0;
  fmt_t *t = malloc(sizeof *t * cap); unsigned char *p = malloc(pcap);
  const char *end = ptx + plen;
  for (const char *g = ptx; g && g < end && (g = strstr(g, "\n.global ")) != NULL; g++) {
    const char *semi = memchr(g + 1, ';', (size_t)(end - g - 1));
    if (!semi) break;
    const char *b8 = strstr(g + 1, ".b8 "), *eq = memchr(g + 1, '=', (size_t)(semi - g - 1));
    if (!b8 || b8 > semi) continue;
    size_t start = pn; int len = 0;
    if (eq) {
      for (const char *v = eq + 1; v < semi;) {
        while (v < semi && !(isdigit((unsigned char)*v) || *v == '-')) v++;
        if (v >= semi) break;
        long x = strtol(v, (char **)&v, 0);
        if (x == 0) break;
        if (pn + 1 >= pcap) { pcap *= 2; p = realloc(p, pcap); }
        p[pn++] = (unsigned char)x; len++;
      }
    }
    if (n == cap) { cap *= 2; t = realloc(t, sizeof *t * cap); }
    t[n].id = fnv1a(p + start, len); t[n].s = (const unsigned char *)(uintptr_t)start; t[n].n = len; n++;
  }
  for (int i = 0; i < n; i++) t[i].s = p + (uintptr_t)t[i].s;
  *out = t; *pool = p;
  return n;
}

typedef struct { char *b; size_t n, cap; } obuf;
static void oput(obuf *o, const char *s, size_t n) {
  if (o->n + n + 1 > o->cap) { while (o->n + n + 1 > o->cap) o->cap = o->cap ? 2 * o->cap : 4096; o->b = realloc(o->b, o->cap); }
  memcpy(o->b + o->n, s, n); o->n += n; o->b[o->n] = 0;
}

/* nvcc packing: total argument bytes A and the number of %s copies NS */
static int layout(const unsigned char *f, int n, int *ns) {
  int off = 0; *ns = 0;
#define SLOT(sz) do { off = (off + (sz) - 1) / (sz) * (sz) + (sz); } while (0)
  for (int i = 0; i < n; i++) {
    if (f[i] != '%') continue;
    int j = i + 1, ws = 0, ps = 0, big = 0;
    while (j < n && strchr("-+ #0", f[j])) j++;
    if (j < n && f[j] == '*') { ws = 1; j++; } else while (j < n && isdigit(f[j])) j++;
    if (j < n && f[j] == '.') { j++; if (j < n && f[j] == '*') { ps = 1; j++; } else while (j < n && isdigit(f[j])) j++; }
    if (j + 1 < n && ((f[j] == 'h' && f[j + 1] == 'h') || (f[j] == 'l' && f[j + 1] == 'l'))) { big = f[j] == 'l'; j += 2; }
    else if (j < n && strchr("hlzjtL", f[j])) { big = f[j] != 'h'; j++; }
    if (j >= n) break;
    char cv = (char)f[j];
    if (cv == '%') { i = j; continue; }
    if (ws) SLOT(4);
    if (ps) SLOT(4);
    if (cv == 's' && !ps) { SLOT(8); (*ns)++; }
    else if (strchr("fFeEgGaAsp", cv) || big) SLOT(8);
    else SLOT(4);
    i = j;
  }
#undef SLOT
  return off;
}

/* format one record as NVIDIA does */
static void format_record(obuf *o, const unsigned char *f, int n, const unsigned char *args, int A, const unsigned char *strs) {
  int off = 0, si = 0;
  char spec[64], tmp[512];
#define TAKE(sz, dst) do { off = (off + (sz) - 1) / (sz) * (sz); memset(&(dst), 0, sizeof(dst)); \
    if (off + (sz) <= A) { memcpy(&(dst), args + off, (sz)); } \
    off += (sz); } while (0)
  int i = 0;
  while (i < n) {
    if (f[i] != '%') { int k = i; while (k < n && f[k] != '%') k++; oput(o, (const char *)f + i, (size_t)(k - i)); i = k; continue; }
    int j = i + 1, ws = 0, ps = 0; char len[3] = "";
    while (j < n && strchr("-+ #0", f[j])) j++;
    int fl_end = j;
    if (j < n && f[j] == '*') { ws = 1; j++; } else while (j < n && isdigit(f[j])) j++;
    int w_end = j;
    if (j < n && f[j] == '.') { j++; if (j < n && f[j] == '*') { ps = 1; j++; } else while (j < n && isdigit(f[j])) j++; }
    int p_end = j;
    if (j + 1 < n && ((f[j] == 'h' && f[j + 1] == 'h') || (f[j] == 'l' && f[j + 1] == 'l'))) { len[0] = (char)f[j]; len[1] = (char)f[j + 1]; j += 2; }
    else if (j < n && strchr("hlzjtL", f[j])) { len[0] = (char)f[j]; j++; }
    if (j >= n) { oput(o, (const char *)f + i, (size_t)(n - i)); break; }
    char cv = (char)f[j];
    if (cv == '%') { oput(o, "%", 1); i = j + 1; continue; }
    if (!strchr("diouxXcsfFeEgGaAp", cv)) { oput(o, (const char *)f + i, (size_t)(j + 1 - i)); i = j + 1; continue; }
    if (ps) {                                        /* NVIDIA: `%.*` unsupported, printed literally, nothing consumed */
      oput(o, (const char *)f + i, (size_t)(j + 1 - i)); i = j + 1; continue;
    }
    /* spec = % flags [width] [.prec] (width resolved if '*') */
    int sl = snprintf(spec, sizeof spec, "%%%.*s", fl_end - i - 1, (const char *)f + i + 1);
    if (ws) { int32_t wv; TAKE(4, wv); sl += snprintf(spec + sl, sizeof spec - sl, "%d", wv); }
    else sl += snprintf(spec + sl, sizeof spec - sl, "%.*s", w_end - fl_end, (const char *)f + fl_end);
    sl += snprintf(spec + sl, sizeof spec - sl, "%.*s", p_end - w_end, (const char *)f + w_end);
    int big = len[0] == 'l' || len[0] == 'z' || len[0] == 'j' || len[0] == 't';
    int r = 0;
    if (strchr("fFeEgGaA", cv)) {
      double d; TAKE(8, d);
      snprintf(spec + sl, sizeof spec - sl, "%c", cv); r = snprintf(tmp, sizeof tmp, spec, d);
    } else if (cv == 's') {
      uint64_t ptr; TAKE(8, ptr); (void)ptr;
      const unsigned char *s = strs + 256 * si++;
      const char *sv = (s[0] == 0 && s[1] == 1) ? "(null)" : (const char *)s;
      snprintf(spec + sl, sizeof spec - sl, "s"); r = snprintf(tmp, sizeof tmp, spec, sv);
    } else if (cv == 'p') {
      uint64_t pv; TAKE(8, pv);
      snprintf(spec + sl, sizeof spec - sl, "p"); r = snprintf(tmp, sizeof tmp, spec, (void *)(uintptr_t)pv);
    } else if (cv == 'c') {
      uint32_t v; TAKE(4, v);
      snprintf(spec + sl, sizeof spec - sl, "c"); r = snprintf(tmp, sizeof tmp, spec, (int)(unsigned char)v);
    } else if (big) {
      uint64_t v; TAKE(8, v);
      snprintf(spec + sl, sizeof spec - sl, "ll%c", cv == 'i' ? 'd' : cv);
      r = (cv == 'd' || cv == 'i') ? snprintf(tmp, sizeof tmp, spec, (long long)v) : snprintf(tmp, sizeof tmp, spec, (unsigned long long)v);
    } else {
      uint32_t v; TAKE(4, v);
      snprintf(spec + sl, sizeof spec - sl, "%c", cv == 'i' ? 'd' : cv);
      int sg = cv == 'd' || cv == 'i';
      if (len[0] == 'h' && len[1] == 'h') r = sg ? snprintf(tmp, sizeof tmp, spec, (int)(signed char)v) : snprintf(tmp, sizeof tmp, spec, (unsigned)(unsigned char)v);
      else if (len[0] == 'h') r = sg ? snprintf(tmp, sizeof tmp, spec, (int)(short)v) : snprintf(tmp, sizeof tmp, spec, (unsigned)(unsigned short)v);
      else r = sg ? snprintf(tmp, sizeof tmp, spec, (int)v) : snprintf(tmp, sizeof tmp, spec, v);
    }
    if (r > 0) oput(o, tmp, (size_t)(r < (int)sizeof tmp ? r : (int)sizeof tmp - 1));
    i = j + 1;
  }
#undef TAKE
}

typedef struct { uint32_t blk, thr, off; size_t start, len; } rec_t;
static int rec_cmp(const void *a, const void *b) {
  const rec_t *x = a, *y = b;
  if (x->blk != y->blk) return x->blk < y->blk ? -1 : 1;
  if (x->thr != y->thr) return x->thr < y->thr ? -1 : 1;
  return x->off < y->off ? -1 : x->off > y->off;
}

char *bca_printf_decode(const unsigned char *buf, size_t blen, const char *ptx, size_t plen, size_t *out_len) {
  fmt_t *tab; unsigned char *pool; int nt = format_table(ptx, plen, &tab, &pool);
  uint32_t hdr[4] = { 0, 0, 0, 0 };
  if (blen >= 16) memcpy(hdr, buf, 16);
  size_t end = 16 + (size_t)(hdr[1] < hdr[2] ? hdr[1] : hdr[2]);
  if (end > blen) end = blen;
  obuf scratch = { 0 }; rec_t *recs = NULL; int nr = 0, rc = 0;
  for (size_t off = 16; off + 16 <= end;) {
    uint32_t h[4]; memcpy(h, buf + off, 16);
    if (h[1] < 16 || off + h[1] > end) break;
    if (nr == rc) { rc = rc ? 2 * rc : 64; recs = realloc(recs, sizeof *recs * rc); }
    recs[nr].blk = h[2]; recs[nr].thr = h[3]; recs[nr].off = (uint32_t)off; recs[nr].start = scratch.n;
    const fmt_t *ft = NULL;
    for (int k = 0; k < nt; k++) if (tab[k].id == h[0]) { ft = &tab[k]; break; }
    if (!ft) { char m[64]; int l = snprintf(m, sizeof m, "(bca: unknown printf format %08x)\n", h[0]); oput(&scratch, m, (size_t)l); }
    else {
      int ns, A = layout(ft->s, ft->n, &ns), A4 = (A + 3) / 4 * 4;
      format_record(&scratch, ft->s, ft->n, buf + off + 16, A, buf + off + 16 + A4);
    }
    recs[nr].len = scratch.n - recs[nr].start; nr++;
    off += h[1];
  }
  qsort(recs, (size_t)nr, sizeof *recs, rec_cmp);
  obuf out = { 0 }; oput(&out, "", 0);
  for (int k = 0; k < nr; k++) oput(&out, scratch.b + recs[k].start, recs[k].len);
  if (hdr[3]) { char m[96]; int l = snprintf(m, sizeof m, "(bca: %u printf bytes dropped: buffer full)\n", hdr[3]); oput(&out, m, (size_t)l); }
  free(scratch.b); free(recs); free(tab); free(pool);
  *out_len = out.n;
  return out.b;
}
