/*
 * spv_interface — complete OpEntryPoint interface lists (SPIR-V >= 1.4 rule: every module-scope OpVariable an entry
 * point's call tree references must be listed). llvm-spirv lowers llvm.memset/memcpy of constants to OpCopyMemorySized
 * from a UniformConstant variable it does not list, which spirv-val rejects for SPIR-V 1.4+. This pass appends every
 * module-scope OpVariable (storage class != Function) missing from each OpEntryPoint. Idempotent.
 *   usage: spv_interface <in.spv> <out.spv>      (in == out allowed)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { OP_ENTRY_POINT = 15, OP_VARIABLE = 59, OP_FUNCTION = 54, SC_FUNCTION = 7, SPV_MAGIC = 0x07230203 };

int main(int argc, char **argv) {
  if (argc != 3) { fprintf(stderr, "usage: spv_interface <in.spv> <out.spv>\n"); return 2; }
  FILE *f = fopen(argv[1], "rb");
  if (!f) { perror(argv[1]); return 2; }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  if (n < 20 || n % 4) { fprintf(stderr, "spv_interface: %s is not a SPIR-V module\n", argv[1]); return 2; }
  size_t nw = (size_t)n / 4;
  uint32_t *w = malloc((size_t)n);
  if (!w || fread(w, 4, nw, f) != nw) { perror(argv[1]); return 2; }
  fclose(f);
  if (w[0] != SPV_MAGIC) { fprintf(stderr, "spv_interface: bad magic in %s\n", argv[1]); return 2; }

  /* module-scope variables: every OpVariable before the first OpFunction, except Function storage */
  uint32_t *vars = NULL; size_t nv = 0;
  for (size_t i = 5; i < nw;) {
    uint32_t wc = w[i] >> 16, op = w[i] & 0xffff;
    if (wc == 0 || i + wc > nw) { fprintf(stderr, "spv_interface: malformed instruction at word %zu\n", i); return 2; }
    if (op == OP_FUNCTION) break;
    if (op == OP_VARIABLE && wc >= 4 && w[i + 3] != SC_FUNCTION) { vars = realloc(vars, sizeof *vars * (nv + 1)); vars[nv++] = w[i + 2]; }
    i += wc;
  }

  uint32_t *o = malloc((size_t)n + 4 * nv * 8 + 64);
  size_t on = 0, added = 0;
  memcpy(o, w, 20); on = 5;
  for (size_t i = 5; i < nw;) {
    uint32_t wc = w[i] >> 16, op = w[i] & 0xffff;
    if (op != OP_ENTRY_POINT) { memcpy(o + on, w + i, 4 * wc); on += wc; i += wc; continue; }
    /* OpEntryPoint: model, id, name (NUL-terminated, word padded), interface ids... */
    size_t name_start = i + 3, k = name_start;
    while (k < i + wc) { uint32_t x = w[k++]; if (!(x & 0xff000000u) || !(x & 0xff0000u) || !(x & 0xff00u) || !(x & 0xffu)) break; }
    size_t start = on;
    memcpy(o + on, w + i, 4 * wc); on += wc;
    for (size_t v = 0; v < nv; v++) {
      int present = 0;
      for (size_t j = k; j < i + wc; j++) if (w[j] == vars[v]) { present = 1; break; }
      if (!present) { o[on++] = vars[v]; added++; }
    }
    o[start] = ((uint32_t)(on - start) << 16) | OP_ENTRY_POINT;
    i += wc;
  }
  f = fopen(argv[2], "wb");
  if (!f || fwrite(o, 4, on, f) != on) { perror(argv[2]); return 2; }
  fclose(f);
  fprintf(stderr, "spv_interface: %zu interface id(s) added\n", added);
  free(w); free(o); free(vars);
  return 0;
}
