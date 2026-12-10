/* bca_printf CLI: bca_printf <buffer.bin> <module.ptx>  -> NVIDIA-identical printf text on stdout */
#include <stdio.h>
#include <stdlib.h>
#include "../shim/bca_printf.h"

static unsigned char *slurp(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb");
  if (!f) { perror(p); exit(2); }
  fseek(f, 0, SEEK_END); long l = ftell(f); fseek(f, 0, SEEK_SET);
  unsigned char *b = malloc((size_t)l + 1);
  if (fread(b, 1, (size_t)l, f) != (size_t)l) { perror(p); exit(2); }
  fclose(f); b[l] = 0; *n = (size_t)l;
  return b;
}

int main(int argc, char **argv) {
  if (argc != 3) { fprintf(stderr, "usage: bca_printf <buffer.bin> <module.ptx>\n"); return 2; }
  size_t bn, pn, on;
  unsigned char *buf = slurp(argv[1], &bn), *ptx = slurp(argv[2], &pn);
  char *out = bca_printf_decode(buf, bn, (const char *)ptx, pn, &on);
  fwrite(out, 1, on, stdout);
  free(out); free(buf); free(ptx);
  return 0;
}
