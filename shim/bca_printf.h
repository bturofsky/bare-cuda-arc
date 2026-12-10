#ifndef BCA_PRINTF_H
#define BCA_PRINTF_H
#include <stddef.h>
/* Decode a Bare CUDA Arc device printf buffer (header + records) into NVIDIA-identical text.
   ptx = the module's PTX text (format strings). Returns a malloc'd NUL-terminated string (free() it). */
char *bca_printf_decode(const unsigned char *buf, size_t blen, const char *ptx, size_t plen, size_t *out_len);
#endif
