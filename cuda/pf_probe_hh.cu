#include <cstdio>
extern "C" __global__ void k_probe(const int *v) {
  if (threadIdx.x) return;
  int one = v[0], two = v[1];
  printf("A %hhd %x %x %x\n", (char)one, 0x11111111, 0x22222222, 0x33333333);
  printf("B %hd %x %x %x\n", (short)one, 0x11111111, 0x22222222, 0x33333333);
  printf("C %hhd %hhd %x %x\n", (char)one, (char)two, 0x11111111, 0x22222222);
  printf("D %x %hhd %x\n", 0x11111111, (char)5, 0x22222222);
  printf("E %c %x %x\n", 'Z' + one - 1, 0x11111111, 0x22222222);
  printf("F %hu %x\n", (unsigned short)7, 0xdeadbeef);
  printf("G %ld %hhd %lx\n", 0x1122334455667788L * one, (char)3, 0x99aabbccddeeff00L);
  printf("H %c%c%c|\n", 'C' + one - 1, 'U', 'D');
  printf("I %d %d %d %d %d %d|\n", 1, 2, 3, 4, 5, 6 * one);
  printf("J %hu %c%c%c|\n", (unsigned short)one, 'C', 'U', 'D');
}
#include <cstdio>
extern "C" __global__ void k_probe2(const int *v) {
  if (threadIdx.x) return;
  int one = v[0];
  printf("K %hhd %x %x %x %x %x\n", (char)one, 0x11, 0x22, 0x33, 0x44, 0x55);
  printf("L %hhd %hhd %hhd %x %x %x %x\n", (char)one, (char)2, (char)3, 0x11, 0x22, 0x33, 0x44);
  printf("M %hhd %hhd %x %x %x %x\n", (char)one, (char)2, 0x11, 0x22, 0x33, 0x44);
  printf("N %hhd %hhd %lx %lx\n", (char)one, (char)2, 0x11L, 0x22L);
  printf("O %hhd %hhd %c %c %c %c\n", (char)one, (char)2, 'a', 'b', 'c', 'd');
}
