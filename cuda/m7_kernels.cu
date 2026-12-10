// Milestone-7 fixtures: the fp64 subset translated WITHOUT fp64 hardware (llama.cpp pool2d: cvt.rn.f64.s32 ->
// rcp.rn.f64 -> cvt.rn.ftz.f32.f64). Bitwise vs the RTX 8000 (tools/m1_ab.py, BCA_FIXTURE_SET=m7).
extern "C" __global__ void k_pool(unsigned *out, const int *in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float r, rf;
  asm("{ .reg .f64 a, b; cvt.rn.f64.s32 a, %1; rcp.rn.f64 b, a; cvt.rn.f32.f64 %0, b; }" : "=f"(r) : "r"(in[i]));
  asm("{ .reg .f64 a, b; cvt.rn.f64.s32 a, %1; rcp.rn.f64 b, a; cvt.rn.ftz.f32.f64 %0, b; }" : "=f"(rf) : "r"(in[i]));
  out[2 * i] = __float_as_uint(r); out[2 * i + 1] = __float_as_uint(rf);
}
extern "C" __global__ void k_f64(unsigned long long *out, const unsigned long long *in, const int *iv, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned long long q, s; float f, ff;
  asm("{ .reg .f64 a, b; mov.b64 a, %1; rcp.rn.f64 b, a; mov.b64 %0, b; }" : "=l"(q) : "l"(in[i]));
  asm("{ .reg .f64 a; mov.b64 a, %1; cvt.rn.f32.f64 %0, a; }" : "=f"(f) : "l"(in[i]));
  asm("{ .reg .f64 a; mov.b64 a, %1; cvt.rn.ftz.f32.f64 %0, a; }" : "=f"(ff) : "l"(in[i]));
  asm("{ .reg .f64 a; cvt.rn.f64.s32 a, %1; mov.b64 %0, a; }" : "=l"(s) : "r"(iv[i]));
  out[3 * i] = q; out[3 * i + 1] = ((unsigned long long)__float_as_uint(ff) << 32) | __float_as_uint(f); out[3 * i + 2] = s;
}
