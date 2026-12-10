// Milestone-2 fixtures: dynamic shared memory (extern __shared__, sized at launch) and generic pointers into shared
// memory (cvta.shared / generic loads mixing shared and global). Same PTX on the RTX 8000 and, translated, on Intel.

extern "C" __global__ void k_dynsmem(float *out, const float *in, int n) {
  extern __shared__ float buf[];
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  buf[t] = i < n ? in[i] : 0.0f;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) buf[t] += buf[t + s];
    __syncthreads();
  }
  if (t == 0) out[blockIdx.x] = buf[0];
}

extern "C" __global__ void k_generic_smem(float *out, const float *in, int n, int which) {
  __shared__ float st[256];
  extern __shared__ float dy[];
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  st[t] = i < n ? in[i] : 0.0f;
  dy[t] = i < n ? 2.0f * in[i] : 0.0f;
  __syncthreads();
  const float *p = ((which + blockIdx.x) & 1) ? st : dy;       // generic pointer into static OR dynamic shared
  const float *q = (t & 1) ? p : in;                             // generic pointer: shared OR global
  float v = q[(t & 1) ? (255 - t) : (i % n)];
  if (i < n) out[i] = v + p[t ^ 1];
}
