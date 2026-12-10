/* minimal CUDA language support with NO NVIDIA headers: clang builtins only (spike) */
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#include <__clang_cuda_builtin_vars.h>
static __device__ inline float bca_expf(float x) { return __builtin_expf(x); }
