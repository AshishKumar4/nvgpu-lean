// The unwritten check's own case (check.sh; README, NVGPU_LEAN_FILL): a kernel writes 200 of a buffer's
// 256 words (zeros among them, which only the fill tells from unwritten bytes), and a second buffer is
// written whole by a memset; both are read back whole. Run twice, fresh memory 0 and then 0xA5, the
// check finds the first buffer's last 56 words unwritten and nothing of the second.
#include <cstdio>
#include <cuda_runtime.h>

__global__ void partial(int* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = i % 3 == 0 ? 0 : i;
}

int main() {
  const int words = 256, written = 200;
  int *a, *b;
  if (cudaMalloc(&a, words * sizeof(int)) != cudaSuccess || cudaMalloc(&b, words * sizeof(int)) != cudaSuccess) {
    printf("unwritten: allocation failed\n");
    return 1;
  }
  partial<<<(written + 127) / 128, 128>>>(a, written);
  cudaMemset(b, 0, words * sizeof(int));
  int ha[words], hb[words];
  cudaMemcpy(ha, a, sizeof ha, cudaMemcpyDeviceToHost);
  cudaMemcpy(hb, b, sizeof hb, cudaMemcpyDeviceToHost);
  for (int i = 0; i < written; ++i)
    if (ha[i] != (i % 3 == 0 ? 0 : i)) { printf("unwritten: word %d is %d\n", i, ha[i]); return 1; }
  for (int i = 0; i < words; ++i)
    if (hb[i] != 0) { printf("unwritten: the memset buffer's word %d is %d\n", i, hb[i]); return 1; }
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) { printf("unwritten: %s\n", cudaGetErrorString(e)); return 1; }
  return 0;
}
