// Launches the simulator runs between accelerated ones (a check of the accelerated mode, not a timing): a 64 MB
// buffer filled on the host's GPU, a few words of it rewritten by a kernel left to the simulator (run with
// NVGPU_LEAN_ACCEL_SIMULATE=_Z7scatterPjjj), then every word read on the host's GPU again and summed there. The
// sum holds only if the simulator's writes reached the host's GPU, and the rest of the buffer stayed as the
// host's GPU wrote it. Prints the sums against the expected and the result read back.
#include "common.cuh"

__global__ void fill(unsigned* p, unsigned n) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = i * 2654435761u;
}

__global__ void scatter(unsigned* p, unsigned stride, unsigned v) {
  const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * stride;
  p[i] = v + i;
}

__global__ void sum(const unsigned* p, unsigned n, unsigned long long* out) {
  unsigned long long s = 0;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) s += p[i] ^ (i * 7u);
  atomicAdd(out, s);
}

int main() {
  const unsigned n = 16u << 20, stride = 1u << 18, hits = n / stride;  // 64 MB; a word every 1 MB
  unsigned* p;
  unsigned long long* out;
  CK(cudaMalloc(&p, n * 4ull));
  CK(cudaMalloc(&out, 8));
  int bad = 0;
  for (int round = 0; round < 3; round++) {
    fill<<<256, 256>>>(p, n);
    scatter<<<1, hits>>>(p, stride, 12345u * (round + 1));
    CK(cudaMemset(out, 0, 8));
    sum<<<256, 256>>>(p, n, out);
    unsigned long long got = 0, want = 0;
    CK(cudaMemcpy(&got, out, 8, cudaMemcpyDeviceToHost));
    for (unsigned i = 0; i < n; i++) {
      const unsigned v = i % stride == 0 ? 12345u * (round + 1) + i : i * 2654435761u;
      want += v ^ (i * 7u);
    }
    printf("simmix round=%d sum=%llu want=%llu %s\n", round, got, want, got == want ? "ok" : "WRONG");
    bad |= got != want;
  }
  return bad;
}
