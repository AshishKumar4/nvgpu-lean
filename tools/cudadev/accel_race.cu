// The accelerated mode against another stream's writes during a launch's build (accel.h's `accelKernel`): a kernel
// launched cold on one thread's stream (its lift and compile let the device lock go) while a second thread copies
// into the same 64 KB page of device memory the kernel writes. The copy must survive the kernel's result coming back,
// and the kernel must read its operand as the copy before its launch left it. accel_race.sh runs it under
// NVGPU_LEAN_ACCEL, and once with NVGPU_LEAN_ACCEL_CHECK naming the kernel.
#include <cstdio>
#include <chrono>
#include <cstring>
#include <thread>

__global__ void doubled(const unsigned *in, unsigned *out, unsigned n) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = 2 * in[i] + 1;
}

int main() {
  constexpr unsigned N = 1024, M = 4096;  // the kernel's 4 KB, and the other stream's 16 KB beside it
  unsigned *page;  // one 64 KB page: [0, N) the kernel's input, [N, 2N) its output, [4N, 4N + M) the copy's
  if (cudaMalloc(&page, 65536) != cudaSuccess || cudaMemset(page, 0, 65536) != cudaSuccess) return 1;
  static unsigned in[N], fill[M], back[16384];
  for (unsigned i = 0; i < N; i++) in[i] = i;
  for (unsigned i = 0; i < M; i++) fill[i] = 0xA5A50000u + i;
  if (cudaMemcpy(page, in, sizeof in, cudaMemcpyHostToDevice) != cudaSuccess) return 2;
  cudaStream_t a, b;
  cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking);
  cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking);
  // The kernel's first launch (its build takes seconds), and meanwhile the other thread's copies, repeated
  // so some land while the build runs.
  std::thread other([&] {
    for (int k = 0; k < 200; k++) {
      cudaMemcpyAsync(page + 4 * N, fill, sizeof fill, cudaMemcpyHostToDevice, b);
      cudaStreamSynchronize(b);
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  });
  doubled<<<N / 128, 128, 0, a>>>(page, page + N, N);
  if (cudaStreamSynchronize(a) != cudaSuccess) return 3;
  other.join();
  if (cudaMemcpy(back, page, sizeof back, cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
  unsigned lost = 0, wrong = 0;
  for (unsigned i = 0; i < M; i++) lost += back[4 * N + i] != fill[i];
  for (unsigned i = 0; i < N; i++) wrong += back[N + i] != 2 * i + 1;
  printf("accel_race: %u of %u copied words lost, %u of %u results wrong\n", lost, M, wrong, N);
  return lost || wrong ? 5 : 0;
}
