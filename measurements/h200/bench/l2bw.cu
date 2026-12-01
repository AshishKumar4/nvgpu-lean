// L2 read bandwidth: every SM's CTAs read an L2-resident buffer, bypassing L1 (ld.global.cg),
// 4, 8 and 16 bytes per thread per load, 1 and 2 CTAs of 1024 threads per SM. The buffer is
// read once to warm it; each thread then sweeps it at a stride of the whole grid. Reports the
// chip's bytes per SM-clock cycle (first CTA start to last CTA end, %globaltimer and the SM clock)
// and per SM.
#include "common.cuh"

__device__ __forceinline__ float sum(float v) { return v; }
__device__ __forceinline__ float sum(double v) { return (float)v; }
__device__ __forceinline__ float sum(float4 v) { return v.x + v.y + v.z + v.w; }

template <typename T>
__global__ void sweep(const T* __restrict__ a, size_t n, int reps, u64* r, float* sink) {
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, stride = (size_t)gridDim.x * blockDim.x;
  float acc = 0;
  __syncthreads();
  const u64 t0 = gtime();
  for (int k = 0; k < reps; ++k)
    for (size_t i = tid; i < n; i += stride) acc += sum(__ldcg(a + i));
  __syncthreads();
  const u64 t1 = gtime();
  if (threadIdx.x == 0) { r[2 * blockIdx.x] = t0; r[2 * blockIdx.x + 1] = t1; }
  if (acc == -1.0f) sink[0] = acc;
}

template <typename T>
void run(const char* name, void* buf, size_t bytes, int sms, int perSm, u64* r, double mhz) {
  const size_t n = bytes / sizeof(T);
  const int grid = sms * perSm, reps = 8;
  sweep<T><<<grid, 1024>>>((const T*)buf, n, 1, r, (float*)buf);
  sweep<T><<<grid, 1024>>>((const T*)buf, n, reps, r, (float*)buf);
  CK(cudaDeviceSynchronize());
  std::vector<u64> h(2 * grid);
  CK(cudaMemcpy(h.data(), r, h.size() * sizeof(u64), cudaMemcpyDeviceToHost));
  u64 lo = ~0ull, hi = 0;
  for (int b = 0; b < grid; ++b) { lo = h[2 * b] < lo ? h[2 * b] : lo; hi = h[2 * b + 1] > hi ? h[2 * b + 1] : hi; }
  const double cycles = (double)(hi - lo) * mhz / 1000.0;
  const double total = (double)n * sizeof(T) * reps;
  printf("l2bw type=%s ctas_per_sm=%d buffer_kb=%zu bytes_per_cycle=%.1f per_sm=%.2f\n",
         name, perSm, bytes >> 10, total / cycles, total / cycles / sms);
}

int main() {
  int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  int khz; CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
  const char* env = getenv("SM_MHZ");
  const double mhz = env ? atof(env) : khz / 1000.0;
  printf("l2bw sms=%d sm_mhz=%.0f\n", sms, mhz);
  void* buf; CK(cudaMalloc(&buf, 32u << 20)); CK(cudaMemset(buf, 0, 32u << 20));
  u64* r; CK(cudaMalloc(&r, 2 * 4 * sms * sizeof(u64)));
  for (int perSm : {1, 2}) {
    run<float>("f32", buf, 8u << 20, sms, perSm, r, mhz);
    run<double>("f64", buf, 8u << 20, sms, perSm, r, mhz);
    run<float4>("f32x4", buf, 8u << 20, sms, perSm, r, mhz);
  }
  // The same 16-byte sweep over buffers from 1 to 32 MB, two CTAs per SM: what a hot set small
  // enough for each L2 partition to hold a copy reads at, against one that does not fit.
  for (size_t mb : {1, 2, 4, 16, 32}) run<float4>("f32x4", buf, mb << 20, sms, 2, r, mhz);
  return 0;
}
