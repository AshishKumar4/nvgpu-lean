// Tensor stores (UTMASTG) as Accel-Sim's tma_tensor runs them: CTAs of 32 x 32 threads fill a
// 32 x 32 int tile, then thread 0 stores it R times to its tile of a 1024 x 1024 matrix, waiting
// for each store's read (wait_group.read 0). Per launch: the kernel's time (events), and per CTA,
// by %globaltimer: its start, the loop's end, and when its stores have completed (wait_group 0);
// for R = 1 .. 128 and grids of 1, 132 and 1024 CTAs.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>

__device__ __forceinline__ unsigned long long now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void store(const __grid_constant__ CUtensorMap map, int rounds, unsigned long long* t, int print) {
  __shared__ alignas(128) int tile[32][32];
  int x = 32 * (blockIdx.x % 32), y = 32 * (blockIdx.x / 32 % 32);
  unsigned long long t0 = now();
  // As Accel-Sim's tma_tensor: CTA 0's thread 0 prints the map's address first.
  if (print && blockIdx.x == 0 && threadIdx.x == 0 && threadIdx.y == 0) printf("TensorMap address: %p\n", &map);
  tile[threadIdx.y][threadIdx.x] = 1 + x + threadIdx.x + 1024 * (y + threadIdx.y);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    unsigned s = (unsigned)__cvta_generic_to_shared(tile);
    for (int i = 0; i < rounds; ++i) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"(&map), "r"(x), "r"(y), "r"(s) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    unsigned long long t1 = now();
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    unsigned long long t2 = now();
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    t[4 * blockIdx.x] = t0; t[4 * blockIdx.x + 1] = t1; t[4 * blockIdx.x + 2] = t2; t[4 * blockIdx.x + 3] = sm;
  }
}

typedef CUresult (*Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                           const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                           CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

int main(int argc, char** argv) {
  // With arguments GRID ROUNDS: one launch of that configuration (for a profiler), nothing printed.
  int one_grid = argc > 2 ? atoi(argv[1]) : 0, one_rounds = argc > 2 ? atoi(argv[2]) : 0;
  int* mat; cudaMalloc(&mat, 4 << 20);
  unsigned long long* t; cudaMalloc(&t, 8 * 4 * 1024);
  void* fn = nullptr; cudaDriverEntryPointQueryResult q;
  cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
  if (!fn) { printf("no cuTensorMapEncodeTiled\n"); return 1; }
  CUtensorMap map;
  cuuint64_t dims[2] = {1024, 1024}, strides[1] = {4096};
  cuuint32_t box[2] = {32, 32}, es[2] = {1, 1};
  CUresult r = ((Encode)fn)(&map, CU_TENSOR_MAP_DATA_TYPE_INT32, 2, mat, dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { printf("encode failed %d\n", (int)r); return 1; }
  if (one_grid) {
    store<<<one_grid, dim3(32, 32)>>>(map, one_rounds, t, 0);
    cudaDeviceSynchronize();
    return 0;
  }
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  printf("print grid rounds  kernel_us  cta_loop_us(median,max)  cta_complete_wait_us(median,max)  span_us(first start..last done)\n");
  // TMAPROBE_SMALL: grids 1 and 132, rounds to 32, no printf (a simulator's budget).
  bool small = getenv("TMAPROBE_SMALL") != nullptr;
  for (int print : {0, 1})
  for (int grid : {1, 132, 1024})
    for (int rounds : {1, 2, 4, 8, 16, 32, 128}) {
      if (print && grid != 1024) continue;
      if (small && (print || grid == 1024 || rounds > 32)) continue;
      float best = 1e9f; std::vector<unsigned long long> h(4 * grid), keep;
      for (int rep = 0; rep < (small ? 1 : 5); ++rep) {
        cudaEventRecord(a);
        store<<<grid, dim3(32, 32)>>>(map, rounds, t, print);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b);
        if (ms < best) { best = ms; cudaMemcpy(h.data(), t, 8 * h.size(), cudaMemcpyDeviceToHost); keep = h; }
      }
      std::vector<double> loop, wait;
      unsigned long long first = ~0ull, last = 0;
      for (int c = 0; c < grid; ++c) {
        loop.push_back((keep[4 * c + 1] - keep[4 * c]) / 1e3);
        wait.push_back((keep[4 * c + 2] - keep[4 * c + 1]) / 1e3);
        first = std::min(first, keep[4 * c]); last = std::max(last, keep[4 * c + 2]);
      }
      std::sort(loop.begin(), loop.end()); std::sort(wait.begin(), wait.end());
      printf("%5d %4d %6d  %9.2f  %9.2f %9.2f  %9.2f %9.2f  %9.2f\n", print, grid, rounds, best * 1e3, loop[grid / 2], loop.back(),
             wait[grid / 2], wait.back(), (last - first) / 1e3);
      fflush(stdout);
    }
  cudaError_t e = cudaGetLastError(); if (e) printf("error %s\n", cudaGetErrorString(e));
  return 0;
}
