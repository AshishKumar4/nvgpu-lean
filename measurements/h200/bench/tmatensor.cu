// TMA tensor stores (cp.async.bulk.tensor.2d.global.shared::cta) of a 32 x 32 int box, the shape
// Accel-Sim's tma_tensor benchmark stores. One CTA, then every SM, each issuing K stores of its
// own box then waiting for all (wait_group 0): issue to completion and the rate. Two tensors: a
// 1024-int-wide matrix (each box row its own 128-byte line, 4 KB apart) and a 32-int-wide one
// (each box 4 KB contiguous, as a bulk store's), to separate a box's rows from its bytes.
#include "common.cuh"
#include <cudaTypedefs.h>

__global__ void tensor_k(const __grid_constant__ CUtensorMap map, int tiles_x, int k, int read_only, u64* r) {
  __shared__ alignas(128) int box[32][32];
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) box[i / 32][i % 32] = i;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (threadIdx.x) return;
  const int tile = blockIdx.x;
  const int x = (tile % tiles_x) * 32, y = (tile / tiles_x) * 32;
  const unsigned s = (unsigned)__cvta_generic_to_shared(box);
  const u64 t0 = gtime();
  for (int i = 0; i < k; ++i)
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"(&map), "r"(x), "r"(y), "r"(s) : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  if (read_only) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  else asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  r[blockIdx.x] = gtime() - t0;
}

int main() {
  int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
  cudaDriverEntryPointQueryResult q;
  CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q));
  const size_t bytes = 4u << 20;
  int* mat; CK(cudaMalloc(&mat, bytes)); CK(cudaMemset(mat, 0, bytes));
  u64* r; CK(cudaMalloc(&r, 1024 * sizeof(u64)));
  std::vector<u64> h(1024);
  for (int wide : {1, 0}) {
    const cuuint64_t w = wide ? 1024 : 32, hgt = (bytes / 4) / w;
    cuuint64_t dims[2] = {w, hgt}, strides[1] = {w * 4};
    cuuint32_t box[2] = {32, 32}, es[2] = {1, 1};
    CUtensorMap map;
    if (encode(&map, CU_TENSOR_MAP_DATA_TYPE_INT32, 2, mat, dims, strides, box, es,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
      printf("encode failed\n"); return 1;
    }
    const int tiles_x = (int)(w / 32);
    for (int grid : {1, sms})
      for (int k : {16, 128})
        for (int ro : {0, 1}) {
          tensor_k<<<grid, 128>>>(map, tiles_x, k, ro, r);
          tensor_k<<<grid, 128>>>(map, tiles_x, k, ro, r);
          CK(cudaDeviceSynchronize());
          CK(cudaMemcpy(h.data(), r, grid * sizeof(u64), cudaMemcpyDeviceToHost));
          u64 worst = 0;
          for (int b = 0; b < grid; ++b) worst = h[b] > worst ? h[b] : worst;
          printf("tmatensor tensor=%s grid=%d K=%d wait=%s: worst issue->complete %llu ns, %.1f GB/s\n",
                 wide ? "wide" : "narrow", grid, k, ro ? "read" : "all", worst,
                 (double)grid * k * 4096 / (double)worst);
        }
  }
  return 0;
}
