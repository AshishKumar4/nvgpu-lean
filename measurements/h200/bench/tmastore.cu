// TMA bulk stores and bulk reductions shared -> global: the rates no measurement of ours or in
// the literature isolates (proposed, not yet run). One CTA, then every SM, issues K bulk stores
// (cp.async.bulk.global.shared::cta) or bulk add-reductions (cp.reduce.async.bulk.global.shared::cta
// .add.f32) of S bytes each to distinct addresses, then waits for them to complete
// (cp.async.bulk.commit_group / wait_group 0): issue -> completion time and the achieved rate.
#include "common.cuh"

__device__ __forceinline__ void bulk_s2g(void* dst, unsigned src, unsigned bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
               :: "l"(dst), "r"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void bulk_red_s2g(void* dst, unsigned src, unsigned bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
               :: "l"(dst), "r"(src), "r"(bytes) : "memory");
}

template <bool RED>
__global__ void issue_k(char* dst, unsigned bytes, int k, u64* r) {
  extern __shared__ __align__(128) char buf[];
  for (unsigned i = threadIdx.x * 4; i < bytes; i += blockDim.x * 4) *(float*)(buf + i) = 1.0f;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (threadIdx.x) return;
  char* base = dst + (size_t)blockIdx.x * k * bytes;
  const u64 t0 = gtime();
  for (int i = 0; i < k; ++i) {
    if (RED) bulk_red_s2g(base + (size_t)i * bytes, smem_addr(buf), bytes);
    else bulk_s2g(base + (size_t)i * bytes, smem_addr(buf), bytes);
  }
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  r[blockIdx.x] = gtime() - t0;
}

int main() {
  int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const size_t total = 2ull << 30;
  char* dst; u64* r;
  CK(cudaMalloc(&dst, total)); CK(cudaMemset(dst, 0, total)); CK(cudaMalloc(&r, 264 * sizeof(u64)));
  CK(cudaFuncSetAttribute(issue_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 << 10));
  CK(cudaFuncSetAttribute(issue_k<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 << 10));
  std::vector<u64> h(264);
  for (int red = 0; red < 2; ++red)
    for (int grid : {1, sms})
      for (unsigned s : {4096u, 36864u})
        for (int k : {16, 128}) {
          if ((size_t)grid * k * s > total) continue;
          if (red) issue_k<true><<<grid, 128, s>>>(dst, s, k, r);
          else issue_k<false><<<grid, 128, s>>>(dst, s, k, r);
          if (red) issue_k<true><<<grid, 128, s>>>(dst, s, k, r);
          else issue_k<false><<<grid, 128, s>>>(dst, s, k, r);
          CK(cudaDeviceSynchronize());
          CK(cudaMemcpy(h.data(), r, grid * sizeof(u64), cudaMemcpyDeviceToHost));
          u64 worst = 0;
          for (int b = 0; b < grid; ++b) worst = h[b] > worst ? h[b] : worst;
          const double gbs = (double)grid * k * s / (double)worst;
          printf("tmastore op=%s grid=%d K=%d S=%u: worst issue->complete %llu ns, %.1f GB/s\n",
                 red ? "red.add.f32" : "store", grid, k, s, worst, gbs);
        }
  return 0;
}
