// The reserved shared memory of a CTA pair at launch, before and after a tcgen05.alloc
// .cta_group::2 (sm_100a): ptxas's allocation code keeps an mbarrier and its phase in it (from
// offset 0x40), which the driver or the hardware sets up. Prints each CTA's first 0x400 bytes as
// 32-bit words, at launch and after the allocation, then the column it got.
#include <cstdio>
#include <cstdint>

__global__ void __cluster_dims__(2, 1, 1) reserved(uint32_t* out) {
  __shared__ unsigned taddr;
  unsigned rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int t = threadIdx.x;
  uint32_t* o = out + rank * 600;
  for (int i = t; i < 256; i += blockDim.x) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(4 * i) : "memory");
    o[i] = v;
  }
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (t < 32) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 64;" :: "r"((unsigned)__cvta_generic_to_shared(&taddr)) : "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  for (int i = t; i < 256; i += blockDim.x) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(4 * i) : "memory");
    o[256 + i] = v;
  }
  if (t == 0) o[512] = taddr;
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (t < 32) {
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 64;" :: "r"(taddr) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
}

int main() {
  uint32_t* d; cudaMalloc(&d, 1200 * 4); cudaMemset(d, 0xff, 1200 * 4);
  reserved<<<2, 64>>>(d);
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) { printf("error %s\n", cudaGetErrorString(e)); return 1; }
  uint32_t h[1200]; cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  for (int r = 0; r < 2; ++r) {
    printf("cta %d column %u\n", r, h[r * 600 + 512]);
    for (int phase = 0; phase < 2; ++phase) {
      printf("cta %d %s", r, phase ? "after" : "launch");
      for (int i = 0; i < 256; ++i) if (h[r * 600 + phase * 256 + i]) printf(" %03x:%08x", 4 * i, h[r * 600 + phase * 256 + i]);
      printf("\n");
    }
  }
  return 0;
}
