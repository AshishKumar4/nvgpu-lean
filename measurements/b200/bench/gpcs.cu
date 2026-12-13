// The GPC layout through what clusters see of it: a cluster's CTAs run in one GPC, so the most clusters of
// `size` CTAs, one CTA an SM, that run at once (cudaOccupancyMaxActiveClusters) is the sum over the GPCs of
// floor(SMs / size). One line a size, 1 to 16; then, for clusters of 16 (one to a GPC of 16 or more), each
// resident cluster's SMs (%smid), which name the SMs a GPC holds.
#include "../../h200/bench/common.cuh"
#include <algorithm>
#include <vector>

constexpr size_t SMEM = 200 << 10;  // one CTA an SM

__global__ void stamp(unsigned* r) {
  extern __shared__ char unused[];
  if (threadIdx.x == 0) r[blockIdx.x] = smid();
}

int main() {
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  CK(cudaFuncSetAttribute(stamp, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  CK(cudaFuncSetAttribute(stamp, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  cudaLaunchConfig_t cfg = {};
  cfg.blockDim = dim3(32);
  cfg.dynamicSmemBytes = SMEM;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  int sixteens = 0;
  for (int size = 1; size <= 16; ++size) {
    at[0].val.clusterDim.x = size; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(size * sms);
    int clusters = 0;
    CK(cudaOccupancyMaxActiveClusters(&clusters, stamp, &cfg));
    printf("gpcs size=%d clusters=%d sms=%d\n", size, clusters, sms);
    if (size == 16) sixteens = clusters;
  }
  // The resident clusters of 16 launched at once: each one's SMs, sorted.
  unsigned* r;
  CK(cudaMalloc(&r, 16 * sixteens * sizeof(unsigned)));
  at[0].val.clusterDim.x = 16;
  cfg.gridDim = dim3(16 * sixteens);
  CK(cudaLaunchKernelEx(&cfg, stamp, r));
  CK(cudaDeviceSynchronize());
  std::vector<unsigned> h(16 * sixteens);
  CK(cudaMemcpy(h.data(), r, h.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
  for (int c = 0; c < sixteens; ++c) {
    std::sort(h.begin() + 16 * c, h.begin() + 16 * c + 16);
    printf("gpcs cluster=%d smids=", c);
    for (int i = 0; i < 16; ++i) printf(i ? ",%u" : "%u", h[16 * c + i]);
    printf("\n");
  }
  return 0;
}
