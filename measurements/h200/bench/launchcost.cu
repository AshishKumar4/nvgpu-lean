// The launch cost Nsight Compute's gpc__cycles_elapsed includes beyond a kernel's CTAs: kernels
// whose own work is a few instructions, profiled one launch at a time (run under `ncu`, see
// run-launchcost.sh). Each is launched 4 times: the first launch of the module (its code cold) and
// three more (warm). The model simulates the same kernels; gpcLaunchCycles is the measured
// elapsed cycles minus what the model prices for them (the CTA's issue, its constant and code
// misses), DESIGN §5.
#include "common.cuh"

__global__ void empty() {}

__global__ void store_param(unsigned* out, unsigned v) { if (threadIdx.x == 0) out[0] = v; }

__global__ void wave_empty() {}

int main() {
  unsigned* out; CK(cudaMalloc(&out, 64));
  int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  for (int i = 0; i < 4; ++i) { empty<<<1, 32>>>(); CK(cudaDeviceSynchronize()); }
  for (int i = 0; i < 4; ++i) { store_param<<<1, 32>>>(out, 7u + i); CK(cudaDeviceSynchronize()); }
  for (int i = 0; i < 4; ++i) { wave_empty<<<sms, 128>>>(); CK(cudaDeviceSynchronize()); }
  printf("launchcost sms=%d done\n", sms);
  return 0;
}
