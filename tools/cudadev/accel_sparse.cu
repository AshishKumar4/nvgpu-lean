// The accelerated mode over a device whose memory spans far more addresses than it holds (harness.h's `resBack`): a
// reservation as large as the device mapped only at its start, as a workspace grows (Rime's), and after it a second
// reservation mapped whole, as a collective's buffer. The span from the first byte to the last mapped one is the
// device's size, more than the host GPU has; backed only where mapped, the kernel runs there (not in the simulator)
// and reads and writes both ranges. accel_sparse.sh runs it under NVGPU_LEAN_ACCEL with NVGPU_LEAN_VERBOSE.
#include <cuda.h>
#include <cstdio>
#include <vector>

__global__ void sum(const unsigned *a, const unsigned *b, unsigned *out, unsigned n) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + 3 * b[i];
}

#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { fprintf(stderr, "%s: %d\n", #x, (int)r_); return 1; } } while (0)

int main() {
  constexpr unsigned N = 4096;
  if (cudaFree(nullptr) != cudaSuccess) return 1;
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  size_t gran = 0, freeB = 0, total = 0;
  CK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  CK(cuMemGetInfo(&freeB, &total));
  const size_t whole = total / gran * gran;
  CUmemAccessDesc acc = {};
  acc.location = prop.location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  // The workspace: the device's size of addresses, a granule of memory at its start.
  CUdeviceptr ws, piece;
  CUmemGenericAllocationHandle hw, hp;
  CK(cuMemAddressReserve(&ws, whole, 0, 0, 0));
  CK(cuMemCreate(&hw, gran, &prop, 0));
  CK(cuMemMap(ws, gran, 0, hw, 0));
  CK(cuMemSetAccess(ws, gran, &acc, 1));
  // The collective's piece: reserved after it, mapped whole.
  CK(cuMemAddressReserve(&piece, gran, 0, 0, 0));
  CK(cuMemCreate(&hp, gran, &prop, 0));
  CK(cuMemMap(piece, gran, 0, hp, 0));
  CK(cuMemSetAccess(piece, gran, &acc, 1));
  std::vector<unsigned> a(N), b(N), back(N);
  for (unsigned i = 0; i < N; i++) a[i] = i, b[i] = 7 * i + 1;
  CK(cuMemcpyHtoD(ws, a.data(), 4 * N));
  CK(cuMemcpyHtoD(piece, b.data(), 4 * N));
  // Its output in the workspace past its input, and again in the piece past its own.
  unsigned *pa = (unsigned *)ws, *pb = (unsigned *)piece;
  sum<<<N / 128, 128>>>(pa, pb, pa + N, N);
  sum<<<N / 128, 128>>>(pa + N, pb, pb + N, N);
  if (cudaDeviceSynchronize() != cudaSuccess) return 2;
  unsigned wrong = 0;
  CK(cuMemcpyDtoH(back.data(), ws + 4 * N, 4 * N));
  for (unsigned i = 0; i < N; i++) wrong += back[i] != a[i] + 3 * b[i];
  CK(cuMemcpyDtoH(back.data(), piece + 4 * N, 4 * N));
  for (unsigned i = 0; i < N; i++) wrong += back[i] != a[i] + 6 * b[i];
  printf("accel_sparse: span %.1f GB, %u wrong\n", (double)(piece + gran - ws) / 1e9, wrong);
  return wrong ? 3 : 0;
}
