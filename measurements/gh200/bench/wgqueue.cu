// When a warpgroup's back-to-back wgmma m64n128k16 bf16 (SS or RS, one accumulator) return at issue:
// warpgroup 0 issues n (1 to 16) and reads the clock after the last (thread 0), alone (case 0); or after warpgroup
// 1 has issued 8 of its own and flagged it in shared memory (case 1: both on the same tensor cores).
// Prints per case, form and count n the cycles from the first issue to the n-th's return and to
// their completion, median of 7.
#include "common.cuh"
#include <algorithm>
__device__ __forceinline__ void wg_ss(float* d, u64 a, u64 b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(a), "l"(b));
#else
  __trap();
#endif
}
__device__ __forceinline__ void wg_rs(float* d, const unsigned* x, u64 b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "l"(b));
#else
  __trap();
#endif
}
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WG_ASM(s) asm volatile(s ::: "memory")
#else
#define WG_ASM(s)
#endif

// A K-major operand descriptor with the 128-byte swizzle (as wgmma.cu).
__device__ __forceinline__ u64 desc(unsigned addr) {
  return (u64)((addr >> 4) & 0x3fff) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}


template <int RS, int N>
__global__ void k(u64* r, int both) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ volatile int flag;
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid / 128, 0);
  const unsigned base = smem_addr(smem);
  if (tid == 0) flag = 0;
  for (unsigned i = tid; i < (8192 + 16384) / 4; i += blockDim.x) ((unsigned*)smem)[i] = 0x3f803f80u;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  unsigned x[4] = {0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u};
  const u64 da = desc(base), db = desc(base + 8192);
  if (wg == 1) {
    if (!both) return;
    float d[64];
    for (int i = 0; i < 64; ++i) d[i] = 0.f;
    WG_ASM("wgmma.fence.sync.aligned;");
#pragma unroll
    for (int i = 0; i < 8; ++i) { if (RS) wg_rs(d, x, db); else wg_ss(d, da, db); }
    WG_ASM("wgmma.commit_group.sync.aligned;");
    if (tid == 128) flag = 1;
    WG_ASM("wgmma.wait_group.sync.aligned 0;");
    if (d[0] == 12345.f) r[20] = 1;
  } else {
    float d[64];
    for (int i = 0; i < 64; ++i) d[i] = 0.f;
    if (both) while (!flag) {}
    WG_ASM("wgmma.fence.sync.aligned;");
    const u64 t0 = clk();
#pragma unroll
    for (int i = 0; i < N; ++i) { if (RS) wg_rs(d, x, db); else wg_ss(d, da, db); }
    const u64 t1 = clk();
    WG_ASM("wgmma.commit_group.sync.aligned;");
    WG_ASM("wgmma.wait_group.sync.aligned 0;");
    const u64 te = clk();
    if (tid == 0) { r[0] = t1 - t0; r[1] = te - t0; }
    if (d[0] == 12345.f) r[20] = 1;
  }
}

template <int RS, int N>
static int run(u64* r, int both) {
  auto f = k<RS, N>;
  CK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 8192 + 16384 + 1024));
  std::vector<double> is, ds;
  for (int rep = 0; rep < 9; ++rep) {
    f<<<1, 256, 8192 + 16384 + 1024>>>(r, both); CK(cudaDeviceSynchronize());
    u64 h[2]; CK(cudaMemcpy(h, r, 16, cudaMemcpyDeviceToHost));
    if (rep >= 2) { is.push_back(h[0]); ds.push_back(h[1]); }
  }
  printf("wgqueue %s %s n=%d issue_cycles=%.0f done_cycles=%.0f\n", both ? "behind8" : "alone", RS ? "rs" : "ss", N, median(is), median(ds));
  return 0;
}
int main() {
  u64* r; CK(cudaMalloc(&r, 8 * 32));
  for (int both = 0; both < 2; ++both) {
    run<0, 1>(r, both); run<0, 2>(r, both); run<0, 4>(r, both); run<0, 8>(r, both); run<0, 16>(r, both);
    run<1, 1>(r, both); run<1, 2>(r, both); run<1, 4>(r, both); run<1, 8>(r, both); run<1, 16>(r, both);
  }
  return 0;
}
