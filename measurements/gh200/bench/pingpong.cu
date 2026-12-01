// FlashAttention-3's consumer schedule in miniature: two warpgroups take turns through named
// barriers. Each iteration a warpgroup waits for its turn (bar.sync on its barrier, 256 threads),
// issues K wgmma m64n128k16 (SS) and commits, hands the turn over (bar.arrive on the other's
// barrier), waits for its MMAs, runs A dependent-free ALU operations a thread (exp2 and max over
// its accumulators), then issues K more wgmma (RS, A from registers) and waits for them.
// Prints per K and A: the cycles of ITER iterations (warpgroup 0's thread 0, median of 7), and per
// warpgroup the cycles of each phase (bar.sync, first issue, its wait, ALU, second issue, its wait),
// summed over iterations.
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



template <int K, int A>
__global__ void k(u64* r, int iters) {
  extern __shared__ __align__(1024) unsigned char smem[];
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid / 128, 0);
  const unsigned base = smem_addr(smem);
  for (unsigned i = tid; i < (8192 + 16384) / 4; i += blockDim.x) ((unsigned*)smem)[i] = 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  const u64 da = desc(base), db = desc(base + 8192);
  float d[64];
  for (int i = 0; i < 64; ++i) d[i] = 0.f;
  u64 ph[6] = {0, 0, 0, 0, 0, 0};
  if (wg == 1) asm volatile("bar.arrive 1, 256;" ::: "memory");
  const u64 t0 = clk();
  for (int it = 0; it < iters; ++it) {
    const u64 a0 = clk();
    if (wg == 0) asm volatile("bar.sync 1, 256;" ::: "memory"); else asm volatile("bar.sync 2, 256;" ::: "memory");
    const u64 a1 = clk();
    WG_ASM("wgmma.fence.sync.aligned;");
#pragma unroll
    for (int i = 0; i < K; ++i) wg_ss(d, da, db);
    WG_ASM("wgmma.commit_group.sync.aligned;");
    const u64 a2 = clk();
    if (wg == 0) asm volatile("bar.arrive 2, 256;" ::: "memory"); else asm volatile("bar.arrive 1, 256;" ::: "memory");
    WG_ASM("wgmma.wait_group.sync.aligned 0;");
    const u64 a3 = clk();
    float m = d[0];
#pragma unroll
    for (int j = 0; j < A / 2; ++j) { float v = exp2f(d[j % 64] * 0.001f); m = fmaxf(m, v); d[j % 64] = v; }
    unsigned x[4];
    x[0] = __float_as_uint(m) & 0x3fff3fffu; x[1] = x[0]; x[2] = x[0]; x[3] = x[0];
    const u64 a4 = clk();
    WG_ASM("wgmma.fence.sync.aligned;");
#pragma unroll
    for (int i = 0; i < K; ++i) wg_rs(d, x, db);
    WG_ASM("wgmma.commit_group.sync.aligned;");
    const u64 a5 = clk();
    WG_ASM("wgmma.wait_group.sync.aligned 0;");
    const u64 a6 = clk();
    ph[0] += a1 - a0; ph[1] += a2 - a1; ph[2] += a3 - a2; ph[3] += a4 - a3; ph[4] += a5 - a4; ph[5] += a6 - a5;
  }
  const u64 t1 = clk();
  if (tid % 128 == 0) { r[8 * wg] = t1 - t0; for (int p = 0; p < 6; ++p) r[8 * wg + 1 + p] = ph[p]; }
  if (d[0] == 12345.f) r[20] = 1;
}

template <int K, int A>
static int run(u64* r, int iters) {
  auto f = k<K, A>;
  CK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 8192 + 16384 + 1024));
  std::vector<double> v[14];
  for (int rep = 0; rep < 9; ++rep) {
    f<<<1, 256, 8192 + 16384 + 1024>>>(r, iters); CK(cudaDeviceSynchronize());
    u64 h[16]; CK(cudaMemcpy(h, r, 128, cudaMemcpyDeviceToHost));
    if (rep >= 2) for (int j = 0; j < 7; ++j) { v[j].push_back(h[j]); v[7 + j].push_back(h[8 + j]); }
  }
  printf("pingpong K=%d A=%d iters=%d cycles=%.0f", K, A, iters, median(v[0]));
  const char* nm[6] = {"bar", "issueS", "waitS", "alu", "issueR", "waitR"};
  for (int w = 0; w < 2; ++w) for (int p = 0; p < 6; ++p) printf(" %s%d=%.0f", nm[p], w, median(v[7 * w + 1 + p]));
  printf("\n");
  return 0;
}
int main() {
  u64* r; CK(cudaMalloc(&r, 8 * 32));
  const int it = 16;
  run<2, 0>(r, it); run<2, 64>(r, it); run<2, 256>(r, it);
  run<4, 0>(r, it); run<4, 64>(r, it); run<4, 256>(r, it);
  run<8, 0>(r, it); run<8, 64>(r, it); run<8, 256>(r, it);
  return 0;
}
