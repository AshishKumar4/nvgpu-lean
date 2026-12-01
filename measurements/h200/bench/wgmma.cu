// The tensor core's shared-memory operand path on Hopper: wgmma SS (A and B from shared memory,
// 128-byte swizzled, K-major, bf16 into f32) back to back from one or two warpgroups, alone and
// beside a warp streaming TMA bulk copies into the CTA's shared memory or one streaming LDS.128.
// Reports cycles per wgmma instruction per warpgroup and the share of the dense tensor peak
// (2048 multiply-adds per SM per cycle) the CTA reached. A model in which the operand reads take the
// shared-memory data port slows under the copies; one with its own port does not.
#include "common.cuh"

template <int N> __device__ __forceinline__ void wgmma(float* d, u64 a, u64 b);
template <> __device__ __forceinline__ void wgmma<64>(float* d, u64 a, u64 b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(a), "l"(b));
#else
  __trap();
#endif
}
template <> __device__ __forceinline__ void wgmma<128>(float* d, u64 a, u64 b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(a), "l"(b));
#else
  __trap();
#endif
}
template <> __device__ __forceinline__ void wgmma<256>(float* d, u64 a, u64 b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) : "l"(a), "l"(b));
#else
  __trap();
#endif
}

// wgmma exists on sm_90a alone; a build for another target (nvcc's compute_90 PTX) traps.
// A K-major operand descriptor with the 128-byte swizzle: rows of 128 bytes, 8 rows (1024 bytes)
// apart in the stride dimension (PTX ISA §9.7.15.5.1, matrix descriptor).
__device__ __forceinline__ u64 desc(unsigned addr) {
  return (u64)((addr >> 4) & 0x3fff) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WG_ASM(x) asm volatile(x ::: "memory")
#else
#define WG_ASM(x)
#endif

constexpr int ITERS = 512;

// mode 0: the warpgroups alone; 1: warp `traffic` streams 16 KB bulk copies into shared memory;
// 2: it streams LDS.128 over 16 KB. Shared layout: A (64 x 64 bf16, 8 KB), B (N x 64, N/8 KB) per
// warpgroup, then the traffic buffer (16 KB), all 1024-aligned.
template <int N>
__global__ void gmma(u64* r, int wgs, int mode, const float4* src) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ __align__(8) u64 bar;
  __shared__ volatile int stop;
  // The warpgroup index made warp-uniform (as CUTLASS's canonical_warp_group_idx): ptxas otherwise
  // serializes the wgmma of a branch it cannot prove convergent (C7520).
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid / 128, 0);
  const unsigned base = smem_addr(smem);
  const unsigned per = 8192 + N * 128;
  const unsigned traffic = base + wgs * per;
  if (tid == 0) { mbar_init(smem_addr(&bar), 1); stop = 0; }
  for (unsigned i = tid; i < (wgs * per + 16384) / 4; i += blockDim.x) ((unsigned*)smem)[i] = 0x3f803f80u;
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (wg < wgs) {
    float d[N / 2];
    for (int i = 0; i < N / 2; ++i) d[i] = 0.f;
    const unsigned a = base + wg * per, b = a + 8192;
    WG_ASM("wgmma.fence.sync.aligned;");
    const u64 t0 = clk();
    for (int it = 0; it < ITERS; ++it) {
#pragma unroll
      for (int k = 0; k < 4; ++k) wgmma<N>(d, desc(a + 32 * k), desc(b + 32 * k));
      WG_ASM("wgmma.commit_group.sync.aligned;");
      WG_ASM("wgmma.wait_group.sync.aligned 1;");
    }
    WG_ASM("wgmma.wait_group.sync.aligned 0;");
    const u64 t1 = clk();
    float s = 0.f;
    for (int i = 0; i < N / 2; ++i) s += d[i];
    if (tid % 128 == 0) { r[wg] = (t1 - t0); r[8 + wg] = (u64)s; }
    __syncwarp();
    if (tid == 0) stop = 1;
  } else if (tid == wgs * 128) {
    // The traffic warp's first lane: copies or loads until the warpgroups finish.
    u64 n = 0;
    unsigned x = 0, phase = 0;
    while (!stop) {
      if (mode == 1) {
        mbar_expect_tx(smem_addr(&bar), 16384);
        bulk_g2s(traffic, src, 16384, smem_addr(&bar));
        mbar_wait(smem_addr(&bar), phase);
        phase ^= 1;
      } else if (mode == 2) {
        for (unsigned o = 0; o < 16384; o += 16) {
          unsigned v0, v1, v2, v3;
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(traffic + o));
          x ^= v0 ^ v1 ^ v2 ^ v3;
        }
      } else break;
      ++n;
    }
    r[16] = n; r[17] = x;
  }
}

template <int N>
void run(u64* r, const float4* src) {
  u64 h[18];
  const char* modes[3] = {"alone", "tma", "lds"};
  for (int wgs = 1; wgs <= 2; ++wgs)
    for (int mode = 0; mode < 3; ++mode) {
      const int bytes = wgs * (8192 + N * 128) + 16384;
      CK(cudaFuncSetAttribute(gmma<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      CK(cudaMemset(r, 0, 18 * sizeof(u64)));
      gmma<N><<<1, wgs * 128 + 32, bytes>>>(r, wgs, mode, src);
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h, r, sizeof(h), cudaMemcpyDeviceToHost));
      const u64 cyc = std::max(h[0], wgs > 1 ? h[1] : 0ull);
      const double per = (double)cyc / (ITERS * 4);
      const double macs = (double)wgs * ITERS * 4 * 64.0 * N * 16;
      printf("wgmma n=%d warpgroups=%d %s cycles_per_wgmma=%.1f peak_share=%.3f traffic_rounds=%llu\n", N, wgs,
             modes[mode], per, macs / (2048.0 * cyc), h[16]);
    }
}

int main() {
  u64* r; float4* src;
  CK(cudaMalloc(&r, 64 * sizeof(u64)));
  CK(cudaMalloc(&src, 16384)); CK(cudaMemset(src, 0, 16384));
  run<64>(r, src);
  run<128>(r, src);
  run<256>(r, src);
  return 0;
}
