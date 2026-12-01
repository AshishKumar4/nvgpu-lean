// Whether the tensor core's shared-memory operand reads slow other warps' shared-memory accesses: warpgroup 0 runs wgmma
// m64n128k16 bf16 back to back (SS: A and B from shared memory; RS: B only) while warpgroup 1 times shared-memory loads
// or stores from a 16 KB buffer of its own: kind 0, LDS.64, 8 independent a round (throughput); 1, a dependent LDS.32
// chain (latency); 2, STS.128, 8 a round; 3, LDS.128, 8 a round; and with warpgroup 0 idle. Reports cycles per access per
// warp, and cycles per wgmma.
#include "common.cuh"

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

constexpr int REPS = 16;  // loop iterations timed (wglds.cu: 256; 16 keeps an emulated run short)
constexpr int UNROLL = 32; // instructions of the kind per chain per iteration

// kind 0: FFMA, 8 independent chains; 1: FMNMX, one dependent chain over 8 inputs (a softmax row max);
// 2: MUFU.EX2, 8 independent; 3: FMUL, 8 independent; 4: nothing (the warps sleep as long as kind 0 runs alone),
// warpgroup 0's wgmma rate alone. form 0: warpgroup 0 idle; 1: SS; 2: RS.
__global__ void k(u64* r, int kind, int form, float seed) {
  (void)seed;
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ volatile int stop, go;
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid / 128, 0);
  const unsigned base = smem_addr(smem);
  if (tid == 0) stop = 0;
  for (unsigned i = tid; i < (8192 + 16384) / 4; i += blockDim.x) ((unsigned*)smem)[i] = 0x3f803f80u;
  // The traffic buffer: word i holds the byte offset of word (i * 33 + 1) % 4096, a chase through every word.
  for (unsigned i = tid; i < 4096; i += blockDim.x) ((unsigned*)(smem + 24576))[i] = ((i * 33 + 1) % 4096) * 4;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (wg == 0) {
    if (form == 0) return;
    float d[64];
    for (int i = 0; i < 64; ++i) d[i] = 0.f;
    unsigned x[4] = {0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u};
    const unsigned a = base, b = base + 8192;
    u64 n = 0;
    WG_ASM("wgmma.fence.sync.aligned;");
    const u64 t0 = clk();
    // The warpgroup decides together whether to go on (wgmma is .aligned: all four warps issue it).
    for (;;) {
      if (tid == 0) go = !stop;
      asm volatile("bar.sync 2, 128;" ::: "memory");
      const int more = go;
      asm volatile("bar.sync 2, 128;" ::: "memory");
      if (!more) break;
      if (form == 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) wg_ss(d, desc(a + 32 * q), desc(b + 32 * q));
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) wg_rs(d, x, desc(b + 32 * q));
      }
      WG_ASM("wgmma.commit_group.sync.aligned;");
      WG_ASM("wgmma.wait_group.sync.aligned 1;");
      n += 4;
    }
    WG_ASM("wgmma.wait_group.sync.aligned 0;");
    const u64 t1 = clk();
    float s = 0.f;
    for (int i = 0; i < 64; ++i) s += d[i];
    if (tid == 0) { r[0] = t1 - t0; r[1] = n; r[2] = (u64)s; }
  } else {
    const unsigned buf = base + 24576, lane = tid % 32, w = (tid - 128) / 32;
    unsigned x = 0, p = (lane * 8 + w * 1024) & 16383;
    // Start once warpgroup 0's wgmmas are running.
    const u64 w0 = clk();
    while (form != 0 && clk() - w0 < 2000) {}
    const u64 t0 = clk();
    for (int it = 0; it < REPS; ++it) {
      if (kind == 0) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            unsigned a0, a1;
            asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(a0), "=r"(a1) : "r"(buf + ((p + 256 * i + 8 * u) & 16383)));
            x ^= a0 ^ a1;
          }
      } else if (kind == 1) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
#pragma unroll
          for (int i = 0; i < 8; ++i) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(p) : "r"(buf + (p & 16380)));
      } else if (kind == 2) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
#pragma unroll
          for (int i = 0; i < 8; ++i)
            asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(buf + ((lane * 16 + 512 * i + 16 * u) & 16383)), "r"(x + i) : "memory");
      } else {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            unsigned a0, a1, a2, a3;
            asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(buf + ((lane * 16 + 512 * i + 16 * u) & 16383)));
            x ^= a0 ^ a1 ^ a2 ^ a3;
          }
      }
    }
    const u64 t1 = clk();
    if (tid % 32 == 0) { r[8 + (tid - 128) / 32] = t1 - t0; r[16 + (tid - 128) / 32] = x ^ p; }
    // Warpgroup 1 done: warpgroup 0 stops.
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (tid == 128) stop = 1;
  }
}

int main() {
  u64* r;
  CK(cudaMalloc(&r, 32 * sizeof(u64)));
  const int bytes = 8192 + 16384 + 16384;
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  const char* kinds[4] = {"lds64_8", "lds32_chain", "sts128_8", "lds128_8"};
  const char* forms[3] = {"alone", "beside_ss", "beside_rs"};
  for (int kind = 0; kind < 4; ++kind)
    for (int form = 0; form < 3; ++form) {
      std::vector<double> per, gm;
      for (int rep = 0; rep < 5; ++rep) {
        u64 h[32];
        CK(cudaMemset(r, 0, 32 * sizeof(u64)));
        k<<<1, 256, bytes>>>(r, kind, form, 1.0f + rep);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h, r, sizeof(h), cudaMemcpyDeviceToHost));
        u64 worst = 0;
        for (int w = 0; w < 4; ++w) worst = std::max(worst, h[8 + w]);
        per.push_back((double)worst / (REPS * UNROLL * 8));
        if (form) gm.push_back((double)h[0] / std::max<u64>(h[1], 1));
      }
      printf("wglds16 kind=%s form=%s cycles_per_access=%.3f wgmma_cycles_each=%.1f\n", kinds[kind], forms[form],
             median(per), form ? median(gm) : 0.0);
    }
  return 0;
}
