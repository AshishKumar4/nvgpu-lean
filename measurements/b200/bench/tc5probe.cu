// tcgen05.cp, tcgen05.shift and block-scaled tcgen05.mma on a B200 (sm_100a): one instruction per run,
// on a shared-memory image and a tensor-memory image the host chooses, the tensor memory read back after.
//
//   tc5probe TEST ISSUER DESC_A A_OFF DESC_B B_OFF IDESC TLANE TCOL SFA_COL SFB_COL ENABLE_D SEED OUT.bin
//
// TEST: 0 cp.128x256b, 1 cp.4x256b, 2 cp.128x128b, 3 cp.64x128b.warpx2::02_13, 4 cp.64x128b.warpx2::01_23,
// 5 cp.32x128b.warpx4, 6 cp.128x256b.b8x16.b6x16_p32, 7 cp.128x256b.b8x16.b4x16_p64,
// 8 cp.128x128b.b8x16.b6x16_p32, 9 cp.32x128b.warpx4.b8x16.b4x16_p64, 10 shift.down,
// 20 mma.kind::f8f6f4, 21 mma.kind::mxf8f6f4.block_scale.scale_vec::1X, 22 kind::mxf4.block_scale.scale_vec::2X,
// 23 kind::mxf4nvf4.block_scale.scale_vec::2X, 24 kind::mxf4nvf4.block_scale.scale_vec::4X,
// 25 kind::mxf8f6f4.block_scale.scale_vec::1X with A in tensor memory at column SFA_COL + 16.
// DESC_A/DESC_B: shared-memory descriptors without their start address, which is the buffer's plus A_OFF/B_OFF.
// TLANE/TCOL: the destination's lane and column (cp, shift, the MMA's D). ISSUER: the thread that issues.
// SEED picks the images (xorshift64*, below): shared memory random bytes, tensor memory random words.
// OUT.bin: the shared image (32 KB), the tensor image before and after (128 lanes x COLS words, lane-major);
// stdout: the words changed, and the shared buffer's and the allocation's addresses.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime.h>

constexpr int SMEM = 32768;
constexpr int COLS = 512;

struct Args {
  uint32_t test, issuer;
  uint64_t descA; uint32_t aOff;
  uint64_t descB; uint32_t bOff;
  uint32_t idesc, tlane, tcol, sfaCol, sfbCol, enableD;
  const uint32_t* smemImg; const uint32_t* tmemImg; uint32_t* out;
  uint32_t* meta;
};

__device__ __forceinline__ void tmem_ld32(uint32_t taddr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                 "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                 "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
               : "r"(taddr));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_st32(uint32_t taddr, const uint32_t* r) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
               "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};"
               :: "r"(taddr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
                 "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]),
                 "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]),
                 "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31]));
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__global__ void __launch_bounds__(128) probe(Args a) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint32_t tbase;
  __shared__ __align__(8) uint64_t bar;
  const int t = threadIdx.x, w = t / 32, l = t % 32;
  uint32_t* s32 = reinterpret_cast<uint32_t*>(smem);
  for (int i = t; i < SMEM / 4; i += 128) s32[i] = a.smemImg[i];
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t mbar = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  const uint32_t tb = static_cast<uint32_t>(__cvta_generic_to_shared(&tbase));
  if (t == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mbar));
  if (w == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(tb), "r"(COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const uint32_t base = tbase;
  if (t == 0) { a.meta[0] = sbase; a.meta[1] = base; }
  uint32_t r[32];
  // Each warp writes its own 32 lanes of the image.
  for (int c = 0; c < COLS; c += 32) {
    for (int j = 0; j < 32; j++) r[j] = a.tmemImg[(32 * w + l) * COLS + c + j];
    tmem_st32(base + ((32 * w) << 16) + c, r);
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (t == static_cast<int>(a.issuer)) {
    const uint64_t da = a.descA | (((sbase + a.aOff) & 0x3FFFF) >> 4);
    const uint64_t db = a.descB | (((sbase + a.bOff) & 0x3FFFF) >> 4);
    const uint32_t d = base + (a.tlane << 16) + a.tcol;
    const uint32_t sfa = base + a.sfaCol, sfb = base + a.sfbCol, at = base + a.sfaCol + 16;
    const uint32_t en = a.enableD;
    switch (a.test) {
      case 0: asm volatile("tcgen05.cp.cta_group::1.128x256b [%0], %1;" :: "r"(d), "l"(da)); break;
      case 1: asm volatile("tcgen05.cp.cta_group::1.4x256b [%0], %1;" :: "r"(d), "l"(da)); break;
      case 2: asm volatile("tcgen05.cp.cta_group::1.128x128b [%0], %1;" :: "r"(d), "l"(da)); break;
      case 3: asm volatile("tcgen05.cp.cta_group::1.64x128b.warpx2::02_13 [%0], %1;" :: "r"(d), "l"(da)); break;
      case 4: asm volatile("tcgen05.cp.cta_group::1.64x128b.warpx2::01_23 [%0], %1;" :: "r"(d), "l"(da)); break;
      case 5: asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(d), "l"(da)); break;
      case 6: asm volatile("tcgen05.cp.cta_group::1.128x256b.b8x16.b6x16_p32 [%0], %1;" :: "r"(d), "l"(da)); break;
      case 7: asm volatile("tcgen05.cp.cta_group::1.128x256b.b8x16.b4x16_p64 [%0], %1;" :: "r"(d), "l"(da)); break;
      case 8: asm volatile("tcgen05.cp.cta_group::1.128x128b.b8x16.b6x16_p32 [%0], %1;" :: "r"(d), "l"(da)); break;
      case 9: asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4.b8x16.b4x16_p64 [%0], %1;" :: "r"(d), "l"(da)); break;
      case 10: asm volatile("tcgen05.shift.cta_group::1.down [%0];" :: "r"(d)); break;
      case 20:
        asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n}"
                     :: "r"(d), "l"(da), "l"(db), "r"(a.idesc), "r"(en)); break;
      case 21:
        asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%4], [%5], p;\n}"
                     :: "r"(d), "l"(da), "l"(db), "r"(a.idesc), "r"(sfa), "r"(sfb), "r"(en)); break;
      case 22:
        asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X [%0], %1, %2, %3, [%4], [%5], p;\n}"
                     :: "r"(d), "l"(da), "l"(db), "r"(a.idesc), "r"(sfa), "r"(sfb), "r"(en)); break;
      case 23:
        asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::2X [%0], %1, %2, %3, [%4], [%5], p;\n}"
                     :: "r"(d), "l"(da), "l"(db), "r"(a.idesc), "r"(sfa), "r"(sfb), "r"(en)); break;
      case 24:
        asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%4], [%5], p;\n}"
                     :: "r"(d), "l"(da), "l"(db), "r"(a.idesc), "r"(sfa), "r"(sfb), "r"(en)); break;
      case 25:
        asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], [%1], %2, %3, [%4], [%5], p;\n}"
                     :: "r"(d), "r"(at), "l"(db), "r"(a.idesc), "r"(sfa), "r"(sfb), "r"(en)); break;
    }
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(mbar));
    asm volatile("{\n.reg .pred q;\ntc5_wait:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n@!q bra tc5_wait;\n}"
                 :: "r"(mbar) : "memory");
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  for (int c = 0; c < COLS; c += 32) {
    tmem_ld32(base + ((32 * w) << 16) + c, r);
    for (int j = 0; j < 32; j++) a.out[(32 * w + l) * COLS + c + j] = r[j];
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (w == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(base), "r"(COLS));
}

static uint64_t rng;
static uint32_t next32() {
  rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
  return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
}

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

int main(int argc, char** argv) {
  if (argc != 15) { fprintf(stderr, "usage: see the header\n"); return 2; }
  Args a{};
  a.test = strtoul(argv[1], 0, 0); a.issuer = strtoul(argv[2], 0, 0);
  a.descA = strtoull(argv[3], 0, 0); a.aOff = strtoul(argv[4], 0, 0);
  a.descB = strtoull(argv[5], 0, 0); a.bOff = strtoul(argv[6], 0, 0);
  a.idesc = strtoul(argv[7], 0, 0); a.tlane = strtoul(argv[8], 0, 0); a.tcol = strtoul(argv[9], 0, 0);
  a.sfaCol = strtoul(argv[10], 0, 0); a.sfbCol = strtoul(argv[11], 0, 0); a.enableD = strtoul(argv[12], 0, 0);
  rng = strtoull(argv[13], 0, 0) * 0x9E3779B97F4A7C15ULL + 1;
  static uint32_t simg[SMEM / 4], timg[128 * COLS], tout[128 * COLS];
  for (auto& x : simg) x = next32();
  for (auto& x : timg) x = next32();
  // A seed's images are random bits; for the MMA tests the host narrows parts of them so that products stay
  // finite: TC5_FP8 makes every shared byte, and A's tensor bytes (test 25), a finite E4M3 with exponent field
  // 4..11; TC5_C makes words 0..63 of each lane finite f32 with |x| in [2^-6, 2^4); TC5_SF=LO:HI draws every
  // byte of columns SFA_COL..SFB_COL+7 in [LO, HI], the first 32 lanes' copied into the other three quarters
  // as the ISA asks of scale factors (§9.7.18.10.7) unless TC5_SF_NODUP is set.
  auto fp8 = [] { uint32_t y = 0;
    for (int k = 0; k < 4; k++) { uint32_t b = next32(); y |= ((b & 0x87) | ((4 + b % 8) << 3)) << (8 * k); }
    return y; };
  if (getenv("TC5_FP8")) {
    for (auto& x : simg) x = fp8();
    if (a.test == 25) for (int ln = 0; ln < 128; ln++) for (uint32_t c = a.sfaCol + 16; c < a.sfaCol + 24; c++)
      timg[ln * COLS + c] = fp8();
  }
  if (getenv("TC5_C")) for (int ln = 0; ln < 128; ln++) for (int c = 0; c < 64; c++) {
    uint32_t b = next32();
    timg[ln * COLS + c] = (b & 0x807FFFFF) | ((121 + b % 10) << 23);
  }
  if (const char* s = getenv("TC5_SF")) {
    int lo = 0, hi = 0;
    if (sscanf(s, "%d:%d", &lo, &hi) != 2 || hi < lo) { fprintf(stderr, "TC5_SF=LO:HI\n"); return 2; }
    for (int ln = 0; ln < 128; ln++) for (uint32_t c = a.sfaCol; c < a.sfbCol + 8 && c < COLS; c++) {
      uint32_t y = 0;
      for (int k = 0; k < 4; k++) y |= static_cast<uint32_t>(lo + next32() % (hi - lo + 1)) << (8 * k);
      timg[ln * COLS + c] = y;
    }
    if (!getenv("TC5_SF_NODUP"))
      for (int ln = 32; ln < 128; ln++) for (uint32_t c = a.sfaCol; c < a.sfbCol + 8 && c < COLS; c++)
        timg[ln * COLS + c] = timg[(ln % 32) * COLS + c];
  }
  uint32_t *ds, *dt, *dout, *dmeta;
  CK(cudaMalloc(&ds, sizeof simg)); CK(cudaMalloc(&dt, sizeof timg)); CK(cudaMalloc(&dout, sizeof tout));
  CK(cudaMalloc(&dmeta, 8));
  CK(cudaMemcpy(ds, simg, sizeof simg, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dt, timg, sizeof timg, cudaMemcpyHostToDevice));
  a.smemImg = ds; a.tmemImg = dt; a.out = dout; a.meta = dmeta;
  CK(cudaFuncSetAttribute(probe, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  probe<<<1, 128, SMEM>>>(a);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(tout, dout, sizeof tout, cudaMemcpyDeviceToHost));
  uint32_t meta[2];
  CK(cudaMemcpy(meta, dmeta, 8, cudaMemcpyDeviceToHost));
  FILE* o = fopen(argv[14], "wb");
  if (!o) { perror(argv[14]); return 1; }
  fwrite(simg, 1, sizeof simg, o); fwrite(timg, 1, sizeof timg, o); fwrite(tout, 1, sizeof tout, o);
  fclose(o);
  int changed = 0;
  for (int i = 0; i < 128 * COLS; i++) changed += tout[i] != timg[i];
  printf("test %u: %d tensor words changed, shared at %#x, tensor memory at %#x\n", a.test, changed, meta[0], meta[1]);
  return 0;
}
