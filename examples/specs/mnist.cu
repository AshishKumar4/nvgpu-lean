// A two-layer perceptron on 16 x 16 digits, 256 -> 64 relu -> 10 without biases, trained by gradient descent: a step is
// five kernels of one CTA and 128 threads each, its first two the forward pass. Every product is the tensor core's, in
// TF32: tcgen05.mma on Blackwell and wgmma on Hopper, operands brought in by TMA, and mma.sync on Ampere.
//
//   forward1  h  = relu(x w1')
//   forward2  p  = softmax(h w2'), the batch's mean loss and its hits, dl = (p - one-hot) / batch
//   backward  dh = dl w2, where h > 0
//   update2   w2 -= rate * dl' h
//   update1   w1 -= rate * dh' x
//
// Matrices are row-major F32: x [images][256], w1 [64][256], h [128][64], w2 [16][64] and dl [128][32] (classes past 10
// zero), dh [128][64]. A product D = A B' runs over K: an operand whose stored rows run along K is K-major; one whose
// stored columns do (the transposes above) is MN-major, read without transposing it.
#include <cuda.h>

// The batch: how many images (16, 64 or 128), the first, and the learning rate.
struct Batch { int size, first; float rate; };

struct Operand {
  const CUtensorMap* map;
  const float* data;
  int stride, first;  // floats from one stored row to the next, and the first stored row
  bool along;         // stored rows run along K
};

__device__ unsigned smem(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

// Element (mn, k) of an operand in global memory.
__device__ __forceinline__ float element(const Operand& o, int mn, int k) {
  return o.along ? o.data[(o.first + mn) * o.stride + k] : o.data[(o.first + k) * o.stride + mn];
}

#define LIST8(f, i) f(i), f(i + 1), f(i + 2), f(i + 3), f(i + 4), f(i + 5), f(i + 6), f(i + 7)
#define LIST32(f, i) LIST8(f, i), LIST8(f, i + 8), LIST8(f, i + 16), LIST8(f, i + 24)

// The row of D a thread stores from its registers: of 64 rows, 16 to a warp, as tensor memory holds them.
__device__ int row_of(int m, int t) { return m == 128 ? t : t % 32 < 16 ? t / 32 * 16 + t % 32 : -1; }

#if __CUDA_ARCH__ >= 900
__device__ void wait(const void* bar) {
  asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W%=; }"
               :: "r"(smem(bar)) : "memory");
}

// An operand to shared memory by TMA, in boxes of 32 floats by `lines` stored rows.
__device__ void load(const Operand& o, unsigned char* to, int across, int lines, const void* bar) {
  for (int i = 0; i < (across + 31) / 32; ++i)
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem(to) + 128 * lines * i), "l"(o.map), "r"(32 * i), "r"(o.first), "r"(smem(bar)) : "memory");
}
__device__ unsigned boxes(int across, int lines) { return (across + 31) / 32 * 128 * lines; }
__device__ void expect(const void* bar, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem(bar)), "r"(bytes) : "memory");
}
__device__ void init(const void* bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem(bar)) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// The descriptor of 8 of K, from 8 `step` on, of a K-major operand in the 128-byte swizzle.
__device__ unsigned long long along(const unsigned char* at, int lines, int step) {
  return (smem(at) + step / 4 * 128 * lines + step % 4 * 32) >> 4 & 0x3FFF | 1ull << 16 | (1024ull >> 4) << 32 | 2ull << 61;
}
#endif

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)

// An operand's descriptor of 8 of K: K-major, or MN-major in the swizzle's form with 32-byte atomicity, 32 of MN from
// one box to the next and 4 of K 512 bytes apart.
__device__ unsigned long long desc(const Operand& o, const unsigned char* at, int lines, int step) {
  const unsigned long long across = (smem(at) + 1024 * step) >> 4 & 0x3FFF | (unsigned long long)(128 * lines >> 4) << 16 |
                                    (512ull >> 4) << 32 | 1ull << 61;
  return (o.along ? along(at, lines, step) : across) | 1ull << 46;
}

// D = A B' of `m` (64 or 128) by N over `k`, at most K; `store(row, column, values)` for each thread's row, 64 columns
// at a time. A is K-major, or MN-major with 64 rows; an operand takes whole boxes of 32 floats.
template <int N, int K, bool A_ALONG, class Store>
__device__ void product(const Operand& a, const Operand& b, int m, int rows, int k, Store store) {
  extern __shared__ __align__(1024) unsigned char dynamic[];  // A, then B
  unsigned char* const sa = dynamic;
  unsigned char* const sb = sa + (A_ALONG ? 128 * ((K + 31) / 32) * 128 : 64 * K * 4);
  __shared__ alignas(8) unsigned long long loaded, done;
  __shared__ unsigned columns;
  constexpr int COLUMNS = N < 32 ? 32 : N;
  const int t = threadIdx.x, warp = t / 32;
  const int a_lines = a.along ? m : k, b_lines = b.along ? N : k;
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem(&columns)), "n"(COLUMNS) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (t == 0) {
    init(&loaded);
    init(&done);
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const unsigned d = columns;
  if (t == 0) {
    const int a_across = a.along ? k : m, b_across = b.along ? k : N;
    expect(&loaded, boxes(a_across, a_lines) + boxes(b_across, b_lines));
    load(a, sa, a_across, a_lines, &loaded);
    load(b, sb, b_across, b_lines, &loaded);
    wait(&loaded);
    // F32 D, TF32 A and B, each MN-major or not, N / 8 and M / 16.
    const unsigned shape = 1u << 4 | 2u << 7 | 2u << 10 | (a.along ? 0u : 1u << 15) | (b.along ? 0u : 1u << 16) |
                           (N >> 3) << 17 | (m >> 4) << 24;
    for (int s = 0; s < k / 8; ++s)
      asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;\n"
                   "tcgen05.mma.cta_group::1.kind::tf32 [%0], %1, %2, %3, p; }"
                   :: "r"(d), "l"(desc(a, sa, a_lines, s)), "l"(desc(b, sb, b_lines, s)), "r"(shape), "r"(s) : "memory");
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(smem(&done)) : "memory");
  }
  wait(&done);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const int row = row_of(m, t);
  for (int c = 0; c < N; c += 64) {
    unsigned r[64];
    const unsigned at = d + c + ((unsigned)(32 * warp) << 16);
#define OUT(i) "=r"(r[i])
    if (N >= 64)
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                   "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, "
                   "%38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, "
                   "%60, %61, %62, %63}, [%64];" : LIST32(OUT, 0), LIST32(OUT, 32) : "r"(at));
    else
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                   : LIST8(OUT, 0), LIST8(OUT, 8) : "r"(at));
#undef OUT
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    if (row >= 0 && row < rows) store(row, c, (const float*)r);
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(d), "n"(COLUMNS) : "memory");
  }
}

#else

// D to shared memory, 64 rows of it at a time; then each thread its row, as on Blackwell.
template <int N, int K, bool A_ALONG, class Store>
__device__ void product(const Operand& a, const Operand& b, int m, int rows, int k, Store store) {
  extern __shared__ __align__(1024) unsigned char dynamic[];  // D; on Hopper A and B after it
  float* const sd = (float*)dynamic;
  const int t = threadIdx.x, w = t / 32, l = t % 32;
  constexpr int W = N < 64 ? N : 64;  // columns at a time
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  // K-major operands by TMA. wgmma reads no TF32 operand MN-major: the threads turn it, K-major without swizzling, 8
  // rows by 16 bytes to a core matrix and those along K 128 bytes apart.
  __shared__ alignas(8) unsigned long long loaded;
  unsigned char* const sa = dynamic + 64 * N * 4;
  unsigned char* const sb = sa + (A_ALONG ? 128 * ((K + 31) / 32) * 128 : 64 * K * 4);
  const bool tma = a.along || b.along;
  if (t == 0) init(&loaded);
  __syncthreads();
  if (t == 0 && tma) {
    expect(&loaded, (a.along ? boxes(k, m) : 0) + (b.along ? boxes(k, N) : 0));
    if (a.along) load(a, sa, k, m, &loaded);
    if (b.along) load(b, sb, k, N, &loaded);
  }
  const auto turn = [&](const Operand& o, unsigned char* to, int across) {
    if (!o.along)
      for (int e = t; e < across * k; e += 128) {
        const int mn = e / k, c = e % k;
        *(float*)(to + mn / 8 * 32 * k + c / 4 * 128 + mn % 8 * 16 + c % 4 * 4) = element(o, mn, c);
      }
  };
  turn(a, sa, 64);
  turn(b, sb, N);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (tma) wait(&loaded);
  const auto desc = [k](const Operand& o, const unsigned char* at, int lines, int from, int step) {
    return o.along ? along(at + 128 * from, lines, step)
                   : (unsigned long long)((smem(at) + 4 * k * from + 256 * step) >> 4 & 0x3FFF) | (128ull >> 4) << 16 |
                         (unsigned long long)(32 * k >> 4) << 32;
  };
#endif
  for (int half = 0; half < m; half += 64) {
    for (int c = 0; c < N; c += W) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
      float d[W / 2];
      for (float& v : d) v = 0;
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#define IO(i) "+f"(d[i])
      for (int s = 0; s < k / 8; ++s) {
        const unsigned long long da = desc(a, sa, m, half, s), db = desc(b, sb, N, c, s);
        if constexpr (W == 64)
          asm volatile("wgmma.mma_async.sync.aligned.m64n64k8.f32.tf32.tf32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, "
                       "%14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1;"
                       : LIST32(IO, 0) : "l"(da), "l"(db));
        else
          asm volatile("wgmma.mma_async.sync.aligned.m64n16k8.f32.tf32.tf32 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, 1, 1, 1;"
                       : LIST8(IO, 0) : "l"(da), "l"(db));
      }
#undef IO
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      for (int v = 0; v < W / 2; ++v)
        sd[(16 * w + l / 4 + 8 * (v / 2 % 2)) * N + c + 2 * (l % 4) + v % 2 + 8 * (v / 4)] = d[v];
#else
      // A warp to 16 rows, its operands straight from global memory.
      float d[W / 8][4] = {};
      for (int s = 0; s < k; s += 8) {
        const int i = half + 16 * w + l / 4, q = s + l % 4;
        const float a0 = element(a, i, q), a1 = element(a, i + 8, q), a2 = element(a, i, q + 4), a3 = element(a, i + 8, q + 4);
        for (int n = 0; n < W / 8; ++n) {
          const float b0 = element(b, c + 8 * n + l / 4, q), b1 = element(b, c + 8 * n + l / 4, q + 4);
          asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                       : "+f"(d[n][0]), "+f"(d[n][1]), "+f"(d[n][2]), "+f"(d[n][3])
                       : "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)), "r"(__float_as_uint(a2)), "r"(__float_as_uint(a3)),
                         "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
        }
      }
      for (int n = 0; n < W / 8; ++n)
        for (int v = 0; v < 4; ++v)
          sd[(16 * w + l / 4 + 8 * (v / 2)) * N + c + 8 * n + 2 * (l % 4) + v % 2] = d[n][v];
#endif
    }
    __syncthreads();
    const int row = row_of(64, t);
    if (row >= 0 && half + row < rows)
      for (int c = 0; c < N; c += 64) store(half + row, c, sd + row * N + c);
    __syncthreads();
  }
}

#endif

__device__ int rounded(int batch) { return batch <= 64 ? 64 : 128; }

extern "C" __global__ void __launch_bounds__(128) forward1(const __grid_constant__ CUtensorMap x_map, const __grid_constant__ CUtensorMap w1_map,
                                   const float* x, const float* w1, float* h, const Batch* now) {
  const Batch batch = *now;
  const Operand a{&x_map, x, 256, batch.first, true}, b{&w1_map, w1, 256, 0, true};
  product<64, 256, true>(a, b, rounded(batch.size), batch.size, 256, [&](int row, int, const float* d) {
    for (int c = 0; c < 64; c += 4)
      *(float4*)(h + row * 64 + c) = make_float4(fmaxf(d[c], 0), fmaxf(d[c + 1], 0), fmaxf(d[c + 2], 0), fmaxf(d[c + 3], 0));
  });
}

extern "C" __global__ void __launch_bounds__(128) forward2(const __grid_constant__ CUtensorMap h_map, const __grid_constant__ CUtensorMap w2_map,
                                   const float* h, const float* w2, const int* labels, float* p, float* dl, float* score,
                                   const Batch* now) {
  const Batch batch = *now;
  const Operand a{&h_map, h, 64, 0, true}, b{&w2_map, w2, 64, 0, true};
  float loss = 0, hit = 0;  // the thread's, of one row, or of two where D comes in halves
  product<16, 64, true>(a, b, rounded(batch.size), batch.size, 64, [&](int row, int, const float* d) {
    const int label = labels[batch.first + row];
    float top = d[0], sum = 0, e[10];
    for (int c = 1; c < 10; ++c) top = fmaxf(top, d[c]);
    for (int c = 0; c < 10; ++c) sum += e[c] = expf(d[c] - top);
    for (int c = 0; c < 10; ++c) {
      const float share = e[c] / sum;
      p[row * 16 + c] = share;
      dl[row * 32 + c] = (share - (c == label ? 1.0f : 0.0f)) / batch.size;
      if (c == label) {
        loss += logf(sum) + top - d[c];
        hit += d[c] == top;
      }
    }
  });
  // The warps' sums, then the batch's.
  __shared__ float part[4][2];
  for (int o = 16; o > 0; o >>= 1) {
    loss += __shfl_xor_sync(0xffffffffu, loss, o);
    hit += __shfl_xor_sync(0xffffffffu, hit, o);
  }
  const int t = threadIdx.x;
  if (t % 32 == 0) {
    part[t / 32][0] = loss;
    part[t / 32][1] = hit;
  }
  __syncthreads();
  if (t == 0) {
    score[0] = (part[0][0] + part[1][0] + part[2][0] + part[3][0]) / batch.size;
    score[1] = part[0][1] + part[1][1] + part[2][1] + part[3][1];
  }
}

extern "C" __global__ void __launch_bounds__(128) backward(const __grid_constant__ CUtensorMap dl_map, const __grid_constant__ CUtensorMap w2_map,
                                   const float* dl, const float* w2, const float* h, float* dh, const Batch* now) {
  const Batch batch = *now;
  const Operand a{&dl_map, dl, 32, 0, true}, b{&w2_map, w2, 64, 0, false};
  product<64, 16, true>(a, b, rounded(batch.size), batch.size, 16, [&](int row, int, const float* d) {
    for (int c = 0; c < 64; c += 4) {
      const float4 on = *(const float4*)(h + row * 64 + c);
      *(float4*)(dh + row * 64 + c) = make_float4(on.x > 0 ? d[c] : 0, on.y > 0 ? d[c + 1] : 0, on.z > 0 ? d[c + 2] : 0, on.w > 0 ? d[c + 3] : 0);
    }
  });
}

extern "C" __global__ void __launch_bounds__(128) update2(const __grid_constant__ CUtensorMap h_map, const __grid_constant__ CUtensorMap dl_map,
                                  const float* h, const float* dl, float* w2, const Batch* now) {
  const Batch batch = *now;
  const Operand a{&h_map, h, 64, 0, false}, b{&dl_map, dl, 32, 0, false};
  product<16, 128, false>(a, b, 64, 64, batch.size, [&](int row, int, const float* d) {
    for (int c = 0; c < 10; ++c) w2[c * 64 + row] -= batch.rate * d[c];
  });
}

extern "C" __global__ void __launch_bounds__(128) update1(const __grid_constant__ CUtensorMap dh_map, const __grid_constant__ CUtensorMap x_map,
                                  const float* dh, const float* x, float* w1, const Batch* now) {
  const Batch batch = *now;
  const Operand a{&dh_map, dh, 64, 0, false}, b{&x_map, x, 256, batch.first, false};
  product<256, 128, false>(a, b, 64, 64, batch.size, [&](int row, int c, const float* d) {
    for (int i = 0; i < 64; i += 4) {
      float4* w = (float4*)(w1 + row * 256 + c + i);
      const float4 v = *w;
      *w = make_float4(v.x - batch.rate * d[i], v.y - batch.rate * d[i + 1], v.z - batch.rate * d[i + 2], v.w - batch.rate * d[i + 3]);
    }
  });
}
