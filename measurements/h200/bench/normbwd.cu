// A row normalization's backward pass as a persistent kernel: two CTAs an SM of 256 threads loop over rows of D bf16
// values, each row read from two tensors (x, dy: 16-byte loads, 16 values a thread), reduced over the row (warp
// shuffles, then the CTA's eight partials through shared memory and a barrier), and written to a third (dx); the
// weight row held in registers. Every tensor lies past the L2 (the L2 flushed first), so the loop
// overlaps DRAM reads and writes with arithmetic and barriers as `rms_norm_backward` does (`normbwd2` closer still).
// Each line: the kernel (1 `normbwd`, 2 `normbwd2`), rows, D, its cycles (the longest CTA's, clock64 on its own SM),
// its nanoseconds (the global timer, the earliest CTA start to the latest end) and its x, dy and dx bytes a
// nanosecond; the median of 5 runs, each after an L2 flush.
#include "common.cuh"
#include <cuda_bf16.h>

constexpr int D = 4096, THREADS = 256, PER = D / THREADS;

__global__ void normbwd(const uint4* x, const uint4* dy, const uint4* g, uint4* dx, int rows, u64* times) {
  __shared__ float part[2][THREADS / 32];
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const u64 t0 = clk(), g0 = gtime();
  uint4 gw[2] = {g[tid * 2], g[tid * 2 + 1]};
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const size_t base = (size_t)row * (D / 8) + tid * 2;
    uint4 xv[2] = {x[base], x[base + 1]}, dv[2] = {dy[base], dy[base + 1]};
    float sxd = 0.f, sxx = 0.f;
    float xf[PER], df[PER], gf[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const __nv_bfloat16* xs = (const __nv_bfloat16*)&xv[k / 8];
      const __nv_bfloat16* ds = (const __nv_bfloat16*)&dv[k / 8];
      const __nv_bfloat16* gs = (const __nv_bfloat16*)&gw[k / 8];
      xf[k] = __bfloat162float(xs[k % 8]); df[k] = __bfloat162float(ds[k % 8]); gf[k] = __bfloat162float(gs[k % 8]);
      sxd += xf[k] * df[k] * gf[k];
      sxx += xf[k] * xf[k];
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
      sxd += __shfl_xor_sync(0xffffffffu, sxd, o);
      sxx += __shfl_xor_sync(0xffffffffu, sxx, o);
    }
    if (lane == 0) { part[0][warp] = sxd; part[1][warp] = sxx; }
    __syncthreads();
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int w = 0; w < THREADS / 32; ++w) { a += part[0][w]; b += part[1][w]; }
    __syncthreads();
    const float rstd = rsqrtf(b / D + 1e-6f), c = a / D * rstd * rstd;
    uint4 out[2];
#pragma unroll
    for (int k = 0; k < PER; ++k)
      ((__nv_bfloat16*)&out[k / 8])[k % 8] = __float2bfloat16((gf[k] * df[k] - xf[k] * c) * rstd);
    dx[base] = out[0]; dx[base + 1] = out[1];
  }
  const u64 t1 = clk(), g1 = gtime();
  if (tid == 0) {
    times[4 * blockIdx.x] = t0; times[4 * blockIdx.x + 1] = t1;
    times[4 * blockIdx.x + 2] = g0; times[4 * blockIdx.x + 3] = g1;
  }
}

// The same rows as `rms_norm_backward` takes them: the row's statistic precomputed (one reduction, of
// dy * w * x * inverse), x and dy read again after the reduction (from the L1 where they stayed), and the weight's
// cotangent dy * x * inverse summed a column over the CTA's rows in registers, written once at its end.
__global__ void normbwd2(const uint4* x, const uint4* dy, const uint4* g, const float* ms, uint4* dx, float* dw, int rows,
                         u64* times) {
  __shared__ float part[THREADS / 32];
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const u64 t0 = clk(), g0 = gtime();
  float gf[PER], acc[PER];
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    uint4 gv = g[tid * 2 + k / 8];
    gf[k] = __bfloat162float(((const __nv_bfloat16*)&gv)[k % 8]);
    acc[k] = 0.f;
  }
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const size_t base = (size_t)row * (D / 8) + tid * 2;
    const float inv = rsqrtf(ms[row] + 1e-6f);
    uint4 xv[2] = {x[base], x[base + 1]}, dv[2] = {dy[base], dy[base + 1]};
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      float xf = __bfloat162float(((const __nv_bfloat16*)&xv[k / 8])[k % 8]);
      float df = __bfloat162float(((const __nv_bfloat16*)&dv[k / 8])[k % 8]);
      s += (df * gf[k]) * (xf * inv);
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) part[warp] = s;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < THREADS / 32; ++w) total += part[w];
    __syncthreads();
    const float c = total / D * inv * inv;
    asm volatile("" ::: "memory");
    uint4 xr[2] = {x[base], x[base + 1]}, dr[2] = {dy[base], dy[base + 1]};
    uint4 out[2];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      float xf = __bfloat162float(((const __nv_bfloat16*)&xr[k / 8])[k % 8]);
      float df = __bfloat162float(((const __nv_bfloat16*)&dr[k / 8])[k % 8]);
      float nx = xf * inv, m = df * gf[k];
      acc[k] += df * nx;
      ((__nv_bfloat16*)&out[k / 8])[k % 8] = __float2bfloat16(m * inv - xf * c);
    }
    dx[base] = out[0]; dx[base + 1] = out[1];
  }
#pragma unroll
  for (int k = 0; k < PER; ++k) dw[(size_t)blockIdx.x * D + tid * PER + k] = acc[k];
  const u64 t1 = clk(), g1 = gtime();
  if (tid == 0) {
    times[4 * blockIdx.x] = t0; times[4 * blockIdx.x + 1] = t1;
    times[4 * blockIdx.x + 2] = g0; times[4 * blockIdx.x + 3] = g1;
  }
}

int main() {
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  const int grid = 2 * prop.multiProcessorCount;
  Flusher flush;
  for (int kind = 1; kind <= 2; ++kind)
  for (int rows : {8192, 32768}) {
    const size_t bytes = (size_t)rows * D * 2;
    uint4 *x, *dy, *dx, *g; u64* times;
    CK(cudaMalloc(&x, bytes)); CK(cudaMalloc(&dy, bytes)); CK(cudaMalloc(&dx, bytes)); CK(cudaMalloc(&g, D * 2));
    CK(cudaMemset(x, 0x3c, bytes)); CK(cudaMemset(dy, 0x3c, bytes)); CK(cudaMemset(g, 0x3c, D * 2));
    CK(cudaMalloc(&times, sizeof(u64) * 4 * grid));
    float *ms, *dw;
    CK(cudaMalloc(&ms, rows * sizeof(float))); CK(cudaMemset(ms, 0x3f, rows * sizeof(float)));
    CK(cudaMalloc(&dw, (size_t)grid * D * sizeof(float)));
    std::vector<double> cyc, ns;
    for (int rep = 0; rep < 5; ++rep) {
      flush();
      if (kind == 1) normbwd<<<grid, THREADS>>>(x, dy, g, dx, rows, times);
      else normbwd2<<<grid, THREADS>>>(x, dy, g, ms, dx, dw, rows, times);
      CK(cudaDeviceSynchronize());
      std::vector<u64> h(4 * grid);
      CK(cudaMemcpy(h.data(), times, sizeof(u64) * 4 * grid, cudaMemcpyDeviceToHost));
      u64 c = 0, gs = ~0ull, ge = 0;
      for (int b = 0; b < grid; ++b) {
        c = std::max(c, h[4 * b + 1] - h[4 * b]);
        gs = std::min(gs, h[4 * b + 2]); ge = std::max(ge, h[4 * b + 3]);
      }
      cyc.push_back((double)c);
      ns.push_back((double)(ge - gs));
    }
    std::sort(cyc.begin(), cyc.end()); std::sort(ns.begin(), ns.end());
    printf("normbwd kind=%d rows=%d d=%d cycles=%.0f ns=%.0f bytes_per_ns=%.1f\n", kind, rows, D, cyc[2], ns[2], 3.0 * bytes / ns[2]);
    CK(cudaFree(x)); CK(cudaFree(dy)); CK(cudaFree(dx)); CK(cudaFree(g)); CK(cudaFree(times));
    CK(cudaFree(ms)); CK(cudaFree(dw));
  }
  return 0;
}
