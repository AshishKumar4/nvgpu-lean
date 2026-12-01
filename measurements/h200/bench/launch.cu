// Kernel boundaries in a CUDA graph: a chain of short kernels (132 CTAs, each spinning `work` ns),
// launched plainly or with programmatic dependent launch (griddepcontrol.wait at the top,
// launch_dependents after the work). Each kernel stamps its first CTA start and last CTA end with
// %globaltimer, giving the boundary gap (successor start - predecessor end) and the graph replay
// time per kernel. An empty graph's replay time is the fixed cost.
#include "common.cuh"

constexpr int CHAIN = 16;

__global__ void step(u64* stamps, int idx, unsigned work, int pdl) {
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  const u64 t0 = gtime();
  if (threadIdx.x == 0) atomicMin(&stamps[2 * idx], t0);
  while (gtime() - t0 < work) {}
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) atomicMax(&stamps[2 * idx + 1], gtime());
}

int main() {
  u64* stamps; CK(cudaMalloc(&stamps, 2 * CHAIN * sizeof(u64)));
  cudaStream_t st; CK(cudaStreamCreate(&st));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaGraphCreate(&g, 0)); CK(cudaGraphInstantiate(&ge, g, 0));
    std::vector<double> t;
    for (int rep = 0; rep < 50; ++rep) {
      CK(cudaEventRecord(e0, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(e1, st));
      CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); t.push_back(ms * 1e3);
    }
    printf("launch empty_graph_us=%.2f\n", median(t));
  }
  for (int pdl = 0; pdl < 2; ++pdl)
    for (unsigned work : {0u, 2000u, 10000u}) {
      cudaGraph_t g; cudaGraphExec_t ge;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      for (int i = 0; i < CHAIN; ++i) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = 132; cfg.blockDim = 128; cfg.stream = st;
        cudaLaunchAttribute attr;
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = pdl;
        cfg.attrs = &attr; cfg.numAttrs = 1;
        CK(cudaLaunchKernelEx(&cfg, step, stamps, i, work, pdl));
      }
      CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
      std::vector<double> total, gap;
      for (int rep = 0; rep < 30; ++rep) {
        std::vector<u64> init(2 * CHAIN);
        for (int i = 0; i < CHAIN; ++i) { init[2 * i] = ~0ull; init[2 * i + 1] = 0; }
        CK(cudaMemcpy(stamps, init.data(), init.size() * sizeof(u64), cudaMemcpyHostToDevice));
        CK(cudaEventRecord(e0, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        total.push_back(ms * 1e3 / CHAIN);
        std::vector<u64> h(2 * CHAIN);
        CK(cudaMemcpy(h.data(), stamps, h.size() * sizeof(u64), cudaMemcpyDeviceToHost));
        for (int i = 1; i < CHAIN; ++i) gap.push_back(((double)h[2 * i] - (double)h[2 * i - 1]) / 1e3);
      }
      printf("launch pdl=%d work_ns=%u per_kernel_us=%.3f gap_us_p50=%.3f gap_us_p10=%.3f\n", pdl, work,
             median(total), median(gap), [&] { auto v = gap; std::sort(v.begin(), v.end()); return v[v.size() / 10]; }());
    }
  return 0;
}
