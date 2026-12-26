// Whether an mbarrier's init must be published to the async proxy before bulk copies complete on it (Rime's TF32
// attention backward hung on an H100 until fence.mbarrier_init followed the init). Thread 0 initialises the
// barrier for one arrival; then, by variant, nothing (none), thread 0 fence.proxy.async.shared::cta (proxy0, the
// CUDA Programming Guide's TMA example), every thread fence.proxy.async.shared::cta (proxyall, Rime's), or thread 0
// fence.mbarrier_init.release.cluster (initfence); __syncthreads; thread 0 expect_tx 16384 bytes and four 4096-byte
// bulk copies completing on it; every thread waits on the phase with a budget of 2^26 cycles. Each line: the variant,
// the CTAs, the CTAs over 20 launches whose wait ran out, and those whose data came back wrong.
#include "common.cuh"

__global__ void mbinit(const float* src, int variant, int* out) {
  __shared__ __align__(128) float buf[4096];
  __shared__ __align__(8) unsigned long long bar;
  const unsigned b = smem_addr(&bar);
  if (threadIdx.x == 0) {
    mbar_init(b, 1);
    if (variant == 1) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (variant == 3) asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (variant == 2) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    mbar_expect_tx(b, 16384);
    for (int i = 0; i < 4; ++i) bulk_g2s(smem_addr(buf + i * 1024), src + i * 1024, 4096, b);
  }
  const u64 t0 = clk();
  unsigned done = 0;
  while (!done && clk() - t0 < (1ull << 26))
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(b) : "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    int wrong = 0;
    if (done)
      for (int i = 0; i < 4096; ++i) wrong |= buf[i] != (float)i;
    out[blockIdx.x] = !done ? 1 : wrong ? 2 : 0;
  }
}

int main() {
  float* src; int* out;
  CK(cudaMalloc(&src, 4096 * sizeof(float)));
  std::vector<float> h(4096);
  for (int i = 0; i < 4096; ++i) h[i] = (float)i;
  CK(cudaMemcpy(src, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
  int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  CK(cudaMalloc(&out, 4 * sms * sizeof(int)));
  const char* names[] = {"none", "proxy0", "proxyall", "initfence"};
  for (int v = 0; v < 4; ++v)
    for (int ctas : {1, sms, 4 * sms}) {
      int stuck = 0, wrong = 0;
      for (int rep = 0; rep < 20; ++rep) {
        CK(cudaMemset(out, 0, 4 * sms * sizeof(int)));
        mbinit<<<ctas, 128>>>(src, v, out);
        CK(cudaDeviceSynchronize());
        std::vector<int> r(ctas);
        CK(cudaMemcpy(r.data(), out, ctas * sizeof(int), cudaMemcpyDeviceToHost));
        for (int x : r) { stuck += x == 1; wrong += x == 2; }
      }
      printf("mbinit variant=%s ctas=%d stuck=%d wrong=%d\n", names[v], ctas, stuck, wrong);
      fflush(stdout);
    }
  return 0;
}
