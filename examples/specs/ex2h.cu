// PTX `ex2.approx.f16x2` on every binary16 value, a packed pair a thread: sm_100a issues two
// `MUFU.EX2.F16` for it, sm_103a one `MUFU.EX2.F16x2`. The lift row runs it on each, the lifted kernel held to
// the simulator byte for byte on all 65 536 inputs.
// (CUDA's `h2exp2` goes through binary32 instead.)
extern "C" __global__ void ex2h(unsigned* out, const unsigned* in) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(in[i]));
  out[i] = y;
}
