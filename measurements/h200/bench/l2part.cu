// Which L2 partition each SM is near. One CTA an SM (its shared memory allows no second), thread 0
// working. After a flush, the SM whose %smid is 0 reads every line of a buffer once, so each line is
// in its home slice and, where the part copies a far line into its reader's partition, there too.
// It then times one ld.global.cg of every line (its view: near or far), and every SM times one of
// each of the LINES lines kept for its own %smid; each load is timed alone, as in l2hist.cu.
//
// A view's far loads are those GAP past its own nearest (an SM's distance from the L2 shifts all its loads,
// a far partition only some). With copies, SM 0's view is all near, an SM of its partition finds its lines
// near (SM 0's copies), and an SM of the other partition finds about half far (those homed in SM 0's).
// Without copies, every view is about half far, and an SM of SM 0's partition finds far the lines SM 0
// finds far, one of the other partition the rest.
//
// Prints SM 0's view, the counts of SMs of SM 0's partition and of the other (line 2: on two partitions,
// the SMs' split between them; "one partition seen" when no view has far loads), then each SM's nearest
// load, its far loads and their agreement with SM 0's view of the same lines.
// Build: nvcc -O3 -arch=sm_90a l2part.cu (sm_80: add -DNO_SM90).
#include "common.cuh"

constexpr int LINES = 128;    // lines an SM probes

// %nsmid: one more than the largest %smid (ids may skip some), the ids the buffer keeps lines for.
__global__ void nsmid_k(unsigned* n) { asm volatile("mov.u32 %0, %%nsmid;" : "=r"(*n)); }

// `lines` an SM and `maxsm` ids: the host's LINES and %nsmid (parameters, so a smaller run is the same kernel).
extern "C" __global__ void l2part_probe(const unsigned* buf, unsigned* lat0, unsigned* lat, unsigned* ids,
                                        unsigned* flag, int lines, int maxsm) {
  extern __shared__ unsigned char hold[];   // sized by the host to one CTA an SM
  __shared__ volatile unsigned sink[32];
  if (threadIdx.x) return;
  const unsigned me = smid();
  ids[blockIdx.x] = me;
  unsigned p = 0;   // the buffer is zero: each address waits for the previous load's value
  if (me == 0) {
    for (int i = 0; i < maxsm * lines; ++i) {
      unsigned v;
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(buf + 32 * i) : "memory");
      p += v;
    }
    for (int i = 0; i < maxsm * lines; ++i) {
      unsigned v;
      const u64 t0 = clk();
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(buf + 32 * i + p) : "memory");
      sink[i % 32] = v;  // a shared store of the result: in-order issue holds the clock read behind it
      const u64 t1 = clk();
      lat0[i] = (unsigned)(t1 - t0);
      p = v;
    }
    __threadfence();
    atomicExch(flag, 1u);
  } else {
    // Few polls, plain loads: SM 0's view is timed meanwhile, and a stream of atomics at the flag's slice slowed
    // every load it timed (a Colab L4: SM 0 found 7419 of 7424 lines 33 cycles slower than the others did).
    while (__ldcg(flag) == 0u) __nanosleep(20000);
  }
  if ((int)me >= maxsm) return;
  for (int j = 0; j < lines; ++j) {
    // An SM's lines strided over the buffer (`maxsm` lines apart), not side by side, where a line hash can home
    // a run of neighbours in one partition (the engine's homes 40 in a row).
    const int i = j * maxsm + me;
    unsigned v;
    const u64 t0 = clk();
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(buf + 32 * i + p) : "memory");
    sink[j % 32] = v;
    const u64 t1 = clk();
    lat[i] = (unsigned)(t1 - t0);
    p = v;
  }
}

int main() {
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  const int nsm = prop.multiProcessorCount;
  // More than half an SM's shared memory: no SM holds two CTAs, so the grid's CTAs are one an SM. The
  // block's largest less 1 KB, which holds the static `sink`.
  const int dyn = (int)prop.sharedMemPerBlockOptin - 1024;
  CK(cudaFuncSetAttribute(l2part_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
  unsigned *buf, *lat0, *lat, *ids, *flag;
  char* flush;
  CK(cudaMalloc(&flag, 4));
  nsmid_k<<<1, 1>>>(flag);
  unsigned nsmid = 0;
  CK(cudaMemcpy(&nsmid, flag, 4, cudaMemcpyDeviceToHost));
  const unsigned maxsm = nsmid;
  const size_t bytes = (size_t)maxsm * LINES * 128, flushBytes = 2 * (size_t)prop.l2CacheSize;
  CK(cudaMalloc(&buf, bytes)); CK(cudaMalloc(&lat0, maxsm * LINES * 4)); CK(cudaMalloc(&lat, maxsm * LINES * 4));
  CK(cudaMalloc(&ids, nsm * 4)); CK(cudaMalloc(&flush, flushBytes));
  CK(cudaMemset(buf, 0, bytes)); CK(cudaMemset(lat, 0, maxsm * LINES * 4)); CK(cudaMemset(flag, 0, 4));
  CK(cudaMemset(flush, 1, flushBytes));   // the buffer's lines out of the L2
  CK(cudaDeviceSynchronize());
  l2part_probe<<<nsm, 32, dyn>>>(buf, lat0, lat, ids, flag, LINES, (int)maxsm);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<unsigned> h0(maxsm * LINES), h(maxsm * LINES), id(nsm);
  CK(cudaMemcpy(h0.data(), lat0, h0.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h.data(), lat, h.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(id.data(), ids, nsm * 4, cudaMemcpyDeviceToHost));
  std::vector<unsigned> sms = id;
  std::sort(sms.begin(), sms.end());
  const bool distinct = std::adjacent_find(sms.begin(), sms.end()) == sms.end();
  // Each view against its own nearest loads: an SM's distance from the L2 shifts all its loads (a Colab L4,
  // one partition: SMs' medians 297 to 330 cycles apart), a far partition only the lines homed there (an
  // A100's: 212 against 378, l2hist.txt). A load is far when it is GAP past the view's 10th percentile.
  constexpr unsigned GAP = 60;
  auto base = [](const unsigned* v, int n) {
    std::vector<unsigned> s(v, v + n);
    std::sort(s.begin(), s.end());
    return s[n / 10];
  };
  std::vector<unsigned> ref;   // SM 0's view of the probed SMs' lines
  // SM k's j-th line is the buffer's line j * maxsm + k (the kernel's stride).
  auto at = [&](const std::vector<unsigned>& v, unsigned k, int j) { return v[j * maxsm + k]; };
  for (unsigned k : sms) if (k < maxsm) for (int j = 0; j < LINES; ++j) ref.push_back(at(h0, k, j));
  const unsigned base0 = base(ref.data(), (int)ref.size());
  int far0 = 0;
  for (unsigned v : ref) far0 += v > base0 + GAP;
  // Copies when SM 0 finds almost nothing far (under an eighth of the lines).
  const bool copies = 8 * far0 < (int)ref.size();
  int same = 0, other = 0, unknown = 0, slowSms = 0;
  std::vector<int> slows, agrees;
  std::vector<unsigned> bases;
  std::vector<const char*> parts;
  for (unsigned k : sms) {
    int slow = 0, agree = 0;
    unsigned b = 0;
    const char* part = "?";
    if (k < maxsm) {
      std::vector<unsigned> own;
      for (int j = 0; j < LINES; ++j) own.push_back(at(h, k, j));
      b = base(own.data(), LINES);
      for (int j = 0; j < LINES; ++j) {
        const bool f = at(h, k, j) > b + GAP, f0 = at(h0, k, j) > base0 + GAP;
        slow += f; agree += f == f0;
      }
      slowSms += 4 * slow >= LINES;
      // With copies: SM 0's partition finds under a quarter far. Without: SM 0's partition agrees with
      // its view on three quarters or more, the other on a quarter or less.
      part = copies ? (4 * slow < LINES ? "same" : "other")
                    : (4 * agree >= 3 * LINES ? "same" : 4 * agree <= LINES ? "other" : "?");
    }
    if (part[0] == 's') ++same; else if (part[0] == 'o') ++other; else ++unknown;
    slows.push_back(slow); agrees.push_back(agree); bases.push_back(b); parts.push_back(part);
  }
  printf("l2part sms=%d nsmid=%u distinct=%d gap=%u sm0_base=%u sm0_far=%d/%d copies=%d\n", nsm, maxsm,
         distinct ? 1 : 0, GAP, base0, far0, (int)ref.size(), copies ? 1 : 0);
  // SM 0 finding its lines near and no SM finding a quarter of its own far: one partition, or none the
  // latency shows; every SM is then SM 0's.
  const bool one = copies && slowSms == 0;
  // The counts on the second line, whatever the SMs' number; each SM after them.
  printf("l2part same=%d other=%d unknown=%d%s\n", same, other, unknown, one ? " one partition seen" : "");
  for (size_t i = 0; i < sms.size(); ++i)
    printf("l2part sm=%u base=%u far=%d agree=%d part=%s\n", sms[i], bases[i], slows[i], agrees[i], parts[i]);
  return 0;
}
