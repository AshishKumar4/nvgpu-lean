// FP8 conversions on every edge (a check, not a timing): binary32 pairs to E4M3 and E5M2 (`cvt.rn.satfinite{.relu}`)
// over the specials, both formats' largest values and the halfway points around them, subnormals, ties and random
// values; and every 16-bit pattern back to binary16 pairs (`cvt.rn.f16x2.{e4m3x2,e5m2x2}`). Under the emulated
// device's accelerated mode with NVGPU_LEAN_ACCEL_CHECK=1 each launch is run by the simulator too and compared byte
// for byte; on a host GPU before sm_89 the lifted kernel converts in software. Prints a checksum of each output.
#include "common.cuh"
#include <cmath>
#include <cstring>

__global__ void pack(const float* in, unsigned* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (2 * i + 1 >= n) return;
  const float a = in[2 * i], b = in[2 * i + 1];
  unsigned short e4, e5, r4, r5;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(e5) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.relu.e4m3x2.f32 %0, %1, %2;" : "=h"(r4) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.relu.e5m2x2.f32 %0, %1, %2;" : "=h"(r5) : "f"(a), "f"(b));
  out[2 * i] = (unsigned)e4 | ((unsigned)e5 << 16);
  out[2 * i + 1] = (unsigned)r4 | ((unsigned)r5 << 16);
}

__global__ void unpack(unsigned* out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 65536) return;
  const unsigned short h = (unsigned short)i;
  unsigned d4, d5;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(d4) : "h"(h));
  asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(d5) : "h"(h));
  out[2 * i] = d4;
  out[2 * i + 1] = d5;
}

static float bits(unsigned u) { float f; memcpy(&f, &u, 4); return f; }

int main() {
  std::vector<float> v = {NAN, -NAN, INFINITY, -INFINITY, 0.0f, -0.0f, bits(1), bits(0x80000001u), 1e-10f, -1e-10f};
  // Around E4M3's largest (448) and its NaN pattern (480), E5M2's largest (57344) and its infinity (65536); the
  // smallest subnormals (2^-9, 2^-16) and their halves; ties between neighbours.
  for (float x : {416.f, 432.f, 440.f, 447.f, 448.f, 456.f, 463.f, 464.f, 465.f, 480.f, 500.f, 1e6f,
                  49152.f, 53248.f, 57344.f, 59392.f, 61439.f, 61440.f, 61441.f, 65536.f, 1e30f,
                  0.001953125f, 0.0009765625f, 0.0009765626f, 0.0029296875f, 1.52587890625e-05f, 7.62939453125e-06f,
                  7.62939453126e-06f, 2.288818359375e-05f, 1.0625f, 1.1875f, 1.125f, 1.25f, 0.015625f, 0.0146484375f,
                  6.103515625e-05f, 5.7220458984375e-05f, 3.0f, 3.5f, 2.75f}) {
    v.push_back(x); v.push_back(-x);
  }
  unsigned s = 12345;
  while (v.size() < 4096) {
    s = s * 1103515245u + 12345u;
    const float m = (float)((s >> 8) & 0xffff) / 65536.0f;
    const int e = (int)((s >> 24) % 48) - 30;
    v.push_back(std::ldexp((s & 1) ? -m : m, e));
  }
  const int n = (int)v.size();
  float* din; unsigned *dpack, *dun;
  CK(cudaMalloc(&din, n * sizeof(float)));
  CK(cudaMalloc(&dpack, n * sizeof(unsigned)));
  CK(cudaMalloc(&dun, 2 * 65536 * sizeof(unsigned)));
  CK(cudaMemcpy(din, v.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  pack<<<(n / 2 + 255) / 256, 256>>>(din, dpack, n);
  unpack<<<256, 256>>>(dun);
  CK(cudaDeviceSynchronize());
  std::vector<unsigned> hp(n), hu(2 * 65536);
  CK(cudaMemcpy(hp.data(), dpack, n * sizeof(unsigned), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hu.data(), dun, hu.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
  unsigned long long cp = 1469598103934665603ull, cu = cp;
  for (unsigned w : hp) cp = (cp ^ w) * 1099511628211ull;
  for (unsigned w : hu) cu = (cu ^ w) * 1099511628211ull;
  printf("f8conv pack=%016llx unpack=%016llx e4m3(448)=%04x e4m3(464)=%04x e5m2(61440)=%04x nan=%04x\n", cp, cu,
         hp[2 * 10 + 8] & 0xffff, hp[2 * 10 + 15] & 0xffff, hp[2 * 10 + 34] >> 16, hp[0] & 0xffff);
  return 0;
}
