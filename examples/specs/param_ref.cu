// A `__grid_constant__` parameter read through its address in device memory (`cvta.param`): a table
// of 16 words, each thread loading word `threadIdx.x % 16` by a generic load from the table's address.
struct Table { int v[16]; };

extern "C" __global__ void param_ref(const __grid_constant__ Table t, int* out) {
  const int* p = t.v;
  int v;
  asm volatile("ld.u32 %0, [%1];" : "=r"(v) : "l"(p + threadIdx.x % 16));
  out[threadIdx.x] = v;
}
