// tsim's primitives, each the C++ of its Lean definition: a port (NV.Core.Port), a port with a rate
// (NV.Core.Memory.Rate), the event heap (NV.Core.Heap), sectored tags (NV.Core.Memory.Tags) and the
// line-to-slice spread (NV.Core.Memory.Map). Times are cycles; a rated port counts ticks, which can pass
// 2^64 on long launches with fine rates, so ticks are 128-bit.
#pragma once
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace tsim {

using u64 = uint64_t;
using u128 = unsigned __int128;

// NV.Core.Port: a request at t for cost starts at max t free and holds the port until it ends.
struct Port {
  u128 free = 0;
  // Port.reserve: the start, the port after it.
  u128 reserve(u128 t, u128 cost) {
    u128 start = std::max(t, free);
    free = start + cost;
    return start;
  }
};

// NV.Core.Rate: units per cycles cycles.
struct Rate {
  u64 units = 1;
  u64 cycles = 1;
};

// Port.take: n units arriving at cycle t at rate r: the start cycle and the last cycle the work occupies.
// No work passes without waiting.
inline std::pair<u64, u64> take(Port& p, const Rate& r, u64 t, u64 n) {
  if (n == 0) return {t, t};
  u128 s = p.reserve((u128)t * r.units, (u128)n * r.cycles);
  u64 start = (u64)(s / r.units);
  u64 last = (u64)((p.free + r.units - 1) / r.units - 1);
  return {start, std::max(start, last)};
}

// A port's free cycle in whole cycles (freeIn of a rated port).
inline u64 freeCycle(const Port& p, const Rate& r) { return (u64)(p.free / std::max<u64>(r.units, 1)); }

// NV.Core.Heap: the least key first, ties in push order.
template <class T>
struct Heap {
  struct E {
    u64 key;
    u64 seq;
    T val;
  };
  std::vector<E> h;
  u64 seq = 0;
  static bool less(const E& a, const E& b) { return a.key < b.key || (a.key == b.key && a.seq < b.seq); }
  bool empty() const { return h.empty(); }
  size_t size() const { return h.size(); }
  bool minKey(u64& k) const {
    if (h.empty()) return false;
    k = h[0].key;
    return true;
  }
  void push(u64 key, T v) {
    h.push_back({key, seq++, std::move(v)});
    size_t i = h.size() - 1;
    while (i > 0) {
      size_t p = (i - 1) / 2;
      if (!less(h[i], h[p])) break;
      std::swap(h[i], h[p]);
      i = p;
    }
  }
  // dropMin, returning the element: the last moved to the root and sifted down.
  T pop() {
    T v = std::move(h[0].val);
    size_t n = h.size() - 1;
    std::swap(h[0], h[n]);
    h.pop_back();
    size_t i = 0;
    for (;;) {
      size_t l = 2 * i + 1, r = l + 1, m = i;
      if (l < h.size() && less(h[l], h[m])) m = l;
      if (r < h.size() && less(h[r], h[m])) m = r;
      if (m == i) break;
      std::swap(h[i], h[m]);
      i = m;
    }
    return v;
  }
};

// NV.Core.Memory.Map.spread.
inline u64 spread(u64 line, u64 n) { return (line ^ (line >> 7) ^ (line >> 13) ^ (line >> 19)) % n; }

inline u64 popcount(u64 x) { return (u64)__builtin_popcountll(x); }

// NV.Core.Memory.Tags: sets x ways, valid and dirty sector masks, least recently used replacement; a set holds
// only the ways filled so far.
struct Tags {
  struct Way {
    u64 line, valid, dirty, used;
  };
  u64 sets = 1, ways = 1, clock = 0;
  std::vector<std::vector<Way>> set;
  Tags() = default;
  Tags(u64 s, u64 w) : sets(std::max<u64>(s, 1)), ways(std::max<u64>(w, 1)), set(sets) {}
  // find?: the set, and the way's index (or -1).
  std::pair<u64, long> find(u64 line) const {
    u64 s = line % sets;
    const auto& ws = set[s];
    for (size_t i = 0; i < ws.size(); ++i)
      if (ws[i].line == line) return {s, (long)i};
    return {s, -1};
  }
  u64 present(u64 line, u64 mask) const {
    auto [s, i] = find(line);
    return i < 0 ? 0 : (set[s][i].valid & mask);
  }
  void touch(u64 line) {
    auto [s, i] = find(line);
    if (i >= 0) set[s][i].used = ++clock;
  }
  // fill: the sectors valid (and dirty for a write); an absent line takes the set's least recently used way
  // (the lowest index on a tie). Returns whether a line was evicted, with it and its dirty sectors.
  bool fill(u64 line, u64 mask, bool write, u64& vline, u64& vdirty) {
    u64 c = ++clock;
    u64 d = write ? mask : 0;
    auto [s, i] = find(line);
    auto& ws = set[s];
    if (i >= 0) {
      ws[i].valid |= mask;
      ws[i].dirty |= d;
      ws[i].used = c;
      return false;
    }
    Way w{line, mask, d, c};
    if (ws.size() < ways) {
      ws.push_back(w);
      return false;
    }
    size_t v = 0;
    for (size_t k = 0; k < ws.size(); ++k)
      if (ws[k].used < ws[v].used) v = k;
    vline = ws[v].line;
    vdirty = ws[v].dirty;
    ws[v] = w;
    return true;
  }
  u64 dirtyOf(u64 line) const {
    auto [s, i] = find(line);
    return i < 0 ? 0 : set[s][i].dirty;
  }
  void clean(u64 line) {
    auto [s, i] = find(line);
    if (i >= 0) set[s][i].dirty = 0;
  }
  void invalidate(u64 line, u64 mask) {
    auto [s, i] = find(line);
    if (i < 0) return;
    auto& w = set[s][i];
    w.valid ^= (w.valid & mask);
    w.dirty ^= (w.dirty & mask);
  }
};

}  // namespace tsim
