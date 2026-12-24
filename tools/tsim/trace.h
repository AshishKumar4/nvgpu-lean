// What tsim reads: a launch as the Lean engine's functional mode wrote it (`lake exe sim SPEC --tsim DIR`,
// `NV.Core.Tsim`). Lean stays the one source of what instructions do: the file holds the derived
// configuration (`Memory.Config` and the engine's parameters, as JSON), each instruction's static timing
// facts, and each warp's dynamic issue sequence with what its effects asked of the machine. tsim decides only
// when things happen.
//
// Layout, little-endian:
//   "TSIM0001"
//   u32 n, n bytes of JSON: {"config": {...}, "params": {...}, "launch": {...}}
//   u32 count of instructions, then per instruction a Static record (`readStatic`)
//   u32 count of warps, then per warp: u32 cta (linear index), u32 warp (index in its CTA), u32 events,
//   then its events (`readEvent`).
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace tsim {

// A register-file location's index (`NV.SASS.Loc.index`).
using Loc = uint16_t;
constexpr int kLocCount = 548;

// What tsim needs of instruction `pc`, fixed at decode.
struct Static {
  uint32_t byteOffset = 0;   // Instr.pc
  std::string opcode;        // Instr.opcode
  std::vector<std::string> mods;
  // Ctrl: stall count, yield, write and read dependence counters (-1: none), wait mask, reuse bits.
  uint8_t stall = 0, yield = 0, wait = 0, reuse = 0;
  int8_t wbar = -1, rbar = -1;
  // The guard's location (-1: none): a predicate the engine checks the guard latency of.
  int16_t guard = -1;
  // OpTiming (absent: hasTiming 0).
  uint8_t hasTiming = 0, pipe = 0, holds = 0;
  uint32_t interval = 0, latency = 0, readRelease = 0, lateRead = 0, guardLatency = 0;
  // Footprint.
  std::vector<Loc> reads, writes, sets;
  // regSources: up to three regular-register sources by operand position.
  std::vector<uint16_t> sources;
  // Constant-cache lines its immediate-offset constant operands read (bank, line), and an operand a uniform
  // register indexes (bank; the line comes with each issue).
  std::vector<std::pair<uint32_t, uint32_t>> constRefs;
  int32_t constIndexedBank = -1;
  // DEPBAR.LE SBk, n (depbarSb 255: not one); WARPGROUP.DEPBAR.LE gsb0, n (wgDepbar 0xFFFFFFFF: not one).
  uint8_t depbarSb = 255;
  uint32_t depbarN = 0, wgDepbar = 0xFFFFFFFF;
  bool hasMod(const char* m) const {
    for (auto& x : mods)
      if (x == m) return true;
    return false;
  }
};

// NV.Space, NV.MemOp, NV.MBarOp as codes.
enum class Space : uint8_t { global, shared, sharedCluster, local, tmem, constant, param };
enum class Op : uint8_t { ld, st, atom, red, mbar };
enum class MBar : uint8_t { init, arrive, completeTx, inval };

// One lane's address (lanes without one are absent from `lanes`).
struct Lane {
  uint8_t lane;
  uint64_t addr;
};

// A memory request (NV.Req) as tsim needs it: no data.
struct Req {
  Space space = Space::global;
  Op op = Op::ld;
  uint8_t sub = 0;      // AtomOp, or MBar
  uint16_t bytes = 4;   // per lane
  uint8_t sem = 0;      // NV.Sem: weak relaxed acquire release acqRel volatile
  uint8_t scope = 0;    // NV.PTX.Scope: thread cta cluster gpu sys
  uint8_t proxy = 0;    // NV.PTX.Proxy: generic async texture surface constant tensormap
  uint8_t words = 1;    // an atomic's value words per lane (AtomType.words)
  std::vector<std::string> hint;
  std::vector<Lane> lanes;
  std::vector<Lane> sharedPart;
  // An mbarrier operation's operands: init (count, phase), arrive (count, tx, drop), completeTx (bytes).
  uint32_t a = 0, b = 0, c = 0;
};

// What one issue asked of the machine (NV.Effect's constructors).
enum class Kind : uint8_t { next, reg, mem, sync, collect, async, exit };
enum class SyncKind : uint8_t { bar, clusterArrive, clusterWait, fence, proxyFence, aliasFence, asyncCommit, asyncWait };

struct Event {
  uint32_t pc = 0;
  uint32_t m = 0;   // the warp's active lanes at issue
  uint32_t on = 0;  // those its guard lets run
  Kind kind = Kind::next;
  Req req;          // mem
  SyncKind sync = SyncKind::bar;
  // Sync operands: a barrier's id and count (0: the CTA's); an async group, a fence's scope or a proxy fence's
  // proxy; an async wait's count; a barrier's arrive or a fence's sc; an async wait's read.
  uint32_t barId = 0, barCount = 0, group = 0, waitN = 0;
  bool arrive = false, waitRead = false;
  uint32_t constLine = 0;  // an indexed constant operand's line (Static.constIndexedBank >= 0)
  uint32_t sleepNs = 0;    // NANOSLEEP's operand
  // A `try_wait`'s answer in the functional run (it returned true), for the replay of spins.
  bool tryWaitTrue = false;
};

struct WarpTrace {
  uint32_t cta = 0, warp = 0;
  std::vector<Event> events;
};

struct Trace {
  std::string json;
  std::vector<Static> code;
  std::vector<WarpTrace> warps;
};

class Reader {
  FILE* f;
  [[noreturn]] void fail(const char* what) { throw std::runtime_error(std::string("trace: ") + what); }

 public:
  explicit Reader(FILE* f) : f(f) {}
  void bytes(void* p, size_t n) {
    if (fread(p, 1, n, f) != n) fail("short read");
  }
  uint8_t u8() { uint8_t v; bytes(&v, 1); return v; }
  uint16_t u16() { uint16_t v; bytes(&v, 2); return v; }
  uint32_t u32() { uint32_t v; bytes(&v, 4); return v; }
  uint64_t u64() { uint64_t v; bytes(&v, 8); return v; }
  std::string str() {
    std::string s(u32(), '\0');
    if (!s.empty()) bytes(&s[0], s.size());
    return s;
  }
  std::vector<std::string> strs() {
    std::vector<std::string> v(u8());
    for (auto& s : v) s = str();
    return v;
  }
  std::vector<Loc> locs() {
    std::vector<Loc> v(u16());
    for (auto& l : v) l = u16();
    return v;
  }
  std::vector<Lane> lanes() {
    uint32_t mask = u32();
    std::vector<Lane> v;
    for (int l = 0; l < 32; ++l)
      if (mask >> l & 1) v.push_back({(uint8_t)l, u64()});
    return v;
  }
  Static readStatic() {
    Static s;
    s.byteOffset = u32();
    s.opcode = str();
    s.mods = strs();
    s.stall = u8(); s.yield = u8(); s.wait = u8(); s.reuse = u8();
    s.wbar = (int8_t)u8(); s.rbar = (int8_t)u8();
    s.guard = (int16_t)u16();
    s.hasTiming = u8(); s.pipe = u8(); s.holds = u8();
    s.interval = u32(); s.latency = u32(); s.readRelease = u32(); s.lateRead = u32(); s.guardLatency = u32();
    s.reads = locs(); s.writes = locs(); s.sets = locs();
    s.sources.resize(u8());
    for (auto& r : s.sources) r = u16();
    s.constRefs.resize(u16());
    for (auto& c : s.constRefs) { c.first = u32(); c.second = u32(); }
    s.constIndexedBank = (int32_t)u32();
    s.depbarSb = u8(); s.depbarN = u32(); s.wgDepbar = u32();
    return s;
  }
  Event readEvent() {
    Event e;
    e.pc = u32(); e.m = u32(); e.on = u32();
    e.kind = (Kind)u8();
    uint8_t flags = u8();
    e.tryWaitTrue = flags & 1;
    if (flags & 2) e.constLine = u32();
    if (flags & 4) e.sleepNs = u32();
    switch (e.kind) {
      case Kind::mem: {
        Req& r = e.req;
        r.space = (Space)u8(); r.op = (Op)u8(); r.sub = u8(); r.bytes = u16();
        r.sem = u8(); r.scope = u8(); r.proxy = u8(); r.words = u8();
        r.hint = strs();
        r.lanes = lanes();
        r.sharedPart = lanes();
        r.a = u32(); r.b = u32(); r.c = u32();
        break;
      }
      case Kind::sync:
      case Kind::collect:
        e.sync = (SyncKind)u8();
        e.barId = u32(); e.barCount = u32(); e.group = u32(); e.waitN = u32();
        e.arrive = u8(); e.waitRead = u8();
        break;
      default:
        break;
    }
    return e;
  }
  Trace read() {
    char magic[8];
    bytes(magic, 8);
    if (std::string(magic, 8) != "TSIM0001") fail("not a tsim trace");
    Trace t;
    t.json = str();
    t.code.resize(u32());
    for (auto& s : t.code) s = readStatic();
    t.warps.resize(u32());
    for (auto& w : t.warps) {
      w.cta = u32(); w.warp = u32();
      w.events.resize(u32());
      for (auto& e : w.events) e = readEvent();
    }
    return t;
  }
};

}  // namespace tsim
