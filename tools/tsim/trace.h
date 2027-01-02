// What tsim reads: a launch as the Lean engine's functional mode wrote it (`lake exe sim SPEC --tsim DIR`,
// `NV.Core.Tsim`). Lean stays the one source of what instructions do: the file holds the derived
// configuration (`Memory.Config` and the engine's parameters, as JSON), each instruction's static timing
// facts, and each warp's dynamic issue sequence with what its effects asked of the machine. tsim decides only
// when things happen.
//
// Layout, little-endian:
//   "TSIM0003" ("TSIM0002": no clock-read byte in a static record; "TSIM0001": no byte count before a warp's events)
//   u32 n, n bytes of JSON: {"config": {...}, "params": {...}, "launch": {...}}
//   u32 count of instructions, then per instruction a Static record (`readStatic`)
//   u32 count of warps, then per warp: u32 cta (linear index), u32 warp (index in its CTA), u32 events,
//   u64 the bytes of its events, then its events (`readEvent`). The byte counts let the warps decode at once.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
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
  // A branch's target's code index (0xFFFFFFFF: none), its guard's negation, predicate operands of its own.
  uint32_t target = 0xFFFFFFFF;
  bool guardNeg = false, predOperands = false;
  // A read of the SM clock (1) or the global timer (2), 0 none (TSIM0003 on).
  uint8_t clockRead = 0;
  // Derived once (`derive`), for the engine's hot paths: what the opcode and modifiers say.
  bool isDepbar = false, isExit = false, isBar = false, isWarpgroup = false, isTryWait = false, isPhaseChk = false,
       isShfl = false, isLdsLike = false,
       isUtcbar = false, isArrives = false, isSleep = false, sleepSyncs = false, isIndirect = false, isTransfer = false,
       isErrbar = false, isBra = false, braPlain = false, bothQueues = false, sharedQueue = false;
  std::string form;  // opcode.mod.mod…, a fence's name in the parameters
  void derive() {
    isDepbar = opcode == "DEPBAR"; isExit = opcode == "EXIT"; isBar = opcode == "BAR"; isWarpgroup = opcode == "WARPGROUP";
    // A barrier's phase test: a try_wait (`.TRYWAIT`, held while the barrier is in the phase it waits past) or a test_wait.
    isPhaseChk = opcode == "SYNCS" && hasMod("PHASECHK"); isTryWait = isPhaseChk && hasMod("TRYWAIT");
    isShfl = opcode == "SHFL";
    isLdsLike = opcode == "LDS" || opcode == "LDSM"; isUtcbar = opcode == "UTCBAR"; isArrives = opcode == "ARRIVES";
    isSleep = opcode == "NANOSLEEP"; sleepSyncs = hasMod("SYNCS"); isIndirect = opcode == "BRX" || opcode == "JMX";
    isTransfer = opcode == "BRA" || opcode == "BRX" || opcode == "JMP" || opcode == "JMX" || opcode == "CALL" || opcode == "RET";
    isErrbar = opcode == "ERRBAR"; isBra = opcode == "BRA"; braPlain = isBra && !hasMod("DIV") && !hasMod("ANY");
    bothQueues = opcode == "LD" || opcode == "ST" || opcode == "ATOM" || opcode == "RED";
    sharedQueue = (!opcode.empty() && opcode.back() == 'S') || opcode.rfind("LDS", 0) == 0 || opcode.rfind("STS", 0) == 0 ||
                  opcode == "SYNCS";
    form = opcode;
    for (auto& m : mods) form += "." + m;
  }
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
  uint16_t lane;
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
  uint16_t size = 0;            // Req.addrs.size
  std::vector<Lane> lanes;
  uint16_t sharedSize = 0;
  std::vector<Lane> sharedPart;
  // An mbarrier operation's operands: init (count, phase), arrive (count, tx, drop), completeTx (bytes).
  uint32_t a = 0, b = 0, c = 0;
};

// What one issue asked of the machine (NV.Effect's constructors).
enum class Kind : uint8_t { next, reg, mem, sync, collect, async, exit };
enum class SyncKind : uint8_t { bar, clusterArrive, clusterWait, fence, proxyFence, aliasFence, asyncCommit, asyncWait };

// An asynchronous operation (NV.Async.Op) as the recording expanded it (`NV.Core.Tsim.asyncOp`).
struct CopyRec {
  uint8_t group = 255;  // NV.Async.Group's code (255: none)
  bool afterGroup = false;
  struct Move {
    Req src;
    bool imm = false;
    std::vector<Req> dsts;  // the store each destination issues
  };
  std::vector<Move> moves;
  std::vector<Req> signals;
};

struct AsyncRec {
  enum Kind : uint8_t { copy, tensor, mma, mmaT, prefetch, fault = 255 } kind = copy;
  Req desc;              // tensor: the map's fetch
  uint8_t tgroup = 255;  // tensor: the operation's group
  CopyRec c;             // copy, tensor
  std::vector<Req> loads, stores;  // mma, mmaT
  uint64_t macs = 0, dKey = 0;
  uint32_t n = 0, dst = 0, src = 0xFFFFFFFF, warpInGroup = 0xFFFFFFFF, bFrom = 0xFFFFFFFF;
  uint8_t inBits = 0;
  bool aRegs = false, commit = false, hasAcc = false, paired = false, k96 = false;
  uint32_t accO = 0, accN = 0, dL0 = 0, dLn = 0;
  uint8_t group() const {
    switch (kind) {
      case copy: return c.group;
      case tensor: return tgroup;
      case mma: return 2;
      case mmaT: return 3;
      default: return 255;
    }
  }
};

struct Event {
  uint32_t pc = 0;
  uint32_t m = 0;   // the warp's active lanes at issue
  uint32_t on = 0;  // those its guard lets run
  Kind kind = Kind::next;
  std::shared_ptr<const Req> req;  // mem (a pointer: most events are none, and a request is large)
  SyncKind sync = SyncKind::bar;
  // Sync operands: a barrier's id and count (0: the CTA's); an async group, a fence's scope or a proxy fence's
  // proxy; an async wait's count; a barrier's arrive or a fence's sc; an async wait's read.
  uint32_t barId = 0, barCount = 0, group = 0, waitN = 0;
  bool arrive = false, waitRead = false;
  uint32_t constLine = 0;  // an indexed constant operand's line (Static.constIndexedBank >= 0)
  uint32_t sleepNs = 0;    // NANOSLEEP's operand
  // A barrier phase test's answer in the functional run (a try_wait's or test_wait's: it returned true), for the replay
  // of spins.
  bool tryWaitTrue = false;
  std::shared_ptr<AsyncRec> async;  // async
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

// The threads tsim's parallel loops run on: TSIM_THREADS, else the machine's.
inline unsigned poolSize() {
  if (const char* e = getenv("TSIM_THREADS")) return std::max(1, atoi(e));
  return std::max(1u, std::thread::hardware_concurrency());
}

// The pool's threads, started once and kept: an engine runs a parallel phase every quantum (tens of thousands of
// them where the quantum is a cycle), so a thread each time costs more than the phase.
class Pool {
  std::vector<std::thread> threads;
  std::mutex m;
  std::condition_variable start, done;
  std::function<void()> job;
  uint64_t gen = 0;
  unsigned busy = 0;
  bool stop = false;

 public:
  explicit Pool(unsigned helpers) {
    for (unsigned k = 0; k < helpers; ++k)
      threads.emplace_back([this] {
        uint64_t seen = 0;
        for (;;) {
          std::function<void()> j;
          {
            std::unique_lock<std::mutex> g(m);
            start.wait(g, [&] { return stop || gen != seen; });
            if (stop) return;
            seen = gen;
            j = job;
          }
          j();
          std::lock_guard<std::mutex> g(m);
          if (--busy == 0) done.notify_all();
        }
      });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> g(m);
      stop = true;
    }
    start.notify_all();
    for (auto& t : threads) t.join();
  }
  size_t helpers() const { return threads.size(); }
  // `work` on every helper and on the caller, returning when all have finished it.
  void run(const std::function<void()>& work) {
    {
      std::lock_guard<std::mutex> g(m);
      job = work;
      busy = (unsigned)threads.size();
      gen += 1;
    }
    start.notify_all();
    work();
    std::unique_lock<std::mutex> g(m);
    done.wait(g, [&] { return busy == 0; });
  }
};

// f(0) … f(n - 1) on the pool's threads, each index taken once from a shared counter; the first exception
// thrown is rethrown here once all are done.
template <class F>
void parallelFor(uint64_t n, F f) {
  static Pool pool(poolSize() - 1);
  std::atomic<uint64_t> next{0};
  std::exception_ptr err;
  std::mutex m;
  auto work = [&]() {
    try {
      for (uint64_t i; (i = next.fetch_add(1)) < n;) f(i);
    } catch (...) {
      std::lock_guard<std::mutex> g(m);
      if (!err) err = std::current_exception();
    }
  };
  if (n <= 1 || pool.helpers() == 0) work();
  else pool.run(work);
  if (err) std::rethrow_exception(err);
}

// Reads a file whole, then its fields from memory (a recording is millions of small fields); a view of a part
// of one reads that part.
class Reader {
  std::shared_ptr<std::vector<char>> own;
  const char* d = nullptr;
  size_t n = 0, at = 0;
  [[noreturn]] void fail(const char* what) { throw std::runtime_error(std::string("trace: ") + what); }

 public:
  explicit Reader(FILE* f) : own(std::make_shared<std::vector<char>>()) {
    char chunk[1 << 16];
    for (size_t k; (k = fread(chunk, 1, sizeof chunk, f)) > 0;) own->insert(own->end(), chunk, chunk + k);
    d = own->data();
    n = own->size();
  }
  Reader(const char* d, size_t n) : d(d), n(n) {}
  void bytes(void* p, size_t k) {
    if (n - at < k) fail("short read");
    memcpy(p, d + at, k);
    at += k;
  }
  // The next `k` bytes as a reader of their own, skipped here.
  Reader part(size_t k) {
    if (n - at < k) fail("short read");
    at += k;
    return Reader(d + at - k, k);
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
  std::vector<Lane> lanes(uint16_t& size) {
    size = u16();
    std::vector<uint32_t> masks((size + 31) / 32);
    for (auto& m : masks) m = u32();
    std::vector<Lane> v;
    for (uint32_t l = 0; l < size; ++l)
      if (masks[l / 32] >> (l % 32) & 1) v.push_back({(uint16_t)l, 0});
    for (auto& x : v) x.addr = u64();
    return v;
  }
  Req req() {
    Req r;
    r.space = (Space)u8(); r.op = (Op)u8(); r.sub = u8(); r.bytes = u16();
    r.sem = u8(); r.scope = u8(); r.proxy = u8(); r.words = u8();
    r.hint = strs();
    r.lanes = lanes(r.size);
    r.sharedPart = lanes(r.sharedSize);
    r.a = u32(); r.b = u32(); r.c = u32();
    return r;
  }
  std::vector<Req> reqs() {
    std::vector<Req> v(u32());
    for (auto& r : v) r = req();
    return v;
  }
  CopyRec copyRec() {
    CopyRec c;
    c.group = u8();
    c.afterGroup = u8();
    c.moves.resize(u32());
    for (auto& m : c.moves) {
      m.src = req();
      m.imm = u8();
      m.dsts = reqs();
    }
    c.signals = reqs();
    return c;
  }
  std::shared_ptr<AsyncRec> asyncRec() {
    auto a = std::make_shared<AsyncRec>();
    a->kind = (AsyncRec::Kind)u8();
    switch (a->kind) {
      case AsyncRec::copy: a->c = copyRec(); break;
      case AsyncRec::tensor: a->desc = req(); a->tgroup = u8(); a->c = copyRec(); break;
      case AsyncRec::mma:
        a->loads = reqs();
        a->macs = u64(); a->n = u32(); a->inBits = u8(); a->aRegs = u8(); a->commit = u8();
        a->dst = u32(); a->src = u32(); a->warpInGroup = u32(); a->bFrom = u32();
        break;
      case AsyncRec::mmaT:
        a->loads = reqs();
        a->stores = reqs();
        a->macs = u64(); a->n = u32(); a->inBits = u8();
        a->k96 = a->inBits >> 7; a->inBits &= 127;  // bit 7: a K of 96 (`NV.Core.Tsim.asyncOp`)
        a->hasAcc = u8(); a->accO = u32(); a->accN = u32();
        a->dKey = u64(); a->paired = u8(); a->dL0 = u32(); a->dLn = u32();
        break;
      default: break;
    }
    return a;
  }
  Static readStatic(bool withClock) {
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
    s.target = u32(); s.guardNeg = u8(); s.predOperands = u8();
    if (withClock) s.clockRead = u8();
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
      case Kind::mem: e.req = std::make_shared<const Req>(req()); break;
      case Kind::async: e.async = asyncRec(); break;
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
    std::string version(magic, 8);
    if (version != "TSIM0001" && version != "TSIM0002" && version != "TSIM0003") fail("not a tsim trace");
    Trace t;
    t.json = str();
    t.code.resize(u32());
    for (auto& s : t.code) s = readStatic(version == "TSIM0003");
    t.warps.resize(u32());
    if (version == "TSIM0001") {
      for (auto& w : t.warps) {
        w.cta = u32(); w.warp = u32();
        w.events.resize(u32());
        for (auto& e : w.events) e = readEvent();
      }
      return t;
    }
    std::vector<Reader> parts;
    parts.reserve(t.warps.size());
    for (auto& w : t.warps) {
      w.cta = u32(); w.warp = u32();
      w.events.resize(u32());
      parts.push_back(part(u64()));
    }
    parallelFor(t.warps.size(), [&](uint64_t i) {
      for (auto& e : t.warps[i].events) e = parts[i].readEvent();
    });
    return t;
  }
};

}  // namespace tsim
