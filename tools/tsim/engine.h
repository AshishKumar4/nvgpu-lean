// The engine: NV.Core.Engine's timing, replaying a recorded launch. Its quanta, CTA dispatch, sub-partition
// schedulers, dependence counters, pipes, register-file reads and reuse cache, instruction and constant
// caches, barriers and fences, over the memory system's two halves (sm.h, l2.h). Each warp issues what the
// recording says it issued, in order; tsim decides when.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <tuple>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "async.h"
#include "l2.h"
#include "sm.h"

namespace tsim {

constexpr u64 never = 1000000000ull;
constexpr u64 pendingAt = 1000000000000000ull;
constexpr u64 ctaBarriers = 24;

// Engine's gpuFence: the GPU- and system-scope fences, which wait for their CTA's bulk copies and the SM's requests.
inline bool gpuFence(const std::string& form) {
  return form == "MEMBAR.ALL.GPU" || form == "MEMBAR.SC.GPU" || form == "MEMBAR.ALL.SYS" || form == "MEMBAR.SC.SYS";
}

enum class Stall : uint8_t { wait, longScoreboard, shortScoreboard, pipe, regRead, mio, fetch, barrier, fence, notSelected, dispatch, sleeping };
inline const char* stallName(int i) {
  static const char* n[] = {"wait", "longScoreboard", "shortScoreboard", "pipe", "regRead", "mio", "fetch",
                            "barrier", "fence", "notSelected", "dispatch", "sleeping"};
  return n[i];
}
// Pipe.index of the LSU pipe.
constexpr uint8_t pipeLsu = 6;
constexpr u64 pipeCount = 11;

// The engine's parameters (`NV.Core.Tsim.params`).
struct Params {
  std::string name;
  u64 sms, smsps, clockMHz, maxWarpsPerSM, issuePolicy, readRelease, barrierCycles, barrierArrivalCycles, regBanks,
      readPortsPerBank, reuseEntriesPerBank, reuseSlotsPerEntry, fetchPerKCycle, codePrefetchLines, codeLaunchBytes,
      codeLaunchNearBytes, codeSharedLinesPerKCycle, takenBranchCycles, forwardBranchCycles, indirectMissCycles,
      constCacheBytes, constLineBytes, constMissCycles, constMissSwitchCycles, constSharedLinesPerKCycle,
      wgmmaIssueSharePermille, wgmmaQueueCycles, wgmmaWaitCycles, wgmmaPipeSharePermille, clusterBarrierCycles,
      barArriveCycles, errbarCycles, printfPs, printfLanePs, commitCycles, kernelGapPs, kernelGapPdlPs,
      ctaDispatchFirst, ctaDispatchLater, gpcLaunchCycles, ctaRelaunchCycles = 0;
  bool stallZeroInterlocks, rotateCtaWarps;
  std::vector<u64> gpcSMs;
  std::vector<std::pair<u64, u64>> codeCaches;
  std::map<std::string, u64> fenceCycles, fenceAfterAccessCycles;
  std::map<std::string, std::pair<u64, u64>> fenceDrainCycles;

  explicit Params(const Json& j) {
    name = j["name"].s;
#define F(x) x = j[#x].num()
    F(sms); F(smsps); F(clockMHz); F(maxWarpsPerSM); F(issuePolicy); F(readRelease); F(barrierCycles);
    F(barrierArrivalCycles); F(regBanks); F(readPortsPerBank); F(reuseEntriesPerBank); F(reuseSlotsPerEntry);
    F(fetchPerKCycle); F(codePrefetchLines); F(codeLaunchBytes); F(codeLaunchNearBytes); F(codeSharedLinesPerKCycle);
    F(takenBranchCycles); F(forwardBranchCycles); F(indirectMissCycles); F(constCacheBytes); F(constLineBytes);
    F(constMissCycles); F(constMissSwitchCycles); F(constSharedLinesPerKCycle); F(wgmmaIssueSharePermille);
    F(wgmmaQueueCycles); F(wgmmaWaitCycles); F(wgmmaPipeSharePermille); F(clusterBarrierCycles); F(barArriveCycles);
    F(errbarCycles); F(printfPs); F(printfLanePs); F(commitCycles); F(kernelGapPs); F(kernelGapPdlPs);
    F(gpcLaunchCycles);
#undef F
    stallZeroInterlocks = j["stallZeroInterlocks"].flag();
    rotateCtaWarps = j["rotateCtaWarps"].flag();
    gpcSMs = nums(j["gpcSMs"]);
    for (auto& x : j["codeCaches"].a) codeCaches.push_back({x[0].num(), x[1].num()});
    for (auto& x : j["fenceCycles"].a) fenceCycles[x[0].s] = x[1].num();
    for (auto& x : j["fenceAfterAccessCycles"].a) fenceAfterAccessCycles[x[0].s] = x[1].num();
    for (auto& x : j["fenceDrainCycles"].a) fenceDrainCycles[x[0].s] = {x[1].num(), x[2].num()};
    ctaDispatchFirst = j["ctaDispatchCycles"][0].num();
    ctaDispatchLater = j["ctaDispatchCycles"][1].num();
    // LaunchParams.ctaRelaunchCycles (a recording before it: none).
    if (j.has("ctaRelaunchCycles")) ctaRelaunchCycles = j["ctaRelaunchCycles"].num();
  }
};

// NV.Core.Pending: per location, the pending entries, their lanes, the latest landing, the last registrant.
struct Pending {
  std::vector<uint32_t> count, lanes;
  std::vector<u64> landsAt, by;
  std::vector<uint8_t> mma;
  Pending() : count(kLocCount, 0), lanes(kLocCount, 0), landsAt(kLocCount, 0), by(kLocCount, 0), mma(kLocCount, 0) {}
  void add(const std::vector<Loc>& ls, uint32_t ln = 0xFFFFFFFF) {
    for (Loc l : ls) { count[l] += 1; lanes[l] |= ln; }
  }
  void remove(const std::vector<Loc>& ls) {
    for (Loc l : ls) {
      if (count[l] <= 1) { count[l] = 0; lanes[l] = 0; landsAt[l] = 0; mma[l] = 0; }
      else count[l] -= 1;
    }
  }
  bool has(Loc l) const { return count[l] > 0; }
  bool empty() const {
    for (auto c : count)
      if (c) return false;
    return true;
  }
  bool hasFor(uint32_t ln, Loc l) const { return count[l] > 0 && (lanes[l] & ln) != 0; }
  u64 landing(Loc l, u64 dflt) const { return has(l) ? landsAt[l] : dflt; }
  void landsBy(const std::vector<Loc>& ls, u64 at, u64 pc) {
    for (Loc l : ls) {
      u64 prev = count[l] > 0 ? landsAt[l] : 0;
      landsAt[l] = std::max(at, prev);
      by[l] = pc;
    }
  }
  void markBy(const std::vector<Loc>& ls, u64 pc) {
    for (Loc l : ls) by[l] = pc;
  }
  void setMma(const std::vector<Loc>& ls) {
    for (Loc l : ls) mma[l] = 1;
  }
  bool isMma(Loc l) const { return mma[l] != 0; }
};

inline bool isVector(Loc l) { return l < 256; }

// Work in flight for a warp (Engine's Ev).
struct Ev {
  enum Kind { wb, late, mem, fence, async, commit } kind = wb;
  long pc = -1;      // wb (the instruction whose writes land), late, mem
  u64 at = 0;        // late: the cycle its result lands
  ReqPtr req;        // mem
  int8_t bar = -1;   // mem: its write counter
  u64 issued = 0;    // mem
  bool readsPending = false;
  int8_t readBar = -1;  // mem, async: the read counter its deferred read of its vector registers releases (readsDone)
  u64 load = 0;
  std::vector<u64> after;
  u64 cost = 0, floor = 0;  // fence
  bool smWide = false;      // fence: a GPU- or system-scope one (Engine's gpuFence)
  bool hasDrain = false;
  u64 afterLoad = 0, afterAtomic = 0;
  const AsyncRec* op = nullptr;  // async
  uint8_t group = 0;             // commit
  bool onRead = false;           // commit
};

struct Slot {
  const WarpTrace* trace = nullptr;
  size_t cur = 0;
  u64 ctaId = 0, warpIdx = 0;
  u64 cta = 0, smsp = 0, age = 0, issuedAt = 0, readyAt = 0;
  std::array<std::vector<u64>, 6> sb;
  long atBar = -1;
  std::unique_ptr<Pending> pw, pr;
  u64 loads = 1;
  std::unordered_map<u64, u64> loadOf;
  std::unordered_set<u64> inflight;
  std::deque<Ev> held;
  std::unordered_set<u64> sharedLoads;
  struct MioHeld {
    std::vector<u64> loads;
    u64 due;
    Ev ev;
    int8_t bar;
  };
  std::deque<MioHeld> mioHeld;
  bool live = true, atFence = false, accessed = false, firstAccessUnfenced = false, atTryWait = false;
  u64 clusterPhase = 0;
  bool clusterArrived = false, atClusterWait = false;
  std::vector<u64> fenceCopies;
  u64 lastMem = 0, sbMem = 0;
  bool interlock = false;
  std::unordered_map<Loc, u64> guardAt;
  Stall why = Stall::wait;
  std::optional<u64> lastIssue;
  u64 lost = 0;
  // `TSIM_PROFILE`'s own account, a reason each cycle as ncu samples one: the reason found when the warp was last
  // looked at, since then (`profMark`).
  Stall profWhy = Stall::wait;
  u64 profSince = 0;
  bool profStarted = false, profFromWhy = false;
  std::optional<u64> codeLine;
  std::unordered_map<u64, u64> indirectLast;
  // A try_wait spin replayed otherwise than recorded (`Engine::splice`): the events made for the path the
  // timing takes, issued before the recording's from `cur` on; the last try_wait issued, whether it was made
  // here, and where the recording goes on after the wait it stands for completes.
  std::deque<Event> synth, synthIssued;  // synthIssued: those issued, kept (their requests point into them)
  Event lastTry;
  bool lastTrySynth = false;
  u64 lastTryIssued = 0;  // the cycle it issued
  size_t rejoinFrom = 0;

  const Event* current() const {
    if (!live) return nullptr;
    if (!synth.empty()) return &synth.front();
    if (!trace || cur >= trace->events.size()) return nullptr;
    return &trace->events[cur];
  }
  bool done() const { return synth.empty() && (!trace || cur >= trace->events.size()); }
  Pending& PW() { if (!pw) pw = std::make_unique<Pending>(); return *pw; }
  Pending& PR() { if (!pr) pr = std::make_unique<Pending>(); return *pr; }
  // Slot.settle: an exited warp with nothing in flight keeps no pending tables.
  void settle() {
    if (live || !held.empty() || !mioHeld.empty() || (pw && !pw->empty()) || (pr && !pr->empty())) return;
    pw.reset(); pr.reset(); loadOf.clear();
  }
};

struct Cta {
  std::vector<u64> warps;
  std::array<u64, ctaBarriers> arrived{}, expected{}, lastArrival{}, gen{};
  std::array<bool, ctaBarriers> red{};
  std::array<std::vector<std::pair<u64, u64>>, ctaBarriers> redWaiters;  // (slot, pc)
  u64 live = 0, id = 0, placedAt = 0;
};

struct CodeLevel {
  std::unordered_map<u64, u64> lines;  // line -> its last use
  std::set<std::pair<u64, u64>> byUse;  // (last use, line): the least recently used first, the lowest line on a tie
  u64 capacity = 0, lineCycles = 0;
  Port fill;
  void touch(u64 line, u64 t) {
    auto it = lines.find(line);
    if (it != lines.end()) byUse.erase({it->second, line});
    else if (lines.size() >= capacity && !byUse.empty()) {
      lines.erase(byUse.begin()->second);
      byUse.erase(byUse.begin());
    }
    lines[line] = t;
    byUse.insert({t, line});
  }
  void index() {
    byUse.clear();
    for (auto& [l, u] : lines) byUse.insert({u, l});
  }
};

// refill: bring `line` at level j from t into the nearest level; the cycle it is there.
inline u64 refill(std::vector<CodeLevel>& lv, u64 line, u64 j, u64 t, u64 epoch, u64 shared = 1000) {
  u64 at = t;
  for (u64 k = 0; k < j; ++k) {
    u64 i = j - 1 - k;
    u64 own = lv[i].lineCycles;
    u64 cost = i + 2 == lv.size() ? (own * shared + 999) / 1000 : own;
    u64 start = (u64)lv[i].fill.reserve(at, cost);
    at = start + cost;
  }
  for (u64 i = 0; i < std::min<u64>(j + 1, lv.size()); ++i) lv[i].touch(line, epoch + t);
  return at;
}

struct Sm {
  std::vector<Slot> slots;
  std::vector<Cta> ctas;
  std::vector<std::vector<u64>> bySmsp;
  std::vector<Port> pipes;
  std::vector<u64> pipeWork, issued;
  std::vector<Port> rfRead;
  std::vector<std::vector<std::optional<std::pair<u64, u64>>>> reuse;
  std::vector<u64> stealCarry;
  std::vector<std::optional<u64>> last;
  u64 resident = 0, activeCycles = 0, activeSince = 0, placed = 0;
  u64 lastStart = 0, lastExit = 0;  // its last CTA's start and its last CTA's end (`TSIM_PROFILE`)
  std::vector<CodeLevel> code;
  u64 codeRefills = 0, codeShared = 1000, constMisses = 0, constShared = 1000;
  std::unordered_map<u64, u64> codeReady, codeReqs;
  std::map<std::pair<u64, u64>, u64> constLines, constReady;
  std::unordered_map<u64, std::pair<u64, u64>> constIndexedLast;
  std::vector<u64> smspHold, fetchAt;
  Port barPort;
  u64 next = 0;
};

struct Wb {
  u64 sm = 0, slot = 0;
  Ev ev;
};

struct MemWb {
  u64 sm = 0, slot = 0;
  int8_t bar = -1;
  u64 pc = 0, load = 0;
};

struct Counters {
  u64 hazards = 0;
  std::array<u64, 12> stalls{};
  u64 cycles = 0, startCycles = 0, endCycles = 0, instExecuted = 0, globalLoads = 0, globalStores = 0,
      sharedLoads = 0, sharedStores = 0, ctasPerSM = 0, smActiveMin = 0, smActiveAvg = 0, smActiveMax = 0;
  std::vector<std::pair<u64, u64>> smActiveParts;
  MemCounters memory;
  std::vector<std::string> unqualified;
  std::array<u64, 11> pipeBusyMax{};
  u64 issueMax = 0, tmaBytes = 0, gmmaInsts = 0, tensorBusyMax = 0;
};

// The per-SM run state (Engine's St).
struct St {
  std::unique_ptr<async::State> au;
  std::vector<async::Out> outs;
  Heap<Wb> wbs;
  std::unordered_map<u64, MemWb> memWbs;
  u64 doneCtas = 0;
  Counters c;
  u64 t = 0;
  std::vector<u64> reserved;
  std::vector<std::pair<u64, u64>> placed;  // (sm, cta slot)
  std::vector<std::tuple<u64, u64, int>> clusterLog;  // (cluster, cycle, 1 arrival / 0 exit / -1 exit taking back an arrival)
  std::vector<u64> exited;  // CTA slots of this SM that finished this quantum: they leave the directory as it ends
  std::vector<u64> issuedAt;  // issues per instruction (`TSIM_PROFILE`)
  std::vector<std::array<u64, 12>> stallAt;  // the cycles each instruction's warps waited to issue it, by reason
  // Clock reads (`--clocks`): CTA, warp, code index, the issue cycle (the value read), 1 clock / 2 global timer.
  std::vector<std::array<u64, 5>> clockReads;
};

// A cluster's barrier, kept by the master (Engine's ClusterBar).
struct ClusterBar {
  u64 arrived = 0, live = 0, phase = 0, last = 0;
};

// The machine between launches (Engine's Machine).
struct Machine {
  std::vector<std::vector<CodeLevel>> code;
  std::vector<Tags> l2;
  u64 clock = 0;
  std::vector<u64> modules;
  static Machine fresh(const Params& p, u64 lineBytes) {
    Machine m;
    std::vector<CodeLevel> levels;
    for (auto& [bytes, cyc] : p.codeCaches) {
      CodeLevel l;
      l.capacity = bytes / lineBytes;
      l.lineCycles = cyc;
      levels.push_back(l);
    }
    m.code.assign(p.sms, levels);
    return m;
  }
};

class Engine {
 public:
  const Trace& tr;
  std::vector<Static> code;  // the recording's instructions, timing sets applied
  Json j;
  Params p;
  AsyncParams ap;
  Config cfg;
  // The launch.
  u64 gx, gy, gz, threads, nWarps, ctasPerSM, codeBase, codeLines, paramAddr, paramBytes, module, localBytes;
  u64 cx = 1, cy = 1, cz = 1, csize = 1;
  Directory dir;
  std::vector<u64> phases;
  std::string kernel;
  std::vector<std::string> unqualified;
  std::vector<std::vector<std::pair<u64, u64>>> reserved;  // per cluster rank: (offset, word) its shared memory starts with
  // Per instruction: the line its code is in.
  u64 lineBytes, prefetch, constLine, constCapacity, smsps, nSms, banks, rslots, epoch = 0;
  std::unordered_map<u64, const WarpTrace*> warpOf;
  // The run.
  std::vector<Sm> sms;
  std::vector<SmMem> smem;
  std::unique_ptr<L2Mem> l2;
  std::vector<St> runs;
  u64 quantum = 1, memStart = 0;

  // The recording's JSON with `sets` applied: "config.NAME=N" or "params.NAME=N", a number for a number field, a
  // list `[N,…]` for a list
  // ("timing.OPCODE.FIELD=N" sets go to the instructions, `withTiming`).
  static Json withSets(const std::string& text, const std::vector<std::string>& sets) {
    Json j = Json::parse(text);
    for (auto& s : sets) {
      if (s.rfind("timing.", 0) == 0) continue;
      auto dot = s.find('.'), eq = s.find('=');
      if (dot == std::string::npos || eq == std::string::npos || eq < dot) throw std::runtime_error("--set " + s + ": not SECTION.NAME=N");
      Json* secp = &j.o.at(s.substr(0, dot));
      std::string name = s.substr(dot + 1, eq - dot - 1);
      // SECTION.OBJECT.NAME: a number inside an object (a rate's `units` or `cycles`: config.slice.units=48).
      for (size_t sub; (sub = name.find('.')) != std::string::npos;) {
        secp = &secp->o.at(name.substr(0, sub));
        name = name.substr(sub + 1);
      }
      Json& sec = *secp;
      auto it = sec.o.find(name);
      if (it == sec.o.end()) {
        // A field the recording predates: added, said.
        fprintf(stderr, "tsim: --set %s: the recording has no such field; added\n", s.c_str());
        Json v;
        v.type = Json::Num;
        it = sec.o.emplace(name, v).first;
      }
      std::string v = s.substr(eq + 1);
      // `=[N,…]`: a list of numbers replaces a list (an L2 path's latencies: config.back=[107,177]).
      if (!v.empty() && v[0] == '[') {
        Json l = Json::parse(v);
        if (it->second.type != l.type) throw std::runtime_error("--set " + s + ": not a list field");
        it->second = l;
        continue;
      }
      if (it->second.type != Json::Num) throw std::runtime_error("--set " + s + ": not a number field");
      // `=N` sets the number; `=+N` and `=-N` move it (a recording's derived value, its base unknown to the caller).
      if (!v.empty() && (v[0] == '+' || v[0] == '-')) {
        long long d = std::stoll(v);
        if (d < 0 && (unsigned long long)-d > it->second.n) throw std::runtime_error("--set " + s + ": below 0");
        it->second.n = (uint64_t)((long long)it->second.n + d);
      } else it->second.n = std::stoull(v);
    }
    return j;
  }

  // The instructions with "timing.OPCODE.FIELD=N" sets applied: FIELD latency, interval, readRelease, lateRead or
  // holds, for every instruction of that opcode with a timing class.
  static std::vector<Static> withTiming(const std::vector<Static>& code, const std::vector<std::string>& sets) {
    std::vector<Static> out = code;
    for (auto& in : out) in.derive();
    for (auto& s : sets) {
      if (s.rfind("timing.", 0) != 0) continue;
      auto d1 = s.find('.', 7), eq = s.find('=');
      if (d1 == std::string::npos || eq == std::string::npos || eq < d1) throw std::runtime_error("--set " + s + ": not timing.OPCODE.FIELD=N");
      std::string op = s.substr(7, d1 - 7), field = s.substr(d1 + 1, eq - d1 - 1);
      uint32_t v = (uint32_t)std::stoul(s.substr(eq + 1));
      bool any = false;
      for (auto& in : out) {
        if (in.opcode != op || !in.hasTiming) continue;
        any = true;
        if (field == "latency") in.latency = v;
        else if (field == "interval") in.interval = v;
        else if (field == "readRelease") in.readRelease = v;
        else if (field == "lateRead") in.lateRead = v;
        else if (field == "holds") in.holds = v != 0;
        else throw std::runtime_error("--set " + s + ": no such timing field");
      }
      if (!any) throw std::runtime_error("--set " + s + ": no instruction of that opcode");
    }
    return out;
  }

  Engine(const Trace& tr, const std::vector<std::string>& sets = {})
      : tr(tr), code(withTiming(tr.code, sets)), j(withSets(tr.json, sets)), p(j["params"]), ap(j["params"]), cfg(j["config"]) {
    const Json& l = j["launch"];
    gx = l["grid"][0].num(); gy = l["grid"][1].num(); gz = l["grid"][2].num();
    cx = l["cluster"][0].num(); cy = l["cluster"][1].num(); cz = l["cluster"][2].num();
    csize = cx * cy * cz;
    dir.solo = csize == 1;
    threads = l["threads"].num();
    nWarps = l["warps"].num();
    ctasPerSM = l["ctasPerSM"].num();
    codeBase = l["codeBase"].num();
    codeLines = l["codeLines"].num();
    paramAddr = l["paramAddr"].num();
    paramBytes = l["paramBytes"].num();
    module = l["module"].num();
    localBytes = l["localBytes"].num();
    kernel = l["kernel"].s;
    for (auto& u : l["unqualified"].a) unqualified.push_back(u.s);
    if (l.has("reserved"))
      for (auto& rk : l["reserved"].a) {
      reserved.emplace_back();
      for (auto& w : rk.a) reserved.back().push_back({w[0].num(), w[1].num()});
    }
    lineBytes = cfg.lineBytes;
    prefetch = p.codePrefetchLines;
    constLine = p.constLineBytes;
    constCapacity = p.constCacheBytes / std::max<u64>(constLine, 1);
    smsps = p.smsps;
    nSms = p.sms;
    banks = std::max<u64>(1, p.regBanks);
    rslots = std::max<u64>(1, p.reuseEntriesPerBank * p.reuseSlotsPerEntry);
    for (auto& w : tr.warps) warpOf[w.cta * nWarps + w.warp] = &w;
  }

  // A CTA's cluster and its rank there (Engine's clusterOfId and placeCta's rank).
  u64 clusterOfId(u64 id) const {
    u64 x = id % gx, y = (id / gx) % gy, z = id / (gx * gy);
    return x / cx + (gx / cx) * (y / cy + (gy / cy) * (z / cz));
  }
  u64 rankOf(u64 id) const {
    u64 x = id % gx, y = (id / gx) % gy, z = id / (gx * gy);
    return x % cx + cx * (y % cy + cy * (z % cz));
  }

  const Static& ins(u64 pc) const { return code.at(pc); }

  // ---- the memory system's glue (NV.Core.Memory's MemSys), serial ----
  bool memNextSm(u64 si, u64& t) const { return smem[si].next(t); }
  bool l2Waiting() const {
    u64 x;
    if (l2->next(x)) return true;
    for (auto& s : smem)
      if (!s.outbox.empty()) return true;
    return false;
  }
  std::vector<Delivery> advanceSm(u64 si, u64 t) {
    auto ds = smem[si].advance(t);
    for (auto& d : ds) d.id = d.id * nSms + si;
    return ds;
  }
  void loadCode(u64 first, u64 count) {
    u64 all = (u64(1) << (cfg.lineBytes / cfg.sectorBytes)) - 1;
    for (u64 line = first; line < first + count; ++line) {
      u64 a, b;
      l2->l2[spread(line, cfg.slices)].fill(line, all, false, a, b);
    }
  }

  // ---- placeCta ----
  void placeCta(u64 si, u64 id, u64 start) {
    Sm& sm = sms[si];
    u64 ci = sm.ctas.size();
    Cta ct;
    for (u64 wi = 0; wi < nWarps; ++wi) {
      u64 base = sm.placed * nWarps;
      u64 slot = p.rotateCtaWarps && nWarps % smsps == 0 ? base + wi / smsps * smsps + (wi + sm.placed) % smsps
                 : p.rotateCtaWarps ? base + wi : wi;
      u64 q = slot % smsps;
      ct.warps.push_back(sm.slots.size());
      sm.bySmsp[q].push_back(sm.slots.size());
      Slot s;
      auto it = warpOf.find(id * nWarps + wi);
      s.trace = it != warpOf.end() ? it->second : nullptr;
      s.ctaId = id; s.warpIdx = wi; s.cta = ci; s.smsp = q; s.age = id * nWarps + wi; s.readyAt = start;
      if (!s.trace || s.trace->events.empty()) throw std::runtime_error("tsim: a warp with no recorded issue");
      sm.slots.push_back(std::move(s));
    }
    // Its reserved shared memory's starting words, where an mbarrier may already be (a CTA pair's).
    u64 rank = rankOf(id);
    if (rank < reserved.size())
      for (auto& [off, v] : reserved[rank]) {
        u64& w = smem[si].mbar[{ci, off & ~u64(7)}];
        w = (off & 4) ? (w & 0xFFFFFFFFull) | (v << 32) : (w & ~0xFFFFFFFFull) | v;
      }
    ct.live = nWarps; ct.id = id; ct.placedAt = start;
    sm.ctas.push_back(std::move(ct));
    if (sm.resident == 0) sm.activeSince = start;
    sm.resident += 1;
    sm.placed += 1;
    sm.lastStart = std::max(sm.lastStart, start);
    sm.next = std::min(sm.next, start);
  }

  // ---- readiness ----
  bool tensorBusy(const St& st, u64 si, u64 q, u64 t) const {
    u64 k = si * smsps + q;
    return k < st.au->gmma.size() && (u64)st.au->gmma[k].free > t;
  }
  bool lostCycle(const St& st, u64 si, u64 q, u64 t) const {
    u64 share = p.wgmmaIssueSharePermille;
    return share > 0 && (t + 1) * share / 1000 > t * share / 1000 && tensorBusy(st, si, q, t);
  }

  std::tuple<bool, u64, Stall> readiness(const St& st, u64 si, Sm& sm, u64 q, u64 i, Slot& s, u64 t) {
    if (s.readyAt > t) return {false, s.readyAt, s.why};
    const Event* e = s.current();
    if (!e) return {false, 0, s.why};
    const Static& in = ins(e->pc);
    u64 waitC = t;
    Stall why = Stall::wait;
    if (s.interlock && s.pw)
      for (Loc l : in.reads) {
        u64 at = s.pw->landing(l, pendingAt);
        if (at < pendingAt && at > waitC) { waitC = at; why = Stall::shortScoreboard; }
      }
    auto counterWhy = [&](int b) { return (s.sbMem >> b) & 1 ? Stall::longScoreboard : Stall::shortScoreboard; };
    for (int b = 0; b < 6; ++b)
      if ((in.wait >> b) & 1)
        for (u64 x : s.sb[b])
          if (x > waitC) { waitC = x; why = counterWhy(b); }
    if (in.isDepbar && in.depbarSb != 255) {
      int b = in.depbarSb;
      std::vector<u64> pend;
      for (u64 x : s.sb[b])
        if (x > t) pend.push_back(x);
      std::sort(pend.begin(), pend.end());
      u64 n = in.depbarN;
      if (pend.size() > n && pend[pend.size() - 1 - n] > waitC) { waitC = pend[pend.size() - 1 - n]; why = counterWhy(b); }
    }
    if (in.wgDepbar != 0xFFFFFFFFu) {
      u64 n = in.wgDepbar;
      u64 drain = n == 0 ? p.wgmmaWaitCycles : 0;
      std::vector<u64> pend;
      for (auto d : st.au->wgmmaPending(si, i, t >= drain ? t - drain : 0)) pend.push_back(d ? *d + drain : pendingAt);
      std::sort(pend.begin(), pend.end());
      if (pend.size() > n && pend[pend.size() - 1 - n] > waitC) { waitC = pend[pend.size() - 1 - n]; why = Stall::shortScoreboard; }
    }
    if (in.isBar) {
      u64 nx;
      u64 drained;
      if (s.lastMem > t) drained = s.lastMem;
      else if (!s.held.empty() || !smem[si].ordered(i)) drained = std::max(t + 1, memNextSm(si, nx) ? nx : t + 1);
      else drained = t;
      if (drained > waitC) { waitC = drained; why = Stall::barrier; }
    }
    // Engine.readiness: an EXIT every lane takes waits for the warp's requests to perform (ncu's drain).
    if (in.isExit && in.guard < 0) {
      u64 nx;
      u64 drained;
      if (s.lastMem > t) drained = s.lastMem;
      else if (!s.held.empty() || !s.mioHeld.empty() || !smem[si].ordered(i))
        drained = std::max(t + 1, memNextSm(si, nx) ? nx : t + 1);
      else drained = t;
      if (drained > waitC) { waitC = drained; why = Stall::fence; }
    }
    if (in.hasTiming) {
      u64 free = (u64)sm.pipes[q * pipeCount + in.pipe].free;
      if (free > waitC) { waitC = free; why = Stall::pipe; }
      bool full = in.bothQueues ? !smem[si].accepts(q, 0) || !smem[si].accepts(q, 1)
                                : !smem[si].accepts(q, in.sharedQueue ? 0 : 1);
      if (in.pipe == pipeLsu && full) {
        u64 nx;
        u64 nxt = std::max(t + 1, memNextSm(si, nx) ? nx : t + 1);
        if (nxt > waitC) { waitC = nxt; why = Stall::mio; }
      }
    }
    if ((u64)sm.rfRead[q].free > waitC) { waitC = (u64)sm.rfRead[q].free; why = Stall::regRead; }
    if (waitC <= t && lostCycle(st, si, q, t)) return {false, t + 1, Stall::dispatch};
    return {waitC <= t, waitC, why};
  }

  template <class Hit>
  u64 readCycles(const std::vector<uint16_t>& srcs, Hit hit) const {
    std::vector<u64> per(banks, 0);
    std::vector<u64> seen;
    for (u64 i = 0; i < srcs.size(); ++i) {
      u64 r = srcs[i];
      if (r != 255 && !hit(i) && std::find(seen.begin(), seen.end(), r) == seen.end()) {
        seen.push_back(r);
        per[r % banks] += 1;
      }
    }
    u64 ports = std::max<u64>(p.readPortsPerBank, 1), m = 0;
    for (u64 cnt : per) m = std::max(m, (cnt + ports - 1) / ports);
    return std::max<u64>(1, m);
  }

  u64 byAge(const std::vector<u64>& cands, const Sm& sm) const {
    auto older = [&](u64 a, u64 b) { return sm.slots[a].age < sm.slots[b].age; };
    auto staler = [&](u64 a, u64 b) {
      const Slot &x = sm.slots[a], &y = sm.slots[b];
      return x.issuedAt < y.issuedAt || (x.issuedAt == y.issuedAt && y.age < x.age);
    };
    u64 a = cands[0];
    for (u64 i : cands) {
      switch (p.issuePolicy) {
        case 0: if (older(i, a)) a = i; break;
        case 1: if (older(a, i)) a = i; break;
        default: if (staler(i, a)) a = i; break;
      }
    }
    return a;
  }

  static bool readsBehindLoad(const Slot& s, const Ev& ev) {
    if (ev.kind != Ev::mem) return false;
    for (u64 a : ev.after)
      if (s.inflight.count(a)) return true;
    return false;
  }

  // readsDone: a deferred request read its vector registers at t: its read counter's pending release is t
  // (NV.Core.Engine's `readsDone`).
  static void readsDone(Slot& s, int8_t bar, u64 t) {
    if (bar < 0) return;
    for (auto& x : s.sb[bar])
      if (x >= pendingAt) { x = t; break; }
    if (s.readyAt >= pendingAt) s.readyAt = t;
  }

  // toMemory: a memory event reaches the memory system at t.
  void toMemory(St& st, u64 t, u64 si, u64 slot, Slot& s, const Ev& ev) {
    Origin o{si, s.smsp, s.cta, slot};
    if (ev.kind == Ev::mem) {
      if (ev.readsPending && s.pr) {
        std::vector<Loc> vr;
        for (Loc l : ins(ev.pc).reads)
          if (isVector(l)) vr.push_back(l);
        s.pr->remove(vr);
      }
      if (ev.readsPending) readsDone(s, ev.readBar, t);
      u64 id = smem[si].issue(t, o, ev.req, ev.issued) * nSms + si;
      st.memWbs[id] = MemWb{si, slot, ev.bar, (u64)ev.pc, ev.load};
      const MReq& r = *ev.req;
      if (r.space == Space::global) (r.returns() ? st.c.globalLoads : st.c.globalStores) += 1;
      else if (r.space == Space::shared) (r.returns() ? st.c.sharedLoads : st.c.sharedStores) += 1;
    } else if (ev.kind == Ev::fence) {
      smem[si].fence(t, o, ev.cost, ev.hasDrain, ev.afterLoad, ev.afterAtomic, ev.floor, ev.smWide);
    }
  }

  // toAsync: an asynchronous event reaches the async units at t.
  void toAsync(St& st, u64 t, u64 si, u64 slot, Slot& s, const Ev& ev) {
    const Static& in = ins(ev.pc);
    readsDone(s, ev.readBar, t);
    if (s.pr) s.pr->remove(vectorRegs(in.reads));
    if (ev.op->kind == AsyncRec::mma) { s.PW().add(in.writes); s.PW().setMma(in.writes); }
    st.au->start(t, Origin{si, s.smsp, s.cta, slot}, ev.op, ev.pc, st.outs);
  }

  // tryAt: another test of the barrier `tw` tests, by the instruction at `pc`: its request as that instruction makes
  // it, a try_wait's held while the barrier is in the phase it waits past (hint "TRYWAIT"), a test_wait's not
  // (`NV.SASS.phaseChk`).
  Event tryAt(const Event& tw, u64 pc) const {
    Event ev = tw;
    ev.pc = (uint32_t)pc;
    if (tw.req) {
      auto r = std::make_shared<Req>(*tw.req);
      r->hint.erase(std::remove(r->hint.begin(), r->hint.end(), std::string("TRYWAIT")), r->hint.end());
      if (ins(pc).isTryWait) r->hint.insert(r->hint.begin(), "TRYWAIT");
      ev.req = std::move(r);
    }
    return ev;
  }

  // splice: warp s's barrier phase test (a try_wait or test_wait) answered `ans`. Where the recording's answer was the
  // other, the warp's path is made here through the spin loop (its branches on the wait's predicate, its sleeps, its
  // retries) until it meets the recording's again just after a completed test: a wait the timing holds until its
  // barrier completes is one wait where the recording, its warps interleaved without time, may have spun, its last
  // test a test_wait's (ptxas's own wait in `tcgen05.alloc.cta_group::2`: a try_wait, then `NANOSLEEP` and a
  // test_wait in a loop).
  void splice(Slot& s, bool ans) {
    const Event tw = s.lastTry;
    const auto& evs = s.trace->events;
    auto barrier = [](const Event& e) { return !e.req || e.req->lanes.empty() ? ~u64(0) : e.req->lanes[0].addr; };
    if (!s.lastTrySynth && ans == tw.tryWaitTrue) return;
    // A test_wait's answer reaches a warp that may have issued on past it (a try_wait holds its warp): the path is
    // made from the test, so only where the warp has not.
    if (!ins(tw.pc).isTryWait && s.lastIssue && *s.lastIssue != s.lastTryIssued)
      throw std::runtime_error("tsim: a test_wait at code index " + std::to_string(tw.pc) +
                               " answers otherwise than recorded after its warp issued past it");
    if (!s.lastTrySynth) {
      if (ans) {
        // The recording spun: it goes on after its wait's first completed test.
        size_t k = s.cur;
        while (k < evs.size() && !(evs[k].kind == Kind::mem && evs[k].tryWaitTrue && barrier(evs[k]) == barrier(tw) &&
                                   ins(evs[k].pc).isPhaseChk))
          ++k;
        if (k == evs.size()) throw std::runtime_error("tsim: a try_wait's spin the recording never completes");
        s.rejoinFrom = k + 1;
      } else s.rejoinFrom = s.cur;
    }
    Loc pred = 0xFFFF;
    for (Loc l : ins(tw.pc).writes)
      if (l >= 512 && l < 528) { pred = l; break; }
    std::deque<Event> out;
    u64 pc = tw.pc + 1;
    for (int step = 0; step < 64; ++step) {
      // The recording's next instance of this instruction: past recorded register work the made path already
      // issued (a spin taken out of line after `LDCU`/`UIADD3`s that ran before its branch), never past a recorded
      // memory, sync or async event.
      if (ans)
        for (size_t j = s.rejoinFrom; j < std::min(evs.size(), s.rejoinFrom + 64); ++j) {
          if (evs[j].pc == pc) {
            s.cur = j;
            s.synth = std::move(out);
            return;
          }
          if (evs[j].kind != Kind::next && evs[j].kind != Kind::reg) break;
        }
      if (pc >= code.size()) break;
      const Static& in = ins(pc);
      Event ev;
      ev.pc = (uint32_t)pc; ev.m = tw.m; ev.on = tw.m; ev.kind = Kind::next;
      if (in.braPlain && !in.predOperands && in.target != 0xFFFFFFFFu) {
        bool taken = true;
        if (in.guard >= 0) {
          if ((Loc)in.guard != pred) break;
          taken = ans != in.guardNeg;
        }
        ev.on = taken ? tw.m : 0;
        out.push_back(ev);
        pc = taken ? in.target : pc + 1;
        continue;
      }
      // A sleep, unguarded or guarded by the wait's predicate (`@!P0 NANOSLEEP`: only while the wait fails); its
      // length a recorded instance's.
      if (in.isSleep && (in.guard < 0 || (Loc)in.guard == pred)) {
        if (in.guard >= 0 && ans == in.guardNeg) ev.on = 0;
        for (auto& x : evs)
          if (x.pc == pc) { ev.sleepNs = x.sleepNs; break; }
        out.push_back(ev);
        pc += 1;
        continue;
      }
      // An instruction the wait's predicate turns off (`@!P0 SYNCS.PHASECHK…` after a wait that succeeded): issued,
      // doing nothing, as recorded instances of a guarded-off instruction issue.
      if (in.guard >= 0 && (Loc)in.guard == pred && ans == in.guardNeg) {
        ev.on = 0;
        out.push_back(ev);
        pc += 1;
        continue;
      }
      // An instruction a completed wait's predicate turns on whose recorded instance is the recording's own out-of-line
      // exit's (ptxas 13.4's spin in a cold tail that runs `CCTL.IVALL` before its branch back, beside `@P0 CCTL.IVALL`
      // on the straight path): that instance stands for it, and the rejoin passes it.
      // A cache control the wait's predicate turns on (`@P0 CCTL.IVALL` on the straight path, where ptxas 13.4's cold
      // tail runs it before its branch back): an issue that changes nothing the model holds (`NV.SASS.Sem`'s CCTL).
      if (in.guard >= 0 && (Loc)in.guard == pred && ans != in.guardNeg && in.opcode == "CCTL") {
        out.push_back(ev);
        pc += 1;
        continue;
      }
      // Another test of the barrier, unguarded or one the wait's predicate lets run (`@!P0 SYNCS.PHASECHK.TRANS64` after
      // a failed wait): a wait that failed tries again there.
      if (in.isPhaseChk && (in.guard < 0 || (Loc)in.guard == pred)) {
        if (ans) break;
        out.push_back(tryAt(tw, pc));
        s.cur = s.rejoinFrom;
        s.synth = std::move(out);
        return;
      }
      // Other unguarded work on the way (YIELD, a counter's IMAD): issued as recorded instances of it issue, a
      // register result if it writes one; the wait's predicate no longer stands once it is overwritten.
      static const std::set<std::string> stops = {"BRX", "JMP", "JMX", "CALL", "RET", "EXIT", "BAR", "SYNCS", "BSYNC",
                                                  "WARPSYNC", "BSSY", "BREAK", "MEMBAR", "FENCE", "ERRBAR"};
      if (in.hasTiming && in.pipe != pipeLsu && in.guard < 0 && !stops.count(in.opcode)) {
        ev.kind = in.writes.empty() ? Kind::next : Kind::reg;
        for (Loc l : in.writes)
          if (l == pred) pred = 0xFFFF;
        out.push_back(ev);
        pc += 1;
        continue;
      }
      // An unguarded constant load on the way (`LDCU.64 UR4, c[0x0][0x380]` between the wait and its branch): no
      // memory request, so a recorded instance of it stands for it (its kind and indexed constant line).
      if (in.hasTiming && in.guard < 0 && (in.opcode == "LDC" || in.opcode == "LDCU" || in.opcode == "ULDC")) {
        const Event* r = nullptr;
        for (auto& x : evs)
          if (x.pc == pc && x.kind != Kind::mem) { r = &x; break; }
        if (r == nullptr) break;
        ev.kind = r->kind;
        ev.constLine = r->constLine;
        for (Loc l : in.writes)
          if (l == pred) pred = 0xFFFF;
        out.push_back(ev);
        pc += 1;
        continue;
      }
      break;
    }
    // The way from the wait, each instruction's form, guard (its predicate's index, ! when negated) and target.
    std::string way;
    // The path made so far, and the recording's next instructions where it would rejoin.
    auto desc = [&]() {
      auto at = [&](u64 q) { return std::to_string(q) + ":" + ins(q).form; };
      std::string d = "; made";
      for (auto& e : out) d += " " + at(e.pc);
      d += "; recorded from " + std::to_string(s.rejoinFrom) + ":";
      for (size_t j = s.rejoinFrom; j < std::min(evs.size(), s.rejoinFrom + 8); ++j) d += " " + at(evs[j].pc);
      return d;
    };
    for (u64 q = tw.pc; q < std::min<u64>(code.size(), pc + 4); ++q) {
      const Static& x = ins(q);
      way += " " + std::to_string(q) + ":" + (x.guard >= 0 ? std::string(x.guardNeg ? "@!" : "@") + std::to_string(x.guard) + " " : "") +
             x.form + (x.target != 0xFFFFFFFFu ? "->" + std::to_string(x.target) : "");
    }
    throw std::runtime_error("tsim: a try_wait's spin at code index " + std::to_string(tw.pc) +
                             " leaves the recorded path at " + std::to_string(pc) + " (wait predicate " +
                             std::to_string(pred) + ", answered " + (ans ? "true" : "false") + "):" + way + desc());
  }

  // ---- pass: one step of SM `focus` before `stop` ----
  bool pass(u64 focus, u64 stop, St& st) {
    u64 t = st.t;
    std::optional<u64> tn;
    auto lower = [&](u64 x) { tn = tn ? std::min(*tn, x) : x; };
    u64 k;
    if (st.wbs.minKey(k)) lower(k);
    if (memNextSm(focus, k)) lower(k);
    if (!st.outs.empty()) lower(t);
    if (sms[focus].resident > 0) lower(sms[focus].next);
    if (!tn || *tn >= stop) return false;
    if (*tn >= t + never) throw std::runtime_error("deadlock at cycle " + std::to_string(t));
    t = std::max(t, *tn);
    st.t = t;
    // Writebacks due.
    size_t bound = st.wbs.size();
    for (size_t n = 0; n < bound; ++n) {
      u64 at;
      if (!st.wbs.minKey(at) || at > t) break;
      Wb d = st.wbs.pop();
      Sm& sm = sms[d.sm];
      Slot& s = sm.slots[d.slot];
      switch (d.ev.kind) {
        case Ev::late: {
          Ev w;
          w.kind = Ev::wb; w.pc = d.ev.pc;
          st.wbs.push(d.ev.at, Wb{d.sm, d.slot, std::move(w)});
          break;
        }
        case Ev::wb:
          if (d.ev.pc >= 0 && s.pw) s.pw->remove(ins(d.ev.pc).writes);
          s.settle();
          break;
        case Ev::mem: case Ev::fence:
          if (!s.held.empty() || readsBehindLoad(s, d.ev)) s.held.push_back(std::move(d.ev));
          else {
            toMemory(st, t, d.sm, d.slot, s, d.ev);
            s.settle();
            // Its read counter released now (`readsDone`): the SM looks at its warps again now.
            if (d.ev.readsPending && d.ev.readBar >= 0) sm.next = std::min(sm.next, t);
          }
          break;
        case Ev::commit: {
          auto released = st.au->commit(t, d.sm, d.slot, d.ev.group, d.ev.bar, d.ev.onRead);
          if (d.ev.bar >= 0 && released)
            st.outs.push_back(async::Out{async::Out::release, d.sm, d.slot, std::max(t, *released), 0, d.ev.bar});
          break;
        }
        case Ev::async:
          if (!s.held.empty()) s.held.push_back(std::move(d.ev));
          else {
            toAsync(st, t, d.sm, d.slot, s, d.ev);
            if (d.ev.readBar >= 0) sm.next = std::min(sm.next, t);
          }
          break;
      }
    }
    // Memory deliveries due.
    for (auto& d : st.au->deliver(advanceSm(focus, t), st.outs)) {
      const Origin& o = d.origin;
      Sm& sm = sms[o.sm];
      auto cr = sm.codeReqs.find(d.id);
      if (cr != sm.codeReqs.end()) {
        u64 line = cr->second;
        u64 r = refill(sm.code, line, sm.code.size(), d.at, epoch, sm.codeShared);
        for (auto& w : sm.slots)
          if (w.why == Stall::fetch && w.readyAt >= pendingAt) w.readyAt = r;
        sm.codeReady[line] = r;
        if (sm.code.size() >= 2) sm.codeRefills += 1;
        sm.codeReqs.erase(cr);
        sm.next = std::min(sm.next, r);
        continue;
      }
      Slot& s = sm.slots[o.slot];
      if (d.fence) {
        if (s.fenceCopies.empty()) {
          s.atFence = false;
          s.readyAt = std::max(s.readyAt, d.at);
        } else {
          auto past = st.au->fenceWait(o.sm, o.slot, s.fenceCopies, d.at);
          s.fenceCopies.clear();
          if (past) { s.atFence = false; s.readyAt = std::max(s.readyAt, *past); }
        }
      } else if (auto mi = st.memWbs.find(d.id); mi != st.memWbs.end()) {
        MemWb mw = mi->second;
        st.memWbs.erase(mi);
        const Static& in = ins(mw.pc);
        // A barrier phase test's answer: a try_wait's resumes the warp it held; either takes the path the answer does.
        if (in.isPhaseChk && (s.atTryWait || !in.isTryWait)) {
          if (in.isTryWait) {
            s.atTryWait = false;
            s.readyAt = std::max(s.readyAt, d.at);
          }
          if (d.answer >= 0) splice(s, d.answer == 1);
        }
        if (s.pw) s.pw->remove(in.writes);
        s.inflight.erase(mw.load);
        s.sharedLoads.erase(mw.load);
        while (!s.mioHeld.empty()) {
          bool waiting = false;
          for (u64 x : s.mioHeld.front().loads)
            if (s.inflight.count(x)) { waiting = true; break; }
          if (waiting) break;
          auto h = std::move(s.mioHeld.front());
          s.mioHeld.pop_front();
          u64 at = std::max(h.due, d.at + 1);
          st.wbs.push(at, Wb{o.sm, o.slot, h.ev});
          if (h.bar >= 0) {
            auto& v = s.sb[h.bar];
            for (auto& x : v)
              if (x >= pendingAt) { x = at; break; }
            if (s.readyAt >= pendingAt) s.readyAt = at;
          }
        }
        while (!s.held.empty() && !readsBehindLoad(s, s.held.front())) {
          Ev ev = std::move(s.held.front());
          s.held.pop_front();
          if (ev.kind == Ev::async) toAsync(st, t, o.sm, o.slot, s, ev);
          else toMemory(st, t, o.sm, o.slot, s, ev);
        }
        if (mw.bar >= 0) {
          auto& v = s.sb[mw.bar];
          for (auto& x : v)
            if (x >= pendingAt) { x = d.at; break; }
          if (s.readyAt >= pendingAt) s.readyAt = d.at;
        }
      }
      s.settle();
      sm.next = std::min(sm.next, d.at);
      st.c.cycles = std::max(st.c.cycles, d.at + 1);
    }
    // What the async units' progress asks of the warps.
    for (auto& o : st.outs) {
      Sm& osm = sms[o.sm];
      Slot& w = osm.slots[o.slot];
      switch (o.kind) {
        case async::Out::wb: {
          Ev e;
          e.kind = Ev::wb; e.pc = (long)o.pc;
          st.wbs.push(o.at, Wb{o.sm, o.slot, std::move(e)});
          break;
        }
        case async::Out::release: {
          for (auto& x : w.sb[o.bar])
            if (x >= pendingAt) { x = o.at; break; }
          if (w.readyAt >= pendingAt) w.readyAt = o.at;
          osm.next = std::min(osm.next, o.at);
          break;
        }
        case async::Out::fenceDone:
          w.atFence = false;
          w.readyAt = std::max(w.readyAt, o.at);
          osm.next = std::min(osm.next, o.at);
          break;
        case async::Out::wake:
          if (w.readyAt >= pendingAt) w.readyAt = o.at;
          osm.next = std::min(osm.next, o.at);
          break;
      }
    }
    st.outs.clear();
    // Issue.
    u64 si = focus;
    Sm& sm = sms[si];
    if (sm.resident == 0 || sm.next > t) return true;
    bool issued = false;
    u64 wake = t + never;
    for (u64 q = 0; q < smsps; ++q) {
      if (sm.smspHold[q] > t) { wake = std::min(wake, sm.smspHold[q]); continue; }
      std::vector<u64>& cands = candsBuf;
      cands.clear();
      for (u64 i : sm.bySmsp[q]) {
        Slot& s = sm.slots[i];
        if (s.atBar >= 0 || s.atFence || s.atTryWait || s.atClusterWait || s.readyAt > t) {
          if (s.atBar < 0 && !s.atFence && !s.atTryWait && !s.atClusterWait) wake = std::min(wake, s.readyAt);
          continue;
        }
        if (const Event* e = s.current()) {
          u64 line = (codeBase + ins(e->pc).byteOffset) / lineBytes;
          if (!s.codeLine || *s.codeLine != line) {
            for (u64 ahead = 0; ahead <= prefetch; ++ahead) {
              u64 l = line + ahead;
              if (l >= codeLines) break;
              if (sm.codeReady.count(l) || (sm.code.empty() ? true : sm.code[0].lines.count(l) > 0)) continue;
              long jdx = -1;
              for (size_t x = 0; x < sm.code.size(); ++x)
                if (sm.code[x].lines.count(l)) { jdx = (long)x; break; }
              if (jdx >= 0) {
                u64 levels = sm.code.size();
                u64 r = refill(sm.code, l, (u64)jdx, t, epoch, sm.codeShared);
                sm.codeReady[l] = r;
                if ((u64)jdx + 1 == levels && jdx >= 1) sm.codeRefills += 1;
              } else {
                u64 id = smem[si].issueCode(t, Origin{si, q, s.cta, i}, l * lineBytes) * nSms + si;
                sm.codeReady[l] = pendingAt;
                sm.codeReqs[id] = l;
              }
            }
            auto cr = sm.codeReady.find(line);
            u64 ready = cr != sm.codeReady.end() ? cr->second : t;
            if (ready > t) {
              wake = std::min(wake, ready);
              s.readyAt = ready;
              if (profiling) profMark(st, s, t, Stall::fetch);
              s.why = Stall::fetch;
              continue;
            }
            if (!sm.code.empty()) sm.code[0].touch(line, epoch + t);
            sm.codeReady.erase(line);
            s.codeLine = line;
          }
        }
        if (const Event* e = s.current()) {
          const Static& in = ins(e->pc);
          u64 late = t;
          std::vector<std::pair<u64, u64>>& refs = refsBuf;
          refs.clear();
          for (auto& r : in.constRefs) refs.push_back({r.first, r.second});
          if (in.constIndexedBank >= 0) refs.push_back({(u64)in.constIndexedBank, e->constLine});
          for (auto& key : refs) {
            auto rd = sm.constReady.find(key);
            if (rd != sm.constReady.end()) late = std::max(late, rd->second);
            else if (sm.constLines.count(key)) sm.constLines[key] = t;
            else {
              u64 r = t + (p.constMissCycles * sm.constShared + 999) / 1000;
              sm.constReady[key] = r;
              sm.constMisses += 1;
              sm.smspHold[q] = t + p.constMissSwitchCycles;
              late = std::max(late, r);
            }
          }
          if (late > t) {
            wake = std::min(wake, late);
            s.readyAt = late;
            if (profiling) profMark(st, s, t, Stall::fetch);
            s.why = Stall::fetch;
            continue;
          }
          for (auto& key : refs) {
            if (!sm.constReady.count(key)) continue;
            if (sm.constLines.size() >= constCapacity) {
              bool any = false;
              std::pair<u64, u64> bk;
              u64 bu = 0;
              for (auto& [kk, u] : sm.constLines)
                if (!any || u < bu || (u == bu && kk < bk)) { any = true; bk = kk; bu = u; }
              if (any) sm.constLines.erase(bk);
            }
            sm.constLines[key] = t;
            sm.constReady.erase(key);
          }
        }
        auto [ok, at, why] = readiness(st, si, sm, q, i, s, t);
        if (ok) cands.push_back(i);
        else if (at > t) {
          if (profiling) profMark(st, s, t, why);
          wake = std::min(wake, at);
          if (at > s.readyAt) {
            s.readyAt = at;
            if (why == Stall::dispatch) s.lost += 1;
            else s.why = why;
          }
        }
      }
      if (cands.empty()) continue;
      u64 pick;
      if (p.issuePolicy == 2) pick = byAge(cands, sm);
      else if (sm.last[q] && std::find(cands.begin(), cands.end(), *sm.last[q]) != cands.end() &&
               sm.slots[*sm.last[q]].why != Stall::mio)
        pick = *sm.last[q];
      else pick = byAge(cands, sm);
      for (u64 i : cands)
        if (i != pick) {
          if (profiling) profMark(st, sm.slots[i], t, Stall::notSelected);
          sm.slots[i].why = Stall::notSelected;
        }
      issue(st, si, sm, q, pick, t);
      issued = true;
    }
    sm.next = issued ? t + 1 : wake;
    return true;
  }

  // The cycles since the warp was last looked at go to the reason found then, at the instruction it waits to issue;
  // `why` holds from `t` on.
  void profMark(St& st, Slot& s, u64 t, Stall why) {
    if (!s.profStarted) {
      s.profStarted = true;
      s.profSince = t;
    } else if (t > s.profSince) {
      u64 at = s.synth.empty() ? s.trace->events[s.cur].pc : s.synth.front().pc;
      if (st.stallAt.size() <= at) st.stallAt.resize(code.size(), {});
      st.stallAt[at][(int)(s.profFromWhy ? s.why : s.profWhy)] += t - s.profSince;
      s.profSince = t;
    }
    s.profWhy = why;
    s.profFromWhy = false;
  }

  std::vector<Loc> vectorRegs(const std::vector<Loc>& ls) const {
    std::vector<Loc> v;
    for (Loc l : ls)
      if (isVector(l)) v.push_back(l);
    return v;
  }

  void issue(St& st, u64 si, Sm& sm, u64 q, u64 pick, u64 t) {
    Slot& s = sm.slots[pick];
    Stall heldWhy = s.why;
    if (s.lastIssue && t > *s.lastIssue + 1) {
      u64 gap = t - *s.lastIssue - 1;
      u64 lost = std::min(s.lost, gap);
      st.c.stalls[(int)heldWhy] += gap - lost;
      st.c.stalls[(int)Stall::dispatch] += lost;
    }
    if (profiling) {
      profMark(st, s, t, Stall::wait);
      s.profSince = t + 1;
      // What issuing it leaves the warp waiting on (a barrier, a fence, its pipe, a sleep) is `why` once it has
      // issued: the next look takes it from there.
      s.profFromWhy = true;
    }
    s.lastIssue = t; s.why = Stall::wait; s.lost = 0;
    // The event issued: the next made one, else the recording's next.
    bool synthetic = !s.synth.empty();
    const Event* ep;
    if (synthetic) {
      s.synthIssued.push_back(std::move(s.synth.front()));
      s.synth.pop_front();
      ep = &s.synthIssued.back();
    } else ep = &s.trace->events[s.cur++];
    const Event& e = *ep;
    u64 pc = e.pc;
    const Static& in = ins(pc);
    if (st.issuedAt.size() <= pc) st.issuedAt.resize(code.size(), 0);
    st.issuedAt[pc] += 1;
    if (in.clockRead && e.on) st.clockReads.push_back({s.ctaId, s.warpIdx, pc, t, in.clockRead});
    if (!in.hasTiming) throw std::runtime_error(in.opcode + " at pc " + std::to_string(in.byteOffset) + ": no timing class");
    u64 latency = in.latency, interval = in.interval;
    bool holds = in.holds;
    if (in.constIndexedBank >= 0) {
      std::pair<u64, u64> key{(u64)in.constIndexedBank, e.constLine};
      auto it = sm.constIndexedLast.find(q);
      bool same = it != sm.constIndexedLast.end() && it->second == key;
      sm.constIndexedLast[q] = key;
      if (same) { holds = false; latency = std::max<u64>(1, in.stall); }
    }
    uint32_t on = e.on;
    bool isMem = e.kind == Kind::mem;
    bool isAsync = e.kind == Kind::async;
    bool viaMio = isMem || isAsync;
    bool shfl = in.isShfl && in.lateRead == 0;
    std::vector<u64> behindShared;
    if (shfl)
      for (u64 x : s.sharedLoads)
        if (s.inflight.count(x)) behindShared.push_back(x);
    std::sort(behindShared.begin(), behindShared.end());
    u64 shflLands = shfl ? std::max(t + latency, s.lastMem + 1) : t + latency;
    u64 lands = e.kind == Kind::reg ? (behindShared.empty() ? shflLands : pendingAt) : pendingAt;
    Pending& pw = s.PW();
    Pending& pr = s.PR();
    auto chained = [&](Loc l) { return isAsync && pw.isMma(l); };
    auto waw = [&](Loc l) { return pw.hasFor(on, l) && lands < pw.landing(l, pendingAt) && !chained(l); };
    auto behindLoad = [&](Loc l) {
      if (!(isMem && in.rbar >= 0 && isVector(l))) return false;
      auto it = s.loadOf.find(l);
      return it != s.loadOf.end() && s.inflight.count(it->second) > 0;
    };
    auto raw = [&](Loc l) {
      return pw.hasFor(on, l) && !chained(l) && !behindLoad(l) &&
             !(in.lateRead > 0 && pw.landing(l, pendingAt) <= t + in.lateRead);
    };
    bool guardEarly = false;
    if (in.guard >= 0) {
      auto it = s.guardAt.find((Loc)in.guard);
      guardEarly = it != s.guardAt.end() && it->second > t;
    }
    bool clash = false;
    for (Loc l : in.reads) clash = clash || raw(l);
    for (Loc l : in.sets) clash = clash || raw(l);
    for (Loc l : in.writes) clash = clash || waw(l);
    if (!viaMio && !shfl) {
      for (Loc l : in.writes) clash = clash || pr.hasFor(on, l);
      for (Loc l : in.sets) clash = clash || pr.hasFor(on, l);
    }
    clash = clash || guardEarly;
    if (clash) st.c.hazards += 1;
    pw.landsBy(in.writes, lands, pc);
    pr.markBy(in.reads, pc);
    if (in.guardLatency > 0)
      for (Loc l : in.writes)
        if (l >= 512 && l < 528) s.guardAt[l] = t + in.guardLatency;
    int8_t commitBar = -1;
    u64 commitAt = 0;
    bool readsLater = false;  // a request reading its sources when it reaches memory (NV.Core.Engine's `readsLater`)
    switch (e.kind) {
      case Kind::next: break;
      case Kind::reg: {
        Ev w;
        w.kind = Ev::wb; w.pc = (long)pc;
        if (!behindShared.empty()) s.mioHeld.push_back({behindShared, t + latency, w, in.wbar});
        else if (in.lateRead == 0) st.wbs.push(shflLands, Wb{si, pick, std::move(w)});
        else {
          Ev lt;
          lt.kind = Ev::late; lt.pc = (long)pc; lt.at = t + latency;
          st.wbs.push(t + in.lateRead, Wb{si, pick, std::move(lt)});
        }
        pw.add(in.writes, on);
        break;
      }
      case Kind::mem: {
        u64 rr = in.readRelease == 0 ? p.readRelease : in.readRelease;
        u64 at = std::max(t + rr, s.lastMem);
        auto req = std::make_shared<MReq>(MReq::of(*e.req));
        smem[si].reserve(q, SmMem::queueOf(req->space));
        std::vector<u64> after;
        for (Loc l : vectorRegs(in.reads)) {
          auto it = s.loadOf.find(l);
          if (it != s.loadOf.end() && s.inflight.count(it->second)) after.push_back(it->second);
        }
        u64 load = in.writes.empty() ? 0 : s.loads;
        if (load != 0) {
          s.loads = load + 1;
          s.inflight.insert(load);
          for (Loc l : in.writes) s.loadOf[l] = load;
          if (in.isLdsLike) s.sharedLoads.insert(load);
        }
        Ev m;
        m.kind = Ev::mem; m.req = req; m.bar = in.wbar; m.issued = t; m.pc = (long)pc; m.load = load; m.after = after;
        m.readsPending = in.rbar >= 0;
        m.readBar = in.rbar;
        st.wbs.push(at, Wb{si, pick, std::move(m)});
        s.lastMem = at;
        if (in.rbar >= 0) readsLater = true;
        if (in.rbar >= 0) pr.add(vectorRegs(in.reads), on);
        pw.add(in.writes, on);
        if (req->space == Space::global && !s.accessed) { s.accessed = true; s.firstAccessUnfenced = true; }
        if (in.isTryWait) { s.atTryWait = true; s.why = Stall::longScoreboard; }
        break;
      }
      case Kind::sync: case Kind::collect: {
        switch (e.sync) {
          case SyncKind::bar: {
            Cta& ct = sm.ctas[s.cta];
            u64 id = e.barId;
            u64 expected = e.barCount ? (e.barCount + 31) / 32 : 0;
            bool arrive = e.kind == Kind::sync && e.arrive;
            u64 reach = t + (arrive ? p.barArriveCycles : 0);
            u64 slot = (u64)sm.barPort.reserve(reach, p.barrierArrivalCycles);
            u64 counted = slot + p.barrierArrivalCycles;
            ct.arrived[id] += 1;
            ct.expected[id] = expected;
            ct.lastArrival[id] = counted;
            if (e.kind == Kind::collect) {
              ct.red[id] = true;
              ct.redWaiters[id].push_back({pick, pc});
              s.atBar = (long)id;
              s.why = Stall::barrier;
              pw.add(in.writes, on);
            } else {
              s.atBar = arrive ? -1 : (long)id;
              s.why = arrive ? Stall::wait : Stall::barrier;
            }
            break;
          }
          case SyncKind::fence: case SyncKind::proxyFence: case SyncKind::aliasFence: {
            const std::string& form = in.form;
            auto fc = p.fenceCycles.find(form);
            u64 own = fc != p.fenceCycles.end() ? fc->second : 0;
            auto fd = p.fenceDrainCycles.find(form);
            auto fa = p.fenceAfterAccessCycles.find(form);
            Ev f;
            f.kind = Ev::fence; f.cost = own;
            f.hasDrain = fd != p.fenceDrainCycles.end();
            if (f.hasDrain) { f.afterLoad = fd->second.first; f.afterAtomic = fd->second.second; }
            f.floor = s.firstAccessUnfenced && fa != p.fenceAfterAccessCycles.end() ? fa->second : 0;
            f.smWide = gpuFence(form);
            st.wbs.push(std::max(t, s.lastMem), Wb{si, pick, std::move(f)});
            s.atFence = true;
            s.why = Stall::fence;
            if (gpuFence(form))
              s.fenceCopies = st.au->pendingCopies(si, s.cta);
            s.firstAccessUnfenced = s.firstAccessUnfenced && fa == p.fenceAfterAccessCycles.end();
            break;
          }
          case SyncKind::asyncWait: break;
          case SyncKind::asyncCommit: {
            int8_t bar = in.wbar >= 0 ? in.wbar : in.rbar;
            bool onRead = in.wbar < 0 && in.rbar >= 0;
            if (s.lastMem > t) {
              Ev c;
              c.kind = Ev::commit; c.group = (uint8_t)e.group; c.bar = bar; c.onRead = onRead;
              st.wbs.push(s.lastMem, Wb{si, pick, std::move(c)});
              if (bar >= 0) { commitBar = bar; commitAt = pendingAt; }
            } else {
              auto released = st.au->commit(t, si, pick, (uint8_t)e.group, bar, onRead);
              if (bar >= 0) { commitBar = bar; commitAt = released ? std::max(t + 1, *released) : pendingAt; }
            }
            break;
          }
          case SyncKind::clusterArrive: {
            u64 cid = clusterOfId(s.ctaId);
            s.clusterPhase = phases[cid];
            s.clusterArrived = true;
            st.clusterLog.push_back({cid, t, 1});
            break;
          }
          case SyncKind::clusterWait: {
            bool done = phases[clusterOfId(s.ctaId)] > s.clusterPhase;
            s.atClusterWait = !done;
            s.why = done ? Stall::wait : Stall::barrier;
            break;
          }
          default: break;
        }
        break;
      }
      case Kind::async: {
        const AsyncRec* x = e.async.get();
        if (in.isUtcbar) s.lastMem = std::max(s.lastMem, t + p.commitCycles);
        Ev a;
        a.kind = Ev::async; a.op = x; a.pc = (long)pc;
        if (in.isArrives && (s.lastMem > t || !s.held.empty())) {
          a.readBar = in.rbar;
          readsLater = in.rbar >= 0;
          st.wbs.push(std::max(t, s.lastMem), Wb{si, pick, std::move(a)});
          pr.add(vectorRegs(in.reads), on);
        } else if (in.rbar >= 0) {
          u64 rr = in.readRelease == 0 ? p.readRelease : in.readRelease;
          u64 at = std::max(t + rr, s.lastMem);
          a.readBar = in.rbar;
          st.wbs.push(at, Wb{si, pick, std::move(a)});
          s.lastMem = at;
          readsLater = true;
          pr.add(vectorRegs(in.reads), on);
        } else {
          st.au->start(t, Origin{si, q, s.cta, pick}, x, pc, st.outs);
          if (x->kind == AsyncRec::mma) { pw.add(in.writes, on); pw.setMma(in.writes); }
        }
        break;
      }
      case Kind::exit: s.live = false; break;
      default: break;
    }
    // A counter gaining an event drops its released ones.
    if (in.wbar >= 0) {
      u64 release = isMem || !behindShared.empty() ? pendingAt : std::max(t + std::max<u64>(latency, 1), shflLands);
      if (commitBar == in.wbar) release = commitAt;
      auto& v = s.sb[in.wbar];
      v.erase(std::remove_if(v.begin(), v.end(), [t](u64 x) { return x <= t; }), v.end());
      v.push_back(release);
      if (isMem) s.sbMem |= u64(1) << in.wbar;
      else s.sbMem &= ~(u64(1) << in.wbar);
    }
    if (in.rbar >= 0) {
      u64 rr = in.readRelease == 0 ? p.readRelease : in.readRelease;
      // A deferred read's when the request reads its sources (`readsDone`, NV.Core.Engine's).
      u64 release = readsLater ? pendingAt : t + rr;
      // A commit's counter on read alone is the commit's release (NV.Core.Engine's `commitBar`).
      if (commitBar == in.rbar && in.wbar != in.rbar) release = commitAt;
      auto& v = s.sb[in.rbar];
      v.erase(std::remove_if(v.begin(), v.end(), [t](u64 x) { return x <= t; }), v.end());
      v.push_back(release);
    }
    if (e.kind == Kind::mem && in.isPhaseChk) {
      s.lastTry = e;
      s.lastTrySynth = synthetic;
      s.lastTryIssued = t;
    }
    bool indirect = in.isIndirect;
    u64 redirect = 0;
    const Event* nx = s.live ? s.current() : nullptr;
    if (nx) {
      u64 next = nx->pc;
      if (next == pc + 1 || !in.isTransfer) redirect = 0;
      else if (indirect && (!s.indirectLast.count(pc) || s.indirectLast[pc] != next)) redirect = p.indirectMissCycles;
      else if (next > pc) redirect = std::min<u64>(next - pc - 1, p.forwardBranchCycles);
      else redirect = p.takenBranchCycles;
      if (indirect) s.indirectLast[pc] = next;
    }
    u64 hold = std::max<u64>(in.yield ? std::max<u64>(in.stall, 2) : std::max<u64>(in.stall, 1), holds ? latency : 0) +
               redirect + (in.isErrbar ? p.errbarCycles : 0);
    s.readyAt = std::max(s.readyAt, t + hold);
    s.live = s.live && !s.done();
    s.interlock = in.stall == 0 && p.stallZeroInterlocks;
    u64 queue = p.wgmmaQueueCycles;
    if (queue > 0 && in.pipe == 8) {
      u64 k = si * smsps + q;
      u64 free = k < st.au->gmma.size() ? (u64)st.au->gmma[k].free : 0;
      if (free > t + queue) { s.readyAt = std::max(s.readyAt, free - queue); s.why = Stall::pipe; }
    }
    if (in.isSleep && !in.sleepSyncs && e.on != 0) {
      u64 sleep = std::min<u64>(e.sleepNs, 1000000) * p.clockMHz / 1000;
      if (sleep > hold) { s.readyAt = std::max(s.readyAt, t + sleep); s.why = Stall::sleeping; }
    }
    u64 ci = s.cta;
    bool exited = !s.live;
    // Register-file reads and the reuse cache.
    const auto& srcs = in.sources;
    auto& cache = sm.reuse[q];
    auto atI = [&](u64 i) { return (srcs[i] % banks) * rslots + i; };
    auto hit = [&](u64 i) {
      return i < rslots && cache[atI(i)] && cache[atI(i)]->first == pick && cache[atI(i)]->second == srcs[i];
    };
    if (in.wbar < 0) {
      u64 rc = readCycles(srcs, hit);
      sm.rfRead[q].reserve(t, rc);
    }
    if (!srcs.empty())
      for (u64 i = 0; i < std::min<u64>(srcs.size(), rslots); ++i)
        if (srcs[i] != 255) {
          if ((in.reuse >> i) & 1) cache[atI(i)] = std::make_pair(pick, (u64)srcs[i]);
          else cache[atI(i)].reset();
        }
    u64 share = p.wgmmaPipeSharePermille;
    if (share > 0 && in.pipe != 8 && tensorBusy(st, si, q, t)) {
      u64 den = 1000 - share;
      u64 b = interval * share + sm.stealCarry[q];
      sm.stealCarry[q] = b % den;
      interval += b / den;
    }
    s.settle();
    s.issuedAt = t;
    sm.pipes[q * pipeCount + in.pipe].reserve(t, interval);
    sm.pipeWork[q * pipeCount + in.pipe] += interval;
    sm.issued[q] += 1;
    if (in.yield) sm.last[q].reset();
    else sm.last[q] = pick;
    u64 rate = p.fetchPerKCycle;
    if (0 < rate && rate < 1000) {
      u64 due = std::max(sm.fetchAt[q], t * 1000) + 1000000 / rate;
      sm.fetchAt[q] = due;
      sm.smspHold[q] = std::max(sm.smspHold[q], due / 1000);
    }
    st.c.instExecuted += 1;
    if (exited) {
      u64 cid = clusterOfId(s.ctaId);
      st.clusterLog.push_back({cid, t, s.clusterArrived && s.clusterPhase == phases[cid] ? -1 : 0});
      auto& bq = sm.bySmsp[q];
      bq.erase(std::remove(bq.begin(), bq.end(), pick), bq.end());
      Cta& ct = sm.ctas[ci];
      ct.live -= 1;
      if (ct.live == 0) {
        if (sm.resident == 1) sm.activeCycles += (t + 1) - std::min(t + 1, sm.activeSince);
        sm.resident -= 1;
        sm.lastExit = std::max(sm.lastExit, t + 1);
        st.doneCtas += 1;
        st.exited.push_back(ci);
        st.c.cycles = std::max(st.c.cycles, t + 1);
        if (!st.reserved.empty()) {
          u64 id = st.reserved.front();
          st.reserved.erase(st.reserved.begin());
          u64 nci = sm.ctas.size();
          placeCta(si, id, t + p.ctaDispatchLater + p.ctaRelaunchCycles);
          st.placed.push_back({si, nci});
        }
      }
    }
    // A barrier whose expected warps have all arrived releases its waiters.
    Cta& ct = sm.ctas[ci];
    bool moved = exited || in.isBar || in.isWarpgroup;
    for (u64 id = 0; id < (moved ? ctaBarriers : 0); ++id) {
      u64 expected = ct.expected[id] == 0 ? ct.live : ct.expected[id];
      if (ct.arrived[id] > 0 && ct.arrived[id] >= expected) {
        u64 release = ct.lastArrival[id] + p.barrierCycles;
        if (ct.red[id]) {
          for (auto& [slot, wpc] : ct.redWaiters[id]) {
            Ev w;
            w.kind = Ev::wb; w.pc = (long)wpc;
            st.wbs.push(release, Wb{si, slot, std::move(w)});
          }
          ct.red[id] = false;
          ct.redWaiters[id].clear();
        }
        for (u64 i : ct.warps) {
          Slot& w = sm.slots[i];
          if (w.atBar == (long)id) { w.atBar = -1; w.readyAt = release; }
        }
        ct.arrived[id] = 0;
        ct.gen[id] += 1;
      }
    }
  }

  // Buffers the scheduler reuses every cycle.
  static thread_local std::vector<u64> candsBuf;
  static thread_local std::vector<std::pair<u64, u64>> refsBuf;

  // Phase A: each SM to the quantum's end, on the pool's threads.
  void phaseA(u64 stop) {
    parallelFor(nSms, [&](u64 i) {
      while (pass(i, stop, runs[i])) {
      }
    });
  }

  // ---- runOnWith ----
  // Wall time in phase A and the quanta run (`TSIM_PROFILE`).
  double phaseASec = 0;
  u64 quanta = 0;
  // Whether each instruction's stalls are kept (`stallAt`).
  bool profiling = getenv("TSIM_PROFILE") != nullptr;

  Counters run(Machine& machine, bool fresh) {
    if (fresh) machine = Machine::fresh(p, lineBytes);
    epoch = machine.clock;
    u64 ctaCount = gx * gy * gz;
    bool clustered = csize > 1;
    for (auto& s : code) clustered = clustered || s.opcode.rfind("UCGABAR", 0) == 0;
    std::vector<u64> gpcSize = p.gpcSMs, gpcStart;
    u64 acc = 0;
    for (u64 n : gpcSize) { gpcStart.push_back(acc); acc += n; }
    auto gpcOf = [&](u64 i) -> u64 {
      for (u64 g = 0; g < gpcSize.size(); ++g)
        if (gpcStart[g] <= i && i < gpcStart[g] + gpcSize[g]) return g;
      return i;
    };
    l2 = std::make_unique<L2Mem>(cfg, machine.l2);
    smem.clear();
    for (u64 i = 0; i < nSms; ++i) {
      smem.emplace_back(cfg, i);
      smem.back().localBytes = localBytes;
      smem.back().dir = &dir;
    }
    std::vector<ClusterBar> clusterBars(ctaCount / csize);
    phases.assign(clusterBars.size(), 0);
    std::vector<std::tuple<u64, u64, u64>> releases;
    std::vector<u64> ctasOn(nSms, 0);
    bool firstLoad = std::find(machine.modules.begin(), machine.modules.end(), module) == machine.modules.end();
    if (firstLoad) loadCode(codeBase / lineBytes, codeLines - codeBase / lineBytes);
    u64 paramLine = paramAddr / lineBytes;
    loadCode(paramLine, (paramAddr + paramBytes + lineBytes - 1) / lineBytes - paramLine);
    quantum = std::max<u64>(1, cfg.lookahead);
    memStart = 0;
    u64 entry = codeBase / lineBytes;
    u64 launched = std::min(p.codeLaunchBytes / lineBytes, codeLines - entry);
    u64 near = std::max(prefetch + 1, p.codeLaunchNearBytes / lineBytes);
    sms.clear();
    sms.resize(nSms);
    for (u64 i = 0; i < nSms; ++i) {
      Sm& sm = sms[i];
      sm.bySmsp.assign(smsps, {});
      sm.pipes.assign(smsps * pipeCount, Port{});
      sm.pipeWork.assign(smsps * pipeCount, 0);
      sm.issued.assign(smsps, 0);
      sm.rfRead.assign(smsps, Port{});
      sm.stealCarry.assign(smsps, 0);
      sm.reuse.assign(smsps, std::vector<std::optional<std::pair<u64, u64>>>(banks * rslots));
      sm.smspHold.assign(smsps, 0);
      sm.fetchAt.assign(smsps, 0);
      sm.last.assign(smsps, std::nullopt);
      sm.code = i < machine.code.size() ? machine.code[i] : std::vector<CodeLevel>{};
      for (auto& lv : sm.code) lv.index();
      if (!sm.code.empty())
        for (u64 line = entry; line < entry + launched; ++line) sm.code.back().touch(line, machine.clock);
      for (u64 line = entry; line < entry + std::min(near, codeLines - entry); ++line)
        for (auto& lv : sm.code) lv.touch(line, machine.clock);
    }
    runs.clear();
    runs.resize(nSms);
    for (auto& r : runs) r.au = std::make_unique<async::State>(ap, smem, nSms);
    u64 nextCta = 0, doneCtas = 0, t = 0;
    Port dispatcher;
    dispatcher.free = p.gpcLaunchCycles;
    std::vector<u64> returned, resident(nSms, 0), codeShared(nSms, 1000), constShared(nSms, 1000);
    std::vector<std::optional<u64>> earliest(nSms);
    std::vector<Stamped> answers;
    std::vector<std::tuple<u64, u64, u64>> placeFor;
    for (;;) {
      // Dispatch breadth first.
      std::vector<std::pair<u64, u64>> placements;
      std::vector<u64> placedOn(nSms, 0);
      for (u64 n = 0; n < ctaCount; ++n) {
        if (nextCta >= ctaCount && returned.empty()) break;
        auto freeIn = [&](u64 i) { return ctasPerSM - std::min(ctasPerSM, resident[i] + placedOn[i]); };
        auto sib = [&](u64 i) { return (i ^ 1) < nSms ? freeIn(i ^ 1) : ctasPerSM; };
        if (csize > 1) {
          // A cluster's CTAs together, on the GPC with the most free slots, each to its SM with the most.
          auto room = [&](u64 g) {
            u64 r = 0;
            for (u64 i = gpcStart[g]; i < gpcStart[g] + gpcSize[g]; ++i) r += freeIn(i);
            return r;
          };
          long bg = -1;
          for (u64 g = 0; g < gpcSize.size(); ++g)
            if (room(g) >= csize && (bg < 0 || room(g) > room(bg))) bg = (long)g;
          if (bg < 0) break;
          u64 cl = nextCta / csize, ncx = gx / cx, ncy = gy / cy;
          u64 ox = (cl % ncx) * cx, oy = ((cl / ncx) % ncy) * cy, oz = (cl / (ncx * ncy)) * cz;
          for (u64 r = 0; r < csize; ++r) {
            long most = -1;
            for (u64 i = gpcStart[bg]; i < gpcStart[bg] + gpcSize[bg]; ++i)
              if (freeIn(i) > 0 && (most < 0 || freeIn(i) > freeIn(most))) most = (long)i;
            if (most < 0) break;
            placedOn[most] += 1;
            u64 x = ox + r % cx, y = oy + (r / cx) % cy, z = oz + r / (cx * cy);
            placements.push_back({(u64)most, x + gx * (y + gy * z)});
          }
          nextCta += csize;
          continue;
        }
        long best = -1;
        for (u64 i = 0; i < nSms; ++i) {
          if (freeIn(i) == 0) continue;
          if (best < 0 || freeIn(i) > freeIn(best) || (freeIn(i) == freeIn(best) && sib(i) > sib(best))) best = (long)i;
        }
        if (best < 0) break;
        placedOn[best] += 1;
        if (!returned.empty()) { placements.push_back({(u64)best, returned.front()}); returned.erase(returned.begin()); }
        else placements.push_back({(u64)best, nextCta++});
      }
      for (auto& [si, id] : placements) {
        u64 start = (u64)dispatcher.reserve(t, id < nSms * ctasPerSM ? p.ctaDispatchFirst : p.ctaDispatchLater);
        // A CTA past the first wave takes a slot another left: its launch on the SM after (Engine's).
        if (id >= nSms * ctasPerSM) start += p.ctaRelaunchCycles;
        resident[si] += 1;
        placeFor.push_back({si, id, start});
        dir.add(clusterOfId(id), rankOf(id), si, ctasOn[si]);
        ctasOn[si] += 1;
        earliest[si] = earliest[si] ? std::min(*earliest[si], start) : start;
        clusterBars[clusterOfId(id)].live += nWarps;
      }
      bool busy = !answers.empty() || l2Waiting() || !releases.empty();
      for (auto& e : earliest) busy = busy || e.has_value();
      if (doneCtas == ctaCount && !busy) break;
      u64 stop = t + quantum;
      std::vector<std::vector<u64>> res(nSms);
      u64 budget = clustered ? 0 : std::max<u64>(1, quantum / std::max<u64>(1, p.ctaDispatchLater));
      for (u64 round = 0; round < ctasPerSM; ++round)
        for (u64 i = 0; i < nSms; ++i)
          if (resident[i] > round && earliest[i] && *earliest[i] < stop && budget > 0) {
            if (!returned.empty()) { budget -= 1; res[i].push_back(returned.front()); returned.erase(returned.begin()); }
            else if (nextCta < ctaCount) { budget -= 1; res[i].push_back(nextCta++); }
          }
      // The worker's step: answers, placements, then each SM's phase A.
      for (auto& a : answers) smem[a.sm].deliverIn(a);
      answers.clear();
      // A completed cluster phase lets its waiting warps on.
      for (auto& [cid, phase, release] : releases) {
        phases[cid] = phase;
        for (u64 i = 0; i < nSms; ++i) {
          Sm& sm = sms[i];
          bool woke = false;
          for (auto& q : sm.bySmsp)
            for (u64 w : q) {
              Slot& x = sm.slots[w];
              if (clusterOfId(x.ctaId) == cid && x.atClusterWait) {
                x.atClusterWait = false;
                x.readyAt = std::max(x.readyAt, release);
                woke = true;
              }
            }
          if (woke) sm.next = std::min(sm.next, release);
        }
      }
      releases.clear();
      for (auto& [si, id, start] : placeFor) placeCta(si, id, start);
      placeFor.clear();
      for (u64 i = 0; i < nSms; ++i) {
        St& st = runs[i];
        st.t = std::max(st.t, t);
        st.doneCtas = 0;
        st.reserved = res[i];
        sms[i].codeShared = codeShared[i];
        sms[i].constShared = constShared[i];
      }
      // Phase A: each SM alone to the quantum's end, on the pool's threads (an SM touches only its own state; the
      // directory's removals wait for the quantum's end).
      auto a0 = std::chrono::steady_clock::now();
      phaseA(stop);
      phaseASec += std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count();
      quanta += 1;
      for (u64 i = 0; i < nSms; ++i) {
        for (u64 ci : runs[i].exited) dir.remove(i, ci);
        runs[i].exited.clear();
      }
      // Reports.
      std::vector<Stamped> msgs;
      std::vector<u64> refills(gpcSize.size(), 0), misses(gpcSize.size(), 0);
      for (u64 i = 0; i < nSms; ++i) {
        St& st = runs[i];
        Sm& sm = sms[i];
        for (auto& m : smem[i].outbox) msgs.push_back(std::move(m));
        smem[i].outbox.clear();
        std::optional<u64> e;
        auto lower = [&](u64 x) { e = e ? std::min(*e, x) : x; };
        u64 k;
        if (st.wbs.minKey(k)) lower(k);
        if (smem[i].next(k)) lower(k);
        if (sm.resident > 0) lower(sm.next);
        if (!st.outs.empty()) lower(stop);
        resident[i] = sm.resident;
        earliest[i] = e;
        doneCtas += st.doneCtas;
        for (u64 x : st.reserved) returned.push_back(x);
        st.reserved.clear();
        st.placed.clear();
        u64 g = gpcOf(i);
        if (g < refills.size()) { refills[g] += sm.codeRefills; misses[g] += sm.constMisses; }
        sm.codeRefills = 0;
        sm.constMisses = 0;
      }
      // The cluster barriers: arrivals and exits counted; a cluster whose live warps all arrived completes its phase.
      std::vector<u64> touched;
      for (u64 i = 0; i < nSms; ++i) {
        for (auto& [cid, at, d] : runs[i].clusterLog) {
          ClusterBar& cb = clusterBars[cid];
          if (d == 1) { cb.arrived += 1; cb.last = std::max(cb.last, at); }
          else { cb.live -= 1; if (d == -1) cb.arrived -= 1; cb.last = std::max(cb.last, at); }
          touched.push_back(cid);
        }
        runs[i].clusterLog.clear();
      }
      for (u64 cid : touched) {
        ClusterBar& cb = clusterBars[cid];
        if (cb.arrived > 0 && cb.arrived >= cb.live) {
          u64 release = std::max(cb.last + p.clusterBarrierCycles, stop);
          cb.arrived = 0;
          cb.phase += 1;
          releases.push_back({cid, cb.phase, release});
        }
      }
      u64 cap = p.codeSharedLinesPerKCycle * (stop - t), ccap = p.constSharedLinesPerKCycle * (stop - t);
      for (u64 i = 0; i < nSms; ++i) {
        u64 g = gpcOf(i);
        u64 d = g < refills.size() ? refills[g] : 0, dc = g < misses.size() ? misses[g] : 0;
        codeShared[i] = cap == 0 ? 1000 : std::max<u64>(1000, d * 1000000 / cap);
        constShared[i] = ccap == 0 ? 1000 : std::max<u64>(1000, dc * 1000000 / ccap);
      }
      // Phase B.
      for (auto& a : l2->run(msgs, stop)) {
        if (a.stamp < stop) throw std::runtime_error("an L2 answer before the quantum's end");
        earliest[a.sm] = earliest[a.sm] ? std::min(*earliest[a.sm], a.stamp) : a.stamp;
        answers.push_back(std::move(a));
      }
      memStart = stop;
      t = stop;
      std::optional<u64> next;
      for (auto& e : earliest)
        if (e) next = next ? std::min(*next, *e) : *e;
      for (auto& r : releases) next = next ? std::min(*next, std::get<2>(r)) : std::get<2>(r);
      if (!l2Waiting() && doneCtas < ctaCount) {
        if (!next) {
          if (nextCta >= ctaCount && returned.empty()) throw std::runtime_error("deadlock at cycle " + std::to_string(t));
        } else if (*next > t) {
          t = t + (*next - t) / quantum * quantum;
          memStart = t;
        }
      }
    }
    // The counters.
    Counters c;
    for (auto& r : runs) {
      c.hazards += r.c.hazards;
      for (int i = 0; i < 12; ++i) c.stalls[i] += r.c.stalls[i];
      c.cycles = std::max(c.cycles, r.c.cycles);
      c.instExecuted += r.c.instExecuted;
      c.globalLoads += r.c.globalLoads; c.globalStores += r.c.globalStores;
      c.sharedLoads += r.c.sharedLoads; c.sharedStores += r.c.sharedStores;
    }
    c.cycles = std::max(c.cycles, l2->busyUntil() + 1);
    auto toCycles = [&](u64 ps) { return (u64)((unsigned __int128)ps * p.clockMHz / 1000000); };
    c.startCycles = toCycles(p.kernelGapPs - std::min(p.kernelGapPs, p.kernelGapPdlPs));
    c.endCycles = toCycles(p.kernelGapPdlPs);
    // MemSys.counters: the L2 side's, then each SM's added.
    c.memory = l2->countersNow();
    for (auto& s : smem) c.memory.add(s.counters);
    c.ctasPerSM = ctasPerSM;
    c.unqualified = unqualified;
    for (auto& r : runs) {
      c.tmaBytes += r.au->copyBytes;
      c.gmmaInsts += r.au->mmas;
      for (auto& [q, v] : r.au->tensorBusy) c.tensorBusyMax = std::max(c.tensorBusyMax, v);
    }
    for (auto& sm : sms) {
      for (size_t i = 0; i < sm.pipeWork.size(); ++i) c.pipeBusyMax[i % pipeCount] = std::max(c.pipeBusyMax[i % pipeCount], sm.pipeWork[i]);
      for (u64 v : sm.issued) c.issueMax = std::max(c.issueMax, v);
    }
    std::vector<u64> active;
    for (auto& sm : sms) active.push_back(sm.activeCycles + (sm.resident > 0 ? c.cycles - std::min(c.cycles, sm.activeSince) : 0));
    u64 mx = 0, sum = 0, mn = active.empty() ? 0 : active[0];
    for (u64 a : active) { mx = std::max(mx, a); mn = std::min(mn, a); sum += a; }
    c.smActiveMin = mn; c.smActiveMax = mx; c.smActiveAvg = sum / std::max<u64>(active.size(), 1);
    u64 parts = 0;
    for (u64 n : cfg.nearPartition) parts = std::max(parts, n);
    for (u64 q = 0; q <= parts; ++q) {
      u64 s = 0, m = 0, n = 0;
      for (u64 i = 0; i < active.size(); ++i)
        if (i < cfg.nearPartition.size() && cfg.nearPartition[i] == q) { s += active[i]; m = std::max(m, active[i]); n += 1; }
      c.smActiveParts.push_back({s / std::max<u64>(n, 1), m});
    }
    // The machine after.
    machine.code.clear();
    for (auto& sm : sms) {
      auto levels = sm.code;
      for (auto& l : levels) l.fill = Port{};
      machine.code.push_back(std::move(levels));
    }
    machine.l2 = l2->l2;
    machine.clock += c.startCycles + c.cycles + c.endCycles;
    if (firstLoad) machine.modules.insert(machine.modules.begin(), module);
    return c;
  }
};

thread_local std::vector<u64> Engine::candsBuf;
thread_local std::vector<std::pair<u64, u64>> Engine::refsBuf;

inline std::string pct(u64 part, u64 whole) {
  if (whole == 0) return "0%";
  return std::to_string((1000 * part / whole + 5) / 10) + "%";
}

// NV.Launch.Report.report's lines.
inline std::string report(u64 i, const std::string& name, const Counters& c) {
  const MemCounters& m = c.memory;
  std::ostringstream o;
  u64 stalls = 0;
  for (u64 v : c.stalls) stalls += v;
  o << "launch " << i << ": " << name << "\n";
  o << "  cycles        " << c.startCycles << " start + " << c.cycles << " active + " << c.endCycles
    << " end = " << c.startCycles + c.cycles + c.endCycles << "\n";
  o << "  SMs active    " << c.smActiveMin << " min, " << c.smActiveAvg << " avg, " << c.smActiveMax
    << " max cycles (sm__cycles_active; the busiest " << pct(c.smActiveMax, std::max<u64>(c.cycles, 1)) << " of active)";
  for (u64 q = 0; q < c.smActiveParts.size(); ++q)
    o << "; near partition " << q << ": " << c.smActiveParts[q].first << " avg, " << c.smActiveParts[q].second << " max";
  o << "\n";
  o << "  instructions  " << c.instExecuted << " warp instructions; global " << c.globalLoads << " ld, "
    << c.globalStores << " st; shared " << c.sharedLoads << " ld, " << c.sharedStores << " st\n";
  o << "  global        " << m.globalLdRequests << " load requests, " << m.globalLdSectors << " sectors ("
    << pct(m.globalLdHitSectors, m.globalLdSectors) << " L1 hits); " << m.globalStRequests << " store requests, "
    << m.globalStSectors << " sectors\n";
  o << "  L2            " << m.l2ReadSectors << " read, " << m.l2WriteSectors << " write, " << m.l2AtomSectors
    << " atomic sectors; " << m.l2HitSectors << " hit, " << m.l2MissSectors << " miss, " << m.l2FarSectors
    << " across the partitions\n";
  o << "  DRAM          " << m.dramReadBytes << " bytes read, " << m.dramWriteBytes << " written, " << m.dramTurns
    << " turns\n";
  o << "  shared        " << m.sharedWavefronts << " wavefronts, " << m.sharedBankConflicts << " bank conflicts\n";
  o << "  stalls        ";
  if (stalls == 0) o << "none";
  else {
    std::vector<std::pair<u64, int>> named;
    for (int i = 0; i < 12; ++i)
      if (c.stalls[i] > 0) named.push_back({c.stalls[i], i});
    std::stable_sort(named.begin(), named.end(), [](auto& a, auto& b) { return a.first > b.first; });
    for (size_t k = 0; k < named.size(); ++k)
      o << (k ? ", " : "") << stallName(named[k].second) << " " << pct(named[k].first, stalls);
  }
  o << "\n";
  for (auto& u : c.unqualified) o << "  unqualified   " << u << "\n";
  return o.str();
}

// The machine as `NV.Core.TsimRun.machineBytes` writes it.
inline Machine readMachine(Reader& r) {
  Machine m;
  m.code.resize(r.u32());
  for (auto& levels : m.code) {
    levels.resize(r.u32());
    for (auto& lv : levels) {
      lv.capacity = r.u64();
      lv.lineCycles = r.u64();
      u64 k = r.u32();
      for (u64 i = 0; i < k; ++i) {
        u64 line = r.u64();
        lv.lines[line] = r.u64();
      }
    }
  }
  m.l2.resize(r.u32());
  for (auto& t : m.l2) {
    t.sets = r.u64();
    t.ways = r.u64();
    t.clock = r.u64();
    t.set.resize(t.sets);
    for (auto& ws : t.set) {
      ws.resize(r.u32());
      for (auto& w : ws) { w.line = r.u64(); w.valid = r.u64(); w.dirty = r.u64(); w.used = r.u64(); }
    }
  }
  m.clock = r.u64();
  m.modules.resize(r.u32());
  for (auto& md : m.modules) md = r.u64();
  return m;
}

inline void writeMachine(FILE* f, const Machine& m) {
  auto w32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
  auto w64 = [&](uint64_t v) { fwrite(&v, 8, 1, f); };
  w32((uint32_t)m.code.size());
  for (auto& levels : m.code) {
    w32((uint32_t)levels.size());
    for (auto& lv : levels) {
      w64(lv.capacity);
      w64(lv.lineCycles);
      std::vector<std::pair<u64, u64>> lines(lv.lines.begin(), lv.lines.end());
      std::sort(lines.begin(), lines.end());
      w32((uint32_t)lines.size());
      for (auto& [line, used] : lines) { w64(line); w64(used); }
    }
  }
  w32((uint32_t)m.l2.size());
  for (auto& t : m.l2) {
    w64(t.sets); w64(t.ways); w64(t.clock);
    for (auto& ws : t.set) {
      w32((uint32_t)ws.size());
      for (auto& w : ws) { w64(w.line); w64(w.valid); w64(w.dirty); w64(w.used); }
    }
  }
  w64(m.clock);
  w32((uint32_t)m.modules.size());
  for (u64 md : m.modules) w64(md);
}

// The counters as `NV.Core.TsimRun.countersOf` reads them.
inline std::string countersJson(const Counters& c) {
  std::ostringstream o;
  o << "{\"hazards\":" << c.hazards << ",\"stalls\":[";
  for (size_t i = 0; i < c.stalls.size(); ++i) o << (i ? "," : "") << c.stalls[i];
  o << "],\"cycles\":" << c.cycles << ",\"startCycles\":" << c.startCycles << ",\"endCycles\":" << c.endCycles
    << ",\"instExecuted\":" << c.instExecuted << ",\"globalLoads\":" << c.globalLoads << ",\"globalStores\":" << c.globalStores
    << ",\"sharedLoads\":" << c.sharedLoads << ",\"sharedStores\":" << c.sharedStores << ",\"ctasPerSM\":" << c.ctasPerSM
    << ",\"smActiveMin\":" << c.smActiveMin << ",\"smActiveAvg\":" << c.smActiveAvg << ",\"smActiveMax\":" << c.smActiveMax
    << ",\"issueMax\":" << c.issueMax << ",\"tmaBytes\":" << c.tmaBytes << ",\"gmmaInsts\":" << c.gmmaInsts
    << ",\"tensorBusyMax\":" << c.tensorBusyMax << ",\"pipeBusyMax\":[";
  for (size_t i = 0; i < c.pipeBusyMax.size(); ++i) o << (i ? "," : "") << c.pipeBusyMax[i];
  o << "],\"smActiveParts\":[";
  for (size_t i = 0; i < c.smActiveParts.size(); ++i)
    o << (i ? "," : "") << "[" << c.smActiveParts[i].first << "," << c.smActiveParts[i].second << "]";
  o << "],\"unqualified\":[";
  for (size_t i = 0; i < c.unqualified.size(); ++i) {
    o << (i ? "," : "") << "\"";
    for (char ch : c.unqualified[i]) { if (ch == '"' || ch == '\\') o << '\\'; o << ch; }
    o << "\"";
  }
  const MemCounters& m = c.memory;
  o << "],\"memory\":{";
#define M(x) o << "\"" #x "\":" << m.x
  M(globalLdRequests); o << ","; M(globalLdSectors); o << ","; M(globalLdHitSectors); o << ","; M(globalStRequests); o << ",";
  M(globalStSectors); o << ","; M(localLdSectors); o << ","; M(localStSectors); o << ","; M(globalAtomSectors); o << ",";
  M(sharedWavefronts); o << ","; M(sharedBankConflicts); o << ","; M(l2ReadSectors); o << ","; M(l2WriteSectors); o << ",";
  M(l2AtomSectors); o << ","; M(l2HitSectors); o << ","; M(l2MissSectors); o << ","; M(l2FarSectors); o << ",";
  M(l2SliceMaxSectors); o << ","; M(gpcLinkMaxBytes); o << ","; M(dramReadBytes); o << ","; M(dramWriteBytes); o << ",";
  M(dramTurns); o << ","; M(dsmemBytes); o << ","; M(tensorPortMax);
#undef M
  o << "}}";
  return o.str();
}

}  // namespace tsim
