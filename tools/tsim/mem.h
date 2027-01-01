// The memory system's shared definitions (NV.Core.Memory.Config, NV.Core.Memory.Map): its derived
// configuration, its counters, the coalescer and the bank-wavefront count, and what crosses between the SMs'
// half and the L2's.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "core.h"
#include "json.h"
#include "trace.h"

namespace tsim {

inline Rate rateOf(const Json& j) { return Rate{j["units"].num(), j["cycles"].num()}; }
inline std::vector<u64> nums(const Json& j) {
  std::vector<u64> v;
  for (auto& x : j.a) v.push_back(x.num());
  return v;
}

// Memory.Config, as Config.ofParams derived it (`NV.Core.Tsim.config`).
struct Config {
  u64 smsps, sectorBytes, lineBytes, banks, bankBytes, mioDepth, lsuInterval, addressInterval, storeRegCycles,
      wavefrontCycles, l1Sets, l1Ways, l1Mshrs, l1TagSectors, front, backL1, backShared, dramExtra, codeDramReads,
      slices, partitions, l2Sets, l2Ways, channels, gpcs, tpcs, sliceRead, sliceWrite, xbarWriteBytes, xbarRed,
      turnBytes, dramBanks, bankCycles, atomCycles, dsmemOut, dsmemBack, pairOut, pairBack, smemAtomInterval, wideLoadCycles = 0, wideLoadLatency = 0,
      tmemLatency, wgmmaOperandData, tryWaitLimit, tryWaitWake, lookahead;
  // A sub-partition's shared-memory data path, bytes a thousand cycles (0: none; a recording before it has none).
  u64 subLoadBytes = 0, subStoreBytes = 0;
  // Lines a DRAM channel takes in a row before the next channel's (a power of two; a recording before it: 4).
  u64 chanShift = 2;
  // Cycles more a DRAM read whose row is closed takes than one whose row is open (0: none; a recording before it: 0).
  u64 rowMiss = 0;
  // MemParams.dramRefreshIntervalPs, dramRefreshBankPs as cycles (0: none; a recording before them: none).
  u64 refreshInterval = 0, refreshCycles = 0;
  // What-ifs, 0 (and a recording's absent field) changing nothing: the dirty lines a slice keeps before writing its
  // oldest back (`dirtyLines`), and the slice's bytes, at its read rate, a written sector the slice lacks takes beyond
  // its write (`writeMissBytes`).
  u64 dirtyLines = 0, writeMissBytes = 0;
  // A what-if, 0 (and a recording's absent field) changing nothing: a channel's write buffer, in written-back lines.
  // A write-back waits there while reads go first; the channel drains it once it holds that many (down to half), or
  // when no read waits.
  u64 writeBuffer = 0;
  // A DRAM channel's scheduler (MemParams.dramSchedQueue): 0 (a recording before it), the SMs' reads in turn, each
  // SM's in order; else first-ready first-come-first-served over that many of the channel's oldest reads, a read to a
  // bank's open row before an older one that would open another.
  u64 dramSchedQueue = 0;
  // A DRAM channel's reads waiting for it (MemParams.dramQueue; 0, a recording before it: no bound). The L2's lines of a
  // channel are its own slices' (as a channel's controller owns its slices on the chip): a request for a full
  // channel's line that would queue one more read, and every later request for that channel's lines, waits in order
  // until the channel starts one.
  u64 dramQueue = 0;
  bool storeInvalidates, farCopies;
  std::vector<u64> nearPartition, out, back, gpcOf;
  Rate slice, xbar, gpcLink, tpcLink, xbarWrite, far, channel, atom, dsmem;

  // Memory.Config.memLp, xbarLp, lps, partOf: the L2 side's processes (L2Sys).
  u64 memLp() const { return partitions; }
  u64 xbarLp() const { return partitions + 1; }
  u64 lps() const { return partitions + 2; }
  u64 partOf(u64 slice) const { return slice * partitions / slices; }
  // Memory.Config.leg: a message's leg between the processes, out of the latency of the path it cuts.
  u64 leg() const {
    auto sub = [](u64 a, u64 b) { return a > b ? a - b : 0; };
    u64 far = partitions > 1 ? std::min(sub(out[1], out[0]), sub(back[1], back[0])) : dramExtra;
    return std::min(std::min(far, dramExtra), back[0]) / 2;
  }

  explicit Config(const Json& j) {
#define F(x) x = j[#x].num()
    F(smsps); F(sectorBytes); F(lineBytes); F(banks); F(bankBytes); F(mioDepth); F(lsuInterval); F(addressInterval);
    F(storeRegCycles); F(wavefrontCycles); F(l1Sets); F(l1Ways); F(l1Mshrs); F(l1TagSectors); F(front); F(backL1);
    F(backShared); F(dramExtra); F(codeDramReads); F(slices); F(partitions); F(l2Sets); F(l2Ways); F(channels);
    F(gpcs); F(tpcs); F(sliceRead); F(sliceWrite); F(xbarWriteBytes); F(xbarRed); F(turnBytes); F(dramBanks);
    F(bankCycles); F(atomCycles); F(dsmemOut); F(dsmemBack); F(pairOut); F(pairBack); F(smemAtomInterval);
    F(tmemLatency); F(wgmmaOperandData); F(tryWaitLimit); F(tryWaitWake); F(lookahead);
#undef F
    if (j.has("subLoadBytes")) subLoadBytes = j["subLoadBytes"].num();
    if (j.has("subStoreBytes")) subStoreBytes = j["subStoreBytes"].num();
    if (j.has("chanShift")) chanShift = j["chanShift"].num();
    if (j.has("rowMiss")) rowMiss = j["rowMiss"].num();
    // MemParams.smemWideLoadCycles, smemWideLoadLatency (a recording before them: none).
    if (j.has("wideLoadCycles")) wideLoadCycles = j["wideLoadCycles"].num();
    if (j.has("wideLoadLatency")) wideLoadLatency = j["wideLoadLatency"].num();
    if (j.has("refreshInterval")) refreshInterval = j["refreshInterval"].num();
    if (j.has("refreshCycles")) refreshCycles = j["refreshCycles"].num();
    if (j.has("dirtyLines")) dirtyLines = j["dirtyLines"].num();
    if (j.has("writeMissBytes")) writeMissBytes = j["writeMissBytes"].num();
    if (j.has("writeBuffer")) writeBuffer = j["writeBuffer"].num();
    if (j.has("dramSchedQueue")) dramSchedQueue = j["dramSchedQueue"].num();
    if (j.has("dramQueue")) dramQueue = j["dramQueue"].num();
    storeInvalidates = j["storeInvalidates"].flag();
    farCopies = j["farCopies"].flag();
    nearPartition = nums(j["nearPartition"]);
    out = nums(j["out"]);
    back = nums(j["back"]);
    gpcOf = nums(j["gpcOf"]);
#define R(x) x = rateOf(j[#x])
    R(slice); R(xbar); R(gpcLink); R(tpcLink); R(xbarWrite); R(far); R(channel); R(atom); R(dsmem);
#undef R
  }
};

// Memory.Counters, named after the Nsight Compute metrics.
struct MemCounters {
  u64 globalLdRequests = 0, globalLdSectors = 0, globalLdHitSectors = 0, globalStRequests = 0, globalStSectors = 0,
      localLdSectors = 0, localStSectors = 0, globalAtomSectors = 0, sharedWavefronts = 0, sharedBankConflicts = 0,
      l2ReadSectors = 0, l2WriteSectors = 0, l2AtomSectors = 0, l2HitSectors = 0, l2MissSectors = 0,
      l2FarSectors = 0, l2SliceMaxSectors = 0, gpcLinkMaxBytes = 0, dramReadBytes = 0, dramWriteBytes = 0,
      dramTurns = 0, dsmemBytes = 0, tensorPortMax = 0;
  void add(const MemCounters& b) {
    globalLdRequests += b.globalLdRequests; globalLdSectors += b.globalLdSectors;
    globalLdHitSectors += b.globalLdHitSectors; globalStRequests += b.globalStRequests;
    globalStSectors += b.globalStSectors; localLdSectors += b.localLdSectors; localStSectors += b.localStSectors;
    globalAtomSectors += b.globalAtomSectors; sharedWavefronts += b.sharedWavefronts;
    sharedBankConflicts += b.sharedBankConflicts; l2ReadSectors += b.l2ReadSectors;
    l2WriteSectors += b.l2WriteSectors; l2AtomSectors += b.l2AtomSectors; l2HitSectors += b.l2HitSectors;
    l2MissSectors += b.l2MissSectors; l2FarSectors += b.l2FarSectors;
    l2SliceMaxSectors = std::max(l2SliceMaxSectors, b.l2SliceMaxSectors);
    gpcLinkMaxBytes = std::max(gpcLinkMaxBytes, b.gpcLinkMaxBytes);
    dramReadBytes += b.dramReadBytes; dramWriteBytes += b.dramWriteBytes; dramTurns += b.dramTurns;
    dsmemBytes += b.dsmemBytes; tensorPortMax = std::max(tensorPortMax, b.tensorPortMax);
  }
};

// A request as the memory system holds it: the trace's, its addresses by lane (Req.addrs: 32 lanes).
struct MReq {
  Space space = Space::global;
  Op op = Op::ld;
  uint8_t sub = 0;
  u64 bytes = 4;
  uint8_t sem = 0, scope = 0, proxy = 0, words = 1;
  const std::vector<std::string>* hint = nullptr;
  // Lanes with an address, by lane: up to 64, a 256-bit access's 16-byte pieces (`LDG.E.ENL2.256`, each lane's two
  // in order); a shared-memory request has at most 32.
  uint64_t mask = 0;
  std::array<u64, 64> addr{};
  uint32_t sharedMask = 0;      // Req.sharedPart
  std::array<u64, 32> sharedAddr{};
  uint32_t a = 0, b = 0, c = 0;  // an mbarrier operation's operands
  // A tensor-memory request's lanes (tcgen05.ld/st name up to 32 per thread): their addresses, any count.
  std::vector<u64> wide;

  bool has(int l) const { return mask >> l & 1; }
  static constexpr int maxLanes = 64;
  bool returns() const { return op == Op::ld || op == Op::atom || op == Op::mbar; }
  bool writes() const { return op != Op::ld; }
  bool isAtom() const { return op == Op::atom; }
  bool hasHint(const char* h) const {
    if (!hint) return false;
    for (auto& x : *hint)
      if (x == h) return true;
    return false;
  }
  bool acquire() const { return sem == 2 || sem == 4; }
  bool release() const { return sem == 3 || sem == 4; }

  static MReq of(const Req& r) {
    MReq m;
    m.space = r.space; m.op = r.op; m.sub = r.sub; m.bytes = r.bytes; m.sem = r.sem; m.scope = r.scope;
    m.proxy = r.proxy; m.words = r.words; m.hint = &r.hint; m.a = r.a; m.b = r.b; m.c = r.c;
    if (r.space == Space::tmem && r.size > 32) {
      for (auto& l : r.lanes) m.wide.push_back(l.addr);
      return m;
    }
    if (r.size > (r.space == Space::global ? maxLanes : 32) || r.sharedSize > 32)
      throw std::runtime_error("tsim: a request of more than 32 lanes (space " + std::to_string((int)r.space) + ", op " +
                               std::to_string((int)r.op) + ", " + std::to_string(r.size) + " lanes of " +
                               std::to_string(r.bytes) + " bytes, shared part " + std::to_string(r.sharedSize) + ")");
    for (auto& l : r.lanes) { m.mask |= uint64_t(1) << l.lane; m.addr[l.lane] = l.addr; }
    for (auto& l : r.sharedPart) { m.sharedMask |= 1u << l.lane; m.sharedAddr[l.lane] = l.addr; }
    return m;
  }
};

// Sem codes: weak relaxed acquire release acqRel volatile. Scope codes: thread cta cluster gpu sys.
// Memory.bypassL1: strong loads at GPU, system or cluster scope, and the .cg/.cv cache operators.
inline bool bypassL1(const MReq& r) {
  if (r.sem != 0 && (r.scope == 3 || r.scope == 4 || r.scope == 2)) return true;
  return r.hasHint(".cg") || r.hasHint(".cv") || r.hasHint("STRONG") || r.hasHint("STRONG.GPU") ||
         r.hasHint("STRONG.SYS");
}

// Memory.pairTensor: a CTA pair's tensor-core traffic.
inline bool pairTensor(const MReq& r) {
  return r.space == Space::tmem ||
         (r.proxy == 1 && r.op == Op::ld && (r.space == Space::shared || r.space == Space::sharedCluster));
}

inline u64 wordsOf(u64 bytes) { return (bytes + 3) / 4; }

struct LineAccess {
  u64 line = 0, sectors = 0;
  std::vector<uint8_t> lanes;
};

inline u64 sectorRange(u64 lo, u64 hi) { return (u64(1) << (hi + 1)) - (u64(1) << lo); }

// Memory.coalesce: the active lanes grouped by the line their access starts in, in order of first lane.
inline std::vector<LineAccess> coalesce(u64 sectorBytes, u64 lineBytes, u64 bytes, uint64_t mask,
                                        const u64* addrs, int n = MReq::maxLanes) {
  std::vector<LineAccess> out;
  for (int lane = 0; lane < n; ++lane) {
    if (!(mask >> lane & 1)) continue;
    u64 a = addrs[lane];
    u64 line = a / lineBytes, off = a % lineBytes;
    u64 m = sectorRange(off / sectorBytes, (std::min(off + std::max<u64>(bytes, 1), lineBytes) - 1) / sectorBytes);
    long i = -1;
    if (!out.empty() && out.back().line == line) i = (long)out.size() - 1;
    else
      for (size_t k = 0; k < out.size(); ++k)
        if (out[k].line == line) { i = (long)k; break; }
    if (i >= 0) { out[i].sectors |= m; out[i].lanes.push_back((uint8_t)lane); }
    else out.push_back({line, m, {(uint8_t)lane}});
  }
  return out;
}

// Memory.wavefronts: the data port's wavefronts for the lanes with addresses, and the conflict-free count.
inline std::pair<u64, u64> wavefronts(u64 banks, u64 bankBytes, u64 bytes, uint32_t mask, const u64* addrs) {
  u64 wordsPer = std::max<u64>(1, (bytes + bankBytes - 1) / bankBytes);
  u64 phase = std::max<u64>(1, banks / wordsPer);
  u64 total = 0, ideal = 0;
  std::vector<u64> ws;
  for (u64 p = 0; p < (32 + phase - 1) / phase; ++p) {
    ws.clear();
    for (u64 lane = p * phase; lane < std::min<u64>(32, (p + 1) * phase); ++lane)
      if (mask >> lane & 1)
        for (u64 k = 0; k < wordsPer; ++k) ws.push_back(addrs[lane] / bankBytes + k);
    if (ws.empty()) continue;
    std::sort(ws.begin(), ws.end(), [&](u64 x, u64 y) { return x % banks < y % banks || (x % banks == y % banks && x < y); });
    u64 worst = 0, run = 0;
    for (size_t i = 0; i < ws.size(); ++i) {
      u64 x = ws[i];
      if (i == 0 || ws[i - 1] % banks != x % banks) run = 1;
      else if (ws[i - 1] != x) run += 1;
      worst = std::max(worst, run);
    }
    total += worst;
    ideal += 1;
  }
  return {total, ideal};
}

// Memory.copySlice.
inline u64 copySlice(const Config& c, u64 line, u64 q) {
  u64 per = std::max<u64>(1, c.slices / c.partitions);
  return q * per + spread(line, per);
}

inline u64 clusterRank(u64 a) { return a >> 24; }
inline u64 clusterOffset(u64 a) { return a & 0xFFFFFF; }

constexpr u64 localBase = u64(1) << 56;

// Memory.Key: a request (or a cluster request's part) as the request machine knows it.
struct Key {
  u64 sm = 0, req = 0, part = 0;
};

// Memory.LineReq: one line of a global request on its way from an SM to the L2.
struct LineReq {
  Key key;
  u64 txn = 0;
  Op op = Op::ld;    // the request's operation and bytes per lane
  u64 reqBytes = 0;
  u64 line = 0, sectors = 0;
  u64 nLanes = 0;
  u64 slice = 0;
  long copy = -1;
  u64 bytes = 0;
  bool code = false;
};

// Memory.PeerReq: a cluster request's part for another SM.
struct PeerReq {
  Key key;
  MReq req;
  u64 to = 0, cta = 0;
  std::vector<uint8_t> lanes;
};

// Memory.Msg: what crosses between the halves (answers carry no data here: only their lane count).
struct Msg {
  enum Kind { line, answer, peer, peerAnswer } kind = line;
  LineReq x;          // line
  u64 txn = 0;        // answer
  u64 nResp = 0;      // answer, peerAnswer: lanes answered
  PeerReq p;          // peer
  Key key;            // peerAnswer
  bool pair = false;  // peerAnswer
};

struct Stamped {
  u64 stamp = 0, sm = 0, seq = 0;
  Msg body;
  bool before(const Stamped& b) const {
    return stamp < b.stamp || (stamp == b.stamp && (sm < b.sm || (sm == b.sm && seq < b.seq)));
  }
};

// Memory.Origin and Memory.Delivery.
struct Origin {
  u64 sm = 0, smsp = 0, cta = 0, slot = 0;
};

struct Delivery {
  u64 id = 0;
  Origin origin;
  u64 at = 0;
  bool fence = false;
  int8_t answer = -1;  // a try_wait's answer
};

}  // namespace tsim
