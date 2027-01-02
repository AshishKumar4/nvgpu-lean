// One SM's side of the memory system: NV.Core.Memory.Sm, its timing. The sub-partitions' MIO queues, the
// address and LSU ports, the coalescer, the L1 tag stage and its MSHRs, the data port, the crossbar and
// network ports. No data: what an issue asked of memory is in the recording. Shared memory keeps only its
// mbarrier words, which a held `try_wait` reads.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <stdexcept>
#include <unordered_map>

#include "mem.h"

namespace tsim {

using ReqPtr = std::shared_ptr<const MReq>;

// What a fence waited for last (SmMem's Drained).
enum class Drained : uint8_t { load, write, atomic };
inline Drained drainedOf(const MReq& r) {
  if (r.space == Space::global && r.isAtom()) return Drained::atomic;
  return r.writes() ? Drained::write : Drained::load;
}

// A fence's delivery cycle given the cycle its warp drained (SmMem.fence's `at_`).
struct FenceAt {
  u64 t = 0, cost = 0, floor = 0;
  bool hasDrain = false;
  u64 afterLoad = 0, afterAtomic = 0;
  Drained kind = Drained::load;
  u64 at(u64 d) const { return at(d, kind); }
  u64 at(u64 d, Drained k) const {
    u64 base = t + cost + floor;
    if (hasDrain && k == Drained::load) return std::max(base, d + afterLoad);
    if (hasDrain && k == Drained::atomic) return std::max(base, d + afterAtomic);
    return std::max(base, d + cost);
  }
};

// SmMem.Gate: a GPU-scope fence waiting for the SM's requests in flight at its issue.
struct Gate {
  u64 left = 0, last = 0;
  FenceAt at;  // its delivery past the last of them (as after its own warp's last load)
  std::optional<u64> warpAt;
};

struct ReqState {
  Origin origin;
  ReqPtr req;
  u64 parts = 0, ready = 0;
  bool fence = false, async = false, tensor = false, wgmma = false, code = false;
  u64 tensorShares = 1, op = 0, issued = 0, toOrder = 0, departAt = 0;
  std::optional<u64> heldUntil;
  int8_t answer = -1;  // a try_wait's answer (1: its barrier is past the phase it waits on)
};

struct Held {
  u64 req = 0, cta = 0;
  uint32_t lanes = 0;
  Key key;
  ReqPtr r;
  u64 deadline = 0;
};

struct SmTxn {
  u64 req = 0, line = 0, sectors = 0, fills = 0;
  bool write = false;
  std::vector<u64> waiters;  // loads merged into it
};

struct WarpMem {
  u64 unordered = 0, queued = 0, inflight = 0, acquiring = 0, writes = 0, stores = 0;
  std::vector<std::pair<u64, FenceAt>> fences;
};

enum class SmRes : uint8_t { addr, lsu, tag, data, xout, xin, dsOut, dsIn, tensor };

struct SmEv {
  enum Kind { dispatch, tag, bank, remote, tmem, dataShare, tryWaitEnd, send, arrive, done } kind = dispatch;
  u64 req = 0, cta = 0;
  LineAccess g;      // tag
  uint32_t lanes = 0;  // bank, tmem
  Key key;           // bank
  ReqPtr r;          // bank
  std::shared_ptr<PeerReq> peer;  // remote, send
  u64 cycles = 0;    // dataShare
  u64 addr = 0, deadline = 0;  // tryWaitEnd
  std::shared_ptr<Msg> msg;    // arrive
};


// MBarrierWord: the word's fields and NV.PTX.MBarrier's operations on it (a decoded word is observed).
struct MBarWord {
  static u64 field(u64 w, int lo, int width) { return (w >> lo) & ((u64(1) << width) - 1); }
  static u64 apply(const MReq& r, u64 old) {
    u64 phase = field(old, 63, 1), pending = field(old, 0, 20), expected = field(old, 20, 20);
    u64 t = field(old, 40, 21);
    int64_t tx = t >= (u64(1) << 20) ? (int64_t)t - (int64_t(1) << 21) : (int64_t)t;
    auto settle = [&]() {
      if (pending == 0 && tx == 0) { phase += 1; pending = expected; }
    };
    switch ((MBar)r.sub) {
      case MBar::init:
        phase = r.b % 2; pending = r.a; expected = r.a; tx = 0;
        break;
      case MBar::arrive:
        tx += r.b;
        if (r.c) expected -= std::min<u64>(expected, r.a);
        if (r.a != 0) {
          if (r.a > pending) throw std::runtime_error("mbarrier: more arrivals than pending");
          pending -= r.a;
          settle();
        }
        break;
      case MBar::completeTx:
        tx -= (int64_t)r.a;
        settle();
        break;
      case MBar::inval: break;
    }
    u64 txf = tx < 0 ? (u64)((int64_t(1) << 21) + tx) : (u64)tx;
    return (pending % (1 << 20)) | (expected % (1 << 20)) << 20 | (txf % (1 << 21)) << 40 | (phase % 2) << 63;
  }
};

// Where the CTAs of clusters run (Memory.Directory): (cluster, rank) -> (sm, cta), and back. Without clusters
// (`solo`) each CTA is its own cluster of one.
struct Directory {
  std::map<std::pair<u64, u64>, std::pair<u64, u64>> slot, rank;
  bool solo = true;
  void add(u64 cluster, u64 r, u64 sm, u64 cta) {
    if (solo) return;
    slot[{cluster, r}] = {sm, cta};
    rank[{sm, cta}] = {cluster, r};
  }
  void remove(u64 sm, u64 cta) {
    auto it = rank.find({sm, cta});
    if (it != rank.end()) slot.erase(it->second);
  }
};

// A cluster request's part: its SM and CTA, its lanes, and the part as a request at offsets in that CTA's window.
struct ClusterPart {
  u64 sm, cta;
  uint32_t lanes;
  std::shared_ptr<MReq> req;
};

struct SmMem {
  const Config& c;
  u64 sm;
  const Directory* dir = nullptr;
  u64 localBytes = 0;
  std::vector<ReqState> reqs;
  std::vector<u64> freeReqs, delivered;
  std::vector<SmTxn> txns;
  std::vector<u64> freeTxns;
  Heap<SmEv> events;
  std::vector<std::vector<u64>> mio;
  std::vector<u64> reserved;
  bool armed = false;
  u64 rr = 0, storesFree = 0;
  std::unordered_map<u64, WarpMem> warps;
  std::unordered_map<u64, std::pair<u64, Drained>> lastDone;
  std::unordered_map<u64, Gate> gates;                 // SmMem.gates
  std::unordered_map<u64, std::vector<u64>> gating;    // SmMem.gating
  std::vector<Port> ports;
  Tags l1;
  std::unordered_map<u64, std::vector<std::pair<u64, u64>>> mshr;
  std::unordered_map<u64, u64> mshrBlocked;
  std::unordered_map<u64, std::vector<u64>> lineWait;  // Sm.lean's `lineWait`
  std::unordered_map<u64, u64> pending, pendingWrites;
  std::vector<Stamped> outbox;
  std::unordered_map<u64, u64> writeOut;
  std::unordered_map<u64, u64> lastTag;  // Sm.lean's `lastTag`
  std::map<std::pair<u64, u64>, std::vector<Held>> held;
  std::map<std::pair<u64, u64>, u64> mbar;  // (cta, address) -> mbarrier word
  u64 seq = 0;
  MemCounters counters;

  SmMem(const Config& c, u64 sm) : c(c), sm(sm), l1(c.l1Sets, c.l1Ways) {
    mio.resize(2 * c.smsps);
    reserved.assign(2 * c.smsps, 0);
    ports.assign(c.smsps + 8, Port{});
  }

  u64 resIndex(SmRes r, u64 q = 0) const {
    switch (r) {
      case SmRes::addr: return q;
      case SmRes::lsu: return c.smsps;
      case SmRes::tag: return c.smsps + 1;
      case SmRes::data: return c.smsps + 2;
      case SmRes::xout: return c.smsps + 3;
      case SmRes::xin: return c.smsps + 4;
      case SmRes::dsOut: return c.smsps + 5;
      case SmRes::dsIn: return c.smsps + 6;
      case SmRes::tensor: return c.smsps + 7;
    }
    return 0;
  }
  Rate resRate(SmRes r) const {
    switch (r) {
      case SmRes::xout: return c.xbarWrite;
      case SmRes::xin: return c.xbar;
      case SmRes::dsOut: case SmRes::dsIn: return c.dsmem;
      default: return Rate{1, 1};
    }
  }
  std::pair<u64, u64> take(SmRes r, u64 t, u64 n) { return tsim::take(ports[resIndex(r)], resRate(r), t, n); }

  static u64 queueOf(Space s) { return s == Space::shared || s == Space::sharedCluster ? 0 : 1; }
  bool accepts(u64 q, u64 queue) const { return mio[2 * q + queue].size() + reserved[2 * q + queue] < c.mioDepth; }
  void reserve(u64 q, u64 queue) { reserved[2 * q + queue] += 1; }
  bool ordered(u64 slot) const {
    auto it = warps.find(slot);
    return it == warps.end() || it->second.unordered == 0;
  }
  bool next(u64& t) const { return events.minKey(t); }
  void push(u64 t, SmEv e) { events.push(t, std::move(e)); }
  void pushDone(u64 t, u64 id) {
    SmEv e; e.kind = SmEv::done; e.req = id;
    push(t, std::move(e));
  }

  u64 alloc(ReqState r) {
    if (!freeReqs.empty()) {
      u64 i = freeReqs.back();
      freeReqs.pop_back();
      reqs[i] = std::move(r);
      return i;
    }
    reqs.push_back(std::move(r));
    return reqs.size() - 1;
  }
  u64 allocTxn(SmTxn x) {
    if (!freeTxns.empty()) {
      u64 i = freeTxns.back();
      freeTxns.pop_back();
      txns[i] = std::move(x);
      return i;
    }
    txns.push_back(std::move(x));
    return txns.size() - 1;
  }
  WarpMem& warp(u64 slot) { return warps[slot]; }
  void settleWarp(u64 slot) {
    auto it = warps.find(slot);
    if (it == warps.end()) return;
    auto& w = it->second;
    if (w.unordered == 0 && w.queued == 0 && w.inflight == 0 && w.acquiring == 0 && w.fences.empty()) warps.erase(it);
  }
  void send(u64 t, Msg m) {
    Stamped s;
    s.stamp = t; s.sm = sm; s.seq = seq++; s.body = std::move(m);
    outbox.push_back(std::move(s));
  }
  void arm(u64 t) {
    if (armed) return;
    SmEv e; e.kind = SmEv::dispatch;
    push(std::max<u64>(t, (u64)ports[resIndex(SmRes::lsu)].free), std::move(e));
    armed = true;
  }

  void releaseHeld(u64 t, u64 slot) {
    if (held.empty()) return;
    std::vector<std::pair<u64, u64>> keys;
    for (auto& kv : held) keys.push_back(kv.first);
    for (auto& k : keys) {
      auto& hs = held[k];
      std::vector<Held> mine, rest;
      for (auto& h : hs) (reqs[h.req].origin.slot == slot ? mine : rest).push_back(h);
      if (mine.empty()) continue;
      if (rest.empty()) held.erase(k);
      else held[k] = rest;
      for (auto& h : mine) {
        reqs[h.req].heldUntil = t;
        SmEv e; e.kind = SmEv::bank; e.req = h.req; e.cta = h.cta; e.lanes = h.lanes; e.key = h.key; e.r = h.r;
        push(t, std::move(e));
      }
    }
  }

  // issue: a warp's request into its sub-partition's MIO queue.
  u64 issue(u64 t, Origin o, ReqPtr r, u64 issued) {
    ReqState s;
    s.origin = o; s.req = r; s.issued = issued;
    u64 id = alloc(std::move(s));
    u64 qi = 2 * o.smsp + queueOf(r->space);
    mio[qi].push_back(id);
    if (reserved[qi] > 0) reserved[qi] -= 1;
    WarpMem& w = warp(o.slot);
    Drained kind = drainedOf(*r);
    w.queued += 1;
    w.unordered += 1;
    if (kind == Drained::atomic) w.writes += 1;
    if (kind == Drained::write) w.stores += 1;
    arm(t);
    return id;
  }

  // issueAsync: a request of the SM's async unit, past the MIO queue and the LSU.
  u64 issueAsync(u64 t, Origin o, ReqPtr r, u64 op, bool tensor, u64 tensorShares, bool wgmma) {
    ReqState s;
    s.origin = o; s.req = std::move(r); s.async = true; s.op = op; s.tensor = tensor; s.tensorShares = tensorShares;
    s.wgmma = wgmma;
    u64 id = alloc(std::move(s));
    route(t, id);
    return id;
  }

  // SmMem.letGo: fence f may go at `at` as far as its warp's requests go.
  void letGo(u64 f, u64 at) {
    auto it = gates.find(f);
    if (it == gates.end()) { pushDone(at, f); return; }
    if (it->second.left == 0) {
      u64 when = std::max(at, it->second.at.at(it->second.last, Drained::load));
      gates.erase(it);
      pushDone(when, f);
    } else it->second.warpAt = at;
  }

  // SmMem.ungate: request id delivered at t.
  void ungate(u64 t, u64 id) {
    auto it = gating.find(id);
    if (it == gating.end()) return;
    std::vector<u64> fs = std::move(it->second);
    gating.erase(it);
    for (u64 f : fs) {
      auto g = gates.find(f);
      if (g == gates.end()) continue;
      g->second.left -= 1;
      g->second.last = std::max(g->second.last, t);
      if (g->second.left == 0 && g->second.warpAt) {
        u64 when = std::max(*g->second.warpAt, g->second.at.at(g->second.last, Drained::load));
        gates.erase(g);
        pushDone(when, f);
      }
    }
  }

  u64 fence(u64 t, Origin o, u64 cost, bool hasDrain, u64 afterLoad, u64 afterAtomic, u64 floor, bool smWide) {
    ReqState s;
    s.origin = o; s.fence = true; s.req = std::make_shared<MReq>();
    u64 id = alloc(std::move(s));
    FenceAt f;
    f.t = t; f.cost = cost; f.floor = floor; f.hasDrain = hasDrain; f.afterLoad = afterLoad; f.afterAtomic = afterAtomic;
    if (smWide) {
      // SmMem.fence's `sm`: every global or local request in flight on the SM, all warps'.
      Gate g;
      g.at = f;
      for (u64 i = 0; i < reqs.size(); ++i) {
        const ReqState& r = reqs[i];
        if (i == id || !r.req || r.fence || r.code || r.async) continue;
        if (r.req->space != Space::global && r.req->space != Space::local) continue;
        g.left += 1;
        gating[i].push_back(id);
      }
      if (g.left != 0) gates[id] = g;
    }
    WarpMem& w = warp(o.slot);
    if (w.queued == 0 && w.inflight == 0) {
      settleWarp(o.slot);
      auto it = lastDone.find(o.slot);
      std::pair<u64, Drained> ld = it != lastDone.end() ? it->second : std::make_pair(u64(0), Drained::load);
      lastDone[o.slot] = {ld.first, Drained::load};
      u64 d = ld.second == Drained::load ? ld.first : t;
      letGo(id, hasDrain ? f.at(d, ld.second) : t + cost + floor);
    } else {
      f.kind = w.writes > 0 ? Drained::atomic : w.stores > 0 ? Drained::write : Drained::load;
      w.fences.push_back({id, f});
    }
    return id;
  }

  void complete(u64 id, u64 ready) {
    ReqState& r = reqs[id];
    r.parts -= 1;
    r.ready = std::max(r.ready, ready);
    if (r.parts == 0) pushDone(r.ready, id);
  }

  void passed(u64 id) {
    ReqState& r = reqs[id];
    r.toOrder -= 1;
    if (r.toOrder == 0 && !r.async) {
      WarpMem& w = warp(r.origin.slot);
      w.unordered -= 1;
      settleWarp(r.origin.slot);
    }
  }

  bool gated(u64 id) {
    const ReqState& r = reqs[id];
    auto it = warps.find(r.origin.slot);
    WarpMem w = it != warps.end() ? it->second : WarpMem{};
    bool anyEarlier = false, earlierAcquire = false;
    for (u64 j : mio[2 * r.origin.smsp + (1 - queueOf(r.req->space))]) {
      if (reqs[j].origin.slot == r.origin.slot && reqs[j].issued < r.issued) {
        anyEarlier = true;
        if (reqs[j].req->acquire()) earlierAcquire = true;
      }
    }
    return w.acquiring > 0 || earlierAcquire || (r.req->release() && (anyEarlier || w.inflight > 0));
  }

  u64 sectorKey(u64 line, u64 s) const { return line * (c.lineBytes / c.sectorBytes) + s; }

  void countSectors(u64 line, u64 mask, bool write, int d) {
    for (u64 s = 0; s < c.lineBytes / c.sectorBytes; ++s) {
      if (!(mask >> s & 1)) continue;
      u64 k = sectorKey(line, s);
      auto bump = [&](std::unordered_map<u64, u64>& h) {
        auto it = h.find(k);
        int64_t n = (it != h.end() ? (int64_t)it->second : 0) + d;
        if (n <= 0) { if (it != h.end()) h.erase(it); }
        else h[k] = (u64)n;
      };
      bump(pending);
      if (write) bump(pendingWrites);
    }
  }

  u64 busy(u64 line, u64 mask, bool writes, u64 atLeast = 1) const {
    const auto& h = writes ? pendingWrites : pending;
    u64 out = 0;
    for (u64 s = 0; s < c.lineBytes / c.sectorBytes; ++s) {
      if (!(mask >> s & 1)) continue;
      auto it = h.find(sectorKey(line, s));
      if ((it != h.end() ? it->second : 0) >= atLeast) out |= u64(1) << s;
    }
    return out;
  }

  void sendLine(u64 t, u64 id, const LineAccess& g, u64 fills, std::vector<u64> waiters = {}) {
    const ReqState& r = reqs[id];
    const MReq& req = *r.req;
    bool write = req.writes();
    u64 n = popcount(g.sectors);
    u64 bytes = req.op == Op::ld ? 0 : req.op == Op::st ? n * c.sectorBytes : g.lanes.size() * req.bytes;
    u64 cost = (req.op == Op::ld || req.op == Op::st) ? bytes
                                                       : (bytes * c.xbarWriteBytes + c.xbarRed - 1) / std::max<u64>(c.xbarRed, 1);
    // Pruned at the event's own time (`t0`), as the engine's.
    const u64 t0 = t;
    auto wo = writeOut.find(g.line);
    t = std::max(t, wo != writeOut.end() ? wo->second : 0);
    u64 last = take(SmRes::xout, t, cost).second;
    if (write) {
      if (writeOut.size() >= 4096)
        for (auto it = writeOut.begin(); it != writeOut.end();) it = it->second > t0 ? std::next(it) : writeOut.erase(it);
      writeOut[g.line] = last;
    }
    reqs[id].departAt = std::max(reqs[id].departAt, last);
    SmTxn x;
    x.req = id; x.line = g.line; x.sectors = g.sectors; x.fills = fills; x.write = write; x.waiters = std::move(waiters);
    u64 txn = allocTxn(std::move(x));
    countSectors(g.line, g.sectors, write, 1);
    u64 slice = spread(g.line, c.slices);
    u64 home = slice * c.partitions / c.slices;
    u64 near = c.nearPartition.at(sm);
    long copy = (home != near && c.farCopies && !write && busy(g.line, g.sectors, true) == 0)
                    ? (long)copySlice(c, g.line, near) : -1;
    Msg m;
    m.kind = Msg::line;
    m.x.key = Key{sm, id, 0};
    m.x.txn = txn; m.x.op = req.op; m.x.reqBytes = req.bytes; m.x.line = g.line; m.x.sectors = g.sectors;
    m.x.nLanes = g.lanes.size(); m.x.slice = slice; m.x.copy = copy; m.x.bytes = bytes; m.x.code = reqs[id].code;
    send(last, std::move(m));
  }

  void asyncWriteLine(u64 t, u64 id, const LineAccess& g) {
    u64 n = popcount(g.sectors);
    passed(id);
    if (reqs[id].req->op == Op::st) { counters.globalStRequests += 1; counters.globalStSectors += n; }
    else { counters.globalAtomSectors += n; l1.invalidate(g.line, g.sectors); }
    sendLine(t, id, g, 0);
  }

  // issueCode: a code line's refill, timed through the L2 like a load of all its sectors.
  u64 issueCode(u64 t, Origin o, u64 addr) {
    auto r = std::make_shared<MReq>();
    r->space = Space::global; r->op = Op::ld; r->bytes = 4; r->mask = 1; r->addr[0] = addr;
    ReqState s;
    s.origin = o; s.req = r; s.parts = 1; s.code = true;
    u64 id = alloc(std::move(s));
    LineAccess g;
    g.line = addr / c.lineBytes;
    g.sectors = (u64(1) << (c.lineBytes / c.sectorBytes)) - 1;
    sendLine(t, id, g, 0);
    return id;
  }

  // Sm.lean's `tagAt`: a routed line's tag event no sooner than the line's latest one.
  void tagAt(u64 t, u64 id, LineAccess g) {
    auto lt = lastTag.find(g.line);
    t = std::max(t, lt != lastTag.end() ? lt->second : 0);
    if (lastTag.size() >= 4096)
      for (auto it = lastTag.begin(); it != lastTag.end();) it = it->second > t ? std::next(it) : lastTag.erase(it);
    lastTag[g.line] = t;
    pushTag(t, id, std::move(g));
  }
  void pushTag(u64 t, u64 id, LineAccess g) {
    SmEv e; e.kind = SmEv::tag; e.req = id; e.g = std::move(g);
    push(t, std::move(e));
  }
  void pushBank(u64 t, u64 id, u64 cta, uint32_t lanes, Key key, ReqPtr r) {
    SmEv e; e.kind = SmEv::bank; e.req = id; e.cta = cta; e.lanes = lanes; e.key = key; e.r = std::move(r);
    push(t, std::move(e));
  }

  void route(u64 t, u64 id) {
    ReqState& r0 = reqs[id];
    ReqPtr req = r0.req;
    Origin o = r0.origin;
    bool async = r0.async;
    Key key{sm, id, 0};
    if (!async) releaseHeld(t, o.slot);
    switch (req->space) {
      case Space::global: {
        auto groups = coalesce(c.sectorBytes, c.lineBytes, req->bytes, req->mask, req->addr.data());
        reqs[id].parts = groups.size();
        reqs[id].toOrder = groups.size() + 1;
        passed(id);
        if (groups.empty()) pushDone(t, id);
        for (auto& g : groups) {
          if (async && req->writes()) asyncWriteLine(t, id, g);
          else if (async) pushTag(t, id, g);
          else {
            u64 cyc = std::max<u64>(1, (popcount(g.sectors) + c.l1TagSectors - 1) / std::max<u64>(1, c.l1TagSectors));
            u64 tt = (u64)ports[resIndex(SmRes::tag)].reserve(t, cyc);
            tagAt(tt, id, g);
          }
        }
        break;
      }
      case Space::local: {
        u64 window = (sm * 65536 + o.slot) * 32 * ((localBytes + 3) / 4 * 4);
        u64 wordsPer = std::max<u64>(1, req->bytes / 4);
        std::vector<u64> taddrs(32 * wordsPer, 0);
        std::vector<bool> has(32 * wordsPer, false);
        for (u64 l = 0; l < 32; ++l)
          for (u64 k = 0; k < wordsPer; ++k)
            if (req->has((int)l)) {
              u64 a = req->addr[l] + 4 * k;
              taddrs[l * wordsPer + k] = localBase + window + a / 4 * 128 + l * 4 + a % 4;
              has[l * wordsPer + k] = true;
            }
        // The coalescer over the interleaved words (more than 32 "lanes" for wide accesses).
        std::vector<LineAccess> groups;
        for (u64 i = 0; i < taddrs.size(); ++i) {
          if (!has[i]) continue;
          u64 bytes = std::min<u64>(req->bytes, 4);
          u64 a = taddrs[i];
          u64 line = a / c.lineBytes, off = a % c.lineBytes;
          u64 m = sectorRange(off / c.sectorBytes, (std::min(off + std::max<u64>(bytes, 1), c.lineBytes) - 1) / c.sectorBytes);
          long gi = -1;
          if (!groups.empty() && groups.back().line == line) gi = (long)groups.size() - 1;
          else
            for (size_t k = 0; k < groups.size(); ++k)
              if (groups[k].line == line) { gi = (long)k; break; }
          bool first = i % wordsPer == 0;
          if (gi >= 0) {
            groups[gi].sectors |= m;
            if (first) groups[gi].lanes.push_back((uint8_t)(i / wordsPer));
          } else {
            LineAccess g;
            g.line = line; g.sectors = m;
            if (first) g.lanes.push_back((uint8_t)(i / wordsPer));
            groups.push_back(std::move(g));
          }
        }
        reqs[id].parts = groups.size();
        reqs[id].toOrder = groups.size() + 1;
        passed(id);
        if (groups.empty()) pushDone(t, id);
        for (auto& g : groups) {
          u64 cyc = std::max<u64>(1, (popcount(g.sectors) + c.l1TagSectors - 1) / std::max<u64>(1, c.l1TagSectors));
          u64 tt = (u64)ports[resIndex(SmRes::tag)].reserve(t, cyc);
          tagAt(tt, id, g);
        }
        break;
      }
      case Space::shared: {
        reqs[id].parts = 1;
        reqs[id].toOrder = 1;
        pushBank(t, id, o.cta, req->mask, key, req);
        break;
      }
      case Space::sharedCluster: {
        auto parts = clusterParts(o.cta, *req, Space::shared, false);
        reqs[id].parts = parts.size();
        reqs[id].toOrder = parts.size() + 1;
        passed(id);
        if (parts.empty()) pushDone(t, id);
        for (size_t i = 0; i < parts.size(); ++i) {
          Key pkey{sm, id, i};
          if (parts[i].sm == sm) pushBank(t, id, parts[i].cta, parts[i].lanes, pkey, parts[i].req);
          else pushSend(t, pkey, parts[i].req, parts[i].sm, parts[i].cta, parts[i].lanes);
        }
        break;
      }
      case Space::tmem: {
        // The SM's own tensor memory; a CTA pair's peer's (past 2^24) is reached over the network.
        bool own = false, peer = false;
        auto look = [&](u64 a) { (a < (u64(1) << 24) ? own : peer) = true; };
        if (!req->wide.empty()) for (u64 a : req->wide) look(a);
        else for (int l = 0; l < 32; ++l) if (req->has(l)) look(req->addr[l]);
        if (peer && !req->wide.empty()) throw std::runtime_error("tsim: a wide request to a CTA pair's tensor memory");
        auto parts = peer ? clusterParts(o.cta, *req, Space::tmem, true) : std::vector<ClusterPart>{};
        u64 n = parts.size() + (own ? 1 : 0);
        reqs[id].parts = n;
        reqs[id].toOrder = n + 1;
        passed(id);
        if (n == 0) pushDone(t, id);
        if (own) {
          SmEv e; e.kind = SmEv::tmem; e.req = id;
          push(t + c.tmemLatency, std::move(e));
        }
        for (size_t i = 0; i < parts.size(); ++i) {
          if (parts[i].sm == sm) throw std::runtime_error("tcgen05: a CTA pair on one SM");
          pushSend(t, Key{sm, id, i}, parts[i].req, parts[i].sm, parts[i].cta, parts[i].lanes);
        }
        break;
      }
      default:
        throw std::runtime_error("tsim: shared::cluster and other spaces are not ported yet");
    }
    if (req->sharedMask != 0) {
      auto part = std::make_shared<MReq>(*req);
      part->space = Space::shared;
      part->mask = req->sharedMask;
      std::copy(req->sharedAddr.begin(), req->sharedAddr.end(), part->addr.begin());
      part->sharedMask = 0;
      reqs[id].parts += 1;
      reqs[id].toOrder += 1;
      pushBank(t, id, o.cta, part->mask, Key{sm, id, 1000}, part);
    }
  }

  // clusterParts: a shared::cluster (or a CTA pair's tensor-memory) request split by the CTA each lane names.
  std::vector<ClusterPart> clusterParts(u64 cta, const MReq& req, Space space, bool tmemPeer) const {
    std::pair<u64, u64> cl{0, 0};
    if (!dir->solo) {
      auto it = dir->rank.find({sm, cta});
      if (it == dir->rank.end()) throw std::runtime_error("shared::cluster access from a CTA with no cluster rank");
      cl = it->second;
    }
    std::vector<std::pair<u64, uint32_t>> groups;
    for (int l = 0; l < 32; ++l) {
      if (!req.has(l)) continue;
      u64 a = req.addr[l];
      if (tmemPeer) { if (a < (u64(1) << 24)) continue; a -= u64(1) << 24; }
      u64 k = clusterRank(a);
      bool found = false;
      for (auto& g : groups)
        if (g.first == k) { g.second |= 1u << l; found = true; break; }
      if (!found) groups.push_back({k, 1u << l});
    }
    std::vector<ClusterPart> out;
    for (auto& [k, lanes] : groups) {
      std::pair<u64, u64> where;
      if (dir->solo) {
        if (k != 0) throw std::runtime_error("shared::cluster access to a rank not in the cluster");
        where = {sm, cta};
      } else {
        auto it = dir->slot.find({cl.first, k});
        if (it == dir->slot.end()) throw std::runtime_error("shared::cluster access to a rank not in the cluster");
        where = it->second;
      }
      auto part = std::make_shared<MReq>(req);
      part->space = space;
      part->mask = lanes;
      part->wide.clear();
      for (int l = 0; l < 32; ++l)
        if (lanes >> l & 1) {
          u64 a = req.addr[l];
          if (tmemPeer) a -= u64(1) << 24;
          part->addr[l] = clusterOffset(a);
        }
      part->sharedMask = 0;
      out.push_back({where.first, where.second, lanes, part});
    }
    return out;
  }

  void pushSend(u64 t, Key key, std::shared_ptr<MReq> part, u64 to, u64 cta, uint32_t lanes) {
    auto p = std::make_shared<PeerReq>();
    p->key = key; p->req = *part; p->to = to; p->cta = cta;
    for (int l = 0; l < 32; ++l)
      if (lanes >> l & 1) p->lanes.push_back((uint8_t)l);
    SmEv e; e.kind = SmEv::send; e.peer = p;
    push(t, std::move(e));
  }

  static uint32_t maskOf(const std::vector<uint8_t>& lanes) {
    uint32_t m = 0;
    for (uint8_t l : lanes) m |= 1u << l;
    return m;
  }

  void sendStage(u64 t, const PeerReq& x) {
    u64 bytes = pairTensor(x.req) ? 0 : x.lanes.size() * x.req.bytes;
    u64 last = take(SmRes::dsOut, t, bytes).second;
    counters.dsmemBytes += bytes;
    passed(x.key.req);
    Msg m;
    m.kind = Msg::peer;
    m.p = x;
    send(last, std::move(m));
  }

  void remoteStage(u64 t, const PeerReq& x) {
    if (x.req.space == Space::tmem) {
      Msg m;
      m.kind = Msg::peerAnswer; m.key = x.key; m.nResp = x.req.returns() ? x.lanes.size() : 0; m.pair = true;
      send(t + c.tmemLatency, std::move(m));
      return;
    }
    uint32_t lanes = maskOf(x.lanes);
    auto [w, cost, conflicts] = bankCost(x.req, lanes);
    u64 last = pairTensor(x.req) ? take(SmRes::tensor, t, (w - conflicts) * c.wavefrontCycles).second
                                 : take(SmRes::data, t, cost).second;
    countBank(w, conflicts);
    performShared(t, x.cta, x.req, lanes);
    Msg m;
    m.kind = Msg::peerAnswer; m.key = x.key; m.nResp = x.req.returns() ? x.lanes.size() : 0; m.pair = pairTensor(x.req);
    send(last, std::move(m));
  }

  // The sub-partition's address port counts thousandths of a cycle: an instruction takes `addressInterval`; a global
  // store also moves its data through it (`storeRegCycles` per 32-bit register); a shared access moves its lanes'
  // bytes through the sub-partition's data path, a load at `subLoadBytes` a thousand cycles beside its address, a
  // store at `subStoreBytes` after it.
  static constexpr Rate kAddr{1000, 1};
  u64 addrTicks(const MReq& r) const {
    u64 base = 1000 * c.addressInterval;
    if (r.space == Space::global && r.op == Op::st) return base + 1000 * c.storeRegCycles * wordsOf(r.bytes);
    if (r.space != Space::shared || (r.op != Op::ld && r.op != Op::st)) return base;
    u64 bytes = (u64)__builtin_popcountll(r.mask) * r.bytes;
    if (r.op == Op::ld)
      return c.subLoadBytes ? std::max(base, (bytes * 1000000 + c.subLoadBytes - 1) / c.subLoadBytes) : base;
    return base + (c.subStoreBytes ? (bytes * 1000000 + c.subStoreBytes - 1) / c.subStoreBytes : 0);
  }

  void dispatch(u64 t) {
    armed = false;
    long pick = -1;
    u64 best = t;
    u64 nq = 2 * c.smsps;
    for (u64 k = 0; k < nq; ++k) {
      u64 qi = (rr + k) % nq;
      u64 q = qi / 2;
      if (mio[qi].empty()) continue;
      u64 id = mio[qi][0];
      if (gated(id)) continue;
      const MReq& r = *reqs[id].req;
      u64 data = (r.space == Space::shared && r.op == Op::st) ? storesFree - std::min(c.front, storesFree) : t;
      u64 ready = std::max<u64>(std::max(t, data), freeCycle(ports[resIndex(SmRes::addr, q)], kAddr));
      if (pick < 0 || ready < best) { pick = (long)qi; best = ready; }
    }
    if (pick < 0) return;
    if (best > t) { arm(best); return; }
    u64 qi = (u64)pick, q = qi / 2;
    u64 id = mio[qi][0];
    mio[qi].erase(mio[qi].begin());
    rr = qi + 1;
    const ReqState& r = reqs[id];
    WarpMem& w = warp(r.origin.slot);
    w.queued -= 1;
    w.inflight += 1;
    if (r.req->acquire()) w.acquiring += 1;
    u64 a = tsim::take(ports[resIndex(SmRes::addr, q)], kAddr, t, addrTicks(*r.req)).first;
    u64 s0 = (u64)ports[resIndex(SmRes::lsu)].reserve(a, c.lsuInterval);
    route(std::max(s0, r.issued + c.front), id);
    for (auto& m : mio)
      if (!m.empty()) { arm(t + 1); break; }
  }

  void tagStage(u64 t, u64 id, const LineAccess& g) {
    const ReqState& r = reqs[id];
    const MReq& req = *r.req;
    u64 n = popcount(g.sectors);
    bool isLocal = req.space == Space::local;
    // Sent back, a warp's request into the line's queue of those sent back (Sm.lean's tag stage).
    auto back = [&]() {
      if (!r.async) {
        auto& w = lineWait[g.line];
        if (std::find(w.begin(), w.end(), id) == w.end()) w.push_back(id);
      }
      pushTag(t + c.wavefrontCycles, id, g);
    };
    if (!r.async) {
      auto it = lineWait.find(g.line);
      if (it != lineWait.end() && !it->second.empty() && it->second[0] != id) { back(); return; }
    }
    auto blocked = mshrBlocked.find(g.line);
    if (blocked != mshrBlocked.end() && blocked->second != id) { back(); return; }
    if (req.op == Op::ld && !(bypassL1(req) || r.async) && !mshr.count(g.line) &&
        l1.present(g.line, g.sectors) != g.sectors && mshr.size() >= c.l1Mshrs) {
      mshrBlocked[g.line] = id;
      back();
      return;
    }
    if (blocked != mshrBlocked.end() && blocked->second == id) mshrBlocked.erase(g.line);
    if (req.writes() && !r.async) {
      auto it = mshr.find(g.line);
      if (it != mshr.end())
        for (auto& [tx, _] : it->second)
          if (!txns[tx].waiters.empty()) {
            mshrBlocked[g.line] = id;  // the line held for the write (Sm.lean's tag stage)
            back();
            return;
          }
    }
    {
      auto it = lineWait.find(g.line);
      if (it != lineWait.end()) {
        auto& w = it->second;
        w.erase(std::remove(w.begin(), w.end(), id), w.end());
        if (w.empty()) lineWait.erase(it);
      }
    }
    passed(id);
    switch (req.op) {
      case Op::ld: {
        if (isLocal) counters.localLdSectors += n;
        else { counters.globalLdRequests += 1; counters.globalLdSectors += n; }
        if ((bypassL1(req) || r.async) && !isLocal) { sendLine(t, id, g, 0); return; }
        u64 written = busy(g.line, g.sectors, true);
        u64 valid = l1.present(g.line, g.sectors);
        std::vector<std::pair<u64, u64>> pend;
        if (auto it = mshr.find(g.line); it != mshr.end()) pend = it->second;
        u64 merged = 0;
        std::vector<std::pair<u64, u64>> waitOn;
        for (auto& [tx, mask] : pend) {
          u64 alone = mask ^ busy(g.line, mask, false, 2);
          u64 want = g.sectors & alone;
          want = want ^ (want & (written | merged));
          if (want != 0) { waitOn.push_back({tx, want}); merged |= want; }
        }
        u64 unanswered = busy(g.line, g.sectors, false);
        u64 hit = valid ^ (valid & (unanswered | merged | written));
        u64 fresh = g.sectors ^ (hit | merged);
        l1.touch(g.line);
        counters.globalLdHitSectors += popcount(hit);
        u64 parts = (hit != 0 ? 1 : 0) + waitOn.size() + (fresh != 0 ? 1 : 0);
        reqs[id].parts = reqs[id].parts + parts - 1;
        if (hit != 0) {
          u64 last = take(SmRes::data, t, c.wavefrontCycles).second;
          complete(id, last + c.backL1);
        }
        for (auto& [tx, want] : waitOn) txns[tx].waiters.push_back(id);
        if (fresh != 0) {
          u64 tid = freeTxns.empty() ? txns.size() : freeTxns.back();
          pend.push_back({tid, fresh});
          mshr[g.line] = pend;
          LineAccess f;
          f.line = g.line; f.sectors = fresh;
          if (!isLocal)
            for (uint8_t l : g.lanes) {
              u64 a = req.addr[l];
              if ((fresh >> (a % c.lineBytes / c.sectorBytes)) & 1) f.lanes.push_back(l);
            }
          sendLine(t, id, f, fresh);
        }
        return;
      }
      case Op::st: {
        if (isLocal) counters.localStSectors += n;
        else { counters.globalStRequests += 1; counters.globalStSectors += n; }
        if (!r.async) {
          if (c.storeInvalidates) l1.invalidate(g.line, g.sectors);
          else { u64 a, b; l1.fill(g.line, g.sectors, false, a, b); }
        }
        if (isLocal) { LineAccess f = g; f.lanes.clear(); sendLine(t, id, f, 0); }
        else sendLine(t, id, g, 0);
        return;
      }
      case Op::atom: case Op::red:
        counters.globalAtomSectors += n;
        l1.invalidate(g.line, g.sectors);
        sendLine(t, id, g, 0);
        return;
      case Op::mbar: throw std::runtime_error("an mbarrier object lives in shared memory");
    }
  }

  // bankCost: the data port's wavefronts for the lanes, the cycles they take, the bank conflicts.
  std::tuple<u64, u64, u64> bankCost(const MReq& r, uint32_t lanes) const {
    auto [w, ideal] = wavefronts(c.banks, c.bankBytes, r.bytes, lanes & r.mask, r.addr.data());
    u64 per = (r.op == Op::atom || r.op == Op::red || r.op == Op::mbar) ? c.smemAtomInterval : c.wavefrontCycles;
    return {w, w * per + (wideLoad(r) ? c.wideLoadCycles : 0), w - ideal};
  }

  // SmMem's wideLoad: a shared load of 16 bytes a lane.
  static bool wideLoad(const MReq& r) { return r.op == Op::ld && r.bytes >= 16;
  }

  void countBank(u64 w, u64 conflicts) {
    counters.sharedWavefronts += w;
    counters.sharedBankConflicts += conflicts;
  }

  // performShared: the lanes perform on the CTA's shared memory: its mbarrier words change, and a write to a
  // barrier a try_wait is held on wakes it.
  void performShared(u64 t, u64 cta, const MReq& r, uint32_t lanes) {
    lanes &= r.mask;
    if (r.op == Op::mbar)
      for (int l = 0; l < 32; ++l)
        if (lanes >> l & 1) {
          u64& w = mbar[{cta, r.addr[l]}];
          try {
            w = MBarWord::apply(r, w);
          } catch (const std::exception& e) {
            char buf[256];
            snprintf(buf, sizeof buf, " (cycle %llu, SM %llu, CTA index %llu, barrier at %#llx, op %u a=%u b=%u c=%u, word %#llx)",
                     (unsigned long long)t, (unsigned long long)sm, (unsigned long long)cta, (unsigned long long)r.addr[l],
                     (unsigned)r.sub, r.a, r.b, r.c, (unsigned long long)w);
            throw std::runtime_error(e.what() + std::string(buf));
          }
          if (getenv("TSIM_TRACE_MBAR"))
            fprintf(stderr, "mbar cycle %llu SM %llu CTA %llu at %#llx op %u a=%u b=%u -> %#llx\n", (unsigned long long)t,
                    (unsigned long long)sm, (unsigned long long)cta, (unsigned long long)r.addr[l], (unsigned)r.sub, r.a, r.b,
                    (unsigned long long)w);
        }
    if (r.writes() && !held.empty())
      for (int l = 0; l < 32; ++l) {
        if (!(lanes >> l & 1)) continue;
        auto it = held.find({cta, r.addr[l]});
        if (it == held.end()) continue;
        std::vector<Held> hs = std::move(it->second);
        held.erase(it);
        for (auto& h : hs) pushBank(t + c.tryWaitWake, h.req, h.cta, h.lanes, h.key, h.r);
      }
  }

  bool tryWaitHeld(u64 cta, const MReq& r, uint32_t lanes) const {
    long want = -1;
    if (r.hint)
      for (auto& o : *r.hint)
        if (o.rfind("want", 0) == 0) {
          try { want = std::stol(o.substr(4)); } catch (...) { return false; }
          break;
        }
    if (want < 0) return false;
    lanes &= r.mask;
    for (int l = 0; l < 32; ++l) {
      if (!(lanes >> l & 1)) continue;
      auto it = mbar.find({cta, r.addr[l]});
      u64 w = it != mbar.end() ? it->second : 0;
      if ((long)(w >> 63) != want) return false;
    }
    return true;
  }

  void bankStage(u64 t, u64 id, u64 cta, uint32_t lanes, const Key& key, const ReqPtr& rp) {
    const MReq& r = *rp;
    auto [w, cost, conflicts] = bankCost(r, lanes);
    if (reqs[id].tensor) {
      u64 shares = std::max<u64>(reqs[id].tensorShares, 1);
      u64 busyC = ((w - conflicts) * c.wavefrontCycles + reqs[id].tensorShares - 1) / shares;
      counters.tensorPortMax += busyC;
      auto [start, last] = take(SmRes::tensor, t, busyC);
      if (c.wgmmaOperandData > 0 && reqs[id].wgmma) {
        SmEv e; e.kind = SmEv::dataShare; e.cycles = (busyC * c.wgmmaOperandData + 999) / 1000;
        push(start, std::move(e));
      }
      performShared(t, cta, r, lanes);
      passed(id);
      complete(id, last + c.backShared);
      return;
    }
    u64 last = take(SmRes::data, t, cost).second;
    if (r.op == Op::st) storesFree = std::max(storesFree, last);
    if (c.tryWaitLimit > 0 && r.hasHint("TRYWAIT")) {
      bool first = !reqs[id].heldUntil.has_value();
      u64 deadline = reqs[id].heldUntil.value_or(t + c.tryWaitLimit);
      auto wi = warps.find(reqs[id].origin.slot);
      bool alone = (wi != warps.end() ? wi->second.inflight : 0) <= 1;
      if (t < deadline && alone && tryWaitHeld(cta, r, lanes)) {
        uint32_t lm = lanes & r.mask;
        if (lm != 0) {
          u64 a = r.addr[__builtin_ctz(lm)];
          reqs[id].heldUntil = deadline;
          held[{cta, a}].push_back(Held{id, cta, lanes, key, rp, deadline});
          if (first) {
            SmEv e; e.kind = SmEv::tryWaitEnd; e.cta = cta; e.addr = a; e.req = id; e.deadline = deadline;
            push(deadline, std::move(e));
          }
          return;
        }
      }
    }
    countBank(w, conflicts);
    // A barrier phase test (a try_wait or test_wait, its request marked with the phase its lanes wait past, `want`)
    // answers here: its first lane's barrier past that phase.
    {
      uint32_t lm = lanes & r.mask;
      long want = -1;
      if (r.hint)
        for (auto& o : *r.hint)
          if (o.rfind("want", 0) == 0) want = std::stol(o.substr(4));
      if (lm != 0 && want >= 0) {
        auto it = mbar.find({cta, r.addr[__builtin_ctz(lm)]});
        u64 word = it != mbar.end() ? it->second : 0;
        reqs[id].answer = (long)(word >> 63) != want ? 1 : 0;
      }
    }
    performShared(t, cta, r, lanes);
    passed(id);
    complete(id, last + c.backShared + (wideLoad(r) ? c.wideLoadLatency : 0));
  }

  void tryWaitEnd(u64 t, u64 cta, u64 addr, u64 id, u64 deadline) {
    auto it = held.find({cta, addr});
    if (it == held.end()) return;
    auto& hs = it->second;
    long k = -1;
    for (size_t i = 0; i < hs.size(); ++i)
      if (hs[i].req == id && hs[i].deadline == deadline) { k = (long)i; break; }
    if (k < 0) return;
    Held h = hs[k];
    std::vector<Held> rest;
    for (auto& x : hs)
      if (!(x.req == id && x.deadline == deadline)) rest.push_back(x);
    if (rest.empty()) held.erase(it);
    else it->second = rest;
    pushBank(t, h.req, h.cta, h.lanes, h.key, h.r);
  }

  void arriveStage(u64 t, const Msg& msg) {
    switch (msg.kind) {
      case Msg::answer: {
        SmTxn x = txns[msg.txn];
        const ReqState& r = reqs[x.req];
        freeTxns.push_back(msg.txn);
        countSectors(x.line, x.sectors, x.write, -1);
        u64 bytes = r.req->op == Op::ld ? popcount(x.sectors) * c.sectorBytes
                    : r.req->op == Op::atom ? msg.nResp * r.req->bytes : 0;
        u64 l = take(SmRes::xin, t, bytes).second;
        if (r.code) { complete(x.req, l); return; }
        if (!r.req->returns()) { complete(x.req, l); return; }
        if (x.fills != 0) {
          auto it = mshr.find(x.line);
          std::vector<std::pair<u64, u64>> rest;
          if (it != mshr.end())
            for (auto& e : it->second)
              if (e.first != msg.txn) rest.push_back(e);
          u64 a, b;
          l1.fill(x.line, x.fills, false, a, b);
          if (rest.empty()) mshr.erase(x.line);
          else mshr[x.line] = rest;
        }
        if (r.async && x.fills == 0) { complete(x.req, l); return; }
        u64 last = take(SmRes::data, l, c.wavefrontCycles).second;
        u64 ready = last + c.backL1;
        complete(x.req, ready);
        for (u64 w : x.waiters) complete(w, ready);
        return;
      }
      case Msg::peer: {
        SmEv e; e.kind = SmEv::remote; e.peer = std::make_shared<PeerReq>(msg.p);
        push(t, std::move(e));
        return;
      }
      case Msg::peerAnswer: {
        const ReqState& r = reqs[msg.key.req];
        u64 l = take(SmRes::dsIn, t, pairTensor(*r.req) ? 0 : msg.nResp * r.req->bytes).second;
        complete(msg.key.req, l + c.backShared);
        return;
      }
      default: throw std::runtime_error("a line request delivered to an SM");
    }
  }

  Delivery finish(u64 t, u64 id) {
    ReqState r = std::move(reqs[id]);
    reqs[id] = ReqState{};
    delivered.push_back(id);
    Delivery d;
    d.id = id; d.origin = r.origin; d.at = t; d.fence = r.fence; d.answer = r.answer;
    if (r.fence || r.code || r.async) return d;
    WarpMem& w = warp(r.origin.slot);
    Drained kind = drainedOf(*r.req);
    w.inflight -= 1;
    if (r.req->acquire()) w.acquiring -= 1;
    if (kind == Drained::atomic) w.writes -= 1;
    if (kind == Drained::write) w.stores -= 1;
    bool drained = w.queued == 0 && w.inflight == 0 && !w.fences.empty();
    lastDone[r.origin.slot] = {t, drained ? Drained::load : kind};
    if (w.queued == 0 && w.inflight == 0) {
      for (auto& [f, at] : w.fences) letGo(f, at.at(t));
      w.fences.clear();
    }
    settleWarp(r.origin.slot);
    ungate(t, id);
    arm(t);
    return d;
  }

  // advance: run the events up to cycle t; the requests delivered, in delivery order.
  std::vector<Delivery> advance(u64 t) {
    freeReqs.insert(freeReqs.end(), delivered.begin(), delivered.end());
    delivered.clear();
    std::vector<Delivery> out;
    u64 at;
    while (events.minKey(at) && at <= t) {
      SmEv e = events.pop();
      switch (e.kind) {
        case SmEv::dispatch: dispatch(at); break;
        case SmEv::tag: tagStage(at, e.req, e.g); break;
        case SmEv::bank: bankStage(at, e.req, e.cta, e.lanes, e.key, e.r); break;
        case SmEv::dataShare: take(SmRes::data, at, e.cycles); break;
        case SmEv::tmem: passed(e.req); complete(e.req, at); break;
        case SmEv::send: sendStage(at, *e.peer); break;
        case SmEv::remote: remoteStage(at, *e.peer); break;
        case SmEv::tryWaitEnd: tryWaitEnd(at, e.cta, e.addr, e.req, e.deadline); break;
        case SmEv::arrive: arriveStage(at, *e.msg); break;
        case SmEv::done: out.push_back(finish(at, e.req)); break;
        default: throw std::runtime_error("tsim: an SM event not ported yet");
      }
    }
    return out;
  }

  void deliverIn(const Stamped& m) {
    SmEv e; e.kind = SmEv::arrive; e.msg = std::make_shared<Msg>(m.body);
    push(m.stamp, std::move(e));
  }
};

}  // namespace tsim
