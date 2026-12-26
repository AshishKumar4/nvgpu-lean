// The asynchronous units: NV.Core.Async's timing (AsyncUnit). The SM's TMA unit (tensor and bulk copies),
// LDGSTS's copy path, the warpgroup MMA unit and the tcgen05 tensor core: when each operation's requests
// issue, what follows each delivery, when groups complete and release their counters. No data: an operation
// is what the recording expanded (`AsyncRec`).
#pragma once
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <tuple>

#include "sm.h"

namespace tsim {

// The numbers the async units time by (`NV.Core.Tsim.params`).
struct AsyncParams {
  u64 smsps = 4, clockMHz = 1000, fma16 = 1, fma8 = 1, fmaTF32 = 1, fma4 = 0, fma4K96 = 0, tcgen05Latency = 0, tcgen05MinCycles = 0,
      tcgen05CopyCycles = 0, tmaIssueBytesPerSec = 0, tmaStoreCreditBytes = 0;
  std::vector<std::pair<u64, u64>> wgmmaLatency, wgmmaLatencyRS;
  explicit AsyncParams(const Json& j) {
    smsps = j["smsps"].num(); clockMHz = j["clockMHz"].num();
    fma16 = j["fmaPerCycle16"].num(); fma8 = j["fmaPerCycle8"].num(); fmaTF32 = j["fmaPerCycleTF32"].num(); fma4 = j["fmaPerCycle4"].num();
    fma4K96 = j.has("fmaPerCycle4K96") ? j["fmaPerCycle4K96"].num() : 0;
    tcgen05Latency = j["tcgen05Latency"].num(); tcgen05MinCycles = j["tcgen05MinCycles"].num();
    tcgen05CopyCycles = j["tcgen05CopyCycles"].num();
    tmaIssueBytesPerSec = j["tmaIssueBytesPerSec"].num(); tmaStoreCreditBytes = j["tmaStoreCreditBytes"].num();
    for (auto& x : j["wgmmaLatency"].a) wgmmaLatency.push_back({x[0].num(), x[1].num()});
    for (auto& x : j["wgmmaLatencyRS"].a) wgmmaLatencyRS.push_back({x[0].num(), x[1].num()});
  }
  // The tensor core's multiply-adds per cycle per SM for an MMA of `bits`-bit inputs (`NV.Core.AsyncUnit.tensorPerSM`).
  u64 perSM(u64 bits, bool k96 = false) const {
    if (k96 && fma4K96 > 0) return fma4K96;
    return bits == 16 ? fma16 : bits == 32 ? fmaTF32 : bits == 4 && fma4 > 0 ? fma4 : fma8;
  }
};

// AsyncUnit.curve: points sorted by x, read piecewise linearly, constant beyond the ends.
inline u64 curve(const std::vector<std::pair<u64, u64>>& pts, u64 x) {
  if (pts.empty()) return 0;
  for (size_t i = 0; i + 1 < pts.size(); ++i) {
    auto [x0, y0] = pts[i];
    auto [x1, y1] = pts[i + 1];
    if (x <= x0) return y0;
    if (x <= x1) {
      u64 d = std::max<u64>(x1 - x0, 1);
      return y1 >= y0 ? y0 + (y1 - y0) * (x - x0) / d : y0 - (y0 - y1) * (x - x0) / d;
    }
  }
  return pts.back().second;
}

// Rate.perSecond.
inline Rate perSecond(u64 unitsPerSec, u64 clockMHz) {
  u64 c = clockMHz * 1000000;
  u64 g = std::gcd(unitsPerSec, c);
  g = std::max<u64>(g, 1);
  return Rate{unitsPerSec / g, c / g};
}

inline bool active(const Req& r) { return !r.lanes.empty(); }
inline u64 activeLanes(const Req& r) { return r.lanes.size(); }

namespace async {

enum class Role : uint8_t { load, store, signal, desc, mmaLoad, mmaStore };

struct Out {
  enum Kind { wb, release, wake, fenceDone } kind = wb;
  u64 sm = 0, slot = 0, at = 0, pc = 0;
  int8_t bar = -1;
};

struct Agent {
  Origin origin;
  const AsyncRec* rec = nullptr;
  AsyncRec::Kind body = AsyncRec::copy;  // a tensor copy becomes a copy once its map is in
  u64 pc = 0;
  uint8_t group = 255;
  u64 inflight = 0;
  bool signalsLeft = true;
  u64 nextSignal = 0;
  std::vector<u64> deps;
  bool started = false;
  u64 readyAt = 0;
  std::optional<u64> groupId, prev, source;
  bool chained = false, held = false, stored = false;
  std::optional<u64> doneAt, computedAt, portAt, readAt;
  u64 copyCycles = 0, loadsLeft = 0, readBy = 0, creditTo = 0;
  const CopyRec& copy() const { return rec->c; }
};

struct GroupRec {
  u64 sm = 0, slot = 0;
  uint8_t kind = 0;
  int8_t bar = -1;
  bool onRead = false;
  u64 remaining = 0, unread = 0, readLatest = 0;
  std::optional<u64> doneAt, prev, next;
  std::vector<u64> ops;
  bool released = false;
  u64 seq = 0;
};

using K2 = std::pair<u64, u64>;
using K3 = std::tuple<u64, u64, u64>;

// AsyncUnit.State, and its operations over the memory system's SM sides.
struct State {
  const AsyncParams& p;
  std::vector<SmMem>& smem;
  u64 nSms;
  std::vector<Agent> agents;
  std::vector<GroupRec> groups;
  std::unordered_map<u64, std::pair<u64, std::pair<Role, u64>>> reqs;  // request id -> agent, role, index
  std::map<K3, std::vector<u64>> open_;
  std::map<K2, std::vector<u64>> wgmma;
  std::vector<u64> waiting;
  std::map<K2, u64> lastMma, lastMmaT, lastMacT;
  std::map<K3, u64> lastMmaTByD, lastByDst;
  std::map<K3, std::vector<u64>> byGroup;
  std::map<K2, std::vector<u64>> ctaCopies;
  struct FenceWait {
    u64 sm, slot;
    std::vector<u64> ids;
    u64 at;
  };
  std::vector<FenceWait> fenceWaits;
  std::vector<Port> tma, gmma;
  u64 copyBytes = 0, mmas = 0;
  std::map<u64, u64> tensorBusy, macs;  // per tensor-core port its cycles; per input width the multiply-adds
  std::map<K3, u64> lastGroup, groupCount;
  std::set<std::pair<u64, u64>> descCached;
  std::map<u64, std::vector<std::pair<u64, std::optional<u64>>>> storeLog;
  std::map<u64, u64> storeHead, storeSent, storeFloor;
  std::unordered_map<u64, std::pair<u64, u64>> storeOf;
  std::map<u64, std::vector<std::pair<u64, u64>>> creditWait;
  std::map<std::tuple<u64, u64, u64, u64>, u64> bySeq;

  State(const AsyncParams& p, std::vector<SmMem>& smem, u64 nSms)
      : p(p), smem(smem), nSms(nSms), tma(nSms), gmma(nSms * p.smsps) {}

  bool owns(u64 id) const { return reqs.count(id) > 0; }

  u64 mmaInterval(const AsyncRec& m) const {
    u64 perSM = p.perSM(m.inBits);
    u64 perSmsp = std::max<u64>(perSM / std::max<u64>(p.smsps, 1), 1);
    return (m.macs + perSmsp - 1) / perSmsp;
  }
  u64 mmaLatency(const AsyncRec& m) const { return curve(m.aRegs ? p.wgmmaLatencyRS : p.wgmmaLatency, m.n); }

  // send: issue request r of agent a for role at t, through the LSU (viaLsu) or the async path.
  void send(u64 t, u64 a, Role role, u64 idx, const Req& r, bool viaLsu = false, u64 credit = 0, bool tensor = false,
            u64 tensorShares = 1, bool wgmmaRead = false) {
    Origin o = agents[a].origin;
    auto mr = std::make_shared<MReq>(MReq::of(r));
    u64 local = viaLsu ? smem[o.sm].issue(t, o, mr, t) : smem[o.sm].issueAsync(t, o, mr, a, tensor, tensorShares, wgmmaRead);
    u64 id = local * nSms + o.sm;
    bool write = r.space == Space::global && !mr->returns() && !viaLsu;
    u64 depart = write ? smem[o.sm].reqs[local].departAt : 0;
    reqs[id] = {a, {role, idx}};
    agents[a].inflight += 1;
    agents[a].readBy = std::max(agents[a].readBy, depart);
    if (write && credit > 0) {
      u64 bytes = activeLanes(r) * r.bytes;
      u64 sent = storeSent[o.sm] + bytes;
      auto& log = storeLog[o.sm];
      storeSent[o.sm] = sent;
      storeOf[id] = {o.sm, log.size()};
      log.push_back({sent, std::nullopt});
      agents[a].creditTo = std::max(agents[a].creditTo, sent - std::min(sent, credit));
    }
  }

  std::optional<std::vector<u64>> family(u64 gi) const {
    const GroupRec& gr = groups[gi];
    std::optional<u64> w;
    if (!gr.ops.empty()) {
      const Agent& g = agents[gr.ops[0]];
      if (g.body == AsyncRec::mma && g.rec->warpInGroup != 0xFFFFFFFFu) w = g.rec->warpInGroup;
    }
    if (!w) return std::vector<u64>{gi};
    if (*w > gr.slot) return std::vector<u64>{gi};
    std::vector<u64> out;
    for (u64 j = 0; j < 4; ++j) {
      if (j == *w) { out.push_back(gi); continue; }
      auto it = bySeq.find({gr.sm, gr.slot - *w + j, gr.kind, gr.seq});
      if (it == bySeq.end()) return std::nullopt;
      out.push_back(it->second);
    }
    return out;
  }

  bool groupDone(u64 gi) const {
    if (groups[gi].remaining != 0) return false;
    auto f = family(gi);
    if (!f) return false;
    for (u64 x : *f)
      if (groups[x].remaining != 0) return false;
    return true;
  }

  void releaseFrom(u64 gi, u64 t, std::vector<Out>& outs) {
    std::optional<u64> cur = gi;
    for (size_t n = 0; n < groups.size(); ++n) {
      if (!cur) break;
      GroupRec& gr = groups[*cur];
      bool met = gr.onRead ? gr.unread == 0 : groupDone(*cur);
      bool prevReleased = !gr.prev || groups[*gr.prev].released;
      if (gr.released || !met || !prevReleased) break;
      gr.released = true;
      if (!gr.onRead) gr.doneAt = t;
      if (gr.bar >= 0) outs.push_back(Out{Out::release, gr.sm, gr.slot, gr.onRead ? std::max(t, gr.readLatest) : t, 0, gr.bar});
      if (gr.kind == 2) outs.push_back(Out{Out::wake, gr.sm, gr.slot, t, 0, -1});
      cur = gr.next;
    }
  }

  std::optional<u64> creditAt(u64 sm, u64 upTo) {
    auto& log = storeLog[sm];
    u64 at = storeFloor[sm];
    for (u64 i = storeHead[sm]; i < log.size(); ++i) {
      auto [cum, done] = log[i];
      if (cum > upTo) break;
      if (!done) return std::nullopt;
      at = std::max(at, *done);
    }
    return at;
  }

  void readDone(u64 t, u64 a, std::vector<Out>& outs) {
    if (agents[a].readAt) return;
    Agent& g = agents[a];
    t = std::max(t, g.readBy);
    if (g.creditTo != 0) {
      auto c = creditAt(g.origin.sm, g.creditTo);
      if (c) t = std::max(t, *c);
      else {
        auto& w = creditWait[g.origin.sm];
        bool has = false;
        for (auto& x : w) has = has || x.first == a;
        if (!has) w.push_back({a, t});
        return;
      }
    }
    agents[a].readAt = t;
    if (auto gi = agents[a].groupId) {
      GroupRec& gr = groups[*gi];
      gr.unread -= 1;
      gr.readLatest = std::max(gr.readLatest, t);
      if (gr.onRead) releaseFrom(*gi, t, outs);
    }
  }

  std::vector<u64> pendingCopies(u64 sm, u64 cta) const {
    std::vector<u64> out;
    auto it = ctaCopies.find({sm, cta});
    if (it != ctaCopies.end())
      for (u64 i : it->second)
        if (!agents[i].doneAt) out.push_back(i);
    return out;
  }

  std::optional<u64> fenceWait(u64 sm, u64 slot, const std::vector<u64>& ids, u64 at) {
    std::vector<u64> pend;
    for (u64 a : ids)
      if (!agents[a].doneAt) pend.push_back(a);
    if (pend.empty()) {
      u64 m = at;
      for (u64 a : ids) m = std::max(m, agents[a].doneAt.value_or(0));
      return m;
    }
    fenceWaits.push_back({sm, slot, pend, at});
    return std::nullopt;
  }

  std::vector<u64> finish(u64 t, u64 a, std::vector<Out>& outs) {
    readDone(t, a, outs);
    agents[a].doneAt = t;
    if (auto gi = agents[a].groupId) {
      GroupRec& gr = groups[*gi];
      gr.remaining -= 1;
      if (gr.remaining == 0) {
        if (gr.onRead) gr.doneAt = t;
        else {
          auto fam = family(*gi).value_or(std::vector<u64>{*gi});
          for (u64 f : fam) releaseFrom(f, t, outs);
        }
      }
    }
    std::vector<u64> ready, still;
    for (u64 w : waiting) {
      bool ok = true;
      for (u64 d : agents[w].deps) ok = ok && agents[d].doneAt.has_value();
      (ok ? ready : still).push_back(w);
    }
    waiting = std::move(still);
    AsyncRec::Kind body = agents[a].body;
    if (!fenceWaits.empty() && (body == AsyncRec::copy || body == AsyncRec::tensor)) {
      std::vector<FenceWait> keep;
      for (auto& fw : fenceWaits) {
        bool done = true;
        for (u64 i : fw.ids) done = done && agents[i].doneAt.has_value();
        if (done) outs.push_back(Out{Out::fenceDone, fw.sm, fw.slot, std::max(t, fw.at), 0, -1});
        else keep.push_back(fw);
      }
      fenceWaits = std::move(keep);
    }
    const Agent& g = agents[a];
    K2 key{g.origin.sm, g.origin.slot};
    if (body == AsyncRec::mma || body == AsyncRec::mmaT) {
      auto& last = body == AsyncRec::mma ? lastMma : lastMmaT;
      auto it = last.find(key);
      if (it != last.end())
        for (u64 j = a; j <= it->second; ++j)
          if (agents[j].prev == a && agents[j].started) ready.push_back(j);
    }
    return ready;
  }

  // progress: after a delivery (or the start) of agent a at t.
  std::vector<u64> progress(u64 t, u64 a, std::vector<Out>& outs) {
    Agent& g = agents[a];
    if (g.inflight > 0 || g.doneAt) return {};
    switch (g.body) {
      case AsyncRec::copy: {
        const CopyRec& c = g.copy();
        if (g.signalsLeft && g.nextSignal < c.signals.size()) {
          u64 i = g.nextSignal;
          g.nextSignal = i + 1;
          g.signalsLeft = i + 1 < c.signals.size();
          send(t, a, Role::signal, i, c.signals[i]);
          return {};
        }
        return finish(t, a, outs);
      }
      case AsyncRec::mma: {
        std::optional<std::optional<u64>> prevDone;
        if (g.prev) prevDone = agents[*g.prev].doneAt;
        if (prevDone && !*prevDone) return {};
        u64 at = std::max(std::max(t, g.readyAt), prevDone && *prevDone ? **prevDone : 0);
        if (g.chained && g.source) agents[*g.source].held = false;
        Origin o = g.origin;
        u64 pc = g.pc;
        std::vector<Out> mine;
        mine.push_back(Out{Out::wb, o.sm, o.slot, at, pc, -1});
        auto ready = finish(at, a, mine);
        outs.insert(outs.end(), mine.begin(), mine.end());
        return ready;
      }
      case AsyncRec::mmaT: {
        if (!g.stored) {
          std::optional<std::optional<u64>> prevDone;
          if (g.prev) {
            const Agent& q = agents[*g.prev];
            if (g.copyCycles == 0) prevDone = q.computedAt;
            else {
              std::optional<u64> base = q.copyCycles > 0 ? q.computedAt : q.portAt;
              prevDone = base ? std::optional<u64>(*base + g.copyCycles) : std::nullopt;
            }
          }
          if (prevDone && !*prevDone) return {};
          u64 at = std::max(std::max(t, g.readyAt), prevDone && *prevDone ? **prevDone : 0);
          if (g.chained && g.source) agents[*g.source].held = false;
          g.stored = true;
          g.computedAt = at;
          const auto& rs = g.rec->stores;
          for (size_t i = 0; i < rs.size(); ++i) send(at, a, Role::mmaStore, i, rs[i]);
          if (rs.empty()) return finish(at, a, outs);
          std::vector<u64> next;
          auto it = lastMmaT.find({agents[a].origin.sm, agents[a].origin.slot});
          if (it != lastMmaT.end())
            for (u64 j = a; j <= it->second; ++j) {
              const Agent& n = agents[j];
              if (n.prev == a && n.started && n.chained && n.source == a && !n.stored) next.push_back(j);
            }
          return next;
        }
        return finish(t, a, outs);
      }
      default: return {};
    }
  }

  std::vector<u64> startOne(u64 t, u64 a, std::vector<Out>& outs) {
    if (agents[a].started) return progress(t, a, outs);
    agents[a].started = true;
    if (agents[a].body == AsyncRec::tensor) {
      const Req& d = agents[a].rec->desc;
      u64 addr = d.lanes.empty() || d.lanes[0].lane != 0 ? 0 : d.lanes[0].addr;
      if (descCached.count({agents[a].origin.sm, addr})) agents[a].body = AsyncRec::copy;
    }
    Agent& g = agents[a];
    Origin o = g.origin;
    switch (g.body) {
      case AsyncRec::copy: {
        const CopyRec& c = g.copy();
        bool lsu = c.group == 0;
        Rate rate = perSecond(p.tmaIssueBytesPerSec, p.clockMHz);
        u64 loads = 0;
        for (auto& mv : c.moves)
          if (!mv.imm && active(mv.src)) loads += 1;
        g.loadsLeft = loads;
        if (loads == 0) readDone(t, a, outs);
        for (size_t i = 0; i < c.moves.size(); ++i) {
          const auto& mv = c.moves[i];
          const Req& r = mv.src;
          u64 at = t;
          if (!lsu) {
            u64 bytes = r.bytes * activeLanes(r);
            at = tsim::take(tma[o.sm], rate, t, bytes).first;
            copyBytes += bytes;
          }
          if (mv.imm)
            for (auto& dd : mv.dsts) send(at, a, Role::store, 0, dd);
          else if (active(r)) send(at, a, Role::load, i, r, lsu);
          else
            for (auto& dd : mv.dsts) send(at, a, Role::store, 0, dd);
        }
        return progress(t, a, outs);
      }
      case AsyncRec::tensor:
        send(t, a, Role::desc, 0, g.rec->desc);
        return {};
      case AsyncRec::mma: {
        const AsyncRec& m = *g.rec;
        u64 q = o.sm * p.smsps + o.smsp;
        u64 iv = mmaInterval(m);
        u64 s = (u64)gmma[q].reserve(t, iv);
        mmas += 1;
        macs[m.inBits] += m.macs;
        tensorBusy[q] += iv;
        g.readyAt = s + mmaLatency(m);
        g.loadsLeft = m.loads.size();
        for (size_t i = 0; i < m.loads.size(); ++i)
          send(s, a, Role::mmaLoad, i, m.loads[i], false, 0, m.loads[i].space == Space::shared,
               m.bFrom != 0xFFFFFFFFu && m.bFrom <= i ? 4 : 1, true);
        return progress(t, a, outs);
      }
      case AsyncRec::mmaT: {
        const AsyncRec& m = *g.rec;
        u64 q = o.sm * p.smsps;
        u64 perSM = p.perSM(m.inBits, m.k96);
        u64 half = m.paired ? (m.macs + 1) / 2 : m.macs;
        u64 s = t, latency = p.tcgen05Latency;
        if (m.macs == 0 && p.tcgen05CopyCycles > 0) {
          g.copyCycles = p.tcgen05CopyCycles;
          latency = p.tcgen05CopyCycles;
        } else {
          u64 busy = std::max((half + std::max<u64>(perSM, 1) - 1) / std::max<u64>(perSM, 1), p.tcgen05MinCycles);
          s = (u64)gmma[q].reserve(t, busy);
          g.portAt = s;
          tensorBusy[q] += busy;
        }
        mmas += 1;
        macs[m.inBits] += m.macs;
        g.readyAt = s + latency;
        g.loadsLeft = m.loads.size();
        bool chained = g.chained;
        for (size_t i = 0; i < m.loads.size(); ++i) {
          if (chained && m.dL0 <= i && i < m.dL0 + m.dLn) {
            agents[a].loadsLeft -= 1;
            if (agents[a].loadsLeft == 0) readDone(t, a, outs);
          } else
            send(s, a, Role::mmaLoad, i, m.loads[i], false, 0,
                 m.loads[i].space == Space::shared || m.loads[i].space == Space::sharedCluster);
        }
        auto ready = progress(t, a, outs);
        auto it = lastMmaT.find({o.sm, o.slot});
        if (it != lastMmaT.end())
          for (u64 j = a; j <= it->second; ++j) {
            const Agent& n = agents[j];
            if (n.prev == a && n.started && n.copyCycles > 0 && !n.stored) ready.push_back(j);
          }
        return ready;
      }
      default: return {};
    }
  }

  void startAll(u64 t, std::vector<u64> queue, std::vector<Out>& outs) {
    for (size_t n = 0; n <= agents.size() && !queue.empty(); ++n) {
      u64 a = queue.front();
      queue.erase(queue.begin());
      auto ready = startOne(t, a, outs);
      queue.insert(queue.end(), ready.begin(), ready.end());
    }
  }

  // commit: close warp (sm, slot)'s open operations of kind g into a group. When its counter entry releases,
  // if known now.
  std::optional<u64> commit(u64 t, u64 sm, u64 slot, uint8_t g, int8_t bar, bool onRead) {
    K3 key{sm, slot, g};
    std::vector<u64> all;
    if (auto it = open_.find(key); it != open_.end()) { all = it->second; open_.erase(it); }
    std::vector<u64> ops;
    for (u64 a : all)
      if (!agents[a].doneAt) ops.push_back(a);
    u64 unread = 0, readLatest = 0;
    for (u64 a : ops) {
      if (!agents[a].readAt) unread += 1;
      readLatest = std::max(readLatest, agents[a].readAt.value_or(0));
    }
    std::optional<u64> prev;
    if (auto it = lastGroup.find(key); it != lastGroup.end() && !groups[it->second].released) prev = it->second;
    if (!prev && ops.empty()) return 0;
    if (!prev && onRead && unread == 0) return readLatest;
    u64 gi = groups.size();
    u64 seq = groupCount[key];
    GroupRec gr;
    gr.sm = sm; gr.slot = slot; gr.kind = g; gr.bar = bar; gr.onRead = onRead; gr.unread = unread;
    gr.readLatest = readLatest; gr.remaining = ops.size(); gr.ops = all; gr.prev = prev; gr.seq = seq;
    groups.push_back(gr);
    for (u64 a : ops) agents[a].groupId = gi;
    lastGroup[key] = gi;
    groupCount[key] = seq + 1;
    bySeq[{sm, slot, g, seq}] = gi;
    if (prev) groups[*prev].next = gi;
    if (g == 2) {
      std::vector<u64> live;
      for (u64 x : wgmma[{sm, slot}]) {
        auto d = groups[x].doneAt;
        if (!d || *d > t) live.push_back(x);
      }
      live.push_back(gi);
      wgmma[{sm, slot}] = live;
    }
    return std::nullopt;
  }

  // start: hand operation rec from warp o to its agent at t.
  void start(u64 t, Origin o, const AsyncRec* rec, u64 pc, std::vector<Out>& outs) {
    if (rec->kind == AsyncRec::prefetch) return;
    if (rec->kind == AsyncRec::fault) throw std::runtime_error("tsim: an asynchronous operation that faulted in the recorded run");
    u64 a = agents.size();
    uint8_t group = rec->group();
    bool ownPath = p.tcgen05CopyCycles > 0;
    bool copyPath = rec->kind == AsyncRec::mmaT && ownPath && rec->macs == 0;
    auto earlier = [&](uint8_t g) {
      std::vector<u64> out;
      auto it = byGroup.find({o.sm, o.slot, g});
      if (it != byGroup.end())
        for (u64 i : it->second)
          if (!agents[i].doneAt) out.push_back(i);
      return out;
    };
    std::vector<u64> deps;
    if (group != 255) {
      if (rec->kind == AsyncRec::copy && rec->c.afterGroup) {
        for (u64 i : earlier(group)) {
          const Agent& x = agents[i];
          bool isCommit = x.body == AsyncRec::copy && x.copy().afterGroup;
          if (!isCommit) deps.push_back(i);
        }
      } else if (rec->kind == AsyncRec::mmaT) {
        for (u64 i : earlier(group)) {
          const Agent& x = agents[i];
          bool keep = true;
          if (x.body == AsyncRec::mmaT) keep = x.rec->macs == 0 && !(copyPath && rec->macs == 0);
          else if (x.body == AsyncRec::copy) keep = !x.copy().afterGroup;
          if (keep) deps.push_back(i);
        }
      }
    }
    std::optional<u64> prev;
    K2 key{o.sm, o.slot};
    auto get = [](auto& m, auto k) -> std::optional<u64> {
      auto it = m.find(k);
      return it == m.end() ? std::nullopt : std::optional<u64>(it->second);
    };
    if (rec->kind == AsyncRec::mma) prev = get(lastMma, key);
    else if (rec->kind == AsyncRec::mmaT) prev = ownPath && !copyPath ? get(lastMacT, key) : get(lastMmaT, key);
    std::optional<u64> source;
    if (rec->kind == AsyncRec::mma && rec->src != 0xFFFFFFFFu) source = get(lastByDst, K3{o.sm, o.slot, rec->src});
    if (rec->kind == AsyncRec::mmaT && rec->hasAcc) source = get(lastMmaTByD, K3{o.sm, o.slot, rec->dKey});
    bool chained = false;
    if (source) {
      auto d = agents[*source].doneAt;
      chained = !d || *d >= t;
      if (chained) agents[*source].held = true;
    }
    Agent g;
    g.origin = o; g.rec = rec; g.body = rec->kind; g.pc = pc; g.group = group; g.deps = deps; g.prev = prev;
    g.source = source; g.chained = chained;
    agents.push_back(g);
    if (rec->kind == AsyncRec::copy || rec->kind == AsyncRec::tensor) {
      auto& v = ctaCopies[{o.sm, o.cta}];
      std::vector<u64> live;
      for (u64 i : v)
        if (!agents[i].doneAt) live.push_back(i);
      live.push_back(a);
      v = std::move(live);
    }
    if (group != 255) {
      auto e = earlier(group);
      e.push_back(a);
      byGroup[{o.sm, o.slot, group}] = std::move(e);
    }
    if (rec->kind == AsyncRec::mma) {
      lastMma[key] = a;
      lastByDst[K3{o.sm, o.slot, rec->dst}] = a;
    }
    if (rec->kind == AsyncRec::mmaT) {
      lastMmaT[key] = a;
      if (!copyPath) lastMacT[key] = a;
      lastMmaTByD[K3{o.sm, o.slot, rec->dKey}] = a;
    }
    if (group != 255 && group != 3) open_[{o.sm, o.slot, group}].push_back(a);
    if (deps.empty()) startAll(t, {a}, outs);
    else waiting.push_back(a);
    if (rec->kind == AsyncRec::mma && rec->commit) commit(t, o.sm, o.slot, 2, -1, false);
  }

  std::vector<u64> deliverAs(const Delivery& d, u64 a, Role role, u64 idx, std::vector<Out>& outs) {
    agents[a].inflight -= 1;
    std::vector<Out> readOuts;
    u64 t = d.at;
    if (auto so = storeOf.find(d.id); so != storeOf.end()) {
      auto [sm, i] = so->second;
      storeOf.erase(so);
      auto log = storeLog[sm];
      log[i].second = t;
      u64 head = storeHead[sm], floor = storeFloor[sm];
      while (head < log.size() && log[head].second) { floor = std::max(floor, *log[head].second); head += 1; }
      u64 before = log.size();
      if (head > 4096) { log.erase(log.begin(), log.begin() + head); }
      u64 head2 = head > 4096 ? 0 : head;
      u64 dropped = before - log.size();
      storeLog[sm] = std::move(log);
      storeHead[sm] = head2;
      storeFloor[sm] = floor;
      if (dropped)
        for (auto& [k, v] : storeOf)
          if (v.first == sm) v.second -= dropped;
      auto waitingC = std::move(creditWait[sm]);
      creditWait.erase(sm);
      for (auto& [w, tw] : waitingC) readDone(std::max(tw, t), w, readOuts);
    }
    Agent& g = agents[a];
    if (role == Role::load && g.body == AsyncRec::copy) {
      const auto& mv = g.copy().moves[idx];
      g.loadsLeft -= 1;
      for (auto& dst : mv.dsts) send(t, a, Role::store, 0, dst, false, p.tmaStoreCreditBytes);
      if (agents[a].loadsLeft == 0) readDone(t, a, readOuts);
    } else if (role == Role::desc && g.body == AsyncRec::tensor) {
      const Req& dr = g.rec->desc;
      u64 addr = dr.lanes.empty() || dr.lanes[0].lane != 0 ? 0 : dr.lanes[0].addr;
      descCached.insert({g.origin.sm, addr});
      g.body = AsyncRec::copy;
      g.started = false;
      std::vector<Out> o2;
      startAll(t, {a}, o2);
      outs.insert(outs.end(), o2.begin(), o2.end());
      return {};
    } else if (role == Role::mmaLoad && (g.body == AsyncRec::mma || g.body == AsyncRec::mmaT)) {
      g.loadsLeft -= 1;
      if (g.loadsLeft == 0) readDone(t, a, readOuts);
    }
    std::vector<Out> o1;
    auto ready = progress(t, a, o1);
    std::vector<Out> o2;
    startAll(t, ready, o2);
    outs.insert(outs.end(), readOuts.begin(), readOuts.end());
    outs.insert(outs.end(), o1.begin(), o1.end());
    outs.insert(outs.end(), o2.begin(), o2.end());
    return {};
  }

  // deliver: the agents' deliveries answered, the others returned for the engine.
  std::vector<Delivery> deliver(const std::vector<Delivery>& ds, std::vector<Out>& outs) {
    if (ds.empty() || reqs.empty()) return ds;
    std::vector<std::optional<std::pair<u64, std::pair<Role, u64>>>> tagged;
    for (auto& d : ds) {
      auto it = reqs.find(d.id);
      tagged.push_back(it == reqs.end() ? std::nullopt : std::optional(it->second));
    }
    for (auto& d : ds) reqs.erase(d.id);
    std::vector<Delivery> others;
    for (size_t i = 0; i < ds.size(); ++i) {
      if (tagged[i]) deliverAs(ds[i], tagged[i]->first, tagged[i]->second.first, tagged[i]->second.second, outs);
      else others.push_back(ds[i]);
    }
    return others;
  }

  std::vector<std::optional<u64>> wgmmaPending(u64 sm, u64 slot, u64 t) const {
    std::vector<std::optional<u64>> out;
    auto it = wgmma.find({sm, slot});
    if (it == wgmma.end()) return out;
    for (u64 gi : it->second) {
      auto d = groups[gi].doneAt;
      if (!d || *d > t) out.push_back(d);
    }
    return out;
  }
};

}  // namespace async
}  // namespace tsim
