// The L2 side of the memory system: NV.Core.Memory.L2, its timing. The crossbar's far side, the slices and
// their partitions, the DRAM channels and banks, the slices' atomic units, the GPC and TPC links and the
// SM-to-SM network. The request machine (data, and its checks) is Lean's: tsim keeps no data.
#pragma once
#include <deque>
#include <map>
#include <stdexcept>
#include <unordered_map>

#include "mem.h"

namespace tsim {

struct L2Txn {
  u64 sm = 0;
  LineReq x;
  bool far = false, forwarded = false;
  bool crosses() const { return far && (x.copy < 0 || forwarded); }
};

struct L2Ev {
  enum Kind { enter, slice, atom, filled, ret, chan, wake } kind = enter;
  u64 sm = 0;  // enter
  LineReq x;   // enter
  u64 id = 0;  // slice, atom, ret; filled: slice; chan: channel
  u64 line = 0, ready = 0;  // filled
};

struct DramRead {
  u64 slice = 0, line = 0, mask = 0, after = 0, queued = 0;
  std::vector<std::pair<u64, L2Ev>> waiters;
};

inline u64 pairKey(u64 a, u64 b) { return a * 0x100000000ull + b; }

struct L2Mem {
  const Config& c;
  std::vector<Port> ports;
  std::vector<Rate> rates;
  std::vector<Tags> l2;
  std::vector<std::unordered_map<u64, std::pair<u64, u64>>> l2Fill;  // per slice: line -> (mask, ready)
  struct CopyFill {
    u64 coming = 0, leaders = 0;
    std::vector<u64> waiting;
  };
  std::unordered_map<u64, CopyFill> copyFill;  // (copy slice, line)
  std::unordered_map<u64, u64> farWriteOut;     // per line, the latest write's last cycle on the far link
  std::vector<L2Txn> txns;
  std::vector<u64> freeTxns;
  Heap<L2Ev> events;
  std::vector<Stamped> outbox;
  u64 seq = 0;
  MemCounters counters;
  std::vector<bool> chanWrite;
  std::vector<DramRead> dram;
  std::vector<u64> freeDram;
  std::unordered_map<u64, u64> dramOf;  // (slice, line) -> dram read
  std::map<std::pair<u64, u64>, std::deque<u64>> chanQ;  // (channel, sm) -> reads
  std::vector<std::deque<u64>> chanTurn;
  std::vector<std::deque<u64>> chanFifo;  // Config::dramSchedQueue: each channel's reads in arrival order
  // Config::l2Mshrs: per slice, its DRAM reads in flight and the requests waiting at its input, in arrival order.
  std::vector<u64> missOut;
  std::vector<std::deque<u64>> held;
  // Config::dramQueue: per channel, its reads waiting, and the slices whose first held request waits for it.
  std::vector<u64> chanWaiting;
  std::vector<std::vector<u64>> blockedOn;
  std::vector<bool> chanArmed;
  std::vector<u64> bankFree;
  std::vector<std::pair<u64, u64>> bankRow;
  std::unordered_map<u64, std::vector<u64>> codeDram;
  std::vector<u64> sliceSectors;
  std::map<u64, u64> gpcBytes;
  // Per slice, under Config::dirtyLines: its dirty lines with the number of the write that made each dirty, and those
  // in the order they became dirty (an entry whose number is no longer its line's is stale).
  std::vector<std::unordered_map<u64, u64>> dirtyAt;
  std::vector<std::deque<std::pair<u64, u64>>> dirtyQ;
  u64 dirtySeq = 0;
  // Per channel, under Config::writeBuffer: its written-back lines' bytes waiting, and whether it is draining them.
  std::vector<std::deque<u64>> writeQ;
  std::vector<bool> draining;

  u64 atomBase() const { return c.slices; }
  u64 chanBase() const { return 2 * c.slices; }
  u64 farBase() const { return 2 * c.slices + c.channels; }
  u64 gpcBase() const { return farBase() + 2; }
  u64 tpcBase() const { return gpcBase() + c.gpcs; }

  // L2Mem.init: the slices' tags as an earlier launch left them (empty if they do not fit).
  L2Mem(const Config& c, std::vector<Tags> tags) : c(c) {
    for (u64 i = 0; i < c.slices; ++i) rates.push_back(c.slice);
    for (u64 i = 0; i < c.slices; ++i) rates.push_back(c.atom);
    for (u64 i = 0; i < c.channels; ++i) rates.push_back(c.channel);
    rates.push_back(c.far);
    rates.push_back(c.far);
    for (u64 i = 0; i < c.gpcs; ++i) rates.push_back(c.gpcLink);
    for (u64 i = 0; i < c.tpcs; ++i) rates.push_back(c.tpcLink);
    ports.assign(rates.size(), Port{});
    if (tags.size() == c.slices) l2 = std::move(tags);
    else l2.assign(c.slices, Tags(c.l2Sets, c.l2Ways));
    l2Fill.resize(c.slices);
    chanTurn.resize(c.channels);
    chanFifo.resize(c.channels);
    missOut.assign(c.slices, 0);
    chanWaiting.assign(c.channels, 0);
    blockedOn.resize(c.channels);
    held.resize(c.slices);
    chanArmed.assign(c.channels, false);
    sliceSectors.assign(c.slices, 0);
    if (c.dirtyLines == 0) return;
    // The lines an earlier launch left dirty, oldest use first.
    dirtyAt.resize(c.slices);
    dirtyQ.resize(c.slices);
    for (u64 s = 0; s < c.slices; ++s) {
      std::vector<std::pair<u64, u64>> d;
      for (auto& ws : l2[s].set)
        for (auto& w : ws)
          if (w.dirty != 0) d.push_back({w.used, w.line});
      std::sort(d.begin(), d.end());
      for (auto& [u, l] : d) {
        dirtyAt[s][l] = dirtySeq;
        dirtyQ[s].push_back({l, dirtySeq++});
      }
    }
  }

  MemCounters countersNow() const {
    MemCounters k = counters;
    for (u64 v : sliceSectors) k.l2SliceMaxSectors = std::max(k.l2SliceMaxSectors, v);
    for (auto& [g, v] : gpcBytes) k.gpcLinkMaxBytes = std::max(k.gpcLinkMaxBytes, v);
    return k;
  }

  bool next(u64& t) const { return events.minKey(t); }

  // busyUntil: the last cycle any port is busy with work already taken.
  u64 busyUntil() const {
    u64 last = 0;
    for (size_t i = 0; i < ports.size(); ++i) {
      const Rate& r = rates[i];
      u128 f = ports[i].free;
      if (f > 0) {
        u64 un = std::max<u64>(r.units, 1);
        u64 v = (u64)((f + r.units - 1) / un);
        last = std::max(last, v == 0 ? 0 : v - 1);
      }
    }
    return last;
  }

  std::pair<u64, u64> take(u64 i, u64 t, u64 n) { return tsim::take(ports[i], rates[i], t, n); }
  void push(u64 t, L2Ev e) { events.push(t, std::move(e)); }
  void send(u64 t, u64 sm, Msg m) {
    Stamped s;
    s.stamp = t; s.sm = sm; s.seq = seq++; s.body = std::move(m);
    outbox.push_back(std::move(s));
  }

  u64 allocTxn(L2Txn x) {
    if (!freeTxns.empty()) {
      u64 i = freeTxns.back();
      freeTxns.pop_back();
      txns[i] = std::move(x);
      return i;
    }
    txns.push_back(std::move(x));
    return txns.size() - 1;
  }

  void enterStage(u64 t, u64 sm, const LineReq& x) {
    bool far = x.slice * c.partitions / c.slices != c.nearPartition.at(sm);
    L2Txn y;
    y.sm = sm; y.x = x; y.far = far;
    u64 id = allocTxn(std::move(y));
    L2Ev e;
    e.kind = L2Ev::slice; e.id = id;
    if (far && x.copy < 0) {
      // Behind the writes to the line still on the far link (`NV.Core.L2Mem.enterStage`).
      // Pruned at the event's own time (`t0`), as the engine's.
      const u64 t0 = t;
      auto wo = farWriteOut.find(x.line);
      t = std::max(t, wo != farWriteOut.end() ? wo->second : 0);
      u64 last = take(farBase(), t, x.bytes).second;
      if (x.op != Op::ld) {
        if (farWriteOut.size() >= 4096)
          for (auto it = farWriteOut.begin(); it != farWriteOut.end();)
            it = it->second > t0 ? std::next(it) : farWriteOut.erase(it);
        farWriteOut[x.line] = last;
      }
      counters.l2FarSectors += popcount(x.sectors);
      push(last + c.out[1], e);
    } else push(t + c.out[0], e);
  }

  u64 channelOf(u64 line) const { return spread(line >> c.chanShift, c.channels); }

  std::vector<u64> chanBytes;  // bytes each channel moved (`TSIM_PROFILE`)
  // DRAM reads' cycles (`TSIM_PROFILE`): in their channel's queue, on the channel, waiting for their bank, then the
  // fixed latency; and their count.
  u64 readQueued = 0, readOnChan = 0, readBank = 0, readFixed = 0, reads = 0;
  std::pair<u64, u64> takeChan(u64 ch, u64 t, u64 bytes, bool write) {
    if (chanBytes.size() <= ch) chanBytes.resize(c.channels, 0);
    chanBytes[ch] += bytes;
    bool prev = ch < chanWrite.size() ? chanWrite[ch] : false;
    bool turn = prev != write;
    if (turn) counters.dramTurns += 1;
    if (chanWrite.size() <= ch) chanWrite.resize(ch + 1, false);
    chanWrite[ch] = write;
    return take(chanBase() + ch, t, bytes + (turn ? c.turnBytes : 0));
  }

  // L2Mem.bankOf: line's bank on channel ch (its index among all banks) and its row (group).
  std::pair<u64, u64> bankOf(u64 ch, u64 line) {
    u64 grp = (line >> c.chanShift) / c.channels;
    u64 i = ch * c.dramBanks + spread(grp, c.dramBanks);
    u64 n = c.channels * c.dramBanks;
    if (bankFree.size() <= i) { bankFree.resize(n, 0); bankRow.resize(n, {0, 0}); }
    return {i, grp};
  }
  // The bank's refresh windows, judged at the cycle the access reaches the bank (after the accesses queued before it);
  // one starting in a window starts at its end, and a refresh since a row opened closed it.
  u64 refreshOffset(u64 i) const {
    return c.refreshInterval != 0 && c.refreshCycles != 0 ? i * c.refreshInterval / (c.channels * c.dramBanks) : 0;
  }
  u64 refreshWindow(u64 i, u64 s) const {
    return c.refreshInterval != 0 && c.refreshCycles != 0 ? (s + refreshOffset(i)) / c.refreshInterval : 0;
  }
  u64 pastRefresh(u64 i, u64 s) const {
    if (c.refreshInterval == 0 || c.refreshCycles == 0) return s;
    u64 x = (s + refreshOffset(i)) % c.refreshInterval;
    return x < c.refreshCycles ? s + (c.refreshCycles - x) : s;
  }
  // L2Mem.rowOpen: an access at t to line on channel ch finds its row open.
  bool rowOpen(u64 ch, u64 line, u64 t) {
    if (c.dramBanks == 0) return false;
    auto [i, grp] = bankOf(ch, line);
    auto [row, opened] = bankRow[i];
    return row == grp + 1 && pastRefresh(i, t) == t && refreshWindow(i, t) == refreshWindow(i, opened);
  }

  // L2Mem.bankAccess: an access at t to line's bank on channel ch; with its group's row open it waits for the
  // row's activation to start, else for the bank to free, then opens the row and holds the bank `cycles`. Its wait.
  u64 bankAccess(u64 ch, u64 line, u64 t, u64 cycles) {
    if (c.dramBanks == 0) return 0;
    auto [i, grp] = bankOf(ch, line);
    if (rowOpen(ch, line, t)) return bankRow[i].second - std::min(bankRow[i].second, t);
    u64 start = pastRefresh(i, std::max(t, bankFree[i]));
    bankFree[i] = start + cycles;
    bankRow[i] = {grp + 1, start};
    return start - t + c.rowMiss;
  }

  void writeBack(u64 t, bool evicted, u64 line, u64 dirty) {
    if (!evicted || dirty == 0) return;
    u64 bytes = popcount(dirty) * c.sectorBytes;
    counters.dramWriteBytes += bytes;
    u64 ch = channelOf(line);
    if (c.writeBuffer == 0) {
      takeChan(ch, t, bytes, true);
      return;
    }
    if (writeQ.size() <= ch) { writeQ.resize(c.channels); draining.resize(c.channels, false); }
    writeQ[ch].push_back(bytes);
    armChan(ch, t);
  }

  void fillL2(u64 t, u64 s, u64 line, u64 mask, bool write) {
    bool wasDirty = c.dirtyLines != 0 && l2[s].dirtyOf(line) != 0;
    u64 vl = 0, vd = 0;
    bool ev = l2[s].fill(line, mask, write, vl, vd);
    writeBack(t, ev, vl, vd);
    if (c.dirtyLines == 0) return;
    // A dirty line evicted went back with its eviction; a line newly dirty joins the slice's order; past the cap, the
    // oldest still dirty goes back now and stays, clean.
    if (ev && vd != 0) dirtyAt[s].erase(vl);
    if (write && !wasDirty) {
      dirtyAt[s][line] = dirtySeq;
      dirtyQ[s].push_back({line, dirtySeq++});
    }
    while (dirtyAt[s].size() > c.dirtyLines && !dirtyQ[s].empty()) {
      auto [l, q] = dirtyQ[s].front();
      dirtyQ[s].pop_front();
      auto it = dirtyAt[s].find(l);
      if (it == dirtyAt[s].end() || it->second != q) continue;
      u64 d = l2[s].dirtyOf(l);
      l2[s].clean(l);
      dirtyAt[s].erase(it);
      writeBack(t, true, l, d);
    }
  }

  static constexpr u64 queuedFill = 1000000000000000ull;

  void armChan(u64 ch, u64 t) {
    if (ch < chanArmed.size() && chanArmed[ch]) return;
    if (chanArmed.size() <= ch) chanArmed.resize(ch + 1, false);
    chanArmed[ch] = true;
    L2Ev e;
    e.kind = L2Ev::chan; e.id = ch;
    push(t, e);
  }

  void queueRead(u64 t, u64 sm, u64 s, u64 line, u64 mask, u64 after, std::pair<u64, L2Ev> waiter) {
    DramRead d;
    d.slice = s; d.line = line; d.mask = mask; d.after = after; d.queued = t;
    d.waiters.push_back(std::move(waiter));
    u64 id;
    if (!freeDram.empty()) { id = freeDram.back(); freeDram.pop_back(); dram[id] = std::move(d); }
    else { id = dram.size(); dram.push_back(std::move(d)); }
    u64 ch = channelOf(line);
    if (chanTurn.size() <= ch) chanTurn.resize(ch + 1);
    if (chanArmed.size() <= ch) chanArmed.resize(ch + 1, false);
    if (c.dramSchedQueue != 0) chanFifo[ch].push_back(id);
    else {
      auto& q = chanQ[{ch, sm}];
      if (q.empty()) chanTurn[ch].push_back(sm);
      q.push_back(id);
    }
    dramOf[pairKey(s, line)] = id;
    missOut[s] += 1;
    chanWaiting[ch] += 1;
    armChan(ch, t);
  }

  void chanStage(u64 t, u64 ch) {
    chanArmed[ch] = false;
    u64 ci = chanBase() + ch;
    auto freeIn = [&]() { return (u64)(ports[ci].free / std::max<u64>(c.channel.units, 1)); };
    if (freeIn() > t) { armChan(ch, freeIn()); return; }
    bool reads = c.dramSchedQueue != 0 ? !chanFifo[ch].empty() : ch < chanTurn.size() && !chanTurn[ch].empty();
    if (ch < writeQ.size() && !writeQ[ch].empty()) {
      // The write buffer drains from full down to half, and whenever no read waits.
      auto& q = writeQ[ch];
      if (q.size() >= c.writeBuffer) draining[ch] = true;
      if (q.size() <= c.writeBuffer / 2) draining[ch] = false;
      if (draining[ch] || !reads) {
        takeChan(ch, t, q.front(), true);
        q.pop_front();
        armChan(ch, std::max(t + 1, freeIn()));
        return;
      }
    }
    if (!reads) return;
    u64 id;
    if (c.dramSchedQueue != 0) {
      // First ready, first come: the oldest of the channel's first dramSchedQueue reads whose row is open, else the oldest.
      auto& q = chanFifo[ch];
      size_t pick = 0, n = std::min<size_t>(q.size(), c.dramSchedQueue);
      for (size_t k = 0; k < n; ++k)
        if (rowOpen(ch, dram[q[k]].line, t)) { pick = k; break; }
      id = q[pick];
      q.erase(q.begin() + (long)pick);
    } else {
      u64 sm = chanTurn[ch].front();
      chanTurn[ch].pop_front();
      auto it = chanQ.find({ch, sm});
      if (it == chanQ.end() || it->second.empty()) {
        // The SM's queue was empty: its turn is dropped.
        if (ch < writeQ.size() && !writeQ[ch].empty()) armChan(ch, t + 1);
        return;
      }
      id = it->second.front();
      it->second.pop_front();
      if (!it->second.empty()) chanTurn[ch].push_back(sm);
      else chanQ.erase(it);
    }
    chanWaiting[ch] -= 1;
    DramRead d = std::move(dram[id]);
    u64 cLast = takeChan(ch, t, popcount(d.mask) * c.sectorBytes, false).second;
    u64 wait = bankAccess(ch, d.line, t, c.bankCycles);
    u64 fill = std::max(d.after, cLast + wait + c.dramExtra);
    readQueued += t - std::min(t, d.queued); readOnChan += cLast - std::min(cLast, t); readBank += wait;
    readFixed += fill - (cLast + wait); reads += 1;
    auto& f = l2Fill[d.slice];
    auto fe = f.find(d.line);
    u64 m = fe != f.end() ? fe->second.first : d.mask;
    f[d.line] = {m, fill};
    dramOf.erase(pairKey(d.slice, d.line));
    freeDram.push_back(id);
    L2Ev e;
    e.kind = L2Ev::filled; e.id = d.slice; e.line = d.line; e.ready = fill;
    push(fill, e);
    for (auto& [ready, ev] : d.waiters) push(std::max(ready, fill), ev);
    // The channel has room: the slices held for it look again (Config::dramQueue).
    for (u64 s : blockedOn[ch]) {
      L2Ev w; w.kind = L2Ev::wake; w.id = s;
      push(t, w);
    }
    blockedOn[ch].clear();
    bool more = c.dramSchedQueue != 0 ? !chanFifo[ch].empty() : !chanTurn[ch].empty();
    if (more || (ch < writeQ.size() && !writeQ[ch].empty())) armChan(ch, std::max(t, freeIn()));
  }

  void dropCopies(const LineReq& x) {
    if (!c.farCopies) return;
    u64 home = x.slice * c.partitions / c.slices;
    for (u64 q = 0; q < c.partitions; ++q)
      if (q != home) l2[copySlice(c, x.line, q)].invalidate(x.line, x.sectors);
  }

  void copyStage(u64 t, u64 id, u64 cs) {
    L2Txn& y = txns[id];
    u64 n = popcount(y.x.sectors);
    u64 present = l2[cs].present(y.x.line, y.x.sectors);
    // The copy slice's port serves the reads it holds; one it sends on or holds passes as an idle port would.
    u64 sLast;
    if (present == y.x.sectors) sLast = take(cs, t, n * c.sectorBytes).second;
    else {
      Port fresh;
      sLast = tsim::take(fresh, c.slice, t, n * c.sectorBytes).second;
    }
    u64 key = pairKey(cs, y.x.line);
    auto cf = copyFill.find(key);
    CopyFill cur = cf != copyFill.end() ? cf->second : CopyFill{};
    u64 lack = y.x.sectors ^ present;
    if (present != y.x.sectors && (lack & cur.coming) == lack) {
      cur.waiting.push_back(id);
      copyFill[key] = std::move(cur);
      return;
    }
    if (present == y.x.sectors) {
      l2[cs].touch(y.x.line);
      counters.l2HitSectors += n;
      counters.l2ReadSectors += n;
      sliceSectors[cs] += n;
      L2Ev e; e.kind = L2Ev::ret; e.id = id;
      push(sLast, e);
      return;
    }
    u64 last = take(farBase(), sLast, y.x.bytes).second;
    y.forwarded = true;
    cur.coming |= y.x.sectors;
    cur.leaders += 1;
    copyFill[key] = std::move(cur);
    counters.l2FarSectors += n;
    L2Ev e; e.kind = L2Ev::slice; e.id = id;
    push(last + c.out[1] - c.out[0], e);
  }

  // L2Mem.opensRead: the request, at its slice now, would queue a DRAM read of its own.
  bool opensRead(const LineReq& x) const {
    if (x.op == Op::st) return false;
    if ((x.sectors ^ l2[x.slice].present(x.line, x.sectors)) == 0) return false;
    return dramOf.find(pairKey(x.slice, x.line)) == dramOf.end();
  }

  // L2Mem.blocks: the request, at its slice now, would open a DRAM read with none free (Config::l2Mshrs) or onto a
  // full channel (Config::dramQueue); the channel it waits for, or the channel count when a slice's read must fill.
  bool blocks(const LineReq& x, u64& on) const {
    if (!opensRead(x)) return false;
    if (c.l2Mshrs != 0 && missOut[x.slice] >= c.l2Mshrs) { on = c.channels; return true; }
    u64 ch = channelOf(x.line);
    if (c.dramQueue != 0 && chanWaiting[ch] >= c.dramQueue) { on = ch; return true; }
    return false;
  }

  // L2Mem.admit: the slice's waiting requests in order, while the first is not blocked.
  void admit(u64 t, u64 s) {
    while (!held[s].empty()) {
      u64 id = held[s].front(), on = 0;
      if (blocks(txns[id].x, on)) {
        if (on < c.channels) blockedOn[on].push_back(s);
        return;
      }
      held[s].pop_front();
      sliceStage(t, id, true);
    }
  }

  void sliceStage(u64 t, u64 id, bool admitted = false) {
    {
      L2Txn& y = txns[id];
      if (y.x.copy >= 0 && !y.forwarded) { copyStage(t, id, (u64)y.x.copy); return; }
    }
    if ((c.l2Mshrs != 0 || c.dramQueue != 0) && !admitted) {
      const LineReq& x = txns[id].x;
      u64 on = 0;
      bool first = held[x.slice].empty();
      if (!first || blocks(x, on)) {
        held[x.slice].push_back(id);
        if (first && on < c.channels) blockedOn[on].push_back(x.slice);
        return;
      }
    }
    const LineReq x = txns[id].x;
    u64 sm = txns[id].sm;
    u64 n = popcount(x.sectors);
    u64 bytes = n * c.sectorBytes;
    u64 cost = x.op == Op::ld ? bytes : (bytes * c.sliceRead + c.sliceWrite - 1) / std::max<u64>(c.sliceWrite, 1);
    if (x.op == Op::st && c.writeMissBytes != 0)
      cost += popcount(x.sectors ^ l2[x.slice].present(x.line, x.sectors)) * c.writeMissBytes;
    u64 missing = x.op == Op::ld ? x.sectors ^ l2[x.slice].present(x.line, x.sectors) : 0;
    u64 mb = popcount(missing) * c.sectorBytes;
    u64 sLast = take(x.slice, t, cost > mb ? cost - mb : 0).second;
    if (missing != 0) {
      Port fresh;
      sLast = std::max(sLast, tsim::take(fresh, c.slice, t, cost).second);
    }
    u64 pmask = 0, pready = 0;
    {
      auto& f = l2Fill[x.slice];
      auto it = f.find(x.line);
      if (it != f.end()) { pmask = it->second.first; pready = it->second.second; }
      if (pready <= t) { pmask = 0; pready = 0; }
    }
    u64 ready = sLast;
    L2Ev ret; ret.kind = L2Ev::ret; ret.id = id;
    if (x.op == Op::st) {
      counters.l2WriteSectors += n;
      sliceSectors[x.slice] += n;
      fillL2(sLast, x.slice, x.line, x.sectors, true);
      dropCopies(x);
      push(ready, ret);
      return;
    }
    u64 miss = x.sectors ^ l2[x.slice].present(x.line, x.sectors);
    bool queued = pready == queuedFill;
    if ((x.sectors & pmask) != 0 && !queued) ready = std::max(ready, pready);
    counters.l2HitSectors += n - popcount(miss);
    counters.l2MissSectors += popcount(miss);
    if (x.op == Op::ld) counters.l2ReadSectors += n;
    else counters.l2AtomSectors += n;
    sliceSectors[x.slice] += n;
    bool write = x.op != Op::ld;
    fillL2(sLast, x.slice, x.line, x.sectors, write);
    L2Ev ev;
    ev.kind = write ? L2Ev::atom : L2Ev::ret;
    ev.id = id;
    if (write) dropCopies(x);
    if (miss != 0) {
      u64 mbytes = popcount(miss) * c.sectorBytes;
      counters.dramReadBytes += mbytes;
      l2Fill[x.slice][x.line] = {pmask | miss, queuedFill};
      auto q = dramOf.find(pairKey(x.slice, x.line));
      if (q != dramOf.end()) {
        DramRead& d = dram[q->second];
        d.mask |= miss;
        d.waiters.push_back({ready, ev});
        return;
      }
      u64 after = queued ? 0 : pready;
      if (!x.code || c.codeDramReads == 0) { queueRead(sLast, sm, x.slice, x.line, miss, after, {ready, ev}); return; }
      std::vector<u64> reading;
      for (u64 r : codeDram[sm])
        if (r > sLast) reading.push_back(r);
      if (reading.size() >= c.codeDramReads) {
        u64 mn = reading[0];
        for (u64 r : reading) mn = std::min(mn, r);
        after = std::max(after, mn + c.dramExtra);
      }
      reading.push_back(std::max(after, sLast + c.dramExtra));
      codeDram[sm] = std::move(reading);
      queueRead(sLast, sm, x.slice, x.line, miss, after, {ready, ev});
      return;
    }
    if ((x.sectors & pmask) != 0 && queued) {
      auto q = dramOf.find(pairKey(x.slice, x.line));
      if (q != dramOf.end()) { dram[q->second].waiters.push_back({ready, ev}); return; }
    }
    push(ready, ev);
  }

  void atomStage(u64 t, u64 id) {
    const L2Txn& y = txns[id];
    u64 last = take(atomBase() + y.x.slice, t, y.x.nLanes).second;
    L2Ev e; e.kind = L2Ev::ret; e.id = id;
    push(last + c.atomCycles, e);
  }

  void filledStage(u64 s, u64 line, u64 ready) {
    auto& f = l2Fill[s];
    auto it = f.find(line);
    if (it != f.end() && it->second.second == ready) f.erase(it);
    missOut[s] -= 1;
    if (c.l2Mshrs != 0) admit(ready, s);
  }

  void retStage(u64 t, u64 id) {
    freeTxns.push_back(id);
    const L2Txn y = txns[id];
    const LineReq& x = y.x;
    u64 bytes = x.op == Op::ld ? popcount(x.sectors) * c.sectorBytes : x.op == Op::atom ? x.nLanes * x.reqBytes : 0;
    u64 last = t;
    if (y.crosses()) last = take(farBase() + 1, t, bytes).second;
    u64 atCopy = last + c.back[y.crosses() ? 1 : 0] - c.back[0];
    if (bytes > 0 && c.gpcLink.units > 0 && y.sm < c.gpcOf.size()) {
      u64 g = c.gpcOf[y.sm];
      last = take(gpcBase() + g, last, bytes).second;
      gpcBytes[g] += bytes;
    }
    if (bytes > 0 && c.tpcLink.units > 0 && y.sm / 2 < c.tpcs) last = take(tpcBase() + y.sm / 2, last, bytes).second;
    u64 answer = last + c.back[y.crosses() ? 1 : 0];
    if (x.copy >= 0 && y.forwarded && x.op == Op::ld) {
      u64 cs = (u64)x.copy;
      fillL2(t, cs, x.line, x.sectors, false);
      auto it = copyFill.find(pairKey(cs, x.line));
      if (it != copyFill.end()) {
        std::vector<u64> waiting = std::move(it->second.waiting);
        if (it->second.leaders <= 1) copyFill.erase(it);
        else { it->second.leaders -= 1; it->second.waiting.clear(); }
        for (u64 w : waiting) {
          L2Ev e; e.kind = L2Ev::slice; e.id = w;
          push(atCopy, e);
        }
      }
    }
    // The answer: the lanes performed when the request returns data.
    Msg m;
    m.kind = Msg::answer;
    m.txn = x.txn;
    bool returns = x.op == Op::ld || x.op == Op::atom || x.op == Op::mbar;
    m.nResp = returns ? x.nLanes : 0;
    send(answer, y.sm, std::move(m));
  }

  void step(u64 t, L2Ev e) {
    switch (e.kind) {
      case L2Ev::enter: enterStage(t, e.sm, e.x); break;
      case L2Ev::slice: sliceStage(t, e.id); break;
      case L2Ev::atom: atomStage(t, e.id); break;
      case L2Ev::filled: filledStage(e.id, e.line, e.ready); break;
      case L2Ev::ret: retStage(t, e.id); break;
      case L2Ev::chan: chanStage(t, e.id); break;
      case L2Ev::wake: admit(t, e.id); break;
    }
  }

  // run: phase B of the quantum ending at stop. The messages for the SMs.
  std::vector<Stamped> run(std::vector<Stamped>& msgs, u64 stop) {
    std::stable_sort(msgs.begin(), msgs.end(), [](const Stamped& a, const Stamped& b) { return a.before(b); });
    for (auto& msg : msgs) {
      switch (msg.body.kind) {
        case Msg::line: {
          L2Ev e; e.kind = L2Ev::enter; e.sm = msg.sm; e.x = msg.body.x;
          push(msg.stamp, std::move(e));
          break;
        }
        case Msg::peer: {
          u64 to = msg.body.p.to;
          u64 d = pairTensor(msg.body.p.req) && c.pairOut > 0 ? c.pairOut : c.dsmemOut;
          send(msg.stamp + d, to, msg.body);
          break;
        }
        case Msg::peerAnswer: {
          u64 d = msg.body.pair && c.pairBack > 0 ? c.pairBack : c.dsmemBack;
          send(msg.stamp + d, msg.body.key.sm, msg.body);
          break;
        }
        case Msg::answer: throw std::runtime_error("an answer sent to the L2");
      }
    }
    u64 at;
    while (events.minKey(at) && at < stop) step(at, events.pop());
    std::vector<Stamped> out;
    out.swap(outbox);
    return out;
  }
};

}  // namespace tsim
