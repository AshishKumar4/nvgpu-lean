// The L2 side of the memory system: NV.Core.Memory.L2, its timing. The crossbar's far side, the slices and
// their partitions, the DRAM channels and banks, the slices' atomic units, the GPC and TPC links and the
// SM-to-SM network, as the engine's processes (L2Sys): each partition's, the memory's and the crossbar's, run
// apart a leg at a time (Config::leg). The request machine (data, and its checks) is Lean's: tsim keeps no data.
#pragma once
#include <deque>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

#include "mem.h"

namespace tsim {

struct L2Txn {
  u64 sm = 0;
  LineReq x;
  bool far = false, forwarded = false;
  bool crosses() const { return far && (x.copy < 0 || forwarded); }
};

// RetX: what an answer's way back over the crossbar needs of its request.
struct RetX {
  u64 sm = 0, txn = 0, bytes = 0, nResp = 0;
  bool crosses = false;
  long copied = -1;  // a read forwarded from its copy slice: the copy slice (line and sectors below)
  u64 line = 0, sectors = 0;
};

// Waiter: a DRAM read's waiter at a partition's process: its txn there, ready, then to its atomic unit or back.
struct Waiter {
  u64 lp = 0, ready = 0, txn = 0;
  bool atom = false;
};

// ReadReq: a slice's DRAM read, at the memory's process a leg after it left the slice.
struct ReadReq {
  u64 sm = 0, slice = 0, line = 0, mask = 0, after = 0, left = 0;
  bool code = false, join = false;
  Waiter waiter;
};

struct L2Ev {
  enum Kind { enter, arrive, forward, slice, atom, filled, started, invalidate, copied, ret, xret, read, writeBack, chan, wake }
      kind = enter;
  u64 sm = 0;  // enter
  LineReq x;   // enter
  L2Txn y;     // arrive, forward
  u64 id = 0;  // slice, atom, ret: txn; filled, started, invalidate, copied: slice; chan, wake: channel
  u64 line = 0, ready = 0, mask = 0;  // filled (ready), started (mask, ready: fill), invalidate, copied (mask: sectors)
  RetX r;      // xret
  ReadReq rd;  // read; writeBack: line, mask = bytes
};

struct DramRead {
  u64 sm = 0, slice = 0, line = 0, mask = 0, after = 0, queued = 0, left = 0;
  bool code = false;
  std::vector<Waiter> waiters;
};

inline u64 pairKey(u64 a, u64 b) { return a * 0x100000000ull + b; }

// One of the L2 side's processes (L2Sys): the state of the part it owns (lp), its messages to the others
// (outgoing: process, cycle, event).
struct L2Mem {
  const Config& c;
  u64 lp = 0;
  std::vector<std::tuple<u64, u64, L2Ev>> outgoing;
  std::vector<Port> ports;
  std::vector<Rate> rates;
  std::vector<Tags> l2;
  std::vector<std::unordered_map<u64, std::pair<u64, u64>>> l2Fill;  // per slice: line -> (mask, ready)
  std::unordered_map<u64, bool> queuedReads;                         // (slice, line): a read queued, not started as known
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
  std::unordered_map<u64, u64> dramOf;                      // (slice, line) -> dram read not started
  std::unordered_map<u64, std::pair<u64, u64>> startedOf;   // (slice, line) -> started read's (mask, fill)
  std::map<std::pair<u64, u64>, std::deque<u64>> chanQ;     // (channel, sm) -> reads
  std::vector<std::deque<u64>> chanTurn;
  std::vector<std::deque<u64>> chanFifo;  // Config::dramSchedQueue: each channel's reads in arrival order
  // Config::dramQueue: per channel, its reads waiting, and the reads for its lines held in arrival order.
  std::vector<u64> chanWaiting;
  std::vector<std::deque<u64>> held;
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

  // L2Mem.init: process lp, the tags of its slices as an earlier launch left them (empty if they do not fit).
  L2Mem(const Config& c, u64 lp, const std::vector<Tags>& tags) : c(c), lp(lp) {
    for (u64 i = 0; i < c.slices; ++i) rates.push_back(c.slice);
    for (u64 i = 0; i < c.slices; ++i) rates.push_back(c.atom);
    for (u64 i = 0; i < c.channels; ++i) rates.push_back(c.channel);
    rates.push_back(c.far);
    rates.push_back(c.far);
    for (u64 i = 0; i < c.gpcs; ++i) rates.push_back(c.gpcLink);
    for (u64 i = 0; i < c.tpcs; ++i) rates.push_back(c.tpcLink);
    ports.assign(rates.size(), Port{});
    l2.resize(c.slices);
    for (u64 s = 0; s < c.slices; ++s)
      if (c.partOf(s) == lp) l2[s] = tags.size() == c.slices ? tags[s] : Tags(c.l2Sets, c.l2Ways);
    l2Fill.resize(c.slices);
    chanTurn.resize(c.channels);
    chanFifo.resize(c.channels);
    chanWaiting.assign(c.channels, 0);
    held.resize(c.channels);
    chanArmed.assign(c.channels, false);
    sliceSectors.assign(c.slices, 0);
    if (c.dirtyLines == 0) return;
    // The lines an earlier launch left dirty, oldest use first.
    dirtyAt.resize(c.slices);
    dirtyQ.resize(c.slices);
    for (u64 s = 0; s < c.slices; ++s) {
      if (c.partOf(s) != lp) continue;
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
  void emit(u64 to, u64 t, L2Ev e) { outgoing.emplace_back(to, t, std::move(e)); }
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

  // The crossbar: a far line request without a copy slice crosses the link to its home slice.
  void enterStage(u64 t, u64 sm, const LineReq& x) {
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
    L2Ev e; e.kind = L2Ev::arrive; e.y.sm = sm; e.y.x = x; e.y.far = true;
    emit(c.partOf(x.slice), last + c.out[1], std::move(e));
  }

  // The crossbar: a read its copy slice lacks crosses the link to its home slice.
  void forwardStage(u64 t, L2Txn y) {
    u64 last = take(farBase(), t, y.x.bytes).second;
    counters.l2FarSectors += popcount(y.x.sectors);
    y.forwarded = true;
    u64 slice = y.x.slice;
    L2Ev e; e.kind = L2Ev::arrive; e.y = std::move(y);
    emit(c.partOf(slice), last + c.out[1] - c.out[0] - c.leg(), std::move(e));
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

  // The memory: a dirty line evicted from a slice, written back on its channel.
  void writeBackStage(u64 t, u64 line, u64 bytes) {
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

  // A dirty line a slice evicts at t goes to the memory a leg later.
  void writeBack(u64 t, bool evicted, u64 line, u64 dirty) {
    if (!evicted || dirty == 0) return;
    L2Ev e; e.kind = L2Ev::writeBack; e.line = line; e.mask = popcount(dirty) * c.sectorBytes;
    emit(c.memLp(), t + c.leg(), std::move(e));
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

  // L2Mem.openRead: a slice read's entry, which later reads of the line join until it starts.
  u64 openRead(const ReadReq& r, u64 t) {
    DramRead d;
    d.sm = r.sm; d.slice = r.slice; d.line = r.line; d.mask = r.mask; d.after = r.after; d.code = r.code;
    d.left = r.left; d.queued = t;
    d.waiters.push_back(r.waiter);
    u64 id;
    if (!freeDram.empty()) { id = freeDram.back(); freeDram.pop_back(); dram[id] = std::move(d); }
    else { id = dram.size(); dram.push_back(std::move(d)); }
    dramOf[pairKey(r.slice, r.line)] = id;
    return id;
  }

  // L2Mem.queueRead: read id queued on its line's channel at t, after a code line's wait (Config::codeDramReads).
  void queueRead(u64 t, u64 id) {
    DramRead& d = dram[id];
    if (d.code && c.codeDramReads != 0) {
      std::vector<u64> reading;
      for (u64 r : codeDram[d.sm])
        if (r > d.left) reading.push_back(r);
      u64 after = d.after;
      if (reading.size() >= c.codeDramReads) {
        u64 mn = reading[0];
        for (u64 r : reading) mn = std::min(mn, r);
        after = std::max(after, mn + c.dramExtra);
      }
      reading.push_back(std::max(after, d.left + c.dramExtra));
      codeDram[d.sm] = std::move(reading);
      d.after = after;
    }
    u64 ch = channelOf(d.line);
    if (chanTurn.size() <= ch) chanTurn.resize(ch + 1);
    if (chanArmed.size() <= ch) chanArmed.resize(ch + 1, false);
    if (c.dramSchedQueue != 0) chanFifo[ch].push_back(id);
    else {
      auto& q = chanQ[{ch, d.sm}];
      if (q.empty()) chanTurn[ch].push_back(d.sm);
      q.push_back(id);
    }
    chanWaiting[ch] += 1;
    armChan(ch, t);
  }

  // L2Mem.release: waiter w of a read arriving at fill goes on at its process.
  void release(u64 t, u64 fill, const Waiter& w) {
    L2Ev e; e.kind = w.atom ? L2Ev::atom : L2Ev::ret; e.id = w.txn;
    emit(w.lp, std::max(t + c.leg(), std::max(w.ready, fill)), std::move(e));
  }

  void openAndQueue(u64 t, const ReadReq& r) {
    u64 id = openRead(r, t);
    u64 ch = channelOf(r.line);
    if (c.dramQueue != 0 && (!held[ch].empty() || chanWaiting[ch] >= c.dramQueue)) held[ch].push_back(id);
    else queueRead(t, id);
  }

  // L2Mem.readStage: a slice's read arriving at t.
  void readStage(u64 t, ReadReq r) {
    u64 key = pairKey(r.slice, r.line);
    auto q = dramOf.find(key);
    if (q != dramOf.end()) {
      DramRead& d = dram[q->second];
      d.mask |= r.mask;
      d.waiters.push_back(r.waiter);
      return;
    }
    auto st = startedOf.find(key);
    if (st != startedOf.end() && st->second.second > t) {
      auto [mask, fill] = st->second;
      if ((r.mask & mask) == r.mask) release(t, fill, r.waiter);
      else { r.after = std::max(r.after, fill); openAndQueue(t, r); }
      return;
    }
    if (r.join && r.mask == 0) release(t, t, r.waiter);
    else openAndQueue(t, r);
  }

  // L2Mem.chanStage: the memory's channel ch at t.
  void chanStage(u64 t, u64 ch) {
    chanArmed[ch] = false;
    u64 ci = chanBase() + ch;
    auto freeIn = [&]() { return (u64)(ports[ci].free / std::max<u64>(c.channel.units, 1)); };
    if (freeIn() > t) { armChan(ch, freeIn()); return; }
    bool readsWaiting = c.dramSchedQueue != 0 ? !chanFifo[ch].empty() : ch < chanTurn.size() && !chanTurn[ch].empty();
    if (ch < writeQ.size() && !writeQ[ch].empty()) {
      // The write buffer drains from full down to half, and whenever no read waits.
      auto& q = writeQ[ch];
      if (q.size() >= c.writeBuffer) draining[ch] = true;
      if (q.size() <= c.writeBuffer / 2) draining[ch] = false;
      if (draining[ch] || !readsWaiting) {
        takeChan(ch, t, q.front(), true);
        q.pop_front();
        armChan(ch, std::max(t + 1, freeIn()));
        return;
      }
    }
    if (!readsWaiting) return;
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
    u64 fill = std::max(d.after, cLast + wait + c.dramExtra - c.leg());
    readQueued += t - std::min(t, d.queued); readOnChan += cLast - std::min(cLast, t); readBank += wait;
    readFixed += fill - (cLast + wait); reads += 1;
    u64 lp = c.partOf(d.slice);
    dramOf.erase(pairKey(d.slice, d.line));
    startedOf[pairKey(d.slice, d.line)] = {d.mask, fill};
    freeDram.push_back(id);
    {
      L2Ev e; e.kind = L2Ev::started; e.id = d.slice; e.line = d.line; e.mask = d.mask; e.ready = fill;
      emit(lp, t + c.leg(), std::move(e));
    }
    L2Ev f; f.kind = L2Ev::filled; f.id = d.slice; f.line = d.line; f.ready = fill;
    emit(lp, fill, f);
    push(fill, f);
    for (auto& w : d.waiters) release(t, fill, w);
    // The channel has room: its held reads look again (Config::dramQueue).
    if (!held[ch].empty()) {
      L2Ev w; w.kind = L2Ev::wake; w.id = ch;
      push(t, w);
    }
    bool more = c.dramSchedQueue != 0 ? !chanFifo[ch].empty() : !chanTurn[ch].empty();
    if (more || (ch < writeQ.size() && !writeQ[ch].empty())) armChan(ch, std::max(t, freeIn()));
  }

  // L2Mem.resume: channel ch's held reads in order, while it has room.
  void resume(u64 t, u64 ch) {
    while (chanWaiting[ch] < c.dramQueue && !held[ch].empty()) {
      u64 id = held[ch].front();
      held[ch].pop_front();
      queueRead(t, id);
    }
  }

  void filledStage(u64 s, u64 line, u64 ready) {
    if (lp == c.memLp()) {
      auto it = startedOf.find(pairKey(s, line));
      if (it != startedOf.end() && it->second.second == ready) startedOf.erase(it);
      return;
    }
    auto& f = l2Fill[s];
    auto it = f.find(line);
    if (it != f.end() && it->second.second == ready) f.erase(it);
  }

  void startedStage(u64 s, u64 line, u64 mask, u64 fill) {
    queuedReads.erase(pairKey(s, line));
    auto& f = l2Fill[s];
    auto it = f.find(line);
    u64 m = it != f.end() ? it->second.first : mask;
    f[line] = {m, fill};
  }

  void dropCopies(u64 t, const LineReq& x) {
    if (!c.farCopies) return;
    u64 home = c.partOf(x.slice);
    for (u64 q = 0; q < c.partitions; ++q)
      if (q != home) {
        L2Ev e; e.kind = L2Ev::invalidate; e.id = copySlice(c, x.line, q); e.line = x.line; e.mask = x.sectors;
        emit(q, t + c.leg(), std::move(e));
      }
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
    freeTxns.push_back(id);
    cur.coming |= y.x.sectors;
    cur.leaders += 1;
    copyFill[key] = std::move(cur);
    L2Ev e; e.kind = L2Ev::forward; e.y = y;
    emit(c.xbarLp(), sLast + c.leg(), std::move(e));
  }

  void sliceStage(u64 t, u64 id) {
    {
      L2Txn& y = txns[id];
      if (y.x.copy >= 0 && !y.forwarded) { copyStage(t, id, (u64)y.x.copy); return; }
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
      dropCopies(t, x);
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
    Waiter w; w.lp = lp; w.ready = ready; w.txn = id; w.atom = write;
    if (write) dropCopies(t, x);
    bool queuedHere = queuedReads.count(pairKey(x.slice, x.line)) != 0;
    if (miss != 0) {
      u64 mbytes = popcount(miss) * c.sectorBytes;
      counters.dramReadBytes += mbytes;
      l2Fill[x.slice][x.line] = {pmask | miss, queuedFill};
      queuedReads[pairKey(x.slice, x.line)] = true;
      L2Ev e; e.kind = L2Ev::read;
      e.rd.sm = sm; e.rd.slice = x.slice; e.rd.line = x.line; e.rd.mask = miss; e.rd.after = queued ? 0 : pready;
      e.rd.code = x.code; e.rd.left = sLast; e.rd.waiter = w; e.rd.join = queuedHere;
      emit(c.memLp(), sLast + c.leg(), std::move(e));
      return;
    }
    if ((x.sectors & pmask) != 0 && queued && queuedHere) {
      L2Ev e; e.kind = L2Ev::read;
      e.rd.sm = sm; e.rd.slice = x.slice; e.rd.line = x.line; e.rd.mask = 0; e.rd.after = 0;
      e.rd.code = x.code; e.rd.left = sLast; e.rd.waiter = w; e.rd.join = true;
      emit(c.memLp(), sLast + c.leg(), std::move(e));
      return;
    }
    L2Ev ev;
    ev.kind = write ? L2Ev::atom : L2Ev::ret;
    ev.id = id;
    push(ready, ev);
  }

  void atomStage(u64 t, u64 id) {
    const L2Txn& y = txns[id];
    u64 last = take(atomBase() + y.x.slice, t, y.x.nLanes).second;
    L2Ev e; e.kind = L2Ev::ret; e.id = id;
    push(last + c.atomCycles, e);
  }

  // L2Mem.retStage: the answer leaves the slice at t, for the crossbar a leg later.
  void retStage(u64 t, u64 id) {
    freeTxns.push_back(id);
    const L2Txn y = txns[id];
    const LineReq& x = y.x;
    L2Ev e; e.kind = L2Ev::xret;
    e.r.sm = y.sm; e.r.txn = x.txn; e.r.crosses = y.crosses();
    e.r.bytes = x.op == Op::ld ? popcount(x.sectors) * c.sectorBytes : x.op == Op::atom ? x.nLanes * x.reqBytes : 0;
    bool returns = x.op == Op::ld || x.op == Op::atom || x.op == Op::mbar;
    e.r.nResp = returns ? x.nLanes : 0;
    if (x.copy >= 0 && y.forwarded && x.op == Op::ld) { e.r.copied = x.copy; e.r.line = x.line; e.r.sectors = x.sectors; }
    emit(c.xbarLp(), t + c.leg(), std::move(e));
  }

  // L2Mem.xretStage: the crossbar: an answer's way back from its slice.
  void xretStage(u64 t, const RetX& r) {
    u64 last = t;
    if (r.crosses) last = take(farBase() + 1, t, r.bytes).second;
    u64 atCopy = last + c.back[r.crosses ? 1 : 0] - c.back[0] - c.leg();
    if (r.bytes > 0 && c.gpcLink.units > 0 && r.sm < c.gpcOf.size()) {
      u64 g = c.gpcOf[r.sm];
      last = take(gpcBase() + g, last, r.bytes).second;
      gpcBytes[g] += r.bytes;
    }
    if (r.bytes > 0 && c.tpcLink.units > 0 && r.sm / 2 < c.tpcs) last = take(tpcBase() + r.sm / 2, last, r.bytes).second;
    u64 answer = last + c.back[r.crosses ? 1 : 0] - c.leg();
    if (r.copied >= 0) {
      L2Ev e; e.kind = L2Ev::copied; e.id = (u64)r.copied; e.line = r.line; e.mask = r.sectors;
      emit(c.partOf((u64)r.copied), atCopy, std::move(e));
    }
    Msg m;
    m.kind = Msg::answer;
    m.txn = r.txn;
    m.nResp = r.nResp;
    send(answer, r.sm, std::move(m));
  }

  // L2Mem.copiedStage: a forwarded read's line left at its copy slice; the reads waiting there look again.
  void copiedStage(u64 t, u64 cs, u64 line, u64 sectors) {
    fillL2(t, cs, line, sectors, false);
    auto it = copyFill.find(pairKey(cs, line));
    if (it == copyFill.end()) return;
    std::vector<u64> waiting = std::move(it->second.waiting);
    if (it->second.leaders <= 1) copyFill.erase(it);
    else { it->second.leaders -= 1; it->second.waiting.clear(); }
    for (u64 w : waiting) {
      L2Ev e; e.kind = L2Ev::slice; e.id = w;
      push(t, e);
    }
  }

  void step(u64 t, L2Ev e) {
    switch (e.kind) {
      case L2Ev::enter: enterStage(t, e.sm, e.x); break;
      case L2Ev::arrive: sliceStage(t, allocTxn(std::move(e.y))); break;
      case L2Ev::forward: forwardStage(t, std::move(e.y)); break;
      case L2Ev::slice: sliceStage(t, e.id); break;
      case L2Ev::atom: atomStage(t, e.id); break;
      case L2Ev::filled: filledStage(e.id, e.line, e.ready); break;
      case L2Ev::started: startedStage(e.id, e.line, e.mask, e.ready); break;
      case L2Ev::invalidate: l2[e.id].invalidate(e.line, e.mask); break;
      case L2Ev::copied: copiedStage(t, e.id, e.line, e.mask); break;
      case L2Ev::ret: retStage(t, e.id); break;
      case L2Ev::xret: xretStage(t, e.r); break;
      case L2Ev::read: readStage(t, std::move(e.rd)); break;
      case L2Ev::writeBack: writeBackStage(t, e.line, e.mask); break;
      case L2Ev::chan: chanStage(t, e.id); break;
      case L2Ev::wake: resume(t, e.id); break;
    }
  }

  // L2Mem.runUntil: the process's events before stop.
  void runUntil(u64 stop) {
    u64 at;
    while (events.minKey(at) && at < stop) step(at, events.pop());
  }
};

// L2Sys: the L2 side's processes, run apart a leg at a time, their messages exchanged in between in
// (cycle, process, order) order.
struct L2Sys {
  const Config& c;
  std::vector<L2Mem> lps;

  L2Sys(const Config& c, const std::vector<Tags>& tags) : c(c) {
    for (u64 lp = 0; lp < c.lps(); ++lp) lps.emplace_back(c, lp, tags);
  }

  L2Mem& mem() { return lps[c.memLp()]; }
  Tags& tag(u64 s) { return lps[c.partOf(s)].l2[s]; }
  std::vector<Tags> tags() const {
    std::vector<Tags> t;
    for (u64 s = 0; s < c.slices; ++s) t.push_back(lps[c.partOf(s)].l2[s]);
    return t;
  }
  MemCounters countersNow() const {
    MemCounters k;
    for (auto& m : lps) k.add(m.countersNow());
    return k;
  }
  bool next(u64& t) const {
    bool any = false;
    for (auto& m : lps) {
      u64 x;
      if (m.next(x)) { t = any ? std::min(t, x) : x; any = true; }
    }
    return any;
  }
  u64 busyUntil() const {
    u64 b = 0;
    for (auto& m : lps) b = std::max(b, m.busyUntil());
    return b;
  }

  // L2Sys.receive: the SMs' messages of the quantum, in stamp order, each to the process it reaches.
  void receive(std::vector<Stamped>& msgs) {
    std::stable_sort(msgs.begin(), msgs.end(), [](const Stamped& a, const Stamped& b) { return a.before(b); });
    L2Mem& x = lps[c.xbarLp()];
    for (auto& msg : msgs) {
      switch (msg.body.kind) {
        case Msg::line: {
          const LineReq& lr = msg.body.x;
          bool far = c.partOf(lr.slice) != c.nearPartition.at(msg.sm);
          if (far && lr.copy < 0) {
            L2Ev e; e.kind = L2Ev::enter; e.sm = msg.sm; e.x = lr;
            x.push(msg.stamp, std::move(e));
          } else {
            L2Ev e; e.kind = L2Ev::arrive; e.y.sm = msg.sm; e.y.x = lr; e.y.far = far;
            lps[c.partOf(lr.copy >= 0 ? (u64)lr.copy : lr.slice)].push(msg.stamp + c.out[0], std::move(e));
          }
          break;
        }
        case Msg::peer: {
          u64 to = msg.body.p.to;
          u64 d = pairTensor(msg.body.p.req) && c.pairOut > 0 ? c.pairOut : c.dsmemOut;
          x.send(msg.stamp + d, to, msg.body);
          break;
        }
        case Msg::peerAnswer: {
          u64 d = msg.body.pair && c.pairBack > 0 ? c.pairBack : c.dsmemBack;
          x.send(msg.stamp + d, msg.body.key.sm, msg.body);
          break;
        }
        case Msg::answer: throw std::runtime_error("an answer sent to the L2");
      }
    }
  }

  // L2Sys.exchange: the processes' messages to each other, in (cycle, process, order) order.
  void exchange() {
    struct M { u64 t, src, idx, to; L2Ev e; };
    std::vector<M> all;
    for (u64 i = 0; i < lps.size(); ++i) {
      auto& out = lps[i].outgoing;
      for (u64 j = 0; j < out.size(); ++j) all.push_back({std::get<1>(out[j]), i, j, std::get<0>(out[j]), std::move(std::get<2>(out[j]))});
      out.clear();
    }
    std::sort(all.begin(), all.end(), [](const M& a, const M& b) {
      return a.t < b.t || (a.t == b.t && (a.src < b.src || (a.src == b.src && a.idx < b.idx)));
    });
    for (auto& m : all) lps[m.to].push(m.t, std::move(m.e));
  }

  // L2Sys.run: phase B of the quantum [start, stop): the processes a leg at a time. The messages for the SMs.
  std::vector<Stamped> run(std::vector<Stamped>& msgs, u64 start, u64 stop) {
    receive(msgs);
    u64 leg = c.leg();
    for (u64 w = start; w < stop; w += leg) {
      u64 end = std::min(w + leg, stop);
      for (auto& m : lps) m.runUntil(end);
      exchange();
    }
    std::vector<Stamped> out;
    out.swap(lps[c.xbarLp()].outbox);
    return out;
  }
};

}  // namespace tsim
