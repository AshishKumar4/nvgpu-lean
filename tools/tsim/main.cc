// tsim [--fresh] [--machine-in] [--counters FILE] [--machine-out FILE] FILE.tsim...: replay launches the
// Lean engine's functional mode recorded (`lake exe sim SPEC --tsim DIR`, `NV.Core.Tsim`), in order on one
// machine, and print each one's report as `lake exe sim` prints the timed engine's (`NV.Launch.Report.report`).
//   The machine: a fresh one, its caches carried from launch to launch as `lake exe sim` carries them
//   (`--fresh`: each launch on a fresh machine); with `--machine-in`, each launch on the machine its file holds
//   after its warps (`NV.Core.TsimRun.machineBytes`, as `runTsim` writes it).
//   `--counters FILE`: the last launch's counters as JSON (`NV.Core.TsimRun.countersOf`); `--machine-out FILE`:
//   the machine after the last launch.
//   `--set SECTION.NAME=N` (repeatable): a number of the recording's configuration changed (`config.dramBanks=32`,
//   `params.barrierCycles=20`, `timing.FFMA.latency=5`): what-if timing on one recording, a derived value set directly; the Lean
//   parameters stay the source of truth.
//   `--clocks FILE`: each launch's clock reads (TSIM0003 recordings), a line each: launch, CTA, warp, code index, the
//   cycle it issued at (the value it read: `%clock64`, or with kind 2 the global timer's cycle), kind. A
//   microbenchmark that times itself with its clock reads is then measured from the replay.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine.h"

int main(int argc, char** argv) {
  bool fresh = false, machineIn = false;
  std::string countersOut, machineOut, clocksOut;
  std::vector<std::string> files, sets;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--fresh") == 0) fresh = true;
    else if (std::strcmp(argv[i], "--machine-in") == 0) machineIn = true;
    else if (std::strcmp(argv[i], "--counters") == 0 && i + 1 < argc) countersOut = argv[++i];
    else if (std::strcmp(argv[i], "--machine-out") == 0 && i + 1 < argc) machineOut = argv[++i];
    else if (std::strcmp(argv[i], "--set") == 0 && i + 1 < argc) sets.push_back(argv[++i]);
    else if (std::strcmp(argv[i], "--clocks") == 0 && i + 1 < argc) clocksOut = argv[++i];
    else files.push_back(argv[i]);
  }
  if (files.empty()) {
    fprintf(stderr, "usage: tsim [--fresh] [--machine-in] [--counters FILE] [--machine-out FILE] FILE.tsim...\n");
    return 2;
  }
  std::unique_ptr<tsim::Machine> machine;
  for (size_t i = 0; i < files.size(); ++i) {
    FILE* f = fopen(files[i].c_str(), "rb");
    if (!f) {
      fprintf(stderr, "tsim: cannot open %s\n", files[i].c_str());
      return 1;
    }
    try {
      auto t0 = std::chrono::steady_clock::now();
      auto since = [&t0]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
      tsim::Reader rd(f);
      tsim::Trace t = rd.read();
      double readSec = since();
      tsim::Engine e(t, sets);
      if (machineIn) machine = std::make_unique<tsim::Machine>(tsim::readMachine(rd));
      else if (!machine) machine = std::make_unique<tsim::Machine>(tsim::Machine::fresh(e.p, e.lineBytes));
      fclose(f);
      double setupSec = since();
      tsim::Counters c = e.run(*machine, fresh);
      // `TSIM_PROFILE`: where the wall time went, to standard error.
      if (getenv("TSIM_PROFILE"))
        fprintf(stderr, "tsim: read %.1f s, setup %.1f s, run %.1f s (phase A %.1f s over %llu quanta, %u threads)\n",
                readSec, setupSec - readSec, since() - setupSec, e.phaseASec, (unsigned long long)e.quanta, tsim::poolSize());
      // The tail: CTAs per SM, and the SMs that finish last with their CTA counts and last CTAs' starts.
      // `TSIM_CODE=LO:HI` (byte offsets, hex): the instructions there, each with its control word and footprint.
      if (const char* range = getenv("TSIM_CODE")) {
        unsigned long lo = strtoul(range, nullptr, 16), hi = lo;
        if (const char* colon = strchr(range, ':')) hi = strtoul(colon + 1, nullptr, 16);
        for (size_t pc = 0; pc < e.code.size(); ++pc) {
          const auto& in = e.ins(pc);
          if (in.byteOffset < lo || in.byteOffset > hi) continue;
          fprintf(stderr, "  %#06x %-28s stall %u wbar %d rbar %d wait %#x guard %d reads", in.byteOffset, in.form.c_str(),
                  in.stall, in.wbar, in.rbar, in.wait, in.guard);
          for (auto l : in.reads) fprintf(stderr, " %u", l);
          fprintf(stderr, " writes");
          for (auto l : in.writes) fprintf(stderr, " %u", l);
          fprintf(stderr, "\n");
        }
      }
      if (getenv("TSIM_PROFILE")) {
        std::vector<size_t> order(e.sms.size());
        for (size_t k = 0; k < order.size(); ++k) order[k] = k;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return e.sms[a].lastExit > e.sms[b].lastExit; });
        unsigned long long lo = ~0ull, hi = 0, sum = 0;
        for (auto& sm : e.sms) { lo = std::min<unsigned long long>(lo, sm.placed); hi = std::max<unsigned long long>(hi, sm.placed); sum += sm.placed; }
        fprintf(stderr, "tsim: CTAs an SM %llu min, %.2f avg, %llu max; last to finish (SM: CTAs, last start, end):", lo,
                (double)sum / std::max<size_t>(e.sms.size(), 1), hi);
        for (size_t k = 0; k < std::min<size_t>(8, order.size()); ++k) {
          auto& sm = e.sms[order[k]];
          fprintf(stderr, " %zu: %llu, %llu, %llu;", order[k], (unsigned long long)sm.placed,
                  (unsigned long long)sm.lastStart, (unsigned long long)sm.lastExit);
        }
        auto& first = e.sms[order.back()];
        fprintf(stderr, " first to finish %zu: %llu, %llu, %llu\n", order.back(), (unsigned long long)first.placed,
                (unsigned long long)first.lastStart, (unsigned long long)first.lastExit);
        // Every SM, in order: its GPC, CTAs, active cycles (sm__cycles_active's instances), and last CTA's start and end.
        fprintf(stderr, "tsim: SMs (sm gpc ctas active lastStart end):");
        std::vector<unsigned long long> gpc;
        for (size_t g = 0; g < e.p.gpcSMs.size(); ++g)
          for (unsigned long long n = 0; n < e.p.gpcSMs[g]; ++n) gpc.push_back(g);
        for (size_t k = 0; k < e.sms.size(); ++k)
          fprintf(stderr, " %zu %llu %llu %llu %llu %llu;", k, k < gpc.size() ? gpc[k] : 0ull, (unsigned long long)e.sms[k].placed,
                  (unsigned long long)e.sms[k].activeCycles, (unsigned long long)e.sms[k].lastStart,
                  (unsigned long long)e.sms[k].lastExit);
        fprintf(stderr, "\n");
        // The DRAM channels' balance: the bytes the busiest moved against the mean.
        if (e.l2 && !e.l2->chanBytes.empty()) {
          unsigned long long mx = 0, sum = 0;
          for (auto b : e.l2->chanBytes) { mx = std::max<unsigned long long>(mx, b); sum += b; }
          fprintf(stderr, "tsim: DRAM channels: busiest %llu bytes, mean %.0f (%.2fx)\n", mx,
                  (double)sum / e.l2->chanBytes.size(), mx * (double)e.l2->chanBytes.size() / std::max<unsigned long long>(sum, 1));
        }
        if (e.l2 && e.l2->reads)
          fprintf(stderr, "tsim: DRAM reads %llu, cycles each: queued %.0f, on the channel %.0f, bank %.0f, then %.0f\n",
                  (unsigned long long)e.l2->reads, (double)e.l2->readQueued / e.l2->reads, (double)e.l2->readOnChan / e.l2->reads,
                  (double)e.l2->readBank / e.l2->reads, (double)e.l2->readFixed / e.l2->reads);
        if (e.l2 && !e.l2->readLat.empty()) {
          std::vector<uint32_t> v = e.l2->readLat;
          std::sort(v.begin(), v.end());
          auto q = [&](double x) { return v[std::min(v.size() - 1, (size_t)(x * v.size()))]; };
          fprintf(stderr, "tsim: DRAM read cycles, queued to filled: p10 %u, p50 %u, p90 %u, p99 %u\n", q(.1), q(.5), q(.9), q(.99));
        }
        // The issue mix: warp instructions by form (opcode and modifiers), the most issued first.
        std::map<std::string, unsigned long long> byForm;
        unsigned long long all = 0;
        for (auto& r : e.runs)
          for (size_t pc = 0; pc < r.issuedAt.size(); ++pc)
            if (r.issuedAt[pc]) { byForm[e.ins(pc).form] += r.issuedAt[pc]; all += r.issuedAt[pc]; }
        std::vector<std::pair<unsigned long long, std::string>> mix;
        for (auto& [f, n] : byForm) mix.push_back({n, f});
        std::sort(mix.rbegin(), mix.rend());
        fprintf(stderr, "tsim: issue mix of %llu:", all);
        for (size_t k = 0; k < std::min<size_t>(20, mix.size()); ++k)
          fprintf(stderr, " %s %.1f%%;", mix[k].second.c_str(), 100.0 * mix[k].first / std::max<unsigned long long>(all, 1));
        fprintf(stderr, "\n");
        // The instructions waited on most: each one's warps' cycles waiting to issue it, by reason, as ncu's source
        // view counts them (a stall is the next instruction's).
        std::vector<std::array<unsigned long long, 12>> at(e.code.size(), std::array<unsigned long long, 12>{});
        std::vector<unsigned long long> issues(e.code.size(), 0);
        unsigned long long waited = 0;
        for (auto& r : e.runs) {
          for (size_t pc = 0; pc < r.stallAt.size(); ++pc)
            for (int k = 0; k < 12; ++k) { at[pc][k] += r.stallAt[pc][k]; waited += r.stallAt[pc][k]; }
          for (size_t pc = 0; pc < r.issuedAt.size(); ++pc) issues[pc] += r.issuedAt[pc];
        }
        // Each reason's cycles an issue over the launch, a reason a cycle (the one found when the warp was last looked
        // at), as ncu's smsp__average_warp_latency_issue_stalled_* sample them; the report's stalls line, the engine's,
        // gives each wait wholly to its last reason.
        std::array<unsigned long long, 12> byReason{};
        unsigned long long issuedAll = 0;
        for (size_t pc = 0; pc < at.size(); ++pc) {
          for (int r = 0; r < 12; ++r) byReason[r] += at[pc][r];
          issuedAll += issues[pc];
        }
        fprintf(stderr, "tsim: stall cycles an issue:");
        for (int r = 0; r < 12; ++r)
          if (byReason[r]) fprintf(stderr, " %s %.2f;", tsim::stallName(r), (double)byReason[r] / std::max<unsigned long long>(issuedAll, 1));
        fprintf(stderr, "\n");
        std::vector<std::pair<unsigned long long, size_t>> worst;
        for (size_t pc = 0; pc < at.size(); ++pc) {
          unsigned long long n = 0;
          for (auto x : at[pc]) n += x;
          if (n) worst.push_back({n, pc});
        }
        std::sort(worst.rbegin(), worst.rend());
        // With it, `TSIM_STALLS=FILE`: every instruction's issues and its warps' waiting cycles by reason, a line each (byte
        // offset, form, issues, then the twelve reasons in tsim::stallName order), to match against a profiler's
        // per-instruction samples; appended, each launch under its own header (a process each kernel under
        // NVGPU_LEAN_TSIM starts at launch 0 again).
        if (const char* path = getenv("TSIM_STALLS")) {
          FILE* o = fopen(path, "a");
          if (!o) throw std::runtime_error(std::string("cannot write ") + path);
          fprintf(o, "# launch %zu %s: offset form issues", i, e.kernel.c_str());
          for (int r = 0; r < 12; ++r) fprintf(o, " %s", tsim::stallName(r));
          fprintf(o, "\n");
          for (size_t pc = 0; pc < at.size(); ++pc) {
            fprintf(o, "%#06x %s %llu", e.ins(pc).byteOffset, e.ins(pc).form.c_str(), issues[pc]);
            for (int r = 0; r < 12; ++r) fprintf(o, " %llu", at[pc][r]);
            fprintf(o, "\n");
          }
          fclose(o);
        }
        fprintf(stderr, "tsim: waited on most (offset form: share of all waiting, issues, cycles an issue by reason):\n");
        for (size_t k = 0; k < std::min<size_t>(30, worst.size()); ++k) {
          auto [n, pc] = worst[k];
          fprintf(stderr, "  %#06x %-28s %5.1f%% %10llu", e.ins(pc).byteOffset, e.ins(pc).form.c_str(),
                  100.0 * n / std::max<unsigned long long>(waited, 1), issues[pc]);
          for (int r = 0; r < 12; ++r)
            if (at[pc][r] * 20 >= n)
              fprintf(stderr, " %s %.1f", tsim::stallName(r), (double)at[pc][r] / std::max<unsigned long long>(issues[pc], 1));
          fprintf(stderr, "\n");
        }
      }
      fputs(tsim::report(i, e.kernel, c).c_str(), stdout);
      if (!clocksOut.empty()) {
        FILE* o = fopen(clocksOut.c_str(), i == 0 ? "w" : "a");
        if (!o) throw std::runtime_error("cannot write " + clocksOut);
        std::vector<std::array<tsim::u64, 5>> all;
        for (auto& r : e.runs) all.insert(all.end(), r.clockReads.begin(), r.clockReads.end());
        std::sort(all.begin(), all.end());
        for (auto& x : all)
          fprintf(o, "%zu %llu %llu %llu %llu %llu\n", i, (unsigned long long)x[0], (unsigned long long)x[1],
                  (unsigned long long)x[2], (unsigned long long)x[3], (unsigned long long)x[4]);
        fclose(o);
      }
      if (i + 1 == files.size() && !countersOut.empty()) {
        FILE* o = fopen(countersOut.c_str(), "w");
        if (!o) throw std::runtime_error("cannot write " + countersOut);
        fputs(tsim::countersJson(c).c_str(), o);
        fclose(o);
      }
      if (i + 1 == files.size() && !machineOut.empty()) {
        FILE* o = fopen(machineOut.c_str(), "wb");
        if (!o) throw std::runtime_error("cannot write " + machineOut);
        tsim::writeMachine(o, *machine);
        fclose(o);
      }
    } catch (const std::exception& ex) {
      fprintf(stderr, "tsim: %s: %s\n", files[i].c_str(), ex.what());
      return 1;
    }
  }
  return 0;
}
