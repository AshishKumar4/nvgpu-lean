// tsim [--fresh] FILE.tsim...: replay launches the Lean engine's functional mode recorded
// (`lake exe sim SPEC --tsim DIR`, `NV.Core.Tsim`), in order on one machine (its caches carried from launch to
// launch, as `lake exe sim` carries them; `--fresh`: each on a fresh machine), and print each one's report as
// `lake exe sim` prints the timed engine's (`NV.Launch.Report.report`).
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "engine.h"

int main(int argc, char** argv) {
  bool fresh = false;
  std::vector<std::string> files;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--fresh") == 0) fresh = true;
    else files.push_back(argv[i]);
  }
  if (files.empty()) {
    fprintf(stderr, "usage: tsim [--fresh] FILE.tsim...\n");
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
      tsim::Trace t = tsim::Reader(f).read();
      fclose(f);
      tsim::Engine e(t);
      if (!machine) machine = std::make_unique<tsim::Machine>(tsim::Machine::fresh(e.p, e.lineBytes));
      tsim::Counters c = e.run(*machine, fresh);
      fputs(tsim::report(i, e.kernel, c).c_str(), stdout);
    } catch (const std::exception& ex) {
      fprintf(stderr, "tsim: %s: %s\n", files[i].c_str(), ex.what());
      return 1;
    }
  }
  return 0;
}
