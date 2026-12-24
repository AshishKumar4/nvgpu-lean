// tsim FILE...: replay launches the Lean engine's functional mode recorded (`lake exe sim SPEC --tsim DIR`,
// `NV.Core.Tsim`) and print each one's report as the timed engine prints it.
#include <cstdio>
#include <cstring>

#include "json.h"
#include "l2.h"
#include "trace.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: tsim FILE.tsim...\n");
    return 2;
  }
  for (int i = 1; i < argc; ++i) {
    FILE* f = fopen(argv[i], "rb");
    if (!f) {
      fprintf(stderr, "tsim: cannot open %s\n", argv[i]);
      return 1;
    }
    try {
      tsim::Trace t = tsim::Reader(f).read();
      tsim::Json j = tsim::Json::parse(t.json);
      size_t events = 0;
      for (auto& w : t.warps) events += w.events.size();
      printf("%s: %s, %zu instructions, %zu warps, %zu issues\n", argv[i], j["params"]["name"].s.c_str(),
             t.code.size(), t.warps.size(), events);
    } catch (const std::exception& e) {
      fprintf(stderr, "tsim: %s: %s\n", argv[i], e.what());
      fclose(f);
      return 1;
    }
    fclose(f);
  }
  return 0;
}
