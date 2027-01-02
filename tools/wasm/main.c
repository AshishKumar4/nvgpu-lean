/* The WebAssembly module's two calls: `nvgpu_start` once, then `nvgpu_answer` per request (`NV.WasmDemo.demo`). */
#include <emscripten/emscripten.h>
#include <lean/lean.h>

extern void lean_initialize_runtime_module(void);
extern void lean_io_mark_end_initialization(void);
extern lean_object *initialize_nvgpu_Tools_WasmDemo(uint8_t builtin);
extern lean_object *nvgpu_demo(lean_object *request);

/* What the initializer of a module that imports `Lean` calls: here the runtime's alone, for the compiler is left out. */
void lean_initialize(void) { lean_initialize_runtime_module(); }

/* The one module that needs the compiler: a command used while the library is compiled, nothing that runs (`build.py`
   leaves it out, and the link fails if anything does call it). */
lean_object *initialize_nvgpu_NV_Formal_KernelRfl(uint8_t builtin) {
  (void)builtin;
  return lean_io_result_mk_ok(lean_box(0));
}

/* No task manager is started, so a task runs where it is spawned: the module has one thread. */
EMSCRIPTEN_KEEPALIVE int nvgpu_start(void) {
  lean_initialize_runtime_module();
  lean_object *res = initialize_nvgpu_Tools_WasmDemo(1);
  lean_io_mark_end_initialization();
  if (!lean_io_result_is_ok(res)) {
    lean_io_result_show_error(res);
    lean_dec(res);
    return 1;
  }
  lean_dec_ref(res);
  return 0;
}

static lean_object *answer;

/* The answer, valid until the next request. */
EMSCRIPTEN_KEEPALIVE const char *nvgpu_answer(const char *request) {
  if (answer) lean_dec(answer);
  answer = nvgpu_demo(lean_mk_string(request));
  return lean_string_cstr(answer);
}
