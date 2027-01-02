/* The libuv calls Lean's runtime makes for files (`runtime/io.cpp`), each synchronous, over POSIX: libuv itself has no
   WebAssembly port, and nothing here needs its event loop. Errors are libuv's: negated `errno`. */
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <uv.h>

static int done(uv_fs_t *req, ssize_t result) {
  req->result = result < 0 ? -errno : result;
  return req->result < 0 ? (int)req->result : 0;
}

static void started(uv_fs_t *req) {
  memset(req, 0, sizeof *req);
}

const char *uv_strerror(int err) { return strerror(-err); }

static uv_timespec_t timespec(struct timespec t) { return (uv_timespec_t){t.tv_sec, t.tv_nsec}; }

static int stated(uv_fs_t *req, int result, const struct stat *s) {
  if (result == 0) {
    uv_stat_t *out = &req->statbuf;
    out->st_dev = s->st_dev;
    out->st_mode = s->st_mode;
    out->st_nlink = s->st_nlink;
    out->st_ino = s->st_ino;
    out->st_size = s->st_size;
    out->st_atim = timespec(s->st_atim);
    out->st_mtim = timespec(s->st_mtim);
    out->st_ctim = timespec(s->st_ctim);
  }
  return done(req, result);
}

int uv_fs_stat(uv_loop_t *loop, uv_fs_t *req, const char *path, uv_fs_cb cb) {
  struct stat s;
  started(req);
  return stated(req, stat(path, &s), &s);
}

int uv_fs_lstat(uv_loop_t *loop, uv_fs_t *req, const char *path, uv_fs_cb cb) {
  struct stat s;
  started(req);
  return stated(req, lstat(path, &s), &s);
}

int uv_fs_link(uv_loop_t *loop, uv_fs_t *req, const char *path, const char *to, uv_fs_cb cb) {
  started(req);
  return done(req, link(path, to));
}

int uv_fs_unlink(uv_loop_t *loop, uv_fs_t *req, const char *path, uv_fs_cb cb) {
  started(req);
  return done(req, unlink(path));
}

/* The two that make a name from a template hand it back in `req->path`. */
int uv_fs_mkdtemp(uv_loop_t *loop, uv_fs_t *req, const char *tpl, uv_fs_cb cb) {
  started(req);
  req->path = strdup(tpl);
  return done(req, mkdtemp((char *)req->path) ? 0 : -1);
}

int uv_fs_mkstemp(uv_loop_t *loop, uv_fs_t *req, const char *tpl, uv_fs_cb cb) {
  started(req);
  req->path = strdup(tpl);
  return done(req, mkstemp((char *)req->path));
}

void uv_fs_req_cleanup(uv_fs_t *req) {
  free((char *)req->path);
  req->path = NULL;
}

int uv_os_tmpdir(char *buffer, size_t *size) {
  strcpy(buffer, "/tmp");
  *size = strlen(buffer);
  return 0;
}
