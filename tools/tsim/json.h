// The little JSON tsim reads: the configuration Lean writes (`NV.Core.Tsim.config`, `params`, the launch).
// Objects, arrays, strings without escapes beyond \" and \\, unsigned integers, true, false, null.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tsim {

struct Json {
  enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
  bool b = false;
  uint64_t n = 0;
  std::string s;
  std::vector<Json> a;
  std::map<std::string, Json> o;

  const Json& operator[](const std::string& k) const {
    auto it = o.find(k);
    if (it == o.end()) throw std::runtime_error("json: no field " + k);
    return it->second;
  }
  const Json& operator[](size_t i) const { return a.at(i); }
  uint64_t num() const { return type == Bool ? (uint64_t)b : n; }
  // A field a newer recording has and an older one may lack: its number, else `dflt`.
  uint64_t numOr(const std::string& k, uint64_t dflt) const {
    auto it = o.find(k);
    return it == o.end() ? dflt : it->second.num();
  }
  bool has(const std::string& k) const { return o.count(k) > 0; }
  bool flag() const { return type == Bool ? b : n != 0; }

  static Json parse(const std::string& text) {
    size_t i = 0;
    Json j = value(text, i);
    return j;
  }

 private:
  static void ws(const std::string& t, size_t& i) {
    while (i < t.size() && (t[i] == ' ' || t[i] == '\n' || t[i] == '\t' || t[i] == '\r')) ++i;
  }
  static std::string string(const std::string& t, size_t& i) {
    std::string out;
    ++i;  // opening quote
    while (i < t.size() && t[i] != '"') {
      if (t[i] == '\\' && i + 1 < t.size()) ++i;
      out += t[i++];
    }
    ++i;
    return out;
  }
  static Json value(const std::string& t, size_t& i) {
    ws(t, i);
    Json j;
    if (i >= t.size()) throw std::runtime_error("json: unexpected end");
    char c = t[i];
    if (c == '{') {
      j.type = Obj;
      ++i;
      ws(t, i);
      if (t[i] == '}') { ++i; return j; }
      for (;;) {
        ws(t, i);
        std::string k = string(t, i);
        ws(t, i);
        ++i;  // ':'
        j.o[k] = value(t, i);
        ws(t, i);
        if (t[i++] == '}') break;
      }
    } else if (c == '[') {
      j.type = Arr;
      ++i;
      ws(t, i);
      if (t[i] == ']') { ++i; return j; }
      for (;;) {
        j.a.push_back(value(t, i));
        ws(t, i);
        if (t[i++] == ']') break;
      }
    } else if (c == '"') {
      j.type = Str;
      j.s = string(t, i);
    } else if (c == 't') {
      j.type = Bool; j.b = true; i += 4;
    } else if (c == 'f') {
      j.type = Bool; j.b = false; i += 5;
    } else if (c == 'n') {
      i += 4;
    } else {
      j.type = Num;
      while (i < t.size() && t[i] >= '0' && t[i] <= '9') j.n = j.n * 10 + (uint64_t)(t[i++] - '0');
    }
    return j;
  }
};

}  // namespace tsim
