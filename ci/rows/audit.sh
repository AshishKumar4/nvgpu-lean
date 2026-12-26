# NV.Audit (lake exe ptx-audit) on tests/audit, and the capacity bounds: each case's verdict, a pass or the refusal named, on the
# launch given (kernel, grid, block, cluster, buffers: bytes, ":t" for tensor data).
lake build ptx-audit
fail=0
while read -r file expect args; do
  out=$(.lake/build/bin/ptx-audit "tests/audit/$file.ptx" $args || true)
  echo "$file $args: $out"
  case "$out" in *"$(echo "$expect" | tr _ ' ')"*) ;; *) echo "  expected: $expect"; fail=1 ;; esac
done <<'EOF'
good pass good 1 64 1 256
bad data_race_on_shared bad 1 64 1 256
tb tensor_data_decides_a_branch tb 1 32 1 128:t 128
sel pass sel 1 32 1 128:t 128
mb pass mb 1 64 1 128
mbnw data_race_on_shared mbnw 1 64 1 128
mbearly data_race_on_shared mbearly 1 64 1 128
good data_race_on_global good 2 64 1 256
EOF
# An 8192³ bf16 GEMM on a B300 is bound by its tensor cores; a plan copying a to b, then b to c, reads only a's
# 256 bytes from DRAM (b's come from the first launch).
out=$(.lake/build/bin/ptx-audit --op b300 '{"op":"gemm","m":8192,"n":8192,"k":8192,"in_bytes":2,"out_bytes":2,"dtype":"bf16"}')
printf '%s\n' "$out" | grep -q '"binding":"tensor.fmaPerCycle16"' || { echo "gemm bound: $out"; fail=1; }
python3 - > /tmp/audit-plan.json <<'PY'
import json
ptx = open("tests/audit/copy.ptx").read()
buf = {"address": 0, "bytes": 256, "words": None}
def launch(a, b):
    return {"ptx": ptx, "entry": "copy", "grid": [1, 1, 1], "block": [64, 1, 1], "cluster": [1, 1, 1], "smem_bytes": 0,
            "params": [["src", {"buffer": a, "offset": 0}], ["dst", {"buffer": b, "offset": 0}]]}
print(json.dumps({"buffers": [buf, buf, buf], "launches": [launch(0, 1), launch(1, 2)]}))
PY
out=$(.lake/build/bin/ptx-audit --plan b300 /tmp/audit-plan.json)
printf '%s\n' "$out" | python3 -c 'import json,sys; j=json.load(sys.stdin); sys.exit(0 if j["dram"]["work"] == 256 else 1)' \
  || { echo "plan bound: $out"; fail=1; }
# A dump's pattern buffers laid out as the run touches them: 4 GiB of indices and of reversed 8-byte words, read
# past 4 GiB in (tests/audit/lazy.ptx traps on a wrong word), audited without laying them out whole.
d=$(mktemp -d)
cp tests/audit/lazy.ptx "$d/lazy.ptx"
python3 - > "$d/lazy.jsonl" <<'PY'
import json
bufs = [{"address": 1 << 32, "bytes": 4 * (2**30 + 1), "words": {"count": 2**30 + 1, "pattern": "index"}, "word_bytes": 4},
        {"address": 3 << 32, "bytes": 8 * (2**29 + 1), "words": {"count": 2**29 + 1, "pattern": "reversed"}, "word_bytes": 8}]
launch = {"grid": [1, 1, 1], "block": [1, 1, 1], "cluster": [1, 1, 1], "smem_bytes": 0, "buffers": bufs,
          "params": [["idx", {"buffer": 0, "offset": 0}], ["idx64", {"buffer": 1, "offset": 0}]]}
print(json.dumps({"batch": "lazy"}))
print(json.dumps({"runs": [{"launch": launch}]}))
print(json.dumps({"verdict": "pass"}))
PY
out=$(timeout 600 .lake/build/bin/ptx-audit "$d")
echo "$out"
printf '%s\n' "$out" | grep -q '"nv":{"ok":true' || { echo "pattern buffers: $out"; fail=1; }
exit $fail
