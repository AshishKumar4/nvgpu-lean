# NV.Audit (lake exe ptx-audit) on tests/audit: each case's verdict, a pass or the refusal named, on the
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
exit $fail
