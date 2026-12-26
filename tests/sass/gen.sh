#!/bin/sh
# Regenerate the reader's fixtures with the pinned CUDA tools (tools/cuda/install.sh): for each
# PTX or CUDA source here, the cubin's `cuobjdump -sass` (NAME.sass), `nvdisasm -hex -c`
# (NAME.nvdisasm) and `cuobjdump -elf` (NAME.elf) listings. `--check` regenerates into a temporary
# directory and fails if any fixture differs.
#
# For the other targets (`sm_80/`, `sm_120a/`, `sm_100a/`, `sm_103a/`), the `cuobjdump -sass` and `-elf` listings of every
# kernel source the tests use (here, ../sem, ../diff, and ../large: larger kernels that set a fact), with each PTX file's `.target` set to that
# target. A target's SKIPPED declares the sources it cannot assemble (instructions it lacks): any other source failing
# there, or a declared one assembling, fails the script, with nothing written.
#
# Every listing is made afresh in a directory of its own; then, by the argument:
#   (none)      the fixtures here are replaced by them (listings no source makes any more are removed);
#   --check     they are compared with the fixtures here, a differing, missing or extra listing failing;
#   --out DIR   they are copied to DIR, the fixtures here untouched.
set -eu
cd "$(dirname "$0")"
mode=${1:-write}
srcs="*.ptx *.cu ../sem/*.ptx ../diff/*.ptx ../large/*.ptx"
out=$(mktemp -d)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp" "$out"' EXIT
for arch in sm_80 sm_120a sm_100a sm_103a; do
  mkdir -p "$out/$arch"
  : > "$out/$arch/SKIPPED"
  for src in $srcs; do
    base=$(basename "$src")
    name=${base%.*}
    case "$src" in
      ../diff/*) name="diff-$name" ;;
      ../sem/*) name="sem-$name" ;;
      ../large/*) name="large-$name" ;;
    esac
    rm -f "$tmp/k.cubin"
    case "$src" in
      # A source may name ptxas flags in a `// ptxas-flags:` line (`-c`: a relocatable module).
      # sm_103a takes PTX ISA 8.8 on, and the sm_100a sources as its own.
      *.ptx) sed -E "s/^\.target sm_90a?\b/.target $arch/" "$src" |
               if [ $arch = sm_103a ]; then sed -E 's/^\.version 8\.[0-7]$/.version 8.8/; s/^\.target sm_100a\b/.target sm_103a/'
               else cat; fi > "$tmp/k.ptx"
             ptxas -arch=$arch -m64 $(sed -n 's|^// ptxas-flags: ||p' "$src" | head -1) "$tmp/k.ptx" -o "$tmp/k.cubin" \
               > "$tmp/$arch-$name.err" 2>&1 || true ;;
      *.cu) nvcc -arch=$arch -cubin -o "$tmp/k.cubin" "$src" \
              > "$tmp/$arch-$name.err" 2>&1 || true ;;
    esac
    if [ ! -s "$tmp/k.cubin" ]; then echo "$name" >> "$out/$arch/SKIPPED"; continue; fi
    cuobjdump -sass "$tmp/k.cubin" > "$out/$arch/$name.sass"
    cuobjdump -elf "$tmp/k.cubin" > "$out/$arch/$name.elf"
  done
done
for src in *.ptx *.cu; do
  name=${src%.*}
  case "$src" in
    *.ptx) ptxas -arch=sm_90a -m64 $(sed -n 's|^// ptxas-flags: ||p' "$src" | head -1) "$src" -o "$tmp/$name.cubin" ;;
    *.cu) nvcc -arch=sm_90a -cubin -o "$tmp/$name.cubin" "$src" ;;
  esac
  cuobjdump -sass "$tmp/$name.cubin" > "$out/$name.sass"
  nvdisasm -hex -c "$tmp/$name.cubin" > "$out/$name.nvdisasm"
  cuobjdump -elf "$tmp/$name.cubin" > "$out/$name.elf"
done
# Declared support: a target fails only the sources its SKIPPED names.
status=0
for arch in sm_80 sm_120a sm_100a sm_103a; do
  while read -r name; do
    grep -qx "$name" "$arch/SKIPPED" || { echo "$arch: $name does not assemble, and $arch/SKIPPED does not declare it:" >&2
                                          head -3 "$tmp/$arch-$name.err" >&2; status=1; }
  done < "$out/$arch/SKIPPED"
  while read -r name; do
    grep -qx "$name" "$out/$arch/SKIPPED" || { echo "$arch: $name assembles, but $arch/SKIPPED declares it" >&2; status=1; }
  done < "$arch/SKIPPED"
done
[ $status = 0 ] || exit 1
# The listings here: the main target's beside its sources, every other target's in its directory.
here() { ls *.sass *.nvdisasm *.elf sm_*/*.sass sm_*/*.elf sm_*/SKIPPED 2>/dev/null || true; }
case "$mode" in
  write)
    here | while read -r f; do rm -f "$f"; done
    (cd "$out" && find . -type f) | while read -r f; do mkdir -p "$(dirname "$f")"; cp "$out/$f" "$f"; done ;;
  --check)
    for f in $(cd "$out" && find . -type f | sed 's|^\./||'); do
      cmp -s "$out/$f" "$f" || { echo "fixture differs: $f" >&2; status=1; }
    done
    for f in $(here); do
      [ -f "$out/$f" ] || { echo "fixture no source makes: $f" >&2; status=1; }
    done
    exit $status ;;
  --out)
    mkdir -p "$2"
    cp -R "$out"/. "$2"/ ;;
  *) echo "usage: gen.sh [--check | --out DIR]" >&2; exit 2 ;;
esac
