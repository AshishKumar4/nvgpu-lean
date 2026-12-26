# The SASS fixtures (tests/sass/gen.sh) made afresh with the pinned CUDA tools, kept as the artifact sass-fixtures.tgz:
# the whole set of listings a new kernel source here or in ../sem, ../diff or ../large needs committed beside it (the
# fixtures replaced by these, not added to). A target failing to assemble a source its SKIPPED does not declare fails
# the row, and no artifact is made.
out=$(mktemp -d)
sh tests/sass/gen.sh --out "$out/tests/sass"
tar czf "${ARMADA_ARTIFACTS:-/tmp}/sass-fixtures.tgz" -C "$out" tests/sass
