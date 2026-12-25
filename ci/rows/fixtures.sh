# The SASS fixtures (tests/sass/gen.sh) regenerated with the pinned CUDA tools, kept as the artifact
# sass-fixtures.tgz: what a new kernel source here or in ../sem, ../diff or ../large needs committed beside it.
sh tests/sass/gen.sh
tar czf "${ARMADA_ARTIFACTS:-/tmp}/sass-fixtures.tgz" tests/sass
git status --short tests/sass
