# The SASS semantics on `sm_103a` (B300): the control words of its fixtures pair up (scoreboards), every fixture
# instruction has semantics and stays within its footprint, and the semantics and differential tests pass on
# kernels compiled for it: each test's PTX run by the PTX model and its sm_103a SASS by the SASS model, held to
# the same results, which catches a SASS form sm_103a alone emits read as another (MUFU.EX2.F16x2, sm_100a's
# two MUFU.EX2.F16).
export NV_ARCH=sm_103a
lake build sass-ctrl sass-sem sass-diff sass-footprint
lake exe sass-ctrl tests/sass/sm_103a
lake exe sass-sem
lake exe sass-diff
lake exe sass-footprint
