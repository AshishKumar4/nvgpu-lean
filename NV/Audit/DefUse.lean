import NV.PTX.Sem

/-!
# Which registers an instruction reads and writes

The audit (`NV.Audit`) runs a kernel on NV's own PTX interpreter and follows, beside it, which registers
hold values that tensor data decides (`NV.Audit.Taint`). For that it needs each instruction's
destinations and sources, read off its resolved operands (`PInstr.args`):

* an instruction writes its first operand unless its opcode is one that names no register result first
  (`writesFirst`): stores, reductions, barriers, branches, fences, asynchronous copies, `tcgen05`'s
  operations other than its loads, and the like;
* `setp`'s and `shfl`'s pair `p|q` (`Arg.pair`) is two destinations; a vector destination is each of
  its registers;
* every register any other operand names is a source, address bases included, and the guard's
  predicate.

A source left out would let tensor data hide; a destination left out would keep a register tainted
after it was overwritten with a known value. Both lists err the safe way: an operand of an unknown
role counts as a source, and a destination that may not be written (a guarded instruction whose guard
is false) is handled by the caller (`Taint.step`), which keeps the old taint then.
-/

namespace NV.Audit

open NV.PTX NV.PTX.Sem

/-- Whether an instruction of opcode `op` writes its first operand. -/
def writesFirst : Op → Bool
  | .st | .stAsync | .stBulk | .multimemSt | .multimemRed | .multimemStAsync | .multimemRedAsync
  | .multimemCpAsyncBulk | .multimemCpReduceAsyncBulk | .prefetch | .prefetchu | .applypriority
  | .applypriorityAsyncBulk | .applypriorityAsyncBulkTensor | .discard
  | .cpAsync | .cpAsyncCommitGroup | .cpAsyncWaitGroup | .cpAsyncWaitAll | .cpAsyncMbarrierArrive
  | .cpAsyncBulk | .cpReduceAsyncBulk | .cpAsyncBulkPrefetch | .cpAsyncBulkTensor | .cpReduceAsyncBulkTensor
  | .cpAsyncBulkPrefetchTensor | .cpAsyncBulkCommitGroup | .cpAsyncBulkWaitGroup | .tensormapReplace
  | .fabricTryPut | .fabricTryRed | .fabricSubmit | .sust | .sured
  | .bra | .brxIdx | .call | .ret | .exit
  | .barSync | .barArrive | .barrierSync | .barrierArrive | .barWarpSync | .barrierClusterArrive
  | .barrierClusterWait | .membar | .fence | .red | .redAsync | .griddepcontrol
  | .mbarrierInit | .mbarrierInval | .mbarrierExpectTx | .mbarrierCompleteTx | .mbarrierArriveDrop
  | .tensormapCpFenceproxy | .clusterlaunchcontrolTryCancel | .wmmaStore | .stmatrix
  | .wgmmaFence | .wgmmaCommitGroup | .wgmmaWaitGroup
  | .tcgen05Alloc | .tcgen05Dealloc | .tcgen05RelinquishAllocPermit | .tcgen05St | .tcgen05WaitLd
  | .tcgen05WaitSt | .tcgen05Cp | .tcgen05Shift | .tcgen05Mma | .tcgen05FenceBeforeThreadSync
  | .tcgen05FenceAfterThreadSync | .tcgen05Commit | .stackrestore | .brkpt | .nanosleep | .pmevent | .trap
  | .setmaxnreg => false
  | _ => true

/-- The registers operand `a` names, in order. -/
partial def _root_.NV.PTX.Sem.Arg.regs : Arg → Array RegRef
  | .reg r => #[r]
  | .addr (.reg r) _ => #[r]
  | .vec xs => xs.foldl (fun acc x => acc ++ x.regs) #[]
  | .pair a b => a.regs ++ b.regs
  | .not a | .neg a => a.regs
  | _ => #[]

/-- The registers a destination operand writes: its register, each of a vector's or a pair's; an
address writes none (it is a source: its base is read). -/
partial def _root_.NV.PTX.Sem.Arg.dsts : Arg → Array RegRef
  | .reg r => #[r]
  | .vec xs => xs.foldl (fun acc x => acc ++ x.dsts) #[]
  | .pair a b => a.dsts ++ b.dsts
  | _ => #[]

/-- The registers instruction `pi` writes. -/
def _root_.NV.PTX.Sem.PInstr.dsts (pi : PInstr) : Array RegRef :=
  if writesFirst pi.i.op then (pi.args[0]?.map Arg.dsts).getD #[] else #[]

/-- The registers instruction `pi` reads: every operand's but the destination's, and the guard. -/
def _root_.NV.PTX.Sem.PInstr.srcs (pi : PInstr) : Array RegRef :=
  let start := if writesFirst pi.i.op then 1 else 0
  let fromArgs := (pi.args.extract start pi.args.size).foldl (fun acc a => acc ++ a.regs) #[]
  -- An address destination's base is read (`ld`'s first operand is a register, `st`'s an address).
  let destAddr := if writesFirst pi.i.op then #[] else (pi.args[0]?.map Arg.regs).getD #[]
  let guard := match pi.guard with | some (_, r) => #[r] | none => #[]
  (if start == 0 then fromArgs else destAddr ++ fromArgs) ++ guard

end NV.Audit
