import NV.Bounds.Chain
import NV.Bounds.Machine
import NV.SASS.Query
import NV.SASS.Opcodes

/-!
# The dependence chain of a SASS path

The stream one warp issues along a straight path through a kernel, as a `Stream` whose
dependences are true ones, so that `Stream.critical` bounds every run in which a warp takes the
path:

* program order: a warp issues in order, at most one instruction per cycle;
* register flow: an instruction that reads a register waits for the latest earlier writer of it
  on the path, by the writer's latency. Only writers whose first operand is certainly a
  destination are tracked (`writesFirst`; compares write their first two), and a guarded writer
  is not (it may not write); a dependence left out only weakens the bound.

Latencies are the opcode table's; a load's is the caller's, with the assumption it rests on (on a
fresh machine a load of data no earlier access touched misses every cache, so it takes at least
the idle DRAM latency; an L1 hit latency is the least any load takes).

The path is the code from the first instruction to the first unguarded `EXIT`; it stops early at an
unguarded branch, so it is a prefix of what every warp that reaches that `EXIT` issues.

Each instruction also holds its pipe for the pipe's interval and its sub-partition's issue slot
for a cycle, as the engine's ports do. `Stream.copies g w` is `w` warps on one sub-partition:
with `w` the warps of the launch over the sub-partitions, rounded up, some sub-partition runs at
least that many, so `Stream.bound_le` bounds the run by the busiest pipe's work too.
-/

namespace NV.Bounds

open NV NV.SASS NV.Core

/-- Opcodes whose first operand is the register they write. -/
def writesFirst : List String :=
  ["FFMA", "FADD", "FMUL", "FMNMX", "IMAD", "IADD3", "VIADD", "LOP3", "SHF", "LEA", "MOV", "PRMT",
   "SEL", "FSEL", "S2R", "S2UR", "CS2R", "LDC", "ULDC", "LDG", "LDS", "LDSM", "UMOV", "UIADD3",
   "UIMAD", "ULOP3", "USHF", "ULEA", "MUFU", "F2F", "F2I", "I2F", "HFMA2", "HMUL2", "HADD2",
   "DFMA", "DADD", "DMUL", "I2I", "F2FP", "IABS", "POPC", "FLO", "BREV"]

/-- Compares that write two predicates. -/
def writesTwo : List String := ["ISETP", "FSETP", "DSETP", "UISETP", "PLOP3", "HSETP2"]

def instrDefs (i : Instr) : Nat :=
  if writesTwo.contains i.opcode then 2 else if writesFirst.contains i.opcode then 1 else 0

/-- The registers it writes that the chain tracks: none if it is guarded. -/
def tracked (i : Instr) : List Reg :=
  if i.guard.isSome then [] else
    (i.operands.toList.take (instrDefs i)).filterMap fun | .reg r _ => if r.isSink then none else some r | _ => none

/-- Control instructions that never move a warp's program counter past the next instruction: they
wait, set or move convergence state, signal, or move a value to or from the return-address register
(`RPCMOV`), and the warp goes on in order. -/
def inOrderControl : List String :=
  ["NANOSLEEP", "YIELD", "BSSY", "BSYNC", "BMOV", "WARPSYNC", "ELECT", "ACQBULK", "PREEXIT",
   "CGAERRBAR", "ENDCOLLECTIVE", "RPCMOV"]

/-- Whether `i` may move a warp's program counter anywhere but the next instruction: every
instruction NVIDIA's catalogue classes as control (`OpInfo`'s `.control`: branches, indirect and
uniform-register jumps, calls, returns, exits, kills, traps, convergence breaks, PC moves) except
those listed in `inOrderControl`, and any opcode the catalogue does not know. -/
def mayLeave (i : Instr) : Bool :=
  match NV.SASS.OpInfo.find? i.opcode with
  | some info => info.cls == NV.SASS.OpClass.control && !inOrderControl.contains i.opcode
  | none => true

/-- The path every warp runs: from the first instruction to the first that may leave the straight
line (`mayLeave`), an unguarded `EXIT` included. A branch or exit, guarded or not, may skip what
follows for some warp, so the path stops before it. -/
def path (k : Kernel) : List Instr :=
  let rec go : List Instr → List Instr
    | [] => []
    | i :: rest =>
      if i.opcode == "EXIT" && i.guard.isNone then [i]
      else if mayLeave i then []
      else i :: go rest
  go k.code.toList

/-- The fall-through path: from the first instruction to the first unguarded `EXIT`, past guarded
branches and exits as if none were taken, stopping before an unguarded branch. Not every warp runs
it: a stream over it estimates, it does not bound. -/
def fallThroughPath (k : Kernel) : List Instr :=
  let rec go : List Instr → List Instr
    | [] => []
    | i :: rest =>
      if i.opcode == "EXIT" && i.guard.isNone then [i]
      else if (i.opcode == "BRA" || i.opcode == "JMP") && i.guard.isNone then []
      else i :: go rest
  go k.code.toList

/-- Resource identifiers in a path's stream: the sub-partition's pipes by `Pipe.index`, and its
issue slot. -/
def issueSlot : Nat := Pipe.count

def subPartitionResources : List Nat := List.range (Pipe.count + 1)

/-- The stream of `instrs` in order, with `loadLatency` cycles for global loads. Each instruction
holds its pipe for the pipe's interval and the issue slot for a cycle.

A register's reader issues after its writer by the writer's latency less the reader's `lateRead`
(the engine lets an instruction that reads its sources `lateRead` after issue go once the result
lands by then), at least a cycle. The edges whose gap the engine times otherwise are left out,
the in-order edge standing for them: a guard's predicate (`guardLatency`), and a result of an
asynchronous MMA (an MMA reading another's accumulators issues with no wait at all). -/
def streamOf (p : Params) (instrs : List Instr) (loadLatency : Nat) : Stream := Id.run do
  let lat (i : Instr) : Nat :=
    if i.opcode == "LDG" then loadLatency
    else if i.opcode == "LDS" || i.opcode == "LDSM" then p.mem.smemLatency.value
    else ((p.timing i).map (·.latency)).getD 1
  let async (i : Instr) : Bool :=
    ((p.timing i).map fun tm => tm.pipe == .gmma || tm.pipe == .tensor).getD false
  let mut last : List (Reg × Nat × Nat) := []
  let mut out : Array Node := #[]
  for i in instrs do
    let j := out.size
    let order := if j = 0 then [] else [(j - 1, 1)]
    let late := ((p.timing i).map (·.lateRead)).getD 0
    let guard := i.guard.map (·.1)
    let flow := ((i.reads (instrDefs i)).filter (!·.isSink)).filterMap fun r =>
      if guard == some r then none
      else (last.find? (·.1 == r)).map fun (_, w, l) => (w, max 1 (l - late))
    let uses := match p.timing i with
      | some tm => [(tm.pipe.index, tm.interval), (issueSlot, 1)]
      | none => [(issueSlot, 1)]
    out := out.push { preds := order ++ flow, done := 1, uses }
    for r in tracked i do
      last := if async i then last.filter (·.1 != r) else (r, j, lat i) :: last.filter (·.1 != r)
  return out

/-- `w` copies of a stream, independent of each other: the warps one sub-partition runs, each
along the path. -/
def Stream.copies (g : Stream) (w : Nat) : Stream := Id.run do
  let mut out : Array Node := #[]
  for c in [0:w] do
    let off := c * g.size
    for nd in g do
      out := out.push { nd with preds := nd.preds.map fun q => (q.1 + off, q.2) }
  return out

/-- The stream of the path every warp runs (`path`). -/
def pathStream (p : Params) (k : Kernel) (loadLatency : Nat) : Stream :=
  streamOf p (path k) loadLatency

/-- The stream of the fall-through path (`fallThroughPath`): an estimate. -/
def fallThroughStream (p : Params) (k : Kernel) (loadLatency : Nat) : Stream :=
  streamOf p (fallThroughPath k) loadLatency

/-- The timing facts of the opcodes on the path. -/
def pathFacts (p : Params) (k : Kernel) : List FactRef := Id.run do
  let mut seen : List String := []
  let mut out : List FactRef := []
  for i in path k do
    if seen.contains i.opcode then continue
    seen := i.opcode :: seen
    if let some r := p.ops.find? (·.matches i) then
      let fact (v : Nat) : Fact Nat :=
        { value := v, kind := r.timing.kind, source := r.timing.source,
          measuredOn := r.timing.measuredOn, note := r.timing.note }
      out := out ++ [FactRef.of s!"ops.{i.opcode}.latency" (fact r.timing.value.latency),
        FactRef.of s!"ops.{i.opcode}.interval" (fact r.timing.value.interval)]
  return out

end NV.Bounds
