#!/usr/bin/env python3
"""Lift one SASS kernel to CUDA C for the accelerated mode.

Input: the kernel as the simulator parses it (`lake exe sass-dump LISTING ELF KERNEL`, JSON
lines), so the lifter reads every instruction exactly as the simulator does. Output: a CUDA C
kernel `lifted` that runs it thread by thread on any CUDA GPU (sm_80 on), with the semantics of
the simulator's definitions (NV/SASS/Sem.lean, Exec.lean, Fast.lean, Async.lean) transcribed
per form; what an older GPU has no instruction for runs in `rt.cuh`.

Machine state per thread: registers `r[0..255]` (RZ reads as 0), predicates `p[0..6]` (PT reads
as true), and its own copy of the uniform registers and predicates (written by every executing
lane with the same value). Per warp, in the host GPU's shared memory: the convergence barrier
registers and the warp's live lanes. A real warp runs the lifted warp, so divergence is the host
GPU's; `BSSY` records the executing lanes and `BSYNC`/`WARPSYNC` are `__syncwarp` on them, or, in a
kernel with `BREAK` or a collective `WARPSYNC`, `BSYNC` waits on the lanes' arrivals in shared memory
(`SHARED_BARS`).
Instructions the simulator runs once per warp (`UTMALDG`, `UTMASTG`, `SYNCS.EXCH`) run on the
lowest executing lane. Warpgroup MMAs and TMA copies complete when issued (their waits are then
no-ops); the simulator's results do not depend on when they complete. Their work is spread over
the issuing warp and the helper CTAs on the GPU's idle SMs (rt.cuh's work pool), and the issuer
waits for it. The lifted CTAs are the grid's first; a CTA's coordinates are `ctaX`, `ctaY`, `ctaZ`.

Usage: lift.py [--threads N] [--chunk N] KERNEL.jsonl > lifted.cu   (threads: the launch's threads per CTA,
       384 if not given; chunk: the instructions a chunk function holds, CHUNK if not given, past twice that
       many lifted in chunks (`chunks`);
       nvcc -cubin compiles lifted.cu, which main.cu's lift-run loads)
       lift.py --tables mufu_tables.cuh   (the special-function unit's tables, beside rt.cuh)

A form the lifter does not know is an error naming it: the lifted kernel never guesses.
"""
import json
import re
import sys
from pathlib import Path


class Lift(Exception):
    pass


# ---------------------------------------------------------------------------------------------
# Operands

def is_pred(o):
    return o["k"] == "reg" and o["r"]["f"] in ("p", "up")


def rname(r):
    f, i = r["f"], r["i"]
    if f == "r":
        return "0u" if i == 255 else f"r[{i}]"
    if f == "ur":
        return "0u" if i == 255 else f"UR({i})"
    raise Lift(f"register file {f}")


def rhi(r):
    """The pair's high word."""
    f, i = r["f"], r["i"]
    if f == "r":
        return "0u" if i == 255 else f"r[{i + 1}]"
    if f == "ur":
        return "0u" if i == 255 else f"UR({i + 1})"
    raise Lift(f"register file {f}")


SPECIAL = {
    "SR_TID.X": "tidx", "SR_TID.Y": "tidy", "SR_TID.Z": "tidz",
    "SR_CTAID.X": "ctaX", "SR_CTAID.Y": "ctaY", "SR_CTAID.Z": "ctaZ", "SR_LANEID": "lane",
    "SR_CgaCtaId": "ctx.clusterRank", "SR_SWINHI": "SWINHI", "SRZ": "0u",
    "SR_LTMASK": "((1u << lane) - 1u)", "SR_EQMASK": "(1u << lane)",
    "SR_LEMASK": "(uint32_t)((2ull << lane) - 1ull)", "SR_GEMASK": "(~((1u << lane) - 1u))",
    "SR_GTMASK": "(uint32_t)~((2ull << lane) - 1ull)",
    # The index of the per-cluster-size tables in constant bank 0 (`Exec`'s: 0, the launch's values at
    # their first entries, which the lifted kernel reads from the same bank image).
    "SR_CgaSize": "0u",
    # ptxas -O0's stack check's limit (`Exec`'s: 0, no stack pointer below it).
    "SR_LMEMHIOFF": "0u",
}


def val(o):
    """`Exec.src`: a 32-bit source."""
    k = o["k"]
    if k == "reg":
        if o["r"]["f"] in ("p", "up", "b"):
            raise Lift("predicate as a value")
        x = rname(o["r"])
        if o["not"]:
            return f"(~{x})"
        if o["neg"]:
            return f"(0u - {x})"
        return x
    if k == "imm":
        return f"{o['v'] & 0xffffffff:#x}u"
    if k == "c":
        return cword(o, 0)
    if k == "name":
        s = o["s"]
        if s not in SPECIAL:
            raise Lift(f"special register {s}")
        return SPECIAL[s]
    if k == "neg":
        return f"(0u - {val(o['o'])})"
    if k == "not":
        return f"(~{val(o['o'])})"
    raise Lift(f"operand {k}")


# The kernel's constant banks other than 0 (`Kernel.banks`, the export's header), by bank, and where
# each sits in the launch's `const0.bin` past bank 0 (`bank_layout`).
BANKS = {}
BANK_AT = {}


def bank_layout(meta):
    """`NV.Launch.bankLayout`: the banks in bank order from past the parameters (256-aligned), each
    slot its words rounded up to 16 bytes. The lifted kernel reads them there at run time (`C32`), so
    its source holds none of their values: a module's relocated addresses (bank 4) differ from process
    to process, and the compile is kept by the source (`accelCubin`)."""
    off = (max(0x400, meta["paramBase"] + meta["paramBytes"] + 16) + 255) // 256 * 256
    for b in sorted(BANKS):
        BANK_AT[b] = off
        off += (4 * max(len(BANKS[b]), 1) + 15) // 16 * 16


def cword(o, add):
    """A constant bank's word at the operand's offset plus `add`: bank 0 is the launch's (`C32`),
    another the kernel's own (`Sem.resolveBanks`: a misaligned or past-the-end word reads 0)."""
    b = o["bank"]
    if b == 0:
        if o["base"] is None:
            return f"C32({o['off'] + add:#x})"
        return f"C32({rname(o['base'])} + {o['off'] + add:#x}u)"
    if b not in BANKS:
        raise Lift(f"constant bank {b}, not the kernel's")
    n = len(BANKS[b])
    if o["base"] is None:
        a = o["off"] + add
        return f"C32({BANK_AT[b] + a:#x})" if a % 4 == 0 and 0 <= a < 4 * n else "0u"
    return f"CBANK({BANK_AT[b]:#x}u, {n}u, {rname(o['base'])} + {o['off'] + add:#x}u)"


def valN(o):
    """`Exec.srcN`: a source as a natural number below 2^33 (`-R` is 2^32 - R)."""
    k = o["k"]
    if k == "reg":
        if o["neg"] and not o["not"]:
            return f"(0x100000000ull - (uint64_t){rname(o['r'])})"
        return f"(uint64_t){val(o)}"
    if k == "neg":
        return f"(0x100000000ull - (uint64_t){val(o['o'])})"
    if k == "not":
        return f"(uint64_t)(~{val(o['o'])})"
    return f"(uint64_t){val(o)}"


def hi(o):
    """`Exec.srcHi`."""
    k = o["k"]
    if k == "reg":
        return rhi(o["r"])
    if k == "c":
        return cword(o, 4)
    if k == "imm":
        return f"{(o['v'] >> 32) & 0xffffffff:#x}u"
    raise Lift(f"high word of {k}")


def val64(o):
    """`Exec.src64`."""
    k = o["k"]
    if k == "reg":
        x = f"U64({rname(o['r'])}, {rhi(o['r'])})"
        if o["not"]:
            return f"(~{x})"
        if o["neg"]:
            return f"(0ull - {x})"
        return x
    if k == "imm":
        return f"(uint64_t)(int64_t)(int32_t){o['v'] & 0xffffffff:#x}u"
    return f"U64({val(o)}, {hi(o)})"


def val64w(o):
    """`Rule.Src.wide`: `Exec.src64`, but an immediate whole, as written."""
    return f"{o['v'] & 0xffffffffffffffff:#x}ull" if o["k"] == "imm" else val64(o)


def pred(o):
    """`Exec.pred`."""
    if o["k"] != "reg":
        raise Lift(f"predicate operand {o['k']}")
    f, i = o["r"]["f"], o["r"]["i"]
    if f == "p":
        x = "true" if i == 7 else f"p[{i}]"
    elif f == "up":
        x = "true" if i == 7 else f"UP({i})"
    elif "SIGN" in o["sfx"]:
        x = f"(({rname(o['r'])} >> 31) == 1u)"
    else:
        raise Lift("register as a predicate")
    return f"(!{x})" if o["not"] else x


def wr(o, e):
    """A 32-bit write."""
    if o["k"] != "reg":
        raise Lift("destination")
    f, i = o["r"]["f"], o["r"]["i"]
    if i == 255 and f in ("r", "ur"):
        return f"(void)({e});"
    if f == "r":
        return f"r[{i}] = {e};"
    if f == "ur":
        return f"URW({i}, {e});"
    raise Lift(f"destination file {f}")


def wr64(o, e):
    if o["k"] != "reg":
        raise Lift("destination")
    f, i = o["r"]["f"], o["r"]["i"]
    if i == 255:
        return f"(void)({e});"
    t = "_w"
    if f == "r":
        return f"{{ uint64_t {t} = {e}; r[{i}] = (uint32_t){t}; r[{i + 1}] = (uint32_t)({t} >> 32); }}"
    if f == "ur":
        return f"{{ uint64_t {t} = {e}; URW({i}, (uint32_t){t}); URW({i + 1}, (uint32_t)({t} >> 32)); }}"
    raise Lift(f"destination file {f}")


def wrP(o, e):
    if o["k"] != "reg":
        raise Lift("predicate destination")
    f, i = o["r"]["f"], o["r"]["i"]
    if i == 7:
        return f"(void)({e});"
    if f == "p":
        return f"p[{i}] = {e};"
    if f == "up":
        return f"UPW({i}, {e});"
    raise Lift("predicate destination file")


def nP(ops, start):
    n = 0
    for o in ops[start:]:
        if is_pred(o):
            n += 1
        else:
            break
    return n


def addr(o):
    """`Exec.addr`: a memory operand's 64-bit address."""
    if o["k"] == "scaled":
        m = o["m"]
        u = f" + (uint64_t){rname(m['ureg'])}" if m["ureg"] else ""
        return f"((uint64_t){rname(m['base'])} * {o['scale']}ull{u} + {m['off'] & 0xffffffffffffffff:#x}ull)"
    if o["k"] != "mem":
        raise Lift(f"address operand {o['k']}")
    b = "0ull"
    if o["base"]:
        r = o["base"]
        if r["i"] == 255:
            b = "0ull"
        elif o["wide"]:
            b = f"U64({rname(r)}, {rhi(r)})"
        else:
            b = f"(uint64_t){rname(r)}"
    # With a 64-bit base the uniform offset is the pair `URi:URi+1` (`Exec.addr`); else `URi`.
    u = ""
    if o["ureg"]:
        u = f" + U64({rname(o['ureg'])}, {rhi(o['ureg'])})" if o["wide"] else f" + (uint64_t){rname(o['ureg'])}"
    return f"({b}{u} + {o['off'] & 0xffffffffffffffff:#x}ull)"


# ---------------------------------------------------------------------------------------------
# Forms

H = {}

# The parts of a register that an operand can select (`Exec.part?`): a byte or a half, by how many bits it has and how
# far up they are, or a half repeated in both places of a packed pair, which only `hpair` reads.
PARTS = {"B0": (8, 0), "B1": (8, 8), "B2": (8, 16), "B3": (8, 24), "H0": (16, 0), "H1": (16, 16),
         "H0_H0": None, "H1_H1": None}


def whole(o):
    """`Exec.whole`: an operand that selects a part of its register is of a kind that only `low` and `hpair` read, so a
    form with no meaning for it is refused instead of computing with the whole register."""
    return {"k": "part", "of": o} if any(x in PARTS for x in o.get("sfx") or []) else o


def low(o, width):
    """`Exec.srcLow`: a source of `width` bits, in the low bits: the byte or half that the operand selects, or the low
    one where it selects none. What is above it is not cleared."""
    if o["k"] != "part":
        return val(o)
    o = o["of"]
    part = next(PARTS[x] for x in o["sfx"] if x in PARTS)
    if part is None or part[0] != width or o["neg"] or o["abs"] or o["not"]:
        raise Lift(f"{o['sfx']} as {width} bits")
    return f"({val(o)} >> {part[1]})"


def form(*names):
    def deco(f):
        for n in names:
            H[n] = f
        return f
    return deco


def opname(op):
    return op[1:] if op.startswith("U") and op[1:] in VECTOR_OF_UNIFORM else op


VECTOR_OF_UNIFORM = {"IADD3", "IMAD", "ISETP", "LOP3", "MOV", "SEL", "SHF", "LEA", "PRMT", "LDC"}


@form("NOP", "MEMBAR_CTA_ONLY", "ERRBAR", "CGAERRBAR")
def f_nop(i):
    return ""


@form("EXIT")
def f_exit(i):
    # The warp's last lane out takes the warp out of its cluster barrier's and the work pool's
    # live warps. A predicate operand (`EXIT P1`) exits only the lanes it holds for.
    ops = i["ops"]
    return split(i, [pred(ops[0])] if ops else [], "LIFT_EXIT")


@form("UCGABAR_ARV")
def f_cgaarv(i):
    return "cgaPhase = clusterArrive(ctx, LIVE); cgaArrived = true;"


@form("UCGABAR_WAIT")
def f_cgawait(i):
    # The warp leaves together, as it arrived (`UCGABAR_ARV`).
    waits_for("LIVE")
    return "{ clusterWait(ctx, cgaPhase); __syncwarp(LIVE); act = LIVE; }"


@form("UBLKCP")
def f_ublkcp(i):
    # `NV.SASS.Async.ublkcp`; the size register counts 16-byte units. The warp's lowest executing
    # lane copies, as the simulator runs the instruction once per warp.
    ops, mods = i["ops"], i["mods"]
    a, _ = ur_mem(ops[0])
    b, _ = ur_mem(ops[1])
    c = ops[2]["r"]["i"]
    size = f"16u * UR({c})"
    if mods == ["S", "S"]:
        call = f"bulkCopy(ctx, sharedAt(ctx, UR({a})), sharedAt(ctx, UR({b})), {size}, UR({a + 1}), lane, warp)"
    elif mods == ["S", "G"]:
        call = f"bulkCopy(ctx, sharedAt(ctx, UR({a})), gptr(ctx, U64(UR({b}), UR({b + 1}))), {size}, UR({a + 1}), lane, warp)"
    elif mods == ["S", "G", "MULTICAST"]:
        # The CTA mask in `URc`'s high half (the size in its low half): the bytes into each named
        # CTA at the same shared offset, and its mbarrier at the same offset the complete-tx.
        call = (f"const uint32_t _n = 16u * (UR({c}) & 0xffffu), _m = UR({c}) >> 16; "
                f"for (uint32_t _k = 0; _k < 16; ++_k) if ((_m >> _k) & 1u) "
                f"bulkCopy(ctx, sharedAt(ctx, (_k << 24) | (UR({a}) & 0xffffffu)), gptr(ctx, U64(UR({b}), UR({b + 1}))), _n, "
                f"(_k << 24) | (UR({a + 1}) & 0xffffffu), lane, warp)")
    elif mods == ["G", "S"]:
        call = f"bulkCopy(ctx, gptr(ctx, U64(UR({a}), UR({a + 1}))), sharedAt(ctx, UR({b})), {size}, NONE, lane, warp)"
    elif mods == ["G", "S", "DST_G_BYTE_MASK"]:
        # The size in `URc`'s low half, the byte mask in its high half: only the bytes of each 16
        # whose bits are set, complete when issued (as `bulkCopy`).
        call = (f"uint8_t* _d = gptr(ctx, U64(UR({a}), UR({a + 1}))); const uint8_t* _s = sharedAt(ctx, UR({b})); "
                f"const uint32_t _n = 16u * (UR({c}) & 0xffffu), _m = UR({c}) >> 16; "
                f"for (uint32_t _i = 0; _i < _n; ++_i) if ((_m >> (_i % 16u)) & 1u) _d[_i] = _s[_i]; __threadfence()")
    else:
        raise Lift(f"UBLKCP {mods}")
    return f"if (lane == __ffs(__EXEC__) - 1) {{ {call}; }}"


@form("UBLKRED")
def f_ublkred(i):
    ops, mods = i["ops"], i["mods"]
    a, _ = ur_mem(ops[0])
    b, _ = ur_mem(ops[1])
    c = ops[2]["r"]["i"]
    opn = next((k for k, m in enumerate(["ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR"]) if m in mods), None)
    if opn is None:
        raise Lift(f"UBLKRED {mods}")
    ty = next((t for m, t in [("S32", "int"), ("U32", "unsigned"), ("U64", "unsigned long long"),
                              ("S64", "long long"), ("F32", "float"), ("F64", "double")] if m in mods), "unsigned")
    if any(m in mods for m in ("F16", "BF16")) or (ty in ("float", "double") and opn != 0):
        raise Lift(f"UBLKRED {mods}")
    size = f"16u * UR({c})"
    if mods[:1] == ["S"]:
        dst = f"sharedAt(ctx, UR({a}))"
        tail = f" mbAtomic(MB(ctx, UR({a + 1})), 2, 0, (int64_t)({size}), false, &FAULT);"
    else:
        dst = f"gptr(ctx, U64(UR({a}), UR({a + 1})))"
        tail = ""
    return (f"if (lane == __ffs(__EXEC__) - 1) {{ bulkRed<{ty}>(ctx, {dst}, UR({b}), {size}, {opn});{tail} }}")


# The warp's SIMT state: each lane's `act` is the set of lanes executing with it, as the simulator's
# warp has them (`NV.SASS.Warp`): set from the live lanes at the start, split by a branch, an exit
# or a return its lanes take apart, and set again where they reconverge (`BSYNC`, `WARPSYNC`).
# Warp collectives (shuffles, votes, the lowest executing lane) name it as their lanes (`EXEC`):
# the host GPU's `__EXEC__` is the lanes it happens to run together, which independent
# thread scheduling may leave short of the lanes the simulator executes.

def split(i, conds, taken):
    """A control transfer its lanes may take apart: those for which the guard and `conds` hold run
    `taken` (which leaves) with the lanes taking it with them; the others go on without them."""
    cs = list(conds)
    g = i["guard"]
    if g:
        cs.insert(0, pred({"k": "reg", "r": g["r"], "not": g["not"], "neg": False, "abs": False, "sfx": []}))
    if not cs:
        return taken
    return (f"{{ const bool _c = {' && '.join(cs)}; const uint32_t _cm = __ballot_sync(act, _c); "
            f"if (_c) {{ act = _cm; {taken} }} act &= ~_cm; }}")


@form("BRA")
def f_bra(i):
    t = i["ops"][-1]
    if t["k"] != "target":
        raise Lift("branch target")
    lab = f"L_{t['pc']:x}"
    if "DIV" in i["mods"]:
        # Taken when lanes of the mask are live but not executing here (the warp is diverged).
        return split(i, [f"(({val(i['ops'][0])} & LIVE & ~act) != 0u)"], f"goto {lab};")
    if "ANY" in i["mods"]:
        # `@P BRA.U.ANY target`: every lane here goes when the guard holds in any of them.
        g = i["guard"]
        if not g:
            return f"goto {lab};"
        o = {"k": "reg", "r": g["r"], "not": g["not"], "neg": False, "abs": False, "sfx": []}
        return f"if (__any_sync(act, {pred(o)})) goto {lab};"
    return split(i, [pred(o) for o in i["ops"] if is_pred(o)], f"goto {lab};")


# Calls: the return address (the call's next instruction) is in a register beforehand;
# `RET.REL.NODEC Ra base` goes to base + Ra, Ra relative to the function. In a relocatable module
# a device function of its own section is called by `CALL.ABS.NOINC target` and returns by
# `RET.ABS Ra offset` to the code address in Ra (its caller's, loaded under relocations): the
# simulator's parse places the callee after the kernel (`Read.withCallees`), so the call is a jump
# in the kernel, and a code address is the kernel's place in the module's code (CODE_OFFSET, the
# export's `codeOffset`) plus the offset in it. The return sites are the instructions after each
# call (RET_SITES, set by `main`).
RET_SITES = set()
CODE_OFFSET = 0
# The module's external functions by address (the export's `externs`), which `CALL.ABS Rn` reaches.
EXTERNS = {}
# An indirect branch's targets (`BRX`), by its pc: the instructions its jump table can name, a word of
# a constant bank (where ptxas puts a switch's table) that lands on one (`brx_sites`).
BRX_SITES = {}


@form("CALL")
def f_call(i):
    t = i["ops"][0]
    if "ABS" in i["mods"] and t["k"] == "reg":
        # `CALL.ABS.NOINC Rn`: a call to one of the module's external functions. The device runtime's
        # `cudaGraphSetConditional(handle, value)` stores R6 to the handle's word at R4:R5 (`Sem`'s
        # `setConditional`; XLA's while loops in a CUDA graph set their condition so); any other
        # (`printf`'s `vprintf`) the lifted kernel does not make: the launch faults when a thread
        # reaches one (the assertion paths that hold them seldom run).
        fault = "{ atomicOr(&FAULT, 128u); LIFT_EXIT }"
        sc = next((a for a, n in EXTERNS.items() if n == "cudaGraphSetConditional"), None)
        if sc is None:
            return split(i, [], fault)
        r = t["r"]["i"]
        return split(i, [], f"if (U64(r[{r}], r[{r + 1}]) == {sc:#x}ull) *(volatile uint32_t*)G(U64(r[4], r[5])) = r[6]; "
                            f"else {fault}")
    if t["k"] != "target" or not ({"REL", "ABS"} & set(i["mods"])):
        raise Lift("CALL form")
    return split(i, [], f"goto L_{t['pc']:x};")


@form("LEPC")
def f_lepc(i):
    # `LEPC Rd[, target]`: a code address (the kernel's place in the module's code plus the
    # target's offset, or its own), which a call takes as its return address (`RET.ABS`'s).
    o = i["ops"]
    t = o[1] if len(o) > 1 else None
    pc = t["pc"] if t and t["k"] == "target" else (t["v"] if t and t["k"] == "imm" else i["pc"])
    return wr64(o[0], f"{CODE_OFFSET + pc:#x}ull")


@form("RET")
def f_ret(i):
    ops = i["ops"]
    if len(ops) != 2 or ops[1]["k"] != "target":
        raise Lift("RET form")
    cases = " ".join(f"case {pc:#x}u: goto L_{pc:x};" for pc in sorted(RET_SITES))
    # `RET.ABS`: Ra holds a code address, the kernel's place in the module's code plus the site's
    # offset (below 2^32: its low word is the offset's).
    to = f"({val(ops[0])} - {CODE_OFFSET:#x}u)" if "ABS" in i["mods"] else val(ops[0])
    # Lanes returning to different sites go apart.
    return split(i, [], f"{{ const uint32_t _t = {ops[1]['pc']:#x}u + {to}; act = __match_any_sync(act, _t); "
                        f"switch (_t) {{ {cases} default: __trap(); }} }}")


@form("BRX", "BRXU")
def f_brx(i):
    # `BRX Ra off`: each lane to the instruction at its next pc + Ra:Ra+1 + off (Sem's "BRX"), lanes
    # going to different instructions apart; a target that is no instruction faults the launch.
    # `BRXU URa off` (Sem's "BRXU"): the same through a uniform pair, every lane to one target.
    o = i["ops"]
    fam = "ur" if i["op"] == "BRXU" else "r"
    if len(o) < 2 or o[0]["k"] != "reg" or o[0]["r"]["f"] != fam or o[1]["k"] != "imm":
        raise Lift(f"{i['op']} form")
    t = f"({i['pc'] + 16:#x}ull + U64({val(o[0])}, {rhi(o[0]['r'])}) + {o[1]['v'] & 0xffffffffffffffff:#x}ull)"
    sites = BRX_SITES.get(i["pc"])
    if not sites:
        raise Lift("BRX with no jump table in the constant banks")
    cases = " ".join(f"case {pc:#x}ull: goto L_{pc:x};" for pc in sorted(sites))
    return split(i, [], f"{{ const uint64_t _t = {t}; act = __match_any_sync(act, _t); "
                        f"switch (_t) {{ {cases} default: atomicOr(&FAULT, 128u); LIFT_EXIT }} }}")


@form("BSSY")
def f_bssy(i):
    b = i["ops"][0]["r"]["i"]
    # The barrier's lanes, and the meetings it has had (`BCUR`).
    if not SHARED_BARS:
        return f"{{ BREG({b}) = act; bgen[{b}] = BGEN_NOW({b}); }}"
    # The barrier's shared state cleared by one lane before any of them arrives or breaks out.
    return (f"{{ const uint32_t _m = act; BREG({b}) = _m; bgen[{b}] = BGEN_NOW({b}); if (lane == __ffs(_m) - 1u) "
            f"{{ s_bar[warp][{b}][0] = 0u; s_bar[warp][{b}][1] = 0u; }} __syncwarp(_m); }}")


@form("BREAK")
def f_break(i):
    # `BREAK Bb`: the executing lanes out of the barrier's mask (`bsync`).
    o = i["ops"][0]
    if o["k"] != "reg" or o["r"]["f"] != "b":
        raise Lift("BREAK operand")
    return f"atomicOr(&s_bar[warp][{o['r']['i']}][1], 1u << lane);"


@form("BSYNC")
def f_bsync(i):
    b = i["ops"][0]["r"]["i"]
    # Lanes whose copy of the barrier a meeting has cleared since (`BCUR`) wait for no lane; a meeting counts itself
    # (one lane of it, after every one has read the count).
    met = f"if (lane == __ffs(act) - 1u) atomicAdd(&bgw[{b}], 1u); __syncwarp(act);"
    if SHARED_BARS:
        waits_for(f"(BCUR({b}) ? (BREG({b}) & LIVE & ~s_bar[warp][{b}][1]) : 0u)", b + 1, b + 1)
        return f"if (BCUR({b})) {{ act = bsync(s_bar[warp][{b}], BREG({b}), &LIVE, lane); {met} }}"
    waits_for(f"(BCUR({b}) ? (BREG({b}) & LIVE) : 0u)", 0, b + 1)
    return f"if (BCUR({b})) {{ act = BREG({b}) & LIVE; __syncwarp(act); {met} }}"


@form("WARPSYNC")
def f_warpsync(i):
    if "ALL" in i["mods"]:
        waits_for("LIVE")
        return "{ __syncwarp(LIVE); act = LIVE; }"
    # `WARPSYNC.COLLECTIVE mask, end`: the region's lanes together.
    waits_for(f"(({val(i['ops'][0])}) & LIVE)")
    return f"{{ const uint32_t _w = {val(i['ops'][0])} & LIVE; __syncwarp(_w); act = _w; }}"


@form("ENDCOLLECTIVE")
def f_endc(i):
    return ""


@form("NANOSLEEP")
def f_nanosleep(i):
    return "__nanosleep(64);"


@form("MEMBAR", "FENCE")
def f_fence(i):
    return "__threadfence();"


@form("DEPBAR")
def f_depbar(i):
    # Bulk copies complete when issued.
    return ""


@form("LDGSTS")
def f_ldgsts(i):
    # `LDGSTS.E[.BYPASS][.ZFILL].{32,64,128} [shared], [global][, P]` (cp.async, Async's `ldgsts`): each
    # executing lane's bytes copied to its shared address, done when issued (its `LDGDEPBAR` group and
    # the `DEPBAR` wait then have nothing left). A lane whose P is false writes zeros; under `.ZFILL`, a
    # source `skip` bytes past its size's alignment gives the first `size - skip` bytes from the aligned
    # address and zeros after, as the simulator takes it.
    mods = i["mods"]
    size = 16 if "128" in mods else 8 if "64" in mods else 4
    o = i["ops"]
    p = pred(o[2]) if len(o) > 2 else "true"
    if "ZFILL" in mods:
        body = (f"const uint64_t _k = _a % {size}ull; const uint8_t* _s = G(_a - _k); "
                f"for (int _j = 0; _j < {size}; _j++) _d[_j] = (uint64_t)_j < {size}ull - _k ? _s[_j] : (uint8_t)0;")
    else:
        body = f"const uint8_t* _s = G(_a); for (int _j = 0; _j < {size}; _j++) _d[_j] = _s[_j];"
    return (f"{{ uint8_t* _d = SH((uint32_t){addr(o[0])}); const uint64_t _a = {addr(o[1])}; "
            f"if ({p}) {{ {body} }} else {{ for (int _j = 0; _j < {size}; _j++) _d[_j] = 0; }} }}")


@form("LDGDEPBAR")
def f_ldgdepbar(i):
    # A cp.async group's commit: its copies are done when issued (`LDGSTS`).
    return ""


@form("ARRIVES")
def f_arrives(i):
    # `ARRIVES.LDGSTSBAR.64.ARVCNT|TRANSCNT [URa+off]` (`cp.async.mbarrier.arrive[.noinc]`, Async's `ARRIVES`): once
    # the thread's earlier cp.async copies are done (here, done when issued: `LDGSTS`), one arrival (`ARVCNT`) or one
    # transaction (`TRANSCNT`) of each executing thread on the mbarrier; the Ampere word's form (neither) is refused.
    mods = i["mods"]
    if "LDGSTSBAR" not in mods or ("ARVCNT" in mods) == ("TRANSCNT" in mods):
        raise Lift("the Ampere mbarrier word's arrive (neither ARVCNT nor TRANSCNT)")
    kind, n, t = (1, "1u", "0") if "ARVCNT" in mods else (2, "0u", "1")
    return (f"{{ __threadfence(); (void)mbAtomic(MB(ctx, (uint32_t){addr(i['ops'][0])}), {kind}, {n}, {t}, false, &FAULT); }}")


@form("UTMACMDFLUSH", "UTMACCTL")
def f_tmanop(i):
    return ""


# The named barriers the kernel's own `BAR`s may use: all of them unless every one names an
# immediate (`main`). A warpgroup's barrier takes one the kernel leaves free.
KERNEL_BARS = set(range(16))


@form("WARPGROUP")
def f_warpgroup(i):
    # Warpgroup MMAs complete when issued (`hgmma`): `ARRIVE` and `DEPBAR` have nothing to wait for.
    # `WAIT` after `ARRIVE` is the warpgroup's own barrier, its four warps' arrivals (`Async`'s
    # `WARPGROUP`: the simulator's barrier 16 + warp / 4): an epilogue's stmatrix stores by every warp
    # of the group before one warp's TMA store of the tile (cuBLAS's Hopper GEMMs). It takes the lowest
    # named barrier no `BAR` of the kernel names, one per warpgroup, each named as an immediate (a
    # `switch` on the warpgroup): ptxas reserves barriers up to the highest the kernel names, and each
    # reserved barrier costs the kernel resident CTAs (`bar_id`).
    if "WAIT" not in i["mods"]:
        return ""
    free = [b for b in range(16) if b not in KERNEL_BARS]
    groups = (THREADS + 127) // 128
    if groups > len(free):
        raise Lift("WARPGROUP.WAIT: no free named barrier for each warpgroup")
    cases = " ".join(f'case {g}: asm volatile("barrier.sync {free[g]}, 128;" ::: "memory"); break;'
                     for g in range(groups))
    waits_for("LIVE")
    return f"{{ switch (warp / 4) {{ {cases} }} __syncwarp(LIVE); }}"


@form("USETMAXREG")
def f_setmaxreg(i):
    if "TRY_ALLOC" in i["mods"]:
        return wrP(i["ops"][0], "true")
    return ""


def bar_field(o, k):
    """A `BAR` operand, the barrier (k 0) or the thread count (k 1): an immediate as it is, a register's
    bits 0-3 or 16-27 (`Sem.barField`: where both are registers ptxas packs them into one, named twice)."""
    if o["k"] == "imm":
        return val(o)
    return f"({val(o)} & 0xfu)" if k == 0 else f"(({val(o)} >> 16) & 0xfffu)"


def bar_id(o):
    """A `BAR`'s barrier as an inline-PTX operand: an immediate as one (`"n"`), so ptxas reserves only the
    barriers the kernel names; a register's, which may be any of the 16, as a register (`"r"`). A kernel
    whose barriers ptxas must take to be all 16 gets one CTA an SM on an L4, though the occupancy the
    driver reports (and a cooperative launch trusts) counts three."""
    if ops_imm(o):
        return f'"n"({o["v"] & 0xf})'
    return f'"r"({bar_field(o, 0)})'


def ops_imm(o):
    return o["k"] == "imm"


@form("BAR")
def f_bar(i):
    ops = i["ops"]
    bid = bar_field(ops[0], 0)
    if "ARV" in i["mods"]:
        if len(ops) < 2:
            raise Lift("BAR.ARV without a thread count")
        return f'asm volatile("barrier.arrive %0, %1;" :: {bar_id(ops[0])}, "r"({bar_field(ops[1], 1)}) : "memory");'
    if "RED" in i["mods"]:
        # `BAR.RED.{POPC,AND,OR}[.DEFER_BLOCKING] id[, count], Pc` (`NV.SASS.Sem`): `barrier.red`
        # over the participating threads' Pc, its answer (a count, or 1/0) to `B2R.RESULT`; the
        # warp's live lanes made one again after it, as `BAR.SYNC`'s.
        red = next((m for m in ("POPC", "AND", "OR") if m in i["mods"]), None)
        if red is None or len(ops) not in (2, 3):
            raise Lift("BAR.RED form")
        args = [f'"r"((uint32_t)({pred(ops[-1])}))', bar_id(ops[0])]
        cnt = ""
        if len(ops) == 3:
            args.append(f'"r"({bar_field(ops[1], 1)})')
            cnt = ", %3"
        if red == "POPC":
            asm = f"{{ .reg .pred _p; setp.ne.u32 _p, %1, 0; barrier.red.popc.u32 %0, %2{cnt}, _p; }}"
        else:
            asm = (f"{{ .reg .pred _p, _q; setp.ne.u32 _p, %1, 0; barrier.red.{red.lower()}.pred _q, %2{cnt}, _p; "
                   f"selp.u32 %0, 1, 0, _q; }}")
        waits_for("LIVE")
        return f'asm volatile("{asm}" : "=r"(barResult) : {", ".join(args)} : "memory"); __syncwarp(LIVE);'
    if "SYNC" not in i["mods"]:
        raise Lift("BAR form")
    # `barrier.sync`, not `bar.sync` (which is `.aligned`): a lifted warp may arrive with its lanes
    # apart. Lanes leave a barrier as they arrived, so the warp's live lanes are then made one again,
    # as `BAR.SYNC`'s warp leaves it: the warp-wide instructions after it (`VOTEU`, `REDUX`, an
    # election) see every lane, as the kernel's do.
    sync = "__syncwarp(LIVE);"
    waits_for("LIVE")
    if len(ops) > 1:
        return f'asm volatile("barrier.sync %0, %1;" :: {bar_id(ops[0])}, "r"({bar_field(ops[1], 1)}) : "memory"); {sync}'
    return f'asm volatile("barrier.sync %0;" :: {bar_id(ops[0])} : "memory"); {sync}'


@form("B2R")
def f_b2r(i):
    # `B2R.RESULT Rd[, Pd]`: the last `BAR.RED`'s answer, Pd whether it is nonzero (`NV.SASS.Sem`).
    ops = i["ops"]
    if "RESULT" not in i["mods"]:
        raise Lift("B2R form")
    s = wr(ops[0], "barResult")
    if len(ops) > 1:
        s += " " + wrP(ops[1], "(barResult != 0u)")
    return s


@form("S2R", "S2UR", "R2UR")
def f_s2r(i):
    ops = i["ops"]
    if i["op"] == "R2UR":
        if is_pred(ops[0]):
            # `R2UR[.OR] Pd, URd, Ra`: the first executing lane's value, and per lane whether its own
            # differs from it (with `.OR`, or Pd): Sem's `R2UR`, cuDNN's sm_90 attention's.
            orIn = " || " + pred(ops[0]) if "OR" in i["mods"] else ""
            return (f"{{ const uint32_t _v = {val(ops[2])}, _f = __shfl_sync(__EXEC__, _v, __ffs(__EXEC__) - 1); "
                    + wrP(ops[0], f"((_v != _f){orIn})") + " " + wr(ops[1], "_f") + " }")
        # The first executing lane's value.
        return wr(ops[0], f"__shfl_sync(__EXEC__, {val(ops[1])}, __ffs(__EXEC__) - 1)")
    return wr(ops[0], val(ops[1]))


@form("CS2R")
def f_cs2r(i):
    ops = i["ops"]
    if ops[1] in ({"k": "name", "s": "SR_CLOCKLO"}, {"k": "name", "s": "SR_GLOBALTIMERLO"}):
        # A clock: the host GPU's, which a result compared with the simulator's cannot match.
        global READS_CLOCK
        READS_CLOCK = True
        src = "clock64()" if ops[1]["s"] == "SR_CLOCKLO" else "globaltimer()"
        return wr(ops[0], f"(uint32_t){src}") if "32" in i["mods"] else wr64(ops[0], f"(uint64_t){src}")
    if "32" in i["mods"] and ops[1]["k"] == "name" and ops[1]["s"] in SPECIAL:
        # `CS2R.32 Rd, SR_CgaSize` (a Mosaic GPU GEMM's cluster-size table index): one word, as S2R's.
        return wr(ops[0], SPECIAL[ops[1]["s"]])
    if ops[1] != {"k": "name", "s": "SRZ"}:
        raise Lift("CS2R source")
    return wr64(ops[0], "0ull")


@form("LDC", "ULDC", "LDCU")
def f_ldc(i):
    ops = i["ops"]
    if "64" in i["mods"]:
        return wr64(ops[0], f"U64({val(ops[1])}, {hi(ops[1])})")
    if "128" in i["mods"]:
        # Four words into four registers (`Sem`'s `.128`: CUDA 13 emits `LDCU.128` on sm_100, an XLA fusion's
        # parameters among them). All four read before any is written: the destination may be the base.
        o, d = ops[1], ops[0]
        if o["k"] != "c":
            raise Lift("LDC.128 of a non-constant")
        if d["k"] != "reg" or d["r"]["f"] not in ("r", "ur"):
            raise Lift("LDC.128 destination")
        if d["r"]["i"] == 255:
            return "/* LDC.128 into RZ */"
        words = [cword(o, 4 * j) for j in range(4)]
        dst = [wr({**d, "r": {**d["r"], "i": d["r"]["i"] + j}}, f"_c{j}") for j in range(4)]
        return "{ " + " ".join(f"uint32_t _c{j} = {w};" for j, w in enumerate(words)) + " " + " ".join(dst) + " }"
    narrow = {"U8": (8, False), "S8": (8, True), "U16": (16, False), "S16": (16, True)}
    if len(i["mods"]) == 1 and i["mods"][0] in narrow and ops[1]["k"] == "c":
        # A byte or half from the word holding it, zero- or sign-extended (`Sem`'s `narrow`).
        bits, signed = narrow[i["mods"][0]]
        o = ops[1]
        if o["base"] is None:
            word, sh = cword({**o, "off": o["off"] & ~3}, 0), f"{8 * (o['off'] % 4)}u"
        elif o["bank"] == 0:
            a = f"({rname(o['base'])} + {o['off']:#x}u)"
            word, sh = f"C32({a} & ~3u)", f"(8u * ({a} & 3u))"
        else:
            raise Lift("LDC of a narrow element at a register offset of the kernel's bank")
        v = f"(({word} >> {sh}) & {(1 << bits) - 1:#x}u)"
        return wr(ops[0], f"(uint32_t)(int32_t)(int{bits}_t){v}" if signed else v)
    if i["mods"]:
        raise Lift("LDC width")
    return wr(ops[0], val(ops[1]))


@form("ELECT")
def f_elect(i):
    ops = i["ops"]
    s = ["{ uint32_t _m = __EXEC__; uint32_t _l = __ffs(_m) - 1;", wrP(ops[0], "lane == _l")]
    s.append(wr(ops[1], "_l"))
    return " ".join(s) + " }"


@form("VOTEU", "VOTE")
def f_vote(i):
    ops, mods = i["ops"], i["mods"]
    n = len(ops)
    ps, pd = ops[n - 1], ops[n - 2]
    s = [f"{{ uint32_t _m = __EXEC__; uint32_t _b = __ballot_sync(_m, {pred(ps)});"]
    if "ANY" in mods:
        red = "_b != 0u"
    elif "ALL" in mods:
        red = "_b == _m"
    elif "EQ" in mods:
        red = "(_b == 0u || _b == _m)"
    else:
        raise Lift("VOTE mode")
    if n == 3:
        s.append(wr(ops[0], "_b"))
    s.append(wrP(pd, red))
    return " ".join(s) + " }"


@form("SHFL")
def f_shfl(i):
    ops, mods = i["ops"], i["mods"]
    mode = mods[0]
    b, c, a = val(ops[3]), val(ops[4]), val(ops[2])
    j = {"UP": "((int)lane - (int)_bv)", "DOWN": "((int)lane + (int)_bv)",
         "BFLY": "(int)(lane ^ _bv)", "IDX": "(int)((lane & _mask) | (_bv & (0x1fu ^ _mask)))"}[mode]
    ok = {"UP": "(_j >= (int)_max)", "DOWN": "(_j <= (int)_max)", "BFLY": "(_j <= (int)_max)",
          "IDX": "(_j <= (int)_max)"}[mode]
    return (f"{{ uint32_t _bv = {b} & 0x1fu, _cc = {c}; uint32_t _cv = _cc & 0x1fu, _mask = (_cc >> 8) & 0x1fu;"
            f" uint32_t _max = (lane & _mask) | (_cv & (0x1fu ^ _mask)); int _j = {j}; bool _ok = {ok};"
            f" uint32_t _v = __shfl_sync(__EXEC__, {a}, _ok ? _j : (int)lane); "
            + wrP(ops[0], "_ok") + " " + wr(ops[1], "_v") + " }")


# Floats: IEEE round to nearest even; `.FTZ` flushes subnormal inputs and results (`fadd32`…).

def fsrc(o):
    """`Float.src` with `0x80000000`: a binary32 source, its sign modifiers on the sign bit (a
    negated constant, `-c[…]`, flips its sign: not the integer negation `val` takes)."""
    if o["k"] == "reg":
        x = rname(o["r"])
        if o["abs"]:
            x = f"({x} & 0x7fffffffu)"
        if o["neg"]:
            x = f"({x} ^ 0x80000000u)"
        return x
    if o["k"] == "neg":
        return f"({fsrc(o['o'])} ^ 0x80000000u)"
    if o["k"] == "lifted":
        # An operand a form widened itself (FHFMA's narrow halves): its expression.
        return o["e"]
    return val(o)


def plain_float(i, allowed=("FTZ",)):
    extra = [m for m in i["mods"] if m not in allowed]
    if extra:
        raise Lift(f"{i['op']} modifiers {extra}")
    return "true" if "FTZ" in i["mods"] else "false"


ROUND = {"RN": "rn", "RP": "ru", "RM": "rd", "RZ": "rz"}


def arith32(i, name, n, scale=None):
    """`FADD`/`FMUL`/`FFMA` with `.FTZ`, `.SAT` and a rounding (`.RP`, `.RM`, `.RZ`; round to
    nearest even without one): CUDA's `__f{add,mul,maf}_r?`, inputs and result flushed under
    `.FTZ`, the result then clamped to [0, 1] under `.SAT` (`sat32`). `scale`: the result multiplied
    by it and rounded again before `.SAT` (FMUL's `.D2`..`.M8`)."""
    mods = i["mods"]
    rnd = [m for m in mods if m in ROUND]
    extra = [m for m in mods if m not in ROUND and m not in ("FTZ", "SAT")]
    if extra or len(rnd) > 1:
        raise Lift(f"{i['op']} modifiers {extra or rnd}")
    r = ROUND[rnd[0]] if rnd else "rn"
    ftz = "FTZ" in mods
    o = i["ops"]
    srcs = [fsrc(x) for x in o[1:1 + n]]
    if ftz:
        srcs = [f"flush32({x})" for x in srcs]
    e = f"__float_as_uint(__{name}_{r}({', '.join(f'__uint_as_float({x})' for x in srcs)}))"
    if ftz:
        e = f"flush32({e})"
    if scale:
        e = f"__float_as_uint(__fmul_{r}(__uint_as_float({e}), {scale}))"
        if ftz:
            e = f"flush32({e})"
    return wr(o[0], f"sat32({e})" if "SAT" in mods else e)


@form("FFMA")
def f_ffma(i):
    return arith32(i, "fmaf", 3)


@form("FHADD", "FHFMA")
def f_fhfma(i):
    # `FHADD[.BF16] Rd, a, c` / `FHFMA[.BF16] Rd, a, b, c` (Sem's): binary32 arithmetic whose narrow operands are a
    # half of their registers (the low one, `.H1` the high one, signs on it), bfloat16 with `.BF16` else binary16,
    # widened exactly (a NaN's payload goes: the arithmetic's NaN is the canonical one either way).
    mods = [m for m in i["mods"] if m != "BF16"]
    bf = "BF16" in i["mods"]
    o = i["ops"]
    narrow = lambda x: (f"(({hpair(x)} & 0xffffu) << 16)" if bf else
                        f"__float_as_uint(__half2float(__ushort_as_half((unsigned short)({hpair(x)} & 0xffffu))))")
    k = 2 if i["op"] == "FHFMA" else 1
    ops = [o[0]] + [{"k": "lifted", "e": narrow(x)} for x in o[1:1 + k]] + o[1 + k:]
    return arith32(dict(i, mods=mods, ops=ops), "fmaf" if k == 2 else "fadd", k + 1)


# FMUL's product scales (`NV.SASS.Sem`): `.D2`/`.D4`/`.D8` by 2^-1..2^-3, `.M2`/`.M4`/`.M8` by 2^1..2^3.
FMUL_SCALE = {"D2": "0.5f", "D4": "0.25f", "D8": "0.125f", "M2": "2.0f", "M4": "4.0f", "M8": "8.0f"}


@form("FMUL")
def f_fmul(i):
    sc = [m for m in i["mods"] if m in FMUL_SCALE]
    return arith32(dict(i, mods=[m for m in i["mods"] if m not in FMUL_SCALE]), "fmul", 2,
                   FMUL_SCALE[sc[0]] if sc else None)


@form("FADD")
def f_fadd(i):
    return arith32(i, "fadd", 2)


@form("FADD2", "FMUL2", "FFMA2")
def f_float2(i):
    # Two binary32 lanes to the pair at the destination (`NV.SASS.Sem`): a `.F32x2` source is its
    # pair (`.LO_HI` swapped), a `.F32` one a register for both, as an immediate is (its binary32);
    # `-R`/`|R|` flip/clear each lane's sign.
    mods = i["mods"]
    rnd = [m for m in mods if m in ROUND]
    extra = [m for m in mods if m not in ROUND and m != "FTZ"]
    if extra or len(rnd) > 1:
        raise Lift(f"{i['op']} modifiers {extra or rnd}")
    r = ROUND[rnd[0]] if rnd else "rn"
    ftz = "FTZ" in mods
    o = i["ops"]
    def lanes(x):
        if x["k"] == "imm":
            v = f"{x['v'] & 0xffffffff:#x}u"
            return (v, v)
        if x["k"] != "reg":
            raise Lift(f"{i['op']} source")
        sfx = x.get("sfx", [])
        lo, hi = rname(x["r"]), rhi(x["r"])
        if "F32x2" in sfx:
            pair = (hi, lo) if "LO_HI" in sfx else (lo, hi)
        elif "F32" in sfx:
            pair = (lo, lo)
        else:
            raise Lift(f"{i['op']} source")
        def sign(v):
            v = f"({v} & 0x7fffffffu)" if x["abs"] else v
            return f"({v} ^ 0x80000000u)" if x["neg"] else v
        return tuple(sign(v) for v in pair)
    n = 3 if i["op"] == "FFMA2" else 2
    name = {"FADD2": "fadd", "FMUL2": "fmul", "FFMA2": "fmaf"}[i["op"]]
    srcs = [lanes(x) for x in o[1:1 + n]]
    def lane(k):
        xs = [f"flush32({s[k]})" if ftz else s[k] for s in srcs]
        e = f"__float_as_uint(__{name}_{r}({', '.join(f'__uint_as_float({x})' for x in xs)}))"
        return f"(uint64_t)({f'flush32({e})' if ftz else e})"
    return wr64(o[0], f"{lane(0)} | ({lane(1)} << 32)")


def dsrc(x):
    """A binary64 source: a register pair (|x|, -x), an immediate, or a constant pair (`Float.src64`),
    `-c[…]` with its sign flipped."""
    if x["k"] == "reg":
        v = f"__hiloint2double((int){rhi(x['r'])}, (int){rname(x['r'])})"
        if x["abs"]:
            v = f"fabs({v})"
        if x["neg"]:
            v = f"(-{v})"
        return v
    if x["k"] == "imm":
        return f"__longlong_as_double({x['v']:#x}ll)"
    if x["k"] == "c":
        return f"__hiloint2double((int){cword(x, 4)}, (int){cword(x, 0)})"
    if x["k"] == "neg" and x["o"]["k"] == "c":
        return f"(-__hiloint2double((int){cword(x['o'], 4)}, (int){cword(x['o'], 0)}))"
    raise Lift("binary64 source")


@form("DADD", "DMUL", "DFMA")
def f_dfloat(i):
    # Binary64 register pairs, rounded as the instruction's mode says (`.RN` when none; the binary64
    # slow paths use `.RP`/`.RM`/`.RZ`).
    mods = i["mods"]
    if len(mods) > 1 or any(m not in ROUND for m in mods):
        raise Lift(f"{i['op']} modifiers {mods}")
    r = ROUND[mods[0]] if mods else "rn"
    o = i["ops"]
    if i["op"] == "DFMA":
        e = f"__fma_{r}({dsrc(o[1])}, {dsrc(o[2])}, {dsrc(o[3])})"
    else:
        e = f"__d{i['op'][1:].lower()}_{r}({dsrc(o[1])}, {dsrc(o[2])})"
    return wr64(o[0], f"(uint64_t)__double_as_longlong({e})")


@form("MUFU")
def f_mufu(i):
    o = i["ops"]
    if i["mods"] in (["EX2", "F16"], ["EX2", "F16x2"]):
        # A packed binary16 pair's 2^x a half (Sem's MUFU: `.F16`, and sm_103a's `.F16x2`).
        return wr(o[0], f"mufuEx2H2({hpair(o[1])})")
    fn = {"EX2": "mufuEx2", "RCP": "mufuRcp", "RSQ": "mufuRsq", "LG2": "mufuLg2", "SQRT": "mufuSqrt",
          "RCP64H": "mufuRcp64h", "RSQ64H": "mufuRsq64h", "TANH": "mufuTanh"}.get(i["mods"][0] if i["mods"] else "")
    if fn is None or len(i["mods"]) != 1:
        raise Lift(f"MUFU {i['mods']}")
    o = i["ops"]
    return wr(o[0], f"{fn}({fsrc(o[1])})")


@form("F2FP")
def f_f2fp(i):
    # `F2FP.{BF16|F16}.F32.PACK_AB Rd, Ra, Rb`: Ra to the high half, Rb to the low, to nearest even.
    mods = i["mods"]
    o = i["ops"]
    if mods[:3] == ["TF32", "F32", "PACK_B"] and set(mods[3:]) <= {"RZ"}:
        # `F2FP.TF32.F32.PACK_B[.RZ] Rd, Rb` (rt.cuh's f32ToTf32).
        return wr(o[0], f"f32ToTf32({fsrc(o[1])}, {'true' if 'RZ' in mods else 'false'})")
    f8 = next((m for m in mods if m in ("E4M3", "E5M2")), None)
    if f8 and mods[:3] == ["F16", f8, "UNPACK_B"] and len(mods) == 3:
        # `F2FP.F16.{E4M3|E5M2}.UNPACK_B Rd, Ra[.H1]` (Sem's F2FP; PTX `cvt.rn.f16x2.{e4m3x2|e5m2x2}`): the two
        # 8-bit values of Ra's selected half widened to a binary16 pair, high byte the high half; the host
        # GPU's own conversion (sm_89 on), in software (`f8ToF16`) on an older one.
        return (f"{{ uint32_t _d = 0; unsigned short _h = (unsigned short){low(o[1], 16)};\n"
                f"#if __CUDA_ARCH__ >= 890\n asm(\"cvt.rn.f16x2.{f8.lower()}x2 %0, %1;\" : \"=r\"(_d) : \"h\"(_h));\n"
                f"#else\n _d = (f8ToF16(_h >> 8, {'true' if f8 == 'E4M3' else 'false'}) << 16) | "
                f"f8ToF16(_h & 0xffu, {'true' if f8 == 'E4M3' else 'false'});\n#endif\n " + wr(o[0], "_d") + " }")
    if f8 and "SATFINITE" in mods and set(mods) <= {"SATFINITE", "RELU", f8, "F32", "PACK_AB", "PACK_AB_MERGE_C"} and \
            ("PACK_AB" in mods) != ("PACK_AB_MERGE_C" in mods):
        # `F2FP.SATFINITE[.RELU].{E4M3|E5M2}.F32.PACK_AB[_MERGE_C] Rd, Ra, Rb[, Rc]` (PTX
        # `cvt.rn.satfinite{.relu}.{e4m3x2|e5m2x2}.f32`): Ra to the upper byte, Rb to the lower; `_MERGE_C`
        # Rc's low half above them; the host GPU's conversion (sm_89 on), in software (`f32ToF8`) on an older one.
        relu = ".relu" if "RELU" in mods else ""
        above = f"({val(o[3])} << 16)" if "PACK_AB_MERGE_C" in mods else "0u"
        return (f"{{ unsigned short _p = 0; float _a = __uint_as_float({fsrc(o[1])}), _b = __uint_as_float({fsrc(o[2])});\n"
                f"#if __CUDA_ARCH__ >= 890\n asm(\"cvt.rn.satfinite{relu}.{f8.lower()}x2.f32 %0, %1, %2;\" : \"=h\"(_p) : \"f\"(_a), \"f\"(_b));\n"
                f"#else\n _p = (unsigned short)((f32ToF8(__float_as_uint(_a), {'true' if f8 == 'E4M3' else 'false'}, "
                f"{'true' if relu else 'false'}) << 8) | f32ToF8(__float_as_uint(_b), {'true' if f8 == 'E4M3' else 'false'}, "
                f"{'true' if relu else 'false'}));\n#endif\n " + wr(o[0], f"({above} | (uint32_t)_p)") + " }")
    if "E2M1" in mods and "SATFINITE" in mods and \
            set(mods) <= {"SATFINITE", "RELU", "E2M1", "F32", "PACK_AB", "PACK_AB_MERGE_C"} and \
            ("PACK_AB" in mods) != ("PACK_AB_MERGE_C" in mods):
        # `F2FP.SATFINITE[.RELU].E2M1.F32.PACK_AB[_MERGE_C] Rd, Ra, Rb[, Rc]` (PTX
        # `cvt.rn.satfinite{.relu}.e2m1x2.f32`, sm_100a on): Ra to the high nibble, Rb to the low; `_MERGE_C`
        # Rc above the byte, as Sem's F2FP; in software (`f32ToE2m1`), no host GPU converting to it.
        relu = "true" if "RELU" in mods else "false"
        above = f"({val(o[3])} << 8)" if "PACK_AB_MERGE_C" in mods else "0u"
        return wr(o[0], f"({above} | (f32ToE2m1({fsrc(o[1])}, {relu}) << 4) | f32ToE2m1({fsrc(o[2])}, {relu}))")
    if "PACK_AB" not in mods or "RELU" in mods:
        raise Lift(f"F2FP {mods}")
    if "BF16" in mods:
        cv = "__bfloat16_as_ushort(__float2bfloat16_rn(__uint_as_float({})))"
    elif "F16" in mods or mods == ["PACK_AB"]:
        cv = "__half_as_ushort(__float2half_rn(__uint_as_float({})))"
    else:
        raise Lift(f"F2FP {mods}")
    return wr(o[0], f"(((uint32_t){cv.format(fsrc(o[1]))} << 16) | (uint32_t){cv.format(fsrc(o[2]))})")


@form("YIELD", "PREEXIT", "ACQBULK", "UTMAPF", "PMTRIG")
def f_yield(i):
    # Scheduling hints, programmatic dependent launch's trigger (`PREEXIT`, `griddepcontrol.
    # launch_dependents`), tensor-map prefetches (`UTMAPF`) and performance-monitor triggers (`PMTRIG`):
    # no effect on a launch's results.
    return ""


def hpair(o):
    """`Float.src` with `0x80008000` and `Float.halves`: a packed pair's 32 bits, its signs and
    `.H0_H0`/`.H1_H1`/`.H1` selection applied."""
    if o["k"] == "part":
        o = o["of"]
    if o["k"] == "reg":
        x = rname(o["r"])
        if o["abs"]:
            x = f"({x} & 0x7fff7fffu)"
        if o["neg"]:
            x = f"({x} ^ 0x80008000u)"
        sfx = o.get("sfx", [])
        if "H0_H0" in sfx:
            return f"((({x}) & 0xffffu) * 0x10001u)"
        if "H1_H1" in sfx:
            return f"((({x}) >> 16) * 0x10001u)"
        if "H1" in sfx:
            return f"(({x}) >> 16)"
        if "H0" in sfx:
            return f"(({x}) & 0xffffu)"
        if sfx:
            raise Lift(f"half selection {sfx}")
        return x
    if o["k"] == "neg":
        return f"({val(o['o'])} ^ 0x80008000u)"
    return val(o)


@form("HFMA2", "HADD2", "HMUL2")
def f_hfma2(i):
    # Per half, round to nearest even (`NV.Num.fma` on binary16 or bfloat16); `.MMA` is the pipe.
    mods = [m for m in i["mods"] if m != "MMA"]
    bf = "BF16_V2" in mods
    mods = [m for m in mods if m != "BF16_V2"]
    o = i["ops"]
    # `.F32` (`HADD2.F32 Rd, -RZ, Ra.H0_H0`): the low halves' sum as binary32.
    if i["op"] == "HADD2" and mods == ["F32"] and not bf:
        lo = lambda x: f"__half2float(__ushort_as_half((unsigned short)({hpair(x)} & 0xffffu)))"
        return wr(o[0], f"__float_as_uint(__fadd_rn({lo(o[1])}, {lo(o[2])}))")
    if mods:
        raise Lift(f"{i['op']} modifiers {mods}")
    ty, cv, back = (("__nv_bfloat162", "__halves2bfloat162", "bf2u") if bf else ("__half2", "__halves2half2", "h2u"))
    f = {"HFMA2": "__hfma2", "HADD2": "__hadd2", "HMUL2": "__hmul2"}[i["op"]]
    args = ", ".join(f"u2{'bf' if bf else 'h'}({hpair(x)})" for x in o[1:4 if i["op"] == "HFMA2" else 3])
    return wr(o[0], f"{back}({f}({args}))")


@form("ATOMG", "ATOMS", "RED", "REDG", "ATOM")
def f_atom(i):
    # `ATOMG.E.op[.type][.STRONG.scope] [Pd,] Rd, [addr], Rb[, Rc]`, `REDG.E.op[.type] [addr], Rb`:
    # each executing thread's atomic, as the memory system performs it per lane. `ATOM`/`RED` (sm_80's `RED.E.op`)
    # take a generic address, each lane's resolved through the windows (`GEN`, Sem's `genericTarget`).
    ops = i["ops"]
    mods = i["mods"]
    red = i["op"].startswith("RED")
    generic = i["op"] in ("ATOM", "RED")
    space = (lambda a: f"GEN({a})") if generic else (lambda a: f"G({a})")
    a0 = next(k for k, x in enumerate(ops) if x["k"] in ("mem", "scaled"))
    if generic and a0 >= 2 and is_pred(ops[a0 - 2]):
        # `ATOM.E.op Pd, Rd, [addr], Rb` (Sem's predicate form): performed by a lane whose address is global memory
        # (`QSPC.E.G`'s test), or shared memory for a 32-bit integer operation, Pd set; the compiler's fallbacks after
        # it take the others, their Pd clear.
        inner = f_atom({**i, "ops": ops[a0 - 1:]})
        o = ops[a0]
        native = not any(m in mods for m in ("F32", "F64", "F16x2", "BF16x2", "64", "U64", "S64", "128")) and \
            not any(m.startswith(("F32x", "F16x", "BF16x")) for m in mods)
        sh = "(uint32_t)(_qa >> 32) == SWINHI"
        loc = "(_qw != 0 && _qa >= _qw && _qa < _qw + (1ull << 24))"
        ok = f"!{loc}" if native else f"!({sh}) && !{loc}"
        return (f"{{ const uint64_t _qa = (uint64_t)({addr(o)}); "
                f"const uint64_t _qw = U64(C32(LIFT_LOCALWIN), C32(LIFT_LOCALWIN + 4)); "
                f"const bool _qg = {ok}; "
                f"if (_qg) {{ {inner} }} {wrP(ops[a0 - 2], '_qg')} }}")
    if i["op"] == "ATOMS" and "CAST" in mods and "SPIN" in mods and "64" not in mods:
        # `ATOMS.CAST.SPIN {Pd|Rd}, [addr], cmp, new`: a 32-bit compare and store, the destination
        # whether it stored (Sem's `ATOMS`: a predicate on sm_120a, 1 or 0 in a register on sm_90a).
        ok = f"(atomicCAS((unsigned*)(SH((uint32_t){addr(ops[a0])})), {val(ops[a0 + 1])}, {val(ops[a0 + 2])}) == {val(ops[a0 + 1])})"
        d = ops[a0 - 1]
        return wrP(d, ok) if is_pred(d) else wr(d, f"({ok} ? 1u : 0u)")
    if i["op"] == "ATOMS" and "ARRIVE" in mods:
        # `ATOMS.ARRIVE.64 Rd, [addr]` (sm_80's `mbarrier.arrive`): one arrival on the Ampere mbarrier word,
        # Rd:Rd+1 its value before (`NV.arrive80`: the high word counts up to its phase bit, then re-arms
        # from the low word), as a compare-and-swap loop.
        if mods != ["ARRIVE", "64"]:
            raise Lift(f"{i['op']} {mods}")
        d = ops[a0 - 1]
        nxt = ("(((_o >> 32) & 0x7fffffffull) + 1ull >= 0x80000000ull ? "
               "((((_o >> 63) ^ 1ull) << 63) | ((((_o & 0xffffffffull) + 0x40000000ull) & 0x7fffffffull) << 32) | (_o & 0xffffffffull)) : "
               "(_o + (1ull << 32)))")
        body = (f"unsigned long long* _p = (unsigned long long*)(SH((uint32_t){addr(ops[a0])})); "
                f"unsigned long long _o = *(volatile unsigned long long*)_p, _s; "
                f"while ((_s = atomicCAS(_p, _o, {nxt})) != _o) _o = _s;")
        if d["k"] == "reg" and d["r"]["i"] != 255:
            body += f" r[{d['r']['i']}] = (uint32_t)_o; r[{d['r']['i'] + 1}] = (uint32_t)(_o >> 32);"
        return "{ " + body + " }"
    op = next((m for m in mods if m in ("ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR", "EXCH", "CAS")), None)
    if op is None or "CAST" in mods:
        raise Lift(f"{i['op']} {mods}")
    if "POPC" in mods:
        # `ATOMS.POPC.INC.32 Rd, [addr]` (Sem's `popcInc`): each executing lane adds one; no source.
        if op != "INC" or "64" in mods or red:
            raise Lift(f"{i['op']} {mods}")
        ptr = f"(unsigned*)(SH((uint32_t){addr(ops[a0])}))" if i["op"] == "ATOMS" else f"(unsigned*){space(addr(ops[a0]))}"
        d = ops[a0 - 1]
        call = f"atomicAdd({ptr}, 1u)"
        return f"{call};" if d["k"] == "reg" and d["r"]["i"] == 255 else wr(d, f"(uint32_t){call}")
    # The vector forms (PTX's vector `atom`/`red`, sm_90; `NV.SASS.Footprint.atomForm`): `.F32x2`/`.F32x4` an add of
    # each 32-bit element on its own (the vector is not one atomic), the sources and results consecutive registers;
    # the 16-bit vectors and `.128` are the simulator's. Read by the scalar forms below, `.F32x4` was one unsigned add.
    vec = next((m for m in mods if m in ("F32x2", "F32x4", "F16x4", "F16x8", "BF16x4", "BF16x8", "128")), None)
    if vec is not None:
        if vec not in ("F32x2", "F32x4") or op != "ADD":
            raise Lift(f"{i['op']} {mods}")
        n = int(vec[-1])
        ptr = f"(float*)(SH((uint32_t){addr(ops[a0])}))" if i["op"] == "ATOMS" else f"(float*){space(addr(ops[a0]))}"
        x = ops[a0 + 1]
        if x["k"] != "reg" or x["r"]["f"] != "r":
            raise Lift(f"{i['op']} {mods} source")
        el = lambda j: "0.0f" if x["r"]["i"] == 255 else f"__uint_as_float(r[{x['r']['i'] + j}])"
        d = None if red else ops[a0 - 1]
        if d is not None and (d["k"] != "reg" or d["r"]["f"] != "r"):
            raise Lift("atomic destination")
        keep = d is not None and d["r"]["i"] != 255
        # The sources read before any result is written (a destination may overlap them).
        body = f"float* const _p = {ptr}; " + " ".join(f"const float _s{j} = {el(j)};" for j in range(n)) + " "
        body += " ".join((f"r[{d['r']['i'] + j}] = __float_as_uint(atomicAdd(_p + {j}, _s{j}));" if keep
                          else f"atomicAdd(_p + {j}, _s{j});") for j in range(n))
        return "{ " + body + " }"
    wide = "64" in mods
    if "F32" in mods:
        if op != "ADD" or wide:
            raise Lift(f"{i['op']} {mods}")
        ty, cast = "float", lambda v: f"__uint_as_float({v})"
    elif "F64" in mods or "F16x2" in mods or "BF16x2" in mods:
        raise Lift(f"{i['op']} {mods}")
    elif wide:
        ty = "long long" if "S64" in mods else "unsigned long long"
        cast = None
    else:
        ty = "int" if "S32" in mods else "unsigned"
        cast = lambda v: f"({ty}){v}"
    ptr = f"({ty}*)(SH((uint32_t){addr(ops[a0])}))" if i["op"] == "ATOMS" else f"({ty}*){space(addr(ops[a0]))}"
    def src(k):
        x = ops[k]
        if wide:
            return f"({ty})U64({rname(x['r'])}, {rhi(x['r'])})" if x["k"] == "reg" and x["r"]["i"] != 255 else f"({ty}){val(x)}"
        return cast(val(x))
    fn = {"ADD": "atomicAdd", "MIN": "atomicMin", "MAX": "atomicMax", "AND": "atomicAnd", "OR": "atomicOr",
          "XOR": "atomicXor", "EXCH": "atomicExch", "INC": "atomicInc", "DEC": "atomicDec", "CAS": "atomicCAS"}[op]
    args = f"{src(a0 + 1)}, {src(a0 + 2)}" if op == "CAS" else src(a0 + 1)
    call = f"{fn}({ptr}, {args})"
    if red:
        return f"{call};"
    d = ops[a0 - 1]
    if d["k"] != "reg" or d["r"]["f"] != "r":
        raise Lift("atomic destination")
    if d["r"]["i"] == 255:
        return f"{call};"
    if wide:
        return f"{{ unsigned long long _v = (unsigned long long){call}; r[{d['r']['i']}] = (uint32_t)_v; r[{d['r']['i'] + 1}] = (uint32_t)(_v >> 32); }}"
    if ty == "float":
        return f"{{ float _v = {call}; r[{d['r']['i']}] = __float_as_uint(_v); }}"
    return wr(d, f"(uint32_t){call}")


@form("CCTL")
def f_cctl(i):
    # `CCTL.IVALL`: the L1's lines invalidated, which the model's results do not depend on.
    if i["mods"] != ["IVALL"]:
        raise Lift(f"CCTL {i['mods']}")
    return ""


@form("REDUX", "CREDUX")
def f_redux(i):
    # `REDUX[.op][.S32] URd, Ra`: over the executing lanes (no operation named: AND); `CREDUX`,
    # sm_100a's form of the minimum and maximum, alike (`NV.SASS.Sem`).
    mods = i["mods"]
    s32 = "S32" in mods
    op = next((m for m in mods if m in ("SUM", "AND", "OR", "XOR", "MIN", "MAX")), "AND")
    if "F32" in mods:
        # Over binary32 values (Sem's `.F32`): each value as an unsigned key in their order (-0.0 below +0.0), NaN lanes
        # given the neutral key; all NaN, or any NaN under `.NAN`, a canonical NaN.
        if op not in ("MIN", "MAX"):
            raise Lift(f"{i['op']} {mods}")
        o = i["ops"]
        v = f"({val(o[1])} & 0x7fffffffu)" if "ABS" in mods else f"(uint32_t){val(o[1])}"
        fn, neutral = ("__reduce_max_sync", "0u") if op == "MAX" else ("__reduce_min_sync", "0xffffffffu")
        nan_any = "_nb != 0u" if "NAN" in mods else "_nb == _em"
        return (f"{{ const uint32_t _em = __EXEC__; const uint32_t _v = {v}; const bool _n = (_v & 0x7fffffffu) > 0x7f800000u; "
                f"const uint32_t _nb = __ballot_sync(_em, _n); "
                f"const uint32_t _k = {fn}(_em, _n ? {neutral} : ((_v >> 31) ? ~_v : (_v | 0x80000000u))); "
                f"{wr(o[0], f'(({nan_any}) ? 0x7fffffffu : ((_k >> 31) ? (_k & 0x7fffffffu) : ~_k))')} }}")
    fn = {"SUM": "__reduce_add_sync", "AND": "__reduce_and_sync", "OR": "__reduce_or_sync",
          "XOR": "__reduce_xor_sync", "MIN": "__reduce_min_sync", "MAX": "__reduce_max_sync"}[op]
    o = i["ops"]
    arg = f"(int){val(o[1])}" if s32 and op in ("MIN", "MAX") else val(o[1])
    return wr(o[0], f"(uint32_t){fn}(__EXEC__, {arg})")


@form("BPT")
def f_bpt(i):
    # `BPT.TRAP`: the simulator faults the run.
    return "{ atomicOr(&FAULT, 64u); LIFT_EXIT }"


# Memory

def width(mods):
    # A 256-bit access (`.ENL2.256`) is its form's own: never read here as a word.
    if "256" in mods:
        raise Lift(f"a 256-bit access {mods}")
    for m, w in (("U8", (1, False)), ("S8", (1, True)), ("U16", (2, False)), ("S16", (2, True)),
                 ("64", (8, False)), ("128", (16, False))):
        if m in mods:
            return w
    return (4, False)


def load_regs(o, nbytes, signed, ptr, space="g"):
    """A load of `nbytes` into the destination registers. `space`: `g` global (volatile: other CTAs
    write it), `sh` the CTA's shared window (relaxed at CTA scope, served by the L1), `loc` the
    thread's local window (plain)."""
    d = o["r"]["i"]
    if nbytes < 4:
        t = {(1, False): "uint8_t", (1, True): "int8_t", (2, False): "uint16_t", (2, True): "int16_t"}[(nbytes, signed)]
        if space == "sh":
            pt = {(1, False): "u8", (1, True): "s8", (2, False): "u16", (2, True): "s16"}[(nbytes, signed)]
            return wr(o, f"LD_SH(uint32_t, \"{pt}\", {ptr})")
        q = "volatile " if space == "g" else ""
        return wr(o, f"(uint32_t)(int32_t)*(const {q}{t}*)({ptr})")
    words = nbytes // 4
    if d == 255:
        return ""
    if space == "sh":
        return " ".join(f"r[{d + k}] = LD_SH(uint32_t, \"b32\", (const uint32_t*)({ptr}) + {k});" for k in range(words))
    q = "volatile " if space == "g" else ""
    return " ".join(f"r[{d + k}] = ((const {q}uint32_t*)({ptr}))[{k}];" for k in range(words))


def store_regs(o, nbytes, ptr, space="g"):
    d = o["r"]["i"]
    if nbytes < 4:
        t = {1: "uint8_t", 2: "uint16_t"}[nbytes]
        if space == "sh":
            return f"ST_SH(\"{ {1: 'b8', 2: 'b16'}[nbytes] }\", {ptr}, (uint32_t){val(o)});"
        q = "volatile " if space == "g" else ""
        return f"*({q}{t}*)({ptr}) = ({t}){val(o)};"
    words = nbytes // 4
    src = lambda k: '0u' if d == 255 else f'r[{d + k}]'
    if space == "sh":
        return " ".join(f"ST_SH(\"b32\", (uint32_t*)({ptr}) + {k}, {src(k)});" for k in range(words))
    q = "volatile " if space == "g" else ""
    return " ".join(f"((({q}uint32_t*)({ptr}))[{k}] = {src(k)});" for k in range(words))


@form("LDS")
def f_lds(i):
    n, s = width(i["mods"])
    return f"{{ uint8_t* _p = SH((uint32_t){addr(i['ops'][1])}); {load_regs(i['ops'][0], n, s, '_p', 'sh')} }}"


@form("STS")
def f_sts(i):
    n, _ = width(i["mods"])
    return f"{{ uint8_t* _p = SH((uint32_t){addr(i['ops'][0])}); {store_regs(i['ops'][1], n, '_p', 'sh')} }}"


@form("LDL")
def f_ldl(i):
    n, s = width(i["mods"])
    return f"{{ uint8_t* _p = LOC((uint32_t){addr(i['ops'][1])}); {load_regs(i['ops'][0], n, s, '_p', 'loc')} }}"


@form("STL")
def f_stl(i):
    n, _ = width(i["mods"])
    return f"{{ uint8_t* _p = LOC((uint32_t){addr(i['ops'][0])}); {store_regs(i['ops'][1], n, '_p', 'loc')} }}"


@form("LDG")
def f_ldg(i):
    mods, ops = i["mods"], i["ops"]
    if "ENL2" in mods:
        # `LDG.E.ENL2.256 Rhi, Rlo, [a][, mask]` (`NV.SASS.Sem`): 32 bytes a lane, words 0-3 into Rlo's
        # quad and 4-7 into Rhi's; an immediate mask (bit k word k; all eight without one) leaves the
        # other words' registers unwritten.
        if "256" not in mods or len(ops) < 3:
            raise Lift(f"LDG {mods}")
        if len(ops) > 3 and ops[3]["k"] != "imm":
            raise Lift("LDG.ENL2 mask")
        mask = (ops[3]["v"] & 0xff) if len(ops) > 3 else 0xff
        if mask == 0 or any(o["k"] != "reg" or o["r"]["f"] != "r" for o in ops[:2]):
            raise Lift("LDG.ENL2 operands")
        words = []
        for quad, base in ((ops[1], 0), (ops[0], 4)):
            r = quad["r"]["i"]
            if r == 255:
                continue
            words += [(r + j, base + j) for j in range(4) if (mask >> (base + j)) & 1]
        loads = " ".join(f"const uint32_t _v{w} = ((const volatile uint32_t*)_p)[{w}];" for _, w in words)
        stores = " ".join(f"r[{r}] = _v{w};" for r, w in words)
        return f"{{ uint8_t* _p = G({addr(ops[2])}); {loads} {stores} }}"
    n, s = width(mods)
    return f"{{ uint8_t* _p = G({addr(ops[1])}); {load_regs(ops[0], n, s, '_p')} }}"


@form("LD")
def f_ld(i):
    # Generic: each lane's address resolved through the windows (`GEN`).
    n, s = width(i["mods"])
    return f"{{ uint8_t* _p = GEN({addr(i['ops'][1])}); {load_regs(i['ops'][0], n, s, '_p')} }}"


@form("ST")
def f_st(i):
    n, _ = width(i["mods"])
    return f"{{ uint8_t* _p = GEN({addr(i['ops'][0])}); {store_regs(i['ops'][1], n, '_p')} }}"


@form("QSPC")
def f_qspc(i):
    # `QSPC.E.{G|S|L|D} Pd, RZ, [addr]` (PTX `isspacep`): whether the generic address lies in the space's
    # window (Sem's "QSPC", `Exec.genericTarget`, as `GEN` resolves it: the shared window by its high
    # word, the thread's local window from its base in constant bank 0, global memory otherwise; D the
    # cluster's shared memory, the whole shared window).
    o, mods = i["ops"], i["mods"]
    sp = next((m for m in ("G", "S", "L", "D") if m in mods), None)
    if sp is None or o[1]["k"] != "reg" or o[1]["r"]["f"] != "r" or o[1]["r"]["i"] != 255:
        raise Lift("QSPC form")
    sh = "((uint32_t)(_a >> 32) == SWINHI)"
    loc = "(_lw != 0 && _a >= _lw && _a < _lw + (1ull << 24))"
    r = {"S": sh, "D": sh, "L": f"(!{sh} && {loc})", "G": f"(!{sh} && !{loc})"}[sp]
    return (f"{{ const uint64_t _a = (uint64_t)({addr(o[2])}); "
            f"const uint64_t _lw = U64(C32(LIFT_LOCALWIN), C32(LIFT_LOCALWIN + 4)); (void)_lw; "
            + wrP(o[0], r) + " }")


@form("STG")
def f_stg(i):
    mods, ops = i["mods"], i["ops"]
    if "ENL2" in mods:
        # `STG.E.ENL2.256 [a], Rlo, Rhi` (`NV.SASS.Sem`): 32 bytes a lane, words 0-3 from Rlo's quad and
        # 4-7 from Rhi's; a mask leaving words out is the simulator's refusal too.
        if "256" not in mods or len(ops) != 3 or any(o["k"] != "reg" or o["r"]["f"] != "r" for o in ops[1:]):
            raise Lift(f"STG {mods}")
        return (f"{{ uint8_t* _p = G({addr(ops[0])}); {store_regs(ops[1], 16, '_p')} "
                f"{store_regs(ops[2], 16, '(_p + 16)')} }}")
    n, _ = width(mods)
    return f"{{ uint8_t* _p = G({addr(ops[0])}); {store_regs(ops[1], n, '_p')} }}"


# Async

def ur_mem(o):
    if o["k"] != "mem" or not o["base"] or o["base"]["f"] != "ur" or o["wide"] or o["ureg"]:
        raise Lift("[URa+off] operand")
    return o["base"]["i"], o["off"]


@form("SYNCS")
def f_syncs(i):
    ops, mods = i["ops"], i["mods"]
    if "EXCH" in mods:
        r, off = ur_mem(ops[1])
        v = ops[2]["r"]["i"]
        return (f"if (lane == __ffs(__EXEC__) - 1) mbExch(ctx, UR({r}) + {off & 0xffffffff:#x}u, "
                f"U64(UR({v}), UR({v + 1})));")
    if "PHASECHK" in mods:
        # Polled plainly; once the phase has completed, read again with acquire (the copies that
        # completed it may have been written from other SMs: the work pool's helpers).
        # A warp whose wait is not over helps with its CTA's copies meanwhile (`helpCta`).
        # The warp's lanes see one answer, as the simulator's warp reads the word once: lanes that
        # independent thread scheduling runs apart may read it at different times, and the phase
        # completed for all if it did for any.
        return (f"{{ unsigned long long* _w = MB(ctx, (uint32_t){addr(ops[1])}); "
                f"const bool _d0 = (uint32_t)(*(volatile unsigned long long*)_w >> 63) != ({val(ops[2])} >> 31); "
                f"const bool _done = __any_sync(__EXEC__, _d0); "
                f"if (_done) (void)ldAcq(_w); "
                f"if (__all_sync(__EXEC__, !_done)) {{ TRACE_WAIT(_w, {val(ops[2])} >> 31); helpCta(ctx, warp, lane, __EXEC__); }} "
                + wrP(ops[0], "_done") + " }")
    if "ARRIVE" in mods:
        tx = f"{val(ops[2])}" if ops[2]["k"] == "reg" and ops[2]["r"]["i"] != 255 else "0u"
        drop = "true" if "OPTOUT" in mods else "false"
        if "A1T0" in mods:
            kind, n, t = 1, "1u", "0"
        elif "ART0" in mods:
            kind, n, t = 1, tx, "0"
        elif "A0T1" in mods:
            kind, n, t = 1, "0u", "1"
        elif "A0TR" in mods:
            kind, n, t = 1, "0u", f"(int64_t){tx}"
        elif "A0TX" in mods:
            kind, n, t = 2, "0u", f"(int64_t){tx}"
        else:
            kind, n, t = 1, "1u", f"(int64_t){tx}"
        dst = ops[0]
        s = (f"{{ __threadfence(); uint64_t _old = mbAtomic(MB(ctx, (uint32_t){addr(ops[1])}), {kind}, {n}, {t}, {drop}, &FAULT);")
        if dst["k"] == "reg" and dst["r"]["i"] != 255:
            s += " " + wr64(dst, "_old")
        return s + " }"
    if "CCTL" in mods and "IV" in mods:
        # `SYNCS.CCTL.IV` (`mbarrier.inval`): the word left as it was (`MBarrierWord.apply`); the
        # lifted kernel keeps its barriers in shared memory itself, so nothing is cached to drop.
        return ";"
    raise Lift(f"SYNCS {mods}")


# 5th-generation tensor cores (`NV.SASS.Async`): the MMA and the allocator run on the warp's
# lowest executing lane, as the simulator runs them once per warp; LDTM/STTM per thread.

def tmem_op(o):
    if o["k"] != "udesc" or o["kind"] != "tmem" or o["r"]["f"] != "ur":
        raise Lift("tmem operand")
    # `tmem[0x100]`: an address alone, its register URZ.
    if o["r"]["i"] == 255:
        return f"{o['off'] & 0xffffffff:#x}u"
    return f"(UR({o['r']['i']}) + {o['off'] & 0xffffffff:#x}u)"


@form("HMMA")
def f_hmma(i):
    # `mma.sync` into binary32 from f16, bf16 or tf32 (`hmma`): `Rd, Ra, Rb, Rc`.
    mods = i["mods"]
    k = {"16816": 16, "1688": 8, "1684": 4}.get(mods[0] if mods else "")
    ty = [m for m in mods[1:] if m != "F32"]
    t = ty[0] if ty else "F16"
    # The shapes: m16n8k16 and m16n8k8 of 16-bit inputs, m16n8k8 and m16n8k4 of TF32.
    if "F32" not in mods or len(ty) > 1 or k not in {"F16": (16, 8), "BF16": (16, 8), "TF32": (8, 4)}.get(t, ()):
        raise Lift(f"HMMA {'.'.join(mods)}")
    w, codec, man = {"F16": (16, "codecIeee(5, 10)", 10), "BF16": (16, "codecIeee(8, 7)", 7),
                     "TF32": (32, "codecPad(8, 10, 13)", 10)}[t]
    aw, bw = k * w // 64, k * w // 128
    o = i["ops"]
    if len(o) < 4 or any(x["k"] != "reg" or x["r"]["f"] != "r" for x in o[:4]):
        raise Lift("HMMA operands")
    reg = lambda x, j: "0u" if x["r"]["i"] == 255 else f"r[{x['r']['i'] + j}]"
    rd = o[0]["r"]["i"]
    out = "" if rd == 255 else " ".join(f"r[{rd + j}] = _d[{j}];" for j in range(4))
    return (f"{{ const uint32_t _a[{aw}] = {{{', '.join(reg(o[1], j) for j in range(aw))}}}; "
            f"const uint32_t _b[{bw}] = {{{', '.join(reg(o[2], j) for j in range(bw))}}}; "
            f"const uint32_t _c[4] = {{{', '.join(reg(o[3], j) for j in range(4))}}}; uint32_t _d[4]; "
            f"hmma<{k}, {aw}, {bw}>(ctx, mmaModel(SM, {str(t == 'TF32').lower()}), {w}, {codec}, {man}, "
            f"_a, _b, _c, _d, lane, __EXEC__); {out} }}")


@form("DMMA")
def f_dmma(i):
    # `DMMA.{884|8x8x4} Rd, Ra, Rb, Rc`: `mma.sync.m8n8k4` of binary64 (`Sem.decodeMma`, its PTX
    # fragments in order: A[g][t] a pair at Ra, B[t][g] at Rb, C[g][2t], C[g][2t+1] at Rc, for lane
    # 4g + t). Each element `((c + a0 b0) + a1 b1) + ...` by fused multiply-adds in order
    # (`NV.Num.dotF64`), A's row and B's column gathered by shuffles from the lanes holding them.
    mods = i["mods"]
    o = i["ops"]
    if len(o) < 4 or any(x["k"] != "reg" or x["r"]["f"] != "r" for x in o[:4]):
        raise Lift("DMMA operands")
    pair = lambda x, j: ("0.0" if x["r"]["i"] == 255 else
                         f"__hiloint2double((int)r[{x['r']['i'] + j + 1}], (int)r[{x['r']['i'] + j}])")
    rd = o[0]["r"]["i"]
    big = {"16x8x4": 4, "16x8x8": 8, "16x8x16": 16}.get(mods[0] if len(mods) == 1 else "")
    if big:
        # `DMMA.16x8x{4,8,16}` (sm_90's `mma.sync.m16n8kK` of binary64; `Sem.Matrix`'s m16 fragments, an element a
        # register pair): lane 4g + q holds A[g + 8(i % 2)][q + 4(i / 2)] at Ra + 2i (K/2 of them), B[q + 4i][g] at
        # Rb + 2i (K/4), and C, D[g + 8(i / 2)][2q + i % 2] at Rc, Rd + 2i (4). Each D element
        # `((c + a0 b0) + a1 b1) + ...` by fused multiply-adds in order of k (`NV.Num.dotF64`), A's elements of the
        # row from lane 4g + k % 4 (its index (i / 2) + 2(k / 4) the same for every lane), B's of the column from
        # lane 4(2q + i % 2) + k % 4.
        K = big
        na, nb = K // 2, K // 4
        loads = (f"double _A[{na}] = {{{', '.join(pair(o[1], 2 * j) for j in range(na))}}}; "
                 f"double _B[{nb}] = {{{', '.join(pair(o[2], 2 * j) for j in range(nb))}}}; "
                 f"double _D[4] = {{{', '.join(pair(o[3], 2 * j) for j in range(4))}}}; ")
        out = "" if rd == 255 else " ".join(
            f"{{ const uint64_t _e = (uint64_t)__double_as_longlong(_D[{j}]); r[{rd + 2 * j}] = (uint32_t)_e; "
            f"r[{rd + 2 * j + 1}] = (uint32_t)(_e >> 32); }}" for j in range(4))
        return (f"{{ {loads}const uint32_t _g = lane >> 2, _q = lane & 3u; "
                f"_Pragma(\"unroll\") for (int _e = 0; _e < 4; ++_e) {{ "
                f"_Pragma(\"unroll\") for (int _k = 0; _k < {K}; ++_k) {{ "
                f"const double _a = __shfl_sync(__EXEC__, _A[_e / 2 + 2 * (_k / 4)], (int)(_g * 4u + (uint32_t)(_k % 4))); "
                f"const double _b = __shfl_sync(__EXEC__, _B[_k / 4], (int)((2u * _q + (uint32_t)(_e % 2)) * 4u + (uint32_t)(_k % 4))); "
                f"_D[_e] = __fma_rn(_a, _b, _D[_e]); }} }} {out} }}")
    if mods not in (["884"], ["8x8x4"]):
        raise Lift(f"DMMA {'.'.join(mods)}")
    out = "" if rd == 255 else (f"r[{rd}] = (uint32_t)_e0; r[{rd + 1}] = (uint32_t)(_e0 >> 32); "
                                f"r[{rd + 2}] = (uint32_t)_e1; r[{rd + 3}] = (uint32_t)(_e1 >> 32);")
    return (f"{{ const double _a = {pair(o[1], 0)}, _b = {pair(o[2], 0)}; double _d0 = {pair(o[3], 0)}, "
            f"_d1 = {pair(o[3], 2)}; const uint32_t _g = lane >> 2, _t = lane & 3u; "
            f"for (uint32_t _k = 0; _k < 4u; ++_k) {{ const double _ak = __shfl_sync(__EXEC__, _a, (int)(_g * 4u + _k)); "
            f"_d0 = __fma_rn(_ak, __shfl_sync(__EXEC__, _b, (int)(2u * _t * 4u + _k)), _d0); "
            f"_d1 = __fma_rn(_ak, __shfl_sync(__EXEC__, _b, (int)((2u * _t + 1u) * 4u + _k)), _d1); }} "
            f"const uint64_t _e0 = (uint64_t)__double_as_longlong(_d0), _e1 = (uint64_t)__double_as_longlong(_d1); "
            f"{out} }}")


@form("IMMA")
def f_imma(i):
    # `mma.sync` of 8- or 4-bit integers into s32 (`IMMA.{16816|16832|16864}.ta.tb[.SAT] Rd, Ra, Rb,
    # Rc`): exact (`.SAT` clamps to s32), so the hardware's own `mma.sync` gives the simulator's
    # result; the operands are the PTX fragments in order (`Sem.decodeMma`).
    mods = i["mods"]
    shape = {"16816": 16, "16832": 32, "16864": 64}.get(mods[0] if mods else "")
    tys = [m for m in mods[1:] if m != "SAT"]
    bits = {"S8": 8, "U8": 8, "S4": 4, "U4": 4}
    if shape is None or len(tys) != 2 or any(t not in bits for t in tys) or bits[tys[0]] != bits[tys[1]] \
            or shape * bits[tys[0]] not in (128, 256):
        raise Lift(f"IMMA {'.'.join(mods)}")
    aw, bw = shape * bits[tys[0]] // 64, shape * bits[tys[0]] // 128
    o = i["ops"]
    if len(o) < 4 or any(x["k"] != "reg" or x["r"]["f"] != "r" for x in o[:4]):
        raise Lift("IMMA operands")
    reg = lambda x, j: "0u" if x["r"]["i"] == 255 else f"r[{x['r']['i'] + j}]"
    sat = ".satfinite" if "SAT" in mods else ""
    ta, tb = (t.lower() for t in tys)
    n = 4 + aw + bw
    lst = lambda lo, cnt: "{" + ", ".join(f"%{lo + j}" for j in range(cnt)) + "}"
    asm = (f"mma.sync.aligned.m16n8k{shape}.row.col{sat}.s32.{ta}.{tb}.s32 {lst(0, 4)}, {lst(4, aw)}, "
           f"{lst(4 + aw, bw)}, {lst(4 + aw + bw, 4)};")
    ins = ", ".join([f'"r"({reg(o[1], j)})' for j in range(aw)] + [f'"r"({reg(o[2], j)})' for j in range(bw)] +
                    [f'"r"({reg(o[3], j)})' for j in range(4)])
    rd = o[0]["r"]["i"]
    out = "" if rd == 255 else " ".join(f"r[{rd + j}] = _d[{j}];" for j in range(4))
    return (f"{{ uint32_t _d[4]; asm volatile(\"{asm}\" : \"=r\"(_d[0]), \"=r\"(_d[1]), \"=r\"(_d[2]), "
            f"\"=r\"(_d[3]) : {ins}); {out} }}")


@form("LDSM", "STSM")
def f_ldsm(i):
    # `ldmatrix`/`stmatrix` of 16-bit elements, 8 x 8 matrices (`MatMove`), by the whole warp: lane
    # 8j + i gives row i of matrix j (16 bytes); lane t's register j is row 8j + t/4's elements
    # 2(t%4) and 2(t%4) + 1, or, transposed (`MT88`), element t/4 of rows 8j + 2(t%4) and
    # 8j + 2(t%4) + 1. Each row's address is read from its lane by shuffle.
    mods = i["mods"]
    trans = "MT88" in mods
    num = 4 if "4" in mods else 2 if "2" in mods else 1
    if "16" not in mods or not (trans or "M88" in mods) or \
            any(m not in ("16", "M88", "MT88", "2", "4") for m in mods):
        raise Lift(f"{i['op']} {'.'.join(mods)}")
    load = i["op"] == "LDSM"
    ao, ro = (i["ops"][1], i["ops"][0]) if load else (i["ops"][0], i["ops"][1])
    if ro["k"] != "reg" or ro["r"]["f"] != "r":
        raise Lift(f"{i['op']} register")
    d = ro["r"]["i"]
    src = lambda j: "0u" if d == 255 else f"r[{d + j}]"

    def row(lane_expr):
        # The row's shared address, in the CTA's own window (`ldmatrix` is not cluster-wide): its offset
        # under the CTA's own rank (`sharedAt` takes a rank of 0 for rank 0's window, so a bare offset
        # wrote a cluster's every CTA's tiles into rank 0's).
        return f"((__shfl_sync(0xffffffffu, _a, {lane_expr}) & 0xffffffu) | (ctx.clusterRank << 24))"

    body = []
    for j in range(num):
        if not trans:
            p = f"SH({row(f'{8 * j}u + lane / 4')} + 4u * (lane % 4))"
            body.append(f'_v[{j}] = LD_SH(uint32_t, "b32", {p});' if load else f'ST_SH("b32", {p}, {src(j)});')
            continue
        for e in range(2):
            p = f"SH({row(f'{8 * j + e}u + 2u * (lane % 4)')} + 2u * (lane / 4))"
            body.append(f'_v[{j}] |= LD_SH(uint32_t, "u16", {p}) << {16 * e};' if load
                        else f'ST_SH("b16", {p}, {src(j)} >> {16 * e});')
    decl = ""
    if load:
        decl = f"uint32_t _v[{num}] = {{{', '.join('0u' for _ in range(num))}}}; "
        if d != 255:
            body.append(" ".join(f"r[{d + j}] = _v[{j}];" for j in range(num)))
    return (f"{{ if (__EXEC__ != 0xffffffffu) atomicOr(&FAULT, 32u); else {{ "
            f"const uint32_t _a = (uint32_t){addr(ao)}; {decl}{' '.join(body)} }} }}")


@form("UTCHMMA", "UTCQMMA", "UTCIMMA", "UTCOMMA")
def f_utchmma(i):
    ops, mods = i["ops"], i["mods"]
    # The kind: `.kind::f16` (and tf32), `::f8f6f4`, `::i8`; with scale factors `::mxf8f6f4` (UTCQMMA,
    # one factor a row) or `::mxf4`/`::mxf4nvf4` (UTCOMMA, two a row, four with `.4X`) (`utcmma`).
    kind = {"UTCHMMA": 0, "UTCQMMA": 1, "UTCIMMA": 2, "UTCOMMA": 4}[i["op"]]
    # `.BLOCK16`: sm_103a's name for `.4X`.
    mods = ["4X" if m == "BLOCK16" else m for m in mods]
    if [m for m in mods if m not in ("2CTA", "WS", "4X")] or ("4X" in mods and i["op"] != "UTCOMMA"):
        raise Lift(f"{i['op']} {mods}")
    ws = "WS" in mods
    # `.WS`'s collector-buffer hints on B (`.B_KEEP`, ...) change no result.
    # A from shared memory (a descriptor) or tensor memory (`aTmem`).
    a_tmem = ops[0]["k"] == "udesc" and ops[0].get("kind") == "tmem"
    if (ops[0]["k"] != "gdesc" and not a_tmem) or ops[1]["k"] != "gdesc" or (ops[0].get("mods") and not a_tmem) or \
            (ops[1].get("mods") and not ws):
        raise Lift(f"{i['op']} operands A and B")
    b = ops[1]["r"]["i"]
    da = "0ull" if a_tmem else f"U64(UR({ops[0]['r']['i']}), UR({ops[0]['r']['i'] + 1}))"
    a_at = tmem_op(ops[0]) if a_tmem else "NONE"
    d = tmem_op(ops[2])
    if ops[3]["k"] != "udesc" or ops[4]["k"] != "udesc" or ops[4]["kind"] != "idesc":
        raise Lift(f"{i['op']} operands")
    idx = ops[4]["r"]["i"]
    rest = ops[5:]
    # A block-scaled MMA's factors: A's at `URs`, B's at `URs+1` (each plus the offset).
    sfa = sfb = "NONE"
    vec = 0
    if rest and rest[0]["k"] == "udesc":
        if rest[0].get("kind") != "tmem" or rest[0]["r"]["f"] != "ur" or kind not in (1, 4):
            raise Lift(f"{i['op']} scale-factor operand")
        u, off = rest[0]["r"]["i"], rest[0]["off"] & 0xffffffff
        sfa, sfb = f"(UR({u}) + {off:#x}u)", f"(UR({u + 1}) + {off:#x}u)"
        kind, vec = (3, 1) if kind == 1 else (4, 4 if "4X" in mods else 2)
        rest = rest[1:]
    elif kind == 4:
        raise Lift("UTCOMMA without scale factors")
    # `.WS`'s zero-column mask: a pair of uniform registers before enable-input-d.
    mask = "0ull"
    if ws and rest and rest[0]["k"] == "reg" and rest[0]["r"]["f"] == "ur":
        m = rest[0]["r"]["i"]
        mask = "0ull" if m == 255 else f"U64(UR({m}), UR({m + 1}))"
        rest = rest[1:]
    acc = pred(rest[0]) if rest else "true"
    pair = "true" if "2CTA" in mods else "false"
    # The fourth operand: sparse A's metadata (`tcgen05.mma.sp`), or 0.
    meta = "0u" if ops[3]["r"]["i"] == 255 else tmem_op(ops[3])
    return (f"if (lane == __ffs(__EXEC__) - 1) "
            f"utcmma(ctx, {da}, U64(UR({b}), UR({b + 1})), {d}, UR({idx}), {acc}, {pair}, "
            f"lane, warp, {str(ws).lower()}, {mask}, {meta}, {kind}u, {a_at}, {sfa}, {sfb}, {vec}u);")


@form("UTCCP")
def f_utccp(i):
    # `UTCCP.T.S[.shape][.U6x16P32|.U4x16P64][.2CTA] tmem[URd], gdesc[URs]` (`utccp`, `NV.SASS.Async`).
    mods = i["mods"]
    shapes = {"4dp256bit": 1, "128dp128bit": 2, "2x64dp128bit_lw02_lw13": 3, "2x64dp128bit_lw01_lw23": 4,
              "4x32dp128bit": 5}
    known = {"T", "S", "2CTA", "U6x16P32", "U4x16P64", *shapes}
    if not ("T" in mods and "S" in mods) or [m for m in mods if m not in known]:
        raise Lift(f"UTCCP {mods}")
    shape = next((v for m, v in shapes.items() if m in mods), 0)
    unpack = 1 if "U6x16P32" in mods else 2 if "U4x16P64" in mods else 0
    ops = i["ops"]
    if ops[1]["k"] != "gdesc" or ops[1].get("mods"):
        raise Lift("UTCCP source")
    s = ops[1]["r"]["i"]
    return (f"if (lane == __ffs(__EXEC__) - 1) utccp(ctx, {tmem_op(ops[0])}, U64(UR({s}), UR({s + 1})), {shape}u, "
            f"{unpack}u, {'true' if '2CTA' in mods else 'false'});")


@form("UTCSHIFT")
def f_utcshift(i):
    # `UTCSHIFT.DOWN[.2CTA] tmem[URd]` (`utcshift`, `NV.SASS.Async`).
    mods = i["mods"]
    if "DOWN" not in mods or [m for m in mods if m not in ("DOWN", "2CTA")]:
        raise Lift(f"UTCSHIFT {mods}")
    return (f"if (lane == __ffs(__EXEC__) - 1) utcshift(ctx, {tmem_op(i['ops'][0])}, "
            f"{'true' if '2CTA' in mods else 'false'});")


@form("UTCBAR")
def f_utcbar(i):
    # The warp's MMAs completed when they issued: the arrive-on at once (`utcbar`), on each CTA the
    # mask names with `.MULTICAST`.
    ops, mods = i["ops"], i["mods"]
    a, off = ur_mem(ops[0])
    at = f"(UR({a}) + {off & 0xffffffff:#x}u)"
    arrive = "mbAtomic(MB(ctx, {}), 1, 1u, 0, false, &FAULT)"
    if "MULTICAST" in mods:
        m = ops[2]["r"]["i"]
        body = (f"for (uint32_t _k = 0; _k < 16; ++_k) if ((UR({m}) >> _k) & 1u) "
                + arrive.format(f"(_k << 24) | ({at} & 0xffffffu)") + ";")
    else:
        body = arrive.format(at) + ";"
    return f"if (lane == __ffs(__EXEC__) - 1) {{ __threadfence(); {body} }}"


@form("UTCATOMSWS")
def f_utcatomsws(i):
    ops, mods = i["ops"], i["mods"]
    if "FIND_AND_SET" in mods:
        pd, ud, un = ops[0]["r"]["i"], ops[1]["r"]["i"], ops[2]["r"]["i"]
        return (f"{{ int _g = 0; if (lane == __ffs(__EXEC__) - 1) _g = tmemAlloc(ctx, UR({un})); "
                f"_g = __shfl_sync(__EXEC__, _g, __ffs(__EXEC__) - 1); "
                f"UPW({pd}, _g >= 0); if (_g >= 0) URW({ud}, (uint32_t)_g); }}")
    if "AND" in mods:
        ud, um = ops[0]["r"]["i"], ops[1]["r"]["i"]
        w = f"URW({ud}, _o);" if ud != 255 else ""
        return (f"{{ uint32_t _o = 0; if (lane == __ffs(__EXEC__) - 1) _o = tmemFree(ctx, UR({um})); "
                f"_o = __shfl_sync(__EXEC__, _o, __ffs(__EXEC__) - 1); {w} }}")
    raise Lift(f"UTCATOMSWS {mods}")


@form("UVIRTCOUNT")
def f_uvirtcount(i):
    # `tcgen05.relinquish_alloc_permit`: no permits in the model.
    return ""


def tmem_form(mods):
    shape, half = 0, None
    for m, sh in (("16dp64bit", 1), ("16dp128bit", 2), ("16dp256bit", 3), ("16dp32bit_t0_t15", 4), ("16dp32bit_t16_t31", 4)):
        if m in mods:
            shape = sh
            half = m if sh == 4 else None
    num = next((int(m[1:]) for m in mods if m.startswith("x") and m[1:].isdigit()), 1)
    pack = "PACK16BIT" in mods or "EXPAND16BIT" in mods
    regs = {0: 1, 1: 1, 2: 2, 3: 4, 4: 1}[shape] * num
    return shape, half, regs, pack


@form("LDTM", "STTM")
def f_ldtm(i):
    ops, mods = i["ops"], i["mods"]
    ld = i["op"] == "LDTM"
    shape, half, regs, pack = tmem_form(mods)
    t, rg = (ops[1], ops[0]) if ld else (ops[0], ops[1])
    base = rg["r"]["i"]
    # `.16x32bx2`'s two instructions move one half of the warp's threads each.
    who = {None: "true", "16dp32bit_t0_t15": "lane < 16u", "16dp32bit_t16_t31": "lane >= 16u"}[half]
    # `RZ` (255): a store's words are zeros, a load's are dropped.
    regs_c = ", ".join("0u" if base == 255 else f"r[{base + j}]" for j in range(regs))
    if ld:
        back = "" if base == 255 else " ".join(f"r[{base + j}] = _r[{j}];" for j in range(regs))
        return (f"if ({who}) {{ uint32_t _r[{regs}] = {{{regs_c}}}; tmemMove(ctx, true, {shape}, {regs}u, {str(pack).lower()}, "
                f"{tmem_op(t)}, warp, lane, _r); {back} }}")
    return (f"if ({who}) {{ uint32_t _r[{regs}] = {{{regs_c}}}; tmemMove(ctx, false, {shape}, {regs}u, {str(pack).lower()}, "
            f"{tmem_op(t)}, warp, lane, _r); }}")


@form("STAS")
def f_stas(i):
    # `NV.SASS.Async.stas`: each lane's words into the cluster shared address in Ra, then a
    # complete-tx of their bytes on the mbarrier at Ra+1.
    ops, mods = i["ops"], i["mods"]
    o = ops[0]
    if o["k"] != "mem" or not o["base"] or o["base"]["f"] != "r" or not o["wide"] or o["ureg"]:
        raise Lift("STAS address")
    ra = o["base"]["i"]
    rb = ops[1]["r"]["i"]
    words = 4 if "128" in mods else 2 if "64" in mods else 1
    st = " ".join(f"_d[{j}] = r[{rb + j}];" for j in range(words))
    return (f"{{ uint32_t* _d = (uint32_t*)sharedAt(ctx, r[{ra}] + {o['off'] & 0xffffffff:#x}u); {st} __threadfence(); "
            f"mbAtomic(MB(ctx, r[{ra + 1}]), 2, 0, {4 * words}, false, &FAULT); }}")


@form("UTMALDG", "UTMASTG")
def f_utma(i):
    ops, mods = i["ops"], i["mods"]
    a, _ = ur_mem(ops[0])
    b, _ = ur_mem(ops[1])
    dims = next(int(m[:-1]) for m in mods if m.endswith("D") and m[:-1].isdigit())
    load = i["op"] == "UTMALDG"
    multicast = load and "MULTICAST" in mods
    rows4 = "GATHER4" if load else "SCATTER4"
    four = rows4 in mods
    # `.2CTA` (a CTA pair's load): its completion to the pair member the mbarrier's rank names (`utma`).
    paired = load and "2CTA" in mods
    extra = [m for m in mods if not (m.endswith("D") and m[:-1].isdigit()) and not (multicast and m == "MULTICAST")
             and not (four and m == rows4) and not (paired and m == "2CTA")]
    if extra:
        raise Lift(f"{i['op']} modifiers {extra}")
    c0 = a + 2 if load else a + 1
    if four:
        # `.GATHER4` / `.SCATTER4` (`TensorMap.gather4`): the column then four rows, each row a
        # one-row box at `max(row bytes, the swizzle's span)` past the one before.
        if multicast:
            raise Lift("multicast gather4")
        call = (f"tmaLoad(ctx, _m, _c, _s, UR({a + 1}), 0u, lane, warp)" if load
                else "tmaStore(ctx, _m, _c, _s, lane, warp)")
        return (f"if (lane == __ffs(__EXEC__) - 1) {{ TensorMapView _m = mapAt(ctx, U64(UR({b}), UR({b + 1}))); "
                f"const uint32_t _p = boxShape(_m).pitch; "
                f"for (int _j = 0; _j < 4; ++_j) {{ int32_t _c[5] = {{(int32_t)UR({c0}), (int32_t)UR({c0 + 1} + _j), 0, 0, 0}}; "
                f"const uint32_t _s = UR({a}) + _j * _p; {call}; }} }}")
    coords = ", ".join(f"(int32_t)UR({c0 + j})" for j in range(dims))
    if multicast:
        # `.MULTICAST`: the box into each cluster CTA the mask (the third operand's high half)
        # names, at the same shared offset, and its mbarrier at the same offset signalled.
        mreg = i["ops"][2]["r"]["i"]
        flags = "0x30000u" if paired else "0x10000u"
        call = f"tmaLoad(ctx, _m, _c, UR({a}), UR({a + 1}), {flags} | (UR({mreg}) >> 16), lane, warp)"
    else:
        call = (f"tmaLoad(ctx, _m, _c, UR({a}), UR({a + 1}), 0u, lane, warp)" if load
                else f"tmaStore(ctx, _m, _c, UR({a}), lane, warp)")
    return (f"if (lane == __ffs(__EXEC__) - 1) {{ int32_t _c[5] = {{{coords}}}; "
            f"TensorMapView _m = mapAt(ctx, U64(UR({b}), UR({b + 1}))); {call}; }}")


@form("UGETNEXTWORKID")
def f_getnextworkid(i):
    # `UGETNEXTWORKID.{SELFCAST|BROADCAST} [URr], [URm]` (`getNextWorkId`, `NV.SASS.Async`).
    mods = i["mods"]
    if mods not in (["SELFCAST"], ["BROADCAST"], []):
        raise Lift(f"UGETNEXTWORKID {mods}")
    r, ro = ur_mem(i["ops"][0])
    m, mo = ur_mem(i["ops"][1])
    return (f"if (lane == __ffs(__EXEC__) - 1) getNextWorkId(ctx, UR({r}) + {ro & 0xffffffff:#x}u, "
            f"UR({m}) + {mo & 0xffffffff:#x}u, {'true' if mods == ['BROADCAST'] else 'false'});")


@form("UTMAREDG")
def f_utmaredg(i):
    # `UTMAREDG.nD.op [URa], [URb]` (cp.reduce.async.bulk.tensor): `UTMASTG`'s operands, each element of
    # the box reduced into the tensor (`tmaRed`; Async's `utma`).
    ops, mods = i["ops"], i["mods"]
    a, _ = ur_mem(ops[0])
    b, _ = ur_mem(ops[1])
    names = ["ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR"]
    dims = next((int(m[:-1]) for m in mods if m.endswith("D") and m[:-1].isdigit()), None)
    opn = next((k for k, m in enumerate(names) if m in mods), None)
    extra = [m for m in mods if not (m.endswith("D") and m[:-1].isdigit()) and m not in names]
    if dims is None or opn is None or extra:
        raise Lift(f"UTMAREDG {mods}")
    coords = ", ".join(f"(int32_t)UR({a + 1 + j})" for j in range(dims))
    return (f"if (lane == __ffs(__EXEC__) - 1) {{ int32_t _c[5] = {{{coords}}}; "
            f"TensorMapView _m = mapAt(ctx, U64(UR({b}), UR({b + 1}))); tmaRed(ctx, _m, _c, UR({a}), {opn}); }}")


@form("HGMMA", "QGMMA", "IGMMA")
def f_hgmma(i):
    ops, mods = i["ops"], i["mods"]
    shape = mods[0].split("x")
    # The input types and K: f16, bf16 (16), tf32 (8) into f32; E4M3, E5M2 (32) into f32; s8, u8
    # (32) into s32.
    tys = {("HGMMA", "F32"): ("F16", "F16", "16"), ("HGMMA", "F32", "BF16"): ("BF16", "BF16", "16"),
           ("HGMMA", "F32", "TF32"): ("TF32", "TF32", "8")}
    for a in ("E4M3", "E5M2"):
        for b in ("E4M3", "E5M2"):
            tys[("QGMMA", "F32", a, b)] = (a, b, "32")
    for a in ("S8", "U8"):
        for b in ("S8", "U8"):
            tys[("IGMMA", a, b)] = (a, b, "32")
    key = (i["op"], *mods[1:])
    if shape[0] != "64" or key not in tys or shape[2] != tys[key][2]:
        raise Lift(f"{i['op']} {mods}")
    n = int(shape[1])
    d = ops[0]["r"]["i"]
    # A from registers (the RS form): the descriptor operand after it.
    rs = ops[1]["k"] == "reg"
    if rs and (i["op"] != "HGMMA" or tys[key][0] not in ("F16", "BF16", "TF32")):
        raise Lift(f"{i['op']} with A from registers")
    g = ops[2 if rs else 1]
    if g["k"] != "gdesc":
        raise Lift(f"{i['op']} operands")
    u = g["r"]["i"]
    dm = g["mods"]
    c = ops[3 if rs else 2]
    creg = c["k"] == "reg" and c["r"]["i"] != 255
    pi = 4 if rs else 3
    pr = pred(ops[pi]) if len(ops) > pi and is_pred(ops[pi]) else "true"
    scale = f"({'true' if creg else 'false'} && {pr})"
    if creg and c["r"]["i"] != d:
        raise Lift(f"{i['op']} accumulating from another register range")
    ty, tyb, _ = tys[key]
    if rs:
        ar = ops[1]["r"]["i"]
        areg = ", ".join(f"r[{ar + k}]" for k in range(4))
        load = " ".join(f"_acc[{k}] = r[{d + k}];" for k in range(n // 2))
        store = " ".join(f"r[{d + k}] = _acc[{k}];" for k in range(n // 2))
        return (f"{{ uint32_t _acc[{n // 2}]; const uint32_t _a[4] = {{{areg}}}; {load} hgmmaRS<{n}>(ctx, {ty}, _a, "
                f"U64(UR({u + 2}), UR({u + 3})), {'false' if 'tnspB' in dm else 'true'}, "
                f"{'true' if ops[1].get('neg') else 'false'}, {'true' if 'negB' in dm else 'false'}, {scale}, _acc, "
                f"lane, warp, __EXEC__); {store} }}")
    words = n // 2
    load = " ".join(f"_acc[{k}] = r[{d + k}];" for k in range(words))
    store = " ".join(f"r[{d + k}] = _acc[{k}];" for k in range(words))
    return (f"{{ uint32_t _acc[{words}]; {load} hgmma<{n}>(ctx, {ty}, U64(UR({u}), UR({u + 1})), "
            f"U64(UR({u + 2}), UR({u + 3})), {'false' if 'tnspA' in dm else 'true'}, "
            f"{'false' if 'tnspB' in dm else 'true'}, {'true' if 'negA' in dm else 'false'}, "
            f"{'true' if 'negB' in dm else 'false'}, {scale}, _acc, lane, warp, __EXEC__, {tyb}); {store} }}")


# ---------------------------------------------------------------------------------------------

# With `.E` a global, generic or local address register is a 64-bit pair even where the listing omits
# `.64` (`STG.E [R42], R31`, `ATOMG.E.CAS … [R8+0x4]`): Sem's `wideE`.
WIDE_E = ("LDG", "STG", "LD", "ST", "LDL", "STL", "LDGMC", "QSPC", "ATOMG", "ATOM", "RED", "REDG")


def wide_e(i):
    if "E" not in i["mods"] or i["op"] not in WIDE_E:
        return i
    ops = [dict(o, wide=True) if o["k"] == "mem" and o["base"] and o["base"]["f"] == "r" else o for o in i["ops"]]
    return dict(i, ops=ops)


# The integer, logic and compare forms (`NV.SASS.Rule`): the simulator's own cases as C, printed by
# `lake exe lift-rules` into rules.json. An instruction one of them fits takes it; others take their form here.
RULES = {}
for _r in json.loads((Path(__file__).parent / "rules.json").read_text()):
    RULES[_r["op"]] = _r["cases"]
    if _r["uniform"]:
        RULES["U" + _r["op"]] = _r["cases"]


def guard_holds(i, g):
    """`Rule.Guard.holds`."""
    ops, mods, k = i["ops"], i["mods"], g["g"]
    o = ops[g["n"]] if "n" in g and g["n"] < len(ops) else None
    if k == "preds":
        return nP(ops, g["from"]) == g["count"]
    if k == "isPred":
        return (o is not None and is_pred(o)) == g["yes"]
    if k == "neg":
        neg = o is not None and ((o["k"] == "reg" and o["neg"] and not o["not"]) or o["k"] == "neg")
        return neg == g["yes"]
    if k == "inv":
        inv = o is not None and ((o["k"] == "reg" and o["not"]) or o["k"] == "not")
        return inv == g["yes"]
    if k == "isReg":
        return (o is not None and o["k"] == "reg" and o["r"]["f"] in ("r", "ur")) == g["yes"]
    if k == "pt":
        return (o is not None and o["k"] == "reg" and o["r"]["f"] in ("p", "up") and o["r"]["i"] == 7
                and o["not"] == g["negated"])
    if k == "imm":
        return o is not None and o["k"] == "imm" and o["v"] == g["v"]
    if k == "operands":
        return len(ops) == g["n"]
    if k == "modAny":
        return any(m in mods for m in g["names"])
    if k == "mod0In":
        return (mods[0] if mods else "") in g["names"]
    if k == "noMods":
        return not mods
    if k == "modsIn":
        return [m for m in mods if m in g["names"]] == g["seq"]
    if k == "modAt":
        return g["k"] < len(mods) and mods[g["k"]] == g["name"]
    raise Lift(f"rule guard {k}")


PLACE = re.compile(r"\{(s|t|hi|pair|wide|p|pr|low|f|h2|d|mod|mod0):([^}]*)\}")


def rule_c(i, e):
    """A case's C expression with the instruction's operands and modifier tests filled in."""
    ops, mods = i["ops"], i["mods"]

    def fill(m):
        k, a = m.group(1), m.group(2)
        if k == "mod":
            return "true" if any(x in mods for x in a.split(",")) else "false"
        if k == "mod0":
            return "true" if mods and mods[0] == a else "false"
        if k == "pr":
            flag = (lambda b: f"UP({b})") if i["op"].startswith("U") else (lambda b: f"p[{b}]")
            return "(" + " | ".join(f"({flag(b)} ? {1 << b}u : 0u)" for b in range(7)) + ")"
        if k == "low":
            n, w = (int(x) for x in a.split(":"))
            return f"U64({low(ops[n], 32)}, {hi(ops[n])})" if w == 64 else low(ops[n], w)
        if int(a) >= len(ops):
            # An operand the instruction lacks, read only under a modifier it lacks (`.X`'s carry in): the
            # simulator never reads it, and the C never takes the branch.
            return "false" if k == "p" else "0u"
        o = ops[int(a)]
        return {"s": val, "t": valN, "hi": hi, "pair": val64, "wide": val64w, "p": pred, "f": fsrc, "h2": hpair,
                "d": lambda x: f"(uint64_t)__double_as_longlong({dsrc(x)})"}[k](o)
    return PLACE.sub(fill, e)


def rule_form(i):
    """The rule's case that fits the instruction, as C; None where no case fits."""
    cases = RULES.get(i["op"])
    if cases is None:
        return None
    for c in cases:
        if (all(m in i["mods"] for m in c["need"]) and not any(m in i["mods"] for m in c["forbid"])
                and all(guard_holds(i, g) for g in c["guards"])):
            s = [f"{v['t']} _v{k} = {rule_c(i, v['e'])};" for k, v in enumerate(c["lets"])]
            for o in c["outs"]:
                e = rule_c(i, o["e"])
                if o["k"] == "preds":
                    s.append(f"{{ const uint32_t _pm = {rule_c(i, o['m'])}, _pb = {e}; "
                             + " ".join(f"if ((_pm >> {b}) & 1u) p[{b}] = ((_pb >> {b}) & 1u) != 0u;" for b in range(7)) + " }")
                    continue
                d = i["ops"][o["o"]]
                s.append(wr(d, f"(uint32_t)({e})") if o["k"] == "r" else
                         wr64(d, f"(uint64_t)({e})") if o["k"] == "r64" else wrP(d, f"(({e}) != 0u)"))
            return "{ " + " ".join(s) + " }"
    return None


# The lanes the instruction being emitted waits for, when a form makes it wait for other lanes of its warp (a warp or
# CTA barrier, a convergence barrier), and the convergence barrier whose broken-out lanes leave that wait (index + 1,
# else 0): the form says so (`waits_for`), and in chunks the wait is a rendezvous (`print_chunked`).
WAIT = None


def waits_for(mask, nbar=0, gbar=0):
    global WAIT
    WAIT = (mask, nbar, gbar)


def emit(i):
    global WAIT
    WAIT = None
    i = wide_e(i)
    fn = H.get(i["op"])
    if fn is None and i["op"] not in RULES:
        raise Lift(f"opcode {i['op']}{''.join('.' + m for m in i['mods'])} at {i['pc']:#x}")
    i = dict(i, ops=[whole(o) for o in i["ops"]])
    try:
        body = rule_form(i)
        if body is None:
            if fn is None:
                raise Lift("no rule case fits")
            body = fn(i)
    except Lift as e:
        raise Lift(f"{i['op']}{''.join('.' + m for m in i['mods'])} at {i['pc']:#x}: {e}")
    except (KeyError, IndexError, StopIteration) as e:
        raise Lift(f"{i['op']}{''.join('.' + m for m in i['mods'])} at {i['pc']:#x}: form ({e!r})")
    g = i["guard"]
    # Control transfers take their guard themselves (`split`).
    if g and body and i["op"] not in ("BRA", "EXIT", "CALL", "RET"):
        o = {"k": "reg", "r": g["r"], "not": g["not"], "neg": False, "abs": False, "sfx": []}
        if "__EXEC__" in body:
            # The executing lanes: those of the lanes together here whose guard holds.
            body = (f"{{ const bool _gd = {pred(o)}; const uint32_t _ex = __ballot_sync(act, _gd); "
                    f"if (_gd) {{ {body.replace('__EXEC__', '_ex')} }} }}")
        else:
            body = f"if ({pred(o)}) {{ {body} }}"
    return body.replace("__EXEC__", "act")


# Where lanes a forward branch split meet again. The simulator runs a warp's lanes at its lowest
# pc first, all of those at it together (`NV.SASS.Warp`), so lanes a forward branch sent ahead wait
# at its target for the others, which run on to it, and go on with them as one; ptxas marks no such
# join when it takes the branch as uniform (`@!P0 BRA.U` over an elected lane's block, Mosaic GPU's
# kernels), and the host GPU ran the two sets apart past it: a whole-warp `ldmatrix` there found
# half the warp (`FAULT` 32, dew_tgmm in test_gpu_training). Where every path on from the branch
# reaches its target forward, waiting for nothing and leaving no lane behind, the lifted kernel
# keeps the warp's lanes at the branch (`_jn<pc>`) and rejoins them at the target.
JOIN_STOPS = {"EXIT", "RET", "CALL", "BRX", "JMX", "KILL", "BPT", "BAR", "BREAK", "BMOV", "WARPSYNC",
              "ENDCOLLECTIVE", "NANOSLEEP", "UCGABAR_ARV", "UCGABAR_WAIT", "WARPGROUP"}


def lane_split(i):
    """Whether branch `i` may send a warp's lanes apart: a per-lane predicate (not `PT`) chooses it."""
    if i["op"] != "BRA" or {"DIV", "ANY"} & set(i["mods"]):
        return False
    g = i["guard"]
    per_lane = lambda r: r["f"] == "p" and r["i"] != 7
    return bool(g and per_lane(g["r"])) or any(is_pred(o) and per_lane(o["r"]) for o in i["ops"])


def rejoins(prog, at, bodies, k):
    """Whether every path from branch `prog[k]`'s next instruction reaches its target forward, within
    the instructions between them, waiting at no barrier (the lanes sent ahead wait at the target)
    and leaving none behind (no exit, no call, no loop, a convergence barrier only its own)."""
    s, t = prog[k]["pc"], prog[k]["ops"][-1]["pc"]
    seen, todo, opened, closed = set(), [k + 1], set(), set()
    while todo:
        j = todo.pop()
        if j >= len(prog):
            return False
        i = prog[j]
        pc = i["pc"]
        if pc == t or j in seen:
            continue
        if not s < pc < t:
            return False
        seen.add(j)
        op, body = i["op"], bodies[pc]
        if op == "BRA":
            o = i["ops"][-1]
            if o["k"] != "target" or o["pc"] <= pc or o["pc"] not in at or "DIV" in i["mods"]:
                return False
            todo.append(at[o["pc"]])
            if i["guard"] or any(is_pred(x) for x in i["ops"]):
                todo.append(j + 1)
            continue
        if op == "BSSY":
            opened.add(i["ops"][0]["r"]["i"])
        elif op == "BSYNC":
            closed.add(i["ops"][0]["r"]["i"])
        elif op in JOIN_STOPS or (op == "SYNCS" and "PHASECHK" in i["mods"]) or \
                any(w in body for w in ("__syncwarp", "barrier", "helpCta", "LIFT_EXIT", "goto ", "Wait")):
            return False
        todo.append(j + 1)
    return closed <= opened


def joins(prog, bodies):
    """The forward branches whose lanes rejoin at their targets (`rejoins`): target pc to branch pcs."""
    at = {i["pc"]: k for k, i in enumerate(prog)}
    out = {}
    for k, i in enumerate(prog):
        o = i["ops"][-1] if i["ops"] else None
        if lane_split(i) and o and o["k"] == "target" and o["pc"] > i["pc"] and o["pc"] in at and \
                rejoins(prog, at, bodies, k):
            out.setdefault(o["pc"], []).append(i["pc"])
    return out


def uniform_registers(node):
    """Every uniform register index `node` (an instruction's JSON, or a list of them) names, `URZ` aside."""
    if isinstance(node, dict):
        if node.get("f") == "ur" and isinstance(node.get("i"), int) and node["i"] != 255:
            yield node["i"]
        for v in node.values():
            yield from uniform_registers(v)
    elif isinstance(node, list):
        for v in node:
            yield from uniform_registers(v)


# A large kernel as one function costs NVVM time past its size's share: cicc's -O0 on a 52,120-instruction Pallas
# flash attention forward ran past 1585 s, where a kernel of a few hundred instructions builds in a second. One of
# more than CHUNK_FROM instructions is lifted as functions of CHUNK each (`print_chunked`), and built with NVVM's
# optimizers from its first build (`LIFT_CHUNKED`, accel.h): on that forward (sm_80), chunks of 2048 took NVVM's -O0
# 697 s, of 512 206 s, its 67 MB of PTX past 25 minutes of ptxas; optimized, chunks of 512 took NVVM 125 s, 15 MB of
# PTX ptxas's -O0 76 s (its -O3 109 s), and of 128 116 s and 95 s.
CHUNK = 512
CHUNK_FROM = 4096


def chunks(prog, meets):
    """The instructions (their indices in `prog`) that begin a chunk function, the first's aside: none for a
    kernel of up to CHUNK_FROM instructions, which is lifted as one function. A chunk begins every CHUNK
    instructions or at the first after them outside every convergence region: a rejoining branch's (`meets`, from
    the branch to its target) and a `BSSY`'s (to its target). Lanes waiting at a region's end (`__syncwarp`) in one
    chunk while the rest are in another would wait for ever: those return to the kernel's loop, whose own
    reconvergence after its calls waits for the lanes held in the chunk."""
    if len(prog) <= CHUNK_FROM:
        return []
    at = {i["pc"]: k for k, i in enumerate(prog)}
    spans = [(min(bs), t) for t, bs in meets.items()]
    spans += [(i["pc"], o["pc"]) for i in prog if i["op"] == "BSSY" for o in i["ops"] if o["k"] == "target"]
    # depth[k] > 0: instruction k lies inside a region, after its opening and up to its end.
    depth = [0] * (len(prog) + 1)
    for s, t in spans:
        if s in at and t > s:
            depth[at[s] + 1] += 1
            depth[at.get(t, len(prog) - 1) + 1] -= 1
    for k in range(1, len(prog) + 1):
        depth[k] += depth[k - 1]
    out, k = [], CHUNK
    while k < len(prog):
        while k < len(prog) and depth[k] > 0:
            k += 1
        if k < len(prog):
            out.append(k)
        k += CHUNK
    return out


# What a chunk function shares with the kernel (`LiftFrame`, one a thread, passed by address): the names PROLOGUE
# declares that the instructions' forms read and write, each the kernel's own (its arrays and scalars by address, the
# thread's coordinates by value), the convergence joins' flags (`_jnv`, one a kept join) and the next instruction.
FRAME_FIELDS = [  # (type, name, by address)
    ("lift::Ctx", "ctx", True), ("uint32_t", "s_live", False), ("uint32_t", "tidx", False),
    ("uint32_t", "tidy", False), ("uint32_t", "tidz", False), ("uint32_t", "flat", False), ("uint32_t", "lane", False),
    ("uint32_t", "warp", False), ("uint32_t", "cta", False), ("uint32_t", "ctaX", False), ("uint32_t", "ctaY", False),
    ("uint32_t", "ctaZ", False), ("uint32_t", "cgaPhase", True), ("bool", "cgaArrived", True), ("uint32_t", "r", False),
    ("uint32_t", "urf", False), ("uint32_t", "breg", False), ("uint32_t", "barResult", True), ("uint8_t", "lmem", False),
    ("bool", "p", False), ("bool", "upf", False), ("uint32_t", "act", True), ("uint32_t", "_jnv", False),
    ("uint32_t", "bgen", False), ("uint32_t", "bgw", False)]
# The arrays among them (a pointer to the first element), apart from the scalars taken by address.
FRAME_ARRAYS = {"s_live", "r", "urf", "breg", "lmem", "p", "upf", "_jnv", "bgen", "bgw"}


def wait_of(pc, body):
    """The lanes an instruction's lifted C waits for and the barrier whose broken-out lanes leave that wait (`WAIT`, as
    its form said), else, for a warp collective over the lanes executing it (a shuffle, a vote, a match), `act`; None
    when it waits for no other lane."""
    if pc in WAITS:
        return WAITS[pc]
    if re.search(r"__(shfl\w*|ballot|any|all|match_\w+|reduce_\w+)_sync\(", body):
        return "act", 0, 0
    return None


WAITS = {}


def print_chunked(prog, rows, pieces, kept, parks=frozenset()):
    """The kernel as chunk functions, the kernel a loop calling the one that holds the next instruction (`_pc`)
    until a thread exits. A chunk is entered at its labels (`switch`); a branch out of it is a stub label that
    names its target and returns, and so does its last instruction's falling through to the next chunk. A thread's
    exit (LIFT_EXIT) returns with `_pc` as entry left it, LIFT_DONE."""
    starts = [0] + pieces
    ends = pieces + [len(prog)]
    index = {pc: n for n, pc in enumerate(kept)}
    texts = ["\n".join(rows[a:b]) for a, b in zip(starts, ends)]
    owner = lambda pc: next(c for c in reversed(range(len(starts))) if prog[starts[c]]["pc"] <= pc)
    # The labels each chunk is entered at: its first instruction, and every one another chunk branches to.
    gone = [sorted({int(t, 16) for t in re.findall(r"goto L_([0-9a-f]+);", text)}
                   - {i["pc"] for i in prog[a:b]}) for text, a, b in zip(texts, starts, ends)]
    entries = [{prog[a]["pc"]} for a in starts]
    for out in gone:
        for t in out:
            entries[owner(t)].add(t)
    print("constexpr uint32_t LIFT_DONE = 0xffffffffu;")
    fields = []
    for t, n, ref in FRAME_FIELDS:
        fields.append(f"{t}* {n};" if ref or n in FRAME_ARRAYS else f"{t} {n};")
    if SHARED_BARS:
        fields.append("uint32_t (*s_bar)[16][2];")
    # A wait for other lanes is a rendezvous at the kernel loop, every live lane there (`LIFT_WAIT`): `park`, this lane
    # waits at `pc`, its `wk`-th wait there, for the lanes `need` (less barrier `nbar` - 1's broken-out ones); `go`, the
    # lanes the loop released it with; `call`, the lanes of this chunk call.
    print("struct LiftFrame { " + " ".join(fields) + " uint32_t pc; uint32_t park, wk, need, nbar, gbar, ngen, go, call; };")
    # A wait for the lanes `m`: on at once when they are all executing with this lane, as one group since this call's
    # entry (`_co`; for a released lane, the group the loop released it with, its `act` from then); else parked.
    # `id`: the wait's own number in the kernel, its rendezvous key; `gb`: the convergence barrier (index + 1, else 0)
    # whose meetings since this lane's copy was set clear the wait (`BCUR`), the loop reading them as it releases.
    print("#define LIFT_WAIT(m, nb, gb, here, id) if (((m) & ~(act & _co)) != 0u) { _need = (m); _nbar = (nb); "
          "_gbar = (gb); _ngen = (gb) ? bgen[(gb) - 1u] : 0u; _wk = (id); _pc = (here); _park = 1u; return; }")
    names = []
    for t, n, ref in FRAME_FIELDS:
        if ref:
            names.append(f"{t}& {n} = *_frame.{n};")
        elif n in FRAME_ARRAYS:
            names.append(f"{t}* const {n} = _frame.{n};")
        else:
            names.append(f"const {t} {n} = _frame.{n};")
    if SHARED_BARS:
        names.append("uint32_t (*const s_bar)[16][2] = _frame.s_bar;")
    names.append("uint32_t& _pc = _frame.pc;")
    names.append("uint32_t& _park = _frame.park;")
    names.append("uint32_t& _wk = _frame.wk;")
    names.append("uint32_t& _need = _frame.need;")
    names.append("uint32_t& _nbar = _frame.nbar;")
    names.append("uint32_t& _gbar = _frame.gbar;")
    names.append("uint32_t& _ngen = _frame.ngen;")
    names.append("uint32_t& _go = _frame.go;")
    for c, (text, b) in enumerate(zip(texts, ends)):
        print(f"static __device__ __noinline__ void lift_chunk{c}(LiftFrame& _frame) {{")
        print("  " + " ".join(names))
        joins = sorted(s for s in kept if f"_jn{s:x}" in text)
        if joins:
            print("  " + " ".join(f"uint32_t& _jn{s:x} = _jnv[{index[s]}];" for s in joins))
        cases = " ".join(f"case {pc:#x}u: goto L_{pc:x};" for pc in sorted(entries[c]))
        lo, hi = prog[starts[c]]["pc"], (prog[ends[c]]["pc"] if ends[c] < len(prog) else 1 << 32)
        here = sorted(pc for pc in parks if lo <= pc < hi)
        # A parked lane resumes at the instruction that parked it (its P_ label, past the branches' joins it passed).
        # Its release consumed once, here: the lanes go on together from the wait they parked at.
        resume = (f"if (_pk) {{ act = _go; _co = _go; _go = 0u; switch (_at) {{ "
                  f"{' '.join(f'case {pc:#x}u: goto P_{pc:x};' for pc in here)} default: break; }} }} "
                  if here else "")
        # The lanes entering at one instruction, together (every lane of the call executes this first).
        print(f"  const uint32_t _at = _pc, _pk = _park; (void)_pk; uint32_t _co = __match_any_sync(_frame.call, _at); "
              f"(void)_co; _pc = LIFT_DONE; _park = 0u; {resume}switch (_at) {{ {cases} default: __trap(); }}")
        print(text)
        print(f"  _pc = {prog[b]['pc']:#x}u; return;" if b < len(prog) else "  return;")
        for t in gone[c]:
            print(f"  L_{t:x}: _pc = {t:#x}u; return;")
        print("}")
    print("extern \"C\" __global__ void __launch_bounds__(LIFT_THREADS, 1) lifted(Ctx ctx0) {")
    print("  PROLOGUE")
    print(f"  uint32_t _jnv[{max(len(kept), 1)}] = {{}};")
    init = [f"&{n}" if ref else n for t, n, ref in FRAME_FIELDS] + (["s_bar"] if SHARED_BARS else [])
    print("  __syncwarp(LIVE);")
    print(f"  LiftFrame _frame = {{{', '.join(init)}, {prog[0]['pc']:#x}u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};")
    # One chunk a turn: lanes in two chunks at once (each lane calling its own) deadlocked, waiting at a join inside one
    # for lanes the compiler's reconvergence after the other call held. Each turn every live lane is here (`_all`, as
    # the last turn's warp sync left it), so what they read of one another is one snapshot: the lanes parked at one wait
    # (`_grp`) go on together once every one of them has the lanes it waits for among them (`go`). Then one chunk: the
    # one holding the lowest next instruction of the lanes that may run, turn about of the released lanes and of the
    # lanes not parked (each first in alternate turns, so neither starves the other: a lane polling a flag the
    # released ones set past their barrier), entered by the lanes that may run whose next instruction it holds; every
    # live lane parked and none released is a convergence deadlock (a trap).
    print("  uint32_t _turn = 0u;")
    print("  while (_frame.pc != LIFT_DONE) {")
    print("    const uint32_t _all = LIVE;")
    print("    const uint32_t _grp = __match_any_sync(_all, _frame.park ? _frame.wk : (0x80000000u | lane));")
    bar = f" & (_frame.nbar ? ~s_bar[warp][_frame.nbar - 1u][1] : 0xffffffffu)" if SHARED_BARS else ""
    print("    const bool _clr = _frame.gbar && s_bgen[warp][_frame.gbar - 1u] != _frame.ngen;")
    print(f"    const bool _rd = _frame.park && (_clr || ((_frame.need & _all{bar}) & ~_grp) == 0u);")
    # Every live lane takes part in the ballot: inside `_rd && ...` the lanes not parked skipped it, and the others'
    # warp collective waited for them (a deadlock on the emulated H100).
    print("    const uint32_t _rb = __ballot_sync(_all, _rd);")
    print("    const bool _go = _rd && (_grp & ~_rb) == 0u;")
    print("    _frame.go = _go ? _grp : 0u;")
    print("    _turn ^= 1u;")
    print("    const uint32_t _lo = __reduce_min_sync(_all, _frame.pc | (_frame.park && !_go ? 0x80000000u : "
          "(_frame.park ? _turn : !_turn) ? 0x40000000u : 0u));")
    print("    if (_lo & 0x80000000u) __trap();")
    print("    const bool _may = !_frame.park || _go;")
    for c in range(len(starts)):
        call = f"lift_chunk{c}(_frame);"
        lo = prog[starts[c]]["pc"]
        if c + 1 < len(starts):
            end = prog[starts[c + 1]]["pc"]
            print(f"    {'if' if c == 0 else 'else if'} ((_lo & 0x3fffffffu) < {end:#x}u) {{ const bool _h = _may && _frame.pc >= {lo:#x}u && "
                  f"_frame.pc < {end:#x}u; _frame.call = __ballot_sync(_all, _h); if (_h) {call} }}")
        else:
            print(f"    {'else ' if c else ''}{{ const bool _h = _may && _frame.pc >= {lo:#x}u && _frame.pc != LIFT_DONE; "
                  f"_frame.call = __ballot_sync(_all, _h); if (_h) {call} }}")
    print("    __syncwarp(_all);")
    print("  }")
    print("  EPILOGUE")
    print("}")


def main():
    lines = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    meta, prog = lines[0], lines[1:]
    global SHARED_BARS, CODE_OFFSET
    # A `BSYNC` as `__syncwarp` waits for any `__syncwarp` of its lanes, not its own: a collective
    # `WARPSYNC` of lanes still in the region (a `BRA.DIV`'s slow path) would release the lanes
    # waiting at its end early, to run on beside them. With `BREAK` or such a `WARPSYNC`, its lanes
    # arrive in shared memory instead (`rt.cuh`'s `bsync`).
    SHARED_BARS = any(i["op"] == "BREAK" or (i["op"] == "WARPSYNC" and "ALL" not in i["mods"])
                                               for i in prog)
    CODE_OFFSET = meta.get("codeOffset", 0)
    EXTERNS.update({int(a): n for a, n in meta.get("externs", {}).items()})
    BANKS.update({int(b): ws for b, ws in meta.get("banks", {}).items()})
    bank_layout(meta)
    RET_SITES.update(i["pc"] + 16 for i in prog if i["op"] == "CALL")
    bars = [i["ops"][0] for i in prog if i["op"] == "BAR" and i["ops"]]
    if all(o["k"] == "imm" for o in bars):
        KERNEL_BARS.clear()
        KERNEL_BARS.update(o["v"] & 0xffffffff for o in bars)
    pcs = {i["pc"] for i in prog}
    for i in prog:
        if i["op"] in ("BRX", "BRXU") and len(i["ops"]) > 1 and i["ops"][1]["k"] == "imm":
            # Ra:Ra+1 a table word, sign-extended: a target where it lands on an instruction.
            off = i["ops"][1]["v"]
            words = {w for ws in BANKS.values() for w in ws}
            BRX_SITES[i["pc"]] = {t for w in words
                                  if (t := (i["pc"] + 16 + (w - (1 << 32) if w >> 31 else w) + off) % (1 << 64)) in pcs}
    targets = ({o["pc"] for i in prog for o in i["ops"] if o["k"] == "target"} | RET_SITES
               | {t for s in BRX_SITES.values() for t in s})
    bodies = {}
    errors = []
    for i in prog:
        try:
            bodies[i["pc"]] = emit(i)
            if WAIT:
                WAITS[i["pc"]] = WAIT
        except Lift as e:
            errors.append(str(e))
    meets = joins(prog, bodies) if not errors else {}
    kept = sorted({s for ss in meets.values() for s in ss})
    pieces = chunks(prog, meets) if not errors else []
    # Each chunk entered at its first instruction (`print_chunked`), the kernel's first among them.
    targets |= {prog[k]["pc"] for k in [0] + pieces} if pieces else set()
    rows = []
    parks = set()
    ids = iter(range(1 << 30))
    for i in prog:
        pc = i["pc"]
        if pc not in bodies:
            continue
        body = f"_jn{pc:x} = act; {bodies[pc]}" if pc in kept else bodies[pc]
        # The innermost branch's lanes first: a lane sent ahead by an outer one is not among them. In chunks each wait
        # for other lanes is a rendezvous (LIFT_WAIT), the k-th at its instruction: the joins', then the body's; after
        # it the lanes go on together (`act`).
        waits = sorted(meets.get(pc, ()), reverse=True)
        if pieces:
            join = "".join(f"if (_jn{s:x}) {{ LIFT_WAIT(_jn{s:x} & LIVE, 0u, 0u, {pc:#x}u, {next(ids)}u) _jn{s:x} = 0u; "
                           f"__syncwarp(act); }} " for s in waits)
        else:
            join = "".join(f"if (_jn{s:x}) {{ const uint32_t _m = _jn{s:x} & LIVE; _jn{s:x} = 0u; __syncwarp(_m); act = _m; }} "
                           for s in waits)
        lab = f"L_{pc:x}: TRACE({pc:#x}u); " if pc in targets else ""
        pm = wait_of(pc, bodies[pc]) if pieces else None
        if pieces and pm:
            # A convergence barrier's lanes meet in the rendezvous: they go on together, the meeting counted once when
            # their copy of the barrier still stands (`f_bsync`).
            if i["op"] == "BSYNC":
                b = i["ops"][0]["r"]["i"]
                body = ((f"_jn{pc:x} = act; " if pc in kept else "") +
                        f"{{ const bool _cur = BCUR({b}); __syncwarp(act); if (_cur && lane == __ffs(act) - 1u) "
                        f"atomicAdd(&bgw[{b}], 1u); __syncwarp(act); }}")
            body = f"LIFT_WAIT({pm[0]}, {pm[1]}u, {pm[2]}u, {pc:#x}u, {next(ids)}u) {body}"
        if pieces and (join or pm):
            parks.add(pc)
            lab += f"P_{pc:x}: "
        rows.append(f"  {lab}{join}{body} // {pc:#06x} {i['op']}{''.join('.' + m for m in i['mods'])}")
    if errors:
        seen = sorted(set(e.split(' at ')[0] for e in errors))
        raise Lift(f"{len(errors)} instructions not lifted; forms: " + "; ".join(seen[:40]) + "\n" + "\n".join(errors[:20]))
    print(f"// Lifted from {meta['kernel']} (sm_{meta['sm']}), {len(prog)} instructions, by tools/lift/lift.py.")
    print(f"#define LIFT_LOCAL {max(meta.get('localBytes', 0), 4)}")
    # The uniform registers the kernel names: sm_100 on has more than 64 (`URZ` is `UR255` there), and a
    # pair's or a quad's read takes the registers above its first.
    print(f"#define LIFT_UREGS {max(64, max(uniform_registers(prog), default=0) + 4)}")
    print(f"#define LIFT_THREADS {THREADS}")
    print(f"#define LIFT_SHARED_BARS {int(SHARED_BARS)}")
    # A kernel that reads the clock writes what no simulator's run can match (main.cu reports it).
    print(f"#define LIFT_CLOCK {int(READS_CLOCK)}")
    # Lifted in chunks (`chunks`): built with NVVM's optimizers from its first build (accel.h reads this line).
    if pieces:
        print("#define LIFT_CHUNKED 1")
    # `Exec.localWindowAt`: the local window's base in constant bank 0 (sm_100 on: 0x2f8).
    print(f"#define LIFT_LOCALWIN {0x2f8 if meta['sm'] >= 100 else 0x20:#x}")
    # The jobs its forms publish (rt.cuh's runTask): tcgen05's MMAs, wgmma's, TMA and bulk copies.
    code = "\n".join(rows)
    print(f"#define LIFT_JOBS_MMA {2 if 'utcmma(' in code else 1 if 'hgmma' in code else 0}")
    print(f"#define LIFT_JOBS_COPY {int(any(f in code for f in ('tmaLoad(', 'tmaStore(', 'bulkCopy(')))}")
    print('#include "rt.cuh"')
    print("using namespace lift;")
    print(f"constexpr uint32_t SM = {meta['sm']};")
    print(f"constexpr uint32_t PARAM_BASE = {meta['paramBase']}u, PARAM_BYTES = {meta['paramBytes']}u;")
    if pieces:
        print_chunked(prog, rows, pieces, kept, parks)
    else:
        print("extern \"C\" __global__ void __launch_bounds__(LIFT_THREADS, 1) lifted(Ctx ctx0) {")
        print("  PROLOGUE")
        if kept:
            print("  uint32_t " + ", ".join(f"_jn{s:x} = 0u" for s in kept) + ";")
        print(code)
        print("  EPILOGUE")
        print("}")
    # What the harness (main.cu) reads from the kernel's cubin.
    print("extern \"C\" __device__ __attribute__((used)) const uint32_t lift_info[4] = {LIFT_THREADS, LIFT_CLOCK, PARAM_BASE, PARAM_BYTES};")
    # A kernel with tcgen05's instructions says so: the harness gives tensor memory to it only (each run
    # zeroing 256 KB a CTA cost every other kernel's launch that much).
    if any(i["op"].startswith("UTC") or i["op"] in ("LDTM", "STTM") for i in prog):
        print("extern \"C\" __device__ __attribute__((used)) const uint32_t lift_tmem = 1;")


def tables(out):
    """mufu_tables.cuh: the special-function unit's tables from NV/Num/MufuTables.lean."""
    src = (Path(__file__).resolve().parents[2] / "NV/Num/MufuTables.lean").read_text()
    names = {"ex2Table": "kEx2", "lg2Table": "kLg2", "rcpTable": "kRcp", "rsqrtTable": "kRsqrt", "sqrtTable": "kSqrt"}
    lines = ["// Generated by tools/lift/lift.py --tables from NV/Num/MufuTables.lean; do not edit.", "#pragma once"]
    for m in re.finditer(r"def (\w+Table) : Array \(Nat × Nat × Nat\) := #\[(.*?)\]", src, re.S):
        if m.group(1) not in names:
            continue
        ents = re.findall(r"\((0x[0-9a-f]+|\d+), (0x[0-9a-f]+|\d+), (0x[0-9a-f]+|\d+)\)", m.group(2))
        body = ", ".join("{" + ", ".join(f"{int(x, 0):#x}u" for x in e) + "}" for e in ents)
        lines.append(f"__device__ const uint32_t {names[m.group(1)]}[{len(ents)}][3] = {{{body}}};")
    Path(out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--tables"]:
        tables(sys.argv[2])
        sys.exit(0)
    THREADS = 384
    SHARED_BARS = False
    READS_CLOCK = False
    while sys.argv[1:2] in (["--threads"], ["--chunk"]):
        if sys.argv[1] == "--threads":
            THREADS = int(sys.argv[2])
        else:
            CHUNK = int(sys.argv[2])
            if CHUNK < 1:
                sys.exit(f"lift: --chunk {CHUNK}: a chunk holds at least one instruction")
            CHUNK_FROM = 2 * CHUNK
        del sys.argv[1:3]
    try:
        main()
    except Lift as e:
        print(f"lift: {e}", file=sys.stderr)
        sys.exit(1)
