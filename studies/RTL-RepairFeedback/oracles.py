"""Offline extracts: three RTL oracles and the original vector and testbench logic."""
import dataclasses
import random
from collections.abc import Callable
from typing import Optional


@dataclasses.dataclass(frozen=True)
class Port:
    name: str
    width: int


@dataclasses.dataclass(frozen=True)
class Task:
    name: str
    inputs: list[Port]
    outputs: list[Port]
    spec: str
    oracle: Callable[[dict[str, int]], dict[str, int]]


def _bits_to_hex(value: int, width: int) -> str:
    hex_digits = (width + 3) // 4
    return f"{value:0{hex_digits}x}"


def _pack(values: list[tuple[int, int]]) -> tuple[int, int]:
    packed = 0
    total_w = 0
    for v, w in values:
        packed = (packed << w) | (v & ((1 << w) - 1))
        total_w += w
    return packed, total_w


def gen_vectors(
    task: Task, max_vectors: Optional[int] = None, *, sample_seed: int = 0
) -> list[tuple[dict[str, int], dict[str, int]]]:
    in_width = sum(p.width for p in task.inputs)
    total = 1 << in_width

    if max_vectors is None:
        if in_width > 16:
            raise ValueError(
                f"Refusing to exhaustively enumerate 2^{in_width} input vectors for {task.name}. "
                "Pass --max-vectors to sample instead (or reduce input widths)."
            )
        indices = range(total)
    else:
        if max_vectors >= total:
            indices = range(total)
        else:
            rng = random.Random(sample_seed)
            chosen = set()
            while len(chosen) < max_vectors:
                chosen.add(rng.randrange(total))
            indices = sorted(chosen)

    vectors: list[tuple[dict[str, int], dict[str, int]]] = []
    for i in indices:
        remaining = i
        ins_rev: dict[str, int] = {}
        for p in reversed(task.inputs):
            mask = (1 << p.width) - 1
            ins_rev[p.name] = remaining & mask
            remaining >>= p.width
        ins = {p.name: ins_rev[p.name] for p in task.inputs}
        vectors.append((ins, task.oracle(ins)))
    return vectors


def mk_testbench(task: Task, vectors_hex: str, total_w: int, n: int) -> str:
    decl_in = "\n".join(
        [f"  reg [{p.width - 1}:0] {p.name};" if p.width > 1 else f"  reg {p.name};" for p in task.inputs]
    )
    decl_out = "\n".join(
        [f"  wire [{p.width - 1}:0] {p.name};" if p.width > 1 else f"  wire {p.name};" for p in task.outputs]
    )
    decl_out_exp = "\n".join(
        [
            f"  reg [{p.width - 1}:0] exp_{p.name};" if p.width > 1 else f"  reg exp_{p.name};"
            for p in task.outputs
        ]
    )

    in_list = ", ".join([p.name for p in task.inputs])
    out_exp_names = [f"exp_{p.name}" for p in task.outputs]
    out_exp_list = ", ".join(out_exp_names)
    out_concat = "{ " + ", ".join([p.name for p in task.outputs]) + " }"
    exp_concat = "{ " + ", ".join(out_exp_names) + " }"

    port_map = ", ".join([f".{p.name}({p.name})" for p in (task.inputs + task.outputs)])

    return f"""
`timescale 1ns/1ps
module tb;
{decl_in}
{decl_out}
{decl_out_exp}

  reg [{total_w - 1}:0] vecs [0:{n - 1}];
  reg [{total_w - 1}:0] vec;

  {task.name} dut({port_map});

  integer i;
  initial begin
    $readmemh("{vectors_hex}", vecs);
    for (i = 0; i < {n}; i = i + 1) begin
      vec = vecs[i];
      {{ {in_list}, {out_exp_list} }} = vec;
      #1;
      if ({out_concat} !== {exp_concat}) begin
        $display("FAIL i=%0d vec=%h got=%h exp=%h", i, vec, {out_concat}, {exp_concat});
        $fatal(1);
      end
    end
    $display("PASS");
    $finish;
  end
endmodule
""".lstrip()


def _vectors_hex_str(task: Task, vecs: list[tuple[dict[str, int], dict[str, int]]]) -> tuple[int, str]:
    total_w = sum(p.width for p in task.inputs) + sum(p.width for p in task.outputs)
    lines: list[str] = []
    for ins, outs in vecs:
        ordered = [(ins[p.name], p.width) for p in task.inputs] + [(outs[p.name], p.width) for p in task.outputs]
        packed, _ = _pack(ordered)
        lines.append(_bits_to_hex(packed, total_w))
    return total_w, "\n".join(lines) + ("\n" if lines else "")


def sample_vectors(
    task: Task,
    n: int,
    *,
    seed: int,
    exclude_keys: Optional[set[tuple[int, ...]]] = None,
    max_tries: int = 50_000,
) -> list[tuple[dict[str, int], dict[str, int]]]:
    rng = random.Random(seed)
    seen = set(exclude_keys or set())
    vecs: list[tuple[dict[str, int], dict[str, int]]] = []
    tries = 0
    while len(vecs) < n and tries < max_tries:
        tries += 1
        ins = {p.name: rng.randrange(1 << p.width) for p in task.inputs}
        key = _ce_key(task, ins)
        if key in seen:
            continue
        seen.add(key)
        vecs.append((ins, task.oracle(ins)))
    return vecs


def _ce_key(task: Task, ins: dict[str, int]) -> tuple[int, ...]:
    return tuple(ins[p.name] for p in task.inputs)


def tasks() -> list[Task]:
    def crc8_16(ins: dict[str, int]) -> dict[str, int]:
        a = ins["a"] & 0xFFFF
        poly = 0x07
        crc = 0
        for bit in range(15, -1, -1):
            fb = ((crc >> 7) & 1) ^ ((a >> bit) & 1)
            crc = ((crc << 1) & 0xFF)
            if fb:
                crc ^= poly
        return {"y": crc & 0xFF}

    def bcd_add8(ins: dict[str, int]) -> dict[str, int]:
        a = ins["a"] & 0xFF
        b = ins["b"] & 0xFF
        a0 = a & 0xF
        a1 = (a >> 4) & 0xF
        b0 = b & 0xF
        b1 = (b >> 4) & 0xF
        if a0 > 9 or a1 > 9 or b0 > 9 or b1 > 9:
            return {"valid": 0, "carry": 0, "y": 0}
        aval = 10 * a1 + a0
        bval = 10 * b1 + b0
        s = aval + bval
        carry = 1 if s >= 100 else 0
        s = s % 100
        y1 = s // 10
        y0 = s % 10
        y = ((y1 & 0xF) << 4) | (y0 & 0xF)
        return {"valid": 1, "carry": carry, "y": y}

    def alu8_flags(ins: dict[str, int]) -> dict[str, int]:
        a = ins["a"] & 0xFF
        b = ins["b"] & 0xFF
        op = ins["op"] & 7

        def to_s8(x: int) -> int:
            return x - 256 if x & 0x80 else x

        if op == 0:  # add
            s = a + b
            y = s & 0xFF
            cf = 1 if s > 0xFF else 0
            sa, sb, sy = (to_s8(a), to_s8(b), to_s8(y))
            vf = 1 if (sa >= 0) == (sb >= 0) and (sy >= 0) != (sa >= 0) else 0
        elif op == 1:  # sub
            y = (a - b) & 0xFF
            cf = 1 if a < b else 0  # borrow
            sa, sb, sy = (to_s8(a), to_s8(b), to_s8(y))
            vf = 1 if (sa >= 0) != (sb >= 0) and (sy >= 0) != (sa >= 0) else 0
        elif op == 2:
            y, cf, vf = a & b, 0, 0
        elif op == 3:
            y, cf, vf = a | b, 0, 0
        elif op == 4:
            y, cf, vf = a ^ b, 0, 0
        elif op == 5:  # shl
            sh = b & 7
            y = (a << sh) & 0xFF
            cf = 0 if sh == 0 else (a >> (8 - sh)) & 1
            vf = 0
        elif op == 6:  # shr
            sh = b & 7
            y = (a >> sh) & 0xFF
            cf = 0 if sh == 0 else (a >> (sh - 1)) & 1
            vf = 0
        else:  # op == 7
            y, cf, vf = b, 0, 0

        zf = 1 if y == 0 else 0
        nf = (y >> 7) & 1
        return {"y": y, "cf": cf, "vf": vf, "zf": zf, "nf": nf}

    return [
        Task(
            name="crc8_16",
            inputs=[Port("a", 16)],
            outputs=[Port("y", 8)],
            spec=(
                "CRC-8 of 16-bit a (no reflection). Pseudocode:\n"
                "crc=0; poly=8'h07;\n"
                "for bit=15..0:\n"
                "  fb = crc[7] XOR a[bit];\n"
                "  crc = {crc[6:0],1'b0};\n"
                "  if (fb) crc ^= poly;\n"
                "y = crc."
            ),
            oracle=crc8_16,
        ),
        Task(
            name="bcd_add8",
            inputs=[Port("a", 8), Port("b", 8)],
            outputs=[Port("valid", 1), Port("carry", 1), Port("y", 8)],
            spec=(
                "a and b are 2-digit packed BCD (tens=a[7:4], ones=a[3:0]).\n"
                "If any nibble > 9: valid=0, carry=0, y=0.\n"
                "Else: valid=1 and y is (a+b) mod 100 in packed BCD; carry=1 iff a+b >= 100."
            ),
            oracle=bcd_add8,
        ),
        Task(
            name="alu8_flags",
            inputs=[Port("a", 8), Port("b", 8), Port("op", 3)],
            outputs=[Port("y", 8), Port("cf", 1), Port("vf", 1), Port("zf", 1), Port("nf", 1)],
            spec=(
                "8-bit ALU with flags. op selects:\n"
                "0: add  y=a+b (unsigned); cf=carry_out; vf=signed overflow for add.\n"
                "1: sub  y=a-b (unsigned wrap); cf=borrow (1 iff a<b); vf=signed overflow for sub.\n"
                "2: y=a&b; cf=0; vf=0.\n"
                "3: y=a|b; cf=0; vf=0.\n"
                "4: y=a^b; cf=0; vf=0.\n"
                "5: shl  y=(a<<b[2:0])&8'hFF; cf=0 if sh=0 else bit shifted out: a[8-sh]; vf=0.\n"
                "6: shr  y=(a>>b[2:0]); cf=0 if sh=0 else bit shifted out: a[sh-1]; vf=0.\n"
                "7: y=b; cf=0; vf=0.\n"
                "zf = 1 iff y==0. nf = y[7]."
            ),
            oracle=alu8_flags,
        ),
    ]
