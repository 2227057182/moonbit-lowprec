"""Compare the FP8 arithmetic against an exact rational reference.

Every operation is checked on all 256 x 256 operand pairs. The reference is
not a table of expected answers: it decodes each pattern to a Fraction, does
the arithmetic exactly, and rounds once to the target format, so a mistake in
the reference cannot hide behind a mistake in the implementation.

    python tools/fp8_sweep.py out/e4m3-mul.txt e4m3 mul

The input file is what `moon run cmd/main -- fp8-sweep e4m3 mul` prints: 256
lines of 256 hex pairs, line `a`, column `b`.

`--digest` prints the weighted checksum of the same table, which the white-box
tests assert against, so the exhaustive sweep is pinned without embedding
262144 answers in the source.
"""

import sys
from bisect import bisect_left
from fractions import Fraction

FORMATS = {
    "e4m3": dict(mb=3, eb=4, bias=7, nan=0x7F, max_bits=0x7E, has_inf=False),
    "e5m2": dict(mb=2, eb=5, bias=15, nan=0x7E, max_bits=0x7B, has_inf=True),
}
MOD = 1000000007


def decode(bits, fmt):
    """Return (kind, sign, value); kind is 'finite', 'inf' or 'nan'."""
    f = FORMATS[fmt]
    mb, eb, bias = f["mb"], f["eb"], f["bias"]
    sign = (bits >> (mb + eb)) & 1
    e = (bits >> mb) & ((1 << eb) - 1)
    m = bits & ((1 << mb) - 1)
    if f["has_inf"] and e == (1 << eb) - 1:
        return ("nan" if m else "inf"), sign, None
    if not f["has_inf"] and e == (1 << eb) - 1 and m == (1 << mb) - 1:
        return "nan", sign, None
    if e == 0:
        value = Fraction(m) * Fraction(2) ** (1 - bias - mb)
    else:
        value = Fraction((1 << mb) | m) * Fraction(2) ** (e - bias - mb)
    return "finite", sign, -value if sign else value


def magnitudes(fmt):
    """Every finite magnitude, ascending, with its pattern."""
    out = []
    for bits in range(0x80):
        kind, _, value = decode(bits, fmt)
        if kind == "finite":
            out.append((abs(value), bits))
    out.sort()
    return out


TABLES = {name: magnitudes(name) for name in FORMATS}


def round_magnitude(v, fmt):
    """Round a non-negative Fraction to the format, once, ties to even."""
    f = FORMATS[fmt]
    table = TABLES[fmt]
    vals = [t[0] for t in table]
    top = vals[-1]
    if v > top:
        if f["has_inf"]:
            half = (vals[-1] - vals[-2]) / 2
            return ("inf", 0) if v >= top + half else ("finite", table[-1][1])
        return "finite", f["max_bits"]
    i = bisect_left(vals, v)
    if i < len(vals) and vals[i] == v:
        return "finite", table[i][1]
    lo, hi = table[i - 1], table[i]
    dlo, dhi = v - lo[0], hi[0] - v
    if dlo < dhi:
        return "finite", lo[1]
    if dhi < dlo:
        return "finite", hi[1]
    # Exact midpoint: the even significand wins, and the pattern's low bit
    # carries that parity for both normal and subnormal values.
    return "finite", lo[1] if (lo[1] & 1) == 0 else hi[1]


def ref_mul(a, b, fmt):
    f = FORMATS[fmt]
    ka, sa, va = decode(a, fmt)
    kb, sb, vb = decode(b, fmt)
    if ka == "nan" or kb == "nan":
        return f["nan"]
    sign = sa ^ sb
    if ka == "inf" or kb == "inf":
        # inf * 0 is NaN; inf * finite keeps the xor of the signs.
        other_is_zero = vb == 0 if ka == "inf" else va == 0
        if other_is_zero:
            return f["nan"]
        return (sign << 7) | 0x7C
    exact = va * vb
    if exact == 0:
        return sign << 7
    kind, bits = round_magnitude(abs(exact), fmt)
    if kind == "inf":
        return (sign << 7) | 0x7C
    return (sign << 7) | bits


def ref_add(a, b, fmt):
    f = FORMATS[fmt]
    ka, sa, va = decode(a, fmt)
    kb, sb, vb = decode(b, fmt)
    if ka == "nan" or kb == "nan":
        return f["nan"]
    if ka == "inf" or kb == "inf":
        if ka == "inf" and kb == "inf" and sa != sb:
            return f["nan"]
        if ka == "inf":
            return (sa << 7) | 0x7C
        return (sb << 7) | 0x7C
    exact = va + vb
    if exact == 0:
        # Only (-0) + (-0) keeps a sign; x + (-x) is +0 under round to nearest.
        return (sa << 7) if (va == 0 and vb == 0 and sa == sb) else 0
    sign = 1 if exact < 0 else 0
    kind, bits = round_magnitude(abs(exact), fmt)
    if kind == "inf":
        return (sign << 7) | 0x7C
    return (sign << 7) | bits


def ref_sub(a, b, fmt):
    return ref_add(a, b ^ 0x80, fmt)


def ref_div(a, b, fmt):
    """One exact quotient, rounded once. `E4M3` has no infinity, so a nonzero
    dividend over zero saturates there, the answer the format already gives to
    overflow, while `E5M2` follows IEEE 754."""
    f = FORMATS[fmt]
    ka, sa, va = decode(a, fmt)
    kb, sb, vb = decode(b, fmt)
    if ka == "nan" or kb == "nan":
        return f["nan"]
    sign = sa ^ sb
    if f["has_inf"]:
        if ka == "inf" and kb == "inf":
            return f["nan"]
        if ka == "inf":
            return (sign << 7) | 0x7C
        if kb == "inf":
            return sign << 7
        if vb == 0:
            return f["nan"] if va == 0 else ((sign << 7) | 0x7C)
    else:
        if vb == 0:
            return f["nan"] if va == 0 else ((sign << 7) | f["max_bits"])
    if va == 0:
        return sign << 7
    kind, bits = round_magnitude(abs(va / vb), fmt)
    if kind == "inf":
        return (sign << 7) | 0x7C
    return (sign << 7) | bits
OPS = {"mul": ref_mul, "add": ref_add, "sub": ref_sub, "div": ref_div}


def read_table(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = [line.strip() for line in fh if line.strip()]
    if len(lines) != 256:
        raise SystemExit(f"expected 256 lines, got {len(lines)}")
    return [[int(line[2 * b:2 * b + 2], 16) for b in range(256)] for line in lines]


def main(argv):
    if len(argv) == 4 and argv[1] == "--digest":
        _, _, fmt, op = argv
        acc = 0
        fn = OPS[op]
        for a in range(256):
            for b in range(256):
                acc = (acc * 31 + fn(a, b, fmt)) % MOD
        print(acc)
        return 0
    if len(argv) != 4:
        raise SystemExit(__doc__)
    path, fmt, op = argv[1], argv[2], argv[3]
    table = read_table(path)
    fn = OPS[op]
    bad = []
    acc = 0
    for a in range(256):
        for b in range(256):
            want = fn(a, b, fmt)
            got = table[a][b]
            acc = (acc * 31 + got) % MOD
            if got != want and len(bad) < 10:
                bad.append((a, b, got, want))
    if bad:
        for a, b, got, want in bad:
            print(f"  {a:02x} {b:02x}: got {got:02x}, reference {want:02x}")
        print(f"{fmt} {op}: {len(bad)}+ mismatches")
        return 1
    print(f"{fmt} {op}: 65536 pairs, 0 mismatches, digest {acc}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))