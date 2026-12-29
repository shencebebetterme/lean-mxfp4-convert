"""Independent physical and arithmetic oracle. Only Python's standard library."""

from fractions import Fraction
from itertools import product


def rearrange(data, e, h, g):
    """Scatter interleaved source bytes to logical rows, then emit tiled scales."""
    payload, scales, addend = data
    half = h + (-h % 64)
    stride = g + (-g % 4)
    rows = 2 * half
    blocks = bytearray(e * rows * stride * 16)
    matrix = bytearray([127]) * (e * rows * stride)
    bias = bytearray(e * rows * 2)
    for expert, source_row in product(range(e), range(2 * h)):
        sr = 2 * h * expert + source_row
        tr = rows * expert + source_row // 2 + half * (source_row & 1)
        bias[2 * tr : 2 * tr + 2] = addend[2 * sr : 2 * sr + 2]
        for group in range(g):
            a, b = sr * g + group, tr * stride + group
            blocks[16 * b : 16 * b + 16] = payload[16 * a : 16 * a + 16]
            matrix[b] = scales[a]
    tiles = bytearray()
    for tile_row in range(0, e * rows, 128):
        for tile_col in range(0, stride, 4):
            for j, a in product(range(32), range(0, 128, 32)):
                start = (tile_row + j + a) * stride + tile_col
                tiles.extend(matrix[start : start + 4])
    return bytes(blocks), bytes(tiles), bytes(bias)


def bf16(data, i):
    word = int.from_bytes(data[2 * i : 2 * i + 2], "little")
    sign = -1 if word >> 15 else 1
    exp = word >> 7 & 255
    frac = Fraction(word & 127, 128)
    if exp == 255:
        raise ValueError("nonfinite BF16")
    return sign * (frac + bool(exp)) * Fraction(2) ** (max(1, exp) - 127)


def ticks(data, row, groups, activation=None):
    """Decode by fractions using real exponents, never floating-point numbers."""
    blocks, scales, offsets = data
    result = bf16(offsets, row)
    magnitudes = list(map(Fraction, ("0", "1/2", "1", "3/2", "2", "3", "4", "6")))
    for k in range(32 * groups):
        b = blocks[16 * groups * row + k // 2]
        code = b >> (4 * (k % 2)) & 15
        q = (-1 if code >= 8 else 1) * magnitudes[code & 7]
        scale = Fraction(2) ** (scales[groups * row + k // 32] - 127)
        x = (k % 251 - 125) if activation is None else bf16(activation, k)
        result += x * q * scale
    exact = result * 2 ** (133 if activation is None else 266)
    if exact.denominator != 1:
        raise ArithmeticError("not a whole number of ticks")
    return exact.numerator
