"""Decode both checkpoint excerpts independently with Rust Safetensors and ml_dtypes."""

import argparse
from fractions import Fraction
from pathlib import Path
import sys
import tempfile

import ml_dtypes as ml
import numpy as np
import safetensors

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples/pair"
sys.path.insert(0, str(ROOT / "scripts"))
import check_pair as pair
import mx
from tensors import require


def decode(raw, *, target):
    fields = dict(safetensors.deserialize(raw))

    def tensor(key):
        desc = fields[key]
        dtype = {"U8": np.uint8, "BF16": ml.bfloat16}[desc["dtype"]]
        return np.frombuffer(desc["data"], dtype=dtype).reshape(desc["shape"])

    blocks, scales, bias = (tensor(key) for key in (mx.TARGET if target else mx.names(0)))
    if target:
        # Invert the actual six-axis tile by reshaping and transposing whole axes.
        # Physical axes are expert, row tile, group tile, row mod 32, row bank, group mod 4.
        scales = scales.transpose(0, 1, 4, 3, 2, 5).reshape(blocks.shape[:-1])
    lanes = np.stack((blocks & 15, blocks >> 4), axis=-1).reshape(*blocks.shape[:-1], 32)
    fp4 = lanes.view(ml.float4_e2m1fn).astype(np.float64)
    factors = scales.view(ml.float8_e8m0fnu).astype(np.float64)
    weights = (fp4 * factors[..., None]).reshape(blocks.shape[1], -1)
    return weights, bias[0].astype(np.float64), scales[0]


def ticks(weights, bias, vector):
    # All individual decoded values here are representable in binary64.
    # Perform the dot in rationals, with no floating-point accumulation.
    exact = Fraction(float(bias))
    for w, x in zip(weights, vector, strict=True):
        exact += Fraction(float(w)) * Fraction(float(x))
    scaled = exact * 2**266
    require(scaled.denominator == 1, "unexpected tick scale")
    return scaled.numerator


def run(name, tmp):
    _, src, dst = pair.unbundle((FIXTURE / f"{name}.json").read_bytes())
    a, original_bias, scales = decode(src, target=False)
    b, target_bias, tiled = decode(dst, target=True)
    require(a.shape == (66, 160) and b.shape == (128, 256), "incorrect SDK shapes")
    rows = np.arange(66) // 2 + (np.arange(66) % 2) * 64
    np.testing.assert_array_equal(original_bias, target_bias[rows], strict=True)
    np.testing.assert_array_equal(b[rows, 160:], np.zeros((66, 96)), strict=True)
    expected = np.full_like(tiled, 127)
    expected[rows, :5] = scales
    require(np.count_nonzero(tiled != expected) == (0 if name == "tiled" else 387),
            "unexpected count of changed scales")
    if name == "tiled":
        np.testing.assert_array_equal(a, b[rows, :160], strict=True)
        np.testing.assert_array_equal(scales, tiled[rows, :5], strict=True)
        padding = np.setdiff1d(np.arange(128), rows)
        require(not np.any(b[padding]) and not np.any(target_bias[padding]), "nonzero padded row")
    else:
        require(scales[64, 0] == 121 and tiled[32, 0] == 122, "wrong mutation")
        np.testing.assert_array_equal(a[64, :32] * 2, b[32, :32], strict=True)
        require(np.any(a[64, :32] != 0), "a double of all zeros is uninformative")

    source_file, target_file, x_file = tmp / "source", tmp / "target", tmp / "input"
    source_file.write_bytes(src)
    target_file.write_bytes(dst)
    x = np.array([1, -2, 0.5, 0, -0.25, 4, -1, 3] * 32, dtype=ml.bfloat16)
    x_file.write_bytes(x.tobytes())
    changed = 0
    for row, physical in enumerate(rows):
        left = ticks(a[row], original_bias[row], x[:160])
        right = ticks(b[physical], target_bias[physical], x)
        code, report = mx.convert("probe", source_file, target_file, extra=(0, row, x_file))
        require(code == int(left != right) and report["target_row"] == physical and
                report["tick_exponent"] == -266 and int(report["source_ticks"]) == left and
                int(report["target_ticks"]) == right, f"exact row {row} differs from SDK oracle")
        changed += int(left != right)
    require(changed == (61 if name == "row-major" else 0), "unexpected affine agreement")
    return changed


def full(directory, tmp):
    """Independent decoding of all live lanes and reconstruction of the scale-layout mutation."""
    source = directory / "source.safetensors"
    a, bias, scales = decode(source.read_bytes(), target=False)
    require(a.shape == (5760, 2880), "expected one complete expert")
    rows = np.arange(5760) // 2 + (np.arange(5760) % 2) * 2880
    expected = np.full((5760, 92), 127, dtype=np.uint8)
    expected[rows, :90] = scales
    x = np.array([1, -2, 0.5, 0, -0.25, 4, -1, 3] * 368, dtype=ml.bfloat16)
    x_file = tmp / "input"
    x_file.write_bytes(x.tobytes())
    for name in ("tiled", "row-major"):
        path = directory / (name + ".safetensors")
        b, target_bias, tiled = decode(path.read_bytes(), target=True)
        require(b.shape == (5760, 2944), "expected all padded rows and columns")
        np.testing.assert_array_equal(bias, target_bias[rows], strict=True)
        require(not np.any(b[:, 2880:]), "nonzero padded weight")
        count = int(np.count_nonzero(tiled != expected))
        require(count == (0 if name == "tiled" else 236900), "wrong scale count")
        # Independently recover the matrix produced by interpreting the row-major
        # bytes as tiles, then check each exponent's effect on the FP4 lanes.
        matrix = expected if name == "tiled" else expected.reshape(
            45, 23, 32, 4, 4).transpose(0, 3, 2, 1, 4).reshape(5760, 92)
        np.testing.assert_array_equal(tiled, matrix, strict=True)
        changed = 0
        for start in range(0, 5760, 128):
            sl = slice(start, start + 128)
            wanted = a[sl].reshape(128, 90, 32)
            actual = b[rows[sl], :2880].reshape(128, 90, 32)
            delta = matrix[rows[sl], :90].astype(np.int16) - scales[sl]
            np.testing.assert_array_equal(np.ldexp(wanted, delta[..., None]), actual, strict=True)
            changed += int(np.count_nonzero(wanted != actual))
        require(changed == (6176186 if name == "row-major" else 0), "wrong changed lane count")
        if name == "row-major":
            require((a[64, 0], b[32, 0]) == (-3 / 64, -3 / 32), "wrong first lane")
        for index in (0, 64, 65, 5759):
            physical = rows[index]
            before = ticks(a[index], bias[index], x[:2880])
            after = ticks(b[physical], target_bias[physical], x)
            code, report = mx.convert("probe", source, path, extra=(0, index, x_file))
            require(code == int(before != after) and report["target_row"] == physical and
                    report["tick_exponent"] == -266 and int(report["source_ticks"]) == before and
                    int(report["target_ticks"]) == after, "wrong affine probe result")
        print(f"{name}: {a.size} lanes and 4 exact probes checked, "
              f"{count} scales and {changed} live weights changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, help="directory produced by gpt_oss.py --save-full")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if args.full is None:
            for name in ("tiled", "row-major"):
                changed = run(name, Path(tmp))
                print(f"{name}: 66 exact source/target probes checked, {changed} outputs changed")
        else:
            full(args.full, Path(tmp))
    print(f"Safetensors {safetensors.__version__}, ml_dtypes {ml.__version__}, NumPy {np.__version__}")
