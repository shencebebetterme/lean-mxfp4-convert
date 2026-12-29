"""Decode both checkpoint excerpts independently with Rust Safetensors and ml_dtypes."""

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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("tiled", "row-major"):
            changed = run(name, Path(tmp))
            print(f"{name}: 66 exact source/target probes checked, {changed} outputs changed")
    print(f"Safetensors {safetensors.__version__}, ml_dtypes {ml.__version__}, NumPy {np.__version__}")
