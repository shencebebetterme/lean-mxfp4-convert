"""Offline acceptance, mutation and independent differential checks."""

from __future__ import annotations

import io
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from reference import rearrange, ticks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import mx
import tensors as st


def fixture(d: mx.Shape, seed: int):
    rng = random.Random(seed)
    n = d.experts * d.width * 2
    # Force scale extremes, both signs of zero and BF16 subnormal inputs.
    blocks = rng.randbytes(n * d.groups * 16)
    scales = bytes([0, 254]) + bytes(rng.randrange(255) for _ in range(n * d.groups - 2))
    bias = b"\0\x80\x01\0" + b"".join(
        (rng.choice([0, 32768]) + rng.randrange(0x7F80)).to_bytes(2, "little") for _ in range(n - 2)
    )
    return blocks, scales, bias


def source(path, d, fields, layer=0, hf=False):
    keys = mx.names(layer, hf)
    records = [(k, dt, shape, dat) for k, (dt, shape), dat in zip(keys, d.schema(False), fields)]
    # Shuffled records and an unrelated scalar force actual offset extraction.
    records.insert(1, ("unrelated", "F32", (), b"\0" * 4))
    st.write(path, records[::-1], {"seed": "test"})


def load(path, keys):
    with st.opened(path) as (f, desc, _):
        fields = []
        for key in keys:
            t = desc[key]
            f.seek(t.start)
            fields.append(f.read(t.size))
    return tuple(fields)


def flip(src, dst, field, offset, mask=1):
    with st.opened(src) as (_, desc, _):
        position = desc[field].start + offset
    out = bytearray(src.read_bytes())
    out[position] ^= mask
    dst.write_bytes(out)


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "source.safetensors"
        self.dst = self.root / "target.safetensors"
        self.bad = self.root / "mutant.safetensors"

    def cli(self, status, *args):
        proc = subprocess.run(
            [sys.executable, "-S", ROOT / "scripts/mx.py", *map(str, args)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, status, (args, proc.stdout, proc.stderr))
        self.assertEqual(proc.stderr, "")
        out = json.loads(proc.stdout)
        self.assertIs(out["ok"], status == 0)
        return out

    def test_one_bit_example(self):
        proc = subprocess.run(
            [sys.executable, "-S", ROOT / "examples/one_bit.py", "--out", self.root],
            check=True,
            capture_output=True,
            text=True,
        )
        report = json.loads(proc.stdout)
        self.assertTrue(report["probe"]["ok"])
        self.assertFalse(report["bf16"]["ok"])
        self.assertFalse(report["check"]["ok"])
        self.assertEqual(report["check"]["expected"], 33)
        self.assertEqual(report["check"]["actual"], 49)
        self.assertEqual(Path(report["check"]["certificate"]), self.root / "Witness.lean")
        self.assertTrue((self.root / "Witness.lean").is_file())

    def test_differential(self):
        # Exact and partial tile boundaries, multiple row tiles, columns and experts.
        shapes = [
            (1, 1, 1),
            (3, 3, 5),
            (2, 63, 3),
            (1, 64, 4),
            (1, 65, 9),
            (2, 127, 8),
            (2, 128, 4),
            (2, 129, 7),
            (1, 7, 90),
            (1, 256, 16),
        ]
        for index, args in enumerate(shapes):
            d = mx.Shape(*args)
            ref = fixture(d, index)
            src = self.root / f"{index}.input"
            dst = self.root / f"{index}.candidate"
            restored = self.root / f"{index}.restored"
            source(src, d, ref, index, index % 2)
            with self.subTest(shape=args):
                self.assertEqual(mx.convert("pack", src, dst, index)[0], 0)
                self.assertEqual(load(dst, mx.TARGET), rearrange(ref, *args))
                self.assertEqual(mx.convert("check", src, dst, index)[0], 0)
                self.assertEqual(mx.convert("unpack", dst, restored)[0], 0)
                self.assertEqual(load(restored, mx.names(index)), ref)
                for expert, i in [(0, 0), (0, 1), (d.experts - 1, 2 * d.width - 1)]:
                    code, r = mx.convert("probe", src, dst, index, (expert, i))
                    self.assertEqual(code, 0)
                    expected = ticks(ref, 2 * d.width * expert + i, d.groups)
                    self.assertEqual(int(r["source_ticks"]), expected)
                    self.assertEqual(int(r["target_ticks"]), expected)

    def test_cli(self):
        demo = self.cli(0, "demo", "--out", self.root)
        self.assertEqual(demo["live_coefficients"], 2880)
        self.assertEqual(demo["target_bytes"], 52992)
        self.cli(0, "check", self.src, self.dst)
        self.cli(0, "unpack", self.dst, self.bad)
        self.assertEqual(self.src_payload(), load(self.bad, mx.names(0)))
        original = self.dst.read_bytes()
        self.cli(2, "pack", self.src, self.dst)
        self.assertEqual(self.dst.read_bytes(), original)
        self.cli(2, "probe", self.src, self.dst, "--expert", 3, "--row", 0)
        self.cli(2, "probe", self.src, self.dst, "--expert", 1, "--row", 6)
        self.cli(2, "check", self.src, self.dst, "--layer", 1)
        p = self.cli(0, "probe", self.src, self.dst, "--expert", 2, "--row", 1)
        self.assertEqual(p["target_row"], 64)

    def src_payload(self):
        return load(self.src, mx.names(0))

    def test_source_controls(self):
        d = mx.Shape(1, 1, 1)
        b, s, a = fixture(d, 7)
        for bad_scales, bad_bias, expected in [
            (b"\xff\0", a, "nonfinite_e8m0"),
            (s, b"\0\0\x80\x7f", "nonfinite_bf16"),
            (s, b"\xc0\xff\0\0", "nonfinite_bf16"),
        ]:
            path = self.root / expected
            path.unlink(missing_ok=True)
            source(path, d, (b, bad_scales, bad_bias))
            error = self.cli(2, "pack", path, self.dst)
            self.assertEqual(error["error"], expected)
            self.assertFalse(self.dst.exists())

    def test_first_error_and_padding(self):
        mx.demo(self.root)
        # Target physical offsets, then matching source offsets or None for padding.
        for field, off, original in [
            ("w13_blocks", 0, 0),
            ("w13_blocks", 128, 160),
            ("w13_blocks", 8192, 80),
            ("w13_blocks", 16384, 480),
            ("w13_blocks", 80, None),
            ("w13_blocks", 384, None),
            ("w13_scales", 0, 0),
            ("w13_scales", 8, 5),
            ("w13_scales", 16, 10),
            ("w13_scales", 512, 4),
            ("w13_scales", 1024, 30),
            ("w13_scales", 4, None),
            ("w13_scales", 513, None),
            ("w13_bias", 0, 0),
            ("w13_bias", 129, 3),
            ("w13_bias", 6, None),
        ]:
            flip(self.dst, self.bad, field, off)
            code, report = mx.convert("check", self.src, self.bad)
            self.assertEqual(code, 1)
            self.assertEqual((report["field"], report["byte"]), (field, off))
            self.assertEqual(report["source_byte"], original)
            self.assertIs(report["padding"], original is None)
            self.assertEqual(report["actual"] ^ report["expected"], 1)
        self.cli(1, "unpack", self.bad, self.root / "padded-invalid")
        self.assertFalse((self.root / "padded-invalid").exists())
        flip(self.dst, self.bad, "w13_bias", 1)
        flip(self.bad, self.bad, "w13_blocks", 10)
        flip(self.bad, self.bad, "w13_blocks", 3)
        r = self.cli(1, "check", self.src, self.bad)
        self.assertEqual((r["field"], r["byte"]), ("w13_blocks", 3))

    def test_nondetection_by_a_single_dot(self):
        mx.demo(self.root)
        # Source lane 125 has zero activation. Flipping the high nibble there
        # leaves the dot unchanged even though one live coefficient differs.
        flip(self.dst, self.bad, "w13_blocks", 125 // 2, 16)
        self.cli(0, "probe", self.src, self.bad, "--expert", 0, "--row", 0)
        r = self.cli(1, "check", self.src, self.bad)
        self.assertEqual(r["source_byte"], 62)
        flip(self.dst, self.bad, "w13_bias", 0)
        r = self.cli(1, "probe", self.src, self.bad, "--expert", 0, "--row", 0)
        self.assertNotEqual(r["source_ticks"], r["target_ticks"])

    def test_bf16_probe(self):
        d = mx.Shape(2, 3, 5)
        src = fixture(d, 41)
        source(self.src, d, src)
        self.cli(0, "pack", self.src, self.dst)
        path = self.root / "x.raw"
        # Include both zero signs, least subnormal and the largest finite value.
        words = [0, 0x8000, 1, 0x7F7F, 0x8080, 0xBF81, 0x3F80, 0xFF7F]
        live = b"".join(w.to_bytes(2, "little") for w in words * (d.groups * 4))
        tail = b"\x80\x3f" * ((d.cols - d.groups) * 32)
        for e, i in ((0, 0), (0, 1), (1, 5)):
            args = ("probe", self.src, self.dst, "--expert", e, "--row", i, "--bf16", path)
            expected = ticks(src, e * d.width * 2 + i, d.groups, live)
            for vector in (live, live + tail):
                path.write_bytes(vector)
                out = self.cli(0, *args)
                self.assertEqual(out["tick_exponent"], -266)
                self.assertEqual(int(out["source_ticks"]), expected)
                self.assertEqual(int(out["target_ticks"]), expected)
        for data in (live[:-1], live + tail + b"a", live + tail[:-2] + b"\x80\x7f"):
            path.write_bytes(data)
            self.cli(2, *args)
        # An altered live byte can be distinguished by an actual input even
        # though its deterministic sample component vanishes.
        mx.demo(self.root / "demo")
        a = self.root / "demo/source.safetensors"
        flip(self.root / "demo/target.safetensors", self.bad, "w13_blocks", 62, 16)
        path.write_bytes(b"\x80\x3f" * 160)
        change = self.cli(1, "probe", a, self.bad, "--expert", 0, "--row", 0, "--bf16", path)
        self.assertEqual(int(change["target_ticks"]) - int(change["source_ticks"]), 2**264)

    def test_negative_zero(self):
        d = mx.Shape(1, 1, 1)
        source(self.src, d, (bytes(32), bytes([127, 127]), bytes(4)))
        self.cli(0, "pack", self.src, self.dst)
        for field, offset, mask in [("w13_blocks", 0, 8), ("w13_bias", 1, 128)]:
            flip(self.dst, self.bad, field, offset, mask)
            self.cli(0, "probe", self.src, self.bad, "--expert", 0, "--row", 0)
            self.cli(1, "check", self.src, self.bad)

    def test_export(self):
        mx.demo(self.root)
        proof = self.root / "Witness.lean"
        self.cli(0, "check", self.src, self.dst, "--certificate", proof)
        self.assertFalse(proof.exists())
        for field, off in [
            ("blocks", 8192),
            ("scales", 16),
            ("bias", 129),
            ("blocks", 80),
            ("scales", 513),
            ("bias", 6),
        ]:
            flip(self.dst, self.bad, "w13_" + field, off)
            proof.unlink(missing_ok=True)
            r = self.cli(1, "check", self.src, self.bad, "--certificate", proof)
            self.assertEqual(r["certificate"], str(proof))
            self.assertIn("theorem reject", proof.read_text(encoding="utf-8"))
        text = proof.read_text(encoding="utf-8")
        # Lie about padding by changing the address to a live slot.
        altered = text.replace("⟨6,", "⟨0,")
        self.assertNotEqual(text, altered)
        proof.write_text(altered, encoding="utf-8")
        p = subprocess.run(
            ["lake", "env", "lean", proof], cwd=ROOT, check=False, capture_output=True
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(b"decide", p.stdout + p.stderr)

    def test_raw_shape_and_lengths(self):
        for count in (31, 33):
            (self.root / "blocks.raw").write_bytes(bytes(count))
            result = subprocess.run(
                [mx.EXE, "pack", "1", "1", "1", self.root, self.bad],
                check=False,
                stdout=subprocess.PIPE,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("expected 32 bytes", json.loads(result.stdout)["error"])
        for e, h, g in [(1, 0, 1), (1, 1, 0), (0, 1, 1), (2**30, 1, 1)]:
            self.assertRaises(ValueError, mx.Shape, e, h, g)

    def test_malformed_header(self):
        valid = '{"dtype":"U8","shape":[1],"data_offsets":[0,1]}'
        for bad in [
            '{"a":' + valid + ',"a":' + valid + "}",
            '{"a":' + valid + ',"b":' + valid + "}",
            '{"__metadata__":{"v":1},"a":' + valid + "}",
            '{"a":' + valid.replace("U8", "X") + "}",
            '{"a":' + valid.replace("[1]", "[true]") + "}",
            '{"a":' + valid.replace("[1]", "[2]") + "}",
            '{"a":' + valid.replace("[0,1]", "[1,2]") + "}",
            '{"a":' + valid.replace("[0,1]", "[0,false]") + "}",
            "{}",
            "[1]",
            "trash",
        ]:
            b = len(bad).to_bytes(8, "little") + bad.encode() + b"x"
            self.assertRaises(ValueError, st.read_header, io.BytesIO(b), len(b))
        self.src.write_bytes((2**60).to_bytes(8, "little"))
        self.cli(2, "pack", self.src, self.dst)

    def test_ambiguous_sources(self):
        d = mx.Shape(1, 1, 1)
        fields = fixture(d, 0)
        records = [
            (k, dt, shape, data)
            for hf in [False, True]
            for k, (dt, shape), data in zip(mx.names(2, hf), d.schema(False), fields)
        ]
        for i, subset in enumerate([records[:2], records, records[:4], records[2:]]):
            path = self.root / ("ambiguous" + str(i))
            st.write(path, subset, {})
            self.cli(2, "pack", path, self.dst, "--layer", 2)
            self.assertFalse(self.dst.exists())
        # Layer 2 and a complete layer 3 in another naming family are unambiguous.
        other = [
            (k, dt, shape, data)
            for k, (dt, shape), data in zip(mx.names(3, True), d.schema(False), fields)
        ]
        st.write(self.src, [*other, *records[:3]], {})
        self.cli(0, "pack", self.src, self.dst, "--layer", 3)
        self.cli(2, "check", self.src, self.dst, "--layer", 2)
        self.cli(0, "check", self.src, self.dst, "--layer", 3)

    def test_nonfinite_target(self):
        d = mx.Shape(1, 1, 1)
        source(self.src, d, (bytes(32), bytes([127, 127]), bytes(4)))
        self.cli(0, "pack", self.src, self.dst)
        for field, bits, issue in [
            ("w13_scales", [128], "nonfinite_e8m0"),
            ("w13_bias", [128, 127], "nonfinite_bf16"),
        ]:
            for i, mask in enumerate(bits):
                flip(self.bad if i else self.dst, self.bad, field, i, mask)
            self.cli(1, "check", self.src, self.bad)
            self.assertEqual(
                self.cli(2, "probe", self.src, self.bad, "--expert", 0, "--row", 0)["error"], issue
            )
            self.assertEqual(
                self.cli(2, "unpack", self.bad, self.root / "rejected")["error"], issue
            )
            self.assertFalse((self.root / "rejected").exists())

    def test_wrong_shape_same_extent(self):
        mx.demo(self.root)
        b = self.dst.read_bytes()
        self.assertIn(b"[3,128,8,16]", b)
        self.bad.write_bytes(b.replace(b"[3,128,8,16]", b"[3,128,16,8]"))
        self.cli(2, "check", self.src, self.bad)
        self.bad.write_bytes(b.replace(b'"groups":"5"', b'"groups":"6"'))
        self.cli(2, "check", self.src, self.bad)
        self.bad.write_bytes(b[:-1])
        self.cli(2, "check", self.src, self.bad)
        self.bad.write_bytes(b + b"\0")
        self.cli(2, "check", self.src, self.bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
