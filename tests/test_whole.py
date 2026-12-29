"""Exercise row and tile replay, including deliberately false kernel claims."""

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from check import fixture, source
from reference import rearrange

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_pair as pair
import mx
import row_words
import tensors as st

CLI = ROOT / "scripts/check_pair.py"
FIXTURE = ROOT / "examples/pair"


class Whole(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def cli(self, status, *args):
        result = subprocess.run([sys.executable, "-S", CLI, *args], capture_output=True,
                                cwd=self.work)
        self.assertEqual(result.returncode, status, result.stderr[:500])
        if status == 2:
            self.assertEqual(result.stdout, b"")
            self.assertIn(b"certificate mismatch", result.stderr)
        else:
            self.assertFalse(result.stderr)
        return result.stdout

    def request(self, dims, fields, target=None):
        src, dst = self.work / "source", self.work / "target"
        source(src, dims, fields, layer=3, hf=True)
        if target is None:
            target = rearrange(fields, *dims.args)
        st.write(dst, [(k, dt, shape, data) for k, (dt, shape), data in
                       zip(mx.TARGET, dims.schema(True), target, strict=True)], dims.metadata(3))
        return pair.bundle(src.read_bytes(), dst.read_bytes(), 3)

    def test_multiexpert_physical_bytes_and_binding(self):
        # Four row tiles, three column tiles, both padding directions.
        dims = mx.Shape(2, 65, 9)
        fields = fixture(dims, 7)
        # An unaligned run of eight ones is legal. Code 255 is illegal.
        fields = fields[0], b"\xfe\x01" + fields[1][2:], fields[2]
        raw = self.request(dims, fields)
        case = self.work / "request.json"
        case.write_bytes(raw)
        proof = self.cli(0, "--emit-lean", case)
        self.assertIn(b"Image.accepted dims src dst allRows", proof)
        self.assertIn(b"theorem allRows_384", proof)
        literals = iter(re.findall(rb"\(Image\.one (0x[0-9a-f]+)\)", proof))
        for data, n in zip(fields + rearrange(fields, *dims.args),
                           (144, 9, 2, 192, 512, 2), strict=True):
            recovered = b"".join(int(next(literals), 16).to_bytes(n, "little")
                                 for _ in range(len(data) // n))
            self.assertEqual(recovered, data)
        self.assertIsNone(next(literals, None))
        saved = self.work / "saved.lean"
        saved.write_bytes(proof)
        self.assertTrue(json.loads(self.cli(0, "--verify-lean", saved, case))["certificate_verified"])
        case.write_bytes(raw + b"\n")
        self.cli(2, "--verify-lean", saved, case)
        case.write_bytes(raw)
        marker = self.work / "untrusted"
        saved.write_bytes(proof + f'#eval IO.FS.writeFile "{marker}" "bad"\n'.encode())
        self.cli(2, "--verify-lean", saved, case)
        self.assertFalse(marker.exists())

    def test_replay_checkpoint(self):
        for name, status in (("tiled", 0), ("row-major", 1)):
            case = FIXTURE / f"{name}.json"
            proof = self.cli(status, "--row-words", "--emit-lean", case)
            self.assertIn(b"Image.targetTables", proof)
            if status:
                self.assertIn(b"theorem changed", proof)
                self.assertIn(b"theorem coordinates", proof)
                self.assertIn(b"theorem doubled", proof)
            saved = self.work / f"{name}.lean"
            saved.write_bytes(proof)
            self.cli(status, "--row-words", "--verify-lean", saved, case)
            self.cli(2, "--verify-lean", saved, case)

    def test_rejected_on_late_padding_error(self):
        dims = mx.Shape(2, 65, 5)
        src = fixture(dims, 77)
        target = rearrange(src, *dims.args)
        dst = (*target[:2], target[2][:-1] + b"\x01")
        raw = self.request(dims, src, dst)
        code, detail, proof = pair.regenerate(raw, rows=True)
        self.assertEqual((code, detail["field"], detail["byte"], detail["padding"]),
                         (1, "w13_bias", 1023, True))
        pair.replay(proof)

    def test_zeros_do_not_claim_change(self):
        dims = mx.Shape(1, 1, 1)
        src = bytes(32), bytes([123, 124]), bytes(4)
        target = rearrange(src, *dims.args)
        dst = target[0], b"\x7c" + target[1][1:], target[2]
        code, _, proof = pair.regenerate(self.request(dims, src, dst), rows=True)
        self.assertEqual(code, 1)
        self.assertIn(b"theorem doubled", proof)
        self.assertNotIn(b"theorem changed", proof)
        pair.replay(proof)

    def test_kernel_rejects_false_templates(self):
        _, _, good = pair.regenerate((FIXTURE / "tiled.json").read_bytes(), rows=True)
        _, _, bad = pair.regenerate((FIXTURE / "row-major.json").read_bytes(), rows=True)
        # Force acceptance with the injected row-major scales, bypassing the CLI verdict.
        forced = bad.split(b"theorem extents_0", 1)[0] + b"theorem extents_0" + (
            good.split(b"theorem extents_0", 1)[1])
        with self.assertRaisesRegex(ValueError, "is false"):
            pair.replay(forced)
        # Change the first subtree length without adding any physical words.
        malformed = good.replace(b"Image.join 16 16", b"Image.join 17 16", 1)
        self.assertNotEqual(malformed, good)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            pair.replay(malformed)
        # Both images agree, but the last live E8M0 or BF16 code is nonfinite.
        dims, a, _ = pair.extract(*pair.unbundle((FIXTURE / "tiled.json").read_bytes()))
        for src in ((a[0], a[1][:-1] + b"\xff", a[2]),
                    (a[0], a[1], a[2][:-2] + b"\x80\x7f")):
            dst = rearrange(src, *dims.args)
            false_claim = (good.split(b"def src_blocks", 1)[0] +
                           row_words.declarations(dims, src, dst).encode() +
                           b"\ntheorem allRows_0" + good.split(b"theorem allRows_0", 1)[1])
            with self.assertRaisesRegex(ValueError, "is false"):
                pair.replay(false_claim)


if __name__ == "__main__":
    unittest.main(verbosity=2)
