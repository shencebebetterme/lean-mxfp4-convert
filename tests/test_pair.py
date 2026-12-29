"""Offline raw request binding and adversarial replay tests."""

from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples/pair"
CLI = ROOT / "scripts/check_pair.py"
sys.path.insert(0, str(ROOT / "scripts"))

import check_pair as pair
import tensors as st


class PairTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.record = FIXTURE / "tiled.json"
        self.proof = FIXTURE / "tiled.lean"
        self.layer, self.source, self.target = pair.unbundle(self.record.read_bytes())

    def cli(self, status, *args, diagnostic=None):
        result = subprocess.run([sys.executable, "-S", CLI, *args],
                                capture_output=True, cwd=self.work)
        self.assertEqual(result.returncode, status, (result.stdout[:200], result.stderr))
        if status == 2:
            self.assertEqual(result.stdout, b"")
            self.assertTrue(result.stderr)
        else:
            self.assertEqual(result.stderr, b"")
        if diagnostic:
            self.assertIn(diagnostic, result.stderr)
        return result.stdout

    def test_fixtures(self):
        for name, code in (("tiled", 0), ("row-major", 1)):
            record, cert = FIXTURE / f"{name}.json", FIXTURE / f"{name}.lean"
            self.assertEqual(self.cli(code, "--emit-lean", record), cert.read_bytes())
            report = json.loads(self.cli(code, "--verify-lean", cert, record))
            self.assertTrue(report["certificate_verified"])
            raw = record.read_bytes()
            _, source, target = pair.unbundle(raw)
            for key, data in (("request", raw), ("source", source), ("target", target)):
                self.assertEqual(report[key + "_sha256"], sha256(data).hexdigest())
            if code:
                self.assertEqual(report["error"], "byte_mismatch")
                self.assertEqual((report["field"], report["byte"], report["source_byte"]),
                                 ("w13_scales", 4, 320))
                self.assertEqual((report["expected"], report["actual"]), (121, 122))
                self.assertIn(b"theorem doubled", cert.read_bytes())
            else:
                self.assertEqual(report["live_coefficients"], 10560)
                self.assertEqual(report["target_bytes"], 17664)
                self.assertIn(b"theorem outputs", cert.read_bytes())

    def test_binding(self):
        record, proof = self.work / "case.json", self.work / "case.lean"
        marker = self.work / "executed"
        mismatch = b"certificate mismatch"
        record.write_bytes(self.record.read_bytes() + b"\n")
        self.cli(2, "--verify-lean", self.proof, record, diagnostic=mismatch)
        self.cli(2, "--verify-lean", self.proof, FIXTURE / "row-major.json", diagnostic=mismatch)
        for extra in (b"\n", f'#eval IO.FS.writeFile "{marker}" "executed"\n'.encode()):
            proof.write_bytes(self.proof.read_bytes() + extra)
            self.cli(2, "--verify-lean", proof, self.record, diagnostic=mismatch)
            self.assertFalse(marker.exists())
        # Copy the original hashes onto a different, valid proof body.
        original = self.proof.read_bytes().split(b"import ModelConversion", 1)
        other = (FIXTURE / "row-major.lean").read_bytes().split(b"import ModelConversion", 1)
        proof.write_bytes(original[0] + b"import ModelConversion" + other[1])
        self.cli(2, "--verify-lean", proof, self.record, diagnostic=mismatch)

    def test_kernel_does_not_assume_acceptance(self):
        # Construct a trusted-template proof with the wrong target literals.
        _, _, bad = pair.regenerate((FIXTURE / "row-major.json").read_bytes())
        _, _, good = pair.regenerate(self.record.read_bytes())
        false_claim = bad.split(b"def targetSlot", 1)[0] + b"theorem decision" + (
            good.split(b"theorem decision", 1)[1])
        with self.assertRaisesRegex(ValueError, "is false"):
            pair.replay(false_claim)
        forged = bad.replace(b"= 121", b"= 120", 1)
        self.assertNotEqual(forged, bad)
        with self.assertRaisesRegex(ValueError, "is false"):
            pair.replay(forged)

    def test_two_files(self):
        src, dst = self.work / "source.safetensors", self.work / "target.safetensors"
        src.write_bytes(self.source)
        dst.write_bytes(self.target)
        proof = self.work / "pair.lean"
        proof.write_bytes(self.cli(0, "--emit-lean", src, dst))
        self.cli(0, "--verify-lean", proof, src, dst)
        # Keep all six projection fields identical but change an unrelated header byte.
        altered = self.source.replace(b"Modified excerpt", b"modified excerpt")
        self.assertNotEqual(altered, self.source)
        src.write_bytes(altered)
        self.cli(2, "--verify-lean", proof, src, dst, diagnostic=b"certificate mismatch")
        src.write_bytes(self.source)
        self.cli(2, "--layer", "1", src, dst)
        dst.write_bytes(self.target + b"\n")
        self.cli(2, "--emit-lean", src, dst)

    def test_mismatch_in_each_field(self):
        record = self.work / "case.json"
        fields, _ = st.read_header(io.BytesIO(self.target), len(self.target))
        for field, live, padding in (("blocks", 0, 80), ("scales", 0, 513), ("bias", 1, 66)):
            for index, is_padding in ((live, False), (padding, True)):
                key = "w13_" + field
                data = bytearray(self.target)
                data[fields[key].start + index] ^= 1
                record.write_bytes(pair.bundle(self.source, data, self.layer))
                result = json.loads(self.cli(1, record))
                self.assertEqual((result["field"], result["byte"], result["padding"]),
                                 (key, index, is_padding))

    def test_independent_source(self):
        record = self.work / "case.json"
        fields, _ = st.read_header(io.BytesIO(self.source), len(self.source))
        for key, name in zip(pair.mx.names(0), pair.mx.TARGET, strict=True):
            changed = bytearray(self.source)
            changed[fields[key].start] ^= 1
            record.write_bytes(pair.bundle(changed, self.target, self.layer))
            self.cli(2, "--verify-lean", self.proof, record, diagnostic=b"certificate mismatch")
            result = json.loads(self.cli(1, record))
            self.assertEqual((result["field"], result["source_byte"], result["byte"]),
                             (name, 0, 0))
            self.assertEqual(result["expected"] ^ result["actual"], 1)

    def test_malformed_or_nonfinite(self):
        path = self.work / "bad.json"
        fields, _ = st.read_header(io.BytesIO(self.source), len(self.source))
        bad = bytearray(self.source)
        bad[fields["block.0.mlp.mlp1_weight.scales"].start] = 255
        for raw in (
            self.record.read_bytes().replace(b'"layer": 0', b'"layer": 0, "layer": 0'),
            self.record.read_bytes().replace(b'"layer": 0', b'"layer": false'),
            self.record.read_bytes().replace(b'"source": "', b'"source": "!'),
            self.record.read_bytes().replace(b'"notice":', b'"unknown":'),
            pair.bundle(self.source, self.target[:-1], 0),
            pair.bundle(bad, self.target, 0),
        ):
            path.write_bytes(raw)
            self.cli(2, "--emit-lean", path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
