"""Offline checks of physical shard reads, probe evidence and byte-bound replay."""

import base64
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "examples/shards"
CLI = ROOT / "scripts/check_shards.py"
sys.path.insert(0, str(ROOT / "scripts"))

import check_shards as api
import mx
import tensors as st
from repartition import verify_repartition


def encode(data):
    return base64.b64encode(data).decode()


def replace(encoded, field, offset, replacement):
    data = bytearray(base64.b64decode(encoded))
    fields, _ = st.read_header(io.BytesIO(data), len(data))
    i = fields[field].start + offset
    data[i:i + len(replacement)] = replacement
    return encode(data)


def custom(directory, experts, groups, widths):
    """Independent writer, including subnormals, signed zeros and several experts."""
    dims = mx.Shape(experts, 1, groups)
    length = 32 * groups
    rows = experts * 2
    lane = length - 1

    def save(name, fields):
        path = directory / name
        st.write(path, fields, {})
        return encode(path.read_bytes())

    def bf(x):
        # Exact f32 upper half. All generated values fit BF16 without rounding.
        data = struct.pack("<f", x)
        assert data[:2] == b"\0\0"
        return data[2:]

    def tick(x):
        p, q = x.as_integer_ratio()
        return (p << 133) // q

    blocks, scales, weights = bytearray(), bytearray(), []
    bias = [-0.0, 0.5, -1.0, 2.0**-133][:rows]
    for row in range(rows):
        w = []
        for group in range(groups):
            scale = (0, 127, 122, 252)[(row + group) % 4]
            scales.append(scale)
            codes = [(row * 3 + group + k) % 16 for k in range(32)]
            for lo, hi in zip(codes[::2], codes[1::2], strict=True):
                blocks.append(lo | (hi << 4))
            for code in codes:
                v = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)[code % 8]
                w.append(math.ldexp(-v if code >= 8 else v, scale - 127))
        weights.append(w)
    source = (bytes(blocks), bytes(scales), b"".join(map(bf, bias)))
    keys = mx.names(17, hf=True)
    raw = save("custom", [(key, dt, shape, data) for key, (dt, shape), data in
                          zip(keys, dims.schema(False), source, strict=True)])
    start, shards, pre_ones, pre_basis = 0, [], [], []
    for rank, width in enumerate(widths):
        data = b"".join(bf(weights[2 * e + r][k]) for e in range(experts)
                        for k in range(start, start + width) for r in range(2))
        local_bias = bias if rank == 0 else [0.0] * rows
        shards.append(save(f"rank-{rank}", [("weight", "BF16", (experts, width, 2), data),
                                            ("bias", "BF16", (experts, 2), b"".join(map(bf, local_bias)))]))
        pre_ones.append([str(tick(b) + sum(map(tick, w[start:start + width])))
                         for w, b in zip(weights, local_bias, strict=True)])
        pre_basis.append([str(tick(b) + (tick(w[lane]) if start <= lane < start + width else 0))
                          for w, b in zip(weights, local_bias, strict=True)])
        start += width
    ones = [str(tick(b) + sum(map(tick, w))) for w, b in zip(weights, bias, strict=True)]
    basis = [str(tick(b) + tick(w[lane])) for w, b in zip(weights, bias, strict=True)]
    return dict(format="mxfp4-bf16-shards-v1", source=raw, layer=17, shards=shards, lane=lane,
                probes=dict(full_ones=ones, local_ones=ones, full_basis=basis, local_basis=basis,
                            partial_ones=pre_ones, partial_basis=pre_basis))


class ShardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.good = (HERE / "split.json").read_bytes()

    def cli(self, expected, *args, error=None):
        p = subprocess.run([sys.executable, "-S", CLI, *args], cwd=self.work, capture_output=True)
        self.assertEqual(p.returncode, expected, (p.stderr, p.stdout[:300]))
        if expected == 2:
            self.assertEqual(p.stdout, b"")
            self.assertNotIn(b"Traceback", p.stderr)
            self.assertIn(error or b"check_shards:", p.stderr)
            return None
        self.assertEqual(p.stderr, b"")
        return json.loads(p.stdout)

    def check(self, value, expected=None):
        path = self.work / "edited.json"
        path.write_text(json.dumps(value))
        report = self.cli(int(expected is not None), path)
        self.assertEqual(report.get("error"), expected)
        return report

    def test_real_captures_and_crossed_certificates(self):
        records = []
        for case, status, width, size in (("split", 0, [21, 53, 22], 192),
                                          ("alternate", 0, [33, 17, 14], 256),
                                          ("misaligned", 1, [21, 53, 22], 192)):
            src, cert = HERE / f"{case}.json", self.work / f"{case}.lean"
            records.append((src, cert))
            report = self.cli(status, src, "--write", cert)
            self.assertEqual(report, self.cli(status, src, "--verify", cert))
            self.assertEqual(report["sha256"], hashlib.sha256(src.read_bytes()).hexdigest())
            self.assertTrue(report["probes_match"])
            self.assertEqual((report["words"], report["widths"]), (size, width))
            self.assertEqual((report["ones_changes"], report["basis_changes"]), (0, status * 2))
            self.assertEqual((report["word_mismatches"], report["numeric_mismatches"]),
                             (status * 99, status * 98))
            self.assertIn(b"theorem reduced", cert.read_bytes())
            if status:
                self.assertEqual(report, self.cli(1, src))
                self.assertEqual((report["error"], report["global_k"], report["rank"]),
                                 ("weight_mismatch", 21, 1))
                self.assertIn(b"theorem discrepancy", cert.read_bytes())
                self.assertIn(b"theorem collision", cert.read_bytes())
            else:
                self.assertIn(b"theorem result", cert.read_bytes())
                self.assertIn(b"theorem bf16Inputs", cert.read_bytes())

            # Newline-only edits preserve every typed value but change the binding.
            moved = self.work / "copy.json"
            moved.write_bytes(src.read_bytes())
            self.assertEqual(report, self.cli(status, moved, "--verify", cert))
            moved.write_bytes(src.read_bytes() + b"\n")
            self.cli(2, moved, "--verify", cert, error=b"certificate mismatch")
            changed = cert.with_suffix(".other")
            self.cli(status, moved, "--write", changed)
            self.assertEqual(cert.read_bytes().split(b"\n", 1)[1],
                             changed.read_bytes().split(b"\n", 1)[1])
            self.cli(2, src, "--verify", changed, error=b"certificate mismatch")
        for src, own in records:
            for _, cert in records:
                if own != cert:
                    self.cli(2, src, "--verify", cert, error=b"certificate mismatch")

    def test_untrusted_text_is_inert(self):
        src, cert = self.work / "input.json", self.work / "candidate.lean"
        marker = self.work / "executed"
        text = f'\n#eval IO.FS.writeFile "{marker}" "unexpected"\n'
        src.write_text(json.dumps(dict(json.loads(self.good), notice=text)))
        self.cli(0, src, "--write", cert)
        safe = cert.read_bytes()
        self.assertNotIn(text.encode(), safe)
        self.cli(2, src, "--write", cert)
        self.assertEqual(cert.read_bytes(), safe)
        for data in (safe[:-1], safe + text.encode()):
            cert.write_bytes(data)
            self.cli(2, src, "--verify", cert, error=b"certificate mismatch")
            self.assertEqual(cert.read_bytes(), data)
        self.assertFalse(marker.exists())

    def test_forged_acceptance_fails_in_kernel(self):
        # Only use the trusted issuer template with an intentionally false claim.
        bad = (HERE / "misaligned.json").read_bytes()
        t = api.parse(bad)
        forged = dict(api.analyze(t), accepted=True, sha256=hashlib.sha256(bad).hexdigest())
        with self.assertRaisesRegex(ValueError, "is false"):
            api.kernel(api.certificate(t, forged))

    def test_arbitrary_physical_inputs(self):
        for e, groups, widths in ((2, 2, [1] * 64), (1, 32, [1024]), (2, 3, [31, 1, 1, 62, 1])):
            with tempfile.TemporaryDirectory(dir=self.work) as d:
                value = custom(Path(d), e, groups, widths)
                self.assertEqual(self.check(value)["words"], e * 2 * groups * 32)

    def test_repartition(self):
        def request(widths):
            with tempfile.TemporaryDirectory(dir=self.work) as d:
                return json.dumps(custom(Path(d), 2, 2, widths)).encode()

        verify_repartition(request([1, 31, 32]), request([17, 14, 31, 2]))

    def test_signed_zero_and_rank_bias(self):
        obj = json.loads(self.good)
        # Source row 0, first low nibble encodes negative zero.
        obj["shards"][0] = replace(obj["shards"][0], "weight", 0, b"\0\0")
        report = self.check(obj, "zero_sign")
        self.assertTrue(report["probes_match"])
        self.assertEqual((report["word_mismatches"], report["numeric_mismatches"]), (1, 0))
        obj = json.loads(self.good)
        bias = api.parse(self.good).bias
        obj["shards"][1] = replace(obj["shards"][1], "bias", 0, bias)
        self.assertEqual(self.check(obj, "bias_ownership")["basis_changes"], 2)

    def test_missing_rank_nonfinite_and_corrupt_probe(self):
        obj = json.loads(self.good)
        obj["shards"].pop()
        for name in api.PARTIALS:
            obj["probes"][name].pop()
        self.check(obj, "k_coverage")
        for layer, key, word, error in ((None, mx.names(0)[1], b"\xff", "nonfinite_scale"),
                                         (None, mx.names(0)[2], b"\xff\x7f", "nonfinite_source_bias"),
                                         (1, "weight", b"\x80\x7f", "nonfinite_weight"),
                                         (2, "bias", b"\x80\xff", "nonfinite_bias")):
            obj = json.loads(self.good)
            if layer is None:
                obj["source"] = replace(obj["source"], key, 0, word)
            else:
                obj["shards"][layer] = replace(obj["shards"][layer], key, 0, word)
            self.check(obj, error)
        obj = json.loads(self.good)
        # Preserve the sum of the measured partials and every final value.
        pre = obj["probes"]["partial_ones"]
        pre[1][0], pre[2][0] = pre[2][0], pre[1][0]
        self.assertEqual(self.check(obj, "probe_mismatch")["probe"], "partial_ones")

    def test_single_bit_sweep(self):
        # Exercise the independent adapter on every payload bit. Kernel replays
        # for selected fault classes run in the other tests.
        obj = json.loads(self.good)
        count = 0
        ranks = [(obj["shards"], r) for r in range(len(obj["shards"]))]
        for data, key in [(obj, "source")] + ranks:
            original = data[key]
            raw = bytearray(base64.b64decode(original))
            fields, _ = st.read_header(io.BytesIO(raw), len(raw))
            for name, desc in fields.items():
                for i in range(desc.start, desc.start + desc.size):
                    for bit in range(8):
                        raw[i] ^= 1 << bit
                        data[key] = encode(raw)
                        report = api.analyze(api.parse(json.dumps(obj).encode()))
                        self.assertFalse(report["accepted"], (key, name, i, bit))
                        self.assertNotEqual(report["error"], "probe_mismatch")
                        raw[i] ^= 1 << bit
                        count += 1
            data[key] = original
        self.assertEqual(count, 4016)

    def test_malformed_inputs(self):
        obj = json.loads(self.good)
        shards, probes = obj["shards"], obj["probes"]
        bad = [dict(lane=True), dict(lane=96), dict(layer=-1), dict(shards=[]), dict(shards=shards * 22),
               dict(shards=[obj["source"]]), dict(source=obj["source"] + " "),
               dict(source=encode(b"\0" * 8)), dict(other=1), dict(probes={}),
               dict(probes=dict(probes, full_ones=["-0", "1"])),
               dict(probes=dict(probes, local_ones=[0, 0])),
               dict(probes=dict(probes, partial_ones=[["0", "0"]]))]
        path = self.work / "malformed.json"
        for raw in [b"null", b"\xff", self.good[:-1] + b" " * api.MAX_JSON,
                    self.good.replace(b'"lane":', b'"lane":0,"lane":'),
                    *(json.dumps(dict(obj, **patch)).encode() for patch in bad)]:
            path.write_bytes(raw)
            self.cli(2, path)

    def test_embedded_headers(self):
        # Keep every tensor and probe intact while changing only the JSON header.
        request, proof = self.work / "edited.json", self.work / "Proof.lean"
        for side in ("source", "rank"):
            obj = json.loads(self.good)
            files, key = (obj, "source") if side == "source" else (obj["shards"], 0)
            raw = base64.b64decode(files[key])
            start = 8 + int.from_bytes(raw[:8], "little")
            header = raw[8:start].rstrip()

            def install(text):
                padded = text + b" " * (-len(text) % 8)
                files[key] = encode(len(padded).to_bytes(8, "little") + padded + raw[start:])
                request.write_text(json.dumps(obj))

            self.assertIn(b'"data_offsets":[0,', header)
            for bad in (
                header.replace(b'"data_offsets":[0,', b'"data_offsets":[-0,', 1),
                br'{"__metadata__":{"\ud800":"x"},' + header[1:],
                br'{"__metadata__":{"x":"\udfff"},' + header[1:],
            ):
                install(bad)
                self.cli(2, request, "--write", proof)
                self.assertFalse(proof.exists())
            # A paired escape and a literal backslash are both legal JSON strings.
            install(br'{"__metadata__":{"\ud800\udc00":"\\ud800"},' + header[1:])
            self.assertTrue(self.cli(0, request)["accepted"])


if __name__ == "__main__":
    unittest.main()
