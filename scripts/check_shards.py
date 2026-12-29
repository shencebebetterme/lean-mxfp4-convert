#!/usr/bin/env python3
"""Check transposed BF16 rank shards and replay a closed Lean certificate."""

import argparse
import base64
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

import mx
import tensors as st
from tensors import require

MAX_JSON = 512 * 1024
MAX_WORDS = 2048
MAX_RANKS = 64
OUTPUTS = ("full_ones", "local_ones", "full_basis", "local_basis")
PARTIALS = ("partial_ones", "partial_basis")
PROBES = OUTPUTS + PARTIALS


@dataclass(frozen=True)
class Shard:
    width: int
    weights: bytes
    bias: bytes


@dataclass(frozen=True)
class Trace:
    shape: mx.Shape
    blocks: bytes
    scales: bytes
    bias: bytes
    shards: list[Shard]
    lane: int
    probes: dict[str, list[int] | list[list[int]]]


def container(encoded):
    require(type(encoded) is str, "expected a base64 Safetensors container")
    data = base64.b64decode(encoded, validate=True)
    require(base64.b64encode(data).decode() == encoded, "noncanonical base64")
    fields, _ = st.read_header(io.BytesIO(data), len(data))
    return fields, {name: data[f.start:f.start + f.size] for name, f in fields.items()}


def tick(s):
    require(type(s) is str and re.fullmatch(r"0|-?[1-9][0-9]{0,95}", s), "invalid probe tick")
    return int(s)


def parse(raw):
    require(len(raw) <= MAX_JSON, "request too large")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=st._unique)
    keys = {"format", "layer", "source", "shards", "lane", "probes"}
    require(type(obj) is dict and obj.keys() in (keys, keys | {"notice"}), "invalid request keys")
    require(obj["format"] == "mxfp4-bf16-shards-v1", "unknown format")
    require(type(obj.get("notice", "")) is str, "invalid notice")
    require(type(obj["layer"]) is int and 0 <= obj["layer"] <= st.MAX_DIM, "invalid layer")
    fields, data = container(obj["source"])
    dims, names = mx.parse_source(fields, obj["layer"])
    require(set(names) == fields.keys(), "expected just the selected projection")
    e, h, g = dims.args
    rows = h * 2
    require(e * rows * g * 32 <= MAX_WORDS, "source too large")
    require(type(obj["shards"]) is list and 1 <= len(obj["shards"]) <= MAX_RANKS,
            "invalid shard count")
    shards = []
    for encoded in obj["shards"]:
        info, payload = container(encoded)
        require(info.keys() == {"weight", "bias"}, "expected exactly weight and bias on each rank")
        shape = info["weight"].shape
        require(len(shape) == 3 and shape[1] > 0, "expected [expert, K, row] with positive K")
        info["weight"].check("weight", "BF16", (e, shape[1], rows))
        info["bias"].check("bias", "BF16", (e, rows))
        shards.append(Shard(shape[1], payload["weight"], payload["bias"]))
    require(sum(p.width for p in shards) * e * rows <= MAX_WORDS, "rank tensors too large")
    lane, obs = obj["lane"], obj["probes"]
    require(type(lane) is int and 0 <= lane < g * 32, "invalid basis index")
    require(type(obs) is dict and obs.keys() == set(PROBES), "invalid probe fields")

    def vector(v):
        require(type(v) is list and len(v) == e * rows, "invalid probe shape")
        return [tick(elem) for elem in v]

    probes = {name: vector(obs[name]) for name in OUTPUTS}
    for name in PARTIALS:
        require(type(obs[name]) is list and len(obs[name]) == len(shards), "invalid rank axis")
        probes[name] = [vector(v) for v in obs[name]]
    return Trace(dims, *(data[k] for k in names), shards, lane, probes)


def bf16(word):
    exponent = (word >> 7) & 255
    if exponent == 255:
        return None
    fraction = word & 127
    ticks = ((128 + fraction) << (exponent - 1)) if exponent else fraction
    return -ticks if word & 32768 else ticks


def words(data):
    return [w for w, in struct.iter_unpack("<H", data)]


def coefficient(t, index, k):
    # Source [expert, row, group, byte]. Return ticks and the original sign bit.
    byte = t.blocks[(index * t.shape.groups * 32 + k) // 2]
    code = (byte >> (4 * (k % 2))) & 15
    scale = t.scales[index * t.shape.groups + k // 32]
    ticks = (0, 1, 2, 3, 4, 6, 8, 12)[code % 8] << (scale + 5)
    return (-ticks if code >= 8 else ticks), code >= 8


def analyze(t):
    e, h, g = t.shape.args
    rows, width = 2 * h, 32 * g
    widths = [p.width for p in t.shards]
    report = dict(accepted=False, experts=e, rows=rows, groups=g, widths=widths,
                  words=e * rows * width, lane=t.lane, ranks=len(widths))
    if sum(widths) != width:
        return dict(report, error="k_coverage", observed=sum(widths), expected=width)
    if 255 in t.scales:
        return dict(report, error="nonfinite_scale", index=t.scales.index(255))
    source_bias = [bf16(w) for w in words(t.bias)]
    if None in source_bias:
        return dict(report, error="nonfinite_source_bias", index=source_bias.index(None))

    # Independently reconstruct both integer probes and classify each physical mismatch.
    output = dict(full_ones=source_bias.copy(), full_basis=source_bias.copy(),
                  local_ones=[0] * (e * rows), local_basis=[0] * (e * rows),
                  partial_ones=[], partial_basis=[])
    start = changed = numeric = 0
    first = None
    for rank, p in enumerate(t.shards):
        ones, basis = [], []
        for word in words(p.bias):
            value = bf16(word)
            if value is None:
                return dict(report, error="nonfinite_bias", rank=rank, index=len(ones))
            ones.append(value)
            basis.append(value)
        if first is None and p.bias != (t.bias if rank == 0 else bytes(len(t.bias))):
            first = dict(error="bias_ownership", rank=rank)
        for pos, word in enumerate(words(p.weights)):
            expert, rest = divmod(pos, p.width * rows)
            i, row = divmod(rest, rows)
            index, k = expert * rows + row, start + i
            expected, sign = coefficient(t, index, k)
            actual = bf16(word)
            if actual is None:
                return dict(report, error="nonfinite_weight", rank=rank, offset=pos)
            if expected != actual or sign != bool(word & 32768):
                changed += 1
                numeric += expected != actual
                if first is None:
                    first = dict(error="weight_mismatch" if expected != actual else "zero_sign",
                                 rank=rank, expert=expert, row=row, global_k=k, local_k=i,
                                 expected_ticks=str(expected), actual_ticks=str(actual),
                                 actual_word=word)
            output["full_ones"][index] += expected
            ones[index] += actual
            if k == t.lane:
                output["full_basis"][index] += expected
                basis[index] += actual
        output["partial_ones"].append(ones)
        output["partial_basis"].append(basis)
        for index in range(e * rows):
            output["local_ones"][index] += ones[index]
            output["local_basis"][index] += basis[index]
        start += p.width

    def changes(name):
        return sum(a != b for a, b in zip(output["full_" + name], output["local_" + name],
                                          strict=True))

    report.update(word_mismatches=changed, numeric_mismatches=numeric, probes_match=output == t.probes,
                  ones_changes=changes("ones"), basis_changes=changes("basis"))
    if first:
        report.update(first)
    elif output != t.probes:
        report.update(error="probe_mismatch",
                      probe=next(name for name in PROBES if output[name] != t.probes[name]))
    else:
        report["accepted"] = True
    return report


def literal(data):
    return hex(int.from_bytes(data, "little"))


def certificate(t, report):
    # No input strings, file paths, code or tactics cross this boundary.
    e, h, g = t.shape.args
    parts = ",\n   ".join(f"⟨{p.width}, {literal(p.weights)}, {literal(p.bias)}⟩" for p in t.shards)
    probes = ",\n   ".join(str(t.probes[key]) for key in PROBES)
    text = f"""-- request-sha256 {report["sha256"]}
-- Physical tensor fields, ordered ranks and signed probe ticks. See request for provenance.
import ModelConversion.Deploy

namespace ShardReplay
open ModelConversion ModelConversion.Deploy
set_option maxRecDepth 64000
set_option maxHeartbeats 24000000

def sample : Trace := ⟨⟨{e}, {h}, {g}⟩,
  ⟨{literal(t.blocks)}, {literal(t.scales)}, {literal(t.bias)}⟩,
  [{parts}],
  {t.lane},
  ⟨{probes}⟩⟩
"""
    if report.get("probes_match"):
        text += """
theorem finiteTensors : finiteFields sample = true := by decide +kernel

theorem measured : sample.probes = replay sample := by decide +kernel

theorem reduced (r : sample.shape.SrcBias) :
    (sample.probes.partialOnes.map (read r)).sum = read r sample.probes.localOnes ∧
    (sample.probes.partialBasis.map (read r)).sum = read r sample.probes.localBasis :=
  reduction sample measured r
"""
    if report["accepted"]:
        text += """
theorem checked : check sample = true := by
  rw [check, Bool.and_eq_true, decide_eq_true_eq]
  exact ⟨by decide +kernel, by decide +kernel, measured⟩

theorem result (r : sample.shape.SrcBias) (unit : Int) (x : Nat → Int) :
    combined sample r unit x = reference sample r unit x :=
  ModelConversion.Deploy.sound checked r unit x

theorem finiteSource : (sample.source.source sample.shape).Valid := valid (fields checked)

theorem everyColumn : assignments 0 sample.shards = List.range (sample.shape.groups * 32) :=
  coverage (fields checked)

theorem bf16Inputs (r : sample.shape.SrcBias) (x : Activation sample.shape.cols)
    (hx : x.invalid = none) :
    x.Valid ∧ combined sample r (2^133) (flatten x.ticks) =
    (sample.source.source sample.shape).affineBF16 r x :=
  bf16 (fields checked) r x hx
"""
    else:
        text += """
theorem rejected : check sample = false := by decide +kernel
"""
        if "word_mismatches" in report:
            text += f"""
theorem changed : differences sample.shape sample.source 0 sample.shards =
    ({report['word_mismatches']}, {report['numeric_mismatches']}) := by decide +kernel
"""
        if report.get("probes_match") and not report["ones_changes"]:
            text += """
theorem collision (r : sample.shape.SrcBias) :
    combined sample r 1 (fun _ => 1) = reference sample r 1 (fun _ => 1) :=
  ones sample measured (by decide +kernel) r
"""
        if report.get("probes_match") and report["basis_changes"]:
            text += """
theorem discrepancy :
    ¬∀ (r : sample.shape.SrcBias) (u : Int) (x : Nat → Int),
      combined sample r u x = reference sample r u x :=
  separates sample measured (by decide +kernel)
"""
    return (text + "\nend ShardReplay\n").encode()


def kernel(proof):
    p = subprocess.run(["lake", "env", "lean", "--trust=0", "-s64000", "-j4",
                        "-DwarningAsError=true", "--stdin"], cwd=mx.ROOT, input=proof,
                       capture_output=True, timeout=240)
    if p.returncode or p.stderr or p.stdout:
        detail = (p.stdout + p.stderr).decode("utf-8", "replace")
        raise ValueError(f"Lean replay failed: {detail[:2000]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path, metavar="NEW.lean", help="save a checked proof")
    mode.add_argument("--verify", type=Path, metavar="PROOF.lean", help="compare bytes, replay regenerated proof")
    args = parser.parse_args()
    try:
        with args.input.open("rb") as f:
            raw = f.read(MAX_JSON + 1)
        t = parse(raw)
        report = analyze(t)
        report["sha256"] = sha256(raw).hexdigest()
        proof = certificate(t, report)
        if args.verify is not None:
            with args.verify.open("rb") as f:
                require(f.read(len(proof) + 1) == proof, "certificate mismatch")
        kernel(proof)
        if args.write is not None:
            with tempfile.TemporaryDirectory(dir=args.write.parent, prefix=".shards-") as d:
                staged = Path(d) / "proof"
                staged.write_bytes(proof)
                os.link(staged, args.write)
    except (OSError, ValueError, TypeError, RecursionError, OverflowError, subprocess.TimeoutExpired) as exc:
        print(f"check_shards: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
