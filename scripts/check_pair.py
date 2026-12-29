#!/usr/bin/env python3
"""Check an MXFP4 projection and replay a closed certificate over both images."""

import argparse
from base64 import b64decode, b64encode
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import mx
import row_words
import tensors as st


def bundle(source, target, layer, *, notice=None):
    value = {} if notice is None else {"notice": notice}
    value.update(layer=layer, source=b64encode(source).decode(), target=b64encode(target).decode())
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def unbundle(raw):
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=st._unique)
    required = {"layer", "source", "target"}
    st.require(type(obj) is dict and obj.keys() in (required, required | {"notice"}),
               "expected layer, source, target and optional notice")
    st.require(type(obj.get("notice", "")) is str, "expected a textual notice")
    st.require(type(obj["layer"]) is int and obj["layer"] >= 0, "expected a nonnegative layer")

    def decode(key):
        text = obj[key]
        st.require(type(text) is str, f"expected base64 {key}")
        binary = b64decode(text, validate=True)
        st.require(b64encode(binary).decode() == text, f"noncanonical base64 {key}")
        return binary

    return obj["layer"], decode("source"), decode("target")


def extract(layer, source, target):
    fields, _ = st.read_header(io.BytesIO(source), len(source))
    dims, keys = mx.parse_source(fields, layer)
    dest, meta = st.read_header(io.BytesIO(target), len(target))
    st.require(mx.parse_target(dest, meta) == (dims, layer), "target metadata mismatch")

    def payload(data, descriptions, names):
        return tuple(data[d.start:d.start + d.size] for d in (descriptions[k] for k in names))

    return dims, payload(source, fields, keys), payload(target, dest, mx.TARGET)


def native(dims, src, dst):
    with tempfile.TemporaryDirectory() as tmp:
        paths = Path(tmp) / "source", Path(tmp) / "target"
        for directory, data in zip(paths, (src, dst), strict=True):
            directory.mkdir()
            for name, field in zip(mx.RAW, data, strict=True):
                (directory / name).write_bytes(field)
        status, report = mx.run("check", dims, *paths)
    st.require(status in (0, 1), f"invalid projection: {report}")
    return status, report


def literal(fields):
    return "⟨\n  " + ",\n  ".join(hex(int.from_bytes(x, "little")) for x in fields) + "⟩"


OUTPUTS = """theorem recovered : (dst.target dims).unpack = src.source dims :=
  accepted_recovers decision

theorem outputs (x : Activation dims.cols) (finite : x.invalid = none) :
    x.Valid ∧
    (∀ r, (dst.target dims).affineBF16 (dims.liveBias r) x = (src.source dims).affineBF16 r x) ∧
    (∀ r, dims.biasOf r = none → (dst.target dims).affineBF16 r x = 0) :=
  accepted_bf16 decision x finite

#print axioms recovered
#print axioms outputs
"""


def rejection(report, *, rows=False, dims=None, blocks=None):
    st.require(report.get("error") == "byte_mismatch" and report.get("field") in mx.TARGET,
               "unexpected failure")
    field = ("blocks", "scales", "bias")[mx.TARGET.index(report["field"])]
    src, dst = report["source_byte"], report["byte"]
    wanted, got = report["expected"], report["actual"]
    for n in [dst, wanted, got] + ([] if src is None else [src]):
        st.require(type(n) is int and n >= 0, "invalid witness index or byte")
    st.require(wanted < 256 and got < 256, "invalid byte")
    slot = "none" if src is None else f"(some ⟨{src}, by decide⟩)"
    engine = "Image" if rows else "Literal"
    left = f"src.srcByte dims .{field}" if rows else f"Literal.byte src.{field}"
    right = f"dst.dstByte dims .{field}" if rows else f"Literal.byte dst.{field}"
    proof = f"""def targetSlot : Fin (dims.dstSize .{field}) := ⟨{dst}, by decide⟩
def sourceSlot : Option (Fin (dims.srcSize .{field})) := {slot}

theorem witness :
    dims.route .{field} targetSlot = sourceSlot ∧
    (sourceSlot.map fun k => {left} k.val).getD (Field.fill .{field}) = {wanted} ∧
    {right} targetSlot.val = {got} ∧ ({got} : UInt8) ≠ {wanted} :=
  by decide +kernel

theorem decision : audit (src.source dims) (dst.target dims) ≠ none :=
  {engine}.rejected dims src dst .{field} targetSlot sourceSlot {wanted} {got}
    witness.1 witness.2.2.2 witness.2.1 witness.2.2.1

#print axioms witness
"""
    if field == "scales" and src is not None and got == wanted + 1 and got < 255:
        proof += f"""
def location : dims.SrcBlock := dims.sourceScaleLayout.point ⟨{src}, by decide⟩

theorem scaleSlot : (dims.targetScaleLayout.slot (dims.live location)).val = {dst} :=
  by decide +kernel

theorem doubled (j : Lane) :
    weight ((dst.target dims).payload (dims.live location, byteOf j))
      ((dst.target dims).scale (dims.live location)) j =
    weight ((src.source dims).payload (location, byteOf j))
      ((src.source dims).scale location) j * 2 :=
  {engine}.doubled dims src dst location (by decide +kernel) j

#print axioms doubled
"""
        if rows:
            proof += row_words.group_witness(dims, blocks, src)
    return proof


def regenerate(raw, *, rows=False):
    layer, source, target = unbundle(raw)
    dims, src, dst = extract(layer, source, target)
    status, report = native(dims, src, dst)
    digest = sha256(raw).hexdigest()
    source_hash, target_hash = sha256(source).hexdigest(), sha256(target).hexdigest()
    report.update(layer=layer, request_sha256=digest, source_sha256=source_hash,
                  target_sha256=target_hash)
    e, h, g = dims.args
    # Whole-field decimal or hexadecimal literals become expensive to parse.
    rows = rows or max(map(len, src + dst)) > 65536
    proof = f"""-- request-sha256 {digest}
-- source-sha256 {source_hash}
-- target-sha256 {target_hash}
-- Repacked field literals. See the input record for provenance and modifications.
import ModelConversion
open ModelConversion
namespace CheckedPair
set_option maxRecDepth 20000
set_option maxHeartbeats 5000000

abbrev dims : Shape := ⟨{e}, {h}, {g}⟩
"""
    if rows:
        proof += row_words.declarations(dims, src, dst)
    else:
        proof += f"""def src : Literal := {literal(src)}
def dst : Literal := {literal(dst)}

theorem extents : src.fits dims.srcSize ∧ dst.fits dims.dstSize :=
  by decide +kernel
"""
    proof += "\n#print axioms extents\n\n"
    if status:
        proof += rejection(report, rows=rows, dims=dims, blocks=src[0])
    else:
        if rows:
            proof += row_words.acceptance(dims) + "\n"
            applied = "Image.accepted dims src dst allRows"
        else:
            applied = "Literal.accepted dims src dst (by decide +kernel)"
        proof += "theorem decision : audit (src.source dims) (dst.target dims) = none :=\n"
        proof += "  " + applied + "\n\n" + OUTPUTS
    proof += "\n#print axioms decision\nend CheckedPair\n"
    return status, report, proof.encode("utf-8")


def replay(proof):
    result = subprocess.run(["lake", "env", "lean", "-j4", "-DwarningAsError=true", "--stdin"],
                            cwd=mx.ROOT, input=proof, capture_output=True)
    if (result.returncode or result.stderr or b"sorryAx" in result.stdout or
            b"'CheckedPair.decision'" not in result.stdout):
        detail = (result.stdout + result.stderr).decode("utf-8", "replace")
        raise ValueError(f"Lean replay failed: {detail[:2000]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path, help="JSON bundle or source Safetensors file")
    parser.add_argument("target", type=Path, nargs="?", help="target Safetensors in two-file mode")
    parser.add_argument("--layer", type=int, help="layer in two-file mode (default 0)")
    parser.add_argument("--row-words", action="store_true",
                        help="force row and tile certificates even for small inputs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--emit-lean", action="store_true", help="return the checked Lean certificate")
    mode.add_argument("--verify-lean", type=Path, metavar="FILE",
                      help="compare FILE as bytes and replay only regenerated proof code")
    args = parser.parse_args()
    try:
        raw = args.input.read_bytes()
        if args.target is not None:
            raw = bundle(raw, args.target.read_bytes(), args.layer or 0)
        elif args.layer is not None:
            raise ValueError("--layer applies only to two-file mode")
        code, report, proof = regenerate(raw, rows=args.row_words)
        if args.verify_lean is not None:
            st.require(args.verify_lean.read_bytes() == proof,
                       "certificate mismatch: check raw request, files and proof bytes")
            report["certificate_verified"] = True
        replay(proof)
    except (OSError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        print(f"check_pair: {exc}", file=sys.stderr)
        return 2
    if args.emit_lean:
        sys.stdout.buffer.write(proof)
    else:
        print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return code


if __name__ == "__main__":
    sys.exit(main())
