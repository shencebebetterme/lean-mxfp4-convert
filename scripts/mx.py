#!/usr/bin/env python3
"""Safetensors transport for the Lean MXFP4 converter."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import tensors as st
import witness

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / ".lake/build/bin/mxraw"
PROFILE = "split-mxfp4-v1"
RAW = ("blocks.raw", "scales.raw", "bias.raw")
TARGET = ("w13_blocks", "w13_scales", "w13_bias")


def names(layer, hf=False):
    if hf:
        prefix = f"model.layers.{layer}.mlp.experts.gate_up_proj_"
        return tuple(prefix + suffix for suffix in ("blocks", "scales", "bias"))
    prefix = f"block.{layer}.mlp.mlp1_"
    return prefix + "weight.blocks", prefix + "weight.scales", prefix + "bias"


@dataclass(frozen=True)
class Shape:
    experts: int
    width: int
    groups: int

    def __post_init__(self):
        st.require(min(self.args) > 0, "expected positive dimensions")
        st.require(
            self.experts * self.rows * self.cols * 16 <= 2**30, "padded weight field exceeds 1 GiB"
        )

    @property
    def args(self):
        return self.experts, self.width, self.groups

    @property
    def rows(self):
        return ((self.width + 63) // 64) * 128

    @property
    def cols(self):
        return ((self.groups + 3) // 4) * 4

    def metadata(self, layer):
        return {
            "profile": PROFILE,
            "layer": str(layer),
            "experts": str(self.experts),
            "width": str(self.width),
            "groups": str(self.groups),
        }

    def schema(self, target):
        e, r, g = self.experts, 2 * self.width, self.groups
        if target:
            r, g = self.rows, self.cols
        scales = (e, r // 128, g // 4, 32, 4, 4) if target else (e, r, g)
        return ("U8", (e, r, g, 16)), ("U8", scales), ("BF16", (e, r))


def parse_source(fields, layer):
    choices = [ks for ks in [names(layer), names(layer, True)] if any(k in fields for k in ks)]
    st.require(len(choices) == 1, "missing or ambiguous gate/up layer")
    keys = choices[0]
    st.require(all(k in fields for k in keys), "incomplete gate/up layer")
    shape = fields[keys[0]].shape
    st.require(len(shape) == 4, "expected block matrix of rank 4")
    dims = Shape(shape[0], shape[1] // 2, shape[2])
    for key, (dtype, spec) in zip(keys, dims.schema(False)):
        fields[key].check(key, dtype, spec)
    return dims, keys


def parse_target(fields, meta):
    st.require(fields.keys() == set(TARGET), "expected exactly three target fields")
    st.require(
        meta.keys() == {"profile", "layer", "experts", "width", "groups"},
        "incomplete or unknown profile metadata",
    )
    dims = Shape(*(int(meta[k]) for k in ("experts", "width", "groups")))
    layer = int(meta["layer"])
    st.require(layer >= 0 and meta == dims.metadata(layer), "invalid profile metadata")
    for key, (dtype, shape) in zip(TARGET, dims.schema(True)):
        fields[key].check(key, dtype, shape)
    return dims, layer


def materialize(f, fields, keys, directory):
    directory.mkdir()
    for key, file in zip(keys, RAW):
        st.extract(f, fields[key], directory / file)


def publish(dims, layer, directory, path, target):
    keys = TARGET if target else names(layer)
    items = [
        (k, dt, shape, directory / file)
        for k, (dt, shape), file in zip(keys, dims.schema(target), RAW)
    ]
    st.write(path, items, dims.metadata(layer) if target else {})


def run(mode, dims, first, second, extra=()):
    cmd = [EXE, mode, *map(str, dims.args), first, second, *map(str, extra)]
    result = subprocess.run(cmd, check=False, stdout=subprocess.PIPE)
    st.require(result.returncode in (0, 1, 2), "unexpected Lean process exit")
    report = json.loads(result.stdout)
    st.require(report["ok"] is (result.returncode == 0), "inconsistent checker result")
    return result.returncode, report


def convert(mode, src, dst, layer=0, extra=(), certificate=None):
    st.require(EXE.is_file(), "run lake build first")
    st.require(layer >= 0, "layer must be nonnegative")
    with tempfile.TemporaryDirectory(prefix="mx-") as tmp:
        left, right = Path(tmp) / "from", Path(tmp) / "to"
        with st.opened(src) as (f, fields, meta):
            if mode == "unpack":
                dims, layer = parse_target(fields, meta)
                keys = TARGET
            else:
                dims, keys = parse_source(fields, layer)
            materialize(f, fields, keys, left)
        if mode in ("check", "probe"):
            with st.opened(dst) as (f, fields, meta):
                st.require(
                    parse_target(fields, meta) == (dims, layer),
                    "target metadata does not match source",
                )
                materialize(f, fields, TARGET, right)
        code, report = run(mode, dims, left, right, extra)
        if code == 0 and mode in ("pack", "unpack"):
            publish(dims, layer, right, dst, mode == "pack")
        if certificate is not None and mode == "check" and code == 1:
            witness.replay(dims, report, certificate)
            report["certificate"] = str(certificate)
        report["layer"] = layer
        return code, report


def demo(out: Path):
    """A deterministic interleaved fixture with both kinds of padding."""
    dims = Shape(3, 3, 5)
    out.mkdir(exist_ok=True)
    src = out / "source.safetensors"
    dst = out / "target.safetensors"
    st.require(not src.exists() and not dst.exists(), "demo files already exist")
    blocks, scales, bias = bytearray(), bytearray(), bytearray()
    for e in range(dims.experts):
        for row in range(dims.width * 2):
            bias.extend((0x3E80 + 0x10 * (e * 6 + row)).to_bytes(2, "little"))
            for g in range(dims.groups):
                scales.append(126 + (e + 2 * row + g) % 3)
                for j in range(16):
                    op = 2 * (e + 1) + 3 * row + g + 2 * j
                    blocks.append((op % 16) + 16 * ((op + 1) % 16))
    fields = [
        (key, dt, shape, bytes(data))
        for key, (dt, shape), data in zip(names(0), dims.schema(False), (blocks, scales, bias))
    ]
    st.write(src, fields, {"fixture": "synthetic"})
    code, reply = convert("pack", src, dst)
    if code:
        return code, reply
    return convert("check", src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_subparsers(dest="mode", required=True)
    group.add_parser("demo", help="create and check a synthetic projection").add_argument(
        "--out", type=Path, required=True
    )
    for mode, help_text in (
        ("pack", "split, pad and tile the scale matrix"),
        ("check", "check every source and target byte"),
        ("probe", "compare one exact affine result on a synthetic vector"),
        ("unpack", "recover the three original fields"),
    ):
        sub = group.add_parser(mode, help=help_text)
        sub.add_argument("src", type=Path, metavar="TARGET" if mode == "unpack" else "SOURCE")
        sub.add_argument("dst", type=Path, metavar="RECOVERED" if mode == "unpack" else "TARGET")
        if mode != "unpack":
            sub.add_argument("--layer", type=int, default=0)
        if mode == "check":
            sub.add_argument(
                "--certificate", type=Path, help="export a Lean proof on byte rejection"
            )
        if mode == "probe":
            sub.add_argument("--expert", type=int, required=True)
            sub.add_argument("--row", type=int, required=True, help="interleaved source row")
            sub.add_argument(
                "--bf16", type=Path, help="little-endian raw BF16 vector, with or without padding"
            )
    args = parser.parse_args()
    try:
        if args.mode == "demo":
            code, report = demo(args.out)
        else:
            extra = ()
            if args.mode == "probe":
                extra = (args.expert, args.row)
                if args.bf16 is not None:
                    extra += (args.bf16,)
            code, report = convert(
                args.mode,
                args.src,
                args.dst,
                getattr(args, "layer", 0),
                extra,
                getattr(args, "certificate", None),
            )
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        code, report = 2, {"ok": False, "error": str(exc)}
    print(json.dumps(report, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
