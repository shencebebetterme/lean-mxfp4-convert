#!/usr/bin/env python3
"""Opt-in range read of GPT-OSS 20B layer 0 expert 0. Optional full kernel replay."""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]
import check_pair
import mx
import tensors as st
from reference import rearrange, ticks

REV = "6cee5e81ee83917806bbde320786a8fb61efebee"
BASE = f"https://huggingface.co/openai/gpt-oss-20b/resolve/{REV}/"
SOURCES = [
    (
        "original/model.safetensors",
        13761300984,
        36216,
        "797845ab55b550d41df746778decf983b01de0d6bc57ab4fd4175fa7a7b9a812",
    ),
    (
        "model-00000-of-00002.safetensors",
        4792272488,
        22248,
        "a6bf65fed7ea4e4f661489fdc2c7747981dbd85c78da37d58b4aee2aeaf6233a",
    ),
]
EXPECTED = (
    "3c6307b03710a5f771bfb13e32a4dc4658512407131700f307ea2239e56410a6",
    "5182591f262b01a047a50e23c6dc1098b5d508ae0a77b48a4d17b566ed73bddc",
    "92c3493791679a31f54cc10652f7d04d80ef88e5f51e57fbaf9b7b15706cfd1b",
)
DIMS = mx.Shape(1, 2880, 90)


def portion(path, total, start, size, digest):
    stop = start + size - 1
    request = Request(BASE + path, headers={"Range": f"bytes={start}-{stop}"})
    with urlopen(request, timeout=90) as response:
        st.require(response.status == 206, "expected HTTP 206 Partial Content")
        st.require(
            response.getheader("Content-Range") == f"bytes {start}-{stop}/{total}",
            "wrong response range",
        )
        data = response.read(size + 1)
    st.require(len(data) == size, "wrong response size")
    st.require(sha256(data).hexdigest() == digest, "unexpected response digest")
    return data


def fetch(index):
    path, total, end, digest = SOURCES[index]
    header = portion(path, total, 0, end, digest)
    fields, _ = st.read_header(io.BytesIO(header), total)
    dims, names = mx.parse_source(fields, 0)
    st.require(dims.args == (32, 2880, 90), "unexpected shape")
    arrays, ranges = [], []
    for k, expected in zip(names, EXPECTED):
        t = fields[k]
        size = t.size // dims.experts
        arrays.append(portion(path, total, t.start, size, expected))
        ranges.append([t.start, t.start + size])
    return arrays, {"path": path, "header_bytes": end, "ranges": ranges}


def run(dirpath):
    source, info = fetch(0)
    replica, other = fetch(1)
    st.require(source == replica, "projection differs across original and HF release")
    src, dst, restored = (dirpath / p for p in ("source", "packed", "restored"))
    schema = DIMS.schema(False)
    st.write(
        src,
        [(key, dt, shape, dat) for key, (dt, shape), dat in zip(mx.names(0), schema, source)],
        {},
    )
    for mode, a, b in (("pack", src, dst), ("check", src, dst), ("unpack", dst, restored)):
        status, result = mx.convert(mode, a, b)
        st.require(status == 0, repr(result))
    st.require(src.read_bytes() == restored.read_bytes(), "source round trip failed")
    oracle = rearrange(source, *DIMS.args)
    with st.opened(dst) as (f, fields, meta):
        st.require(mx.parse_target(fields, meta) == (DIMS, 0), "wrong target metadata")
        for k, expected in zip(mx.TARGET, oracle):
            f.seek(fields[k].start)
            st.require(f.read(fields[k].size) == expected, f"reference mismatch for {k}")
    dots = []
    for i in (0, 1, 65, 5759):
        status, shot = mx.convert("probe", src, dst, extra=(0, i))
        st.require(status == 0, repr(shot))
        st.require(
            int(shot["target_ticks"]) == ticks(source, i, DIMS.groups),
            f"affine reference mismatch at source row {i}",
        )
        dots.append({k: shot[k] for k in ("source_row", "target_row", "target_ticks")})

    # Inject a scale placement error by undoing the tile permutation only.
    rows = 2 * DIMS.width
    dense = bytearray([127] * (rows * DIMS.cols))
    for i in range(rows):
        j = (i // 2 + (i % 2) * DIMS.width) * DIMS.cols
        dense[j : j + DIMS.groups] = source[1][i * DIMS.groups : (i + 1) * DIMS.groups]
    bad = dirpath / "row_major"
    st.write(
        bad,
        [
            (k, dt, shape, data)
            for k, (dt, shape), data in zip(
                mx.TARGET, DIMS.schema(True), (oracle[0], bytes(dense), oracle[2])
            )
        ],
        DIMS.metadata(0),
    )
    status, change = mx.convert("check", src, bad)
    st.require(status == 1 and change["field"] == "w13_scales", "mutation went undetected")
    return {
        "model": "openai/gpt-oss-20b",
        "revision": REV,
        "layer": 0,
        "expert": 0,
        "sources": [info, other],
        "source_field_sha256": list(EXPECTED),
        "target_field_sha256": [sha256(b).hexdigest() for b in oracle],
        "source_bytes_per_copy": sum(map(len, source)),
        "target_bytes": sum(map(len, oracle)),
        "coefficients": len(source[0]) * 2,
        "affine_probes": dots,
        "row_major_experiment": {
            "changed_scales": sum(i != j for i, j in zip(dense, oracle[1])),
            "rejection": change,
        },
    }


def full_proofs(directory, save=None):
    """Replay each full projection pair before recording its proof digest."""
    source = (directory / "source").read_bytes()
    if save is not None:
        save.mkdir()
        (save / "source.safetensors").write_bytes(source)
    records = {}
    for name, filename, status in (("tiled", "packed", 0), ("row-major", "row_major", 1)):
        print(f"Replaying all six fields for {name}", file=sys.stderr, flush=True)
        target = (directory / filename).read_bytes()
        raw = check_pair.bundle(source, target, 0)
        code, report, proof = check_pair.regenerate(raw)
        st.require(code == status, f"unexpected native status for {name}")
        st.require(b"Image.sourceTables" in proof and b"Image.targetTables" in proof,
                   "expected complete physical word tables")
        if status == 0:
            st.require(b"theorem outputs " in proof and b"theorem recovered " in proof,
                       "positive certificate is incomplete")
        else:
            st.require((report["source_byte"], report["byte"], report["expected"],
                        report["actual"]) == (5760, 4, 121, 122), "unexpected scale witness")
            st.require(b"theorem doubled " in proof and b"theorem changed " in proof,
                       "missing coefficient witness")
        check_pair.replay(proof)
        records[name] = dict(report, certificate_bytes=len(proof),
                             certificate_sha256=sha256(proof).hexdigest(), exit_code=code)
        if save is not None:
            (save / f"{name}.safetensors").write_bytes(target)
            (save / f"{name}.lean").write_bytes(proof)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        required=True,
        help="download 17.7 MB of pinned checkpoint ranges",
    )
    parser.add_argument("--compare", action="store_true", help="compare to the recorded report")
    parser.add_argument("--verify-full", action="store_true",
                        help="also replay both full expert certificates in the Lean kernel")
    parser.add_argument("--save-full", type=Path, metavar="NEW_DIRECTORY",
                        help="retain two full proofs and three Safetensors images locally")
    args = parser.parse_args()
    if args.save_full is not None and not args.verify_full:
        parser.error("--save-full requires --verify-full")
    if args.save_full is not None and args.save_full.exists():
        parser.error("--save-full requires a new directory")
    with tempfile.TemporaryDirectory() as path:
        result = run(Path(path))
        if args.verify_full:
            proofs = full_proofs(Path(path), args.save_full)
    if args.compare:
        saved = json.loads(Path(__file__).with_name("gpt_oss.json").read_text())
        st.require(result == saved, "result differs from recorded experiment")
    if args.verify_full:
        if args.compare:
            saved = json.loads(Path(__file__).with_name("full.json").read_text())
            st.require(proofs == saved, "full certificates differ from the recorded experiment")
        result["full_certificates"] = proofs
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
