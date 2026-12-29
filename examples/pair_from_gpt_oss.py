#!/usr/bin/env python3
"""Extract and repack a small, reproducible slice of OpenAI GPT-OSS 20B."""

import argparse
from pathlib import Path
import tempfile

import gpt_oss
import mx
import tensors as st
from check_pair import bundle
from reference import rearrange


ROOT = Path(__file__).resolve().parents[1]
DIMS = mx.Shape(1, 33, 5)
NOTICE = ("Modified excerpt of OpenAI GPT-OSS 20B, Apache-2.0. "
          "Extracted layer 0, expert 0, rows 0–65 and groups 0–4. "
          "Repacked locally, including a deliberate row-major scale error in the negative case.")


def extract(fields):
    rows = 2 * DIMS.width
    physical = gpt_oss.DIMS.groups

    def prefix(data, size):
        return b"".join(data[i * physical * size:(i * physical + DIMS.groups) * size]
                        for i in range(rows))

    blocks, scales, bias = fields
    return prefix(blocks, 16), prefix(scales, 1), bias[:2 * rows]


def make_pairs(fields, directory):
    data = extract(fields)
    src = directory / "source.safetensors"
    metadata = {"origin": f"openai/gpt-oss-20b@{gpt_oss.REV}", "notice": NOTICE}
    st.write(src, [(name, dt, shape, value) for name, (dt, shape), value in
                   zip(mx.names(0), DIMS.schema(False), data, strict=True)], metadata)

    # Independent scatter oracle for the complete target. The negative case
    # replaces just the scale payload with the logical (untiled) matrix.
    tiled = rearrange(data, *DIMS.args)
    dense = bytearray([127]) * len(tiled[1])
    for i in range(2 * DIMS.width):
        row = i // 2 + (i % 2) * (DIMS.rows // 2)
        dense[row * DIMS.cols:row * DIMS.cols + DIMS.groups] = (
            data[1][i * DIMS.groups:(i + 1) * DIMS.groups])
    for name, scales in (("tiled", tiled[1]), ("row-major", bytes(dense))):
        dst = directory / f"{name}.safetensors"
        st.write(dst, [(key, dt, shape, value) for key, (dt, shape), value in
                       zip(mx.TARGET, DIMS.schema(True), (tiled[0], scales, tiled[2]), strict=True)],
                 DIMS.metadata(0))
        yield name, bundle(src.read_bytes(), dst.read_bytes(), 0, notice=NOTICE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", required=True, action="store_true",
                        help="fetch and hash the pinned original and HF expert ranges")
    parser.add_argument("--out", type=Path, help="write new requests instead of comparing fixtures")
    args = parser.parse_args()
    source, _ = gpt_oss.fetch(0)
    replica, _ = gpt_oss.fetch(1)
    st.require(source == replica, "original and HF releases differ")
    with tempfile.TemporaryDirectory() as tmp:
        for name, raw in make_pairs(source, Path(tmp)):
            if args.out is None:
                path = ROOT / "examples/pair" / f"{name}.json"
                st.require(path.read_bytes() == raw, f"record changed: {path}")
                print(f"{name}: complete request matched both upstream releases")
            else:
                args.out.mkdir(parents=True, exist_ok=True)
                with (args.out / f"{name}.json").open("xb") as dst:
                    dst.write(raw)


if __name__ == "__main__":
    main()
