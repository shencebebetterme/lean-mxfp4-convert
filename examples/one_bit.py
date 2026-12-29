#!/usr/bin/env python3
"""Produce a valid MXFP4 file pair, flip a live FP4 bit and prove rejection."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mx
import tensors as st


def experiment(directory):
    code, good = mx.demo(directory)
    st.require(code == 0, repr(good))
    src = directory / "source.safetensors"
    target = directory / "target.safetensors"
    mutant = directory / "changed.safetensors"
    proof = directory / "Witness.lean"

    # Flip bit 0 of lane 125 (the high nibble in byte 62). The deterministic
    # test input is zero at this lane, so even an exact dot product misses it.
    with st.opened(target) as (_, fields, _):
        pos = fields["w13_blocks"].start + 125 // 2
    data = bytearray(target.read_bytes())
    data[pos] ^= 0x10
    with mutant.open("xb") as f:
        f.write(data)

    code, probe = mx.convert("probe", src, mutant, extra=(0, 0))
    st.require(code == 0, repr(probe))
    # A BF16 vector of ones does distinguish the two projections. Here the
    # E8M0 multiplier is 1/2 and the FP4 change is +1/2, giving exactly +1/4.
    activation = directory / "ones.raw"
    with activation.open("xb") as f:
        f.write(b"\x80\x3f" * 160)
    code, bf16 = mx.convert("probe", src, mutant, extra=(0, 0, activation))
    st.require(
        code == 1 and int(bf16["target_ticks"]) - int(bf16["source_ticks"]) == 2**264,
        repr(bf16),
    )
    code, error = mx.convert("check", src, mutant, certificate=proof)
    st.require(code == 1 and error["source_byte"] == 62, repr(error))
    return {"probe": probe, "bf16": bf16, "check": error}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="fresh output directory")
    print(json.dumps(experiment(parser.parse_args().out), sort_keys=True, indent=2))
