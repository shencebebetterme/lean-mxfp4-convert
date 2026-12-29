"""Optional interop check with the Rust Safetensors implementation."""

import ctypes
import sys
import tempfile
from pathlib import Path

import safetensors

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mx
import tensors as st

with tempfile.TemporaryDirectory() as d:
    base = Path(d)
    st.require(mx.demo(base)[0] == 0, "demo failed")
    for target in (False, True):
        path = base / ("target.safetensors" if target else "source.safetensors")
        tensors = dict(safetensors.deserialize(path.read_bytes()))
        with st.opened(path) as (f, fields, metadata):
            st.require(tensors.keys() == fields.keys(), "SDK field names differ")
            for name, t in fields.items():
                reference = tensors[name]
                t.check(name, reference["dtype"], tuple(reference["shape"]))
                f.seek(t.start)
                st.require(f.read(t.size) == reference["data"], "SDK data differs")
        # The upstream serializer deliberately chooses its own physical field order.
        # Keep the entire collection of owned allocations alive through serialize().
        buffers = {k: ctypes.create_string_buffer(bytes(t["data"])) for k, t in tensors.items()}
        specs = {
            k: safetensors.TensorSpec(
                dtype={"U8": "uint8", "BF16": "bfloat16"}[t["dtype"]],
                shape=t["shape"],
                data_ptr=ctypes.addressof(buffers[k]),
                data_len=len(t["data"]),
            )
            for k, t in tensors.items()
        }
        (base / ("rust-" + path.name)).write_bytes(safetensors.serialize(specs, metadata=metadata))
    status, report = mx.convert(
        "check", base / "rust-source.safetensors", base / "rust-target.safetensors"
    )
    st.require(status == 0, repr(report))
    print("Safetensors", safetensors.__version__, "roundtripped all six fields")
