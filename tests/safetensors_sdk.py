"""Optional interop check with the Rust Safetensors implementation."""

import ctypes
import io
import sys
import tempfile
from pathlib import Path

import safetensors

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mx
import tensors as st


def check_headers():
    # An empty tensor makes every dimension and endpoint exactly zero.
    base = br'{"__metadata__":{"k":"v"},"a":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}'
    cases = [(True, base),
             (False, base.replace(b"[0]", b"[-0]")),
             (False, base.replace(b"[0,0]", b"[-0,0]")),
             (False, base.replace(b"[0,0]", b"[0,-0]"))]
    # Apply each spelling to a tensor name, metadata key and metadata value.
    for key in (b'"a"', b'"k"', b'"v"'):
        for text in (br'"\ud800"', br'"\udfff"', br'"\udc00\ud800"'):
            cases.append((False, base.replace(key, text)))
        for text in (br'"\ud800\udc00"', br'"\udbff\udfff"', br'"\\ud800"', '"分片"'.encode()):
            cases.append((True, base.replace(key, text)))
    for valid, header in cases:
        raw = len(header).to_bytes(8, "little") + header
        try:
            sdk = dict(safetensors.deserialize(raw))
        except safetensors.SafetensorError:
            sdk = None
        try:
            fields, _ = st.read_header(io.BytesIO(raw), len(raw))
        except ValueError:
            fields = None
        st.require((sdk is not None) == (fields is not None) == valid, repr(header))
        if valid:
            st.require(sdk.keys() == fields.keys(), "decoded tensor names differ")
    print(f"Safetensors and the adapter agreed on {len(cases)} header boundaries")


check_headers()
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
