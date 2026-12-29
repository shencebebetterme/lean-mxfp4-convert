"""Strict, standard-library-only transport for a subset of Safetensors."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import BinaryIO

MAX_HEADER = 16 * 1024 * 1024
MAX_DIM = (1 << 63) - 1
WIDTH = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "BF16": 2,
    "F16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


@dataclass(frozen=True)
class Tensor:
    dtype: str
    shape: tuple[int, ...]
    start: int  # Absolute file offset
    size: int

    def check(self, name: str, dtype: str, shape: tuple[int, ...]):
        if self.dtype != dtype or self.shape != shape:
            raise ValueError(f"{name}: expected {dtype} {shape}, found {self.dtype} {self.shape}")


def require(condition: bool, reason: str):
    if not condition:
        raise ValueError(reason)


def _unique(items):
    result = {}
    for key, value in items:
        require(key not in result, f"duplicate header key {key!r}")
        result[key] = value
    return result


def _dims(value):
    return isinstance(value, list) and all(type(i) is int and 0 <= i <= MAX_DIM for i in value)


def _header_integer(text: str) -> int:
    # Shape and offset literals are unsigned in Safetensors. int("-0") loses the sign.
    require(not text.startswith("-"), "expected unsigned header integer")
    return int(text)


def read_header(f: BinaryIO, total: int) -> tuple[dict[str, Tensor], dict[str, str]]:
    """f may contain only a prefix, but total must be the full file size."""
    prefix = f.read(8)
    require(len(prefix) == 8, "truncated header length")
    n = int.from_bytes(prefix, "little")
    require(0 < n <= MAX_HEADER and n <= total - 8, "invalid header length")
    header = f.read(n)
    require(len(header) == n and header.startswith(b"{"), "invalid header")
    # Decode bytes explicitly so UTF-16 and BOMs cannot bypass the format.
    value = json.loads(header.decode("utf-8"), object_pairs_hook=_unique, parse_int=_header_integer)
    meta = value.pop("__metadata__", {})
    require(
        isinstance(meta, dict) and all(isinstance(v, str) for v in meta.values()),
        "metadata values must be strings",
    )
    # Python accepts unpaired surrogate escapes in otherwise valid UTF-8 JSON.
    # Re-encoding checks the decoded strings and preserves valid surrogate pairs.
    for key, text in meta.items():
        key.encode("utf-8")
        text.encode("utf-8")
    fields, ranges = {}, []
    for key, desc in value.items():
        key.encode("utf-8")
        require(
            isinstance(desc, dict) and desc.keys() == {"dtype", "shape", "data_offsets"},
            f"{key}: invalid descriptor",
        )
        dtype, shape, pair = desc["dtype"], desc["shape"], desc["data_offsets"]
        require(isinstance(dtype, str) and dtype in WIDTH, f"{key}: unsupported dtype")
        require(_dims(shape) and len(shape) <= 32, f"{key}: invalid shape")
        require(_dims(pair) and len(pair) == 2, f"{key}: invalid offsets")
        start, end = pair
        size = WIDTH[dtype] * prod(shape)
        require(end - start == size, f"{key}: incorrect byte count")
        ranges.append((start, end, key))
        fields[key] = Tensor(dtype, tuple(shape), 8 + n + start, size)
    cursor = 0
    for start, end, key in sorted(ranges):
        require(start == cursor, f"{key}: gap or overlap in payload")
        cursor = end
    require(cursor == total - 8 - n, "header does not cover file")
    return fields, meta


@contextmanager
def opened(path: Path):
    with path.open("rb") as f:
        fields, meta = read_header(f, os.fstat(f.fileno()).st_size)
        yield f, fields, meta


def extract(f: BinaryIO, tensor: Tensor, path: Path):
    f.seek(tensor.start)
    remain = tensor.size
    with path.open("xb") as dst:
        while remain:
            data = f.read(min(1024 * 1024, remain))
            require(bool(data), "truncated field")
            dst.write(data)
            remain -= len(data)


def write(path: Path, items, meta: dict[str, str]):
    """Publish a new file atomically. Each item supplies bytes or a raw field path."""
    header = {"__metadata__": meta}
    items = list(items)
    end = 0
    for name, dtype, shape, content in items:
        require(name not in header, "duplicate field")
        start = end
        end = start + WIDTH[dtype] * prod(shape)
        size = len(content) if isinstance(content, bytes) else content.stat().st_size
        require(size == end - start, f"output field {name} has wrong size")
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
    body = json.dumps(header, separators=(",", ":")).encode("utf-8")
    body += b" " * (-len(body) % 8)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".mx-") as directory:
        tmp = Path(directory) / "staged"
        with tmp.open("xb") as f:
            f.write(len(body).to_bytes(8, "little"))
            f.write(body)
            for _, _, _, content in items:
                if isinstance(content, bytes):
                    f.write(content)
                else:
                    with content.open("rb") as src:
                        shutil.copyfileobj(src, f)
        with opened(tmp):
            pass
        os.link(tmp, path)  # Refuse to replace an existing file or symlink.
