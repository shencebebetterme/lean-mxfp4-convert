#!/usr/bin/env python3
"""Load uneven GPT-OSS K slices with Transformers and the Safetensors CPU SDK."""

import argparse
from base64 import b64decode, b64encode
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile

import safetensors.torch as st
import safetensors
import torch
import torch.distributed as dist
import transformers
from transformers.integrations.mxfp4 import convert_moe_packed_tensors

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "911ff1d69ab988f5063ececc506dc94c4b8edece2e2c25e2b23895eca9936a97"
BLOCKS = "block.0.mlp.mlp1_weight.blocks"
SCALES = "block.0.mlp.mlp1_weight.scales"
BIAS = "block.0.mlp.mlp1_bias"
# Each tuple gives first row, row count, group count, per-rank widths and fault injection.
SPLIT = (10, 2, 3, (21, 53, 22))
CASES = {
    "split": (*SPLIT, False),
    "alternate": (0, 4, 2, (33, 17, 14), False),
    "misaligned": (*SPLIT, True),
}
WORLD = 3


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def source(original, first, rows, groups):
    return st.save({
        BLOCKS: original[BLOCKS][:, first:first + rows, :groups].contiguous(),
        SCALES: original[SCALES][:, first:first + rows, :groups].contiguous(),
        BIAS: original[BIAS][:, first:first + rows].contiguous(),
    })


def load_rank(path, start, width, *, byte_aligned):
    # Read only whole MX blocks touching the desired interval, then narrow
    # the [expert, K, row] axis of the actual Transformers result.
    lo = start // 32
    hi = (start + width + 31) // 32
    with safetensors.safe_open(str(path), framework="pt", device="cpu") as f:
        packed = f.get_slice(BLOCKS)[:, :, lo:hi, :]
        scales = f.get_slice(SCALES)[:, :, lo:hi]
        bias = f.get_tensor(BIAS)
    decoded = convert_moe_packed_tensors(packed, scales, rows_per_chunk=3)
    offset = start % 32
    if byte_aligned:
        # Inject a loader error. Rounding down to a byte loses the high-nibble start.
        offset = (offset // 2) * 2
    weight = decoded.narrow(1, offset, width).contiguous()
    return st.save({"weight": weight, "bias": bias if start == 0 else torch.zeros_like(bias)})


def ticks(tensor):
    result = []
    for value in tensor.flatten().tolist():
        n, d = value.as_integer_ratio()
        scaled, remainder = divmod(n * 2**133, d)
        require(remainder == 0, "probe off the BF16 grid")
        result.append(str(scaled))
    return result


def evaluate(weight, bias, inputs):
    return torch.bmm(inputs, weight.double()) + bias.double()[:, None, :]


def inputs(widths):
    x = torch.zeros((1, 2, sum(widths)), dtype=torch.float64)
    x[0, 0, :] = 1
    x[0, 1, widths[0]] = 1
    return x


def probes(tensor):
    return [ticks(tensor[:, 0]), ticks(tensor[:, 1])]


@torch.no_grad()
def worker(rank, work):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group("gloo", init_method=(work / "rendezvous").as_uri(),
                            rank=rank, world_size=WORLD, timeout=timedelta(seconds=120))
    try:
        for name, (_, _, _, widths, broken) in CASES.items():
            start, width = sum(widths[:rank]), widths[rank]
            folder = work / name
            raw = load_rank(folder / "source", start, width, byte_aligned=broken)
            (folder / f"rank-{rank}").write_bytes(raw)
            shard = st.load(raw)
            local = evaluate(shard["weight"], shard["bias"], inputs(widths).narrow(2, start, width))
            before = probes(local)
            dist.all_reduce(local, op=dist.ReduceOp.SUM)
            (folder / f"output-{rank}").write_text(json.dumps([before, probes(local)]))
    finally:
        dist.destroy_process_group()


def capture(folder, first, rows, groups, widths, broken):
    src = (folder / "source").read_bytes()
    base = st.load(src)
    full = convert_moe_packed_tensors(base[BLOCKS], base[SCALES])
    require(full.dtype == torch.bfloat16 and full.device.type == "cpu", "expected CPU BF16")
    require(full.shape == (1, 32 * groups, rows) and full.is_contiguous(), "unexpected layout")
    x = inputs(widths)
    reference = evaluate(full, base[BIAS], x)
    total = torch.zeros_like(reference)
    start, parts, changed = 0, [], 0
    before, after = [], []
    for rank, width in enumerate(widths):
        raw = (folder / f"rank-{rank}").read_bytes()
        parts.append(b64encode(raw).decode())
        shard = st.load(raw)
        w = shard["weight"]
        expect = full.narrow(1, start, width)
        require(w.shape == expect.shape and w.dtype == torch.bfloat16, "bad rank shape or dtype")
        changed += (w.view(torch.int16) != expect.view(torch.int16)).sum().item()
        local = evaluate(w, shard["bias"], x.narrow(2, start, width))
        pre, post = json.loads((folder / f"output-{rank}").read_text())
        require(pre == probes(local), "local probe differs from worker")
        before.append(pre)
        after.append(post)
        total += local
        start += width
    require(all(result == probes(total) for result in after), "inconsistent Gloo reduction")
    require(start == full.shape[1], "K coverage")
    require(bool(changed) == broken, "unexpected full versus rank word comparison")
    require(torch.equal(reference[:, 0], total[:, 0]), "all-ones collision disappeared")
    require(torch.equal(reference[:, 1], total[:, 1]) != broken, "unexpected basis comparison")
    record = {
        "format": "mxfp4-bf16-shards-v1",
        "notice": ("Modified OpenAI GPT-OSS 20B excerpt (Apache-2.0), layer 0, expert 0, "
                   f"rows {first}-{first + rows - 1}, groups 0-{groups - 1}. "
                   "Transformers 4.57.3 CPU with Gloo. Series includes a local byte-alignment fault."),
        "layer": 0,
        "source": b64encode(src).decode(),
        "shards": parts,
        "lane": widths[0],
        "probes": {
            "full_ones": ticks(reference[:, 0]),
            "local_ones": after[0][0],
            "full_basis": ticks(reference[:, 1]),
            "local_basis": after[0][1],
            "partial_ones": [r[0] for r in before],
            "partial_basis": [r[1] for r in before],
        },
    }
    return (json.dumps(record, indent=2) + "\n").encode(), changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    require(not any(args.out.iterdir()), "use an empty output directory")
    require(sys.byteorder == "little", "capture requires little-endian CPU")
    require((torch.__version__, transformers.__version__, safetensors.__version__) ==
            ("2.8.0+cpu", "4.57.3", "0.8.0"), "see requirements-shards.txt")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = json.loads((ROOT / "examples/pair/tiled.json").read_bytes())
    original = b64decode(data["source"], validate=True)
    require(sha256(original).hexdigest() == SOURCE, "unexpected GPT-OSS excerpt")
    tensors = st.load(original)
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        work = Path(tmp).resolve()
        for name, (first, rows, groups, widths, _) in CASES.items():
            require(len(widths) == WORLD, "wrong number of ranks")
            (work / name).mkdir()
            (work / name / "source").write_bytes(source(tensors, first, rows, groups))
        torch.multiprocessing.spawn(worker, (work,), nprocs=WORLD)
        for name, options in CASES.items():
            raw, changed = capture(work / name, *options)
            with (args.out / f"{name}.json").open("xb") as f:
                f.write(raw)
            print(f"{name}  {sha256(raw).hexdigest()}  {changed} changed BF16 words")


if __name__ == "__main__":
    main()
