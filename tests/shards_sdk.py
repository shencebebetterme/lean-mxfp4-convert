"""Re-capture Gloo records and compare all 32 K alignments against a full decode."""

from base64 import b64decode, b64encode
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import safetensors.torch as st
import torch
from transformers.integrations.mxfp4 import convert_moe_packed_tensors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import capture_shards as runtime
import check_shards as checker
from tensors import require
from repartition import verify_repartition


def one_rank(raw, widths):
    """A separately decoded single-worker version of the same projection."""
    obj = json.loads(raw)
    src = st.load(b64decode(obj["source"]))
    full = convert_moe_packed_tensors(src[runtime.BLOCKS], src[runtime.SCALES])
    outputs = runtime.evaluate(full, src[runtime.BIAS], runtime.inputs(widths))
    ones, basis = runtime.probes(outputs)
    obj.pop("notice")
    obj["shards"] = [b64encode(st.save({"weight": full, "bias": src[runtime.BIAS]})).decode()]
    obj["probes"] = dict(full_ones=ones, full_basis=basis, local_ones=ones, local_basis=basis,
                         partial_ones=[ones], partial_basis=[basis])
    return json.dumps(obj).encode()


def capture(work):
    out = work / "fresh"
    subprocess.run([sys.executable, ROOT / "scripts/capture_shards.py", "--out", out], check=True)
    examples = ROOT / "examples/shards"
    require(sorted(p.name for p in out.iterdir()) == sorted(p.name for p in examples.glob("*.json")),
            "different set of captures")
    for new in out.iterdir():
        raw = new.read_bytes()
        require(raw == (examples / new.name).read_bytes(), "capture changed")
        report = checker.analyze(checker.parse(raw))
        require(report["probes_match"], "exact replay disagrees with bmm or Gloo")
        require(report["accepted"] == (new.stem != "misaligned"), "wrong decision")
        if report["accepted"]:
            verify_repartition(raw, one_rank(raw, report["widths"]))
            print(f"{new.stem} preserves every BF16 word across three ranks and one rank")


@torch.no_grad()
def sweep(work):
    request = json.loads((ROOT / "examples/pair/tiled.json").read_bytes())
    raw = b64decode(request["source"])
    require(sha256(raw).hexdigest() == runtime.SOURCE, "unexpected checkpoint")
    path = work / "source"
    path.write_bytes(raw)
    src = st.load(raw)
    full = convert_moe_packed_tensors(src[runtime.BLOCKS], src[runtime.SCALES]).view(torch.int16)
    require(full.shape == (1, 160, 66), "unexpected projection")
    count = detected = words = 0
    for start in range(32, 64):
        for width in (1, 31, 32, 33, 160 - start):
            for inject in (False, True):
                local = st.load(runtime.load_rank(path, start, width, byte_aligned=inject))
                got = local["weight"].view(torch.int16)
                same = torch.equal(got, full.narrow(1, start, width))
                shifted = inject and start % 2 == 1
                require(same != shifted, f"unexpected alignment result at {start}, {width}")
                require(torch.equal(got, full.narrow(1, start - int(shifted), width)), "wrong window")
                require(not local["bias"].view(torch.int16).any(), "worker duplicated a bias")
                count += 1
                detected += not same
                words += got.numel()
    require(count == 320 and detected == 80, "incomplete alignment sweep")
    print(f"Transformers matched all {count} predicted windows, {words} BF16 words, "
          f"{detected} shifted by one lane")


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        capture(work)
        sweep(work)


if __name__ == "__main__":
    main()
